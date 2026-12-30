# Design for circular gene calling (`--circular`)

How `--circular` works, and why. For what users need, see `docs/usage.md`.

## Summary

startle's model needs no change. Coding potential, start context, length and β
do not depend on where a sequence is cut. Three things assume two ends:

1. ORF finding and the 30 bp start context stop at the edges.
2. The decoder starts and ends with nothing. On a circle the last gene is
   followed by the first.
3. The training counts miss the junction, specifically a few hexamers and one
   pair of neighboring genes.

We unroll for (1), wrap the decoder in a loop for (2), and fix the counts for
(3). Leaving `--circular` off keeps output byte-identical.

The rule to test against: **rotating a circular input must not change its genes
or their scores.** This covers more than the gene at the origin. In linear mode,
cutting *E. coli* elsewhere changes 4 to 8 calls and most scores, because the
two broken genes feed back through self-training.

## How other tools do it

| Tool | Method | Limit |
|---|---|---|
| Glimmer3 (circular by default) | Adds 2 bases so codons cross the end, wraps ORFs and the RBS search. Before its DP, moves the origin to a position no ORF covers (`Find_Uncovered_Position`). | If no such position exists it keeps the original origin. Its DP never scores the pair across the cut. |
| Bakta | Runs Pyrodigal a second time with open ends and joins the partial genes at both ends. | Fails if the cut is inside a codon ([bakta#457](https://github.com/oschwengers/bakta/issues/457)). Both halves must be called separately. |
| Pyrodigal ([#65](https://github.com/althonos/pyrodigal/issues/65), [#67](https://github.com/althonos/pyrodigal/issues/67)) | Unreleased. Start the DP at the best-scoring node, so that the result does not depend on the cut. | That node may not be in the best call. See step 2. |

Glimmer's cut does not carry over. startle allows overlaps of any length and
scores each neighbouring pair, so a position between two genes still has an
interaction across it.

## Step 1. Unroll the circle

`orfs::unroll`, `unrolled_len`, `keep_one_copy`. Let `S` have `n` bases and let
`F = 52` (`MIN_GAP + 2`, since the start context needs 30). The contig becomes

```text
X = S + S[0..d]      (more than one lap of S if n is small)
```

with `d` just long enough that every ORF crossing the origin, on either strand,
lies whole in `X` with `F` bases on both sides. To find it, scan each of the three
frames from `n + F` (indices modulo `n`) to the first forward stop and the first
reverse-complement stop. Take the furthest and add `F`. In a chromosome that is a
few kb. Frames repeat after one lap if `3 | n`, else three. If no stop appears
by then, none exists.

`X` goes through `Encoded` and `orfs_encoded` as if it were linear. Then we
filter the ORFs, with `[l, r)` on the contig strand of `X`:

- Keep it only if `F <= l < n + F` and `r + F <= len(X)`. This leaves one copy of
  each ORF, and drops the ones cut by an end of `X`.
  `F >= MIN_GAP + 2`. If a run of `N` straddles the origin, one copy sees a full
  gap and the other sees a short run. Only the first copy is right. The `+2`
  handles frame alignment after a gap.
- Trim the 5' end of any ORF longer than `n` so no gene exceeds the circle.

Codon phase needs no special case when `n` is not a multiple of 3, since `X` is
contiguous. Start windows, suffix scores, `DinucPrefix`, `strand_span` and
`find_orf` run unchanged, because `Prepared.seq` is `X`. `Prepared::circle` holds
`n`, and `on_contigs` turns the genes back at the very end.

Runs of 50 or more `N` are still gaps with partial genes on both sides, at the
origin as elsewhere. `--closed` then only affects those.

## Step 2. Decode a closed chain

The score of a call on a circle is the sum of its genes' α plus β over each
neighbouring pair, **including last to first**. `k` genes have `k` pairs. A single
gene is its own neighbour. An overlap across the origin counts its shared bases
once, like any other.

Cutting the circle and running the linear decoder misses the closing pair. Trying
every gene as the first is exact but quadratic. `adjacency::decode_circle` is
exact, and in practice needs one pass on a chromosome:

```text
best = 0;  S = candidates with positive score
while S is not empty, and S could still beat best:
    a = the highest-scoring candidate in S
    lay out S twice (two laps) in order from a
    run the existing DP with one change: only the first copy of a may start a chain
    gain = F(a, lap 2) - F(a, lap 1)          # best closed chain through a
    if gain > best: best = gain, keep its traceback
    remove a from S
    remove every k from S with F(k, lap 2) - F(k, lap 1) <= best
```

"Could still beat" means an upper bound. We sum `max(0, α + max β)` over the
best remaining candidate of each ORF, since a call takes at most one gene per
stop. Summing over every candidate works too, but the extra starts on the
anchor's own ORF bloat the bound. That pushed the loop to 93 passes on a plasmid
and 2,421 on a single long ORF.

**Why it is exact.** Take any closed chain `O` through `k`. Following `O` for one
lap leads from `k` to its second copy, so `F(k, lap 2) >= F(k, lap 1) + score(O)`.
The difference is therefore an upper bound on every closed chain through `k`. If
it does not exceed `best`, `k` cannot improve the call. If `k` cannot be reached
in lap 1 there is no bound, and it stays in `S`. Each pass removes at least `a`,
so the loop ends.

**Stopping lap 2 early.** Extend lap 2 in chunks after lap 1 finishes. Once lap
1 reaches all remaining candidates, check active predecessors (the two running
maxima before `min_start - NEAR`, plus everything after). If each is a lap-2
copy whose best path goes through `(a, lap 2)` or has
`F(j, lap 2) <= F(j, lap 1) + gain(a)`, induction gives
`F(u, lap 2) - F(u, lap 1) <= gain(a) <= best` for every remaining `u`. Stop and
drop the tail. On chromosomes this cuts lap 2 to a few hundred candidates.

**Why not stop after the first anchor?** On real plasmids the first anchor's
chain was not the best one in 163 of 2,839 decodes (all rounds and bank models
tried). The anchor sets the speed only. Because the optimum is exact, the
result does not depend on the cut.

The bounds are compared with a tolerance for rounding (1e-12 of the largest `F`, so
about 1e-6 nats on a chromosome and far less on a plasmid).
The seed round uses the same decoder with `Adjacency::zero()`. The baselines
resolve overlaps greedily, as they do on a linear contig, on two laps. Genes of the
same length go in order from a place that does not depend on the cut
(`origin`, the least rotation of the genes' lengths, strands and spacing). It also
decides between candidates with the same highest score in the decoder.

## Step 3. Count each base and pair once

- **Background.** Count over `X[..n + 5]`, then subtract the counts of
  `X[n..n + 5]`. That leaves `n` bases, `n` dinucleotides and `n` hexamers per
  strand.
- **β.** Reduce gene positions modulo `n`, sort, count the pairs, then add last to
  first shifted by `n`. We pick each ORF copy by its left end, so a gene can
  start past `n + F`. Skipping reduction adds a full lap to some pairs.
- **`--meta`.** Model choice needs GC over `S`, not `X`. `BgContigCounts` must drop
  its chain-opening codons, since on a circle every codon has a predecessor. For the
  same reason the likelihood has no term for how the sequence starts.
- **`-g 11,4`.** `recoding.rs` reads codons modulo `n`, as it looks past stop
  codons, for at most one lap.
- **`--stops`.** We match stops modulo `n`, so a GFF `end` above `n` works too.
- **Contig heterogeneity.** We measure dispersion within a contig in blocks.
  On a circle they start at `origin` too, not at the cut. Without this,
  rotating a contig changes which ones get adapted. On 12 unrelated plasmids
  called as one genome, 63 of 744 genes shifted.

## Output, following PGAP

On output we reduce `left` modulo `n`, so `0 <= left < n` and
`right = left + length` may exceed `n`. This matches NCBI's PGAP RefSeq records and the
[GFF3 specification](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md).

**GFF3.** One row, `start < end`, `end > n`, and `Is_circular=true` on a `region`
row. PGAP, for NZ_CP146522.1 (22,048 bp):

```text
##sequence-region NZ_CP146522.1 1 22048
NZ_CP146522.1  RefSeq         region  1      22048  .  +  .  ID=NZ_CP146522.1:1..22048;...;Is_circular=true;...
NZ_CP146522.1  GeneMarkS-2+   CDS     21137  22294  .  +  0  ID=cds-WP_439432894.1;...
```

startle writes the same shape:

```text
##sequence-region NZ_CP146522.1 1 22048
NZ_CP146522.1  startle  region  1      22048  .      +  .  ID=NZ_CP146522.1:1..22048;Is_circular=true
NZ_CP146522.1  startle  CDS     21137  22294  <score>  +  0  ID=NZ_CP146522.1_<n>;partial=00;start_type=ATG
```

- Never split the CDS or write `end < start`.
- Only circular sequences get the `region` row.
- Output sorts rows by start, so crossing genes come at the end with the highest numbers.
  PGAP's GFF has it last too, while its GenBank file has it first.
- A crossing gene is complete, `partial=00`, unless a gap cuts it.

**GenBank (`startle prodigal -f gbk`).** Use `join`, as PGAP does, with the
complement outside:

| Strand | Location |
|---|---|
| + | `join(21137..22048,1..246)` |
| - | `complement(join(43150..43289,1..289))` |

**FASTA headers and `.sco`.** Headers use the same coordinates as GFF
(`# 21137 # 22294 # 1 #`) so you can match them directly, and the sequence wraps
across the origin.

Tools that slice `seq[start-1:end]` will silently truncate a crossing gene. PGAP's
files have the same trap, and `docs/usage.md` warns about it.

## Interface

`--circular`, on `predict` and `prodigal`, applies to every input sequence.
Nothing is inferred from FASTA headers. In the library it is one `Topology` per call.

An assembly may repeat its first bases at its end. Called as a circle, that repeat
is a false insertion at the junction and can break the gene there. The flag
`repeated_ends` reports exact repeats of 20 bp or more, without trimming them: 6 of
237 RefSeq plasmids have one.

## Tests

In `cargo test`:

- `circle_matches_brute_force` checks the decoder against every subset of up to
  10 candidates on 6,000 random circles, with and without shared coding evidence.
- `a_gap_in_a_circle_is_still_an_edge` cuts all along a gap.
- `a_circle_has_the_same_genes_wherever_it_is_cut` (all modes of the library), and
  the same property for ORFs, background counts, baselines and `-g 11,4`.
- `circular_sequences` in `tests/cli.rs` checks the output formats, and
  `circular_in_every_mode` checks that no way of running startle ignores `--circular`.

Run by hand on real sequences (2026-12-30), each at 3 or 4 cuts, with the same
genes and scores at every cut:

- *E. coli*, *B. subtilis* and *P. aeruginosa*, default options.
- 237 PGAP plasmids and 1,500 artificial circles of 90 bp to 5 kb, with `--meta`,
  `--load-model` and both baselines.
- A plasmid cut at 22 places in and around a run of 60 `N`.
- *M. genitalium* cut at 9 places. `-g 11,4` chooses table 4 at each.
- 900 kb of *E. coli*, the same with 5 plasmids, and 12 plasmids, in 23 modes:
  every `--model`, `-g`, `-c`, `--meta`, `--bank`, `--load-model`, `--stops`,
  `--no-contig-adapt` and `-j`. Unflagged output stayed byte-identical.

Against PGAP's annotation of the plasmids (non-pseudo, complete CDS, `--meta`):

| | Linear | `--circular` |
|---|---|---|
| Crossing genes, stop found (of 125) | 84 | 117 |
| Crossing genes, stop and start exact | 0 | 98 |
| Genes starting within 30 bp of the origin, start exact (of 62) | 3 | 48 |
| All genes, stop found (of 14,511) | 13,875 | 13,906 |
| Partial genes called | 307 | 0 |

PGAP is a reference, not truth. On shared crossing stops, starts agree 84%
(89% overall). The middle row matches the `dnaA`/`repA` case in Pyrodigal #65. Linear mode
marked those genes partial because their upstream region sat at the far end of
the file.

Time (median/mean across 5 runs): *E. coli* 0.23 s to 0.26 s (circular takes one
extra EM round), *P. aeruginosa* 0.52 s to 0.54 s (+3.4%), the 237 plasmids with
`--meta` 0.91 s to 1.17 s.
