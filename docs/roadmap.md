# Roadmap

*Split out of the original `PLAN.md` on 2026-12-15. See `GOALS.md` for the aim
and `docs/design-notes.md` for the modelling background.*

Every step is scored with the benchmark in
[startle-benchmarks](https://github.com/BigDataBiology/startle-benchmarks), which
has the datasets, metrics and the plan for the benchmark itself. Phase 0
(scaffolding) and Phase 1 (benchmark MVP) are described there.

## Principles

1. **Benchmark first.** No modelling work before there is a reproducible way
   to score it against Prodigal on verified starts.
2. **Simplest thing first, then add one piece at a time.** Each step is
   compared with the previous one, so every bit of complexity has to earn its
   place.
3. **Separate start selection from gene calling** where possible: an
   "oracle-stop" mode (`--stops`: stops given, choose starts) alongside full
   gene calling.

## Phases

Each phase ends with a results table from startle-benchmarks, compared against
the previous phase. Model variants are selected by command-line flags and
registered in the benchmark as `startle-<variant>`.

### Phase 2: trivial Rust baselines

These set the floor that any real model has to beat.

- **ORF enumeration** in Rust, both strands, with the **translation table as
  data**: a stop set plus a start set with priors. Include tables 11, 4 and 25
  from the start, because this is cheap to design in now and painful to
  retrofit. Handle `N` runs, contig edges (partial ORFs) and circular
  replicons.
- **Baselines:**
  - `startle-longest`: for each stop, the most upstream start. Keep ORFs
    ≥ 90 bp, and resolve overlaps greedily by length.
  - `startle-atg`: as above, but take the most upstream ATG if any, else
    GTG/TTG.
- **Oracle-stop mode:** `--stops file`, so only the start choice is evaluated.
- The table-4 genome (*M. genitalium* G37) is in the benchmark. A table-11
  run on it should show fragmented genes, which is a cheap end-to-end check of table handling.
- **Exit:** baselines run on E. coli and the table-4 genome. Their numbers
  bracket the problem: how far "longest ORF" is from Prodigal.

Status (2026-12-15): **done** except circular replicons. ORF enumeration
and both baselines (`--model longest|atg`; overlaps of up to 60 bp allowed
on either strand), and oracle-stop mode (`--stops`: one gene per given stop,
its start by the `--model` rule).

Results from the benchmark (startle-benchmarks, 23 genomes, startle
`42050e7`; the baselines' numbers on the first 13 genomes are unchanged
since their first benchmark, `fb069c8`), full mode, start accuracy on
verified starts and, pooled, on the silver (StartLink+) starts:

| Genome | `longest` | `atg` | Prodigal | Balrog |
|---|---|---|---|---|
| *E. coli* K-12 | 63.7% | 75.0% | 97.7% | 80.7% |
| *M. tuberculosis* H37Rv | 58.9% | 57.9% | 89.0% | 73.9% |
| *R. denitrificans* | 60.4% | 76.9% | 95.1% | 80.2% |
| *H. salinarum* | 49.8% | 80.8% | 97.2% | 71.3% |
| *N. pharaonis* | 64.6% | 86.7% | 98.4% | 71.1% |
| *Synechocystis* PCC 6803 | 73.8% | 86.0% | 94.5% | 72.3% |
| pooled (4023 genes) | 65.2% | 77.4% | 94.9% | 75.0% |
| silver, pooled (18630 genes, 11 genomes) | 78.1% | 80.6% | 93.7% | 81.0% |

On the silver genomes `atg` ranges from 33.1% (*A. camini*, a
crenarchaeon) to 91.4% (*B. fragilis*, *F. psychrophilum*). 3′ sensitivity
of the baselines is 35–99% and precision 26–75% (Prodigal: 93–100% and
90–99%): greedy overlap resolution keeps many long spurious ORFs, mostly
in high-GC genomes (worst: *T. bispora*, 72% GC). On *M. genitalium*,
table 11 instead of 4 gives 1564 instead of 657 genes (median length 207 vs 675 bp), and with table 4
`longest` finds 94% of the reference stops. In oracle-stop mode every
verified and silver stop gives a gene, and start accuracy is within about 3
points of full mode (the rules are per ORF; only which genes are found
differs). Not done: circular replicons (genes spanning the origin are not
built; neither does Prodigal).

### Phase 3: α-only model with self-training

Add features one at a time and benchmark each:

1. **Coding potential** for the start→stop stretch: codon or hexamer
   log-likelihood ratio against a background (e.g. a model of shuffled or
   non-coding sequence). Scored as an LLR, so weak ORFs fall below zero.
2. **Start-codon priors:** ATG/GTG/TTG frequencies, learned per genome.
3. **RBS:** first a fixed SD-motif scan with spacer-dependent scores, then a
   learned motif (Prodigal-style motif/spacer bins). Also a "no RBS" state for
   leaderless and non-SD genes.
4. **Hard EM (Viterbi training):** call genes, re-estimate α, repeat until
   stable.

Decoding:

- in oracle-stop mode, independent argmax per stop;
- in full mode, a weighted-interval DP with hard constraints only (β ∈ {0,
  −∞}). Per `design-notes.md` this is exact and has the same argmax as the
  original QUBO.

**Exit:** α-only results across the Phase 1–2 genomes, with an ablation showing
the contribution of each feature.

Status (2026-12-18): steps 1, 2 and 4 are done, each feature its own
`--model` variant, benchmarked in startle-benchmarks (latest full run:
startle `adc166e`), and so are two features not in the original plan, the
start context and a gene length prior, with a first part of step 3 (classes
of upstream sequence, including one without an SD site):

- step 1, coding potential (`--model coding`): an in-frame LLR of a
  first-order Markov chain on codons, `ln P(c_1) + Σ ln P(c_{j+1} | c_j)`,
  coding against an all-frames background, both from hexamer counts;
  self-trained (hard EM, at most `--max-rounds` rounds, 20 by default;
  5 before `7d8f464`) from the `longest` baseline's genes ≥ 300 bp. On
  the 23 benchmark genomes EM reaches a fixed point after 3–16 rounds
  (`coding-start-context-mix` on *P. fluorescens* kept changing a few genes
  up to the cap before `adc166e`; it now converges in 8). In full mode
  every (start, stop) pair is a candidate and the decoder is the exact
  weighted interval DP.
- step 2, start-codon priors (`--model coding-start`): per codon type,
  `ln P(type | gene start) − ln P(type | other candidate start of a gene's ORF)`,
  added to the coding score; learned in the EM loop from the second round
  on (flat in the first, as the seed's starts are the `longest` rule's),
  only from genes whose start beat its ORF's other candidates by ≥ 2 nats
  (`c3e0df9`), and centred on all genes.
- start context (`--model coding-start-context`): a position-specific base
  model of the 30 bp before and the 15 bp after the start codon, per offset
  `ln P(base | gene start) − ln Q(base)`, with Q the mean of the base
  distributions at the other candidate starts of the genes' ORFs upstream
  and downstream of the chosen start (`adc166e`; see below), summed and
  centred on the training starts' mean; learned like the start prior. Like Prodigal's upstream-composition score, it subsumes much of
  what an RBS model would see, but needs no motif.
- upstream classes (`--model coding-start-context-mix`): the same, but the
  30 upstream bases are scored by a mixture of two position-specific
  classes, `ln Σ_k π_k P_k(upstream) − ln Q(upstream)` (Q: the other
  candidates), fitted by soft EM (30 iterations, started from a split by
  the single model's upstream score) on the confident training starts; the
  15 downstream bases keep the single model. This is the learned form of
  step 3's "RBS or no RBS" states, without a fixed motif.
- gene length prior (`--model coding-start-context-mix-length`, not in the
  original plan; quickscore only, not yet benchmarked): `ln P(L | gene)`
  for a log-normal on the length in codons, fitted to each round's
  complete genes and centred on them (`src/length.rs`). The stop-free
  evidence of a long ORF is not added again: the coding score has it
  already (its background chain emits stops, the coding chain none), so
  this is the gene-length term that score lacks. Real gene lengths are
  close to log-normal on all 23 genomes (median 240–320 codons, sd of
  ln L 0.64–0.80); the fit converges to medians 225–252 and sd 0.69–0.83
  on *E. coli*, Mtb and *S. acidocaldarius*, without drifting to long
  genes. Against `-mix` (quickscore, 23 genomes): 3′ precision +0.7 on
  average (93.5 → 95.0 *E. coli*, 93.2 → 94.9 *P. gingivalis*, 97.9 → 99.0
  *T. bispora*; −0.6 *S. acidocaldarius*, −0.3 *Synechocystis*),
  sensitivity unchanged (96.79 → 96.82 mean), 494 fewer genes; start
  accuracy within ±0.4 per genome (mean −0.05 verified, +0.05 silver in
  full mode). Capping the weight at the mode, so that it never falls with
  length, gave the same results (within 0.15).

Ablation, full mode, start accuracy (startle `adc166e`, benchmark of
2026-12-18 on 23 genomes; column "+ context": `coding-start-context`;
column "+ classes": `coding-start-context-mix`; deeprok 0.1.3 for
comparison). On the verified starts:

| Genome | `atg` | `coding` | `coding-start` | + context | + classes | Prodigal | deeprok |
|---|---|---|---|---|---|---|---|
| *E. coli* K-12 | 75.0% | 76.8% | 83.4% | 96.1% | 96.7% | 97.7% | 98.0% |
| *M. tuberculosis* H37Rv | 57.9% | 65.8% | 77.9% | 89.3% | 89.4% | 89.0% | 94.7% |
| *R. denitrificans* | 76.9% | 70.6% | 82.1% | 96.0% | 95.8% | 95.1% | 98.1% |
| *H. salinarum* | 80.8% | 83.0% | 93.6% | 95.6% | 97.2% | 97.2% | 96.8% |
| *N. pharaonis* | 86.7% | 88.6% | 93.3% | 98.7% | 98.7% | 98.4% | 99.0% |
| *Synechocystis* PCC 6803 | 86.0% | 71.7% | 87.9% | 93.7% | 93.8% | 94.5% | 95.7% |
| pooled (4023 genes) | 77.4% | 74.3% | 85.7% | 94.4% | 94.7% | 94.9% | 96.7% |
| oracle-stop mode, pooled | 76.5% | 75.1% | 86.1% | 94.0% | 94.4% | – | – |

On the silver (StartLink+) starts, the first three genomes and the eight
added in startle-benchmarks `7ecb7a9`:

| Genome | `atg` | `coding` | `coding-start` | + context | + classes | Prodigal | deeprok |
|---|---|---|---|---|---|---|---|
| *B. fragilis* | 91.4% | 61.8% | 78.7% | 96.6% | 96.8% | 94.2% | 97.7% |
| *C. glutamicum* | 72.5% | 68.0% | 79.5% | 92.9% | 93.9% | 92.6% | 97.2% |
| *S. acidocaldarius* | 76.2% | 83.0% | 88.1% | 93.8% | 95.3% | 94.1% | 96.0% |
| *A. camini* | 33.1% | 71.4% | 78.8% | 94.9% | 94.8% | 96.3% | 90.3% |
| *B. aphidicola* | 87.3% | 86.7% | 89.9% | 94.9% | 95.6% | 97.5% | 98.7% |
| *F. psychrophilum* | 91.4% | 81.9% | 89.9% | 98.1% | 98.1% | 94.9% | 99.1% |
| *G. forsetii* | 89.0% | 77.0% | 85.9% | 95.7% | 95.9% | 94.8% | 97.6% |
| *M. paludicola* | 80.0% | 75.2% | 83.4% | 91.1% | 91.8% | 92.4% | 96.0% |
| *P. abyssi* | 80.2% | 73.4% | 87.4% | 93.7% | 95.2% | 93.7% | 95.3% |
| *P. gingivalis* | 88.9% | 67.5% | 83.1% | 96.2% | 95.5% | 93.0% | 97.8% |
| *T. bispora* | 52.2% | 67.0% | 73.6% | 89.4% | 90.7% | 91.4% | 96.8% |
| pooled (18630 genes) | 80.6% | 71.9% | 82.5% | 94.4% | 95.0% | 93.7% | 96.9% |
| oracle-stop mode, pooled | 78.2% | 73.2% | 83.3% | 94.4% | 95.0% | – | – |

**Balanced alternatives** (`adc166e`) moved the two context columns most:
before it, the start context's Q pooled all the other candidate starts,
most of which lie downstream of the real start, inside the gene, so Q was
essentially coding sequence and the weights rewarded any intergenic-looking
context; a start too far upstream has that as much as the real one, and
the too-long starts won on it (see the diagnosis below). With the upstream
and the downstream rivals given half the weight each, pooled start accuracy
went (`coding-start-context` / `-mix`) 92.7 / 93.1 → 94.4 / 94.7% verified
and 93.3 / 93.5 → 94.4 / 95.0% silver, now above Prodigal on the silver set
(93.7%) and 0.2 below it on the verified set (94.9%). The gains are where
the too-long starts were: Mtb 85.3 → 89.4% (`-mix`; Prodigal 89.0),
*H. salinarum* 93.8 → 97.2% (= Prodigal), *T. bispora* 85.0 → 90.7%,
*M. paludicola* 87.5 → 91.8%, with too-long starts down from 63, 29, 243 and
155 to 33, 13, 97 and 70. No genome lost more than 0.7 points
(*B. aphidicola*, `coding-start-context`). 3′ precision rose on most
genomes (*M. paludicola* 89.1 → 95.0%, *T. bispora* 93.4 → 97.9%,
`-mix`), sensitivity changed by at most 0.5. Tried at the same time and
dropped (quickscore): giving each upstream class its own start-codon
distribution, in place of the global start prior, was neutral (−0.7 to
+0.8 per genome).

The first coding score, a sum of hexamer LLRs (startle `1053eaa`), gave
`coding-start` 80.8% verified and 72.7% silver pooled on the first five
and three genomes, against 84.8 and 80.8% with the Markov chain then.

The bullets below were measured on the first eight genomes with verified
or silver starts, at the commits they name.

Smaller design choices, each worth less than a point: the start-codon
weights are centred (`7185ec5`; 3′ precision +0.3–3.6); both learned start
features contrast the chosen starts with the *other* candidates of their
ORFs, not all of them (`5d0f991`); self-training runs to convergence, up to
20 rounds instead of 5 (`7d8f464`; starts +0.2 pooled, 3′ precision
+0–0.6, sensitivity −0–0.3); the start features are learned from confident
genes only (`c3e0df9`; below).

- **Upstream classes** (`coding-start-context-mix`) add 0.3–1.4 points of
  start accuracy on six of the eight genomes with verified or silver
  starts, none on *R. denitrificans* and −0.1 on *B. fragilis*: pooled 92.0
  → 92.9% verified, 94.7 → 95.4% silver; in oracle-stop mode 92.1 → 92.9
  and 94.7 → 95.3. 3′ precision rises on 10 of 13 genomes (by up to 3.0
  points, *S. acidocaldarius* 86.8 → 89.8%; −0.1 on two), sensitivity falls
  by at most 0.5 (*H. salinarum*). The classes (full mode, shares of the
  genes) are interpretable: in *E. coli* two Shine-Dalgarno classes with
  different spacings (56 / 44%); in the haloarchaea and *S. acidocaldarius*
  one with a T-rich box about 25–30 bp upstream, an archaeal promoter, so
  leaderless genes (*H. salinarum* 38%, *N. pharaonis* 49%,
  *S. acidocaldarius* 53%), and one with a weak G-rich site or none; in
  *M. tuberculosis* a GC-rich class with a weak GGAGG site (76%) and a
  minor one. Design choices, tried on the
  benchmark genomes (quickscore): a class-specific downstream part as well
  was worse (Mtb −0.4, *R. denitrificans* −0.4 against the single model);
  three classes helped some genomes and hurt others (*S. acidocaldarius*
  −1.2 against two); 10, 30 or 100 EM iterations give the same within 0.3.
  Mtb (85.3%) and *H. salinarum* (93.8%) are still the furthest below
  Prodigal, mostly with too-long starts (63 and 29).
- **Finding genes:** coding potential fixes most of the baselines' 3′
  problem: `coding-start` sensitivity 93.6–99.4% (Prodigal 94–99%), precision
  77–96% (baselines 37–68%; Prodigal 90–98%). The start prior raises
  precision by 0.5–11 points (*B. fragilis* 72.6 → 83.6%), the start context
  by up to 13 more (*B. fragilis* 83.6 → 96.5%, *B. subtilis* 84.2 → 97.4%):
  `coding-start-context` precision 85.0–97.4%, sensitivity 93.2–99.0% (0–1.6
  points below `coding-start`).
- **Starts:** the start prior adds 5–14 points everywhere, in oracle-stop
  mode too (E. coli 77.1 → 84.0%), removing too-long and too-short starts
  (E. coli 81 / 97 → 42 / 85; *B. fragilis* silver 246 / 994 → 97 / 592). The
  errors left are mostly **too short** (Mtb: 34 too long, 119 too short):
  the coding score still favours a
  downstream start. So `coding-start` is still *below* the `atg` baseline
  on the silver set, by far on *B. fragilis* (non-SD).
- **Start context** fixes most of that: +3 to +18 points everywhere but
  *H. salinarum* (−1.2), and above Prodigal on the silver set pooled (94.7
  vs 93.7%; *B. fragilis* 96.8 vs 94.2%), though still below it on the
  verified set (92.0 vs 95.0%). Too-short starts drop (E. coli 85 → 16, Mtb
  119 → 45, *B. fragilis* silver 592 → 66); too long are now the larger
  error in Mtb (65 too long, 45 too short) and *H. salinarum* (35 / 5; it was
  15 / 19), both GC-rich with many leaderless genes. Centring the weights
  matters: uncentred, every candidate gene gets its best start's context
  as a bonus, and precision fell by up to 10 points. The window (30 bp up,
  15 down) came from a coarse sweep on these genomes; upstream alone peaks
  at 20–30 bp, and the 15 downstream bases add 1–5 points on most genomes.
  An RBS model (step 3) may now add less than expected; it is still the
  candidate fix for the leaderless genomes' too-long starts, where a
  no-RBS state lets a start have no upstream signal.
- **Why the coding score is a Markov chain:** the first version summed the
  LLRs of the codon-aligned hexamers, which overlap, so it counted every
  codon twice and was about twice as confident as it should be next to the
  start weights. Doubling the start weights instead gave nearly the same
  gains. The Markov chain, from the same counts, added 1–7 points of start
  accuracy with the start prior (see the paragraph after the tables above) and changed
  3′ metrics little (sensitivity up by up to 1.7 points, precision −1.3 to
  +2.4). More EM rounds (15) or seeding the start prior from the `atg`
  rule changed little (≤ 1.6 points).
- **deeprok** (a neural gene finder with a per-genome start ranker;
  Xu, Li & Shaw 2026) is the strongest start predictor on these genomes:
  96.7% verified and 96.9% silver pooled over the 23-genome panel, above
  Prodigal on every genome but *H. salinarum* (96.8 vs 97.2%) and
  *A. camini* (90.3 vs 96.3%), and 3′ precision 93.9–99.1%. It may have
  seen some of these genomes or close relatives in training. It takes
  about half an hour of CPU per genome.
- **Confident genes** (`c3e0df9`): hard EM learned the start weights from
  its own predictions, biased towards GTG/TTG in GC-rich genomes (Mtb
  predicted ATG 53 / GTG 37 / TTG 10% against 67 / 30 / 3% verified), so
  the weights settled too weak. Learning the start features only from genes
  whose start beat its ORF's other candidates by ≥ 2 nats (margins of 1–5
  gave about the same) gave +0.4 / +0.2 points pooled verified / silver
  (Mtb +1.0). They are still centred on all genes: centring on the
  confident ones would shift every score and trade 3′ sensitivity for
  precision. Soft EM counts (each candidate weighted by its posterior) did
  worse.
- **What is left is not attenuation** (measured on `c3e0df9`, oracle-stop
  mode, the eight genomes with verified or silver starts; a patched binary
  dumped the three score components of every candidate start, and the
  analysis ran outside the repository):
  - The learned start-codon weights now agree with the ones the verified or
    silver starts imply. The ATG − GTG gap, learned against truth: Mtb 1.43
    vs 1.63, *H. salinarum* 2.76 vs 3.72, E. coli 2.50 vs 2.59,
    *N. pharaonis* 2.29 vs 3.22, *R. denitrificans* 2.64 vs 3.18,
    *B. fragilis* 3.94 vs 4.20, *C. glutamicum* 1.75 vs 1.82,
    *S. acidocaldarius* 1.35 vs 1.50. Substituting the truth-derived weights
    into the scores gains at most 1.3 points (*H. salinarum* 92.1 → 93.4,
    Mtb 85.0 → 85.6, no change on the other six), so the bias the confident
    genes were meant to remove is no longer what costs the starts.
  - What the too-long starts win on is the **start context**: over the
    wrongly extended genes, the chosen start beats the true one on the
    context score by a median of 3.6 nats in Mtb, 5.4 in *H. salinarum* and
    2.1 in E. coli (positive in 91–97% of them), while the start-codon
    weight correctly favours the true start (median −1.2 / −2.8 / 0.0) and
    the coding score is a wash (median ±0.3).
  - The context model is partly mis-scaled and partly self-trained. A
    conditional logit over each ORF's candidates, fitted per genome on the
    verified or silver starts, wants the start prior to carry 1.3–8× the
    weight of coding and context (coefficients: coding 0.22–0.97, start
    prior 0.90–1.77, context 0.35–0.83); refitting only those three
    coefficients gives Mtb 85.0 → 87.0% and *H. salinarum* 92.1 → 96.0%,
    and refitting all 180 per-position context weights discriminatively
    (two-fold, truth labels) adds nothing over it. Learning the context from
    the truth's starts instead of EM's gives about as much (Mtb 87.3,
    *H. salinarum* 93.4), so mis-scaling and self-training bias cost about
    the same.
  - A single temperature on coding and context together, with the start
    prior at 1, helps every genome: at 0.6, pooled start accuracy 94.0 →
    94.6% (Mtb 85.0 → 86.6, *H. salinarum* 92.1 → 93.8, the others +0.2 to
    +1.0), and 0.4–0.6 is a flat optimum. Scaling the coding score alone
    down only hurts, and the context alone gives +0.3. **Not adopted:** it
    is one constant fitted on the evaluation genomes, and its ceiling,
    about +0.6 points pooled, is small next to the 3 points that separate
    `coding-start-context` from Prodigal. Recalibration is therefore not
    the way forward; a feature that distinguishes a real leaderless start
    from the sequence 30 bp upstream of it is (RBS with a no-RBS state, a
    positional prior). The balanced alternatives (`adc166e`, above) have
    since fixed most of these too-long starts.
- With EM run to convergence, `coding-start-context` takes 0.1–2.8 s of
  CPU time per genome and `coding-start-context-mix` 0.1–7.1 s; that is
  5× and 3.9× faster than Prodigal (medians over 23 genomes), but the
  mixture is slower than pyrodigal on three large genomes (see "Speed"
  below).

**3′ ends are now the larger gap** (startle `adc166e`, 23 genomes):
`coding-start-context-mix` misses 2,337 reference genes (Prodigal 1,378,
deeprok 1,590) and makes 3,556 false positives (Prodigal 2,812, deeprok
2,132); 3′ sensitivity is lowest on *P. gingivalis*, precision on Mtb. The
genes that only startle misses have atypical composition, as horizontally
transferred genes do: per genome, in 56–98% of them the GC3 differs from the
typical genes' median by more than 0.1, against 12–29% of the genes both
find (*E. coli* GC3 0.38 against 0.56, *M. paludicola* 0.35 against 0.78);
their median length is 420–890 bp. startle's false positives are short
(median 111–213 bp; Prodigal's 160–477 bp), and in high-GC genomes many
overlap a gene on the other strand (Mtb: 91 such false positives and 60 such
misses, Prodigal 48 and 31). The gene length prior removes 14% of the false
positives at the same true positives (quickscore), but none on Mtb or
*S. acidocaldarius*.

Ideas not tried yet:

- a two-class coding model (typical and atypical genes), like the upstream
  classes, for the atypical genes missed (*tested as an oracle in December
  2026: composition does not set those genes apart; see Phase 4, "The
  misses with nothing over them"*);
- an explicit shadow (antisense) hypothesis against the opposite-strand
  false positives;
- a score threshold above 0, chosen on principle rather than tuned:
  centring the start features on the confident genes only shifts every
  score down, and gave Mtb 3′ sensitivity / precision 96.3 / 84.6 →
  95.5 / 89.0% (at `c3e0df9`, 5-nat margin);
- a positional prior on the start (how many candidate starts it skips),
  which Prodigal effectively has; beware that self-training learns it from
  its own errors;
- an RBS model with a no-RBS state (step 3), which the upstream classes
  cover only in part;
- the start-codon prior's denominator balanced like the context's
  (`starts.rs` still pools the other candidates): the wrong starts left are
  now mostly too short (`-mix`, verified: 74 too long, 138 too short;
  silver: 318 and 608);
- the minimum length (90 bp) and the score threshold (> 0) are untuned;
- amino-acid entropy as a coding feature: the entropy density profile of
  an ORF's translation (each amino acid's share of the Shannon entropy of
  the composition, 20 values), as in GOODORFS (McNair et al. 2021,
  *Microorganisms* 9:129, <https://www.mdpi.com/2076-2607/9/1/129>), which
  separates coding from non-coding ORFs in phages without training
  (k-means on that profile plus the stop-codon frequencies and length). For
  startle, a feature of the gene, beside the codon model; it might help on
  the atypical genes and the short false positives (startle's fast mode as
  input to GOODORFS itself is a separate idea, in startle-benchmarks'
  `PLAN.md`, "Gene callers compared");
- pretrained embeddings as features of a learned model: a DNA language
  model on the sequence upstream of a candidate start and a protein
  language model on its first X amino acids (X to be chosen), scored as
  the start (and perhaps the gene). It runs against startle's
  no-training, no-dependency design, so first as an oracle-style
  experiment to see how much there is to gain, and only then a question of
  how to ship it (a small distilled model, an optional mode).

### Phase 4: first-order chain with soft β (the key experiment)

- A gene-level chain DP over (start, stop) candidates with a look-back window.
- Soft β:
  - intergenic distance by strand configuration;
  - small-overlap bonuses (1/4 bp coupling);
  - overlap penalties.
  Start with hand-set values that mimic Prodigal's `intergenic_mod`, then
  learn them in the EM loop.
- The rightmost-coverage feasibility check for "f r r"-type configurations
  (see `design-notes.md`), or at least a counter of violations.
- **Experiment:** (a) α-only vs (b) α + β vs (c) Prodigal, stratified by GC and
  initiation class.
- **Exit:**
  - If (a) ≈ (b), stop investing in β and go to α features (Phase 5).
  - If (b) > (a), keep β and consider second-order terms.

Status (2026-12-19): **first model in** (`--model
coding-start-context-mix-length-beta`; benchmarked at `3bccbd0`, same
numbers as quickscore below; exit experiment further down), then
`-beta-seed`, the coding chain also trained on the seed (end of this
section; benchmarked at `50c3776`, same numbers as quickscore), then
`-overlap`, overlaps of any length with a learned distribution (after
the per-genome table of `-seed`; benchmarked at `f3630d7`). The decoder (`src/adjacency.rs`) is the exact first-order
chain, tested against brute force. β is one table per arrangement (tandem,
convergent → ←, divergent ← →) over the distance between the genes
(negative for overlaps), so it holds the overlap, spacing and strand terms
together: one weight per base for overlaps up to 15 bp (the `ATGA` and
`TAATG` overlaps of translational coupling, opposite-strand stop overlaps),
5 bp bins for longer overlaps, 10 bp bins up to 300 bp and one far weight,
so never a per-base cost of intergenic DNA. It is learned in the EM loop
from the previous round's consecutive pairs, `ln((n + 1) / (E + 1))` per
bin with E the count a no-structure null expects (strands independent,
distance geometric with the call's mean), centred on the pairs.

What β would see (consecutive CDSs, reference annotation against
`-mix-length` calls, on *E. coli*, Mtb, *B. fragilis*, *H. salinarum*,
*T. bispora*): startle's spacing already matches the reference's closely,
except head-to-head (divergent) overlaps, almost absent from the references
(0–1.4% of divergent pairs) but not from startle's calls (Mtb 6.6% at 9–60
bp; Prodigal 0%). Tail-to-tail overlaps over 60 bp (Mtb reference 2.6%)
are impossible under the hard 60 bp limit; Prodigal allows 200 bp. Tandem
overlaps of 4 bp are 6–19% of tandem pairs and of 1 bp 2–5%, in every call
set alike.

What it learns: on every genome tandem −4 is the largest weight (+2.8 to
+3.3 nats; −1: +1.6 to +2.4), divergent overlaps the most negative (−2.8 to
−4.2; the penalty grows over the EM rounds as the calls lose these
overlaps, and settles), generic overlaps of 20 bp are −1.2 to −2.6 in
tandem and −1.2 to −2.1 tail to tail, and the far weights are all negative
(−0.6 to −2.0: genes cluster). Time is unchanged (it often converges in
fewer rounds).

Against `-mix-length` (quickscore, startle `a659bdf` + this change, 23
genomes, full mode, pooled): false positives 3,040 → 2,393 (−21%), missed
reference genes 2,313 → 2,467 (+7%), 3′ sensitivity 96.53 → 96.30%,
precision 95.48 → 96.40%; start accuracy 94.63 → 94.85% verified, 95.02 →
95.31% silver (too-long / too-short starts: verified 74 / 141 → 71 / 135,
silver 312 / 607 → 320 / 544). Of the genes that change, most overlap a
reference gene: 362 of the 668 false positives removed and 106 of the 169
real genes lost (median 210 bp); so it is mainly the overlap part. Per
genome (3′ sensitivity, precision, false positives, misses, start accuracy
on verified starts or else silver):

| Genome | sens. | prec. | FP | missed | starts |
|---|---|---|---|---|---|
| *E. coli* K-12 | 95.6 → 95.1 | 95.0 → 95.6 | 210 → 182 | 182 → 202 | 96.6 → 96.7 |
| *M. tuberculosis* | 96.3 → 96.2 | 87.9 → 90.9 | 517 → 374 | 143 → 148 | 89.0 → 90.5 |
| *R. denitrificans* | 96.6 → 96.3 | 97.4 → 97.8 | 104 → 86 | 137 → 149 | 96.0 → 96.6 |
| *H. salinarum* | 93.0 → 92.6 | 95.5 → 96.0 | 120 → 105 | 193 → 203 | 97.2 → 96.4 |
| *N. pharaonis* | 98.5 → 98.2 | 98.0 → 98.3 | 58 → 48 | 43 → 50 | 98.7 → 98.4 |
| *Synechocystis* | 97.4 → 97.2 | 92.3 → 94.3 | 293 → 212 | 93 → 102 | 93.8 → 93.8 |
| *B. subtilis* | 98.0 → 97.8 | 98.6 → 98.9 | 54 → 44 | 79 → 89 | – |
| *C. crescentus* | 93.0 → 92.9 | 94.9 → 95.0 | 186 → 182 | 262 → 267 | – |
| *M. genitalium* | 99.2 → 98.9 | 87.6 → 88.9 | 67 → 59 | 4 → 5 | – |
| *P. fluorescens* | 94.3 → 93.9 | 95.3 → 95.8 | 241 → 214 | 293 → 317 | – |
| *S. aureus* | 98.6 → 98.5 | 96.3 → 96.7 | 95 → 83 | 35 → 37 | – |
| *C. jejuni* | 97.1 → 97.1 | 94.0 → 94.2 | 100 → 96 | 46 → 46 | – |
| *B. fragilis* | 96.7 → 96.6 | 97.8 → 98.1 | 91 → 77 | 138 → 145 | 96.8 → 97.2 |
| *P. gingivalis* | 88.9 → 88.4 | 94.9 → 96.1 | 92 → 69 | 214 → 223 | 95.6 → 95.9 |
| *G. forsetii* | 99.0 → 98.9 | 96.3 → 98.1 | 131 → 65 | 33 → 36 | 96.0 → 96.9 |
| *F. psychrophilum* | 99.0 → 98.8 | 97.9 → 98.1 | 49 → 44 | 24 → 28 | 98.0 → 98.2 |
| *C. glutamicum* | 96.1 → 95.9 | 97.2 → 98.1 | 85 → 55 | 118 → 123 | 93.9 → 94.6 |
| *T. bispora* | 97.7 → 97.5 | 99.0 → 99.1 | 35 → 30 | 83 → 89 | 90.8 → 90.0 |
| *B. aphidicola* | 99.6 → 99.6 | 91.1 → 92.9 | 55 → 43 | 2 → 2 | 95.6 → 95.6 |
| *S. acidocaldarius* | 99.2 → 99.1 | 89.4 → 92.0 | 269 → 198 | 19 → 21 | 95.1 → 95.9 |
| *A. camini* | 98.5 → 98.4 | 98.2 → 98.6 | 29 → 23 | 24 → 26 | 95.0 → 94.3 |
| *P. abyssi* | 98.2 → 98.1 | 98.4 → 98.7 | 30 → 25 | 35 → 37 | 95.3 → 95.5 |
| *M. paludicola* | 96.3 → 96.0 | 95.8 → 97.4 | 129 → 79 | 113 → 122 | 92.0 → 92.4 |

Tried and dropped (quickscore): Prodigal's coupling rule, cancelling the
downstream gene's start context, when negative, for tandem genes at −4 or
−1 (`intergenic_mod` does so with its RBS and upstream scores): against β
alone, pooled start accuracy −0.07 verified and −0.13 silver, 3′ metrics
within 0.02. The learned β at −4 already rewards these starts.

**Exit experiment** (benchmark at `3bccbd0`, full mode, pooled within each
stratum; starts on verified starts where a genome has them, else silver;
GC from the genome sequence):

| Stratum (genomes) | Model | sens. | prec. | missed | FP | starts |
|---|---|---|---|---|---|---|
| GC < 40% (7) | (a) α | 98.76 | 94.43 | 163 | 766 | 96.45 |
| | (b) α + β | 98.67 | 95.67 | 175 | 588 | 97.11 |
| | (c) Prodigal | 98.78 | 96.57 | 160 | 462 | 94.77 |
| GC 40–60% (10) | (a) | 96.40 | 96.45 | 1,133 | 1,117 | 95.02 |
| | (b) | 96.13 | 97.26 | 1,218 | 852 | 95.30 |
| | (c) | 98.04 | 96.06 | 617 | 1,268 | 93.97 |
| GC ≥ 60% (6) | (a) | 95.36 | 94.76 | 1,017 | 1,157 | 92.11 |
| | (b) | 95.10 | 95.63 | 1,074 | 953 | 91.77 |
| | (c) | 97.26 | 95.17 | 601 | 1,082 | 92.36 |
| SD (9) | (a) | 96.66 | 96.10 | 813 | 956 | 95.82 |
| | (b) | 96.37 | 96.58 | 884 | 832 | 96.04 |
| | (c) | 98.47 | 95.75 | 373 | 1,065 | 95.32 |
| SD + leaderless (6) | (a) | 96.07 | 94.87 | 743 | 981 | 92.30 |
| | (b) | 95.90 | 96.06 | 775 | 743 | 92.41 |
| | (c) | 97.44 | 96.00 | 484 | 767 | 92.36 |
| leaderless (3) | (a) | 96.76 | 94.45 | 255 | 447 | 96.19 |
| | (b) | 96.51 | 95.58 | 274 | 351 | 96.43 |
| | (c) | 97.71 | 96.42 | 180 | 285 | 95.52 |
| non-SD (4) | (a) | 96.56 | 96.93 | 409 | 363 | 96.65 |
| | (b) | 96.36 | 97.82 | 432 | 255 | 97.13 |
| | (c) | 97.73 | 95.47 | 270 | 551 | 94.35 |
| weak SD (1) | (a) | 97.43 | 92.32 | 93 | 293 | 93.80 |
| | (b) | 97.18 | 94.31 | 102 | 212 | 93.80 |
| | (c) | 98.04 | 96.10 | 71 | 144 | 94.49 |

(b) beats (a) on precision in every stratum (+0.5 to +2.0 points) and on
starts in all but high GC (−0.3, from *H. salinarum* and *T. bispora*), for
0.1–0.3 points of sensitivity. By the exit rule, β stays. Pooled, (b) now
matches Prodigal on verified starts (94.85 vs 94.87%), beats it on silver
starts (95.31 vs 93.73%) and on 3′ precision (96.40 vs 95.87%), and trails
it on 3′ sensitivity (96.30 vs 97.93%): 2,467 missed reference genes
against Prodigal's 1,378.

That miss gap is not about overlaps. The evaluator classifies a missed
gene by what overlaps it by more than 60 bp in the call: (b) misses 2,119
genes with nothing called over them (Prodigal 1,032; (a) 1,915), 276
under an opposite-strand gene (Prodigal 257) and 72 under a same-strand
gene (Prodigal 89). So a 200 bp tail-to-tail limit, as Prodigal's, has
little to win (at most part of the 276), and the gap is genes whose α is
too low to be called on their own, a Phase 3/5 matter (atypical genes,
threshold). β adds about 200 of these misses itself. Of the 169 reference
genes (a) calls and (b) does not, only 2 would overlap a gene of (b)'s call
by more than 60 bp and 9 by less; 83 have no gene of (b)'s call within 300
bp on either side, and 75 one nearer. A gene alone in a gap replaces one
far pair by two, so it pays one more far weight (−0.6 to −2.0): β has made
isolated weak genes harder to call. Tried (quickscore, pooled, full mode):
other offsets for β, which per gene act as a score threshold. Errors
(missed + false positives) and starts (verified / silver):

| β offset | missed | FP | sum | starts |
|---|---|---|---|---|
| none (α only) | 2,313 | 3,040 | 5,353 | 94.63 / 95.02 |
| mean over pairs (`-beta`) | 2,467 | 2,393 | 4,860 | 94.85 / 95.31 |
| far weights set to 0, rest as `-beta` | 2,493 | 2,408 | 4,901 | 94.85 / 95.17 |
| no centring | 2,370 | 2,627 | 4,997 | 94.88 / 95.31 |
| centred on the far pairs (far mean 0) | 2,341 | 2,744 | 5,085 | 94.78 / 95.32 |

The offset only moves along the sensitivity–precision curve (about 2.4
false positives per missed gene recovered); the mean over the pairs gives
the fewest errors, so it stays. Zeroing the far weights does not recover
the isolated genes (self-training moves the rest).

What the missed genes look like (`-beta` at `3bccbd0` on *E. coli*, Mtb,
*H. salinarum*, *C. crescentus*, *P. fluorescens*, *B. fragilis*,
*P. gingivalis*, *C. glutamicum*; each ORF's best candidate under the last
round's model, scored by component; a throwaway dump, not in the code):

| Reference genes | n | length | α | coding | per codon | start | context | length prior |
|---|---|---|---|---|---|---|---|---|
| called | 27,259 | 873 | +54.9 | +54.3 | +0.198 | +0.38 | +0.09 | +0.30 |
| missed, nothing called over them, Prodigal has them | 802 | 231 | −5.0 | −2.9 | −0.030 | +0.30 | −2.20 | +0.10 |
| missed, nothing over them, Prodigal misses them too | 597 | 162 | −11.0 | −5.9 | −0.111 | −0.82 | −2.82 | −0.50 |
| missed under a called gene (> 60 bp) | 189 | 306 | −11.7 | −8.1 | −0.106 | +0.30 | −2.25 | +0.31 |

(medians). Only 3% of the 802 have a positive α. They are short and look
non-coding to the coding model, and their start context costs another ~2
nats. They are also of another composition: their GC is 5–14 points below
that of the called genes on every genome but Mtb (*E. coli* 42 vs 52%,
GC3 43 vs 58%; *P. fluorescens* 52 vs 62%; *H. salinarum* 54 vs 68%;
*P. gingivalis* 38 vs 50%; *B. fragilis* 38 vs 44%; *C. glutamicum* 49 vs
55%; *C. crescentus* 63 vs 68%), the signature of horizontally transferred
genes, which the one coding chain, trained on the typical genes, scores as
background.

At the reference start (Prodigal's, on *E. coli*, *P. fluorescens*,
*H. salinarum* and *P. gingivalis*), the 583 reference genes that Prodigal
calls and startle misses score −12.2 nats of coding (median; −0.067 per
codon, 93% negative), against a start context of only −0.4: it is the
coding chain that rejects them. Prodigal's coding score is positive for
82% of them (+0.045 per codon, against +0.36 for the genes both call).
**Self-training narrows the chain**: of the *P. fluorescens* genes missed
in the end, the call holds 212 of 252 after round 1 (chain trained on the
seed, the `longest` baseline's ORFs ≥ 300 bp), 129 after round 2, 57 after
round 3 and 8 after round 5 (*E. coli*: 81, 74, 49, 10 of 134). Each round
the chain is trained on fewer atypical genes, scores them lower, and the
call drops more of them.

Tried (quickscore, 23 genomes, pooled, full mode; errors = missed + false
positives; starts verified / silver):

| Coding chain trained on | missed | FP | errors | starts |
|---|---|---|---|---|
| the call (`-beta`) | 2,467 | 2,393 | 4,860 | 94.85 / 95.31 |
| a two-class mixture (typical, atypical) on the call | *E. coli*: 6,384 genes called (4,118) | | | |
| the seed only (frozen after round 1) | 1,808 | 3,444 | 5,252 | 95.14 / 95.12 |
| the call and the seed genes whose stop it lacks | 1,851 | 2,892 | 4,743 | 95.09 / 95.56 |
| **the call and the seed** (`-seed`) | **1,894** | **2,734** | **4,628** | **95.13 / 95.55** |
| the call and the seed, without β (`-mix-length` + seed) | 1,791 | 3,589 | 5,380 | 94.66 / 95.22 |

The two-class coding mixture (a gene-level mixture of two chains, ln Σ π_k
P_k / P_bg, fitted by hard EM from the lowest-scoring 20% of the genes) is
not viable as a free model: the second class takes up non-coding and
shadow ORFs (42% of the genes on *E. coli*), the call then grows each
round, and fitting it from the second round on or fixing its share at 5%
still calls 5,798 or 4,908 genes on *E. coli*. The seed works instead: its
long ORFs hold the atypical genes from the start, and adding it to every
round's training set keeps them there. Genes in both sets count twice,
which does better than counting each once (4,628 against 4,743 errors).
The seed alone adds about as many false positives as it saves misses
(5,380 against 5,353 errors without β); with β, which removes most of
those, it is the best model so far: `--model
coding-start-context-mix-length-beta-seed`. Oracle mode is unchanged
(there the training set is the given stops already). Against `-beta`, per
genome (as above):

| Genome | sens. | prec. | FP | missed | starts |
|---|---|---|---|---|---|
| *E. coli* K-12 | 95.1 → 95.9 | 95.6 → 95.3 | 182 → 196 | 202 → 169 | 96.7 → 97.0 |
| *M. tuberculosis* | 96.2 → 96.8 | 90.9 → 89.6 | 374 → 439 | 148 → 126 | 90.5 → 91.1 |
| *R. denitrificans* | 96.3 → 97.1 | 97.8 → 97.6 | 86 → 95 | 149 → 116 | 96.6 → 97.5 |
| *H. salinarum* | 92.6 → 96.8 | 96.0 → 93.9 | 105 → 174 | 203 → 89 | 96.4 → 96.2 |
| *N. pharaonis* | 98.2 → 98.9 | 98.3 → 98.0 | 48 → 57 | 50 → 31 | 98.4 → 98.1 |
| *Synechocystis* | 97.2 → 97.3 | 94.3 → 94.6 | 212 → 201 | 102 → 98 | 93.8 → 94.0 |
| *B. subtilis* | 97.8 → 97.8 | 98.9 → 98.9 | 44 → 43 | 89 → 87 | – |
| *C. crescentus* | 92.9 → 93.8 | 95.0 → 94.4 | 182 → 207 | 267 → 230 | – |
| *M. genitalium* | 98.9 → 99.2 | 88.9 → 89.2 | 59 → 57 | 5 → 4 | – |
| *P. fluorescens* | 93.9 → 96.8 | 95.8 → 94.9 | 214 → 272 | 317 → 168 | – |
| *S. aureus* | 98.5 → 98.5 | 96.7 → 96.7 | 83 → 84 | 37 → 37 | – |
| *C. jejuni* | 97.1 → 97.1 | 94.2 → 94.5 | 96 → 91 | 46 → 46 | – |
| *B. fragilis* | 96.6 → 96.8 | 98.1 → 98.1 | 77 → 78 | 145 → 136 | 97.2 → 97.2 |
| *P. gingivalis* | 88.4 → 90.2 | 96.1 → 95.8 | 69 → 77 | 223 → 188 | 95.9 → 96.3 |
| *G. forsetii* | 98.9 → 99.0 | 98.1 → 98.1 | 65 → 67 | 36 → 34 | 96.9 → 96.9 |
| *F. psychrophilum* | 98.8 → 98.8 | 98.1 → 98.1 | 44 → 44 | 28 → 28 | 98.2 → 98.2 |
| *C. glutamicum* | 95.9 → 96.8 | 98.1 → 98.0 | 55 → 59 | 123 → 97 | 94.6 → 95.1 |
| *T. bispora* | 97.5 → 99.0 | 99.1 → 97.2 | 30 → 101 | 89 → 36 | 90.0 → 91.7 |
| *B. aphidicola* | 99.6 → 99.6 | 92.9 → 93.8 | 43 → 37 | 2 → 2 | 95.6 → 95.6 |
| *S. acidocaldarius* | 99.1 → 99.1 | 92.0 → 92.7 | 198 → 179 | 21 → 21 | 95.9 → 96.1 |
| *A. camini* | 98.4 → 98.6 | 98.6 → 98.5 | 23 → 24 | 26 → 22 | 94.3 → 94.8 |
| *P. abyssi* | 98.1 → 98.1 | 98.7 → 98.7 | 25 → 25 | 37 → 37 | 95.5 → 95.4 |
| *M. paludicola* | 96.0 → 97.0 | 97.4 → 95.9 | 79 → 127 | 122 → 92 | 92.4 → 91.8 |

Pooled, against Prodigal (benchmark at `3bccbd0` for Prodigal): misses
1,894 vs 1,378, false positives 2,734 vs 2,812, 3′ sensitivity 97.16 vs
97.93%, precision 95.95 vs 95.87%, starts 95.13 vs 94.87% verified and
95.55 vs 93.73% silver. The genomes that gain most recall (*H. salinarum*,
*T. bispora*, *M. paludicola*) also lose some precision: the seed's long
ORFs include some shadow and non-coding ones.

#### Overlaps of any length, learned (`-overlap`)

*Added 2026-12-20.* `--model coding-start-context-mix-length-beta-seed-overlap`
(`Features::any_overlap`; `src/overlap.rs`) drops the hard 60 bp limit on
overlaps after the first round. The first round, with β flat, keeps it (the
training wheels), so the call β is first learned from is not cluttered with
long overlaps. After that the only hard rule is the chain's own: no gene
within another (no shared end, no containment).

What it is for: on the reference annotations of the 23 genomes, 236 of
~66,000 consecutive gene pairs overlap by more than 60 bp (137 tandem, 76
tail to tail, 23 head to head; up to 446 bp), so 467 reference genes are in
such a pair. `-beta-seed` misses 121 of them, Prodigal (200 bp limit at
opposite-strand 3′ ends) 50.

The model, three parts, no bins or thresholds:

- **A learned distribution of overlap lengths**, per arrangement: the
  per-length counts of the previous round's call, shrunk towards one smooth
  shape `G`, a mixture of two geometric distributions (coupling overlaps and
  longer ones) fitted to the overlaps of all arrangements (head-to-head ones
  are a handful per genome, too few for a tail of their own). The shrinkage
  `c` maximizes the leave-one-out likelihood of the counts. `G` gives the
  tail beyond the longest overlap seen; the counts keep the sharp
  structure (the 4 bp `ATGA` spike; no tandem overlaps of a multiple of 3).
  Learned from the first round's limited call, `G` is fitted as truncated
  at 60 bp (EM, with the unseen overlaps filled in), and the lengths beyond
  take `G`'s own probability. β for an overlap of `o` bp is the log ratio of
  the pairs' expected share at that arrangement and length to the null's
  count at distance 0, extended flat to overlaps, so β's slope over overlaps
  is the distribution's. The spacing part of β is as before, with the null
  on distances ≥ 0.
- **Count shared bases once.** α sums each gene's coding evidence over its
  whole length, so two overlapping genes both claim the shared bases. For
  consecutive genes overlapping by `o` bp, the decoder takes off the smaller
  of the two genes' coding scores over those bases (in whole codons, from
  the ORFs' suffix scores), so the better of the two explains them. Still an
  exact first-order chain.
- **Leave one out in the probability itself.** β uses
  `(n_o − 1 + c·G(o)) / (V − 1 + c)`, not `n_o`: the next round re-scores
  mostly the same pairs, so with `n_o` each pair counts as evidence for
  itself.

The last two were not in the first version, and each was needed. With the
learned distribution alone, false positives went from 2,734 to 17,875
(*P. fluorescens* 272 → 5,397): antisense shadow ORFs nearly wholly inside
a real gene (median 94% of the shorter gene), which in high-GC genomes score
positive, entered once the limit was gone, and the learned tail grew round
after round to match (long-component mean 200–500 bp). The 60 bp limit had
been a crude guard against that double counting. Counting the shared bases
once brought them to 2,972 (misses 1,820). The rest was self-support: a
shadow called in one round was counted at its own length, so the next round
gave it about 1/V whatever the length (a 1,140 bp tail-to-tail overlap on
*H. salinarum* cost −2.45 nats). With leave-one-out: 2,721. The learned
long-overlap means are then 15 (*E. coli*) to 64 bp (*T. bispora*), and a
100 bp overlap costs −5.6 (Mtb, tail to tail) to −16 nats.

Against `-beta-seed` (benchmark at `f3630d7`, the same numbers as outside
Jug before it; 23 genomes, full mode, pooled): misses 1,894 → 1,841, false positives 2,734 → 2,721, 3′
sensitivity 97.16 → 97.24%, precision 95.95 → 95.97%; starts 3,813 / 4,008 →
3,813 / 4,012 verified (95.13 → 95.04%: the 4 genes found have wrong
starts), 17,726 / 18,551 → 17,747 / 18,570 silver (95.55 → 95.57%). Genes
gained through overlaps > 60 bp: 72 real, 59 false. The other models'
output is unchanged (checked on all 23 genomes). CPU time 0.86–1.6× that of
`-beta-seed` (median 1.18×; 0.51–2.4× pyrodigal's speed, median 1.20×,
slower on seven genomes), peak memory 63 → 86 MiB at most (suffix scores
kept for the ORFs with candidates); see Speed. Oracle mode is unchanged (β is
ignored there). Per genome (as above):

| Genome | sens. | prec. | FP | missed | starts |
|---|---|---|---|---|---|
| *E. coli* K-12 | 95.9 → 95.9 | 95.3 → 95.5 | 196 → 188 | 169 → 170 | 97.0 → 97.0 |
| *M. tuberculosis* | 96.8 → 97.3 | 89.6 → 89.3 | 439 → 457 | 126 → 105 | 91.1 → 90.7 |
| *R. denitrificans* | 97.1 → 97.2 | 97.6 → 97.6 | 95 → 94 | 116 → 113 | 97.5 → 97.1 |
| *H. salinarum* | 96.8 → 96.7 | 93.9 → 94.1 | 174 → 167 | 89 → 91 | 96.2 → 96.4 |
| *N. pharaonis* | 98.9 → 98.9 | 98.0 → 98.0 | 57 → 57 | 31 → 30 | 98.1 → 98.1 |
| *Synechocystis* | 97.3 → 97.5 | 94.6 → 94.7 | 201 → 199 | 98 → 91 | 94.0 → 94.0 |
| *B. subtilis* | 97.8 → 97.8 | 98.9 → 99.0 | 43 → 40 | 87 → 87 | – |
| *C. crescentus* | 93.8 → 93.9 | 94.4 → 94.4 | 207 → 207 | 230 → 228 | – |
| *M. genitalium* | 99.2 → 99.2 | 89.2 → 89.1 | 57 → 58 | 4 → 4 | – |
| *P. fluorescens* | 96.8 → 96.8 | 94.9 → 94.6 | 272 → 285 | 168 → 168 | – |
| *S. aureus* | 98.5 → 98.4 | 96.7 → 96.8 | 84 → 82 | 37 → 39 | – |
| *C. jejuni* | 97.1 → 97.3 | 94.5 → 94.4 | 91 → 93 | 46 → 44 | – |
| *B. fragilis* | 96.8 → 96.8 | 98.1 → 98.1 | 78 → 80 | 136 → 137 | 97.2 → 97.2 |
| *P. gingivalis* | 90.2 → 90.3 | 95.8 → 95.8 | 77 → 76 | 188 → 187 | 96.3 → 96.2 |
| *G. forsetii* | 99.0 → 99.0 | 98.1 → 98.4 | 67 → 56 | 34 → 34 | 96.9 → 96.7 |
| *F. psychrophilum* | 98.8 → 98.8 | 98.1 → 98.1 | 44 → 44 | 28 → 28 | 98.2 → 98.1 |
| *C. glutamicum* | 96.8 → 96.9 | 98.0 → 98.1 | 59 → 58 | 97 → 94 | 95.1 → 95.1 |
| *T. bispora* | 99.0 → 99.1 | 97.2 → 97.1 | 101 → 105 | 36 → 31 | 91.7 → 91.9 |
| *B. aphidicola* | 99.6 → 99.6 | 93.8 → 94.3 | 37 → 34 | 2 → 2 | 95.6 → 96.2 |
| *S. acidocaldarius* | 99.1 → 99.4 | 92.7 → 93.4 | 179 → 160 | 21 → 14 | 96.1 → 96.3 |
| *A. camini* | 98.6 → 98.7 | 98.5 → 98.6 | 24 → 23 | 22 → 21 | 94.8 → 94.9 |
| *P. abyssi* | 98.1 → 98.3 | 98.7 → 98.7 | 25 → 25 | 37 → 32 | 95.4 → 95.3 |
| *M. paludicola* | 97.0 → 97.0 | 95.9 → 95.7 | 127 → 133 | 92 → 91 | 91.8 → 91.9 |

Next for Phase 4: the false positives `-seed` adds on *H. salinarum*,
*T. bispora* and *M. paludicola* (a cleaner seed, e.g. without ORFs that
are another seed ORF's shadow?); second-order terms later. Not checked by
the first-order chain with `-overlap`: genes that are not consecutive but
overlap (the gene between them covered by both; design notes, "f r r").
Also open: the spacing part of β still has fixed bins (10 bp up to 300 bp,
one far weight); per-distance counts shrunk towards a smooth shape could
replace them as they did the overlap bins.

**The fraction of a gene that an overlap covers: looked at, not worth a term
(December 2026).** In the reference, real long overlaps cover a median 15%
of the shorter gene (90% cover < 40%), and their length does not depend on
the gene's (Spearman −0.04); the shadows in `-overlap`'s call cover more.
Of the shorter genes in its pairs overlapping by > 60 bp: ≤ 25% covered,
119 real / 20 false; 25–50%, 22 / 32; 50–80%, 6 / 22; > 80%, 3 / 12. So a
fraction term could at best remove about 66 false positives (2.4% of 2,721)
and would risk most of the 31 real genes beside them. Overlaps are no longer
where startle trails Prodigal: errors with a gene over them are 420 false
positives (Prodigal 422) and 299 misses (Prodigal 346), but misses with
nothing over them are 1,542 (Prodigal 1,032). The score parts of those
covered genes (a debug build that wrote them out, not committed): the false
ones score low (median 3–7 nats against 9–15 for the real ones at the same
coverage), mostly from weak coding evidence on the bases they do not share,
not from a start, context or length term. Counting shared bases once
(`decode_counting_once`) keeps the better frame's score, so it also forgives
the weaker frame's negative evidence on those bases; but that evidence is as
negative for the real covered genes (median −3 to −5 nats) as for the false
ones, so counting it would not separate them either.

**The misses with nothing over them (December 2026, `-overlap`, 23
genomes).** 1,466 reference genes with no called gene over them by > 60 bp
(the evaluator, which classifies a little differently, counts 1,542).
Scored by the final model (a debug build wrote out every candidate start of
the reference genes' ORFs in every round, scores ≤ 0 included):

- They are not just below the threshold. The best start's score: median
  −4.1 nats (10th–90th percentile −12.4 to −0.55); 63 score > 0 (lost to β
  in decoding), 347 in (−2, 0]. Lowering the threshold would not pay: the
  call's own genes scoring 0–2 are 611 false and 335 real.
- The coding score carries it: median −1.4 against +15.8 for the called
  real genes under 400 bp; the context adds −2.5 (+0.4 for those), start
  and length about 0. They are short (median 260 bp; called genes 834).
- Self-training drops most of them early: 799 were called in the first
  round (seed coding chain, flat priors), 615 last called in rounds 2–4,
  571 never.
- Prodigal or deeprok finds 857 of them (Prodigal 690, deeprok 731); 609
  neither (median 186 bp; 45% annotated as hypothetical, against 11% of the
  called genes). Prodigal's own scores show how it finds them: of those
  under 400 bp, coding score median 0.9 (its real genes 26.1, its false
  positives 2.8), carried by the start score (5.8; real 8.1, false 5.0).
  Within the start score, the RBS part sets them apart from Prodigal's
  false positives: median 3.1 (real 3.0, false 1.9), where startle's
  context term gives them −1.9 (those Prodigal or deeprok finds; −2.5 all
  misses). Named products: transposases, integrases, HNH
  endonucleases, restriction-modification and toxin–antitoxin genes,
  O-antigen glycosyltransferases: horizontally transferred genes.
- **A second coding class would not find them**, even an oracle one.
  Trained on the misses themselves (per genome, 2-fold cross-validated),
  as a codon chain or as plain codon usage, and mixed with the typical
  chain, it raises the genes < 600 bp with coding score > 0 from 176 to
  365–527 of the 615 that Prodigal or deeprok finds, but the intergenic
  ORFs (no reference gene over them) with coding score > 0 from about
  3,900 to 13,000–20,000 of 43,000. Short, AT-rich and atypical, these
  genes look like the intergenic DNA around them: their composition does
  not set them apart. (An earlier try, a free gene-level second class in
  self-training, likewise filled up with non-coding and shadow ORFs.)

So the gap to Prodigal in misses is genes whose composition gives little
evidence, and Prodigal does not pay for them in false positives: it misses
463 fewer genes than `-overlap` with 91 more false positives (2,812 against
2,721), so at the margin it ranks better. Not through the RBS: on the genes
only Prodigal finds (at its starts) against its own false positives, its
RBS score barely differs (median 2.5 against 2.2), and startle's context
term separates them as well (−1.5 against −3.2); the upstream GC of the
missed genes is that of the called ones (0.43). Through its coding score:
6.8 on those genes against −0.4 on its false positives, where startle's is
−3.1 against −0.5. Prodigal's includes a length factor, and a floor of half
of it for long ORFs (design notes, "Prodigal's length and short-gene
terms"): an ORF that runs long without a stop counts as coding whatever its
composition. startle's coding score has that stop-free evidence too (its
coding chain emits no stops, the background chain does), but composition
can swamp it.

**A stop-free coding class (being tried, December 2026).** A second coding
model with the background's composition that emits no stops: its log ratio
against the background is the stop-free evidence alone, `−ln(1 − P(stop |
previous codon))` per codon under the background chain (about +0.05 nats
per codon at 50% GC). A gene's coding score is the mixture
`ln(π·e^typical + (1 − π)·e^stop-free)`: a typical gene keeps its score, an
atypical one falls back to its stop-free evidence. Unlike the oracle
second class above, it has no composition of its own to learn. First test
(hack, π fixed by hand, quickscore, 23 genomes, pooled):

| π | missed | false pos. | starts verified / silver |
|---|---|---|---|
| none (`-overlap`) | 1,841 | 2,721 | 95.04 / 95.57 |
| 0.9999 | 1,623 | 2,747 | 95.20 / 95.65 |
| 0.999 | 1,556 | 2,800 | 95.12 / 95.65 |
| 0.99 | 1,434 | 3,524 | 95.07 / 95.13 |
| Prodigal | 1,378 | 2,812 | 94.87 / 93.73 |

At 0.99 *T. bispora* (72% GC) goes from 105 to 565 false positives, mostly
same-strand overlaps: in GC-rich genes the other frames of the same strand
rarely have stops, and the hack counts shared bases once only
approximately for the mixture. Next: learn π (watch self-support: genes
called through the class would count for it), count shared bases once
properly under the mixture, then benchmark.

### Phase 5: broaden

- Bring in the full verified-start set, the rest of the diversity panel and
  more StartLink+ genomes (startle-benchmarks `PLAN.md`, Datasets items 3–6).
- **Translation tables in earnest:**
  - test 4 and 25 against references;
  - **automatic table detection**: Prodigal has none (`-g` defaults to 11;
    `main.c` never compares tables). CheckM, CheckM2 and GTDB-Tk run
    Prodigal under 4 and 11 and pick 4 only if its coding density is
    > 0.05 higher and > 0.70; they never consider 25 (whose stops, and so
    genes, are those of 4). *Done (CheckM's rule as `-g auto`, December
    2026; renamed `-g 11,4`, and its density counts each covered base
    once, see below):* on the 23 benchmark genomes it picks 11 on every table-11
    genome and 4 on *M. genitalium*, with both `longest` and
    `coding-start-context-mix`. Densities (11 / 4): *M. genitalium*
    0.904 / 0.976 (`longest`), 0.798 / 0.953 (`-mix`); on table-11 genomes
    with `-mix`, table 4 is never higher by more than 0.004, and on
    high-GC genomes it is much lower (*T. bispora* 0.822 / 0.649), as the
    self-trained model learns little from merged genes. `longest` calls
    nearly every ORF (density ~0.96), so its gap is small (0.07 on
    *M. genitalium*, table 4 up to 0.03 higher on table-11 genomes).
    *Overlaps counted once (21 December 2026):* with `-overlap`, `-g auto`
    picked table 4 for 6,131 of 28,290 SPIRE MAGs that CheckM2 calls 11
    (with `-mix`, about 1 in 10,000): under the wrong table the model calls
    many long overlapping genes (TGA read through), and the density summed
    gene lengths, as CheckM does (summed / covered ≈ 1.10, up to 1.44; 1.00
    under the right table). Counting each covered base once, on 160 sampled
    MAGs: 59 of 60 such MAGs back to 11, 39 of 40 that both call 4 still 4.
    Even so, the covered density under the wrong table comes close to the
    right one's (median 0.886 vs 0.894), so the fixed 0.05 margin does the
    work: replace it by learned evidence (e.g. whether TGA is read through
    in conserved positions) when this is revisited. Renamed `-g 11,4`: the
    tables it chooses between, the first preferred.
    *Replaced by TGA readthrough (22 December 2026; `src/recoding.rs`):* the
    density gain did not separate the groups: on the SPIRE MAGs startle's
    false table-4 calls gained 0.050–0.097 and real table-4 genomes as
    little as 0.066, so no margin fixes it (removing TGA from the stops
    lengthens ORFs in non-coding DNA too, by an amount that depends on GC
    and the non-coding share). Now `-g 11,4` calls genes under table 11 and
    scores, with the genome's coding chain trained on that call, the
    in-frame stretch after each codon up to the next TAA/TAG: coding
    continues past TGA ends of a table-4 genome (they are internal Trp
    codons), as past internal TGG codons, and not past real stops, as past
    TAA/TAG ends. The two controls come from the genome itself; three
    models (table 11, table 4, mixed per contig) are compared by Bayes
    factors (beta-binomial per contig; π of the mixed model integrated).
    Table 4 is called only if chosen, so on table-11 genomes `-g 11,4` now
    costs what `-g 11` does (0.96×; it was 2.45×, as a table-4 run costs
    1.4× a table-11 one). On 3,239 SPIRE MAGs (`-overlap`, against Codetta;
    startle-benchmarks): all 604 firm table-4 and 100 table-25 MAGs table 4,
    0 of 2,497 table-11 MAGs (all 66 of the old rule's false table-4 calls,
    993 with a density gain near the margin, 1,438 at random), and none of
    Codetta's 38 weak table-4 calls (3–28 TGA columns). Gene length by stop
    codon was weaker evidence (table-11 calls in a table-4 genome are
    fragments whatever their stop). A first version with a free table-4
    rate above the TAA/TAG one called table 4 or mixed on 18 of 1,438
    random table-11 MAGs, from small differences between stop codons: the
    TGG control makes the table-4 model sharp. *Flagged* `mixed_code`: 7
    table-11 bins with table-4-like contigs (7–43% of the bases; ln BF
    29–340; two are among Codetta's weak table-4 calls: perhaps phages or
    contaminants that read TGA as Trp, not checked) and 32 table-4 genomes
    with 1–15% table-11-like bases (ln BF margins 0.2–25: contaminants, or
    readthrough varying between contigs). *Future:* table per contig.
    *Revised (22 December 2026), after all 30,415 SPIRE and 2,676 dog
    MAGs (startle-benchmarks):* table calls were right (0 false table 4
    of 28,255 Codetta table-11 MAGs; CheckM2 74), but 324 + 7 MAGs were
    flagged, most with ln BF margins below 3. Two causes fixed: (1) the
    stretch after an internal TGG ran to the next TAA/TAG, so in GC-rich
    genomes (most genes ending in TGA) past the gene's end; it now ends
    at the gene's own stop (median rate in the formerly flagged GC-rich
    MAGs 0.39 → 0.80). (2) Readthrough rates vary between contigs more
    than counting noise: the controls are now counted per contig and
    each is a Beta across contigs (pooled mean, κ by moments, capped at
    the pooled posterior's). On the 331 flagged MAGs: 214 still flagged,
    none of the table calls changed but one firm table-25 MAG (now 11,
    mixed, share 0.42); on the 3,239 validation MAGs flags 40 → 38, calls
    unchanged. What remains: table-4 genomes whose TGA ends continue a
    little less often than their TGG codons (≈0.91 vs 0.96: spurious
    TGA-ended genes in the table-11 call), which the mixed model absorbs
    (margins 0.1–10), and table-11 bins at margins below 3.
    *Revised again (same day), after the 51d1cfa run on all SPIRE MAGs
    (calls as before but for spire_mag_00173773, flags 324 → 220):* κ by
    moments had no prior, so it was noisy where a control has few counts
    (κ ≈ 0 for a table-4 MAG with 85 TGG codons over its contigs), and on
    P. abyssi (a plasmid with one TAA/TAG end, which continues) it was
    exactly 0, and the Bayes factors NaN. Now a contig's rate is
    `Beta(1 + κ r, 1 + κ (1 − r))`, uniform prior plus κ pseudo-counts at
    the pooled rate, updated by the contig's own control counts, with κ
    integrated over its posterior (prior uniform on `2 / (2 + κ)`). The
    own counts matter: integrating κ over a genome-wide Beta alone took
    complete genomes to |ln BF| ≈ 6 (one contig cannot show a spread, so
    the prior's dominates), and the `Beta(mean κ, (1 − mean) κ)` family
    turns U-shaped at small κ (the CLI test's synthetic table-4 genome,
    41/41 TGG, then went to 11). On the 3,451 validation genomes (3,239
    SPIRE, the 220 flagged, the reference genomes, the 7 flagged dog
    MAGs): no false table 4; firm table 4 604/604; table 25 170 → 172/174
    to 4 (spire_mag_00173773 back to 4); flags of the 220 → 178 (101 still
    with margins below 3), of the firm table-4 genomes 25 → 17; reference
    genomes with several replicons far more decisive (e.g. *S. aureus*
    502a ln BF −12 → −387, *C. glutamicum* −26 → −911). Cost: within run
    noise on the most fragmented MAGs (10,169 contigs: 22.1 vs 22.6–23.3 s).
    *Found on the way:* on GC-rich genomes the self-trained call can lock
    onto shadow frames. spire_mag_00907233 (GC 0.75, 97.8% complete):
    4,484 genes, of which only 1,190 share a 3' end with Prodigal's 3,360;
    2,407 are antisense to Prodigal genes and 852 in another frame on the
    same strand (median 1,056 and 543 bp), so even 100–200-codon stretches
    inside called genes score as coding only 75% of the time. Across SPIRE,
    406 MAGs get > 1.2× Prodigal's gene count and 228 lose > 10 points of
    CheckM2 completeness with startle's genes. A Phase 3/4 problem, not a
    recoding one: the coding chain's training (seed, background) on
    extreme-GC genomes. *Fixed (2026-12-22, `f4cee7d`):* replacing the greedy
    `longest` seed with exact weighted-interval DP over ORFs ≥ 300 bp scored by
    a universal codon-position frame score (`codon_frame_seed_score`, using
    each ORF's own GC) resolved 40/40 of the worst shadow-locked high-GC SPIRE
    MAGs (mean 3′ recall 40.5% → 96.9%, min 93.3%, prec 98.5%, gene-count ratio
    1.54× → 0.98×) without regressing table-4 or normal table-11 MAGs. Together
    with balanced upstream/downstream rival starts (`starts.rs`) and local
    dinucleotide stop probability in `-gen-stopfree`, the 23-genome pooled
    result moved to 3′ sens 97.52%, prec 96.88% (FN 1,650, FP 2,091, total
    errors 3,741 vs Prodigal 4,190 and deeprok 3,727), verified starts 95.46%
    (Prodigal 94.87%), silver starts 96.16% (Prodigal 93.73%), in 17.9 s
    single-thread wall time across all 23 genomes (pyrodigal 32.8 s).
  - *Future:* `-g 11,25`, the same choice with 25 for 4. They give the
    same genes (same stops and starts), so the only difference is in
    proteins (TGA: W in 4, G in 25): add it together with protein output.
    On 3,754 SPIRE MAGs (startle-benchmarks `PLAN.md`, "Translation-table
    detection on MAGs"), `coding-start-context-mix` agrees with CheckM2's
    call on the lineages known to use table 4 or 25 (all but 2 of 1,439
    table-25 MAGs) and on the related table-11 lineages, and rejects 71 of
    CheckM2's 109 table-4 calls elsewhere (large, fragmented, contaminated
    MAGs: likely false positives of the rule on Prodigal's calls);
    `longest` is too weak (misses 251 of the table-25 MAGs). Codetta runs
    as an independent check. Next: a likelihood-based rule instead of
    thresholds tuned on Prodigal, and table 25;
  - check whether recoded phages (TAG/TGA reassigned, e.g. crAss-like phages)
    need to be supported.
- Non-canonical starts (CTG, ATT, ATC) as low-prior candidates. Measure
  whether they help or only add false starts.
- High-GC and non-SD genomes: this is where design-notes expects the remaining
  errors, so improve α here (better RBS models, leaderless state, upstream
  features).
- Metagenomic mode: self-training on long contigs, and a bank of clustered
  pre-trained models for short ones (below, "Metagenomic mode").

### Phase 6: advanced

- Forward–backward posteriors per start, with a calibration metric.
- Soft EM, or CRF training on verified starts. Hold out whole genomes, ideally
  whole phyla.
- Second-order terms, if Phase 4 shows they could pay off.
- Performance work: memory layout, parallelism across contigs (rayon), and
  speed/memory comparison with Prodigal on large genomes and metagenomes.
- Python bindings (PyO3/maturin) if useful for the benchmark or for users.

## Speed

Single-worker timing run (startle-benchmarks, startle `f3630d7` built
with pixi's rustc 1.100.1, binary `5c7a7a8a91a51d49`, 2026-12-20, every
tool timed afresh on an otherwise idle machine; 23 genomes): each tool
runs 3 times in a row on each genome, and the median is kept. CPU time in
seconds (user + system). Wall time is within 1% of CPU time for Prodigal
and pyrodigal and within a few percent for startle (more only on runs
under 0.1 s); Balrog's CPU time is between 8% below and 4% above wall
time, and deeprok's up to 6% above, although it runs with `--threads 1`.
deeprok assumes table 11, so it is not run on *M. genitalium* (table 4).
`-context` is `coding-start-context`; `-mix`, `-length`, `-beta`,
`-beta-seed` and `-overlap` are `coding-start-context-mix` and its
successors (`-mix-length`, `-mix-length-beta`, `-mix-length-beta-seed`,
`-mix-length-beta-seed-overlap`). Speed is compared with pyrodigal, the
faster Prodigal implementation (identical output).

An earlier version of this table took the other tools' times from earlier
runs (2026-12-16/18); they were inflated 1.3–2.3×, probably because the
machine was busy then (pyrodigal: median 1.5×, total 51.9 s against 32.8 s
here; deeprok 2×). That made `-overlap` look 0.99–3.4× faster than
pyrodigal (median 1.87×). The startle times have not changed (median
ratio 1.00), nor have any tool's times on *M. genitalium*, which were
measured afresh both times.

| Genome | Mb | Prodigal | pyrodigal | Balrog | deeprok | `longest` | `atg` | `coding` | `coding-start` | `-context` | `-mix` | `-length` | `-beta` | `-beta-seed` | `-overlap` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *P. fluorescens* | 6.06 | 8.74 | 2.95 | 176 | 761 | 0.116 | 0.113 | 1.04 | 1.79 | 1.29 | 1.82 | 1.84 | 2.39 | 2.28 | 2.97 |
| *B. fragilis* | 5.37 | 9.63 | 2.93 | 111 | 673 | 0.11 | 0.103 | 0.648 | 1.2 | 1.04 | 1.32 | 1.64 | 1.38 | 1.62 | 1.82 |
| *E. coli* K-12 | 4.64 | 4.82 | 1.86 | 103 | 622 | 0.0991 | 0.0896 | 0.573 | 0.819 | 1.11 | 1.73 | 1.74 | 1.53 | 1.44 | 1.8 |
| *M. tuberculosis* H37Rv | 4.41 | 8.55 | 2.21 | 132 | 518 | 0.0917 | 0.0881 | 0.808 | 1.21 | 1.6 | 2.59 | 3.27 | 2.6 | 3.04 | 3.01 |
| *R. denitrificans* | 4.33 | 5.54 | 2.17 | 151 | 663 | 0.0871 | 0.0839 | 0.942 | 1.32 | 1.32 | 1.61 | 1.79 | 1.73 | 1.63 | 1.87 |
| *T. bispora* | 4.19 | 4.39 | 1.75 | 109 | 507 | 0.0834 | 0.0825 | 0.787 | 0.951 | 1.34 | 2.02 | 2.18 | 1.98 | 2.09 | 3.46 |
| *B. subtilis* | 4.04 | 3.98 | 1.55 | 81.9 | 554 | 0.0847 | 0.081 | 0.446 | 0.995 | 0.631 | 1.54 | 1.22 | 1.39 | 1.2 | 1.49 |
| *C. crescentus* | 4.02 | 4.11 | 1.59 | 95 | 389 | 0.0747 | 0.0767 | 0.554 | 0.595 | 0.796 | 1.09 | 1.35 | 1.42 | 1.49 | 1.72 |
| *Synechocystis* PCC 6803 | 3.95 | 3.9 | 1.51 | 105 | 535 | 0.0792 | 0.0775 | 0.505 | 0.622 | 0.834 | 1.31 | 1.34 | 1.41 | 1.47 | 1.81 |
| *G. forsetii* | 3.80 | 4.74 | 1.49 | 53 | 439 | 0.0803 | 0.0727 | 0.32 | 0.511 | 0.553 | 1 | 1.1 | 1.14 | 1.2 | 1.61 |
| *C. glutamicum* | 3.36 | 4.22 | 1.6 | 98.8 | 416 | 0.0712 | 0.076 | 0.506 | 0.659 | 0.811 | 1.27 | 1.17 | 1.78 | 1.27 | 1.55 |
| *M. paludicola* | 2.96 | 3.04 | 1.19 | 68.9 | 396 | 0.0616 | 0.0592 | 0.404 | 0.489 | 0.643 | 1.19 | 1.38 | 1.07 | 1.32 | 1.56 |
| *S. aureus* | 2.79 | 2.03 | 0.793 | 47 | 261 | 0.0595 | 0.0653 | 0.304 | 0.366 | 0.37 | 0.555 | 0.494 | 0.567 | 0.537 | 0.617 |
| *N. pharaonis* | 2.75 | 5.36 | 1.68 | 77.8 | 281 | 0.0606 | 0.0582 | 0.314 | 0.379 | 0.431 | 0.65 | 0.652 | 0.673 | 0.797 | 0.728 |
| *F. psychrophilum* | 2.72 | 3.31 | 1.06 | 38.7 | 315 | 0.0617 | 0.0614 | 0.257 | 0.42 | 0.351 | 0.586 | 0.655 | 0.61 | 0.646 | 0.66 |
| *H. salinarum* | 2.67 | 5.61 | 1.72 | 92.6 | 311 | 0.0531 | 0.0507 | 0.461 | 0.516 | 0.675 | 0.85 | 1.04 | 0.802 | 0.846 | 1.12 |
| *P. gingivalis* | 2.34 | 4.68 | 1.47 | 59.1 | 274 | 0.0489 | 0.0524 | 0.364 | 0.493 | 0.571 | 0.675 | 0.964 | 1.14 | 0.963 | 1.16 |
| *S. acidocaldarius* | 2.23 | 2.56 | 0.838 | 30.7 | 339 | 0.0503 | 0.0467 | 0.225 | 0.255 | 0.409 | 0.629 | 0.638 | 0.612 | 0.597 | 0.673 |
| *P. abyssi* | 1.77 | 1.43 | 0.59 | 36.4 | 185 | 0.0447 | 0.04 | 0.165 | 0.222 | 0.281 | 0.553 | 0.6 | 0.578 | 0.514 | 0.49 |
| *C. jejuni* | 1.64 | 1.12 | 0.485 | 24.2 | 200 | 0.0364 | 0.0361 | 0.126 | 0.166 | 0.192 | 0.326 | 0.3 | 0.306 | 0.322 | 0.289 |
| *A. camini* | 1.60 | 2.46 | 0.803 | 31.7 | 157 | 0.0361 | 0.0384 | 0.171 | 0.266 | 0.271 | 0.579 | 0.498 | 0.481 | 0.548 | 0.475 |
| *B. aphidicola* | 0.64 | 0.39 | 0.231 | 11 | 73.7 | 0.0281 | 0.0267 | 0.049 | 0.0681 | 0.094 | 0.105 | 0.131 | 0.134 | 0.128 | 0.154 |
| *M. genitalium* | 0.58 | 0.843 | 0.346 | 14.2 | – | 0.0261 | 0.0175 | 0.0604 | 0.0657 | 0.0837 | 0.15 | 0.19 | 0.136 | 0.112 | 0.143 |
| total (Mb/s) | 72.9 | 95.4 (0.763) | 32.8 (2.22) | 1747 (0.0417) | 8871 (0.00815) | 1.54 (47.2) | 1.5 (48.7) | 10 (7.27) | 14.4 (5.07) | 15.7 (4.64) | 24.1 (3.02) | 26.2 (2.78) | 25.8 (2.82) | 26 (2.8) | 31.2 (2.34) |

- `coding-start-context-mix-length-beta-seed-overlap`, the most accurate
  model, takes about the same total time as pyrodigal (31.2 s against
  32.8 s, 2.3 Mb/s); per genome it is 0.51–2.4× pyrodigal's speed (median
  1.20×). It is slower on seven genomes, six of them among the ten over
  3.4 Mb: *T. bispora* (3.46 s against 1.75 s, 0.51×), *M. tuberculosis*
  (3.01 s against 2.21 s, 0.73×), *M. paludicola* (0.76×),
  *Synechocystis*, *G. forsetii*, *C. crescentus* and *P. fluorescens*
  (0.99×). It takes 0.87–1.7× the time of `-beta-seed` (median 1.18×),
  which is 0.73–3.1×
  pyrodigal's speed (median 1.33×; slower on *M. tuberculosis*,
  *T. bispora* and *M. paludicola*). `-mix` is 0.85–2.6× (median 1.43×;
  slower on *M. tuberculosis* and *T. bispora*) and `coding-start-context`
  1.3–4.1× (median 2.3×). So the Phase 4 models are only as fast as
  pyrodigal: speed work (Phase 6, above) is now needed for a speed claim.
- Phase 4 costs little: `-mix-length` takes 0.79–1.4× the time of `-mix`
  (median 1.08×), `-mix-length-beta` 0.72–1.5× that of `-mix-length`
  (median 0.97×), training the coding chain on the seed 0.71–1.2× (median
  1.04×), and overlaps of any length 0.87–1.7× (median 1.18×: a wider
  window of predecessors in the decoder, and the shared-bases term). The
  mixture costs 1.1–2.4× `coding-start-context` (median 1.56×), and the
  start context 0.63–1.6× `coding-start` (median 1.23×).
- Most of the self-trained models' time is EM, and the number of rounds
  differs from model to model and genome to genome, so per-genome times
  do not grow smoothly with genome size or model complexity.
- The baselines are 8–34× faster than pyrodigal (median 19–21×), about
  50 Mb/s.
- pyrodigal is 1.7–3.9× faster than bioconda's Prodigal 2.6.3 (median
  2.6×), with identical output.
- Balrog takes 36–70× pyrodigal's time (median 54×; 11 s–3 min per
  genome). deeprok takes 167–411× (median 297×; 1.2–13 min per genome,
  2.5 h for the 22 genomes).
- Peak RSS (GNU time, without the benchmark's own memory): startle
  5.8–55 MiB up to `-mix-length`, 63 MiB with β, 86 MiB with `-overlap`
  (it keeps the coding suffix scores of the ORFs with candidates);
  Prodigal 16–169 MiB, pyrodigal 81–247 MiB, Balrog 1.9 GiB on every
  genome, deeprok 1.2–2.6 GiB.

## `startle --fast`

*Not scheduled yet. It can start any time after Phase 2, because the Phase 2
ORF enumeration is already a candidate fast mode. The motivation, and the
downstream benchmark that decides between the candidates, are in
startle-benchmarks (`PLAN.md`, "Downstream benchmark").*

This is not a separate program. It is a configuration of the same pipeline
that skips the expensive steps.

**Error profile ("fast-optimistic", `GOALS.md`).** Its output feeds homology
searches, so errors are not symmetric. False positives and starts that are
too long are acceptable: a few extra N-terminal residues barely change an
alignment, and a spurious protein mostly just finds no hit. Missed genes
and starts that are too short are not acceptable, because they lose real
hits. So the mode should prefer upstream starts (close to the `longest`
rule) and a lenient score threshold, as well as skipping work. The
downstream benchmark should score it the same way: 3′ sensitivity and
truncated starts count against it much more than precision does.

Candidates, fastest first:

1. **naive**: as SemiBin2, i.e. all six frames and no overlap resolution. This
   is the Phase 2 ORF enumeration without the greedy step.
2. **naive + overlap resolution**: the same as `startle-longest`.
3. **naive + a cheap coding filter**: a fixed, pre-trained codon or hexamer
   model, possibly binned by GC like Prodigal's meta models, with no
   self-training. Its main job is to drop shadow-frame ORFs.
4. **one round of self-training** instead of EM to convergence.

Each candidate is registered in the benchmark as a `startle-fast-*`
implementation. `--fast` becomes whichever candidates are on the Pareto front (downstream discrepancy
against total time), possibly as levels (`--fast=1..3`).

Output requirements this adds:

- **protein FASTA with Prodigal-compatible headers**
  (`>contig_N # start # end # strand # ...`), because several tools parse
  them; with it, `-g 11,25` (Phase 5, automatic table detection), as 4 and
  25 differ only in proteins;
- probably a **Prodigal-compatible CLI** (`-i -a -d -o -f -p -g -q`). Then a
  `prodigal` wrapper placed first on `PATH` lets us run tools unmodified, which
  also measures how the tool really behaves when used normally.

## Metagenomic mode

*Phase 5; plan written 2026-12-20; implemented and benchmarked 2026-12-23
(`0243f29`..`86606a4`). The fragment benchmark and deterministic bank builder
live in startle-benchmarks (`PLAN.md`, "Metagenomic mode: fragment benchmark").*

Short contigs carry too little sequence to self-train on. Inputs that are one
genome, MAGs included, stay in the normal mode: a MAG is a genome.

**What Prodigal does** (`-p meta`, v2.6.3, read from its code; the method is
in Hyatt et al. 2012, *Bioinformatics*, not in the 2010 paper):

- 50 complete training files, each from one RefSeq genome (archaea and
  bacteria, GC 29–70%, three *Mycoplasma* with table 4), compiled into the
  binary.
- Each FASTA record is handled alone: contigs are never pooled.
- Models outside a GC window around the contig's GC are skipped
  (`[0.885·gc − 0.010, 0.866·gc + 0.113]`: 43–55% at GC 50%).
- Each remaining model runs the full decoder, and the one whose best path
  scores highest wins. The translation table comes with the model, so it is
  chosen implicitly.
- Contigs under 3 kb get extra rules: internal genes with a coding score
  under 5 or shorter than 120 bp lose up to 7.5, scaled by
  (3000 − length)/2700, and edge genes get their own start handling.
- Earlier versions had 30, then 39 models, chosen by clustering, and a
  sampling phase that kept the 6 best; v2.6 replaced the sampling by the GC
  window.
- Many users self-train Prodigal on long contigs (often > 100 kb) and use
  `-p meta` only on the rest; CheckM2 uses `-p meta` on genomes under 100 kb.

**Implemented design (2026-12-23):**

1. **Additive sufficient-statistics export, pooling and compression**
   (`model.rs`, `examples/build_bank.rs`): `startle-model v1` / `startle-bank v1`
   export raw counts (`HexamerCounts`, `stop_counts`, `StartCounts`,
   `ContextStats`, `LengthCounts`, `AdjacencyCounts`) rather than log ratios,
   with transparent `.bank.gz` support via pure-Rust `flate2`. `TrainedModel::pool`
   scales each cluster member to equal weight (1,000 genes) and aligns 2-class
   upstream context mixtures by cross log-likelihood. `OverlapDist` (`overlap.rs`)
   clamps `(n − 1).max(0)` and evaluates tail terms in log space so fractional
   pooled/scaled counts stay finite.
2. **Exact semi-Markov partial-gene boundaries** (`length.rs`, `predict.rs`):
   single-edge partials (`open_5p` or `open_3p`) score `ln P(L ≥ codons)`
   instead of `ln(P(L ≥ codons) / E[L])` (removing a ~5.6-nat over-penalty),
   and contig-spanning partials (`open_5p && open_3p`) score
   `ln E[(L − codons)_+]`. On the oracle-model fragment condition (Condition 2),
   this lifted 500 bp partial sensitivity from 87.8% to 96.0% with no change on
   complete genomes.
3. **Joint semi-Markov log-likelihood model selection** (`predict_with_bank`):
   for each contig, every candidate model scores
   `ln_pi_ig + seq.len() * ln(1 − q) + bg_log_lik + dp_score`, where
   `bg_log_lik` is the reverse-complement-invariant 6-frame average codon-chain
   background log-likelihood matching `CodingModel`'s denominator. Per-contig
   sparse 6-frame background counts (`BgContigCounts`) and per-ORF dinucleotide
   counts (`OrfLocalCounts`) are precomputed once per contig rather than once
   per bank model.
4. **Empirical Bayes MAP adaptation replaces hard single-contig self-training**
   (`adapt_contig`, `HexamerCounts::model_adapted`, `ContextStats::adapt_with`):
   single-contig pure self-training still lagged even at 100–200 kb (e.g.
   100 kb: 97.3% sens / 91.1% prec / 85.8% ver) because 4,096 hexamers +
   2-class context are too data-hungry for ~100–200 genes. Instead,
   `TrainedModel::pool` estimates per-cluster Empirical Bayes conjugate prior
   strengths (`EmpiricalPrior`: per-row Dirichlet-multinomial concentration
   summed across the 64 coding transition rows, start-codon concentration,
   variance-weighted 30-slot upstream context concentration, and Normal–Normal
   length concentration) directly from within-cluster member dispersion — with
   no fixed gene-count cutoff or manual prior strength. On any contig with at
   least one complete gene (0 complete genes is a no-op for starts/lengths),
   `adapt_contig` runs up to 3 MAP-EM rounds counting all predicted genes'
   coding bodies (including partials), updating the coding chain directly
   against the un-diluted pooled cluster distribution (`model_adapted`) and
   iterating `ContextStats::adapt_with` to convergence. At 100–200 kb this
   matches or beats the oracle full-genome model on 3′ F1 while staying smooth
   down to 500 bp.
5. **Deterministic 50-model clade-held-out bank & GC pre-filter**
   (`bench/bank.py` in startle-benchmarks): 1,120 HQ SPIRE genomes (all 23
   benchmark GTDB families strictly excluded) clustered separately by
   domain/code (`34` Bacteria t11 + `10` Archaea t11 + `3` Mollicutes t4 +
   `3` Patescibacteria t25 = 50 models) via deterministic PAM BUILD on coding
   hexamer JSD + GC-orthogonal upstream motif PWM distance + start JSD. Across
   23 genomes, 99% of winners lie within `|model_gc − contig_gc| ≤ 0.094` even
   at 500 bp (`≤ 0.074` at 10 kb), so `--meta` defaults to `--bank-gc-window
   0.12` (always retaining the closest model per translation table). Binary
   `.bank.gz` files are kept out of git (`*.bank`, `*.bank.gz` gitignored);
   `--meta` loads the bank from `--load-bank PATH` or `STARTLE_BANK`.

**23-genome out-of-family fragment benchmark (`startle --meta` with Empirical
Bayes adaptation vs `pyrodigal -p meta`; all 23 benchmark GTDB families held
out from startle's bank):**

| Length | `k=50` EB (F1 / ver / sil) | `k=100` EB (F1 / ver / sil) | `pyrodigal -p meta` (F1 / ver / sil) |
|---:|---|---|---|
| 500 bp | **95.62** / 93.21 / **94.84** | **95.72** / **94.57** / **94.74** | 94.15 / 94.51 / 92.92 |
| 2 kb | **96.43** / 91.72 / **94.91** | **96.51** / **93.94** / **94.86** | 95.76 / 93.38 / 92.73 |
| 10 kb | **97.01** / 91.33 / **94.96** | **97.08** / **94.18** / **94.91** | 96.46 / 93.45 / 92.86 |
| 50 kb | **97.18** / 92.68 / **95.35** | **97.21** / **94.65** / **95.22** | 96.80 / 93.29 / 93.00 |
| 200 kb | **97.36** / **94.50** / **95.66** | **97.35** / **95.10** / **95.70** | 96.89 / 93.41 / 93.16 |

Sweeping `k = 15, 25, 35, 50, 75, 100, 150` across all 23 genomes showed 3′ F1
saturating quickly (95.53% at `k=15` to 95.72% at `k=100` at 500 bp), while
`k=100` (2.39 MB, 1.55 Mb/s single-thread on 50 kb *E. coli* vs `pyrodigal -p
meta` 0.42 Mb/s) beat `pyrodigal -p meta` on every metric at every length. A
larger held-out MAG sweep on HPC is planned to choose the final default `k`
without single-genome cluster-boundary variance.

**Open items for metagenomic mode:**

- Distribution of a versioned default bank (release artifact or build-time
  embedding once the bank recipe is frozen; kept out of git during iteration).
- Realistic assembly contig-length distributions, mixed-community/phage stress
  tests, and Table-25 fragment evaluation.
- Closing the remaining ~1.3–2.2 pt verified-start gap on 0.5–10 kb fragments
  (mostly non-SD mid-GC `synech_6803` and >65% GC haloarchaeal `hsal_r1`, where
  the SPIRE-only held-out pool is sparse).
- Stretch goal: habitat-restricted banks (gut, soil, marine…) if benchmarks
  show a gain.

### Multi-contig heterogeneity detection and per-contig adaptation (genomics mode)

In genomics mode on multi-contig inputs (`M >= 2`, on by default; disable with
`--no-contig-adapt`, inspect per-contig Bayes factors with `--contig-stats`),
`src/heterogeneity.rs` detects contigs that do not match the bulk genome model
(divergent plasmids/chromids or MAG contamination), refits the host model on
concordant contigs, and adapts discordant contigs via James-Stein Empirical
Bayes MAP-EM (`adapt_contig_core`). Scale-matched intra-contig dispersion
(Kleinman weighted Dirichlet-multinomial MoM) avoids flagging normal bacterial
operons/GC skew, and exact DM log-Bayes-factors across canonical 4-mers, coding
sense codons, and confident start/upstream context are combined by equal-prior
model averaging with hierarchical mixture posteriors over `pi in (0, 1)`.

Benchmarked across three suites:
- **23 complete reference genomes**: 0/16 single-contig genomes changed; −25
  total errors (`3,743 → 3,718`, F1 `97.20 → 97.22%`), led by `hsal_r1`
  (+0.26 F1, −16 ERR, verified starts `96.0 → 96.4%`, all 4 lower-GC plasmids
  detected) and `synech_6803` (+0.10 F1, −7 ERR).
- **Clean fragmented MAGs (23 chromosomes at 20 kb and 50 kb)**: only 2.73%
  (20 kb) / 1.77% (50 kb) of contigs flagged (genomic islands/prophages), with
  −40 ERR (20 kb, F1 `97.36 → 97.39%`) and −21 ERR (50 kb, F1 `97.39 → 97.40%`).
- **11 synthetic contaminated MAGs** (10–20% contamination, 20–50 kb, covering
  different-GC, same-GC different-phylum, same-phylum, and table-11+table-4):
  **0.962–1.000 AUROC** (100% contaminant recall on 9/11 scenarios), up to
  **+4.78 F1** on divergent contaminant contigs (`mtb_h37rv + saur_502a`, 50 kb)
  and **+0.17–0.26 F1** on the cleaned host.

## Complexity to handle, and when

| Issue | Phase | Notes |
|---|---|---|
| Translation tables 11 / 4 / 25 (stop and start sets as data) | 2 | design in from the start |
| Automatic table detection | 5 | `-g 11,4` (was `-g auto`): TGA readthrough in the table-11 call against TAA/TAG and TGG controls, Bayes factors, mixed bins flagged (was CheckM's coding-density rule); tested on SPIRE MAGs; table per contig; `-g 11,25` with protein output |
| Recoded phages | 5 | decide whether in scope |
| Selenocysteine / pyrrolysine readthrough | — | out of scope; excluded from references, counted |
| Programmed frameshifts, pseudogenes | — | out of scope; excluded from references |
| Circular replicons, genes spanning the origin | 2 | |
| Contig edges and partial genes | 2 | GFF `partial` attribute; needed for metagenomes |
| Ambiguous bases / N runs | 2 | no ORF may span a long N run |
| Multi-contig drafts: pooled training | 3 | |
| Minimum gene length; short genes | 2–3 | 90 bp to start; revisit for sORFs |
| Non-canonical start codons | 5 | |
| Leaderless / non-SD initiation | 3, 5 | "no RBS" state in α |
| rRNA/tRNA regions producing false ORFs | 5 | measure first; masking is optional |
| Metagenomic mode (no per-genome training) | 5 | implemented (`--meta`, `--load-bank`, `STARTLE_BANK`): deterministic bank, joint semi-Markov log-likelihood selection, GC pre-filter (0.12), threshold-free Empirical Bayes MAP-EM adaptation |
| Posteriors / confidence output | 6 | |
| Protein FASTA with Prodigal-compatible headers | `--fast` | implemented (`-a`/`--faa`, `-d`/`--fna`, tables 11/4/25, Prodigal headers; 0/3,834 AA mismatches vs pyrodigal on *E. coli*) |
| Prodigal-compatible CLI (drop-in on `PATH`) | `--fast` | implemented (`startle prodigal` + busybox `argv[0] == "prodigal"` dispatch: `-i -o -a -d -f gbk\|gff\|sco -p single\|meta -g -c -m -n -q -t -v`) |
| ORF translation modes (`fna2faa`, `fq2faa`) | after 4 | define first: six frames or stop-to-stop ORFs; close to `--fast` "naive"; reads are mostly partial genes |
| smORF mode | after 6 | needs calibrated posteriors and a smORF truth set (e.g. Ribo-seq); lower length cut-off plus threshold |
| Subcommand CLI (`predict`, `prodigal`, `bank`; future `translate`, `smorfs`) | after 4 | implemented (`predict`, `prodigal`, `bank build`/`info`) |
| Compressed input/output (gzip/bzip2/xz/zstd) | after 4 | implemented (`src/compress.rs`; FASTA, outputs and banks): pure-Rust crates only; input by magic bytes, output by extension |
| Directory (batch) input | after 4 | file = one genome, directory = many genomes; parallel across genomes |
| Python bindings | 6 | consider mirroring pyrodigal's `GeneFinder` API |
| WASM build | after 6 | constrains code now: pure Rust, I/O-free library (`CLAUDE.md`) |

## Open questions

- Circular replicons: genes spanning the origin are not built (Prodigal
  does not build them either). Add `--circular`? The benchmark has no
  topology information, though its evaluator accepts such genes.
- Output: GFF3 with per-gene scores (α, column 6), protein FASTA with
  Prodigal-compatible headers. Still open: calibrated confidences (α
  overstates the evidence: 67% of calls at 2–3 nats are reference genes) and
  how sure each start is.
