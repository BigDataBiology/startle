# Roadmap

*Split out of the original `PLAN.md` on 2026-12-15. See `GOALS.md` for the aim
and `docs/design-notes.md` for the modelling background.*

Every step is scored with the benchmark in
[startle-benchmarks](https://github.com/luispedro/startle-benchmarks), which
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

Results from the benchmark (startle-benchmarks, full run of all 13 genomes,
startle `fb069c8`), full mode, start accuracy on verified starts:

| Genome | `longest` | `atg` | Prodigal | Balrog |
|---|---|---|---|---|
| E. coli K-12 | 63.7% | 75.0% | 97.7% | 80.7% |
| *M. tuberculosis* H37Rv | 58.9% | 57.9% | 89.0% | 73.9% |
| *R. denitrificans* | 60.4% | 76.9% | 95.1% | 80.2% |
| *H. salinarum* | 49.8% | 80.8% | 97.2% | 71.3% |
| *N. pharaonis* | 64.6% | 86.7% | 98.4% | 71.1% |

On the silver starts (StartLink+), `longest` / `atg` / Prodigal / Balrog:
*B. fragilis* 80.6 / 91.4 / 94.2 / 78.3%, *C. glutamicum* 73.8 / 72.5 /
92.6 / 80.8%, *S. acidocaldarius* 84.5 / 76.2 / 94.1 / 83.6%. 3′ sensitivity
of the baselines is 51–98% and precision 37–68% (Prodigal: 94–99% and
90–98%): greedy overlap resolution keeps many long spurious ORFs, mostly
in high-GC genomes. On *M. genitalium*, table 11 instead of 4 gives 1564
instead of 657 genes (median length 207 vs 675 bp), and with table 4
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

Status (2026-12-16): steps 1–2 are done, each its own `--model` variant,
and benchmarked (startle-benchmarks, startle `925ced7`), and so is a feature
not in the original plan, the start context:

- step 1, coding potential (`--model coding`): an in-frame LLR of a
  first-order Markov chain on codons, `ln P(c_1) + Σ ln P(c_{j+1} | c_j)`,
  coding against an all-frames background, both from hexamer counts;
  self-trained (hard EM, at most 5 rounds) from the `longest` baseline's
  genes ≥ 300 bp. In full mode every (start, stop) pair is a candidate and
  the decoder is the exact weighted interval DP.
- step 2, start-codon priors (`--model coding-start`): per codon type,
  `ln P(type | gene start) − ln P(type | other candidate start of a gene's ORF)`,
  added to the coding score; learned in the EM loop from the second round
  on (flat in the first, as the seed's starts are the `longest` rule's).
- start context (`--model coding-start-context`): a position-specific base
  model of the 30 bp before and the 15 bp after the start codon, per offset
  `ln P(base | gene start) − ln P(base | other candidate start of a gene's ORF)`,
  summed and centred on the training starts' mean; learned like the start
  prior. Like Prodigal's upstream-composition score, it subsumes much of
  what an RBS model would see, but needs no motif.

Ablation so far, full mode, start accuracy on verified starts (startle
`5d0f991`, benchmark of 2026-12-16; column "hexamer sum": `coding-start`
with the first coding score, the sum of hexamer LLRs, startle `1053eaa`;
column "+ context": `coding-start-context`; deeprok 0.1.3 for comparison):

| Genome | `atg` | `coding` | `coding-start` | (hexamer sum) | + context | Prodigal | deeprok |
|---|---|---|---|---|---|---|---|
| E. coli K-12 | 75.0% | 76.8% | 83.7% | 78.7% | 94.9% | 97.7% | 98.0% |
| *M. tuberculosis* H37Rv | 57.9% | 65.8% | 77.2% | 72.8% | 83.1% | 89.0% | 94.7% |
| *R. denitrificans* | 76.9% | 70.6% | 81.7% | 78.5% | 94.3% | 95.1% | 98.1% |
| *H. salinarum* | 80.8% | 82.8% | 93.2% | 89.8% | 91.3% | 97.2% | 96.8% |
| *N. pharaonis* | 86.7% | 88.6% | 93.3% | 92.4% | 96.5% | 98.4% | 99.0% |
| pooled (2841 genes) | 72.9% | 75.4% | 84.6% | 80.8% | 91.4% | 95.0% | 97.1% |
| silver, pooled (6537) | 82.8% | 67.8% | 79.7% | 72.7% | 94.3% | 93.7% | 97.2% |

Silver per genome, `atg` / `coding` / `coding-start` (hexamer sum) /
`coding-start-context` (Prodigal; deeprok):
*B. fragilis* 91.4 / 61.9 / 77.2% (68.6%) / 96.5% (94.2%; 97.7%),
*C. glutamicum* 72.5 / 68.0 / 78.8% (71.4%) / 92.2% (92.6%; 97.2%),
*S. acidocaldarius* 76.2 / 83.0 / 87.9% (85.5%) / 91.9% (94.1%; 96.0%).

Since `97aacbb` (the first benchmark of the start context), two changes
moved these numbers by less than a point each: the start-codon weights are
centred (`7185ec5`; 3′ precision up by 0.3–3.6 points), and both learned
start features contrast the chosen starts with the *other* candidates of
their ORFs, not all of them (`5d0f991`).

- **Finding genes:** coding potential fixes most of the baselines' 3′
  problem: `coding-start` sensitivity 94–99.6% (Prodigal 94–99%), precision
  76–95% (baselines 37–68%; Prodigal 90–98%). The start prior raises
  precision by up to 3.4 points, the start context by up to 18 (*B.
  fragilis* 76.0 → 94.9%, *B. subtilis* 81.4 → 96.6%): `coding-start-context`
  precision 84–97%, sensitivity 93–99% (0–1.6 points below `coding-start`).
- **Starts:** the start prior adds 5–14 points everywhere, in oracle-stop
  mode too (E. coli 77.1 → 84.3%), removing too-long and too-short starts
  (E. coli 81 / 97 → 42 / 84; *B. fragilis* silver 246 / 991 → 111 / 673). The
  errors left are mostly **too short** (Mtb: 34 too long, 126 too short):
  the coding score still favours a
  downstream start. So `coding-start` is still *below* the `atg` baseline
  on the silver set, by far on *B. fragilis* (non-SD).
- **Start context** fixes most of that: +7 to +20 points everywhere but
  *H. salinarum* (−1.7), and above Prodigal on the silver set pooled (94.3
  vs 93.7%; *B. fragilis* 96.5 vs 94.2%), though still below it on the
  verified set (91.4 vs 95.0%). Too-short starts drop (E. coli 84 → 14, Mtb
  126 → 43, *B. fragilis* silver 673 → 73); too long are now the larger
  error in Mtb (74 too long, 43 too short) and *H. salinarum* (41 / 5; it was
  17 / 21), both GC-rich with many leaderless genes. Centring the weights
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
  accuracy with the start prior (column "hexamer sum" above) and changed
  3′ metrics little (sensitivity up by up to 1.7 points, precision −1.3 to
  +2.4). More EM rounds (15) or seeding the start prior from the `atg`
  rule changed little (≤ 1.6 points).
- **deeprok** (a neural gene finder with a per-genome start ranker;
  Xu, Li & Shaw 2026) is the strongest start predictor on these genomes:
  97.1% verified and 97.2% silver pooled, above Prodigal on every genome
  but *H. salinarum* (96.8 vs 97.2%), and 3′ precision 93.9–98.2%. It may have
  seen some of these genomes or close relatives in training. It takes
  about half an hour of CPU per genome.
- **Start weights are too weak in GC-rich genomes:** doubling them (a test
  knob, not committed) raises Mtb from 82.7 to 86.8% and *H. salinarum*
  from 91.3 to 94.9%. The cause is self-training: in Mtb the predicted
  starts are ATG 53 / GTG 37 / TTG 10%, against 67 / 30 / 3% in the
  verified set, and the weights learned from those predictions settle at
  that biased point. A fix needs evidence outside the model's own labels
  (training starts on confident genes only; a positional prior; RBS).
- A genome takes 0.07–0.8 s of CPU time, 2.4–5× the baselines (see
  "Speed" below).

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

### Phase 5: broaden

- Bring in the full verified-start set, the rest of the diversity panel and
  more StartLink+ genomes (startle-benchmarks `PLAN.md`, Datasets items 3–6).
- **Translation tables in earnest:**
  - test 4 and 25 against references;
  - decide on **automatic table detection**, e.g. decode under 11 and 4 and
    compare coding density and gene-length distributions. Check what Prodigal
    does here (`main.c`) before designing our own;
  - check whether recoded phages (TAG/TGA reassigned, e.g. crAss-like phages)
    need to be supported.
- Non-canonical starts (CTG, ATT, ATC) as low-prior candidates. Measure
  whether they help or only add false starts.
- High-GC and non-SD genomes: this is where design-notes expects the remaining
  errors, so improve α here (better RBS models, leaderless state, upstream
  features).
- Metagenomic fragments: decide between Prodigal-style pre-trained model bins
  and training on pooled contigs.

### Phase 6: advanced

- Forward–backward posteriors per start, with a calibration metric.
- Soft EM, or CRF training on verified starts. Hold out whole genomes, ideally
  whole phyla.
- Second-order terms, if Phase 4 shows they could pay off.
- Performance work: memory layout, parallelism across contigs (rayon), and
  speed/memory comparison with Prodigal on large genomes and metagenomes.
- Python bindings (PyO3/maturin) if useful for the benchmark or for users.

## Speed

Single-worker timing run (startle-benchmarks, startle `1053eaa`,
2026-12-15): each tool runs 3 times in a row on each genome, and the
median is kept. CPU time in seconds (user + system; wall time is within
a few percent, because every tool here runs on one thread, except Balrog,
which is up to 8% above wall time):

| Genome | Mb | Prodigal | pyrodigal | Balrog | `longest` | `atg` | `coding` | `coding-start` |
|---|---|---|---|---|---|---|---|---|
| *P. fluorescens* | 6.06 | 11.5 | 3.85 | 244 | 0.17 | 0.16 | 0.78 | 0.82 |
| *B. fragilis* | 5.37 | 12.3 | 4.02 | 155 | 0.16 | 0.15 | 0.61 | 0.61 |
| E. coli K-12 | 4.64 | 6.77 | 2.72 | 144 | 0.13 | 0.12 | 0.54 | 0.58 |
| *M. tuberculosis* H37Rv | 4.41 | 12.0 | 2.88 | 179 | 0.12 | 0.12 | 0.60 | 0.61 |
| *R. denitrificans* | 4.33 | 7.27 | 2.83 | 223 | 0.13 | 0.12 | 0.56 | 0.58 |
| *B. subtilis* | 4.04 | 5.04 | 2.04 | 114 | 0.12 | 0.11 | 0.42 | 0.46 |
| *C. crescentus* | 4.02 | 5.25 | 2.15 | 132 | 0.11 | 0.10 | 0.48 | 0.48 |
| *C. glutamicum* | 3.36 | 5.33 | 2.10 | 144 | 0.11 | 0.10 | 0.40 | 0.41 |
| *S. aureus* | 2.79 | 2.53 | 1.07 | 67 | 0.09 | 0.09 | 0.26 | 0.27 |
| *N. pharaonis* | 2.75 | 6.79 | 2.36 | 106 | 0.08 | 0.08 | 0.35 | 0.34 |
| *H. salinarum* | 2.67 | 7.12 | 2.35 | 126 | 0.08 | 0.08 | 0.32 | 0.33 |
| *S. acidocaldarius* | 2.23 | 3.27 | 1.15 | 42 | 0.07 | 0.07 | 0.20 | 0.22 |
| *M. genitalium* | 0.58 | 1.05 | 0.47 | 20 | 0.02 | 0.03 | 0.07 | 0.07 |
| total (Mb/s) | 47.3 | 86 (0.55) | 30 (1.6) | 1696 (0.03) | 1.4 (34) | 1.3 (35) | 5.6 (8.4) | 5.8 (8.2) |

- `coding-start` is 9–22× faster than Prodigal (median 14×) and faster
  than pyrodigal (4–7×); the baselines are 28–97× faster than Prodigal
  (median 54×). The self-trained models cost 2.4–5× the baselines
  (median 4×).
- pyrodigal is 2.2–4.2× faster than bioconda's Prodigal 2.6.3 (median
  2.6×), with identical output.
- Balrog takes 13–31× Prodigal's time (median 21×; 20 s–4 min per genome).
- Peak RSS: Balrog 1.9 GiB on every genome, pyrodigal 83–248 MB, Prodigal up
  to 169 MB, startle-coding up to 55 MB. The benchmark's measurement counts
  the Python parent's memory at fork (about 43 MB), so smaller values only
  give an upper bound: the baselines use less than 43 MB.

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
  them;
- probably a **Prodigal-compatible CLI** (`-i -a -d -o -f -p -g -q`). Then a
  `prodigal` wrapper placed first on `PATH` lets us run tools unmodified, which
  also measures how the tool really behaves when used normally.

## Complexity to handle, and when

| Issue | Phase | Notes |
|---|---|---|
| Translation tables 11 / 4 / 25 (stop and start sets as data) | 2 | design in from the start |
| Automatic table detection | 5 | compare with Prodigal's behaviour |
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
| Metagenomic mode (no per-genome training) | 5 | |
| Posteriors / confidence output | 6 | |
| Protein FASTA with Prodigal-compatible headers | `--fast` | needed by CheckM2/GUNC/RGI/eggNOG-mapper |
| Prodigal-compatible CLI (drop-in on `PATH`) | `--fast` | lets tools run unmodified; with subcommands, select it when invoked as `prodigal` (busybox-style) |
| ORF translation modes (`fna2faa`, `fq2faa`) | after 4 | define first: six frames or stop-to-stop ORFs; close to `--fast` "naive"; reads are mostly partial genes |
| smORF mode | after 6 | needs calibrated posteriors and a smORF truth set (e.g. Ribo-seq); lower length cut-off plus threshold |
| Subcommand CLI (`translate`, `predict`, `smorfs`) | after 4 | update `bench/impls.py` when it lands |
| Compressed input/output (gzip/bzip2/xz/zstd) | after 4 | gzip input works; others via pure-Rust crates only; input by magic bytes, output by extension |
| Directory (batch) input | after 4 | file = one genome, directory = many genomes; parallel across genomes |
| Python bindings | 6 | consider mirroring pyrodigal's `GeneFinder` API |
| WASM build | after 6 | constrains code now: pure Rust, I/O-free library (`CLAUDE.md`) |

## Open questions

- Output: GFF3 only, or also protein FASTA and per-gene score tables?
  The downstream benchmark needs protein FASTA with Prodigal-compatible
  headers; per-gene scores are still open.
