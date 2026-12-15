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

Status (2026-12-15): ORF enumeration and both baselines are done
(`--model longest|atg`; overlaps of up to 60 bp allowed on either strand).
A first standalone evaluation with the benchmark's evaluator, start accuracy
on verified starts, `longest` / `atg` (Prodigal): E. coli 64% / 75% (98%),
*M. tuberculosis* 59% / 58% (89%), *R. denitrificans* 60% / 77% (95%),
*H. salinarum* 50% / 81% (97%), *N. pharaonis* 65% / 87% (98%). 3′
sensitivity 51–97%, precision 37–68%. On *M. genitalium*, table 11 instead
of 4 gives 1564 instead of 657 genes (median length 207 vs 675 bp). Not done
yet: circular replicons.

Oracle-stop mode (`--stops`) is done too: one gene per given stop, its start
by the `--model` rule. Given the stops of all reference, verified and silver
genes, every verified and silver stop gives a gene, and start accuracy is
within about 3 points of full mode (the rules are per ORF; only which genes
are found differs).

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

Status (2026-12-15): step 1, coding potential, is done (`--model coding`),
with the hard-EM loop and both decoders already in place: an in-frame
hexamer LLR against an all-frames background, self-trained from the
`longest` baseline's genes ≥ 300 bp (at most 5 rounds); in full mode every
(start, stop) pair is a candidate and the decoder is the exact weighted
interval DP. Standalone (benchmark evaluator, not yet a benchmark run), full
mode, 3′ sensitivity / precision / start accuracy on verified starts (`atg`
baseline start accuracy; Prodigal's):

| Genome | 3′ sens. | 3′ prec. | Start acc. | `atg` | Prodigal |
|---|---|---|---|---|---|
| E. coli K-12 | 95.9% | 80.4% | 73.7% | 75% | 97.7% |
| *M. tuberculosis* H37Rv | 96.6% | 79.5% | 66.8% | 58% | 89.0% |
| *R. denitrificans* | 97.5% | 85.7% | 70.9% | 77% | 95.1% |
| *H. salinarum* | 93.1% | 91.0% | 80.8% | 81% | 97.2% |
| *N. pharaonis* | 98.5% | 94.2% | 88.3% | 87% | 98.4% |

On the other genomes 3′ sensitivity is 93.6–99.4% and precision 72–93%
(baselines: precision 37–68%); silver start accuracy is 62% (*B. fragilis*),
66% (*C. glutamicum*) and 82% (*S. acidocaldarius*). Oracle-stop start
accuracy is within about 2 points of full mode. Wrong starts are mostly too
short in high-GC genomes and split evenly elsewhere: coding potential alone
does not place starts; that is the job of steps 2 and 3. A genome takes
1–9 s.

Step 2, start-codon priors, is done (`--model coding-start`): per codon
type, `ln P(type | gene start) − ln P(type | candidate start of a gene's
ORF)`, added to the coding score. It is learned in the hard-EM loop from
the second round on (flat in the first, as the seed's starts are the
`longest` rule's). Standalone, start accuracy on verified starts, full mode
(`coding` → `coding-start`):

| Genome | `coding` | `coding-start` | Prodigal |
|---|---|---|---|
| E. coli K-12 | 73.7% | 78.7% | 97.7% |
| *M. tuberculosis* H37Rv | 66.8% | 72.8% | 89.0% |
| *R. denitrificans* | 70.9% | 78.5% | 95.1% |
| *H. salinarum* | 80.8% | 89.8% | 97.2% |
| *N. pharaonis* | 88.3% | 92.4% | 98.4% |

Silver: *B. fragilis* 61.6 → 68.6%, *C. glutamicum* 66.4 → 71.4%,
*S. acidocaldarius* 82.4 → 85.5%. Oracle-stop mode gains as much (e.g.
E. coli 74.8 → 80.6%). 3′ sensitivity is unchanged (±0.2 points) and
precision changes by −0.2 to +1.2 points. Both kinds of error shrink, too-long starts most; the
remaining errors are mostly too short (e.g. Mtb: 50 too long, 138 too
short), which is what an RBS term (step 3) should address.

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

## `startle --fast`

*Not scheduled yet. It can start any time after Phase 2, because the Phase 2
ORF enumeration is already a candidate fast mode. The motivation, and the
downstream benchmark that decides between the candidates, are in
startle-benchmarks (`PLAN.md`, "Downstream benchmark").*

This is not a separate program. It is a configuration of the same pipeline
that skips the expensive steps. Candidates, fastest first:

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
| Prodigal-compatible CLI (drop-in on `PATH`) | `--fast` | lets tools run unmodified |

## Open questions

- Output: GFF3 only, or also protein FASTA and per-gene score tables?
  The downstream benchmark needs protein FASTA with Prodigal-compatible
  headers; per-gene scores are still open.
