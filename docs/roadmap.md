# Roadmap

What is left to do. The aims are in `GOALS.md`, the model as it is in
`docs/design-notes.md`, and how it got there, with every result and what was tried
and dropped, in `docs/model-history.md`. Look there before trying an idea again.

Every step is scored with the benchmark in
[startle-benchmarks](https://github.com/BigDataBiology/startle-benchmarks).

## Principles

1. **Benchmark first.** No modelling work before there is a reproducible way
   to score it against Prodigal on verified starts.
2. **Simplest thing first, then add one piece at a time.** Each step is
   compared with the previous one, so every bit of complexity has to earn its
   place.
3. **Separate start selection from gene calling** where possible: an
   "oracle-stop" mode (`--stops`: stops given, choose starts) alongside full
   gene calling.

## For v0.1

- Rerun the benchmark on the release build and update the tables in `README.md`
  and `docs/index.md`.
- Run the release workflow once by hand; package for Bioconda.

## Model

startle still misses more reference genes than Prodigal (3′ sensitivity 97.5
against 97.9%). The genes missed are mostly short, AT-rich and atypical; their
composition does not set them apart from the DNA around them (`model-history.md`,
"The misses with nothing over them").

Ideas not tried:

- an explicit shadow (antisense) hypothesis against the opposite-strand
  false positives;
- a score threshold above 0, chosen on principle rather than tuned:
  centring the start features on the confident genes only shifts every
  score down, and gave Mtb 3′ sensitivity / precision 96.3 / 84.6 →
  95.5 / 89.0% (at `c3e0df9`, 5-nat margin);
- a positional prior on the start (how many candidate starts it skips),
  which Prodigal effectively has; beware that self-training learns it from
  its own errors;
- an RBS model with a no-RBS state, which the upstream classes
  cover only in part;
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
  how to ship it (a small distilled model, an optional mode);
- second-order terms, or at least a count of non-consecutive genes that overlap
  (design notes, "The 'f r r' triple overlap");
- the spacing part of β still has fixed bins; per-distance counts shrunk towards a
  smooth shape could replace them, as they did for overlaps;
- non-canonical starts (CTG, ATT, ATC) as low-prior candidates: measure whether
  they help or only add false starts.

Learning and output:

- **Calibrated confidence** for genes and for each start (forward–backward
  posteriors): the score overstates the evidence (67% of the calls at 2–3 nats are
  reference genes).
- Soft EM, or CRF training on verified starts, holding out whole genomes and
  ideally whole phyla.

## Translation tables

- `-g 11,25`: the same choice with 25 for 4. The genes are the same; only the
  proteins differ (TGA is W in 4, G in 25).
- A table per contig in mixed bins (now the majority table, with a flag).
- `mixed_code` flags on weak evidence (ln Bayes factor margins under 3) are still
  common.
- Recoded phages (TAG or TGA reassigned, e.g. crAss-like): decide whether they are
  in scope.

## Metagenomic mode

- Realistic assembly contig-length distributions, mixed-community/phage stress
  tests, and Table-25 fragment evaluation.
- Stretch goal: habitat-restricted banks (gut, soil, marine…) if benchmarks
  show a gain.
- Fall back to `--meta` when the input is too short to train on.

## `startle --fast`

*Not scheduled yet. The motivation, and the downstream benchmark that decides
between the candidates, are in startle-benchmarks (`PLAN.md`, "Downstream
benchmark").*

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
   is startle's ORF enumeration without the greedy step.
2. **naive + overlap resolution**: the same as `startle-longest`.
3. **naive + a cheap coding filter**: a fixed, pre-trained codon or hexamer
   model, possibly binned by GC like Prodigal's meta models, with no
   self-training. Its main job is to drop shadow-frame ORFs.
4. **one round of self-training** instead of EM to convergence.

Each candidate is registered in the benchmark as a `startle-fast-*`
implementation. `--fast` becomes whichever candidates are on the Pareto front
(downstream discrepancy against total time), possibly as levels (`--fast=1..3`).
The output it needs, proteins with Prodigal-compatible headers and a
Prodigal-compatible command line, exists.

## Tool features

- **Directories of genomes**: a file is one genome, a directory many; parallel
  across genomes, and very robust at large scale.
- **Parallelism** across contigs (rayon), with a serial fallback.
- **ORF translation modes** (`fna2faa`, `fq2faa`): define first (six frames or
  stop-to-stop ORFs); close to the "naive" fast mode.
- **smORF mode**: needs calibrated posteriors and a truth set (e.g. Ribo-seq).
- **Python bindings** (PyO3/maturin): consider mirroring pyrodigal's `GeneFinder`.
- **WASM build**: constrains the code now (pure Rust, I/O-free library).
- A flag for low coding density or calls that look like shadow frames.
- Circular replicons: genes spanning the origin are not built (Prodigal does not
  build them either). Add `--circular`?
- rRNA/tRNA regions producing false ORFs: measure first; masking is optional.

Out of scope: selenocysteine and pyrrolysine readthrough, programmed frameshifts
and pseudogenes.
