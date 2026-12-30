# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

startle is a Rust gene predictor for microbial genomes, MAGs and metagenomic
contigs that aims to beat Prodigal, mainly at choosing translation start sites. The
default model (`--model default`, long name `coding-...-gen-stopfree`,
`Features::full()`) is self-trained on each genome; `--meta` uses a bank of
pre-trained models instead. The other `--model` values are the baselines
(`longest`, `atg`) and, hidden, the steps that led to the default model, each
adding one feature, kept for the ablation in the benchmark.

Documents (keep each fact in one of them):
- `docs/index.md`, `install.md`, `usage.md`, `banks.md`: for users, published on
  Read the Docs, with `docs/design-notes.md` (how the model works and why) and
  `docs/model.md` (every term of the default model as computed: update it with
  every change to the model).
- `docs/roadmap.md`: what is left to do. `docs/model-history.md`: what was done and
  tried, with results; look there before trying an idea. Neither is published.
- `docs/circular-sequence-support.md` explains how `--circular` works, why its decoder is
  exact, and how we tested it.
- `GOALS.md`: the aims. `ChangeLog.md`: changes that users see; add an entry with
  every such change.

Results come from startle-benchmarks, which includes this repository as its
`startle/` submodule.

## Commands

```bash
cargo build --release                      # binary: target/release/startle
cargo test                                 # all tests
cargo test orfs::                          # tests in one module
cargo test --test cli rejects_unknown_table # one integration test
cargo clippy --all-targets -- -D warnings  # CI runs this and cargo test
```

Rust ≥ 1.92 (needed by `structured-zstd`). Speed depends a lot on the compiler: rustc 1.100
builds run 4–6× faster than 1.98 builds (same output), so time with a
recent one.

GitHub Actions (`.github/workflows/`):
- `ci.yml`: clippy and tests with `--locked` on Linux and macOS (latest
  stable), plus tests with Rust 1.92, the MSRV (keep it in step with
  `rust-version` in `Cargo.toml`).
- `release.yml`: pushing a tag `vX.Y.Z` that matches the `Cargo.toml` version
  tests and builds binaries for x86-64/ARM64 Linux (glibc, plus static musl on
  x86-64) and macOS, and attaches `.tar.gz` archives with SHA-256 files to a
  **draft** release, to be published by hand. Run by hand, it only builds.
  It has never run yet (no tag exists): run it by hand before the first tag.
  Between releases the version ends in `-dev`, so that `--require-version
  X.Y.Z` accepts only the release. To release: drop `-dev` (in `Cargo.toml`,
  `Cargo.lock` and `fuzz/Cargo.lock`) and date the version in `ChangeLog.md` and
  `CITATION.cff`, commit, tag that commit, then commit the next version with
  `-dev`.
- `fuzz.yml`: weekly, 10 minutes per fuzz target.

The code is not rustfmt-formatted and CI does not check fmt, so don't reformat
whole files.

## Output format

GFF3 with `CDS` features in 1-based inclusive contig coordinates **including
the stop codon**, and a Prodigal-style `partial=XY` attribute (X/Y: the gene
runs off the left/right contig edge; gaps count as edges), plus `ID`
(`<contig>_<n>`) and `start_type` (`ATG`/`GTG`/`TTG`, or `Edge` for 5'-partial
genes). With `--circular` (PGAP style), origin-spanning genes have
`end > length` (`join(a..n,1..b)` in GenBank), and each sequence gets a
`region` line with `Is_circular=true`. Column 6 is the gene's score (`predict::Scored`, the α of the last
round's model in nats, two decimals; `.` for the baselines); `startle
prodigal` also writes it as `score=`, as Prodigal does, but no `conf`: the
score is not calibrated (2–3 nats: 67% match the reference, not 92%). It ranks
calls about as well as Prodigal's score does (false calls left when keeping
the same number of reference genes; 23 genomes). Other tools parse this, so
keep it stable.

Model variants are selected by CLI flags in one binary, not separate programs.

## Architecture

- `src/bin/startle.rs`: subcommand-based clap CLI (`predict`, `prodigal`,
  `bank`, `completions`), plus busybox `argv[0] == "prodigal"` auto-dispatch into `prodigal`.
  Keep it thin; logic belongs in the library.
  - `startle predict`: modern interface defaulting to `Model::Default`
    (`-gen-stopfree`), `-g 11,4` in genomics self-training mode, and
    multi-contig heterogeneity detection/adaptation (`--no-contig-adapt`,
    `--contig-stats`). Supports `-i`/`--input-dir`/`[INPUT]` (file, directory,
    or stdin), `-O`/`--out-dir` (`-x`/`--ext`, `--outputs`, `--output-compression`),
    `--report` / `--report-md` (reproducible TSV and Markdown summary reports via `src/report.rs`),
    `--log` (non-reproducible runtime log with UTC timestamps and timings),
    `-o`/`--gff`, `-a`/`--faa`/`--proteins`, `-d`/`--fna`/`--genes`
    (compressed by extension), `-j`/`--threads`/`--jobs` (`1` default, `auto`/`0`
    HPC-aware via `src/parallel.rs`, parallel across genomes in directory mode and
    across contigs in `--meta` / multi-contig genomics), `--meta`/`--bank`/`STARTLE_BANK`,
    `--save-model`/`--load-model`, `--stops`, `-c`/`--closed`, `--circular` (applies
    to all sequences without reading headers), and hidden
    historical `--model coding-...` ablations.
  - `startle prodigal`: Prodigal's options and output formats (`-i`, `-o`, `-a`,
    `-d`, `-f gbk|gff|sco` [default `gbk`], `-p single|meta`, `-g 11` default,
    `-c`, `-m`, `-n`, `-q`, `-t`, `-v`, `-j`, `--load-bank`, `--circular`), using
    `Features::full()`. `-v` and the output must always say startle, never
    pass for Prodigal, also through a `prodigal` symlink: tools that check for
    Prodigal should fail.
  - `startle bank`: `build` (pool clusters into plain or deterministic `.gz`
    `startle-bank v1`), `edit` (comments, `gc_window`, compression) and `info`.
  - `startle completions bash|fish|luish|zsh` (`src/bin/startle/completions.rs`):
    scripts generated from the clap definition, so options need nothing extra
    (a path given as a `String` needs a `value_hint`). bash, fish and zsh are
    `clap_complete`'s; luish's is a spec for the engine of its `std.completion`
    plugin. Test a luish script with `__luish_internal plugin load -c` and
    `__luish_internal complete 'startle ...'`.
- Flags (`src/flags.rs` for those of the sequences alone, `all_flags` in the
  CLI for the rest; table in `docs/usage.md`): odd inputs are flagged on
  stderr and in the GFF, not errors, in `predict` and `prodigal` alike. Flag
  aggressively, but without tuned thresholds. `weak_coding_model`:
  `HexamerCounts::held_out_llr` ≤ 0, each gene scored by the codon chain of the
  others; its sign changes between 10 and 100 kb on 10 reference genomes
  (30–50 kb on six), about where the accuracy of the calls recovers, and it is negative on most random DNA up to
  500 kb, but not on 2 Mb. `not_one_genome`: over half the bases in discordant
  contigs (240 SPIRE MAGs: at most 14%; the 23 reference genomes in 5 kb pieces:
  77%; equal mixtures of 2–3 species: 13–41%, so missed).
  All warnings go through `report_warnings`, before any output is written, as
  `--warnings-are-errors` must leave none. `heterogeneous_contigs` is a note
  (`flags::is_note`), not a warning: it fires on 5 of the 7 multi-contig
  reference genomes (all plasmids) and on 81 of 240 SPIRE MAGs.
- Default bank: `bank.toml` pins it (Zenodo URL, SHA-256, CRC32). `build.rs`
  embeds the file named by `STARTLE_EMBED_BANK`, which `release.yml` downloads and
  checks; without it, builds stay offline and `--meta` needs `--bank` or
  `STARTLE_BANK` (`load_bank_for_meta`).
- `build.rs`, `src/version.rs`: the git commit in `--version` (and `-dirty`,
  if a tracked file has changes) and `--require-version` (global option,
  checked before anything else). The commit comes from the checkout, else from
  `.cargo_vcs_info.json` (crates) or `git-archival.txt` (`git archive`, GitHub
  archives). It is in the binary, so every commit gives a different binary.
- `src/output.rs`: I/O-free writers (`W: Write`) for GFF3, Prodigal-compatible
  protein FASTA (`.faa`, 60-col wrap), nucleotide CDS FASTA (`.fna`, 70-col
  wrap), Simple Coordinate Output (`.sco`), and minimal Prodigal-compatible
  GenBank (`.gbk`).
- `src/heterogeneity.rs`: scale-matched multi-contig heterogeneity detection
  (Kleinman weighted Dirichlet-multinomial intra-contig dispersion + exact
  DM log-Bayes-factors across canonical 4-mers, coding sense codons, and
  confident start/upstream context, with hierarchical mixture posterior and
  host-majority re-anchoring) and per-contig James-Stein `EmpiricalPrior`
  estimation for adapting discordant plasmids or MAG contaminant contigs.
- `src/compress.rs`: transparent gzip/bzip2/xz/zstd, I/O-free (`Read`/`Write`):
  `reader` recognises input by magic bytes and reads concatenated streams to
  the end; `Writer` compresses to the `Format` of the output's extension and
  must be completed with `finish()` (`flush()` is not enough), as must
  `create_output`'s `Output`.
- `src/lib.rs`: FASTA reading (needletail; sequences upper-cased, ID = first
  header word), stop-list reading, model/bank file I/O (`save_model`,
  `load_model`, `save_bank`, `load_bank`; banks can be compressed, models
  not), and output files (`create_output`; a pipe closed by its reader, as by
  `| head`, is not an error, and the other outputs are still written). The CLI
  prints to stderr with its `log!`, never `eprintln!`, which panics if stderr
  is a closed pipe.
- `src/model.rs`: `TrainedModel` and `TrainedBank` serialization
  (`startle-model v1` / `startle-bank v1`), equal-weight cluster pooling
  (`TrainedModel::pool`), and prior scaling (`scaled_to_genes`).
  `examples/build_bank.rs` pools clusters of saved models into a bank file.
- Oracle-stop mode (`--stops`): a stop is a `StopSite` (`orfs.rs`): strand
  plus the 1-based contig coordinate of the stop codon's last base on its
  strand, i.e. the GFF `end` on `+` and the GFF `start` on `-`. The file is a
  TSV `seqid strand stop`. Each given stop gets one gene (its start by the
  model's rule; no length limit, no overlap resolution); stops that give none
  are warned about on stderr, not errors.
- `src/code.rs`: translation tables **as data** (stop set + start set; tables
  11, 4, 25). Codons are 2-bit indices 0..64 (A=0, C=1, G=2, T=3, first base
  most significant); a codon containing a non-ACGT base is neither start nor
  stop.
- `src/orfs.rs`: stop-to-stop ORFs on both strands, each carrying all
  candidate starts (5' to 3'). Choosing a start per ORF, and which ORFs are
  genes, is the model's job, not this module's. Conventions:
  - Coordinates are 0-based half-open **in strand coordinates** (reverse
    strand = the reverse complement, so 5'→3' always increases); `to_contig`
    maps back to the contig.
  - `end` includes the stop codon unless `open_3p`. `open_5p` means no
    upstream stop before the edge, so the ORF can yield a 5'-partial gene
    starting at `begin`.
  - Runs of ≥ `MIN_GAP` (50) ambiguous bases act as contig edges; shorter runs
    are read through.
  - `unroll` appends leading bases for origin-spanning ORFs
    (`Topology::Circular`, `--circular`), and `keep_one_copy` keeps one copy
    each. In `predict.rs`, `Prepared`, its ORFs, and genes use unrolled
    coordinates. `Prepared::circle` holds the circle length, and `on_contigs`
    wraps genes back. Base and pair counters must count the circle once.
- `src/baseline.rs`: the two baselines. One start per ORF by a fixed rule
  (`longest`: most upstream start; `atg`: most upstream ATG, else most
  upstream start; 5'-open ORFs give a partial gene from the edge), genes
  ≥ 90 bp, then greedy overlap resolution, longest first, allowing overlaps up
  to 60 bp on either strand (Prodigal's same-strand limit).
  `predict_at_stops` is the oracle-stop version: the start rule alone.
- `src/coding.rs`: coding potential, the log-likelihood ratio of a
  first-order Markov chain on codons, learned from hexamer counts (coding:
  codon-aligned hexamers of training genes; background: all hexamers of both
  strands). Not the plain hexamer ratio, which counts every codon twice and
  so outweighs the start-codon weights. `suffix_scores` gives the score of every start
  of an ORF in one pass; with `-stopfree`, `OrfSuffixScores` mixes the typical
  chain with a local-dinucleotide stop-free atypical coding class (plus local
  stop probability adjustment under `-gen`). `BgContigCounts` and
  `OrfLocalCounts` cache per-contig 6-frame background hexamers and per-ORF
  dinucleotide counts for fast multi-model bank evaluation.
- `src/starts.rs`: start-codon priors, one weight per ATG/GTG/TTG: the log
  ratio of its frequency among gene starts to that among the other
  (not chosen) candidate starts of the genes' ORFs, balanced equally between
  upstream and downstream rivals.
- `src/context.rs`: start context, a position-specific base model of the 30
  bp before and the 15 bp after the start codon: per offset, the log ratio of
  base frequencies at gene starts to those at the other candidate starts of
  the genes' ORFs, **balanced**: the other candidates' distribution is the
  mean of the upstream ones' and the downstream ones' (pooled, the many
  downstream candidates inside the gene made it reward any intergenic-looking
  context, and so too-long starts), summed over the window and **centred** (the mean over the
  training starts subtracted), so it does not inflate every candidate's score
  and with it the number of spurious genes. With `--model
  coding-start-context-mix` the upstream 30 bp are instead scored by a
  mixture of `UPSTREAM_CLASSES` (2) position-specific classes, fitted by EM
  on the training starts (`mixture_centred_on`; e.g. Shine-Dalgarno vs
  leaderless genes), against the other candidates' model; the downstream
  part stays shared.
- `src/recoding.rs`: the 11-vs-4 choice of `-g 11,4`. From a table-11
  call: the coding LLR (codon chain of `coding.rs`, trained on the call's
  complete genes against all six frames) of the in-frame stretch after a
  codon, up to the next stop of both tables (TGA skipped, breaking the
  chain); coding *continues* if it is positive. Scored per contig after TGA
  ends, and for two controls: after TAA/TAG ends (what a stop does) and
  after internal TGG codons, to the gene's own stop (what Trp, TGA's
  table-4 reading, does; to the next TAA/TAG it ran past TGA-ended genes
  into non-coding DNA in GC-rich genomes). A contig's rate for a control
  is `Beta(1 + κ r, 1 + κ (1 - r))`: uniform prior plus κ pseudo-counts at
  the pooled rate `r` (`spread`: posterior of κ on a log grid from the
  contigs' counts, prior uniform on `2 / (2 + κ)`). Each contig's TGA ends
  are beta-binomial under that Beta updated by the contig's own control
  counts, κ integrated (`ln_predictive`), so one-contig genomes keep their
  pooled evidence. Models: table 11 (all contigs like TAA/TAG), table 4 (all
  like TGG), mixed (each contig table 4 with probability `π`, uniform,
  integrated on a grid). The best
  marginal likelihood wins (ties to 11); a mixed genome takes the majority
  of its bases' table and is flagged. What was tried
  before is in `docs/model-history.md`.
- `src/length.rs`: gene length prior, `ln P(L | gene)` for a log-normal
  fitted to the training genes' lengths in codons, centred (mean over them
  subtracted), or uncentred under `-gen`. Not a stop-free reward: the coding
  score has that already, as its background chain emits stops and the coding
  chain none. Partial genes score their visible length's density,
  `P(length ≥ L) / E[length]`, or under `-gen` the exact semi-Markov boundary
  terms `ln P(L ≥ codons)` (`ln_prob_ge`) for single-edge partials and
  `ln E[(L − codons)_+]` (`ln_expected_excess`) for contig-spanning partials.
- `src/predict.rs`: self-training (`predict`, `predict_at_stops`), frozen
  single-model prediction (`predict_with_model`, `predict_at_stops_with_model`),
  and metagenomic bank prediction (`predict_with_bank`, with optional GC
  pre-filter and per-contig MAP-EM adaptation `adapt_contig`). Self-training
  seeds from a universal codon-position frame score (`codon_frame_seed_score`)
  over ORFs ≥ 300 bp via exact weighted-interval DP (falling back to `longest`
  if too few genes), preventing high-GC antisense shadow lock-in.
  Which features are on is a `Features` value; each feature is its own
  `--model` variant, so the ablation can show what it adds. Every (start, stop)
  candidate ≥ 90 bp with a positive score; full mode takes the best-scoring
  set with overlaps ≤ 60 bp (`decode`: exact weighted interval scheduling on
  intervals shrunk by 30 bp at each end); oracle mode the best start per
  stop. Self-trained (hard EM, at most `--max-rounds` rounds, default 20,
  all contigs pooled) from the seed's genes, or in oracle mode from the given
  stops' genes; the start prior, the start context and the length prior
  are flat in the first round and learned from the predictions after that
  (the length prior from all complete genes), the first two only from genes
  whose start beat the ORF's other candidates by ≥ `CONFIDENT_MARGIN` (2
  nats) under the previous round's model; they are still centred on all
  genes (centring on the confident ones only would shift every score and so
  trade 3′ sensitivity for precision). It predicts a whole genome at once, not contig by contig.
  With `Features::adjacency` (`-beta`), full mode decodes with
  `adjacency::decode` and β is learned like the length prior (flat in the
  first round, then from all consecutive pairs of the previous round's
  call); oracle mode ignores it.
  With `Features::any_overlap` (`-overlap`, with `adjacency`), full mode
  keeps the 60 bp limit in the first round only; β is then learned by
  `AdjacencyCounts::model_any_overlap` (no limit; the counts of the first
  round's call treated as truncated at 60 bp) and the decoder is
  `adjacency::decode_counting_once`, which needs each candidate's ORF
  suffix scores (`predict_contig` keeps those of the ORFs with
  candidates).
  With `Features::seed_coding` (`-seed`), full mode trains the coding
  chain in every round on the seed's genes as well as on the call (a gene
  in both counts twice): on the call alone, self-training narrows the
  chain to the typical genes and loses the atypical (often AT-richer,
  horizontally transferred) ones round after round.
  `predict` and `predict_at_stops` return a `Prediction`: the genes plus one
  `Round` of statistics per EM round (start weights, genes and how many are
  new, start codons, upstream starts skipped, β), which `-v` prints.
- `src/adjacency.rs`: β, the interactions between consecutive
  genes, and the chain decoder that uses them (`adjacency::decode`, used
  with `Features::adjacency`). β depends on the `Arrangement` (tandem,
  convergent → ←, divergent ← →; unchanged by reverse-complementing) and on
  the distance (bases between the genes, negative if they overlap), one
  weight per distance in −60..300 bp and one for all larger distances, so it
  is never a per-base cost of intergenic sequence. One table so covers
  overlaps, spacing and strand persistence. The decoder is exact (a
  first-order chain over the shrunk-interval order of `predict::decode`;
  far predecessors through a running maximum per strand) and with β = 0
  gives `predict::decode`'s total. `decode_circle` closes the chain from last
  gene to first. It is exact and cut-independent. `AdjacencyCounts::model` learns β from a
  call's consecutive pairs: per arrangement and distance bin (one per base
  for overlaps up to 15 bp, 5 bp bins for longer overlaps, 10 bp bins for
  gaps, one far bin), `ln((n + 1) / (E + 1))` with E the count expected
  under a no-structure null (independent strands with the call's shares,
  distance + 60 geometric with the call's mean), centred on the pairs. The
  null puts every bin, the far one included, on the same footing whatever
  its width; the pseudo-count makes an empty bin a large penalty only where
  the null expects many pairs.
  Without an overlap limit (`Adjacency::limit()` None; `-overlap`), `near`
  holds distances 0..300 and each arrangement has `OverlapWeights` for any
  overlap length, from `crate::overlap`; the decoder's only hard rule is
  then that no gene lies within another (shares an end or is contained),
  and `decode_counting_once` takes off, for each consecutive overlapping
  pair, the smaller of the two genes' coding scores over the shared bases
  (α counts them in both). Not checked: non-consecutive genes overlapping
  (the gene between them covered by both).
- `src/overlap.rs`: the overlap-length distribution of `-overlap`: per
  arrangement, per-length counts shrunk towards a smooth shape (a mixture
  of two geometrics, EM, fitted to all arrangements' overlaps, as truncated
  at the limit the counts were made under, if any), the shrinkage chosen
  by leave-one-out likelihood; probabilities leave one count out too
  (`n_o − 1`), or a pair called once would support itself in the next EM
  round.
- Tests: unit tests per module, including invariants checked on random
  sequences in `orfs.rs`; CLI tests in `tests/cli.rs` run the built binary.
  `src/mutation_tests.rs` damages valid FASTA, model, bank and stop-list files
  from a fixed seed: any input must give `Ok` or `Err`, never a panic. When a
  field is added to the model format, check its range in `from_reader`
  (`parse_amount`, `parse_count`) and never allocate from a count in the file.
  `fuzz/` (its own crate, for `cargo +nightly fuzz`; see `fuzz/README.md`)
  fuzzes the same inputs; `tests/fuzz_seeds.rs` runs `fuzz/seeds/`, past
  failures included, through its checks in `cargo test`.
  A synthetic test genome must use all sense codons: one built from a few
  codons has long antisense ORFs over every gene, and the `longest` seed
  then locks self-training onto the shadow strand.

## Conventions

- Commit message prefixes: `ENH`, `DOC`, `BUG`, etc.
- needletail is built with `default-features = false, features = ["flate2"]`:
  its xz and zstd features compile C code. It is given data already
  decompressed by `src/compress.rs`; keep that module's codecs pure Rust
  (`bzip2` with its default `libbz2-rs-sys` backend, `lzma-rust2`,
  `structured-zstd`).
- Standing constraint, for the planned WASM build and Python bindings
  (`GOALS.md`): pure-Rust dependencies only (no C code), and a library whose
  modelling code never touches the filesystem: it takes sequences in memory
  (`predict` takes `&[&[u8]]`). File reading and writing stay in `lib.rs`'s
  I/O helpers and the CLI. Any parallelism (rayon) needs a serial fallback.
