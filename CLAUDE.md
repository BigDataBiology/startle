# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

startle is a Rust gene predictor for microbial genomes that aims to beat
Prodigal, mainly at choosing translation start sites. It is early-stage: the
CLI still writes a GFF3 header with no features; the library has translation
tables and ORF enumeration.

`docs/roadmap.md` has the phased plan (the current phase is Phase 2: trivial
baselines); `docs/design-notes.md` the modelling background (start selection
as a chain DP rather than the general QUBO sketched in `GOALS.md`).

## Commands

```bash
cargo build --release                      # binary: target/release/startle
cargo test                                 # all tests
cargo test orfs::                          # tests in one module
cargo test --test cli writes_empty_gff3    # one integration test
cargo clippy --all-targets -- -D warnings  # CI runs this and cargo test
```

Rust ≥ 1.85 (edition 2024). The code is not rustfmt-formatted and CI does not
check fmt, so don't reformat whole files.

## Benchmark

startle is scored in a separate repository,
[startle-benchmarks](https://github.com/luispedro/startle-benchmarks), which
includes this one as a git submodule. Every modelling step is meant to be
benchmarked against Prodigal on verified starts, before and after the change,
and each piece of model complexity has to earn its place there.

- **Output contract** (the benchmark relies on nothing else): GFF3, `CDS`
  features, 1-based inclusive contig coordinates **including the stop codon**,
  and a Prodigal-style `partial=XY` attribute (X/Y: runs off the left/right
  contig edge).
- Model variants are selected by CLI flags in one binary and registered in the
  benchmark as `startle-<variant>`.
- The benchmark keys startle's results on a hash of the binary, so any rebuild
  invalidates them.

## Architecture

- `src/bin/startle.rs`: clap CLI (`-i`, `-o`, `-g` table, `--stops` oracle-stop
  file, unused so far). Keep it thin; logic belongs in the library.
- `src/lib.rs`: FASTA reading (needletail; sequences upper-cased, ID = first
  header word) and GFF writing.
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
  - Contigs are linear: origin-spanning genes are not built.
- Tests: unit tests per module, including invariants checked on random
  sequences in `orfs.rs`; CLI tests in `tests/cli.rs` run the built binary.

## Conventions

- Commit message prefixes: `ENH`, `DOC`, `BUG`, etc.
- needletail is built with `default-features = false, features = ["flate2"]`
  to avoid compiling C code for zstd/xz/bzip2; keep it that way.
