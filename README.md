# startle

A fast, deterministic microbial gene predictor in Rust for single genomes,
MAGs, and metagenomic contigs—aiming to improve on Prodigal/pyrodigal in
translation start-site accuracy, automatic genetic-code detection, and speed.

> **Status: early beta.** Core gene calling (`predict` and `--meta`) is usable
> and deterministic, while CLI details, default banks, and score calibration
> may still evolve before 1.0. Feedback and reports of unusual genomes are
> welcome in
> [GitHub Issues](https://github.com/BigDataBiology/startle/issues).

## Install

Prebuilt binaries for Linux (x86-64 glibc/musl, ARM64) and macOS (Apple silicon
and Intel) are on the
[GitHub Releases page](https://github.com/BigDataBiology/startle/releases).

To build from source (requires Rust ≥ 1.92; recent compilers run substantially
faster; for `--meta`, see [model banks](docs/install.md#metagenomic-model-bank)):

```bash
cargo build --release      # binary at target/release/startle
cargo test
```

## Quick Start

```bash
# Single genome or MAG (defaults: full model, -g 11,4 auto-detection, multi-contig adaptation)
startle predict genome.fna.gz -o genes.gff -a proteins.faa -d genes.fna

# Directory of genomes/MAGs across available cores (per-genome outputs + report.tsv/report.md + log)
startle predict mags/ -O results/ --outputs gff,faa -j auto

# Metagenomic contigs (prebuilt binaries embed the default Zenodo bank; source builds use --bank / STARTLE_BANK)
startle predict --meta contigs.fna.gz -o genes.gff -a proteins.faa -j auto

# Circular chromosome, plasmid, or phage
startle predict --circular genome.fna.gz -o genes.gff -a proteins.faa

# Prodigal-compatible CLI & output formats (also auto-selected via a `prodigal` symlink)
startle prodigal -i genome.fna -a proteins.faa -f gff -o genes.gff -q

# Build, edit, or inspect metagenomic model banks
startle bank build -o models.bank.bin.zst --binary --spec clusters.tsv --gc-window 0.08
startle bank edit models.bank.bin.zst -o dist.bank.bin.zst --binary --strip-member-comments
startle bank info dist.bank.bin.zst
```

Plain, `.gz`, `.bz2`, `.xz`, and `.zst` inputs and outputs are handled natively.

## Benchmark Snapshot

Evaluated in
[startle-benchmarks](https://github.com/BigDataBiology/startle-benchmarks) on
23 diverse reference genomes (`72.86 Mb`, single-thread timings on AMD EPYC
9684X) and on out-of-family held-out metagenomic fragments (the GTDB families
of all 23 genomes excluded from bank training; macro-average across 9 fragment
lengths `500 bp..200 kb`):

| Mode | Method | 3′ F1 | Verified starts | Silver starts | Single-thread speed |
|---|---|---:|---:|---:|---:|
| **Whole genome** | `pyrodigal -p single` | 96.89% | 94.87% | 93.73% | 2.25 Mb/s |
| | **`startle predict`** | **97.22%** | **95.41%** | **96.16%** | **7.66 Mb/s** |
| **Metagenomic** *(held-out)* | `pyrodigal -p meta` | 96.08% | 93.64% | 92.90% | 0.91 Mb/s |
| | **`startle --meta` (`k=75`)** | **96.87%** | **95.11%** | **95.20%** | **4.92 Mb/s** |

**Multithreaded scaling (AMD EPYC 9684X, up to 64 threads, bit-for-bit identical outputs):**
on a 1 Gb metagenome (`128k` contigs), `startle --meta -j 64` finishes in
**2.74 s** (`365 Mb/s`, `40.7×` speedup, `1.93 GB` RSS) vs `37.9 s` and
`14.3 GB` RSS for `pyrodigal -p meta -j 64` (**13.8× faster, 7.4× less RAM**).
A directory of 1,024 metagenomes (`2.37 Gb`) finishes in **4.94 s** (`480 Mb/s`,
`54.3×` speedup, `1.32 GB` RSS), and 512 compressed GlobDB genomes (`1.93 Gb`)
in **7.34 s** (`43.5×` speedup). See [docs/index.md](docs/index.md#multithreaded-scaling)
for the full scaling table.

## Documentation

Full documentation (install, CLI options, Prodigal differences, unusual-input
flags, `-g 11,4` translation-table detection, model banks, and design notes)
lives in [`docs/`](docs/index.md) and is configured for Read the Docs
(`.readthedocs.yaml` / `mkdocs.yml`):

- [Overview & limitations](docs/index.md)
- [Install & shell completions](docs/install.md)
- [Usage, flags & Prodigal compatibility](docs/usage.md)
- [Metagenomic model banks](docs/banks.md)
- [Design notes](docs/design-notes.md): how the model works
- [The full model](docs/model.md): every term, as computed

For development: [goals](GOALS.md), [roadmap](docs/roadmap.md),
[model history](docs/model-history.md) (what was tried, with results) and
[ChangeLog](ChangeLog.md).

## Citation

There is no paper yet. Please cite this repository (see
[CITATION.cff](CITATION.cff)) and give the version, as printed by
`startle --version`.

## License

MIT; see [LICENSE](LICENSE).
