# startle

**startle** is a fast, deterministic Rust gene predictor for microbial genomes,
metagenome-assembled genomes (MAGs), and metagenomic contigs. It aims to
improve on Prodigal/pyrodigal—especially on translation start sites, automatic
translation-table detection, and metagenomic short-contig accuracy—while
running several times faster.

!!! warning "Early beta (v0.1)"
    `startle` is an early preview release. Core gene calling (`predict` and
    `--meta`) is usable and deterministic, but CLI details, model bank
    versions, and score calibration may still change before 1.0. Feedback and
    reports of unusual genomes are very welcome on
    [GitHub Issues](https://github.com/BigDataBiology/startle/issues).

## Quick Start

```bash
# Single genome or MAG (automatic table 11/4 detection & multi-contig adaptation)
startle predict genome.fna.gz -o genes.gff -a proteins.faa -d genes.fna

# Metagenomic contigs (with the model bank embedded in the release binaries)
startle predict --meta contigs.fna.gz -o genes.gff -a proteins.faa

# Prodigal-compatible CLI & output formats
startle prodigal -i genome.fna -a proteins.faa -f gff -o genes.gff -q
```

## Key Features

- **Self-trained microbial model**: codon Markov chain, balanced start-codon
  and 2-class upstream initiation context (SD, non-SD, leaderless, Archaeal
  TATA), log-normal gene-length prior, arbitrary-length learned overlap
  distribution, and a stop-free atypical coding class.
- **Automatic translation-table detection (`-g 11,4`)**: tests TGA readthrough
  against per-contig TAA/TAG and internal TGG controls via Bayes factors, with
  no extra runtime cost on standard table-11 genomes.
- **Per-contig heterogeneity adaptation**: on multi-contig genomes and MAGs,
  detects divergent contigs (plasmids or contamination), refits on the host,
  and adapts per contig via Empirical Bayes.
- **Metagenomic mode (`--meta`)**: per-contig model selection from a pooled
  GlobDB r232 model bank (75 clusters covering Bacteria, Archaea, table 4, and
  table 25) followed by threshold-free Empirical Bayes MAP-EM adaptation.
- **Transparent compression**: reads and writes plain, `.gz`, `.bz2`, `.xz`,
  and `.zst` files natively (pure Rust).
- **Strict determinism**: bit-for-bit reproducible outputs and `--require-version`
  guardrails for pipelines.

## Benchmark Snapshot

Evaluated in [startle-benchmarks](https://github.com/BigDataBiology/startle-benchmarks)
against `pyrodigal` on 23 diverse reference genomes (with experimentally
verified and evolutionary "silver" start sites) and on out-of-family held-out
metagenomic fragments (the GTDB families of all 23 genomes excluded from bank
training; macro-average across 9 fragment lengths from `500 bp` to `200 kb`):

| Mode | Method | 3′ Sens | 3′ Prec | 3′ F1 | Verified starts | Silver starts | Single-thread speed |
|---|---|---:|---:|---:|---:|---:|---:|
| **Whole genome** | `pyrodigal -p single` | 97.93% | 95.87% | 96.89% | 94.87% | 93.73% | ~2.2 Mb/s |
| | **`startle predict`** | 97.52% | **96.92%** | **97.22%** | **95.41%** | **96.16%** | **~8.7 Mb/s** |
| **Metagenomic** *(held-out)* | `pyrodigal -p meta` | 97.53% | 94.68% | 96.08% | 93.64% | 92.90% | 0.91 Mb/s |
| | **`startle --meta` (`k=75`)** | 97.40% | **96.35%** | **96.87%** | **95.11%** | **95.20%** | **4.92 Mb/s** |

## Current Limitations (v0.1)

- **Single-threaded**: `startle` does not yet parallelize across contigs
  internally (though single-threaded throughput is already 4–6× faster than
  `pyrodigal`).
- **No automatic `--meta` fallback on tiny inputs**: genome mode flags inputs
  that are too short to self-train (`weak_coding_model`); pass `--meta`
  explicitly for short contigs or metagenomes.
- **Uncalibrated gene scores**: GFF column 6 is a raw log-likelihood ratio in
  nats (useful for ranking within a genome, not a calibrated probability;
  `conf` is omitted).
- **Table 25**: `-g 25` is supported explicitly and in `--meta`, while
  `-g 11,4` calls table 4/25 stop boundaries identically (protein translation
  differs only for TGA: Trp vs Gly).
