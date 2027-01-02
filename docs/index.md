# startle

**startle** is a fast, deterministic Rust gene predictor for microbial genomes,
metagenome-assembled genomes (MAGs), and metagenomic contigs. It aims to
improve on Prodigal/pyrodigal—especially on translation start sites, automatic
translation-table detection, and metagenomic short-contig accuracy—while
running several times faster.

!!! warning "Early beta"
    `startle` is an early preview release. Core gene calling (`predict` and
    `--meta`) is usable and deterministic, but CLI details, model bank
    versions, and score calibration may still change before 1.0. Feedback and
    reports of unusual genomes are very welcome on
    [GitHub Issues](https://github.com/BigDataBiology/startle/issues).

## Quick Start

```bash
# Single genome or MAG (automatic table 11/4 detection & multi-contig adaptation)
startle predict genome.fna.gz -o genes.gff -a proteins.faa -d genes.fna

# Directory of genomes/MAGs across all available cores (writes per-genome outputs + report.tsv/report.md + log)
startle predict mags/ -O results/ --outputs gff,faa -j auto

# Metagenomic contigs (with the model bank embedded in the release binaries)
startle predict --meta contigs.fna.gz -o genes.gff -a proteins.faa -j auto

# Finished circular chromosome, plasmid, or phage
startle predict --circular genome.fna.gz -o genes.gff -a proteins.faa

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
- **Multithreading (`-j` / `-j auto`) & directory mode**: parallelizes across
  genomes in directory mode and across contigs in `--meta` and multi-contig
  genomics modes with bit-for-bit identical outputs, respecting CPU affinity,
  Linux cgroups, and HPC scheduler variables (`SLURM_CPUS_PER_TASK`, `PBS_NP`,
  `NCPUS`, etc.). Directory mode emits reproducible `report.tsv`/`report.md`
  summaries alongside a timestamped runtime log.
- **Circular sequences (`--circular`)**: cut-independent gene calling across
  the origin following NCBI/PGAP GFF3 and GenBank conventions.
- **Transparent compression**: reads and writes plain, `.gz`, `.bz2`, `.xz`,
  and `.zst` files natively (pure Rust).
- **Strict determinism**: bit-for-bit reproducible outputs across thread counts
  and `--require-version` guardrails for pipelines.

## Benchmark Snapshot

Evaluated in [startle-benchmarks](https://github.com/BigDataBiology/startle-benchmarks)
against `pyrodigal` on 23 diverse reference genomes (`72.86 Mb` total, with
experimentally verified and evolutionary "silver" start sites) and on
out-of-family held-out metagenomic fragments (the GTDB families of all 23
genomes excluded from bank training; macro-average across 9 fragment lengths
from `500 bp` to `200 kb`). Whole-genome timings were measured single-threaded
on an AMD EPYC 9684X (`9.51 s` total for `startle` vs `32.40 s` for `pyrodigal`
and `101.2 s` for `prodigal`, peak RSS `134 MB` vs `252 MB`):

| Mode | Method | 3′ Sens | 3′ Prec | 3′ F1 | Verified starts | Silver starts | Single-thread speed |
|---|---|---:|---:|---:|---:|---:|---:|
| **Whole genome** | `pyrodigal -p single` | 97.93% | 95.87% | 96.89% | 94.87% | 93.73% | 2.25 Mb/s |
| | **`startle predict`** | 97.52% | **96.92%** | **97.22%** | **95.41%** | **96.16%** | **7.66 Mb/s** |
| **Metagenomic** *(held-out)* | `pyrodigal -p meta` | 97.53% | 94.68% | 96.08% | 93.64% | 92.90% | 0.91 Mb/s |
| | **`startle --meta` (`k=75`)** | 97.40% | **96.35%** | **96.87%** | **95.11%** | **95.20%** | **4.92 Mb/s** |

## Multithreaded Scaling

Measured on a 64-CPU allocation of an AMD EPYC 9684X node using the embedded
`k=75` binary model bank (`.bank.bin.zst`, 2.33 MB). Outputs were verified
byte-for-byte identical (SHA-256) across all thread counts from `-j 1` to
`-j 64` / `-j auto`:

| Workload | Size | `-j 1` | `-j 16` | `-j 32` | `-j 64` / `auto` | Peak speed | Peak RSS (`-j 64`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Dir: 1,024 metagenomes** (`--meta`) | 2.37 Gb | 268.5 s | 17.05 s (**15.8×**) | 8.66 s (**31.0×**) | **4.94 s** (**54.3×**, 85% eff.) | **480 Mb/s** | 1.32 GB |
| **Single metagenome** (`--meta`, 128k contigs) | 1.00 Gb | 111.6 s | 7.52 s (**14.9×**) | 4.08 s (**27.4×**) | **2.74 s** (**40.7×**, 64% eff.) | **365 Mb/s** | 1.93 GB |
| *Reference: `pyrodigal -p meta` (same 1 Gb)* | 1.00 Gb | 1,681.5 s | 118.8 s (14.2×) | 64.6 s (26.0×) | 37.88 s (44.4×, 69% eff.) | 26.4 Mb/s | 14.27 GB |
| **Dir: 512 GlobDB genomes** (`.fa.gz`, `gff+faa+reports`) | 1.93 Gb | 319.1 s | 20.62 s (**15.5×**) | 11.05 s (**28.9×**) | **7.34 s** (**43.5×**, 68% eff.) | **263 Mb/s** | 5.50 GB |
| **Dir: 4 skewed metagenomes** (`400/200/100/50 Mb`) | 750 Mb | 84.6 s | 5.68 s (**14.9×**) | 3.12 s (**27.1×**) | **2.24 s** (**37.7×**, 59% eff.) | **334 Mb/s** | 1.72 GB |

On the 1 Gb metagenome, `startle --meta` is **15.1× faster** than
`pyrodigal -p meta` single-threaded (`111.6 s` vs `28 min`) and **13.8× faster
with 7.4× less RAM** at 64 threads (`2.74 s` and `1.93 GB` vs `37.9 s` and
`14.3 GB`). Note that a single complete chromosome (one contig) still trains
and decodes sequentially (~0.57 s for *E. coli* K-12); parallelism applies
across genomes in directory mode and across contigs in `--meta` and
multi-contig genomes/MAGs.

## Current Limitations

- **No automatic `--meta` fallback on tiny inputs**: genome mode flags inputs
  that are too short to self-train (`weak_coding_model`); pass `--meta`
  explicitly for short contigs or metagenomes.
- **Uncalibrated gene scores**: GFF column 6 is a raw log-likelihood ratio in
  nats (useful for ranking within a genome, not a calibrated probability;
  `conf` is omitted).
- **Table 25**: `-g 25` is supported explicitly and in `--meta`, while
  `-g 11,4` calls table 4/25 stop boundaries identically (protein translation
  differs only for TGA: Trp vs Gly).
