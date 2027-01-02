# Usage

`startle` is organized into four subcommands:

- `startle predict` — modern gene-calling interface for genomes, MAGs, and metagenomes
- `startle prodigal` — Prodigal-compatible flags and output formats (also auto-selected when invoked via a `prodigal` symlink)
- `startle bank` — build, edit, or inspect metagenomic model banks (see [Model Banks](banks.md))
- `startle completions` — generate shell completion scripts

## `startle predict`

```bash
# Single genome or MAG (defaults: full model, -g 11,4, multi-contig adaptation)
startle predict genome.fna.gz -o genes.gff -a proteins.faa -d genes.fna

# Directory of genomes/MAGs (writes per-genome outputs + report.tsv + report.md + startle-<UTC>.log)
startle predict mags/ -O results/ --outputs gff,faa

# Metagenomic contigs
startle predict --meta contigs.fna.gz -o genes.gff -a proteins.faa
```

| Option | Meaning |
|---|---|
| `-i`, `--input`, `--input-dir` / `[INPUT]` | Input FASTA file or directory of FASTA files, optionally compressed with gzip, bzip2, xz, or zstd (detected by content; `-` or omitted reads from stdin) |
| `-O`, `--out-dir`, `--output-dir` | Output directory when processing a directory of inputs (holds per-genome outputs, reproducible `report.tsv` and `report.md`, and timestamped runtime `startle-<UTC>.log`) |
| `-x`, `--ext`, `--extension` | In directory mode: file extension to match (e.g. `fna`, `.fa.gz`; default matches `.fa`, `.fna`, `.fasta`, `.fas` with optional compression) |
| `--outputs` | In directory mode: comma-separated per-genome outputs inside `--out-dir` (`gff`, `faa`, `fna`; defaults to `gff` unless `-o`/`-a`/`-d`/`--contig-stats`/`--save-model` is set) |
| `--output-compression` | In directory mode: compression for per-genome outputs (`none`, `gz`, `bz2`, `xz`, `zst`) |
| `--report` | Write a bit-for-bit reproducible TSV summary report (`# key: value` headers + per-genome table: genomes processed, flags, notes; defaults to `<out-dir>/report.tsv` in directory mode) |
| `--report-md` | Write a bit-for-bit reproducible human-readable Markdown summary report (defaults to `<out-dir>/report.md` in directory mode) |
| `--log` | Write a non-reproducible runtime log (UTC timestamps, CLI invocation, paths, elapsed times, throughput; defaults to `<out-dir>/startle-<UTC>.log` in directory mode) |
| `-o`, `--gff` | Output GFF3 (`-` for stdout; compressed if named `.gz`, `.bz2`, `.xz`, or `.zst`; defaults to stdout in single-file mode; in directory mode, overrides the per-genome GFF directory) |
| `-a`, `--faa`, `--proteins` | Output protein translations FASTA with Prodigal-compatible headers (compressed by extension; per-genome directory in directory mode) |
| `-d`, `--fna`, `--genes` | Output nucleotide CDS FASTA with Prodigal-compatible headers (compressed by extension; per-genome directory in directory mode) |
| `--no-stop-codon` | Omit trailing `*` stop characters in protein FASTA (`-a`/`--faa`) |
| `-g`, `--table` | Translation table: `11`, `4`, `25`, or `11,4` (defaults to `11,4` in genomics mode, `11` for baselines/`--stops`) |
| `--meta` | Metagenomic mode: per-contig bank selection and Empirical Bayes MAP-EM adaptation, with the bank from `--bank`, else `STARTLE_BANK`, else the one embedded in the release binaries |
| `--bank`, `--load-bank` | Metagenomic model bank file (`startle-bank v1`, optionally compressed) |
| `--gc-window`, `--bank-gc-window` | Override the GC pre-filter window (defaults to the bank's `gc_window` header, or `0.12` under `--meta`; always retains the closest model per table) |
| `--adapt-prior` | Override MAP-EM prior strength in effective genes (`0` disables adaptation; omitted under `--meta` uses each bank model's Empirical Bayes prior) |
| `-c`, `--closed` | Closed ends: disallow partial genes running off contig edges |
| `--circular` | Treat all input sequences as circular and call genes across the origin (see [Circular sequences](#circular-sequences)) |
| `--no-contig-adapt` | Disable per-contig heterogeneity detection, host refitting, and Empirical Bayes adaptation on multi-contig inputs |
| `--contig-stats` | Write per-contig fit and heterogeneity diagnostics (Bayes factors, posterior discordance probability) to a TSV file |
| `--model` | `default` (full model) or baselines `longest` / `atg` |
| `--stops` | Oracle-stop mode: call one gene per stop in a 1-based TSV (`seqid\tstrand\tstop`) |
| `--max-rounds` | Maximum rounds of self-training (default 20; stops early at fixed point) |
| `--save-model` | Save trained model sufficient statistics (`startle-model v1`) |
| `--model-comment` | Optional provenance comment stored in `--save-model` (defaults to `genome=<input>`) |
| `--load-model` | Predict directly using a saved `startle-model v1` file (skips self-training) |
| `-j`, `--threads`, `--jobs` | Number of worker threads (default `1`; `auto` or `0` uses available cores, respecting Linux cgroups, CPU affinity, and HPC scheduler variables such as `SLURM_CPUS_PER_TASK`, `PBS_NP`, `NCPUS`, `NSLOTS`, `LSB_DJOB_NUMPROC`, and `OMP_NUM_THREADS`). Parallelises across genomes in directory mode and across contigs in `--meta` and multi-contig genomics modes with bit-for-bit identical results (see [Multithreaded Scaling](index.md#multithreaded-scaling)). |
| `--require-version` | Fail unless the binary matches the given version or git commit (see [Reproducibility](#reproducibility)) |
| `--warnings-are-errors` | Fail before writing output if any warning flag is raised (all flags except `heterogeneous_contigs`) |
| `-v`, `--verbose` / `-q`, `--quiet` | Print training/heterogeneity/bank diagnostics to stderr, or suppress warnings |

## Directory Mode, Reports, and Logs

Passing a directory to `startle predict` (via positional `INPUT`, `-i`/`--input`, or `--input-dir`) processes every FASTA file in the directory in deterministic lexicographical filename order, loading any `--bank` or `--load-model` once:

```bash
startle predict mags/ -O results/ --outputs gff,faa --output-compression gz
```

This creates:

- Per-genome outputs under `results/gff/`, `results/faa/`, `results/fna/` (or directories given to `-o`, `-a`, `-d`, `--contig-stats`, `--save-model`). One unreadable or corrupt input file does not stop the rest of the run; `startle` logs the error, marks the file as failed in the report, processes all remaining files, and exits non-zero at the end.
- **`report.tsv`** (or `--report`) and **`report.md`** (or `--report-md`), both compressed if named `.gz`/`.bz2`/`.xz`/`.zst`: **strictly reproducible** across machines, directory paths, and run dates. `report.tsv` starts with `# startle-report v1` and `# key: value` summary lines (`version`, `mode`, any non-default output-affecting `options` without filenames/paths, `genomes_total`/`samples_total`, `*_ok`, `*_failed`, `*_with_warnings`, `*_with_notes`, `total_contigs`, `total_bp`, `total_genes`, `tables`, `warnings`, `notes`) followed by one TSV row per genome (or sample in `--meta` mode); `report.md` renders the human-readable summary, non-default options, translation-table counts, warning flags and notes with background descriptions, and items with errors/warnings, pointing to `report.tsv` for the full per-item table (no timestamps, timings, or directory paths).
- **`startle-<YYYYMMDDTHHMMSSZ>.log`** (or `--log`): **non-reproducible** runtime log with a UTC timestamp in its default filename (so reruns do not overwrite earlier logs), recording UTC timestamps, CLI invocation, input/output paths, per-genome elapsed times and throughput (`Mb/s`), and total wall time.

`--report`, `--report-md`, and `--log` can also be passed in single-file mode.

## `startle prodigal`

Accepts Prodigal's flags (`-i`, `-o`, `-a`, `-d`, `-f gbk|gff|sco` [default `gbk`], `-p single|meta`, `-g 11|4|25|11,4` [default `11`], `-c`, `-m`, `-n`, `-q`, `-t`, `-v`, plus pyrodigal's `-j` and `--load-bank`). Coordinates, IDs, FASTA headers, and `# Sequence Data` / `# Model Data` comments follow Prodigal's formats.

A symlink named `prodigal` pointing to `startle` dispatches to `startle prodigal`. Note the intentional differences:

- `-v` prints `startle <version>` and outputs identify `startle`: tools that explicitly check for Prodigal's version string (such as Prokka) will refuse to run.
- `-p meta` uses startle's own model bank: `--load-bank`, else `STARTLE_BANK`, else the one embedded in the release binaries.
- `--circular` (not an option of Prodigal's) calls genes across the origin, as in `startle predict`.
- `score` is startle's own log-likelihood ratio (different scale from Prodigal's). Calibrated `conf`, partial scores (`cscore`, `sscore`, ...), RBS motif strings, and `-s` are not emitted.

## Circular sequences

`--circular` treats every input as circular (finished chromosome, plasmid, or phage). Cut position does not affect genes, scores, or the trained model up to rounding. Only runs of 50+ `N` mark a gene partial. We ignore headers like `[topology=circular]`, so run linear contigs separately.

```bash
startle predict --circular genome.fna.gz -o genes.gff -a proteins.faa
```

Origin-spanning genes follow NCBI/PGAP conventions. For a gene from 21,137 to 246 on a 22,048 bp plasmid:

- **GFF3.** Each sequence gets a `region` line (`Is_circular=true`). Origin-spanning genes take one line with end past sequence length (`21137  22294`, i.e., 22,048 + 246). They stay complete (`partial=00`) unless cut by an `N` run, and sorting by start puts them last.
- **GenBank** (`startle prodigal -f gbk`). Writes `join(21137..22048,1..246)`, or `complement(join(21137..22048,1..246))` on the other strand.
- **FASTA headers and `sco`**: the coordinates of the GFF.

Tools slicing GFF coordinates must wrap to position 1 past the sequence end. Many truncate silently. `-a` and `-d` output full genes, and `--stops` accepts wrapped or in-bounds stops.

Assemblers sometimes repeat a circle's start at its end, breaking origin genes. `repeated_ends` warns of this.

## Output Formats & Gene Scores

- **GFF3**: `CDS` features in 1-based inclusive coordinates **including the stop codon**, with Prodigal-style `ID=<contig>_<n>`, `partial=XY` (5′/3′ contig edge or gap truncation), and `start_type` (`ATG`/`GTG`/`TTG`/`Edge`).
- **FASTA (`-a`, `-d`)**: headers follow Prodigal's `>contig_N # start # end # strand # ID=...;partial=...;start_type=...;gc_cont=...` format.
- **Gene score (GFF column 6)**: natural log-likelihood ratio of the gene vs intergenic sequence (codons, start codon, upstream context, length). Useful for ranking or filtering within a genome, but not a calibrated probability: long genes score higher, and neighbor interactions affect calling without entering the per-gene score. On the 23-genome benchmark, 3% of called genes score `<= 5` (64% match a reference stop, vs 98% above 5). Baselines (`longest`, `atg`) emit `.`.

## Automatic Translation-Table Selection (`-g 11,4`)

Under `-g 11,4`, `startle` first calls genes under table 11 and then evaluates whether the genome reads `TGA` as an amino acid (tables 4 and 25). For every gene ending in `TGA`, it scores the in-frame stretch after `TGA` (up to the next `TAA`/`TAG`) with the genome's own coding model, comparing against two per-contig controls: stretches after `TAA`/`TAG` stops and stretches after internal `TGG` codons (Trp).

Three models are compared by Bayes factors—pure table 11, pure table 4, and mixed (different contigs using different codes)—allowing contig-level rate overdispersion estimated from the controls. Table 4 is only called if chosen, so table-11 genomes pay virtually no overhead. Mixed bins receive the majority-base table plus a `mixed_code` flag.

A `# startle:` header comment reports the evidence as `key=value` fields:

- `tga_continues=k/n`, `taa_tag_continues=k/n`, `tgg_continues=k/n`: coding continuation counts after `TGA`, `TAA`/`TAG`, and internal `TGG`
- `ln_bf_4`, `ln_bf_mixed`: natural-log Bayes factors vs table 11
- `mixed_share_4`: base share assigned to table 4 under the mixed model
- `taa_tag_kappa`, `tgg_kappa`: posterior-median control concentration across contigs
- `density_11`, `density_4`: coding densities (`NA` when table 4 is not called)

## Flags for Unusual Inputs

`startle` does not abort on unusual inputs; it predicts what genes it can and emits flags both on stderr (unless `-q`) and as `# startle: flag <name>: <message>` comments in GFF3 output:

| Flag | Meaning |
|---|---|
| `no_sequence` | Input is empty |
| `empty_contigs` | One or more contigs have a header but zero bases |
| `duplicate_contig_ids` | Repeated contig IDs |
| `invalid_bases` | Characters outside DNA/IUPAC codes (e.g. protein or RNA input) |
| `repeated_ends` | With `--circular`, a sequence starts and ends with the same 20 or more bases |
| `no_genes` | No genes were called |
| `weak_coding_model` | Leave-one-gene-out coding LLR `<= 0`: input is too short to self-train (typically `< 30–50 kb`, up to `100 kb`) or not a microbial genome |
| `not_one_genome` | Over half the bases do not match the single fitted genome model (likely a metagenome; use `--meta`) |
| `heterogeneous_contigs` | *(Note, not a warning)* Some contigs diverge from the bulk model (plasmids or MAG contamination); the model is refitted without them and adapted per contig unless `--no-contig-adapt` is set |
| `mixed_code` | From `-g 11,4`: evidence that different contigs use different genetic codes |

With `--warnings-are-errors`, any warning flag (all flags except `heterogeneous_contigs`) causes `startle` to exit non-zero before writing output. In `gbk`/`sco` formats (`startle prodigal`), flags are printed to stderr only.

## Reproducibility

`startle --version` prints the version and git revision (`-dirty` if built from uncommitted changes):

```text
startle 0.1.0 (git revision: bdaff96...)
```

Use `--require-version` in pipelines to enforce an exact version or git commit prefix (at least 7 hex digits; `-dev` and `-dirty` builds never satisfy a release version):

```bash
startle predict --require-version 0.1.0 genome.fna.gz -o genes.gff
```
