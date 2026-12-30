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

# Metagenomic contigs
startle predict --meta contigs.fna.gz -o genes.gff -a proteins.faa
```

| Option | Meaning |
|---|---|
| `-i`, `--input` / `[INPUT]` | FASTA, optionally compressed with gzip, bzip2, xz, or zstd (detected by content; `-` or omitted reads from stdin) |
| `-o`, `--gff` | Output GFF3 (`-` for stdout; compressed if named `.gz`, `.bz2`, `.xz`, or `.zst`; defaults to stdout if no other output flag is given) |
| `-a`, `--faa`, `--proteins` | Output protein translations FASTA with Prodigal-compatible headers (compressed by extension) |
| `-d`, `--fna`, `--genes` | Output nucleotide CDS FASTA with Prodigal-compatible headers (compressed by extension) |
| `--no-stop-codon` | Omit trailing `*` stop characters in protein FASTA (`-a`/`--faa`) |
| `-g`, `--table` | Translation table: `11`, `4`, `25`, or `11,4` (defaults to `11,4` in genomics mode, `11` for baselines/`--stops`) |
| `--meta` | Metagenomic mode: per-contig bank selection and Empirical Bayes MAP-EM adaptation, with the bank from `--bank`, else `STARTLE_BANK`, else the one embedded in the release binaries |
| `--bank`, `--load-bank` | Metagenomic model bank file (`startle-bank v1`, optionally compressed) |
| `--gc-window`, `--bank-gc-window` | Override the GC pre-filter window (defaults to the bank's `gc_window` header, or `0.12` under `--meta`; always retains the closest model per table) |
| `--adapt-prior` | Override MAP-EM prior strength in effective genes (`0` disables adaptation; omitted under `--meta` uses each bank model's Empirical Bayes prior) |
| `-c`, `--closed` | Closed ends: disallow partial genes running off contig edges |
| `--no-contig-adapt` | Disable per-contig heterogeneity detection, host refitting, and Empirical Bayes adaptation on multi-contig inputs |
| `--contig-stats` | Write per-contig fit and heterogeneity diagnostics (Bayes factors, posterior discordance probability) to a TSV file |
| `--model` | `default` (full model) or baselines `longest` / `atg` |
| `--stops` | Oracle-stop mode: call one gene per stop in a 1-based TSV (`seqid\tstrand\tstop`) |
| `--max-rounds` | Maximum rounds of self-training (default 20; stops early at fixed point) |
| `--save-model` | Save trained model sufficient statistics (`startle-model v1`) |
| `--model-comment` | Optional provenance comment stored in `--save-model` (defaults to `genome=<input>`) |
| `--load-model` | Predict directly using a saved `startle-model v1` file (skips self-training) |
| `--require-version` | Fail unless the binary matches the given version or git commit (see [Reproducibility](#reproducibility)) |
| `--warnings-are-errors` | Fail before writing output if any warning flag is raised (all flags except `heterogeneous_contigs`) |
| `-v`, `--verbose` / `-q`, `--quiet` | Print training/heterogeneity/bank diagnostics to stderr, or suppress warnings |

## `startle prodigal`

Accepts Prodigal's flags (`-i`, `-o`, `-a`, `-d`, `-f gbk|gff|sco` [default `gbk`], `-p single|meta`, `-g 11|4|25|11,4` [default `11`], `-c`, `-m`, `-n`, `-q`, `-t`, `-v`, plus pyrodigal's `-j` and `--load-bank`). Coordinates, IDs, FASTA headers, and `# Sequence Data` / `# Model Data` comments follow Prodigal's formats.

A symlink named `prodigal` pointing to `startle` dispatches to `startle prodigal`. Note the intentional differences:

- `-v` prints `startle <version>` and outputs identify `startle`: tools that explicitly check for Prodigal's version string (such as Prokka) will refuse to run.
- `-p meta` uses startle's own model bank: `--load-bank`, else `STARTLE_BANK`, else the one embedded in the release binaries.
- `score` is startle's own log-likelihood ratio (different scale from Prodigal's). Calibrated `conf`, partial scores (`cscore`, `sscore`, ...), RBS motif strings, and `-s` are not emitted.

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
