# startle

A gene predictor for microbial genomes that aims to improve on Prodigal,
especially in the choice of translation start sites.

**Status: active development.** Alongside the baselines (`--model longest`
and `--model atg`), startle implements a self-trained microbial gene model
built up one feature at a time up to
`--model coding-start-context-mix-length-beta-seed-overlap-gen-stopfree`
(codon Markov chain, balanced start-codon and 2-class upstream start-context
models, log-normal gene length prior, arbitrary-length learned adjacency/overlap
model, uncentred semi-Markov generative accounting, and a local-dinucleotide
stop-free atypical coding class), automatic translation-table selection
(`-g 11,4`), model export/import (`--save-model` / `--load-model`), and
metagenomic mode (`--meta` with `--load-bank` / `STARTLE_BANK`). See
`docs/roadmap.md` for benchmark results and next steps.

## Install

Released versions have prebuilt binaries for Linux (x86-64 and ARM64; the
`x86_64-unknown-linux-musl` one is static and runs on any Linux, but is about
10–20% slower) and macOS (Apple silicon and Intel) on the
[releases page](https://github.com/BigDataBiology/startle/releases).

To build from source:

```bash
cargo build --release      # binary at target/release/startle
cargo test
```

Requires Rust 1.92 or newer, but use a recent compiler: on E. coli, a build
with rustc 1.100 runs 4–6× faster than one with 1.98 (same output).

## Usage

startle uses subcommands:

- `startle predict` — modern gene-calling interface for genomes, MAGs, and metagenomes
- `startle prodigal` — Prodigal's options and output formats (auto-selected when invoked via a `prodigal` symlink)
- `startle bank` — build (`bank build`) or inspect (`bank info`) metagenomic model banks
- `startle completions` — print a shell completion script (see below)

```bash
# Modern interface (defaults: full model, automatic table 11/4 detection, multi-contig adaptation)
startle predict genome.fna.gz -o genes.gff -a proteins.faa -d genes.fna

# Metagenomic mode
startle predict --meta --bank models.bank.gz -i contigs.fna.gz -o genes.gff -a proteins.faa

# Prodigal's options and output formats (see the differences below)
startle prodigal -i genome.fna -a proteins.faa -f gff -o genes.gff -q

# Build or inspect a model bank
startle bank build -o models.bank.gz --spec clusters.tsv
startle bank info models.bank.gz
```

### Shell completion

`startle completions SHELL` prints a completion script for bash, fish, [luish](https://github.com/luispedro/luish) or zsh. To load it in every shell, add the line for yours to its startup file:

```bash
source <(startle completions bash)                       # ~/.bashrc
startle completions fish | source                        # ~/.config/fish/config.fish
plugin load -c "$(startle completions luish)" startle    # ~/.config/luish/luishrc
source <(startle completions zsh)                        # ~/.zshrc, after compinit
```

The luish script needs luish's standard plugin `std.completion`.

### Flags: unusual inputs

startle does not stop at an odd input: it calls what genes it can and flags what is odd, as a warning on stderr (unless `-q`) and as a comment line in the GFF, `# startle: flag <name>: <message>`. Check the flags, above all when running many genomes:

| Flag | Meaning |
|---|---|
| `no_sequence` | the input is empty |
| `empty_contigs` | some contigs have a header but no sequence: the file may be incomplete |
| `duplicate_contig_ids` | several contigs have the same name, so the output does not tell them apart |
| `invalid_bases` | some characters are not DNA codes (A, C, G, T or IUPAC ambiguity codes), as in protein or RNA |
| `no_genes` | no genes were found |
| `weak_coding_model` | the genes found do not support each other: the coding model learned from all the others does not predict a gene better than background sequence does. The input is too short to learn from (most genomes need 30–50 kb, some up to 100 kb), or is not a microbial genome; do not rely on the calls |
| `not_one_genome` | most of the input does not match the one genome model learned from it: probably a metagenome, which needs `--meta`. Mixtures of a few species may only get `heterogeneous_contigs` |
| `heterogeneous_contigs` | (a note, not a warning) some contigs do not match the genome's model, e.g. divergent plasmids or contamination in a MAG. The model is refitted without them, and adapted to each of them, unless `--no-contig-adapt` is set |
| `mixed_code` | from `-g 11,4`: part of the genome seems to read TGA as an amino acid (see below) |

With `--warnings-are-errors`, any warning, flags included, makes startle fail before it writes any output. The exception is `heterogeneous_contigs`: it is common in ordinary genomes with plasmids and in MAGs, and startle adapts to those contigs, so it is only a note (`startle: note:` on stderr) and never makes startle fail. A contaminated MAG or a mixture of a few species can therefore pass; look for this flag in the GFF if that matters to you. Inputs that cannot be read (not FASTA, or a truncated compressed file) are always errors.

The `gbk` and `sco` formats of `startle prodigal` have no place for flags: there they are only on stderr.

### Reproducibility

`startle --version` prints the version and the git commit startle was built from, with `-dirty` added if the source had uncommitted changes:

```
startle 0.3.1 (git revision: a141d24...)
```

With `--require-version`, any command fails before doing anything unless it is run by exactly that startle, given as a version or as a commit ID (at least 7 digits):

```bash
startle predict --require-version 0.3.1 genome.fna.gz -o genes.gff
startle predict --require-version a141d24 genome.fna.gz -o genes.gff
```

Development versions end in `-dev`: `0.3.1-dev` is not accepted as `0.3.1`. Builds with uncommitted changes always fail this check. Builds from a git checkout, a GitHub source archive or a published crate know their commit; others print `unknown`, and only a version can be required of them.

### `startle predict` options

| Option | Meaning |
|---|---|
| `-i`, `--input` / `[INPUT]` | FASTA, optionally compressed with gzip, bzip2, xz or zstd (recognised by content; `-` or omitted reads from stdin) |
| `-o`, `--gff` | output GFF3 (`-` for stdout; compressed if named `.gz`, `.bz2`, `.xz` or `.zst`; defaults to stdout if no other output flag is given) |
| `-a`, `--faa`, `--proteins` | output protein translations FASTA with Prodigal-compatible headers (compressed if named `.gz`, `.bz2`, `.xz` or `.zst`) |
| `-d`, `--fna`, `--genes` | output nucleotide CDS FASTA with Prodigal-compatible headers (compressed if named `.gz`, `.bz2`, `.xz` or `.zst`) |
| `--no-stop-codon` | omit trailing `*` stop characters in protein FASTA (`-a`/`--faa`) |
| `-g`, `--table` | translation table: `11`, `4`, `25`, or `11,4` (defaults to `11,4` in genomics self-training mode, `11` for baselines/`--stops`) |
| `--meta` | metagenomic mode: per-contig bank selection (GC pre-filter window `0.12`) and threshold-free Empirical Bayes MAP-EM adaptation using `--bank` or `STARTLE_BANK` |
| `--bank`, `--load-bank` | metagenomic model bank file (`startle-bank v1`, optionally compressed) |
| `--gc-window`, `--bank-gc-window` | with `--meta` / `--bank`: evaluate only bank models within this GC distance of each contig (always retaining the closest per table) |
| `--adapt-prior` | with `--meta` / `--bank`: override MAP-EM prior strength in effective genes (`0` disables adaptation; omitted under `--meta` uses each bank model's Empirical Bayes prior) |
| `-c`, `--closed` | closed ends: disallow partial genes running off contig edges |
| `--no-contig-adapt` | in genomics mode on multi-contig inputs: disable default per-contig heterogeneity detection, host refitting, and James-Stein Empirical Bayes adaptation |
| `--contig-stats` | in genomics mode on multi-contig inputs: write per-contig fit and heterogeneity diagnostics (Bayes factors, posterior discordance probability) to a TSV file |
| `--model` | `default` (full `-gen-stopfree` model), baselines `longest` / `atg`, or historical ablation names (`coding`, `coding-start`, ..., `coding-...-gen-stopfree`) |
| `--stops` | oracle-stop mode: one gene per stop in this TSV (`seqid\tstrand\tstop`, 1-based; no length limit, no overlap resolution) |
| `--max-rounds` | maximum rounds of self-training (default 20, stops early at fixed point) |
| `--save-model` | save the trained model's additive sufficient statistics (`startle-model v1`) |
| `--model-comment` | optional provenance comment stored in `--save-model` (defaults to `genome=<input>`) |
| `--load-model` | predict directly using a saved `startle-model v1` file (skips self-training) |
| `--require-version` | fail unless this is the given version or commit (see Reproducibility) |
| `--warnings-are-errors` | fail, without writing any output, if there is any warning (all flags but `heterogeneous_contigs`; see Flags) |
| `-v`, `--verbose` / `-q`, `--quiet` | print training/heterogeneity/bank diagnostics to stderr, or suppress warnings |

### `startle prodigal` options

Accepts Prodigal's flags (`-i`, `-o`, `-a`, `-d`, `-f gbk|gff|sco` [default `gbk`], `-p single|meta`, `-g 11|4|25|11,4` [default `11`], `-c`, `-m`, `-n`, `-q`, `-t`, `-v`, plus pyrodigal's `-j` and `--load-bank`). Coordinates, IDs, FASTA headers and the `# Sequence Data` / `# Model Data` comments follow Prodigal's formats.

A symlink named `prodigal` that points to `startle` runs `startle prodigal`, so tools that call `prodigal` can be tried with startle. It is not a complete replacement:

- `-v` prints `startle <version>`, and the output names startle: tools that check for Prodigal or its version (such as Prokka) refuse to run.
- `-p meta` needs a model bank (`STARTLE_BANK`). CheckM, CheckM2, GTDB-Tk and Prokka use this mode for genomes under 100 kb.
- `score` is startle's own (see below), on another scale than Prodigal's: do not reuse a cut-off chosen for Prodigal. There are no confidences (`conf`), partial scores (`cscore`, `sscore`, ...) or RBS motifs in the output, and `-s` is not implemented.

Output: GFF3 with `CDS` features in 1-based inclusive coordinates that
**include the stop codon**, with Prodigal-style `partial=XY` (the gene runs off
the left/right contig edge) and `start_type` attributes.

The score (GFF column 6) says how much better the gene is explained as a gene
than as intergenic sequence: the natural logarithm of the likelihood ratio,
from its codons, start codon, the bases around its start, and its length. Use
it to rank or filter the genes of one genome. It is not a probability, and it
overstates the evidence, as it treats codons as nearly independent. On the 23
genomes of our benchmark, 3% of the genes score 5 or less; 64% of these end at
the stop codon of a gene in the reference annotation, against 98% of the others. Long
genes score higher, so a high cut-off removes mostly short genes, real ones
included. How a gene fits with its neighbours affects which genes are called,
but is not in the score. Called genes score above zero, except with `--stops`,
where every given stop gets a gene. The `longest` and `atg` baselines have no scores (`.`).

Protein and nucleotide
FASTA headers follow Prodigal's `>contig_N # start # end # strand # ID=...;partial=...;start_type=...;gc_cont=...` format.

With `-g 11,4`, genes are called under table 11, and startle asks whether
the genome reads TGA as a stop. In a genome that reads it as an amino acid
(tables 4 and 25), the table-11 call cuts genes short at TGA, and coding
sequence goes on past it in the same frame. So for every gene's stop codon,
startle scores the in-frame stretch after it (up to the next TAA or TAG) with
the genome's own coding model, and asks whether coding continues past TGA as
it does past TAA and TAG, which are stops in both tables, or as it does past
internal TGG codons (Trp, which TGA codes for in table 4; scored up to the
gene's own stop). Both controls are counted per contig: each contig's TGA
ends are compared with its own controls' counts, plus pseudo-counts at the
genome's rates (as many as the controls' spread across contigs allows), so
that the models allow for rates that vary between contigs as much as the
controls'. Three models are
compared by Bayes factors: TGA is a stop (table 11), TGA is read through on
every contig (table 4), or on some contigs only (mixed). Genes are called under table 4 only if it is chosen, so on most
genomes `-g 11,4` costs no more than `-g 11`. A mixed genome, such as a bin
holding contigs of an organism or phage that reads TGA as an amino acid, gets
the table of the majority of its bases and is flagged. A `# startle:` comment
line after the GFF header gives the table chosen and its evidence as
`key=value` fields:

- `tga_continues=k/n`, `taa_tag_continues=k/n`, `tgg_continues=k/n`: under
  table 11, the stretches after genes ending in TGA, after genes ending in
  TAA or TAG, and after internal TGG codons, and in how many coding continues;
- `ln_bf_4`, `ln_bf_mixed`: natural-log Bayes factors of the table-4 and the
  mixed model against table 11;
- `mixed_share_4`: under the mixed model, the share of bases on table-4 contigs;
- `taa_tag_kappa`, `tgg_kappa`: for each control, the pseudo-counts at the
  genome's rate that a contig's rate gets (posterior median; the smaller, the
  more the rate varies between contigs);
- `density_11`, `density_4`: coding densities (`NA` if table 4 was not called).

The evidence needs a coding model trained on a whole genome's genes, so
use `-g 11,4` with one of the `coding` models. Table 25 has the same stop
codons as table 4, and so the same genes: it differs only in the amino acid TGA
codes for.

## Documentation

- `GOALS.md`: the aim.
- `docs/design-notes.md`: modelling background (start selection as a chain
  DP rather than a general QUBO; what Prodigal's source does).
- `docs/roadmap.md`: development phases with their results, speed, the
  planned `--fast` mode, and what complexity gets handled when.

## Benchmark

startle is evaluated in a separate repository,
[startle-benchmarks](https://github.com/BigDataBiology/startle-benchmarks), which
includes this one as a git submodule and compares it with Prodigal, pyrodigal,
Balrog and deeprok on genomes with experimentally verified start sites, and
tests its choice of translation table on metagenome-assembled genomes.

## License

MIT; see `LICENSE`.
