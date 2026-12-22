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

Requires Rust 1.85 or newer, but use a recent compiler: on E. coli, a build
with rustc 1.100 runs 4–6× faster than one with 1.85 or 1.98 (same output).

## Usage

```bash
startle -i genome.fna[.gz] -o genes.gff -g 11
```

| Option | Meaning |
|---|---|
| `-i`, `--input` | FASTA, optionally gzipped: one genome, possibly several contigs |
| `-o`, `--output` | output GFF3 |
| `-g`, `--table` | translation table: 11 (default), 4 or 25, or `11,4` to choose between 11 and 4 (see below) |
| `--model` | `longest` (default) or `atg` (baselines); or self-trained models adding one feature at a time: `coding`, `coding-start`, `coding-start-context`, `coding-start-context-mix`, `coding-start-context-mix-length`, `coding-start-context-mix-length-beta`, `...-seed`, `...-overlap`, `...-gen`, `...-gen-stopfree` (see `docs/roadmap.md`) |
| `--stops` | oracle-stop mode: one gene per stop in this file, with only its start chosen by `--model` (no length limit, no overlap resolution). Tab-separated: sequence ID, strand (`+`/`-`), 1-based coordinate of the stop codon's last base on its strand (the GFF end on `+`, the GFF start on `-`); `#` lines are comments. Stops that give no gene are reported on stderr |
| `--max-rounds` | `coding` models: most rounds of self-training (default 20, at least 1); it stops earlier once a round predicts the same genes as the one before |
| `--save-model` | save the trained model's additive sufficient statistics (`startle-model v1`) to a file (`coding` models only) |
| `--load-model` | predict directly using a saved `startle-model v1` file (skips self-training; uses the saved table and features) |
| `--meta` | metagenomic mode: enable default bank settings (GC pre-filter window `0.12`, threshold-free Empirical Bayes MAP-EM adaptation) on the bank from `--load-bank` or `STARTLE_BANK` |
| `--load-bank` | metagenomic model bank file (plain or gzipped `startle-bank v1`): score each contig independently and select the model maximizing joint semi-Markov log-likelihood |
| `--bank-gc-window` | with `--meta` / `--load-bank`: evaluate only bank models within this GC distance of each contig (always retaining the closest model per translation table) |
| `--adapt-prior` | with `--meta` / `--load-bank`: override MAP-EM prior strength in effective genes (`0` disables adaptation; omitted under `--meta` uses each bank model's data-driven Empirical Bayes prior) |
| `--no-contig-adapt` | in genomics mode on multi-contig inputs: disable default per-contig heterogeneity detection, host refitting, and James-Stein Empirical Bayes adaptation on discordant contigs |
| `--contig-stats` | in genomics mode on multi-contig inputs: write per-contig fit and heterogeneity diagnostics (Bayes factors, posterior discordance probability) to a TSV file |
| `-v`, `--verbose` | print per-round self-training diagnostics (single mode) or per-contig winning bank model and log-likelihood (`--meta` / `--load-bank`) to stderr |

Output: GFF3 with `CDS` features in 1-based inclusive coordinates that
**include the stop codon**, with Prodigal-style `partial=XY` (the gene runs off
the left/right contig edge) and `start_type` attributes.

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

Flags are further comment lines, `# startle: flag <name>: <message>`, also
written to stderr as warnings: `mixed_code` (from `-g 11,4`) and
`heterogeneous_contigs` (on multi-contig genomics inputs when contigs do not
match the bulk genome model, e.g. divergent plasmids or MAG contamination;
discordant contigs are automatically excluded from a clean host refit and
adapted via James-Stein Empirical Bayes MAP-EM unless `--no-contig-adapt` is
set). The evidence needs a coding model trained on a whole genome's genes, so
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
