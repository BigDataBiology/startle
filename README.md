# startle

A gene predictor for microbial genomes that aims to improve on Prodigal,
especially in the choice of translation start sites.

**Status: early development.** So far there are trivial baselines
(`--model longest` and `--model atg`) and a self-trained model built up one
feature at a time: coding potential only (`--model coding`), with learned
start-codon priors (`--model coding-start`), with a learned model of the bases
around the start (`--model coding-start-context`), and with that model's
upstream part split into two learned classes, such as genes with and without
a Shine-Dalgarno site (`--model coding-start-context-mix`), and with a
learned prior on gene length on top of that
(`--model coding-start-context-mix-length`, the best so far).
It finds genes nearly as well as Prodigal; its starts are better than
Prodigal's on some benchmark genomes and still worse on others. See
`docs/roadmap.md` for results and what comes next.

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
| `--model` | `longest` (default; most upstream start of each ORF) or `atg` (most upstream ATG, else GTG/TTG): baselines that keep genes ≥ 90 bp and resolve overlaps greedily by length. `coding`: genes ≥ 90 bp scored by a self-trained coding log-likelihood ratio (a first-order Markov chain on codons); the non-overlapping set with the best total score. `coding-start`: as `coding`, plus per-genome learned ATG/GTG/TTG weights. `coding-start-context`: as `coding-start`, plus learned weights for the bases around the start codon (30 bp upstream, 15 downstream). `coding-start-context-mix`: as `coding-start-context`, but the upstream bases are scored by a mixture of two learned classes. `coding-start-context-mix-length`: as `coding-start-context-mix`, plus the log-probability of the gene's length under a learned log-normal distribution (short genes are less likely) |
| `--stops` | oracle-stop mode: one gene per stop in this file, with only its start chosen by `--model` (no length limit, no overlap resolution). Tab-separated: sequence ID, strand (`+`/`-`), 1-based coordinate of the stop codon's last base on its strand (the GFF end on `+`, the GFF start on `-`); `#` lines are comments. Stops that give no gene are reported on stderr |
| `--max-rounds` | `coding` models: most rounds of self-training (default 20, at least 1); it stops earlier once a round predicts the same genes as the one before |
| `-v`, `--verbose` | `coding` models: print what each self-training round did to stderr (start-codon weights, genes predicted and how many are new, start codons used, and how far starts are downstream of their ORF's most upstream start) |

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
written to stderr as warnings (so far only `mixed_code`). The evidence needs a
coding model trained on a whole genome's genes, so use `-g 11,4` with one of
the `coding` models. Table 25 has the same stop codons as table 4, and so the
same genes: it differs only in the amino acid TGA codes for.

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
