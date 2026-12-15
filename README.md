# startle

A gene predictor for microbial genomes that aims to improve on Prodigal,
especially in the choice of translation start sites.

**Status: early development.** The CLI currently reads a genome and writes a
GFF3 file with no genes; see `docs/roadmap.md` for what comes next.

## Build

```bash
cargo build --release      # binary at target/release/startle
cargo test
```

Requires Rust 1.85 or newer.

## Usage

```bash
startle -i genome.fna[.gz] -o genes.gff -g 11
```

| Option | Meaning |
|---|---|
| `-i`, `--input` | FASTA, optionally gzipped: one genome, possibly several contigs |
| `-o`, `--output` | output GFF3 |
| `-g`, `--table` | translation table: 11 (default), 4 or 25 |
| `--stops` | oracle-stop mode: a file of known stops; only start sites are chosen (not used yet) |

Output: GFF3 with `CDS` features in 1-based inclusive coordinates that
**include the stop codon**, with a `partial` attribute for genes that run off a
contig edge.

## Documentation

- `GOALS.md`: the aim.
- `docs/design-notes.md`: modelling background (start selection as a chain
  DP rather than a general QUBO).
- `docs/roadmap.md`: development phases, the planned `--fast` mode, and what
  complexity gets handled when.

## Benchmark

startle is evaluated in a separate repository,
[startle-benchmarks](https://github.com/luispedro/startle-benchmarks), which
includes this one as a git submodule and compares it with Prodigal, pyrodigal
and Balrog on genomes with experimentally verified start sites.

## License

MIT; see `LICENSE`.
