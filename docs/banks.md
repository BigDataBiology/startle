# Metagenomic Model Banks

In metagenomic mode (`startle predict --meta`), contigs are too short to
self-train a full genome model independently. Instead, `startle` selects the
best-fitting pre-trained model for each contig from a `startle-bank v1` file
(pre-filtered by contig GC using the bank's `gc_window` header, always retaining
the closest model per translation table), then refines parameters toward the
contig via threshold-free Empirical Bayes MAP-EM adaptation.

## Official v0.1 Bank (GlobDB r232)

`--meta` uses the bank given with `--bank`, else the one in `STARTLE_BANK`, else the
default bank embedded in the release binaries.

The official v0.1 banks are archived on Zenodo at
**[doi:10.5281/zenodo.25732372](https://doi.org/10.5281/zenodo.25732372)**
(pinned in `bank.toml` and embedded in prebuilt release binaries) and built
deterministically from **GlobDB r232** (GTDB r232 taxonomy) using
[startle-benchmarks](https://github.com/BigDataBiology/startle-benchmarks):

- **46,161** high-quality prokaryotic clades selected (`completeness >= 90%`,
  `contamination < 5%`; 1 rep per GTDB genus, species resolution for candidate
  recoded lineages; RefSeq > GenBank > MAG).
- **230** chimeric or degenerate assemblies excluded automatically by `startle`
  quality warning flags (`not_one_genome`, `mixed_code`, `weak_coding_model`,
  `no_genes`).
- All **906** unflagged `startle`-detected table-4 genomes verified with pinned
  Codetta (`tga_n_used >= 100`): 475 table 4, 428 table 25, 0 false table-4
  calls, 3 weak calls excluded → **45,918** clean genomes.
- Weighted PAM `k`-medoids (`inv_sqrt_family` across Bacterial/Archaeal
  table-11 clades) on coding-hexamer JSD + upstream 30×4 motif PWM distance +
  start-codon JSD, pooling normalized sufficient statistics across every member
  of each cluster and estimating Empirical Bayes priors from within-cluster
  dispersion.

The recommended v0.1 default bank is **`k = 75`** (51 Bacteria t11, 15 Archaea
t11, 5 table 4, 4 table 25; `gc_window = 0.08`; **2.6 MB** gzipped with
per-member comments stripped). A `k = 100` alternative (`3.4 MB`,
`gc_window = 0.10`) and a compact `k = 5` medoid-only CI test bank (`91 KB`,
also committed at `tests/data/test_k5.bank.gz`) are included alongside portable
4-column `.spec.tsv` provenance files.

## `startle bank` Commands

### Inspect a bank

```bash
startle bank info startle-bank-v0.1-globdb-r232-k75.bank.gz
```

Prints the bank's IEEE CRC32 checksum, default `gc_window` (if set), header
comment, and a tab-separated summary of every cluster model (`name`, `table`,
`gc`, `n_genes`, Empirical Bayes priors `eb_hex`/`eb_starts`/`eb_ctx`/`eb_struct`,
and `comment`).

### Build a custom bank

Train individual models with `startle predict --save-model`, list cluster
assignments in a tab-separated spec file (`cluster_name\tmodel_path`, with `#`
comment lines and optional extra provenance columns ignored), and pool them:

```bash
startle bank build \
  -o custom.bank.gz \
  --spec clusters.spec.tsv \
  --base-dir path/to/models_root \
  --gc-window 0.08 \
  --comment "custom bank v1"
```

Add `--strip-member-comments` to omit pooled per-genome comments at build time.
Output compression is chosen automatically by file extension (`.bank`, `.gz`,
`.bz2`, `.xz`, or `.zst`).

### Edit metadata or strip comments

`startle bank edit` modifies comments or the default `gc_window` header of an
existing bank (and can also re-compress between formats):

```bash
# Produce a compact distribution bank (preserves exact numeric weights and CRC32)
startle bank edit full.bank.gz -o dist.bank.gz --strip-member-comments

# Set or clear the bank's default gc_window (updates CRC32 since it affects inference)
startle bank edit dist.bank.gz -o dist_gw08.bank.gz --gc-window 0.08
startle bank edit dist_gw08.bank.gz -o dist_nogw.bank.gz --clear-gc-window

# Replace or remove all comments
startle bank edit dist.bank.gz -o recommented.bank.gz --comment "my bank v1"
startle bank edit dist.bank.gz -o bare.bank.gz --strip-comments
```

Note that `comment` lines are excluded from the `crc32` checksum (so stripping
or editing comments leaves the checksum unchanged, proving the model weights
are untouched), while `gc_window` is included in the checksum because it
affects prediction.
