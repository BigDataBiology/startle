# ChangeLog

Changes that matter to users, newest first. How the model developed before the
first release is in `docs/model-history.md`.

## 0.2.0 (unreleased)

- Evaluate internal start codons alongside the 5′-edge partial candidate on
  5′-open ORFs (`open_5p`), instead of forcing all 5′-open ORFs to extend to the
  contig edge. Cuts false 5′-partial calls on complete genes by ~56–62% across
  500 bp–20 kb metagenomic fragments (+0.1–1.0 pp 3′ sensitivity, +8.9 pp
  verified start accuracy on 500 bp contigs, and +23–33 pp exact start accuracy
  on transcripts with 15–60 bp 5′ UTRs) while preserving >99.1% of genuine
  5′-partial calls and leaving whole-genome accuracy unchanged.
- Faster metagenomic (`--meta`) overlap-shape fitting during adaptation:
  accelerate untruncated `Geometrics::fit_with_init` calls with
  Varadhan–Roland SQUAREM (S3), domain checks, and a monotone log-likelihood
  safeguard falling back to plain EM (~13% faster single-threaded and ~10–17%
  faster on 4 threads on the 23-genome 5 kb `--meta` benchmark, with
  byte-identical outputs on the 23-genome × 9-length fragment suite and
  whole-genome prediction kept on plain EM).
- `--circular` (`startle predict`, `startle prodigal`) treats all inputs as
  circular and calls genes across the origin, independent of cut point. Follows
  NCBI/PGAP conventions (`end > length` in GFF3, `join` in GenBank). Adds
  `repeated_ends` when a sequence repeats its start at its end.
- Compact binary model bank format (`STBK\x01`, `--binary` on `startle bank build`
  and `startle bank edit`, auto-detected on load) and direct single-pass zstd
  decompression for in-memory banks: release builds now embed the default `k=75`
  bank as `.bank.bin.zst` (`2.33 MB` vs `2.72 MB` for `.bank.gz`), cutting bank
  load time by ~5–6× (~5× less CPU) while remaining bit-for-bit identical in
  memory, `crc32`, and predictions.
- Faster metagenomic (`--meta`) prediction: reuse per-worker scratch buffers
  across contigs and Stage-2 candidate models (background hexamer counts,
  screening lists, context weights, suffix-score arena, DP arrays, and start
  scores) while keeping outputs bit-for-bit identical (~19% faster on the
  23-genome 500 bp benchmark, single-threaded, with slightly lower peak RSS).
- Faster model bank loading: replace the hand-rolled byte-by-byte CRC32 table
  with `flate2::Crc` and hash complete lines directly from input slices without
  per-byte buffering (~36% faster bank load single-threaded and ~29% faster on
  4 threads; ~5–8% faster end-to-end on *E. coli* `--meta` benchmarks).
- Faster overlap concentration fitting during adaptation: fold counts `<= 1`
  out of the leave-one-out grid search in `OverlapDist::fit` (~7.7% faster
  on the 23-genome 5 kb `--meta` benchmark, single-threaded).
- Multithreading (`-j`/`--threads` / `--jobs`, default `1`; `-j auto` or `-j 0`
  respects CPU affinity, Linux cgroup quotas, and HPC scheduler variables such as
  `SLURM_CPUS_PER_TASK`, `PBS_NP`, `NCPUS`, `NSLOTS`, `LSB_DJOB_NUMPROC`, and
  `OMP_NUM_THREADS`): parallelises across genomes in directory mode and across
  contigs in `--meta` and multi-contig genomics modes with bit-for-bit identical
  outputs.
- Directory mode in `startle predict` (`-i`/`--input-dir <DIR>` with `-O`/`--out-dir <DIR>`):
  processes every FASTA file in a directory (optional `-x`/`--ext`, `--outputs`,
  `--output-compression`), writes per-genome outputs, bit-for-bit reproducible
  summary reports (`report.tsv` / `--report` and human-readable `report.md` /
  `--report-md`) with genome counts, flags, and notes, and a separate timestamped
  runtime log (`startle-<UTC>.log` / `--log`) with timestamps and timings.

## 0.1.0 (2026-12-30)

First public release, as an early beta.

- `startle predict`: genes of single genomes and MAGs, with a model trained on the
  genome itself. Writes GFF3 with gene scores, proteins and gene sequences.
- `--meta`: genes of metagenomic contigs, with a bank of 75 pre-trained models
  (from GlobDB r232; <https://doi.org/10.5281/zenodo.25732372>) embedded in the
  release binaries. Builds from source can embed it with `STARTLE_EMBED_BANK`.
- `-g 11,4` (the default): chooses between translation tables 11 and 4 from the
  genome. Tables 4, 11 and 25 can be given.
- Contigs that do not match the rest of the genome (plasmids, contamination) get
  parameters of their own.
- `startle prodigal`: Prodigal's options and output formats, also through a
  symlink named `prodigal`. It always identifies itself as startle.
- `startle bank`: builds, edits and inspects model banks.
- `startle completions`: for bash, fish, luish and zsh.
- Flags unusual inputs instead of failing; `--warnings-are-errors` makes them
  errors.
- Reads and writes gzip, bzip2, xz and zstd.
- Same input, same output; `--require-version` pins the version in a pipeline.
