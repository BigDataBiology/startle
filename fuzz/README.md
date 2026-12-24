# Fuzzing startle

Coverage-guided fuzzing of everything startle reads. Any input must give a
result or an error, never a panic, and results must be well formed. `src/lib.rs`
says what each target checks:

| Target | Input |
|---|---|
| `decompress` | a file in any of the compressed formats |
| `roundtrip` | data to compress and decompress in each format |
| `fasta` | FASTA (or FASTQ), then gene prediction with a fixed model |
| `model` | a saved model, then prediction, pooling, writing it back |
| `bank` | a model bank, then prediction |
| `stops` | a stop list, then oracle-stop prediction |

It needs nightly Rust, a C++ compiler and `cargo install cargo-fuzz`. This
directory is a crate of its own, so startle's build needs none of them.

```bash
cargo +nightly fuzz run fasta fuzz/corpus/fasta fuzz/seeds/fasta -- -max_total_time=600
```

(`fuzz/corpus/fasta`, not in git, gets the new inputs found: `mkdir -p` it
first. For `model` and `bank`, a line `@hexamers` in the input stands for the
hexamer counts in `src/hexamers.txt`.)

## When it finds something

1. `cargo +nightly fuzz tmin <target> fuzz/artifacts/<target>/crash-...` makes
   the input smaller.
2. Copy it to `fuzz/seeds/<target>/`, with a name that says what it is.
3. Fix the bug.

`cargo test` runs every seed through the same checks (`tests/fuzz_seeds.rs`), with
stable Rust and no fuzzer, so the bug cannot come back unnoticed.
`.github/workflows/fuzz.yml` fuzzes each target for 10 minutes every week.
