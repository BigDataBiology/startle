# Install

## Prebuilt Binaries

Prebuilt archives for Linux (x86-64 glibc, static x86-64 musl, and ARM64) and
macOS (Apple silicon and Intel) are attached to each release on the
[GitHub Releases page](https://github.com/BigDataBiology/startle/releases).

```bash
# Example (Linux x86-64 glibc)
tar xzf startle-v0.1.0-x86_64-unknown-linux-gnu.tar.gz
./startle-v0.1.0-x86_64-unknown-linux-gnu/startle --version
```

*(The static `x86_64-unknown-linux-musl` binary runs on any Linux distribution
without glibc version constraints, at ~10–20% lower throughput than glibc.)*

## Building from Source

Requires Rust **1.92 or newer** (recent `rustc` releases are substantially
faster at runtime):

```bash
git clone https://github.com/BigDataBiology/startle.git
cd startle
cargo build --release      # binary at target/release/startle
cargo test
```

## Metagenomic Model Bank

Prebuilt release binaries **embed the default v0.1 GlobDB r232 model bank**
(`k=75`, `2.6 MB`, [doi:10.5281/zenodo.25732372](https://doi.org/10.5281/zenodo.25732372)),
so `startle predict --meta` and `startle prodigal -p meta` work out of the box.

When building from source, download the bank from Zenodo (see `bank.toml` for
the pinned URL and SHA-256) and either pass it at runtime or embed it at build
time:

```bash
curl -fL "https://zenodo.org/records/25732372/files/startle-bank-v0.1-globdb-r232-k75.bank.gz?download=1" \
  -o startle-bank-v0.1-globdb-r232-k75.bank.gz

# Option A: pass at runtime via --bank or STARTLE_BANK
export STARTLE_BANK=$PWD/startle-bank-v0.1-globdb-r232-k75.bank.gz
startle predict --meta contigs.fa.gz -o genes.gff

# Option B: embed directly into your compiled binary
STARTLE_EMBED_BANK=$PWD/startle-bank-v0.1-globdb-r232-k75.bank.gz cargo build --release
```

## Shell Completions

`startle completions SHELL` prints completion scripts for `bash`, `fish`,
[`luish`](https://github.com/luispedro/luish), and `zsh`:

```bash
source <(startle completions bash)                       # ~/.bashrc
startle completions fish | source                        # ~/.config/fish/config.fish
plugin load -c "$(startle completions luish)" startle    # ~/.config/luish/luishrc
source <(startle completions zsh)                        # ~/.zshrc, after compinit
```

The `luish` script requires luish's standard `std.completion` plugin.
