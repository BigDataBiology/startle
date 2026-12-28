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

For `--meta` mode, `startle` uses a pre-trained `startle-bank v1` file built
from GlobDB r232 (recommended default: `k=75`, 2.6 MB).

- Download the v0.1 bank from Zenodo (see [Model Banks](banks.md)), then either
  pass `--bank path/to/bank.gz` or set `STARTLE_BANK`:

```bash
export STARTLE_BANK=/path/to/startle-bank-v0.1-globdb-r232-k75.bank.gz
startle predict --meta contigs.fa.gz -o genes.gff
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
