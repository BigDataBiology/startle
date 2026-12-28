//! Finds the git commit startle is built from, for `src/version.rs`. In order:
//! this directory's git checkout; `.cargo_vcs_info.json`, which `cargo package`
//! adds; `git-archival.txt`, which `git archive` (so GitHub's source archives)
//! fills in. Only a checkout can be checked for changes; from none of these,
//! the commit is unknown.

use std::path::{Path, PathBuf};
use std::process::Command;

struct Source {
    commit: String,
    dirty: bool,
}

fn main() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let source = from_checkout(&dir).or_else(|| from_cargo_package(&dir)).or_else(|| from_archive(&dir));
    let (commit, dirty) = source.map_or((String::new(), false), |s| (s.commit, s.dirty));
    let revision = match (commit.as_str(), dirty) {
        ("", _) => "unknown".to_string(),
        (c, false) => c.to_string(),
        (c, true) => format!("{c}-dirty"),
    };
    let version = std::env::var("CARGO_PKG_VERSION").unwrap();
    println!("cargo:rustc-env=STARTLE_COMMIT={commit}");
    println!("cargo:rustc-env=STARTLE_DIRTY={}", if dirty { "1" } else { "" });
    println!("cargo:rustc-env=STARTLE_LONG_VERSION={version} (git revision: {revision})");

    println!("cargo:rustc-check-cfg=cfg(startle_embedded_bank)");
    println!("cargo:rerun-if-env-changed=STARTLE_EMBED_BANK");
    if let Some(raw) = std::env::var_os("STARTLE_EMBED_BANK")
        && !raw.is_empty()
    {
        let p = PathBuf::from(&raw);
        let full = if p.is_absolute() { p } else { dir.join(p) };
        let canon = full
            .canonicalize()
            .unwrap_or_else(|e| panic!("STARTLE_EMBED_BANK={} not readable: {e}", full.display()));
        println!("cargo:rerun-if-changed={}", canon.display());
        println!("cargo:rustc-cfg=startle_embedded_bank");
        println!("cargo:rustc-env=STARTLE_EMBED_BANK_PATH={}", canon.display());
    }
}

/// Output of a git command run in `dir`, or None if it fails.
fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("--no-optional-locks").args(args).current_dir(dir).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8(out.stdout).ok()?.trim_end().to_string())
}

fn from_checkout(dir: &Path) -> Option<Source> {
    // Not a repository that merely contains this source (e.g. a vendored copy).
    let top = PathBuf::from(git(dir, &["rev-parse", "--show-toplevel"])?);
    if top.canonicalize().ok()? != dir.canonicalize().ok()? {
        return None;
    }
    let commit = git(dir, &["rev-parse", "HEAD"])?;
    // Untracked files are not part of the build unless a tracked file changes.
    let dirty = !git(dir, &["status", "--porcelain", "--untracked-files=no"])?.is_empty();

    // Run again when a tracked file changes, or HEAD moves.
    let mut watch: Vec<PathBuf> = git(dir, &["ls-files", "-z"])?.split_terminator('\0').map(PathBuf::from).collect();
    let mut refs = vec!["HEAD".to_string(), "logs/HEAD".to_string()];
    refs.extend(git(dir, &["symbolic-ref", "-q", "HEAD"]));
    for r in refs {
        let path = dir.join(git(dir, &["rev-parse", "--git-path", &r])?);
        // A missing file would make cargo run this every time.
        if path.exists() {
            watch.push(path);
        }
    }
    for path in watch {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    Some(Source { commit, dirty })
}

fn from_cargo_package(dir: &Path) -> Option<Source> {
    let info: String =
        std::fs::read_to_string(dir.join(".cargo_vcs_info.json")).ok()?.split_whitespace().collect();
    let commit = info.split_once("\"sha1\":\"")?.1.split('"').next()?;
    // Set by `cargo package --allow-dirty`.
    is_commit(commit).then(|| Source { commit: commit.to_string(), dirty: info.contains("\"dirty\":true") })
}

fn from_archive(dir: &Path) -> Option<Source> {
    let text = std::fs::read_to_string(dir.join("git-archival.txt")).ok()?;
    let commit = text.trim();
    // Outside an archive this is still the `$Format:%H$` placeholder.
    is_commit(commit).then(|| Source { commit: commit.to_string(), dirty: false })
}

fn is_commit(s: &str) -> bool {
    s.len() >= 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}
