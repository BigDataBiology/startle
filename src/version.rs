//! Which startle this is: version and git commit, both found by `build.rs`,
//! and the check behind `--require-version`.

use anyhow::{Result, bail};

/// The version in `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Version and commit, as `--version` prints them.
pub const LONG_VERSION: &str = env!("STARTLE_LONG_VERSION");

/// Full ID of the commit startle was built from; empty if unknown.
pub const COMMIT: &str = env!("STARTLE_COMMIT");

/// Whether the source had uncommitted changes.
pub const DIRTY: bool = !env!("STARTLE_DIRTY").is_empty();

/// Fewest hex digits accepted as a commit ID (git's usual abbreviation).
const MIN_COMMIT_LEN: usize = 7;

/// Fail unless this startle is `required`: a version (`0.3.1` or `v0.3.1`,
/// compared exactly) or a commit ID, which can be abbreviated. A build with
/// uncommitted changes never passes, as neither identifies it.
pub fn require(required: &str) -> Result<()> {
    check(required, VERSION, COMMIT, DIRTY)
}

fn check(required: &str, version: &str, commit: &str, dirty: bool) -> Result<()> {
    let matches = if required.contains('.') {
        required.strip_prefix('v').unwrap_or(required) == version
    } else if required.len() >= MIN_COMMIT_LEN && required.bytes().all(|b| b.is_ascii_hexdigit()) {
        if commit.is_empty() {
            bail!("commit {required} is required, but this startle {version} does not know which commit it was built from");
        }
        commit.starts_with(&required.to_ascii_lowercase())
    } else {
        bail!("--require-version takes a version such as 0.3.1 or a commit ID of at least {MIN_COMMIT_LEN} hex digits, not {required:?}");
    };
    let commit = if commit.is_empty() { "unknown" } else { commit };
    if !matches {
        bail!("startle {required} is required, but this is startle {version} (git revision: {commit})");
    }
    if dirty {
        bail!("startle {required} is required, but this one was built from {commit} with uncommitted changes");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const C: &str = "a141d24b0c5e9f3a7d6218c4e0b9f8a7d6c5b4a3";

    #[test]
    fn matching_version_or_commit_passes() {
        for r in ["0.3.1", "v0.3.1", "a141d24", "A141D24B0C", C] {
            check(r, "0.3.1", C, false).unwrap();
        }
        check("0.3.1", "0.3.1", "", false).unwrap();
        check("0.4.0-dev", "0.4.0-dev", C, false).unwrap();
    }

    #[test]
    fn anything_else_fails() {
        let too_long = format!("{C}0");
        for r in ["0.3.0", "0.3", "0.3.10", "0.3.1-dev", "a141d25", "141d24b", &too_long] {
            let e = check(r, "0.3.1", C, false).unwrap_err().to_string();
            assert!(e.contains("is required, but this is startle 0.3.1"), "{r}: {e}");
        }
        // A pre-release is not the release.
        assert!(check("0.3.1", "0.3.1-dev", C, false).is_err());
        for r in ["", "a141d2", "latest", "a141d24-dirty", "va141d24"] {
            let e = check(r, "0.3.1", C, false).unwrap_err().to_string();
            assert!(e.contains("--require-version takes"), "{r}: {e}");
        }
        assert!(check("a141d24", "0.3.1", "", false).unwrap_err().to_string().contains("does not know"));
    }

    #[test]
    fn dirty_build_never_passes() {
        for r in ["0.3.1", "a141d24", C] {
            let e = check(r, "0.3.1", C, true).unwrap_err().to_string();
            assert!(e.contains("uncommitted changes"), "{r}: {e}");
        }
    }
}
