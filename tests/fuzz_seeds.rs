//! Run the fuzz targets' checks on the inputs in `fuzz/seeds/`, which include
//! those that once failed. No fuzzer needed; see `fuzz/README.md`.

#[path = "../fuzz/src/lib.rs"]
mod targets;

fn replay(target: &str, run: fn(&[u8])) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds").join(target);
    let mut paths: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    assert!(!paths.is_empty(), "no seeds in {}", dir.display());
    for path in paths {
        eprintln!("{}", path.display()); // shown if it fails
        run(&std::fs::read(&path).unwrap());
    }
}

#[test]
fn decompress() {
    replay("decompress", targets::decompress);
}

#[test]
fn roundtrip() {
    replay("roundtrip", targets::roundtrip);
}

#[test]
fn fasta() {
    replay("fasta", targets::fasta);
}

#[test]
fn model() {
    replay("model", targets::model);
}

#[test]
fn bank() {
    replay("bank", targets::bank);
}

#[test]
fn stops() {
    replay("stops", targets::stops);
}
