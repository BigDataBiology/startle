use std::process::Command;

#[test]
fn writes_empty_gff3() {
    let dir = std::env::temp_dir().join(format!("startle-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fasta = dir.join("in.fna");
    let gff = dir.join("out.gff");
    std::fs::write(&fasta, ">c1 some description\nACGTACGT\nACGT\n>c2\nAAA\n").unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["-i", fasta.to_str().unwrap(), "-o", gff.to_str().unwrap(), "-g", "11"])
        .status()
        .unwrap();
    assert!(status.success());
    let text = std::fs::read_to_string(&gff).unwrap();
    assert_eq!(
        text,
        "##gff-version 3\n##sequence-region c1 1 12\n##sequence-region c2 1 3\n"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn rejects_unknown_table() {
    let dir = std::env::temp_dir().join(format!("startle-test-tt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fasta = dir.join("in.fna");
    std::fs::write(&fasta, ">c1\nACGT\n").unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["-i", fasta.to_str().unwrap(), "-o", dir.join("o.gff").to_str().unwrap(), "-g", "2"])
        .status()
        .unwrap();
    assert!(!status.success());
    std::fs::remove_dir_all(&dir).unwrap();
}
