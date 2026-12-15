use std::process::Command;

fn run(name: &str, fasta_text: &str, extra: &[&str]) -> (bool, String) {
    let dir = std::env::temp_dir().join(format!("startle-test-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fasta = dir.join("in.fna");
    let gff = dir.join("out.gff");
    std::fs::write(&fasta, fasta_text).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["-i", fasta.to_str().unwrap(), "-o", gff.to_str().unwrap()])
        .args(extra)
        .status()
        .unwrap();
    let text = std::fs::read_to_string(&gff).unwrap_or_default();
    std::fs::remove_dir_all(&dir).unwrap();
    (status.success(), text)
}

#[test]
fn short_contigs_give_header_only() {
    let (ok, text) = run("short", ">c1 some description\nACGTACGT\nACGT\n>c2\nAAA\n", &["-g", "11"]);
    assert!(ok);
    assert_eq!(text, "##gff-version 3\n##sequence-region c1 1 12\n##sequence-region c2 1 3\n");
}

#[test]
fn rejects_unknown_table() {
    let (ok, _) = run("tt", ">c1\nACGT\n", &["-g", "2"]);
    assert!(!ok);
}

/// Flanks with a stop in every frame on both strands (TTAA is its own
/// reverse complement), so that no partial genes run off the edges.
const FLANK: &str = "TTAATTAATTAA";

/// A closed forward ORF with an upstream GTG (at 13, 1-based) and a downstream
/// ATG (at 106), ending at 201; no other ORF in either strand has a start.
fn two_start_gene() -> String {
    format!("{FLANK}GTG{}ATG{}TAA{FLANK}", "AAA".repeat(30), "AAA".repeat(30))
}

#[test]
fn baselines_choose_different_starts() {
    let fasta = format!(">c\n{}\n", two_start_gene());
    for (model, left, start_type) in [("longest", 13, "GTG"), ("atg", 106, "ATG")] {
        let (ok, text) = run(model, &fasta, &["--model", model]);
        assert!(ok);
        let lines: Vec<_> = text.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(lines.len(), 1, "{model}: {text}");
        let f: Vec<_> = lines[0].split('\t').collect();
        assert_eq!((f[0], f[2], f[6]), ("c", "CDS", "+"));
        assert_eq!((f[3].parse::<usize>().unwrap(), f[4].parse::<usize>().unwrap()), (left, 201));
        assert_eq!(f[8], format!("ID=c_1;partial=00;start_type={start_type}"));
    }
}

#[test]
fn reverse_strand_gene() {
    // The reverse complement of the forward test contig: the same gene on '-'.
    let fwd = two_start_gene();
    let rc: String = fwd
        .chars()
        .rev()
        .map(|c| match c { 'A' => 'T', 'C' => 'G', 'G' => 'C', _ => 'A' })
        .collect();
    let n = fwd.len();
    let (ok, text) = run("rev", &format!(">r\n{rc}\n"), &["--model", "longest"]);
    assert!(ok);
    let lines: Vec<_> = text.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(lines.len(), 1, "{text}");
    let f: Vec<_> = lines[0].split('\t').collect();
    assert_eq!(f[6], "-");
    assert_eq!((f[3].parse::<usize>().unwrap(), f[4].parse::<usize>().unwrap()), (n - 201 + 1, n - 13 + 1));
}
