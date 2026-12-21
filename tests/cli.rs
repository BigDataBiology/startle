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

#[test]
fn oracle_stops() {
    // The two-start gene (stop ending at 201) plus a short ORF that the
    // baselines would drop: ATG AAA TAA right after the gene's stop.
    let seq = format!("{FLANK}GTG{}ATG{}TAAATGAAATAA{FLANK}", "AAA".repeat(30), "AAA".repeat(30));
    let dir = std::env::temp_dir().join(format!("startle-test-stops-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let stops = dir.join("stops.tsv");
    // 210 ends the short ORF; 150 is no stop; c2 is not in the input.
    std::fs::write(&stops, "# seqid strand stop\nc\t+\t201\nc\t+\t210\nc\t+\t150\nc2\t-\t5\n").unwrap();
    for (model, left, start_type) in [("longest", 13, "GTG"), ("atg", 106, "ATG")] {
        let (ok, text) = run(&format!("stops-{model}"), &format!(">c\n{seq}\n"),
                             &["--model", model, "--stops", stops.to_str().unwrap()]);
        assert!(ok);
        let lines: Vec<Vec<&str>> =
            text.lines().filter(|l| !l.starts_with('#')).map(|l| l.split('\t').collect()).collect();
        assert_eq!(lines.len(), 2, "{model}: {text}");
        assert_eq!((lines[0][3], lines[0][4], lines[0][8]),
                   (left.to_string().as_str(), "201", format!("ID=c_1;partial=00;start_type={start_type}").as_str()));
        assert_eq!((lines[1][3], lines[1][4]), ("202", "210"));
    }
    let (ok, _) = run("stops-bad", ">c\nACGT\n", &["--stops", dir.join("missing.tsv").to_str().unwrap()]);
    assert!(!ok);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn verbose_prints_rounds() {
    let seq = format!("{FLANK}GTG{}ATG{}TAA{FLANK}", "AAA".repeat(30), "AAA".repeat(30));
    let dir = std::env::temp_dir().join(format!("startle-test-verbose-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (fasta, gff, stops) = (dir.join("in.fna"), dir.join("out.gff"), dir.join("stops.tsv"));
    std::fs::write(&fasta, format!(">c\n{seq}\n")).unwrap();
    std::fs::write(&stops, "c\t+\t201\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["-i", fasta.to_str().unwrap(), "-o", gff.to_str().unwrap(), "--model", "coding-start", "-v"])
        .args(["--stops", stops.to_str().unwrap()])
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(out.status.success());
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.starts_with("startle: round 1: start weights ATG +0.000 GTG +0.000 TTG +0.000; 1 genes, "), "{err}");
    assert!(err.lines().all(|l| l.starts_with("startle: round ")), "{err}");
}

#[test]
fn max_rounds() {
    // Oracle mode on one stop: with --max-rounds 1, exactly one round.
    let seq = format!("{FLANK}GTG{}ATG{}TAA{FLANK}", "AAA".repeat(30), "AAA".repeat(30));
    let dir = std::env::temp_dir().join(format!("startle-test-max-rounds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (fasta, gff, stops) = (dir.join("in.fna"), dir.join("out.gff"), dir.join("stops.tsv"));
    std::fs::write(&fasta, format!(">c\n{seq}\n")).unwrap();
    std::fs::write(&stops, "c\t+\t201\n").unwrap();
    let run = |rounds: &str| {
        Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["-i", fasta.to_str().unwrap(), "-o", gff.to_str().unwrap(), "--model", "coding-start", "-v"])
            .args(["--stops", stops.to_str().unwrap(), "--max-rounds", rounds])
            .output()
            .unwrap()
    };
    let one = run("1");
    let zero = run("0");
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(one.status.success());
    let err = String::from_utf8(one.stderr).unwrap();
    assert_eq!(err.lines().count(), 1, "{err}");
    assert!(err.starts_with("startle: round 1: "), "{err}");
    assert!(!zero.status.success());
}

#[test]
fn coding_models_run() {
    // Too little sequence to train on: full mode may call nothing, but it must
    // run on several contigs. Oracle mode gives one gene per stop, on the
    // right contig.
    let seq = format!("{FLANK}GTG{}ATG{}TAAATGAAATAA{FLANK}", "AAA".repeat(30), "AAA".repeat(30));
    let fasta = format!(">a\n{FLANK}\n>c\n{seq}\n");
    for model in [
        "coding",
        "coding-start",
        "coding-start-context",
        "coding-start-context-mix",
        "coding-start-context-mix-length",
        "coding-start-context-mix-length-beta",
        "coding-start-context-mix-length-beta-seed",
        "coding-start-context-mix-length-beta-seed-overlap",
        "coding-start-context-mix-length-beta-seed-overlap-gen",
        "coding-start-context-mix-length-beta-seed-overlap-gen-stopfree",
    ] {
        let (ok, text) = run(model, &fasta, &["--model", model]);
        assert!(ok);
        assert!(text.starts_with(&format!("##gff-version 3\n##sequence-region a 1 12\n##sequence-region c 1 {}\n", seq.len())));
        let dir = std::env::temp_dir().join(format!("startle-test-{model}-input-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stops = dir.join("stops.tsv");
        std::fs::write(&stops, "c\t+\t201\nc\t+\t210\nc\t+\t150\n").unwrap();
        let (ok, text) = run(&format!("{model}-stops"), &fasta, &["--model", model, "--stops", stops.to_str().unwrap()]);
        assert!(ok);
        let lines: Vec<Vec<&str>> =
            text.lines().filter(|l| !l.starts_with('#')).map(|l| l.split('\t').collect()).collect();
        assert_eq!(lines.len(), 2, "{text}");
        assert_eq!((lines[0][0], lines[0][4], lines[1][0], lines[1][4]), ("c", "201", "c", "210"));
        assert!(lines[0][8].starts_with("ID=c_1;partial=00;start_type="));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn choose_table_11_or_4() {
    // One gene in table 4; in table 11 its first TGA cuts it to 96 bp (CTG
    // before each TGA, so no other frame gains a start).
    let t4 = format!("{FLANK}ATG{}{}TAA{FLANK}", format!("{}TGA", "GCC".repeat(30)).repeat(10), "GCC".repeat(30));
    let (ok, text) = run("auto-4", &format!(">c\n{t4}\n"), &["-g", "11,4"]);
    assert!(ok);
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines[2].starts_with("# startle: translation table 4 chosen from 11,4 (coding density: table 11 0.09"), "{text}");
    let genes: Vec<Vec<&str>> = lines.iter().filter(|l| !l.starts_with('#')).map(|l| l.split('\t').collect()).collect();
    assert_eq!(genes.len(), 1, "{text}");
    assert_eq!((genes[0][3], genes[0][4]), ("13", &*(t4.len() - 12).to_string()));
    let (ok, t4_fixed) = run("auto-4-fixed", &format!(">c\n{t4}\n"), &["-g", "4"]);
    assert!(ok);
    assert_eq!(text.lines().filter(|l| !l.starts_with("# ")).collect::<Vec<_>>(), t4_fixed.lines().collect::<Vec<_>>());

    // No TGA at all: both tables give the same genes, so table 11.
    let (ok, text) = run("auto-11", &format!(">c\n{}\n", two_start_gene()), &["-g", "11,4", "--model", "atg"]);
    assert!(ok);
    assert!(text.contains("# startle: translation table 11 chosen from 11,4"), "{text}");
    assert_eq!(text.lines().filter(|l| !l.starts_with('#')).count(), 1, "{text}");

    let (ok, _) = run("auto-stops", ">c\nACGT\n", &["-g", "11,4", "--stops", "/nonexistent"]);
    assert!(!ok);
    for bad in ["auto", "4,11", "11,25", "11,"] {
        let (ok, _) = run("auto-bad", ">c\nACGT\n", &["-g", bad]);
        assert!(!ok, "{bad}");
    }
}
