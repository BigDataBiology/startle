use std::process::Command;

fn run(name: &str, fasta_text: &str, extra: &[&str]) -> (bool, String) {
    let dir = std::env::temp_dir().join(format!("startle-test-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fasta = dir.join("in.fna");
    let gff = dir.join("out.gff");
    std::fs::write(&fasta, fasta_text).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", fasta.to_str().unwrap(), "-o", gff.to_str().unwrap()])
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
    assert_eq!(text, "##gff-version 3\n##sequence-region c1 1 12\n##sequence-region c2 1 3\n# startle: flag no_genes: no genes were found\n");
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
        assert_eq!((f[0], f[2], f[5], f[6]), ("c", "CDS", ".", "+"));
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
        .args(["predict", "-i", fasta.to_str().unwrap(), "-o", gff.to_str().unwrap(), "--model", "coding-start", "-v"])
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
            .args(["predict", "-i", fasta.to_str().unwrap(), "-o", gff.to_str().unwrap(), "--model", "coding-start", "-v"])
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

/// A deterministic genome of `n` forward genes made of pseudo-random sense
/// codons (all 61 used, with a codon bias like real genes': two thirds drawn
/// from 15 of them), separated by [`FLANK`]: with `tga_inside`, each gene
/// has a TGA every 40 codons (Trp in table 4) and ends in TAA; without, none
/// inside, and the genes end in TAA, TAG and TGA in turn.
fn random_genome(n: usize, tga_inside: bool) -> String {
    const BASES: [char; 4] = ['A', 'C', 'G', 'T'];
    let sense: Vec<String> = (0..64)
        .map(|i| format!("{}{}{}", BASES[i >> 4], BASES[(i >> 2) & 3], BASES[i & 3]))
        .filter(|c| !["TAA", "TAG", "TGA"].contains(&c.as_str()))
        .collect();
    let mut x: u64 = 0x2545_f491_4f6c_dd1d;
    let mut seq = String::from(FLANK);
    for g in 0..n {
        seq.push_str("ATG");
        for k in 1..300 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let c = if x.is_multiple_of(3) { (x >> 8) % 61 } else { (x >> 8) % 15 };
            seq.push_str(if tga_inside && k % 40 == 0 { "TGA" } else { &sense[c as usize] });
        }
        seq.push_str(if tga_inside { "TAA" } else { ["TAA", "TAG", "TGA"][g % 3] });
        seq.push_str(FLANK);
    }
    seq
}

#[test]
fn choose_table_11_or_4() {
    // Table 4: under table 11 the genes end at their TGAs, and coding
    // continues past them. With a coding model: the evidence is scored by a
    // coding model trained on the call, and the baselines' calls (shadow
    // ORFs included) train too poor a one on a genome this small.
    let t4 = format!(">c\n{}\n", random_genome(30, true));
    let (ok, text) = run("auto-4", &t4, &["-g", "11,4", "--model", "coding"]);
    assert!(ok);
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines[2].starts_with("# startle: translation table 4 chosen from 11,4: tga_continues="), "{}", lines[2]);
    assert!(!lines[2].contains("density_4=NA") && !text.contains("flag"), "{}", lines[2]);
    let (ok, t4_fixed) = run("auto-4-fixed", &t4, &["-g", "4", "--model", "coding"]);
    assert!(ok);
    assert_eq!(text.lines().filter(|l| !l.starts_with("# ")).collect::<Vec<_>>(), t4_fixed.lines().collect::<Vec<_>>());

    // Table 11: coding continues past no stop, TGA or not.
    let t11 = format!(">c\n{}\n", random_genome(30, false));
    let (ok, text) = run("auto-11", &t11, &["-g", "11,4", "--model", "coding"]);
    assert!(ok);
    assert!(text.contains("# startle: translation table 11 chosen from 11,4: tga_continues="), "{text}");
    assert!(text.contains(" density_4=NA") && !text.contains("flag"), "{text}");
    let (ok, t11_fixed) = run("auto-11-fixed", &t11, &["-g", "11", "--model", "coding"]);
    assert!(ok);
    assert_eq!(text.lines().filter(|l| !l.starts_with("# ")).collect::<Vec<_>>(), t11_fixed.lines().collect::<Vec<_>>());

    // No TGA ends at all: no evidence either way, so table 11.
    let (ok, text) = run("auto-none", &format!(">c\n{}\n", two_start_gene()), &["-g", "11,4", "--model", "atg"]);
    assert!(text.contains(" taa_tag_continues=0/1 tgg_continues=0/0 "), "{text}");
    assert!(ok);
    assert!(text.contains("# startle: translation table 11 chosen from 11,4: tga_continues=0/0 "), "{text}");
    assert!(text.contains(" ln_bf_4=0.00 "), "{text}");

    let (ok, _) = run("auto-stops", ">c\nACGT\n", &["-g", "11,4", "--stops", "/nonexistent"]);
    assert!(!ok);
    for bad in ["auto", "4,11", "11,25", "11,"] {
        let (ok, _) = run("auto-bad", ">c\nACGT\n", &["-g", bad]);
        assert!(!ok, "{bad}");
    }
}

#[test]
fn save_and_load_model() {
    let dir = std::env::temp_dir().join(format!("startle-test-model-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fasta = dir.join("in.fa");
    let model = dir.join("m.txt");
    let gff1 = dir.join("out1.gff");
    let gff2 = dir.join("out2.gff");
    std::fs::write(&fasta, format!(">c\n{}\n", random_genome(40, false))).unwrap();

    let s1 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", fasta.to_str().unwrap(), "-o", gff1.to_str().unwrap(), "-g", "11",
               "--model", "coding-start-context-mix-length-beta-seed-overlap-gen-stopfree",
               "--save-model", model.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(s1.success());

    let s2 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", fasta.to_str().unwrap(), "-o", gff2.to_str().unwrap(),
               "--load-model", model.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(s2.success());
    assert_eq!(std::fs::read_to_string(&gff1).unwrap(), std::fs::read_to_string(&gff2).unwrap());

    // Error cases: combining save and load, or saving a baseline model.
    let bad1 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", fasta.to_str().unwrap(), "-o", gff2.to_str().unwrap(),
               "--save-model", model.to_str().unwrap(), "--load-model", model.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(!bad1.success());
    let bad2 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", fasta.to_str().unwrap(), "-o", gff2.to_str().unwrap(),
               "--model", "longest", "--save-model", model.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(!bad2.success());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn meta_mode_runs_and_checks_conflicts() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("startle-test-meta-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let train_fa = dir.join("train.fa");
    let model_path = dir.join("m.model");
    let bank_gz = dir.join("test.bank.gz");
    let query_fa = dir.join("query.fa");
    let out1 = dir.join("out1.gff");
    let out2 = dir.join("out2.gff");
    let out3 = dir.join("out3.gff");
    std::fs::write(&train_fa, format!(">t\n{}\n", random_genome(40, false))).unwrap();
    std::fs::write(&query_fa, format!(">c1\n{}\n>c2\n{}\n", random_genome(5, false), random_genome(5, false))).unwrap();

    // Train a tiny model and pack it into a gzipped startle-bank v1 file.
    let s_tr = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", train_fa.to_str().unwrap(), "-o", out1.to_str().unwrap(), "-g", "11",
               "--save-model", model_path.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(s_tr.success());
    let model_txt = std::fs::read_to_string(&model_path).unwrap();
    let bank_txt = format!("startle-bank v1 1\nmember synth_t11\n{model_txt}");
    {
        let f = std::fs::File::create(&bank_gz).unwrap();
        let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::default());
        gz.write_all(bank_txt.as_bytes()).unwrap();
        gz.finish().unwrap();
    }

    // --meta --load-bank bank.gz and STARTLE_BANK=bank.gz --meta must match.
    let s1 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", query_fa.to_str().unwrap(), "-o", out1.to_str().unwrap(), "--meta", "--load-bank", bank_gz.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(s1.success());
    let s2 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .env("STARTLE_BANK", &bank_gz)
        .args(["predict", "-i", query_fa.to_str().unwrap(), "-o", out2.to_str().unwrap(), "--meta"])
        .status()
        .unwrap();
    assert!(s2.success());
    let gff1 = std::fs::read_to_string(&out1).unwrap();
    assert_eq!(gff1, std::fs::read_to_string(&out2).unwrap());
    assert!(gff1.lines().any(|l| !l.starts_with('#')), "expected CDS lines:\n{gff1}");

    // --meta with --adapt-prior 0 runs cleanly without adaptation.
    let s3 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", query_fa.to_str().unwrap(), "-o", out3.to_str().unwrap(),
               "--meta", "--load-bank", bank_gz.to_str().unwrap(), "--adapt-prior", "0"])
        .status()
        .unwrap();
    assert!(s3.success());

    // --meta without --bank uses embedded default bank when compiled with STARTLE_EMBED_BANK,
    // and fails with an informative message otherwise.
    let nobank = Command::new(env!("CARGO_BIN_EXE_startle"))
        .env_remove("STARTLE_BANK")
        .args(["predict", "-i", query_fa.to_str().unwrap(), "-o", out3.to_str().unwrap(), "--meta"])
        .status()
        .unwrap();
    if cfg!(startle_embedded_bank) {
        assert!(nobank.success(), "--meta without --bank should succeed with embedded bank");
    } else {
        assert!(!nobank.success(), "--meta without --bank should fail when no bank is embedded");
    }
    let (ok, _) = run("meta-conflict", ">c\nACGT\n", &["--meta", "--stops", "/nonexistent"]);
    assert!(!ok);
    let (ok, _) = run("meta-conflict2", ">c\nACGT\n", &["--meta", "-g", "11,4"]);
    assert!(!ok);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn contig_adapt_and_stats_flag_foreign_contig() {
    // Build two GC-rich host contigs and one AT-rich foreign contig with real ORFs.
    fn biased_genes(n_genes: usize, high_gc: bool, mut seed: u64) -> String {
        let codons: &[&str] = if high_gc {
            &["GCC", "GCG", "GGC", "GGG", "CTG", "CTC", "CCG", "CCC", "ACG", "ACC", "GAC", "GAG", "CGC", "CGG"]
        } else {
            &["AAT", "AAA", "ATT", "ATA", "TTT", "TTA", "TAT", "TAA", "GAA", "GAT", "CAA", "CAT", "AGT", "ACT"]
        };
        let sense: Vec<&str> = codons.iter().copied().filter(|&c| c != "TAA" && c != "TAG" && c != "TGA").collect();
        let pad = if high_gc { "GCGCGCGCGCGCGCGCGCGC" } else { "ATATATATATATATATATAT" };
        let mut s = String::new();
        for _ in 0..n_genes {
            s.push_str(pad);
            s.push_str("ATG");
            for _ in 0..180 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s.push_str(sense[((seed >> 33) as usize) % sense.len()]);
            }
            s.push_str(if high_gc { "TGA" } else { "TAA" });
        }
        s.push_str(pad);
        s
    }
    let dir = std::env::temp_dir().join(format!("startle-test-contig-adapt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fasta = dir.join("mix.fa");
    let gff1 = dir.join("out1.gff");
    let gff2 = dir.join("out2.gff");
    let stats = dir.join("stats.tsv");
    let fa_txt = format!(
        ">host1\n{}\n>host2\n{}\n>foreign\n{}\n",
        biased_genes(45, true, 1),
        biased_genes(45, true, 2),
        biased_genes(20, false, 3),
    );
    std::fs::write(&fasta, fa_txt).unwrap();

    for (out, with_stats) in [(&gff1, true), (&gff2, false)] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_startle"));
        cmd.args([
            "predict",
            "-i", fasta.to_str().unwrap(),
            "-o", out.to_str().unwrap(),
            "-g", "11",
        ]);
        if with_stats {
            cmd.args(["--contig-stats", stats.to_str().unwrap()]);
        }
        assert!(cmd.status().unwrap().success());
    }
    let g1 = std::fs::read_to_string(&gff1).unwrap();
    let g2 = std::fs::read_to_string(&gff2).unwrap();
    assert_eq!(g1, g2, "multi-contig adaptation must be deterministic");
    assert!(g1.contains("# startle: flag heterogeneous_contigs:"), "expected heterogeneity flag in GFF:\n{g1}");

    // It is a note, not a warning: not an error in strict mode.
    let strict = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", fasta.to_str().unwrap(), "-g", "11", "--warnings-are-errors"])
        .output()
        .unwrap();
    let err = String::from_utf8(strict.stderr).unwrap();
    assert!(strict.status.success(), "{err}");
    assert_eq!(String::from_utf8(strict.stdout).unwrap(), g1);
    assert!(err.contains("startle: note: flag heterogeneous_contigs: ") && !err.contains("warning"), "{err}");

    // --no-contig-adapt disables flagging and adaptation.
    let gff3 = dir.join("out3.gff");
    let s3 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "predict",
            "-i", fasta.to_str().unwrap(),
            "-o", gff3.to_str().unwrap(),
            "-g", "11",
            "--no-contig-adapt",
        ])
        .status()
        .unwrap();
    assert!(s3.success());
    assert!(!std::fs::read_to_string(&gff3).unwrap().contains("heterogeneous_contigs"));

    let tsv = std::fs::read_to_string(&stats).unwrap();
    let rows: Vec<Vec<&str>> = tsv.lines().skip(1).map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), 3, "expected 3 contig rows:\n{tsv}");
    let p_h1: f64 = rows[0][9].parse().unwrap();
    let p_h2: f64 = rows[1][9].parse().unwrap();
    let p_for: f64 = rows[2][9].parse().unwrap();
    assert!(p_h1 < 0.5 && p_h2 < 0.5, "host contigs should be concordant: {tsv}");
    assert!(p_for > 0.5, "foreign contig should be flagged discordant: {tsv}");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn predict_defaults_outputs_and_closed_ends() {
    let dir = std::env::temp_dir().join(format!("startle-test-predict-defaults-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fa = dir.join("t4.fa");
    let faa = dir.join("out.faa");
    let fna = dir.join("out.fna.gz");
    // Table-4 genome: `startle predict` defaults to `-g 11,4` and full model!
    std::fs::write(&fa, format!(">c1\n{}\n", random_genome(30, true))).unwrap();

    // Default stdout GFF with positional input and no `-o` or `-g`.
    let out = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", fa.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("# startle: translation table 4 chosen from 11,4:"), "{stdout}");
    assert!(stdout.lines().any(|l| !l.starts_with('#')));

    // `-a`/`--faa` and gzipped `-d`/`--fna` without `-o` should not emit GFF to stdout.
    let out2 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", fa.to_str().unwrap(), "-a", faa.to_str().unwrap(), "-d", fna.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out2.status.success());
    assert!(out2.stdout.is_empty(), "stdout should be empty when only -a/-d given");
    let faa_txt = std::fs::read_to_string(&faa).unwrap();
    assert!(faa_txt.starts_with(">c1_1 # "), "{faa_txt}");
    assert!(faa_txt.contains("partial=00;start_type="), "{faa_txt}");
    // Table 4 translates internal TGA as W!
    assert!(faa_txt.lines().any(|l| !l.starts_with('>') && l.contains('W')), "expected W from table 4 TGA");
    let gz_bytes = std::fs::read(&fna).unwrap();
    assert!(gz_bytes.starts_with(&[0x1f, 0x8b]), "expected gzip header for .fna.gz");

    // Closed ends (`-c`): partial edge gene must not be called.
    let edge_fa = dir.join("edge.fa");
    std::fs::write(&edge_fa, format!(">e\n{}\n", "GCC".repeat(60))).unwrap();
    let open = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", edge_fa.to_str().unwrap(), "--model", "longest"])
        .output()
        .unwrap();
    let closed = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", edge_fa.to_str().unwrap(), "--model", "longest", "-c"])
        .output()
        .unwrap();
    assert!(String::from_utf8(open.stdout).unwrap().lines().any(|l| !l.starts_with('#')));
    assert!(!String::from_utf8(closed.stdout).unwrap().lines().any(|l| !l.starts_with('#')));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn prodigal_subcommand_busybox_and_bank_cli() {
    let dir = std::env::temp_dir().join(format!("startle-test-prodigal-bank-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fa = dir.join("g.fa");
    std::fs::write(&fa, format!(">g1\n{}\n", random_genome(35, false))).unwrap();

    // 1. `startle prodigal` default format is `gbk` on stdout; `-f sco` and `-f gff` work.
    let gbk_out = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["prodigal", "-q", "-i", fa.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(gbk_out.status.success());
    assert!(gbk_out.stderr.is_empty(), "expected empty stderr under -q");
    let gbk = String::from_utf8(gbk_out.stdout).unwrap();
    assert!(gbk.starts_with("DEFINITION  seqnum=1;"), "{gbk}");
    assert!(gbk.contains("FEATURES             Location/Qualifiers"), "{gbk}");
    assert!(gbk.trim_end().ends_with("//"), "{gbk}");

    let sco_path = dir.join("out.sco");
    let faa_path = dir.join("out.faa");
    let fna_path = dir.join("out.fna");
    let trn_path = dir.join("model.trn");
    let gff_path = dir.join("out.gff");
    assert!(Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "prodigal", "-q", "-i", fa.to_str().unwrap(),
            "-f", "sco", "-o", sco_path.to_str().unwrap(),
            "-a", faa_path.to_str().unwrap(), "-d", fna_path.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    let sco = std::fs::read_to_string(&sco_path).unwrap();
    assert!(sco.contains(">1_"), "{sco}");
    assert!(std::fs::read_to_string(&faa_path).unwrap().contains(">g1_1 # "));
    assert!(std::fs::read_to_string(&fna_path).unwrap().contains(">g1_1 # "));

    // 2. Prodigal `-t` train-then-predict workflow (encodes original genome in comment).
    assert!(Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["prodigal", "-q", "-i", fa.to_str().unwrap(), "-t", trn_path.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(trn_path.exists());
    let trn_txt = std::fs::read_to_string(&trn_path).unwrap();
    assert!(trn_txt.starts_with("startle-model v1\ncomment genome=g.fa\n"), "expected genome comment:\n{}", &trn_txt[..trn_txt.len().min(120)]);
    assert!(Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["prodigal", "-q", "-i", fa.to_str().unwrap(), "-t", trn_path.to_str().unwrap(), "-f", "gff", "-o", gff_path.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(std::fs::read_to_string(&gff_path).unwrap().contains("\tCDS\t"));

    // 3. `startle bank build` (deterministic `.bank.gz` with comment) + `startle bank info` + `startle prodigal -p meta`.
    let bank1 = dir.join("b1.bank.gz");
    let bank2 = dir.join("b2.bank.gz");
    let spec = dir.join("spec.tsv");
    std::fs::write(&spec, format!("cl0\t{}\n", trn_path.display())).unwrap();
    for b in [&bank1, &bank2] {
        assert!(Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["bank", "build", "-o", b.to_str().unwrap(), "--spec", spec.to_str().unwrap(), "--comment", "unit-test bank"])
            .status()
            .unwrap()
            .success());
    }
    assert_eq!(std::fs::read(&bank1).unwrap(), std::fs::read(&bank2).unwrap(), "bank build .gz must be deterministic");
    let info = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["bank", "info", bank1.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(info.status.success());
    let info_s = String::from_utf8(info.stdout).unwrap();
    assert!(info_s.contains("# comment: unit-test bank\n"), "{info_s}");
    assert!(info_s.contains("cl0\t11\t") && info_s.contains("genome=g.fa"), "{info_s}");

    let meta_gff = dir.join("meta.gff");
    assert!(Command::new(env!("CARGO_BIN_EXE_startle"))
        .env("STARTLE_BANK", &bank1)
        .args(["prodigal", "-q", "-p", "meta", "-i", fa.to_str().unwrap(), "-f", "gff", "-o", meta_gff.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let meta = std::fs::read_to_string(&meta_gff).unwrap();
    assert!(meta.contains("\tCDS\t") && meta.contains(";run_type=Metagenomic;"), "{meta}");

    // 4. Busybox argv[0] == "prodigal" symlink dispatch (including `-v`).
    #[cfg(unix)]
    {
        let link = dir.join("prodigal");
        std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_startle"), &link).unwrap();
        let ver = Command::new(&link).arg("-v").output().unwrap();
        assert!(ver.status.success());
        // It must not pass for Prodigal, whatever name it is run under.
        let honest = format!("startle {}\n", startle::version::LONG_VERSION);
        assert_eq!(String::from_utf8(ver.stdout).unwrap(), honest);
        let ver = Command::new(env!("CARGO_BIN_EXE_startle")).args(["prodigal", "-v"]).output().unwrap();
        assert_eq!(String::from_utf8(ver.stdout).unwrap(), honest);
        let busy_gff = dir.join("busy.gff");
        let st = Command::new(&link)
            .args(["-q", "-i", fa.to_str().unwrap(), "-f", "gff", "-o", busy_gff.to_str().unwrap()])
            .status()
            .unwrap();
        assert!(st.success());
        let gff = std::fs::read_to_string(&busy_gff).unwrap();
        assert!(gff.contains(";transl_table=11\n") && gff.contains("\tID=1_1;"), "{gff}");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Odd inputs are flagged, on stderr and in the GFF, and never fail.
#[test]
fn odd_inputs_are_flagged() {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut random = |n: usize| -> u64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 16) % n as u64
    };
    let dna: String = (0..20_000).map(|_| ['A', 'C', 'G', 'T'][random(4) as usize]).collect();
    // A metagenome: each contig has its own codon usage.
    let sense: Vec<String> = (0..64)
        .map(|i| [i >> 4, (i >> 2) & 3, i & 3].map(|b| ['A', 'C', 'G', 'T'][b]).iter().collect::<String>())
        .filter(|c| !["TAA", "TAG", "TGA"].contains(&c.as_str()))
        .collect();
    let mut metagenome = String::new();
    for c in 0..12 {
        let usage: Vec<&String> = (0..12).map(|_| &sense[random(61) as usize]).collect();
        metagenome += &format!(">c{c}\n{FLANK}");
        for _ in 0..12 {
            metagenome += "ATG";
            for _ in 0..250 {
                metagenome += if random(4) == 0 { &sense[random(61) as usize] } else { usage[random(12) as usize] };
            }
            metagenome += "TAA";
            metagenome += FLANK;
        }
        metagenome += "\n";
    }
    let genome = format!(">g\n{}\n", random_genome(35, false));

    let dir = std::env::temp_dir().join(format!("startle-test-odd-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.fa");
    for (fasta, expected) in [
        (format!(">random\n{dna}\n"), Some("weak_coding_model")),
        (metagenome, Some("not_one_genome")),
        (format!(">gap\n{}\n", "N".repeat(1000)), Some("no_genes")),
        (">short\nACGT\n".to_string(), Some("no_genes")),
        (String::new(), Some("no_sequence")),
        ("\n \n".to_string(), Some("no_sequence")),
        (">header only".to_string(), Some("no_sequence")),
        (format!("{genome}>last\n"), Some("empty_contigs")),
        (format!("\n{genome}{genome}"), Some("duplicate_contig_ids")),
        (">protein\nMKLVINGKTLKGEITIEP\n".to_string(), Some("invalid_bases")),
        (genome, None),
    ] {
        std::fs::write(&input, fasta).unwrap();
        for command in [&["predict"][..], &["prodigal", "-f", "gff"]] {
            for quiet in [false, true] {
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_startle"));
                cmd.args(command).args(["-i", input.to_str().unwrap()]);
                if quiet {
                    cmd.arg("-q");
                }
                let out = cmd.output().unwrap();
                let (gff, err) = (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap());
                assert!(out.status.success(), "{command:?} {expected:?}: {err}");
                match expected {
                    Some(flag) => {
                        assert!(gff.contains(&format!("# startle: flag {flag}: ")), "{command:?} {flag}: {err}");
                        assert_eq!(err.contains(&format!("startle: warning: flag {flag}: ")), !quiet, "{flag}: {err}");
                    }
                    None => assert!(!gff.contains("# startle: flag") && err.is_empty(), "{command:?}: {err}"),
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Genes have scores in every mode that uses a model, the same in every format.
#[test]
fn gene_scores() {
    let dir = std::env::temp_dir().join(format!("startle-test-scores-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (fasta, model, bank) = (path("in.fa"), path("out.model"), path("test.bank"));
    std::fs::write(&fasta, format!(">c1\n{}\n>c2\n{}\n", random_genome(35, false), random_genome(20, false))).unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_startle")).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    // Per gene: the score column and the attributes.
    let genes = |gff: &str| -> Vec<(String, String)> {
        let lines = gff.lines().filter(|l| !l.starts_with('#')).map(|l| l.split('\t').collect::<Vec<_>>());
        lines.map(|f| (f[5].to_string(), f[8].to_string())).collect()
    };
    run(&["predict", "-g", "11", "-i", &fasta, "--save-model", &model]);
    run(&["bank", "build", "-o", &bank, &model]);
    let predicted = genes(&run(&["predict", "-g", "11", "-i", &fasta]));
    let loaded = genes(&run(&["predict", "-i", &fasta, "--load-model", &model]));
    let meta = genes(&run(&["predict", "-i", &fasta, "--meta", "--bank", &bank]));
    let prodigal = genes(&run(&["prodigal", "-f", "gff", "-i", &fasta]));
    for calls in [&predicted, &loaded, &meta, &prodigal] {
        assert!(calls.len() >= 50, "{calls:?}");
        assert!(calls.iter().all(|(s, _)| s.parse::<f64>().unwrap() > 0.0), "{calls:?}");
    }
    let scores = |calls: &[(String, String)]| calls.iter().map(|(s, _)| s.clone()).collect::<Vec<_>>();
    assert_eq!(scores(&predicted), scores(&prodigal));
    assert!(prodigal.iter().all(|(s, a)| a.ends_with(&format!(";score={s};"))), "{prodigal:?}");
    let gbk = run(&["prodigal", "-i", &fasta]);
    let in_gbk: Vec<_> = gbk.lines().filter_map(|l| l.split_once("score=")).map(|(_, s)| s.trim_end_matches(";\"").to_string()).collect();
    assert_eq!(in_gbk, scores(&prodigal));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn warnings_are_errors() {
    let dir = std::env::temp_dir().join(format!("startle-test-strict-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let genome = format!(">g\n{}\n", random_genome(35, false));
    std::fs::write(path("good.fa"), &genome).unwrap();
    std::fs::write(path("odd.fa"), format!("{genome}>g\n{FLANK}\n")).unwrap();
    std::fs::write(path("stops.tsv"), "elsewhere\t+\t300\n").unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_startle")).args(args).output().unwrap();
        (out.status.success(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    let (good, odd) = (path("good.fa"), path("odd.fa"));
    let outputs = ["out.gff", "out.faa", "out.fna", "out.model", "out.stats"].map(path);
    let [gff, faa, fna, model, stats] = outputs.each_ref().map(String::as_str);
    let predict = ["predict", "-o", gff, "-a", faa, "-d", fna, "--save-model", model, "--contig-stats", stats];
    let prodigal = ["prodigal", "-o", gff, "-a", faa, "-d", fna, "-t", model];
    for command in [&predict[..], &prodigal, &["predict"], &["prodigal", "-t", model]] {
        for quiet in [&[][..], &["-q"]] {
            let (ok, stdout, err) = run(&[command, quiet, &["--warnings-are-errors", "-i", &odd]].concat());
            assert!(!ok && stdout.is_empty(), "{command:?}: {stdout}");
            assert!(err.contains("--warnings-are-errors") && err.contains("flag duplicate_contig_ids: "), "{err}");
            assert!(outputs.iter().all(|p| !std::path::Path::new(p).exists()), "{command:?} left output");

            let (ok, _, err) = run(&[command, quiet, &["--warnings-are-errors", "-i", &good]].concat());
            assert!(ok && err.is_empty(), "{command:?}: {err}");
            for p in &outputs {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    // Warnings that are not flags count too.
    let stops = ["predict", "-g", "11", "--stops", &path("stops.tsv"), "-i", &path("good.fa")].map(str::to_string);
    let stops: Vec<&str> = stops.iter().map(String::as_str).collect();
    assert!(run(&stops).0);
    let (ok, stdout, err) = run(&[&stops[..], &["--warnings-are-errors"]].concat());
    assert!(!ok && stdout.is_empty() && err.contains("not in the input"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A reader that closes its pipe early (`| head`, `2>&1 | head`) is not an
/// error, and the output files are still complete.
#[test]
fn closed_pipes() {
    use std::process::Stdio;
    let dir = std::env::temp_dir().join(format!("startle-test-pipes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (fasta, faa, expected) = (path("in.fa"), path("out.faa"), path("expected.faa"));
    std::fs::write(&fasta, format!(">g\n{}\n", random_genome(35, false))).unwrap();
    // Both pipes are closed before startle has read its input.
    let run_closed = |args: &[&str]| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop((child.stdout.take(), child.stderr.take()));
        std::io::Write::write_all(&mut child.stdin.take().unwrap(), &std::fs::read(&fasta).unwrap()).unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(0), "{args:?}");
    };
    let open = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-g", "11", "-i", &fasta, "-a", &expected])
        .status()
        .unwrap();
    assert!(open.success());
    for args in [["predict", "-v"], ["prodigal", "-j2"]] {
        run_closed(&[&args[..], &["-g", "11", "-o", "-", "-a", &faa]].concat());
        assert_eq!(std::fs::read(&faa).unwrap(), std::fs::read(&expected).unwrap(), "{args:?}");
        std::fs::remove_file(&faa).unwrap();
        run_closed(&args);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn require_version() {
    use startle::version::{COMMIT, DIRTY, LONG_VERSION, VERSION};
    let run = |args: &[&str]| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        // A failed check exits without reading the input.
        let _ = std::io::Write::write_all(&mut child.stdin.take().unwrap(), b">c\nACGT\n");
        let out = child.wait_with_output().unwrap();
        (out.status.success(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    assert_eq!(run(&["--version"]).1, format!("startle {LONG_VERSION}\n"));
    assert!(LONG_VERSION.starts_with(VERSION) && LONG_VERSION.contains(COMMIT));
    assert_eq!(DIRTY, LONG_VERSION.ends_with("-dirty)"));

    // This version passes, unless built from modified source; before or after the subcommand.
    for args in [["--require-version", VERSION, "predict"], ["predict", "--require-version", VERSION], ["prodigal", "--require-version", VERSION]] {
        let (ok, _, err) = run(&args);
        assert_eq!(ok, !DIRTY, "{args:?}: {err}");
    }
    if !COMMIT.is_empty() {
        assert_eq!(run(&["predict", "--require-version", &COMMIT[..10]]).0, !DIRTY);
    }
    for other in ["99.0.0", "0000000", "latest"] {
        for command in ["predict", "prodigal"] {
            let (ok, out, err) = run(&[command, "--require-version", other]);
            assert!(!ok && out.is_empty() && !err.is_empty(), "{command} {other}: {out}{err}");
        }
    }
}

#[test]
fn compressed_input_and_output() {
    use startle::compress::{self, Format};
    use std::io::{Read, Write};

    let dir = std::env::temp_dir().join(format!("startle-test-compressed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fasta = format!(">c1\n{}\n", random_genome(30, false));
    let predict = |input: &std::path::Path, output: &std::path::Path, stdin: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_startle"));
        cmd.args(["predict", "-g", "11", "-o", output.to_str().unwrap()]);
        if stdin {
            cmd.stdin(std::fs::File::open(input).unwrap());
        } else {
            cmd.arg(input);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        std::fs::read(output).unwrap()
    };
    let plain = dir.join("in.fna");
    std::fs::write(&plain, &fasta).unwrap();
    let expected = predict(&plain, &dir.join("out.gff"), false);
    assert!(expected.starts_with(b"##gff-version 3\n"));

    for (ext, format) in [("gz", Format::Gzip), ("bz2", Format::Bzip2), ("xz", Format::Xz), ("zst", Format::Zstd)] {
        // Input is recognised by content: the name has no extension.
        let input = dir.join(format!("in_{ext}"));
        let mut w = compress::Writer::new(std::fs::File::create(&input).unwrap(), Some(format)).unwrap();
        w.write_all(fasta.as_bytes()).unwrap();
        w.finish().unwrap();
        for stdin in [false, true] {
            let z = predict(&input, &dir.join(format!("out.gff.{ext}")), stdin);
            assert_eq!(Format::from_magic(&z), Some(format), "{ext}");
            let mut text = Vec::new();
            compress::reader(z.as_slice()).unwrap().read_to_end(&mut text).unwrap();
            assert!(text == expected, "{ext}, stdin: {stdin}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn completion_scripts() {
    let script = |shell: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_startle")).args(["completions", shell]).output().unwrap();
        assert!(out.status.success(), "{shell}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    for (shell, registers) in [
        ("bash", "complete -F _startle"),
        ("fish", "complete -c startle"),
        ("luish", "sh::completer(\"startle\""),
        ("zsh", "#compdef startle"),
    ] {
        let text = script(shell);
        assert!(text.contains(registers), "{shell}");
        for word in ["predict", "prodigal", "bank", "contig-stats", "longest"] {
            assert!(text.contains(word), "{shell}: {word}");
        }
        // The historical models are hidden (the description of `default` names the full one).
        let full = "coding-start-context-mix-length-beta-seed-overlap-gen-stopfree";
        assert!(!text.replace(full, "").contains("coding-start"), "{shell}");
    }

    let luish = script("luish");
    for line in [
        r#""-a, --faa, --proteins <FILE|DIR>  Output protein"#,
        r#""-O": "dirs","#,
        r#""--report": "files","#,
        r#""--report-md": "files","#,
        r#""--log": "files","#,
        r#""--contig-stats": "files","#,
        r#""--max-rounds": "none","#,
        r#""-f": ["gbk", "gff", "sco"],"#,
        r#""--model": [#{value: "default", desc: ""#,
        r#"(`seqid\\tstrand\\tstop`, 1-based)"#,
        r#"args: [["bash", "fish", "luish", "zsh"], "none"],"#,
        // `bank build MODEL...`, and `bank info BANK`
        r#"args: ["files"],"#,
        r#"args: ["files", "none"],"#,
    ] {
        assert!(luish.contains(line), "{line}");
    }

    let out = Command::new(env!("CARGO_BIN_EXE_startle")).args(["completions", "csh"]).output().unwrap();
    assert!(!out.status.success());
}

#[test]
fn bank_edit_and_portable_spec() {
    let dir = std::env::temp_dir().join(format!("startle-test-bank-edit-{}", std::process::id()));
    let models_dir = dir.join("models");
    std::fs::create_dir_all(&models_dir).unwrap();
    let train_fa = dir.join("train.fa");
    let m1 = models_dir.join("g1.model");
    let spec = dir.join("portable.spec.tsv");
    let bank_full = dir.join("full.bank.gz");
    let bank_tight = dir.join("tight.bank.gz");
    let bank_bare = dir.join("bare.bank.gz");
    std::fs::write(&train_fa, format!(">t\n{}\n", random_genome(40, false))).unwrap();

    let s = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "predict", "-i", train_fa.to_str().unwrap(), "-o", dir.join("t.gff").to_str().unwrap(),
            "-g", "11", "--save-model", m1.to_str().unwrap(),
            "--model-comment", "genome=G1 fasta_sha256=deadbeef",
        ])
        .status()
        .unwrap();
    assert!(s.success());

    // Spec with header comments, relative model_path, and extra provenance columns.
    std::fs::write(
        &spec,
        "# startle-bank-spec v1\n# cluster\tmodel_path\tgenome_id\tfasta_sha256\nc0\tmodels/g1.model\tG1\tdeadbeef\n",
    )
    .unwrap();
    let b = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "bank", "build", "-o", bank_full.to_str().unwrap(),
            "--spec", spec.to_str().unwrap(),
            "--base-dir", dir.to_str().unwrap(),
            "--comment", "initial bank comment",
        ])
        .output()
        .unwrap();
    assert!(b.status.success(), "stderr: {}", String::from_utf8_lossy(&b.stderr));

    // Strip member comments and replace header comment -> exact same CRC32.
    let e1 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "bank", "edit", bank_full.to_str().unwrap(),
            "-o", bank_tight.to_str().unwrap(),
            "--strip-member-comments",
            "--comment", "dist bank v1",
        ])
        .output()
        .unwrap();
    assert!(e1.status.success(), "stderr: {}", String::from_utf8_lossy(&e1.stderr));

    // Strip all comments -> exact same CRC32, no header or member comments.
    let e2 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "bank", "edit", bank_full.to_str().unwrap(),
            "-o", bank_bare.to_str().unwrap(),
            "--strip-comments",
        ])
        .output()
        .unwrap();
    assert!(e2.status.success(), "stderr: {}", String::from_utf8_lossy(&e2.stderr));

    let full = startle::load_bank(&bank_full).unwrap();
    let tight = startle::load_bank(&bank_tight).unwrap();
    let bare = startle::load_bank(&bank_bare).unwrap();
    assert_eq!(full.crc32(), tight.crc32());
    assert_eq!(full.crc32(), bare.crc32());
    assert_eq!(full.comment.as_deref(), Some("initial bank comment"));
    assert!(full.models[0].1.comment.as_deref().unwrap().contains("fasta_sha256=deadbeef"));
    assert_eq!(tight.comment.as_deref(), Some("dist bank v1"));
    assert_eq!(tight.models[0].1.comment, None);
    assert_eq!(bare.comment, None);
    assert_eq!(bare.models[0].1.comment, None);

    // Setting and clearing gc_window in the bank header (reflected in bank info).
    let bank_gw = dir.join("gw.bank.gz");
    let e3 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["bank", "edit", bank_tight.to_str().unwrap(), "-o", bank_gw.to_str().unwrap(), "--gc-window", "0.08"])
        .output()
        .unwrap();
    assert!(e3.status.success(), "stderr: {}", String::from_utf8_lossy(&e3.stderr));
    let loaded_gw = startle::load_bank(&bank_gw).unwrap();
    assert_eq!(loaded_gw.gc_window, Some(0.08));
    assert_ne!(loaded_gw.crc32(), tight.crc32());
    let info = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["bank", "info", bank_gw.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(info.status.success());
    assert!(String::from_utf8_lossy(&info.stdout).contains("# gc_window: 0.08\n"));

    let bank_cleared = dir.join("cleared.bank.gz");
    let e4 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["bank", "edit", bank_gw.to_str().unwrap(), "-o", bank_cleared.to_str().unwrap(), "--clear-gc-window"])
        .output()
        .unwrap();
    assert!(e4.status.success());
    let loaded_cleared = startle::load_bank(&bank_cleared).unwrap();
    assert_eq!(loaded_cleared.gc_window, None);
    assert_eq!(loaded_cleared.crc32(), tight.crc32());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bundled_k5_test_bank_loads_and_predicts() {
    let bank_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/test_k5.bank.gz");
    let loaded = startle::load_bank(&bank_path).unwrap();
    assert_eq!(loaded.models.len(), 5);
    assert_eq!(loaded.crc32(), 0x6863_c013);

    let dir = std::env::temp_dir().join(format!("startle-test-k5-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fa = dir.join("contigs.fa");
    let gff = dir.join("out.gff");
    std::fs::write(&fa, format!(">c1\n{}\n>c2\n{}\n", random_genome(10, false), random_genome(10, true))).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "--meta", "--bank", bank_path.to_str().unwrap(), "-i", fa.to_str().unwrap(), "-o", gff.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let text = std::fs::read_to_string(&gff).unwrap();
    assert!(text.contains("\tCDS\t"), "expected CDS predictions using test_k5 bank");

    // Convert to compact binary format (both zstd-compressed and raw) and verify
    // identical bank metadata, canonical crc32, and bit-for-bit identical predictions.
    for ext in ["bank.bin.zst", "bank.bin"] {
        let bin_bank = dir.join(format!("test_k5.{ext}"));
        let conv = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["bank", "edit", "--binary", bank_path.to_str().unwrap(), "-o", bin_bank.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(conv.status.success(), "stderr: {}", String::from_utf8_lossy(&conv.stderr));

        let loaded_bin = startle::load_bank(&bin_bank).unwrap();
        assert_eq!(loaded_bin.crc32(), loaded.crc32());
        assert_eq!(loaded_bin.models.len(), loaded.models.len());

        let info_txt = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["bank", "info", bank_path.to_str().unwrap()])
            .output()
            .unwrap();
        let info_bin = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["bank", "info", bin_bank.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(info_txt.status.success() && info_bin.status.success());
        assert_eq!(info_bin.stdout, info_txt.stdout, "bank info mismatch for {ext}");

        for threads in ["1", "4"] {
            let gff_bin = dir.join(format!("out_{ext}_j{threads}.gff"));
            let pred = Command::new(env!("CARGO_BIN_EXE_startle"))
                .args([
                    "predict", "--meta",
                    "-j", threads,
                    "--bank", bin_bank.to_str().unwrap(),
                    "-i", fa.to_str().unwrap(),
                    "-o", gff_bin.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            assert!(pred.status.success(), "stderr: {}", String::from_utf8_lossy(&pred.stderr));
            let bin_text = std::fs::read_to_string(&gff_bin).unwrap();
            assert_eq!(bin_text, text, "GFF mismatch for {ext} at -j {threads}");
        }
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn predict_directory_outputs_reproducible_report_and_log() {
    use std::io::Write;

    let root = std::env::temp_dir().join(format!("startle-test-dir-repro-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let in_a = root.join("inputs_alpha");
    let in_b = root.join("nested/inputs_beta");
    let out_a = root.join("out_alpha");
    let out_b = root.join("out_beta");
    std::fs::create_dir_all(&in_a).unwrap();
    std::fs::create_dir_all(&in_b).unwrap();

    let g1 = format!(">g1_c1\n{}\n", random_genome(25, false));
    let g2 = format!(">g2_c1\n{}\n", random_genome(25, true));
    let g3 = ">tiny\nACGTACGT\n".to_string();

    for dir in [&in_a, &in_b] {
        std::fs::write(dir.join("alpha.fna"), &g1).unwrap();
        let mut gz = startle::create_output(Some(&dir.join("beta.fna.gz"))).unwrap();
        gz.write_all(g2.as_bytes()).unwrap();
        gz.finish().unwrap();
        std::fs::write(dir.join("gamma.fa"), &g3).unwrap();
        // Ignored files (non-FASTA, dotfile, subdirectory).
        std::fs::write(dir.join("README.txt"), "not a fasta").unwrap();
        std::fs::write(dir.join(".hidden.fna"), &g1).unwrap();
        std::fs::create_dir_all(dir.join("subdir.fna")).unwrap();
    }

    let r1 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "predict",
            in_a.to_str().unwrap(),
            "-O",
            out_a.to_str().unwrap(),
            "--outputs",
            "gff,faa,fna",
            "-q",
        ])
        .output()
        .unwrap();
    assert!(r1.status.success(), "stderr: {}", String::from_utf8_lossy(&r1.stderr));

    let r2 = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "predict",
            "--input-dir",
            in_b.to_str().unwrap(),
            "--output-dir",
            out_b.to_str().unwrap(),
            "--outputs",
            "gff,faa,fna",
            "-q",
        ])
        .output()
        .unwrap();
    assert!(r2.status.success(), "stderr: {}", String::from_utf8_lossy(&r2.stderr));

    // Per-genome outputs exist and are bit-for-bit identical across both runs.
    for stem in ["alpha", "beta", "gamma"] {
        for (sub, ext) in [("gff", "gff"), ("faa", "faa"), ("fna", "fna")] {
            let a = std::fs::read(out_a.join(sub).join(format!("{stem}.{ext}"))).unwrap();
            let b = std::fs::read(out_b.join(sub).join(format!("{stem}.{ext}"))).unwrap();
            assert_eq!(a, b, "{sub}/{stem}.{ext} must be reproducible");
        }
    }

    // Reproducible TSV and Markdown reports must both be byte-for-byte identical despite different paths and run times.
    let rep_a = std::fs::read_to_string(out_a.join("report.tsv")).unwrap();
    let rep_b = std::fs::read_to_string(out_b.join("report.tsv")).unwrap();
    assert_eq!(rep_a, rep_b, "report.tsv must be strictly reproducible");
    assert!(rep_a.contains("# startle-report v1\n"), "{rep_a}");
    assert!(rep_a.contains("# genomes_total: 3\n"), "{rep_a}");
    assert!(rep_a.contains("# genomes_ok: 3\n"), "{rep_a}");
    assert!(rep_a.contains("# genomes_failed: 0\n"), "{rep_a}");
    assert!(rep_a.contains("# genomes_with_warnings: 1\n"), "{rep_a}");
    assert!(rep_a.contains("# warnings: no_genes=1\n"), "{rep_a}");
    assert!(!rep_a.contains("# options:"), "default run should omit # options: {rep_a}");
    assert!(!rep_a.contains("inputs_alpha"), "report must not leak directory paths: {rep_a}");
    assert!(!rep_a.contains("elapsed"), "report must not contain timings: {rep_a}");

    let md_a = std::fs::read_to_string(out_a.join("report.md")).unwrap();
    let md_b = std::fs::read_to_string(out_b.join("report.md")).unwrap();
    assert_eq!(md_a, md_b, "report.md must be strictly reproducible");
    assert!(md_a.contains("# startle Report\n"), "{md_a}");
    assert!(!md_a.contains("Non-default options"), "default run should omit non-default options: {md_a}");
    assert!(md_a.contains("| Genomes processed | 3 |\n"), "{md_a}");
    assert!(md_a.contains("| With warnings | 1 |\n"), "{md_a}");
    assert!(md_a.contains("| `no_genes` | 1 | "), "{md_a}");
    assert!(!md_a.contains("## Genomes\n"), "{md_a}");
    assert!(md_a.contains("Per-genome results and full flag details are in `report.tsv`."), "{md_a}");
    assert!(!md_a.contains("inputs_alpha"), "markdown report must not leak directory paths: {md_a}");
    assert!(!md_a.contains("elapsed"), "markdown report must not contain timings: {md_a}");

    // Runtime logs have a timestamped default filename and contain non-reproducible metadata.
    let find_log = |dir: &std::path::Path| -> std::path::PathBuf {
        let mut logs: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("startle-") && n.ends_with("Z.log") && n.len() == "startle-YYYYMMDDTHHMMSSZ.log".len())
            })
            .collect();
        assert_eq!(logs.len(), 1, "expected 1 timestamped log in {}", dir.display());
        logs.pop().unwrap()
    };
    let log_a = std::fs::read_to_string(find_log(&out_a)).unwrap();
    let log_b = std::fs::read_to_string(find_log(&out_b)).unwrap();
    assert_ne!(log_a, log_b, "runtime log records non-reproducible run metadata");
    assert!(log_a.contains("started_utc: "), "{log_a}");
    assert!(log_a.contains("finished_utc: "), "{log_a}");
    assert!(log_a.contains("total_elapsed: "), "{log_a}");
    assert!(log_a.contains("elapsed="), "{log_a}");
    assert!(log_a.contains("inputs_alpha"), "{log_a}");

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn predict_directory_resilience_options_and_single_file_report() {
    let root = std::env::temp_dir().join(format!("startle-test-dir-opts-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let in_dir = root.join("in");
    std::fs::create_dir_all(&in_dir).unwrap();

    let good = format!(">c1\n{}\n", random_genome(25, false));
    std::fs::write(in_dir.join("good.fna"), &good).unwrap();
    // Corrupt gzip stream: must not stop good.fna from being processed.
    std::fs::write(in_dir.join("corrupt.fna.gz"), [0x1f, 0x8b, 0x08, 0x00, 0xff, 0xff]).unwrap();

    let out_err = root.join("out_err");
    let res = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "predict",
            in_dir.to_str().unwrap(),
            "-O",
            out_err.to_str().unwrap(),
            "--output-compression",
            "gz",
            "-q",
        ])
        .output()
        .unwrap();
    assert!(!res.status.success(), "expected non-zero exit when an input fails");
    assert!(out_err.join("gff/good.gff.gz").exists(), "valid genome must still be written");
    assert!(!out_err.join("gff/corrupt.gff.gz").exists(), "failed genome must not write GFF");
    let rep = std::fs::read_to_string(out_err.join("report.tsv")).unwrap();
    assert!(rep.contains("# genomes_total: 2\n"), "{rep}");
    assert!(rep.contains("# genomes_ok: 1\n"), "{rep}");
    assert!(rep.contains("# genomes_failed: 1\n"), "{rep}");
    assert!(rep.contains("# warnings: read_error=1\n"), "{rep}");
    assert!(rep.contains("corrupt\tcorrupt.fna.gz\terror\t"), "{rep}");
    assert!(!rep.contains(root.to_str().unwrap()), "error details in report must not leak full paths: {rep}");
    let md_err = std::fs::read_to_string(out_err.join("report.md")).unwrap();
    assert!(md_err.contains("| Failed | 1 |\n"), "{md_err}");
    assert!(md_err.contains("| `read_error` | 1 | "), "{md_err}");
    assert!(!md_err.contains(root.to_str().unwrap()), "error details in markdown report must not leak full paths: {md_err}");
    let has_log = std::fs::read_dir(&out_err)
        .unwrap()
        .filter_map(|e| e.ok())
        .any(|e| e.file_name().to_str().is_some_and(|n| n.starts_with("startle-") && n.ends_with("Z.log")));
    assert!(has_log, "expected timestamped log in {}", out_err.display());

    // Verify compressed per-genome output decompresses cleanly.
    let gff_gz = std::fs::File::open(out_err.join("gff/good.gff.gz")).unwrap();
    let mut gff_text = String::new();
    std::io::Read::read_to_string(&mut startle::compress::reader(gff_gz).unwrap(), &mut gff_text).unwrap();
    assert!(gff_text.contains("\tCDS\t"), "{gff_text}");

    // Custom --ext and --warnings-are-errors in directory mode.
    let ext_in = root.join("ext_in");
    std::fs::create_dir_all(&ext_in).unwrap();
    std::fs::write(ext_in.join("clean.seq"), &good).unwrap();
    std::fs::write(ext_in.join("empty.seq"), ">e\nACGT\n").unwrap();
    let out_warn = root.join("out_warn");
    let r_warn = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "predict",
            "--warnings-are-errors",
            ext_in.to_str().unwrap(),
            "-O",
            out_warn.to_str().unwrap(),
            "-x",
            "seq",
            "-q",
        ])
        .output()
        .unwrap();
    assert!(!r_warn.status.success());
    assert!(out_warn.join("gff/clean.gff").exists());
    assert!(!out_warn.join("gff/empty.gff").exists());
    let rep_warn = std::fs::read_to_string(out_warn.join("report.tsv")).unwrap();
    assert!(rep_warn.contains("# options: --warnings-are-errors\n"), "{rep_warn}");
    assert!(rep_warn.contains("# genomes_ok: 1\n"), "{rep_warn}");
    assert!(rep_warn.contains("# genomes_failed: 1\n"), "{rep_warn}");

    // Directory mode with --meta --bank and non-default --gc-window / --closed records path-free options.
    let bank_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/test_k5.bank.gz");
    let out_meta = root.join("out_meta");
    let r_meta = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "predict",
            "--meta",
            "--bank",
            bank_path.to_str().unwrap(),
            "--gc-window",
            "0.1",
            "--closed",
            ext_in.to_str().unwrap(),
            "-O",
            out_meta.to_str().unwrap(),
            "-x",
            "seq",
            "-q",
        ])
        .output()
        .unwrap();
    assert!(r_meta.status.success(), "stderr: {}", String::from_utf8_lossy(&r_meta.stderr));
    let rep_meta = std::fs::read_to_string(out_meta.join("report.tsv")).unwrap();
    assert!(rep_meta.contains("# mode: metagenomic\n"), "{rep_meta}");
    assert!(rep_meta.contains("# options: bank=crc32:6863c013 --gc-window 0.1 --closed\n"), "{rep_meta}");
    assert!(!rep_meta.contains("test_k5.bank.gz"), "report must not leak bank filename: {rep_meta}");
    assert!(rep_meta.contains("# samples_total: 2\n"), "{rep_meta}");
    assert!(rep_meta.contains("# samples_ok: 2\n"), "{rep_meta}");
    assert!(rep_meta.contains("sample\tfile\tstatus\t"), "{rep_meta}");
    let md_meta = std::fs::read_to_string(out_meta.join("report.md")).unwrap();
    assert!(md_meta.contains("- **Non-default options:** `bank=crc32:6863c013 --gc-window 0.1 --closed`\n"), "{md_meta}");
    assert!(md_meta.contains("| Samples processed | 2 |\n"), "{md_meta}");
    assert!(md_meta.contains("Per-sample results and full flag details are in `report.tsv`."), "{md_meta}");
    assert!(!md_meta.contains("test_k5.bank.gz"), "markdown report must not leak bank filename: {md_meta}");

    // Single-file mode supports --report, --report-md, and --log, and rejects --out-dir.
    let single_rep = root.join("single.report.tsv");
    let single_md = root.join("single.report.md");
    let single_log = root.join("single.log");
    let single_gff = root.join("single.gff");
    let r_single = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args([
            "predict",
            "-i",
            in_dir.join("good.fna").to_str().unwrap(),
            "-o",
            single_gff.to_str().unwrap(),
            "--report",
            single_rep.to_str().unwrap(),
            "--report-md",
            single_md.to_str().unwrap(),
            "--log",
            single_log.to_str().unwrap(),
            "-q",
        ])
        .output()
        .unwrap();
    assert!(r_single.status.success(), "stderr: {}", String::from_utf8_lossy(&r_single.stderr));
    assert!(std::fs::read_to_string(&single_rep).unwrap().contains("# genomes_total: 1\n"));
    assert!(std::fs::read_to_string(&single_md).unwrap().contains("| Genomes processed | 1 |\n"));
    assert!(std::fs::read_to_string(&single_log).unwrap().contains("total_elapsed: "));

    let r_bad = Command::new(env!("CARGO_BIN_EXE_startle"))
        .args(["predict", "-i", in_dir.join("good.fna").to_str().unwrap(), "-O", out_meta.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!r_bad.status.success());

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn multithreading_is_bit_for_bit_identical_across_modes() {
    let root = std::env::temp_dir().join(format!("startle-test-threads-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let in_dir = root.join("in_dir");
    std::fs::create_dir_all(&in_dir).unwrap();

    // Multi-contig inputs with varied sizes and tables.
    let g1 = format!(">g1_a\n{}\n>g1_b\n{}\n>g1_c\n{}\n", random_genome(20, false), random_genome(15, false), random_genome(10, false));
    let g2 = format!(">g2_a\n{}\n>g2_b\n{}\n", random_genome(20, true), random_genome(15, true));
    let g3 = format!(">g3_a\n{}\n>g3_b\n{}\n", random_genome(12, false), random_genome(18, false));
    let g4 = ">g4_tiny\nACGTACGT\n".to_string();
    std::fs::write(in_dir.join("g1.fna"), &g1).unwrap();
    std::fs::write(in_dir.join("g2.fna"), &g2).unwrap();
    std::fs::write(in_dir.join("g3.fna"), &g3).unwrap();
    std::fs::write(in_dir.join("g4.fa"), &g4).unwrap();

    // 1. Directory mode: -j 1 vs -j 4 vs -j auto (capped by SLURM_CPUS_PER_TASK=2).
    let out1 = root.join("dir_j1");
    let out4 = root.join("dir_j4");
    let out_auto = root.join("dir_auto");
    for (out_d, j) in [(&out1, "1"), (&out4, "4")] {
        let r = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["predict", in_dir.to_str().unwrap(), "-O", out_d.to_str().unwrap(), "--outputs", "gff,faa,fna", "-j", j, "-q"])
            .output()
            .unwrap();
        assert!(r.status.success(), "j={j} stderr: {}", String::from_utf8_lossy(&r.stderr));
    }
    let r_auto = Command::new(env!("CARGO_BIN_EXE_startle"))
        .env("SLURM_CPUS_PER_TASK", "2")
        .args(["predict", in_dir.to_str().unwrap(), "-O", out_auto.to_str().unwrap(), "--outputs", "gff,faa,fna", "-j", "auto", "-q"])
        .output()
        .unwrap();
    assert!(r_auto.status.success(), "j=auto stderr: {}", String::from_utf8_lossy(&r_auto.stderr));

    for stem in ["g1", "g2", "g3", "g4"] {
        for (sub, ext) in [("gff", "gff"), ("faa", "faa"), ("fna", "fna")] {
            let b1 = std::fs::read(out1.join(sub).join(format!("{stem}.{ext}"))).unwrap();
            let b4 = std::fs::read(out4.join(sub).join(format!("{stem}.{ext}"))).unwrap();
            let ba = std::fs::read(out_auto.join(sub).join(format!("{stem}.{ext}"))).unwrap();
            assert_eq!(b1, b4, "dir {sub}/{stem}.{ext} differs between -j 1 and -j 4");
            assert_eq!(b1, ba, "dir {sub}/{stem}.{ext} differs between -j 1 and -j auto");
        }
    }
    for rep in ["report.tsv", "report.md"] {
        let r1 = std::fs::read_to_string(out1.join(rep)).unwrap();
        let r4 = std::fs::read_to_string(out4.join(rep)).unwrap();
        let ra = std::fs::read_to_string(out_auto.join(rep)).unwrap();
        assert_eq!(r1, r4, "{rep} must be identical for -j 1 vs -j 4");
        assert_eq!(r1, ra, "{rep} must be identical for -j 1 vs -j auto");
        assert!(!r4.contains("threads"), "{rep} must not mention thread count");
    }
    let find_log = |d: &std::path::Path| -> String {
        let p = std::fs::read_dir(d)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("startle-") && n.ends_with(".log")))
            .unwrap();
        std::fs::read_to_string(p).unwrap()
    };
    assert!(find_log(&out1).contains("threads: 1\n"));
    assert!(find_log(&out4).contains("threads: 4\n"));
    let log_auto = find_log(&out_auto);
    assert!(
        log_auto.contains("threads: 2\n") || log_auto.contains("threads: 1\n"),
        "SLURM_CPUS_PER_TASK=2 must cap -j auto at <=2: {log_auto}"
    );

    // 2. Single-file multi-contig genomics mode: -j 1 vs -j 4.
    let multi_fna = in_dir.join("g1.fna");
    let gen1 = root.join("gen_j1.gff");
    let gen4 = root.join("gen_j4.gff");
    for (out_f, j) in [(&gen1, "1"), (&gen4, "4")] {
        let r = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["predict", "-i", multi_fna.to_str().unwrap(), "-o", out_f.to_str().unwrap(), "-j", j, "-q"])
            .output()
            .unwrap();
        assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    }
    assert_eq!(std::fs::read(&gen1).unwrap(), std::fs::read(&gen4).unwrap(), "multi-contig genomics differs between -j 1 and -j 4");

    // 3. Metagenomic mode (`predict --meta` and `prodigal -p meta`): -j 1 vs -j 4.
    let bank_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/test_k5.bank.gz");
    let meta_fna = root.join("meta.fna");
    std::fs::write(&meta_fna, format!("{g1}{g2}{g3}")).unwrap();
    let m1 = root.join("meta_j1.gff");
    let m4 = root.join("meta_j4.gff");
    for (out_f, j) in [(&m1, "1"), (&m4, "4")] {
        let r = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["predict", "--meta", "--bank", bank_path.to_str().unwrap(), "-i", meta_fna.to_str().unwrap(), "-o", out_f.to_str().unwrap(), "-j", j, "-q"])
            .output()
            .unwrap();
        assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    }
    assert_eq!(std::fs::read(&m1).unwrap(), std::fs::read(&m4).unwrap(), "predict --meta differs between -j 1 and -j 4");

    let pm1 = root.join("prodigal_meta_j1.gff");
    let pm4 = root.join("prodigal_meta_j4.gff");
    for (out_f, j) in [(&pm1, "1"), (&pm4, "4")] {
        let r = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args(["prodigal", "-p", "meta", "--load-bank", bank_path.to_str().unwrap(), "-f", "gff", "-i", meta_fna.to_str().unwrap(), "-o", out_f.to_str().unwrap(), "-j", j, "-q"])
            .output()
            .unwrap();
        assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    }
    assert_eq!(std::fs::read(&pm1).unwrap(), std::fs::read(&pm4).unwrap(), "prodigal -p meta differs between -j 1 and -j 4");

    // 4. Directory of metagenomes (shared contig worker pool): test both
    //    n_files > threads (-j 2) and n_files < threads (-j 6), including an
    //    empty FASTA file, and verify bit-for-bit identical outputs and reports.
    let meta_dir = root.join("meta_dir");
    std::fs::create_dir_all(&meta_dir).unwrap();
    std::fs::write(meta_dir.join("sample_a.fna"), format!("{g1}{g2}")).unwrap();
    std::fs::write(meta_dir.join("sample_b.fna"), format!("{g2}{g3}")).unwrap();
    std::fs::write(meta_dir.join("sample_c.fna"), &g4).unwrap();
    std::fs::write(meta_dir.join("sample_empty.fna"), "").unwrap();
    let md1 = root.join("meta_dir_j1");
    let md2 = root.join("meta_dir_j2");
    let md6 = root.join("meta_dir_j6");
    for (out_d, j) in [(&md1, "1"), (&md2, "2"), (&md6, "6")] {
        let r = Command::new(env!("CARGO_BIN_EXE_startle"))
            .args([
                "predict",
                "--meta",
                "--bank",
                bank_path.to_str().unwrap(),
                meta_dir.to_str().unwrap(),
                "-O",
                out_d.to_str().unwrap(),
                "--outputs",
                "gff,faa",
                "-j",
                j,
                "-q",
            ])
            .output()
            .unwrap();
        assert!(r.status.success(), "meta dir j={j} stderr: {}", String::from_utf8_lossy(&r.stderr));
    }
    for stem in ["sample_a", "sample_b", "sample_c", "sample_empty"] {
        for (sub, ext) in [("gff", "gff"), ("faa", "faa")] {
            let b1 = std::fs::read(md1.join(sub).join(format!("{stem}.{ext}"))).unwrap();
            let b2 = std::fs::read(md2.join(sub).join(format!("{stem}.{ext}"))).unwrap();
            let b6 = std::fs::read(md6.join(sub).join(format!("{stem}.{ext}"))).unwrap();
            assert_eq!(b1, b2, "meta dir {sub}/{stem}.{ext} differs between -j 1 and -j 2");
            assert_eq!(b1, b6, "meta dir {sub}/{stem}.{ext} differs between -j 1 and -j 6");
        }
    }
    for rep in ["report.tsv", "report.md"] {
        let r1 = std::fs::read_to_string(md1.join(rep)).unwrap();
        let r2 = std::fs::read_to_string(md2.join(rep)).unwrap();
        let r6 = std::fs::read_to_string(md6.join(rep)).unwrap();
        assert_eq!(r1, r2, "meta dir {rep} differs between -j 1 and -j 2");
        assert_eq!(r1, r6, "meta dir {rep} differs between -j 1 and -j 6");
    }

    std::fs::remove_dir_all(&root).unwrap();
}

/// The two-start gene (201 bp on `longest`), cut in the middle and put on both
/// ends of a circle: its gene crosses the origin.
#[test]
fn circular_sequences() {
    let whole = two_start_gene();
    let n = whole.len();
    let fasta = format!(">p some plasmid\n{}{}\n", &whole[100..], &whole[..100]);
    let region = format!("p\tstartle\tregion\t1\t{n}\t.\t+\t.\tID=p:1..{n};Is_circular=true");
    let left = n - 100 + 13;
    let cds = format!("p\tstartle\tCDS\t{left}\t{}\t.\t+\t0\tID=p_1;partial=00;start_type=GTG", left + 188);

    // Linear: nothing said about circles, and no whole gene.
    let (ok, text) = run("circle-linear", &fasta, &["--model", "longest"]);
    assert!(ok && !text.contains("region\t") && !text.contains("partial=00"), "{text}");
    let (ok, text) = run("circle", &fasta, &["--model", "longest", "--circular"]);
    assert!(ok);
    assert_eq!(text.lines().filter(|l| !l.starts_with('#')).collect::<Vec<_>>(), [&region, &cds]);

    let dir = std::env::temp_dir().join(format!("startle-test-circle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    // Its stop, on the circle or as the GFF has it.
    for pos in [left + 188 - n, left + 188] {
        std::fs::write(path("stops.tsv"), format!("p\t+\t{pos}\n")).unwrap();
        let (ok, text) = run("circle-stops", &fasta, &["--model", "longest", "--circular", "--stops", &path("stops.tsv")]);
        assert!(ok && text.lines().any(|l| l == cds), "{text}");
    }

    // The other outputs: the whole gene, and --circular in the report. The ends
    // of a sequence that says its first bases again are flagged.
    let repeated = format!("{}{}{}", &whole[100..], &whole[..100], &whole[100..130]);
    std::fs::write(path("in.fna"), &fasta).unwrap();
    std::fs::write(path("repeated.fna"), format!(">r\n{repeated}\n")).unwrap();
    let startle = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_startle")).args(args).output().unwrap();
    let (input, fna, faa, report) = (path("in.fna"), path("genes.fna"), path("genes.faa"), path("report.tsv"));
    let out = startle(&["predict", "--model", "longest", "--circular", &input, "-d", &fna, "-a", &faa, "--report", &report]);
    assert!(out.status.success(), "{out:?}");
    let read = |p: &str| std::fs::read_to_string(p).unwrap();
    let (header, dna) = read(&fna).split_once('\n').map(|(h, s)| (h.to_string(), s.replace('\n', ""))).unwrap();
    assert!(header.starts_with(&format!(">p_1 # {left} # {} # 1 # ", left + 188)), "{header}");
    assert_eq!(dna, whole[12..201]);
    assert!(read(&faa).ends_with("K*\n") && read(&report).contains("# options: --model longest --circular\n"), "{}", read(&report));
    let flagged = |args: &[&str]| String::from_utf8(startle(args).stderr).unwrap().contains("repeated_ends");
    let input = path("repeated.fna");
    assert!(flagged(&["predict", "--model", "longest", "--circular", &input]));
    assert!(!flagged(&["predict", "--model", "longest", &input]));
    assert!(flagged(&["prodigal", "--circular", "-i", &input]) && !flagged(&["prodigal", "-i", &input]));
    std::fs::create_dir(path("genomes")).unwrap();
    std::fs::copy(&input, path("genomes/r.fna")).unwrap();
    assert!(flagged(&["predict", "--model", "longest", "--circular", &path("genomes"), "-O", &path("out")]));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every way of running startle gives the same genes on a circle cut elsewhere,
/// so none ignores `--circular`.
#[test]
fn circular_in_every_mode() {
    let dir = std::env::temp_dir().join(format!("startle-test-circle-modes-{}", std::process::id()));
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let startle = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_startle")).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {out:?}");
    };
    let seq = random_genome(40, false);
    let n = seq.len();
    // In the middle of a gene; and another file, for the threads to share.
    let cuts = [0, 5 * (900 + 6 + FLANK.len()) + 400];
    let cut_at = |cut: usize| format!(">g\n{}{}\n", &seq[cut..], &seq[..cut]);
    for cut in cuts {
        std::fs::create_dir_all(dir.join(format!("in{cut}"))).unwrap();
        std::fs::write(path(&format!("in{cut}/g.fna")), cut_at(cut)).unwrap();
        std::fs::write(path(&format!("in{cut}/other.fna")), cut_at(100)).unwrap();
    }
    let (model, bank) = (path("m.model"), path("b.bank"));
    startle(&["predict", "-q", "-g", "11", &path("in0/g.fna"), "--save-model", &model]);
    startle(&["bank", "build", "-o", &bank, &model]);

    // The genes of `gff`, of the circle cut at `cut`, where they are uncut.
    let genes = |gff: &str, cut: usize| {
        let text = std::fs::read_to_string(gff).unwrap();
        assert!(text.contains(&format!("g\tstartle\tregion\t1\t{n}\t.\t+\t.\tID=g:1..{n};Is_circular=true\n")), "{gff}: {text}");
        let mut genes: Vec<_> = text
            .lines()
            .filter(|l| l.contains("\tCDS\t"))
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                let (a, b): (usize, usize) = (f[3].parse().unwrap(), f[4].parse().unwrap());
                assert!(f[8].contains("partial=00"), "{l}");
                ((a - 1 + cut) % n, b - a, f[5].to_string(), f[6].to_string(), b > n)
            })
            .collect();
        genes.sort();
        genes
    };
    let single: [(&str, &[&str]); 7] = [
        ("predict", &["predict"]),
        ("load-model", &["predict", "--load-model", &model]),
        ("bank", &["predict", "--bank", &bank]),
        ("meta", &["predict", "--meta", "--bank", &bank]),
        ("prodigal", &["prodigal", "-f", "gff"]),
        ("prodigal-t", &["prodigal", "-f", "gff", "-t", &model]),
        ("prodigal-meta", &["prodigal", "-f", "gff", "-p", "meta", "--load-bank", &bank]),
    ];
    let directory: [(&str, &[&str]); 3] = [
        ("dir", &["predict"]),
        ("dir-meta", &["predict", "--meta", "--bank", &bank]),
        ("dir-meta-threads", &["predict", "--meta", "--bank", &bank, "-j", "2"]),
    ];
    let run = |name: &str, args: &[&str], is_dir: bool, cut: usize| {
        let out = path(&format!("{name}-{cut}"));
        let input = path(&if is_dir { format!("in{cut}") } else { format!("in{cut}/g.fna") });
        let to = if is_dir { "-O" } else { "-o" };
        startle(&[args, &["-q", "--circular", "-i", &input, to, &out]].concat());
        genes(&if is_dir { format!("{out}/gff/g.gff") } else { out }, cut)
    };
    for ((name, args), is_dir) in single.iter().map(|m| (m, false)).chain(directory.iter().map(|m| (m, true))) {
        let [whole, cut] = cuts.map(|cut| run(name, args, is_dir, cut));
        assert!(whole.len() >= 35 && whole.iter().all(|g| !g.4), "{name}: {whole:?}");
        assert_eq!(cut.iter().filter(|g| g.4).count(), 1, "{name}: no gene crosses the origin");
        let same = whole.iter().zip(&cut).all(|(a, b)| (a.0, a.1, &a.2, &a.3) == (b.0, b.1, &b.2, &b.3));
        assert!(same && whole.len() == cut.len(), "{name}: {whole:?} {cut:?}");
        if *name == "load-model" {
            // The stop of the gene across the origin gives it back.
            let gene = cut.iter().find(|g| g.4).unwrap();
            let end = gene.0 + n - cuts[1] + gene.1 + 1;
            std::fs::write(path("stops.tsv"), format!("g\t+\t{}\n", (end - 1) % n + 1)).unwrap();
            assert_eq!(run("stops", &["predict", "--load-model", &model, "--stops", &path("stops.tsv")], false, cuts[1]), std::slice::from_ref(gene));
        }
        if *name == "prodigal" {
            // Prodigal's other coordinate formats and `-g 11,4` on the same cut circle.
            let gene = cut.iter().find(|g| g.4).unwrap();
            let from = (gene.0 + n - cuts[1]) % n + 1;
            let end = from + gene.1;
            let prodigal = |extra: &[&str], cut: usize| {
                let input = path(&format!("in{cut}/g.fna"));
                let out = Command::new(env!("CARGO_BIN_EXE_startle"))
                    .args([&["prodigal", "-q", "--circular", "-i", &input], extra].concat())
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{extra:?}: {out:?}");
                String::from_utf8(out.stdout).unwrap()
            };
            let sco = prodigal(&["-f", "sco"], cuts[1]);
            assert!(sco.contains(&format!("_{from}_{end}_{}\n", gene.3)), "{sco}");
            let gbk = prodigal(&[], cuts[1]);
            assert!(gbk.contains(&format!("join({from}..{n},1..{})", end - n)), "{gbk}");
            let note = |s: &str| s.lines().find(|l| l.contains("chosen from 11,4")).unwrap().to_string();
            assert_eq!(note(&prodigal(&["-f", "gff", "-g", "11,4"], cuts[1])), note(&prodigal(&["-f", "gff", "-g", "11,4"], cuts[0])));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
