//! Mutation tests of everything startle reads: whatever the bytes, the result
//! is `Ok` or `Err`, never a panic, and predictions are well formed.
//!
//! A small deterministic stand-in for coverage-guided fuzzing: valid files are
//! damaged at random from a fixed seed. Checksum lines are left out of the
//! models, or almost every damaged one would be refused there.

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::orfs::StopSite;
use crate::predict::{self, BankOptions, Features, Scored};
use crate::{Contig, GeneticCode, Strand, Topology, TrainedBank, TrainedModel, read_fasta_from, read_stops};

/// xorshift64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 16) % n as u64) as usize
    }

    fn pick<'a, T: ?Sized>(&mut self, xs: &[&'a T]) -> &'a T {
        xs[self.below(xs.len())]
    }
}

/// `n` genes on both strands, of biased sense codons, with random spacers.
fn genome(n: usize, rng: &mut Rng) -> Vec<u8> {
    let sense: Vec<[u8; 3]> = (0..64)
        .map(|i| [b"ACGT"[i >> 4], b"ACGT"[(i >> 2) & 3], b"ACGT"[i & 3]])
        .filter(|c| ![*b"TAA", *b"TAG", *b"TGA"].contains(c))
        .collect();
    let mut seq = Vec::new();
    for _ in 0..n {
        let mut gene = b"ATG".to_vec();
        for _ in 0..100 + rng.below(100) {
            let among = if rng.below(3) == 0 { sense.len() } else { 15 };
            gene.extend_from_slice(&sense[rng.below(among)]);
        }
        gene.extend_from_slice(rng.pick(&[b"TAA", b"TAG", b"TGA"]));
        if rng.below(3) == 0 {
            gene = crate::orfs::reverse_complement(&gene);
        }
        seq.extend_from_slice(&gene);
        for _ in 0..rng.below(80) {
            seq.push(b"ACGT"[rng.below(4)]);
        }
    }
    seq
}

fn fasta(seq: &[u8]) -> Vec<u8> {
    let (a, b) = seq.split_at(seq.len() * 2 / 3);
    [b">c1 first\n", a, b"\n>c2\n", b, b"\n"].concat()
}

/// Damage `data` in up to 8 places: bytes changed, removed, inserted or copied.
fn mutate_bytes(data: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut d = data.to_vec();
    for _ in 0..1 + rng.below(8) {
        if d.is_empty() {
            break;
        }
        let i = rng.below(d.len());
        let end = (i + 1 + rng.below(300)).min(d.len());
        match rng.below(5) {
            0 | 1 => d[i] = rng.next() as u8,
            2 => drop(d.drain(i..end)),
            3 => {
                let insert: &[u8] = rng.pick(&[b">", b"\n", b"\n>", b"\r", b"\0", b"\xff", &[b'N'; 60], &[b'A'; 200]]);
                d.splice(i..i, insert.iter().copied());
            }
            _ => {
                let copy = d[i..end].to_vec();
                d.splice(i..i, copy);
            }
        }
    }
    d
}

/// Damage up to 3 lines of a model or bank: mostly a number replaced by an
/// extreme one, sometimes a line removed or repeated. Lines starting with a
/// keyword are favoured over the many of plain numbers.
fn mutate_lines(text: &str, rng: &mut Rng) -> String {
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for _ in 0..1 + rng.below(3) {
        let mut i = rng.below(lines.len());
        if rng.below(4) > 0 {
            let keyed: Vec<usize> = (0..lines.len()).filter(|&i| lines[i].starts_with(|c: char| c.is_ascii_alphabetic())).collect();
            i = keyed[rng.below(keyed.len())];
        }
        match rng.below(12) {
            0 => drop(lines.remove(i)),
            1 => lines.insert(i, lines[i].clone()),
            _ => {
                let mut fields: Vec<&str> = lines[i].split(' ').collect();
                let k = rng.below(fields.len());
                fields[k] = rng.pick(&[
                    "0", "1", "2", "4", "60", "-1", "1e-300", "0.5", "9007199254740992", "18446744073709551615",
                    "99999999999999999", "1e308", "inf", "-inf", "NaN", "none", "",
                ]);
                lines[i] = fields.join(" ");
            }
        }
    }
    lines.join("\n") + "\n"
}

/// Run `n` cases, naming the case that panics (its input can be had again
/// from the case's seed).
fn cases(n: u64, case: impl Fn(&mut Rng)) {
    for i in 0..n {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ (i + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        if catch_unwind(AssertUnwindSafe(|| case(&mut rng))).is_err() {
            panic!("case {i} failed (see the panic above)");
        }
    }
}

fn check_genes(contigs: &[Contig], genes: &[Vec<Scored>], topology: Topology) {
    assert_eq!(contigs.len(), genes.len());
    for (c, gs) in contigs.iter().zip(genes) {
        let n = c.seq.len();
        for g in gs {
            let (left, right) = (g.gene.left, g.gene.right);
            // On a circle, a gene may cross the end, but not go round twice.
            let max = if topology == Topology::Circular { left + n } else { n };
            assert!(left < n && left < right && right <= max, "{:?} on {n} bp", g.gene);
            assert!(g.score.is_finite(), "{g:?}");
        }
    }
}

fn seqs(contigs: &[Contig]) -> Vec<&[u8]> {
    contigs.iter().map(|c| c.seq.as_slice()).collect()
}

fn text(write: impl FnOnce(&mut Vec<u8>) -> anyhow::Result<()>) -> String {
    let mut buf = Vec::new();
    write(&mut buf).unwrap();
    String::from_utf8(buf).unwrap()
}

/// A model of a genome of 40 genes, as text without its checksum.
fn model_text() -> String {
    let seq = genome(40, &mut Rng(1));
    let model = predict::predict(&[&seq], &GeneticCode::new(11).unwrap(), Features::full(), 5).model.unwrap();
    assert!(model.learned && model.context.as_ref().is_some_and(|c| !c.classes.is_empty()));
    without_checksums(&text(|w| model.to_writer(w)))
}

fn without_checksums(text: &str) -> String {
    text.lines().filter(|l| !l.starts_with("checksum ")).map(|l| format!("{l}\n")).collect()
}

#[test]
fn damaged_fasta() {
    let good = fasta(&genome(12, &mut Rng(2)));
    let code = GeneticCode::new(11).unwrap();
    cases(60, |rng| {
        let Ok(contigs) = read_fasta_from(mutate_bytes(&good, rng).as_slice(), "test") else { return };
        let p = predict::predict(&seqs(&contigs), &code, Features::full(), 5);
        check_genes(&contigs, &p.genes, Topology::Linear);
        // Whatever it was trained on, a model that was written can be read.
        if let Some(m) = p.model {
            TrainedModel::from_reader(text(|w| m.to_writer(w)).as_bytes()).unwrap();
        }
        let options = predict::GenomicsOptions { topology: Topology::Circular, ..Default::default() };
        let p = predict::predict_with_options(&seqs(&contigs), &code, Features::full(), 3, options);
        check_genes(&contigs, &p.genes, Topology::Circular);
        let genes: Vec<_> = p.genes.iter().map(|gs| gs.iter().map(|s| s.gene.clone()).collect()).collect();
        crate::recoding::choose_11_or_4(&seqs(&contigs), &genes, Topology::Circular);
    });
}

#[test]
fn damaged_models() {
    let good = model_text();
    let original = TrainedModel::from_reader(good.as_bytes()).unwrap();
    let contigs = read_fasta_from(fasta(&genome(6, &mut Rng(3))).as_slice(), "test").unwrap();
    cases(1500, |rng| {
        let Ok(m) = TrainedModel::from_reader(mutate_lines(&good, rng).as_bytes()) else { return };
        let p = predict::predict_with_model(&seqs(&contigs), &m).unwrap();
        check_genes(&contigs, &p.genes, Topology::Linear);
        // As `startle bank build` does; refused if tables or features differ.
        // (The result can be refused too: scaling a model of few genes and
        // absurdly large counts to 1,000 genes takes them out of range.)
        if let Ok(pooled) = TrainedModel::pool(&[original.clone(), m.clone(), m]) {
            let _ = TrainedModel::from_reader(text(|w| pooled.to_writer(w)).as_bytes());
        }
    });
}

#[test]
fn damaged_banks() {
    let model = TrainedModel::from_reader(model_text().as_bytes()).unwrap();
    let pooled = TrainedModel::pool(&[model.clone(), model.clone()]).unwrap();
    let bank = TrainedBank { comment: None, gc_window: None, models: vec![("a".into(), model), ("b".into(), pooled)] };
    let good = without_checksums(&text(|w| bank.to_writer(w)));
    let contigs = read_fasta_from(fasta(&genome(6, &mut Rng(4))).as_slice(), "test").unwrap();
    cases(400, |rng| {
        let Ok(bank) = TrainedBank::from_bytes(mutate_lines(&good, rng).as_bytes()) else { return };
        if let Ok((genes, _)) = predict::predict_with_bank(&seqs(&contigs), &bank, BankOptions::meta_default()) {
            check_genes(&contigs, &genes, Topology::Linear);
        }
    });
}

#[test]
fn damaged_stop_lists() {
    let contigs = read_fasta_from(fasta(&genome(6, &mut Rng(5))).as_slice(), "test").unwrap();
    let code = GeneticCode::new(11).unwrap();
    let good: String = predict::predict(&seqs(&contigs), &code, Features::full(), 2)
        .genes
        .iter()
        .zip(&contigs)
        .flat_map(|(gs, c)| gs.iter().map(|g| (&c.id, &g.gene)))
        .map(|(id, g)| match g.strand {
            Strand::Forward => format!("{id}\t+\t{}\n", g.right),
            Strand::Reverse => format!("{id}\t-\t{}\n", g.left + 1),
        })
        .collect();
    assert!(good.lines().count() >= 5, "{good}");
    cases(150, |rng| {
        let mut bad = if rng.below(2) == 0 { mutate_bytes(good.as_bytes(), rng) } else { good.clone().into_bytes() };
        bad.extend_from_slice(format!("c1\t{}\t{}\n", rng.pick(&["+", "-"]), rng.pick(&["1", "2", "3", "18446744073709551615"])).as_bytes());
        let Ok(mut stops) = read_stops(bad.as_slice()) else { return };
        let given: Vec<Vec<StopSite>> = contigs.iter().map(|c| stops.remove(&c.id).unwrap_or_default()).collect();
        let (p, _) = predict::predict_at_stops(&seqs(&contigs), &code, &given, Features::full(), 2, Topology::Linear);
        assert_eq!(p.genes.len(), contigs.len());
        let (p, _) = predict::predict_at_stops(&seqs(&contigs), &code, &given, Features::full(), 2, Topology::Circular);
        check_genes(&contigs, &p.genes, Topology::Circular);
    });
}

/// The files that crashed startle, or gave a wrong call, before the loaders
/// checked their numbers.
#[test]
fn invalid_numbers_in_models_are_errors() {
    let good = model_text();
    let with = |key: &str, field: usize, value: &str| -> String {
        let mut done = false;
        let out: String = good
            .lines()
            .map(|l| {
                let mut f: Vec<&str> = l.split(' ').collect();
                if !done && f[0] == key {
                    f[field] = value;
                    done = true;
                }
                f.join(" ") + "\n"
            })
            .collect();
        assert!(done && out != good, "{key}");
        out
    };
    for (key, field, value) in [
        ("overlap_limit", 1, "18446744073709551615"),
        ("overlap_limit", 1, "0"),
        ("typical_share", 1, "NaN"),
        ("typical_share", 1, "1.5"),
        ("bg_bases", 1, "18446744073709551615"),
        ("stop_counts", 1, "18446744073709551615"),
        ("length", 1, "18446744073709551615"),
        ("length", 2, "NaN"),
        ("context", 2, "99999999999999999"),
        ("context", 2, "1"),
        ("context", 3, "NaN"),
        ("class", 1, "-1"),
        ("adjacency", 2, "inf"),
        ("adj_bins", 2, "-5"),
        ("adj_bins", 2, "NaN"),
    ] {
        let bad = with(key, field, value);
        assert!(TrainedModel::from_reader(bad.as_bytes()).is_err(), "{key} field {field} = {value}");
    }
    for n in ["18446744073709551615", "99999999999999999", "10000000000"] {
        let bank = format!("startle-bank v1 {n}\nmember a\n{good}");
        let err = TrainedBank::from_bytes(bank.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("unexpected EOF"), "{err}");
    }
}
