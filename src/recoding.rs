//! Whether a genome reads TGA as a stop (table 11) or as an amino acid
//! (tables 4 and 25), from its table-11 gene calls: the choice of `-g 11,4`.
//!
//! Under table 11 every TGA ends a gene. In a genome that reads TGA as an
//! amino acid, most of the genes a table-11 call ends at a TGA are cut short,
//! and coding sequence continues past that TGA in the same frame. So for
//! every 3' end of the call, the in-frame stretch after the stop codon, up to
//! the next codon that is a stop in both tables (TAA, TAG; TGA codons on the
//! way are skipped), is scored by the coding log-likelihood ratio of the
//! genome's own coding model (the codon chain of [`crate::coding`], trained on
//! the call): coding *continues* if it is positive.
//!
//! Two controls from the same genome say what to expect:
//! - after the stops of both tables (TAA, TAG), how often coding continues
//!   by chance (a gene downstream in the same frame, a pseudogene, an
//!   assembly error): how a TGA that is a stop behaves;
//! - after internal TGG codons (Trp, which TGA codes for in table 4), the
//!   same stretch scored, to the next TAA or TAG: how a TGA read as Trp
//!   behaves.
//!
//! Each rate has a Beta posterior from its control's counts (uniform prior),
//! and each contig's TGA ends are a beta-binomial draw from one of them. Three
//! models are compared by their marginal likelihoods (Bayes factors): table
//! 11 (every contig's TGA ends like TAA/TAG ends), table 4 (every contig's
//! like internal TGG codons) and mixed (each contig table 4 with probability
//! `π`, uniform, else table 11), as in a bin holding contigs of an organism
//! or phage that reads TGA as an amino acid. No threshold is carried over
//! from another gene caller, as the coding-density margin of CheckM's rule
//! was. The most likely model wins (equal prior odds; a tie goes to table
//! 11). Under the mixed model the table is that of the majority of the
//! genome's bases (their posterior expected share), and the genome is
//! flagged.
//!
//! Table 25 (TGA = Gly) has the same stops as table 4, so this cannot tell
//! the two apart: that needs the proteins.

use crate::baseline::Gene;
use crate::code::{Encoded, GeneticCode, codon_index};
use crate::coding::{CodingModel, HexamerCounts, log_sum_exp2};
use crate::orfs::{Strand, reverse_complement};

/// Points of the grid over the mixing share `π` (midpoints of equal cells);
/// a numerical resolution, not a model parameter.
const PI_GRID: usize = 200;

/// Stretches after a codon, and in how many coding continues.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ends {
    pub n: u32,
    pub continues: u32,
}

impl Ends {
    fn add(&mut self, continues: bool) {
        self.n += 1;
        self.continues += continues as u32;
    }
}

/// The outcomes of a table-11 call.
#[derive(Clone, Debug, PartialEq)]
pub struct Readthrough {
    /// After genes ending in a stop of both tables (TAA, TAG), all contigs.
    pub stop: Ends,
    /// After internal TGG codons of the genes, all contigs.
    pub sense: Ends,
    /// Per contig: after genes ending in a stop of table 11 only (TGA).
    pub reassigned: Vec<Ends>,
}

impl Readthrough {
    /// The TGA ends of all contigs.
    pub fn reassigned_total(&self) -> Ends {
        self.reassigned.iter().fold(Ends::default(), |a, e| Ends { n: a.n + e.n, continues: a.continues + e.continues })
    }
}

/// Score `genes`, a table-11 call (per contig, on `seqs`).
pub fn readthrough(seqs: &[&[u8]], genes: &[Vec<Gene>]) -> Readthrough {
    let t11 = GeneticCode::new(11).expect("table 11");
    let t4 = GeneticCode::new(4).expect("table 4");
    let tgg = codon_index(b"TGG", 0).expect("a codon");
    let enc: Vec<[Encoded; 2]> = seqs.iter().map(|s| [Encoded::new(s), Encoded::new(&reverse_complement(s))]).collect();
    // The coding model: the call's complete genes against all six frames.
    let mut counts = HexamerCounts::new();
    for e in &enc {
        counts.add_background_encoded(&e[0]);
        counts.add_background_encoded(&e[1]);
    }
    for ((e, gs), s) in enc.iter().zip(genes).zip(seqs) {
        for g in gs.iter().filter(|g| !g.partial_5p && !g.partial_3p) {
            let (strand_enc, a, b) = on_strand(e, g, s.len());
            counts.add_coding_encoded(strand_enc, a, b - 3);
        }
    }
    let model = counts.model();
    let stretch = Stretch { model: &model, t11: &t11, t4: &t4 };
    let mut out = Readthrough { stop: Ends::default(), sense: Ends::default(), reassigned: vec![Ends::default(); seqs.len()] };
    for (ci, ((e, gs), s)) in enc.iter().zip(genes).zip(seqs).enumerate() {
        for g in gs {
            let (seq, a, b) = on_strand(e, g, s.len());
            let body_end = if g.partial_3p { b - (b - a) % 3 } else { b - 3 };
            for i in (a..body_end).step_by(3) {
                if seq.codon(i) == Some(tgg)
                    && let Some(c) = stretch.continues(seq, i + 3)
                {
                    out.sense.add(c);
                }
            }
            if g.partial_3p {
                continue;
            }
            let Some(stop) = seq.codon(b - 3) else { continue };
            if !t11.is_stop(stop) {
                continue;
            }
            if let Some(c) = stretch.continues(seq, b) {
                if t4.is_stop(stop) { out.stop.add(c) } else { out.reassigned[ci].add(c) }
            }
        }
    }
    out
}

/// Scores the in-frame stretch from a position.
struct Stretch<'a> {
    model: &'a CodingModel,
    t11: &'a GeneticCode,
    t4: &'a GeneticCode,
}

impl Stretch<'_> {
    /// Whether coding continues from `from` (strand coordinates): the coding
    /// LLR of the codons up to the next stop of both tables is positive.
    /// Codons that are stops in table 11 only are skipped, breaking the
    /// chain. None if an edge (or gap) comes before any codon or stop: no
    /// evidence.
    fn continues(&self, seq: &Encoded, from: usize) -> Option<bool> {
        let (mut llr, mut prev, mut scored) = (0.0, None::<usize>, 0);
        let mut i = from;
        while i + 3 <= seq.len() {
            match seq.codon(i) {
                None => break, // a gap: as an edge
                Some(c) if self.t4.is_stop(c) => return Some(llr > 0.0),
                Some(c) if self.t11.is_stop(c) => prev = None,
                Some(c) => {
                    llr += prev.map_or_else(|| self.model.codon_llr(c), |p| self.model.transition_llr((p << 6) | c));
                    prev = Some(c);
                    scored += 1;
                }
            }
            i += 3;
        }
        (scored > 0).then_some(llr > 0.0)
    }
}

/// The gene's strand (encoded) and its span on it, 0-based half-open,
/// including the stop codon.
fn on_strand<'a>(e: &'a [Encoded; 2], g: &Gene, n: usize) -> (&'a Encoded, usize, usize) {
    match g.strand {
        Strand::Forward => (&e[0], g.left, g.right),
        Strand::Reverse => (&e[1], n - g.right, n - g.left),
    }
}

/// The comparison of the three models.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    /// `ln` Bayes factor, table 4 against table 11.
    pub ln_bf_4: f64,
    /// `ln` Bayes factor, mixed against table 11.
    pub ln_bf_mixed: f64,
    /// Under the mixed model, the posterior expected share of the genome's
    /// bases on table-4 contigs.
    pub mixed_share_4: f64,
}

/// The choice between tables 11 and 4.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub table: u8,
    /// The mixed model won: part of the genome reads TGA as an amino acid,
    /// part as a stop (`table` is the majority's).
    pub mixed: bool,
    pub evidence: Evidence,
    pub readthrough: Readthrough,
}

impl Choice {
    /// The evidence as `key=value` fields, for the GFF comment.
    pub fn describe(&self) -> String {
        let t = self.readthrough.reassigned_total();
        let (s, w) = (self.readthrough.stop, self.readthrough.sense);
        let e = &self.evidence;
        format!(
            "tga_continues={}/{} taa_tag_continues={}/{} tgg_continues={}/{} ln_bf_4={:.2} ln_bf_mixed={:.2} mixed_share_4={:.3}",
            t.continues, t.n, s.continues, s.n, w.continues, w.n, e.ln_bf_4, e.ln_bf_mixed, e.mixed_share_4
        )
    }
}

/// Choose between tables 11 and 4 from `genes`, a table-11 call (per contig,
/// on `seqs`).
pub fn choose_11_or_4(seqs: &[&[u8]], genes: &[Vec<Gene>]) -> Choice {
    let readthrough = readthrough(seqs, genes);
    let lens: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
    let evidence = compare(&readthrough, &lens);
    let (table, mixed) = decide(&evidence);
    Choice { table, mixed, evidence, readthrough }
}

/// The table, and whether the mixed model won.
fn decide(e: &Evidence) -> (u8, bool) {
    if e.ln_bf_4 <= 0.0 && e.ln_bf_mixed <= 0.0 {
        (11, false)
    } else if e.ln_bf_4 >= e.ln_bf_mixed {
        (4, false)
    } else {
        (if e.mixed_share_4 > 0.5 { 4 } else { 11 }, true)
    }
}

/// `ln Γ(n)` for an integer `n ≥ 1`: `ln (n - 1)!`, summed while small,
/// Stirling's series beyond (error below 1e-12).
fn ln_gamma_int(n: u32) -> f64 {
    let n = n as f64;
    if n < 20.0 {
        (2..n as u32).map(|k| (k as f64).ln()).sum()
    } else {
        let x = n;
        (x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln() + 1.0 / (12.0 * x) - 1.0 / (360.0 * x.powi(3))
            + 1.0 / (1260.0 * x.powi(5))
    }
}

/// `ln B(a, b)`.
fn ln_beta(a: u32, b: u32) -> f64 {
    ln_gamma_int(a) + ln_gamma_int(b) - ln_gamma_int(a + b)
}

/// `ln` of the beta-binomial probability of `e` (without the binomial
/// coefficient, the same in every model) with the rate's posterior from the
/// control's counts `c` (uniform prior).
fn ln_beta_binomial(e: Ends, c: Ends) -> f64 {
    let (a, b) = (c.continues + 1, c.n - c.continues + 1);
    ln_beta(e.continues + a, e.n - e.continues + b) - ln_beta(a, b)
}

/// The three models' marginal likelihoods, as Bayes factors against table
/// 11, given the outcomes and the contigs' lengths.
pub fn compare(r: &Readthrough, lens: &[usize]) -> Evidence {
    assert_eq!(r.reassigned.len(), lens.len());
    if r.reassigned_total().n == 0 {
        return Evidence { ln_bf_4: 0.0, ln_bf_mixed: 0.0, mixed_share_4: 0.0 };
    }
    // Per contig with TGA ends: its log-likelihood as table 11 and as table
    // 4, and its bases; those without TGA ends only add bases (π's table).
    let contigs: Vec<(f64, f64, f64)> = r
        .reassigned
        .iter()
        .zip(lens)
        .filter(|(e, _)| e.n > 0)
        .map(|(&e, &len)| (ln_beta_binomial(e, r.stop), ln_beta_binomial(e, r.sense), len as f64))
        .collect();
    let bases_none: f64 = r.reassigned.iter().zip(lens).filter(|(e, _)| e.n == 0).map(|(_, &len)| len as f64).sum();
    let total_bases = lens.iter().sum::<usize>() as f64;
    let ln_m11: f64 = contigs.iter().map(|c| c.0).sum();
    let ln_m4: f64 = contigs.iter().map(|c| c.1).sum();
    // Mixed: per grid point of π, its log weight and the share of bases on
    // table-4 contigs.
    let d = 1.0 / PI_GRID as f64;
    let terms: Vec<(f64, f64)> = (0..PI_GRID)
        .map(|m| {
            let pi = (m as f64 + 0.5) * d;
            let (ln_pi, ln_1mpi) = (pi.ln(), (1.0 - pi).ln());
            let (mut ll, mut bases_4) = (d.ln(), bases_none * pi);
            for &(l11, l4, bases) in &contigs {
                let (a, b) = (ln_pi + l4, ln_1mpi + l11);
                let both = log_sum_exp2(a, b);
                ll += both;
                bases_4 += bases * (a - both).exp();
            }
            (ll, bases_4 / total_bases)
        })
        .collect();
    let ln_mix = terms.iter().map(|t| t.0).fold(f64::NEG_INFINITY, log_sum_exp2);
    let mixed_share_4 = terms.iter().map(|&(ll, s)| (ll - ln_mix).exp() * s).sum();
    Evidence { ln_bf_4: ln_m4 - ln_m11, ln_bf_mixed: ln_mix - ln_m11, mixed_share_4 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ends(n: u32, continues: u32) -> Ends {
        Ends { n, continues }
    }

    /// The evidence and decision, with the controls of a typical genome:
    /// coding continues past 30% of TAA/TAG ends and 95% of TGG codons.
    fn evidence(contigs: &[(Ends, usize)]) -> (Evidence, (u8, bool)) {
        evidence_with(ends(1000, 300), ends(2000, 1900), contigs)
    }

    fn evidence_with(stop: Ends, sense: Ends, contigs: &[(Ends, usize)]) -> (Evidence, (u8, bool)) {
        let r = Readthrough { stop, sense, reassigned: contigs.iter().map(|c| c.0).collect() };
        let lens: Vec<usize> = contigs.iter().map(|c| c.1).collect();
        let e = compare(&r, &lens);
        (e, decide(&e))
    }

    #[test]
    fn ln_gamma_matches_factorials() {
        for n in 1..40u32 {
            let exact: f64 = (1..n).map(|k| (k as f64).ln()).sum();
            assert!((ln_gamma_int(n) - exact).abs() < 1e-10, "{n}");
        }
        assert!((ln_gamma_int(1001) - (1..1001).map(|k| (k as f64).ln()).sum::<f64>()).abs() < 1e-9);
    }

    #[test]
    fn no_tga_ends_favour_no_model() {
        let (e, d) = evidence(&[(ends(0, 0), 5000)]);
        assert_eq!((e.ln_bf_4, e.ln_bf_mixed), (0.0, 0.0));
        assert_eq!(d, (11, false));
    }

    #[test]
    fn marginals_by_hand() {
        // Controls 0/10 and 10/10, one TGA end that continues: as table 11
        // B(2, 11) / B(1, 11) = 1/12, as table 4 B(12, 1) / B(11, 1) = 11/12,
        // mixed ∫ π 11/12 + (1 - π) / 12 = 1/2.
        let (e, d) = evidence_with(ends(10, 0), ends(10, 10), &[(ends(1, 1), 100)]);
        assert!((e.ln_bf_4 - 11f64.ln()).abs() < 1e-9, "{e:?}");
        assert!((e.ln_bf_mixed - 6f64.ln()).abs() < 1e-6, "{e:?}");
        assert_eq!(d, (4, false));
    }

    #[test]
    fn tga_like_taa_tag_is_table_11() {
        let contigs: Vec<_> = (0..10).map(|_| (ends(40, 12), 100_000)).collect();
        let (e, d) = evidence(&contigs);
        assert!(e.ln_bf_4 < -100.0 && e.ln_bf_mixed < 0.0, "{e:?}");
        assert_eq!(d, (11, false));
        // More than after TAA/TAG, but far from internal codons: still 11
        // (stops differ a little, and that is no evidence for table 4).
        let contigs: Vec<_> = (0..10).map(|_| (ends(40, 18), 100_000)).collect();
        assert_eq!(evidence(&contigs).1, (11, false));
        // Fewer.
        let contigs: Vec<_> = (0..10).map(|_| (ends(40, 2), 100_000)).collect();
        assert_eq!(evidence(&contigs).1, (11, false));
    }

    #[test]
    fn tga_like_tgg_is_table_4() {
        let contigs: Vec<_> = (0..10).map(|_| (ends(100, 90), 100_000)).collect();
        let (e, d) = evidence(&contigs);
        assert!(e.ln_bf_4 > 100.0 && e.ln_bf_4 > e.ln_bf_mixed, "{e:?}");
        assert_eq!(d, (4, false));
    }

    #[test]
    fn part_read_through_is_mixed_and_takes_the_majority() {
        // 10 table-11 contigs, 3 shorter table-4 ones.
        let mut contigs: Vec<_> = (0..10).map(|_| (ends(40, 12), 100_000)).collect();
        contigs.extend((0..3).map(|_| (ends(60, 56), 50_000)));
        let (e, d) = evidence(&contigs);
        assert!(e.ln_bf_mixed > e.ln_bf_4.max(0.0), "{e:?}");
        assert!((e.mixed_share_4 - 150.0 / 1150.0).abs() < 0.01, "{e:?}");
        assert_eq!(d, (11, true));
        // The other way round.
        let mut contigs: Vec<_> = (0..3).map(|_| (ends(40, 12), 50_000)).collect();
        contigs.extend((0..10).map(|_| (ends(60, 56), 100_000)));
        let (e, d) = evidence(&contigs);
        assert!((e.mixed_share_4 - 1000.0 / 1150.0).abs() < 0.01, "{e:?}");
        assert_eq!(d, (4, true));
        // Contigs with few TGA ends that all continue, as happens by chance:
        // not enough for the mixed model.
        let mut contigs: Vec<_> = (0..200).map(|_| (ends(8, 2), 10_000)).collect();
        contigs.extend((0..3).map(|_| (ends(2, 2), 10_000)));
        assert_eq!(evidence(&contigs).1, (11, false));
    }

    /// A forward gene from `ATG`, `body` codons, then the stop and `after`.
    fn gene_at(seq: &mut Vec<u8>, body: &str, stop: &str, after: &str) -> Gene {
        let left = seq.len();
        seq.extend_from_slice(b"ATG");
        seq.extend_from_slice(body.as_bytes());
        seq.extend_from_slice(stop.as_bytes());
        let right = seq.len();
        seq.extend_from_slice(after.as_bytes());
        Gene { strand: Strand::Forward, left, right, partial_5p: false, partial_3p: false, start_codon: None }
    }

    #[test]
    fn coding_continues_past_a_cut_gene() {
        // Enough genes that the coding counts outweigh their pseudocounts;
        // a TGG in every repeat of the body.
        let body = "GCCAAATGGGAT".repeat(30);
        let mut seq = b"TTAATTAATTAA".to_vec();
        let mut genes = Vec::new();
        for _ in 0..40 {
            // Cut at a TGA: the same coding sequence goes on.
            genes.push(gene_at(&mut seq, &body, "TGA", &format!("{body}TAA")));
            // Ended at TAA: non-coding repeats after it.
            genes.push(gene_at(&mut seq, &body, "TAA", &"TTATTT".repeat(20)));
        }
        seq.extend_from_slice(b"TAATTAATTAA");
        let r = readthrough(&[&seq], std::slice::from_ref(&genes));
        assert_eq!(r.reassigned, vec![ends(40, 40)]);
        assert_eq!(r.stop, ends(40, 0));
        assert_eq!(r.sense, ends(80 * 30, 80 * 30));
        // Reverse strand: the same, reverse-complemented.
        let rc = reverse_complement(&seq);
        let n = seq.len();
        let flip = |g: &Gene| Gene { strand: Strand::Reverse, left: n - g.right, right: n - g.left, ..g.clone() };
        let r_rc = readthrough(&[&rc], &[genes.iter().rev().map(flip).collect()]);
        assert_eq!(r_rc, r);
        // Two contigs: each its own TGA count.
        let r2 = readthrough(&[&seq, &rc], &[genes.clone(), genes.iter().map(flip).collect()]);
        assert_eq!(r2.reassigned, vec![ends(40, 40); 2]);
        // A stop at the contig edge gives no evidence.
        let mut edge = Vec::new();
        let g = gene_at(&mut edge, &body, "TGA", "");
        assert_eq!(readthrough(&[&edge], &[vec![g]]).reassigned, vec![ends(0, 0)]);
    }
}
