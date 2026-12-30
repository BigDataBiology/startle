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
//!   stretch to the gene's own stop: how a TGA read as Trp behaves. (Not to
//!   the next TAA or TAG: in a table-11 genome, above all a GC-rich one where
//!   most genes end in TGA, that runs past the gene's end into non-coding
//!   sequence.)
//!
//! The rates vary from contig to contig more than counting noise allows
//! (contaminants, short contigs), so each control is counted per contig.
//! A contig's rate has the uniform prior plus `κ` pseudo-observations at
//! the genome's pooled rate, `Beta(1 + κ r, 1 + κ (1 - r))`: `κ` is how much
//! a contig's rate follows the genome's (at the control's count, the pooled
//! posterior; at 0, every contig on its own). Its posterior, on a grid, comes
//! from the contigs' counts, under a uniform prior on `2 / (2 + κ)`. A
//! contig's TGA ends are a beta-binomial draw from that Beta updated by the
//! contig's own control counts, `κ` integrated out: so a short contig
//! follows the genome, a long one its own controls, and a genome of one
//! contig (whose counts cannot show a spread) its pooled counts. Three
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
use crate::orfs::{self, Strand, Topology};
use crate::output::gene_dna;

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

/// The outcomes of a table-11 call, per contig.
#[derive(Clone, Debug, PartialEq)]
pub struct Readthrough {
    /// After genes ending in a stop of both tables (TAA, TAG).
    pub stop: Vec<Ends>,
    /// After internal TGG codons of the genes.
    pub sense: Vec<Ends>,
    /// After genes ending in a stop of table 11 only (TGA).
    pub reassigned: Vec<Ends>,
}

/// The sum over contigs.
pub fn total(per_contig: &[Ends]) -> Ends {
    per_contig.iter().fold(Ends::default(), |a, e| Ends { n: a.n + e.n, continues: a.continues + e.continues })
}

/// Encoded contig strands. Circles append their first 5 bases so every
/// position has a codon and hexamer.
struct Strands {
    enc: [Encoded; 2],
    circle: Option<usize>,
}

impl Strands {
    fn new(seq: &[u8], topology: Topology) -> Self {
        let circle = topology.circle(seq);
        let encode = |s: &[u8]| match circle {
            Some(n) => Encoded::new(&orfs::unroll(s, n + 5)),
            None => Encoded::new(s),
        };
        let forward = encode(seq);
        let reverse = match circle {
            Some(_) => encode(&orfs::reverse_complement(seq)),
            None => forward.reverse_complement(),
        };
        Self { enc: [forward, reverse], circle }
    }

    /// The gene's span on its strand, 0-based half-open, including the stop
    /// codon. Runs past the end of a circle if it crosses the origin.
    fn span(&self, g: &Gene) -> (usize, usize) {
        let n = self.circle.unwrap_or(self.enc[0].len());
        match g.strand {
            Strand::Forward => (g.left, g.right),
            Strand::Reverse if g.right > n => (2 * n - g.right, 2 * n - g.left),
            Strand::Reverse => (n - g.right, n - g.left),
        }
    }

    /// The codon at `i`, on any lap of a circle.
    fn codon(&self, strand: Strand, i: usize) -> Option<usize> {
        self.enc[usize::from(strand == Strand::Reverse)].codon(self.circle.map_or(i, |n| i % n))
    }

    /// Latest end of a stretch from `from` (contig end, or one full lap on a circle).
    fn end(&self, from: usize) -> usize {
        self.circle.map_or(self.enc[0].len(), |n| from + n)
    }
}

/// Score `genes`, a table-11 call (per contig, on `seqs`).
pub fn readthrough(seqs: &[&[u8]], genes: &[Vec<Gene>], topology: Topology) -> Readthrough {
    let t11 = GeneticCode::new(11).expect("table 11");
    let t4 = GeneticCode::new(4).expect("table 4");
    let tgg = codon_index(b"TGG", 0).expect("a codon");
    let contigs: Vec<Strands> = seqs.iter().map(|s| Strands::new(s, topology)).collect();
    // The coding model: the call's complete genes against all six frames.
    let mut counts = HexamerCounts::new();
    for c in &contigs {
        match c.circle {
            Some(n) => counts.add_background_circle(&c.enc[0], n),
            None => counts.add_background_both_strands(&c.enc[0]),
        }
    }
    for ((c, gs), s) in contigs.iter().zip(genes).zip(seqs) {
        for g in gs.iter().filter(|g| !g.partial_5p && !g.partial_3p) {
            if g.right > s.len() {
                counts.add_coding(&gene_dna(s, g), 0, g.len() - 3);
            } else {
                let (a, b) = c.span(g);
                counts.add_coding_encoded(&c.enc[usize::from(g.strand == Strand::Reverse)], a, b - 3);
            }
        }
    }
    let model = counts.model();
    let stretch = Stretch { model: &model, t11: &t11, t4: &t4 };
    let none = vec![Ends::default(); seqs.len()];
    let mut out = Readthrough { stop: none.clone(), sense: none.clone(), reassigned: none };
    for (ci, (c, gs)) in contigs.iter().zip(genes).enumerate() {
        for g in gs {
            let (a, b) = c.span(g);
            let codon = |i| c.codon(g.strand, i);
            let body_end = if g.partial_3p { b - (b - a) % 3 } else { b - 3 };
            for i in (a..body_end).step_by(3) {
                if codon(i) == Some(tgg)
                    && let Some(yes) = stretch.continues(codon, i + 3, body_end)
                {
                    out.sense[ci].add(yes);
                }
            }
            if g.partial_3p {
                continue;
            }
            let Some(stop) = codon(b - 3) else { continue };
            if !t11.is_stop(stop) {
                continue;
            }
            if let Some(yes) = stretch.continues(codon, b, c.end(b)) {
                if t4.is_stop(stop) { out.stop[ci].add(yes) } else { out.reassigned[ci].add(yes) }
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
    /// Whether coding continues from `from` (on the strand of `codon`): the coding
    /// LLR of the codons up to the next stop of both tables, or up to `to`,
    /// is positive. Codons that are stops in table 11 only are skipped,
    /// breaking the chain. None if `to`, an edge or a gap comes before any
    /// codon is scored: no evidence.
    fn continues(&self, codon: impl Fn(usize) -> Option<usize>, from: usize, to: usize) -> Option<bool> {
        let (mut llr, mut prev, mut scored) = (0.0, None::<usize>, 0);
        let mut i = from;
        while i + 3 <= to {
            match codon(i) {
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

/// The comparison of the three models.
#[derive(Clone, Debug, PartialEq)]
pub struct Evidence {
    /// `ln` Bayes factor, table 4 against table 11.
    pub ln_bf_4: f64,
    /// `ln` Bayes factor, mixed against table 11.
    pub ln_bf_mixed: f64,
    /// Under the mixed model, the posterior expected share of the genome's
    /// bases on table-4 contigs.
    pub mixed_share_4: f64,
    /// The TAA/TAG control's rate across contigs.
    pub stop: Spread,
    /// The TGG control's rate across contigs.
    pub sense: Spread,
}

/// A control's rate across contigs: `Beta(1 + κ r, 1 + κ (1 - r))`, the
/// uniform prior plus `κ` pseudo-observations at the genome's rate `r`,
/// with the posterior of `κ` over a grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Spread {
    /// The pooled rate (1/2 without counts).
    pub rate: f64,
    /// Points of the grid over `κ`, and their log posterior weights
    /// (normalized).
    pub kappa: Vec<f64>,
    pub ln_w: Vec<f64>,
}

impl Spread {
    /// The posterior median of `κ` (the grid point where the cumulative
    /// weight reaches one half).
    pub fn median_kappa(&self) -> f64 {
        let mut cum = 0.0;
        for (k, w) in self.kappa.iter().zip(&self.ln_w) {
            cum += w.exp();
            if cum >= 0.5 {
                return *k;
            }
        }
        *self.kappa.last().expect("a grid")
    }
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
        let r = &self.readthrough;
        let (t, s, w) = (total(&r.reassigned), total(&r.stop), total(&r.sense));
        let e = &self.evidence;
        format!(
            "tga_continues={}/{} taa_tag_continues={}/{} tgg_continues={}/{} ln_bf_4={:.2} ln_bf_mixed={:.2} mixed_share_4={:.3} taa_tag_kappa={:.1} tgg_kappa={:.1}",
            t.continues, t.n, s.continues, s.n, w.continues, w.n, e.ln_bf_4, e.ln_bf_mixed, e.mixed_share_4, e.stop.median_kappa(), e.sense.median_kappa()
        )
    }
}

/// Choose between tables 11 and 4 from `genes`, a table-11 call (per contig,
/// on `seqs`).
pub fn choose_11_or_4(seqs: &[&[u8]], genes: &[Vec<Gene>], topology: Topology) -> Choice {
    let readthrough = readthrough(seqs, genes, topology);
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

/// `ln Γ(x)` for `x > 0`: shifted to `x ≥ 10` by `Γ(x + 1) = x Γ(x)`, then
/// Stirling's series (error below 1e-12).
pub(crate) fn ln_gamma(mut x: f64) -> f64 {
    let mut shift = 0.0;
    while x < 10.0 {
        shift -= x.ln();
        x += 1.0;
    }
    let x2 = x * x;
    (x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln()
        + (1.0 / 12.0 - (1.0 / 360.0 - (1.0 / 1260.0 - 1.0 / (1680.0 * x2)) / x2) / x2) / x
        + shift
}

/// `ln B(a, b)`.
fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

/// `ln` of the beta-binomial probability of `e` (without the binomial
/// coefficient, the same in every model) under `Beta(a, b)`.
fn ln_beta_binomial(e: Ends, a: f64, b: f64) -> f64 {
    ln_beta(e.continues as f64 + a, (e.n - e.continues) as f64 + b) - ln_beta(a, b)
}

/// The grid over `κ`: `KAPPA_GRID` points, log-spaced from 10^-3 to 10^7.
/// The prior puts about 0.05% of its mass below and 2·10^-7 above (where
/// the Beta is far narrower than counting noise, and the likelihood flat); a
/// numerical range, not a model parameter.
const KAPPA_GRID: usize = 96;
const KAPPA_LN10: (f64, f64) = (-3.0, 7.0);

/// The grid over `κ` and the log prior weight of each point: uniform on
/// `2 / (2 + κ)`, the share of a contig's prior pseudo-counts that comes
/// from the uniform prior rather than from the genome's rate, so
/// `p(ln κ) ∝ κ / (2 + κ)²` (median 2: equal weights).
fn kappa_prior() -> (Vec<f64>, Vec<f64>) {
    let (lo, hi) = (KAPPA_LN10.0 * std::f64::consts::LN_10, KAPPA_LN10.1 * std::f64::consts::LN_10);
    let kappa: Vec<f64> = (0..KAPPA_GRID).map(|i| (lo + (hi - lo) * i as f64 / (KAPPA_GRID - 1) as f64).exp()).collect();
    let ln_p: Vec<f64> = kappa.iter().map(|k| k.ln() - 2.0 * (2.0 + k).ln()).collect();
    let z = ln_p.iter().copied().fold(f64::NEG_INFINITY, log_sum_exp2);
    (kappa, ln_p.iter().map(|p| p - z).collect())
}

/// The Beta of a contig's rate given `κ`, updated by its counts `own`.
fn contig_beta(rate: f64, kappa: f64, own: Ends) -> (f64, f64) {
    (1.0 + kappa * rate + own.continues as f64, 1.0 + kappa * (1.0 - rate) + (own.n - own.continues) as f64)
}

/// A control's spread across contigs: the pooled rate, and the posterior of
/// `κ` from the contigs' counts, each a beta-binomial draw. `κ` = the
/// control's count gives the pooled posterior; `κ` = 0, contigs on their
/// own, each with a uniform prior. With one contig, or counts too few to
/// show a spread, the posterior stays broad, and the contigs' own counts
/// carry the evidence (see [`compare`]).
pub fn spread(per_contig: &[Ends]) -> Spread {
    let t = total(per_contig);
    let rate = if t.n == 0 { 0.5 } else { t.continues as f64 / t.n as f64 };
    let (kappa, prior) = kappa_prior();
    let ln_post: Vec<f64> = kappa
        .iter()
        .zip(&prior)
        .map(|(&k, &p)| {
            let (a, b) = contig_beta(rate, k, Ends::default());
            p + per_contig.iter().filter(|e| e.n > 0).map(|&e| ln_beta_binomial(e, a, b)).sum::<f64>()
        })
        .collect();
    let z = ln_post.iter().copied().fold(f64::NEG_INFINITY, log_sum_exp2);
    Spread { rate, kappa, ln_w: ln_post.iter().map(|p| p - z).collect() }
}

/// `ln` of the probability of a contig's TGA ends `e` if they behave like
/// a control with spread `s` of which the contig has `own`: its rate's
/// Beta updated by its own counts, `κ` integrated over its posterior.
fn ln_predictive(e: Ends, own: Ends, s: &Spread) -> f64 {
    s.kappa
        .iter()
        .zip(&s.ln_w)
        .map(|(&k, &w)| {
            let (a, b) = contig_beta(s.rate, k, own);
            w + ln_beta_binomial(e, a, b)
        })
        .fold(f64::NEG_INFINITY, log_sum_exp2)
}

/// The three models' marginal likelihoods, as Bayes factors against table
/// 11, given the outcomes and the contigs' lengths.
pub fn compare(r: &Readthrough, lens: &[usize]) -> Evidence {
    compare_with(r, lens, spread(&r.stop), spread(&r.sense))
}

/// [`compare`] with the controls' spreads given.
fn compare_with(r: &Readthrough, lens: &[usize], stop: Spread, sense: Spread) -> Evidence {
    assert_eq!(r.reassigned.len(), lens.len());
    if total(&r.reassigned).n == 0 {
        return Evidence { ln_bf_4: 0.0, ln_bf_mixed: 0.0, mixed_share_4: 0.0, stop, sense };
    }
    // Per contig with TGA ends: its log-likelihood as table 11 and as table
    // 4, and its bases; those without TGA ends only add bases (π's table).
    let contigs: Vec<(f64, f64, f64)> = (0..lens.len())
        .filter(|&i| r.reassigned[i].n > 0)
        .map(|i| {
            let e = r.reassigned[i];
            (ln_predictive(e, r.stop[i], &stop), ln_predictive(e, r.sense[i], &sense), lens[i] as f64)
        })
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
    Evidence { ln_bf_4: ln_m4 - ln_m11, ln_bf_mixed: ln_mix - ln_m11, mixed_share_4, stop, sense }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orfs::reverse_complement;

    fn ends(n: u32, continues: u32) -> Ends {
        Ends { n, continues }
    }

    /// The evidence and decision, with the controls of a typical genome on
    /// every contig: coding continues past 30% of TAA/TAG ends and 95% of
    /// TGG codons.
    fn evidence(contigs: &[(Ends, usize)]) -> (Evidence, (u8, bool)) {
        evidence_with(ends(100, 30), ends(200, 190), contigs)
    }

    /// The same control counts on every contig: no spread across contigs.
    fn evidence_with(stop: Ends, sense: Ends, contigs: &[(Ends, usize)]) -> (Evidence, (u8, bool)) {
        let r = Readthrough { stop: vec![stop; contigs.len()], sense: vec![sense; contigs.len()], reassigned: contigs.iter().map(|c| c.0).collect() };
        let lens: Vec<usize> = contigs.iter().map(|c| c.1).collect();
        let e = compare(&r, &lens);
        let d = decide(&e);
        (e, d)
    }

    /// All the posterior weight on one `κ`.
    fn point(rate: f64, kappa: f64) -> Spread {
        Spread { rate, kappa: vec![kappa], ln_w: vec![0.0] }
    }

    #[test]
    fn ln_gamma_matches_factorials() {
        for n in 1..40u32 {
            let exact: f64 = (1..n).map(|k| (k as f64).ln()).sum();
            assert!((ln_gamma(n as f64) - exact).abs() < 1e-10, "{n}");
        }
        assert!((ln_gamma(1001.0) - (1..1001).map(|k| (k as f64).ln()).sum::<f64>()).abs() < 1e-9);
        assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
        assert!((ln_gamma(1e-3) - 6.907_178_885_383_854).abs() < 1e-9);
    }

    #[test]
    fn spread_across_contigs() {
        // Contigs that agree: narrow, as counting noise.
        let s = spread(&[ends(100, 30); 10]);
        assert!(s.rate == 0.3 && s.median_kappa() > 100.0, "{}", s.median_kappa());
        // Rates of 0.1 and 0.6: variance 0.0625, that of Beta(1 + 0.35 κ,
        // 1 + 0.65 κ) at κ ≈ 1.
        let mut c = vec![ends(100, 10); 50];
        c.extend(vec![ends(100, 60); 50]);
        let k = spread(&c).median_kappa();
        assert!(k > 0.5 && k < 2.0, "{k}");
        // No counts: the prior, whose median is 2.
        let s = spread(&[ends(0, 0); 3]);
        assert_eq!(s.rate, 0.5);
        assert!((s.median_kappa() / 2.0).ln().abs() < 0.2, "{}", s.median_kappa());
        // A replicon with one stretch, in which coding continues (the
        // moment estimate took κ to 0 there, and the Bayes factors to NaN).
        let s = spread(&[ends(940, 183), ends(1, 1)]);
        assert!(s.ln_w.iter().all(|w| w.is_finite()) && s.median_kappa() > 1.0, "{s:?}");
    }

    #[test]
    fn no_tga_ends_favour_no_model() {
        let (e, d) = evidence(&[(ends(0, 0), 5000)]);
        assert_eq!((e.ln_bf_4, e.ln_bf_mixed), (0.0, 0.0));
        assert_eq!(d, (11, false));
    }

    #[test]
    fn marginals_by_hand() {
        // Controls 0/10 and 10/10 on the contig, on its own (κ = 0), one
        // TGA end that continues: as table 11
        // B(2, 11) / B(1, 11) = 1/12, as table 4 B(12, 1) / B(11, 1) = 11/12,
        // mixed ∫ π 11/12 + (1 - π) / 12 = 1/2.
        let r = Readthrough { stop: vec![ends(10, 0)], sense: vec![ends(10, 10)], reassigned: vec![ends(1, 1)] };
        let e = compare_with(&r, &[100], point(0.0, 0.0), point(1.0, 0.0));
        let d = decide(&e);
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

    #[test]
    fn spread_like_the_controls_is_not_mixed() {
        // Half the contigs continue past 20% of TAA/TAG ends, half past 80%,
        // and their TGA ends do the same: table 11, the spread allowed for.
        let contigs: Vec<_> = (0..20).map(|i| (if i % 2 == 0 { ends(40, 8) } else { ends(40, 32) }, 100_000)).collect();
        let stop = (0..20).map(|i| if i % 2 == 0 { ends(100, 20) } else { ends(100, 80) }).collect();
        let r = Readthrough { stop, sense: vec![ends(200, 190); 20], reassigned: contigs.iter().map(|c| c.0).collect() };
        let e = compare(&r, &[100_000; 20]);
        assert!(e.stop.median_kappa() < 10.0 && e.sense.median_kappa() > 1000.0, "{e:?}");
        assert_eq!(decide(&e), (11, false), "{e:?}");
        // The same TGA ends where every contig's TAA/TAG ends continue 50% of
        // the time: the contigs reading through 80% look like table 4, and
        // the bin mixed.
        let (e, (_, mixed)) = evidence_with(ends(100, 50), ends(200, 190), &contigs);
        assert!(mixed, "{e:?}");
    }

    #[test]
    fn a_replicon_with_one_stretch_is_no_evidence() {
        // P. abyssi: a chromosome and a 3.4 kb plasmid with one TAA/TAG end,
        // in which coding continues, and one TGA end.
        let r = Readthrough {
            stop: vec![ends(940, 183), ends(1, 1)],
            sense: vec![ends(6397, 6221), ends(0, 0)],
            reassigned: vec![ends(958, 229), ends(1, 0)],
        };
        let e = compare(&r, &[1_765_118, 3444]);
        assert!(e.ln_bf_4 < -1000.0 && e.ln_bf_mixed < 0.0, "{e:?}");
        assert_eq!(decide(&e), (11, false));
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
            // Ended at TGA, as in a table-11 genome: the stretches after its
            // TGG codons end there, not at the TAA after the non-coding repeats.
            genes.push(gene_at(&mut seq, &body, "TGA", &format!("{}TAA", "TTATTT".repeat(20))));
        }
        seq.extend_from_slice(b"TAATTAATTAA");
        let r = readthrough(&[&seq], std::slice::from_ref(&genes), Topology::Linear);
        assert_eq!(r.reassigned, vec![ends(80, 40)]);
        assert_eq!(r.stop, vec![ends(40, 0)]);
        assert_eq!(r.sense, vec![ends(120 * 30, 120 * 30)]);
        // Reverse strand: the same, reverse-complemented.
        let rc = reverse_complement(&seq);
        let n = seq.len();
        let flip = |g: &Gene| Gene { strand: Strand::Reverse, left: n - g.right, right: n - g.left, ..g.clone() };
        let r_rc = readthrough(&[&rc], &[genes.iter().rev().map(flip).collect()], Topology::Linear);
        assert_eq!(r_rc, r);
        // Two contigs: each its own TGA count.
        let r2 = readthrough(&[&seq, &rc], &[genes.clone(), genes.iter().map(flip).collect()], Topology::Linear);
        assert_eq!(r2.reassigned, vec![ends(80, 40); 2]);
        assert_eq!(r2.sense, vec![ends(120 * 30, 120 * 30); 2]);
        // A stop at the contig edge gives no evidence.
        let mut edge = Vec::new();
        let g = gene_at(&mut edge, &body, "TGA", "");
        assert_eq!(readthrough(&[&edge], &[vec![g]], Topology::Linear).reassigned, vec![ends(0, 0)]);
    }

    #[test]
    fn a_circle_is_read_across_its_end() {
        let body = "GCCAAATGGGAT".repeat(30);
        let mut seq = b"TTAATTAATTAA".to_vec();
        let mut genes = Vec::new();
        for _ in 0..12 {
            genes.push(gene_at(&mut seq, &body, "TGA", &format!("{body}TAA")));
            genes.push(gene_at(&mut seq, &body, "TAA", &"TTATTT".repeat(20)));
        }
        let n = seq.len();
        let place = |turn: usize, flip: bool| {
            let turned = [&seq[turn..], &seq[..turn]].concat();
            let genes: Vec<Gene> = genes
                .iter()
                .map(|g| {
                    let left = (g.left + n - turn) % n;
                    let left = if flip { (2 * n - left - g.len()) % n } else { left };
                    let strand = if flip { Strand::Reverse } else { Strand::Forward };
                    Gene { strand, left, right: left + g.len(), ..g.clone() }
                })
                .collect();
            readthrough(&[&if flip { reverse_complement(&turned) } else { turned }], &[genes], Topology::Circular)
        };
        let whole = place(0, false);
        assert_eq!((whole.reassigned[0], whole.stop[0].n), (ends(12, 12), 12));
        // Cut in a gene, at its stop, and in the stretch after it.
        for turn in [genes[0].left + 100, genes[0].right - 2, genes[0].right + 50, n - 1] {
            assert_eq!(place(turn, false), whole, "turned by {turn}");
            assert_eq!(place(turn, true), whole, "turned by {turn}, other strand");
        }
    }
}
