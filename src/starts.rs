//! Start-codon priors (model history, Phase 3, step 2): ATG/GTG/TTG weights learned
//! per genome.
//!
//! The weight of a start codon type comes from a log ratio: how often genes
//! use it, against how often it is among the other candidate starts of those
//! genes' ORFs (the ones not chosen),
//! `ln P(type | chosen start) - ln Q(type | candidate start not chosen)`. So
//! a codon type that genes pick more often than chance (ATG, in most genomes)
//! gets a positive log ratio and one they avoid a negative one; with no
//! preference all are zero. This is the naive-Bayes likelihood ratio of a
//! start against a non-start. Counting the chosen starts among the candidates
//! too, as at first, mixes the two distributions and so shrinks every ratio
//! towards zero (by about 8% in *M. tuberculosis*).
//!
//! **Balanced alternatives:** as in the [start context](crate::context), `Q`
//! is the mean of two distributions, one from the rival starts *upstream* of
//! the chosen start and one from those *downstream* of it (inside the gene,
//! where codon frequencies reflect interior amino acids rather than upstream
//! non-coding sequence): `Q = ½ P(type | upstream) + ½ P(type | downstream)`.
//!
//! The weights are **centred**, like the [start context](crate::context): the
//! mean log ratio of the training genes' starts is subtracted, so a typical
//! real start scores zero, and that is what is added to a gene's coding
//! score. This changes nothing in the choice between the starts of one ORF,
//! but in most genomes ATG's log ratio is positive and most genes start with
//! it, so uncentred weights add a bonus to nearly every candidate gene, and
//! spurious genes with it (centring raised 3′ precision by 0.3–3.6 points
//! on the benchmark genomes, and lowered sensitivity by at most 0.5).
//! 5'-partial genes (no start codon) have weight zero.

use crate::code::StartCodon;
use crate::orfs::Orf;

/// Index of a start codon type in per-type arrays: ATG, GTG, TTG.
pub(crate) fn index(c: StartCodon) -> usize {
    match c {
        StartCodon::Atg => 0,
        StartCodon::Gtg => 1,
        StartCodon::Ttg => 2,
    }
}

/// Counts for training a [`StartPrior`].
#[derive(Clone, Debug, Default)]
pub struct StartCounts {
    chosen: [u64; 3],
    /// Other candidate starts upstream of the chosen start.
    upstream: [u64; 3],
    /// Other candidate starts downstream of the chosen start.
    downstream: [u64; 3],
}

impl StartCounts {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one training gene: the start codon at `chosen` (strand
    /// coordinates; one of the ORF's starts), and the other starts of its ORF
    /// that give a gene at least `min_len` bp long (the candidates it was
    /// chosen over), split into upstream and downstream rivals. A gene
    /// without a start codon (`None`, 5' partial) is not counted.
    ///
    /// # Panics
    ///
    /// If `chosen` is not one of the ORF's starts.
    pub fn add(&mut self, orf: &Orf, chosen: Option<usize>, min_len: usize) {
        let Some(chosen) = chosen else { return };
        let codon = orf.starts.iter().find(|s| s.pos == chosen).expect("chosen start is not a start of the ORF").codon;
        self.chosen[index(codon)] += 1;
        for s in orf.starts.iter().filter(|s| s.pos != chosen && orf.end - s.pos >= min_len) {
            let side = if s.pos < chosen { &mut self.upstream } else { &mut self.downstream };
            side[index(s.codon)] += 1;
        }
    }

    /// Genes counted so far.
    pub fn n_chosen(&self) -> u64 {
        self.chosen.iter().sum()
    }

    /// Raw chosen, upstream-rival and downstream-rival counts `[ATG, GTG, TTG]`.
    pub fn raw(&self) -> ([u64; 3], [u64; 3], [u64; 3]) {
        (self.chosen, self.upstream, self.downstream)
    }

    /// Construct from raw sufficient statistics (for model import and pooling).
    pub fn from_raw(chosen: [u64; 3], upstream: [u64; 3], downstream: [u64; 3]) -> Self {
        StartCounts { chosen, upstream, downstream }
    }

    /// Add `other`'s counts into `self`.
    pub fn merge(&mut self, other: &Self) {
        for i in 0..3 {
            self.chosen[i] += other.chosen[i];
            self.upstream[i] += other.upstream[i];
            self.downstream[i] += other.downstream[i];
        }
    }

    /// Scale all counts by `factor` (rounded to u64).
    pub fn scaled(&self, factor: f64) -> Self {
        let sc = |x: u64| (x as f64 * factor).round() as u64;
        StartCounts { chosen: self.chosen.map(sc), upstream: self.upstream.map(sc), downstream: self.downstream.map(sc) }
    }

    /// The prior, with a pseudocount of one for every codon type in both
    /// distributions, centred on the mean log ratio of the chosen starts.
    pub fn prior(&self) -> StartPrior {
        self.prior_centred_on(self)
    }

    /// The prior learned from these counts, but centred on the mean log
    /// ratio of the starts chosen in `centre` (for weights learned from a
    /// subset of the genes, centred on all of them).
    pub fn prior_centred_on(&self, centre: &StartCounts) -> StartPrior {
        let tc = self.n_chosen() as f64 + 3.0;
        let tu = self.upstream.iter().sum::<u64>() as f64 + 3.0;
        let td = self.downstream.iter().sum::<u64>() as f64 + 3.0;
        let mut w = [0.0; 3];
        for (i, w) in w.iter_mut().enumerate() {
            let q = 0.5 * (self.upstream[i] as f64 + 1.0) / tu + 0.5 * (self.downstream[i] as f64 + 1.0) / td;
            *w = ((self.chosen[i] as f64 + 1.0) / tc).ln() - q.ln();
        }
        let n = centre.n_chosen();
        let offset = if n == 0 { 0.0 } else { (0..3).map(|i| centre.chosen[i] as f64 * w[i]).sum::<f64>() / n as f64 };
        StartPrior { w, offset }
    }
}

/// Per-start-codon log ratios, and the offset that centres them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StartPrior {
    w: [f64; 3],
    offset: f64,
}

impl StartPrior {
    /// All weights zero: no preference.
    pub fn flat() -> Self {
        Self::default()
    }

    /// Given log ratios, uncentred (for tests).
    #[cfg(test)]
    pub(crate) fn with_weights(w: [f64; 3]) -> Self {
        Self { w, offset: 0.0 }
    }

    /// The weight of a start codon (its centred log ratio); zero for none (a
    /// 5'-partial gene).
    pub fn weight(&self, codon: Option<StartCodon>) -> f64 {
        codon.map_or(0.0, |c| self.w[index(c)] - self.offset)
    }

    /// The uncentred log ratio of a start codon; zero for none (a 5'-partial
    /// gene).
    pub fn uncentred_weight(&self, codon: Option<StartCodon>) -> f64 {
        codon.map_or(0.0, |c| self.w[index(c)])
    }

    /// The log ratios, uncentred, in the order ATG, GTG, TTG (for
    /// diagnostics: the weights differ from them by a constant).
    pub fn weights(&self) -> [f64; 3] {
        self.w
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orfs::{Start, Strand};
    use StartCodon::*;

    fn orf(starts: &[(usize, StartCodon)], end: usize) -> Orf {
        Orf {
            strand: Strand::Forward,
            begin: 0,
            end,
            open_5p: false,
            open_3p: false,
            starts: starts.iter().map(|&(pos, codon)| Start { pos, codon }).collect(),
        }
    }

    #[test]
    fn flat_and_untrained() {
        assert_eq!(StartPrior::flat().weight(Some(Atg)), 0.0);
        assert_eq!(StartPrior::flat().weight(None), 0.0);
        // No data: both distributions uniform, all weights zero.
        let p = StartCounts::new().prior();
        for c in [Atg, Gtg, Ttg] {
            assert!(p.weight(Some(c)).abs() < 1e-12);
        }
    }

    #[test]
    fn learns_log_ratios() {
        let mut c = StartCounts::new();
        // Candidates: TTG at 0, GTG at 30, ATG at 60, TTG at 285 (too close
        // to the stop at min_len 90, so not a candidate). Chosen: the ATG
        // twice, the GTG once.
        let o = orf(&[(0, Ttg), (30, Gtg), (60, Atg), (285, Ttg)], 300);
        c.add(&o, Some(60), 90);
        c.add(&o, Some(60), 90);
        c.add(&o, Some(30), 90);
        // Partial genes are not counted.
        c.add(&o, None, 90);
        assert_eq!(c.n_chosen(), 3);
        let p = c.prior();
        // chosen: ATG 2, GTG 1, TTG 0 (+1 each, total 6).
        // upstream rivals: for chosen 60 (twice): TTG, GTG; for chosen 30 (once): TTG
        //   -> ATG 0, GTG 2, TTG 3 (+1 each, total 8).
        // downstream rivals: for chosen 60: none; for chosen 30: ATG
        //   -> ATG 1, GTG 0, TTG 0 (+1 each, total 4).
        let q = |u: f64, d: f64| 0.5 * (u + 1.0) / 8.0 + 0.5 * (d + 1.0) / 4.0;
        let ratios = [
            (3.0f64 / 6.0).ln() - q(0.0, 1.0).ln(),
            (2.0f64 / 6.0).ln() - q(2.0, 0.0).ln(),
            (1.0f64 / 6.0).ln() - q(3.0, 0.0).ln(),
        ];
        for (got, exp) in p.weights().into_iter().zip(ratios) {
            assert!((got - exp).abs() < 1e-12, "{got} vs {exp}");
        }
        // Centred on the chosen starts' mean log ratio (two ATG, one GTG).
        let offset = (2.0 * ratios[0] + ratios[1]) / 3.0;
        for (c, r) in [Atg, Gtg, Ttg].into_iter().zip(ratios) {
            assert!((p.weight(Some(c)) - (r - offset)).abs() < 1e-12);
        }
        assert!(p.weight(Some(Atg)) > 0.0 && p.weight(Some(Gtg)) < 0.0 && p.weight(Some(Ttg)) < p.weight(Some(Gtg)));
        assert_eq!(p.weight(None), 0.0);
        // The chosen starts' weights average to zero.
        let mean = (2.0 * p.weight(Some(Atg)) + p.weight(Some(Gtg))) / 3.0;
        assert!(mean.abs() < 1e-12);
    }

    #[test]
    fn centred_on_other_counts() {
        let o = orf(&[(0, Ttg), (30, Gtg), (60, Atg)], 300);
        let mut some = StartCounts::new();
        some.add(&o, Some(60), 90);
        some.add(&o, Some(30), 90);
        let mut all = some.clone();
        all.add(&o, Some(0), 90);
        all.add(&o, Some(0), 90);
        // The same log ratios, centred on the other counts' chosen starts:
        // ATG, GTG and two TTG.
        let p = some.prior_centred_on(&all);
        assert_eq!(p.weights(), some.prior().weights());
        let w = p.weights();
        let offset = (w[0] + w[1] + 2.0 * w[2]) / 4.0;
        for (c, r) in [Atg, Gtg, Ttg].into_iter().zip(w) {
            assert!((p.weight(Some(c)) - (r - offset)).abs() < 1e-12);
        }
        assert_eq!(some.prior_centred_on(&some), some.prior());
    }

    #[test]
    fn upstream_and_downstream_rivals_weigh_the_same() {
        // One upstream rival (GTG) and nine downstream rivals (TTG) for an
        // ATG start: balanced, each side contributes half to Q.
        let mut starts = vec![Start { pos: 0, codon: Gtg }, Start { pos: 30, codon: Atg }];
        for i in 0..9 {
            starts.push(Start { pos: 60 + 3 * i, codon: Ttg });
        }
        let o = orf(&starts.iter().map(|s| (s.pos, s.codon)).collect::<Vec<_>>(), 300);
        let mut c = StartCounts::new();
        c.add(&o, Some(30), 90);
        let p = c.prior();
        // upstream: ATG 0, GTG 1, TTG 0 (+1 each -> /4); downstream: ATG 0, GTG 0, TTG 9 (+1 each -> /12).
        let q_gtg: f64 = 0.5 * (2.0 / 4.0) + 0.5 * (1.0 / 12.0);
        let q_ttg: f64 = 0.5 * (1.0 / 4.0) + 0.5 * (10.0 / 12.0);
        let w = p.weights();
        assert!((w[1] - ((1.0f64 / 4.0).ln() - q_gtg.ln())).abs() < 1e-12);
        assert!((w[2] - ((1.0f64 / 4.0).ln() - q_ttg.ln())).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "not a start of the ORF")]
    fn chosen_must_be_a_start() {
        StartCounts::new().add(&orf(&[(0, Atg)], 300), Some(3), 90);
    }
}
