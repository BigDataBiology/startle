//! Start-codon priors (roadmap Phase 3, step 2): ATG/GTG/TTG weights learned
//! per genome.
//!
//! The weight of a start codon type is a log ratio: how often genes use it,
//! against how often it is among the candidate starts of those genes' ORFs,
//! `ln P(type | chosen start) - ln P(type | candidate start)`. So a codon
//! type that genes pick more often than chance (ATG, in most genomes) gets a
//! positive weight and one they avoid a negative one; with no preference all
//! weights are zero. A gene's start weight is added to its coding score.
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
    available: [u64; 3],
}

impl StartCounts {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one training gene: its start codon `chosen`, and the start
    /// codons of its ORF that give a gene at least `min_len` bp long (the
    /// candidates it was chosen from). A gene without a start codon (5'
    /// partial) is not counted.
    pub fn add(&mut self, orf: &Orf, chosen: Option<StartCodon>, min_len: usize) {
        let Some(chosen) = chosen else { return };
        self.chosen[index(chosen)] += 1;
        for s in orf.starts.iter().filter(|s| orf.end - s.pos >= min_len) {
            self.available[index(s.codon)] += 1;
        }
    }

    /// Genes counted so far.
    pub fn n_chosen(&self) -> u64 {
        self.chosen.iter().sum()
    }

    /// The prior, with a pseudocount of one for every codon type in both
    /// distributions.
    pub fn prior(&self) -> StartPrior {
        let tc = self.n_chosen() as f64 + 3.0;
        let ta = self.available.iter().sum::<u64>() as f64 + 3.0;
        let mut w = [0.0; 3];
        for (i, w) in w.iter_mut().enumerate() {
            *w = ((self.chosen[i] as f64 + 1.0) / tc).ln() - ((self.available[i] as f64 + 1.0) / ta).ln();
        }
        StartPrior { w }
    }
}

/// Per-start-codon weights (log ratios).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StartPrior {
    w: [f64; 3],
}

impl StartPrior {
    /// All weights zero: no preference.
    pub fn flat() -> Self {
        Self::default()
    }

    /// The weight of a start codon; zero for none (a 5'-partial gene).
    pub fn weight(&self, codon: Option<StartCodon>) -> f64 {
        codon.map_or(0.0, |c| self.w[index(c)])
    }

    /// All weights, in the order ATG, GTG, TTG.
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
        // to the stop at min_len 90, so not a candidate). Chosen: ATG.
        let o = orf(&[(0, Ttg), (30, Gtg), (60, Atg), (285, Ttg)], 300);
        c.add(&o, Some(Atg), 90);
        c.add(&o, Some(Atg), 90);
        c.add(&o, Some(Gtg), 90);
        // Partial genes are not counted.
        c.add(&o, None, 90);
        assert_eq!(c.n_chosen(), 3);
        let p = c.prior();
        // chosen: ATG 2, GTG 1, TTG 0 (+1 each, total 6);
        // available: 3 of each (+1 each, total 12).
        let expect = |chosen: f64| (chosen / 6.0).ln() - (4.0f64 / 12.0).ln();
        assert!((p.weight(Some(Atg)) - expect(3.0)).abs() < 1e-12);
        assert!((p.weight(Some(Gtg)) - expect(2.0)).abs() < 1e-12);
        assert!((p.weight(Some(Ttg)) - expect(1.0)).abs() < 1e-12);
        assert!(p.weight(Some(Atg)) > 0.0 && p.weight(Some(Ttg)) < 0.0);
    }
}
