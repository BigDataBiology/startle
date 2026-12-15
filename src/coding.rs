//! Coding potential (roadmap Phase 3, step 1): an in-frame hexamer
//! (dicodon) log-likelihood ratio, coding against background.
//!
//! The coding model is the frequency of each hexamer at codon-aligned
//! positions of training genes; the background model is the frequency of
//! each hexamer at every position of both strands of the genome, i.e. all
//! six frames, coding or not (as Prodigal's). A stretch of a gene scores the
//! sum, over its codon-aligned hexamers, of `ln P_coding(h) - ln
//! P_background(h)`: positive for typical coding sequence, negative for
//! non-coding sequence and for shadow frames of real genes.

use crate::code::codon_index;

/// Number of hexamers: two codons, 64 × 64.
pub const N_HEXAMERS: usize = 4096;

/// Index (0..4096) of the hexamer at `seq[i..i + 6]`, or None if it contains a
/// base other than A/C/G/T. Panics if fewer than six bases remain.
#[inline]
pub fn hexamer_index(seq: &[u8], i: usize) -> Option<usize> {
    Some((codon_index(seq, i)? << 6) | codon_index(seq, i + 3)?)
}

/// Hexamer counts for training a [`CodingModel`].
#[derive(Clone, Debug)]
pub struct HexamerCounts {
    coding: Vec<u64>,
    background: Vec<u64>,
}

impl Default for HexamerCounts {
    fn default() -> Self {
        Self::new()
    }
}

impl HexamerCounts {
    pub fn new() -> Self {
        HexamerCounts { coding: vec![0; N_HEXAMERS], background: vec![0; N_HEXAMERS] }
    }

    /// Count every hexamer of `seq` (all frames) as background. Call it on
    /// both strands.
    pub fn add_background(&mut self, seq: &[u8]) {
        for i in 0..seq.len().saturating_sub(5) {
            if let Some(h) = hexamer_index(seq, i) {
                self.background[h] += 1;
            }
        }
    }

    /// Count the codon-aligned hexamers of a gene body `seq[begin..body_end]`
    /// (strand coordinates, without the stop codon) as coding.
    pub fn add_coding(&mut self, seq: &[u8], begin: usize, body_end: usize) {
        let mut i = begin;
        while i + 6 <= body_end {
            if let Some(h) = hexamer_index(seq, i) {
                self.coding[h] += 1;
            }
            i += 3;
        }
    }

    /// Hexamers counted as coding so far.
    pub fn n_coding(&self) -> u64 {
        self.coding.iter().sum()
    }

    /// The model, with a pseudocount of one for every hexamer in both
    /// distributions.
    pub fn model(&self) -> CodingModel {
        let tc = self.n_coding() as f64 + N_HEXAMERS as f64;
        let tb = self.background.iter().sum::<u64>() as f64 + N_HEXAMERS as f64;
        let llr = self
            .coding
            .iter()
            .zip(&self.background)
            .map(|(&c, &b)| ((c as f64 + 1.0) / tc).ln() - ((b as f64 + 1.0) / tb).ln())
            .collect();
        CodingModel { llr }
    }
}

/// Per-hexamer log-likelihood ratios, coding against background.
#[derive(Clone, Debug)]
pub struct CodingModel {
    llr: Vec<f64>,
}

impl CodingModel {
    /// A model with the given ratios (for tests and experiments).
    pub fn from_llr(llr: Vec<f64>) -> Self {
        assert_eq!(llr.len(), N_HEXAMERS);
        CodingModel { llr }
    }

    /// The ratio of hexamer `h` (see [`hexamer_index`]).
    pub fn llr(&self, h: usize) -> f64 {
        self.llr[h]
    }

    /// Coding scores of the genes ending at `body_end` and starting at each
    /// codon of `[begin, body_end)`: element `k` is the sum of the ratios of
    /// the codon-aligned hexamers at `begin + 3k`, `begin + 3k + 3`, … that end
    /// by `body_end`. Hexamers with an ambiguous base score zero. Has
    /// `(body_end - begin) / 3 + 1` elements, the last (an empty gene) zero.
    /// `body_end - begin` must be a multiple of 3.
    pub fn suffix_scores(&self, seq: &[u8], begin: usize, body_end: usize) -> Vec<f64> {
        debug_assert_eq!((body_end - begin) % 3, 0);
        let n = (body_end - begin) / 3;
        let mut out = vec![0.0; n + 1];
        for k in (0..n).rev() {
            let i = begin + 3 * k;
            let s = if i + 6 <= body_end { hexamer_index(seq, i).map_or(0.0, |h| self.llr[h]) } else { 0.0 };
            out[k] = out[k + 1] + s;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hexamer_indices() {
        assert_eq!(hexamer_index(b"AAAAAA", 0), Some(0));
        assert_eq!(hexamer_index(b"AAAAAC", 0), Some(1));
        assert_eq!(hexamer_index(b"CAAAAA", 0), Some(1 << 10));
        assert_eq!(hexamer_index(b"TTTTTT", 0), Some(4095));
        assert_eq!(hexamer_index(b"AAANAA", 0), None);
    }

    #[test]
    fn counting_and_llr() {
        let mut c = HexamerCounts::new();
        c.add_background(b"AAAAAAAA");
        // Three hexamers in all frames, all AAAAAA.
        assert_eq!(c.background[0], 3);
        // Gene body of 4 codons: hexamers at 0, 3 and 6.
        c.add_coding(b"ATGAAACCCGGGTAA", 0, 12);
        assert_eq!(c.n_coding(), 3);
        for h in [b"ATGAAA", b"AAACCC", b"CCCGGG"] {
            assert_eq!(c.coding[hexamer_index(h, 0).unwrap()], 1);
        }
        let m = c.model();
        let tc: f64 = 3.0 + 4096.0;
        let tb: f64 = 3.0 + 4096.0;
        let h = hexamer_index(b"ATGAAA", 0).unwrap();
        assert!((m.llr(h) - ((2.0 / tc).ln() - (1.0 / tb).ln())).abs() < 1e-12);
        assert!((m.llr(0) - ((1.0 / tc).ln() - (4.0 / tb).ln())).abs() < 1e-12);
    }

    #[test]
    fn suffix_scores_sum_codon_aligned_hexamers() {
        // llr(h) = 1 for hexamers starting with A, else 0: easy to sum by hand.
        let llr = (0..N_HEXAMERS).map(|h| if h >> 10 == 0 { 1.0 } else { 0.0 }).collect();
        let m = CodingModel::from_llr(llr);
        // Codons: ATG CCC AAA ANA GGG | stop. Hexamers at 0 (A..), 3 (C..),
        // 6 (has N: 0), 9 (has N: 0); 12 has no full hexamer before 15.
        let seq = b"ATGCCCAAAANAGGGTAA";
        let s = m.suffix_scores(seq, 0, 15);
        assert_eq!(s, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let s = m.suffix_scores(b"AAAAAAAAAAAA", 0, 12);
        assert_eq!(s, vec![3.0, 2.0, 1.0, 0.0, 0.0]);
    }
}
