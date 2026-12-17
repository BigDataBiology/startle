//! Start context: a position-specific model of the bases around a start
//! codon, learned per genome.
//!
//! The window is [`UP`] bases upstream of the start codon and the [`DOWN`]
//! bases after it. For each offset in it, the weight of base `b` is a log
//! ratio: how often genes have `b` there, against how often the other
//! candidate starts of those genes' ORFs (the ones not chosen) do,
//! `ln P(b at offset | chosen start) - ln P(b at offset | candidate start not chosen)`,
//! as for the [start-codon prior](crate::starts).
//! A start's weight is the sum over the window. Most candidate starts lie
//! inside genes, so this contrasts what surrounds real starts (intergenic
//! sequence and any motif, such as a Shine-Dalgarno site, upstream; the
//! distinctive first codons of a protein downstream) with coding sequence.
//! Upstream bases help most against starts that are too short, the main error
//! of coding potential alone; the downstream ones help against both kinds.
//!
//! The weights are **centred**: the mean weight of the training genes' starts
//! is subtracted, so a typical real start scores zero. This changes nothing
//! in the choice between the starts of one ORF, but uncentred weights would
//! add a bonus to every candidate gene (its best start's context), and so
//! about 5–15 points of 3′ precision were lost to spurious genes.
//!
//! Bases off the contig, or not A/C/G/T, add nothing; 5'-partial genes have
//! weight zero.

use crate::orfs::Orf;

/// Bases upstream of the start codon in the window.
pub const UP: usize = 30;

/// Bases after the start codon in the window.
pub const DOWN: usize = 15;

const LEN: usize = UP + DOWN;

/// The position of window slot `k` for a start codon at `pos` (strand
/// coordinates), if it is on the sequence (of length `n`).
fn slot(pos: usize, k: usize, n: usize) -> Option<usize> {
    let p = if k < UP { (pos + k).checked_sub(UP)? } else { pos + 3 + (k - UP) };
    (p < n).then_some(p)
}

fn base(b: u8) -> Option<usize> {
    match b {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' => Some(3),
        _ => None,
    }
}

/// The base indices of the window around a start at `pos` on `seq`.
fn window(seq: &[u8], pos: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..LEN).filter_map(move |k| slot(pos, k, seq.len()).and_then(|p| base(seq[p])).map(|b| (k, b)))
}

/// Counts for training a [`ContextModel`].
#[derive(Clone, Debug)]
pub struct ContextCounts {
    chosen: Vec<[u64; 4]>,
    available: Vec<[u64; 4]>,
    n_chosen: u64,
}

impl Default for ContextCounts {
    fn default() -> Self {
        Self { chosen: vec![[0; 4]; LEN], available: vec![[0; 4]; LEN], n_chosen: 0 }
    }
}

impl ContextCounts {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one training gene on `seq` (its strand's sequence): the context
    /// of its start codon at `chosen` (strand coordinates), and those of the
    /// other starts of its ORF that give a gene at least `min_len` bp long
    /// (the candidates it was chosen over). A gene without a start codon (`None`,
    /// 5' partial) is not counted.
    pub fn add(&mut self, seq: &[u8], orf: &Orf, chosen: Option<usize>, min_len: usize) {
        let Some(chosen) = chosen else { return };
        self.n_chosen += 1;
        for (k, b) in window(seq, chosen) {
            self.chosen[k][b] += 1;
        }
        for s in orf.starts.iter().filter(|s| s.pos != chosen && orf.end - s.pos >= min_len) {
            for (k, b) in window(seq, s.pos) {
                self.available[k][b] += 1;
            }
        }
    }

    /// The model, with a pseudocount of one per base in both distributions,
    /// centred on the mean weight of the chosen starts.
    pub fn model(&self) -> ContextModel {
        self.model_centred_on(self)
    }

    /// The model learned from these counts, but centred on the mean weight
    /// of the starts chosen in `centre` (for weights learned from a subset of
    /// the genes, centred on all of them).
    pub fn model_centred_on(&self, centre: &ContextCounts) -> ContextModel {
        let w: Vec<[f64; 4]> = self
            .chosen
            .iter()
            .zip(&self.available)
            .map(|(c, a)| {
                let tc = c.iter().sum::<u64>() as f64 + 4.0;
                let ta = a.iter().sum::<u64>() as f64 + 4.0;
                std::array::from_fn(|b| ((c[b] as f64 + 1.0) / tc).ln() - ((a[b] as f64 + 1.0) / ta).ln())
            })
            .collect();
        // The weights are additive over slots, so the mean over the chosen
        // starts comes from the counts.
        let total: f64 = centre.chosen.iter().zip(&w).map(|(c, w)| (0..4).map(|b| c[b] as f64 * w[b]).sum::<f64>()).sum();
        let offset = if centre.n_chosen == 0 { 0.0 } else { total / centre.n_chosen as f64 };
        ContextModel { w, offset }
    }
}

/// Per-offset base weights (log ratios), and the offset that centres them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContextModel {
    /// Empty for the flat model.
    w: Vec<[f64; 4]>,
    offset: f64,
}

impl ContextModel {
    /// No weights: every start scores zero.
    pub fn flat() -> Self {
        Self::default()
    }

    /// The weight of a start codon at `pos` (strand coordinates) on `seq`.
    pub fn weight(&self, seq: &[u8], pos: usize) -> f64 {
        if self.w.is_empty() {
            return 0.0;
        }
        window(seq, pos).map(|(k, b)| self.w[k][b]).sum::<f64>() - self.offset
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::StartCodon::Atg;
    use crate::orfs::{Start, Strand};

    #[test]
    fn window_slots() {
        // Slots 0..UP are the bases before the start codon, then the DOWN
        // bases after it.
        assert_eq!(slot(100, 0, 1000), Some(100 - UP));
        assert_eq!(slot(100, UP - 1, 1000), Some(99));
        assert_eq!(slot(100, UP, 1000), Some(103));
        assert_eq!(slot(100, LEN - 1, 1000), Some(103 + DOWN - 1));
        // Off either end of the sequence.
        assert_eq!(slot(UP - 1, 0, 1000), None);
        assert_eq!(slot(UP - 1, 1, 1000), Some(0));
        assert_eq!(slot(100, LEN - 1, 103 + DOWN - 1), None);
    }

    #[test]
    fn learns_and_centres() {
        // An ORF with two ATG starts: one after a run of A, one after a run
        // of C; both followed by a run of G.
        let mut seq = b"TAA".to_vec();
        seq.extend(std::iter::repeat_n(b'A', UP));
        let a = seq.len();
        seq.extend_from_slice(b"ATG");
        seq.extend(std::iter::repeat_n(b'C', UP));
        let c = seq.len();
        seq.extend_from_slice(b"ATG");
        seq.extend(std::iter::repeat_n(b'G', DOWN + UP + 3));
        seq.extend_from_slice(b"TAA");
        let orf = Orf {
            strand: Strand::Forward,
            begin: 3,
            end: seq.len(),
            open_5p: false,
            open_3p: false,
            starts: vec![Start { pos: a, codon: Atg }, Start { pos: c, codon: Atg }],
        };
        let mut counts = ContextCounts::new();
        counts.add(&seq, &orf, Some(a), 0);
        counts.add(&seq, &orf, None, 0);
        let m = counts.model();
        // The start at `a` is followed by "ATG" and C's, not G's: count by
        // hand from the sequence instead of reasoning about runs.
        let expect = |pos: usize| {
            let mut total = 0.0;
            for k in 0..LEN {
                let b = base(seq[slot(pos, k, seq.len()).unwrap()]).unwrap();
                let chosen = base(seq[slot(a, k, seq.len()).unwrap()]).unwrap();
                // The candidates not chosen: only `c`.
                let other = base(seq[slot(c, k, seq.len()).unwrap()]).unwrap();
                total += ((u64::from(b == chosen) as f64 + 1.0) / 5.0).ln() - ((u64::from(b == other) as f64 + 1.0) / 5.0).ln();
            }
            total
        };
        let offset = expect(a);
        assert!((m.weight(&seq, a) - (expect(a) - offset)).abs() < 1e-9);
        assert!((m.weight(&seq, c) - (expect(c) - offset)).abs() < 1e-9);
        // Centred: the training start scores zero, the other one less.
        assert!(m.weight(&seq, a).abs() < 1e-9 && m.weight(&seq, c) < 0.0);
        // Centred on other counts: the same weights, shifted. Here on the
        // start at `c`, so it scores zero and the one at `a` more.
        let mut other = ContextCounts::new();
        other.add(&seq, &orf, Some(c), 0);
        let mc = counts.model_centred_on(&other);
        assert!(mc.weight(&seq, c).abs() < 1e-9);
        assert!((mc.weight(&seq, a) - (m.weight(&seq, a) - m.weight(&seq, c))).abs() < 1e-9);
        assert_eq!(ContextModel::flat().weight(&seq, a), 0.0);
        assert_eq!(ContextCounts::new().model().weight(&seq, a), 0.0);
    }
}
