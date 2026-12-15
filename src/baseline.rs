//! Trivial baselines (roadmap Phase 2): the floor any real model has to beat.
//!
//! Each ORF gets one start by a fixed rule ([`StartRule`]); genes shorter than
//! [`MIN_GENE_LEN`] are dropped; overlaps are then resolved greedily, longest
//! gene first.
//!
//! Overlap rule: two genes may overlap by at most [`MAX_OVERLAP`] bp, on
//! either strand. This is Prodigal's limit for same-strand overlaps
//! (`MAX_SAM_OVLP`); one limit for both strands keeps the baseline simple.
//! Without any allowance, the common 1- and 4-bp overlaps of operon genes
//! (`ATGA`, `TGATG`) would make one of each pair lose.

use std::collections::BTreeMap;

use crate::code::{GeneticCode, StartCodon};
use crate::orfs::{self, Orf, Strand};

/// Shortest gene kept, in bp, including the stop codon.
pub const MIN_GENE_LEN: usize = 90;

/// Largest overlap, in bp, allowed between two genes.
pub const MAX_OVERLAP: usize = 60;

/// How a baseline picks the start of an ORF that is closed at its 5' end. An
/// ORF open at its 5' end always gives a 5'-partial gene from its first codon
/// (the true start would be past the edge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartRule {
    /// The most upstream start codon.
    Longest,
    /// The most upstream ATG; if there is none, the most upstream GTG/TTG.
    Atg,
}

/// A predicted gene.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gene {
    pub strand: Strand,
    /// Contig coordinates, 0-based half-open, including the stop codon.
    pub left: usize,
    pub right: usize,
    /// Runs off the 5' edge (a contig edge or a gap): no start codon.
    pub partial_5p: bool,
    /// Runs off the 3' edge: no stop codon.
    pub partial_3p: bool,
    /// None if `partial_5p`.
    pub start_codon: Option<StartCodon>,
}

impl Gene {
    pub fn len(&self) -> usize {
        self.right - self.left
    }

    pub fn is_empty(&self) -> bool {
        self.right == self.left
    }

    /// Prodigal's `partial=XY` flags: X (Y) is true if the gene runs off the
    /// left (right) edge of the contig.
    pub fn partial_left_right(&self) -> (bool, bool) {
        match self.strand {
            Strand::Forward => (self.partial_5p, self.partial_3p),
            Strand::Reverse => (self.partial_3p, self.partial_5p),
        }
    }
}

/// The start of `orf` under `rule`: its position (strand coordinates) and
/// codon, or None if the ORF has no start and is closed at its 5' end.
pub fn choose_start(orf: &Orf, rule: StartRule) -> Option<(usize, Option<StartCodon>)> {
    if orf.open_5p {
        return Some((orf.begin, None));
    }
    let s = match rule {
        StartRule::Longest => orf.starts.first(),
        StartRule::Atg => orf.starts.iter().find(|s| s.codon == StartCodon::Atg).or(orf.starts.first()),
    }?;
    Some((s.pos, Some(s.codon)))
}

/// Candidate genes of a contig: one per ORF with a start under `rule`, at
/// least [`MIN_GENE_LEN`] long. Overlaps are not resolved.
pub fn candidates(seq: &[u8], code: &GeneticCode, rule: StartRule) -> Vec<Gene> {
    let n = seq.len();
    orfs::orfs(seq, code, MIN_GENE_LEN)
        .iter()
        .filter_map(|o| {
            let (begin, start_codon) = choose_start(o, rule)?;
            if o.end - begin < MIN_GENE_LEN {
                return None;
            }
            let (left, right) = orfs::to_contig(o.strand, begin, o.end, n);
            Some(Gene { strand: o.strand, left, right, partial_5p: o.open_5p, partial_3p: o.open_3p, start_codon })
        })
        .collect()
}

/// Keep genes greedily, longest first, skipping any that overlaps an already
/// kept gene by more than [`MAX_OVERLAP`] bp. Ties are broken by position, so
/// the result does not depend on the input order. Returns the kept genes
/// sorted by contig position.
///
/// All genes must be longer than `MAX_OVERLAP`. Then two genes overlap by more
/// than `MAX_OVERLAP` exactly when their intervals, shrunk by
/// `MAX_OVERLAP / 2` at each end, overlap at all; the shrunk intervals of kept
/// genes are disjoint, so one ordered map is enough to test each candidate.
pub fn resolve_overlaps(mut genes: Vec<Gene>) -> Vec<Gene> {
    const _: () = assert!(MAX_OVERLAP % 2 == 0 && MAX_OVERLAP < MIN_GENE_LEN);
    const HALF: usize = MAX_OVERLAP / 2;
    genes.sort_by_key(|g| (std::cmp::Reverse(g.len()), g.left, g.right, g.strand == Strand::Reverse));
    // Shrunk interval start -> end, for kept genes.
    let mut kept: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out = Vec::new();
    for g in genes {
        assert!(g.len() > MAX_OVERLAP, "gene shorter than MAX_OVERLAP");
        let (a, b) = (g.left + HALF, g.right - HALF);
        // Kept intervals are disjoint, so the one starting last before `b`
        // also ends last among those.
        if kept.range(..b).next_back().is_some_and(|(_, &e)| e > a) {
            continue;
        }
        kept.insert(a, b);
        out.push(g);
    }
    out.sort_by_key(|g| (g.left, g.right, g.strand == Strand::Reverse));
    out
}

/// Predict the genes of one contig with a baseline.
pub fn predict(seq: &[u8], code: &GeneticCode, rule: StartRule) -> Vec<Gene> {
    resolve_overlaps(candidates(seq, code, rule))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::StartCodon::*;
    use crate::orfs::{Start, reverse_complement};

    fn t11() -> GeneticCode {
        GeneticCode::new(11).unwrap()
    }

    fn orf(open_5p: bool, starts: Vec<Start>) -> Orf {
        Orf { strand: Strand::Forward, begin: 0, end: 300, open_5p, open_3p: false, starts }
    }

    #[test]
    fn start_rules() {
        let starts = vec![Start { pos: 30, codon: Ttg }, Start { pos: 60, codon: Atg }, Start { pos: 90, codon: Atg }];
        let o = orf(false, starts.clone());
        assert_eq!(choose_start(&o, StartRule::Longest), Some((30, Some(Ttg))));
        assert_eq!(choose_start(&o, StartRule::Atg), Some((60, Some(Atg))));
        let no_atg = orf(false, vec![Start { pos: 30, codon: Gtg }, Start { pos: 60, codon: Ttg }]);
        assert_eq!(choose_start(&no_atg, StartRule::Atg), Some((30, Some(Gtg))));
        assert_eq!(choose_start(&orf(false, vec![]), StartRule::Longest), None);
        // Open at 5': partial from the first codon, whatever the rule.
        for rule in [StartRule::Longest, StartRule::Atg] {
            assert_eq!(choose_start(&orf(true, starts.clone()), rule), Some((0, None)));
            assert_eq!(choose_start(&orf(true, vec![]), rule), Some((0, None)));
        }
    }

    fn gene(strand: Strand, left: usize, right: usize) -> Gene {
        Gene { strand, left, right, partial_5p: false, partial_3p: false, start_codon: Some(Atg) }
    }

    #[test]
    fn overlaps_up_to_the_limit_are_allowed() {
        use Strand::*;
        let a = gene(Forward, 0, 300);
        let ok = gene(Reverse, 300 - MAX_OVERLAP, 600);
        let too_much = gene(Forward, 300 - MAX_OVERLAP - 1, 450);
        assert_eq!(resolve_overlaps(vec![ok.clone(), a.clone()]), vec![a.clone(), ok.clone()]);
        assert_eq!(resolve_overlaps(vec![too_much.clone(), a.clone()]), vec![a.clone()]);
        // A short gene inside a long one loses, on either strand.
        let inner = gene(Reverse, 100, 199);
        assert_eq!(resolve_overlaps(vec![inner, a.clone()]), vec![a.clone()]);
        // The longer of two overlapping genes wins, whatever the input order.
        let long = gene(Forward, 200, 800);
        assert_eq!(resolve_overlaps(vec![a.clone(), long.clone()]), vec![long.clone()]);
        assert_eq!(resolve_overlaps(vec![long.clone(), a.clone()]), vec![long.clone()]);
    }

    #[test]
    fn greedy_chain() {
        use Strand::*;
        // b beats a and c; a and c do not overlap each other, but both lose.
        let a = gene(Forward, 0, 200);
        let b = gene(Reverse, 100, 400);
        let c = gene(Forward, 300, 500);
        let d = gene(Forward, 500, 700);
        assert_eq!(resolve_overlaps(vec![a, b.clone(), c, d.clone()]), vec![b, d]);
    }

    /// Small deterministic generator, so the tests need no extra crates.
    fn random_seq(n: usize, state: &mut u64) -> Vec<u8> {
        (0..n)
            .map(|_| {
                *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                // AT-rich: fewer stops in random sequence would make ORFs too
                // short; this gives a mix of lengths around MIN_GENE_LEN.
                b"ACGTAT"[((*state >> 33) % 6) as usize]
            })
            .collect()
    }

    fn overlap(a: &Gene, b: &Gene) -> usize {
        a.right.min(b.right).saturating_sub(a.left.max(b.left))
    }

    #[test]
    fn random_sequences() {
        let mut state = 7;
        let code = t11();
        for len in [0, 50, 500, 5000, 20000] {
            let seq = random_seq(len, &mut state);
            let rc = reverse_complement(&seq);
            for rule in [StartRule::Longest, StartRule::Atg] {
                let cands = candidates(&seq, &code, rule);
                let genes = resolve_overlaps(cands.clone());
                for g in &genes {
                    assert!(g.len() >= MIN_GENE_LEN && g.len() % 3 == 0 && g.right <= len);
                    // Read the gene on its own strand: start codon, no internal
                    // stop, stop codon at the end.
                    let (s, e) = match g.strand {
                        Strand::Forward => (g.left, g.right),
                        Strand::Reverse => (len - g.right, len - g.left),
                    };
                    let strand_seq = if g.strand == Strand::Forward { &seq } else { &rc };
                    assert_eq!(g.partial_5p, g.start_codon.is_none());
                    if let Some(c) = g.start_codon {
                        assert_eq!(code.start_at(strand_seq, s), Some(c));
                    } else {
                        assert!(s < 3);
                    }
                    let body_end = if g.partial_3p { e } else { e - 3 };
                    assert!((s..body_end).step_by(3).all(|i| !code.is_stop_at(strand_seq, i)));
                    if g.partial_3p {
                        assert!(e + 3 > len);
                    } else {
                        assert!(code.is_stop_at(strand_seq, e - 3));
                    }
                }
                for (i, a) in genes.iter().enumerate() {
                    for b in &genes[i + 1..] {
                        assert!(overlap(a, b) <= MAX_OVERLAP);
                    }
                }
                // Every dropped candidate overlaps a kept gene at least as long.
                for c in &cands {
                    if !genes.contains(c) {
                        assert!(genes.iter().any(|g| g.len() >= c.len() && overlap(g, c) > MAX_OVERLAP));
                    }
                }
                if len >= 5000 {
                    assert!(!genes.is_empty());
                }
            }
        }
    }
}
