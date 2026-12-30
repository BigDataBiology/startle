//! Trivial baselines (model history, Phase 2): the floor any real model has to beat.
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

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use crate::code::{GeneticCode, StartCodon};
use crate::orfs::{self, Orf, StopSite, Strand, Topology};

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

    /// Move the gene to the first lap of a circle of `n` bases so `left` lies
    /// on the circle and `right` runs past its end if it crosses the origin.
    pub(crate) fn move_to_first_lap(&mut self, n: usize) {
        let len = self.len();
        self.left %= n;
        self.right = self.left + len;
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

/// The gene of `orf` starting where `rule` says, on a contig of length `n`, or
/// None as in [`choose_start`].
pub(crate) fn orf_gene(orf: &Orf, n: usize, rule: StartRule) -> Option<Gene> {
    let (begin, start_codon) = choose_start(orf, rule)?;
    let (left, right) = orfs::to_contig(orf.strand, begin, orf.end, n);
    Some(Gene { strand: orf.strand, left, right, partial_5p: orf.open_5p, partial_3p: orf.open_3p, start_codon })
}

/// Candidate genes of a contig: one per ORF with a start under `rule`, at
/// least [`MIN_GENE_LEN`] long. Overlaps are not resolved.
pub fn candidates(seq: &[u8], code: &GeneticCode, rule: StartRule) -> Vec<Gene> {
    candidates_from_orfs(&orfs::orfs(seq, code, MIN_GENE_LEN), seq.len(), rule)
}

/// As [`candidates`], given the contig's ORFs as [`orfs::orfs`] gives them
/// (with a minimum length of at most [`MIN_GENE_LEN`]) and its length `n`.
pub fn candidates_from_orfs(orfs: &[Orf], n: usize, rule: StartRule) -> Vec<Gene> {
    orfs.iter().filter_map(|o| orf_gene(o, n, rule)).filter(|g| g.len() >= MIN_GENE_LEN).collect()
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
pub fn resolve_overlaps(genes: Vec<Gene>) -> Vec<Gene> {
    resolve_overlaps_on(genes, None)
}

/// Like [`resolve_overlaps`], keeping two laps in the map on a circle so we
/// test each candidate on both. Ties break by position from [`origin`], not
/// from the cut.
fn resolve_overlaps_on(mut genes: Vec<Gene>, circle: Option<usize>) -> Vec<Gene> {
    const _: () = assert!(MAX_OVERLAP.is_multiple_of(2) && MAX_OVERLAP < MIN_GENE_LEN);
    const HALF: usize = MAX_OVERLAP / 2;
    let origin = circle.map_or(0, |n| origin(&genes, n));
    let position = |g: &Gene| circle.map_or(g.left, |n| (g.left % n + n - origin) % n);
    genes.sort_by_key(|g| (std::cmp::Reverse(g.len()), position(g), g.strand == Strand::Reverse));
    // Shrunk interval start -> end, for kept genes.
    let mut kept: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out: Vec<Gene> = Vec::new();
    for g in genes {
        assert!(g.len() > MAX_OVERLAP, "gene shorter than MAX_OVERLAP");
        // On a circle, two genes with disjoint shrunk intervals can still wrap
        // round to overlap at both ends iff `len(a) + len(b) > n + MAX_OVERLAP`.
        // `genes` is longest-first, so `out[0]` is the longest kept gene.
        if circle.is_some_and(|n| out.first().is_some_and(|first| first.len() + g.len() > n + MAX_OVERLAP)) {
            continue;
        }
        let a = circle.map_or(g.left, |n| g.left % n) + HALF;
        let b = a + g.len() - MAX_OVERLAP;
        let laps = [Some(0), circle].into_iter().flatten();
        // Kept intervals are disjoint, so the one starting last before `b`
        // also ends last among those.
        if laps.clone().any(|d| kept.range(..b + d).next_back().is_some_and(|(_, &e)| e > a + d)) {
            continue;
        }
        kept.extend(laps.map(|d| (a + d, b + d)));
        out.push(g);
    }
    out.sort_by_key(|g| (g.left, g.right, g.strand == Strand::Reverse));
    out
}

/// Cut-independent anchor on an `n`-bp circle. Left end of the gene whose
/// cyclic `(length, strand, spacing)` sorts first.
pub(crate) fn origin<'a>(genes: impl IntoIterator<Item = &'a Gene>, n: usize) -> usize {
    let mut places: Vec<(usize, usize, bool)> =
        genes.into_iter().map(|g| (g.left % n, g.len(), g.strand == Strand::Reverse)).collect();
    places.sort_unstable();
    let m = places.len();
    let step = |i: usize| {
        let ((left, len, reverse), next) = (places[i % m], places[(i + 1) % m].0);
        (len, reverse, (next + n - left) % n)
    };
    // Finds the least rotation in linear time. When candidates `i` and `j` match
    // for `k` steps and then differ, we drop the larger one and the next `k` positions.
    let (mut i, mut j, mut k) = (0, 1, 0);
    while i < m && j < m && k < m {
        match step(i + k).cmp(&step(j + k)) {
            Ordering::Equal => {
                k += 1;
                continue;
            }
            Ordering::Less => j += k + 1,
            Ordering::Greater => i += k + 1,
        }
        j += usize::from(i == j);
        k = 0;
    }
    places.get(i.min(j)).map_or(0, |p| p.0)
}

/// Predict the genes of one contig with a baseline.
pub fn predict(seq: &[u8], code: &GeneticCode, rule: StartRule, topology: Topology) -> Vec<Gene> {
    match topology.circle(seq) {
        None => resolve_overlaps(candidates(seq, code, rule)),
        Some(n) => {
            let (orfs, len) = orfs::orfs_on_circle(seq, code, MIN_GENE_LEN);
            let mut genes = predict_from_orfs(&orfs, len, rule, Some(n));
            move_to_first_lap(&mut genes, n);
            genes
        }
    }
}

/// As [`predict`], given the contig's ORFs (as [`candidates_from_orfs`]), and
/// the length of the circle if they are those of one unrolled to `n` bases.
/// The genes are where the ORFs are, not moved to the first lap.
pub(crate) fn predict_from_orfs(orfs: &[Orf], n: usize, rule: StartRule, circle: Option<usize>) -> Vec<Gene> {
    resolve_overlaps_on(candidates_from_orfs(orfs, n, rule), circle)
}

/// [`Gene::move_to_first_lap`] for all `genes`, sorted again.
fn move_to_first_lap(genes: &mut [Gene], n: usize) {
    for g in genes.iter_mut() {
        g.move_to_first_lap(n);
    }
    genes.sort_by_key(|g| (g.left, g.right, g.strand == Strand::Reverse));
}

/// Oracle-stop mode: one gene per given stop, with its start chosen by
/// `rule`. No minimum length and no overlap resolution: the stops are taken to
/// be real genes. Returns the genes sorted by contig position, and the given
/// stops that give no gene, in input order: those that are not a stop codon
/// ending an ORF in this table, or that end an ORF closed at its 5' end with
/// no start codon. Duplicate stops count once.
pub fn predict_at_stops(seq: &[u8], code: &GeneticCode, rule: StartRule, stops: &[StopSite], topology: Topology) -> (Vec<Gene>, Vec<StopSite>) {
    let circle = topology.circle(seq);
    let (mut orfs, len) = match circle {
        Some(_) => orfs::orfs_on_circle(seq, code, 0),
        None => (orfs::orfs(seq, code, 0), seq.len()),
    };
    let missing = keep_at_stops(&mut orfs, len, stops, circle);
    let mut genes: Vec<Gene> = orfs.iter().filter_map(|o| orf_gene(o, len, rule)).collect();
    match circle {
        Some(n) => move_to_first_lap(&mut genes, n),
        None => genes.sort_by_key(|g| (g.left, g.right, g.strand == Strand::Reverse)),
    }
    (genes, missing)
}

/// Keep ORFs ending at `stops` that can form a gene. Returns unmatched stops
/// like [`predict_at_stops`]. On unrolled circles, stops may be in-bounds or
/// past the end.
pub(crate) fn keep_at_stops(orfs: &mut Vec<Orf>, len: usize, stops: &[StopSite], circle: Option<usize>) -> Vec<StopSite> {
    let on_circle = |s: StopSite| match circle {
        Some(n) if (1..=2 * n).contains(&s.pos) => StopSite { pos: (s.pos - 1) % n + 1, ..s },
        _ => s,
    };
    let wanted: HashSet<StopSite> = stops.iter().map(|&s| on_circle(s)).collect();
    let mut found = HashSet::new();
    orfs.retain(|o| {
        // An unrolled circle can be longer than two laps.
        let site = o.stop_site(len).map(|s| StopSite { pos: circle.map_or(s.pos, |n| (s.pos - 1) % n + 1), ..s });
        let keep = site.is_some_and(|s| wanted.contains(&s)) && (o.open_5p || !o.starts.is_empty());
        if keep {
            found.extend(site);
        }
        keep
    });
    let mut seen = HashSet::new();
    stops.iter().copied().filter(|&s| !found.contains(&on_circle(s)) && seen.insert(s)).collect()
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
    #[test]
    fn oracle_stops() {
        use Strand::*;
        let code = t11();
        // + : TAA ATG AAA GTG AAA TAA (stop ends at 18, 1-based); a short ORF
        // that the baselines would drop. Then a TAA whose ORF has no start.
        let seq = b"TAAATGAAAGTGAAATAACCCCCCTAACC";
        let n = seq.len();
        let plus = StopSite { strand: Forward, pos: 18 };
        let no_start = StopSite { strand: Forward, pos: 27 };
        let not_a_stop = StopSite { strand: Forward, pos: 15 };
        let stops = [not_a_stop, plus, no_start, plus];
        let (genes, missing) = predict_at_stops(seq, &code, StartRule::Longest, &stops, Topology::Linear);
        assert_eq!(genes, vec![Gene { strand: Forward, left: 3, right: 18, partial_5p: false, partial_3p: false, start_codon: Some(Atg) }]);
        assert_eq!(missing, vec![not_a_stop, no_start]);
        // The same contig reverse-complemented: the gene is on '-', its stop at
        // the GFF start.
        let rc = reverse_complement(seq);
        let minus = StopSite { strand: Reverse, pos: n - 18 + 1 };
        let (genes, missing) = predict_at_stops(&rc, &code, StartRule::Longest, &[minus], Topology::Linear);
        assert_eq!(genes, vec![Gene { strand: Reverse, left: n - 18, right: n - 3, partial_5p: false, partial_3p: false, start_codon: Some(Atg) }]);
        assert!(missing.is_empty());
        // `atg` takes the most upstream ATG, after the GTG here.
        let seq = b"TAAGTGAAAATGAAATAA";
        let s = StopSite { strand: Forward, pos: 18 };
        let (g, _) = predict_at_stops(seq, &code, StartRule::Longest, &[s], Topology::Linear);
        assert_eq!((g[0].left, g[0].start_codon), (3, Some(Gtg)));
        let (g, _) = predict_at_stops(seq, &code, StartRule::Atg, &[s], Topology::Linear);
        assert_eq!((g[0].left, g[0].start_codon), (9, Some(Atg)));
        // Open at 5': a partial gene from the edge.
        let (g, _) = predict_at_stops(b"AAAAAATAA", &code, StartRule::Longest, &[s_at(9)], Topology::Linear);
        assert_eq!(g, vec![Gene { strand: Forward, left: 0, right: 9, partial_5p: true, partial_3p: false, start_codon: None }]);
    }

    fn s_at(pos: usize) -> StopSite {
        StopSite { strand: Strand::Forward, pos }
    }

    #[test]
    fn oracle_stops_match_baseline_genes() {
        // Given the stops of the baseline's own genes, oracle mode gives back
        // exactly those genes (only closed ORFs: open-3' genes have no stop).
        let mut state = 11;
        let code = t11();
        for len in [500, 5000, 20000] {
            let seq = random_seq(len, &mut state);
            for rule in [StartRule::Longest, StartRule::Atg] {
                let genes: Vec<Gene> = predict(&seq, &code, rule, Topology::Linear).into_iter().filter(|g| !g.partial_3p).collect();
                let stops: Vec<StopSite> = genes
                    .iter()
                    .map(|g| match g.strand {
                        Strand::Forward => StopSite { strand: g.strand, pos: g.right },
                        Strand::Reverse => StopSite { strand: g.strand, pos: g.left + 1 },
                    })
                    .collect();
                let (oracle, missing) = predict_at_stops(&seq, &code, rule, &stops, Topology::Linear);
                assert!(missing.is_empty());
                assert_eq!(oracle, genes);
            }
        }
    }

    #[test]
    fn overlaps_on_a_circle() {
        use Strand::*;
        // On a circle of 1000: b crosses the origin into a, by 80 bp.
        let a = gene(Forward, 20, 400);
        let b = gene(Forward, 700, 1100);
        let c = gene(Reverse, 400, 700);
        let all = vec![a.clone(), b.clone(), c.clone()];
        assert_eq!(resolve_overlaps_on(all.clone(), None), vec![a.clone(), c.clone(), b.clone()]);
        assert_eq!(resolve_overlaps_on(all, Some(1000)), vec![c, b]);
        // Of two as long, the same one wins wherever the circle is cut.
        let (d, e) = (gene(Reverse, 450, 600), gene(Forward, 500, 650));
        let kept: HashSet<Vec<usize>> = [0, 480, 550, 620]
            .iter()
            .map(|turn| {
                let turned = [&a, &d, &e].map(|g| Gene { left: (g.left + 1000 - turn) % 1000, right: (g.left + 1000 - turn) % 1000 + g.len(), ..g.clone() });
                let mut lefts: Vec<usize> = resolve_overlaps_on(turned.into(), Some(1000)).iter().map(|g| (g.left + turn) % 1000).collect();
                lefts.sort();
                lefts
            })
            .collect();
        assert_eq!(kept.len(), 1, "{kept:?}");
        // By 60 bp, the limit.
        let b = gene(Forward, 700, 1080);
        assert_eq!(resolve_overlaps_on(vec![a.clone(), b.clone()], Some(1000)), vec![a, b]);
        // Short circle: overlap split across both ends still counts towards the limit,
        // including a gene fully contained in a full-circle gene.
        let full = gene(Forward, 0, 150);
        let inside = gene(Reverse, 90, 180);
        assert_eq!(resolve_overlaps_on(vec![full.clone(), inside], Some(150)), vec![full]);
        let g60 = gene(Forward, 0, 120);
        let g61 = gene(Forward, 0, 121);
        let wrap = gene(Reverse, 61, 151); // 59 + 1 = 60 bp with g60, 60 + 1 = 61 bp with g61
        assert_eq!(resolve_overlaps_on(vec![g60.clone(), wrap.clone()], Some(150)), vec![g60, wrap.clone()]);
        assert_eq!(resolve_overlaps_on(vec![g61.clone(), wrap], Some(150)), vec![g61]);
    }

    #[test]
    fn circles_do_not_depend_on_the_cut() {
        let mut state = 23;
        let code = t11();
        let mut crossing = 0;
        for n in [200, 1000, 5000] {
            let seq = random_seq(n, &mut state);
            let place = |genes: &[Gene], turn: usize| {
                let mut v: Vec<_> = genes.iter().map(|g| ((g.left + turn) % n, g.len(), g.strand == Strand::Reverse, g.start_codon)).collect();
                v.sort_by_key(|g| (g.0, g.1, g.2));
                v
            };
            for rule in [StartRule::Longest, StartRule::Atg] {
                let genes = predict(&seq, &code, rule, Topology::Circular);
                assert!(genes.iter().all(|g| g.left < n && g.len() <= n && !g.partial_5p && !g.partial_3p));
                for turn in [1, n / 2, n - 7] {
                    let turned = [&seq[turn..], &seq[..turn]].concat();
                    let again = predict(&turned, &code, rule, Topology::Circular);
                    assert_eq!(place(&again, turn), place(&genes, 0), "{n} bp turned by {turn}");
                    crossing += again.iter().filter(|g| g.right > n).count();
                    // Their stops, on the circle or past its end, give them back.
                    for past in [false, true] {
                        let stops: Vec<StopSite> = again
                            .iter()
                            .map(|g| match g.strand {
                                Strand::Forward if past => StopSite { strand: g.strand, pos: g.right },
                                Strand::Forward => StopSite { strand: g.strand, pos: (g.right - 1) % n + 1 },
                                Strand::Reverse => StopSite { strand: g.strand, pos: g.left + 1 },
                            })
                            .collect();
                        assert_eq!(predict_at_stops(&turned, &code, rule, &stops, Topology::Circular), (again.clone(), vec![]));
                    }
                }
            }
        }
        assert!(crossing > 0);
        // Past two laps is nowhere, and so is 0.
        for pos in [0, 19, usize::MAX] {
            let nowhere = StopSite { strand: Strand::Forward, pos };
            assert_eq!(predict_at_stops(b"ATGAAATAA", &code, StartRule::Longest, &[nowhere], Topology::Circular).1, vec![nowhere]);
        }
    }

    #[test]
    fn origin_is_the_same_place_wherever_the_circle_is_cut() {
        let mut state = 3u64;
        let mut next = |m: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % m
        };
        for _ in 0..2000 {
            // Few lengths and places make much of the circle look the same.
            let n = 12 * (1 + next(4));
            let mut places: Vec<(usize, usize, bool)> = (0..next(9)).map(|_| (next(n / 4) * 4, 4 + 4 * next(2), next(4) == 0)).collect();
            places.sort_unstable();
            places.dedup();
            let genes = |turn: usize| -> Vec<Gene> {
                places.iter().map(|&(l, len, r)| gene(if r { Strand::Reverse } else { Strand::Forward }, (l + turn) % n, (l + turn) % n + len)).collect()
            };
            // What the circle looks like from a place.
            let view = |genes: &[Gene], from: usize| {
                let mut v: Vec<_> = genes.iter().map(|g| ((g.left + n - from) % n, g.len(), g.strand == Strand::Reverse)).collect();
                v.sort_unstable();
                v
            };
            let whole = genes(0);
            let from = origin(&whole, n);
            assert!(whole.is_empty() || whole.iter().any(|g| g.left == from));
            for turn in 0..n {
                let turned = genes(turn);
                assert_eq!(view(&turned, origin(&turned, n)), view(&whole, from), "{places:?} on {n} turned by {turn}");
            }
        }
    }
}
