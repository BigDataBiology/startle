//! Interactions between consecutive genes (β; roadmap Phase 4), and the
//! chain decoder that uses them.
//!
//! The α-only decoder ([`crate::predict::decode`]) has hard interactions only:
//! two genes may overlap by at most [`MAX_OVERLAP`] bp, and any allowed pair
//! scores 0. Here, in addition, a gene that *directly follows* another in the
//! call (no called gene between them) adds a soft score β that depends on how
//! the two are arranged ([`Arrangement`]) and on the distance between them.
//! This is a first-order chain over genes, not a pairwise term between all
//! pairs: intergenic distance, operon spacing and translational coupling are
//! properties of neighbours (`docs/design-notes.md`, "Reformulations").
//!
//! Distances are tabulated up to [`NEAR`] bp; any larger distance scores the
//! arrangement's constant `far` weight, so β never acts as a per-base cost of
//! intergenic sequence. The first gene of a contig has no predecessor and
//! adds nothing.

use crate::baseline::{Gene, MAX_OVERLAP};
use crate::orfs::Strand;
use crate::predict::Scored;

/// Distances (bp) below this have their own weights; larger ones share one.
pub const NEAR: usize = 300;

/// Distances with their own weight: `-MAX_OVERLAP..NEAR`.
const N_NEAR: usize = MAX_OVERLAP + NEAR;

/// How two consecutive genes lie relative to each other. Defined so that it
/// does not change when the contig is reverse-complemented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arrangement {
    /// Same strand: the upstream gene's 3′ end faces the downstream gene's
    /// 5′ end (as in an operon).
    Tandem,
    /// Opposite strands, 3′ ends facing (tail to tail: → ←).
    Convergent,
    /// Opposite strands, 5′ ends facing (head to head: ← →), with the
    /// promoters of both between them.
    Divergent,
}

impl Arrangement {
    pub const ALL: [Arrangement; 3] = [Arrangement::Tandem, Arrangement::Convergent, Arrangement::Divergent];

    /// The arrangement of `left` followed, on the contig, by `right`.
    pub fn of(left: Strand, right: Strand) -> Self {
        match (left, right) {
            (Strand::Forward, Strand::Forward) | (Strand::Reverse, Strand::Reverse) => Arrangement::Tandem,
            (Strand::Forward, Strand::Reverse) => Arrangement::Convergent,
            (Strand::Reverse, Strand::Forward) => Arrangement::Divergent,
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The distance between consecutive genes `left` and `right` (contig
/// coordinates, `left` first): the bases between them, negative if they
/// overlap. For tandem genes it is the distance from the upstream gene's stop
/// codon to the downstream gene's start codon on either strand; −4 is the
/// `ATGA` overlap and −1 the `TAATG` overlap of translational coupling.
pub fn distance(left: &Gene, right: &Gene) -> isize {
    right.left as isize - left.right as isize
}

/// The β weights: per [`Arrangement`], one weight for each distance in
/// `-MAX_OVERLAP..NEAR` and one for all distances ≥ [`NEAR`].
#[derive(Clone, Debug, PartialEq)]
pub struct Adjacency {
    near: [Vec<f64>; 3],
    far: [f64; 3],
}

impl Adjacency {
    /// All zero: the chain decoder then gives the same total score as the
    /// α-only decoder.
    pub fn zero() -> Self {
        Adjacency { near: std::array::from_fn(|_| vec![0.0; N_NEAR]), far: [0.0; 3] }
    }

    /// Weights from a function of arrangement and distance (called for every
    /// distance in `-MAX_OVERLAP..NEAR`, and with `None` for the far weight).
    pub fn from_fn(mut f: impl FnMut(Arrangement, Option<isize>) -> f64) -> Self {
        let near = Arrangement::ALL.map(|a| (0..N_NEAR).map(|i| f(a, Some(i as isize - MAX_OVERLAP as isize))).collect());
        let far = Arrangement::ALL.map(|a| f(a, None));
        Adjacency { near, far }
    }

    /// β for arrangement `a` at distance `d` (≥ −[`MAX_OVERLAP`]).
    pub fn at(&self, a: Arrangement, d: isize) -> f64 {
        assert!(d >= -(MAX_OVERLAP as isize), "genes overlap by more than MAX_OVERLAP");
        let i = (d + MAX_OVERLAP as isize) as usize;
        if i < N_NEAR { self.near[a.index()][i] } else { self.far[a.index()] }
    }

    /// β for `right` directly following `left` on the contig.
    pub fn weight(&self, left: &Gene, right: &Gene) -> f64 {
        self.at(Arrangement::of(left.strand, right.strand), distance(left, right))
    }

    /// The weight of any distance ≥ [`NEAR`] for arrangement `a`.
    pub fn far(&self, a: Arrangement) -> f64 {
        self.far[a.index()]
    }
}

/// The call with the largest total score, α (each gene's score) plus β
/// between consecutive genes, such that no two genes overlap by more than
/// [`MAX_OVERLAP`] bp. Returned sorted by contig position. Every gene must be
/// longer than `MAX_OVERLAP`.
///
/// Exact. As in [`crate::predict::decode`], the genes of a legal call have
/// disjoint intervals once shrunk by `MAX_OVERLAP / 2` at each end, so they
/// are ordered, and "consecutive" means consecutive in that order. With
/// candidates sorted by shrunk end, the best call ending in candidate g is
///
/// ```text
/// F(g) = α_g + max(0, max over legal predecessors h of F(h) + β(h, g))
/// ```
///
/// Predecessors at least [`NEAR`] bp away all take their arrangement's far
/// weight, so they are covered by a running maximum of F per strand; only
/// the ones nearer than that are visited one by one. Ties go to the call
/// found first in a deterministic order, so the result does not depend on the
/// input order.
pub fn decode(mut cands: Vec<Scored>, beta: &Adjacency) -> Vec<Scored> {
    const HALF: usize = MAX_OVERLAP / 2;
    for c in &cands {
        assert!(c.gene.len() > MAX_OVERLAP, "gene shorter than MAX_OVERLAP");
    }
    let key = |c: &Scored| (c.gene.right - HALF, c.gene.left, c.gene.strand == Strand::Reverse);
    cands.sort_by_key(key);
    let ends: Vec<usize> = cands.iter().map(|c| c.gene.right - HALF).collect();
    let strand_ix = |s: Strand| usize::from(s == Strand::Reverse);
    let n = cands.len();
    let mut f = vec![0.0f64; n];
    let mut back: Vec<Option<usize>> = vec![None; n];
    // run[s][i]: the best F (and its candidate) among the first i candidates
    // on strand s.
    let mut run: [Vec<Option<(f64, usize)>>; 2] = [vec![None; n + 1], vec![None; n + 1]];
    for (i, c) in cands.iter().enumerate() {
        let g = &c.gene;
        // Legal predecessors: shrunk end ≤ this one's shrunk start, i.e.
        // distance ≥ −MAX_OVERLAP. All come before i, since g is longer than
        // MAX_OVERLAP.
        let legal = ends.partition_point(|&e| e <= g.left + HALF);
        // Of those, the first `far` are at distance ≥ NEAR.
        let far = if g.left >= NEAR + HALF { ends.partition_point(|&e| e <= g.left - NEAR - HALF) } else { 0 };
        let mut best = 0.0;
        let mut arg = None;
        for s in [Strand::Forward, Strand::Reverse] {
            if let Some((v, j)) = run[strand_ix(s)][far] {
                let v = v + beta.far(Arrangement::of(s, g.strand));
                if v > best {
                    best = v;
                    arg = Some(j);
                }
            }
        }
        for j in far..legal {
            let v = f[j] + beta.weight(&cands[j].gene, g);
            if v > best {
                best = v;
                arg = Some(j);
            }
        }
        f[i] = c.score + best;
        back[i] = arg;
        for r in &mut run {
            r[i + 1] = r[i];
        }
        let s = strand_ix(g.strand);
        if run[s][i].is_none_or(|(v, _)| f[i] > v) {
            run[s][i + 1] = Some((f[i], i));
        }
    }
    // The best call ends in the candidate with the largest F, if positive.
    let mut last = None;
    let mut top = 0.0;
    for (i, &v) in f.iter().enumerate() {
        if v > top {
            top = v;
            last = Some(i);
        }
    }
    let mut out = Vec::new();
    while let Some(i) = last {
        out.push(cands[i].clone());
        last = back[i];
    }
    out.sort_by_key(|c| (c.gene.left, c.gene.right, c.gene.strand == Strand::Reverse));
    out
}

/// The total score of a call (genes sorted by shrunk end, i.e. any legal
/// call sorted by position): α plus β between consecutive genes.
pub fn total(genes: &[Scored], beta: &Adjacency) -> f64 {
    genes.iter().map(|c| c.score).sum::<f64>() + genes.windows(2).map(|w| beta.weight(&w[0].gene, &w[1].gene)).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::StartCodon::Atg;

    fn scored(strand: Strand, left: usize, right: usize, score: f64) -> Scored {
        Scored { gene: Gene { strand, left, right, partial_5p: false, partial_3p: false, start_codon: Some(Atg) }, score }
    }

    fn overlap(a: &Gene, b: &Gene) -> usize {
        a.right.min(b.right).saturating_sub(a.left.max(b.left))
    }

    /// The best total over all legal subsets, by brute force.
    fn brute_force(cands: &[Scored], beta: &Adjacency) -> f64 {
        let n = cands.len();
        let mut best = 0.0f64;
        for mask in 0u32..(1 << n) {
            let mut set: Vec<Scored> = (0..n).filter(|i| mask >> i & 1 == 1).map(|i| cands[i].clone()).collect();
            let legal = set.iter().enumerate().all(|(i, a)| set[i + 1..].iter().all(|b| overlap(&a.gene, &b.gene) <= MAX_OVERLAP));
            if legal {
                set.sort_by_key(|c| (c.gene.left, c.gene.right));
                best = best.max(total(&set, beta));
            }
        }
        best
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self, m: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) % m
        }
    }

    fn random_cands(rng: &mut Rng, span: u64) -> Vec<Scored> {
        let n = 1 + rng.next(11) as usize;
        (0..n)
            .map(|_| {
                let left = rng.next(span) as usize;
                let len = MAX_OVERLAP + 1 + rng.next(400) as usize;
                let strand = if rng.next(2) == 0 { Strand::Forward } else { Strand::Reverse };
                scored(strand, left, left + len, 1.0 + rng.next(100) as f64)
            })
            .collect()
    }

    fn random_beta(rng: &mut Rng) -> Adjacency {
        Adjacency::from_fn(|_, _| rng.next(81) as f64 - 40.0)
    }

    fn check_legal(genes: &[Scored]) {
        for (i, a) in genes.iter().enumerate() {
            for b in &genes[i + 1..] {
                assert!(overlap(&a.gene, &b.gene) <= MAX_OVERLAP);
            }
        }
    }

    #[test]
    fn zero_beta_matches_alpha_only_decoder() {
        let mut rng = Rng(11);
        let zero = Adjacency::zero();
        for _ in 0..300 {
            let cands = random_cands(&mut rng, 1000);
            let chain = decode(cands.clone(), &zero);
            check_legal(&chain);
            let alpha = crate::predict::decode(cands);
            assert_eq!(total(&chain, &zero), total(&alpha, &zero));
        }
    }

    #[test]
    fn matches_brute_force() {
        let mut rng = Rng(13);
        for round in 0..400 {
            // Dense (all distances near) and sparse (far weights in play).
            let span = if round % 2 == 0 { 600 } else { 3000 };
            let cands = random_cands(&mut rng, span);
            let beta = random_beta(&mut rng);
            let got = decode(cands.clone(), &beta);
            check_legal(&got);
            assert_eq!(total(&got, &beta), brute_force(&cands, &beta), "{cands:?}");
        }
    }

    #[test]
    fn same_total_on_the_reverse_complement() {
        // Reverse-complementing the contig maps each arrangement to itself
        // and keeps distances, so the best total is the same.
        let mut rng = Rng(17);
        for _ in 0..200 {
            let cands = random_cands(&mut rng, 2000);
            let beta = random_beta(&mut rng);
            let n = 3000;
            let flipped: Vec<Scored> = cands
                .iter()
                .map(|c| {
                    let strand = if c.gene.strand == Strand::Forward { Strand::Reverse } else { Strand::Forward };
                    scored(strand, n - c.gene.right, n - c.gene.left, c.score)
                })
                .collect();
            assert_eq!(total(&decode(cands, &beta), &beta), total(&decode(flipped, &beta), &beta));
        }
    }

    #[test]
    fn beta_changes_the_call() {
        use Strand::*;
        // Two starts for the second gene of a tandem pair: alone, the longer
        // one wins; a coupling bonus at −4 tips it to the overlapping start.
        let a = scored(Forward, 0, 300, 10.0);
        let long = scored(Forward, 290, 600, 5.0);
        let coupled = scored(Forward, 296, 600, 4.0);
        let zero = Adjacency::zero();
        assert_eq!(decode(vec![a.clone(), long.clone(), coupled.clone()], &zero), vec![a.clone(), long.clone()]);
        let beta = Adjacency::from_fn(|arr, d| if arr == Arrangement::Tandem && d == Some(-4) { 2.0 } else { 0.0 });
        assert_eq!(distance(&a.gene, &coupled.gene), -4);
        assert_eq!(decode(vec![a.clone(), long, coupled.clone()], &beta), vec![a.clone(), coupled]);
        // A strong enough penalty on head-to-head overlaps drops a gene.
        let rev = scored(Reverse, 1000, 1300, 3.0);
        let fwd = scored(Forward, 1280, 1600, 4.0);
        let beta = Adjacency::from_fn(|arr, d| if arr == Arrangement::Divergent && d.is_some_and(|d| d < 0) { -5.0 } else { 0.0 });
        assert_eq!(decode(vec![rev.clone(), fwd.clone()], &zero), vec![rev, fwd.clone()]);
        assert_eq!(decode(vec![scored(Reverse, 1000, 1300, 3.0), fwd.clone()], &beta), vec![fwd]);
        assert!(decode(vec![], &beta).is_empty());
    }

    #[test]
    fn arrangement_and_distance() {
        use Strand::*;
        let g = |s, l, r| scored(s, l, r, 0.0).gene;
        assert_eq!(Arrangement::of(Forward, Forward), Arrangement::Tandem);
        assert_eq!(Arrangement::of(Reverse, Reverse), Arrangement::Tandem);
        assert_eq!(Arrangement::of(Forward, Reverse), Arrangement::Convergent);
        assert_eq!(Arrangement::of(Reverse, Forward), Arrangement::Divergent);
        assert_eq!(distance(&g(Forward, 0, 300), &g(Forward, 310, 600)), 10);
        assert_eq!(distance(&g(Forward, 0, 300), &g(Forward, 299, 600)), -1);
        let beta = Adjacency::from_fn(|a, d| match d {
            Some(d) => a as usize as f64 * 1000.0 + d as f64,
            None => -1.0,
        });
        assert_eq!(beta.at(Arrangement::Convergent, -60), 940.0);
        assert_eq!(beta.at(Arrangement::Divergent, NEAR as isize - 1), 2000.0 + NEAR as f64 - 1.0);
        assert_eq!(beta.at(Arrangement::Divergent, NEAR as isize), -1.0);
        assert_eq!(beta.far(Arrangement::Tandem), -1.0);
    }
}
