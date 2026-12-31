//! Interactions between consecutive genes (β; model history, Phase 4), and the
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
//!
//! β is learned per genome ([`AdjacencyCounts::model`]): for each
//! arrangement and distance bin, the log ratio of how many consecutive genes
//! of a call fall in it to how many would if genes were placed with no
//! structure (strands independent, distances geometric with the same mean),
//! smoothed by a pseudo-count and centred on the call's pairs. One
//! table so holds the three kinds of term: overlaps (negative distances),
//! intergenic spacing (positive ones) and strand persistence (the
//! arrangements' levels).
//!
//! Overlaps are either limited to [`MAX_OVERLAP`] bp, with binned weights
//! ([`AdjacencyCounts::model`]), or of any length, with weights from a
//! learned distribution of overlap lengths ([`crate::overlap`];
//! [`AdjacencyCounts::model_any_overlap`]). The decoder handles both: with
//! no limit, the only hard rule is that no gene lies within another.


use std::num::NonZeroUsize;

use crate::baseline::{self, Gene, MAX_OVERLAP};
use crate::coding::SuffixArena;
use crate::orfs::Strand;
use crate::overlap::{Geometrics, OverlapDist};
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

/// Overlap-length band lower edges used to cache exact upper bounds on
/// `Adjacency` for pruning in `decode_impl`.
const OV_BAND_MIN: [usize; 4] = [1, 17, 65, 257];

/// Precomputed exact upper bounds on `Adjacency` weights, indexed directly by
/// candidate strand `g_s` (`0 = Forward, 1 = Reverse`) and predecessor strand
/// `hs`, so `decode_dp_counting_once` pays zero setup cost per contig.
#[derive(Clone, Debug, PartialEq)]
struct AdjacencyBounds {
    max_near_s: [[f64; 2]; 2],
    max_near_both: [f64; 2],
    /// For each band `b` (`o >= OV_BAND_MIN[b]`), `[g_s][hs]` upper bound on `overlap.weight(o)`.
    max_ov_s: [[[f64; 2]; 2]; 4],
    max_ov_both: [[f64; 2]; 4],
}

impl AdjacencyBounds {
    fn compute(near: &[Vec<f64>; 3], overlap: Option<&[OverlapWeights; 3]>) -> Self {
        let arr_ix = [
            [Arrangement::Tandem.index(), Arrangement::Divergent.index()],
            [Arrangement::Convergent.index(), Arrangement::Tandem.index()],
        ];
        let raw_near: [f64; 3] = std::array::from_fn(|a| near[a].iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let max_near_s = [
            [raw_near[arr_ix[0][0]], raw_near[arr_ix[0][1]]],
            [raw_near[arr_ix[1][0]], raw_near[arr_ix[1][1]]],
        ];
        let max_near_both = [max_near_s[0][0].max(max_near_s[0][1]), max_near_s[1][0].max(max_near_s[1][1])];
        let raw_ov: [[f64; 3]; 4] = overlap.map_or([[f64::NEG_INFINITY; 3]; 4], |ov| {
            std::array::from_fn(|b| std::array::from_fn(|a| ov[a].max_weight_from(OV_BAND_MIN[b])))
        });
        let max_ov_s: [[[f64; 2]; 2]; 4] = std::array::from_fn(|b| {
            [
                [raw_ov[b][arr_ix[0][0]], raw_ov[b][arr_ix[0][1]]],
                [raw_ov[b][arr_ix[1][0]], raw_ov[b][arr_ix[1][1]]],
            ]
        });
        let max_ov_both: [[f64; 2]; 4] = std::array::from_fn(|b| {
            [
                max_ov_s[b][0][0].max(max_ov_s[b][0][1]),
                max_ov_s[b][1][0].max(max_ov_s[b][1][1]),
            ]
        });
        Self { max_near_s, max_near_both, max_ov_s, max_ov_both }
    }

    /// An upper bound on every weight, given the `far` ones.
    fn max(&self, far: &[f64; 3]) -> f64 {
        self.max_near_both.iter().chain(&self.max_ov_both[0]).chain(far).copied().fold(f64::NEG_INFINITY, f64::max)
    }
}

/// The β weights: per [`Arrangement`], one weight for each distance below
/// [`NEAR`] and one for all distances ≥ [`NEAR`]. Either overlaps are
/// limited to [`MAX_OVERLAP`] bp and `near` holds the distances
/// `-MAX_OVERLAP..NEAR`, or they are not and `near` holds `0..NEAR`, the
/// overlaps' weights in `overlap`.
#[derive(Clone, Debug, PartialEq)]
pub struct Adjacency {
    near: [Vec<f64>; 3],
    far: [f64; 3],
    /// The longest overlap allowed, if any.
    limit: Option<usize>,
    /// Without a limit: the weight of each overlap length, per arrangement.
    overlap: Option<[OverlapWeights; 3]>,
    bounds: AdjacencyBounds,
}

/// The weights of overlaps of any length, for one arrangement: `table[o − 1]`
/// for an overlap of `o` bp, and beyond the table, `ln P(o)` under `tail`'s
/// distribution plus its offset (or the table's last weight without one).
#[derive(Clone, Debug, PartialEq)]
pub struct OverlapWeights {
    table: Vec<f64>,
    tail: Option<(OverlapDist, f64)>,
    tail_fast: Option<(f64, f64, f64, f64)>,
}

impl OverlapWeights {
    #[inline]
    fn weight(&self, o: usize) -> f64 {
        if let Some(&w) = self.table.get(o - 1) {
            return w;
        }
        if let Some((a0, a1, s0, s1)) = self.tail_fast {
            let om1 = (o - 1) as f64;
            return crate::coding::log_sum_exp2(a0 + om1 * s0, a1 + om1 * s1);
        }
        match &self.tail {
            Some((dist, offset)) => dist.ln_p(o) + offset,
            None => *self.table.last().expect("empty overlap table"),
        }
    }


    /// Exact upper bound on `self.weight(o)` for all overlaps `o >= min_o` (1-indexed).
    fn max_weight_from(&self, min_o: usize) -> f64 {
        let mut hi = f64::NEG_INFINITY;
        if min_o <= self.table.len() {
            for &w in &self.table[min_o - 1..] {
                if w > hi {
                    hi = w;
                }
            }
        }
        let o_tail = min_o.max(self.table.len() + 1);
        let tail_hi = if let Some((_, _, s0, s1)) = self.tail_fast {
            if s0 <= 0.0 && s1 <= 0.0 {
                // Geometric mixture tail is monotonically non-increasing; add 1e-6
                // margin above softplus_neg's 5e-9 max approximation error.
                self.weight(o_tail) + 1e-6
            } else {
                f64::INFINITY
            }
        } else if let Some((dist, offset)) = &self.tail {
            dist.ln_p(o_tail) + offset + 1e-6
        } else {
            *self.table.last().expect("empty overlap table")
        };
        hi.max(tail_hi)
    }

    /// The learned distribution, if any.
    pub fn dist(&self) -> Option<&OverlapDist> {
        self.tail.as_ref().map(|(d, _)| d)
    }
}

impl Adjacency {
    /// All zero, overlaps limited to [`MAX_OVERLAP`]: the chain decoder then
    /// gives the same total score as the α-only decoder.
    pub fn zero() -> Self {
        let near = std::array::from_fn(|_| vec![0.0; N_NEAR]);
        let bounds = AdjacencyBounds::compute(&near, None);
        Adjacency { near, far: [0.0; 3], limit: Some(MAX_OVERLAP), overlap: None, bounds }
    }

    /// Weights from a function of arrangement and distance (called for every
    /// distance in `-MAX_OVERLAP..NEAR`, and with `None` for the far weight),
    /// overlaps limited to [`MAX_OVERLAP`].
    pub fn from_fn(mut f: impl FnMut(Arrangement, Option<isize>) -> f64) -> Self {
        let near = Arrangement::ALL.map(|a| (0..N_NEAR).map(|i| f(a, Some(i as isize - MAX_OVERLAP as isize))).collect());
        let far = Arrangement::ALL.map(|a| f(a, None));
        let bounds = AdjacencyBounds::compute(&near, None);
        Adjacency { near, far, limit: Some(MAX_OVERLAP), overlap: None, bounds }
    }

    /// Weights from a function of arrangement and distance, overlaps of any
    /// length allowed: `f` is called for every distance in `-longest..NEAR`
    /// and with `None` for the far weight; longer overlaps take the weight of
    /// `longest`.
    pub fn from_fn_any_overlap(longest: usize, mut f: impl FnMut(Arrangement, Option<isize>) -> f64) -> Self {
        assert!(longest >= 1);
        let near = Arrangement::ALL.map(|a| (0..NEAR).map(|d| f(a, Some(d as isize))).collect());
        let overlap = Some(Arrangement::ALL.map(|a| OverlapWeights {
            table: (1..=longest).map(|o| f(a, Some(-(o as isize)))).collect(),
            tail: None,
            tail_fast: None,
        }));
        let far = Arrangement::ALL.map(|a| f(a, None));
        let bounds = AdjacencyBounds::compute(&near, overlap.as_ref());
        Adjacency { near, far, limit: None, overlap, bounds }
    }

    /// The longest overlap allowed, if any.
    pub fn limit(&self) -> Option<usize> {
        self.limit
    }

    /// Without a limit, the overlap weights of arrangement `a`.
    pub fn overlap_weights(&self, a: Arrangement) -> Option<&OverlapWeights> {
        self.overlap.as_ref().map(|o| &o[a.index()])
    }

    /// Learned overlap distributions for all 3 arrangements, when fitted.
    pub(crate) fn overlap_dists(&self) -> Option<[OverlapDist; 3]> {
        let ov = self.overlap.as_ref()?;
        let d0 = ov[0].dist()?.clone();
        let d1 = ov[1].dist()?.clone();
        let d2 = ov[2].dist()?.clone();
        Some([d0, d1, d2])
    }

    /// β for arrangement `a` at distance `d` (≥ −limit, if there is one).
    #[inline]
    pub fn at(&self, a: Arrangement, d: isize) -> f64 {
        let i = match (self.limit, &self.overlap) {
            (None, Some(overlap)) if d < 0 => return overlap[a.index()].weight(d.unsigned_abs()),
            (None, _) => d as usize,
            (Some(l), _) => {
                assert!(d >= -(l as isize), "genes overlap by more than the limit");
                (d + l as isize) as usize
            }
        };
        if i < self.near[a.index()].len() { self.near[a.index()][i] } else { self.far[a.index()] }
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
/// between consecutive genes, such that no gene lies within another (shares
/// an end with it, or is contained in it) and, if β has a limit, no two
/// genes overlap by more than it. Returned sorted by contig position. With
/// a limit, every gene must be longer than it.
///
/// Exact. The genes of a legal call are ordered (both ends increase), and
/// "consecutive" means consecutive in that order. With candidates sorted by
/// end, the best call ending in candidate g is
///
/// ```text
/// F(g) = α_g + max(0, max over legal predecessors h of F(h) + β(h, g))
/// ```
///
/// where h is a legal predecessor if it starts and ends before g (and, with
/// a limit L, ends at most L bp after g starts). With a limit, any two genes
/// of such a chain are legal, not only consecutive ones: as in
/// [`crate::predict::decode`], their intervals shrunk by L / 2 at each end
/// are disjoint. Without one, genes that are not consecutive may overlap
/// too, if the gene between them is covered by both; β, which penalizes
/// long overlaps, makes that rare.
///
/// Predecessors at least [`NEAR`] bp away all take their arrangement's far
/// weight, so they are covered by a running maximum of F per strand; only
/// the ones nearer than that are visited one by one. Ties go to the call
/// found first in a deterministic order, so the result does not depend on the
/// input order.
pub fn decode(cands: Vec<Scored>, beta: &Adjacency) -> Vec<Scored> {
    decode_impl(cands, None, beta).0
}

/// As [`decode`], also returning the optimal chain score `max(0, max_g F(g))`.
pub fn decode_with_score(cands: Vec<Scored>, beta: &Adjacency) -> (Vec<Scored>, f64) {
    decode_impl(cands, None, beta)
}

/// Where a candidate's coding evidence is: its ORF's suffix scores (an
/// index into [`SharedBases::scores`]; see
/// [`crate::coding::CodingModel::suffix_scores`]), the gene's first codon
/// in them, whether it ends in a stop codon, and its cached whole-gene coding
/// mixture score (`scores[orf].score_at(first)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    pub orf: usize,
    pub first: usize,
    pub stop: bool,
    pub mix_all: f64,
}

/// The coding evidence of the candidates, so that two overlapping genes
/// count the bases they share once ([`decode_counting_once`]).
pub struct SharedBases<'a> {
    /// Flat suffix-score arena indexed by `Evidence::orf`.
    pub scores: &'a SuffixArena,
    /// Per candidate, in the candidates' order.
    pub evidence: Vec<Evidence>,
    /// Never forgive negative shared coding evidence (clamp shared coding
    /// subtraction to ≥ 0).
    pub nonneg: bool,
    /// Per-bp saved intergenic credit (`-ln(1 - q)` in generative mode) to
    /// subtract once on overlapping bases so they are not credited twice.
    pub saved_ig_per_bp: f64,
}

impl SharedBases<'_> {
    /// The coding score of the `o` bp at one end of a gene (its 3′ end if
    /// `three_prime`, else its 5′ end): what the gene's own coding score
    /// gets from them, in whole codons (a partly covered codon counts; the
    /// stop codon has none). The gene's coding score is this plus that of
    /// the rest.
    #[inline]
    fn end_score(&self, e: &Evidence, o: usize, three_prime: bool) -> f64 {
        let m = if three_prime {
            o.saturating_sub(if e.stop { 3 } else { 0 }).div_ceil(3)
        } else {
            o.div_ceil(3)
        };
        self.scores.shared_drop_with_all(e.orf, e.first, m, three_prime, e.mix_all)
    }

    /// What to take off the score of `left` (on strand `left_fwd`) and `right`
    /// (on strand `right_rev`), consecutive, for the `o` bp they share: the
    /// smaller of the two genes' coding scores of those bases (clamped to ≥ 0
    /// when `nonneg`), plus the saved-intergenic term of the shared bases.
    #[inline]
    fn shared_coding(&self, left_fwd: bool, el: &Evidence, right_rev: bool, er: &Evidence, o: usize) -> f64 {
        let l = self.end_score(el, o, left_fwd);
        if self.nonneg && l <= 0.0 {
            return 0.0;
        }
        let r = self.end_score(er, o, right_rev);
        let sh = l.min(r);
        if self.nonneg { sh.max(0.0) } else { sh }
    }
}

/// As [`decode`], but two consecutive genes that overlap count the coding
/// evidence of the bases they share once ([`SharedBases`]): α sums each
/// gene's evidence over its whole length, so without this an overlap would
/// count twice, and a gene on another frame or strand of a real gene (a
/// shadow ORF, whose coding score can be positive) would get the real
/// gene's evidence for free. A hard limit on overlaps was a crude guard
/// against this. Only for β without a limit.
pub fn decode_counting_once(cands: Vec<Scored>, shared: &SharedBases, beta: &Adjacency) -> Vec<Scored> {
    decode_counting_once_with_score(cands, shared, beta).0
}

/// Reusable scratch buffers for chain decoding.
#[derive(Clone, Debug, Default)]
pub(crate) struct DpScratch {
    ends: Vec<usize>,
    lefts: Vec<usize>,
    strands: Vec<u8>,
    scores: Vec<f64>,
    orig_idx: Vec<usize>,
    keyed_packed: Vec<(u64, u32)>,
    ev: Vec<Evidence>,
    f: Vec<f64>,
    back: Vec<usize>,
    run_val: [Vec<f64>; 2],
    run_idx: [Vec<usize>; 2],
}

/// As [`decode_counting_once`], also returning the optimal chain score.
pub fn decode_counting_once_with_score(cands: Vec<Scored>, shared: &SharedBases, beta: &Adjacency) -> (Vec<Scored>, f64) {
    let mut scratch = DpScratch::default();
    decode_counting_once_with_score_into(&cands, shared, beta, &mut scratch)
}

/// As [`decode_counting_once_with_score`], reusing caller-owned `scratch` buffers.
pub(crate) fn decode_counting_once_with_score_into(
    cands: &[Scored],
    shared: &SharedBases,
    beta: &Adjacency,
    scratch: &mut DpScratch,
) -> (Vec<Scored>, f64) {
    assert_eq!(cands.len(), shared.evidence.len());
    assert!(beta.limit().is_none(), "counting shared bases once is for β without an overlap limit");
    decode_impl_into(cands, Some(shared), beta, scratch)
}

const NO_PRED: usize = usize::MAX;

/// Safe lower threshold on `f[j]` such that `f[j] <= thresh` guarantees
/// `(f[j] + max_w) - min_sg <= best` in IEEE-754 arithmetic.
#[inline(always)]
fn prune_thresh(best: f64, max_w: f64, min_sg: f64) -> f64 {
    let raw = best + min_sg - max_w;
    raw - 1e-9 * (best.abs() + min_sg + max_w.abs() + 1.0)
}

fn decode_impl(cands: Vec<Scored>, shared: Option<&SharedBases>, beta: &Adjacency) -> (Vec<Scored>, f64) {
    let mut scratch = DpScratch::default();
    decode_impl_into(&cands, shared, beta, &mut scratch)
}

fn decode_impl_into(
    cands: &[Scored],
    shared: Option<&SharedBases>,
    beta: &Adjacency,
    scratch: &mut DpScratch,
) -> (Vec<Scored>, f64) {
    let limit = beta.limit();
    if let Some(l) = limit {
        for c in cands {
            assert!(c.gene.len() > l, "gene shorter than the overlap limit");
        }
    }
    let n = cands.len();
    scratch.ends.clear();
    scratch.lefts.clear();
    scratch.strands.clear();
    scratch.scores.clear();
    scratch.orig_idx.clear();
    scratch.ends.reserve(n);
    scratch.lefts.reserve(n);
    scratch.strands.reserve(n);
    scratch.scores.reserve(n);
    scratch.orig_idx.reserve(n);
    let mut packed_ok = false;
    if n < (1usize << 31) {
        scratch.keyed_packed.clear();
        scratch.keyed_packed.reserve(n);
        let mut overflow = false;
        for (i, c) in cands.iter().enumerate() {
            if c.gene.right > u32::MAX as usize {
                overflow = true;
                break;
            }
            let hi = ((c.gene.right as u64) << 32) | (c.gene.left as u64);
            let lo = (u32::from(c.gene.strand == Strand::Reverse) << 31) | (i as u32);
            scratch.keyed_packed.push((hi, lo));
        }
        if !overflow {
            scratch.keyed_packed.sort_unstable();
            for &(hi, lo) in &scratch.keyed_packed {
                let i = (lo & 0x7fff_ffff) as usize;
                scratch.ends.push((hi >> 32) as usize);
                scratch.lefts.push((hi & 0xffff_ffff) as usize);
                scratch.strands.push((lo >> 31) as u8);
                scratch.scores.push(cands[i].score);
                scratch.orig_idx.push(i);
            }
            packed_ok = true;
        }
    }
    if !packed_ok {
        let mut keyed: Vec<(usize, usize, u8, usize)> = cands
            .iter()
            .enumerate()
            .map(|(i, c)| (c.gene.right, c.gene.left, u8::from(c.gene.strand == Strand::Reverse), i))
            .collect();
        keyed.sort_unstable();
        for &(r, l, s, i) in &keyed {
            scratch.ends.push(r);
            scratch.lefts.push(l);
            scratch.strands.push(s);
            scratch.scores.push(cands[i].score);
            scratch.orig_idx.push(i);
        }
    }

    let shared_ov = shared.zip(beta.overlap.as_ref());
    scratch.ev.clear();
    if let Some((sh, _)) = shared_ov {
        scratch.ev.reserve(n);
        for &i in &scratch.orig_idx {
            scratch.ev.push(sh.evidence[i]);
        }
    }
    let mut state = DpState::from_scratch(scratch);
    state.step(&scratch.ends, &scratch.lefts, &scratch.strands, &scratch.scores, &scratch.ev, shared_ov, beta, None, None);
    state.return_to_scratch(scratch);

    // The best call ends in the candidate with the largest F, if positive.
    let mut last = NO_PRED;
    let mut top = 0.0;
    for (i, &v) in scratch.f.iter().enumerate() {
        if v > top {
            top = v;
            last = i;
        }
    }
    let mut out = Vec::new();
    while last != NO_PRED {
        out.push(cands[scratch.orig_idx[last]].clone());
        last = scratch.back[last];
    }
    out.sort_by_key(|c| (c.gene.left, c.gene.right, c.gene.strand == Strand::Reverse));
    (out, top)
}

/// Like [`decode`], or [`decode_counting_once`] when `shared` is `Some`, on an
/// `n`-bp circle. The last gene connects to the first (`k` genes, `k` pairs, and
/// a single gene pairs with itself). Scores are cut-independent. Candidates may
/// lie on any lap if at most `n` bp. Returns the original candidates sorted by
/// position.
///
/// Exact up to rounding. Run the linear decoder over two laps, starting chains
/// only at the first copy of `a`. Then `F(a, lap 2) - F(a, lap 1)` is the best
/// closed call through `a`. For any other candidate `k` reached on lap 1,
/// `F(k, lap 2) - F(k, lap 1)` upper-bounds every closed call through `k`,
/// since walking the call reaches the second copy. Only candidates above `best`
/// (or unreached on lap 1) remain. Most chromosomes finish on the first anchor.
/// Plasmids may need more passes.
pub(crate) fn decode_circle(cands: &[Scored], shared: Option<&SharedBases>, beta: &Adjacency, n: usize) -> (Vec<Scored>, f64) {
    if let Some(l) = beta.limit() {
        assert!(cands.iter().all(|c| c.gene.len() > l), "gene shorter than the overlap limit");
    }
    // Max a gene can add besides its score (unbounded if shared bases can add).
    let max_beta = if shared.is_none_or(|s| s.nonneg && s.saved_ig_per_bp >= 0.0) { beta.bounds.max(&beta.far) } else { f64::INFINITY };
    // Upper bound on any call from `alive`, at most one gene per ORF (stop).
    let same_orf = |&a: &usize, &b: &usize| {
        let (a, b) = (&cands[a].gene, &cands[b].gene);
        a.strand == b.strand && if a.strand == Strand::Forward { a.right == b.right } else { a.left == b.left }
    };
    let bound = |alive: &[usize]| -> f64 {
        alive.chunk_by(same_orf).map(|orf| orf.iter().map(|&k| cands[k].score + max_beta).fold(0.0, f64::max)).sum()
    };
    let mut alive: Vec<usize> = (0..cands.len()).collect();
    let mut best = 0.0;
    let mut call: Vec<usize> = Vec::new();
    let mut origin = None;
    while bound(&alive) > best {
        let top = alive.iter().map(|&k| cands[k].score).fold(f64::NEG_INFINITY, f64::max);
        let mut tied = alive.iter().copied().filter(|&k| cands[k].score == top);
        let mut anchor = tied.next().expect("a bound above 0");
        // Of several, the first from a place that does not depend on the cut.
        for k in tied {
            let origin = *origin.get_or_insert_with(|| baseline::origin(cands.iter().map(|c| &c.gene), n));
            let place = |k: usize| {
                let g = &cands[k].gene;
                ((g.left % n + n - origin) % n, g.len(), g.strand == Strand::Reverse)
            };
            if place(k) < place(anchor) {
                anchor = k;
            }
        }
        let shared_ov = shared.zip(beta.overlap.as_ref());
        let mut laps = CircleLaps::new(cands, &alive, anchor, n, shared_ov);
        let start = laps.start();
        let mut state = DpState::with_capacity(laps.init_cap());
        let mut via_a2 = Vec::with_capacity(laps.init_cap());
        state.skip_unreachable(start);
        via_a2.resize(start, false);
        laps.step(&mut state, &mut via_a2, shared_ov, beta);

        let min_p2_for_exit = laps.min_p2_for_exit(&state);
        let mut chunk = 64usize;
        while !laps.done() {
            if laps.is_coalesced(&state, &via_a2, min_p2_for_exit, n) {
                break;
            }
            laps.push_lap2_chunk(n, shared_ov.is_some(), chunk);
            chunk = (chunk * 2).min(512);
            laps.step(&mut state, &mut via_a2, shared_ov, beta);
        }

        let end = laps.end_anchor.expect("anchor processed on lap 2");
        // Relative to F (two laps, up to ~1e6). Too small only adds a pass.
        let rounding = 1e-12 * state.f.iter().copied().fold(1.0, f64::max);
        let gain = laps.gains(&state, cands.len());
        if gain[anchor] > best {
            best = gain[anchor];
            call.clear();
            let mut cur = end;
            while cur != start {
                cur = state.back[cur];
                call.push(laps.order[cur]);
            }
        }
        alive.retain(|&k| k != anchor && gain[k] > best + rounding);
    }
    let mut out: Vec<Scored> = call.into_iter().map(|k| cands[k].clone()).collect();
    out.sort_by_key(|c| (c.gene.left, c.gene.right, c.gene.strand == Strand::Reverse));
    (out, best)
}

/// Staged two-lap layout for [`decode_circle`]. Builds lap 1 (plus any lap-2
/// items sorting before it ends), then appends lap 2 in chunks until early exit
/// or completion.
struct CircleLaps {
    m: usize,
    anchor_pos: usize,
    suffix_min_left: Vec<usize>,
    ends: Vec<usize>,
    lefts: Vec<usize>,
    strands: Vec<u8>,
    scores: Vec<f64>,
    order: Vec<usize>,
    ev: Vec<Evidence>,
    lap1_pos: Vec<usize>,
    lap2_pos: Vec<usize>,
    /// `Some(j1 + 1)` when merged index `i` is the Lap-2 copy of `lap1[j1]`.
    lap2_of: Vec<Option<NonZeroUsize>>,
    end_anchor: Option<usize>,
}

impl CircleLaps {
    fn new(
        cands: &[Scored],
        alive: &[usize],
        anchor: usize,
        n: usize,
        shared_ov: Option<(&SharedBases, &[OverlapWeights; 3])>,
    ) -> Self {
        let mut lap1 = one_lap(cands, alive, anchor, n);
        let m = lap1.order.len();
        let anchor_pos = lap1.order.iter().position(|&k| k == anchor).expect("anchor in alive");
        let mut suffix_min_left = vec![usize::MAX; m];
        let mut cur_min = usize::MAX;
        for j in (0..m).rev() {
            cur_min = cur_min.min(lap1.lefts[j]);
            suffix_min_left[j] = cur_min;
        }
        let init_cap = m + m.min(256);
        let split_p1 = lap1.ends.partition_point(|&e| e < lap1.ends[0] + n);
        let mut lap2_pos = Vec::with_capacity(m.min(256));
        let mut end_anchor = None;
        let (ends, lefts, strands, order, lap1_pos, lap2_of) = if split_p1 == m {
            // Fast path (~99% of calls). Lap 1 ends strictly before Lap 2 starts,
            // so reuse `lap1`'s vectors directly without copying.
            let mut ends = std::mem::take(&mut lap1.ends);
            let mut lefts = std::mem::take(&mut lap1.lefts);
            let mut strands = std::mem::take(&mut lap1.strands);
            let mut order = std::mem::take(&mut lap1.order);
            ends.reserve(m.min(256));
            lefts.reserve(m.min(256));
            strands.reserve(m.min(256));
            order.reserve(m.min(256));
            let lap1_pos = (0..m).collect();
            let mut lap2_of = Vec::with_capacity(init_cap);
            lap2_of.resize(m, None);
            (ends, lefts, strands, order, lap1_pos, lap2_of)
        } else {
            let mut ends = Vec::with_capacity(init_cap);
            let mut lefts = Vec::with_capacity(init_cap);
            let mut strands = Vec::with_capacity(init_cap);
            let mut order = Vec::with_capacity(init_cap);
            let mut lap1_pos = Vec::with_capacity(m);
            let mut lap2_of = Vec::with_capacity(init_cap);
            ends.extend_from_slice(&lap1.ends[..split_p1]);
            lefts.extend_from_slice(&lap1.lefts[..split_p1]);
            strands.extend_from_slice(&lap1.strands[..split_p1]);
            order.extend_from_slice(&lap1.order[..split_p1]);
            lap1_pos.extend(0..split_p1);
            lap2_of.resize(split_p1, None);
            let mut p1 = split_p1;
            while p1 < m {
                let p2 = lap2_pos.len();
                let take_lap1 = p2 >= m
                    || (lap1.ends[p1], lap1.lefts[p1], lap1.strands[p1], lap1.order[p1])
                        <= (lap1.ends[p2] + n, lap1.lefts[p2] + n, lap1.strands[p2], lap1.order[p2]);
                let idx = ends.len();
                if take_lap1 {
                    lap1_pos.push(idx);
                    lap2_of.push(None);
                    ends.push(lap1.ends[p1]);
                    lefts.push(lap1.lefts[p1]);
                    strands.push(lap1.strands[p1]);
                    order.push(lap1.order[p1]);
                    p1 += 1;
                } else {
                    lap2_pos.push(idx);
                    lap2_of.push(NonZeroUsize::new(p2 + 1));
                    if p2 == anchor_pos {
                        end_anchor = Some(idx);
                    }
                    ends.push(lap1.ends[p2] + n);
                    lefts.push(lap1.lefts[p2] + n);
                    strands.push(lap1.strands[p2]);
                    order.push(lap1.order[p2]);
                }
            }
            (ends, lefts, strands, order, lap1_pos, lap2_of)
        };
        let mut scores = Vec::with_capacity(init_cap);
        scores.extend(order.iter().map(|&k| cands[k].score));
        let mut ev = Vec::with_capacity(if shared_ov.is_some() { init_cap } else { 0 });
        if let Some((sh, _)) = shared_ov {
            ev.extend(order.iter().map(|&k| sh.evidence[k]));
        }
        Self { m, anchor_pos, suffix_min_left, ends, lefts, strands, scores, order, ev, lap1_pos, lap2_pos, lap2_of, end_anchor }
    }

    fn init_cap(&self) -> usize {
        self.m + self.m.min(256)
    }

    fn start(&self) -> usize {
        self.lap1_pos[self.anchor_pos]
    }

    fn done(&self) -> bool {
        self.lap2_pos.len() >= self.m
    }

    fn step(
        &self,
        state: &mut DpState,
        via_a2: &mut Vec<bool>,
        shared_ov: Option<(&SharedBases, &[OverlapWeights; 3])>,
        beta: &Adjacency,
    ) {
        state.step(
            &self.ends,
            &self.lefts,
            &self.strands,
            &self.scores,
            &self.ev,
            shared_ov,
            beta,
            Some(self.start()),
            Some((via_a2, self.end_anchor)),
        );
    }

    /// Smallest lap-2 cursor `p2` that allows early exit, past `anchor_pos`
    /// and every candidate unreachable on lap 1.
    fn min_p2_for_exit(&self, state: &DpState) -> usize {
        let mut min_p2 = self.anchor_pos + 1;
        for j in (min_p2..self.m).rev() {
            if state.f[self.lap1_pos[j]] == f64::NEG_INFINITY {
                min_p2 = j + 1;
                break;
            }
        }
        min_p2
    }

    /// True when every active predecessor of remaining lap-2 candidates is a
    /// lap-2 copy bounded by `F_1 + gain[anchor]`, so induction bounds all
    /// remaining candidates.
    fn is_coalesced(&self, state: &DpState, via_a2: &[bool], min_p2_for_exit: usize, n: usize) -> bool {
        let p2 = self.lap2_pos.len();
        let Some(ea) = self.end_anchor else { return false };
        if p2 < min_p2_for_exit || state.f[ea] == f64::NEG_INFINITY {
            return false;
        }
        let gain_a = state.f[ea] - state.f[self.start()];
        let is_bounded = |idx: usize| -> bool {
            let fv = state.f[idx];
            if fv == f64::NEG_INFINITY || via_a2[idx] {
                return true;
            }
            self.lap2_of[idx].is_some_and(|j1| fv <= state.f[self.lap1_pos[j1.get() - 1]] + gain_a)
        };
        let cur = self.ends.len();
        let l_min = self.suffix_min_left[p2] + n;
        let far_cut = count_at_most(&self.ends, cur, l_min.saturating_sub(NEAR));
        (0..2).all(|s| state.run_val[s][far_cut] == f64::NEG_INFINITY || is_bounded(state.run_idx[s][far_cut]))
            && (far_cut..cur).all(is_bounded)
    }

    fn push_lap2_chunk(&mut self, n: usize, has_ev: bool, chunk: usize) {
        let p2 = self.lap2_pos.len();
        let batch_end = (p2 + chunk).min(self.m);
        for j in p2..batch_end {
            let idx = self.ends.len();
            let src = self.lap1_pos[j];
            self.lap2_pos.push(idx);
            self.lap2_of.push(NonZeroUsize::new(j + 1));
            if j == self.anchor_pos {
                self.end_anchor = Some(idx);
            }
            self.ends.push(self.ends[src] + n);
            self.lefts.push(self.lefts[src] + n);
            self.strands.push(self.strands[src]);
            self.scores.push(self.scores[src]);
            self.order.push(self.order[src]);
            if has_ev {
                self.ev.push(self.ev[src]);
            }
        }
    }

    /// Per-candidate `F(lap 2) - F(lap 1)`. Unreachable lap-1 entries get `+∞`.
    /// Pruned tail entries get `-∞`.
    fn gains(&self, state: &DpState, total_cands: usize) -> Vec<f64> {
        let mut gain = vec![f64::NEG_INFINITY; total_cands];
        for (j, &p2_idx) in self.lap2_pos.iter().enumerate() {
            let src = self.lap1_pos[j];
            let k = self.order[src];
            let before = state.f[src];
            gain[k] = if before > f64::NEG_INFINITY { state.f[p2_idx] - before } else { f64::INFINITY };
        }
        gain
    }
}

struct SortedCands {
    ends: Vec<usize>,
    lefts: Vec<usize>,
    strands: Vec<u8>,
    order: Vec<usize>,
}

/// Sort `indices` of `cands` by `(right, left, reverse strand, index)`, with
/// `left` mapped by `map_left`. Uses packed `(u64, u32)` keys with stable
/// driftsort (which merges monotonic reading-frame runs in O(m)) when values
/// fit in `u32`, falling back to `usize` tuples otherwise.
fn sort_cands(
    cands: &[Scored],
    indices: impl ExactSizeIterator<Item = usize> + Clone,
    map_left: impl Fn(usize, &Gene) -> usize,
) -> SortedCands {
    let m = indices.len();
    let mut ends = Vec::with_capacity(m);
    let mut lefts = Vec::with_capacity(m);
    let mut strands = Vec::with_capacity(m);
    let mut order = Vec::with_capacity(m);
    let mut packed_ok = false;
    if cands.len() < (1usize << 31) {
        let mut keyed: Vec<(u64, u32)> = Vec::with_capacity(m);
        let mut overflow = false;
        for k in indices.clone() {
            let g = &cands[k].gene;
            let left = map_left(k, g);
            let right = left + g.len();
            if right > u32::MAX as usize {
                overflow = true;
                break;
            }
            let hi = ((right as u64) << 32) | (left as u64);
            let lo = (u32::from(g.strand == Strand::Reverse) << 31) | (k as u32);
            keyed.push((hi, lo));
        }
        if !overflow {
            keyed.sort_unstable();
            for &(hi, lo) in &keyed {
                ends.push((hi >> 32) as usize);
                lefts.push((hi & 0xffff_ffff) as usize);
                strands.push((lo >> 31) as u8);
                order.push((lo & 0x7fff_ffff) as usize);
            }
            packed_ok = true;
        }
    }
    if !packed_ok {
        let mut keyed: Vec<(usize, usize, u8, usize)> = indices
            .map(|k| {
                let g = &cands[k].gene;
                let left = map_left(k, g);
                (left + g.len(), left, u8::from(g.strand == Strand::Reverse), k)
            })
            .collect();
        keyed.sort_unstable();
        for (r, l, s, k) in keyed {
            ends.push(r);
            lefts.push(l);
            strands.push(s);
            order.push(k);
        }
    }
    SortedCands { ends, lefts, strands, order }
}

/// The candidates `alive` on one lap of an `n`-bp circle from `anchor`'s left
/// end, sorted by `(right, left, reverse strand, index)`. Lap 2 is the same
/// order shifted by `+n`.
fn one_lap(cands: &[Scored], alive: &[usize], anchor: usize, n: usize) -> SortedCands {
    let origin = cands[anchor].gene.left % n;
    sort_cands(cands, alive.iter().copied(), |k, g| match (g.left % n + n - origin) % n {
        0 if k != anchor => n, // after the anchor, not with it
        left => left,
    })
}

struct DpState {
    f: Vec<f64>,
    back: Vec<usize>,
    run_val: [Vec<f64>; 2],
    run_idx: [Vec<usize>; 2],
    before: usize,
    prev_g_left: usize,
    prev_split: usize,
    prev_far: usize,
}

impl DpState {
    fn from_scratch(scratch: &mut DpScratch) -> Self {
        let mut f = std::mem::take(&mut scratch.f);
        let mut back = std::mem::take(&mut scratch.back);
        let mut run_val = std::mem::take(&mut scratch.run_val);
        let mut run_idx = std::mem::take(&mut scratch.run_idx);
        f.clear();
        back.clear();
        for rv in &mut run_val {
            rv.clear();
            rv.push(f64::NEG_INFINITY);
        }
        for ri in &mut run_idx {
            ri.clear();
            ri.push(0);
        }
        Self { f, back, run_val, run_idx, before: 0, prev_g_left: usize::MAX, prev_split: 0, prev_far: 0 }
    }

    fn return_to_scratch(self, scratch: &mut DpScratch) {
        scratch.f = self.f;
        scratch.back = self.back;
        scratch.run_val = self.run_val;
        scratch.run_idx = self.run_idx;
    }

    fn with_capacity(cap: usize) -> Self {
        fn pair<T: Copy>(cap: usize, v: T) -> [Vec<T>; 2] {
            std::array::from_fn(|_| {
                let mut buf = Vec::with_capacity(cap + 1);
                buf.push(v);
                buf
            })
        }
        Self {
            f: Vec::with_capacity(cap),
            back: Vec::with_capacity(cap),
            run_val: pair(cap, f64::NEG_INFINITY),
            run_idx: pair(cap, 0),
            before: 0,
            prev_g_left: usize::MAX,
            prev_split: 0,
            prev_far: 0,
        }
    }

    /// Fill `0..count` as unreachable (`F = -∞`), for candidates before an anchor.
    fn skip_unreachable(&mut self, count: usize) {
        self.f.resize(count, f64::NEG_INFINITY);
        self.back.resize(count, NO_PRED);
        for rv in &mut self.run_val {
            rv.resize(count + 1, f64::NEG_INFINITY);
        }
        for ri in &mut self.run_idx {
            ri.resize(count + 1, 0);
        }
    }

    /// Extend DP buffers to `n` entries, returning the first unprocessed index
    /// (or `None` if already at or past `n`).
    fn resize_for_step(&mut self, n: usize, via_a2: Option<&mut Vec<bool>>) -> Option<usize> {
        let start = self.f.len();
        if start >= n {
            return None;
        }
        self.f.resize(n, 0.0);
        self.back.resize(n, NO_PRED);
        for rv in &mut self.run_val {
            rv.resize(n + 1, f64::NEG_INFINITY);
        }
        for ri in &mut self.run_idx {
            ri.resize(n + 1, 0);
        }
        if let Some(via) = via_a2 {
            via.resize(n, false);
        }
        Some(start)
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        ends: &[usize],
        lefts: &[usize],
        strands: &[u8],
        scores: &[f64],
        ev: &[Evidence],
        shared_ov: Option<(&SharedBases, &[OverlapWeights; 3])>,
        beta: &Adjacency,
        anchor: Option<usize>,
        via_a2: Option<(&mut Vec<bool>, Option<usize>)>,
    ) {
        if let Some((sh, ov)) = shared_ov {
            self.step_counting_once(ends, lefts, strands, scores, ev, sh, beta, ov, anchor, via_a2);
        } else {
            self.step_simple(ends, lefts, strands, scores, beta, beta.limit(), anchor, via_a2);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_overlap_cand(
    fj: f64,
    o: usize,
    hs: usize,
    ov_s: [&OverlapWeights; 2],
    saved_ig: f64,
    sh: &SharedBases,
    ev_j: &Evidence,
    g_rev: bool,
    ev_i: &Evidence,
    best: f64,
) -> f64 {
    let v = (fj + ov_s[hs].weight(o)) - saved_ig * o as f64;
    if v <= best {
        return v;
    }
    v - sh.shared_coding(hs == 0, ev_j, g_rev, ev_i, o)
}

impl DpState {
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_counting_once(
        &mut self,
        ends: &[usize],
        lefts: &[usize],
        strands: &[u8],
        scores: &[f64],
        ev: &[Evidence],
        sh: &SharedBases,
        beta: &Adjacency,
        ov: &[OverlapWeights; 3],
        anchor: Option<usize>,
        mut via_a2: Option<(&mut Vec<bool>, Option<usize>)>,
    ) {
        let n = ends.len();
        let Some(start) = self.resize_for_step(n, via_a2.as_mut().map(|(v, _)| &mut **v)) else {
            return;
        };
        let f = &mut self.f;
        let back = &mut self.back;
        let run_val = &mut self.run_val;
        let run_idx = &mut self.run_idx;
        let far_w = [
            [beta.far(Arrangement::Tandem), beta.far(Arrangement::Divergent)],
            [beta.far(Arrangement::Convergent), beta.far(Arrangement::Tandem)],
        ];
        let arr_ix_tab = [
            [Arrangement::Tandem.index(), Arrangement::Divergent.index()],
            [Arrangement::Convergent.index(), Arrangement::Tandem.index()],
        ];
        let nonneg = sh.nonneg;
        let saved_ig = sh.saved_ig_per_bp;
        let can_prune_ov = nonneg && saved_ig >= 0.0;
        let bounds = &beta.bounds;
        let min_sg = [saved_ig, saved_ig * 17.0, saved_ig * 65.0, saved_ig * 257.0];

        let mut before = self.before;
        let mut prev_g_left = self.prev_g_left;
        let mut prev_split = self.prev_split;
        let mut prev_far = self.prev_far;
        for i in start..n {
            let g_right = ends[i];
            let g_left = lefts[i];
            let g_s = strands[i] as usize;
            let g_rev = g_s == 1;
            while ends[before] < g_right {
                before += 1;
            }
            let legal = before;
            let split = if g_left >= prev_g_left {
                count_at_most_forward(ends, prev_split, legal, g_left)
            } else {
                count_at_most(ends, legal, g_left)
            };
            let far = if g_left >= NEAR {
                let lim = g_left - NEAR;
                if g_left >= prev_g_left {
                    count_at_most_forward(ends, prev_far, split, lim)
                } else {
                    count_at_most(ends, split, lim)
                }
            } else {
                0
            };
            prev_g_left = g_left;
            prev_split = split;
            prev_far = far;

            let mut best = if anchor.is_none_or(|a| a == i) { 0.0 } else { f64::NEG_INFINITY };
            let mut arg = NO_PRED;
            for s in 0..2 {
                let rv = run_val[s][far];
                if rv > f64::NEG_INFINITY {
                    let v = rv + far_w[g_s][s];
                    if v > best {
                        best = v;
                        arg = run_idx[s][far];
                    }
                }
            }
            let arr_ix = arr_ix_tab[g_s];
            if far < split
                && (run_val[0][split] + bounds.max_near_s[g_s][0] > best
                    || run_val[1][split] + bounds.max_near_s[g_s][1] > best)
            {
                let near_s = [&beta.near[arr_ix[0]][..], &beta.near[arr_ix[1]][..]];
                let max_near = bounds.max_near_both[g_s];
                let mut thresh = prune_thresh(best, max_near, 0.0);
                let f_sl = &f[far..split];
                let ends_sl = &ends[far..split];
                let strands_sl = &strands[far..split];
                for k in 0..f_sl.len() {
                    let fj = f_sl[k];
                    if fj <= thresh {
                        continue;
                    }
                    let d = g_left - ends_sl[k];
                    let v = fj + near_s[strands_sl[k] as usize][d];
                    if v > best {
                        best = v;
                        arg = far + k;
                        thresh = prune_thresh(best, max_near, 0.0);
                    }
                }
            }
            if split < legal {
                let ev_i = &ev[i];
                let ov_s = [&ov[arr_ix[0]], &ov[arr_ix[1]]];
                if can_prune_ov {
                    let max_end = ends[legal - 1];
                    let mut b1 = split;
                    let lim1 = g_left + 16;
                    if max_end <= lim1 {
                        b1 = legal;
                    } else {
                        while b1 < legal && ends[b1] <= lim1 {
                            b1 += 1;
                        }
                    }
                    let b2 = if b1 == legal || max_end <= g_left + 64 {
                        legal
                    } else {
                        count_at_most_forward(ends, b1, legal, g_left + 64)
                    };
                    let b3 = if b2 == legal || max_end <= g_left + 256 {
                        legal
                    } else {
                        count_at_most_forward(ends, b2, legal, g_left + 256)
                    };
                    // Bands 0 (1..=16) and 1 (17..=64). Almost all candidates straddle g_left,
                    // so test `f[j] <= thresh` first.
                    for (lo, hi, b) in [(split, b1, 0usize), (b1, b2, 1usize)] {
                        if lo == hi {
                            continue;
                        }
                        let msg = min_sg[b];
                        if (run_val[0][hi] + bounds.max_ov_s[b][g_s][0]) - msg <= best
                            && (run_val[1][hi] + bounds.max_ov_s[b][g_s][1]) - msg <= best
                        {
                            continue;
                        }
                        let max_w = bounds.max_ov_both[b][g_s];
                        let mut thresh = prune_thresh(best, max_w, msg);
                        let f_sl = &f[lo..hi];
                        let lefts_sl = &lefts[lo..hi];
                        let ends_sl = &ends[lo..hi];
                        let strands_sl = &strands[lo..hi];
                        let ev_sl = &ev[lo..hi];
                        for k in 0..f_sl.len() {
                            let fj = f_sl[k];
                            if fj <= thresh {
                                continue;
                            }
                            if lefts_sl[k] >= g_left {
                                continue;
                            }
                            let o = ends_sl[k] - g_left;
                            let hs = strands_sl[k] as usize;
                            let v = eval_overlap_cand(fj, o, hs, ov_s, saved_ig, sh, &ev_sl[k], g_rev, ev_i, best);
                            if v > best {
                                best = v;
                                arg = lo + k;
                                thresh = prune_thresh(best, max_w, msg);
                            }
                        }
                    }
                    // Bands 2 (65..=256) and 3 (o >= 257). Most candidates sit inside
                    // `i` (lefts[j] >= g_left) with high f[j], so check `lefts[j] >= g_left`
                    // before touching `f[j]`.
                    for (lo, hi, b) in [(b2, b3, 2usize), (b3, legal, 3usize)] {
                        if lo == hi {
                            continue;
                        }
                        let msg = min_sg[b];
                        if (run_val[0][hi] + bounds.max_ov_s[b][g_s][0]) - msg <= best
                            && (run_val[1][hi] + bounds.max_ov_s[b][g_s][1]) - msg <= best
                        {
                            continue;
                        }
                        let max_w = bounds.max_ov_both[b][g_s];
                        let mut thresh = prune_thresh(best, max_w, msg);
                        let lefts_sl = &lefts[lo..hi];
                        let f_sl = &f[lo..hi];
                        let ends_sl = &ends[lo..hi];
                        let strands_sl = &strands[lo..hi];
                        let ev_sl = &ev[lo..hi];
                        for k in 0..lefts_sl.len() {
                            if lefts_sl[k] >= g_left {
                                continue;
                            }
                            let fj = f_sl[k];
                            if fj <= thresh {
                                continue;
                            }
                            let o = ends_sl[k] - g_left;
                            let hs = strands_sl[k] as usize;
                            let v = eval_overlap_cand(fj, o, hs, ov_s, saved_ig, sh, &ev_sl[k], g_rev, ev_i, best);
                            if v > best {
                                best = v;
                                arg = lo + k;
                                thresh = prune_thresh(best, max_w, msg);
                            }
                        }
                    }
                } else {
                    for j in split..legal {
                        if lefts[j] >= g_left {
                            continue;
                        }
                        let o = ends[j] - g_left;
                        let hs = strands[j] as usize;
                        let mut v = f[j] + ov_s[hs].weight(o) - saved_ig * o as f64;
                        if nonneg && v <= best {
                            continue;
                        }
                        v -= sh.shared_coding(hs == 0, &ev[j], g_rev, ev_i, o);
                        if v > best {
                            best = v;
                            arg = j;
                        }
                    }
                }
            }
            let fi = scores[i] + best;
            f[i] = fi;
            back[i] = arg;
            if let Some((via, mark)) = &mut via_a2 {
                via[i] = (Some(i) == *mark && fi > f64::NEG_INFINITY) || (arg != NO_PRED && via[arg]);
            }
            for s in 0..2 {
                run_val[s][i + 1] = run_val[s][i];
                run_idx[s][i + 1] = run_idx[s][i];
            }
            if fi > run_val[g_s][i] {
                run_val[g_s][i + 1] = fi;
                run_idx[g_s][i + 1] = i;
            }
        }
        self.before = before;
        self.prev_g_left = prev_g_left;
        self.prev_split = prev_split;
        self.prev_far = prev_far;
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_simple(
        &mut self,
        ends: &[usize],
        lefts: &[usize],
        strands: &[u8],
        scores: &[f64],
        beta: &Adjacency,
        limit: Option<usize>,
        anchor: Option<usize>,
        mut via_a2: Option<(&mut Vec<bool>, Option<usize>)>,
    ) {
        let n = ends.len();
        let Some(start) = self.resize_for_step(n, via_a2.as_mut().map(|(v, _)| &mut **v)) else {
            return;
        };
        let f = &mut self.f;
        let back = &mut self.back;
        let run_val = &mut self.run_val;
        let run_idx = &mut self.run_idx;
        let far_w = [
            [beta.far(Arrangement::Tandem), beta.far(Arrangement::Divergent)],
            [beta.far(Arrangement::Convergent), beta.far(Arrangement::Tandem)],
        ];
        let mut before = self.before;
        for i in start..n {
            let g_right = ends[i];
            let g_left = lefts[i];
            let g_s = strands[i] as usize;
            let g_rev = g_s == 1;
            while ends[before] < g_right {
                before += 1;
            }
            let legal = match limit {
                None => before,
                Some(l) => count_at_most(ends, before, g_left + l),
            };
            let far = if g_left >= NEAR { count_at_most(ends, legal, g_left - NEAR) } else { 0 };
            let mut best = if anchor.is_none_or(|a| a == i) { 0.0 } else { f64::NEG_INFINITY };
            let mut arg = NO_PRED;
            for s in 0..2 {
                let rv = run_val[s][far];
                if rv > f64::NEG_INFINITY {
                    let v = rv + far_w[g_s][s];
                    if v > best {
                        best = v;
                        arg = run_idx[s][far];
                    }
                }
            }
            let arrangement = if g_rev {
                [Arrangement::Convergent, Arrangement::Tandem]
            } else {
                [Arrangement::Tandem, Arrangement::Divergent]
            };
            for j in far..legal {
                if lefts[j] >= g_left {
                    continue;
                }
                let d = g_left as isize - ends[j] as isize;
                let v = f[j] + beta.at(arrangement[strands[j] as usize], d);
                if v > best {
                    best = v;
                    arg = j;
                }
            }
            let fi = scores[i] + best;
            f[i] = fi;
            back[i] = arg;
            if let Some((via, mark)) = &mut via_a2 {
                via[i] = (Some(i) == *mark && fi > f64::NEG_INFINITY) || (arg != NO_PRED && via[arg]);
            }
            for s in 0..2 {
                run_val[s][i + 1] = run_val[s][i];
                run_idx[s][i + 1] = run_idx[s][i];
            }
            if fi > run_val[g_s][i] {
                run_val[g_s][i + 1] = fi;
                run_idx[g_s][i + 1] = i;
            }
        }
        self.before = before;
    }
}

/// First index in `lo..=hi` where `ends[idx] > x` (given `ends[..lo]` are `<= x`),
/// searching forward exponentially from `lo`.
#[inline]
fn count_at_most_forward(ends: &[usize], lo: usize, hi: usize, x: usize) -> usize {
    if lo >= hi || ends[lo] > x {
        return lo;
    }
    if ends[hi - 1] <= x {
        return hi;
    }
    let mut lower = lo;
    let mut step = 1;
    loop {
        let upper = (lower + step).min(hi);
        if upper == hi || ends[upper] > x {
            return lower + ends[lower..upper].partition_point(|&e| e <= x);
        }
        lower = upper;
        step *= 2;
    }
}

/// How many of the sorted `ends` are at most `x`, given that none from `hi`
/// on are (`ends.partition_point(|&e| e <= x)`), searching back from `hi`:
/// the answer is usually close to it.
#[inline]
fn count_at_most(ends: &[usize], hi: usize, x: usize) -> usize {
    debug_assert!(ends[hi..].first().is_none_or(|&e| e > x));
    if hi == 0 || ends[hi - 1] <= x {
        return hi;
    }
    // Invariant: ends[upper..hi] are all > x.
    let mut upper = hi;
    let mut step = 1;
    loop {
        let lower = upper.saturating_sub(step);
        if lower == 0 || ends[lower] <= x {
            return lower + ends[lower..upper].partition_point(|&e| e <= x);
        }
        upper = lower;
        step *= 2;
    }
}

/// The total score of a call (genes sorted by shrunk end, i.e. any legal
/// call sorted by position): α plus β between consecutive genes.
pub fn total(genes: &[Scored], beta: &Adjacency) -> f64 {
    genes.iter().map(|c| c.score).sum::<f64>() + genes.windows(2).map(|w| beta.weight(&w[0].gene, &w[1].gene)).sum::<f64>()
}

/// Lower edges of the distance bins below [`NEAR`] (each bin ends where the
/// next begins, the last at `NEAR`): one bin per base for overlaps of up to
/// 15 bp, where the overlaps of translational coupling (`ATGA`, `TAATG`)
/// and of stop codons on opposite strands lie; 5 bp bins for longer
/// overlaps; 10 bp bins for the spacing between genes. The bin `N_BINS`
/// holds all distances ≥ [`NEAR`].
fn bin_edges() -> Vec<isize> {
    let lo = -(MAX_OVERLAP as isize);
    (lo..-15).step_by(5).chain(-15..1).chain((1..NEAR as isize).step_by(10)).collect()
}

pub const N_BINS: usize = (MAX_OVERLAP - 15) / 5 + 16 + (NEAR - 1).div_ceil(10);

/// For each distance in `-MAX_OVERLAP..NEAR` (as `d + MAX_OVERLAP`), its bin.
fn bin_table() -> Vec<usize> {
    let edges = bin_edges();
    debug_assert_eq!(edges.len(), N_BINS);
    (0..N_NEAR).map(|i| edges.partition_point(|&e| e <= i as isize - MAX_OVERLAP as isize) - 1).collect()
}

/// The distances of bin `b` as `d + MAX_OVERLAP`, from `lo` to `hi`
/// (exclusive; None for the far bin, which has no end).
fn bin_range(edges: &[isize], b: usize) -> (usize, Option<usize>) {
    let x = |d: isize| (d + MAX_OVERLAP as isize) as usize;
    if b < N_BINS {
        (x(edges[b]), Some(edges.get(b + 1).map_or(N_NEAR, |&e| x(e))))
    } else {
        (N_NEAR, None)
    }
}

/// Pseudo-count added to both the observed and the null's expected count of
/// every bin, so that β is shrunk towards zero where the null expects few
/// pairs: an empty bin where the null expects E pairs gets ln(1 / (1 + E)),
/// so a large penalty only where an absence means something.
pub const PSEUDO_COUNT: f64 = 1.0;

/// Fewer consecutive pairs than this give a flat β.
pub const MIN_PAIRS: usize = 20;

/// Counts of the arrangements and distances of consecutive genes, to learn β.
#[derive(Clone, Debug)]
pub struct AdjacencyCounts {
    /// Per arrangement and bin.
    n: [Vec<f64>; 3],
    pairs: usize,
    /// Sum over the pairs of `distance + MAX_OVERLAP`.
    sum_x: f64,
    /// Genes per strand (forward, reverse).
    strands: [usize; 2],
    /// [`bin_table`].
    bins: Vec<usize>,
    /// For [`Self::model_any_overlap`], over all pairs whatever their
    /// overlap (but none within the other): how many,
    all_pairs: usize,
    /// per arrangement, their overlaps by length (`[o − 1]`),
    overlaps: [Vec<f64>; 3],
    /// and the number and summed distance of those that do not overlap.
    apart: usize,
    apart_sum: f64,
}

impl Default for AdjacencyCounts {
    fn default() -> Self {
        Self::new()
    }
}

impl AdjacencyCounts {
    pub fn new() -> Self {
        AdjacencyCounts {
            n: std::array::from_fn(|_| vec![0.0; N_BINS + 1]),
            pairs: 0,
            sum_x: 0.0,
            strands: [0; 2],
            bins: bin_table(),
            all_pairs: 0,
            overlaps: std::array::from_fn(|_| Vec::new()),
            apart: 0,
            apart_sum: 0.0,
        }
    }

    /// Count the genes of one contig, sorted by position, and their
    /// consecutive pairs. For [`Self::model`], pairs overlapping by more than
    /// [`MAX_OVERLAP`] are skipped; for [`Self::model_any_overlap`], pairs
    /// where one gene lies within the other (not a legal call).
    pub fn add_contig(&mut self, genes: &[Gene]) {
        self.add_contig_with(genes.len(), |i| &genes[i]);
    }

    /// As [`Self::add_contig`], directly from [`Scored`] genes without cloning.
    pub(crate) fn add_scored_contig(&mut self, genes: &[Scored]) {
        self.add_contig_with(genes.len(), |i| &genes[i].gene);
    }

    fn add_contig_with<'a>(&mut self, len: usize, gene: impl Fn(usize) -> &'a Gene) {
        for i in 0..len {
            self.strands[usize::from(gene(i).strand == Strand::Reverse)] += 1;
        }
        for i in 0..len.saturating_sub(1) {
            self.add_pair(gene(i), gene(i + 1));
        }
    }

    fn add_pair(&mut self, g0: &Gene, g1: &Gene) {
        let d = distance(g0, g1);
        let a = Arrangement::of(g0.strand, g1.strand);
        if g0.left < g1.left && g0.right < g1.right {
            self.all_pairs += 1;
            if d < 0 {
                let o = d.unsigned_abs();
                let counts = &mut self.overlaps[a.index()];
                if counts.len() < o {
                    counts.resize(o, 0.0);
                }
                counts[o - 1] += 1.0;
            } else {
                self.apart += 1;
                self.apart_sum += d as f64;
            }
        }
        if d < -(MAX_OVERLAP as isize) {
            return;
        }
        let b = self.bins.get((d + MAX_OVERLAP as isize) as usize).copied().unwrap_or(N_BINS);
        self.n[a.index()][b] += 1.0;
        self.pairs += 1;
        self.sum_x += (d + MAX_OVERLAP as isize) as f64;
    }

    /// Like [`Self::add_contig`] for a circle of `n` bases (any lap, any
    /// order). Last pairs with first. Single genes form no pair.
    pub(crate) fn add_scored_circle(&mut self, genes: &[Scored], n: usize) {
        let mut genes: Vec<Gene> = genes.iter().map(|s| s.gene.clone()).collect();
        for g in &mut genes {
            g.move_to_first_lap(n);
        }
        genes.sort_by_key(|g| (g.left, g.right));
        self.add_contig(&genes);
        if let [first, .., last] = &genes[..] {
            let next = Gene { left: first.left + n, right: first.right + n, ..first.clone() };
            self.add_pair(last, &next);
        }
    }

    /// Non-overlapping consecutive pairs counted.
    pub fn apart_pairs(&self) -> usize {
        self.apart
    }

    /// Mean distance of non-overlapping consecutive pairs (≥ 1 bp).
    pub fn mean_apart(&self) -> f64 {
        (self.apart_sum / self.apart.max(1) as f64).max(1.0)
    }

    /// Consecutive pairs counted.
    pub fn pairs(&self) -> usize {
        self.pairs
    }

    /// All legal consecutive pairs counted (including overlaps > `MAX_OVERLAP`).
    pub fn all_pairs(&self) -> usize {
        self.all_pairs
    }

    /// Whether the overlap-length histograms match `other` exactly.
    pub fn overlaps_equal(&self, other: &Self) -> bool {
        self.overlaps == other.overlaps
    }

    /// Raw sufficient statistics for model export and pooling.
    #[allow(clippy::type_complexity)]
    pub fn raw(&self) -> (&[Vec<f64>; 3], usize, f64, [usize; 2], usize, &[Vec<f64>; 3], usize, f64) {
        (&self.n, self.pairs, self.sum_x, self.strands, self.all_pairs, &self.overlaps, self.apart, self.apart_sum)
    }

    /// Add `other`'s counts into `self` (for cluster pooling and MAP adaptation).
    pub fn merge(&mut self, other: &Self) {
        for (a, b) in self.n.iter_mut().zip(&other.n) {
            for (x, &y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        self.pairs += other.pairs;
        self.sum_x += other.sum_x;
        self.strands[0] += other.strands[0];
        self.strands[1] += other.strands[1];
        self.all_pairs += other.all_pairs;
        for (a, b) in self.overlaps.iter_mut().zip(&other.overlaps) {
            if a.len() < b.len() {
                a.resize(b.len(), 0.0);
            }
            for (x, &y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        self.apart += other.apart;
        self.apart_sum += other.apart_sum;
    }

    /// Scale all counts by `factor` (for MAP prior scaling).
    pub fn scaled(&self, factor: f64) -> Self {
        AdjacencyCounts {
            n: std::array::from_fn(|a| self.n[a].iter().map(|&v| v * factor).collect()),
            pairs: (self.pairs as f64 * factor).round() as usize,
            sum_x: self.sum_x * factor,
            strands: [(self.strands[0] as f64 * factor).round() as usize, (self.strands[1] as f64 * factor).round() as usize],
            bins: self.bins.clone(),
            all_pairs: (self.all_pairs as f64 * factor).round() as usize,
            overlaps: std::array::from_fn(|a| self.overlaps[a].iter().map(|&v| v * factor).collect()),
            apart: (self.apart as f64 * factor).round() as usize,
            apart_sum: self.apart_sum * factor,
        }
    }

    /// Construct from raw sufficient statistics (for model import and pooling).
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw(
        n: [Vec<f64>; 3],
        pairs: usize,
        sum_x: f64,
        strands: [usize; 2],
        all_pairs: usize,
        overlaps: [Vec<f64>; 3],
        apart: usize,
        apart_sum: f64,
    ) -> Self {
        for b in &n {
            assert_eq!(b.len(), N_BINS + 1);
        }
        AdjacencyCounts { n, pairs, sum_x, strands, bins: bin_table(), all_pairs, overlaps, apart, apart_sum }
    }

    /// β: per arrangement and bin, `ln((n + c) / (E + c))`, with n the pairs
    /// counted in the bin, E the number the null expects there and c
    /// [`PSEUDO_COUNT`], centred on the counted pairs (their mean subtracted).
    ///
    /// The null is genes with no structure: each gene's strand drawn
    /// independently with the counted strand shares, so tandem pairs have
    /// probability `f² + r²` and each of the other two `f·r`; and the distance
    /// plus [`MAX_OVERLAP`] geometric with the counted mean, independent of
    /// the arrangement. Comparing each bin with the null's count in the same
    /// bin makes the weights independent of the bins' widths, and puts the
    /// far bin on the same footing as the others; where the calls are spaced
    /// as randomly placed genes would be, β is zero.
    ///
    /// Centring keeps β from inflating every gene's score (the uncentred
    /// mean over the pairs is about their divergence from the null, ≥ 0),
    /// which would call more genes. Flat with fewer than [`MIN_PAIRS`] pairs.
    pub fn model(&self) -> Adjacency {
        if self.pairs < MIN_PAIRS {
            return Adjacency::zero();
        }
        // Geometric on x = d + MAX_OVERLAP ≥ 0 with mean m: P(x) = (1 − s) s^x,
        // s = m / (1 + m), so a bin [lo, hi) has mass s^lo − s^hi.
        let mean = (self.sum_x / self.pairs as f64).max(1.0);
        let ln_s = (mean / (1.0 + mean)).ln();
        let edges = bin_edges();
        let bin_p = |b: usize| {
            let (lo, hi) = bin_range(&edges, b);
            let upper = (lo as f64 * ln_s).exp();
            hi.map_or(upper, |hi| upper - (hi as f64 * ln_s).exp()).max(f64::MIN_POSITIVE)
        };
        let n = self.pairs as f64;
        let w: [Vec<f64>; 3] = Arrangement::ALL.map(|a| {
            (0..=N_BINS)
                .map(|b| {
                    let expected = n * self.arrangement_p(a) * bin_p(b);
                    ((self.n[a.index()][b] + PSEUDO_COUNT) / (expected + PSEUDO_COUNT)).ln()
                })
                .collect()
        });
        let mean_w = Arrangement::ALL.iter().map(|a| (0..=N_BINS).map(|b| self.n[a.index()][b] * w[a.index()][b]).sum::<f64>()).sum::<f64>() / n;
        Adjacency::from_fn(|a, d| w[a.index()][d.map_or(N_BINS, |d| self.bins[(d + MAX_OVERLAP as isize) as usize])] - mean_w)
    }

    /// β with overlaps of any length, learned from pairs counted whatever
    /// their overlap; `limit`: the hard limit on overlaps under which the
    /// counted call was made, if any (so no longer overlap could be seen).
    ///
    /// As [`Self::model`] for the distances ≥ 0: per bin, `ln((n + c) / (E + c))`
    /// against a null with independent strands and geometric distances (on
    /// ≥ 0, with the mean distance of the pairs that do not overlap). For an
    /// overlap of `o` bp, no bins: the log ratio of the pairs' share
    /// expected at that arrangement and length, `(V_a + c) · P_a(o)` (V_a the
    /// arrangement's overlaps, corrected for the unseen ones beyond `limit`,
    /// P_a a learned [`OverlapDist`]: the arrangement's counts shrunk towards
    /// one smooth shape fitted to all arrangements' overlaps), to the null's count at distance 0, which it
    /// extends to overlaps flat (so β's slope over overlaps is P_a's: it
    /// penalizes long overlaps as much as they are rare). Centred on the
    /// pairs. With fewer than [`MIN_PAIRS`] pairs, flat (and limited); with no
    /// overlaps counted at all, [`Self::model`] (and limited: nothing says
    /// genes overlap).
    pub fn model_any_overlap(&self, limit: Option<usize>) -> Adjacency {
        self.model_any_overlap_with(limit, None, None)
    }

    /// As [`Self::model_any_overlap`], optionally reusing pre-fitted
    /// `cached_overlaps` when the overlap histograms and `limit` are unchanged,
    /// or warm-starting [`Geometrics::fit_with_init`] from `shape_init` when
    /// only a few contig overlaps were added to a prior.
    pub(crate) fn model_any_overlap_with(
        &self,
        limit: Option<usize>,
        cached_overlaps: Option<&[OverlapDist; 3]>,
        shape_init: Option<Geometrics>,
    ) -> Adjacency {
        self.model_any_overlap_inner(limit, cached_overlaps, shape_init, false)
    }

    /// As [`Self::model_any_overlap_with`], using
    /// [`Geometrics::fit_with_init_squarem`] for untruncated fits
    /// (`limit.is_none()`).
    pub(crate) fn model_any_overlap_with_squarem(
        &self,
        limit: Option<usize>,
        cached_overlaps: Option<&[OverlapDist; 3]>,
        shape_init: Option<Geometrics>,
    ) -> Adjacency {
        self.model_any_overlap_inner(limit, cached_overlaps, shape_init, true)
    }

    fn model_any_overlap_inner(
        &self,
        limit: Option<usize>,
        cached_overlaps: Option<&[OverlapDist; 3]>,
        shape_init: Option<Geometrics>,
        use_squarem: bool,
    ) -> Adjacency {
        if self.all_pairs < MIN_PAIRS {
            return Adjacency::zero();
        }
        let len = self.overlaps.iter().map(Vec::len).max().unwrap_or(0);
        let pooled: Vec<f64> = (0..len).map(|i| self.overlaps.iter().map(|o| o.get(i).copied().unwrap_or(0.0)).sum()).collect();
        if pooled.iter().sum::<f64>() == 0.0 {
            return self.model();
        }
        let n = self.all_pairs as f64;
        let mean = (self.apart_sum / self.apart.max(1) as f64).max(1.0);
        let s = mean / (1.0 + mean);
        let ln_s = s.ln();
        let edges = bin_edges();
        // The bins of distances ≥ 0 (the last, N_BINS, is the far one).
        let first = edges.iter().position(|&e| e == 0).expect("a bin starts at 0");
        let spacing: [Vec<f64>; 3] = Arrangement::ALL.map(|a| {
            (first..=N_BINS)
                .map(|b| {
                    // Bin b covers [lo, hi) (the far bin [NEAR, ∞)), with mass s^lo − s^hi.
                    let lo = edges.get(b).map_or(NEAR as isize, |&e| e) as f64;
                    let upper = (lo * ln_s).exp();
                    let mass = if b < N_BINS { upper - (edges.get(b + 1).map_or(NEAR as isize, |&e| e) as f64 * ln_s).exp() } else { upper };
                    let expected = n * self.arrangement_p(a) * mass.max(f64::MIN_POSITIVE);
                    ((self.n[a.index()][b] + PSEUDO_COUNT) / (expected + PSEUDO_COUNT)).ln()
                })
                .collect()
        });
        // One smooth shape, from all overlaps (some arrangements have few).
        let dists = match cached_overlaps {
            Some(cached) => cached.clone(),
            None => {
                let shape = if use_squarem && limit.is_none() {
                    Geometrics::fit_with_init_squarem(&pooled, None, shape_init)
                } else {
                    Geometrics::fit_with_init(&pooled, limit, shape_init)
                };
                Arrangement::ALL.map(|a| OverlapDist::fit(&self.overlaps[a.index()], shape.clone(), limit))
            }
        };
        let levels = Arrangement::ALL.map(|a| {
            let d = &dists[a.index()];
            let v = self.overlaps[a.index()].iter().sum::<f64>() / d.seen_mass();
            (v + PSEUDO_COUNT).ln() - (n * self.arrangement_p(a) * (1.0 - s)).ln()
        });
        let longest = len.max(limit.unwrap_or(0)).max(256);
        let mut overlap_w_tables: [Vec<f64>; 3] = Arrangement::ALL.map(|a| dists[a.index()].tabulate(longest, levels[a.index()]));
        let sum_w = Arrangement::ALL
            .iter()
            .map(|&a| {
                let tbl = &overlap_w_tables[a.index()];
                let o: f64 = self.overlaps[a.index()]
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| **c > 0.0)
                    .map(|(i, c)| c * tbl[i])
                    .sum();
                o + (first..=N_BINS).map(|b| self.n[a.index()][b] * spacing[a.index()][b - first]).sum::<f64>()
            })
            .sum::<f64>();
        let mean_w = sum_w / n;
        let near = Arrangement::ALL.map(|a| (0..NEAR).map(|d| spacing[a.index()][self.bins[d + MAX_OVERLAP] - first] - mean_w).collect());
        let far = Arrangement::ALL.map(|a| spacing[a.index()][N_BINS - first] - mean_w);
        let overlap = Some(Arrangement::ALL.map(|a| {
            let dist = dists[a.index()].clone();
            let offset = levels[a.index()] - mean_w;
            let tail_fast = Some(dist.tail_params(offset));
            let mut table = std::mem::take(&mut overlap_w_tables[a.index()]);
            for w in &mut table {
                *w -= mean_w;
            }
            OverlapWeights { table, tail: Some((dist, offset)), tail_fast }
        }));
        let bounds = AdjacencyBounds::compute(&near, overlap.as_ref());
        Adjacency { near, far, limit: None, overlap, bounds }
    }

    /// The null's probability of arrangement `a`: strands independent, with
    /// the counted shares (plus one of each).
    fn arrangement_p(&self, a: Arrangement) -> f64 {
        let genes = (self.strands[0] + self.strands[1]) as f64;
        let fwd = (self.strands[0] as f64 + 1.0) / (genes + 2.0);
        let rev = 1.0 - fwd;
        match a {
            Arrangement::Tandem => fwd * fwd + rev * rev,
            Arrangement::Convergent | Arrangement::Divergent => fwd * rev,
        }
    }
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
    fn bins_cover_the_near_distances() {
        let edges = bin_edges();
        assert_eq!(edges.len(), N_BINS);
        let table = bin_table();
        assert_eq!(table.len(), N_NEAR);
        assert_eq!((table[0], table[N_NEAR - 1]), (0, N_BINS - 1));
        assert!(table.windows(2).all(|w| w[1] == w[0] || w[1] == w[0] + 1));
        // One bin per base for short overlaps.
        let bin = |d: isize| table[(d + MAX_OVERLAP as isize) as usize];
        for d in -15..0 {
            assert_eq!(bin(d) + 1, bin(d + 1));
        }
        let total: usize = (0..N_BINS).map(|b| bin_range(&edges, b)).map(|(lo, hi)| hi.unwrap() - lo).sum();
        assert_eq!(total, N_NEAR);
    }

    /// Genes on one contig: each pair's arrangement and distance from
    /// `next(rng)`, lengths 300–900.
    fn layout(rng: &mut Rng, pairs: usize, mut next: impl FnMut(&mut Rng, Strand) -> (Strand, isize)) -> Vec<Gene> {
        let mut genes = vec![scored(Strand::Forward, 0, 600, 0.0).gene];
        for _ in 0..pairs {
            let prev = genes.last().unwrap();
            let (strand, d) = next(rng, prev.strand);
            let left = (prev.right as isize + d) as usize;
            let len = 300 + rng.next(600) as usize;
            genes.push(scored(strand, left, left + len, 0.0).gene);
        }
        genes
    }

    fn random_strand(rng: &mut Rng) -> Strand {
        if rng.next(2) == 0 { Strand::Forward } else { Strand::Reverse }
    }

    /// Geometric on d + MAX_OVERLAP, with mean `mean`.
    fn geometric(rng: &mut Rng, mean: f64) -> isize {
        let u = (rng.next(1 << 30) as f64 + 0.5) / (1u64 << 30) as f64;
        let s = mean / (1.0 + mean);
        (u.ln() / s.ln()).floor() as isize - MAX_OVERLAP as isize
    }

    #[test]
    fn no_structure_gives_flat_beta() {
        let mut rng = Rng(19);
        let genes = layout(&mut rng, 20000, |rng, _| (random_strand(rng), geometric(rng, 150.0)));
        let mut counts = AdjacencyCounts::new();
        counts.add_contig(&genes);
        let beta = counts.model();
        for a in Arrangement::ALL {
            for d in [-50, -10, -4, 0, 5, 50, 150, 250] {
                assert!(beta.at(a, d).abs() < 0.6, "{a:?} {d}: {}", beta.at(a, d));
            }
            assert!(beta.far(a).abs() < 0.2, "{a:?} far: {}", beta.far(a));
        }
    }

    #[test]
    fn learns_planted_structure() {
        let mut rng = Rng(23);
        // Mostly tandem, a third of tandem pairs coupled at −4; divergent
        // pairs never overlap and are far apart.
        let genes = layout(&mut rng, 5000, |rng, prev| {
            if rng.next(10) < 7 {
                let d = if rng.next(3) == 0 { -4 } else { 1 + rng.next(80) as isize };
                (prev, d)
            } else {
                let strand = if prev == Strand::Forward { Strand::Reverse } else { Strand::Forward };
                let d = if prev == Strand::Reverse { 150 + rng.next(200) as isize } else { -20 + rng.next(200) as isize };
                (strand, d)
            }
        });
        let mut counts = AdjacencyCounts::new();
        counts.add_contig(&genes);
        assert_eq!(counts.pairs(), 5000);
        let beta = counts.model();
        let t = |d| beta.at(Arrangement::Tandem, d);
        assert!(t(-4) > 2.0 && t(-4) > t(-5) + 2.0 && t(-4) > t(-1) + 2.0, "{} {} {}", t(-4), t(-5), t(-1));
        assert!(t(20) > t(200), "tandem genes are close");
        let div = |d| beta.at(Arrangement::Divergent, d);
        assert!(div(-10) < -2.0 && div(-10) < div(200) - 2.0, "{} {}", div(-10), div(200));
        // Centred: zero mean over the pairs.
        let mean: f64 = genes.windows(2).map(|w| beta.weight(&w[0], &w[1])).sum::<f64>() / 5000.0;
        assert!(mean.abs() < 1e-9, "{mean}");
        // Too few pairs: flat.
        let mut few = AdjacencyCounts::new();
        few.add_contig(&genes[..MIN_PAIRS]);
        assert_eq!(few.model(), Adjacency::zero());
    }

    /// Whether no gene of `set` lies within another (shares an end with it
    /// or is contained in it): a legal call without an overlap limit.
    fn ordered(set: &[Scored]) -> bool {
        set.iter().enumerate().all(|(i, a)| {
            set[i + 1..].iter().all(|b| (a.gene.left < b.gene.left && a.gene.right < b.gene.right) || (b.gene.left < a.gene.left && b.gene.right < a.gene.right))
        })
    }

    fn brute_force_any_overlap(cands: &[Scored], beta: &Adjacency) -> f64 {
        let n = cands.len();
        let mut best = 0.0f64;
        for mask in 0u32..(1 << n) {
            let mut set: Vec<Scored> = (0..n).filter(|i| mask >> i & 1 == 1).map(|i| cands[i].clone()).collect();
            if ordered(&set) {
                set.sort_by_key(|c| (c.gene.left, c.gene.right));
                best = best.max(total(&set, beta));
            }
        }
        best
    }

    #[test]
    fn any_overlap_matches_brute_force() {
        let mut rng = Rng(29);
        for round in 0..400 {
            let span = if round % 2 == 0 { 600 } else { 3000 };
            // Any length, shorter than 60 bp included; shared ends too.
            let n = 1 + rng.next(11) as usize;
            let mut cands: Vec<Scored> = (0..n)
                .map(|_| {
                    let left = rng.next(span) as usize;
                    let len = 1 + rng.next(460) as usize;
                    scored(random_strand(&mut rng), left, left + len, 1.0 + rng.next(100) as f64)
                })
                .collect();
            if round % 3 == 0 {
                let c = cands[0].clone();
                cands.push(scored(c.gene.strand, c.gene.left + 3, c.gene.right + 3 * (round % 2), 50.0));
            }
            let beta = Adjacency::from_fn_any_overlap(500, |_, _| rng.next(81) as f64 - 40.0);
            let got = decode(cands.clone(), &beta);
            assert!(ordered(&got));
            assert_eq!(total(&got, &beta), brute_force_any_overlap(&cands, &beta), "{cands:?}");
        }
    }

    #[test]
    fn any_overlap_allows_long_overlaps() {
        use Strand::*;
        let a = scored(Forward, 0, 600, 10.0);
        let b = scored(Reverse, 400, 1000, 10.0);
        // Limited: only one of them.
        assert_eq!(decode(vec![a.clone(), b.clone()], &Adjacency::zero()).len(), 1);
        // No limit and no penalty: both.
        let free = Adjacency::from_fn_any_overlap(1, |_, _| 0.0);
        assert_eq!(decode(vec![a.clone(), b.clone()], &free), vec![a.clone(), b.clone()]);
        // A penalty larger than a gene's score: one again.
        let costly = Adjacency::from_fn_any_overlap(300, |_, d| if d.is_some_and(|d| d < -100) { -20.0 } else { 0.0 });
        assert_eq!(decode(vec![a.clone(), b], &costly).len(), 1);
        // Never one gene within another, even for free.
        let inner = scored(Reverse, 100, 400, 10.0);
        assert_eq!(decode(vec![a, inner], &free).len(), 1);
    }

    /// Geometric on lengths ≥ 1 with mean `mean`.
    fn geometric_from_1(rng: &mut Rng, mean: f64) -> isize {
        let u = (rng.next(1 << 30) as f64 + 0.5) / (1u64 << 30) as f64;
        let s = 1.0 - 1.0 / mean;
        1 + (u.ln() / s.ln()).floor() as isize
    }

    /// Mostly tandem, a third of tandem pairs coupled at −4 and a tenth
    /// overlapping by a geometric length of mean 40 bp; tail-to-tail pairs
    /// overlap as often by up to 30 bp; divergent pairs never overlap.
    fn planted_overlaps(rng: &mut Rng, pairs: usize) -> Vec<Gene> {
        layout(rng, pairs, |rng, prev| {
            if rng.next(10) < 7 {
                let d = match rng.next(30) {
                    0..10 => -4,
                    10..13 => -geometric_from_1(rng, 40.0),
                    _ => 1 + rng.next(80) as isize,
                };
                (prev, d)
            } else {
                let strand = if prev == Strand::Forward { Strand::Reverse } else { Strand::Forward };
                let d = if prev == Strand::Reverse { 150 + rng.next(200) as isize } else { -30 + rng.next(200) as isize };
                (strand, d)
            }
        })
    }

    #[test]
    fn any_overlap_learns_planted_structure() {
        let mut rng = Rng(31);
        let genes = planted_overlaps(&mut rng, 5000);
        let mut counts = AdjacencyCounts::new();
        counts.add_contig(&genes);
        let beta = counts.model_any_overlap(None);
        assert_eq!(beta.limit(), None);
        let t = |d| beta.at(Arrangement::Tandem, d);
        let div = |d| beta.at(Arrangement::Divergent, d);
        assert!(t(-4) > 2.0 && t(-4) > t(-5) + 2.0, "{} {}", t(-4), t(-5));
        // Long tandem overlaps are rare but real; divergent ones never seen.
        assert!(t(-100) > div(-100) + 2.0, "{} {}", t(-100), div(-100));
        assert!(t(-100) > t(-200) + 1.0 && t(-200).is_finite());
        let longest = counts.overlaps[0].len() as isize;
        assert!(t(-longest - 100) < t(-longest) && t(-longest - 100).is_finite());
        assert!(t(20) > t(200), "tandem genes are close");
        let mean: f64 = genes.windows(2).map(|w| beta.weight(&w[0], &w[1])).sum::<f64>() / 5000.0;
        assert!(mean.abs() < 1e-9, "{mean}");
    }

    #[test]
    fn any_overlap_corrects_for_the_limit() {
        // Learned from a call limited to 60 bp, the tail beyond the limit is
        // heavier than if the same counts were taken as all there is.
        let mut rng = Rng(37);
        let genes: Vec<Gene> = planted_overlaps(&mut rng, 20000);
        // Drop the second gene of every pair overlapping by more than 60 bp.
        let mut kept: Vec<Gene> = Vec::new();
        for g in genes {
            if kept.last().is_none_or(|p| distance(p, &g) >= -(MAX_OVERLAP as isize)) {
                kept.push(g);
            }
        }
        let mut counts = AdjacencyCounts::new();
        counts.add_contig(&kept);
        let limited = counts.model_any_overlap(Some(MAX_OVERLAP));
        let naive = counts.model_any_overlap(None);
        let tail = |b: &Adjacency| b.at(Arrangement::Tandem, -150) - b.at(Arrangement::Tandem, -61);
        assert!(tail(&limited) > tail(&naive) + 0.5, "{} {}", tail(&limited), tail(&naive));
    }

    #[test]
    fn any_overlap_without_overlaps_keeps_the_limit() {
        let mut rng = Rng(41);
        let genes = layout(&mut rng, 1000, |rng, _| (random_strand(rng), 10 + rng.next(200) as isize));
        let mut counts = AdjacencyCounts::new();
        counts.add_contig(&genes);
        assert_eq!(counts.model_any_overlap(None), counts.model());
        assert_eq!(AdjacencyCounts::new().model_any_overlap(None), Adjacency::zero());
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

    #[test]
    fn count_at_most_is_partition_point() {
        let mut state = 5u64;
        let mut next = |m: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % m
        };
        for _ in 0..200 {
            let mut ends: Vec<usize> = (0..next(40)).map(|_| next(100) as usize).collect();
            ends.sort();
            for x in 0..110 {
                let want = ends.partition_point(|&e| e <= x);
                for hi in want..=ends.len() {
                    assert_eq!(count_at_most(&ends, hi, x), want, "{ends:?} {hi} {x}");
                }
            }
        }
    }
    #[test]
    fn decode_counting_once_scratch_reuse_matches_fresh() {
        let mut rng = Rng(73);
        let planted = planted_overlaps(&mut rng, 4000);
        let mut counts = AdjacencyCounts::new();
        counts.add_contig(&planted);
        let beta = counts.model_any_overlap(None);
        assert_eq!(beta.limit(), None);

        let cases: &[Vec<Scored>] = &[
            vec![
                scored(Strand::Forward, 0, 180, 12.0),
                scored(Strand::Forward, 150, 360, 14.0),
                scored(Strand::Reverse, 320, 560, 15.0),
                scored(Strand::Reverse, 540, 780, 11.0),
                scored(Strand::Forward, 700, 940, 13.0),
            ],
            vec![scored(Strand::Forward, 10, 190, 8.0)],
            vec![],
            vec![
                scored(Strand::Reverse, 0, 210, 9.5),
                scored(Strand::Forward, 180, 420, 16.0),
                scored(Strand::Forward, 390, 600, 12.5),
            ],
        ];
        let mut dp = DpScratch::default();
        let mut arena = SuffixArena::new();
        for cands in cases {
            arena.clear();
            let mut evidence = Vec::with_capacity(cands.len());
            for (i, c) in cands.iter().enumerate() {
                let codons = (c.gene.len() / 3).max(1);
                let typical: Vec<f64> = (0..=codons).map(|k| (codons - k) as f64 * 0.25 + (i as f64) * 0.01).collect();
                let slot = arena.push(&crate::coding::OrfSuffixScores::plain(typical));
                evidence.push(Evidence { orf: slot, first: 0, stop: true, mix_all: 0.0 });
            }
            let shared = SharedBases { scores: &arena, evidence, nonneg: true, saved_ig_per_bp: 0.02 };
            let (got_g, got_s) = decode_counting_once_with_score_into(cands, &shared, &beta, &mut dp);
            let (want_g, want_s) = decode_counting_once_with_score(cands.clone(), &shared, &beta);
            assert_eq!(got_g, want_g);
            assert_eq!(got_s.to_bits(), want_s.to_bits());
        }
    }

    /// The best call on a circle of `n` bases, trying every set of candidates.
    fn brute_force_circle(cands: &[Scored], n: usize, pair: &dyn Fn(usize, usize, usize) -> Option<f64>) -> f64 {
        let mut best = 0.0f64;
        for mask in 1u32..1 << cands.len() {
            let mut set: Vec<usize> = (0..cands.len()).filter(|i| mask >> i & 1 == 1).collect();
            set.sort_by_key(|&i| (cands[i].gene.left, cands[i].gene.right));
            let pairs = (0..set.len()).map(|i| if i + 1 < set.len() { pair(set[i], set[i + 1], 0) } else { pair(set[i], set[0], n) });
            if let Some(beta) = pairs.sum::<Option<f64>>() {
                best = best.max(set.iter().map(|&i| cands[i].score).sum::<f64>() + beta);
            }
        }
        best
    }

    #[test]
    fn circle_matches_brute_force() {
        let mut rng = Rng(77);
        let (mut crossing, mut not_best_candidate) = (0, 0);
        for case in 0..6000 {
            let n = 150 + rng.next(1500) as usize;
            let beta = match case % 3 {
                0 => random_beta(&mut rng),
                1 => Adjacency::zero(),
                _ => Adjacency::from_fn_any_overlap(200, |_, d| match d {
                    Some(d) if d < 0 => rng.next(5) as f64 - 2.0 + d as f64 * rng.next(100) as f64 / 1000.0,
                    _ => rng.next(1000) as f64 / 100.0 - 5.0,
                }),
            };
            // Lengths of whole codons, for the suffix scores.
            let cands: Vec<Scored> = (0..1 + rng.next(10))
                .map(|_| {
                    let len = 63 + 3 * rng.next((n as u64 - 63) / 3 + 1) as usize;
                    let left = rng.next(n as u64) as usize;
                    scored(random_strand(&mut rng), left, left + len, rng.next(1000) as f64 / 50.0)
                })
                .collect();
            let mut scores = SuffixArena::new();
            let evidence: Vec<Evidence> = cands
                .iter()
                .map(|c| {
                    let mut suffix = vec![0.0];
                    for _ in 0..c.gene.len() / 3 - 1 {
                        suffix.push(suffix.last().unwrap() + rng.next(100) as f64 / 100.0 - 0.3);
                    }
                    suffix.reverse();
                    let orf = scores.push(&crate::coding::OrfSuffixScores::plain(suffix));
                    Evidence { orf, first: 0, stop: true, mix_all: 0.0 }
                })
                .collect();
            let shared = SharedBases { scores: &scores, evidence, nonneg: case % 2 == 0, saved_ig_per_bp: 0.01 };
            let shared = (case % 3 == 2).then_some(&shared);
            let pair = |i: usize, j: usize, lap: usize| {
                let (g, mut h) = (&cands[i].gene, cands[j].gene.clone());
                h.left += lap;
                h.right += lap;
                let d = distance(g, &h);
                if g.left >= h.left || g.right >= h.right || beta.limit().is_some_and(|l| d < -(l as isize)) {
                    return None;
                }
                let twice = shared.filter(|_| d < 0).map_or(0.0, |s| {
                    let o = d.unsigned_abs();
                    let (l, r) = (g.strand == Strand::Forward, h.strand == Strand::Reverse);
                    s.shared_coding(l, &s.evidence[i], r, &s.evidence[j], o) + s.saved_ig_per_bp * o as f64
                });
                Some(beta.weight(g, &h) - twice)
            };
            let want = brute_force_circle(&cands, n, &pair);
            let (genes, got) = decode_circle(&cands, shared, &beta, n);
            assert!((got - want).abs() < 1e-6, "case {case}: {got} {want}");
            // The call has the score given.
            let index: Vec<usize> = genes.iter().map(|g| cands.iter().position(|c| c == g).unwrap()).collect();
            let next = |i: usize| if i + 1 < index.len() { (index[i + 1], 0) } else { (index[0], n) };
            let total: f64 = (0..index.len()).map(|i| cands[index[i]].score + pair(index[i], next(i).0, next(i).1).unwrap()).sum();
            assert!((total - want).abs() < 1e-6, "case {case}: {total} {want}");
            crossing += usize::from(genes.iter().any(|g| g.gene.right > n));
            let top = cands.iter().map(|c| c.score).fold(0.0, f64::max);
            not_best_candidate += usize::from(!genes.is_empty() && genes.iter().all(|g| g.score < top));
        }
        assert!(crossing > 1000 && not_best_candidate > 100, "{crossing} {not_best_candidate}");
    }

    #[test]
    fn circle_decoder_precision_and_tie_breaking() {
        // Genes end to end add 5, others take 5 off: 2 genes give 30, the other
        // 3, none of them the best one, beat it by 6e-7 (must not be pruned).
        let beta = Adjacency::from_fn_any_overlap(1, |_, d| if d == Some(0) { 5.0 } else { -5.0 });
        let f = |left, right, score| scored(Strand::Forward, left, right, score);
        let third = 5.0 + 2e-7;
        let cands = vec![f(0, 200, 10.0), f(200, 1000, 10.0), f(200, 500, third), f(500, 800, third), f(800, 1200, third)];
        let (genes, score) = decode_circle(&cands, None, &beta, 1000);
        assert_eq!(genes.len(), 3);
        assert!(score > 30.0);

        // Two equal-scoring genes overlapping at both ends: same winner at every cut.
        let found = [0, 1, 200, 399, 500, 700, 999].map(|turn| {
            let at = |left: usize| scored(Strand::Forward, (left + turn) % 1000, (left + turn) % 1000 + 600, 10.0);
            let mut cands = vec![at(0), at(400)];
            cands.sort_by_key(|c| c.gene.left);
            let (genes, _) = decode_circle(&cands, None, &Adjacency::zero(), 1000);
            genes.iter().map(|g| (g.gene.left + 1000 - turn) % 1000).collect::<Vec<_>>()
        });
        assert!(found.iter().all(|f| f.len() == 1 && *f == found[0]), "{found:?}");
    }

    #[test]
    fn pairs_of_a_circle() {
        let genes = |lefts: [usize; 3]| lefts.map(|l| scored(Strand::Forward, l, l + 300, 1.0));
        // Gaps of 100, 100 and 100 on a circle of 1200.
        let mut circle = AdjacencyCounts::new();
        circle.add_scored_circle(&genes([0, 400, 800]), 1200);
        assert_eq!((circle.pairs(), circle.apart_pairs(), circle.mean_apart()), (3, 3, 100.0));
        // The same, on other laps and in another order.
        let mut laps = AdjacencyCounts::new();
        laps.add_scored_circle(&genes([800, 1200, 400]), 1200);
        assert_eq!(laps.raw(), circle.raw());
        // One gene is no pair.
        let mut one = AdjacencyCounts::new();
        one.add_scored_circle(&genes([0, 400, 800])[..1], 1200);
        assert_eq!((one.pairs(), one.raw().3), (0, [1, 0]));
    }
}
