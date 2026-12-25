//! Start context: a position-specific model of the bases around a start
//! codon, learned per genome.
//!
//! The window is [`UP`] bases upstream of the start codon and the [`DOWN`]
//! bases after it. For each offset in it, the weight of base `b` is a log
//! ratio: how often genes have `b` there, against how often the other
//! candidate starts of those genes' ORFs (the ones not chosen) do,
//! `ln P(b at offset | chosen start) - ln Q(b at offset)`, as for the
//! [start-codon prior](crate::starts). A start's weight is the sum over the
//! window.
//!
//! **Balanced alternatives:** `Q` is the mean of two distributions, one from
//! the candidates *upstream* of the chosen start in its ORF and one from those
//! *downstream* of it, `Q = ½ P(b | upstream other) + ½ P(b | downstream
//! other)`. Most candidates lie downstream, inside the gene, so pooled they
//! would make `Q` coding sequence, and the weights would reward anything that
//! looks intergenic: a start too far upstream, in the intergenic region or in
//! the 3′ end of the previous gene, has a context at least as intergenic as
//! the real one, and won on it (median 3.6 nats over the real start in *M.
//! tuberculosis*). With each side given half the weight, the weights must
//! tell the real start from both kinds of rival: the upstream bases still
//! help against starts that are too short, and both parts now also help
//! against starts that are too long. On the benchmark genomes this raised
//! start accuracy most on the GC-rich ones that had many too-long starts (*M.
//! tuberculosis*, *H. salinarum*, *T. bispora*, *M. paludicola*: +3 to +6
//! points), and 3′ precision with it.
//!
//! The weights are **centred**: the mean weight of the training genes' starts
//! is subtracted, so a typical real start scores zero. This changes nothing
//! in the choice between the starts of one ORF, but uncentred weights would
//! add a bonus to every candidate gene (its best start's context), and so
//! about 5–15 points of 3′ precision were lost to spurious genes.
//!
//! Bases off the contig, or not A/C/G/T, add nothing; 5'-partial genes have
//! weight zero.
//!
//! **Upstream classes** ([`ContextCounts::mixture_centred_on`]): genes do not
//! all share one upstream signal. Some have a Shine-Dalgarno site, some are
//! leaderless (the mRNA starts at the start codon, so a promoter lies just
//! upstream), some have neither. One position-specific model averages these,
//! so it fits none of them well. The mixture model gives the upstream part of
//! the window [`UPSTREAM_CLASSES`] classes, each its own position-specific
//! model with its own share of the genes, fitted by EM on the training starts,
//! and scores a start by its likelihood under the mixture against the other
//! candidates' model, `ln Σ_k π_k P_k(upstream) - ln Q(upstream)`; the
//! downstream part stays one model shared by all classes (a class of its own
//! there did not help). On the benchmark genomes the classes found are
//! interpretable, e.g. in *E. coli* two Shine-Dalgarno classes with different
//! spacings, in *H. salinarum* one with a T-rich box about 25–30 bp upstream
//! (an archaeal promoter: leaderless genes) and one without.

use crate::orfs::Orf;

/// Bases upstream of the start codon in the window.
pub const UP: usize = 30;

/// Bases after the start codon in the window.
pub const DOWN: usize = 15;

/// Total slots in the context window (`UP + DOWN`).
pub const LEN: usize = UP + DOWN;

/// Classes of upstream sequence in the mixture model. Three did better on
/// some benchmark genomes and worse on others.
pub const UPSTREAM_CLASSES: usize = 2;

/// EM iterations when fitting the mixture (10 to 100 gave the same results
/// on the benchmark genomes).
const MIXTURE_ITERATIONS: usize = 30;

/// A start's window as base indices, [`NONE`] where there is no base.
pub type Window = [u8; LEN];

/// No base at a window slot: off the sequence, or not A/C/G/T (the same
/// code as in an encoded sequence).
const NONE: u8 = crate::code::NO_BASE;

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

/// The window around a start at `pos` on `seq`, as an array.
fn window_array(seq: &[u8], pos: usize) -> Window {
    let mut w = [NONE; LEN];
    for (k, b) in window(seq, pos) {
        w[k] = b as u8;
    }
    w
}

/// The window around a start at `pos`, from an encoded sequence's bases
/// ([`crate::code::Encoded::bases`]): as [`window_array`] on the sequence.
pub fn window_encoded(bases: &[u8], pos: usize) -> Window {
    if pos >= UP && pos + 3 + DOWN <= bases.len() {
        let mut w = [NONE; LEN];
        w[..UP].copy_from_slice(&bases[pos - UP..pos]);
        w[UP..].copy_from_slice(&bases[pos + 3..pos + 3 + DOWN]);
        w
    } else {
        std::array::from_fn(|k| slot(pos, k, bases.len()).map_or(NONE, |p| bases[p]))
    }
}

/// The sum of per-slot log probabilities `lp` over `slots` of window `x`.
fn log_lik(lp: &[[f64; 4]], x: &Window, slots: std::ops::Range<usize>) -> f64 {
    slots.filter(|&k| x[k] != NONE).map(|k| lp[k][x[k] as usize]).sum()
}

/// Pre-built branchless 2-base pair lookup tables for a 2-class upstream
/// mixture model: `up_pairs` folds `lp_class - other` for pairs of consecutive
/// upstream slots (`0..UP`, 5th base = `NONE` -> 0.0), and `down_pairs` /
/// `down_last` hold the downstream weights (`UP..LEN`).
#[derive(Clone, Debug, PartialEq)]
struct TwoClassTables {
    up_pairs: [[[f64; 2]; 25]; UP / 2],
    down_pairs: [[f64; 25]; DOWN / 2],
    down_last: [f64; 5],
}

impl TwoClassTables {
    fn new(lp0: &[[f64; 4]], lp1: &[[f64; 4]], other: &[[f64; 4]], w: &[[f64; 4]]) -> Box<Self> {
        let mut t = Box::new(TwoClassTables {
            up_pairs: [[[0.0; 2]; 25]; UP / 2],
            down_pairs: [[0.0; 25]; DOWN / 2],
            down_last: [0.0; 5],
        });
        for (p, pairs) in t.up_pairs.iter_mut().enumerate() {
            let k0 = 2 * p;
            let k1 = k0 + 1;
            let mut s0 = [[0.0f64; 2]; 5];
            let mut s1 = [[0.0f64; 2]; 5];
            for b in 0..4 {
                s0[b] = [lp0[k0][b] - other[k0][b], lp1[k0][b] - other[k0][b]];
                s1[b] = [lp0[k1][b] - other[k1][b], lp1[k1][b] - other[k1][b]];
            }
            for (b0, v0) in s0.iter().enumerate() {
                for (b1, v1) in s1.iter().enumerate() {
                    pairs[b0 * 5 + b1] = [v0[0] + v1[0], v0[1] + v1[1]];
                }
            }
        }
        for (p, pairs) in t.down_pairs.iter_mut().enumerate() {
            let k0 = UP + 2 * p;
            let k1 = k0 + 1;
            let mut s0 = [0.0f64; 5];
            let mut s1 = [0.0f64; 5];
            s0[..4].copy_from_slice(&w[k0]);
            s1[..4].copy_from_slice(&w[k1]);
            for (b0, &v0) in s0.iter().enumerate() {
                for (b1, &v1) in s1.iter().enumerate() {
                    pairs[b0 * 5 + b1] = v0 + v1;
                }
            }
        }
        if DOWN % 2 == 1 {
            t.down_last[..4].copy_from_slice(&w[LEN - 1]);
        }
        t
    }

    #[inline]
    fn score_one(&self, lw0: f64, lw1: f64, x: &Window) -> f64 {
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        for (p, row) in self.up_pairs.iter().enumerate() {
            let idx = (x[2 * p].min(NONE) as usize) * 5 + (x[2 * p + 1].min(NONE) as usize);
            let v = row[idx];
            s0 += v[0];
            s1 += v[1];
        }
        let mut d = 0.0;
        for (p, row) in self.down_pairs.iter().enumerate() {
            let idx = (x[UP + 2 * p].min(NONE) as usize) * 5 + (x[UP + 2 * p + 1].min(NONE) as usize);
            d += row[idx];
        }
        d += self.down_last[x[LEN - 1].min(NONE) as usize];
        crate::coding::log_sum_exp2(lw0 + s0, lw1 + s1) + d
    }

    #[inline]
    fn score_batch4(&self, lw0: f64, lw1: f64, offset: f64, xs: &[Window; BATCH], out: &mut Vec<f64>) {
        let mut acc = [[0.0f64; 2]; BATCH];
        for (p, row) in self.up_pairs.iter().enumerate() {
            let k0 = 2 * p;
            let k1 = k0 + 1;
            for j in 0..BATCH {
                let x = &xs[j];
                let idx = (x[k0].min(NONE) as usize) * 5 + (x[k1].min(NONE) as usize);
                let v = row[idx];
                acc[j][0] += v[0];
                acc[j][1] += v[1];
            }
        }
        let mut down = [0.0f64; BATCH];
        for (p, row) in self.down_pairs.iter().enumerate() {
            let k0 = UP + 2 * p;
            let k1 = k0 + 1;
            for j in 0..BATCH {
                let x = &xs[j];
                let idx = (x[k0].min(NONE) as usize) * 5 + (x[k1].min(NONE) as usize);
                down[j] += row[idx];
            }
        }
        for j in 0..BATCH {
            down[j] += self.down_last[xs[j][LEN - 1].min(NONE) as usize];
        }
        for j in 0..BATCH {
            let up = crate::coding::log_sum_exp2(lw0 + acc[j][0], lw1 + acc[j][1]);
            out.push((up + down[j]) - offset);
        }
    }
}

/// Build a 2-base pair lookup table for `lp1[k][b] - lp0[k][b]` over `0..UP`
/// (used in 2-class EM E-steps so each window needs one scalar sum + one
/// `sigmoid_fast` call).
fn delta_pair_table(lp0: &[[f64; 4]], lp1: &[[f64; 4]]) -> [[f64; 25]; UP / 2] {
    let mut pairs = [[0.0f64; 25]; UP / 2];
    for (p, row) in pairs.iter_mut().enumerate() {
        let k0 = 2 * p;
        let k1 = k0 + 1;
        let mut d0 = [0.0f64; 5];
        let mut d1 = [0.0f64; 5];
        for b in 0..4 {
            d0[b] = lp1[k0][b] - lp0[k0][b];
            d1[b] = lp1[k1][b] - lp0[k1][b];
        }
        for (b0, &v0) in d0.iter().enumerate() {
            for (b1, &v1) in d1.iter().enumerate() {
                row[b0 * 5 + b1] = v0 + v1;
            }
        }
    }
    pairs
}

/// Per upstream slot and base, up to four sets of per-slot log probabilities
/// side by side (unused lanes zero), so that a window's sums under all of
/// them take one pass ([`lane_sums`]).
type Lanes = [[[f64; 4]; 4]; UP];

/// [`Lanes`] from up to four sets of per-slot log probabilities (at least
/// [`UP`] slots each).
fn lanes(sets: &[&[[f64; 4]]]) -> Box<Lanes> {
    assert!(sets.len() <= 4);
    let mut t = Box::new([[[0.0; 4]; 4]; UP]);
    for (j, lp) in sets.iter().enumerate() {
        for k in 0..UP {
            for b in 0..4 {
                t[k][b][j] = lp[k][b];
            }
        }
    }
    t
}

/// Windows scored together by [`lane_sums_batch`] and
/// [`ContextModel::window_weights`]: each window's sums are a chain of
/// dependent additions, so several windows at once keep the CPU busy.
const BATCH: usize = 4;

/// Upstream sums of each of up to [`BATCH`] windows (in the first
/// `xs.len()` elements), interleaved.
#[inline]
fn lane_sums_batch(t: &Lanes, xs: &[Window]) -> [[f64; 4]; BATCH] {
    debug_assert!(xs.len() <= BATCH);
    let mut acc = [[-0.0f64; 4]; BATCH];
    for (k, row) in t.iter().enumerate() {
        for (a, x) in acc.iter_mut().zip(xs) {
            let b = x[k];
            if b != NONE {
                let r = &row[b as usize & 3];
                for j in 0..4 {
                    a[j] += r[j];
                }
            }
        }
    }
    acc
}

/// Per-slot log probabilities from counts (pseudocounts included).
fn log_probs(counts: &[[f64; 4]]) -> Vec<[f64; 4]> {
    counts
        .iter()
        .map(|c| {
            let t: f64 = c.iter().sum();
            std::array::from_fn(|b| (c[b] / t).ln())
        })
        .collect()
}

/// Per-slot `Q`, the probabilities of the bases at the other candidate
/// starts: the mean of the upstream ones' and the downstream ones' (see the
/// module documentation), each with a pseudocount of one per base.
fn other_probs(upstream: &[[u64; 4]], downstream: &[[u64; 4]]) -> Vec<[f64; 4]> {
    upstream
        .iter()
        .zip(downstream)
        .map(|(u, d)| {
            let tu = u.iter().sum::<u64>() as f64 + 4.0;
            let td = d.iter().sum::<u64>() as f64 + 4.0;
            std::array::from_fn(|b| 0.5 * (u[b] as f64 + 1.0) / tu + 0.5 * (d[b] as f64 + 1.0) / td)
        })
        .collect()
}

fn other_probs5(upstream: &[[u64; 5]], downstream: &[[u64; 5]]) -> Vec<[f64; 4]> {
    upstream
        .iter()
        .zip(downstream)
        .map(|(u, d)| {
            let tu = (u[0] + u[1] + u[2] + u[3]) as f64 + 4.0;
            let td = (d[0] + d[1] + d[2] + d[3]) as f64 + 4.0;
            std::array::from_fn(|b| 0.5 * (u[b] as f64 + 1.0) / tu + 0.5 * (d[b] as f64 + 1.0) / td)
        })
        .collect()
}

/// Per-class upstream mixture sufficient statistics: `(share, slot_counts)`.
pub type ClassStats = (f64, Vec<[f64; 4]>);

/// Additive sufficient statistics of a fitted [`ContextModel`] (without raw
/// windows), suitable for serialization, cluster pooling, and prior
/// adaptation.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextStats {
    pub chosen: Vec<[u64; 4]>,
    pub upstream: Vec<[u64; 4]>,
    pub downstream: Vec<[u64; 4]>,
    pub n_chosen: u64,
    /// Per upstream mixture class (empty for a single-class model):
    /// `(share, slot_counts)` where `slot_counts` has length [`UP`] and holds
    /// raw fractional counts (before the +1 pseudocount).
    pub classes: Vec<ClassStats>,
    /// Centring offset subtracted from uncentred weights (`0.0` in generative mode).
    pub offset: f64,
}

impl ContextStats {
    /// Reconstruct the [`ContextModel`] from these sufficient statistics.
    pub fn model(&self) -> ContextModel {
        assert_eq!(self.chosen.len(), LEN);
        assert_eq!(self.upstream.len(), LEN);
        assert_eq!(self.downstream.len(), LEN);
        let w: Vec<[f64; 4]> = self
            .chosen
            .iter()
            .zip(other_probs(&self.upstream, &self.downstream))
            .map(|(c, q)| {
                let tc = c.iter().sum::<u64>() as f64 + 4.0;
                std::array::from_fn(|b| ((c[b] as f64 + 1.0) / tc).ln() - q[b].ln())
            })
            .collect();
        if self.classes.is_empty() {
            return ContextModel { w, mixture: None, offset: self.offset };
        }
        let other: Vec<[f64; 4]> = other_probs(&self.upstream[..UP], &self.downstream[..UP]).into_iter().map(|q| q.map(f64::ln)).collect();
        let k = self.classes.len();
        let total_share: f64 = self.classes.iter().map(|(s, _)| *s).sum();
        let comps: Vec<(f64, Vec<[f64; 4]>)> = self
            .classes
            .iter()
            .map(|(share, raw)| {
                let lp: Vec<[f64; 4]> = raw
                    .iter()
                    .map(|c| {
                        let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                        std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                    })
                    .collect();
                (((share + 1.0) / (total_share + k as f64)).ln(), lp)
            })
            .collect();
        let two_class = (k == 2).then(|| TwoClassTables::new(&comps[0].1, &comps[1].1, &other, &w));
        ContextModel { w, mixture: Some(Mixture { classes: comps, other, two_class }), offset: self.offset }
    }

    /// Add `other`'s counts into `self`, aligning mixture classes by expected
    /// log-likelihood so matching motifs (e.g. SD with SD, leaderless with
    /// leaderless) pool together.
    pub fn merge(&mut self, other: &Self) {
        for (a, b) in self.chosen.iter_mut().zip(&other.chosen) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        for (a, b) in self.upstream.iter_mut().zip(&other.upstream) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        for (a, b) in self.downstream.iter_mut().zip(&other.downstream) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        let n_old = self.n_chosen as f64;
        let n_add = other.n_chosen as f64;
        if n_old + n_add > 0.0 {
            self.offset = (self.offset * n_old + other.offset * n_add) / (n_old + n_add);
        }
        self.n_chosen += other.n_chosen;
        if self.classes.is_empty() || other.classes.is_empty() {
            if self.classes.is_empty() {
                self.classes = other.classes.clone();
            }
            return;
        }
        assert_eq!(self.classes.len(), other.classes.len(), "mismatched context class counts");
        // For two classes (the standard case), pick the pairing (identity vs
        // swapped) with higher cross log-likelihood.
        let lp = |raw: &[[f64; 4]]| -> Vec<[f64; 4]> {
            raw.iter()
                .map(|c| {
                    let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                    std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                })
                .collect()
        };
        let xll = |a_lp: &[[f64; 4]], b_raw: &[[f64; 4]]| -> f64 {
            a_lp.iter().zip(b_raw).map(|(p, c)| (0..4).map(|b| p[b] * c[b]).sum::<f64>()).sum()
        };
        let swap = if self.classes.len() == 2 {
            let lp0 = lp(&self.classes[0].1);
            let lp1 = lp(&self.classes[1].1);
            let id = xll(&lp0, &other.classes[0].1) + xll(&lp1, &other.classes[1].1);
            let sw = xll(&lp0, &other.classes[1].1) + xll(&lp1, &other.classes[0].1);
            sw > id
        } else {
            false
        };
        for (idx, (sh_a, slots_a)) in self.classes.iter_mut().enumerate() {
            let src = if swap { 1 - idx } else { idx };
            let (sh_b, slots_b) = &other.classes[src];
            *sh_a += *sh_b;
            for (ra, rb) in slots_a.iter_mut().zip(slots_b) {
                for b in 0..4 {
                    ra[b] += rb[b];
                }
            }
        }
    }

    /// Scale all counts by `factor` (for MAP prior scaling).
    pub fn scaled(&self, factor: f64) -> Self {
        let sc = |x: u64| (x as f64 * factor).round() as u64;
        ContextStats {
            chosen: self.chosen.iter().map(|r| r.map(sc)).collect(),
            upstream: self.upstream.iter().map(|r| r.map(sc)).collect(),
            downstream: self.downstream.iter().map(|r| r.map(sc)).collect(),
            n_chosen: sc(self.n_chosen),
            classes: self
                .classes
                .iter()
                .map(|(sh, slots)| (*sh * factor, slots.iter().map(|r| r.map(|v| v * factor)).collect()))
                .collect(),
            offset: self.offset,
        }
    }

    /// Update a copy of these prior stats with new observations from `obs`
    /// (`ContextCounts`) by running MAP-EM to convergence (holding `self` as
    /// the conjugate Dirichlet prior on class weights and slot probabilities),
    /// for MAP adaptation on mid-length contigs.
    pub fn adapt_with(&self, obs: &ContextCounts) -> Self {
        let mut out = self.clone();
        for (a, b) in out.chosen.iter_mut().zip(&obs.chosen) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        for (a, b) in out.upstream.iter_mut().zip(&obs.upstream) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        for (a, b) in out.downstream.iter_mut().zip(&obs.downstream) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        out.n_chosen += obs.n_chosen;
        if out.classes.is_empty() || obs.windows.is_empty() {
            return out;
        }
        let k = self.classes.len();
        if k == 2 {
            // Fast 2-class MAP-EM: single scalar delta sum + sigmoid_fast.
            let mut cur = self.classes.clone();
            let mut obs_up = [[0.0f64; 4]; UP];
            for x in &obs.windows {
                for (slot, &b) in obs_up.iter_mut().zip(&x[..UP]) {
                    if b != NONE {
                        slot[b as usize & 3] += 1.0;
                    }
                }
            }
            let obs_n = obs.windows.len() as f64;
            for _ in 0..15 {
                let total_share = cur[0].0 + cur[1].0;
                let lw0 = ((cur[0].0 + 1.0) / (total_share + 2.0)).ln();
                let lw1 = ((cur[1].0 + 1.0) / (total_share + 2.0)).ln();
                let lp0: Vec<[f64; 4]> = cur[0]
                    .1
                    .iter()
                    .map(|c| {
                        let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                        std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                    })
                    .collect();
                let lp1: Vec<[f64; 4]> = cur[1]
                    .1
                    .iter()
                    .map(|c| {
                        let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                        std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                    })
                    .collect();
                let dp = delta_pair_table(&lp0, &lp1);
                let lw_diff = lw1 - lw0;
                let mut sh0 = 0.0;
                let mut c0 = [[0.0f64; 5]; UP];
                for x in &obs.windows {
                    let mut s = lw_diff;
                    for (p, row) in dp.iter().enumerate() {
                        s += row[(x[2 * p].min(NONE) as usize) * 5 + (x[2 * p + 1].min(NONE) as usize)];
                    }
                    let r0 = crate::coding::sigmoid_fast(-s);
                    sh0 += r0;
                    for (slot, &b) in c0.iter_mut().zip(&x[..UP]) {
                        slot[b.min(NONE) as usize] += r0;
                    }
                }
                let sh1 = obs_n - sh0;
                let mut next = self.classes.clone();
                next[0].0 += sh0;
                next[1].0 += sh1;
                for pos in 0..UP {
                    for b in 0..4 {
                        next[0].1[pos][b] += c0[pos][b];
                        next[1].1[pos][b] += obs_up[pos][b] - c0[pos][b];
                    }
                }
                let max_diff = (cur[0].0 - next[0].0).abs().max((cur[1].0 - next[1].0).abs());
                cur = next;
                if max_diff < 1e-3 {
                    break;
                }
            }
            out.classes = cur;
            return out;
        }
        let mut l = vec![0.0f64; k];
        let mut cur = self.classes.clone();
        for _ in 0..15 {
            let total_share: f64 = cur.iter().map(|(s, _)| *s).sum();
            let comps: Vec<(f64, Vec<[f64; 4]>)> = cur
                .iter()
                .map(|(share, raw)| {
                    let lp: Vec<[f64; 4]> = raw
                        .iter()
                        .map(|c| {
                            let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                            std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                        })
                        .collect();
                    (((share + 1.0) / (total_share + k as f64)).ln(), lp)
                })
                .collect();
            let mut next = self.classes.clone();
            for x in &obs.windows {
                for (lv, (lw, lp)) in l.iter_mut().zip(&comps) {
                    *lv = lw + log_lik(lp, x, 0..UP);
                }
                let z = log_sum_exp(l.iter().copied());
                for (c, &lv) in l.iter().enumerate() {
                    let r = (lv - z).exp();
                    next[c].0 += r;
                    let slots = &mut next[c].1;
                    for (slot, &b) in slots.iter_mut().zip(&x[..UP]) {
                        if b != NONE {
                            slot[b as usize & 3] += r;
                        }
                    }
                }
            }
            let max_diff = cur
                .iter()
                .zip(&next)
                .map(|((a, _), (b, _))| (a - b).abs())
                .fold(0.0f64, f64::max);
            cur = next;
            if max_diff < 1e-3 {
                break;
            }
        }
        out.classes = cur;
        out
    }
}

/// Counts for training a [`ContextModel`].
#[derive(Clone, Debug)]
pub struct ContextCounts {
    /// Per-slot base counts `[A, C, G, T, NONE]` (5th lane absorbs `NONE` branchlessly).
    chosen: [[u64; 5]; LEN],
    /// At the other candidate starts upstream of the chosen ones.
    upstream: [[u64; 5]; LEN],
    /// At the other candidate starts downstream of the chosen ones.
    downstream: [[u64; 5]; LEN],
    n_chosen: u64,
    /// The chosen starts' windows, for the mixture.
    windows: Vec<Window>,
}

impl Default for ContextCounts {
    fn default() -> Self {
        Self { chosen: [[0; 5]; LEN], upstream: [[0; 5]; LEN], downstream: [[0; 5]; LEN], n_chosen: 0, windows: Vec::new() }
    }
}

impl ContextCounts {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn chosen_counts(&self) -> Vec<[u64; 4]> {
        self.chosen.iter().map(|r| [r[0], r[1], r[2], r[3]]).collect()
    }

    /// Count one training gene on `seq` (its strand's sequence): the context
    /// of its start codon at `chosen` (strand coordinates), and those of the
    /// other starts of its ORF that give a gene at least `min_len` bp long
    /// (the candidates it was chosen over). A gene without a start codon (`None`,
    /// 5' partial) is not counted.
    pub fn add(&mut self, seq: &[u8], orf: &Orf, chosen: Option<usize>, min_len: usize) {
        self.add_encoded(&crate::code::Encoded::new(seq).bases, orf, chosen, min_len);
    }

    /// As [`Self::add`], given the bases of the encoded sequence
    /// ([`crate::code::Encoded::bases`]).
    pub fn add_encoded(&mut self, bases: &[u8], orf: &Orf, chosen: Option<usize>, min_len: usize) {
        let Some(chosen) = chosen else { return };
        self.add_chosen(window_encoded(bases, chosen));
        for s in orf.starts.iter().filter(|s| s.pos != chosen && orf.end - s.pos >= min_len) {
            let other = if s.pos < chosen { &mut self.upstream } else { &mut self.downstream };
            let w = window_encoded(bases, s.pos);
            for (c, &b) in other.iter_mut().zip(&w) {
                c[b.min(NONE) as usize] += 1;
            }
        }
    }

    /// As [`Self::add`], given the windows of the ORF's starts that give a
    /// gene at least `min_len` bp long (in order) and the index among them of
    /// the chosen one.
    pub fn add_windows(&mut self, windows: &[Window], chosen: usize) {
        self.add_chosen(windows[chosen]);
        for x in &windows[..chosen] {
            for (c, &b) in self.upstream.iter_mut().zip(x) {
                c[b.min(NONE) as usize] += 1;
            }
        }
        for x in &windows[chosen + 1..] {
            for (c, &b) in self.downstream.iter_mut().zip(x) {
                c[b.min(NONE) as usize] += 1;
            }
        }
    }

    /// Count only the chosen start, given its window: enough for counts
    /// used only to centre a model on (the `centre` of
    /// [`Self::model_centred_on`] and [`Self::mixture_centred_on`], which
    /// reads nothing else).
    pub fn add_chosen(&mut self, w: Window) {
        self.n_chosen += 1;
        for (c, &b) in self.chosen.iter_mut().zip(&w) {
            c[b.min(NONE) as usize] += 1;
        }
        self.windows.push(w);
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
        let w = self.log_ratios();
        // The weights are additive over slots, so the mean over the chosen
        // starts comes from the counts.
        let total: f64 = centre.chosen.iter().zip(&w).map(|(c, w)| (0..4).map(|b| c[b] as f64 * w[b]).sum::<f64>()).sum();
        let offset = if centre.n_chosen == 0 { 0.0 } else { total / centre.n_chosen as f64 };
        ContextModel { w, mixture: None, offset }
    }

    /// The mixture model with `classes` upstream classes (see the module
    /// documentation), learned from these counts and centred on the mean
    /// weight of the starts chosen in `centre`. With one class, or no starts
    /// to learn from, it is the plain model.
    ///
    /// EM starts from a split of the chosen starts by their upstream weight
    /// under the plain model (in `classes` equal parts), so it is
    /// deterministic.
    pub fn mixture_centred_on(&self, centre: &ContextCounts, classes: usize) -> ContextModel {
        self.mixture_with_centre(Some(centre), classes)
    }

    /// As [`Self::mixture_centred_on`], without subtracting the training
    /// starts' mean weight (uncentred log-likelihood ratio).
    pub fn mixture_uncentred(&self, classes: usize) -> ContextModel {
        self.mixture_with_centre(None, classes)
    }

    /// Fit a context model (with `classes` upstream mixture classes, centred on
    /// `centre` if `Some`, or uncentred if `None`) and return both the model
    /// and its exportable [`ContextStats`].
    pub fn fit_stats(&self, centre: Option<&ContextCounts>, classes: usize) -> (ContextModel, ContextStats) {
        let (model, class_stats) = self.mixture_with_centre_and_stats(centre, classes);
        let stats = ContextStats {
            chosen: self.chosen.iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
            upstream: self.upstream.iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
            downstream: self.downstream.iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
            n_chosen: self.n_chosen,
            classes: class_stats,
            offset: model.offset,
        };
        (model, stats)
    }

    fn mixture_with_centre(&self, centre: Option<&ContextCounts>, classes: usize) -> ContextModel {
        self.mixture_with_centre_and_stats(centre, classes).0
    }

    fn mixture_with_centre_and_stats(&self, centre: Option<&ContextCounts>, classes: usize) -> (ContextModel, Vec<ClassStats>) {
        assert!(classes >= 1, "at least one class is needed");
        if classes == 1 || self.windows.is_empty() {
            let mut m = match centre {
                Some(c) => self.model_centred_on(c),
                None => ContextModel { w: self.log_ratios(), mixture: None, offset: 0.0 },
            };
            if centre.is_none() {
                m.offset = 0.0;
            }
            return (m, Vec::new());
        }
        let w = self.log_ratios();
        let other: Vec<[f64; 4]> = other_probs5(&self.upstream[..UP], &self.downstream[..UP]).into_iter().map(|q| q.map(f64::ln)).collect();
        let n = self.windows.len();
        let up: Vec<f64> = self.windows.iter().map(|x| log_lik(&w, x, 0..UP)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| up[a].total_cmp(&up[b]).then(a.cmp(&b)));

        if classes == 2 {
            // Fast 2-class EM: scalar responsibility r0 (r1 = 1 - r0), single
            // scalar M-step accumulator (recovering class 1 from total_up),
            // and 2-base pair delta table + sigmoid_fast in the E-step.
            let mut resp0 = vec![0.0f64; n];
            for (rank, &i) in order.iter().enumerate() {
                if rank * 2 < n {
                    resp0[i] = 1.0;
                }
            }
            let total_up: [[f64; 4]; UP] = std::array::from_fn(|k| std::array::from_fn(|b| self.chosen[k][b] as f64));
            let mut c0 = [[0.0f64; 5]; UP];
            let mut counts0 = vec![[0.0f64; 4]; UP];
            let mut counts1 = vec![[0.0f64; 4]; UP];
            let mut sh0 = 0.0;
            let mut sh1 = 0.0;
            let mut lw0 = 0.0;
            let mut lw1 = 0.0;
            let mut lp0 = Vec::new();
            let mut lp1 = Vec::new();
            let n_f = n as f64;
            let denom = (n + 2) as f64;
            for iteration in 0..=MIXTURE_ITERATIONS {
                sh0 = 0.0;
                c0.fill([1.0; 5]);
                for (x, &r0) in self.windows.iter().zip(&resp0) {
                    sh0 += r0;
                    for (slot, &b) in c0.iter_mut().zip(&x[..UP]) {
                        slot[b.min(NONE) as usize] += r0;
                    }
                }
                sh1 = (n_f - sh0).max(0.0); // rounding could make it negative
                for k in 0..UP {
                    for b in 0..4 {
                        counts0[k][b] = c0[k][b];
                        counts1[k][b] = (total_up[k][b] + 2.0 - c0[k][b]).max(1.0);
                    }
                }
                lw0 = ((sh0 + 1.0) / denom).ln();
                lw1 = ((sh1 + 1.0) / denom).ln();
                lp0 = log_probs(&counts0);
                lp1 = log_probs(&counts1);
                if iteration == MIXTURE_ITERATIONS {
                    break;
                }
                let dp = delta_pair_table(&lp0, &lp1);
                let lw_diff = lw1 - lw0;
                let mut max_diff = 0.0f64;
                let (win_chunks, win_rem) = self.windows.as_chunks::<BATCH>();
                let (resp_chunks, resp_rem) = resp0.as_chunks_mut::<BATCH>();
                for (xs, rs) in win_chunks.iter().zip(resp_chunks.iter_mut()) {
                    let mut sums = [lw_diff; BATCH];
                    for (p, row) in dp.iter().enumerate() {
                        let k0 = 2 * p;
                        let k1 = k0 + 1;
                        for j in 0..BATCH {
                            let x = &xs[j];
                            sums[j] += row[(x[k0].min(NONE) as usize) * 5 + (x[k1].min(NONE) as usize)];
                        }
                    }
                    for j in 0..BATCH {
                        let nr = crate::coding::sigmoid_fast(-sums[j]);
                        max_diff = max_diff.max((nr - rs[j]).abs());
                        rs[j] = nr;
                    }
                }
                for (x, r) in win_rem.iter().zip(resp_rem.iter_mut()) {
                    let mut s = lw_diff;
                    for (p, row) in dp.iter().enumerate() {
                        s += row[(x[2 * p].min(NONE) as usize) * 5 + (x[2 * p + 1].min(NONE) as usize)];
                    }
                    let nr = crate::coding::sigmoid_fast(-s);
                    max_diff = max_diff.max((nr - *r).abs());
                    *r = nr;
                }
                if max_diff < 1e-6 {
                    break;
                }
            }
            let two_class = Some(TwoClassTables::new(&lp0, &lp1, &other, &w));
            let comps = vec![(lw0, lp0), (lw1, lp1)];
            let mut model = ContextModel { w, mixture: Some(Mixture { classes: comps, other, two_class }), offset: 0.0 };
            if let Some(centre) = centre
                && !centre.windows.is_empty()
            {
                model.offset = centre.windows.iter().map(|x| model.window_weight(x)).sum::<f64>() / centre.windows.len() as f64;
            }
            let class_stats = vec![
                (sh0, counts0.into_iter().map(|row| row.map(|v| (v - 1.0).max(0.0))).collect()),
                (sh1, counts1.into_iter().map(|row| row.map(|v| (v - 1.0).max(0.0))).collect()),
            ];
            return (model, class_stats);
        }

        let mut resp = vec![vec![0.0f64; classes]; n];
        for (rank, &i) in order.iter().enumerate() {
            resp[i][rank * classes / n] = 1.0;
        }
        let mut comps: Vec<(f64, Vec<[f64; 4]>)> = Vec::new();
        let mut counts = vec![vec![[0.0f64; 4]; UP]; classes];
        let mut shares = vec![0.0f64; classes];
        let mut l = vec![0.0f64; classes];
        // With up to four classes, the counts by slot, base and class (each
        // window's responsibilities added to all classes at once).
        let mut lane_counts: Option<Box<Lanes>> = (classes <= 4).then(|| Box::new([[[0.0; 4]; 4]; UP]));
        for iteration in 0..=MIXTURE_ITERATIONS {
            // M step: each class's share and upstream base distributions,
            // with a pseudocount of one. All classes in one pass over the
            // windows (each sum still in window order).
            shares.fill(0.0);
            match &mut lane_counts {
                Some(lc) => {
                    for slot in lc.iter_mut() {
                        *slot = [[1.0; 4]; 4];
                    }
                    for (x, r) in self.windows.iter().zip(&resp) {
                        let mut rs = [0.0f64; 4];
                        rs[..classes].copy_from_slice(&r[..classes]);
                        for (sh, &rc) in shares.iter_mut().zip(r) {
                            *sh += rc;
                        }
                        for (slot, &b) in lc.iter_mut().zip(&x[..UP]) {
                            if b != NONE {
                                let cell = &mut slot[b as usize & 3];
                                for j in 0..4 {
                                    cell[j] += rs[j];
                                }
                            }
                        }
                    }
                    for (c, cs) in counts.iter_mut().enumerate() {
                        for (cell, slot) in cs.iter_mut().zip(lc.iter()) {
                            *cell = std::array::from_fn(|b| slot[b][c]);
                        }
                    }
                }
                None => {
                    for cs in counts.iter_mut() {
                        cs.iter_mut().for_each(|c| *c = [1.0; 4]);
                    }
                    for (x, r) in self.windows.iter().zip(&resp) {
                        for c in 0..classes {
                            let rc = r[c];
                            shares[c] += rc;
                            let cs = &mut counts[c];
                            for k in (0..UP).filter(|&k| x[k] != NONE) {
                                cs[k][x[k] as usize & 3] += rc;
                            }
                        }
                    }
                }
            }
            comps = counts.iter().zip(&shares).map(|(cs, &share)| (((share + 1.0) / (n + classes) as f64).ln(), log_probs(cs))).collect();
            if iteration == MIXTURE_ITERATIONS {
                break;
            }
            // E step: each start's posterior over the classes (with up to
            // four classes, their sums in one pass).
            let t = (classes <= 4).then(|| lanes(&comps.iter().map(|(_, lp)| &lp[..]).collect::<Vec<_>>()));
            for (xs, rs) in self.windows.chunks(BATCH).zip(resp.chunks_mut(BATCH)) {
                let sums = t.as_ref().map(|t| lane_sums_batch(t, xs));
                for (i, (x, r)) in xs.iter().zip(rs).enumerate() {
                    match &sums {
                        Some(sums) => {
                            for ((l, (lw, _)), s) in l.iter_mut().zip(&comps).zip(sums[i]) {
                                *l = lw + s;
                            }
                        }
                        None => {
                            for (l, (lw, lp)) in l.iter_mut().zip(&comps) {
                                *l = lw + log_lik(lp, x, 0..UP);
                            }
                        }
                    }
                    let z = log_sum_exp(l.iter().copied());
                    for (r, l) in r.iter_mut().zip(&l) {
                        *r = (l - z).exp();
                    }
                }
            }
        }
        let mut model = ContextModel { w, mixture: Some(Mixture { classes: comps, other, two_class: None }), offset: 0.0 };
        if let Some(centre) = centre
            && !centre.windows.is_empty()
        {
            model.offset = centre.windows.iter().map(|x| model.window_weight(x)).sum::<f64>() / centre.windows.len() as f64;
        }
        // Raw per-class counts without the +1 pseudocount, so ContextStats::model
        // and pooled models add the pseudocount once.
        let class_stats: Vec<(f64, Vec<[f64; 4]>)> = shares
            .into_iter()
            .zip(counts)
            .map(|(sh, cs)| (sh, cs.into_iter().map(|row| row.map(|v| (v - 1.0).max(0.0))).collect()))
            .collect();
        (model, class_stats)
    }

    /// Per-slot log ratios, chosen starts against the others (balanced,
    /// [`other_probs`]), with a pseudocount of one per base.
    fn log_ratios(&self) -> Vec<[f64; 4]> {
        self
            .chosen
            .iter()
            .zip(other_probs5(&self.upstream, &self.downstream))
            .map(|(c, q)| {
                let tc = (c[0] + c[1] + c[2] + c[3]) as f64 + 4.0;
                std::array::from_fn(|b| ((c[b] as f64 + 1.0) / tc).ln() - q[b].ln())
            })
            .collect()
    }
}

fn log_sum_exp(xs: impl Iterator<Item = f64> + Clone) -> f64 {
    let m = xs.clone().fold(f64::NEG_INFINITY, f64::max);
    // exp(0) is 1 exactly: the maximum's term needs no call.
    m + xs.map(|x| exp_or_one(x - m)).sum::<f64>().ln()
}

/// `d.exp()`, without calling it for `d == 0` (whose exponential is exactly
/// 1).
#[inline]
fn exp_or_one(d: f64) -> f64 {
    if d == 0.0 { 1.0 } else { d.exp() }
}

/// The upstream part of a mixture model.
#[derive(Clone, Debug, PartialEq)]
struct Mixture {
    /// Per class: ln of its share, and per upstream slot ln P(base | class).
    classes: Vec<(f64, Vec<[f64; 4]>)>,
    /// Per upstream slot, ln Q(base) at the candidate starts not chosen
    /// ([`other_probs`]).
    other: Vec<[f64; 4]>,
    /// With two classes: branchless 2-base pair tables folding `lp - other`
    /// and downstream weights.
    two_class: Option<Box<TwoClassTables>>,
}

/// Per-offset base weights (log ratios), or a mixture for the upstream part,
/// and the offset that centres them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContextModel {
    /// Empty for the flat model.
    w: Vec<[f64; 4]>,
    /// If set, it scores the upstream slots instead of `w`.
    mixture: Option<Mixture>,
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
        self.weight_of(&window_array(seq, pos))
    }

    /// As [`Self::weight`], given the bases of the encoded sequence
    /// ([`crate::code::Encoded::bases`]).
    #[inline]
    pub fn weight_encoded(&self, bases: &[u8], pos: usize) -> f64 {
        if self.w.is_empty() {
            return 0.0;
        }
        self.weight_of(&window_encoded(bases, pos))
    }

    /// Append the weight of each window in `windows` to `out`: as
    /// [`Self::weight`] of the starts they are the windows of.
    pub fn window_weights(&self, windows: &[Window], out: &mut Vec<f64>) {
        if self.w.is_empty() {
            out.extend(std::iter::repeat_n(0.0, windows.len()));
            return;
        }
        let Some(m) = &self.mixture else {
            out.extend(windows.iter().map(|x| self.weight_of(x)));
            return;
        };
        let (Some(t), [(lw0, _), (lw1, _)]) = (&m.two_class, &m.classes[..]) else {
            out.extend(windows.iter().map(|x| self.weight_of(x)));
            return;
        };
        // Two classes: branchless 2-base pair tables, 4 windows at once.
        let (chunks, rem) = windows.as_chunks::<BATCH>();
        for xs in chunks {
            t.score_batch4(*lw0, *lw1, self.offset, xs, out);
        }
        for x in rem {
            out.push(t.score_one(*lw0, *lw1, x) - self.offset);
        }
    }

    /// The (centred) weight of a window.
    fn weight_of(&self, x: &Window) -> f64 {
        if self.mixture.is_some() {
            return self.window_weight(x) - self.offset;
        }
        log_lik(&self.w, x, 0..LEN) - self.offset
    }

    #[cfg(test)]
    fn weight_direct(&self, seq: &[u8], pos: usize) -> f64 {
        if self.w.is_empty() {
            return 0.0;
        }
        if self.mixture.is_some() {
            return self.window_weight(&window_array(seq, pos)) - self.offset;
        }
        window(seq, pos).map(|(k, b)| self.w[k][b]).sum::<f64>() - self.offset
    }

    /// The shares of the mixture's upstream classes (empty without one), for
    /// diagnostics.
    pub fn class_shares(&self) -> Vec<f64> {
        self.mixture.as_ref().map_or_else(Vec::new, |m| m.classes.iter().map(|(lw, _)| lw.exp()).collect())
    }

    /// The uncentred weight of a window, for a mixture model.
    fn window_weight(&self, x: &Window) -> f64 {
        let m = self.mixture.as_ref().expect("a mixture model");
        if let (Some(t), [(lw0, _), (lw1, _)]) = (&m.two_class, &m.classes[..]) {
            return t.score_one(*lw0, *lw1, x);
        }
        let l: Vec<f64> = m.classes.iter().map(|(lw, lp)| lw + log_lik(lp, x, 0..UP)).collect();
        let up = log_sum_exp(l.iter().copied()) - log_lik(&m.other, x, 0..UP);
        up + log_lik(&self.w, x, UP..LEN)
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
                // The candidates not chosen: only `c`, downstream; none
                // upstream, so that half of Q is uniform.
                let other = base(seq[slot(c, k, seq.len()).unwrap()]).unwrap();
                let q = 0.5 * 0.25 + 0.5 * (u64::from(b == other) as f64 + 1.0) / 5.0;
                total += ((u64::from(b == chosen) as f64 + 1.0) / 5.0).ln() - q.ln();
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
        // A mixture of one class is the plain model.
        assert_eq!(counts.mixture_centred_on(&other, 1), mc);
        assert!(mc.class_shares().is_empty());
    }

    #[test]
    fn upstream_and_downstream_rivals_weigh_the_same() {
        // One slot: a single upstream rival with A, nine downstream ones with
        // C. Pooled, A would have Q = 2/14; balanced, each side is half.
        let up = [[1, 0, 0, 0]];
        let down = [[0, 9, 0, 0]];
        let q = other_probs(&up, &down)[0];
        assert!((q[0] - (0.5 * 2.0 / 5.0 + 0.5 * 1.0 / 13.0)).abs() < 1e-12);
        assert!((q[1] - (0.5 * 1.0 / 5.0 + 0.5 * 10.0 / 13.0)).abs() < 1e-12);
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // No rivals at all: uniform.
        assert_eq!(other_probs(&[[0; 4]], &[[0; 4]])[0], [0.25; 4]);
    }

    /// Training starts in random sequence, half of them with `motifs[0]` at
    /// `at[0]` bases before the start codon, half with `motifs[1]` at `at[1]`;
    /// each gene's ORF has a second start, in random sequence, not chosen.
    /// Returns the sequence and the counts.
    fn two_classes(motifs: [&[u8]; 2], at: [usize; 2]) -> (Vec<u8>, ContextCounts) {
        let mut state = 11u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            b"ACGT"[((state >> 33) % 4) as usize]
        };
        let mut seq = Vec::new();
        let mut counts = ContextCounts::new();
        for i in 0..400 {
            let begin = seq.len();
            seq.extend((0..UP).map(|_| rnd()));
            let (m, a) = (motifs[i % 2], at[i % 2]);
            let chosen = seq.len();
            seq[chosen - a..chosen - a + m.len()].copy_from_slice(m);
            seq.extend_from_slice(b"ATG");
            seq.extend((0..DOWN + UP).map(|_| rnd()));
            let second = seq.len();
            seq.extend_from_slice(b"ATG");
            seq.extend((0..DOWN).map(|_| rnd()));
            let orf = Orf {
                strand: Strand::Forward,
                begin,
                end: seq.len(),
                open_5p: false,
                open_3p: false,
                starts: vec![Start { pos: chosen, codon: Atg }, Start { pos: second, codon: Atg }],
            };
            counts.add(&seq, &orf, Some(chosen), 0);
        }
        (seq, counts)
    }

    #[test]
    fn mixture_finds_two_classes() {
        let (_, counts) = two_classes([b"AGGAGG", b"TTTTTT"], [14, 28]);
        let plain = counts.model();
        let mix = counts.mixture_centred_on(&counts, 2);
        let shares = mix.class_shares();
        assert_eq!(shares.len(), 2);
        assert!(shares.iter().all(|&s| (s - 0.5).abs() < 0.1), "{shares:?}");
        // Probe windows: each motif alone in otherwise poly-C sequence (C is
        // as common as any base in the training windows), and neither.
        let probe = |motif: Option<(&[u8], usize)>| {
            let mut s = vec![b'C'; UP];
            if let Some((m, a)) = motif {
                s[UP - a..UP - a + m.len()].copy_from_slice(m);
            }
            s.extend_from_slice(b"ATG");
            s.extend(std::iter::repeat_n(b'C', DOWN));
            s
        };
        let sd = probe(Some((b"AGGAGG", 14)));
        let box_ = probe(Some((b"TTTTTT", 28)));
        let none = probe(None);
        // Both models prefer either motif to none, but the plain one counts
        // each motif at half strength (it is in half the genes), the mixture
        // at full strength, within its class.
        for s in [&sd, &box_] {
            let gain_plain = plain.weight(s, UP) - plain.weight(&none, UP);
            let gain_mix = mix.weight(s, UP) - mix.weight(&none, UP);
            assert!(gain_plain > 0.0 && gain_mix > gain_plain + 2.0, "{gain_plain} {gain_mix}");
        }
        // Centred: the training starts average zero.
        let mean = counts.windows.iter().map(|x| mix.window_weight(x)).sum::<f64>() / counts.windows.len() as f64;
        assert!((mean - mix.offset).abs() < 1e-9);
    }

    #[test]
    fn exp_of_zero_is_one() {
        assert_eq!(0.0f64.exp().to_bits(), 1.0f64.to_bits());
        assert_eq!((-0.0f64).exp().to_bits(), 1.0f64.to_bits());
        for d in [0.0, -0.0, -1e-300, -0.5, -40.0, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(exp_or_one(d).to_bits(), d.exp().to_bits(), "{d}");
        }
    }

    /// The encoded-sequence paths (counting and weights) give exactly what
    /// the direct ones do, also at the sequence edges and around ambiguous
    /// bases, and the two-class fast path exactly the general formula.
    #[test]
    fn encoded_paths_match_direct_ones() {
        let mut state = 11u64;
        let mut seq: Vec<u8> = (0..3000)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"ACGTACGTACGTACGTN"[((state >> 33) % 17) as usize]
            })
            .collect();
        seq[1500..1510].fill(b'N');
        let code = crate::code::GeneticCode::new(11).unwrap();
        let enc = crate::code::Encoded::new(&seq);
        let (mut direct, mut encoded) = (ContextCounts::new(), ContextCounts::new());
        for o in crate::orfs::orfs_on_strand(&seq, crate::orfs::Strand::Forward, &code, 0) {
            for s in o.starts.iter().step_by(3) {
                direct.add(&seq, &o, Some(s.pos), 0);
                encoded.add_encoded(&enc.bases, &o, Some(s.pos), 0);
            }
        }
        assert!(direct.n_chosen > 50);
        assert_eq!((&direct.chosen, &direct.upstream, &direct.downstream), (&encoded.chosen, &encoded.upstream, &encoded.downstream));
        assert_eq!(direct.windows, encoded.windows);
        // Counting from precomputed windows, as predict does.
        let mut from_windows = ContextCounts::new();
        for o in crate::orfs::orfs_on_strand(&seq, crate::orfs::Strand::Forward, &code, 0) {
            let windows: Vec<Window> = o.starts.iter().map(|s| window_encoded(&enc.bases, s.pos)).collect();
            for j in (0..o.starts.len()).step_by(3) {
                from_windows.add_windows(&windows, j);
            }
        }
        assert_eq!((&direct.chosen, &direct.upstream, &direct.downstream), (&from_windows.chosen, &from_windows.upstream, &from_windows.downstream));
        assert_eq!(direct.windows, from_windows.windows);
        let all: Vec<Window> = (0..seq.len() - 2).map(|pos| window_encoded(&enc.bases, pos)).collect();
        for model in [ContextModel::flat(), direct.model(), direct.mixture_centred_on(&direct, 2), direct.mixture_centred_on(&direct, 3)] {
            let mut batched = Vec::new();
            model.window_weights(&all, &mut batched);
            assert_eq!(batched.len(), all.len());
            for (pos, b) in batched.iter().enumerate() {
                assert_eq!(b.to_bits(), model.weight_direct(&seq, pos).to_bits(), "{pos}");
                let w = model.weight_direct(&seq, pos);
                assert_eq!(model.weight(&seq, pos).to_bits(), w.to_bits(), "{pos}");
                assert_eq!(model.weight_encoded(&enc.bases, pos).to_bits(), w.to_bits(), "{pos}");
                if let Some(m) = &model.mixture {
                    let x = window_array(&seq, pos);
                    let general = log_sum_exp(m.classes.iter().map(|(lw, lp)| lw + log_lik(lp, &x, 0..UP)))
                        - log_lik(&m.other, &x, 0..UP)
                        + log_lik(&model.w, &x, UP..LEN);
                    assert!((model.window_weight(&x) - general).abs() < 1e-8, "{pos}: {} vs {general}", model.window_weight(&x));
                }
            }
        }
    }

    #[test]
    fn adapt_with_map_em_shifts_class_shares() {
        // Prior favors class 0 (80% share, A-rich) over class 1 (20% share, G-rich);
        // observed contig has 120 windows all from class 1 (G-rich). MAP-EM must
        // shift class 1 above class 0 cleanly without drifting outside [0, N].
        let mut s0 = vec![[1.0; 4]; UP];
        let mut s1 = vec![[1.0; 4]; UP];
        for p in 18..25 {
            s0[p] = [16.0, 1.0, 1.0, 1.0];
            s1[p] = [1.0, 1.0, 16.0, 1.0];
        }
        let prior = ContextStats {
            chosen: vec![[5; 4]; LEN],
            upstream: vec![[5; 4]; LEN],
            downstream: vec![[5; 4]; LEN],
            n_chosen: 20,
            classes: vec![(16.0, s0), (4.0, s1)],
            offset: 0.0,
        };
        let mut obs = ContextCounts::new();
        let mut win = [1u8; LEN]; // C everywhere except G motif in 18..25
        win[18..25].fill(2); // G
        for _ in 0..120 {
            obs.add_windows(&[win], 0);
        }
        let adapted = prior.adapt_with(&obs);
        let (sh0, sh1) = (adapted.classes[0].0, adapted.classes[1].0);
        assert!(sh1 > sh0 * 5.0, "expected class 1 to dominate after MAP-EM: {sh0} vs {sh1}");
        assert!(((sh0 + sh1) - 140.0).abs() < 1e-6, "total weight conserved: {}", sh0 + sh1);
    }
}
