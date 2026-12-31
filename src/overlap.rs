//! The distribution of overlap lengths between consecutive genes, learned per
//! genome, with no limit on the length and no bins.
//!
//! Overlaps have sharp structure at short lengths (on the benchmark genomes'
//! reference annotations, half of all tandem overlaps are the 4 bp `ATGA`
//! overlap of translational coupling and a sixth the 1 bp `TAATG` one; tandem
//! overlaps of a multiple of 3 are nearly impossible, as the upstream gene's
//! stop would be in the downstream gene's frame) and a long, sparse tail
//! (overlaps of 60–450 bp are about 1% of tandem and 4% of tail-to-tail
//! overlaps). So the distribution is two parts:
//!
//! - the counts of each length, which capture the structure where there are
//!   data;
//! - a smooth shape `G`, a mixture of two geometric distributions (short
//!   coupling overlaps and longer ones), which spreads probability to the
//!   lengths with few or no counts, the tail beyond the longest one seen
//!   included.
//!
//! Combined as `P(o) = (n_o − 1 + c·G(o)) / (V − 1 + c)` (V the overlaps
//! counted; `n_o − 1` not below 0): the counts shrunk towards `G`, by an
//! amount `c` chosen to maximize the leave-one-out likelihood of the
//! counts, so the data decide how much to trust each length's own count.
//!
//! Leave-one-out in the probability itself too, not only in choosing `c`:
//! the counts come from the previous round of self-training, and the next
//! round re-scores mostly the same pairs, so with `n_o` a pair would count
//! as evidence for itself. Any overlap called once, however long, would get
//! about `1 / V`, the call would keep it, and long junk overlaps (a gene's
//! shadow ORF on the other strand, sticking out of it by a few bases) would
//! sustain themselves round after round. With `n_o − 1`, a length seen once
//! is scored by the shape alone, while the sharp structure, seen many
//! times, is barely changed. (So the probabilities sum to a little less
//! than 1: short by about the number of distinct lengths seen, over V.)
//!
//! The counts may come from a call made under a hard limit `L` on overlaps
//! (self-training's first round, the training wheels): then no overlap
//! longer than `L` could be seen. `G` is then fitted as truncated at `L`,
//! the counts describe only the lengths up to `L`, and the lengths beyond
//! take `G`'s own probability.

use crate::coding::{log_sum_exp2, sigmoid_fast};

/// A mixture of geometric distributions on lengths ≥ 1: component `k` has
/// weight `pi[k]` and `P(o) = (1 − s) s^(o − 1)`, with mean `1 / (1 − s)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometrics {
    pub pi: [f64; 2],
    pub s: [f64; 2],
}

impl Geometrics {
    /// `ln P(o)`, for `o ≥ 1`.
    pub fn ln_p(&self, o: usize) -> f64 {
        assert!(o >= 1);
        let om1 = (o - 1) as f64;
        let a = self.pi[0].ln() + (1.0 - self.s[0]).ln() + om1 * self.s[0].ln();
        let b = self.pi[1].ln() + (1.0 - self.s[1]).ln() + om1 * self.s[1].ln();
        log_sum_exp2(a, b)
    }

    #[inline]
    fn ln_params(&self) -> (f64, f64, f64, f64) {
        (
            self.pi[0].ln() + (1.0 - self.s[0]).ln(),
            self.pi[1].ln() + (1.0 - self.s[1]).ln(),
            self.s[0].ln(),
            self.s[1].ln(),
        )
    }

    /// `P(o ≤ limit)`, or 1 without a limit.
    pub fn mass_up_to(&self, limit: Option<usize>) -> f64 {
        limit.map_or(1.0, |l| (0..2).map(|k| self.pi[k] * (1.0 - self.s[k].powi(l as i32))).sum())
    }

    /// Maximum-likelihood fit to a weighted histogram (`hist[o - 1]` the
    /// weight of length `o`), by EM, the lengths seen only up to `limit` if
    /// one is given (the expected unseen lengths of each component are
    /// filled in by the E step). At least one positive weight is needed.
    pub fn fit(hist: &[f64], limit: Option<usize>) -> Self {
        Self::fit_with_init(hist, limit, None)
    }

    /// As [`Self::fit`], optionally warm-starting EM from an existing
    /// [`Geometrics`] estimate (e.g. a prior model's shape during MAP
    /// adaptation, converging in a few iterations instead of hundreds).
    pub(crate) fn fit_with_init(hist: &[f64], limit: Option<usize>, init: Option<Geometrics>) -> Self {
        Self::fit_with_init_inner(hist, limit, init, false).0
    }

    /// As [`Self::fit_with_init`], accelerating untruncated fits with
    /// Varadhan–Roland SQUAREM (S3), domain checks, and a monotone
    /// log-likelihood safeguard. Truncated fits (`limit.is_some()`) stay on
    /// plain EM so whole-genome and truncated callers preserve existing
    /// behavior.
    pub(crate) fn fit_with_init_squarem(hist: &[f64], limit: Option<usize>, init: Option<Geometrics>) -> Self {
        Self::fit_with_init_inner(hist, limit, init, limit.is_none()).0
    }

    /// Fit by EM, returning `(model, em_steps)`. When `use_squarem` is true,
    /// accelerates slow linear tails with Varadhan–Roland SQUAREM (S3;
    /// *Scand. J. Stat.* 35(2): 335–353, 2008), falling back to the plain
    /// second EM iterate whenever extrapolation leaves the valid domain or
    /// decreases the log-likelihood beyond numerical tolerance.
    fn fit_with_init_inner(
        hist: &[f64],
        limit: Option<usize>,
        init: Option<Geometrics>,
        use_squarem: bool,
    ) -> (Self, usize) {
        const MAX_EM_STEPS: usize = 1000;
        const TOL: f64 = 1e-10;
        const MIN_PI: f64 = 1e-12;
        // Match `s_of(1.0 + 1e-6)` exactly in IEEE 754 arithmetic (differs by
        // ~6e-17 from `1e-6 / (1.0 + 1e-6)`).
        let min_s = 1.0 - 1.0 / (1.0 + 1e-6);

        let nz: Vec<(f64, f64)> = hist
            .iter()
            .enumerate()
            .filter_map(|(i, &h)| (h > 0.0).then_some(((i + 1) as f64, h)))
            .collect();
        let total: f64 = nz.iter().map(|&(_, h)| h).sum();
        assert!(total > 0.0, "no overlaps to fit");
        let s_of = |m: f64| 1.0 - 1.0 / m.max(1.0 + 1e-6);
        let param_change = |a: &Geometrics, b: &Geometrics| {
            (0..2).map(|k| (b.pi[k] - a.pi[k]).abs() + (b.s[k] - a.s[k]).abs()).fold(0.0, f64::max)
        };
        let em_step = |g: &Geometrics| -> Geometrics {
            let z = [0, 1].map(|k| limit.map_or(1.0, |l| 1.0 - g.s[k].powi(l as i32)));
            // Hoist loop-invariant logs out of the histogram scan.
            let (ln_c0, ln_c1, ln_s0, ln_s1) = g.ln_params();
            let d_c = ln_c1 - ln_c0;
            let d_s = ln_s1 - ln_s0;
            let finite = d_c.is_finite() && d_s.is_finite();
            // Responsibilities of each component for the seen lengths.
            let mut w0 = 0.0;
            let mut w1 = 0.0;
            let mut wo0 = 0.0;
            let mut wo1 = 0.0;
            if finite {
                for &(o, h) in &nz {
                    let r0 = sigmoid_fast(-(d_c + (o - 1.0) * d_s));
                    let hr0 = h * r0;
                    let hr1 = h - hr0;
                    w0 += hr0;
                    w1 += hr1;
                    wo0 += hr0 * o;
                    wo1 += hr1 * o;
                }
            }
            let mut w = [w0, w1];
            let mut wo = [wo0, wo1];
            // The unseen lengths (> limit): per seen one, component k has
            // pi_k (1 − z_k) / Σ pi_j z_j of them, of mean limit + 1 / (1 − s_k)
            // (geometric: no memory).
            if let Some(l) = limit {
                let seen: f64 = (0..2).map(|k| g.pi[k] * z[k]).sum();
                for k in 0..2 {
                    let n = total * g.pi[k] * (1.0 - z[k]) / seen;
                    w[k] += n;
                    wo[k] += n * (l as f64 + 1.0 / (1.0 - g.s[k]));
                }
            }
            let all = w[0] + w[1];
            Geometrics {
                pi: [0, 1].map(|k| (w[k] / all).max(MIN_PI)),
                s: [0, 1].map(|k| if w[k] > 0.0 { s_of(wo[k] / w[k]) } else { g.s[k] }),
            }
        };

        let mut g = match init {
            Some(g0) => g0,
            None => {
                let mean = nz.iter().map(|&(o, h)| o * h).sum::<f64>() / total;
                // Start from one short and one long component around the mean.
                Geometrics { pi: [0.5, 0.5], s: [s_of(0.5 * mean), s_of(2.0 * mean)] }
            }
        };
        let mut steps = 0usize;
        if !use_squarem {
            for _ in 0..MAX_EM_STEPS {
                let next = em_step(&g);
                steps += 1;
                let change = param_change(&g, &next);
                g = next;
                if change < TOL {
                    break;
                }
            }
        } else {
            let log_lik = |m: &Geometrics| -> f64 {
                let psum = m.pi[0] + m.pi[1];
                let (ln_c0, ln_c1, ln_s0, ln_s1) = m.ln_params();
                let mut ll = 0.0;
                for &(o, h) in &nz {
                    let om1 = o - 1.0;
                    ll += h * log_sum_exp2(ln_c0 + om1 * ln_s0, ln_c1 + om1 * ln_s1);
                }
                ll -= total * psum.ln();
                if let Some(l) = limit {
                    let z: f64 = (0..2).map(|k| (m.pi[k] / psum) * (1.0 - m.s[k].powi(l as i32))).sum();
                    ll -= total * z.ln();
                }
                ll
            };
            let valid_domain = |m: &Geometrics| -> bool {
                let ok = m.pi[0].is_finite()
                    && m.pi[1].is_finite()
                    && m.s[0].is_finite()
                    && m.s[1].is_finite()
                    && m.pi[0] >= MIN_PI
                    && m.pi[1] >= MIN_PI
                    && m.s[0] >= min_s
                    && m.s[1] >= min_s
                    && m.s[0] < 1.0
                    && m.s[1] < 1.0;
                if !ok {
                    return false;
                }
                if let Some(l) = limit {
                    let seen: f64 = (0..2).map(|k| m.pi[k] * (1.0 - m.s[k].powi(l as i32))).sum();
                    seen.is_finite() && seen > 0.0
                } else {
                    true
                }
            };
            // Tight numerical tolerance for `sigmoid_fast` rounding noise
            // while rejecting any genuine objective decrease.
            let ll_tol = 1e-9 * total.max(1.0);
            let mut g_ll: Option<f64> = None;
            while steps < MAX_EM_STEPS {
                let g1 = em_step(&g);
                steps += 1;
                if param_change(&g, &g1) < TOL || steps >= MAX_EM_STEPS {
                    g = g1;
                    break;
                }
                let g2 = em_step(&g1);
                steps += 1;
                if param_change(&g1, &g2) < TOL {
                    g = g2;
                    break;
                }
                // Varadhan–Roland SQUAREM (S3) on (pi0, s0, s1) with pi1 = 1 - pi0.
                let r = [g1.pi[0] - g.pi[0], g1.s[0] - g.s[0], g1.s[1] - g.s[1]];
                let v = [
                    (g2.pi[0] - g1.pi[0]) - r[0],
                    (g2.s[0] - g1.s[0]) - r[1],
                    (g2.s[1] - g1.s[1]) - r[2],
                ];
                let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                if steps < MAX_EM_STEPS && v2 > 0.0 && r2 > 0.0 && r2.is_finite() && v2.is_finite() {
                    let alpha = -(r2 / v2).sqrt().max(1.0);
                    let a2 = alpha * alpha;
                    let pi0 = g.pi[0] - 2.0 * alpha * r[0] + a2 * v[0];
                    let g_ext = Geometrics {
                        pi: [pi0, 1.0 - pi0],
                        s: [
                            g.s[0] - 2.0 * alpha * r[1] + a2 * v[1],
                            g.s[1] - 2.0 * alpha * r[2] + a2 * v[2],
                        ],
                    };
                    if valid_domain(&g_ext) {
                        let g_new = em_step(&g_ext);
                        steps += 1;
                        let ll_0 = *g_ll.get_or_insert_with(|| log_lik(&g));
                        let ll_new = log_lik(&g_new);
                        if valid_domain(&g_new) && ll_0.is_finite() && ll_new.is_finite() && ll_new >= ll_0 - ll_tol {
                            g = g_new;
                            g_ll = Some(ll_new);
                            if param_change(&g_ext, &g) < TOL {
                                break;
                            }
                            continue;
                        }
                    }
                }
                // Fallback to the already-computed second plain EM iterate.
                g = g2;
                g_ll = None;
            }
        }
        // Short component first, so the fit does not depend on the start.
        if g.s[0] > g.s[1] {
            g.pi.swap(0, 1);
            g.s.swap(0, 1);
        }
        (g, steps)
    }
}

/// A learned overlap-length distribution ([module docs](self)).
#[derive(Clone, Debug, PartialEq)]
pub struct OverlapDist {
    /// Counts per length (`counts[o - 1]`).
    counts: Vec<f64>,
    /// Their sum, V.
    total: f64,
    /// The smooth shape.
    pub shape: Geometrics,
    /// The shrinkage towards it.
    pub concentration: f64,
    /// The hard limit the counts were made under, if any.
    limit: Option<usize>,
    /// `P(o ≤ limit)` under `shape` (1 without a limit).
    seen_mass: f64,
}

impl OverlapDist {
    /// Fit to `counts` (`counts[o - 1]`: how many overlaps of length `o`),
    /// with the smooth `shape` given (it may be fitted to more data than the
    /// counts, e.g. to the overlaps of all arrangements, so that a few
    /// counts, or none, still give a sound tail). `limit`: the hard limit
    /// on overlaps under which the counts were made, if any.
    pub fn fit(counts: &[f64], shape: Geometrics, limit: Option<usize>) -> Self {
        let total: f64 = counts.iter().sum();
        let seen_mass = shape.mass_up_to(limit);
        let concentration = best_concentration(counts, total, &shape, seen_mass);
        OverlapDist { counts: counts.to_vec(), total, shape, concentration, limit, seen_mass }
    }

    /// `ln P(o)`, for `o ≥ 1`, leaving one count out ([module docs](self)).
    pub fn ln_p(&self, o: usize) -> f64 {
        let g = self.shape.ln_p(o);
        if self.limit.is_some_and(|l| o > l) {
            return g;
        }
        let n = (self.counts.get(o - 1).copied().unwrap_or(0.0) - 1.0).max(0.0);
        let c = self.concentration;
        // Within the seen range, the counts describe P(o | o ≤ limit).
        // Evaluate `ln(n + c * exp(g) / seen_mass)` in log space so long tails
        // cannot underflow `exp(g)` to 0 and produce `-inf`.
        let ln_seen = self.seen_mass.ln();
        let ln_cg = c.ln() + g - ln_seen;
        let ln_num = if n > 0.0 { log_sum_exp2(n.ln(), ln_cg) } else { ln_cg };
        ln_seen + ln_num - ((self.total - 1.0).max(0.0) + c).ln()
    }

    /// Precomputed `(a0, a1, ln_s0, ln_s1)` for fast tail evaluation
    /// `offset + ln_p(o) = log_sum_exp2(a0 + (o-1)*ln_s0, a1 + (o-1)*ln_s1)`
    /// valid for every `o > max(counts.len(), limit.unwrap_or(0))`.
    pub(crate) fn tail_params(&self, offset: f64) -> (f64, f64, f64, f64) {
        let (ln_c0, ln_c1, ln_s0, ln_s1) = self.shape.ln_params();
        let extra = if self.limit.is_some() {
            0.0
        } else {
            self.concentration.ln() - ((self.total - 1.0).max(0.0) + self.concentration).ln()
        };
        let shift = offset + extra;
        (ln_c0 + shift, ln_c1 + shift, ln_s0, ln_s1)
    }

    /// Tabulate `offset + ln_p(o)` for `o = 1..=len` in one pass, hoisting all
    /// loop-invariant logarithms out of the loop.
    pub(crate) fn tabulate(&self, len: usize, offset: f64) -> Vec<f64> {
        let (ln_c0, ln_c1, ln_s0, ln_s1) = self.shape.ln_params();
        let ln_seen = self.seen_mass.ln();
        let ln_c = self.concentration.ln();
        let ln_den = ((self.total - 1.0).max(0.0) + self.concentration).ln();
        let tail_shift = offset + ln_c - ln_den;
        let seen_shift = offset + ln_seen - ln_den;
        let lim = self.limit.unwrap_or(usize::MAX);
        let mut out = Vec::with_capacity(len);
        for o in 1..=len {
            let om1 = (o - 1) as f64;
            let g = log_sum_exp2(ln_c0 + om1 * ln_s0, ln_c1 + om1 * ln_s1);
            if o > lim {
                out.push(offset + g);
            } else {
                let n = (self.counts.get(o - 1).copied().unwrap_or(0.0) - 1.0).max(0.0);
                if n > 0.0 {
                    let ln_cg = ln_c + g - ln_seen;
                    out.push(seen_shift + log_sum_exp2(n.ln(), ln_cg));
                } else {
                    out.push(tail_shift + g);
                }
            }
        }
        out
    }

    /// `P(o ≤ limit)` under the shape: the share of overlaps the counts
    /// could see (1 without a limit).
    pub fn seen_mass(&self) -> f64 {
        self.seen_mass
    }

    /// The longest length with a count.
    pub fn longest_counted(&self) -> usize {
        self.counts.iter().rposition(|&n| n > 0.0).map_or(0, |i| i + 1)
    }
}

/// The concentration `c` that maximizes the leave-one-out log-likelihood of
/// the counts under `(n_o + c·g(o)) / (V + c)`, `g` the shape conditioned on
/// the seen range: `Σ_o n_o ln((n_o − 1 + c·g(o)) / (V − 1 + c))`. Searched
/// on a fine grid in `ln c`; with fewer than two counts, the largest value
/// (the shape alone).
fn best_concentration(counts: &[f64], total: f64, shape: &Geometrics, seen_mass: f64) -> f64 {
    if total < 2.0 {
        return (200.0f64 * 0.1).exp();
    }
    let ln_seen = seen_mass.ln();
    let (ln_c0, ln_c1, ln_s0, ln_s1) = shape.ln_params();
    // Bins with 0 < n <= 1 have (n - 1).max(0) == 0, so their term reduces to
    // n * (ln_c + ln_g - ln_den). Fold them into scalar `tail_n` and drop the
    // c-independent sum(n * ln_g) constant; hoist -total * ln_den outside the loop.
    let mut g = Vec::new();
    let mut tail_n = 0.0;
    for (i, &n) in counts.iter().enumerate() {
        if n <= 0.0 {
            continue;
        }
        if n > 1.0 {
            let ln_n_loo = (n - 1.0).ln();
            let om1 = i as f64;
            let ln_p = log_sum_exp2(ln_c0 + om1 * ln_s0, ln_c1 + om1 * ln_s1);
            g.push((n, ln_n_loo, ln_p - ln_seen));
        } else {
            tail_n += n;
        }
    }
    let total_m1 = (total - 1.0).max(0.0);
    let mut best = (f64::NEG_INFINITY, (200.0f64 * 0.1).exp());
    for i in -40..=200 {
        let ln_c = i as f64 * 0.1;
        let c = ln_c.exp();
        let ln_den = (total_m1 + c).ln();
        let mut v = tail_n * ln_c - total * ln_den;
        for &(n, ln_n_loo, ln_g) in &g {
            let ln_cg = ln_c + ln_g;
            let ln_num = log_sum_exp2(ln_n_loo, ln_cg);
            v += n * ln_num;
        }
        if v > best.0 {
            best = (v, c);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        /// Geometric on lengths ≥ 1 with mean `m`.
        fn geometric(&mut self, m: f64) -> usize {
            let s = 1.0 - 1.0 / m;
            1 + (self.uniform().ln() / s.ln()).floor() as usize
        }
    }

    fn histogram(xs: &[usize]) -> Vec<f64> {
        let mut h = vec![0.0; xs.iter().copied().max().unwrap_or(0)];
        for &x in xs {
            h[x - 1] += 1.0;
        }
        h
    }

    fn sample(rng: &mut Rng, n: usize) -> Vec<usize> {
        (0..n).map(|_| if rng.uniform() < 0.7 { rng.geometric(3.0) } else { rng.geometric(40.0) }).collect()
    }

    #[test]
    fn fits_a_two_geometric_mixture() {
        let mut rng = Rng(3);
        let g = Geometrics::fit(&histogram(&sample(&mut rng, 50_000)), None);
        let mean = |k: usize| 1.0 / (1.0 - g.s[k]);
        assert!((g.pi[0] - 0.7).abs() < 0.03, "{g:?}");
        assert!((mean(0) - 3.0).abs() < 0.3 && (mean(1) - 40.0).abs() < 3.0, "{g:?}");
        let total: f64 = (1..5000).map(|o| g.ln_p(o).exp()).sum();
        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
    fn truncated_fit_recovers_the_tail() {
        // Only lengths ≤ 60 seen: the plain fit underestimates the long
        // component, the truncated one does not.
        let mut rng = Rng(5);
        let seen: Vec<usize> = sample(&mut rng, 100_000).into_iter().filter(|&o| o <= 60).collect();
        let h = histogram(&seen);
        let plain = Geometrics::fit(&h, None);
        let fixed = Geometrics::fit(&h, Some(60));
        let long = |g: &Geometrics| 1.0 / (1.0 - g.s[1]);
        assert!((long(&fixed) - 40.0).abs() < 4.0, "{fixed:?}");
        assert!(long(&plain) < 30.0, "{plain:?}");
        // So it gives the right mass beyond the limit (true: 0.3 · (39/40)^60).
        let beyond = 1.0 - fixed.mass_up_to(Some(60));
        let truth = 0.3 * (39.0f64 / 40.0).powi(60);
        assert!((beyond - truth).abs() < 0.2 * truth, "{beyond} vs {truth}");
    }

    #[test]
    fn counts_keep_their_structure_and_the_tail_is_smooth() {
        // Mostly 4 and 1 (coupling), the rest geometric: the spikes keep
        // their counts' probability, an unseen long length gets the shape's.
        let mut rng = Rng(7);
        let xs: Vec<usize> = (0..5000)
            .map(|_| match rng.uniform() {
                u if u < 0.5 => 4,
                u if u < 0.65 => 1,
                _ => 1 + rng.geometric(20.0),
            })
            .collect();
        let h = histogram(&xs);
        let d = OverlapDist::fit(&h, Geometrics::fit(&h, None), None);
        let p4 = xs.iter().filter(|&&o| o == 4).count() as f64 / xs.len() as f64;
        assert!((d.ln_p(4).exp() - p4).abs() < 0.03, "{} vs {p4}", d.ln_p(4).exp());
        assert!(d.ln_p(4) > d.ln_p(5) + 2.0);
        let far = d.longest_counted() + 50;
        assert!(d.ln_p(far).is_finite() && d.ln_p(far) < d.ln_p(far - 50));
        // Short of 1 by about the distinct lengths seen, over V.
        let total: f64 = (1..20_000).map(|o| d.ln_p(o).exp()).sum();
        let distinct = h.iter().filter(|&&n| n > 0.0).count() as f64 / xs.len() as f64;
        assert!(total <= 1.0 + 1e-9 && total > 1.0 - 1.5 * distinct, "{total} {distinct}");
    }

    #[test]
    fn limited_counts_sum_to_one_with_the_tail() {
        let mut rng = Rng(11);
        let seen: Vec<usize> = sample(&mut rng, 3000).into_iter().filter(|&o| o <= 60).collect();
        let h = histogram(&seen);
        let d = OverlapDist::fit(&h, Geometrics::fit(&h, Some(60)), Some(60));
        let total: f64 = (1..20_000).map(|o| d.ln_p(o).exp()).sum();
        assert!(total <= 1.0 + 1e-9 && total > 0.98, "{total}");
        assert!(d.ln_p(61).exp() > 0.0);
    }

    #[test]
    fn no_counts_give_the_prior_shape() {
        let mut rng = Rng(13);
        let prior = histogram(&sample(&mut rng, 5000));
        let g = Geometrics::fit(&prior, None);
        let d = OverlapDist::fit(&[], g.clone(), None);
        for o in [1, 4, 30, 200] {
            assert!((d.ln_p(o) - g.ln_p(o)).abs() < 1e-6, "{o}");
        }
    }

    #[test]
    fn a_length_seen_once_does_not_support_itself() {
        // Coupling overlaps, short and longer ones, and one very long one:
        // the long one scores as if unseen, i.e. by the shape alone.
        let mut rng = Rng(19);
        let mut xs: Vec<usize> = (0..3000).map(|_| if rng.uniform() < 0.5 { 4 } else { sample(&mut rng, 1)[0] }).collect();
        xs.retain(|&o| o < 300);
        let unseen = OverlapDist::fit(&histogram(&xs), Geometrics::fit(&histogram(&xs), None), None);
        xs.push(800);
        let h = histogram(&xs);
        let seen = OverlapDist::fit(&h, Geometrics::fit(&h, None), None);
        assert!((seen.ln_p(800) - unseen.ln_p(800)).abs() < 1.0, "{} {}", seen.ln_p(800), unseen.ln_p(800));
        assert!(seen.ln_p(800) < seen.ln_p(100) - 10.0);
        // A spike is still its counts' share.
        assert!((seen.ln_p(4).exp() - 0.5).abs() < 0.05);
    }

    #[test]
    fn the_data_choose_the_shrinkage() {
        // Counts from the shape itself: nothing to gain from them, so the
        // shape dominates. Spiky counts: the counts dominate.
        let mut rng = Rng(17);
        let fit = |h: Vec<f64>| OverlapDist::fit(&h, Geometrics::fit(&h, None), None);
        let smooth = fit(histogram(&sample(&mut rng, 5000)));
        assert!(smooth.concentration > 5000.0, "{}", smooth.concentration);
        let spiky: Vec<usize> = (0..5000).map(|_| if rng.uniform() < 0.5 { 4 } else { rng.geometric(20.0) }).collect();
        let spiky = fit(histogram(&spiky));
        assert!(spiky.concentration < 5000.0, "{}", spiky.concentration);
    }

    #[test]
    fn fractional_scaled_counts_and_long_tails_stay_finite() {
        // Scaled counts (as produced by model pooling / MAP prior scaling) have
        // fractional entries < 1.0, and very long overlaps can have shape
        // probabilities below f64::MIN_POSITIVE. Both must give finite
        // positive concentration and finite log-probabilities.
        let mut h = vec![0.0; 2500];
        h[0] = 50.0;
        h[3] = 200.0;
        h[196] = 0.45;
        h[2499] = 0.25;
        let shape = Geometrics::fit(&h, None);
        let dist = OverlapDist::fit(&h, shape, None);
        assert!(dist.concentration.is_finite() && dist.concentration > 0.0, "c={}", dist.concentration);
        for o in [1, 4, 197, 2500, 10_000] {
            let lp = dist.ln_p(o);
            assert!(lp.is_finite(), "o={o}: lp={lp}");
        }
    }

    fn best_concentration_naive(counts: &[f64], total: f64, shape: &Geometrics, seen_mass: f64) -> f64 {
        if total < 2.0 {
            return (200.0f64 * 0.1).exp();
        }
        let ln_seen = seen_mass.ln();
        let (ln_c0, ln_c1, ln_s0, ln_s1) = shape.ln_params();
        let g: Vec<(f64, f64, f64)> = counts
            .iter()
            .enumerate()
            .filter(|(_, n)| **n > 0.0)
            .map(|(i, &n)| {
                let n_loo = (n - 1.0).max(0.0);
                let ln_n_loo = if n_loo > 0.0 { n_loo.ln() } else { f64::NEG_INFINITY };
                let om1 = i as f64;
                let ln_p = log_sum_exp2(ln_c0 + om1 * ln_s0, ln_c1 + om1 * ln_s1);
                (n, ln_n_loo, ln_p - ln_seen)
            })
            .collect();
        let total_m1 = (total - 1.0).max(0.0);
        let mut best = (f64::NEG_INFINITY, (200.0f64 * 0.1).exp());
        for i in -40..=200 {
            let ln_c = i as f64 * 0.1;
            let c = ln_c.exp();
            let ln_den = (total_m1 + c).ln();
            let v: f64 = g
                .iter()
                .map(|&(n, ln_n_loo, ln_g)| {
                    let ln_cg = ln_c + ln_g;
                    let ln_num = log_sum_exp2(ln_n_loo, ln_cg);
                    n * (ln_num - ln_den)
                })
                .sum();
            if v > best.0 {
                best = (v, c);
            }
        }
        best.1
    }

    #[test]
    fn best_concentration_matches_naive_grid_search() {
        let shape = Geometrics { pi: [0.7, 0.3], s: [0.75, 0.96] };
        let cases: &[(&str, Vec<f64>, Option<usize>)] = &[
            ("all_le_one_total_ge_two", vec![0.4, 0.6, 1.0, 0.8, 0.25, 0.0, 0.95], None),
            ("all_le_one_truncated", vec![1.0, 1.0, 0.5, 0.5], Some(60)),
            ("boundary_around_one", vec![1.0 - 1e-12, 1.0, 1.0 + 1e-12, 0.0, 1.0 + 1e-6, 1.0 - 1e-6], None),
            ("mixed_fractional_and_integer", vec![0.25, 0.5, 0.0, 42.0, 1.0, 1.5, 0.0, 12.75, 0.15, 3.0], None),
            ("mixed_spiky_long_tail", {
                let mut h = vec![0.0; 400];
                h[0] = 15.0;
                h[3] = 80.5;
                h[10] = 1.0;
                h[11] = 1.0 + 1e-12;
                h[12] = 1.0 - 1e-12;
                h[196] = 0.45;
                h[399] = 0.25;
                h
            }, None),
            ("total_below_two", vec![0.6, 0.9], None),
        ];
        for (name, counts, limit) in cases {
            let total: f64 = counts.iter().sum();
            let seen_mass = shape.mass_up_to(*limit);
            let got = best_concentration(counts, total, &shape, seen_mass);
            let expected = best_concentration_naive(counts, total, &shape, seen_mass);
            assert_eq!(got.to_bits(), expected.to_bits(), "{name}: got={got} expected={expected}");
        }
    }

    fn geom_log_lik(hist: &[f64], limit: Option<usize>, g: &Geometrics) -> f64 {
        let psum = g.pi[0] + g.pi[1];
        let (ln_c0, ln_c1, ln_s0, ln_s1) = g.ln_params();
        let mut total = 0.0;
        let mut ll = 0.0;
        for (i, &h) in hist.iter().enumerate() {
            if h > 0.0 {
                let om1 = i as f64;
                total += h;
                ll += h * log_sum_exp2(ln_c0 + om1 * ln_s0, ln_c1 + om1 * ln_s1);
            }
        }
        ll -= total * psum.ln();
        if let Some(l) = limit {
            let z: f64 = (0..2).map(|k| (g.pi[k] / psum) * (1.0 - g.s[k].powi(l as i32))).sum();
            ll -= total * z.ln();
        }
        ll
    }

    fn assert_valid_sorted(g: &Geometrics) {
        let min_s = 1.0 - 1.0 / (1.0 + 1e-6);
        assert!(g.pi[0].is_finite() && g.pi[1].is_finite(), "{g:?}");
        assert!(g.s[0].is_finite() && g.s[1].is_finite(), "{g:?}");
        assert!(g.pi[0] >= 1e-12 && g.pi[1] >= 1e-12, "{g:?}");
        assert!(g.s[0] >= min_s && g.s[0] < 1.0 && g.s[1] >= min_s && g.s[1] < 1.0, "{g:?}");
        assert!(g.s[0] <= g.s[1], "{g:?}");
    }

    #[test]
    fn squarem_matches_plain_em_on_normal_mixture() {
        let mut rng = Rng(23);
        let h = histogram(&sample(&mut rng, 10_000));
        let warm = Geometrics { pi: [0.65, 0.35], s: [0.6, 0.96] };
        for init in [None, Some(warm)] {
            let (plain, plain_steps) = Geometrics::fit_with_init_inner(&h, None, init.clone(), false);
            let (sq, sq_steps) = Geometrics::fit_with_init_inner(&h, None, init, true);
            let pub_sq = Geometrics::fit_with_init_squarem(&h, None, None);
            assert_valid_sorted(&sq);
            assert_valid_sorted(&pub_sq);
            assert!(sq_steps <= 1000 && sq_steps < plain_steps, "sq={sq_steps} plain={plain_steps}");
            let total: f64 = h.iter().sum();
            let ll_plain = geom_log_lik(&h, None, &plain);
            let ll_sq = geom_log_lik(&h, None, &sq);
            assert!(ll_sq >= ll_plain - 1e-9 * total.max(1.0), "ll_sq={ll_sq} ll_plain={ll_plain}");
            for k in 0..2 {
                assert!((sq.pi[k] - plain.pi[k]).abs() < 1e-4, "{sq:?} vs {plain:?}");
                assert!((sq.s[k] - plain.s[k]).abs() < 1e-4, "{sq:?} vs {plain:?}");
            }
        }
    }

    #[test]
    fn squarem_handles_degenerate_components() {
        let single_spike = vec![0.0, 0.0, 0.0, 100.0];
        let two_spikes = vec![50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0];
        let equal_init = Geometrics { pi: [0.5, 0.5], s: [0.5, 0.5] };
        let cases: &[(&str, &[f64], Option<Geometrics>)] = &[
            ("single_spike_cold", &single_spike, None),
            ("single_spike_equal_init", &single_spike, Some(equal_init.clone())),
            ("two_spikes_cold", &two_spikes, None),
            ("two_spikes_equal_init", &two_spikes, Some(equal_init)),
        ];
        for (name, h, init) in cases {
            let (plain, _) = Geometrics::fit_with_init_inner(h, None, init.clone(), false);
            let (sq, sq_steps) = Geometrics::fit_with_init_inner(h, None, init.clone(), true);
            assert_valid_sorted(&sq);
            assert!(sq_steps <= 1000, "{name}: steps={sq_steps}");
            let total: f64 = h.iter().sum();
            let ll_plain = geom_log_lik(h, None, &plain);
            let ll_sq = geom_log_lik(h, None, &sq);
            assert!(
                ll_sq >= ll_plain - 1e-9 * total.max(1.0),
                "{name}: ll_sq={ll_sq} ll_plain={ll_plain}"
            );
        }
    }

    #[test]
    fn squarem_handles_boundary_params_and_fallback() {
        let mut h = vec![0.0; 120];
        h[0] = 200.0;
        h[3] = 50.0;
        h[15] = 8.0;
        h[119] = 1.0;
        let min_s = 1.0 - 1.0 / (1.0 + 1e-6);
        let inits = [
            Geometrics { pi: [1e-12, 1.0 - 1e-12], s: [min_s, 0.99999] },
            Geometrics { pi: [1.0 - 1e-12, 1e-12], s: [0.99999, min_s] },
            Geometrics { pi: [0.5, 0.5], s: [min_s, min_s + 1e-9] },
            Geometrics { pi: [0.999, 0.001], s: [0.99, 0.9995] },
        ];
        let total: f64 = h.iter().sum();
        for init in inits {
            let ll_init = geom_log_lik(&h, None, &init);
            let (plain, _) = Geometrics::fit_with_init_inner(&h, None, Some(init.clone()), false);
            let (sq, sq_steps) = Geometrics::fit_with_init_inner(&h, None, Some(init), true);
            assert_valid_sorted(&sq);
            assert!(sq_steps <= 1000, "steps={sq_steps}");
            let ll_sq = geom_log_lik(&h, None, &sq);
            let ll_plain = geom_log_lik(&h, None, &plain);
            assert!(ll_sq >= ll_init - 1e-9 * total.max(1.0), "ll_sq={ll_sq} ll_init={ll_init}");
            assert!(ll_sq >= ll_plain - 1e-9 * total.max(1.0), "ll_sq={ll_sq} ll_plain={ll_plain}");
        }
    }

    #[test]
    fn squarem_respects_iteration_cap_on_slow_mixture() {
        // Closely spaced means produce a slow linear EM tail that hits the
        // 1,000-step cap under plain EM.
        let mut h = vec![0.0; 200];
        for (i, slot) in h.iter_mut().enumerate() {
            let o = i as f64;
            *slot = 5000.0 * (0.5 * 0.25 * 0.75f64.powf(o) + 0.5 * 0.2 * 0.8f64.powf(o));
        }
        let (plain, plain_steps) = Geometrics::fit_with_init_inner(&h, None, None, false);
        let (sq, sq_steps) = Geometrics::fit_with_init_inner(&h, None, None, true);
        assert_valid_sorted(&sq);
        assert_eq!(plain_steps, 1000);
        assert!(sq_steps <= 1000, "sq={sq_steps}");
        let total: f64 = h.iter().sum();
        let ll_plain = geom_log_lik(&h, None, &plain);
        let ll_sq = geom_log_lik(&h, None, &sq);
        assert!(ll_sq >= ll_plain - 1e-9 * total.max(1.0), "ll_sq={ll_sq} ll_plain={ll_plain}");
    }

    #[test]
    fn squarem_truncated_fit_keeps_plain_em_and_inner_is_safe() {
        let mut rng = Rng(29);
        let seen: Vec<usize> = sample(&mut rng, 50_000).into_iter().filter(|&o| o <= 60).collect();
        let h = histogram(&seen);
        let plain = Geometrics::fit_with_init(&h, Some(60), None);
        let via_squarem = Geometrics::fit_with_init_squarem(&h, Some(60), None);
        for k in 0..2 {
            assert_eq!(via_squarem.pi[k].to_bits(), plain.pi[k].to_bits());
            assert_eq!(via_squarem.s[k].to_bits(), plain.s[k].to_bits());
        }
        // Verify the inner truncated SQUAREM branch directly as well.
        let (inner_sq, inner_steps) = Geometrics::fit_with_init_inner(&h, Some(60), None, true);
        assert_valid_sorted(&inner_sq);
        assert!(inner_steps <= 1000);
        let total: f64 = h.iter().sum();
        let ll_plain = geom_log_lik(&h, Some(60), &plain);
        let ll_sq = geom_log_lik(&h, Some(60), &inner_sq);
        assert!(ll_sq >= ll_plain - 1e-9 * total.max(1.0), "ll_sq={ll_sq} ll_plain={ll_plain}");
    }
}
