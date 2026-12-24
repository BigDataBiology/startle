//! Gene length prior: `ln P(L | gene)`, learned per genome.
//!
//! A candidate gene's [coding score](crate::coding) is a log-likelihood ratio,
//! coding against background, of its codons. The background chain generates
//! stop codons at their genomic rate and the coding chain none, so each sense
//! codon of a candidate already scores about `−ln(1 − P(stop))` more than it
//! would otherwise: the evidence of a long stretch without a stop is in the
//! coding score already. What the ratio lacks is how long genes are: a gene
//! of `L` codons is the coding chain's codons *and* a length drawn from the
//! genes' length distribution, and the background has no length term besides
//! its stops (they already end it). So the term missing from a gene's log
//! odds is `ln P(L | gene)`.
//!
//! Gene lengths in codons are close to log-normal (on the 23 benchmark
//! genomes the standard deviation of `ln L` is 0.64–0.80, the median 240–320
//! codons, with only a slightly heavier tail of short genes), so the
//! distribution is a log-normal, fitted to the complete genes of each
//! self-training round. The density per codon peaks at `exp(μ − σ²)`, about
//! 170 codons, and falls off on both sides: it penalizes short candidates
//! most (about −2 nats at 90 bp), and long ones mildly, but their coding
//! scores dwarf that.
//!
//! The weight is **centred**, like the [start prior](crate::starts): the mean
//! of `ln P(L | gene)` over the training genes is subtracted (for a fitted
//! log-normal, `−μ − ln(σ √(2π)) − ½`), so a typical gene scores zero and the
//! score > 0 threshold keeps its meaning.
//!
//! A partial gene (running off a contig edge) shows only part of its length.
//! For a gene cut at a random point, the visible length `L` has density
//! `P(length ≥ L) / E[length]` (length-biased sampling of the gene that
//! covers the edge, and a uniform cut within it), centred by the same
//! constant. So a short partial gene is not penalized for its length.

/// Fewer complete training genes than this give a flat model.
pub const MIN_GENES: usize = 20;

/// Smallest standard deviation of `ln L` used, against degenerate fits.
const MIN_SIGMA: f64 = 0.1;

/// Sums for fitting a [`LengthModel`]: the log lengths of complete genes.
#[derive(Clone, Debug, Default)]
pub struct LengthCounts {
    n: usize,
    sum: f64,
    sum_sq: f64,
}

impl LengthCounts {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count a complete gene of `codons` codons (without the stop codon).
    /// Empty genes are ignored.
    pub fn add(&mut self, codons: usize) {
        if codons == 0 {
            return;
        }
        let x = (codons as f64).ln();
        self.n += 1;
        self.sum += x;
        self.sum_sq += x * x;
    }

    /// Raw sufficient statistics `(n, sum(ln L), sum((ln L)^2))`.
    pub fn raw(&self) -> (usize, f64, f64) {
        (self.n, self.sum, self.sum_sq)
    }

    /// Construct from raw sufficient statistics (for model import and pooling).
    pub fn from_raw(n: usize, sum: f64, sum_sq: f64) -> Self {
        LengthCounts { n, sum, sum_sq }
    }

    /// Add `other`'s sufficient statistics into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.n += other.n;
        self.sum += other.sum;
        self.sum_sq += other.sum_sq;
    }

    /// Scale sufficient statistics by `factor`.
    pub fn scaled(&self, factor: f64) -> Self {
        LengthCounts { n: (self.n as f64 * factor).round() as usize, sum: self.sum * factor, sum_sq: self.sum_sq * factor }
    }

    /// The fitted, centred model: the maximum-likelihood log-normal, or a
    /// flat model with fewer than [`MIN_GENES`] genes.
    pub fn model(&self) -> LengthModel {
        if self.n < MIN_GENES {
            return LengthModel::flat();
        }
        let n = self.n as f64;
        let mu = self.sum / n;
        let sigma = (self.sum_sq / n - mu * mu).max(0.0).sqrt().max(MIN_SIGMA);
        LengthModel::log_normal(mu, sigma)
    }
}

/// A centred log-normal length prior, or a flat one (all weights zero).
#[derive(Clone, Debug, PartialEq)]
pub struct LengthModel {
    /// Mean and standard deviation of `ln L` (L in codons); None if flat.
    params: Option<(f64, f64)>,
    /// The weights of complete genes, by length in codons, computed ahead
    /// ([`Self::tabulate`]): [`Self::weight`]'s and
    /// [`Self::uncentred_weight`]'s.
    table: Vec<(f64, f64)>,
}

impl LengthModel {
    pub fn flat() -> Self {
        LengthModel { params: None, table: Vec::new() }
    }

    /// The model with `ln L ~ N(mu, sigma²)`.
    pub fn log_normal(mu: f64, sigma: f64) -> Self {
        assert!(sigma > 0.0, "sigma must be positive");
        LengthModel { params: Some((mu, sigma)), table: Vec::new() }
    }

    /// Compute ahead the weights of complete genes of up to `codons` codons
    /// (the same values, faster to look up).
    pub fn tabulate(&mut self, codons: usize) {
        self.table = Vec::new();
        if self.params.is_some() {
            self.table = (0..=codons).map(|c| (self.compute_weight(c, false), self.compute_uncentred(c, false))).collect();
        }
    }

    /// Mean and standard deviation of `ln L`, or None if flat.
    pub fn params(&self) -> Option<(f64, f64)> {
        self.params
    }

    /// The uncentred `ln P(L | gene)` for a gene of `codons` codons (stop
    /// codon excluded), or for a `partial` gene that of its visible length.
    /// Zero if flat.
    #[inline]
    pub fn uncentred_weight(&self, codons: usize, partial: bool) -> f64 {
        match self.table.get(codons) {
            Some(&(_, w)) if !partial => w,
            _ => self.compute_uncentred(codons, partial),
        }
    }

    /// `ln P(L ≥ codons)` under the fitted log-normal (zero if flat): the
    /// exact semi-Markov survival probability for a single-edge partial gene
    /// (for a 3′-partial gene starting inside the contig, the probability it
    /// runs past the edge; for a 5′-partial gene cut at the edge, the `1/E[L]`
    /// of renewal density cancels with the `E[L]` of the stationary coding
    /// fraction per reading frame).
    pub fn ln_prob_ge(&self, codons: usize) -> f64 {
        let Some((mu, sigma)) = self.params else { return 0.0 };
        let z = ((codons.max(1) as f64).ln() - mu) / sigma;
        ln_erfc(z / std::f64::consts::SQRT_2) - std::f64::consts::LN_2
    }

    /// `ln E[(L − codons)_+]` under the fitted log-normal (zero if flat): the
    /// semi-Markov boundary weight (divided by `2 I`, with `gene_prior`) for a
    /// contig-spanning (`partial_5p && partial_3p`) gene of `codons` visible
    /// codons.
    pub fn ln_expected_excess(&self, codons: usize) -> f64 {
        let Some((mu, sigma)) = self.params else { return 0.0 };
        let c = codons.max(1) as f64;
        let x = c.ln();
        let z = (x - mu) / sigma;
        let ln_a = (mu + 0.5 * sigma * sigma) + ln_erfc((z - sigma) / std::f64::consts::SQRT_2) - std::f64::consts::LN_2;
        let ln_b = x + ln_erfc(z / std::f64::consts::SQRT_2) - std::f64::consts::LN_2;
        let diff = ln_b - ln_a;
        if diff >= -1e-12 {
            // Far in the upper tail where Chebyshev rounding can bring B ≈ A:
            // asymptotic E[(L - c)_+] ≈ c * P(L >= c) * sigma^2 / z^2.
            let tail = (sigma / z.max(1.0)).powi(2);
            ln_b + tail.ln()
        } else {
            ln_a + (-diff.exp_m1()).ln()
        }
    }

    fn compute_uncentred(&self, codons: usize, partial: bool) -> f64 {
        let Some((mu, sigma)) = self.params else { return 0.0 };
        let x = crate::coding::fast_ln(codons.max(1) as f64);
        let z = (x - mu) / sigma;
        if partial {
            // ln P(length ≥ L) − ln E[length].
            ln_erfc(z / std::f64::consts::SQRT_2) - std::f64::consts::LN_2 - (mu + sigma * sigma / 2.0)
        } else {
            // Density of ln L, less ln L for the density per codon.
            -0.5 * z * z - (sigma * (2.0 * std::f64::consts::PI).sqrt()).ln() - x
        }
    }

    /// The weight of a gene of `codons` codons (stop codon excluded): the
    /// centred `ln P(L | gene)`, or for a `partial` gene that of its visible
    /// length. Zero if flat.
    #[inline]
    pub fn weight(&self, codons: usize, partial: bool) -> f64 {
        match self.table.get(codons) {
            Some(&(w, _)) if !partial => w,
            _ => self.compute_weight(codons, partial),
        }
    }

    fn compute_weight(&self, codons: usize, partial: bool) -> f64 {
        let Some((mu, sigma)) = self.params else { return 0.0 };
        // Mean of ln P(L | gene) over the genes it was fitted to.
        let centre = -mu - (sigma * (2.0 * std::f64::consts::PI).sqrt()).ln() - 0.5;
        self.compute_uncentred(codons, partial) - centre
    }
}

/// `ln erfc(x)`, with relative error below 1.2e-7 in `erfc` (Numerical
/// Recipes' Chebyshev fit), computed in logs so it does not underflow for
/// large `x`.
fn ln_erfc(x: f64) -> f64 {
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.5 * a);
    let poly = -1.26551223
        + t * (1.00002368
            + t * (0.37409196
                + t * (0.09678418
                    + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let ln_pos = t.ln() - a * a + poly;
    if x >= 0.0 { ln_pos } else { (2.0 - ln_pos.exp()).ln() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_values() {
        for (x, e) in [(0.0, 1.0), (0.5, 0.4795001221869535), (1.0, 0.15729920705028513), (-1.0, 1.8427007929497148), (3.0, 2.209049699858544e-05)] {
            let got = ln_erfc(x).exp();
            assert!((got - e).abs() / e < 2e-7, "erfc({x}) = {got}, not {e}");
        }
        // No underflow far in the tail: ln erfc(30) ≈ −900 − ln(30 √π).
        assert!((ln_erfc(30.0) - (-903.974)).abs() < 1e-3, "{}", ln_erfc(30.0));
    }

    #[test]
    fn tabulated_weights_are_the_same() {
        let m = LengthModel::log_normal(5.5, 0.7);
        let mut t = m.clone();
        t.tabulate(3000);
        for c in (0..4000).step_by(7) {
            for partial in [false, true] {
                assert_eq!(t.weight(c, partial).to_bits(), m.weight(c, partial).to_bits(), "{c} {partial}");
                assert_eq!(t.uncentred_weight(c, partial).to_bits(), m.uncentred_weight(c, partial).to_bits(), "{c} {partial}");
            }
        }
        let mut flat = LengthModel::flat();
        flat.tabulate(100);
        assert_eq!(flat.weight(50, false), 0.0);
    }

    #[test]
    fn flat_and_too_few_genes() {
        assert_eq!(LengthModel::flat().weight(5, false), 0.0);
        let mut c = LengthCounts::new();
        for _ in 0..MIN_GENES - 1 {
            c.add(300);
        }
        assert_eq!(c.model(), LengthModel::flat());
        c.add(300);
        assert!(c.model().params().is_some());
    }

    #[test]
    fn fit_is_centred() {
        // Lengths spread over two orders of magnitude: the weights of the
        // genes fitted to average zero, short ones score below long ones up
        // to the mode, and the mode is exp(μ − σ²).
        let mut c = LengthCounts::new();
        let lens: Vec<usize> = (0..200).map(|i| 30 + 7 * i * i / 40).collect();
        for &l in &lens {
            c.add(l);
        }
        let m = c.model();
        let mean = lens.iter().map(|&l| m.weight(l, false)).sum::<f64>() / lens.len() as f64;
        assert!(mean.abs() < 1e-9, "{mean}");
        let (mu, sigma) = m.params().unwrap();
        let mode = (mu - sigma * sigma).exp();
        assert!(m.weight(30, false) < m.weight(60, false));
        assert!(m.weight(mode as usize, false) > m.weight((mode * 3.0) as usize, false));
        assert!(m.weight(mode as usize, false) >= m.weight(mode as usize + 1, false) - 1e-3);
    }

    #[test]
    fn partial_genes_are_not_penalized_for_being_short() {
        let m = LengthModel::log_normal(5.5, 0.7);
        // The visible length's density falls with length.
        assert!(m.weight(30, true) > m.weight(300, true));
        assert!(m.weight(300, true) > m.weight(3000, true));
        // A short partial gene scores far above a short complete one.
        assert!(m.weight(30, true) > m.weight(30, false) + 2.0);
        // It is a density over L: summed over codons it is about 1 (the
        // complete one too), once the centring is undone.
        let centre = -5.5 - (0.7 * (2.0 * std::f64::consts::PI).sqrt()).ln() - 0.5;
        for partial in [false, true] {
            let total: f64 = (1..200_000).map(|l| (m.weight(l, partial) + centre).exp()).sum();
            assert!((total - 1.0).abs() < 0.01, "partial {partial}: {total}");
        }
    }

    #[test]
    fn survival_and_expected_excess_match_numerical_sum() {
        let m = LengthModel::log_normal(5.5, 0.7);
        // P(L >= 1) ≈ 1; at median exp(5.5) ≈ 245, P(L >= 245) ≈ 0.5.
        assert!(m.ln_prob_ge(1).exp() > 0.9999);
        assert!((m.ln_prob_ge(245).exp() - 0.5).abs() < 0.01);
        // E[(L - c)_+] summed directly from the density matches the closed form.
        for c in [30usize, 150, 300, 1000] {
            let num: f64 = (c..50_000).map(|l| (l - c) as f64 * m.uncentred_weight(l, false).exp()).sum();
            let got = m.ln_expected_excess(c).exp();
            assert!((got - num).abs() / num < 0.02, "c={c}: got={got} num={num}");
        }
        // Extreme tail stays finite and decreasing.
        assert!(m.ln_expected_excess(50_000).is_finite());
        assert!(m.ln_expected_excess(50_000) < m.ln_expected_excess(10_000));
    }
}
