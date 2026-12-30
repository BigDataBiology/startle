//! Coding potential (model history, Phase 3, step 1): a log-likelihood ratio,
//! coding against background, of a first-order Markov chain on codons.
//!
//! Both models are learned from hexamer (dicodon) counts: the coding model
//! from the codon-aligned hexamers of training genes, the background model
//! from the hexamers at every position of both strands of the genome, i.e.
//! all six frames, coding or not (as Prodigal's). A stretch of a gene,
//! codons `c_1 … c_n`, scores
//! `ln P(c_1) + Σ ln P(c_{j+1} | c_j)` under the coding model minus the same
//! under the background: positive for typical coding sequence, negative for
//! non-coding sequence and for shadow frames of real genes.
//!
//! Summing the plain hexamer ratios instead, `Σ ln P(c_j c_{j+1})`, counts
//! every codon twice (each is in two overlapping hexamers), so the coding
//! score came out about twice as confident as it should: next to the
//! [start-codon weights](crate::starts) it then pulled starts downstream.

use crate::code::{Encoded, GeneticCode, NO_BASE, codon_index};

/// Number of hexamers: two codons, 64 × 64.
pub const N_HEXAMERS: usize = 4096;

/// Compile-time reverse-complement map for 12-bit hexamers (A=0, C=1, G=2, T=3).
const RC_HEX: [u16; N_HEXAMERS] = {
    let mut t = [0u16; N_HEXAMERS];
    let mut h = 0usize;
    while h < N_HEXAMERS {
        let mut x = h;
        let mut rc = 0usize;
        let mut i = 0;
        while i < 6 {
            rc = (rc << 2) | (3 - (x & 3));
            x >>= 2;
            i += 1;
        }
        t[h] = rc as u16;
        h += 1;
    }
    t
};

/// Compact list of stop-codon indices (2 or 3 for tables 4, 11, 25) to avoid
/// scanning all 64 codons inside per-ORF stop-free loops.
#[derive(Clone, Copy, Debug)]
pub struct StopCodons {
    codons: [u8; 4],
    len: usize,
}

impl StopCodons {
    pub fn from_code(code: &GeneticCode) -> Self {
        let mut codons = [0u8; 4];
        let mut len = 0;
        for c in 0..64 {
            if code.is_stop(c) {
                codons[len] = c as u8;
                len += 1;
            }
        }
        StopCodons { codons, len }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.codons[..self.len]
    }
}

/// Fast pure-Rust `-ln(1 - p)` for `p in [0, 1)`: exact to `< 1e-10` for
/// `p <= 0.3` using odd-power series in `u = p / (2 - p)` (zero `libm` calls,
/// bit-for-bit identical across platforms and WASM).
#[inline]
fn fast_neg_ln_1m(p: f64) -> f64 {
    if p <= 0.3 {
        let u = p / (2.0 - p);
        let u2 = u * u;
        let poly = 1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0 + u2 * (1.0 / 9.0))));
        2.0 * u * poly
    } else {
        -((1.0 - p).max(1e-12)).ln()
    }
}

/// Prior weight (equivalent to one pseudocount per base) when smoothing an
/// ORF's local base and dinucleotide distributions towards the genome's
/// background for the stop-free atypical coding class.
const LOCAL_PRIOR: f64 = 4.0;

/// Strength of the prior on a contig's background base composition when
/// adapting a model, relative to that on its background hexamers. Not derived:
/// both are counted once per position and strand, which would give about 1. It
/// hardly matters (0.5 to 5 change the errors by at most one per test set).
const BASE_PRIOR_FACTOR: f64 = 1.5;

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
    bg_bases: [u64; 4],
    bg_dinucs: [[u64; 4]; 4],
}

impl Default for HexamerCounts {
    fn default() -> Self {
        Self::new()
    }
}

impl HexamerCounts {
    pub fn new() -> Self {
        HexamerCounts {
            coding: vec![0; N_HEXAMERS],
            background: vec![0; N_HEXAMERS],
            bg_bases: [0; 4],
            bg_dinucs: [[0; 4]; 4],
        }
    }

    /// Count every hexamer of `seq` (all frames) as background. Call it on
    /// both strands.
    pub fn add_background(&mut self, seq: &[u8]) {
        self.add_background_encoded(&Encoded::new(seq));
    }

    /// As [`Self::add_background`], on an encoded sequence.
    pub fn add_background_encoded(&mut self, seq: &Encoded) {
        let bases = &seq.bases;
        let mut hex = [0u32; N_HEXAMERS];
        let mut b_cnt = [0u64; 4];
        let mut di = [[0u64; 4]; 4];
        if !seq.has_ambig {
            if let Some(&first) = bases.first() {
                let mut prev = first as usize & 3;
                b_cnt[prev] += 1;
                let mut idx = prev;
                for (i, &bc) in bases.iter().enumerate().skip(1) {
                    let u = bc as usize & 3;
                    b_cnt[u] += 1;
                    di[prev][u] += 1;
                    idx = ((idx << 2) | u) & 0xfff;
                    if i >= 5 {
                        hex[idx] += 1;
                    }
                    prev = u;
                }
            }
        } else {
            let mut idx = 0usize;
            let mut run = 0usize;
            let mut prev = 0usize;
            for &bc in bases {
                if bc != NO_BASE {
                    let u = bc as usize & 3;
                    b_cnt[u] += 1;
                    if run > 0 {
                        di[prev][u] += 1;
                    }
                    idx = ((idx << 2) | u) & 0xfff;
                    run += 1;
                    if run >= 6 {
                        hex[idx] += 1;
                    }
                    prev = u;
                } else {
                    run = 0;
                    idx = 0;
                }
            }
        }
        for (dst, &c) in self.background.iter_mut().zip(&hex) {
            *dst += u64::from(c);
        }
        for b in 0..4 {
            self.bg_bases[b] += b_cnt[b];
            for (dst, &v) in self.bg_dinucs[b].iter_mut().zip(&di[b]) {
                *dst += v;
            }
        }
    }

    /// Count background hexamers, bases, and dinucleotides of both strands in
    /// one pass over the forward strand `fwd`, folding in reverse-complement
    /// counts via [`RC_HEX`] (exact match to calling [`Self::add_background_encoded`]
    /// on both `fwd` and `rev`).
    pub fn add_background_both_strands(&mut self, fwd: &Encoded) {
        self.add_background_bases(&fwd.bases, fwd.has_ambig);
    }

    /// Like [`Self::add_background_both_strands`] for an unrolled circle of `n`
    /// bases (`orfs::unroll`). Counts every hexamer, dinucleotide, and base once,
    /// including those across the origin.
    pub(crate) fn add_background_circle(&mut self, unrolled: &Encoded, n: usize) {
        // `n` hexamers span `n + 5` bases, so the last 5 bases and 4
        // dinucleotides would be counted twice.
        self.add_background_bases(&unrolled.bases[..n + 5], unrolled.has_ambig);
        let twice = &unrolled.bases[n..n + 5];
        for b in twice.iter().filter(|&&b| b != NO_BASE).map(|&b| usize::from(b)) {
            self.bg_bases[b] -= 1;
            self.bg_bases[3 - b] -= 1;
        }
        for w in twice.windows(2).filter(|w| !w.contains(&NO_BASE)) {
            let (b, c) = (usize::from(w[0]), usize::from(w[1]));
            self.bg_dinucs[b][c] -= 1;
            self.bg_dinucs[3 - c][3 - b] -= 1;
        }
    }

    fn add_background_bases(&mut self, bases: &[u8], has_ambig: bool) {
        let mut hex = [0u32; N_HEXAMERS];
        let mut b_cnt = [0u64; 4];
        let mut di = [[0u64; 4]; 4];
        if !has_ambig {
            if let Some(&first) = bases.first() {
                let mut prev = first as usize & 3;
                b_cnt[prev] += 1;
                let mut idx = prev;
                for (i, &bc) in bases.iter().enumerate().skip(1) {
                    let u = bc as usize & 3;
                    b_cnt[u] += 1;
                    di[prev][u] += 1;
                    idx = ((idx << 2) | u) & 0xfff;
                    if i >= 5 {
                        hex[idx] += 1;
                    }
                    prev = u;
                }
            }
        } else {
            let mut idx = 0usize;
            let mut run = 0usize;
            let mut prev = 0usize;
            for &bc in bases {
                if bc != NO_BASE {
                    let u = bc as usize & 3;
                    b_cnt[u] += 1;
                    if run > 0 {
                        di[prev][u] += 1;
                    }
                    idx = ((idx << 2) | u) & 0xfff;
                    run += 1;
                    if run >= 6 {
                        hex[idx] += 1;
                    }
                    prev = u;
                } else {
                    run = 0;
                    idx = 0;
                }
            }
        }
        for (h, &c) in hex.iter().enumerate() {
            if c != 0 {
                let v = u64::from(c);
                self.background[h] += v;
                self.background[RC_HEX[h] as usize] += v;
            }
        }
        for b in 0..4 {
            self.bg_bases[b] += b_cnt[b] + b_cnt[3 - b];
            for c in 0..4 {
                self.bg_dinucs[b][c] += di[b][c] + di[3 - c][3 - b];
            }
        }
    }

    /// Count the codon-aligned hexamers of a gene body `seq[begin..body_end]`
    /// (strand coordinates, without the stop codon) as coding.
    pub fn add_coding(&mut self, seq: &[u8], begin: usize, body_end: usize) {
        self.add_coding_encoded(&Encoded::new(&seq[begin..body_end]), 0, body_end - begin);
    }

    /// As [`Self::add_coding`], on an encoded sequence.
    pub fn add_coding_encoded(&mut self, seq: &Encoded, begin: usize, body_end: usize) {
        if !seq.has_ambig {
            let mut i = begin;
            if i + 6 <= body_end {
                let codons = &seq.codons;
                let mut a = codons[i] as usize & 63;
                i += 3;
                while i + 3 <= body_end {
                    let b = codons[i] as usize & 63;
                    self.coding[(a << 6) | b] += 1;
                    a = b;
                    i += 3;
                }
            }
            return;
        }
        let mut i = begin;
        while i + 6 <= body_end {
            if let Some(h) = seq.hexamer(i) {
                self.coding[h] += 1;
            }
            i += 3;
        }
    }

    /// How well the coding chain learned from `genes` predicts genes it has not
    /// seen: over all genes (sequence, begin and body end, in strand
    /// coordinates), the log-likelihood ratio of a gene's codon transitions
    /// under the chain counted from the *other* genes, against these
    /// background counts. Both chains are conditional on sense codons, as
    /// being stop-free would favour any ORF, and have [`Self::model`]'s
    /// pseudocounts. Not positive: the genes say nothing about each other,
    /// because they are too few to learn from or are not genes.
    pub fn held_out_llr(&self, genes: &[(&Encoded, usize, usize)], code: &GeneticCode) -> f64 {
        let mut all = HexamerCounts::new();
        for &(seq, a, b) in genes {
            all.add_coding_encoded(seq, a, b);
        }
        let sense: Vec<usize> = (0..64).filter(|&c| !code.is_stop(c)).collect();
        let row = |counts: &[u64], c: usize| sense.iter().map(|&d| counts[(c << 6) | d]).sum::<u64>();
        let n_sense = sense.len() as f64;
        let coding_rows: Vec<u64> = (0..64).map(|c| row(&all.coding, c)).collect();
        let background_rows: Vec<u64> = (0..64).map(|c| row(&self.background, c)).collect();
        let mut hexamers = Vec::new();
        let mut llr = 0.0;
        for &(seq, a, b) in genes {
            hexamers.clear();
            hexamers.extend(
                (a..b).step_by(3).take_while(|i| i + 6 <= b).filter_map(|i| seq.hexamer(i)).filter(|h| !code.is_stop(h & 63) && !code.is_stop(h >> 6)),
            );
            hexamers.sort_unstable();
            for same_codon in hexamers.chunk_by(|x, y| x >> 6 == y >> 6) {
                let c = same_codon[0] >> 6;
                let ln_rows = fast_ln((background_rows[c] as f64 + n_sense) / ((coding_rows[c] - same_codon.len() as u64) as f64 + n_sense));
                for same in same_codon.chunk_by(|x, y| x == y) {
                    let (h, n) = (same[0], same.len() as u64);
                    let ln_counts = fast_ln(((all.coding[h] - n) as f64 + 1.0) / (self.background[h] as f64 + 1.0));
                    llr += n as f64 * (ln_counts + ln_rows);
                }
            }
        }
        llr
    }

    /// Hexamers counted as coding so far.
    pub fn n_coding(&self) -> u64 {
        self.coding.iter().sum()
    }

    /// Raw coding hexamer counts (length [`N_HEXAMERS`]).
    pub fn coding_counts(&self) -> &[u64] {
        &self.coding
    }

    /// Raw background hexamer counts (length [`N_HEXAMERS`]).
    pub fn background_counts(&self) -> &[u64] {
        &self.background
    }

    /// Raw background base counts `[A, C, G, T]`.
    pub fn bg_bases(&self) -> [u64; 4] {
        self.bg_bases
    }

    /// Raw background dinucleotide counts `[prev][next]`.
    pub fn bg_dinucs(&self) -> [[u64; 4]; 4] {
        self.bg_dinucs
    }

    /// Construct from raw sufficient statistics (for model import and pooling).
    pub fn from_raw(coding: Vec<u64>, background: Vec<u64>, bg_bases: [u64; 4], bg_dinucs: [[u64; 4]; 4]) -> Self {
        assert_eq!(coding.len(), N_HEXAMERS);
        assert_eq!(background.len(), N_HEXAMERS);
        HexamerCounts { coding, background, bg_bases, bg_dinucs }
    }

    /// Probability mass of canonical start codons under the coding first-codon
    /// marginal (with the same +1 per hexamer pseudocount as [`Self::model`]).
    pub fn coding_start_mass(&self, code: &GeneticCode) -> f64 {
        let tc = self.n_coding() as f64 + N_HEXAMERS as f64;
        let mut mass = 0.0;
        for c in 0..64 {
            if code.is_start(c) {
                for b in 0..64 {
                    mass += self.coding[(c << 6) | b] as f64 + 1.0;
                }
            }
        }
        mass / tc
    }

    /// Unconditional background probability of each stop codon (zero for sense
    /// codons), from the background first-codon marginal.
    pub fn bg_stop_probs(&self, code: &GeneticCode) -> [f64; 64] {
        let tb = self.background.iter().sum::<u64>() as f64 + N_HEXAMERS as f64;
        let mut out = [0.0f64; 64];
        for (c, slot) in out.iter_mut().enumerate() {
            if code.is_stop(c) {
                let mut sum = 0.0;
                for b in 0..64 {
                    sum += self.background[(c << 6) | b] as f64 + 1.0;
                }
                *slot = sum / tb;
            }
        }
        out
    }

    /// Genome GC fraction from the background base counts.
    pub fn gc_fraction(&self) -> f64 {
        let tot = self.bg_bases.iter().sum::<u64>() as f64;
        if tot == 0.0 { 0.5 } else { (self.bg_bases[1] + self.bg_bases[2]) as f64 / tot }
    }

    /// Add `other`'s counts into `self` (for cluster pooling).
    pub fn merge(&mut self, other: &Self) {
        for (a, &b) in self.coding.iter_mut().zip(&other.coding) {
            *a += b;
        }
        for (a, &b) in self.background.iter_mut().zip(&other.background) {
            *a += b;
        }
        for (a, &b) in self.bg_bases.iter_mut().zip(&other.bg_bases) {
            *a += b;
        }
        for (ra, rb) in self.bg_dinucs.iter_mut().zip(&other.bg_dinucs) {
            for (a, &b) in ra.iter_mut().zip(rb) {
                *a += b;
            }
        }
    }

    /// Scale all counts by `factor` (rounded to u64, for MAP prior scaling).
    pub fn scaled(&self, factor: f64) -> Self {
        let sc = |x: u64| (x as f64 * factor).round() as u64;
        HexamerCounts {
            coding: self.coding.iter().map(|&v| sc(v)).collect(),
            background: self.background.iter().map(|&v| sc(v)).collect(),
            bg_bases: self.bg_bases.map(sc),
            bg_dinucs: self.bg_dinucs.map(|r| r.map(sc)),
        }
    }

    /// Background codon-chain log-probabilities: `(ln P_bg(c), ln P_bg(c' | c))`,
    /// matching the background denominator of [`Self::model`].
    pub fn bg_chain(&self) -> (Box<[f64; 64]>, Box<[f64; N_HEXAMERS]>) {
        let tb = self.background.iter().sum::<u64>() as f64 + N_HEXAMERS as f64;
        let mut first_b = [0.0f64; 64];
        for h in 0..N_HEXAMERS {
            first_b[h >> 6] += self.background[h] as f64 + 1.0;
        }
        let inv_tb = 1.0 / tb;
        let codon_lp: Vec<f64> = (0..64).map(|c| fast_ln(first_b[c] * inv_tb)).collect();
        let trans_lp: Vec<f64> = (0..N_HEXAMERS)
            .map(|h| fast_ln((self.background[h] as f64 + 1.0) / first_b[h >> 6]))
            .collect();
        (codon_lp.try_into().expect("64 codons"), trans_lp.try_into().expect("4096 hexamers"))
    }

    /// The model. Each distribution has a pseudocount of one for every
    /// hexamer; a codon's probability is that of the hexamers it begins
    /// (the first codon's marginal), and `P(c' | c) = P(c c') / P(c)`.
    pub fn model(&self) -> CodingModel {
        let tc = self.n_coding() as f64 + N_HEXAMERS as f64;
        let tb = self.background.iter().sum::<u64>() as f64 + N_HEXAMERS as f64;
        let inv_tc = 1.0 / tc;
        let inv_tb = 1.0 / tb;
        let hexamer_llr: Vec<f64> = self
            .coding
            .iter()
            .zip(&self.background)
            .map(|(&c, &b)| fast_ln((c as f64 + 1.0) * inv_tc) - fast_ln((b as f64 + 1.0) * inv_tb))
            .collect();
        let mut first_c = [0.0f64; 64];
        let mut first_b = [0.0f64; 64];
        for h in 0..N_HEXAMERS {
            first_c[h >> 6] += self.coding[h] as f64 + 1.0;
            first_b[h >> 6] += self.background[h] as f64 + 1.0;
        }
        let codon_llr: Vec<f64> = (0..64).map(|c| fast_ln(first_c[c] * inv_tc) - fast_ln(first_b[c] * inv_tb)).collect();
        let transition_llr: Vec<f64> = hexamer_llr.iter().enumerate().map(|(h, &l)| l - codon_llr[h >> 6]).collect();
        let bt = self.bg_bases.iter().sum::<u64>() as f64 + 4.0;
        let bg_bases = std::array::from_fn(|b| (self.bg_bases[b] as f64 + 1.0) / bt);
        let bg_dinucs = std::array::from_fn(|a| {
            let t = self.bg_dinucs[a].iter().sum::<u64>() as f64 + 4.0;
            std::array::from_fn(|b| (self.bg_dinucs[a][b] as f64 + 1.0) / t)
        });
        CodingModel {
            codon_llr: codon_llr.try_into().expect("64 codons"),
            transition_llr: transition_llr.try_into().expect("4096 hexamers"),
            bg_bases,
            bg_dinucs,
            stops: [false; 64],
            ln_pi: 0.0,
            ln_1m_pi: f64::NEG_INFINITY,
        }
    }

    /// Precompute prior arrays for fast repeated conjugate MAP adaptation
    /// against many contigs ([`AdaptedCodingPrior::adapt`]).
    pub fn adaptation_prior(&self, prior_coding_transitions: f64) -> AdaptedCodingPrior {
        let tc_p = self.n_coding() as f64 + N_HEXAMERS as f64;
        let tb_p = self.background.iter().sum::<u64>() as f64 + N_HEXAMERS as f64;
        let alpha_c = prior_coding_transitions.max(1.0);
        let alpha_b = (alpha_c * (tb_p / tc_p)).max(1.0);
        let inv_tc_p = 1.0 / tc_p;
        let inv_tb_p = 1.0 / tb_p;
        let mut c_prior = vec![0.0f64; N_HEXAMERS];
        let mut b_prior = vec![0.0f64; N_HEXAMERS];
        let mut base_hex_llr = vec![0.0f64; N_HEXAMERS];
        for h in 0..N_HEXAMERS {
            let cp = alpha_c * ((self.coding[h] as f64 + 1.0) * inv_tc_p);
            let bp = alpha_b * ((self.background[h] as f64 + 1.0) * inv_tb_p);
            c_prior[h] = cp;
            b_prior[h] = bp;
            base_hex_llr[h] = (cp / bp).ln();
        }
        let bt_p = self.bg_bases.iter().sum::<u64>() as f64 + 4.0;
        let alpha_bases = (alpha_b * BASE_PRIOR_FACTOR).max(4.0);
        let bg_bases_prior = std::array::from_fn(|b| alpha_bases * ((self.bg_bases[b] as f64 + 1.0) / bt_p));
        let bg_dinucs_prior = std::array::from_fn(|a| {
            let rp = self.bg_dinucs[a].iter().sum::<u64>() as f64 + 4.0;
            let ar = bg_bases_prior[a];
            std::array::from_fn(|b| ar * ((self.bg_dinucs[a][b] as f64 + 1.0) / rp))
        });
        AdaptedCodingPrior {
            alpha_c,
            alpha_b,
            c_prior: c_prior.try_into().expect("4096 hexamers"),
            b_prior: b_prior.try_into().expect("4096 hexamers"),
            base_hex_llr: base_hex_llr.try_into().expect("4096 hexamers"),
            alpha_bases,
            bg_bases_prior,
            bg_dinucs_prior,
        }
    }

    /// Conjugate Dirichlet posterior coding model combining `self` (the crisp
    /// pooled cluster distribution) weighted by `prior_coding_transitions` with
    /// newly observed contig counts `obs`.
    ///
    /// Unlike scaling integer counts down and adding `+1` per hexamer (which
    /// dilutes a small prior with 4,096 uniform pseudocounts), this shrinks
    /// `obs` directly towards `self`'s pooled distribution, so `obs == 0`
    /// reproduces [`Self::model`] identically. Also returns posterior
    /// `(bg_stop_probs, coding_start_mass)` for generative mode.
    pub fn model_adapted(&self, obs: &HexamerCounts, prior_coding_transitions: f64, code: &GeneticCode) -> (CodingModel, [f64; 64], f64) {
        self.adaptation_prior(prior_coding_transitions).adapt(obs, code)
    }
}

/// Precomputed conjugate Dirichlet prior for fast repeated MAP adaptation
/// ([`HexamerCounts::adaptation_prior`]).
#[derive(Clone, Debug)]
pub struct AdaptedCodingPrior {
    alpha_c: f64,
    alpha_b: f64,
    c_prior: Box<[f64; N_HEXAMERS]>,
    b_prior: Box<[f64; N_HEXAMERS]>,
    base_hex_llr: Box<[f64; N_HEXAMERS]>,
    alpha_bases: f64,
    bg_bases_prior: [f64; 4],
    bg_dinucs_prior: [[f64; 4]; 4],
}

impl AdaptedCodingPrior {
    /// Produce the conjugate posterior `(CodingModel, bg_stop_probs, coding_start_mass)`
    /// by combining this prior with contig observations `obs`, avoiding `ln()`
    /// on hexamers not observed on the contig.
    pub fn adapt(&self, obs: &HexamerCounts, code: &GeneticCode) -> (CodingModel, [f64; 64], f64) {
        let tc = self.alpha_c + obs.n_coding() as f64;
        let tb = self.alpha_b + obs.background.iter().sum::<u64>() as f64;
        let ratio_scale = tb / tc;
        let ln_ratio_scale = ratio_scale.ln();

        let mut first_c = [0.0f64; 64];
        let mut first_b = [0.0f64; 64];
        let mut hex_llr = [0.0f64; N_HEXAMERS];
        for h in 0..N_HEXAMERS {
            let oc = obs.coding[h];
            let ob = obs.background[h];
            let c_num = self.c_prior[h] + oc as f64;
            let b_num = self.b_prior[h] + ob as f64;
            first_c[h >> 6] += c_num;
            first_b[h >> 6] += b_num;
            hex_llr[h] = if (oc | ob) == 0 {
                self.base_hex_llr[h] + ln_ratio_scale
            } else {
                fast_ln(c_num / b_num * ratio_scale)
            };
        }
        let inv_tc = 1.0 / tc;
        let inv_tb = 1.0 / tb;
        let mut codon_llr = Box::new([0.0f64; 64]);
        for c in 0..64 {
            first_c[c] *= inv_tc;
            first_b[c] *= inv_tb;
            codon_llr[c] = fast_ln(first_c[c] / first_b[c]);
        }
        let mut transition_llr = Box::new([0.0f64; N_HEXAMERS]);
        for h in 0..N_HEXAMERS {
            transition_llr[h] = hex_llr[h] - codon_llr[h >> 6];
        }

        let mut bg_stops = [0.0f64; 64];
        let mut start_mass = 0.0;
        for c in 0..64 {
            if code.is_stop(c) {
                bg_stops[c] = first_b[c];
            }
            if code.is_start(c) {
                start_mass += first_c[c];
            }
        }

        let bt = self.alpha_bases + obs.bg_bases.iter().sum::<u64>() as f64;
        let bg_bases = std::array::from_fn(|b| (self.bg_bases_prior[b] + obs.bg_bases[b] as f64) / bt);
        let bg_dinucs = std::array::from_fn(|a| {
            let rt = self.bg_bases_prior[a] + obs.bg_dinucs[a].iter().sum::<u64>() as f64;
            std::array::from_fn(|b| (self.bg_dinucs_prior[a][b] + obs.bg_dinucs[a][b] as f64) / rt)
        });

        let model = CodingModel {
            codon_llr,
            transition_llr,
            bg_bases,
            bg_dinucs,
            stops: [false; 64],
            ln_pi: 0.0,
            ln_1m_pi: f64::NEG_INFINITY,
        };
        (model, bg_stops, start_mass)
    }
}

/// Compile-time `exp(-x)` for `x >= 0` (exact to full `f64` precision via
/// range reduction by `ln 2` and an 18-term Taylor polynomial).
const fn const_exp_neg(x: f64) -> f64 {
    const LN2: f64 = core::f64::consts::LN_2;
    let k = (x / LN2 + 0.5) as i32;
    let r = x - (k as f64) * LN2;
    // e^(-r) = sum_{n=0}^{18} (-r)^n / n!
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut n = 1;
    while n <= 18 {
        term *= -r / (n as f64);
        sum += term;
        n += 1;
    }
    let mut scale = 1.0;
    let mut i = 0;
    while i < k {
        scale *= 0.5;
        i += 1;
    }
    sum * scale
}

/// Compile-time `ln(1 + y)` for `y in [0, 1]` (exact to full `f64` precision
/// via `u = y / (2 + y)` and odd-power series).
const fn const_ln_1p(y: f64) -> f64 {
    let u = y / (2.0 + y);
    let u2 = u * u;
    let mut pow = u;
    let mut sum = 0.0;
    let mut k = 1;
    while k <= 35 {
        sum += pow / (k as f64);
        pow *= u2;
        k += 2;
    }
    2.0 * sum
}

const SOFTPLUS_N: usize = 320;
const SOFTPLUS_INV_H: f64 = 16.0;
const SOFTPLUS_H: f64 = 1.0 / SOFTPLUS_INV_H;
const SOFTPLUS_MAX: f64 = (SOFTPLUS_N as f64) * SOFTPLUS_H; // 20.0

/// Piecewise midpoint cubic Taylor table for `ln(1 + e^(-d))` on `d in [0, 20)`
/// (`h = 1/16`, max error < 5e-9, 10 KB in L1 cache). Pure IEEE-754 arithmetic,
/// bit-for-bit identical across all platforms and WASM.
const SOFTPLUS_TABLE: [[f64; 4]; SOFTPLUS_N] = {
    let mut t = [[0.0; 4]; SOFTPLUS_N];
    let mut i = 0;
    while i < SOFTPLUS_N {
        let x = (i as f64 + 0.5) * SOFTPLUS_H;
        let e = const_exp_neg(x);
        let f0 = const_ln_1p(e);
        let p = e / (1.0 + e);
        let q = 1.0 - p;
        t[i] = [
            f0,
            -p * SOFTPLUS_H,
            0.5 * p * q * SOFTPLUS_H * SOFTPLUS_H,
            -(1.0 / 6.0) * p * q * (q - p) * SOFTPLUS_H * SOFTPLUS_H * SOFTPLUS_H,
        ];
        i += 1;
    }
    t
};

/// Compile-time 128-entry table for [`fast_ln`]: `(1 / c_i, ln(c_i))` where
/// `c_i = 1 + (i + 0.5) / 128`, reducing any positive normal `f64` mantissa to
/// `r = m / c_i - 1` with `|r| <= 1/256` (max error < 2e-13, 2 KB in L1).
const LN_TABLE: [(f64, f64); 128] = {
    let mut t = [(0.0, 0.0); 128];
    let mut i = 0usize;
    while i < 128 {
        let delta = (i as f64 + 0.5) / 128.0;
        let c = 1.0 + delta;
        t[i] = (1.0 / c, const_ln_1p(delta));
        i += 1;
    }
    t
};

/// Fast, cross-platform bit-deterministic natural logarithm for positive `f64`
/// (max absolute error < 2e-13 across all normal positive values, 2 KB table,
/// zero `libm` calls on normal inputs).
#[inline]
pub fn fast_ln(x: f64) -> f64 {
    let bits = x.to_bits();
    // Fall back on subnormals, zero, negative, or non-finite values.
    if !((1u64 << 52)..0x7ff0_0000_0000_0000).contains(&bits) {
        return x.ln();
    }
    let exp = ((bits >> 52) as i32) - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let idx = ((bits >> 45) & 127) as usize;
    let (inv_c, ln_c) = LN_TABLE[idx];
    let r = m * inv_c - 1.0;
    let poly = r * (1.0 + r * (-0.5 + r * (1.0 / 3.0 - 0.25 * r)));
    (exp as f64) * core::f64::consts::LN_2 + ln_c + poly
}

/// Fast, cross-platform bit-deterministic `ln(1 + e^(-d))` for `d >= 0`
/// (max absolute error < 5e-9; returns `0.0` for `d >= 20.0`).
#[inline]
pub fn softplus_neg(d: f64) -> f64 {
    if d >= SOFTPLUS_MAX {
        return 0.0;
    }
    let scaled = d * SOFTPLUS_INV_H;
    let i = scaled as usize;
    let u = scaled - (i as f64 + 0.5);
    let [c0, c1, c2, c3] = SOFTPLUS_TABLE[i];
    c0 + u * (c1 + u * (c2 + u * c3))
}

/// Fast, cross-platform bit-deterministic logistic sigmoid `1 / (1 + e^(-x))`
/// reusing [`SOFTPLUS_TABLE`] (max absolute error < 6.5e-7; exact symmetry
/// `sigmoid_fast(x) + sigmoid_fast(-x) == 1.0`).
#[inline]
pub fn sigmoid_fast(x: f64) -> f64 {
    if x == 0.0 {
        return 0.5;
    }
    let d = x.abs();
    let s_neg = if d >= SOFTPLUS_MAX {
        0.0
    } else {
        let scaled = d * SOFTPLUS_INV_H;
        let i = scaled as usize;
        let u = scaled - (i as f64 + 0.5);
        let [_, c1, c2, c3] = SOFTPLUS_TABLE[i];
        -SOFTPLUS_INV_H * (c1 + u * (2.0 * c2 + u * 3.0 * c3))
    };
    if x > 0.0 { 1.0 - s_neg } else { s_neg }
}

/// `ln(e^a + e^b)`, handling `-∞` (fast pure-Rust table, max error < 5e-9,
/// bit-for-bit identical across platforms and WASM).
#[inline]
pub fn log_sum_exp2(a: f64, b: f64) -> f64 {
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    let m = a.max(b);
    m + softplus_neg((a - b).abs())
}

/// Per-ORF suffix scores for the typical coding chain and, when a stop-free
/// atypical class is enabled, the ORF's local-dinucleotide stop-free rate
/// (`-ln(1 - P_dinuc(stop))` per codon).
#[derive(Clone, Debug, Default)]
pub struct OrfSuffixScores {
    /// Typical-chain suffix scores: `(body_end - begin) / 3 + 1` elements.
    pub typical: Vec<f64>,
    /// Per-codon local-dinucleotide stop-free LLR (`0.0` when disabled).
    pub sf_rate: f64,
    /// Stop-codon background adjustment `ln(P_bg_global(stop) / P_local_dinuc(stop))`
    /// for the stop-free branch (`0.0` outside generative mode or for 3'-open ORFs).
    pub sf_stop_adj: f64,
    /// `ln(pi)` for the typical class (`0.0` when disabled).
    pub ln_pi: f64,
    /// `ln(1 - pi)` for the stop-free class (`-∞` when disabled).
    pub ln_1m_pi: f64,
}

impl OrfSuffixScores {
    /// Wrap plain typical-chain suffix scores without a stop-free class.
    pub fn plain(typical: Vec<f64>) -> Self {
        OrfSuffixScores { typical, sf_rate: 0.0, sf_stop_adj: 0.0, ln_pi: 0.0, ln_1m_pi: f64::NEG_INFINITY }
    }

    #[inline]
    pub fn has_stopfree(&self) -> bool {
        self.ln_1m_pi.is_finite()
    }

    /// Coding score of the suffix starting at codon `k`.
    #[inline]
    pub fn score_at(&self, k: usize) -> f64 {
        if !self.has_stopfree() {
            return self.typical[k];
        }
        let n = self.typical.len() - 1;
        let sf = (n - k) as f64 * self.sf_rate + self.sf_stop_adj;
        log_sum_exp2(self.ln_pi + self.typical[k], self.ln_1m_pi + sf)
    }

    /// Coding evidence drawn from `m` codons at the 3′ or 5′ end of the
    /// candidate starting at `first`: exact `S_mix(whole) - S_mix(unshared)`
    /// under the coding mixture, or the typical-chain score of those `m`
    /// codons without one.
    #[inline]
    pub fn shared_drop(&self, first: usize, m: usize, three_prime: bool) -> f64 {
        let mix_all = if self.has_stopfree() { self.score_at(first) } else { 0.0 };
        self.shared_drop_with_all(first, m, three_prime, mix_all)
    }

    /// As [`Self::shared_drop`], using a precomputed `mix_all = self.score_at(first)`
    /// so overlapping pairs avoid recomputing the whole-gene mixture score.
    #[inline]
    pub fn shared_drop_with_all(&self, first: usize, m: usize, three_prime: bool, mix_all: f64) -> f64 {
        let n = self.typical.len() - 1;
        let m = m.min(n - first);
        let typ_sh = if three_prime {
            self.typical[n - m]
        } else {
            self.typical[first] - self.typical[first + m]
        };
        if !self.has_stopfree() {
            return typ_sh;
        }
        let typ_all = self.typical[first];
        let sf_all = (n - first) as f64 * self.sf_rate + self.sf_stop_adj;
        let sf_sh = m as f64 * self.sf_rate;
        let mix_un = log_sum_exp2(self.ln_pi + (typ_all - typ_sh), self.ln_1m_pi + (sf_all - sf_sh));
        mix_all - mix_un
    }
}

/// Flat arena holding typical suffix-score slices for all candidate-bearing
/// ORFs of a contig in one contiguous allocation (avoiding thousands of
/// per-ORF heap `Vec<f64>` allocations per EM round).
#[derive(Clone, Debug, Default)]
pub struct SuffixArena {
    data: Vec<f64>,
    meta: Vec<SuffixMeta>,
}

#[derive(Clone, Copy, Debug)]
struct SuffixMeta {
    offset: usize,
    len: usize,
    sf_rate: f64,
    sf_stop_adj: f64,
    ln_pi: f64,
    ln_1m_pi: f64,
}

impl SuffixArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn clear(&mut self) {
        self.data.clear();
        self.meta.clear();
    }

    pub fn push(&mut self, scores: &OrfSuffixScores) -> usize {
        let idx = self.meta.len();
        let offset = self.data.len();
        let len = scores.typical.len();
        self.data.extend_from_slice(&scores.typical);
        self.meta.push(SuffixMeta {
            offset,
            len,
            sf_rate: scores.sf_rate,
            sf_stop_adj: scores.sf_stop_adj,
            ln_pi: scores.ln_pi,
            ln_1m_pi: scores.ln_1m_pi,
        });
        idx
    }

    #[inline]
    pub fn shared_drop_with_all(&self, idx: usize, first: usize, m: usize, three_prime: bool, mix_all: f64) -> f64 {
        if m == 0 {
            return 0.0;
        }
        let meta = &self.meta[idx];
        let typical = &self.data[meta.offset..meta.offset + meta.len];
        let n = typical.len() - 1;
        let m = m.min(n - first);
        let typ_sh = if three_prime {
            typical[n - m]
        } else {
            typical[first] - typical[first + m]
        };
        if !meta.ln_1m_pi.is_finite() {
            return typ_sh;
        }
        let typ_all = typical[first];
        let sf_all = (n - first) as f64 * meta.sf_rate + meta.sf_stop_adj;
        let sf_sh = m as f64 * meta.sf_rate;
        let mix_un = log_sum_exp2(meta.ln_pi + (typ_all - typ_sh), meta.ln_1m_pi + (sf_all - sf_sh));
        mix_all - mix_un
    }
}

/// Precomputed 6-frame background codon/hexamer counts of a contig, so
/// [`Self::log_lik`] can score many bank models in `O(unique_hexamers)` time
/// instead of re-scanning all 6 reading frames per model.
#[derive(Clone, Debug, Default)]
pub struct BgContigCounts {
    /// Non-zero `(codon_idx, count)` pairs for run-start codons across all 6 frames.
    first_codons: Vec<(u8, f64)>,
    /// Non-zero `(hexamer_idx, count)` pairs across all 6 reading frames.
    transitions: Vec<(u16, f64)>,
    /// `seq_len / (3.0 * codons_scored)`, or `0.0` when `codons_scored == 0`.
    scale: f64,
}

impl BgContigCounts {
    /// Count 6-frame codons and transitions from `(fwd, rev)` using a caller-owned
    /// 4096-entry scratch buffer (zeroed on return).
    pub fn from_encoded(fwd: &Encoded, rev: &Encoded, scratch: &mut [u32; N_HEXAMERS]) -> Self {
        let mut out = Self::default();
        let mut touched = Vec::new();
        out.fill_from_encoded(fwd, rev, scratch, &mut touched);
        out
    }

    /// As [`Self::from_encoded`], reusing `self` and `touched` buffers.
    pub(crate) fn fill_from_encoded(
        &mut self,
        fwd: &Encoded,
        rev: &Encoded,
        scratch: &mut [u32; N_HEXAMERS],
        touched: &mut Vec<u16>,
    ) {
        self.fill_from_slices(&fwd.bases, &fwd.codons, &rev.codons, fwd.has_ambig, scratch, touched);
    }

    fn fill_from_slices(
        &mut self,
        fwd_bases: &[u8],
        fwd_codons: &[u8],
        rev_codons: &[u8],
        has_ambig: bool,
        scratch: &mut [u32; N_HEXAMERS],
        touched: &mut Vec<u16>,
    ) {
        self.first_codons.clear();
        self.transitions.clear();
        touched.clear();
        let mut fc_arr = [0u32; 64];
        let n = fwd_bases.len();
        if !has_ambig && n >= 6 {
            // Clean sequence: every position 0..n-5 is a transition in exactly
            // one forward frame, and its reverse complement in one reverse frame.
            for f in 0..3 {
                fc_arr[fwd_codons[f] as usize & 63] += 1;
                fc_arr[rev_codons[f] as usize & 63] += 1;
            }
            let bases = fwd_bases;
            let mut idx = ((bases[0] as usize & 3) << 8)
                | ((bases[1] as usize & 3) << 6)
                | ((bases[2] as usize & 3) << 4)
                | ((bases[3] as usize & 3) << 2)
                | (bases[4] as usize & 3);
            for &bc in &bases[5..] {
                idx = ((idx << 2) | (bc as usize & 3)) & 0xfff;
                let rc = RC_HEX[idx] as usize;
                if scratch[idx] == 0 {
                    touched.push(idx as u16);
                }
                scratch[idx] += 1;
                if scratch[rc] == 0 {
                    touched.push(rc as u16);
                }
                scratch[rc] += 1;
            }
            for (c, &cnt) in fc_arr.iter().enumerate() {
                if cnt > 0 {
                    self.first_codons.push((c as u8, cnt as f64));
                }
            }
            self.transitions.reserve(touched.len());
            for &h in touched.iter() {
                let cnt = scratch[h as usize];
                scratch[h as usize] = 0;
                self.transitions.push((h, cnt as f64));
            }
            let codons_scored = 2 * (n - 2);
            self.scale = n as f64 / (3.0 * codons_scored as f64);
            return;
        }
        let mut codons_scored = 0usize;
        for codons in [fwd_codons, rev_codons] {
            if n < 3 {
                continue;
            }
            for frame in 0..3 {
                let mut i = frame;
                let mut prev: Option<usize> = None;
                while i + 3 <= n {
                    let c = codons[i];
                    if c != crate::code::NO_CODON {
                        let cu = c as usize;
                        match prev {
                            None => fc_arr[cu] += 1,
                            Some(p) => {
                                let h = (p << 6) | cu;
                                if scratch[h] == 0 {
                                    touched.push(h as u16);
                                }
                                scratch[h] += 1;
                            }
                        }
                        codons_scored += 1;
                        prev = Some(cu);
                    } else {
                        prev = None;
                    }
                    i += 3;
                }
            }
        }
        for (c, &cnt) in fc_arr.iter().enumerate() {
            if cnt > 0 {
                self.first_codons.push((c as u8, cnt as f64));
            }
        }
        self.transitions.reserve(touched.len());
        for &h in touched.iter() {
            let cnt = scratch[h as usize];
            scratch[h as usize] = 0;
            self.transitions.push((h, cnt as f64));
        }
        self.scale = if codons_scored == 0 { 0.0 } else { n as f64 / (3.0 * codons_scored as f64) };
    }

    /// As [`Self::fill_from_encoded`] for an unrolled circle of `n` bases. Every
    /// codon has a predecessor, so frame-opening codons (repeated at `n + 5`)
    /// are excluded.
    pub(crate) fn fill_from_circle(
        &mut self,
        fwd: &Encoded,
        rev: &Encoded,
        n: usize,
        scratch: &mut [u32; N_HEXAMERS],
        touched: &mut Vec<u16>,
    ) {
        let len = n + 5;
        let rev_off = rev.len() - len;
        let fwd_codons = &fwd.codons[..len - 2];
        let rev_codons = &rev.codons[rev_off..rev_off + len - 2];
        self.fill_from_slices(&fwd.bases[..len], fwd_codons, rev_codons, fwd.has_ambig, scratch, touched);
        let mut codons_scored: f64 = self.first_codons.iter().map(|c| c.1).chain(self.transitions.iter().map(|t| t.1)).sum();
        for &c in fwd_codons[..3].iter().chain(&rev_codons[..3]).filter(|&&c| c != crate::code::NO_CODON) {
            self.first_codons.iter_mut().find(|f| f.0 == c).expect("it was counted").1 -= 1.0;
            codons_scored -= 1.0;
        }
        self.first_codons.retain(|f| f.1 > 0.0);
        self.scale = if codons_scored > 0.0 { n as f64 / (3.0 * codons_scored) } else { 0.0 };
    }

    /// Owned wrapper around [`Self::fill_from_circle`].
    #[cfg(test)]
    pub(crate) fn from_circle(fwd: &Encoded, rev: &Encoded, n: usize, scratch: &mut [u32; N_HEXAMERS]) -> Self {
        let mut out = Self::default();
        let mut touched = Vec::new();
        out.fill_from_circle(fwd, rev, n, scratch, &mut touched);
        out
    }

    /// Exact background codon-chain log-likelihood (matching
    /// [`bg_log_lik_encoded`]).
    #[inline]
    pub fn log_lik(&self, codon_lp: &[f64; 64], trans_lp: &[f64; N_HEXAMERS]) -> f64 {
        if self.scale == 0.0 {
            return 0.0;
        }
        let mut ll = 0.0;
        for &(c, cnt) in &self.first_codons {
            ll += cnt * codon_lp[c as usize];
        }
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let (chunks, remainder) = self.transitions.as_chunks::<4>();
        for ch in chunks {
            s0 += ch[0].1 * trans_lp[ch[0].0 as usize];
            s1 += ch[1].1 * trans_lp[ch[1].0 as usize];
            s2 += ch[2].1 * trans_lp[ch[2].0 as usize];
            s3 += ch[3].1 * trans_lp[ch[3].0 as usize];
        }
        let mut rem = 0.0;
        for &(h, cnt) in remainder {
            rem += cnt * trans_lp[h as usize];
        }
        (ll + ((s0 + s1) + (s2 + s3)) + rem) * self.scale
    }
}

/// Precomputed per-ORF base and dinucleotide counts (plus optional stop codon)
/// for fast repeated stop-free rate evaluation across many bank models.
#[derive(Clone, Copy, Debug)]
pub struct OrfLocalCounts {
    cnt: [u32; 4],
    di: [[u32; 4]; 4],
    stop_codon: Option<u8>,
}

impl OrfLocalCounts {
    pub fn from_span(seq: &Encoded, begin: usize, body_end: usize, stop_codon: Option<usize>) -> Self {
        if !seq.has_ambig {
            let slice = &seq.bases[begin..body_end];
            if slice.is_empty() {
                return OrfLocalCounts { cnt: [0; 4], di: [[0; 4]; 4], stop_codon: stop_codon.map(|c| c as u8) };
            }
            let mut di16 = [0u32; 16];
            let mut prev = slice[0] as usize & 3;
            for &b in &slice[1..] {
                let u = b as usize & 3;
                di16[(prev << 2) | u] += 1;
                prev = u;
            }
            let mut cnt = [
                di16[0] + di16[1] + di16[2] + di16[3],
                di16[4] + di16[5] + di16[6] + di16[7],
                di16[8] + di16[9] + di16[10] + di16[11],
                di16[12] + di16[13] + di16[14] + di16[15],
            ];
            cnt[prev] += 1;
            let di = [
                [di16[0], di16[1], di16[2], di16[3]],
                [di16[4], di16[5], di16[6], di16[7]],
                [di16[8], di16[9], di16[10], di16[11]],
                [di16[12], di16[13], di16[14], di16[15]],
            ];
            return OrfLocalCounts { cnt, di, stop_codon: stop_codon.map(|c| c as u8) };
        }
        let mut cnt = [0u32; 4];
        let mut di = [[0u32; 4]; 4];
        let mut prev: Option<usize> = None;
        for &bc in &seq.bases[begin..body_end] {
            if bc != NO_BASE {
                let u = bc as usize;
                cnt[u] += 1;
                if let Some(p) = prev {
                    di[p][u] += 1;
                }
                prev = Some(u);
            } else {
                prev = None;
            }
        }
        OrfLocalCounts { cnt, di, stop_codon: stop_codon.map(|c| c as u8) }
    }

    #[inline]
    pub fn stop_codon(&self) -> Option<usize> {
        self.stop_codon.map(usize::from)
    }
}

/// Forward-strand 256-bp block prefix table of dinucleotide counts for clean
/// contigs (`!fwd.has_ambig`), enabling O(1)-interior-block [`OrfLocalCounts`]
/// queries across all 6 reading frames on both strands.
#[derive(Clone, Debug)]
pub struct DinucPrefix {
    /// `prefix[b]` = cumulative counts of dinucleotides `(bases[k], bases[k+1])`
    /// for all `0 <= k < b * BLOCK` (clamped at `bases.len() - 1`).
    prefix: Vec<[u32; 16]>,
}

const DINUC_BLOCK: usize = 256;

impl DinucPrefix {
    /// Build a prefix table if `fwd` is clean and long enough to benefit
    /// (`len >= 2 * DINUC_BLOCK`).
    pub fn new(fwd: &Encoded) -> Option<Self> {
        if fwd.has_ambig || fwd.bases.len() < 2 * DINUC_BLOCK {
            return None;
        }
        let bases = &fwd.bases;
        let n = bases.len();
        let n_blocks = n / DINUC_BLOCK;
        let mut prefix = Vec::with_capacity(n_blocks + 1);
        let mut acc = [0u32; 16];
        prefix.push(acc);
        for b in 0..n_blocks {
            let lo = b * DINUC_BLOCK;
            let hi = ((b + 1) * DINUC_BLOCK).min(n - 1);
            let mut prev = bases[lo] as usize & 3;
            for &next_b in &bases[lo + 1..=hi] {
                let u = next_b as usize & 3;
                acc[(prev << 2) | u] += 1;
                prev = u;
            }
            prefix.push(acc);
        }
        Some(DinucPrefix { prefix })
    }

    /// Exact [`OrfLocalCounts`] for span `[begin, body_end)` on `strand`
    /// (`Strand::Forward` or `Strand::Reverse` in strand coordinates), given
    /// the contig's forward-strand `bases`.
    #[inline]
    pub fn span_counts(&self, bases: &[u8], reverse: bool, begin: usize, body_end: usize, stop_codon: Option<usize>) -> OrfLocalCounts {
        let n = bases.len();
        let (a, b) = if reverse { (n - body_end, n - begin) } else { (begin, body_end) };
        if a >= b {
            return OrfLocalCounts { cnt: [0; 4], di: [[0; 4]; 4], stop_codon: stop_codon.map(|c| c as u8) };
        }
        let mut di16 = [0u32; 16];
        let last_k = b - 1;
        let blk_lo = a.div_ceil(DINUC_BLOCK);
        let blk_hi = last_k / DINUC_BLOCK;
        if blk_hi > blk_lo {
            let p_lo = &self.prefix[blk_lo];
            let p_hi = &self.prefix[blk_hi];
            for i in 0..16 {
                di16[i] = p_hi[i] - p_lo[i];
            }
            let head_end = blk_lo * DINUC_BLOCK;
            if a < head_end {
                let mut prev = bases[a] as usize & 3;
                for &bc in &bases[a + 1..=head_end] {
                    let u = bc as usize & 3;
                    di16[(prev << 2) | u] += 1;
                    prev = u;
                }
            }
            let tail_start = blk_hi * DINUC_BLOCK;
            if tail_start < last_k {
                let mut prev = bases[tail_start] as usize & 3;
                for &bc in &bases[tail_start + 1..=last_k] {
                    let u = bc as usize & 3;
                    di16[(prev << 2) | u] += 1;
                    prev = u;
                }
            }
        } else if a < last_k {
            let mut prev = bases[a] as usize & 3;
            for &bc in &bases[a + 1..=last_k] {
                let u = bc as usize & 3;
                di16[(prev << 2) | u] += 1;
                prev = u;
            }
        }
        let mut cnt_fwd = [
            di16[0] + di16[1] + di16[2] + di16[3],
            di16[4] + di16[5] + di16[6] + di16[7],
            di16[8] + di16[9] + di16[10] + di16[11],
            di16[12] + di16[13] + di16[14] + di16[15],
        ];
        cnt_fwd[bases[last_k] as usize & 3] += 1;
        if !reverse {
            let di = [
                [di16[0], di16[1], di16[2], di16[3]],
                [di16[4], di16[5], di16[6], di16[7]],
                [di16[8], di16[9], di16[10], di16[11]],
                [di16[12], di16[13], di16[14], di16[15]],
            ];
            OrfLocalCounts { cnt: cnt_fwd, di, stop_codon: stop_codon.map(|c| c as u8) }
        } else {
            let cnt = [cnt_fwd[3], cnt_fwd[2], cnt_fwd[1], cnt_fwd[0]];
            let di = std::array::from_fn(|x| std::array::from_fn(|y| di16[((3 - y) << 2) | (3 - x)]));
            OrfLocalCounts { cnt, di, stop_codon: stop_codon.map(|c| c as u8) }
        }
    }
}

/// Background codon-chain log-likelihood of a contig (both strands, averaged
/// across all six reading frames and normalized to `fwd.len()` bases).
///
/// Exact reverse-complement invariant, and matches the background denominator
/// of [`CodingModel`] so `bg_log_lik + dp_score` gives a consistent joint
/// log-likelihood for comparing models across a bank.
pub fn bg_log_lik_encoded(fwd: &Encoded, rev: &Encoded, codon_lp: &[f64; 64], trans_lp: &[f64; N_HEXAMERS]) -> f64 {
    let mut ll = 0.0;
    let mut codons_scored = 0usize;
    for seq in [fwd, rev] {
        let n = seq.len();
        if n < 3 {
            continue;
        }
        for frame in 0..3 {
            let mut i = frame;
            let mut prev: Option<usize> = None;
            while i + 3 <= n {
                let c = seq.codons[i];
                if c != crate::code::NO_CODON {
                    let cu = c as usize;
                    ll += match prev {
                        None => codon_lp[cu],
                        Some(p) => trans_lp[(p << 6) | cu],
                    };
                    codons_scored += 1;
                    prev = Some(cu);
                } else {
                    prev = None;
                }
                i += 3;
            }
        }
    }
    if codons_scored == 0 {
        0.0
    } else {
        // Average per-base log-likelihood across all 6 frames, times contig length.
        ll / (3.0 * codons_scored as f64) * fwd.len() as f64
    }
}

/// Log-likelihood ratios, coding against background, of a first-order
/// Markov chain on codons, optionally mixed with a local-dinucleotide
/// stop-free atypical class.
#[derive(Clone, Debug)]
pub struct CodingModel {
    /// Per codon (0..64): `ln P(c)`.
    codon_llr: Box<[f64; 64]>,
    /// Per hexamer (see [`hexamer_index`]), codons `c c'`: `ln P(c' | c)`.
    transition_llr: Box<[f64; N_HEXAMERS]>,
    /// Genome background base and dinucleotide probabilities, for smoothing
    /// the local stop-free model.
    bg_bases: [f64; 4],
    bg_dinucs: [[f64; 4]; 4],
    /// Stop codons of the active genetic code (populated when stop-free is on).
    stops: [bool; 64],
    ln_pi: f64,
    ln_1m_pi: f64,
}

impl CodingModel {
    /// A model with the given ratios, per codon and per hexamer (for tests
    /// and experiments).
    pub fn from_llr(codon_llr: Vec<f64>, transition_llr: Vec<f64>) -> Self {
        assert_eq!(codon_llr.len(), 64);
        assert_eq!(transition_llr.len(), N_HEXAMERS);
        CodingModel {
            codon_llr: codon_llr.try_into().expect("64 codons"),
            transition_llr: transition_llr.try_into().expect("4096 hexamers"),
            bg_bases: [0.25; 4],
            bg_dinucs: [[0.25; 4]; 4],
            stops: [false; 64],
            ln_pi: 0.0,
            ln_1m_pi: f64::NEG_INFINITY,
        }
    }

    /// Enable the local-dinucleotide stop-free atypical coding class with
    /// typical-class mixture weight `pi` under `code`.
    pub fn set_stopfree(&mut self, code: &GeneticCode, pi: f64) {
        let pi = pi.clamp(1e-9, 1.0 - 1e-12);
        for (c, s) in self.stops.iter_mut().enumerate() {
            *s = code.is_stop(c);
        }
        self.ln_pi = pi.ln();
        self.ln_1m_pi = (1.0 - pi).ln();
    }

    /// The typical-class mixture weight `pi`, or `None` without a stop-free
    /// class.
    pub fn typical_share(&self) -> Option<f64> {
        self.ln_1m_pi.is_finite().then(|| self.ln_pi.exp())
    }

    /// The ratio of codon `c` as the first of a stretch.
    pub fn codon_llr(&self, c: usize) -> f64 {
        self.codon_llr[c]
    }

    /// The ratio of the transition between the codons of hexamer `h`.
    pub fn transition_llr(&self, h: usize) -> f64 {
        self.transition_llr[h]
    }

    /// Per-codon stop-free LLR `-ln(1 - P_dinuc(stop))` of `seq[begin..body_end]`
    /// under its own base and dinucleotide composition (smoothed towards the
    /// genome background by [`LOCAL_PRIOR`]).
    pub fn local_stopfree_rate(&self, seq: &[u8], begin: usize, body_end: usize, code: &GeneticCode) -> f64 {
        self.local_stopfree_rate_encoded(&Encoded::new(&seq[begin..body_end]), 0, body_end - begin, code)
    }

    /// As [`Self::local_stopfree_rate`], on an encoded sequence.
    pub fn local_stopfree_rate_encoded(&self, seq: &Encoded, begin: usize, body_end: usize, code: &GeneticCode) -> f64 {
        let stops = std::array::from_fn(|c| code.is_stop(c));
        self.local_stopfree_rate_with_stops(seq, begin, body_end, &stops)
    }

    /// As [`Self::local_stopfree_rate_encoded`], also returning the local
    /// dinucleotide probability of `stop_codon` (if `Some`), so the stop-free
    /// branch in generative mode scores its stop against the same local
    /// background rather than the genome-wide one.
    pub fn local_stopfree_and_stop_prob(&self, seq: &Encoded, begin: usize, body_end: usize, code: &GeneticCode, stop_codon: Option<usize>) -> (f64, f64) {
        let stops = std::array::from_fn(|c| code.is_stop(c));
        self.local_stopfree_stats(seq, begin, body_end, &stops, stop_codon)
    }

    fn local_stopfree_rate_with_stops(&self, seq: &Encoded, begin: usize, body_end: usize, stops: &[bool; 64]) -> f64 {
        self.local_stopfree_stats(seq, begin, body_end, stops, None).0
    }

    /// As [`Self::local_stopfree_and_stop_prob`], from precomputed
    /// [`OrfLocalCounts`] and [`StopCodons`] (iterating only over the 2–3 stop
    /// codons and using pure-Rust `-ln(1 - p_stop)`).
    #[inline]
    pub fn local_stopfree_from_counts_fast(&self, lc: &OrfLocalCounts, stops: &StopCodons) -> (f64, f64) {
        let inv_tot = 1.0 / ((lc.cnt[0] + lc.cnt[1] + lc.cnt[2] + lc.cnt[3]) as f64 + LOCAL_PRIOR);
        let p: [f64; 4] = std::array::from_fn(|b| (lc.cnt[b] as f64 + LOCAL_PRIOR * self.bg_bases[b]) * inv_tot);
        let trans: [[f64; 4]; 4] = std::array::from_fn(|a| {
            let inv_row = 1.0 / ((lc.di[a][0] + lc.di[a][1] + lc.di[a][2] + lc.di[a][3]) as f64 + LOCAL_PRIOR);
            std::array::from_fn(|b| (lc.di[a][b] as f64 + LOCAL_PRIOR * self.bg_dinucs[a][b]) * inv_row)
        });
        let mut p_stop = 0.0;
        for &sc in stops.as_slice() {
            let c = sc as usize;
            let (b0, b1, b2) = (c >> 4, (c >> 2) & 3, c & 3);
            p_stop += p[b0] * trans[b0][b1] * trans[b1][b2];
        }
        let p_this_stop = lc.stop_codon.map_or(0.0, |c| {
            let c = c as usize;
            let (b0, b1, b2) = (c >> 4, (c >> 2) & 3, c & 3);
            p[b0] * trans[b0][b1] * trans[b1][b2]
        });
        (fast_neg_ln_1m(p_stop), p_this_stop)
    }

    /// As [`Self::local_stopfree_and_stop_prob`], from precomputed
    /// [`OrfLocalCounts`] and stop-codon table (for evaluating many bank models
    /// without re-scanning ORF bases).
    #[inline]
    pub fn local_stopfree_from_counts(&self, lc: &OrfLocalCounts, stops: &[bool; 64]) -> (f64, f64) {
        let mut codons = [0u8; 4];
        let mut len = 0;
        for (c, &is_stop) in stops.iter().enumerate() {
            if is_stop {
                codons[len] = c as u8;
                len += 1;
            }
        }
        self.local_stopfree_from_counts_fast(lc, &StopCodons { codons, len })
    }

    fn local_stopfree_stats(&self, seq: &Encoded, begin: usize, body_end: usize, stops: &[bool; 64], stop_codon: Option<usize>) -> (f64, f64) {
        let lc = OrfLocalCounts::from_span(seq, begin, body_end, stop_codon);
        self.local_stopfree_from_counts(&lc, stops)
    }

    /// Per-ORF suffix scores: typical chain plus (when enabled) local
    /// dinucleotide stop-free rate.
    pub fn orf_suffix_scores(&self, seq: &[u8], begin: usize, body_end: usize) -> OrfSuffixScores {
        self.orf_suffix_scores_encoded(&Encoded::new(&seq[begin..body_end]), 0, body_end - begin)
    }

    /// As [`Self::orf_suffix_scores`], on an encoded sequence.
    pub fn orf_suffix_scores_encoded(&self, seq: &Encoded, begin: usize, body_end: usize) -> OrfSuffixScores {
        self.orf_suffix_scores_in(seq, begin, body_end, Vec::new())
    }

    /// As [`Self::orf_suffix_scores_encoded`], the typical-chain scores
    /// written into `typical` (its contents replaced, its memory reused).
    pub fn orf_suffix_scores_in(&self, seq: &Encoded, begin: usize, body_end: usize, mut typical: Vec<f64>) -> OrfSuffixScores {
        self.suffix_scores_into(seq, begin, body_end, &mut typical);
        if !self.ln_1m_pi.is_finite() {
            return OrfSuffixScores::plain(typical);
        }
        let sf_rate = self.local_stopfree_rate_with_stops(seq, begin, body_end, &self.stops);
        OrfSuffixScores { typical, sf_rate, sf_stop_adj: 0.0, ln_pi: self.ln_pi, ln_1m_pi: self.ln_1m_pi }
    }

    /// As [`Self::orf_suffix_scores_in`], using a precomputed local stop-free
    /// rate `sf_rate` and optional stop-codon background adjustment
    /// `sf_stop_adj` (both invariant across EM rounds).
    pub fn orf_suffix_scores_with_rate(&self, seq: &Encoded, begin: usize, body_end: usize, sf_rate: f64, sf_stop_adj: f64, mut typical: Vec<f64>) -> OrfSuffixScores {
        self.suffix_scores_into(seq, begin, body_end, &mut typical);
        if !self.ln_1m_pi.is_finite() {
            return OrfSuffixScores::plain(typical);
        }
        OrfSuffixScores { typical, sf_rate, sf_stop_adj, ln_pi: self.ln_pi, ln_1m_pi: self.ln_1m_pi }
    }

    /// Typical-chain coding score of `seq[begin..body_end]` (equal to
    /// `suffix_scores_encoded(seq, begin, body_end)[0]`), without allocating.
    pub fn score_span_encoded(&self, seq: &Encoded, begin: usize, body_end: usize) -> f64 {
        debug_assert_eq!((body_end - begin) % 3, 0);
        let n = (body_end - begin) / 3;
        if n == 0 {
            return 0.0;
        }
        let codons = &seq.codons[begin..body_end - 2];
        let (codon_llr, transition_llr) = (&*self.codon_llr, &*self.transition_llr);
        let mut transitions = 0.0;
        if !seq.has_ambig {
            let mut idx = 3 * (n - 1);
            let mut b = codons[idx] as usize & 63;
            for _ in 0..n - 1 {
                idx -= 3;
                let a = codons[idx] as usize & 63;
                transitions += transition_llr[(a << 6) | b];
                b = a;
            }
            return transitions + codon_llr[b];
        }
        let mut idx = 3 * (n - 1);
        let mut b = codons[idx];
        for _ in 0..n - 1 {
            idx -= 3;
            let a = codons[idx];
            if (a | b) & crate::code::NO_CODON == 0 {
                transitions += transition_llr[((a as usize & 63) << 6) | (b as usize & 63)];
            }
            b = a;
        }
        transitions + if b == crate::code::NO_CODON { 0.0 } else { codon_llr[b as usize & 63] }
    }

    /// Coding scores of the genes ending at `body_end` and starting at each
    /// codon of `[begin, body_end)`: element `k` is the ratio of the codons
    /// at `begin + 3k`, `begin + 3k + 3`, … up to `body_end`, i.e. the ratio
    /// of the first plus those of the transitions after it. An ambiguous
    /// codon, or a transition to or from one, scores zero. Has
    /// `(body_end - begin) / 3 + 1` elements, the last (an empty gene) zero.
    /// `body_end - begin` must be a multiple of 3.
    pub fn suffix_scores(&self, seq: &[u8], begin: usize, body_end: usize) -> Vec<f64> {
        self.suffix_scores_encoded(&Encoded::new(&seq[begin..body_end]), 0, body_end - begin)
    }

    /// As [`Self::suffix_scores`], on an encoded sequence.
    pub fn suffix_scores_encoded(&self, seq: &Encoded, begin: usize, body_end: usize) -> Vec<f64> {
        let mut out = Vec::new();
        self.suffix_scores_into(seq, begin, body_end, &mut out);
        out
    }

    /// As [`Self::suffix_scores_encoded`], into `out` (its contents
    /// replaced).
    pub fn suffix_scores_into(&self, seq: &Encoded, begin: usize, body_end: usize, out: &mut Vec<f64>) {
        debug_assert_eq!((body_end - begin) % 3, 0);
        let n = (body_end - begin) / 3;
        out.clear();
        out.resize(n + 1, 0.0);
        if n == 0 {
            return;
        }
        // The codons of the body, `codons[3k]` the k-th.
        let codons = &seq.codons[begin..body_end - 2];
        let (codon_llr, transition_llr) = (&*self.codon_llr, &*self.transition_llr);
        let mut transitions = 0.0;
        let mut idx = 3 * (n - 1);
        if !seq.has_ambig {
            let mut b = codons[idx] as usize & 63;
            out[n - 1] = codon_llr[b];
            for k in (0..n - 1).rev() {
                idx -= 3;
                let a = codons[idx] as usize & 63;
                transitions += transition_llr[(a << 6) | b];
                out[k] = transitions + codon_llr[a];
                b = a;
            }
            return;
        }
        let mut b = codons[idx];
        out[n - 1] = if b == crate::code::NO_CODON { 0.0 } else { codon_llr[b as usize & 63] };
        for k in (0..n - 1).rev() {
            idx -= 3;
            let a = codons[idx];
            if (a | b) & crate::code::NO_CODON == 0 {
                transitions += transition_llr[((a as usize & 63) << 6) | (b as usize & 63)];
            }
            out[k] = transitions + if a == crate::code::NO_CODON { 0.0 } else { codon_llr[a as usize & 63] };
            b = a;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the definition, gene by gene: count the others, normalize over
    /// sense codons, sum the gene's log ratios.
    #[test]
    fn held_out_llr_leaves_each_gene_out() {
        let code = GeneticCode::new(11).unwrap();
        let genes: Vec<Encoded> = [&b"ATGGCTGCTAAAGCTGCTAAAGCT"[..], b"ATGGCTGCTAAAAAAGCTNCTGCTGCT", b"GTGAAAGCTGCTTAAGCTAAA", b"ATG"]
            .iter()
            .map(|s| Encoded::new(s))
            .collect();
        let mut bg = HexamerCounts::new();
        bg.add_background(b"ATGGCTGCTAAAGCTGCTAAAGCTTTGACCATTTAAGCGAGCAAATTT");
        let spans: Vec<(&Encoded, usize, usize)> = genes.iter().map(|g| (g, 0, g.bases.len())).collect();

        let transitions = |g: &Encoded| -> Vec<(usize, usize)> {
            let codons: Vec<Option<usize>> = (0..g.bases.len() / 3).map(|k| g.codon(3 * k)).collect();
            codons.windows(2).filter_map(|w| Some((w[0]?, w[1]?))).filter(|&(a, b)| !code.is_stop(a) && !code.is_stop(b)).collect()
        };
        let mut expected = 0.0;
        for (i, g) in genes.iter().enumerate() {
            let others: Vec<(usize, usize)> =
                genes.iter().enumerate().filter(|&(j, _)| j != i).flat_map(|(_, o)| transitions(o)).collect();
            for (a, b) in transitions(g) {
                let n_ab = others.iter().filter(|&&t| t == (a, b)).count() as f64;
                let n_a = others.iter().filter(|t| t.0 == a).count() as f64;
                let b_a: u64 = (0..64).filter(|&d| !code.is_stop(d)).map(|d| bg.background[(a << 6) | d]).sum();
                let p = (n_ab + 1.0) / (n_a + 61.0);
                let q = (bg.background[(a << 6) | b] as f64 + 1.0) / (b_a as f64 + 61.0);
                expected += (p / q).ln();
            }
        }
        let got = bg.held_out_llr(&spans, &code);
        assert!((got - expected).abs() < 1e-6, "{got} {expected}");
        assert_eq!(bg.held_out_llr(&[], &code), 0.0);
        assert_eq!(bg.held_out_llr(&spans[3..], &code), 0.0, "one codon has no transition");
    }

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
        // Pseudocounts: 64 hexamers begin with each codon.
        // ATG: 1 + 64 coding, 0 + 64 background.
        let atg = codon_index(b"ATG", 0).unwrap();
        let llr_atg = (65.0 / tc).ln() - (64.0 / tb).ln();
        assert!((m.codon_llr(atg) - llr_atg).abs() < 1e-12);
        // AAA: 1 + 64 coding (AAACCC), 3 + 64 background.
        assert!((m.codon_llr(0) - ((65.0 / tc).ln() - (67.0 / tb).ln())).abs() < 1e-12);
        // Transition ATG -> AAA: the hexamer ratio less that of ATG.
        let h = hexamer_index(b"ATGAAA", 0).unwrap();
        let hexamer = (2.0 / tc).ln() - (1.0 / tb).ln();
        assert!((m.transition_llr(h) - (hexamer - llr_atg)).abs() < 1e-12);
    }

    #[test]
    fn suffix_scores_sum_codon_and_transitions() {
        // Ratio 1 for codons and transitions out of codons starting with A,
        // else 0: easy to sum by hand.
        let codon = (0..64).map(|c| if c >> 4 == 0 { 1.0 } else { 0.0 }).collect();
        let transition = (0..N_HEXAMERS).map(|h| if h >> 10 == 0 { 1.0 } else { 0.0 }).collect();
        let m = CodingModel::from_llr(codon, transition);
        // Codons: ATG CCC AAA ANA GGG | stop. Transitions: ATG→CCC (1),
        // CCC→AAA (0), AAA→ANA and ANA→GGG (ambiguous: 0). First codons:
        // ATG 1, CCC 0, AAA 1, ANA 0 (ambiguous), GGG 0.
        let seq = b"ATGCCCAAAANAGGGTAA";
        let s = m.suffix_scores(seq, 0, 15);
        assert_eq!(s, vec![2.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        // Four AAA codons: three transitions after the first, plus the first.
        let s = m.suffix_scores(b"AAAAAAAAAAAA", 0, 12);
        assert_eq!(s, vec![4.0, 3.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn scores_are_chain_log_likelihood_ratios() {
        // A trained model's score of a stretch is ln P_coding - ln P_background
        // of its codons under each Markov chain, computed here from the counts.
        let mut c = HexamerCounts::new();
        c.add_background(b"ACGTTGCAAGCTTACGGATCCATGAAACCCGGGTTT");
        c.add_coding(b"ATGAAACCCGGGTTTTAA", 0, 15);
        c.add_coding(b"ATGCCCAAAGGGTAA", 0, 12);
        let m = c.model();
        let chain = |counts: &[u64], codons: &[usize]| {
            let total = counts.iter().sum::<u64>() as f64 + N_HEXAMERS as f64;
            let first = |a: usize| (0..64).map(|b| counts[a << 6 | b] as f64 + 1.0).sum::<f64>();
            let mut lp = (first(codons[0]) / total).ln();
            for w in codons.windows(2) {
                lp += ((counts[w[0] << 6 | w[1]] as f64 + 1.0) / first(w[0])).ln();
            }
            lp
        };
        let seq = b"ATGAAAGGGCCCTTT";
        let codons: Vec<usize> = (0..5).map(|k| codon_index(seq, 3 * k).unwrap()).collect();
        let s = m.suffix_scores(seq, 0, 15);
        for k in 0..5 {
            let expect = chain(&c.coding, &codons[k..]) - chain(&c.background, &codons[k..]);
            assert!((s[k] - expect).abs() < 1e-9, "{k}: {} vs {expect}", s[k]);
        }
    }

    #[test]
    fn stopfree_rate_and_mixture_shared_drop() {
        let mut c = HexamerCounts::new();
        c.add_background(b"ACGTACGTACGTACGTACGTACGT");
        let mut m = c.model();
        let t11 = GeneticCode::new(11).unwrap();
        let t4 = GeneticCode::new(4).unwrap();
        let at_rich = b"ATATAATATTATATAAATATATAA".repeat(5);
        let gc_rich = b"GCGCCGCGGCGCGCGCGCGCCGCG".repeat(5);
        // AT-rich sequence has a much higher expected stop rate than GC-rich,
        // and table 11 (3 stops) higher than table 4 (2 stops).
        let r_at_11 = m.local_stopfree_rate(&at_rich, 0, at_rich.len(), &t11);
        let r_gc_11 = m.local_stopfree_rate(&gc_rich, 0, gc_rich.len(), &t11);
        let r_at_4 = m.local_stopfree_rate(&at_rich, 0, at_rich.len(), &t4);
        assert!(r_at_11 > r_gc_11 * 3.0, "{r_at_11} vs {r_gc_11}");
        assert!(r_at_11 > r_at_4, "{r_at_11} vs {r_at_4}");

        // Exact shared_drop: S_mix(all) - S_mix(unshared).
        m.set_stopfree(&t11, 0.95);
        let oss = OrfSuffixScores {
            typical: vec![-20.0, -15.0, -10.0, -5.0, 0.0],
            sf_rate: 0.1,
            sf_stop_adj: 0.0,
            ln_pi: 0.95f64.ln(),
            ln_1m_pi: 0.05f64.ln(),
        };
        // Full gene of 4 codons (first=0): stopfree dominates (-20 vs +0.4).
        let full = oss.score_at(0);
        assert!((full - (0.05f64.ln() + 0.4)).abs() < 1e-6, "{full}");
        // Dropping 2 codons at 3' end leaves 2 codons (typ -10, sf +0.2).
        let drop_3p = oss.shared_drop(0, 2, true);
        let expect_un = log_sum_exp2(0.95f64.ln() - 10.0, 0.05f64.ln() + 0.2);
        assert!((drop_3p - (full - expect_un)).abs() < 1e-9);
        // Dropping all 4 codons leaves empty (score 0.0).
        assert!((oss.shared_drop(0, 4, false) - full).abs() < 1e-9);
        // Plain (no stopfree) reproduces exact typical differences.
        let plain = OrfSuffixScores::plain(vec![10.0, 7.0, 3.0, 1.0, 0.0]);
        assert!((plain.shared_drop(1, 2, true) - 3.0).abs() < 1e-12);
        assert!((plain.shared_drop(1, 2, false) - 6.0).abs() < 1e-12);

        // score_span_encoded matches suffix_scores_encoded[0], and fast
        // log_sum_exp2 / sigmoid_fast stay within tight bounds across [0, 30].
        let enc = Encoded::new(b"ATGAAAGGGCCCTTT");
        assert_eq!(m.score_span_encoded(&enc, 0, 15).to_bits(), m.suffix_scores_encoded(&enc, 0, 15)[0].to_bits());
        assert_eq!(m.score_span_encoded(&enc, 0, 0), 0.0);
        for (a, b) in [(0.0, 0.0), (10.0, -30.0), (-30.0, 10.0), (10.0, 10.0 - 20.0), (10.0, 10.0 - 19.9), (5.0, 4.97), (5.0, f64::NEG_INFINITY), (f64::NEG_INFINITY, 5.0)] {
            let direct = if b == f64::NEG_INFINITY {
                a
            } else if a == f64::NEG_INFINITY {
                b
            } else {
                let mx = a.max(b);
                mx + ((a - mx).exp() + (b - mx).exp()).ln()
            };
            assert!((log_sum_exp2(a, b) - direct).abs() < 1e-8, "{a} {b}: {} vs {direct}", log_sum_exp2(a, b));
        }
        for step in 0..=2500 {
            let d = step as f64 * 0.01;
            let sp_ref = (1.0 + (-d).exp()).ln();
            assert!((softplus_neg(d) - sp_ref).abs() < 1e-8, "d={d}: {} vs {sp_ref}", softplus_neg(d));
            let sig_ref = 1.0 / (1.0 + (-d).exp());
            assert!((sigmoid_fast(d) - sig_ref).abs() < 1e-6, "d={d}: {} vs {sig_ref}", sigmoid_fast(d));
            assert_eq!(sigmoid_fast(d) + sigmoid_fast(-d), 1.0);
        }
        for &x in &[1e-12, 1e-6, 0.001, 0.25, 0.5, 1.0, 1.0039, 1.5, 1.9999, 2.0, 7.3, 1234.5, 1e12] {
            let got = fast_ln(x);
            let want = x.ln();
            assert!((got - want).abs() < 1e-12, "fast_ln({x})={got} vs {want}");
        }
        // local_stopfree_and_stop_prob: TAA is much rarer in GC-rich than AT-rich sequence.
        let taa = codon_index(b"TAA", 0).unwrap();
        let (r_at2, p_taa_at) = m.local_stopfree_and_stop_prob(&Encoded::new(&at_rich), 0, at_rich.len(), &t11, Some(taa));
        let (r_gc2, p_taa_gc) = m.local_stopfree_and_stop_prob(&Encoded::new(&gc_rich), 0, gc_rich.len(), &t11, Some(taa));
        assert!((r_at2 - r_at_11).abs() < 1e-12 && (r_gc2 - r_gc_11).abs() < 1e-12);
        assert!(p_taa_at > p_taa_gc * 10.0, "{p_taa_at} vs {p_taa_gc}");
        // sf_stop_adj shifts the stop-free branch only.
        let oss_adj = OrfSuffixScores { sf_stop_adj: -2.0, ..oss.clone() };
        assert!((oss_adj.score_at(0) - (0.05f64.ln() + 0.4 - 2.0)).abs() < 1e-5);

        // BgContigCounts and OrfLocalCounts match direct paths.
        let fwd = Encoded::new(&at_rich);
        let rev = Encoded::new(&gc_rich);
        let (clp, tlp) = c.bg_chain();
        let mut scratch = Box::new([0u32; N_HEXAMERS]);
        let bgc = BgContigCounts::from_encoded(&fwd, &rev, &mut scratch);
        assert!(scratch.iter().all(|&x| x == 0), "scratch must be zeroed");
        let ll_direct = bg_log_lik_encoded(&fwd, &rev, &clp, &tlp);
        let ll_cached = bgc.log_lik(&clp, &tlp);
        assert!((ll_direct - ll_cached).abs() < 1e-11, "{ll_direct} vs {ll_cached}");

        let lc = OrfLocalCounts::from_span(&fwd, 0, at_rich.len(), Some(taa));
        let stops11 = std::array::from_fn(|k| t11.is_stop(k));
        let (r_c, p_c) = m.local_stopfree_from_counts(&lc, &stops11);
        assert!((r_c - r_at2).abs() < 1e-10, "{r_c} vs {r_at2}");
        assert!((p_c - p_taa_at).abs() < 1e-12, "{p_c} vs {p_taa_at}");

        // add_background_both_strands matches calling add_background_encoded on fwd and rev
        // (both clean and with ambiguous bases).
        for seq in [
            b"ACGTTGCAAGCTTACGGATCCATGAAACCCGGGTTTACGTTGCAAGCTTACGGAT".to_vec(),
            b"ACGTTNGCAAGCTTACGGATCCATGAAACCCGGNNNGTTTACGTTGCAAGCTTA".to_vec(),
        ] {
            let rc = crate::orfs::reverse_complement(&seq);
            let ef = Encoded::new(&seq);
            let er = Encoded::new(&rc);
            let mut c_ref = HexamerCounts::new();
            c_ref.add_background_encoded(&ef);
            c_ref.add_background_encoded(&er);
            let mut c_fast = HexamerCounts::new();
            c_fast.add_background_both_strands(&ef);
            assert_eq!(c_ref.background, c_fast.background);
            assert_eq!(c_ref.bg_bases, c_fast.bg_bases);
            assert_eq!(c_ref.bg_dinucs, c_fast.bg_dinucs);
        }

        // DinucPrefix matches OrfLocalCounts::from_span across block boundaries on both strands.
        let mut rng = 12345u64;
        let long_seq: Vec<u8> = (0..2000)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"ACGT"[((rng >> 33) & 3) as usize]
            })
            .collect();
        let long_rc = crate::orfs::reverse_complement(&long_seq);
        let ef = Encoded::new(&long_seq);
        let er = Encoded::new(&long_rc);
        let dp = DinucPrefix::new(&ef).expect("long clean sequence");
        for &(a, b) in &[(0, 90), (0, 256), (0, 512), (255, 513), (256, 768), (100, 1900), (17, 1733), (1500, 2000)] {
            let ref_f = OrfLocalCounts::from_span(&ef, a, b, Some(taa));
            let got_f = dp.span_counts(&ef.bases, false, a, b, Some(taa));
            assert_eq!((ref_f.cnt, ref_f.di), (got_f.cnt, got_f.di), "fwd {a}..{b}");
            let ref_r = OrfLocalCounts::from_span(&er, a, b, Some(taa));
            let got_r = dp.span_counts(&ef.bases, true, a, b, Some(taa));
            assert_eq!((ref_r.cnt, ref_r.di), (got_r.cnt, got_r.di), "rev {a}..{b}");
        }

        // Conjugate model_adapted with zero observations matches model() identically.
        let empty = HexamerCounts::new();
        let (m_ad, stops_ad, sm_ad) = c.model_adapted(&empty, 15_000.0, &t11);
        let m_base = c.model();
        let stops_base = c.bg_stop_probs(&t11);
        let sm_base = c.coding_start_mass(&t11);
        for k in 0..64 {
            assert!((m_ad.codon_llr(k) - m_base.codon_llr(k)).abs() < 1e-12);
            assert!((stops_ad[k] - stops_base[k]).abs() < 1e-12);
        }
        assert!((sm_ad - sm_base).abs() < 1e-12);
    }
    #[test]
    fn bg_contig_counts_reuse_matches_fresh() {
        let mut h = HexamerCounts::new();
        h.add_background(b"ATGGCTGCTAAAGCTTTTTGGCCACCGGTTAACCGATG");
        let (codon_lp, trans_lp) = h.bg_chain();
        let seqs: &[&[u8]] = &[
            b"ATGGCTGCTAAAGCTGCTTTTTGGCCACCGGTTAACCGGTTAAAGCT",
            b"ATGNNNGCTTAANNNATGCCCGGGTTT",
            b"ATGAA",
            b"",
            b"CCCCCCCCCCCCGGGGGGGGGGGG",
            b"ATGGCTAAAGCTTTT",
        ];
        let mut scratch = [0u32; N_HEXAMERS];
        let mut touched = Vec::new();
        let mut reused = BgContigCounts::default();
        for seq in seqs {
            let fwd = Encoded::new(seq);
            let rev = fwd.reverse_complement();
            let fresh = BgContigCounts::from_encoded(&fwd, &rev, &mut scratch);
            assert!(scratch.iter().all(|&v| v == 0));
            reused.fill_from_encoded(&fwd, &rev, &mut scratch, &mut touched);
            assert!(scratch.iter().all(|&v| v == 0));
            assert_eq!(reused.scale.to_bits(), fresh.scale.to_bits());
            assert_eq!(reused.first_codons, fresh.first_codons);
            assert_eq!(reused.transitions, fresh.transitions);
            assert_eq!(reused.log_lik(&codon_lp, &trans_lp).to_bits(), fresh.log_lik(&codon_lp, &trans_lp).to_bits());
        }
    }

    #[test]
    fn a_circle_is_counted_once_wherever_it_is_cut() {
        let mut state = 4u64;
        for n in [7, 100, 3001] {
            for with_n in [false, true] {
                let seq: Vec<u8> = (0..n)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let r = (state >> 33) as usize;
                        if with_n && r.is_multiple_of(40) { b'N' } else { b"ACGT"[r % 4] }
                    })
                    .collect();
                let mut before: Option<(HexamerCounts, f64)> = None;
                for turn in [0, 1, n / 2, n - 1] {
                    let turned = [&seq[turn..], &seq[..turn]].concat();
                    let unrolled = Encoded::new(&crate::orfs::unroll(&turned, n + 40));
                    let mut counts = HexamerCounts::new();
                    counts.add_background_circle(&unrolled, n);
                    let acgt = 2 * seq.iter().filter(|b| **b != b'N').count() as u64;
                    assert_eq!(counts.bg_bases.iter().sum::<u64>(), acgt);
                    if !with_n {
                        assert_eq!(counts.background.iter().sum::<u64>(), 2 * n as u64);
                        assert_eq!(counts.bg_dinucs.iter().flatten().sum::<u64>(), 2 * n as u64);
                    }
                    // A bank's view of it, under any model.
                    let bg = BgContigCounts::from_circle(&unrolled, &unrolled.reverse_complement(), n, &mut [0; N_HEXAMERS]);
                    let codon_lp: [f64; 64] = std::array::from_fn(|c| -(c as f64) - 1.0);
                    let trans_lp: [f64; N_HEXAMERS] = std::array::from_fn(|h| -((h * 7 % 13) as f64) - 0.5);
                    let ll = bg.log_lik(&codon_lp, &trans_lp);
                    if let Some((c, l)) = &before {
                        assert_eq!((&c.background, c.bg_bases, c.bg_dinucs), (&counts.background, counts.bg_bases, counts.bg_dinucs));
                        assert!((l - ll).abs() < 1e-9 * l.abs().max(1.0), "{l} {ll}");
                    }
                    before = Some((counts, ll));
                }
            }
        }
    }
}
