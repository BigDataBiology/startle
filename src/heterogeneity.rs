//! Per-contig heterogeneity detection and James-Stein Empirical Bayes prior
//! estimation for multi-contig genomes and MAGs.
//!
//! A multi-contig FASTA in genomics mode may contain divergent replicons
//! (plasmids/chromids of distinct GC or codon usage) or MAG contamination.
//! Rather than testing contigs against an i.i.d. multinomial null (which
//! rejects normal bacterial chromosomes due to local operons and genomic
//! islands), we estimate each genome's own intra-contig biological dispersion
//! `α(L)` at the matching length scale via Kleinman's weighted Dirichlet-
//! multinomial method of moments, then compute exact Dirichlet-multinomial
//! log-Bayes-factors (`H1: independent Dir(1)` vs `H0: host Dir(α · p_host)`)
//! across three axes:
//!
//! 1. Canonical 4-mer sequence composition (`D = 136`, strand-symmetric;
//!    sensitive even when genes are truncated by a wrong translation table).
//! 2. In-frame coding sense-codon usage (`D ≤ 64`; separates same-GC foreign
//!    phyla via synonymous codon and amino-acid bias).
//! 3. Confident start-codon (`[ATG, GTG, TTG]`) and 30-bp upstream context
//!    usage (catches motif/leaderless shifts).
//!
//! Integrating out the discordant contig fraction `π ∈ (0, 1)` on a uniform
//! grid (as in [`crate::recoding`]) yields a genome-level log-Bayes-factor and
//! per-contig posterior discordance probability `p_discordant`. The model has no
//! tuned threshold, but estimating the dispersion takes some fixed settings (the
//! constants below), and a contig is treated as discordant if that is the more
//! likely ([`ContigFit::is_discordant`]).

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::baseline::Gene;
use crate::code::{Encoded, GeneticCode, NO_BASE};
use crate::coding::{HexamerCounts, log_sum_exp2};
use crate::context::{ContextCounts, UP as CTX_UP};
use crate::length::LengthCounts;
use crate::model::{EmpiricalPrior, TrainedModel};
use crate::orfs::Strand;
use crate::recoding::ln_gamma;
use crate::starts::{self, StartCounts};

/// Number of canonical (reverse-complement folded) 4-mers: `(256 + 16) / 2`.
pub const N_CANON_4MERS: usize = 136;

/// Grid resolution for integrating out the discordant share `π ∈ (0, 1)`.
const PI_GRID: usize = 100;

// The settings below go into the estimate of the host's own dispersion. On
// simulated MAGs (clean and contaminated) none changes the gene calls much; those
// of the block sizes move how many contigs count as discordant (larger blocks for
// short contigs: more contaminants found, and more host contigs flagged). See
// `docs/model-history.md`, "How much the fixed settings matter".

/// Most rounds of re-estimating the host from the contigs' posteriors.
const HOST_ITERATIONS: usize = 6;

/// Contigs less likely than this to be the host do not count towards the
/// host's dispersion within contigs (the others count by that probability).
const MIN_HOST_WEIGHT: f64 = 0.05;

/// Contigs at least this likely to be the host set the block size (its longest
/// contig, and how many are long enough to halve).
const BLOCK_HOST_WEIGHT: f64 = 0.25;

/// Contigs at least this likely to be the host are compared with each other when
/// none is long enough to be cut into blocks.
const FALLBACK_HOST_WEIGHT: f64 = 0.5;

/// Smallest length bucket (bp): shorter contigs share it.
const MIN_BUCKET: usize = 2048;

/// Smallest block (bp) that host contigs are cut into.
const MIN_BLOCK: usize = 1024;

/// Host contigs long enough to halve needed to use half-length blocks
/// (otherwise quarters).
const MIN_HALVED_CONTIGS: usize = 4;

/// Dirichlet concentrations used when neither blocks nor contigs give a
/// dispersion to estimate (fewer than two with data): of the 4-mers, of the
/// codons, and of the start codons and start context. For tiny inputs only: no
/// test set reaches them.
const FALLBACK_ALPHA_4MERS: f64 = 10_000.0;
const FALLBACK_ALPHA_CODONS: f64 = 2_000.0;
const FALLBACK_ALPHA_STARTS: f64 = 500.0;

/// Per-contig fit diagnostics against the bulk (host) genome model.
#[derive(Clone, Debug)]
pub struct ContigFit {
    /// Contig length in bp.
    pub len: usize,
    /// Contig GC fraction.
    pub gc: f64,
    /// Number of genes called on this contig.
    pub genes: usize,
    /// Fraction of contig bases covered by called genes.
    pub coding_density: f64,
    /// Canonical 4-mer composition log-Bayes-factor (`ln P(H1) - ln P(H0)`).
    pub bf_comp: f64,
    /// Coding sense-codon log-Bayes-factor (`0.0` if no coding codons).
    pub bf_coding: f64,
    /// Start-codon + upstream context log-Bayes-factor (`0.0` if no starts).
    pub bf_start: f64,
    /// Combined Bayesian model-averaged log-Bayes-factor.
    pub log_bf: f64,
    /// Posterior probability that this contig is discordant with the bulk model.
    pub p_discordant: f64,
    /// Whether per-contig Empirical Bayes adaptation changed this contig's calls.
    pub adapted: bool,
}

impl ContigFit {
    /// Whether the contig more likely does not match the host than does.
    pub fn is_discordant(&self) -> bool {
        self.p_discordant > 0.5
    }
}

/// Genome-wide contig heterogeneity summary.
#[derive(Clone, Debug)]
pub struct Heterogeneity {
    /// Genome-level log-Bayes-factor for a mixed (heterogeneous) genome vs a
    /// single homogeneous model (`ln P(mixed) - ln P(homogeneous)`).
    pub genome_log_bf: f64,
    /// Posterior expected fraction of discordant contigs.
    pub discordant_share: f64,
    /// Posterior expected fraction of bases in discordant contigs.
    pub discordant_base_share: f64,
    /// Per-contig fit diagnostics aligned with the input contigs.
    pub contigs: Vec<ContigFit>,
}

/// Precomputed per-contig gene-derived observations for heterogeneity analysis.
pub(crate) struct ContigObs<'a> {
    pub enc_fwd: &'a Encoded,
    pub enc_rev: &'a Encoded,
    pub genes: &'a [Gene],
    /// Confident start-codon counts `[ATG, GTG, TTG]` per gene with `(midpoint_bp, start_idx)`.
    pub start_events: Vec<(usize, usize)>,
    /// Confident upstream context base indices (`[u8; CTX_UP]`, `>= 4` = missing) with `midpoint_bp`.
    pub ctx_events: Vec<(usize, [u8; CTX_UP])>,
}

/// Per-gene confident start/context event lists `(midpoint_bp, value)`.
pub(crate) type StartEvents = (Vec<(usize, usize)>, Vec<(usize, [u8; CTX_UP])>);

/// Lookup table mapping each 4-mer `0..256` to its canonical index `0..136`.
fn canon_4mer_map() -> &'static [u8; 256] {
    static MAP: OnceLock<[u8; 256]> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut out = [0u8; 256];
        let mut id_by_min = [u8::MAX; 256];
        let mut next = 0u8;
        for (k, slot) in out.iter_mut().enumerate() {
            let mut rc = 0usize;
            let mut t = k;
            for _ in 0..4 {
                rc = (rc << 2) | (3 - (t & 3));
                t >>= 2;
            }
            let c = k.min(rc);
            if id_by_min[c] == u8::MAX {
                id_by_min[c] = next;
                next += 1;
            }
            *slot = id_by_min[c];
        }
        debug_assert_eq!(next as usize, N_CANON_4MERS);
        out
    })
}

/// Count canonical 4-mers on an encoded base slice.
fn count_4mers(bases: &[u8]) -> [f64; N_CANON_4MERS] {
    let cmap = canon_4mer_map();
    let mut cnt = [0.0f64; N_CANON_4MERS];
    let mut idx = 0usize;
    let mut run = 0usize;
    for &b in bases {
        if b & NO_BASE != 0 {
            run = 0;
            idx = 0;
            continue;
        }
        idx = ((idx << 2) | (b as usize)) & 0xff;
        run += 1;
        if run >= 4 {
            cnt[cmap[idx] as usize] += 1.0;
        }
    }
    cnt
}

/// Count in-frame coding codons of `genes` on one contig, returning total
/// counts and per-gene `(midpoint_bp, [u32; 64])`? Even cheaper: compute total
/// counts directly and fill arbitrary block counts on demand from `genes`.
fn add_gene_codons(enc_fwd: &Encoded, enc_rev: &Encoded, g: &Gene, n: usize, dst: &mut [f64; 64]) {
    let (seq, a, b) = match g.strand {
        Strand::Forward => (enc_fwd, g.left, g.right),
        Strand::Reverse => (enc_rev, n - g.right, n - g.left),
    };
    let body_end = if g.partial_3p { b } else { b.saturating_sub(3) };
    let mut i = a;
    while i + 3 <= body_end {
        if let Some(c) = seq.codon(i) {
            dst[c] += 1.0;
        }
        i += 3;
    }
}

fn count_coding_codons(obs: &ContigObs) -> [f64; 64] {
    let n = obs.enc_fwd.bases.len();
    let mut cnt = [0.0f64; 64];
    for g in obs.genes {
        add_gene_codons(obs.enc_fwd, obs.enc_rev, g, n, &mut cnt);
    }
    cnt
}

fn coding_density_one(genes: &[Gene], len: usize) -> f64 {
    if len == 0 {
        return 0.0;
    }
    let mut spans: Vec<(usize, usize)> = genes.iter().map(|g| (g.left, g.right)).collect();
    spans.sort_unstable();
    let mut covered = 0usize;
    let mut end = 0usize;
    for (left, right) in spans {
        let l = left.max(end);
        if right > l {
            covered += right - l;
            end = right;
        }
    }
    covered as f64 / len as f64
}

fn gc_fraction(bases: &[u8]) -> f64 {
    let (mut gc, mut tot) = (0usize, 0usize);
    for &b in bases {
        if b & NO_BASE == 0 {
            tot += 1;
            if b == 1 || b == 2 {
                gc += 1;
            }
        }
    }
    if tot == 0 { 0.5 } else { gc as f64 / tot as f64 }
}

/// Weighted Kleinman Dirichlet-multinomial method-of-moments accumulator across
/// one or more groups of blocks (each group weighted by `w`).
struct KleinmanAcc {
    sum_s_over_h: f64,
    sum_df: f64,
    sum_neff_minus_df: f64,
}

impl KleinmanAcc {
    fn new() -> Self {
        KleinmanAcc { sum_s_over_h: 0.0, sum_df: 0.0, sum_neff_minus_df: 0.0 }
    }

    fn add_group(&mut self, blocks: &[Vec<f64>], w: f64) {
        if w <= 1e-9 {
            return;
        }
        let valid: Vec<(&[f64], f64)> = blocks
            .iter()
            .filter_map(|b| {
                let s: f64 = b.iter().sum();
                (s > 1.0).then_some((b.as_slice(), s))
            })
            .collect();
        let m = valid.len();
        if m < 2 {
            return;
        }
        let d = valid[0].0.len();
        let mut tot_n = 0.0;
        let mut sum_n2 = 0.0;
        let mut pool = vec![0.0f64; d];
        for &(r, n) in &valid {
            tot_n += n;
            sum_n2 += n * n;
            for j in 0..d {
                pool[j] += r[j];
            }
        }
        let inv_n = 1.0 / tot_n;
        let mut h = 1.0;
        for v in &mut pool {
            *v *= inv_n;
            h -= *v * *v;
        }
        if h <= 1e-12 {
            return;
        }
        let mut s_val = 0.0;
        for &(r, n) in &valid {
            let inv_ni = 1.0 / n;
            for j in 0..d {
                let diff = r[j] * inv_ni - pool[j];
                s_val += n * diff * diff;
            }
        }
        let df = (m - 1) as f64;
        let neff = tot_n - sum_n2 * inv_n;
        if neff <= df + 1e-12 {
            return;
        }
        self.sum_s_over_h += w * (s_val / h);
        self.sum_df += w * df;
        self.sum_neff_minus_df += w * (neff - df);
    }

    fn finish(&self) -> Option<f64> {
        if self.sum_neff_minus_df <= 1e-12 {
            return None;
        }
        let phi = (self.sum_s_over_h - self.sum_df) / self.sum_neff_minus_df;
        if phi <= 1e-12 {
            Some(1e9)
        } else {
            Some((1.0 / phi - 1.0).max(1.0))
        }
    }
}

/// Exact Dirichlet-multinomial log-Bayes-factor:
/// `ln P(x | Dir(1, ..., 1)) - ln P(x | Dir(alpha * pbar))`.
pub(crate) fn dm_log_bf(x: &[f64], pbar: &[f64], alpha: f64) -> f64 {
    debug_assert_eq!(x.len(), pbar.len());
    let d = x.len();
    if d < 2 {
        return 0.0;
    }
    let n: f64 = x.iter().sum();
    if n < 1.0 {
        return 0.0;
    }
    let mut lp1 = ln_gamma(d as f64) - ln_gamma(n + d as f64);
    let mut g0 = 0.0;
    let mut lp0_terms = 0.0;
    for (&xi, &pi) in x.iter().zip(pbar) {
        lp1 += ln_gamma(xi + 1.0);
        let g = (alpha * pi).max(1e-6);
        g0 += g;
        lp0_terms += ln_gamma(xi + g) - ln_gamma(g);
    }
    let lp0 = ln_gamma(g0) - ln_gamma(n + g0) + lp0_terms;
    lp1 - lp0
}

fn length_bucket(len: usize) -> usize {
    let mut b = MIN_BUCKET;
    while b.saturating_mul(2) <= len {
        b *= 2;
    }
    b
}

/// Choose a within-contig block size for scale-matched dispersion at `bucket`:
/// use halves (`max_host_len / 2`) when at least 4 host contigs have `len >= 2 * blk`,
/// otherwise quarters (`max_host_len / 4`) so even a single chromosome gives `df >= 3`.
fn block_size_for(lens: &[usize], w_host: &[f64], bucket: usize) -> usize {
    let max_host_len = lens
        .iter()
        .zip(w_host)
        .filter(|(_, w)| **w > BLOCK_HOST_WEIGHT)
        .map(|(&l, _)| l)
        .max()
        .or_else(|| lens.iter().copied().max())
        .unwrap_or(0);
    let blk_half = bucket.min(max_host_len / 2).max(MIN_BLOCK);
    let n_qual = lens
        .iter()
        .zip(w_host)
        .filter(|&(l, w)| *w > BLOCK_HOST_WEIGHT && *l >= 2 * blk_half)
        .count();
    if n_qual >= MIN_HALVED_CONTIGS {
        blk_half
    } else {
        bucket.min(max_host_len / 4).max(MIN_BLOCK)
    }
}

fn scale_matched_4mer_alpha(obs: &[ContigObs], counts: &[[f64; N_CANON_4MERS]], w_host: &[f64], bucket: usize) -> f64 {
    let lens: Vec<usize> = obs.iter().map(|o| o.enc_fwd.bases.len()).collect();
    let blk = block_size_for(&lens, w_host, bucket);
    let mut acc = KleinmanAcc::new();
    for (o, &w) in obs.iter().zip(w_host) {
        if w < MIN_HOST_WEIGHT || o.enc_fwd.bases.len() < 2 * blk {
            continue;
        }
        let n_blk = o.enc_fwd.bases.len() / blk;
        let blocks: Vec<Vec<f64>> = (0..n_blk)
            .map(|bi| count_4mers(&o.enc_fwd.bases[bi * blk..(bi + 1) * blk]).to_vec())
            .collect();
        acc.add_group(&blocks, w);
    }
    if let Some(a) = acc.finish() {
        return a;
    }
    // Fallback when all contigs are shorter than 2 * blk: dispersion across host contigs.
    let host_rows: Vec<Vec<f64>> = counts
        .iter()
        .zip(w_host)
        .filter(|(_, w)| **w > FALLBACK_HOST_WEIGHT)
        .map(|(c, _)| c.to_vec())
        .collect();
    let mut fb = KleinmanAcc::new();
    fb.add_group(&host_rows, 1.0);
    fb.finish().unwrap_or(FALLBACK_ALPHA_4MERS)
}

fn scale_matched_coding_alpha(
    obs: &[ContigObs],
    counts: &[[f64; 64]],
    sense: &[usize],
    w_host: &[f64],
    bucket: usize,
) -> f64 {
    let lens: Vec<usize> = obs.iter().map(|o| o.enc_fwd.bases.len()).collect();
    let blk = block_size_for(&lens, w_host, bucket);
    let mut acc = KleinmanAcc::new();
    for (o, &w) in obs.iter().zip(w_host) {
        let len = o.enc_fwd.bases.len();
        if w < MIN_HOST_WEIGHT || len < 2 * blk {
            continue;
        }
        let n_blk = len / blk;
        let mut raw_blocks = vec![[0.0f64; 64]; n_blk];
        for g in o.genes {
            let bi = ((g.left + g.right) / 2 / blk).min(n_blk - 1);
            add_gene_codons(o.enc_fwd, o.enc_rev, g, len, &mut raw_blocks[bi]);
        }
        let blocks: Vec<Vec<f64>> = raw_blocks
            .iter()
            .map(|r| sense.iter().map(|&c| r[c]).collect())
            .collect();
        acc.add_group(&blocks, w);
    }
    if let Some(a) = acc.finish() {
        return a;
    }
    let host_rows: Vec<Vec<f64>> = counts
        .iter()
        .zip(w_host)
        .filter(|(_, w)| **w > FALLBACK_HOST_WEIGHT)
        .map(|(c, _)| sense.iter().map(|&idx| c[idx]).collect())
        .collect();
    let mut fb = KleinmanAcc::new();
    fb.add_group(&host_rows, 1.0);
    fb.finish().unwrap_or(FALLBACK_ALPHA_CODONS)
}

fn scale_matched_start_alphas(
    obs: &[ContigObs],
    start_counts: &[[f64; 3]],
    ctx_counts: &[[[f64; 4]; CTX_UP]],
    w_host: &[f64],
    bucket: usize,
) -> (f64, f64) {
    let lens: Vec<usize> = obs.iter().map(|o| o.enc_fwd.bases.len()).collect();
    let blk = block_size_for(&lens, w_host, bucket);
    let mut acc_st = KleinmanAcc::new();
    let mut acc_ctx = KleinmanAcc::new();
    for (o, &w) in obs.iter().zip(w_host) {
        let len = o.enc_fwd.bases.len();
        if w < MIN_HOST_WEIGHT || len < 2 * blk {
            continue;
        }
        let n_blk = len / blk;
        let mut st_blk = vec![vec![0.0f64; 3]; n_blk];
        for &(mid, idx) in &o.start_events {
            let bi = (mid / blk).min(n_blk - 1);
            st_blk[bi][idx] += 1.0;
        }
        acc_st.add_group(&st_blk, w);

        if !o.ctx_events.is_empty() {
            let mut ctx_blk = vec![[[0.0f64; 4]; CTX_UP]; n_blk];
            for &(mid, win) in &o.ctx_events {
                let bi = (mid / blk).min(n_blk - 1);
                for (pos, &b) in win.iter().enumerate() {
                    if b < 4 {
                        ctx_blk[bi][pos][b as usize] += 1.0;
                    }
                }
            }
            for pos in 0..CTX_UP {
                let slot_blocks: Vec<Vec<f64>> = ctx_blk.iter().map(|b| b[pos].to_vec()).collect();
                acc_ctx.add_group(&slot_blocks, w);
            }
        }
    }
    let a_st = acc_st.finish().unwrap_or_else(|| {
        let rows: Vec<Vec<f64>> = start_counts
            .iter()
            .zip(w_host)
            .filter(|(_, w)| **w > FALLBACK_HOST_WEIGHT)
            .map(|(c, _)| c.to_vec())
            .collect();
        let mut fb = KleinmanAcc::new();
        fb.add_group(&rows, 1.0);
        fb.finish().unwrap_or(FALLBACK_ALPHA_STARTS)
    });
    let a_ctx = acc_ctx.finish().unwrap_or_else(|| {
        let mut fb = KleinmanAcc::new();
        for pos in 0..CTX_UP {
            let rows: Vec<Vec<f64>> = ctx_counts
                .iter()
                .zip(w_host)
                .filter(|(_, w)| **w > FALLBACK_HOST_WEIGHT)
                .map(|(c, _)| c[pos].to_vec())
                .collect();
            fb.add_group(&rows, 1.0);
        }
        fb.finish().unwrap_or(FALLBACK_ALPHA_STARTS)
    });
    (a_st, a_ctx)
}

/// Analyze contig heterogeneity across a multi-contig genome (`obs.len() >= 2`).
pub(crate) fn analyze(obs: &[ContigObs], code: &GeneticCode) -> Heterogeneity {
    let m = obs.len();
    let lens: Vec<usize> = obs.iter().map(|o| o.enc_fwd.bases.len()).collect();
    let gcs: Vec<f64> = obs.iter().map(|o| gc_fraction(&o.enc_fwd.bases)).collect();
    let densities: Vec<f64> = obs
        .iter()
        .map(|o| coding_density_one(o.genes, o.enc_fwd.bases.len()))
        .collect();
    let comp_counts: Vec<[f64; N_CANON_4MERS]> = obs.iter().map(|o| count_4mers(&o.enc_fwd.bases)).collect();
    let cod_counts: Vec<[f64; 64]> = obs.iter().map(count_coding_codons).collect();
    let mut start_counts = vec![[0.0f64; 3]; m];
    let mut ctx_counts = vec![[[0.0f64; 4]; CTX_UP]; m];
    for (i, o) in obs.iter().enumerate() {
        for &(_, idx) in &o.start_events {
            start_counts[i][idx] += 1.0;
        }
        for &(_, win) in &o.ctx_events {
            for (pos, &b) in win.iter().enumerate() {
                if b < 4 {
                    ctx_counts[i][pos][b as usize] += 1.0;
                }
            }
        }
    }

    // Active sense codons for this translation table.
    let sense: Vec<usize> = (0..64)
        .filter(|&c| !code.is_stop(c) && cod_counts.iter().map(|r| r[c]).sum::<f64>() > 0.0)
        .collect();

    let total_bases_usize: usize = lens.iter().sum();
    let total_bases: f64 = (total_bases_usize as f64).max(1.0);
    let mut w_host = vec![1.0f64; m];
    let mut bf_comp = vec![0.0f64; m];
    let mut bf_coding = vec![0.0f64; m];
    let mut bf_start = vec![0.0f64; m];
    let mut log_bf = vec![0.0f64; m];
    let mut p_disc = vec![0.0f64; m];
    let mut genome_log_bf = 0.0f64;
    let mut disc_share = 0.0f64;

    for iter in 0..HOST_ITERATIONS {
        // Weighted host distributions (with +1 Laplace smoothing).
        let mut p_comp = [1.0f64; N_CANON_4MERS];
        let mut tot_comp = N_CANON_4MERS as f64;
        for (c, &w) in comp_counts.iter().zip(&w_host) {
            for j in 0..N_CANON_4MERS {
                let v = w * c[j];
                p_comp[j] += v;
                tot_comp += v;
            }
        }
        for v in &mut p_comp {
            *v /= tot_comp;
        }

        let mut p_cod = vec![1.0f64; sense.len()];
        let mut tot_cod = sense.len() as f64;
        for (c, &w) in cod_counts.iter().zip(&w_host) {
            for (k, &ci) in sense.iter().enumerate() {
                let v = w * c[ci];
                p_cod[k] += v;
                tot_cod += v;
            }
        }
        for v in &mut p_cod {
            *v /= tot_cod;
        }

        let mut p_st = [1.0f64; 3];
        let mut tot_st = 3.0;
        for (c, &w) in start_counts.iter().zip(&w_host) {
            for j in 0..3 {
                let v = w * c[j];
                p_st[j] += v;
                tot_st += v;
            }
        }
        for v in &mut p_st {
            *v /= tot_st;
        }

        let mut p_ctx = [[1.0f64; 4]; CTX_UP];
        for pos in 0..CTX_UP {
            let mut t = 4.0;
            for (c, &w) in ctx_counts.iter().zip(&w_host) {
                for b in 0..4 {
                    let v = w * c[pos][b];
                    p_ctx[pos][b] += v;
                    t += v;
                }
            }
            for v in &mut p_ctx[pos] {
                *v /= t;
            }
        }

        // Cache scale-matched intra-contig alphas by length bucket.
        let mut comp_a_cache: HashMap<usize, f64> = HashMap::new();
        let mut cod_a_cache: HashMap<usize, f64> = HashMap::new();
        let mut st_a_cache: HashMap<usize, (f64, f64)> = HashMap::new();

        for i in 0..m {
            let bk = length_bucket(lens[i]);
            let a_comp = *comp_a_cache
                .entry(bk)
                .or_insert_with(|| scale_matched_4mer_alpha(obs, &comp_counts, &w_host, bk));
            let bc = dm_log_bf(&comp_counts[i], &p_comp, a_comp);
            bf_comp[i] = bc;

            let cod_x: Vec<f64> = sense.iter().map(|&c| cod_counts[i][c]).collect();
            let has_cod = sense.len() >= 2 && cod_x.iter().sum::<f64>() >= 1.0;
            let bcod = if has_cod {
                let a_cod = *cod_a_cache
                    .entry(bk)
                    .or_insert_with(|| scale_matched_coding_alpha(obs, &cod_counts, &sense, &w_host, bk));
                dm_log_bf(&cod_x, &p_cod, a_cod)
            } else {
                0.0
            };
            bf_coding[i] = bcod;

            let has_st = start_counts[i].iter().sum::<f64>() >= 1.0;
            let bst = if has_st {
                let (a_st, a_ctx) = *st_a_cache
                    .entry(bk)
                    .or_insert_with(|| scale_matched_start_alphas(obs, &start_counts, &ctx_counts, &w_host, bk));
                let mut s_bf = dm_log_bf(&start_counts[i], &p_st, a_st);
                if !obs[i].ctx_events.is_empty() {
                    for pos in 0..CTX_UP {
                        s_bf += dm_log_bf(&ctx_counts[i][pos], &p_ctx[pos], a_ctx);
                    }
                }
                s_bf
            } else {
                0.0
            };
            bf_start[i] = bst;

            // Exact equal-prior Bayesian model average over the active axes
            // (avoids double-counting correlated 4-mers and codons, and prevents
            // uninformative axes on short contigs from masking a strong signal).
            let mut active = [0.0f64; 3];
            let mut k = 0usize;
            active[k] = bc;
            k += 1;
            if has_cod {
                active[k] = bcod;
                k += 1;
            }
            if has_st {
                active[k] = bst;
                k += 1;
            }
            let mut acc_lse = active[0];
            for &v in &active[1..k] {
                acc_lse = log_sum_exp2(acc_lse, v);
            }
            log_bf[i] = acc_lse - (k as f64).ln();
        }

        // Hierarchical mixture posterior over discordant fraction `pi in (0, 1)`.
        let mut ll_pi = [0.0f64; PI_GRID];
        let mut pis = [0.0f64; PI_GRID];
        let mut ll_max = f64::NEG_INFINITY;
        for g in 0..PI_GRID {
            let pi = (g as f64 + 0.5) / PI_GRID as f64;
            pis[g] = pi;
            let ln_pi = pi.ln();
            let ln_1m = (1.0 - pi).ln();
            let mut ll = 0.0;
            for &bf in &log_bf {
                ll += log_sum_exp2(ln_1m, ln_pi + bf);
            }
            ll_pi[g] = ll;
            if ll > ll_max {
                ll_max = ll;
            }
        }
        let mut w_pi = [0.0f64; PI_GRID];
        let mut z = 0.0;
        for g in 0..PI_GRID {
            w_pi[g] = (ll_pi[g] - ll_max).exp();
            z += w_pi[g];
        }
        genome_log_bf = ll_max + (z / PI_GRID as f64).ln();
        disc_share = 0.0;
        for g in 0..PI_GRID {
            w_pi[g] /= z;
            disc_share += w_pi[g] * pis[g];
        }

        for i in 0..m {
            let bf = log_bf[i];
            let mut p = 0.0;
            for g in 0..PI_GRID {
                let logit = (pis[g] / (1.0 - pis[g])).ln() + bf;
                let sig = if logit >= 0.0 {
                    1.0 / (1.0 + (-logit).exp())
                } else {
                    let e = logit.exp();
                    e / (1.0 + e)
                };
                p += w_pi[g] * sig;
            }
            p_disc[i] = p;
        }

        // Update host weights, anchoring the majority of bases as host.
        // If strong contamination pulled the initial pooled distribution far
        // from the majority organism so that >50% of bases look discordant,
        // re-anchor `w_host` on the lowest-`log_bf` contigs covering >= 50% of
        // bases (the majority cluster sits closest to the mixture mean).
        let mut next_w = vec![0.0f64; m];
        let mut host_bases = 0.0;
        let mut max_delta = 0.0f64;
        for i in 0..m {
            next_w[i] = 1.0 - p_disc[i];
            host_bases += next_w[i] * lens[i] as f64;
            max_delta = max_delta.max((next_w[i] - w_host[i]).abs());
        }
        if host_bases < 0.5 * total_bases {
            if iter + 1 == HOST_ITERATIONS {
                break;
            }
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| log_bf[a].total_cmp(&log_bf[b]).then(a.cmp(&b)));
            let mut anchored = vec![0.0f64; m];
            let mut acc_bases = 0usize;
            let half_bases = total_bases_usize.div_ceil(2);
            for idx in order {
                anchored[idx] = 1.0;
                acc_bases += lens[idx];
                if acc_bases >= half_bases {
                    break;
                }
            }
            w_host = anchored;
            continue;
        }
        w_host = next_w;
        if max_delta < 1e-4 {
            break;
        }
    }

    let discordant_base_share = p_disc
        .iter()
        .zip(&lens)
        .map(|(&p, &l)| p * l as f64)
        .sum::<f64>()
        / total_bases;
    let contigs = (0..m)
        .map(|i| ContigFit {
            len: lens[i],
            gc: gcs[i],
            genes: obs[i].genes.len(),
            coding_density: densities[i],
            bf_comp: bf_comp[i],
            bf_coding: bf_coding[i],
            bf_start: bf_start[i],
            log_bf: log_bf[i],
            p_discordant: p_disc[i],
            adapted: false,
        })
        .collect();
    Heterogeneity {
        genome_log_bf,
        discordant_share: disc_share,
        discordant_base_share,
        contigs,
    }
}

/// Exact James-Stein Empirical Bayes Dirichlet concentration between a known
/// host distribution `p_host` (summing to 1) and a contig's count vector `x`:
/// `alpha = (1 - sum p_host^2) / max(0, sum (x/n - p_host)^2 - (1 - sum p_host^2)/n) - 1`.
/// Returns `None` when observed squared deviation does not exceed multinomial
/// sampling variance (meaning shrink completely to the host).
fn js_concentration(p_host: &[f64], x: &[f64]) -> Option<f64> {
    let n: f64 = x.iter().sum();
    if n < 2.0 {
        return None;
    }
    let inv_n = 1.0 / n;
    let mut sum_p2 = 0.0;
    let mut v_obs = 0.0;
    for (&p, &xi) in p_host.iter().zip(x) {
        sum_p2 += p * p;
        let diff = xi * inv_n - p;
        v_obs += diff * diff;
    }
    let h = 1.0 - sum_p2;
    let v_true = v_obs - h * inv_n;
    if v_true <= 1e-12 {
        None
    } else {
        Some((h / v_true - 1.0).max(1.0))
    }
}

/// Estimate per-contig James-Stein [`EmpiricalPrior`] strengths between the
/// pooled `host` model and one discordant contig's observed sufficient
/// statistics (`obs_hex`, `obs_starts`, `obs_ctx`, `obs_lengths`).
///
/// The resulting prior shrinks each component smoothly towards `host` with
/// weight proportional to how closely that component matches `host` (zero shift
/// if indistinguishable from sampling noise; fast adaptation when strongly
/// divergent).
pub(crate) fn estimate_contig_eb_prior(
    host: &TrainedModel,
    obs_hex: &HexamerCounts,
    obs_starts: &StartCounts,
    obs_ctx: &ContextCounts,
    obs_lengths: &LengthCounts,
) -> EmpiricalPrior {
    let host_genes = host.n_genes().max(1) as f64;
    let host_cod_cap = if host.features.seed_coding {
        0.5 * host.hexamers.n_coding() as f64
    } else {
        host.hexamers.n_coding() as f64
    }
    .max(1.0);

    // 1. Coding Markov chain: pool per-row James-Stein excess variance across
    //    all 64 first-codon transition rows (matching the pooled variance-
    //    weighted estimator used for the 30 upstream context slots) and scale
    //    by active sense rows so rare rows do not blow up the prior while
    //    sparse hexamers stay properly regularized.
    let host_cod = host.hexamers.coding_counts();
    let obs_cod = obs_hex.coding_counts();
    let mut tot_h_cod = 0.0;
    let mut tot_vtrue_cod = 0.0;
    let mut active_host_rows = 0usize;
    for c in 0..64 {
        let h_slice = &host_cod[c * 64..(c + 1) * 64];
        let o_slice = &obs_cod[c * 64..(c + 1) * 64];
        let h_sum: f64 = h_slice.iter().map(|&v| v as f64).sum();
        if h_sum <= 1.0 {
            continue;
        }
        active_host_rows += 1;
        let n_o: f64 = o_slice.iter().map(|&v| v as f64).sum();
        if n_o < 2.0 {
            continue;
        }
        let h_tot = h_sum + 64.0;
        let mut sum_p2 = 0.0;
        let mut v_obs = 0.0;
        let inv_n = 1.0 / n_o;
        for (&hv, &ov) in h_slice.iter().zip(o_slice) {
            let p = (hv as f64 + 1.0) / h_tot;
            sum_p2 += p * p;
            let diff = ov as f64 * inv_n - p;
            v_obs += diff * diff;
        }
        let h = 1.0 - sum_p2;
        tot_h_cod += h;
        tot_vtrue_cod += v_obs - h * inv_n;
    }
    let hexamer_transitions = if tot_vtrue_cod > 1e-12 && active_host_rows > 0 {
        let alpha_row = (tot_h_cod / tot_vtrue_cod - 1.0).max(1.0);
        (alpha_row * active_host_rows as f64).clamp(1.0, host_cod_cap)
    } else {
        host_cod_cap
    };

    // 2. Start-codon frequencies [ATG, GTG, TTG].
    let host_st_raw = host.starts.raw().0;
    let host_st_n = host_st_raw.iter().sum::<u64>().max(1) as f64;
    let p_st: Vec<f64> = host_st_raw.iter().map(|&v| (v as f64 + 1.0) / (host_st_n + 3.0)).collect();
    let x_st: Vec<f64> = obs_starts.raw().0.iter().map(|&v| v as f64).collect();
    let starts_genes = js_concentration(&p_st, &x_st).map_or(host_st_n, |a| a.min(host_st_n));

    // 3. Upstream 30-slot start context (variance-weighted James-Stein across all 30 slots).
    let context_genes = if let Some(hctx) = &host.context {
        let host_ctx_n = hctx.n_chosen.max(1) as f64;
        let mut tot_h = 0.0;
        let mut tot_vtrue = 0.0;
        for (pos, &h_raw) in hctx.chosen.iter().enumerate().take(CTX_UP) {
            let x_row = obs_ctx.chosen_counts()[pos].map(|v| v as f64);
            let n: f64 = x_row.iter().sum();
            if n < 2.0 {
                continue;
            }
            let h_row = h_raw.map(|v| v as f64 + 1.0);
            let ht: f64 = h_row.iter().sum();
            let p_row = h_row.map(|v| v / ht);
            let h = 1.0 - p_row.iter().map(|p| p * p).sum::<f64>();
            let v_obs: f64 = p_row.iter().zip(x_row).map(|(&p, x)| (x / n - p).powi(2)).sum();
            tot_h += h;
            tot_vtrue += v_obs - h / n;
        }
        if tot_vtrue > 1e-12 {
            (tot_h / tot_vtrue - 1.0).clamp(1.0, host_ctx_n)
        } else {
            host_ctx_n
        }
    } else {
        host_genes
    };

    // 4. Gene length / structure (Normal-Normal Empirical Bayes, only when
    //    the contig has enough complete genes to estimate a length distribution).
    let (hn, hsum, hsq) = host.length.raw();
    let (cn, csum, _) = obs_lengths.raw();
    let structure_genes = if hn >= 2 && cn >= crate::length::MIN_GENES {
        let hnf = hn as f64;
        let mu_h = hsum / hnf;
        let var_h = (hsq / hnf - mu_h * mu_h).max(1e-4);
        let cnf = cn as f64;
        let mu_c = csum / cnf;
        let tau2 = (mu_c - mu_h).powi(2) - var_h / cnf;
        if tau2 > 1e-12 {
            (var_h / tau2).clamp(1.0, host_genes)
        } else {
            host_genes
        }
    } else {
        host_genes
    };

    EmpiricalPrior {
        hexamer_transitions,
        starts_genes,
        context_genes,
        structure_genes,
    }
}

/// Extract the `(start_events, ctx_events)` of a contig from its called genes
/// and start scores (for [`analyze`]).
pub(crate) fn extract_start_events(
    genes: &[Gene],
    seq_len: usize,
    is_confident: impl Fn(&Gene) -> Option<(usize, Option<[u8; CTX_UP]>)>,
) -> StartEvents {
    let mut start_events = Vec::new();
    let mut ctx_events = Vec::new();
    for g in genes {
        if g.partial_5p || g.start_codon.is_none() {
            continue;
        }
        let mid = (g.left + g.right) / 2;
        if mid >= seq_len {
            continue;
        }
        if let Some((st_idx, ctx_win)) = is_confident(g) {
            start_events.push((mid, st_idx));
            if let Some(w) = ctx_win {
                ctx_events.push((mid, w));
            }
        }
    }
    let _ = starts::index; // keep module linkage obvious
    (start_events, ctx_events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canon_4mer_table_has_136_entries_and_is_revcomp_symmetric() {
        let m = canon_4mer_map();
        let max_id = *m.iter().max().unwrap() as usize;
        assert_eq!(max_id + 1, N_CANON_4MERS);
        for k in 0usize..256 {
            let mut rc = 0usize;
            let mut t = k;
            for _ in 0..4 {
                rc = (rc << 2) | (3 - (t & 3));
                t >>= 2;
            }
            assert_eq!(m[k], m[rc], "4-mer {k} and revcomp {rc} must share canonical index");
        }
    }

    #[test]
    fn dm_log_bf_negative_for_host_draw_and_positive_for_shifted_draw() {
        let d = 16;
        let mut p_host = vec![0.0f64; d];
        for (i, p) in p_host.iter_mut().enumerate() {
            *p = if i < 8 { 0.1 } else { 0.025 };
        }
        let x_same: Vec<f64> = p_host.iter().map(|&p| (p * 1000.0).round()).collect();
        let x_diff: Vec<f64> = p_host.iter().rev().map(|&p| (p * 1000.0).round()).collect();
        assert!(dm_log_bf(&x_same, &p_host, 500.0) < 0.0);
        assert!(dm_log_bf(&x_diff, &p_host, 500.0) > 20.0);
    }

    #[test]
    fn js_concentration_none_on_exact_match_and_small_on_shift() {
        let p = [0.7, 0.2, 0.1];
        let x_same = [700.0, 200.0, 100.0];
        let x_diff = [200.0, 500.0, 300.0];
        assert!(js_concentration(&p, &x_same).is_none());
        let a = js_concentration(&p, &x_diff).expect("shifted distribution has finite alpha");
        assert!(a < 10.0, "expected small concentration on strong shift, got {a}");
    }
}
