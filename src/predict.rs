//! The α-only model (model history, Phase 3), so far with coding potential and,
//! optionally, start-codon priors and start context ([`Features`]).
//!
//! Every (start, stop) pair of an ORF is a candidate gene, scored by the
//! [coding LLR](crate::coding) of its body plus, with
//! [`Features::start_prior`], the [weight](crate::starts) of its start codon
//! and, with [`Features::context`], the [weight](crate::context) of the bases
//! around its start codon (with [`Features::context_mix`], its upstream part
//! a mixture of classes) and, with [`Features::length`], the
//! [log-probability](crate::length) of its length among genes. Candidates scoring at most zero
//! are dropped. In full mode, the genes are the set of candidates with the
//! largest total score such that no two overlap by more than
//! [`MAX_OVERLAP`] bp (an exact weighted-interval DP; see [`decode`]); with
//! [`Features::adjacency`], the total also counts the learned interactions
//! between consecutive genes ([`crate::adjacency`]), and with
//! [`Features::any_overlap`] too, overlaps of any length are allowed after
//! the first round, penalized by how rare they are. In
//! oracle-stop mode, each given stop takes its best-scoring start, whatever
//! its score (no interactions).
//!
//! Training is self-training (hard EM): the coding model is first trained on
//! the long genes of the `longest` baseline (the seed), then retrained on its own
//! predictions (with [`Features::seed_coding`], on them and the seed) until the gene set stops changing or after a given number of
//! rounds ([`DEFAULT_MAX_ROUNDS`] by default in the CLI). The start-codon
//! prior, the start context and the length prior are flat in the first round (the seed's starts are a rule's, not real ones, and its genes are only the long ones) and learned from the
//! predictions after that, the start prior and context only from the genes whose start was a clear
//! choice ([`CONFIDENT_MARGIN`]). All contigs are pooled for training. In oracle-stop mode it is
//! trained on the given stops' genes instead, with their starts re-chosen each
//! round.
//!
//! Each round's statistics come back as a [`Round`], for diagnostics.
//!
//! An ORF open at its 5' end emits both the 5'-partial gene from the edge and
//! its internal start candidates (letting the generative score decide between a
//! true 5' cut and an internal start behind a stop-free 5' UTR), and genes are
//! at least [`MIN_GENE_LEN`] bp in full mode.
//! `Prepared` unrolls circular contigs first, and `adjacency::decode_circle`
//! links the last gene back to the first. Everything else runs unchanged.

use std::borrow::Cow;
use std::sync::OnceLock;

use crate::baseline::{self, Gene, MAX_OVERLAP, MIN_GENE_LEN, StartRule};
use crate::code::{Encoded, GeneticCode};
use crate::coding::{CodingModel, HexamerCounts, OrfSuffixScores, SuffixArena};
use crate::orfs::{self, Orf, StopSite, Strand, Topology};
use crate::adjacency::{self, Adjacency, AdjacencyCounts};
use crate::context::{self, ContextCounts, ContextModel, UPSTREAM_CLASSES, Window};
use crate::heterogeneity::ContigFit;
use crate::length::{LengthCounts, LengthModel};
use crate::model::{TrainedBank, TrainedModel};
use crate::starts::{self, StartCounts, StartPrior};

/// Default for the most training rounds (each: train, then predict). On the
/// benchmark genomes self-training reaches a fixed point after 6–14 rounds,
/// so this default normally means "until convergence"; five rounds, the old
/// default, left about 30 *E. coli* genes still changing.
pub const DEFAULT_MAX_ROUNDS: usize = 20;

/// Shortest baseline gene, in bp, used to train the first coding model.
pub const MIN_SEED_LEN: usize = 300;

/// The start prior and the start context are learned only from the genes
/// whose start scored at least this much (in nats) above every other
/// candidate start of its ORF, under the model that predicted it; they are
/// still centred on all genes.
///
/// Hard EM labels each gene with its best-scoring start, so where two starts
/// score about the same (often a GTG or TTG a few codons upstream of an ATG)
/// the label is the model's own guess, and learning from it entrenches the
/// guess: on *M. tuberculosis* the predictions came to use far more GTG and
/// TTG than the verified starts do, and the learned weights penalized them
/// too little. A margin of 2 (odds of about 7 to 1) keeps most genes; 1 to 5
/// all gave about the same results on the benchmark genomes. Centring on the
/// confident genes only would raise the bar for every gene, as their starts
/// look better than the rest's: that trades 3′ sensitivity for precision,
/// which is not this setting's job.
pub const CONFIDENT_MARGIN: f64 = 2.0;

/// The typical-coding share π used when there are fewer than
/// [`crate::length::MIN_GENES`] complete genes to estimate it from. Only such
/// tiny inputs feel it: self-trained on single 10 and 20 kb contigs, 0.99 did as
/// well, 0.9999 slightly worse and 0.9 much worse (many more false genes).
const DEFAULT_TYPICAL_SHARE: f64 = 0.999;

/// Where the EM for π starts. The components are fixed, so the likelihood is
/// concave in π and the start decides only how fast it converges (0.6 to
/// 0.9999 gave the same calls on the benchmark genomes).
const INITIAL_TYPICAL_SHARE: f64 = 0.98;

/// Smallest π: the typical class stays the majority. A safeguard, which the
/// benchmark genomes do not reach.
const MIN_TYPICAL_SHARE: f64 = 0.5;

/// Most EM iterations for π.
const TYPICAL_SHARE_ITERATIONS: usize = 50;

/// Most rounds of refitting the host model without the discordant contigs
/// (it stops earlier if the calls no longer change). 1 to 10 differ by at most
/// 20 errors in about 4,000 on simulated MAGs, in either direction.
const HOST_REFIT_ROUNDS: usize = 3;

/// Most MAP-EM rounds when adapting the host model to a discordant contig. 20
/// give nearly the same calls; one is sometimes too few.
const DISCORDANT_ADAPT_ROUNDS: usize = 5;

/// Metagenomic mode: only bank models whose GC fraction is within this of the
/// contig's are tried, unless the bank or the user sets another window. For
/// speed: 0.5 gives nearly the same calls, 0.05 worse starts on short contigs.
pub const META_GC_WINDOW: f64 = 0.12;

/// Metagenomic mode: models per translation table kept by the null-model
/// screen for full decoding. For speed: keeping all gives nearly the same calls,
/// keeping 2 slightly worse ones.
pub const META_SCREEN_TOP: usize = 8;

/// Metagenomic mode: most MAP-EM rounds when adapting the chosen bank model to
/// a contig (10 give nearly the same calls).
pub const META_ADAPT_ROUNDS: usize = 3;

/// Which features score a candidate, besides coding potential (always on).
/// Each is a separate `--model` variant, so an ablation can show what it adds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    /// Learned start-codon weights ([`crate::starts`]).
    pub start_prior: bool,
    /// Learned base composition around the start ([`crate::context`]).
    pub context: bool,
    /// With `context`: the upstream part of it a mixture of
    /// [`UPSTREAM_CLASSES`] classes, e.g. genes with and without a
    /// Shine-Dalgarno site.
    pub context_mix: bool,
    /// Learned gene length distribution ([`crate::length`]).
    pub length: bool,
    /// Learned interactions between consecutive genes (β:
    /// [`crate::adjacency`]), in full mode.
    pub adjacency: bool,
    /// In full mode, train the coding chain in every round on the seed's
    /// genes (the long ORFs of the `longest` baseline) as well as on the
    /// previous round's call. Self-training on the call alone narrows the
    /// chain to the typical genes: atypical ones (often horizontally
    /// transferred, of another composition) score lower each round, drop
    /// out of the call and so out of the training set. The seed keeps them
    /// in it.
    pub seed_coding: bool,
    /// With `adjacency`, in full mode: from the second round on, no limit on
    /// overlaps between genes (the only rule left: no gene within another);
    /// instead β scores each overlap by a learned distribution of overlap
    /// lengths ([`crate::overlap`]). The first round, with β flat, keeps the
    /// [`MAX_OVERLAP`] limit, so the call that β is first learned from is
    /// not cluttered with long overlaps; the distribution learned from it is
    /// corrected for that limit.
    pub any_overlap: bool,
    /// Uncentred semi-Markov generative accounting: replaces per-feature
    /// centring of start, context and length with uncentred log-likelihood
    /// ratios, adds stop-codon usage/presence (`ln P_gene(stop) / P_bg(stop)`)
    /// and start-codon presence (`-ln P_coding(is_start)`), a gene-initiation
    /// prior `ln(0.5 * q)` and per-bp saved-intergenic term `-ln(1 - q)` (from
    /// the genome's own mean non-overlapping intergenic distance, subtracted
    /// once on overlaps), and clamps shared coding subtraction to ≥ 0.
    pub generative: bool,
    /// Mix the typical coding chain with a local-dinucleotide stop-free
    /// atypical coding class (`ln(pi * e^typical + (1 - pi) * e^stopfree)`),
    /// with `pi` learned per genome via 1D EM on complete genes at or above
    /// the median length.
    pub stopfree: bool,
}

impl Features {
    /// Full recommended feature set (`-gen-stopfree`).
    pub const fn full() -> Self {
        Features {
            start_prior: true,
            context: true,
            context_mix: true,
            length: true,
            adjacency: true,
            seed_coding: true,
            any_overlap: true,
            generative: true,
            stopfree: true,
        }
    }
}

/// The trained parameters.
struct Model {
    coding: CodingModel,
    start: StartPrior,
    /// Uncentred stop-codon LLR `ln(P_gene(s) / P_bg(s))` (zero unless
    /// generative accounting is active).
    stop_w: [f64; 64],
    /// Whether uncentred semi-Markov generative accounting is active for this
    /// round (false in round 0 or with too few training genes/pairs).
    generative_active: bool,
    /// Per-gene initiation prior `ln(0.5 * q)` (0.0 unless generative).
    gene_prior: f64,
    /// Per-bp saved intergenic log-prob `-ln(1 - q)` (0.0 unless generative).
    saved_ig_per_bp: f64,
    /// Start-codon presence LLR `-ln P_coding(is_start)` (0.0 unless generative).
    start_presence: f64,
    /// Clamp shared coding evidence subtraction to ≥ 0 in overlap decoding.
    nonneg_shared: bool,
    context: ContextModel,
    length: LengthModel,
    /// None: the α-only decoder.
    adjacency: Option<Adjacency>,
}

impl Model {
    /// The score of the gene of ORF `o` (on `seq`, its strand) starting at
    /// `pos` with `codon`, given the ORF's coding `scores` (starting at
    /// `score_begin`) and the start's context weight `context`.
    #[allow(clippy::too_many_arguments)]
    fn start_score(&self, o: &Orf, seq: &Encoded, scores: &OrfSuffixScores, score_begin: usize, pos: usize, codon: crate::code::StartCodon, context: f64) -> f64 {
        let k = (pos - score_begin) / 3;
        let codons = (body_end(o) - pos) / 3;
        if self.generative_active {
            let stop_w = if !o.open_3p {
                seq.codon(o.end - 3).map_or(0.0, |c| self.stop_w[c])
            } else {
                0.0
            };
            let bp = o.end - pos;
            let length_w = if o.open_3p {
                self.length.ln_prob_ge(codons)
            } else {
                self.length.uncentred_weight(codons, false)
            };
            self.gene_prior
                + self.saved_ig_per_bp * bp as f64
                + scores.score_at(k)
                + self.start.uncentred_weight(Some(codon))
                + self.start_presence
                + stop_w
                + context
                + length_w
        } else {
            scores.score_at(k) + self.start.weight(Some(codon)) + context + self.length.weight(codons, o.open_3p)
        }
    }
}

/// A gene with its score.
#[derive(Clone, Debug, PartialEq)]
pub struct Scored {
    pub gene: Gene,
    pub score: f64,
}

/// A prediction: the genes of each contig, sorted by position, what each
/// training round did, (from self-training) the final trained model's
/// sufficient statistics, and optional per-contig heterogeneity diagnostics.
#[derive(Clone, Debug)]
pub struct Prediction {
    pub genes: Vec<Vec<Scored>>,
    pub rounds: Vec<Round>,
    pub model: Option<TrainedModel>,
    pub heterogeneity: Option<crate::heterogeneity::Heterogeneity>,
    /// After self-training on a whole input: how well the coding model predicts
    /// the genes left out of it ([`HexamerCounts::held_out_llr`]). If not
    /// positive, there was nothing to learn from and the calls are unreliable.
    pub held_out_llr: Option<f64>,
}

/// Options for multi-contig genomics mode ([`predict_with_options`]).
#[derive(Clone, Copy, Debug)]
pub struct GenomicsOptions {
    /// Analyze per-contig fit against the bulk genome model (populated on
    /// [`Prediction::heterogeneity`] when there are at least 2 contigs).
    pub check_contigs: bool,
    /// On multi-contig inputs with discordant contigs (`p_discordant > 0.5`),
    /// refit the host model on concordant contigs and adapt discordant contigs
    /// via James-Stein Empirical Bayes MAP-EM (implies `check_contigs`).
    pub adapt_contigs: bool,
    /// Closed ends (`-c`): disallow partial genes running off contig edges.
    pub closed: bool,
    /// Whether the contigs are circular, allowing genes to cross the origin.
    pub topology: Topology,
    /// Worker threads for multi-contig genomes (`1` = single-threaded).
    pub threads: usize,
}

impl Default for GenomicsOptions {
    fn default() -> Self {
        Self { check_contigs: true, adapt_contigs: true, closed: false, topology: Topology::Linear, threads: 1 }
    }
}

/// What one round of self-training did (train, then predict), for
/// diagnostics: the CLI prints these with `--verbose`.
#[derive(Clone, Debug, PartialEq)]
pub struct Round {
    /// The start-codon log ratios the round predicted with, in the order ATG,
    /// GTG, TTG (all zero while the start prior is flat or off). Uncentred,
    /// so comparable across rounds; the weights added to the scores differ
    /// from them by a constant ([`StartPrior::weights`]).
    pub start_weights: [f64; 3],
    /// Genes predicted, partial ones included.
    pub genes: usize,
    /// Of those, the ones that the previous round (or the seed, in the first)
    /// did not predict: a different strand, start or stop.
    pub new: usize,
    /// The start codons of the genes that have one (not 5'-partial): ATG,
    /// GTG, TTG.
    pub start_codons: [usize; 3],
    /// Over the same genes, summed: the candidate starts of the gene's ORF
    /// upstream of its chosen start.
    pub upstream_starts: usize,
    /// Over the same genes, summed: the distance in bp from the ORF's most
    /// upstream start to the chosen one.
    pub trimmed_bp: usize,
    /// The shares of the start context's upstream classes the round
    /// predicted with (empty without a mixture, or while the context is flat).
    pub context_classes: Vec<f64>,
    /// The length prior the round predicted with: the median gene length in
    /// codons and the standard deviation of its log (None while flat or off).
    pub length: Option<(f64, f64)>,
    /// The interactions between consecutive genes the round predicted with
    /// (None without them; all zero while flat).
    pub adjacency: Option<Adjacency>,
    /// The typical-coding mixture share `pi` when the stop-free atypical class
    /// is active (None otherwise).
    pub typical_share: Option<f64>,
}

impl Round {
    /// Genes that have a start codon.
    pub fn n_with_start(&self) -> usize {
        self.start_codons.iter().sum()
    }
}

/// The statistics of a round that predicted `genes` with `model`, after
/// `prev`.
fn round_stats(prepared: &[Prepared], genes: &[Vec<Scored>], prev: &[Vec<Scored>], model: &Model) -> Round {
    let key = |g: &Gene| (g.left, g.right, g.strand == Strand::Reverse);
    let mut r = Round {
        start_weights: model.start.weights(),
        genes: 0,
        new: 0,
        start_codons: [0; 3],
        upstream_starts: 0,
        trimmed_bp: 0,
        context_classes: model.context.class_shares(),
        length: model.length.params().map(|(mu, sigma)| (mu.exp(), sigma)),
        adjacency: model.adjacency.clone(),
        typical_share: model.coding.typical_share(),
    };
    for (i, (p, gs)) in prepared.iter().zip(genes).enumerate() {
        let n = p.seq.len();
        let prev_gs = prev.get(i).map(Vec::as_slice).unwrap_or(&[]);
        // Both `gs` and `prev_gs` are normally sorted by `key`; use a
        // zero-allocation two-pointer scan when so, falling back to sorting.
        let both_sorted = gs.windows(2).all(|w| key(&w[0].gene) <= key(&w[1].gene))
            && prev_gs.windows(2).all(|w| key(&w[0].gene) <= key(&w[1].gene));
        let mut prev_pos = 0usize;
        let prev_sorted: Vec<_> = if !both_sorted {
            let mut ks: Vec<_> = prev_gs.iter().map(|s| key(&s.gene)).collect();
            ks.sort_unstable();
            ks
        } else {
            Vec::new()
        };
        for g in gs.iter().map(|s| &s.gene) {
            r.genes += 1;
            let k_g = key(g);
            let is_new = if both_sorted {
                while prev_pos < prev_gs.len() && key(&prev_gs[prev_pos].gene) < k_g {
                    prev_pos += 1;
                }
                prev_pos >= prev_gs.len() || key(&prev_gs[prev_pos].gene) != k_g
            } else {
                prev_sorted.binary_search(&k_g).is_err()
            };
            r.new += usize::from(is_new);
            let Some(codon) = g.start_codon else { continue };
            r.start_codons[starts::index(codon)] += 1;
            let (begin, end) = match g.strand {
                Strand::Forward => (g.left, g.right),
                Strand::Reverse => (n - g.right, n - g.left),
            };
            let o = &p.orfs[p.find_orf(g.strand, end).expect("gene stop matches an ORF")];
            r.upstream_starts += o.starts.iter().take_while(|s| s.pos < begin).count();
            r.trimmed_bp += begin - o.starts[0].pos;
        }
    }
    r
}

/// A contig with its reverse complement, both encoded, and its ORFs.
struct Prepared<'a> {
    /// Contig sequence, unrolled via `orfs::unroll` if circular. ORFs and genes
    /// here use its coordinates.
    seq: Cow<'a, [u8]>,
    /// The length of the circle, if it is one.
    circle: Option<usize>,
    /// The contig and its reverse complement, encoded.
    enc: [Encoded; 2],
    orfs: Vec<Orf>,
    /// Shortest candidate gene, in bp.
    min_len: usize,
    /// Per `(strand, end % 3)`: sorted `(end, orf_idx)` pairs for O(log N)
    /// lookup without a `HashMap`. Populated on demand for `--meta`.
    orf_by_end: [[Vec<(usize, u32)>; 3]; 2],
    orf_by_end_built: bool,
    /// Where each ORF's start scores go in a [`StartScores`] buffer: ORF `k`'s
    /// at `start_offsets[k]..start_offsets[k + 1]`, one per internal start
    /// giving a candidate.
    start_offsets: Vec<usize>,
    /// The start context windows of those starts, laid out the same way.
    start_windows: Vec<Window>,
    /// Precomputed per-ORF `(sf_rate, sf_stop_adj)` (populated once before EM
    /// when `Features::stopfree` is enabled).
    sf_rates: Vec<(f64, f64)>,
    /// Forward-strand 256-bp dinucleotide prefix table (reused across
    /// `populate_sf_rates`, `estimate_typical_share_refs`, and host refit).
    dinuc_prefix: Option<crate::coding::DinucPrefix>,
}

/// The scores of the candidate starts of a contig's ORFs (laid out by
/// [`Prepared::start_offsets`]) under the model that predicted with them, so
/// that the next round's training need not score them again.
type StartScores = Vec<f64>;

impl<'a> Prepared<'a> {
    /// Without what [`Self::index`] fills in.
    fn new(seq: Cow<'a, [u8]>, circle: Option<usize>, enc: [Encoded; 2], code: &GeneticCode, min_len: usize, closed: bool) -> Self {
        let mut orfs = orfs::orfs_encoded(&enc[0], &enc[1], code, min_len);
        if let Some(n) = circle {
            orfs::keep_one_copy(&mut orfs, n, seq.len(), min_len);
        }
        if closed {
            orfs::close_ends(&mut orfs, min_len);
        }
        Prepared {
            seq,
            circle,
            enc,
            orfs,
            min_len,
            orf_by_end: Default::default(),
            orf_by_end_built: false,
            start_offsets: Vec::new(),
            start_windows: Vec::new(),
            sf_rates: Vec::new(),
            dinuc_prefix: None,
        }
    }

    /// The length of the contig (not unrolled).
    fn contig_len(&self) -> usize {
        self.circle.unwrap_or(self.seq.len())
    }

    /// Count the background hexamers of the contig, both strands.
    fn add_background(&self, counts: &mut HexamerCounts) {
        match self.circle {
            Some(n) => counts.add_background_circle(&self.enc[0], n),
            None => counts.add_background_both_strands(&self.enc[0]),
        }
    }

    /// Count the pairs of consecutive genes of a call on the contig.
    fn add_pairs(&self, pairs: &mut AdjacencyCounts, genes: &[Scored]) {
        match self.circle {
            Some(n) => pairs.add_scored_circle(genes, n),
            None => pairs.add_scored_contig(genes),
        }
    }

    /// Fill `orf_by_end`, `start_offsets`, and `start_windows` for the current `orfs`.
    fn index(&mut self) {
        self.index_starts();
        self.orf_by_end_built = false;
        self.ensure_orf_by_end();
    }

    /// Fill `start_offsets` and `start_windows` only (skipping `orf_by_end`
    /// when bank selection does not need ORF lookup by stop coordinate).
    fn index_starts(&mut self) {
        self.start_offsets.clear();
        self.start_offsets.reserve(self.orfs.len() + 1);
        let mut total = 0usize;
        self.start_offsets.push(0);
        for o in &self.orfs {
            total += o.starts.iter().take_while(|s| o.end - s.pos >= self.min_len).count();
            self.start_offsets.push(total);
        }
        self.start_windows.clear();
        self.start_windows.reserve(total);
        for o in &self.orfs {
            let bases = match o.strand {
                Strand::Forward => &self.enc[0].bases,
                Strand::Reverse => &self.enc[1].bases,
            };
            for s in o.starts.iter().take_while(|s| o.end - s.pos >= self.min_len) {
                self.start_windows.push(context::window_encoded(bases, s.pos));
            }
        }
    }

    /// Populate `orf_by_end` if not already built. `orfs_on_strand_encoded`
    /// emits ORFs with strictly increasing `end` per `(strand, end % 3)`.
    fn ensure_orf_by_end(&mut self) {
        if self.orf_by_end_built {
            return;
        }
        for s in &mut self.orf_by_end {
            for f in s {
                f.clear();
            }
        }
        for (k, o) in self.orfs.iter().enumerate() {
            let si = usize::from(o.strand == Strand::Reverse);
            self.orf_by_end[si][o.end % 3].push((o.end, k as u32));
        }
        for s in &mut self.orf_by_end {
            for f in s {
                if !f.is_sorted_by_key(|&(e, _)| e) {
                    f.sort_unstable_by_key(|&(e, _)| e);
                }
            }
        }
        self.orf_by_end_built = true;
    }

    /// Look up the ORF index with `(strand, end)` in strand coordinates.
    #[inline]
    fn find_orf(&self, strand: Strand, end: usize) -> Option<usize> {
        debug_assert!(self.orf_by_end_built);
        let bucket = &self.orf_by_end[usize::from(strand == Strand::Reverse)][end % 3];
        bucket.binary_search_by_key(&end, |&(e, _)| e).ok().map(|idx| bucket[idx].1 as usize)
    }

    /// The context weights of every candidate start under `model`, laid out
    /// by `start_offsets`.
    fn context_weights(&self, model: &Model) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.start_windows.len());
        model.context.window_weights(&self.start_windows, &mut out);
        out
    }

    /// As [`Self::context_weights`], reusing caller-owned `out`.
    fn context_weights_into(&self, model: &Model, out: &mut Vec<f64>) {
        out.clear();
        out.reserve(self.start_windows.len());
        model.context.window_weights(&self.start_windows, out);
    }

    /// The windows of ORF `k`'s candidate starts.
    fn orf_start_windows(&self, k: usize) -> &[Window] {
        &self.start_windows[self.start_offsets[k]..self.start_offsets[k + 1]]
    }

    /// The start scores of ORF `k` in `scores`.
    fn orf_start_scores<'s>(&self, scores: &'s [f64], k: usize) -> &'s [f64] {
        &scores[self.start_offsets[k]..self.start_offsets[k + 1]]
    }

    fn strand_seq(&self, s: Strand) -> &Encoded {
        match s {
            Strand::Forward => &self.enc[0],
            Strand::Reverse => &self.enc[1],
        }
    }
}

fn prepare<'a>(contigs: &[&'a [u8]], code: &GeneticCode, min_len: usize, topology: Topology) -> Vec<Prepared<'a>> {
    prepare_parallel(contigs, code, min_len, false, topology, 1)
}

fn prepare_parallel<'a>(
    contigs: &[&'a [u8]],
    code: &GeneticCode,
    min_len: usize,
    closed: bool,
    topology: Topology,
    threads: usize,
) -> Vec<Prepared<'a>> {
    let weights: Vec<usize> = contigs.iter().map(|s| s.len()).collect();
    crate::parallel::map_weighted(&weights, threads, |i| {
        let seq = contigs[i];
        let circle = topology.circle(seq);
        let seq = match circle {
            Some(_) => Cow::Owned(orfs::unroll(seq, orfs::unrolled_len(seq, code))),
            None => Cow::Borrowed(seq),
        };
        let fwd = Encoded::new(&seq);
        let rev = fwd.reverse_complement();
        let mut p = Prepared::new(seq, circle, [fwd, rev], code, min_len, closed);
        p.index();
        p
    })
}

/// Maps a call on `prepared` to contig coordinates. On circles, `left < n`, and
/// `right > n` if origin-spanning.
fn on_contigs(circles: impl IntoIterator<Item = Option<usize>>, genes: &mut [Vec<Scored>]) {
    for (circle, gs) in circles.into_iter().zip(genes) {
        if let Some(n) = circle {
            for s in gs.iter_mut() {
                s.gene.move_to_first_lap(n);
            }
            gs.sort_by_key(|c| (c.gene.left, c.gene.right, c.gene.strand == Strand::Reverse));
        }
    }
}

/// End of the gene body (strand coordinates): before the stop codon, or the
/// ORF's end if it has none.
fn body_end(o: &Orf) -> usize {
    if o.open_3p { o.end } else { o.end - 3 }
}

/// First base of the ORF that can belong to any candidate gene (`o.begin` if
/// 5'-open, otherwise its most upstream start codon). Returns `None` if the
/// ORF can yield no candidate.
#[inline]
fn score_begin(o: &Orf) -> Option<usize> {
    if o.open_5p {
        Some(o.begin)
    } else {
        o.starts.first().map(|s| s.pos)
    }
}

/// The candidate genes of one ORF, each with its score: the 5'-partial edge
/// candidate (when the ORF is open at its 5' end) plus one candidate per
/// internal start codon, each at least `min_len` bp long, given the context
/// weights of those internal starts (in order). The scores of the candidates
/// with a start codon are also appended to `start_scores`.
#[allow(clippy::too_many_arguments)]
fn orf_candidates(o: &Orf, seq: &Encoded, model: &Model, n: usize, min_len: usize, sf_rate: Option<(f64, f64)>, context: &[f64], start_scores: &mut StartScores) -> Vec<Scored> {
    let Some(sb) = score_begin(o) else { return Vec::new() };
    let scores = match sf_rate {
        Some((r, adj)) => model.coding.orf_suffix_scores_with_rate(seq, sb, body_end(o), r, if model.generative_active { adj } else { 0.0 }, Vec::new()),
        None => model.coding.orf_suffix_scores_encoded(seq, sb, body_end(o)),
    };
    let mut out = Vec::new();
    orf_candidates_scored(o, seq, model, n, min_len, sb, &scores, context, start_scores, &mut out);
    out
}

/// As [`orf_candidates`], given the ORF's coding suffix scores (starting at
/// `sb`), appending the candidates to `out`.
#[allow(clippy::too_many_arguments)]
fn orf_candidates_scored(
    o: &Orf,
    seq: &Encoded,
    model: &Model,
    n: usize,
    min_len: usize,
    sb: usize,
    scores: &OrfSuffixScores,
    context: &[f64],
    start_scores: &mut StartScores,
    out: &mut Vec<Scored>,
) {
    let be = body_end(o);
    let gene = |begin: usize, start_codon: Option<crate::code::StartCodon>| {
        let (left, right) = orfs::to_contig(o.strand, begin, o.end, n);
        Gene { strand: o.strand, left, right, partial_5p: start_codon.is_none(), partial_3p: o.open_3p, start_codon }
    };
    if o.open_5p && o.end - o.begin >= min_len {
        let codons = (be - o.begin) / 3;
        let score = if model.generative_active {
            let stop_w = if !o.open_3p {
                seq.codon(o.end - 3).map_or(0.0, |c| model.stop_w[c])
            } else {
                0.0
            };
            let length_w = if o.open_3p {
                model.length.ln_expected_excess(codons)
            } else {
                model.length.ln_prob_ge(codons)
            };
            model.gene_prior
                + model.saved_ig_per_bp * (o.end - o.begin) as f64
                + scores.score_at(0)
                + stop_w
                + length_w
        } else {
            scores.score_at(0) + model.length.weight(codons, true)
        };
        out.push(Scored { gene: gene(o.begin, None), score });
    }
    // The starts giving a candidate come first (5' to 3').
    for (s, &context) in o.starts.iter().take_while(|s| o.end - s.pos >= min_len).zip(context) {
        let score = model.start_score(o, seq, scores, sb, s.pos, s.codon, context);
        start_scores.push(score);
        out.push(Scored { gene: gene(s.pos, Some(s.codon)), score });
    }
}

/// The set of genes with the largest total score such that no two overlap by
/// more than [`MAX_OVERLAP`] bp, on either strand. Returned sorted by contig
/// position. Every gene must be longer than `MAX_OVERLAP`.
///
/// As in [`baseline::resolve_overlaps`], two genes overlap by more than
/// `MAX_OVERLAP` exactly when their intervals shrunk by `MAX_OVERLAP / 2` at
/// each end overlap at all, so this is weighted interval scheduling on the
/// shrunk intervals: exact, in O(n log n). Ties go to the set found first in
/// a deterministic order (by shrunk end, then position), so the result does
/// not depend on the input order.
pub fn decode(mut cands: Vec<Scored>) -> Vec<Scored> {
    const HALF: usize = MAX_OVERLAP / 2;
    for c in &cands {
        assert!(c.gene.len() > MAX_OVERLAP, "gene shorter than MAX_OVERLAP");
    }
    let key = |c: &Scored| (c.gene.right - HALF, c.gene.left, c.gene.strand == Strand::Reverse);
    cands.sort_by_key(key);
    let ends: Vec<usize> = cands.iter().map(|c| c.gene.right - HALF).collect();
    // best[i]: the best total over the first i candidates; take[i]: whether
    // candidate i - 1 is in that best set.
    let mut best = vec![0.0f64; cands.len() + 1];
    let mut take = vec![false; cands.len() + 1];
    let mut prev = vec![0usize; cands.len() + 1];
    for (i, c) in cands.iter().enumerate() {
        // Candidates whose shrunk interval ends by this one's shrunk start.
        let p = ends.partition_point(|&e| e <= c.gene.left + HALF);
        let with = best[p] + c.score;
        if with > best[i] {
            best[i + 1] = with;
            take[i + 1] = true;
            prev[i + 1] = p;
        } else {
            best[i + 1] = best[i];
        }
    }
    let mut out = Vec::new();
    let mut i = cands.len();
    while i > 0 {
        if take[i] {
            out.push(i - 1);
            i = prev[i];
        } else {
            i -= 1;
        }
    }
    let mut genes: Vec<Scored> = out.into_iter().map(|i| cands[i].clone()).collect();
    genes.sort_by_key(|c| (c.gene.left, c.gene.right, c.gene.strand == Strand::Reverse));
    genes
}

/// A gene's span in its strand's coordinates, on a contig of length `n`.
fn strand_span(g: &Gene, n: usize) -> (usize, usize) {
    match g.strand {
        Strand::Forward => (g.left, g.right),
        Strand::Reverse => (n - g.right, n - g.left),
    }
}

/// Background hexamer counts of all contigs, both strands.
fn background(prepared: &[Prepared]) -> HexamerCounts {
    let mut counts = HexamerCounts::new();
    for p in prepared {
        p.add_background(&mut counts);
    }
    counts
}

/// Whether the start at `chosen` (strand coordinates) of ORF `o` scores at
/// least [`CONFIDENT_MARGIN`] above every other start of `o` that gives a
/// candidate, given `scores`, those starts' scores under the model that
/// predicted the gene (in order: the starts giving a candidate come first in
/// `o.starts`). Always true if it has no rival.
fn confident(o: &Orf, scores: &[f64], chosen: usize) -> bool {
    let mut own = None;
    let mut rival = f64::NEG_INFINITY;
    for (s, &score) in o.starts.iter().zip(scores) {
        if s.pos == chosen {
            own = Some(score);
        } else {
            rival = rival.max(score);
        }
    }
    own.is_some_and(|own| own - rival >= CONFIDENT_MARGIN)
}

/// The model of the previous round, and the start scores it predicted with
/// (per contig).
#[derive(Clone, Copy)]
struct Previous<'a> {
    model: &'a Model,
    start_scores: &'a [StartScores],
}

/// Estimate the typical-coding mixture share `pi` by 1D EM (with a Jeffreys
/// +0.5 pseudocount per class) on the complete genes of `genes` at or above
/// their median length. Using a uniform length cutoff avoids both short false
/// positives (self-support) and GC selection bias.
fn estimate_typical_share_refs(coding: &CodingModel, code: &GeneticCode, prepared: &[&Prepared], genes: &[&[Scored]]) -> f64 {
    let mut lens: Vec<usize> = genes
        .iter()
        .flat_map(|gs| gs.iter().map(|s| &s.gene))
        .filter(|g| !g.partial_5p && !g.partial_3p)
        .map(|g| g.len().saturating_sub(3) / 3)
        .collect();
    if lens.len() < crate::length::MIN_GENES {
        return DEFAULT_TYPICAL_SHARE;
    }
    lens.sort_unstable();
    let median_codons = lens[lens.len() / 2];
    let stops = crate::coding::StopCodons::from_code(code);
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(lens.len() / 2 + 1);
    for (p, gs) in prepared.iter().zip(genes) {
        let n = p.seq.len();
        for g in gs.iter().map(|s| &s.gene).filter(|g| !g.partial_5p && !g.partial_3p) {
            let (a, b) = strand_span(g, n);
            let codons = (b - 3 - a) / 3;
            if codons < median_codons {
                continue;
            }
            let seq = p.strand_seq(g.strand);
            let typ = coding.score_span_encoded(seq, a, b - 3);
            let lc = match &p.dinuc_prefix {
                Some(dp) => dp.span_counts(&p.enc[0].bases, g.strand == Strand::Reverse, a, b - 3, None),
                None => crate::coding::OrfLocalCounts::from_span(seq, a, b - 3, None),
            };
            let sf = codons as f64 * coding.local_stopfree_from_counts_fast(&lc, &stops).0;
            pairs.push((typ, sf));
        }
    }
    // At least half of the ≥ MIN_GENES complete genes reach the median.
    debug_assert!(pairs.len() >= crate::length::MIN_GENES / 2);
    let m = pairs.len() as f64;
    let mut pi = INITIAL_TYPICAL_SHARE;
    for _ in 0..TYPICAL_SHARE_ITERATIONS {
        let logit_pi = (pi / (1.0 - pi)).ln();
        let mut sum_typ = 0.0;
        for &(typ, sf) in &pairs {
            sum_typ += crate::coding::sigmoid_fast(logit_pi + (typ - sf));
        }
        let next = ((sum_typ + 0.5) / (m + 1.0)).clamp(MIN_TYPICAL_SHARE, 1.0 - 1e-6);
        let diff = (next - pi).abs();
        pi = next;
        if diff < 1e-8 {
            break;
        }
    }
    pi
}

/// Train on `genes` (per contig): counts their bodies as coding, on top of
/// `bg` (with those of `extra`, per contig too, if any; so a gene in both
/// counts twice), and, if `learn` (otherwise these are flat), for the `features` on:
/// their start codons for the start prior, their start contexts (with an
/// upstream mixture if `context_mix`), their lengths and the arrangements and
/// distances of consecutive genes. Partial genes are skipped (but not for the
/// last, where only positions matter). The start prior and context are learned
/// from the genes whose start is [`confident`] under `prev`, the model that
/// predicted them, with the start scores it predicted with (all genes if
/// `None`), and centred on all genes (or
/// uncentred when `features.generative` is active).
#[allow(clippy::too_many_arguments)]
fn train(
    bg: &HexamerCounts,
    code: &GeneticCode,
    prepared: &[Prepared],
    genes: &[Vec<Scored>],
    extra: &[Vec<Scored>],
    features: Features,
    learn: bool,
    prev: Option<Previous>,
) -> (Model, TrainedModel) {
    train_masked(bg, code, prepared, genes, extra, features, learn, prev, None)
}

#[allow(clippy::too_many_arguments)]
fn train_masked(
    bg: &HexamerCounts,
    code: &GeneticCode,
    prepared: &[Prepared],
    genes: &[Vec<Scored>],
    extra: &[Vec<Scored>],
    features: Features,
    learn: bool,
    prev: Option<Previous>,
    mask: Option<&[bool]>,
) -> (Model, TrainedModel) {
    let learn_starts = features.start_prior && learn;
    let learn_context = features.context && learn;
    let mut counts = bg.clone();
    let mut lengths = LengthCounts::new();
    let mut stop_counts = [0u64; 64];
    // Confident genes for the weights, all genes for centring them.
    let mut starts = StartCounts::new();
    let mut all_starts = StartCounts::new();
    let mut ctx = learn_context.then(|| (ContextCounts::new(), ContextCounts::new()));
    let mut pairs = AdjacencyCounts::new();
    for (i, (p, gs)) in prepared.iter().zip(genes).enumerate() {
        if mask.is_some_and(|m| !m[i]) {
            continue;
        }
        let n = p.seq.len();
        if (features.adjacency || features.generative) && learn {
            p.add_pairs(&mut pairs, gs);
        }
        let find_orfs = learn_starts || ctx.is_some();
        for g in gs.iter().map(|s| &s.gene).filter(|g| !g.partial_5p && !g.partial_3p) {
            let (a, b) = strand_span(g, n);
            let seq = p.strand_seq(g.strand);
            counts.add_coding_encoded(seq, a, b - 3);
            if let Some(sc) = seq.codon(b - 3)
                && code.is_stop(sc)
            {
                stop_counts[sc] += 1;
            }
            lengths.add((b - 3 - a) / 3);
            if let Some(k) = find_orfs.then(|| p.find_orf(g.strand, b)).flatten() {
                let o = &p.orfs[k];
                let chosen = g.start_codon.map(|_| a);
                let sure = chosen.is_some_and(|c| prev.is_none_or(|prev| confident(o, p.orf_start_scores(&prev.start_scores[i], k), c)));
                all_starts.add(o, chosen, p.min_len);
                if sure {
                    starts.add(o, chosen, p.min_len);
                }
                if let Some((sure_ctx, all_ctx)) = &mut ctx {
                    // The chosen start among the ORF's candidate starts, whose
                    // windows are kept.
                    let windows = p.orf_start_windows(k);
                    match chosen.and_then(|c| o.starts[..windows.len()].iter().position(|s| s.pos == c)) {
                        Some(j) => {
                            // Only centred on: its chosen starts are enough.
                            all_ctx.add_chosen(windows[j]);
                            if sure {
                                sure_ctx.add_windows(windows, j);
                            }
                        }
                        None => {
                            all_ctx.add_encoded(&seq.bases, o, chosen, p.min_len);
                            if sure {
                                sure_ctx.add_encoded(&seq.bases, o, chosen, p.min_len);
                            }
                        }
                    }
                }
            }
        }
    }
    for (i, (p, gs)) in prepared.iter().zip(extra).enumerate() {
        if mask.is_some_and(|m| !m[i]) {
            continue;
        }
        for g in gs.iter().map(|s| &s.gene).filter(|g| !g.partial_5p && !g.partial_3p) {
            let (a, b) = strand_span(g, p.seq.len());
            counts.add_coding_encoded(p.strand_seq(g.strand), a, b - 3);
        }
    }
    let max_codons = prepared.iter().flat_map(|p| p.orfs.iter().map(|o| (o.end - o.begin) / 3)).max().unwrap_or(0);
    let length_probe = if features.length && learn { lengths.model() } else { LengthModel::flat() };
    let generative_active = features.generative && learn && length_probe.params().is_some() && pairs.apart_pairs() >= adjacency::MIN_PAIRS;
    let classes = if features.context_mix { UPSTREAM_CLASSES } else { 1 };
    let (context, context_stats) = match ctx {
        None => (ContextModel::flat(), None),
        Some((sure, all)) => {
            let (m, st) = sure.fit_stats((!generative_active).then_some(&all), classes);
            (m, Some(st))
        }
    };
    let limit = prev.and_then(|prev| prev.model.adjacency.as_ref()).map_or(Some(MAX_OVERLAP), Adjacency::limit);
    let typical_share = if features.stopfree {
        let coding = counts.model();
        let filt_p: Vec<&Prepared> = prepared
            .iter()
            .enumerate()
            .filter(|&(i, _)| mask.is_none_or(|m| m[i]))
            .map(|(_, p)| p)
            .collect();
        let filt_g: Vec<&[Scored]> = genes
            .iter()
            .enumerate()
            .filter(|&(i, _)| mask.is_none_or(|m| m[i]))
            .map(|(_, g)| g.as_slice())
            .collect();
        Some(estimate_typical_share_refs(&coding, code, &filt_p, &filt_g))
    } else {
        None
    };
    let trained = TrainedModel {
        table: code.id,
        features,
        learned: learn,
        hexamers: counts,
        stop_counts,
        starts,
        all_starts,
        context: context_stats,
        length: lengths,
        adjacency: pairs,
        overlap_limit: limit,
        typical_share,
        eb_prior: None,
        comment: None,
    };
    let mut model = build_model(&trained, code, max_codons);
    // Keep the exact fitted ContextModel (avoids +1/-1 float round-trip drift).
    model.context = context;
    (model, trained)
}

/// Build an executable [`Model`] from exported [`TrainedModel`] sufficient
/// statistics.
fn build_model(trained: &TrainedModel, code: &GeneticCode, max_orf_codons: usize) -> Model {
    let coding = trained.hexamers.model();
    let bg_stops = trained.hexamers.bg_stop_probs(code);
    let coding_start_mass = trained.hexamers.coding_start_mass(code);
    build_model_with_coding(trained, code, max_orf_codons, coding, bg_stops, coding_start_mass)
}

/// As [`build_model`], using an already-constructed [`CodingModel`] and its
/// matching `(bg_stops, coding_start_mass)` (for conjugate MAP adaptation
/// without `+1` uniform-pseudocount dilution).
fn build_model_with_coding(
    trained: &TrainedModel,
    code: &GeneticCode,
    max_orf_codons: usize,
    coding: CodingModel,
    bg_stops: [f64; 64],
    coding_start_mass: f64,
) -> Model {
    let adjacency = trained.features.adjacency.then(|| match (trained.learned, trained.features.any_overlap) {
        (false, _) => Adjacency::zero(),
        (true, false) => trained.adjacency.model(),
        (true, true) => trained.adjacency.model_any_overlap(trained.overlap_limit),
    });
    build_model_parts(
        trained.features,
        trained.learned,
        &trained.stop_counts,
        &trained.starts,
        &trained.all_starts,
        trained.context.as_ref(),
        &trained.length,
        &trained.adjacency,
        trained.typical_share,
        code,
        max_orf_codons,
        coding,
        bg_stops,
        coding_start_mass,
        adjacency,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_model_parts(
    features: Features,
    learn: bool,
    stop_counts: &[u64; 64],
    starts_cnt: &StartCounts,
    all_starts_cnt: &StartCounts,
    context_stats: Option<&crate::context::ContextStats>,
    length_cnt: &LengthCounts,
    adj_cnt: &AdjacencyCounts,
    typical_share: Option<f64>,
    code: &GeneticCode,
    max_orf_codons: usize,
    mut coding: CodingModel,
    bg_stops: [f64; 64],
    coding_start_mass: f64,
    adjacency: Option<Adjacency>,
) -> Model {
    let start = if features.start_prior && learn {
        starts_cnt.prior_centred_on(all_starts_cnt)
    } else {
        StartPrior::flat()
    };
    let mut length = if features.length && learn { length_cnt.model() } else { LengthModel::flat() };
    length.tabulate(max_orf_codons);
    let generative_active = features.generative && learn && length.params().is_some() && adj_cnt.apart_pairs() >= adjacency::MIN_PAIRS;
    let context = context_stats.map_or_else(ContextModel::flat, crate::context::ContextStats::model);
    let mut stop_w = [0.0f64; 64];
    let (gene_prior, saved_ig_per_bp, start_presence) = if generative_active {
        let n_stops = (0..64).filter(|&c| code.is_stop(c)).count() as f64;
        let tot_g = stop_counts.iter().sum::<u64>() as f64;
        if tot_g > 0.0 && n_stops > 0.0 {
            for c in 0..64 {
                if code.is_stop(c) && bg_stops[c] > 0.0 {
                    let pg = (stop_counts[c] as f64 + 1.0) / (tot_g + n_stops);
                    stop_w[c] = (pg / bg_stops[c]).ln();
                }
            }
        }
        let q = 1.0 / (1.0 + adj_cnt.mean_apart());
        let sp = -(coding_start_mass.max(1e-9)).ln();
        ((0.5 * q).ln(), -(1.0 - q).ln(), sp)
    } else {
        (0.0, 0.0, 0.0)
    };
    if let Some(pi) = typical_share {
        coding.set_stopfree(code, pi);
    }
    Model {
        coding,
        start,
        stop_w,
        generative_active,
        gene_prior,
        saved_ig_per_bp,
        start_presence,
        nonneg_shared: features.generative,
        context,
        length,
        adjacency,
    }
}

/// Precompute per-ORF `(sf_rate, sf_stop_adj)` from background hexamer counts.
fn populate_sf_rates(prepared: &mut [Prepared], bg: &HexamerCounts, code: &GeneticCode) {
    populate_sf_rates_parallel(prepared, bg, code, 1);
}

fn populate_sf_rates_parallel(prepared: &mut [Prepared], bg: &HexamerCounts, code: &GeneticCode, threads: usize) {
    let bg_model = bg.model();
    let bg_stops = bg.bg_stop_probs(code);
    let ln_bg_stops: [f64; 64] = bg_stops.map(|p| if p > 0.0 { crate::coding::fast_ln(p) } else { f64::NEG_INFINITY });
    let stops = crate::coding::StopCodons::from_code(code);
    if threads <= 1 || prepared.len() <= 1 {
        for p in prepared.iter_mut() {
            if p.dinuc_prefix.is_none() {
                p.dinuc_prefix = crate::coding::DinucPrefix::new(&p.enc[0]);
            }
            p.sf_rates = compute_contig_sf_rates(p, p.dinuc_prefix.as_ref(), &bg_model, &bg_stops, &ln_bg_stops, &stops);
        }
        return;
    }
    let weights: Vec<usize> = prepared.iter().map(|p| p.seq.len()).collect();
    let results = crate::parallel::map_weighted(&weights, threads, |i| {
            let p = &prepared[i];
            let new_prefix = if p.dinuc_prefix.is_none() { crate::coding::DinucPrefix::new(&p.enc[0]) } else { None };
            let prefix_ref = p.dinuc_prefix.as_ref().or(new_prefix.as_ref());
            let rates = compute_contig_sf_rates(p, prefix_ref, &bg_model, &bg_stops, &ln_bg_stops, &stops);
            (new_prefix, rates)
        });
    for (p, (new_prefix, rates)) in prepared.iter_mut().zip(results) {
        if let Some(dp) = new_prefix {
            p.dinuc_prefix = Some(dp);
        }
        p.sf_rates = rates;
    }
}

fn compute_contig_sf_rates(
    p: &Prepared,
    dinuc_prefix: Option<&crate::coding::DinucPrefix>,
    bg_model: &CodingModel,
    bg_stops: &[f64; 64],
    ln_bg_stops: &[f64; 64],
    stops: &crate::coding::StopCodons,
) -> Vec<(f64, f64)> {
    let fwd_bases = &p.enc[0].bases;
    p.orfs
        .iter()
        .map(|o| {
            let seq = match o.strand {
                Strand::Forward => &p.enc[0],
                Strand::Reverse => &p.enc[1],
            };
            let be = body_end(o);
            let sc = (!o.open_3p).then(|| seq.codon(o.end - 3)).flatten();
            let lc = match dinuc_prefix {
                Some(prefix) => prefix.span_counts(fwd_bases, o.strand == Strand::Reverse, o.begin, be, sc),
                None => crate::coding::OrfLocalCounts::from_span(seq, o.begin, be, sc),
            };
            let (rate, p_loc) = bg_model.local_stopfree_from_counts_fast(&lc, stops);
            let adj = match sc {
                Some(c) if p_loc > 0.0 && bg_stops[c] > 0.0 => ln_bg_stops[c] - crate::coding::fast_ln(p_loc),
                _ => 0.0,
            };
            (rate, adj)
        })
        .collect()
}

fn predict_contig(p: &Prepared, model: &Model, start_scores: &mut StartScores) -> Vec<Scored> {
    predict_contig_with_score(p, model, start_scores).0
}

/// As [`predict_contig`], also returning the optimal parse score (total DP
/// log-likelihood ratio against the all-intergenic null).
fn predict_contig_with_score(p: &Prepared, model: &Model, start_scores: &mut StartScores) -> (Vec<Scored>, f64) {
    let mut scratch = ScoringScratch::default();
    predict_contig_with_score_scratch(p, model, start_scores, &mut scratch)
}

fn predict_contig_with_score_scratch(
    p: &Prepared,
    model: &Model,
    start_scores: &mut StartScores,
    scratch: &mut ScoringScratch,
) -> (Vec<Scored>, f64) {
    let n = p.seq.len();
    p.context_weights_into(model, &mut scratch.context);
    match &model.adjacency {
        // No overlap limit: overlapping genes count their shared bases once,
        // which needs each candidate's coding evidence.
        Some(beta) if beta.limit().is_none() => {
            // Flat arena holding suffix scores only for ORFs with positive candidates.
            scratch.arena.clear();
            scratch.cands.clear();
            scratch.evidence.clear();
            let mut evidence = std::mem::take(&mut scratch.evidence);
            for (k, o) in p.orfs.iter().enumerate() {
                let Some(sb) = score_begin(o) else { continue };
                let suffix = match p.sf_rates.get(k) {
                    Some(&(r, adj)) => model.coding.orf_suffix_scores_with_rate(
                        p.strand_seq(o.strand),
                        sb,
                        body_end(o),
                        r,
                        if model.generative_active { adj } else { 0.0 },
                        std::mem::take(&mut scratch.spare),
                    ),
                    None => model.coding.orf_suffix_scores_in(p.strand_seq(o.strand), sb, body_end(o), std::mem::take(&mut scratch.spare)),
                };
                let ctx = &scratch.context[p.start_offsets[k]..p.start_offsets[k + 1]];
                scratch.buf.clear();
                orf_candidates_scored(o, p.strand_seq(o.strand), model, n, MIN_GENE_LEN, sb, &suffix, ctx, start_scores, &mut scratch.buf);
                if scratch.buf.iter().any(|c| c.score > 0.0) {
                    let slot = scratch.arena.push(&suffix);
                    let has_sf = suffix.has_stopfree();
                    for c in scratch.buf.drain(..).filter(|c| c.score > 0.0) {
                        let (begin, _) = strand_span(&c.gene, n);
                        let first = (begin - sb) / 3;
                        let mix_all = if has_sf { suffix.score_at(first) } else { 0.0 };
                        evidence.push(adjacency::Evidence { orf: slot, first, stop: !o.open_3p, mix_all });
                        scratch.cands.push(c);
                    }
                }
                scratch.spare = suffix.typical;
            }
            let shared = adjacency::SharedBases {
                scores: &scratch.arena,
                evidence,
                nonneg: model.nonneg_shared,
                saved_ig_per_bp: model.saved_ig_per_bp,
            };
            let res = match p.circle {
                Some(n) => adjacency::decode_circle(&scratch.cands, Some(&shared), beta, n),
                None => adjacency::decode_counting_once_with_score_into(&scratch.cands, &shared, beta, &mut scratch.dp),
            };
            scratch.evidence = shared.evidence;
            res
        }
        beta => {
            let cands = candidates(p, model, &scratch.context, start_scores);
            match (p.circle, beta) {
                (Some(n), Some(beta)) => adjacency::decode_circle(&cands, None, beta, n),
                (Some(n), None) => adjacency::decode_circle(&cands, None, &Adjacency::zero(), n),
                (None, Some(beta)) => adjacency::decode_with_score(cands, beta),
                (None, None) => {
                    let gs = decode(cands);
                    let s = gs.iter().map(|c| c.score).sum();
                    (gs, s)
                }
            }
        }
    }
}

/// The candidate genes of a contig with a positive score.
fn candidates(p: &Prepared, model: &Model, context: &[f64], start_scores: &mut StartScores) -> Vec<Scored> {
    let n = p.seq.len();
    let mut out = Vec::new();
    let mut spare = Vec::new();
    for (k, o) in p.orfs.iter().enumerate() {
        let Some(sb) = score_begin(o) else { continue };
        let ctx = &context[p.start_offsets[k]..p.start_offsets[k + 1]];
        let suffix = match p.sf_rates.get(k) {
            Some(&(r, adj)) => model.coding.orf_suffix_scores_with_rate(
                p.strand_seq(o.strand),
                sb,
                body_end(o),
                r,
                if model.generative_active { adj } else { 0.0 },
                std::mem::take(&mut spare),
            ),
            None => model.coding.orf_suffix_scores_in(p.strand_seq(o.strand), sb, body_end(o), std::mem::take(&mut spare)),
        };
        let before = out.len();
        orf_candidates_scored(o, p.strand_seq(o.strand), model, n, MIN_GENE_LEN, sb, &suffix, ctx, start_scores, &mut out);
        // Only those scoring above zero, in order.
        let mut kept = before;
        for i in before..out.len() {
            if out[i].score > 0.0 {
                out.swap(kept, i);
                kept += 1;
            }
        }
        out.truncate(kept);
        spare = suffix.typical;
    }
    out
}

/// Run hard EM from the seed gene sets: train, predict with `predict`, repeat
/// until the prediction stops changing or after `max_rounds` rounds. The
/// start prior, start context and length prior (if in `features`) are
/// learned from the second round on. With [`Features::seed_coding`], every
/// round's coding chain is trained on the seed too. `predict` must append
/// the scores of every ORF's starts to the [`StartScores`] it is given (laid
/// out by [`Prepared::start_offsets`]).
fn self_train<F>(prepared: &mut [Prepared], code: &GeneticCode, seed: Vec<Vec<Scored>>, features: Features, max_rounds: usize, predict: F) -> Prediction
where
    F: Fn(&Prepared, &Model, &mut StartScores) -> Vec<Scored> + Sync,
{
    self_train_state(prepared, code, seed, features, max_rounds, 1, predict).0
}

fn self_train_state<F>(
    prepared: &mut [Prepared],
    code: &GeneticCode,
    seed: Vec<Vec<Scored>>,
    features: Features,
    max_rounds: usize,
    threads: usize,
    predict: F,
) -> (Prediction, Vec<StartScores>, Vec<Vec<Scored>>)
where
    F: Fn(&Prepared, &Model, &mut StartScores) -> Vec<Scored> + Sync,
{
    assert!(max_rounds >= 1, "at least one training round is needed");
    let mut bg = background(prepared);
    if features.stopfree {
        populate_sf_rates_parallel(prepared, &bg, code, threads);
    }
    // The seed's coding counts, the same every round (a gene in both counts
    // twice), are counted once, with the background.
    if features.seed_coding {
        for (p, gs) in prepared.iter().zip(&seed) {
            for g in gs.iter().map(|s| &s.gene).filter(|g| !g.partial_5p && !g.partial_3p) {
                let (a, b) = strand_span(g, p.seq.len());
                bg.add_coding_encoded(p.strand_seq(g.strand), a, b - 3);
            }
        }
    }
    let extra: Vec<Vec<Scored>> = Vec::new();
    let mut genes = seed.clone();
    let mut rounds = Vec::new();
    let mut prev: Option<Model> = None;
    let mut last_trained: Option<TrainedModel> = None;
    let weights: Vec<usize> = prepared.iter().map(|p| p.seq.len()).collect();
    // The start scores of the previous round's model and of this round's.
    let mut prev_scores: Vec<StartScores> = vec![Vec::new(); prepared.len()];
    let mut scores: Vec<StartScores> = vec![Vec::new(); prepared.len()];
    for round in 0..max_rounds {
        let previous = prev.as_ref().map(|model| Previous { model, start_scores: &prev_scores });
        let (model, trained) = train(&bg, code, prepared, &genes, &extra, features, round > 0, previous);
        let next: Vec<Vec<Scored>> = if threads > 1 && prepared.len() > 1 {
            let pairs: Vec<(Vec<Scored>, StartScores)> = crate::parallel::map_weighted(&weights, threads, |i| {
                let p = &prepared[i];
                let mut s = Vec::new();
                let gs = predict(p, &model, &mut s);
                assert_eq!(s.len(), *p.start_offsets.last().expect("offsets start at 0"), "a start score per candidate start");
                (gs, s)
            });
            let (next_genes, next_scores): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
            scores = next_scores;
            next_genes
        } else {
            prepared
                .iter()
                .zip(&mut scores)
                .map(|(p, s)| {
                    s.clear();
                    let genes = predict(p, &model, s);
                    assert_eq!(s.len(), *p.start_offsets.last().expect("offsets start at 0"), "a start score per candidate start");
                    genes
                })
                .collect()
        };
        std::mem::swap(&mut prev_scores, &mut scores);
        let stats = round_stats(prepared, &next, &genes, &model);
        let same = stats.new == 0 && stats.genes == genes.iter().map(Vec::len).sum::<usize>();
        rounds.push(stats);
        genes = next;
        prev = Some(model);
        last_trained = Some(trained);
        if same {
            break;
        }
    }
    (Prediction { genes, rounds, model: last_trained, heterogeneity: None, held_out_llr: None }, prev_scores, seed)
}

/// Universal codon-position frame score for seeding self-training.
///
/// In GC-rich genomes (≥ 68% GC), real genes have very high GC3 so their
/// in-phase antisense (−1) shadow ORFs have very high GC1 (almost no `T`,
/// where all stop codons begin) and are often longer than the real genes:
/// seeding by raw ORF length then locks EM onto the shadow strand. This
/// score uses two universal properties of prokaryotic coding sequences across
/// all GC contents:
/// - `sym = max(0, (GC1 + GC3) / 2 − GC2)`: symmetric between the real frame
///   and antisense −1, while penalizing the four other frames where GC2 is
///   elevated;
/// - `antisym = (R1 − Y1 + R3 − Y3) / 2 + (2·GC − 1)·(GC3 − GC1)`: flips sign
///   under antisense −1 (which swaps positions 1 and 3 and complements bases),
///   using the ORF's own GC so AT-rich islands/plasmids are not penalized by
///   the host's GC.
fn codon_frame_seed_score(seq: &Encoded, begin: usize, body_end: usize) -> f64 {
    let mut cnt = [[0u32; 4]; 3];
    let mut i = begin;
    while i + 3 <= body_end {
        let (b0, b1, b2) = (seq.bases[i], seq.bases[i + 1], seq.bases[i + 2]);
        if (b0 | b1 | b2) & crate::code::NO_BASE == 0 {
            cnt[0][b0 as usize] += 1;
            cnt[1][b1 as usize] += 1;
            cnt[2][b2 as usize] += 1;
        }
        i += 3;
    }
    let n = (cnt[0][0] + cnt[0][1] + cnt[0][2] + cnt[0][3]) as f64;
    if n == 0.0 {
        return 0.0;
    }
    let gc1 = (cnt[0][1] + cnt[0][2]) as f64 / n;
    let gc2 = (cnt[1][1] + cnt[1][2]) as f64 / n;
    let gc3 = (cnt[2][1] + cnt[2][2]) as f64 / n;
    let gc = (gc1 + gc2 + gc3) / 3.0;
    let r1_y1 = ((cnt[0][0] + cnt[0][2]) as f64 - (cnt[0][1] + cnt[0][3]) as f64) / n;
    let r3_y3 = ((cnt[2][0] + cnt[2][2]) as f64 - (cnt[2][1] + cnt[2][3]) as f64) / n;
    let antisym = 0.5 * (r1_y1 + r3_y3) + (2.0 * gc - 1.0) * (gc3 - gc1);
    let sym = (0.5 * (gc1 + gc3) - gc2).max(0.0);
    n * (sym + antisym)
}

/// Predict the genes of a genome (one or more contigs, trained together),
/// with at most `max_rounds` (≥ 1) rounds of self-training.
pub fn predict(contigs: &[&[u8]], code: &GeneticCode, features: Features, max_rounds: usize) -> Prediction {
    predict_with_options(contigs, code, features, max_rounds, GenomicsOptions::default())
}

/// Predict the genes of a genome with optional multi-contig heterogeneity
/// diagnostics and per-contig Empirical Bayes adaptation ([`GenomicsOptions`]).
pub fn predict_with_options(
    contigs: &[&[u8]],
    code: &GeneticCode,
    features: Features,
    max_rounds: usize,
    opts: GenomicsOptions,
) -> Prediction {
    let threads = opts.threads.max(1);
    let mut prepared = prepare_parallel(contigs, code, MIN_GENE_LEN, opts.closed, opts.topology, threads);
    let circles: Vec<Option<usize>> = prepared.iter().map(|p| p.circle).collect();
    let weights: Vec<usize> = prepared.iter().map(|p| p.seq.len()).collect();
    // Seed from ORFs >= MIN_SEED_LEN resolved by universal codon-position
    // frame score (falling back to the `longest` baseline if too few ORFs
    // score positive, e.g. on tiny or artificial sequences).
    let frame_seed: Vec<Vec<Scored>> = crate::parallel::map_weighted(&weights, threads, |i| {
        let p = &prepared[i];
        let cands: Vec<Scored> = baseline::candidates_from_orfs(&p.orfs, p.seq.len(), StartRule::Longest)
            .into_iter()
            .filter(|g| g.len() >= MIN_SEED_LEN)
            .filter_map(|gene| {
                let (a, b) = strand_span(&gene, p.seq.len());
                let be = if gene.partial_3p { b } else { b - 3 };
                let sc = codon_frame_seed_score(p.strand_seq(gene.strand), a, be);
                (sc > 0.0).then_some(Scored { gene, score: sc })
            })
            .collect();
        match p.circle {
            Some(n) => adjacency::decode_circle(&cands, None, &Adjacency::zero(), n).0,
            None => decode(cands),
        }
    });
    let seed = if frame_seed.iter().map(Vec::len).sum::<usize>() >= crate::length::MIN_GENES {
        frame_seed
    } else {
        crate::parallel::map_weighted(&weights, threads, |i| {
            let p = &prepared[i];
            baseline::predict_from_orfs(&p.orfs, p.seq.len(), StartRule::Longest, p.circle)
                .into_iter()
                .filter(|g| g.len() >= MIN_SEED_LEN)
                .map(|gene| Scored { gene, score: 0.0 })
                .collect()
        })
    };
    let (mut pred, prev_scores, seed) = self_train_state(&mut prepared, code, seed, features, max_rounds, threads, predict_contig);
    pred.held_out_llr = pred.model.as_ref().map(|m| {
        let bodies: Vec<(&Encoded, usize, usize)> = prepared
            .iter()
            .zip(&pred.genes)
            .flat_map(|(p, gs)| {
                gs.iter().map(|s| {
                    let (a, b) = strand_span(&s.gene, p.seq.len());
                    (p.strand_seq(s.gene.strand), a, if s.gene.partial_3p { b } else { b - 3 })
                })
            })
            .collect();
        m.hexamers.held_out_llr(&bodies, code)
    });
    if (opts.check_contigs || opts.adapt_contigs) && prepared.len() >= 2 {
        fit_contigs(&mut pred, prepared, prev_scores, &seed, code, features, opts);
    }
    on_contigs(circles, &mut pred.genes);
    pred
}

/// After self-training on several contigs, analyze how each fits the model.
/// With [`GenomicsOptions::adapt_contigs`], refit without the discordant ones
/// and adapt the model to each of them.
fn fit_contigs(
    pred: &mut Prediction,
    mut prepared: Vec<Prepared>,
    mut prev_scores: Vec<StartScores>,
    seed: &[Vec<Scored>],
    code: &GeneticCode,
    features: Features,
    opts: GenomicsOptions,
) {
    let threads = opts.threads.max(1);
    let Some(mut host_trained) = pred.model.clone() else {
        return;
    };

    // Build per-contig observations and run scale-matched heterogeneity analysis.
    let gene_vecs: Vec<Vec<Gene>> = pred.genes.iter().map(|gs| gs.iter().map(|s| s.gene.clone()).collect()).collect();
    let obs: Vec<crate::heterogeneity::ContigObs> = prepared
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let n = p.seq.len();
            let len = p.contig_len();
            let forward = &p.enc[0].bases;
            // On a circle, not the cut.
            let origin = p.circle.map_or(0, |n| baseline::origin(&gene_vecs[i], n));
            let bases = match p.circle {
                Some(_) => Cow::Owned([&forward[origin..len], &forward[..origin + 3]].concat()),
                None => Cow::Borrowed(&forward[..]),
            };
            let (start_events, ctx_events) = crate::heterogeneity::extract_start_events(&gene_vecs[i], origin, len, |g| {
                let (a, b) = strand_span(g, n);
                let k = p.find_orf(g.strand, b)?;
                let o = &p.orfs[k];
                if !confident(o, p.orf_start_scores(&prev_scores[i], k), a) {
                    return None;
                }
                let st_idx = starts::index(g.start_codon?);
                let windows = p.orf_start_windows(k);
                let ctx_win = o.starts[..windows.len()]
                    .iter()
                    .position(|s| s.pos == a)
                    .map(|j| {
                        let mut up = [crate::code::NO_BASE; crate::context::UP];
                        up.copy_from_slice(&windows[j][..crate::context::UP]);
                        up
                    });
                Some((st_idx, ctx_win))
            });
            crate::heterogeneity::ContigObs {
                len,
                origin,
                bases,
                enc_fwd: &p.enc[0],
                enc_rev: &p.enc[1],
                genes: &gene_vecs[i],
                start_events,
                ctx_events,
            }
        })
        .collect();
    let mut het = crate::heterogeneity::analyze(&obs, code);

    if opts.adapt_contigs && host_trained.learned && het.contigs.iter().any(ContigFit::is_discordant) {
        let is_host: Vec<bool> = het.contigs.iter().map(|c| !c.is_discordant()).collect();
        let total_bases: usize = prepared.iter().map(Prepared::contig_len).sum();
        let host_bases: usize = prepared
            .iter()
            .zip(&is_host)
            .filter(|(_, h)| **h)
            .map(|(p, _)| p.contig_len())
            .sum();
        let host_complete: usize = pred
            .genes
            .iter()
            .zip(&is_host)
            .filter(|(_, h)| **h)
            .flat_map(|(gs, _)| gs.iter())
            .filter(|s| !s.gene.partial_5p && !s.gene.partial_3p)
            .count();

        // 1. Clean host refit excluding strongly discordant contigs so plasmids
        //    or MAG contamination do not pollute the host model.
        if host_bases * 2 >= total_bases && host_complete >= crate::length::MIN_GENES {
            let mut host_bg = HexamerCounts::new();
            for (i, p) in prepared.iter().enumerate() {
                if !is_host[i] {
                    continue;
                }
                p.add_background(&mut host_bg);
            }
            if features.stopfree {
                let bg_model = host_bg.model();
                let bg_stops = host_bg.bg_stop_probs(code);
                let stops = crate::coding::StopCodons::from_code(code);
                for (i, p) in prepared.iter_mut().enumerate() {
                    if !is_host[i] {
                        continue;
                    }
                    if p.dinuc_prefix.is_none() {
                        p.dinuc_prefix = crate::coding::DinucPrefix::new(&p.enc[0]);
                    }
                    let fwd_bases = &p.enc[0].bases;
                    p.sf_rates = p
                        .orfs
                        .iter()
                        .map(|o| {
                            let seq = match o.strand {
                                Strand::Forward => &p.enc[0],
                                Strand::Reverse => &p.enc[1],
                            };
                            let be = body_end(o);
                            let sc = (!o.open_3p).then(|| seq.codon(o.end - 3)).flatten();
                            let lc = match &p.dinuc_prefix {
                                Some(prefix) => prefix.span_counts(fwd_bases, o.strand == Strand::Reverse, o.begin, be, sc),
                                None => crate::coding::OrfLocalCounts::from_span(seq, o.begin, be, sc),
                            };
                            let (rate, p_loc) = bg_model.local_stopfree_from_counts_fast(&lc, &stops);
                            let adj = match sc {
                                Some(c) if p_loc > 0.0 && bg_stops[c] > 0.0 => (bg_stops[c] / p_loc).ln(),
                                _ => 0.0,
                            };
                            (rate, adj)
                        })
                        .collect();
                }
            }
            if features.seed_coding {
                for (i, (p, gs)) in prepared.iter().zip(seed).enumerate() {
                    if !is_host[i] {
                        continue;
                    }
                    for g in gs.iter().map(|s| &s.gene).filter(|g| !g.partial_5p && !g.partial_3p) {
                        let (a, b) = strand_span(g, p.seq.len());
                        host_bg.add_coding_encoded(p.strand_seq(g.strand), a, b - 3);
                    }
                }
            }
            let extra: Vec<Vec<Scored>> = Vec::new();
            let max_codons = prepared.iter().flat_map(|p| p.orfs.iter().map(|o| (o.end - o.begin) / 3)).max().unwrap_or(0);
            let mut cur_model = build_model(&host_trained, code, max_codons);
            let host_indices: Vec<usize> = (0..prepared.len()).filter(|&i| is_host[i]).collect();
            let host_weights: Vec<usize> = host_indices.iter().map(|&i| prepared[i].seq.len()).collect();
            for _ in 0..HOST_REFIT_ROUNDS {
                let previous = Some(Previous { model: &cur_model, start_scores: &prev_scores });
                let (model, trained) = train_masked(
                    &host_bg,
                    code,
                    &prepared,
                    &pred.genes,
                    &extra,
                    features,
                    true,
                    previous,
                    Some(&is_host),
                );
                let host_results: Vec<(Vec<Scored>, StartScores)> =
                    crate::parallel::map_weighted(&host_weights, threads, |k| {
                        let i = host_indices[k];
                        let mut sc = Vec::new();
                        let next = predict_contig(&prepared[i], &model, &mut sc);
                        (next, sc)
                    });
                let mut changed = false;
                for (&i, (next, sc)) in host_indices.iter().zip(host_results) {
                    if next.len() != pred.genes[i].len()
                        || next.iter().zip(&pred.genes[i]).any(|(a, b)| a.gene != b.gene)
                    {
                        changed = true;
                    }
                    pred.genes[i] = next;
                    prev_scores[i] = sc;
                }
                cur_model = model;
                host_trained = trained;
                if !changed {
                    break;
                }
            }
            pred.model = Some(host_trained.clone());
        }

        // 2. Per-contig James-Stein Empirical Bayes MAP adaptation on each
        //    discordant contig that has at least one complete gene.
        let stops = crate::coding::StopCodons::from_code(code);
        let mut disc_jobs: Vec<(usize, Prepared, Vec<Scored>, StartScores)> = Vec::new();
        for (i, p) in prepared.into_iter().enumerate() {
            if is_host[i] {
                continue;
            }
            let has_complete = pred.genes[i].iter().any(|s| !s.gene.partial_5p && !s.gene.partial_3p);
            if !has_complete {
                continue;
            }
            let old_genes = std::mem::take(&mut pred.genes[i]);
            let old_scores = std::mem::take(&mut prev_scores[i]);
            disc_jobs.push((i, p, old_genes, old_scores));
        }
        let disc_weights: Vec<usize> = disc_jobs.iter().map(|(_, p, _, _)| p.seq.len()).collect();
        let disc_indices: Vec<usize> = disc_jobs.iter().map(|(i, _, _, _)| *i).collect();
        let mut disc_slots: Vec<Option<(Prepared, Vec<Scored>, StartScores)>> =
            disc_jobs.into_iter().map(|(_, p, g, s)| Some((p, g, s))).collect();
        let disc_results = if threads > 1 && disc_slots.len() > 1 {
            let moved: Vec<_> = disc_slots.into_iter().map(std::sync::Mutex::new).collect();
            crate::parallel::map_weighted(&disc_weights, threads, |k| {
                let (mut p, old_genes, old_scores) = moved[k].lock().unwrap().take().unwrap();
                adapt_discordant_contig(&mut p, old_genes, old_scores, &host_trained, features, code, &stops)
            })
        } else {
            disc_slots
                .iter_mut()
                .map(|slot| {
                    let (mut p, old_genes, old_scores) = slot.take().unwrap();
                    adapt_discordant_contig(&mut p, old_genes, old_scores, &host_trained, features, code, &stops)
                })
                .collect()
        };
        for (i, (new_genes, changed, density)) in disc_indices.into_iter().zip(disc_results) {
            het.contigs[i].adapted = changed;
            het.contigs[i].genes = new_genes.len();
            het.contigs[i].coding_density = density;
            pred.genes[i] = new_genes;
        }
    }

    pred.heterogeneity = Some(het);
}

fn adapt_discordant_contig(
    p: &mut Prepared,
    old_genes: Vec<Scored>,
    old_scores: StartScores,
    host_trained: &TrainedModel,
    features: Features,
    code: &GeneticCode,
    stops: &crate::coding::StopCodons,
) -> (Vec<Scored>, bool, f64) {
    let n = p.seq.len();
    let mut obs_hex = HexamerCounts::new();
    p.add_background(&mut obs_hex);
    let mut obs_starts = StartCounts::new();
    let mut obs_ctx = ContextCounts::new();
    let mut obs_lengths = LengthCounts::new();
    for g in old_genes.iter().map(|s| &s.gene) {
        let (a, b) = strand_span(g, n);
        let seq = p.strand_seq(g.strand);
        let body_b = if g.partial_3p { b } else { b - 3 };
        obs_hex.add_coding_encoded(seq, a, body_b);
        if !g.partial_5p && !g.partial_3p {
            obs_lengths.add((b - 3 - a) / 3);
        }
        if !g.partial_5p
            && let Some(k) = p.find_orf(g.strand, b)
        {
            let o = &p.orfs[k];
            let chosen = g.start_codon.map(|_| a);
            if chosen.is_some_and(|c| confident(o, p.orf_start_scores(&old_scores, k), c)) {
                obs_starts.add(o, chosen, p.min_len);
                let windows = p.orf_start_windows(k);
                if let Some(j) = chosen.and_then(|c| o.starts[..windows.len()].iter().position(|s| s.pos == c)) {
                    obs_ctx.add_windows(windows, j);
                }
            }
        }
    }
    let eb = crate::heterogeneity::estimate_contig_eb_prior(
        host_trained,
        &obs_hex,
        &obs_starts,
        &obs_ctx,
        &obs_lengths,
    );
    let mut prior_model = host_trained.clone();
    prior_model.eb_prior = Some(eb);
    let local_counts: Vec<crate::coding::OrfLocalCounts> = if features.stopfree {
        if p.dinuc_prefix.is_none() {
            p.dinuc_prefix = crate::coding::DinucPrefix::new(&p.enc[0]);
        }
        let fwd_bases = &p.enc[0].bases;
        p.orfs
            .iter()
            .map(|o| {
                let s = match o.strand {
                    Strand::Forward => &p.enc[0],
                    Strand::Reverse => &p.enc[1],
                };
                let be = body_end(o);
                let sc = (!o.open_3p).then(|| s.codon(o.end - 3)).flatten();
                match &p.dinuc_prefix {
                    Some(prefix) => prefix.span_counts(fwd_bases, o.strand == Strand::Reverse, o.begin, be, sc),
                    None => crate::coding::OrfLocalCounts::from_span(s, o.begin, be, sc),
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let adapt_prior = AdaptPrior::new(&prior_model, None, None);
    let new_genes = adapt_contig_core(
        p,
        &local_counts,
        &adapt_prior,
        code,
        stops,
        old_genes.clone(),
        old_scores,
        DISCORDANT_ADAPT_ROUNDS,
        false,
    );
    let changed = new_genes.len() != old_genes.len()
        || new_genes.iter().zip(&old_genes).any(|(a, b)| a.gene != b.gene);
    let raw_genes: Vec<Gene> = new_genes.iter().map(|s| s.gene.clone()).collect();
    let density = crate::covered_bases(&raw_genes, p.contig_len()) as f64 / p.contig_len().max(1) as f64;
    (new_genes, changed, density)
}

/// Options for metagenomic bank prediction ([`predict_with_bank`]).
#[derive(Clone, Copy, Debug)]
pub struct BankOptions {
    /// If `Some(w)`, evaluate only bank models whose GC is within `w` of the
    /// contig's GC (always keeping the closest model per translation table).
    pub gc_window: Option<f64>,
    /// If `Some(m)` (with `m >= 1`), run two-stage bank screening: rank all
    /// GC-eligible models within each translation table by exact null-model
    /// log-likelihood `ln P_null(contig | M_k)` and run full DP evaluation only
    /// on the top `m` models per translation table (deterministic tie-break by
    /// bank index). `None` evaluates every GC-eligible model with full DP.
    pub screen_top: Option<usize>,
    /// Adapt the winning bank model to each contig (with at least one complete
    /// gene) via MAP-EM.
    pub adapt: bool,
    /// Optional manual override for MAP adaptation prior strength in effective
    /// genes. When `None` (and `adapt` is true), each bank model uses its own
    /// data-driven [`crate::model::EmpiricalPrior`] estimated from within-cluster
    /// dispersion during pooling.
    pub adapt_prior_genes: Option<f64>,
    /// Number of MAP adaptation EM rounds (default 3 when `adapt` is true).
    pub adapt_rounds: usize,
    /// Closed ends (`-c`): disallow partial genes running off contig edges.
    pub closed: bool,
    /// Whether the contigs are circular, allowing genes to cross the origin.
    pub topology: Topology,
    /// Worker threads across contigs (`1` = single-threaded).
    pub threads: usize,
}

impl Default for BankOptions {
    fn default() -> Self {
        BankOptions {
            gc_window: None,
            screen_top: None,
            adapt: false,
            adapt_prior_genes: None,
            adapt_rounds: 0,
            closed: false,
            topology: Topology::Linear,
            threads: 1,
        }
    }
}

impl BankOptions {
    /// Default metagenomic mode settings: GC pre-filter window of 0.12 (always
    /// retaining the closest model per translation table), two-stage null-model
    /// screening keeping the top 8 models per translation table for full DP
    /// evaluation, and threshold-free Empirical Bayes MAP adaptation for 3
    /// rounds on any contig with at least one complete gene.
    pub const fn meta_default() -> Self {
        Self {
            gc_window: Some(META_GC_WINDOW),
            screen_top: Some(META_SCREEN_TOP),
            adapt: true,
            adapt_prior_genes: None,
            adapt_rounds: META_ADAPT_ROUNDS,
            closed: false,
            topology: Topology::Linear,
            threads: 1,
        }
    }
}

/// Per-contig summary returned by [`predict_with_bank`].
#[derive(Clone, Debug)]
pub struct BankChoice {
    /// Index into `bank.models` of the winning model.
    pub model_idx: usize,
    /// Name of the winning model.
    pub model_name: String,
    /// Translation table of the winning model.
    pub table: u8,
    /// Contig GC fraction.
    pub contig_gc: f64,
    /// Winning model's training GC fraction.
    pub model_gc: f64,
    /// Joint log-likelihood `ln P(contig, best_parse | model)` of the winner.
    pub log_lik: f64,
}

/// Precomputed prior state for fast repeated MAP adaptation across contigs.
struct AdaptPrior {
    prior: TrainedModel,
    coding: crate::coding::AdaptedCodingPrior,
    prior_adj: Option<Adjacency>,
    prior_overlap_dists: Option<[crate::overlap::OverlapDist; 3]>,
}

impl AdaptPrior {
    fn new(base_trained: &TrainedModel, override_genes: Option<f64>, shape_init: Option<crate::overlap::Geometrics>) -> Self {
        let (prior, prior_hex_trans) = base_trained.prior_for_adaptation(override_genes);
        let coding = base_trained.hexamers.adaptation_prior(prior_hex_trans);
        let prior_adj = prior.features.adjacency.then(|| match (prior.learned, prior.features.any_overlap) {
            (false, _) => Adjacency::zero(),
            (true, false) => prior.adjacency.model(),
            (true, true) => prior.adjacency.model_any_overlap_with(prior.overlap_limit, None, shape_init),
        });
        let prior_overlap_dists = prior_adj.as_ref().and_then(Adjacency::overlap_dists);
        AdaptPrior { prior, coding, prior_adj, prior_overlap_dists }
    }
}

/// Lazily built per-bank-model scoring tables (only constructed when a bank
/// entry actually passes the GC/screening filter for at least one contig).
struct BankModel {
    model: Model,
    bg_stops: [f64; 64],
    ln_bg_stops: [f64; 64],
}

type BgChain = (Box<[f64; 64]>, Box<[f64; crate::coding::N_HEXAMERS]>);

/// Per-bank-model state in [`predict_with_bank`]. Expensive components
/// (`bg_chain`, `build_model` with `Geometrics::fit`, and `AdaptPrior`) are
/// initialized lazily on first use so bank entries that never pass the GC
/// window or never win a contig pay near-zero startup cost.
struct BankEntry<'a> {
    name: &'a str,
    trained: &'a TrainedModel,
    code: GeneticCode,
    gc: f64,
    stops: crate::coding::StopCodons,
    /// Stationary log-probability `ln(I / (G + I))` of starting in intergenic DNA.
    ln_pi_ig: f64,
    /// Per-bp intergenic log-probability `ln(1 - q)`.
    ln_1m_q: f64,
    /// Cached background chain `(codon_lp, trans_lp)`.
    bg: OnceLock<BgChain>,
    /// Cached scoring model and stop probabilities.
    built: OnceLock<BankModel>,
    /// Cached MAP adaptation prior (built only when this entry wins a contig).
    adapt_prior: OnceLock<AdaptPrior>,
}

impl<'a> BankEntry<'a> {
    fn new(name: &'a str, trained: &'a TrainedModel) -> anyhow::Result<Self> {
        let code = GeneticCode::new(trained.table)?;
        let stops = crate::coding::StopCodons::from_code(&code);
        let mean_ig = trained.adjacency.mean_apart();
        let mean_gene_bp = trained
            .length
            .model()
            .params()
            .map_or(900.0, |(mu, sigma)| 3.0 * (mu + 0.5 * sigma * sigma).exp() + 3.0);
        let q = 1.0 / (1.0 + mean_ig);
        let ln_pi_ig = (mean_ig / (mean_gene_bp + mean_ig)).ln();
        let ln_1m_q = (1.0 - q).ln();
        Ok(BankEntry {
            name,
            trained,
            code,
            gc: trained.gc(),
            stops,
            ln_pi_ig,
            ln_1m_q,
            bg: OnceLock::new(),
            built: OnceLock::new(),
            adapt_prior: OnceLock::new(),
        })
    }

    fn ensure_bg(&self) -> (&[f64; 64], &[f64; crate::coding::N_HEXAMERS]) {
        let (c, t) = self.bg.get_or_init(|| self.trained.hexamers.bg_chain());
        (c, t)
    }

    fn ensure_model(&self, max_codons: usize) -> &BankModel {
        self.built.get_or_init(|| {
            let model = build_model(self.trained, &self.code, max_codons);
            let bg_stops = self.trained.hexamers.bg_stop_probs(&self.code);
            let ln_bg_stops = bg_stops.map(|p| if p > 0.0 { crate::coding::fast_ln(p) } else { f64::NEG_INFINITY });
            BankModel { model, bg_stops, ln_bg_stops }
        })
    }

    fn ensure_adapt_prior(&self, adapt_prior_genes: Option<f64>) -> &AdaptPrior {
        self.adapt_prior.get_or_init(|| {
            let shape_init = self
                .built
                .get()
                .and_then(|b| b.model.adjacency.as_ref())
                .and_then(Adjacency::overlap_dists)
                .map(|d| d[0].shape.clone());
            AdaptPrior::new(self.trained, adapt_prior_genes, shape_init)
        })
    }
}

/// Adapt `winner` to a single prepared contig `p`, starting from initial call
/// `genes` and `init_start_scores` under the unadapted winning model, for
/// `rounds` MAP-EM rounds. Uses conjugate Empirical Bayes prior strengths (or a
/// manual `override_genes` prior if provided) without `+1` uniform-pseudocount
/// dilution of the 4,096-hexamer chain.
#[allow(clippy::too_many_arguments)]
fn adapt_contig(
    p: &mut Prepared,
    local_counts: &[crate::coding::OrfLocalCounts],
    winner: &BankEntry,
    adapt_prior_genes: Option<f64>,
    genes: Vec<Scored>,
    prev_scores: StartScores,
    rounds: usize,
) -> Vec<Scored> {
    let ap = winner.ensure_adapt_prior(adapt_prior_genes);
    adapt_contig_core(p, local_counts, ap, &winner.code, &winner.stops, genes, prev_scores, rounds, true)
}

#[allow(clippy::too_many_arguments)]
fn adapt_contig_core(
    p: &mut Prepared,
    local_counts: &[crate::coding::OrfLocalCounts],
    adapt_prior: &AdaptPrior,
    code: &GeneticCode,
    stops: &crate::coding::StopCodons,
    mut genes: Vec<Scored>,
    mut prev_scores: StartScores,
    rounds: usize,
    use_squarem: bool,
) -> Vec<Scored> {
    p.ensure_orf_by_end();
    let max_codons = p.orfs.iter().map(|o| (o.end - o.begin) / 3).max().unwrap_or(0);
    let prior = &adapt_prior.prior;
    let mut scores = Vec::new();
    // Contig background hexamers are invariant across adaptation rounds.
    let mut bg_obs = HexamerCounts::new();
    p.add_background(&mut bg_obs);

    for _ in 0..rounds.max(1) {
        let mut obs_hex = bg_obs.clone();
        let mut stop_counts = prior.stop_counts;
        let mut starts = prior.starts.clone();
        let mut all_starts = prior.all_starts.clone();
        let mut obs_ctx = ContextCounts::new();
        let mut lengths = prior.length.clone();
        let mut pairs = prior.adjacency.clone();

        let n = p.seq.len();
        p.add_pairs(&mut pairs, &genes);
        for g in genes.iter().map(|s| &s.gene) {
            let (a, b) = strand_span(g, n);
            let seq = p.strand_seq(g.strand);
            // Count every called gene's coding body (partials included) so
            // partial genes on short contigs are not treated solely as
            // background in `obs_hex`.
            let body_b = if g.partial_3p { b } else { b - 3 };
            obs_hex.add_coding_encoded(seq, a, body_b);
            if !g.partial_3p
                && let Some(sc) = seq.codon(b - 3)
                && code.is_stop(sc)
            {
                stop_counts[sc] += 1;
            }
            if !g.partial_5p && !g.partial_3p {
                lengths.add((b - 3 - a) / 3);
            }
            if !g.partial_5p
                && let Some(k) = p.find_orf(g.strand, b)
            {
                let o = &p.orfs[k];
                let chosen = g.start_codon.map(|_| a);
                let sure = chosen.is_some_and(|c| confident(o, p.orf_start_scores(&prev_scores, k), c));
                all_starts.add(o, chosen, p.min_len);
                if sure {
                    starts.add(o, chosen, p.min_len);
                    let windows = p.orf_start_windows(k);
                    if let Some(j) = chosen.and_then(|c| o.starts[..windows.len()].iter().position(|s| s.pos == c)) {
                        obs_ctx.add_windows(windows, j);
                    }
                }
            }
        }
        let (coding, bg_stops, start_mass) = adapt_prior.coding.adapt(&obs_hex, code);
        let context = prior.context.as_ref().map(|c| c.adapt_with(&obs_ctx));
        if prior.features.stopfree {
            let ln_bg_stops: [f64; 64] = bg_stops.map(|p| if p > 0.0 { crate::coding::fast_ln(p) } else { f64::NEG_INFINITY });
            p.sf_rates.clear();
            p.sf_rates.extend(local_counts.iter().map(|lc| {
                let (rate, p_loc) = coding.local_stopfree_from_counts_fast(lc, stops);
                let adj = match lc.stop_codon() {
                    Some(c) if p_loc > 0.0 && bg_stops[c] > 0.0 => ln_bg_stops[c] - crate::coding::fast_ln(p_loc),
                    _ => 0.0,
                };
                (rate, adj)
            }));
        }
        let adjacency = if !prior.features.adjacency {
            None
        } else if pairs.all_pairs() == prior.adjacency.all_pairs() && pairs.pairs() == prior.adjacency.pairs() {
            adapt_prior.prior_adj.clone()
        } else if !prior.learned {
            Some(Adjacency::zero())
        } else if !prior.features.any_overlap {
            Some(pairs.model())
        } else if pairs.overlaps_equal(&prior.adjacency) {
            Some(pairs.model_any_overlap_with(prior.overlap_limit, adapt_prior.prior_overlap_dists.as_ref(), None))
        } else {
            let shape_init = adapt_prior.prior_overlap_dists.as_ref().map(|d| d[0].shape.clone());
            if use_squarem && prior.overlap_limit.is_none() {
                Some(pairs.model_any_overlap_with_squarem(None, None, shape_init))
            } else {
                Some(pairs.model_any_overlap_with(prior.overlap_limit, None, shape_init))
            }
        };
        let model = build_model_parts(
            prior.features,
            prior.learned,
            &stop_counts,
            &starts,
            &all_starts,
            context.as_ref(),
            &lengths,
            &pairs,
            prior.typical_share,
            code,
            max_codons,
            coding,
            bg_stops,
            start_mass,
            adjacency,
        );
        scores.clear();
        let next = predict_contig(p, &model, &mut scores);
        let same = next.len() == genes.len()
            && next.iter().zip(&genes).all(|(a, b)| a.gene == b.gene);
        std::mem::swap(&mut prev_scores, &mut scores);
        genes = next;
        if same {
            break;
        }
    }
    genes
}

/// Upper bound for precomputed length-prior lookup tables inside a
/// [`PreparedBank`] (4,000 codons = 12 kb covers >99.99% of prokaryotic genes;
/// longer ORFs fall back to the exact same `LengthModel::compute_weight` path
/// with bit-for-bit identical scores).
const BANK_LENGTH_TABLE_CODONS: usize = 4000;

/// Reusable prepared state for a [`TrainedBank`].
///
/// Shares lazily-built background chains, scoring models, and Empirical Bayes
/// adaptation priors across worker threads and across multiple metagenomic
/// inputs (e.g. directory `--meta` mode).
pub struct PreparedBank<'a> {
    entries: Vec<BankEntry<'a>>,
    tables: Vec<u8>,
    gc_window: Option<f64>,
    adapt_prior_genes: Option<f64>,
}

/// Reusable per-worker buffers for contig scoring and DP decoding (kept
/// separate from [`BankScratch`] so non-meta callers never allocate the
/// 16 KiB background hexamer table).
#[derive(Default)]
struct ScoringScratch {
    context: Vec<f64>,
    arena: SuffixArena,
    cands: Vec<Scored>,
    evidence: Vec<adjacency::Evidence>,
    buf: Vec<Scored>,
    spare: Vec<f64>,
    dp: adjacency::DpScratch,
}

/// Reusable per-worker scratch buffers for [`PreparedBank::predict_contig`].
pub struct BankScratch {
    bg: Box<[u32; crate::coding::N_HEXAMERS]>,
    bg_touched: Vec<u16>,
    bg_counts: crate::coding::BgContigCounts,
    selected: Vec<usize>,
    stage2: Vec<(usize, Option<f64>)>,
    tbl_scores: Vec<(f64, usize, f64)>,
    needed_tables: Vec<(u8, usize, bool)>,
    start_scores: StartScores,
    best_start_scores: StartScores,
    scoring: ScoringScratch,
}

impl Default for BankScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl BankScratch {
    /// Allocate a fresh scratch buffer for one worker thread.
    pub fn new() -> Self {
        BankScratch {
            bg: Box::new([0u32; crate::coding::N_HEXAMERS]),
            bg_touched: Vec::new(),
            bg_counts: crate::coding::BgContigCounts::default(),
            selected: Vec::new(),
            stage2: Vec::new(),
            tbl_scores: Vec::new(),
            needed_tables: Vec::new(),
            start_scores: Vec::new(),
            best_start_scores: Vec::new(),
            scoring: ScoringScratch::default(),
        }
    }
}

impl<'a> PreparedBank<'a> {
    /// Prepare a [`TrainedBank`] for repeated metagenomic prediction.
    pub fn new(bank: &'a TrainedBank, adapt_prior_genes: Option<f64>) -> anyhow::Result<Self> {
        if bank.models.is_empty() {
            anyhow::bail!("model bank is empty");
        }
        let entries: Vec<BankEntry> = bank
            .models
            .iter()
            .map(|(name, m)| BankEntry::new(name, m))
            .collect::<anyhow::Result<_>>()?;
        let tables: Vec<u8> = {
            let mut ts: Vec<u8> = entries.iter().map(|e| e.trained.table).collect();
            ts.sort_unstable();
            ts.dedup();
            ts
        };
        Ok(PreparedBank {
            entries,
            tables,
            gc_window: bank.gc_window,
            adapt_prior_genes,
        })
    }

    /// Default GC pre-filter window stored in the underlying bank header.
    pub fn gc_window(&self) -> Option<f64> {
        self.gc_window
    }

    /// Predict genes on a single contig using reusable thread-local `scratch`.
    pub fn predict_contig(
        &self,
        seq: &[u8],
        opts: BankOptions,
        scratch: &mut BankScratch,
    ) -> (Vec<Scored>, BankChoice) {
        let do_adapt = opts.adapt || opts.adapt_prior_genes.is_some();
        predict_bank_contig(seq, self, opts, do_adapt, scratch)
    }
}

/// Metagenomic prediction: handle each contig independently using a bank of
/// pre-trained models ([`TrainedBank`]), picking for each contig the model
/// maximizing the joint semi-Markov log-likelihood
/// `ln P_null(contig | M_k) + DP_score(contig | M_k)`.
pub fn predict_with_bank(
    contigs: &[&[u8]],
    bank: &TrainedBank,
    opts: BankOptions,
) -> anyhow::Result<(Vec<Vec<Scored>>, Vec<BankChoice>)> {
    let prepared = PreparedBank::new(bank, opts.adapt_prior_genes)?;
    predict_with_prepared_bank(contigs, &prepared, opts)
}

/// As [`predict_with_bank`], reusing a shared [`PreparedBank`] across files.
pub fn predict_with_prepared_bank(
    contigs: &[&[u8]],
    prepared: &PreparedBank,
    opts: BankOptions,
) -> anyhow::Result<(Vec<Vec<Scored>>, Vec<BankChoice>)> {
    let threads = opts.threads.max(1);
    let weights: Vec<usize> = contigs.iter().map(|s| s.len()).collect();
    let results: Vec<(Vec<Scored>, BankChoice)> = crate::parallel::map_weighted_with_init(
        &weights,
        threads,
        BankScratch::new,
        |scratch, i| prepared.predict_contig(contigs[i], opts, scratch),
    );
    Ok(results.into_iter().unzip())
}

fn option_f64_bits_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

fn predict_bank_contig(
    seq: &[u8],
    prepared: &PreparedBank,
    opts: BankOptions,
    do_adapt: bool,
    scratch: &mut BankScratch,
) -> (Vec<Scored>, BankChoice) {
    let entries = &prepared.entries;
    let tables = &prepared.tables;
    let circle = opts.topology.circle(seq);
    let unrolled = match circle {
        // Far enough for all of the bank's tables.
        Some(_) => {
            let len = |&t: &u8| orfs::unrolled_len(seq, &entries.iter().find(|e| e.trained.table == t).expect("a model per table").code);
            Cow::Owned(orfs::unroll(seq, tables.iter().map(len).max().expect("a table")))
        }
        None => Cow::Borrowed(seq),
    };
    // Linear contigs start in intergenic DNA with this probability. Circles
    // have no start.
    let ln_start = |e: &BankEntry| if circle.is_some() { 0.0 } else { e.ln_pi_ig };
    let enc_fwd = Encoded::new(&unrolled);
    let enc_rev = enc_fwd.reverse_complement();
    match circle {
        Some(n) => scratch.bg_counts.fill_from_circle(&enc_fwd, &enc_rev, n, &mut scratch.bg, &mut scratch.bg_touched),
        None => scratch.bg_counts.fill_from_encoded(&enc_fwd, &enc_rev, &mut scratch.bg, &mut scratch.bg_touched),
    }
    let (mut gc_n, mut acgt_n) = (0usize, 0usize);
    for &b in &enc_fwd.bases[..seq.len()] {
        acgt_n += usize::from(b < 4);
        gc_n += usize::from(b == 1 || b == 2);
    }
    let contig_gc = if acgt_n == 0 { 0.5 } else { gc_n as f64 / acgt_n as f64 };

    // Candidate bank indices after optional GC pre-filter (always keeping
    // the closest model per translation table so no table is dropped).
    scratch.selected.clear();
    match opts.gc_window {
        None => scratch.selected.extend(0..entries.len()),
        Some(w) => {
            for (i, e) in entries.iter().enumerate() {
                if (e.gc - contig_gc).abs() <= w {
                    scratch.selected.push(i);
                }
            }
            for &t in tables {
                if !scratch.selected.iter().any(|&i| entries[i].trained.table == t)
                    && let Some((best_i, _)) = entries
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| e.trained.table == t)
                        .min_by(|(_, a), (_, b)| (a.gc - contig_gc).abs().total_cmp(&(b.gc - contig_gc).abs()))
                {
                    scratch.selected.push(best_i);
                }
            }
            scratch.selected.sort_unstable();
        }
    }
    scratch.selected.dedup();

    // Stage-1 screening: when `opts.screen_top = Some(m)` (with m >= 1),
    // rank GC-eligible models within each translation table by exact
    // null-model log-likelihood `ln P_null(contig | M_k)` and retain the
    // top `m` per table for exact Stage-2 DP evaluation (caching `bg_ll` so
    // it is never computed twice).
    scratch.stage2.clear();
    if let Some(top_m) = opts.screen_top.filter(|&m| m > 0) {
        for &t in tables {
            scratch.tbl_scores.clear();
            for &idx in &scratch.selected {
                if entries[idx].trained.table != t {
                    continue;
                }
                let e = &entries[idx];
                let (c_lp, t_lp) = e.ensure_bg();
                let bg_ll = scratch.bg_counts.log_lik(c_lp, t_lp);
                let null_ll = ln_start(e) + seq.len() as f64 * e.ln_1m_q + bg_ll;
                scratch.tbl_scores.push((null_ll, idx, bg_ll));
            }
            if scratch.tbl_scores.len() > top_m {
                scratch.tbl_scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                scratch.tbl_scores.truncate(top_m);
            }
            scratch.stage2.extend(scratch.tbl_scores.iter().map(|&(_, idx, bg_ll)| (idx, Some(bg_ll))));
        }
        scratch.stage2.sort_unstable_by_key(|&(idx, _)| idx);
    } else {
        scratch.stage2.extend(scratch.selected.iter().map(|&idx| (idx, None)));
    }

    // Prepare one `(table, Prepared, Vec<OrfLocalCounts>)` per distinct
    // translation table needed for Stage 2 (at most 2-3 tables, so a small
    // Vec avoids per-contig HashMap allocation/hashing and moves the
    // encoded strands into the last table without an extra clone).
    scratch.needed_tables.clear();
    for &(idx, _) in &scratch.stage2 {
        let t = entries[idx].trained.table;
        let need_sf = entries[idx].trained.features.stopfree;
        if let Some(slot) = scratch.needed_tables.iter_mut().find(|(tbl, _, _)| *tbl == t) {
            slot.2 |= need_sf;
        } else {
            scratch.needed_tables.push((t, idx, need_sf));
        }
    }
    let dinuc_prefix = scratch
        .needed_tables
        .iter()
        .any(|&(_, _, need_sf)| need_sf)
        .then(|| crate::coding::DinucPrefix::new(&enc_fwd))
        .flatten();
    let mut by_table: Vec<(u8, Prepared, Vec<crate::coding::OrfLocalCounts>)> =
        Vec::with_capacity(scratch.needed_tables.len());
    let mut enc_pair = Some([enc_fwd, enc_rev]);
    for (ti, &(t, rep_idx, need_sf)) in scratch.needed_tables.iter().enumerate() {
        let enc = if ti + 1 == scratch.needed_tables.len() {
            enc_pair.take().expect("encoded pair")
        } else {
            enc_pair.as_ref().expect("encoded pair").clone()
        };
        let mut p = Prepared::new(Cow::Borrowed(&unrolled), circle, enc, &entries[rep_idx].code, MIN_GENE_LEN, opts.closed);
        p.index_starts();
        let local_counts = if need_sf && !p.orfs.is_empty() {
            let fwd_bases = &p.enc[0].bases;
            p.orfs
                .iter()
                .map(|o| {
                    let s = p.strand_seq(o.strand);
                    let be = body_end(o);
                    let sc = (!o.open_3p).then(|| s.codon(o.end - 3)).flatten();
                    match &dinuc_prefix {
                        Some(prefix) => prefix.span_counts(fwd_bases, o.strand == Strand::Reverse, o.begin, be, sc),
                        None => crate::coding::OrfLocalCounts::from_span(s, o.begin, be, sc),
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        by_table.push((t, p, local_counts));
    }

    let mut best_ll = f64::NEG_INFINITY;
    let mut best_idx = scratch.stage2[0].0;
    let mut best_genes = Vec::new();
    scratch.best_start_scores.clear();
    let stage2 = std::mem::take(&mut scratch.stage2);
    let bg_counts = std::mem::take(&mut scratch.bg_counts);
    let mut start_scores = std::mem::take(&mut scratch.start_scores);
    let mut best_start_scores = std::mem::take(&mut scratch.best_start_scores);

    for &(idx, cached_bg_ll) in &stage2 {
        let e = &entries[idx];
        let table = e.trained.table;
        let stopfree = e.trained.features.stopfree;
        let stops = e.stops;
        let bg_ll = match cached_bg_ll {
            Some(v) => v,
            None => {
                let (c_lp, t_lp) = e.ensure_bg();
                bg_counts.log_lik(c_lp, t_lp)
            }
        };
        let bm = e.ensure_model(BANK_LENGTH_TABLE_CODONS);
        let (_, p, local_counts) = by_table.iter_mut().find(|(t, _, _)| *t == table).expect("prepared table");
        if stopfree {
            p.sf_rates.clear();
            p.sf_rates.extend(local_counts.iter().map(|lc| {
                let (rate, p_loc) = bm.model.coding.local_stopfree_from_counts_fast(lc, &stops);
                let adj = match lc.stop_codon() {
                    Some(c) if p_loc > 0.0 && bm.bg_stops[c] > 0.0 => bm.ln_bg_stops[c] - crate::coding::fast_ln(p_loc),
                    _ => 0.0,
                };
                (rate, adj)
            }));
        } else {
            p.sf_rates.clear();
        }
        start_scores.clear();
        let (genes, dp_score) = predict_contig_with_score_scratch(p, &bm.model, &mut start_scores, &mut scratch.scoring);
        let ll = ln_start(e) + seq.len() as f64 * e.ln_1m_q + bg_ll + dp_score;
        if ll > best_ll {
            best_ll = ll;
            best_idx = idx;
            best_genes = genes;
            if do_adapt {
                std::mem::swap(&mut best_start_scores, &mut start_scores);
            }
        }
    }
    scratch.stage2 = stage2;
    scratch.bg_counts = bg_counts;
    scratch.start_scores = start_scores;

    // Complete genes are the only observations counted by `adapt_contig`, so
    // 0 complete genes is an exact no-op (no arbitrary gene-count threshold).
    let has_complete = best_genes.iter().any(|s| !s.gene.partial_5p && !s.gene.partial_3p);
    let winner = &entries[best_idx];
    if do_adapt && has_complete {
        let (_, p, local_counts) = by_table
            .iter_mut()
            .find(|(t, _, _)| *t == winner.trained.table)
            .expect("prepared table");
        let rounds = if opts.adapt_rounds == 0 { 3 } else { opts.adapt_rounds };
        best_genes = if option_f64_bits_eq(opts.adapt_prior_genes, prepared.adapt_prior_genes) {
            adapt_contig(p, local_counts, winner, opts.adapt_prior_genes, best_genes, best_start_scores, rounds)
        } else {
            let shape_init = winner
                .built
                .get()
                .and_then(|b| b.model.adjacency.as_ref())
                .and_then(Adjacency::overlap_dists)
                .map(|d| d[0].shape.clone());
            let ap = AdaptPrior::new(winner.trained, opts.adapt_prior_genes, shape_init);
            adapt_contig_core(p, local_counts, &ap, &winner.code, &winner.stops, best_genes, best_start_scores, rounds, true)
        };
        scratch.best_start_scores = Vec::new();
    } else {
        scratch.best_start_scores = best_start_scores;
    }

    on_contigs([circle], std::slice::from_mut(&mut best_genes));
    (
        best_genes,
        BankChoice {
            model_idx: best_idx,
            model_name: winner.name.to_string(),
            table: winner.trained.table,
            contig_gc,
            model_gc: winner.gc,
            log_lik: best_ll,
        },
    )
}

/// Predict genes on `contigs` using a pre-trained [`TrainedModel`] directly
/// (no self-training). Uses the model's translation table and feature flags.
pub fn predict_with_model(contigs: &[&[u8]], trained: &TrainedModel) -> anyhow::Result<Prediction> {
    predict_with_model_closed(contigs, trained, false)
}

/// As [`predict_with_model`], optionally enforcing closed contig ends (`-c`).
pub fn predict_with_model_closed(contigs: &[&[u8]], trained: &TrainedModel, closed: bool) -> anyhow::Result<Prediction> {
    predict_with_model_options(contigs, trained, closed, Topology::Linear, 1)
}

/// As [`predict_with_model_closed`], with contigs of the given `topology`,
/// parallelising across them with `threads`.
pub fn predict_with_model_options(
    contigs: &[&[u8]],
    trained: &TrainedModel,
    closed: bool,
    topology: Topology,
    threads: usize,
) -> anyhow::Result<Prediction> {
    let threads = threads.max(1);
    let code = GeneticCode::new(trained.table)?;
    let mut prepared = prepare_parallel(contigs, &code, MIN_GENE_LEN, closed, topology, threads);
    if trained.features.stopfree {
        populate_sf_rates_parallel(&mut prepared, &trained.hexamers, &code, threads);
    }
    let max_codons = prepared.iter().flat_map(|p| p.orfs.iter().map(|o| (o.end - o.begin) / 3)).max().unwrap_or(0);
    let model = build_model(trained, &code, max_codons);
    let weights: Vec<usize> = prepared.iter().map(|p| p.seq.len()).collect();
    let mut genes: Vec<Vec<Scored>> = crate::parallel::map_weighted(&weights, threads, |i| {
        let mut start_scores = Vec::new();
        predict_contig(&prepared[i], &model, &mut start_scores)
    });
    on_contigs(prepared.iter().map(|p| p.circle), &mut genes);
    Ok(Prediction { genes, rounds: Vec::new(), model: Some(trained.clone()), heterogeneity: None, held_out_llr: None })
}

/// Keep only the ORFs ending at the given stops of each contig. Returns the
/// stops without one ([`baseline::keep_at_stops`]).
fn keep_at_stops(prepared: &mut [Prepared], stops: &[Vec<StopSite>]) -> Vec<Vec<StopSite>> {
    prepared
        .iter_mut()
        .zip(stops)
        .map(|(p, given)| {
            let missing = baseline::keep_at_stops(&mut p.orfs, p.seq.len(), given, p.circle);
            p.index();
            missing
        })
        .collect()
}

/// Oracle-stop prediction using a pre-trained [`TrainedModel`] directly (no
/// self-training).
pub fn predict_at_stops_with_model(
    contigs: &[&[u8]],
    stops: &[Vec<StopSite>],
    trained: &TrainedModel,
    topology: Topology,
) -> anyhow::Result<(Prediction, Vec<Vec<StopSite>>)> {
    assert_eq!(contigs.len(), stops.len());
    let code = GeneticCode::new(trained.table)?;
    let mut prepared = prepare(contigs, &code, 0, topology);
    let missing = keep_at_stops(&mut prepared, stops);
    if trained.features.stopfree {
        populate_sf_rates(&mut prepared, &trained.hexamers, &code);
    }
    let max_codons = prepared.iter().flat_map(|p| p.orfs.iter().map(|o| (o.end - o.begin) / 3)).max().unwrap_or(0);
    let model = build_model(trained, &code, max_codons);
    let mut start_scores = Vec::new();
    let mut genes: Vec<Vec<Scored>> = prepared
        .iter()
        .map(|p| {
            start_scores.clear();
            let n = p.seq.len();
            let context = p.context_weights(&model);
            let mut gs: Vec<Scored> = p
                .orfs
                .iter()
                .enumerate()
                .filter_map(|(k, o)| {
                    let ctx = &context[p.start_offsets[k]..p.start_offsets[k + 1]];
                    orf_candidates(o, p.strand_seq(o.strand), &model, n, 0, p.sf_rates.get(k).copied(), ctx, &mut start_scores)
                        .into_iter()
                        .reduce(|best, c| if c.score > best.score { c } else { best })
                })
                .collect();
            gs.sort_by_key(|c| (c.gene.left, c.gene.right, c.gene.strand == Strand::Reverse));
            gs
        })
        .collect();
    on_contigs(prepared.iter().map(|p| p.circle), &mut genes);
    Ok((Prediction { genes, rounds: Vec::new(), model: Some(trained.clone()), heterogeneity: None, held_out_llr: None }, missing))
}

/// Oracle-stop mode: one gene per given stop (`stops[i]` for `contigs[i]`),
/// its start the one with the best score; no length limit, no overlap
/// resolution. The model is self-trained on these genes, for at most
/// `max_rounds` (≥ 1) rounds. Returns the
/// prediction, and the stops that give no gene (as
/// [`baseline::predict_at_stops`]).
pub fn predict_at_stops(
    contigs: &[&[u8]],
    code: &GeneticCode,
    stops: &[Vec<StopSite>],
    features: Features,
    max_rounds: usize,
    topology: Topology,
) -> (Prediction, Vec<Vec<StopSite>>) {
    assert_eq!(contigs.len(), stops.len());
    let mut prepared = prepare(contigs, code, 0, topology);
    let missing = keep_at_stops(&mut prepared, stops);
    // Seed: the most upstream start of each ORF.
    let seed = prepared
        .iter()
        .map(|p| {
            let gene = |o| baseline::orf_gene(o, p.seq.len(), StartRule::Longest);
            let mut genes: Vec<Scored> = p.orfs.iter().filter_map(gene).map(|gene| Scored { gene, score: 0.0 }).collect();
            genes.sort_by_key(|c| (c.gene.left, c.gene.right, c.gene.strand == Strand::Reverse));
            genes
        })
        .collect();
    // The seed is the given stops' genes: no call to narrow.
    let features = Features { seed_coding: false, ..features };
    let mut prediction = self_train(&mut prepared, code, seed, features, max_rounds, |p, model, start_scores| {
        let n = p.seq.len();
        let context = p.context_weights(model);
        let mut genes: Vec<Scored> = p
            .orfs
            .iter()
            .enumerate()
            .filter_map(|(k, o)| {
                // The first of the best: ties go to the most upstream start.
                let ctx = &context[p.start_offsets[k]..p.start_offsets[k + 1]];
                orf_candidates(o, p.strand_seq(o.strand), model, n, 0, p.sf_rates.get(k).copied(), ctx, start_scores)
                    .into_iter()
                    .reduce(|best, c| if c.score > best.score { c } else { best })
            })
            .collect();
        genes.sort_by_key(|c| (c.gene.left, c.gene.right, c.gene.strand == Strand::Reverse));
        genes
    });
    on_contigs(prepared.iter().map(|p| p.circle), &mut prediction.genes);
    (prediction, missing)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::code::StartCodon::Atg;
    use crate::orfs::reverse_complement;

    fn scored(strand: Strand, left: usize, right: usize, score: f64) -> Scored {
        Scored { gene: Gene { strand, left, right, partial_5p: false, partial_3p: false, start_codon: Some(Atg) }, score }
    }

    /// Brute force over all subsets, for small inputs.
    fn brute_force(cands: &[Scored]) -> f64 {
        let n = cands.len();
        let mut best = 0.0f64;
        for mask in 0u32..(1 << n) {
            let set: Vec<&Scored> = (0..n).filter(|i| mask >> i & 1 == 1).map(|i| &cands[i]).collect();
            let ok = set.iter().enumerate().all(|(i, a)| {
                set[i + 1..].iter().all(|b| a.gene.right.min(b.gene.right).saturating_sub(a.gene.left.max(b.gene.left)) <= MAX_OVERLAP)
            });
            if ok {
                best = best.max(set.iter().map(|c| c.score).sum());
            }
        }
        best
    }

    #[test]
    fn decode_small_cases() {
        use Strand::*;
        // Two small genes beat one big one that overlaps both.
        let a = scored(Forward, 0, 300, 5.0);
        let b = scored(Reverse, 200, 600, 8.0);
        let c = scored(Forward, 500, 800, 5.0);
        assert_eq!(decode(vec![b.clone(), c.clone(), a.clone()]), vec![a.clone(), c.clone()]);
        // Overlaps up to the limit are allowed.
        let d = scored(Reverse, 300 - MAX_OVERLAP, 500, 1.0);
        assert_eq!(decode(vec![d.clone(), a.clone()]), vec![a.clone(), d.clone()]);
        let e = scored(Reverse, 300 - MAX_OVERLAP - 1, 500, 1.0);
        assert_eq!(decode(vec![e, a.clone()]), vec![a.clone()]);
        assert!(decode(vec![]).is_empty());
    }

    #[test]
    fn decode_matches_brute_force() {
        let mut state = 3u64;
        let mut next = |m: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % m
        };
        for _ in 0..300 {
            let n = 1 + next(10) as usize;
            let cands: Vec<Scored> = (0..n)
                .map(|_| {
                    let left = next(1000) as usize;
                    let len = 61 + next(400) as usize;
                    let strand = if next(2) == 0 { Strand::Forward } else { Strand::Reverse };
                    scored(strand, left, left + len, 1.0 + next(100) as f64)
                })
                .collect();
            let got = decode(cands.clone());
            let total: f64 = got.iter().map(|c| c.score).sum();
            assert_eq!(total, brute_force(&cands));
            for (i, a) in got.iter().enumerate() {
                for b in &got[i + 1..] {
                    assert!(a.gene.right.min(b.gene.right).saturating_sub(a.gene.left.max(b.gene.left)) <= MAX_OVERLAP);
                }
            }
        }
    }

    /// A random "genome": genes with a codon usage biased towards a few
    /// codons, separated by random intergenic sequence. Returns the sequence
    /// and the genes' contig intervals (forward strand, including the stop).
    fn synthetic_genome(state: &mut u64) -> (Vec<u8>, Vec<(usize, usize)>) {
        let mut rnd = |m: u64| {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*state >> 33) % m
        };
        // Codon usage: every sense codon, the first of each group of four
        // (in index order) five times as likely as the rest. Using every codon
        // gives the antisense frames stops at about the random rate.
        let code = GeneticCode::new(11).unwrap();
        let mut codons: Vec<[u8; 3]> = Vec::new();
        for c in 0..64usize {
            let codon = [b"ACGT"[c >> 4], b"ACGT"[(c >> 2) & 3], b"ACGT"[c & 3]];
            if !code.is_stop_at(&codon, 0) {
                for _ in 0..(if c % 4 == 0 { 5 } else { 1 }) {
                    codons.push(codon);
                }
            }
        }
        let mut seq = Vec::new();
        let mut genes = Vec::new();
        for _ in 0..40 {
            for _ in 0..(50 + rnd(100)) {
                seq.push(b"ACGT"[rnd(4) as usize]);
            }
            let left = seq.len();
            seq.extend_from_slice(b"ATG");
            for _ in 0..(100 + rnd(200)) {
                seq.extend_from_slice(&codons[rnd(codons.len() as u64) as usize]);
            }
            seq.extend_from_slice(b"TAA");
            genes.push((left, seq.len()));
        }
        (seq, genes)
    }

    #[test]
    fn finds_synthetic_genes() {
        let code = GeneticCode::new(11).unwrap();
        let mut state = 5;
        let (seq, truth) = synthetic_genome(&mut state);
        let Prediction { genes, rounds, .. } = predict(&[&seq], &code, Features::default(), DEFAULT_MAX_ROUNDS);
        check_rounds(&rounds, &genes, DEFAULT_MAX_ROUNDS);
        let stops: HashSet<(Strand, usize)> = genes[0].iter().map(|s| (s.gene.strand, s.gene.right)).collect();
        let found = truth.iter().filter(|&&(_, r)| stops.contains(&(Strand::Forward, r))).count();
        assert!(found >= truth.len() - 1, "found {found} of {}", truth.len());
        // Few genes other than the planted ones.
        assert!(genes[0].len() <= truth.len() + 4, "{} genes", genes[0].len());
        for g in &genes[0] {
            assert!(g.score > 0.0 && g.gene.len() >= MIN_GENE_LEN);
        }

        // Oracle mode on the true stops. Coding potential alone places starts
        // only roughly: with uniform random upstream sequence, about 60% are
        // exact here, the rest mostly too long.
        let sites: Vec<StopSite> = truth.iter().map(|&(_, r)| StopSite { strand: Strand::Forward, pos: r }).collect();
        let exact = |features| {
            let (Prediction { genes: oracle, rounds, .. }, missing) =
                predict_at_stops(&[&seq], &code, std::slice::from_ref(&sites), features, DEFAULT_MAX_ROUNDS, Topology::Linear);
            assert!(missing[0].is_empty());
            check_rounds(&rounds, &oracle, DEFAULT_MAX_ROUNDS);
            if features.start_prior && rounds.len() > 1 {
                // Learned from the first round's ATG-rich starts.
                let w = rounds[1].start_weights;
                assert!(w[0] > 0.0 && w[0] > w[1] && w[0] > w[2], "{w:?}");
            }
            assert_eq!(oracle[0].len(), truth.len());
            oracle[0].iter().zip(&truth).filter(|(g, t)| g.gene.left == t.0).count()
        };
        let coding = exact(Features::default());
        assert!(coding >= truth.len() / 2, "{coding} exact starts of {}", truth.len());
        // Every planted gene starts with ATG, so a learned start prior
        // penalizes the GTG and TTG starts of the random upstream sequence.
        let with_prior = exact(Features { start_prior: true, ..Features::default() });
        let with_context = exact(Features { start_prior: true, context: true, ..Features::default() });
        let with_mix = exact(Features { start_prior: true, context: true, context_mix: true, ..Features::default() });
        let with_length = exact(Features { start_prior: true, context: true, context_mix: true, length: true, ..Features::default() });
        eprintln!(
            "exact starts: coding {coding}, with start prior {with_prior}, and context {with_context}, mixture {with_mix}, length {with_length}, of {}",
            truth.len()
        );
        assert!(with_prior > coding, "{with_prior} exact starts with the prior, {coding} without");
    }

    #[test]
    fn oracle_missing_stops() {
        let code = GeneticCode::new(11).unwrap();
        let seq = b"TAAATGAAAGTGAAATAACCCCCCTAACC";
        let plus = StopSite { strand: Strand::Forward, pos: 18 };
        let no_start = StopSite { strand: Strand::Forward, pos: 27 };
        let not_a_stop = StopSite { strand: Strand::Forward, pos: 15 };
        let (Prediction { genes, .. }, missing) =
            predict_at_stops(&[seq], &code, &[vec![not_a_stop, plus, no_start, plus]], Features::default(), 1, Topology::Linear);
        assert_eq!(genes[0].len(), 1);
        assert_eq!((genes[0][0].gene.left, genes[0][0].gene.right), (3, 18));
        assert_eq!(missing[0], vec![not_a_stop, no_start]);
    }

    #[test]
    fn max_rounds_limits_training() {
        let code = GeneticCode::new(11).unwrap();
        let mut state = 7;
        let (seq, _) = synthetic_genome(&mut state);
        for (any_overlap, generative, stopfree) in [(false, false, false), (true, false, false), (true, true, false), (true, true, true)] {
        let features = Features {
            start_prior: true,
            context: true,
            context_mix: true,
            length: true,
            adjacency: true,
            seed_coding: true,
            any_overlap,
            generative,
            stopfree,
        };
        // One round: the coding model only, start weights still flat.
        let one = predict(&[&seq], &code, features, 1);
        assert_eq!(one.rounds.len(), 1);
        assert!(one.rounds[0].context_classes.is_empty());
        assert_eq!(one.rounds[0].length, None);
        assert_eq!(one.rounds[0].adjacency, Some(Adjacency::zero()));
        check_rounds(&one.rounds, &one.genes, 1);
        // More rounds: the first rounds are the same, whatever the limit.
        let many = predict(&[&seq], &code, features, 20);
        check_rounds(&many.rounds, &many.genes, 20);
        // From the second round on, the context is learned, with its classes.
        if let Some(r) = many.rounds.get(1) {
            assert_eq!(r.context_classes.len(), UPSTREAM_CLASSES);
            assert!((r.context_classes.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            // The planted genes are 100–300 codons long.
            let (median, sigma) = r.length.unwrap();
            assert!((100.0..300.0).contains(&median) && sigma < 1.0, "{median} {sigma}");
            // β is learned: the planted genes are all on one strand, 50–150
            // bp apart.
            let beta = r.adjacency.as_ref().unwrap();
            use adjacency::Arrangement::{Convergent, Tandem};
            assert!(beta.at(Tandem, 100) > beta.at(Convergent, 100) + 0.5, "{beta:?}");
        }
        assert_eq!(many.rounds[0], one.rounds[0]);
        let three = predict(&[&seq], &code, features, 3);
        assert!(three.rounds.len() <= 3);
        assert_eq!(three.rounds[..], many.rounds[..three.rounds.len()]);
        }
    }

    #[test]
    fn extra_genes_count_as_coding_too() {
        // The coding chain trained on `genes` plus `extra` is the one trained
        // on both lists joined, duplicates counted twice; the rest of the
        // model comes from `genes` alone.
        let code = GeneticCode::new(11).unwrap();
        let mut state = 11;
        let (seq, _) = synthetic_genome(&mut state);
        let prepared = prepare(&[&seq], &code, MIN_GENE_LEN, Topology::Linear);
        let bg = background(&prepared);
        let call = predict(&[&seq], &code, Features::default(), 3).genes;
        let seed: Vec<Vec<Scored>> = vec![
            baseline::predict(&seq, &code, StartRule::Longest, Topology::Linear)
                .into_iter()
                .filter(|g| g.len() >= MIN_SEED_LEN)
                .map(|gene| Scored { gene, score: 0.0 })
                .collect(),
        ];
        let joined: Vec<Vec<Scored>> = vec![call[0].iter().chain(&seed[0]).cloned().collect()];
        let features = Features::default();
        let (with, _) = train(&bg, &code, &prepared, &call, &seed, features, true, None);
        let (both, _) = train(&bg, &code, &prepared, &joined, &[], features, true, None);
        let (alone, _) = train(&bg, &code, &prepared, &call, &[], features, true, None);
        let scores = |m: &Model| m.coding.suffix_scores(&seq, 0, seq.len() / 3 * 3);
        assert_eq!(scores(&with), scores(&both));
        assert_ne!(scores(&with), scores(&alone));
    }

    #[test]
    fn bank_selects_matching_model_and_adapts() {
        let code = GeneticCode::new(11).unwrap();
        let mut s1 = 13;
        let (seq1, _) = synthetic_genome(&mut s1);
        let features = Features {
            start_prior: true,
            context: true,
            context_mix: true,
            length: true,
            adjacency: true,
            seed_coding: true,
            any_overlap: true,
            generative: true,
            stopfree: true,
        };
        let p1 = predict(&[&seq1], &code, features, DEFAULT_MAX_ROUNDS);
        let m1 = p1.model.expect("trained m1");
        // Second model: reverse-complemented / different biased genome (different table 4).
        let code4 = GeneticCode::new(4).unwrap();
        let m4 = predict(&[&seq1], &code4, features, DEFAULT_MAX_ROUNDS).model.expect("trained m4");
        // Pooling a model with itself preserves GC and builds a valid bank.
        let pooled = TrainedModel::pool(&[m1.clone(), m1.clone()]).unwrap();
        assert!((pooled.gc() - m1.gc()).abs() < 1e-6);

        let bank = TrainedBank { comment: None, gc_window: None, models: vec![("t4".into(), m4), ("t11".into(), pooled)] };
        let mut buf = Vec::new();
        bank.to_writer(&mut buf).unwrap();
        let loaded = TrainedBank::from_reader(std::io::BufReader::new(buf.as_slice())).unwrap();
        assert_eq!(loaded.models.len(), 2);

        // Background codon-chain log-likelihood is reverse-complement invariant.
        let (cl, tl) = m1.hexamers.bg_chain();
        let rc1 = reverse_complement(&seq1);
        let ll_f = crate::coding::bg_log_lik_encoded(&Encoded::new(&seq1), &Encoded::new(&rc1), &cl, &tl);
        let ll_r = crate::coding::bg_log_lik_encoded(&Encoded::new(&rc1), &Encoded::new(&seq1), &cl, &tl);
        assert!((ll_f - ll_r).abs() < 1e-9, "{ll_f} vs {ll_r}");

        // Bank prediction without and with MAP adaptation succeeds and picks table 11.
        let (gs, ch) = predict_with_bank(&[&seq1], &loaded, BankOptions::default()).unwrap();
        assert_eq!(ch[0].table, 11);
        assert!(!gs[0].is_empty());
        let (gs_ad, _) = predict_with_bank(
            &[&seq1],
            &loaded,
            BankOptions { gc_window: Some(0.1), screen_top: Some(8), adapt: true, adapt_prior_genes: Some(50.0), adapt_rounds: 2, closed: false, topology: Topology::Linear, threads: 1 },
        )
        .unwrap();
        assert!(!gs_ad[0].is_empty());

        // Pooling populates EmpiricalPrior, round-trips cleanly through the bank
        // format, and adapts under `BankOptions::meta_default()`.
        let eb = loaded.models[1].1.eb_prior.expect("pooled model should carry EmpiricalPrior");
        assert!(eb.hexamer_transitions > 0.0 && eb.starts_genes > 0.0 && eb.context_genes > 0.0 && eb.structure_genes > 0.0);
        let (gs_eb, _) = predict_with_bank(&[&seq1], &loaded, BankOptions::meta_default()).unwrap();
        assert!(!gs_eb[0].is_empty());

        // Multi-threaded bank prediction is bit-for-bit identical to single-threaded.
        let (seq2, _) = synthetic_genome(&mut s1);
        let contigs: Vec<&[u8]> = vec![&seq1, &rc1, &seq2, &seq1];
        let (g1, c1) = predict_with_bank(&contigs, &loaded, BankOptions { threads: 1, ..BankOptions::meta_default() }).unwrap();
        let (g4, c4) = predict_with_bank(&contigs, &loaded, BankOptions { threads: 4, ..BankOptions::meta_default() }).unwrap();
        assert_eq!(g1.len(), g4.len());
        for (a, b) in g1.iter().zip(&g4) {
            assert_eq!(a.len(), b.len());
            for (ga, gb) in a.iter().zip(b) {
                assert_eq!(ga.gene, gb.gene);
                assert_eq!(ga.score.to_bits(), gb.score.to_bits());
            }
        }
        for (a, b) in c1.iter().zip(&c4) {
            assert_eq!(a.model_idx, b.model_idx);
            assert_eq!(a.table, b.table);
            assert_eq!(a.log_lik.to_bits(), b.log_lik.to_bits());
        }

        // Multi-threaded multi-contig genomics mode is bit-for-bit identical to single-threaded.
        let multi: Vec<&[u8]> = vec![&seq1, &seq2, &rc1];
        let p1 = predict_with_options(&multi, &code, features, DEFAULT_MAX_ROUNDS, GenomicsOptions { threads: 1, ..Default::default() });
        let p4 = predict_with_options(&multi, &code, features, DEFAULT_MAX_ROUNDS, GenomicsOptions { threads: 4, ..Default::default() });
        assert_eq!(p1.rounds, p4.rounds);
        assert_eq!(p1.genes.len(), p4.genes.len());
        for (a, b) in p1.genes.iter().zip(&p4.genes) {
            assert_eq!(a.len(), b.len());
            for (ga, gb) in a.iter().zip(b) {
                assert_eq!(ga.gene, gb.gene);
                assert_eq!(ga.score.to_bits(), gb.score.to_bits());
            }
        }
        let m1_rep = predict_with_model_options(&multi, &m1, false, Topology::Linear, 1).unwrap();
        let m4_rep = predict_with_model_options(&multi, &m1, false, Topology::Linear, 4).unwrap();
        for (a, b) in m1_rep.genes.iter().zip(&m4_rep.genes) {
            assert_eq!(a.len(), b.len());
            for (ga, gb) in a.iter().zip(b) {
                assert_eq!(ga.gene, gb.gene);
                assert_eq!(ga.score.to_bits(), gb.score.to_bits());
            }
        }
    }

    #[test]
    fn saved_model_roundtrip_matches_prediction() {
        let code = GeneticCode::new(11).unwrap();
        let mut state = 13;
        let (seq, _) = synthetic_genome(&mut state);
        let features = Features {
            start_prior: true,
            context: true,
            context_mix: true,
            length: true,
            adjacency: true,
            seed_coding: true,
            any_overlap: true,
            generative: true,
            stopfree: true,
        };
        let pred = predict(&[&seq], &code, features, DEFAULT_MAX_ROUNDS);
        let trained = pred.model.as_ref().expect("trained model");
        let mut buf = Vec::new();
        trained.to_writer(&mut buf).unwrap();
        let loaded = TrainedModel::from_reader(std::io::BufReader::new(buf.as_slice())).unwrap();
        let replay = predict_with_model(&[&seq], &loaded).unwrap();
        assert_eq!(replay.genes[0].len(), pred.genes[0].len());
        for (a, b) in replay.genes[0].iter().zip(&pred.genes[0]) {
            assert_eq!(a.gene, b.gene);
            assert!((a.score - b.score).abs() < 1e-11, "{} vs {}", a.score, b.score);
        }
    }

    #[test]
    fn codon_frame_seed_prefers_real_over_high_gc_antisense_shadow() {
        // High-GC coding stretch with typical prokaryotic GC3 > GC1 > GC2 and
        // purine-rich position 1 (GCC/GTC/GGC/GAC/GAG/ATC/ACC/CTG/CCG):
        // its in-phase antisense (-1) shadow swaps pos 1 <-> pos 3 and has
        // GC1 > GC3, so the seed score must strongly prefer the real strand.
        let gene = b"GCCGTCGGCGACGAGATCACCCTGCCGGAG".repeat(20);
        let rc = reverse_complement(&gene);
        let s_real = codon_frame_seed_score(&Encoded::new(&gene), 0, gene.len());
        let s_shadow = codon_frame_seed_score(&Encoded::new(&rc), 0, rc.len());
        assert!(s_real > 0.0 && s_real > s_shadow * 2.0, "real={s_real} shadow={s_shadow}");
        // Sense +1 and +2 frames also score far below the real frame.
        let enc = Encoded::new(&gene);
        let s_p1 = codon_frame_seed_score(&enc, 1, gene.len() - 2);
        let s_p2 = codon_frame_seed_score(&enc, 2, gene.len() - 1);
        assert!(s_real > s_p1 && s_real > s_p2, "real={s_real} +1={s_p1} +2={s_p2}");
    }

    #[test]
    #[should_panic(expected = "at least one training round")]
    fn zero_rounds_is_an_error() {
        predict(&[b"ATGAAATAA"], &GeneticCode::new(11).unwrap(), Features::default(), 0);
    }

    /// Invariants of the round statistics of a prediction of `genes`.
    fn check_rounds(rounds: &[Round], genes: &[Vec<Scored>], max_rounds: usize) {
        assert!(!rounds.is_empty() && rounds.len() <= max_rounds);
        assert_eq!(rounds[0].start_weights, [0.0; 3], "the first round's start prior is flat");
        let last = rounds.last().unwrap();
        assert_eq!(last.genes, genes.iter().map(Vec::len).sum::<usize>());
        let with_start = genes.iter().flatten().filter(|s| s.gene.start_codon.is_some()).count();
        assert_eq!(last.n_with_start(), with_start);
        for r in rounds {
            assert!(r.new <= r.genes && r.n_with_start() <= r.genes);
            assert!(r.trimmed_bp >= 3 * r.upstream_starts);
        }
        // It stops early only once the gene set is unchanged.
        if rounds.len() < max_rounds {
            assert_eq!(last.new, 0);
        }
    }

    #[test]
    fn round_stats_count_upstream_starts() {
        use crate::code::StartCodon::{Gtg, Ttg};
        let code = GeneticCode::new(11).unwrap();
        // One forward ORF: TAA, then TTG at 3, GTG at 9, ATG at 15, stop at 21.
        let seq = b"TAATTGAAAGTGAAAATGAAATAA";
        let p = prepare(&[seq], &code, 0, Topology::Linear);
        let model = |w: [f64; 3]| Model {
            coding: crate::coding::HexamerCounts::new().model(),
            start: StartPrior::with_weights(w),
            stop_w: [0.0; 64],
            generative_active: false,
            gene_prior: 0.0,
            saved_ig_per_bp: 0.0,
            start_presence: 0.0,
            nonneg_shared: false,
            context: ContextModel::flat(),
            length: LengthModel::flat(),
            adjacency: None,
        };
        let gene = |left, start_codon| Scored {
            gene: Gene { strand: Strand::Forward, left, right: 24, partial_5p: false, partial_3p: false, start_codon: Some(start_codon) },
            score: 1.0,
        };
        let r = round_stats(&p, &[vec![gene(15, Atg)]], &[vec![gene(3, Ttg)]], &model([1.0, 2.0, 3.0]));
        assert_eq!(
            r,
            Round {
                start_weights: [1.0, 2.0, 3.0],
                genes: 1,
                new: 1,
                start_codons: [1, 0, 0],
                upstream_starts: 2,
                trimmed_bp: 12,
                context_classes: vec![],
                length: None,
                adjacency: None,
                typical_share: None,
            }
        );
        let r = round_stats(&p, &[vec![gene(9, Gtg)]], &[vec![gene(9, Gtg)]], &model([0.0; 3]));
        assert_eq!((r.new, r.start_codons, r.upstream_starts, r.trimmed_bp), (0, [0, 1, 0], 1, 6));
    }
    #[test]
    fn bank_scratch_reuse_matches_fresh() {
        let code = GeneticCode::new(11).unwrap();
        let mut s1 = 19;
        let (seq1, _) = synthetic_genome(&mut s1);
        let rc1 = reverse_complement(&seq1);
        let m1 = predict(&[&seq1], &code, Features::full(), DEFAULT_MAX_ROUNDS).model.expect("trained m1");
        let bank = TrainedBank { comment: None, gc_window: None, models: vec![("t11".into(), m1)] };
        let prepared = PreparedBank::new(&bank, None).unwrap();

        let short = &seq1[..seq1.len().min(600)];
        let mut ambig = short.to_vec();
        if ambig.len() > 100 {
            ambig[40..50].fill(b'N');
        }
        let contigs: &[&[u8]] = &[&seq1, short, b"", &ambig, &rc1, short, &seq1];

        for topology in [Topology::Linear, Topology::Circular] {
            for adapt in [false, true] {
                let opts = BankOptions { adapt, topology, ..BankOptions::meta_default() };
                let mut reused = BankScratch::new();
                for seq in contigs {
                    let mut fresh = BankScratch::new();
                    let (got_g, got_c) = prepared.predict_contig(seq, opts, &mut reused);
                    let (want_g, want_c) = prepared.predict_contig(seq, opts, &mut fresh);
                    assert_eq!(got_g.len(), want_g.len());
                    for (a, b) in got_g.iter().zip(&want_g) {
                        assert_eq!(a.gene, b.gene);
                        assert_eq!(a.score.to_bits(), b.score.to_bits());
                    }
                    assert_eq!(got_c.model_idx, want_c.model_idx);
                    assert_eq!(got_c.table, want_c.table);
                    assert_eq!(got_c.log_lik.to_bits(), want_c.log_lik.to_bits());
                }
            }
        }
    }

    /// Genes on a circle of `n` bases, first `turn` bases of it cut off and put
    /// at the end.
    fn placed(genes: &[Scored], turn: usize, n: usize) -> Vec<(usize, usize, bool, Option<crate::code::StartCodon>, i64)> {
        let mut v: Vec<_> = genes
            .iter()
            .map(|s| {
                let g = &s.gene;
                assert!(g.left < n && g.len() <= n, "{g:?} on {n} bp");
                ((g.left + turn) % n, g.len(), g.strand == Strand::Reverse, g.start_codon, (s.score * 1e6).round() as i64)
            })
            .collect();
        v.sort_by_key(|g| (g.0, g.1, g.2));
        v
    }

    #[test]
    fn a_circle_has_the_same_genes_wherever_it_is_cut() {
        let code = GeneticCode::new(11).unwrap();
        let mut state = 31;
        let (seq, truth) = synthetic_genome(&mut state);
        let (small, small_truth) = {
            let (s, t) = synthetic_genome(&mut state);
            (s[..t[5].1 + 40].to_vec(), t[2])
        };
        let (n, m) = (seq.len(), small.len());
        // In a gene, right at its start, in its stop codon, between two genes.
        let cuts = [0, truth[7].0 + 100, truth[7].0, truth[7].1 - 1, truth[7].1 + 10];
        let turned = |s: &[u8], turn: usize| [&s[turn..], &s[..turn]].concat();
        let options = GenomicsOptions { topology: Topology::Circular, ..Default::default() };
        let linear = predict(&[&seq], &code, Features::full(), DEFAULT_MAX_ROUNDS);
        let bank = TrainedBank { comment: None, gc_window: None, models: vec![("m".into(), linear.model.unwrap())] };
        let all_modes = |turn: usize, small_turn: usize| {
            let (a, b) = (turned(&seq, turn), turned(&small, small_turn));
            let contigs: [&[u8]; 2] = [&a, &b];
            let full = predict_with_options(&contigs, &code, Features::full(), DEFAULT_MAX_ROUNDS, options);
            // How the contigs fit one model, which decides what is adapted.
            let fit: Vec<i64> = full.heterogeneity.unwrap().contigs.iter().map(|c| (c.log_bf * 1e6).round() as i64).collect();
            let mut calls = vec![
                full.genes,
                predict_with_options(&contigs, &code, Features::default(), 3, options).genes,
                predict_with_model_options(&contigs, &bank.models[0].1, false, Topology::Circular, 1).unwrap().genes,
                predict_with_bank(&contigs, &bank, BankOptions { topology: Topology::Circular, ..BankOptions::meta_default() }).unwrap().0,
            ];
            let stops: Vec<Vec<StopSite>> = [(truth[7], turn, n), (small_truth, small_turn, m)]
                .map(|(gene, turn, n)| vec![StopSite { strand: Strand::Forward, pos: (gene.1 - 1 + n - turn) % n + 1 }])
                .into();
            let (p, missing) = predict_at_stops(&contigs, &code, &stops, Features::full(), 2, Topology::Circular);
            assert!(missing.iter().all(Vec::is_empty), "{missing:?}");
            calls.push(p.genes);
            let (p, missing) = predict_at_stops_with_model(&contigs, &stops, &bank.models[0].1, Topology::Circular).unwrap();
            assert!(missing.iter().all(Vec::is_empty), "{missing:?}");
            calls.push(p.genes);
            (calls.iter().map(|c| [placed(&c[0], turn, n), placed(&c[1], small_turn, m)]).collect::<Vec<_>>(), fit)
        };
        let (whole, whole_fit) = all_modes(0, 0);
        assert!(whole[0][0].iter().any(|g| (g.0, g.1) == (truth[7].0, truth[7].1 - truth[7].0)));
        for turn in cuts {
            let (again, fit) = all_modes(turn, small_truth.0 + 50);
            assert_eq!(fit, whole_fit, "cut at {turn}");
            for (mode, (a, b)) in whole.iter().zip(&again).enumerate() {
                assert_eq!(a, b, "mode {mode}, cut at {turn}");
            }
        }
        // Nothing is partial, and closed ends change nothing.
        let closed = predict_with_options(&[&seq], &code, Features::full(), DEFAULT_MAX_ROUNDS, GenomicsOptions { closed: true, ..options });
        let open = predict_with_options(&[&seq], &code, Features::full(), DEFAULT_MAX_ROUNDS, options);
        assert_eq!(closed.genes, open.genes);
        assert!(open.genes[0].iter().all(|s| !s.gene.partial_5p && !s.gene.partial_3p));
    }

    #[test]
    fn the_likelihood_of_a_circle_has_no_start() {
        // Without genes, going round twice is twice as unlikely (in logs). Not
        // so for a linear contig: it has to start.
        let code = GeneticCode::new(11).unwrap();
        let (genome, _) = synthetic_genome(&mut 3);
        let model = predict(&[&genome], &code, Features::full(), 3).model.unwrap();
        let bank = TrainedBank { comment: None, gc_window: None, models: vec![("m".into(), model)] };
        let once = b"TTAATTAATTAAGCTTAATTAATTAACG".to_vec();
        let twice = once.repeat(2);
        let ln_p = |topology| {
            let options = BankOptions { topology, ..BankOptions::meta_default() };
            let (genes, choices) = predict_with_bank(&[&once, &twice], &bank, options).unwrap();
            assert!(genes.iter().all(Vec::is_empty));
            (choices[0].log_lik, choices[1].log_lik)
        };
        let (a, b) = ln_p(Topology::Circular);
        assert!((2.0 * a - b).abs() < 1e-9, "{a} {b}");
        let (a, b) = ln_p(Topology::Linear);
        assert!((2.0 * a - b).abs() > 0.1, "{a} {b}");
    }

    #[test]
    fn a_gap_in_a_circle_is_still_an_edge() {
        let code = GeneticCode::new(11).unwrap();
        let (seq, truth) = synthetic_genome(&mut 12);
        // The circle is cut in a gap of 60 in the middle of a gene: anywhere in
        // it, also where neither side is long enough to be a gap by itself.
        let cut = truth[9].0.midpoint(truth[9].1);
        let options = GenomicsOptions { topology: Topology::Circular, ..Default::default() };
        let mut whole = None;
        for before in [0, 5, 15, 29, 30, 31, 45, 55, 60] {
            let seq = [&vec![b'N'; 60 - before], &seq[cut..], &seq[..cut], &vec![b'N'; before]].concat();
            let genes = predict_with_options(&[&seq], &code, Features::full(), DEFAULT_MAX_ROUNDS, options).genes.remove(0);
            let partial: Vec<(bool, bool)> =
                genes.iter().map(|s| (s.gene.partial_5p, s.gene.partial_3p)).filter(|p| p.0 || p.1).collect();
            assert_eq!(partial, [(true, false), (false, true)], "{before} N at the end");
            assert!(genes.iter().all(|s| s.gene.right <= seq.len()));
            let genes = placed(&genes, before, seq.len());
            assert_eq!(whole.get_or_insert_with(|| genes.clone()), &genes, "{before} N at the end");
        }
    }

    #[test]
    fn open_5p_orf_considers_internal_starts_and_keeps_true_partials() {
        let code = GeneticCode::new(11).unwrap();
        let (mut seq, truth) = synthetic_genome(&mut 7);
        // Plant a Shine-Dalgarno motif upstream of every gene so the model
        // learns realistic start context (as in bacterial genomes).
        for &(l, _) in &truth {
            seq[l - 12..l - 6].copy_from_slice(b"AGGAGG");
        }
        let trained = predict(&[&seq], &code, Features::full(), DEFAULT_MAX_ROUNDS).model.unwrap();

        // Slice a planted forward gene with a 30 bp stop-free 5' UTR
        // (open_5p = true): the internal ATG + SD should beat the 5'-edge call.
        let (l, r) = truth[5];
        let mut utr = seq[l - 30..l].to_vec();
        for chunk in utr.as_chunks_mut::<3>().0 {
            if code.is_stop_at(chunk, 0) {
                *chunk = *b"TTT";
            }
        }
        let mut tx = utr;
        tx.extend_from_slice(&seq[l..r + 30]);
        let tx_pred = predict_with_model(&[&tx], &trained).unwrap();
        let called = tx_pred.genes[0].iter().find(|s| s.gene.right == 30 + (r - l)).expect("gene called on transcript");
        assert!(!called.gene.partial_5p, "expected internal start rather than 5'-edge extension, got {called:?}");
        assert_eq!(called.gene.left, 30);
        assert_eq!(called.gene.start_codon, Some(Atg));

        // Cut 150 bp into the gene body: should stay a 5'-partial edge call.
        let trunc = &seq[l + 150..r + 30];
        let trunc_pred = predict_with_model(&[trunc], &trained).unwrap();
        let tcalled = trunc_pred.genes[0].iter().find(|s| s.gene.right == r - (l + 150)).expect("truncated gene called");
        assert!(tcalled.gene.partial_5p, "expected 5'-partial edge call on truncated gene, got {tcalled:?}");
        assert_eq!(tcalled.gene.left, 0);
        assert_eq!(tcalled.gene.start_codon, None);
    }
}
