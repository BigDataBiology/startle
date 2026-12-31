//! Export and import of trained startle models as additive sufficient
//! statistics (model history, "Metagenomic mode").
//!
//! Storing counts rather than log-ratios lets a saved model be:
//! - re-applied verbatim to new sequences (e.g. metagenomic fragments);
//! - pooled across genomes in a cluster by summing their counts;
//! - adapted to a mid-length contig by combining prior counts with contig
//!   counts.
//!
//! The wire format is a self-contained, versioned plain-text format
//! (`startle-model v1`) with full `f64` precision (`{:.17e}`) and no
//! external dependencies, keeping the core library I/O-free and WASM-safe.

use std::io::{BufRead, Write};

use anyhow::{Context, Result, bail};

use crate::adjacency::{AdjacencyCounts, N_BINS};
use crate::baseline::MAX_OVERLAP;
use crate::coding::{HexamerCounts, N_HEXAMERS};
use crate::context::{ContextStats, LEN as CTX_LEN, UP as CTX_UP, UPSTREAM_CLASSES};
use crate::length::LengthCounts;
use crate::predict::Features;
use crate::starts::StartCounts;

const HEADER: &str = "startle-model v1";
const BANK_HEADER: &str = "startle-bank v1";

/// Largest total accepted for a list of counts in a file: up to it `f64`, in
/// which the models are computed, holds every integer exactly.
const MAX_TOTAL: u64 = 1 << f64::MANTISSA_DIGITS;

fn validate_gc_window(gw: f64) -> Result<()> {
    if !gw.is_finite() || gw <= 0.0 || gw > 1.0 {
        bail!("invalid gc_window {gw}: expected finite value in (0, 1]");
    }
    Ok(())
}

/// A named bank of pre-trained models (for metagenomic mode).
#[derive(Clone, Debug, Default)]
pub struct TrainedBank {
    /// Optional free-form provenance comment (serialized as `comment ...` lines
    /// after `startle-bank v1`).
    pub comment: Option<String>,
    /// Optional default GC pre-filter window (serialized as `gc_window <f64>`
    /// in the bank header; overrideable on the CLI with `--gc-window`).
    pub gc_window: Option<f64>,
    pub models: Vec<(String, TrainedModel)>,
}

impl TrainedBank {
    pub fn to_writer<W: Write>(&self, w: &mut W) -> Result<()> {
        let mut cw = CrcWriter::new(w);
        writeln!(cw, "{BANK_HEADER} {}", self.models.len())?;
        if let Some(c) = &self.comment {
            write_comment(&mut cw, c)?;
        }
        if let Some(gw) = self.gc_window {
            validate_gc_window(gw)?;
            writeln!(cw, "gc_window {gw}")?;
        }
        for (name, m) in &self.models {
            writeln!(cw, "member {name}")?;
            m.to_writer(&mut cw)?;
        }
        let sum = cw.finish_crc();
        writeln!(cw.into_inner(), "checksum crc32:{sum:08x}")?;
        Ok(())
    }

    /// Compute the IEEE CRC32 checksum of this bank (excluding `comment` lines).
    pub fn crc32(&self) -> u32 {
        let mut cw = CrcWriter::new(std::io::sink());
        let _ = writeln!(cw, "{BANK_HEADER} {}", self.models.len());
        if let Some(c) = &self.comment {
            let _ = write_comment(&mut cw, c);
        }
        if let Some(gw) = self.gc_window {
            let _ = writeln!(cw, "gc_window {gw}");
        }
        for (name, m) in &self.models {
            let _ = writeln!(cw, "member {name}");
            let _ = m.to_writer(&mut cw);
        }
        cw.finish_crc()
    }

    pub fn from_reader<R: BufRead>(r: R) -> Result<Self> {
        let mut r = CrcBufRead::new(r);
        let mut line = String::new();
        let hdr = loop {
            line.clear();
            if r.read_line(&mut line)? == 0 {
                bail!("empty model bank");
            }
            let s = line.trim();
            if !s.is_empty() && !s.starts_with('#') {
                break s.to_string();
            }
        };
        let rest = hdr.strip_prefix(&format!("{BANK_HEADER} ")).ok_or_else(|| anyhow::anyhow!("unsupported bank header {hdr:?}"))?;
        let n: usize = rest.trim().parse().context("invalid bank model count")?;
        let mut comment_lines = Vec::new();
        let mut gc_window: Option<f64> = None;
        let mut first_member: Option<String> = None;
        let mut trailing_checksum: Option<u32> = None;
        loop {
            line.clear();
            if r.read_line(&mut line)? == 0 {
                if n == 0 {
                    break;
                }
                bail!("unexpected EOF before bank member 0");
            }
            let s = line.trim();
            if s.is_empty() || s.starts_with('#') {
                continue;
            }
            if let Some(c) = parse_comment_line(s) {
                comment_lines.push(c.to_string());
                continue;
            }
            if let Some(rest) = s.strip_prefix("gc_window ") {
                if gc_window.is_some() {
                    bail!("duplicate gc_window header in model bank");
                }
                let v: f64 = rest.trim().parse().context("invalid gc_window value")?;
                validate_gc_window(v)?;
                gc_window = Some(v);
                continue;
            }
            if n == 0
                && let Some(cs) = s.strip_prefix("checksum ")
            {
                trailing_checksum = Some(parse_crc32(cs)?);
                break;
            }
            first_member = Some(s.to_string());
            break;
        }
        let comment = (!comment_lines.is_empty()).then(|| comment_lines.join("\n"));
        // Not `with_capacity(n)`: `n` is whatever the file says.
        let mut models = Vec::new();
        for i in 0..n {
            let mline = if i == 0 {
                first_member.take().ok_or_else(|| anyhow::anyhow!("unexpected EOF before bank member 0"))?
            } else {
                loop {
                    line.clear();
                    if r.read_line(&mut line)? == 0 {
                        bail!("unexpected EOF before bank member {i}");
                    }
                    let s = line.trim();
                    if !s.is_empty() && !s.starts_with('#') {
                        break s.to_string();
                    }
                }
            };
            let name = strip_key(&mline, "member")?.to_string();
            let model = TrainedModel::from_reader(&mut r)?;
            models.push((name, model));
        }
        if trailing_checksum.is_none() {
            loop {
                line.clear();
                if r.read_line(&mut line)? == 0 {
                    break;
                }
                let s = line.trim();
                if s.is_empty() || s.starts_with('#') {
                    continue;
                }
                if let Some(cs) = s.strip_prefix("checksum ") {
                    trailing_checksum = Some(parse_crc32(cs)?);
                    break;
                }
                bail!("unexpected trailing line in model bank: {s:?}");
            }
        }
        if let Some(expected) = trailing_checksum {
            let actual = r.finish_crc();
            if expected != actual {
                bail!("bank checksum mismatch: expected crc32:{expected:08x}, computed crc32:{actual:08x}");
            }
        }
        Ok(TrainedBank { comment, gc_window, models })
    }

    /// Deserialize a bank from raw bytes, optionally compressed (see
    /// [`crate::compress`]).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_reader(crate::compress::reader(bytes)?)
    }

    /// As [`Self::from_bytes`], parsing member models in parallel across up to
    /// `threads` worker threads while preserving identical validation and CRC32
    /// verification.
    pub fn from_bytes_threads(bytes: &[u8], threads: usize) -> Result<Self> {
        Self::from_reader_threads(crate::compress::reader(bytes)?, threads)
    }

    /// As [`Self::from_reader`], parsing member models in parallel across up to
    /// `threads` worker threads.
    pub fn from_reader_threads<R: BufRead>(mut r: R, threads: usize) -> Result<Self> {
        if threads <= 1 || cfg!(target_arch = "wasm32") {
            return Self::from_reader(r);
        }
        let mut data = Vec::new();
        r.read_to_end(&mut data)?;
        Self::from_plain_bytes_parallel(&data, threads)
    }

    fn from_plain_bytes_parallel(data: &[u8], threads: usize) -> Result<Self> {
        let mut pos = 0usize;
        let mut crc = Crc32::new();

        // Advance by one line (splitting on `\n`), hashing it into `crc` with
        // the exact same normalization rules as `CrcBufRead`.
        let next_raw = |pos: &mut usize, crc: &mut Crc32| -> Result<Option<&str>> {
            if *pos >= data.len() {
                return Ok(None);
            }
            let start = *pos;
            let nl = data[start..].iter().position(|&b| b == b'\n');
            let (raw, next_pos) = match nl {
                Some(rel) => (&data[start..start + rel], start + rel + 1),
                None => (&data[start..], data.len()),
            };
            *pos = next_pos;
            hash_line(crc, raw);
            let s = std::str::from_utf8(raw).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            Ok(Some(s))
        };

        let hdr = loop {
            let Some(raw) = next_raw(&mut pos, &mut crc)? else {
                bail!("empty model bank");
            };
            let s = raw.trim();
            if !s.is_empty() && !s.starts_with('#') {
                break s.to_string();
            }
        };
        let rest = hdr
            .strip_prefix(&format!("{BANK_HEADER} "))
            .ok_or_else(|| anyhow::anyhow!("unsupported bank header {hdr:?}"))?;
        let n: usize = rest.trim().parse().context("invalid bank model count")?;

        let mut comment_lines = Vec::new();
        let mut gc_window: Option<f64> = None;
        let mut first_member: Option<String> = None;
        let mut trailing_checksum: Option<u32> = None;
        loop {
            let Some(raw) = next_raw(&mut pos, &mut crc)? else {
                if n == 0 {
                    break;
                }
                bail!("unexpected EOF before bank member 0");
            };
            let s = raw.trim();
            if s.is_empty() || s.starts_with('#') {
                continue;
            }
            if let Some(c) = parse_comment_line(s) {
                comment_lines.push(c.to_string());
                continue;
            }
            if let Some(rest) = s.strip_prefix("gc_window ") {
                if gc_window.is_some() {
                    bail!("duplicate gc_window header in model bank");
                }
                let v: f64 = rest.trim().parse().context("invalid gc_window value")?;
                validate_gc_window(v)?;
                gc_window = Some(v);
                continue;
            }
            if n == 0
                && let Some(cs) = s.strip_prefix("checksum ")
            {
                trailing_checksum = Some(parse_crc32(cs)?);
                break;
            }
            first_member = Some(s.to_string());
            break;
        }
        let comment = (!comment_lines.is_empty()).then(|| comment_lines.join("\n"));

        // Slice each `member <name>` ... `end` block in a single linear pass
        // (not `with_capacity(n)`: `n` is untrusted input).
        let mut member_slices: Vec<(String, &[u8])> = Vec::new();
        for i in 0..n {
            let mline = if i == 0 {
                first_member.take().ok_or_else(|| anyhow::anyhow!("unexpected EOF before bank member 0"))?
            } else {
                loop {
                    let Some(raw) = next_raw(&mut pos, &mut crc)? else {
                        bail!("unexpected EOF before bank member {i}");
                    };
                    let s = raw.trim();
                    if !s.is_empty() && !s.starts_with('#') {
                        break s.to_string();
                    }
                }
            };
            let name = strip_key(&mline, "member")?.to_string();
            let block_start = pos;
            let mut found_end = false;
            while let Some(raw) = next_raw(&mut pos, &mut crc)? {
                if raw.trim() == "end" {
                    found_end = true;
                    break;
                }
            }
            if !found_end {
                bail!("unexpected end of model file");
            }
            member_slices.push((name, &data[block_start..pos]));
        }

        if trailing_checksum.is_none() {
            while let Some(raw) = next_raw(&mut pos, &mut crc)? {
                let s = raw.trim();
                if s.is_empty() || s.starts_with('#') {
                    continue;
                }
                if let Some(cs) = s.strip_prefix("checksum ") {
                    trailing_checksum = Some(parse_crc32(cs)?);
                    break;
                }
                bail!("unexpected trailing line in model bank: {s:?}");
            }
        }
        if let Some(expected) = trailing_checksum {
            let actual = crc.finish();
            if expected != actual {
                bail!("bank checksum mismatch: expected crc32:{expected:08x}, computed crc32:{actual:08x}");
            }
        }

        let parsed: Vec<Result<(String, TrainedModel)>> =
            crate::parallel::map_indexed(member_slices.len(), threads, |i| {
                let (ref name, slice) = member_slices[i];
                let model = TrainedModel::from_reader(std::io::Cursor::new(slice))?;
                Ok((name.clone(), model))
            });
        let models: Vec<(String, TrainedModel)> = parsed.into_iter().collect::<Result<_>>()?;
        Ok(TrainedBank { comment, gc_window, models })
    }
}

/// Data-driven conjugate prior strengths (effective sample sizes) estimated
/// from within-cluster dispersion across member genomes in
/// [`TrainedModel::pool`].
///
/// Tight clusters yield larger prior strengths; heterogeneous clusters yield
/// smaller prior strengths so MAP adaptation shifts faster towards each
/// contig's own data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmpiricalPrior {
    /// Effective coding hexamer transitions (sum of per-row
    /// Dirichlet-multinomial concentrations across the 64 codon-transition rows).
    pub hexamer_transitions: f64,
    /// Effective genes for start-codon frequencies (`[ATG, GTG, TTG]`).
    pub starts_genes: f64,
    /// Effective genes for upstream/downstream start context.
    pub context_genes: f64,
    /// Effective genes for gene length and adjacency priors.
    pub structure_genes: f64,
}

/// Sufficient statistics of a trained startle model.
#[derive(Clone, Debug)]
pub struct TrainedModel {
    pub table: u8,
    pub features: Features,
    /// Whether round > 0 features (start, context, length, adjacency,
    /// generative accounting) were learned.
    pub learned: bool,
    pub hexamers: HexamerCounts,
    pub stop_counts: [u64; 64],
    pub starts: StartCounts,
    pub all_starts: StartCounts,
    pub context: Option<ContextStats>,
    pub length: LengthCounts,
    pub adjacency: AdjacencyCounts,
    /// Hard overlap limit under which `adjacency` was counted (if any).
    pub overlap_limit: Option<usize>,
    /// Learned typical-coding mixture share `pi` when `features.stopfree` is on.
    pub typical_share: Option<f64>,
    /// Empirical Bayes prior strengths estimated from within-cluster dispersion
    /// (populated by [`Self::pool`]).
    pub eb_prior: Option<EmpiricalPrior>,
    /// Optional free-form provenance comment (e.g. source genome or pooled
    /// cluster members), serialized as optional `comment ...` lines after
    /// `startle-model v1`.
    pub comment: Option<String>,
}

impl TrainedModel {
    /// GC fraction of the genome(s) this model was trained on.
    pub fn gc(&self) -> f64 {
        self.hexamers.gc_fraction()
    }

    /// Number of complete genes recorded in `length` (effective training size).
    pub fn n_genes(&self) -> usize {
        self.length.raw().0
    }

    /// Scale all sufficient statistics by `factor` (e.g. for equal-weight
    /// cluster pooling or MAP prior strength).
    pub fn scaled(&self, factor: f64) -> Self {
        let mut stop_counts = [0u64; 64];
        for (o, &v) in stop_counts.iter_mut().zip(&self.stop_counts) {
            *o = (v as f64 * factor).round() as u64;
        }
        TrainedModel {
            table: self.table,
            features: self.features,
            learned: self.learned,
            hexamers: self.hexamers.scaled(factor),
            stop_counts,
            starts: self.starts.scaled(factor),
            all_starts: self.all_starts.scaled(factor),
            context: self.context.as_ref().map(|c| c.scaled(factor)),
            length: self.length.scaled(factor),
            adjacency: self.adjacency.scaled(factor),
            overlap_limit: self.overlap_limit,
            typical_share: self.typical_share,
            eb_prior: self.eb_prior,
            comment: self.comment.clone(),
        }
    }

    /// Scale sufficient statistics to an effective prior size of `target_genes`
    /// complete genes (no-op if `n_genes() == 0`).
    pub fn scaled_to_genes(&self, target_genes: f64) -> Self {
        let n = self.n_genes();
        if n == 0 {
            return self.clone();
        }
        self.scaled(target_genes / n as f64)
    }

    /// Prepare a component-scaled conjugate prior model and coding-transition
    /// prior mass for MAP adaptation on a single contig.
    ///
    /// When `override_genes` is `Some(g)`, every component is scaled to `g`
    /// effective genes. When `None`, uses [`Self::eb_prior`] (learned from
    /// within-cluster dispersion during [`Self::pool`]), or falls back to the
    /// model's own stored counts if unpooled.
    pub fn prior_for_adaptation(&self, override_genes: Option<f64>) -> (Self, f64) {
        let n = self.n_genes().max(1) as f64;
        let mean_cod_per_gene = (self.hexamers.n_coding() as f64 / n).max(1.0);
        // With seed_coding, coding hexamers count seed genes twice (~2x single-pass);
        // use half when translating a gene-count override to single-pass contig transitions.
        let single_pass_cod = if self.features.seed_coding { 0.5 * mean_cod_per_gene } else { mean_cod_per_gene };
        let (hex_trans, starts_g, ctx_g, struct_g) = match (override_genes, self.eb_prior) {
            (Some(g), _) => (g * single_pass_cod, g, g, g),
            (None, Some(eb)) => (eb.hexamer_transitions, eb.starts_genes, eb.context_genes, eb.structure_genes),
            (None, None) => (self.hexamers.n_coding() as f64, n, n, n),
        };
        let f_st = starts_g / self.starts.n_chosen().max(1) as f64;
        let f_ctx = self.context.as_ref().map_or(1.0, |c| ctx_g / c.n_chosen.max(1) as f64);
        let f_str = struct_g / n;
        let f_adj = if self.adjacency.apart_pairs() >= crate::adjacency::MIN_PAIRS {
            f_str.max(crate::adjacency::MIN_PAIRS as f64 / self.adjacency.apart_pairs() as f64).min(1.0)
        } else {
            f_str
        };
        let f_stop = struct_g / self.stop_counts.iter().sum::<u64>().max(1) as f64;
        let mut stop_counts = [0u64; 64];
        for (o, &v) in stop_counts.iter_mut().zip(&self.stop_counts) {
            *o = (v as f64 * f_stop).round() as u64;
        }
        let prior = TrainedModel {
            table: self.table,
            features: self.features,
            learned: self.learned,
            hexamers: self.hexamers.clone(),
            stop_counts,
            starts: self.starts.scaled(f_st),
            all_starts: self.all_starts.scaled(f_st),
            context: self.context.as_ref().map(|c| c.scaled(f_ctx)),
            length: self.length.scaled(f_str),
            adjacency: self.adjacency.scaled(f_adj),
            overlap_limit: self.overlap_limit,
            typical_share: self.typical_share,
            eb_prior: self.eb_prior,
            comment: self.comment.clone(),
        };
        (prior, hex_trans)
    }

    /// Merge `other`'s sufficient statistics into `self` (must share `table`
    /// and `features`).
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.table != other.table {
            bail!("cannot pool models with different tables ({} vs {})", self.table, other.table);
        }
        if self.features != other.features {
            bail!("cannot pool models with different features");
        }
        let w_self = self.n_genes().max(1) as f64;
        let w_other = other.n_genes().max(1) as f64;
        self.hexamers.merge(&other.hexamers);
        for (a, &b) in self.stop_counts.iter_mut().zip(&other.stop_counts) {
            *a += b;
        }
        self.starts.merge(&other.starts);
        self.all_starts.merge(&other.all_starts);
        match (&mut self.context, &other.context) {
            (Some(a), Some(b)) => a.merge(b),
            (None, Some(b)) => self.context = Some(b.clone()),
            _ => {}
        }
        self.length.merge(&other.length);
        self.adjacency.merge(&other.adjacency);
        self.learned = self.learned || other.learned;
        self.typical_share = match (self.typical_share, other.typical_share) {
            (Some(a), Some(b)) => Some((a * w_self + b * w_other) / (w_self + w_other)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Ok(())
    }

    /// Pool a non-empty slice of models (each scaled to equal weight of 1,000
    /// genes so large genomes do not dominate small ones in the same cluster),
    /// and estimate [`EmpiricalPrior`] strengths from within-cluster dispersion
    /// across the members.
    pub fn pool(models: &[TrainedModel]) -> Result<Self> {
        let Some((first, rest)) = models.split_first() else {
            bail!("cannot pool an empty list of models");
        };
        let mut acc = first.scaled_to_genes(1000.0);
        for m in rest {
            acc.merge(&m.scaled_to_genes(1000.0))?;
        }
        acc.eb_prior = estimate_empirical_prior(models);
        acc.comment = if models.len() == 1 {
            first.comment.clone()
        } else {
            let member_comments: Vec<String> = models
                .iter()
                .filter_map(|m| m.comment.as_deref())
                .map(|c| c.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" "))
                .filter(|c| !c.is_empty())
                .collect();
            if member_comments.is_empty() {
                None
            } else {
                Some(format!("pooled({}): {}", models.len(), member_comments.join("; ")))
            }
        };
        Ok(acc)
    }

    /// Serialize the model to a writer in the `startle-model v1` text format,
    /// including an IEEE CRC32 checksum over all non-comment lines.
    pub fn to_writer<W: Write>(&self, w: &mut W) -> Result<()> {
        let mut cw = CrcWriter::new(w);
        self.write_body(&mut cw)?;
        let sum = cw.finish_crc();
        let inner = cw.into_inner();
        writeln!(inner, "checksum crc32:{sum:08x}")?;
        writeln!(inner, "end")?;
        Ok(())
    }

    /// Compute the IEEE CRC32 checksum of this model (excluding `comment` lines).
    pub fn crc32(&self) -> u32 {
        let mut cw = CrcWriter::new(std::io::sink());
        let _ = self.write_body(&mut cw);
        cw.finish_crc()
    }

    fn write_body<W: Write>(&self, w: &mut W) -> Result<()> {
        writeln!(w, "{HEADER}")?;
        if let Some(c) = &self.comment {
            write_comment(w, c)?;
        }
        writeln!(w, "table {}", self.table)?;
        let f = &self.features;
        writeln!(
            w,
            "features {} {} {} {} {} {} {} {} {}",
            u8::from(f.start_prior),
            u8::from(f.context),
            u8::from(f.context_mix),
            u8::from(f.length),
            u8::from(f.adjacency),
            u8::from(f.seed_coding),
            u8::from(f.any_overlap),
            u8::from(f.generative),
            u8::from(f.stopfree),
        )?;
        writeln!(w, "learned {}", u8::from(self.learned))?;
        match self.overlap_limit {
            Some(l) => writeln!(w, "overlap_limit {l}")?,
            None => writeln!(w, "overlap_limit none")?,
        }
        match self.typical_share {
            Some(pi) => writeln!(w, "typical_share {pi:.17e}")?,
            None => writeln!(w, "typical_share none")?,
        }

        // Hexamers: coding and background (64 lines of 64 values each).
        write_u64_grid(w, "hexamers_coding", self.hexamers.coding_counts(), 64)?;
        write_u64_grid(w, "hexamers_background", self.hexamers.background_counts(), 64)?;
        let bg_b = self.hexamers.bg_bases();
        writeln!(w, "bg_bases {} {} {} {}", bg_b[0], bg_b[1], bg_b[2], bg_b[3])?;
        let bg_d = self.hexamers.bg_dinucs();
        write!(w, "bg_dinucs")?;
        for row in bg_d {
            for v in row {
                write!(w, " {v}")?;
            }
        }
        writeln!(w)?;

        write!(w, "stop_counts")?;
        for v in self.stop_counts {
            write!(w, " {v}")?;
        }
        writeln!(w)?;

        let (sc, su, sd) = self.starts.raw();
        writeln!(w, "starts {} {} {} {} {} {} {} {} {}", sc[0], sc[1], sc[2], su[0], su[1], su[2], sd[0], sd[1], sd[2])?;
        let (ac, au, ad) = self.all_starts.raw();
        writeln!(w, "all_starts {} {} {} {} {} {} {} {} {}", ac[0], ac[1], ac[2], au[0], au[1], au[2], ad[0], ad[1], ad[2])?;

        let (ln, lsum, lsq) = self.length.raw();
        writeln!(w, "length {ln} {lsum:.17e} {lsq:.17e}")?;

        match &self.context {
            None => writeln!(w, "context none")?,
            Some(ctx) => {
                writeln!(w, "context {} {} {:.17e}", ctx.n_chosen, ctx.classes.len(), ctx.offset)?;
                for row in &ctx.chosen {
                    writeln!(w, "{} {} {} {}", row[0], row[1], row[2], row[3])?;
                }
                for row in &ctx.upstream {
                    writeln!(w, "{} {} {} {}", row[0], row[1], row[2], row[3])?;
                }
                for row in &ctx.downstream {
                    writeln!(w, "{} {} {} {}", row[0], row[1], row[2], row[3])?;
                }
                for (share, slots) in &ctx.classes {
                    writeln!(w, "class {share:.17e}")?;
                    for row in slots {
                        writeln!(w, "{:.17e} {:.17e} {:.17e} {:.17e}", row[0], row[1], row[2], row[3])?;
                    }
                }
            }
        }

        let (bins, pairs, sum_x, strands, all_pairs, overlaps, apart, apart_sum) = self.adjacency.raw();
        writeln!(
            w,
            "adjacency {pairs} {sum_x:.17e} {} {} {all_pairs} {apart} {apart_sum:.17e}",
            strands[0], strands[1]
        )?;
        for (a, row) in bins.iter().enumerate() {
            write!(w, "adj_bins {a}")?;
            for &v in row {
                write!(w, " {v:.17e}")?;
            }
            writeln!(w)?;
        }
        for (a, row) in overlaps.iter().enumerate() {
            write!(w, "adj_overlaps {a} {}", row.len())?;
            for &v in row {
                write!(w, " {v:.17e}")?;
            }
            writeln!(w)?;
        }
        if let Some(eb) = self.eb_prior {
            writeln!(
                w,
                "eb_prior {:.17e} {:.17e} {:.17e} {:.17e}",
                eb.hexamer_transitions, eb.starts_genes, eb.context_genes, eb.structure_genes
            )?;
        }
        Ok(())
    }

    /// Deserialize a model from a buffered reader, verifying its optional
    /// `checksum crc32:...` line if present.
    pub fn from_reader<R: BufRead>(r: R) -> Result<Self> {
        let mut r = CrcBufRead::new(r);
        let mut line = String::new();
        let next = |r: &mut CrcBufRead<R>, buf: &mut String| -> Result<String> {
            loop {
                buf.clear();
                let n = r.read_line(buf)?;
                if n == 0 {
                    bail!("unexpected end of model file");
                }
                let s = buf.trim();
                if !s.is_empty() && !s.starts_with('#') {
                    return Ok(s.to_string());
                }
            }
        };

        let hdr = next(&mut r, &mut line)?;
        if hdr != HEADER {
            bail!("unsupported model header {hdr:?} (expected {HEADER:?})");
        }
        let mut comment_lines = Vec::new();
        let table_line = loop {
            let l = next(&mut r, &mut line)?;
            if let Some(c) = parse_comment_line(&l) {
                comment_lines.push(c.to_string());
                continue;
            }
            break l;
        };
        let comment = (!comment_lines.is_empty()).then(|| comment_lines.join("\n"));
        let table: u8 = parse_kv(&table_line, "table")?;
        crate::GeneticCode::new(table)?;

        let fline = next(&mut r, &mut line)?;
        let fparts: Vec<&str> = fline.split_whitespace().collect();
        if fparts.len() != 10 || fparts[0] != "features" {
            bail!("invalid features line: {fline:?}");
        }
        let fb = |i: usize| -> Result<bool> {
            match fparts[i] {
                "0" => Ok(false),
                "1" => Ok(true),
                x => bail!("invalid boolean {x:?} in features"),
            }
        };
        let features = Features {
            start_prior: fb(1)?,
            context: fb(2)?,
            context_mix: fb(3)?,
            length: fb(4)?,
            adjacency: fb(5)?,
            seed_coding: fb(6)?,
            any_overlap: fb(7)?,
            generative: fb(8)?,
            stopfree: fb(9)?,
        };

        let learned_u: u8 = parse_kv(&next(&mut r, &mut line)?, "learned")?;
        let learned = match learned_u {
            0 => false,
            1 => true,
            _ => bail!("invalid learned flag {learned_u}"),
        };

        let ov_line = next(&mut r, &mut line)?;
        let ov_val = strip_key(&ov_line, "overlap_limit")?;
        let overlap_limit = if ov_val == "none" { None } else { Some(ov_val.parse().context("invalid overlap_limit")?) };
        if overlap_limit.is_some_and(|l| !(1..=MAX_OVERLAP).contains(&l)) {
            bail!("overlap_limit must be none or 1 to {MAX_OVERLAP}, not {ov_val}");
        }

        let pi_line = next(&mut r, &mut line)?;
        let pi_val = strip_key(&pi_line, "typical_share")?;
        let typical_share = if pi_val == "none" { None } else { Some(parse_amount(pi_val, "typical_share")?) };
        if typical_share.is_some_and(|pi| pi > 1.0) {
            bail!("typical_share must be a proportion, not {pi_val}");
        }

        let coding = read_u64_grid(&mut r, &mut line, "hexamers_coding", N_HEXAMERS)?;
        let background = read_u64_grid(&mut r, &mut line, "hexamers_background", N_HEXAMERS)?;

        let bg_b_vec = parse_u64_list(&next(&mut r, &mut line)?, "bg_bases", 4)?;
        let bg_bases: [u64; 4] = bg_b_vec.try_into().expect("4 bases");

        let bg_d_vec = parse_u64_list(&next(&mut r, &mut line)?, "bg_dinucs", 16)?;
        let bg_dinucs: [[u64; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| bg_d_vec[4 * i + j]));
        let hexamers = HexamerCounts::from_raw(coding, background, bg_bases, bg_dinucs);

        let stop_vec = parse_u64_list(&next(&mut r, &mut line)?, "stop_counts", 64)?;
        let stop_counts: [u64; 64] = stop_vec.try_into().expect("64 codons");

        let sv = parse_u64_list(&next(&mut r, &mut line)?, "starts", 9)?;
        let starts = StartCounts::from_raw([sv[0], sv[1], sv[2]], [sv[3], sv[4], sv[5]], [sv[6], sv[7], sv[8]]);
        let av = parse_u64_list(&next(&mut r, &mut line)?, "all_starts", 9)?;
        let all_starts = StartCounts::from_raw([av[0], av[1], av[2]], [av[3], av[4], av[5]], [av[6], av[7], av[8]]);

        let lline = next(&mut r, &mut line)?;
        let lp: Vec<&str> = lline.split_whitespace().collect();
        if lp.len() != 4 || lp[0] != "length" {
            bail!("invalid length line: {lline:?}");
        }
        let length = LengthCounts::from_raw(
            parse_count(lp[1], "length")?,
            parse_amount(lp[2], "length")?,
            parse_amount(lp[3], "length")?,
        );

        let cline = next(&mut r, &mut line)?;
        let context = if cline == "context none" {
            None
        } else {
            let cp: Vec<&str> = cline.split_whitespace().collect();
            if cp.len() != 4 || cp[0] != "context" {
                bail!("invalid context line: {cline:?}");
            }
            let n_chosen = parse_count(cp[1], "context")? as u64;
            let n_classes: usize = cp[2].parse()?;
            if n_classes != 0 && n_classes != UPSTREAM_CLASSES {
                bail!("context: expected 0 or {UPSTREAM_CLASSES} classes, got {n_classes}");
            }
            let offset: f64 = cp[3].parse()?;
            if !offset.is_finite() {
                bail!("context: invalid offset {offset}");
            }
            let chosen = read_u64_rows4(&mut r, &mut line, CTX_LEN)?;
            let upstream = read_u64_rows4(&mut r, &mut line, CTX_LEN)?;
            let downstream = read_u64_rows4(&mut r, &mut line, CTX_LEN)?;
            let mut classes = Vec::with_capacity(n_classes);
            for _ in 0..n_classes {
                let sh_line = next(&mut r, &mut line)?;
                let share = parse_amount(strip_key(&sh_line, "class")?, "class")?;
                let slots = read_f64_rows4(&mut r, &mut line, CTX_UP)?;
                classes.push((share, slots));
            }
            Some(ContextStats { chosen, upstream, downstream, n_chosen, classes, offset })
        };

        let aline = next(&mut r, &mut line)?;
        let ap: Vec<&str> = aline.split_whitespace().collect();
        if ap.len() != 8 || ap[0] != "adjacency" {
            bail!("invalid adjacency line: {aline:?}");
        }
        let count = |i: usize| parse_count(ap[i], "adjacency");
        let pairs = count(1)?;
        let sum_x = parse_amount(ap[2], "adjacency")?;
        let strands = [count(3)?, count(4)?];
        let all_pairs = count(5)?;
        let apart = count(6)?;
        let apart_sum = parse_amount(ap[7], "adjacency")?;

        let mut bins_vec: Vec<Vec<f64>> = Vec::with_capacity(3);
        for a in 0..3 {
            let bline = next(&mut r, &mut line)?;
            let bp: Vec<&str> = bline.split_whitespace().collect();
            if bp.len() != 2 + N_BINS + 1 || bp[0] != "adj_bins" || bp[1].parse::<usize>()? != a {
                bail!("invalid adj_bins line for arrangement {a}");
            }
            let row = bp[2..].iter().map(|s| parse_amount(s, "adj_bins")).collect::<Result<_>>()?;
            bins_vec.push(row);
        }
        let bins: [Vec<f64>; 3] = bins_vec.try_into().expect("3 arrangements");

        let mut ov_vec: Vec<Vec<f64>> = Vec::with_capacity(3);
        for a in 0..3 {
            let oline = next(&mut r, &mut line)?;
            let op: Vec<&str> = oline.split_whitespace().collect();
            if op.len() < 3 || op[0] != "adj_overlaps" || op[1].parse::<usize>()? != a {
                bail!("invalid adj_overlaps line for arrangement {a}");
            }
            let len: usize = op[2].parse()?;
            if op.len() - 3 != len {
                bail!("adj_overlaps {a}: expected {len} values, got {}", op.len() - 3);
            }
            let row = op[3..].iter().map(|s| parse_amount(s, "adj_overlaps")).collect::<Result<_>>()?;
            ov_vec.push(row);
        }
        let overlaps: [Vec<f64>; 3] = ov_vec.try_into().expect("3 arrangements");
        let adjacency = AdjacencyCounts::from_raw(bins, pairs, sum_x, strands, all_pairs, overlaps, apart, apart_sum);

        let mut eb_prior = None;
        loop {
            let tail = next(&mut r, &mut line)?;
            if let Some(rest) = tail.strip_prefix("eb_prior ") {
                let p: Vec<f64> = rest.split_whitespace().map(|s| parse_amount(s, "eb_prior")).collect::<Result<_>>()?;
                if p.len() != 4 {
                    bail!("invalid eb_prior line: {tail:?}");
                }
                eb_prior = Some(EmpiricalPrior {
                    hexamer_transitions: p[0],
                    starts_genes: p[1],
                    context_genes: p[2],
                    structure_genes: p[3],
                });
            } else if let Some(rest) = tail.strip_prefix("checksum ") {
                let expected = parse_crc32(rest)?;
                let actual = r.finish_crc();
                if expected != actual {
                    bail!("model checksum mismatch: expected crc32:{expected:08x}, computed crc32:{actual:08x}");
                }
            } else if tail == "end" {
                break;
            } else {
                bail!("expected 'end' trailer, got {tail:?}");
            }
        }

        Ok(TrainedModel {
            table,
            features,
            learned,
            hexamers,
            stop_counts,
            starts,
            all_starts,
            context,
            length,
            adjacency,
            overlap_limit,
            typical_share,
            eb_prior,
            comment,
        })
    }
}

/// Method-of-moments Dirichlet-multinomial concentration `alpha` for a set of
/// count vectors (one per cluster member): `alpha = (1 - sum p_bar^2) / v_true - 1`,
/// where `v_true = sum_j (Var_obs(P_j) - p_bar_j (1 - p_bar_j) mean(1/n_m))`.
/// Returns `None` if fewer than 2 members have > 1 count or between-member
/// variance does not exceed multinomial sampling noise.
fn dm_concentration(rows: &[Vec<f64>]) -> Option<f64> {
    let valid: Vec<(&[f64], f64)> = rows
        .iter()
        .filter_map(|r| {
            let s: f64 = r.iter().sum();
            (s > 1.0).then_some((r.as_slice(), s))
        })
        .collect();
    let m = valid.len();
    if m < 2 {
        return None;
    }
    let d = valid[0].0.len();
    let mut p_bar = vec![0.0f64; d];
    let mut inv_n_sum = 0.0;
    for &(r, s) in &valid {
        inv_n_sum += 1.0 / s;
        for j in 0..d {
            p_bar[j] += r[j] / s;
        }
    }
    for v in &mut p_bar {
        *v /= m as f64;
    }
    let mean_inv_n = inv_n_sum / m as f64;
    let mut var_obs = 0.0;
    let mut var_samp = 0.0;
    let mut sum_p2 = 0.0;
    for j in 0..d {
        let mut ss = 0.0;
        for &(r, s) in &valid {
            let diff = r[j] / s - p_bar[j];
            ss += diff * diff;
        }
        var_obs += ss / (m - 1) as f64;
        var_samp += p_bar[j] * (1.0 - p_bar[j]) * mean_inv_n;
        sum_p2 += p_bar[j] * p_bar[j];
    }
    let var_true = var_obs - var_samp;
    if var_true <= 1e-12 {
        return None;
    }
    Some(((1.0 - sum_p2) / var_true - 1.0).max(1.0))
}

/// Estimate [`EmpiricalPrior`] from within-cluster dispersion across `models`.
fn estimate_empirical_prior(models: &[TrainedModel]) -> Option<EmpiricalPrior> {
    if models.len() < 2 {
        return None;
    }
    let m = models.len() as f64;
    let mean_n_genes = (models.iter().map(|x| x.n_genes() as f64).sum::<f64>() / m).max(1.0);
    let mean_n_starts = (models.iter().map(|x| x.starts.n_chosen() as f64).sum::<f64>() / m).max(1.0);

    // 1. Coding Markov chain: sum per-row Dirichlet-multinomial concentrations
    // across all 64 first-codon transition rows (capped per row at mean member row count).
    let mut hex_transitions = 0.0;
    for c in 0..64 {
        let rows: Vec<Vec<f64>> = models
            .iter()
            .map(|x| x.hexamers.coding_counts()[c * 64..(c + 1) * 64].iter().map(|&v| v as f64).collect())
            .collect();
        let mean_row = rows.iter().map(|r| r.iter().sum::<f64>()).sum::<f64>() / m;
        if mean_row <= 1.0 {
            continue;
        }
        // Account for seed_coding double-counting when capping at single-pass genome counts.
        let cap = if models[0].features.seed_coding { 0.5 * mean_row } else { mean_row };
        let a = dm_concentration(&rows).map_or(cap, |v| v.min(cap));
        hex_transitions += a;
    }
    hex_transitions = hex_transitions.max(1.0);

    // 2. Start-codon frequencies [ATG, GTG, TTG].
    let start_rows: Vec<Vec<f64>> = models
        .iter()
        .map(|x| x.starts.raw().0.iter().map(|&v| v as f64).collect())
        .collect();
    let starts_genes = dm_concentration(&start_rows).map_or(mean_n_starts, |v| v.min(mean_n_starts));

    // 3. Upstream 30-slot start context: variance-weighted pooled Dirichlet-multinomial
    // concentration across all 30 upstream positions (automatically emphasizing informative
    // motif positions with no hardcoded slot window).
    let ctx_models: Vec<&ContextStats> = models.iter().filter_map(|x| x.context.as_ref()).collect();
    let context_genes = if ctx_models.len() >= 2 {
        let mc = ctx_models.len() as f64;
        let mean_ctx_n = (ctx_models.iter().map(|c| c.n_chosen as f64).sum::<f64>() / mc).max(1.0);
        let mut tot_num = 0.0;
        let mut tot_vtrue = 0.0;
        for pos in 0..CTX_UP {
            let valid: Vec<([f64; 4], f64)> = ctx_models
                .iter()
                .filter_map(|c| {
                    let row = c.chosen[pos].map(|v| v as f64);
                    let s: f64 = row.iter().sum();
                    (s > 1.0).then_some((row, s))
                })
                .collect();
            if valid.len() < 2 {
                continue;
            }
            let vm = valid.len() as f64;
            let mut p_bar = [0.0f64; 4];
            let mut inv_n = 0.0;
            for &(r, s) in &valid {
                inv_n += 1.0 / s;
                for b in 0..4 {
                    p_bar[b] += r[b] / s;
                }
            }
            for p in &mut p_bar {
                *p /= vm;
            }
            let mean_inv = inv_n / vm;
            let mut v_obs = 0.0;
            let mut v_samp = 0.0;
            let mut sum_p2 = 0.0;
            for b in 0..4 {
                let ss: f64 = valid.iter().map(|&(r, s)| (r[b] / s - p_bar[b]).powi(2)).sum();
                v_obs += ss / (vm - 1.0);
                v_samp += p_bar[b] * (1.0 - p_bar[b]) * mean_inv;
                sum_p2 += p_bar[b] * p_bar[b];
            }
            tot_num += 1.0 - sum_p2;
            tot_vtrue += (v_obs - v_samp).max(0.0);
        }
        if tot_vtrue > 1e-12 {
            (tot_num / tot_vtrue - 1.0).clamp(1.0, mean_ctx_n)
        } else {
            mean_ctx_n
        }
    } else {
        mean_n_genes
    };

    // 4. Gene length / structure: Normal-Normal Empirical Bayes effective sample size
    // `n_0 = mean(sigma_m^2) / max(eps, Var(mu_m) - mean(sigma_m^2 / n_m))`.
    let len_stats: Vec<(f64, f64, f64)> = models
        .iter()
        .filter_map(|x| {
            let (ln, lsum, lsq) = x.length.raw();
            if ln < 2 {
                return None;
            }
            let nf = ln as f64;
            let mu = lsum / nf;
            let var = (lsq / nf - mu * mu).max(1e-4);
            Some((mu, var, nf))
        })
        .collect();
    let structure_genes = if len_stats.len() >= 2 {
        let ml = len_stats.len() as f64;
        let mu_bar = len_stats.iter().map(|&(mu, _, _)| mu).sum::<f64>() / ml;
        let var_mu = len_stats.iter().map(|&(mu, _, _)| (mu - mu_bar).powi(2)).sum::<f64>() / (ml - 1.0);
        let mean_var = len_stats.iter().map(|&(_, v, _)| v).sum::<f64>() / ml;
        let mean_samp = len_stats.iter().map(|&(_, v, nf)| v / nf).sum::<f64>() / ml;
        let tau2 = var_mu - mean_samp;
        if tau2 > 1e-12 {
            (mean_var / tau2).clamp(1.0, mean_n_genes)
        } else {
            mean_n_genes
        }
    } else {
        mean_n_genes
    };

    Some(EmpiricalPrior {
        hexamer_transitions: hex_transitions,
        starts_genes,
        context_genes,
        structure_genes,
    })
}

/// Pure-Rust IEEE 802.3 CRC32 (polynomial `0xEDB8_8320`, same as gzip/zlib),
/// backed by the already-present `flate2` dependency.
struct Crc32(flate2::Crc);

impl Crc32 {
    fn new() -> Self {
        Crc32(flate2::Crc::new())
    }

    fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn finish(&self) -> u32 {
        self.0.sum()
    }
}

/// Update `crc` with one normalized line, skipping blank lines, `#` comments,
/// `comment` metadata lines, and `checksum` lines.
fn hash_line(crc: &mut Crc32, raw: &[u8]) {
    let Ok(s) = std::str::from_utf8(raw) else {
        crc.update(raw);
        crc.update(b"\n");
        return;
    };
    let s = s.trim();
    if s.is_empty()
        || s.starts_with('#')
        || parse_comment_line(s).is_some()
        || s.starts_with("checksum ")
    {
        return;
    }
    crc.update(s.as_bytes());
    crc.update(b"\n");
}

fn feed_crc_lines(crc: &mut Crc32, line_buf: &mut Vec<u8>, mut data: &[u8]) {
    while let Some(nl) = data.iter().position(|&b| b == b'\n') {
        let raw = &data[..nl];
        if line_buf.is_empty() {
            hash_line(crc, raw);
        } else {
            line_buf.extend_from_slice(raw);
            hash_line(crc, line_buf);
            line_buf.clear();
        }
        data = &data[nl + 1..];
    }
    if !data.is_empty() {
        line_buf.extend_from_slice(data);
    }
}

struct CrcWriter<W> {
    inner: W,
    crc: Crc32,
    line_buf: Vec<u8>,
}

impl<W> CrcWriter<W> {
    fn new(inner: W) -> Self {
        CrcWriter { inner, crc: Crc32::new(), line_buf: Vec::new() }
    }

    fn feed(&mut self, data: &[u8]) {
        feed_crc_lines(&mut self.crc, &mut self.line_buf, data);
    }

    fn finish_crc(&mut self) -> u32 {
        if !self.line_buf.is_empty() {
            hash_line(&mut self.crc, &self.line_buf);
            self.line_buf.clear();
        }
        self.crc.finish()
    }

    fn into_inner(self) -> W {
        self.inner
    }
}

impl<W: Write> Write for CrcWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.feed(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

struct CrcBufRead<R> {
    inner: R,
    crc: Crc32,
    line_buf: Vec<u8>,
}

impl<R> CrcBufRead<R> {
    fn new(inner: R) -> Self {
        CrcBufRead { inner, crc: Crc32::new(), line_buf: Vec::new() }
    }

    fn feed(&mut self, data: &[u8]) {
        feed_crc_lines(&mut self.crc, &mut self.line_buf, data);
    }

    fn finish_crc(&mut self) -> u32 {
        if !self.line_buf.is_empty() {
            hash_line(&mut self.crc, &self.line_buf);
            self.line_buf.clear();
        }
        self.crc.finish()
    }
}

impl<R: std::io::Read> std::io::Read for CrcBufRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.feed(&buf[..n]);
        Ok(n)
    }
}

impl<R: BufRead> BufRead for CrcBufRead<R> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        self.inner.fill_buf()
    }

    fn consume(&mut self, amt: usize) {
        if amt > 0 {
            if let Ok(avail) = self.inner.fill_buf() {
                let n = amt.min(avail.len());
                feed_crc_lines(&mut self.crc, &mut self.line_buf, &avail[..n]);
            }
            self.inner.consume(amt);
        }
    }
}

fn parse_crc32(spec: &str) -> Result<u32> {
    let hex = spec
        .trim()
        .strip_prefix("crc32:")
        .ok_or_else(|| anyhow::anyhow!("unsupported checksum format {spec:?} (expected crc32:<8-hex>)"))?;
    if hex.len() != 8 {
        bail!("invalid crc32 checksum length in {spec:?}");
    }
    u32::from_str_radix(hex, 16).with_context(|| format!("invalid crc32 hex in {spec:?}"))
}

fn write_comment<W: Write>(w: &mut W, comment: &str) -> Result<()> {
    for line in comment.split('\n') {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            writeln!(w, "comment")?;
        } else {
            writeln!(w, "comment {line}")?;
        }
    }
    Ok(())
}

fn parse_comment_line(line: &str) -> Option<&str> {
    if line == "comment" {
        Some("")
    } else {
        line.strip_prefix("comment ")
    }
}

fn strip_key<'a>(line: &'a str, key: &str) -> Result<&'a str> {
    let mut it = line.splitn(2, ' ');
    let k = it.next().unwrap_or("");
    let v = it.next().ok_or_else(|| anyhow::anyhow!("missing value for {key:?} in {line:?}"))?;
    if k != key {
        bail!("expected key {key:?}, got {k:?}");
    }
    Ok(v.trim())
}

fn parse_kv<T: std::str::FromStr>(line: &str, key: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    strip_key(line, key)?.parse().with_context(|| format!("invalid value for {key:?}"))
}

/// Parse a non-negative, finite amount (a fractional count, a sum of lengths
/// or a share): `str::parse` alone takes `NaN`, `inf` and negative numbers.
fn parse_amount(s: &str, what: &str) -> Result<f64> {
    let v: f64 = s.parse().with_context(|| format!("{what}: invalid number {s:?}"))?;
    if !(0.0..=MAX_TOTAL as f64).contains(&v) {
        bail!("{what}: {s} is out of range");
    }
    Ok(v)
}

/// Parse a single count, at most [`MAX_TOTAL`].
fn parse_count(s: &str, what: &str) -> Result<usize> {
    let v: u64 = s.parse().with_context(|| format!("{what}: invalid count {s:?}"))?;
    check_total(&[v], what)?;
    Ok(usize::try_from(v)?)
}

/// Check that `counts` add up to at most [`MAX_TOTAL`] (so later sums over
/// them cannot overflow).
fn check_total(counts: &[u64], what: &str) -> Result<()> {
    match counts.iter().try_fold(0u64, |t, &c| t.checked_add(c)) {
        Some(t) if t <= MAX_TOTAL => Ok(()),
        _ => bail!("{what}: counts out of range"),
    }
}

fn parse_u64_list(line: &str, key: &str, expected: usize) -> Result<Vec<u64>> {
    let rest = strip_key(line, key)?;
    let vals: Vec<u64> = rest.split_whitespace().map(|s| s.parse()).collect::<std::result::Result<_, _>>()?;
    if vals.len() != expected {
        bail!("{key}: expected {expected} values, got {}", vals.len());
    }
    check_total(&vals, key)?;
    Ok(vals)
}

fn write_u64_grid<W: Write>(w: &mut W, name: &str, vals: &[u64], cols: usize) -> Result<()> {
    writeln!(w, "{name} {}", vals.len())?;
    for chunk in vals.chunks(cols) {
        for (i, &v) in chunk.iter().enumerate() {
            if i > 0 {
                write!(w, " ")?;
            }
            write!(w, "{v}")?;
        }
        writeln!(w)?;
    }
    Ok(())
}

fn read_u64_grid<R: BufRead>(r: &mut R, buf: &mut String, name: &str, expected: usize) -> Result<Vec<u64>> {
    loop {
        buf.clear();
        if r.read_line(buf)? == 0 {
            bail!("unexpected EOF before {name}");
        }
        let s = buf.trim();
        if !s.is_empty() && !s.starts_with('#') {
            let n: usize = parse_kv(s, name)?;
            if n != expected {
                bail!("{name}: expected length {expected}, got {n}");
            }
            break;
        }
    }
    let mut out = Vec::with_capacity(expected);
    while out.len() < expected {
        buf.clear();
        if r.read_line(buf)? == 0 {
            bail!("unexpected EOF reading {name}");
        }
        for tok in buf.split_whitespace() {
            out.push(tok.parse()?);
        }
    }
    if out.len() != expected {
        bail!("{name}: expected {expected} values, got {}", out.len());
    }
    check_total(&out, name)?;
    Ok(out)
}

fn read_u64_rows4<R: BufRead>(r: &mut R, buf: &mut String, n: usize) -> Result<Vec<[u64; 4]>> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        buf.clear();
        if r.read_line(buf)? == 0 {
            bail!("unexpected EOF reading context u64 rows");
        }
        let s = buf.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let p: Vec<u64> = s.split_whitespace().map(|x| x.parse()).collect::<std::result::Result<_, _>>()?;
        if p.len() != 4 {
            bail!("expected 4 values in context row, got {}", p.len());
        }
        check_total(&p, "context")?;
        out.push([p[0], p[1], p[2], p[3]]);
    }
    Ok(out)
}

fn read_f64_rows4<R: BufRead>(r: &mut R, buf: &mut String, n: usize) -> Result<Vec<[f64; 4]>> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        buf.clear();
        if r.read_line(buf)? == 0 {
            bail!("unexpected EOF reading context class rows");
        }
        let s = buf.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let p: Vec<f64> = s.split_whitespace().map(|x| parse_amount(x, "class")).collect::<Result<_>>()?;
        if p.len() != 4 {
            bail!("expected 4 values in context class row, got {}", p.len());
        }
        out.push([p[0], p[1], p[2], p[3]]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::GeneticCode;
    use crate::predict::{self, Features};

    #[test]
    fn model_and_bank_comments_roundtrip_and_pool() {
        let mut seq = Vec::new();
        for _ in 0..30 {
            seq.extend_from_slice(b"TTAATTAATTAAATG");
            seq.extend_from_slice(&b"GCCGCTGCG".repeat(25));
            seq.extend_from_slice(b"TAA");
        }
        let code = GeneticCode::new(11).unwrap();
        let mut m1 = predict::predict(&[&seq], &code, Features::full(), 3).model.unwrap();
        let mut m2 = m1.clone();
        m1.comment = Some("genome=alpha.fna\nline2".to_string());
        m2.comment = Some("genome=beta.fna".to_string());

        // Single model multi-line comment roundtrip.
        let mut buf = Vec::new();
        m1.to_writer(&mut buf).unwrap();
        let txt = String::from_utf8(buf.clone()).unwrap();
        assert!(txt.starts_with("startle-model v1\ncomment genome=alpha.fna\ncomment line2\ntable 11\n"));
        let m1_rt = TrainedModel::from_reader(std::io::Cursor::new(&buf)).unwrap();
        assert_eq!(m1_rt.comment.as_deref(), Some("genome=alpha.fna\nline2"));

        // Pooled model summarizes member comments; bank comment roundtrips too.
        let pooled = TrainedModel::pool(&[m1, m2]).unwrap();
        assert_eq!(pooled.comment.as_deref(), Some("pooled(2): genome=alpha.fna line2; genome=beta.fna"));
        let bank = TrainedBank {
            comment: Some("test-bank v1\nsecond line".to_string()),
            gc_window: Some(0.08),
            models: vec![("c0".to_string(), pooled)],
        };
        let mut bbuf = Vec::new();
        bank.to_writer(&mut bbuf).unwrap();
        let btxt = String::from_utf8(bbuf.clone()).unwrap();
        assert!(btxt.starts_with("startle-bank v1 1\ncomment test-bank v1\ncomment second line\ngc_window 0.08\nmember c0\n"));
        let bank_rt = TrainedBank::from_bytes(&bbuf).unwrap();
        assert_eq!(bank_rt.comment.as_deref(), Some("test-bank v1\nsecond line"));
        assert_eq!(bank_rt.gc_window, Some(0.08));
        assert_eq!(bank_rt.models[0].1.comment.as_deref(), Some("pooled(2): genome=alpha.fna line2; genome=beta.fna"));

        // Changing gc_window updates the checksum; invalid gc_window values are rejected.
        let mut bank_other_gw = bank.clone();
        bank_other_gw.gc_window = Some(0.10);
        assert_ne!(bank_other_gw.crc32(), bank.crc32());
        for bad_gw in [0.0, -0.05, 1.5, f64::NAN, f64::INFINITY] {
            let mut bad_b = bank.clone();
            bad_b.gc_window = Some(bad_gw);
            assert!(bad_b.to_writer(&mut Vec::new()).is_err());
        }

        // Backwards compatibility: bank and model without comment, gc_window, or checksum lines parse cleanly.
        let no_meta_bank: String = btxt
            .lines()
            .filter(|l| !l.starts_with("comment") && !l.starts_with("gc_window ") && !l.starts_with("checksum "))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let bank_nc = TrainedBank::from_bytes(no_meta_bank.as_bytes()).unwrap();
        assert!(bank_nc.comment.is_none());
        assert!(bank_nc.gc_window.is_none());
        assert!(bank_nc.models[0].1.comment.is_none());

        // Editing a comment line does NOT invalidate the CRC32 checksum.
        let edited_comment = btxt.replace("test-bank v1", "edited-bank-comment").replace("alpha.fna", "renamed.fna");
        let bank_ed = TrainedBank::from_bytes(edited_comment.as_bytes()).unwrap();
        assert_eq!(bank_ed.comment.as_deref(), Some("edited-bank-comment\nsecond line"));
        assert_eq!(bank_ed.crc32(), bank_rt.crc32());

        // Flipping a data line inside the model triggers model checksum mismatch.
        let bad_model = txt.replacen("table 11", "table 4", 1);
        assert_ne!(bad_model, txt);
        let err = TrainedModel::from_reader(std::io::Cursor::new(bad_model.as_bytes())).unwrap_err();
        assert!(err.to_string().contains("model checksum mismatch"), "{err}");

        // Flipping a bank-level line (`member c0` -> `member c1`) triggers bank checksum mismatch.
        let bad_bank = btxt.replacen("member c0", "member c1", 1);
        assert_ne!(bad_bank, btxt);
        let err = TrainedBank::from_bytes(bad_bank.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("bank checksum mismatch"), "{err}");

        // Parallel bank parsing matches serial parsing bit-for-bit across thread counts
        // and enforces the same checksum and error checks.
        let multi_bank = TrainedBank {
            comment: bank.comment.clone(),
            gc_window: bank.gc_window,
            models: (0..6).map(|i| (format!("c{i}"), bank.models[0].1.clone())).collect(),
        };
        let mut mbuf = Vec::new();
        multi_bank.to_writer(&mut mbuf).unwrap();
        let serial = TrainedBank::from_bytes(&mbuf).unwrap();
        for t in [1, 2, 4, 8] {
            let par = TrainedBank::from_bytes_threads(&mbuf, t).unwrap();
            assert_eq!(par.comment, serial.comment);
            assert_eq!(par.gc_window, serial.gc_window);
            assert_eq!(par.models.len(), serial.models.len());
            assert_eq!(par.crc32(), serial.crc32());
            let mut s_out = Vec::new();
            let mut p_out = Vec::new();
            serial.to_writer(&mut s_out).unwrap();
            par.to_writer(&mut p_out).unwrap();
            assert_eq!(p_out, s_out);
        }
        assert!(TrainedBank::from_bytes_threads(bad_bank.as_bytes(), 4).unwrap_err().to_string().contains("bank checksum mismatch"));
        assert!(TrainedBank::from_bytes_threads(b"startle-bank v1 99999999\n", 4).is_err());
        let empty_bank = TrainedBank { comment: Some("empty".into()), gc_window: None, models: vec![] };
        let mut ebuf = Vec::new();
        empty_bank.to_writer(&mut ebuf).unwrap();
        let epar = TrainedBank::from_bytes_threads(&ebuf, 4).unwrap();
        assert_eq!(epar.comment.as_deref(), Some("empty"));
        assert!(epar.models.is_empty());
    }

    #[test]
    fn crc32_matches_ieee_standard_vector() {
        let mut c = Crc32::new();
        c.update(b"123456789");
        assert_eq!(c.finish(), 0xcbf4_3926);
    }

    #[test]
    fn bank_and_model_deserialize_edge_cases() {
        use std::io::Read;
        let mut seq = Vec::new();
        for _ in 0..30 {
            seq.extend_from_slice(b"TTAATTAATTAAATG");
            seq.extend_from_slice(&b"GCCGCTGCG".repeat(25));
            seq.extend_from_slice(b"TAA");
        }
        let code = GeneticCode::new(11).unwrap();
        let m = predict::predict(&[&seq], &code, Features::full(), 3).model.unwrap();
        let bank = TrainedBank {
            comment: Some("edge-cases".to_string()),
            gc_window: Some(0.08),
            models: vec![("c0".to_string(), m.clone()), ("c1".to_string(), m)],
        };
        let mut lf_bytes = Vec::new();
        bank.to_writer(&mut lf_bytes).unwrap();
        let lf_txt = String::from_utf8(lf_bytes.clone()).unwrap();
        let base_crc = bank.crc32();

        // 1. Chunked CrcBufRead / CrcWriter across arbitrary byte boundaries matches whole-slice feed.
        let sample = b"startle-model v1\r\ncomment skip me\r\n# skip too\n  table 11  \r\nno_trailing_nl";
        let mut whole_w = CrcWriter::new(Vec::new());
        whole_w.write_all(sample).unwrap();
        let whole_crc = whole_w.finish_crc();
        for chunk in [1usize, 2, 3, 5, 7, 13, 64] {
            let mut cw = CrcWriter::new(Vec::new());
            for part in sample.chunks(chunk) {
                cw.write_all(part).unwrap();
            }
            assert_eq!(cw.finish_crc(), whole_crc, "CrcWriter chunk={chunk}");

            let mut cr = CrcBufRead::new(std::io::Cursor::new(sample));
            let mut buf = vec![0u8; chunk];
            while cr.read(&mut buf).unwrap() > 0 {}
            assert_eq!(cr.finish_crc(), whole_crc, "CrcBufRead chunk={chunk}");
        }

        // 2. CRLF line endings parse identically in serial and parallel modes.
        let crlf_txt = lf_txt.replace('\n', "\r\n");
        let crlf_serial = TrainedBank::from_bytes(crlf_txt.as_bytes()).unwrap();
        let crlf_par = TrainedBank::from_bytes_threads(crlf_txt.as_bytes(), 4).unwrap();
        assert_eq!(crlf_serial.crc32(), base_crc);
        assert_eq!(crlf_par.crc32(), base_crc);

        // 3. Missing trailing newline parses identically in serial and parallel modes.
        let no_nl = lf_txt.trim_end_matches('\n');
        let no_nl_serial = TrainedBank::from_bytes(no_nl.as_bytes()).unwrap();
        let no_nl_par = TrainedBank::from_bytes_threads(no_nl.as_bytes(), 4).unwrap();
        assert_eq!(no_nl_serial.crc32(), base_crc);
        assert_eq!(no_nl_par.crc32(), base_crc);

        // 4. Missing trailing newline without trailing checksum exercises finish_crc path on model.
        let mut mbuf = Vec::new();
        bank.models[0].1.to_writer(&mut mbuf).unwrap();
        let mtxt = String::from_utf8(mbuf).unwrap();
        let m_no_nl = mtxt.trim_end_matches('\n');
        assert_eq!(TrainedModel::from_reader(std::io::Cursor::new(m_no_nl.as_bytes())).unwrap().crc32(), bank.models[0].1.crc32());

        // 5. Corrupt checksum (model & bank) rejected in serial and parallel modes.
        let bad_model_cs = lf_txt.replacen("table 11", "table 4", 1);
        assert!(TrainedBank::from_bytes(bad_model_cs.as_bytes()).is_err());
        assert!(TrainedBank::from_bytes_threads(bad_model_cs.as_bytes(), 4).is_err());
        let bad_bank_cs = lf_txt.replacen("member c0", "member cx", 1);
        assert!(TrainedBank::from_bytes(bad_bank_cs.as_bytes()).unwrap_err().to_string().contains("bank checksum mismatch"));
        assert!(TrainedBank::from_bytes_threads(bad_bank_cs.as_bytes(), 4).unwrap_err().to_string().contains("bank checksum mismatch"));

        // 6. Truncated input rejected cleanly in serial and parallel modes.
        let trunc = &lf_bytes[..lf_bytes.len() / 2];
        assert!(TrainedBank::from_bytes(trunc).is_err());
        assert!(TrainedBank::from_bytes_threads(trunc, 4).is_err());
        let trunc_mid_line = &lf_bytes[..lf_bytes.len() - 5];
        assert!(TrainedBank::from_bytes(trunc_mid_line).is_err());
        assert!(TrainedBank::from_bytes_threads(trunc_mid_line, 4).is_err());

        // 7. Unicode whitespace (NBSP / ideographic space) retains exact str::trim / split_whitespace semantics.
        let unicode_bank = lf_txt.replacen("startle-bank v1 2", "\u{00a0}startle-bank v1 2\u{3000}", 1);
        let unicode_bank = unicode_bank.replacen("bg_bases ", "bg_bases \u{00a0}", 1);
        // Updating Unicode whitespace outside the CRC-checked value requires stripping checksum or matching trimmed hash.
        let unicode_no_cs: String = unicode_bank.lines().filter(|l| !l.starts_with("checksum ")).collect::<Vec<_>>().join("\n") + "\n";
        assert_eq!(TrainedBank::from_bytes(unicode_no_cs.as_bytes()).unwrap().models.len(), 2);
        assert_eq!(TrainedBank::from_bytes_threads(unicode_no_cs.as_bytes(), 4).unwrap().models.len(), 2);
        // Inside `bg_bases`, NBSP is trimmed only at line ends, not treated as key separator, and split_whitespace accepts it.
        let mut model_no_cs: String = mtxt.lines().filter(|l| !l.starts_with("checksum ")).collect::<Vec<_>>().join("\n") + "\n";
        model_no_cs = model_no_cs.replacen("bg_bases ", "bg_bases \u{3000}", 1);
        assert!(TrainedModel::from_reader(std::io::Cursor::new(model_no_cs.as_bytes())).is_ok());

        // 8. Integer overflow / MAX_TOTAL overflow rejected cleanly (exact arity preserved).
        let replace_first_bg_base = |val: &str| -> String {
            mtxt.lines()
                .filter(|l| !l.starts_with("checksum "))
                .map(|l| {
                    if let Some(rest) = l.strip_prefix("bg_bases ") {
                        let mut parts = rest.split_whitespace();
                        let _ = parts.next();
                        let tail: Vec<&str> = parts.collect();
                        format!("bg_bases {val} {}", tail.join(" "))
                    } else {
                        l.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
                + "\n"
        };
        let ovf_u64 = replace_first_bg_base("18446744073709551616");
        let err_u64 = TrainedModel::from_reader(std::io::Cursor::new(ovf_u64.as_bytes())).unwrap_err();
        assert!(err_u64.to_string().contains("number too large"), "{err_u64}");
        let ovf_max = replace_first_bg_base("9007199254740993");
        let err_max = TrainedModel::from_reader(std::io::Cursor::new(ovf_max.as_bytes())).unwrap_err();
        assert!(err_max.to_string().contains("out of range"), "{err_max}");
    }
}
