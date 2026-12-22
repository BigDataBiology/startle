//! Export and import of trained startle models as additive sufficient
//! statistics (roadmap, "Metagenomic mode").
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
use crate::coding::{HexamerCounts, N_HEXAMERS};
use crate::context::{ContextStats, LEN as CTX_LEN, UP as CTX_UP};
use crate::length::LengthCounts;
use crate::predict::Features;
use crate::starts::StartCounts;

const HEADER: &str = "startle-model v1";
const BANK_HEADER: &str = "startle-bank v1";

/// A named bank of pre-trained models (for metagenomic mode).
#[derive(Clone, Debug, Default)]
pub struct TrainedBank {
    pub models: Vec<(String, TrainedModel)>,
}

impl TrainedBank {
    pub fn to_writer<W: Write>(&self, w: &mut W) -> Result<()> {
        writeln!(w, "{BANK_HEADER} {}", self.models.len())?;
        for (name, m) in &self.models {
            writeln!(w, "member {name}")?;
            m.to_writer(w)?;
        }
        Ok(())
    }

    pub fn from_reader<R: BufRead>(mut r: R) -> Result<Self> {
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
        let mut models = Vec::with_capacity(n);
        for i in 0..n {
            let mline = loop {
                line.clear();
                if r.read_line(&mut line)? == 0 {
                    bail!("unexpected EOF before bank member {i}");
                }
                let s = line.trim();
                if !s.is_empty() && !s.starts_with('#') {
                    break s.to_string();
                }
            };
            let name = strip_key(&mline, "member")?.to_string();
            let model = TrainedModel::from_reader(&mut r)?;
            models.push((name, model));
        }
        Ok(TrainedBank { models })
    }

    /// Deserialize a bank from raw bytes, transparently decompressing gzip
    /// payloads (`0x1f 0x8b` header).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.starts_with(&[0x1f, 0x8b]) {
            let gz = flate2::read::GzDecoder::new(bytes);
            Self::from_reader(std::io::BufReader::new(gz))
        } else {
            Self::from_reader(std::io::Cursor::new(bytes))
        }
    }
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
    /// genes so large genomes do not dominate small ones in the same cluster).
    pub fn pool(models: &[TrainedModel]) -> Result<Self> {
        let Some((first, rest)) = models.split_first() else {
            bail!("cannot pool an empty list of models");
        };
        let mut acc = first.scaled_to_genes(1000.0);
        for m in rest {
            acc.merge(&m.scaled_to_genes(1000.0))?;
        }
        Ok(acc)
    }

    /// Serialize the model to a writer in the `startle-model v1` text format.
    pub fn to_writer<W: Write>(&self, w: &mut W) -> Result<()> {
        writeln!(w, "{HEADER}")?;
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
        writeln!(w, "end")?;
        Ok(())
    }

    /// Deserialize a model from a buffered reader.
    pub fn from_reader<R: BufRead>(mut r: R) -> Result<Self> {
        let mut line = String::new();
        let next = |r: &mut R, buf: &mut String| -> Result<String> {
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
        let table: u8 = parse_kv(&next(&mut r, &mut line)?, "table")?;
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

        let pi_line = next(&mut r, &mut line)?;
        let pi_val = strip_key(&pi_line, "typical_share")?;
        let typical_share = if pi_val == "none" { None } else { Some(pi_val.parse().context("invalid typical_share")?) };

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
        let length = LengthCounts::from_raw(lp[1].parse()?, lp[2].parse()?, lp[3].parse()?);

        let cline = next(&mut r, &mut line)?;
        let context = if cline == "context none" {
            None
        } else {
            let cp: Vec<&str> = cline.split_whitespace().collect();
            if cp.len() != 4 || cp[0] != "context" {
                bail!("invalid context line: {cline:?}");
            }
            let n_chosen: u64 = cp[1].parse()?;
            let n_classes: usize = cp[2].parse()?;
            let offset: f64 = cp[3].parse()?;
            let chosen = read_u64_rows4(&mut r, &mut line, CTX_LEN)?;
            let upstream = read_u64_rows4(&mut r, &mut line, CTX_LEN)?;
            let downstream = read_u64_rows4(&mut r, &mut line, CTX_LEN)?;
            let mut classes = Vec::with_capacity(n_classes);
            for _ in 0..n_classes {
                let sh_line = next(&mut r, &mut line)?;
                let share: f64 = parse_kv(&sh_line, "class")?;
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
        let pairs: usize = ap[1].parse()?;
        let sum_x: f64 = ap[2].parse()?;
        let strands = [ap[3].parse()?, ap[4].parse()?];
        let all_pairs: usize = ap[5].parse()?;
        let apart: usize = ap[6].parse()?;
        let apart_sum: f64 = ap[7].parse()?;

        let mut bins_vec: Vec<Vec<f64>> = Vec::with_capacity(3);
        for a in 0..3 {
            let bline = next(&mut r, &mut line)?;
            let bp: Vec<&str> = bline.split_whitespace().collect();
            if bp.len() != 2 + N_BINS + 1 || bp[0] != "adj_bins" || bp[1].parse::<usize>()? != a {
                bail!("invalid adj_bins line for arrangement {a}");
            }
            let row: Vec<f64> = bp[2..].iter().map(|s| s.parse()).collect::<std::result::Result<_, _>>()?;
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
            if op.len() != 3 + len {
                bail!("adj_overlaps {a}: expected {len} values, got {}", op.len() - 3);
            }
            let row: Vec<f64> = op[3..].iter().map(|s| s.parse()).collect::<std::result::Result<_, _>>()?;
            ov_vec.push(row);
        }
        let overlaps: [Vec<f64>; 3] = ov_vec.try_into().expect("3 arrangements");
        let adjacency = AdjacencyCounts::from_raw(bins, pairs, sum_x, strands, all_pairs, overlaps, apart, apart_sum);

        let end = next(&mut r, &mut line)?;
        if end != "end" {
            bail!("expected 'end' trailer, got {end:?}");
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
        })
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

fn parse_u64_list(line: &str, key: &str, expected: usize) -> Result<Vec<u64>> {
    let rest = strip_key(line, key)?;
    let vals: Vec<u64> = rest.split_whitespace().map(|s| s.parse()).collect::<std::result::Result<_, _>>()?;
    if vals.len() != expected {
        bail!("{key}: expected {expected} values, got {}", vals.len());
    }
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
        let p: Vec<f64> = s.split_whitespace().map(|x| x.parse()).collect::<std::result::Result<_, _>>()?;
        if p.len() != 4 {
            bail!("expected 4 values in context class row, got {}", p.len());
        }
        out.push([p[0], p[1], p[2], p[3]]);
    }
    Ok(out)
}
