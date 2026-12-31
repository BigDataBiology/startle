//! Deterministic batch reports and directory input discovery.
//!
//! A batch run writes two summary files with opposite contracts:
//! - the **report** (`RunReport`, TSV with `# key: value` summary headers) is
//!   bit-for-bit reproducible: no timestamps, timings, hostnames, or directory
//!   paths, with inputs sorted lexicographically by filename;
//! - the **log** (written by the CLI) records non-reproducible runtime
//!   information such as UTC timestamps, command line, paths, elapsed times,
//!   and throughput.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};

use crate::Contig;
use crate::flags::{Flag, describe as describe_flag, is_note};

/// Recognised compression extensions (without leading dot, lower-case).
const COMP_EXTS: &[&str] = &["gz", "bz2", "xz", "zst", "zstd"];

/// Default FASTA extensions (without leading dot, lower-case).
const FASTA_EXTS: &[&str] = &["fa", "fna", "fasta", "fas"];

/// One input FASTA file discovered in a directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputEntry {
    pub path: PathBuf,
    pub file_name: String,
    pub stem: String,
}

/// Discover FASTA files directly inside `dir`, sorted lexicographically by
/// filename.
///
/// Dotfiles and subdirectories are ignored; symlinks to regular files are
/// followed. When `ext` is `None`, matches `.fa`, `.fna`, `.fasta`, and `.fas`
/// (case-insensitive) with optional compression suffix (`.gz`, `.bz2`, `.xz`,
/// `.zst`, `.zstd`). When `ext` is `Some(e)`, matches `.<e>` (and, unless `e`
/// already ends with a compression suffix, `.<e>.<comp>`).
///
/// Fails if no matching files are found or if two input files derive the same
/// output stem.
pub fn discover_fasta_files(dir: &Path, ext: Option<&str>) -> Result<Vec<InputEntry>> {
    let custom_ext = match ext {
        Some(raw) => {
            let trimmed = raw.trim().trim_start_matches('.');
            if trimmed.is_empty() {
                bail!("--ext must not be empty");
            }
            Some(trimmed.to_ascii_lowercase())
        }
        None => None,
    };

    let mut entries = Vec::new();
    let rd = std::fs::read_dir(dir).with_context(|| format!("cannot read input directory {}", dir.display()))?;
    for item in rd {
        let item = item.with_context(|| format!("error reading {}", dir.display()))?;
        let path = item.path();
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if !meta.is_file() {
            continue;
        }
        let Some(file_name) = item.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if file_name.starts_with('.') {
            continue;
        }
        if let Some(stem) = match_and_strip_ext(&file_name, custom_ext.as_deref()) {
            entries.push(InputEntry { path, file_name, stem });
        }
    }

    entries.sort_by(|a, b| a.file_name.cmp(&b.file_name));

    if entries.is_empty() {
        match &custom_ext {
            Some(e) => bail!("no files matching extension `.{e}` found in {}", dir.display()),
            None => bail!(
                "no FASTA files found in {} (checked .fa, .fna, .fasta, .fas with optional compression; \
                 use -x/--ext to match another extension)",
                dir.display()
            ),
        }
    }

    let mut seen_stems: BTreeMap<&str, &str> = BTreeMap::new();
    for entry in &entries {
        if let Some(prev) = seen_stems.insert(entry.stem.as_str(), entry.file_name.as_str()) {
            bail!(
                "duplicate output stem {:?} from {:?} and {:?} in {}; use -x/--ext to select one",
                entry.stem,
                prev,
                entry.file_name,
                dir.display()
            );
        }
    }

    Ok(entries)
}

/// If `file_name` matches `custom_ext` (or the default FASTA extensions when
/// `None`), return the stem with that extension (and any compression suffix)
/// stripped.
fn match_and_strip_ext(file_name: &str, custom_ext: Option<&str>) -> Option<String> {
    let lower = file_name.to_ascii_lowercase();
    let stripped_len = match custom_ext {
        Some(ext) => {
            let ext_has_comp = COMP_EXTS.iter().any(|c| ext == *c || ext.ends_with(&format!(".{c}")));
            if let Some(base) = strip_suffix_dot(&lower, ext) {
                Some(base.len())
            } else if !ext_has_comp {
                strip_comp_suffix(&lower).and_then(|no_comp| strip_suffix_dot(no_comp, ext)).map(str::len)
            } else {
                None
            }
        }
        None => {
            let no_comp = strip_comp_suffix(&lower).unwrap_or(&lower);
            FASTA_EXTS.iter().find_map(|ext| strip_suffix_dot(no_comp, ext)).map(str::len)
        }
    }?;
    if stripped_len == 0 {
        None
    } else {
        Some(file_name[..stripped_len].to_string())
    }
}

/// Derive a genome stem from a single input filename (stripping any recognised
/// compression suffix and then any recognised FASTA suffix).
pub fn stem_from_filename(file_name: &str) -> String {
    match_and_strip_ext(file_name, None).unwrap_or_else(|| {
        let lower = file_name.to_ascii_lowercase();
        let no_comp = strip_comp_suffix(&lower).unwrap_or(&lower);
        if no_comp.is_empty() { file_name.to_string() } else { file_name[..no_comp.len()].to_string() }
    })
}

fn strip_comp_suffix(lower: &str) -> Option<&str> {
    COMP_EXTS.iter().find_map(|c| strip_suffix_dot(lower, c))
}

fn strip_suffix_dot<'a>(s: &'a str, ext: &str) -> Option<&'a str> {
    let rest = s.strip_suffix(ext)?;
    rest.strip_suffix('.')
}

const GC_UPPER: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'G' as usize] = 1;
    t[b'C' as usize] = 1;
    t
};

const ACGT_UPPER: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'A' as usize] = 1;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 1;
    t[b'T' as usize] = 1;
    t
};

fn slice_gc_counts(seq: &[u8]) -> (usize, usize) {
    let (mut gc, mut acgt) = (0usize, 0usize);
    for &b in seq {
        gc += GC_UPPER[b as usize] as usize;
        acgt += ACGT_UPPER[b as usize] as usize;
    }
    (gc, acgt)
}

/// Fraction of `G` and `C` among `A`, `C`, `G`, `T` bases across `contigs`.
pub fn gc_fraction(contigs: &[Contig]) -> f64 {
    gc_fraction_threads(contigs, 1)
}

/// As [`gc_fraction`], summing across contigs in parallel when `threads > 1`.
pub fn gc_fraction_threads(contigs: &[Contig], threads: usize) -> f64 {
    let (gc, acgt) = if threads <= 1 || contigs.len() <= 1 {
        contigs.iter().fold((0usize, 0usize), |(g, a), c| {
            let (cg, ca) = slice_gc_counts(&c.seq);
            (g + cg, a + ca)
        })
    } else {
        let n_chunks = (threads * 4).min(contigs.len());
        let chunk_size = contigs.len().div_ceil(n_chunks);
        let n_chunks = contigs.len().div_ceil(chunk_size);
        let sums = crate::parallel::map_indexed(n_chunks, threads, |ci| {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(contigs.len());
            contigs[start..end].iter().fold((0usize, 0usize), |(g, a), c| {
                let (cg, ca) = slice_gc_counts(&c.seq);
                (g + cg, a + ca)
            })
        });
        sums.into_iter().fold((0usize, 0usize), |(g, a), (cg, ca)| (g + cg, a + ca))
    };
    if acgt == 0 { 0.0 } else { gc as f64 / acgt as f64 }
}

/// Outcome of processing one input genome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenomeStatus {
    Ok,
    Error,
}

impl GenomeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            GenomeStatus::Ok => "ok",
            GenomeStatus::Error => "error",
        }
    }
}

/// Reproducible per-genome row in a [`RunReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct GenomeReport {
    pub genome: String,
    pub file: String,
    pub status: GenomeStatus,
    pub contigs: usize,
    pub bp: usize,
    pub gc: f64,
    pub tables: Vec<u8>,
    pub genes: usize,
    pub coding_density: f64,
    pub warnings: Vec<String>,
    pub notes: Vec<String>,
    pub details: Vec<String>,
}

impl GenomeReport {
    /// Split `flags` into warning names, note names, and formatted detail lines.
    pub fn split_flags(flags: &[Flag]) -> (Vec<String>, Vec<String>, Vec<String>) {
        let mut warnings = Vec::new();
        let mut notes = Vec::new();
        let mut details = Vec::new();
        for f in flags {
            if is_note(f) {
                notes.push(f.0.clone());
            } else {
                warnings.push(f.0.clone());
            }
            details.push(format!("flag {}: {}", f.0, f.1));
        }
        (warnings, notes, details)
    }

    /// Format the sorted unique translation tables as e.g. `11`, `4,11`, or `-`.
    pub fn table_label(&self) -> String {
        if self.tables.is_empty() {
            "-".to_string()
        } else {
            self.tables.iter().map(u8::to_string).collect::<Vec<_>>().join(",")
        }
    }
}

/// Aggregate summary counts derived deterministically from a [`RunReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportSummary {
    pub genomes_total: usize,
    pub genomes_ok: usize,
    pub genomes_failed: usize,
    pub genomes_with_warnings: usize,
    pub genomes_with_notes: usize,
    pub total_contigs: usize,
    pub total_bp: usize,
    pub total_genes: usize,
    pub tables: BTreeMap<String, usize>,
    pub warnings: BTreeMap<String, usize>,
    pub notes: BTreeMap<String, usize>,
}

/// Reproducible report for a single-genome or directory run.
#[derive(Clone, Debug)]
pub struct RunReport {
    pub version: String,
    pub mode: String,
    /// Non-default output-affecting options (no filenames or paths).
    pub options: Vec<String>,
    pub entries: Vec<GenomeReport>,
}

impl RunReport {
    /// Singular/plural labels for the items processed (`sample`/`samples` in
    /// metagenomic mode, `genome`/`genomes` otherwise).
    fn unit_labels(&self) -> (&'static str, &'static str, &'static str, &'static str) {
        if self.mode == "metagenomic" {
            ("sample", "samples", "Sample", "Samples")
        } else {
            ("genome", "genomes", "Genome", "Genomes")
        }
    }

    /// Compute deterministic aggregate summary counts across all entries.
    pub fn summary(&self) -> ReportSummary {
        let mut genomes_ok = 0usize;
        let mut genomes_with_warnings = 0usize;
        let mut genomes_with_notes = 0usize;
        let mut total_contigs = 0usize;
        let mut total_bp = 0usize;
        let mut total_genes = 0usize;
        let mut tables = BTreeMap::new();
        let mut warnings = BTreeMap::new();
        let mut notes = BTreeMap::new();

        for e in &self.entries {
            if e.status == GenomeStatus::Ok {
                genomes_ok += 1;
                let lbl = e.table_label();
                if lbl != "-" {
                    *tables.entry(lbl).or_insert(0) += 1;
                }
            }
            if !e.warnings.is_empty() {
                genomes_with_warnings += 1;
            }
            if !e.notes.is_empty() {
                genomes_with_notes += 1;
            }
            total_contigs += e.contigs;
            total_bp += e.bp;
            total_genes += e.genes;
            for w in &e.warnings {
                *warnings.entry(w.clone()).or_insert(0) += 1;
            }
            for n in &e.notes {
                *notes.entry(n.clone()).or_insert(0) += 1;
            }
        }

        let genomes_total = self.entries.len();
        ReportSummary {
            genomes_total,
            genomes_ok,
            genomes_failed: genomes_total - genomes_ok,
            genomes_with_warnings,
            genomes_with_notes,
            total_contigs,
            total_bp,
            total_genes,
            tables,
            warnings,
            notes,
        }
    }

    /// Write the report as `# key: value` summary lines followed by a TSV table.
    ///
    /// Output is strictly deterministic: no timestamps, timings, or directory
    /// paths.
    pub fn write_tsv<W: Write>(&self, out: &mut W) -> io::Result<()> {
        let s = self.summary();
        let (unit, units, _, _) = self.unit_labels();
        writeln!(out, "# startle-report v1")?;
        writeln!(out, "# version: {}", sanitize_field(&self.version))?;
        writeln!(out, "# mode: {}", sanitize_field(&self.mode))?;
        if !self.options.is_empty() {
            let opts: Vec<String> = self.options.iter().map(|o| sanitize_field(o)).collect();
            writeln!(out, "# options: {}", opts.join(" "))?;
        }
        writeln!(out, "# {units}_total: {}", s.genomes_total)?;
        writeln!(out, "# {units}_ok: {}", s.genomes_ok)?;
        writeln!(out, "# {units}_failed: {}", s.genomes_failed)?;
        writeln!(out, "# {units}_with_warnings: {}", s.genomes_with_warnings)?;
        writeln!(out, "# {units}_with_notes: {}", s.genomes_with_notes)?;
        writeln!(out, "# total_contigs: {}", s.total_contigs)?;
        writeln!(out, "# total_bp: {}", s.total_bp)?;
        writeln!(out, "# total_genes: {}", s.total_genes)?;
        writeln!(out, "# tables: {}", format_counts(&s.tables))?;
        writeln!(out, "# warnings: {}", format_counts(&s.warnings))?;
        writeln!(out, "# notes: {}", format_counts(&s.notes))?;
        writeln!(out, "{unit}\tfile\tstatus\tcontigs\tbp\tgc\ttable\tgenes\tcoding_density\twarnings\tnotes\tdetails")?;
        for e in &self.entries {
            let warn_col = if e.warnings.is_empty() { "-".to_string() } else { e.warnings.join(",") };
            let note_col = if e.notes.is_empty() { "-".to_string() } else { e.notes.join(",") };
            let det_col = if e.details.is_empty() {
                "-".to_string()
            } else {
                e.details.iter().map(|d| sanitize_field(d)).collect::<Vec<_>>().join("; ")
            };
            writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{:.4}\t{}\t{}\t{}",
                sanitize_field(&e.genome),
                sanitize_field(&e.file),
                e.status.as_str(),
                e.contigs,
                e.bp,
                e.gc,
                e.table_label(),
                e.genes,
                e.coding_density,
                sanitize_field(&warn_col),
                sanitize_field(&note_col),
                det_col,
            )?;
        }
        Ok(())
    }

    /// Write a human-readable, bit-for-bit reproducible Markdown summary report.
    ///
    /// Contains the deterministic summary (genomes processed, translation
    /// tables, warning flags and notes with background, and up to 25 genomes
    /// with errors or warnings), pointing to `tsv_file` (basename only, for
    /// reproducibility) for the full per-genome table.
    pub fn write_markdown<W: Write>(&self, out: &mut W, tsv_file: Option<&str>) -> io::Result<()> {
        const MAX_FLAGGED_ROWS: usize = 25;

        let s = self.summary();
        let (unit, units, unit_cap, units_cap) = self.unit_labels();
        writeln!(out, "# startle Report")?;
        writeln!(out)?;
        writeln!(out, "- **Version:** `{}`", sanitize_md_code(&self.version))?;
        writeln!(out, "- **Mode:** `{}`", sanitize_md_code(&self.mode))?;
        if !self.options.is_empty() {
            let opts: Vec<String> = self.options.iter().map(|o| sanitize_md_code(o)).collect();
            writeln!(out, "- **Non-default options:** `{}`", opts.join(" "))?;
        }
        writeln!(out)?;
        writeln!(out, "## Summary")?;
        writeln!(out)?;
        writeln!(out, "| Metric | Value |")?;
        writeln!(out, "|---|---:|")?;
        writeln!(out, "| {units_cap} processed | {} |", fmt_int(s.genomes_total))?;
        writeln!(out, "| Succeeded | {} |", fmt_int(s.genomes_ok))?;
        writeln!(out, "| Failed | {} |", fmt_int(s.genomes_failed))?;
        writeln!(out, "| With warnings | {} |", fmt_int(s.genomes_with_warnings))?;
        writeln!(out, "| With notes | {} |", fmt_int(s.genomes_with_notes))?;
        writeln!(out, "| Total contigs | {} |", fmt_int(s.total_contigs))?;
        writeln!(out, "| Total bases | {} |", fmt_int(s.total_bp))?;
        writeln!(out, "| Total genes | {} |", fmt_int(s.total_genes))?;

        if !s.tables.is_empty() {
            writeln!(out)?;
            writeln!(out, "## Translation Tables")?;
            writeln!(out)?;
            writeln!(out, "| Table | {units_cap} |")?;
            writeln!(out, "|---|---:|")?;
            for (tbl, count) in &s.tables {
                writeln!(out, "| `{}` | {} |", sanitize_md_code(tbl), fmt_int(*count))?;
            }
        }

        writeln!(out)?;
        writeln!(out, "## Flags and Notes")?;
        writeln!(out)?;
        if s.warnings.is_empty() && s.notes.is_empty() {
            writeln!(out, "No warnings or notes.")?;
        } else {
            if !s.warnings.is_empty() {
                writeln!(out, "### Warning Flags")?;
                writeln!(out)?;
                writeln!(out, "| Flag | {units_cap} | Background |")?;
                writeln!(out, "|---|---:|---|")?;
                for (flag, count) in &s.warnings {
                    let bg = describe_flag(flag).unwrap_or("-");
                    writeln!(out, "| `{}` | {} | {} |", sanitize_md_code(flag), fmt_int(*count), sanitize_md_cell(bg))?;
                }
                writeln!(out)?;
            }
            if !s.notes.is_empty() {
                writeln!(out, "### Notes")?;
                writeln!(out)?;
                writeln!(out, "| Note | {units_cap} | Background |")?;
                writeln!(out, "|---|---:|---|")?;
                for (note, count) in &s.notes {
                    let bg = describe_flag(note).unwrap_or("-");
                    writeln!(out, "| `{}` | {} | {} |", sanitize_md_code(note), fmt_int(*count), sanitize_md_cell(bg))?;
                }
                writeln!(out)?;
            }
            let flagged: Vec<&GenomeReport> = self
                .entries
                .iter()
                .filter(|e| e.status != GenomeStatus::Ok || !e.warnings.is_empty())
                .collect();
            if !flagged.is_empty() {
                writeln!(out, "### {units_cap} with Errors or Warnings")?;
                writeln!(out)?;
                writeln!(out, "| {unit_cap} | Status | Warnings | Details |")?;
                writeln!(out, "|---|---|---|---|")?;
                for e in flagged.iter().take(MAX_FLAGGED_ROWS) {
                    let warns = if e.warnings.is_empty() { "-".to_string() } else { e.warnings.join(", ") };
                    let det = if e.details.is_empty() {
                        "-".to_string()
                    } else {
                        e.details.iter().map(|d| sanitize_md_cell(d)).collect::<Vec<_>>().join("; ")
                    };
                    writeln!(
                        out,
                        "| `{}` | {} | {} | {} |",
                        sanitize_md_code(&e.genome),
                        e.status.as_str(),
                        sanitize_md_cell(&warns),
                        det,
                    )?;
                }
                if flagged.len() > MAX_FLAGGED_ROWS {
                    writeln!(out)?;
                    writeln!(
                        out,
                        "*Showing the first {} of {} {units} with errors or warnings.*",
                        fmt_int(MAX_FLAGGED_ROWS),
                        fmt_int(flagged.len()),
                    )?;
                }
            }
        }

        writeln!(out)?;
        match tsv_file {
            Some(name) => writeln!(out, "Per-{unit} results and full flag details are in `{}`.", sanitize_md_code(name))?,
            None => writeln!(out, "Use `--report <FILE>` to write the full per-{unit} TSV table.")?,
        }
        Ok(())
    }
}

fn fmt_int(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn sanitize_md_cell(s: &str) -> String {
    sanitize_field(s).replace('|', "\\|")
}

fn sanitize_md_code(s: &str) -> String {
    sanitize_field(s).replace('`', "'").replace('|', "\\|")
}

fn format_counts(map: &BTreeMap<String, usize>) -> String {
    if map.is_empty() {
        "none".to_string()
    } else {
        map.iter().map(|(k, v)| format!("{}={v}", sanitize_field(k))).collect::<Vec<_>>().join(", ")
    }
}

fn sanitize_field(s: &str) -> String {
    s.chars().map(|c| if c == '\t' || c == '\n' || c == '\r' { ' ' } else { c }).collect()
}

/// Format a [`SystemTime`] as an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`)
/// for the non-reproducible runtime log.
pub fn format_utc_timestamp(t: SystemTime) -> String {
    let (year, month, day, hour, min, sec) = utc_parts(t);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Format a [`SystemTime`] as a filename-safe compact ISO-8601 UTC timestamp
/// (`YYYYMMDDTHHMMSSZ`) for default log filenames.
pub fn format_utc_filename_timestamp(t: SystemTime) -> String {
    let (year, month, day, hour, min, sec) = utc_parts(t);
    format!("{year:04}{month:02}{day:02}T{hour:02}{min:02}{sec:02}Z")
}

fn utc_parts(t: SystemTime) -> (i64, u32, u32, u64, u64, u64) {
    let secs = t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    (year, month, day, hour, min, sec)
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn utc_timestamps_match_known_dates() {
        assert_eq!(format_utc_timestamp(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_filename_timestamp(UNIX_EPOCH), "19700101T000000Z");
        assert_eq!(format_utc_timestamp(UNIX_EPOCH + Duration::from_secs(1_709_164_800)), "2024-02-29T00:00:00Z");
        assert_eq!(format_utc_timestamp(UNIX_EPOCH + Duration::from_secs(1_798_608_144)), "2026-12-30T05:22:24Z");
        assert_eq!(format_utc_filename_timestamp(UNIX_EPOCH + Duration::from_secs(1_798_608_144)), "20261230T052224Z");
    }

    #[test]
    fn extension_matching_and_stems() {
        assert_eq!(match_and_strip_ext("ecoli.fna", None).as_deref(), Some("ecoli"));
        assert_eq!(match_and_strip_ext("ecoli.fna.gz", None).as_deref(), Some("ecoli"));
        assert_eq!(match_and_strip_ext("mag.01.FASTA.ZST", None).as_deref(), Some("mag.01"));
        assert_eq!(match_and_strip_ext("README.txt", None), None);
        assert_eq!(match_and_strip_ext(".fna", None), None);
        assert_eq!(match_and_strip_ext("foo.seq", Some("seq")).as_deref(), Some("foo"));
        assert_eq!(match_and_strip_ext("foo.seq.gz", Some("seq")).as_deref(), Some("foo"));
        assert_eq!(match_and_strip_ext("foo.fna.gz", Some("fna.gz")).as_deref(), Some("foo"));
        assert_eq!(match_and_strip_ext("foo.fna", Some("fna.gz")), None);
    }

    #[test]
    fn discover_sorts_and_rejects_duplicate_stems() {
        let dir = std::env::temp_dir().join(format!("startle-report-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("subdir")).unwrap();
        std::fs::write(dir.join("b.fna.gz"), b"").unwrap();
        std::fs::write(dir.join("a.fa"), b"").unwrap();
        std::fs::write(dir.join(".hidden.fna"), b"").unwrap();
        std::fs::write(dir.join("notes.txt"), b"").unwrap();

        let entries = discover_fasta_files(&dir, None).unwrap();
        let names: Vec<(&str, &str)> = entries.iter().map(|e| (e.file_name.as_str(), e.stem.as_str())).collect();
        assert_eq!(names, [("a.fa", "a"), ("b.fna.gz", "b")]);

        // Adding a.fna creates a duplicate stem "a".
        std::fs::write(dir.join("a.fna"), b"").unwrap();
        let err = discover_fasta_files(&dir, None).unwrap_err().to_string();
        assert!(err.contains("duplicate output stem"), "{err}");

        // Selecting --ext fna resolves the collision.
        let fna_only = discover_fasta_files(&dir, Some("fna")).unwrap();
        let names: Vec<&str> = fna_only.iter().map(|e| e.file_name.as_str()).collect();
        assert_eq!(names, ["a.fna", "b.fna.gz"]);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn report_summary_and_tsv_are_deterministic() {
        let report = RunReport {
            version: "0.2.0-dev".to_string(),
            mode: "genomics".to_string(),
            options: vec!["-g 11".to_string(), "--closed".to_string()],
            entries: vec![
                GenomeReport {
                    genome: "g1".to_string(),
                    file: "g1.fna".to_string(),
                    status: GenomeStatus::Ok,
                    contigs: 2,
                    bp: 1000,
                    gc: 0.5,
                    tables: vec![11],
                    genes: 3,
                    coding_density: 0.75,
                    warnings: vec![],
                    notes: vec!["heterogeneous_contigs".to_string()],
                    details: vec!["flag heterogeneous_contigs: 1/2 contigs".to_string()],
                },
                GenomeReport {
                    genome: "g2".to_string(),
                    file: "g2.fna.gz".to_string(),
                    status: GenomeStatus::Error,
                    contigs: 0,
                    bp: 0,
                    gc: 0.0,
                    tables: vec![],
                    genes: 0,
                    coding_density: 0.0,
                    warnings: vec!["read_error".to_string()],
                    notes: vec![],
                    details: vec!["g2.fna.gz: bad\tgzip\nstream".to_string()],
                },
            ],
        };
        let mut buf = Vec::new();
        report.write_tsv(&mut buf).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("# options: -g 11 --closed\n"), "{text}");
        assert!(text.contains("# genomes_total: 2\n"), "{text}");
        assert!(text.contains("# genomes_ok: 1\n"), "{text}");
        assert!(text.contains("# genomes_failed: 1\n"), "{text}");
        assert!(text.contains("# genomes_with_warnings: 1\n"), "{text}");
        assert!(text.contains("# genomes_with_notes: 1\n"), "{text}");
        assert!(text.contains("# tables: 11=1\n"), "{text}");
        assert!(text.contains("# warnings: read_error=1\n"), "{text}");
        assert!(text.contains("# notes: heterogeneous_contigs=1\n"), "{text}");
        assert!(text.contains("g2\tg2.fna.gz\terror\t0\t0\t0.0000\t-\t0\t0.0000\tread_error\t-\tg2.fna.gz: bad gzip stream\n"), "{text}");

        let mut md_buf = Vec::new();
        report.write_markdown(&mut md_buf, Some("report.tsv")).unwrap();
        let md = String::from_utf8(md_buf).unwrap();
        assert!(md.contains("# startle Report\n"), "{md}");
        assert!(md.contains("- **Non-default options:** `-g 11 --closed`\n"), "{md}");
        assert!(md.contains("| Genomes processed | 2 |\n"), "{md}");
        assert!(md.contains("| Succeeded | 1 |\n"), "{md}");
        assert!(md.contains("| Failed | 1 |\n"), "{md}");
        assert!(md.contains("| `read_error` | 1 | Input file could not be opened"), "{md}");
        assert!(md.contains("| `heterogeneous_contigs` | 1 | Some contigs diverge"), "{md}");
        assert!(!md.contains("## Genomes\n"), "{md}");
        assert!(md.contains("Per-genome results and full flag details are in `report.tsv`."), "{md}");
    }
}
