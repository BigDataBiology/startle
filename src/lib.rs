//! startle: a gene predictor for microbial genomes.
//!
//! So far: translation tables ([`code`]), ORF enumeration ([`orfs`]), the
//! trivial baselines ([`baseline`]) and the Phase 3 model ([`predict`]) with
//! coding potential ([`coding`]), start-codon priors ([`starts`]), the
//! start context ([`context`]) and the gene length prior ([`length`]), and
//! the chain decoder with interactions between consecutive genes
//! ([`adjacency`]; Phase 4), and the choice between tables 11 and 4
//! ([`recoding`]).

pub mod adjacency;
pub mod baseline;
pub mod code;
pub mod coding;
pub mod compress;
pub mod context;
pub mod flags;
pub mod heterogeneity;
pub mod length;
pub mod model;
pub mod orfs;
pub mod output;
pub mod overlap;
pub mod parallel;
pub mod predict;
pub mod recoding;
pub mod report;
pub mod starts;
pub mod version;

#[cfg(test)]
mod mutation_tests;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};

pub use baseline::Gene;
pub use code::{GeneticCode, SUPPORTED_TABLES};
pub use model::{TrainedBank, TrainedModel};
pub use orfs::{StopSite, Strand, Topology};
pub use output::{CoordFormat, write_gbk, write_gff_genes, write_gff_header, write_gff_region, write_nucleotides, write_prodigal_gff, write_proteins, write_sco};

/// One input sequence (contig, chromosome or plasmid).
pub struct Contig {
    /// First word of the FASTA header.
    pub id: String,
    /// Upper-cased nucleotide sequence.
    pub seq: Vec<u8>,
}

/// Coding density: the bases covered by genes (including stop codons, on
/// either strand) over all bases. A base in several genes counts once
/// (CheckM sums gene lengths instead, which is nearly the same on Prodigal's
/// calls, with their short overlaps). `genes` and `seqs` are per contig; 0
/// if there is no sequence. A gene ending past the end of its contig crosses
/// the origin of a circle.
pub fn coding_density(seqs: &[&[u8]], genes: &[Vec<Gene>]) -> f64 {
    coding_density_threads(seqs, genes, 1)
}

/// As [`coding_density`], parallelising across contigs when `threads > 1`.
pub fn coding_density_threads(seqs: &[&[u8]], genes: &[Vec<Gene>], threads: usize) -> f64 {
    let total: usize = seqs.iter().map(|s| s.len()).sum();
    if total == 0 {
        return 0.0;
    }
    let n = seqs.len().min(genes.len());
    let coding: usize = if threads <= 1 || n <= 1 {
        seqs[..n].iter().zip(&genes[..n]).map(|(s, g)| covered_bases(g, s.len())).sum()
    } else {
        let n_chunks = (threads * 4).min(n);
        let chunk_size = n.div_ceil(n_chunks);
        let n_chunks = n.div_ceil(chunk_size);
        let parts = crate::parallel::map_indexed(n_chunks, threads, |ci| {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(n);
            seqs[start..end].iter().zip(&genes[start..end]).map(|(s, g)| covered_bases(g, s.len())).sum::<usize>()
        });
        parts.into_iter().sum()
    };
    coding as f64 / total as f64
}

/// Bases of one contig of length `n` covered by at least one of `genes` (in any
/// order), which on a circle may cross its end or lie past it.
pub(crate) fn covered_bases(genes: &[Gene], n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(genes.len() + 1);
    for g in genes {
        let left = g.left % n;
        let right = left + g.len();
        spans.push((left, right.min(n)));
        if right > n {
            spans.push((0, right - n));
        }
    }
    spans.sort_unstable();
    let mut covered = 0;
    let mut end = 0; // end of the bases counted so far
    for (left, right) in spans {
        let left = left.max(end);
        if right > left {
            covered += right - left;
            end = right;
        }
    }
    covered
}

/// Minimum uncompressed FASTA file size (4 MiB) before enabling parallel
/// record-boundary chunk parsing in [`read_fasta_threads`].
#[cfg(unix)]
const PARALLEL_FASTA_MIN_BYTES: u64 = 4 * 1024 * 1024;

/// Read all records of a FASTA file, optionally compressed (see [`compress`]).
pub fn read_fasta(path: &Path) -> Result<Vec<Contig>> {
    read_fasta_threads(path, 1)
}

/// As [`read_fasta`], parsing large uncompressed FASTA files on Unix in
/// parallel across up to `threads` workers split on `\n>` record boundaries
/// (producing the exact same contigs in the exact same order).
pub fn read_fasta_threads(path: &Path, threads: usize) -> Result<Vec<Contig>> {
    read_fasta_named_threads(path, &path.display().to_string(), threads)
}

/// As [`read_fasta_threads`], using `name` instead of `path` in error messages
/// (so reproducible directory reports never leak host paths).
pub fn read_fasta_named_threads(path: &Path, name: &str, threads: usize) -> Result<Vec<Contig>> {
    #[cfg(unix)]
    if threads > 1 {
        return read_fasta_unix_parallel(path, name, threads, PARALLEL_FASTA_MIN_BYTES);
    }
    let _ = threads;
    let file = File::open(path).map_err(|e| anyhow::anyhow!("{name}: cannot open file ({})", e.kind()))?;
    read_fasta_from(file, name)
}

#[cfg(unix)]
fn read_fasta_unix_parallel(path: &Path, name: &str, threads: usize, min_bytes: u64) -> Result<Vec<Contig>> {
    use std::os::unix::fs::FileExt;

    let file = File::open(path).map_err(|e| anyhow::anyhow!("{name}: cannot open file ({})", e.kind()))?;
    let meta = file.metadata().with_context(|| format!("cannot stat {name}"))?;
    let file_len = meta.len();
    if !meta.is_file() || file_len < min_bytes {
        return read_fasta_from(file, name);
    }

    // Check magic bytes: compressed inputs fall back to streaming decompression.
    let mut head = [0u8; 6];
    let n_head = read_at_exact_or_eof(&file, &mut head, 0).with_context(|| format!("cannot read {name}"))?;
    if compress::Format::from_magic(&head[..n_head]).is_some() {
        return read_fasta_from(file, name);
    }

    // Locate first non-whitespace byte; only FASTA (`>`) uses the parallel path.
    let mut first_pos = 0u64;
    let mut probe = [0u8; 4096];
    let first_byte = 'find_first: loop {
        if first_pos >= file_len {
            return Ok(Vec::new());
        }
        let n = file.read_at(&mut probe, first_pos).with_context(|| format!("cannot read {name}"))?;
        if n == 0 {
            return Ok(Vec::new());
        }
        for (i, &b) in probe[..n].iter().enumerate() {
            if !b.is_ascii_whitespace() {
                first_pos += i as u64;
                break 'find_first b;
            }
        }
        first_pos += n as u64;
    };
    if first_byte != b'>' {
        return read_fasta_from(file, name);
    }

    // Partition `[first_pos, file_len)` into record-aligned chunks at `\n>` boundaries.
    let span = file_len - first_pos;
    let max_chunks = if min_bytes >= 2 * 1024 * 1024 {
        ((span / (2 * 1024 * 1024)) as usize).max(1)
    } else {
        threads
    };
    let n_chunks = threads.min(max_chunks);
    if n_chunks <= 1 {
        return read_fasta_from(file, name);
    }

    let mut boundaries: Vec<u64> = Vec::with_capacity(n_chunks + 1);
    boundaries.push(first_pos);
    let mut prev = first_pos;
    for k in 1..n_chunks {
        let target = first_pos + (span * k as u64) / n_chunks as u64;
        if target <= prev {
            continue;
        }
        let split = find_next_record_start(&file, target, file_len).with_context(|| format!("cannot read {name}"))?;
        if split >= file_len {
            break;
        }
        if split > prev {
            boundaries.push(split);
            prev = split;
        }
    }
    boundaries.push(file_len);

    if boundaries.len() <= 2 {
        return read_fasta_from(file, name);
    }

    struct SliceReader<'a> {
        file: &'a File,
        pos: u64,
        end: u64,
    }
    impl Read for SliceReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.end {
                return Ok(0);
            }
            let max_len = (self.end - self.pos).min(buf.len() as u64) as usize;
            let n = self.file.read_at(&mut buf[..max_len], self.pos)?;
            self.pos += n as u64;
            Ok(n)
        }
    }

    let num_parts = boundaries.len() - 1;
    let parts: Vec<Result<Vec<Contig>>> = crate::parallel::map_indexed(num_parts, threads, |i| {
        let start = boundaries[i];
        let end = boundaries[i + 1];
        let mut reader = BufReader::with_capacity(64 * 1024, SliceReader { file: &file, pos: start, end });
        parse_fasta_bufread(&mut reader, name)
    });

    let mut parsed_parts = Vec::with_capacity(num_parts);
    let mut total_contigs = 0usize;
    for part in parts {
        let v = part?;
        total_contigs += v.len();
        parsed_parts.push(v);
    }
    let mut out = Vec::with_capacity(total_contigs);
    for mut v in parsed_parts {
        out.append(&mut v);
    }
    Ok(out)
}

#[cfg(unix)]
fn read_at_exact_or_eof(file: &File, buf: &mut [u8], mut offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut total = 0usize;
    while total < buf.len() {
        let n = file.read_at(&mut buf[total..], offset)?;
        if n == 0 {
            break;
        }
        total += n;
        offset += n as u64;
    }
    Ok(total)
}

/// Find the byte offset of the first `>` immediately preceded by `\n` at or
/// after `from` (returns `file_len` if none exists).
#[cfg(unix)]
fn find_next_record_start(file: &File, from: u64, file_len: u64) -> std::io::Result<u64> {
    use std::os::unix::fs::FileExt;
    if from >= file_len {
        return Ok(file_len);
    }
    let mut pos = from.saturating_sub(1);
    let mut prev_nl = false;
    let mut buf = [0u8; 64 * 1024];
    while pos < file_len {
        let to_read = (file_len - pos).min(buf.len() as u64) as usize;
        let n = file.read_at(&mut buf[..to_read], pos)?;
        if n == 0 {
            break;
        }
        let slice = &buf[..n];
        if prev_nl && slice[0] == b'>' && pos >= from {
            return Ok(pos);
        }
        let mut i = 0usize;
        while i < n {
            let Some(rel) = find_nl(&slice[i..]) else {
                break;
            };
            let nl_idx = i + rel;
            let next_off = pos + nl_idx as u64 + 1;
            if nl_idx + 1 < n && slice[nl_idx + 1] == b'>' && next_off >= from {
                return Ok(next_off);
            }
            i = nl_idx + 1;
        }
        prev_nl = slice[n - 1] == b'\n';
        pos += n as u64;
    }
    Ok(file_len)
}

/// Fast 8-byte SWAR search for the first `\n` byte in `s`.
#[cfg(unix)]
#[inline]
fn find_nl(s: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const NL: u64 = 0x0a0a_0a0a_0a0a_0a0a;

    let (chunks, rem) = s.as_chunks::<8>();
    for (ci, &chunk) in chunks.iter().enumerate() {
        let x = u64::from_le_bytes(chunk) ^ NL;
        let m = x.wrapping_sub(LO) & !x & HI;
        if m != 0 {
            return Some(ci * 8 + (m.trailing_zeros() as usize >> 3));
        }
    }
    let rem_start = chunks.len() * 8;
    for (j, &b) in rem.iter().enumerate() {
        if b == b'\n' {
            return Some(rem_start + j);
        }
    }
    None
}

/// Read all FASTA records of `input` (optionally compressed), called `name`
/// in error messages. An empty input has no records, and a header may have no
/// sequence: these are for the caller to flag ([`flags::input_flags`]).
pub fn read_fasta_from<R: Read + Send>(input: R, name: &str) -> Result<Vec<Contig>> {
    let mut input = compress::reader(input).with_context(|| format!("cannot read {name}"))?;
    let first = loop {
        let buffer = input.fill_buf().with_context(|| format!("cannot read {name}"))?;
        if buffer.is_empty() {
            return Ok(Vec::new());
        }
        let blank = buffer.iter().take_while(|b| b.is_ascii_whitespace()).count();
        let first = buffer.get(blank).copied();
        input.consume(blank);
        if let Some(b) = first {
            break b;
        }
    };
    if first == b'>' {
        return parse_fasta_bufread(&mut *input, name);
    }
    // FASTQ (and any other non-FASTA formats/errors) delegate to needletail.
    let mut reader = needletail::parse_fastx_reader(input).with_context(|| format!("cannot read FASTA from {name}"))?;
    let mut contigs = Vec::new();
    while let Some(record) = reader.next() {
        let record = record.with_context(|| format!("invalid record in {name}"))?;
        let header = String::from_utf8_lossy(record.id());
        let id = header.split_whitespace().next().unwrap_or("").to_string();
        if id.is_empty() {
            bail!("record with an empty identifier in {name}");
        }
        let seq = record.seq().to_ascii_uppercase();
        contigs.push(Contig { id, seq });
    }
    Ok(contigs)
}

/// Fast 8-byte SWAR search for the first `\n` or `\r` byte in `s`.
#[inline]
fn find_nl_or_cr(s: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const NL: u64 = 0x0a0a_0a0a_0a0a_0a0a;
    const CR: u64 = 0x0d0d_0d0d_0d0d_0d0d;

    let (chunks, rem) = s.as_chunks::<8>();
    for (ci, &chunk) in chunks.iter().enumerate() {
        let w = u64::from_le_bytes(chunk);
        let x1 = w ^ NL;
        let m1 = x1.wrapping_sub(LO) & !x1 & HI;
        let x2 = w ^ CR;
        let m2 = x2.wrapping_sub(LO) & !x2 & HI;
        let m = m1 | m2;
        if m != 0 {
            return Some(ci * 8 + (m.trailing_zeros() as usize >> 3));
        }
    }
    let rem_start = chunks.len() * 8;
    for (j, &b) in rem.iter().enumerate() {
        if b == b'\n' || b == b'\r' {
            return Some(rem_start + j);
        }
    }
    None
}

/// Fast single-pass FASTA parser operating directly on a `BufRead` buffer:
/// avoids double-buffering and double-copying while using 8-byte SWAR newline
/// scanning and in-place ASCII uppercasing.
fn parse_fasta_bufread(input: &mut dyn BufRead, name: &str) -> Result<Vec<Contig>> {
    let mut contigs: Vec<Contig> = Vec::new();
    let mut in_header = false;
    let mut at_line_start = true;
    let mut header_buf: Vec<u8> = Vec::new();
    let mut cur_id: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    let finish_header = |header_buf: &mut Vec<u8>| -> Result<String> {
        let trimmed = header_buf.strip_suffix(b"\r").unwrap_or(header_buf);
        let s = String::from_utf8_lossy(trimmed);
        let id = s.split_whitespace().next().unwrap_or("").to_string();
        header_buf.clear();
        if id.is_empty() {
            bail!("record with an empty identifier in {name}");
        }
        Ok(id)
    };

    loop {
        let buf = input.fill_buf().with_context(|| format!("cannot read {name}"))?;
        if buf.is_empty() {
            break;
        }
        let len = buf.len();
        let mut pos = 0usize;
        while pos < len {
            if in_header {
                if let Some(rel) = buf[pos..].iter().position(|&b| b == b'\n') {
                    header_buf.extend_from_slice(&buf[pos..pos + rel]);
                    cur_id = Some(finish_header(&mut header_buf)?);
                    in_header = false;
                    at_line_start = true;
                    pos += rel + 1;
                } else {
                    header_buf.extend_from_slice(&buf[pos..]);
                    pos = len;
                }
            } else {
                if at_line_start && buf[pos] == b'>' {
                    if let Some(id) = cur_id.take() {
                        contigs.push(Contig { id, seq: std::mem::take(&mut cur_seq) });
                    }
                    in_header = true;
                    at_line_start = false;
                    pos += 1;
                    continue;
                }
                match find_nl_or_cr(&buf[pos..]) {
                    Some(rel) => {
                        if rel > 0 {
                            let old = cur_seq.len();
                            cur_seq.extend_from_slice(&buf[pos..pos + rel]);
                            cur_seq[old..].make_ascii_uppercase();
                        }
                        let hit = buf[pos + rel];
                        at_line_start = hit == b'\n';
                        pos += rel + 1;
                    }
                    None => {
                        let old = cur_seq.len();
                        cur_seq.extend_from_slice(&buf[pos..]);
                        cur_seq[old..].make_ascii_uppercase();
                        at_line_start = false;
                        pos = len;
                    }
                }
            }
        }
        input.consume(len);
    }

    if in_header {
        let id = finish_header(&mut header_buf)?;
        contigs.push(Contig { id, seq: Vec::new() });
    } else if let Some(id) = cur_id.take() {
        contigs.push(Contig { id, seq: cur_seq });
    }
    Ok(contigs)
}

/// Write a trained model to `path`.
pub fn save_model(model: &TrainedModel, path: &Path) -> Result<()> {
    let file = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    model.to_writer(&mut w)?;
    w.flush()?;
    Ok(())
}

/// Load a trained model from `path`.
pub fn load_model(path: &Path) -> Result<TrainedModel> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    TrainedModel::from_reader(BufReader::new(file)).with_context(|| format!("invalid model {}", path.display()))
}

/// Read all records of a FASTA file, or of stdin when `path` is `None` or
/// `"-"`; either can be compressed (see [`compress`]).
pub fn read_fasta_or_stdin(path: Option<&Path>) -> Result<Vec<Contig>> {
    read_fasta_or_stdin_threads(path, 1)
}

/// As [`read_fasta_or_stdin`], using up to `threads` workers for large
/// uncompressed FASTA files on Unix.
pub fn read_fasta_or_stdin_threads(path: Option<&Path>, threads: usize) -> Result<Vec<Contig>> {
    match path {
        Some(p) if p != Path::new("-") => read_fasta_threads(p, threads),
        _ => read_fasta_from(std::io::stdin(), "stdin"),
    }
}

/// Buffered output from [`create_output`]. Call [`Output::finish`] at the end:
/// it completes a compressed file, and reports errors in doing so.
pub struct Output(BufWriter<compress::Writer<Box<dyn Write>>>);

impl Output {
    /// Write everything out and complete the compressed stream, if any.
    pub fn finish(self) -> Result<()> {
        self.0.into_inner().map_err(|e| e.into_error())?.finish()?;
        Ok(())
    }
}

impl Write for Output {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

/// Ignores what is written after the reader of a pipe has closed it (as `head`
/// does when it has enough): not an error, and any other output is still
/// written in full.
struct UntilClosed<W> {
    out: W,
    closed: bool,
}

impl<W> UntilClosed<W> {
    fn check<T>(&mut self, result: std::io::Result<T>, if_closed: T) -> std::io::Result<T> {
        match result {
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {
                self.closed = true;
                Ok(if_closed)
            }
            other => other,
        }
    }
}

impl<W: Write> Write for UntilClosed<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.closed {
            return Ok(buf.len());
        }
        let result = self.out.write(buf);
        self.check(result, buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.closed {
            return Ok(());
        }
        let result = self.out.flush();
        self.check(result, ())
    }
}

/// Open an output writer for `path`: stdout (uncompressed) when `path` is
/// `None` or `"-"`, else a file, compressed (deterministically) if its
/// extension is that of a [`compress::Format`]. If it is a pipe that its reader
/// closes, the rest of the output is dropped without an error.
pub fn create_output(path: Option<&Path>) -> Result<Output> {
    let (out, format): (Box<dyn Write>, _) = match path {
        Some(p) if p != Path::new("-") => {
            let file = File::create(p).with_context(|| format!("cannot create {}", p.display()))?;
            (Box::new(file), compress::Format::from_path(p))
        }
        _ => (Box::new(std::io::stdout()), None),
    };
    let out: Box<dyn Write> = Box::new(UntilClosed { out, closed: false });
    Ok(Output(BufWriter::with_capacity(64 * 1024, compress::Writer::new(out, format)?)))
}

/// Write a model bank to `path` in `startle-bank v1` text format, compressed
/// (deterministically) according to its extension, as in [`create_output`].
pub fn save_bank(bank: &TrainedBank, path: &Path) -> Result<()> {
    let mut w = create_output(Some(path))?;
    bank.to_writer(&mut w)?;
    w.finish()
}

/// Write a model bank to `path` in the compact `STBK\x01` binary format,
/// compressed (deterministically) according to its extension (e.g. `.bank.bin.zst`).
pub fn save_bank_binary(bank: &TrainedBank, path: &Path) -> Result<()> {
    let buf = bank.to_binary_vec()?;
    let format = compress::Format::from_path(path);
    let f = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut w = compress::Writer::with_content_size(BufWriter::new(f), format, Some(buf.len() as u64))?;
    w.write_all(&buf)?;
    w.finish()?;
    Ok(())
}

/// Load a model bank (`startle-bank v1`, optionally compressed) from `path`.
pub fn load_bank(path: &Path) -> Result<TrainedBank> {
    load_bank_threads(path, 1)
}

/// Load a model bank (`startle-bank v1`, optionally compressed) from `path`,
/// using up to `threads` worker threads to parse its member models.
pub fn load_bank_threads(path: &Path, threads: usize) -> Result<TrainedBank> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot open {}", path.display()))?;
    TrainedBank::from_bytes_threads(&bytes, threads).with_context(|| format!("invalid model bank {}", path.display()))
}

/// Read a stop list for oracle-stop mode, grouped by sequence ID (in file
/// order within each). Tab-separated, one stop per line: sequence ID, strand
/// (`+` or `-`) and the 1-based coordinate of the stop codon's last base on
/// its strand (see [`StopSite`]: the GFF `end` on `+`, the GFF `start` on
/// `-`). Empty lines and lines starting with `#` are ignored.
pub fn read_stops<R: std::io::Read>(input: R) -> Result<HashMap<String, Vec<StopSite>>> {
    let mut out: HashMap<String, Vec<StopSite>> = HashMap::new();
    for (i, line) in BufReader::new(input).lines().enumerate() {
        let line = line?;
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        let [seqid, strand, pos] = fields[..] else {
            bail!("line {}: expected 3 tab-separated fields (seqid, strand, stop), got {}", i + 1, fields.len());
        };
        let strand = match strand {
            "+" => Strand::Forward,
            "-" => Strand::Reverse,
            _ => bail!("line {}: strand must be + or -, not {strand:?}", i + 1),
        };
        let pos: usize = pos.parse().with_context(|| format!("line {}: invalid stop coordinate {pos:?}", i + 1))?;
        if pos == 0 {
            bail!("line {}: stop coordinates are 1-based", i + 1);
        }
        out.entry(seqid.to_string()).or_default().push(StopSite { strand, pos });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gff_lines() {
        let genes = [
            Gene { strand: Strand::Forward, left: 0, right: 90, partial_5p: true, partial_3p: false, start_codon: None },
            Gene { strand: Strand::Reverse, left: 100, right: 190, partial_5p: true, partial_3p: false, start_codon: None },
            Gene {
                strand: Strand::Reverse,
                left: 200,
                right: 302,
                partial_5p: false,
                partial_3p: true,
                start_codon: Some(code::StartCodon::Gtg),
            },
        ];
        let mut buf = Vec::new();
        write_gff_genes(&mut buf, "c", &genes[..2], None).unwrap();
        write_gff_genes(&mut buf, "d", &genes[2..], Some(&[-1.5])).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert_eq!(
            text,
            "c\tstartle\tCDS\t1\t90\t.\t+\t0\tID=c_1;partial=10;start_type=Edge\n\
             c\tstartle\tCDS\t101\t190\t.\t-\t0\tID=c_2;partial=01;start_type=Edge\n\
             d\tstartle\tCDS\t201\t302\t-1.50\t-\t0\tID=d_1;partial=10;start_type=GTG\n"
        );
    }

    #[test]
    fn stop_lists() {
        let text = "# comment\nc1\t+\t300\n\nc2\t-\t1\r\nc1\t-\t42\n";
        let m = read_stops(text.as_bytes()).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(
            m["c1"],
            vec![StopSite { strand: Strand::Forward, pos: 300 }, StopSite { strand: Strand::Reverse, pos: 42 }]
        );
        assert_eq!(m["c2"], vec![StopSite { strand: Strand::Reverse, pos: 1 }]);
        for bad in ["c1\t+\n", "c1\t.\t3\n", "c1\t+\tx\n", "c1\t+\t0\n", "c1 + 3\n"] {
            assert!(read_stops(bad.as_bytes()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn coding_density_counts_bases_once() {
        let g = |strand, left, right| Gene {
            strand,
            left,
            right,
            partial_5p: false,
            partial_3p: false,
            start_codon: Some(code::StartCodon::Atg),
        };
        let (f, r) = (Strand::Forward, Strand::Reverse);
        let (a, b) = (vec![b'A'; 100], vec![b'A'; 300]);
        let seqs: Vec<&[u8]> = vec![&a, &b];
        assert_eq!(coding_density(&seqs, &[vec![], vec![]]), 0.0);
        // Contig b: [0, 90) and [60, 150) overlap by 30 bases (opposite strands),
        // given out of order; [200, 290) contains [210, 240) (same strand).
        let b_genes = vec![g(r, 60, 150), g(f, 200, 290), g(f, 0, 90), g(f, 210, 240)];
        assert_eq!(coding_density(&seqs, &[vec![g(f, 0, 90)], b_genes]), (90.0 + 150.0 + 90.0) / 400.0);
        // Adjacent genes: nothing shared.
        assert_eq!(coding_density(&seqs, &[vec![g(f, 0, 50), g(r, 50, 100)], vec![]]), 100.0 / 400.0);
        assert_eq!(coding_density(&[], &[]), 0.0);
        // Across the origin of contig a, over a gene there: [80, 100), [0, 40).
        assert_eq!(coding_density(&seqs, &[vec![g(f, 10, 40), g(r, 80, 130)], vec![]]), 60.0 / 400.0);
    }

    #[test]
    fn header_lists_every_contig() {
        let contigs = vec![
            Contig { id: "a".into(), seq: b"ACGT".to_vec() },
            Contig { id: "b".into(), seq: b"AC".to_vec() },
        ];
        let mut buf = Vec::new();
        write_gff_header(&mut buf, &contigs).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert_eq!(text, "##gff-version 3\n##sequence-region a 1 4\n##sequence-region b 1 2\n");
    }

    #[test]
    fn fast_fasta_parser_handles_edge_cases() {
        // Leading whitespace, CRLF, multi-line lowercase, blank lines, empty last contig.
        let raw = b"\n \r\n>c1 extra desc\r\nacgt\r\n\r\nTTgg\n>c2\r\n>c3";
        let contigs = read_fasta_from(&raw[..], "edge").unwrap();
        assert_eq!(contigs.len(), 3);
        assert_eq!((contigs[0].id.as_str(), contigs[0].seq.as_slice()), ("c1", b"ACGTTTGG".as_slice()));
        assert_eq!((contigs[1].id.as_str(), contigs[1].seq.as_slice()), ("c2", b"".as_slice()));
        assert_eq!((contigs[2].id.as_str(), contigs[2].seq.as_slice()), ("c3", b"".as_slice()));

        // Tiny chunk reader (3 bytes at a time) splitting headers and CRLFs across buffers.
        struct Chunked<'a>(&'a [u8]);
        impl std::io::Read for Chunked<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.0.len().min(3).min(buf.len());
                buf[..n].copy_from_slice(&self.0[..n]);
                self.0 = &self.0[n..];
                Ok(n)
            }
        }
        let chunked = read_fasta_from(Chunked(raw), "chunked").unwrap();
        assert_eq!(chunked.len(), contigs.len());
        for (a, b) in chunked.iter().zip(&contigs) {
            assert_eq!((&a.id, &a.seq), (&b.id, &b.seq));
        }

        // Empty input, empty identifier, FASTQ fallback, and garbage input.
        assert!(read_fasta_from(&b"  \n\r\n"[..], "empty").unwrap().is_empty());
        assert!(read_fasta_from(&b">  \nACGT\n"[..], "no_id").is_err());
        assert!(read_fasta_from(&b"not a fasta"[..], "bad").is_err());
        let fq = read_fasta_from(&b"@r1 desc\nacgt\n+\nIIII\n"[..], "fq").unwrap();
        assert_eq!(fq.len(), 1);
        assert_eq!((fq[0].id.as_str(), fq[0].seq.as_slice()), ("r1", b"ACGT".as_slice()));
    }

    #[cfg(unix)]
    #[test]
    fn parallel_fasta_reader_matches_serial_exactly() {
        let dir = std::env::temp_dir().join(format!("startle-test-par-fasta-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("multi.fna");
        let mut raw = Vec::new();
        raw.extend_from_slice(b"\n \r\n");
        for i in 0..80 {
            raw.extend_from_slice(format!(">contig_{i} some desc\r\n").as_bytes());
            if i % 11 == 0 {
                // Empty contig (header followed directly by next header)
                continue;
            }
            let pat = match i % 3 {
                0 => b"acgtACGTnn" as &[u8],
                1 => b"GGCCttaa" as &[u8],
                _ => b"TTAAggccACGT" as &[u8],
            };
            for line in 0..(i % 7 + 1) {
                let _ = line;
                raw.extend_from_slice(&pat.repeat(5));
                raw.extend_from_slice(if i % 2 == 0 { b"\r\n" } else { b"\n" });
            }
            if i % 5 == 0 {
                raw.extend_from_slice(b"\n");
            }
        }
        raw.extend_from_slice(b">last_empty");
        std::fs::write(&path, &raw).unwrap();

        let serial = read_fasta(&path).unwrap();
        assert_eq!(serial.len(), 81);
        for t in [1, 2, 4, 8, 16] {
            let par = read_fasta_unix_parallel(&path, "multi.fna", t, 1).unwrap();
            assert_eq!(par.len(), serial.len(), "t={t}");
            for (a, b) in par.iter().zip(&serial) {
                assert_eq!((&a.id, &a.seq), (&b.id, &b.seq), "t={t}");
            }
        }
        // Single giant contig with no internal `\n>` falls back cleanly.
        let one = dir.join("one.fna");
        std::fs::write(&one, format!(">only\n{}\n", "acgt".repeat(5000))).unwrap();
        let s1 = read_fasta(&one).unwrap();
        let p1 = read_fasta_unix_parallel(&one, "one.fna", 8, 1).unwrap();
        assert_eq!(p1.len(), 1);
        assert_eq!((&p1[0].id, &p1[0].seq), (&s1[0].id, &s1[0].seq));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
