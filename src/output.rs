//! Output writers for gene predictions: GFF3, protein FASTA (`.faa`),
//! nucleotide CDS FASTA (`.fna`), Simple Coordinate Output (`.sco`), and
//! Prodigal-compatible GenBank (`.gbk`).
//!
//! All writers operate on `std::io::Write` with no filesystem I/O so the
//! library stays WASM-safe and easy to test.

use std::io::Write;

use anyhow::Result;

use crate::Contig;
use crate::baseline::Gene;
use crate::code::GeneticCode;
use crate::orfs::{Strand, reverse_complement};

/// Coordinate output format for `startle prodigal -f`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordFormat {
    Gff,
    Sco,
    Gbk,
}

/// Extract a gene's 5'→3' coding nucleotide sequence (including stop codon when
/// `!g.partial_3p`, reverse-complemented on the `-` strand).
pub fn gene_dna(contig_seq: &[u8], g: &Gene) -> Vec<u8> {
    let slice = &contig_seq[g.left..g.right];
    match g.strand {
        Strand::Forward => slice.to_vec(),
        Strand::Reverse => reverse_complement(slice),
    }
}

const GC_ANY_CASE: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'G' as usize] = 1;
    t[b'C' as usize] = 1;
    t[b'g' as usize] = 1;
    t[b'c' as usize] = 1;
    t
};

const ACGT_ANY_CASE: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'A' as usize] = 1;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 1;
    t[b'T' as usize] = 1;
    t[b'a' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'g' as usize] = 1;
    t[b't' as usize] = 1;
    t
};

/// GC fraction of a nucleotide slice (ignoring non-ACGT bases).
pub fn seq_gc(seq: &[u8]) -> f64 {
    let (mut gc, mut tot) = (0usize, 0usize);
    for &b in seq {
        gc += GC_ANY_CASE[b as usize] as usize;
        tot += ACGT_ANY_CASE[b as usize] as usize;
    }
    if tot == 0 { 0.0 } else { gc as f64 / tot as f64 }
}

fn write_wrapped<W: Write>(out: &mut W, seq: &[u8], width: usize) -> Result<()> {
    for chunk in seq.chunks(width) {
        out.write_all(chunk)?;
        out.write_all(b"\n")?;
    }
    Ok(())
}

/// Write the GFF3 header (version and one sequence-region per contig; none for
/// an empty contig, as regions have at least one base).
pub fn write_gff_header<W: Write>(out: &mut W, contigs: &[Contig]) -> Result<()> {
    writeln!(out, "##gff-version 3")?;
    for c in contigs.iter().filter(|c| !c.seq.is_empty()) {
        writeln!(out, "##sequence-region {} 1 {}", c.id, c.seq.len())?;
    }
    Ok(())
}

/// Zero-allocation formatter for a GFF score column (`{:.2}` or `.`).
struct GffScore(Option<f64>);

impl std::fmt::Display for GffScore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(s) => write!(f, "{s:.2}"),
            None => f.write_str("."),
        }
    }
}

/// Zero-allocation formatter for Prodigal's `score={:.2};` attribute.
struct ScoreAttr(Option<f64>);

impl std::fmt::Display for ScoreAttr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(s) => write!(f, "score={s:.2};"),
            None => Ok(()),
        }
    }
}

/// The GFF score of gene `i`: its log-likelihood ratio
/// ([`crate::predict::Scored`]), or `.` if the genes have no scores.
fn gff_score(scores: Option<&[f64]>, i: usize) -> GffScore {
    GffScore(scores.map(|s| s[i]))
}

/// The `score=` attribute of gene `i` in Prodigal's formats, or nothing if the
/// genes have no scores.
fn score_attribute(scores: Option<&[f64]>, i: usize) -> ScoreAttr {
    ScoreAttr(scores.map(|s| s[i]))
}

/// Write the genes of one contig as GFF3 `CDS` lines: 1-based inclusive
/// coordinates including the stop codon, their `scores` (one per gene, if the
/// model gives any), IDs `<contig>_<n>` (n from 1, in the order given) and
/// Prodigal-style `partial=XY` and `start_type` attributes (`Edge` for
/// 5'-partial genes).
pub fn write_gff_genes<W: Write>(out: &mut W, contig_id: &str, genes: &[Gene], scores: Option<&[f64]>) -> Result<()> {
    for (i, g) in genes.iter().enumerate() {
        let (pl, pr) = g.partial_left_right();
        let start_type = g.start_codon.map_or("Edge", |c| c.as_str());
        writeln!(
            out,
            "{contig_id}\tstartle\tCDS\t{}\t{}\t{}\t{}\t0\tID={contig_id}_{};partial={}{};start_type={start_type}",
            g.left + 1,
            g.right,
            gff_score(scores, i),
            g.strand.as_str(),
            i + 1,
            pl as u8,
            pr as u8,
        )?;
    }
    Ok(())
}

/// Write protein translations (`.faa`) for one contig with Prodigal-compatible
/// headers (`>contig_i # left # right # strand # ID=...;partial=...;start_type=...;gc_cont=...`)
/// wrapped at 60 characters per line.
pub fn write_proteins<W: Write>(
    out: &mut W,
    contig: &Contig,
    seqnum: usize,
    genes: &[Gene],
    code: &GeneticCode,
    include_stop: bool,
) -> Result<()> {
    for (i, g) in genes.iter().enumerate() {
        let dna = gene_dna(&contig.seq, g);
        let gc = seq_gc(&dna);
        let prot = code.translate_cds(&dna, g.partial_5p, include_stop);
        let (pl, pr) = g.partial_left_right();
        let start_type = g.start_codon.map_or("Edge", |c| c.as_str());
        let strand_int = match g.strand {
            Strand::Forward => 1,
            Strand::Reverse => -1,
        };
        writeln!(
            out,
            ">{}_{} # {} # {} # {} # ID={}_{};partial={}{};start_type={start_type};gc_cont={gc:.3}",
            contig.id,
            i + 1,
            g.left + 1,
            g.right,
            strand_int,
            seqnum,
            i + 1,
            pl as u8,
            pr as u8,
        )?;
        write_wrapped(out, prot.as_bytes(), 60)?;
    }
    Ok(())
}

/// Write nucleotide CDS sequences (`.fna`) for one contig with
/// Prodigal-compatible headers wrapped at 70 characters per line.
pub fn write_nucleotides<W: Write>(
    out: &mut W,
    contig: &Contig,
    seqnum: usize,
    genes: &[Gene],
) -> Result<()> {
    for (i, g) in genes.iter().enumerate() {
        let dna = gene_dna(&contig.seq, g);
        let gc = seq_gc(&dna);
        let (pl, pr) = g.partial_left_right();
        let start_type = g.start_codon.map_or("Edge", |c| c.as_str());
        let strand_int = match g.strand {
            Strand::Forward => 1,
            Strand::Reverse => -1,
        };
        writeln!(
            out,
            ">{}_{} # {} # {} # {} # ID={}_{};partial={}{};start_type={start_type};gc_cont={gc:.3}",
            contig.id,
            i + 1,
            g.left + 1,
            g.right,
            strand_int,
            seqnum,
            i + 1,
            pl as u8,
            pr as u8,
        )?;
        write_wrapped(out, &dna, 70)?;
    }
    Ok(())
}

/// Write Prodigal's two comment lines before a contig's genes (`-f gff` and
/// `-f sco`). Tools read the translation table from `transl_table`; `version`
/// names startle, never Prodigal.
fn write_data_comments<W: Write>(
    out: &mut W,
    contig: &Contig,
    seqnum: usize,
    table: u8,
    run_type: &str,
) -> Result<()> {
    let gc_pct = 100.0 * seq_gc(&contig.seq);
    writeln!(
        out,
        "# Sequence Data: seqnum={seqnum};seqlen={};seqhdr=\"{}\"",
        contig.seq.len(),
        contig.id,
    )?;
    writeln!(
        out,
        "# Model Data: version=startle.v{};run_type={run_type};gc_cont={gc_pct:.2};transl_table={table}",
        env!("CARGO_PKG_VERSION"),
    )?;
    Ok(())
}

/// Write one contig as Prodigal's `-f gff` does: the `# Sequence Data` and
/// `# Model Data` comments, then `CDS` lines with IDs `<seqnum>_<n>`, as in the
/// FASTA headers, and the score both in its column and as `score=`. Without
/// the attributes startle has no values for (RBS motif, confidence, the parts
/// of the score).
#[allow(clippy::too_many_arguments)]
pub fn write_prodigal_gff<W: Write>(
    out: &mut W,
    contig: &Contig,
    seqnum: usize,
    genes: &[Gene],
    scores: Option<&[f64]>,
    table: u8,
    run_type: &str,
) -> Result<()> {
    write_data_comments(out, contig, seqnum, table, run_type)?;
    for (i, g) in genes.iter().enumerate() {
        let (pl, pr) = g.partial_left_right();
        let gc = seq_gc(&gene_dna(&contig.seq, g));
        let start_type = g.start_codon.map_or("Edge", |c| c.as_str());
        writeln!(
            out,
            "{}\tstartle\tCDS\t{}\t{}\t{}\t{}\t0\tID={seqnum}_{};partial={}{};start_type={start_type};gc_cont={gc:.3};{}",
            contig.id,
            g.left + 1,
            g.right,
            gff_score(scores, i),
            g.strand.as_str(),
            i + 1,
            pl as u8,
            pr as u8,
            score_attribute(scores, i),
        )?;
    }
    Ok(())
}

/// Write Simple Coordinate Output (Prodigal `-f sco`) for one contig.
pub fn write_sco<W: Write>(
    out: &mut W,
    contig: &Contig,
    seqnum: usize,
    genes: &[Gene],
    table: u8,
    run_type: &str,
) -> Result<()> {
    write_data_comments(out, contig, seqnum, table, run_type)?;
    for (i, g) in genes.iter().enumerate() {
        writeln!(out, ">{}_{}_{}_{}", i + 1, g.left + 1, g.right, g.strand.as_str())?;
    }
    Ok(())
}

/// Write minimal Prodigal-compatible GenBank feature table (Prodigal `-f gbk`)
/// for one contig, with the genes' `scores`, if any, as `score=`.
#[allow(clippy::too_many_arguments)]
pub fn write_gbk<W: Write>(
    out: &mut W,
    contig: &Contig,
    seqnum: usize,
    genes: &[Gene],
    scores: Option<&[f64]>,
    table: u8,
    run_type: &str,
) -> Result<()> {
    let gc_pct = 100.0 * seq_gc(&contig.seq);
    writeln!(
        out,
        "DEFINITION  seqnum={seqnum};seqlen={};seqhdr=\"{}\";version=startle.v{};run_type={run_type};gc_cont={gc_pct:.2};transl_table={table}",
        contig.seq.len(),
        contig.id,
        env!("CARGO_PKG_VERSION"),
    )?;
    writeln!(out, "FEATURES             Location/Qualifiers")?;
    for (i, g) in genes.iter().enumerate() {
        let (pl, pr) = g.partial_left_right();
        let left_s = if pl { format!("<{}", g.left + 1) } else { format!("{}", g.left + 1) };
        let right_s = if pr { format!(">{}", g.right) } else { format!("{}", g.right) };
        let loc = match g.strand {
            Strand::Forward => format!("{left_s}..{right_s}"),
            Strand::Reverse => format!("complement({left_s}..{right_s})"),
        };
        let dna = gene_dna(&contig.seq, g);
        let gc = seq_gc(&dna);
        let start_type = g.start_codon.map_or("Edge", |c| c.as_str());
        writeln!(out, "     CDS             {loc}")?;
        writeln!(
            out,
            "                     /note=\"ID={seqnum}_{};partial={}{};start_type={start_type};gc_cont={gc:.3};{}\"",
            i + 1,
            pl as u8,
            pr as u8,
            score_attribute(scores, i),
        )?;
    }
    writeln!(out, "//")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::StartCodon;

    #[test]
    fn protein_and_nucleotide_writers_match_prodigal_format() {
        // Forward GTG..TAA (table 11: M..*), plus reverse ATG..TGA (revcomp of TCA..CAT)
        let fwd = b"GTGGCCGCCTAA";
        let rev = reverse_complement(b"ATGTTTTGA");
        let mut seq = Vec::new();
        seq.extend_from_slice(fwd);
        seq.extend_from_slice(b"AAAA");
        let rev_left = seq.len();
        seq.extend_from_slice(&rev);
        let rev_right = seq.len();
        let contig = Contig { id: "c1".into(), seq };
        let genes = vec![
            Gene { strand: Strand::Forward, left: 0, right: fwd.len(), partial_5p: false, partial_3p: false, start_codon: Some(StartCodon::Gtg) },
            Gene { strand: Strand::Reverse, left: rev_left, right: rev_right, partial_5p: false, partial_3p: false, start_codon: Some(StartCodon::Atg) },
        ];
        let code = GeneticCode::new(11).unwrap();
        let mut faa = Vec::new();
        write_proteins(&mut faa, &contig, 1, &genes, &code, true).unwrap();
        let faa_s = String::from_utf8(faa).unwrap();
        assert!(faa_s.contains(">c1_1 # 1 # 12 # 1 # ID=1_1;partial=00;start_type=GTG;gc_cont=0.667\nMAA*\n"), "{faa_s}");
        assert!(faa_s.contains(">c1_2 # 17 # 25 # -1 # ID=1_2;partial=00;start_type=ATG;gc_cont=0.222\nMF*\n"), "{faa_s}");

        let mut fna = Vec::new();
        write_nucleotides(&mut fna, &contig, 1, &genes).unwrap();
        let fna_s = String::from_utf8(fna).unwrap();
        assert!(fna_s.contains("GTGGCCGCCTAA\n"), "{fna_s}");
        assert!(fna_s.contains("ATGTTTTGA\n"), "{fna_s}");

        let mut sco = Vec::new();
        write_sco(&mut sco, &contig, 1, &genes, 11, "Single").unwrap();
        let sco_s = String::from_utf8(sco).unwrap();
        assert!(sco_s.contains(">1_1_12_+\n>2_17_25_-\n"), "{sco_s}");

        // Second contig, table 4: IDs and table must follow the arguments.
        let mut gff = Vec::new();
        write_prodigal_gff(&mut gff, &contig, 2, &genes, Some(&[12.346, 6.0]), 4, "Single").unwrap();
        let expected = format!(
            "# Sequence Data: seqnum=2;seqlen=25;seqhdr=\"c1\"\n\
             # Model Data: version=startle.v{};run_type=Single;gc_cont=40.00;transl_table=4\n\
             c1\tstartle\tCDS\t1\t12\t12.35\t+\t0\tID=2_1;partial=00;start_type=GTG;gc_cont=0.667;score=12.35;\n\
             c1\tstartle\tCDS\t17\t25\t6.00\t-\t0\tID=2_2;partial=00;start_type=ATG;gc_cont=0.222;score=6.00;\n",
            env!("CARGO_PKG_VERSION")
        );
        assert_eq!(String::from_utf8(gff).unwrap(), expected);

        let mut gbk = Vec::new();
        write_gbk(&mut gbk, &contig, 1, &genes, None, 11, "Single").unwrap();
        let gbk_s = String::from_utf8(gbk).unwrap();
        assert!(gbk_s.contains("     CDS             1..12\n"), "{gbk_s}");
        assert!(gbk_s.contains("     CDS             complement(17..25)\n"), "{gbk_s}");
        assert!(gbk_s.ends_with("//\n"), "{gbk_s}");
    }
}
