//! startle: a gene predictor for microbial genomes.
//!
//! Phase 0: reads a FASTA file and writes a GFF3 file with no features.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};

/// One input sequence (contig, chromosome or plasmid).
pub struct Contig {
    /// First word of the FASTA header.
    pub id: String,
    /// Upper-cased nucleotide sequence.
    pub seq: Vec<u8>,
}

/// Translation tables accepted on the command line.
pub const SUPPORTED_TABLES: &[u8] = &[4, 11, 25];

pub fn check_table(table: u8) -> Result<()> {
    if !SUPPORTED_TABLES.contains(&table) {
        bail!("unsupported translation table {table} (supported: {SUPPORTED_TABLES:?})");
    }
    Ok(())
}

/// Read all records of a FASTA file (optionally gzipped).
pub fn read_fasta(path: &Path) -> Result<Vec<Contig>> {
    let mut reader = needletail::parse_fastx_file(path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    let mut contigs = Vec::new();
    while let Some(record) = reader.next() {
        let record = record.with_context(|| format!("invalid record in {}", path.display()))?;
        let header = String::from_utf8_lossy(record.id());
        let id = header.split_whitespace().next().unwrap_or("").to_string();
        if id.is_empty() {
            bail!("record with an empty identifier in {}", path.display());
        }
        let seq = record.seq().to_ascii_uppercase();
        contigs.push(Contig { id, seq });
    }
    Ok(contigs)
}

/// Write the GFF3 header (version and one sequence-region per contig).
pub fn write_gff_header<W: Write>(out: &mut W, contigs: &[Contig]) -> Result<()> {
    writeln!(out, "##gff-version 3")?;
    for c in contigs {
        writeln!(out, "##sequence-region {} 1 {}", c.id, c.seq.len())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn tables() {
        assert!(check_table(11).is_ok());
        assert!(check_table(4).is_ok());
        assert!(check_table(1).is_err());
    }
}
