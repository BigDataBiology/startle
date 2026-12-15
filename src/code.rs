//! Translation tables, as data: which codons are stops and which are starts.
//!
//! Codons are handled as indices 0..64 (two bits per base, A=0, C=1, G=2,
//! T=3, first base most significant). A codon with any base other than
//! A/C/G/T has no index and is neither a start nor a stop.

use anyhow::{Result, bail};

/// Canonical start codons. Non-canonical ones (CTG, ATT, ...) are left for
/// later (roadmap Phase 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartCodon {
    Atg,
    Gtg,
    Ttg,
}

impl StartCodon {
    pub fn as_str(self) -> &'static str {
        match self {
            StartCodon::Atg => "ATG",
            StartCodon::Gtg => "GTG",
            StartCodon::Ttg => "TTG",
        }
    }
}

struct TableDef {
    id: u8,
    stops: &'static [&'static [u8; 3]],
    starts: &'static [(&'static [u8; 3], StartCodon)],
}

const CANONICAL_STARTS: &[(&[u8; 3], StartCodon)] =
    &[(b"ATG", StartCodon::Atg), (b"GTG", StartCodon::Gtg), (b"TTG", StartCodon::Ttg)];

const TABLES: &[TableDef] = &[
    TableDef { id: 11, stops: &[b"TAA", b"TAG", b"TGA"], starts: CANONICAL_STARTS },
    // TGA = Trp (Mycoplasma, Spiroplasma).
    TableDef { id: 4, stops: &[b"TAA", b"TAG"], starts: CANONICAL_STARTS },
    // TGA = Gly (SR1, Gracilibacteria).
    TableDef { id: 25, stops: &[b"TAA", b"TAG"], starts: CANONICAL_STARTS },
];

/// Translation tables accepted on the command line.
pub const SUPPORTED_TABLES: &[u8] = &[4, 11, 25];

/// Two-bit code of a base, or None for anything but A/C/G/T (upper case).
#[inline]
pub fn base_code(b: u8) -> Option<u8> {
    match b {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' => Some(3),
        _ => None,
    }
}

/// Index (0..64) of the codon starting at `seq[i]`, or None if it contains a
/// base other than A/C/G/T. Panics if fewer than three bases remain.
#[inline]
pub fn codon_index(seq: &[u8], i: usize) -> Option<usize> {
    let a = base_code(seq[i])?;
    let b = base_code(seq[i + 1])?;
    let c = base_code(seq[i + 2])?;
    Some(((a as usize) << 4) | ((b as usize) << 2) | c as usize)
}

/// A translation table, with per-codon lookups.
pub struct GeneticCode {
    pub id: u8,
    stop: [bool; 64],
    start: [Option<StartCodon>; 64],
}

impl GeneticCode {
    pub fn new(id: u8) -> Result<Self> {
        let Some(def) = TABLES.iter().find(|t| t.id == id) else {
            bail!("unsupported translation table {id} (supported: {SUPPORTED_TABLES:?})");
        };
        let mut stop = [false; 64];
        let mut start = [None; 64];
        for c in def.stops {
            stop[codon_index(&c[..], 0).expect("table codons are ACGT")] = true;
        }
        for (c, kind) in def.starts {
            start[codon_index(&c[..], 0).expect("table codons are ACGT")] = Some(*kind);
        }
        Ok(GeneticCode { id, stop, start })
    }

    /// Is the codon at `seq[i..i + 3]` a stop?
    #[inline]
    pub fn is_stop_at(&self, seq: &[u8], i: usize) -> bool {
        codon_index(seq, i).is_some_and(|c| self.stop[c])
    }

    /// The start codon at `seq[i..i + 3]`, if it is one.
    #[inline]
    pub fn start_at(&self, seq: &[u8], i: usize) -> Option<StartCodon> {
        codon_index(seq, i).and_then(|c| self.start[c])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_tables() {
        for &t in SUPPORTED_TABLES {
            assert!(GeneticCode::new(t).is_ok());
        }
        assert!(GeneticCode::new(1).is_err());
        assert!(GeneticCode::new(2).is_err());
    }

    #[test]
    fn stops_by_table() {
        let t11 = GeneticCode::new(11).unwrap();
        let t4 = GeneticCode::new(4).unwrap();
        let t25 = GeneticCode::new(25).unwrap();
        for c in [b"TAA", b"TAG"] {
            assert!(t11.is_stop_at(c, 0) && t4.is_stop_at(c, 0) && t25.is_stop_at(c, 0));
        }
        assert!(t11.is_stop_at(b"TGA", 0));
        assert!(!t4.is_stop_at(b"TGA", 0));
        assert!(!t25.is_stop_at(b"TGA", 0));
        assert!(!t11.is_stop_at(b"ATG", 0));
    }

    #[test]
    fn starts_and_ambiguous_codons() {
        let t11 = GeneticCode::new(11).unwrap();
        assert_eq!(t11.start_at(b"ATG", 0), Some(StartCodon::Atg));
        assert_eq!(t11.start_at(b"GTG", 0), Some(StartCodon::Gtg));
        assert_eq!(t11.start_at(b"TTG", 0), Some(StartCodon::Ttg));
        assert_eq!(t11.start_at(b"CTG", 0), None);
        assert_eq!(t11.start_at(b"ANG", 0), None);
        assert!(!t11.is_stop_at(b"TNA", 0));
        assert!(!t11.is_stop_at(b"taa", 0)); // input is upper-cased on reading
        assert_eq!(codon_index(b"AAA", 0), Some(0));
        assert_eq!(codon_index(b"TTT", 0), Some(63));
    }
}
