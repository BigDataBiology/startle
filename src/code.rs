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

/// The choice between tables 11 and 4 (`-g 11,4`): CheckM's rule (also
/// CheckM2's and GTDB-Tk's). Genes are called under both tables, and table 4 is chosen
/// only if its coding density beats table 11's by more than this...
pub const AUTO_MIN_GAIN: f64 = 0.05;
/// ...and is itself above this. Otherwise table 11.
pub const AUTO_MIN_DENSITY: f64 = 0.70;

/// The table [`AUTO_MIN_GAIN`] and [`AUTO_MIN_DENSITY`] choose, given the
/// coding densities (coding bases over all bases) under tables 11 and 4.
///
/// Table 25 (TGA = Gly) has the same stops as table 4, so it gives the same
/// genes: telling the two apart needs the protein sequences, not gene calls.
pub fn choose_table(density_11: f64, density_4: f64) -> u8 {
    if density_4 - density_11 > AUTO_MIN_GAIN && density_4 > AUTO_MIN_DENSITY { 4 } else { 11 }
}

/// [`BASE_CODES`] entry of anything but A/C/G/T (upper case).
pub const NO_BASE: u8 = 4;

/// Two-bit code of every byte: A=0, C=1, G=2, T=3, [`NO_BASE`] for anything
/// else. A table, as these lookups are in the innermost loops.
pub static BASE_CODES: [u8; 256] = {
    let mut t = [NO_BASE; 256];
    t[b'A' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'T' as usize] = 3;
    t
};

/// Two-bit code of a base, or None for anything but A/C/G/T (upper case).
#[inline]
pub fn base_code(b: u8) -> Option<u8> {
    let c = BASE_CODES[b as usize];
    (c != NO_BASE).then_some(c)
}

/// Index (0..64) of the codon starting at `seq[i]`, or None if it contains a
/// base other than A/C/G/T. Panics if fewer than three bases remain.
#[inline]
pub fn codon_index(seq: &[u8], i: usize) -> Option<usize> {
    let s = &seq[i..i + 3];
    let (a, b, c) = (BASE_CODES[s[0] as usize], BASE_CODES[s[1] as usize], BASE_CODES[s[2] as usize]);
    ((a | b | c) & NO_BASE == 0).then_some(((a as usize) << 4) | ((b as usize) << 2) | c as usize)
}

/// [`Encoded::codons`] entry of a codon with a base other than A/C/G/T.
pub const NO_CODON: u8 = 64;

/// A sequence encoded once for the inner loops: the code of every base and
/// the index of the codon at every position.
#[derive(Clone, Debug, Default)]
pub struct Encoded {
    /// Per base: its [`BASE_CODES`] code (0..4, or [`NO_BASE`]).
    pub bases: Vec<u8>,
    /// Per position `i` with three bases from it (`len - 2` entries): the
    /// index of the codon at `i` (as [`codon_index`]), or [`NO_CODON`].
    pub codons: Vec<u8>,
}

impl Encoded {
    pub fn new(seq: &[u8]) -> Self {
        let bases: Vec<u8> = seq.iter().map(|&b| BASE_CODES[b as usize]).collect();
        let codons = bases
            .windows(3)
            .map(|w| if (w[0] | w[1] | w[2]) & NO_BASE == 0 { (w[0] << 4) | (w[1] << 2) | w[2] } else { NO_CODON })
            .collect();
        Encoded { bases, codons }
    }

    /// Length of the sequence.
    pub fn len(&self) -> usize {
        self.bases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }

    /// As [`codon_index`] on the sequence. Panics if fewer than three bases
    /// remain.
    #[inline]
    pub fn codon(&self, i: usize) -> Option<usize> {
        let c = self.codons[i];
        (c != NO_CODON).then_some(c as usize)
    }

    /// As [`crate::coding::hexamer_index`] on the sequence. Panics if fewer
    /// than six bases remain.
    #[inline]
    pub fn hexamer(&self, i: usize) -> Option<usize> {
        let (a, b) = (self.codons[i], self.codons[i + 3]);
        ((a | b) & NO_CODON == 0).then_some(((a as usize) << 6) | b as usize)
    }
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

    /// Is codon index `c` (0..64) a stop codon?
    #[inline]
    pub fn is_stop(&self, c: usize) -> bool {
        self.stop[c]
    }

    /// The start codon at `seq[i..i + 3]`, if it is one.
    #[inline]
    pub fn start_at(&self, seq: &[u8], i: usize) -> Option<StartCodon> {
        codon_index(seq, i).and_then(|c| self.start[c])
    }

    /// The start codon with index `c` (0..64), if it is one.
    #[inline]
    pub fn start(&self, c: usize) -> Option<StartCodon> {
        self.start[c]
    }

    /// Is codon index `c` (0..64) a canonical start codon?
    #[inline]
    pub fn is_start(&self, c: usize) -> bool {
        self.start[c].is_some()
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
    fn auto_table_rule() {
        assert_eq!(choose_table(0.88, 0.89), 11); // a table-11 genome: TGA read-through gains little
        assert_eq!(choose_table(0.60, 0.90), 4);
        assert_eq!(choose_table(0.60, 0.66), 11); // gain, but too low a density
        assert_eq!(choose_table(0.80, 0.85), 11); // not more than 0.05
        assert_eq!(choose_table(0.0, 0.0), 11);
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

    #[test]
    fn encoded_matches_direct_lookups() {
        let seq = b"ACGTNACGGTTAGCAANNTGCATGAAAcTTT";
        let e = Encoded::new(seq);
        assert_eq!(e.len(), seq.len());
        assert_eq!(e.codons.len(), seq.len() - 2);
        for (i, &b) in seq.iter().enumerate() {
            assert_eq!(base_code(b), (e.bases[i] != NO_BASE).then_some(e.bases[i]));
        }
        for i in 0..seq.len() - 2 {
            assert_eq!(e.codon(i), codon_index(seq, i), "{i}");
        }
        for i in 0..seq.len() - 5 {
            assert_eq!(e.hexamer(i), crate::coding::hexamer_index(seq, i), "{i}");
        }
        assert!(Encoded::new(b"AC").codons.is_empty());
    }
}
