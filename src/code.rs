//! Translation tables, as data: which codons are stops and which are starts.
//!
//! Codons are handled as indices 0..64 (two bits per base, A=0, C=1, G=2,
//! T=3, first base most significant). A codon with any base other than
//! A/C/G/T has no index and is neither a start nor a stop.

use anyhow::{Result, bail};

/// Canonical start codons. Non-canonical ones (CTG, ATT, ...) are left for
/// later (roadmap, "Model").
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

/// Standard bacterial/archaeal (table 11) amino acids indexed by 2-bit codon
/// `0..64` (A=0, C=1, G=2, T=3, first base most significant).
const TABLE_11_AA: &[u8; 64] = b"KNKNTTTTRSRSIIMIQHQHPPPPRRRRLLLL\
                                 EDEDAAAAGGGGVVVV*Y*YSSSS*CWCLFLF";

/// Table 4 (Mycoplasma/Spiroplasma): TGA = Trp (`W`).
const TABLE_4_AA: &[u8; 64] = b"KNKNTTTTRSRSIIMIQHQHPPPPRRRRLLLL\
                                EDEDAAAAGGGGVVVV*Y*YSSSSWCWCLFLF";

/// Table 25 (Candidate Division SR1 / Gracilibacteria): TGA = Gly (`G`).
const TABLE_25_AA: &[u8; 64] = b"KNKNTTTTRSRSIIMIQHQHPPPPRRRRLLLL\
                                 EDEDAAAAGGGGVVVV*Y*YSSSSGCWCLFLF";

struct TableDef {
    id: u8,
    stops: &'static [&'static [u8; 3]],
    starts: &'static [(&'static [u8; 3], StartCodon)],
    aa: &'static [u8; 64],
}

const CANONICAL_STARTS: &[(&[u8; 3], StartCodon)] =
    &[(b"ATG", StartCodon::Atg), (b"GTG", StartCodon::Gtg), (b"TTG", StartCodon::Ttg)];

const TABLES: &[TableDef] = &[
    TableDef { id: 11, stops: &[b"TAA", b"TAG", b"TGA"], starts: CANONICAL_STARTS, aa: TABLE_11_AA },
    // TGA = Trp (Mycoplasma, Spiroplasma).
    TableDef { id: 4, stops: &[b"TAA", b"TAG"], starts: CANONICAL_STARTS, aa: TABLE_4_AA },
    // TGA = Gly (SR1, Gracilibacteria).
    TableDef { id: 25, stops: &[b"TAA", b"TAG"], starts: CANONICAL_STARTS, aa: TABLE_25_AA },
];

/// Translation tables accepted on the command line.
pub const SUPPORTED_TABLES: &[u8] = &[4, 11, 25];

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
    /// Whether any base in this sequence is ambiguous (`NO_BASE`). When false,
    /// inner loops can skip per-codon `NO_CODON` checks safely.
    pub has_ambig: bool,
}

impl Encoded {
    pub fn new(seq: &[u8]) -> Self {
        let mut bases = Vec::with_capacity(seq.len());
        let mut or_bits = 0u8;
        for &b in seq {
            let c = BASE_CODES[b as usize];
            or_bits |= c;
            bases.push(c);
        }
        let has_ambig = (or_bits & NO_BASE) != 0;
        let codons = Self::codons_from_bases(&bases, has_ambig);
        Encoded { bases, codons, has_ambig }
    }

    /// Encode the reverse complement directly from `self.bases` without
    /// allocating an intermediate ASCII reverse-complement buffer.
    pub fn reverse_complement(&self) -> Self {
        let bases: Vec<u8> = if !self.has_ambig {
            self.bases.iter().rev().map(|&b| 3 - b).collect()
        } else {
            self.bases.iter().rev().map(|&b| if b != NO_BASE { 3 - b } else { NO_BASE }).collect()
        };
        let codons = Self::codons_from_bases(&bases, self.has_ambig);
        Encoded { bases, codons, has_ambig: self.has_ambig }
    }

    fn codons_from_bases(bases: &[u8], has_ambig: bool) -> Vec<u8> {
        if !has_ambig {
            bases.windows(3).map(|w| (w[0] << 4) | (w[1] << 2) | w[2]).collect()
        } else {
            bases
                .windows(3)
                .map(|w| if (w[0] | w[1] | w[2]) & NO_BASE == 0 { (w[0] << 4) | (w[1] << 2) | w[2] } else { NO_CODON })
                .collect()
        }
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

/// Compact codon classification for single-table-lookup ORF scanning.
pub(crate) const CODON_SENSE: u8 = 0;
pub(crate) const CODON_STOP: u8 = 1;
pub(crate) const CODON_ATG: u8 = 2;
pub(crate) const CODON_GTG: u8 = 3;
pub(crate) const CODON_TTG: u8 = 4;

/// A translation table, with per-codon lookups.
#[derive(Clone, Debug)]
pub struct GeneticCode {
    pub id: u8,
    stop: [bool; 64],
    start: [Option<StartCodon>; 64],
    pub(crate) kind: [u8; 64],
    aa: [u8; 64],
}

impl GeneticCode {
    pub fn new(id: u8) -> Result<Self> {
        let Some(def) = TABLES.iter().find(|t| t.id == id) else {
            bail!("unsupported translation table {id} (supported: {SUPPORTED_TABLES:?})");
        };
        let mut stop = [false; 64];
        let mut start = [None; 64];
        let mut kind = [CODON_SENSE; 64];
        for c in def.stops {
            let idx = codon_index(&c[..], 0).expect("table codons are ACGT");
            stop[idx] = true;
            kind[idx] = CODON_STOP;
        }
        for (c, k) in def.starts {
            let idx = codon_index(&c[..], 0).expect("table codons are ACGT");
            start[idx] = Some(*k);
            kind[idx] = match k {
                StartCodon::Atg => CODON_ATG,
                StartCodon::Gtg => CODON_GTG,
                StartCodon::Ttg => CODON_TTG,
            };
        }
        Ok(GeneticCode { id, stop, start, kind, aa: *def.aa })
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

    /// Translate codon index `c` (0..64) to its IUPAC one-letter amino acid
    /// (or `b'*'` for a stop codon).
    #[inline]
    pub fn translate_codon(&self, c: usize) -> u8 {
        self.aa[c]
    }

    /// Translate a 5'→3' coding nucleotide sequence `cds` (upper-case ACGT/N).
    ///
    /// Follows Prodigal's convention:
    /// - If `!partial_5p`, the first codon is translated as initiator `M` when
    ///   it is a valid start codon in this table;
    /// - Ambiguous codons translate to `X`;
    /// - Trailing stop codons are written as `*` when `include_stop` is true,
    ///   and omitted when `include_stop` is false.
    pub fn translate_cds(&self, cds: &[u8], partial_5p: bool, include_stop: bool) -> String {
        let n_codons = cds.len() / 3;
        let mut out = String::with_capacity(n_codons);
        for k in 0..n_codons {
            let i = k * 3;
            let aa = match codon_index(cds, i) {
                Some(c) if k == 0 && !partial_5p && self.is_start(c) => b'M',
                Some(c) => self.aa[c],
                None => b'X',
            };
            if k + 1 == n_codons && aa == b'*' && !include_stop {
                break;
            }
            out.push(aa as char);
        }
        out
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
        let rc_direct = Encoded::new(&crate::orfs::reverse_complement(seq));
        let rc_fast = e.reverse_complement();
        assert_eq!(rc_fast.bases, rc_direct.bases);
        assert_eq!(rc_fast.codons, rc_direct.codons);
        assert_eq!(rc_fast.has_ambig, rc_direct.has_ambig);
        let clean = b"ACGTACGGTTAGCATGCATGAAACTTT";
        let ec = Encoded::new(clean);
        let rc_c_direct = Encoded::new(&crate::orfs::reverse_complement(clean));
        let rc_c_fast = ec.reverse_complement();
        assert_eq!(rc_c_fast.bases, rc_c_direct.bases);
        assert_eq!(rc_c_fast.codons, rc_c_direct.codons);
        assert!(!rc_c_fast.has_ambig);
        assert!(Encoded::new(b"AC").codons.is_empty());
    }

    #[test]
    fn translation_tables_11_4_and_25() {
        let t11 = GeneticCode::new(11).unwrap();
        let t4 = GeneticCode::new(4).unwrap();
        let t25 = GeneticCode::new(25).unwrap();
        // Initiator GTG -> M when complete, V when 5'-partial; TGA varies by table.
        let cds = b"GTGGCTTGAGCCAACTAA";
        assert_eq!(t11.translate_cds(cds, false, true), "MA*AN*");
        assert_eq!(t4.translate_cds(cds, false, true), "MAWAN*");
        assert_eq!(t25.translate_cds(cds, false, true), "MAGAN*");
        assert_eq!(t4.translate_cds(cds, true, true), "VAWAN*");
        assert_eq!(t4.translate_cds(cds, false, false), "MAWAN");
        // Ambiguous codon -> X, internal TTG -> L, complete TTG start -> M.
        assert_eq!(t11.translate_cds(b"TTGNNNTTGTGA", false, true), "MXL*");
        assert_eq!(t11.translate_cds(b"TTGNNNTTGTGA", true, true), "LXL*");
    }
}
