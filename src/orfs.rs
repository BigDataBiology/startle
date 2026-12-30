//! ORF enumeration on both strands.
//!
//! An ORF here is a stop-to-stop open reading frame: the stretch of one frame
//! between an in-frame stop (or a sequence edge) and the next in-frame stop
//! (or edge), together with every candidate start codon in it. Choosing one
//! start per ORF, and which ORFs are genes, is the model's job.
//!
//! Coordinates are on the strand's own sequence: the contig itself for
//! [`Strand::Forward`] and its reverse complement for [`Strand::Reverse`], so
//! 5' → 3' is always increasing. [`to_contig`] maps them back.
//!
//! Sequence edges: an ORF that reaches a contig edge, or a long run of
//! ambiguous bases (see [`MIN_GAP`]), without an in-frame stop is open there.
//! An ORF open at its 5' end may continue past the edge, so it can be called
//! as a 5'-partial gene; one open at its 3' end lacks its stop.
//!
//! For circular sequences ([`Topology`]), `unroll` appends enough leading
//! bases that origin-spanning ORFs read as linear. Then `keep_one_copy` retains
//! one copy of each ORF.

use crate::code::{CODON_ATG, CODON_GTG, CODON_STOP, CODON_TTG, Encoded, GeneticCode, NO_BASE, NO_CODON, StartCodon};

/// Runs of at least this many ambiguous bases (anything but A/C/G/T) are
/// treated as gaps: no ORF spans them, and ORFs touching them are open there,
/// as at a contig edge. Shorter runs are read through; a codon with an
/// ambiguous base is neither a start nor a stop.
pub const MIN_GAP: usize = 50;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Strand {
    Forward,
    Reverse,
}

impl Strand {
    pub fn as_str(self) -> &'static str {
        match self {
            Strand::Forward => "+",
            Strand::Reverse => "-",
        }
    }
}

/// Whether sequences have two ends or none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Topology {
    #[default]
    Linear,
    /// The last base connects to the first, so genes may cross the origin.
    Circular,
}

impl Topology {
    /// The length of the circle, if `seq` is one. (Below 3 bp there is no codon
    /// to go round with, so it is as good as linear.)
    pub(crate) fn circle(self, seq: &[u8]) -> Option<usize> {
        (self == Self::Circular && seq.len() >= 3).then_some(seq.len())
    }
}

/// A candidate start codon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Start {
    /// Position of the codon's first base (strand coordinates).
    pub pos: usize,
    pub codon: StartCodon,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Orf {
    pub strand: Strand,
    /// First base of the first codon after the upstream stop (or of the first
    /// full codon in frame after the edge, if `open_5p`). Strand coordinates.
    pub begin: usize,
    /// One past the last base: includes the stop codon unless `open_3p`.
    pub end: usize,
    /// No in-frame stop between `begin` and the upstream edge or gap.
    pub open_5p: bool,
    /// No stop: the frame runs into the downstream edge or gap.
    pub open_3p: bool,
    /// Candidate starts in `[begin, end)`, 5' to 3'. The stop codon is never
    /// one.
    pub starts: Vec<Start>,
}

impl Orf {
    /// Length (bp, including the stop) of the longest gene this ORF can give:
    /// from `begin` if it is open at the 5' end, otherwise from its most
    /// upstream start. Zero if it has neither.
    pub fn max_len(&self) -> usize {
        if self.open_5p {
            self.end - self.begin
        } else {
            self.starts.first().map_or(0, |s| self.end - s.pos)
        }
    }
}

/// A stop given in oracle-stop mode, on the contig: strand and the 1-based
/// coordinate of the stop codon's last base, read 5' to 3' on its strand.
/// That is the GFF `end` of a `+` gene and the GFF `start` of a `-` gene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StopSite {
    pub strand: Strand,
    pub pos: usize,
}

impl Orf {
    /// The stop of this ORF as a [`StopSite`] on a contig of length `len`, or
    /// None if it has no stop (`open_3p`).
    pub const fn stop_site(&self, len: usize) -> Option<StopSite> {
        if self.open_3p {
            return None;
        }
        let pos = match self.strand {
            Strand::Forward => self.end,
            Strand::Reverse => len - self.end + 1,
        };
        Some(StopSite { strand: self.strand, pos })
    }
}

fn complement(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' => b'A',
        _ => b'N',
    }
}

/// Reverse complement (upper case; anything but A/C/G/T becomes N).
pub fn reverse_complement(seq: &[u8]) -> Vec<u8> {
    seq.iter().rev().map(|&b| complement(b)).collect()
}

/// Map a half-open interval `[a, b)` in strand coordinates to a half-open
/// interval on the contig (forward strand), for a contig of length `len`.
pub fn to_contig(strand: Strand, a: usize, b: usize, len: usize) -> (usize, usize) {
    match strand {
        Strand::Forward => (a, b),
        Strand::Reverse => (len - b, len - a),
    }
}

/// Maximal runs of at least `MIN_GAP` ambiguous bases, as half-open
/// intervals, given the bases' codes ([`Encoded::bases`]).
fn gaps(bases: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < bases.len() {
        if bases[i] == NO_BASE {
            let j = bases[i..].iter().position(|&b| b != NO_BASE).map_or(bases.len(), |k| i + k);
            if j - i >= MIN_GAP {
                out.push((i, j));
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// Enumerate the ORFs of one strand's sequence (already reverse-complemented
/// for [`Strand::Reverse`]). Keeps ORFs whose [`Orf::max_len`] is at least
/// `min_len`; with `min_len` 0, every stop and every open frame gives an ORF.
pub fn orfs_on_strand(seq: &[u8], strand: Strand, code: &GeneticCode, min_len: usize) -> Vec<Orf> {
    orfs_on_strand_encoded(&Encoded::new(seq), strand, code, min_len)
}

/// As [`orfs_on_strand`], on an encoded sequence.
pub fn orfs_on_strand_encoded(seq: &Encoded, strand: Strand, code: &GeneticCode, min_len: usize) -> Vec<Orf> {
    let mut out = Vec::new();
    // Segments between gaps; each is scanned as if it were a whole contig.
    let mut segments = Vec::new();
    if !seq.has_ambig {
        segments.push((0, seq.len()));
    } else {
        let mut prev = 0;
        for (a, b) in gaps(&seq.bases) {
            segments.push((prev, a));
            prev = b;
        }
        segments.push((prev, seq.len()));
    }

    let kind = &code.kind;
    let codons = &seq.codons;
    // Reuse one `starts` buffer across short discarded ORFs to avoid hundreds
    // of thousands of small Vec allocations per genome.
    let mut starts: Vec<Start> = Vec::new();
    for (seg_begin, seg_end) in segments {
        for frame in 0..3 {
            let first = seg_begin + frame;
            let mut begin = first;
            let mut open_5p = true;
            starts.clear();
            let mut i = first;
            if !seq.has_ambig {
                while i + 3 <= seg_end {
                    match kind[codons[i] as usize & 63] {
                        CODON_STOP => {
                            let end = i + 3;
                            let max_len = if open_5p { end - begin } else { starts.first().map_or(0, |s| end - s.pos) };
                            if max_len >= min_len {
                                out.push(Orf { strand, begin, end, open_5p, open_3p: false, starts: std::mem::take(&mut starts) });
                            } else {
                                starts.clear();
                            }
                            begin = end;
                            open_5p = false;
                        }
                        CODON_ATG => starts.push(Start { pos: i, codon: StartCodon::Atg }),
                        CODON_GTG => starts.push(Start { pos: i, codon: StartCodon::Gtg }),
                        CODON_TTG => starts.push(Start { pos: i, codon: StartCodon::Ttg }),
                        _ => {}
                    }
                    i += 3;
                }
            } else {
                while i + 3 <= seg_end {
                    let c = codons[i];
                    if c != NO_CODON {
                        match kind[c as usize & 63] {
                            CODON_STOP => {
                                let end = i + 3;
                                let max_len = if open_5p { end - begin } else { starts.first().map_or(0, |s| end - s.pos) };
                                if max_len >= min_len {
                                    out.push(Orf { strand, begin, end, open_5p, open_3p: false, starts: std::mem::take(&mut starts) });
                                } else {
                                    starts.clear();
                                }
                                begin = end;
                                open_5p = false;
                            }
                            CODON_ATG => starts.push(Start { pos: i, codon: StartCodon::Atg }),
                            CODON_GTG => starts.push(Start { pos: i, codon: StartCodon::Gtg }),
                            CODON_TTG => starts.push(Start { pos: i, codon: StartCodon::Ttg }),
                            _ => {}
                        }
                    }
                    i += 3;
                }
            }
            // The frame runs into the edge (or gap) without a stop. `i` is the
            // first position without a full codon.
            if i > begin {
                let max_len = if open_5p { i - begin } else { starts.first().map_or(0, |s| i - s.pos) };
                if max_len >= min_len {
                    out.push(Orf { strand, begin, end: i, open_5p, open_3p: true, starts: std::mem::take(&mut starts) });
                } else {
                    starts.clear();
                }
            }
        }
    }
    out
}

/// Enumerate the ORFs of a contig on both strands. Reverse-strand ORFs are in
/// reverse-complement coordinates; use [`to_contig`] to map them.
pub fn orfs(seq: &[u8], code: &GeneticCode, min_len: usize) -> Vec<Orf> {
    let fwd = Encoded::new(seq);
    let rev = fwd.reverse_complement();
    orfs_encoded(&fwd, &rev, code, min_len)
}

/// As [`orfs`], given the contig and its reverse complement, encoded.
pub fn orfs_encoded(forward: &Encoded, reverse: &Encoded, code: &GeneticCode, min_len: usize) -> Vec<Orf> {
    let mut out = orfs_on_strand_encoded(forward, Strand::Forward, code, min_len);
    out.extend(orfs_on_strand_encoded(reverse, Strand::Reverse, code, min_len));
    out
}

/// Bases flanking each ORF to cover the upstream start window and distinguish
/// real gaps from short `N` runs (±2 bp for frame alignment).
const FLANK: usize = MIN_GAP + 2;
const _: () = assert!(FLANK >= crate::context::UP);

/// Unrolled length so every ORF of `code` appears whole with [`FLANK`] bp on
/// both sides. Set by the furthest next stop (3' forward, 5' reverse) from
/// `n + FLANK` across all frames.
pub(crate) fn unrolled_len(seq: &[u8], code: &GeneticCode) -> usize {
    let n = seq.len();
    // Frame codons repeat after one lap if `n` divides by 3, else three. A
    // frame without a stop by then has none.
    let laps = if n.is_multiple_of(3) { n } else { 3 * n };
    let base = |i: usize| seq[i % n];
    let forward_stop = |i: usize| code.is_stop_at(&[base(i), base(i + 1), base(i + 2)], 0);
    let reverse_stop = |i: usize| code.is_stop_at(&[base(i + 2), base(i + 1), base(i)].map(complement), 0);
    let reach = (0..3)
        .map(|frame| {
            let first = n + FLANK + frame;
            let codons = || (first..first + laps).step_by(3);
            let past = |stop: Option<usize>| stop.map_or(first + laps, |i| i + 3);
            past(codons().find(|&i| forward_stop(i))).max(past(codons().find(|&i| reverse_stop(i))))
        })
        .max()
        .expect("three frames");
    reach + FLANK
}

/// The first `len` bases read going round the circle `seq`.
pub(crate) fn unroll(seq: &[u8], len: usize) -> Vec<u8> {
    let mut out = seq.repeat(len / seq.len());
    out.extend_from_slice(&seq[..len % seq.len()]);
    out
}

/// Keep one whole copy per ORF (`FLANK` bp padding) by taking starts in
/// `[FLANK, n + FLANK)`. Trim the 5' end of ORFs longer than `n`.
pub(crate) fn keep_one_copy(orfs: &mut Vec<Orf>, n: usize, len: usize, min_len: usize) {
    orfs.retain_mut(|o| {
        let (left, right) = to_contig(o.strand, o.begin, o.end, len);
        if left < FLANK || left >= n + FLANK || right + FLANK > len {
            return false;
        }
        if o.end - o.begin > n {
            o.begin = o.end - n / 3 * 3;
            o.starts.retain(|s| s.pos >= o.begin);
        }
        o.max_len() >= min_len
    });
}

/// Like [`orfs`] on a circle, also returning the unrolled length for the ORF
/// coordinates.
pub(crate) fn orfs_on_circle(seq: &[u8], code: &GeneticCode, min_len: usize) -> (Vec<Orf>, usize) {
    let len = unrolled_len(seq, code);
    let mut out = orfs(&unroll(seq, len), code, min_len);
    keep_one_copy(&mut out, seq.len(), len, min_len);
    (out, len)
}

/// Enforce closed contig ends (Prodigal `-c`): drop 3'-open ORFs and disallow
/// 5'-partial edge starts while keeping internal starts that still meet
/// `min_len`.
pub fn close_ends(orfs: &mut Vec<Orf>, min_len: usize) {
    orfs.retain_mut(|o| {
        if o.open_3p {
            return false;
        }
        o.open_5p = false;
        o.max_len() >= min_len
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::StartCodon::*;

    fn t11() -> GeneticCode {
        GeneticCode::new(11).unwrap()
    }

    fn fwd(seq: &[u8], code: &GeneticCode) -> Vec<Orf> {
        orfs_on_strand(seq, Strand::Forward, code, 0)
    }

    fn frame0(orfs: &[Orf]) -> Vec<&Orf> {
        orfs.iter().filter(|o| o.begin % 3 == 0).collect()
    }

    #[test]
    fn one_closed_orf() {
        // frame 0: TAA | ATG AAA GTG TAG | CC
        let seq = b"TAAATGAAAGTGTAGCC";
        let o = fwd(seq, &t11());
        let f0 = frame0(&o);
        assert_eq!(f0.len(), 2);
        assert_eq!(f0[0], &Orf { strand: Strand::Forward, begin: 0, end: 3, open_5p: true, open_3p: false, starts: vec![] });
        assert_eq!(
            f0[1],
            &Orf {
                strand: Strand::Forward,
                begin: 3,
                end: 15,
                open_5p: false,
                open_3p: false,
                starts: vec![Start { pos: 3, codon: Atg }, Start { pos: 9, codon: Gtg }],
            }
        );
        assert_eq!(f0[1].max_len(), 12);
    }

    #[test]
    fn open_ends() {
        // frame 0: AAA TTG AAA TAA AAA AA -> open 5' ORF [0, 12), open 3' ORF [12, 15)
        let seq = b"AAATTGAAATAAAAAAA";
        let o = fwd(seq, &t11());
        let f0 = frame0(&o);
        assert_eq!(f0.len(), 2);
        assert!(f0[0].open_5p && !f0[0].open_3p);
        assert_eq!((f0[0].begin, f0[0].end), (0, 12));
        assert_eq!(f0[0].starts, vec![Start { pos: 3, codon: Ttg }]);
        assert_eq!(f0[0].max_len(), 12); // open at 5': runs off the edge
        assert!(!f0[1].open_5p && f0[1].open_3p);
        assert_eq!((f0[1].begin, f0[1].end), (12, 15));
        assert_eq!(f0[1].max_len(), 0); // no start, not open at 5'

        let mut closed = o.clone();
        close_ends(&mut closed, 9);
        let cf0 = frame0(&closed);
        assert_eq!(cf0.len(), 1);
        assert!(!cf0[0].open_5p && !cf0[0].open_3p);
        assert_eq!(cf0[0].max_len(), 9); // internal TTG at pos 3 still yields a 9 bp complete gene
    }

    #[test]
    fn table_4_reads_through_tga() {
        let seq = b"ATGTGAAAATAA";
        let o11 = fwd(seq, &t11());
        let o4 = fwd(seq, &GeneticCode::new(4).unwrap());
        assert_eq!(frame0(&o11).iter().map(|o| (o.begin, o.end)).collect::<Vec<_>>(), vec![(0, 6), (6, 12)]);
        assert_eq!(frame0(&o4).iter().map(|o| (o.begin, o.end)).collect::<Vec<_>>(), vec![(0, 12)]);
    }

    #[test]
    fn short_ambiguous_runs_are_read_through() {
        // An N codon is neither start nor stop; the ORF continues.
        let seq = b"ATGNNNTAA";
        let f0 = fwd(seq, &t11());
        let f0 = frame0(&f0);
        assert_eq!(f0.len(), 1);
        assert_eq!((f0[0].begin, f0[0].end, f0[0].open_3p), (0, 9, false));
    }

    #[test]
    fn long_ambiguous_runs_are_gaps() {
        let mut seq = b"ATGAAA".to_vec();
        seq.extend(std::iter::repeat_n(b'N', MIN_GAP));
        seq.extend(b"AAATAA");
        let o = fwd(&seq, &t11());
        let left: Vec<_> = o.iter().filter(|o| o.end <= 6).collect();
        let right: Vec<_> = o.iter().filter(|o| o.begin >= 6 + MIN_GAP).collect();
        assert_eq!(left.len() + right.len(), o.len(), "no ORF spans the gap");
        let l0 = left.iter().find(|o| o.begin == 0).unwrap();
        assert!(l0.open_5p && l0.open_3p && l0.end == 6);
        let r0 = right.iter().find(|o| o.begin == 6 + MIN_GAP).unwrap();
        assert!(r0.open_5p && !r0.open_3p && r0.end == seq.len());
    }

    #[test]
    fn reverse_strand_coordinates() {
        // Forward: CC + revcomp(ATG AAA TAA) = CC TTA TTT CAT; the gene is on
        // the reverse strand at contig [2, 11).
        let seq = b"CCTTATTTCAT";
        let code = t11();
        let all = orfs(seq, &code, 9);
        let rev: Vec<_> = all.iter().filter(|o| o.strand == Strand::Reverse && !o.starts.is_empty()).collect();
        assert_eq!(rev.len(), 1);
        let o = rev[0];
        assert_eq!(o.starts[0], Start { pos: 0, codon: Atg });
        assert_eq!((o.starts[0].pos, o.end), (0, 9));
        assert_eq!(to_contig(Strand::Reverse, o.starts[0].pos, o.end, seq.len()), (2, 11));
    }

    #[test]
    fn min_len_filter() {
        let seq = b"TAAATGAAATAAATGAAAAAAAAATAA";
        let code = t11();
        let all = fwd(seq, &code);
        let long = orfs_on_strand(seq, Strand::Forward, &code, 12);
        assert!(long.iter().all(|o| o.max_len() >= 12));
        assert!(long.iter().any(|o| o.begin == 12 && o.end == 27));
        assert!(all.len() > long.len());
    }

    /// Small deterministic generator, so the tests need no extra crates.
    fn random_seq(n: usize, state: &mut u64, with_n: bool) -> Vec<u8> {
        (0..n)
            .map(|_| {
                *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = (*state >> 33) as usize;
                if with_n && r.is_multiple_of(50) { b'N' } else { b"ACGT"[r % 4] }
            })
            .collect()
    }

    /// Check the ORFs of one strand against a direct reading of the sequence.
    fn check_invariants(seq: &[u8], orfs: &[Orf], code: &GeneticCode) {
        let n = seq.len();
        for o in orfs {
            assert!(o.begin <= o.end && o.end <= n);
            assert_eq!((o.end - o.begin) % 3, 0);
            if o.open_3p {
                assert!(o.end + 3 > n, "open 3' ORF must reach the edge (no gaps in these tests)");
            } else {
                assert!(code.is_stop_at(seq, o.end - 3));
            }
            if o.open_5p {
                assert!(o.begin < 3);
            } else {
                assert!(code.is_stop_at(seq, o.begin - 3));
            }
            let body_end = if o.open_3p { o.end } else { o.end - 3 };
            let mut expected = Vec::new();
            let mut i = o.begin;
            while i < body_end {
                assert!(!code.is_stop_at(seq, i), "stop inside ORF");
                if let Some(codon) = code.start_at(seq, i) {
                    expected.push(Start { pos: i, codon });
                }
                i += 3;
            }
            assert_eq!(o.starts, expected);
        }
        // Every in-frame stop closes exactly one ORF.
        let mut stops = 0;
        for i in 0..n.saturating_sub(2) {
            if code.is_stop_at(seq, i) {
                stops += 1;
                assert_eq!(orfs.iter().filter(|o| !o.open_3p && o.end == i + 3).count(), 1);
            }
        }
        assert_eq!(orfs.iter().filter(|o| !o.open_3p).count(), stops);
    }

    #[test]
    fn random_sequences_both_strands() {
        let mut state = 42;
        for table in [11, 4, 25] {
            let code = GeneticCode::new(table).unwrap();
            for len in [0, 1, 2, 3, 5, 100, 1001, 5000] {
                for with_n in [false, true] {
                    let seq = random_seq(len, &mut state, with_n);
                    let all = orfs(&seq, &code, 0);
                    let rc = reverse_complement(&seq);
                    let f: Vec<_> = all.iter().filter(|o| o.strand == Strand::Forward).cloned().collect();
                    let r: Vec<_> = all.iter().filter(|o| o.strand == Strand::Reverse).cloned().collect();
                    check_invariants(&seq, &f, &code);
                    check_invariants(&rc, &r, &code);
                    // Every in-frame codon position belongs to exactly one ORF.
                    for (s, os) in [(&seq[..], &f), (&rc[..], &r)] {
                        for frame in 0..3 {
                            let mut i = frame;
                            while i + 3 <= s.len() {
                                assert_eq!(os.iter().filter(|o| o.begin <= i && i < o.end && o.begin % 3 == frame).count(), 1);
                                i += 3;
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn reverse_complement_maps_back() {
        assert_eq!(reverse_complement(b"AACGTN"), b"NACGTT".to_vec());
        let seq = b"ATGCCCGGGTTTAAA";
        let rc = reverse_complement(seq);
        // A codon at [a, a + 3) on the reverse strand is the revcomp of the
        // contig at to_contig(..).
        for a in 0..seq.len() - 2 {
            let (l, r) = to_contig(Strand::Reverse, a, a + 3, seq.len());
            assert_eq!(reverse_complement(&seq[l..r]), rc[a..a + 3].to_vec());
        }
    }

    /// The ORFs of a circle, on it: strand, begin and starts modulo its length,
    /// length and open ends.
    fn on_circle(seq: &[u8], code: &GeneticCode, turned: usize) -> Vec<(bool, usize, usize, Vec<usize>, bool, bool)> {
        let n = seq.len();
        let (orfs, len) = orfs_on_circle(seq, code, 0);
        let mut out: Vec<_> = orfs
            .iter()
            .map(|o| {
                let (left, _) = to_contig(o.strand, o.begin, o.end, len);
                let starts = o.starts.iter().map(|s| o.end - s.pos).collect();
                (o.strand == Strand::Reverse, (left + turned) % n, o.end - o.begin, starts, o.open_5p, o.open_3p)
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    fn orfs_of_a_circle_do_not_depend_on_the_cut() {
        let mut state = 8;
        let mut around = 0;
        for table in [11, 4] {
            let code = GeneticCode::new(table).unwrap();
            for len in [3, 4, 5, 6, 29, 90, 100, 101, 1000, 5000] {
                for case in 0..12 {
                    let mut seq = random_seq(len, &mut state, case % 3 == 0);
                    if case % 4 == 1 {
                        // Few stops: ORFs that go round more than once.
                        seq.iter_mut().filter(|b| **b == b'T').for_each(|b| *b = b'C');
                        seq[len / 2] = b'T';
                    }
                    if case % 4 == 2 && len > 200 {
                        seq[20..20 + MIN_GAP].fill(b'N');
                    }
                    let all = on_circle(&seq, &code, 0);
                    // Every stop codon ends one ORF, as long as the circle at most.
                    let mut twice = seq.repeat(2);
                    twice.extend_from_slice(&seq);
                    let rc = reverse_complement(&twice);
                    let stops: usize = [&twice, &rc].iter().map(|s| (0..len).filter(|&i| code.is_stop_at(s, i)).count()).sum();
                    assert_eq!(all.iter().filter(|o| !o.5).count(), stops, "{len} bp");
                    assert!(all.iter().all(|o| o.2 <= len && o.3.iter().all(|&s| s <= o.2)));
                    around += all.iter().filter(|o| o.2 + 3 > len).count();
                    // Every way of cutting the gap, too.
                    let in_gap = if case % 4 == 2 && len > 200 { 20..20 + MIN_GAP } else { 0..0 };
                    for turn in [1, 2, len / 3, len - 1].into_iter().chain(in_gap) {
                        let turned = [&seq[turn..], &seq[..turn]].concat();
                        assert_eq!(on_circle(&turned, &code, turn), all, "{len} bp turned by {turn}");
                    }
                }
            }
        }
        assert!(around > 0, "no ORF goes all the way round");
        // Concrete origin-spanning ORF split mid-codon (GAAA TAA CC | TAA ATG AA), with min_len filtering.
        let (orfs, _) = orfs_on_circle(b"GAAATAACCTAAATGAA", &t11(), 9);
        let genes: Vec<_> = orfs.iter().filter(|o| o.strand == Strand::Forward && !o.starts.is_empty()).collect();
        assert_eq!(genes.len(), 1, "{orfs:?}");
        assert_eq!((genes[0].starts[0].pos % 17, genes[0].end - genes[0].starts[0].pos), (12, 12));
        assert!(!genes[0].open_5p && !genes[0].open_3p);
    }
}
