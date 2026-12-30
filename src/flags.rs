//! Flags: what is unusual about an input, each with a name (for scripts) and a
//! message. An odd input is flagged, not an error, so that in a large run it
//! neither stops the others nor goes unnoticed. Here, those that can be told
//! from the sequences alone; the command line adds those from the gene calls.

use std::collections::HashSet;

use crate::Contig;

pub type Flag = (String, String);

/// Flags that are notes, not warnings: common in ordinary genomes, and startle
/// already deals with them. `--warnings-are-errors` ignores them.
const NOTES: &[&str] = &["heterogeneous_contigs"];

/// Whether a flag is only a note, not a warning.
pub fn is_note(flag: &Flag) -> bool {
    NOTES.contains(&flag.0.as_str())
}

/// Short background description of a flag or note name (for reports and docs).
pub fn describe(name: &str) -> Option<&'static str> {
    Some(match name {
        "no_sequence" => "Input contains no nucleotide bases (empty file or headers without sequence).",
        "empty_contigs" => "One or more contigs have a header but zero bases (file may be incomplete or truncated).",
        "duplicate_contig_ids" => "Multiple contigs share the same identifier, so output records cannot be distinguished by contig ID alone.",
        "invalid_bases" => "Characters outside IUPAC DNA codes (ACGTNRYSWKMBDHV) were found (e.g. protein or RNA sequence).",
        "no_genes" => "Sequence was present, but no protein-coding genes were called.",
        "weak_coding_model" => "Leave-one-gene-out coding log-likelihood ratio <= 0: too little sequence to self-train (typically < 30-50 kb) or not a microbial genome; calls are unreliable (consider --meta for short contigs).",
        "not_one_genome" => "Over half of the bases do not match the single self-trained genome model (likely a metagenome or heavily mixed assembly; consider --meta).",
        "mixed_code" => "Automatic translation-table selection (-g 11,4) found evidence that different contigs use different genetic codes; genes were called with the majority-base table.",
        "heterogeneous_contigs" => "Some contigs diverge from the bulk genome model (commonly plasmids or MAG contamination); the bulk model is refitted without them and divergent contigs are adapted via Empirical Bayes unless --no-contig-adapt is set.",
        "repeated_ends" => "With --circular, one or more sequences repeat their starting bases at the end, as assemblers often leave them. Remove one copy or genes across the origin will be wrong.",
        "read_error" => "Input file could not be opened, decompressed, or parsed as FASTA; skipped without stopping the batch.",
        "predict_error" => "Gene prediction failed on this input; skipped without stopping the batch.",
        _ => return None,
    })
}

/// Flags for the sequences of one input.
pub fn input_flags(contigs: &[Contig]) -> Vec<Flag> {
    input_flags_threads(contigs, 1)
}

/// As [`input_flags`], parallelising the per-base DNA code scan across
/// `threads` workers while preserving the exact first-example diagnostic.
pub fn input_flags_threads(contigs: &[Contig], threads: usize) -> Vec<Flag> {
    let mut flags = Vec::new();
    let mut flag = |name: &str, msg: String| flags.push((name.to_string(), msg));
    if contigs.iter().all(|c| c.seq.is_empty()) {
        flag("no_sequence", "the input has no sequence".to_string());
        return flags;
    }
    let empty: Vec<&str> = contigs.iter().filter(|c| c.seq.is_empty()).map(|c| c.id.as_str()).collect();
    if let Some(id) = empty.first() {
        flag(
            "empty_contigs",
            format!("{} of {} contigs have no sequence, e.g. {id}: the file may be incomplete", empty.len(), contigs.len()),
        );
    }
    let mut seen = HashSet::with_capacity(contigs.len());
    let repeated: Vec<&str> = contigs.iter().map(|c| c.id.as_str()).filter(|id| !seen.insert(*id)).collect();
    if let Some(id) = repeated.first() {
        flag(
            "duplicate_contig_ids",
            format!("{} contigs repeat the name of an earlier one, e.g. {id}: the output does not tell them apart", repeated.len()),
        );
    }
    let scan_slice = |slice: &[Contig]| -> (usize, Option<(u8, usize)>) {
        let mut n_invalid = 0usize;
        let mut first: Option<(u8, usize)> = None;
        for (idx, c) in slice.iter().enumerate() {
            let mut bad = 0usize;
            for &b in &c.seq {
                bad += usize::from(!IS_DNA_CODE[b as usize]);
            }
            if bad > 0 {
                if first.is_none()
                    && let Some(&b) = c.seq.iter().find(|&&b| !IS_DNA_CODE[b as usize])
                {
                    first = Some((b, idx));
                }
                n_invalid += bad;
            }
        }
        (n_invalid, first)
    };
    let (n_invalid, example) = if threads <= 1 || contigs.len() <= 1 {
        let (n, first) = scan_slice(contigs);
        (n, first.map(|(b, idx)| (b, &contigs[idx].id)))
    } else {
        let n_chunks = (threads * 4).min(contigs.len());
        let chunk_size = contigs.len().div_ceil(n_chunks);
        let n_chunks = contigs.len().div_ceil(chunk_size);
        let parts = crate::parallel::map_indexed(n_chunks, threads, |ci| {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(contigs.len());
            let (n, first) = scan_slice(&contigs[start..end]);
            (n, first.map(|(b, rel)| (b, start + rel)))
        });
        let mut total = 0usize;
        let mut first = None;
        for (n, f) in parts {
            total += n;
            if first.is_none() {
                first = f;
            }
        }
        (total, first.map(|(b, idx)| (b, &contigs[idx].id)))
    };
    if let Some((b, id)) = example {
        flag(
            "invalid_bases",
            format!(
                "{n_invalid} characters are not DNA codes, e.g. {:?} in {id}: startle needs DNA, not protein or RNA",
                char::from(b).to_string()
            ),
        );
    }
    flags
}

/// Minimum end-repeat length reported by [`circle_flags`]. Shorter than
/// assembler k-mers, rare by chance (1 in 4^20).
const MIN_REPEATED_ENDS: usize = 20;

/// Flags for sequences given as circular.
#[must_use]
pub fn circle_flags(contigs: &[Contig]) -> Vec<Flag> {
    circle_flags_threads(contigs, 1)
}

/// As [`circle_flags`], scanning contigs in parallel when `threads > 1`.
#[must_use]
pub fn circle_flags_threads(contigs: &[Contig], threads: usize) -> Vec<Flag> {
    let repeats: Vec<(&str, usize)> = if threads <= 1 || contigs.len() <= 1 {
        contigs.iter().filter_map(|c| repeated_ends(&c.seq).map(|len| (c.id.as_str(), len))).collect()
    } else {
        let weights: Vec<usize> = contigs.iter().map(|c| c.seq.len()).collect();
        let hits = crate::parallel::map_weighted(&weights, threads, |i| repeated_ends(&contigs[i].seq));
        contigs.iter().zip(hits).filter_map(|(c, len)| len.map(|l| (c.id.as_str(), l))).collect()
    };
    let Some((id, len)) = repeats.first() else { return Vec::new() };
    vec![(
        "repeated_ends".to_string(),
        format!(
            "{} of {} circular sequences repeat their starting bases at the end, e.g. {id} ({len} bp). Remove one copy or \
             genes across the origin will be wrong",
            repeats.len(),
            contigs.len()
        ),
    )]
}

/// The length of the longest repeat, of up to half of `seq`, that it both starts
/// and ends with, if it has at least [`MIN_REPEATED_ENDS`] known bases.
fn repeated_ends(seq: &[u8]) -> Option<usize> {
    let n = seq.len();
    let half = n / 2;
    // Any repeat of length L <= half starts with the shortest prefix of
    // MIN_REPEATED_ENDS known bases. Search the second half without allocating,
    // falling back to KMP on repetitive input.
    let mut known = 0usize;
    let mut min_len = 0usize;
    for (i, &b) in seq[..half].iter().enumerate() {
        if matches!(b, b'A' | b'C' | b'G' | b'T') {
            known += 1;
            if known == MIN_REPEATED_ENDS {
                min_len = i + 1;
                break;
            }
        }
    }
    if min_len == 0 {
        return None;
    }
    let needle = &seq[..min_len];
    let head = needle.first_chunk::<8>()?;
    let start = n - half;
    let last_pos = n - min_len;
    let mut misses = 0usize;
    let mut pos = start;
    while pos <= last_pos {
        if seq[pos..].first_chunk::<8>() == Some(head) && &seq[pos..pos + min_len] == needle {
            let len = n - pos;
            if seq[pos + min_len..] == seq[min_len..len] {
                return Some(len);
            }
            misses += 1;
            if misses >= 4 {
                return repeated_ends_kmp(seq);
            }
        }
        pos += 1;
    }
    None
}

/// Linear-time Knuth-Morris-Pratt fallback for [`repeated_ends`] on highly
/// repetitive inputs where prefix matches fail full-suffix verification.
fn repeated_ends_kmp(seq: &[u8]) -> Option<usize> {
    // We skip sequences over 4 Gb because no circle is that long and the table is large.
    let index = |len: usize| u32::try_from(len).ok();
    index(seq.len())?;
    // `border[i]` is the length of the longest proper prefix of `seq[..=i]`
    // that is also its suffix.
    let mut border = vec![0u32; seq.len()];
    let mut len = 0;
    for i in 1..seq.len() {
        while len > 0 && seq[i] != seq[len] {
            len = border[len - 1] as usize;
        }
        len += usize::from(seq[i] == seq[len]);
        border[i] = index(len)?;
    }
    while 2 * len > seq.len() {
        len = border[len - 1] as usize;
    }
    let known = seq[..len].iter().filter(|b| b"ACGT".contains(b)).count();
    (known >= MIN_REPEATED_ENDS).then_some(len)
}

/// Lookup table for upper-case IUPAC DNA codes (`ACGTNRYSWKMBDHV`).
const IS_DNA_CODE: [bool; 256] = {
    let mut t = [false; 256];
    let codes = b"ACGTNRYSWKMBDHV";
    let mut i = 0;
    while i < codes.len() {
        t[codes[i] as usize] = true;
        i += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    fn names(contigs: &[(&str, &str)]) -> Vec<String> {
        let contigs: Vec<Contig> =
            contigs.iter().map(|(id, s)| Contig { id: id.to_string(), seq: s.as_bytes().to_vec() }).collect();
        input_flags(&contigs).into_iter().map(|f| f.0).collect()
    }

    #[test]
    fn flags_of_odd_inputs() {
        assert!(names(&[("a", "ACGTNRYSWKMBDHV"), ("b", "A")]).is_empty());
        assert_eq!(names(&[]), ["no_sequence"]);
        assert_eq!(names(&[("a", ""), ("a", "")]), ["no_sequence"]);
        assert_eq!(names(&[("a", "ACGT"), ("b", "")]), ["empty_contigs"]);
        assert_eq!(names(&[("a", "ACGT"), ("b", "C"), ("a", "GG")]), ["duplicate_contig_ids"]);
        assert_eq!(names(&[("a", "ACGU")]), ["invalid_bases"]);
        assert_eq!(names(&[("a", "MKLV"), ("a", ""), ("b", "AC-T")]), ["empty_contigs", "duplicate_contig_ids", "invalid_bases"]);
    }

    #[test]
    fn repeated_ends_of_circles() {
        let repeat = "ACGTTGCAAGGCTTAACCGTATCG";
        let middle = "GATTACAGATTACACCCGGGTTTAAACATTAG";
        let flags = |seq: String| circle_flags(&[Contig { id: "p".into(), seq: seq.into_bytes() }]);
        assert!(flags(format!("{repeat}{middle}")).is_empty());
        assert!(flags(format!("{repeat}{middle}{}", &repeat[..19])).is_empty());
        let found = flags(format!("{repeat}{middle}{repeat}"));
        assert_eq!(found[0].0, "repeated_ends");
        assert!(found[0].1.contains("1 of 1") && found[0].1.contains("p (24 bp)"), "{}", found[0].1);
        // Also with an unknown base in it; half of a repeat of the whole.
        let odd = format!("ACGTNRTT{repeat}");
        assert!(flags(format!("{odd}{middle}{odd}"))[0].1.contains("p (32 bp)"));
        assert!(flags("A".repeat(101))[0].1.contains("p (50 bp)"));
        // Not gaps, nor sequences too short to tell.
        assert!(flags("N".repeat(100)).is_empty());
        assert!(flags("ACGT".into()).is_empty() && flags(String::new()).is_empty());
        // Repetitive inputs that trigger the KMP fallback (4+ prefix misses).
        let kmp_match = format!("{}C{}G{}", "A".repeat(25), "A".repeat(60), "A".repeat(25));
        assert!(flags(kmp_match)[0].1.contains("p (25 bp)"));
        let kmp_miss = format!("{}C{}G{}", "A".repeat(25), "A".repeat(60), "A".repeat(19));
        assert!(flags(kmp_miss).is_empty());
    }

    #[test]
    fn messages_count_and_give_the_first_example() {
        let contigs = [("p", "MKLV*"), ("q", "ACE")].map(|(id, s)| Contig { id: id.into(), seq: s.into() });
        let msg = &input_flags(&contigs)[0].1;
        assert!(msg.starts_with("3 characters are not DNA codes, e.g. \"L\" in p"), "{msg}");
    }
}
