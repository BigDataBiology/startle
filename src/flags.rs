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
    fn messages_count_and_give_the_first_example() {
        let contigs = [("p", "MKLV*"), ("q", "ACE")].map(|(id, s)| Contig { id: id.into(), seq: s.into() });
        let msg = &input_flags(&contigs)[0].1;
        assert!(msg.starts_with("3 characters are not DNA codes, e.g. \"L\" in p"), "{msg}");
    }
}
