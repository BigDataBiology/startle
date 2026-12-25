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

/// Flags for the sequences of one input.
pub fn input_flags(contigs: &[Contig]) -> Vec<Flag> {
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
    let mut seen = HashSet::new();
    let repeated: Vec<&str> = contigs.iter().map(|c| c.id.as_str()).filter(|id| !seen.insert(*id)).collect();
    if let Some(id) = repeated.first() {
        flag(
            "duplicate_contig_ids",
            format!("{} contigs repeat the name of an earlier one, e.g. {id}: the output does not tell them apart", repeated.len()),
        );
    }
    let mut n_invalid = 0;
    let mut example = None;
    for c in contigs {
        let mut invalid = c.seq.iter().filter(|b| !is_dna_code(**b)).peekable();
        if let (None, Some(&&b)) = (example, invalid.peek()) {
            example = Some((b, &c.id));
        }
        n_invalid += invalid.count();
    }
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

/// Whether an upper-case character is an IUPAC code for DNA (ambiguous or not).
fn is_dna_code(b: u8) -> bool {
    b"ACGTNRYSWKMBDHV".contains(&b)
}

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
