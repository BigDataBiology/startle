//! What each fuzz target does with its input: any bytes must give a result or
//! an error, never a panic, and results must be well formed.
//!
//! `tests/fuzz_seeds.rs` includes this file and runs it on `fuzz/seeds/`, so
//! it may use only startle's public interface and its dependencies.

use std::io::{Read, Write};
use std::sync::LazyLock;

use startle::compress::{self, Format};
use startle::predict::{self, BankOptions, Scored};
use startle::{Contig, Topology, TrainedBank, TrainedModel};

/// The hexamer counts of the seed model, for [`HEXAMERS`].
const HEXAMER_COUNTS: &str = include_str!("hexamers.txt");
/// Stands for the two tables of hexamer counts in models and banks: written
/// out, they are most of the file, and mutations would hit little else.
const HEXAMERS: &str = "@hexamers";

/// Longest output read from a compressed input (a few bytes can expand to
/// gigabytes).
const MAX_DECOMPRESSED: u64 = 1 << 20;
/// Longest total sequence to predict genes in, to keep runs fast.
const MAX_BASES: usize = 20_000;

static MODEL: LazyLock<TrainedModel> = LazyLock::new(|| {
    let text = expand(include_bytes!("../seeds/model/trained"));
    TrainedModel::from_reader(text.as_slice()).expect("the seed model is valid")
});
static CONTIGS: LazyLock<Vec<Contig>> = LazyLock::new(|| {
    startle::read_fasta_from(&include_bytes!("../seeds/fasta/genes")[..], "seed").expect("the seed FASTA is valid")
});

/// Write out [`HEXAMERS`].
fn expand(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for line in data.split_inclusive(|&b| b == b'\n') {
        out.extend_from_slice(if line.trim_ascii() == HEXAMERS.as_bytes() { HEXAMER_COUNTS.as_bytes() } else { line });
    }
    out
}

fn seqs(contigs: &[Contig]) -> Vec<&[u8]> {
    contigs.iter().map(|c| c.seq.as_slice()).collect()
}

fn check_genes(contigs: &[Contig], genes: &[Vec<Scored>]) {
    assert_eq!(contigs.len(), genes.len());
    for (c, gs) in contigs.iter().zip(genes) {
        for g in gs {
            assert!(g.gene.left < g.gene.right && g.gene.right <= c.seq.len(), "{g:?} on {} bp", c.seq.len());
            assert!(g.score.is_finite(), "{g:?}");
        }
    }
}

/// Decompress the input, whatever its format.
pub fn decompress(data: &[u8]) {
    if let Ok(r) = compress::reader(data) {
        let _ = r.take(MAX_DECOMPRESSED).read_to_end(&mut Vec::new());
    }
}

/// Compress and decompress the input in each format. (Apart from
/// [`decompress`], which runs far faster.)
pub fn roundtrip(data: &[u8]) {
    for format in [Format::Gzip, Format::Bzip2, Format::Xz, Format::Zstd] {
        let mut w = compress::Writer::new(Vec::new(), Some(format)).unwrap();
        w.write_all(data).unwrap();
        let z = w.finish().unwrap();
        let mut back = Vec::new();
        compress::reader(z.as_slice()).unwrap().read_to_end(&mut back).unwrap();
        assert!(back == data, "{format:?} does not give back its input");
    }
}

/// Read the input as FASTA (uncompressed: see [`decompress`]) and predict its
/// genes, which must not depend on how the sequences are broken into lines.
pub fn fasta(data: &[u8]) {
    if Format::from_magic(data).is_some() {
        return;
    }
    let Ok(contigs) = startle::read_fasta_from(data, "input") else { return };
    if contigs.iter().map(|c| c.seq.len()).sum::<usize>() > MAX_BASES {
        return;
    }
    let genes = predict::predict_with_model(&seqs(&contigs), &MODEL).unwrap().genes;
    check_genes(&contigs, &genes);
    let genes = predict::predict_with_model_options(&seqs(&contigs), &MODEL, false, Topology::Circular, 1).unwrap().genes;
    for (c, g) in contigs.iter().zip(&genes).flat_map(|(c, gs)| gs.iter().map(move |g| (c, g))) {
        assert!(g.gene.left < c.seq.len() && (1..=c.seq.len()).contains(&g.gene.len()), "{g:?} on {} bp", c.seq.len());
    }

    let mut wrapped = Vec::new();
    for c in &contigs {
        wrapped.extend_from_slice(format!(">{}\r\n", c.id).as_bytes());
        for line in c.seq.chunks(7) {
            wrapped.extend_from_slice(line);
            wrapped.extend_from_slice(b"\r\n");
        }
    }
    // Sequences with bytes that mean something in FASTA do not survive this.
    let plain = |b: &u8| b.is_ascii_graphic() && *b != b'>' && *b != b'@';
    if contigs.iter().all(|c| !c.seq.is_empty() && c.seq.iter().all(plain)) {
        let again = startle::read_fasta_from(wrapped.as_slice(), "wrapped").unwrap();
        assert!(seqs(&contigs) == seqs(&again), "sequences depend on line breaks");
    }
}

/// Read the input as a model, predict with it, and write and read it again.
pub fn model(data: &[u8]) {
    let Ok(model) = TrainedModel::from_reader(expand(data).as_slice()) else { return };
    let genes = predict::predict_with_model(&seqs(&CONTIGS), &model).unwrap().genes;
    check_genes(&CONTIGS, &genes);
    // As `startle bank build` does; an error if tables or features differ.
    let _ = TrainedModel::pool(&[MODEL.clone(), model.clone()]);

    let mut first = Vec::new();
    model.to_writer(&mut first).unwrap();
    let mut second = Vec::new();
    TrainedModel::from_reader(first.as_slice()).unwrap().to_writer(&mut second).unwrap();
    assert!(first == second, "the model changes when written and read");
}

/// Read the input as a bank and predict with it.
pub fn bank(data: &[u8]) {
    if Format::from_magic(data).is_some() {
        return;
    }
    let Ok(bank) = TrainedBank::from_bytes(&expand(data)) else { return };
    if let Ok((genes, _)) = predict::predict_with_bank(&seqs(&CONTIGS), &bank, BankOptions::meta_default()) {
        check_genes(&CONTIGS, &genes);
    }
}

/// Read the input as a stop list and predict a gene for each stop.
pub fn stops(data: &[u8]) {
    let Ok(mut stops) = startle::read_stops(data) else { return };
    let given: Vec<_> = CONTIGS.iter().map(|c| stops.remove(&c.id).unwrap_or_default()).collect();
    let (prediction, _) = predict::predict_at_stops_with_model(&seqs(&CONTIGS), &given, &MODEL, Topology::Linear).unwrap();
    check_genes(&CONTIGS, &prediction.genes);
}
