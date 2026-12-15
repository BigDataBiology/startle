use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use startle::baseline::{self, StartRule};

/// Gene-calling model.
#[derive(Clone, Copy, ValueEnum)]
enum Model {
    /// Baseline: for each ORF the most upstream start; ORFs >= 90 bp,
    /// overlaps resolved greedily by length.
    Longest,
    /// Baseline: as `longest`, but the most upstream ATG if there is one.
    Atg,
}

/// Predict protein-coding genes in a microbial genome.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Input FASTA (optionally gzipped); one genome, possibly several contigs.
    #[arg(short, long)]
    input: PathBuf,
    /// Output GFF3 path.
    #[arg(short, long)]
    output: PathBuf,
    /// Translation table.
    #[arg(short = 'g', long, default_value_t = 11)]
    table: u8,
    /// Gene-calling model.
    #[arg(long, value_enum, default_value_t = Model::Longest)]
    model: Model,
    /// Oracle-stop mode: predict one gene for each stop in this file, choosing
    /// only its start (no length limit, no overlap resolution). Tab-separated:
    /// sequence ID, strand (+/-), 1-based coordinate of the stop codon's last
    /// base on its strand (GFF end on +, GFF start on -).
    #[arg(long)]
    stops: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let code = startle::GeneticCode::new(args.table)?;
    let rule = match args.model {
        Model::Longest => StartRule::Longest,
        Model::Atg => StartRule::Atg,
    };
    let mut stops = match &args.stops {
        Some(p) => {
            let f = File::open(p).with_context(|| format!("cannot open {}", p.display()))?;
            Some(startle::read_stops(f).with_context(|| format!("invalid stop list {}", p.display()))?)
        }
        None => None,
    };
    let contigs = startle::read_fasta(&args.input)?;
    let file = File::create(&args.output)
        .with_context(|| format!("cannot create {}", args.output.display()))?;
    let mut out = BufWriter::new(file);
    startle::write_gff_header(&mut out, &contigs)?;
    let mut unmatched = 0;
    for c in &contigs {
        let genes = match &mut stops {
            None => baseline::predict(&c.seq, &code, rule),
            Some(stops) => {
                let given = stops.remove(&c.id).unwrap_or_default();
                let (genes, missing) = baseline::predict_at_stops(&c.seq, &code, rule, &given);
                if let Some(s) = missing.first() {
                    eprintln!(
                        "startle: warning: {} stop(s) on {} give no gene (no stop codon there in table {}, \
                         or no start codon upstream), e.g. {} {}",
                        missing.len(),
                        c.id,
                        args.table,
                        s.strand.as_str(),
                        s.pos
                    );
                    unmatched += missing.len();
                }
                genes
            }
        };
        startle::write_gff_genes(&mut out, &c.id, &genes)?;
    }
    out.flush()?;
    if let Some(stops) = &stops {
        let mut ids: Vec<_> = stops.keys().collect();
        ids.sort();
        for id in ids {
            eprintln!("startle: warning: {} stop(s) on {id}, which is not in the input", stops[id].len());
            unmatched += stops[id].len();
        }
        if unmatched > 0 {
            eprintln!("startle: warning: {unmatched} stop(s) in total give no gene");
        }
    }
    Ok(())
}
