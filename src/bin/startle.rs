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
    /// Oracle-stop mode: file of known stops (not used yet).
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
    let contigs = startle::read_fasta(&args.input)?;
    let file = File::create(&args.output)
        .with_context(|| format!("cannot create {}", args.output.display()))?;
    let mut out = BufWriter::new(file);
    startle::write_gff_header(&mut out, &contigs)?;
    for c in &contigs {
        let genes = baseline::predict(&c.seq, &code, rule);
        startle::write_gff_genes(&mut out, &c.id, &genes)?;
    }
    out.flush()?;
    Ok(())
}
