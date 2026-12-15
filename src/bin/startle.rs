use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;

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
    /// Oracle-stop mode: file of known stops (not used yet).
    #[arg(long)]
    stops: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _code = startle::GeneticCode::new(args.table)?;
    let contigs = startle::read_fasta(&args.input)?;
    let file = File::create(&args.output)
        .with_context(|| format!("cannot create {}", args.output.display()))?;
    let mut out = BufWriter::new(file);
    startle::write_gff_header(&mut out, &contigs)?;
    out.flush()?;
    Ok(())
}
