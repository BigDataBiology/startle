use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use startle::baseline::{self, Gene, StartRule};
use startle::{StopSite, predict};

/// Gene-calling model.
#[derive(Clone, Copy, ValueEnum)]
enum Model {
    /// Baseline: for each ORF the most upstream start; ORFs >= 90 bp,
    /// overlaps resolved greedily by length.
    Longest,
    /// Baseline: as `longest`, but the most upstream ATG if there is one.
    Atg,
    /// Coding potential only (codon Markov-chain log-likelihood ratio,
    /// self-trained):
    /// the non-overlapping set of genes with the best total score.
    Coding,
    /// As `coding`, plus start-codon (ATG/GTG/TTG) weights learned per
    /// genome.
    CodingStart,
    /// As `coding-start`, plus learned weights for the bases around the start
    /// codon (30 bp upstream, 15 bp downstream).
    CodingStartContext,
    /// As `coding-start-context`, but the upstream bases are scored by a
    /// mixture of two learned classes (e.g. genes with and without a
    /// Shine-Dalgarno site).
    CodingStartContextMix,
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
    /// Most rounds of self-training (`coding` models only): it stops earlier
    /// if a round predicts the same genes as the one before.
    #[arg(long, default_value_t = predict::DEFAULT_MAX_ROUNDS as u32,
          value_parser = clap::value_parser!(u32).range(1..))]
    max_rounds: u32,
    /// Print what each self-training round did to stderr (`coding` models
    /// only): its start-codon weights, the genes it predicted and how many
    /// are new, their start codons, and how far their starts are downstream
    /// of their ORF's most upstream start.
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let code = startle::GeneticCode::new(args.table)?;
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
    // Per contig: the stops given (oracle mode), the genes and the stops that
    // give none.
    let given: Option<Vec<Vec<StopSite>>> =
        stops.as_mut().map(|s| contigs.iter().map(|c| s.remove(&c.id).unwrap_or_default()).collect());
    let seqs: Vec<&[u8]> = contigs.iter().map(|c| c.seq.as_slice()).collect();
    let (genes, missing): (Vec<Vec<Gene>>, Vec<Vec<StopSite>>) = match (args.model, &given) {
        (Model::Coding | Model::CodingStart | Model::CodingStartContext | Model::CodingStartContextMix, _) => {
            let features = predict::Features {
                start_prior: !matches!(args.model, Model::Coding),
                context: matches!(args.model, Model::CodingStartContext | Model::CodingStartContextMix),
                context_mix: matches!(args.model, Model::CodingStartContextMix),
            };
            let max_rounds = args.max_rounds as usize;
            let (prediction, missing) = match &given {
                None => (predict::predict(&seqs, &code, features, max_rounds), vec![]),
                Some(given) => predict::predict_at_stops(&seqs, &code, given, features, max_rounds),
            };
            if args.verbose {
                for (i, r) in prediction.rounds.iter().enumerate() {
                    eprintln!("startle: {}", describe_round(i + 1, r));
                }
            }
            (prediction.genes.into_iter().map(unscored).collect(), missing)
        }
        (Model::Longest | Model::Atg, _) => {
            let rule = if matches!(args.model, Model::Longest) { StartRule::Longest } else { StartRule::Atg };
            match &given {
                None => (seqs.iter().map(|s| baseline::predict(s, &code, rule)).collect(), vec![]),
                Some(given) => {
                    seqs.iter().zip(given).map(|(s, g)| baseline::predict_at_stops(s, &code, rule, g)).unzip()
                }
            }
        }
    };
    let mut unmatched = 0;
    for (i, c) in contigs.iter().enumerate() {
        if let Some(s) = missing.get(i).and_then(|m| m.first()) {
            eprintln!(
                "startle: warning: {} stop(s) on {} give no gene (no stop codon there in table {}, \
                 or no start codon upstream), e.g. {} {}",
                missing[i].len(),
                c.id,
                args.table,
                s.strand.as_str(),
                s.pos
            );
            unmatched += missing[i].len();
        }
        startle::write_gff_genes(&mut out, &c.id, &genes[i])?;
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

/// One line of `--verbose` output.
fn describe_round(i: usize, r: &predict::Round) -> String {
    let [a, g, t] = r.start_weights;
    let [na, ng, nt] = r.start_codons;
    let per_gene = |x: usize| if r.n_with_start() == 0 { 0.0 } else { x as f64 / r.n_with_start() as f64 };
    format!(
        "round {i}: start weights ATG {a:+.3} GTG {g:+.3} TTG {t:+.3}; {} genes, {} new; \
         starts ATG {na} GTG {ng} TTG {nt}; per gene, {:.2} upstream starts skipped, {:.1} bp trimmed",
        r.genes,
        r.new,
        per_gene(r.upstream_starts),
        per_gene(r.trimmed_bp)
    ) + &if r.context_classes.is_empty() {
        String::new()
    } else {
        let shares: Vec<String> = r.context_classes.iter().map(|s| format!("{s:.2}")).collect();
        format!("; upstream classes {}", shares.join(" / "))
    }
}

fn unscored(genes: Vec<predict::Scored>) -> Vec<Gene> {
    genes.into_iter().map(|s| s.gene).collect()
}
