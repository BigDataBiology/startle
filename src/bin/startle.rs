use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use startle::baseline::{self, Gene, StartRule};
use startle::{GeneticCode, StopSite, predict};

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
    /// As `coding-start-context-mix`, plus a learned gene length
    /// distribution (log-normal): short genes are less likely.
    CodingStartContextMixLength,
    /// As `coding-start-context-mix-length`, plus learned interactions
    /// between consecutive genes (β: overlap, spacing and strand, by
    /// distance and arrangement).
    CodingStartContextMixLengthBeta,
    /// As `coding-start-context-mix-length-beta`, but the coding chain is
    /// trained in every round on the seed's long ORFs as well as on the
    /// call, so that atypical genes are not trained away.
    CodingStartContextMixLengthBetaSeed,
    /// As `coding-start-context-mix-length-beta-seed`, but overlaps between
    /// genes are not limited to 60 bp after the first round: β scores each
    /// by a learned distribution of overlap lengths.
    CodingStartContextMixLengthBetaSeedOverlap,
    /// As `coding-start-context-mix-length-beta-seed-overlap`, with uncentred
    /// semi-Markov generative accounting (uncentred start, stop, context and
    /// length LLRs plus a learned intergenic initiation prior).
    CodingStartContextMixLengthBetaSeedOverlapGen,
    /// As `coding-start-context-mix-length-beta-seed-overlap-gen`, plus a
    /// local-dinucleotide stop-free atypical coding class with self-trained
    /// mixture share.
    CodingStartContextMixLengthBetaSeedOverlapGenStopfree,
}

/// The `-g` argument: one table, or the tables to choose between, the
/// first preferred (for now only `11,4`).
#[derive(Clone, Copy)]
enum Table {
    Fixed(u8),
    Choose11Or4,
}

fn parse_table(s: &str) -> Result<Table, String> {
    match s {
        "11,4" => return Ok(Table::Choose11Or4),
        "auto" => return Err("`-g auto` is now `-g 11,4` (the tables it chooses between)".into()),
        _ => {}
    }
    let id: u8 = s.parse().map_err(|_| format!("expected a table number or `11,4`, not {s:?}"))?;
    startle::GeneticCode::new(id).map_err(|e| e.to_string())?;
    Ok(Table::Fixed(id))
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
    /// Translation table (4, 11 or 25), or `11,4` to choose: call genes under
    /// table 11, and under table 4 only if coding continues past the call's
    /// TGA stops more often than past its TAA/TAG stops (by a Bayes factor);
    /// the choice and its evidence are written as a comment in the GFF, and
    /// a genome that reads TGA through on only part of its contigs is
    /// flagged (`mixed_code`; genes called with the majority's table). Table
    /// 25 has the same genes as 4 (it differs only in TGA's amino acid).
    #[arg(short = 'g', long, default_value = "11", value_parser = parse_table)]
    table: Table,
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
    /// Save the trained model (sufficient statistics) to this file (`coding`
    /// models only).
    #[arg(long)]
    save_model: Option<PathBuf>,
    /// Predict using a pre-trained model file (skips self-training; uses the
    /// model's own translation table and feature flags).
    #[arg(long)]
    load_model: Option<PathBuf>,
    /// Metagenomic mode: enable default metagenomic bank settings (GC
    /// pre-filtering window 0.12 and Empirical Bayes MAP-EM adaptation) on the
    /// bank given by `--load-bank` or the `STARTLE_BANK` environment variable.
    #[arg(long)]
    meta: bool,
    /// Metagenomic model bank file (plain or gzipped `startle-bank v1`),
    /// selecting the best model per contig by joint log-likelihood.
    #[arg(long)]
    load_bank: Option<PathBuf>,
    /// With `--meta` or `--load-bank`: evaluate only bank models within this
    /// GC distance of each contig (always keeping the closest model per
    /// translation table).
    #[arg(long)]
    bank_gc_window: Option<f64>,
    /// With `--meta` or `--load-bank`: override MAP-EM prior strength in
    /// effective genes (`0` disables adaptation; omitted under `--meta` uses
    /// each bank model's data-driven Empirical Bayes prior).
    #[arg(long)]
    adapt_prior: Option<f64>,
    /// In genomics mode on multi-contig inputs: disable per-contig
    /// heterogeneity detection, host refitting, and James-Stein Empirical Bayes
    /// adaptation on discordant contigs (use a single pooled model for all
    /// contigs).
    #[arg(long)]
    no_contig_adapt: bool,
    /// In genomics mode on multi-contig inputs: write per-contig fit and
    /// heterogeneity diagnostics (Bayes factors, posterior discordance
    /// probability) to this TSV file.
    #[arg(long)]
    contig_stats: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let bank_mode = args.meta || args.load_bank.is_some();
    if [args.save_model.is_some(), args.load_model.is_some(), bank_mode].into_iter().filter(|&x| x).count() > 1 {
        bail!("--save-model, --load-model and --meta/--load-bank cannot be combined");
    }
    if (args.load_model.is_some() || bank_mode) && matches!(args.table, Table::Choose11Or4) {
        bail!("-g 11,4 cannot be combined with --meta, --load-model or --load-bank");
    }
    if bank_mode && args.stops.is_some() {
        bail!("--meta and --load-bank cannot be combined with --stops");
    }
    if matches!(args.table, Table::Choose11Or4) && args.stops.is_some() {
        bail!("-g 11,4 cannot be combined with --stops: give the translation table");
    }
    if args.contig_stats.is_some() && (bank_mode || args.load_model.is_some() || args.stops.is_some()) {
        bail!("--contig-stats is only supported in genomics self-training mode");
    }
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
    let (table, Calls { genes, missing, rounds, model, heterogeneity }) = if bank_mode {
        let bank_path = match &args.load_bank {
            Some(p) => p.clone(),
            None => std::env::var_os("STARTLE_BANK")
                .map(PathBuf::from)
                .ok_or_else(|| anyhow::anyhow!("--meta requires a model bank: pass --load-bank PATH or set STARTLE_BANK"))?,
        };
        let bank = startle::load_bank(&bank_path)?;
        let defaults = if args.meta { predict::BankOptions::meta_default() } else { predict::BankOptions { adapt_rounds: 3, ..Default::default() } };
        let (adapt, adapt_prior_genes) = match args.adapt_prior {
            Some(p) if p <= 0.0 => (false, None),
            Some(p) => (true, Some(p)),
            None => (defaults.adapt, defaults.adapt_prior_genes),
        };
        let opts = predict::BankOptions {
            gc_window: args.bank_gc_window.or(defaults.gc_window),
            adapt,
            adapt_prior_genes,
            adapt_rounds: defaults.adapt_rounds,
            closed: false,
        };
        let (pred_genes, choices) = predict::predict_with_bank(&seqs, &bank, opts)?;
        if args.verbose {
            for (c, ch) in contigs.iter().zip(&choices) {
                eprintln!(
                    "startle: contig={} len={} gc={:.3} model={} table={} model_gc={:.3} dgc={:.3} ll={:.2}",
                    c.id,
                    c.seq.len(),
                    ch.contig_gc,
                    ch.model_name,
                    ch.table,
                    ch.model_gc,
                    (ch.contig_gc - ch.model_gc).abs(),
                    ch.log_lik,
                );
            }
        }
        (0u8, Calls { genes: pred_genes.into_iter().map(unscored).collect(), missing: vec![], rounds: vec![], model: None, heterogeneity: None })
    } else if let Some(path) = &args.load_model {
        let loaded = startle::load_model(path)?;
        let table = loaded.table;
        let (prediction, missing) = match given.as_deref() {
            None => (predict::predict_with_model(&seqs, &loaded)?, vec![]),
            Some(given) => predict::predict_at_stops_with_model(&seqs, given, &loaded)?,
        };
        (table, Calls { genes: prediction.genes.into_iter().map(unscored).collect(), missing, rounds: vec![], model: None, heterogeneity: None })
    } else {
        match args.table {
            Table::Fixed(id) => (id, call_genes(&args, &GeneticCode::new(id)?, &seqs, given.as_deref())),
            Table::Choose11Or4 => {
                // Table 4 is called only if the table-11 call's 3' ends choose it.
                let calls_11 = call_genes(&args, &GeneticCode::new(11)?, &seqs, None);
                let choice = startle::recoding::choose_11_or_4(&seqs, &calls_11.genes);
                let density_11 = startle::coding_density(&seqs, &calls_11.genes);
                let (calls, density_4) = if choice.table == 4 {
                    let calls_4 = call_genes(&args, &GeneticCode::new(4)?, &seqs, None);
                    let d = startle::coding_density(&seqs, &calls_4.genes);
                    (calls_4, format!("{d:.4}"))
                } else {
                    (calls_11, "NA".to_string())
                };
                let note = format!(
                    "translation table {} chosen from 11,4: {} density_11={density_11:.4} density_4={density_4}",
                    choice.table,
                    choice.describe()
                );
                writeln!(out, "# startle: {note}")?;
                if args.verbose {
                    eprintln!("startle: {note}");
                }
                if choice.mixed {
                    flag(
                        &mut out,
                        "mixed_code",
                        &format!(
                            "coding continues past TGA on part of the genome only (posterior share of bases {:.3}): \
                             genes called with table {}, that of the majority",
                            choice.evidence.mixed_share_4, choice.table
                        ),
                    )?;
                }
                (choice.table, calls)
            }
        }
    };
    if let Some(het) = &heterogeneity {
        let n_disc = het.contigs.iter().filter(|c| c.p_discordant > 0.5).count();
        let n_adapt = het.contigs.iter().filter(|c| c.adapted).count();
        if het.genome_log_bf > 0.0 && n_disc > 0 {
            flag(
                &mut out,
                "heterogeneous_contigs",
                &format!(
                    "{n_disc}/{} contigs ({:.1}% of bases) do not match the bulk genome model \
                     (genome log-BF {:+.1}, {n_adapt} adapted)",
                    het.contigs.len(),
                    100.0 * het.discordant_base_share,
                    het.genome_log_bf,
                ),
            )?;
        }
        if args.verbose {
            eprintln!(
                "startle: heterogeneity: genome_log_bf={:+.1} discordant={n_disc}/{} ({:.1}% of bases, {n_adapt} adapted)",
                het.genome_log_bf,
                het.contigs.len(),
                100.0 * het.discordant_base_share,
            );
            for (c, f) in contigs.iter().zip(&het.contigs) {
                if f.p_discordant > 0.5 {
                    eprintln!(
                        "startle: discordant contig={} len={} gc={:.3} genes={} bf_comp={:+.1} bf_coding={:+.1} bf_start={:+.1} log_bf={:+.1} p={:.3} adapted={}",
                        c.id, f.len, f.gc, f.genes, f.bf_comp, f.bf_coding, f.bf_start, f.log_bf, f.p_discordant, f.adapted
                    );
                }
            }
        }
        if let Some(path) = &args.contig_stats {
            let f = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
            let mut w = BufWriter::new(f);
            writeln!(w, "contig\tlen\tgc\tgenes\tcoding_density\tbf_comp\tbf_coding\tbf_start\tlog_bf\tp_discordant\tadapted")?;
            for (c, fit) in contigs.iter().zip(&het.contigs) {
                writeln!(
                    w,
                    "{}\t{}\t{:.4}\t{}\t{:.4}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.4}\t{}",
                    c.id,
                    fit.len,
                    fit.gc,
                    fit.genes,
                    fit.coding_density,
                    fit.bf_comp,
                    fit.bf_coding,
                    fit.bf_start,
                    fit.log_bf,
                    fit.p_discordant,
                    u8::from(fit.adapted),
                )?;
            }
            w.flush()?;
        }
    }
    if let Some(path) = &args.save_model {
        let trained = model.as_ref().ok_or_else(|| anyhow::anyhow!("--save-model requires a self-trained coding model"))?;
        startle::save_model(trained, path)?;
    }
    if args.verbose {
        for (i, r) in rounds.iter().enumerate() {
            eprintln!("startle: {}", describe_round(i + 1, r));
        }
    }
    let mut unmatched = 0;
    for (i, c) in contigs.iter().enumerate() {
        if let Some(s) = missing.get(i).and_then(|m| m.first()) {
            eprintln!(
                "startle: warning: {} stop(s) on {} give no gene (no stop codon there in table {table}, \
                 or no start codon upstream), e.g. {} {}",
                missing[i].len(),
                c.id,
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

/// The genes of one run, per contig, with the given stops that give none
/// (oracle mode) and the self-training rounds (`coding` models).
struct Calls {
    genes: Vec<Vec<Gene>>,
    missing: Vec<Vec<StopSite>>,
    rounds: Vec<predict::Round>,
    model: Option<startle::TrainedModel>,
    heterogeneity: Option<startle::heterogeneity::Heterogeneity>,
}

/// Call genes with the model chosen on the command line, in full mode or,
/// with `given` stops, in oracle mode.
fn call_genes(args: &Args, code: &GeneticCode, seqs: &[&[u8]], given: Option<&[Vec<StopSite>]>) -> Calls {
    match args.model {
        Model::Coding
        | Model::CodingStart
        | Model::CodingStartContext
        | Model::CodingStartContextMix
        | Model::CodingStartContextMixLength
        | Model::CodingStartContextMixLengthBeta
        | Model::CodingStartContextMixLengthBetaSeed
        | Model::CodingStartContextMixLengthBetaSeedOverlap
        | Model::CodingStartContextMixLengthBetaSeedOverlapGen
        | Model::CodingStartContextMixLengthBetaSeedOverlapGenStopfree => {
            use Model::*;
            let m = args.model;
            let stopfree = matches!(m, CodingStartContextMixLengthBetaSeedOverlapGenStopfree);
            let generative = stopfree || matches!(m, CodingStartContextMixLengthBetaSeedOverlapGen);
            let any_overlap = generative || matches!(m, CodingStartContextMixLengthBetaSeedOverlap);
            let seed = any_overlap || matches!(m, CodingStartContextMixLengthBetaSeed);
            let beta = seed || matches!(m, CodingStartContextMixLengthBeta);
            let length = beta || matches!(m, CodingStartContextMixLength);
            let mix = length || matches!(m, CodingStartContextMix);
            let features = predict::Features {
                start_prior: !matches!(m, Coding),
                context: mix || matches!(m, CodingStartContext),
                context_mix: mix,
                length,
                adjacency: beta,
                seed_coding: seed,
                any_overlap,
                generative,
                stopfree,
            };
            let max_rounds = args.max_rounds as usize;
            let gopts = predict::GenomicsOptions {
                check_contigs: !args.no_contig_adapt || args.contig_stats.is_some(),
                adapt_contigs: !args.no_contig_adapt,
                closed: false,
            };
            let (prediction, missing) = match given {
                None => (predict::predict_with_options(seqs, code, features, max_rounds, gopts), vec![]),
                Some(given) => predict::predict_at_stops(seqs, code, given, features, max_rounds),
            };
            Calls {
                genes: prediction.genes.into_iter().map(unscored).collect(),
                missing,
                rounds: prediction.rounds,
                model: prediction.model,
                heterogeneity: prediction.heterogeneity,
            }
        }
        Model::Longest | Model::Atg => {
            let rule = if matches!(args.model, Model::Longest) { StartRule::Longest } else { StartRule::Atg };
            let (genes, missing) = match given {
                None => (seqs.iter().map(|s| baseline::predict(s, code, rule)).collect(), vec![]),
                Some(given) => {
                    seqs.iter().zip(given).map(|(s, g)| baseline::predict_at_stops(s, code, rule, g)).unzip()
                }
            };
            Calls { genes, missing, rounds: vec![], model: None, heterogeneity: None }
        }
    }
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
    } + &r.length.map_or_else(String::new, |(median, sigma)| format!("; length median {median:.0} codons, sd(ln) {sigma:.2}"))
        + &r.typical_share.map_or_else(String::new, |pi| format!("; typical share {pi:.4}"))
        + &r.adjacency.as_ref().map_or_else(String::new, describe_beta)
}

/// A few of the β weights, for `--verbose`.
fn describe_beta(b: &startle::adjacency::Adjacency) -> String {
    use startle::adjacency::Arrangement::*;
    format!(
        "; beta tandem -4 {:+.2} -1 {:+.2} -20 {:+.2} 10 {:+.2} 100 {:+.2} far {:+.2}; \
         convergent -20 {:+.2} 10 {:+.2} 100 {:+.2} far {:+.2}; divergent -20 {:+.2} 10 {:+.2} 100 {:+.2} far {:+.2}",
        b.at(Tandem, -4),
        b.at(Tandem, -1),
        b.at(Tandem, -20),
        b.at(Tandem, 10),
        b.at(Tandem, 100),
        b.far(Tandem),
        b.at(Convergent, -20),
        b.at(Convergent, 10),
        b.at(Convergent, 100),
        b.far(Convergent),
        b.at(Divergent, -20),
        b.at(Divergent, 10),
        b.at(Divergent, 100),
        b.far(Divergent),
    ) + &if b.limit().is_none() {
        let mean = |a| b.overlap_weights(a).and_then(|w| w.dist()).map_or(f64::NAN, |d| 1.0 / (1.0 - d.shape.s[1]));
        format!(
            "; overlaps -100: tandem {:+.2} convergent {:+.2} divergent {:+.2}; long-overlap mean (bp) {:.0} / {:.0} / {:.0}",
            b.at(Tandem, -100),
            b.at(Convergent, -100),
            b.at(Divergent, -100),
            mean(Tandem),
            mean(Convergent),
            mean(Divergent)
        )
    } else {
        String::new()
    }
}

/// Flag the genome: a `# startle: flag <name>: <message>` line in the GFF
/// and a warning on stderr.
fn flag(out: &mut impl Write, name: &str, message: &str) -> Result<()> {
    writeln!(out, "# startle: flag {name}: {message}")?;
    eprintln!("startle: warning: flag {name}: {message}");
    Ok(())
}

fn unscored(genes: Vec<predict::Scored>) -> Vec<Gene> {
    genes.into_iter().map(|s| s.gene).collect()
}
