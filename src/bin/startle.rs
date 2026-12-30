use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Condvar};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail};
use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use startle::baseline::{self, Gene, StartRule};
use startle::flags::{Flag, circle_flags_threads, input_flags_threads, is_note};
use startle::output::CoordFormat;
use startle::report::{
    GenomeReport, GenomeStatus, RunReport, discover_fasta_files, format_utc_filename_timestamp,
    format_utc_timestamp, gc_fraction, gc_fraction_threads, stem_from_filename,
};
use startle::version::LONG_VERSION;
use startle::{Contig, GeneticCode, StopSite, Topology, TrainedBank, TrainedModel, predict};

// (not `src/bin/completions.rs`, which Cargo would take for another program)
#[path = "startle/completions.rs"]
mod completions;

/// Print a line to stderr, as `eprintln!`, but without panicking if it cannot be
/// written (e.g. `2>&1 | head`): the output files still matter.
macro_rules! log {
    ($($arg:tt)*) => {{
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}

/// Gene-calling model (for `startle predict --model`).
#[derive(Clone, Copy, ValueEnum)]
enum Model {
    /// Recommended full model (alias for coding-start-context-mix-length-beta-seed-overlap-gen-stopfree).
    Default,
    /// Baseline: for each ORF the most upstream start; ORFs >= 90 bp,
    /// overlaps resolved greedily by length.
    Longest,
    /// Baseline: as `longest`, but the most upstream ATG if there is one.
    Atg,
    /// Coding potential only (codon Markov-chain log-likelihood ratio).
    #[value(hide = true)]
    Coding,
    /// Coding + learned start-codon weights.
    #[value(hide = true)]
    CodingStart,
    /// Coding + start-codon weights + 30 bp upstream / 15 bp downstream context.
    #[value(hide = true)]
    CodingStartContext,
    /// As `coding-start-context` with a 2-class upstream mixture.
    #[value(hide = true)]
    CodingStartContextMix,
    /// As `coding-start-context-mix` + log-normal gene length prior.
    #[value(hide = true)]
    CodingStartContextMixLength,
    /// As `coding-start-context-mix-length` + learned intergenic/overlap beta.
    #[value(hide = true)]
    CodingStartContextMixLengthBeta,
    /// As `...-beta` + seed genes kept in coding counts.
    #[value(hide = true)]
    CodingStartContextMixLengthBetaSeed,
    /// As `...-seed` + arbitrary-length learned overlap distribution.
    #[value(hide = true)]
    CodingStartContextMixLengthBetaSeedOverlap,
    /// As `...-overlap` + uncentred semi-Markov generative accounting.
    #[value(hide = true)]
    CodingStartContextMixLengthBetaSeedOverlapGen,
    /// Full model: `...-gen` + local-dinucleotide stop-free atypical coding class.
    #[value(hide = true)]
    CodingStartContextMixLengthBetaSeedOverlapGenStopfree,
}

impl Model {
    fn is_baseline(self) -> bool {
        matches!(self, Model::Longest | Model::Atg)
    }

    fn features(self) -> predict::Features {
        use Model::*;
        match self {
            Default | CodingStartContextMixLengthBetaSeedOverlapGenStopfree => predict::Features::full(),
            Longest | Atg => predict::Features::default(),
            m => {
                let generative = matches!(m, CodingStartContextMixLengthBetaSeedOverlapGen);
                let any_overlap = generative || matches!(m, CodingStartContextMixLengthBetaSeedOverlap);
                let seed = any_overlap || matches!(m, CodingStartContextMixLengthBetaSeed);
                let beta = seed || matches!(m, CodingStartContextMixLengthBeta);
                let length = beta || matches!(m, CodingStartContextMixLength);
                let mix = length || matches!(m, CodingStartContextMix);
                predict::Features {
                    start_prior: !matches!(m, Coding),
                    context: mix || matches!(m, CodingStartContext),
                    context_mix: mix,
                    length,
                    adjacency: beta,
                    seed_coding: seed,
                    any_overlap,
                    generative,
                    stopfree: false,
                }
            }
        }
    }
}

/// The `-g` argument: one table, or `11,4` to choose between tables 11 and 4.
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
    GeneticCode::new(id).map_err(|e| e.to_string())?;
    Ok(Table::Fixed(id))
}

/// Predict protein-coding genes in microbial genomes and metagenomes.
#[derive(Parser)]
#[command(name = "startle", version = LONG_VERSION, propagate_version = true)]
struct Cli {
    /// Fail unless this is exactly the given startle: a version (e.g. `0.3.1`) or a git commit ID
    /// (at least 7 digits). Builds with uncommitted changes always fail.
    #[arg(long, global = true, value_name = "VERSION|COMMIT")]
    require_version: Option<String>,
    /// Fail, without writing any output, if there is any warning. Flags are warnings, except
    /// `heterogeneous_contigs`, which is a note.
    #[arg(long, global = true)]
    warnings_are_errors: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Predict genes in microbial genomes, MAGs, or metagenomes.
    Predict(Box<PredictArgs>),
    /// Prodigal-style interface: its options and output formats (auto-selected when invoked as `prodigal`).
    Prodigal(ProdigalArgs),
    /// Build or inspect metagenomic model banks (`startle-bank v1`).
    Bank(BankArgs),
    /// Print a shell completion script to stdout.
    Completions {
        /// The shell to complete startle's command line in.
        shell: completions::Shell,
    },
}

/// Per-genome outputs to write inside `--out-dir` in directory mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum OutputKind {
    Gff,
    Faa,
    Fna,
}

/// Compression applied to per-genome outputs in directory mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum OutputCompression {
    None,
    Gz,
    Bz2,
    Xz,
    Zst,
}

impl OutputCompression {
    fn suffix(self) -> &'static str {
        match self {
            OutputCompression::None => "",
            OutputCompression::Gz => ".gz",
            OutputCompression::Bz2 => ".bz2",
            OutputCompression::Xz => ".xz",
            OutputCompression::Zst => ".zst",
        }
    }
}

#[derive(Args)]
struct PredictArgs {
    /// Input FASTA file or directory of FASTA files (optionally compressed: gzip, bzip2, xz or zstd; `-` or omitted reads from stdin).
    #[arg(short, long, visible_alias = "input-dir", value_name = "FILE|DIR", value_hint = clap::ValueHint::AnyPath)]
    input: Option<PathBuf>,
    /// Positional input FASTA file or directory (alternative to `-i`/`--input`).
    #[arg(value_name = "INPUT", conflicts_with = "input", value_hint = clap::ValueHint::AnyPath)]
    positional_input: Option<PathBuf>,

    /// Output directory when processing a directory of inputs. Holds per-genome
    /// outputs (`gff/`, `faa/`, `fna/`), the reproducible `report.tsv` and
    /// `report.md`, and the timestamped runtime `startle-<UTC>.log`.
    #[arg(short = 'O', long = "out-dir", visible_alias = "output-dir", value_name = "DIR", value_hint = clap::ValueHint::DirPath)]
    out_dir: Option<PathBuf>,
    /// In directory mode: only process files with this extension (e.g. `fna`, `.fa.gz`).
    /// Without `--ext`, processes `.fa`, `.fna`, `.fasta`, and `.fas` (with optional compression).
    #[arg(short = 'x', long = "ext", visible_alias = "extension", value_name = "EXT")]
    ext: Option<String>,
    /// In directory mode: comma-separated per-genome outputs to write inside `--out-dir`
    /// (`gff`, `faa`, `fna`; defaults to `gff` unless `-o`/`-a`/`-d`/`--contig-stats`/`--save-model` is set).
    #[arg(long, value_enum, value_delimiter = ',', value_name = "KIND")]
    outputs: Vec<OutputKind>,
    /// In directory mode: compression for per-genome output files (`none`, `gz`, `bz2`, `xz`, `zst`).
    #[arg(long, value_enum, default_value_t = OutputCompression::None, value_name = "FMT")]
    output_compression: OutputCompression,
    /// Write a deterministic TSV summary report (`# key: value` headers + per-genome
    /// table: genomes processed, flags, and notes; no timestamps or timings). Defaults
    /// to `<out-dir>/report.tsv` in directory mode.
    #[arg(long, value_name = "FILE", value_hint = clap::ValueHint::FilePath)]
    report: Option<PathBuf>,
    /// Write a deterministic human-readable Markdown summary report (genomes
    /// processed, flags, and notes; no timestamps or timings). Defaults to
    /// `<out-dir>/report.md` in directory mode.
    #[arg(long = "report-md", value_name = "FILE", value_hint = clap::ValueHint::FilePath)]
    report_md: Option<PathBuf>,
    /// Write a runtime log (UTC timestamps, command line, paths, elapsed times
    /// and throughput). Defaults to `<out-dir>/startle-<UTC>.log` in directory mode.
    #[arg(long, value_name = "FILE", value_hint = clap::ValueHint::FilePath)]
    log: Option<PathBuf>,

    /// Output GFF3 path (`-` for stdout; compressed if named `.gz`, `.bz2`, `.xz` or `.zst`).
    /// Defaults to stdout in single-file mode if no other output flag is given;
    /// in directory mode, overrides the per-genome GFF output directory.
    #[arg(short = 'o', long = "gff", value_name = "FILE|DIR")]
    gff: Option<PathBuf>,
    /// Output protein translations FASTA (Prodigal-compatible headers; compressed if named `.gz`, `.bz2`, `.xz` or `.zst`).
    /// In directory mode, sets the per-genome FAA output directory.
    #[arg(short = 'a', long = "faa", visible_alias = "proteins", value_name = "FILE|DIR")]
    faa: Option<PathBuf>,
    /// Output nucleotide CDS FASTA (Prodigal-compatible headers; compressed if named `.gz`, `.bz2`, `.xz` or `.zst`).
    /// In directory mode, sets the per-genome FNA output directory.
    #[arg(short = 'd', long = "fna", visible_alias = "genes", value_name = "FILE|DIR")]
    fna: Option<PathBuf>,
    /// Omit trailing `*` stop characters in protein FASTA (`-a`/`--faa`).
    #[arg(long)]
    no_stop_codon: bool,
    /// In genomics mode on multi-contig inputs: write per-contig fit and
    /// heterogeneity diagnostics to this TSV file (or directory in directory mode).
    #[arg(long, value_name = "FILE|DIR")]
    contig_stats: Option<PathBuf>,

    /// Translation table (4, 11 or 25), or `11,4` to choose automatically.
    /// Defaults to `11,4` in genomics self-training mode, and `11` for baselines/`--stops`.
    #[arg(short = 'g', long, value_parser = parse_table)]
    table: Option<Table>,
    /// Metagenomic mode: per-contig model selection and Empirical Bayes MAP-EM
    /// adaptation using `--bank` or the `STARTLE_BANK` environment variable.
    #[arg(long)]
    meta: bool,
    /// Metagenomic model bank file (`startle-bank v1`, optionally compressed).
    #[arg(long = "bank", visible_alias = "load-bank", value_name = "FILE")]
    bank: Option<PathBuf>,
    /// With `--meta`/`--bank`: override the GC pre-filter window (defaults to
    /// the bank's `gc_window` header, or `0.12` under `--meta`; always keeps
    /// the closest model per table).
    #[arg(long = "gc-window", visible_alias = "bank-gc-window", value_name = "FLOAT")]
    gc_window: Option<f64>,
    /// With `--meta`/`--bank`: override MAP-EM prior strength in effective
    /// genes (`0` disables adaptation; omitted under `--meta` uses each bank
    /// model's Empirical Bayes prior).
    #[arg(long, value_name = "GENES")]
    adapt_prior: Option<f64>,
    /// Closed ends: disallow partial genes running off contig edges.
    #[arg(short = 'c', long)]
    closed: bool,
    /// Treat input contigs as circular and enable calling genes spanning the
    /// origin.
    #[arg(long)]
    circular: bool,
    /// In genomics mode on multi-contig inputs: disable default per-contig
    /// heterogeneity detection, host refitting, and Empirical Bayes adaptation.
    #[arg(long)]
    no_contig_adapt: bool,

    /// Gene-calling model (default: full `-gen-stopfree` model; baselines
    /// `longest` and `atg` and historical ablation names are also supported).
    #[arg(long, value_enum, default_value_t = Model::Default)]
    model: Model,
    /// Oracle-stop mode: predict one gene for each stop in this TSV file
    /// (`seqid\tstrand\tstop`, 1-based).
    #[arg(long, value_name = "FILE")]
    stops: Option<PathBuf>,
    /// Maximum rounds of self-training (stops early at fixed point).
    #[arg(long, default_value_t = predict::DEFAULT_MAX_ROUNDS as u32,
          value_parser = clap::value_parser!(u32).range(1..))]
    max_rounds: u32,
    /// Save the trained model (`startle-model v1`) to this file.
    #[arg(long, value_name = "FILE")]
    save_model: Option<PathBuf>,
    /// Optional comment stored in `--save-model` (defaults to `genome=<input>`).
    #[arg(long, value_name = "TEXT")]
    model_comment: Option<String>,
    /// Predict using a saved `startle-model v1` file (skips self-training).
    #[arg(long, value_name = "FILE")]
    load_model: Option<PathBuf>,

    /// Number of worker threads (default: 1; `auto` or `0` uses available cores,
    /// respecting cgroup quotas and HPC scheduler environment variables such as
    /// `SLURM_CPUS_PER_TASK`, `PBS_NP`, `NCPUS`, `NSLOTS`, `LSB_DJOB_NUMPROC`,
    /// and `OMP_NUM_THREADS`).
    #[arg(
        short = 'j',
        long = "threads",
        visible_alias = "jobs",
        default_value = "1",
        value_parser = startle::parallel::parse_threads_arg,
        value_name = "N|auto"
    )]
    threads: usize,

    /// Print training, heterogeneity, or bank selection diagnostics to stderr.
    #[arg(short, long)]
    verbose: bool,
    /// Suppress warnings on stderr.
    #[arg(short, long, conflicts_with = "verbose")]
    quiet: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum ProdigalFormat {
    Gbk,
    Gff,
    Sco,
}

impl From<ProdigalFormat> for CoordFormat {
    fn from(f: ProdigalFormat) -> Self {
        match f {
            ProdigalFormat::Gbk => CoordFormat::Gbk,
            ProdigalFormat::Gff => CoordFormat::Gff,
            ProdigalFormat::Sco => CoordFormat::Sco,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum ProdigalMode {
    Single,
    #[value(alias = "anon")]
    Meta,
}

/// Prodigal-style interface: its options and output formats (auto-selected when invoked as `prodigal`).
// `display_name`: `-v` must say startle, also when invoked as `prodigal`.
#[derive(Parser)]
#[command(name = "prodigal", display_name = "startle", version = LONG_VERSION, disable_version_flag = true)]
struct ProdigalArgs {
    /// Write protein translations to the selected file.
    #[arg(short = 'a', value_name = "TRANS_FILE")]
    proteins: Option<PathBuf>,
    /// Closed ends: do not allow genes to run off contig edges.
    #[arg(short = 'c')]
    closed: bool,
    /// Treat all inputs as circular and call origin-spanning genes
    /// (not a Prodigal option, end > length, NCBI style).
    #[arg(long)]
    circular: bool,
    /// Write nucleotide sequences of genes to the selected file.
    #[arg(short = 'd', value_name = "NUC_FILE")]
    nucleotides: Option<PathBuf>,
    /// Select coordinate output format (`gbk`, `gff`, or `sco`).
    #[arg(short = 'f', value_enum, default_value_t = ProdigalFormat::Gbk)]
    format: ProdigalFormat,
    /// Translation table (11, 4, 25, or startle extension `11,4`).
    #[arg(short = 'g', default_value = "11", value_parser = parse_table)]
    table: Table,
    /// Input FASTA file (optionally compressed: gzip, bzip2, xz or zstd; default reads from stdin).
    #[arg(short = 'i', value_name = "INPUT_FILE")]
    input: Option<PathBuf>,
    /// Treat runs of N as masked sequence (always enabled in startle).
    #[arg(short = 'm')]
    masked: bool,
    /// Bypass Shine-Dalgarno trainer (accepted for Prodigal compatibility;
    /// startle's upstream motif model is always data-driven).
    #[arg(short = 'n')]
    bypass_sd: bool,
    /// Coordinate output file (default writes to stdout).
    #[arg(short = 'o', value_name = "OUTPUT_FILE")]
    output: Option<PathBuf>,
    /// Select procedure (`single` or `meta`).
    #[arg(short = 'p', value_enum, default_value_t = ProdigalMode::Single)]
    mode: ProdigalMode,
    /// Run quietly (suppress stderr diagnostics and warnings).
    #[arg(short = 'q')]
    quiet: bool,
    /// Write all potential genes with scores (not yet implemented).
    #[arg(short = 's', value_name = "START_FILE")]
    start_file: Option<PathBuf>,
    /// Write a training model file if it does not exist; otherwise read and use it.
    #[arg(short = 't', value_name = "TRAINING_FILE")]
    training_file: Option<PathBuf>,
    /// Number of worker threads (default: 1; `auto` or `0` uses available cores,
    /// respecting cgroup quotas and HPC scheduler environment variables).
    #[arg(
        short = 'j',
        long = "jobs",
        visible_alias = "threads",
        default_value = "1",
        value_parser = startle::parallel::parse_threads_arg,
        value_name = "N|auto"
    )]
    jobs: usize,
    /// Metagenomic model bank for `-p meta` (defaults to `STARTLE_BANK`).
    #[arg(long = "load-bank", visible_alias = "bank", value_name = "FILE")]
    bank: Option<PathBuf>,
    /// Print version number and exit.
    #[arg(short = 'v', short_alias = 'V', long = "version", action = clap::ArgAction::Version)]
    version: Option<bool>,
}

#[derive(Args)]
struct BankArgs {
    #[command(subcommand)]
    command: BankCommand,
}

#[derive(Subcommand)]
enum BankCommand {
    /// Pool clusters of saved `startle-model v1` files into a `startle-bank v1`
    /// file (compressed deterministically if `-o` ends in `.gz`, `.bz2`, `.xz` or `.zst`).
    Build {
        /// Output bank path (`.bank`, or e.g. `.bank.gz`).
        #[arg(short, long, value_name = "FILE")]
        output: PathBuf,
        /// Optional provenance comment stored in the bank header.
        #[arg(long, value_name = "TEXT")]
        comment: Option<String>,
        /// Tab-separated cluster spec (`cluster_name\tmodel_path[\t...]`, `#` comments ignored).
        #[arg(short = 's', long = "spec", value_name = "TSV")]
        spec: Option<PathBuf>,
        /// Base directory for resolving relative `model_path` entries in `--spec`.
        #[arg(long = "base-dir", value_name = "DIR")]
        base_dir: Option<PathBuf>,
        /// Omit pooled per-member comments (keeps the bank header comment only).
        #[arg(long = "strip-member-comments")]
        strip_member_comments: bool,
        /// Optional default GC pre-filter window stored in the bank header (e.g. `0.08`).
        #[arg(long = "gc-window", value_name = "FLOAT")]
        gc_window: Option<f64>,
        /// Write compact binary bank format (`STBK v1`) for faster startup (auto-detected on load).
        #[arg(long)]
        binary: bool,
        /// Direct model files (`path` or `cluster_name=path`), combined with `--spec` if given.
        #[arg(value_name = "MODEL", value_hint = clap::ValueHint::FilePath)]
        models: Vec<String>,
    },
    /// Edit metadata (comments, `gc_window`, or text/binary format) in an existing
    /// model bank (comment-only edits preserve the canonical CRC32 checksum).
    Edit {
        /// Input bank file (text or binary, optionally compressed).
        #[arg(value_name = "BANK")]
        bank: PathBuf,
        /// Output bank path (`.bank`, or e.g. `.bank.gz` / `.bank.zst`).
        #[arg(short, long, value_name = "FILE")]
        output: PathBuf,
        /// Replace the bank header comment with TEXT.
        #[arg(long, value_name = "TEXT")]
        comment: Option<String>,
        /// Strip both the bank header comment and all per-member comments.
        #[arg(long = "strip-comments")]
        strip_comments: bool,
        /// Strip all per-member comments while keeping (or replacing) the bank header comment.
        #[arg(long = "strip-member-comments")]
        strip_member_comments: bool,
        /// Set or replace the bank's default GC pre-filter window (e.g. `0.08`).
        #[arg(long = "gc-window", value_name = "FLOAT", conflicts_with = "clear_gc_window")]
        gc_window: Option<f64>,
        /// Remove the bank's default `gc_window` header.
        #[arg(long = "clear-gc-window")]
        clear_gc_window: bool,
        /// Write compact binary bank format (`STBK v1`) for faster startup (auto-detected on load).
        #[arg(long)]
        binary: bool,
    },
    /// Print summary information about a `startle-bank v1` file (optionally compressed).
    Info {
        /// Input bank file.
        #[arg(value_name = "BANK")]
        bank: PathBuf,
    },
}

fn topology(circular: bool) -> Topology {
    if circular { Topology::Circular } else { Topology::Linear }
}

fn invoked_as_prodigal() -> bool {
    std::env::args_os()
        .next()
        .and_then(|a| Path::new(&a).file_stem().map(|s| s.to_os_string()))
        .is_some_and(|stem| stem.eq_ignore_ascii_case("prodigal"))
}

fn main() -> Result<()> {
    let cli = if invoked_as_prodigal() {
        let args = ["startle", "prodigal"].map(OsString::from).into_iter().chain(std::env::args_os().skip(1));
        Cli::parse_from(args)
    } else {
        Cli::parse()
    };
    if let Some(required) = &cli.require_version {
        startle::version::require(required)?;
    }
    match cli.command {
        Command::Predict(args) => run_predict(*args, cli.warnings_are_errors),
        Command::Prodigal(args) => run_prodigal(args, cli.warnings_are_errors),
        Command::Bank(args) => run_bank(args),
        Command::Completions { shell } => {
            let mut out = startle::create_output(None)?;
            out.write_all(&completions::script(shell, Cli::command()))?;
            out.finish()?;
            Ok(())
        }
    }
}

/// The genes of one run, per contig, along with per-contig translation tables
/// and optional diagnostics.
struct Calls {
    genes: Vec<Vec<Gene>>,
    /// The score of each gene (None: the baselines have no scores).
    scores: Option<Vec<Vec<f64>>>,
    contig_tables: Vec<u8>,
    missing: Vec<Vec<StopSite>>,
    rounds: Vec<predict::Round>,
    model: Option<TrainedModel>,
    heterogeneity: Option<startle::heterogeneity::Heterogeneity>,
    header_comments: Vec<String>,
    flags: Vec<Flag>,
}

fn run_predict(args: PredictArgs, warnings_are_errors: bool) -> Result<()> {
    let bank_mode = args.meta || args.bank.is_some();
    if [args.save_model.is_some(), args.load_model.is_some(), bank_mode].into_iter().filter(|&x| x).count() > 1 {
        bail!("--save-model, --load-model and --meta/--bank cannot be combined");
    }
    if (args.load_model.is_some() || bank_mode) && matches!(args.table, Some(Table::Choose11Or4)) {
        bail!("-g 11,4 cannot be combined with --meta, --load-model or --bank");
    }
    if bank_mode && args.stops.is_some() {
        bail!("--meta and --bank cannot be combined with --stops");
    }
    if matches!(args.table, Some(Table::Choose11Or4)) && args.stops.is_some() {
        bail!("-g 11,4 cannot be combined with --stops: give the translation table");
    }
    if args.contig_stats.is_some() && (bank_mode || args.load_model.is_some() || args.stops.is_some()) {
        bail!("--contig-stats is only supported in genomics self-training mode");
    }

    let input_path = args.input.as_deref().or(args.positional_input.as_deref());
    let is_dir = input_path.is_some_and(|p| p != Path::new("-") && p.is_dir());
    if is_dir {
        return run_predict_dir(input_path.unwrap(), &args, bank_mode, warnings_are_errors);
    }

    if args.out_dir.is_some() {
        bail!("--out-dir can only be used when the input is a directory");
    }
    if args.ext.is_some() {
        bail!("--ext can only be used when the input is a directory");
    }
    if !args.outputs.is_empty() {
        bail!("--outputs can only be used when the input is a directory");
    }
    if args.output_compression != OutputCompression::None {
        bail!("--output-compression can only be used when the input is a directory");
    }

    let started_utc = format_utc_timestamp(SystemTime::now());
    let t0 = Instant::now();
    let mut stops = match &args.stops {
        Some(p) => {
            let f = File::open(p).with_context(|| format!("cannot open {}", p.display()))?;
            Some(startle::read_stops(f).with_context(|| format!("invalid stop list {}", p.display()))?)
        }
        None => None,
    };
    let threads = startle::parallel::resolve_threads(args.threads);
    let contigs = startle::read_fasta_or_stdin_threads(input_path, threads)?;
    let given: Option<Vec<Vec<StopSite>>> =
        stops.as_mut().map(|s| contigs.iter().map(|c| s.remove(&c.id).unwrap_or_default()).collect());
    let seqs: Vec<&[u8]> = contigs.iter().map(|c| c.seq.as_slice()).collect();

    let bank = if bank_mode { Some(load_bank_for_meta(args.bank.as_deref(), threads)?) } else { None };
    let prepared_bank = bank
        .as_ref()
        .map(|b| predict::PreparedBank::new(b, args.adapt_prior.filter(|&p| p > 0.0)))
        .transpose()?;
    let loaded_model = match &args.load_model {
        Some(path) => Some(startle::load_model(path)?),
        None => None,
    };
    let calls = predict_one(&args, &contigs, &seqs, given.as_deref(), prepared_bank.as_ref(), loaded_model.as_ref(), threads)?;

    if args.verbose {
        log_verbose_calls(&contigs, &calls);
    }

    let mut flags = all_flags(&contigs, &calls, threads, topology(args.circular));
    if stops.is_some() {
        // The genes to call were given: there are warnings for stops without one.
        flags.retain(|(name, _)| name != "no_genes");
    }
    let stop_warnings = unmatched_stop_warnings(&contigs, &calls.missing, &calls.contig_tables, stops.as_ref());
    report_warnings(&flags, stop_warnings, args.quiet, warnings_are_errors)?;

    if let Some(path) = &args.save_model {
        let mut trained = calls
            .model
            .clone()
            .ok_or_else(|| anyhow::anyhow!("--save-model requires a self-trained coding model"))?;
        trained.comment = Some(args.model_comment.clone().unwrap_or_else(|| default_genome_comment(input_path)));
        startle::save_model(&trained, path)?;
    }
    if let (Some(path), Some(het)) = (&args.contig_stats, &calls.heterogeneity) {
        write_contig_stats(path, &contigs, het)?;
    }

    // Write GFF if explicitly requested OR if no other output flag was given.
    let any_output = args.gff.is_some()
        || args.faa.is_some()
        || args.fna.is_some()
        || args.contig_stats.is_some()
        || args.save_model.is_some()
        || args.report.is_some()
        || args.report_md.is_some()
        || args.log.is_some();
    if args.gff.is_some() || !any_output {
        write_predict_gff(args.gff.as_deref(), &contigs, &calls, &flags, threads, topology(args.circular))?;
    }

    if let Some(faa_path) = &args.faa {
        write_faa(faa_path, &contigs, &calls.genes, &calls.contig_tables, !args.no_stop_codon, threads)?;
    }
    if let Some(fna_path) = &args.fna {
        write_fna(fna_path, &contigs, &calls.genes, threads)?;
    }

    if args.report.is_some() || args.report_md.is_some() || args.log.is_some() {
        let file_name = match input_path {
            Some(p) if p != Path::new("-") => {
                p.file_name().and_then(|s| s.to_str()).unwrap_or("unknown").to_string()
            }
            _ => "stdin".to_string(),
        };
        let genome = if file_name == "stdin" { "stdin".to_string() } else { stem_from_filename(&file_name) };
        let entry = build_genome_report(genome, file_name, &contigs, &seqs, &calls, &flags, GenomeStatus::Ok, threads);
        let run_report = RunReport {
            version: LONG_VERSION.to_string(),
            mode: predict_mode_label(&args, bank_mode),
            options: non_default_options(&args, bank_mode, bank.as_ref(), loaded_model.as_ref(), warnings_are_errors),
            entries: vec![entry],
        };
        if let Some(report_path) = &args.report {
            write_report_tsv_file(report_path, &run_report)?;
        }
        if let Some(report_md_path) = &args.report_md {
            write_report_md_file(report_md_path, &run_report, args.report.as_deref())?;
        }
        if let Some(log_path) = &args.log {
            let elapsed = t0.elapsed().as_secs_f64();
            let mut log_out = open_output_creating_parents(log_path)?;
            write_log_header(
                &mut log_out,
                &started_utc,
                input_path,
                None,
                args.report.as_deref(),
                args.report_md.as_deref(),
                1,
                threads,
            )?;
            write_log_entry(&mut log_out, 1, 1, &run_report.entries[0], elapsed)?;
            write_log_footer(&mut log_out, &run_report, elapsed)?;
            log_out.finish()?;
        }
    }
    Ok(())
}

fn predict_mode_label(args: &PredictArgs, bank_mode: bool) -> String {
    if bank_mode {
        "metagenomic".to_string()
    } else if args.load_model.is_some() {
        "loaded_model".to_string()
    } else if args.model.is_baseline() {
        match args.model {
            Model::Longest => "baseline:longest".to_string(),
            Model::Atg => "baseline:atg".to_string(),
            _ => "baseline".to_string(),
        }
    } else {
        "genomics".to_string()
    }
}

/// Non-default options that affect prediction outputs, formatted without any
/// filenames or directory paths so reports stay bit-for-bit reproducible.
fn non_default_options(
    args: &PredictArgs,
    bank_mode: bool,
    bank: Option<&TrainedBank>,
    loaded_model: Option<&TrainedModel>,
    warnings_are_errors: bool,
) -> Vec<String> {
    let mut opts = Vec::new();
    if bank_mode {
        if let Some(b) = bank {
            opts.push(format!("bank=crc32:{:08x}", b.crc32()));
        }
        if let Some(gw) = args.gc_window {
            opts.push(format!("--gc-window {gw}"));
        }
        if let Some(ap) = args.adapt_prior {
            opts.push(format!("--adapt-prior {ap}"));
        }
    } else if let Some(m) = loaded_model {
        opts.push(format!("model=crc32:{:08x}", m.crc32()));
    } else {
        if !matches!(args.model, Model::Default)
            && let Some(pv) = args.model.to_possible_value()
        {
            opts.push(format!("--model {}", pv.get_name()));
        }
        let default_is_fixed_11 = args.model.is_baseline() || args.stops.is_some();
        match args.table {
            Some(Table::Fixed(id)) if !default_is_fixed_11 || id != 11 => {
                opts.push(format!("-g {id}"));
            }
            Some(Table::Choose11Or4) if default_is_fixed_11 => {
                opts.push("-g 11,4".to_string());
            }
            _ => {}
        }
        if args.no_contig_adapt {
            opts.push("--no-contig-adapt".to_string());
        }
        if args.max_rounds as usize != predict::DEFAULT_MAX_ROUNDS {
            opts.push(format!("--max-rounds {}", args.max_rounds));
        }
    }
    if args.stops.is_some() {
        opts.push("--stops".to_string());
    }
    if args.closed {
        opts.push("--closed".to_string());
    }
    if args.circular {
        opts.push("--circular".to_string());
    }
    if args.no_stop_codon {
        opts.push("--no-stop-codon".to_string());
    }
    if warnings_are_errors {
        opts.push("--warnings-are-errors".to_string());
    }
    opts
}

fn predict_one(
    args: &PredictArgs,
    contigs: &[Contig],
    seqs: &[&[u8]],
    given: Option<&[Vec<StopSite>]>,
    prepared_bank: Option<&predict::PreparedBank>,
    loaded_model: Option<&TrainedModel>,
    threads: usize,
) -> Result<Calls> {
    if let Some(prepared) = prepared_bank {
        run_bank_mode(contigs, seqs, prepared, args.meta, args.gc_window, args.adapt_prior, args.closed, topology(args.circular), threads, args.verbose)
    } else if let Some(loaded) = loaded_model {
        let table = loaded.table;
        let (prediction, missing) = match given {
            None => (predict::predict_with_model_options(seqs, loaded, args.closed, topology(args.circular), threads)?, vec![]),
            Some(given) => predict::predict_at_stops_with_model(seqs, given, loaded, topology(args.circular))?,
        };
        let (genes, scores) = split_scores(prediction.genes);
        Ok(Calls {
            genes,
            scores: Some(scores),
            contig_tables: vec![table; contigs.len()],
            missing,
            rounds: vec![],
            model: None,
            heterogeneity: None,
            header_comments: vec![],
            flags: vec![],
        })
    } else {
        // Default to `-g 11,4` in genomics self-training mode, and `-g 11` for
        // baselines and oracle-stop mode unless `-g` was explicitly specified.
        let table = args.table.unwrap_or_else(|| {
            if args.model.is_baseline() || given.is_some() {
                Table::Fixed(11)
            } else {
                Table::Choose11Or4
            }
        });
        let gopts = predict::GenomicsOptions {
            check_contigs: !args.no_contig_adapt || args.contig_stats.is_some(),
            adapt_contigs: !args.no_contig_adapt,
            closed: args.closed,
            topology: topology(args.circular),
            threads,
        };
        run_genomics_mode(args.model, table, seqs, given, args.max_rounds as usize, gopts, args.verbose)
    }
}

fn log_verbose_calls(contigs: &[Contig], calls: &Calls) {
    for (i, r) in calls.rounds.iter().enumerate() {
        log!("startle: {}", describe_round(i + 1, r));
    }
    if let Some(het) = &calls.heterogeneity {
        let n_disc = het.contigs.iter().filter(|c| c.is_discordant()).count();
        let n_adapt = het.contigs.iter().filter(|c| c.adapted).count();
        log!(
            "startle: heterogeneity: genome_log_bf={:+.1} discordant={n_disc}/{} ({:.1}% of bases, {n_adapt} adapted)",
            het.genome_log_bf,
            het.contigs.len(),
            100.0 * het.discordant_base_share,
        );
        for (c, f) in contigs.iter().zip(&het.contigs) {
            if f.is_discordant() {
                log!(
                    "startle: discordant contig={} len={} gc={:.3} genes={} bf_comp={:+.1} bf_coding={:+.1} bf_start={:+.1} log_bf={:+.1} p={:.3} adapted={}",
                    c.id, f.len, f.gc, f.genes, f.bf_comp, f.bf_coding, f.bf_start, f.log_bf, f.p_discordant, f.adapted
                );
            }
        }
    }
}

fn write_predict_gff(
    path: Option<&Path>,
    contigs: &[Contig],
    calls: &Calls,
    flags: &[Flag],
    threads: usize,
    topology: Topology,
) -> Result<()> {
    let mut out = startle::create_output(path)?;
    startle::write_gff_header(&mut out, contigs)?;
    for note in &calls.header_comments {
        writeln!(out, "# startle: {note}")?;
    }
    for (name, msg) in flags {
        writeln!(out, "# startle: flag {name}: {msg}")?;
    }
    if threads <= 1 || contigs.len() <= 1 {
        for (i, c) in contigs.iter().enumerate() {
            if topology == Topology::Circular {
                startle::write_gff_region(&mut out, c)?;
            }
            startle::write_gff_genes(&mut out, &c.id, &calls.genes[i], calls.contig_scores(i))?;
        }
    } else {
        let n_chunks = (threads * 4).min(contigs.len());
        let chunk_size = contigs.len().div_ceil(n_chunks);
        let n_chunks = contigs.len().div_ceil(chunk_size);
        let chunks: Vec<Result<Vec<u8>>> = startle::parallel::map_indexed(n_chunks, threads, |ci| {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(contigs.len());
            let mut buf = Vec::new();
            for (i, c) in contigs[start..end].iter().enumerate() {
                let idx = start + i;
                if topology == Topology::Circular {
                    startle::write_gff_region(&mut buf, c)?;
                }
                startle::write_gff_genes(&mut buf, &c.id, &calls.genes[idx], calls.contig_scores(idx))?;
            }
            Ok(buf)
        });
        for chunk in chunks {
            out.write_all(&chunk?)?;
        }
    }
    out.finish()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_genome_report(
    genome: String,
    file: String,
    contigs: &[Contig],
    seqs: &[&[u8]],
    calls: &Calls,
    flags: &[Flag],
    status: GenomeStatus,
    threads: usize,
) -> GenomeReport {
    let bp: usize = contigs.iter().map(|c| c.seq.len()).sum();
    let genes: usize = calls.genes.iter().map(Vec::len).sum();
    let tables: Vec<u8> = if contigs.is_empty() {
        Vec::new()
    } else {
        calls.contig_tables.iter().copied().collect::<BTreeSet<_>>().into_iter().collect()
    };
    let (warnings, notes, details) = GenomeReport::split_flags(flags);
    GenomeReport {
        genome,
        file,
        status,
        contigs: contigs.len(),
        bp,
        gc: gc_fraction_threads(contigs, threads),
        tables,
        genes,
        coding_density: startle::coding_density_threads(seqs, &calls.genes, threads),
        warnings,
        notes,
        details,
    }
}

fn run_predict_dir(input_dir: &Path, args: &PredictArgs, bank_mode: bool, warnings_are_errors: bool) -> Result<()> {
    if args.stops.is_some() {
        bail!("--stops cannot be combined with a directory input");
    }
    if args.save_model.is_some() && args.model.is_baseline() {
        bail!("--save-model requires a self-trained coding model");
    }
    if !args.outputs.is_empty() && args.out_dir.is_none() {
        bail!("--outputs requires --out-dir / -O <DIR>");
    }

    let started_at = SystemTime::now();
    let started_utc = format_utc_timestamp(started_at);
    let default_log_name = format!("startle-{}.log", format_utc_filename_timestamp(started_at));
    let report_path = args.report.clone().or_else(|| args.out_dir.as_ref().map(|d| d.join("report.tsv")));
    let report_md_path = args.report_md.clone().or_else(|| args.out_dir.as_ref().map(|d| d.join("report.md")));
    let log_path = args.log.clone().or_else(|| args.out_dir.as_ref().map(|d| d.join(&default_log_name)));
    let (Some(report_path), Some(report_md_path), Some(log_path)) = (report_path, report_md_path, log_path) else {
        bail!(
            "directory input requires --out-dir / -O <DIR> (or explicit --report, --report-md, and --log paths with output directories)"
        );
    };

    let explicit_any = args.gff.is_some()
        || args.faa.is_some()
        || args.fna.is_some()
        || args.contig_stats.is_some()
        || args.save_model.is_some();
    let default_gff = args.outputs.is_empty() && !explicit_any;

    let gff_dir = args.gff.clone().or_else(|| {
        if default_gff || args.outputs.contains(&OutputKind::Gff) {
            args.out_dir.as_ref().map(|d| d.join("gff"))
        } else {
            None
        }
    });
    let faa_dir = args.faa.clone().or_else(|| {
        if args.outputs.contains(&OutputKind::Faa) {
            args.out_dir.as_ref().map(|d| d.join("faa"))
        } else {
            None
        }
    });
    let fna_dir = args.fna.clone().or_else(|| {
        if args.outputs.contains(&OutputKind::Fna) {
            args.out_dir.as_ref().map(|d| d.join("fna"))
        } else {
            None
        }
    });
    let contig_stats_dir = args.contig_stats.clone();
    let save_model_dir = args.save_model.clone();

    if gff_dir.is_none() && faa_dir.is_none() && fna_dir.is_none() && contig_stats_dir.is_none() && save_model_dir.is_none() {
        bail!("directory input requires at least one output directory (--out-dir, -o, -a, -d, --contig-stats, or --save-model)");
    }

    let entries = discover_fasta_files(input_dir, args.ext.as_deref())?;
    let threads = startle::parallel::resolve_threads(args.threads);

    // Load shared resources once before processing any files.
    let bank = if bank_mode { Some(load_bank_for_meta(args.bank.as_deref(), threads)?) } else { None };
    let prepared_bank = bank
        .as_ref()
        .map(|b| predict::PreparedBank::new(b, args.adapt_prior.filter(|&p| p > 0.0)))
        .transpose()?;
    let loaded_model = match &args.load_model {
        Some(path) => Some(startle::load_model(path)?),
        None => None,
    };

    if let Some(d) = &args.out_dir {
        std::fs::create_dir_all(d).with_context(|| format!("cannot create output directory {}", d.display()))?;
    }
    for dir in [&gff_dir, &faa_dir, &fna_dir, &contig_stats_dir, &save_model_dir].into_iter().flatten() {
        if dir == Path::new("-") {
            bail!("directory mode outputs must be directory paths, not `-`");
        }
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create output directory {}", dir.display()))?;
    }

    let run_t0 = Instant::now();
    // Plain `.log` files stream live under a Mutex (`File` is `Send`);
    // compressed `--log` files (e.g. `.log.zst`) buffer and finish on the main thread.
    enum LogSink {
        Direct(File),
        Buffered(Vec<u8>),
    }
    impl Write for LogSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            match self {
                LogSink::Direct(f) => f.write(buf),
                LogSink::Buffered(v) => v.write(buf),
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            match self {
                LogSink::Direct(f) => f.flush(),
                LogSink::Buffered(v) => v.flush(),
            }
        }
    }
    let log_is_direct = log_path != Path::new("-") && startle::compress::Format::from_path(&log_path).is_none();
    let mut log_sink = if log_is_direct {
        if let Some(parent) = log_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| format!("cannot create directory {}", parent.display()))?;
        }
        let f = File::create(&log_path).with_context(|| format!("cannot create {}", log_path.display()))?;
        LogSink::Direct(f)
    } else {
        LogSink::Buffered(Vec::new())
    };
    write_log_header(
        &mut log_sink,
        &started_utc,
        Some(input_dir),
        args.out_dir.as_deref(),
        Some(&report_path),
        Some(&report_md_path),
        entries.len(),
        threads,
    )?;
    log_sink.flush()?;

    let comp_suffix = args.output_compression.suffix();
    let total_files = entries.len();
    let file_weights: Vec<usize> = entries
        .iter()
        .map(|e| std::fs::metadata(&e.path).map_or(0, |m| m.len() as usize))
        .collect();
    let log_mutex = Mutex::new(log_sink);
    let stderr_mutex = Mutex::new(());
    let done_count = AtomicUsize::new(0);

    let record_read_error = |item: &startle::report::InputEntry, e: anyhow::Error, elapsed_s: f64| -> Result<GenomeReport> {
        let err_msg = format!("{e:#}");
        let entry = GenomeReport {
            genome: item.stem.clone(),
            file: item.file_name.clone(),
            status: GenomeStatus::Error,
            contigs: 0,
            bp: 0,
            gc: 0.0,
            tables: vec![],
            genes: 0,
            coding_density: 0.0,
            warnings: vec!["read_error".to_string()],
            notes: vec![],
            details: vec![err_msg.clone()],
        };
        if !args.quiet {
            let _g = stderr_mutex.lock().unwrap();
            log!("startle: error: {}: {err_msg}", item.file_name);
        }
        let done = done_count.fetch_add(1, Ordering::Relaxed) + 1;
        let mut l = log_mutex.lock().unwrap();
        write_log_entry(&mut *l, done, total_files, &entry, elapsed_s)?;
        l.flush()?;
        Ok(entry)
    };

    let per_file_io_threads = (threads / total_files.max(1)).max(1);
    let finalize_file = |idx: usize,
                         item: &startle::report::InputEntry,
                         contigs: &[Contig],
                         calls: &Calls,
                         bank_choices: Option<&[predict::BankChoice]>,
                         elapsed_s: f64,
                         io_threads: usize|
     -> Result<GenomeReport> {
        let seqs: Vec<&[u8]> = contigs.iter().map(|c| c.seq.as_slice()).collect();
        let flags = all_flags(contigs, calls, io_threads, topology(args.circular));
        let has_warnings = flags.iter().any(|f| !is_note(f));
        let status = if warnings_are_errors && has_warnings {
            GenomeStatus::Error
        } else {
            GenomeStatus::Ok
        };

        if args.verbose || (!args.quiet && !flags.is_empty()) {
            let _g = stderr_mutex.lock().unwrap();
            if args.verbose {
                log!("startle: [{}] ({}/{})", item.file_name, idx + 1, total_files);
                if let Some(choices) = bank_choices {
                    log_verbose_bank_choices(contigs, choices);
                }
                log_verbose_calls(contigs, calls);
            }
            if !args.quiet {
                for f in &flags {
                    if is_note(f) {
                        log!("startle: note: {}: flag {}: {}", item.file_name, f.0, f.1);
                    } else {
                        log!("startle: warning: {}: flag {}: {}", item.file_name, f.0, f.1);
                    }
                }
            }
        }

        if status == GenomeStatus::Ok {
            if let Some(dir) = &save_model_dir {
                let mut trained = calls
                    .model
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("--save-model requires a self-trained coding model"))?;
                trained.comment = Some(args.model_comment.clone().unwrap_or_else(|| format!("genome={}", item.file_name)));
                let path = dir.join(format!("{}.model{comp_suffix}", item.stem));
                startle::save_model(&trained, &path)?;
            }
            if let (Some(dir), Some(het)) = (&contig_stats_dir, &calls.heterogeneity) {
                let path = dir.join(format!("{}.tsv{comp_suffix}", item.stem));
                write_contig_stats(&path, contigs, het)?;
            }
            if let Some(dir) = &gff_dir {
                let path = dir.join(format!("{}.gff{comp_suffix}", item.stem));
                write_predict_gff(Some(&path), contigs, calls, &flags, io_threads, topology(args.circular))?;
            }
            if let Some(dir) = &faa_dir {
                let path = dir.join(format!("{}.faa{comp_suffix}", item.stem));
                write_faa(&path, contigs, &calls.genes, &calls.contig_tables, !args.no_stop_codon, io_threads)?;
            }
            if let Some(dir) = &fna_dir {
                let path = dir.join(format!("{}.fna{comp_suffix}", item.stem));
                write_fna(&path, contigs, &calls.genes, io_threads)?;
            }
        }

        let entry = build_genome_report(item.stem.clone(), item.file_name.clone(), contigs, &seqs, calls, &flags, status, io_threads);
        let done = done_count.fetch_add(1, Ordering::Relaxed) + 1;
        let mut l = log_mutex.lock().unwrap();
        write_log_entry(&mut *l, done, total_files, &entry, elapsed_s)?;
        l.flush()?;
        Ok(entry)
    };

    // In multi-threaded directory metagenomics mode, run a single shared contig
    // worker pool across all active files (bounded to at most `threads` files in
    // memory at once) so workers never sit idle while another file drains its
    // tail contigs.
    #[cfg(not(target_arch = "wasm32"))]
    let per_file_results: Vec<Result<GenomeReport>> = if let Some(prepared) = prepared_bank.as_ref()
        && threads > 1
        && total_files > 1
    {
        let bank_opts = bank_options_for_run(prepared, args.meta, args.gc_window, args.adapt_prior, args.closed, topology(args.circular), 1);
        let mut file_order: Vec<usize> = (0..total_files).collect();
        file_order.sort_unstable_by(|&a, &b| file_weights[b].cmp(&file_weights[a]).then_with(|| a.cmp(&b)));
        let max_in_flight = threads.min(total_files);

        struct ActiveMetaFile {
            file_idx: usize,
            t0: Instant,
            contigs: Arc<Vec<Contig>>,
            contig_order: Vec<usize>,
            next_pos: usize,
            remaining: usize,
            results: Vec<Option<(Vec<predict::Scored>, predict::BankChoice)>>,
        }
        struct MetaPoolState {
            next_file_pos: usize,
            in_flight: usize,
            reading: usize,
            active: Vec<ActiveMetaFile>,
            reports: Vec<Option<Result<GenomeReport>>>,
        }
        enum MetaWork {
            Contig {
                file_idx: usize,
                contigs: Arc<Vec<Contig>>,
                contig_idx: usize,
            },
            OpenFile(usize),
            Done,
        }

        let pool_state = Mutex::new(MetaPoolState {
            next_file_pos: 0,
            in_flight: 0,
            reading: 0,
            active: Vec::with_capacity(max_in_flight),
            reports: (0..total_files).map(|_| None).collect(),
        });
        let pool_cvar = Condvar::new();

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                handles.push(scope.spawn(|| {
                    let mut scratch = predict::BankScratch::new();
                    loop {
                        let work = {
                            let mut st = pool_state.lock().unwrap();
                            loop {
                                if let Some(best_slot) = st
                                    .active
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, f)| f.next_pos < f.contig_order.len())
                                    .max_by_key(|(_, f)| {
                                        let ci = f.contig_order[f.next_pos];
                                        (f.contigs[ci].seq.len(), std::cmp::Reverse(f.file_idx))
                                    })
                                    .map(|(i, _)| i)
                                {
                                    let f = &mut st.active[best_slot];
                                    let ci = f.contig_order[f.next_pos];
                                    f.next_pos += 1;
                                    break MetaWork::Contig {
                                        file_idx: f.file_idx,
                                        contigs: Arc::clone(&f.contigs),
                                        contig_idx: ci,
                                    };
                                }
                                if st.next_file_pos < total_files && st.in_flight < max_in_flight {
                                    let file_idx = file_order[st.next_file_pos];
                                    st.next_file_pos += 1;
                                    st.in_flight += 1;
                                    st.reading += 1;
                                    break MetaWork::OpenFile(file_idx);
                                }
                                if st.next_file_pos >= total_files && st.reading == 0 {
                                    break MetaWork::Done;
                                }
                                st = pool_cvar.wait(st).unwrap();
                            }
                        };

                        match work {
                            MetaWork::Done => break,
                            MetaWork::OpenFile(file_idx) => {
                                let item = &entries[file_idx];
                                let t0 = Instant::now();
                                let read_res = startle::read_fasta_named_threads(&item.path, &item.file_name, per_file_io_threads);
                                match read_res {
                                    Err(e) => {
                                        let res = record_read_error(item, e, t0.elapsed().as_secs_f64());
                                        let mut st = pool_state.lock().unwrap();
                                        st.reading -= 1;
                                        st.in_flight -= 1;
                                        st.reports[file_idx] = Some(res);
                                        pool_cvar.notify_all();
                                    }
                                    Ok(contigs) if contigs.is_empty() => {
                                        let calls = calls_from_bank_results(vec![], &[]);
                                        let res = finalize_file(file_idx, item, &contigs, &calls, Some(&[]), t0.elapsed().as_secs_f64(), per_file_io_threads);
                                        let mut st = pool_state.lock().unwrap();
                                        st.reading -= 1;
                                        st.in_flight -= 1;
                                        st.reports[file_idx] = Some(res);
                                        pool_cvar.notify_all();
                                    }
                                    Ok(contigs) => {
                                        let n_contigs = contigs.len();
                                        let mut contig_order: Vec<usize> = (0..n_contigs).collect();
                                        contig_order.sort_unstable_by(|&a, &b| {
                                            contigs[b].seq.len().cmp(&contigs[a].seq.len()).then_with(|| a.cmp(&b))
                                        });
                                        let mut st = pool_state.lock().unwrap();
                                        st.reading -= 1;
                                        st.active.push(ActiveMetaFile {
                                            file_idx,
                                            t0,
                                            contigs: Arc::new(contigs),
                                            contig_order,
                                            next_pos: 0,
                                            remaining: n_contigs,
                                            results: (0..n_contigs).map(|_| None).collect(),
                                        });
                                        pool_cvar.notify_all();
                                    }
                                }
                            }
                            MetaWork::Contig { file_idx, contigs, contig_idx } => {
                                let out = prepared.predict_contig(&contigs[contig_idx].seq, bank_opts, &mut scratch);
                                drop(contigs);
                                let finished = {
                                    let mut st = pool_state.lock().unwrap();
                                    let pos = st.active.iter().position(|f| f.file_idx == file_idx).expect("active file");
                                    st.active[pos].results[contig_idx] = Some(out);
                                    st.active[pos].remaining -= 1;
                                    if st.active[pos].remaining == 0 {
                                        Some(st.active.swap_remove(pos))
                                    } else {
                                        None
                                    }
                                };
                                if let Some(finished) = finished {
                                    let (pred_genes, choices): (Vec<Vec<predict::Scored>>, Vec<predict::BankChoice>) =
                                        finished.results.into_iter().map(|o| o.expect("every contig computed")).unzip();
                                    let calls = calls_from_bank_results(pred_genes, &choices);
                                    let res = finalize_file(
                                        file_idx,
                                        &entries[file_idx],
                                        &finished.contigs,
                                        &calls,
                                        Some(&choices),
                                        finished.t0.elapsed().as_secs_f64(),
                                        per_file_io_threads,
                                    );
                                    drop(finished.contigs);
                                    let mut st = pool_state.lock().unwrap();
                                    st.in_flight -= 1;
                                    st.reports[file_idx] = Some(res);
                                    pool_cvar.notify_all();
                                }
                            }
                        }
                    }
                }));
            }
            for h in handles {
                h.join().expect("worker thread panicked");
            }
        });

        pool_state
            .into_inner()
            .unwrap()
            .reports
            .into_iter()
            .map(|o| o.expect("every file processed"))
            .collect()
    } else {
        let (outer_threads, inner_threads) = startle::parallel::distribute_threads(&file_weights, threads);
        startle::parallel::map_weighted(&file_weights, outer_threads, |idx| {
            let item = &entries[idx];
            let t0 = Instant::now();
            let read_res = startle::read_fasta_named_threads(&item.path, &item.file_name, inner_threads[idx]);
            let contigs = match read_res {
                Ok(c) => c,
                Err(e) => return record_read_error(item, e, t0.elapsed().as_secs_f64()),
            };

            let seqs: Vec<&[u8]> = contigs.iter().map(|c| c.seq.as_slice()).collect();
            let calls = match predict_one(args, &contigs, &seqs, None, prepared_bank.as_ref(), loaded_model.as_ref(), inner_threads[idx]) {
                Ok(c) => c,
                Err(e) => {
                    let err_msg = format!("{}: {e:#}", item.file_name);
                    let entry = GenomeReport {
                        genome: item.stem.clone(),
                        file: item.file_name.clone(),
                        status: GenomeStatus::Error,
                        contigs: contigs.len(),
                        bp: contigs.iter().map(|c| c.seq.len()).sum(),
                        gc: gc_fraction(&contigs),
                        tables: vec![],
                        genes: 0,
                        coding_density: 0.0,
                        warnings: vec!["predict_error".to_string()],
                        notes: vec![],
                        details: vec![err_msg.clone()],
                    };
                    if !args.quiet {
                        let _g = stderr_mutex.lock().unwrap();
                        log!("startle: error: {err_msg}");
                    }
                    let done = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                    let mut l = log_mutex.lock().unwrap();
                    write_log_entry(&mut *l, done, total_files, &entry, t0.elapsed().as_secs_f64())?;
                    l.flush()?;
                    return Ok(entry);
                }
            };
            finalize_file(idx, item, &contigs, &calls, None, t0.elapsed().as_secs_f64(), inner_threads[idx])
        })
    };

    #[cfg(target_arch = "wasm32")]
    let per_file_results: Vec<Result<GenomeReport>> = {
        let (outer_threads, inner_threads) = startle::parallel::distribute_threads(&file_weights, threads);
        startle::parallel::map_weighted(&file_weights, outer_threads, |idx| {
            let item = &entries[idx];
            let t0 = Instant::now();
            let read_res: Result<Vec<Contig>> = match File::open(&item.path) {
                Ok(file) => startle::read_fasta_from(file, &item.file_name),
                Err(e) => Err(anyhow::anyhow!("{}: cannot open file ({})", item.file_name, e.kind())),
            };
            let contigs = match read_res {
                Ok(c) => c,
                Err(e) => return record_read_error(item, e, t0.elapsed().as_secs_f64()),
            };
            let seqs: Vec<&[u8]> = contigs.iter().map(|c| c.seq.as_slice()).collect();
            let calls = match predict_one(args, &contigs, &seqs, None, prepared_bank.as_ref(), loaded_model.as_ref(), inner_threads[idx]) {
                Ok(c) => c,
                Err(e) => {
                    let err_msg = format!("{}: {e:#}", item.file_name);
                    let entry = GenomeReport {
                        genome: item.stem.clone(),
                        file: item.file_name.clone(),
                        status: GenomeStatus::Error,
                        contigs: contigs.len(),
                        bp: contigs.iter().map(|c| c.seq.len()).sum(),
                        gc: gc_fraction(&contigs),
                        tables: vec![],
                        genes: 0,
                        coding_density: 0.0,
                        warnings: vec!["predict_error".to_string()],
                        notes: vec![],
                        details: vec![err_msg.clone()],
                    };
                    if !args.quiet {
                        let _g = stderr_mutex.lock().unwrap();
                        log!("startle: error: {err_msg}");
                    }
                    let done = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                    let mut l = log_mutex.lock().unwrap();
                    write_log_entry(&mut *l, done, total_files, &entry, t0.elapsed().as_secs_f64())?;
                    l.flush()?;
                    return Ok(entry);
                }
            };
            finalize_file(idx, item, &contigs, &calls, None, t0.elapsed().as_secs_f64(), inner_threads[idx])
        })
    };

    let report_entries: Vec<GenomeReport> = per_file_results.into_iter().collect::<Result<_>>()?;
    let mut log_sink = log_mutex.into_inner().unwrap();

    let run_report = RunReport {
        version: LONG_VERSION.to_string(),
        mode: predict_mode_label(args, bank_mode),
        options: non_default_options(args, bank_mode, bank.as_ref(), loaded_model.as_ref(), warnings_are_errors),
        entries: report_entries,
    };
    write_report_tsv_file(&report_path, &run_report)?;
    write_report_md_file(&report_md_path, &run_report, Some(&report_path))?;

    let total_elapsed = run_t0.elapsed().as_secs_f64();
    write_log_footer(&mut log_sink, &run_report, total_elapsed)?;
    match log_sink {
        LogSink::Direct(mut f) => f.flush()?,
        LogSink::Buffered(bytes) => {
            let mut out = open_output_creating_parents(&log_path)?;
            out.write_all(&bytes)?;
            out.finish()?;
        }
    }

    let summary = run_report.summary();
    if summary.genomes_failed > 0 {
        bail!(
            "{} of {} input files failed (see {})",
            summary.genomes_failed,
            summary.genomes_total,
            report_path.display()
        );
    }
    Ok(())
}

fn open_output_creating_parents(path: &Path) -> Result<startle::Output> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).with_context(|| format!("cannot create directory {}", parent.display()))?;
    }
    startle::create_output(Some(path))
}

fn write_report_tsv_file(path: &Path, report: &RunReport) -> Result<()> {
    let mut out = open_output_creating_parents(path)?;
    report.write_tsv(&mut out)?;
    out.finish()?;
    Ok(())
}

fn write_report_md_file(path: &Path, report: &RunReport, tsv_path: Option<&Path>) -> Result<()> {
    let mut out = open_output_creating_parents(path)?;
    let tsv_name = tsv_path.and_then(|p| if p == Path::new("-") { None } else { p.file_name()?.to_str() });
    report.write_markdown(&mut out, tsv_name)?;
    out.finish()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_log_header<W: Write>(
    out: &mut W,
    started_utc: &str,
    input: Option<&Path>,
    out_dir: Option<&Path>,
    report_tsv: Option<&Path>,
    report_md: Option<&Path>,
    n_files: usize,
    threads: usize,
) -> Result<()> {
    writeln!(out, "# startle runtime log (non-reproducible: contains timestamps, paths, and timings)")?;
    writeln!(out, "started_utc: {started_utc}")?;
    writeln!(out, "version: {LONG_VERSION}")?;
    let cmd: Vec<String> = std::env::args().collect();
    writeln!(out, "command: {}", cmd.join(" "))?;
    writeln!(out, "threads: {threads}")?;
    writeln!(out, "input: {}", input.map_or_else(|| "stdin".to_string(), |p| p.display().to_string()))?;
    if let Some(d) = out_dir {
        writeln!(out, "out_dir: {}", d.display())?;
    }
    if let Some(r) = report_tsv {
        writeln!(out, "report_tsv: {}", r.display())?;
    }
    if let Some(r) = report_md {
        writeln!(out, "report_md: {}", r.display())?;
    }
    writeln!(out, "files: {n_files}")?;
    Ok(())
}

fn write_log_entry<W: Write>(
    out: &mut W,
    index: usize,
    total: usize,
    entry: &GenomeReport,
    elapsed_s: f64,
) -> Result<()> {
    let rate_mbs = if elapsed_s > 0.0 { (entry.bp as f64 / 1e6) / elapsed_s } else { 0.0 };
    let warn_str = if entry.warnings.is_empty() { "-".to_string() } else { entry.warnings.join(",") };
    let note_str = if entry.notes.is_empty() { "-".to_string() } else { entry.notes.join(",") };
    writeln!(
        out,
        "[{index}/{total}] {} status={} contigs={} bp={} genes={} table={} elapsed={elapsed_s:.3}s rate={rate_mbs:.2}Mb/s warnings={warn_str} notes={note_str}",
        entry.file,
        entry.status.as_str(),
        entry.contigs,
        entry.bp,
        entry.genes,
        entry.table_label(),
    )?;
    for d in &entry.details {
        writeln!(out, "  detail: {d}")?;
    }
    Ok(())
}

fn write_log_footer<W: Write>(out: &mut W, report: &RunReport, total_elapsed_s: f64) -> Result<()> {
    let s = report.summary();
    let rate_mbs = if total_elapsed_s > 0.0 { (s.total_bp as f64 / 1e6) / total_elapsed_s } else { 0.0 };
    writeln!(out, "finished_utc: {}", format_utc_timestamp(SystemTime::now()))?;
    writeln!(out, "total_elapsed: {total_elapsed_s:.3}s")?;
    writeln!(out, "total_rate: {rate_mbs:.2}Mb/s")?;
    writeln!(
        out,
        "summary: total={} ok={} failed={} with_warnings={} with_notes={} contigs={} bp={} genes={}",
        s.genomes_total,
        s.genomes_ok,
        s.genomes_failed,
        s.genomes_with_warnings,
        s.genomes_with_notes,
        s.total_contigs,
        s.total_bp,
        s.total_genes,
    )?;
    Ok(())
}

fn run_prodigal(args: ProdigalArgs, warnings_are_errors: bool) -> Result<()> {
    if args.start_file.is_some() {
        bail!("-s (start score dump) is not yet implemented in startle prodigal");
    }
    if args.bypass_sd && !args.quiet {
        log!("startle: note: -n is ignored (startle's upstream motif model is always data-driven)");
    }
    if matches!(args.mode, ProdigalMode::Meta) && args.training_file.is_some() {
        bail!("-t cannot be combined with -p meta");
    }

    let threads = startle::parallel::resolve_threads(args.jobs);
    let contigs = startle::read_fasta_or_stdin_threads(args.input.as_deref(), threads)?;
    let seqs: Vec<&[u8]> = contigs.iter().map(|c| c.seq.as_slice()).collect();

    // `-t` with a new file: the model to save there.
    let mut to_save: Option<(&Path, TrainedModel)> = None;
    let (calls, run_type) = match args.mode {
        ProdigalMode::Meta => {
            let bank = load_bank_for_meta(args.bank.as_deref(), threads)?;
            let prepared = predict::PreparedBank::new(&bank, None)?;
            let calls = run_bank_mode(&contigs, &seqs, &prepared, true, None, None, args.closed, topology(args.circular), threads, false)?;
            (calls, "Metagenomic")
        }
        ProdigalMode::Single => {
            if let Some(tpath) = &args.training_file
                && tpath.exists()
            {
                let loaded = startle::load_model(tpath)?;
                let table = loaded.table;
                let pred = predict::predict_with_model_options(&seqs, &loaded, args.closed, topology(args.circular), threads)?;
                let (genes, scores) = split_scores(pred.genes);
                let calls = Calls {
                    genes,
                    scores: Some(scores),
                    contig_tables: vec![table; contigs.len()],
                    missing: vec![],
                    rounds: vec![],
                    model: None,
                    heterogeneity: None,
                    header_comments: vec![],
                    flags: vec![],
                };
                (calls, "Single")
            } else {
                let gopts = predict::GenomicsOptions {
                    check_contigs: true,
                    adapt_contigs: true,
                    closed: args.closed,
                    topology: topology(args.circular),
                    threads,
                };
                let calls = run_genomics_mode(
                    Model::Default,
                    args.table,
                    &seqs,
                    None,
                    predict::DEFAULT_MAX_ROUNDS,
                    gopts,
                    false,
                )?;
                if let Some(tpath) = &args.training_file {
                    let mut trained = calls
                        .model
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("training failed to produce a model"))?;
                    trained.comment = Some(default_genome_comment(args.input.as_deref()));
                    to_save = Some((tpath, trained));
                }
                (calls, "Single")
            }
        }
    };

    let topo = topology(args.circular);
    let flags = all_flags(&contigs, &calls, threads, topo);
    report_warnings(&flags, Vec::new(), args.quiet, warnings_are_errors)?;

    if let Some((path, trained)) = &to_save {
        startle::save_model(trained, path)?;
        if args.output.is_none() && args.proteins.is_none() && args.nucleotides.is_none() {
            return Ok(());
        }
    }

    // Coordinate output: Prodigal always writes coordinates (to `-o` or stdout).
    let fmt: CoordFormat = args.format.into();
    let mut out = startle::create_output(args.output.as_deref())?;
    if matches!(fmt, CoordFormat::Gff) {
        startle::write_gff_header(&mut out, &contigs)?;
        for note in &calls.header_comments {
            writeln!(out, "# startle: {note}")?;
        }
        for (name, msg) in &flags {
            writeln!(out, "# startle: flag {name}: {msg}")?;
        }
    }
    if threads <= 1 || contigs.len() <= 1 {
        for (i, c) in contigs.iter().enumerate() {
            let tbl = calls.contig_tables.get(i).copied().unwrap_or(11);
            match fmt {
                CoordFormat::Gff => startle::write_prodigal_gff(&mut out, c, i + 1, &calls.genes[i], calls.contig_scores(i), tbl, run_type, topo)?,
                CoordFormat::Sco => startle::write_sco(&mut out, c, i + 1, &calls.genes[i], tbl, run_type)?,
                CoordFormat::Gbk => startle::write_gbk(&mut out, c, i + 1, &calls.genes[i], calls.contig_scores(i), tbl, run_type)?,
            }
        }
    } else {
        let n_chunks = (threads * 4).min(contigs.len());
        let chunk_size = contigs.len().div_ceil(n_chunks);
        let n_chunks = contigs.len().div_ceil(chunk_size);
        let chunks: Vec<Result<Vec<u8>>> = startle::parallel::map_indexed(n_chunks, threads, |ci| {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(contigs.len());
            let mut buf = Vec::new();
            for (j, c) in contigs[start..end].iter().enumerate() {
                let i = start + j;
                let tbl = calls.contig_tables.get(i).copied().unwrap_or(11);
                match fmt {
                    CoordFormat::Gff => startle::write_prodigal_gff(&mut buf, c, i + 1, &calls.genes[i], calls.contig_scores(i), tbl, run_type, topo)?,
                    CoordFormat::Sco => startle::write_sco(&mut buf, c, i + 1, &calls.genes[i], tbl, run_type)?,
                    CoordFormat::Gbk => startle::write_gbk(&mut buf, c, i + 1, &calls.genes[i], calls.contig_scores(i), tbl, run_type)?,
                }
            }
            Ok(buf)
        });
        for chunk in chunks {
            out.write_all(&chunk?)?;
        }
    }
    out.finish()?;

    if let Some(faa_path) = &args.proteins {
        write_faa(faa_path, &contigs, &calls.genes, &calls.contig_tables, true, threads)?;
    }
    if let Some(fna_path) = &args.nucleotides {
        write_fna(fna_path, &contigs, &calls.genes, threads)?;
    }
    Ok(())
}

impl Calls {
    /// The scores of the genes of contig `i`, if there are any.
    fn contig_scores(&self, i: usize) -> Option<&[f64]> {
        self.scores.as_ref().map(|s| s[i].as_slice())
    }
}

/// The flags of a run: what is unusual about the input or its calls (see
/// [`startle::flags`]).
fn all_flags(contigs: &[Contig], calls: &Calls, threads: usize, topology: Topology) -> Vec<Flag> {
    let mut flags = input_flags_threads(contigs, threads);
    if topology == Topology::Circular {
        flags.extend(circle_flags_threads(contigs, threads));
    }
    flags.extend(calls.flags.iter().cloned());
    let no_sequence = contigs.iter().all(|c| c.seq.is_empty());
    let mut flag = |name: &str, msg: String| flags.push((name.to_string(), msg));
    if !no_sequence && calls.genes.iter().all(Vec::is_empty) {
        flag("no_genes", "no genes were found".to_string());
    }
    if let Some(het) = &calls.heterogeneity {
        let n_disc = het.contigs.iter().filter(|c| c.is_discordant()).count();
        let n_adapt = het.contigs.iter().filter(|c| c.adapted).count();
        if het.genome_log_bf > 0.0 && n_disc > 0 {
            flag(
                "heterogeneous_contigs",
                format!(
                    "{n_disc}/{} contigs ({:.1}% of bases) do not match the bulk genome model \
                     (genome log-BF {:+.1}, {n_adapt} adapted)",
                    het.contigs.len(),
                    100.0 * het.discordant_base_share,
                    het.genome_log_bf,
                ),
            );
            if het.discordant_base_share > 0.5 {
                flag(
                    "not_one_genome",
                    "most of the input does not match the one genome model learned from it: for a \
                     metagenome, use metagenomic mode (`predict --meta`, `prodigal -p meta`)"
                        .to_string(),
                );
            }
        }
    }
    flags
}

/// Print flags and other warnings to stderr (unless `quiet`), or fail if there
/// are warnings and they are errors (notes never are). To be called before any
/// output is written.
fn report_warnings(flags: &[Flag], other: Vec<String>, quiet: bool, are_errors: bool) -> Result<()> {
    let (notes, warnings): (Vec<&Flag>, Vec<&Flag>) = flags.iter().partition(|f| is_note(f));
    let text = |(name, msg): &Flag| format!("flag {name}: {msg}");
    let warnings: Vec<String> = warnings.into_iter().map(text).chain(other).collect();
    if are_errors && !warnings.is_empty() {
        bail!("no output written, because of --warnings-are-errors:\n  {}", warnings.join("\n  "));
    }
    if !quiet {
        for w in warnings {
            log!("startle: warning: {w}");
        }
        for n in notes {
            log!("startle: note: {}", text(n));
        }
    }
    Ok(())
}

/// Flag a self-trained coding model that does not predict its own genes.
fn weak_model_flag(prediction: &predict::Prediction, seqs: &[&[u8]]) -> Option<Flag> {
    let genes: usize = prediction.genes.iter().map(Vec::len).sum();
    let llr = prediction.held_out_llr.filter(|&llr| genes > 0 && llr <= 0.0)?;
    Some((
        "weak_coding_model".to_string(),
        format!(
            "the {genes} genes found in {} bp do not support each other (held-out log-likelihood ratio \
             {llr:.1}): too little sequence to learn from, or not a microbial genome; calls are \
             unreliable. For short sequences, metagenomic mode does not need to learn a model",
            seqs.iter().map(|s| s.len()).sum::<usize>(),
        ),
    ))
}

fn run_bank(args: BankArgs) -> Result<()> {
    match args.command {
        BankCommand::Build { output, comment, spec, base_dir, strip_member_comments, gc_window, binary, models } => {
            if spec.is_none() && models.is_empty() {
                bail!("provide --spec CLUSTER_SPEC.tsv and/or model file paths");
            }
            let mut clusters: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
            if let Some(spec_path) = &spec {
                let f = File::open(spec_path).with_context(|| format!("cannot open {}", spec_path.display()))?;
                for (i, line) in BufReader::new(f).lines().enumerate() {
                    let line = line?;
                    let line = line.trim();
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    let parts: Vec<&str> = line.split('\t').collect();
                    if parts.len() < 2 || parts[0].is_empty() || parts[1].is_empty() {
                        bail!(
                            "{}:{}: expected at least 2 tab-separated fields (cluster_name\\tmodel_path[\\t...])",
                            spec_path.display(),
                            i + 1
                        );
                    }
                    let raw = PathBuf::from(parts[1]);
                    let resolved = match &base_dir {
                        Some(base) if raw.is_relative() => base.join(raw),
                        _ => raw,
                    };
                    clusters.entry(parts[0].to_string()).or_default().push(resolved);
                }
            }
            for item in &models {
                let (name, path) = match item.split_once('=') {
                    Some((k, v)) if !k.is_empty() && !v.is_empty() => (k.to_string(), PathBuf::from(v)),
                    _ => {
                        let p = PathBuf::from(item);
                        let stem = p
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .ok_or_else(|| anyhow::anyhow!("cannot derive cluster name from {item:?}"))?
                            .to_string();
                        (stem, p)
                    }
                };
                clusters.entry(name).or_default().push(path);
            }
            if clusters.is_empty() {
                bail!("no models specified for bank");
            }
            let total_members: usize = clusters.values().map(Vec::len).sum();
            let mut bank_models = Vec::with_capacity(clusters.len());
            for (name, paths) in clusters {
                let loaded: Vec<TrainedModel> = paths.iter().map(|p| startle::load_model(p)).collect::<Result<_>>()?;
                let mut pooled = TrainedModel::pool(&loaded).with_context(|| format!("pooling cluster {name}"))?;
                if strip_member_comments {
                    pooled.comment = None;
                }
                bank_models.push((name, pooled));
            }
            let bank_comment = comment.unwrap_or_else(|| format!("clusters={} members={total_members}", bank_models.len()));
            let bank = TrainedBank { comment: Some(bank_comment), gc_window, models: bank_models };
            if binary {
                startle::save_bank_binary(&bank, &output)?;
            } else {
                startle::save_bank(&bank, &output)?;
            }
            log!("startle: wrote {} cluster models to {}", bank.models.len(), output.display());
            Ok(())
        }
        BankCommand::Edit { bank, output, comment, strip_comments, strip_member_comments, gc_window, clear_gc_window, binary } => {
            let mut loaded = startle::load_bank(&bank)?;
            if strip_comments || strip_member_comments {
                for (_, m) in &mut loaded.models {
                    m.comment = None;
                }
            }
            if strip_comments {
                loaded.comment = None;
            }
            if let Some(text) = comment {
                loaded.comment = if text.is_empty() { None } else { Some(text) };
            }
            if clear_gc_window {
                loaded.gc_window = None;
            } else if let Some(gw) = gc_window {
                loaded.gc_window = Some(gw);
            }
            if binary {
                startle::save_bank_binary(&loaded, &output)?;
            } else {
                startle::save_bank(&loaded, &output)?;
            }
            log!("startle: wrote {} cluster models to {} (crc32:{:08x})", loaded.models.len(), output.display(), loaded.crc32());
            Ok(())
        }
        BankCommand::Info { bank } => {
            let loaded = startle::load_bank(&bank)?;
            let mut out = startle::create_output(None)?;
            writeln!(out, "# checksum: crc32:{:08x}", loaded.crc32())?;
            if let Some(gw) = loaded.gc_window {
                writeln!(out, "# gc_window: {gw}")?;
            }
            if let Some(c) = &loaded.comment {
                for line in c.lines() {
                    writeln!(out, "# comment: {line}")?;
                }
            }
            writeln!(out, "name\ttable\tgc\tn_genes\teb_hex\teb_starts\teb_ctx\teb_struct\tcomment")?;
            for (name, m) in &loaded.models {
                let c_str = m
                    .comment
                    .as_deref()
                    .map(|c| c.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("; "))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "-".to_string());
                match m.eb_prior {
                    Some(eb) => writeln!(
                        out,
                        "{name}\t{}\t{:.4}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{c_str}",
                        m.table, m.gc(), m.n_genes(), eb.hexamer_transitions, eb.starts_genes, eb.context_genes, eb.structure_genes
                    )?,
                    None => writeln!(out, "{name}\t{}\t{:.4}\t{}\tNA\tNA\tNA\tNA\t{c_str}", m.table, m.gc(), m.n_genes())?,
                }
            }
            out.finish()?;
            Ok(())
        }
    }
}

fn default_genome_comment(input: Option<&Path>) -> String {
    match input {
        Some(p) if p != Path::new("-") => {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("unknown");
            format!("genome={name}")
        }
        _ => "genome=stdin".to_string(),
    }
}

#[cfg(not(startle_embedded_bank))]
const DEFAULT_BANK_DOI: &str = "https://doi.org/10.5281/zenodo.25732372";

#[cfg(startle_embedded_bank)]
const EMBEDDED_BANK_BYTES: &[u8] = include_bytes!(env!("STARTLE_EMBED_BANK_PATH"));

fn load_bank_for_meta(bank_opt: Option<&Path>, threads: usize) -> Result<TrainedBank> {
    if let Some(p) = bank_opt {
        return startle::load_bank_threads(p, threads);
    }
    if let Some(p) = std::env::var_os("STARTLE_BANK")
        && !p.is_empty()
    {
        return startle::load_bank_threads(Path::new(&p), threads);
    }
    #[cfg(startle_embedded_bank)]
    {
        TrainedBank::from_bytes_threads(EMBEDDED_BANK_BYTES, threads).context("invalid embedded default model bank")
    }
    #[cfg(not(startle_embedded_bank))]
    {
        bail!(
            "metagenomic mode requires a model bank: pass --bank/--load-bank PATH, \
             set STARTLE_BANK, or download the default bank from {DEFAULT_BANK_DOI}"
        )
    }
}

fn bank_options_for_run(
    prepared: &predict::PreparedBank,
    use_meta_defaults: bool,
    gc_window: Option<f64>,
    adapt_prior: Option<f64>,
    closed: bool,
    topology: Topology,
    threads: usize,
) -> predict::BankOptions {
    let defaults = if use_meta_defaults {
        predict::BankOptions::meta_default()
    } else {
        predict::BankOptions {
            screen_top: Some(predict::META_SCREEN_TOP),
            adapt_rounds: predict::META_ADAPT_ROUNDS,
            ..Default::default()
        }
    };
    let (adapt, adapt_prior_genes) = match adapt_prior {
        Some(p) if p <= 0.0 => (false, None),
        Some(p) => (true, Some(p)),
        None => (defaults.adapt, defaults.adapt_prior_genes),
    };
    predict::BankOptions {
        gc_window: gc_window.or(prepared.gc_window()).or(defaults.gc_window),
        screen_top: defaults.screen_top,
        adapt,
        adapt_prior_genes,
        adapt_rounds: defaults.adapt_rounds,
        closed,
        topology,
        threads,
    }
}

fn log_verbose_bank_choices(contigs: &[Contig], choices: &[predict::BankChoice]) {
    for (c, ch) in contigs.iter().zip(choices) {
        log!(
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

fn calls_from_bank_results(pred_genes: Vec<Vec<predict::Scored>>, choices: &[predict::BankChoice]) -> Calls {
    let contig_tables = choices.iter().map(|ch| ch.table).collect();
    let (genes, scores) = split_scores(pred_genes);
    Calls {
        genes,
        scores: Some(scores),
        contig_tables,
        missing: vec![],
        rounds: vec![],
        model: None,
        heterogeneity: None,
        header_comments: vec![],
        flags: vec![],
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bank_mode(
    contigs: &[Contig],
    seqs: &[&[u8]],
    prepared: &predict::PreparedBank,
    use_meta_defaults: bool,
    gc_window: Option<f64>,
    adapt_prior: Option<f64>,
    closed: bool,
    topology: Topology,
    threads: usize,
    verbose: bool,
) -> Result<Calls> {
    let opts = bank_options_for_run(prepared, use_meta_defaults, gc_window, adapt_prior, closed, topology, threads);
    let (pred_genes, choices) = predict::predict_with_prepared_bank(seqs, prepared, opts)?;
    if verbose {
        log_verbose_bank_choices(contigs, &choices);
    }
    Ok(calls_from_bank_results(pred_genes, &choices))
}

fn run_genomics_mode(
    model: Model,
    table: Table,
    seqs: &[&[u8]],
    given: Option<&[Vec<StopSite>]>,
    max_rounds: usize,
    gopts: predict::GenomicsOptions,
    verbose: bool,
) -> Result<Calls> {
    match table {
        Table::Fixed(id) => Ok(call_genes(model, &GeneticCode::new(id)?, seqs, given, max_rounds, gopts)),
        Table::Choose11Or4 => {
            let calls_11 = call_genes(model, &GeneticCode::new(11)?, seqs, None, max_rounds, gopts);
            let choice = startle::recoding::choose_11_or_4(seqs, &calls_11.genes, gopts.topology);
            let density_11 = startle::coding_density(seqs, &calls_11.genes);
            let (mut calls, density_4) = if choice.table == 4 {
                let calls_4 = call_genes(model, &GeneticCode::new(4)?, seqs, None, max_rounds, gopts);
                let d = startle::coding_density(seqs, &calls_4.genes);
                (calls_4, format!("{d:.4}"))
            } else {
                (calls_11, "NA".to_string())
            };
            let note = format!(
                "translation table {} chosen from 11,4: {} density_11={density_11:.4} density_4={density_4}",
                choice.table,
                choice.describe()
            );
            calls.header_comments.push(note.clone());
            if verbose {
                log!("startle: {note}");
            }
            if choice.mixed {
                calls.flags.push((
                    "mixed_code".to_string(),
                    format!(
                        "coding continues past TGA on part of the genome only (posterior share of bases {:.3}): \
                         genes called with table {}, that of the majority",
                        choice.evidence.mixed_share_4, choice.table
                    ),
                ));
            }
            Ok(calls)
        }
    }
}

fn call_genes(
    model: Model,
    code: &GeneticCode,
    seqs: &[&[u8]],
    given: Option<&[Vec<StopSite>]>,
    max_rounds: usize,
    gopts: predict::GenomicsOptions,
) -> Calls {
    let table = code.id;
    match model {
        Model::Longest | Model::Atg => {
            let rule = if matches!(model, Model::Longest) { StartRule::Longest } else { StartRule::Atg };
            let (genes, missing) = match given {
                None => {
                    let weights: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
                    let gs = startle::parallel::map_weighted(&weights, gopts.threads, |i| {
                        let mut gs = baseline::predict(seqs[i], code, rule, gopts.topology);
                        if gopts.closed {
                            gs.retain(|g| !g.partial_5p && !g.partial_3p);
                        }
                        gs
                    });
                    (gs, vec![])
                }
                Some(given) => {
                    seqs.iter().zip(given).map(|(s, g)| baseline::predict_at_stops(s, code, rule, g, gopts.topology)).unzip()
                }
            };
            Calls {
                genes,
                scores: None,
                contig_tables: vec![table; seqs.len()],
                missing,
                rounds: vec![],
                model: None,
                heterogeneity: None,
                header_comments: vec![],
                flags: vec![],
            }
        }
        _ => {
            let features = model.features();
            let (prediction, missing) = match given {
                None => (predict::predict_with_options(seqs, code, features, max_rounds, gopts), vec![]),
                Some(given) => predict::predict_at_stops(seqs, code, given, features, max_rounds, gopts.topology),
            };
            let flags = weak_model_flag(&prediction, seqs).into_iter().collect();
            let (genes, scores) = split_scores(prediction.genes);
            Calls {
                flags,
                genes,
                scores: Some(scores),
                contig_tables: vec![table; seqs.len()],
                missing,
                rounds: prediction.rounds,
                model: prediction.model,
                heterogeneity: prediction.heterogeneity,
                header_comments: vec![],
            }
        }
    }
}

fn write_faa(
    path: &Path,
    contigs: &[Contig],
    genes: &[Vec<Gene>],
    contig_tables: &[u8],
    include_stop: bool,
    threads: usize,
) -> Result<()> {
    let mut out = startle::create_output(Some(path))?;
    if threads <= 1 || contigs.len() <= 1 {
        let mut codes: BTreeMap<u8, GeneticCode> = BTreeMap::new();
        for (i, c) in contigs.iter().enumerate() {
            let tbl = contig_tables.get(i).copied().unwrap_or(11);
            let code = match codes.entry(tbl) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => e.insert(GeneticCode::new(tbl)?),
            };
            startle::write_proteins(&mut out, c, i + 1, &genes[i], code, include_stop)?;
        }
    } else {
        let n_chunks = (threads * 4).min(contigs.len());
        let chunk_size = contigs.len().div_ceil(n_chunks);
        let n_chunks = contigs.len().div_ceil(chunk_size);
        let chunks: Vec<Result<Vec<u8>>> = startle::parallel::map_indexed(n_chunks, threads, |ci| {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(contigs.len());
            let mut codes: BTreeMap<u8, GeneticCode> = BTreeMap::new();
            let mut buf = Vec::new();
            for (j, c) in contigs[start..end].iter().enumerate() {
                let i = start + j;
                let tbl = contig_tables.get(i).copied().unwrap_or(11);
                let code = match codes.entry(tbl) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(e) => e.insert(GeneticCode::new(tbl)?),
                };
                startle::write_proteins(&mut buf, c, i + 1, &genes[i], code, include_stop)?;
            }
            Ok(buf)
        });
        for chunk in chunks {
            out.write_all(&chunk?)?;
        }
    }
    out.finish()?;
    Ok(())
}

fn write_fna(path: &Path, contigs: &[Contig], genes: &[Vec<Gene>], threads: usize) -> Result<()> {
    let mut out = startle::create_output(Some(path))?;
    if threads <= 1 || contigs.len() <= 1 {
        for (i, c) in contigs.iter().enumerate() {
            startle::write_nucleotides(&mut out, c, i + 1, &genes[i])?;
        }
    } else {
        let n_chunks = (threads * 4).min(contigs.len());
        let chunk_size = contigs.len().div_ceil(n_chunks);
        let n_chunks = contigs.len().div_ceil(chunk_size);
        let chunks: Vec<Result<Vec<u8>>> = startle::parallel::map_indexed(n_chunks, threads, |ci| {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(contigs.len());
            let mut buf = Vec::new();
            for (j, c) in contigs[start..end].iter().enumerate() {
                let i = start + j;
                startle::write_nucleotides(&mut buf, c, i + 1, &genes[i])?;
            }
            Ok(buf)
        });
        for chunk in chunks {
            out.write_all(&chunk?)?;
        }
    }
    out.finish()?;
    Ok(())
}

fn write_contig_stats(path: &Path, contigs: &[Contig], het: &startle::heterogeneity::Heterogeneity) -> Result<()> {
    let mut w = startle::create_output(Some(path))?;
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
    w.finish()?;
    Ok(())
}

/// Warnings about stops given with `--stops` that give no gene.
fn unmatched_stop_warnings(
    contigs: &[Contig],
    missing: &[Vec<StopSite>],
    contig_tables: &[u8],
    extra: Option<&std::collections::HashMap<String, Vec<StopSite>>>,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let mut unmatched = 0;
    for (i, c) in contigs.iter().enumerate() {
        if let Some(s) = missing.get(i).and_then(|m| m.first()) {
            let tbl = contig_tables.get(i).copied().unwrap_or(11);
            warnings.push(format!(
                "{} stop(s) on {} give no gene (no stop codon there in table {tbl}, \
                 or no start codon upstream), e.g. {} {}",
                missing[i].len(),
                c.id,
                s.strand.as_str(),
                s.pos
            ));
            unmatched += missing[i].len();
        }
    }
    if let Some(stops) = extra {
        let mut ids: Vec<_> = stops.keys().collect();
        ids.sort();
        for id in ids {
            warnings.push(format!("{} stop(s) on {id}, which is not in the input", stops[id].len()));
            unmatched += stops[id].len();
        }
        if unmatched > 0 {
            warnings.push(format!("{unmatched} stop(s) in total give no gene"));
        }
    }
    warnings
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

/// The genes of each contig and their scores, apart.
fn split_scores(contigs: Vec<Vec<predict::Scored>>) -> (Vec<Vec<Gene>>, Vec<Vec<f64>>) {
    contigs.into_iter().map(|genes| genes.into_iter().map(|s| (s.gene, s.score)).unzip()).unzip()
}
