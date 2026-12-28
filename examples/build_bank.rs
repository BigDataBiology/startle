//! Build a `startle-bank v1` file by pooling clusters of saved `startle-model v1`
//! files.
//!
//! Usage:
//!   cargo run --release --example build_bank -- OUTPUT.bank CLUSTER_SPEC.tsv
//!
//! CLUSTER_SPEC.tsv has two tab-separated columns (no header):
//!   cluster_name<TAB>path/to/member.model
//! Members with the same `cluster_name` are pooled via `TrainedModel::pool`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use startle::{TrainedBank, TrainedModel};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        bail!("usage: build_bank OUTPUT.bank CLUSTER_SPEC.tsv");
    }
    let out_path = PathBuf::from(&args[0]);
    let spec_path = PathBuf::from(&args[1]);
    let f = File::open(&spec_path).with_context(|| format!("cannot open {}", spec_path.display()))?;
    let mut clusters: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for (i, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 2 {
            bail!("line {}: expected 2 tab-separated fields", i + 1);
        }
        clusters.entry(parts[0].to_string()).or_default().push(PathBuf::from(parts[1]));
    }
    let mut models = Vec::with_capacity(clusters.len());
    for (name, paths) in clusters {
        let loaded: Vec<TrainedModel> = paths.iter().map(|p| startle::load_model(p)).collect::<Result<_>>()?;
        let pooled = TrainedModel::pool(&loaded).with_context(|| format!("pooling cluster {name}"))?;
        models.push((name, pooled));
    }
    let bank = TrainedBank { comment: None, gc_window: None, models };
    startle::save_bank(&bank, &out_path)?;
    eprintln!("wrote {} cluster models to {}", bank.models.len(), out_path.display());
    Ok(())
}
