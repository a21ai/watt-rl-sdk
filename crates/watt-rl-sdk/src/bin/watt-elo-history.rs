//! Chain-linked Elo history for exporters (Dagny's Grafana exporter), and lockbox backfills.
//!
//! ```text
//! watt-elo-history <project> <model> [--dir <lineage_dir>]
//!     -> JSON {"project","model","points":[...],"annotations":[...]}
//! watt-elo-history backfill <project> <model> <capability> <first_gen_on_new>
//!     <old_lockbox> <new_lockbox> <incumbent_score_new> [notes] [--dir <lineage_dir>]
//! ```
//!
//! The lineage dir defaults to `$AREA21_LINEAGE_DIR` or `~/.area21/lineage`.

use std::path::PathBuf;
use std::process::ExitCode;

use watt_rl_sdk::{
    backfill_rebaseline, fleet_lineage_dir, project_elo_history_from, RebaselineBackfill,
};

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = fleet_lineage_dir();
    if let Some(i) = args.iter().position(|a| a == "--dir") {
        let Some(d) = args.get(i + 1).cloned() else {
            eprintln!("--dir needs a path");
            return ExitCode::from(2);
        };
        dir = PathBuf::from(d);
        args.drain(i..=i + 1);
    }
    match args.first().map(String::as_str) {
        Some("backfill") if args.len() >= 8 => {
            let (Ok(first_gen), Ok(score)) = (args[4].parse::<u64>(), args[7].parse::<f64>())
            else {
                eprintln!("first_gen_on_new must be an integer and incumbent_score_new a number");
                return ExitCode::from(2);
            };
            let notes = args.get(8).map_or("backfill", String::as_str);
            let b = RebaselineBackfill {
                project: &args[1],
                model: &args[2],
                capability: &args[3],
                first_generation_on_new: first_gen,
                old_lockbox: &args[5],
                new_lockbox: &args[6],
                incumbent_score_new: score,
                notes,
            };
            match backfill_rebaseline(&dir, &b) {
                Ok(Some(r)) => {
                    println!("{}", r.to_json_line());
                    ExitCode::SUCCESS
                }
                Ok(None) => {
                    println!("already backfilled");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("backfill failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(p) if p != "backfill" && args.len() == 2 => {
            println!("{}", project_elo_history_from(&dir, p, &args[1]).to_json());
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!(
                "usage: watt-elo-history <project> <model> [--dir D]\n       \
                 watt-elo-history backfill <project> <model> <capability> <first_gen_on_new> \
                 <old_lockbox> <new_lockbox> <incumbent_score_new> [notes] [--dir D]"
            );
            ExitCode::from(2)
        }
    }
}
