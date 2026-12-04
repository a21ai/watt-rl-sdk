//! `watt-eval`: project eval tooling (evals stay with the projects; Watt stores the results).
//!
//! ```text
//! watt-eval seal <project> <capability> <split_def> <shard>... [--keep-local]
//!     seal a lockbox once in R2 under its version id; prints the manifest ArtifactRef JSON
//! watt-eval fetch <version_id>
//!     pull a sealed lockbox by version id into the sha256 cache; prints `name<TAB>path` lines
//! watt-eval history <project> <model> [--local]
//!     chain-linked Elo history from Watt's ledger (or the local spool with --local)
//! watt-eval compare <project> <model> <run_a> <run_b> [--local]
//!     per-capability comparison of two runs' ledger rows (strict beat, delta)
//! watt-eval promote <spec.json> [--store <champion_dir>] [--no-post]
//!     run promote_generation for an eval spec and post the EvalReport + PromotionEvent
//! watt-eval flush <project>
//!     deliver spooled events and unsent local ledger rows to Watt
//! ```
//!
//! Environment: `WATT_BASE_URL` / `WATT_API_KEY` (or `~/.config/watt/watt-eval.key`) for
//! Watt, `WATT_R2_*` (or `~/.config/watt/r2.env`) for R2.

use std::path::PathBuf;
use std::process::ExitCode;

use serde::Deserialize;
use watt_client::{ContentStore, R2Config, WattConfig, WattControlClient};
use watt_rl_sdk::wire::{
    self, EvalKind, EvalReport, LedgerRow, PromotionCapability, PromotionEvent,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("seal") => seal(&args[1..]),
        Some("fetch") => fetch(&args[1..]),
        Some("history") => history(&args[1..]),
        Some("compare") => compare(&args[1..]),
        Some("promote") => promote(&args[1..]),
        Some("flush") => flush(&args[1..]),
        _ => Err(USAGE.to_string()),
    };
    match result {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("watt-eval: {e}");
            ExitCode::FAILURE
        }
    }
}

const USAGE: &str =
    "usage: watt-eval seal|fetch|history|compare|promote|flush ... (see `watt-eval` docs)";

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn positional(args: &[String]) -> Vec<&str> {
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
            continue;
        }
        if a == "--store" {
            skip = true;
            continue;
        }
        if !a.starts_with("--") {
            out.push(a.as_str());
        }
    }
    out
}

fn store() -> Result<ContentStore, String> {
    Ok(ContentStore::new(R2Config::from_env()?))
}

fn control() -> Result<WattControlClient, String> {
    Ok(WattControlClient::new(&WattConfig::from_env(Some(
        "watt-eval",
    ))?))
}

fn seal(args: &[String]) -> Result<String, String> {
    let p = positional(args);
    if p.len() < 4 {
        return Err("seal <project> <capability> <split_def> <shard>... [--keep-local]".into());
    }
    let shards: Vec<PathBuf> = p[3..].iter().map(PathBuf::from).collect();
    let (manifest, r) =
        store()?.seal_lockbox(p[0], p[1], &shards, p[2], !flag(args, "--keep-local"))?;
    Ok(format!(
        "{{\"version_id\":\"{}\",\"manifest\":{}}}",
        manifest.version_id,
        r.to_json()
    ))
}

fn fetch(args: &[String]) -> Result<String, String> {
    let p = positional(args);
    let id = p.first().ok_or("fetch <version_id>")?;
    let (_, shards) = store()?.fetch_lockbox(id)?;
    Ok(shards
        .iter()
        .map(|(n, path)| format!("{n}\t{}", path.display()))
        .collect::<Vec<_>>()
        .join("\n"))
}

fn rows(project: &str, model: &str, local: bool) -> Result<Vec<LedgerRow>, String> {
    if local {
        Ok(watt_rl_sdk::read_ledger_rows_from(
            &watt_rl_sdk::fleet_lineage_dir(),
            project,
        ))
    } else {
        control()?.fetch_ledger(project, Some(model))
    }
}

fn history(args: &[String]) -> Result<String, String> {
    let p = positional(args);
    let [project, model, ..] = p.as_slice() else {
        return Err("history <project> <model> [--local]".into());
    };
    Ok(wire::elo_history(
        project,
        model,
        &rows(project, model, flag(args, "--local"))?,
    )
    .to_json())
}

fn compare(args: &[String]) -> Result<String, String> {
    let p = positional(args);
    let [project, model, a, b, ..] = p.as_slice() else {
        return Err("compare <project> <model> <run_a> <run_b> [--local]".into());
    };
    let all = rows(project, model, flag(args, "--local"))?;
    let of = |run: &str| -> Vec<&LedgerRow> {
        all.iter()
            .filter(|r| r.kind == wire::LedgerKind::Experiment && r.run_id.as_deref() == Some(run))
            .collect()
    };
    let (ra, rb) = (of(a), of(b));
    if ra.is_empty() || rb.is_empty() {
        return Err(format!("no experiment rows for `{a}` and/or `{b}`"));
    }
    let mut out =
        String::from("capability\tmetric\trun_a\trun_b\tdelta\tb_strictly_beats_a\tsame_lockbox\n");
    for x in &ra {
        let Some(y) = rb.iter().find(|y| y.capability == x.capability) else {
            continue;
        };
        let (sa, sb) = (x.score.unwrap_or(f64::NAN), y.score.unwrap_or(f64::NAN));
        let dir = y.direction.unwrap_or(wire::Direction::HigherIsBetter);
        let beats = watt_rl_sdk::strictly_beats(sb, Some(sa), dir.into());
        out.push_str(&format!(
            "{}\t{}\t{sa}\t{sb}\t{}\t{beats}\t{}\n",
            x.capability,
            y.metric_desc.as_deref().unwrap_or(""),
            sb - sa,
            x.lockbox.is_some() && x.lockbox == y.lockbox
        ));
    }
    Ok(out.trim_end().to_string())
}

#[derive(Deserialize)]
struct CapSpec {
    name: String,
    metric: String,
    direction: String,
    #[serde(default)]
    status: Option<String>,
    anchor: f64,
    #[serde(default)]
    ceiling: Option<f64>,
}

#[derive(Deserialize)]
struct EvalSpecCap {
    capability: String,
    candidate: f64,
    #[serde(default)]
    incumbent: Option<f64>,
    #[serde(default)]
    live_baseline: Option<(String, f64)>,
    #[serde(default)]
    lockbox_hash: Option<u64>,
}

/// `watt-eval promote` input.
#[derive(Deserialize)]
struct PromoteSpec {
    project: String,
    model: String,
    #[serde(default)]
    primary: Option<String>,
    capabilities: Vec<CapSpec>,
    evals: Vec<EvalSpecCap>,
    /// Local candidate checkpoint (uploaded content-addressed before the decision).
    candidate: PathBuf,
    run_id: String,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    arch: Option<String>,
}

fn promote(args: &[String]) -> Result<String, String> {
    use watt_rl_sdk::{
        AutoRetrainConfig, CapabilityEval, CapabilitySpec, ChampionStore, GenerationCandidate,
        LiveStatus, MetricDirection, ModelId, ProjectModel,
    };
    let p = positional(args);
    let path = p
        .first()
        .ok_or("promote <spec.json> [--store <dir>] [--no-post]")?;
    let spec: PromoteSpec = serde_json::from_str(
        &std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?,
    )
    .map_err(|e| format!("parse {path}: {e}"))?;
    let caps: Vec<CapabilitySpec> = spec
        .capabilities
        .iter()
        .map(|c| {
            let s = CapabilitySpec::new(
                &c.name,
                &c.metric,
                MetricDirection::parse_str(&c.direction),
                c.status
                    .as_deref()
                    .and_then(LiveStatus::parse_str)
                    .unwrap_or(LiveStatus::Shadow),
                c.anchor,
            );
            match c.ceiling {
                Some(v) => s.with_ceiling(v),
                None => s,
            }
        })
        .collect();
    let mut model = ProjectModel::new(ModelId::new(&spec.project, &spec.model), caps);
    if let Some(pr) = &spec.primary {
        model = model.with_primary(pr);
    }
    let evals: Vec<CapabilityEval> = spec
        .evals
        .iter()
        .map(|e| {
            let mut ev = CapabilityEval::new(&e.capability, e.candidate);
            ev.incumbent = e.incumbent;
            if let Some((n, s)) = &e.live_baseline {
                ev = ev.with_live_baseline(n, *s);
            }
            ev.lockbox_hash = e.lockbox_hash;
            ev
        })
        .collect();
    let bytes = std::fs::read(&spec.candidate).map_err(|e| format!("read candidate: {e}"))?;
    let post = !flag(args, "--no-post");
    let client = if post { Some(control()?) } else { None };
    let remote = match &client {
        Some(c) => Some(c.fetch_ledger(&spec.project, Some(&spec.model))?),
        None => None,
    };
    let lineage = watt_rl_sdk::fleet_lineage_dir();
    let store_dir = opt(args, "--store").map_or_else(
        || lineage.join("champions").join(&spec.project),
        PathBuf::from,
    );
    let champ = ChampionStore::open(&store_dir).map_err(|e| e.to_string())?;
    let cfg = AutoRetrainConfig::default_for(&spec.project, "");
    let decision = champ
        .promote_generation(
            &cfg,
            &GenerationCandidate {
                model: &model,
                bytes: &bytes,
                arch: spec.arch.as_deref(),
                run_id: &spec.run_id,
                job_id: spec.job_id.as_deref(),
                evals: &evals,
                gate: None,
                lineage_dir: &lineage,
                decision_gates: None,
                ledger_rows: remote.as_deref(),
            },
        )
        .map_err(|e| e.to_string())?;
    let summary = format!(
        "{{\"outcome\":\"{:?}\",\"generation\":{},\"display_name\":\"{}\",\"project_elo\":{}}}",
        decision.outcome, decision.generation, decision.display_name, decision.project_elo
    );
    if let Some(c) = client {
        let now = now_ms();
        let champion = match store() {
            Ok(s) if decision.verdict == watt_rl_sdk::ExperimentVerdict::Promoted => {
                Some(s.put_bytes(&bytes, wire::ArtifactKind::Model)?)
            }
            _ => None,
        };
        let mut report = EvalReport::new(
            &spec.project,
            &spec.model,
            &spec.run_id,
            EvalKind::Lockbox,
            now,
        );
        report.rows = decision
            .records
            .iter()
            .map(watt_rl_sdk::ExperimentRecord::to_ledger_row)
            .collect();
        report.candidate.clone_from(&champion);
        c.post_eval(&report)?;
        let event = PromotionEvent {
            schema: wire::WIRE_SCHEMA_VERSION,
            ts_ms: now,
            project: spec.project.clone(),
            model: spec.model.clone(),
            run_id: spec.run_id.clone(),
            job_id: spec.job_id.clone(),
            outcome: outcome_wire(&decision.outcome),
            verdict: decision.verdict.into(),
            generation: decision.generation,
            display_name: decision.display_name.clone(),
            arch: decision.arch.clone(),
            project_elo: decision.project_elo,
            champion,
            capabilities: decision
                .capabilities
                .iter()
                .map(|d| PromotionCapability {
                    capability: d.capability.clone(),
                    bar: d.bar,
                    candidate: d.candidate,
                    beat: d.beat,
                    regressed: d.regressed,
                    lockbox: None,
                    lcb: d.lcb.as_ref().map(|l| f64::from(l.lcb)),
                })
                .collect(),
            capability_elos: Vec::new(),
            manifest: None,
        };
        c.post_promotion(&event)?;
        c.flush_ledger(&lineage, &spec.project)?;
    }
    Ok(summary)
}

fn outcome_wire(o: &watt_rl_sdk::PromoteOutcome) -> wire::PromotionOutcome {
    use watt_rl_sdk::PromoteOutcome as P;
    match o {
        P::Promoted { .. } => wire::PromotionOutcome::Promoted,
        P::RejectedDidNotBeatChampion => wire::PromotionOutcome::RejectedDidNotBeatChampion,
        P::RejectedLockboxGate => wire::PromotionOutcome::RejectedLockboxGate,
        P::RejectedLiveGuard => wire::PromotionOutcome::RejectedLiveGuard,
        P::Held => wire::PromotionOutcome::Held,
        P::Unseeded => wire::PromotionOutcome::Unseeded,
    }
}

fn flush(args: &[String]) -> Result<String, String> {
    let p = positional(args);
    let project = p.first().ok_or("flush <project>")?;
    let c = control()?;
    let events = c.flush_spool()?;
    let rows = c.flush_ledger(&watt_rl_sdk::fleet_lineage_dir(), project)?;
    Ok(format!(
        "delivered {events} spooled events and {rows} ledger rows"
    ))
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}
