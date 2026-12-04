//! `watt-rl`: the researcher CLI. A thin client: it reads the project's declared spec and its
//! tape (local shards or Watt) and calls Watt APIs. Training, evaluation and promotion only
//! happen in Watt jobs; nothing here trains or promotes.
//!
//! ```text
//! watt-rl data      --tape <dir> --spec <spec.json>
//! watt-rl timeline  --tape <dir> --spec <spec.json> <entity>
//! watt-rl outcome try --tape <dir> --spec <spec.json> '<query>'
//! watt-rl runs      <project> [--model M]
//! watt-rl compare   <project> <run_a> <run_b> [--model M]
//! watt-rl status    <project>
//! watt-rl try       <project> --outcome 'name=<query>' [--reward 'act=<query>']
//! watt-rl train     <project> --model M [--jobs N]   (until Watt auto-trains on sync)
//! watt-rl backtest  <project> <outcome>
//! watt-rl sim       <project> [--episodes N]
//! watt-rl audit     <project> <outcome>
//! watt-rl relabel   <project> <event_ref> <value> --reason '...'
//! watt-rl rollback  <project> <generation>
//! watt-rl export    <project> --sample N
//! ```
//! Every command prints JSON with `--json`.

use std::collections::BTreeMap;
use std::process::ExitCode;

use watt_client::WattConfig;
use watt_rl_sdk::schema::outcome::{EventAccess, Query};
use watt_rl_sdk::schema::score::{CompiledSpec, HeadLabels, SlotEvent};
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};

const USAGE: &str = "usage: watt-rl data|timeline|outcome try|runs|compare|status|try|train|backtest|sim|audit|relabel|rollback|export ... (see the module docs)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("watt-rl: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<String, String> {
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("data") => data(rest),
        Some("timeline") => timeline(rest),
        Some("outcome") if rest.first().map(String::as_str) == Some("try") => {
            outcome_try(&rest[1..])
        }
        Some("runs") => runs(rest),
        Some("compare") => compare(rest),
        Some("status") => get(&format!("/v1/projects/{}", pos(rest, 0)?)),
        Some("try") => try_spec(rest),
        Some("train") => train(rest),
        Some("backtest") => post(
            &format!("/v1/projects/{}/backtest", pos(rest, 0)?),
            &format!("{{\"outcome\":{}}}", js(pos(rest, 1)?)),
        ),
        Some("sim") => post(
            &format!("/v1/projects/{}/sim", pos(rest, 0)?),
            &format!(
                "{{\"episodes\":{}}}",
                opt(rest, "--episodes").unwrap_or_else(|| "100".into())
            ),
        ),
        Some("audit") => get(&format!(
            "/v1/projects/{}/audit?outcome={}",
            pos(rest, 0)?,
            pos(rest, 1)?
        )),
        Some("relabel") => post(
            "/v1/rl/corrections",
            &format!(
                "{{\"project\":{},\"target\":{},\"value\":{},\"reason\":{}}}",
                js(pos(rest, 0)?),
                js(pos(rest, 1)?),
                pos(rest, 2)?
                    .parse::<f64>()
                    .map_err(|_| "value must be a number")?,
                js(&opt(rest, "--reason").ok_or("--reason is required")?)
            ),
        ),
        Some("rollback") => post(
            &format!("/v1/projects/{}/rollback", pos(rest, 0)?),
            &format!(
                "{{\"generation\":{}}}",
                pos(rest, 1)?
                    .parse::<u64>()
                    .map_err(|_| "generation must be a number")?
            ),
        ),
        Some("export") => get(&format!(
            "/v1/projects/{}/export?sample={}",
            pos(rest, 0)?,
            opt(rest, "--sample").unwrap_or_else(|| "1000".into())
        )),
        _ => Err(USAGE.to_string()),
    }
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
        } else if a.starts_with("--") {
            skip = !matches!(a.as_str(), "--json");
        } else {
            out.push(a.as_str());
        }
    }
    out
}

fn pos(args: &[String], i: usize) -> Result<&str, String> {
    positional(args)
        .get(i)
        .copied()
        .ok_or_else(|| USAGE.to_string())
}

fn js(s: &str) -> String {
    let mut out = String::new();
    watt_rl_sdk::schema::json::push_str(&mut out, s);
    out
}

// ------------------------------------------------------------------------------- Watt APIs

fn http(method: &str, path: &str, body: Option<&str>) -> Result<String, String> {
    let cfg = WattConfig::from_env(Some("watt-rl"))?;
    let url = format!("{}{path}", cfg.base_url.trim_end_matches('/'));
    let req = cfg
        .agent()
        .request(method, &url)
        .set("Authorization", &format!("Bearer {}", cfg.api_key));
    let resp = match body {
        Some(b) => req.set("Content-Type", "application/json").send_string(b),
        None => req.call(),
    };
    match resp {
        Ok(r) => r.into_string().map_err(|e| format!("{method} {url}: {e}")),
        Err(ureq::Error::Status(code, r)) => Err(format!(
            "{method} {url}: HTTP {code}: {}",
            r.into_string().unwrap_or_default()
        )),
        Err(e) => Err(format!("{method} {url}: {e}")),
    }
}

fn get(path: &str) -> Result<String, String> {
    http("GET", path, None)
}

fn post(path: &str, body: &str) -> Result<String, String> {
    http("POST", path, Some(body))
}

fn model_q(args: &[String]) -> String {
    opt(args, "--model").map_or_else(String::new, |m| format!("?model={m}"))
}

fn runs(args: &[String]) -> Result<String, String> {
    get(&format!(
        "/v1/projects/{}/experiments{}",
        pos(args, 0)?,
        model_q(args)
    ))
}

fn compare(args: &[String]) -> Result<String, String> {
    let (p, a, b) = (pos(args, 0)?, pos(args, 1)?, pos(args, 2)?);
    let rows = watt_rl_sdk::schema::control::parse_ledger_rows(&get(&format!(
        "/v1/projects/{p}/experiments{}",
        model_q(args)
    ))?)
    .map_err(|e| e.to_string())?;
    let score = |run: &str| -> BTreeMap<String, f64> {
        rows.iter()
            .filter(|r| r.run_id.as_deref() == Some(run))
            .filter_map(|r| Some((r.capability.clone(), r.score?)))
            .collect()
    };
    let (sa, sb) = (score(a), score(b));
    let mut out = String::from("[");
    for (i, (cap, va)) in sa.iter().enumerate() {
        let vb = sb.get(cap).copied();
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"outcome\":{},\"a\":{va},\"b\":{},\"delta\":{}}}",
            js(cap),
            vb.map_or("null".into(), |v| v.to_string()),
            vb.map_or("null".into(), |v| (v - va).to_string())
        ));
    }
    out.push(']');
    Ok(out)
}

/// Submit the planner's best jobs for the model's latest dataset (`/plan`, or planned locally
/// from the latest `DatasetEvent` when Watt has no plan yet). Prints the job ids.
fn train(args: &[String]) -> Result<String, String> {
    use watt_rl_sdk::planner;
    let p = pos(args, 0)?;
    let model = opt(args, "--model").ok_or("--model is required")?;
    let jobs: usize = opt(args, "--jobs").map_or(Ok(1), |n| n.parse().map_err(|_| "--jobs N"))?;
    let cfg = WattConfig::from_env(Some("watt-rl"))?;
    let control = watt_client::WattControlClient::new(&cfg);
    let mut planned = control.fetch_plan(p, &model)?;
    if planned.is_empty() {
        let d = control
            .latest_dataset(p, &model)?
            .ok_or("no dataset yet: run the project's sync first")?;
        let spec = get(&format!("/v1/projects/{p}/spec"))?;
        let latency = ProjectSpec::from_json(&spec)
            .map_err(|e| e.to_string())?
            .latency_us;
        planned = planner::plan(&planner::base_job(&d, latency), &[], Some(&d));
    }
    let budget = planner::SweepBudget {
        max_jobs: jobs.max(1),
        ..planner::SweepBudget::default()
    };
    let train = watt_client::train::WattTrainClient::new(cfg);
    let mut ids = Vec::new();
    for pj in planner::select(&planned, budget) {
        let r = train.submit_train_job(&pj.job)?;
        ids.push(format!(
            "{{\"job_id\":{},\"name\":{}}}",
            js(r.key()),
            js(&pj.job.name)
        ));
    }
    Ok(format!("[{}]", ids.join(",")))
}

fn try_spec(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let mut edits = Vec::new();
    for (flag, kind) in [("--outcome", "outcome"), ("--reward", "reward")] {
        if let Some(e) = opt(args, flag) {
            let (name, query) = e.split_once('=').ok_or("edit as name=<query>")?;
            Query::parse(query)?;
            edits.push(format!(
                "{{\"kind\":\"{kind}\",\"name\":{},\"query\":{}}}",
                js(name),
                js(query)
            ));
        }
    }
    if edits.is_empty() {
        return Err("try needs --outcome or --reward".into());
    }
    post(
        &format!("/v1/projects/{p}/try"),
        &format!("{{\"edits\":[{}]}}", edits.join(",")),
    )
}

// ------------------------------------------------------------------------------- local tape

struct Tape {
    spec: CompiledSpec,
    /// Records per tenant in stream order: `(kind, ts, features)`.
    entities: BTreeMap<u32, Vec<(u16, i64, Vec<f32>)>>,
    end_ms: i64,
    dupes: usize,
    days: Vec<i64>,
}

fn load(args: &[String]) -> Result<Tape, String> {
    let spec_path = opt(args, "--spec").ok_or("--spec <spec.json> is required")?;
    let spec = ProjectSpec::from_json(
        &std::fs::read_to_string(&spec_path).map_err(|e| format!("{spec_path}: {e}"))?,
    )
    .map_err(|e| e.to_string())?
    .compile()
    .map_err(|e| e.to_string())?;
    let dir = opt(args, "--tape").ok_or("--tape <dir> is required")?;
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .map_err(|e| format!("{dir}: {e}"))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "wt02"))
        .collect();
    files.sort();
    let mut entities: BTreeMap<u32, Vec<(u16, i64, Vec<f32>)>> = BTreeMap::new();
    let (mut end_ms, mut dupes) = (i64::MIN, 0usize);
    let mut days = Vec::new();
    let mut obs = vec![0.0f32; spec.spec.events.obs_dim as usize];
    for f in &files {
        let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let mut r = Wt02ShardReader::new(&bytes).map_err(|e| e.to_string())?;
        while let Some(raw) = r.next_raw() {
            let rec = TapeRecordRef::decode(raw.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let n = rec.copy_features_into(&mut obs);
            obs[n..].fill(0.0);
            let evs = entities.entry(rec.tenant_id).or_default();
            if evs
                .last()
                .is_some_and(|l| l.0 == rec.stream_id && l.1 == rec.ts_ms && l.2 == obs)
            {
                dupes += 1;
            }
            evs.push((rec.stream_id, rec.ts_ms, obs.clone()));
            end_ms = end_ms.max(rec.ts_ms);
            let d = rec.ts_ms.div_euclid(86_400_000);
            if days.last() != Some(&d) && !days.contains(&d) {
                days.push(d);
            }
        }
    }
    days.sort_unstable();
    Ok(Tape {
        spec,
        entities,
        end_ms,
        dupes,
        days,
    })
}

fn slots<'a>(t: &'a Tape, evs: &'a [(u16, i64, Vec<f32>)]) -> Vec<SlotEvent<'a>> {
    evs.iter()
        .map(|(k, ts, f)| SlotEvent {
            schema: &t.spec.spec.events,
            kind: *k,
            ts_ms: *ts,
            features: f,
        })
        .collect()
}

fn data(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    let kinds = &t.spec.spec.events.kinds;
    let mut per_kind = vec![0usize; kinds.len()];
    let mut total = 0usize;
    for evs in t.entities.values() {
        for e in evs {
            total += 1;
            if let Some(c) = per_kind.get_mut(usize::from(e.0)) {
                *c += 1;
            }
        }
    }
    let gaps = t.days.windows(2).filter(|w| w[1] - w[0] > 1).count();
    let counts: Vec<String> = kinds
        .iter()
        .zip(&per_kind)
        .map(|(k, c)| format!("{}:{c}", js(k)))
        .collect();
    Ok(format!(
        "{{\"events\":{total},\"entities\":{},\"days\":{},\"day_gaps\":{gaps},\"dupes\":{},\"tape_end_ms\":{},\"per_kind\":{{{}}},\"schema_hash\":{}}}",
        t.entities.len(),
        t.days.len(),
        t.dupes,
        t.end_ms,
        counts.join(","),
        js(&t.spec.spec.events.schema_hash)
    ))
}

fn timeline(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    let entity: u64 = pos(args, 0)?
        .parse()
        .map_err(|_| "entity must be the numeric entity id")?;
    let tenant = watt_rl_sdk::mind::tenant_id(entity);
    let evs = t.entities.get(&tenant).ok_or("no events for that entity")?;
    let sl = slots(&t, evs);
    let labels = t.spec.labels(&sl, t.end_ms);
    let names = t.spec.spec.head_names();
    let mut out = String::from("[");
    for (i, e) in sl.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"ts_ms\":{},\"kind\":{}",
            e.ts_ms,
            js(e.kind())
        ));
        for (h, l) in names.iter().zip(&labels) {
            let v = match l {
                HeadLabels::Outcome(v) | HeadLabels::Rank(v) => v[i].map(|x| x.to_string()),
                HeadLabels::FactoredAct(v) => v[i]
                    .as_ref()
                    .map(|a| format!("{{\"choices\":{:?},\"reward\":{}}}", a.choices, a.reward)),
                HeadLabels::Act(v) => {
                    v[i].map(|a| format!("{{\"choice\":{},\"reward\":{}}}", a.choice, a.reward))
                }
            };
            out.push_str(&format!(
                ",{}:{}",
                js(h),
                v.unwrap_or_else(|| "null".into())
            ));
        }
        out.push('}');
    }
    out.push(']');
    Ok(out)
}

fn outcome_try(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    let q = Query::parse(pos(args, 0)?)?;
    let (mut defined, mut total, mut sum) = (0usize, 0usize, 0.0f64);
    let mut samples: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for (tenant, evs) in &t.entities {
        let sl = slots(&t, evs);
        out.clear();
        out.resize(sl.len(), None);
        q.evaluate(&sl, t.end_ms, &mut out);
        for (e, l) in sl.iter().zip(&out) {
            total += 1;
            if let Some(v) = l {
                defined += 1;
                sum += f64::from(*v);
                if samples.len() < 10 && (*v != 0.0 || samples.len() < 5) {
                    samples.push(format!(
                        "{{\"tenant\":{tenant},\"ts_ms\":{},\"kind\":{},\"value\":{v}}}",
                        e.ts_ms,
                        js(e.kind())
                    ));
                }
            }
        }
    }
    let mean = if defined > 0 {
        sum / defined as f64
    } else {
        f64::NAN
    };
    Ok(format!(
        "{{\"query\":{},\"value_type\":\"{:?}\",\"labelled\":{defined},\"events\":{total},\"coverage\":{},\"mean\":{},\"samples\":[{}]}}",
        js(&q.to_string()),
        q.value_type(),
        defined as f64 / total.max(1) as f64,
        if mean.is_finite() { mean.to_string() } else { "null".into() },
        samples.join(",")
    ))
}
