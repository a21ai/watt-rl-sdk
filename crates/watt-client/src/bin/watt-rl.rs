//! `watt-rl`: thin researcher CLI over Watt APIs, local tapes, and simulator cartridges.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread::sleep;
use std::time::{Duration, Instant};
use std::{env, fs};

use serde_json::{json, Value as JValue};
use watt_client::{cartridge, WattConfig, WattTransport};
use watt_rl_sdk::schema::field::WireObject as _;
use watt_rl_sdk::schema::json::{self, Value};
use watt_rl_sdk::schema::outcome::{label_warning, EventAccess, Query, ValueType};
use watt_rl_sdk::schema::score::{CompiledSpec, HeadLabels, SlotEvent, TapeEvent};
use watt_rl_sdk::schema::spec::{
    top_disagreements, FieldType, JobDisagreements, JobEval, OutcomeDef, ParamPrior, ProjectSpec,
};
use watt_rl_sdk::schema::view::{project_view, AbReadout, ProjectView};
use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};
use watt_rl_sdk::wire::{
    parse_ledger_rows, redact_reason, ArtifactRef, Direction, EloHistory, LedgerRow, ReasonClass,
    RollbackRequest, Verdict,
};

const COMMANDS: &[(&str, &str, &str)] = &[
    ("timeline", "--tape <dir> --spec <spec.json> <entity> | --list [--outcome 'name=<query>'] [--reward 'act=<query>']", "one entity's events with every head's label; --list: entity ids and counts; --outcome/--reward: preview spec edits"),
    ("relabel", "--tape <dir> --spec <spec.json> [--strict] [--outcome 'name=<query>'] [--reward 'act=<query>'] | --batch <scored.jsonl> [--out FILE] [--field NAME] [--entity-key KEY] [--strict]", "label counts per head under the spec, or apply a scored audit batch to an overlay JSONL (skipping null scores, validating finite numbers)"),
    ("cartridge publish", "<lib-path> --name <library> [--version V] [--triple T (this host: <os>-<arch>)] [--prefix P] [--spec <spec.json> ...]", "upload a cartridge build for one triple (direct R2 or presigned via Mission Control), write manifest last, verify sha256; --spec records obs_dims (--prefix overrides the spec's C-ABI symbol prefix)"),
    ("cartridge check", "<lib> | <project> [--model M] | --spec <spec.json> [--prefix P (watt_env; resolved: the spec's)] [--obs-dim D] [--act-sizes 3,2] [--param0 P] [--steps N (200)] [--seed S (0)]", "load a cartridge (local or resolved by name) and check symbols, obs width, NaNs, act sizes, and determinism (exit 1 on fail)"),
    ("champion pull", "<project> [--model M] [--out DIR (champions/<project>-<model>)]", "download and sha256-verify the current champion into DIR with its training spec (read-only)"),
    ("audit", "[<project>] <job|run> | --job <id> [--candidate NAME] | --eval <eval.json> [--top K (20)] [--outcome NAME] [--out <batch.jsonl>]", "a job's top lockbox disagreements, worst first (--out writes a ready-to-score JSONL batch)"),
    ("runs", "<project> [--model M] [--limit N (100; 0 = all)]", "ledger rows, with each row's reason"),
    ("compare", "<project> <run_a> <run_b> [--model M]", "per-capability score deltas of two runs (and ESS/support for act heads)"),
    ("status", "<project> [--model M]", "live view plus ProjectView (--json view), A/B readout, planner gate, and act support"),
    ("plan", "<project> [--model M]", "the planner's ranked candidate jobs"),
    ("elo", "<project> [--model M]", "chain-linked Elo history per generation"),
    ("try", "<project> [--model M] [--outcome 'name=<query>'] [--reward 'act=<query>'] [--curriculum 'name=center,lo,hi'] [--latency-us N] [--add-outcome 'name=<query>' [--quantiles 0.1,0.5,0.9]] [--drop-head NAME] [--follow | --wait] [--pause S (5)]", "train on an edited copy of the spec (operator rights; never promotes); --follow streams events; --wait blocks silently and prints a summary"),
    ("train", "<project> [--model M] [--candidates N] [--follow | --wait] [--pause S (5)] [--loop [--max N] [--pause S (60)] [--sync CMD | --no-sync]]", "start a training sweep (operator rights); --follow streams events; --wait blocks silently and prints a summary; --loop runs sweeps continuously"),
    ("planner", "<project> [--model M] [--set meta|heuristic --reason TEXT] [--candidates N]", "planner ranker, gate vs live, and A/B readout; --set/--candidates updates it (operator rights)"),
    ("rollback", "<project> <generation> --model M --reason TEXT", "point the champion back to a generation (operator rights; ledgered)"),
    ("sync", "<project>/<model> <rows.jsonl|wt02[.zst]|dir>.. [--overlay <labels.jsonl|dir>].. [--val-from-ms MS] [--lockbox-from-ms MS] [--append]", "fetch stored ProjectSpec, load JSONL rows or binary .wt02/.wt02.zst shards (plus optional --overlay merged by (entity, ts_ms), optional explicit --val-from-ms / --lockbox-from-ms chronological split boundaries, and optional --append for immutable historical shard reuse), build tape + lockbox, upload to R2, post DatasetEvent"),
    ("spec push", "<spec.json> [--platform P (linux-x86_64)] [--force]", "store a project spec in Watt (operator rights); refuses if trainer stamp lacks support unless --force"),
    ("spec check", "<spec.json> [--platform P (linux-x86_64)]", "check whether the deployed trainer capability stamp parses the spec"),
    ("spec build", "<project-crate-dir> [--out FILE] [--push]", "build and validate a project crate's spec (--print-spec); print, write --out, or --push"),
    ("schema fields", "", "wire keys this build reads and writes per wire object"),
    ("schema compat", "<writer.json> <reader.json>", "check whether reader accepts every wire key writer emits (exit 1 on mismatch)"),
    ("version", "", "this binary's git sha and build date (also --version)"),
];

const USAGE: &str = "usage: watt-rl <command> ... [--json]; watt-rl --help lists the commands";
const META_PROJECT: &str = "watt-meta";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let as_json = has(&args, "--json");
    if has(&args, "--help") || has(&args, "-h") {
        let cmd = args.first().map(String::as_str).filter(|c| {
            !c.starts_with('-') && COMMANDS.iter().any(|x| x.0.split(' ').next() == Some(*c))
        });
        let mut out = String::new();
        for (n, u, w) in COMMANDS
            .iter()
            .filter(|c| cmd.is_none_or(|k| Some(k) == c.0.split(' ').next()))
        {
            let _ = writeln!(out, "{}\n    {w}", format!("watt-rl {n} {u}").trim_end());
        }
        if cmd.is_none() {
            out.push_str("Every command takes --json (errors too: {\"error\":...} on stdout only, non-zero exit).\n");
        }
        emit(&out);
        return ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(out) if out.is_empty() => ExitCode::SUCCESS,
        Ok(out) => {
            let cmd = args.first().map_or("", String::as_str);
            emit(&if as_json {
                format!("{out}\n")
            } else {
                render(cmd, &out)
            });
            let fail = (cmd == "relabel" && has(&args, "--strict") && out.contains("\"warning\":"))
                || (cmd == "cartridge" && out.contains("\"pass\":false"))
                || ((cmd == "train" || cmd == "try")
                    && has(&args, "--wait")
                    && out.contains("\"ok\":false"));
            ExitCode::from(u8::from(fail))
        }
        Err(e) => {
            if as_json {
                emit(&format!("{}\n", json!({ "error": e })));
            } else {
                eprintln!("watt-rl: {e}");
            }
            ExitCode::FAILURE
        }
    }
}

fn emit(s: &str) {
    let _ = std::io::stdout().lock().write_all(s.as_bytes());
}

/// Insertion-order JSON object builder (preserves column order for `render`/`table`).
struct JObj(String);
impl JObj {
    fn new() -> Self {
        Self("{".into())
    }
    fn raw(&mut self, k: &str, v: &str) -> &mut Self {
        if self.0.len() > 1 {
            self.0.push(',');
        }
        let _ = write!(self.0, "{}:{v}", json!(k));
        self
    }
    fn f(&mut self, k: &str, v: impl serde::Serialize) -> &mut Self {
        let s = serde_json::to_string(&v).unwrap_or_else(|_| "null".into());
        self.raw(k, &s)
    }
    fn opt(&mut self, k: &str, v: Option<impl serde::Serialize>) -> &mut Self {
        if let Some(v) = v {
            self.f(k, v);
        }
        self
    }
    fn done(mut self) -> String {
        self.0.push('}');
        self.0
    }
}

macro_rules! jobj {
    ($($k:literal => $v:expr),* $(,)?) => {{
        let mut o = JObj::new();
        $(o.f($k, $v);)*
        o.done()
    }};
}

fn jarr(items: &[String]) -> String {
    format!("[{}]", items.join(","))
}
fn jarr_of<'a>(v: &'a JValue, k: &str) -> &'a [JValue] {
    v.get(k)
        .and_then(JValue::as_array)
        .map_or(&[], Vec::as_slice)
}
fn ctx<T>(c: impl std::fmt::Display, r: Result<T, impl std::fmt::Display>) -> Result<T, String> {
    r.map_err(|e| format!("{c}: {e}"))
}
fn has(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}
fn read_str(p: &str) -> Result<String, String> {
    ctx(p, fs::read_to_string(p))
}
fn parse_j(s: &str) -> Option<JValue> {
    serde_json::from_str(s).ok()
}
fn jstr<'a>(v: &'a JValue, k: &str) -> Option<&'a str> {
    v.get(k).and_then(JValue::as_str)
}
fn join_or(xs: &[&str], empty: &str) -> String {
    if xs.is_empty() {
        empty.into()
    } else {
        xs.join(", ")
    }
}
fn opt(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}
fn opt_num<T: std::str::FromStr>(args: &[String], name: &str, d: T) -> Result<T, String> {
    opt(args, name).map_or(Ok(d), |v| {
        v.parse()
            .map_err(|_| format!("{name} needs a number, got `{v}`"))
    })
}

fn run(args: &[String]) -> Result<String, String> {
    let rest = args.get(1..).unwrap_or(&[]);
    let sub = rest.first().map(String::as_str);
    match args.first().map(String::as_str) {
        Some("timeline") => timeline(rest),
        Some("relabel") => relabel(rest),
        Some("champion") if sub == Some("pull") => champion_pull(&rest[1..]),
        Some("cartridge") => match sub {
            Some("check") if env::var_os(CHECK_CHILD).is_some() => check_child(&rest[1..]),
            Some("check") => cartridge_check(&rest[1..]),
            Some("publish") => cartridge_publish(&rest[1..]),
            _ => Err("usage: watt-rl cartridge check|publish ...; watt-rl cartridge --help".into()),
        },
        Some("audit") => audit(rest),
        Some("runs") => runs(rest),
        Some("compare") => compare(rest),
        Some("status") => status(rest),
        Some("plan") => plan(rest),
        Some("elo") => elo(rest),
        Some("try") => try_spec(rest),
        Some("train") => train(rest),
        Some("rollback") => rollback(rest),
        Some("sync") => sync_cmd(rest),
        Some("spec") => match sub {
            Some(s @ ("push" | "check")) => {
                let spec = checked_spec(&read_str(pos(&rest[1..], 0)?)?)?;
                if s == "push" {
                    spec_push(&spec, &rest[1..])
                } else {
                    Ok(trainer_check(&spec.to_json(), &rest[1..])?
                        .to_value()
                        .to_string())
                }
            }
            Some("build") => spec_build(&rest[1..]),
            _ => Err(
                "usage: watt-rl spec push|check <spec.json> | spec build <project-crate-dir>"
                    .into(),
            ),
        },
        Some("planner") => planner(rest),
        Some("schema") => match sub {
            Some("fields") => Ok(watt_rl_sdk::wire::wire_fields_json()),
            Some("compat") => match watt_rl_sdk::wire::wire_compat(
                &read_str(pos(&rest[1..], 0)?)?,
                &read_str(pos(&rest[1..], 1)?)?,
            ) {
                Ok(()) => Ok(json!({ "compatible": true }).to_string()),
                Err(m) => Err(format!(
                    "the reader rejects what the writer writes (roll the reader out first): {}",
                    m.join(", ")
                )),
            },
            _ => Err(
                "usage: watt-rl schema fields | schema compat <writer.json> <reader.json>".into(),
            ),
        },
        Some("--version" | "version") => {
            Ok(json!({ "sha": env!("WATT_RL_SHA"), "built": env!("WATT_RL_DATE") }).to_string())
        }
        _ => Err(USAGE.into()),
    }
}

fn positional_at(args: &[String]) -> Vec<usize> {
    const BOOL: &str =
        "--json --help --list --strict --follow --wait --loop --no-sync --push --force --append";
    let mut skip = false;
    (0..args.len())
        .filter(|&i| {
            let flag = args[i].starts_with("--");
            let keep = !skip && !flag;
            skip = !skip && flag && !BOOL.split(' ').any(|f| f == args[i]);
            keep
        })
        .collect()
}

fn positional(args: &[String]) -> Vec<&str> {
    positional_at(args)
        .into_iter()
        .map(|i| args[i].as_str())
        .collect()
}
fn pos(args: &[String], i: usize) -> Result<&str, String> {
    positional(args).get(i).copied().ok_or_else(|| USAGE.into())
}
fn jnum(v: f64, digits: i32) -> JValue {
    serde_json::from_str(&sig(v, digits)).unwrap_or(JValue::Null)
}
fn jnum6(v: f64) -> JValue {
    jnum(v, 6)
}

fn sig(v: f64, digits: i32) -> String {
    if !v.is_finite() {
        return "null".into();
    }
    let d = usize::try_from(digits - 1 - v.abs().max(1e-12).log10().floor() as i32).unwrap_or(0);
    let s = format!("{v:.d$}");
    let s = if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        &s
    };
    if s == "-0" { "0" } else { s }.into()
}

fn iso(ms: i64) -> String {
    let ((y, m, d), r) = (
        watt_client::civil_ymd(ms.div_euclid(86_400_000)),
        ms.rem_euclid(86_400_000),
    );
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z",
        r / 3_600_000,
        r / 60_000 % 60,
        r / 1000 % 60,
        r % 1000
    )
}

// ------------------------------------------------------------------------------- text output

fn render(cmd: &str, out: &str) -> String {
    let Ok(v) = json::parse(out) else {
        return format!("{out}\n");
    };
    let (mut s, has_k) = (String::new(), |k| field(&v, k).is_some());
    match cmd {
        "cartridge" if has_k("checks") => check_text(&v, &mut s),
        "runs" => match parse_ledger_rows(out) {
            Ok(rows) => runs_table(&rows, &mut s),
            Err(_) => text(&v, 0, &mut s),
        },
        "planner" => {
            let (view, gate) = views_of(&v);
            gate_text(&v, gate.as_ref(), &mut s);
            if let Some(ab) = view.as_ref().and_then(|x| x.ab.as_ref()) {
                ab_text(ab, &mut s);
            }
        }
        "spec" if has_k("schema") => return format!("{out}\n"),
        "spec" if has_k("stamped") => trainer_text(&v, false, &mut s),
        "spec" => {
            let (p, pr, m, r, e) = (
                sv(&v, "pushed", ""),
                sv(&v, "project", ""),
                sv(&v, "model", ""),
                sv(&v, "rows", ""),
                sv(&v, "explore_eps", ""),
            );
            let _ = writeln!(s, "pushed spec {p} for {pr}/{m} (row format: {r}, explore_eps: {e}); the next sync uses it");
            if let Some(t) = field(&v, "trainer") {
                trainer_text(t, true, &mut s);
            }
        }
        "schema" if has_k("compatible") => {
            s.push_str("compatible: the reader accepts every key the writer writes\n");
        }
        "train" | "try" if has_k("results") => wait_text(&v, &mut s),
        "train" => train_text(&v, &mut s),
        "try" => {
            let _ = writeln!(s, "spec {}:", sv(&v, "spec", ""));
            for d in arr(&v, "diff") {
                let _ = writeln!(s, "  {}", edit_text(d));
            }
            if let Some(r) = field(&v, "reply") {
                train_text(r, &mut s);
            }
            let _ = writeln!(s, "note: {}", sv(&v, "note", ""));
        }
        "status" if matches!(field(&v, "capabilities"), Some(Value::Arr(_))) => {
            status_text(&v, arr(&v, "capabilities"), &mut s);
        }
        "relabel" | "timeline" if matches!(field(&v, "edits"), Some(Value::Arr(_))) => {
            let ed: Vec<_> = arr(&v, "edits").iter().map(edit_text).collect();
            let _ = writeln!(s, "edited: {}", ed.join("; "));
            if cmd == "timeline" {
                text(field(&v, "events").unwrap_or(&v), 0, &mut s);
            } else if let Value::Obj(f) = &v {
                let rest = f.iter().filter(|(k, _)| k != "edits").cloned().collect();
                text(&Value::Obj(rest), 0, &mut s);
            }
        }
        _ => text(&v, 0, &mut s),
    }
    s
}

fn fetch_view(p: &str, model: Option<&str>) -> Option<ProjectView> {
    let q = model_query(model);
    let spec = get(&format!("/v1/projects/{p}/spec{q}"))
        .ok()
        .and_then(|t| ProjectSpec::from_json(&t).ok());
    let rows = ledger(p, &q).unwrap_or_default();
    let m = model
        .map(String::from)
        .or_else(|| spec.as_ref().map(|s| s.model.clone()))
        .or_else(|| rows.last().map(|r| r.model.clone()))?;
    Some(project_view(p, &m, &rows, spec.as_ref()))
}

fn view_field(p: &str, model: Option<&str>) -> (Option<String>, Vec<String>) {
    let view = fetch_view(p, model);
    let fields = view
        .iter()
        .map(|v| format!("\"view\":{}", v.to_json()))
        .collect();
    (view.map(|v| v.model), fields)
}

fn gate_view_field(p: &str) -> Option<String> {
    (p != META_PROJECT)
        .then(|| fetch_view(META_PROJECT, None))
        .flatten()
        .map(|v| format!("\"gate_view\":{}", v.to_json()))
}

fn views_of(v: &Value) -> (Option<ProjectView>, Option<ProjectView>) {
    let parse = |k| field(v, k).and_then(|x| ProjectView::from_json_value(x).ok());
    let view = parse("view");
    (view.clone(), parse("gate_view").or(view))
}

fn short(v: &str) -> &str {
    v.get(..8).unwrap_or(v)
}

fn with_fields(body: &str, extra: &[String]) -> String {
    let t = body.trim_end();
    match t.strip_suffix('}') {
        Some(h) if !extra.is_empty() && t.trim_start().starts_with('{') => {
            let sep = if h.trim_end().ends_with('{') { "" } else { "," };
            format!("{h}{sep}{}}}", extra.join(","))
        }
        _ => body.into(),
    }
}

fn trainer_text(v: &Value, pushed: bool, out: &mut String) {
    if sv(v, "stamped", "") != "true" {
        let how = if pushed {
            "pushed unchecked"
        } else {
            "not checked"
        };
        let _ = writeln!(out, "note: {}: {how}", sv(v, "note", ""));
        return;
    }
    let missing: Vec<_> = arr(v, "unsupported").iter().filter_map(scalar).collect();
    let verdict = if missing.is_empty() {
        "parses this spec".into()
    } else {
        format!("cannot parse this spec: it lacks {}", missing.join(", "))
    };
    let _ = writeln!(
        out,
        "the deployed trainer ({}, build {}) {verdict}",
        sv(v, "platform", ""),
        sv(v, "build", "")
    );
}

fn ab_text(ab: &AbReadout, out: &mut String) {
    let f = |x: f64, plus| match (x.is_finite(), plus) {
        (false, _) => "-".into(),
        (true, true) => format!("{x:+.3}"),
        (true, false) => format!("{x:.3}"),
    };
    let (d, lo, hi) = (f(ab.delta, true), f(ab.lo, false), f(ab.hi, false));
    let _ = writeln!(out, "A/B (last {} sweeps with both choosers): Meta \u{2212} heuristic on {} = {d} (95% CI [{lo}, {hi}], n={})", ab.jobs, ab.head, ab.jobs);
}

fn status(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let v = get(&format!("/v1/projects/{p}{}", model_q(args)))?;
    let model = opt(args, "--model")
        .or_else(|| parse_j(&v).and_then(|x| jstr(&x, "model").map(String::from)));
    let (model, mut extra) = view_field(p, model.as_deref());
    let pl_path = format!("/v1/projects/{p}/planner{}", model_query(model.as_deref()));
    if let Some(pl) = get(&pl_path)
        .ok()
        .filter(|t| t.trim_start().starts_with('{'))
    {
        extra.push(format!("\"planner\":{}", pl.trim()));
        extra.extend(gate_view_field(p));
    }
    Ok(with_fields(&v, &extra))
}

fn num4(v: &Value, k: &str) -> String {
    match field(v, k) {
        Some(Value::Num(n)) => n
            .parse::<f64>()
            .map_or_else(|_| n.clone(), |x| format!("{x:.4}")),
        _ => sv(v, k, "-"),
    }
}

fn gate_text(v: &Value, gate: Option<&ProjectView>, out: &mut String) {
    if field(v, "ranker").is_some() {
        let cands = fs_s(v, "candidates")
            .map_or_else(String::new, |k| format!("; {k} candidates per packed job"));
        let (r, g, b) = (
            sv(v, "ranker", "-"),
            sv(v, "meta_champion_generation", "-"),
            sv(v, "meta_beats_heuristic", "-"),
        );
        let _ = writeln!(
            out,
            "planner: {r}; Meta champion gen {g}; Meta beats heuristic: {b}{cands}"
        );
    }
    for h in arr(v, "gate") {
        let why = opt_s(h, "reason")
            .filter(|r| r != "null")
            .unwrap_or_else(|| {
                if sv(h, "beat", "") == "true" {
                    "beat"
                } else {
                    "no beat"
                }
                .into()
            });
        let head = sv(h, "head", "-");
        let row = fs_s(h, "seq")
            .and_then(|q| q.parse().ok())
            .and_then(|q| Some((q, gate?.gate(q, &head)?)));
        let cur = gate.and_then(|g| g.spec_version.as_deref()).unwrap_or("");
        if let Some((q, (run, _))) = &row {
            let sp = run.spec_version.as_deref().unwrap_or("");
            if !cur.is_empty() && sp != cur {
                let sp = if sp.is_empty() { "?" } else { short(sp) };
                let _ = writeln!(out, "  {head}: no rows under spec {} yet (latest judged row seq {q} is under spec {sp})", short(cur));
                continue;
            }
        }
        let name = row
            .as_ref()
            .and_then(|(_, (_, r))| r.live_name.as_deref())
            .or_else(|| gate.and_then(|g| g.head(&head)?.live_name.as_deref()))
            .unwrap_or("heuristic");
        let _ = writeln!(
            out,
            "  {head}: meta {} vs {name} {}: {why}",
            num4(h, "meta"),
            num4(h, "heuristic")
        );
    }
}

fn vs_live_line(v: &ProjectView) -> Option<String> {
    let parts: Vec<_> = v
        .heads
        .iter()
        .filter_map(|h| {
            let x = h.champion_vs_live.as_ref()?;
            let live = h.live_name.as_deref().unwrap_or("heuristic");
            Some(format!(
                "{} {:.2} vs {live} {:.2} ({:+.2})",
                h.head,
                x.score,
                x.live,
                x.score - x.live
            ))
        })
        .collect();
    (!parts.is_empty()).then(|| format!("{} vs live: {}", v.model, parts.join(", ")))
}

fn status_text(v: &Value, caps: &[Value], out: &mut String) {
    let n = |x, k, d| {
        sv(x, k, "-")
            .parse()
            .map_or_else(|_| "-".into(), |f| sig(f, d))
    };
    let _ = writeln!(out, "{} / {}: {} (generation {}), elo {}; {} promoted, {} experiment rows (one per capability per job; `runs` lists them)", sv(v, "project", "-"), sv(v, "model", "-"), sv(v, "generation_name", "-"), sv(v, "generation", "-"), n(v, "elo", 5), sv(v, "promoted", "-"), sv(v, "experiments", "-"));
    let (view, gate) = views_of(v);
    if let Some(view) = &view {
        if let Some(l) = vs_live_line(view) {
            let _ = writeln!(out, "{l}");
        }
        if let Some(ab) = &view.ab {
            ab_text(ab, out);
        }
        if let Some(g) = view
            .gates
            .iter()
            .rev()
            .find(|g| g.heads.iter().any(|h| h.ess.is_some()))
        {
            let parts: Vec<_> = g
                .heads
                .iter()
                .filter_map(|h| {
                    let ess = sig(h.ess?, 4);
                    let sup = h.support.map_or("-".into(), |x| sig(x, 3));
                    let rows = h.rows.map_or("-".into(), |r| r.to_string());
                    Some(format!(
                        "{} ESS {ess} of {rows} rows, support {sup}",
                        h.head
                    ))
                })
                .collect();
            let _ = writeln!(out, "act support (run {}): {}", g.run, parts.join("; "));
        }
    }
    if let Some(pl) = field(v, "planner") {
        gate_text(pl, gate.as_ref(), out);
    }
    let cells: Vec<_> = caps
        .iter()
        .map(|c| {
            let star = if sv(c, "primary", "-") == "true" {
                " *"
            } else {
                ""
            };
            vec![
                format!("{}{star}", sv(c, "id", "-")),
                sv(c, "kind", "-"),
                sv(c, "metric", "-"),
                n(c, "lockbox_score", 4),
                sv(c, "mode", "-"),
                sv(c, "armed", "-"),
            ]
        })
        .collect();
    grid(
        &["capability", "kind", "metric", "lockbox", "mode", "armed"],
        &cells,
        0,
        out,
    );
}

fn scalar(v: &Value) -> Option<String> {
    match v {
        Value::Null => Some("-".into()),
        Value::Bool(b) => Some(b.to_string()),
        Value::Num(n) | Value::Str(n) => Some(n.clone()),
        Value::Arr(_) | Value::Obj(_) => None,
    }
}

fn compact(v: &Value) -> String {
    scalar(v).unwrap_or_else(|| {
        let mut s = String::new();
        json::push_value(&mut s, v);
        s
    })
}

fn is_table(v: &Value) -> bool {
    let scalars = |a: &[Value]| a.iter().all(|e| scalar(e).is_some());
    let flat = |x: &Value| match x {
        Value::Arr(a) => scalars(a),
        Value::Obj(m) => m
            .iter()
            .all(|(_, e)| scalar(e).is_some() || matches!(e, Value::Arr(a) if scalars(a))),
        _ => true,
    };
    matches!(v, Value::Arr(xs) if !xs.is_empty() && xs.iter().all(|i| matches!(i, Value::Obj(f) if f.iter().all(|(_, x)| flat(x)))))
}

fn text(v: &Value, indent: usize, out: &mut String) {
    let pad = " ".repeat(indent);
    match v {
        Value::Obj(fields) => {
            for (k, x) in fields {
                if let Some(s) = scalar(x) {
                    let _ = writeln!(out, "{pad}{k}: {s}");
                } else if let Value::Arr(a) = x {
                    if a.is_empty() {
                        let _ = writeln!(out, "{pad}{k}: []");
                    } else if a.iter().all(|i| scalar(i).is_some()) {
                        let xs: Vec<_> = a.iter().map(compact).collect();
                        let _ = writeln!(out, "{pad}{k}: {}", xs.join(", "));
                    } else {
                        let _ = writeln!(out, "{pad}{k}:");
                        text(x, indent + 2, out);
                    }
                } else {
                    let _ = writeln!(out, "{pad}{k}:");
                    text(x, indent + 2, out);
                }
            }
        }
        Value::Arr(items) if is_table(v) => table(items, indent, out),
        Value::Arr(items) => {
            for x in items {
                if let Some(s) = scalar(x) {
                    let _ = writeln!(out, "{pad}- {s}");
                } else {
                    let _ = writeln!(out, "{pad}-");
                    text(x, indent + 2, out);
                }
            }
        }
        other => {
            let _ = writeln!(out, "{pad}{}", compact(other));
        }
    }
}

fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    match v {
        Value::Obj(f) => f.iter().find(|(k, _)| k == key).map(|(_, x)| x),
        _ => None,
    }
}
fn fs_s(v: &Value, key: &str) -> Option<String> {
    field(v, key).and_then(scalar)
}
fn sv(v: &Value, key: &str, d: &str) -> String {
    fs_s(v, key).unwrap_or_else(|| d.into())
}
fn is_true(v: &Value, k: &str) -> bool {
    matches!(field(v, k), Some(Value::Bool(true)))
}
fn opt_s(v: &Value, k: &str) -> Option<String> {
    fs_s(v, k).filter(|s| !s.is_empty() && s != "-")
}
fn arr<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    match field(v, key) {
        Some(Value::Arr(a)) => a,
        _ => &[],
    }
}

fn table(rows: &[Value], indent: usize, out: &mut String) {
    let mut cols: Vec<&str> = Vec::new();
    for r in rows {
        if let Value::Obj(f) = r {
            for (k, _) in f {
                if k != "warning" && !cols.contains(&k.as_str()) {
                    cols.push(k);
                }
            }
        }
    }
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            cols.iter()
                .map(|c| field(r, c).map_or_else(String::new, compact))
                .collect()
        })
        .collect();
    grid(&cols, &cells, indent, out);
    for (r, c) in rows.iter().zip(&cells) {
        if let Some(w) = fs_s(r, "warning") {
            let _ = writeln!(out, "{}warning: {}: {w}", " ".repeat(indent), c[0]);
        }
    }
}

fn grid<S: AsRef<str>>(header: &[S], cells: &[Vec<String>], indent: usize, out: &mut String) {
    let w = |s: &str| s.chars().count();
    let hdr: Vec<&str> = header.iter().map(AsRef::as_ref).collect();
    let widths: Vec<usize> = (0..hdr.len())
        .map(|i| cells.iter().map(|r| w(&r[i])).fold(w(hdr[i]), usize::max))
        .collect();
    let pad = " ".repeat(indent);
    for row in
        std::iter::once(hdr).chain(cells.iter().map(|r| r.iter().map(String::as_str).collect()))
    {
        let mut line = pad.clone();
        for (i, c) in row.iter().enumerate() {
            line.push_str(c);
            if i + 1 < row.len() {
                line.push_str(&" ".repeat(widths[i] - w(c) + 2));
            }
        }
        let _ = writeln!(out, "{}", line.trim_end());
    }
}

// ------------------------------------------------------------------------------- Watt APIs & storage

fn http_req(
    method: &str,
    path: &str,
    body: Option<&str>,
    operator: Option<&str>,
    timeout: Option<Duration>,
) -> Result<String, String> {
    let mut cfg = WattConfig::from_env(Some("watt-rl"))?;
    if let Some(t) = timeout {
        cfg.timeout = t;
    }
    if let Some(k) = operator
        .and(env::var("WATT_OPERATOR_KEY").ok())
        .filter(|k| !k.trim().is_empty())
    {
        cfg.api_key = k.trim().into();
    }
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
        Ok(r) => {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut r.into_reader(), &mut text).map(|_| text).map_err(|e| format!("{method} {url}: {e}"))
        }
        Err(ureq::Error::Status(code, r)) => {
            let b = r.into_string().unwrap_or_default();
            let b = match b.split_once("<Code>").and_then(|(_, c)| c.split_once('<')) {
                Some((c, _)) if b.starts_with("<?xml") => c.into(),
                _ => b,
            };
            Err(format!("{method} {url}: HTTP {code}: {b}"))
        }
        Err(e) => Err(format!("{method} {url}: {e}")),
    }
    .map_err(|e| match operator {
        Some(cmd) if e.contains(": HTTP 403") => format!("{cmd}: this key lacks ml_operator (~/.config/watt/watt-rl.key) — ask ops to set it via /v1/keys/ml-operator"),
        _ => e,
    })
}

fn get(path: &str) -> Result<String, String> {
    http_req("GET", path, None, None, None)
}
fn post(path: &str, body: &str, op: &str) -> Result<String, String> {
    http_req("POST", path, Some(body), Some(op), None)
}
fn transport(ctx: &str) -> Result<WattTransport, String> {
    WattTransport::from_env(Some("watt-rl")).map_err(|e| format!("{ctx} {e}"))
}
fn model_query(m: Option<&str>) -> String {
    m.map_or_else(String::new, |m| format!("?model={m}"))
}
fn model_q(args: &[String]) -> String {
    model_query(opt(args, "--model").as_deref())
}
fn ledger(p: &str, q: &str) -> Result<Vec<LedgerRow>, String> {
    parse_ledger_rows(&get(&format!("/v1/projects/{p}/experiments{q}"))?)
        .map_err(|e| format!("{p} ledger: {e}"))
}

fn sync_cmd(args: &[String]) -> Result<String, String> {
    let pa = positional(args);
    let Some((project, model)) = pa
        .first()
        .filter(|_| pa.len() >= 2)
        .and_then(|s| s.split_once('/'))
        .filter(|(p, m)| !p.is_empty() && !m.is_empty())
    else {
        return Err(if pa.len() < 2 {
            "usage: watt-rl sync <project>/<model> <rows.jsonl|wt02[.zst]|dir>.. [--overlay <labels.jsonl|dir>].. [--val-from-ms MS] [--lockbox-from-ms MS] [--append]".into()
        } else {
            format!("expected <project>/<model>, got `{}`", pa[0])
        });
    };
    let mut overlays = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--overlay" {
            let p = args.get(i + 1).ok_or("--overlay needs a path")?;
            overlays.push(PathBuf::from(p));
        }
    }
    let parse_ms = |flag: &str| -> Result<Option<i64>, String> {
        opt(args, flag)
            .map(|v| {
                v.parse::<i64>()
                    .map_err(|_| format!("{flag} needs integer epoch milliseconds, got `{v}`"))
            })
            .transpose()
    };
    let bounds = watt_client::SplitBounds {
        val_from_ms: parse_ms("--val-from-ms")?,
        lockbox_from_ms: parse_ms("--lockbox-from-ms")?,
    };
    bounds.validate()?;
    let append = has(args, "--append");
    let paths: Vec<_> = pa[1..].iter().map(PathBuf::from).collect();
    let (s, ov, app) = watt_client::rows::sync_rows_with_stored_spec_options(
        project, model, &paths, &overlays, bounds, append,
    )?;
    let mut out = json!({
        "project": s.spec.project, "model": s.spec.model, "spec_version": s.spec.version_id(),
        "dataset_version": s.dataset.version_id, "lockbox_version": s.dataset.lockbox_version_id,
        "n_records": s.tape.n_records(), "n_train": s.tape.n_train, "n_val": s.tape.n_val,
        "n_lockbox": s.tape.n_lockbox, "val_from_ms": s.tape.val_from_ms,
        "split_note": s.tape.split_note, "n_entities": s.tape.n_entities,
        "manifest_url": s.dataset.manifest_url,
    });
    if append {
        out["reused_shards"] = json!(app.reused_shards);
        out["uploaded_shards"] = json!(app.uploaded_shards);
        out["reused_lockbox"] = json!(app.reused_lockbox);
    }
    if ov.merged + ov.added + ov.unmatched > 0 {
        out["overlays_merged"] = json!(ov.merged);
        out["overlays_added"] = json!(ov.added);
        out["overlays_unmatched"] = json!(ov.unmatched);
    }
    if let Some(ref integ) = s.integrity {
        if !integ.ref_slots.is_empty() {
            out["ref_slots_coverage"] = json!(integ
                .ref_slots
                .iter()
                .map(|r| json!({
                    "slot": r.slot,
                    "populated": r.populated,
                    "resolved": r.resolved,
                    "coverage": r.coverage,
                    "resolved_rate": r.resolved_rate,
                }))
                .collect::<Vec<_>>());
        }
        if !integ.head_maturity.is_empty() {
            out["head_maturity"] = json!(integ
                .head_maturity
                .iter()
                .map(|h| json!({
                    "head": h.head,
                    "horizon_ms": h.horizon_ms,
                    "val_triggers": h.val_triggers,
                    "val_matured": h.val_matured,
                    "lockbox_triggers": h.lockbox_triggers,
                    "lockbox_matured": h.lockbox_matured,
                }))
                .collect::<Vec<_>>());
        }
    }
    Ok(out.to_string())
}

fn train_q(args: &[String]) -> Result<String, String> {
    let mut q = model_q(args);
    if let Some(n) = opt(args, "--candidates") {
        let n: u32 = n.parse().map_err(|_| "--candidates needs a number")?;
        let _ = write!(q, "{}candidates={n}", if q.is_empty() { '?' } else { '&' });
    }
    Ok(q)
}

fn remote_spec(p: &str, args: &[String]) -> Result<ProjectSpec, String> {
    let raw = get(&format!("/v1/projects/{p}/spec{}", model_q(args)))?;
    let spec = ProjectSpec::from_json(&raw).map_err(|e| format!("{p} spec: {e}"))?;
    match opt(args, "--model").filter(|m| !spec.model.eq_ignore_ascii_case(m)) {
        Some(m) => Err(format!(
            "Mission Control returned the spec of model `{}`, not `{m}`",
            spec.model
        )),
        None => Ok(spec),
    }
}

const DEFAULT_RUNS_LIMIT: usize = 100;

fn runs_query(model_q: &str, limit: usize) -> String {
    if limit == 0 {
        return model_q.to_string();
    }
    let sep = if model_q.is_empty() { '?' } else { '&' };
    format!("{model_q}{sep}limit={limit}")
}

fn runs(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let limit: usize = match opt(args, "--limit") {
        Some(n) => n
            .parse()
            .map_err(|_| "--limit needs a non-negative integer")?,
        None => DEFAULT_RUNS_LIMIT,
    };
    let rows = ledger(p, &runs_query(&model_q(args), limit))?;
    if let (true, Some(m)) = (rows.is_empty(), opt(args, "--model")) {
        let all = ledger(p, &runs_query("", limit))?;
        let mut ms: Vec<&str> = all.iter().map(|r| r.model.as_str()).collect();
        ms.sort_unstable();
        ms.dedup();
        return Err(format!(
            "no runs for model {m} in {p} (models: {})",
            join_or(&ms, "none yet")
        ));
    }
    Ok(jarr(
        &rows.iter().map(LedgerRow::to_json).collect::<Vec<_>>(),
    ))
}

fn row_reason(r: &LedgerRow) -> String {
    let why = r
        .reason
        .as_deref()
        .filter(|s| !s.is_empty())
        .or(r.notes.as_deref().filter(|s| !s.is_empty()))
        .or((r.verdict == Some(Verdict::Failed)).then_some("(no reason recorded)"))
        .map(redact_reason)
        .unwrap_or_default();
    match (r.verdict, r.reason_class) {
        (Some(Verdict::Failed), Some(c)) => format!("[{}] {why}", c.as_str()),
        _ => why.into_owned(),
    }
}

fn runs_table(rows: &[LedgerRow], out: &mut String) {
    let hdr = [
        "seq",
        "run_id",
        "job_id",
        "capability",
        "verdict",
        "score",
        "reason",
    ];
    let s_or = |o: Option<&str>| o.unwrap_or("-").to_string();
    let cells: Vec<_> = rows
        .iter()
        .map(|r| {
            let seq = r.experiment_seq.map_or("-".into(), |s| s.to_string());
            let v = r.verdict.map_or(r.kind.as_str(), Verdict::as_str).into();
            let sc = r.score.map_or("-".into(), |s| format!("{s:.4}"));
            vec![
                seq,
                s_or(r.run_id.as_deref()),
                s_or(r.job_id.as_deref()),
                r.capability.clone(),
                v,
                sc,
                row_reason(r),
            ]
        })
        .collect();
    grid(&hdr, &cells, 0, out);
}

fn compare(args: &[String]) -> Result<String, String> {
    let (p, a, b) = (pos(args, 0)?, pos(args, 1)?, pos(args, 2)?);
    let rows = ledger(p, &model_q(args))?;
    type Scores<'a> = BTreeMap<String, (f64, Option<Direction>, Option<&'a str>, [Option<f64>; 2])>;
    let score = |run: &str| -> Result<Scores, String> {
        let mine: Vec<_> = rows
            .iter()
            .filter(|r| r.run_id.as_deref() == Some(run) || r.job_id.as_deref() == Some(run))
            .collect();
        if mine.is_empty() {
            return Err(format!(
                "run {run} not found in {p} (run or job id; see watt-rl runs {p})"
            ));
        }
        let s: Scores = mine
            .iter()
            .filter_map(|r| {
                Some((
                    r.capability.clone(),
                    (
                        r.score?,
                        r.direction,
                        r.lockbox.as_deref(),
                        [r.ess, r.support],
                    ),
                ))
            })
            .collect();
        if s.is_empty() {
            let why = mine.iter().find_map(|r| {
                r.reason
                    .as_deref()
                    .or(r.notes.as_deref())
                    .filter(|x| !x.is_empty())
            });
            let verdict = mine[0].verdict.map_or("no verdict", Verdict::as_str);
            let why = redact_reason(why.unwrap_or("no reason recorded"));
            let msg = if why.starts_with(verdict) {
                why.into_owned()
            } else {
                format!("{verdict}: {why}")
            };
            return Err(format!(
                "run {run} has no scores ({msg}); nothing to compare"
            ));
        }
        Ok(s)
    };
    let (sa, sb) = (score(a)?, score(b)?);
    let last_used = |lb: &str| {
        rows.iter()
            .filter(|r| r.lockbox.as_deref() == Some(lb))
            .map(|r| r.ts_ms)
            .max()
    };
    let mut out = Vec::new();
    for (cap, (va, dir, la, sup_a)) in &sa {
        let other = sb.get(cap);
        let (vb, lb) = (other.map(|x| x.0), other.and_then(|x| x.2));
        let comparable = vb.is_none() || la == &lb;
        let warning = match (comparable, la, lb) {
            (true, ..) => None,
            (false, Some(x), Some(y)) => {
                let newer = if last_used(y) > last_used(x) { b } else { a };
                Some(format!("scores are not comparable: lockbox {x} vs {y}; {newer}, scored on the newer lockbox, is the fair one (rescore the other on it)"))
            }
            (false, ..) => {
                Some("scores may not be comparable: one run has no lockbox recorded".into())
            }
        };
        let lower = dir.or(other.and_then(|x| x.1)) == Some(Direction::LowerIsBetter);
        let better = vb.map(|vb| match (vb - va).partial_cmp(&0.0) {
            Some(std::cmp::Ordering::Equal) | None => "=",
            Some(o) if (o == std::cmp::Ordering::Greater) != lower => "b",
            _ => "a",
        });
        let sup_b = other.map(|x| x.3).unwrap_or_default();
        let mut o = JObj::new();
        o.f("outcome", cap).f("a", jnum6(*va)).f("b", vb.map(jnum6));
        o.f("delta", vb.map(|v| jnum(v - va, 4)))
            .f("better", better);
        o.f("lockbox_a", la)
            .f("lockbox_b", lb)
            .f("comparable", comparable)
            .opt("warning", warning);
        o.opt("ess_a", sup_a[0].map(jnum6))
            .opt("support_a", sup_a[1].map(jnum6));
        o.opt("ess_b", sup_b[0].map(jnum6))
            .opt("support_b", sup_b[1].map(jnum6));
        out.push(o.done());
    }
    Ok(jarr(&out))
}

fn planner(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let ranker = opt(args, "--set");
    let cands = opt(args, "--candidates")
        .map(|n| n.parse::<u32>().map_err(|_| "--candidates needs a number"))
        .transpose()?;
    if ranker.is_none() && cands.is_none() {
        let (model, mut extra) = view_field(p, opt(args, "--model").as_deref());
        let gate = get(&format!(
            "/v1/projects/{p}/planner{}",
            model_query(model.as_deref())
        ))?;
        extra.extend(gate_view_field(p));
        return Ok(with_fields(&gate, &extra));
    }
    if let Some(r) = ranker
        .as_deref()
        .filter(|r| *r != "meta" && *r != "heuristic")
    {
        return Err(format!("--set meta|heuristic, not `{r}`"));
    }
    let model = opt(args, "--model").ok_or("--model is required to change the planner")?;
    let reason = match (opt(args, "--reason"), &ranker, cands) {
        (Some(r), ..) => r,
        (None, None, Some(n)) => format!("candidates per packed job: {n}"),
        _ => return Err("--reason is required (it is logged)".into()),
    };
    let mut body = json!({ "model": model, "reason": reason });
    if let Some(r) = ranker {
        body["ranker"] = json!(r);
    }
    if let Some(c) = cands {
        body["candidates"] = json!(c);
    }
    post(
        &format!("/v1/projects/{p}/planner"),
        &body.to_string(),
        "planner",
    )
}

fn rollback(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let gen: u64 = pos(args, 1)?
        .parse()
        .map_err(|_| "generation must be a number")?;
    let model = opt(args, "--model").ok_or("--model is required")?;
    let reason = opt(args, "--reason").ok_or("--reason is required (it is ledgered)")?;
    let req = RollbackRequest::new(&model, gen, &reason);
    req.validate().map_err(|e| e.to_string())?;
    post(
        &format!("/v1/projects/{p}/rollback"),
        &req.to_json(),
        "rollback",
    )
}

fn spec_push(spec: &ProjectSpec, args: &[String]) -> Result<String, String> {
    let wire = spec.to_json();
    let check = trainer_check(&wire, args)?;
    if let TrainerCheck::Stamped { build, missing, .. } = &check {
        if !missing.is_empty() && !has(args, "--force") {
            return Err(format!("the deployed trainer (build {build}) cannot parse this spec: it lacks {}; deploy a newer trainer, or --force to push anyway", missing.join(", ")));
        }
    }
    post("/v1/rl/specs", &wire, "spec push")?;
    Ok(json!({ "pushed": spec.version_id(), "project": spec.project, "model": spec.model, "rows": spec.rows.is_some(), "explore_eps": spec.explore_eps, "trainer": check.to_value() }).to_string())
}

fn checked_spec(text: &str) -> Result<ProjectSpec, String> {
    let spec = ProjectSpec::from_json(text.trim()).map_err(|e| format!("spec: {e}"))?;
    spec.validate().map_err(|e| format!("spec: {e}"))?;
    Ok(spec)
}

enum TrainerCheck {
    Stamped {
        platform: String,
        build: String,
        missing: Vec<String>,
    },
    Unstamped {
        platform: String,
        note: String,
    },
}
impl TrainerCheck {
    fn to_value(&self) -> JValue {
        match self {
            Self::Stamped {
                platform,
                build,
                missing,
            } => {
                json!({ "platform": platform, "stamped": true, "build": build, "ok": missing.is_empty(), "unsupported": missing })
            }
            Self::Unstamped { platform, note } => {
                json!({ "platform": platform, "stamped": false, "note": note })
            }
        }
    }
}

fn trainer_check(spec_json: &str, args: &[String]) -> Result<TrainerCheck, String> {
    let p = opt(args, "--platform").unwrap_or_else(|| "linux-x86_64".into());
    let stamp = get(&format!("/v1/train/capabilities?platform={p}"));
    trainer_check_of(spec_json, p, stamp)
}

fn trainer_check_of(
    spec_json: &str,
    platform: String,
    stamp: Result<String, String>,
) -> Result<TrainerCheck, String> {
    let unstamped = |why: &str| {
        let note = format!("no trainer capability stamp for {platform} ({why})");
        Ok(TrainerCheck::Unstamped {
            platform: platform.clone(),
            note,
        })
    };
    let text = match stamp {
        Ok(t) => t,
        Err(e) if e.contains(": HTTP 404") => return unstamped("not published yet"),
        Err(e) => return Err(e),
    };
    let Some(v) = parse_j(&text) else {
        return unstamped("the stamp is not JSON");
    };
    let Some(caps) = v.get("spec_schema").filter(|x| x.is_object()) else {
        return unstamped("the stamp has no spec_schema");
    };
    let Some(build) = jstr(&v, "build").map(String::from) else {
        return unstamped("the stamp has no build");
    };
    let missing = watt_rl_sdk::schema::spec::unsupported_by(spec_json, &caps.to_string())
        .map_err(|e| format!("trainer capability stamp: {e}"))?;
    Ok(TrainerCheck::Stamped {
        platform,
        build,
        missing,
    })
}

fn spec_build(args: &[String]) -> Result<String, String> {
    let manifest = Path::new(pos(args, 0)?).join("Cargo.toml");
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let out = Command::new(cargo)
        .args(["run", "-q", "--manifest-path"])
        .arg(&manifest)
        .args(["--", "--print-spec"])
        .output()
        .map_err(|e| format!("cargo run {}: {e}", manifest.display()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "cargo run {} -- --print-spec: {}",
            manifest.display(),
            err.trim()
        ));
    }
    let spec = checked_spec(&String::from_utf8(out.stdout).map_err(|e| e.to_string())?)?;
    if let Some(file) = opt(args, "--out") {
        write_file(&file, &format!("{}\n", spec.to_json()))?;
    }
    if has(args, "--push") {
        spec_push(&spec, args)
    } else {
        Ok(spec.to_json())
    }
}

fn sweep_mode(args: &[String]) -> Result<(bool, bool, u64), String> {
    let (follow, wait) = (has(args, "--follow"), has(args, "--wait"));
    if follow && wait {
        return Err("pass either --follow or --wait, not both".into());
    }
    Ok((follow, wait, opt_num(args, "--pause", 5u64)?.max(1)))
}

fn train(args: &[String]) -> Result<String, String> {
    if has(args, "--loop") {
        if has(args, "--wait") {
            return Err("--wait cannot be combined with --loop".into());
        }
        return train_loop(args);
    }
    let (p, mode) = (pos(args, 0)?, sweep_mode(args)?);
    let reply = start_sweep("train", p, &train_q(args)?, &request_id())?;
    let gate = reply
        .contains("\"meta_shadow\"")
        .then(|| gate_view_field(""))
        .flatten();
    let reply = with_fields(&reply, &Vec::from_iter(gate));
    if !mode.0 && !mode.1 {
        return Ok(reply);
    }
    let v: JValue = serde_json::from_str(&reply).map_err(|e| format!("train reply: {e}"))?;
    let mq = model_q(args);
    finish_sweep(("train", p, &mq, None), mode, args, &v, reply)
}

fn finish_sweep(
    (cmd, p, mq, spec): (&str, &str, &str, Option<&str>),
    (follow, wait, poll): (bool, bool, u64),
    args: &[String],
    jobs_src: &JValue,
    env: String,
) -> Result<String, String> {
    if !follow && !wait {
        return Ok(env);
    }
    let (jobs, as_json) = (sweep_jobs(jobs_src), has(args, "--json"));
    if follow {
        emit(&if as_json {
            format!("{env}\n")
        } else {
            render(cmd, &env)
        });
        poll_jobs(jobs, poll, true, as_json);
        return Ok(String::new());
    }
    Ok(wait_summary(
        p,
        mq,
        spec,
        &poll_jobs(jobs, poll, false, false),
        poll,
    ))
}

#[derive(Default)]
struct FollowJob {
    id: String,
    name: String,
    candidates: Vec<String>,
    stages: Vec<String>,
    lines: HashSet<String>,
    done: bool,
    status: String,
    error: Option<String>,
}

fn sweep_jobs(v: &JValue) -> Vec<FollowJob> {
    jarr_of(v, "jobs")
        .iter()
        .filter_map(|j| {
            let id = jstr(j, "job_id")?.into();
            let candidates = jarr_of(j, "candidates")
                .iter()
                .filter_map(|c| jstr(c, "name").filter(|n| !n.is_empty()).map(Into::into))
                .collect();
            Some(FollowJob {
                id,
                name: jstr(j, "name").unwrap_or("").into(),
                candidates,
                ..Default::default()
            })
        })
        .collect()
}

impl FollowJob {
    fn update(&mut self, v: &JValue, as_json: bool) -> Vec<String> {
        const TERMINAL: &[&str] = &["succeeded", "failed", "cancelled", "canceled", "error"];
        const STAGES: &str = "submitted node_assigned prep_started data_ready train_started train_done released evaled ended";
        let mut out = Vec::new();
        let mut stages: Vec<_> = v
            .get("stages")
            .and_then(JValue::as_object)
            .into_iter()
            .flatten()
            .filter_map(|(k, x)| Some((k.clone(), x.as_i64()?)))
            .collect();
        let rank = |k: &str| STAGES.split(' ').position(|s| s == k).unwrap_or(usize::MAX);
        stages.sort_by(|a, b| a.1.cmp(&b.1).then(rank(&a.0).cmp(&rank(&b.0))));
        let t0 = stages
            .iter()
            .find(|(k, _)| k == "submitted")
            .or(stages.first())
            .map(|s| s.1);
        let secs = |ms: i64| t0.map(|t| (ms - t + 500).div_euclid(1000));
        let label = format!("{} {}", self.id, self.name).trim_end().to_string();
        let mut push = |who: &str, kind: &str, text: String, t: Option<i64>| {
            out.push(if as_json {
                let (job, name) = who.split_once(' ').unwrap_or((who, ""));
                json!({ "job": job, "name": name, "kind": kind, "text": text, "t": t }).to_string()
            } else {
                let sfx = t.map_or_else(String::new, |t| format!(" +{t}s"));
                format!("{who}: {text}{sfx}")
            });
        };
        let node = jstr(v, "node").filter(|n| *n != "-" && !n.is_empty());
        for (k, ms) in &stages {
            if k != "submitted" && k != "ended" && !self.stages.contains(k) {
                self.stages.push(k.clone());
                let (kind, msg) = if k == "node_assigned" {
                    ("node", format!("node {}", node.unwrap_or("-")))
                } else {
                    ("stage", k.clone())
                };
                push(&label, kind, msg, secs(*ms));
            }
        }
        for line in jstr(v, "stdout_tail").unwrap_or("").lines().map(str::trim) {
            if (line.starts_with("[eval]") || line.starts_with("[watt-train eval]"))
                && self.lines.insert(line.into())
            {
                let who = self
                    .candidates
                    .iter()
                    .filter(|c| line.contains(c.as_str()))
                    .max_by_key(|c| c.len())
                    .map_or_else(|| label.clone(), |c| format!("{} {c}", self.id));
                push(&who, "eval", redact_reason(line).into_owned(), None);
            }
        }
        let status = jstr(v, "status").unwrap_or("");
        if TERMINAL.contains(&status) {
            (self.done, self.status) = (true, status.into());
            self.error = jstr(v, "error")
                .filter(|e| *e != "-" && !e.is_empty())
                .map(|e| redact_reason(e).into_owned());
            let ended = stages.iter().find(|(k, _)| k == "ended").map(|s| s.1);
            let why = self
                .error
                .as_deref()
                .map_or_else(String::new, |e| format!(": {e}"));
            push(
                &label,
                "status",
                format!("{status}{why}"),
                ended.and_then(secs),
            );
        }
        out
    }
}

fn poll_jobs(mut jobs: Vec<FollowJob>, poll: u64, stream: bool, as_json: bool) -> Vec<FollowJob> {
    let started = Instant::now();
    while jobs.iter().any(|j| !j.done) && started.elapsed().as_secs() <= 6 * 3600 {
        for j in jobs.iter_mut().filter(|j| !j.done) {
            if let Some(v) = get(&format!("/v1/train/jobs/{}", j.id))
                .ok()
                .and_then(|t| parse_j(&t))
            {
                let lines = j.update(&v, as_json);
                if stream && !lines.is_empty() {
                    emit(&format!("{}\n", lines.join("\n")));
                }
            }
        }
        if jobs.iter().any(|j| !j.done) {
            sleep(Duration::from_secs(poll));
        }
    }
    jobs
}

fn wait_summary(p: &str, mq: &str, spec: Option<&str>, jobs: &[FollowJob], poll: u64) -> String {
    let ids: HashSet<&str> = jobs.iter().map(|j| j.id.as_str()).collect();
    let fetch = || -> Vec<LedgerRow> {
        ledger(p, mq)
            .unwrap_or_default()
            .into_iter()
            .filter(|r| row_job(r).is_some_and(|j| ids.contains(j)))
            .collect()
    };
    let settled = |rows: &[LedgerRow]| -> bool {
        jobs.iter().filter(|j| j.status == "succeeded").all(|j| {
            let mut mine = rows
                .iter()
                .filter(|r| row_job(r) == Some(j.id.as_str()))
                .peekable();
            mine.peek().is_some() && mine.all(|r| r.verdict.is_some())
        })
    };
    let mut rows = if ids.is_empty() { Vec::new() } else { fetch() };
    let deadline = Instant::now() + Duration::from_secs(60);
    let step = Duration::from_secs(poll.clamp(1, 2));
    while !settled(&rows) && Instant::now() < deadline {
        sleep(step.min(deadline.saturating_duration_since(Instant::now())));
        rows = fetch();
    }
    let failed = jobs.iter().any(|j| !j.done || j.status != "succeeded")
        || rows.iter().any(|r| {
            r.verdict == Some(Verdict::Failed) && r.reason_class == Some(ReasonClass::Infra)
        });
    let jv: Vec<_> = jobs.iter().map(|j| json!({ "job_id": j.id, "name": j.name, "status": if j.done { &j.status } else { "timeout" }, "error": j.error })).collect();
    let results: Vec<_> = rows.iter().map(|r| {
        let cand = r.candidate.as_deref().or(r.run_id.as_deref());
        let v = r.verdict.map_or(r.kind.as_str(), Verdict::as_str);
        json!({ "job_id": row_job(r), "run_id": r.run_id, "candidate": cand, "capability": r.capability, "verdict": v, "score": r.score, "metric": r.metric, "baseline": r.baseline, "reason": row_reason(r) })
    }).collect();
    let mut out = json!({ "ok": !failed, "project": p, "jobs": jv, "verdicts": verdict_counts(&rows), "results": results });
    if let Some(s) = spec {
        out["spec"] = json!(s);
    }
    out.to_string()
}

fn verdict_counts(rows: &[LedgerRow]) -> BTreeMap<&str, u64> {
    let mut counts = BTreeMap::new();
    for r in rows {
        *counts
            .entry(r.verdict.map_or("pending", Verdict::as_str))
            .or_default() += 1;
    }
    counts
}

fn wait_text(v: &Value, out: &mut String) {
    let jobs = arr(v, "jobs");
    let ok_n = jobs
        .iter()
        .filter(|j| sv(j, "status", "") == "succeeded")
        .count();
    let vs: Vec<_> = match field(v, "verdicts") {
        Some(Value::Obj(m)) => m
            .iter()
            .map(|(k, c)| format!("{} {k}", compact(c)))
            .collect(),
        _ => Vec::new(),
    };
    let v_sfx = if vs.is_empty() {
        String::new()
    } else {
        format!("; {}", vs.join(", "))
    };
    let spec = opt_s(v, "spec").map_or_else(String::new, |s| format!(" (spec {})", short(&s)));
    let (st, p) = (
        if is_true(v, "ok") { "done" } else { "failed" },
        sv(v, "project", ""),
    );
    let _ = writeln!(
        out,
        "{p}{spec}: {st} ({ok_n}/{} jobs succeeded{v_sfx})",
        jobs.len()
    );
    if !jobs.is_empty() {
        let js: Vec<_> = jobs
            .iter()
            .map(|j| {
                let n = opt_s(j, "name").map_or_else(String::new, |s| format!(" {s}"));
                let e = opt_s(j, "error").map_or_else(String::new, |s| format!(": {s}"));
                format!("{}{n} ({}{e})", sv(j, "job_id", "-"), sv(j, "status", "-"))
            })
            .collect();
        let _ = writeln!(out, "jobs: {}", js.join("; "));
    }
    let results = arr(v, "results");
    if !results.is_empty() {
        let hdr = ["job_id", "candidate", "head", "verdict", "score", "reason"];
        let cells: Vec<_> = results
            .iter()
            .map(|r| {
                let f = num4(r, "score");
                let sc = if f == "-" {
                    f
                } else {
                    opt_s(r, "metric").map_or(f.clone(), |m| format!("{f} {m}"))
                };
                vec![
                    sv(r, "job_id", "-"),
                    sv(r, "candidate", "-"),
                    sv(r, "capability", "-"),
                    sv(r, "verdict", "-"),
                    sc,
                    sv(r, "reason", ""),
                ]
            })
            .collect();
        grid(&hdr, &cells, 0, out);
    }
}

fn train_loop(args: &[String]) -> Result<String, String> {
    let (p, query) = (pos(args, 0)?, train_q(args)?);
    let max: u64 = opt_num(args, "--max", 0)?;
    let pause: u64 = opt_num(args, "--pause", 60)?.max(5);
    let (as_json, follow) = (has(args, "--json"), has(args, "--follow"));
    let say = |line: &str| emit(&format!("{line}\n"));
    let nap = |s: u64| sleep(Duration::from_secs(s));
    let sync_cmd = (!has(args, "--no-sync"))
        .then(|| opt(args, "--sync").or_else(|| (p == META_PROJECT).then(|| "watt-meta".into())))
        .flatten();
    let (mut done, mut errors, mut waiting, mut pending_rid) = (0u64, 0u32, false, None::<String>);
    while max == 0 || done < max {
        if let Some(cmd) = sync_cmd.as_deref().filter(|_| !waiting) {
            match Command::new("sh").args(["-c", cmd]).output() {
                Ok(o) if o.status.success() && !as_json => {
                    let s = String::from_utf8_lossy(&o.stdout);
                    say(&format!(
                        "{p}: sync: {}",
                        s.trim().lines().last().unwrap_or("ok")
                    ));
                }
                Ok(o) if !o.status.success() => {
                    let s = String::from_utf8_lossy(&o.stderr);
                    say(&format!(
                        "{p}: sync `{cmd}` failed ({}): {}; training on the previous dataset",
                        o.status,
                        redact_reason(s.trim())
                    ));
                }
                Ok(_) => {}
                Err(e) => say(&format!(
                    "{p}: sync `{cmd}`: {e}; training on the previous dataset"
                )),
            }
        }
        let rid = pending_rid.get_or_insert_with(request_id).clone();
        let reply = match start_sweep("train", p, &query, &rid) {
            Ok(r) => {
                pending_rid = None;
                r
            }
            Err(e) if e.contains(": HTTP 409") => {
                pending_rid = None;
                if e.contains("\"saturated\":true") || e.contains("\"saturated\": true") {
                    if as_json {
                        say(&json!({ "project": p, "saturated": true }).to_string());
                    } else {
                        say(&format!(
                            "{p}: training saturated on current dataset; exiting loop cleanly"
                        ));
                    }
                    return Ok(String::new());
                }
                if !std::mem::replace(&mut waiting, true) && !as_json {
                    say(&format!("{p}: a sweep is running; waiting for it to end"));
                }
                nap(pause);
                continue;
            }
            Err(e) => {
                errors += 1;
                let bo = (pause << errors.min(6)).min(900);
                say(&format!("{p}: {} (retry in {bo}s)", redact_reason(&e)));
                nap(bo);
                continue;
            }
        };
        (errors, waiting) = (0, false);
        let v: JValue = serde_json::from_str(&reply).map_err(|e| format!("train reply: {e}"))?;
        let jobs: Vec<String> = sweep_jobs(&v).into_iter().map(|j| j.id).collect();
        if jobs.is_empty() {
            say(&format!(
                "{p}: the planner started no jobs; retry in {pause}s"
            ));
            nap(pause);
            continue;
        }
        if !as_json {
            say(&format!(
                "{p}: sweep {} started: {}",
                done + 1,
                jobs.join(", ")
            ));
        }
        if follow {
            poll_jobs(sweep_jobs(&v), pause.min(5), true, as_json);
        }
        let (started, mut said, mq) = (Instant::now(), false, model_q(args));
        let rows = loop {
            let mine: Vec<LedgerRow> = match ledger(p, &mq) {
                Ok(rs) => rs
                    .into_iter()
                    .filter(|r| row_job(r).is_some_and(|j| jobs.iter().any(|x| x == j)))
                    .collect(),
                Err(e) => {
                    if !std::mem::replace(&mut said, true) {
                        say(&format!("{p}: {} (retrying)", redact_reason(&e)));
                    }
                    Vec::new()
                }
            };
            if jobs
                .iter()
                .all(|j| mine.iter().any(|r| row_job(r) == Some(j)))
                || started.elapsed().as_secs() > 6 * 3600
            {
                break mine;
            }
            nap(pause.min(30));
        };
        done += 1;
        say(&sweep_summary(p, &mq, done, &jobs, &rows, as_json));
        if max == 0 || done < max {
            if !as_json {
                say(&format!("{p}: next sweep in {pause}s"));
            }
            nap(pause);
        }
    }
    Ok(String::new())
}

fn row_job(r: &LedgerRow) -> Option<&str> {
    r.job_id
        .as_deref()
        .or_else(|| r.run_id.as_deref().and_then(|id| id.strip_prefix("job-")))
}

fn sweep_summary(
    p: &str,
    query: &str,
    n: u64,
    jobs: &[String],
    rows: &[LedgerRow],
    as_json: bool,
) -> String {
    let counts = verdict_counts(rows);
    let mut models: Vec<&str> = rows.iter().map(|r| r.model.as_str()).collect();
    models.sort_unstable();
    models.dedup();
    let gen = get(&format!("/v1/projects/{p}{query}"))
        .ok()
        .and_then(|t| parse_j(&t))
        .and_then(|v| {
            v.get("generation").and_then(|g| {
                g.as_str()
                    .map(String::from)
                    .or_else(|| g.as_u64().map(|x| x.to_string()))
            })
        })
        .unwrap_or_else(|| "-".into());
    let vs = models
        .iter()
        .filter_map(|m| vs_live_line(&project_view(p, m, rows, None)))
        .collect::<Vec<_>>()
        .join("; ");
    if as_json {
        return json!({ "project": p, "sweep": n, "jobs": jobs, "verdicts": counts, "generation": gen, "vs_live": vs }).to_string();
    }
    let verdicts: Vec<_> = counts.iter().map(|(k, c)| format!("{c} {k}")).collect();
    let vs = if vs.is_empty() { vs } else { format!("; {vs}") };
    format!(
        "{p}: sweep {n} done: {} rows ({}); champion gen {gen}{vs}",
        rows.len(),
        verdicts.join(", ")
    )
}

fn request_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(t);
    h.write_u64(n);
    let a = h.finish();
    h.write_u64(1);
    format!("{a:016x}{:016x}", h.finish())
}

fn start_sweep(cmd: &str, p: &str, query: &str, rid: &str) -> Result<String, String> {
    let (path, body) = (
        format!("/v1/projects/{p}/train{query}"),
        json!({ "request_id": rid }).to_string(),
    );
    let timeout = Duration::from_secs(
        env::var("WATT_TRAIN_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(120),
    );
    let (started, mut lost, mut wait) = (Instant::now(), 0u32, 1u64);
    loop {
        let in_prog = match http_req("POST", &path, Some(&body), Some(cmd), Some(timeout)) {
            Ok(reply) => return Ok(reply),
            Err(e) if e.contains(": HTTP 409") => {
                if !e.to_ascii_lowercase().contains("being submitted") {
                    return Err(format!("a sweep is already running for {p}: follow it with `watt-rl runs {p}` ({e})"));
                }
                true
            }
            Err(e) => {
                let gw = [502, 503, 504, 524]
                    .iter()
                    .any(|c| e.contains(&format!(": HTTP {c}")));
                if (e.contains(": HTTP ") && !gw) || lost >= 3 {
                    return Err(e);
                }
                lost += 1;
                eprintln!("{cmd}: {} (retrying request_id {rid})", redact_reason(&e));
                false
            }
        };
        if in_prog && started.elapsed().as_secs() > 900 {
            return Err(format!("{cmd}: request_id {rid} still being submitted after 15 min; see `watt-rl runs {p}`"));
        }
        sleep(Duration::from_secs(wait));
        wait = (wait * 2).min(10);
    }
}

fn train_text(v: &Value, out: &mut String) {
    let header = ["job_id", "feature", "arch", "hidden", "name"];
    let row = |j: &Value, id: Option<&str>| -> Vec<String> {
        header
            .iter()
            .map(|k| match (*k, id) {
                ("feature", _) => fs_s(j, "name")
                    .and_then(|n| watt_rl_sdk::planner::Feature::of_name(&n))
                    .map_or_else(|| "top".into(), |f| f.suffix().into()),
                ("job_id", Some(id)) => id.into(),
                _ => sv(j, k, "-"),
            })
            .collect()
    };
    let mut cells = Vec::new();
    for j in arr(v, "jobs") {
        cells.push(row(j, None));
        cells.extend(arr(j, "candidates").iter().map(|c| row(c, Some("  -"))));
    }
    if cells.is_empty() {
        out.push_str("no jobs started\n");
    } else {
        grid(&header, &cells, 0, out);
    }
    for r in arr(v, "refused") {
        let what = ["feature", "name", "arch"]
            .iter()
            .find_map(|k| fs_s(r, k))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "refused {what}: {}",
            field(r, "reason").map_or_else(|| compact(r), compact)
        );
    }
    if let Some(m) = field(v, "meta_shadow") {
        let _ = writeln!(out, "shadow (champion gen {}): heuristic picks {}, Meta picks {} (agree: {}); Meta beats heuristic: {}", sv(m, "champion_generation", "-"), sv(m, "heuristic_pick", "-"), sv(m, "meta_pick", "-"), sv(m, "agree", "-"), sv(m, "meta_beats_heuristic", "-"));
        gate_text(m, views_of(v).1.as_ref(), out);
    }
    if let Some(f) = fs_s(v, "follow") {
        let _ = writeln!(out, "follow: {f}");
    }
}

fn try_spec(args: &[String]) -> Result<String, String> {
    const EDITS: &[&str] = &[
        "--outcome",
        "--reward",
        "--curriculum",
        "--latency-us",
        "--add-outcome",
        "--drop-head",
        "--quantiles",
    ];
    let (p, mode) = (pos(args, 0)?, sweep_mode(args)?);
    if !args.windows(2).any(|w| EDITS.contains(&w[0].as_str())) {
        return Err(format!("try needs an edit: {TRY_EDITS}"));
    }
    let raw = http_req(
        "GET",
        &format!("/v1/projects/{p}/spec"),
        None,
        Some("try"),
        None,
    )?;
    let mut spec = ProjectSpec::from_json(&raw).map_err(|e| format!("{p} spec: {e}"))?;
    let diff = apply_cli_edits(&mut spec, args)?;
    let id = spec.version_id();
    post("/v1/rl/specs", &spec.to_json(), "try")?;
    let model = opt(args, "--model").unwrap_or_else(|| spec.model.clone());
    let q = format!("?model={model}&spec={id}");
    let reply = start_sweep("try", p, &q, &request_id())?;
    let reply = parse_j(&reply).unwrap_or(JValue::String(reply));
    let note = "try jobs never promote (capped at Hold); to adopt the edit, change the project code and sync";
    let env = json!({ "spec": id, "diff": diff, "reply": reply, "note": note }).to_string();
    let mq = model_query(Some(&model));
    finish_sweep(("try", p, &mq, Some(&id)), mode, args, &reply, env)
}

fn edit_text(d: &Value) -> String {
    let s = |k| sv(d, k, "");
    format!(
        "{} ({}): {} -> {}",
        s("head"),
        s("kind"),
        s("old"),
        s("new")
    )
}

// ------------------------------------------------------------------------------- spec edits

const TRY_EDITS: &str = "--outcome 'name=<query>', --reward 'act=<query>', --curriculum \
                         'name=center,lo,hi', --latency-us N, --add-outcome 'name=<query>' \
                         [--quantiles 0.1,0.5,0.9], --drop-head NAME";

fn apply_cli_edits(spec: &mut ProjectSpec, args: &[String]) -> Result<Vec<JValue>, String> {
    let p = spec.project.clone();
    let named = |flag: &str, v: &str| {
        v.split_once('=')
            .map(|(n, r)| (n.trim().to_string(), r.trim().to_string()))
            .ok_or_else(|| format!("{flag} `{v}`: write it as name=<value>"))
    };
    let nums = |flag: &str, v: &str| -> Result<Vec<f64>, String> {
        v.split(',')
            .map(|x| {
                x.trim()
                    .parse()
                    .ok()
                    .filter(|f: &f64| f.is_finite())
                    .ok_or_else(|| format!("{flag}: `{x}` is not a number"))
            })
            .collect()
    };
    let entry = |h: &str, k: &str, old: Option<String>, new: Option<String>| json!({ "head": h, "kind": k, "old": old, "new": new });
    let mut quantiles = opt(args, "--quantiles")
        .map(|q| nums("--quantiles", &q))
        .transpose()?;
    let n_adds = args.windows(2).filter(|w| w[0] == "--add-outcome").count();
    if quantiles.is_some() && n_adds != 1 {
        return Err("--quantiles goes with exactly one --add-outcome".into());
    }
    let mut diff = Vec::new();
    let no_item = |k: &str, name: &str, xs: &[&str]| {
        format!("no {k} `{name}` in {p} ({k}s: {})", join_or(xs, "none"))
    };
    for w in args.windows(2) {
        let (flag, v) = (w[0].as_str(), w[1].as_str());
        let d = match flag {
            "--outcome" | "--reward" => {
                let ((name, q), act) = (named(flag, v)?, flag == "--reward");
                let query = spec
                    .events
                    .check_query(&q)
                    .map_err(|m| format!("{name}: {m}"))?
                    .to_string();
                let slot = if act {
                    spec.acts
                        .iter_mut()
                        .find(|a| a.name == name)
                        .map(|a| &mut a.reward)
                } else {
                    spec.outcomes
                        .iter_mut()
                        .find(|o| o.name == name)
                        .map(|o| &mut o.query)
                };
                let Some(slot) = slot else {
                    let hs: Vec<_> = if act {
                        spec.acts.iter().map(|a| a.name.as_str()).collect()
                    } else {
                        spec.outcomes.iter().map(|o| o.name.as_str()).collect()
                    };
                    return Err(no_item(if act { "act" } else { "outcome" }, &name, &hs));
                };
                let old = std::mem::replace(slot, query.clone());
                if old == query {
                    return Err(format!("{name}: the query is unchanged ({query})"));
                }
                entry(
                    &name,
                    if act { "reward" } else { "outcome" },
                    Some(old),
                    Some(query),
                )
            }
            "--curriculum" => {
                let (name, r) = named(flag, v)?;
                let [c, lo, hi] = nums(flag, &r)?[..] else {
                    return Err(format!("--curriculum `{v}`: write it as name=center,lo,hi"));
                };
                let sim = spec
                    .simulator
                    .as_mut()
                    .ok_or_else(|| format!("--curriculum: {p} declares no simulator"))?;
                let Some(param) = sim.curriculum.iter_mut().find(|x| x.name == name) else {
                    let ns: Vec<_> = sim.curriculum.iter().map(|x| x.name.as_str()).collect();
                    return Err(format!(
                        "no curriculum parameter `{name}` in {p} (parameters: {})",
                        join_or(&ns, "none")
                    ));
                };
                let old = format!("{},{},{}", param.center, param.lo, param.hi);
                (param.center, param.lo, param.hi) = (c, lo, hi);
                let new = format!("{c},{lo},{hi}");
                if old == new {
                    return Err(format!("{name}: the curriculum is unchanged ({new})"));
                }
                entry(&name, "curriculum", Some(old), Some(new))
            }
            "--latency-us" => {
                let us: u32 =
                    v.parse().ok().filter(|&n| n > 0).ok_or_else(|| {
                        format!("--latency-us needs a positive integer, got `{v}`")
                    })?;
                let old = spec.latency_us.replace(us);
                if old == Some(us) {
                    return Err(format!("latency_us: unchanged ({us})"));
                }
                entry(
                    "latency_us",
                    "latency",
                    old.map(|o| o.to_string()),
                    Some(us.to_string()),
                )
            }
            "--add-outcome" => {
                let (name, q) = named(flag, v)?;
                let query = spec
                    .events
                    .check_query(&q)
                    .map_err(|m| format!("{name}: {m}"))?
                    .to_string();
                if spec.head_names().contains(&name.as_str()) {
                    return Err(format!(
                        "`{name}` is already a head of {p}; edit it with --outcome"
                    ));
                }
                let qs = quantiles.take().unwrap_or_default();
                let new = if qs.is_empty() {
                    query.clone()
                } else {
                    let s: Vec<_> = qs.iter().map(f64::to_string).collect();
                    format!("{query} quantiles {}", s.join(","))
                };
                spec.outcomes.push(OutcomeDef {
                    name: name.clone(),
                    query,
                    quantiles: qs,
                    live: None,
                    scope: None,
                    critical: None,
                });
                entry(&name, "add_outcome", None, Some(new))
            }
            "--drop-head" => {
                let name = v.trim();
                let old = if let Some(i) = spec.outcomes.iter().position(|o| o.name == name) {
                    spec.outcomes.remove(i).query
                } else if let Some(i) = spec.acts.iter().position(|a| a.name == name) {
                    spec.acts.remove(i).reward
                } else if let Some(i) = spec.ranks.iter().position(|r| r.name == name) {
                    spec.ranks.remove(i).relevance
                } else {
                    return Err(no_item("head", name, &spec.head_names()));
                };
                entry(name, "drop_head", Some(old), None)
            }
            _ => continue,
        };
        diff.push(d);
    }
    if !diff.is_empty() {
        spec.validate().map_err(|e| e.to_string())?;
    }
    Ok(diff)
}

// ------------------------------------------------------------------------------- plan, elo, audit

fn plan(args: &[String]) -> Result<String, String> {
    let body = get(&format!(
        "/v1/projects/{}/plan{}",
        pos(args, 0)?,
        model_q(args)
    ))?;
    let body = body.trim();
    if body.is_empty() || body == "null" {
        return Ok("[]".into());
    }
    watt_rl_sdk::planner::parse_plan(body).map_err(|e| format!("plan: {e}"))?;
    Ok(body.into())
}

fn elo(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    match get(&format!("/v1/projects/{p}/elo{}", model_q(args))) {
        Ok(body) => {
            EloHistory::from_json(&body).map_err(|e| format!("elo: {e}"))?;
            Ok(body.trim().into())
        }
        Err(e) if e.contains(": HTTP 404") => {
            let view = fetch_view(p, opt(args, "--model").as_deref())
                .ok_or_else(|| format!("{p}: no Elo history and no ledger rows yet"))?;
            if !has(args, "--json") {
                eprintln!("note: Mission Control has no /elo route; computed from the ledger");
            }
            Ok(view.history.to_json())
        }
        Err(e) => Err(e),
    }
}

fn audit(args: &[String]) -> Result<String, String> {
    let (top, outcome): (usize, _) = (opt_num(args, "--top", 20)?, opt(args, "--outcome"));
    let job = opt(args, "--job").or_else(|| positional(args).last().map(|s| (*s).into()));
    let body = if let Some(job) = job.filter(|_| opt(args, "--eval").is_none()) {
        let job = job.strip_prefix("job-").unwrap_or(&job);
        let mapped;
        let (job, cand) = match job.split_once('#') {
            Some((j, c)) => {
                mapped = positional(args)
                    .first()
                    .filter(|p| **p != job)
                    .and_then(|p| ledger(p, "").ok())
                    .and_then(|rs| rs.into_iter().find(|r| r.run_id.as_deref() == Some(job)))
                    .and_then(|r| r.job_id);
                (mapped.as_deref().unwrap_or(j), Some(c.to_string()))
            }
            None => (job, opt(args, "--candidate")),
        };
        let q = cand
            .as_deref()
            .map_or_else(String::new, |c| format!("?candidate={c}"));
        get(&format!("/v1/train/jobs/{job}/disagreements{q}")).map_err(|e| {
            if e.contains(": HTTP 404") {
                let cs = cand.as_deref().map_or_else(String::new, |c| format!(" candidate {c}"));
                format!("job {job}{cs}: no disagreements artifact (jobs before 2026-12-04 predate it; a packed job's are per candidate: pass its run id `<job>#<candidate>` or --candidate NAME, see watt-rl runs <project>)")
            } else { e }
        })?
    } else {
        let path = opt(args, "--eval").ok_or("--job <id> or --eval <eval.json> is required")?;
        let eval = JobEval::from_json(&read_str(&path)?).map_err(|e| format!("{path}: {e}"))?;
        let id = &eval.job_id;
        eval.disagreements
            .as_ref()
            .ok_or_else(|| format!("job {id}: eval.json has no disagreements artifact"))?
            .to_json()
    };
    let body = match ArtifactRef::from_json(&body) {
        Ok(art) => {
            let store = watt_client::ContentStore::new(watt_client::R2Config::from_env()?);
            String::from_utf8(store.get_bytes(&art)?)
                .map_err(|_| "disagreements artifact is not UTF-8")?
        }
        Err(_) => body,
    };
    let doc = JobDisagreements::from_json(&body).map_err(|e| format!("disagreements: {e}"))?;
    let sel = doc
        .heads
        .into_iter()
        .filter(|h| outcome.as_ref().is_none_or(|o| *o == h.head))
        .map(|h| (h.rows.len(), top_disagreements(&h.head, h.rows, top)));
    let mut out = JObj::new();
    out.f("job_id", doc.job_id);
    if let Some(path) = opt(args, "--out") {
        let (mut buf, mut written, mut heads) = (String::new(), 0usize, Vec::new());
        for (total, h) in sel {
            written += h.rows.len();
            heads.push(jobj!("head" => &h.head, "written" => h.rows.len(), "total" => total));
            for r in h.rows {
                let _ = writeln!(
                    buf,
                    "{}",
                    jobj!("entity" => r.entity, "ts_ms" => r.ts_ms, "head" => &h.head, "pred" => r.score, "label" => r.label, "event_ref" => r.event_ref, "score" => JValue::Null, "reason" => JValue::Null)
                );
            }
        }
        write_file(&path, &buf)?;
        out.f("out", path)
            .f("written", written)
            .raw("heads", &jarr(&heads));
        return Ok(out.done());
    }
    let heads: Vec<String> = sel
        .map(|(total, h)| {
            let rows: Vec<_> = h
                .rows
                .into_iter()
                .map(|r| jobj!("event_ref" => r.event_ref, "entity" => r.entity, "ts_ms" => r.ts_ms, "label" => r.label, "score" => r.score, "confidence" => r.confidence))
                .collect();
            let mut o = JObj::new();
            o.f("head", h.head).f("total", total).raw("rows", &jarr(&rows));
            o.done()
        })
        .collect();
    out.raw("heads", &jarr(&heads));
    Ok(out.done())
}

fn write_file(path: &str, body: &str) -> Result<(), String> {
    let p = Path::new(path).parent().unwrap_or(Path::new(""));
    if !p.as_os_str().is_empty() {
        ctx(p.display(), fs::create_dir_all(p))?;
    }
    ctx(path, fs::write(path, body))
}

// ------------------------------------------------------------------------------- local tape

fn load_spec(args: &[String]) -> Result<ProjectSpec, String> {
    let p = opt(args, "--spec").ok_or("--spec <spec.json> is required")?;
    checked_spec(&read_str(&p)?)
}

struct Rec {
    tenant: u32,
    group: Option<u64>,
    global: bool,
    kind: u16,
    ts: i64,
    features: Vec<f32>,
}
struct Tape {
    spec: CompiledSpec,
    recs: Vec<Rec>,
    entities: BTreeMap<u32, Vec<usize>>,
    end_ms: i64,
    span: i64,
    edits: Vec<JValue>,
}
fn slot_of<'a>(r: &'a Rec, s: &'a watt_rl_sdk::schema::spec::EventSchema) -> SlotEvent<'a> {
    SlotEvent {
        schema: s,
        kind: r.kind,
        ts_ms: r.ts,
        features: &r.features,
    }
}

fn load(args: &[String]) -> Result<Tape, String> {
    let mut spec = load_spec(args)?;
    let edits = apply_cli_edits(&mut spec, args)?;
    let spec = spec.compile().map_err(|e| e.to_string())?;
    let dir = opt(args, "--tape").ok_or("--tape <dir> is required")?;
    let mut files: Vec<_> = ctx(&dir, fs::read_dir(&dir))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".wt02") || n.ends_with(".wt02.zst"))
        })
        .collect();
    files.sort();
    let (obs_dim, mut recs) = (spec.spec.events.obs_dim as usize, Vec::new());
    for path in &files {
        let raw_bytes = ctx(path.display(), fs::read(path))?;
        let is_zst = path
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("zst"))
            || raw_bytes.starts_with(b"\x28\xb5\x2f\xfd");
        let bytes = if is_zst {
            zstd::stream::decode_all(raw_bytes.as_slice())
                .map_err(|e| format!("{}: zstd decompress: {e}", path.display()))?
        } else {
            raw_bytes
        };
        let mut shard = Wt02ShardReader::new(&bytes).map_err(|e| e.to_string())?;
        while let Some(raw) = shard.next_raw() {
            let rec = TapeRecordRef::decode(raw.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let mut features = vec![0.0; obs_dim];
            rec.copy_features_into(&mut features);
            recs.push(Rec {
                tenant: rec.tenant_id,
                group: rec.group_id(),
                global: rec.is_global(),
                kind: rec.stream_id,
                ts: rec.ts_ms,
                features,
            });
        }
    }
    let mut entities: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, r) in recs.iter().enumerate() {
        entities.entry(r.tenant).or_default().push(i);
    }
    let start_ms = recs.iter().map(|r| r.ts).min().unwrap_or(i64::MAX);
    let end_ms = recs.iter().map(|r| r.ts).max().unwrap_or(i64::MIN);
    Ok(Tape {
        spec,
        recs,
        entities,
        end_ms,
        span: end_ms.saturating_sub(start_ms).max(0),
        edits,
    })
}

fn label_value(spec: &ProjectSpec, k: usize, l: &HeadLabels, i: usize) -> JValue {
    let act = k.wrapping_sub(spec.outcomes.len());
    match l {
        HeadLabels::Outcome(v) | HeadLabels::Rank(v) => {
            v[i].map_or(JValue::Null, |x| jnum6(x.into()))
        }
        HeadLabels::Act(v) => v[i].map_or(JValue::Null, |a| {
            let c = spec.acts[act]
                .choices
                .get(usize::from(a.choice))
                .map_or("?", String::as_str);
            json!({ "choice": c, "reward": jnum6(a.reward.into()) })
        }),
        HeadLabels::FactoredAct(v) => v[i].as_ref().map_or(JValue::Null, |a| {
            let cs: Vec<&str> = spec.acts[act]
                .factors
                .iter()
                .zip(&a.choices)
                .map(|(f, idx)| f.choices.get(usize::from(*idx)).map_or("?", String::as_str))
                .collect();
            json!({ "choices": cs, "reward": jnum6(a.reward.into()) })
        }),
    }
}

fn timeline(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    if has(args, "--list") {
        let rows: Vec<_> = t
            .entities
            .iter()
            .map(|(&e, v)| jobj!("entity" => e, "events" => v.len()))
            .collect();
        return Ok(jarr(&rows));
    }
    let raw = positional(args)
        .first()
        .copied()
        .ok_or("timeline needs an <entity> id or --list (watt-rl timeline --help)")?;
    let tail = raw.rsplit('=').next().unwrap_or(raw);
    let tenant = tail
        .parse()
        .ok()
        .map(watt_rl_sdk::mind::tenant_id)
        .ok_or_else(|| {
            format!("entity must be the numeric entity id, not `{raw}` (watt-rl timeline --list)")
        })?;
    let evs = t.entities.get(&tenant).ok_or("no events for that entity")?;
    let sl: Vec<_> = evs
        .iter()
        .map(|&i| slot_of(&t.recs[i], &t.spec.spec.events))
        .collect();
    let (labels, names) = (t.spec.labels(&sl, t.end_ms), t.spec.spec.head_names());
    let mut rows = Vec::with_capacity(sl.len());
    for (i, e) in sl.iter().enumerate() {
        let mut o = JObj::new();
        o.f("ts_ms", e.ts_ms)
            .f("ts", iso(e.ts_ms))
            .f("kind", e.kind());
        let heads: BTreeMap<_, _> = names
            .iter()
            .zip(&labels)
            .enumerate()
            .map(|(k, (&h, l))| (h, label_value(&t.spec.spec, k, l, i)))
            .collect();
        for (h, v) in heads {
            o.f(h, v);
        }
        rows.push(o.done());
    }
    let arr_s = jarr(&rows);
    if t.edits.is_empty() {
        Ok(arr_s)
    } else {
        let mut o = JObj::new();
        o.f("edits", &t.edits).raw("events", &arr_s);
        Ok(o.done())
    }
}

fn req<T>(v: Option<T>, loc: &str, msg: &str) -> Result<T, String> {
    v.ok_or_else(|| format!("{loc}: {msg}"))
}

fn relabel_batch(batch: &str, args: &[String]) -> Result<String, String> {
    let stem = batch.strip_suffix(".jsonl").unwrap_or(batch);
    let out = opt(args, "--out").unwrap_or_else(|| format!("{stem}.overlay.jsonl"));
    let field_ov = opt(args, "--field");
    let ekey = opt(args, "--entity-key").unwrap_or_else(|| "entity".into());
    let (mut buf, mut applied, mut skipped) = (String::new(), 0usize, 0usize);
    let mut heads = BTreeMap::<String, usize>::new();
    let ok_e = |v: &JValue| v.is_i64() || v.is_u64() || v.as_str().is_some_and(|s| !s.is_empty());
    for (idx, line) in read_str(batch)?.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let loc = format!("{batch}:{}", idx + 1);
        let v: JValue = serde_json::from_str(line).map_err(|e| format!("{loc}: {e}"))?;
        let m = req(v.as_object(), &loc, "expected JSON object")?;
        let Some(sv) = m.get("score").filter(|v| !v.is_null()) else {
            skipped += 1;
            continue;
        };
        let sc = sv.as_f64().filter(|x| x.is_finite());
        let score = req(sc, &loc, "`score` must be a finite number")?;
        let ent = req(
            m.get("entity").filter(|v| ok_e(v)),
            &loc,
            "missing `entity`",
        )?;
        let ts = req(
            m.get("ts_ms").and_then(JValue::as_i64),
            &loc,
            "`ts_ms` must be integer milliseconds",
        )?;
        let h = jstr(&v, "head").filter(|s| !s.is_empty());
        let field = req(
            field_ov.as_deref().or(h),
            &loc,
            "missing `head` (or pass --field)",
        )?;
        let mut row = JObj::new();
        row.f(&ekey, ent).f("ts_ms", ts).f(field, score);
        let _ = writeln!(buf, "{}", row.done());
        applied += 1;
        *heads.entry(field.into()).or_default() += 1;
    }
    if has(args, "--strict") && applied == 0 {
        return Err(format!("{batch}: no scored rows ({skipped} skipped)"));
    }
    write_file(&out, &buf)?;
    let r = jobj!("batch" => batch, "out" => out, "applied" => applied, "skipped" => skipped, "heads" => heads);
    Ok(r)
}

fn relabel(args: &[String]) -> Result<String, String> {
    if let Some(batch) = opt(args, "--batch") {
        return relabel_batch(&batch, args);
    }
    let t = load(args)?;
    let spec = &t.spec.spec;
    let tape: Vec<_> = t
        .recs
        .iter()
        .map(|r| TapeEvent {
            tenant: r.tenant,
            group: r.group,
            global: r.global,
            event: slot_of(r, &spec.events),
        })
        .collect();
    let (labels, types, n) = (
        t.spec.tape_labels(&tape, t.end_ms),
        t.spec.outcome_types(),
        tape.len(),
    );
    let mean_of = |xs: &[f64]| {
        jnum6(if xs.is_empty() {
            f64::NAN
        } else {
            xs.iter().sum::<f64>() / xs.len() as f64
        })
    };
    let mut heads = Vec::new();
    for (i, (name, l)) in spec.head_names().into_iter().zip(&labels).enumerate() {
        let (_, pos) = l.counts();
        let is_bool = types.get(i) == Some(&ValueType::Bool);
        let (mut positives, mut mean, mut mean_reward, mut choices) = (None, None, None, None);
        let (ty, labelled) = match l {
            HeadLabels::Outcome(v) => {
                let vals: Vec<f64> = v.iter().flatten().map(|&x| f64::from(x)).collect();
                if is_bool {
                    (positives, mean) = (
                        Some(pos),
                        Some(jnum6(pos as f64 / vals.len().max(1) as f64)),
                    );
                    ("bool", vals.len())
                } else {
                    mean = Some(mean_of(&vals));
                    ("number", vals.len())
                }
            }
            HeadLabels::Rank(v) => ("rank", v.iter().flatten().count()),
            HeadLabels::Act(v) => {
                let act = &spec.acts[i - spec.outcomes.len()];
                let mut counts = vec![0usize; act.choices.len()];
                let mut r = Vec::new();
                for a in v.iter().flatten() {
                    if let Some(c) = counts.get_mut(usize::from(a.choice)) {
                        *c += 1;
                    }
                    r.push(f64::from(a.reward));
                }
                mean_reward = Some(mean_of(&r));
                choices = Some(
                    act.choices
                        .iter()
                        .zip(counts)
                        .map(|(c, k)| (c.as_str(), k))
                        .collect::<BTreeMap<_, _>>(),
                );
                ("act", r.len())
            }
            HeadLabels::FactoredAct(v) => {
                let r: Vec<f64> = v.iter().flatten().map(|a| f64::from(a.reward)).collect();
                mean_reward = Some(mean_of(&r));
                ("factored_act", r.len())
            }
        };
        let od = spec.outcomes.get(i);
        let q = od.and_then(|o| Query::parse(&o.query).ok());
        let warn = label_warning(q.as_ref(), labelled, is_bool.then_some(pos), t.span);
        let mut o = JObj::new();
        o.f("head", name)
            .opt("scope", od.and_then(|o| o.scope).map(|s| s.as_str()))
            .f("type", ty);
        o.opt("positives", positives)
            .opt("mean", mean)
            .opt("mean_reward", mean_reward);
        o.opt("choices", choices)
            .f("labelled", labelled)
            .f("coverage", jnum6(labelled as f64 / n.max(1) as f64))
            .opt("warning", warn);
        heads.push(o.done());
    }
    let mut out = JObj::new();
    if !t.edits.is_empty() {
        out.f("edits", &t.edits);
    }
    let sv_id = spec.version_id();
    out.f("spec_version", sv_id)
        .f("events", n)
        .f("tape_end_ms", t.end_ms)
        .raw("heads", &jarr(&heads));
    Ok(out.done())
}

// ------------------------------------------------------------------------------- champion

fn champion_pull(args: &[String]) -> Result<String, String> {
    let (p, current) = (pos(args, 0)?, remote_spec(pos(args, 0)?, args)?);
    let model = opt(args, "--model").unwrap_or_else(|| current.model.clone());
    let prefix = format!("{p}-{model}").to_ascii_lowercase();
    let dir = opt(args, "--out").unwrap_or_else(|| format!("champions/{prefix}"));
    let store = watt_client::ChampionStore::open(&dir).map_err(|e| format!("{dir}: {e}"))?;
    let path = store.champion_path();
    let tr = transport("champion pull")?;
    let (root, via) = (tr.root_label(), format!("{}/{prefix}", tr.root_label()));
    let watcher = watt_client::ChampionWatcher::from_transport(tr, &prefix, store);
    let downloaded = match watcher.poll_once()? {
        watt_client::ChampionSyncOutcome::NoRemoteManifest => {
            return Err(format!("no champion at {via}/champion/manifest.json"))
        }
        watt_client::ChampionSyncOutcome::UpToDate { .. } => false,
        watt_client::ChampionSyncOutcome::Updated { .. } => true,
    };
    let m = watcher
        .last_manifest()
        .ok_or("champion manifest missing after the pull")?;
    let (spec, spec_version, warning) = match champion_spec(p, &current.model, m.generation)? {
        Ok((s, v)) => (*s, Some(v), None),
        Err(w) => {
            let w = format!("{w}; wrote the project's current spec instead");
            if !has(args, "--json") {
                eprintln!("warning: {w}");
            }
            (current.clone(), None, Some(w))
        }
    };
    let spec_path = Path::new(&dir).join("spec.json");
    fs::write(&spec_path, spec.to_json()).map_err(|e| format!("{}: {e}", spec_path.display()))?;
    let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let loads = watt_rl_sdk::mind::Mind::new(&current, &bytes, 1).map(|_| ());
    let mut out = json!({
        "project": p, "model": spec.model, "generation": m.generation, "sha256": m.sha256,
        "bytes": bytes.len(), "path": path.display().to_string(), "spec": spec_path.display().to_string(),
        "spec_version": spec_version, "dir": dir, "source": m.source,
        "from": m.blob_key.as_ref().map_or_else(|| format!("{via}/{}", m.artifact_key), |b| format!("{root}/{b}")),
        "published": iso(i64::try_from(m.published_at_ms).unwrap_or(0)),
        "lockbox_score": jnum6(m.lockbox_score), "downloaded": downloaded, "loads": loads.is_ok(),
    });
    if let Err(e) = loads {
        out["load_error"] = json!(e.to_string());
    }
    if let Some(w) = warning {
        out["warning"] = json!(w);
    }
    Ok(out.to_string())
}

fn champion_spec(
    p: &str,
    model: &str,
    generation: u64,
) -> Result<Result<(Box<ProjectSpec>, String), String>, String> {
    let rows = ledger(p, &format!("?model={model}"))?;
    let mut live = watt_rl_sdk::wire::incumbents(p, model, &rows);
    live.sort_by_key(|r| {
        (
            r.generation != Some(generation),
            std::cmp::Reverse((r.generation, r.experiment_seq)),
        )
    });
    let Some(row) = live.first() else {
        return Ok(Err(format!("{p}/{model}: no live promoted ledger row")));
    };
    let v = live
        .iter()
        .filter(|r| r.generation == row.generation)
        .find_map(|r| r.spec_version.clone());
    let Some(v) = v else {
        let g = row.generation.unwrap_or(0);
        return Ok(Err(format!(
            "the champion's ledger row (generation {g}) has no spec_version"
        )));
    };
    let tag = format!("spec version {v}");
    let text = ctx(&tag, get(&format!("/v1/projects/{p}/spec?version={v}")))?;
    let spec = ctx(&tag, ProjectSpec::from_json(&text))?;
    Ok(Ok((Box::new(spec), v)))
}

// ------------------------------------------------------------------------------- cartridge

const CHECK_CHILD: &str = "WATT_RL_CHECK_CHILD";
const SIM_SPEC: &str = "WATT_SIM_SPEC";

fn cartridge_check(args: &[String]) -> Result<String, String> {
    let (args, resolved) = check_args(args)?;
    let lib = pos(&args, 0)?;
    let exe = env::current_exe().map_err(|e| format!("watt-rl: {e}"))?;
    let o = Command::new(exe)
        .args(["cartridge", "check"])
        .args(args.iter().filter(|a| *a != "--json"))
        .arg("--json")
        .env(CHECK_CHILD, "1")
        .envs(
            opt(&args, "--spec")
                .map(|p| (SIM_SPEC, fs::canonicalize(&p).unwrap_or_else(|_| p.into()))),
        )
        .output()
        .map_err(|e| format!("cartridge check: {e}"))?;
    let (mut rows, mut done, mut pass) = (Vec::new(), false, true);
    if let Some(r) = &resolved {
        let how = if r.downloaded { "downloaded" } else { "cached" };
        rows.push(json!({ "check": "resolve", "ok": true, "detail": format!("{} {} for {} (sha256 {}, {how}), prefix {}", r.library, r.version, r.triple, &r.sha256[..12.min(r.sha256.len())], r.prefix) }));
    }
    let (mut last, mut obs_width) = ("load".to_string(), None::<u32>);
    for v in String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(parse_j)
    {
        if let Some(e) = jstr(&v, "error") {
            return Err(e.into());
        } else if v.get("done").is_some() {
            done = true;
        } else if let Some(n) = v.get("obs_width").and_then(JValue::as_u64) {
            obs_width = u32::try_from(n).ok();
        } else {
            let ok = v.get("ok").and_then(JValue::as_bool).unwrap_or(false);
            pass &= ok;
            last = jstr(&v, "check").unwrap_or_default().into();
            rows.push(json!({ "check": last, "ok": ok, "detail": jstr(&v, "detail").unwrap_or_default() }));
        }
    }
    if !done {
        let err = String::from_utf8_lossy(&o.stderr);
        let mut ls = err.lines().skip_while(|l| !l.contains("panicked at"));
        let why = match (ls.next(), ls.next()) {
            (Some(at), Some(msg)) => format!("{msg} ({})", at.trim()),
            _ => err
                .lines()
                .last()
                .map_or_else(|| format!("{}", o.status), str::to_string),
        };
        rows.push(json!({ "check": "aborted", "ok": false, "detail": format!("the cartridge aborted the process after `{last}`: {why}") }));
        pass = false;
    }
    let mut out = json!({ "cartridge": lib, "pass": pass, "checks": rows });
    if let Some(r) = &resolved {
        out["resolved"] = json!({ "library": r.library, "version": r.version, "triple": r.triple, "sha256": r.sha256, "prefix": r.prefix, "path": r.path.display().to_string(), "downloaded": r.downloaded });
    }
    if let Some(w) = obs_width {
        out["obs_width"] = json!(w);
    }
    Ok(out.to_string())
}

fn check_args(args: &[String]) -> Result<(Vec<String>, Option<cartridge::Resolved>), String> {
    let at = positional_at(args).first().copied();
    let exts = [env::consts::DLL_SUFFIX, ".so", ".dylib"];
    let is_lib =
        |a: &str| a.contains('/') || exts.iter().any(|x| a.ends_with(x)) || Path::new(a).is_file();
    if at.is_some_and(|i| is_lib(&args[i])) {
        return Ok((args.to_vec(), None));
    }
    let (spec, spec_path) = if let Some(path) = opt(args, "--spec") {
        (load_spec(args)?, path)
    } else {
        let msg =
            "name a project (`<project> [--model M]`), --spec <spec.json>, or a built library";
        let p = pos(args, 0).map_err(|_| msg.to_string())?;
        let spec = remote_spec(p, args)?;
        let path = cartridge::cache_dir()
            .join("specs")
            .join(format!("{p}-{}.json", spec.model).to_ascii_lowercase())
            .display()
            .to_string();
        write_file(&path, &spec.to_json())?;
        (spec, path)
    };
    if spec.simulator.is_none() {
        return Err("the spec declares no simulator (.simulator(\"<library>:<prefix>\"))".into());
    }
    let tr = transport("resolving the simulator by name")?;
    let presigned = matches!(tr, WattTransport::Presigned(_));
    let r = cartridge::resolve_with(&spec, &tr, &cartridge::cache_dir()).map_err(|e| {
        if presigned { format!("{e} (read through Watt's presigned reads; with R2 credentials set, WATT_R2_*, it reads R2 directly)") } else { e }
    })?;
    let mut out = vec![r.path.display().to_string()];
    out.extend(
        args.iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != at)
            .map(|(_, a)| a.clone()),
    );
    if opt(args, "--spec").is_none() {
        out.extend(["--spec".into(), spec_path]);
    }
    if opt(args, "--prefix").is_none() {
        out.extend(["--prefix".into(), r.prefix.clone()]);
    }
    Ok((out, Some(r)))
}

fn cartridge_publish(args: &[String]) -> Result<String, String> {
    let path = pos(args, 0)?;
    let name = opt(args, "--name").ok_or(
        "--name <library> is required (the `<library>` of .simulator(\"<library>:<prefix>\"))",
    )?;
    let triple = opt(args, "--triple").unwrap_or_else(cartridge::host_triple);
    let bytes = ctx(path, fs::read(path))?;
    let version = opt(args, "--version");
    let obs_dims = publish_obs_dims(args, path, &name, &triple)?;
    let run_pub = |src: &dyn cartridge::CartridgeSource| {
        cartridge::publish(src, &bytes, &name, version.as_deref(), &triple, &obs_dims)
    };
    let (p, upload) = match transport("cartridge publish")? {
        WattTransport::Direct(store) => (run_pub(&store)?, "r2"),
        WattTransport::Presigned(cfg) => (
            run_pub(&cartridge::PresignedUploads::new(&cfg, &name))?,
            "presigned",
        ),
    };
    Ok(json!({
        "library": name, "version": p.manifest.version, "triple": p.triple,
        "key": p.artifact.key, "sha256": p.artifact.sha256, "bytes": p.artifact.bytes,
        "manifest": cartridge::manifest_key(&name), "triples": p.manifest.artifacts.keys().collect::<Vec<_>>(),
        "dropped": p.dropped, "upload": upload, "obs_dims": p.manifest.obs_dims,
    }).to_string())
}

fn publish_obs_dims(
    args: &[String],
    lib: &str,
    name: &str,
    triple: &str,
) -> Result<BTreeMap<String, u32>, String> {
    let (mut dims, prefix_override) = (BTreeMap::new(), opt(args, "--prefix"));
    for path in args.windows(2).filter(|w| w[0] == "--spec").map(|w| &w[1]) {
        let host = cartridge::host_triple();
        if triple != host {
            return Err(format!("--spec measures the build on this host ({host}), not {triple}: publish the {host} build with --spec; other triples of the same version keep its obs_dims"));
        }
        let spec = ctx(path, ProjectSpec::from_json(&read_str(path)?))?;
        let sim = req(
            spec.simulator.as_ref(),
            path,
            "the spec declares no simulator (.simulator(\"<library>:<prefix>\"))",
        )?;
        let (library, spec_prefix) = cartridge::parse_simulator(&sim.name)?;
        let prefix = prefix_override.clone().unwrap_or(spec_prefix);
        if library != name {
            return Err(format!(
                "{path}: its simulator `{}` names library `{library}`, not --name {name}",
                sim.name
            ));
        }
        let out = cartridge_check(
            &[lib, "--spec", path, "--prefix", &prefix, "--json"].map(String::from),
        )?;
        let w = parse_j(&out)
            .and_then(|v| v.get("obs_width")?.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0);
        let width = req(
            w,
            path,
            &format!("prefix {prefix} wrote no observation (cartridge check: {out})"),
        )?;
        if dims.insert(prefix.clone(), width).is_some() {
            return Err(format!("two --spec files name prefix {prefix}"));
        }
    }
    Ok(dims)
}

fn gate_baselines(spec: &ProjectSpec) -> (bool, String) {
    let has_num = |f: &str| {
        spec.events
            .fields
            .iter()
            .any(|x| x.name == f && x.ty == FieldType::Number)
    };
    let (mut gated, mut ungated, mut missing) = (Vec::new(), Vec::new(), Vec::new());
    for o in &spec.outcomes {
        match o.live.as_deref() {
            None => ungated.push(o.name.as_str()),
            Some(f) if has_num(f) => gated.push(format!("{} -> {f}", o.name)),
            Some(f) => missing.push(format!("{} -> {f}", o.name)),
        }
    }
    if !missing.is_empty() {
        let msg = format!(
            "live path without a baseline (no number field of that name): {}",
            missing.join(", ")
        );
        return (false, msg);
    }
    if !ungated.is_empty() {
        gated.push(format!("not gated vs live: {}", ungated.join(", ")));
    }
    (
        true,
        if gated.is_empty() {
            "no outcome heads".into()
        } else {
            gated.join("; ")
        },
    )
}

fn check_child(args: &[String]) -> Result<String, String> {
    let (lib, prefix) = (
        pos(args, 0)?,
        opt(args, "--prefix").unwrap_or_else(|| "watt_env".into()),
    );
    let row = |c: &str, ok: bool, d: &str| {
        emit(&format!(
            "{}\n",
            json!({ "check": c, "ok": ok, "detail": d })
        ))
    };
    let mut plan = watt_client::sim::CheckPlan {
        steps: opt_num(args, "--steps", 200)?,
        seed: opt_num(args, "--seed", 0)?,
        ..Default::default()
    };
    if opt(args, "--spec").is_some() {
        let spec = load_spec(args)?;
        for a in &spec.acts {
            let ns: Vec<_> = if a.factors.is_empty() {
                vec![a.choices.len()]
            } else {
                a.factors.iter().map(|f| f.choices.len()).collect()
            };
            plan.act_sizes
                .extend(ns.into_iter().map(|n| i32::try_from(n).unwrap_or(i32::MAX)));
        }
        plan.obs_dim = Some(spec.events.obs_dim as usize);
        let (ok, detail) = gate_baselines(&spec);
        row("gate baselines", ok, &detail);
        let warn = spec.target_warnings();
        let msg = if warn.is_empty() {
            "every logged label field is target-only".into()
        } else {
            format!("warning: {}", warn.join("; "))
        };
        row("target fields", true, &msg);
        match spec.simulator.as_ref().map(|s| s.curriculum.first()) {
            None => row(
                "simulator",
                false,
                "the spec declares no simulator (.simulator(..))",
            ),
            Some(None) => row("simulator", true, "no curriculum: param0 0"),
            Some(Some(p)) => {
                let (l, w) = levels(p);
                match &w {
                    Some(w) => row("curriculum", false, w),
                    None => row("curriculum", true, &format!("`{}`: param0 {l:?}", p.name)),
                }
                plan.levels = l;
            }
        }
    }
    if let Some(s) = opt(args, "--act-sizes") {
        plan.act_sizes = s
            .split(',')
            .map(|n| n.trim().parse().map_err(|_| format!("--act-sizes: `{n}`")))
            .collect::<Result<_, _>>()?;
    }
    if let Some(d) = opt(args, "--obs-dim") {
        plan.obs_dim = Some(d.parse().map_err(|_| "--obs-dim needs a number")?);
    }
    if let Some(p) = opt(args, "--param0") {
        plan.levels = vec![p.parse().map_err(|_| "--param0 needs an integer")?];
    }
    match cabi::Lib::open(lib, &prefix) {
        Err(e) => row("symbols", false, &e),
        Ok(cart) => {
            row(
                "symbols",
                true,
                &format!("{prefix}_create, _free, _reset, _step"),
            );
            if plan.act_sizes.is_empty() {
                row(
                    "act sizes",
                    true,
                    "unknown (no --spec or --act-sizes): one head, always action 0",
                );
            }
            let (obs, heads) = (plan.obs_dim.unwrap_or(0), plan.act_sizes.len().max(1));
            let w = watt_client::sim::check(
                |s, p0| cart.create(s, p0, obs, heads),
                &plan,
                |c| row(&c.name, c.ok, &c.detail),
            );
            emit(&format!("{}\n", json!({ "obs_width": w })));
        }
    }
    Ok(json!({ "done": true }).to_string())
}

fn check_text(v: &Value, out: &mut String) {
    let cells: Vec<_> = arr(v, "checks")
        .iter()
        .map(|r| {
            let ok = if is_true(r, "ok") { "pass" } else { "FAIL" };
            vec![sv(r, "check", ""), ok.into(), sv(r, "detail", "")]
        })
        .collect();
    let _ = writeln!(out, "cartridge {}", sv(v, "cartridge", ""));
    grid(&["check", "result", "detail"], &cells, 0, out);
    let _ = writeln!(out, "{}", if is_true(v, "pass") { "PASS" } else { "FAIL" });
}

fn levels(p: &ParamPrior) -> (Vec<i32>, Option<String>) {
    let mut levels: Vec<i32> = [p.lo, p.center, p.hi]
        .iter()
        .map(|v| v.round() as i32)
        .collect();
    levels.dedup();
    let distinct = 1 + usize::from(p.lo < p.center) + usize::from(p.center < p.hi);
    let warning = (levels.len() < distinct).then(|| format!(
        "curriculum `{}` (lo {}, center {}, hi {}) rounds to param0 {levels:?}: the cartridge gets an i32, so scale the parameter to distinct integers (e.g. per mille)",
        p.name, p.lo, p.center, p.hi
    ));
    (levels, warning)
}

mod cabi {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use watt_rl_sdk::{env::MultiActionEnv, rng::Rng};

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }
    const OBS_SLACK: usize = 4096;
    const MAX_HEADS: usize = 256;
    type CreateFn = unsafe extern "C" fn(u64, i32) -> *mut c_void;
    type FreeFn = unsafe extern "C" fn(*mut c_void);
    type ResetFn = unsafe extern "C" fn(*mut c_void, *mut f32);
    type StepFn = unsafe extern "C" fn(*mut c_void, *const i32, *mut f32, *mut f32, *mut u8);

    #[derive(Clone)]
    pub struct Lib {
        create: CreateFn,
        free: FreeFn,
        reset: ResetFn,
        step: StepFn,
        name: String,
    }
    pub struct Cartridge {
        env: *mut c_void,
        lib: Lib,
        obs_dim: usize,
        heads: usize,
        actions: Vec<i32>,
    }
    // SAFETY: the env handle is owned by this value and only used through `&mut self`.
    unsafe impl Send for Cartridge {}

    impl Lib {
        pub fn open(lib: &str, prefix: &str) -> Result<Self, String> {
            let c = |s: &str| CString::new(s).map_err(|_| format!("`{s}` contains NUL"));
            let path = c(lib)?;
            // SAFETY: loads the cartridge library per the documented ppo-cabi ABI.
            unsafe {
                let h = dlopen(path.as_ptr(), 2);
                if h.is_null() {
                    let e = dlerror();
                    let msg = if e.is_null() {
                        "unknown dlopen error".into()
                    } else {
                        CStr::from_ptr(e).to_string_lossy().into_owned()
                    };
                    return Err(format!("{lib}: {msg}"));
                }
                let (mut syms, mut missing) = ([std::ptr::null_mut::<c_void>(); 4], Vec::new());
                for (p, name) in syms.iter_mut().zip(["create", "free", "reset", "step"]) {
                    let full = format!("{prefix}_{name}");
                    *p = dlsym(h, c(&full)?.as_ptr());
                    if p.is_null() {
                        missing.push(full);
                    }
                }
                if !missing.is_empty() {
                    return Err(format!("{lib}: missing symbol {} (export_cabi_env! exports watt_env_*; other prefixes need --prefix)", missing.join(", ")));
                }
                use std::mem::transmute as t;
                Ok(Self {
                    create: t::<*mut c_void, CreateFn>(syms[0]),
                    free: t::<*mut c_void, FreeFn>(syms[1]),
                    reset: t::<*mut c_void, ResetFn>(syms[2]),
                    step: t::<*mut c_void, StepFn>(syms[3]),
                    name: lib.into(),
                })
            }
        }

        pub fn create(
            &self,
            seed: u64,
            param0: i32,
            obs_dim: usize,
            heads: usize,
        ) -> Result<Cartridge, String> {
            // SAFETY: `create` is the library's documented constructor.
            let env = unsafe { (self.create)(seed, param0) };
            if env.is_null() {
                return Err(format!("{}: create returned NULL", self.name));
            }
            Ok(Cartridge {
                env,
                lib: self.clone(),
                obs_dim,
                heads: heads.min(MAX_HEADS),
                actions: vec![0; MAX_HEADS],
            })
        }
    }

    impl Drop for Cartridge {
        // SAFETY: `env` came from `create` and is freed once.
        fn drop(&mut self) {
            unsafe { (self.lib.free)(self.env) }
        }
    }

    impl MultiActionEnv for Cartridge {
        fn obs_dim(&self) -> usize {
            self.obs_dim + OBS_SLACK
        }
        fn num_action_heads(&self) -> usize {
            self.heads
        }
        fn reset(&mut self, _rng: &mut Rng, obs: &mut [f32]) {
            assert!(obs.len() >= self.obs_dim + OBS_SLACK);
            // SAFETY: `obs` holds `obs_dim + OBS_SLACK` floats.
            unsafe { (self.lib.reset)(self.env, obs.as_mut_ptr()) }
        }
        fn step(&mut self, actions: &[i32], _rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool) {
            assert!(obs.len() >= self.obs_dim + OBS_SLACK);
            let n = actions.len().min(MAX_HEADS);
            self.actions[..n].copy_from_slice(&actions[..n]);
            self.actions[n..].fill(0);
            let (mut reward, mut done) = (0.0f32, 0u8);
            // SAFETY: `obs` and `self.actions` hold at least the documented sizes.
            unsafe {
                (self.lib.step)(
                    self.env,
                    self.actions.as_ptr(),
                    obs.as_mut_ptr(),
                    &mut reward,
                    &mut done,
                )
            }
            (reward, done != 0, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use watt_rl_sdk::schema::spec::ParamPrior;

    #[test]
    fn positional_at_skips_value_flags_and_keeps_args_after_bool_flags() {
        let pos = |args: &[&str]| {
            let owned: Vec<String> = args.iter().map(|s| (*s).into()).collect();
            super::positional(&owned)
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        };
        // Boolean flags never swallow the following positional argument.
        assert_eq!(pos(&["--follow", "toy"]), ["toy"]);
        assert_eq!(pos(&["--json", "--loop", "--no-sync", "toy"]), ["toy"]);
        assert_eq!(pos(&["--strict", "toy"]), ["toy"]);
        assert_eq!(pos(&["--push", "crates/toy"]), ["crates/toy"]);
        assert_eq!(pos(&["--force", "spec.json"]), ["spec.json"]);
        assert_eq!(pos(&["--list", "2"]), ["2"]);
        // Value flags consume their argument; following positionals remain intact.
        assert_eq!(
            pos(&["--model", "Gen", "--follow", "toy", "--candidates", "3"]),
            ["toy"]
        );
        assert_eq!(pos(&["--eval", "eval.json"]), Vec::<String>::new());
    }

    #[test]
    fn curriculum_levels_round_to_i32_and_warn_when_they_collapse() {
        let p = |center, lo, hi| ParamPrior {
            name: "vol".into(),
            center,
            lo,
            hi,
        };
        let (l, w) = super::levels(&p(0.02, 0.005, 0.08));
        assert_eq!(l, [0]);
        assert!(w.unwrap().contains("rounds to param0 [0]"));
        assert_eq!(super::levels(&p(20.0, 5.0, 80.0)), (vec![5, 20, 80], None));
        assert_eq!(super::levels(&p(1.0, 1.0, 2.0)), (vec![1, 2], None));
        assert_eq!(super::levels(&p(1.0, 0.6, 1.4)).0, [1]);
    }

    /// watt-meta's heads (only names and live paths matter here).
    fn watt_meta_spec() -> watt_rl_sdk::schema::spec::ProjectSpec {
        use watt_rl_sdk::schema::spec::{EventSchema, OutcomeDef, ProjectSpec};
        let outcome = |name: &str, live: &str| OutcomeDef {
            name: name.into(),
            query: "occurs(Beat).until(RunEnded).at(RunStarted)".into(),
            quantiles: Vec::new(),
            live: Some(live.into()),
            scope: None,
            critical: None,
        };
        ProjectSpec {
            schema: 1,
            project: "watt-meta".into(),
            model: "Meta".into(),
            events: EventSchema {
                kinds: Vec::new(),
                fields: Vec::new(),
                obs_dim: 0,
                emb_dim: 0,
                emb_model: None,
                schema_hash: String::new(),
                ref_slots: Vec::new(),
                target_only_kinds: Vec::new(),
            },
            outcomes: vec![
                outcome("beats_incumbent", "heuristic_p_beats"),
                outcome("elo_gain", "heuristic_elo_gain"),
            ],
            acts: Vec::new(),
            ranks: Vec::new(),
            simulator: None,
            latency_us: None,
            rows: None,
            explore_eps: None,
            ensemble_k: None,
            ensemble_beta: None,
        }
    }

    #[test]
    fn gate_baselines_fail_only_a_live_path_without_its_field() {
        use watt_rl_sdk::schema::spec::{FieldSpec, FieldType};
        let mut spec = watt_meta_spec();
        let (ok, d) = super::gate_baselines(&spec);
        assert!(!ok, "live paths naming no event field: {d}");
        for (slot, name) in ["heuristic_p_beats", "heuristic_elo_gain"]
            .iter()
            .enumerate()
        {
            spec.events.fields.push(FieldSpec {
                name: (*name).into(),
                ty: FieldType::Number,
                slot: u32::try_from(slot).unwrap(),
                width: 1,
                variants: Vec::new(),
                target_only: Some(true),
            });
        }
        let (ok, d) = super::gate_baselines(&spec);
        assert!(ok, "{d}");
        assert!(d.contains("beats_incumbent -> heuristic_p_beats"), "{d}");
        // No live path: noted, not a failure.
        let name = spec.outcomes[0].name.clone();
        spec.outcomes[0].live = None;
        let (ok, d) = super::gate_baselines(&spec);
        assert!(ok, "{d}");
        assert!(d.contains(&format!("not gated vs live: {name}")), "{d}");
        // A live path naming no number field: the gate cannot run, a failure.
        spec.outcomes[0].live = Some("no_such_field".into());
        let (ok, d) = super::gate_baselines(&spec);
        assert!(!ok);
        assert!(d.contains(&format!("{name} -> no_such_field")), "{d}");
    }

    #[test]
    fn planner_gate_names_each_heads_live_path() {
        use watt_rl_sdk::schema::view::project_view;
        use watt_rl_sdk::wire::{LedgerKind, LedgerRow};
        let gate = "{\"ranker\":\"heuristic\",\"meta_champion_generation\":4,\"meta_beats_heuristic\":true,\
            \"gate\":[{\"head\":\"beats_incumbent\",\"meta\":0.71,\"heuristic\":0.64,\"beat\":true},\
            {\"head\":\"elo_gain\",\"meta\":-3.5,\"heuristic\":-4.25,\"beat\":false,\"reason\":\"tied on 0/41 nonzero\"},\
            {\"head\":\"other\",\"meta\":1,\"heuristic\":2,\"beat\":false}]}";
        let spec = watt_meta_spec();
        let view = project_view("watt-meta", "Meta", &[], Some(&spec));
        let gate_view = format!("\"gate_view\":{}", view.to_json());
        let reply = super::with_fields(gate, std::slice::from_ref(&gate_view));
        assert_eq!(
            super::views_of(&super::json::parse(&reply).unwrap()).1,
            Some(view)
        );
        let out = super::render("planner", &reply);
        assert_eq!(
            out.lines().collect::<Vec<_>>(),
            [
                "planner: heuristic; Meta champion gen 4; Meta beats heuristic: true",
                "  beats_incumbent: meta 0.7100 vs heuristic_p_beats 0.6400: beat",
                "  elo_gain: meta -3.5000 vs heuristic_elo_gain -4.2500: tied on 0/41 nonzero",
                "  other: meta 1.0000 vs heuristic 2.0000: no beat",
            ]
        );
        // Without a view (an older reply): "heuristic" for every head.
        assert!(super::render("planner", gate)
            .contains("  beats_incumbent: meta 0.7100 vs heuristic 0.6400: beat"));
        // Nested under status, the names come from the status reply's view.
        let status = super::with_fields(
            "{\"project\":\"p\",\"capabilities\":[]}",
            &[format!("\"planner\":{gate}"), gate_view],
        );
        assert!(super::render("status", &status)
            .contains("  beats_incumbent: meta 0.7100 vs heuristic_p_beats 0.6400: beat"));
        assert_eq!(super::with_fields("[1]", &["\"x\":1".into()]), "[1]");
        // Each entry is labelled by its own row: an old-spec row says so, a current one names
        // its own live baseline.
        let row = |seq, cap: &str, spec_version: &str, live: &str| {
            let mut r = LedgerRow::new(LedgerKind::Experiment, "watt-meta", "Meta", cap);
            r.experiment_seq = Some(seq);
            r.spec_version = Some(spec_version.into());
            r.live_baseline_name = Some(live.into());
            r
        };
        let current = spec.version_id();
        let rows = [
            row(
                74,
                "beats_incumbent",
                "bca2e5af17d33873",
                "heuristic_p_beat",
            ),
            row(78, "elo_gain", &current, "heuristic_elo_gain_v2"),
        ];
        let judged = "{\"ranker\":\"heuristic\",\"meta_champion_generation\":1,\"meta_beats_heuristic\":false,\
            \"gate\":[{\"head\":\"beats_incumbent\",\"seq\":74,\"meta\":0.7,\"heuristic\":0.6,\"beat\":true},\
            {\"head\":\"elo_gain\",\"seq\":78,\"meta\":-0.1,\"heuristic\":-5.8,\"beat\":true}]}";
        let view = project_view("watt-meta", "Meta", &rows, Some(&spec));
        let ctx = format!("\"gate_view\":{}", view.to_json());
        let out = super::render("planner", &super::with_fields(judged, &[ctx]));
        assert!(
            out.contains(&format!(
                "  beats_incumbent: no rows under spec {} yet (latest judged row seq 74 is under spec bca2e5af)",
                &current[..8]
            )),
            "{out}"
        );
        assert!(
            out.contains("  elo_gain: meta -0.1000 vs heuristic_elo_gain_v2 -5.8000: beat"),
            "{out}"
        );
    }

    #[test]
    fn runs_show_a_failed_rows_reason_class() {
        use watt_rl_sdk::wire::{LedgerKind, LedgerRow, ReasonClass, Verdict};
        let row = |verdict, reason: &str, class| {
            let mut r = LedgerRow::new(LedgerKind::Experiment, "p", "M", "c");
            r.verdict = Some(verdict);
            r.reason = Some(reason.into());
            r.reason_class = class;
            r
        };
        let rows = [
            row(
                Verdict::Failed,
                "CUDA_ERROR_NO_DEVICE",
                Some(ReasonClass::Infra),
            ),
            row(
                Verdict::Failed,
                "--spec obs_dim 28 != tape feature width 23",
                Some(ReasonClass::Data),
            ),
            // No recorded class: none shown (never re-derived on read).
            row(Verdict::Failed, "watt-train exited with status 1", None),
            row(Verdict::Held, "no-change: same config", None),
        ];
        let mut out = String::new();
        super::runs_table(&rows, &mut out);
        assert!(out.contains("[infra] CUDA_ERROR_NO_DEVICE"), "{out}");
        assert!(
            out.contains("[data] --spec obs_dim 28 != tape feature width 23"),
            "{out}"
        );
        assert!(
            out.contains(" watt-train exited with status 1") && !out.contains("] watt-train"),
            "{out}"
        );
        assert!(
            out.contains(" no-change: same config") && !out.contains("] no-change"),
            "{out}"
        );
    }

    #[test]
    fn ab_readout_pairs_meta_and_heuristic_per_job() {
        use watt_rl_sdk::schema::view::ab_readout;
        use watt_rl_sdk::wire::{LedgerKind, LedgerRow};
        let row = |ts, job: &str, cap: &str, chooser: Option<&str>, score: Option<f64>| {
            let mut r = LedgerRow::new(LedgerKind::Experiment, "acme", "Gen", cap);
            r.ts_ms = ts;
            r.job_id = Some(job.into());
            r.chooser = chooser.map(String::from);
            r.score = score;
            r
        };
        let rows = [
            // job a: meta mean 0.8, heuristic mean 0.6 -> +0.2
            row(1, "a", "turn", Some("meta"), Some(0.9)),
            row(1, "a", "turn", Some("meta"), Some(0.7)),
            row(1, "a", "turn", Some("heuristic"), Some(0.6)),
            // other head, no score, no chooser, unknown chooser: skipped
            row(1, "a", "spend", Some("heuristic"), Some(0.0)),
            row(1, "a", "turn", Some("heuristic"), None),
            row(1, "a", "turn", None, Some(0.0)),
            row(1, "a", "turn", Some("random"), Some(0.0)),
            // job b: +0.1; job c: -0.05
            row(2, "b", "turn", Some("meta"), Some(0.5)),
            row(2, "b", "turn", Some("heuristic"), Some(0.4)),
            row(3, "c", "turn", Some("meta"), Some(0.55)),
            row(3, "c", "turn", Some("heuristic"), Some(0.6)),
            // job d: meta only, not paired
            row(4, "d", "turn", Some("meta"), Some(1.0)),
        ];
        let refs: Vec<&LedgerRow> = rows.iter().collect();
        let ab = ab_readout(&refs, "turn", 20).unwrap();
        assert_eq!(ab.jobs, 3);
        assert!((ab.delta - 0.25 / 3.0).abs() < 1e-12, "{ab:?}");
        // diffs 0.2, 0.1, -0.05: sd 0.125831, se 0.072648, t(2) 4.303
        let half = 4.303 * (0.015_833_333_333_333_33_f64 / 3.0).sqrt();
        assert!((ab.lo - (ab.delta - half)).abs() < 1e-9, "{ab:?}");
        assert!((ab.hi - (ab.delta + half)).abs() < 1e-9, "{ab:?}");
        // The last N jobs only (by latest row): c and b.
        let two = ab_readout(&refs, "turn", 2).unwrap();
        assert_eq!(two.jobs, 2);
        assert!((two.delta - 0.025).abs() < 1e-12, "{two:?}");
        // One job: no interval; JSON nulls.
        let one = ab_readout(&refs, "turn", 1).unwrap();
        assert!(one.lo.is_nan() && one.hi.is_nan());
        assert!(
            one.to_json().contains("\"lo\":null,\"hi\":null,\"jobs\":1"),
            "{}",
            one.to_json()
        );
        assert_eq!(ab_readout(&refs, "spend", 20), None);
        // Rendered.
        let mut out = String::new();
        super::ab_text(&ab, &mut out);
        assert_eq!(
            out,
            format!(
                "A/B (last 3 sweeps with both choosers): Meta \u{2212} heuristic on turn = +0.083 (95% CI [{:.3}, {:.3}], n=3)\n",
                ab.lo, ab.hi
            )
        );
    }

    #[test]
    fn trainer_check_reads_the_stamp() {
        use super::TrainerCheck;
        let spec = watt_meta_spec().to_json();
        let caps = watt_rl_sdk::schema::spec::capabilities_json();
        let check = |stamp: Result<String, String>| {
            super::trainer_check_of(&spec, "linux-x86_64".into(), stamp).unwrap()
        };
        // The stamp as the trainer prints it: capabilities under `spec_schema`.
        let stamp = format!(
            "{{\"schema\":1,\"trainer\":\"watt-train\",\"version\":\"0.9\",\"build\":\"abc1234\",\"heads\":[],\"spec_schema\":{caps}}}"
        );
        match check(Ok(stamp)) {
            TrainerCheck::Stamped { build, missing, .. } => {
                assert_eq!(build, "abc1234");
                assert!(missing.is_empty(), "{missing:?}");
            }
            TrainerCheck::Unstamped { note, .. } => panic!("{note}"),
        }
        // A trainer lacking `spec.outcome.query`.
        let old = caps.replacen("\"query\",", "", 1);
        assert_ne!(old, caps);
        match check(Ok(format!("{{\"build\":\"b\",\"spec_schema\":{old}}}"))) {
            TrainerCheck::Stamped { missing, .. } => {
                assert!(
                    missing.iter().any(|m| m == "spec.outcome.query"),
                    "{missing:?}"
                );
            }
            TrainerCheck::Unstamped { note, .. } => panic!("{note}"),
        }
        // A factored act past 2^16 joint choices (17 factors of 2): unsupported by a stamp
        // without the `joint_index_u32` feature, parsed by one that advertises it.
        let factor = r#"{"field":"f","choices":["a","b"]}"#;
        let act = format!(
            r#","acts":[{{"name":"pick","kind":"K","field":"","choices":[],"factors":[{}],"reward":"value(x).sum().within(1d)"}}]"#,
            vec![factor; 17].join(",")
        );
        let wide = format!("{}{act}}}", spec.strip_suffix('}').unwrap());
        let stamped = |caps: &str| {
            let stamp = format!("{{\"build\":\"b\",\"spec_schema\":{caps}}}");
            match super::trainer_check_of(&wide, "linux-x86_64".into(), Ok(stamp)).unwrap() {
                TrainerCheck::Stamped { missing, .. } => missing,
                TrainerCheck::Unstamped { note, .. } => panic!("{note}"),
            }
        };
        let pre_features = &caps[..caps.find(r#","features":"#).unwrap()];
        for c in [format!("{pre_features}}}"), caps.clone()] {
            assert_eq!(stamped(&c), ["features.joint_index_u32"], "{c}");
        }
        let wide_caps = watt_rl_sdk::schema::spec::capabilities_json_with(&[
            watt_rl_sdk::schema::spec::WIDE_JOINT_INDEX,
        ]);
        assert_eq!(stamped(&wide_caps), Vec::<String>::new());
        // No stamp yet (404), a stamp without `spec_schema` or without `build`: unstamped.
        let gone = Err("GET x: HTTP 404: {\"ok\":false,\"error\":\"no capability stamp\"}".into());
        let unbuilt = format!("{{\"spec_schema\":{caps}}}");
        for stamp in [
            gone,
            Ok("{\"build\":\"x\"}".into()),
            Ok(caps.clone()),
            Ok(unbuilt),
        ] {
            let c = check(stamp);
            assert!(matches!(c, TrainerCheck::Unstamped { .. }));
            let s = c.to_value().to_string();
            assert!(s.contains("\"stamped\":false"), "{s}");
        }
        // Non-404 HTTP/network errors must fail closed, never silently return Unstamped.
        for err in [
            "GET x: HTTP 500: internal server error",
            "GET x: HTTP 503: unavailable",
            "GET x: timed out",
        ] {
            let res = super::trainer_check_of(&spec, "linux-x86_64".into(), Err(err.into()));
            assert_eq!(res.err().as_deref(), Some(err), "{err}");
        }
    }

    #[test]
    fn status_prints_meta_vs_the_live_path_per_head() {
        use watt_rl_sdk::schema::view::project_view;
        use watt_rl_sdk::wire::{LedgerKind, LedgerRow, Verdict};
        let row = |ts, cap: &str, score, live: Option<f64>, verdict| {
            let mut r = LedgerRow::new(LedgerKind::Experiment, "watt-meta", "Meta", cap);
            (r.ts_ms, r.score, r.live_baseline, r.verdict) = (ts, Some(score), live, Some(verdict));
            r
        };
        let mut rows = [
            row(1, "beats_incumbent", 0.70, Some(0.74), Verdict::Rejected),
            row(2, "beats_incumbent", 0.81, Some(0.74), Verdict::Promoted),
            row(2, "elo_gain", -0.21, Some(-0.30), Verdict::Promoted),
            row(3, "beats_incumbent", 0.99, Some(0.10), Verdict::Failed),
            row(3, "next_config", 0.5, None, Verdict::Held),
        ];
        let line = |rows: &[LedgerRow], spec| {
            super::vs_live_line(&project_view("watt-meta", "Meta", rows, spec))
        };
        // No name anywhere: "heuristic".
        assert_eq!(
            line(&rows, None).as_deref(),
            Some("Meta vs live: beats_incumbent 0.81 vs heuristic 0.74 (+0.07), elo_gain -0.21 vs heuristic -0.30 (+0.09)")
        );
        // The rows' `live_baseline_name` (an older baseline), overridden per head by the
        // current spec's `OutcomeDef.live`: the baseline's identity. Only current-spec rows.
        let mut spec = watt_meta_spec();
        for r in &mut rows {
            r.live_baseline_name = Some("heuristic_p_beat".into());
            r.spec_version = Some(spec.version_id());
        }
        let v = project_view("watt-meta", "Meta", &rows, Some(&spec));
        let names: Vec<(&str, Option<&str>)> = v
            .heads
            .iter()
            .map(|h| (h.head.as_str(), h.live_name.as_deref()))
            .collect();
        assert_eq!(
            names,
            [
                ("beats_incumbent", Some("heuristic_p_beats")),
                ("elo_gain", Some("heuristic_elo_gain")),
                ("next_config", Some("heuristic_p_beat")),
            ]
        );
        assert_eq!(
            super::vs_live_line(&v).as_deref(),
            Some("Meta vs live: beats_incumbent 0.81 vs heuristic_p_beats 0.74 (+0.07), elo_gain -0.21 vs heuristic_elo_gain -0.30 (+0.09)")
        );
        // A head without a live path in the spec falls back to its rows' name; rows judged
        // under another spec are history (no line).
        spec.outcomes[1].live = None;
        assert_eq!(
            line(&rows, Some(&spec)),
            None,
            "rows are under the old spec"
        );
        for r in &mut rows {
            r.spec_version = Some(spec.version_id());
        }
        assert_eq!(
            line(&rows, Some(&spec)).as_deref(),
            Some("Meta vs live: beats_incumbent 0.81 vs heuristic_p_beats 0.74 (+0.07), elo_gain -0.21 vs heuristic_p_beat -0.30 (+0.09)")
        );
        assert_eq!(
            line(&rows[4..], Some(&spec)),
            None,
            "no live_baseline: no line"
        );
        // Rendered under the summary line from the reply's view; absent without one.
        let reply = format!(
            "{{\"project\":\"watt-meta\",\"capabilities\":[],\"view\":{}}}",
            project_view("watt-meta", "Meta", &rows, Some(&spec)).to_json()
        );
        let v = super::json::parse(&reply).unwrap();
        let mut out = String::new();
        super::status_text(&v, &[], &mut out);
        assert_eq!(
            out.lines().nth(1),
            Some("Meta vs live: beats_incumbent 0.81 vs heuristic_p_beats 0.74 (+0.07), elo_gain -0.21 vs heuristic_p_beat -0.30 (+0.09)")
        );
        let v = super::json::parse("{\"project\":\"p\",\"capabilities\":[]}").unwrap();
        let mut out = String::new();
        super::status_text(&v, &[], &mut out);
        assert!(!out.contains(" vs "));
    }

    #[test]
    fn iso_and_significant_digits() {
        assert_eq!(super::iso(1_767_225_600_000), "2026-01-01T00:00:00.000Z");
        assert_eq!(super::iso(951_827_696_789), "2000-02-29T12:34:56.789Z");
        assert_eq!(super::sig(-0.000_000_1, 4), "-0.0000001");
        assert_eq!(super::sig(0.012_345_678, 4), "0.01235");
        assert_eq!(super::sig(-0.0, 4), "0");
    }
}
