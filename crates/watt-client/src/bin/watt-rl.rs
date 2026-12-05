//! `watt-rl`: the researcher CLI. A thin client: it reads the project's declared spec and its
//! tape (local shards or Watt) and calls Watt APIs. Training, evaluation and promotion only
//! happen in Watt jobs; nothing here trains or promotes.
//!
//! The commands are [`COMMANDS`] (`watt-rl --help`).
//! Every command prints a human-readable summary, or JSON with `--json` (errors too:
//! `{"error":"..."}` on stdout only, non-zero exit).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use serde::Serialize;
use serde_json::{json, Value as JValue};
use watt_client::{WattConfig, WattTransport};
use watt_rl_sdk::schema::field::WireObject as _;
use watt_rl_sdk::schema::json::{self, Value};
use watt_rl_sdk::schema::outcome::{label_warning, EventAccess, Query, ValueType};
use watt_rl_sdk::schema::score::{CompiledSpec, HeadLabels, SlotEvent, TapeEvent};
use watt_rl_sdk::schema::spec::{
    top_disagreements, EventSchema, JobDisagreements, JobEval, ProjectSpec,
};
use watt_rl_sdk::schema::view::{project_view, AbReadout, ProjectView};
use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};
use watt_rl_sdk::wire::{parse_ledger_rows, redact_reason, RollbackRequest, Verdict};

/// `(command, usage, what it does)`: `watt-rl <command> --help` prints one, `watt-rl --help` all.
const COMMANDS: &[(&str, &str, &str)] = &[
    ("timeline", "--tape <dir> --spec <spec.json> <entity> | --list [--outcome 'name=<query>'] [--reward 'act=<query>']", "one entity's events with every head's label; --list: entity ids and event counts; --outcome/--reward: label under that edit of the spec (as try, locally)"),
    ("relabel", "--tape <dir> --spec <spec.json> [--strict] [--outcome 'name=<query>'] [--reward 'act=<query>']", "label counts per head under the current spec (no training); --strict: exit non-zero on any warning; --outcome/--reward: under that edit of the spec (as try, locally)"),
    ("cartridge publish", "<lib-path> --name <library> [--version V] [--triple T (this host: <os>-<arch>)] [--spec <spec.json> ...]", "upload a built cartridge for one target triple (R2 credentials WATT_R2_* / ~/.config/watt/r2.env write R2 directly; without them, Mission Control presigns the uploads for the API key): content-addressed blob, then cartridges/<library>/manifest.json {name, version, artifacts: {triple: ref}, obs_dims: {prefix: width}} last, both read back and sha256-verified; a new --version drops the other triples' older builds. Specs name it as .simulator(\"<library>:<prefix>\"). Each --spec (repeat it, one per prefix the library exports) loads the build as cartridge check does and records the observation width its prefix writes in obs_dims; this host's triple only, the width is assumed the same on every triple and kept by their publishes of the same version"),
    ("cartridge check", "<lib> | <project> [--model M] | --spec <spec.json> [--prefix P (watt_env; resolved: the spec's)] [--obs-dim D] [--act-sizes 3,2] [--param0 P] [--steps N (200)] [--seed S (0)]", "load a cartridge (a built <lib>, or the spec's simulator `<library>:<prefix>` resolved by name: its published build for this host, sha256-verified, cached in ~/.cache/watt/cartridges; <project>: the spec from Mission Control): the four symbols, obs width and NaNs per curriculum level, each act's largest choice, determinism per seed; a pass/fail table (exit 1 on a fail)"),
    ("champion pull", "<project> [--model M] [--out DIR (champions/<project>-<model>)]", "download and sha256-verify the current champion into DIR with the spec it trained on (its ledger row's spec_version; the current spec, with a warning, when unknown) (read-only)"),
    ("audit", "[<project>] <job|run> | --job <id> [--candidate NAME] | --eval <eval.json> [--top K (20)] [--outcome NAME]", "a job's top lockbox disagreements, worst first (the job or a packed candidate's run id `<job>#<c>` positionally, as compare takes runs, or --job)"),
    ("runs", "<project> [--model M]", "ledger rows, with each row's reason (why a job failed, a bootstrap, ...)"),
    ("compare", "<project> <run_a> <run_b> [--model M]", "per-capability score deltas of two runs (run or job ids), and which is better; act heads: each run's ESS and support (ess_a/support_a, ess_b/support_b)"),
    ("status", "<project> [--model M]", "Mission Control's live view plus the SDK's ProjectView of the model (--json `view`: heads with champion, live path and Meta vs live, the gate per run, the Elo chain), with the A/B readout: Meta - heuristic on the primary head over the last 20 sweeps with both choosers (paired per sweep, 95% t-interval; current spec only), and per act head of the latest run its off-policy ESS and support; text: a summary"),
    ("plan", "<project> [--model M]", "the planner's ranked candidate jobs (what train would submit): feature, arch, size, p_beat, expected Elo gain, GPU minutes, score"),
    ("elo", "<project> [--model M]", "the chain-linked Elo history: project and per-capability Elo per generation, lockbox upgrades and other annotations"),
    ("try", "<project> [--model M] [--outcome 'name=<query>'] [--reward 'act=<query>'] [--curriculum 'name=center,lo,hi'] [--latency-us N] [--add-outcome 'name=<query>' [--quantiles 0.1,0.5,0.9]] [--drop-head NAME]", "train on an edited copy of the project's spec (operator rights; edits combine, each checked as the spec build does); its jobs never promote, follow with runs"),
    ("train", "<project> [--model M] [--candidates N] [--follow [--pause S (5)]] [--loop [--max N] [--pause S (60)] [--sync CMD | --no-sync]]", "start a training sweep (operator rights; the one way training starts); prints job ids, follow with runs. --follow: stream each job live (node, each stage with +seconds since submit, eval lines, final status; --json: one object per event) until every job ends. --loop: sweep after sweep with no one in the loop (waits out a running sweep, one summary line per finished sweep, backs off on errors; Ctrl-C or --max N stops); before each sweep it runs the project's sync (--sync CMD; default `watt-meta` for watt-meta) so every sweep trains on all rows so far with a fresh split"),
    ("planner", "<project> [--model M] [--set meta|heuristic --reason TEXT] [--candidates N]", "which planner ranks the model's sweeps, the gate (Meta vs heuristic per head, labelled from the Meta model's ProjectView, --json `gate_view`) and the A/B readout (as status); --set flips it (operator rights; logged, reversible). Flip to meta only when train's meta_shadow says Meta beats the heuristic"),
    ("rollback", "<project> <generation> --model M --reason TEXT", "point the champion back to a generation (operator rights; ledgered)"),
    ("sync", "<project>/<model> <rows.jsonl|dir>.. [--overlay <labels.jsonl|dir>]..", "fetch the stored ProjectSpec from Watt, load JSONL rows (plus optional additive --overlay files merged by (entity, ts_ms)), build the tape + lockbox, upload to R2, and post the DatasetEvent (zero project code)"),
    ("spec push", "<spec.json> [--platform P (linux-x86_64)] [--force]", "store a project spec in Watt (operator rights): the next sync of a host that syncs the spec as data (watt::sync_rows_with_stored_spec) uses it, no host build. Refused when the deployed trainer's capability stamp (GET /v1/train/capabilities) can't parse it, unless --force; no stamp: pushed unchecked, with a note"),
    ("spec check", "<spec.json> [--platform P (linux-x86_64)]", "whether the deployed trainer (its capability stamp, GET /v1/train/capabilities) parses the spec: its build and every spec key, wire path and query op it lacks; no push"),
    ("spec build", "<project-crate-dir> [--out FILE] [--push]", "the project file's spec (cargo run -q --manifest-path <dir>/Cargo.toml -- --print-spec), validated; printed, written to FILE, or pushed as spec push"),
    ("schema fields", "", "the wire keys this build reads and writes, per wire object (eval.rolling_origin, ledger_row, ...), generated from the wire types; --json: {\"<path>\": [keys]} for schema compat. The trainer stamp carries the same list as spec_schema.wire_fields"),
    ("schema compat", "<writer.json> <reader.json>", "whether the reader accepts every wire key the writer writes (each a schema fields --json document or a capability stamp with wire_fields; readers roll out first): exit 1 with each <path>.<key> the reader rejects, or when a side is unknown (a stamp without wire_fields)"),
    ("version", "", "this binary's git sha and build date (also --version)"),
];

/// `watt-rl --help` (every command) or `watt-rl <command> --help` (one).
fn help(cmd: Option<&str>) -> String {
    let mut out = String::new();
    for (name, usage, what) in COMMANDS
        .iter()
        .filter(|c| cmd.is_none_or(|n| Some(n) == c.0.split(' ').next()))
    {
        let _ = writeln!(
            out,
            "{}\n    {what}",
            format!("watt-rl {name} {usage}").trim_end()
        );
    }
    if cmd.is_none() {
        out.push_str("Every command takes --json (errors too: {\"error\":...} on stdout only, non-zero exit).\n");
    }
    out
}

const USAGE: &str = "usage: watt-rl <command> ... [--json]; watt-rl --help lists the commands";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let as_json = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "--help" || a == "-h") {
        let cmd = args.first().map(String::as_str).filter(|c| {
            !c.starts_with('-') && COMMANDS.iter().any(|x| x.0.split(' ').next() == Some(*c))
        });
        emit(&help(cmd));
        return ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(out) => {
            let cmd = args.first().map_or("", String::as_str);
            // A streaming command (`train --loop`, `train --follow`) printed as it went.
            if out.is_empty() {
                return ExitCode::SUCCESS;
            }
            emit(&if as_json {
                format!("{out}\n")
            } else {
                render(cmd, &out)
            });
            // `relabel --strict` and `cartridge check`: gates for CI and scripts.
            let strict = cmd == "relabel" && args.iter().any(|a| a == "--strict");
            let failed_check = cmd == "cartridge" && out.contains("\"pass\":false");
            if (strict && out.contains("\"warning\":")) || failed_check {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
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

/// Write to stdout; a closed pipe (`watt-rl runs p --json | head`) just ends the output.
fn emit(s: &str) {
    let _ = std::io::stdout().lock().write_all(s.as_bytes());
}

/// Serialize `v` to compact JSON.
fn to_json<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).expect("serializing CLI output to JSON")
}

/// Every command returns its result as JSON; [`render`] turns it into text without `--json`.
fn run(args: &[String]) -> Result<String, String> {
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("timeline") => timeline(rest),
        Some("relabel") => relabel(rest),
        Some("champion") if rest.first().map(String::as_str) == Some("pull") => {
            champion_pull(&rest[1..])
        }
        Some("cartridge") => match rest.first().map(String::as_str) {
            Some("check") if std::env::var_os(CHECK_CHILD).is_some() => check_child(&rest[1..]),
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
        Some("spec") => match rest.first().map(String::as_str) {
            Some(sub @ ("push" | "check")) => {
                let path = pos(&rest[1..], 0)?;
                let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                let spec = checked_spec(&text)?;
                if sub == "push" {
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
        Some("schema") => match rest.first().map(String::as_str) {
            Some("fields") => Ok(watt_rl_sdk::wire::wire_fields_json()),
            Some("compat") => schema_compat(&rest[1..]),
            _ => Err(
                "usage: watt-rl schema fields | schema compat <writer.json> <reader.json>".into(),
            ),
        },
        Some("--version" | "version") => Ok(version()),
        _ => Err(USAGE.to_string()),
    }
}

fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn opt_num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Result<T, String> {
    opt(args, name).map_or(Ok(default), |v| {
        v.parse()
            .map_err(|_| format!("{name} needs a number, got `{v}`"))
    })
}

/// Indices of the positional arguments: every `--flag` takes one value, except these.
fn positional_at(args: &[String]) -> Vec<usize> {
    const BOOL: &[&str] = &[
        "--json",
        "--help",
        "--list",
        "--strict",
        "--follow",
        "--loop",
        "--no-sync",
        "--push",
        "--force",
    ];
    let mut skip = false;
    let mut at = |a: &String| {
        let flag = a.starts_with("--");
        let positional = !skip && !flag;
        skip = !skip && flag && !BOOL.contains(&a.as_str());
        positional
    };
    (0..args.len()).filter(|&i| at(&args[i])).collect()
}

fn positional(args: &[String]) -> Vec<&str> {
    positional_at(args)
        .into_iter()
        .map(|i| args[i].as_str())
        .collect()
}

fn pos(args: &[String], i: usize) -> Result<&str, String> {
    positional(args)
        .get(i)
        .copied()
        .ok_or_else(|| USAGE.to_string())
}

/// A JSON number to `digits` significant digits (`null` when non-finite).
fn jnum(v: f64, digits: i32) -> JValue {
    serde_json::from_str(&sig(v, digits)).unwrap_or(JValue::Null)
}

/// A JSON number to 6 significant digits (f32 tape values: `12`, not `11.999999`).
fn jnum6(v: f64) -> JValue {
    jnum(v, 6)
}

/// `v` to `digits` significant digits (integer parts are never rounded), never `-0`.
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
    if s == "-0" {
        "0".into()
    } else {
        s.into()
    }
}

/// `ms` since the epoch as UTC ISO 8601 (`2026-01-01T00:00:00.000Z`), shown next to `ts_ms`.
fn iso(ms: i64) -> String {
    // Howard Hinnant's civil_from_days.
    let (days, rem) = (ms.div_euclid(86_400_000), ms.rem_euclid(86_400_000));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let (h, mi, s, milli) = (
        rem / 3_600_000,
        rem / 60_000 % 60,
        rem / 1000 % 60,
        rem % 1000,
    );
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{milli:03}Z")
}

// ------------------------------------------------------------------------------- text output

/// Text form of a command's JSON result (the generic renderer unless a command has its own).
fn render(cmd: &str, out: &str) -> String {
    let Ok(v) = json::parse(out) else {
        return format!("{out}\n");
    };
    let mut s = String::new();
    let has = |k| field(&v, k).is_some();
    match cmd {
        "cartridge" if has("checks") => check_text(&v, &mut s),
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
        // `spec build`: the spec itself, so `> spec.json` works without --json.
        "spec" if has("schema") => return format!("{out}\n"),
        "spec" if has("stamped") => trainer_text(&v, false, &mut s),
        "spec" => {
            let g = |k: &str| sv(&v, k, "");
            let _ = writeln!(
                s,
                "pushed spec {} for {}/{} (row format: {}, explore_eps: {}); the next sync uses it",
                g("pushed"),
                g("project"),
                g("model"),
                g("rows"),
                g("explore_eps")
            );
            if let Some(t) = field(&v, "trainer") {
                trainer_text(t, true, &mut s);
            }
        }
        "schema" if has("compatible") => {
            s.push_str("compatible: the reader accepts every key the writer writes\n")
        }
        "train" => train_text(&v, &mut s),
        "try" => try_text(&v, &mut s),
        "status" if matches!(field(&v, "capabilities"), Some(Value::Arr(_))) => {
            status_text(&v, arr(&v, "capabilities"), &mut s);
        }
        "relabel" | "timeline" if matches!(field(&v, "edits"), Some(Value::Arr(_))) => {
            let edits: Vec<String> = arr(&v, "edits").iter().map(edit_text).collect();
            let _ = writeln!(s, "edited: {}", edits.join("; "));
            let rest = match &v {
                Value::Obj(f) => f.iter().filter(|(k, _)| k != "edits").cloned().collect(),
                _ => Vec::new(),
            };
            // An edited timeline is `{"edits","events"}`: the events as the plain timeline's table.
            let body = match rest.as_slice() {
                [(k, events)] if k == "events" && cmd == "timeline" => events.clone(),
                _ => Value::Obj(rest),
            };
            text(&body, 0, &mut s);
        }
        _ => text(&v, 0, &mut s),
    }
    s
}

/// The project whose heads the planner gate compares: the Meta model's (`watt-meta`).
const META_PROJECT: &str = "watt-meta";

/// The SDK's [`ProjectView`] of `p` from its spec and ledger; `None` when neither loads.
fn fetch_view(p: &str, model: Option<&str>) -> Option<ProjectView> {
    let q = model_query(model);
    let spec = get(&format!("/v1/projects/{p}/spec{q}"))
        .ok()
        .and_then(|t| ProjectSpec::from_json(&t).ok());
    let rows = ledger(p, &q).unwrap_or_default();
    let model = model
        .map(String::from)
        .or_else(|| spec.as_ref().map(|s| s.model.clone()))
        .or_else(|| rows.last().map(|r| r.model.clone()))?;
    Some(project_view(p, &model, &rows, spec.as_ref()))
}

/// `"view":{..}` ([`fetch_view`]), and the view's model: the planner's default.
fn view_field(p: &str, model: Option<&str>) -> (Option<String>, Vec<String>) {
    let view = fetch_view(p, model);
    let field = view
        .iter()
        .map(|v| format!("\"view\":{}", v.to_json()))
        .collect();
    (view.map(|v| v.model), field)
}

/// `"gate_view":{..}`: [`META_PROJECT`]'s view; `None` for that project itself.
fn gate_view_field(p: &str) -> Option<String> {
    (p != META_PROJECT)
        .then(|| fetch_view(META_PROJECT, None))
        .flatten()
        .map(|v| format!("\"gate_view\":{}", v.to_json()))
}

/// A reply's `view`, and the planner gate's view (`gate_view`, else `view`).
fn views_of(v: &Value) -> (Option<ProjectView>, Option<ProjectView>) {
    let parse = |k| field(v, k).and_then(|x| ProjectView::from_json_value(x).ok());
    let view = parse("view");
    let gate = parse("gate_view").or_else(|| view.clone());
    (view, gate)
}

/// The first 8 characters of a spec version id.
fn short(v: &str) -> &str {
    v.get(..8).unwrap_or(v)
}

/// A JSON object reply with `extra` fields appended (`body` itself otherwise).
fn with_fields(body: &str, extra: &[String]) -> String {
    let trimmed = body.trim_end();
    match trimmed.strip_suffix('}') {
        Some(head) if !extra.is_empty() && trimmed.trim_start().starts_with('{') => {
            let sep = if head.trim_end().ends_with('{') {
                ""
            } else {
                ","
            };
            format!("{head}{sep}{}}}", extra.join(","))
        }
        _ => body.to_string(),
    }
}

/// One line for a [`TrainerCheck`] reply (`pushed`: of a `spec push`).
fn trainer_text(v: &Value, pushed: bool, out: &mut String) {
    let g = |k: &str| sv(v, k, "");
    if g("stamped") != "true" {
        let what = if pushed {
            "pushed unchecked"
        } else {
            "not checked"
        };
        let _ = writeln!(out, "note: {}: {what}", g("note"));
        return;
    }
    let missing = strs(v, "unsupported");
    let verdict = if missing.is_empty() {
        "parses this spec".to_string()
    } else {
        format!("cannot parse this spec: it lacks {}", missing.join(", "))
    };
    let (p, b) = (g("platform"), g("build"));
    let _ = writeln!(out, "the deployed trainer ({p}, build {b}) {verdict}");
}

/// The A/B line ([`AbReadout`], the view's planner input).
fn ab_text(ab: &AbReadout, out: &mut String) {
    let f = |x: f64, plus: bool| match (x.is_finite(), plus) {
        (false, _) => "-".to_string(),
        (true, true) => format!("{x:+.3}"),
        (true, false) => format!("{x:.3}"),
    };
    let _ = writeln!(
        out,
        "A/B (last {} sweeps with both choosers): Meta \u{2212} heuristic on {} = {} (95% CI [{}, {}], n={})",
        ab.jobs,
        ab.head,
        f(ab.delta, true),
        f(ab.lo, false),
        f(ab.hi, false),
        ab.jobs
    );
}

/// `status` (see [`COMMANDS`]): Mission Control's view plus `view`, `planner`, `gate_view`.
fn status(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let v = get(&format!("/v1/projects/{p}{}", model_q(args)))?;
    let model = opt(args, "--model").or_else(|| {
        serde_json::from_str::<JValue>(&v)
            .ok()?
            .get("model")?
            .as_str()
            .map(String::from)
    });
    let (model, mut extra) = view_field(p, model.as_deref());
    let planner = get(&format!(
        "/v1/projects/{p}/planner{}",
        model_query(model.as_deref())
    ))
    .ok()
    .filter(|t| t.trim_start().starts_with('{'));
    if let Some(pl) = planner {
        extra.push(format!("\"planner\":{}", pl.trim()));
        extra.extend(gate_view_field(p));
    }
    Ok(with_fields(&v, &extra))
}

/// The planner gate: a summary line, then per head `head: meta X vs <live path> Y: <why>`, each
/// labelled by its own row in `gate` (the Meta model's view), else the head's live path.
fn gate_text(v: &Value, gate: Option<&ProjectView>, out: &mut String) {
    let g = |k: &str| sv(v, k, "-");
    if field(v, "ranker").is_some() {
        let _ = writeln!(
            out,
            "planner: {}; Meta champion gen {}; Meta beats heuristic: {}{}",
            g("ranker"),
            g("meta_champion_generation"),
            g("meta_beats_heuristic"),
            field(v, "candidates")
                .and_then(scalar)
                .map_or_else(String::new, |k| format!("; {k} candidates per packed job"))
        );
    }
    for h in arr(v, "gate") {
        let c = |k: &str| match field(h, k) {
            Some(Value::Num(n)) => n
                .parse::<f64>()
                .map_or_else(|_| n.clone(), |x| format!("{x:.4}")),
            Some(x) => scalar(x).unwrap_or_else(|| "-".into()),
            None => "-".into(),
        };
        let why = field(h, "reason")
            .and_then(scalar)
            .filter(|r| r != "null" && r != "-")
            .unwrap_or_else(|| {
                if c("beat") == "true" {
                    "beat".into()
                } else {
                    "no beat".into()
                }
            });
        let head = c("head");
        let row = field(h, "seq")
            .and_then(scalar)
            .and_then(|q| q.parse::<u64>().ok())
            .and_then(|q| Some((q, gate?.gate(q, &head)?)));
        let current = gate.and_then(|g| g.spec_version.as_deref()).unwrap_or("");
        if let Some((q, (run, _))) = &row {
            let spec = run.spec_version.as_deref().unwrap_or("");
            if !current.is_empty() && spec != current {
                let _ = writeln!(
                    out,
                    "  {head}: no rows under spec {} yet (latest judged row seq {q} is under spec {})",
                    short(current),
                    if spec.is_empty() { "?" } else { short(spec) }
                );
                continue;
            }
        }
        let name = match &row {
            Some((_, (_, r))) => r.live_name.as_deref(),
            None => gate.and_then(|g| g.head(&head)?.live_name.as_deref()),
        };
        let _ = writeln!(
            out,
            "  {head}: meta {} vs {} {}: {why}",
            c("meta"),
            name.unwrap_or("heuristic"),
            c("heuristic")
        );
    }
}

/// `<model> vs live: head 0.81 vs <live path> 0.74 (+0.07), ..`; `None` without any.
fn vs_live_line(v: &ProjectView) -> Option<String> {
    let parts: Vec<String> = v
        .heads
        .iter()
        .filter_map(|h| {
            let x = h.champion_vs_live.as_ref()?;
            Some(format!(
                "{} {:.2} vs {} {:.2} ({:+.2})",
                h.head,
                x.score,
                h.live_name.as_deref().unwrap_or("heuristic"),
                x.live,
                x.score - x.live
            ))
        })
        .collect();
    (!parts.is_empty()).then(|| format!("{} vs live: {}", v.model, parts.join(", ")))
}

/// The latest run's act heads with their off-policy support: effective sample size and the
/// share of the candidate's choices the logger could have made (`GateHead::ess`, `support`).
fn support_line(view: &ProjectView) -> Option<String> {
    let g = view
        .gates
        .iter()
        .rev()
        .find(|g| g.heads.iter().any(|h| h.ess.is_some()))?;
    let parts: Vec<String> = g
        .heads
        .iter()
        .filter_map(|h| {
            let ess = h.ess?;
            let sup = h.support.map_or("-".into(), |x| sig(x, 3));
            Some(format!(
                "{} ESS {} of {} rows, support {sup}",
                h.head,
                sig(ess, 4),
                h.rows.map_or("-".into(), |r| r.to_string())
            ))
        })
        .collect();
    Some(format!("act support (run {}): {}", g.run, parts.join("; ")))
}

/// `status` text: summary, vs live, A/B, the planner gate, act support, one row per capability.
fn status_text(v: &Value, caps: &[Value], out: &mut String) {
    let s = |x: &Value, k: &str| sv(x, k, "-");
    let n = |x: &Value, k: &str, d| s(x, k).parse().map_or_else(|_| "-".into(), |f| sig(f, d));
    // Mission Control counts `experiments` per ledger row (one per capability per job).
    let _ = writeln!(
        out,
        "{} / {}: {} (generation {}), elo {}; {} promoted, {} experiment rows (one per capability per job; `runs` lists them)",
        s(v, "project"),
        s(v, "model"),
        s(v, "generation_name"),
        s(v, "generation"),
        n(v, "elo", 5),
        s(v, "promoted"),
        s(v, "experiments"),
    );
    let (view, gate) = views_of(v);
    if let Some(view) = &view {
        if let Some(l) = vs_live_line(view) {
            let _ = writeln!(out, "{l}");
        }
        if let Some(ab) = &view.ab {
            ab_text(ab, out);
        }
        if let Some(l) = support_line(view) {
            let _ = writeln!(out, "{l}");
        }
    }
    if let Some(pl) = field(v, "planner") {
        gate_text(pl, gate.as_ref(), out);
    }
    let header = ["capability", "kind", "metric", "lockbox", "mode", "armed"];
    let cells: Vec<Vec<String>> = caps
        .iter()
        .map(|c| {
            let primary = if s(c, "primary") == "true" { " *" } else { "" };
            vec![
                format!("{}{primary}", s(c, "id")),
                s(c, "kind"),
                s(c, "metric"),
                n(c, "lockbox_score", 4),
                s(c, "mode"),
                s(c, "armed"),
            ]
        })
        .collect();
    grid(&header, &cells, 0, out);
}

fn scalar(v: &Value) -> Option<String> {
    match v {
        Value::Null => Some("-".into()),
        Value::Bool(b) => Some(b.to_string()),
        Value::Num(n) => Some(n.clone()),
        Value::Str(s) => Some(s.clone()),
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

/// True for a non-empty array of flat objects (no nested arrays of objects or multi-level objects).
fn is_table(v: &Value) -> bool {
    let flat_cell = |x: &Value| match x {
        Value::Arr(a) => a.iter().all(|e| scalar(e).is_some()),
        Value::Obj(inner) => inner.iter().all(|(_, e)| {
            !matches!(e, Value::Obj(_) | Value::Arr(_))
                || matches!(e, Value::Arr(a) if a.iter().all(|i| scalar(i).is_some()))
        }),
        _ => true,
    };
    matches!(v, Value::Arr(items) if !items.is_empty() && items.iter().all(|i| {
        matches!(i, Value::Obj(f) if f.iter().all(|(_, x)| flat_cell(x)))
    }))
}

fn text(v: &Value, indent: usize, out: &mut String) {
    let pad = " ".repeat(indent);
    match v {
        Value::Obj(fields) => {
            for (k, x) in fields {
                match (scalar(x), x) {
                    (Some(s), _) => {
                        let _ = writeln!(out, "{pad}{k}: {s}");
                    }
                    (None, Value::Arr(a)) if a.is_empty() => {
                        let _ = writeln!(out, "{pad}{k}: []");
                    }
                    (None, Value::Arr(a)) if a.iter().all(|i| scalar(i).is_some()) => {
                        let items: Vec<String> = a.iter().map(compact).collect();
                        let _ = writeln!(out, "{pad}{k}: {}", items.join(", "));
                    }
                    _ => {
                        let _ = writeln!(out, "{pad}{k}:");
                        text(x, indent + 2, out);
                    }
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

/// `v[key]` as text (`d` when missing or not a scalar).
fn sv(v: &Value, key: &str, d: &str) -> String {
    field(v, key).and_then(scalar).unwrap_or_else(|| d.into())
}

/// `v[key]` as an array (empty when missing or not an array).
fn arr<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    match field(v, key) {
        Some(Value::Arr(a)) => a,
        _ => &[],
    }
}

/// The scalars of the array `v[key]`.
fn strs(v: &Value, key: &str) -> Vec<String> {
    arr(v, key).iter().filter_map(scalar).collect()
}

/// Columns in first-seen key order; a row's `warning` goes under the table.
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
        if let Some(w) = field(r, "warning").and_then(scalar) {
            let _ = writeln!(out, "{}warning: {}: {w}", " ".repeat(indent), c[0]);
        }
    }
}

fn grid<S: AsRef<str>>(header: &[S], cells: &[Vec<String>], indent: usize, out: &mut String) {
    let width = |s: &str| s.chars().count();
    let header: Vec<&str> = header.iter().map(AsRef::as_ref).collect();
    let widths: Vec<usize> = (0..header.len())
        .map(|i| {
            cells
                .iter()
                .map(|r| width(&r[i]))
                .fold(width(header[i]), usize::max)
        })
        .collect();
    let pad = " ".repeat(indent);
    let rows = cells
        .iter()
        .map(|r| r.iter().map(String::as_str).collect::<Vec<_>>());
    for row in std::iter::once(header.clone()).chain(rows) {
        let mut line = pad.clone();
        for (i, c) in row.iter().enumerate() {
            line.push_str(c);
            if i + 1 < row.len() {
                line.push_str(&" ".repeat(widths[i] - width(c) + 2));
            }
        }
        let _ = writeln!(out, "{}", line.trim_end());
    }
}

// ------------------------------------------------------------------------------- Watt APIs & storage

/// One key for every command; `operator: Some(cmd)` needs `ml_operator` (`WATT_OPERATOR_KEY`
/// overrides the key for those).
fn http_req(
    method: &str,
    path: &str,
    body: Option<&str>,
    operator: Option<&str>,
    timeout: Option<std::time::Duration>,
) -> Result<String, String> {
    let mut cfg = WattConfig::from_env(Some("watt-rl"))?;
    if let Some(t) = timeout {
        cfg.timeout = t;
    }
    if let Some(k) = operator
        .and(std::env::var("WATT_OPERATOR_KEY").ok())
        .filter(|k| !k.trim().is_empty())
    {
        cfg.api_key = k.trim().to_string();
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
        // Not `into_string`: it refuses bodies over 10 MB (a long ledger is bigger).
        Ok(r) => {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut r.into_reader(), &mut text)
                .map(|_| text)
                .map_err(|e| format!("{method} {url}: {e}"))
        }
        Err(ureq::Error::Status(code, r)) => {
            let body = r.into_string().unwrap_or_default();
            // An R2/S3 XML error passed through: its `<Code>` only.
            let body = match body
                .split_once("<Code>")
                .and_then(|(_, c)| c.split_once('<'))
            {
                Some((c, _)) if body.starts_with("<?xml") => c.to_string(),
                _ => body,
            };
            Err(format!("{method} {url}: HTTP {code}: {body}"))
        }
        Err(e) => Err(format!("{method} {url}: {e}")),
    }
    .map_err(|e| match operator {
        Some(cmd) if e.contains(": HTTP 403") => format!(
            "{cmd}: this key lacks ml_operator (~/.config/watt/watt-rl.key) — ask ops to set it via \
             /v1/keys/ml-operator"
        ),
        _ => e,
    })
}

fn get(path: &str) -> Result<String, String> {
    http_req("GET", path, None, None, None)
}

fn post(path: &str, body: &str, operator: &str) -> Result<String, String> {
    http_req("POST", path, Some(body), Some(operator), None)
}

fn transport(context: &str) -> Result<WattTransport, String> {
    WattTransport::from_env(Some("watt-rl")).map_err(|e| format!("{context} {e}"))
}

/// `sync <project>/<model> <rows.jsonl|dir>.. [--overlay <labels.jsonl|dir>]..`:
/// zero-code JSONL tape sync using Watt's stored spec, with optional additive overlay merges.
fn sync_cmd(args: &[String]) -> Result<String, String> {
    let pos_args = positional(args);
    if pos_args.len() < 2 {
        return Err(
            "usage: watt-rl sync <project>/<model> <rows.jsonl|dir>.. [--overlay <labels.jsonl|dir>].."
                .into(),
        );
    }
    let Some((project, model)) = pos_args[0].split_once('/') else {
        return Err(format!("expected <project>/<model>, got `{}`", pos_args[0]));
    };
    if project.is_empty() || model.is_empty() {
        return Err(format!("expected <project>/<model>, got `{}`", pos_args[0]));
    }
    let mut overlays = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--overlay" {
            let v = args
                .get(i + 1)
                .ok_or_else(|| "--overlay needs a path".to_string())?;
            overlays.push(std::path::PathBuf::from(v));
            i += 2;
        } else {
            i += 1;
        }
    }
    let paths: Vec<std::path::PathBuf> =
        pos_args[1..].iter().map(std::path::PathBuf::from).collect();
    let (synced, ov) =
        watt_client::rows::sync_rows_with_stored_spec_overlays(project, model, &paths, &overlays)?;
    let mut out = json!({
        "project": synced.spec.project,
        "model": synced.spec.model,
        "spec_version": synced.spec.version_id(),
        "dataset_version": synced.dataset.version_id,
        "lockbox_version": synced.dataset.lockbox_version_id,
        "n_records": synced.tape.n_records(),
        "n_train": synced.tape.n_train,
        "n_val": synced.tape.n_val,
        "n_lockbox": synced.tape.n_lockbox,
        "n_entities": synced.tape.n_entities,
        "manifest_url": synced.dataset.manifest_url,
    });
    if ov.merged + ov.added + ov.unmatched > 0 {
        out["overlays_merged"] = json!(ov.merged);
        out["overlays_added"] = json!(ov.added);
        out["overlays_unmatched"] = json!(ov.unmatched);
    }
    Ok(out.to_string())
}

fn version() -> String {
    json!({ "sha": env!("WATT_RL_SHA"), "built": env!("WATT_RL_DATE") }).to_string()
}

/// `train`'s query: `--model` plus a one-sweep `--candidates N` (candidates per packed job).
fn train_q(args: &[String]) -> Result<String, String> {
    let mut q = model_q(args);
    if let Some(n) = opt(args, "--candidates") {
        let n: u32 = n.parse().map_err(|_| "--candidates needs a number")?;
        q.push_str(&format!(
            "{}candidates={n}",
            if q.is_empty() { "?" } else { "&" }
        ));
    }
    Ok(q)
}

fn model_q(args: &[String]) -> String {
    model_query(opt(args, "--model").as_deref())
}

fn model_query(model: Option<&str>) -> String {
    model.map_or_else(String::new, |m| format!("?model={m}"))
}

/// Project `p`'s ledger rows (`GET /v1/projects/{p}/experiments{q}`).
fn ledger(p: &str, q: &str) -> Result<Vec<watt_rl_sdk::wire::LedgerRow>, String> {
    parse_ledger_rows(&get(&format!("/v1/projects/{p}/experiments{q}"))?)
        .map_err(|e| format!("{p} ledger: {e}"))
}

/// Project `p`'s current spec from Mission Control (`--model M`: that model's).
fn remote_spec(p: &str, args: &[String]) -> Result<ProjectSpec, String> {
    let text = get(&format!("/v1/projects/{p}/spec{}", model_q(args)))?;
    let spec = ProjectSpec::from_json(&text).map_err(|e| format!("{p} spec: {e}"))?;
    match opt(args, "--model").filter(|m| !spec.model.eq_ignore_ascii_case(m)) {
        Some(m) => Err(format!(
            "Mission Control returned the spec of model `{}`, not `{m}`",
            spec.model
        )),
        None => Ok(spec),
    }
}

/// The ledger rows of a project (wire JSON). The text form shows why failed jobs failed.
fn runs(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let rows = ledger(p, &model_q(args))?;
    if let (true, Some(m)) = (rows.is_empty(), opt(args, "--model")) {
        let all = ledger(p, "")?;
        let mut models: Vec<&str> = all.iter().map(|r| r.model.as_str()).collect();
        models.sort_unstable();
        models.dedup();
        let models = if models.is_empty() {
            "none yet".into()
        } else {
            models.join(", ")
        };
        return Err(format!("no runs for model {m} in {p} (models: {models})"));
    }
    Ok(format!(
        "[{}]",
        rows.iter()
            .map(|r| r.to_json())
            .collect::<Vec<_>>()
            .join(",")
    ))
}

/// `schema compat <writer> <reader>`: [`watt_rl_sdk::wire::wire_compat`]; an error (exit 1)
/// lists what the reader would reject.
fn schema_compat(args: &[String]) -> Result<String, String> {
    let read = |i| {
        let path = pos(args, i)?;
        std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
    };
    match watt_rl_sdk::wire::wire_compat(&read(0)?, &read(1)?) {
        Ok(()) => Ok(json!({ "compatible": true }).to_string()),
        Err(missing) => Err(format!(
            "the reader rejects what the writer writes (roll the reader out first): {}",
            missing.join(", ")
        )),
    }
}

fn runs_table(rows: &[watt_rl_sdk::wire::LedgerRow], out: &mut String) {
    let header: Vec<&str> = "seq run_id job_id capability verdict score reason"
        .split(' ')
        .collect();
    let opt_s = |v: Option<&str>| v.unwrap_or("-").to_string();
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            // Every row's reason (a bootstrap, a hold, why a job failed), else its notes.
            let why = r
                .reason
                .as_deref()
                .filter(|s| !s.is_empty())
                .or(r.notes.as_deref().filter(|s| !s.is_empty()))
                .or((r.verdict == Some(Verdict::Failed)).then_some("(no reason recorded)"))
                .map(redact_reason)
                .unwrap_or_default()
                .into_owned();
            // A failed row's class, as Mission Control recorded it.
            let why = match (r.verdict, r.reason_class) {
                (Some(Verdict::Failed), Some(class)) => format!("[{}] {why}", class.as_str()),
                _ => why,
            };
            vec![
                r.experiment_seq.map_or("-".into(), |s| s.to_string()),
                opt_s(r.run_id.as_deref()),
                opt_s(r.job_id.as_deref()),
                r.capability.clone(),
                r.verdict
                    .map_or(r.kind.as_str(), Verdict::as_str)
                    .to_string(),
                r.score.map_or("-".into(), |s| format!("{s:.4}")),
                why,
            ]
        })
        .collect();
    grid(&header, &cells, 0, out);
}

fn compare(args: &[String]) -> Result<String, String> {
    #[derive(Serialize)]
    struct CompareRow<'a> {
        outcome: &'a str,
        a: JValue,
        b: Option<JValue>,
        delta: Option<JValue>,
        better: Option<&'static str>,
        lockbox_a: Option<&'a str>,
        lockbox_b: Option<&'a str>,
        comparable: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        warning: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        ess_a: Option<JValue>,
        #[serde(skip_serializing_if = "Option::is_none")]
        support_a: Option<JValue>,
        #[serde(skip_serializing_if = "Option::is_none")]
        ess_b: Option<JValue>,
        #[serde(skip_serializing_if = "Option::is_none")]
        support_b: Option<JValue>,
    }

    let (p, a, b) = (pos(args, 0)?, pos(args, 1)?, pos(args, 2)?);
    let rows = ledger(p, &model_q(args))?;
    use watt_rl_sdk::wire::Direction;
    type Scores<'a> = BTreeMap<String, (f64, Option<Direction>, Option<&'a str>, [Option<f64>; 2])>;
    let score = |run: &str| -> Result<Scores, String> {
        let mine: Vec<_> = rows
            .iter()
            .filter(|r| {
                [&r.run_id, &r.job_id]
                    .iter()
                    .any(|id| id.as_deref() == Some(run))
            })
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
            let why = if why.starts_with(verdict) {
                why.to_string()
            } else {
                format!("{verdict}: {why}")
            };
            return Err(format!(
                "run {run} has no scores ({why}); nothing to compare"
            ));
        }
        Ok(s)
    };
    let (sa, sb) = (score(a)?, score(b)?);
    // The newer of two lockboxes: the one the ledger used last.
    let last_used = |lb: &str| {
        rows.iter()
            .filter(|r| r.lockbox.as_deref() == Some(lb))
            .map(|r| r.ts_ms)
            .max()
    };
    let out: Vec<CompareRow<'_>> = sa
        .iter()
        .map(|(cap, (va, dir, la, sup_a))| {
            let (vb, lb) = (sb.get(cap).map(|x| x.0), sb.get(cap).and_then(|x| x.2));
            let comparable = vb.is_none() || la == &lb;
            let warning = match (comparable, la, lb) {
                (true, ..) => None,
                (false, Some(x), Some(y)) => {
                    let newer = if last_used(y) > last_used(x) { b } else { a };
                    Some(format!(
                        "scores are not comparable: lockbox {x} vs {y}; {newer}, scored on the \
                         newer lockbox, is the fair one (rescore the other on it)"
                    ))
                }
                (false, ..) => {
                    Some("scores may not be comparable: one run has no lockbox recorded".into())
                }
            };
            let lower = dir.or(sb.get(cap).and_then(|x| x.1)) == Some(Direction::LowerIsBetter);
            let better = vb.map(|vb| match (vb - va).partial_cmp(&0.0) {
                Some(std::cmp::Ordering::Equal) | None => "=",
                Some(o) if (o == std::cmp::Ordering::Greater) != lower => "b",
                _ => "a",
            });
            let sup_b = sb.get(cap).map(|x| x.3).unwrap_or_default();
            CompareRow {
                outcome: cap,
                a: jnum6(*va),
                b: vb.map(jnum6),
                delta: vb.map(|v| jnum(v - va, 4)),
                better,
                lockbox_a: *la,
                lockbox_b: lb,
                comparable,
                warning,
                ess_a: sup_a[0].map(jnum6),
                support_a: sup_a[1].map(jnum6),
                ess_b: sup_b[0].map(jnum6),
                support_b: sup_b[1].map(jnum6),
            }
        })
        .collect();
    Ok(to_json(&out))
}

/// `planner` (see [`COMMANDS`]): the gate, or with `--set` / `--candidates` `POST` the change.
fn planner(args: &[String]) -> Result<String, String> {
    #[derive(Serialize)]
    struct PlannerUpdate<'a> {
        model: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        ranker: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        candidates: Option<u32>,
        reason: &'a str,
    }
    let p = pos(args, 0)?;
    let ranker = opt(args, "--set");
    let candidates = opt(args, "--candidates")
        .map(|n| n.parse::<u32>().map_err(|_| "--candidates needs a number"))
        .transpose()?;
    if ranker.is_none() && candidates.is_none() {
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
    // A ranker flip needs a logged reason; a candidates budget gets a default one.
    let reason = match (opt(args, "--reason"), &ranker, candidates) {
        (Some(r), ..) => r,
        (None, None, Some(n)) => format!("candidates per packed job: {n}"),
        _ => return Err("--reason is required (it is logged)".into()),
    };
    let body = to_json(&PlannerUpdate {
        model: &model,
        ranker: ranker.as_deref(),
        candidates,
        reason: &reason,
    });
    post(&format!("/v1/projects/{p}/planner"), &body, "planner")
}

/// `rollback` (see [`COMMANDS`]): `POST /v1/projects/{p}/rollback` ([`RollbackRequest`]).
fn rollback(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let generation: u64 = pos(args, 1)?
        .parse()
        .map_err(|_| "generation must be a number")?;
    let model = opt(args, "--model").ok_or("--model is required")?;
    let reason = opt(args, "--reason").ok_or("--reason is required (it is ledgered)")?;
    let req = RollbackRequest::new(&model, generation, &reason);
    req.validate().map_err(|e| e.to_string())?;
    post(
        &format!("/v1/projects/{p}/rollback"),
        &req.to_json(),
        "rollback",
    )
}

/// `spec push` (see [`COMMANDS`]): refused when the trainer stamp lacks parts, unless `--force`.
fn spec_push(spec: &ProjectSpec, args: &[String]) -> Result<String, String> {
    let wire = spec.to_json();
    let check = trainer_check(&wire, args)?;
    if let TrainerCheck::Stamped { build, missing, .. } = &check {
        if !missing.is_empty() && !args.iter().any(|a| a == "--force") {
            return Err(format!(
                "the deployed trainer (build {build}) cannot parse this spec: it lacks {}; \
                 deploy a newer trainer, or --force to push anyway",
                missing.join(", ")
            ));
        }
    }
    post("/v1/rl/specs", &wire, "spec push")?;
    Ok(json!({
        "pushed": spec.version_id(),
        "project": spec.project,
        "model": spec.model,
        "rows": spec.rows.is_some(),
        "explore_eps": spec.explore_eps,
        "trainer": check.to_value(),
    })
    .to_string())
}

/// A spec file's text, strictly parsed and validated (`spec push|check|build`).
fn checked_spec(text: &str) -> Result<ProjectSpec, String> {
    let spec = ProjectSpec::from_json(text.trim()).map_err(|e| format!("spec: {e}"))?;
    spec.validate().map_err(|e| format!("spec: {e}"))?;
    Ok(spec)
}

/// What [`trainer_check`] found.
enum TrainerCheck {
    /// The deployed trainer stamped its capabilities: its `build` and the spec parts it lacks
    /// ([`watt_rl_sdk::schema::spec::unsupported_by`]; empty = it parses the spec).
    Stamped {
        platform: String,
        build: String,
        missing: Vec<String>,
    },
    /// No stamp to check against (404, no stamp in the release, or no `spec_schema`).
    Unstamped { platform: String, note: String },
}

impl TrainerCheck {
    fn to_value(&self) -> JValue {
        match self {
            Self::Stamped {
                platform,
                build,
                missing,
            } => json!({
                "platform": platform,
                "stamped": true,
                "build": build,
                "ok": missing.is_empty(),
                "unsupported": missing,
            }),
            Self::Unstamped { platform, note } => json!({
                "platform": platform,
                "stamped": false,
                "note": note,
            }),
        }
    }
}

/// Check `spec_json` against the trainer stamp (`/v1/train/capabilities?platform=P`).
fn trainer_check(spec_json: &str, args: &[String]) -> Result<TrainerCheck, String> {
    let platform = opt(args, "--platform").unwrap_or_else(|| "linux-x86_64".into());
    let stamp = get(&format!("/v1/train/capabilities?platform={platform}"));
    trainer_check_of(spec_json, platform, stamp)
}

/// [`trainer_check`] on a fetched `stamp` reply. Only HTTP 404 is treated as unstamped;
/// non-404 HTTP/network errors fail closed.
fn trainer_check_of(
    spec_json: &str,
    platform: String,
    stamp: Result<String, String>,
) -> Result<TrainerCheck, String> {
    let unstamped = |why: &str| {
        Ok(TrainerCheck::Unstamped {
            note: format!("no trainer capability stamp for {platform} ({why})"),
            platform: platform.clone(),
        })
    };
    let text = match stamp {
        Ok(t) => t,
        Err(e) if e.contains(": HTTP 404") => return unstamped("not published yet"),
        Err(e) => return Err(e),
    };
    let Ok(v) = serde_json::from_str::<JValue>(&text) else {
        return unstamped("the stamp is not JSON");
    };
    // The stamp nests the capabilities under `spec_schema`.
    let Some(caps) = v.get("spec_schema").filter(|x| x.is_object()) else {
        return unstamped("the stamp has no spec_schema");
    };
    let Some(build) = v.get("build").and_then(JValue::as_str).map(String::from) else {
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

/// `spec build` (see [`COMMANDS`]): the spec a project crate prints with `--print-spec`.
fn spec_build(args: &[String]) -> Result<String, String> {
    let dir = pos(args, 0)?;
    let manifest = std::path::Path::new(dir).join("Cargo.toml");
    let out = std::process::Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
        .args(["run", "-q", "--manifest-path"])
        .arg(&manifest)
        .args(["--", "--print-spec"])
        .output()
        .map_err(|e| format!("cargo run {}: {e}", manifest.display()))?;
    if !out.status.success() {
        return Err(format!(
            "cargo run {} -- --print-spec: {}",
            manifest.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let spec = checked_spec(&String::from_utf8(out.stdout).map_err(|e| e.to_string())?)?;
    if let Some(file) = opt(args, "--out") {
        std::fs::write(&file, format!("{}\n", spec.to_json()))
            .map_err(|e| format!("{file}: {e}"))?;
    }
    if args.iter().any(|a| a == "--push") {
        return spec_push(&spec, args);
    }
    Ok(spec.to_json())
}

/// `train` (see [`COMMANDS`]): `POST /v1/projects/{p}/train`, the one way training starts.
fn train(args: &[String]) -> Result<String, String> {
    if args.iter().any(|a| a == "--loop") {
        return train_loop(args);
    }
    let reply = start_sweep("train", pos(args, 0)?, &train_q(args)?, &request_id())?;
    // The shadow gate's heads are named by their live paths ([`gate_text`]).
    let gate = reply
        .contains("\"meta_shadow\"")
        .then(|| fetch_view(META_PROJECT, None))
        .flatten()
        .map(|v| format!("\"gate_view\":{}", v.to_json()));
    let reply = with_fields(&reply, &Vec::from_iter(gate));
    if !args.iter().any(|a| a == "--follow") {
        return Ok(reply);
    }
    let as_json = args.iter().any(|a| a == "--json");
    emit(&if as_json {
        format!("{reply}\n")
    } else {
        render("train", &reply)
    });
    let v: JValue = serde_json::from_str(&reply).map_err(|e| format!("train reply: {e}"))?;
    follow_jobs(
        sweep_jobs(&v),
        opt_num(args, "--pause", 5u64)?.max(1),
        as_json,
    );
    Ok(String::new())
}

/// The jobs a sweep reply started: `(job_id, name, candidate names)`.
fn sweep_jobs(v: &JValue) -> Vec<FollowJob> {
    let name = |j: &JValue| {
        j.get("name")
            .and_then(JValue::as_str)
            .unwrap_or("")
            .to_string()
    };
    v.get("jobs")
        .and_then(JValue::as_array)
        .into_iter()
        .flatten()
        .filter_map(|j| {
            let candidates = j
                .get("candidates")
                .and_then(JValue::as_array)
                .into_iter()
                .flatten()
                .map(name)
                .filter(|n| !n.is_empty())
                .collect();
            Some(FollowJob {
                id: j.get("job_id").and_then(JValue::as_str)?.to_string(),
                name: name(j),
                candidates,
                ..FollowJob::default()
            })
        })
        .collect()
}

/// One job `--follow` streams, and what it has printed of it so far.
#[derive(Default)]
struct FollowJob {
    id: String,
    name: String,
    /// A packed job's candidates: an eval line naming one is prefixed with it.
    candidates: Vec<String>,
    stages: Vec<String>,
    lines: std::collections::HashSet<String>,
    done: bool,
}

/// One event `--follow` prints (`node`, `stage`, `eval`, `status`); `t`: seconds since submit.
struct FollowEvent {
    label: String,
    kind: &'static str,
    text: String,
    t: Option<i64>,
}

/// Mission Control's train-job statuses that end a job.
const JOB_TERMINAL: [&str; 5] = ["succeeded", "failed", "cancelled", "canceled", "error"];
/// Stage order for stages reached in the same millisecond (Mission Control's `STAGES`).
const JOB_STAGES: &str =
    "submitted node_assigned prep_started data_ready train_started train_done released evaled ended";

impl FollowJob {
    /// The events of a `/v1/train/jobs/{id}` reply not printed before, in order; a final
    /// status ends the job.
    fn update(&mut self, v: &JValue) -> Vec<FollowEvent> {
        let mut out = Vec::new();
        let mut stages: Vec<(String, i64)> = v
            .get("stages")
            .and_then(JValue::as_object)
            .into_iter()
            .flatten()
            .filter_map(|(k, x)| Some((k.clone(), x.as_i64()?)))
            .collect();
        let rank = |k: &str| {
            JOB_STAGES
                .split(' ')
                .position(|s| s == k)
                .unwrap_or(usize::MAX)
        };
        stages.sort_by(|a, b| a.1.cmp(&b.1).then(rank(&a.0).cmp(&rank(&b.0))));
        let t0 = stages
            .iter()
            .find(|(k, _)| k == "submitted")
            .or(stages.first())
            .map(|s| s.1);
        let secs = |ms: i64| t0.map(|t| (ms - t + 500).div_euclid(1000));
        let label = format!("{} {}", self.id, self.name).trim_end().to_string();
        let ev = |label: &str, kind, text, t| FollowEvent {
            label: label.into(),
            kind,
            text,
            t,
        };
        let node = v
            .get("node")
            .and_then(JValue::as_str)
            .filter(|n| *n != "-" && !n.is_empty());
        let status = v.get("status").and_then(JValue::as_str).unwrap_or("");
        for (k, ms) in &stages {
            if k == "submitted" || k == "ended" || self.stages.contains(k) {
                continue;
            }
            self.stages.push(k.clone());
            if k == "node_assigned" {
                let on = node.unwrap_or("-");
                out.push(ev(&label, "node", format!("node {on}"), secs(*ms)));
            } else {
                out.push(ev(&label, "stage", k.clone(), secs(*ms)));
            }
        }
        let stdout = v.get("stdout_tail").and_then(JValue::as_str).unwrap_or("");
        for line in stdout.lines().map(str::trim) {
            let eval = line.starts_with("[eval]") || line.starts_with("[watt-train eval]");
            if !eval || !self.lines.insert(line.to_string()) {
                continue;
            }
            let who = self
                .candidates
                .iter()
                .filter(|c| line.contains(c.as_str()))
                .max_by_key(|c| c.len())
                .map_or_else(|| label.clone(), |c| format!("{} {c}", self.id));
            out.push(ev(&who, "eval", redact_reason(line).into_owned(), None));
        }
        if JOB_TERMINAL.contains(&status) {
            self.done = true;
            let ended = stages.iter().find(|(k, _)| k == "ended").map(|s| s.1);
            let why = v
                .get("error")
                .and_then(JValue::as_str)
                .filter(|e| *e != "-" && !e.is_empty())
                .map(|e| format!(": {}", redact_reason(e)))
                .unwrap_or_default();
            out.push(ev(
                &label,
                "status",
                format!("{status}{why}"),
                ended.and_then(secs),
            ));
        }
        out
    }
}

impl FollowEvent {
    fn line(&self, as_json: bool) -> String {
        if as_json {
            let (job, name) = self.label.split_once(' ').unwrap_or((&self.label, ""));
            json!({ "job": job, "name": name, "kind": self.kind, "text": self.text, "t": self.t })
                .to_string()
        } else {
            match self.t {
                Some(t) => format!("{}: {} +{t}s", self.label, self.text),
                None => format!("{}: {}", self.label, self.text),
            }
        }
    }
}

/// `--follow`: print each job's new events every `poll` seconds until all end (at most 6 h).
fn follow_jobs(mut jobs: Vec<FollowJob>, poll: u64, as_json: bool) {
    let started = Instant::now();
    while jobs.iter().any(|j| !j.done) && started.elapsed().as_secs() <= 6 * 3600 {
        for j in jobs.iter_mut().filter(|j| !j.done) {
            let Some(v) = get(&format!("/v1/train/jobs/{}", j.id))
                .ok()
                .and_then(|t| serde_json::from_str::<JValue>(&t).ok())
            else {
                continue;
            };
            let mut out = String::new();
            for e in j.update(&v) {
                out.push_str(&e.line(as_json));
                out.push('\n');
            }
            emit(&out);
        }
        if jobs.iter().any(|j| !j.done) {
            std::thread::sleep(std::time::Duration::from_secs(poll));
        }
    }
}

/// `train --loop` (see [`COMMANDS`]): a 409 waits; other errors back off (at most 15 min).
/// Each sweep has its own `request_id` ([`start_sweep`]).
fn train_loop(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let query = train_q(args)?;
    let max: u64 = opt_num(args, "--max", 0)?;
    let pause: u64 = opt_num(args, "--pause", 60)?.max(5);
    let as_json = args.iter().any(|a| a == "--json");
    let follow = args.iter().any(|a| a == "--follow");
    let follow_poll = pause.min(5);
    let say = |line: &str| emit(&format!("{line}\n"));
    let nap = |s: u64| std::thread::sleep(std::time::Duration::from_secs(s));
    // The project's sync before each sweep, so each trains on all rows with a fresh split.
    let sync_cmd = if args.iter().any(|a| a == "--no-sync") {
        None
    } else {
        opt(args, "--sync").or_else(|| (p == META_PROJECT).then(|| "watt-meta".to_string()))
    };
    let (mut done, mut errors, mut waiting) = (0u64, 0u32, false);
    let mut pending_rid: Option<String> = None;
    // A job that never reports (lost) stops being waited for after this long.
    const MAX_WAIT_SECS: u64 = 6 * 3600;
    while max == 0 || done < max {
        if let Some(cmd) = sync_cmd.as_deref().filter(|_| !waiting) {
            match std::process::Command::new("sh").args(["-c", cmd]).output() {
                Ok(o) if o.status.success() => {
                    let out = String::from_utf8_lossy(&o.stdout);
                    if !as_json {
                        say(&format!(
                            "{p}: sync: {}",
                            out.trim().lines().last().unwrap_or("ok")
                        ));
                    }
                }
                Ok(o) => say(&format!(
                    "{p}: sync `{cmd}` failed ({}): {}; training on the previous dataset",
                    o.status,
                    redact_reason(String::from_utf8_lossy(&o.stderr).trim())
                )),
                Err(e) => say(&format!(
                    "{p}: sync `{cmd}`: {e}; training on the previous dataset"
                )),
            }
        }
        // One request_id per sweep: kept across retries until a reply arrives, so a submission
        // that reached Mission Control but whose answer was lost is replayed, not doubled.
        let rid = pending_rid.get_or_insert_with(request_id).clone();
        let reply = match start_sweep("train", p, &query, &rid) {
            Ok(r) => {
                pending_rid = None;
                r
            }
            Err(e) if e.contains(": HTTP 409") => {
                // Final for this id (lane busy, or nothing planned): the next try is a new
                // submission with a new id.
                pending_rid = None;
                if !waiting && !as_json {
                    say(&format!("{p}: a sweep is running; waiting for it to end"));
                }
                waiting = true;
                nap(pause);
                continue;
            }
            Err(e) => {
                errors += 1;
                let backoff = (pause << errors.min(6)).min(900);
                say(&format!("{p}: {} (retry in {backoff}s)", redact_reason(&e)));
                nap(backoff);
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
            follow_jobs(sweep_jobs(&v), follow_poll, as_json);
        }
        // Poll the ledger (at most every 30 s) until every job has a row ([`row_job`]).
        let started = Instant::now();
        let mut said = false;
        let rows = loop {
            let mine: Vec<watt_rl_sdk::wire::LedgerRow> = match ledger(p, &model_q(args)) {
                Ok(rows) => rows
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
            let reported = jobs
                .iter()
                .all(|j| mine.iter().any(|r| row_job(r) == Some(j.as_str())));
            if reported || started.elapsed().as_secs() > MAX_WAIT_SECS {
                break mine;
            }
            nap(pause.min(30));
        };
        done += 1;
        say(&sweep_summary(
            p,
            &model_q(args),
            done,
            &jobs,
            &rows,
            as_json,
        ));
        if max == 0 || done < max {
            if !as_json {
                say(&format!("{p}: next sweep in {pause}s"));
            }
            nap(pause);
        }
    }
    Ok(String::new())
}

/// The job a ledger row belongs to: its `job_id`, else a failed row's `run_id: "job-<id>"`.
fn row_job(r: &watt_rl_sdk::wire::LedgerRow) -> Option<&str> {
    r.job_id
        .as_deref()
        .or_else(|| r.run_id.as_deref().and_then(|id| id.strip_prefix("job-")))
}

/// One finished sweep: verdict counts per head, the champion generation, Meta vs live.
fn sweep_summary(
    p: &str,
    query: &str,
    n: u64,
    jobs: &[String],
    rows: &[watt_rl_sdk::wire::LedgerRow],
    as_json: bool,
) -> String {
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    for r in rows {
        let v = r.verdict.map_or("pending", Verdict::as_str);
        *counts.entry(v).or_default() += 1;
    }
    let gen = get(&format!("/v1/projects/{p}{query}"))
        .ok()
        .and_then(|t| serde_json::from_str::<JValue>(&t).ok())
        .and_then(|v| match v.get("generation") {
            Some(JValue::Number(x)) => Some(x.to_string()),
            Some(JValue::String(s)) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "-".into());
    let mut models: Vec<&str> = Vec::new();
    for r in rows {
        if !models.contains(&r.model.as_str()) {
            models.push(&r.model);
        }
    }
    let vs: Vec<String> = models
        .iter()
        .filter_map(|m| vs_live_line(&project_view(p, m, rows, None)))
        .collect();
    let vs = vs.join("; ");
    if as_json {
        json!({
            "project": p,
            "sweep": n,
            "jobs": jobs,
            "verdicts": counts,
            "generation": gen,
            "vs_live": vs,
        })
        .to_string()
    } else {
        let verdicts: Vec<String> = counts.iter().map(|(k, c)| format!("{c} {k}")).collect();
        let vs = if vs.is_empty() { vs } else { format!("; {vs}") };
        let (rows, verdicts) = (rows.len(), verdicts.join(", "));
        format!("{p}: sweep {n} done: {rows} rows ({verdicts}); champion gen {gen}{vs}")
    }
}

/// A fresh `request_id` per sweep attempt: 128 random bits as hex. `RandomState` is seeded
/// per process by the OS; the clock and a counter make each id in a process distinct.
fn request_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let half = |salt: u64| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(t);
        h.write_u64(n);
        h.write_u64(salt);
        h.finish()
    };
    format!("{:016x}{:016x}", half(1), half(2))
}

/// `POST /v1/projects/{p}/train{query}` with the operator key and body `{"request_id": rid}`:
/// Mission Control answers a repeated `rid` with the first submission's reply, so a timeout,
/// a transport error or a gateway 502/503/504/524 is retried with the same `rid` (3 times;
/// the POST waits `WATT_TRAIN_TIMEOUT_SECS`, default 120 s). Any 2xx (Mission Control's 202
/// included) is the sweep reply, fresh or replayed. A 409 saying "being submitted" (still
/// planning) is polled with the same `rid` (at most 15 min); any other 409 is final: the lane is
/// busy, or the plan was refused or empty.
fn start_sweep(cmd: &str, p: &str, query: &str, rid: &str) -> Result<String, String> {
    let path = format!("/v1/projects/{p}/train{query}");
    let body = json!({ "request_id": rid }).to_string();
    let timeout = std::env::var("WATT_TRAIN_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(120);
    let timeout = std::time::Duration::from_secs(timeout);
    let started = Instant::now();
    let (mut lost, mut wait) = (0u32, 1u64);
    loop {
        let in_progress = match http_req("POST", &path, Some(&body), Some(cmd), Some(timeout)) {
            Ok(reply) => return Ok(reply),
            Err(e) if e.contains(": HTTP 409") => {
                if !e.to_ascii_lowercase().contains("being submitted") {
                    return Err(format!(
                        "a sweep is already running for {p}: follow it with `watt-rl runs {p}` ({e})"
                    ));
                }
                true
            }
            Err(e) => {
                let gateway = [502, 503, 504, 524]
                    .iter()
                    .any(|c| e.contains(&format!(": HTTP {c}")));
                if (e.contains(": HTTP ") && !gateway) || lost >= 3 {
                    return Err(e);
                }
                lost += 1;
                eprintln!("{cmd}: {} (retrying request_id {rid})", redact_reason(&e));
                false
            }
        };
        if in_progress && started.elapsed().as_secs() > 900 {
            return Err(format!(
                "{cmd}: request_id {rid} still being submitted after 15 min; see `watt-rl runs {p}`"
            ));
        }
        std::thread::sleep(std::time::Duration::from_secs(wait));
        wait = (wait * 2).min(10);
    }
}

/// `train`'s reply: one row per job, the refused candidates, the follow command.
fn train_text(v: &Value, out: &mut String) {
    let header = ["job_id", "feature", "arch", "hidden", "name"];
    let jobs = arr(v, "jobs");
    // The feature comes from the job's name (`…-moe`), the planner's own tag; "top" otherwise.
    let feature = |j: &Value| {
        field(j, "name")
            .and_then(scalar)
            .and_then(|n| watt_rl_sdk::planner::Feature::of_name(&n))
            .map_or_else(|| "top".to_string(), |f| f.suffix().to_string())
    };
    let row = |j: &Value, job_id: Option<&str>| -> Vec<String> {
        header
            .iter()
            .map(|k| match (*k, job_id) {
                ("feature", _) => feature(j),
                ("job_id", Some(id)) => id.to_string(),
                _ => sv(j, k, "-"),
            })
            .collect()
    };
    // A packed job trains several candidates in one run: each is an indented row under it.
    let mut cells: Vec<Vec<String>> = Vec::with_capacity(jobs.len());
    for j in jobs {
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
            .find_map(|k| field(r, k).and_then(scalar))
            .unwrap_or_default();
        let why = field(r, "reason").map_or_else(|| compact(r), compact);
        let _ = writeln!(out, "refused {what}: {why}");
    }
    if let Some(m) = field(v, "meta_shadow") {
        let g = |k: &str| sv(m, k, "-");
        let _ = writeln!(
            out,
            "shadow (champion gen {}): heuristic picks {}, Meta picks {} (agree: {}); Meta beats heuristic: {}",
            g("champion_generation"),
            g("heuristic_pick"),
            g("meta_pick"),
            g("agree"),
            g("meta_beats_heuristic")
        );
        gate_text(m, views_of(v).1.as_ref(), out);
    }
    if let Some(f) = field(v, "follow").and_then(scalar) {
        let _ = writeln!(out, "follow: {f}");
    }
}

/// `try` (see [`COMMANDS`]): a sweep on the stored edited spec; its jobs cap at Hold.
fn try_spec(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let edits = spec_edits(args)?;
    if edits.is_empty() {
        return Err(format!("try needs an edit: {TRY_EDITS}"));
    }
    let get_spec = http_req(
        "GET",
        &format!("/v1/projects/{p}/spec"),
        None,
        Some("try"),
        None,
    )?;
    let mut spec = ProjectSpec::from_json(&get_spec).map_err(|e| format!("{p} spec: {e}"))?;
    let diff = apply_edits(&mut spec, &edits)?;
    let id = spec.version_id();
    post("/v1/rl/specs", &spec.to_json(), "try")?;
    let model = opt(args, "--model").unwrap_or_else(|| spec.model.clone());
    let reply = start_sweep(
        "try",
        p,
        &format!("?model={model}&spec={id}"),
        &request_id(),
    )?;
    let reply: JValue = serde_json::from_str(&reply).unwrap_or(JValue::String(reply));
    Ok(json!({
        "spec": id,
        "diff": diff,
        "reply": reply,
        "note": "try jobs never promote (capped at Hold); to adopt the edit, change the project code \
                 and sync",
    })
    .to_string())
}

/// `try`: the spec diff, `train`'s reply, the note.
fn try_text(v: &Value, out: &mut String) {
    let _ = writeln!(out, "spec {}:", sv(v, "spec", ""));
    for d in arr(v, "diff") {
        let _ = writeln!(out, "  {}", edit_text(d));
    }
    if let Some(r) = field(v, "reply") {
        train_text(r, out);
    }
    let _ = writeln!(out, "note: {}", sv(v, "note", ""));
}

/// One spec edit (an [`apply_edits`] diff entry): `head (kind): old -> new`.
fn edit_text(d: &Value) -> String {
    let s = |k: &str| sv(d, k, "");
    format!(
        "{} ({}): {} -> {}",
        s("head"),
        s("kind"),
        s("old"),
        s("new")
    )
}

// ------------------------------------------------------------------------------- spec edits

/// The spec-edit flags, as `try` (and the local `relabel` / `timeline` previews) take them.
const TRY_EDITS: &str = "--outcome 'name=<query>', --reward 'act=<query>', --curriculum \
                         'name=center,lo,hi', --latency-us N, --add-outcome 'name=<query>' \
                         [--quantiles 0.1,0.5,0.9], --drop-head NAME";

/// One edit of a [`ProjectSpec`] copy ([`spec_edits`] parses them, [`apply_edits`] applies).
#[derive(Debug, Clone, PartialEq)]
enum Edit {
    /// `--outcome name=<query>`: an existing outcome's query.
    Outcome(String, String),
    /// `--reward act=<query>`: an existing act's reward query.
    Reward(String, String),
    /// `--curriculum name=center,lo,hi`: an existing simulator curriculum parameter.
    Curriculum(String, [f64; 3]),
    /// `--latency-us N`: the per-event latency budget.
    Latency(u32),
    /// `--add-outcome name=<query>` (`--quantiles q1,q2,..` for a number outcome).
    AddOutcome(String, String, Vec<f64>),
    /// `--drop-head NAME`: an outcome, act or rank.
    DropHead(String),
}

#[derive(Serialize)]
struct EditDiff {
    head: String,
    kind: &'static str,
    old: Option<String>,
    new: Option<String>,
}

/// `name=value` of a flag's value, both trimmed.
fn named(flag: &str, v: &str) -> Result<(String, String), String> {
    let (name, rest) = v
        .split_once('=')
        .ok_or_else(|| format!("{flag} `{v}`: write it as name=<value>"))?;
    Ok((name.trim().to_string(), rest.trim().to_string()))
}

/// The spec edits in `args`, in order; `--quantiles` goes with the one `--add-outcome`.
fn spec_edits(args: &[String]) -> Result<Vec<Edit>, String> {
    let nums = |flag: &str, v: &str| -> Result<Vec<f64>, String> {
        v.split(',')
            .map(|x| {
                x.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|f| f.is_finite())
                    .ok_or_else(|| format!("{flag}: `{x}` is not a number"))
            })
            .collect()
    };
    let quantiles = opt(args, "--quantiles")
        .map(|q| nums("--quantiles", &q))
        .transpose()?;
    let mut edits = Vec::new();
    for w in args.windows(2) {
        let (flag, v) = (w[0].as_str(), w[1].as_str());
        edits.push(match flag {
            "--outcome" => named(flag, v).map(|(n, q)| Edit::Outcome(n, q))?,
            "--reward" => named(flag, v).map(|(n, q)| Edit::Reward(n, q))?,
            "--curriculum" => {
                let (n, r) = named(flag, v)?;
                let x = nums(flag, &r)?;
                let [center, lo, hi] = x[..] else {
                    return Err(format!("--curriculum `{v}`: write it as name=center,lo,hi"));
                };
                Edit::Curriculum(n, [center, lo, hi])
            }
            "--latency-us" => Edit::Latency(
                v.parse()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| format!("--latency-us needs a positive integer, got `{v}`"))?,
            ),
            "--add-outcome" => named(flag, v).map(|(n, q)| Edit::AddOutcome(n, q, Vec::new()))?,
            "--drop-head" => Edit::DropHead(v.trim().to_string()),
            _ => continue,
        });
    }
    if let Some(qs) = quantiles {
        let mut adds = edits
            .iter_mut()
            .filter_map(|e| match e {
                Edit::AddOutcome(_, _, q) => Some(q),
                _ => None,
            })
            .collect::<Vec<_>>();
        match adds.as_mut_slice() {
            [one] => **one = qs,
            _ => return Err("--quantiles goes with exactly one --add-outcome".into()),
        }
    }
    Ok(edits)
}

/// Apply and check `edits` in order; one [`EditDiff`] each; a no-op errors.
fn apply_edits(spec: &mut ProjectSpec, edits: &[Edit]) -> Result<Vec<EditDiff>, String> {
    use watt_rl_sdk::schema::spec::OutcomeDef;
    let p = spec.project.clone();
    let list = |names: Vec<&str>| {
        if names.is_empty() {
            "none".to_string()
        } else {
            names.join(", ")
        }
    };
    let entry =
        |head: &str, kind: &'static str, old: Option<String>, new: Option<String>| EditDiff {
            head: head.into(),
            kind,
            old,
            new,
        };
    let mut diff = Vec::new();
    for e in edits {
        match e {
            Edit::Outcome(name, q) | Edit::Reward(name, q) => {
                let act = matches!(e, Edit::Reward(..));
                // Stored in canonical form, whatever spelling the shell had.
                let query = spec
                    .events
                    .check_query(q)
                    .map_err(|m| format!("{name}: {m}"))?
                    .to_string();
                let slot = if act {
                    spec.acts
                        .iter_mut()
                        .find(|a| a.name == *name)
                        .map(|a| &mut a.reward)
                } else {
                    spec.outcomes
                        .iter_mut()
                        .find(|o| o.name == *name)
                        .map(|o| &mut o.query)
                };
                let Some(slot) = slot else {
                    let (kind, heads): (&str, Vec<&str>) = if act {
                        ("act", spec.acts.iter().map(|a| a.name.as_str()).collect())
                    } else {
                        (
                            "outcome",
                            spec.outcomes.iter().map(|o| o.name.as_str()).collect(),
                        )
                    };
                    return Err(format!(
                        "no {kind} `{name}` in {p} ({kind}s: {})",
                        list(heads)
                    ));
                };
                let old = std::mem::replace(slot, query.clone());
                if old == query {
                    return Err(format!("{name}: the query is unchanged ({query})"));
                }
                let kind = if act { "reward" } else { "outcome" };
                diff.push(entry(name, kind, Some(old), Some(query)));
            }
            Edit::Curriculum(name, [center, lo, hi]) => {
                let sim = spec
                    .simulator
                    .as_mut()
                    .ok_or_else(|| format!("--curriculum: {p} declares no simulator"))?;
                let Some(param) = sim.curriculum.iter_mut().find(|c| c.name == *name) else {
                    let names = sim.curriculum.iter().map(|c| c.name.as_str()).collect();
                    return Err(format!(
                        "no curriculum parameter `{name}` in {p} (parameters: {})",
                        list(names)
                    ));
                };
                let old = format!("{},{},{}", param.center, param.lo, param.hi);
                (param.center, param.lo, param.hi) = (*center, *lo, *hi);
                let new = format!("{center},{lo},{hi}");
                if old == new {
                    return Err(format!("{name}: the curriculum is unchanged ({new})"));
                }
                diff.push(entry(name, "curriculum", Some(old), Some(new)));
            }
            Edit::Latency(us) => {
                let old = spec.latency_us.replace(*us);
                if old == Some(*us) {
                    return Err(format!("latency_us: unchanged ({us})"));
                }
                diff.push(entry(
                    "latency_us",
                    "latency",
                    old.map(|o| o.to_string()),
                    Some(us.to_string()),
                ));
            }
            Edit::AddOutcome(name, q, quantiles) => {
                let query = spec
                    .events
                    .check_query(q)
                    .map_err(|m| format!("{name}: {m}"))?
                    .to_string();
                if spec.head_names().contains(&name.as_str()) {
                    return Err(format!(
                        "`{name}` is already a head of {p}; edit it with --outcome"
                    ));
                }
                spec.outcomes.push(OutcomeDef {
                    name: name.clone(),
                    query: query.clone(),
                    quantiles: quantiles.clone(),
                    live: None,
                    scope: None,
                });
                let new = if quantiles.is_empty() {
                    query
                } else {
                    let qs: Vec<String> = quantiles.iter().map(f64::to_string).collect();
                    format!("{query} quantiles {}", qs.join(","))
                };
                diff.push(entry(name, "add_outcome", None, Some(new)));
            }
            Edit::DropHead(name) => {
                let old = if let Some(i) = spec.outcomes.iter().position(|o| o.name == *name) {
                    spec.outcomes.remove(i).query
                } else if let Some(i) = spec.acts.iter().position(|a| a.name == *name) {
                    spec.acts.remove(i).reward
                } else if let Some(i) = spec.ranks.iter().position(|r| r.name == *name) {
                    spec.ranks.remove(i).relevance
                } else {
                    return Err(format!(
                        "no head `{name}` in {p} (heads: {})",
                        list(spec.head_names())
                    ));
                };
                diff.push(entry(name, "drop_head", Some(old), None));
            }
        }
    }
    spec.validate().map_err(|e| e.to_string())?;
    Ok(diff)
}

// ------------------------------------------------------------------------------- plan, elo, live

/// `plan` (see [`COMMANDS`]): Mission Control's body as is, checked with `parse_plan`.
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
    Ok(body.to_string())
}

/// `elo` (see [`COMMANDS`]); without the route (404) the chain comes from [`fetch_view`].
fn elo(args: &[String]) -> Result<String, String> {
    use watt_rl_sdk::wire::EloHistory;
    let p = pos(args, 0)?;
    match get(&format!("/v1/projects/{p}/elo{}", model_q(args))) {
        Ok(body) => {
            EloHistory::from_json(&body).map_err(|e| format!("elo: {e}"))?;
            Ok(body.trim().to_string())
        }
        Err(e) if e.contains(": HTTP 404") => {
            let view = fetch_view(p, opt(args, "--model").as_deref())
                .ok_or_else(|| format!("{p}: no Elo history and no ledger rows yet"))?;
            if !args.iter().any(|a| a == "--json") {
                eprintln!("note: Mission Control has no /elo route; computed from the ledger");
            }
            Ok(view.history.to_json())
        }
        Err(e) => Err(e),
    }
}

// ------------------------------------------------------------------------------- audit

/// `audit` (see [`COMMANDS`]): from Mission Control (`--job`) or an `eval.json` (`--eval`).
fn audit(args: &[String]) -> Result<String, String> {
    #[derive(Serialize)]
    struct AuditRow {
        event_ref: String,
        entity: u64,
        ts_ms: i64,
        label: f64,
        score: f64,
        confidence: f64,
    }
    #[derive(Serialize)]
    struct AuditHead {
        head: String,
        total: usize,
        rows: Vec<AuditRow>,
    }
    #[derive(Serialize)]
    struct AuditOut {
        job_id: String,
        heads: Vec<AuditHead>,
    }
    let top: usize = opt_num(args, "--top", 20)?;
    let outcome = opt(args, "--outcome");
    // `audit <project> <job>` / `audit <job>` (as `compare` takes runs) or `--job <id>`.
    let job = opt(args, "--job").or_else(|| positional(args).last().map(|s| (*s).to_string()));
    let body = if let Some(job) = job.filter(|_| opt(args, "--eval").is_none()) {
        // `runs` shows run ids as `job-<id>`.
        let job = job.strip_prefix("job-").unwrap_or(&job);
        // A packed job's candidate: a run id `<run>#<candidate>` or `--candidate NAME`.
        let mapped;
        let (job, cand) = match job.split_once('#') {
            Some((j, c)) => {
                mapped = positional(args)
                    .first()
                    .filter(|p| **p != job)
                    .and_then(|p| ledger(p, "").ok())
                    .and_then(|rows| {
                        rows.into_iter()
                            .find(|r| r.run_id.as_deref() == Some(job))
                            .and_then(|r| r.job_id)
                    });
                (mapped.as_deref().unwrap_or(j), Some(c.to_string()))
            }
            None => (job, opt(args, "--candidate")),
        };
        let q = cand
            .as_deref()
            .map_or_else(String::new, |c| format!("?candidate={c}"));
        get(&format!("/v1/train/jobs/{job}/disagreements{q}")).map_err(|e| {
            if e.contains(": HTTP 404") {
                format!(
                    "job {job}{}: no disagreements artifact (jobs before 2026-12-04 predate it; \
                     a packed job's are per candidate: pass its run id `<job>#<candidate>` or \
                     --candidate NAME, see watt-rl runs <project>)",
                    cand.as_deref()
                        .map_or_else(String::new, |c| format!(" candidate {c}"))
                )
            } else {
                e
            }
        })?
    } else {
        let path = opt(args, "--eval").ok_or("--job <id> or --eval <eval.json> is required")?;
        let eval = JobEval::from_json(
            &std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?,
        )
        .map_err(|e| format!("{path}: {e}"))?;
        eval.disagreements
            .as_ref()
            .ok_or_else(|| {
                format!(
                    "job {}: eval.json has no disagreements artifact",
                    eval.job_id
                )
            })?
            .to_json()
    };
    // A packed candidate's artifact may come back as its reference: fetch it from R2.
    let body = match watt_rl_sdk::wire::ArtifactRef::from_json(&body) {
        Ok(art) => {
            let store = watt_client::ContentStore::new(watt_client::R2Config::from_env()?);
            String::from_utf8(store.get_bytes(&art)?)
                .map_err(|_| "disagreements artifact is not UTF-8")?
        }
        Err(_) => body,
    };
    let doc = JobDisagreements::from_json(&body).map_err(|e| format!("disagreements: {e}"))?;
    let heads = doc
        .heads
        .into_iter()
        .filter(|h| outcome.as_ref().is_none_or(|o| *o == h.head))
        .map(|h| {
            let total = h.rows.len();
            let h = top_disagreements(&h.head, h.rows, top);
            AuditHead {
                head: h.head,
                total,
                rows: h
                    .rows
                    .into_iter()
                    .map(|r| AuditRow {
                        event_ref: r.event_ref,
                        entity: r.entity,
                        ts_ms: r.ts_ms,
                        label: r.label,
                        score: r.score,
                        confidence: r.confidence,
                    })
                    .collect(),
            }
        })
        .collect();
    Ok(to_json(&AuditOut {
        job_id: doc.job_id,
        heads,
    }))
}

// ------------------------------------------------------------------------------- local tape

fn load_spec(args: &[String]) -> Result<ProjectSpec, String> {
    let spec_path = opt(args, "--spec").ok_or("--spec <spec.json> is required")?;
    checked_spec(&std::fs::read_to_string(&spec_path).map_err(|e| format!("{spec_path}: {e}"))?)
}

/// One tape record, decoded.
#[derive(Clone, Default)]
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
    /// Every record in tape order.
    recs: Vec<Rec>,
    /// Record indices per tenant, in stream order.
    entities: BTreeMap<u32, Vec<usize>>,
    end_ms: i64,
    /// The tape's time span.
    span: i64,
    /// [`apply_edits`]'s diff of the spec edits applied.
    edits: Vec<EditDiff>,
}

fn load(args: &[String]) -> Result<Tape, String> {
    let mut spec = load_spec(args)?;
    let edits = apply_edits(&mut spec, &spec_edits(args)?)?;
    let spec = spec.compile().map_err(|e| e.to_string())?;
    let dir = opt(args, "--tape").ok_or("--tape <dir> is required")?;
    let mut recs: Vec<Rec> = Vec::new();
    each_record(&dir, spec.spec.events.obs_dim as usize, |r| {
        recs.push(r.clone());
        Ok(true)
    })?;
    let mut entities: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, r) in recs.iter().enumerate() {
        entities.entry(r.tenant).or_default().push(i);
    }
    let start_ms = recs.iter().map(|r| r.ts).min().unwrap_or(i64::MAX);
    let end_ms = recs.iter().map(|r| r.ts).max().unwrap_or(i64::MIN);
    let span = end_ms.saturating_sub(start_ms).max(0);
    Ok(Tape {
        spec,
        recs,
        entities,
        end_ms,
        span,
        edits,
    })
}

/// The `.wt02` shards of the tape in `dir`, in name order.
fn tape_files(dir: &str) -> Result<Vec<std::path::PathBuf>, String> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{dir}: {e}"))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "wt02"))
        .collect();
    files.sort();
    Ok(files)
}

/// Call `f` on every record of the tape in `dir`, one shard in memory at a time; `false` stops.
fn each_record(
    dir: &str,
    obs_dim: usize,
    mut f: impl FnMut(&Rec) -> Result<bool, String>,
) -> Result<(), String> {
    let files = tape_files(dir)?;
    let mut r = Rec {
        features: vec![0.0; obs_dim],
        ..Rec::default()
    };
    for path in &files {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut shard = Wt02ShardReader::new(&bytes).map_err(|e| e.to_string())?;
        while let Some(raw) = shard.next_raw() {
            let rec = TapeRecordRef::decode(raw.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            r.features.fill(0.0);
            rec.copy_features_into(&mut r.features);
            r.tenant = rec.tenant_id;
            r.group = rec.group_id();
            r.global = rec.is_global();
            r.kind = rec.stream_id;
            r.ts = rec.ts_ms;
            if !f(&r)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn slot<'a>(schema: &'a EventSchema, r: &'a Rec) -> SlotEvent<'a> {
    SlotEvent {
        schema,
        kind: r.kind,
        ts_ms: r.ts,
        features: &r.features,
    }
}

fn slots<'a>(t: &'a Tape, idx: &[usize]) -> Vec<SlotEvent<'a>> {
    idx.iter()
        .map(|&i| slot(&t.spec.spec.events, &t.recs[i]))
        .collect()
}

/// The tape as [`CompiledSpec::tape_labels`] reads it.
fn tape_events(t: &Tape) -> Vec<TapeEvent<'_>> {
    t.recs
        .iter()
        .map(|r| TapeEvent {
            tenant: r.tenant,
            group: r.group,
            global: r.global,
            event: slot(&t.spec.spec.events, r),
        })
        .collect()
}

/// Head `k`'s label of event `i` as JSON: a number, or an act's choice(s) and reward.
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
    #[derive(Serialize)]
    struct EntityCount {
        entity: u32,
        events: usize,
    }
    #[derive(Serialize)]
    struct TimelineRow<'a> {
        ts_ms: i64,
        ts: String,
        kind: &'a str,
        #[serde(flatten)]
        heads: BTreeMap<&'a str, JValue>,
    }
    #[derive(Serialize)]
    struct EditedTimeline<'a> {
        edits: &'a [EditDiff],
        events: Vec<TimelineRow<'a>>,
    }
    let t = load(args)?;
    if args.iter().any(|a| a == "--list") {
        let rows: Vec<EntityCount> = t
            .entities
            .iter()
            .map(|(&entity, evs)| EntityCount {
                entity,
                events: evs.len(),
            })
            .collect();
        return Ok(to_json(&rows));
    }
    let raw = positional(args)
        .first()
        .copied()
        .ok_or("timeline needs an <entity> id or --list (watt-rl timeline --help)")?;
    let tenant = entity_tenant(raw).ok_or_else(|| {
        format!("entity must be the numeric entity id, not `{raw}` (watt-rl timeline --list)")
    })?;
    let evs = t.entities.get(&tenant).ok_or("no events for that entity")?;
    let sl = slots(&t, evs);
    let labels = t.spec.labels(&sl, t.end_ms);
    let names = t.spec.spec.head_names();
    let rows: Vec<TimelineRow<'_>> = sl
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let heads = names
                .iter()
                .zip(&labels)
                .enumerate()
                .map(|(k, (&h, l))| (h, label_value(&t.spec.spec, k, l, i)))
                .collect();
            TimelineRow {
                ts_ms: e.ts_ms,
                ts: iso(e.ts_ms),
                kind: e.kind(),
                heads,
            }
        })
        .collect();
    Ok(if t.edits.is_empty() {
        to_json(&rows)
    } else {
        to_json(&EditedTimeline {
            edits: &t.edits,
            events: rows,
        })
    })
}

/// `relabel` (see [`COMMANDS`]): every head's labels as `watt-train` builds them.
fn relabel(args: &[String]) -> Result<String, String> {
    #[derive(Serialize)]
    struct RelabelHead<'a> {
        head: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        scope: Option<&'static str>,
        #[serde(rename = "type")]
        ty: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        positives: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mean: Option<JValue>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mean_reward: Option<JValue>,
        #[serde(skip_serializing_if = "Option::is_none")]
        choices: Option<BTreeMap<&'a str, usize>>,
        labelled: usize,
        coverage: JValue,
        #[serde(skip_serializing_if = "Option::is_none")]
        warning: Option<String>,
    }
    #[derive(Serialize)]
    struct RelabelOut<'a> {
        #[serde(skip_serializing_if = "Vec::is_empty")]
        edits: Vec<EditDiff>,
        spec_version: String,
        events: usize,
        tape_end_ms: i64,
        heads: Vec<RelabelHead<'a>>,
    }
    let t = load(args)?;
    let tape = tape_events(&t);
    let labels = t.spec.tape_labels(&tape, t.end_ms);
    let spec = &t.spec.spec;
    let types = t.spec.outcome_types();
    let n = tape.len();
    let mut heads = Vec::new();
    for (i, (&name, l)) in spec.head_names().iter().zip(&labels).enumerate() {
        let scope = spec
            .outcomes
            .get(i)
            .and_then(|o| o.scope)
            .map(|sc| sc.as_str());
        let (_, pos) = l.counts();
        let is_bool = types.get(i) == Some(&ValueType::Bool);
        let mean_of = |s: f64, k: usize| jnum6(if k == 0 { f64::NAN } else { s / k as f64 });
        let (mut positives, mut mean, mut mean_reward, mut choices) = (None, None, None, None);
        let (ty, labelled) = match l {
            HeadLabels::Outcome(v) => {
                let vals: Vec<f64> = v.iter().flatten().map(|&x| f64::from(x)).collect();
                if is_bool {
                    positives = Some(pos);
                    mean = Some(jnum6(pos as f64 / vals.len().max(1) as f64));
                    ("bool", vals.len())
                } else {
                    mean = Some(mean_of(vals.iter().sum(), vals.len()));
                    ("number", vals.len())
                }
            }
            HeadLabels::Rank(v) => ("rank", v.iter().flatten().count()),
            HeadLabels::Act(v) => {
                let act = &spec.acts[i - spec.outcomes.len()];
                let mut counts = vec![0usize; act.choices.len()];
                for a in v.iter().flatten() {
                    if let Some(c) = counts.get_mut(usize::from(a.choice)) {
                        *c += 1;
                    }
                }
                let r: Vec<f64> = v.iter().flatten().map(|a| f64::from(a.reward)).collect();
                mean_reward = Some(mean_of(r.iter().sum(), r.len()));
                choices = Some(
                    act.choices
                        .iter()
                        .zip(counts)
                        .map(|(c, k)| (c.as_str(), k))
                        .collect(),
                );
                ("act", r.len())
            }
            HeadLabels::FactoredAct(v) => {
                let r: Vec<f64> = v.iter().flatten().map(|a| f64::from(a.reward)).collect();
                mean_reward = Some(mean_of(r.iter().sum(), r.len()));
                ("factored_act", r.len())
            }
        };
        let q = spec
            .outcomes
            .get(i)
            .and_then(|o| Query::parse(&o.query).ok());
        heads.push(RelabelHead {
            head: name,
            scope,
            ty,
            positives,
            mean,
            mean_reward,
            choices,
            labelled,
            coverage: jnum6(labelled as f64 / n.max(1) as f64),
            warning: label_warning(q.as_ref(), labelled, is_bool.then_some(pos), t.span),
        });
    }
    Ok(to_json(&RelabelOut {
        edits: t.edits,
        spec_version: spec.version_id(),
        events: n,
        tape_end_ms: t.end_ms,
        heads,
    }))
}

// ------------------------------------------------------------------------------- champion

enum ChampionSpec {
    /// Fetched the champion's exact training spec by `spec_version`.
    Found(Box<ProjectSpec>, String),
    /// No live promoted ledger row or the row has no `spec_version` (legacy).
    Unknown(String),
}

/// `champion pull` (see [`COMMANDS`]): champion and its spec ([`champion_spec`]) into `DIR`.
fn champion_pull(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let current = remote_spec(p, args)?;
    let model = opt(args, "--model").unwrap_or_else(|| current.model.clone());
    let prefix = format!("{p}-{model}").to_ascii_lowercase();
    let dir = opt(args, "--out").unwrap_or_else(|| format!("champions/{prefix}"));
    let store = watt_client::ChampionStore::open(&dir).map_err(|e| format!("{dir}: {e}"))?;
    let path = store.champion_path();
    let tr = transport("champion pull")?;
    let root = tr.root_label();
    let watcher = watt_client::ChampionWatcher::from_transport(tr, &prefix, store);
    let via = format!("{root}/{prefix}");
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
    // If `spec_version` is set and cannot be fetched, fail loudly instead of silently writing
    // the current spec into `spec.json`.
    let (spec, spec_version, warning) = match champion_spec(p, &current.model, m.generation)? {
        ChampionSpec::Found(s, v) => (*s, Some(v), None),
        ChampionSpec::Unknown(w) => {
            let w = format!("{w}; wrote the project's current spec instead");
            if !args.iter().any(|a| a == "--json") {
                eprintln!("warning: {w}");
            }
            (current.clone(), None, Some(w))
        }
    };
    let spec_path = std::path::Path::new(&dir).join("spec.json");
    std::fs::write(&spec_path, spec.to_json())
        .map_err(|e| format!("{}: {e}", spec_path.display()))?;
    // The self-describing checkpoint must load and serve the current tape layout.
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let loads = watt_rl_sdk::mind::Mind::new(&current, &bytes, 1).map(|_| ());
    let mut out = json!({
        "project": p,
        "model": spec.model,
        "generation": m.generation,
        "sha256": m.sha256,
        "bytes": bytes.len(),
        "path": path.display().to_string(),
        "spec": spec_path.display().to_string(),
        "spec_version": spec_version,
        "dir": dir,
        "source": m.source,
        "from": m.blob_key.as_ref().map_or_else(
            || format!("{via}/{}", m.artifact_key),
            |b| format!("{root}/{b}"),
        ),
        "published": iso(i64::try_from(m.published_at_ms).unwrap_or(0)),
        "lockbox_score": jnum6(m.lockbox_score),
        "downloaded": downloaded,
        "loads": loads.is_ok(),
    });
    if let Some(obj) = out.as_object_mut() {
        if let Err(e) = loads {
            obj.insert("load_error".into(), json!(e.to_string()));
        }
        if let Some(w) = warning {
            obj.insert("warning".into(), json!(w));
        }
    }
    Ok(out.to_string())
}

/// The spec (and id) of the champion of `generation`, from its live promoted ledger row.
/// Returns `Ok(Unknown(..))` only when there is no live promoted row or it has no `spec_version`;
/// when `spec_version` is set, failure to fetch or parse it is a hard `Err`.
fn champion_spec(p: &str, model: &str, generation: u64) -> Result<ChampionSpec, String> {
    let rows = ledger(p, &format!("?model={model}"))?;
    let mut live = watt_rl_sdk::wire::incumbents(p, model, &rows);
    live.sort_by_key(|r| {
        (
            r.generation != Some(generation),
            std::cmp::Reverse((r.generation, r.experiment_seq)),
        )
    });
    let Some(row) = live.first() else {
        return Ok(ChampionSpec::Unknown(format!(
            "{p}/{model}: no live promoted ledger row"
        )));
    };
    let Some(v) = live
        .iter()
        .filter(|r| r.generation == row.generation)
        .find_map(|r| r.spec_version.clone())
    else {
        return Ok(ChampionSpec::Unknown(format!(
            "the champion's ledger row (generation {}) has no spec_version",
            row.generation.unwrap_or(0)
        )));
    };
    let text = get(&format!("/v1/projects/{p}/spec?version={v}"))
        .map_err(|e| format!("spec version {v}: {e}"))?;
    let spec = ProjectSpec::from_json(&text).map_err(|e| format!("spec version {v}: {e}"))?;
    Ok(ChampionSpec::Found(Box::new(spec), v))
}

/// Action heads of a spec's acts (each factor's for a factored act), in spec order.
fn act_sizes(spec: &ProjectSpec) -> Vec<i32> {
    let lists = spec.acts.iter().flat_map(|a| {
        if a.factors.is_empty() {
            vec![a.choices.as_slice()]
        } else {
            a.factors.iter().map(|f| f.choices.as_slice()).collect()
        }
    });
    lists
        .map(|c| i32::try_from(c.len()).unwrap_or(i32::MAX))
        .collect()
}

/// A numeric entity id (`customer=7` reads as `7`) as its tenant.
fn entity_tenant(raw: &str) -> Option<u32> {
    let id = raw.rsplit('=').next().unwrap_or(raw).parse().ok();
    id.map(watt_rl_sdk::mind::tenant_id)
}

// ------------------------------------------------------------------------------- cartridge

/// Set in the child `cartridge check` runs the probe in.
const CHECK_CHILD: &str = "WATT_RL_CHECK_CHILD";

/// The env var a cartridge reads the resolved spec's path from (`cartridge::sim_spec`).
const SIM_SPEC: &str = "WATT_SIM_SPEC";

/// `path` made absolute (the cartridge may run from another directory).
fn sim_spec_path(path: &str) -> std::path::PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.into())
}

#[derive(Serialize)]
struct CheckRow {
    check: String,
    ok: bool,
    detail: String,
}

#[derive(Serialize)]
struct ResolvedOut<'a> {
    library: &'a str,
    version: &'a str,
    triple: &'a str,
    sha256: &'a str,
    prefix: &'a str,
    path: String,
    downloaded: bool,
}

/// `cartridge check`: the probe ([`check_child`]) runs in a child, so a crash is a failing row.
fn cartridge_check(args: &[String]) -> Result<String, String> {
    #[derive(Serialize)]
    struct CartridgeCheckOut<'a> {
        cartridge: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        resolved: Option<ResolvedOut<'a>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        obs_width: Option<u32>,
        pass: bool,
        checks: Vec<CheckRow>,
    }
    let (args, resolved) = check_args(args)?;
    let args = args.as_slice();
    let lib = pos(args, 0)?;
    let exe = std::env::current_exe().map_err(|e| format!("watt-rl: {e}"))?;
    let o = std::process::Command::new(exe)
        .args(["cartridge", "check"])
        .args(args.iter().filter(|a| *a != "--json"))
        .arg("--json")
        .env(CHECK_CHILD, "1")
        .envs(opt(args, "--spec").map(|p| (SIM_SPEC, sim_spec_path(&p))))
        .output()
        .map_err(|e| format!("cartridge check: {e}"))?;
    let (mut rows, mut done, mut pass) = (Vec::new(), false, true);
    if let Some(r) = &resolved {
        rows.push(CheckRow {
            check: "resolve".into(),
            ok: true,
            detail: format!(
                "{} {} for {} (sha256 {}, {}), prefix {}",
                r.library,
                r.version,
                r.triple,
                &r.sha256[..12.min(r.sha256.len())],
                if r.downloaded { "downloaded" } else { "cached" },
                r.prefix
            ),
        });
    }
    let (mut last, mut obs_width) = ("load".to_string(), None::<u32>);
    for line in String::from_utf8_lossy(&o.stdout).lines() {
        let Ok(v) = serde_json::from_str::<JValue>(line) else {
            continue;
        };
        if let Some(e) = v.get("error").and_then(JValue::as_str) {
            return Err(e.to_string());
        }
        if v.get("done").is_some() {
            done = true;
            continue;
        }
        if let Some(n) = v.get("obs_width").and_then(JValue::as_u64) {
            obs_width = u32::try_from(n).ok();
            continue;
        }
        let ok = v.get("ok").and_then(JValue::as_bool).unwrap_or(false);
        pass &= ok;
        last = v
            .get("check")
            .and_then(JValue::as_str)
            .unwrap_or_default()
            .to_string();
        rows.push(CheckRow {
            check: last.clone(),
            ok,
            detail: v
                .get("detail")
                .and_then(JValue::as_str)
                .unwrap_or_default()
                .to_string(),
        });
    }
    if !done {
        let err = String::from_utf8_lossy(&o.stderr);
        // A Rust panic: `thread .. panicked at <file>:<line>:` then the message.
        let mut lines = err.lines().skip_while(|l| !l.contains("panicked at"));
        let why = match (lines.next(), lines.next()) {
            (Some(at), Some(msg)) => format!("{msg} ({})", at.trim()),
            _ => err
                .lines()
                .last()
                .map_or_else(|| format!("{}", o.status), str::to_string),
        };
        rows.push(CheckRow {
            check: "aborted".into(),
            ok: false,
            detail: format!("the cartridge aborted the process after `{last}`: {why}"),
        });
        pass = false;
    }
    Ok(to_json(&CartridgeCheckOut {
        cartridge: lib,
        resolved: resolved.as_ref().map(|r| ResolvedOut {
            library: &r.library,
            version: &r.version,
            triple: &r.triple,
            sha256: &r.sha256,
            prefix: &r.prefix,
            path: r.path.display().to_string(),
            downloaded: r.downloaded,
        }),
        obs_width,
        pass,
        checks: rows,
    }))
}

/// `--spec <file>`, else `<p>`'s spec from Mission Control, saved in the cache.
fn spec_for_resolve(args: &[String]) -> Result<(ProjectSpec, String), String> {
    if let Some(path) = opt(args, "--spec") {
        return Ok((load_spec(args)?, path));
    }
    let p = pos(args, 0).map_err(|_| {
        "name a project (`<project> [--model M]`), --spec <spec.json>, or a built library"
            .to_string()
    })?;
    let spec = remote_spec(p, args)?;
    let dir = watt_client::cartridge::cache_dir().join("specs");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(format!("{p}-{}.json", spec.model).to_ascii_lowercase());
    std::fs::write(&path, spec.to_json()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((spec, path.display().to_string()))
}

/// The spec's simulator library for this host, from R2 or Watt's presigned reads.
fn resolve_cartridge(spec: &ProjectSpec) -> Result<watt_client::cartridge::Resolved, String> {
    use watt_client::cartridge::{cache_dir, resolve_with};
    if spec.simulator.is_none() {
        return Err("the spec declares no simulator (.simulator(\"<library>:<prefix>\"))".into());
    }
    let cache = cache_dir();
    let tr = transport("resolving the simulator by name")?;
    let is_presigned = matches!(tr, WattTransport::Presigned(_));
    resolve_with(spec, &tr, &cache).map_err(|e| {
        if is_presigned {
            format!(
                "{e} (read through Watt's presigned reads; with R2 credentials set, WATT_R2_*, it \
                 reads R2 directly)"
            )
        } else {
            e
        }
    })
}

/// The probe's args: `<lib>` as is; else the resolved library, plus `--spec`/`--prefix`.
fn check_args(
    args: &[String],
) -> Result<(Vec<String>, Option<watt_client::cartridge::Resolved>), String> {
    let at = positional_at(args).first().copied();
    // A built library file rather than a project.
    let lib = |a: &str| {
        a.contains('/')
            || [std::env::consts::DLL_SUFFIX, ".so", ".dylib"]
                .iter()
                .any(|x| a.ends_with(x))
            || std::path::Path::new(a).is_file()
    };
    if at.is_some_and(|i| lib(&args[i])) {
        return Ok((args.to_vec(), None));
    }
    let (spec, spec_path) = spec_for_resolve(args)?;
    let r = resolve_cartridge(&spec)?;
    let mut out = vec![r.path.display().to_string()];
    let rest = args.iter().enumerate().filter(|(i, _)| Some(*i) != at);
    out.extend(rest.map(|(_, a)| a.clone()));
    if opt(args, "--spec").is_none() {
        out.extend(["--spec".into(), spec_path]);
    }
    if opt(args, "--prefix").is_none() {
        out.extend(["--prefix".into(), r.prefix.clone()]);
    }
    Ok((out, Some(r)))
}

/// `cartridge publish` (see [`COMMANDS`]); each `--spec` records its prefix's obs width
/// ([`publish_obs_dims`]).
fn cartridge_publish(args: &[String]) -> Result<String, String> {
    let path = pos(args, 0)?;
    let name = opt(args, "--name").ok_or(
        "--name <library> is required (the `<library>` of .simulator(\"<library>:<prefix>\"))",
    )?;
    let triple = opt(args, "--triple").unwrap_or_else(watt_client::cartridge::host_triple);
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let version = opt(args, "--version");
    let obs_dims = publish_obs_dims(args, path, &name, &triple)?;
    let publish = |src: &dyn watt_client::cartridge::CartridgeSource| {
        watt_client::cartridge::publish(src, &bytes, &name, version.as_deref(), &triple, &obs_dims)
    };
    let (p, upload) = match transport("cartridge publish")? {
        WattTransport::Direct(store) => (publish(&store)?, "r2"),
        WattTransport::Presigned(cfg) => (
            publish(&watt_client::cartridge::PresignedUploads::new(&cfg, &name))?,
            "presigned",
        ),
    };
    let triples: Vec<&String> = p.manifest.artifacts.keys().collect();
    Ok(json!({
        "library": name,
        "version": p.manifest.version,
        "triple": p.triple,
        "key": p.artifact.key,
        "sha256": p.artifact.sha256,
        "bytes": p.artifact.bytes,
        "manifest": watt_client::cartridge::manifest_key(&name),
        "triples": triples,
        "dropped": p.dropped,
        "upload": upload,
        "obs_dims": p.manifest.obs_dims,
    })
    .to_string())
}

/// Each `--spec <spec.json>` (one per prefix the library exports): its simulator must name
/// `<name>:<prefix>`; the build at `lib` is loaded with that spec as `cartridge check` does and
/// the observation width it writes is recorded for the prefix. Measured on this host's triple
/// only (the width is assumed not to vary by triple).
fn publish_obs_dims(
    args: &[String],
    lib: &str,
    name: &str,
    triple: &str,
) -> Result<BTreeMap<String, u32>, String> {
    let mut dims = BTreeMap::new();
    let specs = args.windows(2).filter(|w| w[0] == "--spec").map(|w| &w[1]);
    for path in specs {
        let host = watt_client::cartridge::host_triple();
        if triple != host {
            return Err(format!(
                "--spec measures the build on this host ({host}), not {triple}: publish the {host} \
                 build with --spec; other triples of the same version keep its obs_dims"
            ));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let spec = ProjectSpec::from_json(&text).map_err(|e| format!("{path}: {e}"))?;
        let sim = spec.simulator.as_ref().ok_or_else(|| {
            format!("{path}: the spec declares no simulator (.simulator(\"<library>:<prefix>\"))")
        })?;
        let (library, prefix) = watt_client::cartridge::parse_simulator(&sim.name)?;
        if library != name {
            return Err(format!(
                "{path}: its simulator `{}` names library `{library}`, not --name {name}",
                sim.name
            ));
        }
        let check = [lib, "--spec", path, "--prefix", &prefix, "--json"].map(String::from);
        let out = cartridge_check(&check)?;
        let width = serde_json::from_str::<JValue>(&out)
            .ok()
            .and_then(|v| v.get("obs_width")?.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                format!("{path}: prefix {prefix} wrote no observation (cartridge check: {out})")
            })?;
        if dims.insert(prefix.clone(), width).is_some() {
            return Err(format!("two --spec files name prefix {prefix}"));
        }
    }
    Ok(dims)
}

/// Every live path names a number field; a head without one is "not gated vs live".
fn gate_baselines(spec: &ProjectSpec) -> (bool, String) {
    use watt_rl_sdk::schema::spec::FieldType;
    let has_number = |f: &str| {
        spec.events
            .fields
            .iter()
            .any(|x| x.name == f && x.ty == FieldType::Number)
    };
    let (mut gated, mut ungated, mut missing) = (Vec::new(), Vec::new(), Vec::new());
    for o in &spec.outcomes {
        match o.live.as_deref() {
            None => ungated.push(o.name.as_str()),
            Some(f) if has_number(f) => gated.push(format!("{} -> {f}", o.name)),
            Some(f) => missing.push(format!("{} -> {f}", o.name)),
        }
    }
    if !missing.is_empty() {
        return (
            false,
            format!(
                "live path without a baseline (no number field of that name): {}",
                missing.join(", ")
            ),
        );
    }
    if !ungated.is_empty() {
        gated.push(format!("not gated vs live: {}", ungated.join(", ")));
    }
    let detail = if gated.is_empty() {
        "no outcome heads".into()
    } else {
        gated.join("; ")
    };
    (true, detail)
}

/// The probe: one JSON row per check on stdout as soon as it is decided, then `{"done":true}`.
fn check_child(args: &[String]) -> Result<String, String> {
    let lib = pos(args, 0)?.to_string();
    let prefix = opt(args, "--prefix").unwrap_or_else(|| "watt_env".into());
    let row = |c: &str, ok: bool, d: &str| {
        emit(&format!(
            "{}\n",
            to_json(&CheckRow {
                check: c.into(),
                ok,
                detail: d.into(),
            })
        ));
    };
    let mut plan = watt_client::sim::CheckPlan {
        steps: opt_num(args, "--steps", 200)?,
        seed: opt_num(args, "--seed", 0)?,
        ..Default::default()
    };
    if opt(args, "--spec").is_some() {
        let spec = load_spec(args)?;
        plan.act_sizes = act_sizes(&spec);
        plan.obs_dim = Some(spec.events.obs_dim as usize);
        let (ok, detail) = gate_baselines(&spec);
        row("gate baselines", ok, &detail);
        // Advisory (never fails the check): label fields the model would read as inputs.
        let warn = spec.target_warnings();
        let detail = if warn.is_empty() {
            "every logged label field is target-only".to_string()
        } else {
            format!("warning: {}", warn.join("; "))
        };
        row("target fields", true, &detail);
        match spec.simulator.as_ref().map(|s| s.curriculum.first()) {
            None => row(
                "simulator",
                false,
                "the spec declares no simulator (.simulator(..))",
            ),
            Some(None) => row("simulator", true, "no curriculum: param0 0"),
            Some(Some(p)) => {
                let (l, warning) = levels(p);
                match &warning {
                    Some(w) => row("curriculum", false, w),
                    None => row("curriculum", true, &format!("`{}`: param0 {l:?}", p.name)),
                }
                plan.levels = l;
            }
        }
    }
    if let Some(sizes) = opt(args, "--act-sizes") {
        plan.act_sizes = sizes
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
    match cabi::Lib::open(&lib, &prefix) {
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
            let width = watt_client::sim::check(
                |seed, p0| cart.create(seed, p0, obs, heads),
                &plan,
                |c| row(&c.name, c.ok, &c.detail),
            );
            emit(&format!("{}\n", json!({ "obs_width": width })));
        }
    }
    Ok(json!({ "done": true }).to_string())
}

/// `cartridge check` text: one row per check, then PASS or FAIL.
fn check_text(v: &Value, out: &mut String) {
    let s = |x: &Value, k: &str| sv(x, k, "");
    let cells: Vec<Vec<String>> = arr(v, "checks")
        .iter()
        .map(|r| {
            let ok = matches!(field(r, "ok"), Some(Value::Bool(true)));
            vec![
                s(r, "check"),
                if ok { "pass" } else { "FAIL" }.into(),
                s(r, "detail"),
            ]
        })
        .collect();
    let _ = writeln!(out, "cartridge {}", s(v, "cartridge"));
    grid(&["check", "result", "detail"], &cells, 0, out);
    let pass = matches!(field(v, "pass"), Some(Value::Bool(true)));
    out.push_str(if pass { "PASS\n" } else { "FAIL\n" });
}

/// The parameter's `lo`, `center`, `hi` as `i32` `param0`s; a warning when rounding merges them.
fn levels(p: &watt_rl_sdk::schema::spec::ParamPrior) -> (Vec<i32>, Option<String>) {
    let vals = [p.lo, p.center, p.hi];
    let mut levels: Vec<i32> = vals.iter().map(|v| v.round() as i32).collect();
    levels.dedup();
    let distinct = 1 + usize::from(p.lo < p.center) + usize::from(p.center < p.hi);
    let warning = (levels.len() < distinct).then(|| {
        format!(
            "curriculum `{}` (lo {}, center {}, hi {}) rounds to param0 {levels:?}: the cartridge \
             gets an i32, so scale the parameter to distinct integers (e.g. per mille)",
            p.name, p.lo, p.center, p.hi
        )
    });
    (levels, warning)
}

/// The `watt-train ppo-cabi` cartridge ABI, loaded with `dlopen`:
/// `create(seed: u64, param0: i32) -> *env`, `free(env)`, `reset(env, obs)`,
/// `step(env, actions, obs, reward, done)` (auto-resets on done).
mod cabi {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    use watt_rl_sdk::env::MultiActionEnv;
    use watt_rl_sdk::rng::Rng;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }
    const RTLD_NOW: c_int = 2;
    /// Extra observation room past the declared width: a cartridge writing a wider obs than
    /// declared must not write out of bounds.
    const OBS_SLACK: usize = 4096;
    /// Action entries passed per step (zeros past the declared heads): a cartridge reading
    /// more heads than declared must not read out of bounds.
    const MAX_HEADS: usize = 256;

    type CreateFn = unsafe extern "C" fn(u64, i32) -> *mut c_void;
    type FreeFn = unsafe extern "C" fn(*mut c_void);
    type ResetFn = unsafe extern "C" fn(*mut c_void, *mut f32);
    type StepFn = unsafe extern "C" fn(*mut c_void, *const i32, *mut f32, *mut f32, *mut u8);

    /// A loaded cartridge library: its four entry points (never unloaded).
    #[derive(Clone)]
    pub struct Lib {
        create: CreateFn,
        free: FreeFn,
        reset: ResetFn,
        step: StepFn,
        name: String,
    }

    /// One env instance of a [`Lib`].
    pub struct Cartridge {
        env: *mut c_void,
        lib: Lib,
        obs_dim: usize,
        heads: usize,
        actions: Vec<i32>,
    }

    // SAFETY: the env handle is owned by this value and only used through `&mut self`.
    unsafe impl Send for Cartridge {}

    fn last_error() -> String {
        // SAFETY: dlerror returns NULL or a valid C string owned by the loader.
        unsafe {
            let e = dlerror();
            if e.is_null() {
                "unknown dlopen error".into()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        }
    }

    impl Lib {
        /// `dlopen` the library and resolve `{prefix}_create/_free/_reset/_step` (every
        /// missing one is named).
        pub fn open(lib: &str, prefix: &str) -> Result<Self, String> {
            let c = |s: &str| CString::new(s).map_err(|_| format!("`{s}` contains NUL"));
            let path = c(lib)?;
            // SAFETY: a project's own cartridge, as `watt-train ppo-cabi` loads it; the documented ABI.
            unsafe {
                let h = dlopen(path.as_ptr(), RTLD_NOW);
                if h.is_null() {
                    return Err(format!("{lib}: {}", last_error()));
                }
                let mut syms = [std::ptr::null_mut::<c_void>(); 4];
                let mut missing = Vec::new();
                for (p, name) in syms.iter_mut().zip(["create", "free", "reset", "step"]) {
                    let full = c(&format!("{prefix}_{name}"))?;
                    *p = dlsym(h, full.as_ptr());
                    if p.is_null() {
                        missing.push(format!("{prefix}_{name}"));
                    }
                }
                if !missing.is_empty() {
                    return Err(format!(
                        "{lib}: missing symbol {} (export_cabi_env! exports watt_env_*; \
                         other prefixes need --prefix)",
                        missing.join(", ")
                    ));
                }
                Ok(Self {
                    create: std::mem::transmute::<*mut c_void, CreateFn>(syms[0]),
                    free: std::mem::transmute::<*mut c_void, FreeFn>(syms[1]),
                    reset: std::mem::transmute::<*mut c_void, ResetFn>(syms[2]),
                    step: std::mem::transmute::<*mut c_void, StepFn>(syms[3]),
                    name: lib.to_string(),
                })
            }
        }

        /// A new env (`create(seed, param0)`) observing `obs_dim` values over `heads` heads.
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
        fn drop(&mut self) {
            // SAFETY: `env` came from `create` and is freed once.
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
            // SAFETY: as in `reset`; `self.actions` holds `MAX_HEADS` entries.
            unsafe {
                (self.lib.step)(
                    self.env,
                    self.actions.as_ptr(),
                    obs.as_mut_ptr(),
                    &mut reward,
                    &mut done,
                );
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
