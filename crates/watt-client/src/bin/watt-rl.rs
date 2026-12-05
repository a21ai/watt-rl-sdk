//! `watt-rl`: the researcher CLI. A thin client: it reads the project's declared spec and its
//! tape (local shards or Watt) and calls Watt APIs. Training, evaluation and promotion only
//! happen in Watt jobs; nothing here trains or promotes.
//!
//! The commands are [`COMMANDS`] (`watt-rl --help`; docs/QUICKSTART.md section 7 is its output).
//! Every command prints a human-readable summary, or JSON with `--json` (errors too:
//! `{"error":"..."}` on stdout only, non-zero exit).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use watt_client::WattConfig;
use watt_rl_sdk::schema::json::{self, Value};
use watt_rl_sdk::schema::outcome::{label_warning, EventAccess, Query, ValueType};
use watt_rl_sdk::schema::score::{CompiledSpec, HeadLabels, SlotEvent, TapeEvent};
use watt_rl_sdk::schema::spec::{
    top_disagreements, FieldType, JobDisagreements, JobEval, ProjectSpec,
};
use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};
use watt_rl_sdk::wire::{
    classify_failure, parse_ledger_rows, redact_reason, RollbackRequest, Verdict,
};

/// `(command, usage, what it does)`: `watt-rl <command> --help` prints one, `watt-rl --help` all.
const COMMANDS: &[(&str, &str, &str)] = &[
    ("init", "<project> [--dir D] [--sdk-path P | --sdk-rev R]", "scaffold a new project: events, one outcome, a sample, a label test"),
    ("data", "--tape <dir> --spec <spec.json>", "events, entities, days, dupes, per-kind counts, schema hash"),
    ("timeline", "--tape <dir> --spec <spec.json> <entity> | --list [--outcome 'name=<query>'] [--reward 'act=<query>']", "one entity's events with every head's label; --list: entity ids and event counts; --outcome/--reward: label under that edit of the spec (as try, locally)"),
    ("outcome", "try --tape <dir> --spec <spec.json> '<query>'", "label coverage and mean of an outcome query"),
    ("relabel", "--tape <dir> --spec <spec.json> [--strict] [--outcome 'name=<query>'] [--reward 'act=<query>']", "label counts per head under the current spec (no training); --strict: exit non-zero on any warning; --outcome/--reward: under that edit of the spec (as try, locally)"),
    ("tape filter", "--tape <dir> --spec <spec.json> --out <dir> [--dedupe] [--where '<pattern>'] [--kind A,B] [--drop-entity ID,..] [--since T] [--until T] [--sample N | --fraction F] [--seed S (0)]", "write a cleaned copy of a tape (same shards, plus spec.json): drop exact duplicates, keep records matching a pattern (Kind.where(amount>4)), drop entities, keep [since, until) (ms or YYYY-MM-DD[THH:MM:SSZ]), keep N or a fraction F of entities (seeded); counts kept and dropped per step"),
    ("tape map", "--tape <dir> --spec <spec.json> --out <dir> [--clamp f=lo,hi] [--winsorize f=p_lo,p_hi] [--scale f=factor[,offset]] [--log f] [--symlog f] [--fill f=value] [--rename-kind Old=New] [--merge-kinds A,B=Target] [--derive 'f=<expr>']", "write a copy of a tape with values rewritten, ops in command-line order (f: field or Kind.field): clamp, winsorize at percentiles, scale, ln(max(x,1e-9)), symlog of the decoded value, fill missing, rename or merge kinds, derive a declared field from the same event's fields (+ - * / min max abs log); re-encoded as the derive does; touched and changed per op"),
    ("export", "--tape <dir> --spec <spec.json> [--sample N (10) | --all] [--format json|jsonl|csv] [--out FILE]", "N evenly spaced records (--all: every record, streamed), fields decoded, with feature_names for the slot; jsonl: one record per line, csv: one column per field and slot"),
    ("cartridge new", "<name> [--dir D] [--sdk-path P | --sdk-rev R]", "scaffold a simulator cartridge crate (cdylib, export_cabi_env!, unit tests); you write the env's dynamics"),
    ("cartridge publish", "<lib-path> --name <library> [--version V] [--triple T (this host: <os>-<arch>)]", "upload a built cartridge for one target triple (R2 credentials: WATT_R2_* / ~/.config/watt/r2.env): content-addressed blob plus cartridges/<library>/manifest.json {name, version, artifacts: {triple: ref}}; a new --version drops the other triples' older builds. Specs name it as .simulator(\"<library>:<prefix>\")"),
    ("cartridge check", "<lib> | <project> [--model M] | --spec <spec.json> [--prefix P (watt_env; resolved: the spec's)] [--obs-dim D] [--act-sizes 3,2] [--param0 P] [--steps N (200)] [--seed S (0)]", "load a cartridge (a built <lib>, or the spec's simulator `<library>:<prefix>` resolved by name: its published build for this host, sha256-verified, cached in ~/.cache/watt/cartridges; <project>: the spec from Mission Control): the four symbols, obs width and NaNs per curriculum level, each act's largest choice, determinism per seed; a pass/fail table (exit 1 on a fail)"),
    ("cartridge sim", "(same as sim)", "an alias for sim"),
    ("sim", "<project> [--model M] | --spec <spec.json> [--cartridge <lib> (default: the spec's simulator, resolved by name as cartridge check does)] [--episodes N (100)] [--max-steps S (10000)] [--seed S (0)] [--prefix P (watt_env)] [--obs-dim D (spec)] [--param0 P]", "run the simulator cartridge per curriculum level (param0 = the first parameter's lo, center, hi rounded to i32); reward stats"),
    ("predict", "--tape <dir> --spec <spec.json> --champion <file|dir> [--champion-spec <spec.json>] [--entity ID] [--limit N (100; 0 = all)] [--summary]", "replay the tape through the champion: every head's output per event next to its label (--spec: the tape's, defaults to <dir>/spec.json; the champion reads it by field name with --champion-spec, default <dir>/spec.json); --summary: per-head AUC / neg-MAE / act_value / NDCG"),
    ("champion pull", "<project> [--model M] [--out DIR (champions/<project>-<model>)]", "download and sha256-verify the current champion into DIR with the spec it trained on (its ledger row's spec_version; the current spec, with a warning, when unknown), for bench and predict --champion DIR (read-only)"),
    ("bench", "--spec <spec.json> --champion <file|dir> [--champion-spec <spec.json>] | --random [--tape <dir>] [--events N (10000)]", "Mind latency p50/p99 vs the spec's budget (--random: a synthetic champion of the spec's shape)"),
    ("audit", "[<project>] <job|run> | --job <id> [--candidate NAME] | --eval <eval.json> [--top K (20)] [--outcome NAME]", "a job's top lockbox disagreements, worst first (the job or a packed candidate's run id `<job>#<c>` positionally, as compare takes runs, or --job)"),
    ("runs", "<project> [--model M]", "ledger rows, with each row's reason (why a job failed, a bootstrap, ...)"),
    ("compare", "<project> <run_a> <run_b> [--model M]", "per-capability score deltas of two runs (run or job ids), and which is better"),
    ("status", "<project> [--model M]", "the project view from Mission Control (text: a summary; --json: all of it), with the A/B readout: Meta - heuristic on the primary head over the last 20 packed jobs with both choosers (paired per job, 95% t-interval; current spec only)"),
    ("plan", "<project> [--model M]", "the planner's ranked candidate jobs (what train would submit): feature, arch, size, p_beat, expected Elo gain, GPU minutes, score"),
    ("elo", "<project> [--model M]", "the chain-linked Elo history: project and per-capability Elo per generation, lockbox upgrades and other annotations"),
    ("live", "<project> [--model M]", "the latest live observation: serving generation, runtime, drift, capability modes, metrics, checks"),
    ("try", "<project> [--model M] [--outcome 'name=<query>'] [--reward 'act=<query>'] [--curriculum 'name=center,lo,hi'] [--latency-us N] [--add-outcome 'name=<query>' [--quantiles 0.1,0.5,0.9]] [--drop-head NAME]", "train on an edited copy of the project's spec (operator rights; edits combine, each checked as the spec build does); its jobs never promote, follow with runs"),
    ("train", "<project> [--model M] [--candidates N] [--follow [--pause S (5)]] [--loop [--max N] [--pause S (60)] [--sync CMD | --no-sync]]", "start a training sweep (operator rights; the one way training starts); prints job ids, follow with runs. --follow: stream each job live (node, each stage with +seconds since submit, eval lines, final status; --json: one object per event) until every job ends. --loop: sweep after sweep with no one in the loop (waits out a running sweep, one summary line per finished sweep, backs off on errors; Ctrl-C or --max N stops); before each sweep it runs the project's sync (--sync CMD; default `watt-meta` for watt-meta) so every sweep trains on all rows so far with a fresh split"),
    ("planner", "<project> [--model M] [--set meta|heuristic --reason TEXT] [--candidates N]", "which planner ranks the model's sweeps, the gate (Meta vs heuristic per head) and the A/B readout (as status); --set flips it (operator rights; logged, reversible). Flip to meta only when train's meta_shadow says Meta beats the heuristic"),
    ("rollback", "<project> <generation> --model M --reason TEXT", "point the champion back to a generation (operator rights; ledgered)"),
    ("spec push", "<spec.json> [--platform P (linux-x86_64)] [--force]", "store a project spec in Watt (operator rights): the next sync of a host that syncs the spec as data (watt::sync_rows_with_stored_spec) uses it, no host build. Refused when the deployed trainer's capability stamp (GET /v1/train/capabilities) can't parse it, unless --force; no stamp: pushed unchecked, with a note"),
    ("spec check", "<spec.json> [--platform P (linux-x86_64)]", "whether the deployed trainer (its capability stamp, GET /v1/train/capabilities) parses the spec: its build and every spec key, wire path and query op it lacks; no push"),
    ("spec build", "<project-crate-dir> [--out FILE] [--push]", "the project file's spec (cargo run -q --manifest-path <dir>/Cargo.toml -- --print-spec), validated; printed, written to FILE, or pushed as spec push"),
    ("version", "", "this binary's git sha and build date (also --version)"),
    ("self-update", "", "point the shared `watt-rl` at the newest build in ~/.area21/bin/watt-rl-releases"),
];

/// `watt-rl --help` (every command) or `watt-rl <command> --help` (one).
fn help(cmd: Option<&str>) -> String {
    let mut out = String::new();
    // `cartridge --help` prints every `cartridge ..` entry.
    let of = |c: &str| c.split(' ').next().unwrap_or(c).to_string();
    for (name, usage, what) in COMMANDS.iter().filter(|c| cmd.is_none_or(|n| n == of(c.0))) {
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
                emit(&format!("{{\"error\":{}}}\n", js(&e)));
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

/// Every command returns its result as JSON; [`render`] turns it into text without `--json`.
fn run(args: &[String]) -> Result<String, String> {
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("init") => init(rest),
        Some("data") => data(rest),
        Some("timeline") => timeline(rest),
        Some("outcome") if rest.first().map(String::as_str) == Some("try") => {
            outcome_try(&rest[1..])
        }
        Some("relabel") => relabel(rest),
        Some("tape") => match rest.first().map(String::as_str) {
            Some("filter") => tape_filter(&rest[1..]),
            Some("map") => tape_map(&rest[1..]),
            _ => Err("usage: watt-rl tape filter|map ...; watt-rl tape --help".into()),
        },
        Some("export") if rest.iter().any(|a| a == "--all" || a == "--format") => {
            export_stream(rest)
        }
        Some("export") => export(rest),
        Some("predict") => predict(rest),
        Some("champion") if rest.first().map(String::as_str) == Some("pull") => {
            champion_pull(&rest[1..])
        }
        Some("sim") => sim(rest),
        Some("cartridge") => match rest.first().map(String::as_str) {
            Some("new") => cartridge_new(&rest[1..]),
            Some("check") if std::env::var_os(CHECK_CHILD).is_some() => check_child(&rest[1..]),
            Some("check") => cartridge_check(&rest[1..]),
            Some("publish") => cartridge_publish(&rest[1..]),
            Some("sim") => sim(&rest[1..]),
            _ => Err(
                "usage: watt-rl cartridge new|check|publish|sim ...; watt-rl cartridge --help"
                    .into(),
            ),
        },
        Some("bench") => bench(rest),
        Some("audit") => audit(rest),
        Some("runs") => runs(rest),
        Some("compare") => compare(rest),
        Some("status") => status(rest),
        Some("plan") => plan(rest),
        Some("elo") => elo(rest),
        Some("live") => live(rest),
        Some("try") => try_spec(rest),
        Some("train") => train(rest),
        Some("rollback") => rollback(rest),
        Some("spec") => match rest.first().map(String::as_str) {
            Some(sub @ ("push" | "check")) => {
                let path = pos(&rest[1..], 0)?;
                let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                if sub == "push" {
                    spec_push(&text, &rest[1..])
                } else {
                    spec_check(&text, &rest[1..])
                }
            }
            Some("build") => spec_build(&rest[1..]),
            _ => Err(
                "usage: watt-rl spec push|check <spec.json> | spec build <project-crate-dir>"
                    .into(),
            ),
        },
        Some("planner") => planner(rest),
        Some("--version" | "version") => Ok(version()),
        Some("self-update") => self_update(),
        _ => Err(USAGE.to_string()),
    }
}

/// `init <project> [--dir D] [--sdk-path P | --sdk-rev R]`: scaffold a project; the files
/// written and the commands to run next.
fn init(args: &[String]) -> Result<String, String> {
    let name = pos(args, 0)?;
    let dir = opt(args, "--dir").unwrap_or_else(|| name.to_string());
    let sdk = sdk_source(args)?;
    let files = watt_client::init::scaffold(name, std::path::Path::new(&dir), &sdk)?;
    let next = [
        format!("cd {dir}"),
        "cargo test".to_string(),
        "cargo run -- --local data/events.json tape".to_string(),
        "watt-rl relabel --tape tape --spec tape/spec.json".to_string(),
        format!(
            "cargo run   # sync: key in ~/.config/watt/{name}.key, R2 in ~/.config/watt/r2.env"
        ),
    ];
    Ok(scaffolded(name, &dir, &sdk, &files, &next))
}

/// `cartridge new <name> [--dir D] [--sdk-path P | --sdk-rev R]`: scaffold a cartridge crate;
/// the files written and the commands to run next.
fn cartridge_new(args: &[String]) -> Result<String, String> {
    let name = pos(args, 0)?;
    let dir = opt(args, "--dir").unwrap_or_else(|| name.to_string());
    let sdk = sdk_source(args)?;
    let files = watt_client::init::scaffold_cartridge(name, std::path::Path::new(&dir), &sdk)?;
    let lib = watt_client::init::cartridge_lib(name);
    let next = [
        format!("cd {dir}"),
        "cargo test".to_string(),
        "cargo build --release".to_string(),
        format!("watt-rl cartridge check {lib} [--spec <project>/tape/spec.json]"),
        format!("watt-rl cartridge sim --spec <project>/tape/spec.json --cartridge {lib}"),
    ];
    Ok(scaffolded(name, &dir, &sdk, &files, &next))
}

/// `init` / `cartridge new`'s reply.
fn scaffolded(
    name: &str,
    dir: &str,
    sdk: &watt_client::init::SdkSource,
    files: &[&str],
    next: &[String],
) -> String {
    let list = |xs: &mut dyn Iterator<Item = &str>| xs.map(js).collect::<Vec<_>>().join(",");
    format!(
        "{{\"project\":{},\"dir\":{},\"watt\":{},\"files\":[{}],\"next\":[{}]}}",
        js(name),
        js(dir),
        js(&sdk.dep()),
        list(&mut files.iter().copied()),
        list(&mut next.iter().map(String::as_str)),
    )
}

/// `--sdk-path P` (a checkout's `crates/watt`) or `--sdk-rev R`, else this version's release.
fn sdk_source(args: &[String]) -> Result<watt_client::init::SdkSource, String> {
    use watt_client::init::SdkSource;
    Ok(match (opt(args, "--sdk-path"), opt(args, "--sdk-rev")) {
        (Some(_), Some(_)) => return Err("give --sdk-path or --sdk-rev, not both".into()),
        (Some(p), None) => {
            let abs = std::fs::canonicalize(&p).map_err(|e| format!("--sdk-path {p}: {e}"))?;
            if !abs.join("Cargo.toml").is_file() {
                return Err(format!(
                    "--sdk-path {p}: no Cargo.toml (point it at crates/watt)"
                ));
            }
            SdkSource::Path(abs.display().to_string())
        }
        (None, Some(r)) => SdkSource::Rev(r),
        (None, None) => SdkSource::release(),
    })
}

fn init_text(v: &Value, out: &mut String) {
    let str_of = |k: &str| field(v, k).and_then(scalar).unwrap_or_default();
    let items = |k: &str| match field(v, k) {
        Some(Value::Arr(a)) => a.iter().filter_map(scalar).collect(),
        _ => Vec::new(),
    };
    let _ = writeln!(
        out,
        "created {} in {} (watt: {})",
        str_of("project"),
        str_of("dir"),
        str_of("watt")
    );
    for f in items("files") {
        let _ = writeln!(out, "  {f}");
    }
    out.push_str("next:\n");
    for c in items("next") {
        let _ = writeln!(out, "  {c}");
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

fn positional(args: &[String]) -> Vec<&str> {
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
        } else if a.starts_with("--") {
            skip = !matches!(
                a.as_str(),
                "--json"
                    | "--list"
                    | "--random"
                    | "--strict"
                    | "--loop"
                    | "--no-sync"
                    | "--push"
                    | "--force"
            );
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
    json::push_str(&mut out, s);
    out
}

/// A JSON number to 6 significant digits (tape values are f32 through `symlog`: `12`, not
/// `11.999999`; integer parts are never rounded), `null` when not finite.
fn num(v: f64) -> String {
    sig(v, 6)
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

/// Text form of a command's JSON result: `runs` as a ledger table, everything else through the
/// generic renderer (objects as `key: value`, arrays of objects as tables).
fn render(cmd: &str, out: &str) -> String {
    let Ok(v) = json::parse(out) else {
        return format!("{out}\n");
    };
    let mut s = String::new();
    if cmd == "init" || (cmd == "cartridge" && field(&v, "files").is_some()) {
        init_text(&v, &mut s);
        return s;
    }
    if cmd == "cartridge" && field(&v, "checks").is_some() {
        check_text(&v, &mut s);
        return s;
    }
    if cmd == "runs" {
        if let Ok(rows) = parse_ledger_rows(out) {
            runs_table(&rows, &mut s);
            return s;
        }
    }
    match cmd {
        "planner" => {
            gate_text(&v, &live_names_of(&v), &v, &mut s);
            ab_text(&v, &mut s);
            return s;
        }
        // `spec build`: the spec itself, so `> spec.json` works without --json.
        "spec" if field(&v, "schema").is_some() => return format!("{out}\n"),
        "spec" if field(&v, "stamped").is_some() => {
            trainer_text(&v, false, &mut s);
            return s;
        }
        "spec" => {
            let g = |k: &str| field(&v, k).and_then(scalar).unwrap_or_default();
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
            return s;
        }
        "train" => {
            train_text(&v, &mut s);
            return s;
        }
        "try" => {
            try_text(&v, &mut s);
            return s;
        }
        "audit" => {
            audit_text(&v, &mut s);
            return s;
        }
        "plan" => {
            plan_text(out, &mut s);
            return s;
        }
        "elo" => {
            elo_text(out, &mut s);
            return s;
        }
        "live" => {
            live_text(out, &mut s);
            return s;
        }
        _ => {}
    }
    if let (true, Some(Value::Arr(edits)), Value::Obj(rest)) = (
        matches!(cmd, "relabel" | "timeline"),
        field(&v, "edits"),
        &v,
    ) {
        s.push_str(&edits_line(edits));
        let rest: Vec<_> = rest.iter().filter(|(k, _)| k != "edits").cloned().collect();
        // An edited timeline is `{"edits","events"}`: the events as the plain timeline's table.
        let body = match rest.as_slice() {
            [(k, events)] if k == "events" && cmd == "timeline" => events.clone(),
            _ => Value::Obj(rest),
        };
        text(&body, 0, &mut s);
        return s;
    }
    if cmd == "status" {
        if let Some(Value::Arr(caps)) = field(&v, "capabilities") {
            status_text(&v, caps, &mut s);
            return s;
        }
    }
    text(&v, 0, &mut s);
    s
}

/// The project whose heads the planner gate compares: the Meta model's (`watt-meta`).
const META_PROJECT: &str = "watt-meta";

/// Each head's live path by name (head, name): the spec's `OutcomeDef.live` (the baseline's
/// identity, e.g. `heuristic_p_beats`), else the latest of `rows` for that capability carrying
/// a `live_baseline_name`.
fn live_names(
    spec: Option<&ProjectSpec>,
    rows: &[watt_rl_sdk::wire::LedgerRow],
) -> Vec<(String, String)> {
    let mut names: Vec<(String, String)> = spec
        .into_iter()
        .flat_map(|s| &s.outcomes)
        .filter_map(|o| Some((o.name.clone(), o.live.clone()?)))
        .collect();
    let mut latest: Vec<&watt_rl_sdk::wire::LedgerRow> = rows
        .iter()
        .filter(|r| r.live_baseline_name.is_some())
        .collect();
    latest.sort_by_key(|r| std::cmp::Reverse(r.ts_ms));
    for r in latest {
        if let (false, Some(n)) = (
            names.iter().any(|(h, _)| *h == r.capability),
            &r.live_baseline_name,
        ) {
            names.push((r.capability.clone(), n.clone()));
        }
    }
    names
}

/// [`live_names`] of project `p` from Mission Control: its current spec, and its ledger only
/// when the spec does not name every head's live path. Empty when neither loads.
fn fetch_live_names(p: &str) -> Vec<(String, String)> {
    let spec = get(&format!("/v1/projects/{p}/spec"))
        .ok()
        .and_then(|t| ProjectSpec::from_json(&t).ok());
    let complete = spec
        .as_ref()
        .is_some_and(|s| s.outcomes.iter().all(|o| o.live.is_some()));
    let rows = if complete {
        Vec::new()
    } else {
        get(&format!("/v1/projects/{p}/experiments"))
            .ok()
            .and_then(|t| parse_ledger_rows(&t).ok())
            .unwrap_or_default()
    };
    live_names(spec.as_ref(), &rows)
}

/// `"live_names":{head: name, ..}` for a reply (rendered by [`gate_text`]).
fn live_names_json(names: &[(String, String)]) -> String {
    let items: Vec<String> = names
        .iter()
        .map(|(h, n)| format!("{}:{}", js(h), js(n)))
        .collect();
    format!("\"live_names\":{{{}}}", items.join(","))
}

/// `"gate_rows":{"seq/head": {"spec": v, "live": name}}, "current_spec": v` for project `p`: the
/// spec version and live-baseline name of every judged row, so [`gate_text`] labels each gate
/// entry by its own row and flags rows judged under an older spec.
fn gate_ctx_json(p: &str) -> String {
    let current = get(&format!("/v1/projects/{p}/spec"))
        .ok()
        .and_then(|t| ProjectSpec::from_json(&t).ok())
        .map(|s| s.version_id());
    let rows = get(&format!("/v1/projects/{p}/experiments"))
        .ok()
        .and_then(|t| parse_ledger_rows(&t).ok())
        .unwrap_or_default();
    // One entry per seq/head (a seq has a row per candidate); keys must be unique.
    let mut seen = std::collections::BTreeSet::new();
    let items: Vec<String> = rows
        .iter()
        .filter_map(|r| {
            let key = format!("{}/{}", r.experiment_seq?, r.capability);
            seen.insert(key.clone()).then(|| {
                format!(
                    "{}:{{\"spec\":{},\"live\":{},\"power\":{}}}",
                    js(&key),
                    js(r.spec_version.as_deref().unwrap_or("")),
                    js(r.live_baseline_name.as_deref().unwrap_or("heuristic")),
                    row_power(r).map_or_else(|| "null".into(), |w| js(&w))
                )
            })
        })
        .collect();
    format!(
        "\"gate_rows\":{{{}}},\"current_spec\":{}",
        items.join(","),
        js(current.as_deref().unwrap_or(""))
    )
}

/// A judged row's low-power note ([`watt_rl_sdk::schema::score::low_power`]), when its
/// lockbox is too thin to trust a win or a loss.
fn row_power(r: &watt_rl_sdk::wire::LedgerRow) -> Option<String> {
    watt_rl_sdk::schema::score::low_power(
        r.metric.as_deref()?,
        r.score?,
        r.rows?,
        r.positives,
        r.off_mode,
    )
}

/// The first 8 characters of a spec version id.
fn short(v: &str) -> &str {
    v.get(..8).unwrap_or(v)
}

/// A reply's `live_names` ([`live_names_json`]).
fn live_names_of(v: &Value) -> Vec<(String, String)> {
    match field(v, "live_names") {
        Some(Value::Obj(f)) => f
            .iter()
            .filter_map(|(h, n)| Some((h.clone(), scalar(n)?)))
            .collect(),
        _ => Vec::new(),
    }
}

/// The live path's name for `head` in `names`, else `fallback`.
fn live_name<'a>(names: &'a [(String, String)], head: &str, fallback: &'a str) -> &'a str {
    names
        .iter()
        .find(|(h, _)| h == head)
        .map_or(fallback, |(_, n)| n.as_str())
}

/// A JSON object reply with `extra` fields appended (`body` itself when it is not an object
/// or there are none).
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

/// One line for a [`TrainerCheck`] reply (`pushed`: of a `spec push`): the deployed trainer
/// parses the spec, lacks parts of it, or there is no stamp to check against.
fn trainer_text(v: &Value, pushed: bool, out: &mut String) {
    let g = |k: &str| field(v, k).and_then(scalar).unwrap_or_default();
    if g("stamped") != "true" {
        let what = if pushed {
            "pushed unchecked"
        } else {
            "not checked"
        };
        let _ = writeln!(out, "note: {}: {what}", g("note"));
        return;
    }
    let missing: Vec<String> = match field(v, "unsupported") {
        Some(Value::Arr(a)) => a.iter().filter_map(scalar).collect(),
        _ => Vec::new(),
    };
    if missing.is_empty() {
        let _ = writeln!(
            out,
            "the deployed trainer ({}, build {}) parses this spec",
            g("platform"),
            g("build")
        );
    } else {
        let _ = writeln!(
            out,
            "the deployed trainer ({}, build {}) cannot parse this spec: it lacks {}",
            g("platform"),
            g("build"),
            missing.join(", ")
        );
    }
}

/// How many of the latest jobs with both choosers the A/B readout ([`ab_readout`]) pairs.
const AB_JOBS: usize = 20;

/// Meta vs the heuristic inside packed jobs ([`watt_rl_sdk::wire::LedgerRow::chooser`]): per
/// job, the mean `head` lockbox score of Meta's candidates minus the heuristic's, over the
/// last `last` jobs (by latest row) whose rows carry both choosers and a score; the mean of
/// those paired differences and its 95% t-interval (`lo`/`hi` NaN with one job).
#[derive(Debug, Clone, PartialEq)]
struct AbReadout {
    head: String,
    delta: f64,
    lo: f64,
    hi: f64,
    jobs: usize,
}

impl AbReadout {
    fn to_json(&self) -> String {
        let n = |x: f64| sig(x, 6);
        format!(
            "\"ab\":{{\"head\":{},\"delta\":{},\"lo\":{},\"hi\":{},\"jobs\":{}}}",
            js(&self.head),
            n(self.delta),
            n(self.lo),
            n(self.hi),
            self.jobs
        )
    }
}

/// [`AbReadout`] of `rows` on `head` (rows of other heads, kinds, or without a finite score or
/// a `meta`/`heuristic` chooser are skipped; a job is its `job_id`, else its
/// `experiment_seq`). `None` without a job carrying both choosers.
fn ab_readout(rows: &[watt_rl_sdk::wire::LedgerRow], head: &str, last: usize) -> Option<AbReadout> {
    use watt_rl_sdk::wire::LedgerKind;
    // (job, latest ts, [meta sum, n], [heuristic sum, n]).
    let mut jobs: Vec<(String, i64, [f64; 2], [f64; 2])> = Vec::new();
    for r in rows {
        if r.kind != LedgerKind::Experiment || r.capability != head {
            continue;
        }
        let Some(score) = r.score.filter(|x| x.is_finite()) else {
            continue;
        };
        let meta = match r.chooser.as_deref() {
            Some("meta") => true,
            Some("heuristic") => false,
            _ => continue,
        };
        let Some(job) = r
            .job_id
            .clone()
            .or_else(|| r.experiment_seq.map(|q| format!("seq:{q}")))
        else {
            continue;
        };
        let i = jobs.iter().position(|j| j.0 == job).unwrap_or_else(|| {
            jobs.push((job, r.ts_ms, [0.0; 2], [0.0; 2]));
            jobs.len() - 1
        });
        let j = &mut jobs[i];
        j.1 = j.1.max(r.ts_ms);
        let side = if meta { &mut j.2 } else { &mut j.3 };
        side[0] += score;
        side[1] += 1.0;
    }
    jobs.retain(|j| j.2[1] > 0.0 && j.3[1] > 0.0);
    jobs.sort_by_key(|j| std::cmp::Reverse(j.1));
    jobs.truncate(last);
    let diffs: Vec<f64> = jobs
        .iter()
        .map(|j| j.2[0] / j.2[1] - j.3[0] / j.3[1])
        .collect();
    let n = diffs.len();
    if n == 0 {
        return None;
    }
    let nf = n as f64;
    let delta = diffs.iter().sum::<f64>() / nf;
    let (lo, hi) = if n < 2 {
        (f64::NAN, f64::NAN)
    } else {
        let var = diffs.iter().map(|d| (d - delta).powi(2)).sum::<f64>() / (nf - 1.0);
        let half = t95(n - 1) * (var / nf).sqrt();
        (delta - half, delta + half)
    };
    Some(AbReadout {
        head: head.to_string(),
        delta,
        lo,
        hi,
        jobs: n,
    })
}

/// The two-sided 95% Student-t critical value for `df` degrees of freedom (exact table to 30,
/// then the normal value plus its first-order correction).
fn t95(df: usize) -> f64 {
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
        2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042,
    ];
    match df {
        0 => f64::NAN,
        1..=30 => T[df - 1],
        _ => 1.96 + 2.4 / df as f64,
    }
}

/// The A/B line of a reply carrying `ab` ([`AbReadout::to_json`]).
fn ab_text(v: &Value, out: &mut String) {
    let Some(ab) = field(v, "ab") else { return };
    let g = |k: &str| field(ab, k).and_then(scalar).unwrap_or_else(|| "-".into());
    let f = |k: &str, plus: bool| {
        g(k).parse::<f64>().map_or_else(
            |_| "-".into(),
            |x| {
                if plus {
                    format!("{x:+.3}")
                } else {
                    format!("{x:.3}")
                }
            },
        )
    };
    let _ = writeln!(
        out,
        "A/B (last {} jobs with both choosers): Meta \u{2212} heuristic on {} = {} (95% CI [{}, {}], n={})",
        g("jobs"),
        g("head"),
        f("delta", true),
        f("lo", false),
        f("hi", false),
        g("jobs")
    );
}

/// `"ab":{..}` ([`ab_readout`]) of `rows` (a ledger already filtered to the current spec) on
/// `spec`'s primary head (the first outcome), of `--model` when given; `None` without a spec,
/// a ledger or a paired job.
fn ab_of(
    rows: Option<&[watt_rl_sdk::wire::LedgerRow]>,
    spec: Option<&ProjectSpec>,
    args: &[String],
) -> Option<String> {
    let head = &spec?.outcomes.first()?.name;
    let model = opt(args, "--model");
    let mine: Vec<watt_rl_sdk::wire::LedgerRow> = rows?
        .iter()
        .filter(|r| model.as_deref().is_none_or(|m| r.model == m))
        .cloned()
        .collect();
    ab_readout(&mine, head, AB_JOBS).map(|a| a.to_json())
}

/// [`ab_of`] of project `p`, fetching its spec and ledger (rows of the current spec only).
fn ab_json(p: &str, args: &[String]) -> Option<String> {
    let spec =
        ProjectSpec::from_json(&get(&format!("/v1/projects/{p}/spec{}", model_q(args))).ok()?)
            .ok()?;
    let current = spec.version_id();
    let mut rows = parse_ledger_rows(&get(&format!("/v1/projects/{p}/experiments")).ok()?).ok()?;
    rows.retain(|r| r.spec_version.as_deref() == Some(current.as_str()));
    ab_of(Some(&rows), Some(&spec), args)
}

/// `GET /v1/projects/{p}`, plus `vs_live`: [`vs_live_lines`] over its ledger, when any (a
/// ledger that fails to load just leaves it out), and the planner gate with its heads' live
/// names (`live_names`, [`META_PROJECT`]'s).
fn status(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    // The model's own view (`--model`; a project with several models answers its first).
    let v = get(&format!("/v1/projects/{p}{}", model_q(args)))?;
    // Only rows judged under the current spec (older specs' rows are history).
    let spec = get(&format!("/v1/projects/{p}/spec"))
        .ok()
        .and_then(|t| ProjectSpec::from_json(&t).ok());
    let current = spec.as_ref().map(ProjectSpec::version_id);
    let rows = get(&format!("/v1/projects/{p}/experiments"))
        .ok()
        .and_then(|t| parse_ledger_rows(&t).ok())
        .map(|mut rows| {
            if let Some(v) = &current {
                rows.retain(|r| r.spec_version.as_deref() == Some(v.as_str()));
            }
            rows
        });
    let lines = rows
        .as_ref()
        .map(|rows| vs_live_lines(rows, &live_names(spec.as_ref(), rows)))
        .unwrap_or_default();
    let ab = ab_of(rows.as_deref(), spec.as_ref(), args);
    // The planner gate (which ranker plans, and whether Meta beats the heuristic per head).
    let project = json::parse(&v).ok();
    let planner = get(&format!(
        "/v1/projects/{p}/planner{}",
        planner_q(args, p, project.as_ref())
    ))
    .ok()
    .filter(|t| t.trim_start().starts_with('{'));
    let mut extra = Vec::new();
    if !lines.is_empty() {
        let items: Vec<String> = lines.iter().map(|l| js(l)).collect();
        extra.push(format!("\"vs_live\":[{}]", items.join(",")));
    }
    if let Some(ab) = ab {
        extra.push(ab);
    }
    if let Some(pl) = planner {
        extra.push(format!("\"planner\":{}", pl.trim()));
        extra.push(live_names_json(&fetch_live_names(META_PROJECT)));
        extra.push(gate_ctx_json(META_PROJECT));
    }
    Ok(with_fields(&v, &extra))
}

/// The planner gate: `ranker: R; Meta champion gen N; Meta beats heuristic: B` and one line per
/// head (`head: meta X vs <live path> Y: beat | no beat | <reason>`), from `/planner` or
/// `/train`'s `meta_shadow`. The live path is named per head by `names` ([`live_names`]: the
/// baseline's identity, e.g. `beats_incumbent: meta 0.71 vs heuristic_p_beats 0.64: beat`),
/// else "heuristic".
fn gate_text(v: &Value, names: &[(String, String)], ctx: &Value, out: &mut String) {
    let g = |k: &str| field(v, k).and_then(scalar).unwrap_or_else(|| "-".into());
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
    if let Some(Value::Arr(gate)) = field(v, "gate") {
        for h in gate {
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
            // Label by the entry's own row: its baseline name and the spec it was judged under.
            let row = field(h, "seq").and_then(scalar).and_then(|q| {
                let rows = field(ctx, "gate_rows")?;
                field(rows, &format!("{q}/{head}")).map(|r| (q, r))
            });
            let current = field(ctx, "current_spec")
                .and_then(scalar)
                .unwrap_or_default();
            if let Some((q, r)) = &row {
                let spec = field(r, "spec").and_then(scalar).unwrap_or_default();
                if !current.is_empty() && spec != current {
                    let _ = writeln!(
                        out,
                        "  {head}: no rows under spec {} yet (latest judged row seq {q} is under spec {})",
                        short(&current),
                        if spec.is_empty() { "?" } else { short(&spec) }
                    );
                    continue;
                }
            }
            let name = row
                .as_ref()
                .and_then(|(_, r)| field(r, "live").and_then(scalar))
                .unwrap_or_else(|| live_name(names, &head, "heuristic").to_string());
            let power = row
                .as_ref()
                .and_then(|(_, r)| field(r, "power").and_then(scalar))
                .filter(|p| p != "null" && p != "-")
                .map_or_else(String::new, |p| format!(" [{p}]"));
            let _ = writeln!(
                out,
                "  {head}: meta {} vs {name} {}: {why}{power}",
                c("meta"),
                c("heuristic")
            );
        }
    }
}

/// Per model, the latest judged experiment row of each capability that carries a
/// `live_baseline`, as one line: `Meta vs live: beats_incumbent 0.81 vs heuristic_p_beats 0.74
/// (+0.07), elo_gain -0.21 vs heuristic_elo_gain -0.30 (+0.09)` (the champion's lockbox
/// `score` vs the live path's on the same rows). Each head's live path is named by `names`
/// ([`live_names`]: the current spec's `OutcomeDef.live`, the baseline's identity), else by
/// the row's `live_baseline_name`, else "heuristic". Empty without any.
fn vs_live_lines(rows: &[watt_rl_sdk::wire::LedgerRow], names: &[(String, String)]) -> Vec<String> {
    use watt_rl_sdk::wire::LedgerKind;
    let mut judged: Vec<&watt_rl_sdk::wire::LedgerRow> = rows
        .iter()
        .filter(|r| r.kind == LedgerKind::Experiment && r.score.is_some())
        .filter(|r| r.live_baseline.is_some())
        .filter(|r| {
            matches!(
                r.verdict,
                Some(Verdict::Promoted | Verdict::Rejected | Verdict::Held)
            )
        })
        .collect();
    judged.sort_by_key(|r| r.ts_ms);
    // (model, [(capability, latest row)]) in first-seen order.
    let mut by: Vec<(&str, Vec<(&str, &watt_rl_sdk::wire::LedgerRow)>)> = Vec::new();
    for r in judged {
        let i = by
            .iter()
            .position(|(m, _)| *m == r.model)
            .unwrap_or_else(|| {
                by.push((&r.model, Vec::new()));
                by.len() - 1
            });
        let heads = &mut by[i].1;
        match heads.iter_mut().find(|(c, _)| *c == r.capability) {
            Some(h) => h.1 = r,
            None => heads.push((&r.capability, r)),
        }
    }
    by.into_iter()
        .map(|(model, heads)| {
            let parts: Vec<String> = heads
                .iter()
                .map(|(c, r)| {
                    let name = live_name(
                        names,
                        c,
                        r.live_baseline_name.as_deref().unwrap_or("heuristic"),
                    );
                    let (a, b) = (
                        r.score.unwrap_or(f64::NAN),
                        r.live_baseline.unwrap_or(f64::NAN),
                    );
                    let power = row_power(r).map_or_else(String::new, |p| format!(" [{p}]"));
                    format!("{c} {a:.2} vs {name} {b:.2} ({:+.2}){power}", a - b)
                })
                .collect();
            format!("{model} vs live: {}", parts.join(", "))
        })
        .collect()
}

/// `status` text: one summary line, a `<model> vs <live path>` line per model with judged live
/// baselines, one row per capability (`--json` has every field).
fn status_text(v: &Value, caps: &[Value], out: &mut String) {
    let s = |x: &Value, k: &str| field(x, k).and_then(scalar).unwrap_or_else(|| "-".into());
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
    if let Some(Value::Arr(lines)) = field(v, "vs_live") {
        for l in lines.iter().filter_map(scalar) {
            let _ = writeln!(out, "{l}");
        }
    }
    ab_text(v, out);
    if let Some(pl) = field(v, "planner") {
        gate_text(pl, &live_names_of(v), v, out);
    }
    let header: Vec<String> = ["capability", "kind", "metric", "lockbox", "mode", "armed"]
        .map(String::from)
        .to_vec();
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

fn is_table(v: &Value) -> bool {
    matches!(v, Value::Arr(items) if !items.is_empty() && items.iter().all(|i| matches!(i, Value::Obj(_))))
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

/// Columns are every key in first-seen order; nested values are shown as compact JSON. A
/// row's `warning` is a line under the table, named by the row's first cell.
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
    let header: Vec<String> = cols.iter().map(|c| (*c).to_string()).collect();
    grid(&header, &cells, indent, out);
    for (r, c) in rows.iter().zip(&cells) {
        if let Some(w) = field(r, "warning").and_then(scalar) {
            let _ = writeln!(out, "{}warning: {}: {w}", " ".repeat(indent), c[0]);
        }
    }
}

fn grid(header: &[String], cells: &[Vec<String>], indent: usize, out: &mut String) {
    let width = |s: &str| s.chars().count();
    let widths: Vec<usize> = (0..header.len())
        .map(|i| {
            cells
                .iter()
                .map(|r| width(&r[i]))
                .chain([width(&header[i])])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let pad = " ".repeat(indent);
    for row in std::iter::once(header).chain(cells.iter().map(Vec::as_slice)) {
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

// ------------------------------------------------------------------------------- Watt APIs

/// One key for every command (`WATT_API_KEY` → `WATT_API_KEY_FILE` → `~/.config/watt/watt-rl.key`);
/// `train`, `try` and `rollback` (`operator: Some(command)`) need `ml_operator` on it
/// (`WATT_OPERATOR_KEY` optionally overrides the key for those three).
fn http(
    method: &str,
    path: &str,
    body: Option<&str>,
    operator: Option<&str>,
) -> Result<String, String> {
    let mut cfg = WattConfig::from_env(Some("watt-rl"))?;
    // Optional override for the action commands only.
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
        Ok(r) => r.into_string().map_err(|e| format!("{method} {url}: {e}")),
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
        Some(cmd) if e.contains(": HTTP 403") => operator_key(cmd),
        _ => e,
    })
}

fn version() -> String {
    format!(
        "{{\"sha\":{},\"built\":{}}}",
        js(env!("WATT_RL_SHA")),
        js(env!("WATT_RL_DATE"))
    )
}

/// Re-point the shared install (`$WATT_RL_LINK`, default `/opt/homebrew/bin/watt-rl`) at the
/// newest `watt-rl-<sha>` in `~/.area21/bin/watt-rl-releases` (`scripts/release-cli.sh` puts
/// each wip/next build there), so every agent runs the same binary.
fn self_update() -> Result<String, String> {
    let home = std::env::var("HOME").map_err(|_| "HOME is not set")?;
    let dir = std::path::Path::new(&home).join(".area21/bin/watt-rl-releases");
    let link = std::env::var("WATT_RL_LINK").unwrap_or_else(|_| "/opt/homebrew/bin/watt-rl".into());
    let newest = std::fs::read_dir(&dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with("watt-rl-"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .max()
        .map(|(_, p)| p)
        .ok_or_else(|| format!("no watt-rl-<sha> build in {}", dir.display()))?;
    let current = std::fs::read_link(&link).ok();
    if current.as_deref() == Some(newest.as_path()) {
        return Ok(format!(
            "{{\"up_to_date\":{}}}",
            js(&newest.display().to_string())
        ));
    }
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&newest, &link).map_err(|e| format!("{link}: {e}"))?;
    Ok(format!(
        "{{\"link\":{},\"now\":{}}}",
        js(&link),
        js(&newest.display().to_string())
    ))
}

fn operator_key(cmd: &str) -> String {
    format!(
        "{cmd}: this key lacks ml_operator (~/.config/watt/watt-rl.key) — ask ops to set it via \
         /v1/keys/ml-operator"
    )
}

fn get(path: &str) -> Result<String, String> {
    http("GET", path, None, None)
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
    opt(args, "--model").map_or_else(String::new, |m| format!("?model={m}"))
}

/// `?model=` for `/planner`: `--model`, else project `p`'s own model, so `status` and `planner`
/// read the same planner state (MC's `/planner` without a model is the fleet default).
fn planner_q(args: &[String], p: &str, project: Option<&Value>) -> String {
    let fetched;
    let project = match project {
        Some(v) => Some(v),
        None => {
            fetched = get(&format!("/v1/projects/{p}"))
                .ok()
                .and_then(|t| json::parse(&t).ok());
            fetched.as_ref()
        }
    };
    opt(args, "--model")
        .or_else(|| project.and_then(|v| field(v, "model")).and_then(scalar))
        .map_or_else(String::new, |m| format!("?model={m}"))
}

/// The ledger rows of a project (wire JSON). The text form shows why failed jobs failed.
fn runs(args: &[String]) -> Result<String, String> {
    let rows = parse_ledger_rows(&get(&format!(
        "/v1/projects/{}/experiments{}",
        pos(args, 0)?,
        model_q(args)
    ))?)
    .map_err(|e| e.to_string())?;
    if let (true, Some(m)) = (rows.is_empty(), opt(args, "--model")) {
        let p = pos(args, 0)?;
        let all = parse_ledger_rows(&get(&format!("/v1/projects/{p}/experiments"))?)
            .map_err(|e| e.to_string())?;
        let mut models: Vec<&str> = all.iter().map(|r| r.model.as_str()).collect();
        models.sort_unstable();
        models.dedup();
        return Err(format!(
            "no runs for model {m} in {p} (models: {})",
            if models.is_empty() {
                "none yet".into()
            } else {
                models.join(", ")
            }
        ));
    }
    let mut out = String::from("[");
    for (i, r) in rows.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&r.to_json());
    }
    out.push(']');
    Ok(out)
}

fn runs_table(rows: &[watt_rl_sdk::wire::LedgerRow], out: &mut String) {
    let header: Vec<String> = [
        "seq",
        "run_id",
        "job_id",
        "capability",
        "verdict",
        "score",
        "reason",
    ]
    .iter()
    .map(|s| (*s).to_string())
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
            // A failed row's class: recorded, else classified from its reason (older rows).
            let why = match r.verdict {
                Some(Verdict::Failed) => {
                    let class = r.reason_class.unwrap_or_else(|| {
                        classify_failure(r.reason.as_deref().unwrap_or_default())
                    });
                    format!("[{}] {why}", class.as_str())
                }
                _ => match row_power(r) {
                    Some(p) if why.is_empty() => format!("[{p}]"),
                    Some(p) => format!("[{p}] {why}"),
                    None => why,
                },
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
    let (p, a, b) = (pos(args, 0)?, pos(args, 1)?, pos(args, 2)?);
    let rows = parse_ledger_rows(&get(&format!(
        "/v1/projects/{p}/experiments{}",
        model_q(args)
    ))?)
    .map_err(|e| e.to_string())?;
    use watt_rl_sdk::wire::Direction;
    type Scores<'a> = BTreeMap<String, (f64, Option<Direction>, Option<&'a str>, Option<String>)>;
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
                let lockbox = r.lockbox.as_deref();
                Some((
                    r.capability.clone(),
                    (r.score?, r.direction, lockbox, row_power(r)),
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
    let mut out = String::from("[");
    for (i, (cap, (va, dir, la, pa))) in sa.iter().enumerate() {
        let (vb, lb) = (sb.get(cap).map(|x| x.0), sb.get(cap).and_then(|x| x.2));
        let pb = sb.get(cap).and_then(|x| x.3.as_deref());
        // Omitted when the lockbox has power.
        let power = |k: &str, p: Option<&str>| {
            p.map_or_else(String::new, |w| format!(",\"{k}\":{}", js(w)))
        };
        if i > 0 {
            out.push(',');
        }
        let comparable = vb.is_none() || la == &lb;
        let warning = match (comparable, la, lb) {
            (true, ..) => String::new(),
            (false, Some(x), Some(y)) => {
                let newer = if last_used(y) > last_used(x) { b } else { a };
                format!(
                    ",\"warning\":{}",
                    js(&format!(
                        "scores are not comparable: lockbox {x} vs {y}; {newer}, scored on the \
                         newer lockbox, is the fair one (rescore the other on it)"
                    ))
                )
            }
            (false, ..) => format!(
                ",\"warning\":{}",
                js("scores may not be comparable: one run has no lockbox recorded")
            ),
        };
        let lower = dir.or(sb.get(cap).and_then(|x| x.1)) == Some(Direction::LowerIsBetter);
        let better = vb.map_or("null", |vb| match (vb - va).partial_cmp(&0.0) {
            Some(std::cmp::Ordering::Equal) | None => "\"=\"",
            Some(o) if (o == std::cmp::Ordering::Greater) != lower => "\"b\"",
            _ => "\"a\"",
        });
        out.push_str(&format!(
            "{{\"outcome\":{},\"a\":{},\"b\":{},\"delta\":{},\"better\":{better},\"lockbox_a\":{},\"lockbox_b\":{}{}{},\"comparable\":{comparable}{warning}}}",
            js(cap),
            num(*va),
            vb.map_or("null".into(), num),
            vb.map_or("null".into(), |v| sig(v - va, 4)),
            la.map_or("null".into(), js),
            lb.map_or("null".into(), js),
            power("low_power_a", pa.as_deref()),
            power("low_power_b", pb),
        ));
    }
    out.push(']');
    Ok(out)
}

/// `GET /v1/projects/{p}/planner?model=M` (any key; plus the gate heads' `live_names`), or
/// with `--use meta|heuristic --reason` `POST` the flip (operator rights; Mission Control logs it with the reason).
fn planner(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let ranker = opt(args, "--set").or_else(|| opt(args, "--use"));
    let candidates = opt(args, "--candidates")
        .map(|n| n.parse::<u32>().map_err(|_| "--candidates needs a number"))
        .transpose()?;
    if ranker.is_none() && candidates.is_none() {
        let gate = get(&format!(
            "/v1/projects/{p}/planner{}",
            planner_q(args, p, None)
        ))?;
        let mut extra = vec![
            live_names_json(&fetch_live_names(META_PROJECT)),
            gate_ctx_json(META_PROJECT),
        ];
        extra.extend(ab_json(p, args));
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
    let mut fields = vec![format!("\"model\":{}", js(&model))];
    if let Some(r) = &ranker {
        fields.push(format!("\"ranker\":{}", js(r)));
    }
    if let Some(n) = candidates {
        fields.push(format!("\"candidates\":{n}"));
    }
    fields.push(format!("\"reason\":{}", js(&reason)));
    let body = format!("{{{}}}", fields.join(","));
    http(
        "POST",
        &format!("/v1/projects/{p}/planner"),
        Some(&body),
        Some("planner"),
    )
}

/// Point the model's champion back to an earlier generation (`POST /v1/projects/{p}/rollback`,
/// [`RollbackRequest`]). Mission Control accepts it from an operator key only and ledgers a
/// `rollback` row with the reason.
fn rollback(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let generation: u64 = pos(args, 1)?
        .parse()
        .map_err(|_| "generation must be a number")?;
    let model = opt(args, "--model").ok_or("--model is required")?;
    let reason = opt(args, "--reason").ok_or("--reason is required (it is ledgered)")?;
    let req = RollbackRequest::new(&model, generation, &reason);
    req.validate().map_err(|e| e.to_string())?;
    http(
        "POST",
        &format!("/v1/projects/{p}/rollback"),
        Some(&req.to_json()),
        Some("rollback"),
    )
}

/// Store a project spec (`POST /v1/rl/specs`, operator rights), strictly parsed and validated
/// first, then checked against the deployed trainer's capability stamp ([`trainer_check`]): a
/// spec it can't parse is refused unless `--force`. Watt keeps every version;
/// `GET /v1/projects/{p}/spec?model=M` serves the latest, which
/// `watt::sync_rows_with_stored_spec` builds the next tape with.
fn spec_push(text: &str, args: &[String]) -> Result<String, String> {
    let spec = ProjectSpec::from_json(text.trim()).map_err(|e| format!("spec: {e}"))?;
    spec.validate().map_err(|e| format!("spec: {e}"))?;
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
    http("POST", "/v1/rl/specs", Some(&wire), Some("spec push"))?;
    let eps = spec
        .explore_eps
        .map_or_else(|| "null".to_string(), |e| e.to_string());
    Ok(format!(
        "{{\"pushed\":{},\"project\":{},\"model\":{},\"rows\":{},\"explore_eps\":{eps},\"trainer\":{}}}",
        js(&spec.version_id()),
        js(&spec.project),
        js(&spec.model),
        spec.rows.is_some(),
        check.to_json()
    ))
}

/// `spec check <spec.json> [--platform P]`: [`trainer_check`] only (no push).
fn spec_check(text: &str, args: &[String]) -> Result<String, String> {
    let spec = ProjectSpec::from_json(text.trim()).map_err(|e| format!("spec: {e}"))?;
    spec.validate().map_err(|e| format!("spec: {e}"))?;
    Ok(trainer_check(&spec.to_json(), args)?.to_json())
}

/// The trainer platform whose capability stamp a spec is checked against by default.
const TRAIN_PLATFORM: &str = "linux-x86_64";

/// What [`trainer_check`] found.
enum TrainerCheck {
    /// The deployed trainer stamped its capabilities: its `build` and the spec parts it lacks
    /// ([`watt_rl_sdk::schema::spec::unsupported_by`]; empty = it parses the spec).
    Stamped {
        platform: String,
        build: String,
        missing: Vec<String>,
    },
    /// No stamp to check against (no endpoint, no stamp in the release, or no `spec_schema`).
    Unstamped { platform: String, note: String },
}

impl TrainerCheck {
    fn to_json(&self) -> String {
        match self {
            Self::Stamped {
                platform,
                build,
                missing,
            } => {
                let items: Vec<String> = missing.iter().map(|m| js(m)).collect();
                format!(
                    "{{\"platform\":{},\"stamped\":true,\"build\":{},\"ok\":{},\"unsupported\":[{}]}}",
                    js(platform),
                    js(build),
                    missing.is_empty(),
                    items.join(",")
                )
            }
            Self::Unstamped { platform, note } => format!(
                "{{\"platform\":{},\"stamped\":false,\"note\":{}}}",
                js(platform),
                js(note)
            ),
        }
    }
}

/// Check `spec_json` against Mission Control's train capability stamp
/// (`GET /v1/train/capabilities?platform=P`, `--platform`, default [`TRAIN_PLATFORM`]: the
/// deployed trainer's `--version --json`, whose `spec_schema` is the schema crate's
/// `capabilities_json()`). A missing endpoint or stamp is [`TrainerCheck::Unstamped`], not an
/// error: the spec is pushed unchecked.
///
/// # Errors
/// A stamp whose `spec_schema` is malformed.
fn trainer_check(spec_json: &str, args: &[String]) -> Result<TrainerCheck, String> {
    let platform = opt(args, "--platform").unwrap_or_else(|| TRAIN_PLATFORM.into());
    let stamp = get(&format!("/v1/train/capabilities?platform={platform}"));
    trainer_check_of(spec_json, platform, stamp)
}

/// [`trainer_check`] on a fetched `stamp` reply.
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
        Err(e) => return unstamped(e.lines().next().unwrap_or("")),
    };
    let Ok(v) = json::parse(&text) else {
        return unstamped("the stamp is not JSON");
    };
    // The stamp nests the capabilities under `spec_schema`; a bare capabilities object (its
    // `spec` key list at the top) is accepted too.
    let caps = match field(&v, "spec_schema") {
        Some(c @ Value::Obj(_)) => c,
        _ if matches!(field(&v, "spec"), Some(Value::Arr(_))) => &v,
        _ => return unstamped("the stamp has no spec_schema"),
    };
    let mut caps_json = String::new();
    json::push_value(&mut caps_json, caps);
    let missing = watt_rl_sdk::schema::spec::unsupported_by(spec_json, &caps_json)
        .map_err(|e| format!("trainer capability stamp: {e}"))?;
    let build = field(&v, "build")
        .and_then(scalar)
        .or_else(|| field(&v, "version").and_then(scalar))
        .unwrap_or_else(|| "?".into());
    Ok(TrainerCheck::Stamped {
        platform,
        build,
        missing,
    })
}

/// The project file's spec: `cargo run -q --manifest-path <dir>/Cargo.toml -- --print-spec`
/// (a `watt::rows_main` / `watt::main` binary), validated; `--out FILE` writes it, `--push`
/// stores it ([`spec_push`]), otherwise it is printed.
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
    let text = String::from_utf8(out.stdout).map_err(|e| e.to_string())?;
    let spec = ProjectSpec::from_json(text.trim()).map_err(|e| format!("spec: {e}"))?;
    spec.validate().map_err(|e| format!("spec: {e}"))?;
    if let Some(file) = opt(args, "--out") {
        std::fs::write(&file, format!("{}\n", spec.to_json()))
            .map_err(|e| format!("{file}: {e}"))?;
    }
    if args.iter().any(|a| a == "--push") {
        return spec_push(&spec.to_json(), args);
    }
    Ok(spec.to_json())
}

/// Start a training sweep: `POST /v1/projects/{p}/train[?model=M]`. Mission Control plans it
/// (`meta::plan_with`, the champion as teacher), preflights the inputs and submits the jobs;
/// this is the one way training starts (Watt never retrains on its own). Prints the job ids;
/// follow them with `watt-rl runs`.
fn train(args: &[String]) -> Result<String, String> {
    if args.iter().any(|a| a == "--loop") {
        return train_loop(args);
    }
    let reply = start_sweep("train", pos(args, 0)?, &train_q(args)?)?;
    // The shadow gate's heads are named by their live paths ([`gate_text`]).
    let reply = if reply.contains("\"meta_shadow\"") {
        with_fields(
            &reply,
            &[
                live_names_json(&fetch_live_names(META_PROJECT)),
                gate_ctx_json(META_PROJECT),
            ],
        )
    } else {
        reply
    };
    if !args.iter().any(|a| a == "--follow") {
        return Ok(reply);
    }
    let json = args.iter().any(|a| a == "--json");
    emit(&if json {
        format!("{reply}\n")
    } else {
        render("train", &reply)
    });
    let v = json::parse(&reply).map_err(|e| format!("train reply: {e}"))?;
    follow_jobs(sweep_jobs(&v), follow_poll(args)?, json);
    Ok(String::new())
}

/// `--follow`'s poll interval: `--pause S` when given (at least 1 s), else 5 s.
fn follow_poll(args: &[String]) -> Result<u64, String> {
    Ok(opt_num(args, "--pause", 5u64)?.max(1))
}

/// The jobs a sweep reply started: `(job_id, name, candidate names)`.
fn sweep_jobs(v: &Value) -> Vec<FollowJob> {
    let Some(Value::Arr(a)) = field(v, "jobs") else {
        return Vec::new();
    };
    let name = |j: &Value| field(j, "name").and_then(scalar).unwrap_or_default();
    a.iter()
        .filter_map(|j| {
            Some(FollowJob {
                id: field(j, "job_id").and_then(scalar)?,
                name: name(j),
                candidates: match field(j, "candidates") {
                    Some(Value::Arr(c)) => c.iter().map(name).filter(|n| !n.is_empty()).collect(),
                    _ => Vec::new(),
                },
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
    node: bool,
    done: bool,
}

/// One event `--follow` prints: `kind` is `node`, `stage`, `eval` or `status`; `t` the
/// seconds since the job was submitted.
struct FollowEvent {
    label: String,
    kind: &'static str,
    text: String,
    t: Option<i64>,
}

/// Mission Control's train-job statuses that end a job.
const JOB_TERMINAL: [&str; 5] = ["succeeded", "failed", "cancelled", "canceled", "error"];
/// Stage order for stages reached in the same millisecond (Mission Control's `STAGES`).
const JOB_STAGES: [&str; 9] = [
    "submitted",
    "node_assigned",
    "prep_started",
    "data_ready",
    "train_started",
    "train_done",
    "released",
    "evaled",
    "ended",
];

impl FollowJob {
    fn label(&self) -> String {
        if self.name.is_empty() {
            self.id.clone()
        } else {
            format!("{} {}", self.id, self.name)
        }
    }

    /// The events in `GET /v1/train/jobs/{id}`'s reply not printed before, in order: the
    /// node, each stage reached (`stages`: name to epoch ms), each new eval line of
    /// `stdout_tail`, then the final status once the job ended (which stops following it).
    fn update(&mut self, v: &Value) -> Vec<FollowEvent> {
        let mut out = Vec::new();
        let ms_of = |x: &Value| scalar(x).and_then(|n| n.parse::<i64>().ok());
        let mut stages: Vec<(String, i64)> = match field(v, "stages") {
            Some(Value::Obj(f)) => f
                .iter()
                .filter_map(|(k, x)| Some((k.clone(), ms_of(x)?)))
                .collect(),
            _ => Vec::new(),
        };
        let rank = |k: &str| {
            JOB_STAGES
                .iter()
                .position(|s| *s == k)
                .unwrap_or(JOB_STAGES.len())
        };
        stages.sort_by(|a, b| a.1.cmp(&b.1).then(rank(&a.0).cmp(&rank(&b.0))));
        let t0 = stages
            .iter()
            .find(|(k, _)| k == "submitted")
            .or(stages.first())
            .map(|s| s.1);
        let secs = |ms: i64| t0.map(|t| (ms - t + 500).div_euclid(1000));
        let label = self.label();
        let node = field(v, "node")
            .and_then(scalar)
            .filter(|n| n != "-" && !n.is_empty());
        let status = field(v, "status").and_then(scalar).unwrap_or_default();
        for (k, ms) in &stages {
            if k == "submitted" || k == "ended" || self.stages.contains(k) {
                continue;
            }
            self.stages.push(k.clone());
            if k == "node_assigned" {
                self.node = true;
                let on = node.as_deref().unwrap_or("-");
                out.push(FollowEvent {
                    label: label.clone(),
                    kind: "node",
                    text: format!("node {on}"),
                    t: secs(*ms),
                });
            } else {
                out.push(FollowEvent {
                    label: label.clone(),
                    kind: "stage",
                    text: k.clone(),
                    t: secs(*ms),
                });
            }
        }
        // An older Mission Control has no stage times: the node alone.
        if let (false, Some(n)) = (self.node, node.as_deref()) {
            self.node = true;
            out.push(FollowEvent {
                label: label.clone(),
                kind: "node",
                text: format!("node {n}"),
                t: None,
            });
        }
        let tail = field(v, "stdout_tail").and_then(scalar).unwrap_or_default();
        for line in tail.lines().map(str::trim) {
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
            out.push(FollowEvent {
                label: who,
                kind: "eval",
                text: redact_reason(line).into_owned(),
                t: None,
            });
        }
        if JOB_TERMINAL.contains(&status.as_str()) {
            self.done = true;
            let ended = stages.iter().find(|(k, _)| k == "ended").map(|s| s.1);
            let why = field(v, "error")
                .and_then(scalar)
                .filter(|e| e != "-" && !e.is_empty())
                .map(|e| format!(": {}", redact_reason(&e)))
                .unwrap_or_default();
            out.push(FollowEvent {
                label,
                kind: "status",
                text: format!("{status}{why}"),
                t: ended.and_then(secs),
            });
        }
        out
    }
}

impl FollowEvent {
    fn line(&self, json: bool) -> String {
        if json {
            let (id, name) = self.label.split_once(' ').unwrap_or((&self.label, ""));
            format!(
                "{{\"job\":{},\"name\":{},\"kind\":\"{}\",\"text\":{},\"t\":{}}}",
                js(id),
                js(name),
                self.kind,
                js(&self.text),
                self.t.map_or_else(|| "null".into(), |t| t.to_string())
            )
        } else {
            match self.t {
                Some(t) => format!("{}: {} +{t}s", self.label, self.text),
                None => format!("{}: {}", self.label, self.text),
            }
        }
    }
}

/// `--follow`: poll `GET /v1/train/jobs/{id}` for every job every `poll` seconds and print
/// each new event once (text, or one JSON object per line with `--json`), until every job
/// ended (or six hours passed). A failed poll is retried on the next round.
fn follow_jobs(mut jobs: Vec<FollowJob>, poll: u64, json: bool) {
    let started = Instant::now();
    while jobs.iter().any(|j| !j.done) && started.elapsed().as_secs() <= 6 * 3600 {
        for j in jobs.iter_mut().filter(|j| !j.done) {
            let Some(v) = get(&format!("/v1/train/jobs/{}", j.id))
                .ok()
                .and_then(|t| json::parse(&t).ok())
            else {
                continue;
            };
            let mut out = String::new();
            for e in j.update(&v) {
                out.push_str(&e.line(json));
                out.push('\n');
            }
            emit(&out);
        }
        if jobs.iter().any(|j| !j.done) {
            std::thread::sleep(std::time::Duration::from_secs(poll));
        }
    }
}

/// `train --loop`: submit a sweep, wait until every job it started has ledger rows, print one
/// summary line (text, or one JSON object per line with `--json`), submit the next. A 409 (a
/// sweep already running) waits; other errors back off (pause x 2^k, at most 15 min). Stops
/// after `--max N` sweeps or on Ctrl-C. Works for any project and model.
fn train_loop(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let query = train_q(args)?;
    let max: u64 = opt_num(args, "--max", 0)?;
    let pause: u64 = opt_num(args, "--pause", 60)?.max(5);
    let json = args.iter().any(|a| a == "--json");
    let follow = args.iter().any(|a| a == "--follow");
    let follow_poll = pause.min(5);
    let say = |line: &str| emit(&format!("{line}\n"));
    let nap = |s: u64| std::thread::sleep(std::time::Duration::from_secs(s));
    // The project's sync before each sweep: the dataset follows the source (watt-meta: the
    // ledger, which every sweep grows), so each sweep trains on all rows with a fresh split.
    let sync_cmd = if args.iter().any(|a| a == "--no-sync") {
        None
    } else {
        opt(args, "--sync").or_else(|| (p == META_PROJECT).then(|| "watt-meta".to_string()))
    };
    let (mut done, mut errors, mut waiting) = (0u64, 0u32, false);
    // A job that never reports (lost) stops being waited for after this long.
    const MAX_WAIT_SECS: u64 = 6 * 3600;
    while max == 0 || done < max {
        if let Some(cmd) = sync_cmd.as_deref().filter(|_| !waiting) {
            match std::process::Command::new("sh").args(["-c", cmd]).output() {
                Ok(o) if o.status.success() => {
                    let out = String::from_utf8_lossy(&o.stdout);
                    if !json {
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
        let reply = match http(
            "POST",
            &format!("/v1/projects/{p}/train{query}"),
            Some("{}"),
            Some("train"),
        ) {
            Ok(r) => r,
            Err(e) if e.contains(": HTTP 409") => {
                if !waiting && !json {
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
        let v = json::parse(&reply).map_err(|e| format!("train reply: {e}"))?;
        let jobs: Vec<String> = match field(&v, "jobs") {
            Some(Value::Arr(a)) => a
                .iter()
                .filter_map(|j| field(j, "job_id").and_then(scalar))
                .collect(),
            _ => Vec::new(),
        };
        if jobs.is_empty() {
            say(&format!(
                "{p}: the planner started no jobs; retry in {pause}s"
            ));
            nap(pause);
            continue;
        }
        if !json {
            say(&format!(
                "{p}: sweep {} started: {}",
                done + 1,
                jobs.join(", ")
            ));
        }
        if follow {
            follow_jobs(sweep_jobs(&v), follow_poll, json);
        }
        let started = std::time::Instant::now();
        let rows = loop {
            nap(pause);
            let rows = get(&format!("/v1/projects/{p}/experiments{}", model_q(args)))
                .ok()
                .and_then(|t| parse_ledger_rows(&t).ok())
                .unwrap_or_default();
            let mine: Vec<watt_rl_sdk::wire::LedgerRow> = rows
                .into_iter()
                .filter(|r| {
                    r.job_id
                        .as_deref()
                        .is_some_and(|j| jobs.iter().any(|x| x == j))
                })
                .collect();
            let reported = jobs
                .iter()
                .all(|j| mine.iter().any(|r| r.job_id.as_deref() == Some(j.as_str())));
            if reported || started.elapsed().as_secs() > MAX_WAIT_SECS {
                break mine;
            }
        };
        done += 1;
        say(&sweep_summary(p, &model_q(args), done, &jobs, &rows, json));
    }
    Ok(String::new())
}

/// One finished sweep: verdict counts per head, the champion generation, Meta vs live.
fn sweep_summary(
    p: &str,
    query: &str,
    n: u64,
    jobs: &[String],
    rows: &[watt_rl_sdk::wire::LedgerRow],
    json: bool,
) -> String {
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    for r in rows {
        let v = r.verdict.map_or("pending", Verdict::as_str);
        *counts.entry(v).or_default() += 1;
    }
    let gen = get(&format!("/v1/projects/{p}{query}"))
        .ok()
        .and_then(|t| json::parse(&t).ok())
        .and_then(|v| field(&v, "generation").and_then(scalar))
        .unwrap_or_else(|| "-".into());
    let vs = vs_live_lines(rows, &[]).join("; ");
    let verdicts: Vec<String> = counts.iter().map(|(k, c)| format!("{c} {k}")).collect();
    if json {
        format!(
            "{{\"project\":{},\"sweep\":{n},\"jobs\":[{}],\"verdicts\":{{{}}},\"generation\":{},\"vs_live\":{}}}",
            js(p),
            jobs.iter().map(|j| js(j)).collect::<Vec<_>>().join(","),
            counts
                .iter()
                .map(|(k, c)| format!("{}:{c}", js(k)))
                .collect::<Vec<_>>()
                .join(","),
            js(&gen),
            js(&vs)
        )
    } else {
        format!(
            "{p}: sweep {n} done: {} rows ({}); champion gen {gen}{}",
            rows.len(),
            verdicts.join(", "),
            if vs.is_empty() {
                String::new()
            } else {
                format!("; {vs}")
            }
        )
    }
}

/// `POST /v1/projects/{p}/train{query}` with the operator key; a 409 is a sweep in flight.
fn start_sweep(cmd: &str, p: &str, query: &str) -> Result<String, String> {
    http(
        "POST",
        &format!("/v1/projects/{p}/train{query}"),
        Some("{}"),
        Some(cmd),
    )
    .map_err(|e| {
        if e.contains(": HTTP 409") {
            format!("a sweep is already running for {p}: follow it with `watt-rl runs {p}` ({e})")
        } else {
            e
        }
    })
}

/// `train`'s reply: one line per job, the refused candidates with their reason, the follow
/// command.
fn train_text(v: &Value, out: &mut String) {
    let s = |x: &Value, k: &str| field(x, k).and_then(scalar).unwrap_or_else(|| "-".into());
    let header: Vec<String> = ["job_id", "feature", "arch", "hidden", "name"]
        .map(String::from)
        .to_vec();
    let jobs = match field(v, "jobs") {
        Some(Value::Arr(a)) => a.as_slice(),
        _ => &[],
    };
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
            .map(|k| match (k.as_str(), job_id) {
                ("feature", _) => feature(j),
                ("job_id", Some(id)) => id.to_string(),
                _ => s(j, k),
            })
            .collect()
    };
    // A packed job trains several candidates in one run: each is an indented row under it.
    let mut cells: Vec<Vec<String>> = Vec::with_capacity(jobs.len());
    for j in jobs {
        cells.push(row(j, None));
        if let Some(Value::Arr(candidates)) = field(j, "candidates") {
            cells.extend(candidates.iter().map(|c| row(c, Some("  -"))));
        }
    }
    if cells.is_empty() {
        out.push_str("no jobs started\n");
    } else {
        grid(&header, &cells, 0, out);
    }
    if let Some(Value::Arr(refused)) = field(v, "refused") {
        for r in refused {
            let what = ["feature", "name", "arch"]
                .iter()
                .find_map(|k| field(r, k).and_then(scalar))
                .unwrap_or_default();
            let why = field(r, "reason").map_or_else(|| compact(r), compact);
            let _ = writeln!(out, "refused {what}: {why}");
        }
    }
    if let Some(m) = field(v, "meta_shadow") {
        let g = |k: &str| field(m, k).and_then(scalar).unwrap_or_else(|| "-".into());
        let _ = writeln!(
            out,
            "shadow (champion gen {}): heuristic picks {}, Meta picks {} (agree: {}); Meta beats heuristic: {}",
            g("champion_generation"),
            g("heuristic_pick"),
            g("meta_pick"),
            g("agree"),
            g("meta_beats_heuristic")
        );
        gate_text(m, &live_names_of(v), v, out);
    }
    if let Some(f) = field(v, "follow").and_then(scalar) {
        let _ = writeln!(out, "follow: {f}");
    }
}

/// Train on an edited copy of the project's spec: `GET /v1/projects/{p}/spec`, apply the
/// [`spec_edits`] (an outcome's query, an act's reward, a curriculum parameter, the latency
/// budget, an added or dropped head) with [`apply_edits`], which checks them as the spec build
/// does, store it (`POST /v1/rl/specs`, id `spec.version_id()`) and
/// start a sweep labelled by it (`POST /v1/projects/{p}/train?model=M&spec=<id>`). Mission
/// Control names those jobs `…-try` and caps them at Hold: they never promote. To adopt the
/// edit, change the project code and sync.
fn try_spec(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let edits = spec_edits(args)?;
    if edits.is_empty() {
        return Err(format!("try needs an edit: {TRY_EDITS}"));
    }
    let get_spec = http("GET", &format!("/v1/projects/{p}/spec"), None, Some("try"))?;
    let mut spec = ProjectSpec::from_json(&get_spec).map_err(|e| format!("{p} spec: {e}"))?;
    let diff = apply_edits(&mut spec, &edits)?;
    let id = spec.version_id();
    http("POST", "/v1/rl/specs", Some(&spec.to_json()), Some("try"))?;
    let model = opt(args, "--model").unwrap_or_else(|| spec.model.clone());
    let reply = start_sweep("try", p, &format!("?model={model}&spec={id}"))?;
    Ok(format!(
        "{{\"spec\":{},\"diff\":[{}],\"reply\":{reply},\"note\":{}}}",
        js(&id),
        diff.join(","),
        js(TRY_NOTE)
    ))
}

const TRY_NOTE: &str = "try jobs never promote (capped at Hold); to adopt the edit, change \
                        the project code and sync";

/// `try`: the spec diff, `train`'s reply, the note.
fn try_text(v: &Value, out: &mut String) {
    let s = |x: &Value, k: &str| field(x, k).and_then(scalar).unwrap_or_default();
    let _ = writeln!(out, "spec {}:", s(v, "spec"));
    if let Some(Value::Arr(diff)) = field(v, "diff") {
        for d in diff {
            let _ = writeln!(
                out,
                "  {} ({}): {} -> {}",
                s(d, "head"),
                s(d, "kind"),
                s(d, "old"),
                s(d, "new")
            );
        }
    }
    if let Some(r) = field(v, "reply") {
        train_text(r, out);
    }
    let _ = writeln!(out, "note: {}", s(v, "note"));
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

/// The spec edits in `args`, in command-line order. `--quantiles` belongs to the one
/// `--add-outcome`.
fn spec_edits(args: &[String]) -> Result<Vec<Edit>, String> {
    let named = |flag: &str, v: &str| -> Result<(String, String), String> {
        let (name, rest) = v
            .split_once('=')
            .ok_or_else(|| format!("{flag} `{v}`: write it as name=<value>"))?;
        Ok((name.trim().to_string(), rest.trim().to_string()))
    };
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
            "--outcome" => {
                let (n, q) = named(flag, v)?;
                Edit::Outcome(n, q)
            }
            "--reward" => {
                let (n, q) = named(flag, v)?;
                Edit::Reward(n, q)
            }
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
            "--add-outcome" => {
                let (n, q) = named(flag, v)?;
                Edit::AddOutcome(n, q, Vec::new())
            }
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

/// Apply `edits` to `spec` in order, each checked as the spec build checks it (queries in
/// canonical form, then [`ProjectSpec::validate`] on the result). Returns the diff, one JSON
/// object per edit: `{"head","kind","old","new"}` (`old` null for an added outcome, `new` null
/// for a dropped head). An edit that changes nothing is an error.
fn apply_edits(spec: &mut ProjectSpec, edits: &[Edit]) -> Result<Vec<String>, String> {
    use watt_rl_sdk::schema::spec::OutcomeDef;
    let p = spec.project.clone();
    let list = |names: Vec<&str>| {
        if names.is_empty() {
            "none".to_string()
        } else {
            names.join(", ")
        }
    };
    let entry = |head: &str, kind: &str, old: Option<&str>, new: Option<&str>| {
        format!(
            "{{\"head\":{},\"kind\":\"{kind}\",\"old\":{},\"new\":{}}}",
            js(head),
            old.map_or_else(|| "null".into(), js),
            new.map_or_else(|| "null".into(), js)
        )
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
                        let o = spec.outcomes.iter().map(|o| o.name.as_str()).collect();
                        ("outcome", o)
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
                diff.push(entry(name, kind, Some(&old), Some(&query)));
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
                diff.push(entry(name, "curriculum", Some(&old), Some(&new)));
            }
            Edit::Latency(us) => {
                let old = spec.latency_us.replace(*us);
                if old == Some(*us) {
                    return Err(format!("latency_us: unchanged ({us})"));
                }
                let old = old.map(|o| o.to_string());
                let new = us.to_string();
                diff.push(entry("latency_us", "latency", old.as_deref(), Some(&new)));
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
                diff.push(entry(name, "add_outcome", None, Some(&new)));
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
                diff.push(entry(name, "drop_head", Some(&old), None));
            }
        }
    }
    spec.validate().map_err(|e| e.to_string())?;
    Ok(diff)
}

// ------------------------------------------------------------------------------- plan, elo, live

/// `plan <project> [--model M]`: the planner's ranked candidates
/// (`GET /v1/projects/{p}/plan?model=`, `meta::plan_to_json`), checked with `parse_plan`;
/// `--json` is Mission Control's body as is (`[]` when there is no plan).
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

/// `plan` text: one row per candidate in Mission Control's (ranked) order, ending with the
/// job name (`train` prints the same names).
fn plan_text(out_json: &str, out: &mut String) {
    let Ok(plan) = watt_rl_sdk::planner::parse_plan(out_json) else {
        return;
    };
    if plan.is_empty() {
        out.push_str("no candidates (no dataset or incumbent to plan from yet)\n");
        return;
    }
    let with_q = plan.iter().any(|p| p.propensity.is_some());
    let mut header: Vec<String> = [
        "rank",
        "feature",
        "arch",
        "hidden",
        "layers",
        "p_beat",
        "expected_elo_gain",
        "gpu_minutes",
        "score",
    ]
    .map(String::from)
    .to_vec();
    if with_q {
        header.push("propensity".into());
    }
    header.push("name".into());
    let dash = |v: Option<String>| v.unwrap_or_else(|| "-".into());
    let cells: Vec<Vec<String>> = plan
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let f = &p.features;
            let mut row = vec![
                (i + 1).to_string(),
                watt_rl_sdk::planner::Feature::of(&p.job)
                    .map_or("top", watt_rl_sdk::planner::Feature::suffix)
                    .to_string(),
                dash(f.arch.clone()),
                dash(f.hidden.map(|h| h.to_string())),
                dash(f.layers.map(|l| l.to_string())),
                sig(p.score.p_beat, 3),
                sig(p.score.expected_elo_gain, 3),
                sig(p.score.gpu_minutes, 3),
                sig(p.score.score, 3),
            ];
            if with_q {
                row.push(dash(p.propensity.map(|q| sig(q, 3))));
            }
            row.push(p.job.name.clone());
            row
        })
        .collect();
    grid(&header, &cells, 0, out);
}

/// Text form of an epoch-ms timestamp: the ISO date, minute precision.
fn when(ms: i64) -> String {
    iso(ms).get(..16).unwrap_or_default().replace('T', " ")
}

/// `elo <project> [--model M]`: the chain-linked Elo history
/// (`GET /v1/projects/{p}/elo?model=`, [`EloHistory`](watt_rl_sdk::wire::EloHistory)). A
/// Mission Control without the route (404) gets the same view computed here with
/// `control::elo_history` over `/experiments`, the replay Mission Control itself runs.
fn elo(args: &[String]) -> Result<String, String> {
    use watt_rl_sdk::wire::{elo_history, EloHistory};
    let p = pos(args, 0)?;
    match get(&format!("/v1/projects/{p}/elo{}", model_q(args))) {
        Ok(body) => {
            EloHistory::from_json(&body).map_err(|e| format!("elo: {e}"))?;
            Ok(body.trim().to_string())
        }
        Err(e) if e.contains(": HTTP 404") => {
            let rows = parse_ledger_rows(&get(&format!(
                "/v1/projects/{p}/experiments{}",
                model_q(args)
            ))?)
            .map_err(|e| e.to_string())?;
            let model = opt(args, "--model")
                .or_else(|| rows.last().map(|r| r.model.clone()))
                .ok_or_else(|| format!("{p}: no Elo history and no ledger rows yet"))?;
            if !args.iter().any(|a| a == "--json") {
                eprintln!("note: Mission Control has no /elo route; computed from the ledger");
            }
            Ok(elo_history(p, &model, &rows).to_json())
        }
        Err(e) => Err(e),
    }
}

/// `elo` text: one row per promoted generation (project Elo, then one column per
/// capability), the annotations that moved the reference, and where each chain stands.
fn elo_text(out_json: &str, out: &mut String) {
    use watt_rl_sdk::wire::{AnnotationKind, EloHistory};
    let Ok(h) = EloHistory::from_json(out_json) else {
        return;
    };
    let _ = writeln!(out, "{} / {}", h.project, h.model);
    if h.points.is_empty() {
        out.push_str("no promoted generations yet\n");
    }
    let mut caps: Vec<&str> = Vec::new();
    for c in h.points.iter().flat_map(|p| &p.capabilities) {
        if !caps.contains(&c.capability.as_str()) {
            caps.push(&c.capability);
        }
    }
    let mut header: Vec<String> = ["generation", "ts", "arch", "elo"]
        .map(String::from)
        .to_vec();
    header.extend(caps.iter().map(|c| (*c).to_string()));
    let cells: Vec<Vec<String>> = h
        .points
        .iter()
        .map(|p| {
            let mut row = vec![
                p.generation.to_string(),
                when(p.ts_ms),
                p.arch.clone(),
                format!("{:.1}", p.elo),
            ];
            row.extend(caps.iter().map(|c| {
                p.capabilities
                    .iter()
                    .find(|x| x.capability == *c)
                    .map_or_else(|| "-".into(), |x| format!("{:.1}", x.elo))
            }));
            row
        })
        .collect();
    if !cells.is_empty() {
        grid(&header, &cells, 0, out);
    }
    let o = |v: &Option<String>| v.clone().unwrap_or_else(|| "?".into());
    for a in &h.annotations {
        let what = match a.kind {
            AnnotationKind::LockboxUpgraded => format!(
                "{}: lockbox {} -> {}{}",
                o(&a.capability),
                o(&a.old_lockbox),
                o(&a.new_lockbox),
                if a.linked == Some(true) {
                    " (rebaselined: the chain is linked)"
                } else {
                    " (no rebaseline: not linked)"
                }
            ),
            AnnotationKind::CapabilityAdded => format!(
                "{} added at {}",
                o(&a.capability),
                a.entry_elo
                    .map_or_else(|| "?".into(), |e| format!("{e:.1}"))
            ),
            AnnotationKind::ArchChanged => format!("arch {} -> {}", o(&a.from), o(&a.to)),
            AnnotationKind::CapabilityDropped => format!(
                "{} dropped from the head set (its chain stops counting)",
                o(&a.capability)
            ),
        };
        let _ = writeln!(
            out,
            "gen {} ({}) {}: {what}",
            a.generation,
            when(a.ts_ms),
            a.kind.as_str()
        );
    }
    for c in &h.chains {
        let _ = writeln!(
            out,
            "chain {}: elo {:.1}, incumbent score {}, generation {}, lockbox {}",
            c.capability,
            c.chained_elo,
            sig(c.incumbent_score, 4),
            c.generation,
            o(&c.lockbox)
        );
    }
}

/// `live <project> [--model M]`: the latest live observation production posted
/// (`GET /v1/projects/{p}/live?model=`, [`LiveObservation`](watt_rl_sdk::wire::LiveObservation)).
fn live(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let none = || {
        format!(
            "{p}: no live observation yet (production posts one with each eval report or \
             champion install)"
        )
    };
    let body = get(&format!("/v1/projects/{p}/live{}", model_q(args))).map_err(|e| {
        if e.contains(": HTTP 404") {
            none()
        } else {
            e
        }
    })?;
    let body = body.trim();
    if body.is_empty() || body == "null" {
        return Err(none());
    }
    watt_rl_sdk::wire::LiveObservation::from_json(body).map_err(|e| format!("live: {e}"))?;
    Ok(body.to_string())
}

/// `live` text: the serving runtime, then capabilities, metrics and checks as tables.
fn live_text(out_json: &str, out: &mut String) {
    let Ok(o) = watt_rl_sdk::wire::LiveObservation::from_json(out_json) else {
        return;
    };
    let opt_n = |v: Option<f64>| v.map_or_else(|| "-".into(), |x| sig(x, 4));
    let since = o.since_ms.map_or_else(|| "process start".into(), when);
    match &o.runtime {
        Some(r) => {
            let _ = writeln!(
                out,
                "serving generation {} ({}), sdk {}, schema {}, obs_dim {}; {} steps, {} active \
                 entities, {} reloads, val_score {} (since {since})",
                r.champion_generation,
                if r.loaded { "loaded" } else { "not loaded" },
                r.sdk_version,
                r.schema_hash,
                r.obs_dim,
                r.total_steps,
                r.active_entities,
                r.reloads,
                opt_n(r.val_score)
            );
            if let Some(d) = &r.drift {
                let _ = writeln!(
                    out,
                    "drift: {}; {} samples, max z {} (slot {}), nan/inf {}, dropout {}, sigma {}",
                    if d.alarm { "ALARM" } else { "ok" },
                    d.samples_observed,
                    sig(d.max_z_score, 3),
                    d.worst_slot,
                    d.nan_or_inf_slots,
                    d.dropout_slots,
                    d.sigma_drift_slots
                );
            }
            if let Some(j) = &r.reward_join {
                let _ = writeln!(
                    out,
                    "reward join: {} of {} decisions ({})",
                    j.rewards_joined,
                    j.decisions_logged,
                    sig(j.joined_rate, 3)
                );
            }
        }
        None => {
            let _ = writeln!(out, "no runtime report (since {since})");
        }
    }
    let section = |title: &str, header: &[&str], cells: Vec<Vec<String>>, out: &mut String| {
        if cells.is_empty() {
            return;
        }
        let _ = writeln!(out, "{title}:");
        let header: Vec<String> = header.iter().map(|h| (*h).to_string()).collect();
        grid(&header, &cells, 2, out);
    };
    let caps = o
        .capabilities
        .iter()
        .map(|c| {
            vec![
                c.id.clone(),
                c.mode.as_str().to_string(),
                c.armed.to_string(),
                c.recent_proposals.to_string(),
                c.outcome_count.to_string(),
                opt_n(c.mean_reward),
                opt_n(c.reward_lcb),
                c.arm_ready.to_string(),
            ]
        })
        .collect();
    let cap_cols = [
        "capability",
        "mode",
        "armed",
        "proposals",
        "outcomes",
        "mean_reward",
        "reward_lcb",
        "arm_ready",
    ];
    section("capabilities", &cap_cols, caps, out);
    let metrics = o
        .metrics
        .iter()
        .map(|m| {
            vec![
                m.key.clone(),
                sig(m.value, 4),
                opt_n(m.prev_value),
                m.unit.clone(),
                m.direction.as_str().to_string(),
            ]
        })
        .collect();
    let metric_cols = ["metric", "value", "prev", "unit", "direction"];
    section("metrics", &metric_cols, metrics, out);
    let checks = o
        .checks
        .iter()
        .map(|c| {
            vec![
                c.name.clone(),
                c.status.as_str().to_string(),
                c.detail.clone(),
            ]
        })
        .collect();
    section("checks", &["check", "status", "detail"], checks, out);
}

// ------------------------------------------------------------------------------- audit

/// A job's top lockbox disagreements ([`JobDisagreements`]): from Mission Control
/// (`--job <id>`: `GET /v1/train/jobs/{id}/disagreements`) or from the verified R2 artifact a
/// local `eval.json` points at (`--eval <file>`, `WATT_R2_*`). Rows are worst first by
/// `|score - label| * confidence`; `--outcome` keeps one head, `--top K` rows per head.
fn audit(args: &[String]) -> Result<String, String> {
    let top: usize = opt_num(args, "--top", 20)?;
    let outcome = opt(args, "--outcome");
    // `audit <project> <job>` / `audit <job>` (as `compare` takes runs) or `--job <id>`.
    let job = opt(args, "--job").or_else(|| positional(args).last().map(|s| (*s).to_string()));
    let body = if let Some(job) = job.filter(|_| opt(args, "--eval").is_none()) {
        // `runs` shows run ids as `job-<id>`.
        let job = job.strip_prefix("job-").unwrap_or(&job);
        // A packed job's candidate: a run id `<run>#<candidate>` (its job id from the
        // project's ledger, when `audit <project> <run>`) or `--candidate NAME`.
        let mapped;
        let (job, cand) = match job.split_once('#') {
            Some((j, c)) => {
                mapped = positional(args)
                    .first()
                    .filter(|p| **p != job)
                    .and_then(|p| get(&format!("/v1/projects/{p}/experiments")).ok())
                    .and_then(|t| parse_ledger_rows(&t).ok())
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
            // A packed job without a candidate: Mission Control lists them (HTTP 400).
            let listed = e.find("\"candidates\"").and_then(|i| {
                let rest = &e[i..];
                let (a, b) = (rest.find('[')?, rest.find(']')?);
                Some(rest[a + 1..b].replace('"', "").replace(',', ", "))
            });
            if let Some(list) = listed.filter(|_| cand.is_none()) {
                format!(
                    "job {job} is packed: pick a candidate with --candidate NAME \
                     (or its run id `<run>#<candidate>`): {list}"
                )
            } else if e.contains(": HTTP 404") {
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
        let art = eval.disagreements.as_ref().ok_or_else(|| {
            format!(
                "job {}: eval.json has no disagreements artifact",
                eval.job_id
            )
        })?;
        let store = watt_client::ContentStore::new(watt_client::R2Config::from_env()?);
        String::from_utf8(store.get_bytes(art)?)
            .map_err(|_| "disagreements artifact is not UTF-8")?
    };
    // A packed candidate's artifact may come back as its reference (`job_eval-<c>.json`'s
    // field): fetch and sha256-verify it from R2, as `--eval` does.
    let body = match watt_rl_sdk::wire::ArtifactRef::from_json(&body) {
        Ok(art) => {
            let store = watt_client::ContentStore::new(watt_client::R2Config::from_env()?);
            String::from_utf8(store.get_bytes(&art)?)
                .map_err(|_| "disagreements artifact is not UTF-8")?
        }
        Err(_) => body,
    };
    let doc = JobDisagreements::from_json(&body).map_err(|e| format!("disagreements: {e}"))?;
    let mut out = format!("{{\"job_id\":{},\"heads\":[", js(&doc.job_id));
    let mut first = true;
    for h in doc.heads {
        if outcome.as_ref().is_some_and(|o| *o != h.head) {
            continue;
        }
        let total = h.rows.len();
        let h = top_disagreements(&h.head, h.rows, top);
        if !first {
            out.push(',');
        }
        first = false;
        let _ = write!(
            out,
            "{{\"head\":{},\"total\":{total},\"rows\":[",
            js(&h.head)
        );
        for (i, r) in h.rows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&r.to_json());
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    Ok(out)
}

/// `audit` text: per head a `head:` line with its total, then one row per disagreement.
fn audit_text(v: &Value, out: &mut String) {
    let s = |x: &Value, k: &str| field(x, k).and_then(scalar).unwrap_or_else(|| "-".into());
    let n = |x: &Value, k: &str| s(x, k).parse().map_or_else(|_| "-".into(), |f| sig(f, 4));
    let _ = writeln!(out, "job {}", s(v, "job_id"));
    let header: Vec<String> = ["event_ref", "entity", "time", "label", "score", "conf"]
        .map(String::from)
        .to_vec();
    let Some(Value::Arr(heads)) = field(v, "heads") else {
        return;
    };
    for h in heads {
        let rows = match field(h, "rows") {
            Some(Value::Arr(a)) => a.as_slice(),
            _ => &[],
        };
        let _ = writeln!(
            out,
            "{}: {} disagreements, top {}",
            s(h, "head"),
            s(h, "total"),
            rows.len()
        );
        let cells: Vec<Vec<String>> = rows
            .iter()
            .map(|r| {
                vec![
                    s(r, "event_ref"),
                    s(r, "entity"),
                    s(r, "ts_ms").parse().map_or_else(|_| "-".into(), iso),
                    n(r, "label"),
                    n(r, "score"),
                    n(r, "confidence"),
                ]
            })
            .collect();
        grid(&header, &cells, 2, out);
    }
}

// ------------------------------------------------------------------------------- local tape

fn load_spec(args: &[String]) -> Result<ProjectSpec, String> {
    let spec_path = opt(args, "--spec").ok_or("--spec <spec.json> is required")?;
    let spec = ProjectSpec::from_json(
        &std::fs::read_to_string(&spec_path).map_err(|e| format!("{spec_path}: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    spec.validate().map_err(|e| e.to_string())?;
    Ok(spec)
}

/// One tape record, decoded.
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
    start_ms: i64,
    end_ms: i64,
    dupes: usize,
    days: Vec<i64>,
    /// Spec edits (`--outcome`, `--reward`, `--add-outcome`, ...) applied to the spec ([`apply_edits`]'s diff).
    edits: Vec<String>,
}

fn load(args: &[String]) -> Result<Tape, String> {
    let mut spec = load_spec(args)?;
    let edits = apply_edits(&mut spec, &spec_edits(args)?)?;
    let spec = spec.compile().map_err(|e| e.to_string())?;
    let dir = opt(args, "--tape").ok_or("--tape <dir> is required")?;
    let files = tape_files(&dir)?;
    let mut recs: Vec<Rec> = Vec::new();
    let mut entities: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let (mut start_ms, mut end_ms, mut dupes) = (i64::MAX, i64::MIN, 0usize);
    let mut days = Vec::new();
    let obs_dim = spec.spec.events.obs_dim as usize;
    for f in &files {
        let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let mut r = Wt02ShardReader::new(&bytes).map_err(|e| e.to_string())?;
        while let Some(raw) = r.next_raw() {
            let rec = TapeRecordRef::decode(raw.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let mut features = vec![0.0f32; obs_dim];
            rec.copy_features_into(&mut features);
            let evs = entities.entry(rec.tenant_id).or_default();
            if evs.last().is_some_and(|&l| {
                let p = &recs[l];
                p.kind == rec.stream_id && p.ts == rec.ts_ms && p.features == features
            }) {
                dupes += 1;
            }
            evs.push(recs.len());
            recs.push(Rec {
                tenant: rec.tenant_id,
                group: rec.group_id(),
                global: rec.is_global(),
                kind: rec.stream_id,
                ts: rec.ts_ms,
                features,
            });
            start_ms = start_ms.min(rec.ts_ms);
            end_ms = end_ms.max(rec.ts_ms);
            let d = rec.ts_ms.div_euclid(86_400_000);
            if !days.contains(&d) {
                days.push(d);
            }
        }
    }
    days.sort_unstable();
    Ok(Tape {
        spec,
        recs,
        entities,
        start_ms,
        end_ms,
        dupes,
        days,
        edits,
    })
}

fn slot<'a>(t: &'a Tape, r: &'a Rec) -> SlotEvent<'a> {
    SlotEvent {
        schema: &t.spec.spec.events,
        kind: r.kind,
        ts_ms: r.ts,
        features: &r.features,
    }
}

fn slots<'a>(t: &'a Tape, idx: &[usize]) -> Vec<SlotEvent<'a>> {
    idx.iter().map(|&i| slot(t, &t.recs[i])).collect()
}

fn data(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    let kinds = &t.spec.spec.events.kinds;
    let mut per_kind = vec![0usize; kinds.len()];
    for r in &t.recs {
        if let Some(c) = per_kind.get_mut(usize::from(r.kind)) {
            *c += 1;
        }
    }
    let gaps = t.days.windows(2).filter(|w| w[1] - w[0] > 1).count();
    let counts: Vec<String> = kinds
        .iter()
        .zip(&per_kind)
        .map(|(k, c)| format!("{}:{c}", js(k)))
        .collect();
    Ok(format!(
        "{{\"events\":{},\"entities\":{},\"days\":{},\"day_gaps\":{gaps},\"dupes\":{},\"tape_end_ms\":{},\"per_kind\":{{{}}},\"schema_hash\":{}}}",
        t.recs.len(),
        t.entities.len(),
        t.days.len(),
        t.dupes,
        t.end_ms,
        counts.join(","),
        js(&t.spec.spec.events.schema_hash)
    ))
}

/// The tape's time span.
fn span(t: &Tape) -> i64 {
    t.end_ms.saturating_sub(t.start_ms).max(0)
}

/// An act label's choice names (one per factor for a factored act).
fn choice_names(spec: &ProjectSpec, act: usize, idx: &[u16]) -> String {
    let a = &spec.acts[act];
    let name = |choices: &[String], i: u16| js(choices.get(usize::from(i)).map_or("?", |c| c));
    if a.factors.is_empty() {
        name(&a.choices, idx[0])
    } else {
        let n: Vec<String> = a
            .factors
            .iter()
            .zip(idx)
            .map(|(f, i)| name(&f.choices, *i))
            .collect();
        format!("[{}]", n.join(","))
    }
}

fn timeline(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    if args.iter().any(|a| a == "--list") {
        let rows: Vec<String> = t
            .entities
            .iter()
            .map(|(e, evs)| format!("{{\"entity\":{e},\"events\":{}}}", evs.len()))
            .collect();
        return Ok(format!("[{}]", rows.join(",")));
    }
    // `customer=7` reads as `7`.
    let raw = positional(args)
        .first()
        .copied()
        .ok_or("timeline needs an <entity> id or --list (watt-rl timeline --help)")?;
    let entity: u64 = raw.rsplit('=').next().unwrap_or(raw).parse().map_err(|_| {
        format!("entity must be the numeric entity id, not `{raw}` (watt-rl timeline --list)")
    })?;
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
            "{{\"ts_ms\":{},\"ts\":\"{}\",\"kind\":{}",
            e.ts_ms,
            iso(e.ts_ms),
            js(e.kind())
        ));
        for (k, (h, l)) in names.iter().zip(&labels).enumerate() {
            let act = k.wrapping_sub(t.spec.spec.outcomes.len());
            let v = match l {
                HeadLabels::Outcome(v) | HeadLabels::Rank(v) => v[i].map(|x| num(x.into())),
                HeadLabels::FactoredAct(v) => v[i].as_ref().map(|a| {
                    let c = choice_names(&t.spec.spec, act, &a.choices);
                    format!("{{\"choices\":{c},\"reward\":{}}}", num(a.reward.into()))
                }),
                HeadLabels::Act(v) => v[i].map(|a| {
                    let c = choice_names(&t.spec.spec, act, &[a.choice]);
                    format!("{{\"choice\":{c},\"reward\":{}}}", num(a.reward.into()))
                }),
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
    Ok(with_edits(&t, "events", out))
}

/// A local result under `--outcome` / `--reward` edits: `{"edits":[..],"<key>":result}`;
/// without edits, `result` as it is.
fn with_edits(t: &Tape, key: &str, result: String) -> String {
    if t.edits.is_empty() {
        result
    } else {
        format!("{{\"edits\":[{}],{}:{result}}}", t.edits.join(","), js(key))
    }
}

/// The one-line header of an edited spec: `edited: head (kind): old -> new; ..`.
fn edits_line(edits: &[Value]) -> String {
    let s = |x: &Value, k: &str| field(x, k).and_then(scalar).unwrap_or_default();
    let parts: Vec<String> = edits
        .iter()
        .map(|d| {
            format!(
                "{} ({}): {} -> {}",
                s(d, "head"),
                s(d, "kind"),
                s(d, "old"),
                s(d, "new")
            )
        })
        .collect();
    format!("edited: {}\n", parts.join("; "))
}

fn outcome_try(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    let text = pos(args, 0)?;
    // The same check as the spec build: unknown kinds and fields, mistyped filters.
    let q = t.spec.spec.events.check_query(text)?;
    let note = if text.contains(".quantiles(") {
        ",\"note\":\"`.quantiles(..)` ignored: a head option, not part of the labels\""
    } else {
        ""
    };
    let (mut defined, mut total, mut sum, mut pos) = (0usize, 0usize, 0.0f64, 0usize);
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
                pos += usize::from(*v > 0.5);
                sum += f64::from(*v);
                if samples.len() < 10 && (*v != 0.0 || samples.len() < 5) {
                    samples.push(format!(
                        "{{\"entity\":{tenant},\"ts_ms\":{},\"kind\":{},\"value\":{}}}",
                        e.ts_ms,
                        js(e.kind()),
                        num(f64::from(*v))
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
    let positives = (q.value_type() == ValueType::Bool).then_some(pos);
    let warning = label_warning(Some(&q), defined, positives, span(&t))
        .map_or_else(String::new, |w| format!(",\"warning\":{}", js(&w)));
    Ok(format!(
        "{{\"query\":{},\"value_type\":\"{:?}\",\"labelled\":{defined},\"events\":{total},\"coverage\":{},\"mean\":{}{warning}{note},\"samples\":[{}]}}",
        js(text.trim()),
        q.value_type(),
        defined as f64 / total.max(1) as f64,
        num(mean),
        samples.join(",")
    ))
}

/// Labels of every head rebuilt from the tape under the current spec (the same
/// `CompiledSpec::tape_labels` `watt-train` runs, scopes included), with no retraining:
/// labelled rows per head, coverage, and per value type the positives / mean / per-choice counts.
fn relabel(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    let tape: Vec<TapeEvent<'_>> = t
        .recs
        .iter()
        .map(|r| TapeEvent {
            tenant: r.tenant,
            group: r.group,
            global: r.global,
            event: slot(&t, r),
        })
        .collect();
    let labels = t.spec.tape_labels(&tape, t.end_ms);
    let spec = &t.spec.spec;
    let types = t.spec.outcome_types();
    let n = tape.len();
    let mut heads = Vec::new();
    for (i, (name, l)) in spec.head_names().iter().zip(&labels).enumerate() {
        let mut h = format!("{{\"head\":{}", js(name));
        // A fleet outcome (group / global scope) reads that stream, not the entity's.
        if let Some(sc) = spec.outcomes.get(i).and_then(|o| o.scope) {
            h.push_str(&format!(",\"scope\":\"{}\"", sc.as_str()));
        }
        let (_, pos) = l.counts();
        let is_bool = types.get(i) == Some(&ValueType::Bool);
        let labelled = match l {
            HeadLabels::Outcome(v) => {
                let vals: Vec<f32> = v.iter().flatten().copied().collect();
                if is_bool {
                    // The mean of a bool head is its positive rate.
                    h.push_str(&format!(
                        ",\"type\":\"bool\",\"positives\":{pos},\"mean\":{}",
                        num(pos as f64 / vals.len().max(1) as f64)
                    ));
                } else {
                    let mean =
                        vals.iter().map(|x| f64::from(*x)).sum::<f64>() / vals.len().max(1) as f64;
                    h.push_str(&format!(
                        ",\"type\":\"number\",\"mean\":{}",
                        num(if vals.is_empty() { f64::NAN } else { mean })
                    ));
                }
                vals.len()
            }
            HeadLabels::Rank(v) => {
                h.push_str(",\"type\":\"rank\"");
                v.iter().flatten().count()
            }
            HeadLabels::Act(v) => {
                let act = &spec.acts[i - spec.outcomes.len()];
                let mut counts = vec![0usize; act.choices.len()];
                let mut reward = 0.0f64;
                for a in v.iter().flatten() {
                    if let Some(c) = counts.get_mut(usize::from(a.choice)) {
                        *c += 1;
                    }
                    reward += f64::from(a.reward);
                }
                let k = v.iter().flatten().count();
                let per: Vec<String> = act
                    .choices
                    .iter()
                    .zip(&counts)
                    .map(|(c, n)| format!("{}:{n}", js(c)))
                    .collect();
                h.push_str(&format!(
                    ",\"type\":\"act\",\"mean_reward\":{},\"choices\":{{{}}}",
                    num(if k == 0 { f64::NAN } else { reward / k as f64 }),
                    per.join(",")
                ));
                k
            }
            HeadLabels::FactoredAct(v) => {
                let k = v.iter().flatten().count();
                let reward: f64 = v.iter().flatten().map(|a| f64::from(a.reward)).sum();
                h.push_str(&format!(
                    ",\"type\":\"factored_act\",\"mean_reward\":{}",
                    num(if k == 0 { f64::NAN } else { reward / k as f64 })
                ));
                k
            }
        };
        h.push_str(&format!(
            ",\"labelled\":{labelled},\"coverage\":{}",
            num(labelled as f64 / n.max(1) as f64)
        ));
        let q = spec
            .outcomes
            .get(i)
            .and_then(|o| Query::parse(&o.query).ok());
        if let Some(w) = label_warning(q.as_ref(), labelled, is_bool.then_some(pos), span(&t)) {
            h.push_str(&format!(",\"warning\":{}", js(&w)));
        }
        h.push('}');
        heads.push(h);
    }
    let edits = if t.edits.is_empty() {
        String::new()
    } else {
        format!("\"edits\":[{}],", t.edits.join(","))
    };
    Ok(format!(
        "{{{edits}\"spec_version\":{},\"events\":{n},\"tape_end_ms\":{},\"heads\":[{}]}}",
        js(&spec.version_id()),
        t.end_ms,
        heads.join(",")
    ))
}

/// `--sample N` records spread evenly over the tape, with every field decoded by the spec
/// (numbers un-`symlog`ged, categories as variant names) and the raw slot (`features`, one name
/// per slot in `feature_names`: `f(symlog)`, a bool `f`, `f=Variant` per category variant). An
/// act's own choice field is an input feature like any other.
fn export(args: &[String]) -> Result<String, String> {
    let t = load(args)?;
    let n: usize = opt_num(args, "--sample", 10)?;
    let total = t.recs.len();
    let k = n.min(total);
    let names: Vec<String> = feature_names(&t.spec.spec.events)
        .iter()
        .map(|n| js(n))
        .collect();
    let mut out = format!("{{\"feature_names\":[{}],\"records\":[", names.join(","));
    for j in 0..k {
        if j > 0 {
            out.push(',');
        }
        record_json(&t.spec.spec, &t.recs[j * total / k], &mut out);
    }
    out.push_str("]}");
    Ok(out)
}

/// One name per feature slot (`?` for a slot no field claims).
fn feature_names(schema: &watt_rl_sdk::schema::spec::EventSchema) -> Vec<String> {
    let mut names = vec!["?".to_string(); schema.obs_dim as usize];
    for f in &schema.fields {
        let slot_names = match f.ty {
            FieldType::Number => vec![format!("{}(symlog)", f.name)],
            FieldType::Bool => vec![f.name.clone()],
            FieldType::Category => f
                .variants
                .iter()
                .map(|v| format!("{}={v}", f.name))
                .collect(),
            FieldType::Text => Vec::new(),
        };
        for (n, name) in names.iter_mut().skip(f.slot as usize).zip(slot_names) {
            *n = name;
        }
    }
    names
}

/// A record's fields decoded by the spec, in field order (`None` = not set): numbers, bools
/// (`true`/`false`) and category variant names, unquoted. Text fields are left out.
fn decoded_fields<'a>(
    spec: &'a ProjectSpec,
    r: &'a Rec,
) -> impl Iterator<Item = (&'a str, Option<(String, bool)>)> + 'a {
    let e = SlotEvent {
        schema: &spec.events,
        kind: r.kind,
        ts_ms: r.ts,
        features: &r.features,
    };
    spec.events
        .fields
        .iter()
        .filter(|f| f.ty != FieldType::Text)
        .map(move |f| {
            // `(value, is a string)`.
            let v = match f.ty {
                FieldType::Number => e.number(&f.name).map(|x| (num(x), false)),
                FieldType::Bool => e.number(&f.name).map(|x| ((x > 0.5).to_string(), false)),
                _ => e.category(&f.name).map(|c| (c.to_string(), true)),
            };
            (f.name.as_str(), v.filter(|(s, str)| *str || s != "null"))
        })
}

/// The kind name of a record.
fn kind_name(spec: &ProjectSpec, kind: u16) -> &str {
    spec.events
        .kinds
        .get(usize::from(kind))
        .map_or("?", String::as_str)
}

/// One `export` record as JSON: entity, time, kind, group, decoded `fields`, raw `features`.
fn record_json(spec: &ProjectSpec, r: &Rec, out: &mut String) {
    let _ = write!(
        out,
        "{{\"entity\":{},\"ts_ms\":{},\"ts\":\"{}\",\"kind\":{},\"global\":{}",
        r.tenant,
        r.ts,
        iso(r.ts),
        js(kind_name(spec, r.kind)),
        r.global
    );
    if let Some(g) = r.group {
        let _ = write!(out, ",\"group\":{g}");
    }
    out.push_str(",\"fields\":{");
    let mut first = true;
    for (name, v) in decoded_fields(spec, r) {
        json::push_key(out, name, &mut first);
        match v {
            Some((s, true)) => json::push_str(out, &s),
            Some((s, false)) => out.push_str(&s),
            None => out.push_str("null"),
        }
    }
    out.push_str("},\"features\":[");
    for (i, x) in r.features.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&num(f64::from(*x)));
    }
    out.push_str("]}");
}

/// A CSV cell, quoted when it holds a comma, a quote or a line break.
fn csv_cell(s: &str, out: &mut String) {
    if s.contains([',', '"', '\n', '\r']) {
        out.push('"');
        out.push_str(&s.replace('"', "\"\""));
        out.push('"');
    } else {
        out.push_str(s);
    }
}

/// One `export --format csv` row: entity, ts_ms, ts, kind, global, group, one column per field
/// (empty when not set), one per feature slot.
fn record_csv(spec: &ProjectSpec, r: &Rec, out: &mut String) {
    let _ = write!(out, "{},{},{},", r.tenant, r.ts, iso(r.ts));
    csv_cell(kind_name(spec, r.kind), out);
    let _ = write!(out, ",{},", r.global);
    if let Some(g) = r.group {
        let _ = write!(out, "{g}");
    }
    for (_, v) in decoded_fields(spec, r) {
        out.push(',');
        if let Some((s, _)) = v {
            csv_cell(&s, out);
        }
    }
    for x in &r.features {
        out.push(',');
        out.push_str(&num(f64::from(*x)));
    }
    out.push('\n');
}

/// Call `f` on every record of the tape in `dir`, shard by shard in name order, without
/// holding more than one shard; `f` returns `false` to stop.
fn each_record(
    dir: &str,
    obs_dim: usize,
    mut f: impl FnMut(&Rec) -> Result<bool, String>,
) -> Result<(), String> {
    let files = tape_files(dir)?;
    let mut r = Rec {
        tenant: 0,
        group: None,
        global: false,
        kind: 0,
        ts: 0,
        features: vec![0.0; obs_dim],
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

/// `export --all` / `--format json|jsonl|csv`: every record (or `--sample N`, evenly spaced),
/// streamed shard by shard to `--out FILE` or stdout. `json` is `export`'s object; `jsonl` is
/// a `{"feature_names":[..]}` line, then one record per line; `csv` is a header row, then one
/// row per record. With `--out`, prints a summary; on stdout the records are the output.
fn export_stream(args: &[String]) -> Result<String, String> {
    let spec = load_spec(args)?;
    let dir = opt(args, "--tape").ok_or("--tape <dir> is required")?;
    let format = opt(args, "--format").unwrap_or_else(|| "json".into());
    if !matches!(format.as_str(), "json" | "jsonl" | "csv") {
        return Err(format!("--format is json, jsonl or csv, not `{format}`"));
    }
    let obs_dim = spec.events.obs_dim as usize;
    // `(total, k)`: `--sample` keeps record `j * total / k` for `j < k`, so count first.
    let sample = if args.iter().any(|a| a == "--all") {
        None
    } else {
        let mut total = 0usize;
        each_record(&dir, obs_dim, |_| {
            total += 1;
            Ok(true)
        })?;
        Some((total, opt_num(args, "--sample", 10usize)?.min(total)))
    };
    let out_path = opt(args, "--out");
    let mut sink: Box<dyn std::io::Write> = match &out_path {
        Some(p) => Box::new(std::fs::File::create(p).map_err(|e| format!("{p}: {e}"))?),
        None => Box::new(std::io::stdout().lock()),
    };
    let mut sink_w = |s: &str| -> Result<(), String> {
        match sink.write_all(s.as_bytes()) {
            Ok(()) => Ok(()),
            // A closed stdout (`| head`) just ends the output.
            Err(_) if out_path.is_none() => std::process::exit(0),
            Err(e) => Err(format!("{}: {e}", out_path.as_deref().unwrap_or("-"))),
        }
    };
    let names = feature_names(&spec.events);
    let mut buf = String::with_capacity(1024);
    match format.as_str() {
        "csv" => {
            buf.push_str("entity,ts_ms,ts,kind,global,group");
            for f in spec
                .events
                .fields
                .iter()
                .filter(|f| f.ty != FieldType::Text)
            {
                buf.push(',');
                csv_cell(&f.name, &mut buf);
            }
            for n in &names {
                buf.push(',');
                csv_cell(n, &mut buf);
            }
            buf.push('\n');
        }
        _ => {
            let quoted: Vec<String> = names.iter().map(|n| js(n)).collect();
            let _ = write!(buf, "{{\"feature_names\":[{}]", quoted.join(","));
            buf.push_str(if format == "json" {
                ",\"records\":["
            } else {
                "}\n"
            });
        }
    }
    // Small writes go through `buf`, flushed every 64 KiB.
    let mut written = 0usize;
    let mut i = 0usize;
    each_record(&dir, obs_dim, |r| {
        let keep = sample.is_none_or(|(total, k)| written < k && i == written * total / k);
        i += 1;
        if keep {
            match format.as_str() {
                "csv" => record_csv(&spec, r, &mut buf),
                "jsonl" => {
                    record_json(&spec, r, &mut buf);
                    buf.push('\n');
                }
                _ => {
                    if written > 0 {
                        buf.push(',');
                    }
                    record_json(&spec, r, &mut buf);
                }
            }
            written += 1;
            if buf.len() > 1 << 16 {
                sink_w(&buf)?;
                buf.clear();
            }
        }
        Ok(sample.is_none_or(|(_, k)| written < k))
    })?;
    if format == "json" {
        buf.push_str("]}\n");
    }
    sink_w(&buf)?;
    if sink.flush().is_err() && out_path.is_none() {
        std::process::exit(0);
    }
    drop(sink);
    match out_path {
        Some(p) => Ok(format!(
            "{{\"out\":{},\"format\":{},\"records\":{written}}}",
            js(&p),
            js(&format)
        )),
        // The records were the output.
        None => std::process::exit(0),
    }
}

// ------------------------------------------------------------------------------- champion

/// `--champion <file|dir>`: the checkpoint file and its bytes (a `ChampionStore` directory,
/// such as `champion pull` writes, resolves to its checkpoint).
fn read_champion(path: &str) -> Result<(String, Vec<u8>), String> {
    let file = if std::path::Path::new(path).is_dir() {
        watt_client::ChampionStore::open(path)
            .map_err(|e| format!("{path}: {e}"))?
            .champion_path()
    } else {
        path.into()
    };
    let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok((file.display().to_string(), bytes))
}

/// The spec the champion trained on (its input layout and heads, docs/INPUT_LAYOUT.md):
/// `--champion-spec <spec.json>`, else `<champion dir>/spec.json` (what `champion pull`
/// writes), else `tape` (the champion trained on the tape's own spec).
fn champion_spec_arg(args: &[String], tape: &ProjectSpec) -> Result<ProjectSpec, String> {
    let path = opt(args, "--champion-spec").or_else(|| {
        let dir = opt(args, "--champion")?;
        let p = std::path::Path::new(&dir).join("spec.json");
        p.is_file().then(|| p.display().to_string())
    });
    let Some(path) = path else {
        return Ok(tape.clone());
    };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    ProjectSpec::from_json(&text).map_err(|e| format!("{path}: {e}"))
}

/// `args` plus `--spec <dir>/spec.json` when `--spec` is not given and `--champion` is a
/// directory holding one (what `champion pull` writes).
fn with_champion_spec(args: &[String]) -> Vec<String> {
    let mut out = args.to_vec();
    if opt(args, "--spec").is_none() {
        if let Some(dir) = opt(args, "--champion") {
            let spec = std::path::Path::new(&dir).join("spec.json");
            if spec.is_file() {
                out.extend(["--spec".into(), spec.display().to_string()]);
            }
        }
    }
    out
}

/// `champion pull <project> [--model M] [--out DIR]`: the project's spec from Mission Control
/// (`GET /v1/projects/{p}/spec`) and its current champion from R2
/// (`<project>-<model>/champion/manifest.json`, lowercased, then the checkpoint it names),
/// sha256-verified and installed into a `ChampionStore` at `DIR` (default
/// `champions/<project>-<model>`) with, as `DIR/spec.json`, the spec the champion trained on
/// ([`champion_spec`]; the current spec, with a warning, when that is unknown). Read-only on R2: an
/// up-to-date `DIR` downloads nothing. R2 credentials: `WATT_R2_*` / `~/.config/watt/r2.env`,
/// else Watt's presigned reads with the API key.
fn champion_pull(args: &[String]) -> Result<String, String> {
    let p = pos(args, 0)?;
    let spec_text = get(&format!("/v1/projects/{p}/spec{}", model_q(args)))?;
    let spec = ProjectSpec::from_json(&spec_text).map_err(|e| format!("{p} spec: {e}"))?;
    let model = opt(args, "--model").unwrap_or_else(|| spec.model.clone());
    if !spec.model.eq_ignore_ascii_case(&model) {
        return Err(format!(
            "Mission Control returned the spec of model `{}`, not `{model}`",
            spec.model
        ));
    }
    let prefix = format!("{p}-{model}").to_ascii_lowercase();
    let dir = opt(args, "--out").unwrap_or_else(|| format!("champions/{prefix}"));
    let store = watt_client::ChampionStore::open(&dir).map_err(|e| format!("{dir}: {e}"))?;
    let path = store.champion_path();
    // `root`: where absolute keys (`blob_key`) live; `via`: the project's prefix under it.
    let (watcher, root) = match watt_client::R2Config::from_env() {
        Ok(r2) => {
            let root = format!("r2://{}", r2.bucket);
            (
                watt_client::R2ChampionWatcher::from_r2_config(r2, &prefix, store),
                root,
            )
        }
        Err(_) => (
            watt_client::R2ChampionWatcher::from_watt_config(
                &WattConfig::from_env(Some("watt-rl"))?,
                &prefix,
                store,
            ),
            "watt presign".to_string(),
        ),
    };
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
    // The spec the champion trained on, else (with a warning) the project's current one.
    let current = spec;
    let (spec, spec_version, warning) = match champion_spec(p, &current.model, m.generation) {
        Ok((s, v)) => (s, Some(v), None),
        Err(w) => {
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
    // The checkpoint must load against its own spec and serve the project's current tape
    // layout (`bench` / `predict` load it the same way).
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let loads = watt_rl_sdk::mind::Mind::new(&current, &spec, &bytes, 1).map(|_| ());
    let mut out = format!(
        "{{\"project\":{},\"model\":{},\"generation\":{},\"sha256\":{},\"bytes\":{},\"path\":{},\"spec\":{},\"spec_version\":{},\"dir\":{},\"source\":{},\"from\":{},\"published\":\"{}\",\"lockbox_score\":{},\"downloaded\":{downloaded},\"loads\":{}",
        js(p),
        js(&spec.model),
        m.generation,
        js(&m.sha256),
        bytes.len(),
        js(&path.display().to_string()),
        js(&spec_path.display().to_string()),
        spec_version.as_deref().map_or_else(|| "null".into(), js),
        js(&dir),
        js(&m.source),
        js(&m.blob_key.as_ref().map_or_else(
            || format!("{via}/{}", m.artifact_key),
            |b| format!("{root}/{b}")
        )),
        iso(i64::try_from(m.published_at_ms).unwrap_or(0)),
        num(m.lockbox_score),
        loads.is_ok()
    );
    if let Err(e) = loads {
        let _ = write!(out, ",\"load_error\":{}", js(&e.to_string()));
    }
    if let Some(w) = warning {
        let _ = write!(out, ",\"warning\":{}", js(&w));
    }
    out.push('}');
    Ok(out)
}

/// The spec the champion of generation `generation` trained on: the `spec_version` of its live
/// promoted ledger row (`incumbents` over `/v1/projects/{p}/experiments?model=`; a row of that
/// generation first, else the newest), served by `GET /v1/projects/{p}/spec?version=<id>`, with
/// that id. `Err`: why it could not be had.
fn champion_spec(p: &str, model: &str, generation: u64) -> Result<(ProjectSpec, String), String> {
    let rows = parse_ledger_rows(&get(&format!(
        "/v1/projects/{p}/experiments?model={model}"
    ))?)
    .map_err(|e| format!("{p} ledger: {e}"))?;
    let mut live = watt_rl_sdk::wire::incumbents(p, model, &rows);
    live.sort_by_key(|r| {
        (
            r.generation != Some(generation),
            std::cmp::Reverse((r.generation, r.experiment_seq)),
        )
    });
    let Some(row) = live.first() else {
        return Err(format!("{p}/{model}: no live promoted ledger row"));
    };
    let Some(v) = live
        .iter()
        .filter(|r| r.generation == row.generation)
        .find_map(|r| r.spec_version.clone())
    else {
        return Err(format!(
            "the champion's ledger row (generation {}) has no spec_version",
            row.generation.unwrap_or(0)
        ));
    };
    let text = get(&format!("/v1/projects/{p}/spec?version={v}"))
        .map_err(|e| format!("spec version {v}: {e}"))?;
    let spec = ProjectSpec::from_json(&text).map_err(|e| format!("spec version {v}: {e}"))?;
    Ok((spec, v))
}

// ------------------------------------------------------------------------------- predict

/// A head of the champion, resolved once.
enum PredHead {
    Outcome(watt_rl_sdk::mind::Head, ValueType, usize),
    Act(watt_rl_sdk::mind::Act, usize),
    Rank(watt_rl_sdk::mind::Head),
}

/// Per-head `(predictions, labels)` for `predict --summary`.
#[derive(Default)]
struct HeadRows {
    preds: Vec<f32>,
    ys: Vec<f32>,
    choices: Vec<u16>,
    logged: Vec<watt_rl_sdk::schema::score::ActLabel>,
    /// Factored acts: the champion's choice per factor and the logged decision, per row.
    factored: Vec<(Vec<u16>, watt_rl_sdk::schema::score::FactoredActLabel)>,
    groups: Vec<u64>,
    /// Logged-choice ranks: `(tape position, score)` of every scored candidate.
    at: Vec<(usize, f32)>,
}

/// An act's best choice per factor (one for a flat act) from `choose`'s scores, and the
/// policy probabilities, renormalised within each factor.
fn act_pred(spec: &ProjectSpec, a: usize, scores: &[f32], probs: &mut [f32]) -> Vec<u16> {
    let def = &spec.acts[a];
    let widths: Vec<usize> = if def.factors.is_empty() {
        vec![def.choices.len()]
    } else {
        def.factors.iter().map(|f| f.choices.len()).collect()
    };
    let mut at = 0usize;
    let mut best = Vec::with_capacity(widths.len());
    for w in widths {
        let (s, p) = (&scores[at..at + w], &mut probs[at..at + w]);
        let arg = (0..w).fold(0, |b, i| if s[i] > s[b] { i } else { b });
        best.push(u16::try_from(arg).unwrap_or(0));
        let z: f32 = p.iter().sum();
        if z > 0.0 {
            p.iter_mut().for_each(|x| *x /= z);
        }
        at += w;
    }
    best
}

/// `predict --tape <dir> --spec <spec.json> --champion <file|dir>`: replay the whole tape
/// through `Mind` (tape order, global events into the global tier) and print, per entity
/// event, every head's champion output after that event next to the event's label under the
/// spec (`CompiledSpec::tape_labels`). `--entity ID` keeps one entity's rows, `--limit N`
/// (100; 0 = all) caps them. `--summary`: per-head metrics instead, the training scorers on the
/// labelled rows (AUC for bool outcomes, negative MAE for numbers, the IPS `act_value` of the
/// champion's choices for acts, NDCG for ranks; the IPS value of its argmax picks for a rank
/// with a logged `chosen` field).
fn predict(args: &[String]) -> Result<String, String> {
    let args = with_champion_spec(args);
    let t = load(&args)?;
    let (file, bytes) =
        read_champion(&opt(&args, "--champion").ok_or("--champion <file|dir> is required")?)?;
    let spec = &t.spec.spec;
    let champion_spec = champion_spec_arg(&args, spec)?;
    let mind = watt_rl_sdk::mind::Mind::new(spec, &champion_spec, &bytes, t.entities.len().max(1))
        .map_err(|e| e.to_string())?;
    let only = opt(&args, "--entity")
        .map(|raw| {
            raw.rsplit('=')
                .next()
                .unwrap_or(&raw)
                .parse::<u64>()
                .map(watt_rl_sdk::mind::tenant_id)
                .map_err(|_| format!("--entity is the numeric entity id, not `{raw}`"))
        })
        .transpose()?;
    let summary = args.iter().any(|a| a == "--summary");
    let limit: usize = opt_num(&args, "--limit", 100)?;
    let names = spec.head_names();
    let types = t.spec.outcome_types();
    let mut heads = Vec::with_capacity(names.len());
    for (k, name) in names.iter().enumerate() {
        let missing = || format!("the champion has no head `{name}`");
        heads.push(if k < spec.outcomes.len() {
            PredHead::Outcome(
                mind.head(name).ok_or_else(missing)?,
                types[k],
                spec.outcomes[k].quantiles.len(),
            )
        } else if k < spec.outcomes.len() + spec.acts.len() {
            PredHead::Act(mind.act(name).ok_or_else(missing)?, k - spec.outcomes.len())
        } else {
            PredHead::Rank(mind.head(name).ok_or_else(missing)?)
        });
    }
    let tev: Vec<TapeEvent<'_>> = t
        .recs
        .iter()
        .map(|r| TapeEvent {
            tenant: r.tenant,
            group: r.group,
            global: r.global,
            event: slot(&t, r),
        })
        .collect();
    let labels = t.spec.tape_labels(&tev, t.end_ms);
    let sets: Vec<Vec<Option<usize>>> = (0..spec.ranks.len())
        .map(|i| t.spec.rank_sets(i, &tev))
        .collect();
    let width = spec.acts.iter().map(|a| a.width()).max().unwrap_or(0);
    let qmax = spec
        .outcomes
        .iter()
        .map(|o| o.quantiles.len())
        .max()
        .unwrap_or(0);
    let (mut scores, mut probs, mut qs) =
        (vec![0.0f32; width], vec![0.0f32; width], vec![0.0f32; qmax]);
    let mut acc: Vec<HeadRows> = names.iter().map(|_| HeadRows::default()).collect();
    let (mut rows, mut shown, mut replayed) = (String::new(), 0usize, 0usize);
    for (i, r) in t.recs.iter().enumerate() {
        let ev = SlotRow {
            entity: u64::from(r.tenant),
            group: r.group,
            global: r.global,
            ts: r.ts,
            kind: r.kind,
            features: &r.features,
        };
        mind.observe(&ev).map_err(|e| e.to_string())?;
        replayed += 1;
        if r.global || only.is_some_and(|e| e != r.tenant) {
            continue;
        }
        let entity = ev.entity;
        if summary {
            for (k, (h, l)) in heads.iter().zip(&labels).enumerate() {
                let a = &mut acc[k];
                match (h, l) {
                    (PredHead::Outcome(hd, ..), HeadLabels::Outcome(v)) => {
                        if let (Some(y), Some(p)) = (v[i], mind.p(*hd, entity)) {
                            a.preds.push(p);
                            a.ys.push(y);
                        }
                    }
                    (PredHead::Rank(hd), HeadLabels::Rank(v)) => {
                        let set = sets[k - spec.outcomes.len() - spec.acts.len()][i];
                        if let (Some(_), Some(p)) = (set, mind.p(*hd, entity)) {
                            a.at.push((i, p));
                        }
                        if let (Some(y), Some(g), Some(p)) = (v[i], set, mind.p(*hd, entity)) {
                            a.preds.push(p);
                            a.ys.push(y);
                            a.groups.push(g as u64);
                        }
                    }
                    (PredHead::Act(act, ai), HeadLabels::Act(v)) => {
                        if let (Some(y), Some(_)) = (v[i], mind.choose(*act, entity, &mut scores)) {
                            let _ = mind.probs(*act, entity, &mut probs);
                            a.choices.push(act_pred(spec, *ai, &scores, &mut probs)[0]);
                            a.logged.push(y);
                        }
                    }
                    (PredHead::Act(act, ai), HeadLabels::FactoredAct(v)) => {
                        let Some(y) = &v[i] else { continue };
                        if mind.choose(*act, entity, &mut scores).is_none() {
                            continue;
                        }
                        let _ = mind.probs(*act, entity, &mut probs);
                        let best = act_pred(spec, *ai, &scores, &mut probs);
                        // Per-factor IPS (`factored_value`), never the joint index.
                        a.factored.push((best, y.clone()));
                    }
                    _ => {}
                }
            }
            continue;
        }
        if limit > 0 && shown >= limit {
            continue;
        }
        if shown > 0 {
            rows.push(',');
        }
        shown += 1;
        let _ = write!(
            rows,
            "{{\"entity\":{},\"ts_ms\":{},\"ts\":\"{}\",\"kind\":{}",
            r.tenant,
            r.ts,
            iso(r.ts),
            js(kind_name(spec, r.kind))
        );
        for (k, (h, l)) in heads.iter().zip(&labels).enumerate() {
            let pred = match h {
                PredHead::Outcome(hd, _, nq) => mind.p(*hd, entity).map(|p| {
                    match mind.quantiles(*hd, entity, &mut qs).filter(|_| *nq > 0) {
                        Some(n) => {
                            let q: Vec<String> = qs[..n.min(qs.len())]
                                .iter()
                                .map(|x| num(f64::from(*x)))
                                .collect();
                            format!(
                                "{{\"value\":{},\"quantiles\":[{}]}}",
                                num(f64::from(p)),
                                q.join(",")
                            )
                        }
                        None => num(f64::from(p)),
                    }
                }),
                PredHead::Rank(hd) => mind.p(*hd, entity).map(|p| num(f64::from(p))),
                PredHead::Act(act, ai) => mind.choose(*act, entity, &mut scores).map(|_| {
                    let _ = mind.probs(*act, entity, &mut probs);
                    let best = act_pred(spec, *ai, &scores, &mut probs);
                    let def = &spec.acts[*ai];
                    let all: Vec<&String> = if def.factors.is_empty() {
                        def.choices.iter().collect()
                    } else {
                        def.factors.iter().flat_map(|f| &f.choices).collect()
                    };
                    let p: Vec<String> = all
                        .iter()
                        .zip(&probs)
                        .map(|(c, x)| format!("{}:{}", js(c), num(f64::from(*x))))
                        .collect();
                    let key = if def.factors.is_empty() {
                        "choice"
                    } else {
                        "choices"
                    };
                    format!(
                        "{{\"{key}\":{},\"probs\":{{{}}}}}",
                        choice_names(spec, *ai, &best),
                        p.join(",")
                    )
                }),
            };
            let label = match l {
                HeadLabels::Outcome(v) | HeadLabels::Rank(v) => v[i].map(|x| num(x.into())),
                HeadLabels::Act(v) => v[i].map(|a| {
                    format!(
                        "{{\"choice\":{},\"reward\":{}}}",
                        choice_names(spec, k - spec.outcomes.len(), &[a.choice]),
                        num(a.reward.into())
                    )
                }),
                HeadLabels::FactoredAct(v) => v[i].as_ref().map(|a| {
                    format!(
                        "{{\"choices\":{},\"reward\":{}}}",
                        choice_names(spec, k - spec.outcomes.len(), &a.choices),
                        num(a.reward.into())
                    )
                }),
            };
            let _ = write!(
                rows,
                ",{}:{},{}:{}",
                js(names[k]),
                pred.unwrap_or_else(|| "null".into()),
                js(&format!("{}.label", names[k])),
                label.unwrap_or_else(|| "null".into())
            );
        }
        rows.push('}');
    }
    if !summary {
        return Ok(format!(
            "{{\"champion\":{},\"events\":{replayed},\"shown\":{shown},\"rows\":[{rows}]}}",
            js(&file)
        ));
    }
    let mut out = format!(
        "{{\"champion\":{},\"events\":{replayed},\"heads\":[",
        js(&file)
    );
    for (k, (h, a)) in heads.iter().zip(&acc).enumerate() {
        let (metric, labelled, value) = match h {
            PredHead::Outcome(_, ValueType::Bool, _) => (
                "auc",
                a.ys.len(),
                watt_rl_sdk::schema::score::outcome_metric(ValueType::Bool, &a.preds, &a.ys),
            ),
            PredHead::Outcome(_, ValueType::Number, _) => (
                "neg_mae",
                a.ys.len(),
                watt_rl_sdk::schema::score::outcome_metric(ValueType::Number, &a.preds, &a.ys),
            ),
            PredHead::Act(_, ai) if !spec.acts[*ai].factors.is_empty() => {
                let (cs, ls): (Vec<&[u16]>, Vec<_>) =
                    a.factored.iter().map(|(c, l)| (c.as_slice(), l)).unzip();
                (
                    "act_value",
                    watt_rl_sdk::schema::score::factored_rows(&ls) as usize,
                    watt_rl_sdk::schema::score::factored_value(&cs, &ls),
                )
            }
            PredHead::Act(..) => (
                "act_value",
                a.logged.len(),
                watt_rl_sdk::schema::score::act_value(&a.choices, &a.logged),
            ),
            PredHead::Rank(_) => {
                let r = k - spec.outcomes.len() - spec.acts.len();
                match (spec.ranks[r].chosen.is_some(), &labels[k]) {
                    (true, HeadLabels::Rank(v)) => {
                        // IPS value of the champion's argmax pick per set, on the shown rows.
                        let (mut sc, mut ys) = (vec![f32::NAN; tev.len()], vec![None; tev.len()]);
                        for &(i, p) in &a.at {
                            (sc[i], ys[i]) = (p, v[i]);
                        }
                        let (value, _) = t.spec.rank_value(r, &tev, &ys, &sc);
                        ("act_value", a.ys.len(), value)
                    }
                    _ => (
                        "ndcg",
                        a.ys.len(),
                        watt_rl_sdk::schema::score::ndcg(&a.preds, &a.ys, &a.groups, 0),
                    ),
                }
            }
        };
        if k > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"head\":{},\"metric\":\"{metric}\",\"labelled\":{labelled},\"value\":{}",
            js(names[k]),
            num(value)
        );
        if let PredHead::Act(..) = h {
            // The logged policy's mean reward, for scale.
            let mean = if a.factored.is_empty() {
                a.logged.iter().map(|l| f64::from(l.reward)).sum::<f64>()
                    / a.logged.len().max(1) as f64
            } else {
                let ls: Vec<_> = a.factored.iter().map(|(_, l)| l).collect();
                watt_rl_sdk::schema::score::factored_live_value(&ls)
            };
            let _ = write!(out, ",\"logged_mean_reward\":{}", num(mean));
        }
        out.push('}');
    }
    out.push_str("]}");
    Ok(out)
}

// ------------------------------------------------------------------------------- tape filter

/// `--since` / `--until`: ms since the epoch, or a UTC date `YYYY-MM-DD[THH:MM[:SS[.mmm]]][Z]`.
fn parse_time(flag: &str, v: &str) -> Result<i64, String> {
    if let Ok(ms) = v.parse::<i64>() {
        return Ok(ms);
    }
    let bad = || {
        format!("{flag} needs ms since the epoch or a UTC date YYYY-MM-DD[THH:MM:SSZ], not `{v}`")
    };
    let s = v.strip_suffix('Z').unwrap_or(v);
    let (date, time) = s.split_once('T').unwrap_or((s, ""));
    let num = |x: &str| x.parse::<i64>().map_err(|_| bad());
    let d = date.split('-').map(num).collect::<Result<Vec<_>, _>>()?;
    let [y, m, day] = d[..] else {
        return Err(bad());
    };
    let (hms, frac) = time.split_once('.').unwrap_or((time, ""));
    let t = if hms.is_empty() {
        Vec::new()
    } else {
        hms.split(':').map(num).collect::<Result<Vec<_>, _>>()?
    };
    let milli = if frac.is_empty() { 0 } else { num(frac)? };
    let ok = (1..=12).contains(&m)
        && (1..=31).contains(&day)
        && t.len() <= 3
        && t.iter()
            .zip([24, 60, 60])
            .all(|(x, hi)| (0..hi).contains(x))
        && frac.len() <= 3
        && (frac.is_empty() || !hms.is_empty());
    if !ok {
        return Err(bad());
    }
    // Howard Hinnant's days_from_civil (the inverse of `iso`).
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + day - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    let unit = [3_600_000, 60_000, 1000];
    let ms: i64 = t.iter().zip(unit).map(|(x, u)| x * u).sum();
    Ok(days * 86_400_000 + ms + milli * 10_i64.pow(3 - frac.len() as u32))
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

/// A rewritten tape (`tape filter`, `tape map`) never goes over its source.
fn check_out(tape: &str, out: &str) -> Result<(), String> {
    let same = std::path::Path::new(out)
        .canonicalize()
        .ok()
        .is_some_and(|d| std::path::Path::new(tape).canonicalize().ok() == Some(d));
    if same {
        return Err(format!(
            "--out must be a different directory from --tape (both are `{tape}`)"
        ));
    }
    Ok(())
}

/// Make `out` the destination of a rewritten tape: created, its earlier `.wt02` shards removed,
/// the spec copied in as `spec.json`.
fn clear_out(out: &str, spec_path: &str) -> Result<std::path::PathBuf, String> {
    let dst = std::path::PathBuf::from(out);
    std::fs::create_dir_all(&dst).map_err(|e| format!("create {out}: {e}"))?;
    for p in tape_files(out)? {
        std::fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
    }
    let spec_out = dst.join("spec.json");
    let same = std::path::Path::new(spec_path).canonicalize().ok() == spec_out.canonicalize().ok();
    if !same {
        std::fs::copy(spec_path, &spec_out).map_err(|e| format!("{}: {e}", spec_out.display()))?;
    }
    Ok(dst)
}

/// Write the shard `dst/<src's name>`: `fill` puts each `WT02` record, in order.
fn write_shard(
    dst: &std::path::Path,
    src: &std::path::Path,
    fill: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String>,
) -> Result<(), String> {
    let path = dst.join(src.file_name().unwrap_or_default());
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let file = std::fs::File::create(&path).map_err(err)?;
    let mut w = watt_rl_sdk::tape::Wt02ShardWriter::with_header(file, true).map_err(err)?;
    fill(&mut |r| w.write_raw_record(r).map_err(err))?;
    w.finish().map_err(err)?;
    Ok(())
}

/// The steps of `tape filter`, in the order they run.
const FILTER_STEPS: [&str; 6] = ["dedupe", "where", "drop_entity", "since", "until", "sample"];

/// `tape filter`: a cleaned copy of a tape. Each shard's kept records are copied byte for byte
/// into a shard of the same name under `--out` (its time bucket unchanged; a shard left empty
/// is not written; earlier `.wt02` files there are replaced), with `spec.json`. Steps, in order:
/// `--dedupe` (the tape builder's [`watt_client::DupeKey`]: the first of exact duplicates
/// stays), `--where` / `--kind` (a record matching any pattern stays), `--drop-entity`,
/// `--since` (inclusive), `--until` (exclusive), `--sample N` / `--fraction F` (N, or a share F
/// of the remaining entities, each with its whole stream, ranked by a `--seed`ed hash). Global
/// records are never dropped by entity or sampling. Reports records in, kept and dropped per
/// step.
fn tape_filter(args: &[String]) -> Result<String, String> {
    let spec_path = opt(args, "--spec").ok_or("--spec <spec.json> is required")?;
    let spec = load_spec(args)?;
    let schema = &spec.events;
    let dir = opt(args, "--tape").ok_or("--tape <dir> is required")?;
    let out = opt(args, "--out").ok_or("--out <dir> is required: where the filtered tape goes")?;
    let values = |name: &str| {
        args.windows(2)
            .filter(|w| w[0] == name)
            .map(|w| w[1].clone())
            .collect::<Vec<_>>()
    };
    let mut patterns = Vec::new();
    for w in values("--where") {
        patterns.push(
            schema
                .check_pattern_text(&w)
                .map_err(|e| format!("--where `{w}`: {e}"))?,
        );
    }
    for k in values("--kind").iter().flat_map(|v| v.split(',')) {
        patterns.push(
            schema
                .check_pattern_text(k)
                .map_err(|e| format!("--kind `{k}`: {e}"))?,
        );
    }
    let mut drop_entities = std::collections::HashSet::new();
    for id in values("--drop-entity").iter().flat_map(|v| v.split(',')) {
        let e: u64 = id
            .trim()
            .parse()
            .map_err(|_| format!("--drop-entity needs numeric entity ids, not `{id}`"))?;
        drop_entities.insert(watt_rl_sdk::mind::tenant_id(e));
    }
    let since = opt(args, "--since")
        .map(|v| parse_time("--since", &v))
        .transpose()?;
    let until = opt(args, "--until")
        .map(|v| parse_time("--until", &v))
        .transpose()?;
    let sample: Option<usize> = opt(args, "--sample")
        .map(|v| {
            v.parse()
                .map_err(|_| format!("--sample needs a count, not `{v}`"))
        })
        .transpose()?;
    let fraction: Option<f64> = opt(args, "--fraction")
        .map(|v| match v.parse::<f64>() {
            Ok(f) if f > 0.0 && f <= 1.0 => Ok(f),
            _ => Err(format!("--fraction needs a share in (0, 1], not `{v}`")),
        })
        .transpose()?;
    if sample.is_some() && fraction.is_some() {
        return Err("--sample N or --fraction F, not both".into());
    }
    let seed: u64 = opt_num(args, "--seed", 0)?;
    let dedupe = args.iter().any(|a| a == "--dedupe");
    let active = [
        dedupe,
        !patterns.is_empty(),
        !drop_entities.is_empty(),
        since.is_some(),
        until.is_some(),
        sample.is_some() || fraction.is_some(),
    ];
    check_out(&dir, &out)?;
    let files = tape_files(&dir)?;
    let shards = files
        .iter()
        .map(|f| std::fs::read(f).map_err(|e| format!("{}: {e}", f.display())))
        .collect::<Result<Vec<_>, _>>()?;
    let obs_dim = schema.obs_dim as usize;
    let mut obs = vec![0.0f32; obs_dim];
    let mut key = watt_client::DupeKey::with_capacity(obs_dim);
    let mut seen = std::collections::HashSet::new();
    let mut dropped = [0usize; FILTER_STEPS.len()];
    let (mut n_in, mut entities_in) = (0usize, std::collections::BTreeSet::new());
    // (shard, raw record, tenant, global) of every record that survives the per-record steps.
    let mut kept: Vec<(usize, &[u8], u32, bool)> = Vec::new();
    for (fi, bytes) in shards.iter().enumerate() {
        let mut r = Wt02ShardReader::new(bytes).map_err(|e| e.to_string())?;
        while let Some(raw) = r.next_raw() {
            let raw = raw.map_err(|e| e.to_string())?;
            let rec = TapeRecordRef::decode(raw).map_err(|e| e.to_string())?;
            n_in += 1;
            if !rec.is_global() {
                entities_in.insert(rec.tenant_id);
            }
            let step = if dedupe
                && !seen.insert(key.of(
                    (
                        rec.is_global(),
                        u64::from(rec.tenant_id),
                        rec.group_id(),
                        rec.stream_id,
                        rec.ts_ms,
                    ),
                    (0..).map_while(|i| rec.feature(i)),
                    rec.emb_i8_raw().map(|(s, q)| (s, q.iter().copied())),
                )) {
                Some(0)
            } else if !patterns.is_empty() && {
                let k = rec.copy_features_into(&mut obs);
                obs[k..].fill(0.0);
                let ev = SlotEvent {
                    schema,
                    kind: rec.stream_id,
                    ts_ms: rec.ts_ms,
                    features: &obs,
                };
                !patterns.iter().any(|p| p.matches(&ev))
            } {
                Some(1)
            } else if !rec.is_global() && drop_entities.contains(&rec.tenant_id) {
                Some(2)
            } else if since.is_some_and(|s| rec.ts_ms < s) {
                Some(3)
            } else if until.is_some_and(|u| rec.ts_ms >= u) {
                Some(4)
            } else {
                None
            };
            match step {
                Some(s) => dropped[s] += 1,
                None => kept.push((fi, raw, rec.tenant_id, rec.is_global())),
            }
        }
    }
    if active[5] {
        let mut ents: Vec<u32> = kept.iter().filter(|r| !r.3).map(|r| r.2).collect();
        ents.sort_unstable();
        ents.dedup();
        let rank = |e: &u32| {
            let mut b = [0u8; 12];
            b[..8].copy_from_slice(&seed.to_le_bytes());
            b[8..].copy_from_slice(&e.to_le_bytes());
            watt_rl_sdk::fnv1a_64(&b)
        };
        ents.sort_by_cached_key(rank);
        let n =
            sample.unwrap_or_else(|| (fraction.unwrap_or(1.0) * ents.len() as f64).ceil() as usize);
        ents.truncate(n);
        ents.sort_unstable();
        let before = kept.len();
        kept.retain(|r| r.3 || ents.binary_search(&r.2).is_ok());
        dropped[5] = before - kept.len();
    }
    if kept.is_empty() {
        return Err(format!(
            "every one of the {n_in} records was dropped; nothing written"
        ));
    }
    let dst = clear_out(&out, &spec_path)?;
    let mut written = 0usize;
    for (fi, f) in files.iter().enumerate() {
        if !kept.iter().any(|r| r.0 == fi) {
            continue;
        }
        write_shard(&dst, f, |put| {
            kept.iter().filter(|r| r.0 == fi).try_for_each(|r| put(r.1))
        })?;
        written += 1;
    }
    let mut n = n_in;
    let steps: Vec<String> = FILTER_STEPS
        .iter()
        .zip(dropped)
        .zip(active)
        .filter(|(_, on)| *on)
        .map(|((name, d), _)| {
            let s = format!(
                "{{\"step\":\"{name}\",\"in\":{n},\"kept\":{},\"dropped\":{d}}}",
                n - d
            );
            n -= d;
            s
        })
        .collect();
    let entities_out = kept
        .iter()
        .filter(|r| !r.3)
        .map(|r| r.2)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    Ok(format!(
        "{{\"out\":{},\"records_in\":{n_in},\"records_out\":{},\"entities_in\":{},\"entities_out\":{entities_out},\"shards_in\":{},\"shards_out\":{written},\"steps\":[{}]}}",
        js(&out),
        kept.len(),
        entities_in.len(),
        files.len(),
        steps.join(",")
    ))
}

// ------------------------------------------------------------------------------- tape map

/// `--log`'s floor: `ln(max(x, LOG_EPS))`, so zeros and negatives stay finite.
const LOG_EPS: f64 = 1e-9;

/// The flags of `tape map`, each taking one value; they run in command-line order.
const MAP_OPS: [&str; 9] = [
    "--clamp",
    "--winsorize",
    "--scale",
    "--log",
    "--symlog",
    "--fill",
    "--rename-kind",
    "--merge-kinds",
    "--derive",
];

/// The field a value op rewrites: a field index, on records of one kind (`Kind.field`) or all.
#[derive(Clone, Copy)]
struct MapTarget {
    field: usize,
    kind: Option<u16>,
}

/// A `--derive` expression over fields of the same event (invariant 1: no lookback, no other
/// event: the grammar has no way to name one).
enum Expr {
    Num(f64),
    Field(usize),
    Neg(Box<Expr>),
    Bin(u8, Box<Expr>, Box<Expr>),
    Call(&'static str, Vec<Expr>),
}

impl Expr {
    fn eval(&self, vals: &[MapVal]) -> f64 {
        match self {
            Self::Num(x) => *x,
            Self::Field(i) => match vals[*i] {
                MapVal::Num(x) => x,
                MapVal::Cat(_) => f64::NAN,
            },
            Self::Neg(e) => -e.eval(vals),
            Self::Bin(op, a, b) => {
                let (a, b) = (a.eval(vals), b.eval(vals));
                match op {
                    b'+' => a + b,
                    b'-' => a - b,
                    b'*' => a * b,
                    _ => a / b,
                }
            }
            Self::Call(f, args) => {
                let x = args[0].eval(vals);
                match *f {
                    "min" => x.min(args[1].eval(vals)),
                    "max" => x.max(args[1].eval(vals)),
                    "abs" => x.abs(),
                    _ => x.max(LOG_EPS).ln(),
                }
            }
        }
    }
}

/// `(name, arity)` of `--derive`'s functions.
const DERIVE_FNS: [(&str, usize); 4] = [("min", 2), ("max", 2), ("abs", 1), ("log", 1)];

/// A tiny recursive-descent parser for `--derive`: field refs, numbers, `+ - * /`, unary
/// minus, parentheses, `min(a, b)`, `max(a, b)`, `abs(a)`, `log(a)`.
struct ExprParser<'a> {
    s: &'a [u8],
    i: usize,
    schema: &'a watt_rl_sdk::schema::spec::EventSchema,
}

impl ExprParser<'_> {
    fn ws(&mut self) {
        while self.s.get(self.i).is_some_and(u8::is_ascii_whitespace) {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }
    fn eat(&mut self, c: u8) -> bool {
        let hit = self.peek() == Some(c);
        self.i += usize::from(hit);
        hit
    }
    fn expr(&mut self) -> Result<Expr, String> {
        let mut e = self.term()?;
        while let Some(op @ (b'+' | b'-')) = self.peek() {
            self.i += 1;
            e = Expr::Bin(op, Box::new(e), Box::new(self.term()?));
        }
        Ok(e)
    }
    fn term(&mut self) -> Result<Expr, String> {
        let mut e = self.unary()?;
        while let Some(op @ (b'*' | b'/')) = self.peek() {
            self.i += 1;
            e = Expr::Bin(op, Box::new(e), Box::new(self.unary()?));
        }
        Ok(e)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if self.eat(b'-') {
            return Ok(Expr::Neg(Box::new(self.unary()?)));
        }
        self.atom()
    }
    fn atom(&mut self) -> Result<Expr, String> {
        let start = self.i;
        match self.peek() {
            Some(b'(') => {
                self.i += 1;
                let e = self.expr()?;
                if !self.eat(b')') {
                    return Err(format!("expected `)` at byte {}", self.i));
                }
                Ok(e)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let st = self.i;
                while self
                    .s
                    .get(self.i)
                    .is_some_and(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E'))
                {
                    self.i += 1;
                }
                let t = String::from_utf8_lossy(&self.s[st..self.i]);
                t.parse()
                    .map(Expr::Num)
                    .map_err(|_| format!("`{t}` is not a number"))
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let st = self.i;
                while self
                    .s
                    .get(self.i)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
                {
                    self.i += 1;
                }
                let name = String::from_utf8_lossy(&self.s[st..self.i]).into_owned();
                match self.s.get(self.i) {
                    Some(b'.' | b'[') => Err(format!(
                        "`{name}{}..`: a derive reads fields of the same event only, by bare \
                         name; no other event, kind or lookback (invariant 1: no hand features \
                         across events)",
                        char::from(self.s[self.i])
                    )),
                    _ if self.peek() == Some(b'(') => {
                        self.i += 1;
                        let Some(&(f, arity)) = DERIVE_FNS.iter().find(|f| f.0 == name) else {
                            return Err(format!(
                                "unknown function `{name}`: the functions are min, max, abs and \
                                 log, over fields of the same event (no lookback, invariant 1)"
                            ));
                        };
                        let mut args = vec![self.expr()?];
                        while self.eat(b',') {
                            args.push(self.expr()?);
                        }
                        if !self.eat(b')') || args.len() != arity {
                            return Err(format!("`{f}` takes {arity} argument(s): `{f}(..)`"));
                        }
                        Ok(Expr::Call(f, args))
                    }
                    _ => {
                        let i = self
                            .schema
                            .fields
                            .iter()
                            .position(|f| f.name == name)
                            .ok_or_else(|| {
                                format!(
                                    "unknown field `{name}`; {}",
                                    fields_of(self.schema, &[FieldType::Number, FieldType::Bool])
                                )
                            })?;
                        if !matches!(
                            self.schema.fields[i].ty,
                            FieldType::Number | FieldType::Bool
                        ) {
                            return Err(format!(
                                "`{name}` is a {} field; a derive reads number and bool fields ({})",
                                self.schema.fields[i].ty.as_str(),
                                fields_of(self.schema, &[FieldType::Number, FieldType::Bool])
                            ));
                        }
                        Ok(Expr::Field(i))
                    }
                }
            }
            _ => Err(format!(
                "unexpected `{}` at byte {start}",
                String::from_utf8_lossy(self.s.get(self.i..).unwrap_or_default())
            )),
        }
    }
}

/// Parse a `--derive` expression; it must use all of its text.
fn parse_expr(text: &str, schema: &watt_rl_sdk::schema::spec::EventSchema) -> Result<Expr, String> {
    let mut p = ExprParser {
        s: text.as_bytes(),
        i: 0,
        schema,
    };
    let e = p.expr()?;
    if p.peek().is_some() {
        return Err(format!("unexpected `{}` at byte {}", &text[p.i..], p.i));
    }
    Ok(e)
}

/// `number fields: `a`, `b`` (the names a field error lists), for the given types.
fn fields_of(schema: &watt_rl_sdk::schema::spec::EventSchema, tys: &[FieldType]) -> String {
    let names: Vec<String> = schema
        .fields
        .iter()
        .filter(|f| tys.contains(&f.ty))
        .map(|f| format!("`{}`", f.name))
        .collect();
    let what: Vec<&str> = tys.iter().map(|t| t.as_str()).collect();
    format!(
        "{} fields: {}",
        what.join("/"),
        if names.is_empty() {
            "none".into()
        } else {
            names.join(", ")
        }
    )
}

/// One `tape map` op.
enum MapKind {
    Clamp(f64, f64),
    /// Percentiles; resolved to a clamp by an extra pass over the tape.
    Winsorize(f64, f64, Option<(f64, f64)>),
    Scale(f64, f64),
    Log,
    Symlog,
    FillNum(f64),
    FillCat(usize),
    /// `--rename-kind` / `--merge-kinds`: these kinds become `to`.
    Kinds(Vec<u16>, u16),
    Derive(Expr),
}

struct MapOp {
    flag: &'static str,
    arg: String,
    target: Option<MapTarget>,
    kind: MapKind,
    touched: usize,
    changed: usize,
    nonfinite: usize,
}

/// A decoded field value: a number (bools as `0`/`1`) or a category's variant index.
#[derive(Clone, Copy, PartialEq)]
enum MapVal {
    Num(f64),
    Cat(Option<usize>),
}

/// `[Kind.]field` of a value op, checked against the field types the op takes.
fn map_target(
    schema: &watt_rl_sdk::schema::spec::EventSchema,
    flag: &str,
    text: &str,
    tys: &[FieldType],
) -> Result<MapTarget, String> {
    let (kind, name) = match text.split_once('.') {
        Some((k, f)) => {
            schema
                .check_kind(k)
                .map_err(|e| format!("{flag} `{text}`: {e}"))?;
            (kind_index(schema, k), f)
        }
        None => (None, text),
    };
    let field = schema.fields.iter().position(|f| f.name == name);
    let Some(field) = field else {
        if flag == "--derive" {
            return Err(format!(
                "--derive: declare `{name}` in the event type first (a code change); tape map \
                 only fills declared fields ({})",
                fields_of(schema, tys)
            ));
        }
        return Err(format!(
            "{flag}: unknown field `{name}`; {}",
            fields_of(schema, tys)
        ));
    };
    let ty = schema.fields[field].ty;
    if !tys.contains(&ty) {
        return Err(format!(
            "{flag} `{name}`: a {} field; {flag} takes {}",
            ty.as_str(),
            fields_of(schema, tys)
        ));
    }
    Ok(MapTarget { field, kind })
}

fn kind_index(schema: &watt_rl_sdk::schema::spec::EventSchema, k: &str) -> Option<u16> {
    schema
        .kinds
        .iter()
        .position(|x| x == k)
        .and_then(|i| u16::try_from(i).ok())
}

/// `a,b` as numbers (`b` optional when `default` is given).
fn num_pair(flag: &str, v: &str, default: Option<f64>) -> Result<(f64, f64), String> {
    let bad = || format!("{flag} needs field=a,b with numbers, not `{v}`");
    let mut it = v.split(',').map(|x| x.trim().parse::<f64>());
    let a = it.next().and_then(Result::ok).ok_or_else(bad)?;
    let b = match (it.next(), default) {
        (Some(b), _) => b.map_err(|_| bad())?,
        (None, Some(d)) => d,
        (None, None) => return Err(bad()),
    };
    if it.next().is_some() || !a.is_finite() || !b.is_finite() {
        return Err(bad());
    }
    Ok((a, b))
}

/// The `tape map` ops in command-line order, checked against the spec.
fn map_ops(
    args: &[String],
    schema: &watt_rl_sdk::schema::spec::EventSchema,
) -> Result<Vec<MapOp>, String> {
    use FieldType::{Bool, Category, Number};
    let mut ops = Vec::new();
    for (i, a) in args.iter().enumerate() {
        let Some(&flag) = MAP_OPS.iter().find(|f| **f == a) else {
            continue;
        };
        let v = args
            .get(i + 1)
            .ok_or_else(|| format!("{flag} needs a value"))?
            .clone();
        let split = |v: &str| {
            v.split_once('=')
                .map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))
                .ok_or_else(|| format!("{flag} needs <name>=<value>, not `{v}`"))
        };
        let kind_of = |k: &str| {
            schema
                .check_kind(k)
                .map(|()| kind_index(schema, k).unwrap_or(0))
                .map_err(|e| format!("{flag} `{v}`: {e}"))
        };
        let (target, kind) = match flag {
            "--log" | "--symlog" => (
                Some(map_target(schema, flag, &v, &[Number])?),
                if flag == "--log" {
                    MapKind::Log
                } else {
                    MapKind::Symlog
                },
            ),
            "--clamp" | "--winsorize" | "--scale" => {
                let (f, rest) = split(&v)?;
                let t = map_target(schema, flag, &f, &[Number])?;
                let k = match flag {
                    "--clamp" => {
                        let (lo, hi) = num_pair(flag, &rest, None)?;
                        if lo > hi {
                            return Err(format!("--clamp `{v}`: lo is above hi"));
                        }
                        MapKind::Clamp(lo, hi)
                    }
                    "--winsorize" => {
                        let (lo, hi) = num_pair(flag, &rest, None)?;
                        if !(0.0 <= lo && lo < hi && hi <= 100.0) {
                            return Err(format!(
                                "--winsorize `{v}`: percentiles 0 <= p_lo < p_hi <= 100 \
                                 (e.g. amount=1,99)"
                            ));
                        }
                        MapKind::Winsorize(lo, hi, None)
                    }
                    _ => {
                        let (factor, offset) = num_pair(flag, &rest, Some(0.0))?;
                        MapKind::Scale(factor, offset)
                    }
                };
                (Some(t), k)
            }
            "--fill" => {
                let (f, val) = split(&v)?;
                let t = map_target(schema, flag, &f, &[Number, Category])?;
                let field = &schema.fields[t.field];
                let k = if field.ty == Number {
                    MapKind::FillNum(
                        val.parse()
                            .ok()
                            .filter(|x: &f64| x.is_finite())
                            .ok_or_else(|| {
                                format!(
                                    "--fill `{v}`: `{}` is a number field, `{val}` is not a number",
                                    field.name
                                )
                            })?,
                    )
                } else {
                    MapKind::FillCat(field.variants.iter().position(|x| *x == val).ok_or_else(
                        || {
                            format!(
                                "--fill `{v}`: `{val}` is not a variant of `{}` ({})",
                                field.name,
                                field.variants.join(", ")
                            )
                        },
                    )?)
                };
                (Some(t), k)
            }
            "--rename-kind" | "--merge-kinds" => {
                let (from, to) = split(&v)?;
                let from: Vec<&str> = from.split(',').map(str::trim).collect();
                if flag == "--rename-kind" && from.len() != 1 {
                    return Err(
                        "--rename-kind takes one Old=New; --merge-kinds A,B=Target merges several"
                            .into(),
                    );
                }
                let from = from.iter().map(|k| kind_of(k)).collect::<Result<_, _>>()?;
                (None, MapKind::Kinds(from, kind_of(&to)?))
            }
            _ => {
                let (f, e) = split(&v)?;
                let t = map_target(schema, flag, &f, &[Number, Bool])?;
                let e = parse_expr(&e, schema).map_err(|err| format!("--derive `{v}`: {err}"))?;
                (Some(t), MapKind::Derive(e))
            }
        };
        ops.push(MapOp {
            flag,
            arg: v,
            target,
            kind,
            touched: 0,
            changed: 0,
            nonfinite: 0,
        });
    }
    if ops.is_empty() {
        return Err(format!("give at least one op: {}", MAP_OPS.join(", ")));
    }
    Ok(ops)
}

/// `x` to 6 significant digits: a number as `export` shows it. The slot holds `symlog(x)` as
/// an `f32`, so `symexp` gives back `2.9999998` for `3`; ops (and `--derive`'s `amount - 3`)
/// see `3`.
fn round_sig6(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let scale = 10f64.powi(5 - x.abs().log10().floor() as i32);
    (x * scale).round() / scale
}

/// Decode a slot's fields (numbers to 6 significant digits, [`round_sig6`]; text fields as an
/// empty category).
fn map_decode(
    schema: &watt_rl_sdk::schema::spec::EventSchema,
    features: &[f32],
    kind: u16,
    vals: &mut Vec<MapVal>,
) {
    let e = SlotEvent {
        schema,
        kind,
        ts_ms: 0,
        features,
    };
    vals.clear();
    vals.extend(schema.fields.iter().map(|f| {
        match f.ty {
            FieldType::Number | FieldType::Bool => {
                MapVal::Num(round_sig6(e.number(&f.name).unwrap_or(0.0)))
            }
            FieldType::Category => MapVal::Cat(
                e.category(&f.name)
                    .and_then(|c| f.variants.iter().position(|v| v == c)),
            ),
            FieldType::Text => MapVal::Cat(None),
        }
    }));
}

/// Apply `ops` to one record's kind and values; `dirty` marks the fields to re-encode. With
/// `count`, each op tallies the records it touched and the values it changed.
fn map_apply(
    schema: &watt_rl_sdk::schema::spec::EventSchema,
    ops: &mut [MapOp],
    kind: &mut u16,
    vals: &mut [MapVal],
    dirty: &mut [bool],
    count: bool,
) {
    for op in ops {
        if let MapKind::Kinds(from, to) = &op.kind {
            if from.contains(kind) {
                if count {
                    op.touched += 1;
                    op.changed += usize::from(*kind != *to);
                }
                *kind = *to;
            }
            continue;
        }
        let Some(t) = op.target else { continue };
        if t.kind.is_some_and(|k| k != *kind) {
            continue;
        }
        let old = vals[t.field];
        let new = match (&op.kind, old) {
            (MapKind::Clamp(lo, hi) | MapKind::Winsorize(_, _, Some((lo, hi))), MapVal::Num(x)) => {
                MapVal::Num(x.clamp(*lo, *hi))
            }
            (MapKind::Scale(f, o), MapVal::Num(x)) => MapVal::Num(x * f + o),
            (MapKind::Log, MapVal::Num(x)) => MapVal::Num(x.max(LOG_EPS).ln()),
            (MapKind::Symlog, MapVal::Num(x)) => MapVal::Num(x.signum() * x.abs().ln_1p()),
            // A number's missing value and `0` share the slot value `0`.
            (MapKind::FillNum(v), MapVal::Num(0.0)) => MapVal::Num(*v),
            (MapKind::FillCat(i), MapVal::Cat(None)) => MapVal::Cat(Some(*i)),
            (MapKind::Derive(e), _) => {
                let y = e.eval(vals);
                if !y.is_finite() {
                    op.nonfinite += usize::from(count);
                    MapVal::Num(0.0)
                } else if schema.fields[t.field].ty == FieldType::Bool {
                    MapVal::Num(if y == 0.0 { 0.0 } else { 1.0 })
                } else {
                    MapVal::Num(y)
                }
            }
            _ => old,
        };
        // Changed: the slot it encodes to differs (`5.0000003` decoded from `symlog(5)` and
        // clamped to `5` is the same slot).
        let changed = match (old, new, schema.fields[t.field].ty) {
            (MapVal::Num(a), MapVal::Num(b), FieldType::Bool) => (a > 0.5) != (b > 0.5),
            (MapVal::Num(a), MapVal::Num(b), _) => {
                watt_rl_sdk::event::symlog(a) != watt_rl_sdk::event::symlog(b)
            }
            (a, b, _) => a != b,
        };
        if count {
            op.touched += 1;
            op.changed += usize::from(changed);
        }
        vals[t.field] = new;
        dirty[t.field] |= changed;
    }
}

/// Re-encode the dirty fields into `features` with the derive's encoding
/// ([`watt_rl_sdk::event::write_value`]).
fn map_encode(
    schema: &watt_rl_sdk::schema::spec::EventSchema,
    vals: &[MapVal],
    dirty: &[bool],
    features: &mut [f32],
) -> Result<(), String> {
    use watt_rl_sdk::event::{write_value, Value as V};
    for ((f, v), _) in schema.fields.iter().zip(vals).zip(dirty).filter(|x| *x.1) {
        let (lo, hi) = (f.slot as usize, (f.slot + f.width) as usize);
        let out = features
            .get_mut(lo..hi)
            .ok_or_else(|| format!("field `{}` is outside the slot", f.name))?;
        let v = match (f.ty, *v) {
            (FieldType::Bool, MapVal::Num(x)) => V::Bool(x > 0.5),
            (_, MapVal::Num(x)) => V::Number(x),
            (_, MapVal::Cat(Some(i))) => V::Category(&f.variants[i]),
            (_, MapVal::Cat(None)) => V::Missing,
        };
        write_value(f, v, out)?;
    }
    Ok(())
}

/// `tape map`: a copy of a tape with values rewritten, so massaging data needs no code. Ops run
/// per record in command-line order: `--clamp f=lo,hi`, `--winsorize f=p_lo,p_hi` (percentiles
/// of the tape's values at that point, one extra streamed pass each), `--scale f=factor[,offset]`,
/// `--log f` (`ln(max(x, 1e-9))`), `--symlog f`, `--fill f=value` (a missing value: a category
/// with no variant set, a number whose slot is `0`, the same as the value `0`),
/// `--rename-kind Old=New`, `--merge-kinds A,B=Target` and `--derive 'f=<expr>'` (fields of the
/// same event only; `f` must be declared in the spec). A field is `name` (every record) or
/// `Kind.name` (that kind's records). Numbers are decoded from their slot (`symexp`, to 6
/// significant digits as `export` shows them, [`round_sig6`]), rewritten,
/// and re-encoded as the derive does (`symlog`; bools `0`/`1`, categories one-hot), so `--log` /
/// `--symlog` apply to the decoded value. Untouched records are copied byte for byte, into the
/// same shard names as the source, with `spec.json`.
fn tape_map(args: &[String]) -> Result<String, String> {
    let spec_path = opt(args, "--spec").ok_or("--spec <spec.json> is required")?;
    let spec = load_spec(args)?;
    let schema = &spec.events;
    let dir = opt(args, "--tape").ok_or("--tape <dir> is required")?;
    let out = opt(args, "--out").ok_or("--out <dir> is required: where the mapped tape goes")?;
    let mut ops = map_ops(args, schema)?;
    check_out(&dir, &out)?;
    let obs_dim = schema.obs_dim as usize;
    let nf = schema.fields.len();
    let (mut vals, mut dirty) = (Vec::with_capacity(nf), vec![false; nf]);
    // Winsorize: the percentiles of the values the op sees, after the ops before it.
    for k in 0..ops.len() {
        let MapKind::Winsorize(p_lo, p_hi, None) = ops[k].kind else {
            continue;
        };
        let t = ops[k].target.ok_or("winsorize without a field")?;
        let mut xs = Vec::new();
        let (before, _) = ops.split_at_mut(k);
        each_record(&dir, obs_dim, |r| {
            let mut kind = r.kind;
            map_decode(schema, &r.features, kind, &mut vals);
            map_apply(schema, before, &mut kind, &mut vals, &mut dirty, false);
            if t.kind.is_none_or(|k| k == kind) {
                if let MapVal::Num(x) = vals[t.field] {
                    xs.push(x);
                }
            }
            Ok(true)
        })?;
        xs.sort_by(f64::total_cmp);
        let pct = |p: f64| {
            let at = p / 100.0 * (xs.len().saturating_sub(1)) as f64;
            let (i, j) = (at.floor() as usize, at.ceil() as usize);
            xs.get(i)
                .zip(xs.get(j))
                .map_or(0.0, |(a, b)| a + (b - a) * (at - at.floor()))
        };
        ops[k].kind = MapKind::Winsorize(p_lo, p_hi, Some((pct(p_lo), pct(p_hi))));
    }
    let files = tape_files(&dir)?;
    let dst = clear_out(&out, &spec_path)?;
    let (mut n, mut rewritten) = (0usize, 0usize);
    let mut features = Vec::with_capacity(obs_dim);
    let mut buf = Vec::new();
    for f in &files {
        let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let mut shard = Wt02ShardReader::new(&bytes).map_err(|e| e.to_string())?;
        write_shard(&dst, f, |put| {
            while let Some(raw) = shard.next_raw() {
                let raw = raw.map_err(|e| e.to_string())?;
                let rec = TapeRecordRef::decode(raw).map_err(|e| e.to_string())?;
                n += 1;
                features.clear();
                features.extend((0..).map_while(|i| rec.feature(i)));
                if features.len() < obs_dim {
                    features.resize(obs_dim, 0.0);
                }
                let mut kind = rec.stream_id;
                map_decode(schema, &features, kind, &mut vals);
                dirty.fill(false);
                map_apply(schema, &mut ops, &mut kind, &mut vals, &mut dirty, true);
                if kind == rec.stream_id && !dirty.contains(&true) {
                    put(raw)?;
                    continue;
                }
                map_encode(schema, &vals, &dirty, &mut features)?;
                watt_rl_sdk::tape::rewrite_record(raw, kind, &features, &mut buf)
                    .map_err(|e| e.to_string())?;
                rewritten += 1;
                put(&buf)?;
            }
            Ok(())
        })?;
    }
    let ops_json: Vec<String> = ops
        .iter()
        .map(|o| {
            let mut s = format!(
                "{{\"op\":\"{}\",\"arg\":{},\"touched\":{},\"changed\":{}",
                &o.flag[2..],
                js(&o.arg),
                o.touched,
                o.changed
            );
            if let MapKind::Winsorize(_, _, Some((lo, hi))) = o.kind {
                let _ = write!(s, ",\"lo\":{},\"hi\":{}", num(lo), num(hi));
            }
            if matches!(o.kind, MapKind::Derive(_)) {
                let _ = write!(s, ",\"nonfinite\":{}", o.nonfinite);
            }
            s.push('}');
            s
        })
        .collect();
    Ok(format!(
        "{{\"out\":{},\"records\":{n},\"rewritten\":{rewritten},\"shards\":{},\"ops\":[{}]}}",
        js(&out),
        files.len(),
        ops_json.join(",")
    ))
}

// ------------------------------------------------------------------------------- bench

/// A tape record as an [`watt_rl_sdk::event::Event`] for `Mind::observe`: the slot is copied
/// as recorded (group id and `GLOBAL` flag included, for hierarchical memory).
struct SlotRow<'a> {
    entity: u64,
    group: Option<u64>,
    global: bool,
    ts: i64,
    kind: u16,
    features: &'a [f32],
}

impl watt_rl_sdk::event::Event for SlotRow<'_> {
    const FIELDS: &'static [watt_rl_sdk::event::FieldDesc] = &[];
    const KINDS: &'static [&'static str] = &[];
    // The Mind clamps to the spec's slot width.
    const OBS_DIM: usize = usize::MAX;
    fn entity(&self) -> u64 {
        self.entity
    }
    fn ts_ms(&self) -> i64 {
        self.ts
    }
    fn kind(&self) -> u16 {
        self.kind
    }
    fn encode(&self, slot: &mut [f32]) {
        let n = self.features.len().min(slot.len());
        slot[..n].copy_from_slice(&self.features[..n]);
        slot[n..].fill(0.0);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        None
    }
    fn group(&self) -> Option<u64> {
        self.group
    }
    fn global(&self) -> bool {
        self.global
    }
}

/// `Mind` latency on the local champion (or `--random`: a synthetic one of the spec's shape):
/// `observe` + reading every outcome head, per event, over `--events N` events (the tape's,
/// cycled, or synthetic zero slots over 64 entities). p50/p99 against the spec's `latency_us`.
fn bench(args: &[String]) -> Result<String, String> {
    let args = &with_champion_spec(args);
    let (file, bytes) = if args.iter().any(|a| a == "--random") {
        let spec = load_spec(args)?;
        (
            "random".into(),
            watt_rl_sdk::mind::synthetic_champion(&spec, &[]),
        )
    } else {
        read_champion(
            &opt(args, "--champion").ok_or("--champion <file|dir> or --random is required")?,
        )?
    };
    let n: usize = opt_num(args, "--events", 10_000)?;
    let (spec, recs) = if opt(args, "--tape").is_some() {
        let t = load(args)?;
        (t.spec.spec, t.recs)
    } else {
        let spec = load_spec(args)?;
        let kinds = spec.events.kinds.len().max(1);
        let dim = spec.events.obs_dim as usize;
        let recs = (0..64usize)
            .map(|i| Rec {
                tenant: u32::try_from(i).unwrap_or(0),
                group: None,
                global: false,
                kind: u16::try_from(i % kinds).unwrap_or(0),
                ts: 0,
                features: vec![0.0; dim],
            })
            .collect();
        (spec, recs)
    };
    if recs.is_empty() {
        return Err("no events to replay".into());
    }
    let champion_spec = champion_spec_arg(args, &spec)?;
    let mind = watt_rl_sdk::mind::Mind::new(&spec, &champion_spec, &bytes, 4096)
        .map_err(|e| e.to_string())?;
    let heads: Vec<_> = spec
        .outcomes
        .iter()
        .filter_map(|o| mind.head(&o.name))
        .collect();
    let mut lat_ns: Vec<u64> = Vec::with_capacity(n);
    for i in 0..n {
        let r = &recs[i % recs.len()];
        let lap = i / recs.len();
        let ev = SlotRow {
            entity: u64::from(r.tenant),
            group: r.group,
            global: r.global,
            ts: r.ts + i64::try_from(lap).unwrap_or(0) * 1000,
            kind: r.kind,
            features: &r.features,
        };
        let t0 = Instant::now();
        mind.observe(&ev).map_err(|e| e.to_string())?;
        for h in &heads {
            std::hint::black_box(mind.p(*h, ev.entity));
        }
        lat_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    lat_ns.sort_unstable();
    let q = |p: f64| {
        let i = ((lat_ns.len() as f64 - 1.0) * p).round() as usize;
        lat_ns[i.min(lat_ns.len() - 1)] as f64 / 1000.0
    };
    let (p50, p99) = (q(0.5), q(0.99));
    let budget = spec.latency_us;
    Ok(format!(
        "{{\"champion\":{},\"events\":{n},\"p50_us\":{},\"p99_us\":{},\"max_us\":{},\"budget_us\":{},\"within_budget\":{}}}",
        js(&file),
        num(p50),
        num(p99),
        num(q(1.0)),
        budget.map_or("null".into(), |b| b.to_string()),
        budget.map_or("null".into(), |b| (p99 <= f64::from(b)).to_string())
    ))
}

// ------------------------------------------------------------------------------- sim

/// Run the spec's simulator (a `watt-train ppo-cabi` cartridge: `{prefix}_create/_free/_reset/
/// _step`) for `--episodes N` episodes per curriculum level under a uniform-random policy and
/// print reward stats. The ABI passes one `param0`, so the levels are the first curriculum
/// parameter's `lo`, `center` and `hi` (rounded), or `--param0`. Action heads: each act's
/// choices (each factor's for factored acts), in spec order.
fn sim(args: &[String]) -> Result<String, String> {
    let (spec, resolved) = match opt(args, "--cartridge") {
        Some(_) => (load_spec(args)?, None),
        None => {
            let (spec, _) = spec_for_resolve(args)?;
            let r = resolve_cartridge(&spec)?;
            (spec, Some(r))
        }
    };
    let sim = spec
        .simulator
        .as_ref()
        .ok_or("the spec declares no simulator (ProjectSpec.simulator)")?;
    let lib = match (&resolved, opt(args, "--cartridge")) {
        (_, Some(l)) => l,
        (Some(r), None) => r.path.display().to_string(),
        (None, None) => return Err("--cartridge <lib> is required".into()),
    };
    let prefix = opt(args, "--prefix")
        .or_else(|| resolved.as_ref().map(|r| r.prefix.clone()))
        .unwrap_or_else(|| watt_client::cartridge::DEFAULT_PREFIX.into());
    let episodes: u32 = opt_num(args, "--episodes", 100)?;
    let max_steps: u32 = opt_num(args, "--max-steps", 10_000)?;
    let seed: u64 = opt_num(args, "--seed", 0)?;
    let obs_dim: usize = opt_num(args, "--obs-dim", spec.events.obs_dim as usize)?;
    let act_sizes = act_sizes(&spec);
    let param = sim.curriculum.first();
    let (levels, warning) = match (opt(args, "--param0"), param) {
        (Some(p), _) => (
            vec![p.parse().map_err(|_| "--param0 needs an integer")?],
            None,
        ),
        (None, Some(p)) => levels(p),
        (None, None) => (vec![0], None),
    };
    let mut rows = Vec::new();
    let cart = cabi::Lib::open(&lib, &prefix)?;
    for &p0 in &levels {
        let mut env = cart.create(seed, p0, obs_dim, act_sizes.len())?;
        let r = watt_client::sim::rollout(&mut env, &act_sizes, episodes, max_steps, seed);
        let s = r.stats();
        rows.push(format!(
            "{{\"param0\":{p0},\"episodes\":{},\"mean\":{},\"std\":{},\"min\":{},\"p50\":{},\"max\":{},\"mean_length\":{},\"cut\":{}}}",
            s.episodes,
            num(s.mean),
            num(s.std),
            num(s.min),
            num(s.p50),
            num(s.max),
            num(s.mean_length),
            r.cut
        ));
    }
    let terms: Vec<String> = sim.reward_terms.iter().map(|t| js(t)).collect();
    let sizes: Vec<String> = act_sizes.iter().map(i32::to_string).collect();
    Ok(format!(
        "{{\"simulator\":{},\"cartridge\":{},{}\"policy\":\"uniform_random\",\"act_sizes\":[{}],\"reward_terms\":[{}],\"param\":{},{}\"levels\":[{}]}}",
        js(&sim.name),
        js(&lib),
        resolved
            .as_ref()
            .map_or(String::new(), |r| format!("\"resolved\":{},", resolved_json(r))),
        sizes.join(","),
        terms.join(","),
        param.map_or("null".into(), |p| js(&p.name)),
        warning.map_or(String::new(), |w| format!("\"warning\":{},", js(&w))),
        rows.join(",")
    ))
}

/// Action heads of a spec's acts: each act's choices (each factor's for a factored act), in
/// spec order.
fn act_sizes(spec: &ProjectSpec) -> Vec<i32> {
    spec.acts
        .iter()
        .flat_map(|a| {
            if a.factors.is_empty() {
                vec![a.choices.len()]
            } else {
                a.factors.iter().map(|f| f.choices.len()).collect()
            }
        })
        .map(|n| i32::try_from(n).unwrap_or(i32::MAX))
        .collect()
}

// ------------------------------------------------------------------------------- cartridge check

/// Set in the child `cartridge check` runs the probe in.
const CHECK_CHILD: &str = "WATT_RL_CHECK_CHILD";

/// `cartridge check <lib> ...`: run the probe ([`check_child`]) in a child process, so a
/// cartridge that panics (an abort across `extern "C"`) or crashes becomes a failing row with
/// its panic message instead of killing the command. `{"pass", "checks": [..]}`.
fn cartridge_check(args: &[String]) -> Result<String, String> {
    let (args, resolved) = check_args(args)?;
    let args = args.as_slice();
    let lib = pos(args, 0)?;
    let exe = std::env::current_exe().map_err(|e| format!("watt-rl: {e}"))?;
    let o = std::process::Command::new(exe)
        .args(["cartridge", "check"])
        .args(args.iter().filter(|a| *a != "--json"))
        .arg("--json")
        .env(CHECK_CHILD, "1")
        .output()
        .map_err(|e| format!("cartridge check: {e}"))?;
    let (mut rows, mut done, mut pass) = (Vec::new(), false, true);
    if let Some(r) = &resolved {
        rows.push(check_row(
            "resolve",
            true,
            &format!(
                "{} {} for {} (sha256 {}, {}), prefix {}",
                r.library,
                r.version,
                r.triple,
                &r.sha256[..12.min(r.sha256.len())],
                if r.downloaded { "downloaded" } else { "cached" },
                r.prefix
            ),
        ));
    }
    let mut last = "load".to_string();
    for line in String::from_utf8_lossy(&o.stdout).lines() {
        let Ok(v) = json::parse(line) else { continue };
        if let Some(e) = field(&v, "error").and_then(scalar) {
            return Err(e);
        }
        if field(&v, "done").is_some() {
            done = true;
            continue;
        }
        pass &= matches!(field(&v, "ok"), Some(Value::Bool(true)));
        last = field(&v, "check").and_then(scalar).unwrap_or_default();
        rows.push(line.to_string());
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
        rows.push(check_row(
            "aborted",
            false,
            &format!("the cartridge aborted the process after `{last}`: {why}"),
        ));
        pass = false;
    }
    Ok(format!(
        "{{\"cartridge\":{},{}\"pass\":{pass},\"checks\":[{}]}}",
        js(lib),
        resolved.as_ref().map_or(String::new(), |r| format!(
            "\"resolved\":{},",
            resolved_json(r)
        )),
        rows.join(",")
    ))
}

/// Whether a `cartridge check` / `sim` positional names a library file (the old form) rather
/// than a project.
fn is_lib_path(a: &str) -> bool {
    a.contains('/')
        || a.ends_with(std::env::consts::DLL_SUFFIX)
        || a.ends_with(".so")
        || a.ends_with(".dylib")
        || std::path::Path::new(a).is_file()
}

/// The spec a cartridge resolves against: `--spec <file>`, else project `<p>`'s from Mission
/// Control (`GET /v1/projects/{p}/spec?model=M`), saved under the cartridge cache so the check
/// can read it. `(spec, its file)`.
fn spec_for_resolve(args: &[String]) -> Result<(ProjectSpec, String), String> {
    if let Some(path) = opt(args, "--spec") {
        return Ok((load_spec(args)?, path));
    }
    let p = pos(args, 0).map_err(|_| {
        "name a project (`<project> [--model M]`), --spec <spec.json>, or a built library"
            .to_string()
    })?;
    let text = get(&format!("/v1/projects/{p}/spec{}", model_q(args)))?;
    let spec = ProjectSpec::from_json(&text).map_err(|e| format!("{p} spec: {e}"))?;
    if let Some(m) = opt(args, "--model").filter(|m| !spec.model.eq_ignore_ascii_case(m)) {
        return Err(format!(
            "Mission Control returned the spec of model `{}`, not `{m}`",
            spec.model
        ));
    }
    let dir = watt_client::cartridge::cache_dir().join("specs");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(format!("{p}-{}.json", spec.model).to_ascii_lowercase());
    std::fs::write(&path, spec.to_json()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((spec, path.display().to_string()))
}

/// The spec's simulator library for this host (see `watt_client::cartridge`): read with R2
/// credentials when set, else through Watt's presigned reads with the API key.
fn resolve_cartridge(spec: &ProjectSpec) -> Result<watt_client::cartridge::Resolved, String> {
    use watt_client::cartridge::{cache_dir, resolve_with, WattSource};
    if spec.simulator.is_none() {
        return Err("the spec declares no simulator (.simulator(\"<library>:<prefix>\"))".into());
    }
    let cache = cache_dir();
    match watt_client::R2Config::from_env() {
        Ok(r2) => resolve_with(spec, &watt_client::ContentStore::new(r2), &cache),
        Err(_) => {
            let cfg = WattConfig::from_env(Some("watt-rl")).map_err(|e| {
                format!("resolving the simulator by name reads R2 (WATT_R2_*) or Watt (WATT_API_KEY): {e}; or pass --cartridge <lib>")
            })?;
            resolve_with(spec, &WattSource::new(&cfg, &spec.project), &cache).map_err(|e| {
                format!("{e} (read through Watt's presigned reads; with R2 credentials set, WATT_R2_*, it reads R2 directly)")
            })
        }
    }
}

fn resolved_json(r: &watt_client::cartridge::Resolved) -> String {
    format!(
        "{{\"library\":{},\"version\":{},\"triple\":{},\"sha256\":{},\"prefix\":{},\"path\":{},\"downloaded\":{}}}",
        js(&r.library),
        js(&r.version),
        js(&r.triple),
        js(&r.sha256),
        js(&r.prefix),
        js(&r.path.display().to_string()),
        r.downloaded
    )
}

/// `cartridge check`'s arguments for the probe: unchanged for `<lib>`; for `<project>` or a
/// lone `--spec`, the resolved library first, plus `--spec` and `--prefix` unless given.
fn check_args(
    args: &[String],
) -> Result<(Vec<String>, Option<watt_client::cartridge::Resolved>), String> {
    let first = positional(args).first().map(|s| (*s).to_string());
    if first.as_deref().is_some_and(is_lib_path) {
        return Ok((args.to_vec(), None));
    }
    let (spec, spec_path) = spec_for_resolve(args)?;
    let r = resolve_cartridge(&spec)?;
    let mut out = vec![r.path.display().to_string()];
    let mut dropped = first.is_none();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
        } else if a.starts_with("--") {
            skip = !matches!(a.as_str(), "--json");
        } else if !dropped && Some(a) == first.as_ref() {
            dropped = true;
            continue;
        }
        out.push(a.clone());
    }
    if opt(args, "--spec").is_none() {
        out.extend(["--spec".into(), spec_path]);
    }
    if opt(args, "--prefix").is_none() {
        out.extend(["--prefix".into(), r.prefix.clone()]);
    }
    Ok((out, Some(r)))
}

/// `cartridge publish <lib-path> --name <library> [--version V] [--triple T]`: upload one build
/// and record it in the library's manifest (`watt_client::cartridge::publish`).
fn cartridge_publish(args: &[String]) -> Result<String, String> {
    let path = pos(args, 0)?;
    let name = opt(args, "--name").ok_or(
        "--name <library> is required (the `<library>` of .simulator(\"<library>:<prefix>\"))",
    )?;
    let triple = opt(args, "--triple").unwrap_or_else(watt_client::cartridge::host_triple);
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let r2 = watt_client::R2Config::from_env().map_err(|e| {
        format!(
            "cartridge publish writes R2 directly: set WATT_R2_* or ~/.config/watt/r2.env ({e})"
        )
    })?;
    let store = watt_client::ContentStore::new(r2);
    let p = watt_client::cartridge::publish(
        &store,
        &bytes,
        &name,
        opt(args, "--version").as_deref(),
        &triple,
    )?;
    let list = |v: Vec<&String>| v.iter().map(|t| js(t)).collect::<Vec<_>>().join(",");
    Ok(format!(
        "{{\"library\":{},\"version\":{},\"triple\":{},\"key\":{},\"sha256\":{},\"bytes\":{},\"manifest\":{},\"triples\":[{}],\"dropped\":[{}]}}",
        js(&name),
        js(&p.manifest.version),
        js(&p.triple),
        js(&p.artifact.key),
        js(&p.artifact.sha256),
        p.artifact.bytes,
        js(&watt_client::cartridge::manifest_key(&name)),
        list(p.manifest.artifacts.keys().collect()),
        list(p.dropped.iter().collect())
    ))
}

/// Whether every outcome head names a live baseline (`OutcomeDef.live`). The Meta-vs-heuristic
/// gate needs one per outcome: without it MC reports "no live baseline in the spec" and the
/// gate stays blocked.
fn gate_baselines(spec: &ProjectSpec) -> (bool, String) {
    let missing: Vec<&str> = spec
        .outcomes
        .iter()
        .filter(|o| o.live.is_none())
        .map(|o| o.name.as_str())
        .collect();
    if missing.is_empty() {
        let named: Vec<String> = spec
            .outcomes
            .iter()
            .map(|o| format!("{} -> {}", o.name, o.live.as_deref().unwrap_or_default()))
            .collect();
        (
            true,
            if named.is_empty() {
                "no outcome heads".into()
            } else {
                named.join(", ")
            },
        )
    } else {
        (
            false,
            format!(
                "no live baseline for {}: the gate stays blocked (set .live(..) on each outcome)",
                missing.join(", ")
            ),
        )
    }
}

fn check_row(check: &str, ok: bool, detail: &str) -> String {
    format!(
        "{{\"check\":{},\"ok\":{ok},\"detail\":{}}}",
        js(check),
        js(detail)
    )
}

/// The probe: one JSON row per check on stdout as soon as it is decided, then `{"done":true}`.
fn check_child(args: &[String]) -> Result<String, String> {
    let lib = pos(args, 0)?.to_string();
    let prefix = opt(args, "--prefix").unwrap_or_else(|| "watt_env".into());
    let row = |c: &str, ok: bool, d: &str| emit(&format!("{}\n", check_row(c, ok, d)));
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
            watt_client::sim::check(
                |seed, p0| cart.create(seed, p0, obs, heads),
                &plan,
                |c| row(&c.name, c.ok, &c.detail),
            );
        }
    }
    Ok("{\"done\":true}".into())
}

/// `cartridge check` text: one row per check, then PASS or FAIL.
fn check_text(v: &Value, out: &mut String) {
    let s = |x: &Value, k: &str| field(x, k).and_then(scalar).unwrap_or_default();
    let header: Vec<String> = ["check", "result", "detail"].map(String::from).to_vec();
    let rows = match field(v, "checks") {
        Some(Value::Arr(a)) => a.as_slice(),
        _ => &[],
    };
    let cells: Vec<Vec<String>> = rows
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
    grid(&header, &cells, 0, out);
    let pass = matches!(field(v, "pass"), Some(Value::Bool(true)));
    out.push_str(if pass { "PASS\n" } else { "FAIL\n" });
}

/// The cartridge ABI passes one `i32 param0`: the levels are the parameter's `lo`, `center`
/// and `hi`, each rounded to the nearest integer, duplicates dropped. A warning when rounding
/// merges distinct values (`0.005, 0.02, 0.08` all become `0`).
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
#[cfg(unix)]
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
        free: FreeFn,
        reset: ResetFn,
        step: StepFn,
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
            // SAFETY: loading a project's own cartridge, as `watt-train ppo-cabi` does; the
            // symbols are cast to the documented ABI.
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
                free: self.free,
                reset: self.reset,
                step: self.step,
                obs_dim,
                heads: heads.min(MAX_HEADS),
                actions: vec![0; MAX_HEADS],
            })
        }
    }

    impl Drop for Cartridge {
        fn drop(&mut self) {
            // SAFETY: `env` came from `create` and is freed once.
            unsafe { (self.free)(self.env) }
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
            unsafe { (self.reset)(self.env, obs.as_mut_ptr()) }
        }
        fn step(&mut self, actions: &[i32], _rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool) {
            assert!(obs.len() >= self.obs_dim + OBS_SLACK);
            let n = actions.len().min(MAX_HEADS);
            self.actions[..n].copy_from_slice(&actions[..n]);
            self.actions[n..].fill(0);
            let (mut reward, mut done) = (0.0f32, 0u8);
            // SAFETY: as in `reset`; `self.actions` holds `MAX_HEADS` entries.
            unsafe {
                (self.step)(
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

#[cfg(not(unix))]
mod cabi {
    pub struct Lib;
    pub struct Cartridge;
    impl watt_rl_sdk::env::MultiActionEnv for Cartridge {
        fn obs_dim(&self) -> usize {
            0
        }
        fn num_action_heads(&self) -> usize {
            0
        }
        fn reset(&mut self, _: &mut watt_rl_sdk::rng::Rng, _: &mut [f32]) {}
        fn step(
            &mut self,
            _: &[i32],
            _: &mut watt_rl_sdk::rng::Rng,
            _: &mut [f32],
        ) -> (f32, bool, bool) {
            (0.0, true, false)
        }
    }
    impl Lib {
        pub fn open(_: &str, _: &str) -> Result<Self, String> {
            Err("watt-rl loads cartridges with dlopen (unix only)".into())
        }
        pub fn create(&self, _: u64, _: i32, _: usize, _: usize) -> Result<Cartridge, String> {
            Err("watt-rl loads cartridges with dlopen (unix only)".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use watt_rl_sdk::schema::spec::ParamPrior;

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
    fn gate_baselines_flag_outcomes_without_live() {
        let mut spec = watt_meta_spec();
        let (ok, d) = super::gate_baselines(&spec);
        assert!(ok, "{d}");
        assert!(d.contains("beats_incumbent -> heuristic_p_beats"), "{d}");
        spec.outcomes[0].live = None;
        let (ok, d) = super::gate_baselines(&spec);
        assert!(!ok);
        assert!(
            d.starts_with(&format!("no live baseline for {}", spec.outcomes[0].name)),
            "{d}"
        );
    }

    #[test]
    fn planner_gate_names_each_heads_live_path() {
        let gate = "{\"ranker\":\"heuristic\",\"meta_champion_generation\":4,\"meta_beats_heuristic\":true,\
            \"gate\":[{\"head\":\"beats_incumbent\",\"meta\":0.71,\"heuristic\":0.64,\"beat\":true},\
            {\"head\":\"elo_gain\",\"meta\":-3.5,\"heuristic\":-4.25,\"beat\":false,\"reason\":\"tied on 0/41 nonzero\"},\
            {\"head\":\"other\",\"meta\":1,\"heuristic\":2,\"beat\":false}]}";
        let names = super::live_names(Some(&watt_meta_spec()), &[]);
        let reply = super::with_fields(gate, &[super::live_names_json(&names)]);
        assert_eq!(
            super::live_names_of(&super::json::parse(&reply).unwrap()),
            names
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
        // Without names (an older reply): "heuristic" for every head.
        assert!(super::render("planner", gate)
            .contains("  beats_incumbent: meta 0.7100 vs heuristic 0.6400: beat"));
        // Nested under status, the names come from the status reply.
        let status = super::with_fields(
            "{\"project\":\"p\",\"capabilities\":[]}",
            &[
                format!("\"planner\":{gate}"),
                super::live_names_json(&names),
            ],
        );
        assert!(super::render("status", &status)
            .contains("  beats_incumbent: meta 0.7100 vs heuristic_p_beats 0.6400: beat"));
        assert_eq!(super::with_fields("[1]", &["\"x\":1".into()]), "[1]");
        // Only rows judged under the current spec count; an old-spec row says so.
        let judged = "{\"ranker\":\"heuristic\",\"meta_champion_generation\":1,\"meta_beats_heuristic\":false,\
            \"gate\":[{\"head\":\"beats_incumbent\",\"seq\":74,\"meta\":0.7,\"heuristic\":0.6,\"beat\":true},\
            {\"head\":\"elo_gain\",\"seq\":78,\"meta\":-0.1,\"heuristic\":-5.8,\"beat\":true}]}";
        let ctx = "\"gate_rows\":{\"74/beats_incumbent\":{\"spec\":\"bca2e5af17d33873\",\"live\":\"heuristic_p_beat\"},\
            \"78/elo_gain\":{\"spec\":\"8ee1e89403d84de8\",\"live\":\"heuristic_elo_gain\"}},\
            \"current_spec\":\"8ee1e89403d84de8\"";
        let out = super::render("planner", &super::with_fields(judged, &[ctx.into()]));
        assert!(out.contains("  beats_incumbent: no rows under spec 8ee1e894 yet (latest judged row seq 74 is under spec bca2e5af)"), "{out}");
        assert!(
            out.contains("  elo_gain: meta -0.1000 vs heuristic_elo_gain -5.8000: beat"),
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
            // An older row without the field: classified from its reason.
            row(
                Verdict::Failed,
                "--spec obs_dim 28 != tape feature width 23",
                None,
            ),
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
            out.contains("[unknown] watt-train exited with status 1"),
            "{out}"
        );
        assert!(
            out.contains(" no-change: same config") && !out.contains("] no-change"),
            "{out}"
        );
    }

    #[test]
    fn ab_readout_pairs_meta_and_heuristic_per_job() {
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
        let ab = super::ab_readout(&rows, "turn", 20).unwrap();
        assert_eq!(ab.jobs, 3);
        assert!((ab.delta - 0.25 / 3.0).abs() < 1e-12, "{ab:?}");
        // diffs 0.2, 0.1, -0.05: sd 0.125831, se 0.072648, t(2) 4.303
        let half = 4.303 * (0.015_833_333_333_333_33_f64 / 3.0).sqrt();
        assert!((ab.lo - (ab.delta - half)).abs() < 1e-9, "{ab:?}");
        assert!((ab.hi - (ab.delta + half)).abs() < 1e-9, "{ab:?}");
        // The last N jobs only (by latest row): c and b.
        let two = super::ab_readout(&rows, "turn", 2).unwrap();
        assert_eq!(two.jobs, 2);
        assert!((two.delta - 0.025).abs() < 1e-12, "{two:?}");
        // One job: no interval; JSON nulls.
        let one = super::ab_readout(&rows, "turn", 1).unwrap();
        assert!(one.lo.is_nan() && one.hi.is_nan());
        assert!(
            one.to_json().contains("\"lo\":null,\"hi\":null,\"jobs\":1"),
            "{}",
            one.to_json()
        );
        assert_eq!(super::ab_readout(&rows, "spend", 20), None);
        // Rendered.
        let reply = format!("{{{}}}", ab.to_json());
        let mut out = String::new();
        super::ab_text(&super::json::parse(&reply).unwrap(), &mut out);
        assert_eq!(
            out,
            format!(
                "A/B (last 3 jobs with both choosers): Meta \u{2212} heuristic on turn = +0.083 (95% CI [{:.3}, {:.3}], n=3)\n",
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
        // A bare capabilities object, from an older trainer lacking `spec.outcome.query`.
        let old = caps.replacen("\"query\",", "", 1);
        assert_ne!(old, caps);
        match check(Ok(old)) {
            TrainerCheck::Stamped { build, missing, .. } => {
                assert_eq!(build, "?");
                assert!(
                    missing.iter().any(|m| m == "spec.outcome.query"),
                    "{missing:?}"
                );
            }
            TrainerCheck::Unstamped { note, .. } => panic!("{note}"),
        }
        // No stamp yet (404), or a stamp without `spec_schema`: pushed unchecked.
        let gone = Err("GET x: HTTP 404: {\"ok\":false,\"error\":\"the current train/linux-x86_64 release has no capability stamp\"}".to_string());
        for stamp in [gone, Ok("{\"build\":\"x\"}".into())] {
            let c = check(stamp);
            assert!(matches!(c, TrainerCheck::Unstamped { .. }));
            assert!(c.to_json().contains("\"stamped\":false"), "{}", c.to_json());
        }
    }

    #[test]
    fn status_prints_meta_vs_the_live_path_per_head() {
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
        // No name anywhere: "heuristic".
        assert_eq!(
            super::vs_live_lines(&rows, &[]),
            ["Meta vs live: beats_incumbent 0.81 vs heuristic 0.74 (+0.07), elo_gain -0.21 vs heuristic -0.30 (+0.09)"]
        );
        // The rows' `live_baseline_name` (an older baseline), overridden per head by the
        // current spec's `OutcomeDef.live`: the baseline's identity.
        for r in &mut rows {
            r.live_baseline_name = Some("heuristic_p_beat".into());
        }
        let mut spec = watt_meta_spec();
        let from_spec = super::live_names(Some(&spec), &rows);
        assert_eq!(
            from_spec,
            [
                (
                    "beats_incumbent".to_string(),
                    "heuristic_p_beats".to_string()
                ),
                ("elo_gain".to_string(), "heuristic_elo_gain".to_string()),
                ("next_config".to_string(), "heuristic_p_beat".to_string()),
            ]
        );
        assert_eq!(
            super::vs_live_lines(&rows, &from_spec),
            ["Meta vs live: beats_incumbent 0.81 vs heuristic_p_beats 0.74 (+0.07), elo_gain -0.21 vs heuristic_elo_gain -0.30 (+0.09)"]
        );
        // A head without a live path in the spec falls back to its rows' name.
        spec.outcomes[1].live = None;
        assert_eq!(
            super::vs_live_lines(&rows, &super::live_names(Some(&spec), &rows)),
            ["Meta vs live: beats_incumbent 0.81 vs heuristic_p_beats 0.74 (+0.07), elo_gain -0.21 vs heuristic_p_beat -0.30 (+0.09)"]
        );
        assert!(
            super::vs_live_lines(&rows[4..], &from_spec).is_empty(),
            "no live_baseline: no line"
        );
        // Rendered under the summary line; absent without `vs_live`.
        let v = super::json::parse(
            "{\"project\":\"watt-meta\",\"capabilities\":[],\"vs_live\":[\"Meta vs heuristic: x\"]}",
        )
        .unwrap();
        let mut out = String::new();
        super::status_text(&v, &[], &mut out);
        assert_eq!(out.lines().nth(1), Some("Meta vs heuristic: x"));
        let v = super::json::parse("{\"project\":\"p\",\"capabilities\":[]}").unwrap();
        let mut out = String::new();
        super::status_text(&v, &[], &mut out);
        assert!(!out.contains(" vs "));
    }

    #[test]
    fn tape_filter_times_read_ms_and_utc_dates() {
        let t = |v: &str| super::parse_time("--since", v);
        assert_eq!(t("1767225600000"), Ok(1_767_225_600_000));
        for (v, want) in [
            ("2026-01-01", "2026-01-01T00:00:00.000Z"),
            ("2000-02-29T12:34:56.789Z", "2000-02-29T12:34:56.789Z"),
            ("2000-02-29T12:34", "2000-02-29T12:34:00.000Z"),
            ("1969-12-31T23:59:59.5Z", "1969-12-31T23:59:59.500Z"),
        ] {
            assert_eq!(super::iso(t(v).unwrap()), want, "{v}");
        }
        for v in [
            "2026-13-01",
            "2026-01",
            "2026-01-01T25:00",
            "2026-01-01T.5",
            "today",
        ] {
            assert!(t(v).unwrap_err().contains("--since needs"), "{v}");
        }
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
