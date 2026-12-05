//! The Watt project interface: everything a project writes.
//!
//! ```ignore
//! use watt::{days, ms, occurs, Category, Event, Project};
//!
//! #[derive(Clone, Copy, Category)]
//! enum Kind { Inbound, Outbound, JobBooked }
//!
//! #[derive(Event)]
//! struct TapeRow<'a> {
//!     #[watt(entity)] thread_id: u64,
//!     #[watt(ts)]     ts_ms: i64,
//!     #[watt(kind)]   kind: Kind,
//!     amount: f32,
//!     #[watt(text)]   emb: &'a [i8],
//! }
//!
//! Project::new("acme-glass", "Glassy")
//!     .events(&rows)
//!     .outcome("measure_alert", occurs(Kind::JobBooked).within(days(7)).at(Kind::Inbound))
//!     .latency(ms(5))
//!     .sync()?;
//! ```
//!
//! Serving needs no project code either: [`serve::Server`] takes the spec JSON and a champion,
//! eats the same JSONL rows the tape sync writes, and returns picks with the exact propensity
//! to log (see the [`serve`] module for the snippet to paste).

use std::collections::BTreeMap;
use std::fmt;

extern crate self as watt;

pub mod ledger;
pub mod rows;
pub mod serve;
pub use rows::{build_rows_local, load_rows, sync_rows, sync_rows_with_stored_spec};

pub use watt_client::{factor, BuiltTape, FactorPropensity, Global, OutcomeQuery, Project, Synced};
pub use watt_derive::{Category, Event};
pub use watt_rl_sdk::event::{Category, Event, FilterValue};
pub use watt_rl_sdk::mind::{Head, Mind};
pub use watt_rl_sdk::schema::score::HeadLabels;
use watt_rl_sdk::schema::score::SlotEvent;
pub use watt_rl_sdk::schema::spec::{ProjectSpec, RowFormat, Scope};
/// A simulator cartridge needs only `watt`: `use watt::{export_cabi_env, CartridgeEnv, Rng};`.
pub use watt_rl_sdk::{
    export_cabi_env, export_watt_ppo_cabi, export_watt_ppo_cabi_multi, CartridgeEnv,
    CartridgeEnvAdapter, CartridgeMultiEnv, CartridgeMultiEnvAdapter, CartridgeStep, Rng,
};

/// Paths the derives expand to. Not part of the API.
#[doc(hidden)]
pub mod __private {
    pub use watt_rl_sdk::event::*;
    pub use watt_rl_sdk::schema::spec::FieldType;
}

/// Milliseconds.
#[must_use]
pub const fn ms(n: i64) -> i64 {
    n
}
/// Seconds in milliseconds.
#[must_use]
pub const fn secs(n: i64) -> i64 {
    n * 1_000
}
/// Minutes in milliseconds.
#[must_use]
pub const fn minutes(n: i64) -> i64 {
    n * 60_000
}
/// Hours in milliseconds.
#[must_use]
pub const fn hours(n: i64) -> i64 {
    n * 3_600_000
}
/// Days in milliseconds.
#[must_use]
pub const fn days(n: i64) -> i64 {
    n * 86_400_000
}

/// An event pattern under construction: `occurs(Kind::X)[.where_..(..)]`, then a window.
#[derive(Debug, Clone)]
pub struct Occurs {
    kind: &'static str,
    preds: Vec<String>,
}

/// Events of kind `k` in the future window (then `.within(d)` etc.).
#[must_use]
pub fn occurs<K: Category>(k: K) -> Occurs {
    Occurs {
        kind: k.query_text(),
        preds: Vec::new(),
    }
}

/// A numeric field of future events (then `.sum()`/`.mean()`/... and a window). It reads every
/// event in the window; narrow it with `.on(Kind::X)` and `.where_(..)` / `.where_gt(..)` /
/// `.where_lt(..)`, as for [`occurs`].
#[must_use]
pub fn value(field: &str) -> Outcome {
    Outcome::new(format!("value({field})"))
}

impl Occurs {
    /// Only events whose category `field` is `v` (`C::V`), or bool `field` is `v` (`true`).
    #[must_use]
    pub fn where_(mut self, field: &str, v: impl FilterValue) -> Self {
        self.preds.push(format!("{field}=={}", v.query_text()));
        self
    }
    /// Only events whose number `field` is above `v`.
    #[must_use]
    pub fn where_gt(mut self, field: &str, v: f64) -> Self {
        self.preds.push(format!("{field}>{v}"));
        self
    }
    /// Only events whose number `field` is below `v`.
    #[must_use]
    pub fn where_lt(mut self, field: &str, v: f64) -> Self {
        self.preds.push(format!("{field}<{v}"));
        self
    }
    fn pattern(&self) -> String {
        if self.preds.is_empty() {
            self.kind.to_string()
        } else {
            format!("{}.where({})", self.kind, self.preds.join(","))
        }
    }
    fn outcome(&self) -> Outcome {
        Outcome::new(format!("occurs({})", self.pattern()))
    }
    /// Within `d` ms after the event.
    #[must_use]
    pub fn within(&self, d: i64) -> Outcome {
        self.outcome().within(d)
    }
    /// In `[t + offset, t + offset + d]`.
    #[must_use]
    pub fn between(&self, offset: i64, d: i64) -> Outcome {
        self.outcome().between(offset, d)
    }
    /// Before the next event of kind `k`.
    #[must_use]
    pub fn until<K: Category>(&self, k: K) -> Outcome {
        self.outcome().until(k)
    }
}

/// A declared outcome query (the text `watt-train` parses), its quantile levels and its live
/// path's prediction field.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    query: String,
    quantiles: Vec<f64>,
    live: Option<String>,
    scope: Option<Scope>,
}

impl From<Outcome> for OutcomeQuery {
    fn from(o: Outcome) -> Self {
        Self {
            query: o.query,
            quantiles: o.quantiles,
            live: o.live,
            scope: o.scope,
        }
    }
}

impl Outcome {
    const fn new(query: String) -> Self {
        Self {
            query,
            quantiles: Vec::new(),
            live: None,
            scope: None,
        }
    }
    fn push(mut self, s: &str) -> Self {
        self.query.push_str(s);
        self
    }
    /// Number outcomes: predict these calibrated quantile levels (each in `(0, 1)`, strictly
    /// increasing), e.g. `.quantiles(&[0.1, 0.5, 0.9])`. Checked at spec time.
    #[must_use]
    pub fn quantiles(mut self, levels: &[f64]) -> Self {
        self.quantiles = levels.to_vec();
        self
    }
    /// The live decision path's prediction of this outcome is the number `field` of each
    /// scored event (e.g. a heuristic's probability): `watt-train` scores it on the lockbox
    /// rows the candidate is scored on, and promotion needs a strict beat over it.
    #[must_use]
    pub fn live(mut self, field: &str) -> Self {
        self.live = Some(field.to_string());
        self
    }
    /// The stream the query reads after the decision: [`Scope::Entity`] (the default, the
    /// entity's own later events), [`Scope::Group`] or [`Scope::Global`]. A fleet head: the
    /// decision point (`.at(..)`) is still the entity's event; the label window starts
    /// strictly after its timestamp.
    #[must_use]
    pub fn scope(mut self, scope: Scope) -> Self {
        self.scope = (scope != Scope::Entity).then_some(scope);
        self
    }
    /// `.scope(Scope::Global)`: the query reads the project-wide global stream
    /// (`Project::global`), e.g. "fleet `net_usd` over 15 min after this node's step".
    #[must_use]
    pub fn global(self) -> Self {
        self.scope(Scope::Global)
    }
    /// `.scope(Scope::Group)`: the query reads later events of any entity sharing the
    /// decision's `#[watt(group)]` id (no group id → no label).
    #[must_use]
    pub fn group(self) -> Self {
        self.scope(Scope::Group)
    }
    #[must_use]
    pub fn within(self, d: i64) -> Self {
        self.push(&format!(".within({d}ms)"))
    }
    /// Same as [`Self::within`] (reads better after an aggregate).
    #[must_use]
    pub fn over(self, d: i64) -> Self {
        self.within(d)
    }
    #[must_use]
    pub fn between(self, offset: i64, d: i64) -> Self {
        self.push(&format!(".between({offset}ms,{d}ms)"))
    }
    #[must_use]
    pub fn until<K: Category>(self, k: K) -> Self {
        self.push(&format!(".until({})", k.query_text()))
    }
    /// The outcome is 0 when an event of kind `k` occurs in the window (a veto, e.g. a decline).
    #[must_use]
    pub fn unless<K: Category>(self, k: K) -> Self {
        self.push(&format!(".unless({})", k.query_text()))
    }
    /// [`value`] outcomes: aggregate only events of kind `k`.
    #[must_use]
    pub fn on<K: Category>(self, k: K) -> Self {
        self.push(&format!(".on({})", k.query_text()))
    }
    /// [`value`] outcomes: only events whose category / bool `field` is `v`.
    #[must_use]
    pub fn where_(self, field: &str, v: impl FilterValue) -> Self {
        self.push(&format!(".where({field}=={})", v.query_text()))
    }
    /// [`value`] outcomes: only events whose number `field` is above `v`.
    #[must_use]
    pub fn where_gt(self, field: &str, v: f64) -> Self {
        self.push(&format!(".where({field}>{v})"))
    }
    /// [`value`] outcomes: only events whose number `field` is below `v`.
    #[must_use]
    pub fn where_lt(self, field: &str, v: f64) -> Self {
        self.push(&format!(".where({field}<{v})"))
    }
    /// How many (a number outcome).
    #[must_use]
    pub fn count(self) -> Self {
        self.push(".count()")
    }
    /// Only events of kind `k` are decision points (get this label).
    #[must_use]
    pub fn at<K: Category>(self, k: K) -> Self {
        self.push(&format!(".at({})", k.query_text()))
    }
    #[must_use]
    pub fn sum(self) -> Self {
        self.push(".sum()")
    }
    #[must_use]
    pub fn mean(self) -> Self {
        self.push(".mean()")
    }
    #[must_use]
    pub fn max(self) -> Self {
        self.push(".max()")
    }
    #[must_use]
    pub fn min(self) -> Self {
        self.push(".min()")
    }
    #[must_use]
    pub fn last(self) -> Self {
        self.push(".last()")
    }
}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.query)
    }
}

/// A project's whole `main`: `<bin> [--local <events.json> <out_dir> | --watch]`. Without `--local` it
/// syncs `project` over `fetch()`; with it, builds offline from `load(<events.json>)`.
///
/// # Errors
/// See [`cli`].
pub fn main<E: Event>(
    project: impl for<'a> Fn(&'a [E]) -> Project<&'a [E]>,
    fetch: fn() -> Result<Vec<E>, String>,
    load: fn(&str) -> Result<Vec<E>, String>,
) -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--watch") {
        return watch(&project, fetch);
    }
    println!("{}", cli(&args, project, fetch, load)?);
    Ok(())
}

/// `--watch`: poll the source every [`WATCH_POLL`] and sync once new events have waited
/// [`WATCH_DEBOUNCE`] (a burst of ledger rows becomes one dataset). Errors are logged and
/// retried; Watt ignores a re-posted dataset version, so a redundant sync is harmless.
fn watch<E: Event>(
    project: &impl for<'a> Fn(&'a [E]) -> Project<&'a [E]>,
    fetch: fn() -> Result<Vec<E>, String>,
) -> Result<(), String> {
    let mut synced: Option<usize> = None;
    let mut pending: Option<std::time::Instant> = None;
    loop {
        match fetch() {
            Ok(rows) if synced != Some(rows.len()) => {
                let since = *pending.get_or_insert_with(std::time::Instant::now);
                if synced.is_none() || since.elapsed() >= WATCH_DEBOUNCE {
                    match project(&rows).sync() {
                        Ok(s) => {
                            println!("{} events: dataset {}", rows.len(), s.dataset.version_id);
                            synced = Some(rows.len());
                            pending = None;
                        }
                        Err(e) => eprintln!("sync: {e}"),
                    }
                }
            }
            Ok(_) => {}
            Err(e) => eprintln!("fetch: {e}"),
        }
        std::thread::sleep(WATCH_POLL);
    }
}

/// How often `--watch` polls the event source.
pub const WATCH_POLL: std::time::Duration = std::time::Duration::from_secs(15);
/// How long new events wait before `--watch` syncs them.
pub const WATCH_DEBOUNCE: std::time::Duration = std::time::Duration::from_secs(60);

/// [`main`] over explicit arguments; returns the line it prints (`<n> records, spec <version>`
/// offline, then a `warning: <head>: ..` line per [`label_summary`] warning; `dataset
/// <version>` after a sync; the spec JSON for `--print-spec`, built from the fetched events
/// without syncing). Any other argument is refused, never a sync.
///
/// # Errors
/// Loading, fetching, building or syncing failed.
pub fn cli<E: Event>(
    args: &[String],
    project: impl for<'a> Fn(&'a [E]) -> Project<&'a [E]>,
    fetch: fn() -> Result<Vec<E>, String>,
    load: fn(&str) -> Result<Vec<E>, String>,
) -> Result<String, String> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        // The spec depends on the events (their text width), so build them offline; no sync.
        ["--print-spec"] => {
            let dir = std::env::temp_dir().join(format!("watt-print-spec-{}", std::process::id()));
            let built = project(&fetch()?).build_local(&dir);
            let _ = std::fs::remove_dir_all(&dir);
            Ok(built?.0.to_json())
        }
        ["--local", file, dir] => {
            let rows = load(file)?;
            let built = project(&rows).build_local(dir.as_ref())?;
            local_report(dir.as_ref(), &built, &rows)
        }
        [] | ["--sync"] => {
            let synced = project(&fetch()?).sync()?;
            Ok(format!("dataset {}", synced.dataset.version_id))
        }
        // An unknown flag never falls through to a live sync.
        _ => Err("usage: [--sync] | --local <rows> <out_dir> | --print-spec | --watch".into()),
    }
}

/// Write `spec.json` next to a `--local` tape under `dir`; the `<n> records, spec <version>`
/// line and a `warning: <head>: ..` line per [`label_summary`] warning over `rows`.
fn local_report<E: Event>(
    dir: &std::path::Path,
    (spec, tape): &(ProjectSpec, BuiltTape),
    rows: &[E],
) -> Result<String, String> {
    let spec_path = dir.join("spec.json");
    std::fs::write(&spec_path, spec.to_json())
        .map_err(|e| format!("{}: {e}", spec_path.display()))?;
    let mut out = format!("{} records, spec {}", tape.n_records(), spec.version_id());
    for h in label_summary(spec, rows, tape.last_ts_ms)? {
        if let Some(w) = h.warning {
            out.push_str(&format!("\nwarning: {}: {w}", h.head));
        }
    }
    Ok(out)
}

/// A project over row files, with a global stream: `(entity events, global events)`.
pub type RowsProject<'a, E> = Project<&'a [E], Global<&'a [E]>>;

/// Reads row paths (files or directories) into `(entity events, global events)`.
pub type LoadRows<E> = fn(&[std::path::PathBuf]) -> Result<(Vec<E>, Vec<E>), String>;

/// The whole `main` of a project fed by row files (an exporter writes them; nothing links
/// this SDK): see [`rows_cli`]; prints its line.
///
/// # Errors
/// See [`rows_cli`].
pub fn rows_main<E: Event>(
    project: impl for<'a> Fn(&'a [E], &'a [E]) -> RowsProject<'a, E>,
    load: LoadRows<E>,
    env: &str,
) -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    println!("{}", rows_cli(&args, project, load, env)?);
    Ok(())
}

/// [`rows_main`] over explicit arguments; `load` reads row paths (files or directories) into
/// `(entity events, global events)`:
///
/// - `--local <paths..> <out_dir>`: build the tape and `spec.json` under `out_dir`, offline;
///   returns [`cli`]'s `--local` lines (label warnings are over the entity events);
/// - `--sync [<paths..>]`: build and sync (`WATT_*` / R2 configuration as [`Project::sync`]);
///   no paths = the paths in `$env` (`:`-separated); no arguments at all = `--sync`;
/// - `--print-spec`: the spec JSON (no rows read).
///
/// # Errors
/// A bad flag, missing paths, or loading, building or syncing failed.
pub fn rows_cli<E: Event>(
    args: &[String],
    project: impl for<'a> Fn(&'a [E], &'a [E]) -> RowsProject<'a, E>,
    load: LoadRows<E>,
    env: &str,
) -> Result<String, String> {
    let usage = || {
        format!("usage: --local <rows.jsonl|dir>.. <out_dir> | --sync [<rows.jsonl|dir>..] (default ${env}) | --print-spec")
    };
    let paths = |a: &[String]| a.iter().map(std::path::PathBuf::from).collect::<Vec<_>>();
    match (
        args.first().map(String::as_str),
        args.get(1..).unwrap_or_default(),
    ) {
        (Some("--print-spec"), []) => Ok(project(&[], &[]).spec::<E>(0)?.to_json()),
        (Some("--local"), [rows @ .., dir]) if !rows.is_empty() => {
            let (events, global) = load(&paths(rows))?;
            let built = project(&events, &global).build_local(dir.as_ref())?;
            local_report(dir.as_ref(), &built, &events)
        }
        (None | Some("--sync"), rows) => {
            let rows = if rows.is_empty() {
                let list = std::env::var(env)
                    .map_err(|_| format!("no rows: pass paths or set ${env}\n{}", usage()))?;
                list.split(':')
                    .filter(|p| !p.is_empty())
                    .map(Into::into)
                    .collect()
            } else {
                paths(rows)
            };
            let (events, global) = load(&rows)?;
            let synced = project(&events, &global).sync()?;
            let (n, g, v) = (events.len(), global.len(), synced.dataset.version_id);
            Ok(format!("{n} events, {g} global: dataset {v}"))
        }
        _ => Err(usage()),
    }
}

/// Every head's labels per entity (entity id order, events in stream order), computed exactly
/// as `watt-train` computes them from the tape; the window of the last event ends at `end_ms`.
///
/// # Errors
/// An invalid spec.
pub fn labels<E: Event>(
    spec: &ProjectSpec,
    rows: &[E],
    end_ms: i64,
) -> Result<Vec<(u64, Vec<HeadLabels>)>, String> {
    let compiled = spec.compile().map_err(|e| e.to_string())?;
    let mut by: BTreeMap<u64, Vec<(u16, i64, Vec<f32>)>> = BTreeMap::new();
    for e in rows {
        let mut slot = vec![0.0f32; e.slot_width()];
        e.encode(&mut slot);
        by.entry(e.entity())
            .or_default()
            .push((e.kind(), e.ts_ms(), slot));
    }
    Ok(by
        .into_iter()
        .map(|(entity, evs)| {
            let slots: Vec<SlotEvent<'_>> = evs
                .iter()
                .map(|(kind, ts_ms, f)| SlotEvent {
                    schema: &spec.events,
                    kind: *kind,
                    ts_ms: *ts_ms,
                    features: f,
                })
                .collect();
            (entity, compiled.labels(&slots, end_ms))
        })
        .collect())
}

/// One head's labels over every entity of [`labels`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelSummary {
    pub head: String,
    /// Events with a label.
    pub labelled: usize,
    /// Positive labels, for a bool outcome.
    pub positives: Option<usize>,
    /// Why these labels cannot train the head, if they cannot: no labels, or a bool head with
    /// one class (with the likely cause, e.g. a window longer than the rows' time span).
    pub warning: Option<String>,
}

/// Per head: labelled events, positives (bool outcomes) and a warning for a head that would
/// train on nothing or on a constant. Assert `warning.is_none()` in a local test.
///
/// # Errors
/// See [`labels`].
pub fn label_summary<E: Event>(
    spec: &ProjectSpec,
    rows: &[E],
    end_ms: i64,
) -> Result<Vec<LabelSummary>, String> {
    use watt_rl_sdk::schema::outcome::{label_warning, Query, ValueType};
    let names = spec.head_names();
    let mut totals = vec![(0, 0); names.len()];
    for (_, heads) in labels(spec, rows, end_ms)? {
        for (t, h) in totals.iter_mut().zip(&heads) {
            let (n, p) = h.counts();
            *t = (t.0 + n, t.1 + p);
        }
    }
    let span = end_ms - rows.iter().map(Event::ts_ms).min().unwrap_or(end_ms);
    Ok(names
        .iter()
        .zip(totals)
        .enumerate()
        .map(|(i, (head, (labelled, p)))| {
            let q = spec
                .outcomes
                .get(i)
                .and_then(|o| Query::parse(&o.query).ok());
            let positives = q
                .as_ref()
                .filter(|q| q.value_type() == ValueType::Bool)
                .map(|_| p);
            LabelSummary {
                head: (*head).to_string(),
                labelled,
                positives,
                warning: label_warning(q.as_ref(), labelled, positives, span),
            }
        })
        .collect())
}

/// How many events each head labels (over every entity of [`labels`]).
///
/// # Errors
/// See [`labels`].
pub fn label_counts<E: Event>(
    spec: &ProjectSpec,
    rows: &[E],
    end_ms: i64,
) -> Result<Vec<usize>, String> {
    Ok(label_summary(spec, rows, end_ms)?
        .into_iter()
        .map(|s| s.labelled)
        .collect())
}
