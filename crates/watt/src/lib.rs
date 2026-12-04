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

use std::collections::BTreeMap;
use std::fmt;

extern crate self as watt;

pub mod ledger;

pub use watt_client::{factor, BuiltTape, Global, OutcomeQuery, Project, Synced};
pub use watt_derive::{Category, Event};
pub use watt_rl_sdk::event::{Category, Event};
pub use watt_rl_sdk::mind::{Head, Mind};
pub use watt_rl_sdk::schema::score::HeadLabels;
use watt_rl_sdk::schema::score::SlotEvent;
pub use watt_rl_sdk::schema::spec::{ProjectSpec, Scope};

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

fn name<C: Category>(c: C) -> &'static str {
    C::VARIANTS[usize::from(c.index())]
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
        kind: name(k),
        preds: Vec::new(),
    }
}

/// A numeric field of future events (then `.sum()`/`.mean()`/... and a window).
#[must_use]
pub fn value(field: &str) -> Outcome {
    Outcome::new(format!("value({field})"))
}

impl Occurs {
    /// Only events whose category `field` is `v`.
    #[must_use]
    pub fn where_<C: Category>(mut self, field: &str, v: C) -> Self {
        self.preds.push(format!("{field}=={}", name(v)));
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

/// A declared outcome query (the text `watt-train` parses) and its quantile levels.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    query: String,
    quantiles: Vec<f64>,
}

impl From<Outcome> for OutcomeQuery {
    fn from(o: Outcome) -> Self {
        Self {
            query: o.query,
            quantiles: o.quantiles,
        }
    }
}

impl Outcome {
    const fn new(query: String) -> Self {
        Self {
            query,
            quantiles: Vec::new(),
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
        self.push(&format!(".until({})", name(k)))
    }
    /// The outcome is 0 when an event of kind `k` occurs in the window (a veto, e.g. a decline).
    #[must_use]
    pub fn unless<K: Category>(self, k: K) -> Self {
        self.push(&format!(".unless({})", name(k)))
    }
    /// How many (a number outcome).
    #[must_use]
    pub fn count(self) -> Self {
        self.push(".count()")
    }
    /// Only events of kind `k` are decision points (get this label).
    #[must_use]
    pub fn at<K: Category>(self, k: K) -> Self {
        self.push(&format!(".at({})", name(k)))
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

/// A project's whole `main`: `<bin> [--local <events.json> <out_dir>]`. Without `--local` it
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
    println!("{}", cli(&args, project, fetch, load)?);
    Ok(())
}

/// [`main`] over explicit arguments; returns the line it prints (`<n> records, spec <version>`
/// offline, `dataset <version>` after a sync).
///
/// # Errors
/// Loading, fetching, building or syncing failed.
pub fn cli<E: Event>(
    args: &[String],
    project: impl for<'a> Fn(&'a [E]) -> Project<&'a [E]>,
    fetch: fn() -> Result<Vec<E>, String>,
    load: fn(&str) -> Result<Vec<E>, String>,
) -> Result<String, String> {
    if let [flag, file, dir] = args {
        if flag == "--local" {
            let (spec, tape) = project(&load(file)?).build_local(dir.as_ref())?;
            let spec_path = std::path::Path::new(dir).join("spec.json");
            std::fs::write(&spec_path, spec.to_json())
                .map_err(|e| format!("{}: {e}", spec_path.display()))?;
            return Ok(format!(
                "{} records, spec {}",
                tape.n_records(),
                spec.version_id()
            ));
        }
    }
    let synced = project(&fetch()?).sync()?;
    Ok(format!("dataset {}", synced.dataset.version_id))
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
        let mut slot = vec![0.0f32; E::OBS_DIM];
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

/// How many events each head labels (over every entity of [`labels`]).
///
/// # Errors
/// See [`labels`].
pub fn label_counts<E: Event>(
    spec: &ProjectSpec,
    rows: &[E],
    end_ms: i64,
) -> Result<Vec<usize>, String> {
    let mut counts = vec![0; spec.head_names().len()];
    for (_, heads) in labels(spec, rows, end_ms)? {
        for (n, h) in counts.iter_mut().zip(&heads) {
            *n += match h {
                HeadLabels::Outcome(l) | HeadLabels::Rank(l) => l.iter().flatten().count(),
                HeadLabels::Act(l) => l.iter().flatten().count(),
                HeadLabels::FactoredAct(l) => l.iter().flatten().count(),
            };
        }
    }
    Ok(counts)
}
