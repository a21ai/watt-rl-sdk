//! The Watt project interface: everything a project writes.

use std::collections::BTreeMap;

extern crate self as watt;

pub mod ledger;
pub mod rows;
pub use rows::{build_rows_local, load_rows, sync_rows, sync_rows_with_stored_spec};

pub use watt_client::{
    embed_image, embed_text, factor, quantize_unit_i8, Act, AppendStats, BuiltTape,
    FactorPropensity, HeadMaturity, Outcome, Project, Rank, RefSlotCoverage, ShardSummary,
    SplitBounds, Synced, TapeIntegrity, TapeSyncWriter, WattEmbedClient, DAY_MS, EMBED_MODEL,
};
pub use watt_derive::{Category, Event};
pub use watt_rl_sdk::event::{Category, Event, FilterValue};
pub use watt_rl_sdk::mind::{
    pack_ensemble, unpack_ensemble, Act as ActHandle, Decision, Head, Mind, MindStats,
    ENSEMBLE_MAGIC, GLOBAL_ENTITY_ID, MAX_ENSEMBLE,
};
pub use watt_rl_sdk::schema::score::HeadLabels;
use watt_rl_sdk::schema::score::SlotEvent;
pub use watt_rl_sdk::schema::spec::{ProjectSpec, RowFormat, Scope};
pub use watt_rl_sdk::MAX_REF_SLOTS;
pub use watt_rl_sdk::{
    export_cabi_env, export_watt_ppo_cabi, export_watt_ppo_cabi_multi, AdaptiveLoops, CartridgeEnv,
    CartridgeEnvAdapter, CartridgeMultiEnv, CartridgeMultiEnvAdapter, CartridgeStep, Rng,
};

#[doc(hidden)]
pub mod __private {
    pub use watt_rl_sdk::event::*;
    pub use watt_rl_sdk::schema::spec::FieldType;
}

macro_rules! duration_fns {
    ($(($name:ident, $mul:expr)),+ $(,)?) => {$(
        #[must_use]
        pub const fn $name(n: i64) -> i64 { n * $mul }
    )+};
}
duration_fns!(
    (ms, 1),
    (secs, 1_000),
    (minutes, 60_000),
    (hours, 3_600_000),
    (days, 86_400_000)
);

/// Event pattern under construction: `occurs(Kind::X)[.where_..(..)]`, then a window.
#[derive(Debug, Clone)]
pub struct Occurs {
    kind: &'static str,
    preds: Vec<String>,
}

#[must_use]
pub fn occurs<K: Category>(k: K) -> Occurs {
    Occurs {
        kind: k.query_text(),
        preds: Vec::new(),
    }
}

#[must_use]
pub fn value(field: &str) -> Outcome {
    Outcome::new(format!("value({field})"))
}

impl Occurs {
    #[must_use]
    pub fn where_(mut self, field: &str, v: impl FilterValue) -> Self {
        self.preds.push(format!("{field}=={}", v.query_text()));
        self
    }
    #[must_use]
    pub fn where_gt(mut self, field: &str, v: f64) -> Self {
        self.preds.push(format!("{field}>{v}"));
        self
    }
    #[must_use]
    pub fn where_lt(mut self, field: &str, v: f64) -> Self {
        self.preds.push(format!("{field}<{v}"));
        self
    }
    fn outcome(&self) -> Outcome {
        let pat = if self.preds.is_empty() {
            self.kind.to_string()
        } else {
            format!("{}.where({})", self.kind, self.preds.join(","))
        };
        Outcome::new(format!("occurs({pat})"))
    }
    #[must_use]
    pub fn within(&self, d: i64) -> Outcome {
        self.outcome().within(d)
    }
    #[must_use]
    pub fn between(&self, offset: i64, d: i64) -> Outcome {
        self.outcome().between(offset, d)
    }
    #[must_use]
    pub fn until<K: Category>(&self, k: K) -> Outcome {
        self.outcome().until(k)
    }
}

/// Project `main`: `[--sync] | --local <rows> <out_dir> | --print-spec`.
///
/// # Errors
/// See [`cli`].
pub fn main<E: Event>(
    project: impl for<'a> Fn(&'a [E]) -> Project<'a, E>,
    fetch: fn() -> Result<Vec<E>, String>,
    load: fn(&str) -> Result<Vec<E>, String>,
) -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    println!("{}", cli(&args, project, fetch, load)?);
    Ok(())
}

/// [`main`] over explicit arguments.
///
/// # Errors
/// Loading, fetching, building, or syncing failed.
pub fn cli<E: Event>(
    args: &[String],
    project: impl for<'a> Fn(&'a [E]) -> Project<'a, E>,
    fetch: fn() -> Result<Vec<E>, String>,
    load: fn(&str) -> Result<Vec<E>, String>,
) -> Result<String, String> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["--print-spec"] => {
            let dir = std::env::temp_dir().join(format!("watt-print-spec-{}", std::process::id()));
            let built = project(&fetch()?).build_local(&dir);
            let _ = std::fs::remove_dir_all(&dir);
            Ok(built?.0.to_json())
        }
        ["--local", file, dir] => {
            let rows = load(file)?;
            let dir: &std::path::Path = dir.as_ref();
            let (spec, tape) = project(&rows).build_local(dir)?;
            let spec_path = dir.join("spec.json");
            std::fs::write(&spec_path, spec.to_json())
                .map_err(|e| format!("{}: {e}", spec_path.display()))?;
            let mut out = format!("{} records, spec {}", tape.n_records(), spec.version_id());
            for h in label_summary(&spec, &rows, tape.last_ts_ms)? {
                if let Some(w) = h.warning {
                    out.push_str(&format!("\nwarning: {}: {w}", h.head));
                }
            }
            Ok(out)
        }
        [] | ["--sync"] => {
            let synced = project(&fetch()?).sync()?;
            Ok(format!("dataset {}", synced.dataset.version_id))
        }
        _ => Err("usage: [--sync] | --local <rows> <out_dir> | --print-spec".into()),
    }
}

/// Every head's labels per entity, computed identically to `watt-train`.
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
                .map(|(kind, ts_ms, features)| SlotEvent {
                    schema: &spec.events,
                    kind: *kind,
                    ts_ms: *ts_ms,
                    features,
                })
                .collect();
            (entity, compiled.labels(&slots, end_ms))
        })
        .collect())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelSummary {
    pub head: String,
    pub labelled: usize,
    pub positives: Option<usize>,
    pub warning: Option<String>,
}

/// Per-head label counts and training-readiness warnings.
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
