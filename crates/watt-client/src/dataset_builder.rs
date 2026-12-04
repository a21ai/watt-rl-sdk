//! The one Dataset builder: a project's event streams plus its capabilities' outcomes become a
//! versioned training dataset in R2 and a sealed lockbox (Bitter-Lesson pilot).
//!
//! 1. Every entity's events (from [`EventSource`]) become `WT02` records, one daily shard per
//!    UTC day: `features = obs`, `actions = one label per head` ([`label_to_action`], `-1` =
//!    masked), the text embedding when present. Exact duplicate events are dropped.
//! 2. Split by day, newest last (derived, no knobs): the newest days holding at least
//!    [`LOCKBOX_FRACTION`] of records are the lockbox; the newest remaining days holding at least
//!    [`VAL_FRACTION`] of the rest are validation.
//! 3. A leakage scan ([`watt_rl_sdk::leakage::scan_target_leakage`]) over a bounded sample
//!    refuses labels that are a function of one same-row feature.
//! 4. [`BuiltDataset::publish`]: the lockbox is sealed in R2 ([`ContentStore::seal_lockbox`],
//!    local copies removed); train and val are published ([`IncrementalDataset`]); a
//!    [`DatasetEvent`] is posted to Watt.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use watt_rl_sdk::leakage::{scan_target_leakage, LeakageConfig};
use watt_rl_sdk::project::{label_to_action, EventSource, Heads};
use watt_rl_sdk::tape::{DailyWt02Sink, RecordKind};
use watt_rl_sdk::text::fnv1a_64;
use watt_rl_sdk::wire::{
    ArtifactKind, CapabilityManifest, DatasetEvent, LockboxManifest, WIRE_SCHEMA_VERSION,
};

use crate::control_client::WattControlClient;
use crate::dataset::{FilePartitionRef, IncrementalDataset};
use crate::r2_store::ContentStore;

/// Share of records the lockbox holds (newest whole days).
pub const LOCKBOX_FRACTION: f64 = 0.15;
/// Share of the remaining records validation holds (newest whole days before the lockbox).
pub const VAL_FRACTION: f64 = 0.15;
/// Rows kept for the leakage scan (reservoir sample).
pub const LEAKAGE_SAMPLE_ROWS: usize = 20_000;
/// Scrub policy recorded in the dataset manifest: numeric features and quantized embeddings.
pub const SCRUB_POLICY: &str = "wt02-numeric-event-tape-no-pii-v1";

/// A built (local) dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltDataset {
    pub project: String,
    pub model: String,
    pub dir: PathBuf,
    /// Train shards, oldest first.
    pub train: Vec<PathBuf>,
    /// Validation shards (published with train; `watt-train` validates on them).
    pub val: Vec<PathBuf>,
    /// Lockbox shards (never published for training).
    pub lockbox: Vec<PathBuf>,
    pub n_train: u64,
    pub n_val: u64,
    pub n_lockbox: u64,
    /// Start of the first validation day (`Wt02TrainConfig::val_from_ms`).
    pub val_from_ms: i64,
    pub n_duplicates: u64,
    pub n_entities: u64,
    pub heads: Vec<String>,
    pub obs_dim: usize,
    pub emb_dim: usize,
    pub schema_hash: u64,
    pub first_ts_ms: i64,
    pub last_ts_ms: i64,
}

impl BuiltDataset {
    #[must_use]
    pub const fn n_records(&self) -> u64 {
        self.n_train + self.n_val + self.n_lockbox
    }

    /// R2 dataset name of a model: `<project>-<model>` lowercased.
    #[must_use]
    pub fn r2_name(&self) -> String {
        format!("{}-{}", self.project, self.model).to_ascii_lowercase()
    }

    /// Seal the lockbox, publish train + val, post the [`DatasetEvent`] (spooled when Watt is
    /// unreachable) and return it.
    ///
    /// # Errors
    /// R2 failures (nothing is posted), or a 4xx from Watt.
    pub fn publish(
        &self,
        store: &ContentStore,
        publisher: &IncrementalDataset,
        control: Option<&WattControlClient>,
        manifest: Option<&CapabilityManifest>,
    ) -> Result<DatasetEvent, String> {
        let split_def = format!(
            "days(lockbox>={LOCKBOX_FRACTION},val>={VAL_FRACTION})|heads={}|schema={:016x}",
            self.heads.join(","),
            self.schema_hash
        );
        let (lb, lb_ref): (LockboxManifest, _) =
            store.seal_lockbox(&self.project, &self.model, &self.lockbox, &split_def, true)?;
        let parts: Vec<FilePartitionRef> = self
            .train
            .iter()
            .chain(&self.val)
            .map(|p| {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_string();
                FilePartitionRef::sealed(name, p)
            })
            .collect();
        let report = publisher.sync_file_partitions(&self.r2_name(), SCRUB_POLICY, &parts)?;
        let manifest_json = serde_json::to_vec(&report.manifest)
            .map_err(|e| format!("serialize dataset manifest: {e}"))?;
        let manifest_ref = store.put_bytes(&manifest_json, ArtifactKind::Dataset)?;
        let ev = DatasetEvent {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: now_ms(),
            project: self.project.clone(),
            model: self.model.clone(),
            version_id: format!("{:016x}", report.dataset_hash_prefix),
            manifest_url: report.manifest_url.clone(),
            manifest: manifest_ref,
            lockbox_version_id: lb.version_id,
            lockbox: lb_ref,
            n_records: self.n_records(),
            n_train: self.n_train,
            n_val: self.n_val,
            n_lockbox: self.n_lockbox,
            val_from_ms: self.val_from_ms,
            n_entities: self.n_entities,
            heads: self.heads.clone(),
            obs_dim: u32::try_from(self.obs_dim).unwrap_or(u32::MAX),
            emb_dim: u32::try_from(self.emb_dim).unwrap_or(u32::MAX),
            schema_hash: format!("{:016x}", self.schema_hash),
            first_ts_ms: self.first_ts_ms,
            last_ts_ms: self.last_ts_ms,
            capability_manifest: manifest.cloned(),
        };
        ev.validate().map_err(|e| e.to_string())?;
        if let Some(c) = control {
            c.post_dataset(&ev)?;
        }
        Ok(ev)
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Builds a [`BuiltDataset`] from a project's events and heads.
pub struct DatasetBuilder<'a> {
    project: String,
    model: String,
    source: &'a dyn EventSource,
    heads: &'a Heads<'a>,
}

impl<'a> DatasetBuilder<'a> {
    #[must_use]
    pub fn new(
        project: impl Into<String>,
        model: impl Into<String>,
        source: &'a dyn EventSource,
        heads: &'a Heads<'a>,
    ) -> Self {
        Self {
            project: project.into(),
            model: model.into(),
            source,
            heads,
        }
    }

    /// Write the daily shards under `dir` (replacing earlier ones), split and leakage-check.
    ///
    /// # Errors
    /// No heads, no events, I/O, an event with the wrong width, too few days to split, or
    /// suspected label leakage.
    pub fn build(&self, dir: &Path) -> Result<BuiltDataset, String> {
        if self.heads.is_empty() {
            return Err("no model-backed capabilities (no heads to label)".into());
        }
        let specs = self.heads.specs();
        let obs_dim = self.source.obs_dim();
        let schema_hash = self.source.schema_hash();
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let mut sink =
            DailyWt02Sink::open_fresh(dir).map_err(|e| format!("open {}: {e}", dir.display()))?;
        let mut seen: HashSet<u64> = HashSet::new();
        let mut per_day: BTreeMap<i64, u64> = BTreeMap::new();
        let mut actions = vec![0i32; specs.len()];
        let mut labels: Vec<Vec<Option<f32>>> = vec![Vec::new(); specs.len()];
        let mut key_buf: Vec<u8> = Vec::with_capacity(16 + obs_dim * 4);
        let (mut n_dup, mut n_ent) = (0u64, 0u64);
        let (mut first, mut last) = (i64::MAX, i64::MIN);
        let mut sample_x: Vec<f32> = Vec::new();
        let mut sample_y: Vec<Vec<f32>> = vec![Vec::new(); specs.len()];
        let mut sample_seen = 0u64;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut err: Option<String> = None;
        self.source.for_each_entity(&mut |events| {
            if err.is_some() || events.is_empty() {
                return;
            }
            n_ent += 1;
            for (ls, h) in labels.iter_mut().zip(&specs) {
                ls.clear();
                ls.resize(events.len(), None);
                h.labels(events, ls);
            }
            for (i, ev) in events.iter().enumerate() {
                if ev.obs.len() != obs_dim {
                    err = Some(format!(
                        "event of tenant {} has {} features, expected {obs_dim}",
                        ev.tenant_id,
                        ev.obs.len()
                    ));
                    return;
                }
                key_buf.clear();
                key_buf.extend_from_slice(&ev.tenant_id.to_le_bytes());
                key_buf.extend_from_slice(&ev.stream_id.to_le_bytes());
                key_buf.extend_from_slice(&ev.ts_ms.to_le_bytes());
                for f in &ev.obs {
                    key_buf.extend_from_slice(&f.to_le_bytes());
                }
                if !seen.insert(fnv1a_64(&key_buf)) {
                    n_dup += 1;
                    continue;
                }
                for (a, ls) in actions.iter_mut().zip(&labels) {
                    *a = label_to_action(ls[i]);
                }
                let emb = ev.emb.as_ref().map(|(s, q)| (*s, q.as_slice()));
                if let Err(e) = sink.append_record(
                    RecordKind::Event,
                    0,
                    ev.ts_ms,
                    ev.tenant_id,
                    ev.stream_id,
                    schema_hash,
                    &ev.obs,
                    emb,
                    &actions,
                    &[],
                    0.0,
                ) {
                    err = Some(format!("append record: {e}"));
                    return;
                }
                *per_day.entry(ev.ts_ms.div_euclid(86_400_000)).or_default() += 1;
                first = first.min(ev.ts_ms);
                last = last.max(ev.ts_ms);
                // Reservoir sample for the leakage scan.
                sample_seen += 1;
                let slot = if (sample_seen as usize) <= LEAKAGE_SAMPLE_ROWS {
                    Some(sample_seen as usize - 1)
                } else {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let j = (rng % sample_seen) as usize;
                    (j < LEAKAGE_SAMPLE_ROWS).then_some(j)
                };
                if let Some(j) = slot {
                    if j == sample_x.len() / obs_dim.max(1) {
                        sample_x.extend_from_slice(&ev.obs);
                        for (ys, a) in sample_y.iter_mut().zip(&actions) {
                            ys.push(if *a < 0 { f32::NAN } else { *a as f32 });
                        }
                    } else {
                        sample_x[j * obs_dim..(j + 1) * obs_dim].copy_from_slice(&ev.obs);
                        for (ys, a) in sample_y.iter_mut().zip(&actions) {
                            ys[j] = if *a < 0 { f32::NAN } else { *a as f32 };
                        }
                    }
                }
            }
        })?;
        if let Some(e) = err {
            return Err(e);
        }
        sink.flush().map_err(|e| format!("flush: {e}"))?;
        let total: u64 = per_day.values().sum();
        if total == 0 {
            return Err("no events".into());
        }
        let cfg = LeakageConfig::default();
        for (h, ys) in specs.iter().zip(&sample_y) {
            scan_target_leakage(h.capability, &sample_x, obs_dim, ys, &cfg)
                .into_result()
                .map_err(|e| format!("label leakage in `{}`: {e}", h.capability))?;
        }
        let days: Vec<(i64, u64)> = per_day.into_iter().collect();
        let (lockbox_days, n_lockbox) = newest_days_holding(&days, LOCKBOX_FRACTION);
        let rest = &days[..days.len() - lockbox_days];
        let (val_days, n_val) = newest_days_holding(rest, VAL_FRACTION);
        if rest.len() <= val_days || n_lockbox == 0 {
            return Err(format!(
                "{} day(s) of events: need at least 3 (train, val, lockbox)",
                days.len()
            ));
        }
        let path_of = |day: i64| -> PathBuf {
            let b = watt_rl_sdk::tape::yyyymmdd_from_ts_ms(day * 86_400_000);
            dir.join(format!(
                "{}.wt02",
                std::str::from_utf8(&b).unwrap_or("19700101")
            ))
        };
        let train_days = &rest[..rest.len() - val_days];
        Ok(BuiltDataset {
            project: self.project.clone(),
            model: self.model.clone(),
            dir: dir.to_path_buf(),
            train: train_days.iter().map(|d| path_of(d.0)).collect(),
            val: rest[rest.len() - val_days..]
                .iter()
                .map(|d| path_of(d.0))
                .collect(),
            lockbox: days[days.len() - lockbox_days..]
                .iter()
                .map(|d| path_of(d.0))
                .collect(),
            n_train: train_days.iter().map(|d| d.1).sum(),
            n_val,
            n_lockbox,
            val_from_ms: rest[rest.len() - val_days].0 * 86_400_000,
            n_duplicates: n_dup,
            n_entities: n_ent,
            heads: self
                .heads
                .names()
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            obs_dim,
            emb_dim: self.source.emb_dim(),
            schema_hash,
            first_ts_ms: first,
            last_ts_ms: last,
        })
    }
}

/// The fewest newest days whose records reach `fraction` of `days`' total (at least one day
/// when `days` is non-empty). Returns `(days, records)`.
fn newest_days_holding(days: &[(i64, u64)], fraction: f64) -> (usize, u64) {
    let total: u64 = days.iter().map(|d| d.1).sum();
    let want = (total as f64 * fraction).ceil() as u64;
    let mut n = 0u64;
    for (k, d) in days.iter().rev().enumerate() {
        n += d.1;
        if n >= want.max(1) {
            return (k + 1, n);
        }
    }
    (days.len(), n)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use watt_rl_sdk::capability::{CapabilityRegistry, OpsCapability, OwnedCtx, ProposedAction};
    use watt_rl_sdk::project::EventRecord;

    /// Synthetic project: tenant `t` sends events every hour for 10 days; stream 1 events are
    /// "positive" for the `alert` head when feature 1 > 0.5; stream 0 events are unlabeled.
    pub(crate) struct Toy;
    impl EventSource for Toy {
        fn obs_dim(&self) -> usize {
            3
        }
        fn schema_hash(&self) -> u64 {
            0xAB
        }
        fn for_each_entity(&self, visit: &mut dyn FnMut(&[EventRecord])) -> Result<(), String> {
            for t in 0..20u32 {
                let mut evs = Vec::new();
                for h in 0..240i64 {
                    let ts = 1_800_000_000_000 + h * 3_600_000 + i64::from(t) * 1000;
                    let x = ((h * 7 + i64::from(t) * 3) % 10) as f32 / 10.0;
                    evs.push(EventRecord {
                        tenant_id: t,
                        stream_id: (h % 2) as u16,
                        ts_ms: ts,
                        obs: vec![1.0, x, (h % 24) as f32],
                        emb: None,
                        raw: None,
                    });
                }
                // An exact duplicate is dropped.
                evs.push(evs[5].clone());
                evs.sort_by_key(|e| e.ts_ms);
                visit(&evs);
            }
            Ok(())
        }
    }

    pub(crate) struct Alert;
    impl OpsCapability<OwnedCtx<()>, ()> for Alert {
        fn id(&self) -> &'static str {
            "measure_alert"
        }
        fn write_flag(&self) -> &'static str {
            "ENABLE_ALERT"
        }
        fn propose<'a>(&self, _ctx: &()) -> Option<ProposedAction> {
            None
        }
        fn head(&self) -> Option<&'static str> {
            Some("alert")
        }
        fn metric(&self) -> Option<&'static str> {
            Some("first_fire_f2")
        }
        fn label(&self, events: &[EventRecord], i: usize) -> Option<f32> {
            // Outcome = the NEXT event's feature 1 (not a same-row function: no leakage).
            let e = &events[i];
            (e.stream_id == 1).then(|| {
                events
                    .get(i + 1)
                    .map_or(0.0, |n| f32::from(u8::from(n.obs[1] > 0.5)))
            })
        }
    }

    pub(crate) fn registry() -> CapabilityRegistry<OwnedCtx<()>, ()> {
        CapabilityRegistry::new().with_capability(Alert)
    }

    #[test]
    fn builds_labels_splits_and_dedups() {
        let reg = registry();
        let heads = Heads::from_registry(&reg).unwrap();
        let dir = std::env::temp_dir().join(format!("watt_ds_builder_{}", std::process::id()));
        let built = DatasetBuilder::new("toy", "Gen", &Toy, &heads)
            .build(&dir)
            .unwrap();
        assert_eq!(built.n_records(), 20 * 240);
        assert_eq!(built.n_duplicates, 20);
        assert_eq!(built.n_entities, 20);
        assert_eq!(built.heads, vec!["alert".to_string()]);
        assert!(built.n_lockbox as f64 >= 0.15 * built.n_records() as f64);
        assert!(!built.train.is_empty() && !built.val.is_empty() && !built.lockbox.is_empty());
        assert!(built.val_from_ms > built.first_ts_ms);
        // Labels: stream 0 masked (-1), stream 1 labeled 0/1.
        let bytes = fs::read(&built.train[0]).unwrap();
        let mut r = watt_rl_sdk::tape::Wt02ShardReader::new(&bytes).unwrap();
        let (mut masked, mut labeled) = (0, 0);
        while let Some(Ok(raw)) = r.next_raw() {
            let rec = watt_rl_sdk::tape::TapeRecordRef::decode(raw).unwrap();
            match (rec.stream_id, rec.action(0)) {
                (0, Some(-1)) => masked += 1,
                (1, Some(0 | 1)) => labeled += 1,
                other => panic!("unexpected {other:?}"),
            }
        }
        assert!(masked > 0 && labeled > 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_a_label_that_copies_a_feature() {
        struct Leaky;
        impl OpsCapability<OwnedCtx<()>, ()> for Leaky {
            fn id(&self) -> &'static str {
                "leaky"
            }
            fn write_flag(&self) -> &'static str {
                "X"
            }
            fn propose<'a>(&self, _ctx: &()) -> Option<ProposedAction> {
                None
            }
            fn head(&self) -> Option<&'static str> {
                Some("leaky")
            }
            fn label(&self, events: &[EventRecord], i: usize) -> Option<f32> {
                Some(f32::from(u8::from(events[i].obs[1] > 0.5)))
            }
        }
        let reg: CapabilityRegistry<OwnedCtx<()>, ()> =
            CapabilityRegistry::new().with_capability(Leaky);
        let heads = Heads::from_registry(&reg).unwrap();
        let dir = std::env::temp_dir().join(format!("watt_ds_leak_{}", std::process::id()));
        let err = DatasetBuilder::new("toy", "Gen", &Toy, &heads)
            .build(&dir)
            .unwrap_err();
        assert!(err.contains("leakage"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn newest_days_reach_the_fraction() {
        let days = [(1, 50), (2, 30), (3, 10), (4, 10)];
        assert_eq!(newest_days_holding(&days, 0.15), (2, 20));
        assert_eq!(newest_days_holding(&days, 0.05), (1, 10));
        assert_eq!(newest_days_holding(&days[..1], 0.15), (1, 50));
        assert_eq!(newest_days_holding(&[], 0.15), (0, 0));
    }
}
