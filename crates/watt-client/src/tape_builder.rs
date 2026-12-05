//! The tape builder: a project's events (`#[derive(watt::Event)]`) become a versioned,
//! label-free training tape in R2 plus a sealed lockbox. Labels are computed by `watt-train`
//! from the tape and the project spec (`watt_train_schema::score::CompiledSpec::labels`).
//!
//! 1. Events (and `Project::global` events) are written as `WT02` records in time order (stable),
//!    one daily shard per UTC day: `features` = the derived slot ([`Event::encode`]), `emb` = the
//!    text embedding, `stream_id` = kind, `tenant_id` = `mind::tenant_id` of the entity (the
//!    runtime's fold; 0 and flag `GLOBAL` for global events), `#[watt(group)]` = flag `HAS_GROUP`
//!    and `group_id`, no actions. Exact duplicate events are dropped.
//! 2. Split by day, newest last (derived, no knobs), at one global time cutoff per split (never
//!    per entity: a later run of another entity in train would leak shared streams): the
//!    newest days holding at least [`LOCKBOX_FRACTION`] of records are the lockbox; the newest
//!    remaining days holding at least [`VAL_FRACTION`] of the rest are validation
//!    (`val_from_ms`). With the spec ([`BuiltTape::build_powered`]) each cutoff moves back,
//!    a day at a time up to [`MAX_SPLIT_FRACTION`], until the window has power: at least
//!    [`MIN_SPLIT_ENTITIES`] entities (or all of them) and, for every outcome head the capped
//!    window can power, [`MIN_POWER_ROWS`] labels of each class (bool) or off the most common
//!    value (number). Heads the cap cannot power are recorded as underpowered. The cutoffs and why are in [`BuiltTape::split_note`].
//! 3. [`BuiltTape::publish`]: the lockbox is sealed in R2 (local copies removed), train + val
//!    are published, a [`DatasetEvent`] carrying the spec version is posted to Watt.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use watt_rl_sdk::event::Event;
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::tape::{record_flags, RecordKind, TapeRecordBuilder, Wt02ShardWriter};
use watt_rl_sdk::wire::{ArtifactKind, DatasetEvent, LockboxManifest, WIRE_SCHEMA_VERSION};

use crate::auth::now_ms;
use crate::control_client::WattControlClient;
use crate::dataset::{FilePartitionRef, IncrementalDataset};
use crate::r2_store::ContentStore;

/// Share of records the lockbox holds (newest whole days).
pub const LOCKBOX_FRACTION: f64 = 0.15;
/// Share of the remaining records validation holds (newest whole days before the lockbox).
pub const VAL_FRACTION: f64 = 0.15;
/// Most a power-extended lockbox (of all records) or validation split (of the rest) holds.
pub const MAX_SPLIT_FRACTION: f64 = 0.35;
/// Fewest distinct entities a power-extended split aims for (or every entity, when fewer).
pub const MIN_SPLIT_ENTITIES: usize = 5;
/// Labels of each class (bool) or off the most common value (number) a power-extended split
/// aims for per outcome head: how far the lockbox reaches back, i.e. how much evidence the
/// eval's blocks get. `decide` no longer reads it (`docs/FACTOR_DOWN.md` §2).
pub const MIN_POWER_ROWS: u64 = 30;
/// Scrub policy recorded in the dataset manifest: derived numeric slots and embeddings.
pub const SCRUB_POLICY: &str = "wt02-event-slot-tape-no-pii-v1";

/// Fewest shards the time split aims for.
const MIN_SHARDS: i64 = 12;
const DAY_MS: i64 = 86_400_000;

/// A built (local) tape.
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltTape {
    pub project: String,
    pub model: String,
    pub dir: PathBuf,
    /// Train shards, oldest first.
    pub train: Vec<PathBuf>,
    /// Validation shards (published with train).
    pub val: Vec<PathBuf>,
    /// Lockbox shards (never published for training).
    pub lockbox: Vec<PathBuf>,
    pub n_train: u64,
    pub n_val: u64,
    pub n_lockbox: u64,
    /// Start of the first validation day.
    pub val_from_ms: i64,
    pub n_duplicates: u64,
    pub n_entities: u64,
    pub obs_dim: usize,
    /// Width of the text embeddings (`0` = none).
    pub emb_dim: usize,
    pub first_ts_ms: i64,
    pub last_ts_ms: i64,
    /// How the cutoffs were chosen (`lockbox_from=<ms>:<why>|val_from=<ms>:<why>`), recorded in
    /// the lockbox's `split_def`. `why` is `fraction`, `power(<heads>)` (moved back for those
    /// heads), or `cap` with `underpowered(<heads>)`.
    pub split_note: String,
}

/// Buffered events, columnar, in input order (entity events first, then global events).
#[derive(Default)]
struct Buffered {
    entity: Vec<u64>,
    group: Vec<Option<u64>>,
    global: Vec<bool>,
    ts: Vec<i64>,
    kind: Vec<u16>,
    slots: Vec<f32>,
    emb_scale: Vec<f32>,
    /// `(start, len)` into `emb`.
    emb_at: Vec<(usize, usize)>,
    emb: Vec<i8>,
}

impl BuiltTape {
    #[must_use]
    pub const fn n_records(&self) -> u64 {
        self.n_train + self.n_val + self.n_lockbox
    }

    /// R2 dataset name of a model: `<project>-<model>` lowercased.
    #[must_use]
    pub fn r2_name(&self) -> String {
        format!("{}-{}", self.project, self.model).to_ascii_lowercase()
    }

    /// Build the tape of `events` (in stream order) under `dir`, replacing earlier shards.
    ///
    /// # Errors
    /// No events, I/O, or too few days to split.
    pub fn build<'a, E: Event + 'a>(
        project: &str,
        model: &str,
        events: impl IntoIterator<Item = &'a E>,
        dir: &Path,
    ) -> Result<Self, String> {
        Self::build_with_global(project, model, events, std::iter::empty(), dir)
    }

    /// [`Self::build`] plus `global` events: the project-wide stream (market ticks, fleet
    /// state), written with the `GLOBAL` flag and `tenant_id` 0. The tape is in time order
    /// (stable: each entity's stream order is kept, and at the same millisecond an entity event
    /// precedes a global one, so a context event never leaks into an earlier decision).
    /// `#[watt(group)]` ids are written as `HAS_GROUP`.
    ///
    /// # Errors
    /// No (entity) events, I/O, or too few days to split.
    pub fn build_with_global<'a, E: Event + 'a>(
        project: &str,
        model: &str,
        events: impl IntoIterator<Item = &'a E>,
        global: impl IntoIterator<Item = &'a E>,
        dir: &Path,
    ) -> Result<Self, String> {
        Self::build_inner(
            project,
            model,
            events,
            global,
            dir,
            None::<fn(usize) -> Result<ProjectSpec, String>>,
        )
        .map(|(t, _)| t)
    }

    /// [`Self::build_with_global`] with the split extended for power (module docs, step 2):
    /// `spec_for(emb_dim)` gives the project spec whose labels decide it. Returns the spec too.
    ///
    /// # Errors
    /// As [`Self::build_with_global`], or an invalid spec.
    pub fn build_powered<'a, E: Event + 'a>(
        project: &str,
        model: &str,
        events: impl IntoIterator<Item = &'a E>,
        global: impl IntoIterator<Item = &'a E>,
        dir: &Path,
        spec_for: impl FnOnce(usize) -> Result<ProjectSpec, String>,
    ) -> Result<(ProjectSpec, Self), String> {
        let (tape, spec) = Self::build_inner(project, model, events, global, dir, Some(spec_for))?;
        Ok((spec.ok_or("no spec")?, tape))
    }

    fn build_inner<'a, E: Event + 'a, F: FnOnce(usize) -> Result<ProjectSpec, String>>(
        project: &str,
        model: &str,
        events: impl IntoIterator<Item = &'a E>,
        global: impl IntoIterator<Item = &'a E>,
        dir: &Path,
        spec_for: Option<F>,
    ) -> Result<(Self, Option<ProjectSpec>), String> {
        let mut tagged = events
            .into_iter()
            .map(|e| (e, false))
            .chain(global.into_iter().map(|e| (e, true)))
            .peekable();
        // A spec-encoded event (`DynEvent`) has no static width: its slot is the spec's.
        let obs_dim = tagged.peek().map_or(E::OBS_DIM, |(e, _)| e.slot_width());
        let mut b = Buffered::default();
        let mut seen: HashSet<u64> = HashSet::new();
        let mut key = DupeKey::with_capacity(obs_dim);
        let mut slot = vec![0.0f32; obs_dim];
        let (mut n_dup, mut emb_dim) = (0u64, 0usize);
        for (ev, is_global) in tagged {
            slot.fill(0.0);
            ev.encode(&mut slot);
            let text = ev.text();
            let entity = if is_global { 0 } else { ev.entity() };
            let h = key.of(
                (is_global, entity, ev.group(), ev.kind(), ev.ts_ms()),
                slot.iter().copied(),
                text.map(|(s, q)| (s, q.iter().map(|b| b.to_le_bytes()[0]))),
            );
            if !seen.insert(h) {
                n_dup += 1;
                continue;
            }
            b.entity.push(entity);
            b.group.push(ev.group());
            b.global.push(is_global);
            b.ts.push(ev.ts_ms());
            b.kind.push(ev.kind());
            b.slots.extend_from_slice(&slot);
            let (scale, q) = text.unwrap_or((0.0, &[]));
            if !q.is_empty() && emb_dim != 0 && q.len() != emb_dim {
                return Err(format!(
                    "rows carry {}-wide and {emb_dim}-wide text embeddings: one width per event type",
                    q.len()
                ));
            }
            emb_dim = emb_dim.max(q.len());
            b.emb_scale.push(scale);
            b.emb_at.push((b.emb.len(), q.len()));
            b.emb.extend_from_slice(q);
        }
        let entities: HashSet<u64> = (0..b.ts.len())
            .filter(|&i| !b.global[i])
            .map(|i| b.entity[i])
            .collect();
        if entities.is_empty() {
            return Err("no events".into());
        }
        let spec = match spec_for {
            Some(f) => Some(f(emb_dim)?),
            None => None,
        };
        // The spec's text width (declared, `Project::text`) is the tape's, with or without text
        // on these rows.
        let emb_dim = spec.as_ref().map_or(emb_dim, |s| s.events.emb_dim as usize);
        // Tape order: time, stable (see above).
        let mut order: Vec<usize> = (0..b.ts.len()).collect();
        order.sort_by_key(|&i| b.ts[i]);
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        for e in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|x| x == "wt02") {
                fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
        }
        // Shard width: a day, or an hour / minute when the tape spans too little time for the
        // split (at least MIN_SHARDS shards); names sort in time order.
        let span =
            b.ts.iter().max().copied().unwrap_or(0) - b.ts.iter().min().copied().unwrap_or(0);
        let shard_ms = [DAY_MS, 3_600_000, 60_000]
            .into_iter()
            .find(|w| span / w >= MIN_SHARDS)
            .unwrap_or(60_000);
        let path_of =
            |bucket: i64| -> PathBuf { dir.join(format!("{:015}.wt02", bucket * shard_ms)) };
        let mut writer: Option<(i64, Wt02ShardWriter<fs::File>)> = None;
        // The spec's (a spec-encoded event type has no derived schema); the derived one's
        // otherwise. Equal for a derived type: the hash covers kinds and fields only.
        let schema_hash = spec.as_ref().map_or_else(
            || watt_rl_sdk::event::schema_of::<E>(emb_dim).schema_hash,
            |s| s.events.schema_hash.clone(),
        );
        let schema_hash = u64::from_str_radix(&schema_hash, 16).unwrap_or(0);
        let mut per_day: BTreeMap<i64, u64> = BTreeMap::new();
        // Each written event's bucket, in tape order.
        let mut bucket_of: Vec<i64> = Vec::with_capacity(order.len());
        let (mut first, mut last) = (i64::MAX, i64::MIN);
        let mut rec: Vec<u8> = Vec::with_capacity(64 + obs_dim * 4 + emb_dim);
        for &i in &order {
            let ts = b.ts[i];
            let (start, len) = b.emb_at[i];
            let mut r = TapeRecordBuilder::new(RecordKind::Event, ts)
                .stream(b.kind[i])
                .schema_hash(schema_hash)
                .features(&b.slots[i * obs_dim..(i + 1) * obs_dim]);
            r = if b.global[i] {
                r.flags(record_flags::GLOBAL)
            } else {
                r.tenant(tenant_id(b.entity[i]))
            };
            if len > 0 {
                r = r.emb_i8(b.emb_scale[i], &b.emb[start..start + len]);
            }
            if let Some(g) = b.group[i] {
                r = r.group(g);
            }
            r.encode_into(&mut rec)
                .map_err(|e| format!("encode record: {e}"))?;
            let bucket = ts.div_euclid(shard_ms);
            if writer.as_ref().is_none_or(|w| w.0 != bucket) {
                if let Some((_, mut w)) = writer.take() {
                    w.flush().map_err(|e| format!("flush: {e}"))?;
                }
                let f =
                    fs::File::create(path_of(bucket)).map_err(|e| format!("create shard: {e}"))?;
                writer = Some((
                    bucket,
                    Wt02ShardWriter::with_header(f, true).map_err(|e| e.to_string())?,
                ));
            }
            if let Some((_, w)) = writer.as_mut() {
                w.write_raw_record(&rec)
                    .map_err(|e| format!("append record: {e}"))?;
            }
            *per_day.entry(bucket).or_default() += 1;
            bucket_of.push(bucket);
            first = first.min(ts);
            last = last.max(ts);
        }
        if let Some((_, mut w)) = writer.take() {
            w.flush().map_err(|e| format!("flush: {e}"))?;
        }
        let days: Vec<(i64, u64)> = per_day.into_iter().collect();
        let stats = match &spec {
            Some(sp) => Some(bucket_stats(sp, &b, &order, &bucket_of, &days, obs_dim)?),
            None => None,
        };
        let (lockbox_days, lb_note) = powered_days(&days, stats.as_ref(), LOCKBOX_FRACTION);
        let n_lockbox: u64 = days[days.len() - lockbox_days..].iter().map(|d| d.1).sum();
        let rest = &days[..days.len() - lockbox_days];
        let rest_stats = stats.as_ref().map(|s| BucketStats {
            heads: s.heads.clone(),
            buckets: s.buckets[..rest.len()].to_vec(),
            n_entities: s.n_entities,
        });
        let (val_days, val_note) = powered_days(rest, rest_stats.as_ref(), VAL_FRACTION);
        let n_val: u64 = rest[rest.len().saturating_sub(val_days)..]
            .iter()
            .map(|d| d.1)
            .sum();
        if rest.len() <= val_days || n_lockbox == 0 {
            return Err(format!(
                "{} shard(s) of events: need at least 3 (train, val, lockbox)",
                days.len()
            ));
        }
        let train_days = &rest[..rest.len() - val_days];
        let val = &rest[rest.len() - val_days..];
        let lockbox_from_ms = days[days.len() - lockbox_days].0 * shard_ms;
        let tape = Self {
            project: project.to_string(),
            model: model.to_string(),
            dir: dir.to_path_buf(),
            train: train_days.iter().map(|d| path_of(d.0)).collect(),
            val: val.iter().map(|d| path_of(d.0)).collect(),
            lockbox: days[days.len() - lockbox_days..]
                .iter()
                .map(|d| path_of(d.0))
                .collect(),
            n_train: train_days.iter().map(|d| d.1).sum(),
            n_val,
            n_lockbox,
            val_from_ms: val[0].0 * shard_ms,
            n_duplicates: n_dup,
            n_entities: entities.len() as u64,
            obs_dim,
            emb_dim,
            first_ts_ms: first,
            last_ts_ms: last,
            split_note: format!(
                "lockbox_from={lockbox_from_ms}:{lb_note}|val_from={}:{val_note}",
                val[0].0 * shard_ms
            ),
        };
        Ok((tape, spec))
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
        spec: &ProjectSpec,
        spec_ref: Option<String>,
    ) -> Result<DatasetEvent, String> {
        let spec_version = spec.version_id();
        let split_def = format!(
            "days(lockbox>={LOCKBOX_FRACTION},val>={VAL_FRACTION},power>={MIN_POWER_ROWS},\
             entities>={MIN_SPLIT_ENTITIES},cap={MAX_SPLIT_FRACTION})|{}|spec={spec_version}",
            self.split_note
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
            heads: spec.head_names().iter().map(|s| (*s).to_string()).collect(),
            obs_dim: u32::try_from(self.obs_dim).unwrap_or(u32::MAX),
            emb_dim: u32::try_from(self.emb_dim).unwrap_or(u32::MAX),
            schema_hash: spec.events.schema_hash.clone(),
            first_ts_ms: self.first_ts_ms,
            last_ts_ms: self.last_ts_ms,
            capability_manifest: Some(spec.manifest(env!("CARGO_PKG_VERSION"))),
            spec_version: Some(spec_version),
            spec_ref,
        };
        ev.validate().map_err(|e| e.to_string())?;
        if let Some(c) = control {
            c.post_dataset(&ev)?;
        }
        Ok(ev)
    }
}

/// The identity exact duplicates are dropped by (the builder here, `watt-rl tape filter
/// --dedupe`): `(global, entity, group, kind, ts_ms)`, every slot value's bits, and the text
/// embedding (scale and bytes), hashed (`fnv1a_64`). On a built tape the entity is its
/// `tenant_id`, the same for every event of one entity.
pub struct DupeKey(Vec<u8>);

impl DupeKey {
    /// A key buffer for slots of `obs_dim` values.
    #[must_use]
    pub fn with_capacity(obs_dim: usize) -> Self {
        Self(Vec::with_capacity(48 + obs_dim * 4))
    }

    /// The key's hash: `head` is `(global, entity, group, kind, ts_ms)`.
    pub fn of(
        &mut self,
        head: (bool, u64, Option<u64>, u16, i64),
        slot: impl IntoIterator<Item = f32>,
        text: Option<(f32, impl IntoIterator<Item = u8>)>,
    ) -> u64 {
        let (global, entity, group, kind, ts_ms) = head;
        let k = &mut self.0;
        k.clear();
        k.push(u8::from(global));
        k.extend_from_slice(&entity.to_le_bytes());
        k.extend_from_slice(&group.map_or(0, |g| g ^ 1).to_le_bytes());
        k.extend_from_slice(&kind.to_le_bytes());
        k.extend_from_slice(&ts_ms.to_le_bytes());
        for f in slot {
            k.extend_from_slice(&f.to_bits().to_le_bytes());
        }
        if let Some((s, q)) = text {
            k.extend_from_slice(&s.to_bits().to_le_bytes());
            k.extend(q);
        }
        fnv1a_64(k)
    }
}

/// The fewest newest days whose records reach `fraction` of `days`' total (at least one day
/// when `days` is non-empty). Returns `(days, records)`.
/// An outcome head's labels in one bucket: bool `(positives, negatives)`, number value bits.
#[derive(Debug, Clone, Default, PartialEq)]
struct HeadBucket {
    pos: u64,
    neg: u64,
    values: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
struct Bucket {
    entities: Vec<u64>,
    heads: Vec<HeadBucket>,
}

/// Per-bucket entities and outcome labels (buckets in `days` order) and each head's
/// `(name, is_bool)`, for [`powered_days`].
#[derive(Debug, Clone, Default, PartialEq)]
struct BucketStats {
    heads: Vec<(String, bool)>,
    buckets: Vec<Bucket>,
    n_entities: usize,
}

fn bucket_stats(
    spec: &ProjectSpec,
    b: &Buffered,
    order: &[usize],
    bucket_of: &[i64],
    days: &[(i64, u64)],
    obs_dim: usize,
) -> Result<BucketStats, String> {
    use watt_rl_sdk::schema::outcome::ValueType;
    use watt_rl_sdk::schema::score::{HeadLabels, SlotEvent, TapeEvent};
    let compiled = spec.compile().map_err(|e| e.to_string())?;
    let events: Vec<TapeEvent<'_>> = order
        .iter()
        .map(|&i| TapeEvent {
            tenant: if b.global[i] {
                0
            } else {
                tenant_id(b.entity[i])
            },
            group: b.group[i],
            global: b.global[i],
            event: SlotEvent {
                schema: &spec.events,
                kind: b.kind[i],
                ts_ms: b.ts[i],
                features: &b.slots[i * obs_dim..(i + 1) * obs_dim],
            },
        })
        .collect();
    let end = events.last().map_or(0, |e| e.event.ts_ms);
    let labels = compiled.tape_labels(&events, end);
    let types = compiled.outcome_types();
    let heads: Vec<(String, bool)> = spec
        .outcomes
        .iter()
        .zip(&types)
        .map(|(o, t)| (o.name.clone(), *t == ValueType::Bool))
        .collect();
    let index: BTreeMap<i64, usize> = days.iter().enumerate().map(|(k, d)| (d.0, k)).collect();
    let mut buckets = vec![
        Bucket {
            entities: Vec::new(),
            heads: vec![HeadBucket::default(); heads.len()],
        };
        days.len()
    ];
    for (j, &i) in order.iter().enumerate() {
        let k = index[&bucket_of[j]];
        if !b.global[i] {
            buckets[k].entities.push(b.entity[i]);
        }
        for (h, (_, is_bool)) in heads.iter().enumerate() {
            let Some(HeadLabels::Outcome(y)) = labels.get(h) else {
                continue;
            };
            let Some(v) = y.get(j).copied().flatten() else {
                continue;
            };
            let hb = &mut buckets[k].heads[h];
            match (is_bool, v > 0.5) {
                (true, true) => hb.pos += 1,
                (true, false) => hb.neg += 1,
                (false, _) => hb.values.push(v.to_bits()),
            }
        }
    }
    for bk in &mut buckets {
        bk.entities.sort_unstable();
        bk.entities.dedup();
    }
    let n_entities = order
        .iter()
        .filter(|&&i| !b.global[i])
        .map(|&i| b.entity[i])
        .collect::<HashSet<_>>()
        .len();
    Ok(BucketStats {
        heads,
        buckets,
        n_entities,
    })
}

/// Each head's power in the window of the newest `k` buckets: the minority class count (bool)
/// or labels off the most common value (number); and the window's distinct entities.
fn window_power(stats: &BucketStats, k: usize) -> (Vec<u64>, usize) {
    let window = &stats.buckets[stats.buckets.len() - k..];
    let entities: HashSet<u64> = window
        .iter()
        .flat_map(|b| b.entities.iter().copied())
        .collect();
    let power = (0..stats.heads.len())
        .map(|h| {
            if stats.heads[h].1 {
                let (p, n) = window
                    .iter()
                    .fold((0, 0), |(p, n), b| (p + b.heads[h].pos, n + b.heads[h].neg));
                p.min(n)
            } else {
                let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
                for v in window.iter().flat_map(|b| b.heads[h].values.iter()) {
                    *counts.entry(*v).or_default() += 1;
                }
                let total: u64 = counts.values().sum();
                total - counts.values().max().copied().unwrap_or(0)
            }
        })
        .collect();
    (power, entities.len())
}

/// The newest buckets of a split: [`newest_days_holding`] `fraction`, then (with `stats`) one
/// more bucket at a time, up to [`MAX_SPLIT_FRACTION`] of the records and never the oldest two
/// buckets (train and the other split), until the window has power (module docs). Returns the
/// bucket count and why (`fraction`, `power(<heads>)`, or `cap` + `underpowered(<heads>)`).
fn powered_days(
    days: &[(i64, u64)],
    stats: Option<&BucketStats>,
    fraction: f64,
) -> (usize, String) {
    let (k0, _) = newest_days_holding(days, fraction);
    let Some(stats) = stats else {
        return (k0, "fraction".into());
    };
    let total: u64 = days.iter().map(|d| d.1).sum();
    let cap_rows = (total as f64 * MAX_SPLIT_FRACTION).floor() as u64;
    let mut kmax = k0;
    let mut n: u64 = days[days.len().saturating_sub(k0)..]
        .iter()
        .map(|d| d.1)
        .sum();
    while kmax + 2 < days.len() && n + days[days.len() - kmax - 1].1 <= cap_rows {
        kmax += 1;
        n += days[days.len() - kmax].1;
    }
    let want_entities = MIN_SPLIT_ENTITIES.min(stats.n_entities);
    // Heads the capped window can power; the others are underpowered whatever the cutoff.
    let (at_cap, _) = window_power(stats, kmax.min(stats.buckets.len()));
    let reachable: Vec<usize> = (0..stats.heads.len())
        .filter(|&h| at_cap[h] >= MIN_POWER_ROWS)
        .collect();
    let under: Vec<&str> = (0..stats.heads.len())
        .filter(|h| !reachable.contains(h))
        .map(|h| stats.heads[h].0.as_str())
        .collect();
    let (p0, e0) = window_power(stats, k0.min(stats.buckets.len()));
    let mut short: Vec<&str> = reachable
        .iter()
        .filter(|&&h| p0[h] < MIN_POWER_ROWS)
        .map(|&h| stats.heads[h].0.as_str())
        .collect();
    if e0 < want_entities {
        short.push("entities");
    }
    let mut k = k0;
    while k < kmax {
        let (p, e) = window_power(stats, k);
        if e >= want_entities && reachable.iter().all(|&h| p[h] >= MIN_POWER_ROWS) {
            break;
        }
        k += 1;
    }
    let mut why = if k == k0 {
        "fraction".to_string()
    } else {
        format!("power({})", short.join(","))
    };
    if !under.is_empty() {
        why.push_str(&format!(",underpowered({})", under.join(",")));
    }
    (k, why)
}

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
mod tests {
    use super::*;

    fn stats(buckets: &[(&[u64], u64, u64)]) -> BucketStats {
        BucketStats {
            heads: vec![("beat".into(), true)],
            buckets: buckets
                .iter()
                .map(|(e, p, n)| Bucket {
                    entities: e.to_vec(),
                    heads: vec![HeadBucket {
                        pos: *p,
                        neg: *n,
                        values: Vec::new(),
                    }],
                })
                .collect(),
            n_entities: 6,
        }
    }

    #[test]
    fn the_lockbox_moves_back_for_power_up_to_the_cap() {
        // 10 buckets of 100 records; the newest holds one entity and 10 positives.
        let days: Vec<(i64, u64)> = (0..10).map(|d| (d, 100)).collect();
        let mut b: Vec<(&[u64], u64, u64)> = vec![(&[1, 2, 3, 4, 5, 6], 20, 20); 9];
        b.push((&[1], 10, 40));
        let s = stats(&b);
        assert_eq!(powered_days(&days, None, 0.1), (1, "fraction".into()));
        // One more bucket: 30 positives, six entities.
        assert_eq!(
            powered_days(&days, Some(&s), 0.1),
            (2, "power(beat,entities)".into())
        );
        // Never more than the cap (35% = 3 buckets): a head it cannot power is recorded.
        let thin = stats(&vec![(&[1, 2, 3, 4, 5, 6][..], 1, 50); 10]);
        assert_eq!(
            powered_days(&days, Some(&thin), 0.1),
            (1, "fraction,underpowered(beat)".into())
        );
        // A number head: labels off the mode.
        let mut num = stats(&vec![(&[1, 2, 3, 4, 5, 6][..], 0, 0); 10]);
        num.heads[0].1 = false;
        for (k, bk) in num.buckets.iter_mut().enumerate() {
            bk.heads[0].values = if k < 8 {
                (100..140u32).collect()
            } else {
                vec![0; 20]
            };
        }
        assert_eq!(powered_days(&days, Some(&num), 0.1).0, 3);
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
