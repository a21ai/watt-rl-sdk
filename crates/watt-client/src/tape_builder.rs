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
//!    (`val_from_ms`). The cutoffs are recorded in [`BuiltTape::split_note`].
//! 3. [`BuiltTape::publish`]: the lockbox is sealed in R2 (local copies removed), train + val
//!    shards and `manifest.json` are uploaded directly via [`ContentStore`], and a
//!    [`DatasetEvent`] carrying the spec version is posted to Watt.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use watt_rl_sdk::event::Event;
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::tape::{record_flags, RecordKind, TapeRecordBuilder, Wt02ShardWriter};
use watt_rl_sdk::wire::{ArtifactKind, DatasetEvent, LockboxManifest, WIRE_SCHEMA_VERSION};

use crate::auth::{now_ms, sha256_hex};
use crate::control_client::WattControlClient;
use crate::dataset::{manifest_digest, DatasetCache, DatasetManifest, DatasetShard};
use crate::r2_store::ContentStore;

/// Share of records the lockbox holds (newest whole days).
pub const LOCKBOX_FRACTION: f64 = 0.15;
/// Share of the remaining records validation holds (newest whole days before the lockbox).
pub const VAL_FRACTION: f64 = 0.15;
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
    /// How the cutoffs were chosen (`lockbox_from=<ms>:fraction|val_from=<ms>:fraction`),
    /// recorded in the lockbox's `split_def`.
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

    /// Build the tape of `events` plus `global` events under `dir`, building the spec via
    /// `spec_for(emb_dim)`. Returns `(spec, tape)`.
    ///
    /// # Errors
    /// No events, I/O, too few shards to split, or an invalid spec.
    pub fn build<'a, E: Event + 'a>(
        project: &str,
        model: &str,
        events: impl IntoIterator<Item = &'a E>,
        global: impl IntoIterator<Item = &'a E>,
        dir: &Path,
        spec_for: impl FnOnce(usize) -> Result<ProjectSpec, String>,
    ) -> Result<(ProjectSpec, Self), String> {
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
        let spec = spec_for(emb_dim)?;
        // The spec's text width (declared, `Project::text`) is the tape's, with or without text
        // on these rows.
        let emb_dim = spec.events.emb_dim as usize;
        // Tape order: time, stable.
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
        let schema_hash = u64::from_str_radix(&spec.events.schema_hash, 16)
            .map_err(|e| format!("invalid schema_hash `{}`: {e}", spec.events.schema_hash))?;
        let mut per_day: BTreeMap<i64, u64> = BTreeMap::new();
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
            first = first.min(ts);
            last = last.max(ts);
        }
        if let Some((_, mut w)) = writer.take() {
            w.flush().map_err(|e| format!("flush: {e}"))?;
        }
        let days: Vec<(i64, u64)> = per_day.into_iter().collect();
        let (lockbox_days, n_lockbox) = newest_days_holding(&days, LOCKBOX_FRACTION);
        let rest = &days[..days.len() - lockbox_days];
        let (val_days, n_val) = newest_days_holding(rest, VAL_FRACTION);
        if rest.len() <= val_days || n_lockbox == 0 {
            return Err(format!(
                "{} shard(s) of events: need at least 3 (train, val, lockbox)",
                days.len()
            ));
        }
        let train_days = &rest[..rest.len() - val_days];
        let val = &rest[rest.len() - val_days..];
        let lockbox_from_ms = days[days.len() - lockbox_days].0 * shard_ms;
        let val_from_ms = val[0].0 * shard_ms;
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
            val_from_ms,
            n_duplicates: n_dup,
            n_entities: entities.len() as u64,
            obs_dim,
            emb_dim,
            first_ts_ms: first,
            last_ts_ms: last,
            split_note: format!(
                "lockbox_from={lockbox_from_ms}:fraction|val_from={val_from_ms}:fraction"
            ),
        };
        Ok((spec, tape))
    }

    /// Seal the lockbox, publish train + val shards and `manifest.json` directly via
    /// [`ContentStore`], post the [`DatasetEvent`] loudly to Watt, and return it.
    ///
    /// # Errors
    /// R2 failures (nothing is posted), or Watt control-plane errors.
    pub fn publish(
        &self,
        store: &ContentStore,
        control: Option<&WattControlClient>,
        spec: &ProjectSpec,
        spec_ref: Option<String>,
    ) -> Result<DatasetEvent, String> {
        let spec_version = spec.version_id();
        let split_def = format!(
            "days(lockbox>={LOCKBOX_FRACTION},val>={VAL_FRACTION})|{}|spec={spec_version}",
            self.split_note
        );
        let (lb, lb_ref): (LockboxManifest, _) =
            store.seal_lockbox(&self.project, &self.model, &self.lockbox, &split_def, true)?;
        let r2_name = self.r2_name();
        let mut shards = Vec::with_capacity(self.train.len() + self.val.len());
        for p in self.train.iter().chain(&self.val) {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("shard path {} has no UTF-8 file name", p.display()))?
                .to_string();
            DatasetCache::validate_shard_name(&name)?;
            let bytes = fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
            let sha256 = sha256_hex(&bytes);
            let r2_key = format!("{r2_name}/{name}");
            store.put_object(&r2_key, &bytes)?;
            shards.push(DatasetShard {
                name,
                sha256,
                bytes: bytes.len() as u64,
                r2_key,
            });
        }
        shards.sort_by(|a, b| a.name.cmp(&b.name));
        let manifest = DatasetManifest {
            project: r2_name.clone(),
            version: 1,
            updated_ms: now_ms(),
            pii_scrubbed: true,
            scrub_policy: SCRUB_POLICY.to_string(),
            shards,
        };
        manifest.validate_for_upload()?;
        let manifest_json = serde_json::to_vec(&manifest)
            .map_err(|e| format!("serialize dataset manifest: {e}"))?;
        let (_, dataset_hash_prefix) = manifest_digest(&manifest_json);
        store.put_object(&format!("{r2_name}/manifest.json"), &manifest_json)?;
        let manifest_ref = store.put_bytes(&manifest_json, ArtifactKind::Dataset)?;
        let ev = DatasetEvent {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: now_ms(),
            project: self.project.clone(),
            model: self.model.clone(),
            version_id: format!("{dataset_hash_prefix:016x}"),
            manifest_url: format!("r2://{r2_name}/manifest.json"),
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

/// The identity exact duplicates are dropped by: `(global, entity, group, kind, ts_ms)`,
/// every slot value's bits, and the text embedding (scale and bytes), hashed (`fnv1a_64`).
/// On a built tape the entity is its `tenant_id`, the same for every event of one entity.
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
        k.push(u8::from(group.is_some()));
        k.extend_from_slice(&group.unwrap_or(0).to_le_bytes());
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

    #[test]
    fn newest_days_reach_the_fraction() {
        let days = [(1, 50), (2, 30), (3, 10), (4, 10)];
        assert_eq!(newest_days_holding(&days, 0.15), (2, 20));
        assert_eq!(newest_days_holding(&days, 0.05), (1, 10));
        assert_eq!(newest_days_holding(&days[..1], 0.15), (1, 50));
        assert_eq!(newest_days_holding(&[], 0.15), (0, 0));
    }
}
