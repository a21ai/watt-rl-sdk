//! Builds deduplicated, time-sharded `WT02` training tapes with train/val/lockbox splits
//! and publishes them to R2 + Watt.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use watt_rl_sdk::event::Event;
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::tape::{record_flags, RecordKind, TapeRecordBuilder, Wt02ShardWriter};
use watt_rl_sdk::wire::{ArtifactKind, DatasetEvent, WIRE_SCHEMA_VERSION};

use crate::auth::{now_ms, sha256_hex};
use crate::control_client::WattControlClient;
use crate::dataset::{manifest_digest, DatasetCache, DatasetManifest, DatasetShard};
use crate::r2_store::ContentStore;

pub const LOCKBOX_FRACTION: f64 = 0.15;
pub const VAL_FRACTION: f64 = 0.15;
pub const SCRUB_POLICY: &str = "wt02-event-slot-tape-no-pii-v1";

const MIN_SHARDS: i64 = 12;
const DAY_MS: i64 = 86_400_000;

#[derive(Debug, Clone, PartialEq)]
pub struct BuiltTape {
    pub project: String,
    pub model: String,
    pub dir: PathBuf,
    pub train: Vec<PathBuf>,
    pub val: Vec<PathBuf>,
    pub lockbox: Vec<PathBuf>,
    pub n_train: u64,
    pub n_val: u64,
    pub n_lockbox: u64,
    pub val_from_ms: i64,
    pub n_duplicates: u64,
    pub n_entities: u64,
    pub obs_dim: usize,
    pub emb_dim: usize,
    pub first_ts_ms: i64,
    pub last_ts_ms: i64,
    pub split_note: String,
}

struct RowMeta {
    entity: u64,
    group: Option<u64>,
    global: bool,
    ts: i64,
    kind: u16,
    emb_scale: f32,
    emb_at: (usize, usize),
}

impl BuiltTape {
    #[must_use]
    pub const fn n_records(&self) -> u64 {
        self.n_train + self.n_val + self.n_lockbox
    }

    #[must_use]
    pub fn r2_name(&self) -> String {
        format!("{}-{}", self.project, self.model).to_ascii_lowercase()
    }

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
        let obs_dim = tagged.peek().map_or(E::OBS_DIM, |(e, _)| e.slot_width());
        let (mut rows, mut slots, mut emb) = (Vec::new(), Vec::new(), Vec::new());
        let (mut seen, mut entities) = (HashSet::new(), HashSet::new());
        let (mut key, mut slot) = (DupeKey::with_capacity(obs_dim), vec![0.0f32; obs_dim]);
        let (mut n_dup, mut emb_dim) = (0u64, 0usize);
        for (ev, is_global) in tagged {
            slot.fill(0.0);
            ev.encode(&mut slot);
            let text = ev.text();
            let entity = if is_global { 0 } else { ev.entity() };
            let head = (is_global, entity, ev.group(), ev.kind(), ev.ts_ms());
            let tb = text.map(|(s, q)| (s, q.iter().map(|b| b.to_le_bytes()[0])));
            if !seen.insert(key.of(head, slot.iter().copied(), tb)) {
                n_dup += 1;
                continue;
            }
            if !is_global {
                entities.insert(entity);
            }
            let (scale, q) = text.unwrap_or((0.0, &[]));
            if !q.is_empty() && emb_dim != 0 && q.len() != emb_dim {
                return Err(format!("rows carry {}-wide and {emb_dim}-wide text embeddings: one width per event type", q.len()));
            }
            emb_dim = emb_dim.max(q.len());
            rows.push(RowMeta {
                entity,
                group: ev.group(),
                global: is_global,
                ts: ev.ts_ms(),
                kind: ev.kind(),
                emb_scale: scale,
                emb_at: (emb.len(), q.len()),
            });
            slots.extend_from_slice(&slot);
            emb.extend_from_slice(q);
        }
        if entities.is_empty() {
            return Err("no events".into());
        }
        let spec = spec_for(emb_dim)?;
        let emb_dim = spec.events.emb_dim as usize;
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&i| rows[i].ts);
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        for e in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|x| x == "wt02") {
                fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
        }
        let (first, last) = (rows[order[0]].ts, rows[*order.last().unwrap()].ts);
        let shard_ms = [DAY_MS, 3_600_000, 60_000]
            .into_iter()
            .find(|w| (last - first) / w >= MIN_SHARDS)
            .unwrap_or(60_000);
        let path_of = |b: i64| dir.join(format!("{:015}.wt02", b * shard_ms));
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16)
            .map_err(|e| format!("invalid schema_hash `{}`: {e}", spec.events.schema_hash))?;
        let mut writer: Option<(i64, Wt02ShardWriter<fs::File>)> = None;
        let mut per_day: BTreeMap<i64, u64> = BTreeMap::new();
        let mut rec = Vec::with_capacity(64 + obs_dim * 4 + emb_dim);
        for &i in &order {
            let m = &rows[i];
            let mut r = TapeRecordBuilder::new(RecordKind::Event, m.ts)
                .stream(m.kind)
                .schema_hash(sh)
                .features(&slots[i * obs_dim..(i + 1) * obs_dim]);
            r = if m.global {
                r.flags(record_flags::GLOBAL)
            } else {
                r.tenant(tenant_id(m.entity))
            };
            if m.emb_at.1 > 0 {
                r = r.emb_i8(m.emb_scale, &emb[m.emb_at.0..m.emb_at.0 + m.emb_at.1]);
            }
            if let Some(g) = m.group {
                r = r.group(g);
            }
            r.encode_into(&mut rec)
                .map_err(|e| format!("encode record: {e}"))?;
            let bucket = m.ts.div_euclid(shard_ms);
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
            writer
                .as_mut()
                .unwrap()
                .1
                .write_raw_record(&rec)
                .map_err(|e| format!("append record: {e}"))?;
            *per_day.entry(bucket).or_default() += 1;
        }
        if let Some((_, mut w)) = writer.take() {
            w.flush().map_err(|e| format!("flush: {e}"))?;
        }
        let days: Vec<(i64, u64)> = per_day.into_iter().collect();
        let (lb_days, n_lockbox) = newest_days_holding(&days, LOCKBOX_FRACTION);
        let rest = &days[..days.len() - lb_days];
        let (val_days, n_val) = newest_days_holding(rest, VAL_FRACTION);
        if rest.len() <= val_days || n_lockbox == 0 {
            return Err(format!(
                "{} shard(s) of events: need at least 3 (train, val, lockbox)",
                days.len()
            ));
        }
        let (train_days, val) = rest.split_at(rest.len() - val_days);
        let (lb_from, val_from_ms) = (days[days.len() - lb_days].0 * shard_ms, val[0].0 * shard_ms);
        let paths = |xs: &[(i64, u64)]| xs.iter().map(|d| path_of(d.0)).collect();
        let tape = Self {
            project: project.into(),
            model: model.into(),
            dir: dir.to_path_buf(),
            train: paths(train_days),
            val: paths(val),
            lockbox: paths(&days[days.len() - lb_days..]),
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
            split_note: format!("lockbox_from={lb_from}:fraction|val_from={val_from_ms}:fraction"),
        };
        Ok((spec, tape))
    }

    pub fn publish(
        &self,
        store: &ContentStore,
        control: Option<&WattControlClient>,
        spec: &ProjectSpec,
        spec_ref: Option<String>,
    ) -> Result<DatasetEvent, String> {
        let sv = spec.version_id();
        let split_def = format!(
            "days(lockbox>={LOCKBOX_FRACTION},val>={VAL_FRACTION})|{}|spec={sv}",
            self.split_note
        );
        let (lb, lb_ref) =
            store.seal_lockbox(&self.project, &self.model, &self.lockbox, &split_def, true)?;
        let r2_name = self.r2_name();
        let mut shards = Vec::new();
        for p in self.train.iter().chain(&self.val) {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("shard path {} has no UTF-8 file name", p.display()))?
                .to_string();
            DatasetCache::validate_shard_name(&name)?;
            let bytes = fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
            let r2_key = format!("{r2_name}/{name}");
            store.put_object(&r2_key, &bytes)?;
            shards.push(DatasetShard {
                name,
                sha256: sha256_hex(&bytes),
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
            scrub_policy: SCRUB_POLICY.into(),
            shards,
        };
        manifest.validate_for_upload()?;
        let mj = serde_json::to_vec(&manifest)
            .map_err(|e| format!("serialize dataset manifest: {e}"))?;
        let (_, hp) = manifest_digest(&mj);
        store.put_object(&format!("{r2_name}/manifest.json"), &mj)?;
        let ev = DatasetEvent {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: now_ms(),
            project: self.project.clone(),
            model: self.model.clone(),
            version_id: format!("{hp:016x}"),
            manifest_url: format!("r2://{r2_name}/manifest.json"),
            manifest: store.put_bytes(&mj, ArtifactKind::Dataset)?,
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
            spec_version: Some(sv),
            spec_ref,
        };
        ev.validate().map_err(|e| e.to_string())?;
        if let Some(c) = control {
            c.post_dataset(&ev)?;
        }
        Ok(ev)
    }
}

pub struct DupeKey(Vec<u8>);

impl DupeKey {
    #[must_use]
    pub fn with_capacity(obs_dim: usize) -> Self {
        Self(Vec::with_capacity(48 + obs_dim * 4))
    }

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

fn newest_days_holding(days: &[(i64, u64)], fraction: f64) -> (usize, u64) {
    let want = ((days.iter().map(|d| d.1).sum::<u64>() as f64 * fraction).ceil() as u64).max(1);
    let mut n = 0u64;
    for (k, d) in days.iter().rev().enumerate() {
        n += d.1;
        if n >= want {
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
