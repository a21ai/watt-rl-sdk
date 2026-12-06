//! Builds deduplicated, time-sharded `WT02` training tapes with train/val/lockbox splits
//! and publishes them to R2 + Watt.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use watt_rl_sdk::event::Event;
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::tape::{
    record_flags, RecordKind, TapeRecordBuilder, Wt02ShardWriter, WT02_SHARD_HEADER_BYTES,
};
use watt_rl_sdk::wire::{ArtifactKind, DatasetEvent, WIRE_SCHEMA_VERSION};

use crate::auth::{now_ms, sha256_hex};
use crate::control_client::WattControlClient;
use crate::dataset::{manifest_digest, DatasetCache, DatasetManifest, DatasetShard};
use crate::r2_store::{map_parallel, ContentStore};

pub const LOCKBOX_FRACTION: f64 = 0.15;
pub const VAL_FRACTION: f64 = 0.15;
pub const SCRUB_POLICY: &str = "wt02-event-slot-tape-no-pii-v1";
pub const MAX_SHARD_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_SHARD_RECORDS: u64 = 1_000_000;

const MIN_SHARDS: i64 = 12;
const MAX_TIME_BUCKETS: i64 = 365;
const DAY_MS: i64 = 86_400_000;

pub(crate) fn choose_shard_ms(first: i64, last: i64) -> i64 {
    let span = last.saturating_sub(first).max(0);
    if span / DAY_MS > MAX_TIME_BUCKETS {
        [30 * DAY_MS, 90 * DAY_MS, 365 * DAY_MS]
            .into_iter()
            .find(|&w| span / w <= MAX_TIME_BUCKETS)
            .unwrap_or(365 * DAY_MS)
    } else {
        [DAY_MS, 3_600_000, 60_000]
            .into_iter()
            .find(|&w| span / w >= MIN_SHARDS)
            .unwrap_or(60_000)
    }
}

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

pub(crate) struct TapeSink {
    dir: PathBuf,
    shard_ms: i64,
    max_bytes: u64,
    max_recs: u64,
    writer: Option<(i64, u32, u64, u64, Wt02ShardWriter<fs::File>)>,
    per_day: BTreeMap<i64, (u64, u32)>,
    first: i64,
    last: i64,
}

impl TapeSink {
    pub(crate) fn open(dir: &Path, first: i64, last: i64) -> Result<Self, String> {
        Self::open_capped(dir, first, last, MAX_SHARD_BYTES, MAX_SHARD_RECORDS)
    }

    pub(crate) fn open_capped(
        dir: &Path,
        first: i64,
        last: i64,
        max_bytes: u64,
        max_recs: u64,
    ) -> Result<Self, String> {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        for e in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|x| x == "wt02") {
                fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
        }
        let shard_ms = choose_shard_ms(first, last);
        Ok(Self {
            dir: dir.to_path_buf(),
            shard_ms,
            max_bytes,
            max_recs,
            writer: None,
            per_day: BTreeMap::new(),
            first: i64::MAX,
            last: i64::MIN,
        })
    }

    fn path_of(&self, b: i64, part: u32) -> PathBuf {
        let ts = b * self.shard_ms;
        if part == 0 {
            self.dir.join(format!("{ts:015}.wt02"))
        } else {
            self.dir.join(format!("{ts:015}_{part:04}.wt02"))
        }
    }

    pub(crate) fn push(&mut self, ts: i64, rec: &[u8]) -> Result<(), String> {
        (self.first, self.last) = (self.first.min(ts), self.last.max(ts));
        let (bucket, frame) = (ts.div_euclid(self.shard_ms), 4 + rec.len() as u64);
        let next = match self.writer.as_ref() {
            Some(&(b, p, r, bytes, _)) if b == bucket => {
                (r > 0 && (r >= self.max_recs || bytes + frame > self.max_bytes)).then_some(p + 1)
            }
            _ => Some(0),
        };
        if let Some(part) = next {
            if let Some((_, _, _, _, mut w)) = self.writer.take() {
                w.flush().map_err(|e| format!("flush: {e}"))?;
            }
            let f = fs::File::create(self.path_of(bucket, part))
                .map_err(|e| format!("create shard: {e}"))?;
            let w = Wt02ShardWriter::with_header(f, true).map_err(|e| e.to_string())?;
            self.writer = Some((bucket, part, 0, WT02_SHARD_HEADER_BYTES as u64, w));
        }
        let &mut (_, part, ref mut recs, ref mut bytes, ref mut w) = self.writer.as_mut().unwrap();
        w.write_raw_record(rec)
            .map_err(|e| format!("append record: {e}"))?;
        *recs += 1;
        *bytes += frame;
        let e = self.per_day.entry(bucket).or_insert((0, 0));
        e.0 += 1;
        e.1 = e.1.max(part + 1);
        Ok(())
    }

    pub(crate) fn finish(
        mut self,
        spec: &ProjectSpec,
        n_dup: u64,
        n_entities: u64,
    ) -> Result<BuiltTape, String> {
        if let Some((_, _, _, _, mut w)) = self.writer.take() {
            w.flush().map_err(|e| format!("flush: {e}"))?;
        }
        let days: Vec<(i64, u64)> = self.per_day.iter().map(|(&k, &(n, _))| (k, n)).collect();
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
        let (lb_from, val_from_ms) = (
            days[days.len() - lb_days].0 * self.shard_ms,
            val[0].0 * self.shard_ms,
        );
        let this = &self;
        let paths = |xs: &[(i64, u64)]| -> Vec<PathBuf> {
            xs.iter()
                .flat_map(|&(b, _)| (0..this.per_day[&b].1).map(move |p| this.path_of(b, p)))
                .collect()
        };
        Ok(BuiltTape {
            project: spec.project.clone(),
            model: spec.model.clone(),
            dir: self.dir.clone(),
            train: paths(train_days),
            val: paths(val),
            lockbox: paths(&days[days.len() - lb_days..]),
            n_train: train_days.iter().map(|d| d.1).sum(),
            n_val,
            n_lockbox,
            val_from_ms,
            n_duplicates: n_dup,
            n_entities,
            obs_dim: spec.events.obs_dim as usize,
            emb_dim: spec.events.emb_dim as usize,
            first_ts_ms: self.first,
            last_ts_ms: self.last,
            split_note: format!("lockbox_from={lb_from}:fraction|val_from={val_from_ms}:fraction"),
        })
    }
}

pub(crate) fn encode_wt02(
    sh: u64,
    head: (bool, u64, Option<u64>, u16, i64),
    features: &[f32],
    emb: Option<(f32, &[i8])>,
    rec: &mut Vec<u8>,
) -> Result<(), String> {
    let (global, entity, group, kind, ts) = head;
    let mut r = TapeRecordBuilder::new(RecordKind::Event, ts)
        .stream(kind)
        .schema_hash(sh)
        .features(features);
    r = if global {
        r.flags(record_flags::GLOBAL)
    } else {
        r.tenant(tenant_id(entity))
    };
    if let Some((scale, q)) = emb.filter(|(_, q)| !q.is_empty()) {
        r = r.emb_i8(scale, q);
    }
    if let Some(g) = group {
        r = r.group(g);
    }
    r.encode_into(rec)
        .map_err(|e| format!("encode record: {e}"))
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
        let (first, last) = (rows[order[0]].ts, rows[*order.last().unwrap()].ts);
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16)
            .map_err(|e| format!("invalid schema_hash `{}`: {e}", spec.events.schema_hash))?;
        let mut sink = TapeSink::open(dir, first, last)?;
        let mut rec = Vec::with_capacity(64 + obs_dim * 4 + emb_dim);
        for &i in &order {
            let m = &rows[i];
            let eb =
                (m.emb_at.1 > 0).then(|| (m.emb_scale, &emb[m.emb_at.0..m.emb_at.0 + m.emb_at.1]));
            let head = (m.global, m.entity, m.group, m.kind, m.ts);
            encode_wt02(
                sh,
                head,
                &slots[i * obs_dim..(i + 1) * obs_dim],
                eb,
                &mut rec,
            )?;
            sink.push(m.ts, &rec)?;
        }
        let _ = (project, model);
        let tape = sink.finish(&spec, n_dup, entities.len() as u64)?;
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
        let prev: HashMap<String, (String, u64)> = store
            .get_object(&format!("{r2_name}/manifest.json"))?
            .and_then(|b| serde_json::from_slice::<DatasetManifest>(&b).ok())
            .map(|m| {
                m.shards
                    .into_iter()
                    .map(|s| (s.r2_key, (s.sha256, s.bytes)))
                    .collect()
            })
            .unwrap_or_default();
        let upload_paths: Vec<&PathBuf> = self.train.iter().chain(&self.val).collect();
        let mut shards = map_parallel(&upload_paths, "upload", |p| {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("shard path {} has no UTF-8 file name", p.display()))?
                .to_string();
            DatasetCache::validate_shard_name(&name)?;
            let bytes = fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
            let (r2_key, sha256, len) = (
                format!("{r2_name}/{name}"),
                sha256_hex(&bytes),
                bytes.len() as u64,
            );
            if prev
                .get(&r2_key)
                .is_none_or(|(s, l)| *s != sha256 || *l != len)
                || !store.has_object(&r2_key, len)
            {
                store.put_object(&r2_key, &bytes)?;
            }
            Ok(DatasetShard {
                name,
                sha256,
                bytes: len,
                r2_key,
            })
        })?;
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
    use crate::Project;
    use watt_rl_sdk::event::{Event, FieldDesc};
    use watt_rl_sdk::tape::Wt02ShardReader;

    struct Ev {
        entity: u64,
        ts: i64,
        kind: u16,
        x: f32,
    }
    impl Event for Ev {
        const KINDS: &'static [&'static str] = &["A", "B"];
        const FIELDS: &'static [FieldDesc] = &[FieldDesc {
            name: "x",
            ty: watt_rl_sdk::schema::spec::FieldType::Number,
            width: 1,
            variants: || &[],
            target: false,
        }];
        const OBS_DIM: usize = 1;
        fn entity(&self) -> u64 {
            self.entity
        }
        fn ts_ms(&self) -> i64 {
            self.ts
        }
        fn kind(&self) -> u16 {
            self.kind
        }
        fn encode(&self, out: &mut [f32]) {
            out[0] = self.x;
        }
        fn text(&self) -> Option<(f32, &[i8])> {
            None
        }
    }

    fn all_records(paths: &[PathBuf]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for p in paths {
            let bytes = fs::read(p).unwrap();
            let mut r = Wt02ShardReader::new(&bytes).unwrap();
            while let Some(rec) = r.next_raw() {
                out.push(rec.unwrap().to_vec());
            }
        }
        out
    }

    #[test]
    fn newest_days_reach_the_fraction() {
        let days = [(1, 50), (2, 30), (3, 10), (4, 10)];
        assert_eq!(newest_days_holding(&days, 0.15), (2, 20));
        assert_eq!(newest_days_holding(&days, 0.05), (1, 10));
        assert_eq!(newest_days_holding(&days[..1], 0.15), (1, 50));
        assert_eq!(newest_days_holding(&[], 0.15), (0, 0));
    }

    #[test]
    fn capped_shards_split_deterministically_and_preserve_history_shas() {
        let spec = Project::<Ev>::new("toy", "Gen")
            .outcome("hit", "occurs(B).within(1d).at(A)")
            .spec(0)
            .unwrap();
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16).unwrap();
        let dir = std::env::temp_dir().join(format!("watt_cap_shards_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let build = |sub: &str, days: std::ops::Range<i64>, max_b: u64, max_r: u64| {
            let d = dir.join(sub);
            let first = days.start * DAY_MS;
            let last = (days.end - 1) * DAY_MS + 10_000;
            let mut sink = TapeSink::open_capped(&d, first, last, max_b, max_r).unwrap();
            let mut rec = Vec::new();
            for day in days {
                let n = if day == 102 { 15 } else { 3 };
                for i in 0..n {
                    let ts = day * DAY_MS + i * 1_000;
                    encode_wt02(
                        sh,
                        (false, i as u64 + 1, None, (i % 2) as u16, ts),
                        &[i as f32],
                        None,
                        &mut rec,
                    )
                    .unwrap();
                    sink.push(ts, &rec).unwrap();
                }
            }
            sink.finish(&spec, 0, 15).unwrap()
        };

        let uncapped = build("uncapped", 100..115, u64::MAX, u64::MAX);
        let capped = build("capped", 100..115, 220, 4);
        assert_eq!(
            (
                capped.n_train,
                capped.n_val,
                capped.n_lockbox,
                capped.val_from_ms
            ),
            (
                uncapped.n_train,
                uncapped.n_val,
                uncapped.n_lockbox,
                uncapped.val_from_ms
            )
        );
        // Day 102 has 15 records -> split into multiple deterministic shards under 220 B / 4 recs.
        assert!(capped.train.len() > uncapped.train.len());
        let names: Vec<String> = capped
            .train
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into())
            .collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted, "sub-shard names sort chronologically");
        let day102_prefix = format!("{:015}", 102 * DAY_MS);
        let day102: Vec<_> = capped
            .train
            .iter()
            .filter(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(&day102_prefix)
            })
            .collect();
        assert!(day102.len() >= 4, "{day102:?}");
        for p in &day102 {
            assert!(fs::metadata(p).unwrap().len() <= 220);
            assert!(all_records(&[(*p).clone()]).len() <= 4);
            DatasetCache::validate_shard_name(p.file_name().unwrap().to_str().unwrap()).unwrap();
        }
        assert_eq!(all_records(&capped.train), all_records(&uncapped.train));
        assert_eq!(all_records(&capped.val), all_records(&uncapped.val));
        assert_eq!(all_records(&capped.lockbox), all_records(&uncapped.lockbox));

        // Appending future days (115..120) must preserve exact filenames & SHA-256 of every
        // unchanged historical shard (days 100..115).
        let grown = build("grown", 100..120, 220, 4);
        let sha_map = |t: &BuiltTape| -> BTreeMap<String, String> {
            t.train
                .iter()
                .chain(&t.val)
                .chain(&t.lockbox)
                .map(|p| {
                    (
                        p.file_name().unwrap().to_string_lossy().into(),
                        sha256_hex(&fs::read(p).unwrap()),
                    )
                })
                .collect()
        };
        let (before, after) = (sha_map(&capped), sha_map(&grown));
        for (name, sha) in &before {
            assert_eq!(
                after.get(name),
                Some(sha),
                "historical shard {name} drifted"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_year_corpus_uses_30d_buckets_and_preserves_history_shas() {
        assert_eq!(choose_shard_ms(0, 2 * 3_600_000), 60_000);
        assert_eq!(choose_shard_ms(0, 5 * DAY_MS), 3_600_000);
        assert_eq!(choose_shard_ms(0, 15 * DAY_MS), DAY_MS);
        assert_eq!(choose_shard_ms(0, 365 * DAY_MS), DAY_MS);
        assert_eq!(choose_shard_ms(0, 366 * DAY_MS), 30 * DAY_MS);
        assert_eq!(choose_shard_ms(0, 6_200 * DAY_MS), 30 * DAY_MS);
        assert_eq!(choose_shard_ms(0, 11_000 * DAY_MS), 90 * DAY_MS);
        assert_eq!(choose_shard_ms(0, 40_000 * DAY_MS), 365 * DAY_MS);

        let spec = Project::<Ev>::new("toy", "Gen")
            .outcome("hit", "occurs(B).within(1d).at(A)")
            .spec(0)
            .unwrap();
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16).unwrap();
        let dir = std::env::temp_dir().join(format!("watt_17y_shards_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let build_span = |sub: &str, total_days: i64| {
            let d = dir.join(sub);
            let first = 14_245 * DAY_MS;
            let last = first + (total_days - 1) * DAY_MS;
            let mut sink = TapeSink::open(&d, first, last).unwrap();
            let mut rec = Vec::new();
            for day in 0..total_days {
                let ts = first + day * DAY_MS + 1_000;
                encode_wt02(
                    sh,
                    (false, (day % 8) as u64 + 1, None, (day % 2) as u16, ts),
                    &[day as f32],
                    None,
                    &mut rec,
                )
                .unwrap();
                sink.push(ts, &rec).unwrap();
            }
            sink.finish(&spec, 0, 8).unwrap()
        };

        let t17 = build_span("y17", 6_200);
        let n_shards = t17.train.len() + t17.val.len() + t17.lockbox.len();
        assert!((200..=210).contains(&n_shards), "got {n_shards} shards");
        assert_eq!(t17.n_records(), 6_200);
        assert_eq!(t17.val_from_ms % (30 * DAY_MS), 0);

        let t18 = build_span("y18", 6_565);
        let sha_map = |t: &BuiltTape| -> BTreeMap<String, String> {
            t.train
                .iter()
                .chain(&t.val)
                .chain(&t.lockbox)
                .map(|p| {
                    (
                        p.file_name().unwrap().to_string_lossy().into(),
                        sha256_hex(&fs::read(p).unwrap()),
                    )
                })
                .collect()
        };
        let (before, after) = (sha_map(&t17), sha_map(&t18));
        let mut names: Vec<&String> = before.keys().collect();
        names.pop();
        for name in names {
            assert_eq!(
                after.get(name),
                before.get(name),
                "historical 30d shard {name} drifted"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
