//! Builds deduplicated, time-sharded `WT02` training tapes with train/val/lockbox splits
//! and publishes them to R2 + Watt.

use std::collections::HashMap;
use std::collections::HashSet;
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
use watt_rl_sdk::MAX_REF_SLOTS;

use crate::auth::{now_ms, sha256_hex};
use crate::control_client::WattControlClient;
use crate::dataset::{manifest_digest, DatasetCache, DatasetManifest, DatasetShard};
use crate::r2_store::{
    map_parallel, parallel_agent, presign_put_batch, upload_presigned_slot, ContentStore,
    WattTransport,
};

pub const LOCKBOX_FRACTION: f64 = 0.15;
pub const VAL_FRACTION: f64 = 0.15;
pub const SCRUB_POLICY: &str = "wt02-event-slot-tape-no-pii-v1";
pub const MAX_SHARD_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_SHARD_RECORDS: u64 = 1_000_000;

const ZSTD_LEVEL: i32 = 1;
const MIN_SHARDS: i64 = 12;
const MAX_TIME_BUCKETS: i64 = 365;
const DAY_MS: i64 = 86_400_000;

fn compress_shard_to_vec(path: &Path) -> Result<Vec<u8>, String> {
    let f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    zstd::stream::encode_all(std::io::BufReader::with_capacity(256 << 10, f), ZSTD_LEVEL)
        .map_err(|e| format!("zstd compress {}: {e}", path.display()))
}

fn compress_shard_file(path: &Path) -> Result<PathBuf, String> {
    let raw_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("shard path {} has no UTF-8 file name", path.display()))?;
    if raw_name.ends_with(".zst") {
        return Ok(path.to_path_buf());
    }
    let dst = path.with_file_name(format!("{raw_name}.zst"));
    let src = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let out = fs::File::create(&dst).map_err(|e| format!("create {}: {e}", dst.display()))?;
    let res = zstd::stream::copy_encode(
        std::io::BufReader::with_capacity(256 << 10, src),
        std::io::BufWriter::with_capacity(256 << 10, out),
        ZSTD_LEVEL,
    );
    if let Err(e) = res {
        let _ = fs::remove_file(&dst);
        return Err(format!("zstd compress {}: {e}", path.display()));
    }
    fs::remove_file(path).map_err(|e| format!("remove {}: {e}", path.display()))?;
    Ok(dst)
}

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

/// Optional explicit millisecond split boundaries for `train < val_from_ms <= val < lockbox_from_ms <= lockbox`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SplitBounds {
    pub val_from_ms: Option<i64>,
    pub lockbox_from_ms: Option<i64>,
}

impl SplitBounds {
    pub fn validate(&self) -> Result<(), String> {
        if let (Some(v), Some(l)) = (self.val_from_ms, self.lockbox_from_ms) {
            if v >= l {
                return Err(format!(
                    "explicit split bounds must satisfy val_from_ms ({v}) < lockbox_from_ms ({l})"
                ));
            }
        }
        Ok(())
    }

    #[inline]
    fn region(self, ts: i64) -> u8 {
        if self.lockbox_from_ms.is_some_and(|l| ts >= l) {
            2
        } else if self.val_from_ms.is_some_and(|v| ts >= v) {
            1
        } else {
            0
        }
    }
}

struct ShardInfo {
    bucket: i64,
    part: u32,
    region: u8,
    count: u64,
    first_ts: i64,
    last_ts: i64,
}

type ActiveShard = (
    i64,
    u32,
    u8,
    u64,
    u64,
    Wt02ShardWriter<std::io::BufWriter<fs::File>>,
);

pub(crate) struct TapeSink {
    dir: PathBuf,
    shard_ms: i64,
    max_bytes: u64,
    max_recs: u64,
    bounds: SplitBounds,
    writer: Option<ActiveShard>,
    shards: Vec<ShardInfo>,
    first: i64,
    last: i64,
}

impl TapeSink {
    #[cfg(test)]
    pub(crate) fn open(dir: &Path, first: i64, last: i64) -> Result<Self, String> {
        Self::open_with_bounds(dir, first, last, SplitBounds::default())
    }

    pub(crate) fn open_with_bounds(
        dir: &Path,
        first: i64,
        last: i64,
        bounds: SplitBounds,
    ) -> Result<Self, String> {
        Self::open_capped_with_bounds(dir, first, last, MAX_SHARD_BYTES, MAX_SHARD_RECORDS, bounds)
    }

    #[cfg(test)]
    pub(crate) fn open_capped(
        dir: &Path,
        first: i64,
        last: i64,
        max_bytes: u64,
        max_recs: u64,
    ) -> Result<Self, String> {
        Self::open_capped_with_bounds(
            dir,
            first,
            last,
            max_bytes,
            max_recs,
            SplitBounds::default(),
        )
    }

    pub(crate) fn open_capped_with_bounds(
        dir: &Path,
        first: i64,
        last: i64,
        max_bytes: u64,
        max_recs: u64,
        bounds: SplitBounds,
    ) -> Result<Self, String> {
        bounds.validate()?;
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        for e in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".wt02") || n.ends_with(".wt02.zst"))
            {
                fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
        }
        let shard_ms = choose_shard_ms(first, last);
        Ok(Self {
            dir: dir.to_path_buf(),
            shard_ms,
            max_bytes,
            max_recs,
            bounds,
            writer: None,
            shards: Vec::new(),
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
        let (bucket, region, frame) = (
            ts.div_euclid(self.shard_ms),
            self.bounds.region(ts),
            4 + rec.len() as u64,
        );
        let prev_ts = self.shards.last().map(|s| s.last_ts);
        let next = match self.writer.as_ref() {
            Some(&(b, p, reg, r, bytes, _)) if b == bucket => {
                if reg != region {
                    Some(p + 1)
                } else {
                    let over = r > 0 && (r >= self.max_recs || bytes + frame > self.max_bytes);
                    let hard = r >= self.max_recs.saturating_mul(2);
                    (over && (prev_ts != Some(ts) || hard)).then_some(p + 1)
                }
            }
            _ => Some(0),
        };
        if let Some(part) = next {
            if let Some((_, _, _, _, _, mut w)) = self.writer.take() {
                w.flush().map_err(|e| format!("flush: {e}"))?;
            }
            let f = fs::File::create(self.path_of(bucket, part))
                .map_err(|e| format!("create shard: {e}"))?;
            let w =
                Wt02ShardWriter::with_header(std::io::BufWriter::with_capacity(256 << 10, f), true)
                    .map_err(|e| e.to_string())?;
            self.writer = Some((bucket, part, region, 0, WT02_SHARD_HEADER_BYTES as u64, w));
            self.shards.push(ShardInfo {
                bucket,
                part,
                region,
                count: 0,
                first_ts: ts,
                last_ts: ts,
            });
        }
        let &mut (_, _, _, ref mut recs, ref mut bytes, ref mut w) = self.writer.as_mut().unwrap();
        w.write_raw_record(rec)
            .map_err(|e| format!("append record: {e}"))?;
        *recs += 1;
        *bytes += frame;
        let cur = self.shards.last_mut().unwrap();
        cur.count += 1;
        cur.first_ts = cur.first_ts.min(ts);
        cur.last_ts = cur.last_ts.max(ts);
        Ok(())
    }

    pub(crate) fn finish(
        mut self,
        spec: &ProjectSpec,
        n_dup: u64,
        n_entities: u64,
    ) -> Result<BuiltTape, String> {
        if let Some((_, _, _, _, _, mut w)) = self.writer.take() {
            w.flush().map_err(|e| format!("flush: {e}"))?;
        }
        let counts: Vec<u64> = self.shards.iter().map(|s| s.count).collect();
        let boundary_ms = |s: &ShardInfo| {
            if s.part == 0 {
                s.bucket * self.shard_ms
            } else {
                s.first_ts
            }
        };
        let (t_end, v_end, val_from_ms, lb_from, val_src, lb_src) = match (
            self.bounds.val_from_ms,
            self.bounds.lockbox_from_ms,
        ) {
            (Some(v), Some(l)) => {
                let t_end = self.shards.partition_point(|s| s.region < 1);
                let v_end = self.shards.partition_point(|s| s.region < 2);
                if t_end == 0 {
                    return Err(format!(
                        "explicit split val_from_ms={v} leaves empty train split (first_ts_ms={})",
                        self.first
                    ));
                }
                if v_end <= t_end {
                    return Err(format!(
                        "explicit split val_from_ms={v}..lockbox_from_ms={l} leaves empty val split"
                    ));
                }
                if v_end >= self.shards.len() {
                    return Err(format!(
                        "explicit split lockbox_from_ms={l} leaves empty lockbox split (last_ts_ms={})",
                        self.last
                    ));
                }
                (t_end, v_end, v, l, "explicit", "explicit")
            }
            (Some(v), None) => {
                let t_end = self.shards.partition_point(|s| s.region < 1);
                if t_end == 0 {
                    return Err(format!(
                        "explicit split val_from_ms={v} leaves empty train split (first_ts_ms={})",
                        self.first
                    ));
                }
                let tail = &counts[t_end..];
                if tail.len() < 2 {
                    return Err(format!(
                        "explicit split val_from_ms={v} leaves {} shard(s) after val_from_ms: need at least 2 (val, lockbox)",
                        tail.len()
                    ));
                }
                let lb_share = LOCKBOX_FRACTION / (VAL_FRACTION + LOCKBOX_FRACTION);
                let v_rel = split_one_by_quantile(tail, 1.0 - lb_share);
                let v_end = t_end + v_rel;
                (
                    t_end,
                    v_end,
                    v,
                    boundary_ms(&self.shards[v_end]),
                    "explicit",
                    "fraction",
                )
            }
            (None, Some(l)) => {
                let v_end = self.shards.partition_point(|s| s.region < 2);
                if v_end >= self.shards.len() {
                    return Err(format!(
                        "explicit split lockbox_from_ms={l} leaves empty lockbox split (last_ts_ms={})",
                        self.last
                    ));
                }
                let head = &counts[..v_end];
                if head.len() < 2 {
                    return Err(format!(
                        "explicit split lockbox_from_ms={l} leaves {} shard(s) before lockbox_from_ms: need at least 2 (train, val)",
                        head.len()
                    ));
                }
                let val_share = VAL_FRACTION / (1.0 - LOCKBOX_FRACTION);
                let t_end = split_one_by_quantile(head, 1.0 - val_share);
                (
                    t_end,
                    v_end,
                    boundary_ms(&self.shards[t_end]),
                    l,
                    "fraction",
                    "explicit",
                )
            }
            (None, None) => {
                let Some((t_end, v_end)) =
                    split_shards_by_quantile(&counts, VAL_FRACTION, LOCKBOX_FRACTION)
                else {
                    return Err(format!(
                        "{} shard(s) of events: need at least 3 (train, val, lockbox)",
                        self.shards.len()
                    ));
                };
                (
                    t_end,
                    v_end,
                    boundary_ms(&self.shards[t_end]),
                    boundary_ms(&self.shards[v_end]),
                    "fraction",
                    "fraction",
                )
            }
        };
        let (train_s, rest) = self.shards.split_at(t_end);
        let (val_s, lb_s) = rest.split_at(v_end - t_end);
        let paths = |xs: &[ShardInfo]| -> Vec<PathBuf> {
            xs.iter().map(|s| self.path_of(s.bucket, s.part)).collect()
        };
        let sum = |xs: &[ShardInfo]| -> u64 { xs.iter().map(|s| s.count).sum() };
        Ok(BuiltTape {
            project: spec.project.clone(),
            model: spec.model.clone(),
            dir: self.dir.clone(),
            train: paths(train_s),
            val: paths(val_s),
            lockbox: paths(lb_s),
            n_train: sum(train_s),
            n_val: sum(val_s),
            n_lockbox: sum(lb_s),
            val_from_ms,
            n_duplicates: n_dup,
            n_entities,
            obs_dim: spec.events.obs_dim as usize,
            emb_dim: spec.events.emb_dim as usize,
            first_ts_ms: self.first,
            last_ts_ms: self.last,
            split_note: format!("lockbox_from={lb_from}:{lb_src}|val_from={val_from_ms}:{val_src}"),
        })
    }
}

pub(crate) fn sparse_refs_of(refs: &[Option<u64>], out: &mut [(u8, u32); MAX_REF_SLOTS]) -> usize {
    let mut n = 0usize;
    for (slot, opt_ent) in refs.iter().enumerate().take(MAX_REF_SLOTS) {
        if let Some(ent) = *opt_ent {
            out[n] = (slot as u8, tenant_id(ent));
            n += 1;
        }
    }
    n
}

pub(crate) fn encode_wt02(
    sh: u64,
    head: (bool, u64, Option<u64>, u16, i64),
    features: &[f32],
    emb: Option<(f32, &[i8])>,
    refs: &[(u8, u32)],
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
    if !refs.is_empty() {
        r = r.refs(refs);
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
    refs: [(u8, u32); MAX_REF_SLOTS],
    refs_len: u8,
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
        Self::build_with_bounds(
            project,
            model,
            events,
            global,
            dir,
            SplitBounds::default(),
            spec_for,
        )
    }

    pub fn build_with_bounds<'a, E: Event + 'a>(
        project: &str,
        model: &str,
        events: impl IntoIterator<Item = &'a E>,
        global: impl IntoIterator<Item = &'a E>,
        dir: &Path,
        bounds: SplitBounds,
        spec_for: impl FnOnce(usize) -> Result<ProjectSpec, String>,
    ) -> Result<(ProjectSpec, Self), String> {
        bounds.validate()?;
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
            let mut ref_buf = [(0u8, 0u32); MAX_REF_SLOTS];
            let ref_n = sparse_refs_of(ev.refs(), &mut ref_buf);
            let tb = text.map(|(s, q)| (s, q.iter().map(|b| b.to_le_bytes()[0])));
            if !seen.insert(key.of_with_refs(head, slot.iter().copied(), tb, &ref_buf[..ref_n])) {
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
                refs: ref_buf,
                refs_len: ref_n as u8,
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
        let mut sink = TapeSink::open_with_bounds(dir, first, last, bounds)?;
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
                &m.refs[..usize::from(m.refs_len)],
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
        self.publish_with_transport(
            &WattTransport::Direct(store.clone()),
            control,
            spec,
            spec_ref,
        )
    }

    pub fn publish_with_transport(
        &self,
        transport: &WattTransport,
        control: Option<&WattControlClient>,
        spec: &ProjectSpec,
        spec_ref: Option<String>,
    ) -> Result<DatasetEvent, String> {
        let sv = spec.version_id();
        let split_def = format!(
            "days(lockbox>={LOCKBOX_FRACTION},val>={VAL_FRACTION})|{}|spec={sv}",
            self.split_note
        );
        let lb_paths = map_parallel(&self.lockbox, "lockbox-zst", |p| compress_shard_file(p))?;
        let (lb, lb_ref) =
            transport.seal_lockbox(&self.project, &self.model, &lb_paths, &split_def, true)?;
        let r2_name = self.r2_name();
        let prev: HashMap<String, (String, u64)> = transport
            .get_object(&r2_name, "manifest.json", false)?
            .and_then(|b| serde_json::from_slice::<DatasetManifest>(&b).ok())
            .map(|m| {
                m.shards
                    .into_iter()
                    .map(|s| (s.r2_key, (s.sha256, s.bytes)))
                    .collect()
            })
            .unwrap_or_default();
        let upload_paths: Vec<&PathBuf> = self.train.iter().chain(&self.val).collect();
        let mut shards = match transport {
            WattTransport::Direct(store) => map_parallel(&upload_paths, "upload", |p| {
                let raw_name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("shard path {} has no UTF-8 file name", p.display()))?;
                let (name, bytes) = if raw_name.ends_with(".zst") {
                    (
                        raw_name.to_string(),
                        fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?,
                    )
                } else {
                    (format!("{raw_name}.zst"), compress_shard_to_vec(p)?)
                };
                DatasetCache::validate_shard_name(&name)?;
                let (r2_key, sha256, len) = (
                    format!("{r2_name}/{name}"),
                    sha256_hex(&bytes),
                    bytes.len() as u64,
                );
                let prev_match = prev
                    .get(&r2_key)
                    .is_some_and(|(s, l)| *s == sha256 && *l == len);
                if !prev_match || !store.has_object(&r2_key, len) {
                    store.put_object(&r2_key, &bytes)?;
                }
                Ok(DatasetShard {
                    name,
                    sha256,
                    bytes: len,
                    r2_key,
                })
            })?,
            WattTransport::Presigned(cfg) => {
                // Compress & hash in parallel; drop bytes immediately for unchanged shards that
                // already match live `manifest.json` (`prev_match`), then batch-presign the rest
                // in 1 HTTP call per 100 shards before 16-way parallel R2 PUTs.
                let prepared: Vec<(DatasetShard, Option<Vec<u8>>)> =
                    map_parallel(&upload_paths, "compress", |p| {
                        let raw_name = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                format!("shard path {} has no UTF-8 file name", p.display())
                            })?;
                        let (name, bytes) = if raw_name.ends_with(".zst") {
                            (
                                raw_name.to_string(),
                                fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?,
                            )
                        } else {
                            (format!("{raw_name}.zst"), compress_shard_to_vec(p)?)
                        };
                        DatasetCache::validate_shard_name(&name)?;
                        let (r2_key, sha256, len) = (
                            format!("{r2_name}/{name}"),
                            sha256_hex(&bytes),
                            bytes.len() as u64,
                        );
                        let prev_match = prev
                            .get(&r2_key)
                            .is_some_and(|(s, l)| *s == sha256 && *l == len);
                        let shard = DatasetShard {
                            name,
                            sha256,
                            bytes: len,
                            r2_key,
                        };
                        Ok((shard, (!prev_match).then_some(bytes)))
                    })?;
                let presign_agent = parallel_agent();
                let batch_req: Vec<(&str, &str, u64, bool)> = prepared
                    .iter()
                    .filter(|(_, b)| b.is_some())
                    .map(|(s, _)| (s.name.as_str(), s.sha256.as_str(), s.bytes, true))
                    .collect();
                let slots = presign_put_batch(cfg, &presign_agent, &r2_name, &batch_req)?;
                let to_upload: Vec<(&DatasetShard, &[u8], &crate::r2_store::PresignedSlot)> =
                    prepared
                        .iter()
                        .filter_map(|(s, b)| {
                            let bytes = b.as_deref()?;
                            let slot = slots.get(&s.name)?.as_ref()?;
                            Some((s, bytes, slot))
                        })
                        .collect();
                if !to_upload.is_empty() {
                    map_parallel(&to_upload, "upload", |(s, bytes, slot)| {
                        upload_presigned_slot(
                            &presign_agent,
                            &format!("R2 presigned PUT {}", s.r2_key),
                            slot,
                            bytes,
                        )
                    })?;
                }
                prepared.into_iter().map(|(s, _)| s).collect()
            }
        };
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
        let (manifest_sha, hp) = manifest_digest(&mj);
        transport.put_object_under(&r2_name, "manifest.json", &manifest_sha, &mj, true)?;
        let ev = DatasetEvent {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: now_ms(),
            project: self.project.clone(),
            model: self.model.clone(),
            version_id: format!("{hp:016x}"),
            manifest_url: format!("r2://{r2_name}/manifest.json"),
            manifest: transport.put_bytes(&mj, ArtifactKind::Dataset)?,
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
        self.of_with_refs(head, slot, text, &[])
    }

    pub fn of_with_refs(
        &mut self,
        head: (bool, u64, Option<u64>, u16, i64),
        slot: impl IntoIterator<Item = f32>,
        text: Option<(f32, impl IntoIterator<Item = u8>)>,
        refs: &[(u8, u32)],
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
        if !refs.is_empty() {
            k.push(refs.len() as u8);
            for &(s, tid) in refs {
                k.push(s);
                k.extend_from_slice(&tid.to_le_bytes());
            }
        }
        fnv1a_64(k)
    }
}

fn split_one_by_quantile(counts: &[u64], left_frac: f64) -> usize {
    let n = counts.len();
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0u64);
    for &c in counts {
        prefix.push(prefix.last().unwrap() + c);
    }
    let total = *prefix.last().unwrap();
    if total == 0 {
        return 1;
    }
    let target = (total as f64) * left_frac;
    (1..n)
        .min_by(|&a, &b| {
            ((prefix[a] as f64) - target)
                .abs()
                .total_cmp(&((prefix[b] as f64) - target).abs())
                .then_with(|| a.cmp(&b))
        })
        .unwrap_or(1)
}

/// Choose chronological shard boundaries `(train_end, val_end)` (`1 <= train_end < val_end < n`)
/// closest to `(1 - val_frac - lb_frac)` and `(1 - lb_frac)` cumulative records (default 70/15/15).
fn split_shards_by_quantile(counts: &[u64], val_frac: f64, lb_frac: f64) -> Option<(usize, usize)> {
    let n = counts.len();
    if n < 3 {
        return None;
    }
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0u64);
    for &c in counts {
        prefix.push(prefix.last().unwrap() + c);
    }
    let total = *prefix.last().unwrap();
    if total == 0 {
        return None;
    }
    let closest = |lo: usize, hi: usize, target: f64| -> usize {
        let (mut best_k, mut best_d) = (lo, f64::INFINITY);
        for (k, &p) in prefix.iter().enumerate().take(hi + 1).skip(lo) {
            let d = (p as f64 - target).abs();
            if d < best_d - 1e-9 {
                best_k = k;
                best_d = d;
            }
        }
        best_k
    };
    let v_end = closest(2, n - 1, (1.0 - lb_frac) * total as f64);
    let t_end = closest(1, v_end - 1, (1.0 - lb_frac - val_frac) * total as f64);
    Some((t_end, v_end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Project;
    use std::collections::BTreeMap;
    use watt_rl_sdk::event::{Event, FieldDesc};
    use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};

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
    fn quantile_split_picks_closest_70_15_15_boundaries() {
        assert_eq!(split_shards_by_quantile(&[], 0.15, 0.15), None);
        assert_eq!(split_shards_by_quantile(&[50, 50], 0.15, 0.15), None);
        assert_eq!(
            split_shards_by_quantile(&[70, 15, 15], 0.15, 0.15),
            Some((1, 2))
        );
        assert_eq!(
            split_shards_by_quantile(&[50, 30, 10, 10], 0.15, 0.15),
            Some((1, 2))
        );

        // Uneven 49-shard corpus: 27 quiet shards (~594k each) + 18 dense busy-day sub-shards
        // (~989k each = 17.8M) + 4 tail shards (~1M each = 4M) ~= 37.85M rows total.
        let mut counts = vec![594_000u64; 27];
        counts.extend(std::iter::repeat_n(989_000u64, 18));
        counts.extend(std::iter::repeat_n(1_000_000u64, 4));
        assert_eq!(counts.len(), 49);
        let total: u64 = counts.iter().sum();
        let (t_end, v_end) =
            split_shards_by_quantile(&counts, VAL_FRACTION, LOCKBOX_FRACTION).unwrap();
        let train: u64 = counts[..t_end].iter().sum();
        let val: u64 = counts[t_end..v_end].iter().sum();
        let lb: u64 = counts[v_end..].iter().sum();
        assert!(
            ((train as f64 / total as f64) - 0.70).abs() < 0.03,
            "train={train}/{total}"
        );
        assert!(
            ((val as f64 / total as f64) - 0.15).abs() < 0.03,
            "val={val}/{total}"
        );
        assert!(
            ((lb as f64 / total as f64) - 0.15).abs() < 0.03,
            "lb={lb}/{total}"
        );
    }

    #[test]
    fn quantile_split_handles_skewed_busy_day_near_end_with_strict_ts_order() {
        let spec = Project::<Ev>::new("toy", "Gen")
            .outcome("hit", "occurs(B).within(1d).at(A)")
            .spec(0)
            .unwrap();
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16).unwrap();
        let dir = std::env::temp_dir().join(format!("watt_skewed_split_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let first = 100 * DAY_MS;
        let last = 114 * DAY_MS + 100_000;
        let mut sink = TapeSink::open_capped(&dir, first, last, u64::MAX, 10).unwrap();
        let mut rec = Vec::new();
        // Days 100..112: 5 rows/day (65 rows). Day 113: busy day with 180 rows (18 sub-shards of 10).
        // Day 114: 40 rows (4 sub-shards of 10). Total = 285 rows (~63% on day 113!).
        for day in 100..=114i64 {
            let n = match day {
                113 => 180,
                114 => 40,
                _ => 5,
            };
            for i in 0..n {
                // Include repeated timestamps to verify sub-shard roll never splits an identical ts.
                let ts = day * DAY_MS + (i / 2) * 1_000;
                encode_wt02(
                    sh,
                    (false, (i % 8) as u64 + 1, None, (i % 2) as u16, ts),
                    &[i as f32],
                    None,
                    &[],
                    &mut rec,
                )
                .unwrap();
                sink.push(ts, &rec).unwrap();
            }
        }
        let tape = sink.finish(&spec, 0, 8).unwrap();
        let total = tape.n_records() as f64;
        assert!(
            ((tape.n_train as f64 / total) - 0.70).abs() < 0.05,
            "train={}/{}",
            tape.n_train,
            total
        );
        assert!(
            ((tape.n_val as f64 / total) - 0.15).abs() < 0.05,
            "val={}/{}",
            tape.n_val,
            total
        );
        assert!(
            ((tape.n_lockbox as f64 / total) - 0.15).abs() < 0.05,
            "lb={}/{}",
            tape.n_lockbox,
            total
        );

        let lb_from: i64 = tape
            .split_note
            .split('|')
            .find_map(|p| {
                p.strip_prefix("lockbox_from=")?
                    .split(':')
                    .next()?
                    .parse()
                    .ok()
            })
            .unwrap();
        assert!(tape.val_from_ms < lb_from);
        let ts_of = |paths: &[PathBuf]| -> Vec<i64> {
            all_records(paths)
                .iter()
                .map(|raw| TapeRecordRef::decode(raw).unwrap().ts_ms)
                .collect()
        };
        assert!(ts_of(&tape.train).iter().all(|&t| t < tape.val_from_ms));
        assert!(ts_of(&tape.val)
            .iter()
            .all(|&t| t >= tape.val_from_ms && t < lb_from));
        assert!(ts_of(&tape.lockbox).iter().all(|&t| t >= lb_from));
        let _ = fs::remove_dir_all(&dir);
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
                        &[],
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
                    &[],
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

    #[test]
    fn explicit_split_bounds_split_within_multi_year_buckets_and_reject_empty_splits() {
        let dir = std::env::temp_dir().join(format!("watt_explicit_split_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let spec = Project::<Ev>::new("p", "m")
            .outcome("win", "occurs(B).within(1h)")
            .spec(0)
            .unwrap();
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16).unwrap();

        // 7-year span (30-day buckets) with heavy early history + modern tail inside the FINAL
        // 30-day bucket so both val_from_ms and lockbox_from_ms fall inside one 30-day bucket!
        let start = 18_000 * DAY_MS; // ~2019
        let modern_bucket = start + 2_550 * DAY_MS; // ~7 years later
        let val_from = modern_bucket + 10 * DAY_MS;
        let lb_from = modern_bucket + 20 * DAY_MS;
        let mut timestamps = Vec::new();
        for d in 0..100i64 {
            timestamps.push(start + d * DAY_MS);
        }
        for d in 0..25i64 {
            timestamps.push(modern_bucket + d * DAY_MS);
        }
        let first = *timestamps.first().unwrap();
        let last = *timestamps.last().unwrap();

        let bounds = SplitBounds {
            val_from_ms: Some(val_from),
            lockbox_from_ms: Some(lb_from),
        };
        let mut sink = TapeSink::open_with_bounds(&dir.join("ok"), first, last, bounds).unwrap();
        let mut rec = Vec::new();
        for (i, &ts) in timestamps.iter().enumerate() {
            encode_wt02(
                sh,
                (false, (i % 4) as u64 + 1, None, (i % 2) as u16, ts),
                &[i as f32],
                None,
                &[],
                &mut rec,
            )
            .unwrap();
            sink.push(ts, &rec).unwrap();
        }
        let tape = sink.finish(&spec, 0, 4).unwrap();
        assert_eq!(tape.n_train, 110); // 100 early + 10 modern (< val_from)
        assert_eq!(tape.n_val, 10); // modern days 10..20
        assert_eq!(tape.n_lockbox, 5); // modern days 20..25
        assert_eq!(tape.val_from_ms, val_from);
        assert_eq!(
            tape.split_note,
            format!("lockbox_from={lb_from}:explicit|val_from={val_from}:explicit")
        );

        // Verify EVERY record in every shard respects train < val_from <= val < lb_from <= lockbox!
        let read_ts = |paths: &[PathBuf]| -> Vec<i64> {
            let mut out = Vec::new();
            for p in paths {
                let bytes = fs::read(p).unwrap();
                let mut rd = Wt02ShardReader::new(&bytes).unwrap();
                while let Some(Ok(raw)) = rd.next_raw() {
                    out.push(TapeRecordRef::decode(raw).unwrap().ts_ms);
                }
            }
            out
        };
        assert!(read_ts(&tape.train).iter().all(|&t| t < val_from));
        assert!(read_ts(&tape.val)
            .iter()
            .all(|&t| t >= val_from && t < lb_from));
        assert!(read_ts(&tape.lockbox).iter().all(|&t| t >= lb_from));

        // Invalid order (val >= lockbox) rejected.
        assert!(SplitBounds {
            val_from_ms: Some(lb_from),
            lockbox_from_ms: Some(val_from),
        }
        .validate()
        .is_err());

        // Empty lockbox rejected.
        let mut empty_lb = TapeSink::open_with_bounds(
            &dir.join("empty_lb"),
            first,
            last,
            SplitBounds {
                val_from_ms: Some(val_from),
                lockbox_from_ms: Some(last + 1),
            },
        )
        .unwrap();
        for (i, &ts) in timestamps.iter().enumerate() {
            encode_wt02(
                sh,
                (false, (i % 4) as u64 + 1, None, 0, ts),
                &[0.0],
                None,
                &[],
                &mut rec,
            )
            .unwrap();
            empty_lb.push(ts, &rec).unwrap();
        }
        assert!(empty_lb
            .finish(&spec, 0, 4)
            .unwrap_err()
            .contains("empty lockbox"));
        let _ = fs::remove_dir_all(&dir);
    }
}
