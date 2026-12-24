//! Builds deduplicated, time-sharded `WT02` training tapes with train/val/lockbox splits
//! and publishes them to R2 + Watt.

use std::collections::HashMap;
use std::collections::HashSet;
use std::fs;
use std::io::{BufReader, BufWriter, Read};
use std::path::{Path, PathBuf};

use watt_rl_sdk::event::Event;
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::outcome::{Pattern, Query, Window};
use watt_rl_sdk::schema::score::SlotEvent;
use watt_rl_sdk::schema::spec::{ProjectSpec, Scope};
use watt_rl_sdk::tape::{
    record_flags, RecordKind, TapeRecordBuilder, TapeRecordRef, Wt02ShardWriter,
    WT02_SHARD_HEADER_BYTES, WT02_SHARD_MAGIC,
};
use watt_rl_sdk::wire::{ArtifactKind, ArtifactRef, DatasetEvent, WIRE_SCHEMA_VERSION};
use watt_rl_sdk::{GLOBAL_ENTITY_ID, MAX_REF_SLOTS};

use crate::auth::{now_ms, sha256_hex};
use crate::control_client::WattControlClient;
use crate::dataset::{manifest_digest, DatasetCache, DatasetManifest, DatasetShard};
use crate::r2_store::{
    map_parallel, parallel_agent, upload_presigned_waves, ContentStore, PresignedUpload,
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
pub const DAY_MS: i64 = 86_400_000;

/// Metadata for a single on-disk `.wt02` or `.wt02.zst` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSummary {
    pub path: PathBuf,
    pub n_records: u64,
    pub first_ts_ms: i64,
    pub last_ts_ms: i64,
}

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
    pub lockbox_from_ms: i64,
    pub shard_ms: i64,
    pub shard_stats: Vec<ShardSummary>,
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
    pub(crate) fn region(self, ts: i64) -> u8 {
        if self.lockbox_from_ms.is_some_and(|l| ts >= l) {
            2
        } else if self.val_from_ms.is_some_and(|v| ts >= v) {
            1
        } else {
            0
        }
    }
}

enum ShardStream {
    Raw(Wt02ShardWriter<BufWriter<fs::File>>),
    Zst(Wt02ShardWriter<zstd::stream::write::Encoder<'static, BufWriter<fs::File>>>),
}

impl ShardStream {
    fn write_raw_record(&mut self, rec: &[u8]) -> Result<(), String> {
        match self {
            Self::Raw(w) => w.write_raw_record(rec),
            Self::Zst(w) => w.write_raw_record(rec),
        }
        .map_err(|e| format!("append record: {e}"))
    }

    fn finish(self) -> Result<(), String> {
        match self {
            Self::Raw(mut w) => w.flush().map_err(|e| format!("flush: {e}")),
            Self::Zst(w) => {
                let enc = w.finish().map_err(|e| format!("flush wt02: {e}"))?;
                let mut inner = enc.finish().map_err(|e| format!("finish zstd: {e}"))?;
                std::io::Write::flush(&mut inner).map_err(|e| format!("flush zstd: {e}"))
            }
        }
    }
}

struct ShardInfo {
    bucket: i64,
    part: u32,
    count: u64,
    first_ts: i64,
    last_ts: i64,
}

type ActiveShard = (i64, u32, u8, u64, u64, ShardStream);

pub(crate) struct TapeSink {
    dir: PathBuf,
    shard_ms: i64,
    max_bytes: u64,
    max_recs: u64,
    bounds: SplitBounds,
    zst: bool,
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
        Self::open_inner(
            dir,
            choose_shard_ms(first, last),
            MAX_SHARD_BYTES,
            MAX_SHARD_RECORDS,
            bounds,
            false,
        )
    }

    #[cfg(test)]
    pub(crate) fn open_capped(
        dir: &Path,
        first: i64,
        last: i64,
        max_bytes: u64,
        max_recs: u64,
    ) -> Result<Self, String> {
        Self::open_inner(
            dir,
            choose_shard_ms(first, last),
            max_bytes,
            max_recs,
            SplitBounds::default(),
            false,
        )
    }

    pub(crate) fn open_zst(
        dir: &Path,
        shard_ms: i64,
        max_bytes: u64,
        max_recs: u64,
        bounds: SplitBounds,
    ) -> Result<Self, String> {
        Self::open_inner(dir, shard_ms, max_bytes, max_recs, bounds, true)
    }

    fn open_inner(
        dir: &Path,
        shard_ms: i64,
        max_bytes: u64,
        max_recs: u64,
        bounds: SplitBounds,
        zst: bool,
    ) -> Result<Self, String> {
        bounds.validate()?;
        if shard_ms <= 0 {
            return Err(format!("shard_ms must be > 0, got {shard_ms}"));
        }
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
        Ok(Self {
            dir: dir.to_path_buf(),
            shard_ms,
            max_bytes,
            max_recs,
            bounds,
            zst,
            writer: None,
            shards: Vec::new(),
            first: i64::MAX,
            last: i64::MIN,
        })
    }

    fn path_of(&self, b: i64, part: u32) -> PathBuf {
        let ts = b * self.shard_ms;
        let ext = if self.zst { "wt02.zst" } else { "wt02" };
        if part == 0 {
            self.dir.join(format!("{ts:015}.{ext}"))
        } else {
            self.dir.join(format!("{ts:015}_{part:04}.{ext}"))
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
            if let Some((_, _, _, _, _, w)) = self.writer.take() {
                w.finish()?;
            }
            let f = fs::File::create(self.path_of(bucket, part))
                .map_err(|e| format!("create shard: {e}"))?;
            let bw = BufWriter::with_capacity(256 << 10, f);
            let stream = if self.zst {
                let enc = zstd::stream::write::Encoder::new(bw, ZSTD_LEVEL)
                    .map_err(|e| format!("zstd encoder: {e}"))?;
                ShardStream::Zst(
                    Wt02ShardWriter::with_header(enc, true).map_err(|e| e.to_string())?,
                )
            } else {
                ShardStream::Raw(Wt02ShardWriter::with_header(bw, true).map_err(|e| e.to_string())?)
            };
            self.writer = Some((
                bucket,
                part,
                region,
                0,
                WT02_SHARD_HEADER_BYTES as u64,
                stream,
            ));
            self.shards.push(ShardInfo {
                bucket,
                part,
                count: 0,
                first_ts: ts,
                last_ts: ts,
            });
        }
        let &mut (_, _, _, ref mut recs, ref mut bytes, ref mut w) = self.writer.as_mut().unwrap();
        w.write_raw_record(rec)?;
        *recs += 1;
        *bytes += frame;
        let cur = self.shards.last_mut().unwrap();
        cur.count += 1;
        cur.first_ts = cur.first_ts.min(ts);
        cur.last_ts = cur.last_ts.max(ts);
        Ok(())
    }

    pub(crate) fn finish_shards(mut self) -> Result<(Vec<ShardSummary>, i64, i64, i64), String> {
        if let Some((_, _, _, _, _, w)) = self.writer.take() {
            w.finish()?;
        }
        let summaries = self
            .shards
            .iter()
            .map(|s| ShardSummary {
                path: self.path_of(s.bucket, s.part),
                n_records: s.count,
                first_ts_ms: s.first_ts,
                last_ts_ms: s.last_ts,
            })
            .collect();
        Ok((summaries, self.first, self.last, self.shard_ms))
    }

    pub(crate) fn finish(
        mut self,
        spec: &ProjectSpec,
        n_dup: u64,
        n_entities: u64,
    ) -> Result<BuiltTape, String> {
        if let Some((_, _, _, _, _, w)) = self.writer.take() {
            w.finish()?;
        }
        let summaries: Vec<ShardSummary> = self
            .shards
            .iter()
            .map(|s| ShardSummary {
                path: self.path_of(s.bucket, s.part),
                n_records: s.count,
                first_ts_ms: s.first_ts,
                last_ts_ms: s.last_ts,
            })
            .collect();
        let boundary_ts: Vec<i64> = self
            .shards
            .iter()
            .map(|s| {
                if s.part == 0 {
                    s.bucket * self.shard_ms
                } else {
                    s.first_ts
                }
            })
            .collect();
        BuiltTape::assemble_from_shards(
            spec,
            &self.dir,
            summaries,
            Some(&boundary_ts),
            self.bounds,
            self.shard_ms,
            n_dup,
            n_entities,
        )
    }
}

/// Streaming zero-JSONL writer that encodes [`Event`]s (or raw `WT02` records) directly into
/// capped (`<= 64 MiB` / `<= 1M` rows), chronologically sharded `.wt02.zst` files with `O(1)` RAM.
pub struct TapeSyncWriter {
    spec: ProjectSpec,
    target_mask: Vec<bool>,
    schema_hash: u64,
    sink: TapeSink,
    slot: Vec<f32>,
    rec: Vec<u8>,
    entities: HashSet<u32>,
    n_records: u64,
    last_ts: Option<i64>,
}

impl TapeSyncWriter {
    /// Open a streaming `.wt02.zst` writer with explicit `shard_ms` bucket width (e.g. [`DAY_MS`]).
    pub fn open(
        dir: &Path,
        spec: &ProjectSpec,
        shard_ms: i64,
        bounds: SplitBounds,
    ) -> Result<Self, String> {
        Self::open_capped(
            dir,
            spec,
            shard_ms,
            MAX_SHARD_BYTES,
            MAX_SHARD_RECORDS,
            bounds,
        )
    }

    /// Convenience constructor using daily ([`DAY_MS`]) buckets.
    pub fn open_daily(dir: &Path, spec: &ProjectSpec, bounds: SplitBounds) -> Result<Self, String> {
        Self::open(dir, spec, DAY_MS, bounds)
    }

    pub fn open_capped(
        dir: &Path,
        spec: &ProjectSpec,
        shard_ms: i64,
        max_bytes: u64,
        max_recs: u64,
        bounds: SplitBounds,
    ) -> Result<Self, String> {
        spec.validate().map_err(|e| e.to_string())?;
        let schema_hash = u64::from_str_radix(&spec.events.schema_hash, 16)
            .map_err(|e| format!("invalid schema_hash `{}`: {e}", spec.events.schema_hash))?;
        let sink = TapeSink::open_zst(dir, shard_ms, max_bytes, max_recs, bounds)?;
        let obs_dim = spec.events.obs_dim as usize;
        let emb_dim = spec.events.emb_dim as usize;
        let target_mask = target_slot_mask(spec);
        Ok(Self {
            spec: spec.clone(),
            target_mask,
            schema_hash,
            sink,
            slot: vec![0.0f32; obs_dim],
            rec: Vec::with_capacity(64 + obs_dim * 4 + emb_dim),
            entities: HashSet::new(),
            n_records: 0,
            last_ts: None,
        })
    }

    /// Encode and stream one event in chronological order (`ts_ms >= previous ts_ms`).
    pub fn push_event<E: Event>(&mut self, ev: &E) -> Result<(), String> {
        let ts = ev.ts_ms();
        if let Some(prev) = self.last_ts {
            if ts < prev {
                return Err(format!(
                    "TapeSyncWriter requires chronological order: ts_ms {ts} < previous {prev}"
                ));
            }
        }
        self.last_ts = Some(ts);
        self.slot.fill(0.0);
        ev.encode(&mut self.slot);
        check_feature_values(&self.slot, &self.target_mask, ts, None)?;
        let is_global = ev.global();
        let entity = if is_global { 0 } else { ev.entity() };
        if !is_global {
            self.entities.insert(tenant_id(entity));
        }
        let mut ref_buf = [(0u8, 0u32); MAX_REF_SLOTS];
        let ref_n = sparse_refs_of(ev.refs(), &mut ref_buf);
        let head = (is_global, entity, ev.group(), ev.kind(), ts);
        encode_wt02(
            self.schema_hash,
            head,
            &self.slot,
            ev.text(),
            &ref_buf[..ref_n],
            &mut self.rec,
        )?;
        self.sink.push(ts, &self.rec)?;
        self.n_records += 1;
        Ok(())
    }

    /// Stream an already-encoded `WT02` record in chronological order.
    pub fn push_raw_record(
        &mut self,
        ts_ms: i64,
        tenant: u32,
        global: bool,
        wt02_bytes: &[u8],
    ) -> Result<(), String> {
        if let Some(prev) = self.last_ts {
            if ts_ms < prev {
                return Err(format!(
                    "TapeSyncWriter requires chronological order: ts_ms {ts_ms} < previous {prev}"
                ));
            }
        }
        self.last_ts = Some(ts_ms);
        if !global {
            self.entities.insert(tenant);
        }
        self.sink.push(ts_ms, wt02_bytes)?;
        self.n_records += 1;
        Ok(())
    }

    #[must_use]
    pub const fn n_records(&self) -> u64 {
        self.n_records
    }

    /// Finish all `.wt02.zst` shards and split into a full [`BuiltTape`] (`train`/`val`/`lockbox`).
    pub fn finish(self) -> Result<BuiltTape, String> {
        if self.n_records == 0 {
            return Err("no events".into());
        }
        self.sink.finish(&self.spec, 0, self.entities.len() as u64)
    }

    /// Finish all `.wt02.zst` shards without requiring 3 splits (for incremental `--append` syncs).
    pub fn finish_shards(self) -> Result<Vec<ShardSummary>, String> {
        if self.n_records == 0 {
            return Err("no events".into());
        }
        Ok(self.sink.finish_shards()?.0)
    }
}

#[derive(Debug)]
pub(crate) struct ScannedBinaryShard {
    pub summary: ShardSummary,
    pub is_sorted: bool,
    pub entities: HashSet<u32>,
}

/// Stream-visit every raw `WT02` record in a `.wt02` or `.wt02.zst` shard with constant RAM.
pub(crate) fn visit_wt02_file(
    path: &Path,
    mut on_record: impl FnMut(&[u8], TapeRecordRef<'_>) -> Result<(), String>,
) -> Result<(), String> {
    let f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let is_zst = path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.ends_with(".zst"));
    let mut reader: Box<dyn Read> = if is_zst {
        Box::new(
            zstd::stream::read::Decoder::new(BufReader::with_capacity(256 << 10, f))
                .map_err(|e| format!("zstd open {}: {e}", path.display()))?,
        )
    } else {
        Box::new(BufReader::with_capacity(256 << 10, f))
    };
    let mut hdr = [0u8; WT02_SHARD_HEADER_BYTES];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    if hdr[0..4] != WT02_SHARD_MAGIC {
        return Err(format!("{}: missing WTS1 shard magic", path.display()));
    }
    let ver = u16::from_le_bytes([hdr[4], hdr[5]]);
    if ver != 1 {
        return Err(format!(
            "{}: unsupported WTS1 shard version {ver}",
            path.display()
        ));
    }
    let mut len_buf = [0u8; 4];
    let mut rec_buf = Vec::with_capacity(1024);
    loop {
        match reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("read frame length {}: {e}", path.display())),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        rec_buf.resize(len, 0);
        reader
            .read_exact(&mut rec_buf)
            .map_err(|e| format!("read frame {}: {e}", path.display()))?;
        let rec = TapeRecordRef::decode(&rec_buf)
            .map_err(|e| format!("decode record in {}: {e}", path.display()))?;
        on_record(&rec_buf, rec)?;
    }
    Ok(())
}

/// Per-slot boolean mask marking `#[watt(target)]` (`target_only: true`) columns where `f32::NAN`
/// is intentional missing-target masking (never fed to the model input). `Inf` is always invalid.
pub(crate) fn target_slot_mask(spec: &ProjectSpec) -> Vec<bool> {
    let mut mask = vec![false; spec.events.obs_dim as usize];
    for f in &spec.events.fields {
        if f.is_target() {
            let start = f.slot as usize;
            let end = start.saturating_add(f.width as usize).min(mask.len());
            for m in &mut mask[start..end] {
                *m = true;
            }
        }
    }
    mask
}

/// Validate feature slots: reject `Inf`/`-Inf` on ALL slots, and reject `NaN` on model-input
/// (`!target_only`) slots while permitting `NaN` on `target_only: true` slots.
#[inline]
pub(crate) fn check_feature_values(
    features: &[f32],
    target_mask: &[bool],
    ts_ms: i64,
    path: Option<&Path>,
) -> Result<(), String> {
    for (slot, &v) in features.iter().enumerate() {
        let is_target = target_mask.get(slot).copied().unwrap_or(false);
        if v.is_infinite() || (v.is_nan() && !is_target) {
            return Err(match path {
                Some(p) => format!(
                    "integrity check failed: non-finite feature ({v}) at slot {slot} in {} at ts_ms={ts_ms}",
                    p.display()
                ),
                None => format!(
                    "non-finite feature value ({v}) at slot {slot} in record at ts_ms={ts_ms}"
                ),
            });
        }
    }
    Ok(())
}

/// Scan a `.wt02` / `.wt02.zst` file in streaming mode, verifying `schema_hash` and collecting
/// exact record count, timestamp bounds, sortedness, and unique entity set.
pub(crate) fn scan_wt02_file(
    path: &Path,
    expected_sh: u64,
    target_mask: &[bool],
) -> Result<ScannedBinaryShard, String> {
    let mut n_records = 0u64;
    let mut first_ts = i64::MAX;
    let mut last_ts = i64::MIN;
    let mut prev_ts: Option<i64> = None;
    let mut is_sorted = true;
    let mut entities = HashSet::new();
    let mut feat_buf = Vec::new();
    visit_wt02_file(path, |_, rec| {
        let sh = rec.schema_hash();
        if sh != 0 && sh != expected_sh {
            return Err(format!(
                "{}: record schema_hash {sh:016x} != spec {expected_sh:016x}",
                path.display()
            ));
        }
        let nf = rec.num_features();
        if feat_buf.len() < nf {
            feat_buf.resize(nf, 0.0);
        }
        rec.copy_features_into(&mut feat_buf[..nf]);
        check_feature_values(&feat_buf[..nf], target_mask, rec.ts_ms, Some(path))?;
        if let Some(p) = prev_ts {
            if rec.ts_ms < p {
                is_sorted = false;
            }
        }
        prev_ts = Some(rec.ts_ms);
        first_ts = first_ts.min(rec.ts_ms);
        last_ts = last_ts.max(rec.ts_ms);
        if !rec.is_global() {
            entities.insert(rec.tenant_id);
        }
        n_records += 1;
        Ok(())
    })?;
    Ok(ScannedBinaryShard {
        summary: ShardSummary {
            path: path.to_path_buf(),
            n_records,
            first_ts_ms: first_ts,
            last_ts_ms: last_ts,
        },
        is_sorted,
        entities,
    })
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
    if let Some((slot, &v)) = features.iter().enumerate().find(|(_, v)| v.is_infinite()) {
        return Err(format!(
            "non-finite feature value ({v}) at slot {slot} in record at ts_ms={ts}"
        ));
    }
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
        let target_mask = target_slot_mask(&spec);
        let mut sink = TapeSink::open_with_bounds(dir, first, last, bounds)?;
        let mut rec = Vec::with_capacity(64 + obs_dim * 4 + emb_dim);
        for &i in &order {
            let m = &rows[i];
            let eb =
                (m.emb_at.1 > 0).then(|| (m.emb_scale, &emb[m.emb_at.0..m.emb_at.0 + m.emb_at.1]));
            let head = (m.global, m.entity, m.group, m.kind, m.ts);
            let feats = &slots[i * obs_dim..(i + 1) * obs_dim];
            check_feature_values(feats, &target_mask, m.ts, None)?;
            encode_wt02(
                sh,
                head,
                feats,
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_from_shards(
        spec: &ProjectSpec,
        dir: &Path,
        shards: Vec<ShardSummary>,
        boundary_ts: Option<&[i64]>,
        bounds: SplitBounds,
        shard_ms: i64,
        n_dup: u64,
        n_entities: u64,
    ) -> Result<Self, String> {
        bounds.validate()?;
        if shards.is_empty() {
            return Err("no events".into());
        }
        let first = shards.iter().map(|s| s.first_ts_ms).min().unwrap();
        let last = shards.iter().map(|s| s.last_ts_ms).max().unwrap();
        let counts: Vec<u64> = shards.iter().map(|s| s.n_records).collect();
        let regions: Vec<u8> = shards
            .iter()
            .map(|s| bounds.region(s.first_ts_ms))
            .collect();
        let b_at = |idx: usize| -> i64 {
            boundary_ts
                .and_then(|b| b.get(idx).copied())
                .unwrap_or_else(|| shards[idx].first_ts_ms)
        };
        let (t_end, v_end, val_from_ms, lb_from, val_src, lb_src) = match (
            bounds.val_from_ms,
            bounds.lockbox_from_ms,
        ) {
            (Some(v), Some(l)) => {
                let t_end = regions.partition_point(|&r| r < 1);
                let v_end = regions.partition_point(|&r| r < 2);
                if t_end == 0 {
                    return Err(format!(
                            "explicit split val_from_ms={v} leaves empty train split (first_ts_ms={first})"
                        ));
                }
                if v_end <= t_end {
                    return Err(format!(
                            "explicit split val_from_ms={v}..lockbox_from_ms={l} leaves empty val split"
                        ));
                }
                if v_end >= shards.len() {
                    return Err(format!(
                            "explicit split lockbox_from_ms={l} leaves empty lockbox split (last_ts_ms={last})"
                        ));
                }
                (t_end, v_end, v, l, "explicit", "explicit")
            }
            (Some(v), None) => {
                let t_end = regions.partition_point(|&r| r < 1);
                if t_end == 0 {
                    return Err(format!(
                            "explicit split val_from_ms={v} leaves empty train split (first_ts_ms={first})"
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
                (t_end, v_end, v, b_at(v_end), "explicit", "fraction")
            }
            (None, Some(l)) => {
                let v_end = regions.partition_point(|&r| r < 2);
                if v_end >= shards.len() {
                    return Err(format!(
                            "explicit split lockbox_from_ms={l} leaves empty lockbox split (last_ts_ms={last})"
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
                (t_end, v_end, b_at(t_end), l, "fraction", "explicit")
            }
            (None, None) => {
                let Some((t_end, v_end)) =
                    split_shards_by_quantile(&counts, VAL_FRACTION, LOCKBOX_FRACTION)
                else {
                    return Err(format!(
                        "{} shard(s) of events: need at least 3 (train, val, lockbox)",
                        shards.len()
                    ));
                };
                (
                    t_end,
                    v_end,
                    b_at(t_end),
                    b_at(v_end),
                    "fraction",
                    "fraction",
                )
            }
        };
        let (train_s, rest) = shards.split_at(t_end);
        let (val_s, lb_s) = rest.split_at(v_end - t_end);
        let paths =
            |xs: &[ShardSummary]| -> Vec<PathBuf> { xs.iter().map(|s| s.path.clone()).collect() };
        let sum = |xs: &[ShardSummary]| -> u64 { xs.iter().map(|s| s.n_records).sum() };
        Ok(Self {
            project: spec.project.clone(),
            model: spec.model.clone(),
            dir: dir.to_path_buf(),
            train: paths(train_s),
            val: paths(val_s),
            lockbox: paths(lb_s),
            n_train: sum(train_s),
            n_val: sum(val_s),
            n_lockbox: sum(lb_s),
            val_from_ms,
            lockbox_from_ms: lb_from,
            shard_ms,
            shard_stats: shards,
            n_duplicates: n_dup,
            n_entities,
            obs_dim: spec.events.obs_dim as usize,
            emb_dim: spec.events.emb_dim as usize,
            first_ts_ms: first,
            last_ts_ms: last,
            split_note: format!("lockbox_from={lb_from}:{lb_src}|val_from={val_from_ms}:{val_src}"),
        })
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
        let stats_by_path: HashMap<&Path, &ShardSummary> = self
            .shard_stats
            .iter()
            .map(|s| (s.path.as_path(), s))
            .collect();
        let upload_paths: Vec<&PathBuf> = self.train.iter().chain(&self.val).collect();
        let (mut shards, _) =
            upload_tv_shards(transport, &r2_name, &upload_paths, &stats_by_path, &prev)?;
        shards.sort_by(|a, b| a.name.cmp(&b.name));
        let lb_set: HashSet<&Path> = self.lockbox.iter().map(PathBuf::as_path).collect();
        let lb_first_ts = self
            .shard_stats
            .iter()
            .filter(|s| lb_set.contains(s.path.as_path()))
            .map(|s| s.first_ts_ms)
            .min()
            .or(Some(self.lockbox_from_ms));
        let lb_last_ts = self
            .shard_stats
            .iter()
            .filter(|s| lb_set.contains(s.path.as_path()))
            .map(|s| s.last_ts_ms)
            .max()
            .or(Some(self.last_ts_ms));
        let manifest = DatasetManifest {
            project: r2_name.clone(),
            version: 1,
            updated_ms: now_ms(),
            pii_scrubbed: true,
            scrub_policy: SCRUB_POLICY.into(),
            shards,
            schema_hash: Some(spec.events.schema_hash.clone()),
            spec_version: Some(sv.clone()),
            val_from_ms: Some(self.val_from_ms),
            lockbox_from_ms: Some(self.lockbox_from_ms),
            lockbox_version_id: Some(lb.version_id.clone()),
            lockbox_bucket: lb_ref.bucket.clone(),
            lockbox_key: Some(lb_ref.key.clone()),
            lockbox_sha256: Some(lb_ref.sha256.clone()),
            lockbox_bytes: Some(lb_ref.bytes),
            lockbox_first_ts_ms: lb_first_ts,
            lockbox_last_ts_ms: lb_last_ts,
            n_lockbox: Some(self.n_lockbox),
            n_entities: Some(self.n_entities),
            shard_ms: Some(self.shard_ms),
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

    /// Run streaming pre-sync integrity checks over this tape (`O(entities)` RAM when `ref_slots`
    /// are declared, `O(1)` RAM otherwise):
    /// 1. `0` NaN/Inf feature values across all shards.
    /// 2. `0` same-ms `ref_slots` leakage (`ts_ref < ts_event`) + per-slot `ref_id` coverage report.
    /// 3. Post-right-censoring per-head matured label counts across `val` and `lockbox` (fails
    ///    loud if any horizon head has `0` matured labels in `val` or `lockbox`).
    pub fn verify_integrity(&self, spec: &ProjectSpec) -> Result<TapeIntegrity, String> {
        let mut head_checks = build_head_checks(spec)?;
        let n_ref_slots = spec.events.ref_slots.len();
        let mut ref_tracker = (n_ref_slots > 0).then(|| RefLeakTracker::new(n_ref_slots));
        let mut non_global_records = 0u64;

        let stats_by_path: HashMap<&Path, &ShardSummary> = self
            .shard_stats
            .iter()
            .map(|s| (s.path.as_path(), s))
            .collect();
        let val_end_ms = self
            .val
            .iter()
            .filter_map(|p| stats_by_path.get(p.as_path()).map(|s| s.last_ts_ms))
            .max()
            .unwrap_or(self.lockbox_from_ms);
        let lb_end_ms = self
            .lockbox
            .iter()
            .filter_map(|p| stats_by_path.get(p.as_path()).map(|s| s.last_ts_ms))
            .max()
            .unwrap_or(self.last_ts_ms);

        let target_mask = target_slot_mask(spec);
        let mut feat_buf = vec![0.0f32; spec.events.obs_dim as usize];
        let splits: [(u8, &[PathBuf]); 3] = [(0, &self.train), (1, &self.val), (2, &self.lockbox)];
        for (split_idx, paths) in splits {
            let split_end_ms = if split_idx == 1 {
                val_end_ms
            } else if split_idx == 2 {
                lb_end_ms
            } else {
                val_end_ms
            };
            for path in paths {
                visit_wt02_file(path, |_, rec| {
                    let nf = rec.num_features();
                    if feat_buf.len() < nf {
                        feat_buf.resize(nf, 0.0);
                    }
                    rec.copy_features_into(&mut feat_buf[..nf]);
                    check_feature_values(&feat_buf[..nf], &target_mask, rec.ts_ms, Some(path))?;
                    if spec.events.is_target_kind_id(rec.stream_id) {
                        return Ok(());
                    }
                    if !rec.is_global() {
                        non_global_records += 1;
                    }
                    if let Some(rt) = ref_tracker.as_mut() {
                        rt.observe(&rec)?;
                    }
                    if split_idx == 1 || split_idx == 2 {
                        let slot_ev = SlotEvent {
                            schema: &spec.events,
                            kind: rec.stream_id,
                            ts_ms: rec.ts_ms,
                            features: &feat_buf[..nf],
                        };
                        for hc in &mut head_checks {
                            if hc.matches_trigger(&rec, &slot_ev) {
                                let matured =
                                    rec.ts_ms.saturating_add(hc.horizon_ms) <= split_end_ms;
                                if split_idx == 1 {
                                    hc.val_triggers += 1;
                                    if matured {
                                        hc.val_matured += 1;
                                    }
                                } else {
                                    hc.lockbox_triggers += 1;
                                    if matured {
                                        hc.lockbox_matured += 1;
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
            }
        }

        let ref_slots = if let Some(mut rt) = ref_tracker {
            rt.flush()?;
            if rt.same_ms_leaks > 0 {
                let (slot, ts, ref_id) = rt.first_leak.unwrap();
                let sname = spec
                    .events
                    .ref_slots
                    .get(usize::from(slot))
                    .map_or("?", String::as_str);
                return Err(format!(
                    "integrity check failed: {} same-ms ref_slots leakage event(s) (ts_ref == ts_event); first at slot `{sname}` (#{slot}) ts_ms={ts} ref_id={ref_id} — referenced entities must emit strictly before ts_event (ts_ref < ts_event)",
                    rt.same_ms_leaks
                ));
            }
            spec.events
                .ref_slots
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let populated = rt.populated[i];
                    let resolved = rt.resolved[i];
                    RefSlotCoverage {
                        slot: name.clone(),
                        populated,
                        resolved,
                        coverage: if non_global_records > 0 {
                            populated as f64 / non_global_records as f64
                        } else {
                            0.0
                        },
                        resolved_rate: if populated > 0 {
                            resolved as f64 / populated as f64
                        } else {
                            0.0
                        },
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut head_maturity = Vec::with_capacity(head_checks.len());
        let val_span = val_end_ms.saturating_sub(self.val_from_ms);
        let lb_span = lb_end_ms.saturating_sub(self.lockbox_from_ms);
        for hc in head_checks {
            if hc.horizon_ms > 0 {
                if hc.val_triggers > 0 && hc.val_matured == 0 {
                    return Err(format!(
                        "integrity check failed: head `{}` (horizon {}ms) has 0 matured val labels after right-censoring (val_triggers={}, val_span={}ms) — widen val split or pass --val-from-ms",
                        hc.name, hc.horizon_ms, hc.val_triggers, val_span
                    ));
                }
                if hc.lockbox_triggers > 0 && hc.lockbox_matured == 0 {
                    return Err(format!(
                        "integrity check failed: head `{}` (horizon {}ms) has 0 matured lockbox labels after right-censoring (lockbox_triggers={}, lockbox_span={}ms) — widen lockbox split or pass --lockbox-from-ms",
                        hc.name, hc.horizon_ms, hc.lockbox_triggers, lb_span
                    ));
                }
            }
            head_maturity.push(HeadMaturity {
                head: hc.name,
                horizon_ms: hc.horizon_ms,
                val_triggers: hc.val_triggers,
                val_matured: hc.val_matured,
                lockbox_triggers: hc.lockbox_triggers,
                lockbox_matured: hc.lockbox_matured,
            });
        }

        Ok(TapeIntegrity {
            ref_slots,
            head_maturity,
        })
    }
}

/// Per-slot `ref_slots` coverage and strict `ts_ref < ts_event` resolution summary.
#[derive(Debug, Clone, PartialEq)]
pub struct RefSlotCoverage {
    pub slot: String,
    pub populated: u64,
    pub resolved: u64,
    pub coverage: f64,
    pub resolved_rate: f64,
}

/// Post-right-censoring matured trigger counts per head across `val` and `lockbox`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadMaturity {
    pub head: String,
    pub horizon_ms: i64,
    pub val_triggers: u64,
    pub val_matured: u64,
    pub lockbox_triggers: u64,
    pub lockbox_matured: u64,
}

/// Pre-sync integrity check report returned by [`BuiltTape::verify_integrity`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TapeIntegrity {
    pub ref_slots: Vec<RefSlotCoverage>,
    pub head_maturity: Vec<HeadMaturity>,
}

struct RefLeakTracker {
    n_slots: usize,
    cur_ts: Option<i64>,
    cur_emitters: HashSet<u32>,
    cur_refs: Vec<(u8, u32)>,
    prior_seen: HashSet<u32>,
    populated: Vec<u64>,
    resolved: Vec<u64>,
    same_ms_leaks: u64,
    first_leak: Option<(u8, i64, u32)>,
}

impl RefLeakTracker {
    fn new(n_slots: usize) -> Self {
        Self {
            n_slots,
            cur_ts: None,
            cur_emitters: HashSet::new(),
            cur_refs: Vec::new(),
            prior_seen: HashSet::new(),
            populated: vec![0; n_slots],
            resolved: vec![0; n_slots],
            same_ms_leaks: 0,
            first_leak: None,
        }
    }

    fn flush(&mut self) -> Result<(), String> {
        let Some(ts) = self.cur_ts else {
            return Ok(());
        };
        for &(slot, ref_id) in &self.cur_refs {
            let s = usize::from(slot);
            if s >= self.n_slots {
                continue;
            }
            self.populated[s] += 1;
            if self.cur_emitters.contains(&ref_id) {
                self.same_ms_leaks += 1;
                if self.first_leak.is_none() {
                    self.first_leak = Some((slot, ts, ref_id));
                }
            }
            if self.prior_seen.contains(&ref_id) {
                self.resolved[s] += 1;
            }
        }
        self.prior_seen.extend(self.cur_emitters.drain());
        self.cur_refs.clear();
        Ok(())
    }

    fn observe(&mut self, rec: &TapeRecordRef<'_>) -> Result<(), String> {
        if self.cur_ts.is_some_and(|prev| rec.ts_ms != prev) {
            self.flush()?;
        }
        self.cur_ts = Some(rec.ts_ms);
        let emitter = if rec.is_global() {
            GLOBAL_ENTITY_ID
        } else {
            rec.tenant_id
        };
        self.cur_emitters.insert(emitter);
        for (slot, ref_id) in rec.refs() {
            self.cur_refs.push((slot, ref_id));
        }
        Ok(())
    }
}

struct HeadMaturityCheck {
    name: String,
    horizon_ms: i64,
    global_only: bool,
    kind_id: Option<u16>,
    pattern: Option<Pattern>,
    val_triggers: u64,
    val_matured: u64,
    lockbox_triggers: u64,
    lockbox_matured: u64,
}

impl HeadMaturityCheck {
    fn matches_trigger(&self, rec: &TapeRecordRef<'_>, slot_ev: &SlotEvent<'_>) -> bool {
        if self.global_only != rec.is_global() {
            return false;
        }
        if let Some(k) = self.kind_id {
            if rec.stream_id != k {
                return false;
            }
        }
        if let Some(pat) = self.pattern.as_ref() {
            return pat.matches(slot_ev);
        }
        true
    }
}

fn query_horizon_ms(q: &Query) -> i64 {
    match &q.window {
        Window::Within(d) => (*d).max(0),
        Window::Between(off, d) => off.saturating_add(*d).max(0),
        Window::Until(_) | Window::AtTrigger => 0,
    }
}

fn build_head_checks(spec: &ProjectSpec) -> Result<Vec<HeadMaturityCheck>, String> {
    let mut out = Vec::with_capacity(spec.outcomes.len() + spec.acts.len() + spec.ranks.len());
    for o in &spec.outcomes {
        let q = Query::parse(&o.query).map_err(|e| format!("outcome `{}` query: {e}", o.name))?;
        let kind_id =
            q.at.as_ref()
                .and_then(|p| spec.events.kinds.iter().position(|k| k == &p.kind))
                .and_then(|i| u16::try_from(i).ok());
        out.push(HeadMaturityCheck {
            name: o.name.clone(),
            horizon_ms: query_horizon_ms(&q),
            global_only: o.stream() == Scope::Global,
            kind_id,
            pattern: q.at,
            val_triggers: 0,
            val_matured: 0,
            lockbox_triggers: 0,
            lockbox_matured: 0,
        });
    }
    for a in &spec.acts {
        let q = Query::parse(&a.reward).map_err(|e| format!("act `{}` reward: {e}", a.name))?;
        let kind_id = spec
            .events
            .kinds
            .iter()
            .position(|k| k == &a.kind)
            .and_then(|i| u16::try_from(i).ok());
        out.push(HeadMaturityCheck {
            name: a.name.clone(),
            horizon_ms: query_horizon_ms(&q),
            global_only: a.scope == Scope::Global,
            kind_id,
            pattern: None,
            val_triggers: 0,
            val_matured: 0,
            lockbox_triggers: 0,
            lockbox_matured: 0,
        });
    }
    for r in &spec.ranks {
        let q =
            Query::parse(&r.relevance).map_err(|e| format!("rank `{}` relevance: {e}", r.name))?;
        let kind_id = spec
            .events
            .kinds
            .iter()
            .position(|k| k == &r.candidate)
            .and_then(|i| u16::try_from(i).ok());
        out.push(HeadMaturityCheck {
            name: r.name.clone(),
            horizon_ms: query_horizon_ms(&q),
            global_only: false,
            kind_id,
            pattern: None,
            val_triggers: 0,
            val_matured: 0,
            lockbox_triggers: 0,
            lockbox_matured: 0,
        });
    }
    Ok(out)
}

/// Pre-sync NaN/Inf + same-ms `ref_slots` integrity check for incremental `--append` shards.
pub(crate) fn verify_append_shards(
    spec: &ProjectSpec,
    shards: &[ShardSummary],
) -> Result<(), String> {
    let n_ref_slots = spec.events.ref_slots.len();
    let mut ref_tracker = (n_ref_slots > 0).then(|| RefLeakTracker::new(n_ref_slots));
    let target_mask = target_slot_mask(spec);
    let mut feat_buf = vec![0.0f32; spec.events.obs_dim as usize];
    for s in shards {
        visit_wt02_file(&s.path, |_, rec| {
            let nf = rec.num_features();
            if feat_buf.len() < nf {
                feat_buf.resize(nf, 0.0);
            }
            rec.copy_features_into(&mut feat_buf[..nf]);
            check_feature_values(&feat_buf[..nf], &target_mask, rec.ts_ms, Some(&s.path))?;
            if let Some(rt) = ref_tracker.as_mut() {
                rt.observe(&rec)?;
            }
            Ok(())
        })?;
    }
    if let Some(mut rt) = ref_tracker {
        rt.flush()?;
        if rt.same_ms_leaks > 0 {
            let (slot, ts, ref_id) = rt.first_leak.unwrap();
            let sname = spec
                .events
                .ref_slots
                .get(usize::from(slot))
                .map_or("?", String::as_str);
            return Err(format!(
                "integrity check failed: {} same-ms ref_slots leakage event(s) (ts_ref == ts_event); first at slot `{sname}` (#{slot}) ts_ms={ts} ref_id={ref_id}",
                rt.same_ms_leaks
            ));
        }
    }
    Ok(())
}

fn upload_tv_shards(
    transport: &WattTransport,
    r2_name: &str,
    upload_paths: &[&PathBuf],
    stats_by_path: &HashMap<&Path, &ShardSummary>,
    prev: &HashMap<String, (String, u64)>,
) -> Result<(Vec<DatasetShard>, usize), String> {
    if upload_paths.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let make_shard = |p: &Path, name: String, sha256: String, bytes: u64, r2_key: String| {
        let st = stats_by_path.get(p).copied();
        DatasetShard {
            name,
            sha256,
            bytes,
            r2_key,
            n_records: st.map(|s| s.n_records),
            first_ts_ms: st.map(|s| s.first_ts_ms),
            last_ts_ms: st.map(|s| s.last_ts_ms),
        }
    };
    match transport {
        WattTransport::Direct(store) => {
            let out: Vec<(DatasetShard, bool)> = map_parallel(upload_paths, "upload", |p| {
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
                let uploaded = !prev_match || !store.has_object(&r2_key, len);
                if uploaded {
                    store.put_object(&r2_key, &bytes)?;
                }
                Ok((make_shard(p, name, sha256, len, r2_key), uploaded))
            })?;
            let uploaded = out.iter().filter(|(_, u)| *u).count();
            Ok((out.into_iter().map(|(s, _)| s).collect(), uploaded))
        }
        WattTransport::Presigned(cfg) => {
            let prepared: Vec<(DatasetShard, Option<Vec<u8>>)> =
                map_parallel(upload_paths, "compress", |p| {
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
                    let shard = make_shard(p, name, sha256, len, r2_key);
                    Ok((shard, (!prev_match).then_some(bytes)))
                })?;
            let presign_agent = parallel_agent();
            let uploads: Vec<PresignedUpload<'_>> = prepared
                .iter()
                .filter_map(|(s, b)| {
                    Some(PresignedUpload {
                        rel_key: s.name.as_str(),
                        display_key: s.r2_key.clone(),
                        sha256: s.sha256.as_str(),
                        bytes: b.as_deref()?,
                        overwrite: true,
                    })
                })
                .collect();
            let uploaded =
                upload_presigned_waves(cfg, &presign_agent, r2_name, "upload", &uploads)?;
            Ok((prepared.into_iter().map(|(s, _)| s).collect(), uploaded))
        }
    }
}

/// Summary counters returned by an incremental `--append` sync.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AppendStats {
    pub reused_shards: usize,
    pub uploaded_shards: usize,
    pub reused_lockbox: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_append_with_transport(
    transport: &WattTransport,
    control: Option<&WattControlClient>,
    spec: &ProjectSpec,
    spec_ref: Option<String>,
    prev_manifest: &DatasetManifest,
    new_shards: Vec<ShardSummary>,
    new_entities: u64,
    bounds: SplitBounds,
) -> Result<(BuiltTape, DatasetEvent, AppendStats), String> {
    bounds.validate()?;
    if new_shards.is_empty() {
        return Err("no new events to append".into());
    }
    let prev_sh = prev_manifest.schema_hash.as_deref().ok_or_else(|| {
        "existing R2 manifest predates v0.11.10 metadata (missing schema_hash); run one full sync first".to_string()
    })?;
    if prev_sh != spec.events.schema_hash {
        return Err(format!(
            "cannot --append: existing manifest schema_hash `{prev_sh}` != spec `{}` (run a full sync)",
            spec.events.schema_hash
        ));
    }
    let prev_val = prev_manifest
        .val_from_ms
        .ok_or("existing manifest missing val_from_ms; run one full sync first")?;
    let prev_lb = prev_manifest
        .lockbox_from_ms
        .ok_or("existing manifest missing lockbox_from_ms; run one full sync first")?;
    let eff_val = bounds.val_from_ms.unwrap_or(prev_val);
    let eff_lb = bounds.lockbox_from_ms.unwrap_or(prev_lb);
    if eff_val >= eff_lb {
        return Err(format!(
            "effective split bounds must satisfy val_from_ms ({eff_val}) < lockbox_from_ms ({eff_lb})"
        ));
    }
    for s in &prev_manifest.shards {
        if s.n_records.is_none() || s.first_ts_ms.is_none() || s.last_ts_ms.is_none() {
            return Err(format!(
                "existing manifest shard `{}` lacks record/timestamp metadata; run one full sync first",
                s.name
            ));
        }
    }

    let r2_name = format!("{}-{}", spec.project, spec.model).to_ascii_lowercase();
    let new_first_ts = new_shards.iter().map(|s| s.first_ts_ms).min().unwrap();
    let new_last_ts = new_shards.iter().map(|s| s.last_ts_ms).max().unwrap();

    let mut new_tv = Vec::new();
    let mut new_lb = Vec::new();
    for s in &new_shards {
        if s.last_ts_ms < eff_lb {
            if s.first_ts_ms < eff_val && s.last_ts_ms >= eff_val {
                return Err(format!(
                    "new shard {} straddles val_from_ms={eff_val}",
                    s.path.display()
                ));
            }
            new_tv.push(s.clone());
        } else if s.first_ts_ms >= eff_lb {
            new_lb.push(s.clone());
        } else {
            return Err(format!(
                "new shard {} straddles lockbox_from_ms={eff_lb}",
                s.path.display()
            ));
        }
    }

    let zst_name = |p: &Path| -> Result<String, String> {
        let raw = p
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("shard path {} has no UTF-8 file name", p.display()))?;
        Ok(if raw.ends_with(".zst") {
            raw.to_string()
        } else {
            format!("{raw}.zst")
        })
    };
    let mut replacing_names = HashSet::new();
    for s in &new_tv {
        replacing_names.insert(zst_name(&s.path)?);
    }

    let mut kept: Vec<DatasetShard> = Vec::with_capacity(prev_manifest.shards.len());
    for old in &prev_manifest.shards {
        let (o_first, o_last) = (old.first_ts_ms.unwrap(), old.last_ts_ms.unwrap());
        if replacing_names.contains(&old.name) {
            continue;
        }
        if o_last >= new_first_ts {
            return Err(format!(
                "new data starts at {new_first_ts}, overlapping existing shard `{}` ({o_first}..{o_last}); pass data strictly after existing shards or run a full sync",
                old.name
            ));
        }
        if o_last >= eff_lb {
            return Err(format!(
                "existing shard `{}` ({o_first}..{o_last}) crosses lockbox_from_ms={eff_lb}; run a full sync",
                old.name
            ));
        }
        if o_first < eff_val && o_last >= eff_val {
            return Err(format!(
                "existing shard `{}` ({o_first}..{o_last}) straddles val_from_ms={eff_val}; run a full sync",
                old.name
            ));
        }
        kept.push(old.clone());
    }
    let reused_shards = kept.len();

    let prev_hashes: HashMap<String, (String, u64)> = prev_manifest
        .shards
        .iter()
        .map(|s| (s.r2_key.clone(), (s.sha256.clone(), s.bytes)))
        .collect();
    let stats_by_path: HashMap<&Path, &ShardSummary> =
        new_tv.iter().map(|s| (s.path.as_path(), s)).collect();
    let upload_paths: Vec<&PathBuf> = new_tv.iter().map(|s| &s.path).collect();
    let (uploaded_tv, uploaded_shards) = upload_tv_shards(
        transport,
        &r2_name,
        &upload_paths,
        &stats_by_path,
        &prev_hashes,
    )?;

    let sv = spec.version_id();
    let val_tag = if bounds.val_from_ms.is_some() {
        "explicit"
    } else {
        "inherited"
    };
    let lb_tag = if bounds.lockbox_from_ms.is_some() {
        "explicit"
    } else {
        "inherited"
    };
    let split_note = format!("lockbox_from={eff_lb}:{lb_tag}|val_from={eff_val}:{val_tag}");
    let split_def =
        format!("days(lockbox>={LOCKBOX_FRACTION},val>={VAL_FRACTION})|{split_note}|spec={sv}");

    let (lb_version_id, lb_ref, n_lockbox, lb_first_ts, lb_last_ts, reused_lockbox) = if new_lb
        .is_empty()
    {
        if eff_lb != prev_lb {
            return Err(format!(
                "changed lockbox_from_ms ({prev_lb} -> {eff_lb}) with no new lockbox rows; run a full sync"
            ));
        }
        let ver = prev_manifest
            .lockbox_version_id
            .clone()
            .ok_or("existing manifest missing lockbox_version_id; run one full sync first")?;
        let bucket = prev_manifest.lockbox_bucket.clone();
        let key = prev_manifest
            .lockbox_key
            .clone()
            .ok_or("existing manifest missing lockbox_key; run one full sync first")?;
        let sha256 = prev_manifest
            .lockbox_sha256
            .clone()
            .ok_or("existing manifest missing lockbox_sha256; run one full sync first")?;
        let bytes = prev_manifest
            .lockbox_bytes
            .ok_or("existing manifest missing lockbox_bytes; run one full sync first")?;
        let n_lb = prev_manifest
            .n_lockbox
            .ok_or("existing manifest missing n_lockbox; run one full sync first")?;
        (
            ver,
            ArtifactRef {
                bucket,
                key,
                sha256,
                bytes,
                kind: ArtifactKind::Lockbox,
            },
            n_lb,
            prev_manifest.lockbox_first_ts_ms,
            prev_manifest.lockbox_last_ts_ms,
            true,
        )
    } else {
        if eff_lb == prev_lb {
            let guard_ts = prev_manifest.lockbox_first_ts_ms.unwrap_or(eff_lb);
            if new_first_ts > guard_ts {
                return Err(format!(
                    "cannot partially append into existing sealed lockbox (lockbox_from_ms={eff_lb}, existing lockbox starts at {guard_ts}, new data starts at {new_first_ts}): pass all rows >= {eff_lb} or advance --lockbox-from-ms"
                ));
            }
        }
        let lb_raw_paths: Vec<PathBuf> = new_lb.iter().map(|s| s.path.clone()).collect();
        let lb_paths = map_parallel(&lb_raw_paths, "lockbox-zst", |p| compress_shard_file(p))?;
        let (lb, lb_ref) =
            transport.seal_lockbox(&spec.project, &spec.model, &lb_paths, &split_def, true)?;
        let n_lb: u64 = new_lb.iter().map(|s| s.n_records).sum();
        let f_ts = new_lb.iter().map(|s| s.first_ts_ms).min();
        let l_ts = new_lb.iter().map(|s| s.last_ts_ms).max();
        (lb.version_id, lb_ref, n_lb, f_ts, l_ts, false)
    };

    let mut all_shards = kept;
    all_shards.extend(uploaded_tv);
    all_shards.sort_by(|a, b| a.name.cmp(&b.name));

    let (mut n_train, mut n_val) = (0u64, 0u64);
    let mut first_ts = new_first_ts;
    let mut last_ts = new_last_ts;
    if let Some(f) = lb_first_ts {
        first_ts = first_ts.min(f);
    }
    if let Some(l) = lb_last_ts {
        last_ts = last_ts.max(l);
    }
    for s in &all_shards {
        let (n, f, l) = (
            s.n_records.unwrap_or(0),
            s.first_ts_ms.unwrap_or(i64::MAX),
            s.last_ts_ms.unwrap_or(i64::MIN),
        );
        first_ts = first_ts.min(f);
        last_ts = last_ts.max(l);
        if l < eff_val {
            n_train += n;
        } else {
            n_val += n;
        }
    }
    if n_train == 0 {
        return Err(format!(
            "--append leaves empty train split (val_from_ms={eff_val})"
        ));
    }
    if n_val == 0 {
        return Err(format!(
            "--append leaves empty val split (val_from_ms={eff_val}..lockbox_from_ms={eff_lb})"
        ));
    }
    if n_lockbox == 0 {
        return Err(format!(
            "--append leaves empty lockbox split (lockbox_from_ms={eff_lb})"
        ));
    }
    let n_entities = prev_manifest.n_entities.unwrap_or(0).max(new_entities);
    let shard_ms = prev_manifest.shard_ms.unwrap_or(DAY_MS);
    let manifest = DatasetManifest {
        project: r2_name.clone(),
        version: 1,
        updated_ms: now_ms(),
        pii_scrubbed: true,
        scrub_policy: SCRUB_POLICY.into(),
        shards: all_shards,
        schema_hash: Some(spec.events.schema_hash.clone()),
        spec_version: Some(sv.clone()),
        val_from_ms: Some(eff_val),
        lockbox_from_ms: Some(eff_lb),
        lockbox_version_id: Some(lb_version_id.clone()),
        lockbox_bucket: lb_ref.bucket.clone(),
        lockbox_key: Some(lb_ref.key.clone()),
        lockbox_sha256: Some(lb_ref.sha256.clone()),
        lockbox_bytes: Some(lb_ref.bytes),
        lockbox_first_ts_ms: lb_first_ts,
        lockbox_last_ts_ms: lb_last_ts,
        n_lockbox: Some(n_lockbox),
        n_entities: Some(n_entities),
        shard_ms: Some(shard_ms),
    };
    manifest.validate_for_upload()?;
    let mj =
        serde_json::to_vec(&manifest).map_err(|e| format!("serialize dataset manifest: {e}"))?;
    let (manifest_sha, hp) = manifest_digest(&mj);
    transport.put_object_under(&r2_name, "manifest.json", &manifest_sha, &mj, true)?;
    let n_records = n_train + n_val + n_lockbox;
    let ev = DatasetEvent {
        schema: WIRE_SCHEMA_VERSION,
        ts_ms: now_ms(),
        project: spec.project.clone(),
        model: spec.model.clone(),
        version_id: format!("{hp:016x}"),
        manifest_url: format!("r2://{r2_name}/manifest.json"),
        manifest: transport.put_bytes(&mj, ArtifactKind::Dataset)?,
        lockbox_version_id: lb_version_id,
        lockbox: lb_ref,
        n_records,
        n_train,
        n_val,
        n_lockbox,
        val_from_ms: eff_val,
        n_entities,
        heads: spec.head_names().iter().map(|s| (*s).to_string()).collect(),
        obs_dim: spec.events.obs_dim,
        emb_dim: spec.events.emb_dim,
        schema_hash: spec.events.schema_hash.clone(),
        first_ts_ms: first_ts,
        last_ts_ms: last_ts,
        capability_manifest: Some(spec.manifest(env!("CARGO_PKG_VERSION"))),
        spec_version: Some(sv),
        spec_ref,
    };
    ev.validate().map_err(|e| e.to_string())?;
    if let Some(c) = control {
        c.post_dataset(&ev)?;
    }
    let tape = BuiltTape {
        project: spec.project.clone(),
        model: spec.model.clone(),
        dir: new_shards[0]
            .path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf(),
        train: new_tv
            .iter()
            .filter(|s| s.last_ts_ms < eff_val)
            .map(|s| s.path.clone())
            .collect(),
        val: new_tv
            .iter()
            .filter(|s| s.first_ts_ms >= eff_val)
            .map(|s| s.path.clone())
            .collect(),
        lockbox: new_lb.iter().map(|s| s.path.clone()).collect(),
        n_train,
        n_val,
        n_lockbox,
        val_from_ms: eff_val,
        lockbox_from_ms: eff_lb,
        shard_ms,
        shard_stats: new_shards,
        n_duplicates: 0,
        n_entities,
        obs_dim: spec.events.obs_dim as usize,
        emb_dim: spec.events.emb_dim as usize,
        first_ts_ms: first_ts,
        last_ts_ms: last_ts,
        split_note,
    };
    Ok((
        tape,
        ev,
        AppendStats {
            reused_shards,
            uploaded_shards,
            reused_lockbox,
        },
    ))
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

    #[test]
    fn tape_sync_writer_streams_zst_and_enforces_monotonic_ts() {
        let dir = std::env::temp_dir().join(format!("watt_sync_writer_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let spec = Project::<Ev>::new("toy", "Gen")
            .outcome("hit", "occurs(B).within(1d).at(A)")
            .spec(0)
            .unwrap();
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16).unwrap();

        let zst_dir = dir.join("zst_shards");
        let mut w =
            TapeSyncWriter::open_capped(&zst_dir, &spec, DAY_MS, 256, 4, SplitBounds::default())
                .unwrap();
        for d in 100..112i64 {
            for i in 0..6i64 {
                let ts = d * DAY_MS + i * 1_000;
                w.push_event(&Ev {
                    entity: (i % 4) as u64 + 1,
                    ts,
                    kind: (i % 2) as u16,
                    x: i as f32,
                })
                .unwrap();
            }
        }
        // Out-of-order timestamp rejected loudly without corrupting stream.
        let err = w
            .push_event(&Ev {
                entity: 1,
                ts: 100 * DAY_MS,
                kind: 0,
                x: 0.0,
            })
            .unwrap_err();
        assert!(err.contains("chronological order"), "{err}");
        assert_eq!(w.n_records(), 72);

        let shards = w.finish_shards().unwrap();
        assert!(shards.len() >= 12, "got {} shards", shards.len());
        let mut total_scanned = 0u64;
        for s in &shards {
            assert!(
                s.path.to_string_lossy().ends_with(".wt02.zst"),
                "{}",
                s.path.display()
            );
            let bytes = fs::read(&s.path).unwrap();
            assert!(bytes.starts_with(b"\x28\xb5\x2f\xfd"));
            let scanned = scan_wt02_file(&s.path, sh, &[]).unwrap();
            assert!(scanned.is_sorted);
            assert_eq!(scanned.summary.n_records, s.n_records);
            assert_eq!(scanned.summary.first_ts_ms, s.first_ts_ms);
            assert_eq!(scanned.summary.last_ts_ms, s.last_ts_ms);
            assert!(!scanned.entities.is_empty());
            total_scanned += scanned.summary.n_records;
        }
        assert_eq!(total_scanned, 72);

        // Wrong schema hash rejected loudly on scan.
        let bad = scan_wt02_file(&shards[0].path, sh ^ 1, &[]).unwrap_err();
        assert!(bad.contains("record schema_hash"), "{bad}");

        // Streaming directly into BuiltTape via finish().
        let built_dir = dir.join("built");
        let mut w2 = TapeSyncWriter::open_daily(&built_dir, &spec, SplitBounds::default()).unwrap();
        for d in 100..115i64 {
            for i in 0..4i64 {
                w2.push_event(&Ev {
                    entity: (i % 4) as u64 + 1,
                    ts: d * DAY_MS + i * 1_000,
                    kind: (i % 2) as u16,
                    x: i as f32,
                })
                .unwrap();
            }
        }
        let tape = w2.finish().unwrap();
        assert_eq!(tape.n_records(), 60);
        assert_eq!(tape.n_entities, 4);
        assert!(tape
            .train
            .iter()
            .chain(&tape.val)
            .chain(&tape.lockbox)
            .all(|p| p.to_string_lossy().ends_with(".wt02.zst")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pre_sync_integrity_catches_nan_same_ms_ref_leak_and_immature_horizon() {
        let dir = std::env::temp_dir().join(format!("watt_integrity_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // 1. Non-finite check: Inf rejected on ALL slots; NaN rejected on model-input slots,
        //    but ALLOWED on `#[watt(target)]` (`target_only: true`) masking slots!
        let mut spec = Project::<Ev>::new("toy", "Gen")
            .ref_slots(&["market"])
            .outcome("hit", "occurs(B).within(1d).at(A)")
            .spec(0)
            .unwrap();
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16).unwrap();
        let mut rec = Vec::new();
        let mask_in = target_slot_mask(&spec);
        let err_nan = check_feature_values(&[f32::NAN], &mask_in, 1000, None).unwrap_err();
        assert!(err_nan.contains("non-finite"), "{err_nan}");
        let err_inf = encode_wt02(
            sh,
            (false, 1, None, 0, 1000),
            &[f32::INFINITY],
            None,
            &[],
            &mut rec,
        )
        .unwrap_err();
        assert!(err_inf.contains("non-finite"), "{err_inf}");

        // Add a `target_only: true` slot (slot 1): NaN on slot 1 MUST PASS full sync & verify_integrity,
        // while Inf on slot 1 and NaN on input slot 0 MUST FAIL!
        let mut target_spec = spec.clone();
        target_spec
            .events
            .fields
            .push(watt_rl_sdk::schema::spec::FieldSpec {
                name: "views_24h".into(),
                ty: watt_rl_sdk::schema::spec::FieldType::Number,
                slot: 1,
                width: 1,
                variants: vec![],
                target_only: Some(true),
            });
        target_spec.events.obs_dim = 2;
        let tmask = target_slot_mask(&target_spec);
        assert_eq!(tmask, vec![false, true]);
        assert!(check_feature_values(&[1.0, f32::NAN], &tmask, 1000, None).is_ok());
        assert!(check_feature_values(&[1.0, f32::INFINITY], &tmask, 1000, None).is_err());
        assert!(check_feature_values(&[1.0, f32::NEG_INFINITY], &tmask, 1000, None).is_err());
        assert!(check_feature_values(&[f32::NAN, 0.0], &tmask, 1000, None).is_err());
        let t_dir = dir.join("target_nan_ok");
        let mut tsink = TapeSink::open(&t_dir, 100 * DAY_MS, 114 * DAY_MS + 10_000).unwrap();
        let tsh = u64::from_str_radix(&target_spec.events.schema_hash, 16).unwrap();
        for d in 100..115i64 {
            encode_wt02(
                tsh,
                (true, 0, None, 0, d * DAY_MS),
                &[1.0, f32::NAN],
                None,
                &[],
                &mut rec,
            )
            .unwrap();
            tsink.push(d * DAY_MS, &rec).unwrap();
            for i in 1..=4i64 {
                let ts = d * DAY_MS + i * 1_000;
                encode_wt02(
                    tsh,
                    (false, i as u64, None, (i % 2) as u16, ts),
                    &[i as f32, if i % 2 == 0 { f32::NAN } else { 42.0 }],
                    None,
                    &[(0u8, GLOBAL_ENTITY_ID)],
                    &mut rec,
                )
                .unwrap();
                tsink.push(ts, &rec).unwrap();
            }
        }
        let target_tape = tsink.finish(&target_spec, 0, 4).unwrap();
        target_tape
            .verify_integrity(&target_spec)
            .expect("NaN on target_only slot must pass verify_integrity");
        let _ = &mut spec;

        // 2. Clean 15-day tape with strictly-prior GLOBAL ref_slots passes integrity & reports coverage.
        let ok_dir = dir.join("ok");
        let mut sink = TapeSink::open(&ok_dir, 100 * DAY_MS, 114 * DAY_MS + 10_000).unwrap();
        for d in 100..115i64 {
            // Emit GLOBAL event 1s BEFORE entity events at that day.
            encode_wt02(
                sh,
                (true, 0, None, 0, d * DAY_MS),
                &[1.0],
                None,
                &[],
                &mut rec,
            )
            .unwrap();
            sink.push(d * DAY_MS, &rec).unwrap();
            for i in 1..=4i64 {
                let ts = d * DAY_MS + i * 1_000;
                encode_wt02(
                    sh,
                    (false, i as u64, None, (i % 2) as u16, ts),
                    &[i as f32],
                    None,
                    &[(0u8, GLOBAL_ENTITY_ID)],
                    &mut rec,
                )
                .unwrap();
                sink.push(ts, &rec).unwrap();
            }
        }
        let ok_tape = sink.finish(&spec, 0, 4).unwrap();
        let report = ok_tape.verify_integrity(&spec).unwrap();
        assert_eq!(report.ref_slots.len(), 1);
        assert_eq!(report.ref_slots[0].slot, "market");
        assert_eq!(report.ref_slots[0].populated, 60);
        assert_eq!(report.ref_slots[0].resolved, 60);
        assert!((report.ref_slots[0].coverage - 1.0).abs() < 1e-9);
        assert!((report.ref_slots[0].resolved_rate - 1.0).abs() < 1e-9);
        assert_eq!(report.head_maturity.len(), 1);
        assert!(report.head_maturity[0].val_matured > 0);
        assert!(report.head_maturity[0].lockbox_matured > 0);

        // 3. Same-ms ref_slots collision (GLOBAL at exact same ts_ms as entity referencing it) fails loud!
        let leak_dir = dir.join("leak");
        let mut lsink = TapeSink::open(&leak_dir, 100 * DAY_MS, 114 * DAY_MS + 10_000).unwrap();
        for d in 100..115i64 {
            let gts = d * DAY_MS;
            encode_wt02(sh, (true, 0, None, 0, gts), &[1.0], None, &[], &mut rec).unwrap();
            lsink.push(gts, &rec).unwrap();
            for i in 1..=4i64 {
                // Day 105 event 1 shares exact ms with GLOBAL -> leakage!
                let ts = if d == 105 && i == 1 {
                    gts
                } else {
                    gts + i * 1_000
                };
                encode_wt02(
                    sh,
                    (false, i as u64, None, (i % 2) as u16, ts),
                    &[i as f32],
                    None,
                    &[(0u8, GLOBAL_ENTITY_ID)],
                    &mut rec,
                )
                .unwrap();
                lsink.push(ts, &rec).unwrap();
            }
        }
        let leak_tape = lsink.finish(&spec, 0, 4).unwrap();
        let err_leak = leak_tape.verify_integrity(&spec).unwrap_err();
        assert!(err_leak.contains("same-ms ref_slots leakage"), "{err_leak}");

        // 4. Trailing horizon wider than lockbox span -> 0 matured lockbox labels -> fails loud!
        let long_spec = Project::<Ev>::new("toy", "Gen")
            .outcome("hit_30d", "occurs(B).within(30d).at(A)")
            .spec(0)
            .unwrap();
        let err_imm = ok_tape.verify_integrity(&long_spec).unwrap_err();
        assert!(err_imm.contains("0 matured"), "{err_imm}");

        let _ = fs::remove_dir_all(&dir);
    }
}
