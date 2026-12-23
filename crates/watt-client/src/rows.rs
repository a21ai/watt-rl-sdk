//! Spec-driven streaming JSONL row loading (with additive overlays) and bounded-memory tape sync.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::de::IgnoredAny;
use serde_json::{Map, Value};
use watt_rl_sdk::event::{DynEvent, Event};
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::schema::spec::{ProjectSpec, RowFormat};
use watt_rl_sdk::MAX_REF_SLOTS;

use crate::r2_store::map_parallel;
use crate::tape_builder::{
    check_feature_values, choose_shard_ms, encode_wt02, scan_wt02_file, sparse_refs_of,
    target_slot_mask, visit_wt02_file, AppendStats, DupeKey, ShardSummary, SplitBounds, TapeSink,
    DAY_MS, MAX_SHARD_BYTES, MAX_SHARD_RECORDS,
};
use crate::{BuiltTape, DatasetManifest, Synced, WattConfig, WattControlClient};

type RowKey = (Option<u64>, i64);
type LineFn<'a> = &'a mut dyn FnMut(u32, u64, &str) -> Result<(), String>;

const CHUNK_ROWS: usize = 150_000;
const MAX_PARTS: usize = 1024;
const SAMPLE_CAP: usize = 65_536;
const SPILL_FLUSH: usize = 16 * 1024;
const IO_BUF: usize = 256 * 1024;

#[derive(serde::Deserialize)]
struct TsProbe {
    ts_ms: i64,
    #[serde(default)]
    kind: Option<IgnoredAny>,
}

struct OverlayRow {
    kind: Option<String>,
    fields: Map<String, Value>,
    raw: Option<String>,
    src: (u32, u64),
    matched: bool,
}

#[derive(Default)]
struct OverlayMap {
    map: HashMap<RowKey, Vec<OverlayRow>>,
    order: Vec<(RowKey, usize)>,
    has_tid: bool,
}

impl OverlayMap {
    fn push(&mut self, key: RowKey, ov: OverlayRow, is_tid: bool) {
        self.has_tid |= is_tid;
        let b = self.map.entry(key).or_default();
        self.order.push((key, b.len()));
        b.push(ov);
    }

    fn merge(&mut self, key: RowKey, fmt: &RowFormat, obj: &mut Map<String, Value>) -> bool {
        let mut keys = [Some(key), None, None];
        if let (true, Some(e)) = (self.has_tid, key.0) {
            let t = u64::from(watt_rl_sdk::mind::tenant_id(e));
            keys[1] = Some((Some(t), key.1));
            if fmt.entities.iter().any(|k| k == "entity") {
                keys[2] = Some((Some(fnv1a_64(format!("entity:{t}").as_bytes())), key.1));
            }
        }
        let rk = obj.get("kind").and_then(Value::as_str).map(str::to_owned);
        let mut merged = false;
        for k in keys.into_iter().flatten() {
            for ov in self.map.get_mut(&k).into_iter().flatten() {
                if ov.kind.is_none() || ov.kind == rk {
                    for (f, v) in ov.fields.iter().filter(|(_, v)| !v.is_null()) {
                        obj.insert(f.clone(), v.clone());
                    }
                    (ov.matched, merged) = (true, true);
                }
            }
        }
        merged
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverlayStats {
    pub merged: usize,
    pub added: usize,
    pub unmatched: usize,
}

fn is_wt02_path(p: &Path) -> bool {
    p.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.ends_with(".wt02") || n.ends_with(".wt02.zst"))
}

enum InputKind {
    Jsonl,
    Wt02(Vec<PathBuf>),
}

fn collect_inputs(paths: &[PathBuf]) -> Result<InputKind, String> {
    let mut jsonl = Vec::new();
    let mut wt02 = Vec::new();
    for p in paths {
        if !p.is_dir() {
            if is_wt02_path(p) {
                wt02.push(p.clone());
            } else {
                jsonl.push(p.clone());
            }
            continue;
        }
        let err = |e: std::io::Error| format!("{}: {e}", p.display());
        let mut dir_j = Vec::new();
        let mut dir_w = Vec::new();
        for entry in fs::read_dir(p).map_err(err)? {
            let path = entry.map_err(err)?.path();
            if !path.is_file() {
                continue;
            }
            if is_wt02_path(&path) {
                dir_w.push(path);
            } else if path.extension().is_some_and(|x| x == "jsonl") {
                dir_j.push(path);
            }
        }
        dir_j.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        dir_w.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        jsonl.extend(dir_j);
        wt02.extend(dir_w);
    }
    match (jsonl.is_empty(), wt02.is_empty()) {
        (true, true) => {
            let s: Vec<_> = paths.iter().map(|p| p.display().to_string()).collect();
            Err(format!(
                "no *.jsonl or *.wt02[.zst] files in {}",
                s.join(" ")
            ))
        }
        (false, false) => {
            Err("cannot mix .jsonl and .wt02/.wt02.zst inputs in one sync; pass one format".into())
        }
        (false, true) => Ok(InputKind::Jsonl),
        (true, false) => Ok(InputKind::Wt02(wt02)),
    }
}

fn build_wt02_inputs(
    spec: &ProjectSpec,
    files: &[PathBuf],
    dir: &Path,
    bounds: SplitBounds,
    shard_ms_override: Option<i64>,
    partial_mode: bool,
) -> Result<(Vec<ShardSummary>, u64, i64), String> {
    bounds.validate()?;
    spec.validate().map_err(|e| e.to_string())?;
    let expected_sh = u64::from_str_radix(&spec.events.schema_hash, 16)
        .map_err(|e| format!("invalid schema_hash `{}`: {e}", spec.events.schema_hash))?;
    let target_mask = target_slot_mask(spec);
    let mut scanned = map_parallel(files, "scan-wt02", |p| {
        scan_wt02_file(p, expected_sh, &target_mask)
    })?;
    scanned.retain(|s| s.summary.n_records > 0);
    if scanned.is_empty() {
        return Err("no events".into());
    }
    scanned.sort_by(|a, b| {
        a.summary
            .first_ts_ms
            .cmp(&b.summary.first_ts_ms)
            .then_with(|| a.summary.last_ts_ms.cmp(&b.summary.last_ts_ms))
            .then_with(|| a.summary.path.cmp(&b.summary.path))
    });
    let mut all_entities: HashSet<u32> = HashSet::new();
    let mut total_records = 0u64;
    let mut first = i64::MAX;
    let mut last = i64::MIN;
    let mut all_sorted = true;
    let mut non_straddling = true;
    let mut all_capped = true;
    for s in &scanned {
        total_records += s.summary.n_records;
        first = first.min(s.summary.first_ts_ms);
        last = last.max(s.summary.last_ts_ms);
        all_sorted &= s.is_sorted;
        non_straddling &=
            bounds.region(s.summary.first_ts_ms) == bounds.region(s.summary.last_ts_ms);
        all_capped &= s.summary.n_records <= MAX_SHARD_RECORDS.saturating_mul(2);
        all_entities.extend(&s.entities);
    }
    let non_overlapping = scanned
        .windows(2)
        .all(|w| w[0].summary.last_ts_ms <= w[1].summary.first_ts_ms);
    let enough_for_full = partial_mode
        || bounds.val_from_ms.is_some()
        || bounds.lockbox_from_ms.is_some()
        || scanned.len() >= 3;
    let shard_ms = shard_ms_override.unwrap_or_else(|| choose_shard_ms(first, last));

    if all_sorted && non_overlapping && non_straddling && all_capped && enough_for_full {
        let summaries = scanned.into_iter().map(|s| s.summary).collect();
        return Ok((summaries, all_entities.len() as u64, shard_ms));
    }

    // General binary re-sharding path (unsorted, overlapping, straddling explicit bounds, or monolithic):
    // length-prefixed binary partition-spill -> sort each partition by (ts_ms, global) -> stream .wt02.zst.
    let mut sink = TapeSink::open_zst(dir, shard_ms, MAX_SHARD_BYTES, MAX_SHARD_RECORDS, bounds)?;
    if total_records <= CHUNK_ROWS as u64 {
        let mut meta: Vec<(i64, bool, usize, usize)> = Vec::with_capacity(total_records as usize);
        let mut raw_buf: Vec<u8> = Vec::new();
        for s in &scanned {
            visit_wt02_file(&s.summary.path, |raw, rec| {
                meta.push((rec.ts_ms, rec.is_global(), raw_buf.len(), raw.len()));
                raw_buf.extend_from_slice(raw);
                Ok(())
            })?;
        }
        meta.sort_by_key(|&(ts, g, _, _)| (ts, g));
        for (ts, _, off, len) in meta {
            sink.push(ts, &raw_buf[off..off + len])?;
        }
    } else {
        // Sample timestamps to pick balanced binary partition splitters.
        let step = (total_records as usize / SAMPLE_CAP).max(1);
        let mut sample = Vec::with_capacity(SAMPLE_CAP);
        let mut idx = 0usize;
        for s in &scanned {
            visit_wt02_file(&s.summary.path, |_, rec| {
                if idx.is_multiple_of(step) && sample.len() < SAMPLE_CAP {
                    sample.push(rec.ts_ms);
                }
                idx += 1;
                Ok(())
            })?;
        }
        sample.sort_unstable();
        let want = (total_records as usize)
            .div_ceil(CHUNK_ROWS)
            .clamp(2, MAX_PARTS);
        let mut splitters: Vec<i64> = (1..want).map(|k| sample[k * sample.len() / want]).collect();
        splitters.dedup();
        let n_parts = splitters.len() + 1;
        let tmp = dir.join(format!(".wt02_tmp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        let res = (|| -> Result<(), String> {
            let mut writers: Vec<BufWriter<File>> = (0..n_parts)
                .map(|p| {
                    let path = tmp.join(format!("p_{p}.bin"));
                    File::create(&path)
                        .map(|f| BufWriter::with_capacity(64 << 10, f))
                        .map_err(|e| format!("create {}: {e}", path.display()))
                })
                .collect::<Result<_, _>>()?;
            for s in &scanned {
                visit_wt02_file(&s.summary.path, |raw, rec| {
                    let p = splitters.partition_point(|&sp| sp <= rec.ts_ms);
                    let w = &mut writers[p];
                    let len = u32::try_from(raw.len())
                        .map_err(|_| "wt02 record > u32::MAX".to_string())?;
                    w.write_all(&rec.ts_ms.to_le_bytes())
                        .and_then(|()| w.write_all(&[u8::from(rec.is_global())]))
                        .and_then(|()| w.write_all(&len.to_le_bytes()))
                        .and_then(|()| w.write_all(raw))
                        .map_err(|e| format!("spill wt02: {e}"))
                })?;
            }
            for mut w in writers {
                w.flush().map_err(|e| format!("flush spill: {e}"))?;
            }
            for p in 0..n_parts {
                let path = tmp.join(format!("p_{p}.bin"));
                let mut rdr = BufReader::with_capacity(
                    IO_BUF,
                    File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?,
                );
                let mut meta: Vec<(i64, bool, usize, usize)> = Vec::new();
                let mut raw_buf: Vec<u8> = Vec::new();
                let mut hdr = [0u8; 13];
                loop {
                    match rdr.read_exact(&mut hdr) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                        Err(e) => return Err(format!("read {}: {e}", path.display())),
                    }
                    let ts = i64::from_le_bytes(hdr[0..8].try_into().unwrap());
                    let g = hdr[8] != 0;
                    let len = u32::from_le_bytes(hdr[9..13].try_into().unwrap()) as usize;
                    let off = raw_buf.len();
                    raw_buf.resize(off + len, 0);
                    rdr.read_exact(&mut raw_buf[off..off + len])
                        .map_err(|e| format!("read {}: {e}", path.display()))?;
                    meta.push((ts, g, off, len));
                }
                let _ = fs::remove_file(&path);
                meta.sort_by_key(|&(ts, g, _, _)| (ts, g));
                for (ts, _, off, len) in meta {
                    sink.push(ts, &raw_buf[off..off + len])?;
                }
            }
            Ok(())
        })();
        let _ = fs::remove_dir_all(&tmp);
        res?;
    }
    let (summaries, _, _, used_shard_ms) = sink.finish_shards()?;
    Ok((summaries, all_entities.len() as u64, used_shard_ms))
}

pub fn row_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for p in paths {
        if !p.is_dir() {
            out.push(p.clone());
            continue;
        }
        let err = |e: std::io::Error| format!("{}: {e}", p.display());
        let mut dir = Vec::new();
        for entry in fs::read_dir(p).map_err(err)? {
            let path = entry.map_err(err)?.path();
            if path.is_file() && path.extension().is_some_and(|x| x == "jsonl") {
                dir.push(path);
            }
        }
        dir.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        out.extend(dir);
    }
    if out.is_empty() {
        let s: Vec<_> = paths.iter().map(|p| p.display().to_string()).collect();
        return Err(format!("no *.jsonl rows in {}", s.join(" ")));
    }
    Ok(out)
}

fn loc_of(files: &[PathBuf], fi: u32, ln: u64) -> String {
    format!("{}:{ln}", files[fi as usize].display())
}

fn read_lines(
    path: &Path,
    mut on_line: impl FnMut(u64, &str) -> Result<(), String>,
) -> Result<(), String> {
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let (mut rdr, mut buf) = (
        BufReader::with_capacity(IO_BUF, File::open(path).map_err(err)?),
        String::new(),
    );
    for ln in 1u64.. {
        buf.clear();
        if rdr.read_line(&mut buf).map_err(err)? == 0 {
            break;
        }
        let t = buf.trim();
        if !t.is_empty() {
            on_line(ln, t)?;
        }
    }
    Ok(())
}

fn each_line(files: &[PathBuf], base_idx: u32, f: LineFn<'_>) -> Result<(), String> {
    for (i, file) in files.iter().enumerate() {
        let fi = base_idx + u32::try_from(i).unwrap_or(u32::MAX);
        read_lines(file, |ln, line| f(fi, ln, line))?;
    }
    Ok(())
}

fn probe_line(line: &str, loc: &str, fmt: &RowFormat) -> Result<(i64, bool), String> {
    if let Ok(p) = serde_json::from_str::<TsProbe>(line) {
        return Ok((p.ts_ms, p.kind.is_some()));
    }
    let obj = parse_json_obj(line).map_err(|e| format!("{loc}: {e}"))?;
    let key = extract_row_key(&obj, fmt).map_err(|e| format!("{loc}: {e}"))?;
    Ok((key.1, obj.get("kind").is_some_and(|v| !v.is_null())))
}

struct Spill(PathBuf, &'static str, Vec<String>);
impl Spill {
    fn new(dir: &Path, prefix: &'static str, n: usize) -> Self {
        Self(dir.to_path_buf(), prefix, vec![String::new(); n])
    }
    fn push(&mut self, p: usize, fi: u32, ln: u64, line: &str) -> Result<(), String> {
        use std::fmt::Write as _;
        let _ = writeln!(self.2[p], "{fi}:{ln}\t{line}");
        if self.2[p].len() >= SPILL_FLUSH {
            self.flush_one(p)?;
        }
        Ok(())
    }
    fn flush_one(&mut self, p: usize) -> Result<(), String> {
        if self.2[p].is_empty() {
            return Ok(());
        }
        let path = self.0.join(format!("{}_{p}.bin", self.1));
        let err = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(err)?;
        f.write_all(self.2[p].as_bytes()).map_err(err)?;
        self.2[p].clear();
        Ok(())
    }
    fn flush_all(&mut self) -> Result<(), String> {
        (0..self.2.len()).try_for_each(|p| self.flush_one(p))
    }
}

fn read_part(path: &Path, f: LineFn<'_>) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }
    read_lines(path, |_, raw| {
        let (hdr, line) = raw.split_once('\t').ok_or("corrupt spill line")?;
        let (fi, ln) = hdr.split_once(':').ok_or("corrupt spill header")?;
        f(fi.parse().unwrap_or(0), ln.parse().unwrap_or(0), line)
    })
}

struct RowFiles<'a> {
    fmt: &'a RowFormat,
    base: Vec<PathBuf>,
    ov: Vec<PathBuf>,
    all: Vec<PathBuf>,
}

fn prep_files<'a>(
    spec: &'a ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
) -> Result<RowFiles<'a>, String> {
    let fmt = spec.rows.as_ref().ok_or_else(|| {
        format!(
            "spec {} ({}/{}) declares no row format: add `.rows(&[..entity keys])` to the project file, then `watt-rl spec push`",
            spec.version_id(), spec.project, spec.model
        )
    })?;
    let base = row_files(rows)?;
    let ov = if overlays.is_empty() {
        Vec::new()
    } else {
        row_files(overlays)?
    };
    let mut all = base.clone();
    all.extend(ov.iter().cloned());
    Ok(RowFiles { fmt, base, ov, all })
}

fn ov_direct(
    base: &[PathBuf],
    ov: &[PathBuf],
    all: &[PathBuf],
    fmt: &RowFormat,
    strict: bool,
    f: LineFn<'_>,
) -> Result<(), String> {
    if strict {
        each_line(base, 0, &mut |fi, ln, l| {
            if !probe_line(l, &loc_of(all, fi, ln), fmt)?.1 {
                f(fi, ln, l)?;
            }
            Ok(())
        })
    } else {
        each_line(ov, base.len() as u32, f)
    }
}

fn merge_stream(
    spec: &ProjectSpec,
    fmt: &RowFormat,
    files: &[PathBuf],
    strict: bool,
    ov_src: impl FnOnce(LineFn<'_>) -> Result<(), String>,
    base_src: impl FnOnce(LineFn<'_>) -> Result<(), String>,
    on_ev: &mut dyn FnMut(DynEvent) -> Result<(), String>,
) -> Result<OverlayStats, String> {
    let mut ov = OverlayMap::default();
    ov_src(&mut |fi, ln, line| {
        let (k, row, is_tid) = parse_overlay_line(line, &loc_of(files, fi, ln), (fi, ln), fmt)?;
        ov.push(k, row, is_tid);
        Ok(())
    })?;
    base_src(&mut |fi, ln, line| {
        let loc = loc_of(files, fi, ln);
        let ev = if ov.map.is_empty() && !strict {
            parse_row(spec, fmt, line).map_err(|e| format!("{loc}: {e}"))?
        } else {
            let mut obj = parse_json_obj(line).map_err(|e| format!("{loc}: {e}"))?;
            if strict && !obj.contains_key("kind") {
                return Ok(());
            }
            let key = extract_row_key(&obj, fmt).map_err(|e| format!("{loc}: {e}"))?;
            let merged = ov
                .merge(key, fmt, &mut obj)
                .then(|| {
                    serde_json::to_string(&Value::Object(obj)).map_err(|e| format!("{loc}: {e}"))
                })
                .transpose()?;
            parse_row(spec, fmt, merged.as_deref().unwrap_or(line))
                .map_err(|e| format!("{loc}: {e}"))?
        };
        on_ev(ev)
    })?;
    let mut stats = OverlayStats::default();
    for &(key, idx) in &ov.order {
        let row = &ov.map[&key][idx];
        let loc = || loc_of(files, row.src.0, row.src.1);
        if row.matched {
            stats.merged += 1;
        } else if let Some(raw) = &row.raw {
            on_ev(parse_row(spec, fmt, raw).map_err(|e| format!("{}: {e}", loc()))?)?;
            stats.added += 1;
        } else if strict {
            return Err(format!("{}: missing `kind`", loc()));
        } else {
            stats.unmatched += 1;
        }
    }
    Ok(stats)
}

fn parse_overlay_line(
    line: &str,
    loc: &str,
    src: (u32, u64),
    fmt: &RowFormat,
) -> Result<(RowKey, OverlayRow, bool), String> {
    let mut obj = parse_json_obj(line).map_err(|e| format!("{loc}: {e}"))?;
    let mut key = extract_row_key(&obj, fmt).map_err(|e| format!("{loc}: {e}"))?;
    let mut is_tid = fmt.entities.iter().any(|k| k == "entity")
        && obj.get("entity").and_then(Value::as_u64).is_some();
    if let (None, Some(id)) = (key.0, obj.get("entity").and_then(Value::as_u64)) {
        obj.remove("entity");
        (key.0, is_tid) = (Some(id), true);
    }
    let kind = match obj.remove("kind") {
        None | Some(Value::Null) => None,
        Some(Value::String(k)) => Some(k),
        Some(v) => return Err(format!("{loc}: `kind` must be a kind name, got {v}")),
    };
    obj.remove("ts_ms");
    for k in &fmt.entities {
        obj.remove(k);
    }
    let raw = kind.is_some().then(|| line.into());
    Ok((
        key,
        OverlayRow {
            kind,
            fields: obj,
            raw,
            src,
            matched: false,
        },
        is_tid,
    ))
}

fn parse_json_obj(line: &str) -> Result<Map<String, Value>, String> {
    match serde_json::from_str::<Value>(line).map_err(|e| e.to_string())? {
        Value::Object(m) => Ok(m),
        _ => Err("not a JSON object".into()),
    }
}

fn extract_row_key(obj: &Map<String, Value>, fmt: &RowFormat) -> Result<RowKey, String> {
    let ts_ms = match obj.get("ts_ms") {
        Some(Value::Number(n)) => n
            .as_i64()
            .ok_or_else(|| format!("`ts_ms` must be integer milliseconds, got {n}"))?,
        Some(v) => return Err(format!("`ts_ms` must be a number, got {v}")),
        None => return Err("missing `ts_ms`".into()),
    };
    let mut entity = None;
    for key in &fmt.entities {
        let id = match obj.get(key) {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
            Some(Value::Number(n)) => Some(n.to_string()),
            Some(v) => return Err(format!("`{key}` must be a non-empty string id, got {v}")),
        };
        if let Some(id) = id {
            if entity.is_some() {
                let keys: Vec<_> = fmt.entities.iter().map(|k| format!("`{k}`")).collect();
                return Err(format!("give one of {}, not several", keys.join(", ")));
            }
            entity = Some(fnv1a_64(format!("{key}:{id}").as_bytes()));
        }
    }
    Ok((entity, ts_ms))
}

fn scan_files(
    base: &[PathBuf],
    ov: &[PathBuf],
    all: &[PathBuf],
    fmt: &RowFormat,
) -> Result<(i64, i64, usize, bool, Vec<i64>), String> {
    let (mut first, mut last, mut total, mut strict) = (i64::MAX, i64::MIN, 0usize, false);
    let (mut rng, mut sample) = (0x243f_6a88_85a3_08d3u64, Vec::with_capacity(1024));
    let mut visit = |is_base: bool, fi: u32, ln: u64, line: &str| -> Result<(), String> {
        let (ts, has_kind) = probe_line(line, &loc_of(all, fi, ln), fmt)?;
        if has_kind {
            (first, last) = (first.min(ts), last.max(ts));
        } else if is_base && ov.is_empty() {
            strict = true;
        }
        total += 1;
        if sample.len() < SAMPLE_CAP {
            sample.push(ts);
        } else {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let j = ((rng >> 16) as usize) % total;
            if j < SAMPLE_CAP {
                sample[j] = ts;
            }
        }
        Ok(())
    };
    each_line(base, 0, &mut |fi, ln, l| visit(true, fi, ln, l))?;
    each_line(ov, base.len() as u32, &mut |fi, ln, l| {
        visit(false, fi, ln, l)
    })?;
    Ok((first, last, total, strict, sample))
}

fn build_rows_chunked(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    dir: &Path,
    chunk_rows: usize,
    bounds: SplitBounds,
) -> Result<(ProjectSpec, BuiltTape, OverlayStats), String> {
    let (sink, n_dup, n_entities, stats) =
        stream_jsonl_into_sink(spec, rows, overlays, dir, chunk_rows, bounds, None, false)?;
    Ok((spec.clone(), sink.finish(spec, n_dup, n_entities)?, stats))
}

#[allow(clippy::too_many_arguments)]
fn stream_jsonl_into_sink(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    dir: &Path,
    chunk_rows: usize,
    bounds: SplitBounds,
    shard_ms_override: Option<i64>,
    zst: bool,
) -> Result<(TapeSink, u64, u64, OverlayStats), String> {
    bounds.validate()?;
    let RowFiles { fmt, base, ov, all } = prep_files(spec, rows, overlays)?;
    spec.validate().map_err(|e| e.to_string())?;
    let sh = u64::from_str_radix(&spec.events.schema_hash, 16)
        .map_err(|e| format!("invalid schema_hash `{}`: {e}", spec.events.schema_hash))?;
    let (first, last, total, strict, mut sample) = scan_files(&base, &ov, &all, fmt)?;
    if first > last && !strict {
        return Err("no events".into());
    }
    let mut sink = if let Some(sms) = shard_ms_override {
        if zst {
            TapeSink::open_zst(dir, sms, MAX_SHARD_BYTES, MAX_SHARD_RECORDS, bounds)?
        } else {
            TapeSink::open_with_bounds(dir, first.min(last), last.max(first), bounds)?
        }
    } else if zst {
        TapeSink::open_zst(
            dir,
            choose_shard_ms(first.min(last), last.max(first)),
            MAX_SHARD_BYTES,
            MAX_SHARD_RECORDS,
            bounds,
        )?
    } else {
        TapeSink::open_with_bounds(dir, first.min(last), last.max(first), bounds)?
    };
    let (mut entities, mut n_dup, mut stats) = (HashSet::new(), 0u64, OverlayStats::default());
    let obs_dim = spec.events.obs_dim as usize;
    let target_mask = target_slot_mask(spec);
    let mut run_part = |ov_src: &mut dyn FnMut(LineFn<'_>) -> Result<(), String>,
                        base_src: &mut dyn FnMut(LineFn<'_>) -> Result<(), String>|
     -> Result<(), String> {
        let (mut seen, mut dupe) = (HashSet::new(), DupeKey::with_capacity(obs_dim));
        let (mut rec, mut rec_buf, mut meta) = (Vec::new(), Vec::new(), Vec::new());
        let st = merge_stream(spec, fmt, &all, strict, ov_src, base_src, &mut |ev| {
            let entity = if ev.global { 0 } else { ev.entity() };
            let head = (ev.global, entity, ev.group(), ev.kind(), ev.ts_ms());
            let mut ref_buf = [(0u8, 0u32); MAX_REF_SLOTS];
            let ref_n = sparse_refs_of(ev.refs(), &mut ref_buf);
            let text = ev.text();
            let tb = text.map(|(s, q)| (s, q.iter().map(|b| b.to_le_bytes()[0])));
            if !seen.insert(dupe.of_with_refs(
                head,
                ev.features().iter().copied(),
                tb,
                &ref_buf[..ref_n],
            )) {
                n_dup += 1;
                return Ok(());
            }
            if !ev.global {
                entities.insert(entity);
            }
            check_feature_values(ev.features(), &target_mask, ev.ts_ms(), None)?;
            encode_wt02(sh, head, ev.features(), text, &ref_buf[..ref_n], &mut rec)?;
            meta.push((ev.ts_ms(), ev.global, rec_buf.len(), rec.len()));
            rec_buf.extend_from_slice(&rec);
            Ok(())
        })?;
        drop(seen);
        stats.merged += st.merged;
        stats.added += st.added;
        stats.unmatched += st.unmatched;
        meta.sort_by_key(|&(ts, g, _, _)| (ts, g));
        for (ts, _, off, len) in meta {
            sink.push(ts, &rec_buf[off..off + len])?;
        }
        Ok(())
    };
    if total <= chunk_rows {
        run_part(
            &mut |f| ov_direct(&base, &ov, &all, fmt, strict, f),
            &mut |f| each_line(&base, 0, f),
        )?;
    } else {
        sample.sort_unstable();
        let want = total.div_ceil(chunk_rows).clamp(2, MAX_PARTS);
        let mut splitters: Vec<i64> = (1..want).map(|k| sample[k * sample.len() / want]).collect();
        splitters.dedup();
        let n_parts = splitters.len() + 1;
        let tmp = dir.join(format!(".sync_tmp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        let part_of = |ts: i64| splitters.partition_point(|&s| s <= ts);
        let res = (|| -> Result<(), String> {
            if !ov.is_empty() {
                let mut sp = Spill::new(&tmp, "o", n_parts);
                each_line(&ov, base.len() as u32, &mut |fi, ln, l| {
                    sp.push(
                        part_of(probe_line(l, &loc_of(&all, fi, ln), fmt)?.0),
                        fi,
                        ln,
                        l,
                    )
                })?;
                sp.flush_all()?;
            }
            let (mut base_sp, mut ov_sp) = (
                Spill::new(&tmp, "b", n_parts),
                strict.then(|| Spill::new(&tmp, "o", n_parts)),
            );
            each_line(&base, 0, &mut |fi, ln, l| {
                let (ts, has_kind) = probe_line(l, &loc_of(&all, fi, ln), fmt)?;
                let sp = ov_sp.as_mut().filter(|_| !has_kind).unwrap_or(&mut base_sp);
                sp.push(part_of(ts), fi, ln, l)
            })?;
            if let Some(mut sp) = ov_sp {
                sp.flush_all()?;
            }
            base_sp.flush_all()?;
            drop(base_sp);
            for p in 0..n_parts {
                let (op, bp) = (
                    tmp.join(format!("o_{p}.bin")),
                    tmp.join(format!("b_{p}.bin")),
                );
                run_part(&mut |f| read_part(&op, f), &mut |f| read_part(&bp, f))?;
                let _ = (fs::remove_file(&op), fs::remove_file(&bp));
            }
            Ok(())
        })();
        let _ = fs::remove_dir_all(&tmp);
        res?;
    }
    if entities.is_empty() {
        return Err("no events".into());
    }
    Ok((sink, n_dup, entities.len() as u64, stats))
}

pub fn load_rows(
    spec: &ProjectSpec,
    paths: &[PathBuf],
) -> Result<(Vec<DynEvent>, Vec<DynEvent>), String> {
    load_rows_with_overlays(spec, paths, &[]).map(|(e, g, _)| (e, g))
}

pub fn load_rows_with_overlays(
    spec: &ProjectSpec,
    paths: &[PathBuf],
    overlays: &[PathBuf],
) -> Result<(Vec<DynEvent>, Vec<DynEvent>, OverlayStats), String> {
    let RowFiles { fmt, base, ov, all } = prep_files(spec, paths, overlays)?;
    let (_, _, _, strict, _) = scan_files(&base, &ov, &all, fmt)?;
    let (mut events, mut global) = (Vec::new(), Vec::new());
    let stats = merge_stream(
        spec,
        fmt,
        &all,
        strict,
        |f| ov_direct(&base, &ov, &all, fmt, strict, f),
        |f| each_line(&base, 0, f),
        &mut |ev| {
            if ev.global {
                global.push(ev);
            } else {
                events.push(ev);
            }
            Ok(())
        },
    )?;
    Ok((events, global, stats))
}

pub fn parse_row(spec: &ProjectSpec, fmt: &RowFormat, line: &str) -> Result<DynEvent, String> {
    watt_rl_sdk::event::parse_row(&spec.events, fmt, line)
}

pub fn build_rows_local(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    dir: &Path,
) -> Result<(ProjectSpec, BuiltTape), String> {
    build_rows_local_with_overlays(spec, rows, &[], dir).map(|(s, t, _)| (s, t))
}

pub fn build_rows_local_with_overlays(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    dir: &Path,
) -> Result<(ProjectSpec, BuiltTape, OverlayStats), String> {
    build_rows_local_with_bounds(spec, rows, overlays, dir, SplitBounds::default())
}

pub fn build_rows_local_with_bounds(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    dir: &Path,
    bounds: SplitBounds,
) -> Result<(ProjectSpec, BuiltTape, OverlayStats), String> {
    match collect_inputs(rows)? {
        InputKind::Jsonl => build_rows_chunked(spec, rows, overlays, dir, CHUNK_ROWS, bounds),
        InputKind::Wt02(wt02_files) => {
            if !overlays.is_empty() {
                return Err(
                    "--overlay is only supported for JSONL inputs, not .wt02 shards".into(),
                );
            }
            let (shards, n_entities, shard_ms) =
                build_wt02_inputs(spec, &wt02_files, dir, bounds, None, false)?;
            let tape = BuiltTape::assemble_from_shards(
                spec, dir, shards, None, bounds, shard_ms, 0, n_entities,
            )?;
            Ok((spec.clone(), tape, OverlayStats::default()))
        }
    }
}

pub fn sync_rows(spec: &ProjectSpec, rows: &[PathBuf]) -> Result<Synced, String> {
    sync_rows_with_overlays(spec, rows, &[]).map(|(s, _)| s)
}

pub fn sync_rows_with_overlays(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
) -> Result<(Synced, OverlayStats), String> {
    sync_rows_with_bounds(spec, rows, overlays, SplitBounds::default())
}

pub fn sync_rows_with_bounds(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    bounds: SplitBounds,
) -> Result<(Synced, OverlayStats), String> {
    let dir = crate::project::tape_dir(&spec.project, &spec.model);
    let (spec, tape, stats) = build_rows_local_with_bounds(spec, rows, overlays, &dir, bounds)?;
    Ok((crate::project::publish_tape(spec, tape)?, stats))
}

pub fn sync_rows_with_options(
    spec: &ProjectSpec,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    bounds: SplitBounds,
    append: bool,
) -> Result<(Synced, OverlayStats, AppendStats), String> {
    if !append {
        let (s, ov) = sync_rows_with_bounds(spec, rows, overlays, bounds)?;
        return Ok((s, ov, AppendStats::default()));
    }
    bounds.validate()?;
    let (transport, control) = crate::project::open_transport_and_control()?;
    let r2_name = format!("{}-{}", spec.project, spec.model).to_ascii_lowercase();
    let prev_bytes = transport
        .get_object(&r2_name, "manifest.json", false)?
        .ok_or_else(|| {
            format!("--append requires an existing dataset manifest at r2://{r2_name}/manifest.json; run a full sync first")
        })?;
    let prev_manifest: DatasetManifest = serde_json::from_slice(&prev_bytes)
        .map_err(|e| format!("parse existing manifest.json: {e}"))?;
    let eff_bounds = SplitBounds {
        val_from_ms: bounds.val_from_ms.or(prev_manifest.val_from_ms),
        lockbox_from_ms: bounds.lockbox_from_ms.or(prev_manifest.lockbox_from_ms),
    };
    eff_bounds.validate()?;
    let shard_ms = prev_manifest.shard_ms.unwrap_or(DAY_MS);
    let dir = crate::project::tape_dir(&spec.project, &spec.model).join("append");
    let (new_shards, new_entities, ov_stats) = match collect_inputs(rows)? {
        InputKind::Jsonl => {
            let (sink, _, n_ent, stats) = stream_jsonl_into_sink(
                spec,
                rows,
                overlays,
                &dir,
                CHUNK_ROWS,
                eff_bounds,
                Some(shard_ms),
                true,
            )?;
            let (shards, _, _, _) = sink.finish_shards()?;
            (shards, n_ent, stats)
        }
        InputKind::Wt02(wt02_files) => {
            if !overlays.is_empty() {
                return Err(
                    "--overlay is only supported for JSONL inputs, not .wt02 shards".into(),
                );
            }
            let (shards, n_ent, _) =
                build_wt02_inputs(spec, &wt02_files, &dir, eff_bounds, Some(shard_ms), true)?;
            (shards, n_ent, OverlayStats::default())
        }
    };
    let (synced, app_stats) = crate::project::publish_append_tape(
        &transport,
        &control,
        spec.clone(),
        &prev_manifest,
        new_shards,
        new_entities,
        bounds,
    )?;
    Ok((synced, ov_stats, app_stats))
}

pub fn sync_rows_with_stored_spec(
    project: &str,
    model: &str,
    rows: &[PathBuf],
) -> Result<Synced, String> {
    sync_rows_with_stored_spec_overlays(project, model, rows, &[]).map(|(s, _)| s)
}

pub fn sync_rows_with_stored_spec_overlays(
    project: &str,
    model: &str,
    rows: &[PathBuf],
    overlays: &[PathBuf],
) -> Result<(Synced, OverlayStats), String> {
    sync_rows_with_stored_spec_bounds(project, model, rows, overlays, SplitBounds::default())
}

pub fn sync_rows_with_stored_spec_bounds(
    project: &str,
    model: &str,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    bounds: SplitBounds,
) -> Result<(Synced, OverlayStats), String> {
    sync_rows_with_stored_spec_options(project, model, rows, overlays, bounds, false)
        .map(|(s, ov, _)| (s, ov))
}

pub fn sync_rows_with_stored_spec_options(
    project: &str,
    model: &str,
    rows: &[PathBuf],
    overlays: &[PathBuf],
    bounds: SplitBounds,
    append: bool,
) -> Result<(Synced, OverlayStats, AppendStats), String> {
    bounds.validate()?;
    let cfg = WattConfig::from_env(Some("watt-rl"))?;
    let spec = WattControlClient::new(&cfg)
        .fetch_spec(project, model)?
        .ok_or_else(|| {
            format!("Watt stores no spec for {project}/{model}: `watt-rl spec push` one")
        })?;
    if spec.project != project || spec.model != model {
        return Err(format!(
            "stored spec is {}/{}, asked for {project}/{model}",
            spec.project, spec.model
        ));
    }
    sync_rows_with_options(&spec, rows, overlays, bounds, append)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Project;
    use watt_rl_sdk::event::{Event, FieldDesc};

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

    fn test_spec() -> ProjectSpec {
        Project::<Ev>::new("toy", "Gen")
            .rows(&["user"])
            .outcome("hit", "occurs(B).within(1d).at(A)")
            .spec(0)
            .unwrap()
    }

    fn read_wt02(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut out: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "wt02"))
            .map(|p| {
                (
                    p.file_name().unwrap().to_string_lossy().into(),
                    fs::read(&p).unwrap(),
                )
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    fn partitioned_streaming_matches_single_pass_byte_for_byte() {
        let spec = test_spec();
        let dir = std::env::temp_dir().join(format!("watt_stream_parity_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let base = dir.join("base.jsonl");
        let ov = dir.join("ov.jsonl");
        let day = 86_400_000i64;
        let mut blines = Vec::new();
        let mut olines = Vec::new();
        blines.push(r#"{"kind":"A","ts_ms":1000,"user":"u0","x":0.5}"#.to_string());
        for d in (100..116i64).rev() {
            for u in 0..8i64 {
                let ts = d * day + u * 1_000;
                let k = if u % 2 == 0 { "A" } else { "B" };
                let row = format!(r#"{{"kind":"{k}","ts_ms":{ts},"user":"u{u}","x":{u}.0}}"#);
                blines.push(row.clone());
                if u == 0 {
                    blines.push(row);
                    blines.push(format!(r#"{{"kind":"A","ts_ms":{ts},"x":9.0}}"#));
                }
                if u % 3 == 0 {
                    olines.push(format!(
                        r#"{{"ts_ms":{ts},"user":"u{u}","x":{}.5}}"#,
                        u + 10
                    ));
                }
                if u == 7 {
                    olines.push(format!(
                        r#"{{"kind":"B","ts_ms":{},"user":"u{u}","x":42.0}}"#,
                        ts + 500
                    ));
                }
            }
        }
        olines.push(r#"{"ts_ms":999999999999,"user":"ghost","x":1.0}"#.to_string());
        let tid0 = u64::from(watt_rl_sdk::mind::tenant_id(fnv1a_64(b"user:u0")));
        olines.push(format!(r#"{{"ts_ms":1000,"entity":{tid0},"x":77.0}}"#));

        fs::write(&base, format!("{}\n", blines.join("\n"))).unwrap();
        fs::write(&ov, format!("{}\n", olines.join("\n"))).unwrap();

        let (d_single, d_part, d_mem) = (dir.join("single"), dir.join("part"), dir.join("mem"));
        let (_, t_single, s_single) = build_rows_chunked(
            &spec,
            std::slice::from_ref(&base),
            std::slice::from_ref(&ov),
            &d_single,
            10_000,
            SplitBounds::default(),
        )
        .unwrap();
        let (_, t_part, s_part) = build_rows_chunked(
            &spec,
            std::slice::from_ref(&base),
            std::slice::from_ref(&ov),
            &d_part,
            25,
            SplitBounds::default(),
        )
        .unwrap();
        let (evs, globals, s_mem) = load_rows_with_overlays(
            &spec,
            std::slice::from_ref(&base),
            std::slice::from_ref(&ov),
        )
        .unwrap();
        let (_, t_mem) = Project::from_spec(spec.clone())
            .events(&evs)
            .global(&globals)
            .build_local(&d_mem)
            .unwrap();

        assert_eq!(s_part, s_single);
        assert_eq!(s_part, s_mem);
        assert_eq!(s_part.unmatched, 1);
        assert_eq!(s_part.added, 16);
        assert_eq!(t_part.n_train, t_single.n_train);
        assert_eq!(t_part.n_train, t_mem.n_train);
        assert_eq!(t_part.n_val, t_mem.n_val);
        assert_eq!(t_part.n_lockbox, t_mem.n_lockbox);
        assert_eq!(t_part.n_duplicates, t_mem.n_duplicates);
        assert_eq!(t_part.n_entities, t_mem.n_entities);
        assert_eq!(read_wt02(&d_part), read_wt02(&d_single));
        assert_eq!(read_wt02(&d_part), read_wt02(&d_mem));
        assert!(!d_part
            .join(format!(".sync_tmp_{}", std::process::id()))
            .exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn partitioned_strict_inline_overlays_match_and_reject_unmatched() {
        let spec = test_spec();
        let dir = std::env::temp_dir().join(format!("watt_stream_strict_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let base = dir.join("base.jsonl");
        let inline = dir.join("inline_ov.jsonl");
        let day = 86_400_000i64;
        let (mut bl, mut il) = (Vec::new(), Vec::new());
        for d in 100..115i64 {
            let ts = d * day + 1_000;
            bl.push(format!(
                r#"{{"kind":"A","ts_ms":{ts},"user":"u0","x":1.0}}"#
            ));
            il.push(format!(r#"{{"ts_ms":{ts},"user":"u0","x":9.0}}"#));
        }
        fs::write(&base, format!("{}\n", bl.join("\n"))).unwrap();
        fs::write(&inline, format!("{}\n", il.join("\n"))).unwrap();
        let files = [base.clone(), inline.clone()];
        let (d1, d2) = (dir.join("single"), dir.join("part"));
        let (_, t1, s1) =
            build_rows_chunked(&spec, &files, &[], &d1, 10_000, SplitBounds::default()).unwrap();
        let (_, t2, s2) =
            build_rows_chunked(&spec, &files, &[], &d2, 6, SplitBounds::default()).unwrap();
        assert_eq!(
            (s1, t1.n_train, t1.n_val, t1.n_lockbox),
            (s2, t2.n_train, t2.n_val, t2.n_lockbox)
        );
        assert_eq!(s2.merged, 15);
        assert_eq!(read_wt02(&d1), read_wt02(&d2));

        // Unmatched kind-less inline row must fail with file:line even when partitioned.
        il.push(r#"{"ts_ms":123456789,"user":"ghost","x":2.0}"#.into());
        fs::write(&inline, format!("{}\n", il.join("\n"))).unwrap();
        let err = build_rows_chunked(
            &spec,
            &files,
            &[],
            &dir.join("bad"),
            6,
            SplitBounds::default(),
        )
        .unwrap_err();
        assert!(err.contains("inline_ov.jsonl:16: missing `kind`"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wt02_inputs_fast_path_and_unsorted_reshard_match_jsonl() {
        let spec = test_spec();
        let sh = u64::from_str_radix(&spec.events.schema_hash, 16).unwrap();
        let dir = std::env::temp_dir().join(format!("watt_wt02_sync_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let day = 86_400_000i64;

        let jsonl_path = dir.join("rows.jsonl");
        let zst_dir = dir.join("zst_in");
        let unsorted_path = dir.join("unsorted.wt02");
        let mut lines = String::new();
        let mut writer = crate::tape_builder::TapeSyncWriter::open_daily(
            &zst_dir,
            &spec,
            SplitBounds::default(),
        )
        .unwrap();
        let mut raw_records = Vec::new();
        let mut rec_buf = Vec::new();
        for d in 100..115i64 {
            for u in 0..4i64 {
                let ts = d * day + u * 1_000;
                let k = if u % 2 == 0 { "A" } else { "B" };
                let u_name = format!("u{u}");
                let ent = fnv1a_64(format!("user:{u_name}").as_bytes());
                lines.push_str(&format!(
                    r#"{{"kind":"{k}","ts_ms":{ts},"user":"{u_name}","x":{u}.0}}"#
                ));
                lines.push('\n');
                let x_enc = (u as f32).ln_1p();
                let ev = Ev {
                    entity: ent,
                    ts,
                    kind: (u % 2) as u16,
                    x: x_enc,
                };
                writer.push_event(&ev).unwrap();
                crate::tape_builder::encode_wt02(
                    sh,
                    (false, ent, None, (u % 2) as u16, ts),
                    &[x_enc],
                    None,
                    &[],
                    &mut rec_buf,
                )
                .unwrap();
                raw_records.push(rec_buf.clone());
            }
        }
        fs::write(&jsonl_path, &lines).unwrap();
        writer.finish_shards().unwrap();

        // Write unsorted monolithic .wt02 (reverse chronological order).
        raw_records.reverse();
        let mut mono = Vec::new();
        {
            let mut sw = watt_rl_sdk::tape::Wt02ShardWriter::with_header(&mut mono, true).unwrap();
            for r in &raw_records {
                sw.write_raw_record(r).unwrap();
            }
            sw.flush().unwrap();
        }
        fs::write(&unsorted_path, &mono).unwrap();

        let decode_all = |tape: &BuiltTape| -> Vec<Vec<u8>> {
            let mut out = Vec::new();
            for p in tape.train.iter().chain(&tape.val).chain(&tape.lockbox) {
                crate::tape_builder::visit_wt02_file(p, |raw, _rec| {
                    out.push(raw.to_vec());
                    Ok(())
                })
                .unwrap();
            }
            out
        };

        let (_, t_jsonl, _) = build_rows_local_with_bounds(
            &spec,
            std::slice::from_ref(&jsonl_path),
            &[],
            &dir.join("out_jsonl"),
            SplitBounds::default(),
        )
        .unwrap();
        let (_, t_fast, _) = build_rows_local_with_bounds(
            &spec,
            std::slice::from_ref(&zst_dir),
            &[],
            &dir.join("out_fast"),
            SplitBounds::default(),
        )
        .unwrap();
        let (_, t_reshard, _) = build_rows_local_with_bounds(
            &spec,
            std::slice::from_ref(&unsorted_path),
            &[],
            &dir.join("out_reshard"),
            SplitBounds::default(),
        )
        .unwrap();

        for (label, t) in [("fast", &t_fast), ("reshard", &t_reshard)] {
            assert_eq!(
                (t.n_train, t.n_val, t.n_lockbox, t.val_from_ms, t.n_entities),
                (
                    t_jsonl.n_train,
                    t_jsonl.n_val,
                    t_jsonl.n_lockbox,
                    t_jsonl.val_from_ms,
                    t_jsonl.n_entities,
                ),
                "{label} mismatch"
            );
            assert_eq!(decode_all(t), decode_all(&t_jsonl), "{label} records");
        }

        // Fast-path reuses pre-sharded .wt02.zst inputs without re-writing them.
        assert!(t_fast
            .train
            .iter()
            .all(|p| p.starts_with(&zst_dir) && p.to_string_lossy().ends_with(".wt02.zst")));

        // Mixing .jsonl and .wt02 fails loudly.
        let mixed_err = build_rows_local_with_bounds(
            &spec,
            &[jsonl_path.clone(), unsorted_path.clone()],
            &[],
            &dir.join("out_mix"),
            SplitBounds::default(),
        )
        .unwrap_err();
        assert!(mixed_err.contains("cannot mix"), "{mixed_err}");

        // --overlay on .wt02 fails loudly.
        let ov_err = build_rows_local_with_bounds(
            &spec,
            std::slice::from_ref(&zst_dir),
            std::slice::from_ref(&jsonl_path),
            &dir.join("out_ov"),
            SplitBounds::default(),
        )
        .unwrap_err();
        assert!(ov_err.contains("--overlay is only supported"), "{ov_err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn streaming_scale_1m_plus_1m_bounded_rss() {
        let spec = test_spec();
        let dir = std::env::temp_dir().join(format!("watt_stream_1m_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (base, ov) = (dir.join("base.jsonl"), dir.join("ov.jsonl"));
        {
            let mut bf = std::io::BufWriter::with_capacity(IO_BUF, File::create(&base).unwrap());
            let mut of = std::io::BufWriter::with_capacity(IO_BUF, File::create(&ov).unwrap());
            let day = 86_400_000i64;
            for i in 0..1_000_000i64 {
                let d = i % 20;
                let u = i % 1000;
                let ts = (100 + d) * day + (i / 20) * 1000;
                let k = if i % 2 == 0 { "A" } else { "B" };
                writeln!(
                    bf,
                    r#"{{"kind":"{k}","ts_ms":{ts},"user":"u{u}","x":{}.0}}"#,
                    i % 100
                )
                .unwrap();
                writeln!(of, r#"{{"ts_ms":{ts},"user":"u{u}","x":{}.5}}"#, i % 100).unwrap();
            }
        }
        let t0 = std::time::Instant::now();
        let (_, tape, stats) = build_rows_local_with_overlays(
            &spec,
            std::slice::from_ref(&base),
            std::slice::from_ref(&ov),
            &dir.join("tape"),
        )
        .unwrap();
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "1M+1M rows -> {} records in {dt:.2}s ({:.0} total lines/s), merged={}",
            tape.n_records(),
            2_000_000.0 / dt,
            stats.merged
        );
        assert_eq!(tape.n_records(), 1_000_000);
        assert_eq!(stats.merged, 1_000_000);
        let _ = fs::remove_dir_all(&dir);
    }
}
