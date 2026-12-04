//! Canonical streaming `WT02` shard packer (`pack_wt02_zst_shards`, `v0.9.2`).
//!
//! Packs any directory of daily/raw `.wt02` (or `.wt02.zst`) `WTS1`-framed files into
//! `1..=num_shards` chronologically ordered, zstd-compressed `.wt02.zst` shards with
//! constant memory (`std::io::copy` streaming) and collision-free atomic temp renames.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};
use watt_rl_sdk::{
    CausalBaseline, RecordKind, RollingCausalResidualizer, SplitKind, TapeRecordBuilder,
    TapeRecordRef, TapeSplit, Wt02ShardWriter, WT02_SHARD_HEADER_BYTES, WT02_SHARD_MAGIC,
};

const MS_PER_DAY: i64 = 86_400_000;

/// Lossless owned `WT02` row handed to [`Wt02BuildOptions::row_transform`] (`v0.9.6`).
///
/// Unlike `TapeRecord`, it round-trips every optional tail (`schema_hash`, `int8` embedding,
/// logged logits, `decision_seq`, continuous targets), so delayed-reward joins keep working
/// after a transform.
#[derive(Debug, Clone, PartialEq)]
pub struct Wt02Row {
    pub kind: RecordKind,
    pub flags: u16,
    pub ts_ms: i64,
    pub tenant_id: u32,
    pub stream_id: u16,
    pub schema_hash: u64,
    pub features: Vec<f32>,
    pub emb_i8: Option<(f32, Vec<i8>)>,
    pub actions: Vec<i32>,
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub decision_seq: Option<u64>,
    pub cont_targets: Vec<f32>,
    pub reward: f32,
}

impl Wt02Row {
    /// Decode an owned row from raw `WT02` bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let v = TapeRecordRef::decode(bytes).map_err(|e| format!("decode WT02 record: {e}"))?;
        let mut features = vec![0.0f32; v.num_features()];
        v.copy_features_into(&mut features);
        let mut actions = vec![0i32; v.num_actions()];
        v.copy_actions_into(&mut actions);
        let hidden = v
            .hidden_raw_le()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let mut logits = vec![0.0f32; v.num_logits()];
        v.copy_logits_into(&mut logits);
        let mut cont_targets = vec![0.0f32; v.num_cont_targets()];
        v.copy_cont_targets_into(&mut cont_targets);
        let emb_i8 = v
            .emb_i8_raw()
            .map(|(scale, q)| (scale, q.iter().map(|&b| b as i8).collect()));
        Ok(Self {
            kind: v.kind,
            flags: v.flags,
            ts_ms: v.ts_ms,
            tenant_id: v.tenant_id,
            stream_id: v.stream_id,
            schema_hash: v.schema_hash(),
            features,
            emb_i8,
            actions,
            hidden,
            logits,
            decision_seq: v.decision_seq(),
            cont_targets,
            reward: v.reward,
        })
    }

    /// UTC day index (`ts_ms / 86_400_000`, floor).
    #[inline]
    #[must_use]
    pub const fn day(&self) -> i64 {
        self.ts_ms.div_euclid(MS_PER_DAY)
    }

    /// Encode back into `buf` (replacing its contents).
    pub fn encode_into(&self, buf: &mut Vec<u8>) -> Result<(), String> {
        let mut b = TapeRecordBuilder::new(self.kind, self.ts_ms)
            .flags(self.flags)
            .tenant(self.tenant_id)
            .stream(self.stream_id)
            .schema_hash(self.schema_hash)
            .features(&self.features)
            .actions(&self.actions)
            .hidden(&self.hidden)
            .logits(&self.logits)
            .cont_targets(&self.cont_targets)
            .reward(self.reward);
        if let Some((scale, ref q)) = self.emb_i8 {
            b = b.emb_i8(scale, q);
        }
        if let Some(seq) = self.decision_seq {
            b = b.decision_seq(seq);
        }
        b.encode_into(buf)
            .map_err(|e| format!("encode WT02 record: {e}"))
    }
}

/// Context passed to [`Wt02BuildOptions::row_transform`] (`v0.9.6`).
#[derive(Debug, Clone, Copy)]
pub struct RowContext<'a> {
    /// UTC day index of the row (`ts_ms / 86_400_000`).
    pub day: i64,
    /// Input file the row came from.
    pub source: &'a Path,
    /// 0-based chronological index of the row across all inputs (before drops).
    pub index: usize,
}

/// What [`Wt02BuildOptions::row_transform`] wants done with a row (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowAction {
    /// Keep the (possibly modified) row.
    Keep,
    /// Drop the row from every split.
    Drop,
}

/// `(obs_dim, [(capability, target)], config)` for [`Wt02BuildOptions::leakage_guard`].
pub type LeakageGuard = (
    usize,
    Vec<(String, watt_rl_sdk::TargetRef)>,
    watt_rl_sdk::LeakageConfig,
);

type RowTransform<'f> = Box<dyn FnMut(&mut Wt02Row, &RowContext<'_>) -> RowAction + 'f>;

/// Extra options for [`Wt02DatasetBuilder::build_with_options`] (`v0.9.6`).
#[derive(Default)]
pub struct Wt02BuildOptions<'f> {
    /// Seal the last `N` UTC days (relative to the newest row) as the lockbox instead of the
    /// fraction left over by `train_frac + val_frac`. Train/val then split the remaining rows in
    /// the `train_frac : val_frac` ratio.
    pub lockbox_last_days: Option<u32>,
    /// Per-row transform (e.g. PII scrub) applied before residualization and splitting. Use
    /// [`RowContext::day`] for per-day logic.
    pub row_transform: Option<RowTransform<'f>>,
    /// Baseline used by the causal residualizer when
    /// [`Wt02DatasetBuilder::with_causal_residual_window`] is set (default rolling mean).
    pub residual_baseline: CausalBaseline,
    /// Leakage guard over the train+val rows: `(obs_dim, [(capability, target)], config)`.
    /// The build fails loudly on any finding (`v0.9.6`).
    pub leakage_guard: Option<LeakageGuard>,
}

impl<'f> Wt02BuildOptions<'f> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_lockbox_last_days(mut self, days: u32) -> Self {
        self.lockbox_last_days = Some(days.max(1));
        self
    }

    #[must_use]
    pub fn with_row_transform<F>(mut self, f: F) -> Self
    where
        F: FnMut(&mut Wt02Row, &RowContext<'_>) -> RowAction + 'f,
    {
        self.row_transform = Some(Box::new(f));
        self
    }

    /// Fail the build if any capability's target is a (near-)exact function of one same-row
    /// feature (`v0.9.6`, see [`watt_rl_sdk::scan_tape_targets`]).
    #[must_use]
    pub fn with_leakage_guard(
        mut self,
        obs_dim: usize,
        targets: Vec<(String, watt_rl_sdk::TargetRef)>,
        cfg: watt_rl_sdk::LeakageConfig,
    ) -> Self {
        self.leakage_guard = Some((obs_dim, targets, cfg));
        self
    }

    #[must_use]
    pub fn with_residual_baseline(mut self, baseline: CausalBaseline) -> Self {
        self.residual_baseline = baseline;
        self
    }
}

impl std::fmt::Debug for Wt02BuildOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Wt02BuildOptions")
            .field("lockbox_last_days", &self.lockbox_last_days)
            .field("row_transform", &self.row_transform.is_some())
            .field("residual_baseline", &self.residual_baseline)
            .field("leakage_guard", &self.leakage_guard.is_some())
            .finish()
    }
}

/// Default zstd compression level for [`pack_wt02_zst_shards`] (fast, ~3–5× ratio on `f32` tapes).
pub const DEFAULT_WT02_ZSTD_LEVEL: i32 = 3;

static PACK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Metadata for one packed `.wt02.zst` output shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedWt02Shard {
    pub path: PathBuf,
    pub input_files: usize,
    pub uncompressed_bytes: u64,
    pub compressed_bytes: u64,
}

/// Summary report returned by [`pack_wt02_zst_shards`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Wt02PackReport {
    pub shards: Vec<PackedWt02Shard>,
    pub input_files: usize,
    pub total_input_bytes: u64,
    pub total_output_bytes: u64,
}

/// Pack all `.wt02` / `.wt02.zst` files in `in_dir` into `1..=num_shards` zstd-compressed
/// `WTS1`-framed `.wt02.zst` shards in `out_dir` (default zstd level [`DEFAULT_WT02_ZSTD_LEVEL`]).
///
/// - Preserves strict lexicographic (chronological `YYYYMMDD.wt02`) ordering across shards.
/// - Balances contiguous chronological groups by input file byte size.
/// - Validates and strips duplicate 12-byte `WTS1` headers so every output shard is a single
///   valid `WTS1` stream readable by `watt-train` and `Wt02ShardReader`.
/// - Writes atomically via collision-free `pid + seq` temp files.
pub fn pack_wt02_zst_shards(
    in_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    num_shards: usize,
) -> Result<Wt02PackReport, String> {
    pack_wt02_zst_shards_with_level(in_dir, out_dir, num_shards, DEFAULT_WT02_ZSTD_LEVEL)
}

/// Same as [`pack_wt02_zst_shards`] with an explicit zstd compression level (`1..=22`).
pub fn pack_wt02_zst_shards_with_level(
    in_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    num_shards: usize,
    zstd_level: i32,
) -> Result<Wt02PackReport, String> {
    if num_shards == 0 {
        return Err("pack_wt02_zst_shards: num_shards must be >= 1".to_string());
    }
    let in_dir = in_dir.as_ref();
    let out_dir = out_dir.as_ref();

    let mut inputs: Vec<(String, PathBuf, u64, bool)> = Vec::new();
    let rd = fs::read_dir(in_dir).map_err(|e| format!("read_dir {}: {e}", in_dir.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("read_dir entry {}: {e}", in_dir.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') || name.contains(".tmp.") || name.ends_with(".part") {
            continue;
        }
        let is_zst = if name.ends_with(".wt02.zst") {
            true
        } else if name.ends_with(".wt02") {
            false
        } else {
            continue;
        };
        let len = entry
            .metadata()
            .map_err(|e| format!("metadata {}: {e}", path.display()))?
            .len();
        if len == 0 {
            continue;
        }
        inputs.push((name.to_string(), path, len, is_zst));
    }

    if inputs.is_empty() {
        return Ok(Wt02PackReport::default());
    }
    // Lexicographic filename order preserves chronological YYYYMMDD.wt02 sequences.
    inputs.sort_by(|a, b| a.0.cmp(&b.0));

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", out_dir.display()))?;

    let effective_shards = num_shards.min(inputs.len());
    let total_input_bytes: u64 = inputs.iter().map(|x| x.2).sum();
    let groups = partition_chronological(&inputs, effective_shards);

    let mut report = Wt02PackReport {
        shards: Vec::with_capacity(groups.len()),
        input_files: inputs.len(),
        total_input_bytes,
        total_output_bytes: 0,
    };

    for (shard_idx, group) in groups.into_iter().enumerate() {
        let final_path = out_dir.join(format!("shard_{shard_idx:03}.wt02.zst"));
        let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = out_dir.join(format!(
            ".shard_{shard_idx:03}.wt02.zst.tmp.{}.{}",
            std::process::id(),
            seq
        ));

        let pack_res = (|| -> Result<u64, String> {
            let out_file = File::create(&tmp_path)
                .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
            let bw = BufWriter::with_capacity(128 * 1024, out_file);
            let mut enc = zstd::stream::write::Encoder::new(bw, zstd_level)
                .map_err(|e| format!("zstd encoder init: {e}"))?;

            // Emit one canonical 12-byte WTS1 header for the packed shard.
            let mut hdr = [0u8; WT02_SHARD_HEADER_BYTES];
            hdr[0..4].copy_from_slice(&WT02_SHARD_MAGIC);
            hdr[4..6].copy_from_slice(&1u16.to_le_bytes());
            enc.write_all(&hdr)
                .map_err(|e| format!("write WTS1 header: {e}"))?;
            let mut uncompressed_bytes = WT02_SHARD_HEADER_BYTES as u64;

            for (_, path, _, is_zst) in group {
                let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
                let br = BufReader::with_capacity(128 * 1024, f);
                if *is_zst {
                    let mut dec = zstd::stream::read::Decoder::new(br)
                        .map_err(|e| format!("zstd decoder {}: {e}", path.display()))?;
                    uncompressed_bytes += copy_wts1_body(&mut dec, &mut enc, path)?;
                } else {
                    let mut br = br;
                    uncompressed_bytes += copy_wts1_body(&mut br, &mut enc, path)?;
                }
            }

            let mut bw = enc
                .finish()
                .map_err(|e| format!("zstd finish {}: {e}", tmp_path.display()))?;
            bw.flush()
                .map_err(|e| format!("flush {}: {e}", tmp_path.display()))?;
            Ok(uncompressed_bytes)
        })();

        let uncompressed_bytes = match pack_res {
            Ok(n) => n,
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
        };

        let compressed_bytes = fs::metadata(&tmp_path)
            .map_err(|e| format!("metadata {}: {e}", tmp_path.display()))?
            .len();
        fs::rename(&tmp_path, &final_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!(
                "rename {} -> {}: {e}",
                tmp_path.display(),
                final_path.display()
            )
        })?;

        report.total_output_bytes += compressed_bytes;
        report.shards.push(PackedWt02Shard {
            path: final_path,
            input_files: group.len(),
            uncompressed_bytes,
            compressed_bytes,
        });
    }

    Ok(report)
}

fn copy_wts1_body<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    path: &Path,
) -> Result<u64, String> {
    let mut hdr = [0u8; WT02_SHARD_HEADER_BYTES];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| format!("read WTS1 header {}: {e}", path.display()))?;
    if hdr[0..4] != WT02_SHARD_MAGIC {
        return Err(format!(
            "invalid WTS1 magic in {}: expected {:?}, got {:?}",
            path.display(),
            WT02_SHARD_MAGIC,
            &hdr[0..4]
        ));
    }
    io::copy(reader, writer).map_err(|e| format!("copy payload {}: {e}", path.display()))
}

fn partition_chronological<T>(
    items: &[(String, PathBuf, u64, T)],
    num_shards: usize,
) -> Vec<&[(String, PathBuf, u64, T)]> {
    let n = items.len();
    let k = num_shards.clamp(1, n);
    if k == 1 {
        return vec![items];
    }
    let total_bytes: u64 = items.iter().map(|x| x.2).sum();
    let mut groups = Vec::with_capacity(k);
    let mut start = 0usize;
    let mut remaining_bytes = total_bytes;

    for shard in 0..k {
        let shards_left = k - shard;
        if shards_left == 1 {
            groups.push(&items[start..n]);
            break;
        }
        let target = (remaining_bytes / shards_left as u64).max(1);
        let max_end = n - (shards_left - 1);
        let mut end = start;
        let mut acc = 0u64;
        while end < max_end {
            let next_sz = items[end].2;
            // Always take at least 1 file; stop once adding next file would overshoot further than stopping now.
            if end > start && acc >= target {
                break;
            }
            acc += next_sz;
            end += 1;
            if acc >= target {
                break;
            }
        }
        groups.push(&items[start..end]);
        remaining_bytes = remaining_bytes.saturating_sub(acc);
        start = end;
    }
    groups
}

/// Summary produced by [`Wt02DatasetBuilder::build`] (`v0.9.5`).
#[derive(Debug, Clone)]
pub struct BuiltWt02Dataset {
    pub project: String,
    pub train_val_shards: Vec<PackedWt02Shard>,
    pub lockbox_shard: Option<PathBuf>,
    pub manifest_path: PathBuf,
    pub total_records: usize,
    pub train_records: usize,
    pub val_records: usize,
    pub lockbox_records: usize,
}

/// Leak-free chronological `WT02` dataset builder (`v0.9.5`):
///
/// Combines chronological `Train / Val / Sealed Lockbox` splitting ([`TapeSplit`]), optional
/// strictly causal rolling baseline residualization ([`RollingCausalResidualizer`]), `1..=4`
/// zstd-compressed `.wt02.zst` shard packing for train+val (keeping the lockbox strictly sealed
/// in its own local file, NEVER in `manifest.json`), and canonical `manifest.json` generation.
#[derive(Debug, Clone)]
pub struct Wt02DatasetBuilder {
    pub project: String,
    pub num_shards: usize,
    pub train_frac: f64,
    pub val_frac: f64,
    pub zstd_level: i32,
    pub residual_window: Option<usize>,
    pub r2_prefix: Option<String>,
}

impl Wt02DatasetBuilder {
    #[must_use]
    pub fn new(project: impl Into<String>) -> Self {
        Self {
            project: project.into(),
            num_shards: 2,
            train_frac: 0.70,
            val_frac: 0.15,
            zstd_level: DEFAULT_WT02_ZSTD_LEVEL,
            residual_window: None,
            r2_prefix: None,
        }
    }

    #[must_use]
    pub fn with_num_shards(mut self, num_shards: usize) -> Self {
        self.num_shards = num_shards.clamp(1, 4);
        self
    }

    #[must_use]
    pub fn with_split_fracs(mut self, train_frac: f64, val_frac: f64) -> Self {
        self.train_frac = train_frac;
        self.val_frac = val_frac;
        self
    }

    #[must_use]
    pub fn with_zstd_level(mut self, level: i32) -> Self {
        self.zstd_level = level;
        self
    }

    /// Enable strictly causal rolling-mean residualization (`target - causal_rolling_mean`)
    /// over `window` prior records for continuous targets (`cont_targets`) or scalar `reward`.
    #[must_use]
    pub fn with_causal_residual_window(mut self, window: usize) -> Self {
        self.residual_window = Some(window.max(1));
        self
    }

    /// Optional R2 key prefix for `manifest.json` entries (defaults to `"{project}/shards"`).
    #[must_use]
    pub fn with_r2_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.r2_prefix = Some(prefix.into());
        self
    }

    /// Build leak-free chronological train+val `.wt02.zst` shards + `manifest.json` in `out_dir`
    /// and a strictly sealed `lockbox.wt02.zst` in `lockbox_dir` (never listed in `manifest.json`)
    /// from all `.wt02` / `.wt02.zst` files in `in_dir`.
    pub fn build(
        &self,
        in_dir: impl AsRef<Path>,
        out_dir: impl AsRef<Path>,
        lockbox_dir: impl AsRef<Path>,
    ) -> Result<BuiltWt02Dataset, String> {
        self.build_with_options(in_dir, out_dir, lockbox_dir, Wt02BuildOptions::default())
    }

    /// [`Self::build`] with a last-N-days sealed lockbox, a per-row transform hook (PII scrub),
    /// and a configurable residual baseline (`v0.9.6`).
    pub fn build_with_options(
        &self,
        in_dir: impl AsRef<Path>,
        out_dir: impl AsRef<Path>,
        lockbox_dir: impl AsRef<Path>,
        mut opts: Wt02BuildOptions<'_>,
    ) -> Result<BuiltWt02Dataset, String> {
        let in_dir = in_dir.as_ref();
        let out_dir = out_dir.as_ref();
        let lockbox_dir = lockbox_dir.as_ref();
        fs::create_dir_all(out_dir)
            .map_err(|e| format!("create_dir_all {}: {e}", out_dir.display()))?;
        fs::create_dir_all(lockbox_dir)
            .map_err(|e| format!("create_dir_all {}: {e}", lockbox_dir.display()))?;

        // 1. Collect and sort all input files chronologically by filename.
        let mut files: Vec<(String, PathBuf, bool)> = Vec::new();
        for entry in
            fs::read_dir(in_dir).map_err(|e| format!("read_dir {}: {e}", in_dir.display()))?
        {
            let entry = entry.map_err(|e| format!("read_dir entry: {e}"))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') || name.contains(".tmp.") || name.ends_with(".part") {
                continue;
            }
            if name.ends_with(".wt02.zst") {
                files.push((name.to_string(), path, true));
            } else if name.ends_with(".wt02") {
                files.push((name.to_string(), path, false));
            }
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));

        // 2. Decode raw record frames in strict chronological order (applying the row transform
        //    and causal residualizer if configured; both re-encode losslessly via `Wt02Row`).
        let mut raw_records: Vec<Vec<u8>> = Vec::new();
        let mut record_ts: Vec<i64> = Vec::new();
        let mut residualizer = self
            .residual_window
            .map(|w| RollingCausalResidualizer::with_baseline(w, opts.residual_baseline));
        let needs_owned = residualizer.is_some() || opts.row_transform.is_some();
        let mut row_index = 0usize;

        for (_, path, is_zst) in &files {
            let file_bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            if file_bytes.is_empty() {
                continue;
            }
            let raw = if *is_zst {
                zstd::stream::decode_all(file_bytes.as_slice())
                    .map_err(|e| format!("zstd decode {}: {e}", path.display()))?
            } else {
                file_bytes
            };
            if raw.len() < WT02_SHARD_HEADER_BYTES || raw[0..4] != WT02_SHARD_MAGIC {
                return Err(format!("invalid WTS1 header in {}", path.display()));
            }
            let mut pos = WT02_SHARD_HEADER_BYTES;
            while pos + 4 <= raw.len() {
                let len = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]])
                    as usize;
                pos += 4;
                if pos + len > raw.len() {
                    return Err(format!("truncated WT02 frame in {}", path.display()));
                }
                let frame = &raw[pos..pos + len];
                pos += len;
                let idx = row_index;
                row_index += 1;
                if needs_owned {
                    let mut row =
                        Wt02Row::decode(frame).map_err(|e| format!("{e} in {}", path.display()))?;
                    if let Some(ref mut f) = opts.row_transform {
                        let ctx = RowContext {
                            day: row.day(),
                            source: path,
                            index: idx,
                        };
                        if f(&mut row, &ctx) == RowAction::Drop {
                            continue;
                        }
                    }
                    if let Some(ref mut rez) = residualizer {
                        if let Some(t0) = row.cont_targets.first_mut() {
                            *t0 = rez.residualize_and_observe(*t0).0;
                        } else {
                            row.reward = rez.residualize_and_observe(row.reward).0;
                        }
                    }
                    let mut buf = Vec::with_capacity(frame.len());
                    row.encode_into(&mut buf)?;
                    record_ts.push(row.ts_ms);
                    raw_records.push(buf);
                } else {
                    let ts = TapeRecordRef::decode(frame).map_or(0, |v| v.ts_ms);
                    record_ts.push(ts);
                    raw_records.push(frame.to_vec());
                }
            }
        }

        // Optional last-N-days lockbox: move every row at/after the cutoff day to the end so
        // the sealed lockbox is exactly those days and train/val never contain them.
        let lockbox_days_count = if let Some(days) = opts.lockbox_last_days {
            let max_day = record_ts.iter().map(|t| t.div_euclid(MS_PER_DAY)).max();
            match max_day {
                Some(max_day) => {
                    let cutoff_ms = (max_day - i64::from(days) + 1) * MS_PER_DAY;
                    let mut keep = Vec::with_capacity(raw_records.len());
                    let mut sealed = Vec::new();
                    for (rec, &ts) in raw_records.drain(..).zip(record_ts.iter()) {
                        if ts >= cutoff_ms {
                            sealed.push(rec);
                        } else {
                            keep.push(rec);
                        }
                    }
                    let n = sealed.len();
                    keep.extend(sealed);
                    raw_records = keep;
                    Some(n)
                }
                None => Some(0),
            }
        } else {
            None
        };

        let total = raw_records.len();
        let (train_r, val_r, lockbox_r) = if let Some(n_lock) = lockbox_days_count {
            let tv = total - n_lock;
            let tf = self.train_frac.max(0.0);
            let vf = self.val_frac.max(0.0);
            let denom = tf + vf;
            let train_n = if denom > 0.0 {
                ((tv as f64) * tf / denom).round() as usize
            } else {
                tv
            }
            .min(tv);
            (0..train_n, train_n..tv, tv..total)
        } else {
            let train_pct = (self.train_frac.clamp(0.0, 1.0) * 100.0).round() as usize;
            let val_pct = (self.val_frac.clamp(0.0, 1.0) * 100.0)
                .round()
                .min((100usize.saturating_sub(train_pct)) as f64)
                as usize;
            let split = TapeSplit::new(train_pct, val_pct);
            (
                split.bounds(total, SplitKind::Train),
                split.bounds(total, SplitKind::Val),
                split.bounds(total, SplitKind::Lockbox),
            )
        };
        let tv_end = val_r.end;
        if let Some((obs_dim, ref targets, ref cfg)) = opts.leakage_guard {
            let refs: Vec<&[u8]> = raw_records[..tv_end].iter().map(Vec::as_slice).collect();
            watt_rl_sdk::scan_tape_targets(&refs, obs_dim, targets, cfg).into_result()?;
        }
        let train_records = train_r.len();
        let val_records = val_r.len();
        let lockbox_records = lockbox_r.len();

        // 3. Write train+val into 1..=num_shards compressed .wt02.zst shards.
        let mut train_val_shards = Vec::new();
        let mut manifest_entries = Vec::new();
        let prefix = self
            .r2_prefix
            .clone()
            .unwrap_or_else(|| format!("{}/shards", self.project));

        if tv_end > 0 {
            let eff_shards = self.num_shards.clamp(1, 4).min(tv_end);
            let chunk_sz = tv_end.div_ceil(eff_shards);
            for (shard_idx, chunk) in raw_records[..tv_end].chunks(chunk_sz).enumerate() {
                let fname = format!("shard_{shard_idx:03}.wt02.zst");
                let final_path = out_dir.join(&fname);
                let (uncomp, comp, sha) =
                    write_zst_shard_atomic(&final_path, chunk, self.zstd_level)?;
                manifest_entries.push(serde_json::json!({
                    "key": format!("{prefix}/{fname}"),
                    "sha256": sha,
                    "bytes": comp,
                    "records": chunk.len(),
                }));
                train_val_shards.push(PackedWt02Shard {
                    path: final_path,
                    input_files: chunk.len(),
                    uncompressed_bytes: uncomp,
                    compressed_bytes: comp,
                });
            }
        }

        // 4. Write strictly sealed lockbox shard outside train_val manifest.
        let lockbox_shard = if lockbox_records > 0 {
            let lb_path = lockbox_dir.join("lockbox.wt02.zst");
            let _ = write_zst_shard_atomic(&lb_path, &raw_records[tv_end..], self.zstd_level)?;
            Some(lb_path)
        } else {
            None
        };

        // 5. Write manifest.json atomically.
        let manifest_path = out_dir.join("manifest.json");
        let manifest_json = serde_json::json!({
            "version": 1,
            "project": self.project,
            "total_records": total,
            "train_records": train_records,
            "val_records": val_records,
            "lockbox_records": lockbox_records,
            "shards": manifest_entries,
        });
        let manifest_bytes = serde_json::to_vec_pretty(&manifest_json)
            .map_err(|e| format!("serialize manifest.json: {e}"))?;
        let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_manifest =
            out_dir.join(format!(".manifest.json.tmp.{}.{}", std::process::id(), seq));
        fs::write(&tmp_manifest, &manifest_bytes)
            .map_err(|e| format!("write {}: {e}", tmp_manifest.display()))?;
        fs::rename(&tmp_manifest, &manifest_path)
            .map_err(|e| format!("rename manifest.json: {e}"))?;

        Ok(BuiltWt02Dataset {
            project: self.project.clone(),
            train_val_shards,
            lockbox_shard,
            manifest_path,
            total_records: total,
            train_records,
            val_records,
            lockbox_records,
        })
    }
}

fn write_zst_shard_atomic(
    final_path: &Path,
    records: &[Vec<u8>],
    zstd_level: i32,
) -> Result<(u64, u64, String), String> {
    let parent = final_path.parent().unwrap_or_else(|| Path::new("."));
    let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".wt02_build.tmp.{}.{}", std::process::id(), seq));

    let uncomp = (|| -> Result<u64, String> {
        let f =
            File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let enc =
            zstd::stream::write::Encoder::new(BufWriter::with_capacity(64 * 1024, f), zstd_level)
                .map_err(|e| format!("zstd encoder: {e}"))?;
        let mut sw = Wt02ShardWriter::new(enc).map_err(|e| format!("Wt02ShardWriter: {e}"))?;
        for r in records {
            sw.write_raw_record(r)
                .map_err(|e| format!("write_raw_record: {e}"))?;
        }
        let bytes_written = sw.bytes_written();
        let enc = sw.finish().map_err(|e| format!("shard finish: {e}"))?;
        let mut bw = enc.finish().map_err(|e| format!("zstd finish: {e}"))?;
        bw.flush().map_err(|e| format!("flush: {e}"))?;
        Ok(bytes_written)
    })()
    .inspect_err(|_| {
        let _ = fs::remove_file(&tmp_path);
    })?;

    let compressed_bytes =
        fs::read(&tmp_path).map_err(|e| format!("read {}: {e}", tmp_path.display()))?;
    let comp_len = compressed_bytes.len() as u64;
    let sha = hex::encode(Sha256::digest(&compressed_bytes));
    fs::rename(&tmp_path, final_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            final_path.display()
        )
    })?;
    Ok((uncomp, comp_len, sha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use watt_rl_sdk::{RecordKind, TapeRecordBuilder, Wt02ShardReader, Wt02ShardWriter};

    #[test]
    fn pack_wt02_zst_shards_packs_raw_and_zst_chronologically_without_loss() {
        let base = std::env::temp_dir().join(format!(
            "watt_pack_test_{}_{}",
            std::process::id(),
            PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let in_dir = base.join("in");
        let out_dir = base.join("out");
        fs::create_dir_all(&in_dir).unwrap();

        // Create 5 raw daily .wt02 files + 1 already-compressed .wt02.zst file (2 records each = 12 total).
        let mut buf = Vec::new();
        for day in 0..6u32 {
            let mut raw = Vec::new();
            {
                let mut w = Wt02ShardWriter::new(&mut raw).unwrap();
                for r in 0..2u32 {
                    let seq = u64::from(day * 10 + r);
                    TapeRecordBuilder::new(RecordKind::Decision, 1_760_000_000_000 + seq as i64)
                        .stream(1)
                        .schema_hash(0xCAFE)
                        .features(&[day as f32, r as f32, 0.5, 1.0])
                        .actions(&[r as i32])
                        .decision_seq(seq)
                        .reward(0.25 * (day as f32 + 1.0))
                        .encode_into(&mut buf)
                        .unwrap();
                    w.write_raw_record(&buf).unwrap();
                }
                w.finish().unwrap();
            }
            if day == 5 {
                let path = in_dir.join(format!("2026110{}.wt02.zst", day + 1));
                let compressed = zstd::stream::encode_all(raw.as_slice(), 3).unwrap();
                fs::write(&path, compressed).unwrap();
            } else {
                let path = in_dir.join(format!("2026110{}.wt02", day + 1));
                fs::write(&path, &raw).unwrap();
            }
        }

        // Pack into 3 zst shards
        let report = pack_wt02_zst_shards(&in_dir, &out_dir, 3).unwrap();
        assert_eq!(report.input_files, 6);
        assert_eq!(report.shards.len(), 3);
        assert!(report.total_output_bytes > 0);

        // Decompress all 3 shards in order and verify all 12 records round-trip chronologically.
        let mut seen_seqs = Vec::new();
        for shard in &report.shards {
            assert!(shard.path.exists());
            let zst_bytes = fs::read(&shard.path).unwrap();
            let raw = zstd::stream::decode_all(zst_bytes.as_slice()).unwrap();
            let reader = Wt02ShardReader::new(&raw).unwrap();
            for rec in reader {
                let rec = rec.unwrap();
                seen_seqs.push(rec.decision_seq().unwrap());
            }
        }
        assert_eq!(
            seen_seqs,
            vec![0, 1, 10, 11, 20, 21, 30, 31, 40, 41, 50, 51]
        );

        // Also verify Wt02DatasetBuilder: chronological train/val/lockbox split + causal residualizer + manifest.json
        let built_out = base.join("built_out");
        let built_lb = base.join("built_lb");
        let built = Wt02DatasetBuilder::new("demo-proj")
            .with_num_shards(2)
            .with_split_fracs(0.60, 0.20)
            .with_causal_residual_window(3)
            .build(&in_dir, &built_out, &built_lb)
            .unwrap();
        assert_eq!(built.total_records, 12);
        assert_eq!(
            built.train_records + built.val_records + built.lockbox_records,
            12
        );
        assert!(built.lockbox_records > 0);
        assert!(built.lockbox_shard.as_ref().is_some_and(|p| p.exists()));
        assert!(built.manifest_path.exists());
        let manifest_str = fs::read_to_string(&built.manifest_path).unwrap();
        assert!(manifest_str.contains("\"project\": \"demo-proj\""));
        assert!(!manifest_str.contains("lockbox.wt02.zst"));

        let _ = fs::remove_dir_all(&base);
    }
}
