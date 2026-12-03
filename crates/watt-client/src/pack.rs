//! Canonical streaming `WT02` shard packer (`pack_wt02_zst_shards`, `v0.9.2`).
//!
//! Packs any directory of daily/raw `.wt02` (or `.wt02.zst`) `WTS1`-framed files into
//! `1..=num_shards` chronologically ordered, zstd-compressed `.wt02.zst` shards with
//! constant memory (`std::io::copy` streaming) and collision-free atomic temp renames.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use watt_rl_sdk::{WT02_SHARD_HEADER_BYTES, WT02_SHARD_MAGIC};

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
    let rd = fs::read_dir(in_dir)
        .map_err(|e| format!("read_dir {}: {e}", in_dir.display()))?;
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
                let f = File::open(path)
                    .map_err(|e| format!("open {}: {e}", path.display()))?;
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
        assert_eq!(seen_seqs, vec![0, 1, 10, 11, 20, 21, 30, 31, 40, 41, 50, 51]);

        let _ = fs::remove_dir_all(&base);
    }
}
