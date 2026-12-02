//! LLM RLVR / GRPO Primitives (`v0.8.1`):
//!
//! Pure Rust, **0 external dependencies**, `#![forbid(unsafe_code)]`, optional `serde` derives
//! under `features = ["serde"]`:
//! 1. [`TokenTrajectory`] (`WTR1` compact binary codec + [`TokenTrajShardWriter`] /
//!    [`TokenTrajShardReader`]): variable-length token-sequence trajectories
//!    (`prompt_tokens`, `completion_tokens`, `old_logprobs`, `group_id`, `reward`, `tags`)
//!    storable in `watt-store` `CF_TAPE` and streamable to R2.
//! 2. [`grpo_group_advantages`] / [`grpo_group_advantages_into`] + [`grpo_clipped_surrogate`] +
//!    [`kl_penalty_k3`] + [`grpo_token_loss`]: group-relative reward normalization with
//!    std-floor / zero-variance handling, PPO/GRPO ratio clipping, and Schulman `k3` KL penalty
//!    (`0` heap allocations on hot paths).
//! 3. [`LoraAdapterMeta`] + [`LlmModelCard`]: LoRA / LLM adapter metadata (`base_model_id`,
//!    `base_model_hash`, `rank`, `alpha`, `target_modules`, `adapter_format`, `tokenizer_hash`)
//!    with atomic sidecar persistence for [`ChampionStore`] and `MetricSpec` export for
//!    [`crate::LineageLog`].

use std::fmt::Write as _;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::autoloop::{atomic_write_bytes, ChampionStore};
use crate::introspect::{MetricDirection, MetricSpec, ModelCard};
use crate::tape::TapeError;

/// Binary magic header for [`TokenTrajectory`] records (`"WTR1"`).
pub const TOKEN_TRAJ_MAGIC: [u8; 4] = *b"WTR1";

/// Binary magic header for framed `WTR1` shard files (`"WTSR"`).
pub const TOKEN_TRAJ_SHARD_MAGIC: [u8; 4] = *b"WTSR";

/// Current `WTR1` binary format version.
pub const TOKEN_TRAJ_VERSION: u16 = 1;

/// Bit flags for [`TokenTrajectory::flags`].
pub mod token_traj_flags {
    /// Completion passed automated verifier (e.g. `cargo test` / unit tests / formal check).
    pub const VERIFIED_PASS: u32 = 1 << 0;
    /// Completion hit `max_new_tokens` and was truncated.
    pub const TRUNCATED: u32 = 1 << 1;
    /// Trajectory belongs to a sealed local lockbox split (must never be uploaded to train R2).
    pub const LOCKBOX: u32 = 1 << 2;
    /// Trajectory generated via synthetic / self-play augmentation.
    pub const SYNTHETIC: u32 = 1 << 3;
}

/// Variable-length LLM token-sequence trajectory record for RLVR / GRPO training (`WTR1`).
///
/// Designed to be stored alongside `WT02` records in `watt-store` `CF_TAPE` and streamed in
/// framed `WTSR` shards to R2.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TokenTrajectory {
    pub ts_ms: i64,
    /// Prompt / problem group ID shared across the `G` sampled completions in one GRPO group.
    pub group_id: u64,
    /// Prompt / tokenizer / verifier schema hash.
    pub schema_hash: u64,
    /// Scalar verifier reward (e.g. `1.0` pass / `0.0` fail, or continuous benchmark score).
    pub reward: f32,
    /// Bit flags from [`token_traj_flags`].
    pub flags: u32,
    /// Tokenized prompt IDs.
    pub prompt_tokens: Vec<u32>,
    /// Tokenized completion IDs.
    pub completion_tokens: Vec<u32>,
    /// Per-completion-token behavior-policy log-probabilities (`empty` or `len == completion_tokens.len()`).
    pub old_logprobs: Vec<f32>,
    /// Optional key-value metadata tags (e.g. `("task_id", "bench_042")`, `("verifier", "cargo_test")`).
    pub tags: Vec<(String, String)>,
}

impl TokenTrajectory {
    /// Encode into `out` (appending compact little-endian `WTR1` bytes).
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), TapeError> {
        if !self.old_logprobs.is_empty() && self.old_logprobs.len() != self.completion_tokens.len()
        {
            return Err(TapeError::LengthOverflow);
        }
        let n_prompt =
            u32::try_from(self.prompt_tokens.len()).map_err(|_| TapeError::LengthOverflow)?;
        let n_comp =
            u32::try_from(self.completion_tokens.len()).map_err(|_| TapeError::LengthOverflow)?;
        let n_lp = u32::try_from(self.old_logprobs.len()).map_err(|_| TapeError::LengthOverflow)?;
        let n_tags = u16::try_from(self.tags.len()).map_err(|_| TapeError::LengthOverflow)?;

        // Header: 4 (magic) + 2 (ver) + 2 (n_tags) + 8 (ts_ms) + 8 (group_id) + 8 (schema_hash)
        //       + 4 (reward) + 4 (flags) + 4 (n_prompt) + 4 (n_comp) + 4 (n_lp) = 52 bytes
        out.reserve(52 + (n_prompt as usize + n_comp as usize + n_lp as usize) * 4);
        out.extend_from_slice(&TOKEN_TRAJ_MAGIC);
        out.extend_from_slice(&TOKEN_TRAJ_VERSION.to_le_bytes());
        out.extend_from_slice(&n_tags.to_le_bytes());
        out.extend_from_slice(&self.ts_ms.to_le_bytes());
        out.extend_from_slice(&self.group_id.to_le_bytes());
        out.extend_from_slice(&self.schema_hash.to_le_bytes());
        out.extend_from_slice(&self.reward.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&n_prompt.to_le_bytes());
        out.extend_from_slice(&n_comp.to_le_bytes());
        out.extend_from_slice(&n_lp.to_le_bytes());

        for &t in &self.prompt_tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        for &t in &self.completion_tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        for &lp in &self.old_logprobs {
            out.extend_from_slice(&lp.to_le_bytes());
        }
        for (k, v) in &self.tags {
            let kb = k.as_bytes();
            let vb = v.as_bytes();
            let kl = u16::try_from(kb.len()).map_err(|_| TapeError::LengthOverflow)?;
            let vl = u16::try_from(vb.len()).map_err(|_| TapeError::LengthOverflow)?;
            out.extend_from_slice(&kl.to_le_bytes());
            out.extend_from_slice(kb);
            out.extend_from_slice(&vl.to_le_bytes());
            out.extend_from_slice(vb);
        }
        Ok(())
    }

    /// Encode to a freshly allocated `WTR1` byte vector.
    pub fn to_bytes(&self) -> Result<Vec<u8>, TapeError> {
        let mut buf = Vec::new();
        self.encode_into(&mut buf)?;
        Ok(buf)
    }

    /// Decode a compact little-endian `WTR1` record.
    pub fn decode(bytes: &[u8]) -> Result<Self, TapeError> {
        if bytes.len() < 52 {
            return Err(TapeError::Truncated);
        }
        if bytes[0..4] != TOKEN_TRAJ_MAGIC {
            return Err(TapeError::InvalidKind(bytes[0]));
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != TOKEN_TRAJ_VERSION {
            return Err(TapeError::UnsupportedVersion(ver as u8));
        }
        let n_tags = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        let ts_ms = i64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let group_id = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let schema_hash = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let reward = f32::from_le_bytes(bytes[32..36].try_into().unwrap());
        let flags = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
        let n_prompt = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
        let n_comp = u32::from_le_bytes(bytes[44..48].try_into().unwrap()) as usize;
        let n_lp = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;

        if n_lp != 0 && n_lp != n_comp {
            return Err(TapeError::LengthOverflow);
        }

        let mut off = 52usize;
        let read_u32_vec = |buf: &[u8], off: &mut usize, count: usize| -> Result<Vec<u32>, TapeError> {
            let need = count.checked_mul(4).ok_or(TapeError::Truncated)?;
            if buf.len().saturating_sub(*off) < need {
                return Err(TapeError::Truncated);
            }
            let mut v = Vec::with_capacity(count);
            for c in buf[*off..*off + need].as_chunks::<4>().0 {
                v.push(u32::from_le_bytes(*c));
            }
            *off += need;
            Ok(v)
        };
        let read_f32_vec = |buf: &[u8], off: &mut usize, count: usize| -> Result<Vec<f32>, TapeError> {
            let need = count.checked_mul(4).ok_or(TapeError::Truncated)?;
            if buf.len().saturating_sub(*off) < need {
                return Err(TapeError::Truncated);
            }
            let mut v = Vec::with_capacity(count);
            for c in buf[*off..*off + need].as_chunks::<4>().0 {
                v.push(f32::from_le_bytes(*c));
            }
            *off += need;
            Ok(v)
        };

        let prompt_tokens = read_u32_vec(bytes, &mut off, n_prompt)?;
        let completion_tokens = read_u32_vec(bytes, &mut off, n_comp)?;
        let old_logprobs = read_f32_vec(bytes, &mut off, n_lp)?;

        let mut tags = Vec::with_capacity(n_tags);
        for _ in 0..n_tags {
            if bytes.len().saturating_sub(off) < 2 {
                return Err(TapeError::Truncated);
            }
            let kl = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize;
            off += 2;
            if bytes.len().saturating_sub(off) < kl + 2 {
                return Err(TapeError::Truncated);
            }
            let k = std::str::from_utf8(&bytes[off..off + kl])
                .map_err(|_| TapeError::InvalidKind(0))?
                .to_string();
            off += kl;
            let vl = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize;
            off += 2;
            if bytes.len().saturating_sub(off) < vl {
                return Err(TapeError::Truncated);
            }
            let v = std::str::from_utf8(&bytes[off..off + vl])
                .map_err(|_| TapeError::InvalidKind(0))?
                .to_string();
            off += vl;
            tags.push((k, v));
        }
        Ok(Self {
            ts_ms,
            group_id,
            schema_hash,
            reward,
            flags,
            prompt_tokens,
            completion_tokens,
            old_logprobs,
            tags,
        })
    }
}

/// Framed `WTSR` shard writer for streaming [`TokenTrajectory`] records to disk / R2.
pub struct TokenTrajShardWriter<W: Write> {
    writer: BufWriter<W>,
    scratch: Vec<u8>,
    records_written: u64,
}

impl<W: Write> TokenTrajShardWriter<W> {
    pub fn new(writer: W) -> io::Result<Self> {
        let mut bw = BufWriter::with_capacity(64 * 1024, writer);
        bw.write_all(&TOKEN_TRAJ_SHARD_MAGIC)?;
        bw.write_all(&TOKEN_TRAJ_VERSION.to_le_bytes())?;
        bw.write_all(&0u16.to_le_bytes())?;
        Ok(Self {
            writer: bw,
            scratch: Vec::with_capacity(4096),
            records_written: 0,
        })
    }

    pub fn append(&mut self, traj: &TokenTrajectory) -> io::Result<()> {
        self.scratch.clear();
        traj.encode_into(&mut self.scratch)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        let len = u32::try_from(self.scratch.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "trajectory too large"))?;
        self.writer.write_all(&len.to_le_bytes())?;
        self.writer.write_all(&self.scratch)?;
        self.records_written += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }

    #[inline]
    #[must_use]
    pub const fn records_written(&self) -> u64 {
        self.records_written
    }

    pub fn into_inner(mut self) -> io::Result<W> {
        self.writer.flush()?;
        self.writer
            .into_inner()
            .map_err(|e| io::Error::other(e.to_string()))
    }
}

/// Streaming reader for framed `WTSR` [`TokenTrajectory`] shards.
pub struct TokenTrajShardReader<R: Read> {
    reader: BufReader<R>,
    frame_buf: Vec<u8>,
}

impl<R: Read> TokenTrajShardReader<R> {
    pub fn new(reader: R) -> io::Result<Self> {
        let mut br = BufReader::with_capacity(64 * 1024, reader);
        let mut hdr = [0u8; 8];
        br.read_exact(&mut hdr)?;
        if hdr[0..4] != TOKEN_TRAJ_SHARD_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid WTSR token-trajectory shard magic",
            ));
        }
        let ver = u16::from_le_bytes([hdr[4], hdr[5]]);
        if ver != TOKEN_TRAJ_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported WTSR shard version {ver}"),
            ));
        }
        Ok(Self {
            reader: br,
            frame_buf: Vec::with_capacity(4096),
        })
    }

    pub fn next_record(&mut self) -> io::Result<Option<TokenTrajectory>> {
        let mut len_buf = [0u8; 4];
        match self.reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        self.frame_buf.resize(len, 0);
        self.reader.read_exact(&mut self.frame_buf)?;
        let rec = TokenTrajectory::decode(&self.frame_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(Some(rec))
    }
}

/// Configuration for GRPO group advantage normalization, ratio clipping, and KL penalty.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GrpoConfig {
    /// Minimum standard deviation floor: groups with `std < std_floor` get `advantage = 0.0`
    /// (prevents division-by-zero / `NaN` when all completions in a group tie).
    pub std_floor: f32,
    /// PPO/GRPO importance-ratio clip epsilon (`[1 - clip_eps, 1 + clip_eps]`, default `0.2`).
    pub clip_eps: f32,
    /// Schulman `k3` KL penalty coefficient `beta` (default `0.04`).
    pub kl_beta: f32,
    /// When `true` (standard GRPO), divides `(r - mean)` by `std`; when `false` (Dr. GRPO),
    /// omits std division to avoid length/difficulty bias.
    pub normalize_by_std: bool,
}

impl Default for GrpoConfig {
    #[inline]
    fn default() -> Self {
        Self {
            std_floor: 1e-6,
            clip_eps: 0.2,
            kl_beta: 0.04,
            normalize_by_std: true,
        }
    }
}

/// Compute group-relative GRPO advantages into `out` (`0` heap allocations for `N <= 64`).
///
/// For each unique `group_id`:
/// - Computes group mean `mu` and population std `sigma = sqrt(mean((r - mu)^2))` over finite rewards.
/// - If `count < 2` or `sigma < cfg.std_floor`, assigns `0.0` (clean zero-variance handling).
/// - Otherwise assigns `(r - mu) / sigma` (when `cfg.normalize_by_std`) or `(r - mu)` (Dr. GRPO).
///
/// Returns the number of elements written (`min(group_ids.len(), rewards.len(), out.len())`).
pub fn grpo_group_advantages_into(
    group_ids: &[u64],
    rewards: &[f32],
    cfg: GrpoConfig,
    out: &mut [f32],
) -> usize {
    let n = group_ids.len().min(rewards.len()).min(out.len());
    if n == 0 {
        return 0;
    }
    let floor = cfg.std_floor.max(1e-12);
    for i in 0..n {
        let gid = group_ids[i];
        let ri = rewards[i];
        if !ri.is_finite() {
            out[i] = 0.0;
            continue;
        }
        let mut sum = 0.0f64;
        let mut count = 0u32;
        for (&g, &r) in group_ids[..n].iter().zip(rewards[..n].iter()) {
            if g == gid && r.is_finite() {
                sum += f64::from(r);
                count += 1;
            }
        }
        if count < 2 {
            out[i] = 0.0;
            continue;
        }
        let mean = sum / f64::from(count);
        let mut var_sum = 0.0f64;
        for (&g, &r) in group_ids[..n].iter().zip(rewards[..n].iter()) {
            if g == gid && r.is_finite() {
                let d = f64::from(r) - mean;
                var_sum += d * d;
            }
        }
        let std = (var_sum / f64::from(count)).sqrt() as f32;
        if !std.is_finite() || std < floor {
            out[i] = 0.0;
        } else if cfg.normalize_by_std {
            out[i] = ((f64::from(ri) - mean) as f32) / std;
        } else {
            out[i] = (f64::from(ri) - mean) as f32;
        }
    }
    n
}

/// Convenience allocating wrapper around [`grpo_group_advantages_into`].
#[must_use]
pub fn grpo_group_advantages(group_ids: &[u64], rewards: &[f32], cfg: GrpoConfig) -> Vec<f32> {
    let n = group_ids.len().min(rewards.len());
    let mut out = vec![0.0f32; n];
    grpo_group_advantages_into(group_ids, rewards, cfg, &mut out);
    out
}

/// Clipped PPO/GRPO surrogate objective for one token: returns `(surrogate_obj, ratio)` (`0` allocs).
#[inline]
#[must_use]
pub fn grpo_clipped_surrogate(
    new_logprob: f32,
    old_logprob: f32,
    advantage: f32,
    clip_eps: f32,
) -> (f32, f32) {
    let log_ratio = (new_logprob - old_logprob).clamp(-20.0, 20.0);
    let ratio = log_ratio.exp();
    let eps = clip_eps.abs();
    let clipped = ratio.clamp(1.0 - eps, 1.0 + eps);
    let unclipped_obj = ratio * advantage;
    let clipped_obj = clipped * advantage;
    (unclipped_obj.min(clipped_obj), ratio)
}

/// Schulman's non-negative, unbiased `k3` KL divergence estimator (`0` allocs):
/// `exp(ref_logprob - logprob) - (ref_logprob - logprob) - 1.0`.
#[inline]
#[must_use]
pub fn kl_penalty_k3(logprob: f32, ref_logprob: f32) -> f32 {
    let diff = (ref_logprob - logprob).clamp(-20.0, 20.0);
    (diff.exp() - diff - 1.0).max(0.0)
}

/// Summary of a token-level GRPO loss evaluation (`0` allocs).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GrpoLossReport {
    /// Scalar minimization loss: `-mean(clipped_surrogate) + kl_beta * mean(kl_k3)`.
    pub loss: f32,
    /// Mean importance ratio `exp(new_lp - old_lp)`.
    pub mean_ratio: f32,
    /// Mean `k3` KL divergence against reference policy (`0.0` when `ref_logprobs` is `None`).
    pub mean_kl: f32,
    /// Fraction of tokens whose importance ratio fell outside `[1 - clip_eps, 1 + clip_eps]`.
    pub clip_fraction: f32,
    /// Number of tokens evaluated.
    pub tokens: u32,
}

/// Evaluate token-level GRPO loss (`-clipped_surrogate + kl_beta * kl_k3`) over one completion (`0` allocs).
#[must_use]
pub fn grpo_token_loss(
    new_logprobs: &[f32],
    old_logprobs: &[f32],
    ref_logprobs: Option<&[f32]>,
    advantage: f32,
    cfg: GrpoConfig,
) -> GrpoLossReport {
    let n = new_logprobs.len().min(old_logprobs.len());
    if n == 0 {
        return GrpoLossReport::default();
    }
    let eps = cfg.clip_eps.abs();
    let lo = 1.0 - eps;
    let hi = 1.0 + eps;

    let mut obj_sum = 0.0f64;
    let mut ratio_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut clipped_cnt = 0u32;

    for i in 0..n {
        let (obj, ratio) =
            grpo_clipped_surrogate(new_logprobs[i], old_logprobs[i], advantage, eps);
        obj_sum += f64::from(obj);
        ratio_sum += f64::from(ratio);
        if ratio < lo || ratio > hi {
            clipped_cnt += 1;
        }
        if let Some(ref_lps) = ref_logprobs {
            if let Some(&rlp) = ref_lps.get(i) {
                kl_sum += f64::from(kl_penalty_k3(new_logprobs[i], rlp));
            }
        }
    }
    let inv = 1.0 / n as f64;
    let mean_obj = (obj_sum * inv) as f32;
    let mean_kl = (kl_sum * inv) as f32;
    GrpoLossReport {
        loss: -mean_obj + cfg.kl_beta * mean_kl,
        mean_ratio: (ratio_sum * inv) as f32,
        mean_kl,
        clip_fraction: clipped_cnt as f32 / n as f32,
        tokens: n as u32,
    }
}

/// LoRA / LLM adapter checkpoint metadata so LLM RLVR champions (`Qwen3.5-0.8B` LoRA SFT + GRPO,
/// etc.) slot cleanly into [`ChampionStore`], [`crate::LineageLog`], and [`ModelCard`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LoraAdapterMeta {
    /// HuggingFace / registry base model ID (e.g. `"Qwen/Qwen3.5-0.8B"`).
    pub base_model_id: String,
    /// Base model weights/config SHA-256 hex digest (or prefix).
    pub base_model_hash: String,
    /// LoRA rank `r` (e.g. `16`, `32`).
    pub rank: u16,
    /// LoRA scaling `alpha` (e.g. `32.0`).
    pub alpha: f32,
    /// LoRA dropout probability (e.g. `0.0`).
    pub dropout: f32,
    /// Target linear projection module names (e.g. `["q_proj", "k_proj", "v_proj", "o_proj"]`).
    pub target_modules: Vec<String>,
    /// Adapter serialization format (e.g. `"safetensors"`, `"peft"`, `"gguf"`).
    pub adapter_format: String,
    /// Maximum context/sequence length used during training.
    pub max_seq_len: u32,
    /// Deterministic hash of the tokenizer vocabulary/config.
    pub tokenizer_hash: u64,
}

impl LoraAdapterMeta {
    /// Sidecar JSON path beside a champion artifact (`<champion_path>.lora.json`).
    #[must_use]
    pub fn sidecar_path_for(champion_path: &Path) -> PathBuf {
        let mut s = champion_path.as_os_str().to_os_string();
        s.push(".lora.json");
        PathBuf::from(s)
    }

    /// Atomically write this metadata sidecar beside `champion_path`.
    pub fn write_sidecar(&self, champion_path: &Path) -> io::Result<PathBuf> {
        let path = Self::sidecar_path_for(champion_path);
        let json = self.to_json();
        atomic_write_bytes(&path, json.as_bytes())?;
        Ok(path)
    }

    /// Atomically write this metadata sidecar beside a [`ChampionStore`]'s active champion.
    pub fn write_for_champion_store(&self, store: &ChampionStore) -> io::Result<PathBuf> {
        self.write_sidecar(&store.champion_path())
    }

    /// Export LoRA structural specs as [`MetricSpec`]s suitable for [`crate::LineageEntry::metrics`].
    #[must_use]
    pub fn to_lineage_metrics(&self) -> Vec<MetricSpec> {
        vec![
            MetricSpec {
                key: "lora_rank".to_string(),
                label: "LoRA Rank".to_string(),
                value: f32::from(self.rank),
                prev_value: None,
                unit: String::new(),
                direction: MetricDirection::HigherIsBetter,
                is_primary: false,
                regime: Some(self.base_model_id.clone()),
            },
            MetricSpec {
                key: "lora_alpha".to_string(),
                label: "LoRA Alpha".to_string(),
                value: self.alpha,
                prev_value: None,
                unit: String::new(),
                direction: MetricDirection::HigherIsBetter,
                is_primary: false,
                regime: Some(self.adapter_format.clone()),
            },
        ]
    }

    /// Zero-dependency JSON serialization.
    pub fn push_json(&self, out: &mut String) {
        out.push_str("{\"base_model_id\":\"");
        push_escaped(out, &self.base_model_id);
        out.push_str("\",\"base_model_hash\":\"");
        push_escaped(out, &self.base_model_hash);
        let _ = write!(
            out,
            "\",\"rank\":{},\"alpha\":{},\"dropout\":{},\"target_modules\":[",
            self.rank,
            fmt_f32(self.alpha),
            fmt_f32(self.dropout)
        );
        for (i, m) in self.target_modules.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            push_escaped(out, m);
            out.push('"');
        }
        out.push_str("],\"adapter_format\":\"");
        push_escaped(out, &self.adapter_format);
        let _ = write!(
            out,
            "\",\"max_seq_len\":{},\"tokenizer_hash\":\"0x{:016x}\"}}",
            self.max_seq_len, self.tokenizer_hash
        );
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        self.push_json(&mut out);
        out
    }
}

/// Self-describing LLM / LoRA model card combining [`ModelCard`] + [`LoraAdapterMeta`]
/// (zero breaking changes to existing `ModelCard` struct literals).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LlmModelCard {
    pub card: ModelCard,
    pub lora: LoraAdapterMeta,
}

impl LlmModelCard {
    /// Zero-dependency JSON serialization.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\"model_card\":");
        self.card.push_json(&mut out);
        out.push_str(",\"lora\":");
        self.lora.push_json(&mut out);
        out.push('}');
        out
    }
}

fn push_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn fmt_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}
