//! Zero-dependency, zero-allocation Gated DeltaNet recurrent policy inference & SafeTensors loader (`v0.9.3`).
//!
//! Matches `watt-train`'s `--arch deltanet --deltanet-heads` (`deltanet_ppo.rs` / `deltanet_ppo_scan.wgsl`)
//! forward pass bit-closely (`< 1e-5` max abs diff vs reference) with **`0` heap allocations** per step
//! and `#![forbid(unsafe_code)]`.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::multihead::{DecisionHead, HeadKind};
use crate::policy::{dot4_f32_fma8, dot_f32_fma8, PolicyError};
use crate::ttc::{softmax_top2_margin, LoopedStepConfig, LoopedStepReport};

/// Maximum per-head dimension supported on the stack (`hidden / n_heads <= 64`, matching `watt-train`).
pub const DELTANET_MAX_HEAD_DIM: usize = 64;
/// Maximum Sparse MoE expert count supported on the stack (`2..=16`).
pub const DELTANET_MAX_MOE_EXPERTS: usize = 16;
/// Maximum Sliding-Window Attention KV ring-buffer length (`1..=256`).
pub const DELTANET_MAX_ATTN_WINDOW: usize = 256;
/// Maximum Short Causal Conv1D kernel width (`2..=8`).
pub const DELTANET_MAX_CONV_K: usize = 8;

#[inline]
fn sigmoid_exact(x: f32) -> f32 {
    let c = x.clamp(-60.0, 60.0);
    1.0 / (1.0 + (-c).exp())
}

#[inline]
fn silu_exact(x: f32) -> f32 {
    x * sigmoid_exact(x)
}

/// Single Gated DeltaNet layer stored in inference-optimal row-major `[out_dim, in_dim]` layout.
#[derive(Debug, Clone, Default)]
pub struct DeltaNetLayer {
    /// `[proj_dim, hidden]` row-major where `proj_dim = 3 * hidden + 2 * n_heads`.
    pub w_in: Vec<f32>,
    /// `[proj_dim]`.
    pub b_in: Vec<f32>,
    /// `[hidden, hidden]` row-major.
    pub w_out: Vec<f32>,
    /// `[hidden]`.
    pub b_out: Vec<f32>,
}

/// Single Sliding-Window Attention (SWA) layer in row-major `[out_dim, in_dim]` layout (`v0.9.4`).
#[derive(Debug, Clone)]
pub struct SwaLayer {
    /// `[3 * hidden, hidden]` row-major (packed `[Q, K, V]`).
    pub qkv_w: Vec<f32>,
    /// `[3 * hidden]`.
    pub qkv_b: Vec<f32>,
    /// `[hidden, hidden]` row-major.
    pub w_out: Vec<f32>,
    /// `[hidden]`.
    pub b_out: Vec<f32>,
}

/// Single Sparse MoE FFN 2-layer SiLU expert (`v0.9.4`).
#[derive(Debug, Clone)]
pub struct MoeExpert {
    /// `[moe_ff, hidden]` row-major.
    pub w1: Vec<f32>,
    /// `[moe_ff]`.
    pub b1: Vec<f32>,
    /// `[hidden, moe_ff]` row-major.
    pub w2: Vec<f32>,
    /// `[hidden]`.
    pub b2: Vec<f32>,
}

/// Sparse MoE FFN block (`router` + `E` routed experts + optional always-on shared expert, `v0.9.4+`).
#[derive(Debug, Clone)]
pub struct MoeFfn {
    /// `[n_experts, hidden]` row-major.
    pub router_w: Vec<f32>,
    /// `[n_experts]`.
    pub router_b: Vec<f32>,
    pub experts: Vec<MoeExpert>,
    /// Optional always-on shared expert (`v0.9.5`: `y_shared + sum_k g_k * y_k`).
    pub shared: Option<MoeExpert>,
    pub moe_ff: usize,
    pub top_k: usize,
}

/// Depthwise Short Causal Conv1D layer (`k=2..=8`, pre-mixer residual with SiLU, `v0.9.5`).
#[derive(Debug, Clone)]
pub struct Conv1dLayer {
    /// `[kernel, hidden]` row-major (`w[0]` = oldest tap `t-(k-1)`, `w[k-1]` = current tap `t`).
    pub weight: Vec<f32>,
    /// `[hidden]`.
    pub bias: Vec<f32>,
    pub kernel: usize,
}

/// Per-Layer Lookup Embedding (`PLE`) table + projection (`v0.9.5`).
#[derive(Debug, Clone)]
pub struct PleLayer {
    /// `[vocab, dim]` row-major embedding table.
    pub table: Vec<f32>,
    /// `[hidden, dim]` row-major (transposed from `[dim, hidden]` at load).
    pub proj_w: Vec<f32>,
    /// `[hidden]`.
    pub proj_b: Vec<f32>,
    pub vocab: usize,
    pub dim: usize,
}

/// Encoder-Free Tiny Multimodal Projection (`hMLP` input branch, `v0.9.5`).
#[derive(Debug, Clone)]
pub struct MultimodalProj {
    pub mm_dim: usize,
    pub mm_hidden: usize,
    /// `[mm_hidden, mm_dim]` row-major.
    pub w1: Vec<f32>,
    /// `[mm_hidden]`.
    pub b1: Vec<f32>,
    /// `[hidden, mm_hidden]` row-major.
    pub w2: Vec<f32>,
    /// `[hidden]`.
    pub b2: Vec<f32>,
}

/// Reusable zero-allocation recurrent state + SWA KV ring buffers + Conv1D shift buffer + MoE/MM scratch.
#[derive(Debug, Clone)]
pub struct DeltaNetState {
    /// Associative key-value matrix memory `[num_layers * n_heads * head_dim * head_dim]`.
    pub s: Vec<f32>,
    /// Current trunk hidden vector `[hidden]`.
    pub x: Vec<f32>,
    /// Scratch buffer for `in_proj` / `qkv` `[3 * hidden + 2 * n_heads]`.
    pub proj: Vec<f32>,
    /// Scratch buffer for multi-head attention output `[hidden]`.
    pub o: Vec<f32>,
    /// Per-SWA-layer causal K ring buffer `[num_swa_layers * attn_window * hidden]`.
    pub swa_k: Vec<f32>,
    /// Per-SWA-layer causal V ring buffer `[num_swa_layers * attn_window * hidden]`.
    pub swa_v: Vec<f32>,
    /// Next write slot per SWA layer (`0..attn_window`).
    pub swa_pos: Vec<usize>,
    /// Current valid entries per SWA layer (`0..=attn_window`).
    pub swa_len: Vec<usize>,
    /// Layer index -> SWA slot mapping (`usize::MAX` for non-SWA layers).
    pub swa_slot_map: Vec<usize>,
    /// Configured sliding-window length (`0` when no SWA layers).
    pub swa_window: usize,
    /// Per-layer causal Conv1D shift buffer `[num_layers * (conv_k - 1) * hidden]`.
    pub conv_buf: Vec<f32>,
    /// Preallocated Conv1D output scratch `[hidden]`.
    pub conv_tmp: Vec<f32>,
    /// Configured Conv1D kernel width (`0` when disabled).
    pub conv_kernel: usize,
    /// Preallocated MoE expert hidden scratch `[moe_ff]`.
    pub moe_hidden: Vec<f32>,
    /// Preallocated MoE expert output scratch `[hidden]`.
    pub moe_out: Vec<f32>,
    /// Preallocated MoE weighted residual accumulator `[hidden]`.
    pub moe_acc: Vec<f32>,
    /// Preallocated Multimodal hMLP hidden scratch `[mm_hidden]`.
    pub mm_buf: Vec<f32>,
    pub num_layers: usize,
    pub hidden: usize,
    pub n_heads: usize,
}

impl DeltaNetState {
    /// Allocate a zero-initialized [`DeltaNetState`] sized for `(num_layers, hidden, n_heads)`
    /// (pure DeltaNet without SWA/Conv/MoE/MM scratch).
    #[must_use]
    pub fn with_dims(num_layers: usize, hidden: usize, n_heads: usize) -> Self {
        let head_dim = hidden.checked_div(n_heads).unwrap_or(0);
        let proj_dim = 3 * hidden + 2 * n_heads;
        Self {
            s: vec![0.0f32; num_layers * n_heads * head_dim * head_dim],
            x: vec![0.0f32; hidden],
            proj: vec![0.0f32; proj_dim],
            o: vec![0.0f32; hidden],
            swa_k: Vec::new(),
            swa_v: Vec::new(),
            swa_pos: Vec::new(),
            swa_len: Vec::new(),
            swa_slot_map: vec![usize::MAX; num_layers],
            swa_window: 0,
            conv_buf: Vec::new(),
            conv_tmp: Vec::new(),
            conv_kernel: 0,
            moe_hidden: Vec::new(),
            moe_out: Vec::new(),
            moe_acc: Vec::new(),
            mm_buf: Vec::new(),
            num_layers,
            hidden,
            n_heads,
        }
    }

    /// Allocate a zero-initialized [`DeltaNetState`] sized for `policy` (including SWA KV ring
    /// buffers, Conv1D shift buffers, Sparse MoE, and Multimodal scratch so live `step()` performs
    /// `0` heap allocations).
    #[must_use]
    pub fn for_policy(policy: &DeltaNetPolicy) -> Self {
        let schedule = policy.layer_schedule();
        let mut st = Self::with_dims(schedule.len(), policy.hidden, policy.n_heads);
        let mut num_swa = 0usize;
        for (slot, &l) in schedule.iter().enumerate() {
            if policy.swa_layers.get(l).is_some_and(Option::is_some) {
                st.swa_slot_map[slot] = num_swa;
                num_swa += 1;
            }
        }
        if num_swa > 0 && policy.attn_window > 0 {
            let cap = num_swa * policy.attn_window * policy.hidden;
            st.swa_k = vec![0.0f32; cap];
            st.swa_v = vec![0.0f32; cap];
            st.swa_pos = vec![0usize; num_swa];
            st.swa_len = vec![0usize; num_swa];
            st.swa_window = policy.attn_window;
        }
        if policy.conv_kernel >= 2 {
            let taps = policy.conv_kernel - 1;
            st.conv_buf = vec![0.0f32; schedule.len() * taps * policy.hidden];
            st.conv_tmp = vec![0.0f32; policy.hidden];
            st.conv_kernel = policy.conv_kernel;
        }
        if policy.moe_experts > 0 && policy.moe_ff > 0 {
            st.moe_hidden = vec![0.0f32; policy.moe_ff];
            st.moe_out = vec![0.0f32; policy.hidden];
            st.moe_acc = vec![0.0f32; policy.hidden];
        }
        if let Some(ref mm) = policy.mm_proj {
            st.mm_buf = vec![0.0f32; mm.mm_hidden];
        }
        st
    }

    /// Reset all recurrent matrix states, hidden activations, SWA KV ring buffers, and Conv1D
    /// shift buffers to empty (`0` allocs).
    #[inline]
    pub fn reset(&mut self) {
        self.s.fill(0.0);
        self.x.fill(0.0);
        self.swa_pos.fill(0);
        self.swa_len.fill(0);
        self.conv_buf.fill(0.0);
    }
}

/// Complete Gated DeltaNet (+ optional 3:1 Hybrid SWA, Shared+Routed Sparse MoE FFN, Middle-Only
/// Looped Recurrence, Short Causal Conv1D, Per-Layer Lookup Embeddings, and Multimodal hMLP branch)
/// multi-head actor-critic policy (`0` external deps, `0` allocs on step).
#[derive(Debug, Clone)]
pub struct DeltaNetPolicy {
    pub obs_dim: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub num_layers: usize,
    pub symlog_critic: bool,
    pub critic_bins: usize,
    /// Optional schema hash from SafeTensors `__metadata__` (`0` if absent).
    pub schema_hash: u64,
    /// 3:1 Hybrid Sliding-Window Attention stride (`0` = pure DeltaNet; layer `l` is SWA iff `(l + 1) % attn_every == 0`).
    pub attn_every: usize,
    /// Sliding-Window Attention KV window length (`0` when disabled, else `1..=256`).
    pub attn_window: usize,
    /// Sparse MoE FFN expert count (`0` when disabled, else `2..=16`).
    pub moe_experts: usize,
    /// Sparse MoE FFN top-K active experts (`0` when disabled, else `1..=moe_experts`).
    pub moe_top_k: usize,
    /// Sparse MoE FFN inner dimension (`0` when disabled).
    pub moe_ff: usize,
    /// Whether each MoE layer also includes an always-on shared expert (`v0.9.5`).
    pub moe_shared_expert: bool,
    /// Middle-only looped recurrence start layer (inclusive, `v0.9.5`).
    pub loop_start: usize,
    /// Middle-only looped recurrence end layer (exclusive, `v0.9.5`).
    pub loop_end: usize,
    /// Middle-only looped recurrence pass count (`<= 1` = disabled, `v0.9.5`).
    pub loop_count: usize,
    /// Short Causal Conv1D kernel width (`0` = disabled, else `2..=8`, `v0.9.5`).
    pub conv_kernel: usize,
    /// Per-Layer Lookup Embedding vocabulary size (`0` = disabled, `v0.9.5`).
    pub ple_vocab: usize,
    /// Per-Layer Lookup Embedding dimension (`0` = disabled, `v0.9.5`).
    pub ple_dim: usize,
    /// Multimodal hMLP input slice width (`0` = disabled; splits `obs[obs_dim - mm_dim..obs_dim]`, `v0.9.5`).
    pub mm_dim: usize,
    /// Multimodal hMLP inner dimension (`0` = disabled, `v0.9.5`).
    pub mm_hidden: usize,
    /// `[hidden, obs_dim - mm_dim]` row-major.
    pub enc_w: Vec<f32>,
    /// `[hidden]`.
    pub enc_b: Vec<f32>,
    /// Optional Encoder-Free Tiny Multimodal hMLP branch (`v0.9.5`).
    pub mm_proj: Option<MultimodalProj>,
    pub layers: Vec<DeltaNetLayer>,
    /// Optional per-layer Sliding-Window Attention weights (`Some` on SWA layers, `None` on DeltaNet layers).
    pub swa_layers: Vec<Option<SwaLayer>>,
    /// Optional per-layer Sparse MoE FFN weights (`Some` on every layer when `moe_experts > 0`).
    pub moe_layers: Vec<Option<MoeFfn>>,
    /// Optional per-layer Short Causal Conv1D weights (`Some` on every layer when `conv_kernel >= 2`).
    pub conv_layers: Vec<Option<Conv1dLayer>>,
    /// Optional per-layer Lookup Embeddings (`Some` on every layer when `ple_vocab > 0`).
    pub ple_layers: Vec<Option<PleLayer>>,
    /// Multi-head actor projections (`[num_actions, hidden]` row-major).
    pub heads: Vec<DecisionHead>,
    /// `[critic_bins, hidden]` row-major.
    pub critic_w: Vec<f32>,
    /// `[critic_bins]`.
    pub critic_b: Vec<f32>,
    /// Universal event-token embeddings (`event_tokens="1"`, `v0.10.0`); see
    /// [`crate::events`] and [`Self::step_event`].
    pub event: Option<crate::events::EventEmbeddings>,
    /// Learned halting (PonderNet, `halting="pondernet"`, `v0.10.0`): replaces the hand
    /// margin threshold in [`Self::step_looped`].
    pub halting: Option<HaltingHead>,
    /// Value-of-deliberation head (`v0.10.0`): [`Self::should_deliberate`] replaces the hand
    /// System-2 trigger.
    pub vod: Option<ScalarHead>,
}

/// A learned scalar readout `w·x + b` over the trunk state.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarHead {
    /// `[hidden]`.
    pub w: Vec<f32>,
    pub b: f32,
    /// Decision threshold carried in metadata (`halt_threshold` / `vod_cost`).
    pub threshold: f32,
}

impl ScalarHead {
    #[inline]
    #[must_use]
    pub fn eval(&self, x: &[f32]) -> f32 {
        self.w.iter().zip(x).map(|(w, v)| w * v).sum::<f32>() + self.b
    }
}

/// PonderNet halting: `λ_n = σ(w·h_n + b)`; stop once `1 − Π(1 − λ_j) ≥ threshold` or after
/// `max_steps` passes.
#[derive(Debug, Clone, PartialEq)]
pub struct HaltingHead {
    pub head: ScalarHead,
    pub max_steps: u8,
}

impl DeltaNetPolicy {
    /// Predicted value of one more deliberation step for the current state (`None` without a
    /// value-of-deliberation head).
    #[must_use]
    pub fn value_of_deliberation(&self, state: &DeltaNetState) -> Option<f32> {
        self.vod.as_ref().map(|h| h.eval(&state.x[..self.hidden]))
    }

    /// `true` when the learned value of deliberation exceeds its cost (`vod_cost`). Without the
    /// head this is `false`; callers keep their own trigger.
    #[must_use]
    pub fn should_deliberate(&self, state: &DeltaNetState) -> bool {
        self.vod
            .as_ref()
            .is_some_and(|h| h.eval(&state.x[..self.hidden]) > h.threshold)
    }

    /// Per-head dimension (`hidden / n_heads`).
    #[inline]
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.hidden / self.n_heads
    }

    /// Per-layer projection width (`3 * hidden + 2 * n_heads`).
    #[inline]
    #[must_use]
    pub fn proj_dim(&self) -> usize {
        3 * self.hidden + 2 * self.n_heads
    }

    /// Allocate a matching reusable [`DeltaNetState`] (including SWA KV ring & MoE scratch).
    #[must_use]
    pub fn new_state(&self) -> DeltaNetState {
        DeltaNetState::for_policy(self)
    }

    /// Quick sniff check for `watt-train` `deltanet-safetensors` payloads (no allocations).
    #[must_use]
    pub fn looks_like_safetensors(bytes: &[u8]) -> bool {
        if bytes.len() < 16 {
            return false;
        }
        let header_len = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) as usize;
        if !(2..=16 * 1024 * 1024).contains(&header_len) {
            return false;
        }
        if 8usize.saturating_add(header_len) > bytes.len() {
            return false;
        }
        let Ok(hdr) = std::str::from_utf8(&bytes[8..8 + header_len]) else {
            return false;
        };
        let trimmed = hdr.trim_start();
        trimmed.starts_with('{')
            && trimmed.contains("\"__metadata__\"")
            && trimmed.contains("\"deltanet\"")
    }

    /// Load a `watt-train` `deltanet-safetensors` checkpoint (`format: "deltanet-safetensors"`).
    ///
    /// Transposes weight matrices from `[in_dim, out_dim]` to `[out_dim, in_dim]` once at load
    /// time so every live inference step runs contiguous 4-row FMA dot products with `0` allocs.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let (parsed, data_blob) = split_safetensors(bytes)?;
        if parsed.meta.get("arch").map(String::as_str) != Some("deltanet") {
            return Err(PolicyError::InvalidShape(format!(
                "safetensors __metadata__.arch is not 'deltanet' (got {:?})",
                parsed.meta.get("arch")
            )));
        }

        let obs_dim = parse_meta_usize(&parsed.meta, "obs_dim")?;
        let hidden = parse_meta_usize(&parsed.meta, "hidden")?;
        let n_heads = parse_meta_usize(&parsed.meta, "n_heads")?;
        let num_layers = parse_meta_usize(&parsed.meta, "layers")?;
        if obs_dim == 0 || hidden == 0 || n_heads == 0 || num_layers == 0 {
            return Err(PolicyError::InvalidShape(
                "deltanet obs_dim, hidden, n_heads, and layers must be > 0".into(),
            ));
        }
        if !hidden.is_multiple_of(n_heads) {
            return Err(PolicyError::InvalidShape(format!(
                "deltanet hidden ({hidden}) must be divisible by n_heads ({n_heads})"
            )));
        }
        let head_dim = hidden / n_heads;
        if head_dim > DELTANET_MAX_HEAD_DIM {
            return Err(PolicyError::InvalidShape(format!(
                "deltanet head_dim ({head_dim}) > max {DELTANET_MAX_HEAD_DIM}"
            )));
        }
        let symlog_critic = parsed
            .meta
            .get("symlog_critic")
            .is_some_and(|v| v == "true");
        let critic_bins = parsed
            .meta
            .get("critic_bins")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if symlog_critic { 41 } else { 1 });
        let schema_hash = parsed
            .meta
            .get("schema_hash")
            .map(|s| parse_hex_or_dec_u64(s))
            .unwrap_or(0);
        let attn_every = parsed
            .meta
            .get("attn_every")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let attn_window = if attn_every > 0 {
            let w = parsed
                .meta
                .get("attn_window")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64);
            if !(1..=DELTANET_MAX_ATTN_WINDOW).contains(&w) {
                return Err(PolicyError::InvalidShape(format!(
                    "deltanet attn_window ({w}) must be in 1..={DELTANET_MAX_ATTN_WINDOW}"
                )));
            }
            w
        } else {
            0
        };
        let moe_experts = parsed
            .meta
            .get("moe_experts")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let (moe_top_k, moe_ff) = if moe_experts > 0 {
            if !(2..=DELTANET_MAX_MOE_EXPERTS).contains(&moe_experts) {
                return Err(PolicyError::InvalidShape(format!(
                    "deltanet moe_experts ({moe_experts}) must be in 2..={DELTANET_MAX_MOE_EXPERTS}"
                )));
            }
            let top_k = parsed
                .meta
                .get("moe_top_k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, moe_experts);
            let ff = parsed
                .meta
                .get("moe_ff")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or_else(|| (hidden / 2).max(16));
            if ff == 0 {
                return Err(PolicyError::InvalidShape(
                    "deltanet moe_ff must be > 0".into(),
                ));
            }
            (top_k, ff)
        } else {
            (0, 0)
        };
        let moe_shared_expert = moe_experts > 0
            && parsed
                .meta
                .get("moe_shared_expert")
                .is_some_and(|v| v == "true" || v == "1");
        let loop_count = parsed
            .meta
            .get("loop_count")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        let (loop_start, loop_end) = if loop_count > 1 {
            let ls = parsed
                .meta
                .get("loop_start")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let le = parsed
                .meta
                .get("loop_end")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(num_layers);
            if ls >= le || le > num_layers {
                return Err(PolicyError::InvalidShape(format!(
                    "deltanet invalid loop range {ls}..{le} for layers={num_layers}"
                )));
            }
            (ls, le)
        } else {
            (0, 0)
        };
        let conv_kernel = parsed
            .meta
            .get("conv_kernel")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        if conv_kernel > 0 && !(2..=DELTANET_MAX_CONV_K).contains(&conv_kernel) {
            return Err(PolicyError::InvalidShape(format!(
                "deltanet conv_kernel ({conv_kernel}) must be 0 or in 2..={DELTANET_MAX_CONV_K}"
            )));
        }
        let ple_vocab = parsed
            .meta
            .get("ple_vocab")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let ple_dim = if ple_vocab > 0 {
            let d = parsed
                .meta
                .get("ple_dim")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(16);
            if d == 0 {
                return Err(PolicyError::InvalidShape(
                    "deltanet ple_dim must be > 0".into(),
                ));
            }
            d
        } else {
            0
        };
        let mm_dim = parsed
            .meta
            .get("mm_dim")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let (mm_hidden, mm_proj) = if mm_dim > 0 {
            if mm_dim >= obs_dim {
                return Err(PolicyError::InvalidShape(format!(
                    "deltanet mm_dim ({mm_dim}) must be < obs_dim ({obs_dim})"
                )));
            }
            let mh = parsed
                .meta
                .get("mm_hidden")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or_else(|| (hidden / 2).max(32));
            let w1_raw =
                read_f32_tensor(&parsed.tensors, data_blob, "mm.w1.weight", &[mm_dim, mh])?;
            let b1 = read_f32_tensor(&parsed.tensors, data_blob, "mm.w1.bias", &[mh])?;
            let w2_raw =
                read_f32_tensor(&parsed.tensors, data_blob, "mm.w2.weight", &[mh, hidden])?;
            let b2 = read_f32_tensor(&parsed.tensors, data_blob, "mm.w2.bias", &[hidden])?;
            (
                mh,
                Some(MultimodalProj {
                    mm_dim,
                    mm_hidden: mh,
                    w1: transpose_2d(&w1_raw, mm_dim, mh),
                    b1,
                    w2: transpose_2d(&w2_raw, mh, hidden),
                    b2,
                }),
            )
        } else {
            (0, None)
        };

        let proj_dim = 3 * hidden + 2 * n_heads;
        let tab_dim = obs_dim - mm_dim;

        let enc_w_raw =
            read_f32_tensor(&parsed.tensors, data_blob, "enc.weight", &[tab_dim, hidden])?;
        let enc_b = read_f32_tensor(&parsed.tensors, data_blob, "enc.bias", &[hidden])?;
        let enc_w = transpose_2d(&enc_w_raw, tab_dim, hidden);

        let mut layers = Vec::with_capacity(num_layers);
        let mut swa_layers = if attn_every > 0 {
            Vec::with_capacity(num_layers)
        } else {
            Vec::new()
        };
        let mut moe_layers = if moe_experts > 0 {
            Vec::with_capacity(num_layers)
        } else {
            Vec::new()
        };
        let mut conv_layers = if conv_kernel >= 2 {
            Vec::with_capacity(num_layers)
        } else {
            Vec::new()
        };
        let mut ple_layers = if ple_vocab > 0 {
            Vec::with_capacity(num_layers)
        } else {
            Vec::new()
        };

        for l in 0..num_layers {
            let is_swa = attn_every > 0 && (l + 1).is_multiple_of(attn_every);
            if is_swa {
                let qkv_w_raw = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.attn.qkv.weight"),
                    &[hidden, 3 * hidden],
                )?;
                let qkv_b = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.attn.qkv.bias"),
                    &[3 * hidden],
                )?;
                let w_out_raw = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.attn.out_proj.weight"),
                    &[hidden, hidden],
                )?;
                let b_out = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.attn.out_proj.bias"),
                    &[hidden],
                )?;
                layers.push(DeltaNetLayer::default());
                swa_layers.push(Some(SwaLayer {
                    qkv_w: transpose_2d(&qkv_w_raw, hidden, 3 * hidden),
                    qkv_b,
                    w_out: transpose_2d(&w_out_raw, hidden, hidden),
                    b_out,
                }));
            } else {
                let w_in_raw = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.in_proj.weight"),
                    &[hidden, proj_dim],
                )?;
                let b_in = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.in_proj.bias"),
                    &[proj_dim],
                )?;
                let w_out_raw = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.out_proj.weight"),
                    &[hidden, hidden],
                )?;
                let b_out = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.out_proj.bias"),
                    &[hidden],
                )?;
                layers.push(DeltaNetLayer {
                    w_in: transpose_2d(&w_in_raw, hidden, proj_dim),
                    b_in,
                    w_out: transpose_2d(&w_out_raw, hidden, hidden),
                    b_out,
                });
                if attn_every > 0 {
                    swa_layers.push(None);
                }
            }

            if moe_experts > 0 {
                let router_w_raw = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.moe.router.weight"),
                    &[hidden, moe_experts],
                )?;
                let router_b = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.moe.router.bias"),
                    &[moe_experts],
                )?;
                let mut experts = Vec::with_capacity(moe_experts);
                for e in 0..moe_experts {
                    let w1_raw = read_f32_tensor(
                        &parsed.tensors,
                        data_blob,
                        &format!("layers.{l}.moe.experts.{e}.w1.weight"),
                        &[hidden, moe_ff],
                    )?;
                    let b1 = read_f32_tensor(
                        &parsed.tensors,
                        data_blob,
                        &format!("layers.{l}.moe.experts.{e}.w1.bias"),
                        &[moe_ff],
                    )?;
                    let w2_raw = read_f32_tensor(
                        &parsed.tensors,
                        data_blob,
                        &format!("layers.{l}.moe.experts.{e}.w2.weight"),
                        &[moe_ff, hidden],
                    )?;
                    let b2 = read_f32_tensor(
                        &parsed.tensors,
                        data_blob,
                        &format!("layers.{l}.moe.experts.{e}.w2.bias"),
                        &[hidden],
                    )?;
                    experts.push(MoeExpert {
                        w1: transpose_2d(&w1_raw, hidden, moe_ff),
                        b1,
                        w2: transpose_2d(&w2_raw, moe_ff, hidden),
                        b2,
                    });
                }
                let shared = if moe_shared_expert {
                    let sw1_raw = read_f32_tensor(
                        &parsed.tensors,
                        data_blob,
                        &format!("layers.{l}.moe.shared.w1.weight"),
                        &[hidden, moe_ff],
                    )?;
                    let sb1 = read_f32_tensor(
                        &parsed.tensors,
                        data_blob,
                        &format!("layers.{l}.moe.shared.w1.bias"),
                        &[moe_ff],
                    )?;
                    let sw2_raw = read_f32_tensor(
                        &parsed.tensors,
                        data_blob,
                        &format!("layers.{l}.moe.shared.w2.weight"),
                        &[moe_ff, hidden],
                    )?;
                    let sb2 = read_f32_tensor(
                        &parsed.tensors,
                        data_blob,
                        &format!("layers.{l}.moe.shared.w2.bias"),
                        &[hidden],
                    )?;
                    Some(MoeExpert {
                        w1: transpose_2d(&sw1_raw, hidden, moe_ff),
                        b1: sb1,
                        w2: transpose_2d(&sw2_raw, moe_ff, hidden),
                        b2: sb2,
                    })
                } else {
                    None
                };
                moe_layers.push(Some(MoeFfn {
                    router_w: transpose_2d(&router_w_raw, hidden, moe_experts),
                    router_b,
                    experts,
                    shared,
                    moe_ff,
                    top_k: moe_top_k,
                }));
            }

            if conv_kernel >= 2 {
                let weight = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.conv.weight"),
                    &[conv_kernel, hidden],
                )?;
                let bias = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.conv.bias"),
                    &[hidden],
                )?;
                conv_layers.push(Some(Conv1dLayer {
                    weight,
                    bias,
                    kernel: conv_kernel,
                }));
            }

            if ple_vocab > 0 {
                let table = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.ple.table"),
                    &[ple_vocab, ple_dim],
                )?;
                let proj_w_raw = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.ple.proj.weight"),
                    &[ple_dim, hidden],
                )?;
                let proj_b = read_f32_tensor(
                    &parsed.tensors,
                    data_blob,
                    &format!("layers.{l}.ple.proj.bias"),
                    &[hidden],
                )?;
                ple_layers.push(Some(PleLayer {
                    table,
                    proj_w: transpose_2d(&proj_w_raw, ple_dim, hidden),
                    proj_b,
                    vocab: ple_vocab,
                    dim: ple_dim,
                }));
            }
        }

        let heads = read_actor_heads(&parsed, data_blob, hidden)?;
        if heads.is_empty() {
            return Err(PolicyError::InvalidShape(
                "deltanet safetensors missing actor.0.weight".into(),
            ));
        }

        let (critic_w, critic_b) = if parsed.tensors.contains_key("critic.weight") {
            let cw_raw = read_f32_tensor(
                &parsed.tensors,
                data_blob,
                "critic.weight",
                &[hidden, critic_bins],
            )?;
            let cb = read_f32_tensor(&parsed.tensors, data_blob, "critic.bias", &[critic_bins])?;
            (transpose_2d(&cw_raw, hidden, critic_bins), cb)
        } else {
            (Vec::new(), Vec::new())
        };

        let meta_f32 = |k: &str, default: f32| -> f32 {
            parsed
                .meta
                .get(k)
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(default)
        };
        let halting = if parsed.meta.get("halting").map(String::as_str) == Some("pondernet") {
            Some(HaltingHead {
                head: ScalarHead {
                    w: read_f32_tensor(&parsed.tensors, data_blob, "halt.weight", &[hidden, 1])?,
                    b: read_f32_tensor(&parsed.tensors, data_blob, "halt.bias", &[1])?[0],
                    threshold: meta_f32("halt_threshold", 0.5),
                },
                max_steps: parsed
                    .meta
                    .get("halt_max_steps")
                    .and_then(|v| v.parse::<u8>().ok())
                    .unwrap_or(4)
                    .clamp(1, 8),
            })
        } else {
            None
        };
        let vod = if parsed.tensors.contains_key("vod.weight") {
            Some(ScalarHead {
                w: read_f32_tensor(&parsed.tensors, data_blob, "vod.weight", &[hidden, 1])?,
                b: read_f32_tensor(&parsed.tensors, data_blob, "vod.bias", &[1])?[0],
                threshold: meta_f32("vod_cost", 0.0),
            })
        } else {
            None
        };
        let event = read_event_tensors(&parsed, data_blob, hidden)?;

        Ok(Self {
            obs_dim,
            hidden,
            n_heads,
            num_layers,
            symlog_critic,
            critic_bins,
            schema_hash,
            attn_every,
            attn_window,
            moe_experts,
            moe_top_k,
            moe_ff,
            moe_shared_expert,
            loop_start,
            loop_end,
            loop_count,
            conv_kernel,
            ple_vocab,
            ple_dim,
            mm_dim,
            mm_hidden,
            enc_w,
            enc_b,
            mm_proj,
            layers,
            swa_layers,
            moe_layers,
            conv_layers,
            ple_layers,
            heads,
            critic_w,
            critic_b,
            event,
            halting,
            vod,
        })
    }

    /// Serialize this [`DeltaNetPolicy`] back to canonical `watt-train` `deltanet-safetensors` bytes.
    #[must_use]
    pub fn to_safetensors_bytes(&self) -> Vec<u8> {
        let pd = self.proj_dim();
        let tab_dim = self.obs_dim.saturating_sub(self.mm_dim);
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        tensors.push((
            "enc.weight".into(),
            vec![tab_dim, self.hidden],
            transpose_2d(&self.enc_w, self.hidden, tab_dim),
        ));
        tensors.push(("enc.bias".into(), vec![self.hidden], self.enc_b.clone()));
        if let Some(ref mm) = self.mm_proj {
            tensors.push((
                "mm.w1.weight".into(),
                vec![mm.mm_dim, mm.mm_hidden],
                transpose_2d(&mm.w1, mm.mm_hidden, mm.mm_dim),
            ));
            tensors.push(("mm.w1.bias".into(), vec![mm.mm_hidden], mm.b1.clone()));
            tensors.push((
                "mm.w2.weight".into(),
                vec![mm.mm_hidden, self.hidden],
                transpose_2d(&mm.w2, self.hidden, mm.mm_hidden),
            ));
            tensors.push(("mm.w2.bias".into(), vec![self.hidden], mm.b2.clone()));
        }
        for l in 0..self.num_layers {
            if let Some(swa) = self.swa_layers.get(l).and_then(Option::as_ref) {
                tensors.push((
                    format!("layers.{l}.attn.qkv.weight"),
                    vec![self.hidden, 3 * self.hidden],
                    transpose_2d(&swa.qkv_w, 3 * self.hidden, self.hidden),
                ));
                tensors.push((
                    format!("layers.{l}.attn.qkv.bias"),
                    vec![3 * self.hidden],
                    swa.qkv_b.clone(),
                ));
                tensors.push((
                    format!("layers.{l}.attn.out_proj.weight"),
                    vec![self.hidden, self.hidden],
                    transpose_2d(&swa.w_out, self.hidden, self.hidden),
                ));
                tensors.push((
                    format!("layers.{l}.attn.out_proj.bias"),
                    vec![self.hidden],
                    swa.b_out.clone(),
                ));
            } else {
                let blk = &self.layers[l];
                tensors.push((
                    format!("layers.{l}.in_proj.weight"),
                    vec![self.hidden, pd],
                    transpose_2d(&blk.w_in, pd, self.hidden),
                ));
                tensors.push((
                    format!("layers.{l}.in_proj.bias"),
                    vec![pd],
                    blk.b_in.clone(),
                ));
                tensors.push((
                    format!("layers.{l}.out_proj.weight"),
                    vec![self.hidden, self.hidden],
                    transpose_2d(&blk.w_out, self.hidden, self.hidden),
                ));
                tensors.push((
                    format!("layers.{l}.out_proj.bias"),
                    vec![self.hidden],
                    blk.b_out.clone(),
                ));
            }
            if let Some(moe) = self.moe_layers.get(l).and_then(Option::as_ref) {
                let e_cnt = moe.experts.len();
                tensors.push((
                    format!("layers.{l}.moe.router.weight"),
                    vec![self.hidden, e_cnt],
                    transpose_2d(&moe.router_w, e_cnt, self.hidden),
                ));
                tensors.push((
                    format!("layers.{l}.moe.router.bias"),
                    vec![e_cnt],
                    moe.router_b.clone(),
                ));
                for (e, exp) in moe.experts.iter().enumerate() {
                    tensors.push((
                        format!("layers.{l}.moe.experts.{e}.w1.weight"),
                        vec![self.hidden, moe.moe_ff],
                        transpose_2d(&exp.w1, moe.moe_ff, self.hidden),
                    ));
                    tensors.push((
                        format!("layers.{l}.moe.experts.{e}.w1.bias"),
                        vec![moe.moe_ff],
                        exp.b1.clone(),
                    ));
                    tensors.push((
                        format!("layers.{l}.moe.experts.{e}.w2.weight"),
                        vec![moe.moe_ff, self.hidden],
                        transpose_2d(&exp.w2, self.hidden, moe.moe_ff),
                    ));
                    tensors.push((
                        format!("layers.{l}.moe.experts.{e}.w2.bias"),
                        vec![self.hidden],
                        exp.b2.clone(),
                    ));
                }
                if let Some(ref sh) = moe.shared {
                    tensors.push((
                        format!("layers.{l}.moe.shared.w1.weight"),
                        vec![self.hidden, moe.moe_ff],
                        transpose_2d(&sh.w1, moe.moe_ff, self.hidden),
                    ));
                    tensors.push((
                        format!("layers.{l}.moe.shared.w1.bias"),
                        vec![moe.moe_ff],
                        sh.b1.clone(),
                    ));
                    tensors.push((
                        format!("layers.{l}.moe.shared.w2.weight"),
                        vec![moe.moe_ff, self.hidden],
                        transpose_2d(&sh.w2, self.hidden, moe.moe_ff),
                    ));
                    tensors.push((
                        format!("layers.{l}.moe.shared.w2.bias"),
                        vec![self.hidden],
                        sh.b2.clone(),
                    ));
                }
            }
            if let Some(conv) = self.conv_layers.get(l).and_then(Option::as_ref) {
                tensors.push((
                    format!("layers.{l}.conv.weight"),
                    vec![conv.kernel, self.hidden],
                    conv.weight.clone(),
                ));
                tensors.push((
                    format!("layers.{l}.conv.bias"),
                    vec![self.hidden],
                    conv.bias.clone(),
                ));
            }
            if let Some(ple) = self.ple_layers.get(l).and_then(Option::as_ref) {
                tensors.push((
                    format!("layers.{l}.ple.table"),
                    vec![ple.vocab, ple.dim],
                    ple.table.clone(),
                ));
                tensors.push((
                    format!("layers.{l}.ple.proj.weight"),
                    vec![ple.dim, self.hidden],
                    transpose_2d(&ple.proj_w, self.hidden, ple.dim),
                ));
                tensors.push((
                    format!("layers.{l}.ple.proj.bias"),
                    vec![self.hidden],
                    ple.proj_b.clone(),
                ));
            }
        }
        push_actor_tensors(&mut tensors, &self.heads, self.hidden);
        if !self.critic_w.is_empty() {
            tensors.push((
                "critic.weight".into(),
                vec![self.hidden, self.critic_bins],
                transpose_2d(&self.critic_w, self.critic_bins, self.hidden),
            ));
            tensors.push((
                "critic.bias".into(),
                vec![self.critic_bins],
                self.critic_b.clone(),
            ));
        }

        if let Some(h) = &self.halting {
            tensors.push(("halt.weight".into(), vec![self.hidden, 1], h.head.w.clone()));
            tensors.push(("halt.bias".into(), vec![1], vec![h.head.b]));
        }
        if let Some(v) = &self.vod {
            tensors.push(("vod.weight".into(), vec![self.hidden, 1], v.w.clone()));
            tensors.push(("vod.bias".into(), vec![1], vec![v.b]));
        }
        if let Some(ev) = &self.event {
            push_event_tensors(&mut tensors, ev);
        }

        let mut hdr = String::with_capacity(512);
        let _ = write!(
            hdr,
            "{{\"__metadata__\":{{\"arch\":\"deltanet\",\"obs_dim\":\"{}\",\"hidden\":\"{}\",\"n_heads\":\"{}\",\"layers\":\"{}\",\"symlog_critic\":\"{}\",\"critic_bins\":\"{}\"",
            self.obs_dim,
            self.hidden,
            self.n_heads,
            self.num_layers,
            self.symlog_critic,
            self.critic_bins
        );
        if self.schema_hash != 0 {
            let _ = write!(hdr, ",\"schema_hash\":\"0x{:016x}\"", self.schema_hash);
        }
        if self.moe_experts > 0 {
            let _ = write!(
                hdr,
                ",\"moe_experts\":\"{}\",\"moe_top_k\":\"{}\",\"moe_ff\":\"{}\"",
                self.moe_experts, self.moe_top_k, self.moe_ff
            );
            if self.moe_shared_expert {
                hdr.push_str(",\"moe_shared_expert\":\"true\"");
            }
        }
        if self.attn_every > 0 {
            let _ = write!(
                hdr,
                ",\"attn_every\":\"{}\",\"attn_window\":\"{}\"",
                self.attn_every, self.attn_window
            );
        }
        if self.loop_count > 1 {
            let _ = write!(
                hdr,
                ",\"loop_start\":\"{}\",\"loop_end\":\"{}\",\"loop_count\":\"{}\"",
                self.loop_start, self.loop_end, self.loop_count
            );
        }
        if self.conv_kernel >= 2 {
            let _ = write!(hdr, ",\"conv_kernel\":\"{}\"", self.conv_kernel);
        }
        if self.ple_vocab > 0 {
            let _ = write!(
                hdr,
                ",\"ple_vocab\":\"{}\",\"ple_dim\":\"{}\"",
                self.ple_vocab, self.ple_dim
            );
        }
        if self.mm_dim > 0 {
            let _ = write!(
                hdr,
                ",\"mm_dim\":\"{}\",\"mm_hidden\":\"{}\"",
                self.mm_dim, self.mm_hidden
            );
        }
        if let Some(h) = &self.halting {
            let _ = write!(
                hdr,
                ",\"halting\":\"pondernet\",\"halt_max_steps\":\"{}\",\"halt_threshold\":\"{}\"",
                h.max_steps, h.head.threshold
            );
        }
        if let Some(v) = &self.vod {
            let _ = write!(hdr, ",\"vod_cost\":\"{}\"", v.threshold);
        }
        push_head_meta(&mut hdr, &self.heads);
        if let Some(ev) = &self.event {
            push_event_meta(&mut hdr, ev);
        }
        serialize_safetensors(hdr, &tensors)
    }

    /// Advance the shared Gated DeltaNet trunk by ONE step (`ple_id = 0`, `0` heap allocations).
    #[inline]
    pub fn step_trunk(&self, obs: &[f32], state: &mut DeltaNetState) {
        self.step_trunk_with_ple(obs, 0, state);
    }

    /// Advance the shared trunk by ONE step with an explicit Per-Layer Lookup Embedding ID
    /// (`ple_id`, e.g. `tenant_id`), honoring optional Multimodal hMLP input branch, Middle-Only
    /// Looped Recurrence (`loop_start..loop_end` × `loop_count`), Short Causal Conv1D, 3:1 Hybrid
    /// SWA, and Shared+Routed Sparse MoE FFN (`0` heap allocations).
    #[inline]
    pub fn step_trunk_with_ple(&self, obs: &[f32], ple_id: usize, state: &mut DeltaNetState) {
        self.encode(obs, state);
        self.run_schedule(ple_id, state);
    }

    /// Linear feature encoder (+ optional Multimodal hMLP branch) into `state.x`.
    #[inline]
    fn encode(&self, obs: &[f32], state: &mut DeltaNetState) {
        let h_dim = self.hidden;
        let o_dim = self.obs_dim;
        let n_heads = self.n_heads;
        let d = h_dim / n_heads;
        let pd = self.proj_dim();

        assert!(
            obs.len() >= o_dim,
            "obs len {} < obs_dim {o_dim}",
            obs.len()
        );
        assert!(
            state.x.len() >= h_dim
                && state.proj.len() >= pd
                && state.o.len() >= h_dim
                && state.s.len() >= self.schedule_len() * n_heads * d * d,
            "DeltaNetState dims smaller than policy dims"
        );
        let obs = &obs[..o_dim];

        // 1. Linear encoder (+ optional Multimodal hMLP branch on obs[obs_dim - mm_dim..obs_dim]).
        let tab_dim = o_dim.saturating_sub(self.mm_dim);
        matvec_fma4(
            &self.enc_w,
            &self.enc_b,
            &obs[..tab_dim],
            h_dim,
            tab_dim,
            &mut state.x[..h_dim],
        );
        if let Some(ref mm) = self.mm_proj {
            let mm_obs = &obs[tab_dim..o_dim];
            let mh = mm.mm_hidden;
            matvec_fma4(
                &mm.w1,
                &mm.b1,
                mm_obs,
                mh,
                mm.mm_dim,
                &mut state.mm_buf[..mh],
            );
            for v in &mut state.mm_buf[..mh] {
                *v = silu_exact(*v);
            }
            matvec_fma4_add(
                &mm.w2,
                &mm.b2,
                &state.mm_buf[..mh],
                h_dim,
                mh,
                &mut state.x[..h_dim],
            );
        }
    }

    /// Advance the trunk by one event (`v0.10.0`): the feature encoder plus the universal
    /// event-token terms ([`crate::events`]), then the layer schedule. Without event
    /// embeddings this equals [`Self::step_trunk`] (`0` heap allocations).
    #[inline]
    pub fn step_event(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut DeltaNetState,
    ) {
        self.encode(obs, state);
        if let Some(e) = &self.event {
            e.add_into(&mut state.x, ev);
        }
        self.run_schedule(0, state);
    }

    #[inline]
    fn run_schedule(&self, ple_id: usize, state: &mut DeltaNetState) {
        // Execute the layer schedule. Each schedule slot (every pass of a looped layer is its own
        // slot) has its own recurrent state, conv taps and attention window (`v0.10.0`), matching
        // watt-train: pass 2 never reads pass 1's state from later timesteps.
        let mut slot = 0usize;
        if self.looping_active() {
            for l in 0..self.loop_start {
                self.run_layer(l, slot, ple_id, state);
                slot += 1;
            }
            for _ in 0..self.loop_count {
                for l in self.loop_start..self.loop_end {
                    self.run_layer(l, slot, ple_id, state);
                    slot += 1;
                }
            }
            for l in self.loop_end..self.num_layers {
                self.run_layer(l, slot, ple_id, state);
                slot += 1;
            }
        } else {
            for l in 0..self.num_layers {
                self.run_layer(l, l, ple_id, state);
            }
        }
    }

    #[inline]
    fn looping_active(&self) -> bool {
        self.loop_count > 1 && self.loop_start < self.loop_end && self.loop_end <= self.num_layers
    }

    /// Number of schedule slots (each looped pass counts; `num_layers` without looping).
    #[must_use]
    pub fn schedule_len(&self) -> usize {
        if self.looping_active() {
            self.num_layers + (self.loop_end - self.loop_start) * (self.loop_count - 1)
        } else {
            self.num_layers
        }
    }

    /// The layer index run at each schedule slot (`num_layers` long without looping).
    #[must_use]
    pub fn layer_schedule(&self) -> Vec<usize> {
        if !self.looping_active() {
            return (0..self.num_layers).collect();
        }
        let mut out: Vec<usize> = (0..self.loop_start).collect();
        for _ in 0..self.loop_count {
            out.extend(self.loop_start..self.loop_end);
        }
        out.extend(self.loop_end..self.num_layers);
        out
    }

    #[inline]
    fn run_layer(&self, l: usize, slot: usize, ple_id: usize, state: &mut DeltaNetState) {
        let h_dim = self.hidden;
        let n_heads = self.n_heads;
        let d = h_dim / n_heads;
        let pd = self.proj_dim();
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let s_stride = d * d;

        let mut q_buf = [0.0f32; DELTANET_MAX_HEAD_DIM];
        let mut k_buf = [0.0f32; DELTANET_MAX_HEAD_DIM];
        let mut sk_buf = [0.0f32; DELTANET_MAX_HEAD_DIM];
        let mut delta_buf = [0.0f32; DELTANET_MAX_HEAD_DIM];
        let mut swa_scores = [0.0f32; DELTANET_MAX_ATTN_WINDOW];
        let mut router_logits = [0.0f32; DELTANET_MAX_MOE_EXPERTS];
        let mut router_probs = [0.0f32; DELTANET_MAX_MOE_EXPERTS];
        let mut topk_idx = [0usize; DELTANET_MAX_MOE_EXPERTS];

        // A. Optional Per-Layer Lookup Embedding (PLE): x_in += table[ple_id % V] @ proj_w + proj_b
        if let Some(ple) = self.ple_layers.get(l).and_then(Option::as_ref) {
            let id = ple_id % ple.vocab;
            let emb = &ple.table[id * ple.dim..(id + 1) * ple.dim];
            matvec_fma4_add(
                &ple.proj_w,
                &ple.proj_b,
                emb,
                h_dim,
                ple.dim,
                &mut state.x[..h_dim],
            );
        }

        // B. Optional Short Causal Conv1D (depthwise k=2..=8, pre-mixer residual with SiLU)
        if let Some(conv) = self.conv_layers.get(l).and_then(Option::as_ref) {
            let k = conv.kernel;
            let taps = k - 1;
            let buf_base = slot * taps * h_dim;
            let layer_buf = &mut state.conv_buf[buf_base..buf_base + taps * h_dim];
            for ch in 0..h_dim {
                let mut c = conv.bias[ch];
                for j in 0..taps {
                    c = conv.weight[j * h_dim + ch].mul_add(layer_buf[j * h_dim + ch], c);
                }
                let x_cur = state.x[ch];
                c = conv.weight[taps * h_dim + ch].mul_add(x_cur, c);
                state.conv_tmp[ch] = x_cur + silu_exact(c);
            }
            // Shift causal history left by 1 and push pre-conv x_in into newest history slot.
            if taps > 1 {
                layer_buf.copy_within(h_dim..taps * h_dim, 0);
            }
            layer_buf[(taps - 1) * h_dim..taps * h_dim].copy_from_slice(&state.x[..h_dim]);
            state.x[..h_dim].copy_from_slice(&state.conv_tmp[..h_dim]);
        }

        // C. Sequence Mixer: 3:1 Hybrid Sliding-Window Attention OR Gated DeltaNet
        if let Some(swa) = self.swa_layers.get(l).and_then(Option::as_ref) {
            let swa_idx = state.swa_slot_map[slot];
            let w_cap = state.swa_window.min(DELTANET_MAX_ATTN_WINDOW);
            let qkv_dim = 3 * h_dim;
            matvec_fma4(
                &swa.qkv_w,
                &swa.qkv_b,
                &state.x[..h_dim],
                qkv_dim,
                h_dim,
                &mut state.proj[..qkv_dim],
            );
            let q_all = &state.proj[..h_dim];
            let k_all = &state.proj[h_dim..2 * h_dim];
            let v_all = &state.proj[2 * h_dim..3 * h_dim];

            let ring_base = swa_idx * w_cap * h_dim;
            let slot = state.swa_pos[swa_idx];
            state.swa_k[ring_base + slot * h_dim..ring_base + (slot + 1) * h_dim]
                .copy_from_slice(k_all);
            state.swa_v[ring_base + slot * h_dim..ring_base + (slot + 1) * h_dim]
                .copy_from_slice(v_all);
            state.swa_pos[swa_idx] = (slot + 1) % w_cap;
            let cur_len = (state.swa_len[swa_idx] + 1).min(w_cap);
            state.swa_len[swa_idx] = cur_len;

            let k_ring = &state.swa_k[ring_base..ring_base + cur_len * h_dim];
            let v_ring = &state.swa_v[ring_base..ring_base + cur_len * h_dim];

            for head in 0..n_heads {
                let h_off = head * d;
                let q_h = &q_all[h_off..h_off + d];
                let mut max_s = f32::NEG_INFINITY;
                for (t, sc) in swa_scores[..cur_len].iter_mut().enumerate() {
                    let k_t = &k_ring[t * h_dim + h_off..t * h_dim + h_off + d];
                    let s = dot_f32_fma8(q_h, k_t) * inv_sqrt_d;
                    *sc = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for sc in &mut swa_scores[..cur_len] {
                    let e = (*sc - max_s).exp();
                    *sc = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e.max(1e-30);
                let o_h = &mut state.o[h_off..h_off + d];
                o_h.fill(0.0);
                for (t, &e) in swa_scores[..cur_len].iter().enumerate() {
                    let w = e * inv_sum;
                    let v_t = &v_ring[t * h_dim + h_off..t * h_dim + h_off + d];
                    for (oj, &vj) in o_h.iter_mut().zip(v_t.iter()) {
                        *oj = w.mul_add(vj, *oj);
                    }
                }
            }

            // Residual output projection: x_mid = x_in + o @ out_proj.weight + out_proj.bias
            matvec_fma4_add(
                &swa.w_out,
                &swa.b_out,
                &state.o[..h_dim],
                h_dim,
                h_dim,
                &mut state.x[..h_dim],
            );
        } else {
            let layer = &self.layers[l];
            matvec_fma4(
                &layer.w_in,
                &layer.b_in,
                &state.x[..h_dim],
                pd,
                h_dim,
                &mut state.proj[..pd],
            );

            for head in 0..n_heads {
                let q_raw = &state.proj[head * d..(head + 1) * d];
                let k_raw = &state.proj[h_dim + head * d..h_dim + (head + 1) * d];
                let v = &state.proj[2 * h_dim + head * d..2 * h_dim + (head + 1) * d];
                let beta = sigmoid_exact(state.proj[3 * h_dim + head]);
                let g = sigmoid_exact(state.proj[3 * h_dim + n_heads + head] + 2.0);

                for i in 0..d {
                    q_buf[i] = q_raw[i] * inv_sqrt_d;
                    k_buf[i] = k_raw[i].tanh() * inv_sqrt_d;
                    sk_buf[i] = 0.0;
                }

                let s_base = (slot * n_heads + head) * s_stride;
                let s_mat = &mut state.s[s_base..s_base + s_stride];

                for (i, &ki) in k_buf[..d].iter().enumerate() {
                    let kg = ki * g;
                    let s_row = &s_mat[i * d..(i + 1) * d];
                    for (sk_j, &s_ij) in sk_buf[..d].iter_mut().zip(s_row.iter()) {
                        *sk_j = s_ij.mul_add(kg, *sk_j);
                    }
                }

                for ((dj, &vj), &skj) in delta_buf[..d]
                    .iter_mut()
                    .zip(v.iter())
                    .zip(sk_buf[..d].iter())
                {
                    *dj = beta * (vj - skj);
                }

                let o_h = &mut state.o[head * d..(head + 1) * d];
                o_h.fill(0.0);
                for i in 0..d {
                    let ki = k_buf[i];
                    let qi = q_buf[i];
                    let s_row = &mut s_mat[i * d..(i + 1) * d];
                    for ((s_ij, &dj), oj) in s_row
                        .iter_mut()
                        .zip(delta_buf[..d].iter())
                        .zip(o_h.iter_mut())
                    {
                        let s_new = (*s_ij).mul_add(g, ki * dj);
                        *s_ij = s_new;
                        *oj = s_new.mul_add(qi, *oj);
                    }
                }
            }

            // Residual output projection: x_mid = x_in + o @ W_out + b_out
            matvec_fma4_add(
                &layer.w_out,
                &layer.b_out,
                &state.o[..h_dim],
                h_dim,
                h_dim,
                &mut state.x[..h_dim],
            );
        }

        // D. Optional Sparse MoE FFN (+ optional always-on Shared Expert):
        //    x_out = x_mid + y_shared + sum_{k in top_k} g_k * y_k
        if let Some(moe) = self.moe_layers.get(l).and_then(Option::as_ref) {
            let e_cnt = moe.experts.len().min(DELTANET_MAX_MOE_EXPERTS);
            let top_k = moe.top_k.clamp(1, e_cnt);
            let ff = moe.moe_ff;
            matvec_fma4(
                &moe.router_w,
                &moe.router_b,
                &state.x[..h_dim],
                e_cnt,
                h_dim,
                &mut router_logits[..e_cnt],
            );
            let max_l = router_logits[..e_cnt]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f32;
            for (dst, &lg) in router_probs[..e_cnt]
                .iter_mut()
                .zip(router_logits[..e_cnt].iter())
            {
                let p = (lg - max_l).exp();
                *dst = p;
                sum_e += p;
            }
            let inv_z = 1.0 / sum_e.max(1e-30);
            for p in &mut router_probs[..e_cnt] {
                *p *= inv_z;
            }

            // Select Top-K indices (ties broken strictly by lowest expert index).
            let mut used = [false; DELTANET_MAX_MOE_EXPERTS];
            let mut topk_sum = 0.0f32;
            for slot in &mut topk_idx[..top_k] {
                let mut best_e = 0usize;
                let mut best_p = f32::NEG_INFINITY;
                for e in 0..e_cnt {
                    if !used[e] && router_probs[e] > best_p {
                        best_p = router_probs[e];
                        best_e = e;
                    }
                }
                used[best_e] = true;
                *slot = best_e;
                topk_sum += router_probs[best_e];
            }
            let inv_topk = 1.0 / topk_sum.max(1e-12);

            state.moe_acc[..h_dim].fill(0.0);

            // Always-on shared expert (if enabled)
            if let Some(ref sh) = moe.shared {
                matvec_fma4(
                    &sh.w1,
                    &sh.b1,
                    &state.x[..h_dim],
                    ff,
                    h_dim,
                    &mut state.moe_hidden[..ff],
                );
                for v in &mut state.moe_hidden[..ff] {
                    *v = silu_exact(*v);
                }
                matvec_fma4(
                    &sh.w2,
                    &sh.b2,
                    &state.moe_hidden[..ff],
                    h_dim,
                    ff,
                    &mut state.moe_out[..h_dim],
                );
                for (acc, &y) in state.moe_acc[..h_dim]
                    .iter_mut()
                    .zip(state.moe_out[..h_dim].iter())
                {
                    *acc += y;
                }
            }

            for &e in &topk_idx[..top_k] {
                let gate = router_probs[e] * inv_topk;
                let exp = &moe.experts[e];
                matvec_fma4(
                    &exp.w1,
                    &exp.b1,
                    &state.x[..h_dim],
                    ff,
                    h_dim,
                    &mut state.moe_hidden[..ff],
                );
                for v in &mut state.moe_hidden[..ff] {
                    *v = silu_exact(*v);
                }
                matvec_fma4(
                    &exp.w2,
                    &exp.b2,
                    &state.moe_hidden[..ff],
                    h_dim,
                    ff,
                    &mut state.moe_out[..h_dim],
                );
                for (acc, &y) in state.moe_acc[..h_dim]
                    .iter_mut()
                    .zip(state.moe_out[..h_dim].iter())
                {
                    *acc = gate.mul_add(y, *acc);
                }
            }
            for (xi, &ai) in state.x[..h_dim]
                .iter_mut()
                .zip(state.moe_acc[..h_dim].iter())
            {
                *xi += ai;
            }
        }
    }

    /// Project logits/outputs for `head_idx` from the current `state` (`0` heap allocations).
    #[inline]
    pub fn head_logits(
        &self,
        head_idx: usize,
        state: &DeltaNetState,
        logits_out: &mut [f32],
    ) -> bool {
        let Some(head) = self.heads.get(head_idx) else {
            return false;
        };
        head.project(&state.x[..self.hidden], logits_out);
        true
    }

    /// Evaluate the scalar critic value estimate (supporting both scalar and 41-bin Symlog TwoHot
    /// distributional critics with `0` heap allocations).
    #[inline]
    #[must_use]
    pub fn value(&self, state: &DeltaNetState) -> f32 {
        if self.critic_w.is_empty() || self.critic_bins == 0 {
            return 0.0;
        }
        let x = &state.x[..self.hidden];
        if self.critic_bins == 1 {
            return dot_f32_fma8(&self.critic_w[..self.hidden], x) + self.critic_b[0];
        }
        let nb = self.critic_bins.min(64);
        let mut v_logits = [0.0f32; 64];
        matvec_fma4(
            &self.critic_w[..nb * self.hidden],
            &self.critic_b[..nb],
            x,
            nb,
            self.hidden,
            &mut v_logits[..nb],
        );
        crate::math::TwoHot { num_bins: nb }.decode_logits(&v_logits[..nb])
    }

    /// Advance the DeltaNet trunk with optional adaptive looped refinement (`ple_id = 0`, `0` heap
    /// allocations), always projecting head `0` into `logits_out`.
    #[inline]
    pub fn step_looped(
        &self,
        obs: &[f32],
        state: &mut DeltaNetState,
        cfg: LoopedStepConfig,
        logits_out: &mut [f32],
    ) -> LoopedStepReport {
        self.step_looped_with_ple(obs, 0, state, cfg, logits_out)
    }

    /// Same as [`Self::step_looped`] with an explicit Per-Layer Lookup Embedding ID (`ple_id`, `0` allocs).
    #[inline]
    pub fn step_looped_with_ple(
        &self,
        obs: &[f32],
        ple_id: usize,
        state: &mut DeltaNetState,
        cfg: LoopedStepConfig,
        logits_out: &mut [f32],
    ) -> LoopedStepReport {
        let min_loops = cfg.min_loops.clamp(1, 8);
        let max_loops = match &self.halting {
            Some(h) => h.max_steps.clamp(min_loops, 8),
            None => cfg.max_loops.clamp(min_loops, 8),
        };
        let mut not_halted = 1.0f32;
        let out_dim = self.heads.first().map_or(0, |h| h.num_actions);
        let eff_n = cfg
            .primary_head_len
            .filter(|&k| k > 0 && k <= out_dim)
            .unwrap_or(out_dim);

        let mut initial_margin = 0.0f32;
        let mut final_margin = 0.0f32;
        let mut loops_used = 0u8;

        for tick in 1..=max_loops {
            self.step_trunk_with_ple(obs, ple_id, state);
            if out_dim > 0 && logits_out.len() >= out_dim {
                self.heads[0].project(&state.x[..self.hidden], &mut logits_out[..out_dim]);
                let margin = if eff_n >= 2 {
                    softmax_top2_margin(&logits_out[..eff_n]).2
                } else {
                    1.0
                };
                if tick == 1 {
                    initial_margin = margin;
                }
                final_margin = margin;
            }
            loops_used = tick;
            if let Some(h) = &self.halting {
                // PonderNet: cumulative halt probability 1 − Π(1 − λ_j).
                let lambda = 1.0 / (1.0 + (-h.head.eval(&state.x[..self.hidden])).exp());
                not_halted *= 1.0 - lambda;
                if tick >= min_loops && 1.0 - not_halted >= h.head.threshold {
                    break;
                }
            } else if tick >= min_loops && final_margin >= cfg.margin_threshold {
                break;
            }
        }

        LoopedStepReport {
            loops_used,
            initial_margin,
            final_margin,
        }
    }
}

#[inline]
fn matvec_fma4(w: &[f32], b: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let b0 = r * cols;
        let (d0, d1, d2, d3) = dot4_f32_fma8(
            &w[b0..b0 + cols],
            &w[b0 + cols..b0 + 2 * cols],
            &w[b0 + 2 * cols..b0 + 3 * cols],
            &w[b0 + 3 * cols..b0 + 4 * cols],
            x,
        );
        out[r] = d0 + b[r];
        out[r + 1] = d1 + b[r + 1];
        out[r + 2] = d2 + b[r + 2];
        out[r + 3] = d3 + b[r + 3];
        r += 4;
    }
    while r < rows {
        out[r] = dot_f32_fma8(&w[r * cols..(r + 1) * cols], x) + b[r];
        r += 1;
    }
}

#[inline]
fn matvec_fma4_add(w: &[f32], b: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let b0 = r * cols;
        let (d0, d1, d2, d3) = dot4_f32_fma8(
            &w[b0..b0 + cols],
            &w[b0 + cols..b0 + 2 * cols],
            &w[b0 + 2 * cols..b0 + 3 * cols],
            &w[b0 + 3 * cols..b0 + 4 * cols],
            x,
        );
        out[r] += d0 + b[r];
        out[r + 1] += d1 + b[r + 1];
        out[r + 2] += d2 + b[r + 2];
        out[r + 3] += d3 + b[r + 3];
        r += 4;
    }
    while r < rows {
        out[r] += dot_f32_fma8(&w[r * cols..(r + 1) * cols], x) + b[r];
        r += 1;
    }
}

/// `actor.{k}.weight [H, A_k]` + `.bias` for every head.
pub(crate) fn push_actor_tensors(
    tensors: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    heads: &[DecisionHead],
    hidden: usize,
) {
    for (h, head) in heads.iter().enumerate() {
        tensors.push((
            format!("actor.{h}.weight"),
            vec![hidden, head.num_actions],
            transpose_2d(&head.weight, head.num_actions, hidden),
        ));
        tensors.push((
            format!("actor.{h}.bias"),
            vec![head.num_actions],
            head.bias.clone(),
        ));
    }
}

/// `head_names` / `head_kinds` metadata.
pub(crate) fn push_head_meta(hdr: &mut String, heads: &[DecisionHead]) {
    hdr.push_str(",\"head_names\":\"");
    for (i, h) in heads.iter().enumerate() {
        if i > 0 {
            hdr.push(',');
        }
        hdr.push_str(&h.name.replace(['"', ',', '\\'], "_"));
    }
    hdr.push_str("\",\"head_kinds\":\"");
    for (i, h) in heads.iter().enumerate() {
        if i > 0 {
            hdr.push(',');
        }
        hdr.push_str(match h.kind {
            HeadKind::Discrete => "discrete",
            HeadKind::BinarySigmoid => "binary",
            HeadKind::Continuous => "continuous",
            HeadKind::Listwise => "listwise",
        });
    }
    hdr.push('"');
}

/// Read `actor.0`, `actor.1`, ... (names and kinds from metadata).
pub(crate) fn read_actor_heads(
    parsed: &ParsedHeader,
    data_blob: &[u8],
    hidden: usize,
) -> Result<Vec<DecisionHead>, PolicyError> {
    let head_kinds: Vec<HeadKind> = parsed
        .meta
        .get("head_kinds")
        .map(|csv| {
            csv.split(',')
                .map(|k| match k.trim().to_ascii_lowercase().as_str() {
                    "continuous" | "cont" | "c" => HeadKind::Continuous,
                    "binary" | "sigmoid" | "b" => HeadKind::BinarySigmoid,
                    "listwise" | "l" => HeadKind::Listwise,
                    _ => HeadKind::Discrete,
                })
                .collect()
        })
        .unwrap_or_default();
    let head_names: Vec<String> = parsed
        .meta
        .get("head_names")
        .map(|csv| csv.split(',').map(|s| s.trim().to_string()).collect())
        .unwrap_or_default();
    let mut heads = Vec::new();
    let mut hi = 0usize;
    while let Some(info) = parsed.tensors.get(&format!("actor.{hi}.weight")) {
        if info.shape.len() != 2 || info.shape[0] != hidden {
            return Err(PolicyError::InvalidShape(format!(
                "actor.{hi}.weight shape {:?} incompatible with hidden={hidden}",
                info.shape
            )));
        }
        let act_dim = info.shape[1];
        let w_raw = read_f32_tensor(
            &parsed.tensors,
            data_blob,
            &format!("actor.{hi}.weight"),
            &[hidden, act_dim],
        )?;
        let b = read_f32_tensor(
            &parsed.tensors,
            data_blob,
            &format!("actor.{hi}.bias"),
            &[act_dim],
        )?;
        let name = head_names
            .get(hi)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("head_{hi}"));
        let kind = head_kinds.get(hi).copied().unwrap_or(HeadKind::Discrete);
        heads.push(DecisionHead::with_kind(
            name,
            kind,
            act_dim,
            hidden,
            transpose_2d(&w_raw, hidden, act_dim),
            b,
        )?);
        hi += 1;
    }
    Ok(heads)
}

/// Write the `__metadata__` keys of universal event tokens (shared by every arch).
pub(crate) fn push_event_meta(hdr: &mut String, ev: &crate::events::EventEmbeddings) {
    let _ = write!(
        hdr,
        ",\"event_tokens\":\"1\",\"event_v_type\":\"{}\",\"event_v_ent\":\"{}\",\"event_txt_dim\":\"{}\",\"event_dt_scales\":\"4\"",
        ev.v_type, ev.v_ent, ev.txt_dim
    );
}

/// Append the `event.*` tensors (`[in, out]`).
pub(crate) fn push_event_tensors(
    tensors: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    ev: &crate::events::EventEmbeddings,
) {
    tensors.push((
        "event.type_emb".into(),
        vec![ev.v_type, ev.hidden],
        ev.type_emb.clone(),
    ));
    if ev.v_ent > 0 {
        tensors.push((
            "event.ent_emb".into(),
            vec![ev.v_ent, ev.hidden],
            ev.ent_emb.clone(),
        ));
    }
    tensors.push((
        "event.dt.weight".into(),
        vec![crate::events::EVENT_DT_FEATURES, ev.hidden],
        ev.dt_w.clone(),
    ));
    tensors.push(("event.dt.bias".into(), vec![ev.hidden], ev.dt_b.clone()));
    if ev.txt_dim > 0 {
        tensors.push((
            "event.txt.weight".into(),
            vec![ev.txt_dim, ev.hidden],
            ev.txt_w.clone(),
        ));
    }
}

/// Read the `event.*` tensors when `__metadata__.event_tokens == "1"`.
pub(crate) fn read_event_tensors(
    parsed: &ParsedHeader,
    data_blob: &[u8],
    hidden: usize,
) -> Result<Option<crate::events::EventEmbeddings>, PolicyError> {
    if parsed.meta.get("event_tokens").map(String::as_str) != Some("1") {
        return Ok(None);
    }
    let meta_n = |k: &str| -> Result<usize, PolicyError> {
        parsed
            .meta
            .get(k)
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| {
                PolicyError::InvalidShape(format!("event_tokens=1 needs __metadata__.{k}"))
            })
    };
    let v_type = meta_n("event_v_type")?;
    let v_ent = meta_n("event_v_ent")?;
    let txt_dim = parsed
        .meta
        .get("event_txt_dim")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let t = &parsed.tensors;
    let ev = crate::events::EventEmbeddings {
        hidden,
        v_type,
        v_ent,
        txt_dim,
        type_emb: read_f32_tensor(t, data_blob, "event.type_emb", &[v_type, hidden])?,
        ent_emb: if v_ent > 0 {
            read_f32_tensor(t, data_blob, "event.ent_emb", &[v_ent, hidden])?
        } else {
            Vec::new()
        },
        dt_w: read_f32_tensor(
            t,
            data_blob,
            "event.dt.weight",
            &[crate::events::EVENT_DT_FEATURES, hidden],
        )?,
        dt_b: read_f32_tensor(t, data_blob, "event.dt.bias", &[hidden])?,
        txt_w: if txt_dim > 0 {
            read_f32_tensor(t, data_blob, "event.txt.weight", &[txt_dim, hidden])?
        } else {
            Vec::new()
        },
    };
    ev.validate().map_err(PolicyError::InvalidShape)?;
    Ok(Some(ev))
}

/// Finish a safetensors file: `hdr` holds `{"__metadata__":{...` without the closing brace.
pub(crate) fn serialize_safetensors(
    mut hdr: String,
    tensors: &[(String, Vec<usize>, Vec<f32>)],
) -> Vec<u8> {
    hdr.push('}');
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let nbytes = data.len() * 4;
        let _ = write!(hdr, ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[");
        for (i, d) in shape.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let _ = write!(hdr, "{d}");
        }
        let _ = write!(hdr, "],\"data_offsets\":[{offset},{}]}}", offset + nbytes);
        offset += nbytes;
    }
    hdr.push('}');
    let hdr_bytes = hdr.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + offset);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    for (_, _, data) in tensors {
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Split a safetensors payload into its parsed header and data blob.
pub(crate) fn split_safetensors(bytes: &[u8]) -> Result<(ParsedHeader, &[u8]), PolicyError> {
    if bytes.len() < 16 {
        return Err(PolicyError::InvalidShape("safetensors too short".into()));
    }
    let header_len = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]) as usize;
    if header_len < 2 || 8usize.saturating_add(header_len) > bytes.len() {
        return Err(PolicyError::InvalidShape(format!(
            "invalid safetensors header_len {header_len} for payload len {}",
            bytes.len()
        )));
    }
    let header_str = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|e| PolicyError::Parse(format!("safetensors header utf8: {e}")))?;
    Ok((
        parse_safetensors_header(header_str)?,
        &bytes[8 + header_len..],
    ))
}

pub(crate) fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row_base = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[row_base + c];
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency SafeTensors JSON header parser
// ---------------------------------------------------------------------------

pub(crate) struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    offsets: (usize, usize),
}

pub(crate) struct ParsedHeader {
    pub(crate) meta: HashMap<String, String>,
    pub(crate) tensors: HashMap<String, TensorInfo>,
}

pub(crate) fn parse_meta_usize(
    meta: &HashMap<String, String>,
    key: &str,
) -> Result<usize, PolicyError> {
    let raw = meta.get(key).ok_or_else(|| {
        PolicyError::InvalidShape(format!("safetensors missing __metadata__.{key}"))
    })?;
    raw.parse::<usize>()
        .map_err(|e| PolicyError::Parse(format!("invalid __metadata__.{key}='{raw}': {e}")))
}

fn parse_hex_or_dec_u64(s: &str) -> u64 {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).unwrap_or(0)
    } else {
        t.parse::<u64>().unwrap_or(0)
    }
}

pub(crate) fn read_f32_tensor(
    tensors: &HashMap<String, TensorInfo>,
    blob: &[u8],
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, PolicyError> {
    let info = tensors
        .get(name)
        .ok_or_else(|| PolicyError::InvalidShape(format!("safetensors missing tensor '{name}'")))?;
    if info.dtype != "F32" {
        return Err(PolicyError::InvalidShape(format!(
            "tensor '{name}' expected dtype F32, got '{}'",
            info.dtype
        )));
    }
    if info.shape != expected_shape {
        return Err(PolicyError::InvalidShape(format!(
            "tensor '{name}' shape mismatch: got {:?}, expected {expected_shape:?}",
            info.shape
        )));
    }
    let count: usize = expected_shape.iter().product();
    let expected_bytes = count * 4;
    let (start, end) = info.offsets;
    if start > end || end > blob.len() || (end - start) != expected_bytes {
        return Err(PolicyError::InvalidShape(format!(
            "tensor '{name}' invalid data_offsets [{start}, {end}] (expected {expected_bytes} bytes, blob={})",
            blob.len()
        )));
    }
    let slice = &blob[start..end];
    let mut out = Vec::with_capacity(count);
    for &chunk in slice.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Parse a safetensors JSON header with the shared strict JSON parser (`watt_train_schema::json`,
/// the one JSON parser of the stack). Unknown tensor fields are ignored; metadata values may be
/// strings, numbers or booleans.
pub(crate) fn parse_safetensors_header(hdr: &str) -> Result<ParsedHeader, PolicyError> {
    use watt_train_schema::json::{parse, Value};
    let err = |m: String| PolicyError::Parse(format!("safetensors header: {m}"));
    let root = parse(hdr).map_err(|e| err(e.to_string()))?;
    let Value::Obj(entries) = root else {
        return Err(err("root is not an object".into()));
    };
    let mut meta = HashMap::new();
    let mut tensors = HashMap::new();
    let usize_of = |v: &Value| -> Option<usize> {
        match v {
            Value::Num(n) => n.parse().ok(),
            _ => None,
        }
    };
    for (key, val) in entries {
        if key == "__metadata__" {
            let Value::Obj(m) = val else {
                return Err(err("__metadata__ is not an object".into()));
            };
            for (k, v) in m {
                let text = match v {
                    Value::Str(s) => s,
                    Value::Num(n) => n,
                    Value::Bool(b) => b.to_string(),
                    Value::Null => continue,
                    other => return Err(err(format!("__metadata__.{k} is a {}", other.kind()))),
                };
                meta.insert(k, text);
            }
            continue;
        }
        let Value::Obj(fields) = val else {
            return Err(err(format!("tensor `{key}` is not an object")));
        };
        let (mut dtype, mut shape, mut offsets) = (String::new(), Vec::new(), None);
        for (k, v) in fields {
            match (k.as_str(), v) {
                ("dtype", Value::Str(d)) => dtype = d,
                ("shape", Value::Arr(items)) => {
                    shape = items
                        .iter()
                        .map(usize_of)
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| {
                            err(format!("tensor `{key}` shape is not unsigned integers"))
                        })?;
                }
                ("data_offsets", Value::Arr(items)) => {
                    let o: Vec<usize> = items
                        .iter()
                        .map(usize_of)
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| {
                            err(format!(
                                "tensor `{key}` data_offsets are not unsigned integers"
                            ))
                        })?;
                    if o.len() != 2 {
                        return Err(err("data_offsets must have 2 elements".into()));
                    }
                    offsets = Some((o[0], o[1]));
                }
                _ => {}
            }
        }
        let offsets = offsets.ok_or_else(|| err(format!("tensor `{key}` missing data_offsets")))?;
        tensors.insert(
            key,
            TensorInfo {
                dtype,
                shape,
                offsets,
            },
        );
    }
    Ok(ParsedHeader { meta, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact reference forward pass ported directly from `watt-train`'s `deltanet_ppo.rs`
    /// (`matmul_nt_bias` + `cpu_deltanet_scan_fwd` + residual `out_proj`).
    #[allow(clippy::too_many_arguments)]
    fn reference_deltanet_step(
        obs: &[f32],
        obs_dim: usize,
        hidden: usize,
        n_heads: usize,
        w_enc: &[f32],
        b_enc: &[f32],
        w_in: &[f32],
        b_in: &[f32],
        w_out: &[f32],
        b_out: &[f32],
        w_act: &[f32],
        b_act: &[f32],
        act_dim: usize,
        w_val: &[f32],
        b_val: &[f32],
        s_state: &mut [f32],
    ) -> (Vec<f32>, f32) {
        let pd = 3 * hidden + 2 * n_heads;
        let d = hidden / n_heads;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        // x = obs @ w_enc + b_enc
        let mut x = b_enc.to_vec();
        for k in 0..obs_dim {
            for c in 0..hidden {
                x[c] += obs[k] * w_enc[k * hidden + c];
            }
        }

        // proj = x @ w_in + b_in
        let mut proj = b_in.to_vec();
        for k in 0..hidden {
            for c in 0..pd {
                proj[c] += x[k] * w_in[k * pd + c];
            }
        }

        // scan
        let mut o = vec![0.0f32; hidden];
        for h in 0..n_heads {
            let beta = sigmoid_exact(proj[3 * hidden + h]);
            let g = sigmoid_exact(proj[3 * hidden + n_heads + h] + 2.0);
            let s_base = h * d * d;
            for j in 0..d {
                let mut sk = 0.0f32;
                for i in 0..d {
                    let s_dec = s_state[s_base + i * d + j] * g;
                    let k_i = proj[hidden + h * d + i].tanh() * inv_sqrt_d;
                    sk += s_dec * k_i;
                }
                let v_j = proj[2 * hidden + h * d + j];
                let delta_j = beta * (v_j - sk);
                let mut o_j = 0.0f32;
                for i in 0..d {
                    let k_i = proj[hidden + h * d + i].tanh() * inv_sqrt_d;
                    let q_i = proj[h * d + i] * inv_sqrt_d;
                    let s_new = s_state[s_base + i * d + j] * g + k_i * delta_j;
                    s_state[s_base + i * d + j] = s_new;
                    o_j += s_new * q_i;
                }
                o[h * d + j] = o_j;
            }
        }

        // y = x + o @ w_out + b_out
        let mut y = x.clone();
        for c in 0..hidden {
            y[c] += b_out[c];
        }
        for k in 0..hidden {
            for c in 0..hidden {
                y[c] += o[k] * w_out[k * hidden + c];
            }
        }

        // actor + critic
        let mut logits = b_act.to_vec();
        for k in 0..hidden {
            for c in 0..act_dim {
                logits[c] += y[k] * w_act[k * act_dim + c];
            }
        }
        let mut val = b_val[0];
        for k in 0..hidden {
            val += y[k] * w_val[k];
        }
        (logits, val)
    }

    #[test]
    fn deltanet_safetensors_roundtrip_and_bit_close_parity_with_watt_train() {
        let obs_dim = 6;
        let hidden = 16;
        let n_heads = 4;
        let pd = 3 * hidden + 2 * n_heads;
        let act_dim = 3;

        // Deterministic pseudo-random weights in watt-train [in, out] layout
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.4
        };

        let w_enc: Vec<f32> = (0..obs_dim * hidden).map(|_| next_f()).collect();
        let b_enc: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_in: Vec<f32> = (0..hidden * pd).map(|_| next_f()).collect();
        let b_in: Vec<f32> = (0..pd).map(|_| next_f()).collect();
        let w_out: Vec<f32> = (0..hidden * hidden).map(|_| next_f()).collect();
        let b_out: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_act: Vec<f32> = (0..hidden * act_dim).map(|_| next_f()).collect();
        let b_act: Vec<f32> = (0..act_dim).map(|_| next_f()).collect();
        let w_val: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let b_val: Vec<f32> = vec![0.125];

        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 1,
            symlog_critic: false,
            critic_bins: 1,
            schema_hash: 0xDEAD_BEEF,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_shared_expert: false,
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            conv_kernel: 0,
            ple_vocab: 0,
            ple_dim: 0,
            mm_dim: 0,
            mm_hidden: 0,
            enc_w: transpose_2d(&w_enc, obs_dim, hidden),
            enc_b: b_enc.clone(),
            mm_proj: None,
            layers: vec![DeltaNetLayer {
                w_in: transpose_2d(&w_in, hidden, pd),
                b_in: b_in.clone(),
                w_out: transpose_2d(&w_out, hidden, hidden),
                b_out: b_out.clone(),
            }],
            swa_layers: Vec::new(),
            moe_layers: Vec::new(),
            conv_layers: Vec::new(),
            ple_layers: Vec::new(),
            heads: vec![DecisionHead::with_kind(
                "act0",
                HeadKind::Discrete,
                act_dim,
                hidden,
                transpose_2d(&w_act, hidden, act_dim),
                b_act.clone(),
            )
            .unwrap()],
            critic_w: transpose_2d(&w_val, hidden, 1),
            critic_b: b_val.clone(),
            event: None,
            halting: None,
            vod: None,
        };

        let st_bytes = pol.to_safetensors_bytes();
        assert!(DeltaNetPolicy::looks_like_safetensors(&st_bytes));
        let loaded = DeltaNetPolicy::from_safetensors_bytes(&st_bytes).unwrap();
        assert_eq!(loaded.obs_dim, obs_dim);
        assert_eq!(loaded.hidden, hidden);
        assert_eq!(loaded.n_heads, n_heads);
        assert_eq!(loaded.num_layers, 1);
        assert_eq!(loaded.schema_hash, 0xDEAD_BEEF);

        // Run 5 sequential steps and verify bit-close parity against watt-train reference!
        let mut st_loaded = loaded.new_state();
        let mut s_ref = vec![0.0f32; n_heads * (hidden / n_heads) * (hidden / n_heads)];
        let mut logits_got = [0.0f32; 3];

        for step in 0..5 {
            let obs: Vec<f32> = (0..obs_dim)
                .map(|i| ((step * 7 + i) as f32) * 0.15 - 0.5)
                .collect();
            loaded.step_trunk(&obs, &mut st_loaded);
            assert!(loaded.head_logits(0, &st_loaded, &mut logits_got));
            let v_got = loaded.value(&st_loaded);

            let (logits_ref, v_ref) = reference_deltanet_step(
                &obs, obs_dim, hidden, n_heads, &w_enc, &b_enc, &w_in, &b_in, &w_out, &b_out,
                &w_act, &b_act, act_dim, &w_val, &b_val, &mut s_ref,
            );

            for (g, r) in logits_got.iter().zip(logits_ref.iter()) {
                assert!(
                    (g - r).abs() < 1e-5,
                    "step {step} logit parity mismatch: got {g}, ref {r}"
                );
            }
            assert!(
                (v_got - v_ref).abs() < 1e-5,
                "step {step} value parity mismatch: got {v_got}, ref {v_ref}"
            );
        }
    }

    #[test]
    fn pondernet_halting_and_value_of_deliberation_heads() {
        let obs_dim = 6;
        let hidden = 16;
        let n_heads = 4;
        let pd = 3 * hidden + 2 * n_heads;
        let act_dim = 3;

        // Deterministic pseudo-random weights in watt-train [in, out] layout
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.4
        };

        let w_enc: Vec<f32> = (0..obs_dim * hidden).map(|_| next_f()).collect();
        let b_enc: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_in: Vec<f32> = (0..hidden * pd).map(|_| next_f()).collect();
        let b_in: Vec<f32> = (0..pd).map(|_| next_f()).collect();
        let w_out: Vec<f32> = (0..hidden * hidden).map(|_| next_f()).collect();
        let b_out: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_act: Vec<f32> = (0..hidden * act_dim).map(|_| next_f()).collect();
        let b_act: Vec<f32> = (0..act_dim).map(|_| next_f()).collect();
        let w_val: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let b_val: Vec<f32> = vec![0.125];

        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 1,
            symlog_critic: false,
            critic_bins: 1,
            schema_hash: 0xDEAD_BEEF,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_shared_expert: false,
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            conv_kernel: 0,
            ple_vocab: 0,
            ple_dim: 0,
            mm_dim: 0,
            mm_hidden: 0,
            enc_w: transpose_2d(&w_enc, obs_dim, hidden),
            enc_b: b_enc.clone(),
            mm_proj: None,
            layers: vec![DeltaNetLayer {
                w_in: transpose_2d(&w_in, hidden, pd),
                b_in: b_in.clone(),
                w_out: transpose_2d(&w_out, hidden, hidden),
                b_out: b_out.clone(),
            }],
            swa_layers: Vec::new(),
            moe_layers: Vec::new(),
            conv_layers: Vec::new(),
            ple_layers: Vec::new(),
            heads: vec![DecisionHead::with_kind(
                "act0",
                HeadKind::Discrete,
                act_dim,
                hidden,
                transpose_2d(&w_act, hidden, act_dim),
                b_act.clone(),
            )
            .unwrap()],
            critic_w: transpose_2d(&w_val, hidden, 1),
            critic_b: b_val.clone(),
            event: None,
            halting: None,
            vod: None,
        };
        let obs = [0.3f32, -0.2, 0.1, 0.5, -0.4, 0.2];
        let cfg = crate::ttc::LoopedStepConfig {
            min_loops: 1,
            max_loops: 8,
            margin_threshold: 2.0, // unreachable: without a halt head it would run all 8
            primary_head_len: None,
        };
        let mut logits = [0.0f32; 8];
        let run = |p: &DeltaNetPolicy| {
            let mut st = p.new_state();
            let mut l = logits;
            p.step_looped(&obs, &mut st, cfg, &mut l).loops_used
        };
        assert_eq!(run(&pol), 8, "hand threshold path unchanged");
        let mk = |b: f32| HaltingHead {
            head: ScalarHead {
                w: vec![0.0; hidden],
                b,
                threshold: 0.5,
            },
            max_steps: 4,
        };
        let mut sure = pol.clone();
        sure.halting = Some(mk(6.0));
        assert_eq!(run(&sure), 1, "confident halt head stops after one pass");
        let mut unsure = pol.clone();
        unsure.halting = Some(mk(-6.0));
        assert_eq!(run(&unsure), 4, "learned cap replaces max_loops");
        // λ = σ(0) = 0.5 each pass: cumulative 0.5 after one pass meets the 0.5 threshold.
        let mut half = pol.clone();
        half.halting = Some(mk(0.0));
        assert_eq!(run(&half), 1);

        let mut with_vod = sure.clone();
        with_vod.vod = Some(ScalarHead {
            w: vec![0.0; hidden],
            b: 0.3,
            threshold: 0.1,
        });
        let back =
            DeltaNetPolicy::from_safetensors_bytes(&with_vod.to_safetensors_bytes()).unwrap();
        assert_eq!(back.halting, with_vod.halting);
        assert_eq!(back.vod, with_vod.vod);
        let st = back.new_state();
        assert!(back.should_deliberate(&st), "vod 0.3 > cost 0.1");
        assert!(!pol.should_deliberate(&st), "no head, no learned trigger");
        let _ = &mut logits;
    }

    #[test]
    fn looped_passes_have_their_own_state_like_unrolled_layers() {
        let obs_dim = 6;
        let hidden = 16;
        let n_heads = 4;
        let pd = 3 * hidden + 2 * n_heads;
        let act_dim = 3;

        // Deterministic pseudo-random weights in watt-train [in, out] layout
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.4
        };

        let w_enc: Vec<f32> = (0..obs_dim * hidden).map(|_| next_f()).collect();
        let b_enc: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_in: Vec<f32> = (0..hidden * pd).map(|_| next_f()).collect();
        let b_in: Vec<f32> = (0..pd).map(|_| next_f()).collect();
        let w_out: Vec<f32> = (0..hidden * hidden).map(|_| next_f()).collect();
        let b_out: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_act: Vec<f32> = (0..hidden * act_dim).map(|_| next_f()).collect();
        let b_act: Vec<f32> = (0..act_dim).map(|_| next_f()).collect();
        let w_val: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let b_val: Vec<f32> = vec![0.125];

        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 1,
            symlog_critic: false,
            critic_bins: 1,
            schema_hash: 0xDEAD_BEEF,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_shared_expert: false,
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            conv_kernel: 0,
            ple_vocab: 0,
            ple_dim: 0,
            mm_dim: 0,
            mm_hidden: 0,
            enc_w: transpose_2d(&w_enc, obs_dim, hidden),
            enc_b: b_enc.clone(),
            mm_proj: None,
            layers: vec![DeltaNetLayer {
                w_in: transpose_2d(&w_in, hidden, pd),
                b_in: b_in.clone(),
                w_out: transpose_2d(&w_out, hidden, hidden),
                b_out: b_out.clone(),
            }],
            swa_layers: Vec::new(),
            moe_layers: Vec::new(),
            conv_layers: Vec::new(),
            ple_layers: Vec::new(),
            heads: vec![DecisionHead::with_kind(
                "act0",
                HeadKind::Discrete,
                act_dim,
                hidden,
                transpose_2d(&w_act, hidden, act_dim),
                b_act.clone(),
            )
            .unwrap()],
            critic_w: transpose_2d(&w_val, hidden, 1),
            critic_b: b_val.clone(),
            event: None,
            halting: None,
            vod: None,
        };
        // A 1-layer policy looped twice == a plain 2-layer policy with the layer duplicated.
        let mut looped = pol.clone();
        looped.loop_start = 0;
        looped.loop_end = 1;
        looped.loop_count = 2;
        let mut unrolled = pol.clone();
        unrolled.num_layers = 2;
        unrolled.layers = vec![pol.layers[0].clone(), pol.layers[0].clone()];
        assert_eq!(looped.layer_schedule(), vec![0, 0]);
        assert_eq!(looped.schedule_len(), 2);
        let mut a = looped.new_state();
        let mut b = unrolled.new_state();
        assert_eq!(
            a.s.len(),
            b.s.len(),
            "one recurrent state per schedule slot"
        );
        for t in 0..5 {
            let obs: Vec<f32> = (0..obs_dim)
                .map(|i| ((i + t) as f32 * 0.37).sin())
                .collect();
            looped.step_trunk(&obs, &mut a);
            unrolled.step_trunk(&obs, &mut b);
            assert_eq!(a.x, b.x, "step {t}");
        }
        assert_eq!(a.s, b.s);
    }

    #[test]
    fn event_tokens_roundtrip_and_step_event_matches_trunk_without_events() {
        let obs_dim = 6;
        let hidden = 16;
        let n_heads = 4;
        let pd = 3 * hidden + 2 * n_heads;
        let act_dim = 3;

        // Deterministic pseudo-random weights in watt-train [in, out] layout
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.4
        };

        let w_enc: Vec<f32> = (0..obs_dim * hidden).map(|_| next_f()).collect();
        let b_enc: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_in: Vec<f32> = (0..hidden * pd).map(|_| next_f()).collect();
        let b_in: Vec<f32> = (0..pd).map(|_| next_f()).collect();
        let w_out: Vec<f32> = (0..hidden * hidden).map(|_| next_f()).collect();
        let b_out: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_act: Vec<f32> = (0..hidden * act_dim).map(|_| next_f()).collect();
        let b_act: Vec<f32> = (0..act_dim).map(|_| next_f()).collect();
        let w_val: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let b_val: Vec<f32> = vec![0.125];

        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 1,
            symlog_critic: false,
            critic_bins: 1,
            schema_hash: 0xDEAD_BEEF,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_shared_expert: false,
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            conv_kernel: 0,
            ple_vocab: 0,
            ple_dim: 0,
            mm_dim: 0,
            mm_hidden: 0,
            enc_w: transpose_2d(&w_enc, obs_dim, hidden),
            enc_b: b_enc.clone(),
            mm_proj: None,
            layers: vec![DeltaNetLayer {
                w_in: transpose_2d(&w_in, hidden, pd),
                b_in: b_in.clone(),
                w_out: transpose_2d(&w_out, hidden, hidden),
                b_out: b_out.clone(),
            }],
            swa_layers: Vec::new(),
            moe_layers: Vec::new(),
            conv_layers: Vec::new(),
            ple_layers: Vec::new(),
            heads: vec![DecisionHead::with_kind(
                "act0",
                HeadKind::Discrete,
                act_dim,
                hidden,
                transpose_2d(&w_act, hidden, act_dim),
                b_act.clone(),
            )
            .unwrap()],
            critic_w: transpose_2d(&w_val, hidden, 1),
            critic_b: b_val.clone(),
            event: None,
            halting: None,
            vod: None,
        };
        // Without event embeddings, step_event == step_trunk.
        let obs = [0.3f32, -0.2, 0.1, 0.5, -0.4, 0.2];
        let ev = crate::events::EventInput {
            stream_id: 1,
            tenant_id: 42,
            dt_s: 61.0,
            emb_i8: None,
        };
        let mut a = pol.new_state();
        let mut b = pol.new_state();
        pol.step_trunk(&obs, &mut a);
        pol.step_event(&obs, &ev, &mut b);
        assert_eq!(a.x, b.x);

        // With event embeddings: they change the trunk and survive a safetensors roundtrip.
        let mut with_ev = pol.clone();
        let v_type = 3;
        let v_ent = crate::events::derive_entity_vocab(5);
        with_ev.event = Some(crate::events::EventEmbeddings {
            hidden,
            v_type,
            v_ent,
            txt_dim: 0,
            type_emb: (0..v_type * hidden).map(|i| (i as f32) * 0.01).collect(),
            ent_emb: (0..v_ent * hidden)
                .map(|i| ((i % 7) as f32) * 0.02)
                .collect(),
            dt_w: (0..crate::events::EVENT_DT_FEATURES * hidden)
                .map(|i| ((i % 5) as f32) * 0.03)
                .collect(),
            dt_b: vec![0.01; hidden],
            txt_w: Vec::new(),
        });
        let bytes = with_ev.to_safetensors_bytes();
        let back = DeltaNetPolicy::from_safetensors_bytes(&bytes).expect("roundtrip");
        assert_eq!(back.event, with_ev.event);
        let mut c = back.new_state();
        back.step_event(&obs, &ev, &mut c);
        assert_ne!(c.x, a.x, "event terms change the trunk");
        let mut d = with_ev.new_state();
        with_ev.step_event(&obs, &ev, &mut d);
        assert_eq!(c.x, d.x, "loaded policy steps identically");
    }

    #[test]
    fn deltanet_hybrid_swa_and_sparse_moe_safetensors_roundtrip_and_parity() {
        let obs_dim = 4;
        let hidden = 8;
        let n_heads = 2;
        let d = hidden / n_heads;
        let pd = 3 * hidden + 2 * n_heads;
        let attn_every = 2; // layer 0 = DeltaNet, layer 1 = SWA
        let attn_window = 3; // wrap ring buffer on step 4+
        let moe_experts = 4;
        let moe_top_k = 2;
        let moe_ff = 16;

        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.35
        };

        let mk_moe = |next_f: &mut dyn FnMut() -> f32| MoeFfn {
            router_w: (0..moe_experts * hidden).map(|_| next_f()).collect(),
            router_b: (0..moe_experts).map(|_| next_f()).collect(),
            experts: (0..moe_experts)
                .map(|_| MoeExpert {
                    w1: (0..moe_ff * hidden).map(|_| next_f()).collect(),
                    b1: (0..moe_ff).map(|_| next_f()).collect(),
                    w2: (0..hidden * moe_ff).map(|_| next_f()).collect(),
                    b2: (0..hidden).map(|_| next_f()).collect(),
                })
                .collect(),
            shared: None,
            moe_ff,
            top_k: moe_top_k,
        };

        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 2,
            symlog_critic: false,
            critic_bins: 1,
            schema_hash: 0x9944,
            attn_every,
            attn_window,
            moe_experts,
            moe_top_k,
            moe_ff,
            moe_shared_expert: false,
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            conv_kernel: 0,
            ple_vocab: 0,
            ple_dim: 0,
            mm_dim: 0,
            mm_hidden: 0,
            enc_w: (0..hidden * obs_dim).map(|_| next_f()).collect(),
            enc_b: (0..hidden).map(|_| next_f()).collect(),
            mm_proj: None,
            layers: vec![
                DeltaNetLayer {
                    w_in: (0..pd * hidden).map(|_| next_f()).collect(),
                    b_in: (0..pd).map(|_| next_f()).collect(),
                    w_out: (0..hidden * hidden).map(|_| next_f()).collect(),
                    b_out: (0..hidden).map(|_| next_f()).collect(),
                },
                DeltaNetLayer::default(),
            ],
            swa_layers: vec![
                None,
                Some(SwaLayer {
                    qkv_w: (0..3 * hidden * hidden).map(|_| next_f()).collect(),
                    qkv_b: (0..3 * hidden).map(|_| next_f()).collect(),
                    w_out: (0..hidden * hidden).map(|_| next_f()).collect(),
                    b_out: (0..hidden).map(|_| next_f()).collect(),
                }),
            ],
            moe_layers: vec![Some(mk_moe(&mut next_f)), Some(mk_moe(&mut next_f))],
            conv_layers: Vec::new(),
            ple_layers: Vec::new(),
            heads: vec![DecisionHead::with_kind(
                "act0",
                HeadKind::Discrete,
                3,
                hidden,
                (0..3 * hidden).map(|_| next_f()).collect(),
                (0..3).map(|_| next_f()).collect(),
            )
            .unwrap()],
            critic_w: (0..hidden).map(|_| next_f()).collect(),
            critic_b: vec![0.2],
            event: None,
            halting: None,
            vod: None,
        };

        // Round-trip through SafeTensors binary format
        let bytes = pol.to_safetensors_bytes();
        let loaded = DeltaNetPolicy::from_safetensors_bytes(&bytes).unwrap();
        assert_eq!(loaded.attn_every, 2);
        assert_eq!(loaded.attn_window, 3);
        assert_eq!(loaded.moe_experts, 4);
        assert_eq!(loaded.moe_top_k, 2);
        assert_eq!(loaded.moe_ff, 16);
        assert!(loaded.swa_layers[0].is_none());
        assert!(loaded.swa_layers[1].is_some());
        assert!(loaded.moe_layers[0].is_some());
        assert!(loaded.moe_layers[1].is_some());

        // Step 6 times (wrapping SWA window=3 twice!) and verify exact parity vs fresh reference
        let mut st1 = pol.new_state();
        let mut st2 = loaded.new_state();
        let mut l1 = [0.0f32; 3];
        let mut l2 = [0.0f32; 3];
        for step in 0..6 {
            let obs = [(step as f32) * 0.2 - 0.5, 0.3, -(step as f32) * 0.1, 0.7];
            pol.step_trunk(&obs, &mut st1);
            loaded.step_trunk(&obs, &mut st2);
            pol.head_logits(0, &st1, &mut l1);
            loaded.head_logits(0, &st2, &mut l2);
            for (a, b) in l1.iter().zip(l2.iter()) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "roundtrip mismatch at step {step}: {a} vs {b}"
                );
            }
        }
        assert_eq!(
            st2.swa_len[0], 3,
            "SWA ring len should cap at attn_window=3"
        );
        let _ = d;

        // Episode reset clears SWA ring buffer + DeltaNet state so step 0 reproduces identically!
        st2.reset();
        assert_eq!(st2.swa_len[0], 0);
        let mut st_fresh = loaded.new_state();
        let obs0 = [0.1, -0.2, 0.3, -0.4];
        loaded.step_trunk(&obs0, &mut st2);
        loaded.step_trunk(&obs0, &mut st_fresh);
        loaded.head_logits(0, &st2, &mut l1);
        loaded.head_logits(0, &st_fresh, &mut l2);
        for (a, b) in l1.iter().zip(l2.iter()) {
            assert!((a - b).abs() < 1e-6, "post-reset mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn deltanet_v095_all_four_frontier_tricks_roundtrip_and_reset() {
        let obs_dim = 8;
        let mm_dim = 3;
        let tab_dim = obs_dim - mm_dim;
        let mm_hidden = 16;
        let hidden = 8;
        let n_heads = 2;
        let pd = 3 * hidden + 2 * n_heads;
        let num_layers = 4; // 3:1 hybrid (layer 3 = SWA), middle-only loop 1..3 x 2
        let moe_experts = 4;
        let moe_top_k = 2;
        let moe_ff = 16;
        let conv_k = 3;
        let ple_vocab = 8;
        let ple_dim = 4;

        let mut seed = 0x1122_3344_5566_7788u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.25
        };

        let mk_exp = |next_f: &mut dyn FnMut() -> f32| MoeExpert {
            w1: (0..moe_ff * hidden).map(|_| next_f()).collect(),
            b1: (0..moe_ff).map(|_| next_f()).collect(),
            w2: (0..hidden * moe_ff).map(|_| next_f()).collect(),
            b2: (0..hidden).map(|_| next_f()).collect(),
        };

        let mut layers = Vec::new();
        let mut swa_layers = Vec::new();
        let mut moe_layers = Vec::new();
        let mut conv_layers = Vec::new();
        let mut ple_layers = Vec::new();

        for l in 0..num_layers {
            if l == 3 {
                layers.push(DeltaNetLayer::default());
                swa_layers.push(Some(SwaLayer {
                    qkv_w: (0..3 * hidden * hidden).map(|_| next_f()).collect(),
                    qkv_b: (0..3 * hidden).map(|_| next_f()).collect(),
                    w_out: (0..hidden * hidden).map(|_| next_f()).collect(),
                    b_out: (0..hidden).map(|_| next_f()).collect(),
                }));
            } else {
                layers.push(DeltaNetLayer {
                    w_in: (0..pd * hidden).map(|_| next_f()).collect(),
                    b_in: (0..pd).map(|_| next_f()).collect(),
                    w_out: (0..hidden * hidden).map(|_| next_f()).collect(),
                    b_out: (0..hidden).map(|_| next_f()).collect(),
                });
                swa_layers.push(None);
            }
            moe_layers.push(Some(MoeFfn {
                router_w: (0..moe_experts * hidden).map(|_| next_f()).collect(),
                router_b: (0..moe_experts).map(|_| next_f()).collect(),
                experts: (0..moe_experts).map(|_| mk_exp(&mut next_f)).collect(),
                shared: Some(mk_exp(&mut next_f)),
                moe_ff,
                top_k: moe_top_k,
            }));
            conv_layers.push(Some(Conv1dLayer {
                weight: (0..conv_k * hidden).map(|_| next_f()).collect(),
                bias: (0..hidden).map(|_| next_f()).collect(),
                kernel: conv_k,
            }));
            ple_layers.push(Some(PleLayer {
                table: (0..ple_vocab * ple_dim).map(|_| next_f()).collect(),
                proj_w: (0..hidden * ple_dim).map(|_| next_f()).collect(),
                proj_b: (0..hidden).map(|_| next_f()).collect(),
                vocab: ple_vocab,
                dim: ple_dim,
            }));
        }

        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers,
            symlog_critic: false,
            critic_bins: 1,
            schema_hash: 0xABCD_EF01,
            attn_every: 4,
            attn_window: 4,
            moe_experts,
            moe_top_k,
            moe_ff,
            moe_shared_expert: true,
            loop_start: 1,
            loop_end: 3,
            loop_count: 2,
            conv_kernel: conv_k,
            ple_vocab,
            ple_dim,
            mm_dim,
            mm_hidden,
            enc_w: (0..hidden * tab_dim).map(|_| next_f()).collect(),
            enc_b: (0..hidden).map(|_| next_f()).collect(),
            mm_proj: Some(MultimodalProj {
                mm_dim,
                mm_hidden,
                w1: (0..mm_hidden * mm_dim).map(|_| next_f()).collect(),
                b1: (0..mm_hidden).map(|_| next_f()).collect(),
                w2: (0..hidden * mm_hidden).map(|_| next_f()).collect(),
                b2: (0..hidden).map(|_| next_f()).collect(),
            }),
            layers,
            swa_layers,
            moe_layers,
            conv_layers,
            ple_layers,
            heads: vec![DecisionHead::with_kind(
                "act0",
                HeadKind::Discrete,
                3,
                hidden,
                (0..3 * hidden).map(|_| next_f()).collect(),
                (0..3).map(|_| next_f()).collect(),
            )
            .unwrap()],
            critic_w: (0..hidden).map(|_| next_f()).collect(),
            critic_b: vec![0.1],
            event: None,
            halting: None,
            vod: None,
        };

        let bytes = pol.to_safetensors_bytes();
        let loaded = DeltaNetPolicy::from_safetensors_bytes(&bytes).unwrap();
        assert!(loaded.moe_shared_expert);
        assert_eq!(
            (loaded.loop_start, loaded.loop_end, loaded.loop_count),
            (1, 3, 2)
        );
        assert_eq!(loaded.conv_kernel, 3);
        assert_eq!((loaded.ple_vocab, loaded.ple_dim), (8, 4));
        assert_eq!((loaded.mm_dim, loaded.mm_hidden), (3, 16));

        let mut st1 = pol.new_state();
        let mut st2 = loaded.new_state();
        let mut l1 = [0.0f32; 3];
        let mut l2 = [0.0f32; 3];
        for step in 0..5 {
            let obs = [0.1 * step as f32, -0.2, 0.3, 0.4, -0.1, 0.5, -0.6, 0.2];
            pol.step_trunk_with_ple(&obs, step + 3, &mut st1);
            loaded.step_trunk_with_ple(&obs, step + 3, &mut st2);
            pol.head_logits(0, &st1, &mut l1);
            loaded.head_logits(0, &st2, &mut l2);
            for (a, b) in l1.iter().zip(l2.iter()) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "v0.9.5 roundtrip mismatch at step {step}: {a} vs {b}"
                );
            }
        }

        // Distinct PLE IDs produce distinct outputs after identical reset
        st2.reset();
        let mut st_b = loaded.new_state();
        let obs = [0.2; 8];
        loaded.step_trunk_with_ple(&obs, 1, &mut st2);
        loaded.step_trunk_with_ple(&obs, 5, &mut st_b);
        loaded.head_logits(0, &st2, &mut l1);
        loaded.head_logits(0, &st_b, &mut l2);
        assert!(l1.iter().zip(l2.iter()).any(|(a, b)| (a - b).abs() > 1e-5));
    }
}
