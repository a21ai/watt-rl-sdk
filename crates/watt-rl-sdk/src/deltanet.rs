//! Zero-dependency, zero-allocation Gated DeltaNet (+ optional SWA & Sparse MoE) inference
//! and SafeTensors loader/serializer.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::multihead::{DecisionHead, HeadKind};
use crate::policy::{
    dot_f32_fma8, matmat_fma4, matmat_weight_fma4, matvec_fma4, matvec_weight_fma4, wave_stride,
    PolicyError, QuantMatrix, WeightRef, WAVE_BATCH,
};
use crate::runtime::{StateAccess, WaveBufs};

pub const DELTANET_MAX_HEAD_DIM: usize = 64;
pub const DELTANET_MAX_MOE_EXPERTS: usize = 16;
pub const DELTANET_MAX_ATTN_WINDOW: usize = 256;

#[inline]
fn rmsnorm_inv(x: &[f32]) -> f32 {
    let n = x.len() as f32;
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs > 1e15 {
        let inv_m = 1.0 / max_abs;
        let mut sum_sq = 0.0f32;
        for &v in x {
            let s = v * inv_m;
            sum_sq = s.mul_add(s, sum_sq);
        }
        inv_m / (sum_sq / n + 1e-6_f32 * inv_m * inv_m).sqrt()
    } else {
        1.0 / (dot_f32_fma8(x, x) / n + 1e-6_f32).sqrt()
    }
}

#[inline]
fn sigmoid_exact(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

#[derive(Debug, Clone, Default)]
pub struct DeltaNetLayer {
    pub w_in: Vec<f32>,
    pub b_in: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct SwaLayer {
    pub qkv_w: Vec<f32>,
    pub qkv_b: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct MoeExpert {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct MoeFfn {
    pub router_w: Vec<f32>,
    pub router_b: Vec<f32>,
    pub experts: Vec<MoeExpert>,
    pub moe_ff: usize,
    pub top_k: usize,
}

#[derive(Debug, Clone, Default)]
pub struct DeltaNetState {
    pub s: Vec<f32>,
    /// Target flat length of `s` (`num_dn * n_heads * head_dim * head_dim`) so compact per-entity
    /// states (`Mind` shards) can allocate `s` lazily on first touch and reclaim it on `evict`.
    s_len: usize,
    pub dn_slot_map: Vec<usize>,
    pub x: Vec<f32>,
    pub proj: Vec<f32>,
    pub o: Vec<f32>,
    /// Head-contiguous `bf16` SWA key/value ring buffers `[num_swa, n_heads, swa_cap, d]` grown
    /// lazily (`0 -> 4 -> 16 -> 64 -> swa_window`) and shrunk back to `0` on `reset`/`evict`.
    pub swa_k: Vec<u16>,
    pub swa_v: Vec<u16>,
    pub swa_pos: Vec<usize>,
    pub swa_len: Vec<usize>,
    pub swa_slot_map: Vec<usize>,
    pub swa_window: usize,
    pub swa_cap: usize,
    pub moe_hidden: Vec<f32>,
    pub moe_out: Vec<f32>,
    pub moe_acc: Vec<f32>,
    /// Reusable encoded-input scratch `[hidden]` for looped depth (`loops > 1`, `0` allocs).
    pub enc: Vec<f32>,
    /// Reusable previous-loop latent `[hidden]` for adaptive-depth halting (`0` allocs).
    pub prev_x: Vec<f32>,
    /// Reusable 4-stream `mHC` scratch `[4 * hidden]` (empty when `mhc_params` is empty).
    pub mhc_buf: Vec<f32>,
    /// Reusable `mHC` block-input scratch `[hidden]` (empty when `mhc_params` is empty).
    pub mhc_tmp: Vec<f32>,
}

impl DeltaNetState {
    #[must_use]
    pub fn with_dims(num_layers: usize, hidden: usize, n_heads: usize) -> Self {
        let head_dim = hidden.checked_div(n_heads).unwrap_or(0);
        let s_len = num_layers * n_heads * head_dim * head_dim;
        Self {
            s: vec![0.0; s_len],
            s_len,
            dn_slot_map: (0..num_layers).collect(),
            x: vec![0.0; hidden],
            proj: vec![0.0; 3 * hidden + 2 * n_heads],
            o: vec![0.0; hidden],
            swa_slot_map: vec![usize::MAX; num_layers],
            enc: vec![0.0; hidden],
            prev_x: vec![0.0; hidden],
            ..Self::default()
        }
    }

    #[must_use]
    pub fn for_policy(policy: &DeltaNetPolicy) -> Self {
        Self::for_policy_inner(policy, true)
    }

    /// Compact per-entity state omitting transient single-step scratch (`proj`, `moe_hidden`,
    /// `moe_out`, `moe_acc`) and deferring `s` + `swa_k`/`swa_v` allocation until first touch
    /// so untouched/evicted `Mind` slots hold ~0 bytes of RSS.
    #[must_use]
    pub(crate) fn for_policy_compact(policy: &DeltaNetPolicy) -> Self {
        Self::for_policy_inner(policy, false)
    }

    fn for_policy_inner(policy: &DeltaNetPolicy, alloc_scratch: bool) -> Self {
        let head_dim = policy.hidden.checked_div(policy.n_heads).unwrap_or(0);
        let mut swa_slot_map = vec![usize::MAX; policy.num_layers];
        let mut dn_slot_map = vec![usize::MAX; policy.num_layers];
        let (mut num_swa, mut num_dn) = (0usize, 0usize);
        for l in 0..policy.num_layers {
            if policy.swa_layers.get(l).and_then(Option::as_ref).is_some() {
                swa_slot_map[l] = num_swa;
                num_swa += 1;
            } else {
                dn_slot_map[l] = num_dn;
                num_dn += 1;
            }
        }
        let s_len = num_dn * policy.n_heads * head_dim * head_dim;
        let mut st = Self {
            s: if alloc_scratch {
                vec![0.0; s_len]
            } else {
                Vec::new()
            },
            s_len,
            dn_slot_map,
            x: vec![0.0; policy.hidden],
            proj: if alloc_scratch {
                vec![0.0; 3 * policy.hidden + 2 * policy.n_heads]
            } else {
                Vec::new()
            },
            o: vec![0.0; policy.hidden],
            swa_slot_map,
            enc: if alloc_scratch {
                vec![0.0; policy.hidden]
            } else {
                Vec::new()
            },
            prev_x: if alloc_scratch {
                vec![0.0; policy.hidden]
            } else {
                Vec::new()
            },
            ..Self::default()
        };
        if num_swa > 0 && policy.attn_window > 0 {
            // Lazy geometric growth (`0 -> 4 -> 16 -> 64 -> swa_window`): allocate 0 bytes until
            // this entity actually observes its first event.
            (st.swa_pos, st.swa_len, st.swa_window, st.swa_cap) =
                (vec![0; num_swa], vec![0; num_swa], policy.attn_window, 0);
        }
        if alloc_scratch && policy.moe_experts > 0 && policy.moe_ff > 0 {
            st.moe_hidden = vec![0.0; policy.moe_ff];
            st.moe_out = vec![0.0; policy.hidden];
            st.moe_acc = vec![0.0; policy.hidden];
        }
        if alloc_scratch && !policy.mhc_params.is_empty() {
            st.mhc_buf = vec![0.0; crate::mhc::MHC_STREAMS * policy.hidden];
            st.mhc_tmp = vec![0.0; policy.hidden];
        }
        st
    }

    #[inline]
    pub fn reset(&mut self) {
        self.s.fill(0.0);
        self.x.fill(0.0);
        self.o.fill(0.0);
        self.swa_pos.fill(0);
        self.swa_len.fill(0);
        // Release SWA KV buffers on CLOCK eviction/reset so a reused slot never keeps a
        // full-window (`256`-slot) slab pinned for subsequent short-lived entities.
        if self.swa_cap > 0 {
            self.swa_k = Vec::new();
            self.swa_v = Vec::new();
            self.swa_cap = 0;
        }
    }

    /// Reset and drop all bulk recurrent (`s`) and SWA KV (`swa_k`/`swa_v`) allocations so an
    /// explicitly evicted or reset entity returns its memory to the OS allocator immediately.
    #[inline]
    pub(crate) fn release_memory(&mut self) {
        self.reset();
        if !self.s.is_empty() {
            self.s = Vec::new();
        }
    }

    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        self.s.clone_from(&src.s);
        self.s_len = src.s_len;
        self.x.clone_from(&src.x);
        self.swa_k.clone_from(&src.swa_k);
        self.swa_v.clone_from(&src.swa_v);
        self.swa_pos.clone_from(&src.swa_pos);
        self.swa_len.clone_from(&src.swa_len);
        self.swa_cap = src.swa_cap;
        self.swa_window = src.swa_window;
    }

    /// Approximate heap bytes currently owned by this entity's persistent DeltaNet + SWA buffers.
    #[must_use]
    pub fn persistent_heap_bytes(&self) -> usize {
        self.s.capacity() * std::mem::size_of::<f32>()
            + (self.swa_k.capacity() + self.swa_v.capacity()) * std::mem::size_of::<u16>()
    }
}

/// Identifies a single heavy linear projection in [`DeltaNetPolicy::run_layer_with`] for optional
/// lock-free row-parallel assistance on `B = 1` steps (0-ULP bit-identical with serial `matvec_fma4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AssistOp {
    SwaQkv,
    SwaOut,
    InProj,
    OutProj,
    MoeW1(u8),
    MoeW2(u8),
}

#[derive(Debug, Clone)]
pub(crate) struct MoeExpertBf16 {
    w1: QuantMatrix,
    w2: QuantMatrix,
}

/// Opt-in quantized storage for bulk [`DeltaNetPolicy`] weight matrices (`w_in`, `w_out`,
/// `swa.qkv_w`, `swa.w_out`, `moe.experts[*].{w1,w2}`): per-row symmetric 16-row panel-packed
/// `i8` for wide matrices (`in >= 256 && out >= 256`, 4× smaller than `f32`) and 16-row
/// panel-packed `bf16` for narrower matrices, keeping encoder, router, heads, critic, event,
/// biases, norms, and recurrent `S_t` in `f32`.
#[derive(Debug, Clone)]
pub(crate) struct DeltaNetBf16 {
    layers: Vec<(QuantMatrix, QuantMatrix)>,
    swa_layers: Vec<Option<(QuantMatrix, QuantMatrix)>>,
    moe_layers: Vec<Option<Vec<MoeExpertBf16>>>,
}

#[cfg(test)]
impl DeltaNetBf16 {
    pub(crate) fn byte_len(&self) -> usize {
        let mut total = 0usize;
        for (wi, wo) in &self.layers {
            total += wi.byte_len() + wo.byte_len();
        }
        for (qkv, wo) in self.swa_layers.iter().flatten() {
            total += qkv.byte_len() + wo.byte_len();
        }
        for exps in self.moe_layers.iter().flatten() {
            for e in exps {
                total += e.w1.byte_len() + e.w2.byte_len();
            }
        }
        total
    }
}

/// Strategy for executing `B = 1` layer matvecs inside [`DeltaNetPolicy`].
pub(crate) trait MatvecRunner {
    #[allow(clippy::too_many_arguments)]
    fn matvec(
        &self,
        layer: usize,
        op: AssistOp,
        w: WeightRef<'_>,
        b: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
    );
    #[allow(clippy::too_many_arguments)]
    fn matvec_add(
        &self,
        layer: usize,
        op: AssistOp,
        w: WeightRef<'_>,
        b: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
    );
}

pub(crate) struct SerialMatvec;

impl MatvecRunner for SerialMatvec {
    #[inline(always)]
    fn matvec(
        &self,
        _layer: usize,
        _op: AssistOp,
        w: WeightRef<'_>,
        b: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        matvec_weight_fma4::<false>(w, b, x, rows, cols, out);
    }

    #[inline(always)]
    fn matvec_add(
        &self,
        _layer: usize,
        _op: AssistOp,
        w: WeightRef<'_>,
        b: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        matvec_weight_fma4::<true>(w, b, x, rows, cols, out);
    }
}

#[derive(Debug, Clone)]
pub struct DeltaNetPolicy {
    pub obs_dim: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub num_layers: usize,
    /// Recurrent depth loops per event tick (`1..=8`, matching `MultiHeadPolicy::loops`).
    pub loops: u8,
    pub attn_every: usize,
    pub attn_window: usize,
    pub moe_experts: usize,
    pub moe_top_k: usize,
    pub moe_ff: usize,
    /// Metadata-gated (`moe_pre_norm=1`): apply Pre-RMSNorm before MoE router & experts.
    pub moe_pre_norm: bool,
    /// Metadata-gated (`final_norm=1`): apply Final RMSNorm after the last layer before heads.
    pub final_norm: bool,
    /// Metadata-gated (`g_logit_cap=<f32>`): clamp `g_raw + 2.0` to `[-10.0, cap]` before sigmoid.
    pub g_logit_cap: Option<f32>,
    /// Metadata-gated (`qk_norm=1`): apply scale-safe per-head QK-RMSNorm inside SWA layers.
    pub qk_norm: bool,
    /// Optional DeepSeek `mHC` 4-stream Birkhoff Sinkhorn residual parameters (`[num_layers][24]`).
    /// Empty = standard 1-stream residual (`0` overhead).
    pub mhc_params: Vec<[f32; crate::mhc::MHC_PARAMS_PER_LAYER]>,
    pub enc_w: Vec<f32>,
    pub enc_b: Vec<f32>,
    pub layers: Vec<DeltaNetLayer>,
    pub swa_layers: Vec<Option<SwaLayer>>,
    pub moe_layers: Vec<Option<MoeFfn>>,
    pub heads: Vec<DecisionHead>,
    pub critic_w: Vec<f32>,
    pub critic_b: Vec<f32>,
    pub event: Option<crate::events::EventEmbeddings>,
}

impl DeltaNetPolicy {
    #[inline]
    #[must_use]
    pub fn proj_dim(&self) -> usize {
        3 * self.hidden + 2 * self.n_heads
    }

    #[must_use]
    pub fn new_state(&self) -> DeltaNetState {
        DeltaNetState::for_policy(self)
    }

    #[must_use]
    pub(crate) fn new_state_compact(&self) -> DeltaNetState {
        DeltaNetState::for_policy_compact(self)
    }

    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let (parsed, data_blob) = split_safetensors(bytes)?;
        Self::from_parsed(&parsed, data_blob)
    }

    pub(crate) fn from_parsed(parsed: &ParsedHeader, blob: &[u8]) -> Result<Self, PolicyError> {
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
        let loops = (parse_meta_opt(&parsed.meta, "loops", 1).clamp(1, 8)) as u8;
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
        let attn_every = parse_meta_opt(&parsed.meta, "attn_every", 0);
        let attn_window = if attn_every > 0 {
            let w = parse_meta_opt(&parsed.meta, "attn_window", 64);
            if !(1..=DELTANET_MAX_ATTN_WINDOW).contains(&w) {
                return Err(PolicyError::InvalidShape(format!(
                    "deltanet attn_window ({w}) must be in 1..={DELTANET_MAX_ATTN_WINDOW}"
                )));
            }
            w
        } else {
            0
        };
        let moe_experts = parse_meta_opt(&parsed.meta, "moe_experts", 0);
        let (moe_top_k, moe_ff) = if moe_experts > 0 {
            if !(2..=DELTANET_MAX_MOE_EXPERTS).contains(&moe_experts) {
                return Err(PolicyError::InvalidShape(format!(
                    "deltanet moe_experts ({moe_experts}) must be in 2..={DELTANET_MAX_MOE_EXPERTS}"
                )));
            }
            let top_k = parse_meta_opt(&parsed.meta, "moe_top_k", 1).clamp(1, moe_experts);
            let ff = parse_meta_opt(&parsed.meta, "moe_ff", (hidden / 2).max(16));
            if ff == 0 {
                return Err(PolicyError::InvalidShape(
                    "deltanet moe_ff must be > 0".into(),
                ));
            }
            (top_k, ff)
        } else {
            (0, 0)
        };

        let moe_pre_norm = parse_meta_opt(&parsed.meta, "moe_pre_norm", 0) != 0;
        let final_norm = parse_meta_opt(&parsed.meta, "final_norm", 0) != 0;
        let qk_norm = parse_meta_opt(&parsed.meta, "qk_norm", 0) != 0;
        let mhc_streams = parse_meta_opt(&parsed.meta, "mhc_streams", 1);
        let g_logit_cap = match parsed.meta.get("g_logit_cap") {
            None => None,
            Some(raw) => {
                let cap = raw.trim().parse::<f32>().map_err(|_| {
                    PolicyError::InvalidShape(format!("deltanet invalid g_logit_cap `{raw}`"))
                })?;
                if !(cap.is_finite() && cap > -10.0) {
                    return Err(PolicyError::InvalidShape(format!(
                        "deltanet g_logit_cap ({cap}) must be finite and > -10.0"
                    )));
                }
                Some(cap)
            }
        };

        let proj_dim = 3 * hidden + 2 * n_heads;
        let t = &parsed.tensors;
        let (enc_w, enc_b) = read_linear(t, blob, "enc", obs_dim, hidden)?;
        let mut layers = Vec::with_capacity(num_layers);
        let mut swa_layers = Vec::with_capacity(if attn_every > 0 { num_layers } else { 0 });
        let mut moe_layers = Vec::with_capacity(if moe_experts > 0 { num_layers } else { 0 });

        for l in 0..num_layers {
            if attn_every > 0 && (l + 1).is_multiple_of(attn_every) {
                let (qkv_w, qkv_b) =
                    read_linear(t, blob, &format!("layers.{l}.attn.qkv"), hidden, 3 * hidden)?;
                let (w_out, b_out) = read_linear(
                    t,
                    blob,
                    &format!("layers.{l}.attn.out_proj"),
                    hidden,
                    hidden,
                )?;
                layers.push(DeltaNetLayer::default());
                swa_layers.push(Some(SwaLayer {
                    qkv_w,
                    qkv_b,
                    w_out,
                    b_out,
                }));
            } else {
                let (w_in, b_in) =
                    read_linear(t, blob, &format!("layers.{l}.in_proj"), hidden, proj_dim)?;
                let (w_out, b_out) =
                    read_linear(t, blob, &format!("layers.{l}.out_proj"), hidden, hidden)?;
                layers.push(DeltaNetLayer {
                    w_in,
                    b_in,
                    w_out,
                    b_out,
                });
                if attn_every > 0 {
                    swa_layers.push(None);
                }
            }
            if moe_experts > 0 {
                let router_key = format!("layers.{l}.moe.router.weight");
                if t.contains_key(&router_key) {
                    let (router_w, router_b) = read_linear(
                        t,
                        blob,
                        &format!("layers.{l}.moe.router"),
                        hidden,
                        moe_experts,
                    )?;
                    let mut experts = Vec::with_capacity(moe_experts);
                    for e in 0..moe_experts {
                        let (w1, b1) = read_linear(
                            t,
                            blob,
                            &format!("layers.{l}.moe.experts.{e}.w1"),
                            hidden,
                            moe_ff,
                        )?;
                        let (w2, b2) = read_linear(
                            t,
                            blob,
                            &format!("layers.{l}.moe.experts.{e}.w2"),
                            moe_ff,
                            hidden,
                        )?;
                        experts.push(MoeExpert { w1, b1, w2, b2 });
                    }
                    moe_layers.push(Some(MoeFfn {
                        router_w,
                        router_b,
                        experts,
                        moe_ff,
                        top_k: moe_top_k,
                    }));
                } else {
                    moe_layers.push(None);
                }
            }
        }
        if moe_experts > 0 && moe_layers.iter().all(Option::is_none) {
            return Err(PolicyError::InvalidShape(
                "deltanet moe_experts > 0 but no layers.*.moe.router.weight tensors found".into(),
            ));
        }

        let heads = read_actor_heads(parsed, blob, hidden)?;
        if heads.is_empty() {
            return Err(PolicyError::InvalidShape(
                "deltanet safetensors missing actor.0.weight".into(),
            ));
        }
        let (critic_w, critic_b) = if t.contains_key("critic.weight") {
            read_linear(t, blob, "critic", hidden, 1)?
        } else {
            (Vec::new(), Vec::new())
        };
        let event = read_event_tensors(parsed, blob, hidden)?;
        let mut mhc_params = Vec::new();
        if mhc_streams == crate::mhc::MHC_STREAMS {
            mhc_params.reserve(num_layers);
            for l in 0..num_layers {
                let raw = read_f32_tensor(
                    t,
                    blob,
                    &format!("mhc.{l}.params"),
                    &[crate::mhc::MHC_PARAMS_PER_LAYER],
                )?;
                let mut arr = [0.0f32; crate::mhc::MHC_PARAMS_PER_LAYER];
                arr.copy_from_slice(&raw);
                mhc_params.push(arr);
            }
        }
        Ok(Self {
            obs_dim,
            hidden,
            n_heads,
            num_layers,
            loops,
            attn_every,
            attn_window,
            moe_experts,
            moe_top_k,
            moe_ff,
            moe_pre_norm,
            final_norm,
            g_logit_cap,
            qk_norm,
            mhc_params,
            enc_w,
            enc_b,
            layers,
            swa_layers,
            moe_layers,
            heads,
            critic_w,
            critic_b,
            event,
        })
    }

    #[inline]
    pub fn step_trunk(&self, obs: &[f32], state: &mut DeltaNetState) {
        self.step_event_adaptive_with(
            obs,
            &crate::events::EventInput::default(),
            state,
            None,
            None,
            &SerialMatvec,
        );
    }

    #[inline]
    fn encode(&self, obs: &[f32], state: &mut DeltaNetState) {
        let (h_dim, o_dim, d) = (self.hidden, self.obs_dim, self.hidden / self.n_heads);
        assert!(
            obs.len() >= o_dim,
            "obs len {} < obs_dim {o_dim}",
            obs.len()
        );
        let num_dn = self.num_layers
            - self
                .swa_layers
                .iter()
                .take(self.num_layers)
                .filter(|s| s.is_some())
                .count();
        let need_s = num_dn * self.n_heads * d * d;
        if state.s.is_empty() && state.s_len >= need_s {
            state.s.resize(state.s_len, 0.0);
        }
        assert!(
            state.x.len() >= h_dim
                && state.proj.len() >= self.proj_dim()
                && state.o.len() >= h_dim
                && state.dn_slot_map.len() >= self.num_layers
                && state.s.len() >= need_s,
            "DeltaNetState dims smaller than policy dims"
        );
        matvec_fma4(
            &self.enc_w,
            &self.enc_b,
            &obs[..o_dim],
            h_dim,
            o_dim,
            &mut state.x[..h_dim],
        );
    }

    /// Quantize bulk layer/SWA/MoE weight matrices (per-row symmetric `i8` for wide matrices
    /// `rows >= 256 && cols >= 256`, IEEE-754 RNE `bf16` for narrower matrices) and drop the
    /// original `f32` `Vec`s immediately.
    pub(crate) fn quantize_bulk_bf16(&mut self) -> DeltaNetBf16 {
        let h = self.hidden;
        let pd = self.proj_dim();
        let layers = self
            .layers
            .iter_mut()
            .map(|l| {
                let wi = QuantMatrix::quantize(&l.w_in, pd, h);
                let wo = QuantMatrix::quantize(&l.w_out, h, h);
                l.w_in = Vec::new();
                l.w_out = Vec::new();
                (wi, wo)
            })
            .collect();
        let swa_layers = self
            .swa_layers
            .iter_mut()
            .map(|opt| {
                opt.as_mut().map(|s| {
                    let qkv = QuantMatrix::quantize(&s.qkv_w, 3 * h, h);
                    let wo = QuantMatrix::quantize(&s.w_out, h, h);
                    s.qkv_w = Vec::new();
                    s.w_out = Vec::new();
                    (qkv, wo)
                })
            })
            .collect();
        let moe_layers = self
            .moe_layers
            .iter_mut()
            .map(|opt| {
                opt.as_mut().map(|m| {
                    let ff = m.moe_ff;
                    m.experts
                        .iter_mut()
                        .map(|e| {
                            let w1 = QuantMatrix::quantize(&e.w1, ff, h);
                            let w2 = QuantMatrix::quantize(&e.w2, h, ff);
                            e.w1 = Vec::new();
                            e.w2 = Vec::new();
                            MoeExpertBf16 { w1, w2 }
                        })
                        .collect()
                })
            })
            .collect();
        DeltaNetBf16 {
            layers,
            swa_layers,
            moe_layers,
        }
    }

    #[inline]
    pub fn step_event(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut DeltaNetState,
    ) {
        self.step_event_with(obs, ev, state, None, &SerialMatvec);
    }

    #[inline]
    pub(crate) fn step_event_with<R: MatvecRunner>(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut DeltaNetState,
        bf16: Option<&DeltaNetBf16>,
        runner: &R,
    ) {
        self.step_event_adaptive_with(obs, ev, state, None, bf16, runner);
    }

    /// Advance `state` with optional adaptive-depth halting (`0` allocs, mirroring
    /// `MultiHeadPolicy::step_event_adaptive_with` 1:1).
    /// Returns the number of recurrent depth loops executed (`>= 1`).
    #[inline]
    pub(crate) fn step_event_adaptive_with<R: MatvecRunner>(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut DeltaNetState,
        adaptive: Option<crate::runtime::AdaptiveLoops>,
        bf16: Option<&DeltaNetBf16>,
        runner: &R,
    ) -> u8 {
        self.encode(obs, state);
        if let Some(e) = &self.event {
            e.add_into(&mut state.x, ev);
        }
        let (lo, hi, eps) = match adaptive {
            Some(cfg) => {
                let lo = cfg.min_loops.max(1);
                (lo, cfg.max_loops.max(lo), cfg.delta_eps.max(0.0))
            }
            None => {
                let l = self.loops.max(1);
                (l, l, 0.0)
            }
        };
        if hi == 1 {
            self.run_layers_with(state, bf16, runner);
            return 1;
        }
        let h = self.hidden;
        assert!(
            state.enc.len() >= h && state.prev_x.len() >= h,
            "DeltaNetState enc/prev_x len smaller than hidden {h} for loops={hi}"
        );
        state.enc[..h].copy_from_slice(&state.x[..h]);
        self.run_layers_with(state, bf16, runner);
        for step in 2..=hi {
            state.prev_x[..h].copy_from_slice(&state.x[..h]);
            state.x[..h].copy_from_slice(&state.enc[..h]);
            self.run_layers_with(state, bf16, runner);
            if step >= lo && eps > 0.0 {
                let mut sq = 0.0f32;
                for (&a, &b) in state.x[..h].iter().zip(&state.prev_x[..h]) {
                    let d = a - b;
                    sq = d.mul_add(d, sq);
                }
                if (sq / (h as f32)).sqrt() <= eps {
                    return step;
                }
            }
        }
        hi
    }

    /// Look up immutable `(w, b, rows, cols)` for a layer matvec op (used by lock-free `RowAssist`).
    #[inline]
    pub(crate) fn assist_weights<'a>(
        &'a self,
        layer: usize,
        op: AssistOp,
        bf16: Option<&'a DeltaNetBf16>,
    ) -> Option<(WeightRef<'a>, &'a [f32], usize, usize)> {
        let h = self.hidden;
        match op {
            AssistOp::SwaQkv => {
                let swa = self.swa_layers.get(layer)?.as_ref()?;
                let w = match bf16.and_then(|b| b.swa_layers.get(layer)?.as_ref()) {
                    Some((qkv, _)) => qkv.as_ref(),
                    None => WeightRef::F32(&swa.qkv_w),
                };
                Some((w, &swa.qkv_b, 3 * h, h))
            }
            AssistOp::SwaOut => {
                let swa = self.swa_layers.get(layer)?.as_ref()?;
                let w = match bf16.and_then(|b| b.swa_layers.get(layer)?.as_ref()) {
                    Some((_, wo)) => wo.as_ref(),
                    None => WeightRef::F32(&swa.w_out),
                };
                Some((w, &swa.b_out, h, h))
            }
            AssistOp::InProj => {
                let blk = self.layers.get(layer)?;
                let w = match bf16.and_then(|b| b.layers.get(layer)) {
                    Some((wi, _)) => wi.as_ref(),
                    None => WeightRef::F32(&blk.w_in),
                };
                Some((w, &blk.b_in, self.proj_dim(), h))
            }
            AssistOp::OutProj => {
                let blk = self.layers.get(layer)?;
                let w = match bf16.and_then(|b| b.layers.get(layer)) {
                    Some((_, wo)) => wo.as_ref(),
                    None => WeightRef::F32(&blk.w_out),
                };
                Some((w, &blk.b_out, h, h))
            }
            AssistOp::MoeW1(e) => {
                let moe = self.moe_layers.get(layer)?.as_ref()?;
                let ei = usize::from(e);
                let exp = moe.experts.get(ei)?;
                let w = match bf16
                    .and_then(|b| b.moe_layers.get(layer)?.as_ref())
                    .and_then(|exps| exps.get(ei))
                {
                    Some(b) => b.w1.as_ref(),
                    None => WeightRef::F32(&exp.w1),
                };
                Some((w, &exp.b1, moe.moe_ff, h))
            }
            AssistOp::MoeW2(e) => {
                let moe = self.moe_layers.get(layer)?.as_ref()?;
                let ei = usize::from(e);
                let exp = moe.experts.get(ei)?;
                let w = match bf16
                    .and_then(|b| b.moe_layers.get(layer)?.as_ref())
                    .and_then(|exps| exps.get(ei))
                {
                    Some(b) => b.w2.as_ref(),
                    None => WeightRef::F32(&exp.w2),
                };
                Some((w, &exp.b2, h, moe.moe_ff))
            }
        }
    }

    #[inline]
    fn run_layers_with<R: MatvecRunner>(
        &self,
        state: &mut DeltaNetState,
        bf16: Option<&DeltaNetBf16>,
        runner: &R,
    ) {
        let h_dim = self.hidden;
        if self.mhc_params.len() == self.num_layers {
            if state.mhc_buf.len() < crate::mhc::MHC_STREAMS * h_dim {
                state.mhc_buf.resize(crate::mhc::MHC_STREAMS * h_dim, 0.0);
            }
            if state.mhc_tmp.len() < h_dim {
                state.mhc_tmp.resize(h_dim, 0.0);
            }
            crate::mhc::mhc_broadcast(&state.x[..h_dim], &mut state.mhc_buf[..4 * h_dim]);
            for l in 0..self.num_layers {
                let (hr, hp, hpost) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                crate::mhc::mhc_pre_read(&state.mhc_buf[..4 * h_dim], &hp, &mut state.x[..h_dim]);
                state.mhc_tmp[..h_dim].copy_from_slice(&state.x[..h_dim]);
                self.run_layer_with(l, state, bf16, runner);
                for (y, &xi) in state.x[..h_dim].iter_mut().zip(&state.mhc_tmp[..h_dim]) {
                    *y -= xi;
                }
                crate::mhc::mhc_post_merge_inplace(
                    &mut state.mhc_buf[..4 * h_dim],
                    &state.x[..h_dim],
                    &hr,
                    &hpost,
                );
            }
            crate::mhc::mhc_readout(&state.mhc_buf[..4 * h_dim], &mut state.x[..h_dim]);
        } else {
            for l in 0..self.num_layers {
                self.run_layer_with(l, state, bf16, runner);
            }
        }
        if self.final_norm {
            let inv_rms = rmsnorm_inv(&state.x[..h_dim]);
            for v in &mut state.x[..h_dim] {
                *v *= inv_rms;
            }
        }
    }

    #[inline]
    fn run_layer_with<R: MatvecRunner>(
        &self,
        l: usize,
        state: &mut DeltaNetState,
        bf16: Option<&DeltaNetBf16>,
        runner: &R,
    ) {
        let (h_dim, n_heads, pd) = (self.hidden, self.n_heads, self.proj_dim());
        let (d, s_stride) = (h_dim / n_heads, (h_dim / n_heads) * (h_dim / n_heads));
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        // Parameter-free scale-safe Pre-RMSNorm into scratch `state.o[..h_dim]` (0 allocs);
        // residual stays on `state.x`.
        let inv_rms = rmsnorm_inv(&state.x[..h_dim]);
        for (dst, &v) in state.o[..h_dim].iter_mut().zip(&state.x[..h_dim]) {
            *dst = v * inv_rms;
        }

        let (w_out, b_out, out_op) =
            if let Some(swa) = self.swa_layers.get(l).and_then(Option::as_ref) {
                let (qkv_w, wo) =
                    match bf16.and_then(|b| b.swa_layers.get(l).and_then(Option::as_ref)) {
                        Some((q, o)) => (q.as_ref(), o.as_ref()),
                        None => (WeightRef::F32(&swa.qkv_w), WeightRef::F32(&swa.w_out)),
                    };
                runner.matvec(
                    l,
                    AssistOp::SwaQkv,
                    qkv_w,
                    &swa.qkv_b,
                    &state.o[..h_dim],
                    3 * h_dim,
                    h_dim,
                    &mut state.proj[..3 * h_dim],
                );
                Self::swa_attend(l, h_dim, n_heads, d, inv_sqrt_d, self.qk_norm, state);
                (wo, &swa.b_out, AssistOp::SwaOut)
            } else {
                let layer = &self.layers[l];
                let (w_in, wo) = match bf16.and_then(|b| b.layers.get(l)) {
                    Some((i, o)) => (i.as_ref(), o.as_ref()),
                    None => (WeightRef::F32(&layer.w_in), WeightRef::F32(&layer.w_out)),
                };
                runner.matvec(
                    l,
                    AssistOp::InProj,
                    w_in,
                    &layer.b_in,
                    &state.o[..h_dim],
                    pd,
                    h_dim,
                    &mut state.proj[..pd],
                );
                Self::deltanet_recurrence(
                    l,
                    h_dim,
                    n_heads,
                    d,
                    s_stride,
                    inv_sqrt_d,
                    self.g_logit_cap,
                    state,
                );
                (wo, &layer.b_out, AssistOp::OutProj)
            };
        runner.matvec_add(
            l,
            out_op,
            w_out,
            b_out,
            &state.o[..h_dim],
            h_dim,
            h_dim,
            &mut state.x[..h_dim],
        );

        if let Some(moe) = self.moe_layers.get(l).and_then(Option::as_ref) {
            let moe_bf16 = bf16.and_then(|b| b.moe_layers.get(l).and_then(Option::as_ref));
            let moe_in: &[f32] = if self.moe_pre_norm {
                let inv_rms = rmsnorm_inv(&state.x[..h_dim]);
                for (dst, &v) in state.o[..h_dim].iter_mut().zip(&state.x[..h_dim]) {
                    *dst = v * inv_rms;
                }
                &state.o[..h_dim]
            } else {
                &state.x[..h_dim]
            };
            let mut router_logits = [0.0f32; DELTANET_MAX_MOE_EXPERTS];
            let mut router_probs = [0.0f32; DELTANET_MAX_MOE_EXPERTS];
            let mut topk_idx = [0usize; DELTANET_MAX_MOE_EXPERTS];
            let e_cnt = moe.experts.len().min(DELTANET_MAX_MOE_EXPERTS);
            let (top_k, ff) = (moe.top_k.clamp(1, e_cnt), moe.moe_ff);
            matvec_fma4(
                &moe.router_w,
                &moe.router_b,
                moe_in,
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
                .zip(&router_logits[..e_cnt])
            {
                *dst = (lg - max_l).exp();
                sum_e += *dst;
            }
            let inv_z = 1.0 / sum_e.max(1e-30);
            for p in &mut router_probs[..e_cnt] {
                *p *= inv_z;
            }
            let mut used = [false; DELTANET_MAX_MOE_EXPERTS];
            let mut topk_sum = 0.0f32;
            for slot in &mut topk_idx[..top_k] {
                let (mut best_e, mut best_p) = (0usize, f32::NEG_INFINITY);
                for e in 0..e_cnt {
                    if !used[e] && router_probs[e] > best_p {
                        (best_p, best_e) = (router_probs[e], e);
                    }
                }
                used[best_e] = true;
                *slot = best_e;
                topk_sum += router_probs[best_e];
            }
            let inv_topk = 1.0 / topk_sum.max(1e-12);
            state.moe_acc[..h_dim].fill(0.0);
            for &e in &topk_idx[..top_k] {
                let gate = router_probs[e] * inv_topk;
                let exp = &moe.experts[e];
                let (w1, w2) = match moe_bf16.and_then(|v| v.get(e)) {
                    Some(b) => (b.w1.as_ref(), b.w2.as_ref()),
                    None => (WeightRef::F32(&exp.w1), WeightRef::F32(&exp.w2)),
                };
                runner.matvec(
                    l,
                    AssistOp::MoeW1(e as u8),
                    w1,
                    &exp.b1,
                    moe_in,
                    ff,
                    h_dim,
                    &mut state.moe_hidden[..ff],
                );
                for v in &mut state.moe_hidden[..ff] {
                    *v *= sigmoid_exact(*v);
                }
                runner.matvec(
                    l,
                    AssistOp::MoeW2(e as u8),
                    w2,
                    &exp.b2,
                    &state.moe_hidden[..ff],
                    h_dim,
                    ff,
                    &mut state.moe_out[..h_dim],
                );
                for (acc, &y) in state.moe_acc[..h_dim]
                    .iter_mut()
                    .zip(&state.moe_out[..h_dim])
                {
                    *acc = gate.mul_add(y, *acc);
                }
            }
            for (xi, &ai) in state.x[..h_dim].iter_mut().zip(&state.moe_acc[..h_dim]) {
                *xi += ai;
            }
        }
    }

    #[inline]
    fn next_swa_cap(cur: usize, w_max: usize) -> usize {
        let next = if cur == 0 { 4 } else { cur.saturating_mul(4) };
        next.min(w_max)
    }

    /// Grow all SWA layers' head-contiguous `bf16` KV ring buffers geometrically
    /// (`0 -> 4 -> 16 -> 64 -> w_max`). Only called while `swa_cap < w_max`, before any ring
    /// wraparound has occurred (`swa_pos[s] == swa_len[s] <= old_cap`).
    #[cold]
    fn grow_swa_kv(
        state: &mut DeltaNetState,
        h_dim: usize,
        n_heads: usize,
        d: usize,
        w_max: usize,
    ) {
        let num_swa = state.swa_len.len();
        let old_cap = state.swa_cap;
        let new_cap = Self::next_swa_cap(old_cap, w_max);
        let new_total = num_swa * new_cap * h_dim;
        let mut new_k = vec![0u16; new_total];
        let mut new_v = vec![0u16; new_total];
        if old_cap > 0 {
            let old_head_stride = old_cap * d;
            let new_head_stride = new_cap * d;
            for s in 0..num_swa {
                let len = state.swa_len[s].min(old_cap);
                if len == 0 {
                    continue;
                }
                let copy_elems = len * d;
                let old_ring = s * old_cap * h_dim;
                let new_ring = s * new_cap * h_dim;
                for head in 0..n_heads {
                    let src_off = old_ring + head * old_head_stride;
                    let dst_off = new_ring + head * new_head_stride;
                    new_k[dst_off..dst_off + copy_elems]
                        .copy_from_slice(&state.swa_k[src_off..src_off + copy_elems]);
                    new_v[dst_off..dst_off + copy_elems]
                        .copy_from_slice(&state.swa_v[src_off..src_off + copy_elems]);
                }
            }
        }
        state.swa_k = new_k;
        state.swa_v = new_v;
        state.swa_cap = new_cap;
    }

    #[inline]
    fn dot_f32_bf16_fma8(q: &[f32], k: &[u16]) -> f32 {
        use crate::policy::bf16_to_f32;
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (qc, qr) = q.as_chunks::<4>();
        let (kc, kr) = k.as_chunks::<4>();
        for (qv, kv) in qc.iter().zip(kc) {
            a0 = qv[0].mul_add(bf16_to_f32(kv[0]), a0);
            a1 = qv[1].mul_add(bf16_to_f32(kv[1]), a1);
            a2 = qv[2].mul_add(bf16_to_f32(kv[2]), a2);
            a3 = qv[3].mul_add(bf16_to_f32(kv[3]), a3);
        }
        let mut sum = (a0 + a1) + (a2 + a3);
        for (&qv, &kv) in qr.iter().zip(kr) {
            sum = qv.mul_add(bf16_to_f32(kv), sum);
        }
        sum
    }

    #[inline]
    fn swa_attend(
        l: usize,
        h_dim: usize,
        n_heads: usize,
        d: usize,
        inv_sqrt_d: f32,
        qk_norm: bool,
        state: &mut DeltaNetState,
    ) {
        use crate::policy::{bf16_to_f32, f32_to_bf16_rne};
        if qk_norm {
            for head in 0..n_heads {
                let h_off = head * d;
                let inv_q = rmsnorm_inv(&state.proj[h_off..h_off + d]);
                for v in &mut state.proj[h_off..h_off + d] {
                    *v *= inv_q;
                }
                let inv_k = rmsnorm_inv(&state.proj[h_dim + h_off..h_dim + h_off + d]);
                for v in &mut state.proj[h_dim + h_off..h_dim + h_off + d] {
                    *v *= inv_k;
                }
            }
        }
        let mut swa_scores = [0.0f32; DELTANET_MAX_ATTN_WINDOW];
        let (swa_idx, w_max) = (
            state.swa_slot_map[l],
            state.swa_window.min(DELTANET_MAX_ATTN_WINDOW),
        );
        if state.swa_len[swa_idx] >= state.swa_cap && state.swa_cap < w_max {
            Self::grow_swa_kv(state, h_dim, n_heads, d, w_max);
        }
        let w_cap = state.swa_cap;
        let q_all = &state.proj[..h_dim];
        // Head-contiguous bf16 KV ring `[num_swa, n_heads, w_cap, d]` so each head's window
        // scan is strictly sequential in memory at 2x lower bandwidth than f32.
        let (ring_base, slot) = (swa_idx * w_cap * h_dim, state.swa_pos[swa_idx]);
        let head_ring_stride = w_cap * d;
        for head in 0..n_heads {
            let h_off = head * d;
            let dst_base = ring_base + head * head_ring_stride + slot * d;
            for (dst, &src) in state.swa_k[dst_base..dst_base + d]
                .iter_mut()
                .zip(&state.proj[h_dim + h_off..h_dim + h_off + d])
            {
                *dst = f32_to_bf16_rne(src);
            }
            for (dst, &src) in state.swa_v[dst_base..dst_base + d]
                .iter_mut()
                .zip(&state.proj[2 * h_dim + h_off..2 * h_dim + h_off + d])
            {
                *dst = f32_to_bf16_rne(src);
            }
        }
        state.swa_pos[swa_idx] = if w_cap < w_max {
            slot + 1
        } else {
            (slot + 1) % w_max
        };
        let cur_len = (state.swa_len[swa_idx] + 1).min(w_max);
        state.swa_len[swa_idx] = cur_len;

        for head in 0..n_heads {
            let h_off = head * d;
            let q_h = &q_all[h_off..h_off + d];
            let head_base = ring_base + head * head_ring_stride;
            let k_head = &state.swa_k[head_base..head_base + cur_len * d];
            let v_head = &state.swa_v[head_base..head_base + cur_len * d];
            let mut max_s = f32::NEG_INFINITY;
            for (t, sc) in swa_scores[..cur_len].iter_mut().enumerate() {
                let s = Self::dot_f32_bf16_fma8(q_h, &k_head[t * d..(t + 1) * d]) * inv_sqrt_d;
                *sc = s;
                max_s = max_s.max(s);
            }
            let mut sum_e = 0.0f32;
            for sc in &mut swa_scores[..cur_len] {
                *sc = (*sc - max_s).exp();
                sum_e += *sc;
            }
            let inv_sum = 1.0 / sum_e.max(1e-30);
            let o_h = &mut state.o[h_off..h_off + d];
            o_h.fill(0.0);
            for (t, &e) in swa_scores[..cur_len].iter().enumerate() {
                let w = e * inv_sum;
                for (oj, &vb) in o_h.iter_mut().zip(&v_head[t * d..(t + 1) * d]) {
                    *oj = w.mul_add(bf16_to_f32(vb), *oj);
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn deltanet_recurrence(
        l: usize,
        h_dim: usize,
        n_heads: usize,
        d: usize,
        s_stride: usize,
        inv_sqrt_d: f32,
        g_logit_cap: Option<f32>,
        state: &mut DeltaNetState,
    ) {
        if state.s.is_empty() && state.s_len > 0 {
            state.s.resize(state.s_len, 0.0);
        }
        let (mut q_buf, mut k_buf, mut sk_buf, mut delta_buf) = (
            [0.0f32; DELTANET_MAX_HEAD_DIM],
            [0.0f32; DELTANET_MAX_HEAD_DIM],
            [0.0f32; DELTANET_MAX_HEAD_DIM],
            [0.0f32; DELTANET_MAX_HEAD_DIM],
        );
        for head in 0..n_heads {
            let q_raw = &state.proj[head * d..(head + 1) * d];
            let k_raw = &state.proj[h_dim + head * d..h_dim + (head + 1) * d];
            let v = &state.proj[2 * h_dim + head * d..2 * h_dim + (head + 1) * d];
            let beta = sigmoid_exact(state.proj[3 * h_dim + head]);
            let g_logit = state.proj[3 * h_dim + n_heads + head] + 2.0;
            let g = sigmoid_exact(match g_logit_cap {
                Some(cap) => g_logit.clamp(-10.0, cap),
                None => g_logit,
            });
            for i in 0..d {
                q_buf[i] = q_raw[i].tanh() * inv_sqrt_d;
                k_buf[i] = k_raw[i].tanh() * inv_sqrt_d;
                sk_buf[i] = 0.0;
            }
            let dn_idx = state.dn_slot_map[l];
            let s_base = (dn_idx * n_heads + head) * s_stride;
            let s_mat = &mut state.s[s_base..s_base + s_stride];
            for (i, &ki) in k_buf[..d].iter().enumerate() {
                let kg = ki * g;
                for (sk_j, &s_ij) in sk_buf[..d].iter_mut().zip(&s_mat[i * d..(i + 1) * d]) {
                    *sk_j = s_ij.mul_add(kg, *sk_j);
                }
            }
            for ((dj, &vj), &skj) in delta_buf[..d].iter_mut().zip(v).zip(&sk_buf[..d]) {
                *dj = beta * (vj - skj);
            }
            let o_h = &mut state.o[head * d..(head + 1) * d];
            o_h.fill(0.0);
            for i in 0..d {
                let (ki, qi) = (k_buf[i], q_buf[i]);
                for ((s_ij, &dj), oj) in s_mat[i * d..(i + 1) * d]
                    .iter_mut()
                    .zip(&delta_buf[..d])
                    .zip(o_h.iter_mut())
                {
                    *s_ij = (*s_ij).mul_add(g, ki * dj);
                    *oj = (*s_ij).mul_add(qi, *oj);
                }
            }
        }
    }

    /// Batched wave forward pass over `batch` (`1..=WAVE_BATCH`) independent entities (`0` allocs):
    /// streams every large weight matrix (`enc`, `in_proj`/`qkv`, `out_proj`, `moe` router & experts)
    /// once across the entire wave via register-tiled GEMM.
    #[cfg(test)]
    pub(crate) fn step_events_batch<S: StateAccess<DeltaNetState>>(
        &self,
        batch: usize,
        obs_flat: &[f32],
        evs: &[crate::events::EventInput<'_>],
        bufs: &mut WaveBufs,
        states: &mut S,
    ) -> u8 {
        self.step_events_batch_with(batch, obs_flat, evs, None, None, bufs, states)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_events_batch_with<S: StateAccess<DeltaNetState>>(
        &self,
        batch: usize,
        obs_flat: &[f32],
        evs: &[crate::events::EventInput<'_>],
        adaptive: Option<crate::runtime::AdaptiveLoops>,
        bf16: Option<&DeltaNetBf16>,
        bufs: &mut WaveBufs,
        states: &mut S,
    ) -> u8 {
        debug_assert!((1..=WAVE_BATCH).contains(&batch));
        let (h_dim, o_dim) = (self.hidden, self.obs_dim);
        let n = wave_stride(batch);

        // 1. Batched encoder: [h_dim, o_dim] × [o_dim, n] -> [h_dim, n], then scatter + event tokens.
        bufs.x_t[..o_dim * n].fill(0.0);
        for i in 0..batch {
            let obs = &obs_flat[i * o_dim..(i + 1) * o_dim];
            for (k, &v) in obs.iter().enumerate() {
                bufs.x_t[k * n + i] = v;
            }
        }
        matmat_fma4::<false>(
            &self.enc_w,
            &self.enc_b,
            &bufs.x_t,
            h_dim,
            o_dim,
            batch,
            &mut bufs.y_t,
        );
        for (i, ev) in evs.iter().enumerate().take(batch) {
            let dst = &mut bufs.x_batch[i * h_dim..(i + 1) * h_dim];
            for (r, d_slot) in dst.iter_mut().enumerate() {
                *d_slot = bufs.y_t[r * n + i];
            }
            if let Some(e) = &self.event {
                e.add_into(dst, ev);
            }
        }

        let (lo, hi, eps) = match adaptive {
            Some(cfg) => {
                let lo = cfg.min_loops.max(1);
                (lo, cfg.max_loops.max(lo), cfg.delta_eps.max(0.0))
            }
            None => {
                let l = self.loops.max(1);
                (l, l, 0.0)
            }
        };
        if hi > 1 {
            bufs.enc_batch[..batch * h_dim].copy_from_slice(&bufs.x_batch[..batch * h_dim]);
        }

        let mut active = [0usize; WAVE_BATCH];
        for (i, slot) in active.iter_mut().enumerate().take(batch) {
            *slot = i;
        }
        let mut m = batch;
        let mut ran = [1u8; WAVE_BATCH];

        for step in 1..=hi {
            if step >= 2 {
                for &idx in &active[..m] {
                    let range = idx * h_dim..(idx + 1) * h_dim;
                    bufs.loop_prev[range.clone()].copy_from_slice(&bufs.x_batch[range.clone()]);
                    bufs.x_batch[range.clone()].copy_from_slice(&bufs.enc_batch[range]);
                }
            }
            self.run_layers_batch_with(&active[..m], bf16, bufs, states);
            for &idx in &active[..m] {
                ran[idx] = step;
            }
            if step >= 2 && step >= lo && eps > 0.0 && step < hi {
                let mut next_m = 0usize;
                for j in 0..m {
                    let idx = active[j];
                    let cur = &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim];
                    let prev = &bufs.loop_prev[idx * h_dim..(idx + 1) * h_dim];
                    let mut sq = 0.0f32;
                    for (&a, &b) in cur.iter().zip(prev) {
                        let d = a - b;
                        sq = d.mul_add(d, sq);
                    }
                    if (sq / (h_dim as f32)).sqrt() > eps {
                        active[next_m] = idx;
                        next_m += 1;
                    }
                }
                m = next_m;
                if m == 0 {
                    break;
                }
            }
        }

        // Mirror final latent onto each entity's `state.x`.
        for i in 0..batch {
            let src = &bufs.x_batch[i * h_dim..(i + 1) * h_dim];
            states.with_state(i, |st| st.x[..h_dim].copy_from_slice(src));
        }
        ran[batch - 1]
    }

    fn run_layers_batch_with<S: StateAccess<DeltaNetState>>(
        &self,
        active: &[usize],
        bf16: Option<&DeltaNetBf16>,
        bufs: &mut WaveBufs,
        states: &mut S,
    ) {
        let m = active.len();
        debug_assert!((1..=WAVE_BATCH).contains(&m));
        let (h_dim, n_heads, pd) = (self.hidden, self.n_heads, self.proj_dim());
        let (d, s_stride) = (h_dim / n_heads, (h_dim / n_heads) * (h_dim / n_heads));
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let n = wave_stride(m);
        let use_mhc = self.mhc_params.len() == self.num_layers;
        let mhc_stride = crate::mhc::MHC_STREAMS * h_dim;
        if use_mhc {
            for &idx in active {
                crate::mhc::mhc_broadcast(
                    &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim],
                    &mut bufs.mhc_buf[idx * mhc_stride..(idx + 1) * mhc_stride],
                );
            }
        }

        // Batched layers (DeltaNet / SWA + optional expert-grouped MoE) over `active[..m]`.
        for l in 0..self.num_layers {
            if use_mhc {
                let (_, hp, _) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                for &idx in active {
                    crate::mhc::mhc_pre_read(
                        &bufs.mhc_buf[idx * mhc_stride..(idx + 1) * mhc_stride],
                        &hp,
                        &mut bufs.x_batch[idx * h_dim..(idx + 1) * h_dim],
                    );
                    bufs.mhc_tmp[idx * h_dim..(idx + 1) * h_dim]
                        .copy_from_slice(&bufs.x_batch[idx * h_dim..(idx + 1) * h_dim]);
                }
            }
            // Parameter-free scale-safe Pre-RMSNorm written directly into K-major `x_t[r * n + pos]`.
            bufs.x_t[..h_dim * n].fill(0.0);
            for (pos, &idx) in active.iter().enumerate() {
                let x = &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim];
                let inv_rms = rmsnorm_inv(x);
                for (r, &v) in x.iter().enumerate() {
                    bufs.x_t[r * n + pos] = v * inv_rms;
                }
            }

            let (w_out, b_out) = if let Some(swa) = self.swa_layers.get(l).and_then(Option::as_ref)
            {
                let (qkv_w, wo) =
                    match bf16.and_then(|b| b.swa_layers.get(l).and_then(Option::as_ref)) {
                        Some((q, o)) => (q.as_ref(), o.as_ref()),
                        None => (WeightRef::F32(&swa.qkv_w), WeightRef::F32(&swa.w_out)),
                    };
                let qkv_dim = 3 * h_dim;
                matmat_weight_fma4::<false>(
                    qkv_w,
                    &swa.qkv_b,
                    &bufs.x_t,
                    qkv_dim,
                    h_dim,
                    m,
                    &mut bufs.y_t,
                );
                bufs.x_t[..h_dim * n].fill(0.0);
                for (pos, &idx) in active.iter().enumerate() {
                    states.with_state(idx, |st| {
                        std::mem::swap(&mut st.proj, &mut bufs.proj);
                        for r in 0..qkv_dim {
                            st.proj[r] = bufs.y_t[r * n + pos];
                        }
                        Self::swa_attend(l, h_dim, n_heads, d, inv_sqrt_d, self.qk_norm, st);
                        std::mem::swap(&mut st.proj, &mut bufs.proj);
                        for r in 0..h_dim {
                            bufs.x_t[r * n + pos] = st.o[r];
                        }
                    });
                }
                (wo, &swa.b_out)
            } else {
                let layer = &self.layers[l];
                let (w_in, wo) = match bf16.and_then(|b| b.layers.get(l)) {
                    Some((i, o)) => (i.as_ref(), o.as_ref()),
                    None => (WeightRef::F32(&layer.w_in), WeightRef::F32(&layer.w_out)),
                };
                matmat_weight_fma4::<false>(
                    w_in,
                    &layer.b_in,
                    &bufs.x_t,
                    pd,
                    h_dim,
                    m,
                    &mut bufs.y_t,
                );
                bufs.x_t[..h_dim * n].fill(0.0);
                for (pos, &idx) in active.iter().enumerate() {
                    states.with_state(idx, |st| {
                        std::mem::swap(&mut st.proj, &mut bufs.proj);
                        for r in 0..pd {
                            st.proj[r] = bufs.y_t[r * n + pos];
                        }
                        Self::deltanet_recurrence(
                            l,
                            h_dim,
                            n_heads,
                            d,
                            s_stride,
                            inv_sqrt_d,
                            self.g_logit_cap,
                            st,
                        );
                        std::mem::swap(&mut st.proj, &mut bufs.proj);
                        for r in 0..h_dim {
                            bufs.x_t[r * n + pos] = st.o[r];
                        }
                    });
                }
                (wo, &layer.b_out)
            };

            matmat_weight_fma4::<false>(w_out, b_out, &bufs.x_t, h_dim, h_dim, m, &mut bufs.y_t);
            for (pos, &idx) in active.iter().enumerate() {
                let dst = &mut bufs.x_batch[idx * h_dim..(idx + 1) * h_dim];
                for (r, xi) in dst.iter_mut().enumerate() {
                    *xi += bufs.y_t[r * n + pos];
                }
            }

            if let Some(moe) = self.moe_layers.get(l).and_then(Option::as_ref) {
                let e_cnt = moe.experts.len().min(DELTANET_MAX_MOE_EXPERTS);
                let (top_k, ff) = (moe.top_k.clamp(1, e_cnt), moe.moe_ff);
                if self.moe_pre_norm {
                    for &idx in active {
                        let x = &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim];
                        let inv_rms = rmsnorm_inv(x);
                        let dst = &mut bufs.prev_x[idx * h_dim..(idx + 1) * h_dim];
                        for (d_slot, &v) in dst.iter_mut().zip(x) {
                            *d_slot = v * inv_rms;
                        }
                    }
                }
                let moe_src: &[f32] = if self.moe_pre_norm {
                    &bufs.prev_x
                } else {
                    &bufs.x_batch
                };
                bufs.x_t[..h_dim * n].fill(0.0);
                for (pos, &idx) in active.iter().enumerate() {
                    let x = &moe_src[idx * h_dim..(idx + 1) * h_dim];
                    for (r, &v) in x.iter().enumerate() {
                        bufs.x_t[r * n + pos] = v;
                    }
                }
                matmat_fma4::<false>(
                    &moe.router_w,
                    &moe.router_b,
                    &bufs.x_t,
                    e_cnt,
                    h_dim,
                    m,
                    &mut bufs.y_t,
                );
                let mut item_exp = [[0usize; DELTANET_MAX_MOE_EXPERTS]; WAVE_BATCH];
                let mut item_gate = [[0.0f32; DELTANET_MAX_MOE_EXPERTS]; WAVE_BATCH];
                for pos in 0..m {
                    let mut probs = [0.0f32; DELTANET_MAX_MOE_EXPERTS];
                    let mut max_l = f32::NEG_INFINITY;
                    for (e, p) in probs.iter_mut().enumerate().take(e_cnt) {
                        let lg = bufs.y_t[e * n + pos];
                        *p = lg;
                        max_l = max_l.max(lg);
                    }
                    let mut sum_e = 0.0f32;
                    for p in &mut probs[..e_cnt] {
                        *p = (*p - max_l).exp();
                        sum_e += *p;
                    }
                    let inv_z = 1.0 / sum_e.max(1e-30);
                    for p in &mut probs[..e_cnt] {
                        *p *= inv_z;
                    }
                    let mut used = [false; DELTANET_MAX_MOE_EXPERTS];
                    let mut topk_sum = 0.0f32;
                    for exp_slot in item_exp[pos].iter_mut().take(top_k) {
                        let (mut best_e, mut best_p) = (0usize, f32::NEG_INFINITY);
                        for e in 0..e_cnt {
                            if !used[e] && probs[e] > best_p {
                                (best_p, best_e) = (probs[e], e);
                            }
                        }
                        used[best_e] = true;
                        *exp_slot = best_e;
                        topk_sum += probs[best_e];
                    }
                    let inv_topk = 1.0 / topk_sum.max(1e-12);
                    for slot in 0..top_k {
                        item_gate[pos][slot] = probs[item_exp[pos][slot]] * inv_topk;
                    }
                }

                let moe_bf16 = bf16.and_then(|b| b.moe_layers.get(l).and_then(Option::as_ref));
                for &idx in active {
                    bufs.z_t[idx * h_dim..(idx + 1) * h_dim].fill(0.0);
                }
                for e in 0..e_cnt {
                    let mut active_idx = [0usize; WAVE_BATCH];
                    let mut active_gate = [0.0f32; WAVE_BATCH];
                    let mut em = 0usize;
                    for (pos, &idx) in active.iter().enumerate() {
                        for slot in 0..top_k {
                            if item_exp[pos][slot] == e {
                                active_idx[em] = idx;
                                active_gate[em] = item_gate[pos][slot];
                                em += 1;
                                break;
                            }
                        }
                    }
                    if em == 0 {
                        continue;
                    }
                    let exp = &moe.experts[e];
                    let (w1, w2) = match moe_bf16.and_then(|v| v.get(e)) {
                        Some(b) => (b.w1.as_ref(), b.w2.as_ref()),
                        None => (WeightRef::F32(&exp.w1), WeightRef::F32(&exp.w2)),
                    };
                    let mn = wave_stride(em);
                    bufs.x_t[..h_dim * mn].fill(0.0);
                    for (j, &idx) in active_idx[..em].iter().enumerate() {
                        let x = &moe_src[idx * h_dim..(idx + 1) * h_dim];
                        for (r, &v) in x.iter().enumerate() {
                            bufs.x_t[r * mn + j] = v;
                        }
                    }
                    matmat_weight_fma4::<false>(
                        w1,
                        &exp.b1,
                        &bufs.x_t,
                        ff,
                        h_dim,
                        em,
                        &mut bufs.y_t,
                    );
                    for v in &mut bufs.y_t[..ff * mn] {
                        *v *= sigmoid_exact(*v);
                    }
                    matmat_weight_fma4::<false>(
                        w2,
                        &exp.b2,
                        &bufs.y_t,
                        h_dim,
                        ff,
                        em,
                        &mut bufs.x_t,
                    );
                    for j in 0..em {
                        let (idx, gate) = (active_idx[j], active_gate[j]);
                        let acc = &mut bufs.z_t[idx * h_dim..(idx + 1) * h_dim];
                        for (r, a) in acc.iter_mut().enumerate() {
                            *a = gate.mul_add(bufs.x_t[r * mn + j], *a);
                        }
                    }
                }
                for &idx in active {
                    let range = idx * h_dim..(idx + 1) * h_dim;
                    for (xi, &ai) in bufs.x_batch[range.clone()].iter_mut().zip(&bufs.z_t[range]) {
                        *xi += ai;
                    }
                }
            }
            if use_mhc {
                let (hr, _, hpost) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                for &idx in active {
                    let range = idx * h_dim..(idx + 1) * h_dim;
                    for (y, &xi) in bufs.x_batch[range.clone()]
                        .iter_mut()
                        .zip(&bufs.mhc_tmp[range])
                    {
                        *y -= xi;
                    }
                    crate::mhc::mhc_post_merge_inplace(
                        &mut bufs.mhc_buf[idx * mhc_stride..(idx + 1) * mhc_stride],
                        &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim],
                        &hr,
                        &hpost,
                    );
                }
            }
        }
        if use_mhc {
            for &idx in active {
                crate::mhc::mhc_readout(
                    &bufs.mhc_buf[idx * mhc_stride..(idx + 1) * mhc_stride],
                    &mut bufs.x_batch[idx * h_dim..(idx + 1) * h_dim],
                );
            }
        }

        // Optional Final RMSNorm applied per loop iteration (matches `run_layers_with`).
        if self.final_norm {
            for &idx in active {
                let x = &mut bufs.x_batch[idx * h_dim..(idx + 1) * h_dim];
                let inv_rms = rmsnorm_inv(x);
                for v in x.iter_mut() {
                    *v *= inv_rms;
                }
            }
        }
    }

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
}

pub(crate) fn parse_head_kind(raw: &str) -> Option<HeadKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "discrete" | "d" => Some(HeadKind::Discrete),
        "binary" | "sigmoid" | "b" => Some(HeadKind::BinarySigmoid),
        "continuous" | "cont" | "c" => Some(HeadKind::Continuous),
        "listwise" | "l" => Some(HeadKind::Listwise),
        "rank" | "r" => Some(HeadKind::Rank),
        _ => None,
    }
}

pub(crate) fn parse_meta_opt(meta: &HashMap<String, String>, key: &str, default: usize) -> usize {
    meta.get(key)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default)
}

/// Read `{prefix}.weight` `[in_dim, out_dim]` (transposed to `[out_dim, in_dim]`) + `{prefix}.bias`.
pub(crate) fn read_linear(
    t: &HashMap<String, TensorInfo>,
    blob: &[u8],
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), PolicyError> {
    let w = read_f32_tensor(t, blob, &format!("{prefix}.weight"), &[in_dim, out_dim])?;
    let b = read_f32_tensor(t, blob, &format!("{prefix}.bias"), &[out_dim])?;
    Ok((transpose_2d(&w, in_dim, out_dim), b))
}

/// Append `{prefix}.weight` `[in_dim, out_dim]` (transposed from `[out_dim, in_dim]`) + `{prefix}.bias`.
pub(crate) fn push_linear(
    tensors: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    prefix: &str,
    w: &[f32],
    b: &[f32],
    out_dim: usize,
    in_dim: usize,
) {
    tensors.push((
        format!("{prefix}.weight"),
        vec![in_dim, out_dim],
        transpose_2d(w, out_dim, in_dim),
    ));
    tensors.push((format!("{prefix}.bias"), vec![out_dim], b.to_vec()));
}

pub(crate) fn push_actor_tensors(
    tensors: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    heads: &[DecisionHead],
    hidden: usize,
) {
    for (h, head) in heads.iter().enumerate() {
        push_linear(
            tensors,
            &format!("actor.{h}"),
            &head.weight,
            &head.bias,
            head.num_actions,
            hidden,
        );
    }
}

pub(crate) fn push_head_meta(hdr: &mut String, heads: &[DecisionHead]) {
    let names: Vec<String> = heads
        .iter()
        .map(|h| h.name.replace(['"', ',', '\\'], "_"))
        .collect();
    let kinds: Vec<&str> = heads
        .iter()
        .map(|h| match h.kind {
            HeadKind::Discrete => "discrete",
            HeadKind::BinarySigmoid => "binary",
            HeadKind::Continuous => "continuous",
            HeadKind::Listwise => "listwise",
            HeadKind::Rank => "rank",
        })
        .collect();
    let _ = write!(
        hdr,
        ",\"head_names\":\"{}\",\"head_kinds\":\"{}\"",
        names.join(","),
        kinds.join(",")
    );
}

pub(crate) fn read_actor_heads(
    parsed: &ParsedHeader,
    blob: &[u8],
    hidden: usize,
) -> Result<Vec<DecisionHead>, PolicyError> {
    let mut head_kinds = Vec::new();
    if let Some(csv) = parsed.meta.get("head_kinds") {
        for raw in csv.split(',').filter(|s| !s.trim().is_empty()) {
            let kind = parse_head_kind(raw).ok_or_else(|| {
                PolicyError::InvalidShape(format!(
                    "unknown head kind `{}`",
                    raw.trim().to_ascii_lowercase()
                ))
            })?;
            head_kinds.push(kind);
        }
    }
    let head_names: Vec<String> = parsed
        .meta
        .get("head_names")
        .map(|csv| csv.split(',').map(|s| s.trim().to_string()).collect())
        .unwrap_or_default();
    let mut heads = Vec::new();
    for hi in 0.. {
        let Some(info) = parsed.tensors.get(&format!("actor.{hi}.weight")) else {
            break;
        };
        if info.shape.len() != 2 || info.shape[0] != hidden {
            return Err(PolicyError::InvalidShape(format!(
                "actor.{hi}.weight shape {:?} incompatible with hidden={hidden}",
                info.shape
            )));
        }
        let act_dim = info.shape[1];
        let (w, b) = read_linear(
            &parsed.tensors,
            blob,
            &format!("actor.{hi}"),
            hidden,
            act_dim,
        )?;
        let name = head_names
            .get(hi)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("head_{hi}"));
        let kind = head_kinds.get(hi).copied().unwrap_or(HeadKind::Discrete);
        heads.push(DecisionHead::with_kind(name, kind, act_dim, hidden, w, b)?);
    }
    Ok(heads)
}

pub(crate) fn push_event_meta(hdr: &mut String, ev: &crate::events::EventEmbeddings) {
    let _ = write!(
        hdr,
        ",\"event_tokens\":\"1\",\"event_v_type\":\"{}\",\"event_v_ent\":\"{}\",\"event_txt_dim\":\"{}\",\"event_dt_scales\":\"4\"",
        ev.v_type, ev.v_ent, ev.txt_dim
    );
    if ev.ref_dim > 0 {
        let _ = write!(
            hdr,
            ",\"{}\":\"{}\",\"{}\":\"{}\"",
            watt_train_schema::export::EVENT_REF_DIM,
            ev.ref_dim,
            watt_train_schema::export::EVENT_REF_CTX_DIM,
            watt_train_schema::REF_CTX_DIM
        );
    }
}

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
    if ev.ref_dim > 0 {
        tensors.push((
            watt_train_schema::export::EVENT_REF_WEIGHT.into(),
            vec![ev.ref_dim, ev.hidden],
            ev.ref_w.clone(),
        ));
    }
}

pub(crate) fn read_event_tensors(
    parsed: &ParsedHeader,
    blob: &[u8],
    hidden: usize,
) -> Result<Option<crate::events::EventEmbeddings>, PolicyError> {
    if parsed.meta.get("event_tokens").map(String::as_str) != Some("1") {
        return Ok(None);
    }
    let meta_n = |k: &str| {
        parsed
            .meta
            .get(k)
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| {
                PolicyError::InvalidShape(format!("event_tokens=1 needs __metadata__.{k}"))
            })
    };
    let (v_type, v_ent) = (meta_n("event_v_type")?, meta_n("event_v_ent")?);
    let txt_dim = parse_meta_opt(&parsed.meta, "event_txt_dim", 0);
    let ref_dim = parse_meta_opt(&parsed.meta, watt_train_schema::export::EVENT_REF_DIM, 0);
    if let Some(raw_ctx) = parsed
        .meta
        .get(watt_train_schema::export::EVENT_REF_CTX_DIM)
    {
        if raw_ctx.parse::<usize>().ok() != Some(watt_train_schema::REF_CTX_DIM) {
            return Err(PolicyError::InvalidShape(format!(
                "unsupported {} `{raw_ctx}`, expected {}",
                watt_train_schema::export::EVENT_REF_CTX_DIM,
                watt_train_schema::REF_CTX_DIM
            )));
        }
    }
    let t = &parsed.tensors;
    let ev = crate::events::EventEmbeddings {
        hidden,
        v_type,
        v_ent,
        txt_dim,
        ref_dim,
        type_emb: read_f32_tensor(t, blob, "event.type_emb", &[v_type, hidden])?,
        ent_emb: if v_ent > 0 {
            read_f32_tensor(t, blob, "event.ent_emb", &[v_ent, hidden])?
        } else {
            Vec::new()
        },
        dt_w: read_f32_tensor(
            t,
            blob,
            "event.dt.weight",
            &[crate::events::EVENT_DT_FEATURES, hidden],
        )?,
        dt_b: read_f32_tensor(t, blob, "event.dt.bias", &[hidden])?,
        txt_w: if txt_dim > 0 {
            read_f32_tensor(t, blob, "event.txt.weight", &[txt_dim, hidden])?
        } else {
            Vec::new()
        },
        ref_w: if ref_dim > 0 {
            read_f32_tensor(
                t,
                blob,
                watt_train_schema::export::EVENT_REF_WEIGHT,
                &[ref_dim, hidden],
            )?
        } else {
            Vec::new()
        },
    };
    ev.validate().map_err(PolicyError::InvalidShape)?;
    Ok(Some(ev))
}

pub(crate) fn serialize_safetensors(
    mut hdr: String,
    tensors: &[(String, Vec<usize>, Vec<f32>)],
) -> Vec<u8> {
    hdr.push('}');
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let nbytes = data.len() * 4;
        let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
        let _ = write!(
            hdr,
            ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
            dims.join(","),
            offset + nbytes
        );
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

pub(crate) fn split_safetensors(bytes: &[u8]) -> Result<(ParsedHeader, &[u8]), PolicyError> {
    if bytes.len() < 16 {
        return Err(PolicyError::InvalidShape("safetensors too short".into()));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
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

pub(crate) fn push_input_schema(hdr: &mut String, s: &watt_train_schema::input::InputSchema) {
    let _ = write!(hdr, ",\"{}\":\"", watt_train_schema::export::INPUT_SCHEMA);
    watt_train_schema::json::push_esc(hdr, &s.to_json());
    hdr.push('"');
}

pub(crate) fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

pub(crate) struct TensorInfo {
    dtype: String,
    pub(crate) shape: Vec<usize>,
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
    let (start, end) = info.offsets;
    if start > end || end > blob.len() || (end - start) != count * 4 {
        return Err(PolicyError::InvalidShape(format!(
            "tensor '{name}' invalid data_offsets [{start}, {end}] (expected {} bytes, blob={})",
            count * 4,
            blob.len()
        )));
    }
    Ok(blob[start..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

pub(crate) fn parse_safetensors_header(hdr: &str) -> Result<ParsedHeader, PolicyError> {
    use watt_train_schema::json::{parse, Value};
    let err = |m: String| PolicyError::Parse(format!("safetensors header: {m}"));
    let Value::Obj(entries) = parse(hdr).map_err(|e| err(e.to_string()))? else {
        return Err(err("root is not an object".into()));
    };
    let (mut meta, mut tensors) = (HashMap::new(), HashMap::new());
    let usizes = |items: &[Value], msg: &str| {
        items
            .iter()
            .map(|v| match v {
                Value::Num(n) => n.parse::<usize>().ok(),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| err(msg.into()))
    };
    for (key, val) in entries {
        if key == "__metadata__" {
            let Value::Obj(m) = val else {
                return Err(err("__metadata__ is not an object".into()));
            };
            for (k, v) in m {
                let text = match v {
                    Value::Str(s) | Value::Num(s) => s,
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
                    shape = usizes(
                        &items,
                        &format!("tensor `{key}` shape is not unsigned integers"),
                    )?;
                }
                ("data_offsets", Value::Arr(items)) => {
                    let o = usizes(
                        &items,
                        &format!("tensor `{key}` data_offsets are not unsigned integers"),
                    )?;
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

impl DeltaNetPolicy {
    #[must_use]
    pub fn to_safetensors_bytes(
        &self,
        input_schema: &watt_train_schema::input::InputSchema,
    ) -> Vec<u8> {
        let (h, pd) = (self.hidden, self.proj_dim());
        let mut tensors = Vec::new();
        push_linear(
            &mut tensors,
            "enc",
            &self.enc_w,
            &self.enc_b,
            h,
            self.obs_dim,
        );
        for l in 0..self.num_layers {
            if let Some(swa) = self.swa_layers.get(l).and_then(Option::as_ref) {
                push_linear(
                    &mut tensors,
                    &format!("layers.{l}.attn.qkv"),
                    &swa.qkv_w,
                    &swa.qkv_b,
                    3 * h,
                    h,
                );
                push_linear(
                    &mut tensors,
                    &format!("layers.{l}.attn.out_proj"),
                    &swa.w_out,
                    &swa.b_out,
                    h,
                    h,
                );
            } else {
                let blk = &self.layers[l];
                push_linear(
                    &mut tensors,
                    &format!("layers.{l}.in_proj"),
                    &blk.w_in,
                    &blk.b_in,
                    pd,
                    h,
                );
                push_linear(
                    &mut tensors,
                    &format!("layers.{l}.out_proj"),
                    &blk.w_out,
                    &blk.b_out,
                    h,
                    h,
                );
            }
            if let Some(moe) = self.moe_layers.get(l).and_then(Option::as_ref) {
                push_linear(
                    &mut tensors,
                    &format!("layers.{l}.moe.router"),
                    &moe.router_w,
                    &moe.router_b,
                    moe.experts.len(),
                    h,
                );
                for (e, exp) in moe.experts.iter().enumerate() {
                    push_linear(
                        &mut tensors,
                        &format!("layers.{l}.moe.experts.{e}.w1"),
                        &exp.w1,
                        &exp.b1,
                        moe.moe_ff,
                        h,
                    );
                    push_linear(
                        &mut tensors,
                        &format!("layers.{l}.moe.experts.{e}.w2"),
                        &exp.w2,
                        &exp.b2,
                        h,
                        moe.moe_ff,
                    );
                }
            }
        }
        push_actor_tensors(&mut tensors, &self.heads, h);
        if !self.critic_w.is_empty() {
            push_linear(&mut tensors, "critic", &self.critic_w, &self.critic_b, 1, h);
        }
        if let Some(ev) = &self.event {
            push_event_tensors(&mut tensors, ev);
        }
        if self.mhc_params.len() == self.num_layers {
            for (l, mp) in self.mhc_params.iter().enumerate() {
                tensors.push((
                    format!("mhc.{l}.params"),
                    vec![crate::mhc::MHC_PARAMS_PER_LAYER],
                    mp.to_vec(),
                ));
            }
        }
        let mut hdr = format!(
            "{{\"__metadata__\":{{\"arch\":\"deltanet\",\"obs_dim\":\"{}\",\"hidden\":\"{h}\",\"n_heads\":\"{}\",\"layers\":\"{}\"",
            self.obs_dim, self.n_heads, self.num_layers
        );
        if self.loops > 1 {
            let _ = write!(hdr, ",\"loops\":\"{}\"", self.loops.clamp(1, 8));
        }
        push_input_schema(&mut hdr, input_schema);
        if self.moe_experts > 0 {
            let _ = write!(
                hdr,
                ",\"moe_experts\":\"{}\",\"moe_top_k\":\"{}\",\"moe_ff\":\"{}\"",
                self.moe_experts, self.moe_top_k, self.moe_ff
            );
        }
        if self.attn_every > 0 {
            let _ = write!(
                hdr,
                ",\"attn_every\":\"{}\",\"attn_window\":\"{}\"",
                self.attn_every, self.attn_window
            );
        }
        if self.moe_pre_norm {
            hdr.push_str(",\"moe_pre_norm\":\"1\"");
        }
        if self.final_norm {
            hdr.push_str(",\"final_norm\":\"1\"");
        }
        if let Some(cap) = self.g_logit_cap {
            let _ = write!(hdr, ",\"g_logit_cap\":\"{cap}\"");
        }
        if self.qk_norm {
            hdr.push_str(",\"qk_norm\":\"1\"");
        }
        if self.mhc_params.len() == self.num_layers {
            let _ = write!(hdr, ",\"mhc_streams\":\"{}\"", crate::mhc::MHC_STREAMS);
        }
        push_head_meta(&mut hdr, &self.heads);
        if let Some(ev) = &self.event {
            push_event_meta(&mut hdr, ev);
        }
        serialize_safetensors(hdr, &tensors)
    }
}

/// An input schema of `dim` columns with no named fields (test checkpoints).
#[cfg(test)]
pub(crate) fn test_schema(dim: usize) -> watt_train_schema::input::InputSchema {
    watt_train_schema::input::InputSchema {
        kinds: Vec::new(),
        fields: Vec::new(),
        dim: dim as u32,
        emb_dim: 0,
        ref_slots: Vec::new(),
    }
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

        // Pre-RMSNorm: x_norm = x / sqrt(mean(x^2) + 1e-6); proj = x_norm @ w_in + b_in
        let ms = x.iter().map(|&v| v * v).sum::<f32>() / (hidden as f32);
        let inv_rms = 1.0 / (ms + 1e-6_f32).sqrt();
        let x_norm: Vec<f32> = x.iter().map(|&v| v * inv_rms).collect();
        let mut proj = b_in.to_vec();
        for k in 0..hidden {
            for c in 0..pd {
                proj[c] += x_norm[k] * w_in[k * pd + c];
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
                    let q_i = proj[h * d + i].tanh() * inv_sqrt_d;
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
            loops: 1,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_pre_norm: false,
            final_norm: false,
            g_logit_cap: None,
            qk_norm: false,
            mhc_params: Vec::new(),
            enc_w: transpose_2d(&w_enc, obs_dim, hidden),
            enc_b: b_enc.clone(),
            layers: vec![DeltaNetLayer {
                w_in: transpose_2d(&w_in, hidden, pd),
                b_in: b_in.clone(),
                w_out: transpose_2d(&w_out, hidden, hidden),
                b_out: b_out.clone(),
            }],
            swa_layers: Vec::new(),
            moe_layers: Vec::new(),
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
        };

        let st_bytes = pol.to_safetensors_bytes(&test_schema(pol.obs_dim));
        let loaded = DeltaNetPolicy::from_safetensors_bytes(&st_bytes).unwrap();
        assert_eq!(loaded.obs_dim, obs_dim);
        assert_eq!(loaded.hidden, hidden);
        assert_eq!(loaded.n_heads, n_heads);
        assert_eq!(loaded.num_layers, 1);

        assert_eq!(loaded.critic_w, pol.critic_w);
        assert_eq!(loaded.critic_b, pol.critic_b);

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

            let (logits_ref, _v_ref) = reference_deltanet_step(
                &obs, obs_dim, hidden, n_heads, &w_enc, &b_enc, &w_in, &b_in, &w_out, &b_out,
                &w_act, &b_act, act_dim, &w_val, &b_val, &mut s_ref,
            );

            for (g, r) in logits_got.iter().zip(logits_ref.iter()) {
                assert!(
                    (g - r).abs() < 1e-5,
                    "step {step} logit parity mismatch: got {g}, ref {r}"
                );
            }
        }
    }

    #[test]
    fn event_tokens_roundtrip_and_step_event_matches_trunk_without_events() {
        let obs_dim = 6;
        let hidden = 16;
        let n_heads = 4;
        let pd = 3 * hidden + 2 * n_heads;
        let act_dim = 3;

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
            loops: 1,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_pre_norm: false,
            final_norm: false,
            g_logit_cap: None,
            qk_norm: false,
            mhc_params: Vec::new(),
            enc_w: transpose_2d(&w_enc, obs_dim, hidden),
            enc_b: b_enc.clone(),
            layers: vec![DeltaNetLayer {
                w_in: transpose_2d(&w_in, hidden, pd),
                b_in: b_in.clone(),
                w_out: transpose_2d(&w_out, hidden, hidden),
                b_out: b_out.clone(),
            }],
            swa_layers: Vec::new(),
            moe_layers: Vec::new(),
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
        };
        // Without event embeddings, step_event == step_trunk.
        let obs = [0.3f32, -0.2, 0.1, 0.5, -0.4, 0.2];
        let ev = crate::events::EventInput {
            stream_id: 1,
            tenant_id: 42,
            dt_s: 61.0,
            emb_i8: None,
            ref_ctx: None,
        };
        let mut a = pol.new_state();
        let mut b = pol.new_state();
        pol.step_trunk(&obs, &mut a);
        pol.step_event(&obs, &ev, &mut b);
        assert_eq!(a.x, b.x);

        // With event embeddings: they change the trunk and survive a safetensors roundtrip.
        let mut with_ev = pol.clone();
        let v_type = 3;
        let v_ent = 16;
        with_ev.event = Some(crate::events::EventEmbeddings {
            hidden,
            v_type,
            v_ent,
            txt_dim: 0,
            ref_dim: 0,
            type_emb: (0..v_type * hidden).map(|i| (i as f32) * 0.01).collect(),
            ent_emb: (0..v_ent * hidden)
                .map(|i| ((i % 7) as f32) * 0.02)
                .collect(),
            dt_w: (0..crate::events::EVENT_DT_FEATURES * hidden)
                .map(|i| ((i % 5) as f32) * 0.03)
                .collect(),
            dt_b: vec![0.01; hidden],
            txt_w: Vec::new(),
            ref_w: Vec::new(),
        });
        let bytes = with_ev.to_safetensors_bytes(&test_schema(with_ev.obs_dim));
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
            moe_ff,
            top_k: moe_top_k,
        };

        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 2,
            loops: 1,
            attn_every,
            attn_window,
            moe_experts,
            moe_top_k,
            moe_ff,
            moe_pre_norm: false,
            final_norm: false,
            g_logit_cap: None,
            qk_norm: false,
            mhc_params: Vec::new(),
            enc_w: (0..hidden * obs_dim).map(|_| next_f()).collect(),
            enc_b: (0..hidden).map(|_| next_f()).collect(),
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
        };

        // Round-trip through SafeTensors binary format
        let bytes = pol.to_safetensors_bytes(&test_schema(pol.obs_dim));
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
    fn deltanet_alternating_moe_roundtrip_and_bf16_parity() {
        let obs_dim = 4;
        let hidden = 8;
        let n_heads = 2;
        let moe_experts = 4;
        let moe_ff = 16;
        let proj = 3 * hidden + 2 * n_heads;
        let mut seed = 0x5A17_A0E0u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 33) as i32) as f32 / (i32::MAX as f32)) * 0.25
        };
        let mk_dn = |nf: &mut dyn FnMut() -> f32| DeltaNetLayer {
            w_in: (0..proj * hidden).map(|_| nf()).collect(),
            b_in: (0..proj).map(|_| nf()).collect(),
            w_out: (0..hidden * hidden).map(|_| nf()).collect(),
            b_out: (0..hidden).map(|_| nf()).collect(),
        };
        let mk_moe = |nf: &mut dyn FnMut() -> f32| MoeFfn {
            router_w: (0..moe_experts * hidden).map(|_| nf()).collect(),
            router_b: (0..moe_experts).map(|_| nf()).collect(),
            experts: (0..moe_experts)
                .map(|_| MoeExpert {
                    w1: (0..moe_ff * hidden).map(|_| nf()).collect(),
                    b1: (0..moe_ff).map(|_| nf()).collect(),
                    w2: (0..hidden * moe_ff).map(|_| nf()).collect(),
                    b2: (0..hidden).map(|_| nf()).collect(),
                })
                .collect(),
            moe_ff,
            top_k: 2,
        };
        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 4,
            loops: 1,
            attn_every: 0,
            attn_window: 0,
            moe_experts,
            moe_top_k: 2,
            moe_ff,
            moe_pre_norm: true,
            final_norm: true,
            g_logit_cap: Some(8.0),
            qk_norm: false,
            mhc_params: Vec::new(),
            enc_w: (0..hidden * obs_dim).map(|_| next_f()).collect(),
            enc_b: (0..hidden).map(|_| next_f()).collect(),
            layers: vec![
                mk_dn(&mut next_f),
                mk_dn(&mut next_f),
                mk_dn(&mut next_f),
                mk_dn(&mut next_f),
            ],
            swa_layers: Vec::new(),
            moe_layers: vec![
                None,
                Some(mk_moe(&mut next_f)),
                None,
                Some(mk_moe(&mut next_f)),
            ],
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
        };

        let bytes = pol.to_safetensors_bytes(&test_schema(obs_dim));
        let loaded = DeltaNetPolicy::from_safetensors_bytes(&bytes).unwrap();
        assert_eq!(loaded.moe_layers.len(), 4);
        assert!(loaded.moe_layers[0].is_none());
        assert!(loaded.moe_layers[1].is_some());
        assert!(loaded.moe_layers[2].is_none());
        assert!(loaded.moe_layers[3].is_some());

        let mut loaded_bf16 = loaded.clone();
        let bf16 = loaded_bf16.quantize_bulk_bf16();
        let mut st_orig = pol.new_state();
        let mut st_load = loaded.new_state();
        let mut st_bf16 = loaded_bf16.new_state();
        let mut l_orig = [0.0f32; 3];
        let mut l_load = [0.0f32; 3];
        let mut l_bf16 = [0.0f32; 3];
        for step in 0..5 {
            let obs = [(step as f32) * 0.15 - 0.3, 0.2, -0.4, 0.5];
            pol.step_trunk(&obs, &mut st_orig);
            loaded.step_trunk(&obs, &mut st_load);
            loaded_bf16.encode(&obs, &mut st_bf16);
            loaded_bf16.run_layers_with(&mut st_bf16, Some(&bf16), &SerialMatvec);
            pol.head_logits(0, &st_orig, &mut l_orig);
            loaded.head_logits(0, &st_load, &mut l_load);
            loaded_bf16.head_logits(0, &st_bf16, &mut l_bf16);
            for i in 0..3 {
                assert!((l_orig[i] - l_load[i]).abs() < 1e-6);
                assert!((l_orig[i] - l_bf16[i]).abs() < 2e-2);
            }
        }
    }

    #[test]
    fn scale_safe_rmsnorm_and_stability_metadata_flags_roundtrip_and_batch_parity() {
        // 1. Scale-safe rmsnorm_inv avoids dot(x, x) -> +Inf overflow at |x| = 1e25
        //    and stays exact at normal scale.
        let huge = [1e25f32; 8];
        let inv_huge = rmsnorm_inv(&huge);
        assert!(inv_huge.is_finite() && inv_huge > 0.0);
        assert!((inv_huge * 1e25 - 1.0).abs() < 1e-5);
        let normal = [1.0f32, -2.0, 3.0, -4.0];
        let expected_normal = 1.0 / (normal.iter().map(|v| v * v).sum::<f32>() / 4.0 + 1e-6).sqrt();
        assert_eq!(rmsnorm_inv(&normal).to_bits(), expected_normal.to_bits());

        // 2. Metadata-gated moe_pre_norm=1, final_norm=1, g_logit_cap=8.0 round-trip,
        //    unit-RMS final latent, single-vs-wave batch parity, and bounded S_t under
        //    extreme decay bias (+50.0, which would saturate uncapped sigmoid to exact 1.0).
        let (obs_dim, hidden, n_heads) = (4, 8, 2);
        let pd = 3 * hidden + 2 * n_heads;
        let mut seed = 0xfeed_beef_cafe_1234u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.5
        };
        let mut b_in: Vec<f32> = (0..pd).map(|_| next_f()).collect();
        // Force extreme decay logits (+50.0) in the g slice [3*H + n_heads .. 3*H + 2*n_heads].
        for g in &mut b_in[3 * hidden + n_heads..pd] {
            *g = 50.0;
        }
        let mk_moe = |nf: &mut dyn FnMut() -> f32| MoeFfn {
            router_w: (0..2 * hidden).map(|_| nf()).collect(),
            router_b: (0..2).map(|_| nf()).collect(),
            experts: (0..2)
                .map(|_| MoeExpert {
                    w1: (0..16 * hidden).map(|_| nf()).collect(),
                    b1: (0..16).map(|_| nf()).collect(),
                    w2: (0..hidden * 16).map(|_| nf()).collect(),
                    b2: (0..hidden).map(|_| nf()).collect(),
                })
                .collect(),
            top_k: 1,
            moe_ff: 16,
        };
        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 1,
            loops: 1,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 2,
            moe_top_k: 1,
            moe_ff: 16,
            moe_pre_norm: true,
            final_norm: true,
            g_logit_cap: Some(8.0),
            qk_norm: false,
            mhc_params: Vec::new(),
            enc_w: (0..hidden * obs_dim).map(|_| next_f()).collect(),
            enc_b: (0..hidden).map(|_| next_f()).collect(),
            layers: vec![DeltaNetLayer {
                w_in: (0..pd * hidden).map(|_| next_f()).collect(),
                b_in,
                w_out: (0..hidden * hidden).map(|_| next_f()).collect(),
                b_out: (0..hidden).map(|_| next_f()).collect(),
            }],
            swa_layers: vec![None],
            moe_layers: vec![Some(mk_moe(&mut next_f))],
            heads: vec![DecisionHead::with_kind(
                "act0",
                HeadKind::Discrete,
                2,
                hidden,
                (0..2 * hidden).map(|_| next_f()).collect(),
                (0..2).map(|_| next_f()).collect(),
            )
            .unwrap()],
            critic_w: (0..hidden).map(|_| next_f()).collect(),
            critic_b: vec![0.1],
            event: None,
        };

        let bytes = pol.to_safetensors_bytes(&test_schema(obs_dim));
        let loaded = DeltaNetPolicy::from_safetensors_bytes(&bytes).unwrap();
        assert!(loaded.moe_pre_norm);
        assert!(loaded.final_norm);
        assert_eq!(loaded.g_logit_cap, Some(8.0));

        // Compare single-step vs wave batch path over 3 entities x 4 steps.
        struct SliceAccess<'a>(&'a mut [DeltaNetState]);
        impl StateAccess<DeltaNetState> for SliceAccess<'_> {
            fn with_state(&mut self, idx: usize, f: impl FnOnce(&mut DeltaNetState)) {
                f(&mut self.0[idx]);
            }
        }
        let (rp, _) = crate::runtime::RuntimePolicy::from_bytes(&bytes, obs_dim).unwrap();
        let mut s_single = [loaded.new_state(), loaded.new_state(), loaded.new_state()];
        let mut s_batch = [loaded.new_state(), loaded.new_state(), loaded.new_state()];
        let mut bufs = WaveBufs::default();
        bufs.ensure(&rp);
        let ev = crate::events::EventInput::default();
        let evs = [ev, ev, ev];
        for step in 0..4 {
            let obs0 = [0.2 + step as f32 * 0.1, -0.3, 0.5, -0.1];
            let obs1 = [-0.4, 0.6, -0.2 + step as f32 * 0.05, 0.3];
            let obs2 = [0.7, -0.5, 0.1, 0.4 - step as f32 * 0.1];
            let obs_refs: [&[f32]; 3] = [&obs0, &obs1, &obs2];
            let mut obs_flat = Vec::with_capacity(3 * obs_dim);
            for (i, o) in obs_refs.iter().enumerate() {
                loaded.step_event(o, &ev, &mut s_single[i]);
                obs_flat.extend_from_slice(o);
            }
            let mut acc = SliceAccess(&mut s_batch);
            loaded.step_events_batch(3, &obs_flat, &evs, &mut bufs, &mut acc);

            for i in 0..3 {
                // final_norm=1 -> unit RMS final latent
                let rms = (s_single[i].x.iter().map(|v| v * v).sum::<f32>() / hidden as f32).sqrt();
                assert!((rms - 1.0).abs() < 1e-3, "expected unit RMS, got {rms}");
                for (a, b) in s_single[i].x.iter().zip(s_batch[i].x.iter()) {
                    assert!((a - b).abs() < 1e-5, "single vs batch mismatch: {a} vs {b}");
                }
            }
        }
        // Check g_logit_cap prevents exact g=1.0 zero-decay accumulation over 256 constant steps.
        let mut st_cap = loaded.new_state();
        for _ in 0..256 {
            loaded.step_trunk(&[1.0, -1.0, 0.5, -0.5], &mut st_cap);
        }
        assert!(st_cap.s.iter().all(|v| v.is_finite()));
        assert!(st_cap.x.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn deltanet_loops_1_to_8_safetensors_wave_and_adaptive_halting() {
        let (obs_dim, hidden, n_heads, num_layers) = (4, 8, 2, 2);
        let proj_dim = 3 * hidden + 2 * n_heads;
        let mut seed = 0x51a7_9b3eu64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as i32) as f32 / (i32::MAX as f32)) * 0.15
        };
        let mk_layer = |nf: &mut dyn FnMut() -> f32| DeltaNetLayer {
            w_in: (0..proj_dim * hidden).map(|_| nf()).collect(),
            b_in: (0..proj_dim).map(|_| nf()).collect(),
            w_out: (0..hidden * hidden).map(|_| nf()).collect(),
            b_out: (0..hidden).map(|_| nf()).collect(),
        };
        let base_layers = vec![mk_layer(&mut next_f), mk_layer(&mut next_f)];
        let enc_w: Vec<f32> = (0..hidden * obs_dim).map(|_| next_f()).collect();
        let enc_b: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let head_w: Vec<f32> = (0..3 * hidden).map(|_| next_f()).collect();
        let head_b: Vec<f32> = (0..3).map(|_| next_f()).collect();

        struct SliceAccess<'a>(&'a mut [DeltaNetState]);
        impl StateAccess<DeltaNetState> for SliceAccess<'_> {
            fn with_state(&mut self, idx: usize, f: impl FnOnce(&mut DeltaNetState)) {
                f(&mut self.0[idx]);
            }
        }

        for loops in [1u8, 2, 4, 8] {
            let pol = DeltaNetPolicy {
                obs_dim,
                hidden,
                n_heads,
                num_layers,
                loops,
                attn_every: 0,
                attn_window: 0,
                moe_experts: 0,
                moe_top_k: 0,
                moe_ff: 0,
                moe_pre_norm: false,
                final_norm: true,
                g_logit_cap: Some(8.0),
                qk_norm: false,
                mhc_params: Vec::new(),
                enc_w: enc_w.clone(),
                enc_b: enc_b.clone(),
                layers: base_layers.clone(),
                swa_layers: Vec::new(),
                moe_layers: Vec::new(),
                heads: vec![DecisionHead::with_kind(
                    "act",
                    HeadKind::Discrete,
                    3,
                    hidden,
                    head_w.clone(),
                    head_b.clone(),
                )
                .unwrap()],
                critic_w: Vec::new(),
                critic_b: Vec::new(),
                event: None,
            };
            let bytes = pol.to_safetensors_bytes(&test_schema(obs_dim));
            let loaded = DeltaNetPolicy::from_safetensors_bytes(&bytes).unwrap();
            assert_eq!(loaded.loops, loops);
            let (rp, _) = crate::runtime::RuntimePolicy::from_bytes(&bytes, obs_dim).unwrap();
            assert_eq!(rp.loops(), loops);

            // Exact equivalence: 1 tick of `loops = K` equals repeating the same encoded obs `K`
            // times on a `loops = 1` clone!
            let mut pol1 = loaded.clone();
            pol1.loops = 1;
            let mut st_k = loaded.new_state();
            let mut st_ref = pol1.new_state();
            let ev = crate::events::EventInput::default();
            for step in 0..3 {
                let obs = [0.3 + step as f32 * 0.2, -0.4, 0.5 - step as f32 * 0.1, 0.1];
                let ran = loaded.step_event_adaptive_with(
                    &obs,
                    &ev,
                    &mut st_k,
                    None,
                    None,
                    &SerialMatvec,
                );
                assert_eq!(ran, loops);
                for _ in 0..loops {
                    pol1.step_event(&obs, &ev, &mut st_ref);
                }
                for (a, b) in st_k.x.iter().zip(&st_ref.x) {
                    assert!(
                        (a - b).abs() < 1e-6,
                        "loops={loops} step={step}: {a} vs {b}"
                    );
                }
            }

            // Single-step vs wave-batch parity (including adaptive early-exit).
            let mut s_single = [loaded.new_state(), loaded.new_state(), loaded.new_state()];
            let mut s_batch = [loaded.new_state(), loaded.new_state(), loaded.new_state()];
            let mut bufs = WaveBufs::default();
            bufs.ensure(&rp);
            let evs = [ev, ev, ev];
            let obs_all = [
                [0.2, -0.3, 0.5, -0.1],
                [-0.4, 0.6, -0.2, 0.3],
                [0.7, -0.5, 0.1, 0.4],
            ];
            let adaptive = (loops >= 4).then_some(crate::runtime::AdaptiveLoops {
                min_loops: 2,
                max_loops: loops,
                delta_eps: 0.5,
            });
            let mut obs_flat = Vec::with_capacity(3 * obs_dim);
            let mut last_ran = 1u8;
            for (i, o) in obs_all.iter().enumerate() {
                last_ran = loaded.step_event_adaptive_with(
                    o,
                    &ev,
                    &mut s_single[i],
                    adaptive,
                    None,
                    &SerialMatvec,
                );
                obs_flat.extend_from_slice(o);
            }
            let mut acc = SliceAccess(&mut s_batch);
            let wave_ran = loaded
                .step_events_batch_with(3, &obs_flat, &evs, adaptive, None, &mut bufs, &mut acc);
            assert_eq!(wave_ran, last_ran);
            for i in 0..3 {
                for (a, b) in s_single[i].x.iter().zip(&s_batch[i].x) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "wave parity loops={loops} ent={i}: {a} vs {b}"
                    );
                }
            }
            if loops == 8 {
                // High delta_eps must halt early (< 8 loops) on converged tiny weights.
                let mut st_halt = loaded.new_state();
                let halted = loaded.step_event_adaptive_with(
                    &obs_all[0],
                    &ev,
                    &mut st_halt,
                    Some(crate::runtime::AdaptiveLoops {
                        min_loops: 2,
                        max_loops: 8,
                        delta_eps: 10.0,
                    }),
                    None,
                    &SerialMatvec,
                );
                assert_eq!(halted, 2, "expected early halt at min_loops=2");
            }
        }
    }
}
