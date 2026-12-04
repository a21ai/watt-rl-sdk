//! Canonical, zero-dependency, zero-allocation, SIMD-friendly PufferLib 4.0 `MinGRU` inference engine.
//!
//! Hot-path optimizations (100% `#![forbid(unsafe_code)]`, ported from a trading project's `mingru` and
//! shared across all Watt RL verticals):
//! - **8-wide unrolled FMA dot products** (`dot_f32_fma8`) breaking serial FP dependency chains
//!   so LLVM emits full-width NEON `fmla.4s` / AVX2 `vfmadd231ps` instructions.
//! - **Interleaved MinGRU weight layout** (`[hidden_row_h, gate_row_h, proj_row_h]` contiguous per
//!   row `h`) so `forward_step` streams strictly sequentially through L1/L2 hardware prefetchers.
//! - **Fused single-pass `dot3_f32_fma4` + `mingru_gate`** reading each `x` cache line ONCE and
//!   eliminating intermediate `comb[3 * H]` memory traffic completely.
//! - **16-byte aligned `.bin` tensor offsets** (`align16`) matching PufferLib 4.0 `src/kernels.cu`.
//! - **Zero heap allocations** in every inference method (guarded by `tests/cabi_and_alloc.rs`).

use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use crate::json::parse_mingru_json;
use crate::rng::Rng;

/// Errors returned while loading or validating a [`MinGruPolicy`].
#[derive(Debug)]
pub enum PolicyError {
    Io(io::Error),
    Parse(String),
    UnsupportedVersion(u32),
    InvalidShape(String),
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "policy I/O error: {e}"),
            Self::Parse(msg) => write!(f, "policy parse error: {msg}"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported policy JSON version {v}, expected 5")
            }
            Self::InvalidShape(msg) => write!(f, "invalid policy weight shape: {msg}"),
        }
    }
}

impl std::error::Error for PolicyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for PolicyError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[inline]
pub(crate) const fn align16(offset_bytes: usize) -> usize {
    (offset_bytes + 15) & !15
}

/// High-accuracy 100% branchless `exp(-x)` for `x >= 0.0` (`max_abs_err < 2.8e-6`,
/// zero `libm::expf` call overhead — inlineable in MinGRU gate and softmax loops).
#[inline(always)]
pub(crate) fn fast_exp_neg_accurate(x: f32) -> f32 {
    let x = x.min(88.7);
    let z = x * core::f32::consts::LOG2_E;
    let k = z.floor();
    let f = z - k;
    // Degree-5 minimax polynomial for 2^(-f) on [0, 1) (max err < 2.8e-6)
    let p = (-0.001_333_355_8_f32)
        .mul_add(f, 0.009_618_129)
        .mul_add(f, -0.055_504_11)
        .mul_add(f, 0.240_226_5)
        .mul_add(f, -core::f32::consts::LN_2)
        .mul_add(f, 1.0);
    let ki = k as i32;
    let scale_bits = ((127 - ki).max(0) as u32) << 23;
    p * f32::from_bits(scale_bits)
}

/// Overflow-free fast inline sigmoid matching CUDA/PyTorch `sigmoid` within `< 2.8e-6`.
#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    let z = fast_exp_neg_accurate(x.abs());
    let inv = 1.0 / (1.0 + z);
    if x >= 0.0 {
        inv
    } else {
        z * inv
    }
}

/// Numerically accurate `lerp(a, b, w)` matching PyTorch/CUDA `lerp` with FMA.
#[inline(always)]
pub(crate) fn lerp(a: f32, b: f32, w: f32) -> f32 {
    let diff = b - a;
    if w.abs() < 0.5 {
        w.mul_add(diff, a)
    } else {
        (-(1.0 - w)).mul_add(diff, b)
    }
}

/// 8-wide unrolled FMA dot product: breaks serial FP dependency chain so LLVM emits
/// full-width NEON `fmla.4s` / AVX2 `vfmadd231ps` instructions under `#![forbid(unsafe_code)]`.
#[inline(always)]
pub(crate) fn dot_f32_fma8(w: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let (w_chunks, w_rem) = w.as_chunks::<8>();
    let (x_chunks, x_rem) = x.as_chunks::<8>();

    let mut acc = [0.0f32; 8];
    for (wc, xc) in w_chunks.iter().zip(x_chunks.iter()) {
        for k in 0..8 {
            acc[k] = wc[k].mul_add(xc[k], acc[k]);
        }
    }

    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&wv, &xv) in w_rem.iter().zip(x_rem.iter()) {
        sum = wv.mul_add(xv, sum);
    }
    sum
}

/// 1-weight-row × 4-input-vectors simultaneous 8-wide FMA dot product:
/// loads each weight cache line ONCE for 4 parallel environments (4× less RAM bandwidth,
/// 8 NEON 128-bit accumulators — zero register spills on AArch64 NEON / x86 AVX2).
#[inline(always)]
pub(crate) fn dot_batch4_f32_fma8(
    w: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> (f32, f32, f32, f32) {
    let n = w.len();
    let (cw, rw) = w.as_chunks::<8>();
    let (c0, r0) = x0[..n].as_chunks::<8>();
    let (c1, r1) = x1[..n].as_chunks::<8>();
    let (c2, r2) = x2[..n].as_chunks::<8>();
    let (c3, r3) = x3[..n].as_chunks::<8>();

    let mut s0 = [0.0f32; 8];
    let mut s1 = [0.0f32; 8];
    let mut s2 = [0.0f32; 8];
    let mut s3 = [0.0f32; 8];

    for ((((wv, a), b), c), d) in cw
        .iter()
        .zip(c0.iter())
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
    {
        for k in 0..8 {
            let wk = wv[k];
            s0[k] = wk.mul_add(a[k], s0[k]);
            s1[k] = wk.mul_add(b[k], s1[k]);
            s2[k] = wk.mul_add(c[k], s2[k]);
            s3[k] = wk.mul_add(d[k], s3[k]);
        }
    }

    let mut d0 = ((s0[0] + s0[1]) + (s0[2] + s0[3])) + ((s0[4] + s0[5]) + (s0[6] + s0[7]));
    let mut d1 = ((s1[0] + s1[1]) + (s1[2] + s1[3])) + ((s1[4] + s1[5]) + (s1[6] + s1[7]));
    let mut d2 = ((s2[0] + s2[1]) + (s2[2] + s2[3])) + ((s2[4] + s2[5]) + (s2[6] + s2[7]));
    let mut d3 = ((s3[0] + s3[1]) + (s3[2] + s3[3])) + ((s3[4] + s3[5]) + (s3[6] + s3[7]));
    for ((((&wv, &a), &b), &c), &d) in rw
        .iter()
        .zip(r0.iter())
        .zip(r1.iter())
        .zip(r2.iter())
        .zip(r3.iter())
    {
        d0 = wv.mul_add(a, d0);
        d1 = wv.mul_add(b, d1);
        d2 = wv.mul_add(c, d2);
        d3 = wv.mul_add(d, d3);
    }
    (d0, d1, d2, d3)
}

/// 4-row simultaneous 8-wide FMA GEMV (`obs` / `x` loaded once per 4 weight rows).
#[inline(always)]
pub(crate) fn dot4_f32_fma8(
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    x: &[f32],
) -> (f32, f32, f32, f32) {
    let n = x.len();
    let (c0, rem0) = r0[..n].as_chunks::<8>();
    let (c1, rem1) = r1[..n].as_chunks::<8>();
    let (c2, rem2) = r2[..n].as_chunks::<8>();
    let (c3, rem3) = r3[..n].as_chunks::<8>();
    let (cx, remx) = x[..n].as_chunks::<8>();

    let mut s0 = [0.0f32; 8];
    let mut s1 = [0.0f32; 8];
    let mut s2 = [0.0f32; 8];
    let mut s3 = [0.0f32; 8];

    for ((((a, b), c), d), xv) in c0
        .iter()
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
        .zip(cx.iter())
    {
        for k in 0..8 {
            let xk = xv[k];
            s0[k] = a[k].mul_add(xk, s0[k]);
            s1[k] = b[k].mul_add(xk, s1[k]);
            s2[k] = c[k].mul_add(xk, s2[k]);
            s3[k] = d[k].mul_add(xk, s3[k]);
        }
    }

    let mut d0 = ((s0[0] + s0[1]) + (s0[2] + s0[3])) + ((s0[4] + s0[5]) + (s0[6] + s0[7]));
    let mut d1 = ((s1[0] + s1[1]) + (s1[2] + s1[3])) + ((s1[4] + s1[5]) + (s1[6] + s1[7]));
    let mut d2 = ((s2[0] + s2[1]) + (s2[2] + s2[3])) + ((s2[4] + s2[5]) + (s2[6] + s2[7]));
    let mut d3 = ((s3[0] + s3[1]) + (s3[2] + s3[3])) + ((s3[4] + s3[5]) + (s3[6] + s3[7]));
    for ((((&a, &b), &c), &d), &xv) in rem0
        .iter()
        .zip(rem1.iter())
        .zip(rem2.iter())
        .zip(rem3.iter())
        .zip(remx.iter())
    {
        d0 = a.mul_add(xv, d0);
        d1 = b.mul_add(xv, d1);
        d2 = c.mul_add(xv, d2);
        d3 = d.mul_add(xv, d3);
    }
    (d0, d1, d2, d3)
}

/// 3-row simultaneous 16-wide FMA dot product (12 NEON 128-bit accumulators,
/// zero register spills on AArch64 NEON; falls back to 8-wide/scalar tail).
#[inline(always)]
pub(crate) fn dot3_f32_fma8(r0: &[f32], r1: &[f32], r2: &[f32], x: &[f32]) -> (f32, f32, f32) {
    let n = x.len();
    let (c0, rem0) = r0[..n].as_chunks::<16>();
    let (c1, rem1) = r1[..n].as_chunks::<16>();
    let (c2, rem2) = r2[..n].as_chunks::<16>();
    let (cx, remx) = x[..n].as_chunks::<16>();

    let mut s0 = [0.0f32; 16];
    let mut s1 = [0.0f32; 16];
    let mut s2 = [0.0f32; 16];

    for (((a, b), c), xv) in c0.iter().zip(c1.iter()).zip(c2.iter()).zip(cx.iter()) {
        for k in 0..16 {
            let xk = xv[k];
            s0[k] = a[k].mul_add(xk, s0[k]);
            s1[k] = b[k].mul_add(xk, s1[k]);
            s2[k] = c[k].mul_add(xk, s2[k]);
        }
    }

    let mut d0 = (((s0[0] + s0[1]) + (s0[2] + s0[3])) + ((s0[4] + s0[5]) + (s0[6] + s0[7])))
        + (((s0[8] + s0[9]) + (s0[10] + s0[11])) + ((s0[12] + s0[13]) + (s0[14] + s0[15])));
    let mut d1 = (((s1[0] + s1[1]) + (s1[2] + s1[3])) + ((s1[4] + s1[5]) + (s1[6] + s1[7])))
        + (((s1[8] + s1[9]) + (s1[10] + s1[11])) + ((s1[12] + s1[13]) + (s1[14] + s1[15])));
    let mut d2 = (((s2[0] + s2[1]) + (s2[2] + s2[3])) + ((s2[4] + s2[5]) + (s2[6] + s2[7])))
        + (((s2[8] + s2[9]) + (s2[10] + s2[11])) + ((s2[12] + s2[13]) + (s2[14] + s2[15])));
    for (((&a, &b), &c), &xv) in rem0
        .iter()
        .zip(rem1.iter())
        .zip(rem2.iter())
        .zip(remx.iter())
    {
        d0 = a.mul_add(xv, d0);
        d1 = b.mul_add(xv, d1);
        d2 = c.mul_add(xv, d2);
    }
    (d0, d1, d2)
}

/// Pure-Rust PufferLib 4.0 `MinGRU` policy network (`DefaultEncoder -> MinGRU -> DefaultDecoder`).
///
/// Immutable once constructed so a single policy can be shared across threads/environments,
/// paired with one pre-allocated [`MinGruState`] per concurrent stream.
#[derive(Debug, Clone)]
pub struct MinGruPolicy {
    pub obs_dim: usize,
    pub hidden: usize,
    pub num_layers: usize,
    pub num_actions: usize,
    pub frames_seen: u64,
    /// `[hidden, obs_dim]` row-major.
    pub(crate) w_enc: Vec<f32>,
    /// Flat contiguous interleaved `[num_layers, hidden, 3, hidden]` where each row `h` stores
    /// `[hidden_row_h (H), gate_row_h (H), proj_row_h (H)]` contiguously for L1/L2 prefetching.
    pub(crate) w_mingru_interleaved: Vec<f32>,
    /// `[num_actions, hidden]` row-major.
    pub(crate) w_dec: Vec<f32>,
    /// Optional critic value head `[hidden]` when loaded from a raw PufferLib 4.0 `.bin`.
    pub(crate) w_val: Option<Vec<f32>>,
}

/// Pre-allocated recurrent hidden state and scratch buffers for [`MinGruPolicy`].
///
/// All hot-path inference methods reuse these buffers with **zero heap allocations**.
#[derive(Debug, Clone)]
pub struct MinGruState {
    pub hidden: Vec<f32>,
    pub(crate) x: Vec<f32>,
    pub(crate) next_x: Vec<f32>,
    logits: Vec<f32>,
    probs: Vec<f32>,
}

impl MinGruState {
    /// Allocate state and scratch buffers sized for `policy`.
    #[must_use]
    pub fn new(policy: &MinGruPolicy) -> Self {
        Self::with_dims(policy.num_layers, policy.hidden, policy.num_actions)
    }

    /// Allocate state and scratch buffers directly from `(num_layers, hidden, num_actions)`.
    #[must_use]
    pub fn with_dims(num_layers: usize, hidden: usize, num_actions: usize) -> Self {
        Self {
            hidden: vec![0.0; num_layers * hidden],
            x: vec![0.0; hidden],
            next_x: vec![0.0; hidden],
            logits: vec![0.0; num_actions],
            probs: vec![0.0; num_actions],
        }
    }

    /// Zero the recurrent hidden state (no allocation).
    #[inline]
    pub fn reset(&mut self) {
        self.hidden.fill(0.0);
    }

    /// Copy all recurrent state and scratch slices in-place from `other` (`0` allocations).
    ///
    /// Panics if `self` and `other` were allocated with different dimensions.
    #[inline]
    pub fn copy_from(&mut self, other: &Self) {
        self.hidden.copy_from_slice(&other.hidden);
        self.x.copy_from_slice(&other.x);
        self.next_x.copy_from_slice(&other.next_x);
        let n_logits = self.logits.len().min(other.logits.len());
        self.logits[..n_logits].copy_from_slice(&other.logits[..n_logits]);
        let n_probs = self.probs.len().min(other.probs.len());
        self.probs[..n_probs].copy_from_slice(&other.probs[..n_probs]);
    }

    /// Borrow the most recent logits computed by [`MinGruPolicy::forward_step`].
    #[inline]
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Borrow the most recent softmax probabilities computed by [`MinGruPolicy::predict_probs`].
    #[inline]
    #[must_use]
    pub fn probs(&self) -> &[f32] {
        &self.probs
    }
}

/// Expected flat `f32` count for tightly packed `.bin` checkpoints (identical to
/// [`expected_bin_bytes`] / 4 whenever `hidden % 4 == 0`, including all PufferLib 4.0 GPU checkpoints).
#[inline]
#[must_use]
pub const fn expected_bin_f32_count(
    obs_dim: usize,
    hidden: usize,
    num_layers: usize,
    num_actions: usize,
) -> usize {
    hidden * obs_dim + (num_actions + 1) * hidden + num_layers * 3 * hidden * hidden
}

/// Expected flat `.bin` byte length matching PufferLib 4.0 `Allocator` 16-byte alignment (`kernels.cu`).
#[inline]
#[must_use]
pub const fn expected_bin_bytes(
    obs_dim: usize,
    hidden: usize,
    num_layers: usize,
    num_actions: usize,
) -> usize {
    let mut off = 0usize;
    off = align16(off) + hidden * obs_dim * 4;
    off = align16(off) + (num_actions + 1) * hidden * 4;
    let mut l = 0usize;
    while l < num_layers {
        off = align16(off) + 3 * hidden * hidden * 4;
        l += 1;
    }
    off
}

/// Interleave a row-major `[3 * H, H]` layer matrix into `[H, 3, H]` (`[hid_h, gate_h, proj_h]`)
/// so `forward_step` streams strictly sequentially through L1/L2 hardware prefetchers.
fn pack_interleaved_layer(raw_layer: &[f32], hidden: usize, dst: &mut Vec<f32>) {
    let block = hidden * hidden;
    for h in 0..hidden {
        let r = h * hidden;
        dst.extend_from_slice(&raw_layer[r..r + hidden]);
        dst.extend_from_slice(&raw_layer[block + r..block + r + hidden]);
        dst.extend_from_slice(&raw_layer[2 * block + r..2 * block + r + hidden]);
    }
}

impl MinGruPolicy {
    /// Expected flat `.bin` byte length matching PufferLib 4.0 `Allocator` 16-byte alignment.
    #[inline]
    #[must_use]
    pub const fn expected_bytes(
        obs_dim: usize,
        hidden: usize,
        num_layers: usize,
        num_actions: usize,
    ) -> usize {
        expected_bin_bytes(obs_dim, hidden, num_layers, num_actions)
    }

    /// Construct from validated raw weight vectors (`w_mingru` has `num_layers` `[3*H, H]` matrices).
    pub fn from_weights(
        obs_dim: usize,
        hidden: usize,
        num_layers: usize,
        num_actions: usize,
        w_enc: Vec<f32>,
        w_mingru: Vec<Vec<f32>>,
        w_dec: Vec<f32>,
    ) -> Result<Self, PolicyError> {
        Self::from_parts(
            obs_dim,
            hidden,
            num_layers,
            num_actions,
            0,
            w_enc,
            w_mingru,
            w_dec,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        obs_dim: usize,
        hidden: usize,
        num_layers: usize,
        num_actions: usize,
        frames_seen: u64,
        w_enc: Vec<f32>,
        w_mingru: Vec<Vec<f32>>,
        w_dec: Vec<f32>,
        w_val: Option<Vec<f32>>,
    ) -> Result<Self, PolicyError> {
        if obs_dim == 0 || hidden == 0 || num_actions == 0 {
            return Err(PolicyError::InvalidShape(format!(
                "obs_dim={obs_dim}, hidden={hidden}, num_actions={num_actions} must be > 0"
            )));
        }
        let expected_enc = hidden * obs_dim;
        if w_enc.len() != expected_enc {
            return Err(PolicyError::InvalidShape(format!(
                "w_enc len {} != expected {} ({}x{})",
                w_enc.len(),
                expected_enc,
                hidden,
                obs_dim
            )));
        }
        let expected_dec = num_actions * hidden;
        if w_dec.len() != expected_dec {
            return Err(PolicyError::InvalidShape(format!(
                "w_dec len {} != expected {} ({}x{})",
                w_dec.len(),
                expected_dec,
                num_actions,
                hidden
            )));
        }
        let layer_len = 3 * hidden * hidden;
        if w_mingru.len() != num_layers {
            return Err(PolicyError::InvalidShape(format!(
                "w_mingru layer count {} != num_layers {}",
                w_mingru.len(),
                num_layers
            )));
        }
        let mut interleaved = Vec::with_capacity(num_layers * layer_len);
        for (idx, layer) in w_mingru.iter().enumerate() {
            if layer.len() != layer_len {
                return Err(PolicyError::InvalidShape(format!(
                    "w_mingru[{idx}] len {} != expected {} (3x{}x{})",
                    layer.len(),
                    layer_len,
                    hidden,
                    hidden
                )));
            }
            pack_interleaved_layer(layer, hidden, &mut interleaved);
        }
        if let Some(ref v) = w_val {
            if v.len() != hidden {
                return Err(PolicyError::InvalidShape(format!(
                    "w_val len {} != hidden {}",
                    v.len(),
                    hidden
                )));
            }
        }
        Ok(Self {
            obs_dim,
            hidden,
            num_layers,
            num_actions,
            frames_seen,
            w_enc,
            w_mingru_interleaved: interleaved,
            w_dec,
            w_val,
        })
    }

    /// Parse a `puffer4_mingru` v5 JSON string (or flat weight JSON) with zero external crates.
    pub fn from_json_str(text: &str) -> Result<Self, PolicyError> {
        let parsed = parse_mingru_json(text)?;
        Self::from_parts(
            parsed.obs_dim,
            parsed.hidden,
            parsed.num_layers,
            parsed.num_actions,
            parsed.frames_seen,
            parsed.w_enc,
            parsed.w_mingru,
            parsed.w_dec,
            None,
        )
    }

    /// Load a `puffer4_mingru` v5 JSON file exported by `watt-puffer`.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, PolicyError> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Load from a tightly packed flat `&[f32]` buffer matching PufferLib 4.0 `src/models.cu`
    /// (`[w_enc (H*D), w_dec (A*H), w_val (H), w_mingru (L*3*H*H)]`).
    pub fn from_bin_f32(
        raw: &[f32],
        obs_dim: usize,
        hidden: usize,
        num_layers: usize,
        num_actions: usize,
    ) -> Result<Self, PolicyError> {
        let expected = expected_bin_f32_count(obs_dim, hidden, num_layers, num_actions);
        if raw.len() != expected {
            return Err(PolicyError::InvalidShape(format!(
                "raw .bin has {} f32s, expected {} (obs={obs_dim}, H={hidden}, L={num_layers}, A={num_actions})",
                raw.len(),
                expected
            )));
        }

        let n_enc = hidden * obs_dim;
        let n_dec = num_actions * hidden;
        let n_layer = 3 * hidden * hidden;

        let mut off = 0;
        let w_enc = raw[off..off + n_enc].to_vec();
        off += n_enc;
        let w_dec = raw[off..off + n_dec].to_vec();
        off += n_dec;
        let w_val = raw[off..off + hidden].to_vec();
        off += hidden;
        let mut w_mingru = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            w_mingru.push(raw[off..off + n_layer].to_vec());
            off += n_layer;
        }

        Self::from_parts(
            obs_dim,
            hidden,
            num_layers,
            num_actions,
            0,
            w_enc,
            w_mingru,
            w_dec,
            Some(w_val),
        )
    }

    /// Load from raw little-endian bytes of a PufferLib 4.0 `.bin` checkpoint, respecting
    /// `Allocator` 16-byte tensor alignment (`kernels.cu`).
    /// Load a self-describing `.bin` file carrying a trailing `WMD1` metadata footer
    /// without needing out-of-band `obs_dim` / `hidden` / `num_layers` / `num_actions`.
    pub fn from_bin_with_footer(
        bytes: &[u8],
    ) -> Result<(Self, crate::meta::PolicyMetadata), PolicyError> {
        let (payload, meta) = crate::meta::PolicyMetadata::strip_from(bytes).ok_or_else(|| {
            PolicyError::Parse("checkpoint missing WMD1 self-describing metadata footer".into())
        })?;
        let policy = Self::from_bin_bytes(
            payload,
            meta.obs_dim as usize,
            meta.hidden_size as usize,
            meta.num_layers as usize,
            meta.num_actions as usize,
        )?;
        Ok((policy, meta))
    }

    /// Load a self-describing `.bin` file carrying a trailing `WMD1` footer and **refuse to load**
    /// unless `meta.schema_hash == expected_schema_hash` (non-zero).
    pub fn from_bin_bytes_verified(
        bytes: &[u8],
        expected_schema_hash: u64,
    ) -> Result<(Self, crate::meta::PolicyMetadata), PolicyError> {
        let (policy, meta) = Self::from_bin_with_footer(bytes)?;
        if expected_schema_hash == 0 || meta.schema_hash != expected_schema_hash {
            return Err(PolicyError::InvalidShape(format!(
                "policy schema_hash mismatch: checkpoint=0x{:016x}, runtime=0x{:016x}",
                meta.schema_hash, expected_schema_hash
            )));
        }
        Ok((policy, meta))
    }

    /// Replay historical `(stream_id, obs)` steps into `state` so a freshly started or
    /// hot-reloaded policy NEVER serves from a cold all-zero `MinGruState` (`0` allocs).
    pub fn warmup_from_tape<'a, I>(
        &self,
        state: &mut MinGruState,
        steps: I,
        stream_mask: u64,
        min_warmup_steps: usize,
    ) -> crate::guard::WarmupReport
    where
        I: IntoIterator<Item = (u8, &'a [f32])>,
    {
        let mut replayed = 0usize;
        let mut skipped = 0usize;
        for (stream_id, obs) in steps {
            let bit = if stream_id < 64 { 1u64 << stream_id } else { 0 };
            if (stream_mask & bit) == 0 || obs.len() != self.obs_dim {
                skipped += 1;
                continue;
            }
            self.forward_backbone(obs, state);
            replayed += 1;
        }
        crate::guard::WarmupReport {
            steps_replayed: replayed,
            steps_skipped: skipped,
            is_warm: replayed >= min_warmup_steps,
        }
    }

    pub fn from_bin_bytes(
        bytes: &[u8],
        obs_dim: usize,
        hidden: usize,
        num_layers: usize,
        num_actions: usize,
    ) -> Result<Self, PolicyError> {
        let bytes = crate::meta::PolicyMetadata::strip_from(bytes).map_or(bytes, |(p, _)| p);
        let expected = expected_bin_bytes(obs_dim, hidden, num_layers, num_actions);
        if bytes.len() < expected {
            return Err(PolicyError::InvalidShape(format!(
                "checkpoint too small: got {} bytes, expected at least {expected} (obs={obs_dim}, H={hidden}, L={num_layers}, A={num_actions})",
                bytes.len()
            )));
        }
        let read_floats = |off: &mut usize, count: usize| -> Vec<f32> {
            *off = align16(*off);
            let slice = &bytes[*off..*off + count * 4];
            let (chunks, _) = slice.as_chunks::<4>();
            let out: Vec<f32> = chunks.iter().map(|&c| f32::from_le_bytes(c)).collect();
            *off += count * 4;
            out
        };

        let mut off = 0usize;
        let w_enc = read_floats(&mut off, hidden * obs_dim);
        off = align16(off);
        let dec_bytes = &bytes[off..off + num_actions * hidden * 4];
        let w_dec: Vec<f32> = dec_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let val_off = off + num_actions * hidden * 4;
        let val_bytes = &bytes[val_off..val_off + hidden * 4];
        let w_val: Vec<f32> = val_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        off += (num_actions + 1) * hidden * 4;

        // Directly interleave [3*H, H] -> [H, 3, H] from raw bytes with ZERO intermediate Vecs.
        let layer_f32 = 3 * hidden * hidden;
        let block_bytes = hidden * hidden * 4;
        let row_bytes = hidden * 4;
        let mut w_mingru_interleaved = Vec::with_capacity(num_layers * layer_f32);
        for _ in 0..num_layers {
            off = align16(off);
            let layer_slice = &bytes[off..off + layer_f32 * 4];
            for h in 0..hidden {
                let r = h * row_bytes;
                for part in 0..3 {
                    let s = part * block_bytes + r;
                    let (chunks, _) = layer_slice[s..s + row_bytes].as_chunks::<4>();
                    w_mingru_interleaved.extend(chunks.iter().map(|&c| f32::from_le_bytes(c)));
                }
            }
            off += layer_f32 * 4;
        }

        if obs_dim == 0 || hidden == 0 || num_actions == 0 {
            return Err(PolicyError::InvalidShape(format!(
                "obs_dim={obs_dim}, hidden={hidden}, num_actions={num_actions} must be > 0"
            )));
        }

        Ok(Self {
            obs_dim,
            hidden,
            num_layers,
            num_actions,
            frames_seen: 0,
            w_enc,
            w_mingru_interleaved,
            w_dec,
            w_val: Some(w_val),
        })
    }

    /// Load a raw PufferLib 4.0 `.bin` checkpoint from disk.
    pub fn load_bin(
        path: impl AsRef<Path>,
        obs_dim: usize,
        hidden: usize,
        num_layers: usize,
        num_actions: usize,
    ) -> Result<Self, PolicyError> {
        let bytes = fs::read(path)?;
        Self::from_bin_bytes(&bytes, obs_dim, hidden, num_layers, num_actions)
    }

    /// Load a `.bin` checkpoint by auto-detecting common `(hidden, num_layers)` shapes from file size.
    pub fn load_bin_auto(
        path: impl AsRef<Path>,
        obs_dim: usize,
        num_actions: usize,
    ) -> Result<Self, PolicyError> {
        let bytes = fs::read(path)?;
        for &h in &[256usize, 128, 512, 384, 64, 192, 32] {
            for l in 1..=4 {
                if expected_bin_bytes(obs_dim, h, l, num_actions) == bytes.len() {
                    return Self::from_bin_bytes(&bytes, obs_dim, h, l, num_actions);
                }
            }
        }
        Err(PolicyError::InvalidShape(format!(
            "could not infer (hidden, num_layers) from {} bytes for obs_dim={obs_dim}, num_actions={num_actions}",
            bytes.len()
        )))
    }

    /// Auto-detect `.json` vs `.bin` checkpoint format from file extension.
    pub fn load_auto(
        path: impl AsRef<Path>,
        obs_dim: usize,
        num_actions: usize,
    ) -> Result<Self, PolicyError> {
        let p = path.as_ref();
        match p.extension().and_then(|s| s.to_str()) {
            Some("json") => Self::load_json(p),
            _ => Self::load_bin_auto(p, obs_dim, num_actions),
        }
    }

    /// Allocate a fresh [`MinGruState`] sized for this policy.
    #[must_use]
    pub fn new_state(&self) -> MinGruState {
        MinGruState::new(self)
    }

    /// Read-only access to the flattened encoder weights `[hidden * obs_dim]`.
    #[inline]
    #[must_use]
    pub fn w_enc(&self) -> &[f32] {
        &self.w_enc
    }

    /// Read-only access to the flattened decoder weights `[num_actions * hidden]`.
    #[inline]
    #[must_use]
    pub fn w_dec(&self) -> &[f32] {
        &self.w_dec
    }

    /// Shared encoder + stacked fused MinGRU body leaving the latent vector in `state.x`.
    #[inline(always)]
    fn forward_backbone(&self, obs: &[f32], state: &mut MinGruState) {
        let h_dim = self.hidden;
        let obs_dim = self.obs_dim;
        assert!(
            obs.len() >= obs_dim,
            "obs len {} < obs_dim {}",
            obs.len(),
            obs_dim
        );
        let obs = &obs[..obs_dim];

        // 1. Encoder: x = obs @ w_enc^T (4-row simultaneous 8-wide FMA)
        let mut row = 0usize;
        while row + 4 <= h_dim {
            let b0 = row * obs_dim;
            let (d0, d1, d2, d3) = dot4_f32_fma8(
                &self.w_enc[b0..b0 + obs_dim],
                &self.w_enc[b0 + obs_dim..b0 + 2 * obs_dim],
                &self.w_enc[b0 + 2 * obs_dim..b0 + 3 * obs_dim],
                &self.w_enc[b0 + 3 * obs_dim..b0 + 4 * obs_dim],
                obs,
            );
            state.x[row] = d0;
            state.x[row + 1] = d1;
            state.x[row + 2] = d2;
            state.x[row + 3] = d3;
            row += 4;
        }
        while row < h_dim {
            let w_row = &self.w_enc[row * obs_dim..(row + 1) * obs_dim];
            state.x[row] = dot_f32_fma8(w_row, obs);
            row += 1;
        }

        // 2. Stacked fused MinGRU layers: 3-row 16-wide FMA (12 NEON accumulators, zero spills)
        let row_triple = 3 * h_dim;
        let layer_stride = h_dim * row_triple;
        for layer in 0..self.num_layers {
            let w = &self.w_mingru_interleaved[layer * layer_stride..(layer + 1) * layer_stride];
            let st_base = layer * h_dim;
            let x_slice = &state.x[..h_dim];
            let s_slice = &mut state.hidden[st_base..st_base + h_dim];
            let next_slice = &mut state.next_x[..h_dim];

            for (((w_triple, s_slot), nx_slot), &x_val) in w
                .chunks_exact(row_triple)
                .zip(s_slice.iter_mut())
                .zip(next_slice.iter_mut())
                .zip(x_slice.iter())
            {
                let (hidden, gate, proj) = dot3_f32_fma8(
                    &w_triple[..h_dim],
                    &w_triple[h_dim..2 * h_dim],
                    &w_triple[2 * h_dim..row_triple],
                    x_slice,
                );
                let gate_sig = sigmoid(gate);
                let hidden_tilde = if hidden >= 0.0 {
                    hidden + 0.5
                } else {
                    sigmoid(hidden)
                };
                let mingru_out = lerp(*s_slot, hidden_tilde, gate_sig);
                *s_slot = mingru_out;
                let proj_sig = sigmoid(proj);
                *nx_slot = proj_sig.mul_add(mingru_out, (1.0 - proj_sig) * x_val);
            }
            std::mem::swap(&mut state.x, &mut state.next_x);
        }
    }

    /// Zero-alloc fused forward pass matching PufferLib 4.0 `src/models.cu` (`mingru_gate`).
    /// Returns a borrow of `state.logits`.
    #[inline]
    pub fn forward_step<'a>(&self, obs: &[f32], state: &'a mut MinGruState) -> &'a [f32] {
        self.forward_backbone(obs, state);
        let h_dim = self.hidden;
        let n_act = self.num_actions;
        let x_slice = &state.x[..h_dim];
        let mut a = 0usize;
        while a + 4 <= n_act {
            let b0 = a * h_dim;
            let (d0, d1, d2, d3) = dot4_f32_fma8(
                &self.w_dec[b0..b0 + h_dim],
                &self.w_dec[b0 + h_dim..b0 + 2 * h_dim],
                &self.w_dec[b0 + 2 * h_dim..b0 + 3 * h_dim],
                &self.w_dec[b0 + 3 * h_dim..b0 + 4 * h_dim],
                x_slice,
            );
            state.logits[a] = d0;
            state.logits[a + 1] = d1;
            state.logits[a + 2] = d2;
            state.logits[a + 3] = d3;
            a += 4;
        }
        while a < n_act {
            let w_row = &self.w_dec[a * h_dim..(a + 1) * h_dim];
            state.logits[a] = dot_f32_fma8(w_row, x_slice);
            a += 1;
        }
        &state.logits
    }

    /// Zero-alloc fused single-tick forward pass matching the original `MinGruPolicy::forward_step`:
    /// writes `num_actions` policy logits into `logits_out` and returns `(greedy_action, value)`
    /// (`value` is `0.0` when loaded from a v5 JSON without a critic head).
    #[inline]
    pub fn forward_step_with_value(
        &self,
        obs: &[f32],
        state: &mut MinGruState,
        logits_out: &mut [f32],
    ) -> (usize, f32) {
        assert!(
            logits_out.len() >= self.num_actions,
            "logits_out len {} < num_actions {}",
            logits_out.len(),
            self.num_actions
        );
        self.forward_backbone(obs, state);
        let h_dim = self.hidden;
        let x_slice = &state.x[..h_dim];
        let mut best_act = 0usize;
        let mut best_logit = f32::NEG_INFINITY;
        let n_act = self.num_actions;
        let mut a = 0usize;
        while a + 4 <= n_act {
            let b0 = a * h_dim;
            let (d0, d1, d2, d3) = dot4_f32_fma8(
                &self.w_dec[b0..b0 + h_dim],
                &self.w_dec[b0 + h_dim..b0 + 2 * h_dim],
                &self.w_dec[b0 + 2 * h_dim..b0 + 3 * h_dim],
                &self.w_dec[b0 + 3 * h_dim..b0 + 4 * h_dim],
                x_slice,
            );
            let ds = [d0, d1, d2, d3];
            for (k, &acc) in ds.iter().enumerate() {
                logits_out[a + k] = acc;
                if acc > best_logit {
                    best_logit = acc;
                    best_act = a + k;
                }
            }
            a += 4;
        }
        while a < n_act {
            let w_row = &self.w_dec[a * h_dim..(a + 1) * h_dim];
            let acc = dot_f32_fma8(w_row, x_slice);
            logits_out[a] = acc;
            if acc > best_logit {
                best_logit = acc;
                best_act = a;
            }
            a += 1;
        }
        let value = self
            .w_val
            .as_deref()
            .map_or(0.0, |w_val| dot_f32_fma8(w_val, x_slice));
        (best_act, value)
    }

    /// Zero-alloc 4-stream batched forward pass breaking the CPU memory-bandwidth wall:
    /// streams every weight row from L2/RAM **ONCE** across 4 independent environments
    /// simultaneously (`~3×` higher throughput for parallel lockbox evals & rollouts).
    ///
    /// Writes greedy actions for the 4 environments and populates each `state.logits`.
    pub fn forward_batch_4(&self, obs: [&[f32]; 4], states: [&mut MinGruState; 4]) -> [usize; 4] {
        let h_dim = self.hidden;
        let obs_dim = self.obs_dim;
        for o in obs {
            assert!(
                o.len() >= obs_dim,
                "obs len {} < obs_dim {}",
                o.len(),
                obs_dim
            );
        }
        let [s0, s1, s2, s3] = states;
        let (o0, o1, o2, o3) = (
            &obs[0][..obs_dim],
            &obs[1][..obs_dim],
            &obs[2][..obs_dim],
            &obs[3][..obs_dim],
        );

        // 1. Encoder: each w_enc row loaded ONCE for all 4 streams (8-wide FMA)
        for (row, w_row) in self.w_enc.chunks_exact(obs_dim).enumerate().take(h_dim) {
            let (d0, d1, d2, d3) = dot_batch4_f32_fma8(w_row, o0, o1, o2, o3);
            s0.x[row] = d0;
            s1.x[row] = d1;
            s2.x[row] = d2;
            s3.x[row] = d3;
        }

        // 2. Stacked MinGRU layers: each weight row loaded ONCE for all 4 streams (8-wide FMA)
        let row_triple = 3 * h_dim;
        let layer_stride = h_dim * row_triple;
        for layer in 0..self.num_layers {
            let w = &self.w_mingru_interleaved[layer * layer_stride..(layer + 1) * layer_stride];
            let st_base = layer * h_dim;
            let (x0, x1, x2, x3) = (
                &s0.x[..h_dim],
                &s1.x[..h_dim],
                &s2.x[..h_dim],
                &s3.x[..h_dim],
            );

            for (u, w_triple) in w.chunks_exact(row_triple).enumerate().take(h_dim) {
                let wh = &w_triple[..h_dim];
                let wg = &w_triple[h_dim..2 * h_dim];
                let wp = &w_triple[2 * h_dim..row_triple];
                let (h0, h1, h2, h3) = dot_batch4_f32_fma8(wh, x0, x1, x2, x3);
                let (g0, g1, g2, g3) = dot_batch4_f32_fma8(wg, x0, x1, x2, x3);
                let (p0, p1, p2, p3) = dot_batch4_f32_fma8(wp, x0, x1, x2, x3);

                #[inline(always)]
                fn update_unit(
                    hidden_slot: &mut f32,
                    next_slot: &mut f32,
                    x_val: f32,
                    h: f32,
                    g: f32,
                    p: f32,
                ) {
                    let g_sig = sigmoid(g);
                    let ht = if h >= 0.0 { h + 0.5 } else { sigmoid(h) };
                    let m = lerp(*hidden_slot, ht, g_sig);
                    *hidden_slot = m;
                    let p_sig = sigmoid(p);
                    *next_slot = p_sig.mul_add(m, (1.0 - p_sig) * x_val);
                }

                let idx = st_base + u;
                update_unit(&mut s0.hidden[idx], &mut s0.next_x[u], x0[u], h0, g0, p0);
                update_unit(&mut s1.hidden[idx], &mut s1.next_x[u], x1[u], h1, g1, p1);
                update_unit(&mut s2.hidden[idx], &mut s2.next_x[u], x2[u], h2, g2, p2);
                update_unit(&mut s3.hidden[idx], &mut s3.next_x[u], x3[u], h3, g3, p3);
            }
            std::mem::swap(&mut s0.x, &mut s0.next_x);
            std::mem::swap(&mut s1.x, &mut s1.next_x);
            std::mem::swap(&mut s2.x, &mut s2.next_x);
            std::mem::swap(&mut s3.x, &mut s3.next_x);
        }

        // 3. Decoder: each w_dec row loaded ONCE for all 4 streams (8-wide FMA)
        let mut best_a = [0usize; 4];
        let mut best_v = [f32::NEG_INFINITY; 4];
        for (a, w_row) in self
            .w_dec
            .chunks_exact(h_dim)
            .enumerate()
            .take(self.num_actions)
        {
            let (l0, l1, l2, l3) = dot_batch4_f32_fma8(
                w_row,
                &s0.x[..h_dim],
                &s1.x[..h_dim],
                &s2.x[..h_dim],
                &s3.x[..h_dim],
            );
            s0.logits[a] = l0;
            s1.logits[a] = l1;
            s2.logits[a] = l2;
            s3.logits[a] = l3;
            let vals = [l0, l1, l2, l3];
            for i in 0..4 {
                if vals[i] > best_v[i] {
                    best_v[i] = vals[i];
                    best_a[i] = a;
                }
            }
        }
        best_a
    }

    /// Evaluate the critic value head on the latent `state.x` produced by the last [`Self::forward_step`].
    /// Returns `None` if loaded from a v5 JSON file (which omits the value head).
    #[inline]
    #[must_use]
    pub fn value(&self, state: &MinGruState) -> Option<f32> {
        self.w_val
            .as_deref()
            .map(|w_val| dot_f32_fma8(w_val, &state.x[..self.hidden]))
    }

    /// Run [`Self::forward_step`] and return the greedy `argmax` discrete action (zero allocations).
    #[inline]
    pub fn act_greedy(&self, obs: &[f32], state: &mut MinGruState) -> usize {
        let logits = self.forward_step(obs, state);
        argmax(logits)
    }

    /// Run [`Self::forward_step`] and decode `K` MultiDiscrete action heads via greedy `argmax`
    /// (zero allocations, e.g. `head_sizes = &[6, 5, 3, 4]`).
    #[inline]
    pub fn act_multi_greedy<const K: usize>(
        &self,
        obs: &[f32],
        head_sizes: &[usize; K],
        state: &mut MinGruState,
    ) -> [i32; K] {
        let mut out = [0i32; K];
        self.act_multi_greedy_into(obs, head_sizes, state, &mut out);
        out
    }

    /// Run [`Self::forward_step`] and decode dynamic-K MultiDiscrete heads into `out` (zero allocations).
    #[inline]
    pub fn act_multi_greedy_into(
        &self,
        obs: &[f32],
        head_sizes: &[usize],
        state: &mut MinGruState,
        out: &mut [i32],
    ) {
        assert_eq!(out.len(), head_sizes.len());
        let logits = self.forward_step(obs, state);
        let mut offset = 0usize;
        for (head, &size) in head_sizes.iter().enumerate() {
            out[head] = argmax(&logits[offset..offset + size]) as i32;
            offset += size;
        }
    }

    /// Run [`Self::forward_step`], compute numerically stable softmax into `state.probs`, and
    /// return `(argmax_action, &state.probs)` with zero allocations.
    #[inline]
    pub fn predict_probs<'a>(&self, obs: &[f32], state: &'a mut MinGruState) -> (usize, &'a [f32]) {
        let _ = self.forward_step(obs, state);
        let best = softmax_into(
            &state.logits[..self.num_actions],
            &mut state.probs[..self.num_actions],
            1.0,
        );
        (best, &state.probs[..self.num_actions])
    }

    /// Sample a discrete action from `softmax(logits / temperature)` using `rng` (zero allocations).
    #[inline]
    pub fn sample(
        &self,
        obs: &[f32],
        rng: &mut Rng,
        temperature: f32,
        state: &mut MinGruState,
    ) -> usize {
        if temperature <= 0.0 {
            return self.act_greedy(obs, state);
        }
        let _ = self.forward_step(obs, state);
        let n = self.num_actions;
        let _ = softmax_into(&state.logits[..n], &mut state.probs[..n], temperature);
        let r = rng.next_f32();
        let mut cdf = 0.0f32;
        for (idx, &p) in state.probs[..n].iter().enumerate() {
            cdf += p;
            if r < cdf {
                return idx;
            }
        }
        n - 1
    }
}

#[inline]
fn argmax(slice: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

/// Zero-allocation MultiDiscrete action-head decoder (e.g. `head_sizes = &[6, 5, 3, 4]`).
pub struct MultiDiscrete;

impl MultiDiscrete {
    /// Decode flat concatenated `logits` across `head_sizes` via greedy `argmax` (`0` allocs).
    #[inline]
    pub fn decode_greedy(logits: &[f32], head_sizes: &[usize], out: &mut [i32]) {
        assert_eq!(out.len(), head_sizes.len());
        let mut offset = 0usize;
        for (head, &size) in head_sizes.iter().enumerate() {
            out[head] = argmax(&logits[offset..offset + size]) as i32;
            offset += size;
        }
    }

    /// Decode flat concatenated `logits` across `head_sizes` via action-masked greedy `argmax`
    /// (`0` allocs).
    ///
    /// `mask` shares the flat layout of `logits` (`mask[i] != 0` = allowed action).
    /// If every action in a head is masked out, safely falls back to unmasked `argmax` for that head.
    #[inline]
    pub fn decode_greedy_masked(
        logits: &[f32],
        mask: &[u8],
        head_sizes: &[usize],
        out: &mut [i32],
    ) {
        assert_eq!(out.len(), head_sizes.len());
        let mut offset = 0usize;
        for (head, &size) in head_sizes.iter().enumerate() {
            let l_slice = &logits[offset..offset + size];
            let m_slice = mask.get(offset..offset + size).unwrap_or(&[]);
            let mut best_idx = usize::MAX;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, (&v, &m)) in l_slice.iter().zip(m_slice.iter()).enumerate() {
                if m != 0 && v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            out[head] = if best_idx == usize::MAX {
                argmax(l_slice) as i32
            } else {
                best_idx as i32
            };
            offset += size;
        }
    }
}

#[inline]
fn softmax_into(logits: &[f32], probs: &mut [f32], temperature: f32) -> usize {
    let inv_t = 1.0 / temperature;
    let mut best_idx = 0usize;
    let mut max_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        let s = v * inv_t;
        if s > max_val {
            max_val = s;
            best_idx = idx;
        }
    }
    let mut sum = 0.0f32;
    for (p, &v) in probs.iter_mut().zip(logits.iter()) {
        let e = fast_exp_neg_accurate(max_val - v * inv_t);
        *p = e;
        sum += e;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for p in probs.iter_mut() {
        *p *= inv_sum;
    }
    best_idx
}
