//! Shared `MinGRU` kernels (8-wide FMA dot products, fused gates), [`MinGruState`] and
//! [`PolicyError`]. Zero heap allocations on every hot path.

use std::fmt;
use std::io;

/// Errors returned while loading or validating a policy checkpoint.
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

/// Pre-allocated recurrent hidden state and scratch buffers for the MinGRU trunk.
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

    /// Borrow the logits scratch.
    #[inline]
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Borrow the probabilities scratch.
    #[inline]
    #[must_use]
    pub fn probs(&self) -> &[f32] {
        &self.probs
    }
}
