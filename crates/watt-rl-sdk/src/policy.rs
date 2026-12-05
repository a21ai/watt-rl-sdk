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

/// `exp(-x)` for `x >= 0.0` (std `exp`, within about 1 ulp). The former degree-5
/// Taylor polynomial erred by up to `1.5e-4` near `f -> 1` (`ln2^6 / 6!`), which compounds
/// through the recurrent state and breaks parity with the trainer's exact forward pass.
#[inline(always)]
pub(crate) fn exp_neg(x: f32) -> f32 {
    (-x.min(88.7)).exp()
}

/// Overflow-free sigmoid matching PyTorch `sigmoid` to f32 rounding.
#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    let z = exp_neg(x.abs());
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

#[inline(always)]
fn matvec_fma4_inner<const ADD: bool>(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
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
        if ADD {
            out[r] += d0 + b[r];
            out[r + 1] += d1 + b[r + 1];
            out[r + 2] += d2 + b[r + 2];
            out[r + 3] += d3 + b[r + 3];
        } else {
            out[r] = d0 + b[r];
            out[r + 1] = d1 + b[r + 1];
            out[r + 2] = d2 + b[r + 2];
            out[r + 3] = d3 + b[r + 3];
        }
        r += 4;
    }
    while r < rows {
        let v = dot_f32_fma8(&w[r * cols..(r + 1) * cols], x) + b[r];
        if ADD {
            out[r] += v;
        } else {
            out[r] = v;
        }
        r += 1;
    }
}

/// 4-row FMA affine transform `out[..rows] = w[rows, cols] @ x[..cols] + b[..rows]`.
#[inline]
pub(crate) fn matvec_fma4(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    matvec_fma4_inner::<false>(w, b, x, rows, cols, out);
}

/// 4-row FMA accumulating affine transform `out[..rows] += w[rows, cols] @ x[..cols] + b[..rows]`.
#[inline]
pub(crate) fn matvec_fma4_add(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    matvec_fma4_inner::<true>(w, b, x, rows, cols, out);
}

/// Pre-allocated recurrent hidden state and scratch buffers for the MinGRU trunk.
///
/// All hot-path inference methods reuse these buffers with **zero heap allocations**.
#[derive(Debug, Clone)]
pub struct MinGruState {
    pub hidden: Vec<f32>,
    pub(crate) x: Vec<f32>,
    pub(crate) next_x: Vec<f32>,
}

impl MinGruState {
    /// Allocate state and scratch buffers for `(num_layers, hidden)`.
    #[must_use]
    pub fn with_dims(num_layers: usize, hidden: usize) -> Self {
        Self {
            hidden: vec![0.0; num_layers * hidden],
            x: vec![0.0; hidden],
            next_x: vec![0.0; hidden],
        }
    }

    /// Zero the recurrent hidden state (no allocation).
    #[inline]
    pub fn reset(&mut self) {
        self.hidden.fill(0.0);
    }

    /// Copy `src`'s hidden state and trunk features into `self`, a state of the same policy
    /// (`0` allocs).
    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        self.hidden.clone_from(&src.hidden);
        self.x.clone_from(&src.x);
    }
}
