//! Shared `MinGRU` FMA kernels, [`MinGruState`], and [`PolicyError`]. Zero heap allocs on hot paths.

use std::{fmt, io};

#[derive(Debug)]
pub enum PolicyError {
    Io(io::Error),
    Parse(String),
    InvalidShape(String),
    ParityMismatch {
        step: usize,
        head: usize,
        max_diff: f32,
        tol: f32,
    },
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "policy I/O error: {e}"),
            Self::Parse(msg) => write!(f, "policy parse error: {msg}"),
            Self::InvalidShape(msg) => write!(f, "invalid policy weight shape: {msg}"),
            Self::ParityMismatch {
                step,
                head,
                max_diff,
                tol,
            } => write!(
                f,
                "parity_probe mismatch at step {step} head {head}: max_diff={max_diff} > tol={tol}"
            ),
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

#[inline(always)]
pub(crate) fn exp_neg(x: f32) -> f32 {
    (-x.min(88.7)).exp()
}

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

#[inline(always)]
pub(crate) fn lerp(a: f32, b: f32, w: f32) -> f32 {
    let diff = b - a;
    if w.abs() < 0.5 {
        w.mul_add(diff, a)
    } else {
        (-(1.0 - w)).mul_add(diff, b)
    }
}

#[inline(always)]
fn sum8(s: &[f32; 8]) -> f32 {
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

#[inline(always)]
pub(crate) fn dot_f32_fma8(w: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let ((wc, wr), (xc, xr)) = (w.as_chunks::<8>(), x.as_chunks::<8>());
    let mut acc = [0.0f32; 8];
    for (a, b) in wc.iter().zip(xc) {
        for k in 0..8 {
            acc[k] = a[k].mul_add(b[k], acc[k]);
        }
    }
    wr.iter()
        .zip(xr)
        .fold(sum8(&acc), |s, (&wv, &xv)| wv.mul_add(xv, s))
}

#[inline(always)]
pub(crate) fn dot4_f32_fma8(
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    x: &[f32],
) -> (f32, f32, f32, f32) {
    let n = x.len();
    let ((c0, rem0), (c1, rem1)) = (r0[..n].as_chunks::<8>(), r1[..n].as_chunks::<8>());
    let ((c2, rem2), (c3, rem3)) = (r2[..n].as_chunks::<8>(), r3[..n].as_chunks::<8>());
    let (cx, remx) = x[..n].as_chunks::<8>();
    let (mut s0, mut s1, mut s2, mut s3) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
    for ((((a, b), c), d), xv) in c0.iter().zip(c1).zip(c2).zip(c3).zip(cx) {
        for k in 0..8 {
            s0[k] = a[k].mul_add(xv[k], s0[k]);
        }
        for k in 0..8 {
            s1[k] = b[k].mul_add(xv[k], s1[k]);
        }
        for k in 0..8 {
            s2[k] = c[k].mul_add(xv[k], s2[k]);
        }
        for k in 0..8 {
            s3[k] = d[k].mul_add(xv[k], s3[k]);
        }
    }
    let (mut d0, mut d1, mut d2, mut d3) = (sum8(&s0), sum8(&s1), sum8(&s2), sum8(&s3));
    for ((((&a, &b), &c), &d), &xv) in rem0.iter().zip(rem1).zip(rem2).zip(rem3).zip(remx) {
        (d0, d1, d2, d3) = (
            a.mul_add(xv, d0),
            b.mul_add(xv, d1),
            c.mul_add(xv, d2),
            d.mul_add(xv, d3),
        );
    }
    (d0, d1, d2, d3)
}

#[inline(always)]
pub(crate) fn dot3_f32_fma8(r0: &[f32], r1: &[f32], r2: &[f32], x: &[f32]) -> (f32, f32, f32) {
    let n = x.len();
    if n < 16 {
        let (mut d0, mut d1, mut d2) = (0.0f32, 0.0f32, 0.0f32);
        for (((&a, &b), &c), &xv) in r0[..n].iter().zip(&r1[..n]).zip(&r2[..n]).zip(&x[..n]) {
            (d0, d1, d2) = (a.mul_add(xv, d0), b.mul_add(xv, d1), c.mul_add(xv, d2));
        }
        return (d0, d1, d2);
    }
    let ((c0, rem0), (c1, rem1)) = (r0[..n].as_chunks::<8>(), r1[..n].as_chunks::<8>());
    let ((c2, rem2), (cx, remx)) = (r2[..n].as_chunks::<8>(), x[..n].as_chunks::<8>());
    let (mut s0, mut s1, mut s2) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
    for (((a, b), c), xv) in c0.iter().zip(c1).zip(c2).zip(cx) {
        for k in 0..8 {
            s0[k] = a[k].mul_add(xv[k], s0[k]);
        }
        for k in 0..8 {
            s1[k] = b[k].mul_add(xv[k], s1[k]);
        }
        for k in 0..8 {
            s2[k] = c[k].mul_add(xv[k], s2[k]);
        }
    }
    let (mut d0, mut d1, mut d2) = (sum8(&s0), sum8(&s1), sum8(&s2));
    for (((&a, &b), &c), &xv) in rem0.iter().zip(rem1).zip(rem2).zip(remx) {
        (d0, d1, d2) = (a.mul_add(xv, d0), b.mul_add(xv, d1), c.mul_add(xv, d2));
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
        for (i, d) in [d0, d1, d2, d3].into_iter().enumerate() {
            if ADD {
                out[r + i] += d + b[r + i];
            } else {
                out[r + i] = d + b[r + i];
            }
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

/// Maximum independent events stepped in one tiled GEMM wave (`16 × H` stays L1/L2 resident
/// and maps onto `4 × 16` NEON/AVX2 register tiles with zero spills).
pub(crate) const WAVE_BATCH: usize = 16;

#[inline(always)]
pub(crate) const fn wave_stride(batch: usize) -> usize {
    if batch <= 1 {
        1
    } else if batch <= 2 {
        2
    } else if batch <= 4 {
        4
    } else if batch <= 8 {
        8
    } else {
        WAVE_BATCH
    }
}

/// 4-row × `N`-column register-tiled GEMM (`out_t[r, j] = (ADD ? out_t[r, j] : 0) + b[r] + Σ_k w[r, k] * x_t[k, j]`).
/// `x_t` is K-major `[cols, N]` and `out_t` is row-major `[rows, N]`.
/// Strictly 0-ULP bit-identical across all `N` because every `(r, j)` reduces `k` in identical
/// ascending order.
#[inline(always)]
fn matmat_fma4_inner<const ADD: bool, const N: usize>(
    w: &[f32],
    b: &[f32],
    x_t: &[f32],
    rows: usize,
    cols: usize,
    out_t: &mut [f32],
) {
    let (x_rows, _) = x_t[..cols * N].as_chunks::<N>();
    let mut r = 0usize;
    while r + 4 <= rows {
        let b0 = r * cols;
        let r0 = &w[b0..b0 + cols];
        let r1 = &w[b0 + cols..b0 + 2 * cols];
        let r2 = &w[b0 + 2 * cols..b0 + 3 * cols];
        let r3 = &w[b0 + 3 * cols..b0 + 4 * cols];
        let (mut a0, mut a1, mut a2, mut a3) = ([0.0f32; N], [0.0f32; N], [0.0f32; N], [0.0f32; N]);
        for ((((&w0, &w1), &w2), &w3), xv) in r0.iter().zip(r1).zip(r2).zip(r3).zip(x_rows) {
            for j in 0..N {
                a0[j] = w0.mul_add(xv[j], a0[j]);
            }
            for j in 0..N {
                a1[j] = w1.mul_add(xv[j], a1[j]);
            }
            for j in 0..N {
                a2[j] = w2.mul_add(xv[j], a2[j]);
            }
            for j in 0..N {
                a3[j] = w3.mul_add(xv[j], a3[j]);
            }
        }
        for (i, acc) in [&a0, &a1, &a2, &a3].into_iter().enumerate() {
            let bi = b[r + i];
            let dst = &mut out_t[(r + i) * N..(r + i + 1) * N];
            for j in 0..N {
                let v = acc[j] + bi;
                if ADD {
                    dst[j] += v;
                } else {
                    dst[j] = v;
                }
            }
        }
        r += 4;
    }
    while r < rows {
        let rw = &w[r * cols..(r + 1) * cols];
        let mut a = [0.0f32; N];
        for (&wv, xv) in rw.iter().zip(x_rows) {
            for j in 0..N {
                a[j] = wv.mul_add(xv[j], a[j]);
            }
        }
        let bi = b[r];
        let dst = &mut out_t[r * N..(r + 1) * N];
        for j in 0..N {
            let v = a[j] + bi;
            if ADD {
                dst[j] += v;
            } else {
                dst[j] = v;
            }
        }
        r += 1;
    }
}

/// 8-row × `N`-column register-tiled GEMM for small `N ∈ {1, 2, 4}` (zero bounds checks in the
/// inner `k` loop, saturating FMA pipelines while remaining 0-ULP bit-identical with 4-row).
#[inline(always)]
fn matmat_fma8_inner<const ADD: bool, const N: usize>(
    w: &[f32],
    b: &[f32],
    x_t: &[f32],
    rows: usize,
    cols: usize,
    out_t: &mut [f32],
) {
    let (x_rows, _) = x_t[..cols * N].as_chunks::<N>();
    let mut r = 0usize;
    while r + 8 <= rows {
        let b0 = r * cols;
        let r0 = &w[b0..b0 + cols];
        let r1 = &w[b0 + cols..b0 + 2 * cols];
        let r2 = &w[b0 + 2 * cols..b0 + 3 * cols];
        let r3 = &w[b0 + 3 * cols..b0 + 4 * cols];
        let r4 = &w[b0 + 4 * cols..b0 + 5 * cols];
        let r5 = &w[b0 + 5 * cols..b0 + 6 * cols];
        let r6 = &w[b0 + 6 * cols..b0 + 7 * cols];
        let r7 = &w[b0 + 7 * cols..b0 + 8 * cols];
        let (mut a0, mut a1, mut a2, mut a3) = ([0.0f32; N], [0.0f32; N], [0.0f32; N], [0.0f32; N]);
        let (mut a4, mut a5, mut a6, mut a7) = ([0.0f32; N], [0.0f32; N], [0.0f32; N], [0.0f32; N]);
        for ((((((((&w0, &w1), &w2), &w3), &w4), &w5), &w6), &w7), xv) in r0
            .iter()
            .zip(r1)
            .zip(r2)
            .zip(r3)
            .zip(r4)
            .zip(r5)
            .zip(r6)
            .zip(r7)
            .zip(x_rows)
        {
            for j in 0..N {
                a0[j] = w0.mul_add(xv[j], a0[j]);
                a1[j] = w1.mul_add(xv[j], a1[j]);
                a2[j] = w2.mul_add(xv[j], a2[j]);
                a3[j] = w3.mul_add(xv[j], a3[j]);
                a4[j] = w4.mul_add(xv[j], a4[j]);
                a5[j] = w5.mul_add(xv[j], a5[j]);
                a6[j] = w6.mul_add(xv[j], a6[j]);
                a7[j] = w7.mul_add(xv[j], a7[j]);
            }
        }
        for (i, acc) in [&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7]
            .into_iter()
            .enumerate()
        {
            let bi = b[r + i];
            let dst = &mut out_t[(r + i) * N..(r + i + 1) * N];
            for j in 0..N {
                let v = acc[j] + bi;
                if ADD {
                    dst[j] += v;
                } else {
                    dst[j] = v;
                }
            }
        }
        r += 8;
    }
    if r < rows {
        matmat_fma4_inner::<ADD, N>(
            &w[r * cols..],
            &b[r..],
            x_t,
            rows - r,
            cols,
            &mut out_t[r * N..],
        );
    }
}

/// Dispatch tiled batched GEMM (`N ∈ {1, 2, 4, 8, 16}` — 0-ULP bit-identical across all `N`).
#[inline]
pub(crate) fn matmat_fma4<const ADD: bool>(
    w: &[f32],
    b: &[f32],
    x_t: &[f32],
    rows: usize,
    cols: usize,
    batch: usize,
    out_t: &mut [f32],
) {
    if batch <= 1 {
        matmat_fma8_inner::<ADD, 1>(w, b, x_t, rows, cols, out_t);
    } else if batch <= 2 {
        matmat_fma8_inner::<ADD, 2>(w, b, x_t, rows, cols, out_t);
    } else if batch <= 4 {
        matmat_fma8_inner::<ADD, 4>(w, b, x_t, rows, cols, out_t);
    } else if batch <= 8 {
        matmat_fma4_inner::<ADD, 8>(w, b, x_t, rows, cols, out_t);
    } else {
        matmat_fma4_inner::<ADD, WAVE_BATCH>(w, b, x_t, rows, cols, out_t);
    }
}

/// 3-row × `N`-column batched dot product for MinGRU interleaved `(h, gate, proj)` weights.
#[inline(always)]
pub(crate) fn dot3_batch_fma<const N: usize>(
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    x_t: &[f32],
    cols: usize,
) -> ([f32; N], [f32; N], [f32; N]) {
    let (x_rows, _) = x_t[..cols * N].as_chunks::<N>();
    let (mut a0, mut a1, mut a2) = ([0.0f32; N], [0.0f32; N], [0.0f32; N]);
    for (((&w0, &w1), &w2), xv) in r0[..cols]
        .iter()
        .zip(&r1[..cols])
        .zip(&r2[..cols])
        .zip(x_rows)
    {
        for j in 0..N {
            a0[j] = w0.mul_add(xv[j], a0[j]);
        }
        for j in 0..N {
            a1[j] = w1.mul_add(xv[j], a1[j]);
        }
        for j in 0..N {
            a2[j] = w2.mul_add(xv[j], a2[j]);
        }
    }
    (a0, a1, a2)
}

/// IEEE-754 round-to-nearest-even `f32 -> bf16` (`u16`).
#[inline(always)]
pub(crate) fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// Exact `bf16` (`u16`) -> `f32` widening (`(v as u32) << 16`, compiles to single vector extend+shift).
#[inline(always)]
pub(crate) fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

#[inline(always)]
pub(crate) fn quantize_slice_bf16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_bf16_rne(v)).collect()
}

/// Borrowed weight matrix storage (`F32` default or opt-in `Bf16` for 2× smaller cache footprint).
#[derive(Clone, Copy)]
pub(crate) enum WeightRef<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
}

impl<'a> WeightRef<'a> {
    #[inline(always)]
    pub(crate) fn slice_rows(self, r0: usize, r1: usize, cols: usize) -> Self {
        match self {
            Self::F32(w) => Self::F32(&w[r0 * cols..r1 * cols]),
            Self::Bf16(w) => Self::Bf16(&w[r0 * cols..r1 * cols]),
        }
    }
}

#[inline(always)]
fn dot_bf16_fma8(w: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let ((wc, wr), (xc, xr)) = (w.as_chunks::<8>(), x.as_chunks::<8>());
    let mut acc = [0.0f32; 8];
    for (a, b) in wc.iter().zip(xc) {
        for k in 0..8 {
            acc[k] = bf16_to_f32(a[k]).mul_add(b[k], acc[k]);
        }
    }
    wr.iter()
        .zip(xr)
        .fold(sum8(&acc), |s, (&wv, &xv)| bf16_to_f32(wv).mul_add(xv, s))
}

#[inline(always)]
fn dot4_bf16_fma8(
    r0: &[u16],
    r1: &[u16],
    r2: &[u16],
    r3: &[u16],
    x: &[f32],
) -> (f32, f32, f32, f32) {
    let n = x.len();
    let ((c0, rem0), (c1, rem1)) = (r0[..n].as_chunks::<8>(), r1[..n].as_chunks::<8>());
    let ((c2, rem2), (c3, rem3)) = (r2[..n].as_chunks::<8>(), r3[..n].as_chunks::<8>());
    let (cx, remx) = x[..n].as_chunks::<8>();
    let (mut s0, mut s1, mut s2, mut s3) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
    for ((((a, b), c), d), xv) in c0.iter().zip(c1).zip(c2).zip(c3).zip(cx) {
        for k in 0..8 {
            s0[k] = bf16_to_f32(a[k]).mul_add(xv[k], s0[k]);
        }
        for k in 0..8 {
            s1[k] = bf16_to_f32(b[k]).mul_add(xv[k], s1[k]);
        }
        for k in 0..8 {
            s2[k] = bf16_to_f32(c[k]).mul_add(xv[k], s2[k]);
        }
        for k in 0..8 {
            s3[k] = bf16_to_f32(d[k]).mul_add(xv[k], s3[k]);
        }
    }
    let (mut d0, mut d1, mut d2, mut d3) = (sum8(&s0), sum8(&s1), sum8(&s2), sum8(&s3));
    for ((((&a, &b), &c), &d), &xv) in rem0.iter().zip(rem1).zip(rem2).zip(rem3).zip(remx) {
        (d0, d1, d2, d3) = (
            bf16_to_f32(a).mul_add(xv, d0),
            bf16_to_f32(b).mul_add(xv, d1),
            bf16_to_f32(c).mul_add(xv, d2),
            bf16_to_f32(d).mul_add(xv, d3),
        );
    }
    (d0, d1, d2, d3)
}

#[inline(always)]
fn matvec_bf16_fma4_inner<const ADD: bool>(
    w: &[u16],
    b: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let b0 = r * cols;
        let (d0, d1, d2, d3) = dot4_bf16_fma8(
            &w[b0..b0 + cols],
            &w[b0 + cols..b0 + 2 * cols],
            &w[b0 + 2 * cols..b0 + 3 * cols],
            &w[b0 + 3 * cols..b0 + 4 * cols],
            x,
        );
        for (i, d) in [d0, d1, d2, d3].into_iter().enumerate() {
            if ADD {
                out[r + i] += d + b[r + i];
            } else {
                out[r + i] = d + b[r + i];
            }
        }
        r += 4;
    }
    while r < rows {
        let v = dot_bf16_fma8(&w[r * cols..(r + 1) * cols], x) + b[r];
        if ADD {
            out[r] += v;
        } else {
            out[r] = v;
        }
        r += 1;
    }
}

#[inline]
pub(crate) fn matvec_weight_fma4<const ADD: bool>(
    w: WeightRef<'_>,
    b: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    match w {
        WeightRef::F32(wf) => matvec_fma4_inner::<ADD>(wf, b, x, rows, cols, out),
        WeightRef::Bf16(wb) => matvec_bf16_fma4_inner::<ADD>(wb, b, x, rows, cols, out),
    }
}

#[inline(always)]
fn matmat_bf16_fma4_inner<const ADD: bool, const N: usize>(
    w: &[u16],
    b: &[f32],
    x_t: &[f32],
    rows: usize,
    cols: usize,
    out_t: &mut [f32],
) {
    let (x_rows, _) = x_t[..cols * N].as_chunks::<N>();
    let mut r = 0usize;
    while r + 4 <= rows {
        let b0 = r * cols;
        let r0 = &w[b0..b0 + cols];
        let r1 = &w[b0 + cols..b0 + 2 * cols];
        let r2 = &w[b0 + 2 * cols..b0 + 3 * cols];
        let r3 = &w[b0 + 3 * cols..b0 + 4 * cols];
        let (mut a0, mut a1, mut a2, mut a3) = ([0.0f32; N], [0.0f32; N], [0.0f32; N], [0.0f32; N]);
        for ((((&w0, &w1), &w2), &w3), xv) in r0.iter().zip(r1).zip(r2).zip(r3).zip(x_rows) {
            let (f0, f1, f2, f3) = (
                bf16_to_f32(w0),
                bf16_to_f32(w1),
                bf16_to_f32(w2),
                bf16_to_f32(w3),
            );
            for j in 0..N {
                a0[j] = f0.mul_add(xv[j], a0[j]);
            }
            for j in 0..N {
                a1[j] = f1.mul_add(xv[j], a1[j]);
            }
            for j in 0..N {
                a2[j] = f2.mul_add(xv[j], a2[j]);
            }
            for j in 0..N {
                a3[j] = f3.mul_add(xv[j], a3[j]);
            }
        }
        for (i, acc) in [&a0, &a1, &a2, &a3].into_iter().enumerate() {
            let bi = b[r + i];
            let dst = &mut out_t[(r + i) * N..(r + i + 1) * N];
            for j in 0..N {
                let v = acc[j] + bi;
                if ADD {
                    dst[j] += v;
                } else {
                    dst[j] = v;
                }
            }
        }
        r += 4;
    }
    while r < rows {
        let rw = &w[r * cols..(r + 1) * cols];
        let mut a = [0.0f32; N];
        for (&wv, xv) in rw.iter().zip(x_rows) {
            let fv = bf16_to_f32(wv);
            for j in 0..N {
                a[j] = fv.mul_add(xv[j], a[j]);
            }
        }
        let bi = b[r];
        let dst = &mut out_t[r * N..(r + 1) * N];
        for j in 0..N {
            let v = a[j] + bi;
            if ADD {
                dst[j] += v;
            } else {
                dst[j] = v;
            }
        }
        r += 1;
    }
}

#[inline(always)]
fn matmat_bf16_fma8_inner<const ADD: bool, const N: usize>(
    w: &[u16],
    b: &[f32],
    x_t: &[f32],
    rows: usize,
    cols: usize,
    out_t: &mut [f32],
) {
    let (x_rows, _) = x_t[..cols * N].as_chunks::<N>();
    let mut r = 0usize;
    while r + 8 <= rows {
        let b0 = r * cols;
        let r0 = &w[b0..b0 + cols];
        let r1 = &w[b0 + cols..b0 + 2 * cols];
        let r2 = &w[b0 + 2 * cols..b0 + 3 * cols];
        let r3 = &w[b0 + 3 * cols..b0 + 4 * cols];
        let r4 = &w[b0 + 4 * cols..b0 + 5 * cols];
        let r5 = &w[b0 + 5 * cols..b0 + 6 * cols];
        let r6 = &w[b0 + 6 * cols..b0 + 7 * cols];
        let r7 = &w[b0 + 7 * cols..b0 + 8 * cols];
        let (mut a0, mut a1, mut a2, mut a3) = ([0.0f32; N], [0.0f32; N], [0.0f32; N], [0.0f32; N]);
        let (mut a4, mut a5, mut a6, mut a7) = ([0.0f32; N], [0.0f32; N], [0.0f32; N], [0.0f32; N]);
        for ((((((((&w0, &w1), &w2), &w3), &w4), &w5), &w6), &w7), xv) in r0
            .iter()
            .zip(r1)
            .zip(r2)
            .zip(r3)
            .zip(r4)
            .zip(r5)
            .zip(r6)
            .zip(r7)
            .zip(x_rows)
        {
            let (f0, f1, f2, f3) = (
                bf16_to_f32(w0),
                bf16_to_f32(w1),
                bf16_to_f32(w2),
                bf16_to_f32(w3),
            );
            let (f4, f5, f6, f7) = (
                bf16_to_f32(w4),
                bf16_to_f32(w5),
                bf16_to_f32(w6),
                bf16_to_f32(w7),
            );
            for j in 0..N {
                a0[j] = f0.mul_add(xv[j], a0[j]);
                a1[j] = f1.mul_add(xv[j], a1[j]);
                a2[j] = f2.mul_add(xv[j], a2[j]);
                a3[j] = f3.mul_add(xv[j], a3[j]);
                a4[j] = f4.mul_add(xv[j], a4[j]);
                a5[j] = f5.mul_add(xv[j], a5[j]);
                a6[j] = f6.mul_add(xv[j], a6[j]);
                a7[j] = f7.mul_add(xv[j], a7[j]);
            }
        }
        for (i, acc) in [&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7]
            .into_iter()
            .enumerate()
        {
            let bi = b[r + i];
            let dst = &mut out_t[(r + i) * N..(r + i + 1) * N];
            for j in 0..N {
                let v = acc[j] + bi;
                if ADD {
                    dst[j] += v;
                } else {
                    dst[j] = v;
                }
            }
        }
        r += 8;
    }
    if r < rows {
        matmat_bf16_fma4_inner::<ADD, N>(
            &w[r * cols..],
            &b[r..],
            x_t,
            rows - r,
            cols,
            &mut out_t[r * N..],
        );
    }
}

#[inline]
pub(crate) fn matmat_weight_fma4<const ADD: bool>(
    w: WeightRef<'_>,
    b: &[f32],
    x_t: &[f32],
    rows: usize,
    cols: usize,
    batch: usize,
    out_t: &mut [f32],
) {
    match w {
        WeightRef::F32(wf) => matmat_fma4::<ADD>(wf, b, x_t, rows, cols, batch, out_t),
        WeightRef::Bf16(wb) => {
            if batch <= 1 {
                matmat_bf16_fma8_inner::<ADD, 1>(wb, b, x_t, rows, cols, out_t);
            } else if batch <= 2 {
                matmat_bf16_fma8_inner::<ADD, 2>(wb, b, x_t, rows, cols, out_t);
            } else if batch <= 4 {
                matmat_bf16_fma8_inner::<ADD, 4>(wb, b, x_t, rows, cols, out_t);
            } else if batch <= 8 {
                matmat_bf16_fma4_inner::<ADD, 8>(wb, b, x_t, rows, cols, out_t);
            } else {
                matmat_bf16_fma4_inner::<ADD, WAVE_BATCH>(wb, b, x_t, rows, cols, out_t);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct MinGruState {
    pub hidden: Vec<f32>,
    pub(crate) x: Vec<f32>,
    pub(crate) next_x: Vec<f32>,
    pub(crate) enc: Vec<f32>,
    pub(crate) prev_x: Vec<f32>,
}

impl MinGruState {
    #[must_use]
    pub fn with_dims(num_layers: usize, hidden: usize) -> Self {
        Self {
            hidden: vec![0.0; num_layers * hidden],
            x: vec![0.0; hidden],
            next_x: vec![0.0; hidden],
            enc: vec![0.0; hidden],
            prev_x: vec![0.0; hidden],
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.hidden.fill(0.0);
        self.x.fill(0.0);
    }

    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        self.hidden.clone_from(&src.hidden);
        self.x.clone_from(&src.x);
    }
}
