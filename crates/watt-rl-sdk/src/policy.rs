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

/// Quantize a row-major `[rows, cols]` `f32` matrix into 16-row panel-packed IEEE-754 RNE `bf16`
/// (`[rows / 16, cols, 16]` for full 16-row panels, followed by row-major `[rows % 16, cols]` tail).
///
/// Exact same byte footprint (`rows * cols * 2`, zero padding) while making every `r0..r0+16`
/// column slice contiguous in memory so LLVM emits pure 512-bit AVX-512 (`vpmovzxwd + vpslld +
/// vfmadd231ps`) or 128-bit NEON (`ushll + fmla`) with zero gathers, zero bounds checks, and
/// exact ascending `k = 0..cols` 0-ULP accumulation order across all batch sizes `N = 1..=16`.
#[inline]
pub(crate) fn quantize_packed16_bf16(src: &[f32], rows: usize, cols: usize) -> Vec<u16> {
    if src.is_empty() {
        return Vec::new();
    }
    debug_assert_eq!(src.len(), rows * cols);
    let mut dst = vec![0u16; rows * cols];
    let full = rows & !15;
    let mut r = 0usize;
    while r < full {
        let panel = &mut dst[r * cols..(r + 16) * cols];
        for k in 0..cols {
            let p_off = k * 16;
            for i in 0..16 {
                panel[p_off + i] = f32_to_bf16_rne(src[(r + i) * cols + k]);
            }
        }
        r += 16;
    }
    if r < rows {
        for (d, &s) in dst[r * cols..].iter_mut().zip(&src[r * cols..]) {
            *d = f32_to_bf16_rne(s);
        }
    }
    dst
}

/// Borrowed weight matrix storage (`F32` row-major default or opt-in `Bf16` 16-row panel-packed).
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
            Self::Bf16(w) => {
                debug_assert_eq!(r0 % 16, 0, "Bf16 slice_rows requires 16-row aligned r0");
                Self::Bf16(&w[r0 * cols..r1 * cols])
            }
        }
    }
}

#[inline(always)]
fn store_panel16<const ADD: bool>(acc: &[f32; 16], b: &[f32], out: &mut [f32]) {
    for i in 0..16 {
        let v = acc[i] + b[i];
        if ADD {
            out[i] += v;
        } else {
            out[i] = v;
        }
    }
}

/// 16-row panel-packed `bf16` matvec (`out[r] = (ADD ? out[r] : 0) + b[r] + Σ_k w[r, k] * x[k]`).
/// Processes 64 rows (`4 × 16`) per `x` stream pass so every `x[k]` broadcast feeds 4 independent
/// 16-wide FMA chains (`4` `zmm` accs on AVX-512 / `16` `v` accs on NEON — zero spills, zero
/// horizontal reduction, and exact ascending `k = 0..cols` 0-ULP parity with `matmat`).
#[inline(always)]
fn matvec_bf16_packed16_inner<const ADD: bool>(
    w: &[u16],
    b: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let x = &x[..cols];
    let mut r = 0usize;
    while r + 64 <= rows {
        let (p0, _) = w[r * cols..(r + 16) * cols].as_chunks::<16>();
        let (p1, _) = w[(r + 16) * cols..(r + 32) * cols].as_chunks::<16>();
        let (p2, _) = w[(r + 32) * cols..(r + 48) * cols].as_chunks::<16>();
        let (p3, _) = w[(r + 48) * cols..(r + 64) * cols].as_chunks::<16>();
        let (mut a0, mut a1, mut a2, mut a3) =
            ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
        for ((((w0, w1), w2), w3), &xv) in p0.iter().zip(p1).zip(p2).zip(p3).zip(x) {
            for i in 0..16 {
                a0[i] = bf16_to_f32(w0[i]).mul_add(xv, a0[i]);
            }
            for i in 0..16 {
                a1[i] = bf16_to_f32(w1[i]).mul_add(xv, a1[i]);
            }
            for i in 0..16 {
                a2[i] = bf16_to_f32(w2[i]).mul_add(xv, a2[i]);
            }
            for i in 0..16 {
                a3[i] = bf16_to_f32(w3[i]).mul_add(xv, a3[i]);
            }
        }
        store_panel16::<ADD>(&a0, &b[r..r + 16], &mut out[r..r + 16]);
        store_panel16::<ADD>(&a1, &b[r + 16..r + 32], &mut out[r + 16..r + 32]);
        store_panel16::<ADD>(&a2, &b[r + 32..r + 48], &mut out[r + 32..r + 48]);
        store_panel16::<ADD>(&a3, &b[r + 48..r + 64], &mut out[r + 48..r + 64]);
        r += 64;
    }
    while r + 16 <= rows {
        let (p0, _) = w[r * cols..(r + 16) * cols].as_chunks::<16>();
        let mut a0 = [0.0f32; 16];
        for (w0, &xv) in p0.iter().zip(x) {
            for i in 0..16 {
                a0[i] = bf16_to_f32(w0[i]).mul_add(xv, a0[i]);
            }
        }
        store_panel16::<ADD>(&a0, &b[r..r + 16], &mut out[r..r + 16]);
        r += 16;
    }
    while r < rows {
        let rw = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for (&wv, &xv) in rw.iter().zip(x) {
            acc = bf16_to_f32(wv).mul_add(xv, acc);
        }
        let v = acc + b[r];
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
        WeightRef::Bf16(wb) => matvec_bf16_packed16_inner::<ADD>(wb, b, x, rows, cols, out),
    }
}

#[inline(always)]
fn store_col16<const ADD: bool, const N: usize>(
    acc: [f32; 16],
    b: &[f32],
    out_t: &mut [f32],
    col: usize,
) {
    let mut tmp = acc;
    for i in 0..16 {
        tmp[i] += b[i];
    }
    for i in 0..16 {
        if ADD {
            out_t[i * N + col] += tmp[i];
        } else {
            out_t[i * N + col] = tmp[i];
        }
    }
}

#[inline(always)]
fn unpack16_bf16(w16: &[u16; 16]) -> [f32; 16] {
    let mut wf = [0.0f32; 16];
    for i in 0..16 {
        wf[i] = bf16_to_f32(w16[i]);
    }
    wf
}

#[inline(always)]
fn fma16(acc: &mut [f32; 16], wf: &[f32; 16], s: f32) {
    for i in 0..16 {
        acc[i] = wf[i].mul_add(s, acc[i]);
    }
}

/// 16-row × 4-column `bf16` micro-kernel using 4 explicit `[f32; 16]` locals (always SROA-promoted
/// to 4 `zmm` / 16 NEON / 8 AVX2 registers with zero stack spills and zero `vgatherqps`).
#[inline(always)]
fn panel16_bf16_cols4<const ADD: bool, const N: usize>(
    panel: &[[u16; 16]],
    x_rows: &[[f32; N]],
    b: &[f32],
    out_t: &mut [f32],
    c0: usize,
) {
    let (mut a0, mut a1, mut a2, mut a3) = ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
    for (w16, xv) in panel.iter().zip(x_rows) {
        let wf = unpack16_bf16(w16);
        fma16(&mut a0, &wf, xv[c0]);
        fma16(&mut a1, &wf, xv[c0 + 1]);
        fma16(&mut a2, &wf, xv[c0 + 2]);
        fma16(&mut a3, &wf, xv[c0 + 3]);
    }
    store_col16::<ADD, N>(a0, b, out_t, c0);
    store_col16::<ADD, N>(a1, b, out_t, c0 + 1);
    store_col16::<ADD, N>(a2, b, out_t, c0 + 2);
    store_col16::<ADD, N>(a3, b, out_t, c0 + 3);
}

/// 4-row × `N`-column micro-kernel over a 16-row packed `bf16` panel (`N = 8, 16`): unpacks each
/// weight ONCE (`4` weights per `k`), keeps `4 × (N/16)` `zmm` (or `4 × (N/4)` NEON / `4 × (N/8)`
/// AVX2) accumulators with ZERO spills and contiguous `vmovups` loads/stores!
#[inline(always)]
fn panel16_bf16_rows4<const ADD: bool, const N: usize>(
    panel: &[[u16; 16]],
    x_rows: &[[f32; N]],
    b: &[f32],
    out_t: &mut [f32],
    r_sub: usize,
) {
    let (mut a0, mut a1, mut a2, mut a3) = ([0.0f32; N], [0.0f32; N], [0.0f32; N], [0.0f32; N]);
    for (w16, xv) in panel.iter().zip(x_rows) {
        let f0 = bf16_to_f32(w16[r_sub]);
        let f1 = bf16_to_f32(w16[r_sub + 1]);
        let f2 = bf16_to_f32(w16[r_sub + 2]);
        let f3 = bf16_to_f32(w16[r_sub + 3]);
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
    for (k, acc) in [&a0, &a1, &a2, &a3].into_iter().enumerate() {
        let row = r_sub + k;
        let bi = b[row];
        let dst = &mut out_t[row * N..(row + 1) * N];
        for j in 0..N {
            let v = acc[j] + bi;
            if ADD {
                dst[j] += v;
            } else {
                dst[j] = v;
            }
        }
    }
}

/// 16-row panel-packed `bf16` GEMM (`out_t[r, j] = (ADD ? out_t[r, j] : 0) + b[r] + Σ_k w[r,k]*x_t[k,j]`).
/// Strictly 0-ULP bit-identical across ALL `N ∈ {1, 2, 4, 8, 16}` AND with `matvec_bf16_packed16_inner`.
#[inline(always)]
fn matmat_bf16_packed16_inner<const ADD: bool, const N: usize>(
    w: &[u16],
    b: &[f32],
    x_t: &[f32],
    rows: usize,
    cols: usize,
    out_t: &mut [f32],
) {
    let (x_rows, _) = x_t[..cols * N].as_chunks::<N>();
    let mut r = 0usize;
    if N == 2 {
        // 2 panels (32 rows × 2 cols = 4 zmm / 16 NEON regs): hides FMA latency with 0 spills!
        while r + 32 <= rows {
            let (p0, _) = w[r * cols..(r + 16) * cols].as_chunks::<16>();
            let (p1, _) = w[(r + 16) * cols..(r + 32) * cols].as_chunks::<16>();
            let (mut a00, mut a01) = ([0.0f32; 16], [0.0f32; 16]);
            let (mut a10, mut a11) = ([0.0f32; 16], [0.0f32; 16]);
            for ((w0, w1), xv) in p0.iter().zip(p1).zip(x_rows) {
                let (x0, x1) = (xv[0], xv[1]);
                let f0 = unpack16_bf16(w0);
                let f1 = unpack16_bf16(w1);
                fma16(&mut a00, &f0, x0);
                fma16(&mut a01, &f0, x1);
                fma16(&mut a10, &f1, x0);
                fma16(&mut a11, &f1, x1);
            }
            store_col16::<ADD, 2>(a00, &b[r..r + 16], &mut out_t[r * 2..(r + 16) * 2], 0);
            store_col16::<ADD, 2>(a01, &b[r..r + 16], &mut out_t[r * 2..(r + 16) * 2], 1);
            store_col16::<ADD, 2>(
                a10,
                &b[r + 16..r + 32],
                &mut out_t[(r + 16) * 2..(r + 32) * 2],
                0,
            );
            store_col16::<ADD, 2>(
                a11,
                &b[r + 16..r + 32],
                &mut out_t[(r + 16) * 2..(r + 32) * 2],
                1,
            );
            r += 32;
        }
        while r + 16 <= rows {
            let (panel, _) = w[r * cols..(r + 16) * cols].as_chunks::<16>();
            let (mut a0, mut a1) = ([0.0f32; 16], [0.0f32; 16]);
            for (w16, xv) in panel.iter().zip(x_rows) {
                let wf = unpack16_bf16(w16);
                fma16(&mut a0, &wf, xv[0]);
                fma16(&mut a1, &wf, xv[1]);
            }
            store_col16::<ADD, 2>(a0, &b[r..r + 16], &mut out_t[r * 2..(r + 16) * 2], 0);
            store_col16::<ADD, 2>(a1, &b[r..r + 16], &mut out_t[r * 2..(r + 16) * 2], 1);
            r += 16;
        }
    }
    while r + 16 <= rows {
        let (panel, _) = w[r * cols..(r + 16) * cols].as_chunks::<16>();
        let bp = &b[r..r + 16];
        let op = &mut out_t[r * N..(r + 16) * N];
        if N == 4 {
            panel16_bf16_cols4::<ADD, N>(panel, x_rows, bp, op, 0);
        } else if N == 8 && cfg!(target_feature = "avx512f") {
            // Two 16×4 full-512-bit `zmm` strips over the L1-hot 16-row panel (ZERO spills, ZERO gathers).
            panel16_bf16_cols4::<ADD, N>(panel, x_rows, bp, op, 0);
            panel16_bf16_cols4::<ADD, N>(panel, x_rows, bp, op, 4);
        } else {
            // `N = 16` (512-bit `zmm` on AVX-512, 4×128-bit on NEON, 2×256-bit on AVX2) and
            // `N = 8` on NEON/AVX2: 4 rows × N cols = 4 `zmm` / 16 NEON / 8 AVX2 regs, 1× unpack,
            // contiguous `x_rows` loads & `out_t` stores, ZERO spills & ZERO gathers!
            panel16_bf16_rows4::<ADD, N>(panel, x_rows, bp, op, 0);
            panel16_bf16_rows4::<ADD, N>(panel, x_rows, bp, op, 4);
            panel16_bf16_rows4::<ADD, N>(panel, x_rows, bp, op, 8);
            panel16_bf16_rows4::<ADD, N>(panel, x_rows, bp, op, 12);
        }
        r += 16;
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
                matvec_bf16_packed16_inner::<ADD>(wb, b, x_t, rows, cols, out_t);
            } else if batch <= 2 {
                matmat_bf16_packed16_inner::<ADD, 2>(wb, b, x_t, rows, cols, out_t);
            } else if batch <= 4 {
                matmat_bf16_packed16_inner::<ADD, 4>(wb, b, x_t, rows, cols, out_t);
            } else if batch <= 8 {
                matmat_bf16_packed16_inner::<ADD, 8>(wb, b, x_t, rows, cols, out_t);
            } else {
                matmat_bf16_packed16_inner::<ADD, WAVE_BATCH>(wb, b, x_t, rows, cols, out_t);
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
