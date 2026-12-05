//! Shared `MinGRU` FMA kernels, [`MinGruState`], and [`PolicyError`]. Zero heap allocs on hot paths.

use std::{fmt, io};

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

#[derive(Debug, Clone)]
pub struct MinGruState {
    pub hidden: Vec<f32>,
    pub(crate) x: Vec<f32>,
    pub(crate) next_x: Vec<f32>,
}

impl MinGruState {
    #[must_use]
    pub fn with_dims(num_layers: usize, hidden: usize) -> Self {
        Self {
            hidden: vec![0.0; num_layers * hidden],
            x: vec![0.0; hidden],
            next_x: vec![0.0; hidden],
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.hidden.fill(0.0);
    }

    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        self.hidden.clone_from(&src.hidden);
        self.x.clone_from(&src.x);
    }
}
