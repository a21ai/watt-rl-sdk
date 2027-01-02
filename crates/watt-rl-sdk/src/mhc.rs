//! DeepSeek Manifold-Constrained Hyper-Connections (`mHC`, `S = 4` streams on the Birkhoff
//! polytope via 10-step Sinkhorn-Knopp) zero-allocation inference helpers (`#![forbid(unsafe_code)]`).

/// Number of parallel residual streams in `mHC`.
pub const MHC_STREAMS: usize = 4;
/// Raw parameters per layer (`4*4 M_res + 4 a_pre + 4 a_post`).
pub const MHC_PARAMS_PER_LAYER: usize = 24;
/// Sinkhorn-Knopp alternating row/column normalization iterations.
pub const MHC_SINKHORN_ITERS: usize = 10;

/// Identity-initialized `mHC` layer parameters (`H_res ≈ I`, `h_pre = 0.25`, `h_post = 1.0`).
#[must_use]
pub fn mhc_identity_params() -> [f32; MHC_PARAMS_PER_LAYER] {
    let mut p = [0.0f32; MHC_PARAMS_PER_LAYER];
    for i in 0..MHC_STREAMS {
        p[i * MHC_STREAMS + i] = 4.0;
    }
    p
}

#[inline]
fn sigmoid_safe(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

/// Project `raw[0..16]` onto the 4x4 Birkhoff polytope (doubly-stochastic: row sums == 1,
/// col sums == 1, spectral norm <= 1) via [`MHC_SINKHORN_ITERS`] Sinkhorn-Knopp iterations.
#[must_use]
pub fn sinkhorn_4x4(raw: &[f32]) -> [f32; 16] {
    let mut m_max = raw[0];
    for &v in &raw[1..16] {
        m_max = m_max.max(v);
    }
    let mut a = [0.0f32; 16];
    for i in 0..16 {
        a[i] = (raw[i] - m_max).clamp(-40.0, 0.0).exp() + 1e-12;
    }
    for _ in 0..MHC_SINKHORN_ITERS {
        for r in 0..4 {
            let s = a[r * 4] + a[r * 4 + 1] + a[r * 4 + 2] + a[r * 4 + 3];
            let inv = 1.0 / s.max(1e-20);
            for c in 0..4 {
                a[r * 4 + c] *= inv;
            }
        }
        for c in 0..4 {
            let s = a[c] + a[4 + c] + a[8 + c] + a[12 + c];
            let inv = 1.0 / s.max(1e-20);
            for r in 0..4 {
                a[r * 4 + c] *= inv;
            }
        }
    }
    a
}

#[must_use]
pub fn softmax4(raw: &[f32]) -> [f32; 4] {
    let mx = raw[0].max(raw[1]).max(raw[2].max(raw[3]));
    let mut e = [0.0f32; 4];
    let mut z = 0.0f32;
    for i in 0..4 {
        e[i] = (raw[i] - mx).clamp(-60.0, 0.0).exp();
        z += e[i];
    }
    let inv = 1.0 / z.max(1e-20);
    for v in &mut e {
        *v *= inv;
    }
    e
}

/// Decode `[24]` raw `mHC` layer parameters into `(H_res [16], h_pre [4], h_post [4])`.
#[must_use]
pub fn decode_mhc_params(params: &[f32; MHC_PARAMS_PER_LAYER]) -> ([f32; 16], [f32; 4], [f32; 4]) {
    let hr = sinkhorn_4x4(&params[0..16]);
    let hp = softmax4(&params[16..20]);
    let mut hpost = [0.0f32; 4];
    for s in 0..4 {
        hpost[s] = 2.0 * sigmoid_safe(params[20 + s]);
    }
    (hr, hp, hpost)
}

/// Broadcast `x [H]` -> `buf [4 * H]` (`0` allocs).
#[inline]
pub fn mhc_broadcast(x: &[f32], buf: &mut [f32]) {
    let h = x.len();
    for s in 0..MHC_STREAMS {
        buf[s * h..(s + 1) * h].copy_from_slice(x);
    }
}

/// Pre-read `buf [4 * H]` -> `out [H]` using `h_pre` (`0` allocs).
#[inline]
pub fn mhc_pre_read(buf: &[f32], hp: &[f32; 4], out: &mut [f32]) {
    let h = out.len();
    for c in 0..h {
        out[c] =
            hp[0] * buf[c] + hp[1] * buf[h + c] + hp[2] * buf[2 * h + c] + hp[3] * buf[3 * h + c];
    }
}

/// In-place Birkhoff residual merge `buf[s, c] = sum_j H_res[s, j] * buf[j, c] + h_post[s] * y[c]` (`0` allocs).
#[inline]
pub fn mhc_post_merge_inplace(buf: &mut [f32], y: &[f32], hr: &[f32; 16], hpost: &[f32; 4]) {
    let h = y.len();
    for c in 0..h {
        let x0 = buf[c];
        let x1 = buf[h + c];
        let x2 = buf[2 * h + c];
        let x3 = buf[3 * h + c];
        let yv = y[c];
        buf[c] = hr[0] * x0 + hr[1] * x1 + hr[2] * x2 + hr[3] * x3 + hpost[0] * yv;
        buf[h + c] = hr[4] * x0 + hr[5] * x1 + hr[6] * x2 + hr[7] * x3 + hpost[1] * yv;
        buf[2 * h + c] = hr[8] * x0 + hr[9] * x1 + hr[10] * x2 + hr[11] * x3 + hpost[2] * yv;
        buf[3 * h + c] = hr[12] * x0 + hr[13] * x1 + hr[14] * x2 + hr[15] * x3 + hpost[3] * yv;
    }
}

/// Mean readout `buf [4 * H]` -> `out [H]` (`0` allocs).
#[inline]
pub fn mhc_readout(buf: &[f32], out: &mut [f32]) {
    let h = out.len();
    for c in 0..h {
        out[c] = 0.25 * (buf[c] + buf[h + c] + buf[2 * h + c] + buf[3 * h + c]);
    }
}
