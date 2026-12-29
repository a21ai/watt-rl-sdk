//! Optional head extensions (`quantiles.*`, `q.*`, `q_std.*`, `v.*`, `temperature.*`, `jepa.dyn.*`).

use watt_train_schema::export as key;

use crate::deltanet::{read_f32_tensor, read_linear, ParsedHeader};
use crate::multihead::DecisionHead;
use crate::policy::{dot_f32_fma8, matvec_fma4, sigmoid, PolicyError};

/// Optional action-conditioned JEPA latent dynamics model (`jepa.dyn.{k}.*`) for zero-alloc
/// multi-step rollout planning in post-norm trunk latent space `h ∈ R^H`.
#[derive(Debug, Clone)]
pub struct JepaDynamics {
    pub hidden: usize,
    pub num_actions: usize,
    pub dyn_h: usize,
    pub gamma: f32,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    rew_w: Option<Vec<f32>>,
    rew_b: f32,
}

impl JepaDynamics {
    /// Advance latent `h` under `action` into `h_next` (`0` allocs), returning predicted reward `r_hat`.
    ///
    /// Exact formula:
    /// - `u = silu(w1 · [h | onehot(action)] + b1)`
    /// - `h_next = rms_norm(h + w2 · u + b2, eps = 1e-6)`
    /// - `r_hat = rew_w · u + rew_b` (or `0.0` when `rew_w` is absent)
    #[inline]
    pub fn step_into(
        &self,
        h: &[f32],
        action: usize,
        u_buf: &mut [f32],
        h_next: &mut [f32],
    ) -> f32 {
        let (hid, dh, in_dim) = (self.hidden, self.dyn_h, self.hidden + self.num_actions);
        debug_assert!(h.len() >= hid && h_next.len() >= hid && u_buf.len() >= dh);
        debug_assert!(action < self.num_actions);
        let h_in = &h[..hid];
        for (i, u_slot) in u_buf[..dh].iter_mut().enumerate() {
            let row = &self.w1[i * in_dim..(i + 1) * in_dim];
            let z = dot_f32_fma8(&row[..hid], h_in) + row[hid + action] + self.b1[i];
            *u_slot = z * sigmoid(z);
        }
        let u = &u_buf[..dh];
        let hn = &mut h_next[..hid];
        matvec_fma4(&self.w2, &self.b2, u, hid, dh, hn);
        for (dst, &hv) in hn.iter_mut().zip(h_in) {
            *dst += hv;
        }
        let inv_rms = 1.0 / (dot_f32_fma8(hn, hn) / (hid as f32) + 1e-6_f32).sqrt();
        for v in hn.iter_mut() {
            *v *= inv_rms;
        }
        self.rew_w
            .as_deref()
            .map_or(0.0, |rw| dot_f32_fma8(rw, u) + self.rew_b)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Monotone {
    Sort,
    CumSoftplus,
}

impl Monotone {
    #[inline]
    pub fn apply(self, raw: &[f32], out: &mut [f32]) {
        match self {
            Self::Sort => {
                out.copy_from_slice(raw);
                out.sort_unstable_by(f32::total_cmp);
            }
            Self::CumSoftplus => {
                let mut acc = 0.0f32;
                for (i, (o, &r)) in out.iter_mut().zip(raw).enumerate() {
                    acc = if i == 0 {
                        r
                    } else {
                        acc + r.max(0.0) + (-r.abs()).exp().ln_1p()
                    };
                    *o = acc;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct HeadExt {
    pub temperature: Option<f32>,
    pub quantiles: Option<(Vec<f64>, Monotone)>,
    pub q: Option<DecisionHead>,
    pub q_std: Option<DecisionHead>,
    pub v: Option<DecisionHead>,
    pub dyn_model: Option<JepaDynamics>,
}

pub fn parse(
    parsed: &ParsedHeader,
    blob: &[u8],
    hidden: usize,
    widths: &[usize],
) -> Result<Vec<HeadExt>, PolicyError> {
    let mut out = vec![HeadExt::default(); widths.len()];
    let t = &parsed.tensors;
    let bad = |k: usize, m: String| PolicyError::InvalidShape(format!("head {k}: {m}"));
    let gamma = match parsed.meta.get(key::JEPA_GAMMA) {
        None => 0.99f32,
        Some(raw) => {
            let g = raw
                .trim()
                .parse::<f32>()
                .map_err(|e| PolicyError::InvalidShape(format!("jepa_gamma `{raw}`: {e}")))?;
            if !(g.is_finite() && (0.0..=1.0).contains(&g)) {
                return Err(PolicyError::InvalidShape(format!(
                    "jepa_gamma {g} must be finite in 0.0..=1.0"
                )));
            }
            g
        }
    };
    let linear = |k: usize, prefix: &str, n: usize| -> Result<DecisionHead, PolicyError> {
        let (w, b) = read_linear(t, blob, prefix, hidden, n)?;
        DecisionHead::new(format!("{prefix}.weight"), n, hidden, w, b)
            .map_err(|e| bad(k, e.to_string()))
    };
    for (k, (e, &width)) in out.iter_mut().zip(widths).enumerate() {
        let tk = key::temperature(k);
        if t.contains_key(&tk) {
            let v = read_f32_tensor(t, blob, &tk, &[1])?[0];
            if !(v.is_finite() && v > 0.0) {
                return Err(bad(k, format!("temperature {v} must be finite and > 0")));
            }
            e.temperature = Some(v);
        }
        if let Some(csv) = parsed.meta.get(&key::quantiles(k)) {
            let levels = csv
                .split(',')
                .map(|s| s.trim().parse::<f64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|err| bad(k, format!("quantiles `{csv}`: {err}")))?;
            let mono = match parsed
                .meta
                .get(&key::quantile_monotone(k))
                .map(String::as_str)
            {
                None | Some(key::MONOTONE_SORT) => Monotone::Sort,
                Some(key::MONOTONE_CUMSOFTPLUS) => Monotone::CumSoftplus,
                Some(o) => return Err(bad(k, format!("unknown quantile_monotone `{o}`"))),
            };
            e.quantiles = Some((levels, mono));
        }
        if t.contains_key(&key::q_weight(k)) {
            e.q = Some(linear(k, &format!("q.{k}"), width)?);
        }
        if t.contains_key(&key::q_std_weight(k)) {
            e.q_std = Some(linear(k, &format!("q_std.{k}"), width)?);
        }
        if t.contains_key(&key::v_weight(k)) {
            e.v = Some(linear(k, &format!("v.{k}"), 1)?);
        }
        let w1k = key::jepa_dyn_w1(k);
        if let Some(meta) = t.get(&w1k) {
            let in_dim = hidden + width;
            if meta.shape.len() != 2 || meta.shape[0] == 0 || meta.shape[1] != in_dim {
                return Err(bad(
                    k,
                    format!("{w1k} shape {:?}, expected [dyn_h>0, {in_dim}]", meta.shape),
                ));
            }
            let dyn_h = meta.shape[0];
            let w1 = read_f32_tensor(t, blob, &w1k, &[dyn_h, in_dim])?;
            let b1 = read_f32_tensor(t, blob, &key::jepa_dyn_b1(k), &[dyn_h])?;
            let w2 = read_f32_tensor(t, blob, &key::jepa_dyn_w2(k), &[hidden, dyn_h])?;
            let b2 = read_f32_tensor(t, blob, &key::jepa_dyn_b2(k), &[hidden])?;
            let rwk = key::jepa_dyn_rew_w(k);
            let (rew_w, rew_b) = if t.contains_key(&rwk) {
                let rw = read_f32_tensor(t, blob, &rwk, &[1, dyn_h])?;
                let rb = read_f32_tensor(t, blob, &key::jepa_dyn_rew_b(k), &[1])?[0];
                (Some(rw), rb)
            } else {
                (None, 0.0)
            };
            e.dyn_model = Some(JepaDynamics {
                hidden,
                num_actions: width,
                dyn_h,
                gamma,
                w1,
                b1,
                w2,
                b2,
                rew_w,
                rew_b,
            });
        }
    }
    Ok(out)
}
