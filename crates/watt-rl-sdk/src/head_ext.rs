//! Optional head extensions of a champion export ([`watt_train_schema::export`]): quantile
//! levels, action-conditioned Q + V, calibration temperature and memory scope. Read once at
//! load; a checkpoint without them (or a `WRL6` one) yields all-`None` extensions.

use watt_train_schema::export as key;
use watt_train_schema::spec::Scope;

use crate::deltanet::{read_f32_tensor, split_safetensors, transpose_2d};
use crate::meta::PolicyMetadata;
use crate::multihead::{DecisionHead, POLICY_V6_MAGIC};
use crate::policy::PolicyError;

/// How raw quantile outputs become non-crossing quantiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Monotone {
    /// Sort ascending ([`key::MONOTONE_SORT`]).
    Sort,
    /// `q_0 = r_0`, `q_i = q_{i-1} + softplus(r_i)` ([`key::MONOTONE_CUMSOFTPLUS`]).
    CumSoftplus,
}

impl Monotone {
    /// Write the monotone transform of `raw` into `out` (same length, `0` allocations).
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
                    acc = if i == 0 { r } else { acc + softplus(r) };
                    *o = acc;
                }
            }
        }
    }
}

/// `softplus(x) = max(x, 0) + ln(1 + exp(-|x|))` (overflow-free).
#[inline]
#[must_use]
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// The extensions one head carries in an export.
#[derive(Debug, Clone, Default)]
pub struct HeadExt {
    pub temperature: Option<f32>,
    pub quantiles: Option<(Vec<f64>, Monotone)>,
    pub q: Option<DecisionHead>,
    pub v: Option<DecisionHead>,
    pub scope: Option<Scope>,
}

/// Read every head's extensions from `bytes` (`widths[k]` = head `k`'s actor width).
///
/// # Errors
/// A malformed extension (bad shape, unknown value, non-positive temperature).
pub fn parse(bytes: &[u8], hidden: usize, widths: &[usize]) -> Result<Vec<HeadExt>, PolicyError> {
    let mut out = vec![HeadExt::default(); widths.len()];
    let payload = PolicyMetadata::strip_from(bytes).map_or(bytes, |(p, _)| p);
    if payload.starts_with(&POLICY_V6_MAGIC) {
        return Ok(out);
    }
    let (parsed, blob) = split_safetensors(payload)?;
    let t = &parsed.tensors;
    let bad = |k: usize, m: String| PolicyError::InvalidShape(format!("head {k}: {m}"));
    let linear = |k: usize, w: &str, b: &str, n: usize| -> Result<DecisionHead, PolicyError> {
        let raw = read_f32_tensor(t, blob, w, &[hidden, n])?;
        let bias = read_f32_tensor(t, blob, b, &[n])?;
        DecisionHead::new(
            w.to_string(),
            n,
            hidden,
            transpose_2d(&raw, hidden, n),
            bias,
        )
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
            e.q = Some(linear(k, &key::q_weight(k), &key::q_bias(k), width)?);
        }
        if t.contains_key(&key::v_weight(k)) {
            e.v = Some(linear(k, &key::v_weight(k), &key::v_bias(k), 1)?);
        }
        if let Some(s) = parsed.meta.get(&key::scope(k)) {
            e.scope = Some(Scope::parse(s).ok_or_else(|| bad(k, format!("unknown scope `{s}`")))?);
        }
    }
    Ok(out)
}
