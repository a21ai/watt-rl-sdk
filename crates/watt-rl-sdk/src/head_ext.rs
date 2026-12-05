//! Optional head extensions (`quantiles.*`, `q.*`, `v.*`, `temperature.*`).

use watt_train_schema::export as key;

use crate::deltanet::{read_f32_tensor, read_linear, ParsedHeader};
use crate::multihead::DecisionHead;
use crate::policy::PolicyError;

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
    pub v: Option<DecisionHead>,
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
        if t.contains_key(&key::v_weight(k)) {
            e.v = Some(linear(k, &format!("v.{k}"), 1)?);
        }
    }
    Ok(out)
}
