//! Universal event tokens (`type_emb`, `ent_emb`, `dt9`, and optional `emb_i8` text projection).

use watt_train_schema::hash::fnv1a_64;

pub const EVENT_DT_FEATURES: usize = 9;

#[inline]
#[must_use]
pub fn dt_features(dt_s: f32) -> [f32; EVENT_DT_FEATURES] {
    let l = dt_s.max(0.0).ln_1p();
    let mut out = [0.0f32; EVENT_DT_FEATURES];
    out[0] = l;
    for (k, w) in [1.0f32, 2.0, 4.0, 8.0].into_iter().enumerate() {
        (out[1 + 2 * k], out[2 + 2 * k]) = (l * w).sin_cos();
    }
    out
}

#[inline]
#[must_use]
pub const fn entity_bucket(tenant_id: u32, v_ent: usize) -> usize {
    if v_ent == 0 {
        0
    } else {
        (fnv1a_64(&tenant_id.to_le_bytes()) % v_ent as u64) as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EventInput<'a> {
    pub stream_id: u16,
    pub tenant_id: u32,
    pub dt_s: f32,
    pub emb_i8: Option<(f32, &'a [u8])>,
    pub ref_ctx: Option<&'a [f32]>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct EventEmbeddings {
    pub hidden: usize,
    pub v_type: usize,
    pub v_ent: usize,
    pub txt_dim: usize,
    pub ref_dim: usize,
    pub type_emb: Vec<f32>,
    pub ent_emb: Vec<f32>,
    pub dt_w: Vec<f32>,
    pub dt_b: Vec<f32>,
    pub txt_w: Vec<f32>,
    pub ref_w: Vec<f32>,
}

impl EventEmbeddings {
    pub fn validate(&self) -> Result<(), String> {
        let h = self.hidden;
        for (name, got, want) in [
            ("event.type_emb", self.type_emb.len(), self.v_type * h),
            ("event.ent_emb", self.ent_emb.len(), self.v_ent * h),
            ("event.dt.weight", self.dt_w.len(), EVENT_DT_FEATURES * h),
            ("event.dt.bias", self.dt_b.len(), h),
            ("event.txt.weight", self.txt_w.len(), self.txt_dim * h),
            (
                watt_train_schema::export::EVENT_REF_WEIGHT,
                self.ref_w.len(),
                self.ref_dim * h,
            ),
        ] {
            if got != want {
                return Err(format!("{name}: {got} values, expected {want}"));
            }
        }
        if self.v_type == 0 {
            return Err("event type vocabulary must be non-empty".into());
        }
        Ok(())
    }

    #[inline(never)]
    pub fn add_into(&self, x: &mut [f32], ev: &EventInput<'_>) {
        let h = self.hidden;
        let x = &mut x[..h];
        let add_unit = |dst: &mut [f32], row: &[f32]| {
            for (d, &w) in dst.iter_mut().zip(row) {
                *d += w;
            }
        };
        let add_scaled = |dst: &mut [f32], row: &[f32], scale: f32| {
            for (d, &w) in dst.iter_mut().zip(row) {
                *d = scale.mul_add(w, *d);
            }
        };
        let sid = usize::from(ev.stream_id);
        if sid < self.v_type {
            add_unit(x, &self.type_emb[sid * h..(sid + 1) * h]);
        }
        if self.v_ent > 0 {
            let b = entity_bucket(ev.tenant_id, self.v_ent);
            add_unit(x, &self.ent_emb[b * h..(b + 1) * h]);
        }
        add_unit(x, &self.dt_b);
        for (i, &f) in dt_features(ev.dt_s).iter().enumerate() {
            if f != 0.0 {
                add_scaled(x, &self.dt_w[i * h..(i + 1) * h], f);
            }
        }
        if self.txt_dim > 0 {
            if let Some((scale, q)) = ev.emb_i8 {
                for (i, &qb) in q.iter().take(self.txt_dim).enumerate() {
                    if qb != 0 {
                        add_scaled(
                            x,
                            &self.txt_w[i * h..(i + 1) * h],
                            f32::from(qb as i8) * scale,
                        );
                    }
                }
            }
        }
        if self.ref_dim > 0 {
            if let Some(rc) = ev.ref_ctx {
                for (i, &v) in rc.iter().take(self.ref_dim).enumerate() {
                    if v != 0.0 {
                        add_scaled(x, &self.ref_w[i * h..(i + 1) * h], v);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dt_features_match_the_contract() {
        let f = dt_features(0.0);
        assert_eq!(f[0], 0.0);
        assert_eq!(f[2], 1.0, "cos(0)");
        let l = 59.0f32.ln_1p();
        let g = dt_features(59.0);
        assert_eq!(g[0], l);
        assert_eq!(g[7], (l * 8.0).sin());
        assert_eq!(
            dt_features(-5.0),
            dt_features(0.0),
            "negative gaps clamp to 0"
        );
    }

    #[test]
    fn buckets_are_deterministic() {
        assert_eq!(entity_bucket(7, 1024), entity_bucket(7, 1024));
        assert!(entity_bucket(7, 1024) < 1024);
    }

    #[test]
    fn add_into_sums_all_terms_and_skips_unknown_types() {
        let h = 2;
        let e = EventEmbeddings {
            hidden: h,
            v_type: 2,
            v_ent: 16,
            txt_dim: 1,
            ref_dim: 0,
            type_emb: vec![1.0, 1.0, 2.0, 2.0],
            ent_emb: vec![0.5; 16 * h],
            dt_w: vec![0.0; EVENT_DT_FEATURES * h],
            dt_b: vec![0.25, 0.25],
            txt_w: vec![1.0, -1.0],
            ref_w: Vec::new(),
        };
        e.validate().unwrap();
        let mut x = [0.0f32; 2];
        let q = [10u8];
        e.add_into(
            &mut x,
            &EventInput {
                stream_id: 1,
                tenant_id: 3,
                dt_s: 0.0,
                emb_i8: Some((0.1, &q)),
                ref_ctx: None,
            },
        );
        assert!((x[0] - (2.0 + 0.5 + 0.25 + 1.0)).abs() < 1e-6, "{x:?}");
        assert!((x[1] - (2.0 + 0.5 + 0.25 - 1.0)).abs() < 1e-6, "{x:?}");
        let mut y = [0.0f32; 2];
        e.add_into(
            &mut y,
            &EventInput {
                stream_id: 9,
                tenant_id: 3,
                dt_s: 0.0,
                emb_i8: None,
                ref_ctx: None,
            },
        );
        assert!(
            (y[0] - 0.75).abs() < 1e-6,
            "unknown stream adds no type term"
        );
    }
}
