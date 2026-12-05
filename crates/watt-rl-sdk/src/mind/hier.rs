//! Hierarchical memory ([`watt_train_schema::export`], `memory = "hier"`): a group tier and an
//! optional global tier, each a one-layer `MinGRU` whose last output `y` is fused into the entity
//! trunk's input (`y · fuse.{tier}.weight`). Read once at load; a champion without `memory`
//! (or with `memory = "entity"`) has no tiers. A tier steps on the augmented input [`Aug`].

use watt_train_schema::export as key;

use crate::mind::deltanet::{read_f32_tensor, split_safetensors, transpose_2d};
use crate::mind::events::{dt_features, entity_bucket, EVENT_DT_FEATURES};
use crate::mind::meta::PolicyMetadata;
use crate::mind::multihead::{DecisionHead, MultiHeadPolicy, POLICY_V6_MAGIC};
use crate::mind::policy::{MinGruState, PolicyError};

/// One tier: a head-less one-layer `MinGRU` trunk (same cell as the entity trunk) and its
/// fusion `[H_t, H]` (`[in, out]` row-major).
#[derive(Debug)]
pub struct Tier {
    pub cell: MultiHeadPolicy,
    pub fuse: Vec<f32>,
}

impl Tier {
    /// Step `state` on the augmented input `x` ([`Aug`]); its output `y` is then [`Self::y`].
    #[inline]
    pub fn step(&self, x: &[f32], state: &mut MinGruState) {
        self.cell.step_trunk(x, state);
    }

    /// The tier output `y` cached in `state` (zeros before the first step).
    #[inline]
    #[must_use]
    pub fn y<'a>(&self, state: &'a MinGruState) -> &'a [f32] {
        &state.x[..self.cell.hidden]
    }

    /// `out += y · fuse` (`0` allocations).
    #[inline]
    pub fn fuse_into(&self, state: &MinGruState, out: &mut [f32]) {
        let h = out.len();
        for (&yi, row) in self.y(state).iter().zip(self.fuse.chunks_exact(h)) {
            for (o, w) in out.iter_mut().zip(row) {
                *o = yi.mul_add(*w, *o);
            }
        }
    }

    /// A fresh state for this tier.
    #[must_use]
    pub fn new_state(&self) -> MinGruState {
        self.cell.new_state()
    }
}

/// The tier input `x = [features | onehot(stream) | onehot(entity_bucket) | dt9 | emb]`, the
/// entity trunk's event-token inputs ([`crate::mind::events`]) as one raw vector, `obs_aug` =
/// [`Self::width`] wide (the features alone without event tokens). An entity record uses its
/// tenant's bucket and the gap since that tenant's previous record; a global record uses
/// `entity_bucket(0)` and the gap since the previous global record.
#[derive(Debug, Clone, Copy)]
pub struct Aug {
    /// Features (`obs_dim`), stream vocabulary, entity buckets, `dt9` and text widths.
    pub obs: usize,
    v_type: usize,
    v_ent: usize,
    dt: usize,
    txt: usize,
}

impl Aug {
    /// `obs_aug`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.obs + self.v_type + self.v_ent + self.dt + self.txt
    }

    /// Write `x[obs..width]` (the features `x[..obs]` are the caller's; `0` allocations).
    pub fn write_tail(
        &self,
        x: &mut [f32],
        stream: u16,
        tenant: u32,
        dt_s: f32,
        text: Option<(f32, &[i8])>,
    ) {
        let (st, rest) = x[self.obs..self.width()].split_at_mut(self.v_type);
        st.fill(0.0);
        if let Some(v) = st.get_mut(usize::from(stream)) {
            *v = 1.0;
        }
        let (en, rest) = rest.split_at_mut(self.v_ent);
        en.fill(0.0);
        if let Some(v) = en.get_mut(entity_bucket(tenant, self.v_ent)) {
            *v = 1.0;
        }
        let (dt, txt) = rest.split_at_mut(self.dt);
        if self.dt > 0 {
            dt.copy_from_slice(&dt_features(dt_s));
        }
        txt.fill(0.0);
        if let Some((scale, q)) = text {
            for (v, &b) in txt.iter_mut().zip(q) {
                *v = f32::from(b) * scale;
            }
        }
    }
}

/// The tiers of a `memory = "hier"` champion.
#[derive(Debug)]
pub struct Hier {
    pub aug: Aug,
    pub group: Tier,
    pub global: Option<Tier>,
}

/// Read the champion's memory layout (`trunk` = the entity trunk when it is a `MinGRU`).
///
/// # Errors
/// A retired `scope.{k}` key, an unknown `memory` value, tier keys without `memory = "hier"`,
/// a non-`MinGRU` champion, layers ≠ 1, or a missing / mis-shaped tier tensor.
pub fn parse(bytes: &[u8], trunk: Option<&MultiHeadPolicy>) -> Result<Option<Hier>, PolicyError> {
    let payload = PolicyMetadata::strip_from(bytes).map_or(bytes, |(p, _)| p);
    if payload.starts_with(&POLICY_V6_MAGIC) {
        return Ok(None);
    }
    let (parsed, blob) = split_safetensors(payload)?;
    let bad = |m: String| PolicyError::InvalidShape(format!("memory: {m}"));
    let (meta, t) = (&parsed.meta, &parsed.tensors);
    if let Some(k) = meta.keys().find(|k| k.starts_with(key::RETIRED_SCOPE)) {
        return Err(bad(format!(
            "`{k}` is retired (per-head scoped memory); export `{}={}` instead",
            key::MEMORY,
            key::MEMORY_HIER
        )));
    }
    let tier_key = |k: &str| {
        [key::GROUP, key::GLOBAL]
            .iter()
            .any(|t| k.starts_with(&format!("{t}.")) || k.starts_with(&format!("fuse.{t}.")))
    };
    match meta.get(key::MEMORY).map(String::as_str) {
        None | Some(key::MEMORY_ENTITY) => {
            return match meta.keys().chain(t.keys()).find(|k| tier_key(k)) {
                Some(k) => Err(bad(format!("`{k}` without `{}=hier`", key::MEMORY))),
                None => Ok(None),
            };
        }
        Some(key::MEMORY_HIER) => {}
        Some(o) => return Err(bad(format!("unknown memory `{o}`"))),
    }
    let Some(m) = trunk else {
        return Err(bad("hier needs a mingru champion".into()));
    };
    let ev = m.event.as_ref();
    let aug = Aug {
        obs: m.obs_dim,
        v_type: ev.map_or(0, |e| e.v_type),
        v_ent: ev.map_or(0, |e| e.v_ent),
        dt: ev.map_or(0, |_| EVENT_DT_FEATURES),
        txt: ev.map_or(0, |e| e.txt_dim),
    };
    let (obs_dim, hidden) = (aug.width(), m.hidden);
    let width = |tier: &str| -> Result<usize, PolicyError> {
        meta.get(&key::tier_hidden(tier)).map_or(Ok(0), |v| {
            v.parse()
                .map_err(|e| bad(format!("`{}`=`{v}`: {e}", key::tier_hidden(tier))))
        })
    };
    let read = |tier: &str, n: usize| -> Result<Tier, PolicyError> {
        let layers = meta.get(&key::tier_layers(tier)).map(String::as_str);
        if layers != Some("1") {
            return Err(bad(format!(
                "`{}` must be \"1\", got {layers:?}",
                key::tier_layers(tier)
            )));
        }
        let enc = read_f32_tensor(t, blob, &key::tier_enc_weight(tier), &[obs_dim, n])?;
        let enc_b = read_f32_tensor(t, blob, &key::tier_enc_bias(tier), &[n])?;
        let w = read_f32_tensor(t, blob, &key::tier_mingru_weight(tier), &[n, 3 * n])?;
        let b = read_f32_tensor(t, blob, &key::tier_mingru_bias(tier), &[3 * n])?;
        let fuse = read_f32_tensor(t, blob, &key::fuse_weight(tier), &[n, hidden])?;
        // `MultiHeadPolicy::new` wants a head; the tier has none.
        let stub = DecisionHead::new(tier, 1, n, vec![0.0; n], vec![0.0])?;
        let mut cell = MultiHeadPolicy::new(
            obs_dim,
            n,
            1,
            transpose_2d(&enc, obs_dim, n),
            enc_b,
            vec![transpose_2d(&w, n, 3 * n)],
            vec![b],
            vec![stub],
            Vec::new(),
            0.0,
        )?;
        cell.heads.clear();
        Ok(Tier { cell, fuse })
    };
    let hg = width(key::GROUP)?;
    if hg == 0 {
        return Err(bad(format!(
            "`{}` must be > 0",
            key::tier_hidden(key::GROUP)
        )));
    }
    let group = read(key::GROUP, hg)?;
    let global = match width(key::GLOBAL)? {
        0 => {
            let off = key::tier_hidden(key::GLOBAL);
            let stray = meta.keys().chain(t.keys()).find(|k| {
                **k != off && (k.starts_with("global.") || k.starts_with("fuse.global."))
            });
            if let Some(k) = stray {
                return Err(bad(format!("`{k}` with no global tier (`{off}` = 0)")));
            }
            None
        }
        hb => Some(read(key::GLOBAL, hb)?),
    };
    Ok(Some(Hier { aug, group, global }))
}
