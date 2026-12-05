//! Champion export contract: the safetensors tensor names and `__metadata__` keys `watt-train`
//! writes and `Mind` reads. One place, so trainer and runtime cannot drift.
//!
//! `k` is the spec head index: outcomes, then acts, then ranks (`ProjectSpec::head_names`).
//! Every weight is `[in, out]` row-major (as `actor.{k}.weight`). Each key below is optional:
//! a champion without it loads and behaves exactly as before the key existed.
//!
//! Existing keys (for reference):
//! - `actor.{k}.weight [H, A_k]`, `actor.{k}.bias [A_k]`: head `k`'s raw outputs (logits for
//!   bool and act heads, symlog predictions for number heads, scores for rank heads);
//! - `critic.weight [H, 1]`, `critic.bias [1]`: the trunk's value estimate;
//! - metadata `head_names`, `head_kinds` (CSV).
//!
//! Head extensions (`Mind` switches each on when present):
//! - **Quantile heads** (number outcomes with `OutcomeDef.quantiles`): metadata
//!   [`quantiles`]`(k)` = the levels as CSV (must equal the spec's), `actor.{k}` then has one
//!   output per level (symlog space). Metadata [`quantile_monotone`]`(k)` names how raw outputs
//!   become non-crossing quantiles: [`MONOTONE_SORT`] (default: sort ascending) or
//!   [`MONOTONE_CUMSOFTPLUS`] (`q_0 = r_0`, `q_i = q_{i-1} + softplus(r_i)` with
//!   `softplus(x) = max(x, 0) + ln(1 + exp(-|x|))`). Values are `symexp(q_i)`.
//! - **Action-conditioned Q + V** (act heads): [`q_weight`]`(k) [H, A_k]` + [`q_bias`]`(k)
//!   [A_k]` = Q(s, a) per choice (symlog-free, the act's reward scale); optional
//!   [`v_weight`]`(k) [H, 1]` + [`v_bias`]`(k) [1]` = V(s). Without V, `V = Σ_a π(a) Q(s, a)`
//!   with `π = softmax(actor logits / T)`. Decisions take `argmax_a Q`.
//! - **Calibration temperature** (bool and act heads): [`temperature`]`(k) [1]` = scalar
//!   `T > 0`; logits are divided by `T` before sigmoid / softmax.
//! - **Hierarchical memory** (champion-wide, not per head): metadata [`MEMORY`] =
//!   [`MEMORY_HIER`] adds a group tier and optionally a global tier, each a one-layer MinGRU
//!   with the entity trunk's cell and column layout `[h | g | p]`, whose cached output `y`
//!   (`y = σ(a_p)·s + (1−σ(a_p))·x_in`, zeros before the tier's first step) is fused into the
//!   entity trunk input: `x_in = enc(x) + event terms + y_grp[g]·fuse.group.weight +
//!   y_glb·fuse.global.weight`, added once per record before layer 0 (every loop tick reads the
//!   same `x_in`). An entity event fuses the *previous* tier outputs, steps the entity trunk and
//!   the heads, then steps its group's tier on `x`; no group id = no group term. A global event
//!   steps only the global tier. Every head reads the entity state. Tier `t` ∈ {[`GROUP`],
//!   [`GLOBAL`]} with width `H_t`: [`tier_enc_weight`]`(t) [obs_dim, H_t]` +
//!   [`tier_enc_bias`]`(t) [H_t]` (the entity `enc` input `x`), [`tier_mingru_weight`]`(t)
//!   [H_t, 3H_t]` + [`tier_mingru_bias`]`(t) [3H_t]`, [`fuse_weight`]`(t) [H_t, H]` (no bias);
//!   metadata [`tier_hidden`]`(t)` = `H_t` (`global.hidden = 0` or absent: no global tier and no
//!   `global.*` / `fuse.global.*`) and [`tier_layers`]`(t)` = `"1"`. [`MEMORY`] absent or
//!   [`MEMORY_ENTITY`]: none of these keys exist and the champion serves as before.
//! - **Input layout** (docs/INPUT_LAYOUT.md): the checkpoint's input (`obs_dim`) is the model
//!   input schema of the spec it trained on (`ProjectSpec::input_schema()`): every non-target,
//!   non-text field, packed. A `#[watt(target)]` field (labels, live baselines, logged
//!   `p_<choice>`, propensities, `chosen`) has no column. Train on
//!   `ColumnMap::new(&spec.input_schema(), &tape_schema).gather(record_features, input)`.
//!   Store the schema in the checkpoint: metadata [`INPUT_SCHEMA`] = `InputSchema::to_json()`
//!   (safetensors), or for a `WRL6` payload the [`INPUT_SCHEMA_TRAILER`] block. A checkpoint
//!   without it (written before) reads its layout from the spec of its `spec_version`
//!   (`EventSchema::input_schema_for`: a checkpoint whose input is the whole tape slot,
//!   `events.obs_dim`, reads the slot layout with the target slots left `0`).
//! - **Act mask** (champion-wide): metadata [`ACT_MASK`] = [`ACT_MASK_DECISION`] zeroes, on
//!   every non-global event whose kind is an act's decision `kind`, that act's own choice
//!   columns (its `field`, or every factor field) in the model input before anything reads
//!   them (entity encoder, event tokens, the tier input): `ProjectSpec::obs_mask(&input)` then
//!   `ObsMask::apply(input, kind, global, act_mask)`. Other fields are untouched. Absent: no
//!   mask; any other value is rejected.
//! - **Retired:** per-head `scope.{k}` ([`RETIRED_SCOPE`]); `ActDef.scope` names only the stream
//!   the reward query reads. `Mind` rejects a champion carrying it.

/// Raw outputs of head `k` (`[H, A_k]`).
#[must_use]
pub fn actor_weight(k: usize) -> String {
    format!("actor.{k}.weight")
}

/// Bias of head `k` (`[A_k]`).
#[must_use]
pub fn actor_bias(k: usize) -> String {
    format!("actor.{k}.bias")
}

/// Q(s, a) weights of act head `k` (`[H, A_k]`).
#[must_use]
pub fn q_weight(k: usize) -> String {
    format!("q.{k}.weight")
}

/// Q(s, a) bias of act head `k` (`[A_k]`).
#[must_use]
pub fn q_bias(k: usize) -> String {
    format!("q.{k}.bias")
}

/// V(s) weights of act head `k` (`[H, 1]`).
#[must_use]
pub fn v_weight(k: usize) -> String {
    format!("v.{k}.weight")
}

/// V(s) bias of act head `k` (`[1]`).
#[must_use]
pub fn v_bias(k: usize) -> String {
    format!("v.{k}.bias")
}

/// Calibration temperature of head `k` (tensor `[1]`).
#[must_use]
pub fn temperature(k: usize) -> String {
    format!("temperature.{k}")
}

/// Metadata: quantile levels of number head `k` (CSV, e.g. `"0.1,0.5,0.9"`).
#[must_use]
pub fn quantiles(k: usize) -> String {
    format!("quantiles.{k}")
}

/// Metadata: monotone transform of quantile head `k` ([`MONOTONE_SORT`] when absent).
#[must_use]
pub fn quantile_monotone(k: usize) -> String {
    format!("quantile_monotone.{k}")
}

/// Metadata: the champion's memory layout ([`MEMORY_ENTITY`] when absent, or [`MEMORY_HIER`]).
pub const MEMORY: &str = "memory";
/// [`MEMORY`] value: entity state only (the default).
pub const MEMORY_ENTITY: &str = "entity";
/// [`MEMORY`] value: entity trunk plus the group (and optional global) tier.
pub const MEMORY_HIER: &str = "hier";
/// Tier name: one state per group id, stepped after each entity event carrying that group.
pub const GROUP: &str = "group";
/// Tier name: the one project-wide state, stepped by global events.
pub const GLOBAL: &str = "global";
/// Metadata prefix of the retired per-head memory scope (`scope.{k}`); never exported.
pub const RETIRED_SCOPE: &str = "scope.";

/// Metadata: hidden width of tier `t` (`H_t`; `0` for [`GLOBAL`] = no global tier).
#[must_use]
pub fn tier_hidden(t: &str) -> String {
    format!("{t}.hidden")
}

/// Metadata: MinGRU layer count of tier `t` (only `"1"` today).
#[must_use]
pub fn tier_layers(t: &str) -> String {
    format!("{t}.layers")
}

/// Encoder of tier `t` (`[obs_dim, H_t]`, the entity encoder's input).
#[must_use]
pub fn tier_enc_weight(t: &str) -> String {
    format!("{t}.enc.weight")
}

/// Encoder bias of tier `t` (`[H_t]`).
#[must_use]
pub fn tier_enc_bias(t: &str) -> String {
    format!("{t}.enc.bias")
}

/// MinGRU weights of tier `t` (`[H_t, 3H_t]`, columns `[h | g | p]`).
#[must_use]
pub fn tier_mingru_weight(t: &str) -> String {
    format!("{t}.layers.0.mingru.weight")
}

/// MinGRU bias of tier `t` (`[3H_t]`).
#[must_use]
pub fn tier_mingru_bias(t: &str) -> String {
    format!("{t}.layers.0.mingru.bias")
}

/// Fusion of tier `t`'s output into the entity trunk input (`[H_t, H]`, no bias).
#[must_use]
pub fn fuse_weight(t: &str) -> String {
    format!("fuse.{t}.weight")
}

/// Metadata: the model's input schema, `InputSchema::to_json()` of
/// [`crate::input::InputSchema`] (docs/INPUT_LAYOUT.md). Loaders prefer it over the spec.
pub const INPUT_SCHEMA: &str = "input_schema";

/// `WRL6` checkpoints (no metadata map): the [`INPUT_SCHEMA`] JSON as a trailer after the
/// payload and before the `WMD1` footer: `payload ++ json ++ u32 LE len(json) ++ b"WIS1"`.
pub const INPUT_SCHEMA_TRAILER: [u8; 4] = *b"WIS1";

/// Metadata: the act mask ([`ACT_MASK_DECISION`]; absent = no mask).
pub const ACT_MASK: &str = "act_mask";
/// [`ACT_MASK`] value: zero each act's choice slots on its decision events.
pub const ACT_MASK_DECISION: &str = "decision";

/// [`quantile_monotone`] value: sort the raw outputs ascending.
pub const MONOTONE_SORT: &str = "sort";
/// [`quantile_monotone`] value: cumulative softplus increments from the first output.
pub const MONOTONE_CUMSOFTPLUS: &str = "cumsoftplus";

#[cfg(test)]
mod tests {
    #[test]
    fn key_names_are_stable() {
        assert_eq!(super::actor_weight(2), "actor.2.weight");
        assert_eq!(super::q_weight(1), "q.1.weight");
        assert_eq!(super::q_bias(1), "q.1.bias");
        assert_eq!(super::v_weight(1), "v.1.weight");
        assert_eq!(super::v_bias(1), "v.1.bias");
        assert_eq!(super::temperature(0), "temperature.0");
        assert_eq!(super::quantiles(0), "quantiles.0");
        assert_eq!(super::quantile_monotone(0), "quantile_monotone.0");
        assert_eq!(super::tier_enc_weight(super::GROUP), "group.enc.weight");
        assert_eq!(
            super::tier_mingru_bias(super::GLOBAL),
            "global.layers.0.mingru.bias"
        );
        assert_eq!(super::fuse_weight(super::GROUP), "fuse.group.weight");
        assert_eq!(super::tier_hidden(super::GLOBAL), "global.hidden");
        assert_eq!(super::tier_layers(super::GROUP), "group.layers");
    }
}
