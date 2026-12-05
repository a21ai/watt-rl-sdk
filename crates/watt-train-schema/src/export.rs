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
//! - **Input layout** (docs/INPUT_LAYOUT.md): the checkpoint's input (`obs_dim`) is the model
//!   input schema of the spec it trained on (`ProjectSpec::input_schema()`): every non-target,
//!   non-text field, packed. A `#[watt(target)]` field (labels, live baselines, logged
//!   `p_<choice>`, propensities, `chosen`) has no column. Train on
//!   `ColumnMap::new(&spec.input_schema(), &tape_schema).gather(record_features, input)`.
//!   Store the schema in the checkpoint: metadata [`INPUT_SCHEMA`] = `InputSchema::to_json()`
//!   (safetensors); loaders refuse a checkpoint without it.
//! - **Act mask** (champion-wide): metadata [`ACT_MASK`] = [`ACT_MASK_DECISION`] zeroes, on
//!   every non-global event whose kind is an act's decision `kind`, that act's own choice
//!   columns (its `field`, or every factor field) in the model input before anything reads
//!   them: `ProjectSpec::obs_mask(&input)` then `ObsMask::apply(input, kind, global, act_mask)`.
//!   Other fields are untouched. Absent: no mask; any other value is rejected.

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

/// Metadata: the model's input schema, `InputSchema::to_json()` of
/// [`crate::input::InputSchema`] (docs/INPUT_LAYOUT.md). Loaders prefer it over the spec.
pub const INPUT_SCHEMA: &str = "input_schema";

/// Metadata: the act mask ([`ACT_MASK_DECISION`]; absent = no mask).
pub const ACT_MASK: &str = "act_mask";
/// [`ACT_MASK`] value: zero each act's choice slots on its decision events.
pub const ACT_MASK_DECISION: &str = "decision";
/// Metadata: the checkpoint's serialized [`crate::input::ObsMask`] (`ObsMask::to_json()`:
/// `[[[start,end],...],...]`, indexed by model kind; omitted when empty).
pub const OBS_MASK: &str = "obs_mask";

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
        assert_eq!(super::OBS_MASK, "obs_mask");
    }
}
