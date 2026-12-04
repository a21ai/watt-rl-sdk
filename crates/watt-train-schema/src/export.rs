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
//! - **Group / global memory** (act heads with `ActDef.scope` group or global): metadata
//!   [`scope`]`(k)` = `"group"` / `"global"` (must equal the spec's scope). The head then reads
//!   the trunk state of the decision's group (stepped on every event carrying that group id)
//!   or of the project-wide global stream, instead of the entity's own state.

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

/// Metadata: memory scope of act head `k` (`"entity"`, `"group"`, `"global"`).
#[must_use]
pub fn scope(k: usize) -> String {
    format!("scope.{k}")
}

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
        assert_eq!(super::scope(3), "scope.3");
    }
}
