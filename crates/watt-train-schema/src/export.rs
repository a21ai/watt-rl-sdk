//! Champion export contract: safetensors tensor names and `__metadata__` keys.

macro_rules! head_keys {
    ($($name:ident => $fmt:literal),* $(,)?) => {$(
        #[must_use]
        pub fn $name(k: usize) -> String { format!($fmt, k) }
    )*};
}

head_keys!(
    actor_weight => "actor.{}.weight",
    actor_bias => "actor.{}.bias",
    q_weight => "q.{}.weight",
    q_bias => "q.{}.bias",
    q_std_weight => "q_std.{}.weight",
    q_std_bias => "q_std.{}.bias",
    v_weight => "v.{}.weight",
    v_bias => "v.{}.bias",
    temperature => "temperature.{}",
    quantiles => "quantiles.{}",
    quantile_monotone => "quantile_monotone.{}",
    jepa_dyn_w1 => "jepa.dyn.{}.w1",
    jepa_dyn_b1 => "jepa.dyn.{}.b1",
    jepa_dyn_w2 => "jepa.dyn.{}.w2",
    jepa_dyn_b2 => "jepa.dyn.{}.b2",
    jepa_dyn_rew_w => "jepa.dyn.{}.rew_w",
    jepa_dyn_rew_b => "jepa.dyn.{}.rew_b",
);

pub const INPUT_SCHEMA: &str = "input_schema";
pub const ACT_MASK: &str = "act_mask";
pub const ACT_MASK_DECISION: &str = "decision";
pub const OBS_MASK: &str = "obs_mask";
pub const MONOTONE_SORT: &str = "sort";
pub const MONOTONE_CUMSOFTPLUS: &str = "cumsoftplus";
pub const EVENT_REF_WEIGHT: &str = "event.ref.weight";
pub const EVENT_REF_DIM: &str = "event_ref_dim";
pub const EVENT_REF_CTX_DIM: &str = "event_ref_ctx_dim";
pub const JEPA_GAMMA: &str = "jepa_gamma";
pub const PARITY_PROBE: &str = "parity_probe";

#[cfg(test)]
mod tests {
    #[test]
    fn key_names_are_stable() {
        assert_eq!(super::actor_weight(2), "actor.2.weight");
        assert_eq!(super::q_weight(1), "q.1.weight");
        assert_eq!(super::q_bias(1), "q.1.bias");
        assert_eq!(super::q_std_weight(1), "q_std.1.weight");
        assert_eq!(super::q_std_bias(1), "q_std.1.bias");
        assert_eq!(super::v_weight(1), "v.1.weight");
        assert_eq!(super::v_bias(1), "v.1.bias");
        assert_eq!(super::temperature(0), "temperature.0");
        assert_eq!(super::quantiles(0), "quantiles.0");
        assert_eq!(super::quantile_monotone(0), "quantile_monotone.0");
        assert_eq!(super::OBS_MASK, "obs_mask");
    }
}
