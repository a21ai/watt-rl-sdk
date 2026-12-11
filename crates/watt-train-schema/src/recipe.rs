//! Derived training recipe: backbone and optimizer settings from data size and latency budget.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuProfile {
    pub ns_per_mac: f64,
}

impl Default for CpuProfile {
    fn default() -> Self {
        Self { ns_per_mac: 0.25 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackboneSpec {
    pub hidden: usize,
    pub layers: usize,
    pub n_heads: usize,
    pub attn_every: usize,
    pub attn_window: usize,
    pub moe_experts: usize,
    pub moe_top_k: usize,
    pub est_step_us: f64,
}

pub const PARAMS_PER_RECORD: f64 = 24.0;
pub const MIN_HIDDEN: usize = 64;
pub const MAX_HIDDEN: usize = 512;

#[must_use]
pub const fn heads_for(hidden: usize) -> usize {
    if hidden.is_multiple_of(64) {
        hidden / 64
    } else if hidden >= 32 {
        hidden / 32
    } else {
        1
    }
}

fn round32(x: f64) -> usize {
    (((x / 32.0).round() as usize) * 32).clamp(MIN_HIDDEN, MAX_HIDDEN)
}

#[must_use]
pub fn est_step_us(hidden: usize, layers: usize, attn_window: usize, cpu: CpuProfile) -> f64 {
    let h = hidden as f64;
    layers as f64 * (7.0 * h * h + 2.0 * h * attn_window as f64) * cpu.ns_per_mac / 1000.0
}

#[must_use]
pub fn derive_backbone(
    n_records: u64,
    latency_budget_us: Option<f64>,
    cpu: CpuProfile,
) -> BackboneSpec {
    let n = n_records as f64;
    let (layers, moe_experts, moe_top_k) = if n < 1e6 {
        (4, 0, 0)
    } else if n < 1e8 {
        (6, 4, 2)
    } else {
        (8, 8, 2)
    };
    let mut hidden = round32((n * PARAMS_PER_RECORD / (12.0 * layers as f64)).sqrt());
    let attn_window = if n > 1e7 { 128 } else { 64 };
    if let Some(budget) = latency_budget_us.filter(|b| b.is_finite() && *b > 0.0) {
        while hidden > MIN_HIDDEN && est_step_us(hidden, layers, attn_window, cpu) > budget {
            hidden -= 32;
        }
    }
    BackboneSpec {
        hidden,
        layers,
        n_heads: heads_for(hidden),
        attn_every: layers,
        attn_window,
        moe_experts,
        moe_top_k,
        est_step_us: est_step_us(hidden, layers, attn_window, cpu),
    }
}

pub const BASE_LR: f64 = 1.8e-3;
pub const MAX_LR: f64 = 2.5e-3;
pub const BASE_EPOCHS: f64 = 14.0;
pub const BASE_RECORDS: f64 = 90_000.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecipeSpec {
    pub backbone: BackboneSpec,
    pub lr: f64,
    pub epochs: u32,
}

#[must_use]
pub fn lr_for(hidden: usize) -> f64 {
    (BASE_LR * (256.0 / hidden.max(1) as f64).min(1.0).sqrt()).min(MAX_LR)
}

#[must_use]
pub fn derive_recipe(
    n_records: u64,
    latency_budget_us: Option<f64>,
    cpu: CpuProfile,
) -> RecipeSpec {
    let backbone = derive_backbone(n_records, latency_budget_us, cpu);
    let lr = lr_for(backbone.hidden);
    let epochs = (BASE_EPOCHS * (BASE_RECORDS / (n_records as f64).max(1.0)).sqrt())
        .round()
        .clamp(2.0, 40.0) as u32;
    RecipeSpec {
        backbone,
        lr,
        epochs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backbone_grows_with_data_and_shrinks_to_the_latency_budget() {
        let cpu = CpuProfile::default();
        let small = derive_backbone(2_000, None, cpu);
        assert_eq!((small.hidden, small.layers, small.moe_experts), (64, 4, 0));
        // ASG calibration point: 90,433 records → H in the measured 192–256 optimum.
        let asg = derive_backbone(90_433, None, cpu);
        assert_eq!((asg.hidden, asg.layers, asg.n_heads), (224, 4, 7));
        let mid = derive_backbone(20_000_000, None, cpu);
        assert_eq!(mid.layers, 6);
        assert_eq!(mid.moe_experts, 4);
        assert_eq!(mid.attn_window, 128);
        assert!(mid.hidden > small.hidden && mid.hidden.is_multiple_of(32));
        assert_eq!(mid.attn_every, mid.layers, "one SWA layer at the top");
        let big = derive_backbone(5_000_000_000, None, cpu);
        assert_eq!((big.hidden, big.layers, big.moe_experts), (512, 8, 8));

        let tight = derive_backbone(5_000_000_000, Some(50.0), cpu);
        assert!(tight.hidden < big.hidden);
        assert!(tight.est_step_us <= 50.0 || tight.hidden == MIN_HIDDEN);
        assert_eq!(tight.n_heads, heads_for(tight.hidden));
        assert_eq!(
            (heads_for(64), heads_for(96), heads_for(128), heads_for(160)),
            (1, 3, 2, 5)
        );
        assert_eq!(derive_backbone(20_000_000, None, cpu), mid, "deterministic");

        let r = derive_recipe(90_433, None, cpu);
        assert_eq!((r.backbone, r.epochs), (asg, 14));
        assert!((r.lr - BASE_LR).abs() < 1e-12);
        let big = derive_recipe(5_000_000_000, None, cpu);
        assert!(
            (big.lr - BASE_LR / 2f64.sqrt()).abs() < 1e-12,
            "sqrt(256/H) above 256"
        );
        assert_eq!(big.epochs, 2);
    }
}
