//! Fail-Closed, Bitter-Lesson Autonomous Ops Capability Framework (`v0.8.5`, `0` external deps,
//! `#![forbid(unsafe_code)]`).
//!
//! Generalizes the ASG Glass + Shreddy's Tacos fail-closed `OpsCapability` pattern AND aligns
//! with Watt Mission Control's universal `Knob` / `Fact` / `Series` architecture so every
//! vertical — and the fleet control plane itself — runs autonomous actions through one uniform,
//! shadow-first, closed-loop RL contract:
//! - **Fail-closed safety:** every capability defaults to [`CapabilityMode::ShadowOnly`]
//!   (`is_armed() == false`).
//! - **Pure & idempotent:** [`OpsCapability::propose`] never performs external writes and carries
//!   a deterministic `dedupe_key`.
//! - **Bitter-Lesson learnable:** proposals carry optional `policy_score`, `decision_seq`
//!   (joining into `WT02` / [`crate::DelayedRewardJoiner`] / [`crate::DecisionRing`]), and
//!   structured numeric [`ActionKnob`]s so hand-tuned thresholds gradually give way to learned
//!   `MinGRU` / `SetTransformer` policies scored against real [`ProposalOutcome`] rewards.

use std::fmt::Write as _;

/// Execution mode for an [`OpsCapability`]: fail-closed [`Self::ShadowOnly`] by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CapabilityMode {
    /// Proposals are evaluated and audit-logged only; no external side effects are executed.
    #[default]
    #[cfg_attr(feature = "serde", serde(rename = "shadow"))]
    ShadowOnly,
    /// Explicit write flag is enabled on runtime state; downstream executor may act on proposals.
    #[cfg_attr(feature = "serde", serde(rename = "armed"))]
    Armed,
}

impl CapabilityMode {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ShadowOnly => "shadow",
            Self::Armed => "armed",
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_armed(armed: bool) -> Self {
        if armed {
            Self::Armed
        } else {
            Self::ShadowOnly
        }
    }
}

/// Structured numeric parameter ("knob") attached to a [`ProposedAction`], aligning directly
/// with Watt Mission Control's universal `Knob` atom and continuous/discrete RL action heads
/// (e.g. `discount_pct = 10.0`, `power_limit_w = 250.0`, `followup_delay_h = 24.0`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ActionKnob {
    pub name: String,
    pub value: f32,
    pub unit: String,
}

impl ActionKnob {
    #[must_use]
    pub fn new(name: impl Into<String>, value: f32, unit: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value,
            unit: unit.into(),
        }
    }
}

/// Universal self-describing metric / fact atom (`Series` / `Fact`), aligning Watt Mission
/// Control's fleet telemetry with vertical `/rl/mind` snapshots.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MetricPoint {
    pub name: String,
    pub value: f32,
    pub unit: String,
    pub ts_ms: u64,
}

impl MetricPoint {
    #[must_use]
    pub fn new(name: impl Into<String>, value: f32, unit: impl Into<String>, ts_ms: u64) -> Self {
        Self {
            name: name.into(),
            value,
            unit: unit.into(),
            ts_ms,
        }
    }

    /// Stable 64-bit FNV-1a metric identifier for schema-evolvable token encoding (`0` allocs).
    #[inline]
    #[must_use]
    pub fn metric_id(&self) -> u64 {
        crate::text::fnv1a_64(self.name.as_bytes())
    }
}

/// Self-describing numeric parameter specification (`[min, max]` + `default` + `unit`) for
/// automatic normalized `[-1, 1]` observation encoding and continuous action clamping.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KnobSpec {
    pub name: String,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    pub unit: String,
}

impl KnobSpec {
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        min: f32,
        max: f32,
        default: f32,
        unit: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            min,
            max,
            default,
            unit: unit.into(),
        }
    }

    /// Normalize `value` from `[min, max]` into `[-1.0, 1.0]` (`0.0` on non-finite or degenerate bounds).
    #[inline]
    #[must_use]
    pub fn normalize(&self, value: f32) -> f32 {
        let span = self.max - self.min;
        if !value.is_finite() || !span.is_finite() || span <= 1e-12 {
            return 0.0;
        }
        let u = ((value - self.min) / span).clamp(0.0, 1.0);
        u.mul_add(2.0, -1.0)
    }

    /// Map a normalized policy output in `[-1.0, 1.0]` back into `[min, max]`.
    #[inline]
    #[must_use]
    pub fn denormalize(&self, norm: f32) -> f32 {
        let span = self.max - self.min;
        if !norm.is_finite() || !span.is_finite() || span <= 1e-12 {
            return self.default;
        }
        let u = (norm.clamp(-1.0, 1.0) + 1.0) * 0.5;
        u.mul_add(span, self.min).clamp(self.min, self.max)
    }

    /// Derive a [`crate::guard::OutputBound`] directly from this [`KnobSpec`] (single source of
    /// truth for `guard_continuous_outputs`).
    #[inline]
    #[must_use]
    pub const fn to_output_bound(&self) -> crate::guard::OutputBound {
        crate::guard::OutputBound::new(self.min, self.max, self.default)
    }

    /// Clamp an [`ActionKnob`] in-place against `[self.min, self.max]`, substituting `self.default`
    /// on non-finite values. Returns `true` if the value was modified.
    #[inline]
    pub fn clamp_knob(&self, knob: &mut ActionKnob) -> bool {
        let before = knob.value;
        let clamped = if before.is_finite() {
            before.clamp(self.min, self.max)
        } else {
            self.default.clamp(self.min, self.max)
        };
        knob.value = clamped;
        !before.is_finite() || (clamped - before).abs() > 0.0
    }

    /// Derive multi-head `Wt02TrainConfig` head metadata (`head_names`, `act_dim`,
    /// `continuous_head`) directly from a slice of [`KnobSpec`]s (single source of truth).
    #[must_use]
    pub fn apply_to_wt02_config(
        specs: &[Self],
        mut cfg: crate::train::Wt02TrainConfig,
    ) -> crate::train::Wt02TrainConfig {
        if specs.is_empty() {
            return cfg;
        }
        let names = specs
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let ones = vec!["1"; specs.len()].join(",");
        cfg.head_names = Some(names);
        cfg.act_dim = Some(ones.clone());
        cfg.continuous_head = if specs.len() == 1 {
            crate::train::ContinuousHeadSpec::All
        } else {
            crate::train::ContinuousHeadSpec::Csv(ones)
        };
        cfg
    }
}

/// Universal self-describing observation snapshot (`entity_id`, `ts_ms`, `facts`, `knobs`)
/// shared between Watt Mission Control (`Node`/`Workload`/`Sink`) and business verticals
/// (ASG Glass, Shreddy's Tacos, etc.).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ObservationFrame {
    pub entity_id: String,
    pub ts_ms: u64,
    pub facts: Vec<MetricPoint>,
    pub knobs: Vec<ActionKnob>,
}

impl ObservationFrame {
    #[must_use]
    pub fn new(entity_id: impl Into<String>, ts_ms: u64) -> Self {
        Self {
            entity_id: entity_id.into(),
            ts_ms,
            facts: Vec::new(),
            knobs: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_fact(
        mut self,
        name: impl Into<String>,
        value: f32,
        unit: impl Into<String>,
    ) -> Self {
        let ts = self.ts_ms;
        self.facts.push(MetricPoint::new(name, value, unit, ts));
        self
    }

    #[must_use]
    pub fn with_knob(
        mut self,
        name: impl Into<String>,
        value: f32,
        unit: impl Into<String>,
    ) -> Self {
        self.knobs.push(ActionKnob::new(name, value, unit));
        self
    }

    /// Encode this frame into a normalized `[-1.0, 1.0]` observation slice in `specs` order with
    /// **`0` heap allocations**. Missing fields fall back to `spec.default`. Returns the number
    /// of slots written (`specs.len().min(out.len())`).
    #[inline]
    pub fn encode_into(&self, specs: &[KnobSpec], out: &mut [f32]) -> usize {
        let n = specs.len().min(out.len());
        for (slot, spec) in out[..n].iter_mut().zip(&specs[..n]) {
            let raw = self
                .facts
                .iter()
                .find(|f| f.name == spec.name)
                .map(|f| f.value)
                .or_else(|| {
                    self.knobs
                        .iter()
                        .find(|k| k.name == spec.name)
                        .map(|k| k.value)
                })
                .unwrap_or(spec.default);
            *slot = spec.normalize(raw);
        }
        n
    }

    /// Schema-evolvable entity-set encoding (`v0.9.0`, `0` heap allocations) for
    /// [`crate::SetTransformer`] / [`crate::RuntimePolicy::score_entities`].
    ///
    /// Encodes each `(fact | knob)` in this frame as a self-describing token row of width
    /// `token_dim` (`>= 8`) into `out[..n_tokens * token_dim]`:
    /// - `[0..4]`: deterministic 4-dim normalized hash signature derived from `fnv1a_64(name)`
    /// - `[4]`: `sign(value)` (`-1.0`, `0.0`, `+1.0`)
    /// - `[5]`: `ln(1 + |value|)` (scale-invariant magnitude)
    /// - `[6]`: `is_knob` (`0.0` for fact, `1.0` for knob)
    /// - `[7]`: `age_norm = ln(1 + (frame.ts_ms - point.ts_ms) / 1000)` (`0.0` for knobs)
    /// - `[8..token_dim]`: zero-padded
    ///
    /// Adding or removing metrics never invalidates existing checkpoints or historical tapes.
    /// Returns the number of tokens written (`<= max_tokens`).
    #[inline]
    pub fn encode_entity_tokens_into(
        &self,
        max_tokens: usize,
        token_dim: usize,
        out: &mut [f32],
    ) -> usize {
        if max_tokens == 0 || token_dim < 8 {
            return 0;
        }
        let cap = max_tokens.min(out.len() / token_dim);
        let mut written = 0usize;

        let write_token = |dst: &mut [f32], id_hash: u64, value: f32, is_knob: f32, age_s: f32| {
            dst.fill(0.0);
            // 4-dim deterministic signature in [-1, 1] from 64-bit FNV-1a name hash.
            for (k, slot) in dst.iter_mut().enumerate().take(4) {
                let u16_part = ((id_hash >> (k * 16)) & 0xFFFF) as f32;
                *slot = (u16_part / 32767.5) - 1.0;
            }
            let v = if value.is_finite() { value } else { 0.0 };
            dst[4] = if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            };
            dst[5] = crate::math::fast_ln_pos_f32(1.0 + v.abs());
            dst[6] = is_knob;
            dst[7] = if age_s > 0.0 && age_s.is_finite() {
                crate::math::fast_ln_pos_f32(1.0 + age_s)
            } else {
                0.0
            };
        };

        for f in &self.facts {
            if written >= cap {
                break;
            }
            let age_s = self.ts_ms.saturating_sub(f.ts_ms) as f32 * 1e-3;
            let row = &mut out[written * token_dim..(written + 1) * token_dim];
            write_token(row, f.metric_id(), f.value, 0.0, age_s);
            written += 1;
        }
        for k in &self.knobs {
            if written >= cap {
                break;
            }
            let id_hash = crate::text::fnv1a_64(k.name.as_bytes());
            let row = &mut out[written * token_dim..(written + 1) * token_dim];
            write_token(row, id_hash, k.value, 1.0, 0.0);
            written += 1;
        }
        written
    }

    /// Zero-dependency JSON serialization.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("{\"entity_id\":\"");
        push_json_esc(&mut out, &self.entity_id);
        let _ = write!(out, "\",\"ts_ms\":{},\"facts\":[", self.ts_ms);
        for (i, f) in self.facts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":\"");
            push_json_esc(&mut out, &f.name);
            let val = if f.value.is_finite() { f.value } else { 0.0 };
            let _ = write!(out, "\",\"value\":{val},\"unit\":\"");
            push_json_esc(&mut out, &f.unit);
            let _ = write!(out, "\",\"ts_ms\":{}}}", f.ts_ms);
        }
        out.push_str("],\"knobs\":[");
        for (i, k) in self.knobs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":\"");
            push_json_esc(&mut out, &k.name);
            let val = if k.value.is_finite() { k.value } else { 0.0 };
            let _ = write!(out, "\",\"value\":{val},\"unit\":\"");
            push_json_esc(&mut out, &k.unit);
            out.push_str("\"}");
        }
        out.push_str("]}");
        out
    }
}

/// Statistical thresholds for data-driven auto-arm readiness (advisory only — never auto-flips
/// [`OpsCapability::is_armed`], preserving fail-closed safety).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ArmReadinessConfig {
    /// Minimum resolved outcomes required before recommending arming (default `30`).
    pub min_outcomes: u64,
    /// Minimum mean reward required (default `0.0`).
    pub min_mean_reward: f32,
    /// Minimum lower-confidence-bound (`mean - z * stderr`) required (default `0.0`).
    pub min_lcb_reward: f32,
    /// Conservative z-multiplier for LCB (default `1.96`).
    pub z_score: f32,
}

impl Default for ArmReadinessConfig {
    fn default() -> Self {
        Self {
            min_outcomes: 30,
            min_mean_reward: 0.0,
            min_lcb_reward: 0.0,
            z_score: 1.96,
        }
    }
}

/// Statistical readiness verdict computed by [`CapabilityOutcomeTracker::evaluate_readiness`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ArmReadiness {
    pub ready: bool,
    pub outcome_count: u64,
    pub mean_reward: Option<f32>,
    pub std_reward: Option<f32>,
    pub reward_lcb: Option<f32>,
    pub reason: &'static str,
}

/// Zero-allocation online Welford reward tracker for a single [`OpsCapability`].
///
/// Tracks `(count, mean, M2)` in `f64` so dashboards and `/api/v1/capabilities` can surface
/// data-driven [`ArmReadiness`] (`mean - z * stderr`) instead of guessing when to flip `ENABLE_*`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CapabilityOutcomeTracker {
    count: u64,
    mean: f64,
    m2: f64,
}

impl CapabilityOutcomeTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Record one resolved outcome reward (`0` allocations; ignores non-finite values).
    #[inline]
    pub fn record(&mut self, reward: f32) {
        if !reward.is_finite() {
            return;
        }
        let x = f64::from(reward);
        self.count = self.count.saturating_add(1);
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    #[inline]
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    #[inline]
    #[must_use]
    pub fn mean(&self) -> Option<f32> {
        (self.count > 0).then_some(self.mean as f32)
    }

    /// Sample standard deviation (`None` when `count < 2`).
    #[inline]
    #[must_use]
    pub fn std_dev(&self) -> Option<f32> {
        if self.count < 2 {
            return None;
        }
        let var = (self.m2 / ((self.count - 1) as f64)).max(0.0);
        Some(var.sqrt() as f32)
    }

    /// Conservative lower confidence bound: `mean - z * std_dev / sqrt(count)`.
    #[inline]
    #[must_use]
    pub fn lcb(&self, z_score: f32) -> Option<f32> {
        let m = self.mean()?;
        if self.count < 2 {
            return None;
        }
        let sd = self.std_dev()?;
        let stderr = sd / (self.count as f32).sqrt();
        Some(m - z_score.max(0.0) * stderr)
    }

    /// Evaluate whether accumulated shadow/live outcomes statistically support arming.
    #[must_use]
    pub fn evaluate_readiness(&self, cfg: &ArmReadinessConfig) -> ArmReadiness {
        let mean_reward = self.mean();
        let std_reward = self.std_dev();
        let reward_lcb = self.lcb(cfg.z_score);
        if self.count < cfg.min_outcomes.max(2) {
            return ArmReadiness {
                ready: false,
                outcome_count: self.count,
                mean_reward,
                std_reward,
                reward_lcb,
                reason: "insufficient_outcomes",
            };
        }
        let m = mean_reward.unwrap_or(f32::NEG_INFINITY);
        if m < cfg.min_mean_reward {
            return ArmReadiness {
                ready: false,
                outcome_count: self.count,
                mean_reward,
                std_reward,
                reward_lcb,
                reason: "mean_below_threshold",
            };
        }
        let lcb = reward_lcb.unwrap_or(f32::NEG_INFINITY);
        if lcb < cfg.min_lcb_reward {
            return ArmReadiness {
                ready: false,
                outcome_count: self.count,
                mean_reward,
                std_reward,
                reward_lcb,
                reason: "lcb_below_threshold",
            };
        }
        ArmReadiness {
            ready: true,
            outcome_count: self.count,
            mean_reward,
            std_reward,
            reward_lcb,
            reason: "ready",
        }
    }

    /// Convert directly into a [`CapabilityTelemetry`] rollup for [`CapabilityRegistry::status_views_with_telemetry`].
    #[must_use]
    pub fn to_telemetry(
        &self,
        recent_proposals_count: usize,
        last_proposed_ms: u64,
        cfg: &ArmReadinessConfig,
    ) -> CapabilityTelemetry {
        let r = self.evaluate_readiness(cfg);
        CapabilityTelemetry {
            recent_proposals_count,
            outcome_count: r.outcome_count,
            mean_reward: r.mean_reward,
            reward_lcb: r.reward_lcb,
            arm_ready: r.ready,
            last_proposed_ms,
        }
    }
}

/// Multi-capability closed-loop outcome & proposal ledger (`v0.9.0`), wiring
/// [`CapabilityRegistry`] + [`ProposalOutcome`] + [`CapabilityOutcomeTracker`] +
/// [`ArmReadinessConfig`] into one zero-boilerplate component.
#[derive(Debug, Clone, Default)]
pub struct CapabilityOutcomeLedger {
    trackers: std::collections::BTreeMap<String, CapabilityOutcomeTracker>,
    proposals_count: std::collections::BTreeMap<String, usize>,
    last_proposed_ms: std::collections::BTreeMap<String, u64>,
}

impl CapabilityOutcomeLedger {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `capability_id` emitted a proposal at `ts_ms`.
    pub fn record_proposal(&mut self, capability_id: &str, ts_ms: u64) {
        *self
            .proposals_count
            .entry(capability_id.to_string())
            .or_insert(0) += 1;
        let entry = self
            .last_proposed_ms
            .entry(capability_id.to_string())
            .or_insert(0);
        if ts_ms > *entry {
            *entry = ts_ms;
        }
    }

    /// Record a resolved [`ProposalOutcome`] into the corresponding capability's Welford tracker.
    pub fn record_outcome(&mut self, outcome: &ProposalOutcome) {
        self.trackers
            .entry(outcome.capability_id.clone())
            .or_default()
            .record(outcome.reward);
    }

    /// Inspect a capability's underlying [`CapabilityOutcomeTracker`].
    #[must_use]
    pub fn tracker(&self, capability_id: &str) -> Option<&CapabilityOutcomeTracker> {
        self.trackers.get(capability_id)
    }

    /// Build [`CapabilityTelemetry`] for one capability ID.
    #[must_use]
    pub fn telemetry_for(
        &self,
        capability_id: &str,
        cfg: &ArmReadinessConfig,
    ) -> CapabilityTelemetry {
        let count = self
            .proposals_count
            .get(capability_id)
            .copied()
            .unwrap_or(0);
        let last_ms = self
            .last_proposed_ms
            .get(capability_id)
            .copied()
            .unwrap_or(0);
        match self.trackers.get(capability_id) {
            Some(t) => t.to_telemetry(count, last_ms, cfg),
            None => CapabilityTelemetry {
                recent_proposals_count: count,
                last_proposed_ms: last_ms,
                ..CapabilityTelemetry::default()
            },
        }
    }

    /// Build enriched [`CapabilityStatusView`]s for an entire [`CapabilityRegistry`] in one call.
    #[must_use]
    pub fn status_views<F: CtxFamily, State, P>(
        &self,
        registry: &CapabilityRegistry<F, State, P>,
        state: &State,
        cfg: &ArmReadinessConfig,
    ) -> Vec<CapabilityStatusView> {
        registry.status_views_with_telemetry(state, |id| self.telemetry_for(id, cfg))
    }
}

/// Pure, idempotent action proposal emitted by an [`OpsCapability`].
///
/// Works identically for initial heuristic shadow rules (`policy_score: None`) and learned RL
/// policies (`policy_score: Some(...)`, `decision_seq: Some(...)`, `knobs: [...]`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ProposedAction<P = String> {
    pub capability_id: &'static str,
    pub dedupe_key: String,
    pub summary: String,
    pub payload: P,
    /// Optional learned policy score / expected value (e.g. `MinGRU` margin, critic Q-value, or
    /// `SetTransformer` rank score). `None` for pure heuristic proposals.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub policy_score: Option<f32>,
    /// Optional decision sequence ID linking this proposal to `WT02` /
    /// [`crate::DelayedRewardJoiner`] / [`crate::DecisionRing`] for closed-loop reward joining.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub decision_seq: Option<u64>,
    /// Optional structured numeric knobs (aligns with Mission Control's `Knob` atom).
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Vec::is_empty"))]
    pub knobs: Vec<ActionKnob>,
}

impl<P> ProposedAction<P> {
    /// Construct a proposal with default `policy_score: None`, `decision_seq: None`, and empty
    /// `knobs`.
    #[must_use]
    pub fn new(
        capability_id: &'static str,
        dedupe_key: impl Into<String>,
        summary: impl Into<String>,
        payload: P,
    ) -> Self {
        Self {
            capability_id,
            dedupe_key: dedupe_key.into(),
            summary: summary.into(),
            payload,
            policy_score: None,
            decision_seq: None,
            knobs: Vec::new(),
        }
    }

    /// Attach a learned policy score / expected value to this proposal.
    #[must_use]
    pub const fn with_policy_score(mut self, score: f32) -> Self {
        self.policy_score = Some(score);
        self
    }

    /// Attach a `WT02` / `DelayedRewardJoiner` `decision_seq` to close the RL feedback loop.
    #[must_use]
    pub const fn with_decision_seq(mut self, seq: u64) -> Self {
        self.decision_seq = Some(seq);
        self
    }

    /// Append a structured numeric [`ActionKnob`] to this proposal.
    #[must_use]
    pub fn with_knob(
        mut self,
        name: impl Into<String>,
        value: f32,
        unit: impl Into<String>,
    ) -> Self {
        self.knobs.push(ActionKnob::new(name, value, unit));
        self
    }
}

/// Real-world (or shadow counterfactual) outcome attributed back to a [`ProposedAction`] via
/// `dedupe_key` and/or `decision_seq` — closes the Bitter Lesson RL loop.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProposalOutcome {
    pub capability_id: String,
    pub dedupe_key: String,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub decision_seq: Option<u64>,
    /// `true` if executed while [`CapabilityMode::Armed`], `false` if observed in `ShadowOnly`.
    pub executed: bool,
    /// Scalar RL reward attributed to this proposal (e.g. margin delta, reorder, $/kWh lift).
    pub reward: f32,
    pub resolved_at_ms: u64,
}

/// Lifetime-parameterized context family (GAT) enabling zero-copy borrowed contexts (such as
/// `TapeContext<'a>`) inside a `'static`, `Send + Sync` [`CapabilityRegistry`].
///
/// For owned `'static` contexts, use [`OwnedCtx<T>`] with zero boilerplate:
/// `CapabilityRegistry<OwnedCtx<MyCtx>, MyState>`.
///
/// ```ignore
/// struct TapeContext<'a> {
///     records: &'a [f32],
///     now_ms: i64,
/// }
///
/// struct TapeCtxFamily;
/// impl watt_rl_sdk::CtxFamily for TapeCtxFamily {
///     type Ctx<'a> = TapeContext<'a>;
/// }
/// ```
pub trait CtxFamily: 'static {
    type Ctx<'a>;
}

/// Zero-boilerplate [`CtxFamily`] adapter for owned `'static` context types.
pub struct OwnedCtx<T: 'static>(core::marker::PhantomData<fn() -> T>);

impl<T: 'static> CtxFamily for OwnedCtx<T> {
    type Ctx<'a> = T;
}

/// Fail-closed operational capability contract shared across all Watt RL verticals and
/// Mission Control (`v0.9.0`: unified onto GAT [`CtxFamily`] for zero-copy borrowed contexts).
///
/// Implementors MUST keep [`Self::propose`] pure (no external writes) and override
/// [`Self::is_armed`] only to read an explicit opt-in write flag from `State` (defaults to
/// `false` so unconfigured or unknown capabilities stay strictly in `ShadowOnly` mode).
pub trait OpsCapability<F: CtxFamily, State, P = String>: Send + Sync {
    /// Stable machine identifier (e.g. `"late_order_sms"`, `"quote_followup"`, `"switch_sink"`).
    fn id(&self) -> &'static str;

    /// Environment / config write flag that arms this capability (e.g. `"ENABLE_LATE_ORDER_SMS"`).
    fn write_flag(&self) -> &'static str;

    /// Category label surfaced in `/api/v1/capabilities` & `/rl/mind` (default `"ops"`).
    fn kind(&self) -> &'static str {
        "ops"
    }

    /// Returns `true` ONLY when the runtime state explicitly enables this capability's write flag.
    /// **Fail-closed default: `false`.**
    fn is_armed(&self, _state: &State) -> bool {
        false
    }

    /// Canonical kill-switch / gate name for telemetry & audit logs (`"capability:<id>"`).
    fn gate_name(&self) -> String {
        format!("capability:{}", self.id())
    }

    /// Purely evaluate a borrowed `ctx` (`&F::Ctx<'a>`) and optionally emit a deduplicatable
    /// [`ProposedAction`] with zero context cloning.
    fn propose<'a>(&self, ctx: &F::Ctx<'a>) -> Option<ProposedAction<P>>;

    /// Which head of the project's one model backs this capability (`None` = not model-backed
    /// yet, `v0.9.6`).
    fn head(&self) -> Option<&'static str> {
        None
    }

    /// The capability's outcome for event `i` of one entity's stream: the training label of
    /// its [`Self::head`] (`None` = undefined for this event, masked). It may read later events
    /// (`events[i + 1..]`) up to the outcome's horizon; the Dataset builder never trains on
    /// rows the lockbox holds.
    fn label(&self, _events: &[crate::project::EventRecord], _i: usize) -> Option<f32> {
        None
    }

    /// Every event's outcome for one entity at once (`out.len() == events.len()`). Override it
    /// when outcomes are computed per entity in one pass (joins, horizons); the default calls
    /// [`Self::label`] per event.
    fn labels(&self, events: &[crate::project::EventRecord], out: &mut [Option<f32>]) {
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.label(events, i);
        }
    }

    /// Lockbox metric for this capability's head, an [`crate::eval::EvalMetric`] name
    /// (`"roc_auc"`, `"entity_roc_auc"`, `"best_f2"`, `"first_fire_f2"`, ...; `v0.9.6`).
    fn metric(&self) -> Option<&'static str> {
        None
    }

    /// Direction of [`Self::metric`] (`v0.9.6`).
    fn direction(&self) -> crate::lineage::MetricDirection {
        crate::lineage::MetricDirection::HigherIsBetter
    }

    /// Fixed Elo anchor / reference baseline for the metric (e.g. `0.5` for AUC, `v0.9.6`).
    fn anchor(&self) -> f64 {
        0.0
    }

    /// Optional theoretical ceiling of the metric (`v0.9.6`).
    fn ceiling(&self) -> Option<f64> {
        None
    }

    /// `true` for the project model's primary capability: it must strictly beat its bar to
    /// promote; the others must only not regress (`v0.9.6`). If none is marked, the first
    /// model-backed capability is primary.
    fn is_primary(&self) -> bool {
        false
    }

    /// What actually decides this capability live today when it is not the armed model head
    /// (e.g. `"parser OR old 6-head"`, `v0.9.6`). Audits treat it as a heuristic decider.
    fn decided_by(&self) -> Option<&'static str> {
        None
    }
}

/// Project-level fields of a [`CapabilityRegistry::write_snapshot`] (`v0.9.6`).
#[derive(Debug, Clone, Copy)]
pub struct SnapshotHeader<'a> {
    /// Display name (e.g. `"ASG Glass"`).
    pub project_display: &'a str,
    /// The one named project model (e.g. `ModelId::new("asg-glass", "Squeegee")`).
    pub model: &'a crate::fleet::ModelId,
    /// Champion generation (shared by every capability).
    pub generation: u64,
}

/// Measured scores for one capability in a [`CapabilityRegistry::write_snapshot`] (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CapabilityScores {
    /// This head on the current sealed lockbox.
    pub lockbox_score: Option<f64>,
    /// Static / reference baseline.
    pub baseline: Option<f64>,
    /// The shipping decision path scored on the same lockbox.
    pub live_path_baseline: Option<f64>,
}

/// Outcome of evaluating one registered [`OpsCapability`] during [`CapabilityRegistry::run_shadow_pass`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CapabilityEvalResult<P = String> {
    pub capability_id: &'static str,
    pub write_flag: &'static str,
    pub mode: CapabilityMode,
    pub armed: bool,
    pub proposed: Option<ProposedAction<P>>,
    /// `true` when `proposed` was `Some` AND `record_fn` recorded it as a new (non-duplicate) proposal.
    pub recorded: bool,
}

/// Lightweight telemetry rollup passed into [`CapabilityRegistry::status_views_with_telemetry`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CapabilityTelemetry {
    pub recent_proposals_count: usize,
    pub outcome_count: u64,
    pub mean_reward: Option<f32>,
    pub reward_lcb: Option<f32>,
    pub arm_ready: bool,
    pub last_proposed_ms: u64,
}

/// Serializable status snapshot for `/api/v1/capabilities` and `/rl/mind`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CapabilityStatusView {
    pub id: String,
    pub write_flag: String,
    pub armed: bool,
    pub mode: CapabilityMode,
    pub recent_proposals_count: usize,
    pub kind: String,
    /// Number of resolved [`ProposalOutcome`]s attributed to this capability.
    #[cfg_attr(feature = "serde", serde(default))]
    pub outcome_count: u64,
    /// Mean observed RL reward across resolved outcomes (`None` until first outcome arrives).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub mean_reward: Option<f32>,
    /// Conservative lower confidence bound on reward (`mean - z * stderr`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub reward_lcb: Option<f32>,
    /// Advisory data-driven readiness signal (`true` when outcome count, mean, and LCB clear gate).
    #[cfg_attr(feature = "serde", serde(default))]
    pub arm_ready: bool,
    /// Unix timestamp (ms) of the most recent proposal (`0` = never proposed; liveness = `now - last_proposed_ms`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub last_proposed_ms: u64,
}

impl CapabilityStatusView {
    /// Append this status view as a zero-dep JSON object into `out`.
    pub fn push_json(&self, out: &mut String) {
        out.push_str("{\"id\":\"");
        push_json_esc(out, &self.id);
        out.push_str("\",\"write_flag\":\"");
        push_json_esc(out, &self.write_flag);
        let _ = write!(
            out,
            "\",\"armed\":{},\"mode\":\"{}\",\"recent_proposals_count\":{},\"kind\":\"",
            self.armed,
            self.mode.as_str(),
            self.recent_proposals_count
        );
        push_json_esc(out, &self.kind);
        let _ = write!(out, "\",\"outcome_count\":{}", self.outcome_count);
        if let Some(r) = self.mean_reward.filter(|v| v.is_finite()) {
            let _ = write!(out, ",\"mean_reward\":{r}");
        }
        if let Some(lcb) = self.reward_lcb.filter(|v| v.is_finite()) {
            let _ = write!(out, ",\"reward_lcb\":{lcb}");
        }
        let _ = write!(
            out,
            ",\"arm_ready\":{},\"last_proposed_ms\":{}}}",
            self.arm_ready, self.last_proposed_ms
        );
    }

    /// Zero-dependency JSON serialization of this status view.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(200);
        self.push_json(&mut out);
        out
    }
}

/// Zero-dependency JSON array serializer for a slice of [`CapabilityStatusView`]s
/// (ready for `/api/v1/capabilities` or embedding in `/rl/mind`).
#[must_use]
pub fn status_views_to_json(views: &[CapabilityStatusView]) -> String {
    let mut out = String::with_capacity(views.len() * 200 + 2);
    out.push('[');
    for (i, v) in views.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        v.push_json(&mut out);
    }
    out.push(']');
    out
}

/// `'static`, `Send + Sync` ordered registry of fail-closed [`OpsCapability`] implementations
/// parameterized by a [`CtxFamily`] (use [`OwnedCtx<T>`] for owned contexts or a custom
/// [`CtxFamily`] for zero-copy borrowed tape contexts).
pub struct CapabilityRegistry<F: CtxFamily, State, P = String> {
    caps: Vec<Box<dyn OpsCapability<F, State, P>>>,
}

impl<F: CtxFamily, State, P> Default for CapabilityRegistry<F, State, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: CtxFamily, State, P> CapabilityRegistry<F, State, P> {
    #[must_use]
    pub fn new() -> Self {
        Self { caps: Vec::new() }
    }

    /// Register one capability into the registry.
    pub fn register<C>(&mut self, cap: C)
    where
        C: OpsCapability<F, State, P> + 'static,
    {
        self.caps.push(Box::new(cap));
    }

    /// Builder-style registration helper.
    #[must_use]
    pub fn with_capability<C>(mut self, cap: C) -> Self
    where
        C: OpsCapability<F, State, P> + 'static,
    {
        self.register(cap);
        self
    }

    /// Borrow all registered capabilities in registration order.
    #[inline]
    #[must_use]
    pub fn capabilities(&self) -> &[Box<dyn OpsCapability<F, State, P>>] {
        &self.caps
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.caps.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.caps.is_empty()
    }

    /// Evaluate every registered capability against `&F::Ctx<'a>` and `state`, passing any emitted
    /// [`ProposedAction`] to `record_fn` (which returns `true` if newly recorded, or `false` if
    /// deduplicated/skipped).
    ///
    /// Guarantees pure proposal evaluation, fail-closed [`CapabilityMode::ShadowOnly`] default,
    /// and deterministic registration-order results.
    pub fn run_shadow_pass<'a>(
        &self,
        state: &State,
        ctx: &F::Ctx<'a>,
        record_fn: impl FnMut(
            &dyn OpsCapability<F, State, P>,
            &ProposedAction<P>,
            CapabilityMode,
        ) -> bool,
    ) -> Vec<CapabilityEvalResult<P>> {
        let mut results = Vec::with_capacity(self.caps.len());
        self.run_shadow_pass_into(state, ctx, record_fn, &mut results);
        results
    }

    /// Zero-allocation (once `out` has capacity `>= self.len()`) variant of [`Self::run_shadow_pass`],
    /// reusing the caller's `out` buffer across tick loops.
    pub fn run_shadow_pass_into<'a>(
        &self,
        state: &State,
        ctx: &F::Ctx<'a>,
        mut record_fn: impl FnMut(
            &dyn OpsCapability<F, State, P>,
            &ProposedAction<P>,
            CapabilityMode,
        ) -> bool,
        out: &mut Vec<CapabilityEvalResult<P>>,
    ) {
        out.clear();
        if out.capacity() < self.caps.len() {
            out.reserve(self.caps.len() - out.capacity());
        }
        for cap in &self.caps {
            let armed = cap.is_armed(state);
            let mode = CapabilityMode::from_armed(armed);
            let proposed = cap.propose(ctx);
            let recorded = match &proposed {
                Some(action) => record_fn(cap.as_ref(), action, mode),
                None => false,
            };
            out.push(CapabilityEvalResult {
                capability_id: cap.id(),
                write_flag: cap.write_flag(),
                mode,
                armed,
                proposed,
                recorded,
            });
        }
    }

    /// Build [`CapabilityStatusView`]s for `/api/v1/capabilities` and `/rl/mind`.
    pub fn status_views(
        &self,
        state: &State,
        mut count_fn: impl FnMut(&'static str) -> usize,
    ) -> Vec<CapabilityStatusView> {
        self.status_views_with_telemetry(state, |id| CapabilityTelemetry {
            recent_proposals_count: count_fn(id),
            ..CapabilityTelemetry::default()
        })
    }

    /// Build [`CapabilityStatusView`]s enriched with closed-loop RL outcome telemetry
    /// (`outcome_count`, `mean_reward`, `last_proposed_ms`).
    pub fn status_views_with_telemetry(
        &self,
        state: &State,
        mut telemetry_fn: impl FnMut(&'static str) -> CapabilityTelemetry,
    ) -> Vec<CapabilityStatusView> {
        let mut views = Vec::with_capacity(self.caps.len());
        for cap in &self.caps {
            let armed = cap.is_armed(state);
            let t = telemetry_fn(cap.id());
            views.push(CapabilityStatusView {
                id: cap.id().to_string(),
                write_flag: cap.write_flag().to_string(),
                armed,
                mode: CapabilityMode::from_armed(armed),
                recent_proposals_count: t.recent_proposals_count,
                kind: cap.kind().to_string(),
                outcome_count: t.outcome_count,
                mean_reward: t.mean_reward,
                reward_lcb: t.reward_lcb,
                arm_ready: t.arm_ready,
                last_proposed_ms: t.last_proposed_ms,
            });
        }
        views
    }
}

impl<F: CtxFamily, State, P> CapabilityRegistry<F, State, P> {
    /// The project's one model, derived from every **model-backed** registered capability
    /// (`head().is_some()`), keyed by `OpsCapability::id()` (`v0.9.6`). Live status: armed →
    /// `Live`, otherwise `Shadow`.
    #[must_use]
    pub fn project_model(
        &self,
        model: crate::fleet::ModelId,
        state: &State,
    ) -> crate::fleet::ProjectModel {
        let caps = self
            .caps
            .iter()
            .filter(|c| c.head().is_some())
            .map(|c| {
                let mut spec = crate::fleet::CapabilitySpec::new(
                    c.id(),
                    c.metric().unwrap_or("lockbox"),
                    c.direction(),
                    if c.is_armed(state) {
                        crate::lineage::LiveStatus::Live
                    } else {
                        crate::lineage::LiveStatus::Shadow
                    },
                    c.anchor(),
                );
                spec.ceiling = c.ceiling();
                spec
            })
            .collect();
        let pm = crate::fleet::ProjectModel::new(model, caps);
        match self
            .caps
            .iter()
            .find(|c| c.head().is_some() && c.is_primary())
        {
            Some(p) => pm.with_primary(p.id()),
            None => pm,
        }
    }

    /// The project's capability manifest for Watt (`POST /v1/rl/manifest`, and attached by
    /// watt-client to every train job). Same primary rule as [`Self::project_model`]: the
    /// model-backed capability marked [`OpsCapability::is_primary`], else the first model-backed
    /// one.
    pub fn manifest(
        &self,
        model: &crate::fleet::ModelId,
        display_name: Option<&str>,
        state: &State,
    ) -> watt_train_schema::control::CapabilityManifest {
        use watt_train_schema::control as wire;
        let primary = self
            .caps
            .iter()
            .find(|c| c.head().is_some() && c.is_primary())
            .or_else(|| self.caps.iter().find(|c| c.head().is_some()))
            .map(|c| c.id());
        let capabilities = self
            .caps
            .iter()
            .map(|c| {
                let armed = c.is_armed(state);
                wire::CapabilityEntry {
                    id: c.id().to_string(),
                    kind: c.kind().to_string(),
                    write_flag: c.write_flag().to_string(),
                    head: c.head().map(str::to_string),
                    metric: c.metric().map(str::to_string),
                    direction: c.direction().into(),
                    anchor: c.anchor(),
                    ceiling: c.ceiling(),
                    primary: primary == Some(c.id()),
                    decided_by: c.decided_by().map(str::to_string),
                    mode: if armed {
                        wire::CapabilityMode::Armed
                    } else {
                        wire::CapabilityMode::Shadow
                    },
                    live_status: c.head().map(|_| {
                        if armed {
                            wire::LiveStatus::Live
                        } else {
                            wire::LiveStatus::Shadow
                        }
                    }),
                }
            })
            .collect();
        wire::CapabilityManifest {
            schema: wire::WIRE_SCHEMA_VERSION,
            project: model.project.clone(),
            model: model.name.clone(),
            display_name: display_name.map(str::to_string),
            sdk_version: env!("CARGO_PKG_VERSION").to_string(),
            capabilities,
            outcome: None,
        }
    }

    /// `CapabilityModeChanged` events for every capability whose armed state differs between
    /// `before` and `after` (post them when a write flag flips; empty when nothing changed).
    pub fn mode_changes(
        &self,
        model: &crate::fleet::ModelId,
        before: &State,
        after: &State,
        actor: Option<&str>,
    ) -> Vec<watt_train_schema::control::CapabilityModeChanged> {
        use watt_train_schema::control as wire;
        let mode = |armed: bool| {
            if armed {
                wire::CapabilityMode::Armed
            } else {
                wire::CapabilityMode::Shadow
            }
        };
        let live = |armed: bool| {
            if armed {
                wire::LiveStatus::Live
            } else {
                wire::LiveStatus::Shadow
            }
        };
        let ts_ms = crate::lineage::now_ms();
        self.caps
            .iter()
            .filter_map(|c| {
                let (was, now) = (c.is_armed(before), c.is_armed(after));
                (was != now).then(|| wire::CapabilityModeChanged {
                    schema: wire::WIRE_SCHEMA_VERSION,
                    ts_ms,
                    project: model.project.clone(),
                    model: model.name.clone(),
                    capability: c.id().to_string(),
                    write_flag: Some(c.write_flag().to_string()),
                    from_mode: Some(mode(was)),
                    to_mode: mode(now),
                    armed: now,
                    from_live_status: c.head().map(|_| live(was)),
                    to_live_status: c.head().map(|_| live(now)),
                    actor: actor.map(str::to_string),
                    reason: None,
                })
            })
            .collect()
    }

    /// Live-decision registry derived from the same capabilities (`v0.9.6`): an armed,
    /// model-backed capability is decided by the model head; every other capability is recorded
    /// with its [`OpsCapability::decided_by`] as a heuristic decider until its head goes live.
    #[must_use]
    pub fn live_decision_registry(
        &self,
        model: &crate::fleet::ModelId,
        state: &State,
    ) -> crate::decision::LiveDecisionRegistry {
        let mut reg = crate::decision::LiveDecisionRegistry::new(model.project.clone());
        for c in &self.caps {
            reg = if c.head().is_some() && c.is_armed(state) {
                reg.register_live_decision_model(c.id(), model, c.id())
            } else {
                reg.register_decision(
                    c.id(),
                    crate::decision::Decider::RuleParser {
                        description: c.decided_by().unwrap_or("unspecified").to_string(),
                    },
                )
            };
        }
        reg
    }

    /// Write the Grafana capability snapshot (`~/.area21/capabilities/SCHEMA.md`) atomically:
    /// one entry per registered capability, always seeded (`v0.9.6`).
    pub fn write_snapshot(
        &self,
        path: impl AsRef<std::path::Path>,
        header: &SnapshotHeader<'_>,
        state: &State,
        mut telemetry_fn: impl FnMut(&'static str) -> CapabilityTelemetry,
        mut scores_fn: impl FnMut(&'static str) -> CapabilityScores,
    ) -> std::io::Result<()> {
        let SnapshotHeader {
            project_display,
            model,
            generation,
        } = *header;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let num = |out: &mut String, v: Option<f64>| match v.filter(|x| x.is_finite()) {
            Some(x) => {
                let _ = write!(out, "{x}");
            }
            None => out.push_str("null"),
        };
        let mut out = String::with_capacity(256 + 512 * self.caps.len());
        out.push_str("{\"project\":\"");
        push_json_esc(&mut out, project_display);
        out.push_str("\",\"model\":\"");
        push_json_esc(&mut out, &model.name);
        let _ = write!(
            out,
            "\",\"generation\":{generation},\"updated_ms\":{now},\"capabilities\":["
        );
        for (i, c) in self.caps.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let armed = c.is_armed(state);
            let t = telemetry_fn(c.id());
            let sc = scores_fn(c.id());
            out.push_str("{\"id\":\"");
            push_json_esc(&mut out, c.id());
            out.push_str("\",\"kind\":\"");
            push_json_esc(&mut out, c.kind());
            out.push_str("\",\"write_flag\":\"");
            push_json_esc(&mut out, c.write_flag());
            let _ = write!(
                out,
                "\",\"mode\":\"{}\",\"armed\":{armed},\"head\":",
                if armed { "live" } else { "shadow" }
            );
            match c.head() {
                Some(h) => {
                    out.push('"');
                    push_json_esc(&mut out, h);
                    out.push('"');
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"decided_by\":\"");
            let decided = match (c.head(), armed, c.decided_by()) {
                (Some(_), true, _) => model.display(generation),
                (_, _, Some(d)) => d.to_string(),
                _ => "unspecified".to_string(),
            };
            push_json_esc(&mut out, &decided);
            out.push_str("\",\"metric\":");
            match c.metric() {
                Some(m) => {
                    out.push('"');
                    push_json_esc(&mut out, m);
                    out.push('"');
                }
                None => out.push_str("null"),
            }
            let _ = write!(
                out,
                ",\"direction\":\"{}\",\"lockbox_score\":",
                c.direction().as_str()
            );
            num(&mut out, sc.lockbox_score);
            out.push_str(",\"baseline\":");
            num(&mut out, sc.baseline);
            out.push_str(",\"live_path_baseline\":");
            num(&mut out, sc.live_path_baseline);
            let _ = write!(
                out,
                ",\"outcome_count\":{},\"mean_reward\":",
                t.outcome_count
            );
            num(&mut out, t.mean_reward.map(f64::from));
            out.push_str(",\"reward_lcb\":");
            num(&mut out, t.reward_lcb.map(f64::from));
            let _ = write!(out, ",\"arm_ready\":{}}}", t.arm_ready);
        }
        out.push_str("]}\n");
        crate::autoloop::atomic_write_bytes(path, out.as_bytes())
    }

    /// [`Self::write_snapshot`] with scores and generation read from the project ledger in
    /// `lineage_dir` (each capability's current incumbent, corrections applied, `v0.9.6`).
    pub fn write_snapshot_from_ledger(
        &self,
        path: impl AsRef<std::path::Path>,
        project_display: &str,
        model: &crate::fleet::ModelId,
        lineage_dir: &std::path::Path,
        state: &State,
        telemetry_fn: impl FnMut(&'static str) -> CapabilityTelemetry,
    ) -> std::io::Result<()> {
        let incumbents: Vec<(&'static str, crate::lineage::ExperimentRecord)> = self
            .caps
            .iter()
            .filter_map(|c| {
                crate::lineage::read_fleet_incumbent_from(
                    lineage_dir,
                    &model.project,
                    &model.name,
                    c.id(),
                )
                .map(|r| (c.id(), r))
            })
            .collect();
        let generation = incumbents
            .iter()
            .map(|(_, r)| r.generation)
            .max()
            .unwrap_or(0);
        let header = SnapshotHeader {
            project_display,
            model,
            generation,
        };
        self.write_snapshot(path, &header, state, telemetry_fn, |id| {
            incumbents.iter().find(|(i, _)| *i == id).map_or_else(
                CapabilityScores::default,
                |(_, r)| CapabilityScores {
                    lockbox_score: Some(r.score),
                    baseline: Some(r.baseline),
                    live_path_baseline: r.live_baseline,
                },
            )
        })
    }
}

fn push_json_esc(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

/// Per-capability live outcome stats for a [`watt_train_schema::control::LiveObservation`]
/// (rides on the next eval report or champion install; nothing is posted on a timer).
#[must_use]
pub fn outcome_pulses(
    views: &[CapabilityStatusView],
) -> Vec<watt_train_schema::control::CapabilityPulse> {
    use watt_train_schema::control as wire;
    let f = |v: Option<f32>| v.map(f64::from).filter(|x| x.is_finite());
    views
        .iter()
        .map(|v| wire::CapabilityPulse {
            id: v.id.clone(),
            mode: match v.mode {
                CapabilityMode::Armed => wire::CapabilityMode::Armed,
                CapabilityMode::ShadowOnly => wire::CapabilityMode::Shadow,
            },
            armed: v.armed,
            recent_proposals: v.recent_proposals_count as u64,
            outcome_count: v.outcome_count,
            mean_reward: f(v.mean_reward),
            reward_lcb: f(v.reward_lcb),
            arm_ready: v.arm_ready,
            last_proposed_ms: v.last_proposed_ms,
            last_proposal: None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[derive(Default)]
    struct FakeState {
        sms_armed: bool,
    }

    struct FakeCtx {
        order_id: u64,
        late_minutes: u32,
        policy_q: f32,
        decision_seq: u64,
    }

    /// Uses default `is_armed()` -> MUST stay fail-closed (`false` / `ShadowOnly`).
    struct FailClosedDefaultCap;

    impl OpsCapability<OwnedCtx<FakeCtx>, FakeState> for FailClosedDefaultCap {
        fn id(&self) -> &'static str {
            "triage_ticket"
        }

        fn write_flag(&self) -> &'static str {
            "ENABLE_TRIAGE_TICKET"
        }

        fn propose<'a>(&self, ctx: &FakeCtx) -> Option<ProposedAction<String>> {
            (ctx.late_minutes >= 15).then(|| {
                ProposedAction::new(
                    self.id(),
                    format!("triage:{}", ctx.order_id),
                    format!("Flag order #{} ({}m late)", ctx.order_id, ctx.late_minutes),
                    format!("{{\"order_id\":{}}}", ctx.order_id),
                )
                .with_decision_seq(ctx.decision_seq)
            })
        }
    }

    /// Policy-scored capability with structured numeric `ActionKnob`.
    struct LateOrderSmsCap;

    impl OpsCapability<OwnedCtx<FakeCtx>, FakeState> for LateOrderSmsCap {
        fn id(&self) -> &'static str {
            "late_order_sms"
        }

        fn write_flag(&self) -> &'static str {
            "ENABLE_LATE_ORDER_SMS"
        }

        fn kind(&self) -> &'static str {
            "comms"
        }

        fn is_armed(&self, state: &FakeState) -> bool {
            state.sms_armed
        }

        fn propose<'a>(&self, ctx: &FakeCtx) -> Option<ProposedAction<String>> {
            (ctx.late_minutes >= 20).then(|| {
                ProposedAction::new(
                    self.id(),
                    format!("sms:{}", ctx.order_id),
                    format!("Send apology SMS for order #{}", ctx.order_id),
                    format!("Order #{} is delayed {}m", ctx.order_id, ctx.late_minutes),
                )
                .with_policy_score(ctx.policy_q)
                .with_decision_seq(ctx.decision_seq)
                .with_knob("discount_pct", 10.0, "%")
            })
        }
    }

    #[test]
    fn fail_closed_default_dedupe_armed_flip_and_status_views_json() {
        let mut reg: CapabilityRegistry<OwnedCtx<FakeCtx>, FakeState> = CapabilityRegistry::new();
        assert!(reg.is_empty());
        reg.register(FailClosedDefaultCap);
        reg.register(LateOrderSmsCap);
        assert_eq!(reg.len(), 2);
        assert_eq!(
            reg.capabilities()[0].gate_name(),
            "capability:triage_ticket"
        );

        let mut state = FakeState::default();
        let ctx = FakeCtx {
            order_id: 42,
            late_minutes: 25,
            policy_q: 0.78,
            decision_seq: 1001,
        };
        let mut seen = BTreeSet::<String>::new();

        // Pass 1: both shadow-only, both proposed & newly recorded (recorded = true)
        let r1 = reg.run_shadow_pass(&state, &ctx, |_cap, act, mode| {
            assert_eq!(mode, CapabilityMode::ShadowOnly);
            seen.insert(act.dedupe_key.clone())
        });
        assert_eq!(r1.len(), 2);
        assert!(!r1[0].armed);
        assert_eq!(r1[0].mode, CapabilityMode::ShadowOnly);
        assert!(r1[0].proposed.is_some());
        assert!(r1[0].recorded);
        assert!(!r1[1].armed);
        assert!(r1[1].recorded);
        let sms_prop = r1[1].proposed.as_ref().unwrap();
        assert_eq!(sms_prop.policy_score, Some(0.78));
        assert_eq!(sms_prop.decision_seq, Some(1001));
        assert_eq!(sms_prop.knobs.len(), 1);
        assert_eq!(sms_prop.knobs[0].name, "discount_pct");

        // Pass 2: same ctx -> dedupe returns false -> recorded = false!
        let r2 = reg.run_shadow_pass(&state, &ctx, |_cap, act, _mode| {
            seen.insert(act.dedupe_key.clone())
        });
        assert!(r2[0].proposed.is_some());
        assert!(!r2[0].recorded);
        assert!(r2[1].proposed.is_some());
        assert!(!r2[1].recorded);

        // Pass 3: flip sms_armed = true -> FailClosedDefaultCap STILL ShadowOnly, LateOrderSmsCap Armed!
        state.sms_armed = true;
        let ctx2 = FakeCtx {
            order_id: 99,
            late_minutes: 18, // triggers triage (>=15) but NOT sms (<20)
            policy_q: 0.12,
            decision_seq: 1002,
        };
        let r3 = reg.run_shadow_pass(&state, &ctx2, |_cap, act, _mode| {
            seen.insert(act.dedupe_key.clone())
        });
        assert!(!r3[0].armed);
        assert_eq!(r3[0].mode, CapabilityMode::ShadowOnly);
        assert!(r3[0].recorded);
        assert!(r3[1].armed);
        assert_eq!(r3[1].mode, CapabilityMode::Armed);
        assert!(r3[1].proposed.is_none());
        assert!(!r3[1].recorded);

        // Status views with closed-loop RL telemetry & zero-dep JSON serialization
        let views = reg.status_views_with_telemetry(&state, |id| match id {
            "triage_ticket" => CapabilityTelemetry {
                recent_proposals_count: 2,
                outcome_count: 10,
                mean_reward: Some(0.45),
                reward_lcb: Some(0.22),
                arm_ready: false,
                last_proposed_ms: 1_760_000_000_000,
            },
            "late_order_sms" => CapabilityTelemetry {
                recent_proposals_count: 1,
                outcome_count: 0,
                mean_reward: None,
                reward_lcb: None,
                arm_ready: false,
                last_proposed_ms: 1_760_000_000_500,
            },
            _ => CapabilityTelemetry::default(),
        });
        assert_eq!(views.len(), 2);
        assert_eq!(views[0].mode, CapabilityMode::ShadowOnly);
        assert_eq!(views[0].outcome_count, 10);
        assert_eq!(views[0].mean_reward, Some(0.45));
        assert!(views[1].armed);
        assert_eq!(views[1].mode, CapabilityMode::Armed);
        assert_eq!(views[1].kind, "comms");

        let json = status_views_to_json(&views);
        assert!(json.starts_with('[') && json.ends_with(']'));
        assert!(json.contains("\"id\":\"triage_ticket\""));
        assert!(json.contains("\"mode\":\"shadow\""));
        assert!(json.contains("\"outcome_count\":10,\"mean_reward\":0.45"));
        assert!(json.contains("\"id\":\"late_order_sms\""));
        assert!(json.contains("\"armed\":true,\"mode\":\"armed\""));
        assert!(json.contains("\"kind\":\"comms\""));

        // ProposalOutcome round-trip sanity
        let outcome = ProposalOutcome {
            capability_id: "late_order_sms".to_string(),
            dedupe_key: "sms:42".to_string(),
            decision_seq: Some(1001),
            executed: false,
            reward: 1.5,
            resolved_at_ms: 1_760_000_060_000,
        };
        assert_eq!(outcome.decision_seq, Some(1001));
    }

    #[test]
    fn observation_frame_knob_spec_and_auto_arm_readiness_lcb() {
        // 1. Universal ObservationFrame + KnobSpec normalization / denormalization
        let specs = [
            KnobSpec::new("late_minutes", 0.0, 60.0, 0.0, "min"),
            KnobSpec::new("power_limit_w", 100.0, 400.0, 250.0, "W"),
            KnobSpec::new("missing_metric", 0.0, 10.0, 5.0, "x"),
        ];
        let frame = ObservationFrame::new("node-aspen-006", 1_760_000_000_000)
            .with_fact("late_minutes", 30.0, "min")
            .with_knob("power_limit_w", 400.0, "W");

        let mut obs = [0.0f32; 3];
        let written = frame.encode_into(&specs, &mut obs);
        assert_eq!(written, 3);
        assert!(obs[0].abs() < 1e-6); // 30 in [0, 60] -> 0.0
        assert!((obs[1] - 1.0).abs() < 1e-6); // 400 in [100, 400] -> +1.0
        assert!(obs[2].abs() < 1e-6); // default 5 in [0, 10] -> 0.0
        assert!((specs[1].denormalize(obs[1]) - 400.0).abs() < 1e-5);
        assert!((specs[1].denormalize(-1.0) - 100.0).abs() < 1e-5);

        let fjson = frame.to_json();
        assert!(fjson.contains("\"entity_id\":\"node-aspen-006\""));
        assert!(fjson.contains("\"name\":\"power_limit_w\",\"value\":400"));

        // 2. Data-driven Auto-Arm Readiness (Welford online mean/std + LCB)
        let cfg = ArmReadinessConfig {
            min_outcomes: 10,
            min_mean_reward: 0.1,
            min_lcb_reward: 0.05,
            z_score: 1.96,
        };
        let mut tracker = CapabilityOutcomeTracker::new();
        for _ in 0..5 {
            tracker.record(0.5);
        }
        let r_early = tracker.evaluate_readiness(&cfg);
        assert!(!r_early.ready);
        assert_eq!(r_early.reason, "insufficient_outcomes");

        // Noisy outcomes around +0.12 with high variance -> mean ok, LCB < 0.05 -> NOT ready
        let mut noisy = CapabilityOutcomeTracker::new();
        for i in 0..12 {
            noisy.record(if i % 2 == 0 { 1.12 } else { -0.88 });
        }
        let r_noisy = noisy.evaluate_readiness(&cfg);
        assert!(!r_noisy.ready);
        assert_eq!(r_noisy.reason, "lcb_below_threshold");
        assert!(r_noisy.reward_lcb.unwrap() < 0.05);

        // Consistent positive rewards -> READY!
        for _ in 0..5 {
            tracker.record(0.55);
        }
        let r_ready = tracker.evaluate_readiness(&cfg);
        assert!(r_ready.ready);
        assert_eq!(r_ready.reason, "ready");
        assert!(r_ready.reward_lcb.unwrap() > 0.45);

        let tel = tracker.to_telemetry(10, 1_760_000_000_000, &cfg);
        assert!(tel.arm_ready);
        assert_eq!(tel.outcome_count, 10);
    }

    #[test]
    fn borrowed_capability_registry_accepts_non_static_tape_context_zero_copy() {
        struct TapeContext<'a> {
            tag: &'a str,
            latencies: &'a [f32],
        }
        struct TapeCtxFamily;
        impl CtxFamily for TapeCtxFamily {
            type Ctx<'a> = TapeContext<'a>;
        }
        struct BorrowedAlertCap;
        impl OpsCapability<TapeCtxFamily, FakeState> for BorrowedAlertCap {
            fn id(&self) -> &'static str {
                "borrowed_spike_alert"
            }
            fn write_flag(&self) -> &'static str {
                "ENABLE_SPIKE_ALERT"
            }
            fn is_armed(&self, state: &FakeState) -> bool {
                state.sms_armed
            }
            fn propose<'a>(&self, ctx: &TapeContext<'a>) -> Option<ProposedAction<String>> {
                let peak = ctx.latencies.iter().copied().fold(0.0f32, f32::max);
                (peak > 100.0).then(|| {
                    ProposedAction::new(
                        self.id(),
                        format!("spike:{}", ctx.tag),
                        format!("Peak {:.1}ms on {}", peak, ctx.tag),
                        ctx.tag.to_string(),
                    )
                    .with_knob("peak_ms", peak, "ms")
                })
            }
        }

        // Registry is `'static` (can live in Arc<AppState>), while TapeContext borrows stack locals!
        fn assert_static<T: 'static + Send + Sync>(_: &T) {}
        let reg: CapabilityRegistry<TapeCtxFamily, FakeState> =
            CapabilityRegistry::new().with_capability(BorrowedAlertCap);
        assert_static(&reg);

        let state = FakeState { sms_armed: false };
        let mut out = Vec::with_capacity(2);
        {
            let local_tag = String::from("quote-42");
            let local_latencies = [12.0f32, 145.5, 30.0];
            let ctx = TapeContext {
                tag: &local_tag,
                latencies: &local_latencies,
            };
            reg.run_shadow_pass_into(
                &state,
                &ctx,
                |_cap, _act, mode| {
                    assert_eq!(mode, CapabilityMode::ShadowOnly);
                    true
                },
                &mut out,
            );
        }
        assert_eq!(out.len(), 1);
        assert!(out[0].recorded);
        assert_eq!(
            out[0].proposed.as_ref().unwrap().dedupe_key,
            "spike:quote-42"
        );
        assert_eq!(reg.status_views(&state, |_| 1).len(), 1);
    }

    #[test]
    fn knob_spec_ssot_and_schema_evolvable_entity_tokens_with_ledger() {
        let specs = [
            KnobSpec::new("discount_pct", 0.0, 25.0, 5.0, "%"),
            KnobSpec::new("followup_h", 1.0, 72.0, 24.0, "h"),
        ];
        // 1. KnobSpec -> OutputBound + clamp_knob + Wt02TrainConfig SSoT
        let bound = specs[0].to_output_bound();
        assert_eq!(bound.min, 0.0);
        assert_eq!(bound.max, 25.0);
        assert_eq!(bound.fallback, 5.0);

        let mut knob = ActionKnob::new("discount_pct", 99.0, "%");
        assert!(specs[0].clamp_knob(&mut knob));
        assert_eq!(knob.value, 25.0);

        let wt02 = KnobSpec::apply_to_wt02_config(&specs, crate::train::Wt02TrainConfig::default());
        assert_eq!(wt02.head_names.as_deref(), Some("discount_pct,followup_h"));
        assert_eq!(wt02.act_dim.as_deref(), Some("1,1"));
        assert_eq!(
            wt02.continuous_head,
            crate::train::ContinuousHeadSpec::Csv("1,1".to_string())
        );

        // 2. Schema-evolvable ObservationFrame -> entity tokens -> RuntimePolicy::score_entities
        let frame = ObservationFrame::new("job-99", 1_760_000_010_000)
            .with_fact("late_minutes", 30.0, "min")
            .with_fact("margin_usd", 450.0, "usd")
            .with_knob("discount_pct", 10.0, "%");
        let mut tokens = [0.0f32; 4 * 8];
        let n_tok = frame.encode_entity_tokens_into(4, 8, &mut tokens);
        assert_eq!(n_tok, 3);
        assert_eq!(tokens[6], 0.0); // fact
        assert_eq!(tokens[2 * 8 + 6], 1.0); // knob

        let st = crate::SetTransformer::new_deterministic(8, 16, 2, 32, 1, 2, 11).unwrap();
        let pol = crate::RuntimePolicy::QuantizedSetTransformer(st.quantize_q8());
        let mut state = pol.new_state(4);
        let mut scores = [0.0f32; 3 * 2];
        pol.score_entities(
            &tokens[..n_tok * 8],
            n_tok,
            &mut state,
            crate::ComputeBudget::looped(2),
            &mut scores,
        )
        .unwrap();
        assert!(scores.iter().all(|v| v.is_finite()));

        // 3. CapabilityOutcomeLedger unified rollup
        let mut ledger = CapabilityOutcomeLedger::new();
        ledger.record_proposal("triage_ticket", 1_760_000_000_000);
        for _ in 0..10 {
            ledger.record_outcome(&ProposalOutcome {
                capability_id: "triage_ticket".to_string(),
                dedupe_key: "k".to_string(),
                decision_seq: None,
                executed: false,
                reward: 0.6,
                resolved_at_ms: 1_760_000_005_000,
            });
        }
        let reg: CapabilityRegistry<OwnedCtx<FakeCtx>, FakeState> =
            CapabilityRegistry::new().with_capability(FailClosedDefaultCap);
        let views = ledger.status_views(
            &reg,
            &FakeState::default(),
            &ArmReadinessConfig {
                min_outcomes: 5,
                min_mean_reward: 0.1,
                min_lcb_reward: 0.1,
                z_score: 1.96,
            },
        );
        assert_eq!(views.len(), 1);
        assert!(views[0].arm_ready);
        assert_eq!(views[0].recent_proposals_count, 1);
        assert_eq!(views[0].outcome_count, 10);
    }
}
