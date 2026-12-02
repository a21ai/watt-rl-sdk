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
    pub fn with_knob(mut self, name: impl Into<String>, value: f32, unit: impl Into<String>) -> Self {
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

/// Fail-closed operational capability contract shared across all Watt RL verticals and
/// Mission Control.
///
/// Implementors MUST keep [`Self::propose`] pure (no external writes) and override
/// [`Self::is_armed`] only to read an explicit opt-in write flag from `State` (defaults to
/// `false` so unconfigured or unknown capabilities stay strictly in `ShadowOnly` mode).
pub trait OpsCapability<Ctx, State, P = String>: Send + Sync {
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

    /// Purely evaluate `ctx` and optionally emit a deduplicatable [`ProposedAction`].
    fn propose(&self, ctx: &Ctx) -> Option<ProposedAction<P>>;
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

/// Ordered registry of fail-closed [`OpsCapability`] implementations.
pub struct CapabilityRegistry<Ctx, State, P = String> {
    caps: Vec<Box<dyn OpsCapability<Ctx, State, P>>>,
}

impl<Ctx, State, P> Default for CapabilityRegistry<Ctx, State, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Ctx, State, P> CapabilityRegistry<Ctx, State, P> {
    #[must_use]
    pub fn new() -> Self {
        Self { caps: Vec::new() }
    }

    /// Register one capability into the registry.
    pub fn register<C>(&mut self, cap: C)
    where
        C: OpsCapability<Ctx, State, P> + 'static,
    {
        self.caps.push(Box::new(cap));
    }

    /// Builder-style registration helper.
    #[must_use]
    pub fn with_capability<C>(mut self, cap: C) -> Self
    where
        C: OpsCapability<Ctx, State, P> + 'static,
    {
        self.register(cap);
        self
    }

    /// Borrow all registered capabilities in registration order.
    #[inline]
    #[must_use]
    pub fn capabilities(&self) -> &[Box<dyn OpsCapability<Ctx, State, P>>] {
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

    /// Evaluate every registered capability against `ctx` and `state`, passing any emitted
    /// [`ProposedAction`] to `record_fn` (which returns `true` if newly recorded, or `false` if
    /// deduplicated/skipped).
    ///
    /// Guarantees pure proposal evaluation, fail-closed [`CapabilityMode::ShadowOnly`] default,
    /// and deterministic registration-order results.
    pub fn run_shadow_pass(
        &self,
        state: &State,
        ctx: &Ctx,
        record_fn: impl FnMut(
            &dyn OpsCapability<Ctx, State, P>,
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
    pub fn run_shadow_pass_into(
        &self,
        state: &State,
        ctx: &Ctx,
        mut record_fn: impl FnMut(
            &dyn OpsCapability<Ctx, State, P>,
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

/// Lifetime-parameterized context family (GAT) enabling zero-copy borrowed contexts (such as
/// `TapeContext<'a>`) inside a `'static`, `Send + Sync` [`BorrowedCapabilityRegistry`].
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

/// Zero-copy borrowed-context counterpart to [`OpsCapability`].
///
/// Identical fail-closed semantics (`is_armed() == false` by default), but [`Self::propose`]
/// accepts a short-lived `&F::Ctx<'a>` on every call while the capability and its
/// [`BorrowedCapabilityRegistry`] remain `'static` and storable in `Arc<AppState>` with zero
/// context cloning on hot tape passes.
pub trait BorrowedOpsCapability<F: CtxFamily, State, P = String>: Send + Sync {
    /// Stable machine identifier (e.g. `"quote_followup"`, `"late_order_sms"`).
    fn id(&self) -> &'static str;

    /// Environment / config write flag that arms this capability.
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

    /// Canonical kill-switch / gate name (`"capability:<id>"`).
    fn gate_name(&self) -> String {
        format!("capability:{}", self.id())
    }

    /// Purely evaluate a borrowed `ctx` (`&F::Ctx<'a>`) without owning or cloning tape slices.
    fn propose<'a>(&self, ctx: &F::Ctx<'a>) -> Option<ProposedAction<P>>;
}

/// `'static`, `Send + Sync` ordered registry for zero-copy [`BorrowedOpsCapability`]
/// implementations parameterized by a [`CtxFamily`].
pub struct BorrowedCapabilityRegistry<F: CtxFamily, State, P = String> {
    caps: Vec<Box<dyn BorrowedOpsCapability<F, State, P>>>,
}

impl<F: CtxFamily, State, P> Default for BorrowedCapabilityRegistry<F, State, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: CtxFamily, State, P> BorrowedCapabilityRegistry<F, State, P> {
    #[must_use]
    pub fn new() -> Self {
        Self { caps: Vec::new() }
    }

    pub fn register<C>(&mut self, cap: C)
    where
        C: BorrowedOpsCapability<F, State, P> + 'static,
    {
        self.caps.push(Box::new(cap));
    }

    #[must_use]
    pub fn with_capability<C>(mut self, cap: C) -> Self
    where
        C: BorrowedOpsCapability<F, State, P> + 'static,
    {
        self.register(cap);
        self
    }

    #[inline]
    #[must_use]
    pub fn capabilities(&self) -> &[Box<dyn BorrowedOpsCapability<F, State, P>>] {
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

    /// Evaluate every registered capability against a short-lived borrowed `&F::Ctx<'a>`.
    pub fn run_shadow_pass<'a>(
        &self,
        state: &State,
        ctx: &F::Ctx<'a>,
        record_fn: impl FnMut(
            &dyn BorrowedOpsCapability<F, State, P>,
            &ProposedAction<P>,
            CapabilityMode,
        ) -> bool,
    ) -> Vec<CapabilityEvalResult<P>> {
        let mut results = Vec::with_capacity(self.caps.len());
        self.run_shadow_pass_into(state, ctx, record_fn, &mut results);
        results
    }

    /// Zero-allocation (once `out` has capacity `>= self.len()`) borrowed-context shadow pass.
    pub fn run_shadow_pass_into<'a>(
        &self,
        state: &State,
        ctx: &F::Ctx<'a>,
        mut record_fn: impl FnMut(
            &dyn BorrowedOpsCapability<F, State, P>,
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

    impl OpsCapability<FakeCtx, FakeState> for FailClosedDefaultCap {
        fn id(&self) -> &'static str {
            "triage_ticket"
        }

        fn write_flag(&self) -> &'static str {
            "ENABLE_TRIAGE_TICKET"
        }

        fn propose(&self, ctx: &FakeCtx) -> Option<ProposedAction<String>> {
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

    impl OpsCapability<FakeCtx, FakeState> for LateOrderSmsCap {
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

        fn propose(&self, ctx: &FakeCtx) -> Option<ProposedAction<String>> {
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
        let mut reg: CapabilityRegistry<FakeCtx, FakeState> = CapabilityRegistry::new();
        assert!(reg.is_empty());
        reg.register(FailClosedDefaultCap);
        reg.register(LateOrderSmsCap);
        assert_eq!(reg.len(), 2);
        assert_eq!(reg.capabilities()[0].gate_name(), "capability:triage_ticket");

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
        impl BorrowedOpsCapability<TapeCtxFamily, FakeState> for BorrowedAlertCap {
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
        let reg: BorrowedCapabilityRegistry<TapeCtxFamily, FakeState> =
            BorrowedCapabilityRegistry::new().with_capability(BorrowedAlertCap);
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
            reg.run_shadow_pass_into(&state, &ctx, |_cap, _act, mode| {
                assert_eq!(mode, CapabilityMode::ShadowOnly);
                true
            }, &mut out);
        }
        assert_eq!(out.len(), 1);
        assert!(out[0].recorded);
        assert_eq!(out[0].proposed.as_ref().unwrap().dedupe_key, "spike:quote-42");
        assert_eq!(reg.status_views(&state, |_| 1).len(), 1);
    }
}
