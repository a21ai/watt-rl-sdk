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
        let _ = write!(out, ",\"last_proposed_ms\":{}}}", self.last_proposed_ms);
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
        mut record_fn: impl FnMut(
            &dyn OpsCapability<Ctx, State, P>,
            &ProposedAction<P>,
            CapabilityMode,
        ) -> bool,
    ) -> Vec<CapabilityEvalResult<P>> {
        let mut results = Vec::with_capacity(self.caps.len());
        for cap in &self.caps {
            let armed = cap.is_armed(state);
            let mode = CapabilityMode::from_armed(armed);
            let proposed = cap.propose(ctx);
            let recorded = match &proposed {
                Some(action) => record_fn(cap.as_ref(), action, mode),
                None => false,
            };
            results.push(CapabilityEvalResult {
                capability_id: cap.id(),
                write_flag: cap.write_flag(),
                mode,
                armed,
                proposed,
                recorded,
            });
        }
        results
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
                last_proposed_ms: 1_760_000_000_000,
            },
            "late_order_sms" => CapabilityTelemetry {
                recent_proposals_count: 1,
                outcome_count: 0,
                mean_reward: None,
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
}
