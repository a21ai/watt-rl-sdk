//! Fail-closed ops capabilities: an [`OpsCapability`] has an `id`, a `write_flag` that arms
//! it, and a pure `propose`; a [`CapabilityRegistry`] runs every capability in shadow mode
//! ([`CapabilityRegistry::run_shadow_pass`]). Heads, metrics and evaluation are derived from
//! the project's outcomes by Watt, not declared here.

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
    /// rank score). `None` for pure heuristic proposals.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub policy_score: Option<f32>,
    /// Optional decision sequence ID linking this proposal to
    /// the `WT02` decision record for closed-loop reward joining.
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
    }
}
