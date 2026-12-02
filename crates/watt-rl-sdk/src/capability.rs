//! Fail-Closed Autonomous Ops Capability Framework (`v0.8.5`, `0` external deps, `#![forbid(unsafe_code)]`).
//!
//! Generalizes the ASG Glass + Shreddy's Tacos fail-closed `OpsCapability` pattern so every
//! vertical exposes autonomous operational actions (comms, dispatch, pricing, inventory, triage)
//! through one uniform, audit-logged, shadow-first contract:
//! - Every capability defaults to **`ShadowOnly`** (`is_armed() == false`, fail-closed).
//! - Proposals are pure (`propose(&self, ctx) -> Option<ProposedAction<P>>`) with deterministic
//!   `dedupe_key`s so repeated shadow passes remain idempotent.
//! - [`CapabilityRegistry::status_views`] renders directly to `/api/v1/capabilities` and `/rl/mind`
//!   with zero-dep JSON serialization (and optional `serde`).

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

/// Pure, idempotent action proposal emitted by an [`OpsCapability`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ProposedAction<P = String> {
    pub capability_id: &'static str,
    pub dedupe_key: String,
    pub summary: String,
    pub payload: P,
}

/// Fail-closed operational capability contract shared across all Watt RL verticals.
///
/// Implementors MUST keep [`Self::propose`] pure (no external writes) and override
/// [`Self::is_armed`] only to read an explicit opt-in write flag from `State` (defaults to
/// `false` so unconfigured or unknown capabilities stay strictly in `ShadowOnly` mode).
pub trait OpsCapability<Ctx, State, P = String>: Send + Sync {
    /// Stable machine identifier (e.g. `"late_order_sms"`, `"quote_followup"`).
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
#[derive(Debug, Clone, PartialEq, Eq)]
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

/// Serializable status snapshot for `/api/v1/capabilities` and `/rl/mind`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CapabilityStatusView {
    pub id: String,
    pub write_flag: String,
    pub armed: bool,
    pub mode: CapabilityMode,
    pub recent_proposals_count: usize,
    pub kind: String,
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
        out.push_str("\"}");
    }

    /// Zero-dependency JSON serialization of this status view.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(160);
        self.push_json(&mut out);
        out
    }
}

/// Zero-dependency JSON array serializer for a slice of [`CapabilityStatusView`]s
/// (ready for `/api/v1/capabilities` or embedding in `/rl/mind`).
#[must_use]
pub fn status_views_to_json(views: &[CapabilityStatusView]) -> String {
    let mut out = String::with_capacity(views.len() * 160 + 2);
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
        mut record_fn: impl FnMut(&dyn OpsCapability<Ctx, State, P>, &ProposedAction<P>, CapabilityMode) -> bool,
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
        let mut views = Vec::with_capacity(self.caps.len());
        for cap in &self.caps {
            let armed = cap.is_armed(state);
            views.push(CapabilityStatusView {
                id: cap.id().to_string(),
                write_flag: cap.write_flag().to_string(),
                armed,
                mode: CapabilityMode::from_armed(armed),
                recent_proposals_count: count_fn(cap.id()),
                kind: cap.kind().to_string(),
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
            (ctx.late_minutes >= 15).then(|| ProposedAction {
                capability_id: self.id(),
                dedupe_key: format!("triage:{}", ctx.order_id),
                summary: format!("Flag order #{} ({}m late)", ctx.order_id, ctx.late_minutes),
                payload: format!("{{\"order_id\":{}}}", ctx.order_id),
            })
        }
    }

    /// Explicitly checks `state.sms_armed`.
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
            (ctx.late_minutes >= 20).then(|| ProposedAction {
                capability_id: self.id(),
                dedupe_key: format!("sms:{}", ctx.order_id),
                summary: format!("Send apology SMS for order #{}", ctx.order_id),
                payload: format!("Order #{} is delayed {}m", ctx.order_id, ctx.late_minutes),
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

        // Status views & zero-dep JSON serialization
        let views = reg.status_views(&state, |id| match id {
            "triage_ticket" => 2,
            "late_order_sms" => 1,
            _ => 0,
        });
        assert_eq!(views.len(), 2);
        assert_eq!(views[0].mode, CapabilityMode::ShadowOnly);
        assert_eq!(views[0].kind, "ops");
        assert_eq!(views[0].recent_proposals_count, 2);
        assert!(views[1].armed);
        assert_eq!(views[1].mode, CapabilityMode::Armed);
        assert_eq!(views[1].kind, "comms");
        assert_eq!(views[1].recent_proposals_count, 1);

        let json = status_views_to_json(&views);
        assert!(json.starts_with('[') && json.ends_with(']'));
        assert!(json.contains("\"id\":\"triage_ticket\""));
        assert!(json.contains("\"mode\":\"shadow\""));
        assert!(json.contains("\"id\":\"late_order_sms\""));
        assert!(json.contains("\"armed\":true,\"mode\":\"armed\""));
        assert!(json.contains("\"kind\":\"comms\""));
    }
}
