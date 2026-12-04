//! Live decision registry, typed hard invariants, and decider audits (`v0.9.6`).
//!
//! Fleet rule (Harrison, 2026-12-04): **zero heuristics in decision paths**. A live decision is
//! made by a ledgered model; hard invariants (kill switch, dedupe, fact joins such as "already
//! booked", compliance, rate limits) may veto it. Phrase lists, rule parsers acting as deciders,
//! hand-tuned blends, and side models are not allowed, and the registry makes them visible.
//!
//! - [`HardInvariant`] / [`InvariantSet`]: typed veto primitives, distinguishable in audits.
//! - [`LiveDecisionRegistry`]: every live decision a project makes and who decides it.
//! - [`LiveDecisionRegistry::audit`]: flags live models missing from the project ledger and
//!   any heuristic decider.

use std::path::Path;

use crate::fleet::ModelId;

/// Kind of hard invariant (allowed in decision paths, `v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvariantKind {
    /// Global or per-feature off switch.
    KillSwitch,
    /// Do not act twice on the same thing.
    Dedupe,
    /// A fact lookup (e.g. "already booked", "payment confirmed", ownership).
    FactJoin,
    /// Legal / platform / safety compliance (e.g. members-only, banned lists).
    Compliance,
    /// Budget, cooldown, or rate limit.
    RateLimit,
    /// Schema / range validation of inputs or outputs.
    Validation,
}

impl InvariantKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KillSwitch => "kill_switch",
            Self::Dedupe => "dedupe",
            Self::FactJoin => "fact_join",
            Self::Compliance => "compliance",
            Self::RateLimit => "rate_limit",
            Self::Validation => "validation",
        }
    }
}

/// A hard invariant over a decision context `C`: it can only **veto**, never choose.
pub trait HardInvariant<C: ?Sized> {
    /// Stable name for audits (e.g. `"already_booked"`).
    fn name(&self) -> &str;
    fn kind(&self) -> InvariantKind;
    /// `true` if the decision may proceed.
    fn allows(&self, ctx: &C) -> bool;
}

/// `(name, kind, predicate)` tuples are invariants.
impl<C: ?Sized, F> HardInvariant<C> for (&str, InvariantKind, F)
where
    F: Fn(&C) -> bool,
{
    fn name(&self) -> &str {
        self.0
    }
    fn kind(&self) -> InvariantKind {
        self.1
    }
    fn allows(&self, ctx: &C) -> bool {
        (self.2)(ctx)
    }
}

/// The first invariant that vetoed a decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvariantVeto {
    pub name: String,
    pub kind: InvariantKind,
}

/// Ordered set of hard invariants evaluated before a model's decision is acted on.
pub struct InvariantSet<'a, C: ?Sized> {
    invariants: Vec<&'a dyn HardInvariant<C>>,
}

impl<'a, C: ?Sized> Default for InvariantSet<'a, C> {
    fn default() -> Self {
        Self {
            invariants: Vec::new(),
        }
    }
}

impl<'a, C: ?Sized> InvariantSet<'a, C> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with(mut self, inv: &'a dyn HardInvariant<C>) -> Self {
        self.invariants.push(inv);
        self
    }

    /// `Ok(())` if every invariant allows `ctx`, else the first veto (`0` allocations on the
    /// allow path).
    pub fn check(&self, ctx: &C) -> Result<(), InvariantVeto> {
        for inv in &self.invariants {
            if !inv.allows(ctx) {
                return Err(InvariantVeto {
                    name: inv.name().to_string(),
                    kind: inv.kind(),
                });
            }
        }
        Ok(())
    }

    /// `(name, kind)` of every invariant, for the registry and audits.
    #[must_use]
    pub fn describe(&self) -> Vec<(String, InvariantKind)> {
        self.invariants
            .iter()
            .map(|i| (i.name().to_string(), i.kind()))
            .collect()
    }
}

/// Who decides a live decision today.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decider {
    /// A head/task of the project's ledgered model. Allowed.
    Model { model: ModelId, capability: String },
    /// A rule parser used as the decider. **Not allowed.**
    RuleParser { description: String },
    /// A phrase/keyword list used as the decider. **Not allowed.**
    PhraseList { description: String },
    /// A hand-weighted blend of scores/constants. **Not allowed.**
    HandTunedBlend { description: String },
    /// A model outside the project's single model and ledger. **Not allowed.**
    SideModel { description: String },
}

impl Decider {
    #[must_use]
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::Model { .. } => "model",
            Self::RuleParser { .. } => "rule_parser",
            Self::PhraseList { .. } => "phrase_list",
            Self::HandTunedBlend { .. } => "hand_tuned_blend",
            Self::SideModel { .. } => "side_model",
        }
    }

    /// `true` for every decider other than a ledgered model.
    #[must_use]
    pub const fn is_heuristic(&self) -> bool {
        !matches!(self, Self::Model { .. })
    }
}

/// One live decision a project makes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveDecision {
    /// What is decided (e.g. `"measure_alert_sms"`).
    pub decision: String,
    pub decider: Decider,
    /// Invariants that may veto it (`(name, kind)`).
    pub invariants: Vec<(String, InvariantKind)>,
}

/// Registry of every live decision a project makes (`v0.9.6`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveDecisionRegistry {
    pub project: String,
    pub decisions: Vec<LiveDecision>,
}

/// Result of [`LiveDecisionRegistry::audit`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegistryAudit {
    /// `(decision, model, capability)` for live model deciders with no promoted ledger record.
    pub missing_from_ledger: Vec<(String, String, String)>,
    /// `(decision, decider kind, description)` for heuristic deciders.
    pub heuristic_deciders: Vec<(String, &'static str, String)>,
}

impl RegistryAudit {
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.missing_from_ledger.is_empty() && self.heuristic_deciders.is_empty()
    }
}

impl LiveDecisionRegistry {
    #[must_use]
    pub fn new(project: impl Into<String>) -> Self {
        Self {
            project: project.into(),
            decisions: Vec::new(),
        }
    }

    /// Register a live decision made by `model`'s `capability` head.
    #[must_use]
    pub fn register_live_decision_model(
        mut self,
        decision: impl Into<String>,
        model: &ModelId,
        capability: impl Into<String>,
    ) -> Self {
        self.decisions.push(LiveDecision {
            decision: decision.into(),
            decider: Decider::Model {
                model: model.clone(),
                capability: capability.into(),
            },
            invariants: Vec::new(),
        });
        self
    }

    /// Register a live decision with an explicit (possibly heuristic) decider, so audits can
    /// flag it until it is replaced by a model head.
    #[must_use]
    pub fn register_decision(mut self, decision: impl Into<String>, decider: Decider) -> Self {
        self.decisions.push(LiveDecision {
            decision: decision.into(),
            decider,
            invariants: Vec::new(),
        });
        self
    }

    /// Attach the invariants that guard the most recently registered decision.
    #[must_use]
    pub fn guarded_by(mut self, invariants: Vec<(String, InvariantKind)>) -> Self {
        if let Some(last) = self.decisions.last_mut() {
            last.invariants = invariants;
        }
        self
    }

    /// Check every live decision against the project ledger in `lineage_dir`.
    #[must_use]
    pub fn audit(&self, lineage_dir: &Path) -> RegistryAudit {
        let mut out = RegistryAudit::default();
        for d in &self.decisions {
            match &d.decider {
                Decider::Model { model, capability } => {
                    if crate::lineage::read_fleet_incumbent_from(
                        lineage_dir,
                        &model.project,
                        &model.name,
                        capability,
                    )
                    .is_none()
                    {
                        out.missing_from_ledger.push((
                            d.decision.clone(),
                            model.name.clone(),
                            capability.clone(),
                        ));
                    }
                }
                Decider::RuleParser { description }
                | Decider::PhraseList { description }
                | Decider::HandTunedBlend { description }
                | Decider::SideModel { description } => {
                    out.heuristic_deciders.push((
                        d.decision.clone(),
                        d.decider.kind_str(),
                        description.clone(),
                    ));
                }
            }
        }
        out
    }
}
