//! The project surface (Bitter-Lesson pilot): a project declares only
//!
//! 1. its event streams ([`EventSource`]: each entity's events in time order),
//! 2. its capabilities ([`crate::capability::OpsCapability`]), each with an outcome
//!    ([`crate::capability::OpsCapability::label`]) and a lockbox metric, and
//! 3. a latency budget.
//!
//! Everything else (dataset and sealed lockbox, architecture and size, sweeps, eval,
//! promotion, champion install, runtime, reporting) is derived by the SDK, `watt-train` and
//! Watt (`watt_client::Project`).

use crate::capability::{CapabilityRegistry, CtxFamily, OpsCapability};
use crate::eval::EvalMetric;

/// One event of an entity's stream: what the tape records and what the model reads.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EventRecord {
    /// The recurrence unit (conversation, customer, account, ...).
    pub tenant_id: u32,
    /// Event type (indexes the event-token type embedding).
    pub stream_id: u16,
    pub ts_ms: i64,
    /// Encoded event features (`EventSource::obs_dim` wide).
    pub obs: Vec<f32>,
    /// Optional compact text embedding `(scale, q)`.
    pub emb: Option<(f32, Vec<i8>)>,
}

/// A project's event streams.
pub trait EventSource: Send + Sync {
    /// Width of [`EventRecord::obs`].
    fn obs_dim(&self) -> usize;
    /// Width of the text embedding (`0` = none).
    fn emb_dim(&self) -> usize {
        0
    }
    /// Hash of the feature encoding (changes when `obs` changes meaning).
    fn schema_hash(&self) -> u64;
    /// Visit every entity's events, each slice in time order.
    ///
    /// # Errors
    /// Storage failures; the build stops.
    fn for_each_entity(&self, visit: &mut dyn FnMut(&[EventRecord])) -> Result<(), String>;
}

/// One model head: the capability that owns it, its outcome and its lockbox metric.
pub struct HeadSpec<'a> {
    pub capability: &'static str,
    pub head: &'static str,
    pub metric: EvalMetric,
    pub primary: bool,
    labeler: &'a dyn Labeler,
}

impl HeadSpec<'_> {
    /// The outcome of event `i` of one entity's stream (`None` = undefined, masked).
    #[must_use]
    pub fn label(&self, events: &[EventRecord], i: usize) -> Option<f32> {
        self.labeler.label(events, i)
    }
}

impl std::fmt::Debug for HeadSpec<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeadSpec")
            .field("capability", &self.capability)
            .field("head", &self.head)
            .field("metric", &self.metric)
            .field("primary", &self.primary)
            .finish_non_exhaustive()
    }
}

/// Object-safe view of a capability's outcome.
pub trait Labeler: Send + Sync {
    fn label(&self, events: &[EventRecord], i: usize) -> Option<f32>;
}

struct CapLabeler<'a, F: CtxFamily, State, P>(&'a dyn OpsCapability<F, State, P>);

impl<F: CtxFamily, State, P> Labeler for CapLabeler<'_, F, State, P> {
    fn label(&self, events: &[EventRecord], i: usize) -> Option<f32> {
        self.0.label(events, i)
    }
}

/// Owns the per-head labelers so [`HeadSpec`]s can borrow them.
pub struct Heads<'a> {
    labelers: Vec<Box<dyn Labeler + 'a>>,
    meta: Vec<(&'static str, &'static str, EvalMetric, bool)>,
}

impl<'a> Heads<'a> {
    /// The model heads of `registry`, in registration order: one per distinct
    /// [`OpsCapability::head`] (the first capability naming a head owns it). The primary head
    /// is the capability marked primary, else the first model-backed one.
    ///
    /// # Errors
    /// A model-backed capability whose [`OpsCapability::metric`] is not an [`EvalMetric`].
    pub fn from_registry<F: CtxFamily, State: 'a, P: 'a>(
        registry: &'a CapabilityRegistry<F, State, P>,
    ) -> Result<Self, String> {
        let mut labelers: Vec<Box<dyn Labeler + 'a>> = Vec::new();
        let mut meta = Vec::new();
        let caps = registry.capabilities();
        let primary = caps
            .iter()
            .find(|c| c.head().is_some() && c.is_primary())
            .or_else(|| caps.iter().find(|c| c.head().is_some()))
            .map(|c| c.id());
        for c in caps {
            let Some(head) = c.head() else { continue };
            if meta.iter().any(|(_, h, _, _)| *h == head) {
                continue;
            }
            let name = c.metric().unwrap_or("roc_auc");
            let metric = EvalMetric::parse(name)
                .ok_or_else(|| format!("capability `{}`: unknown metric `{name}`", c.id()))?;
            meta.push((c.id(), head, metric, primary == Some(c.id())));
            labelers.push(Box::new(CapLabeler(c.as_ref())));
        }
        Ok(Self { labelers, meta })
    }

    #[must_use]
    pub fn specs(&self) -> Vec<HeadSpec<'_>> {
        self.meta
            .iter()
            .zip(&self.labelers)
            .map(|(&(capability, head, metric, primary), l)| HeadSpec {
                capability,
                head,
                metric,
                primary,
                labeler: l.as_ref(),
            })
            .collect()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.meta.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    /// Head names in label order.
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.meta.iter().map(|m| m.1).collect()
    }
}

/// The WT02 action value of a masked discrete label (`watt-train` ignores it).
pub const MASKED_ACTION: i32 = -1;

/// A binary outcome as a WT02 action: `1` when `>= 0.5`, `0` below, [`MASKED_ACTION`] when
/// undefined or non-finite.
#[inline]
#[must_use]
pub fn label_to_action(label: Option<f32>) -> i32 {
    match label {
        Some(y) if y.is_finite() => i32::from(y >= 0.5),
        _ => MASKED_ACTION,
    }
}
