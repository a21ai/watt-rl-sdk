//! `Project`: the whole project-side training integration.
//!
//! ```ignore
//! Project::new("acme-glass", "Glassy")
//!     .events(&rows)
//!     .outcome("measure_alert", occurs(Kind::JobBooked).within(days(7)).at(Kind::Inbound))
//!     .latency_ms(5)
//!     .sync()?;
//! ```
//!
//! `sync` builds the [`ProjectSpec`] from the event type's derived schema and the declared
//! outcomes/acts/ranks, stores it in R2 (content-addressed) and posts it to Watt, then builds
//! and publishes the label-free tape ([`BuiltTape`]) and posts its `DatasetEvent` with the spec
//! version. Watt does everything else. There are no hyperparameters here.
//!
//! Environment: `WATT_BASE_URL` + `WATT_API_KEY`, `WATT_R2_*` (content store), optional
//! `WATT_HOME` (default `~/.area21/watt`).

use std::fmt;
use std::path::Path;

use watt_rl_sdk::event::{schema_of, Category, DynEvent, Event, FilterValue};
use watt_rl_sdk::schema::spec::{
    ActDef, FactorDef, OutcomeDef, ProjectSpec, RankDef, RowFormat, Scope, SimulatorDef,
};
use watt_rl_sdk::wire::{ArtifactKind, DatasetEvent};

use crate::auth::{watt_home, WattConfig};
use crate::control_client::WattControlClient;
use crate::dataset::R2Config;
use crate::r2_store::ContentStore;
use crate::tape_builder::BuiltTape;

/// A project: events + outcomes/acts/ranks + latency budget.
pub struct Project<'a, E = DynEvent> {
    project: String,
    model: String,
    events: Vec<&'a E>,
    global: Vec<&'a E>,
    outcomes: Vec<OutcomeDef>,
    acts: Vec<ActDef>,
    ranks: Vec<RankDef>,
    simulator: Option<SimulatorDef>,
    latency_us: Option<u32>,
    /// `.rows(..)`: entity keys of the raw row format (`None` = no generic row format).
    row_entities: Option<Vec<String>>,
    explore_eps: Option<f64>,
    /// `.text(n, model)`: the declared `#[watt(text)]` embedding width and model (`None` =
    /// the width from the rows, no model).
    text: Option<(usize, String)>,
    /// [`Project::from_spec`]: the spec as stored, used instead of the event type's schema.
    stored: Option<ProjectSpec>,
}

/// A declared outcome query (the text `watt-train` parses), its quantile levels, its live
/// path's prediction field, and its stream scope.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Outcome {
    pub query: String,
    pub quantiles: Vec<f64>,
    /// See `OutcomeDef::live`.
    pub live: Option<String>,
    /// See `OutcomeDef::scope` (`None` = the entity's own stream).
    pub scope: Option<Scope>,
}

impl From<&str> for Outcome {
    fn from(q: &str) -> Self {
        q.to_string().into()
    }
}

impl From<String> for Outcome {
    fn from(query: String) -> Self {
        Self {
            query,
            ..Self::default()
        }
    }
}

impl Outcome {
    #[must_use]
    pub const fn new(query: String) -> Self {
        Self {
            query,
            quantiles: Vec::new(),
            live: None,
            scope: None,
        }
    }

    fn push(mut self, s: &str) -> Self {
        self.query.push_str(s);
        self
    }

    /// Number outcomes: predict these calibrated quantile levels (each in `(0, 1)`, strictly
    /// increasing), e.g. `.quantiles(&[0.1, 0.5, 0.9])`. Checked at spec time.
    #[must_use]
    pub fn quantiles(mut self, levels: &[f64]) -> Self {
        self.quantiles = levels.to_vec();
        self
    }

    /// The live decision path's prediction of this outcome is the number `field` of each
    /// scored event (e.g. a heuristic's probability): `watt-train` scores it on the lockbox
    /// rows the candidate is scored on, and promotion needs a strict beat over it.
    #[must_use]
    pub fn live(mut self, field: &str) -> Self {
        self.live = Some(field.to_string());
        self
    }

    /// The stream the query reads after the decision: [`Scope::Entity`] (the default, the
    /// entity's own later events), [`Scope::Group`] or [`Scope::Global`].
    #[must_use]
    pub fn scope(mut self, scope: Scope) -> Self {
        self.scope = (scope != Scope::Entity).then_some(scope);
        self
    }

    /// `.scope(Scope::Global)`: the query reads the project-wide global stream
    /// (`Project::global`).
    #[must_use]
    pub fn global(self) -> Self {
        self.scope(Scope::Global)
    }

    /// `.scope(Scope::Group)`: the query reads later events of any entity sharing the
    /// decision's `#[watt(group)]` id (no group id -> no label).
    #[must_use]
    pub fn group(self) -> Self {
        self.scope(Scope::Group)
    }

    #[must_use]
    pub fn within(self, d: i64) -> Self {
        self.push(&format!(".within({d}ms)"))
    }

    /// Same as [`Self::within`] (reads better after an aggregate).
    #[must_use]
    pub fn over(self, d: i64) -> Self {
        self.within(d)
    }

    #[must_use]
    pub fn between(self, offset: i64, d: i64) -> Self {
        self.push(&format!(".between({offset}ms,{d}ms)"))
    }

    #[must_use]
    pub fn until<K: Category>(self, k: K) -> Self {
        self.push(&format!(".until({})", k.query_text()))
    }

    /// The outcome is 0 when an event of kind `k` occurs in the window (a veto, e.g. a decline).
    #[must_use]
    pub fn unless<K: Category>(self, k: K) -> Self {
        self.push(&format!(".unless({})", k.query_text()))
    }

    /// `value` outcomes: aggregate only events of kind `k`.
    #[must_use]
    pub fn on<K: Category>(self, k: K) -> Self {
        self.push(&format!(".on({})", k.query_text()))
    }

    /// `value` outcomes: only events whose category / bool `field` is `v`.
    #[must_use]
    pub fn where_(self, field: &str, v: impl FilterValue) -> Self {
        self.push(&format!(".where({field}=={})", v.query_text()))
    }

    /// `value` outcomes: only events whose number `field` is above `v`.
    #[must_use]
    pub fn where_gt(self, field: &str, v: f64) -> Self {
        self.push(&format!(".where({field}>{v})"))
    }

    /// `value` outcomes: only events whose number `field` is below `v`.
    #[must_use]
    pub fn where_lt(self, field: &str, v: f64) -> Self {
        self.push(&format!(".where({field}<{v})"))
    }

    /// How many (a number outcome).
    #[must_use]
    pub fn count(self) -> Self {
        self.push(".count()")
    }

    /// Only events of kind `k` are decision points (get this label).
    #[must_use]
    pub fn at<K: Category>(self, k: K) -> Self {
        self.push(&format!(".at({})", k.query_text()))
    }

    #[must_use]
    pub fn sum(self) -> Self {
        self.push(".sum()")
    }

    #[must_use]
    pub fn mean(self) -> Self {
        self.push(".mean()")
    }

    #[must_use]
    pub fn max(self) -> Self {
        self.push(".max()")
    }

    #[must_use]
    pub fn min(self) -> Self {
        self.push(".min()")
    }

    #[must_use]
    pub fn last(self) -> Self {
        self.push(".last()")
    }
}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.query)
    }
}

/// One factor of a factored act: `field` (a category) holds the choice, one of `choices`.
/// Chain [`FactorPropensity::propensity`] to name the number field holding the logging
/// policy's probability of this factor's choice (per-factor IPS needs it).
#[must_use]
pub fn factor<C: Category>(field: &str, choices: &[C]) -> FactorDef {
    FactorDef {
        field: field.to_string(),
        choices: choices.iter().map(|c| variant(*c).to_string()).collect(),
        propensity: None,
    }
}

/// [`FactorDef::propensity`] as a builder on [`factor`].
pub trait FactorPropensity {
    /// The number field on the decision event holding the logging policy's probability of
    /// this factor's choice taken.
    #[must_use]
    fn propensity(self, field: &str) -> Self;
}

impl FactorPropensity for FactorDef {
    fn propensity(mut self, field: &str) -> Self {
        self.propensity = Some(field.to_string());
        self
    }
}

/// Typed builder for a discrete or factored action head (passed to [`Project::act`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Act {
    def: ActDef,
}

impl Act {
    /// Discrete action: at events of `decision`, `field` holds the choice taken (one of
    /// `choices`); `reward` is a query evaluated at the decision.
    #[must_use]
    pub fn new<K: Category, C: Category>(
        decision: K,
        field: &str,
        choices: &[C],
        reward: impl ToString,
    ) -> Self {
        Self {
            def: ActDef {
                kind: variant(decision).to_string(),
                field: field.to_string(),
                choices: choices.iter().map(|c| variant(*c).to_string()).collect(),
                reward: reward.to_string(),
                ..ActDef::default()
            },
        }
    }

    /// Factored (multi-discrete) action: one choice per [`factor`], taken jointly at
    /// events of `decision`; `reward` is a query evaluated at the decision.
    #[must_use]
    pub fn factored<K: Category>(
        decision: K,
        factors: &[FactorDef],
        reward: impl ToString,
    ) -> Self {
        Self {
            def: ActDef {
                kind: variant(decision).to_string(),
                factors: factors.to_vec(),
                reward: reward.to_string(),
                ..ActDef::default()
            },
        }
    }

    /// The number field on the decision event holding the logging policy's probability of
    /// its choice (enables unbiased off-policy scoring).
    #[must_use]
    pub fn propensity(mut self, field: &str) -> Self {
        self.def.propensity = Some(field.to_string());
        self
    }

    /// The stream the act's reward reads: the entity's (default), its group's, or the
    /// global stream.
    #[must_use]
    pub fn scope(mut self, scope: Scope) -> Self {
        self.def.scope = scope;
        self
    }
}

/// Typed builder for a ranking head (passed to [`Project::rank`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Rank {
    def: RankDef,
}

impl Rank {
    /// At `decision` events the model scores the `candidate` events that share the decision's
    /// `#[watt(group)]` id; a candidate's label is `relevance` evaluated at the candidate.
    #[must_use]
    pub fn new<D: Category, C: Category>(
        decision: D,
        candidate: C,
        relevance: impl ToString,
    ) -> Self {
        Self {
            def: RankDef {
                decision: variant(decision).to_string(),
                candidate: variant(candidate).to_string(),
                relevance: relevance.to_string(),
                ..RankDef::default()
            },
        }
    }

    /// The bool field on candidate events marking the one the logging policy chose.
    #[must_use]
    pub fn chosen(mut self, field: &str) -> Self {
        self.def.chosen = Some(field.to_string());
        self
    }

    /// The number field on candidate events holding the logging policy's probability of
    /// choosing that candidate (pair with [`Self::chosen`]).
    #[must_use]
    pub fn propensity(mut self, field: &str) -> Self {
        self.def.propensity = Some(field.to_string());
        self
    }
}

fn variant<C: Category>(c: C) -> &'static str {
    C::VARIANTS[usize::from(c.index())]
}

/// The result of [`Project::sync`].
#[derive(Debug, Clone)]
pub struct Synced {
    pub spec: ProjectSpec,
    pub tape: BuiltTape,
    pub dataset: DatasetEvent,
}

impl<'a> Project<'a, DynEvent> {
    /// A project whose spec is data (a stored or pushed `ProjectSpec`), not code: its events
    /// are [`DynEvent`]s encoded from that spec, and [`Self::spec`] returns it unchanged.
    #[must_use]
    pub fn from_spec(spec: ProjectSpec) -> Self {
        let mut p = Self::new(spec.project.clone(), spec.model.clone());
        p.stored = Some(spec);
        p
    }
}

impl<'a, E> Project<'a, E> {
    #[must_use]
    pub fn new(project: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            project: project.into(),
            model: model.into(),
            events: Vec::new(),
            global: Vec::new(),
            outcomes: Vec::new(),
            acts: Vec::new(),
            ranks: Vec::new(),
            simulator: None,
            latency_us: None,
            row_entities: None,
            explore_eps: None,
            text: None,
            stored: None,
        }
    }

    /// The project's events in stream order (`&E` items, `E: Event`), time-ordered per entity.
    #[must_use]
    pub fn events<J: IntoIterator<Item = &'a E>>(mut self, events: J) -> Self {
        self.events.extend(events);
        self
    }

    /// Global events (same `Event` type): the project-wide stream every entity's memory reads
    /// (market ticks, fleet state). Interleaved with the events by time on the tape (flag
    /// `GLOBAL`).
    #[must_use]
    pub fn global<J: IntoIterator<Item = &'a E>>(mut self, global: J) -> Self {
        self.global.extend(global);
        self
    }

    /// Declare an outcome (one model head): `name` and an [`Outcome`] query.
    #[must_use]
    pub fn outcome(mut self, name: impl Into<String>, query: impl Into<Outcome>) -> Self {
        let q = query.into();
        self.outcomes.push(OutcomeDef {
            name: name.into(),
            query: q.query,
            quantiles: q.quantiles,
            live: q.live,
            scope: q.scope,
        });
        self
    }

    /// Declare an action head ([`Act::new`] or [`Act::factored`]).
    #[must_use]
    pub fn act(mut self, name: impl Into<String>, mut act: Act) -> Self {
        act.def.name = name.into();
        self.acts.push(act.def);
        self
    }

    /// Declare a ranking head ([`Rank::new`]).
    #[must_use]
    pub fn rank(mut self, name: impl Into<String>, mut rank: Rank) -> Self {
        rank.def.name = name.into();
        self.ranks.push(rank.def);
        self
    }

    /// Simulator mode: the CABI cartridge `name` is an environment for the acts.
    #[must_use]
    pub fn simulator(mut self, name: &str) -> Self {
        self.simulator = Some(SimulatorDef {
            name: name.to_string(),
            reward_terms: Vec::new(),
            curriculum: Vec::new(),
        });
        self
    }

    /// Per-event CPU latency budget (milliseconds); sizes the backbone.
    #[must_use]
    pub fn latency_ms(mut self, ms: u32) -> Self {
        self.latency_us = Some(ms.saturating_mul(1000));
        self
    }

    /// The raw JSON Lines row format, so the spec alone turns rows into a tape
    /// (`watt_client::rows::sync_rows`, `RowFormat`): `entities` are the row's entity id keys
    /// (a row gives one as `"<key>":"<id>"`, hashed as `"<key>:<id>"`; none = a global record);
    /// the group key is the event type's `#[watt(group)]` field name.
    #[must_use]
    pub fn rows(mut self, entities: &[&str]) -> Self {
        self.row_entities = Some(entities.iter().map(|k| (*k).to_string()).collect());
        self
    }

    /// The exploration rate (`0..=1`) the serving loops and the planner read from the spec
    /// (`ProjectSpec::explore_eps`) instead of constants.
    #[must_use]
    pub fn explore(mut self, eps: f64) -> Self {
        self.explore_eps = Some(eps);
        self
    }

    /// The event type's `#[watt(text)]` embedding: `n` values per row written by embedding
    /// model `model`.
    #[must_use]
    pub fn text(mut self, n: usize, model: &str) -> Self {
        self.text = Some((n, model.to_string()));
        self
    }
}

impl<'a, E: Event> Project<'a, E> {
    /// The spec for event type `E` (text width and model: the declared [`Self::text`],
    /// else the rows' `emb_dim` and none), validated.
    ///
    /// # Errors
    /// An invalid outcome, act, rank, simulator or name.
    pub fn spec(&self, emb_dim: usize) -> Result<ProjectSpec, String> {
        if let Some(spec) = &self.stored {
            let want = spec.events.emb_dim as usize;
            if emb_dim != 0 && emb_dim != want {
                return Err(format!(
                    "rows carry {emb_dim}-wide text embeddings; spec {} expects {want}",
                    spec.version_id()
                ));
            }
            spec.validate().map_err(|e| e.to_string())?;
            return Ok(spec.clone());
        }
        let mut events = match &self.text {
            Some((want, _)) if emb_dim != 0 && emb_dim != *want => {
                return Err(format!(
                    "rows carry {emb_dim}-wide text embeddings; {}/{} declares .text({want}, ..)",
                    self.project, self.model
                ));
            }
            Some((want, _)) => schema_of::<E>(*want),
            None => schema_of::<E>(emb_dim),
        };
        events.emb_model = self.text.as_ref().map(|(_, m)| m.clone());
        let spec = ProjectSpec {
            schema: watt_rl_sdk::wire::WIRE_SCHEMA_VERSION,
            project: self.project.clone(),
            model: self.model.clone(),
            events,
            outcomes: self.outcomes.clone(),
            acts: self.acts.clone(),
            ranks: self.ranks.clone(),
            simulator: self.simulator.clone(),
            latency_us: self.latency_us,
            rows: self.row_entities.as_ref().map(|entities| RowFormat {
                entities: entities.clone(),
                group: E::GROUP.map(str::to_string),
            }),
            explore_eps: self.explore_eps,
        };
        spec.validate().map_err(|e| e.to_string())?;
        Ok(spec)
    }

    /// Build the tape under `dir` and its spec, with no network.
    ///
    /// # Errors
    /// See [`BuiltTape::build`] and [`Self::spec`].
    pub fn build_local(mut self, dir: &Path) -> Result<(ProjectSpec, BuiltTape), String> {
        let events = std::mem::take(&mut self.events);
        let global = std::mem::take(&mut self.global);
        BuiltTape::build(&self.project, &self.model, events, global, dir, |emb_dim| {
            self.spec(emb_dim)
        })
    }

    /// Hand the project to Watt: spec to R2 + Watt, tape to R2, `DatasetEvent` to Watt.
    ///
    /// # Errors
    /// Missing configuration, an invalid spec, build, R2 or Watt failures.
    pub fn sync(self) -> Result<Synced, String> {
        let cfg = WattConfig::from_env(Some("watt-rl"))?;
        let control = WattControlClient::new(&cfg);
        let store = ContentStore::new(R2Config::from_env()?);
        let dir = watt_home()
            .join(format!("{}-{}", self.project, self.model).to_ascii_lowercase())
            .join("tape");
        let (spec, tape) = self.build_local(&dir)?;
        let spec_blob = store.put_bytes(spec.to_json().as_bytes(), ArtifactKind::Other)?;
        control.post_spec(&spec)?;
        control.post_manifest(&spec.manifest(env!("CARGO_PKG_VERSION")))?;
        let dataset = tape.publish(
            &store,
            Some(&control),
            &spec,
            Some(format!("r2://{}", spec_blob.key)),
        )?;
        Ok(Synced {
            spec,
            tape,
            dataset,
        })
    }
}
