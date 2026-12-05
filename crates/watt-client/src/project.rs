//! `Project`: the whole project-side training integration.
//!
//! ```ignore
//! Project::new("acme-glass", "Glassy")
//!     .events(tape.rows())                                   // iterator of &TapeRow
//!     .outcome("measure_alert", occurs(Kind::JobBooked).within(days(7)).at(Kind::Inbound))
//!     .latency(ms(5))
//!     .sync()?;                                              // Watt labels, trains, evals, promotes
//! ```
//!
//! `sync` builds the [`ProjectSpec`] from the event type's derived schema and the declared
//! outcomes, stores it in R2 (content-addressed) and posts it to Watt, then builds and
//! publishes the label-free tape ([`BuiltTape`]) and posts its `DatasetEvent` with the spec
//! version. Watt does everything else. There are no hyperparameters here.
//!
//! Environment: `WATT_BASE_URL` + `WATT_API_KEY`, `WATT_R2_*` (content store), optional
//! `WATT_WORK_DIR` (default `~/.area21/watt`), under which each model works in
//! `<project>-<model>` (lowercased).

use std::path::{Path, PathBuf};

use watt_rl_sdk::event::{schema_of, Category, Event};
use watt_rl_sdk::schema::spec::{
    ActDef, FactorDef, OutcomeDef, ParamPrior, ProjectSpec, RankDef, RowFormat, Scope, SimulatorDef,
};
use watt_rl_sdk::wire::{ArtifactKind, DatasetEvent};

use crate::auth::WattConfig;
use crate::control_client::WattControlClient;
use crate::dataset::{IncrementalDataset, R2Config, R2Publisher};
use crate::r2_store::ContentStore;
use crate::tape_builder::BuiltTape;

/// A project: events + outcomes/acts/ranks + latency budget. `I` is the event iterator, `G`
/// the global event source ([`Project::global`]).
pub struct Project<I = (), G = NoGlobal> {
    project: String,
    model: String,
    events: I,
    global: G,
    outcomes: Vec<OutcomeDef>,
    acts: Vec<ActDef>,
    ranks: Vec<RankDef>,
    /// The last declared head is a rank (`.propensity(..)` applies to it, not an act).
    last_rank: bool,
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
    work_dir: PathBuf,
}

/// What [`Project::outcome`] takes: a query (text, or the `watt` builder), for number
/// outcomes the quantile levels to predict, and the live path's prediction field (`.live(..)`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OutcomeQuery {
    pub query: String,
    pub quantiles: Vec<f64>,
    /// See `OutcomeDef::live`.
    pub live: Option<String>,
    /// See `OutcomeDef::scope` (`None` = the entity's own stream).
    pub scope: Option<Scope>,
}

impl From<&str> for OutcomeQuery {
    fn from(q: &str) -> Self {
        q.to_string().into()
    }
}

impl From<String> for OutcomeQuery {
    fn from(query: String) -> Self {
        Self {
            query,
            ..Self::default()
        }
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

fn variant<C: Category>(c: C) -> &'static str {
    C::VARIANTS[usize::from(c.index())]
}

/// No global stream (the default).
pub struct NoGlobal;

/// A global event source (see [`Project::global`]).
pub struct Global<J>(J);

/// A source of global events of type `E`: [`NoGlobal`] or [`Global`].
pub trait GlobalEvents<'a, E: 'a> {
    fn into_events(self) -> Vec<&'a E>;
}

impl<'a, E: 'a> GlobalEvents<'a, E> for NoGlobal {
    fn into_events(self) -> Vec<&'a E> {
        Vec::new()
    }
}

impl<'a, E: 'a, J: IntoIterator<Item = &'a E>> GlobalEvents<'a, E> for Global<J> {
    fn into_events(self) -> Vec<&'a E> {
        self.0.into_iter().collect()
    }
}

/// The result of [`Project::sync`].
#[derive(Debug, Clone)]
pub struct Synced {
    pub spec: ProjectSpec,
    pub tape: BuiltTape,
    pub dataset: DatasetEvent,
}

impl Project<(), NoGlobal> {
    #[must_use]
    pub fn new(project: impl Into<String>, model: impl Into<String>) -> Self {
        let (project, model) = (project.into(), model.into());
        // One directory per model (`<project>-<model>`, lowercased like the R2 dataset name):
        // two models of one project never share a tape or ledger.
        let base = std::env::var("WATT_WORK_DIR").map_or_else(
            |_| {
                std::env::var("HOME")
                    .map_or_else(|_| PathBuf::from("."), PathBuf::from)
                    .join(".area21/watt")
            },
            PathBuf::from,
        );
        let work_dir = base.join(format!("{project}-{model}").to_ascii_lowercase());
        Self {
            project,
            model,
            events: (),
            global: NoGlobal,
            outcomes: Vec::new(),
            acts: Vec::new(),
            ranks: Vec::new(),
            last_rank: false,
            simulator: None,
            latency_us: None,
            row_entities: None,
            explore_eps: None,
            text: None,
            stored: None,
            work_dir,
        }
    }
}

impl Project<(), NoGlobal> {
    /// A project whose spec is data (a stored or pushed `ProjectSpec`), not code: its events
    /// are [`watt_rl_sdk::event::DynEvent`]s encoded from that spec (`watt::sync_rows`), and
    /// [`Self::spec`] returns it unchanged, so the tape is the one the project's compiled event
    /// type builds and the spec version does not move.
    #[must_use]
    pub fn from_spec(spec: ProjectSpec) -> Self {
        let mut p = Self::new(spec.project.clone(), spec.model.clone());
        p.stored = Some(spec);
        p
    }
}

impl<I, G> Project<I, G> {
    /// The project's events in stream order (`&E` items, `E: Event`), time-ordered per entity.
    #[must_use]
    pub fn events<J>(self, events: J) -> Project<J, G> {
        self.rebuild(|_, g| (events, g, ())).0
    }

    /// The same declarations over `f`'s new event sources, and what `f` hands back.
    fn rebuild<J, H, R>(self, f: impl FnOnce(I, G) -> (J, H, R)) -> (Project<J, H>, R) {
        let (events, global, rest) = f(self.events, self.global);
        let p = Project {
            project: self.project,
            model: self.model,
            events,
            global,
            outcomes: self.outcomes,
            acts: self.acts,
            ranks: self.ranks,
            last_rank: self.last_rank,
            simulator: self.simulator,
            latency_us: self.latency_us,
            row_entities: self.row_entities,
            explore_eps: self.explore_eps,
            text: self.text,
            stored: self.stored,
            work_dir: self.work_dir,
        };
        (p, rest)
    }

    /// Global events (same `Event` type): the project-wide stream every entity's memory reads
    /// (market ticks, fleet state). Interleaved with the events by time on the tape (flag
    /// `GLOBAL`); act rewards read it with `.scope(Scope::Global)`, outcomes with `.global()`.
    #[must_use]
    pub fn global<J>(self, global: J) -> Project<I, Global<J>> {
        self.rebuild(|e, _| (e, Global(global), ())).0
    }

    /// Declare an outcome (one model head): `name` and a query over future events (with
    /// `.quantiles([..])` from the `watt` builder for calibrated number outcomes, and
    /// `.global()` / `.group()` for a fleet head that reads the global / group stream).
    #[must_use]
    pub fn outcome(mut self, name: impl Into<String>, query: impl Into<OutcomeQuery>) -> Self {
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

    /// Declare an action: at events of `decision`, `field` holds the choice taken (one of
    /// `choices`); `reward` is a query evaluated at the decision.
    #[must_use]
    pub fn act<K: Category, C: Category>(
        mut self,
        name: impl Into<String>,
        decision: K,
        field: &str,
        choices: &[C],
        reward: impl ToString,
    ) -> Self {
        self.acts.push(ActDef {
            name: name.into(),
            kind: variant(decision).to_string(),
            field: field.to_string(),
            choices: choices.iter().map(|c| variant(*c).to_string()).collect(),
            reward: reward.to_string(),
            ..ActDef::default()
        });
        self.last_rank = false;
        self
    }

    /// Declare a factored (multi-discrete) action: one choice per [`factor`], taken jointly at
    /// events of `decision`; `reward` is a query evaluated at the decision.
    #[must_use]
    pub fn factored_act<K: Category>(
        mut self,
        name: impl Into<String>,
        decision: K,
        factors: &[FactorDef],
        reward: impl ToString,
    ) -> Self {
        self.acts.push(ActDef {
            name: name.into(),
            kind: variant(decision).to_string(),
            factors: factors.to_vec(),
            reward: reward.to_string(),
            ..ActDef::default()
        });
        self.last_rank = false;
        self
    }

    /// The number field holding the logging policy's probability of its choice (enables
    /// unbiased off-policy scoring): on the last declared act's decision events, or after
    /// `.rank(..).chosen(..)` on the rank's chosen candidate.
    #[must_use]
    pub fn propensity(mut self, field: &str) -> Self {
        let field = Some(field.to_string());
        if self.last_rank {
            if let Some(r) = self.ranks.last_mut() {
                r.propensity = field;
            }
        } else if let Some(a) = self.acts.last_mut() {
            a.propensity = field;
        }
        self
    }

    /// The bool field on the last declared rank's candidate events marking the one the
    /// logging policy chose. Only that candidate is labelled (its relevance is the reward),
    /// and the rank is scored by the SNIPS policy value of picking the top-scored candidate,
    /// not NDCG: a model can't win by copying the logger. Pair with `.propensity(..)`.
    #[must_use]
    pub fn chosen(mut self, field: &str) -> Self {
        if let Some(r) = self.ranks.last_mut() {
            r.chosen = Some(field.to_string());
        }
        self
    }

    /// The stream the last declared act's reward reads: the entity's (default), its group's
    /// or the global stream.
    #[must_use]
    pub fn scope(mut self, scope: Scope) -> Self {
        if let Some(a) = self.acts.last_mut() {
            a.scope = scope;
        }
        self
    }

    /// Declare a ranking: at `decision` events the model scores the `candidate` events that
    /// share the decision's `#[watt(group)]` id; a candidate's label is `relevance` evaluated
    /// at the candidate.
    #[must_use]
    pub fn rank<D: Category, C: Category>(
        mut self,
        name: impl Into<String>,
        decision: D,
        candidate: C,
        relevance: impl ToString,
    ) -> Self {
        self.ranks.push(RankDef {
            name: name.into(),
            decision: variant(decision).to_string(),
            candidate: variant(candidate).to_string(),
            relevance: relevance.to_string(),
            ..RankDef::default()
        });
        self.last_rank = true;
        self
    }

    /// Simulator mode: the CABI cartridge `name` is an environment for the acts.
    #[must_use]
    pub fn simulator(mut self, name: &str) -> Self {
        self.sim().name = name.to_string();
        self
    }

    /// The simulator's per-step reward terms (reported per term).
    #[must_use]
    pub fn reward_terms(mut self, terms: &[&str]) -> Self {
        self.sim()
            .reward_terms
            .extend(terms.iter().map(|t| (*t).to_string()));
        self
    }

    /// A planner-sweepable simulator parameter with its prior (`lo <= center <= hi`).
    #[must_use]
    pub fn curriculum(mut self, name: &str, center: f64, lo: f64, hi: f64) -> Self {
        self.sim().curriculum.push(ParamPrior {
            name: name.to_string(),
            center,
            lo,
            hi,
        });
        self
    }

    /// The simulator being declared (an unnamed one fails validation).
    fn sim(&mut self) -> &mut SimulatorDef {
        self.simulator.get_or_insert_with(SimulatorDef::default)
    }

    /// Per-event CPU latency budget (milliseconds); sizes the backbone.
    #[must_use]
    pub fn latency(mut self, ms: i64) -> Self {
        self.latency_us = u32::try_from(ms.saturating_mul(1000)).ok();
        self
    }

    /// The raw JSON Lines row format, so the spec alone turns rows into a tape
    /// (`watt::sync_rows`, `RowFormat`): `entities` are the row's entity id keys (a row gives
    /// one as `"<key>":"<id>"`, hashed as `"<key>:<id>"`; none = a global record); the group key
    /// is the event type's `#[watt(group)]` field name.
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
    /// model `model`. The spec's `events.emb_dim` is `n` whatever the rows carry, so the spec
    /// version does not depend on the data (`--print-spec` is the synced spec), and
    /// `events.emb_model` is `model`, so another model is another spec version.
    ///
    /// The row writer's contract: L2-normalize the embedding to unit length, then write each
    /// value `x` as the `i8` `round(x · 127)` clamped to `[-127, 127]` (scale `1/127`). Rows
    /// without text encode none; rows with text of another width are refused.
    #[must_use]
    pub fn text(mut self, n: usize, model: &str) -> Self {
        self.text = Some((n, model.to_string()));
        self
    }

    /// Local working directory (tape shards, ledgers).
    #[must_use]
    pub fn work_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.work_dir = dir.into();
        self
    }

    /// The spec for event type `E` (text width and model: the declared [`Self::text`],
    /// else the rows' `emb_dim` and none), validated.
    ///
    /// # Errors
    /// An invalid outcome, act, rank, simulator or name.
    pub fn spec<E: Event>(&self, emb_dim: usize) -> Result<ProjectSpec, String> {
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
}

impl<'a, E: Event + 'a, I: IntoIterator<Item = &'a E>, G: GlobalEvents<'a, E>> Project<I, G> {
    /// Build the tape under `dir` and its spec, with no network.
    ///
    /// # Errors
    /// See [`BuiltTape::build_powered`] and [`Self::spec`].
    pub fn build_local(self, dir: &Path) -> Result<(ProjectSpec, BuiltTape), String> {
        let (rest, (events, global)) = self.rebuild(|e, g| ((), NoGlobal, (e, g)));
        // The split moves back for power on the spec's own labels (`BuiltTape::build_powered`).
        BuiltTape::build_powered(
            &rest.project,
            &rest.model,
            events,
            global.into_events(),
            dir,
            |emb_dim| rest.spec::<E>(emb_dim),
        )
    }

    /// Hand the project to Watt: spec to R2 + Watt, tape to R2, `DatasetEvent` to Watt.
    ///
    /// # Errors
    /// Missing configuration, an invalid spec, build, R2 or Watt failures.
    pub fn sync(self) -> Result<Synced, String> {
        let cfg = WattConfig::from_env(Some("watt-rl"))?;
        let control = WattControlClient::new(&cfg).with_spool_dir(self.work_dir.join("spool"));
        let store = ContentStore::new(R2Config::from_env()?);
        let dir = self.work_dir.join("tape");
        let work_dir = self.work_dir.clone();
        let (spec, tape) = self.build_local(&dir)?;
        // The sealed-shard ledger is per event schema: shards sealed under another schema (a
        // different slot width) must never be reused, or the dataset mixes widths.
        let publisher = IncrementalDataset::open(
            work_dir.join(format!("r2-ledger-{}.json", spec.events.schema_hash)),
            R2Publisher::from_watt_config(&cfg),
        )
        .map_err(|e| e.to_string())?;
        let spec_blob = store.put_bytes(spec.to_json().as_bytes(), ArtifactKind::Other)?;
        control.post_spec(&spec)?;
        control.post_manifest(&spec.manifest(env!("CARGO_PKG_VERSION")))?;
        let dataset = tape.publish(
            &store,
            &publisher,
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
