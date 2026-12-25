//! `Project`: project-side spec builder, local tape build, and R2/Watt sync.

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
use crate::r2_store::{ContentStore, WattTransport};
use crate::tape_builder::{BuiltTape, SplitBounds};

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
    row_entities: Option<Vec<String>>,
    explore_eps: Option<f64>,
    ensemble_k: Option<u8>,
    ensemble_beta: Option<f32>,
    text: Option<(usize, String)>,
    ref_slots: Vec<String>,
    target_only_kinds: Vec<String>,
    split_bounds: SplitBounds,
    stored: Option<ProjectSpec>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Outcome {
    pub query: String,
    pub quantiles: Vec<f64>,
    pub live: Option<String>,
    pub scope: Option<Scope>,
    pub critical: Option<bool>,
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

macro_rules! outcome_suffix {
    ($($name:ident => $lit:literal),* $(,)?) => {
        $(#[must_use] pub fn $name(self) -> Self { self.push($lit) })*
    };
}

macro_rules! outcome_cat {
    ($($name:ident => $op:literal),* $(,)?) => {
        $(#[must_use] pub fn $name<K: Category>(self, k: K) -> Self {
            self.push(&format!(".{}({})", $op, k.query_text()))
        })*
    };
}

impl Outcome {
    #[must_use]
    pub const fn new(query: String) -> Self {
        Self {
            query,
            quantiles: Vec::new(),
            live: None,
            scope: None,
            critical: None,
        }
    }
    fn push(mut self, s: &str) -> Self {
        self.query.push_str(s);
        self
    }
    #[must_use]
    pub fn quantiles(mut self, levels: &[f64]) -> Self {
        self.quantiles = levels.to_vec();
        self
    }
    #[must_use]
    pub fn live(mut self, field: &str) -> Self {
        self.live = Some(field.to_string());
        self
    }
    #[must_use]
    pub fn scope(mut self, scope: Scope) -> Self {
        self.scope = (scope != Scope::Entity).then_some(scope);
        self
    }
    #[must_use]
    pub fn global(self) -> Self {
        self.scope(Scope::Global)
    }
    #[must_use]
    pub fn group(self) -> Self {
        self.scope(Scope::Group)
    }
    /// Mark this outcome head as critical so Mission Control vetoes regressions on promotion.
    #[must_use]
    pub fn critical(mut self) -> Self {
        self.critical = Some(true);
        self
    }
    #[must_use]
    pub fn within(self, d: i64) -> Self {
        self.push(&format!(".within({d}ms)"))
    }
    #[must_use]
    pub fn over(self, d: i64) -> Self {
        self.within(d)
    }
    #[must_use]
    pub fn between(self, offset: i64, d: i64) -> Self {
        self.push(&format!(".between({offset}ms,{d}ms)"))
    }
    #[must_use]
    pub fn where_(self, field: &str, v: impl FilterValue) -> Self {
        self.push(&format!(".where({field}=={})", v.query_text()))
    }
    #[must_use]
    pub fn where_gt(self, field: &str, v: f64) -> Self {
        self.push(&format!(".where({field}>{v})"))
    }
    #[must_use]
    pub fn where_lt(self, field: &str, v: f64) -> Self {
        self.push(&format!(".where({field}<{v})"))
    }
    outcome_cat!(until => "until", unless => "unless", on => "on", at => "at");
    outcome_suffix!(count => ".count()", sum => ".sum()", mean => ".mean()", max => ".max()", min => ".min()", last => ".last()", at_trigger => ".at_trigger()");
}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.query)
    }
}

#[must_use]
pub fn factor<C: Category>(field: &str, choices: &[C]) -> FactorDef {
    FactorDef {
        field: field.to_string(),
        choices: choices.iter().map(|c| variant(*c).to_string()).collect(),
        propensity: None,
    }
}

pub trait FactorPropensity {
    #[must_use]
    fn propensity(self, field: &str) -> Self;
}

impl FactorPropensity for FactorDef {
    fn propensity(mut self, field: &str) -> Self {
        self.propensity = Some(field.to_string());
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Act {
    def: ActDef,
}

impl Act {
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
    #[must_use]
    pub fn propensity(mut self, field: &str) -> Self {
        self.def.propensity = Some(field.to_string());
        self
    }
    #[must_use]
    pub fn scope(mut self, scope: Scope) -> Self {
        self.def.scope = scope;
        self
    }
    /// Mark this act head as critical so Mission Control vetoes regressions on promotion.
    #[must_use]
    pub fn critical(mut self) -> Self {
        self.def.critical = Some(true);
        self
    }
    /// Attach per-choice `#[watt(target)]` (`target_only: true`) scalar field names holding
    /// dense counterfactual rewards (`""` = always masked/`NaN` for that choice).
    #[must_use]
    pub fn counterfactual_rewards(
        mut self,
        fields: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Self {
        self.def.counterfactual_rewards =
            fields.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }
    /// Set a per-act LCB uncertainty weight (`mean - beta * std`, finite `>= 0.0`) overriding
    /// `ProjectSpec.ensemble_beta` for this act head.
    #[must_use]
    pub const fn ensemble_beta(mut self, beta: f32) -> Self {
        self.def.ensemble_beta = Some(beta);
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rank {
    def: RankDef,
}

impl Rank {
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
    #[must_use]
    pub fn chosen(mut self, field: &str) -> Self {
        self.def.chosen = Some(field.to_string());
        self
    }
    #[must_use]
    pub fn propensity(mut self, field: &str) -> Self {
        self.def.propensity = Some(field.to_string());
        self
    }
}

fn variant<C: Category>(c: C) -> &'static str {
    C::VARIANTS[usize::from(c.index())]
}

#[derive(Debug, Clone)]
pub struct Synced {
    pub spec: ProjectSpec,
    pub tape: BuiltTape,
    pub dataset: DatasetEvent,
    pub integrity: Option<crate::TapeIntegrity>,
}

impl Project<'_, DynEvent> {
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
            ensemble_k: None,
            ensemble_beta: None,
            text: None,
            ref_slots: Vec::new(),
            target_only_kinds: Vec::new(),
            split_bounds: SplitBounds::default(),
            stored: None,
        }
    }
    #[must_use]
    pub fn events<J: IntoIterator<Item = &'a E>>(mut self, events: J) -> Self {
        self.events.extend(events);
        self
    }
    #[must_use]
    pub fn global<J: IntoIterator<Item = &'a E>>(mut self, global: J) -> Self {
        self.global.extend(global);
        self
    }
    #[must_use]
    pub fn outcome(mut self, name: impl Into<String>, query: impl Into<Outcome>) -> Self {
        let q = query.into();
        self.outcomes.push(OutcomeDef {
            name: name.into(),
            query: q.query,
            quantiles: q.quantiles,
            live: q.live,
            scope: q.scope,
            critical: q.critical,
        });
        self
    }
    #[must_use]
    pub fn act(mut self, name: impl Into<String>, mut act: Act) -> Self {
        act.def.name = name.into();
        self.acts.push(act.def);
        self
    }
    #[must_use]
    pub fn rank(mut self, name: impl Into<String>, mut rank: Rank) -> Self {
        rank.def.name = name.into();
        self.ranks.push(rank.def);
        self
    }
    #[must_use]
    pub fn simulator(mut self, name: &str) -> Self {
        self.simulator = Some(SimulatorDef {
            name: name.to_string(),
            ..SimulatorDef::default()
        });
        self
    }
    #[must_use]
    pub fn simulator_at<K: Category>(mut self, name: &str, decision: K) -> Self {
        self.simulator = Some(SimulatorDef {
            name: name.to_string(),
            kind: Some(variant(decision).to_string()),
            ..SimulatorDef::default()
        });
        self
    }
    /// Declare the ordered `Act` head names trained jointly by multi-head simulator PPO
    /// (`--sim-acts`). Chain after [`Self::simulator`] or [`Self::simulator_at`].
    #[must_use]
    pub fn simulator_acts(mut self, acts: &[&str]) -> Self {
        if let Some(sim) = self.simulator.as_mut() {
            sim.acts = acts.iter().map(|s| (*s).to_string()).collect();
        }
        self
    }
    #[must_use]
    pub fn latency_ms(mut self, ms: u32) -> Self {
        self.latency_us = Some(ms.saturating_mul(1000));
        self
    }
    #[must_use]
    pub fn rows(mut self, entities: &[&str]) -> Self {
        self.row_entities = Some(entities.iter().map(|k| (*k).to_string()).collect());
        self
    }
    #[must_use]
    pub fn explore(mut self, eps: f64) -> Self {
        self.explore_eps = Some(eps);
        self
    }
    /// Configure native auto-`WTENS01` ensemble size (`1..=MAX_ENSEMBLE`) and LCB uncertainty
    /// weight (`mean - beta * std`, finite `>= 0.0`).
    #[must_use]
    pub fn ensemble(mut self, k: u8, beta: f32) -> Self {
        self.ensemble_k = Some(k);
        self.ensemble_beta = Some(beta);
        self
    }
    /// Set native auto-`WTENS01` ensemble size (`1..=MAX_ENSEMBLE`).
    #[must_use]
    pub fn ensemble_k(mut self, k: u8) -> Self {
        self.ensemble_k = Some(k);
        self
    }
    /// Set LCB uncertainty weight (`mean - beta * std`, finite `>= 0.0`).
    #[must_use]
    pub fn ensemble_beta(mut self, beta: f32) -> Self {
        self.ensemble_beta = Some(beta);
        self
    }
    #[must_use]
    pub fn text(mut self, n: usize, model: &str) -> Self {
        self.text = Some((n, model.to_string()));
        self
    }
    #[must_use]
    pub fn ref_slots(mut self, slots: &[&str]) -> Self {
        self.ref_slots = slots.iter().map(|s| (*s).to_string()).collect();
        self
    }
    /// Declare event kinds that exist on the tape ONLY to score `Outcome` / `Act` / `Rank`
    /// labels and must NEVER be fed into the RNN (`Mind::observe` / `watt-train` / `dt_s`).
    #[must_use]
    pub fn target_only_kinds(mut self, kinds: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        self.target_only_kinds = kinds.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }
    #[must_use]
    pub fn split_bounds(mut self, val_from_ms: Option<i64>, lockbox_from_ms: Option<i64>) -> Self {
        self.split_bounds = SplitBounds {
            val_from_ms,
            lockbox_from_ms,
        };
        self
    }
}

impl<E: Event> Project<'_, E> {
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
        events.ref_slots = self.ref_slots.clone();
        events.target_only_kinds = self.target_only_kinds.clone();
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
            ensemble_k: self.ensemble_k,
            ensemble_beta: self.ensemble_beta,
        };
        spec.validate().map_err(|e| e.to_string())?;
        Ok(spec)
    }

    pub fn build_local(mut self, dir: &Path) -> Result<(ProjectSpec, BuiltTape), String> {
        let (events, global) = (
            std::mem::take(&mut self.events),
            std::mem::take(&mut self.global),
        );
        BuiltTape::build_with_bounds(
            &self.project,
            &self.model,
            events,
            global,
            dir,
            self.split_bounds,
            |d| self.spec(d),
        )
    }

    pub fn sync(self) -> Result<Synced, String> {
        let dir = tape_dir(&self.project, &self.model);
        let (spec, tape) = self.build_local(&dir)?;
        publish_tape(spec, tape)
    }
}

pub(crate) fn tape_dir(project: &str, model: &str) -> std::path::PathBuf {
    watt_home()
        .join(format!("{project}-{model}").to_ascii_lowercase())
        .join("tape")
}

pub(crate) fn open_transport_and_control() -> Result<(WattTransport, WattControlClient), String> {
    let cfg = WattConfig::from_env(Some("watt-rl"))?;
    let control = WattControlClient::new(&cfg);
    let transport = match R2Config::from_env() {
        Ok(r2) => WattTransport::Direct(ContentStore::new(r2)),
        Err(_) => WattTransport::Presigned(cfg),
    };
    Ok((transport, control))
}

pub(crate) fn publish_tape(spec: ProjectSpec, tape: BuiltTape) -> Result<Synced, String> {
    let integrity = tape.verify_integrity(&spec)?;
    let (transport, control) = open_transport_and_control()?;
    let spec_blob = transport.put_bytes(spec.to_json().as_bytes(), ArtifactKind::Other)?;
    control.post_spec(&spec)?;
    control.post_manifest(&spec.manifest(env!("CARGO_PKG_VERSION")))?;
    let dataset = tape.publish_with_transport(
        &transport,
        Some(&control),
        &spec,
        Some(format!("r2://{}", spec_blob.key)),
    )?;
    Ok(Synced {
        spec,
        tape,
        dataset,
        integrity: Some(integrity),
    })
}

pub(crate) fn publish_append_tape(
    transport: &WattTransport,
    control: &WattControlClient,
    spec: ProjectSpec,
    prev_manifest: &crate::DatasetManifest,
    new_shards: Vec<crate::ShardSummary>,
    new_entities: u64,
    bounds: SplitBounds,
) -> Result<(Synced, crate::AppendStats), String> {
    crate::tape_builder::verify_append_shards(&spec, &new_shards)?;
    let spec_blob = transport.put_bytes(spec.to_json().as_bytes(), ArtifactKind::Other)?;
    control.post_spec(&spec)?;
    control.post_manifest(&spec.manifest(env!("CARGO_PKG_VERSION")))?;
    let (tape, dataset, stats) = crate::tape_builder::publish_append_with_transport(
        transport,
        Some(control),
        &spec,
        Some(format!("r2://{}", spec_blob.key)),
        prev_manifest,
        new_shards,
        new_entities,
        bounds,
    )?;
    Ok((
        Synced {
            spec,
            tape,
            dataset,
            integrity: None,
        },
        stats,
    ))
}
