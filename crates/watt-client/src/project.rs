//! `Project`: the whole project-side training integration.
//!
//! ```ignore
//! Project::new("asg-glass", "Squeegee")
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
//! `WATT_WORK_DIR` (default `~/.area21/watt/<project>`).

use std::path::{Path, PathBuf};

use watt_rl_sdk::event::{schema_of, Category, Event};
use watt_rl_sdk::schema::spec::{ActDef, OutcomeDef, ProjectSpec};
use watt_rl_sdk::wire::{ArtifactKind, DatasetEvent};

use crate::auth::WattConfig;
use crate::control_client::WattControlClient;
use crate::dataset::{IncrementalDataset, R2Config, R2Publisher};
use crate::r2_store::ContentStore;
use crate::tape_builder::BuiltTape;

/// A project: events + outcomes/acts + latency budget. `I` is the event iterator.
pub struct Project<I = ()> {
    project: String,
    model: String,
    events: I,
    outcomes: Vec<OutcomeDef>,
    acts: Vec<ActDef>,
    latency_us: Option<u32>,
    work_dir: PathBuf,
}

/// The result of [`Project::sync`].
#[derive(Debug, Clone)]
pub struct Synced {
    pub spec: ProjectSpec,
    pub tape: BuiltTape,
    pub dataset: DatasetEvent,
}

impl Project<()> {
    #[must_use]
    pub fn new(project: impl Into<String>, model: impl Into<String>) -> Self {
        let project = project.into();
        let work_dir = std::env::var("WATT_WORK_DIR").map_or_else(
            |_| {
                std::env::var("HOME")
                    .map_or_else(|_| PathBuf::from("."), PathBuf::from)
                    .join(".area21/watt")
                    .join(&project)
            },
            PathBuf::from,
        );
        Self {
            project,
            model: model.into(),
            events: (),
            outcomes: Vec::new(),
            acts: Vec::new(),
            latency_us: None,
            work_dir,
        }
    }
}

impl<I> Project<I> {
    /// The project's events in stream order (`&E` items, `E: Event`).
    #[must_use]
    pub fn events<J>(self, events: J) -> Project<J> {
        Project {
            project: self.project,
            model: self.model,
            events,
            outcomes: self.outcomes,
            acts: self.acts,
            latency_us: self.latency_us,
            work_dir: self.work_dir,
        }
    }

    /// Declare an outcome (one model head): `name` and a query over future events.
    #[must_use]
    pub fn outcome(mut self, name: impl Into<String>, query: impl ToString) -> Self {
        self.outcomes.push(OutcomeDef {
            name: name.into(),
            query: query.to_string(),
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
            kind: K::VARIANTS[usize::from(decision.index())].to_string(),
            field: field.to_string(),
            choices: choices
                .iter()
                .map(|c| C::VARIANTS[usize::from(c.index())].to_string())
                .collect(),
            reward: reward.to_string(),
            propensity: None,
        });
        self
    }

    /// Per-event CPU latency budget (milliseconds); sizes the backbone.
    #[must_use]
    pub fn latency(mut self, ms: i64) -> Self {
        self.latency_us = u32::try_from(ms.saturating_mul(1000)).ok();
        self
    }

    /// Local working directory (tape shards, ledgers).
    #[must_use]
    pub fn work_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.work_dir = dir.into();
        self
    }

    /// The spec for event type `E` (text width `emb_dim`), validated.
    ///
    /// # Errors
    /// An invalid outcome, act or name.
    pub fn spec<E: Event>(&self, emb_dim: usize) -> Result<ProjectSpec, String> {
        let spec = ProjectSpec {
            schema: watt_rl_sdk::wire::WIRE_SCHEMA_VERSION,
            project: self.project.clone(),
            model: self.model.clone(),
            events: schema_of::<E>(emb_dim),
            outcomes: self.outcomes.clone(),
            acts: self.acts.clone(),
            latency_us: self.latency_us,
        };
        spec.validate().map_err(|e| e.to_string())?;
        Ok(spec)
    }
}

impl<'a, E: Event + 'a, I: IntoIterator<Item = &'a E>> Project<I> {
    /// Build the tape under `dir` and its spec, with no network.
    ///
    /// # Errors
    /// See [`BuiltTape::build`] and [`Self::spec`].
    pub fn build_local(self, dir: &Path) -> Result<(ProjectSpec, BuiltTape), String> {
        let Self {
            project,
            model,
            events,
            outcomes,
            acts,
            latency_us,
            work_dir,
        } = self;
        let tape = BuiltTape::build(&project, &model, events, dir)?;
        let spec = Project {
            project,
            model,
            events: (),
            outcomes,
            acts,
            latency_us,
            work_dir,
        }
        .spec::<E>(tape.emb_dim)?;
        Ok((spec, tape))
    }

    /// Hand the project to Watt: spec to R2 + Watt, tape to R2, `DatasetEvent` to Watt.
    ///
    /// # Errors
    /// Missing configuration, an invalid spec, build, R2 or Watt failures.
    pub fn sync(self) -> Result<Synced, String> {
        let cfg = WattConfig::from_env(Some(&self.project))?;
        let control = WattControlClient::new(&cfg).with_spool_dir(self.work_dir.join("spool"));
        let store = ContentStore::new(R2Config::from_env()?);
        let publisher = IncrementalDataset::open(
            self.work_dir.join("r2-ledger.json"),
            R2Publisher::from_watt_config(&cfg),
        )
        .map_err(|e| e.to_string())?;
        let dir = self.work_dir.join("tape");
        let (spec, tape) = self.build_local(&dir)?;
        store.put_bytes(spec.to_json().as_bytes(), ArtifactKind::Other)?;
        control.post_spec(&spec)?;
        let dataset = tape.publish(&store, &publisher, Some(&control), &spec)?;
        Ok(Synced {
            spec,
            tape,
            dataset,
        })
    }
}
