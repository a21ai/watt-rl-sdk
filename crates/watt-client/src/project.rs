//! `watt_client::Project`: the whole project surface.
//!
//! ```ignore
//! let project = Project::new("asg-glass", "Squeegee")
//!     .events(Arc::new(AsgEvents::new(store)))       // event streams
//!     .capabilities(Arc::new(registry), state)       // capabilities + outcomes
//!     .latency_us(1000);                             // latency budget
//! let runtime = project.serve()?;                    // live scoring
//! let handle = project.run()?;                       // serve + train when data grows
//! ```
//!
//! Everything else is derived: dataset and sealed lockbox ([`DatasetBuilder`]), architecture
//! and recipe (`planner::base_job` / Watt's `/plan`), sweeps ([`Job::sweep`]), the lockbox
//! Evaluator, promotion, champion publish and install ([`RuntimeEngine`]), and every event to
//! Watt. No hyperparameters.
//!
//! Environment: `WATT_BASE_URL` + `WATT_API_KEY` (Watt), `WATT_R2_*` (content store: sealed
//! lockbox and checkpoints), optional `WATT_WORK_DIR` (default `~/.area21/watt/<project>`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use watt_rl_sdk::capability::{CapabilityRegistry, CtxFamily};
use watt_rl_sdk::fleet::ModelId;
use watt_rl_sdk::planner::SweepBudget;
use watt_rl_sdk::project::{EventSource, Heads};
use watt_rl_sdk::wire::{CapabilityManifest, DatasetEvent};
use watt_rl_sdk::ChampionStore;

use crate::auth::WattConfig;
use crate::champion_sync::{R2ChampionPublisher, R2ChampionWatcher};
use crate::control_client::WattControlClient;
use crate::dataset::{IncrementalDataset, R2Config, R2Publisher};
use crate::dataset_builder::{BuiltDataset, DatasetBuilder};
use crate::job::{Job, JobContext, SweepOutcome};
use crate::r2_store::ContentStore;
use crate::runtime_engine::{RuntimeEngine, RuntimeSpec};
use crate::train::WattTrainClient;

/// Retrain when the event count grew by this share since the last dataset.
pub const RETRAIN_GROWTH: f64 = 0.10;
/// How often [`Project::run`] checks for growth.
pub const RETRAIN_CHECK: Duration = Duration::from_secs(3600);

/// Borrowed declarations of a [`Project`].
type Parts<'a, F, State, P> = (
    &'a Arc<dyn EventSource>,
    &'a Arc<CapabilityRegistry<F, State, P>>,
    &'a Arc<State>,
);

/// A project: events + capabilities + latency budget.
pub struct Project<F: CtxFamily, State: 'static, P: 'static = String> {
    project: String,
    model: String,
    display_name: Option<String>,
    events: Option<Arc<dyn EventSource>>,
    registry: Option<Arc<CapabilityRegistry<F, State, P>>>,
    state: Option<Arc<State>>,
    latency_budget_us: Option<u32>,
    work_dir: PathBuf,
    warm: bool,
}

impl<F: CtxFamily, State: Send + Sync + 'static, P: Send + Sync + 'static> Project<F, State, P> {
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
            display_name: None,
            events: None,
            registry: None,
            state: None,
            latency_budget_us: None,
            work_dir,
            warm: true,
        }
    }

    /// The project's event streams.
    #[must_use]
    pub fn events(mut self, src: Arc<dyn EventSource>) -> Self {
        self.events = Some(src);
        self
    }

    /// The project's capabilities (each model-backed one with an outcome) and the runtime
    /// state their write flags read.
    #[must_use]
    pub fn capabilities(
        mut self,
        registry: Arc<CapabilityRegistry<F, State, P>>,
        state: Arc<State>,
    ) -> Self {
        self.registry = Some(registry);
        self.state = Some(state);
        self
    }

    /// Per-decision CPU latency budget (microseconds); sizes the backbone.
    #[must_use]
    pub const fn latency_us(mut self, us: u32) -> Self {
        self.latency_budget_us = Some(us);
        self
    }

    /// Replay every entity's events into each new champion before it serves (default `true`).
    /// Turn it off when the project scores whole histories with
    /// [`RuntimeEngine::score_sequence`].
    #[must_use]
    pub const fn warm(mut self, on: bool) -> Self {
        self.warm = on;
        self
    }

    #[must_use]
    pub fn display_name(mut self, name: impl Into<String>) -> Self {
        self.display_name = Some(name.into());
        self
    }

    #[must_use]
    pub fn work_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.work_dir = dir.into();
        self
    }

    fn parts(&self) -> Result<Parts<'_, F, State, P>, String> {
        match (&self.events, &self.registry, &self.state) {
            (Some(e), Some(r), Some(s)) => Ok((e, r, s)),
            _ => Err(format!(
                "project `{}`: declare .events(..) and .capabilities(..)",
                self.project
            )),
        }
    }

    fn model_id(&self) -> ModelId {
        ModelId::new(&self.project, &self.model)
    }

    /// The capability manifest Watt receives with every event.
    ///
    /// # Errors
    /// Missing declarations.
    pub fn manifest(&self) -> Result<CapabilityManifest, String> {
        let (_, reg, state) = self.parts()?;
        Ok(reg.manifest(&self.model_id(), self.display_name.as_deref(), state))
    }

    /// Build the dataset locally (no R2, no Watt): for inspection and tests.
    ///
    /// # Errors
    /// See [`DatasetBuilder::build`].
    pub fn build_dataset(&self) -> Result<BuiltDataset, String> {
        let (events, reg, _) = self.parts()?;
        let heads = Heads::from_registry(reg)?;
        DatasetBuilder::new(&self.project, &self.model, events.as_ref(), &heads)
            .build(&self.work_dir.join("dataset"))
    }

    fn watt(&self) -> Result<WattConfig, String> {
        WattConfig::from_env(Some(&self.project))
    }

    fn control(&self, cfg: &WattConfig) -> WattControlClient {
        WattControlClient::new(cfg).with_spool_dir(self.work_dir.join("spool"))
    }

    fn champions(&self) -> Result<ChampionStore, String> {
        ChampionStore::open(self.work_dir.join("champion")).map_err(|e| e.to_string())
    }

    /// Job context from the environment.
    ///
    /// # Errors
    /// Missing Watt or R2 configuration.
    pub fn context(&self) -> Result<JobContext, String> {
        let (events, _, _) = self.parts()?;
        let cfg = self.watt()?;
        Ok(JobContext {
            project: self.project.clone(),
            model: self.model.clone(),
            train: WattTrainClient::new(cfg.clone()),
            control: Some(self.control(&cfg)),
            store: ContentStore::new(R2Config::from_env()?),
            champions: self.champions()?,
            publisher: Some(R2ChampionPublisher::from_watt_config(&cfg)),
            lineage_dir: watt_rl_sdk::fleet_lineage_dir(),
            manifest: Some(self.manifest()?),
            latency_budget_us: self.latency_budget_us,
            schema_hash: events.schema_hash(),
            obs_dim: events.obs_dim(),
            poll_interval: Duration::from_secs(15),
            max_wait: Duration::from_secs(6 * 3600),
        })
    }

    /// Build and publish a new dataset version (sealed lockbox + `DatasetEvent`).
    ///
    /// # Errors
    /// Build, R2 or Watt failures.
    pub fn publish_dataset(&self, ctx: &JobContext) -> Result<DatasetEvent, String> {
        let built = self.build_dataset()?;
        let cfg = self.watt()?;
        let publisher = IncrementalDataset::open(
            self.work_dir.join("r2-ledger.json"),
            R2Publisher::from_watt_config(&cfg),
        )
        .map_err(|e| e.to_string())?;
        built.publish(
            &ctx.store,
            &publisher,
            ctx.control.as_ref(),
            ctx.manifest.as_ref(),
        )
    }

    /// One full training round: new dataset, sweep from `/plan`, lockbox eval, promotion.
    ///
    /// # Errors
    /// Any step failing (individual training jobs may fail without failing the round).
    pub fn train_once(&self) -> Result<SweepOutcome, String> {
        let (_, reg, state) = self.parts()?;
        let ctx = self.context()?;
        let dataset = self.publish_dataset(&ctx)?;
        let heads = Heads::from_registry(reg)?;
        let model = reg.project_model(self.model_id(), state);
        Job::sweep(&ctx, &heads, &model, &dataset, SweepBudget::default())
    }

    /// Serve the champion (and every future one) over live events.
    ///
    /// # Errors
    /// Missing Watt configuration or champion store.
    pub fn serve(&self) -> Result<RuntimeEngine, String> {
        let (events, _, _) = self.parts()?;
        let cfg = self.watt()?;
        let control = Arc::new(self.control(&cfg));
        if let Err(e) = control.post_manifest(&self.manifest()?) {
            eprintln!("watt project {}: manifest: {e}", self.project);
        }
        let spec = RuntimeSpec {
            project: self.project.clone(),
            model: self.model.clone(),
            schema_hash: events.schema_hash(),
            obs_dim: events.obs_dim(),
            warm_from: self.warm.then(|| Arc::clone(events)),
            control: Some(control),
        };
        let watcher = R2ChampionWatcher::from_watt_config(&cfg, &self.project, self.champions()?);
        Ok(RuntimeEngine::start(spec, watcher))
    }

    /// Serve, and train in the background whenever the events grew by [`RETRAIN_GROWTH`]
    /// since the last dataset (checked every [`RETRAIN_CHECK`]).
    ///
    /// # Errors
    /// See [`Self::serve`].
    pub fn run(self) -> Result<ProjectHandle, String>
    where
        F: Send + Sync,
    {
        let runtime = self.serve()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let me = Arc::new(self);
        let loop_me = Arc::clone(&me);
        let join = std::thread::Builder::new()
            .name(format!("watt-train-{}", me.project))
            .spawn(move || {
                let mut trained_at: Option<u64> = None;
                while !stop_bg.load(Ordering::Acquire) {
                    let n = loop_me.event_count().unwrap_or(0);
                    let due = trained_at.is_none_or(|t| n as f64 >= t as f64 * (1.0 + RETRAIN_GROWTH));
                    if due && n > 0 {
                        match loop_me.train_once() {
                            Ok(o) => {
                                trained_at = Some(n);
                                eprintln!(
                                    "watt project {}: sweep {} done: {} candidates, {} failed, {:?}",
                                    loop_me.project,
                                    o.sweep_id,
                                    o.candidates.len(),
                                    o.failures.len(),
                                    o.decision.as_ref().map(|d| &d.outcome)
                                );
                            }
                            Err(e) => eprintln!("watt project {}: training round failed: {e}", loop_me.project),
                        }
                    }
                    let mut slept = Duration::ZERO;
                    while slept < RETRAIN_CHECK && !stop_bg.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_secs(5));
                        slept += Duration::from_secs(5);
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(ProjectHandle {
            runtime,
            stop,
            join: Some(join),
        })
    }

    fn event_count(&self) -> Result<u64, String> {
        let (events, _, _) = self.parts()?;
        let mut n = 0u64;
        events.for_each_entity(&mut |evs| n += evs.len() as u64)?;
        Ok(n)
    }
}

/// A running project: the runtime plus the background training loop.
pub struct ProjectHandle {
    pub runtime: RuntimeEngine,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl ProjectHandle {
    /// Stop the training loop (after its current round) and the champion watcher.
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        self.runtime.stop();
    }
}
