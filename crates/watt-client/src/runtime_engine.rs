//! The one RuntimeEngine: serves the project's champion over its events.
//!
//! - Watches `r2://<project>/champion/manifest.json` ([`R2ChampionWatcher`]); each verified new
//!   champion is loaded into a fresh [`EventEngine`], warmed by replaying the project's events
//!   ([`EventSource`]) off the hot path, then swapped in atomically.
//! - Posts `ChampionInstalled` to Watt for every install (spooled when Watt is unreachable).
//! - [`RuntimeEngine::score`] steps one live event (one recurrent state per entity, `dt` and
//!   event tokens exactly as in training and the lockbox Evaluator) and returns per-head
//!   probabilities.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use watt_rl_sdk::project::{EventRecord, EventSource};
use watt_rl_sdk::serve::EventEngine;
use watt_rl_sdk::wire::ChampionInstalled;
use watt_rl_sdk::{ChampionManifest, ComputeBudget};

use crate::champion_sync::{ChampionWatchHandle, R2ChampionWatcher};
use crate::control_client::WattControlClient;

/// Serving state shared with the watcher thread.
struct Shared {
    engine: Mutex<Option<EventEngine>>,
    generation: AtomicU64,
    sha256: Mutex<Option<String>>,
}

/// Serves the current champion; see the module docs.
pub struct RuntimeEngine {
    project: String,
    model: String,
    shared: Arc<Shared>,
    watch: Option<ChampionWatchHandle>,
}

/// What [`RuntimeEngine::install`] needs to know about the project.
#[derive(Clone)]
pub struct RuntimeSpec {
    pub project: String,
    pub model: String,
    pub schema_hash: u64,
    pub obs_dim: usize,
    /// Replayed into every new champion before it serves (`None` = start cold).
    pub warm_from: Option<Arc<dyn EventSource>>,
    pub control: Option<Arc<WattControlClient>>,
}

impl RuntimeEngine {
    /// An engine with no champion yet ([`Self::score`] returns `None` until one installs).
    #[must_use]
    pub fn new(project: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            project: project.into(),
            model: model.into(),
            shared: Arc::new(Shared {
                engine: Mutex::new(None),
                generation: AtomicU64::new(0),
                sha256: Mutex::new(None),
            }),
            watch: None,
        }
    }

    /// Start serving: install the local champion if any, then watch R2 for new ones.
    #[must_use]
    pub fn start(spec: RuntimeSpec, watcher: R2ChampionWatcher) -> Self {
        let mut me = Self::new(&spec.project, &spec.model);
        let shared = Arc::clone(&me.shared);
        me.watch = Some(
            watcher.spawn_with_bytes_callback(move |manifest, _path, bytes| {
                if let Err(e) = install(&shared, &spec, manifest, bytes) {
                    eprintln!(
                        "watt runtime {}: champion gen {} not installed: {e}",
                        spec.project, manifest.generation
                    );
                }
            }),
        );
        me
    }

    /// Install `bytes` now (tests, or a champion promoted in this process).
    ///
    /// # Errors
    /// A bad checkpoint.
    pub fn install(
        &self,
        spec: &RuntimeSpec,
        manifest: &ChampionManifest,
        bytes: &[u8],
    ) -> Result<(), String> {
        install(&self.shared, spec, manifest, bytes)
    }

    /// Generation serving now (`0` = none).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.shared.generation.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn project(&self) -> &str {
        &self.project
    }

    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Step one live event; per-head P(class 1) into `out`. `false` when no champion serves
    /// yet or the step failed.
    pub fn score_into(&self, ev: &EventRecord, out: &mut Vec<f32>) -> bool {
        let Ok(mut g) = self.shared.engine.lock() else {
            return false;
        };
        let Some(engine) = g.as_mut() else {
            return false;
        };
        match engine.step_event(ev) {
            Ok(p) => {
                out.clear();
                out.extend_from_slice(p);
                true
            }
            Err(_) => false,
        }
    }

    /// Step one live event; per-head P(class 1), `None` when no champion serves yet.
    #[must_use]
    pub fn score(&self, ev: &EventRecord) -> Option<Vec<f32>> {
        let mut out = Vec::new();
        self.score_into(ev, &mut out).then_some(out)
    }

    /// Score one entity's whole event sequence from a fresh state (no per-entity state is
    /// touched; see [`EventEngine::score_sequence`]). `None` when no champion serves yet.
    #[must_use]
    pub fn score_sequence(&self, events: &[EventRecord]) -> Option<Vec<f32>> {
        let mut g = self.shared.engine.lock().ok()?;
        g.as_mut()?.score_sequence(events).ok().map(<[f32]>::to_vec)
    }

    /// Stop watching R2 (serving continues with the current champion).
    pub fn stop(&mut self) {
        if let Some(h) = self.watch.take() {
            h.stop();
        }
    }
}

impl Drop for RuntimeEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

fn install(
    shared: &Shared,
    spec: &RuntimeSpec,
    manifest: &ChampionManifest,
    bytes: &[u8],
) -> Result<(), String> {
    let current = shared.generation.load(Ordering::Acquire);
    if manifest.generation != 0 && manifest.generation == current {
        return Ok(());
    }
    let mut engine = EventEngine::from_bytes(
        bytes,
        spec.schema_hash,
        spec.obs_dim,
        ComputeBudget::default(),
    )
    .map_err(|e| e.to_string())?
    .with_loops(manifest.loops);
    // Warm off the hot path: replay every entity's events, then swap.
    if let Some(src) = &spec.warm_from {
        let mut failed = 0usize;
        src.for_each_entity(&mut |events| {
            for ev in events {
                if engine.step_event(ev).is_err() {
                    failed += 1;
                }
            }
        })?;
        if failed > 0 {
            eprintln!(
                "watt runtime {}: {failed} warm-up steps failed",
                spec.project
            );
        }
    }
    let previous_sha = shared.sha256.lock().ok().and_then(|g| g.clone());
    *shared
        .engine
        .lock()
        .map_err(|_| "runtime engine lock poisoned".to_string())? = Some(engine);
    shared
        .generation
        .store(manifest.generation, Ordering::Release);
    if let Ok(mut g) = shared.sha256.lock() {
        *g = Some(manifest.sha256.clone());
    }
    if let Some(c) = &spec.control {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX));
        let mut ev = ChampionInstalled::new(
            &spec.project,
            &spec.model,
            manifest.generation,
            &manifest.sha256,
            now,
        );
        // Champions live at `<project>/<artifact_key>` in the fleet bucket.
        let mut art = manifest.artifact_ref(None);
        art.key = format!("{}/{}", spec.project, art.key);
        ev.artifact = Some(art);
        ev.host = std::env::var("HOSTNAME").ok();
        ev.previous_generation = (current > 0).then_some(current);
        ev.previous_sha256 = previous_sha;
        ev.source = Some(manifest.source.clone());
        if let Err(e) = c.post_champion_installed(&ev) {
            eprintln!("watt runtime {}: ChampionInstalled: {e}", spec.project);
        }
    }
    Ok(())
}
