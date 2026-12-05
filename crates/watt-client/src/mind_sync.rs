//! Keep a [`Mind`] on the current champion: every verified champion the
//! [`R2ChampionWatcher`] installs is swapped into the `Mind` (lock-free for readers) with the
//! spec it trained on (its input layout, docs/INPUT_LAYOUT.md) and reported to Watt as
//! `ChampionInstalled`.

use std::sync::{Arc, Mutex};

use watt_rl_sdk::mind::Mind;
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::wire::ChampionInstalled;
use watt_rl_sdk::ChampionManifest;

use crate::champion_sync::{ChampionWatchHandle, R2ChampionWatcher};
use crate::control_client::WattControlClient;

/// Start watching; the returned handle stops the watcher when dropped or stopped.
/// `champion_spec` resolves the spec a champion trained on (by its manifest's
/// `spec_version`, e.g. `GET /v1/projects/{p}/spec?version=..`); a champion whose spec does not
/// resolve is refused.
#[must_use]
pub fn watch_champion(
    mind: Arc<Mind>,
    watcher: R2ChampionWatcher,
    project: String,
    model: String,
    control: Option<Arc<WattControlClient>>,
    champion_spec: impl Fn(&ChampionManifest) -> Result<ProjectSpec, String> + Send + Sync + 'static,
) -> ChampionWatchHandle {
    let last: Mutex<Option<(u64, String)>> = Mutex::new(None);
    watcher.spawn_with_bytes_callback(move |manifest, _path, bytes| {
        let mut prev = last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if prev
            .as_ref()
            .is_some_and(|(_, sha)| *sha == manifest.sha256)
        {
            return;
        }
        let installed = champion_spec(manifest)
            .and_then(|spec| mind.install(&spec, bytes).map_err(|e| e.to_string()));
        if let Err(e) = installed {
            eprintln!(
                "watt mind {project}: champion gen {} refused: {e}",
                manifest.generation
            );
            return;
        }
        if let Some(c) = &control {
            let now = crate::auth::now_ms();
            let mut ev = ChampionInstalled::new(
                &project,
                &model,
                manifest.generation,
                &manifest.sha256,
                now,
            );
            let mut art = manifest.artifact_ref(None);
            if manifest.blob_key.is_none() {
                art.key = format!("{project}/{}", art.key);
            }
            ev.artifact = Some(art);
            ev.previous_generation = prev.as_ref().map(|(g, _)| *g);
            ev.previous_sha256 = prev.as_ref().map(|(_, s)| s.clone());
            ev.source = Some(manifest.source.clone());
            ev.host = std::env::var("HOSTNAME").ok();
            if let Err(e) = c.post_champion_installed(&ev) {
                eprintln!("watt mind {project}: ChampionInstalled: {e}");
            }
        }
        *prev = Some((manifest.generation, manifest.sha256.clone()));
    })
}
