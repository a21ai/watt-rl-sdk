//! Lock-free-style `HotPolicy<P>` wrapper around `ChampionStore` with graceful
//! schema-mismatch fallback so rolling-update pods never fail `/readyz`.

use std::path::Path;
use std::sync::{Arc, RwLock};
use watt_rl_sdk::ChampionStore;

/// Thread-safe hot-reloading policy handle shared across HTTP/RPC handlers.
pub struct HotPolicy<P> {
    inner: RwLock<Option<Arc<P>>>,
    gen: RwLock<u64>,
}

impl<P> Default for HotPolicy<P> {
    fn default() -> Self {
        Self {
            inner: RwLock::new(None),
            gen: RwLock::new(0),
        }
    }
}

impl<P> HotPolicy<P> {
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn new(initial: P) -> Self {
        Self {
            inner: RwLock::new(Some(Arc::new(initial))),
            gen: RwLock::new(0),
        }
    }

    /// Borrow the active champion (`None` falls back to cold-start heuristic safely).
    #[must_use]
    pub fn get(&self) -> Option<Arc<P>> {
        self.inner.read().ok().and_then(|g| g.clone())
    }

    /// Poll `store` for a newer champion generation and swap atomically if `loader` succeeds.
    /// On schema/shape mismatch, logs and keeps the current policy (never panics or breaks `/readyz`).
    pub fn poll_reload<F, E>(&self, store: &ChampionStore, loader: F) -> bool
    where
        F: Fn(&Path) -> Result<P, E>,
        E: std::fmt::Display,
    {
        let mut gen = match self.gen.write() {
            Ok(g) => g,
            Err(_) => return false,
        };
        let Some(path) = store.poll_reload(&mut gen) else {
            return false;
        };
        match loader(&path) {
            Ok(fresh) => {
                if let Ok(mut guard) = self.inner.write() {
                    *guard = Some(Arc::new(fresh));
                    return true;
                }
                false
            }
            Err(e) => {
                eprintln!(
                    "watt-client: skipping incompatible champion {} ({e}); keeping previous policy",
                    path.display()
                );
                false
            }
        }
    }
}
