//! Pit-of-Success Managed Inference Lifecycle (`ManagedEngine<C, I>`) & Canonical Telemetry
//! (`RlTelemetrySnapshot`) (`v0.7.4`).
//!
//! Collapses ~400 LOC of per-repo RL serving boilerplate (cold-start `0 -> 1` + hot-reload
//! `N -> N+1`, per-entity `MinGruState` map, `ObsMonitor` auto-loading, `DailyWt02Sink`
//! decision/reward logging, `RewardJoinMonitor`, and `/rl` JSON + Prometheus telemetry)
//! into one zero-dependency, `#![forbid(unsafe_code)]`, `0`-alloc hot-path container.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::marker::PhantomData;
use std::path::Path;

use crate::autoloop::ChampionStore;
use crate::engine::{EpisodeReset, VerifiedEngine, VerifiedPolicy};
use crate::guard::{FeatureCodec, OutputBound, WarmupReport};
use crate::introspect::{
    DecisionRing, DecisionTrace, HeadSummary, LineageLog, LiveMindSnapshot, ModelCard,
    DEFAULT_DECISION_RING_CAPACITY,
};
use crate::monitor::{
    DriftReport, ObsFingerprint, ObsFingerprintBuilder, ObsMonitor, RewardJoinMonitor,
    RewardJoinReport,
};
use crate::multihead::HeadKind;
use crate::policy::{fast_exp_neg_accurate, MinGruState, PolicyError};
use crate::tape::{
    encode_record_slices_with_seq, encode_record_slices_with_seq_probs,
    read_recent_wt02_records_filtered, record_flags, DailyWt02Sink, RecordKind, TapeRecordBuilder,
    TapeRecordRef,
};
use crate::ttc::LoopedStepConfig;

/// Canonical RL serving telemetry snapshot embedding `env!("CARGO_PKG_VERSION")`,
/// replacing per-repo `/rl` JSON structs and hardcoded version strings.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RlTelemetrySnapshot {
    pub sdk_version: String,
    pub loaded: bool,
    pub champion_generation: u64,
    pub schema_hash: u64,
    pub obs_dim: usize,
    pub total_steps: u64,
    pub active_entities: usize,
    pub reloads: u64,
    pub val_score: f32,
    pub last_warmup: WarmupReport,
    pub last_drift: DriftReport,
    pub reward_join: RewardJoinReport,
}

impl Default for RlTelemetrySnapshot {
    fn default() -> Self {
        Self {
            sdk_version: env!("CARGO_PKG_VERSION").to_string(),
            loaded: false,
            champion_generation: 0,
            schema_hash: 0,
            obs_dim: 0,
            total_steps: 0,
            active_entities: 0,
            reloads: 0,
            val_score: 0.0,
            last_warmup: WarmupReport::default(),
            last_drift: DriftReport::default(),
            reward_join: RewardJoinReport::default(),
        }
    }
}

impl RlTelemetrySnapshot {
    /// Zero-dependency canonical JSON representation for `/rl` or `/healthz` endpoints.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(512);
        let val_score = if self.val_score.is_finite() {
            self.val_score
        } else {
            0.0
        };
        let max_z = if self.last_drift.max_z_score.is_finite() {
            self.last_drift.max_z_score
        } else {
            0.0
        };
        let join_rate = if self.reward_join.joined_rate.is_finite() {
            self.reward_join.joined_rate
        } else {
            0.0
        };
        let worst_slot_json = if self.last_drift.worst_slot == u32::MAX {
            "null".to_string()
        } else {
            self.last_drift.worst_slot.to_string()
        };
        let _ = write!(
            &mut s,
            concat!(
                "{{\"sdk_version\":\"{}\",\"loaded\":{},\"champion_generation\":{},",
                "\"schema_hash\":\"0x{:016x}\",\"obs_dim\":{},\"total_steps\":{},",
                "\"active_entities\":{},\"reloads\":{},\"val_score\":{:.6},",
                "\"warmup\":{{\"replayed_steps\":{},\"skipped_steps\":{},\"sufficient\":{}}},",
                "\"drift\":{{\"samples_observed\":{},\"has_alarm\":{},\"nan_or_inf_slots\":{},",
                "\"dropout_slots\":{},\"unexpected_active_slots\":{},\"sigma_drift_slots\":{},",
                "\"max_z_score\":{:.4},\"worst_slot\":{}}},",
                "\"reward_join\":{{\"decisions_logged\":{},\"rewards_joined\":{},\"joined_rate\":{:.4}}}}}"
            ),
            self.sdk_version,
            self.loaded,
            self.champion_generation,
            self.schema_hash,
            self.obs_dim,
            self.total_steps,
            self.active_entities,
            self.reloads,
            val_score,
            self.last_warmup.steps_replayed,
            self.last_warmup.steps_skipped,
            self.last_warmup.is_warm,
            self.last_drift.samples_observed,
            self.last_drift.has_alarm(),
            self.last_drift.nan_or_inf_slots,
            self.last_drift.dropout_slots,
            self.last_drift.unexpected_active_slots,
            self.last_drift.sigma_drift_slots,
            max_z,
            worst_slot_json,
            self.reward_join.decisions_logged,
            self.reward_join.rewards_joined,
            join_rate,
        );
        s
    }

    /// Canonical Prometheus text exposition metrics with the caller's `prefix`
    /// (e.g. `"watt_rl"` → `watt_rl_loaded`, `watt_rl_drift_alarm`, `watt_rl_info{...}`).
    #[must_use]
    pub fn to_prometheus(&self, prefix: &str) -> String {
        let p = prefix.trim_end_matches('_');
        let mut s = String::with_capacity(768);
        let val_score = if self.val_score.is_finite() {
            self.val_score
        } else {
            0.0
        };
        let max_z = if self.last_drift.max_z_score.is_finite() {
            self.last_drift.max_z_score
        } else {
            0.0
        };
        let join_rate = if self.reward_join.joined_rate.is_finite() {
            self.reward_join.joined_rate
        } else {
            0.0
        };
        let _ = writeln!(
            &mut s,
            "{p}_info{{sdk_version=\"{}\",schema_hash=\"0x{:016x}\"}} 1",
            self.sdk_version, self.schema_hash
        );
        let _ = writeln!(&mut s, "{p}_loaded {}", u8::from(self.loaded));
        let _ = writeln!(
            &mut s,
            "{p}_champion_generation {}",
            self.champion_generation
        );
        let _ = writeln!(&mut s, "{p}_obs_dim {}", self.obs_dim);
        let _ = writeln!(&mut s, "{p}_total_steps {}", self.total_steps);
        let _ = writeln!(&mut s, "{p}_active_entities {}", self.active_entities);
        let _ = writeln!(&mut s, "{p}_reloads_total {}", self.reloads);
        let _ = writeln!(&mut s, "{p}_val_score {val_score:.6}");
        let _ = writeln!(
            &mut s,
            "{p}_warmup_replayed_steps {}",
            self.last_warmup.steps_replayed
        );
        let _ = writeln!(
            &mut s,
            "{p}_drift_alarm {}",
            u8::from(self.last_drift.has_alarm())
        );
        let _ = writeln!(&mut s, "{p}_drift_max_z_score {max_z:.4}");
        let _ = writeln!(
            &mut s,
            "{p}_drift_dropout_slots {}",
            self.last_drift.dropout_slots
        );
        let _ = writeln!(
            &mut s,
            "{p}_drift_nan_slots {}",
            self.last_drift.nan_or_inf_slots
        );
        let _ = writeln!(
            &mut s,
            "{p}_decisions_logged_total {}",
            self.reward_join.decisions_logged
        );
        let _ = writeln!(
            &mut s,
            "{p}_rewards_joined_total {}",
            self.reward_join.rewards_joined
        );
        let _ = writeln!(&mut s, "{p}_reward_join_rate {join_rate:.4}");
        s
    }
}

/// Output returned by [`ManagedEngine::step_or_cold_start`] and [`ManagedEngine::step_keyed`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ManagedStepResult {
    /// Monotonic decision sequence ID stamped into the `WT02` record for exact
    /// [`ManagedEngine::log_correlated_reward`] joins.
    pub decision_seq: u64,
    /// `true` if no champion policy is loaded yet (cold-start fallback logged to `WT02`).
    pub cold_start: bool,
    /// Number of action slots written into `out_actions`.
    pub actions_written: usize,
    /// Live observation drift report for this step (`DriftReport::default()` during cold-start).
    pub drift: DriftReport,
}

/// Single pit-of-success wrapper owning `Option<VerifiedEngine<C, I>>`, [`ChampionStore`],
/// `Option<DailyWt02Sink>`, `Option<ObsMonitor>`, [`RewardJoinMonitor`], [`EpisodeReset`],
/// and a per-entity `HashMap<u64, MinGruState>` cleared automatically on hot-reload.
pub struct ManagedEngine<C, I>
where
    C: FeatureCodec<I> + Clone,
{
    engine: Option<VerifiedEngine<C, I>>,
    store: ChampionStore,
    codec: C,
    bounds: Vec<OutputBound>,
    stream_id: u8,
    tenant_id: u32,
    reset_policy: EpisodeReset,
    sink: Option<DailyWt02Sink>,
    obs_monitor: Option<ObsMonitor>,
    reward_join: RewardJoinMonitor,
    entity_states: HashMap<u64, MinGruState>,
    obs_buf: Vec<f32>,
    last_obs_in_engine: bool,
    wt02_buf: Vec<u8>,
    decision_ring: Option<DecisionRing>,
    model_card: Option<ModelCard>,
    lineage_log: Option<LineageLog>,
    prev_hidden_buf: Vec<f32>,
    logits_scratch: Vec<f32>,
    /// Primary-head softmax of the last [`Self::step_keyed`] (`probs_scratch[..probs_len]`).
    probs_scratch: Vec<f32>,
    probs_len: usize,
    head_summaries_scratch: Vec<HeadSummary>,
    next_seq: u64,
    total_steps: u64,
    reloads: u64,
    last_drift: DriftReport,
    last_warmup: WarmupReport,
    looped_cfg: Option<LoopedStepConfig>,
    _ctx: PhantomData<fn(&I)>,
}

impl<C, I> ManagedEngine<C, I>
where
    C: FeatureCodec<I> + Clone,
{
    /// Create a new [`ManagedEngine`] starting in cold-start mode (`engine = None`).
    /// Call [`Self::poll_reload_wt02`] on boot and periodically to load/hot-reload champions.
    #[must_use]
    pub fn new(
        store: ChampionStore,
        codec: C,
        bounds: Vec<OutputBound>,
        stream_id: u8,
        reset_policy: EpisodeReset,
    ) -> Self {
        Self {
            engine: None,
            store,
            codec,
            bounds,
            stream_id,
            tenant_id: 0,
            reset_policy,
            sink: None,
            obs_monitor: None,
            reward_join: RewardJoinMonitor::new(),
            entity_states: HashMap::new(),
            obs_buf: vec![0.0; C::OBS_DIM],
            last_obs_in_engine: false,
            wt02_buf: Vec::with_capacity(64 + C::OBS_DIM * 4 + 256),
            decision_ring: None,
            model_card: None,
            lineage_log: None,
            prev_hidden_buf: Vec::new(),
            logits_scratch: Vec::with_capacity(64),
            probs_scratch: Vec::with_capacity(64),
            probs_len: 0,
            head_summaries_scratch: Vec::with_capacity(16),
            next_seq: 1,
            total_steps: 0,
            reloads: 0,
            last_drift: DriftReport::default(),
            last_warmup: WarmupReport::default(),
            looped_cfg: None,
            _ctx: PhantomData,
        }
    }

    /// Configure a fixed recurrent loop depth (`1..=8`) honored by [`Self::step_keyed`] and
    /// [`Self::step_or_cold_start`] (matches `watt-train --loops <N>` with `0` heap allocations).
    ///
    /// When unset (`None`), `ManagedEngine` automatically honors any `loops > 1` stamped in the
    /// loaded checkpoint's `WMD1` footer (`PolicyMetadata::with_loops`).
    #[inline]
    #[must_use]
    pub const fn with_loops(mut self, loops: u8) -> Self {
        self.looped_cfg = if loops <= 1 {
            None
        } else {
            Some(LoopedStepConfig::fixed(loops))
        };
        self
    }

    /// Configure adaptive or fixed [`LoopedStepConfig`] honored by [`Self::step_keyed`] and
    /// [`Self::step_or_cold_start`] (`0` heap allocations).
    #[inline]
    #[must_use]
    pub const fn with_looped_config(mut self, cfg: LoopedStepConfig) -> Self {
        self.looped_cfg = Some(cfg);
        self
    }

    /// Update fixed recurrent loop depth (`1..=8`) at runtime.
    #[inline]
    pub fn set_loops(&mut self, loops: u8) {
        self.looped_cfg = if loops <= 1 {
            None
        } else {
            Some(LoopedStepConfig::fixed(loops))
        };
    }

    /// Update [`LoopedStepConfig`] at runtime (`None` reverts to checkpoint `WMD1` `loops`).
    #[inline]
    pub fn set_looped_config(&mut self, cfg: Option<LoopedStepConfig>) {
        self.looped_cfg = cfg;
    }

    #[inline]
    fn resolve_looped_cfg(
        configured: Option<LoopedStepConfig>,
        meta_loops: u8,
    ) -> Option<LoopedStepConfig> {
        if let Some(cfg) = configured {
            return (cfg.max_loops > 1).then_some(cfg);
        }
        (meta_loops > 1).then(|| LoopedStepConfig::fixed(meta_loops))
    }

    #[inline]
    #[must_use]
    pub const fn with_tenant_id(mut self, tenant_id: u32) -> Self {
        self.tenant_id = tenant_id;
        self
    }

    #[inline]
    #[must_use]
    pub fn with_wt02_sink(mut self, sink: DailyWt02Sink) -> Self {
        self.sink = Some(sink);
        self
    }

    #[inline]
    #[must_use]
    pub fn with_obs_monitor(mut self, monitor: ObsMonitor) -> Self {
        self.obs_monitor = Some(monitor);
        self
    }

    #[inline]
    pub fn attach_obs_monitor(&mut self, monitor: ObsMonitor) {
        self.obs_monitor = Some(monitor);
    }

    /// Enable the zero-allocation Live Mind [`DecisionRing`] with custom `capacity`.
    #[inline]
    #[must_use]
    pub fn with_decision_ring(mut self, capacity: usize) -> Self {
        self.decision_ring = Some(DecisionRing::new(capacity));
        self
    }

    /// Enable the zero-allocation Live Mind [`DecisionRing`] with default capacity (`64`).
    #[inline]
    #[must_use]
    pub fn with_default_decision_ring(self) -> Self {
        self.with_decision_ring(DEFAULT_DECISION_RING_CAPACITY)
    }

    /// Attach a self-describing [`ModelCard`] for `/rl/mind` introspection.
    #[inline]
    #[must_use]
    pub fn with_model_card(mut self, card: ModelCard) -> Self {
        self.model_card = Some(card);
        self
    }

    /// Attach an append-only [`LineageLog`] (`lineage.jsonl`) for `/rl/mind` introspection.
    #[inline]
    #[must_use]
    pub fn with_lineage_log(mut self, log: LineageLog) -> Self {
        self.lineage_log = Some(log);
        self
    }

    #[inline]
    #[must_use]
    pub fn decision_ring(&self) -> Option<&DecisionRing> {
        self.decision_ring.as_ref()
    }

    /// Seed `store.champion_path()` atomically from embedded fallback bytes ONLY if no champion
    /// file exists on disk yet (so newer promoted champions are never overwritten).
    pub fn seed_if_missing(&self, fallback_bytes: &[u8]) -> io::Result<bool> {
        let champ = self.store.champion_path();
        if champ.exists() || fallback_bytes.is_empty() {
            return Ok(false);
        }
        crate::autoloop::atomic_write_bytes(&champ, fallback_bytes)?;
        Ok(true)
    }

    /// Builder variant of [`Self::seed_if_missing`] for 1-line `include_bytes!(...)` fallback setup.
    pub fn with_fallback_bytes(self, fallback_bytes: &[u8]) -> io::Result<Self> {
        let _ = self.seed_if_missing(fallback_bytes)?;
        Ok(self)
    }

    /// Zero-allocation borrow of the most recently encoded observation vector from
    /// [`Self::step_or_cold_start`] or [`Self::step_keyed`] (avoids double-encoding for UI ring buffers).
    #[inline]
    #[must_use]
    pub fn last_obs(&self) -> &[f32] {
        if self.last_obs_in_engine {
            if let Some(eng) = self.engine.as_ref() {
                return eng.last_obs();
            }
        }
        &self.obs_buf
    }

    #[inline]
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.engine.is_some()
    }

    #[inline]
    #[must_use]
    pub fn engine(&self) -> Option<&VerifiedEngine<C, I>> {
        self.engine.as_ref()
    }

    #[inline]
    #[must_use]
    pub fn engine_mut(&mut self) -> Option<&mut VerifiedEngine<C, I>> {
        self.engine.as_mut()
    }

    #[inline]
    #[must_use]
    pub fn store(&self) -> &ChampionStore {
        &self.store
    }

    #[inline]
    #[must_use]
    pub fn reward_join(&self) -> &RewardJoinMonitor {
        &self.reward_join
    }

    #[inline]
    pub fn flush_sink(&mut self) -> io::Result<()> {
        if let Some(sink) = self.sink.as_mut() {
            sink.flush()?;
        }
        Ok(())
    }

    /// Lazily handles BOTH cold-start `0 -> 1` and hot-reload `N -> N+1` (`0` disk reads or
    /// heap allocations when already loaded and `ChampionStore::poll_reload()` is unchanged).
    ///
    /// On load/reload:
    /// - Reads recent `WT02` records from `wt02_dir` and warms `MinGruState`.
    /// - Clears per-entity `entity_states` so stale hidden activations never carry across weights.
    /// - Auto-builds/reloads [`ObsMonitor`] from `obs_fingerprint.wfp1` (checked next to the
    ///   champion or inside `wt02_dir`) or directly from recent matching `WT02` records — never
    ///   attaching an empty `samples == 0` monitor.
    pub fn poll_reload_wt02(
        &mut self,
        wt02_dir: impl AsRef<Path>,
        min_warmup_steps: usize,
    ) -> Result<bool, PolicyError> {
        let wt02_dir = wt02_dir.as_ref();
        let max_records = min_warmup_steps.max(64);
        let stream_filter = Some(u16::from(self.stream_id));
        let obs_dim_filter = Some(C::OBS_DIM);

        if let Some(eng) = self.engine.as_mut() {
            let mut loaded_recs: Option<Vec<Vec<u8>>> = None;
            let reloaded = eng.poll_reload_wt02_with(
                &self.store,
                || {
                    let recs = read_recent_wt02_records_filtered(
                        wt02_dir,
                        max_records,
                        stream_filter,
                        obs_dim_filter,
                    )
                    .unwrap_or_default();
                    loaded_recs = Some(recs.clone());
                    recs
                },
                min_warmup_steps,
            )?;
            if let Some(warmup) = reloaded {
                self.entity_states.clear();
                self.last_warmup = warmup;
                self.reloads += 1;
                let h_len = eng.policy().hidden() * eng.policy().num_layers();
                let max_act = max_policy_actions(eng.policy());
                self.prev_hidden_buf.resize(h_len, 0.0);
                if self.logits_scratch.len() < max_act {
                    self.logits_scratch.resize(max_act, 0.0);
                }
                if self.probs_scratch.len() < max_act {
                    self.probs_scratch.resize(max_act, 0.0);
                }
                self.reload_obs_monitor(wt02_dir, loaded_recs.as_deref().unwrap_or(&[]));
                return Ok(true);
            }
            return Ok(false);
        }

        // Cold-start `0 -> 1`: check if a champion exists on disk yet.
        let champ_path = self.store.champion_path();
        if !champ_path.exists() {
            return Ok(false);
        }
        let recs =
            read_recent_wt02_records_filtered(wt02_dir, max_records, stream_filter, obs_dim_filter)
                .unwrap_or_default();
        let mut eng = VerifiedEngine::load_from_store_and_warmup(
            &self.store,
            self.codec.clone(),
            self.bounds.clone(),
            self.stream_id,
            self.reset_policy,
            std::iter::empty::<(u8, &[f32])>(),
            0,
        )?;
        let warmup = eng.warmup_from_wt02(recs.iter().map(Vec::as_slice), min_warmup_steps);
        self.last_warmup = warmup;
        self.entity_states.clear();
        self.reloads += 1;
        let h_len = eng.policy().hidden() * eng.policy().num_layers();
        let max_act = max_policy_actions(eng.policy());
        self.prev_hidden_buf.resize(h_len, 0.0);
        if self.logits_scratch.len() < max_act {
            self.logits_scratch.resize(max_act, 0.0);
        }
        if self.probs_scratch.len() < max_act {
            self.probs_scratch.resize(max_act, 0.0);
        }
        self.reload_obs_monitor(wt02_dir, &recs);
        self.engine = Some(eng);
        Ok(true)
    }

    fn reload_obs_monitor(&mut self, wt02_dir: &Path, recent_recs: &[Vec<u8>]) {
        // 1. Prefer explicit `obs_fingerprint.wfp1` next to champion or in wt02_dir.
        let store_fp = self
            .store
            .champion_path()
            .parent()
            .map(|p| p.join("obs_fingerprint.wfp1"));
        let wt02_fp = wt02_dir.join("obs_fingerprint.wfp1");
        for candidate in store_fp.into_iter().chain(std::iter::once(wt02_fp)) {
            if let Ok(raw) = fs::read(&candidate) {
                if let Some(fp) = ObsFingerprint::from_bytes(&raw) {
                    if fp.samples > 0 && fp.obs_dim == C::OBS_DIM {
                        self.obs_monitor = Some(ObsMonitor::new(fp));
                        return;
                    }
                }
            }
        }
        // 2. Otherwise build fingerprint from recent matching WT02 records (only if samples > 0).
        if !recent_recs.is_empty() {
            let mut builder = ObsFingerprintBuilder::new(C::OBS_DIM, C::schema_hash());
            let mut tmp = vec![0.0f32; C::OBS_DIM];
            let expected_stream = u16::from(self.stream_id);
            let expected_schema = C::schema_hash();
            for raw in recent_recs {
                let Ok(rec) = TapeRecordRef::decode(raw) else {
                    continue;
                };
                if rec.kind != RecordKind::Decision && rec.kind != RecordKind::Event {
                    continue;
                }
                if rec.stream_id != expected_stream || rec.num_features() != C::OBS_DIM {
                    continue;
                }
                if rec.schema_hash() != 0 && rec.schema_hash() != expected_schema {
                    continue;
                }
                rec.copy_features_into(&mut tmp);
                builder.push(&tmp);
            }
            let fp = builder.finish();
            if fp.samples > 0 {
                self.obs_monitor = Some(ObsMonitor::new(fp));
            }
        }
    }

    /// Execute one single-carrier inference step (`0` heap allocs), or gracefully encode & log
    /// a cold-start `WT02` decision when no champion is loaded yet.
    ///
    /// When loaded, decodes greedy actions into `out_actions`. During cold-start, leaves
    /// `out_actions` untouched so the caller's heuristic fallback actions are logged directly
    /// into the `DailyWt02Sink` for bootstrapping training data.
    pub fn step_or_cold_start(
        &mut self,
        ctx: &I,
        entity_id: u64,
        ts_ms: i64,
        out_actions: &mut [i32],
    ) -> ManagedStepResult {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.total_steps += 1;
        self.probs_len = 0;

        if let Some(eng) = self.engine.as_mut() {
            self.last_obs_in_engine = true;
            let track_ring = self.decision_ring.is_some();
            if track_ring && self.prev_hidden_buf.len() == eng.state().hidden.len() {
                self.prev_hidden_buf.copy_from_slice(&eng.state().hidden);
            }
            if let Some(lcfg) = Self::resolve_looped_cfg(self.looped_cfg, eng.meta().loops()) {
                let _ = eng.step_looped(ctx, ts_ms, Some(entity_id), lcfg);
            } else {
                let _ = eng.step(ctx, ts_ms, Some(entity_id));
            }
            let written = decode_greedy_actions(eng.policy(), eng.state(), out_actions);
            let (drift, top_drivers) = if let Some(mon) = self.obs_monitor.as_mut() {
                if track_ring {
                    let (d, drv) = mon.observe_with_drivers(eng.last_obs());
                    self.last_drift = d;
                    (d, drv)
                } else {
                    let d = mon.observe(eng.last_obs());
                    self.last_drift = d;
                    (d, [(u16::MAX, 0.0, 0.0); 5])
                }
            } else {
                (DriftReport::default(), [(u16::MAX, 0.0, 0.0); 5])
            };
            if let Some(ring) = self.decision_ring.as_mut() {
                let state_delta = l2_diff(&self.prev_hidden_buf, &eng.state().hidden);
                compute_head_summaries(
                    eng.policy(),
                    eng.state(),
                    &mut self.logits_scratch,
                    &mut self.head_summaries_scratch,
                );
                ring.record_in_place(
                    ts_ms.max(0) as u64,
                    seq,
                    Some(entity_id),
                    &self.head_summaries_scratch,
                    top_drivers,
                    state_delta,
                );
            }
            if let Some(sink) = self.sink.as_mut() {
                if encode_record_slices_with_seq(
                    RecordKind::Decision,
                    0,
                    ts_ms,
                    self.tenant_id,
                    u16::from(self.stream_id),
                    C::schema_hash(),
                    seq,
                    eng.last_obs(),
                    &out_actions[..written],
                    &eng.state().hidden,
                    0.0,
                    &mut self.wt02_buf,
                )
                .is_ok()
                {
                    let _ = sink.append_raw(ts_ms, &self.wt02_buf);
                }
            }
            self.reward_join.record_decision();
            ManagedStepResult {
                decision_seq: seq,
                cold_start: false,
                actions_written: written,
                drift,
            }
        } else {
            self.last_obs_in_engine = false;
            self.obs_buf.fill(0.0);
            self.codec.encode(ctx, &mut self.obs_buf);
            if let Some(sink) = self.sink.as_mut() {
                if encode_record_slices_with_seq(
                    RecordKind::Decision,
                    record_flags::SHADOW,
                    ts_ms,
                    self.tenant_id,
                    u16::from(self.stream_id),
                    C::schema_hash(),
                    seq,
                    &self.obs_buf,
                    out_actions,
                    &[],
                    0.0,
                    &mut self.wt02_buf,
                )
                .is_ok()
                {
                    let _ = sink.append_raw(ts_ms, &self.wt02_buf);
                }
            }
            self.reward_join.record_decision();
            ManagedStepResult {
                decision_seq: seq,
                cold_start: true,
                actions_written: 0,
                drift: DriftReport::default(),
            }
        }
    }

    /// Adaptive looped depth variant of [`Self::step_or_cold_start`] (`0` heap allocations).
    ///
    /// When a champion is loaded, runs `1..=cfg.max_loops` internal recurrent refinement ticks
    /// via [`VerifiedEngine::step_looped`] until the primary discrete head's softmax margin
    /// exceeds `cfg.margin_threshold`, records into `DecisionRing` & `WT02` sink, and returns
    /// `(ManagedStepResult, Some(LoopedStepReport))`. Falls back to cold-start shadow logging
    /// (`(ManagedStepResult { cold_start: true, .. }, None)`) before the first champion exists.
    pub fn step_looped(
        &mut self,
        ctx: &I,
        ts_ms: i64,
        entity_id: u64,
        cfg: crate::ttc::LoopedStepConfig,
        out_actions: &mut [i32],
    ) -> (ManagedStepResult, Option<crate::ttc::LoopedStepReport>) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.total_steps += 1;
        self.probs_len = 0;

        if let Some(eng) = self.engine.as_mut() {
            self.last_obs_in_engine = true;
            let track_ring = self.decision_ring.is_some();
            if track_ring && self.prev_hidden_buf.len() == eng.state().hidden.len() {
                self.prev_hidden_buf.copy_from_slice(&eng.state().hidden);
            }
            let (_did_reset, loop_report) = eng.step_looped(ctx, ts_ms, Some(entity_id), cfg);
            let written = decode_greedy_actions(eng.policy(), eng.state(), out_actions);
            let (drift, top_drivers) = if let Some(mon) = self.obs_monitor.as_mut() {
                if track_ring {
                    let (d, drv) = mon.observe_with_drivers(eng.last_obs());
                    self.last_drift = d;
                    (d, drv)
                } else {
                    let d = mon.observe(eng.last_obs());
                    self.last_drift = d;
                    (d, [(u16::MAX, 0.0, 0.0); 5])
                }
            } else {
                (DriftReport::default(), [(u16::MAX, 0.0, 0.0); 5])
            };
            if let Some(ring) = self.decision_ring.as_mut() {
                let state_delta = l2_diff(&self.prev_hidden_buf, &eng.state().hidden);
                compute_head_summaries(
                    eng.policy(),
                    eng.state(),
                    &mut self.logits_scratch,
                    &mut self.head_summaries_scratch,
                );
                ring.record_in_place(
                    ts_ms.max(0) as u64,
                    seq,
                    Some(entity_id),
                    &self.head_summaries_scratch,
                    top_drivers,
                    state_delta,
                );
            }
            if let Some(sink) = self.sink.as_mut() {
                if encode_record_slices_with_seq(
                    RecordKind::Decision,
                    0,
                    ts_ms,
                    self.tenant_id,
                    u16::from(self.stream_id),
                    C::schema_hash(),
                    seq,
                    eng.last_obs(),
                    &out_actions[..written],
                    &eng.state().hidden,
                    0.0,
                    &mut self.wt02_buf,
                )
                .is_ok()
                {
                    let _ = sink.append_raw(ts_ms, &self.wt02_buf);
                }
            }
            self.reward_join.record_decision();
            (
                ManagedStepResult {
                    decision_seq: seq,
                    cold_start: false,
                    actions_written: written,
                    drift,
                },
                Some(loop_report),
            )
        } else {
            self.last_obs_in_engine = false;
            self.obs_buf.fill(0.0);
            self.codec.encode(ctx, &mut self.obs_buf);
            if let Some(sink) = self.sink.as_mut() {
                if encode_record_slices_with_seq(
                    RecordKind::Decision,
                    record_flags::SHADOW,
                    ts_ms,
                    self.tenant_id,
                    u16::from(self.stream_id),
                    C::schema_hash(),
                    seq,
                    &self.obs_buf,
                    out_actions,
                    &[],
                    0.0,
                    &mut self.wt02_buf,
                )
                .is_ok()
                {
                    let _ = sink.append_raw(ts_ms, &self.wt02_buf);
                }
            }
            self.reward_join.record_decision();
            (
                ManagedStepResult {
                    decision_seq: seq,
                    cold_start: true,
                    actions_written: 0,
                    drift: DriftReport::default(),
                },
                None,
            )
        }
    }

    /// Execute one per-entity recurrent step backed by an internal `HashMap<u64, MinGruState>`
    /// (cleared automatically on hot-reload; `0` heap allocs once `entity_id` is present).
    ///
    /// Eliminates manual `mem::swap` state-swapping boilerplate for multi-entity services.
    pub fn step_keyed(
        &mut self,
        entity_id: u64,
        ctx: &I,
        ts_ms: i64,
        out_actions: &mut [i32],
    ) -> ManagedStepResult {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.total_steps += 1;
        self.probs_len = 0;

        self.last_obs_in_engine = false;
        self.obs_buf.fill(0.0);
        self.codec.encode(ctx, &mut self.obs_buf);

        if let Some(eng) = self.engine.as_ref() {
            let policy = eng.policy();
            let state = self
                .entity_states
                .entry(entity_id)
                .or_insert_with(|| policy.new_state());
            let track_ring = self.decision_ring.is_some();
            if track_ring && self.prev_hidden_buf.len() == state.hidden.len() {
                self.prev_hidden_buf.copy_from_slice(&state.hidden);
            }
            if let Some(lcfg) = Self::resolve_looped_cfg(self.looped_cfg, eng.meta().loops()) {
                let _ = policy.step_looped(&self.obs_buf, state, lcfg, &mut self.logits_scratch);
            } else {
                policy.step_trunk(&self.obs_buf, state);
            }
            let written = decode_greedy_actions(policy, state, out_actions);
            self.probs_len = primary_softmax(policy, state, &mut self.probs_scratch);
            let drift = if let Some(mon) = self.obs_monitor.as_mut() {
                let d = mon.observe(&self.obs_buf);
                self.last_drift = d;
                d
            } else {
                DriftReport::default()
            };
            if let Some(ring) = self.decision_ring.as_mut() {
                let state_delta = l2_diff(&self.prev_hidden_buf, &state.hidden);
                compute_head_summaries(
                    policy,
                    state,
                    &mut self.logits_scratch,
                    &mut self.head_summaries_scratch,
                );
                let top_drivers = self
                    .obs_monitor
                    .as_ref()
                    .map_or([(u16::MAX, 0.0, 0.0); 5], |m| m.top_drivers(&self.obs_buf));
                ring.record_in_place(
                    ts_ms.max(0) as u64,
                    seq,
                    Some(entity_id),
                    &self.head_summaries_scratch,
                    top_drivers,
                    state_delta,
                );
            }
            if let Some(sink) = self.sink.as_mut() {
                if encode_record_slices_with_seq_probs(
                    RecordKind::Decision,
                    0,
                    ts_ms,
                    self.tenant_id,
                    u16::from(self.stream_id),
                    C::schema_hash(),
                    seq,
                    &self.obs_buf,
                    &out_actions[..written],
                    &state.hidden,
                    &self.probs_scratch[..self.probs_len],
                    0.0,
                    &mut self.wt02_buf,
                )
                .is_ok()
                {
                    let _ = sink.append_raw(ts_ms, &self.wt02_buf);
                }
            }
            self.reward_join.record_decision();
            ManagedStepResult {
                decision_seq: seq,
                cold_start: false,
                actions_written: written,
                drift,
            }
        } else {
            if let Some(sink) = self.sink.as_mut() {
                if encode_record_slices_with_seq(
                    RecordKind::Decision,
                    record_flags::SHADOW,
                    ts_ms,
                    self.tenant_id,
                    u16::from(self.stream_id),
                    C::schema_hash(),
                    seq,
                    &self.obs_buf,
                    out_actions,
                    &[],
                    0.0,
                    &mut self.wt02_buf,
                )
                .is_ok()
                {
                    let _ = sink.append_raw(ts_ms, &self.wt02_buf);
                }
            }
            self.reward_join.record_decision();
            ManagedStepResult {
                decision_seq: seq,
                cold_start: true,
                actions_written: 0,
                drift: DriftReport::default(),
            }
        }
    }

    /// Primary-head softmax probabilities computed by the last [`Self::step_keyed`] from the
    /// same logits its greedy argmax used (`0` allocations). Empty during cold-start, when the
    /// primary head is not a discrete head with `>= 2` choices, or after any other step method.
    #[inline]
    #[must_use]
    pub fn last_probs(&self) -> &[f32] {
        &self.probs_scratch[..self.probs_len]
    }

    /// Log the action actually executed for `decision_seq` (e.g. after the caller's safety
    /// shield overrode the policy's greedy action) as a [`RecordKind::AppliedAction`] record
    /// on the owned [`DailyWt02Sink`] (`0` allocations once the scratch buffer is warm).
    ///
    /// Logging only: it never touches policy state. No-op without a sink.
    pub fn log_applied_action(
        &mut self,
        decision_seq: u64,
        ts_ms: i64,
        applied: &[i32],
    ) -> io::Result<()> {
        let Some(sink) = self.sink.as_mut() else {
            return Ok(());
        };
        TapeRecordBuilder::new(RecordKind::AppliedAction, ts_ms)
            .tenant(self.tenant_id)
            .stream(u16::from(self.stream_id))
            .schema_hash(C::schema_hash())
            .actions(applied)
            .decision_seq(decision_seq)
            .encode_into(&mut self.wt02_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        sink.append_raw(ts_ms, &self.wt02_buf)
    }

    /// Log a delayed realized reward correlated to `decision_seq` directly onto the owned
    /// [`DailyWt02Sink`] and increment [`RewardJoinMonitor`] (retires `ShadowLogger`).
    #[inline]
    pub fn log_correlated_reward(
        &mut self,
        decision_seq: u64,
        ts_ms: i64,
        reward: f32,
        done: bool,
    ) -> io::Result<()> {
        if let Some(sink) = self.sink.as_mut() {
            sink.append_correlated_reward(
                ts_ms,
                self.tenant_id,
                u16::from(self.stream_id),
                decision_seq,
                reward,
                done,
            )?;
        }
        if let Some(ring) = self.decision_ring.as_mut() {
            ring.stamp_outcome(decision_seq, reward);
        }
        self.reward_join.record_reward_joined();
        Ok(())
    }

    /// Stateless What-If simulation: clones the live `MinGruState` (NEVER mutates production
    /// state!), applies `(slot, value)` feature overrides onto `base_obs`, runs one forward step,
    /// and returns the resulting [`DecisionTrace`].
    pub fn simulate_what_if(
        &self,
        entity_id: Option<u64>,
        base_obs: &[f32],
        overrides: &[(usize, f32)],
    ) -> Result<DecisionTrace, PolicyError> {
        let eng = self.engine.as_ref().ok_or_else(|| {
            PolicyError::InvalidShape(
                "ManagedEngine has no loaded policy for simulate_what_if".into(),
            )
        })?;
        let policy = eng.policy();
        let obs_dim = policy.obs_dim();
        if base_obs.len() < obs_dim {
            return Err(PolicyError::InvalidShape(format!(
                "simulate_what_if base_obs len {} < obs_dim {obs_dim}",
                base_obs.len()
            )));
        }
        let mut obs = base_obs[..obs_dim].to_vec();
        for &(slot, val) in overrides {
            if slot < obs_dim {
                obs[slot] = val;
            }
        }
        let mut cloned_state = match entity_id.and_then(|eid| self.entity_states.get(&eid)) {
            Some(st) => st.clone(),
            None => eng.state().clone(),
        };
        let prev_hidden = cloned_state.hidden.clone();
        policy.step_trunk(&obs, &mut cloned_state);
        let state_delta = l2_diff(&prev_hidden, &cloned_state.hidden);
        let mut logits_buf = vec![0.0f32; max_policy_actions(policy)];
        let mut head_summaries = Vec::with_capacity(16);
        compute_head_summaries(policy, &cloned_state, &mut logits_buf, &mut head_summaries);
        let top_drivers = self
            .obs_monitor
            .as_ref()
            .map_or([(u16::MAX, 0.0, 0.0); 5], |m| m.top_drivers(&obs));
        Ok(DecisionTrace {
            ts_ms: 0,
            decision_seq: 0,
            entity_id,
            head_summaries,
            top_drivers,
            state_delta,
            outcome: None,
        })
    }

    /// Stateless multi-step forward projection: clones the live `MinGruState` once (NEVER mutates
    /// production state!), rolls it forward across `obs_steps`, and returns all `N` [`DecisionTrace`]s.
    pub fn project_forward(
        &self,
        entity_id: Option<u64>,
        obs_steps: &[&[f32]],
    ) -> Result<Vec<DecisionTrace>, PolicyError> {
        let eng = self.engine.as_ref().ok_or_else(|| {
            PolicyError::InvalidShape(
                "ManagedEngine has no loaded policy for project_forward".into(),
            )
        })?;
        let policy = eng.policy();
        let obs_dim = policy.obs_dim();
        let mut cloned_state = match entity_id.and_then(|eid| self.entity_states.get(&eid)) {
            Some(st) => st.clone(),
            None => eng.state().clone(),
        };
        let mut prev_hidden = cloned_state.hidden.clone();
        let mut logits_buf = vec![0.0f32; max_policy_actions(policy)];
        let mut out = Vec::with_capacity(obs_steps.len());

        for (step_idx, &obs) in obs_steps.iter().enumerate() {
            if obs.len() < obs_dim {
                return Err(PolicyError::InvalidShape(format!(
                    "project_forward step {step_idx} obs len {} < obs_dim {obs_dim}",
                    obs.len()
                )));
            }
            prev_hidden.copy_from_slice(&cloned_state.hidden);
            policy.step_trunk(&obs[..obs_dim], &mut cloned_state);
            let state_delta = l2_diff(&prev_hidden, &cloned_state.hidden);
            let mut head_summaries = Vec::with_capacity(16);
            compute_head_summaries(policy, &cloned_state, &mut logits_buf, &mut head_summaries);
            let top_drivers = self
                .obs_monitor
                .as_ref()
                .map_or([(u16::MAX, 0.0, 0.0); 5], |m| {
                    m.top_drivers(&obs[..obs_dim])
                });
            out.push(DecisionTrace {
                ts_ms: 0,
                decision_seq: step_idx as u64,
                entity_id,
                head_summaries,
                top_drivers,
                state_delta,
                outcome: None,
            });
        }
        Ok(out)
    }

    /// Build a complete [`LiveMindSnapshot`] bundling telemetry, recent [`DecisionTrace`]s,
    /// optional [`ModelCard`], and up to `lineage_limit` recent [`crate::LineageEntry`] records.
    #[must_use]
    pub fn live_mind_snapshot(&self, lineage_limit: usize) -> LiveMindSnapshot {
        let lineage = self
            .lineage_log
            .as_ref()
            .and_then(|log| log.read_recent(lineage_limit).ok())
            .unwrap_or_default();
        let recent_traces = self
            .decision_ring
            .as_ref()
            .map(DecisionRing::recent)
            .unwrap_or_default();
        LiveMindSnapshot {
            telemetry: self.telemetry_snapshot(),
            recent_traces,
            model_card: self.model_card.clone(),
            lineage,
        }
    }

    /// Zero-dependency JSON payload for `/rl/mind` combining telemetry, recent traces,
    /// model card, and recent champion lineage (last `32` entries).
    #[must_use]
    pub fn live_mind_json(&self) -> String {
        self.live_mind_snapshot(32).to_json()
    }

    /// Build a canonical [`RlTelemetrySnapshot`] embedding `env!("CARGO_PKG_VERSION")`.
    #[must_use]
    pub fn telemetry_snapshot(&self) -> RlTelemetrySnapshot {
        let (loaded, gen, val_score) = match self.engine.as_ref() {
            Some(eng) => (true, self.store.champion_generation(), eng.meta().val_score),
            None => (false, self.store.champion_generation(), 0.0),
        };
        RlTelemetrySnapshot {
            sdk_version: env!("CARGO_PKG_VERSION").to_string(),
            loaded,
            champion_generation: gen,
            schema_hash: C::schema_hash(),
            obs_dim: C::OBS_DIM,
            total_steps: self.total_steps,
            active_entities: self.entity_states.len(),
            reloads: self.reloads,
            val_score,
            last_warmup: self.last_warmup,
            last_drift: self.last_drift,
            reward_join: self.reward_join.report(),
        }
    }
}

#[inline]
fn decode_greedy_actions(
    policy: &VerifiedPolicy,
    state: &MinGruState,
    out_actions: &mut [i32],
) -> usize {
    if out_actions.is_empty() {
        return 0;
    }
    match policy {
        VerifiedPolicy::MultiHead(mh) => {
            let k = out_actions.len().min(mh.heads.len());
            for (head, slot) in mh.heads.iter().take(k).zip(out_actions.iter_mut()) {
                *slot = head.argmax(&state.x) as i32;
            }
            k
        }
        VerifiedPolicy::MinGru(_) => {
            let logits = state.logits();
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best = i;
                }
            }
            out_actions[0] = best as i32;
            1
        }
    }
}

/// Numerically stable softmax of the primary head (head `0`, whose argmax is `out_actions[0]`)
/// into `out`, from the same logits the greedy decode used. Returns the count written (`0` when
/// head `0` is not discrete with `>= 2` choices or `out` is too small).
#[inline]
fn primary_softmax(policy: &VerifiedPolicy, state: &MinGruState, out: &mut [f32]) -> usize {
    let n = match policy {
        VerifiedPolicy::MultiHead(mh) => {
            let Some(head) = mh.heads.first() else {
                return 0;
            };
            let n = head.num_actions;
            if head.kind != HeadKind::Discrete || n < 2 || out.len() < n {
                return 0;
            }
            head.project(&state.x, &mut out[..n]);
            n
        }
        VerifiedPolicy::MinGru(_) => {
            let logits = state.logits();
            let n = logits.len();
            if n < 2 || out.len() < n {
                return 0;
            }
            out[..n].copy_from_slice(logits);
            n
        }
    };
    let p = &mut out[..n];
    let max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return 0;
    }
    let mut sum = 0.0f32;
    for v in p.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in p.iter_mut() {
        *v *= inv;
    }
    n
}

#[inline]
fn max_policy_actions(policy: &VerifiedPolicy) -> usize {
    match policy {
        VerifiedPolicy::MultiHead(mh) => mh
            .heads
            .iter()
            .map(|h| h.num_actions)
            .max()
            .unwrap_or(1)
            .max(1),
        VerifiedPolicy::MinGru(mg) => mg.num_actions.max(1),
    }
}

#[inline]
fn l2_diff(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        let d = b[i] - a[i];
        sum = d.mul_add(d, sum);
    }
    sum.sqrt()
}

#[inline]
fn summarize_discrete_logits(logits: &[f32]) -> HeadSummary {
    if logits.is_empty() {
        return HeadSummary::default();
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_i = usize::MAX;
    let mut second_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            second_i = best_i;
            best_v = v;
            best_i = i;
        } else if v > second_v {
            second_v = v;
            second_i = i;
        }
    }
    let mut sum_exp = 0.0f32;
    for &v in logits {
        sum_exp += fast_exp_neg_accurate((best_v - v).max(0.0));
    }
    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    let p1 = inv_sum; // exp(0) / sum_exp
    let p2 = if second_i != usize::MAX {
        fast_exp_neg_accurate((best_v - second_v).max(0.0)) * inv_sum
    } else {
        0.0
    };
    HeadSummary {
        chosen_action: best_i as i32,
        continuous_value: 0.0,
        confidence: p1,
        margin: (p1 - p2).max(0.0),
        runner_up: if second_i != usize::MAX {
            second_i as i32
        } else {
            -1
        },
    }
}

#[inline]
fn compute_head_summaries(
    policy: &VerifiedPolicy,
    state: &MinGruState,
    logits_scratch: &mut [f32],
    out: &mut Vec<HeadSummary>,
) {
    out.clear();
    match policy {
        VerifiedPolicy::MultiHead(mh) => {
            for head in mh.heads.iter().take(16) {
                let n = head.num_actions.min(logits_scratch.len());
                if n == 0 {
                    out.push(HeadSummary::default());
                    continue;
                }
                head.project(&state.x, &mut logits_scratch[..n]);
                if head.kind == HeadKind::Continuous {
                    out.push(HeadSummary {
                        chosen_action: 0,
                        continuous_value: logits_scratch[0],
                        confidence: 1.0,
                        margin: 0.0,
                        runner_up: -1,
                    });
                } else {
                    out.push(summarize_discrete_logits(&logits_scratch[..n]));
                }
            }
        }
        VerifiedPolicy::MinGru(_) => {
            out.push(summarize_discrete_logits(state.logits()));
        }
    }
}
