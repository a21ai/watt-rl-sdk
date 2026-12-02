//! Pit-of-Success Verified Inference Container (`VerifiedEngine<C, Ctx>`).
//!
//! Makes train-serve feature drift, missing `MinGruState` warm-up on boot or hot-reload,
//! missing episode resets (Quant's 300s dormancy / Worth's 8-scan horizon), and mixed-schema
//! `WT02` tape collisions structurally impossible — with **zero external dependencies** and
//! **zero heap allocations** on `VerifiedEngine::step(...)`.

use std::fs;
use std::marker::PhantomData;

use crate::autoloop::ChampionStore;
use crate::guard::{FeatureCodec, GuardReport, OutputBound, WarmupReport};
use crate::meta::PolicyMetadata;
use crate::monitor::{DriftReport, ObsMonitor};
use crate::multihead::{MultiHeadPolicy, POLICY_V6_MAGIC};
use crate::policy::{MinGruPolicy, MinGruState, PolicyError};
use crate::tape::{
    encode_record_slices_full, encode_record_slices_tagged, encode_record_slices_with_logits,
    RecordKind, TapeError, TapeRecordRef, Wt02ShardReader,
};

/// Episode boundary reset rule enforced automatically by [`VerifiedEngine::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EpisodeReset {
    /// Reset `MinGruState` whenever `entity_id` changes from the previous step.
    PerEntity,
    /// Reset `MinGruState` when `ts_ms - last_ts_ms >= secs * 1000`
    /// (e.g. Quant's 300s dormancy reset).
    InactivitySecs(u64),
    /// Reset `MinGruState` after every `N` steps (e.g. Worth's 8-scan episode horizon).
    FixedSteps(usize),
    /// Never auto-reset hidden state (continuous streaming carrier).
    #[default]
    Continuous,
}

/// Verified policy backing [`VerifiedEngine`]: supports both `WRL6` (`.wrl6`) multi-head
/// policies and raw PufferLib 4.0 (`.bin`) policies carrying a `WMD1` footer.
#[derive(Debug, Clone)]
pub enum VerifiedPolicy {
    MultiHead(MultiHeadPolicy),
    MinGru(MinGruPolicy),
}

impl VerifiedPolicy {
    /// Strictly verify and load a `.wrl6` or `.bin` checkpoint.
    ///
    /// **Refuses to load** if:
    /// - The `WMD1` metadata footer is missing.
    /// - `expected_schema_hash == 0` or `meta.schema_hash != expected_schema_hash`.
    /// - `policy.obs_dim() != expected_obs_dim`.
    pub fn from_bytes_verified(
        bytes: &[u8],
        expected_schema_hash: u64,
        expected_obs_dim: usize,
    ) -> Result<(Self, PolicyMetadata), PolicyError> {
        let (payload, meta) = PolicyMetadata::strip_from(bytes).ok_or_else(|| {
            PolicyError::InvalidShape(
                "VerifiedEngine refuses checkpoint without WMD1 metadata footer".into(),
            )
        })?;
        if expected_schema_hash == 0 || meta.schema_hash != expected_schema_hash {
            return Err(PolicyError::InvalidShape(format!(
                "VerifiedEngine schema_hash mismatch: checkpoint=0x{:016x}, codec=0x{:016x}",
                meta.schema_hash, expected_schema_hash
            )));
        }
        let policy = if payload.len() >= 4 && payload[0..4] == POLICY_V6_MAGIC {
            Self::MultiHead(MultiHeadPolicy::from_bytes(payload)?)
        } else {
            Self::MinGru(MinGruPolicy::from_bin_bytes(
                payload,
                meta.obs_dim as usize,
                meta.hidden_size as usize,
                meta.num_layers as usize,
                meta.num_actions as usize,
            )?)
        };
        if policy.obs_dim() != expected_obs_dim {
            return Err(PolicyError::InvalidShape(format!(
                "VerifiedEngine obs_dim mismatch: checkpoint={}, codec={expected_obs_dim}",
                policy.obs_dim()
            )));
        }
        Ok((policy, meta))
    }

    #[inline]
    #[must_use]
    pub fn obs_dim(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.obs_dim,
            Self::MinGru(p) => p.obs_dim,
        }
    }

    #[inline]
    #[must_use]
    pub fn hidden(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.hidden,
            Self::MinGru(p) => p.hidden,
        }
    }

    #[inline]
    #[must_use]
    pub fn num_layers(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.num_layers,
            Self::MinGru(p) => p.num_layers,
        }
    }

    #[must_use]
    pub fn new_state(&self) -> MinGruState {
        match self {
            Self::MultiHead(p) => p.new_state(),
            Self::MinGru(p) => p.new_state(),
        }
    }

    #[inline]
    pub fn step_trunk(&self, obs: &[f32], state: &mut MinGruState) {
        match self {
            Self::MultiHead(p) => p.step_trunk(obs, state),
            Self::MinGru(p) => {
                let _ = p.forward_step(obs, state);
            }
        }
    }

    /// Adaptive looped depth step (`0` extra params, `0` allocs).
    #[inline]
    pub fn step_looped(
        &self,
        obs: &[f32],
        state: &mut MinGruState,
        cfg: crate::ttc::LoopedStepConfig,
        logits_scratch: &mut [f32],
    ) -> crate::ttc::LoopedStepReport {
        match self {
            Self::MultiHead(p) => p.step_looped(obs, state, cfg, logits_scratch),
            Self::MinGru(p) => {
                let min_loops = cfg.min_loops.clamp(1, 8);
                let max_loops = cfg.max_loops.clamp(min_loops, 8);
                let slice_margin = |logits: &[f32]| -> f32 {
                    let eff_len = cfg
                        .primary_head_len
                        .filter(|&n| n > 0 && n <= logits.len())
                        .unwrap_or(logits.len());
                    crate::ttc::softmax_top2_margin(&logits[..eff_len]).2
                };
                let _ = p.forward_step(obs, state);
                let initial_margin = slice_margin(state.logits());
                let mut final_margin = initial_margin;
                let mut loops_used = 1u8;
                while loops_used < max_loops
                    && (loops_used < min_loops || final_margin < cfg.margin_threshold)
                {
                    let _ = p.forward_step(obs, state);
                    final_margin = slice_margin(state.logits());
                    loops_used += 1;
                }
                crate::ttc::LoopedStepReport {
                    loops_used,
                    initial_margin,
                    final_margin,
                }
            }
        }
    }

    pub fn warmup_from_tape<'a, I>(
        &self,
        state: &mut MinGruState,
        steps: I,
        stream_mask: u64,
        min_warmup_steps: usize,
    ) -> WarmupReport
    where
        I: IntoIterator<Item = (u8, &'a [f32])>,
    {
        match self {
            Self::MultiHead(p) => p.warmup_from_tape(state, steps, stream_mask, min_warmup_steps),
            Self::MinGru(p) => p.warmup_from_tape(state, steps, stream_mask, min_warmup_steps),
        }
    }

    #[inline]
    #[must_use]
    pub fn as_multihead(&self) -> Option<&MultiHeadPolicy> {
        match self {
            Self::MultiHead(p) => Some(p),
            Self::MinGru(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_mingru(&self) -> Option<&MinGruPolicy> {
        match self {
            Self::MinGru(p) => Some(p),
            Self::MultiHead(_) => None,
        }
    }
}

/// Pit-of-success inference engine bundling:
/// `(MultiHeadPolicy | MinGruPolicy, MinGruState, C: FeatureCodec, OutputBounds, stream_id, EpisodeReset)`.
///
/// Guarantees:
/// 1. Refuses any `.wrl6`/`.bin` whose `WMD1` `schema_hash != C::schema_hash()` or `obs_dim != C::OBS_DIM`.
/// 2. Auto-warms `MinGruState` via `warmup_from_tape(..., stream_id)` on boot AND on every
///    `ChampionStore::poll_reload` hot-swap (so hot-reloads never cold-zero hidden state).
/// 3. Enforces `EpisodeReset` (`PerEntity`, `InactivitySecs`, `FixedSteps`, `Continuous`) automatically.
/// 4. Tags every logged `WT02` record with `(stream_id, C::schema_hash())`.
/// 5. **0 heap allocations** on [`Self::step`] and [`Self::encode_last_step_wt02`].
pub struct VerifiedEngine<C, Ctx>
where
    C: FeatureCodec<Ctx>,
{
    policy: VerifiedPolicy,
    meta: PolicyMetadata,
    state: MinGruState,
    codec: C,
    bounds: Vec<OutputBound>,
    stream_id: u8,
    reset_policy: EpisodeReset,
    obs_buf: Vec<f32>,
    wt02_buf: Vec<u8>,
    last_gen: u64,
    last_ts_ms: Option<i64>,
    last_entity_id: Option<u64>,
    steps_in_episode: usize,
    total_steps: u64,
    last_warmup: WarmupReport,
    obs_monitor: Option<ObsMonitor>,
    last_drift: DriftReport,
    _ctx: PhantomData<fn(&Ctx)>,
}

impl<C, Ctx> VerifiedEngine<C, Ctx>
where
    C: FeatureCodec<Ctx>,
{
    #[inline]
    const fn stream_mask(&self) -> u64 {
        if self.stream_id < 64 {
            1u64 << self.stream_id
        } else {
            0
        }
    }

    /// Strictly load and verify a `.wrl6` or `.bin` checkpoint from bytes, then immediately
    /// auto-warm `MinGruState` from `tape_steps` filtered to `stream_id`.
    pub fn load_and_warmup<'a, I>(
        bytes: &[u8],
        codec: C,
        bounds: Vec<OutputBound>,
        stream_id: u8,
        reset_policy: EpisodeReset,
        tape_steps: I,
        min_warmup_steps: usize,
    ) -> Result<Self, PolicyError>
    where
        I: IntoIterator<Item = (u8, &'a [f32])>,
    {
        let (policy, meta) =
            VerifiedPolicy::from_bytes_verified(bytes, C::schema_hash(), C::OBS_DIM)?;
        let state = policy.new_state();
        let wt02_cap = 64 + (C::OBS_DIM + state.hidden.len() + 16) * 4;
        let mut engine = Self {
            policy,
            meta,
            state,
            codec,
            bounds,
            stream_id,
            reset_policy,
            obs_buf: vec![0.0; C::OBS_DIM],
            wt02_buf: Vec::with_capacity(wt02_cap),
            last_gen: 0,
            last_ts_ms: None,
            last_entity_id: None,
            steps_in_episode: 0,
            total_steps: 0,
            last_warmup: WarmupReport::default(),
            obs_monitor: None,
            last_drift: DriftReport::default(),
            _ctx: PhantomData,
        };
        engine.last_warmup = engine.warmup_from_tape(tape_steps, min_warmup_steps);
        Ok(engine)
    }

    /// Load the active champion from a [`ChampionStore`], verify `schema_hash`, and auto-warm.
    pub fn load_from_store_and_warmup<'a, I>(
        store: &ChampionStore,
        codec: C,
        bounds: Vec<OutputBound>,
        stream_id: u8,
        reset_policy: EpisodeReset,
        tape_steps: I,
        min_warmup_steps: usize,
    ) -> Result<Self, PolicyError>
    where
        I: IntoIterator<Item = (u8, &'a [f32])>,
    {
        let bytes = fs::read(store.champion_path())?;
        let mut engine = Self::load_and_warmup(
            &bytes,
            codec,
            bounds,
            stream_id,
            reset_policy,
            tape_steps,
            min_warmup_steps,
        )?;
        engine.last_gen = store.champion_generation();
        Ok(engine)
    }

    /// Reset `MinGruState` and replay `(stream_id, obs)` steps filtered to `self.stream_id`
    /// (`0` heap allocations).
    pub fn warmup_from_tape<'a, I>(&mut self, tape_steps: I, min_warmup_steps: usize) -> WarmupReport
    where
        I: IntoIterator<Item = (u8, &'a [f32])>,
    {
        self.state.reset();
        self.steps_in_episode = 0;
        let mask = self.stream_mask();
        let rep = self.policy.warmup_from_tape(
            &mut self.state,
            tape_steps,
            mask,
            min_warmup_steps,
        );
        self.last_warmup = rep;
        rep
    }

    /// Reset `MinGruState` and replay raw `WT02` records filtered by BOTH `self.stream_id` AND
    /// `C::schema_hash()` (`0` heap allocations).
    pub fn warmup_from_wt02<'a, I>(
        &mut self,
        wt02_records: I,
        min_warmup_steps: usize,
    ) -> WarmupReport
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        self.state.reset();
        self.steps_in_episode = 0;
        let expected_stream = u16::from(self.stream_id);
        let expected_schema = C::schema_hash();
        let mut replayed = 0usize;
        let mut skipped = 0usize;
        for raw in wt02_records {
            let Ok(rec) = TapeRecordRef::decode(raw) else {
                skipped += 1;
                continue;
            };
            let schema_ok = rec.schema_hash() == 0 || rec.schema_hash() == expected_schema;
            if rec.stream_id != expected_stream || !schema_ok || rec.num_features() != C::OBS_DIM {
                skipped += 1;
                continue;
            }
            rec.copy_features_into(&mut self.obs_buf);
            self.policy.step_trunk(&self.obs_buf, &mut self.state);
            replayed += 1;
        }
        let rep = WarmupReport {
            steps_replayed: replayed,
            steps_skipped: skipped,
            is_warm: replayed >= min_warmup_steps,
        };
        self.last_warmup = rep;
        rep
    }

    /// Poll `store` for a newly promoted champion.
    ///
    /// - When unchanged: returns `Ok(None)` in `< 2 µs` with **`0` heap allocations**.
    /// - When a new generation is present: verifies `WMD1` `schema_hash == C::schema_hash()`
    ///   and `obs_dim == C::OBS_DIM`, swaps weights atomically, and **auto-warms `MinGruState`**
    ///   from `tape_steps` so hot-reloads never cold-zero recurrent hidden state.
    pub fn poll_reload<'a, I>(
        &mut self,
        store: &ChampionStore,
        tape_steps: I,
        min_warmup_steps: usize,
    ) -> Result<Option<WarmupReport>, PolicyError>
    where
        I: IntoIterator<Item = (u8, &'a [f32])>,
    {
        let mut next_gen = self.last_gen;
        let Some(path) = store.poll_reload(&mut next_gen) else {
            return Ok(None);
        };
        let bytes = fs::read(path)?;
        let (fresh, meta) =
            VerifiedPolicy::from_bytes_verified(&bytes, C::schema_hash(), C::OBS_DIM)?;
        self.state = fresh.new_state();
        self.policy = fresh;
        self.meta = meta;
        self.last_gen = next_gen;
        let rep = self.warmup_from_tape(tape_steps, min_warmup_steps);
        Ok(Some(rep))
    }

    /// Same as [`Self::poll_reload`] but auto-warms from raw `WT02` records filtered by
    /// `(stream_id, C::schema_hash())`.
    pub fn poll_reload_wt02<'a, I>(
        &mut self,
        store: &ChampionStore,
        wt02_records: I,
        min_warmup_steps: usize,
    ) -> Result<Option<WarmupReport>, PolicyError>
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        let mut next_gen = self.last_gen;
        let Some(path) = store.poll_reload(&mut next_gen) else {
            return Ok(None);
        };
        let bytes = fs::read(path)?;
        let (fresh, meta) =
            VerifiedPolicy::from_bytes_verified(&bytes, C::schema_hash(), C::OBS_DIM)?;
        self.state = fresh.new_state();
        self.policy = fresh;
        self.meta = meta;
        self.last_gen = next_gen;
        let rep = self.warmup_from_wt02(wt02_records, min_warmup_steps);
        Ok(Some(rep))
    }

    /// Lazy hot-reload poll: checks `store.poll_reload()` FIRST (**`0` disk reads, `0` allocs**
    /// when unchanged) and **ONLY** invokes `load_warmup()` to read `.wt02` shards from disk when
    /// a newer champion generation actually promoted!
    pub fn poll_reload_wt02_with<F, I, B>(
        &mut self,
        store: &ChampionStore,
        load_warmup: F,
        min_warmup_steps: usize,
    ) -> Result<Option<WarmupReport>, PolicyError>
    where
        F: FnOnce() -> I,
        I: IntoIterator<Item = B>,
        B: AsRef<[u8]>,
    {
        let mut next_gen = self.last_gen;
        let Some(path) = store.poll_reload(&mut next_gen) else {
            return Ok(None);
        };
        let bytes = fs::read(path)?;
        let (fresh, meta) =
            VerifiedPolicy::from_bytes_verified(&bytes, C::schema_hash(), C::OBS_DIM)?;
        self.state = fresh.new_state();
        self.policy = fresh;
        self.meta = meta;
        self.last_gen = next_gen;

        self.state.reset();
        self.steps_in_episode = 0;
        let expected_stream = u16::from(self.stream_id);
        let expected_schema = C::schema_hash();
        let mut replayed = 0usize;
        let mut skipped = 0usize;
        for item in load_warmup() {
            let Ok(rec) = TapeRecordRef::decode(item.as_ref()) else {
                skipped += 1;
                continue;
            };
            let schema_ok = rec.schema_hash() == 0 || rec.schema_hash() == expected_schema;
            if rec.stream_id != expected_stream || !schema_ok || rec.num_features() != C::OBS_DIM {
                skipped += 1;
                continue;
            }
            rec.copy_features_into(&mut self.obs_buf);
            self.policy.step_trunk(&self.obs_buf, &mut self.state);
            replayed += 1;
        }
        let rep = WarmupReport {
            steps_replayed: replayed,
            steps_skipped: skipped,
            is_warm: replayed >= min_warmup_steps,
        };
        self.last_warmup = rep;
        Ok(Some(rep))
    }

    #[inline(always)]
    fn maybe_reset(&mut self, ts_ms: i64, entity_id: Option<u64>) -> bool {
        let should_reset = match self.reset_policy {
            EpisodeReset::PerEntity => {
                self.last_entity_id.is_some() && entity_id != self.last_entity_id
            }
            EpisodeReset::InactivitySecs(secs) => self.last_ts_ms.is_some_and(|prev| {
                ts_ms.saturating_sub(prev) >= (secs as i64).saturating_mul(1_000)
            }),
            EpisodeReset::FixedSteps(max_steps) => {
                max_steps > 0 && self.steps_in_episode >= max_steps
            }
            EpisodeReset::Continuous => false,
        };
        if should_reset {
            self.state.reset();
            self.steps_in_episode = 0;
        }
        should_reset
    }

    /// Attach a zero-alloc [`ObsMonitor`] to automatically check every [`Self::step`] for
    /// upstream feature dropouts, `> 5σ` distribution drift, and `NaN`/`Inf` emissions.
    #[inline]
    #[must_use]
    pub fn with_obs_monitor(mut self, monitor: ObsMonitor) -> Self {
        self.obs_monitor = Some(monitor);
        self
    }

    /// Replace or clear the attached [`ObsMonitor`].
    #[inline]
    pub fn set_obs_monitor(&mut self, monitor: Option<ObsMonitor>) {
        self.obs_monitor = monitor;
        self.last_drift = DriftReport::default();
    }

    /// Most recent [`DriftReport`] emitted by the attached [`ObsMonitor`] (`0` allocations).
    #[inline]
    #[must_use]
    pub const fn last_drift(&self) -> DriftReport {
        self.last_drift
    }

    /// Borrow the attached [`ObsMonitor`], if configured.
    #[inline]
    #[must_use]
    pub fn obs_monitor(&self) -> Option<&ObsMonitor> {
        self.obs_monitor.as_ref()
    }

    /// Encode `ctx` via `C::encode`, apply [`EpisodeReset`] if due, and step the recurrent
    /// trunk with **`0` heap allocations**.
    ///
    /// Returns `true` if `EpisodeReset` triggered a hidden-state reset prior to this step.
    #[inline]
    pub fn step(&mut self, ctx: &Ctx, ts_ms: i64, entity_id: Option<u64>) -> bool {
        let did_reset = self.maybe_reset(ts_ms, entity_id);
        self.codec.encode(ctx, &mut self.obs_buf);
        if let Some(ref mut mon) = self.obs_monitor {
            self.last_drift = mon.observe(&self.obs_buf);
        }
        self.policy.step_trunk(&self.obs_buf, &mut self.state);
        self.last_ts_ms = Some(ts_ms);
        self.last_entity_id = entity_id;
        self.steps_in_episode += 1;
        self.total_steps += 1;
        did_reset
    }

    /// Adaptive looped depth step (`0` heap allocations): encodes `ctx`, applies [`EpisodeReset`]
    /// if due, and runs `1..=cfg.max_loops` internal recurrent refinement ticks until confident.
    ///
    /// Returns `(did_reset, LoopedStepReport)`.
    #[inline]
    pub fn step_looped(
        &mut self,
        ctx: &Ctx,
        ts_ms: i64,
        entity_id: Option<u64>,
        cfg: crate::ttc::LoopedStepConfig,
    ) -> (bool, crate::ttc::LoopedStepReport) {
        let did_reset = self.maybe_reset(ts_ms, entity_id);
        self.codec.encode(ctx, &mut self.obs_buf);
        if let Some(ref mut mon) = self.obs_monitor {
            self.last_drift = mon.observe(&self.obs_buf);
        }
        let mut stack_logits = [0.0f32; 64];
        let report =
            self.policy
                .step_looped(&self.obs_buf, &mut self.state, cfg, &mut stack_logits);
        self.last_ts_ms = Some(ts_ms);
        self.last_entity_id = entity_id;
        self.steps_in_episode += 1;
        self.total_steps += 1;
        (did_reset, report)
    }

    /// Variant of [`Self::step`] that writes the encoded observation into a caller-provided
    /// stack `&mut [f32]` buffer (`0` heap allocations).
    #[inline]
    pub fn step_into(
        &mut self,
        ctx: &Ctx,
        ts_ms: i64,
        entity_id: Option<u64>,
        obs_buf: &mut [f32],
    ) -> bool {
        debug_assert!(obs_buf.len() >= C::OBS_DIM);
        let did_reset = self.maybe_reset(ts_ms, entity_id);
        let obs = &mut obs_buf[..C::OBS_DIM];
        self.codec.encode(ctx, obs);
        if let Some(ref mut mon) = self.obs_monitor {
            self.last_drift = mon.observe(obs);
        }
        self.policy.step_trunk(obs, &mut self.state);
        self.obs_buf.copy_from_slice(obs);
        self.last_ts_ms = Some(ts_ms);
        self.last_entity_id = entity_id;
        self.steps_in_episode += 1;
        self.total_steps += 1;
        did_reset
    }

    /// Step the trunk directly from an already-encoded observation slice (`0` allocs, used by
    /// offline replay audits).
    #[inline]
    pub fn step_raw_obs(&mut self, obs: &[f32], ts_ms: i64, entity_id: Option<u64>) -> bool {
        debug_assert!(obs.len() >= C::OBS_DIM);
        let did_reset = self.maybe_reset(ts_ms, entity_id);
        self.obs_buf.copy_from_slice(&obs[..C::OBS_DIM]);
        if let Some(ref mut mon) = self.obs_monitor {
            self.last_drift = mon.observe(&self.obs_buf);
        }
        self.policy.step_trunk(&self.obs_buf, &mut self.state);
        self.last_ts_ms = Some(ts_ms);
        self.last_entity_id = entity_id;
        self.steps_in_episode += 1;
        self.total_steps += 1;
        did_reset
    }

    /// Encode the most recent observation + actions + live logits into a stream- and
    /// schema-tagged `WT02` record for [`verify_replay_determinism`] audits (`0` heap allocs).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn encode_last_step_wt02_with_logits(
        &mut self,
        kind: RecordKind,
        flags: u16,
        ts_ms: i64,
        tenant_id: u32,
        actions: &[i32],
        logits: &[f32],
        include_hidden: bool,
        reward: f32,
    ) -> Result<&[u8], TapeError> {
        let hidden = if include_hidden {
            self.state.hidden.as_slice()
        } else {
            &[]
        };
        encode_record_slices_with_logits(
            kind,
            flags,
            ts_ms,
            tenant_id,
            u16::from(self.stream_id),
            C::schema_hash(),
            &self.obs_buf,
            None,
            actions,
            hidden,
            logits,
            reward,
            &mut self.wt02_buf,
        )?;
        Ok(&self.wt02_buf)
    }

    /// Encode the most recent observation + actions + optional hidden state into a
    /// stream- and schema-tagged `WT02` record (`0` heap allocations).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn encode_last_step_wt02(
        &mut self,
        kind: RecordKind,
        flags: u16,
        ts_ms: i64,
        tenant_id: u32,
        actions: &[i32],
        include_hidden: bool,
        reward: f32,
    ) -> Result<&[u8], TapeError> {
        let hidden = if include_hidden {
            self.state.hidden.as_slice()
        } else {
            &[]
        };
        encode_record_slices_tagged(
            kind,
            flags,
            ts_ms,
            tenant_id,
            u16::from(self.stream_id),
            C::schema_hash(),
            &self.obs_buf,
            actions,
            hidden,
            reward,
            &mut self.wt02_buf,
        )?;
        Ok(&self.wt02_buf)
    }

    /// Greedy argmax action for `MinGruPolicy` (or head `0` of `MultiHeadPolicy`), `0` allocs.
    #[inline]
    #[must_use]
    pub fn argmax(&self) -> usize {
        match &self.policy {
            VerifiedPolicy::MinGru(_) => {
                let logits = self.state.logits();
                let mut best_a = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (a, &v) in logits.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_a = a;
                    }
                }
                best_a
            }
            VerifiedPolicy::MultiHead(p) => p
                .heads
                .first()
                .map_or(0, |h| h.argmax(&self.state.x[..p.hidden])),
        }
    }

    /// Action-masked greedy argmax for head `head_idx` of a `MultiHeadPolicy` (`0` allocs).
    #[inline]
    #[must_use]
    pub fn head_argmax_masked(&self, head_idx: usize, mask: &[u8]) -> Option<usize> {
        self.policy
            .as_multihead()?
            .head_argmax_masked(head_idx, &self.state, mask)
    }

    /// Calibrated sigmoid probabilities for head `head_idx` of a `MultiHeadPolicy` (`0` allocs).
    #[inline]
    pub fn head_sigmoid_probs(&self, head_idx: usize, probs_out: &mut [f32]) -> bool {
        self.policy
            .as_multihead()
            .is_some_and(|p| p.head_sigmoid_probs(head_idx, &self.state, probs_out))
    }

    /// Guarded continuous regression outputs using this engine's `OutputBound`s (`0` allocs).
    #[inline]
    pub fn head_continuous_guarded(
        &self,
        head_idx: usize,
        out: &mut [f32],
    ) -> Option<GuardReport> {
        self.policy
            .as_multihead()?
            .head_continuous_guarded(head_idx, &self.state, &self.bounds, out)
    }

    #[inline]
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        self.state.logits()
    }

    #[inline]
    #[must_use]
    pub fn last_obs(&self) -> &[f32] {
        &self.obs_buf
    }

    #[inline]
    #[must_use]
    pub const fn stream_id(&self) -> u8 {
        self.stream_id
    }

    #[inline]
    #[must_use]
    pub const fn reset_policy(&self) -> EpisodeReset {
        self.reset_policy
    }

    #[inline]
    #[must_use]
    pub const fn meta(&self) -> PolicyMetadata {
        self.meta
    }

    #[inline]
    #[must_use]
    pub const fn last_warmup(&self) -> WarmupReport {
        self.last_warmup
    }

    #[inline]
    #[must_use]
    pub const fn steps_in_episode(&self) -> usize {
        self.steps_in_episode
    }

    #[inline]
    #[must_use]
    pub const fn total_steps(&self) -> u64 {
        self.total_steps
    }

    #[inline]
    #[must_use]
    pub fn state(&self) -> &MinGruState {
        &self.state
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut MinGruState {
        &mut self.state
    }

    #[inline]
    #[must_use]
    pub fn policy(&self) -> &VerifiedPolicy {
        &self.policy
    }

    #[inline]
    #[must_use]
    pub fn codec(&self) -> &C {
        &self.codec
    }

    #[inline]
    #[must_use]
    pub fn bounds(&self) -> &[OutputBound] {
        &self.bounds
    }
}

/// Summary returned by [`verify_replay_determinism`] proving `live_logits == replayed_logits`
/// (`< 1e-5`) and catching warmup, episode-reset, or hidden-state divergence bugs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReplayAuditReport {
    /// Number of recent live decisions audited from the `WT02` shard.
    pub checked: usize,
    /// Maximum absolute logit difference across all audited steps (`0.0` if exact).
    pub max_logit_diff: f32,
    /// Number of audited steps where replayed greedy action disagreed with logged live action.
    pub action_mismatches: usize,
    /// `true` when `checked > 0 && action_mismatches == 0 && max_logit_diff < tol`.
    pub ok: bool,
}

/// Replay a framed `WTS1` (`WT02`) shard through a fresh [`VerifiedEngine`] and audit the last
/// `sample_tail` (e.g. `10`) decisions against their logged live actions and logits (`< max_logit_tol`).
///
/// Catches warmup omissions, `EpisodeReset` mismatches (`PerEntity` / `InactivitySecs` /
/// `FixedSteps`), and hidden-state serialization bugs before promoting a candidate.
pub fn verify_replay_determinism<C, Ctx>(
    policy_bytes: &[u8],
    codec: C,
    stream_id: u8,
    reset_policy: EpisodeReset,
    wt02_shard_bytes: &[u8],
    sample_tail: usize,
    max_logit_tol: f32,
) -> Result<ReplayAuditReport, PolicyError>
where
    C: FeatureCodec<Ctx>,
{
    let mut engine = VerifiedEngine::load_and_warmup(
        policy_bytes,
        codec,
        Vec::new(),
        stream_id,
        reset_policy,
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )?;

    let expected_stream = u16::from(stream_id);
    let expected_schema = C::schema_hash();

    // Pass 1: count matching decision records so we audit the exact trailing `sample_tail`.
    let mut total_matching = 0usize;
    {
        let mut r = Wt02ShardReader::new(wt02_shard_bytes)
            .map_err(|e| PolicyError::Parse(format!("invalid WT02 shard: {e}")))?;
        while let Some(res) = r.next_record() {
            let rec = res.map_err(|e| PolicyError::Parse(format!("corrupt WT02 record: {e}")))?;
            let schema_ok = rec.schema_hash() == 0 || rec.schema_hash() == expected_schema;
            if rec.kind == RecordKind::Decision
                && rec.stream_id == expected_stream
                && schema_ok
                && rec.num_features() == C::OBS_DIM
            {
                total_matching += 1;
            }
        }
    }
    if total_matching == 0 {
        return Ok(ReplayAuditReport::default());
    }
    let audit_start = total_matching.saturating_sub(sample_tail.max(1));

    // Pass 2: chronologically replay all matching decisions with EpisodeReset & audit tail.
    let mut obs_buf = vec![0.0f32; C::OBS_DIM];
    let mut live_logits = Vec::new();
    let mut replay_logits = Vec::new();
    let mut seen = 0usize;
    let mut checked = 0usize;
    let mut max_logit_diff = 0.0f32;
    let mut action_mismatches = 0usize;

    let mut r = Wt02ShardReader::new(wt02_shard_bytes)
        .map_err(|e| PolicyError::Parse(format!("invalid WT02 shard: {e}")))?;
    while let Some(res) = r.next_record() {
        let rec = res.map_err(|e| PolicyError::Parse(format!("corrupt WT02 record: {e}")))?;
        let schema_ok = rec.schema_hash() == 0 || rec.schema_hash() == expected_schema;
        if rec.kind != RecordKind::Decision
            || rec.stream_id != expected_stream
            || !schema_ok
            || rec.num_features() != C::OBS_DIM
        {
            continue;
        }
        rec.copy_features_into(&mut obs_buf);
        engine.step_raw_obs(&obs_buf, rec.ts_ms, Some(u64::from(rec.tenant_id)));

        if seen >= audit_start {
            checked += 1;
            if let Some(live_act) = rec.action(0) {
                let replayed_act = engine.argmax() as i32;
                if replayed_act != live_act {
                    action_mismatches += 1;
                }
            }
            let nlog = rec.num_logits();
            if nlog > 0 {
                live_logits.resize(nlog, 0.0);
                rec.copy_logits_into(&mut live_logits);
                match engine.policy() {
                    VerifiedPolicy::MinGru(_) => {
                        let rlog = engine.logits();
                        for (&a, &b) in live_logits.iter().zip(rlog.iter()) {
                            let d = (a - b).abs();
                            if d > max_logit_diff {
                                max_logit_diff = d;
                            }
                        }
                    }
                    VerifiedPolicy::MultiHead(p) => {
                        if let Some(h0) = p.heads.first() {
                            replay_logits.resize(h0.num_actions, 0.0);
                            p.head_logits(0, engine.state(), &mut replay_logits);
                            for (&a, &b) in live_logits.iter().zip(replay_logits.iter()) {
                                let d = (a - b).abs();
                                if d > max_logit_diff {
                                    max_logit_diff = d;
                                }
                            }
                        }
                    }
                }
            }
        }
        seen += 1;
    }

    let ok = checked > 0
        && action_mismatches == 0
        && max_logit_diff.is_finite()
        && max_logit_diff < max_logit_tol;
    Ok(ReplayAuditReport {
        checked,
        max_logit_diff,
        action_mismatches,
        ok,
    })
}

/// Cold-start `WT02` encoder for services logging `(stream_id, C::schema_hash())`-tagged
/// observations BEFORE generation 1 exists (`0` heap allocs once `wt02_buf` has capacity).
///
/// Uses the exact same [`FeatureCodec::encode`] as [`VerifiedEngine::step`] so cold-start
/// training tapes have zero train-serve feature skew.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn encode_cold_start_wt02<'a, C, Ctx>(
    codec: &C,
    ctx: &Ctx,
    stream_id: u8,
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    actions: &[i32],
    emb_i8: Option<(f32, &[i8])>,
    reward: f32,
    obs_buf: &mut [f32],
    wt02_buf: &'a mut Vec<u8>,
) -> Result<&'a [u8], TapeError>
where
    C: FeatureCodec<Ctx>,
{
    debug_assert!(obs_buf.len() >= C::OBS_DIM);
    let obs = &mut obs_buf[..C::OBS_DIM];
    codec.encode(ctx, obs);
    encode_record_slices_full(
        kind,
        flags,
        ts_ms,
        tenant_id,
        u16::from(stream_id),
        C::schema_hash(),
        obs,
        emb_i8,
        actions,
        &[],
        reward,
        wt02_buf,
    )?;
    Ok(wt02_buf.as_slice())
}
