//! Architecture-agnostic [`RuntimePolicy`] (`MinGRU` / `DeltaNet` safetensors, `0` allocs on step).

use crate::deltanet::{DeltaNetBf16, DeltaNetPolicy, DeltaNetState};
use crate::multihead::{DecisionHead, MinGruQuant, MultiHeadPolicy};
use crate::policy::{MinGruState, PolicyError, WAVE_BATCH};
use crate::titans::{TitansPolicy, TitansState};

#[derive(Debug, Clone)]
pub(crate) enum BulkQuant {
    DeltaNet(DeltaNetBf16),
    MinGru(MinGruQuant),
    None,
}

impl BulkQuant {
    #[inline(always)]
    pub(crate) fn as_deltanet(&self) -> Option<&DeltaNetBf16> {
        match self {
            Self::DeltaNet(b) => Some(b),
            Self::MinGru(_) | Self::None => None,
        }
    }

    #[inline(always)]
    pub(crate) fn as_mingru(&self) -> Option<&MinGruQuant> {
        match self {
            Self::MinGru(q) => Some(q),
            Self::DeltaNet(_) | Self::None => None,
        }
    }
}

/// Reusable zero-alloc scratch buffers for tiled batched wave inference (`1..=WAVE_BATCH` events).
#[derive(Debug, Default)]
pub(crate) struct WaveBufs {
    pub(crate) x_batch: Vec<f32>,
    pub(crate) x_t: Vec<f32>,
    pub(crate) y_t: Vec<f32>,
    pub(crate) z_t: Vec<f32>,
    pub(crate) prev_x: Vec<f32>,
    pub(crate) enc_batch: Vec<f32>,
    pub(crate) loop_prev: Vec<f32>,
    pub(crate) proj: Vec<f32>,
    pub(crate) mhc_buf: Vec<f32>,
    pub(crate) mhc_tmp: Vec<f32>,
}

impl WaveBufs {
    pub(crate) fn ensure(&mut self, policy: &RuntimePolicy) {
        let h = policy.hidden();
        let obs = policy.input_dim();
        let (x_rows, y_rows, z_rows, need_prev, need_dn_loop, proj_len, need_mhc) = match policy {
            RuntimePolicy::DeltaNet(p) => {
                let y = p.proj_dim().max(3 * h).max(p.moe_ff).max(h);
                (
                    obs.max(h).max(p.moe_ff),
                    y,
                    h.max(p.moe_ff),
                    p.moe_pre_norm,
                    true,
                    p.proj_dim(),
                    !p.mhc_params.is_empty(),
                )
            }
            RuntimePolicy::MultiHead(p) => (
                obs.max(h),
                3 * h,
                h,
                true,
                false,
                0,
                !p.mhc_params.is_empty(),
            ),
            RuntimePolicy::Titans(_) => (obs.max(h), h, h, false, false, 0, false),
        };
        let resize = |v: &mut Vec<f32>, want: usize| {
            if v.len() < want {
                v.resize(want, 0.0);
            }
        };
        resize(&mut self.x_batch, WAVE_BATCH * h);
        resize(&mut self.x_t, x_rows * WAVE_BATCH);
        resize(&mut self.y_t, y_rows * WAVE_BATCH);
        resize(&mut self.z_t, z_rows * WAVE_BATCH);
        if need_prev {
            resize(&mut self.prev_x, WAVE_BATCH * h);
        }
        if need_dn_loop {
            resize(&mut self.enc_batch, WAVE_BATCH * h);
            resize(&mut self.loop_prev, WAVE_BATCH * h);
        }
        if proj_len > 0 {
            resize(&mut self.proj, proj_len);
        }
        if need_mhc {
            resize(&mut self.mhc_buf, WAVE_BATCH * crate::mhc::MHC_STREAMS * h);
            resize(&mut self.mhc_tmp, WAVE_BATCH * h);
        }
    }
}

/// Per-shard reusable single-step scratch attached to compact [`DeltaNetState`]s via zero-alloc
/// `Vec` header swaps during single-event `step_shard`, keeping per-entity states free of
/// transient `proj`/`moe_*`/`enc`/`prev_x` scratch (`-24 KB` RAM per `DeltaNet` entity).
#[derive(Debug, Default)]
pub(crate) struct StepScratch {
    proj: Vec<f32>,
    moe_hidden: Vec<f32>,
    moe_out: Vec<f32>,
    moe_acc: Vec<f32>,
    enc: Vec<f32>,
    prev_x: Vec<f32>,
    mhc_buf: Vec<f32>,
    mhc_tmp: Vec<f32>,
}

impl StepScratch {
    pub(crate) fn ensure(&mut self, policy: &RuntimePolicy) {
        let resize = |v: &mut Vec<f32>, want: usize| {
            if v.len() != want {
                v.resize(want, 0.0);
                v.shrink_to_fit();
            }
        };
        match policy {
            RuntimePolicy::MultiHead(p) => {
                resize(&mut self.proj, 0);
                resize(&mut self.moe_hidden, 0);
                resize(&mut self.moe_out, 0);
                resize(&mut self.moe_acc, 0);
                resize(&mut self.enc, 0);
                resize(&mut self.prev_x, 0);
                if !p.mhc_params.is_empty() {
                    resize(&mut self.mhc_buf, crate::mhc::MHC_STREAMS * p.hidden);
                } else {
                    resize(&mut self.mhc_buf, 0);
                }
                resize(&mut self.mhc_tmp, 0);
            }
            RuntimePolicy::Titans(_) => {
                resize(&mut self.proj, 0);
                resize(&mut self.moe_hidden, 0);
                resize(&mut self.moe_out, 0);
                resize(&mut self.moe_acc, 0);
                resize(&mut self.enc, 0);
                resize(&mut self.prev_x, 0);
                resize(&mut self.mhc_buf, 0);
                resize(&mut self.mhc_tmp, 0);
            }
            RuntimePolicy::DeltaNet(p) => {
                resize(&mut self.proj, p.proj_dim());
                resize(&mut self.enc, p.hidden);
                resize(&mut self.prev_x, p.hidden);
                if p.moe_experts > 0 && p.moe_ff > 0 {
                    resize(&mut self.moe_hidden, p.moe_ff);
                    resize(&mut self.moe_out, p.hidden);
                    resize(&mut self.moe_acc, p.hidden);
                } else {
                    resize(&mut self.moe_hidden, 0);
                    resize(&mut self.moe_out, 0);
                    resize(&mut self.moe_acc, 0);
                }
                if !p.mhc_params.is_empty() {
                    resize(&mut self.mhc_buf, crate::mhc::MHC_STREAMS * p.hidden);
                    resize(&mut self.mhc_tmp, p.hidden);
                } else {
                    resize(&mut self.mhc_buf, 0);
                    resize(&mut self.mhc_tmp, 0);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn attach_deltanet<'a>(
        &'a mut self,
        state: &'a mut DeltaNetState,
    ) -> AttachedDeltaNetScratch<'a> {
        Self::swap_dn(self, state);
        AttachedDeltaNetScratch {
            scratch: self,
            state,
        }
    }

    #[inline]
    fn swap_dn(scratch: &mut Self, st: &mut DeltaNetState) {
        std::mem::swap(&mut st.proj, &mut scratch.proj);
        std::mem::swap(&mut st.moe_hidden, &mut scratch.moe_hidden);
        std::mem::swap(&mut st.moe_out, &mut scratch.moe_out);
        std::mem::swap(&mut st.moe_acc, &mut scratch.moe_acc);
        std::mem::swap(&mut st.enc, &mut scratch.enc);
        std::mem::swap(&mut st.prev_x, &mut scratch.prev_x);
        std::mem::swap(&mut st.mhc_buf, &mut scratch.mhc_buf);
        std::mem::swap(&mut st.mhc_tmp, &mut scratch.mhc_tmp);
    }
}

pub(crate) struct AttachedDeltaNetScratch<'a> {
    scratch: &'a mut StepScratch,
    state: &'a mut DeltaNetState,
}

impl AttachedDeltaNetScratch<'_> {
    #[inline]
    pub(crate) fn state_mut(&mut self) -> &mut DeltaNetState {
        self.state
    }
}

impl Drop for AttachedDeltaNetScratch<'_> {
    #[inline]
    fn drop(&mut self) {
        StepScratch::swap_dn(self.scratch, self.state);
    }
}

/// Safe single-entity state accessor for batched wave inference across arbitrary shard slots.
pub(crate) trait StateAccess<S> {
    fn with_state(&mut self, idx: usize, f: impl FnOnce(&mut S));
}

/// Zero-copy slice accessor `(hidden, x)` for flat zero-paged `MinGRU` shard slabs during
/// batched wave inference (`0` allocs, `0` copies).
pub(crate) trait MinGruStateAccess {
    fn with_mingru_slices(&mut self, idx: usize, f: impl FnOnce(&mut [f32], &mut [f32]));
}

/// Adaptive-depth halting config for looped trunks (`loops > 1`): runs at least `min_loops`
/// and halts early up to `max_loops` once the RMS latent delta between loops drops `<= delta_eps`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveLoops {
    pub min_loops: u8,
    pub max_loops: u8,
    pub delta_eps: f32,
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RuntimeState {
    Recurrent(MinGruState),
    DeltaNet(DeltaNetState),
    Titans(Box<TitansState>),
}

impl RuntimeState {
    #[inline]
    pub fn reset(&mut self) {
        match self {
            Self::Recurrent(st) => st.reset(),
            Self::DeltaNet(st) => st.reset(),
            Self::Titans(st) => st.reset(),
        }
    }

    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        match (self, src) {
            (Self::Recurrent(d), Self::Recurrent(s)) => d.copy_from(s),
            (Self::DeltaNet(d), Self::DeltaNet(s)) => d.copy_from(s),
            (Self::Titans(d), Self::Titans(s)) => d.copy_from(s),
            (d, _) => d.reset(),
        }
    }

    /// O(H) L1-cache-resident finite check over the entity's post-step state (`0` allocs).
    /// Any `NaN`/`±Inf` in DeltaNet `S_t`, SWA KV, or MinGRU `h_t` propagates immediately into
    /// `o` / `x` / `hidden` on the same step.
    #[inline]
    #[must_use]
    pub fn is_finite_fast(&self) -> bool {
        match self {
            Self::Recurrent(st) => {
                st.x.iter().all(|v| v.is_finite()) && st.hidden.iter().all(|v| v.is_finite())
            }
            Self::DeltaNet(st) => {
                st.x.iter().all(|v| v.is_finite()) && st.o.iter().all(|v| v.is_finite())
            }
            Self::Titans(st) => {
                st.x.iter().all(|v| v.is_finite()) && st.o.iter().all(|v| v.is_finite())
            }
        }
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RuntimePolicy {
    MultiHead(MultiHeadPolicy),
    DeltaNet(DeltaNetPolicy),
    Titans(Box<TitansPolicy>),
}

impl RuntimePolicy {
    /// Load a `watt-train` safetensors champion (`mingru` or `deltanet`) and its embedded schema.
    ///
    /// # Errors
    /// Unsupported format, missing/invalid `input_schema`, width mismatch, or malformed tensors.
    pub fn from_bytes(
        bytes: &[u8],
        expected_in_dim: usize,
    ) -> Result<(Self, watt_train_schema::input::InputSchema), PolicyError> {
        let (h, blob) = crate::deltanet::split_safetensors(bytes).map_err(|_| {
            PolicyError::InvalidShape("unsupported checkpoint format: expected safetensors".into())
        })?;
        Self::from_parsed(&h, blob, expected_in_dim)
    }

    pub(crate) fn from_parsed(
        h: &crate::deltanet::ParsedHeader,
        blob: &[u8],
        expected_in_dim: usize,
    ) -> Result<(Self, watt_train_schema::input::InputSchema), PolicyError> {
        use watt_train_schema::input::InputSchema;
        let bad = |e: String| PolicyError::InvalidShape(format!("checkpoint input_schema: {e}"));
        let arch = h.meta.get("arch").map(String::as_str);
        if !matches!(arch, Some("mingru" | "deltanet" | "titans")) {
            return Err(PolicyError::InvalidShape(
                "unsupported checkpoint format: expected safetensors".into(),
            ));
        }
        let json = h
            .meta
            .get(watt_train_schema::export::INPUT_SCHEMA)
            .ok_or_else(|| {
                PolicyError::InvalidShape(
                    "checkpoint has no embedded input_schema; re-export it through the trainer"
                        .into(),
                )
            })?;
        let schema = InputSchema::from_json(json).map_err(|e| bad(e.to_string()))?;
        schema.validate().map_err(bad)?;
        let policy = match arch {
            Some("mingru") => Self::MultiHead(MultiHeadPolicy::from_parsed(h, blob)?),
            Some("titans") => Self::Titans(Box::new(TitansPolicy::from_parsed(h, blob)?)),
            _ => Self::DeltaNet(DeltaNetPolicy::from_parsed(h, blob)?),
        };
        if expected_in_dim != 0 && policy.input_dim() != expected_in_dim {
            return Err(PolicyError::InvalidShape(format!(
                "RuntimePolicy input_dim mismatch: checkpoint={}, expected={expected_in_dim}",
                policy.input_dim()
            )));
        }
        if schema.dim as usize != policy.input_dim() {
            return Err(bad(format!(
                "{} wide, the checkpoint input {}",
                schema.dim,
                policy.input_dim()
            )));
        }
        let ref_dim = policy.ref_dim();
        if ref_dim > 0 {
            let want = schema.ref_slots.len() * watt_train_schema::REF_CTX_DIM;
            if ref_dim != want {
                return Err(bad(format!(
                    "event_ref_dim {ref_dim} != {} ref_slots * {}",
                    schema.ref_slots.len(),
                    watt_train_schema::REF_CTX_DIM
                )));
            }
        }
        if let Some(raw) = h.meta.get(watt_train_schema::export::PARITY_PROBE) {
            verify_parity_probe(&policy, raw)?;
        }
        Ok((policy, schema))
    }

    #[inline]
    #[must_use]
    pub fn ref_dim(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.event.as_ref().map_or(0, |e| e.ref_dim),
            Self::DeltaNet(p) => p.event.as_ref().map_or(0, |e| e.ref_dim),
            Self::Titans(p) => p.event.as_ref().map_or(0, |e| e.ref_dim),
        }
    }

    #[inline]
    #[must_use]
    pub const fn arch_name(&self) -> &'static str {
        match self {
            Self::MultiHead(_) => "mingru",
            Self::DeltaNet(_) => "deltanet",
            Self::Titans(_) => "titans",
        }
    }

    #[inline]
    #[must_use]
    pub fn input_dim(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.obs_dim,
            Self::DeltaNet(p) => p.obs_dim,
            Self::Titans(p) => p.obs_dim,
        }
    }

    #[must_use]
    pub fn new_state(&self) -> RuntimeState {
        match self {
            Self::MultiHead(p) => RuntimeState::Recurrent(p.new_state()),
            Self::DeltaNet(p) => RuntimeState::DeltaNet(p.new_state()),
            Self::Titans(p) => RuntimeState::Titans(Box::new(p.new_state())),
        }
    }

    #[inline]
    #[must_use]
    pub fn num_heads(&self) -> usize {
        self.heads().len()
    }

    #[inline]
    #[must_use]
    pub fn heads(&self) -> &[DecisionHead] {
        match self {
            Self::MultiHead(p) => &p.heads,
            Self::DeltaNet(p) => &p.heads,
            Self::Titans(p) => &p.heads,
        }
    }

    #[inline]
    #[must_use]
    pub fn head_output_dim(&self, head_idx: usize) -> Option<usize> {
        self.heads().get(head_idx).map(|h| h.num_actions)
    }

    #[inline]
    #[must_use]
    pub const fn hidden(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.hidden,
            Self::DeltaNet(p) => p.hidden,
            Self::Titans(p) => p.hidden,
        }
    }

    #[inline]
    #[must_use]
    pub fn features<'a>(&self, state: &'a RuntimeState) -> Option<&'a [f32]> {
        match (self, state) {
            (Self::MultiHead(p), RuntimeState::Recurrent(st)) => st.x.get(..p.hidden),
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => st.x.get(..p.hidden),
            (Self::Titans(p), RuntimeState::Titans(st)) => st.x.get(..p.hidden),
            _ => None,
        }
    }

    /// Project logits/outputs for `head_idx` from current `state` (`0` allocations).
    pub fn head_logits(
        &self,
        head_idx: usize,
        state: &RuntimeState,
        logits_out: &mut [f32],
    ) -> Result<usize, PolicyError> {
        let Some(x) = self.features(state) else {
            return Err(PolicyError::InvalidShape(format!(
                "head_logits requires MultiHead/DeltaNet + matching state (got {})",
                self.arch_name()
            )));
        };
        let head = self.heads().get(head_idx).ok_or_else(|| {
            PolicyError::InvalidShape(format!(
                "head_idx {head_idx} out of range (num_heads={})",
                self.num_heads()
            ))
        })?;
        if logits_out.len() < head.num_actions {
            return Err(PolicyError::InvalidShape(format!(
                "logits_out len {} < head {head_idx} dim {}",
                logits_out.len(),
                head.num_actions
            )));
        }
        head.project(x, &mut logits_out[..head.num_actions]);
        Ok(head.num_actions)
    }

    #[inline]
    #[must_use]
    pub const fn loops(&self) -> u8 {
        match self {
            Self::MultiHead(p) => {
                if p.loops > 1 {
                    p.loops
                } else {
                    1
                }
            }
            Self::DeltaNet(p) => {
                if p.loops > 1 {
                    p.loops
                } else {
                    1
                }
            }
            Self::Titans(p) => {
                if p.loops > 1 {
                    p.loops
                } else {
                    1
                }
            }
        }
    }

    /// Advance `state`'s trunk with optional adaptive-depth halting (`0` allocs).
    #[inline]
    pub(crate) fn step_trunk_event_adaptive_with<R: crate::deltanet::MatvecRunner>(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut RuntimeState,
        adaptive: Option<AdaptiveLoops>,
        quant: Option<&BulkQuant>,
        runner: &R,
    ) -> Result<u8, PolicyError> {
        let ran = match (self, state) {
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => p.step_event_adaptive_with(
                obs,
                ev,
                st,
                adaptive,
                quant.and_then(BulkQuant::as_deltanet),
                runner,
            ),
            (Self::MultiHead(p), RuntimeState::Recurrent(st)) => p.step_event_adaptive_with(
                obs,
                ev,
                st,
                adaptive,
                quant.and_then(BulkQuant::as_mingru),
            ),
            (Self::Titans(p), RuntimeState::Titans(st)) => {
                p.step_event_adaptive_with(obs, ev, adaptive, st)
            }
            _ => {
                return Err(PolicyError::InvalidShape(
                    "RuntimeState variant does not match RuntimePolicy architecture".into(),
                ))
            }
        };
        Ok(ran)
    }

    /// Advance `state` by one event and invoke `f(head_idx, head_output)` per head (`0` allocs).
    ///
    /// # Errors
    /// State variant mismatch or too-small `scratch`.
    pub fn step_event<F: FnMut(usize, &[f32])>(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut RuntimeState,
        scratch: &mut [f32],
        f: F,
    ) -> Result<(), PolicyError> {
        self.step_event_adaptive(obs, ev, state, scratch, None, f)
            .map(|_| ())
    }

    /// Advance `state` with optional adaptive-depth halting and invoke `f(head_idx, head_output)` (`0` allocs).
    pub fn step_event_adaptive<F: FnMut(usize, &[f32])>(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut RuntimeState,
        scratch: &mut [f32],
        adaptive: Option<AdaptiveLoops>,
        f: F,
    ) -> Result<u8, PolicyError> {
        self.step_event_adaptive_with(
            obs,
            ev,
            state,
            scratch,
            adaptive,
            None,
            &crate::deltanet::SerialMatvec,
            f,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_event_adaptive_with<
        R: crate::deltanet::MatvecRunner,
        F: FnMut(usize, &[f32]),
    >(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut RuntimeState,
        scratch: &mut [f32],
        adaptive: Option<AdaptiveLoops>,
        quant: Option<&BulkQuant>,
        runner: &R,
        mut f: F,
    ) -> Result<u8, PolicyError> {
        let ran = self.step_trunk_event_adaptive_with(obs, ev, state, adaptive, quant, runner)?;
        let x = self
            .features(state)
            .expect("step_trunk_event validated state");
        for (h, head) in self.heads().iter().enumerate() {
            let dim = head.num_actions;
            if scratch.len() < dim {
                return Err(PolicyError::InvalidShape(format!(
                    "logits_out len {} < head {h} dim {dim}",
                    scratch.len()
                )));
            }
            head.project(x, &mut scratch[..dim]);
            f(h, &scratch[..dim]);
        }
        Ok(ran)
    }
}

/// Replay optional `__metadata__.parity_probe` golden steps on a fresh state and fail loud with
/// [`PolicyError::ParityMismatch`] if any head output diverges by more than `tol` (default `1e-3`).
fn verify_parity_probe(policy: &RuntimePolicy, raw: &str) -> Result<(), PolicyError> {
    use watt_train_schema::json::{parse, Value};

    let bad = |msg: String| PolicyError::Parse(format!("parity_probe: {msg}"));
    let root = parse(raw).map_err(|e| bad(e.to_string()))?;
    let Value::Obj(fields) = root else {
        return Err(bad("expected JSON object".into()));
    };
    let get = |k: &str| fields.iter().find(|(fk, _)| fk == k).map(|(_, v)| v);
    let tol = match get("tol") {
        Some(Value::Num(s)) => s
            .parse::<f32>()
            .ok()
            .filter(|t| t.is_finite() && *t > 0.0)
            .ok_or_else(|| bad(format!("invalid tol `{s}`")))?,
        None | Some(Value::Null) => 1e-3,
        Some(_) => return Err(bad("tol must be a number".into())),
    };
    let Some(Value::Arr(steps)) = get("steps") else {
        return Err(bad("missing steps array".into()));
    };
    let parse_f32_arr = |v: &Value, name: &str| -> Result<Vec<f32>, PolicyError> {
        let Value::Arr(xs) = v else {
            return Err(bad(format!("{name} must be an array")));
        };
        xs.iter()
            .map(|x| match x {
                Value::Num(s) => s
                    .parse::<f32>()
                    .map_err(|_| bad(format!("invalid float `{s}` in {name}"))),
                _ => Err(bad(format!("non-number in {name}"))),
            })
            .collect()
    };
    let max_head = (0..policy.num_heads())
        .filter_map(|h| policy.head_output_dim(h))
        .max()
        .unwrap_or(1)
        .max(1);
    let mut state = policy.new_state();
    let mut scratch = vec![0.0f32; max_head];
    for (step_idx, sv) in steps.iter().enumerate() {
        let Value::Obj(sf) = sv else {
            return Err(bad(format!("step {step_idx} must be an object")));
        };
        let sget = |k: &str| sf.iter().find(|(fk, _)| fk == k).map(|(_, v)| v);
        let obs = parse_f32_arr(
            sget("obs").ok_or_else(|| bad(format!("step {step_idx} missing obs")))?,
            "obs",
        )?;
        let stream_id = match sget("stream_id") {
            Some(Value::Num(s)) => s
                .parse::<u16>()
                .map_err(|_| bad(format!("step {step_idx} invalid stream_id `{s}`")))?,
            None | Some(Value::Null) => 0,
            _ => return Err(bad(format!("step {step_idx} stream_id must be integer"))),
        };
        let tenant_id = match sget("tenant_id") {
            Some(Value::Num(s)) => s
                .parse::<u32>()
                .map_err(|_| bad(format!("step {step_idx} invalid tenant_id `{s}`")))?,
            None | Some(Value::Null) => 0,
            _ => return Err(bad(format!("step {step_idx} tenant_id must be integer"))),
        };
        let dt_s = match sget("dt_s") {
            Some(Value::Num(s)) => s
                .parse::<f32>()
                .map_err(|_| bad(format!("step {step_idx} invalid dt_s `{s}`")))?,
            None | Some(Value::Null) => 0.0,
            _ => return Err(bad(format!("step {step_idx} dt_s must be number"))),
        };
        let ref_ctx = match sget("ref_ctx") {
            Some(v @ Value::Arr(_)) => Some(parse_f32_arr(v, "ref_ctx")?),
            None | Some(Value::Null) => None,
            _ => return Err(bad(format!("step {step_idx} ref_ctx must be array"))),
        };
        let emb_owned: Option<(f32, Vec<u8>)> = match sget("emb_i8") {
            Some(Value::Obj(ef)) => {
                let eget = |k: &str| ef.iter().find(|(fk, _)| fk == k).map(|(_, v)| v);
                let scale = match eget("scale") {
                    Some(Value::Num(s)) => s
                        .parse::<f32>()
                        .map_err(|_| bad(format!("step {step_idx} invalid emb_i8.scale")))?,
                    _ => return Err(bad(format!("step {step_idx} missing emb_i8.scale"))),
                };
                let Some(Value::Arr(qs)) = eget("q") else {
                    return Err(bad(format!("step {step_idx} missing emb_i8.q")));
                };
                let mut bytes = Vec::with_capacity(qs.len());
                for qv in qs {
                    let Value::Num(s) = qv else {
                        return Err(bad(format!("step {step_idx} non-int in emb_i8.q")));
                    };
                    let b = s.parse::<i8>().map_err(|_| {
                        bad(format!("step {step_idx} invalid i8 `{s}` in emb_i8.q"))
                    })?;
                    bytes.push(b as u8);
                }
                Some((scale, bytes))
            }
            None | Some(Value::Null) => None,
            _ => return Err(bad(format!("step {step_idx} emb_i8 must be object"))),
        };
        let Some(Value::Arr(want_heads)) = sget("heads") else {
            return Err(bad(format!("step {step_idx} missing heads")));
        };
        if want_heads.len() != policy.num_heads() {
            return Err(bad(format!(
                "step {step_idx} heads len {} != policy {}",
                want_heads.len(),
                policy.num_heads()
            )));
        }
        let mut expected = Vec::with_capacity(want_heads.len());
        for (h_idx, hv) in want_heads.iter().enumerate() {
            expected.push(parse_f32_arr(hv, &format!("heads[{h_idx}]"))?);
        }
        let ev = crate::events::EventInput {
            stream_id,
            tenant_id,
            dt_s,
            emb_i8: emb_owned.as_ref().map(|(sc, q)| (*sc, q.as_slice())),
            ref_ctx: ref_ctx.as_deref(),
        };
        let mut mismatch: Option<(usize, f32)> = None;
        policy.step_event(&obs, &ev, &mut state, &mut scratch, |h_idx, got| {
            if mismatch.is_some() {
                return;
            }
            let want = &expected[h_idx];
            if got.len() != want.len() {
                mismatch = Some((h_idx, f32::INFINITY));
                return;
            }
            let mut max_d = 0.0f32;
            for (&g, &w) in got.iter().zip(want.iter()) {
                if !g.is_finite() || !w.is_finite() {
                    mismatch = Some((h_idx, f32::INFINITY));
                    return;
                }
                let d = (g - w).abs();
                if d > max_d {
                    max_d = d;
                }
            }
            if max_d > tol {
                mismatch = Some((h_idx, max_d));
            }
        })?;
        if let Some((head, max_diff)) = mismatch {
            return Err(PolicyError::ParityMismatch {
                step: step_idx,
                head,
                max_diff,
                tol,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multihead::{DecisionHead, HeadKind};

    /// One plain step through [`RuntimePolicy::step_event`]; head 0's outputs into `out`.
    fn step(pol: &RuntimePolicy, obs: &[f32], st: &mut RuntimeState, out: &mut [f32]) {
        let ev = crate::events::EventInput {
            stream_id: 0,
            tenant_id: 0,
            dt_s: 0.0,
            emb_i8: None,
            ref_ctx: None,
        };
        let mut scratch = [0.0f32; 8];
        pol.step_event(obs, &ev, st, &mut scratch, |h, o| {
            if h == 0 {
                out.copy_from_slice(&o[..out.len()]);
            }
        })
        .unwrap();
    }

    #[test]
    fn runtime_policy_pure_continuous_head0_populates_outputs() {
        let mh = MultiHeadPolicy {
            obs_dim: 4,
            hidden: 8,
            num_layers: 1,
            enc_w: vec![0.25; 8 * 4],
            enc_b: vec![0.1; 8],
            layers_interleaved: vec![0.05; 3 * 8 * 8],
            layers_bias: vec![0.0; 3 * 8],
            heads: vec![DecisionHead::with_kind(
                "cont_price",
                HeadKind::Continuous,
                3,
                8,
                vec![0.3; 3 * 8],
                vec![0.5, -0.25, 1.25],
            )
            .unwrap()],
            value_w: vec![0.1; 8],
            value_b: 0.2,
            event: None,
            loops: 1,
            mhc_params: Vec::new(),
        };
        // Reference direct MultiHeadPolicy projection
        let mut ref_st = mh.new_state();
        let obs = [0.5f32, -0.25, 0.75, 1.0];
        mh.step_trunk(&obs, &mut ref_st);
        let mut ref_out = [0.0f32; 3];
        assert!(mh.head_logits(0, &ref_st, &mut ref_out));
        assert!(ref_out.iter().any(|&v| v.abs() > 1e-4));

        let pol = RuntimePolicy::MultiHead(mh);
        let mut st = pol.new_state();
        let mut out = [0.0f32; 3];
        step(&pol, &obs, &mut st, &mut out);
        for (got, want) in out.iter().zip(ref_out.iter()) {
            assert!(
                (got - want).abs() < 1e-6,
                "pure-continuous step mismatch: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn runtime_policy_step_head_and_head_logits_work_for_secondary_heads() {
        let mh = MultiHeadPolicy {
            obs_dim: 4,
            hidden: 8,
            num_layers: 1,
            enc_w: vec![0.15; 8 * 4],
            enc_b: vec![0.05; 8],
            layers_interleaved: vec![0.04; 3 * 8 * 8],
            layers_bias: vec![0.0; 3 * 8],
            heads: vec![
                DecisionHead::with_kind(
                    "act0",
                    HeadKind::Discrete,
                    2,
                    8,
                    vec![0.1; 2 * 8],
                    vec![0.1, -0.1],
                )
                .unwrap(),
                DecisionHead::with_kind(
                    "act1",
                    HeadKind::Discrete,
                    3,
                    8,
                    vec![0.2; 3 * 8],
                    vec![0.25, -0.5, 0.75],
                )
                .unwrap(),
                DecisionHead::with_kind(
                    "reg2",
                    HeadKind::Continuous,
                    1,
                    8,
                    vec![0.4; 8],
                    vec![2.0],
                )
                .unwrap(),
            ],
            value_w: vec![0.05; 8],
            value_b: 0.3,
            event: None,
            loops: 1,
            mhc_params: Vec::new(),
        };
        let mut ref_st = mh.new_state();
        let obs = [0.4f32, 0.2, -0.1, 0.8];
        mh.step_trunk(&obs, &mut ref_st);
        let mut ref_h1 = [0.0f32; 3];
        let mut ref_h2 = [0.0f32; 1];
        mh.head_logits(1, &ref_st, &mut ref_h1);
        mh.head_logits(2, &ref_st, &mut ref_h2);

        let pol = RuntimePolicy::MultiHead(mh);
        assert_eq!(pol.num_heads(), 3);
        assert_eq!(pol.head_output_dim(0), Some(2));
        assert_eq!(pol.head_output_dim(1), Some(3));
        assert_eq!(pol.head_output_dim(2), Some(1));
        assert_eq!(pol.head_output_dim(3), None);

        // 1. step_event steps the trunk; head_logits(1, ..) projects head 1
        let mut st = pol.new_state();
        let mut h0_out = [0.0f32; 2];
        step(&pol, &obs, &mut st, &mut h0_out);
        let mut h1_out = [0.0f32; 3];
        assert_eq!(pol.head_logits(1, &st, &mut h1_out).unwrap(), 3);
        for (got, want) in h1_out.iter().zip(ref_h1.iter()) {
            assert!((got - want).abs() < 1e-6);
        }

        // 2. head_logits(2, &st, ...) reads head 2 without re-stepping the trunk
        let mut h2_out = [0.0f32; 1];
        let written = pol.head_logits(2, &st, &mut h2_out).unwrap();
        assert_eq!(written, 1);
        assert!((h2_out[0] - ref_h2[0]).abs() < 1e-6);

        // 3. Out-of-range head returns Err
        assert!(pol.head_logits(3, &st, &mut h1_out).is_err());
    }

    #[test]
    fn runtime_policy_loads_safetensors_with_a_schema_and_refuses_the_rest() {
        use crate::deltanet::{DeltaNetLayer, DeltaNetPolicy};

        let obs_dim = 6;
        let hidden = 16;
        let n_heads = 4;
        let pd = 3 * hidden + 2 * n_heads;
        let dn = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 1,
            loops: 1,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_pre_norm: false,
            final_norm: false,
            g_logit_cap: None,
            qk_norm: false,
            mhc_params: Vec::new(),
            enc_w: vec![0.1; hidden * obs_dim],
            enc_b: vec![0.05; hidden],
            layers: vec![DeltaNetLayer {
                w_in: vec![0.05; pd * hidden],
                b_in: vec![0.0; pd],
                w_out: vec![0.05; hidden * hidden],
                b_out: vec![0.0; hidden],
            }],
            swa_layers: Vec::new(),
            moe_layers: Vec::new(),
            heads: vec![
                DecisionHead::with_kind(
                    "act0",
                    HeadKind::Discrete,
                    3,
                    hidden,
                    vec![0.2; 3 * hidden],
                    vec![0.1, -0.1, 0.2],
                )
                .unwrap(),
                DecisionHead::with_kind(
                    "reg1",
                    HeadKind::Continuous,
                    2,
                    hidden,
                    vec![0.15; 2 * hidden],
                    vec![1.0, -0.5],
                )
                .unwrap(),
            ],
            critic_w: vec![0.1; hidden],
            critic_b: vec![0.25],
            event: None,
        };

        let schema = crate::deltanet::test_schema(obs_dim);
        let bytes = dn.to_safetensors_bytes(&schema);
        let (pol, got) = RuntimePolicy::from_bytes(&bytes, obs_dim).unwrap();
        assert_eq!(got, schema);
        assert_eq!(pol.arch_name(), "deltanet");
        assert_eq!(pol.num_heads(), 2);
        assert_eq!(pol.head_output_dim(0), Some(3));
        assert_eq!(pol.head_output_dim(1), Some(2));
        assert_eq!(RuntimePolicy::from_bytes(&bytes, 0).unwrap().1, schema);

        let mut st = pol.new_state();
        let obs = [0.5f32, -0.25, 0.75, 1.0, -0.5, 0.25];
        let mut h0 = [0.0f32; 3];
        let mut h1 = [0.0f32; 2];
        step(&pol, &obs, &mut st, &mut h0);
        assert!(h0.iter().any(|&v| v.abs() > 1e-4));
        assert_eq!(pol.head_logits(1, &st, &mut h1).unwrap(), 2);
        assert!(h1.iter().any(|&v| v.abs() > 1e-4));

        let err = |b: &[u8], dim: usize| RuntimePolicy::from_bytes(b, dim).unwrap_err().to_string();
        assert!(err(&bytes, obs_dim + 1).contains("input_dim mismatch"));
        // A file whose schema is not as wide as its input.
        let narrow = dn.to_safetensors_bytes(&crate::deltanet::test_schema(obs_dim - 1));
        assert!(err(&narrow, 0).contains("input_schema"));
        // No embedded schema: the same file with the key renamed (same length, same offsets).
        let key = watt_train_schema::export::INPUT_SCHEMA.as_bytes();
        let at = bytes.windows(key.len()).position(|w| w == key).unwrap();
        let mut bare = bytes.clone();
        bare[at] = b'x';
        assert!(err(&bare, 0)
            .contains("checkpoint has no embedded input_schema; re-export it through the trainer"));
        // Not safetensors (an old binary payload), or safetensors of another arch.
        let unsupported = "unsupported checkpoint format: expected safetensors";
        let mut old = b"WRL6".to_vec();
        old.extend_from_slice(&[0u8; 64]);
        assert!(err(&old, 0).contains(unsupported));
        let arch = bytes.windows(8).position(|w| w == b"deltanet").unwrap();
        let mut other = bytes.clone();
        other[arch] = b'x';
        assert!(err(&other, 0).contains(unsupported));
    }
}
