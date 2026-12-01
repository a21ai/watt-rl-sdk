//! Closed-loop Shadow/Live Decision & Reward Logger + `MinGruState` Checkpoints.
//!
//! Persists recurrent hidden state `h_t` into RocksDB `CF_RL_STATE` (surviving restarts
//! with zero warm-up amnesia) and logs `(obs, h_t, actions, realized_reward, done)` back
//! onto `CF_TAPE` so every business automatically becomes a self-labeling RL dataset.
//!
//! All hot paths reuse caller buffers and perform **`0` heap allocations**.

use crate::policy::MinGruState;
use crate::tape::{
    encode_record_slices, encode_record_slices_tagged, record_flags, RecordKind, TapeError, TapeKey,
};

/// Magic header for `CF_RL_STATE` binary checkpoints (`"WRS1"`).
pub const STATE_CKPT_MAGIC: [u8; 4] = *b"WRS1";
const STATE_CKPT_HEADER_BYTES: usize = 32;

/// Metadata restored alongside `MinGruState::hidden`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointMeta {
    pub ts_ms: i64,
    pub step: u64,
    pub policy_hash: u64,
    pub hidden_len: usize,
}

/// Encode `state.hidden` + metadata into `buf` for RocksDB `CF_RL_STATE` (`0` allocs once warmed).
pub fn encode_state_checkpoint(
    state: &MinGruState,
    ts_ms: i64,
    step: u64,
    policy_hash: u64,
    buf: &mut Vec<u8>,
) {
    let total = STATE_CKPT_HEADER_BYTES + state.hidden.len() * 4;
    buf.clear();
    if buf.capacity() < total {
        buf.reserve(total - buf.capacity());
    }
    buf.extend_from_slice(&STATE_CKPT_MAGIC);
    buf.extend_from_slice(&(state.hidden.len() as u32).to_le_bytes());
    buf.extend_from_slice(&ts_ms.to_le_bytes());
    buf.extend_from_slice(&step.to_le_bytes());
    buf.extend_from_slice(&policy_hash.to_le_bytes());
    for &v in &state.hidden {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

/// Restore `state.hidden` in-place from a `CF_RL_STATE` checkpoint (`0` allocations).
///
/// Returns `Err(TapeError::Truncated)` if the blob is malformed or its `hidden_len`
/// does not match `state.hidden.len()`.
pub fn decode_state_checkpoint(
    bytes: &[u8],
    state: &mut MinGruState,
) -> Result<CheckpointMeta, TapeError> {
    if bytes.len() < STATE_CKPT_HEADER_BYTES || bytes[0..4] != STATE_CKPT_MAGIC {
        return Err(TapeError::Truncated);
    }
    let hidden_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if hidden_len != state.hidden.len() || bytes.len() < STATE_CKPT_HEADER_BYTES + hidden_len * 4 {
        return Err(TapeError::Truncated);
    }
    let ts_ms = i64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let step = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    let policy_hash = u64::from_le_bytes([
        bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
    ]);
    let data = &bytes[STATE_CKPT_HEADER_BYTES..STATE_CKPT_HEADER_BYTES + hidden_len * 4];
    for (&chunk, slot) in data.as_chunks::<4>().0.iter().zip(state.hidden.iter_mut()) {
        *slot = f32::from_le_bytes(chunk);
    }
    Ok(CheckpointMeta {
        ts_ms,
        step,
        policy_hash,
        hidden_len,
    })
}

/// Zero-allocation closed-loop decision & reward logger writing directly to any
/// `CF_TAPE` sink (`FnMut(TapeKey, &[u8])`).
#[derive(Debug)]
pub struct ShadowLogger {
    tenant_id: u32,
    stream_id: u16,
    schema_hash: u64,
    next_seq: u64,
    scratch: Vec<u8>,
}

impl ShadowLogger {
    /// Create a logger with a pre-sized scratch buffer so subsequent `log_*` calls
    /// execute with **`0` heap allocations**.
    #[must_use]
    pub fn new(tenant_id: u32, stream_id: u16, start_seq: u64, scratch_capacity: usize) -> Self {
        Self {
            tenant_id,
            stream_id,
            schema_hash: 0,
            next_seq: start_seq,
            scratch: Vec::with_capacity(scratch_capacity.max(256)),
        }
    }

    /// Tag every logged `WT02` decision record with `FeatureCodec::schema_hash()` so mixed-schema
    /// tapes can never collide during `EpisodeExporter` or `VerifiedEngine` replay.
    #[inline]
    #[must_use]
    pub const fn with_schema_hash(mut self, schema_hash: u64) -> Self {
        self.schema_hash = schema_hash;
        self
    }

    /// Update the `schema_hash` stamped onto subsequent logged records.
    #[inline]
    pub fn set_schema_hash(&mut self, schema_hash: u64) {
        self.schema_hash = schema_hash;
    }

    #[inline]
    #[must_use]
    pub const fn schema_hash(&self) -> u64 {
        self.schema_hash
    }

    #[inline]
    #[must_use]
    pub const fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// Log a closed-loop `(obs, h_t, actions, reward, done)` decision record directly
    /// to `sink` (`0` heap allocations once scratch buffer is sized).
    #[allow(clippy::too_many_arguments)]
    pub fn log_decision<E>(
        &mut self,
        ts_ms: i64,
        obs: &[f32],
        actions: &[i32],
        hidden: &[f32],
        reward: f32,
        done: bool,
        shadow: bool,
        mut sink: impl FnMut(TapeKey, &[u8]) -> Result<(), E>,
    ) -> Result<TapeKey, LogError<E>> {
        let mut flags = record_flags::HAS_REWARD;
        if done {
            flags |= record_flags::DONE;
        }
        if shadow {
            flags |= record_flags::SHADOW;
        }
        if self.schema_hash != 0 {
            encode_record_slices_tagged(
                RecordKind::Decision,
                flags,
                ts_ms,
                self.tenant_id,
                self.stream_id,
                self.schema_hash,
                obs,
                actions,
                hidden,
                reward,
                &mut self.scratch,
            )
            .map_err(LogError::Encode)?;
        } else {
            encode_record_slices(
                RecordKind::Decision,
                flags,
                ts_ms,
                self.tenant_id,
                self.stream_id,
                obs,
                actions,
                hidden,
                reward,
                &mut self.scratch,
            )
            .map_err(LogError::Encode)?;
        }
        let key = TapeKey::from_ts_ms(ts_ms, self.next_seq);
        self.next_seq = self.next_seq.wrapping_add(1);
        sink(key, &self.scratch).map_err(LogError::Sink)?;
        Ok(key)
    }

    /// Log a delayed realized reward record onto the same `CF_TAPE` (`0` allocations).
    pub fn log_reward<E>(
        &mut self,
        ts_ms: i64,
        reward: f32,
        done: bool,
        mut sink: impl FnMut(TapeKey, &[u8]) -> Result<(), E>,
    ) -> Result<TapeKey, LogError<E>> {
        let mut flags = record_flags::HAS_REWARD;
        if done {
            flags |= record_flags::DONE;
        }
        encode_record_slices(
            RecordKind::Reward,
            flags,
            ts_ms,
            self.tenant_id,
            self.stream_id,
            &[],
            &[],
            &[],
            reward,
            &mut self.scratch,
        )
        .map_err(LogError::Encode)?;
        let key = TapeKey::from_ts_ms(ts_ms, self.next_seq);
        self.next_seq = self.next_seq.wrapping_add(1);
        sink(key, &self.scratch).map_err(LogError::Sink)?;
        Ok(key)
    }

    /// Log a delayed realized reward correlated back to an earlier decision's `TapeKey::seq()`
    /// (`0` allocations).
    ///
    /// Used for multi-horizon credit assignment (e.g. Clip-RL YouTube APV% 24–72h later,
    /// ASG Glass closed job revenue days later, Shreddy's shrinkage/stockout hours later).
    /// [`crate::export::EpisodeExporter`] with `join_delayed_rewards: true` automatically
    /// folds these delayed rewards onto the exact target step in `rew.bin`.
    pub fn log_correlated_reward<E>(
        &mut self,
        ts_ms: i64,
        decision_seq: u64,
        reward: f32,
        done: bool,
        mut sink: impl FnMut(TapeKey, &[u8]) -> Result<(), E>,
    ) -> Result<TapeKey, LogError<E>> {
        let mut flags = record_flags::HAS_REWARD;
        if done {
            flags |= record_flags::DONE;
        }
        let seq_words = [
            decision_seq as u32 as i32,
            (decision_seq >> 32) as u32 as i32,
        ];
        encode_record_slices(
            RecordKind::Reward,
            flags,
            ts_ms,
            self.tenant_id,
            self.stream_id,
            &[],
            &seq_words,
            &[],
            reward,
            &mut self.scratch,
        )
        .map_err(LogError::Encode)?;
        let key = TapeKey::from_ts_ms(ts_ms, self.next_seq);
        self.next_seq = self.next_seq.wrapping_add(1);
        sink(key, &self.scratch).map_err(LogError::Sink)?;
        Ok(key)
    }
}

/// Error returned by [`ShadowLogger`].
#[derive(Debug)]
pub enum LogError<E> {
    Encode(TapeError),
    Sink(E),
}
