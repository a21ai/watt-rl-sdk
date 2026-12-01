//! Universal zero-dependency, zero-allocation Event Tape (`CF_TAPE`) primitives.
//!
//! Designed so Business #1–#100 (Shreddy's Tacos, ASG Glass, Quant, Clip-RL, …) share
//! one canonical RocksDB key layout, one compact binary envelope, and one zero-alloc
//! sliding-window feature extractor:
//!
//! - [`TapeKey`]: 16-byte lexicographic key `[YYYYMMDD (8B ASCII) | seq u64 BE (8B)]`
//!   (8-byte prefix bloom-filter friendly for single-day and date-range scans).
//! - [`TapeRecord`] & [`TapeRecordRef`]: compact binary envelope with buffer-reusing
//!   [`TapeRecord::encode_into`] (`0` allocs once warmed) and zero-copy borrowed
//!   [`TapeRecordRef::decode`] (`0` allocs directly over RocksDB value slices).
//! - [`SlidingWindowExtractor`]: fixed-size stack/inline sliding window turning
//!   heterogeneous business streams into dense `obs: [f32; D]` vectors with `0` allocs.

use std::fmt;

/// Wire version of the universal `CF_TAPE` binary envelope.
pub const TAPE_ENVELOPE_VERSION: u8 = 1;

/// Collision-free 4-byte magic prefix (`"WT02"`) for mixed `CF_TAPE` migrations
/// (e.g. alongside legacy `postcard` records whose enum discriminant can also be `1`).
pub const TAPE_ENVELOPE_MAGIC: [u8; 4] = *b"WT02";

/// Fixed 28-byte header size:
/// `version(1) | kind(1) | flags(2) | ts_ms(8) | tenant_id(4) | stream_id(2) |
///  n_feat(2) | n_act(2) | n_hidden(2) | reward(4)`.
pub const TAPE_HEADER_BYTES: usize = 28;

/// 16-byte lexicographic RocksDB key: `[YYYYMMDD (8B ASCII) | seq u64 BE (8B)]`.
///
/// The first 8 bytes form an exact calendar-day prefix (`b"20261130"`), making
/// RocksDB 8-byte prefix bloom filters and day-bounded `prefix_iterator` scans O(1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TapeKey(pub [u8; 16]);

impl TapeKey {
    /// Construct from an 8-byte ASCII date (`*b"20261130"`) and monotonic sequence number.
    #[inline]
    #[must_use]
    pub const fn new(yyyymmdd: [u8; 8], seq: u64) -> Self {
        let s = seq.to_be_bytes();
        Self([
            yyyymmdd[0],
            yyyymmdd[1],
            yyyymmdd[2],
            yyyymmdd[3],
            yyyymmdd[4],
            yyyymmdd[5],
            yyyymmdd[6],
            yyyymmdd[7],
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
        ])
    }

    /// Construct from a UTC Unix timestamp in milliseconds and sequence number
    /// using zero-dependency Howard Hinnant civil-from-days arithmetic (`0` allocs).
    #[inline]
    #[must_use]
    pub const fn from_ts_ms(ts_ms: i64, seq: u64) -> Self {
        let day = yyyymmdd_from_ts_ms(ts_ms);
        Self::new(day, seq)
    }

    /// Construct a local business-day [`TapeKey`] with timezone offset & rollover hour
    /// (`const fn`, `0` allocs, zero dependencies).
    ///
    /// Example: Shreddy's Tacos in `America/Denver` (`UTC-7`, 2am close) passes
    /// `tz_offset_secs = -7 * 3600`, `day_cutoff_hour = 2`, so 1:30am local still
    /// groups under the previous evening's business day.
    #[inline]
    #[must_use]
    pub const fn from_ts_ms_offset(
        ts_ms: i64,
        tz_offset_secs: i32,
        day_cutoff_hour: u8,
        seq: u64,
    ) -> Self {
        let shift_ms = (tz_offset_secs as i64) * 1_000 - (day_cutoff_hour as i64) * 3_600_000;
        let adjusted = ts_ms.saturating_add(shift_ms);
        Self::new(yyyymmdd_from_ts_ms(adjusted), seq)
    }

    /// Parse a 16-byte slice (e.g. from RocksDB iterator key) into a [`TapeKey`].
    #[inline]
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Option<Self> {
        let arr: [u8; 16] = bytes.try_into().ok()?;
        Some(Self(arr))
    }

    /// Raw 16-byte key slice for RocksDB `put` / `get` / `seek`.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// 8-byte calendar-day prefix (`YYYYMMDD`) for RocksDB prefix bloom scans.
    #[inline]
    #[must_use]
    pub const fn day_prefix(&self) -> [u8; 8] {
        [
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ]
    }

    /// Monotonic `seq` decoded from the big-endian trailing 8 bytes.
    #[inline]
    #[must_use]
    pub const fn seq(&self) -> u64 {
        u64::from_be_bytes([
            self.0[8], self.0[9], self.0[10], self.0[11], self.0[12], self.0[13], self.0[14],
            self.0[15],
        ])
    }

    /// Numeric `YYYYMMDD` date integer (e.g. `20261130`) for range bounds and metadata.
    #[inline]
    #[must_use]
    pub const fn day_u32(&self) -> u32 {
        let mut out = 0u32;
        let mut i = 0;
        while i < 8 {
            let d = self.0[i].saturating_sub(b'0') as u32;
            out = out * 10 + d;
            i += 1;
        }
        out
    }
}

/// Convert UTC Unix timestamp in milliseconds to 8 ASCII bytes `YYYYMMDD`.
#[inline]
#[must_use]
pub const fn yyyymmdd_from_ts_ms(ts_ms: i64) -> [u8; 8] {
    let secs = ts_ms.div_euclid(1_000);
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32; // [1, 12]
    let raw_year = if m <= 2 { y + 1 } else { y };
    let year = if raw_year < 0 {
        0
    } else if raw_year > 9999 {
        9999
    } else {
        raw_year as u32
    };
    [
        b'0' + ((year / 1000) % 10) as u8,
        b'0' + ((year / 100) % 10) as u8,
        b'0' + ((year / 10) % 10) as u8,
        b'0' + (year % 10) as u8,
        b'0' + ((m / 10) % 10) as u8,
        b'0' + (m % 10) as u8,
        b'0' + ((d / 10) % 10) as u8,
        b'0' + (d % 10) as u8,
    ]
}

/// Semantic kind of a universal `CF_TAPE` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RecordKind {
    /// Raw business / sensor / market event (POS order, camera tick, CRM event, tick).
    Event = 0,
    /// Closed-loop policy decision (`obs`, `actions`, optional `h_t`, shadow/live flag).
    Decision = 1,
    /// Realized delayed or immediate reward + terminal flag.
    Reward = 2,
    /// Persisted `MinGruState` (`h_t`) recurrent checkpoint.
    Checkpoint = 3,
}

impl RecordKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Event),
            1 => Some(Self::Decision),
            2 => Some(Self::Reward),
            3 => Some(Self::Checkpoint),
            _ => None,
        }
    }
}

/// Bitflags carried in `TapeRecord::flags`.
pub mod record_flags {
    /// Bit 0: Episode terminated on this record (`done = true`).
    pub const DONE: u16 = 1 << 0;
    /// Bit 1: Decision was executed in shadow mode (logged, not actuated).
    pub const SHADOW: u16 = 1 << 1;
    /// Bit 2: Reward is realized (non-placeholder).
    pub const HAS_REWARD: u16 = 1 << 2;
    /// Bit 3: Raw policy action was clamped/overridden by an operational safety floor.
    pub const CLAMPED: u16 = 1 << 3;
}

/// Errors decoding a universal `CF_TAPE` binary record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TapeError {
    Truncated,
    UnsupportedVersion(u8),
    InvalidKind(u8),
    LengthOverflow,
}

impl fmt::Display for TapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "tape record truncated"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported tape record version {v}"),
            Self::InvalidKind(k) => write!(f, "invalid tape record kind {k}"),
            Self::LengthOverflow => write!(f, "tape record payload exceeds u16 element limit"),
        }
    }
}

impl std::error::Error for TapeError {}

/// Owned universal `CF_TAPE` envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct TapeRecord {
    pub kind: RecordKind,
    pub flags: u16,
    pub ts_ms: i64,
    pub tenant_id: u32,
    pub stream_id: u16,
    pub features: Vec<f32>,
    pub actions: Vec<i32>,
    pub hidden: Vec<f32>,
    pub reward: f32,
}

impl TapeRecord {
    /// Encode directly into a caller-owned `Vec<u8>` (`0` heap allocations once `buf` has capacity).
    pub fn encode_into(&self, buf: &mut Vec<u8>) -> Result<(), TapeError> {
        encode_record_slices(
            self.kind,
            self.flags,
            self.ts_ms,
            self.tenant_id,
            self.stream_id,
            &self.features,
            &self.actions,
            &self.hidden,
            self.reward,
            buf,
        )
    }

    /// Decode an owned [`TapeRecord`] from bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, TapeError> {
        let view = TapeRecordRef::decode(bytes)?;
        let mut features = Vec::with_capacity(view.num_features());
        view.copy_features(&mut features);
        let mut actions = Vec::with_capacity(view.num_actions());
        view.copy_actions(&mut actions);
        let mut hidden = Vec::with_capacity(view.num_hidden());
        view.copy_hidden(&mut hidden);
        Ok(Self {
            kind: view.kind,
            flags: view.flags,
            ts_ms: view.ts_ms,
            tenant_id: view.tenant_id,
            stream_id: view.stream_id,
            features,
            actions,
            hidden,
            reward: view.reward,
        })
    }
}

/// Encode raw slices directly into `buf` with **zero heap allocations** (once `buf` is warmed).
#[allow(clippy::too_many_arguments)]
pub fn encode_record_slices(
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    stream_id: u16,
    features: &[f32],
    actions: &[i32],
    hidden: &[f32],
    reward: f32,
    buf: &mut Vec<u8>,
) -> Result<(), TapeError> {
    let nf = u16::try_from(features.len()).map_err(|_| TapeError::LengthOverflow)?;
    let na = u16::try_from(actions.len()).map_err(|_| TapeError::LengthOverflow)?;
    let nh = u16::try_from(hidden.len()).map_err(|_| TapeError::LengthOverflow)?;
    let total = TAPE_HEADER_BYTES + (features.len() + actions.len() + hidden.len()) * 4;
    buf.clear();
    if buf.capacity() < total {
        buf.reserve(total - buf.capacity());
    }
    buf.push(TAPE_ENVELOPE_VERSION);
    buf.push(kind as u8);
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&ts_ms.to_le_bytes());
    buf.extend_from_slice(&tenant_id.to_le_bytes());
    buf.extend_from_slice(&stream_id.to_le_bytes());
    buf.extend_from_slice(&nf.to_le_bytes());
    buf.extend_from_slice(&na.to_le_bytes());
    buf.extend_from_slice(&nh.to_le_bytes());
    buf.extend_from_slice(&reward.to_le_bytes());
    for &v in features {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &a in actions {
        buf.extend_from_slice(&a.to_le_bytes());
    }
    for &h in hidden {
        buf.extend_from_slice(&h.to_le_bytes());
    }
    Ok(())
}

/// Encode directly into `buf` with the 4-byte collision-free [`TAPE_ENVELOPE_MAGIC`] (`"WT02"`)
/// prefix (`0` heap allocations once `buf` has capacity).
///
/// Recommended for mixed `CF_TAPE` migrations where legacy `postcard` records may coexist in
/// the same RocksDB column family. Decoded transparently by [`TapeRecordRef::decode`].
#[allow(clippy::too_many_arguments)]
pub fn encode_record_slices_magic(
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    stream_id: u16,
    features: &[f32],
    actions: &[i32],
    hidden: &[f32],
    reward: f32,
    buf: &mut Vec<u8>,
) -> Result<(), TapeError> {
    let nf = u16::try_from(features.len()).map_err(|_| TapeError::LengthOverflow)?;
    let na = u16::try_from(actions.len()).map_err(|_| TapeError::LengthOverflow)?;
    let nh = u16::try_from(hidden.len()).map_err(|_| TapeError::LengthOverflow)?;
    let total = 4 + TAPE_HEADER_BYTES + (features.len() + actions.len() + hidden.len()) * 4;
    buf.clear();
    if buf.capacity() < total {
        buf.reserve(total - buf.capacity());
    }
    buf.extend_from_slice(&TAPE_ENVELOPE_MAGIC);
    buf.push(TAPE_ENVELOPE_VERSION);
    buf.push(kind as u8);
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&ts_ms.to_le_bytes());
    buf.extend_from_slice(&tenant_id.to_le_bytes());
    buf.extend_from_slice(&stream_id.to_le_bytes());
    buf.extend_from_slice(&nf.to_le_bytes());
    buf.extend_from_slice(&na.to_le_bytes());
    buf.extend_from_slice(&nh.to_le_bytes());
    buf.extend_from_slice(&reward.to_le_bytes());
    for &v in features {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &a in actions {
        buf.extend_from_slice(&a.to_le_bytes());
    }
    for &h in hidden {
        buf.extend_from_slice(&h.to_le_bytes());
    }
    Ok(())
}

/// Zero-copy, zero-allocation borrowed view directly over a RocksDB `CF_TAPE` value slice.
#[derive(Debug, Clone, Copy)]
pub struct TapeRecordRef<'a> {
    pub kind: RecordKind,
    pub flags: u16,
    pub ts_ms: i64,
    pub tenant_id: u32,
    pub stream_id: u16,
    pub reward: f32,
    feat_bytes: &'a [u8],
    act_bytes: &'a [u8],
    hidden_bytes: &'a [u8],
}

impl<'a> TapeRecordRef<'a> {
    /// Returns `true` if `bytes` begins with the 4-byte collision-free [`TAPE_ENVELOPE_MAGIC`]
    /// (`"WT02"`). Use when scanning mixed `CF_TAPE` column families containing legacy records.
    #[inline]
    #[must_use]
    pub fn matches_magic(bytes: &[u8]) -> bool {
        bytes.len() >= TAPE_ENVELOPE_MAGIC.len() + TAPE_HEADER_BYTES
            && bytes[..4] == TAPE_ENVELOPE_MAGIC
    }

    /// Validate and decode a zero-copy borrowed view (`0` heap allocations).
    ///
    /// Accepts both legacy v1 envelopes and 4-byte `WT02` magic-prefixed envelopes seamlessly.
    #[inline]
    pub fn decode(bytes: &'a [u8]) -> Result<Self, TapeError> {
        let bytes = if bytes.len() >= 4 && bytes[..4] == TAPE_ENVELOPE_MAGIC {
            &bytes[4..]
        } else {
            bytes
        };
        if bytes.len() < TAPE_HEADER_BYTES {
            return Err(TapeError::Truncated);
        }
        let ver = bytes[0];
        if ver != TAPE_ENVELOPE_VERSION {
            return Err(TapeError::UnsupportedVersion(ver));
        }
        let kind = RecordKind::from_u8(bytes[1]).ok_or(TapeError::InvalidKind(bytes[1]))?;
        let flags = u16::from_le_bytes([bytes[2], bytes[3]]);
        let ts_ms = i64::from_le_bytes([
            bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
        ]);
        let tenant_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let stream_id = u16::from_le_bytes([bytes[16], bytes[17]]);
        let nf = u16::from_le_bytes([bytes[18], bytes[19]]) as usize;
        let na = u16::from_le_bytes([bytes[20], bytes[21]]) as usize;
        let nh = u16::from_le_bytes([bytes[22], bytes[23]]) as usize;
        let reward = f32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);

        let feat_len = nf * 4;
        let act_len = na * 4;
        let hid_len = nh * 4;
        let end_feat = TAPE_HEADER_BYTES + feat_len;
        let end_act = end_feat + act_len;
        let end_hid = end_act + hid_len;
        if bytes.len() < end_hid {
            return Err(TapeError::Truncated);
        }

        Ok(Self {
            kind,
            flags,
            ts_ms,
            tenant_id,
            stream_id,
            reward,
            feat_bytes: &bytes[TAPE_HEADER_BYTES..end_feat],
            act_bytes: &bytes[end_feat..end_act],
            hidden_bytes: &bytes[end_act..end_hid],
        })
    }

    #[inline]
    #[must_use]
    pub const fn num_features(&self) -> usize {
        self.feat_bytes.len() / 4
    }

    #[inline]
    #[must_use]
    pub const fn num_actions(&self) -> usize {
        self.act_bytes.len() / 4
    }

    #[inline]
    #[must_use]
    pub const fn num_hidden(&self) -> usize {
        self.hidden_bytes.len() / 4
    }

    #[inline]
    #[must_use]
    pub const fn is_done(&self) -> bool {
        (self.flags & record_flags::DONE) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_shadow(&self) -> bool {
        (self.flags & record_flags::SHADOW) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_clamped(&self) -> bool {
        (self.flags & record_flags::CLAMPED) != 0
    }

    #[inline]
    #[must_use]
    pub const fn features_raw_le(&self) -> &'a [u8] {
        self.feat_bytes
    }

    #[inline]
    #[must_use]
    pub const fn actions_raw_le(&self) -> &'a [u8] {
        self.act_bytes
    }

    #[inline]
    #[must_use]
    pub const fn hidden_raw_le(&self) -> &'a [u8] {
        self.hidden_bytes
    }

    /// Read feature `idx` with `0` allocations.
    #[inline]
    #[must_use]
    pub fn feature(&self, idx: usize) -> Option<f32> {
        let off = idx.checked_mul(4)?;
        let b = self.feat_bytes.get(off..off + 4)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Read action `idx` with `0` allocations.
    #[inline]
    #[must_use]
    pub fn action(&self, idx: usize) -> Option<i32> {
        let off = idx.checked_mul(4)?;
        let b = self.act_bytes.get(off..off + 4)?;
        Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Copy features into a pre-sized slice (`0` allocations).
    #[inline]
    pub fn copy_features_into(&self, dst: &mut [f32]) -> usize {
        let n = dst.len().min(self.num_features());
        for (i, slot) in dst.iter_mut().take(n).enumerate() {
            let off = i * 4;
            *slot = f32::from_le_bytes([
                self.feat_bytes[off],
                self.feat_bytes[off + 1],
                self.feat_bytes[off + 2],
                self.feat_bytes[off + 3],
            ]);
        }
        n
    }

    /// Copy actions into a pre-sized slice (`0` allocations).
    #[inline]
    pub fn copy_actions_into(&self, dst: &mut [i32]) -> usize {
        let n = dst.len().min(self.num_actions());
        for (i, slot) in dst.iter_mut().take(n).enumerate() {
            let off = i * 4;
            *slot = i32::from_le_bytes([
                self.act_bytes[off],
                self.act_bytes[off + 1],
                self.act_bytes[off + 2],
                self.act_bytes[off + 3],
            ]);
        }
        n
    }

    fn copy_features(&self, out: &mut Vec<f32>) {
        let n = self.num_features();
        for i in 0..n {
            let off = i * 4;
            out.push(f32::from_le_bytes([
                self.feat_bytes[off],
                self.feat_bytes[off + 1],
                self.feat_bytes[off + 2],
                self.feat_bytes[off + 3],
            ]));
        }
    }

    fn copy_actions(&self, out: &mut Vec<i32>) {
        let n = self.num_actions();
        for i in 0..n {
            let off = i * 4;
            out.push(i32::from_le_bytes([
                self.act_bytes[off],
                self.act_bytes[off + 1],
                self.act_bytes[off + 2],
                self.act_bytes[off + 3],
            ]));
        }
    }

    fn copy_hidden(&self, out: &mut Vec<f32>) {
        let n = self.num_hidden();
        for i in 0..n {
            let off = i * 4;
            out.push(f32::from_le_bytes([
                self.hidden_bytes[off],
                self.hidden_bytes[off + 1],
                self.hidden_bytes[off + 2],
                self.hidden_bytes[off + 3],
            ]));
        }
    }

    /// For a delayed `RecordKind::Reward` record logged via
    /// [`crate::shadow::ShadowLogger::log_correlated_reward`], returns the target
    /// decision's `TapeKey::seq()` (`0` allocations, zero-copy).
    #[inline]
    #[must_use]
    pub fn correlated_decision_seq(&self) -> Option<u64> {
        if self.kind != RecordKind::Reward || self.act_bytes.len() < 8 {
            return None;
        }
        Some(u64::from_le_bytes([
            self.act_bytes[0],
            self.act_bytes[1],
            self.act_bytes[2],
            self.act_bytes[3],
            self.act_bytes[4],
            self.act_bytes[5],
            self.act_bytes[6],
            self.act_bytes[7],
        ]))
    }
}

/// Zero-allocation fixed-width sliding-window feature extractor.
///
/// Turns heterogeneous business streams (POS orders, Eufy camera counts, CRM/dispatch
/// events, market ticks, clip metrics) into a fixed-width `obs: [f32; D]` vector using
/// an inline ring buffer of `W` frames + exponential moving average (`alpha`) +
/// irregular inter-event time-delta tracking (`dt_s` / `log1p_dt`).
#[derive(Debug, Clone)]
pub struct SlidingWindowExtractor<const D: usize, const W: usize> {
    ring: [[f32; D]; W],
    sums: [f32; D],
    ema: [f32; D],
    last_ts_ms: i64,
    last_dt_s: f32,
    same_slot_burst: u32,
    primary_entity_id: Option<u64>,
    secondary_events: u64,
    cursor: usize,
    count: usize,
    alpha: f32,
}

impl<const D: usize, const W: usize> SlidingWindowExtractor<D, W> {
    /// Create a zeroed extractor with EMA smoothing factor `alpha` in `(0, 1]`.
    #[must_use]
    pub const fn new(alpha: f32) -> Self {
        Self {
            ring: [[0.0; D]; W],
            sums: [0.0; D],
            ema: [0.0; D],
            last_ts_ms: 0,
            last_dt_s: 0.0,
            same_slot_burst: 0,
            primary_entity_id: None,
            secondary_events: 0,
            cursor: 0,
            count: 0,
            alpha,
        }
    }

    /// Lock this extractor's primary rolling/EMA window to one entity/pool ID
    /// (preventing secondary-pool prices from polluting primary return windows).
    #[inline]
    #[must_use]
    pub const fn with_primary_entity(mut self, entity_id: u64) -> Self {
        self.primary_entity_id = Some(entity_id);
        self
    }

    /// Update or clear the locked primary entity/pool ID (`0` allocations).
    #[inline]
    pub fn set_primary_entity(&mut self, entity_id: Option<u64>) {
        self.primary_entity_id = entity_id;
    }

    /// Reset all window state (`0` allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.ring = [[0.0; D]; W];
        self.sums = [0.0; D];
        self.ema = [0.0; D];
        self.last_ts_ms = 0;
        self.last_dt_s = 0.0;
        self.same_slot_burst = 0;
        self.secondary_events = 0;
        self.cursor = 0;
        self.count = 0;
    }

    /// Ingest one dense event vector (extra values ignored, missing values treated as `0.0`),
    /// updating rolling sums, EMAs, inter-event `dt_s`, and same-slot burst count in `O(D)`
    /// with **`0` allocations**.
    #[inline]
    pub fn push(&mut self, ts_ms: i64, features: &[f32]) {
        if W == 0 || D == 0 {
            return;
        }
        let slot = self.cursor;
        let evict = self.count == W;
        let a = self.alpha;
        let inv_a = 1.0 - a;
        let first = self.count == 0;

        if first {
            self.last_dt_s = 0.0;
            self.same_slot_burst = 1;
        } else {
            let delta = ts_ms.saturating_sub(self.last_ts_ms).max(0);
            self.last_dt_s = (delta as f32) * 1e-3;
            if delta == 0 {
                self.same_slot_burst = self.same_slot_burst.saturating_add(1);
            } else {
                self.same_slot_burst = 1;
            }
        }

        for i in 0..D {
            let v = features.get(i).copied().unwrap_or(0.0);
            let v = if v.is_finite() { v } else { 0.0 };
            if evict {
                self.sums[i] -= self.ring[slot][i];
            }
            self.ring[slot][i] = v;
            self.sums[i] += v;
            self.ema[i] = if first {
                v
            } else {
                a.mul_add(v, inv_a * self.ema[i])
            };
        }

        self.cursor = (slot + 1) % W;
        if self.count < W {
            self.count += 1;
        }
        self.last_ts_ms = ts_ms;
    }

    /// Entity-locked ingestion (`0` allocations).
    ///
    /// If `primary_entity_id` is set and `entity_id != primary`, increments
    /// `secondary_event_count()` and returns `false` without mutating the primary
    /// rolling/EMA window (preventing multi-pool price-mixing exploits).
    #[inline]
    pub fn push_for_entity(&mut self, ts_ms: i64, entity_id: u64, features: &[f32]) -> bool {
        if let Some(primary) = self.primary_entity_id {
            if entity_id != primary {
                self.secondary_events = self.secondary_events.saturating_add(1);
                return false;
            }
        }
        self.push(ts_ms, features);
        true
    }

    /// Number of consecutive events that landed on the exact same timestamp (`dt == 0`),
    /// e.g. same-slot Solana AMM swap bursts.
    #[inline]
    #[must_use]
    pub const fn same_slot_burst(&self) -> u32 {
        self.same_slot_burst
    }

    /// Count of secondary-entity events observed while locked to a `primary_entity_id`.
    #[inline]
    #[must_use]
    pub const fn secondary_event_count(&self) -> u64 {
        self.secondary_events
    }

    /// Elapsed seconds between the two most recent events (`0.0` on first event).
    #[inline]
    #[must_use]
    pub const fn dt_s(&self) -> f32 {
        self.last_dt_s
    }

    /// Smooth log-compressed inter-event time delta `ln(1 + dt_s)` for irregular business tapes.
    #[inline]
    #[must_use]
    pub fn log1p_dt(&self) -> f32 {
        self.last_dt_s.ln_1p()
    }

    /// Write the current rolling-mean observation into `out` (`0` allocations).
    #[inline]
    pub fn extract_mean(&self, out: &mut [f32; D]) {
        if self.count == 0 {
            out.fill(0.0);
            return;
        }
        let inv = 1.0 / (self.count as f32);
        for (dst, &sum) in out.iter_mut().zip(&self.sums) {
            *dst = sum * inv;
        }
    }

    /// Borrow the current EMA observation vector (`0` allocations).
    #[inline]
    #[must_use]
    pub const fn ema(&self) -> &[f32; D] {
        &self.ema
    }

    /// Number of events currently in the window (`0..=W`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    #[must_use]
    pub const fn last_ts_ms(&self) -> i64 {
        self.last_ts_ms
    }
}
