//! Universal zero-dependency, zero-allocation Event Tape (`CF_TAPE`) primitives.
//!
//! Designed so Business #1–#100 share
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
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Wire version of the universal `CF_TAPE` binary envelope.
pub const TAPE_ENVELOPE_VERSION: u8 = 1;

/// Collision-free 4-byte magic prefix (`"WT02"`) for mixed `CF_TAPE` migrations
/// (e.g. alongside legacy `postcard` records whose enum discriminant can also be `1`).
pub const TAPE_ENVELOPE_MAGIC: [u8; 4] = *b"WT02";

/// 4-byte file header magic for canonical framed `WT02` daily shards (`"WTS1"`).
pub const WT02_SHARD_MAGIC: [u8; 4] = *b"WTS1";
/// Fixed 12-byte header size for a framed `WT02` daily shard (`WTS1 | ver:u16 | flags:u16 | rsv:u32`).
pub const WT02_SHARD_HEADER_BYTES: usize = 12;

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
    /// Example: a restaurant in `America/Denver` (`UTC-7`, 2am close) passes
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
    /// The action actually executed after the caller's safety shield, joined to its
    /// `Decision` by `decision_seq` (`HAS_DECISION_SEQ`); the applied action is in `actions`.
    ///
    /// Wire form: kind byte `3` (`Checkpoint`) plus [`record_flags::APPLIED_ACTION`]. Readers
    /// built before this kind existed decode it as a `Checkpoint` (which every one of them
    /// skips) instead of failing with [`TapeError::InvalidKind`]; current readers decode it
    /// back to `AppliedAction`. The in-memory discriminant `4` is never written.
    AppliedAction = 4,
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
            4 => Some(Self::AppliedAction),
            _ => None,
        }
    }

    /// Kind byte as written on the wire (`AppliedAction` travels as `Checkpoint` +
    /// [`record_flags::APPLIED_ACTION`]).
    #[inline]
    #[must_use]
    pub const fn wire_byte(self) -> u8 {
        match self {
            Self::AppliedAction => Self::Checkpoint as u8,
            k => k as u8,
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
    /// Bit 4: Record carries a trailing 8-byte little-endian `FeatureCodec::schema_hash()`.
    pub const HAS_SCHEMA_HASH: u16 = 1 << 4;
    /// Bit 5: Record carries a trailing compact `int8` embedding (`scale:f32 | len:u16 | q:[i8; len]`).
    pub const HAS_EMB_I8: u16 = 1 << 5;
    /// Bit 6: Record carries trailing live policy logits (`len:u16 | logits:[f32; len]`) for replay audits.
    pub const HAS_LOGITS: u16 = 1 << 6;
    /// Bit 7: Record carries a trailing 8-byte little-endian `decision_seq: u64` for exact delayed-reward joins.
    pub const HAS_DECISION_SEQ: u16 = 1 << 7;
    /// Bit 8: Record carries trailing native `f32` continuous targets (`len:u16 | targets:[f32; len]`)
    /// for multi-head `HeadKind::Continuous` GPU MSE training in `watt-train` (`v0.9.0`).
    pub const HAS_CONT_TARGETS: u16 = 1 << 8;
    /// Bit 10: Record carries a trailing 8-byte little-endian `group_id: u64` (the event's
    /// `#[watt(group)]`: hierarchical memory + candidate sets), after every other trailer.
    pub const HAS_GROUP: u16 = 1 << 10;
    /// Bit 11: Record belongs to the project-wide global stream (`tenant_id` is ignored).
    pub const GLOBAL: u16 = 1 << 11;
    /// Bit 12: Record carries the primary head's softmax probabilities
    /// (`len:u16 | probs:[f32; len]`), after every other trailer (so older readers, which
    /// stop after the trailers they know, never see it). Logging only.
    pub const HAS_PROBS: u16 = 1 << 12;
    /// Bit 13: Wire marker for [`super::RecordKind::AppliedAction`] (kind byte `3`). Set and
    /// cleared by the encoders from `kind`; never set it by hand.
    pub const APPLIED_ACTION: u16 = 1 << 13;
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
    /// Optional native `f32` continuous regression targets (`HAS_CONT_TARGETS`, `v0.9.0`).
    pub cont_targets: Vec<f32>,
    /// The event's group id (`HAS_GROUP`).
    pub group_id: Option<u64>,
    pub reward: f32,
}

impl TapeRecord {
    /// Encode directly into a caller-owned `Vec<u8>` (`0` heap allocations once `buf` has capacity).
    pub fn encode_into(&self, buf: &mut Vec<u8>) -> Result<(), TapeError> {
        if self.cont_targets.is_empty() && self.group_id.is_none() {
            encode_record_slices(
                self.kind,
                self.flags & !record_flags::HAS_GROUP,
                self.ts_ms,
                self.tenant_id,
                self.stream_id,
                &self.features,
                &self.actions,
                &self.hidden,
                self.reward,
                buf,
            )
        } else {
            let mut b = TapeRecordBuilder::new(self.kind, self.ts_ms)
                .flags(self.flags)
                .tenant(self.tenant_id)
                .stream(self.stream_id)
                .features(&self.features)
                .actions(&self.actions)
                .hidden(&self.hidden)
                .cont_targets(&self.cont_targets)
                .reward(self.reward);
            b.group_id = self.group_id;
            b.encode_into(buf)
        }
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
        let mut cont_targets = vec![0.0f32; view.num_cont_targets()];
        view.copy_cont_targets_into(&mut cont_targets);
        Ok(Self {
            kind: view.kind,
            flags: view.flags,
            ts_ms: view.ts_ms,
            tenant_id: view.tenant_id,
            stream_id: view.stream_id,
            features,
            actions,
            hidden,
            cont_targets,
            group_id: view.group_id(),
            reward: view.reward,
        })
    }
}

#[inline(always)]
fn write_f32_le_slice(dst: &mut [u8], src: &[f32]) {
    for (chunk, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
        *chunk = v.to_le_bytes();
    }
}

#[inline(always)]
fn write_i32_le_slice(dst: &mut [u8], src: &[i32]) {
    for (chunk, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
        *chunk = v.to_le_bytes();
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_wt02_body(
    dst: &mut [u8],
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    stream_id: u16,
    nf: u16,
    na: u16,
    nh: u16,
    reward: f32,
    features: &[f32],
    actions: &[i32],
    hidden: &[f32],
) -> usize {
    // `APPLIED_ACTION` is derived from `kind`; `HAS_PROBS` is set only by the encoder that
    // writes the probs trailer, so a flag copied from a decoded record never dangles.
    let flags = flags & !(record_flags::APPLIED_ACTION | record_flags::HAS_PROBS);
    let flags = if kind == RecordKind::AppliedAction {
        flags | record_flags::APPLIED_ACTION
    } else {
        flags
    };
    dst[0] = TAPE_ENVELOPE_VERSION;
    dst[1] = kind.wire_byte();
    dst[2..4].copy_from_slice(&flags.to_le_bytes());
    dst[4..12].copy_from_slice(&ts_ms.to_le_bytes());
    dst[12..16].copy_from_slice(&tenant_id.to_le_bytes());
    dst[16..18].copy_from_slice(&stream_id.to_le_bytes());
    dst[18..20].copy_from_slice(&nf.to_le_bytes());
    dst[20..22].copy_from_slice(&na.to_le_bytes());
    dst[22..24].copy_from_slice(&nh.to_le_bytes());
    dst[24..28].copy_from_slice(&reward.to_le_bytes());
    let f_end = TAPE_HEADER_BYTES + features.len() * 4;
    let a_end = f_end + actions.len() * 4;
    let h_end = a_end + hidden.len() * 4;
    write_f32_le_slice(&mut dst[TAPE_HEADER_BYTES..f_end], features);
    write_i32_le_slice(&mut dst[f_end..a_end], actions);
    write_f32_le_slice(&mut dst[a_end..h_end], hidden);
    h_end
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
    buf.resize(total, 0);
    write_wt02_body(
        &mut buf[..total],
        kind,
        flags,
        ts_ms,
        tenant_id,
        stream_id,
        nf,
        na,
        nh,
        reward,
        features,
        actions,
        hidden,
    );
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
    buf.resize(total, 0);
    buf[0..4].copy_from_slice(&TAPE_ENVELOPE_MAGIC);
    write_wt02_body(
        &mut buf[4..total],
        kind,
        flags,
        ts_ms,
        tenant_id,
        stream_id,
        nf,
        na,
        nh,
        reward,
        features,
        actions,
        hidden,
    );
    Ok(())
}

/// Encode directly into `buf` with the 4-byte [`TAPE_ENVELOPE_MAGIC`] (`"WT02"`) prefix
/// AND an explicit `(stream_id, schema_hash)` tag (`0` heap allocations once `buf` has capacity).
///
/// When `schema_hash != 0`, sets [`record_flags::HAS_SCHEMA_HASH`] and appends the 8-byte
/// little-endian `schema_hash` so `EpisodeExporter` and `VerifiedEngine` can filter mixed-schema
/// tapes with zero collisions.
#[allow(clippy::too_many_arguments)]
pub fn encode_record_slices_tagged(
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    stream_id: u16,
    schema_hash: u64,
    features: &[f32],
    actions: &[i32],
    hidden: &[f32],
    reward: f32,
    buf: &mut Vec<u8>,
) -> Result<(), TapeError> {
    let nf = u16::try_from(features.len()).map_err(|_| TapeError::LengthOverflow)?;
    let na = u16::try_from(actions.len()).map_err(|_| TapeError::LengthOverflow)?;
    let nh = u16::try_from(hidden.len()).map_err(|_| TapeError::LengthOverflow)?;
    let has_schema = schema_hash != 0;
    let flags = if has_schema {
        flags | record_flags::HAS_SCHEMA_HASH
    } else {
        flags & !record_flags::HAS_SCHEMA_HASH
    };
    let total = 4
        + TAPE_HEADER_BYTES
        + (features.len() + actions.len() + hidden.len()) * 4
        + if has_schema { 8 } else { 0 };
    buf.resize(total, 0);
    buf[0..4].copy_from_slice(&TAPE_ENVELOPE_MAGIC);
    let end = 4 + write_wt02_body(
        &mut buf[4..total],
        kind,
        flags,
        ts_ms,
        tenant_id,
        stream_id,
        nf,
        na,
        nh,
        reward,
        features,
        actions,
        hidden,
    );
    if has_schema {
        buf[end..end + 8].copy_from_slice(&schema_hash.to_le_bytes());
    }
    Ok(())
}

/// Encode a canonical `WT02` record carrying `(stream_id, schema_hash)` + `obs` + optional
/// compact `int8` embedding `(scale, q)` + `actions` + `hidden` + `reward` (`0` heap allocs
/// once `buf` has capacity).
#[allow(clippy::too_many_arguments)]
pub fn encode_record_slices_full(
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    stream_id: u16,
    schema_hash: u64,
    features: &[f32],
    emb_i8: Option<(f32, &[i8])>,
    actions: &[i32],
    hidden: &[f32],
    reward: f32,
    buf: &mut Vec<u8>,
) -> Result<(), TapeError> {
    let nf = u16::try_from(features.len()).map_err(|_| TapeError::LengthOverflow)?;
    let na = u16::try_from(actions.len()).map_err(|_| TapeError::LengthOverflow)?;
    let nh = u16::try_from(hidden.len()).map_err(|_| TapeError::LengthOverflow)?;
    let emb_len = match emb_i8 {
        Some((_, q)) => Some(u16::try_from(q.len()).map_err(|_| TapeError::LengthOverflow)?),
        None => None,
    };
    let has_schema = schema_hash != 0;
    let mut flags = flags & !(record_flags::HAS_SCHEMA_HASH | record_flags::HAS_EMB_I8);
    if has_schema {
        flags |= record_flags::HAS_SCHEMA_HASH;
    }
    if emb_len.is_some() {
        flags |= record_flags::HAS_EMB_I8;
    }
    let emb_bytes = emb_len.map_or(0, |l| 6 + l as usize);
    let total = 4
        + TAPE_HEADER_BYTES
        + (features.len() + actions.len() + hidden.len()) * 4
        + if has_schema { 8 } else { 0 }
        + emb_bytes;
    buf.resize(total, 0);
    buf[0..4].copy_from_slice(&TAPE_ENVELOPE_MAGIC);
    let mut pos = 4 + write_wt02_body(
        &mut buf[4..total],
        kind,
        flags,
        ts_ms,
        tenant_id,
        stream_id,
        nf,
        na,
        nh,
        reward,
        features,
        actions,
        hidden,
    );
    if has_schema {
        buf[pos..pos + 8].copy_from_slice(&schema_hash.to_le_bytes());
        pos += 8;
    }
    if let (Some((scale, q)), Some(qlen)) = (emb_i8, emb_len) {
        buf[pos..pos + 4].copy_from_slice(&scale.to_le_bytes());
        buf[pos + 4..pos + 6].copy_from_slice(&qlen.to_le_bytes());
        pos += 6;
        for (dst, &b) in buf[pos..pos + q.len()].iter_mut().zip(q.iter()) {
            *dst = b as u8;
        }
    }
    Ok(())
}

/// Encode a canonical `WT02` record carrying `(stream_id, schema_hash)` + `obs` + optional
/// `emb_i8` + `actions` + `hidden` + live `logits` (for `verify_replay_determinism` audits)
/// (`0` heap allocations once `buf` has capacity).
#[allow(clippy::too_many_arguments)]
pub fn encode_record_slices_with_logits(
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    stream_id: u16,
    schema_hash: u64,
    features: &[f32],
    emb_i8: Option<(f32, &[i8])>,
    actions: &[i32],
    hidden: &[f32],
    logits: &[f32],
    reward: f32,
    buf: &mut Vec<u8>,
) -> Result<(), TapeError> {
    let nf = u16::try_from(features.len()).map_err(|_| TapeError::LengthOverflow)?;
    let na = u16::try_from(actions.len()).map_err(|_| TapeError::LengthOverflow)?;
    let nh = u16::try_from(hidden.len()).map_err(|_| TapeError::LengthOverflow)?;
    let nl = u16::try_from(logits.len()).map_err(|_| TapeError::LengthOverflow)?;
    let emb_len = match emb_i8 {
        Some((_, q)) => Some(u16::try_from(q.len()).map_err(|_| TapeError::LengthOverflow)?),
        None => None,
    };
    let has_schema = schema_hash != 0;
    let has_logits = !logits.is_empty();
    let mut flags = flags
        & !(record_flags::HAS_SCHEMA_HASH | record_flags::HAS_EMB_I8 | record_flags::HAS_LOGITS);
    if has_schema {
        flags |= record_flags::HAS_SCHEMA_HASH;
    }
    if emb_len.is_some() {
        flags |= record_flags::HAS_EMB_I8;
    }
    if has_logits {
        flags |= record_flags::HAS_LOGITS;
    }
    let emb_bytes = emb_len.map_or(0, |l| 6 + l as usize);
    let logits_bytes = if has_logits { 2 + logits.len() * 4 } else { 0 };
    let total = 4
        + TAPE_HEADER_BYTES
        + (features.len() + actions.len() + hidden.len()) * 4
        + if has_schema { 8 } else { 0 }
        + emb_bytes
        + logits_bytes;
    buf.resize(total, 0);
    buf[0..4].copy_from_slice(&TAPE_ENVELOPE_MAGIC);
    let mut pos = 4 + write_wt02_body(
        &mut buf[4..total],
        kind,
        flags,
        ts_ms,
        tenant_id,
        stream_id,
        nf,
        na,
        nh,
        reward,
        features,
        actions,
        hidden,
    );
    if has_schema {
        buf[pos..pos + 8].copy_from_slice(&schema_hash.to_le_bytes());
        pos += 8;
    }
    if let (Some((scale, q)), Some(qlen)) = (emb_i8, emb_len) {
        buf[pos..pos + 4].copy_from_slice(&scale.to_le_bytes());
        buf[pos + 4..pos + 6].copy_from_slice(&qlen.to_le_bytes());
        pos += 6;
        for (dst, &b) in buf[pos..pos + q.len()].iter_mut().zip(q.iter()) {
            *dst = b as u8;
        }
        pos += q.len();
    }
    if has_logits {
        buf[pos..pos + 2].copy_from_slice(&nl.to_le_bytes());
        pos += 2;
        write_f32_le_slice(&mut buf[pos..pos + logits.len() * 4], logits);
    }
    Ok(())
}

/// Zero-allocation `WT02` encoder tagging `schema_hash` and an embedded trailing
/// `decision_seq: u64` (`HAS_DECISION_SEQ`) for exact delayed-reward joins without `TapeKey`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn encode_record_slices_with_seq(
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    stream_id: u16,
    schema_hash: u64,
    decision_seq: u64,
    features: &[f32],
    actions: &[i32],
    hidden: &[f32],
    reward: f32,
    buf: &mut Vec<u8>,
) -> Result<(), TapeError> {
    encode_record_slices_full(
        kind,
        flags | record_flags::HAS_DECISION_SEQ,
        ts_ms,
        tenant_id,
        stream_id,
        schema_hash,
        features,
        None,
        actions,
        hidden,
        reward,
        buf,
    )?;
    buf.extend_from_slice(&decision_seq.to_le_bytes());
    Ok(())
}

/// [`encode_record_slices_with_seq`] plus a trailing primary-head softmax (`HAS_PROBS`:
/// `len:u16 | probs:[f32; len]`) for logging (`0` heap allocations once `buf` has capacity).
///
/// An empty `probs` writes exactly what [`encode_record_slices_with_seq`] writes.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn encode_record_slices_with_seq_probs(
    kind: RecordKind,
    flags: u16,
    ts_ms: i64,
    tenant_id: u32,
    stream_id: u16,
    schema_hash: u64,
    decision_seq: u64,
    features: &[f32],
    actions: &[i32],
    hidden: &[f32],
    probs: &[f32],
    reward: f32,
    buf: &mut Vec<u8>,
) -> Result<(), TapeError> {
    let np = u16::try_from(probs.len()).map_err(|_| TapeError::LengthOverflow)?;
    encode_record_slices_with_seq(
        kind,
        flags,
        ts_ms,
        tenant_id,
        stream_id,
        schema_hash,
        decision_seq,
        features,
        actions,
        hidden,
        reward,
        buf,
    )?;
    if np > 0 {
        append_probs_trailer(buf, probs, np);
    }
    Ok(())
}

/// Append the `HAS_PROBS` trailer to a magic-prefixed record that has no `HAS_CONT_TARGETS` /
/// `HAS_GROUP` trailer (the probs trailer must come after them), setting the flag in place.
#[inline]
fn append_probs_trailer(buf: &mut Vec<u8>, probs: &[f32], np: u16) {
    let at = buf.len();
    buf.resize(at + 2 + probs.len() * 4, 0);
    buf[at..at + 2].copy_from_slice(&np.to_le_bytes());
    write_f32_le_slice(&mut buf[at + 2..], probs);
    let flags = u16::from_le_bytes([buf[6], buf[7]]) | record_flags::HAS_PROBS;
    buf[6..8].copy_from_slice(&flags.to_le_bytes());
}

/// Zero-allocation canonical `WT02` record builder (`v0.9.0`), unifying all optional trailing
/// fields (`schema_hash`, `emb_i8`, `logits`, `decision_seq`) behind one stack-allocated struct.
#[derive(Debug, Clone, Copy)]
pub struct TapeRecordBuilder<'a> {
    pub kind: RecordKind,
    pub flags: u16,
    pub ts_ms: i64,
    pub tenant_id: u32,
    pub stream_id: u16,
    pub schema_hash: u64,
    pub features: &'a [f32],
    pub emb_i8: Option<(f32, &'a [i8])>,
    pub actions: &'a [i32],
    pub hidden: &'a [f32],
    pub logits: &'a [f32],
    pub decision_seq: Option<u64>,
    pub cont_targets: &'a [f32],
    /// `#[watt(group)]` id (`HAS_GROUP`).
    pub group_id: Option<u64>,
    pub reward: f32,
}

impl<'a> TapeRecordBuilder<'a> {
    #[inline]
    #[must_use]
    pub const fn new(kind: RecordKind, ts_ms: i64) -> Self {
        Self {
            kind,
            flags: 0,
            ts_ms,
            tenant_id: 0,
            stream_id: 0,
            schema_hash: 0,
            features: &[],
            emb_i8: None,
            actions: &[],
            hidden: &[],
            logits: &[],
            decision_seq: None,
            cont_targets: &[],
            group_id: None,
            reward: 0.0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn flags(mut self, flags: u16) -> Self {
        self.flags = flags;
        self
    }

    #[inline]
    #[must_use]
    pub const fn tenant(mut self, tenant_id: u32) -> Self {
        self.tenant_id = tenant_id;
        self
    }

    #[inline]
    #[must_use]
    pub const fn stream(mut self, stream_id: u16) -> Self {
        self.stream_id = stream_id;
        self
    }

    #[inline]
    #[must_use]
    pub const fn schema_hash(mut self, schema_hash: u64) -> Self {
        self.schema_hash = schema_hash;
        self
    }

    #[inline]
    #[must_use]
    pub const fn features(mut self, features: &'a [f32]) -> Self {
        self.features = features;
        self
    }

    #[inline]
    #[must_use]
    pub const fn emb_i8(mut self, scale: f32, q: &'a [i8]) -> Self {
        self.emb_i8 = Some((scale, q));
        self
    }

    #[inline]
    #[must_use]
    pub const fn actions(mut self, actions: &'a [i32]) -> Self {
        self.actions = actions;
        self
    }

    #[inline]
    #[must_use]
    pub const fn hidden(mut self, hidden: &'a [f32]) -> Self {
        self.hidden = hidden;
        self
    }

    #[inline]
    #[must_use]
    pub const fn logits(mut self, logits: &'a [f32]) -> Self {
        self.logits = logits;
        self
    }

    #[inline]
    #[must_use]
    pub const fn decision_seq(mut self, seq: u64) -> Self {
        self.decision_seq = Some(seq);
        self
    }

    /// Attach native `f32` continuous regression targets (`HAS_CONT_TARGETS`).
    #[inline]
    #[must_use]
    pub const fn cont_targets(mut self, targets: &'a [f32]) -> Self {
        self.cont_targets = targets;
        self
    }

    /// Attach the event's group id (`HAS_GROUP`).
    #[inline]
    #[must_use]
    pub const fn group(mut self, group_id: u64) -> Self {
        self.group_id = Some(group_id);
        self
    }

    #[inline]
    #[must_use]
    pub const fn reward(mut self, reward: f32) -> Self {
        self.reward = reward;
        self
    }

    /// Encode directly into `buf` with `0` heap allocations once `buf` has capacity.
    #[inline]
    pub fn encode_into(&self, buf: &mut Vec<u8>) -> Result<(), TapeError> {
        let nf = u16::try_from(self.features.len()).map_err(|_| TapeError::LengthOverflow)?;
        let na = u16::try_from(self.actions.len()).map_err(|_| TapeError::LengthOverflow)?;
        let nh = u16::try_from(self.hidden.len()).map_err(|_| TapeError::LengthOverflow)?;
        let nl = u16::try_from(self.logits.len()).map_err(|_| TapeError::LengthOverflow)?;
        let nc = u16::try_from(self.cont_targets.len()).map_err(|_| TapeError::LengthOverflow)?;
        let emb_len = match self.emb_i8 {
            Some((_, q)) => Some(u16::try_from(q.len()).map_err(|_| TapeError::LengthOverflow)?),
            None => None,
        };
        let has_schema = self.schema_hash != 0;
        let has_logits = !self.logits.is_empty();
        let has_seq = self.decision_seq.is_some();
        let has_cont = !self.cont_targets.is_empty();
        let mut flags = self.flags
            & !(record_flags::HAS_SCHEMA_HASH
                | record_flags::HAS_EMB_I8
                | record_flags::HAS_LOGITS
                | record_flags::HAS_DECISION_SEQ
                | record_flags::HAS_CONT_TARGETS
                | record_flags::HAS_GROUP);
        if has_schema {
            flags |= record_flags::HAS_SCHEMA_HASH;
        }
        if emb_len.is_some() {
            flags |= record_flags::HAS_EMB_I8;
        }
        if has_logits {
            flags |= record_flags::HAS_LOGITS;
        }
        if has_seq {
            flags |= record_flags::HAS_DECISION_SEQ;
        }
        if has_cont {
            flags |= record_flags::HAS_CONT_TARGETS;
        }
        if self.group_id.is_some() {
            flags |= record_flags::HAS_GROUP;
        }
        let emb_bytes = emb_len.map_or(0, |l| 6 + l as usize);
        let logits_bytes = if has_logits {
            2 + self.logits.len() * 4
        } else {
            0
        };
        let cont_bytes = if has_cont {
            2 + self.cont_targets.len() * 4
        } else {
            0
        };
        let total = 4
            + TAPE_HEADER_BYTES
            + (self.features.len() + self.actions.len() + self.hidden.len()) * 4
            + if has_schema { 8 } else { 0 }
            + emb_bytes
            + logits_bytes
            + if has_seq { 8 } else { 0 }
            + cont_bytes
            + if self.group_id.is_some() { 8 } else { 0 };
        buf.resize(total, 0);
        buf[0..4].copy_from_slice(&TAPE_ENVELOPE_MAGIC);
        let mut pos = 4 + write_wt02_body(
            &mut buf[4..total],
            self.kind,
            flags,
            self.ts_ms,
            self.tenant_id,
            self.stream_id,
            nf,
            na,
            nh,
            self.reward,
            self.features,
            self.actions,
            self.hidden,
        );
        if has_schema {
            buf[pos..pos + 8].copy_from_slice(&self.schema_hash.to_le_bytes());
            pos += 8;
        }
        if let (Some((scale, q)), Some(qlen)) = (self.emb_i8, emb_len) {
            buf[pos..pos + 4].copy_from_slice(&scale.to_le_bytes());
            buf[pos + 4..pos + 6].copy_from_slice(&qlen.to_le_bytes());
            pos += 6;
            for (dst, &b) in buf[pos..pos + q.len()].iter_mut().zip(q.iter()) {
                *dst = b as u8;
            }
            pos += q.len();
        }
        if has_logits {
            buf[pos..pos + 2].copy_from_slice(&nl.to_le_bytes());
            pos += 2;
            write_f32_le_slice(&mut buf[pos..pos + self.logits.len() * 4], self.logits);
            pos += self.logits.len() * 4;
        }
        if let Some(seq) = self.decision_seq {
            buf[pos..pos + 8].copy_from_slice(&seq.to_le_bytes());
            pos += 8;
        }
        if has_cont {
            buf[pos..pos + 2].copy_from_slice(&nc.to_le_bytes());
            pos += 2;
            write_f32_le_slice(
                &mut buf[pos..pos + self.cont_targets.len() * 4],
                self.cont_targets,
            );
            pos += self.cont_targets.len() * 4;
        }
        if let Some(g) = self.group_id {
            buf[pos..pos + 8].copy_from_slice(&g.to_le_bytes());
        }
        Ok(())
    }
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
    schema_hash: u64,
    emb_scale: f32,
    emb_bytes: &'a [u8],
    logits_bytes: &'a [u8],
    decision_seq: Option<u64>,
    cont_targets_bytes: &'a [u8],
    group_id: Option<u64>,
    probs_bytes: &'a [u8],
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
        let flags = u16::from_le_bytes([bytes[2], bytes[3]]);
        let kind = match RecordKind::from_u8(bytes[1]) {
            Some(RecordKind::Checkpoint) if (flags & record_flags::APPLIED_ACTION) != 0 => {
                RecordKind::AppliedAction
            }
            Some(k) => k,
            None => return Err(TapeError::InvalidKind(bytes[1])),
        };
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
        let mut cursor = end_hid;
        let schema_hash = if (flags & record_flags::HAS_SCHEMA_HASH) != 0 {
            if bytes.len() < cursor + 8 {
                return Err(TapeError::Truncated);
            }
            let h = u64::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
                bytes[cursor + 4],
                bytes[cursor + 5],
                bytes[cursor + 6],
                bytes[cursor + 7],
            ]);
            cursor += 8;
            h
        } else {
            0
        };
        let (emb_scale, emb_bytes) = if (flags & record_flags::HAS_EMB_I8) != 0 {
            if bytes.len() < cursor + 6 {
                return Err(TapeError::Truncated);
            }
            let scale = f32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            let elen = u16::from_le_bytes([bytes[cursor + 4], bytes[cursor + 5]]) as usize;
            cursor += 6;
            if bytes.len() < cursor + elen {
                return Err(TapeError::Truncated);
            }
            let slice = &bytes[cursor..cursor + elen];
            cursor += elen;
            (scale, slice)
        } else {
            (0.0, &bytes[0..0])
        };
        let logits_bytes = if (flags & record_flags::HAS_LOGITS) != 0 {
            if bytes.len() < cursor + 2 {
                return Err(TapeError::Truncated);
            }
            let nlog = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            cursor += 2;
            let lbytes = nlog * 4;
            if bytes.len() < cursor + lbytes {
                return Err(TapeError::Truncated);
            }
            let slice = &bytes[cursor..cursor + lbytes];
            cursor += lbytes;
            slice
        } else {
            &bytes[0..0]
        };
        let decision_seq = if (flags & record_flags::HAS_DECISION_SEQ) != 0 {
            if bytes.len() < cursor + 8 {
                return Err(TapeError::Truncated);
            }
            let seq = u64::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
                bytes[cursor + 4],
                bytes[cursor + 5],
                bytes[cursor + 6],
                bytes[cursor + 7],
            ]);
            cursor += 8;
            Some(seq)
        } else {
            None
        };
        let cont_targets_bytes = if (flags & record_flags::HAS_CONT_TARGETS) != 0 {
            if bytes.len() < cursor + 2 {
                return Err(TapeError::Truncated);
            }
            let ncont = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            cursor += 2;
            let cbytes = ncont * 4;
            if bytes.len() < cursor + cbytes {
                return Err(TapeError::Truncated);
            }
            let slice = &bytes[cursor..cursor + cbytes];
            cursor += cbytes;
            slice
        } else {
            &bytes[0..0]
        };
        let group_id = if (flags & record_flags::HAS_GROUP) != 0 {
            let b: [u8; 8] = bytes
                .get(cursor..cursor + 8)
                .and_then(|s| s.try_into().ok())
                .ok_or(TapeError::Truncated)?;
            cursor += 8;
            Some(u64::from_le_bytes(b))
        } else {
            None
        };
        let probs_bytes = if (flags & record_flags::HAS_PROBS) != 0 {
            let n: [u8; 2] = bytes
                .get(cursor..cursor + 2)
                .and_then(|s| s.try_into().ok())
                .ok_or(TapeError::Truncated)?;
            cursor += 2;
            let pbytes = u16::from_le_bytes(n) as usize * 4;
            bytes
                .get(cursor..cursor + pbytes)
                .ok_or(TapeError::Truncated)?
        } else {
            &bytes[0..0]
        };

        Ok(Self {
            kind,
            flags,
            ts_ms,
            tenant_id,
            stream_id,
            reward,
            schema_hash,
            emb_scale,
            emb_bytes,
            logits_bytes,
            decision_seq,
            cont_targets_bytes,
            group_id,
            probs_bytes,
            feat_bytes: &bytes[TAPE_HEADER_BYTES..end_feat],
            act_bytes: &bytes[end_feat..end_act],
            hidden_bytes: &bytes[end_act..end_hid],
        })
    }

    /// Embedded decision sequence ID (`Some(seq)` when `HAS_DECISION_SEQ` is set; `0` allocs).
    #[inline]
    #[must_use]
    pub const fn decision_seq(&self) -> Option<u64> {
        self.decision_seq
    }

    /// The event's `#[watt(group)]` id (`Some` when `HAS_GROUP` is set).
    #[inline]
    #[must_use]
    pub const fn group_id(&self) -> Option<u64> {
        self.group_id
    }

    /// Number of logged primary-head softmax probabilities (`0` when `HAS_PROBS` is absent).
    #[inline]
    #[must_use]
    pub const fn num_probs(&self) -> usize {
        self.probs_bytes.len() / 4
    }

    /// Logged primary-head softmax probabilities, zero-copy (`None` for records written
    /// without `HAS_PROBS`, including every record written before it existed).
    #[inline]
    #[must_use]
    pub fn probs(&self) -> Option<impl ExactSizeIterator<Item = f32> + 'a> {
        if (self.flags & record_flags::HAS_PROBS) == 0 {
            return None;
        }
        Some(
            self.probs_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b)),
        )
    }

    /// Read logged probability `idx` with `0` allocations.
    #[inline]
    #[must_use]
    pub fn prob(&self, idx: usize) -> Option<f32> {
        let off = idx.checked_mul(4)?;
        let b = self.probs_bytes.get(off..off + 4)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Copy logged probabilities into `dst` (`0` allocations); returns the count copied.
    #[inline]
    pub fn copy_probs_into(&self, dst: &mut [f32]) -> usize {
        let chunks = self.probs_bytes.as_chunks::<4>().0;
        let n = dst.len().min(chunks.len());
        for (slot, &b) in dst[..n].iter_mut().zip(&chunks[..n]) {
            *slot = f32::from_le_bytes(b);
        }
        n
    }

    /// `true` for a [`RecordKind::AppliedAction`] record.
    #[inline]
    #[must_use]
    pub fn is_applied_action(&self) -> bool {
        self.kind == RecordKind::AppliedAction
    }

    /// For an [`RecordKind::AppliedAction`] record, the `decision_seq` of the `Decision` it
    /// applies to (`None` for every other kind).
    #[inline]
    #[must_use]
    pub fn applied_decision_seq(&self) -> Option<u64> {
        if self.is_applied_action() {
            self.decision_seq
        } else {
            None
        }
    }

    /// For an [`RecordKind::AppliedAction`] record, copy the executed action into `dst`
    /// (`0` allocations) and return the count copied (`None` for every other kind).
    #[inline]
    pub fn copy_applied_action_into(&self, dst: &mut [i32]) -> Option<usize> {
        self.is_applied_action()
            .then(|| self.copy_actions_into(dst))
    }

    /// `true` when the record is in the project-wide global stream (`GLOBAL`; ignore
    /// `tenant_id`).
    #[inline]
    #[must_use]
    pub const fn is_global(&self) -> bool {
        (self.flags & record_flags::GLOBAL) != 0
    }

    /// Number of native `f32` continuous regression targets carried in this `WT02` record (`0` if absent).
    #[inline]
    #[must_use]
    pub const fn num_cont_targets(&self) -> usize {
        self.cont_targets_bytes.len() / 4
    }

    /// Read continuous target `idx` with `0` allocations.
    #[inline]
    #[must_use]
    pub fn cont_target(&self, idx: usize) -> Option<f32> {
        let off = idx.checked_mul(4)?;
        let b = self.cont_targets_bytes.get(off..off + 4)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Copy native `f32` continuous targets into `dst` (`0` allocations).
    #[inline]
    pub fn copy_cont_targets_into(&self, dst: &mut [f32]) -> usize {
        let chunks = self.cont_targets_bytes.as_chunks::<4>().0;
        let n = dst.len().min(chunks.len());
        for (slot, &b) in dst[..n].iter_mut().zip(&chunks[..n]) {
            *slot = f32::from_le_bytes(b);
        }
        n
    }

    /// Number of logged live policy logits carried in this `WT02` record (`0` if absent).
    #[inline]
    #[must_use]
    pub const fn num_logits(&self) -> usize {
        self.logits_bytes.len() / 4
    }

    /// Copy logged live policy logits into `dst` (`0` allocations).
    #[inline]
    pub fn copy_logits_into(&self, dst: &mut [f32]) -> usize {
        let n = dst.len().min(self.num_logits());
        for (i, slot) in dst.iter_mut().take(n).enumerate() {
            let off = i * 4;
            *slot = f32::from_le_bytes([
                self.logits_bytes[off],
                self.logits_bytes[off + 1],
                self.logits_bytes[off + 2],
                self.logits_bytes[off + 3],
            ]);
        }
        n
    }

    /// `FeatureCodec::schema_hash()` embedded in this `WT02` record (`0` if untagged/legacy).
    #[inline]
    #[must_use]
    pub const fn schema_hash(&self) -> u64 {
        self.schema_hash
    }

    /// Returns `true` if this record carries an explicit `FeatureCodec::schema_hash()` tag.
    #[inline]
    #[must_use]
    pub const fn has_schema_hash(&self) -> bool {
        (self.flags & record_flags::HAS_SCHEMA_HASH) != 0
    }

    /// Zero-copy borrowed compact `int8` embedding `(scale, raw_q_bytes)` if present (`0` allocs).
    #[inline]
    #[must_use]
    pub const fn emb_i8_raw(&self) -> Option<(f32, &'a [u8])> {
        if (self.flags & record_flags::HAS_EMB_I8) != 0 {
            Some((self.emb_scale, self.emb_bytes))
        } else {
            None
        }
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
        let chunks = self.feat_bytes.as_chunks::<4>().0;
        let n = dst.len().min(chunks.len());
        for (slot, &b) in dst[..n].iter_mut().zip(&chunks[..n]) {
            *slot = f32::from_le_bytes(b);
        }
        n
    }

    /// Copy actions into a pre-sized slice (`0` allocations).
    #[inline]
    pub fn copy_actions_into(&self, dst: &mut [i32]) -> usize {
        let chunks = self.act_bytes.as_chunks::<4>().0;
        let n = dst.len().min(chunks.len());
        for (slot, &b) in dst[..n].iter_mut().zip(&chunks[..n]) {
            *slot = i32::from_le_bytes(b);
        }
        n
    }

    fn copy_features(&self, out: &mut Vec<f32>) {
        let chunks = self.feat_bytes.as_chunks::<4>().0;
        out.extend(chunks.iter().map(|&b| f32::from_le_bytes(b)));
    }

    fn copy_actions(&self, out: &mut Vec<i32>) {
        let chunks = self.act_bytes.as_chunks::<4>().0;
        out.extend(chunks.iter().map(|&b| i32::from_le_bytes(b)));
    }

    fn copy_hidden(&self, out: &mut Vec<f32>) {
        let chunks = self.hidden_bytes.as_chunks::<4>().0;
        out.extend(chunks.iter().map(|&b| f32::from_le_bytes(b)));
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

        // Steady-state full-width fast path (ring full, not first step, full `features` slice):
        // hoist all branches out of the `0..D` loop so LLVM auto-vectorizes cleanly.
        if evict && !first && features.len() >= D {
            let feat = &features[..D];
            let ring_slot = &mut self.ring[slot];
            let sums = &mut self.sums;
            let ema = &mut self.ema;
            if feat.iter().all(|v| v.is_finite()) {
                for i in 0..D {
                    let v = feat[i];
                    let old = ring_slot[i];
                    ring_slot[i] = v;
                    sums[i] = (sums[i] - old) + v;
                    ema[i] = a.mul_add(v, inv_a * ema[i]);
                }
            } else {
                for i in 0..D {
                    let v = feat[i];
                    let v = if v.is_finite() { v } else { 0.0 };
                    let old = ring_slot[i];
                    ring_slot[i] = v;
                    sums[i] = (sums[i] - old) + v;
                    ema[i] = a.mul_add(v, inv_a * ema[i]);
                }
            }
        } else {
            for (i, ((r_slot, sum_slot), ema_slot)) in self.ring[slot]
                .iter_mut()
                .zip(self.sums.iter_mut())
                .zip(self.ema.iter_mut())
                .enumerate()
            {
                let v = features.get(i).copied().unwrap_or(0.0);
                let v = if v.is_finite() { v } else { 0.0 };
                if evict {
                    *sum_slot -= *r_slot;
                }
                *r_slot = v;
                *sum_slot += v;
                *ema_slot = if first {
                    v
                } else {
                    a.mul_add(v, inv_a * *ema_slot)
                };
            }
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

/// Canonical length-prefixed framed `WT02` daily shard writer (`0` per-record heap allocs).
///
/// Wire format (`WTS1`):
/// - 12-byte file header: `b"WTS1" | version:u16(1) | flags:u16(0) | reserved:u32(0)`
/// - Repeated frames: `len:u32 LE | payload:[u8; len]` where `payload` is a canonical `WT02`
///   record carrying `(stream_id, schema_hash)` + `obs` + optional raw `int8` `emb` + `act`/`rew`/`done`.
///
/// Works identically for RocksDB `CF_TAPE` → R2 daily upload → GPU training →
/// `VerifiedEngine::warmup_from_wt02()` with zero format conversion and zero double-uploads.
pub struct Wt02ShardWriter<W: Write> {
    writer: BufWriter<W>,
    scratch: Vec<u8>,
    records_written: u64,
    bytes_written: u64,
}

impl<W: Write> Wt02ShardWriter<W> {
    /// Create a new framed `WTS1` shard writer and immediately emit the 12-byte shard header.
    pub fn new(writer: W) -> io::Result<Self> {
        Self::with_header(writer, true)
    }

    /// Create a framed `WTS1` shard writer, emitting the 12-byte header only when `write_header`
    /// is `true` (pass `false` when appending to an existing non-empty daily `.wt02` shard).
    pub fn with_header(writer: W, write_header: bool) -> io::Result<Self> {
        let mut bw = BufWriter::with_capacity(64 * 1024, writer);
        let bytes_written = if write_header {
            let mut hdr = [0u8; WT02_SHARD_HEADER_BYTES];
            hdr[0..4].copy_from_slice(&WT02_SHARD_MAGIC);
            hdr[4..6].copy_from_slice(&1u16.to_le_bytes());
            bw.write_all(&hdr)?;
            WT02_SHARD_HEADER_BYTES as u64
        } else {
            0
        };
        Ok(Self {
            writer: bw,
            scratch: Vec::with_capacity(1024),
            records_written: 0,
            bytes_written,
        })
    }

    /// Flush buffered bytes without consuming the writer.
    #[inline]
    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }

    /// Append one pre-encoded `WT02` record slice verbatim (`0` allocations).
    #[inline]
    pub fn write_raw_record(&mut self, wt02_bytes: &[u8]) -> io::Result<()> {
        let len = u32::try_from(wt02_bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "wt02 frame > u32::MAX"))?;
        self.writer.write_all(&len.to_le_bytes())?;
        self.writer.write_all(wt02_bytes)?;
        self.records_written += 1;
        self.bytes_written += 4 + wt02_bytes.len() as u64;
        Ok(())
    }

    /// Encode and append one canonical `WT02` record (`0` heap allocs once scratch is warmed).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn write_record(
        &mut self,
        kind: RecordKind,
        flags: u16,
        ts_ms: i64,
        tenant_id: u32,
        stream_id: u16,
        schema_hash: u64,
        features: &[f32],
        emb_i8: Option<(f32, &[i8])>,
        actions: &[i32],
        hidden: &[f32],
        reward: f32,
    ) -> io::Result<()> {
        encode_record_slices_full(
            kind,
            flags,
            ts_ms,
            tenant_id,
            stream_id,
            schema_hash,
            features,
            emb_i8,
            actions,
            hidden,
            reward,
            &mut self.scratch,
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        let len = u32::try_from(self.scratch.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "wt02 frame > u32::MAX"))?;
        self.writer.write_all(&len.to_le_bytes())?;
        self.writer.write_all(&self.scratch)?;
        self.records_written += 1;
        self.bytes_written += 4 + self.scratch.len() as u64;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn records_written(&self) -> u64 {
        self.records_written
    }

    #[inline]
    #[must_use]
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Flush buffered bytes and return the underlying writer.
    pub fn finish(mut self) -> io::Result<W> {
        self.writer.flush()?;
        self.writer
            .into_inner()
            .map_err(io::IntoInnerError::into_error)
    }
}

/// Zero-copy, zero-allocation slice/mmap reader for canonical `WTS1` framed `WT02` shards.
#[derive(Debug, Clone)]
pub struct Wt02ShardReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Wt02ShardReader<'a> {
    /// Validate the 12-byte `WTS1` header and return a zero-copy reader (`0` allocs).
    #[inline]
    pub fn new(bytes: &'a [u8]) -> Result<Self, TapeError> {
        if bytes.len() < WT02_SHARD_HEADER_BYTES || bytes[0..4] != WT02_SHARD_MAGIC {
            return Err(TapeError::Truncated);
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != 1 {
            return Err(TapeError::UnsupportedVersion(ver as u8));
        }
        Ok(Self {
            data: bytes,
            pos: WT02_SHARD_HEADER_BYTES,
        })
    }

    /// Return the next raw `WT02` record slice without copying (`0` allocs).
    #[inline]
    pub fn next_raw(&mut self) -> Option<Result<&'a [u8], TapeError>> {
        if self.pos >= self.data.len() {
            return None;
        }
        if self.pos + 4 > self.data.len() {
            self.pos = self.data.len();
            return Some(Err(TapeError::Truncated));
        }
        let len = u32::from_le_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]) as usize;
        self.pos += 4;
        if self.pos + len > self.data.len() {
            self.pos = self.data.len();
            return Some(Err(TapeError::Truncated));
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Some(Ok(slice))
    }

    /// Decode the next framed `WT02` record as a zero-copy [`TapeRecordRef`] (`0` allocs).
    #[inline]
    pub fn next_record(&mut self) -> Option<Result<TapeRecordRef<'a>, TapeError>> {
        self.next_raw()
            .map(|res| res.and_then(TapeRecordRef::decode))
    }
}

impl<'a> Iterator for Wt02ShardReader<'a> {
    type Item = Result<TapeRecordRef<'a>, TapeError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.next_record()
    }
}

/// Streaming reader for canonical `WTS1` shards over any `std::io::Read` (`0` per-record allocs
/// once internal frame buffer is warmed).
pub struct Wt02ShardStreamReader<R: Read> {
    reader: BufReader<R>,
    frame_buf: Vec<u8>,
}

impl<R: Read> Wt02ShardStreamReader<R> {
    pub fn new(reader: R) -> io::Result<Self> {
        let mut br = BufReader::with_capacity(64 * 1024, reader);
        let mut hdr = [0u8; WT02_SHARD_HEADER_BYTES];
        br.read_exact(&mut hdr)?;
        if hdr[0..4] != WT02_SHARD_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid WTS1 shard magic",
            ));
        }
        let ver = u16::from_le_bytes([hdr[4], hdr[5]]);
        if ver != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported WTS1 shard version {ver}"),
            ));
        }
        Ok(Self {
            reader: br,
            frame_buf: Vec::with_capacity(1024),
        })
    }

    /// Read the next frame into the internal reusable buffer and return a borrowed [`TapeRecordRef`]
    /// (`0` heap allocs once buffer capacity is reached).
    #[inline]
    pub fn next_record(&mut self) -> io::Result<Option<TapeRecordRef<'_>>> {
        let mut len_buf = [0u8; 4];
        match self.reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        self.frame_buf.resize(len, 0);
        self.reader.read_exact(&mut self.frame_buf)?;
        let rec = TapeRecordRef::decode(&self.frame_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(Some(rec))
    }

    /// Stream every remaining record in this `WTS1` shard to `f` with **`0` per-record heap
    /// allocations** (reusing the internal frame buffer), returning the count of records visited.
    #[inline]
    pub fn for_each_record<F>(&mut self, mut f: F) -> io::Result<usize>
    where
        F: FnMut(TapeRecordRef<'_>),
    {
        let mut count = 0usize;
        while let Some(rec) = self.next_record()? {
            f(rec);
            count += 1;
        }
        Ok(count)
    }
}

/// Daily-rotated framed `WTS1` (`YYYYMMDD.wt02`) shard sink (`0` per-record heap allocs
/// once the active day's file is open).
///
/// Eliminates bespoke file framing & rotation across Watt and every project, including
/// OW API while preventing unbounded single-file OOMs.
pub struct DailyWt02Sink {
    dir: PathBuf,
    current_day: [u8; 8],
    /// Cached UTC day bounds `[day_start_ms, day_end_ms)` so same-day appends skip
    /// `yyyymmdd_from_ts_ms` calendar division/modulo completely (2 integer comparisons).
    day_start_ms: i64,
    day_end_ms: i64,
    writer: Option<Wt02ShardWriter<File>>,
    scratch: Vec<u8>,
}

impl DailyWt02Sink {
    const MS_PER_DAY: i64 = 86_400_000;

    /// Open (or create) a directory of daily `YYYYMMDD.wt02` shards.
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            current_day: [0u8; 8],
            day_start_ms: i64::MAX,
            day_end_ms: i64::MIN,
            writer: None,
            scratch: Vec::with_capacity(1024),
        })
    }

    /// Open a directory of daily `YYYYMMDD.wt02` shards for a **fresh snapshot re-export**,
    /// removing any existing `*.wt02` files in `dir` first so repeated snapshot exports never
    /// duplicate-append records into old daily shards (fixes a duplicate-append bug).
    pub fn open_fresh(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        if let Ok(rd) = fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("wt02") {
                    let _ = fs::remove_file(&p);
                }
            }
        }
        Self::open(dir)
    }

    /// Log a delayed realized reward correlated back to an earlier decision's `decision_seq`
    /// directly onto the daily `YYYYMMDD.wt02` shard (`0` allocations on same UTC day).
    #[inline]
    pub fn append_correlated_reward(
        &mut self,
        ts_ms: i64,
        tenant_id: u32,
        stream_id: u16,
        decision_seq: u64,
        reward: f32,
        done: bool,
    ) -> io::Result<()> {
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
            tenant_id,
            stream_id,
            &[],
            &seq_words,
            &[],
            reward,
            &mut self.scratch,
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        if ts_ms < self.day_start_ms || ts_ms >= self.day_end_ms || self.writer.is_none() {
            self.rotate_day(ts_ms)?;
        }
        self.writer
            .as_mut()
            .expect("writer initialized")
            .write_raw_record(&self.scratch)
    }

    #[cold]
    fn rotate_day(&mut self, ts_ms: i64) -> io::Result<()> {
        let day = yyyymmdd_from_ts_ms(ts_ms);
        let day_index = ts_ms.div_euclid(Self::MS_PER_DAY);
        let start = day_index.saturating_mul(Self::MS_PER_DAY);
        let end = start.saturating_add(Self::MS_PER_DAY);
        if self.writer.is_none() || self.current_day != day {
            if let Some(mut prev) = self.writer.take() {
                let _ = prev.flush();
            }
            let day_str = std::str::from_utf8(&day).unwrap_or("19700101");
            let path = self.dir.join(format!("{day_str}.wt02"));
            let file = OpenOptions::new().create(true).append(true).open(&path)?;
            let is_empty = file.metadata().map_or(true, |m| m.len() == 0);
            self.writer = Some(Wt02ShardWriter::with_header(file, is_empty)?);
            self.current_day = day;
        }
        self.day_start_ms = start;
        self.day_end_ms = end;
        Ok(())
    }

    /// Append one pre-encoded `WT02` record slice into the `YYYYMMDD.wt02` shard for `ts_ms`
    /// (`0` heap allocations while staying on the same UTC day).
    #[inline]
    pub fn append_raw(&mut self, ts_ms: i64, wt02_bytes: &[u8]) -> io::Result<()> {
        if ts_ms < self.day_start_ms || ts_ms >= self.day_end_ms || self.writer.is_none() {
            self.rotate_day(ts_ms)?;
        }
        self.writer
            .as_mut()
            .expect("writer initialized")
            .write_raw_record(wt02_bytes)
    }

    /// Encode and append one canonical `WT02` record into the `YYYYMMDD.wt02` shard for `ts_ms`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn append_record(
        &mut self,
        kind: RecordKind,
        flags: u16,
        ts_ms: i64,
        tenant_id: u32,
        stream_id: u16,
        schema_hash: u64,
        features: &[f32],
        emb_i8: Option<(f32, &[i8])>,
        actions: &[i32],
        hidden: &[f32],
        reward: f32,
    ) -> io::Result<()> {
        encode_record_slices_full(
            kind,
            flags,
            ts_ms,
            tenant_id,
            stream_id,
            schema_hash,
            features,
            emb_i8,
            actions,
            hidden,
            reward,
            &mut self.scratch,
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        if ts_ms < self.day_start_ms || ts_ms >= self.day_end_ms || self.writer.is_none() {
            self.rotate_day(ts_ms)?;
        }
        self.writer
            .as_mut()
            .expect("writer initialized")
            .write_raw_record(&self.scratch)
    }

    /// Flush the currently open daily shard file to OS page cache.
    #[inline]
    pub fn flush(&mut self) -> io::Result<()> {
        if let Some(w) = self.writer.as_mut() {
            w.flush()?;
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

fn list_sorted_wt02_shards(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return Ok(paths);
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.contains("lockbox") || lower.ends_with(".tmp") {
            continue;
        }
        if lower.ends_with(".wt02") || lower.ends_with(".wt02.zst") {
            paths.push(p);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Read up to the most recent `max_records` raw `WT02` records from daily `.wt02` shards in
/// `dir`, scanning newest-to-oldest so old shards are never loaded into memory, and returning
/// records in **strict chronological order** (oldest → newest) for
/// `VerifiedEngine::warmup_from_wt02` / `poll_reload_wt02_with`.
pub fn read_recent_wt02_records(
    dir: impl AsRef<Path>,
    max_records: usize,
) -> io::Result<Vec<Vec<u8>>> {
    read_recent_wt02_records_filtered(dir, max_records, None, None)
}

/// Stream- and observation-dimension-filtered variant of [`read_recent_wt02_records`].
///
/// In multi-stream `wt02` directories (where e.g. `fleet_YYYYMMDD.wt02` sorts after
/// `YYYYMMDD.wt02`), filtering by `stream_filter` and/or `expected_obs_dim` ensures recent
/// records from another stream never crowd out the target stream's warmup & `ObsMonitor`
/// calibration window.
pub fn read_recent_wt02_records_filtered(
    dir: impl AsRef<Path>,
    max_records: usize,
    stream_filter: Option<u16>,
    expected_obs_dim: Option<usize>,
) -> io::Result<Vec<Vec<u8>>> {
    if max_records == 0 {
        return Ok(Vec::new());
    }
    let shards = list_sorted_wt02_shards(dir.as_ref())?;
    let mut rev_chunks: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut collected = 0usize;
    let needs_filter = stream_filter.is_some() || expected_obs_dim.is_some();

    for path in shards.into_iter().rev() {
        if path.extension().and_then(|s| s.to_str()) != Some("wt02") {
            continue;
        }
        let bytes = fs::read(&path)?;
        let Ok(mut reader) = Wt02ShardReader::new(&bytes) else {
            continue;
        };
        let mut day_recs: Vec<Vec<u8>> = Vec::new();
        while let Some(Ok(raw)) = reader.next_raw() {
            if needs_filter {
                let Ok(rec) = TapeRecordRef::decode(raw) else {
                    continue;
                };
                if let Some(sid) = stream_filter {
                    if rec.stream_id != sid {
                        continue;
                    }
                }
                if let Some(dim) = expected_obs_dim {
                    if rec.feat_bytes.len() / 4 != dim {
                        continue;
                    }
                }
            }
            day_recs.push(raw.to_vec());
        }
        if day_recs.is_empty() {
            continue;
        }
        let need = max_records - collected;
        if day_recs.len() > need {
            let start = day_recs.len() - need;
            day_recs.drain(..start);
        }
        collected += day_recs.len();
        rev_chunks.push(day_recs);
        if collected >= max_records {
            break;
        }
    }

    let mut out = Vec::with_capacity(collected);
    for chunk in rev_chunks.into_iter().rev() {
        out.extend(chunk);
    }
    Ok(out)
}

/// Structurally split daily `.wt02` / `.wt02.zst` shards in `dir` into
/// `(train_val_shards, local_lockbox_shards)` by holding out the trailing `lockbox_days`
/// shards locally so lockbox data can NEVER leak into shared R2 uploads.
pub fn split_train_val_and_lockbox_shards(
    dir: impl AsRef<Path>,
    lockbox_days: usize,
) -> io::Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let mut all = list_sorted_wt02_shards(dir.as_ref())?;
    if lockbox_days == 0 {
        return Ok((all, Vec::new()));
    }
    let split_at = all.len().saturating_sub(lockbox_days);
    let lockbox = all.split_off(split_at);
    Ok((all, lockbox))
}

/// Convenience helper returning ONLY the train+val shards (structurally excluding the
/// trailing `lockbox_days` shards from R2 export).
pub fn export_train_val_only(
    dir: impl AsRef<Path>,
    lockbox_days: usize,
) -> io::Result<Vec<PathBuf>> {
    let (train_val, _lockbox) = split_train_val_and_lockbox_shards(dir, lockbox_days)?;
    Ok(train_val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_and_global_round_trip_and_old_records_stay_readable() {
        let mut buf = Vec::new();
        let emb = [1i8, -2, 3];
        TapeRecordBuilder::new(RecordKind::Event, 42)
            .flags(record_flags::GLOBAL)
            .tenant(7)
            .stream(3)
            .schema_hash(0xabcd)
            .features(&[1.0, 2.0])
            .emb_i8(0.5, &emb)
            .cont_targets(&[9.0])
            .group(0xdead_beef_0000_0001)
            .encode_into(&mut buf)
            .unwrap();
        let r = TapeRecordRef::decode(&buf).unwrap();
        assert_eq!(r.group_id(), Some(0xdead_beef_0000_0001));
        assert!(r.is_global());
        assert_eq!((r.schema_hash(), r.num_cont_targets()), (0xabcd, 1));
        assert_eq!(r.emb_i8_raw().map(|e| e.1.len()), Some(3));
        assert_eq!(r.feature(1), Some(2.0));
        assert_eq!(
            TapeRecordRef::decode(&buf[..buf.len() - 1]).err(),
            Some(TapeError::Truncated)
        );
        // Owned round trip keeps the group.
        let owned = TapeRecord::decode(&buf).unwrap();
        let mut again = Vec::new();
        owned.encode_into(&mut again).unwrap();
        let back = TapeRecord::decode(&again).unwrap();
        assert_eq!(
            (back.group_id, back.cont_targets),
            (Some(0xdead_beef_0000_0001), vec![9.0])
        );
        // A record written before bits 10/11 existed: no group, not global.
        TapeRecordBuilder::new(RecordKind::Event, 42)
            .tenant(7)
            .features(&[1.0])
            .encode_into(&mut buf)
            .unwrap();
        let old = TapeRecordRef::decode(&buf).unwrap();
        assert_eq!((old.group_id(), old.is_global()), (None, false));
        // A stray HAS_GROUP flag without a group is cleared by the builder.
        TapeRecordBuilder::new(RecordKind::Event, 42)
            .flags(record_flags::HAS_GROUP)
            .encode_into(&mut buf)
            .unwrap();
        assert_eq!(TapeRecordRef::decode(&buf).unwrap().group_id(), None);
    }

    #[test]
    fn probs_trailer_is_invisible_to_old_readers_and_old_records_have_none() {
        let obs = [1.0f32, 2.0];
        let probs = [0.25f32, 0.5, 0.25];
        let mut old = Vec::new();
        let mut new = Vec::new();
        encode_record_slices_with_seq(
            RecordKind::Decision,
            0,
            7,
            1,
            2,
            0xab,
            42,
            &obs,
            &[1],
            &[0.5],
            0.0,
            &mut old,
        )
        .unwrap();
        encode_record_slices_with_seq_probs(
            RecordKind::Decision,
            0,
            7,
            1,
            2,
            0xab,
            42,
            &obs,
            &[1],
            &[0.5],
            &probs,
            0.0,
            &mut new,
        )
        .unwrap();
        // Old-format record: no probs.
        let o = TapeRecordRef::decode(&old).unwrap();
        assert!(o.probs().is_none());
        assert_eq!((o.num_probs(), o.prob(0)), (0, None));
        // New record = old bytes (bar the HAS_PROBS flag bit) + trailer, so a reader that stops
        // after the trailers it knows sees exactly the old record.
        assert_eq!(new.len(), old.len() + 2 + probs.len() * 4);
        let mut stripped = new[..old.len()].to_vec();
        let f = u16::from_le_bytes([stripped[6], stripped[7]]) & !record_flags::HAS_PROBS;
        stripped[6..8].copy_from_slice(&f.to_le_bytes());
        assert_eq!(stripped, old);
        let n = TapeRecordRef::decode(&new).unwrap();
        assert_eq!(n.probs().unwrap().collect::<Vec<_>>(), probs);
        assert_eq!((n.decision_seq(), n.action(0)), (Some(42), Some(1)));
        let mut dst = [0.0f32; 8];
        assert_eq!(n.copy_probs_into(&mut dst), 3);
        assert_eq!(n.prob(1), Some(0.5));
        let flags = n.flags;
        assert_eq!(
            TapeRecordRef::decode(&new[..new.len() - 1]).err(),
            Some(TapeError::Truncated)
        );
        // Empty probs writes the old bytes exactly.
        encode_record_slices_with_seq_probs(
            RecordKind::Decision,
            0,
            7,
            1,
            2,
            0xab,
            42,
            &obs,
            &[1],
            &[0.5],
            &[],
            0.0,
            &mut new,
        )
        .unwrap();
        assert_eq!(new, old);
        // A HAS_PROBS flag copied from a decoded record never dangles on re-encode.
        let mut again = Vec::new();
        TapeRecordBuilder::new(RecordKind::Decision, 7)
            .flags(flags)
            .features(&obs)
            .encode_into(&mut again)
            .unwrap();
        assert!(TapeRecordRef::decode(&again).unwrap().probs().is_none());
    }

    #[test]
    fn applied_action_travels_as_flagged_checkpoint() {
        let mut buf = Vec::new();
        TapeRecordBuilder::new(RecordKind::AppliedAction, 99)
            .tenant(3)
            .stream(1)
            .actions(&[2, 0])
            .decision_seq(17)
            .encode_into(&mut buf)
            .unwrap();
        assert_eq!(buf[5], RecordKind::Checkpoint as u8);
        let r = TapeRecordRef::decode(&buf).unwrap();
        assert_eq!(r.kind, RecordKind::AppliedAction);
        assert!(r.is_applied_action());
        assert_eq!(r.applied_decision_seq(), Some(17));
        let mut a = [0i32; 2];
        assert_eq!(r.copy_applied_action_into(&mut a), Some(2));
        assert_eq!(a, [2, 0]);
        // Decoding to owned and re-encoding (kind + copied flags) keeps the kind.
        let owned = TapeRecord::decode(&buf).unwrap();
        assert_eq!(owned.kind, RecordKind::AppliedAction);
        let mut again = Vec::new();
        TapeRecordBuilder::new(owned.kind, owned.ts_ms)
            .flags(owned.flags)
            .actions(&owned.actions)
            .encode_into(&mut again)
            .unwrap();
        assert_eq!(
            TapeRecordRef::decode(&again).unwrap().kind,
            RecordKind::AppliedAction
        );
        // A genuine Checkpoint (and a stray APPLIED_ACTION flag on another kind) stays itself.
        TapeRecordBuilder::new(RecordKind::Checkpoint, 99)
            .encode_into(&mut buf)
            .unwrap();
        let c = TapeRecordRef::decode(&buf).unwrap();
        assert_eq!(
            (c.kind, c.applied_decision_seq()),
            (RecordKind::Checkpoint, None)
        );
        TapeRecordBuilder::new(RecordKind::Decision, 99)
            .flags(record_flags::APPLIED_ACTION)
            .decision_seq(5)
            .encode_into(&mut buf)
            .unwrap();
        let d = TapeRecordRef::decode(&buf).unwrap();
        assert_eq!(
            (d.kind, d.applied_decision_seq()),
            (RecordKind::Decision, None)
        );
        assert_eq!(d.copy_applied_action_into(&mut a), None);
    }
}
