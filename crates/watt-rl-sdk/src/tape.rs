//! Universal zero-dependency, zero-allocation Event Tape (`CF_TAPE`) primitives.
//!
//! - [`TapeKey`]: 16-byte lexicographic key `[YYYYMMDD (8B ASCII) | seq u64 BE (8B)]`
//!   (8-byte prefix bloom-filter friendly for single-day and date-range scans).
//! - [`TapeRecord`] & [`TapeRecordRef`]: compact binary envelope with buffer-reusing
//!   [`TapeRecord::encode_into`] (`0` allocs once warmed) and zero-copy borrowed
//!   [`TapeRecordRef::decode`] (`0` allocs directly over RocksDB value slices).

use std::fmt;
use std::io::{self, BufWriter, Write};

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
    dst[0] = TAPE_ENVELOPE_VERSION;
    dst[1] = kind as u8;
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
            Some(u64::from_le_bytes(b))
        } else {
            None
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

    /// For a delayed `RecordKind::Reward` record logged via
    /// a correlated reward record, returns the target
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

/// Canonical length-prefixed framed `WT02` daily shard writer (`0` per-record heap allocs).
///
/// Wire format (`WTS1`):
/// - 12-byte file header: `b"WTS1" | version:u16(1) | flags:u16(0) | reserved:u32(0)`
/// - Repeated frames: `len:u32 LE | payload:[u8; len]` where `payload` is a canonical `WT02`
///   record carrying `(stream_id, schema_hash)` + `obs` + optional raw `int8` `emb` + `act`/`rew`/`done`.
///
/// Works identically for RocksDB `CF_TAPE` → R2 daily upload → GPU training →
/// training with zero format conversion and zero double-uploads.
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
}
