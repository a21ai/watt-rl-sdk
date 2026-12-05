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

/// 4-byte magic prefix (`"WT02"`) of every `CF_TAPE` record.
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
    /// The record does not start with [`TAPE_ENVELOPE_MAGIC`].
    BadMagic,
    UnsupportedVersion(u8),
    InvalidKind(u8),
    LengthOverflow,
}

impl fmt::Display for TapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "tape record truncated"),
            Self::BadMagic => write!(f, "tape record lacks the WT02 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported tape record version {v}"),
            Self::InvalidKind(k) => write!(f, "invalid tape record kind {k}"),
            Self::LengthOverflow => write!(f, "tape record payload exceeds u16 element limit"),
        }
    }
}

impl std::error::Error for TapeError {}

#[inline(always)]
fn write_le<T: Copy>(dst: &mut [u8], src: &[T], le: fn(T) -> [u8; 4]) {
    for (chunk, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
        *chunk = le(v);
    }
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
        // The trailer flags are the builder's to set: the caller's are cleared, then derived.
        let trailers = [
            (has_schema, record_flags::HAS_SCHEMA_HASH),
            (emb_len.is_some(), record_flags::HAS_EMB_I8),
            (has_logits, record_flags::HAS_LOGITS),
            (has_seq, record_flags::HAS_DECISION_SEQ),
            (has_cont, record_flags::HAS_CONT_TARGETS),
            (self.group_id.is_some(), record_flags::HAS_GROUP),
        ];
        let flags = trailers.iter().fold(
            self.flags,
            |f, &(on, bit)| {
                if on {
                    f | bit
                } else {
                    f & !bit
                }
            },
        );
        let emb_bytes = emb_len.map_or(0, |l| 6 + l as usize);
        let trailer = |v: &[f32]| if v.is_empty() { 0 } else { 2 + v.len() * 4 };
        let (logits_bytes, cont_bytes) = (trailer(self.logits), trailer(self.cont_targets));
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
        buf[4] = TAPE_ENVELOPE_VERSION;
        buf[5] = self.kind as u8;
        buf[6..8].copy_from_slice(&flags.to_le_bytes());
        buf[8..16].copy_from_slice(&self.ts_ms.to_le_bytes());
        buf[16..20].copy_from_slice(&self.tenant_id.to_le_bytes());
        buf[20..22].copy_from_slice(&self.stream_id.to_le_bytes());
        buf[22..24].copy_from_slice(&nf.to_le_bytes());
        buf[24..26].copy_from_slice(&na.to_le_bytes());
        buf[26..28].copy_from_slice(&nh.to_le_bytes());
        buf[28..32].copy_from_slice(&self.reward.to_le_bytes());
        let mut pos = 4 + TAPE_HEADER_BYTES;
        write_le(&mut buf[pos..], self.features, f32::to_le_bytes);
        pos += self.features.len() * 4;
        write_le(&mut buf[pos..], self.actions, i32::to_le_bytes);
        pos += self.actions.len() * 4;
        write_le(&mut buf[pos..], self.hidden, f32::to_le_bytes);
        pos += self.hidden.len() * 4;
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
            write_le(&mut buf[pos..], self.logits, f32::to_le_bytes);
            pos += self.logits.len() * 4;
        }
        if let Some(seq) = self.decision_seq {
            buf[pos..pos + 8].copy_from_slice(&seq.to_le_bytes());
            pos += 8;
        }
        if has_cont {
            buf[pos..pos + 2].copy_from_slice(&nc.to_le_bytes());
            pos += 2;
            write_le(&mut buf[pos..], self.cont_targets, f32::to_le_bytes);
            pos += self.cont_targets.len() * 4;
        }
        if let Some(g) = self.group_id {
            buf[pos..pos + 8].copy_from_slice(&g.to_le_bytes());
        }
        Ok(())
    }
}

/// A bounds-checked little-endian read position over a record (`0` allocations).
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], TapeError> {
        let s = self
            .bytes
            .get(self.at..self.at + n)
            .ok_or(TapeError::Truncated)?;
        self.at += n;
        Ok(s)
    }

    #[inline]
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], TapeError> {
        self.take(N)?.try_into().map_err(|_| TapeError::Truncated)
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
    decision_seq: Option<u64>,
    cont_targets_bytes: &'a [u8],
    group_id: Option<u64>,
    feat_bytes: &'a [u8],
    act_bytes: &'a [u8],
}

impl<'a> TapeRecordRef<'a> {
    /// Validate and decode a zero-copy borrowed view (`0` heap allocations).
    ///
    /// The record starts with [`TAPE_ENVELOPE_MAGIC`] ([`TapeError::BadMagic`] otherwise).
    #[inline]
    pub fn decode(bytes: &'a [u8]) -> Result<Self, TapeError> {
        let bytes = match bytes.split_first_chunk::<4>() {
            Some((m, rest)) if *m == TAPE_ENVELOPE_MAGIC => rest,
            Some(_) => return Err(TapeError::BadMagic),
            None => return Err(TapeError::Truncated),
        };
        if bytes.len() < TAPE_HEADER_BYTES {
            return Err(TapeError::Truncated);
        }
        let ver = bytes[0];
        if ver != TAPE_ENVELOPE_VERSION {
            return Err(TapeError::UnsupportedVersion(ver));
        }
        let mut c = Cursor { bytes, at: 2 };
        let kind = RecordKind::from_u8(bytes[1]).ok_or(TapeError::InvalidKind(bytes[1]))?;
        let flags = u16::from_le_bytes(c.arr()?);
        let ts_ms = i64::from_le_bytes(c.arr()?);
        let tenant_id = u32::from_le_bytes(c.arr()?);
        let stream_id = u16::from_le_bytes(c.arr()?);
        let nf = usize::from(u16::from_le_bytes(c.arr()?));
        let na = usize::from(u16::from_le_bytes(c.arr()?));
        let nh = usize::from(u16::from_le_bytes(c.arr()?));
        let reward = f32::from_le_bytes(c.arr()?);
        let feat_bytes = c.take(nf * 4)?;
        let act_bytes = c.take(na * 4)?;
        c.take(nh * 4)?;
        let has = |bit: u16| flags & bit != 0;
        let schema_hash = if has(record_flags::HAS_SCHEMA_HASH) {
            u64::from_le_bytes(c.arr()?)
        } else {
            0
        };
        let (emb_scale, emb_bytes) = if has(record_flags::HAS_EMB_I8) {
            let scale = f32::from_le_bytes(c.arr()?);
            let elen = u16::from_le_bytes(c.arr()?);
            (scale, c.take(usize::from(elen))?)
        } else {
            (0.0, &bytes[0..0])
        };
        if has(record_flags::HAS_LOGITS) {
            // The logits trailer (replay audits): not read here, skipped.
            let n = u16::from_le_bytes(c.arr()?);
            c.take(usize::from(n) * 4)?;
        }
        let decision_seq = if has(record_flags::HAS_DECISION_SEQ) {
            Some(u64::from_le_bytes(c.arr()?))
        } else {
            None
        };
        let cont_targets_bytes = if has(record_flags::HAS_CONT_TARGETS) {
            let n = u16::from_le_bytes(c.arr()?);
            c.take(usize::from(n) * 4)?
        } else {
            &bytes[0..0]
        };
        let group_id = if has(record_flags::HAS_GROUP) {
            Some(u64::from_le_bytes(c.arr()?))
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
            decision_seq,
            cont_targets_bytes,
            group_id,
            feat_bytes,
            act_bytes,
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

    /// `FeatureCodec::schema_hash()` embedded in this `WT02` record (`0` if untagged).
    #[inline]
    #[must_use]
    pub const fn schema_hash(&self) -> u64 {
        self.schema_hash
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
    pub const fn num_actions(&self) -> usize {
        self.act_bytes.len() / 4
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
}

/// Re-encode the `WT02` record `raw` into `out` with a new `stream_id` and feature slot,
/// everything else (flags, actions, hidden state, reward and every trailer) byte for byte;
/// `features` may be longer or shorter than the record's (`n_feat` follows it), the `WT02`
/// magic prefix kept.
///
/// # Errors
/// A malformed `raw`, or more than `u16::MAX` features.
pub fn rewrite_record(
    raw: &[u8],
    stream_id: u16,
    features: &[f32],
    out: &mut Vec<u8>,
) -> Result<(), TapeError> {
    TapeRecordRef::decode(raw)?;
    let pre = TAPE_ENVELOPE_MAGIC.len();
    let nf = u16::try_from(features.len()).map_err(|_| TapeError::LengthOverflow)?;
    let old_nf = usize::from(u16::from_le_bytes([raw[pre + 18], raw[pre + 19]]));
    let end_feat = pre + TAPE_HEADER_BYTES + old_nf * 4;
    out.clear();
    out.reserve(raw.len() + features.len() * 4);
    out.extend_from_slice(&raw[..pre + TAPE_HEADER_BYTES]);
    out[pre + 16..pre + 18].copy_from_slice(&stream_id.to_le_bytes());
    out[pre + 18..pre + 20].copy_from_slice(&nf.to_le_bytes());
    for v in features {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&raw[end_feat..]);
    Ok(())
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
        if write_header {
            let mut hdr = [0u8; WT02_SHARD_HEADER_BYTES];
            hdr[0..4].copy_from_slice(&WT02_SHARD_MAGIC);
            hdr[4..6].copy_from_slice(&1u16.to_le_bytes());
            bw.write_all(&hdr)?;
        }
        Ok(Self { writer: bw })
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
        Ok(())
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
        let mut c = Cursor {
            bytes: self.data,
            at: self.pos,
        };
        let r = c.arr().and_then(|n| c.take(u32::from_le_bytes(n) as usize));
        // A truncated record ends the shard.
        self.pos = if r.is_ok() { c.at } else { self.data.len() };
        Some(r)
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
    fn rewrite_record_changes_kind_and_slot_and_keeps_every_trailer() {
        let mut buf = Vec::new();
        let emb = [1i8, -2, 3];
        TapeRecordBuilder::new(RecordKind::Decision, 42)
            .flags(record_flags::GLOBAL)
            .tenant(7)
            .stream(3)
            .schema_hash(0xabcd)
            .features(&[1.0, 2.0])
            .actions(&[4, 5])
            .emb_i8(0.5, &emb)
            .group(9)
            .reward(1.5)
            .encode_into(&mut buf)
            .unwrap();
        let mut out = Vec::new();
        assert_eq!(
            TapeRecordRef::decode(&buf[4..]).err(),
            Some(TapeError::BadMagic)
        );
        for feats in [&[8.0f32, 9.0, 10.0][..], &[8.0][..]] {
            let src = &buf[..];
            rewrite_record(src, 1, feats, &mut out).unwrap();
            assert!(out.starts_with(&TAPE_ENVELOPE_MAGIC));
            let (a, b) = (
                TapeRecordRef::decode(src).unwrap(),
                TapeRecordRef::decode(&out).unwrap(),
            );
            assert_eq!(b.stream_id, 1);
            assert!(b.feature(feats.len()).is_none() && b.feature(feats.len() - 1).is_some());
            assert_eq!(b.feature(0), Some(8.0));
            assert_eq!(
                (b.kind, b.flags, b.ts_ms, b.tenant_id),
                (a.kind, a.flags, 42, 7)
            );
            assert_eq!(
                (b.action(1), b.reward, b.group_id()),
                (Some(5), 1.5, Some(9))
            );
            assert_eq!(b.schema_hash(), 0xabcd);
            assert_eq!(b.emb_i8_raw(), a.emb_i8_raw());
        }
        assert!(rewrite_record(&buf[..10], 0, &[], &mut out).is_err());
    }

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

    #[test]
    fn every_trailer_round_trips_and_every_cut_is_truncated() {
        let mut buf = Vec::new();
        let emb = [1i8, -2, 3];
        TapeRecordBuilder::new(RecordKind::Decision, -5)
            // Caller trailer bits are the builder's: cleared, then derived.
            .flags(record_flags::HAS_LOGITS | record_flags::GLOBAL)
            .tenant(u32::MAX)
            .stream(2)
            .schema_hash(7)
            .features(&[1.0, -2.0])
            .actions(&[-3])
            .hidden(&[0.25])
            .emb_i8(0.5, &emb)
            .logits(&[0.1, 0.2])
            .decision_seq(11)
            .cont_targets(&[4.0, 5.0])
            .group(12)
            .reward(-1.0)
            .encode_into(&mut buf)
            .unwrap();
        // The wire bytes, pinned (taken before the encoder's table rewrite).
        let mut pinned = Vec::new();
        TapeRecordBuilder::new(RecordKind::Decision, -5)
            .flags(record_flags::HAS_LOGITS | record_flags::GLOBAL | 0x4000)
            .tenant(u32::MAX)
            .stream(2)
            .schema_hash(7)
            .features(&[1.0, -2.0])
            .actions(&[-3])
            .hidden(&[0.25])
            .emb_i8(0.5, &emb)
            .logits(&[0.1, 0.2])
            .decision_seq(11)
            .cont_targets(&[4.0, 5.0])
            .group(12)
            .reward(-1.0)
            .encode_into(&mut pinned)
            .unwrap();
        assert_eq!(
            pinned,
            [
                87, 84, 48, 50, 1, 1, 240, 77, 251, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                255, 255, 2, 0, 2, 0, 1, 0, 1, 0, 0, 0, 128, 191, 0, 0, 128, 63, 0, 0, 0, 192, 253,
                255, 255, 255, 0, 0, 128, 62, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 63, 3, 0, 1, 254, 3,
                2, 0, 205, 204, 204, 61, 205, 204, 76, 62, 11, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0,
                128, 64, 0, 0, 160, 64, 12, 0, 0, 0, 0, 0, 0, 0
            ]
        );
        TapeRecordBuilder::new(RecordKind::Event, 1)
            .flags(0xffff)
            .encode_into(&mut pinned)
            .unwrap();
        assert_eq!(
            pinned,
            [
                87, 84, 48, 50, 1, 0, 15, 250, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0
            ]
        );
        let r = TapeRecordRef::decode(&buf).unwrap();
        assert_eq!(
            (r.kind, r.ts_ms, r.tenant_id, r.stream_id),
            (RecordKind::Decision, -5, u32::MAX, 2)
        );
        assert_eq!(
            (r.feature(1), r.action(0), r.reward),
            (Some(-2.0), Some(-3), -1.0)
        );
        assert_eq!(
            (r.schema_hash(), r.decision_seq(), r.group_id()),
            (7, Some(11), Some(12))
        );
        assert_eq!(r.emb_i8_raw(), Some((0.5, &[1u8, 254, 3][..])));
        assert_eq!(r.num_cont_targets(), 2);
        assert!(r.is_global());
        for cut in 0..buf.len() {
            assert_eq!(
                TapeRecordRef::decode(&buf[..cut]).err(),
                Some(TapeError::Truncated),
                "cut {cut}"
            );
        }
        // Without trailers no trailer bit survives.
        TapeRecordBuilder::new(RecordKind::Event, 1)
            .flags(record_flags::HAS_GROUP | record_flags::HAS_SCHEMA_HASH)
            .encode_into(&mut buf)
            .unwrap();
        let r = TapeRecordRef::decode(&buf).unwrap();
        assert_eq!(
            (r.group_id(), r.schema_hash(), r.decision_seq()),
            (None, 0, None)
        );
        // A shard whose last record is cut yields the whole records, one error, then ends.
        let mut w = Wt02ShardWriter::new(Vec::new()).unwrap();
        w.write_raw_record(&buf).unwrap();
        w.write_raw_record(&buf).unwrap();
        let mut shard = w.finish().unwrap();
        shard.truncate(shard.len() - 1);
        let mut rd = Wt02ShardReader::new(&shard).unwrap();
        assert_eq!(rd.next_raw(), Some(Ok(&buf[..])));
        assert_eq!(rd.next_raw(), Some(Err(TapeError::Truncated)));
        assert_eq!(rd.next_raw(), None);
    }
}
