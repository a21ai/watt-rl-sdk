//! Zero-dependency, zero-allocation `WT02` event tape records and `WTS1` framed shards.

use std::fmt;
use std::io::{self, BufWriter, Write};

use watt_train_schema::MAX_REF_SLOTS;

pub const TAPE_ENVELOPE_VERSION: u8 = 1;
pub const TAPE_ENVELOPE_MAGIC: [u8; 4] = *b"WT02";
pub const WT02_SHARD_MAGIC: [u8; 4] = *b"WTS1";
pub const WT02_SHARD_HEADER_BYTES: usize = 12;
pub const TAPE_HEADER_BYTES: usize = 28;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RecordKind {
    Event = 0,
    Decision = 1,
    Reward = 2,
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

pub mod record_flags {
    pub const DONE: u16 = 1 << 0;
    pub const SHADOW: u16 = 1 << 1;
    pub const HAS_REWARD: u16 = 1 << 2;
    pub const CLAMPED: u16 = 1 << 3;
    pub const HAS_SCHEMA_HASH: u16 = 1 << 4;
    pub const HAS_EMB_I8: u16 = 1 << 5;
    pub const HAS_LOGITS: u16 = 1 << 6;
    pub const HAS_DECISION_SEQ: u16 = 1 << 7;
    pub const HAS_CONT_TARGETS: u16 = 1 << 8;
    pub const HAS_GROUP: u16 = 1 << 10;
    pub const GLOBAL: u16 = 1 << 11;
    pub const HAS_PROBS: u16 = 1 << 12;
    pub const HAS_REFS: u16 = 1 << 13;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TapeError {
    Truncated,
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
    for (chunk, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
        *chunk = le(v);
    }
}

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
    pub group_id: Option<u64>,
    pub probs: &'a [f32],
    pub refs: &'a [(u8, u32)],
    pub reward: f32,
}

macro_rules! builder_setters {
    ($(($method:ident, $field:ident: $ty:ty)),* $(,)?; $(($omethod:ident, $ofield:ident: $oty:ty)),* $(,)?) => {
        $(#[inline] #[must_use] pub const fn $method(mut self, v: $ty) -> Self { self.$field = v; self })*
        $(#[inline] #[must_use] pub const fn $omethod(mut self, v: $oty) -> Self { self.$ofield = Some(v); self })*
    };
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
            probs: &[],
            refs: &[],
            reward: 0.0,
        }
    }

    builder_setters!(
        (flags, flags: u16),
        (tenant, tenant_id: u32),
        (stream, stream_id: u16),
        (schema_hash, schema_hash: u64),
        (features, features: &'a [f32]),
        (actions, actions: &'a [i32]),
        (hidden, hidden: &'a [f32]),
        (logits, logits: &'a [f32]),
        (cont_targets, cont_targets: &'a [f32]),
        (probs, probs: &'a [f32]),
        (refs, refs: &'a [(u8, u32)]),
        (reward, reward: f32);
        (decision_seq, decision_seq: u64),
        (group, group_id: u64),
    );

    #[inline]
    #[must_use]
    pub const fn emb_i8(mut self, scale: f32, q: &'a [i8]) -> Self {
        self.emb_i8 = Some((scale, q));
        self
    }

    /// Encode directly into `buf` (`0` allocations once warmed).
    #[inline]
    pub fn encode_into(&self, buf: &mut Vec<u8>) -> Result<(), TapeError> {
        let len16 = |n: usize| u16::try_from(n).map_err(|_| TapeError::LengthOverflow);
        let (nf, na, nh) = (
            len16(self.features.len())?,
            len16(self.actions.len())?,
            len16(self.hidden.len())?,
        );
        let (nl, nc, np) = (
            len16(self.logits.len())?,
            len16(self.cont_targets.len())?,
            len16(self.probs.len())?,
        );
        if self.refs.len() > MAX_REF_SLOTS {
            return Err(TapeError::LengthOverflow);
        }
        let emb_len = self.emb_i8.map(|(_, q)| len16(q.len())).transpose()?;
        let (has_schema, has_logits, has_cont, has_probs, has_refs) = (
            self.schema_hash != 0,
            !self.logits.is_empty(),
            !self.cont_targets.is_empty(),
            !self.probs.is_empty(),
            !self.refs.is_empty(),
        );
        let flags = [
            (has_schema, record_flags::HAS_SCHEMA_HASH),
            (emb_len.is_some(), record_flags::HAS_EMB_I8),
            (has_logits, record_flags::HAS_LOGITS),
            (self.decision_seq.is_some(), record_flags::HAS_DECISION_SEQ),
            (has_cont, record_flags::HAS_CONT_TARGETS),
            (self.group_id.is_some(), record_flags::HAS_GROUP),
            (has_probs, record_flags::HAS_PROBS),
            (has_refs, record_flags::HAS_REFS),
        ]
        .iter()
        .fold(
            self.flags,
            |f, &(on, bit)| if on { f | bit } else { f & !bit },
        );
        let f32_trailer = |v: &[f32]| if v.is_empty() { 0 } else { 2 + v.len() * 4 };
        let total = 4
            + TAPE_HEADER_BYTES
            + (self.features.len() + self.actions.len() + self.hidden.len()) * 4
            + usize::from(has_schema) * 8
            + emb_len.map_or(0, |l| 6 + usize::from(l))
            + f32_trailer(self.logits)
            + usize::from(self.decision_seq.is_some()) * 8
            + f32_trailer(self.cont_targets)
            + usize::from(self.group_id.is_some()) * 8
            + f32_trailer(self.probs)
            + if has_refs { 1 + self.refs.len() * 5 } else { 0 };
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
            for (dst, &b) in buf[pos..pos + q.len()].iter_mut().zip(q) {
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
            pos += 8;
        }
        if has_probs {
            buf[pos..pos + 2].copy_from_slice(&np.to_le_bytes());
            pos += 2;
            write_le(&mut buf[pos..], self.probs, f32::to_le_bytes);
            pos += self.probs.len() * 4;
        }
        if has_refs {
            buf[pos] = self.refs.len() as u8;
            pos += 1;
            for &(slot, tid) in self.refs {
                buf[pos] = slot;
                buf[pos + 1..pos + 5].copy_from_slice(&tid.to_le_bytes());
                pos += 5;
            }
        }
        Ok(())
    }
}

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
    probs_bytes: &'a [u8],
    refs_bytes: &'a [u8],
    feat_bytes: &'a [u8],
    act_bytes: &'a [u8],
}

impl<'a> TapeRecordRef<'a> {
    /// Validate and decode a zero-copy borrowed `WT02` record (`0` allocations).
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
        if bytes[0] != TAPE_ENVELOPE_VERSION {
            return Err(TapeError::UnsupportedVersion(bytes[0]));
        }
        let kind = RecordKind::from_u8(bytes[1]).ok_or(TapeError::InvalidKind(bytes[1]))?;
        let mut c = Cursor { bytes, at: 2 };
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
            let n = u16::from_le_bytes(c.arr()?);
            c.take(usize::from(n) * 4)?;
        }
        let decision_seq = has(record_flags::HAS_DECISION_SEQ)
            .then(|| c.arr().map(u64::from_le_bytes))
            .transpose()?;
        let cont_targets_bytes = if has(record_flags::HAS_CONT_TARGETS) {
            let n = u16::from_le_bytes(c.arr()?);
            c.take(usize::from(n) * 4)?
        } else {
            &bytes[0..0]
        };
        let group_id = has(record_flags::HAS_GROUP)
            .then(|| c.arr().map(u64::from_le_bytes))
            .transpose()?;
        let probs_bytes = if has(record_flags::HAS_PROBS) {
            let n = u16::from_le_bytes(c.arr()?);
            c.take(usize::from(n) * 4)?
        } else {
            &bytes[0..0]
        };
        let refs_bytes = if has(record_flags::HAS_REFS) {
            let n = usize::from(c.arr::<1>()?[0]);
            if n > MAX_REF_SLOTS {
                return Err(TapeError::LengthOverflow);
            }
            c.take(n * 5)?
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
            decision_seq,
            cont_targets_bytes,
            group_id,
            probs_bytes,
            refs_bytes,
            feat_bytes,
            act_bytes,
        })
    }

    #[inline]
    #[must_use]
    pub const fn decision_seq(&self) -> Option<u64> {
        self.decision_seq
    }
    #[inline]
    #[must_use]
    pub const fn group_id(&self) -> Option<u64> {
        self.group_id
    }
    #[inline]
    #[must_use]
    pub const fn is_global(&self) -> bool {
        (self.flags & record_flags::GLOBAL) != 0
    }
    #[inline]
    #[must_use]
    pub const fn num_cont_targets(&self) -> usize {
        self.cont_targets_bytes.len() / 4
    }
    #[inline]
    #[must_use]
    pub const fn num_probs(&self) -> usize {
        self.probs_bytes.len() / 4
    }
    #[inline]
    #[must_use]
    pub const fn num_refs(&self) -> usize {
        self.refs_bytes.len() / 5
    }
    #[inline]
    #[must_use]
    pub fn ref_at(&self, idx: usize) -> Option<(u8, u32)> {
        let off = idx.checked_mul(5)?;
        let chunk = self.refs_bytes.get(off..off + 5)?;
        let tid = u32::from_le_bytes(chunk[1..5].try_into().ok()?);
        Some((chunk[0], tid))
    }
    #[inline]
    pub fn copy_refs_into(&self, dst: &mut [(u8, u32); MAX_REF_SLOTS]) -> usize {
        let n = self.num_refs().min(MAX_REF_SLOTS);
        for (i, slot) in dst[..n].iter_mut().enumerate() {
            if let Some(pair) = self.ref_at(i) {
                *slot = pair;
            }
        }
        n
    }
    #[inline]
    pub fn refs(&self) -> impl Iterator<Item = (u8, u32)> + '_ {
        self.refs_bytes.as_chunks::<5>().0.iter().map(|c| {
            let tid = u32::from_le_bytes([c[1], c[2], c[3], c[4]]);
            (c[0], tid)
        })
    }
    #[inline]
    #[must_use]
    pub const fn schema_hash(&self) -> u64 {
        self.schema_hash
    }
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
    pub fn feature(&self, idx: usize) -> Option<f32> {
        let off = idx.checked_mul(4)?;
        Some(f32::from_le_bytes(
            self.feat_bytes.get(off..off + 4)?.try_into().ok()?,
        ))
    }

    #[inline]
    #[must_use]
    pub fn action(&self, idx: usize) -> Option<i32> {
        let off = idx.checked_mul(4)?;
        Some(i32::from_le_bytes(
            self.act_bytes.get(off..off + 4)?.try_into().ok()?,
        ))
    }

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

pub struct Wt02ShardWriter<W: Write> {
    writer: BufWriter<W>,
}

impl<W: Write> Wt02ShardWriter<W> {
    pub fn new(writer: W) -> io::Result<Self> {
        Self::with_header(writer, true)
    }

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

    #[inline]
    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }

    #[inline]
    pub fn write_raw_record(&mut self, wt02_bytes: &[u8]) -> io::Result<()> {
        let len = u32::try_from(wt02_bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "wt02 frame > u32::MAX"))?;
        self.writer.write_all(&len.to_le_bytes())?;
        self.writer.write_all(wt02_bytes)
    }

    pub fn finish(mut self) -> io::Result<W> {
        self.writer.flush()?;
        self.writer
            .into_inner()
            .map_err(io::IntoInnerError::into_error)
    }
}

#[derive(Debug, Clone)]
pub struct Wt02ShardReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Wt02ShardReader<'a> {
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
        self.pos = if r.is_ok() { c.at } else { self.data.len() };
        Some(r)
    }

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
                87, 84, 48, 50, 1, 0, 15, 202, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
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

    #[test]
    fn has_probs_and_has_refs_strict_monotonic_trailer_order_and_truncation() {
        let mut buf = Vec::new();
        let refs = [(0u8, 0u32), (1u8, 0x1234_5678u32), (3u8, u32::MAX)];
        TapeRecordBuilder::new(RecordKind::Decision, 777)
            .tenant(99)
            .stream(2)
            .schema_hash(0xbeef)
            .features(&[1.25, -0.5])
            .group(42)
            .probs(&[0.2, 0.8])
            .refs(&refs)
            .encode_into(&mut buf)
            .unwrap();
        let r = TapeRecordRef::decode(&buf).unwrap();
        assert_ne!(r.flags & record_flags::HAS_GROUP, 0);
        assert_ne!(r.flags & record_flags::HAS_PROBS, 0);
        assert_ne!(r.flags & record_flags::HAS_REFS, 0);
        assert_eq!(r.group_id(), Some(42));
        assert_eq!(r.num_probs(), 2);
        assert_eq!(r.num_refs(), 3);
        assert_eq!(r.ref_at(0), Some((0, 0)));
        assert_eq!(r.ref_at(1), Some((1, 0x1234_5678)));
        assert_eq!(r.ref_at(2), Some((3, u32::MAX)));
        assert_eq!(r.ref_at(3), None);
        let collected: Vec<(u8, u32)> = r.refs().collect();
        assert_eq!(collected, refs);
        let mut out = [(0u8, 0u32); MAX_REF_SLOTS];
        assert_eq!(r.copy_refs_into(&mut out), 3);
        assert_eq!(&out[..3], &refs);
        for cut in 0..buf.len() {
            assert_eq!(
                TapeRecordRef::decode(&buf[..cut]).err(),
                Some(TapeError::Truncated),
                "cut {cut}"
            );
        }
        // > MAX_REF_SLOTS rejected on encode.
        let too_many = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)];
        assert_eq!(
            TapeRecordBuilder::new(RecordKind::Event, 1)
                .refs(&too_many)
                .encode_into(&mut buf),
            Err(TapeError::LengthOverflow)
        );
        // Stray HAS_REFS / HAS_PROBS flags without payloads are stripped.
        TapeRecordBuilder::new(RecordKind::Event, 1)
            .flags(record_flags::HAS_PROBS | record_flags::HAS_REFS)
            .encode_into(&mut buf)
            .unwrap();
        let clean = TapeRecordRef::decode(&buf).unwrap();
        assert_eq!((clean.num_probs(), clean.num_refs()), (0, 0));
    }
}
