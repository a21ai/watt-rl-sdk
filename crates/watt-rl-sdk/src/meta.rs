//! Non-breaking 48-byte self-describing metadata footer (`WMD1`) for `.bin` and
//! `.wrl6` policy weights.
//!
//! Appended cleanly to the end of any raw PufferLib `.bin` or `.wrl6` binary:
//! - Existing files without a footer continue to load identically.
//! - Files with a `WMD1` footer self-describe `(obs_dim, hidden_size, num_layers,
//!   num_actions, sdk_major, sdk_minor, sdk_patch, val_score, git_sha_u64, dataset_hash_u64)`
//!   so `ChampionStore`, `/healthz`, and inference services never guess shapes from
//!   file byte sizes or require external sidecar JSON files.

/// Parse `CARGO_PKG_VERSION` (`"major.minor.patch"`) at compile time so `WMD1` footers and
/// telemetry snapshots never carry stale hardcoded version literals.
#[must_use]
pub fn sdk_version_tuple() -> (u16, u16, u16) {
    let mut parts = env!("CARGO_PKG_VERSION").split('.');
    let maj = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let min = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let pat = parts
        .next()
        .and_then(|s| s.split('-').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    (maj, min, pat)
}

/// 4-byte trailing magic identifying a self-describing `WMD1` policy metadata footer.
pub const POLICY_FOOTER_MAGIC: [u8; 4] = *b"WMD1";
/// Fixed size of the `WMD1` trailing footer in bytes (includes `schema_hash: u64`).
pub const POLICY_FOOTER_BYTES: usize = 56;
/// Bitmask in [`PolicyMetadata::flags`] encoding the trained recurrent loop depth (`0` = default 1, `1..=8`).
pub const POLICY_FLAG_LOOPS_MASK: u16 = 0x000F;

/// Self-describing metadata stored in a trailing `WMD1` footer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyMetadata {
    pub obs_dim: u32,
    pub hidden_size: u32,
    pub num_layers: u16,
    pub num_actions: u16,
    pub sdk_major: u16,
    pub sdk_minor: u16,
    pub sdk_patch: u16,
    pub flags: u16,
    pub val_score: f32,
    pub git_sha_prefix: u64,
    pub dataset_hash_prefix: u64,
    /// Deterministic `FeatureCodec::schema_hash()` (`0` = unchecked/legacy).
    pub schema_hash: u64,
    pub trained_at_ms: i64,
}

impl Default for PolicyMetadata {
    fn default() -> Self {
        let (sdk_major, sdk_minor, sdk_patch) = sdk_version_tuple();
        Self {
            obs_dim: 0,
            hidden_size: 0,
            num_layers: 0,
            num_actions: 0,
            sdk_major,
            sdk_minor,
            sdk_patch,
            flags: 0,
            val_score: 0.0,
            git_sha_prefix: 0,
            dataset_hash_prefix: 0,
            schema_hash: 0,
            trained_at_ms: 0,
        }
    }
}

impl PolicyMetadata {
    /// Encode into 56 little-endian bytes ending with `WMD1`.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; POLICY_FOOTER_BYTES] {
        let mut out = [0u8; POLICY_FOOTER_BYTES];
        out[0..4].copy_from_slice(&self.obs_dim.to_le_bytes());
        out[4..8].copy_from_slice(&self.hidden_size.to_le_bytes());
        out[8..10].copy_from_slice(&self.num_layers.to_le_bytes());
        out[10..12].copy_from_slice(&self.num_actions.to_le_bytes());
        out[12..14].copy_from_slice(&self.sdk_major.to_le_bytes());
        out[14..16].copy_from_slice(&self.sdk_minor.to_le_bytes());
        out[16..18].copy_from_slice(&self.sdk_patch.to_le_bytes());
        out[18..20].copy_from_slice(&self.flags.to_le_bytes());
        out[20..24].copy_from_slice(&self.val_score.to_le_bytes());
        out[24..32].copy_from_slice(&self.git_sha_prefix.to_le_bytes());
        out[32..40].copy_from_slice(&self.dataset_hash_prefix.to_le_bytes());
        out[40..48].copy_from_slice(&self.schema_hash.to_le_bytes());
        out[48..52].copy_from_slice(&(self.trained_at_ms as u32).to_le_bytes());
        out[52..56].copy_from_slice(&POLICY_FOOTER_MAGIC);
        out
    }

    /// Parse a trailing `WMD1` footer from `bytes`, returning `(payload_without_footer, meta)`.
    /// Returns `None` if `bytes` does not carry a `WMD1` footer (plain legacy `.bin`/`.wrl6`).
    #[must_use]
    pub fn strip_from(bytes: &[u8]) -> Option<(&[u8], Self)> {
        if bytes.len() < POLICY_FOOTER_BYTES {
            return None;
        }
        let split = bytes.len() - POLICY_FOOTER_BYTES;
        let f = &bytes[split..];
        if f[52..56] != POLICY_FOOTER_MAGIC {
            return None;
        }
        let meta = Self {
            obs_dim: u32::from_le_bytes([f[0], f[1], f[2], f[3]]),
            hidden_size: u32::from_le_bytes([f[4], f[5], f[6], f[7]]),
            num_layers: u16::from_le_bytes([f[8], f[9]]),
            num_actions: u16::from_le_bytes([f[10], f[11]]),
            sdk_major: u16::from_le_bytes([f[12], f[13]]),
            sdk_minor: u16::from_le_bytes([f[14], f[15]]),
            sdk_patch: u16::from_le_bytes([f[16], f[17]]),
            flags: u16::from_le_bytes([f[18], f[19]]),
            val_score: f32::from_le_bytes([f[20], f[21], f[22], f[23]]),
            git_sha_prefix: u64::from_le_bytes([
                f[24], f[25], f[26], f[27], f[28], f[29], f[30], f[31],
            ]),
            dataset_hash_prefix: u64::from_le_bytes([
                f[32], f[33], f[34], f[35], f[36], f[37], f[38], f[39],
            ]),
            schema_hash: u64::from_le_bytes([
                f[40], f[41], f[42], f[43], f[44], f[45], f[46], f[47],
            ]),
            trained_at_ms: i64::from(u32::from_le_bytes([f[48], f[49], f[50], f[51]])),
        };
        Some((&bytes[..split], meta))
    }

    /// Append this `WMD1` footer to `buf` (replacing any existing `WMD1` footer).
    pub fn append_to(&self, buf: &mut Vec<u8>) {
        if let Some((payload, _)) = Self::strip_from(buf) {
            let len = payload.len();
            buf.truncate(len);
        }
        buf.extend_from_slice(&self.to_bytes());
    }
}

/// Split a `WRL6` payload (footer already stripped) into `(payload, input schema JSON)` at its
/// [`watt_train_schema::export::INPUT_SCHEMA_TRAILER`] (`None`: no trailer).
#[must_use]
pub fn split_input_trailer(payload: &[u8]) -> (&[u8], Option<&[u8]>) {
    use watt_train_schema::export::INPUT_SCHEMA_TRAILER as MAGIC;
    let n = payload.len();
    if n < 8 || payload[n - 4..] != MAGIC {
        return (payload, None);
    }
    let len = u32::from_le_bytes([
        payload[n - 8],
        payload[n - 7],
        payload[n - 6],
        payload[n - 5],
    ]);
    let Some(start) = (n - 8).checked_sub(len as usize) else {
        return (payload, None);
    };
    (&payload[..start], Some(&payload[start..n - 8]))
}

/// Add (or replace) the input schema trailer of a `WRL6` checkpoint `buf` (its `WMD1` footer,
/// when present, stays last).
pub fn append_input_trailer(buf: &mut Vec<u8>, schema: &watt_train_schema::input::InputSchema) {
    let footer = PolicyMetadata::strip_from(buf).map(|(p, m)| (p.len(), m));
    if let Some((len, _)) = footer {
        buf.truncate(len);
    }
    let keep = split_input_trailer(buf).0.len();
    buf.truncate(keep);
    let json = schema.to_json();
    buf.extend_from_slice(json.as_bytes());
    buf.extend_from_slice(&u32::try_from(json.len()).unwrap_or(u32::MAX).to_le_bytes());
    buf.extend_from_slice(&watt_train_schema::export::INPUT_SCHEMA_TRAILER);
    if let Some((_, m)) = footer {
        m.append_to(buf);
    }
}

/// The input schema a checkpoint carries ([`watt_train_schema::export::INPUT_SCHEMA`]:
/// safetensors metadata, or a `WRL6` trailer), validated; `None` for one written before.
///
/// # Errors
/// A malformed or invalid embedded schema, or an unreadable safetensors header.
pub fn checkpoint_input_schema(
    bytes: &[u8],
) -> Result<Option<watt_train_schema::input::InputSchema>, crate::policy::PolicyError> {
    use crate::policy::PolicyError;
    use watt_train_schema::input::InputSchema;
    let payload = PolicyMetadata::strip_from(bytes).map_or(bytes, |(p, _)| p);
    let bad = |e: String| PolicyError::InvalidShape(format!("checkpoint input_schema: {e}"));
    let json: Option<String> = if payload.starts_with(&crate::multihead::POLICY_V6_MAGIC) {
        match split_input_trailer(payload).1 {
            None => None,
            Some(b) => Some(String::from_utf8(b.to_vec()).map_err(|e| bad(e.to_string()))?),
        }
    } else {
        let (h, _) = crate::deltanet::split_safetensors(payload)?;
        h.meta.get(watt_train_schema::export::INPUT_SCHEMA).cloned()
    };
    let Some(json) = json else { return Ok(None) };
    let s = InputSchema::from_json(&json).map_err(|e| bad(e.to_string()))?;
    s.validate().map_err(bad)?;
    Ok(Some(s))
}

impl PolicyMetadata {
    /// Trained recurrent loop depth encoded in `flags` (`1..=8`, returning `1` when unset/legacy).
    #[inline]
    #[must_use]
    pub const fn loops(&self) -> u8 {
        let raw = (self.flags & POLICY_FLAG_LOOPS_MASK) as u8;
        if raw == 0 {
            1
        } else if raw > 8 {
            8
        } else {
            raw
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footer_round_trips_and_strips_cleanly() {
        let mut raw = vec![1u8, 2, 3, 4, 5, 6];
        assert!(PolicyMetadata::strip_from(&raw).is_none());
        let meta = PolicyMetadata {
            obs_dim: 172,
            hidden_size: 384,
            num_layers: 2,
            num_actions: 8,
            sdk_major: 0,
            sdk_minor: 7,
            sdk_patch: 0,
            flags: 0,
            val_score: 0.775,
            git_sha_prefix: 0x200e_4436_fbda_0000,
            dataset_hash_prefix: 0xdead_beef_cafe_babe,
            schema_hash: 0x1234_5678_9abc_def0,
            trained_at_ms: 1_796_136_000,
        };
        meta.append_to(&mut raw);
        let (payload, decoded) = PolicyMetadata::strip_from(&raw).expect("footer present");
        assert_eq!(payload, &[1u8, 2, 3, 4, 5, 6]);
        assert_eq!(decoded, meta);
    }
}
