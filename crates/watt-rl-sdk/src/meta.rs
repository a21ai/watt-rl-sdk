//! Non-breaking 48-byte self-describing metadata footer (`WMD1`) for `.bin` and
//! `.wrl6` policy weights.
//!
//! Appended cleanly to the end of any raw PufferLib `.bin` or `.wrl6` binary:
//! - Existing files without a footer continue to load identically.
//! - Files with a `WMD1` footer self-describe `(obs_dim, hidden_size, num_layers,
//!   num_actions, sdk_major, sdk_minor, sdk_patch, val_score, git_sha_u64, dataset_hash_u64)`
//!   so `ChampionStore`, `/healthz`, and inference services never guess shapes from
//!   file byte sizes or require external sidecar JSON files.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::guard::FeatureCodec;
use crate::multihead::POLICY_V6_MAGIC;
use crate::policy::PolicyError;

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

    /// Stamp the trained recurrent loop depth (`1..=8`) into `flags` so `ManagedEngine` honors
    /// `loops > 1` automatically on hot-reload with zero train↔infer skew.
    #[inline]
    #[must_use]
    pub const fn with_loops(mut self, loops: u8) -> Self {
        let clamped = if loops < 1 {
            1
        } else if loops > 8 {
            8
        } else {
            loops
        };
        self.flags = (self.flags & !POLICY_FLAG_LOOPS_MASK) | (clamped as u16);
        self
    }
}

/// Idempotent helper that appends (or verifies) the 56-byte `WMD1` footer on raw
/// PufferLib `.bin` or `.wrl6` weights.
///
/// - If `bytes` has no `WMD1` footer, appends `meta` (auto-populating `(obs_dim,
///   hidden_size, num_layers)` from the `WRL6` header when left `0`) and returns `Ok(stamped)`.
/// - If `bytes` already has a `WMD1` footer:
///   - Refuses with [`PolicyError::InvalidShape`] if both carry non-zero `schema_hash`
///     (or non-zero `obs_dim`/`hidden_size`) that disagree.
///   - If the existing footer is missing fields that `meta` supplies (e.g. `schema_hash == 0`,
///     `dataset_hash_prefix == 0`, `git_sha_prefix == 0`, or `val_score == 0.0`), upgrades
///     the footer in-place; otherwise leaves `bytes` untouched and returns `Ok(existing)`.
pub fn stamp_wmd1_footer(
    bytes: &mut Vec<u8>,
    mut meta: PolicyMetadata,
) -> Result<PolicyMetadata, PolicyError> {
    if let Some((payload, existing)) = PolicyMetadata::strip_from(bytes) {
        if existing.schema_hash != 0
            && meta.schema_hash != 0
            && existing.schema_hash != meta.schema_hash
        {
            return Err(PolicyError::InvalidShape(format!(
                "WMD1 schema_hash mismatch: existing=0x{:016x}, expected=0x{:016x}",
                existing.schema_hash, meta.schema_hash
            )));
        }
        if existing.obs_dim != 0 && meta.obs_dim != 0 && existing.obs_dim != meta.obs_dim {
            return Err(PolicyError::InvalidShape(format!(
                "WMD1 obs_dim mismatch: existing={}, expected={}",
                existing.obs_dim, meta.obs_dim
            )));
        }
        if existing.hidden_size != 0
            && meta.hidden_size != 0
            && existing.hidden_size != meta.hidden_size
        {
            return Err(PolicyError::InvalidShape(format!(
                "WMD1 hidden_size mismatch: existing={}, expected={}",
                existing.hidden_size, meta.hidden_size
            )));
        }

        let mut merged = existing;
        let mut changed = false;
        if merged.obs_dim == 0 && meta.obs_dim != 0 {
            merged.obs_dim = meta.obs_dim;
            changed = true;
        }
        if merged.hidden_size == 0 && meta.hidden_size != 0 {
            merged.hidden_size = meta.hidden_size;
            changed = true;
        }
        if merged.num_layers == 0 && meta.num_layers != 0 {
            merged.num_layers = meta.num_layers;
            changed = true;
        }
        if merged.num_actions == 0 && meta.num_actions != 0 {
            merged.num_actions = meta.num_actions;
            changed = true;
        }
        if merged.schema_hash == 0 && meta.schema_hash != 0 {
            merged.schema_hash = meta.schema_hash;
            changed = true;
        }
        if merged.dataset_hash_prefix == 0 && meta.dataset_hash_prefix != 0 {
            merged.dataset_hash_prefix = meta.dataset_hash_prefix;
            changed = true;
        }
        if merged.git_sha_prefix == 0 && meta.git_sha_prefix != 0 {
            merged.git_sha_prefix = meta.git_sha_prefix;
            changed = true;
        }
        if merged.val_score == 0.0 && meta.val_score != 0.0 {
            merged.val_score = meta.val_score;
            changed = true;
        }
        if merged.trained_at_ms == 0 && meta.trained_at_ms != 0 {
            merged.trained_at_ms = meta.trained_at_ms;
            changed = true;
        }
        if changed {
            let payload_len = payload.len();
            bytes.truncate(payload_len);
            bytes.extend_from_slice(&merged.to_bytes());
        }
        return Ok(merged);
    }

    // Auto-populate shape fields from WRL6 header when omitted.
    if bytes.len() >= 28 && bytes[0..4] == POLICY_V6_MAGIC {
        let obs_dim = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let hidden = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let layers = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as u16;
        if meta.obs_dim == 0 {
            meta.obs_dim = obs_dim;
        }
        if meta.hidden_size == 0 {
            meta.hidden_size = hidden;
        }
        if meta.num_layers == 0 {
            meta.num_layers = layers;
        }
    }
    bytes.extend_from_slice(&meta.to_bytes());
    Ok(meta)
}

/// Zero-boilerplate `WMD1` footer stamper bound directly to a [`FeatureCodec`] `C`.
///
/// Auto-populates `sdk_major/minor/patch` from `env!("CARGO_PKG_VERSION")`, `schema_hash`
/// from `C::schema_hash()`, `obs_dim` from `C::OBS_DIM`, `val_score`, and `trained_at_ms`
/// from the current UTC wall clock, then delegates to [`stamp_wmd1_footer`].
pub fn stamp_wmd1_for_codec<C, I>(
    bytes: &mut Vec<u8>,
    val_score: f32,
) -> Result<PolicyMetadata, PolicyError>
where
    C: FeatureCodec<I>,
{
    let (sdk_major, sdk_minor, sdk_patch) = sdk_version_tuple();
    let trained_at_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64);
    let meta = PolicyMetadata {
        obs_dim: C::OBS_DIM as u32,
        sdk_major,
        sdk_minor,
        sdk_patch,
        val_score,
        schema_hash: C::schema_hash(),
        trained_at_ms,
        ..PolicyMetadata::default()
    };
    stamp_wmd1_footer(bytes, meta)
}

/// Same as [`stamp_wmd1_for_codec`], with explicit `(hidden_size, num_layers, num_actions)`
/// for raw PufferLib `.bin` checkpoints that have no self-describing `WRL6` header.
pub fn stamp_wmd1_for_codec_with_shape<C, I>(
    bytes: &mut Vec<u8>,
    hidden_size: u32,
    num_layers: u16,
    num_actions: u16,
    val_score: f32,
) -> Result<PolicyMetadata, PolicyError>
where
    C: FeatureCodec<I>,
{
    let (sdk_major, sdk_minor, sdk_patch) = sdk_version_tuple();
    let trained_at_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64);
    let meta = PolicyMetadata {
        obs_dim: C::OBS_DIM as u32,
        hidden_size,
        num_layers,
        num_actions,
        sdk_major,
        sdk_minor,
        sdk_patch,
        val_score,
        schema_hash: C::schema_hash(),
        trained_at_ms,
        ..PolicyMetadata::default()
    };
    stamp_wmd1_footer(bytes, meta)
}

/// Best-effort architecture label for a champion checkpoint, for ledger `arch` fields
/// (`v0.9.6`, `0` heap allocations).
///
/// Returns `"wrl7_multihead"`, `"wrl6_multihead"`, `"wst1"`, `"deltanet"`, `"mingru_bin"`
/// (raw PufferLib `.bin` with `WMD1` footer), or `"unknown"`.
#[must_use]
pub fn detect_arch_label(bytes: &[u8]) -> &'static str {
    let (payload, has_footer) = match PolicyMetadata::strip_from(bytes) {
        Some((p, _)) => (p, true),
        None => (bytes, false),
    };
    if payload.len() >= 8 && payload[0..4] == *b"WRL6" {
        let ver = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
        return if ver == 7 {
            "wrl7_multihead"
        } else {
            "wrl6_multihead"
        };
    }
    if payload.len() >= 4 && payload[0..4] == *b"WST1" {
        return "wst1";
    }
    if crate::deltanet::DeltaNetPolicy::looks_like_safetensors(payload) {
        return "deltanet";
    }
    if has_footer {
        "mingru_bin"
    } else {
        "unknown"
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

        // Idempotent stamp_wmd1_footer: fresh stamp, re-stamp no-op, and mismatch rejection
        let mut raw2 = vec![9u8, 8, 7, 6];
        let stamped1 = stamp_wmd1_footer(&mut raw2, meta).expect("first stamp");
        assert_eq!(stamped1, meta);
        let len_after_first = raw2.len();
        let stamped2 = stamp_wmd1_footer(&mut raw2, meta).expect("idempotent re-stamp");
        assert_eq!(stamped2, meta);
        assert_eq!(raw2.len(), len_after_first);

        let mut bad = meta;
        bad.schema_hash ^= 0xffff;
        assert!(stamp_wmd1_footer(&mut raw2, bad).is_err());
    }
}
