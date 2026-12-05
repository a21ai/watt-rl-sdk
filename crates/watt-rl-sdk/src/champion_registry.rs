//! Zero-Dependency Champion Registry Manifest (`v0.8.4`, `#![forbid(unsafe_code)]`).
//!
//! Shared schema for the keyless R2 Champion Registry (`r2://<project>/champion/manifest.json`)
//! so ANY training producer (local Mac research, `[Autopilot]`, `Protein` `SweepRunner`, or
//! `OpenEvolve` anywhere) can publish a lockbox-verified champion and ANY prod runtime (local
//! macOS or k8s container) can verify `sha256` + size and hot-reload atomically
//! with zero code changes, zero CI rebuilds, and zero pod restarts.

use std::fmt::Write as _;

/// Canonical object key under `r2://<project>/` for the active champion manifest.
pub const CHAMPION_MANIFEST_KEY: &str = "champion/manifest.json";

/// Build the canonical content-addressed R2 object key for a champion checkpoint:
/// `champion/gen-<generation>-<sha8>.wrl6`.
#[must_use]
pub fn champion_artifact_key(generation: u64, sha256: &str) -> String {
    champion_artifact_key_with_ext(generation, sha256, "wrl6")
}

/// Build a content-addressed R2 object key with a custom extension (e.g. `"wrl6"`,
/// `"safetensors"`, `"bin"`): `champion/gen-<generation>-<sha8>.<ext>`.
#[must_use]
pub fn champion_artifact_key_with_ext(generation: u64, sha256: &str, ext: &str) -> String {
    let sha8: String = sha256
        .chars()
        .filter(char::is_ascii_hexdigit)
        .take(8)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let suffix = if sha8.is_empty() { "00000000" } else { &sha8 };
    let clean_ext: String = ext
        .trim()
        .trim_start_matches('.')
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let ext_final = if clean_ext.is_empty() {
        "wrl6"
    } else {
        &clean_ext
    };
    format!("champion/gen-{generation}-{suffix}.{ext_final}")
}

/// Canonical manifest published at `r2://<project>/champion/manifest.json`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChampionManifest {
    /// Monotonically increasing champion generation (`>= 1`).
    pub generation: u64,
    /// Lowercase 64-character hex SHA-256 of the exact checkpoint bytes stored at `artifact_key`.
    pub sha256: String,
    /// The tape schema hash the champion trained on (written by the publisher; informational,
    /// the SDK does not check it).
    pub schema_hash: u64,
    /// Relative object key under `r2://<project>/`, e.g. `"champion/gen-12-a1b2c3d4.wrl6"`.
    pub artifact_key: String,
    /// Exact byte length of the checkpoint at `artifact_key`.
    pub size_bytes: u64,
    /// Lockbox evaluation score that won promotion.
    pub lockbox_score: f64,
    /// Producer identifier: e.g. `"autopilot"`, `"protein-sweep"`, `"openevolve"`, `"manual"`.
    pub source: String,
    /// Unix timestamp in milliseconds when this champion was published.
    pub published_at_ms: u64,
    /// Optional human/agent notes (e.g. sweep trial ID, git SHA, lockbox breakdown).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub notes: Option<String>,
    /// Generic project model name (e.g. `"Glassy"`, `v0.9.6`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub model_name: Option<String>,
    /// Architecture metadata (e.g. `"deltanet"`, `v0.9.6`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub arch: Option<String>,
    /// Absolute key of the checkpoint in the fleet bucket (`blobs/sha256/<sha256>`, written
    /// once by the training job). When set it wins over `artifact_key`: Watt publishes the
    /// manifest without copying the bytes (storage rule).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub blob_key: Option<String>,
    /// `version_id` of the spec the champion trained on (its promoted ledger row's
    /// `spec_version`): the champion's input layout is that spec's `input_schema()`
    /// (docs/INPUT_LAYOUT.md). A loader fetches the spec by it
    /// (`GET /v1/projects/{p}/spec?version=..`) and builds `Mind::new(serving, &it, ..)`.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub spec_version: Option<String>,
}

impl Default for ChampionManifest {
    fn default() -> Self {
        Self {
            generation: 0,
            sha256: String::new(),
            schema_hash: 0,
            artifact_key: String::new(),
            size_bytes: 0,
            lockbox_score: 0.0,
            source: "manual".to_string(),
            published_at_ms: 0,
            notes: None,
            model_name: None,
            arch: None,
            blob_key: None,
            spec_version: None,
        }
    }
}

impl ChampionManifest {
    /// The installed checkpoint as an [`crate::wire::ArtifactRef`] (kind `model`) for
    /// `ChampionInstalled.artifact`, pointing at `artifact_key` in the project's `bucket`
    /// (no re-upload).
    #[must_use]
    pub fn artifact_ref(&self, bucket: Option<&str>) -> crate::wire::ArtifactRef {
        crate::wire::ArtifactRef {
            bucket: bucket.map(str::to_string),
            key: self
                .blob_key
                .clone()
                .unwrap_or_else(|| self.artifact_key.clone()),
            sha256: self.sha256.clone(),
            bytes: self.size_bytes,
            kind: crate::wire::ArtifactKind::Model,
        }
    }

    /// Validate that `self` has a sane generation, non-empty SHA-256, and safe relative
    /// `artifact_key` (rejecting path traversal or leading slashes).
    pub fn validate(&self) -> Result<(), String> {
        if self.generation == 0 {
            return Err("champion manifest generation must be >= 1".to_string());
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "champion manifest sha256 must be 64 hex chars, got `{}`",
                self.sha256
            ));
        }
        let unsafe_key = |k: &str| k.starts_with('/') || k.contains("..") || k.contains('\\');
        if let Some(b) = &self.blob_key {
            if b.is_empty() || unsafe_key(b) {
                return Err(format!("champion manifest has unsafe blob_key `{b}`"));
            }
            return Ok(());
        }
        if self.artifact_key.is_empty()
            || self.artifact_key.starts_with('/')
            || self.artifact_key.contains("..")
            || self.artifact_key.contains('\\')
        {
            return Err(format!(
                "champion manifest has unsafe artifact_key `{}`",
                self.artifact_key
            ));
        }
        Ok(())
    }

    /// Verify `bytes` against `self.size_bytes`.
    pub fn verify_size(&self, bytes: &[u8]) -> Result<(), String> {
        if self.size_bytes > 0 && bytes.len() as u64 != self.size_bytes {
            return Err(format!(
                "champion size mismatch: manifest expects {} bytes, got {} bytes",
                self.size_bytes,
                bytes.len()
            ));
        }
        Ok(())
    }

    /// Zero-dependency JSON serialization.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(384);
        let _ = write!(out, "{{\"generation\":{},\"sha256\":\"", self.generation);
        watt_train_schema::json::push_esc(&mut out, &self.sha256);
        let _ = write!(
            out,
            "\",\"schema_hash\":{},\"artifact_key\":\"",
            self.schema_hash
        );
        watt_train_schema::json::push_esc(&mut out, &self.artifact_key);
        let _ = write!(
            out,
            "\",\"size_bytes\":{},\"lockbox_score\":",
            self.size_bytes
        );
        if self.lockbox_score.is_finite() {
            let _ = write!(out, "{}", self.lockbox_score);
        } else {
            out.push_str("0.0");
        }
        out.push_str(",\"source\":\"");
        watt_train_schema::json::push_esc(&mut out, &self.source);
        let _ = write!(out, "\",\"published_at_ms\":{}", self.published_at_ms);
        if let Some(ref notes) = self.notes {
            out.push_str(",\"notes\":\"");
            watt_train_schema::json::push_esc(&mut out, notes);
            out.push('"');
        }
        for (k, v) in [("model_name", &self.model_name), ("arch", &self.arch)] {
            if let Some(v) = v {
                let _ = write!(out, ",\"{k}\":\"");
                watt_train_schema::json::push_esc(&mut out, v);
                out.push('"');
            }
        }
        for (k, v) in [
            ("blob_key", &self.blob_key),
            ("spec_version", &self.spec_version),
        ] {
            if let Some(v) = v {
                let _ = write!(out, ",\"{k}\":\"");
                watt_train_schema::json::push_esc(&mut out, v);
                out.push('"');
            }
        }
        out.push('}');
        out
    }

    /// Parse with the shared strict JSON reader (forward-compatible: unknown fields are
    /// skipped, `null` optionals are `None`).
    ///
    /// # Errors
    /// Malformed JSON or a field of the wrong type.
    pub fn from_json(src: &str) -> Result<Self, String> {
        use watt_train_schema::json::{parse, Value};
        let err = |k: &str| format!("ChampionManifest JSON: invalid `{k}`");
        let Value::Obj(fields) = parse(src).map_err(|e| format!("ChampionManifest JSON: {e}"))?
        else {
            return Err("ChampionManifest JSON: expected an object".into());
        };
        let mut m = Self::default();
        for (k, v) in fields {
            let num = |v: &Value| match v {
                Value::Num(n) => Ok(n.clone()),
                _ => Err(err(&k)),
            };
            let opt_str = |v: Value| match v {
                Value::Null => Ok(None),
                Value::Str(s) => Ok(Some(s)),
                _ => Err(err(&k)),
            };
            match k.as_str() {
                "generation" => m.generation = num(&v)?.parse().map_err(|_| err(&k))?,
                "schema_hash" => m.schema_hash = num(&v)?.parse().map_err(|_| err(&k))?,
                "size_bytes" => m.size_bytes = num(&v)?.parse().map_err(|_| err(&k))?,
                "published_at_ms" => m.published_at_ms = num(&v)?.parse().map_err(|_| err(&k))?,
                "lockbox_score" => m.lockbox_score = num(&v)?.parse().map_err(|_| err(&k))?,
                "sha256" | "artifact_key" | "source" => {
                    let s = opt_str(v)?.ok_or_else(|| err(&k))?;
                    match k.as_str() {
                        "sha256" => m.sha256 = s,
                        "artifact_key" => m.artifact_key = s,
                        _ => m.source = s,
                    }
                }
                "blob_key" => m.blob_key = opt_str(v)?,
                "spec_version" => m.spec_version = opt_str(v)?,
                "notes" => m.notes = opt_str(v)?,
                "model_name" => m.model_name = opt_str(v)?,
                "arch" => m.arch = opt_str(v)?,
                _ => {}
            }
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn champion_manifest_zero_dep_json_roundtrip_and_size_check() {
        let sha = "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0";
        let manifest = ChampionManifest {
            generation: 7,
            sha256: sha.to_string(),
            schema_hash: 0xDEAD_BEEF_CAFE_BABE,
            artifact_key: champion_artifact_key(7, sha),
            size_bytes: 4,
            lockbox_score: 0.8425,
            source: "openevolve".to_string(),
            published_at_ms: 1_760_000_000_000,
            notes: Some("gen-7 beat incumbent by +4.2%".to_string()),
            model_name: Some("Taco Brain".to_string()),
            arch: Some("mingru".to_string()),
            blob_key: None,
            spec_version: Some("00ab12cd34ef5678".to_string()),
        };
        assert_eq!(manifest.artifact_key, "champion/gen-7-a1b2c3d4.wrl6");
        manifest.validate().unwrap();
        let json = manifest.to_json();
        assert_eq!(ChampionManifest::from_json(&json).unwrap(), manifest);
        // A manifest written with the dropped `loops` key still parses (unknown keys skipped).
        let old = json.replacen('{', "{\"loops\":2,", 1);
        assert_eq!(ChampionManifest::from_json(&old).unwrap(), manifest);
        manifest.verify_size(&[1, 2, 3, 4]).unwrap();
        assert!(manifest.verify_size(&[1, 2, 3]).is_err());
    }
}

#[cfg(test)]
mod blob_key_tests {
    use super::*;

    #[test]
    fn a_blob_key_manifest_roundtrips_and_validates_without_artifact_key() {
        let m = ChampionManifest {
            generation: 3,
            sha256: "a".repeat(64),
            blob_key: Some(format!("blobs/sha256/{}", "a".repeat(64))),
            ..Default::default()
        };
        m.validate().unwrap();
        let back = ChampionManifest::from_json(&m.to_json()).unwrap();
        assert_eq!(back.blob_key, m.blob_key);
        assert_eq!(
            back.artifact_ref(None).key,
            format!("blobs/sha256/{}", "a".repeat(64))
        );
        let bad = ChampionManifest {
            blob_key: Some("../x".into()),
            ..m
        };
        assert!(bad.validate().is_err());
    }
}
