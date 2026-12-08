//! Zero-dependency Champion Registry Manifest (`r2://<project>/champion/manifest.json`).

use std::fmt::Write as _;

pub const CHAMPION_MANIFEST_KEY: &str = "champion/manifest.json";

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChampionManifest {
    pub generation: u64,
    pub sha256: String,
    pub schema_hash: u64,
    pub artifact_key: String,
    pub size_bytes: u64,
    pub lockbox_score: f64,
    pub source: String,
    pub published_at_ms: u64,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub notes: Option<String>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub model_name: Option<String>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub arch: Option<String>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub blob_key: Option<String>,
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
            source: "manual".into(),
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

    pub fn validate(&self) -> Result<(), String> {
        if self.generation == 0 {
            return Err("champion manifest generation must be >= 1".into());
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "champion manifest sha256 must be 64 hex chars, got `{}`",
                self.sha256
            ));
        }
        let bad_key =
            |k: &str| k.is_empty() || k.starts_with('/') || k.contains("..") || k.contains('\\');
        let (label, key) = match &self.blob_key {
            Some(b) => ("blob_key", b.as_str()),
            None => ("artifact_key", self.artifact_key.as_str()),
        };
        if bad_key(key) {
            return Err(format!("champion manifest has unsafe {label} `{key}`"));
        }
        Ok(())
    }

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

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(384);
        let push_s = |out: &mut String, k: &str, v: &str| {
            let _ = write!(out, ",\"{k}\":\"");
            watt_train_schema::json::push_esc(out, v);
            out.push('"');
        };
        let _ = write!(out, "{{\"generation\":{}", self.generation);
        push_s(&mut out, "sha256", &self.sha256);
        let _ = write!(out, ",\"schema_hash\":{}", self.schema_hash);
        push_s(&mut out, "artifact_key", &self.artifact_key);
        let score = if self.lockbox_score.is_finite() {
            self.lockbox_score
        } else {
            0.0
        };
        let _ = write!(
            out,
            ",\"size_bytes\":{},\"lockbox_score\":{score}",
            self.size_bytes
        );
        push_s(&mut out, "source", &self.source);
        let _ = write!(out, ",\"published_at_ms\":{}", self.published_at_ms);
        for (k, v) in [
            ("notes", &self.notes),
            ("model_name", &self.model_name),
            ("arch", &self.arch),
            ("blob_key", &self.blob_key),
            ("spec_version", &self.spec_version),
        ] {
            if let Some(v) = v {
                push_s(&mut out, k, v);
            }
        }
        out.push('}');
        out
    }

    /// Parse manifest JSON (unknown fields skipped, `null` optionals are `None`).
    ///
    /// # Errors
    /// Malformed JSON or a field of the wrong type.
    pub fn from_json(src: &str) -> Result<Self, String> {
        use watt_train_schema::json::{parse, Value};
        let Value::Obj(fields) = parse(src).map_err(|e| format!("ChampionManifest JSON: {e}"))?
        else {
            return Err("ChampionManifest JSON: expected an object".into());
        };
        let mut m = Self::default();
        for (k, v) in fields {
            let err = || format!("ChampionManifest JSON: invalid `{k}`");
            let num = || match &v {
                Value::Num(n) => Ok(n.as_str()),
                _ => Err(err()),
            };
            let opt_str = |v: Value| match v {
                Value::Null => Ok(None),
                Value::Str(s) => Ok(Some(s)),
                _ => Err(err()),
            };
            match k.as_str() {
                "generation" => m.generation = num()?.parse().map_err(|_| err())?,
                "schema_hash" => m.schema_hash = num()?.parse().map_err(|_| err())?,
                "size_bytes" => m.size_bytes = num()?.parse().map_err(|_| err())?,
                "published_at_ms" => m.published_at_ms = num()?.parse().map_err(|_| err())?,
                "lockbox_score" => m.lockbox_score = num()?.parse().map_err(|_| err())?,
                "sha256" => m.sha256 = opt_str(v)?.ok_or_else(err)?,
                "artifact_key" => m.artifact_key = opt_str(v)?.ok_or_else(err)?,
                "source" => m.source = opt_str(v)?.ok_or_else(err)?,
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
            artifact_key: format!("champion/gen-7-{}.safetensors", &sha[..8]),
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
        assert_eq!(manifest.artifact_key, "champion/gen-7-a1b2c3d4.safetensors");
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
