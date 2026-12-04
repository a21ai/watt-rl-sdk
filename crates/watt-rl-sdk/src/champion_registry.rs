//! Zero-Dependency Champion Registry Manifest (`v0.8.4`, `#![forbid(unsafe_code)]`).
//!
//! Shared schema for the keyless R2 Champion Registry (`r2://<project>/champion/manifest.json`)
//! so ANY training producer (local Mac research, `[Autopilot]`, `Protein` `SweepRunner`, or
//! `OpenEvolve` anywhere) can publish a lockbox-verified champion and ANY prod runtime (local
//! macOS or k8s container) can verify `sha256` + `WMD1` `schema_hash` and hot-reload atomically
//! with zero code changes, zero CI rebuilds, and zero pod restarts.

use std::fmt::Write as _;

use crate::introspect::{FeatureMeta, HeadMeta, ModelCard};
use crate::meta::PolicyMetadata;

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
    /// Expected `WMD1` `PolicyMetadata::schema_hash` (`0` = unchecked/legacy).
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
    /// Optional self-describing [`ModelCard`] for universal UI/introspection rendering.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub model_card: Option<ModelCard>,
    /// Optional human/agent notes (e.g. sweep trial ID, git SHA, lockbox breakdown).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub notes: Option<String>,
    /// Generic project model name (e.g. `"Roswell"`, `v0.9.6`).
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
    /// Typed runtime config: looped recurrent depth the champion was trained with (`v0.9.6`,
    /// replaces `loops=2` in free-form `notes`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub loops: Option<u8>,
    /// Serving decision-gate thresholds that ship with this champion (`v0.9.6`).
    #[cfg_attr(feature = "serde", serde(skip))]
    pub gates: crate::fleet::DecisionGates,
    /// Absolute key of the checkpoint in the fleet bucket (`blobs/sha256/<sha256>`, written
    /// once by the training job). When set it wins over `artifact_key`: Watt publishes the
    /// manifest without copying the bytes (storage rule).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub blob_key: Option<String>,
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
            model_card: None,
            notes: None,
            model_name: None,
            arch: None,
            loops: None,
            gates: crate::fleet::DecisionGates::default(),
            blob_key: None,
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

    /// Verify `wrl6_bytes` against `self.size_bytes`, `self.schema_hash`, and an optional
    /// runtime `expected_schema_hash` using the trailing `WMD1` [`PolicyMetadata`] footer.
    ///
    /// Returns the parsed [`PolicyMetadata`] if a `WMD1` footer was present.
    pub fn verify_wmd1_schema(
        &self,
        wrl6_bytes: &[u8],
        expected_schema_hash: Option<u64>,
    ) -> Result<Option<PolicyMetadata>, String> {
        if self.size_bytes > 0 && wrl6_bytes.len() as u64 != self.size_bytes {
            return Err(format!(
                "champion size mismatch: manifest expects {} bytes, got {} bytes",
                self.size_bytes,
                wrl6_bytes.len()
            ));
        }
        let runtime_expected = expected_schema_hash.unwrap_or(0);
        if runtime_expected != 0 && self.schema_hash != 0 && self.schema_hash != runtime_expected {
            return Err(format!(
                "champion manifest schema_hash mismatch: manifest=0x{:016x}, runtime=0x{:016x}",
                self.schema_hash, runtime_expected
            ));
        }
        let parsed = PolicyMetadata::strip_from(wrl6_bytes).map(|(_, m)| m);
        let required_hash = if runtime_expected != 0 {
            runtime_expected
        } else {
            self.schema_hash
        };
        if required_hash != 0 {
            let Some(meta) = parsed else {
                return Err(format!(
                    "champion checkpoint missing WMD1 footer required to verify schema_hash 0x{required_hash:016x}"
                ));
            };
            if meta.schema_hash != required_hash {
                return Err(format!(
                    "champion WMD1 schema_hash mismatch: checkpoint=0x{:016x}, expected=0x{required_hash:016x}",
                    meta.schema_hash
                ));
            }
        }
        Ok(parsed)
    }

    /// Zero-dependency JSON serialization.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(384);
        let _ = write!(out, "{{\"generation\":{},\"sha256\":\"", self.generation);
        push_json_esc(&mut out, &self.sha256);
        let _ = write!(
            out,
            "\",\"schema_hash\":{},\"artifact_key\":\"",
            self.schema_hash
        );
        push_json_esc(&mut out, &self.artifact_key);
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
        push_json_esc(&mut out, &self.source);
        let _ = write!(out, "\",\"published_at_ms\":{}", self.published_at_ms);
        if let Some(ref card) = self.model_card {
            out.push_str(",\"model_card\":");
            card.push_json(&mut out);
        }
        if let Some(ref notes) = self.notes {
            out.push_str(",\"notes\":\"");
            push_json_esc(&mut out, notes);
            out.push('"');
        }
        for (k, v) in [("model_name", &self.model_name), ("arch", &self.arch)] {
            if let Some(v) = v {
                let _ = write!(out, ",\"{k}\":\"");
                push_json_esc(&mut out, v);
                out.push('"');
            }
        }
        if let Some(l) = self.loops {
            let _ = write!(out, ",\"loops\":{l}");
        }
        if let Some(b) = &self.blob_key {
            out.push_str(",\"blob_key\":\"");
            push_json_esc(&mut out, b);
            out.push('"');
        }
        if !self.gates.is_empty() {
            out.push_str(",\"gates\":");
            out.push_str(&self.gates.to_json_object());
        }
        out.push('}');
        out
    }

    /// Zero-dependency JSON deserialization (forward-compatible: unknown fields are skipped).
    pub fn from_json(src: &str) -> Result<Self, String> {
        let mut p = JsonParser::new(src);
        let mut m = Self::default();
        p.expect(b'{')?;
        if p.peek() == Some(b'}') {
            p.pos += 1;
            if p.peek().is_some() {
                return Err(p.err("trailing characters after ChampionManifest"));
            }
            return Ok(m);
        }
        loop {
            let key = p.parse_string()?;
            p.expect(b':')?;
            match key.as_str() {
                "generation" => m.generation = p.parse_u64()?,
                "sha256" => m.sha256 = p.parse_string()?,
                "schema_hash" => m.schema_hash = p.parse_u64()?,
                "artifact_key" => m.artifact_key = p.parse_string()?,
                "blob_key" => {
                    m.blob_key = if p.consume_null() {
                        None
                    } else {
                        Some(p.parse_string()?)
                    };
                }
                "size_bytes" => m.size_bytes = p.parse_u64()?,
                "lockbox_score" => m.lockbox_score = p.parse_f64()?,
                "source" => m.source = p.parse_string()?,
                "published_at_ms" => m.published_at_ms = p.parse_u64()?,
                "model_card" => {
                    if p.consume_null() {
                        m.model_card = None;
                    } else {
                        m.model_card = Some(p.parse_model_card()?);
                    }
                }
                "model_name" => {
                    m.model_name = if p.consume_null() {
                        None
                    } else {
                        Some(p.parse_string()?)
                    };
                }
                "arch" => {
                    m.arch = if p.consume_null() {
                        None
                    } else {
                        Some(p.parse_string()?)
                    };
                }
                "loops" => {
                    m.loops = if p.consume_null() {
                        None
                    } else {
                        Some(u8::try_from(p.parse_u64()?).unwrap_or(u8::MAX))
                    };
                }
                "gates" => {
                    p.expect(b'{')?;
                    if p.peek() == Some(b'}') {
                        p.pos += 1;
                    } else {
                        loop {
                            let k = p.parse_string()?;
                            p.expect(b':')?;
                            let v = p.parse_f64()?;
                            m.gates = std::mem::take(&mut m.gates).with(k, v);
                            match p.peek() {
                                Some(b',') => p.pos += 1,
                                Some(b'}') => {
                                    p.pos += 1;
                                    break;
                                }
                                _ => return Err(p.err("expected ',' or '}' in gates")),
                            }
                        }
                    }
                }
                "notes" => {
                    if p.consume_null() {
                        m.notes = None;
                    } else {
                        m.notes = Some(p.parse_string()?);
                    }
                }
                _ => p.skip_value()?,
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => return Err(p.err("expected ',' or '}' in ChampionManifest")),
            }
        }
        if p.peek().is_some() {
            return Err(p.err("trailing characters after ChampionManifest"));
        }
        Ok(m)
    }
}

fn push_json_esc(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> String {
        format!(
            "ChampionManifest JSON: {} (at byte {})",
            msg.into(),
            self.pos
        )
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        self.skip_ws();
        match self.src.get(self.pos) {
            Some(&b) if b == byte => {
                self.pos += 1;
                Ok(())
            }
            Some(&b) => Err(self.err(format!(
                "expected '{}', found '{}'",
                byte as char, b as char
            ))),
            None => Err(self.err(format!("unexpected EOF expecting '{}'", byte as char))),
        }
    }

    fn consume_null(&mut self) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"null") {
            self.pos += 4;
            true
        } else {
            false
        }
    }

    fn parse_bool(&mut self) -> Result<bool, String> {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.src[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(self.err("expected boolean"))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.src.len() {
                        return Err(self.err("unterminated escape sequence"));
                    }
                    let esc = self.src[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.src.len() {
                                return Err(self.err("incomplete \\u escape"));
                            }
                            let hex = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
                                .map_err(|_| self.err("invalid UTF-8 in \\u escape"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| self.err("invalid hex in \\u escape"))?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(self.err(format!("invalid escape '\\{}'", other as char)));
                        }
                    }
                }
                _ => {
                    let start = self.pos - 1;
                    while self.pos < self.src.len()
                        && self.src[self.pos] != b'"'
                        && self.src[self.pos] != b'\\'
                    {
                        self.pos += 1;
                    }
                    let chunk = std::str::from_utf8(&self.src[start..self.pos])
                        .map_err(|_| self.err("invalid UTF-8 in string"))?;
                    out.push_str(chunk);
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number_slice(&mut self) -> Result<&'a str, String> {
        self.skip_ws();
        let start = self.pos;
        if self.pos < self.src.len() && self.src[self.pos] == b'-' {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(self.err("expected number"));
        }
        if self.pos < self.src.len() && self.src[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < self.src.len() && matches!(self.src[self.pos], b'e' | b'E') {
            self.pos += 1;
            if self.pos < self.src.len() && matches!(self.src[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 number"))
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        let s = self.parse_number_slice()?;
        s.parse::<u64>()
            .map_err(|e| self.err(format!("invalid u64 '{s}': {e}")))
    }

    fn parse_usize(&mut self) -> Result<usize, String> {
        let v = self.parse_u64()?;
        usize::try_from(v).map_err(|_| self.err("usize overflow"))
    }

    fn parse_f64(&mut self) -> Result<f64, String> {
        let s = self.parse_number_slice()?;
        s.parse::<f64>()
            .map_err(|e| self.err(format!("invalid f64 '{s}': {e}")))
    }

    fn parse_f32(&mut self) -> Result<f32, String> {
        let s = self.parse_number_slice()?;
        s.parse::<f32>()
            .map_err(|e| self.err(format!("invalid f32 '{s}': {e}")))
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_string()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(self.err("expected ',' or ']' in string array")),
            }
        }
    }

    fn parse_feature_meta(&mut self) -> Result<FeatureMeta, String> {
        self.expect(b'{')?;
        let mut f = FeatureMeta {
            slot: 0,
            name: String::new(),
            label: String::new(),
            unit: String::new(),
            min: 0.0,
            max: 0.0,
        };
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(f);
        }
        loop {
            let k = self.parse_string()?;
            self.expect(b':')?;
            match k.as_str() {
                "slot" => f.slot = self.parse_usize()?,
                "name" => f.name = self.parse_string()?,
                "label" => f.label = self.parse_string()?,
                "unit" => f.unit = self.parse_string()?,
                "min" => f.min = self.parse_f32()?,
                "max" => f.max = self.parse_f32()?,
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(f);
                }
                _ => return Err(self.err("expected ',' or '}' in FeatureMeta")),
            }
        }
    }

    fn parse_head_meta(&mut self) -> Result<HeadMeta, String> {
        self.expect(b'{')?;
        let mut h = HeadMeta {
            index: 0,
            name: String::new(),
            is_continuous: false,
            action_labels: Vec::new(),
            unit: String::new(),
        };
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(h);
        }
        loop {
            let k = self.parse_string()?;
            self.expect(b':')?;
            match k.as_str() {
                "index" => h.index = self.parse_usize()?,
                "name" => h.name = self.parse_string()?,
                "is_continuous" => h.is_continuous = self.parse_bool()?,
                "action_labels" => h.action_labels = self.parse_string_array()?,
                "unit" => h.unit = self.parse_string()?,
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(h);
                }
                _ => return Err(self.err("expected ',' or '}' in HeadMeta")),
            }
        }
    }

    fn parse_model_card(&mut self) -> Result<ModelCard, String> {
        self.expect(b'{')?;
        let mut c = ModelCard::default();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(c);
        }
        loop {
            let k = self.parse_string()?;
            self.expect(b':')?;
            match k.as_str() {
                "vertical_id" => c.vertical_id = self.parse_string()?,
                "title" => c.title = self.parse_string()?,
                "description" => c.description = self.parse_string()?,
                "features" => {
                    self.expect(b'[')?;
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                    } else {
                        loop {
                            c.features.push(self.parse_feature_meta()?);
                            match self.peek() {
                                Some(b',') => self.pos += 1,
                                Some(b']') => {
                                    self.pos += 1;
                                    break;
                                }
                                _ => return Err(self.err("expected ',' or ']' in features")),
                            }
                        }
                    }
                }
                "heads" => {
                    self.expect(b'[')?;
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                    } else {
                        loop {
                            c.heads.push(self.parse_head_meta()?);
                            match self.peek() {
                                Some(b',') => self.pos += 1,
                                Some(b']') => {
                                    self.pos += 1;
                                    break;
                                }
                                _ => return Err(self.err("expected ',' or ']' in heads")),
                            }
                        }
                    }
                }
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(c);
                }
                _ => return Err(self.err("expected ',' or '}' in ModelCard")),
            }
        }
    }

    fn skip_value(&mut self) -> Result<(), String> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected ',' or '}' while skipping object")),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected ',' or ']' while skipping array")),
                    }
                }
            }
            Some(b't' | b'f') => {
                let _ = self.parse_bool()?;
                Ok(())
            }
            Some(b'n') => {
                if self.consume_null() {
                    Ok(())
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number_slice()?;
                Ok(())
            }
            Some(other) => Err(self.err(format!("unexpected token '{}'", other as char))),
            None => Err(self.err("unexpected EOF")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn champion_manifest_zero_dep_json_roundtrip_and_wmd1_check() {
        let sha = "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0";
        let manifest = ChampionManifest {
            generation: 7,
            sha256: sha.to_string(),
            schema_hash: 0xDEAD_BEEF_CAFE_BABE,
            artifact_key: champion_artifact_key(7, sha),
            size_bytes: 60,
            lockbox_score: 0.8425,
            source: "openevolve".to_string(),
            published_at_ms: 1_760_000_000_000,
            model_card: Some(ModelCard {
                vertical_id: "shreddys".to_string(),
                title: "Shreddy's Tacos".to_string(),
                description: "Live RL policy".to_string(),
                features: vec![FeatureMeta {
                    slot: 0,
                    name: "hour".to_string(),
                    label: "Hour".to_string(),
                    unit: "h".to_string(),
                    min: 0.0,
                    max: 23.0,
                }],
                heads: vec![HeadMeta {
                    index: 0,
                    name: "action".to_string(),
                    is_continuous: false,
                    action_labels: vec!["hold".to_string(), "push".to_string()],
                    unit: String::new(),
                }],
            }),
            notes: Some("gen-7 beat incumbent by +4.2%".to_string()),
            model_name: Some("Taco Brain".to_string()),
            arch: Some("mingru".to_string()),
            loops: Some(2),
            gates: crate::fleet::DecisionGates::new().with("min_prob", 0.5),
            blob_key: None,
        };
        assert_eq!(manifest.artifact_key, "champion/gen-7-a1b2c3d4.wrl6");
        manifest.validate().unwrap();

        let json = manifest.to_json();
        let decoded = ChampionManifest::from_json(&json).unwrap();
        assert_eq!(decoded, manifest);

        // Verify WMD1 schema check passes with matching footer and rejects mismatched schema_hash
        let mut bytes = vec![1u8, 2, 3, 4];
        let meta = PolicyMetadata {
            schema_hash: 0xDEAD_BEEF_CAFE_BABE,
            ..PolicyMetadata::default()
        };
        meta.append_to(&mut bytes);
        assert_eq!(bytes.len(), 60);
        let parsed = manifest
            .verify_wmd1_schema(&bytes, Some(0xDEAD_BEEF_CAFE_BABE))
            .unwrap()
            .unwrap();
        assert_eq!(parsed.schema_hash, 0xDEAD_BEEF_CAFE_BABE);

        // Wrong runtime expected schema_hash -> rejected
        assert!(manifest
            .verify_wmd1_schema(&bytes, Some(0x1111_2222_3333_4444))
            .is_err());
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
