//! Universal Model Card, Champion Lineage Log, Live Mind (`DecisionTrace` / `DecisionRing`),
//! and `LiveMindSnapshot` introspection primitives (`v0.7.7`).
//!
//! Strictly zero external normal dependencies (`#![forbid(unsafe_code)]`), optional `serde`
//! derives under `features = ["serde"]`, zero-dep `to_json()` formatters, and **0 heap
//! allocations** when recording live decisions into [`DecisionRing`].

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use crate::autoloop::ChampionStore;
use crate::embed::push_json_escaped;
use crate::managed::RlTelemetrySnapshot;

/// Default fixed capacity for [`DecisionRing`] (`64` pre-allocated traces).
pub const DEFAULT_DECISION_RING_CAPACITY: usize = 64;
/// Default pre-allocated head summary capacity per [`DecisionTrace`] slot (`0` live allocs).
const DEFAULT_HEAD_CAPACITY: usize = 16;

/// Optimization direction for a [`MetricSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MetricDirection {
    #[default]
    HigherIsBetter,
    LowerIsBetter,
}

impl MetricDirection {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HigherIsBetter => "higher_is_better",
            Self::LowerIsBetter => "lower_is_better",
        }
    }

    #[inline]
    #[must_use]
    pub fn parse_str(s: &str) -> Self {
        if s == "lower_is_better" || s == "LowerIsBetter" {
            Self::LowerIsBetter
        } else {
            Self::HigherIsBetter
        }
    }
}

/// Self-describing evaluation metric carried inside a [`LineageEntry`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MetricSpec {
    pub key: String,
    pub label: String,
    pub value: f32,
    pub prev_value: Option<f32>,
    pub unit: String,
    pub direction: MetricDirection,
    pub is_primary: bool,
    pub regime: Option<String>,
}

impl MetricSpec {
    pub fn push_json(&self, out: &mut String) {
        out.push_str("{\"key\":\"");
        push_json_escaped(out, &self.key);
        out.push_str("\",\"label\":\"");
        push_json_escaped(out, &self.label);
        out.push_str("\",\"value\":");
        push_f32_json(out, self.value);
        out.push_str(",\"prev_value\":");
        match self.prev_value {
            Some(v) => push_f32_json(out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"unit\":\"");
        push_json_escaped(out, &self.unit);
        out.push_str("\",\"direction\":\"");
        out.push_str(self.direction.as_str());
        let _ = write!(out, "\",\"is_primary\":{},\"regime\":", self.is_primary);
        match self.regime.as_deref() {
            Some(r) => {
                out.push('"');
                push_json_escaped(out, r);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }
}

/// Human-readable metadata for one observation feature slot.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FeatureMeta {
    pub slot: usize,
    pub name: String,
    pub label: String,
    pub unit: String,
    pub min: f32,
    pub max: f32,
}

impl FeatureMeta {
    pub fn push_json(&self, out: &mut String) {
        let _ = write!(out, "{{\"slot\":{},\"name\":\"", self.slot);
        push_json_escaped(out, &self.name);
        out.push_str("\",\"label\":\"");
        push_json_escaped(out, &self.label);
        out.push_str("\",\"unit\":\"");
        push_json_escaped(out, &self.unit);
        out.push_str("\",\"min\":");
        push_f32_json(out, self.min);
        out.push_str(",\"max\":");
        push_f32_json(out, self.max);
        out.push('}');
    }
}

/// Human-readable metadata for one policy decision head.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeadMeta {
    pub index: usize,
    pub name: String,
    pub is_continuous: bool,
    pub action_labels: Vec<String>,
    pub unit: String,
}

impl HeadMeta {
    pub fn push_json(&self, out: &mut String) {
        let _ = write!(out, "{{\"index\":{},\"name\":\"", self.index);
        push_json_escaped(out, &self.name);
        let _ = write!(
            out,
            "\",\"is_continuous\":{},\"action_labels\":[",
            self.is_continuous
        );
        for (i, lbl) in self.action_labels.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            push_json_escaped(out, lbl);
            out.push('"');
        }
        out.push_str("],\"unit\":\"");
        push_json_escaped(out, &self.unit);
        out.push_str("\"}");
    }
}

/// Self-describing model card attached to a [`crate::ManagedEngine`] for universal UI rendering.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ModelCard {
    pub vertical_id: String,
    pub title: String,
    pub description: String,
    pub features: Vec<FeatureMeta>,
    pub heads: Vec<HeadMeta>,
}

impl ModelCard {
    pub fn push_json(&self, out: &mut String) {
        out.push_str("{\"vertical_id\":\"");
        push_json_escaped(out, &self.vertical_id);
        out.push_str("\",\"title\":\"");
        push_json_escaped(out, &self.title);
        out.push_str("\",\"description\":\"");
        push_json_escaped(out, &self.description);
        out.push_str("\",\"features\":[");
        for (i, f) in self.features.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            f.push_json(out);
        }
        out.push_str("],\"heads\":[");
        for (i, h) in self.heads.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            h.push_json(out);
        }
        out.push_str("]}");
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        self.push_json(&mut out);
        out
    }
}

/// One append-only champion promotion/evaluation record in `lineage.jsonl`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LineageEntry {
    pub generation: u64,
    pub ts_ms: u64,
    pub schema_hash: u64,
    /// `"promoted"`, `"held"`, or `"failed"`.
    pub verdict: String,
    pub val_score: f32,
    pub lift_vs_gen0_pct: Option<f32>,
    pub lift_vs_incumbent_pct: Option<f32>,
    pub metrics: Vec<MetricSpec>,
    pub job_id: Option<String>,
    pub shard_count: Option<u32>,
    pub duration_secs: Option<u64>,
}

impl LineageEntry {
    pub fn push_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"generation\":{},\"ts_ms\":{},\"schema_hash\":\"0x{:016x}\",\"verdict\":\"",
            self.generation, self.ts_ms, self.schema_hash
        );
        push_json_escaped(out, &self.verdict);
        out.push_str("\",\"val_score\":");
        push_f32_json(out, self.val_score);
        out.push_str(",\"lift_vs_gen0_pct\":");
        match self.lift_vs_gen0_pct {
            Some(v) => push_f32_json(out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"lift_vs_incumbent_pct\":");
        match self.lift_vs_incumbent_pct {
            Some(v) => push_f32_json(out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"metrics\":[");
        for (i, m) in self.metrics.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            m.push_json(out);
        }
        out.push_str("],\"job_id\":");
        match self.job_id.as_deref() {
            Some(j) => {
                out.push('"');
                push_json_escaped(out, j);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"shard_count\":");
        match self.shard_count {
            Some(c) => {
                let _ = write!(out, "{c}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"duration_secs\":");
        match self.duration_secs {
            Some(d) => {
                let _ = write!(out, "{d}");
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(384);
        self.push_json(&mut out);
        out
    }

    /// Zero-dependency parser for one JSONL line produced by [`Self::to_json`].
    #[must_use]
    pub fn from_json_line(line: &str) -> Option<Self> {
        let s = line.trim();
        if !s.starts_with('{') || !s.ends_with('}') {
            return None;
        }
        let generation = json_extract_u64(s, "generation")?;
        let ts_ms = json_extract_u64(s, "ts_ms").unwrap_or(0);
        let schema_hash = json_extract_hex_or_u64(s, "schema_hash").unwrap_or(0);
        let verdict = json_extract_string(s, "verdict").unwrap_or_else(|| "held".into());
        let val_score = json_extract_f32(s, "val_score").unwrap_or(0.0);
        let lift_vs_gen0_pct = json_extract_opt_f32(s, "lift_vs_gen0_pct");
        let lift_vs_incumbent_pct = json_extract_opt_f32(s, "lift_vs_incumbent_pct");
        let job_id = json_extract_opt_string(s, "job_id");
        let shard_count = json_extract_u64(s, "shard_count").map(|v| v as u32);
        let duration_secs = json_extract_u64(s, "duration_secs");
        let metrics = parse_metrics_array(s);
        Some(Self {
            generation,
            ts_ms,
            schema_hash,
            verdict,
            val_score,
            lift_vs_gen0_pct,
            lift_vs_incumbent_pct,
            metrics,
            job_id,
            shard_count,
            duration_secs,
        })
    }
}

/// Append-only `lineage.jsonl` store sitting beside [`ChampionStore`].
#[derive(Debug, Clone)]
pub struct LineageLog {
    path: PathBuf,
}

impl LineageLog {
    /// Open (or create parent directory for) a `lineage.jsonl` file.
    /// If `path` is an existing directory or has no `.jsonl` extension, appends `lineage.jsonl`.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let p = path.as_ref();
        let file_path = if p.is_file() || p.extension().is_some_and(|e| e == "jsonl") {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            p.to_path_buf()
        } else {
            fs::create_dir_all(p)?;
            p.join("lineage.jsonl")
        };
        Ok(Self { path: file_path })
    }

    /// Open `lineage.jsonl` directly beside a [`ChampionStore`]'s champion artifact.
    pub fn for_champion_store(store: &ChampionStore) -> io::Result<Self> {
        let champion_path = store.champion_path();
        let dir = champion_path.parent().unwrap_or_else(|| Path::new("."));
        Self::open(dir)
    }

    #[inline]
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one [`LineageEntry`] as a single compact JSONL line.
    pub fn append(&self, entry: &LineageEntry) -> io::Result<()> {
        let mut line = entry.to_json();
        line.push('\n');
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())
    }

    /// Read up to the most recent `limit` [`LineageEntry`] records in chronological order.
    pub fn read_recent(&self, limit: usize) -> io::Result<Vec<LineageEntry>> {
        if limit == 0 || !self.path.exists() {
            return Ok(Vec::new());
        }
        let text = fs::read_to_string(&self.path)?;
        let mut all = Vec::new();
        for line in text.lines() {
            if let Some(entry) = LineageEntry::from_json_line(line) {
                all.push(entry);
            }
        }
        if all.len() > limit {
            let drain = all.len() - limit;
            all.drain(..drain);
        }
        Ok(all)
    }
}

/// Per-head decision summary stored inside [`DecisionTrace`] (`Copy`, `0` allocs).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeadSummary {
    pub chosen_action: i32,
    pub continuous_value: f32,
    /// Top-1 softmax probability (`1.0` for continuous regression heads).
    pub confidence: f32,
    /// `top1_prob - top2_prob` decision margin (`0.0` for continuous or 1-action heads).
    pub margin: f32,
    /// Second-highest action index (`-1` for continuous or 1-action heads).
    pub runner_up: i32,
}

impl HeadSummary {
    pub fn push_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"chosen_action\":{},\"continuous_value\":",
            self.chosen_action
        );
        push_f32_json(out, self.continuous_value);
        out.push_str(",\"confidence\":");
        push_f32_json(out, self.confidence);
        out.push_str(",\"margin\":");
        push_f32_json(out, self.margin);
        let _ = write!(out, ",\"runner_up\":{}}}", self.runner_up);
    }
}

/// One live or simulated decision trace ("Live Mind" introspection frame).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DecisionTrace {
    pub ts_ms: u64,
    pub decision_seq: u64,
    pub entity_id: Option<u64>,
    pub head_summaries: Vec<HeadSummary>,
    /// Top-5 feature drivers `(slot, value, z_score)` ranked by `|z_score|` descending.
    pub top_drivers: [(u16, f32, f32); 5],
    /// `L2` norm `‖h_t - h_{t-1}‖` of the `MinGruState` recurrent hidden jump ("memory pulse").
    pub state_delta: f32,
    /// Realized delayed reward stamped in-place when `log_correlated_reward` arrives.
    pub outcome: Option<f32>,
}

impl Default for DecisionTrace {
    fn default() -> Self {
        Self {
            ts_ms: 0,
            decision_seq: 0,
            entity_id: None,
            head_summaries: Vec::with_capacity(DEFAULT_HEAD_CAPACITY),
            top_drivers: [(u16::MAX, 0.0, 0.0); 5],
            state_delta: 0.0,
            outcome: None,
        }
    }
}

impl DecisionTrace {
    pub fn push_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"ts_ms\":{},\"decision_seq\":{},\"entity_id\":",
            self.ts_ms, self.decision_seq
        );
        match self.entity_id {
            Some(eid) => {
                let _ = write!(out, "{eid}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"head_summaries\":[");
        for (i, hs) in self.head_summaries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            hs.push_json(out);
        }
        out.push_str("],\"top_drivers\":[");
        let mut first = true;
        for &(slot, val, z) in &self.top_drivers {
            if slot == u16::MAX {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            let _ = write!(out, "{{\"slot\":{slot},\"value\":");
            push_f32_json(out, val);
            out.push_str(",\"z_score\":");
            push_f32_json(out, z);
            out.push('}');
        }
        out.push_str("],\"state_delta\":");
        push_f32_json(out, self.state_delta);
        out.push_str(",\"outcome\":");
        match self.outcome {
            Some(r) => push_f32_json(out, r),
            None => out.push_str("null"),
        }
        out.push('}');
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(384);
        self.push_json(&mut out);
        out
    }
}

/// Fixed-capacity pre-allocated ring buffer of [`DecisionTrace`]s (`0` heap allocs on live `step`).
#[derive(Debug, Clone)]
pub struct DecisionRing {
    slots: Vec<DecisionTrace>,
    head: usize,
    len: usize,
}

impl DecisionRing {
    /// Allocate a fixed ring buffer of `capacity` pre-allocated [`DecisionTrace`] slots
    /// (default [`DEFAULT_DECISION_RING_CAPACITY`] = `64`).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(DecisionTrace::default());
        }
        Self {
            slots,
            head: 0,
            len: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Overwrite the next ring slot in-place with **`0` heap allocations** (provided
    /// `head_summaries.len() <= 16`).
    #[inline]
    pub fn record_in_place(
        &mut self,
        ts_ms: u64,
        decision_seq: u64,
        entity_id: Option<u64>,
        head_summaries: &[HeadSummary],
        top_drivers: [(u16, f32, f32); 5],
        state_delta: f32,
    ) {
        let cap = self.slots.len();
        let slot = &mut self.slots[self.head];
        slot.ts_ms = ts_ms;
        slot.decision_seq = decision_seq;
        slot.entity_id = entity_id;
        slot.head_summaries.clear();
        slot.head_summaries.extend_from_slice(head_summaries);
        slot.top_drivers = top_drivers;
        slot.state_delta = state_delta;
        slot.outcome = None;

        self.head = (self.head + 1) % cap;
        if self.len < cap {
            self.len += 1;
        }
    }

    /// Stamp `outcome = Some(reward)` in-place onto the trace matching `decision_seq`
    /// (`0` heap allocations; scans newest-to-oldest). Returns `true` if found.
    #[inline]
    pub fn stamp_outcome(&mut self, decision_seq: u64, reward: f32) -> bool {
        let cap = self.slots.len();
        for offset in 0..self.len {
            let idx = (self.head + cap - 1 - offset) % cap;
            if self.slots[idx].decision_seq == decision_seq {
                self.slots[idx].outcome = Some(reward);
                return true;
            }
        }
        false
    }

    /// Clone all recorded traces in strict chronological order (oldest → newest).
    #[must_use]
    pub fn recent(&self) -> Vec<DecisionTrace> {
        let cap = self.slots.len();
        let mut out = Vec::with_capacity(self.len);
        let start = if self.len == cap { self.head } else { 0 };
        for i in 0..self.len {
            out.push(self.slots[(start + i) % cap].clone());
        }
        out
    }

    /// Borrow the most recently recorded trace (`0` allocations).
    #[inline]
    #[must_use]
    pub fn latest(&self) -> Option<&DecisionTrace> {
        if self.len == 0 {
            return None;
        }
        let cap = self.slots.len();
        Some(&self.slots[(self.head + cap - 1) % cap])
    }
}

/// Complete Live Mind snapshot bundling telemetry, recent decision traces, optional model card,
/// and recent champion lineage for universal UI rendering (Watt MC, mobile, CLI, T3).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LiveMindSnapshot {
    pub telemetry: RlTelemetrySnapshot,
    pub recent_traces: Vec<DecisionTrace>,
    pub model_card: Option<ModelCard>,
    pub lineage: Vec<LineageEntry>,
}

impl LiveMindSnapshot {
    /// Zero-dependency canonical JSON serialization for `/rl/mind` endpoints.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(1024 + self.recent_traces.len() * 256);
        out.push_str("{\"telemetry\":");
        out.push_str(&self.telemetry.to_json());
        out.push_str(",\"recent_traces\":[");
        for (i, tr) in self.recent_traces.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            tr.push_json(&mut out);
        }
        out.push_str("],\"model_card\":");
        match self.model_card.as_ref() {
            Some(card) => card.push_json(&mut out),
            None => out.push_str("null"),
        }
        out.push_str(",\"lineage\":[");
        for (i, entry) in self.lineage.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            entry.push_json(&mut out);
        }
        out.push_str("]}");
        out
    }
}

#[inline]
fn push_f32_json(out: &mut String, v: f32) {
    if v.is_finite() {
        let _ = write!(out, "{v:.6}");
    } else {
        out.push_str("0.0");
    }
}

// ---------------------------------------------------------------------------
// Minimal zero-dep JSONL field extractors for `LineageEntry::from_json_line`
// ---------------------------------------------------------------------------

fn find_json_field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":");
    let pos = s.find(&needle)?;
    Some(s[pos + needle.len()..].trim_start())
}

fn json_extract_u64(s: &str, key: &str) -> Option<u64> {
    let rest = find_json_field(s, key)?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}

fn json_extract_hex_or_u64(s: &str, key: &str) -> Option<u64> {
    let rest = find_json_field(s, key)?;
    if let Some(after_q) = rest.strip_prefix('"') {
        let end = after_q.find('"')?;
        let raw = &after_q[..end];
        if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
            return u64::from_str_radix(hex, 16).ok();
        }
        return raw.parse::<u64>().ok();
    }
    json_extract_u64(s, key)
}

fn json_extract_f32(s: &str, key: &str) -> Option<f32> {
    let rest = find_json_field(s, key)?;
    if rest.starts_with("null") {
        return None;
    }
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end].parse::<f32>().ok()
}

fn json_extract_opt_f32(s: &str, key: &str) -> Option<f32> {
    json_extract_f32(s, key)
}

fn json_extract_string(s: &str, key: &str) -> Option<String> {
    let rest = find_json_field(s, key)?;
    let after_q = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = after_q.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
        } else {
            out.push(c);
        }
    }
    None
}

fn json_extract_opt_string(s: &str, key: &str) -> Option<String> {
    let rest = find_json_field(s, key)?;
    if rest.starts_with("null") {
        return None;
    }
    json_extract_string(s, key)
}

fn json_extract_bool(s: &str, key: &str) -> bool {
    find_json_field(s, key).is_some_and(|r| r.starts_with("true"))
}

fn parse_metrics_array(s: &str) -> Vec<MetricSpec> {
    let Some(rest) = find_json_field(s, "metrics") else {
        return Vec::new();
    };
    let Some(after_br) = rest.strip_prefix('[') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut obj_start = None;
    for (idx, ch) in after_br.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    obj_start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    if let Some(st) = obj_start.take() {
                        let obj = &after_br[st..=idx];
                        if let Some(key) = json_extract_string(obj, "key") {
                            out.push(MetricSpec {
                                key,
                                label: json_extract_string(obj, "label").unwrap_or_default(),
                                value: json_extract_f32(obj, "value").unwrap_or(0.0),
                                prev_value: json_extract_opt_f32(obj, "prev_value"),
                                unit: json_extract_string(obj, "unit").unwrap_or_default(),
                                direction: MetricDirection::parse_str(
                                    &json_extract_string(obj, "direction").unwrap_or_default(),
                                ),
                                is_primary: json_extract_bool(obj, "is_primary"),
                                regime: json_extract_opt_string(obj, "regime"),
                            });
                        }
                    }
                }
            }
            ']' if depth == 0 => break,
            _ => {}
        }
    }
    out
}
