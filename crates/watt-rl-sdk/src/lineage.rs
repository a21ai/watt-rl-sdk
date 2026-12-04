//! Official Fleet Experiment Ledger (`ExperimentRecord`, `compute_intelligence_elo`,
//! `append_fleet_experiment` -> `~/.area21/lineage/<slug>.jsonl`, `v0.9.3`).
//!
//! Zero-dependency, `#![forbid(unsafe_code)]` append-only JSONL ledger so every promoted win,
//! held candidate, and rejected research run across all Area21 verticals auto-registers into
//! the live RL Command Center Grafana dashboard with uniform generation semantics:
//!
//! - `generation: u64` — **ONLY increments when `verdict == Promoted`** (held/rejected runs
//!   record the `incumbent_generation` they tried to beat).
//! - `experiment_seq: u64` — **auto-increments on EVERY recorded experiment** (`promoted`,
//!   `held`, or `rejected`) per `(project, model)`.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub use crate::introspect::MetricDirection;

/// Verdict of a sealed lockbox evaluation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExperimentVerdict {
    #[cfg_attr(feature = "serde", serde(rename = "promoted"))]
    Promoted,
    #[cfg_attr(feature = "serde", serde(rename = "held"))]
    Held,
    #[cfg_attr(feature = "serde", serde(rename = "rejected"))]
    Rejected,
    #[cfg_attr(feature = "serde", serde(rename = "baseline"))]
    Baseline,
}

impl ExperimentVerdict {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Promoted => "promoted",
            Self::Held => "held",
            Self::Rejected => "rejected",
            Self::Baseline => "baseline",
        }
    }
}

/// Canonical Area21 Fleet Experiment Ledger record (`~/.area21/lineage/<slug>.jsonl`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExperimentRecord {
    /// UTC epoch milliseconds (auto-populated if `0` in [`append_fleet_experiment`]).
    pub ts_ms: i64,
    /// Project slug (e.g. `"shreddys-tacos"`, `"asg-glass"`, `"quant"`).
    pub project: String,
    /// Model identifier within the project (e.g. `"unified-110"`, `"daily-152"`).
    pub model: String,
    /// Capability or head label (e.g. `"revenue_forecast"`, `"call_routing"`).
    pub capability: String,
    /// Unique run identifier.
    pub run_id: String,
    /// Monotonic champion generation: **ONLY increments when `verdict == Promoted`**
    /// (held/rejected runs record the `incumbent_generation` they tried to beat).
    /// Set to `0` to let [`append_fleet_experiment`] auto-resolve from the ledger.
    pub generation: u64,
    /// Monotonic experiment sequence counter per `(project, model)`: auto-increments on
    /// **EVERY** recorded experiment (`promoted`, `held`, or `rejected`).
    /// Set to `0` to let [`append_fleet_experiment`] auto-increment from the ledger.
    pub experiment_seq: u64,
    pub verdict: ExperimentVerdict,
    /// Architecture label (e.g. `"mingru"`, `"deltanet"`, `"wst1_q8"`).
    pub arch: String,
    pub score: f64,
    pub baseline: f64,
    /// Optional theoretical ceiling (e.g. `Some(1.0)` for accuracy / ROC-AUC, `Some(0.0)` for MAE).
    pub ceiling: Option<f64>,
    pub direction: MetricDirection,
    pub metric_desc: String,
    pub job_id: Option<String>,
    /// Standardized Intelligence Elo (`1000.0` = baseline; auto-computed if `0.0` or non-finite).
    pub intelligence_elo: f64,
}

impl ExperimentRecord {
    /// Construct a new [`ExperimentRecord`] with current UTC timestamp and auto-computed
    /// `intelligence_elo`, leaving `generation` and `experiment_seq` at `0` for automatic
    /// monotonic resolution in [`append_fleet_experiment`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        project: impl Into<String>,
        model: impl Into<String>,
        capability: impl Into<String>,
        run_id: impl Into<String>,
        verdict: ExperimentVerdict,
        arch: impl Into<String>,
        score: f64,
        baseline: f64,
        ceiling: Option<f64>,
        direction: MetricDirection,
        metric_desc: impl Into<String>,
    ) -> Self {
        let intelligence_elo = compute_intelligence_elo(score, baseline, ceiling, direction);
        Self {
            ts_ms: now_ms(),
            project: project.into(),
            model: model.into(),
            capability: capability.into(),
            run_id: run_id.into(),
            generation: 0,
            experiment_seq: 0,
            verdict,
            arch: arch.into(),
            score,
            baseline,
            ceiling,
            direction,
            metric_desc: metric_desc.into(),
            job_id: None,
            intelligence_elo,
        }
    }

    #[inline]
    #[must_use]
    pub fn with_job_id(mut self, job_id: impl Into<String>) -> Self {
        self.job_id = Some(job_id.into());
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_generation(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_experiment_seq(mut self, experiment_seq: u64) -> Self {
        self.experiment_seq = experiment_seq;
        self
    }

    /// Zero-dependency single-line JSONL serialization matching the Grafana / `dagny_watchdog.py` schema.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::with_capacity(320);
        let _ = write!(out, "{{\"ts_ms\":{},\"project\":\"", self.ts_ms);
        push_json_esc(&mut out, &self.project);
        out.push_str("\",\"model\":\"");
        push_json_esc(&mut out, &self.model);
        out.push_str("\",\"capability\":\"");
        push_json_esc(&mut out, &self.capability);
        out.push_str("\",\"run_id\":\"");
        push_json_esc(&mut out, &self.run_id);
        let _ = write!(
            out,
            "\",\"generation\":{},\"experiment_seq\":{},\"verdict\":\"{}\",\"arch\":\"",
            self.generation,
            self.experiment_seq,
            self.verdict.as_str(),
        );
        push_json_esc(&mut out, &self.arch);
        let _ = write!(
            out,
            "\",\"score\":{},\"baseline\":{},\"ceiling\":",
            finite_or_zero(self.score),
            finite_or_zero(self.baseline),
        );
        match self.ceiling {
            Some(c) if c.is_finite() => {
                let _ = write!(out, "{c}");
            }
            _ => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"direction\":\"{}\",\"metric_desc\":\"",
            self.direction.as_str()
        );
        push_json_esc(&mut out, &self.metric_desc);
        out.push_str("\",\"job_id\":");
        match &self.job_id {
            Some(jid) => {
                out.push('"');
                push_json_esc(&mut out, jid);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"intelligence_elo\":{}}}",
            finite_or_zero(self.intelligence_elo)
        );
        out
    }
}

/// Pure standardized Intelligence Elo helper (`1000.0` = baseline):
/// - Bounded ceiling metrics (`ceiling: Some(c)`):
///   `1000.0 + 200.0 * log2((ceiling - baseline) / (ceiling - score))` (flipped sign for `LowerIsBetter`),
///   so halving the remaining gap to `ceiling` adds exactly `+200.0` Elo.
/// - Unbounded ratio/MAE metrics (`ceiling: None`):
///   `1000.0 + 200.0 * log2(ratio)` (`score / baseline` for `HigherIsBetter`, `baseline / score`
///   for `LowerIsBetter`).
#[must_use]
pub fn compute_intelligence_elo(
    score: f64,
    baseline: f64,
    ceiling: Option<f64>,
    direction: MetricDirection,
) -> f64 {
    if !score.is_finite() || !baseline.is_finite() {
        return 1000.0;
    }
    if (score - baseline).abs() <= 1e-12 {
        return 1000.0;
    }
    const EPS: f64 = 1e-9;
    if let Some(ceil) = ceiling {
        if ceil.is_finite() {
            let (base_gap, score_gap) = match direction {
                MetricDirection::HigherIsBetter => (ceil - baseline, ceil - score),
                MetricDirection::LowerIsBetter => (baseline - ceil, score - ceil),
            };
            if base_gap > EPS {
                let ratio = base_gap / score_gap.max(EPS);
                return (1000.0 + 200.0 * ratio.log2()).clamp(0.0, 4000.0);
            }
        }
    }
    let ratio = match direction {
        MetricDirection::HigherIsBetter => {
            if baseline > EPS && score > EPS {
                score / baseline
            } else {
                return (1000.0 + 200.0 * ((score - baseline) / baseline.abs().max(1.0)))
                    .clamp(0.0, 4000.0);
            }
        }
        MetricDirection::LowerIsBetter => {
            if baseline > EPS && score > EPS {
                baseline / score
            } else {
                return (1000.0 + 200.0 * ((baseline - score) / baseline.abs().max(1.0)))
                    .clamp(0.0, 4000.0);
            }
        }
    };
    (1000.0 + 200.0 * ratio.max(EPS).log2()).clamp(0.0, 4000.0)
}

/// Resolve the fleet lineage directory (`AREA21_LINEAGE_DIR` if set, else `~/.area21/lineage`).
#[must_use]
pub fn fleet_lineage_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("AREA21_LINEAGE_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".area21").join("lineage")
}

/// Resolve the canonical JSONL path for `project` (`<lineage_dir>/<slug>.jsonl`).
#[must_use]
pub fn fleet_lineage_path(project: &str) -> PathBuf {
    fleet_lineage_dir().join(format!("{}.jsonl", sanitize_slug(project)))
}

/// Append `record` atomically to `~/.area21/lineage/<slug>.jsonl` (overridable via
/// `AREA21_LINEAGE_DIR`, creating the directory if missing).
///
/// Automatically resolves:
/// - `experiment_seq`: increments monotonically per `(project, model)` across ALL verdicts when `0`.
/// - `generation`: increments **ONLY** when `verdict == ExperimentVerdict::Promoted` (held/rejected
///   runs keep the current incumbent generation) when `0`.
/// - `intelligence_elo`: auto-computed via [`compute_intelligence_elo`] when `0.0` or non-finite.
/// - `ts_ms`: current UTC epoch milliseconds when `0`.
pub fn append_fleet_experiment(record: &ExperimentRecord) -> io::Result<ExperimentRecord> {
    let dir = fleet_lineage_dir();
    append_fleet_experiment_to(&dir, record)
}

/// Same as [`append_fleet_experiment`], writing into an explicit directory `dir`.
pub fn append_fleet_experiment_to(
    dir: &Path,
    record: &ExperimentRecord,
) -> io::Result<ExperimentRecord> {
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.jsonl", sanitize_slug(&record.project)));

    let (max_seq, max_promoted_gen) = scan_model_counters(&path, &record.project, &record.model);

    let mut finalized = record.clone();
    if finalized.ts_ms == 0 {
        finalized.ts_ms = now_ms();
    }
    if finalized.experiment_seq == 0 {
        finalized.experiment_seq = max_seq + 1;
    }
    if finalized.generation == 0 {
        finalized.generation = match finalized.verdict {
            ExperimentVerdict::Promoted => max_promoted_gen + 1,
            ExperimentVerdict::Held | ExperimentVerdict::Rejected | ExperimentVerdict::Baseline => {
                max_promoted_gen
            }
        };
    }
    if !finalized.intelligence_elo.is_finite() || finalized.intelligence_elo == 0.0 {
        finalized.intelligence_elo = compute_intelligence_elo(
            finalized.score,
            finalized.baseline,
            finalized.ceiling,
            finalized.direction,
        );
    }

    let mut line = finalized.to_json_line();
    line.push('\n');

    let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
    file.write_all(line.as_bytes())?;
    file.flush()?;
    Ok(finalized)
}

fn scan_model_counters(path: &Path, project: &str, model: &str) -> (u64, u64) {
    let Ok(contents) = fs::read_to_string(path) else {
        return (0, 0);
    };
    let mut max_seq = 0u64;
    let mut max_promoted_gen = 0u64;
    let proj_needle = format!("\"project\":\"{}\"", escape_json(project));
    let model_needle = format!("\"model\":\"{}\"", escape_json(model));

    for line in contents.lines() {
        if !line.contains(&proj_needle) || !line.contains(&model_needle) {
            continue;
        }
        if let Some(seq) = extract_u64_field(line, "\"experiment_seq\":") {
            max_seq = max_seq.max(seq);
        } else {
            // Backfill legacy lines without experiment_seq by counting occurrences.
            max_seq += 1;
        }
        if line.contains("\"verdict\":\"promoted\"") {
            if let Some(gen) = extract_u64_field(line, "\"generation\":") {
                max_promoted_gen = max_promoted_gen.max(gen);
            }
        }
    }
    (max_seq, max_promoted_gen)
}

fn extract_u64_field(line: &str, key: &str) -> Option<u64> {
    let idx = line.find(key)?;
    let rest = line[idx + key.len()..].trim_start();
    let end = rest
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

fn sanitize_slug(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if ch == '-' || ch == '_' || ch == ' ' {
            out.push('-');
        }
    }
    if out.is_empty() {
        "default".to_string()
    } else {
        out
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_esc(&mut out, s);
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intelligence_elo_matches_bounded_and_unbounded_specs() {
        // Baseline == 1000.0
        assert!((compute_intelligence_elo(0.80, 0.80, Some(1.0), MetricDirection::HigherIsBetter) - 1000.0).abs() < 1e-9);
        // Halving error to ceiling (0.80 -> 0.90 toward 1.0) == +200.0 Elo
        assert!((compute_intelligence_elo(0.90, 0.80, Some(1.0), MetricDirection::HigherIsBetter) - 1200.0).abs() < 1e-6);
        // Unbounded MAE halved (10.0 -> 5.0, LowerIsBetter) == +200.0 Elo
        assert!((compute_intelligence_elo(5.0, 10.0, None, MetricDirection::LowerIsBetter) - 1200.0).abs() < 1e-6);
        // Unbounded PnL doubled (2.0 -> 4.0, HigherIsBetter) == +200.0 Elo
        assert!((compute_intelligence_elo(4.0, 2.0, None, MetricDirection::HigherIsBetter) - 1200.0).abs() < 1e-6);
    }

    #[test]
    fn append_fleet_experiment_enforces_distinct_generation_and_experiment_seq() {
        let dir = std::env::temp_dir().join(format!(
            "watt_fleet_lineage_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        // 1. First promoted run -> experiment_seq = 1, generation = 1
        let r1 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-001",
            ExperimentVerdict::Promoted,
            "mingru",
            0.85,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        )
        .with_job_id("job-1");
        let w1 = append_fleet_experiment_to(&dir, &r1).unwrap();
        assert_eq!(w1.experiment_seq, 1);
        assert_eq!(w1.generation, 1);
        assert!(w1.intelligence_elo > 1080.0);

        // 2. Rejected run -> experiment_seq = 2, generation stays 1 (incumbent_generation)
        let r2 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-002",
            ExperimentVerdict::Rejected,
            "deltanet",
            0.79,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        );
        let w2 = append_fleet_experiment_to(&dir, &r2).unwrap();
        assert_eq!(w2.experiment_seq, 2);
        assert_eq!(w2.generation, 1);

        // 3. Held run -> experiment_seq = 3, generation stays 1
        let r3 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-003",
            ExperimentVerdict::Held,
            "deltanet",
            0.855,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        );
        let w3 = append_fleet_experiment_to(&dir, &r3).unwrap();
        assert_eq!(w3.experiment_seq, 3);
        assert_eq!(w3.generation, 1);

        // 4. Second promoted run -> experiment_seq = 4, generation = 2
        let r4 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-004",
            ExperimentVerdict::Promoted,
            "deltanet",
            0.90,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        );
        let w4 = append_fleet_experiment_to(&dir, &r4).unwrap();
        assert_eq!(w4.experiment_seq, 4);
        assert_eq!(w4.generation, 2);
        assert!((w4.intelligence_elo - 1200.0).abs() < 1e-6);

        let contents = fs::read_to_string(dir.join("shreddys-tacos.jsonl")).unwrap();
        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(lines[0].contains("\"verdict\":\"promoted\"") && lines[0].contains("\"generation\":1") && lines[0].contains("\"experiment_seq\":1"));
        assert!(lines[1].contains("\"verdict\":\"rejected\"") && lines[1].contains("\"generation\":1") && lines[1].contains("\"experiment_seq\":2"));
        assert!(lines[3].contains("\"verdict\":\"promoted\"") && lines[3].contains("\"generation\":2") && lines[3].contains("\"experiment_seq\":4"));

        // 5. Baseline verdict -> experiment_seq = 5, generation stays 2
        let r5 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-000-baseline",
            ExperimentVerdict::Baseline,
            "heuristic",
            0.80,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        );
        let w5 = append_fleet_experiment_to(&dir, &r5).unwrap();
        assert_eq!(w5.experiment_seq, 5);
        assert_eq!(w5.generation, 2);
        assert_eq!(w5.verdict.as_str(), "baseline");
        assert!(w5.to_json_line().contains("\"verdict\":\"baseline\""));

        let _ = fs::remove_dir_all(&dir);
    }
}
