//! Fleet-wide label-leakage guard (`v0.9.6`).
//!
//! Area21 OS Gen-2 head 0 scored ROC-AUC 1.0000 because its label `immediate_success` was
//! exactly `1 - obs[28]` (`is_error_flag` from the same event). This module fails loudly on
//! that class of bug in dataset builds and lockbox evals:
//!
//! - (a) [`scan_target_leakage`]: a target that is an exact or near-exact function of one
//!   same-row feature (`|pearson| >= 0.999`, or a one-feature decision stump with
//!   ROC-AUC `>= 0.99` for binary targets).
//! - (b) [`check_lockbox_scores`]: lockbox AUC/accuracy `>= 0.995` or error `<= 1e-6` is
//!   implausible and needs an explicit allow.
//! - (c) [`FieldTiming`] per [`crate::guard::FeatureCodec`] slot and [`validate_codec_timing`]:
//!   outcome-time fields can never be model inputs.

use crate::eval::{CapabilityLockboxScore, EvalMetric, HeadBinding};
use crate::tape::{RecordKind, TapeRecordRef};

/// When a feature slot's value becomes known (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldTiming {
    /// Known when the decision is made: allowed as an input.
    DecisionTime,
    /// Known only after the outcome (labels, results, flags set by the outcome): never an input.
    OutcomeTime,
}

/// Thresholds and explicit allows for the guard.
#[derive(Debug, Clone, PartialEq)]
pub struct LeakageConfig {
    /// `|pearson(feature, target)|` at or above this flags a leak (default `0.999`).
    pub corr_threshold: f64,
    /// One-feature stump ROC-AUC (either orientation) at or above this flags a leak for binary
    /// targets (default `0.99`).
    pub stump_auc_threshold: f64,
    /// Lockbox AUC / accuracy / Spearman at or above this is implausible (default `0.995`).
    pub suspicious_score: f64,
    /// Lockbox MAE / RMSE at or below this is implausible (default `1e-6`).
    pub suspicious_error: f64,
    /// Minimum labelled rows before any check runs (default `50`).
    pub min_rows: usize,
    /// Capability ids explicitly allowed to look perfect (audited exceptions).
    pub allow: Vec<String>,
}

impl Default for LeakageConfig {
    fn default() -> Self {
        Self {
            corr_threshold: 0.999,
            stump_auc_threshold: 0.99,
            suspicious_score: 0.995,
            suspicious_error: 1e-6,
            min_rows: 50,
            allow: Vec::new(),
        }
    }
}

impl LeakageConfig {
    #[must_use]
    pub fn allowing(mut self, capability: impl Into<String>) -> Self {
        self.allow.push(capability.into());
        self
    }

    fn allowed(&self, capability: &str) -> bool {
        self.allow.iter().any(|a| a == capability)
    }
}

/// What the guard found.
#[derive(Debug, Clone, PartialEq)]
pub enum LeakKind {
    /// The target is (anti-)correlated with one input feature at `|corr|`.
    SingleFeatureCorrelation { feature: usize, corr: f64 },
    /// One input feature alone separates the binary target at this ROC-AUC (either orientation).
    SingleFeatureStump { feature: usize, auc: f64 },
    /// The lockbox score is too good to be true.
    ImplausibleScore { metric: &'static str, value: f64 },
    /// A slot declared outcome-time is used as an input.
    OutcomeFieldAsInput {
        feature: usize,
        name: Option<&'static str>,
    },
}

/// One finding, tied to a capability (or `"<codec>"` for codec checks).
#[derive(Debug, Clone, PartialEq)]
pub struct LeakFinding {
    pub capability: String,
    pub kind: LeakKind,
}

/// All findings of a guard run.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LeakageReport {
    pub findings: Vec<LeakFinding>,
}

impl LeakageReport {
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }

    /// `Err` listing every finding (for builds and evals that must fail loudly).
    pub fn into_result(self) -> Result<(), String> {
        if self.findings.is_empty() {
            return Ok(());
        }
        let mut msg = format!("label leakage guard: {} finding(s)", self.findings.len());
        for f in &self.findings {
            msg.push_str(&format!("\n  - {}: {:?}", f.capability, f.kind));
        }
        msg.push_str("\n  (fix the feature/label, or add an audited LeakageConfig::allowing(..))");
        Err(msg)
    }

    fn extend(&mut self, other: Self) {
        self.findings.extend(other.findings);
    }
}

fn pearson(x: &[f32], y: &[f32]) -> Option<f64> {
    let n = x.len().min(y.len());
    if n < 2 {
        return None;
    }
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for i in 0..n {
        sx += f64::from(x[i]);
        sy += f64::from(y[i]);
    }
    let (mx, my) = (sx / n as f64, sy / n as f64);
    let (mut cov, mut vx, mut vy) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let (dx, dy) = (f64::from(x[i]) - mx, f64::from(y[i]) - my);
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    (vx > 1e-12 && vy > 1e-12).then(|| cov / (vx.sqrt() * vy.sqrt()))
}

/// (a) Scan one capability's target for single-feature leakage.
///
/// `features` is row-major `[rows, dim]`; `targets[i]` is row `i`'s label. Non-finite rows
/// are skipped. Binary targets (only `0`/`1`) also get the one-feature stump check.
#[must_use]
pub fn scan_target_leakage(
    capability: &str,
    features: &[f32],
    dim: usize,
    targets: &[f32],
    cfg: &LeakageConfig,
) -> LeakageReport {
    let mut report = LeakageReport::default();
    if dim == 0 || cfg.allowed(capability) {
        return report;
    }
    let rows: Vec<usize> = (0..targets.len().min(features.len() / dim))
        .filter(|&r| {
            targets[r].is_finite()
                && features[r * dim..(r + 1) * dim]
                    .iter()
                    .all(|v| v.is_finite())
        })
        .collect();
    if rows.len() < cfg.min_rows {
        return report;
    }
    let y: Vec<f32> = rows.iter().map(|&r| targets[r]).collect();
    let binary = y.iter().all(|&v| v == 0.0 || v == 1.0);
    let labels: Vec<bool> = y.iter().map(|&v| v >= 0.5).collect();
    let mut col = vec![0.0f32; rows.len()];
    for j in 0..dim {
        for (dst, &r) in col.iter_mut().zip(&rows) {
            *dst = features[r * dim + j];
        }
        if let Some(c) = pearson(&col, &y) {
            if c.abs() >= cfg.corr_threshold {
                report.findings.push(LeakFinding {
                    capability: capability.to_string(),
                    kind: LeakKind::SingleFeatureCorrelation {
                        feature: j,
                        corr: c,
                    },
                });
                continue;
            }
        }
        if binary {
            let auc = f64::from(crate::metrics::roc_auc(&col, &labels));
            let best = auc.max(1.0 - auc);
            if best >= cfg.stump_auc_threshold {
                report.findings.push(LeakFinding {
                    capability: capability.to_string(),
                    kind: LeakKind::SingleFeatureStump {
                        feature: j,
                        auc: best,
                    },
                });
            }
        }
    }
    report
}

/// (a) over a `WT02` tape: for every [`HeadBinding`], collect `(features, label)` rows from
/// decision records and run [`scan_target_leakage`]. Use it in dataset builds and before every
/// lockbox eval.
#[must_use]
pub fn scan_tape_leakage(
    records: &[&[u8]],
    obs_dim: usize,
    heads: &[HeadBinding],
    cfg: &LeakageConfig,
) -> LeakageReport {
    let mut report = LeakageReport::default();
    let mut obs = vec![0.0f32; obs_dim];
    let mut feats: Vec<Vec<f32>> = vec![Vec::new(); heads.len()];
    let mut ys: Vec<Vec<f32>> = vec![Vec::new(); heads.len()];
    for raw in records {
        let Ok(rec) = TapeRecordRef::decode(raw) else {
            continue;
        };
        if rec.kind != RecordKind::Decision {
            continue;
        }
        let n = rec.copy_features_into(&mut obs);
        obs[n..].fill(0.0);
        for (i, h) in heads.iter().enumerate() {
            if let Some(y) = (h.label)(&rec) {
                feats[i].extend_from_slice(&obs);
                ys[i].push(y);
            }
        }
    }
    for (i, h) in heads.iter().enumerate() {
        report.extend(scan_target_leakage(
            &h.capability,
            &feats[i],
            obs_dim,
            &ys[i],
            cfg,
        ));
    }
    report
}

/// Where a capability's label lives on a `WT02` decision record (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetRef {
    /// `cont_targets[i]`.
    ContTarget(usize),
    /// `actions[i]` (negative = unlabelled).
    Action(usize),
    /// The record's `reward`.
    Reward,
}

impl TargetRef {
    /// Read this target from a record (`None` when absent / unlabelled / non-finite).
    #[must_use]
    pub fn read(self, rec: &TapeRecordRef<'_>) -> Option<f32> {
        let v = match self {
            Self::ContTarget(i) => rec.cont_target(i)?,
            Self::Action(i) => {
                let a = rec.action(i)?;
                if a < 0 {
                    return None;
                }
                a as f32
            }
            Self::Reward => rec.reward,
        };
        v.is_finite().then_some(v)
    }
}

/// (a) over a `WT02` tape with labels addressed by [`TargetRef`] (the dataset-builder form).
#[must_use]
pub fn scan_tape_targets(
    records: &[&[u8]],
    obs_dim: usize,
    targets: &[(String, TargetRef)],
    cfg: &LeakageConfig,
) -> LeakageReport {
    let mut report = LeakageReport::default();
    let mut obs = vec![0.0f32; obs_dim];
    let mut feats: Vec<Vec<f32>> = vec![Vec::new(); targets.len()];
    let mut ys: Vec<Vec<f32>> = vec![Vec::new(); targets.len()];
    for raw in records {
        let Ok(rec) = TapeRecordRef::decode(raw) else {
            continue;
        };
        if rec.kind != RecordKind::Decision {
            continue;
        }
        let n = rec.copy_features_into(&mut obs);
        obs[n..].fill(0.0);
        for (i, (_, t)) in targets.iter().enumerate() {
            if let Some(y) = t.read(&rec) {
                feats[i].extend_from_slice(&obs);
                ys[i].push(y);
            }
        }
    }
    for (i, (cap, _)) in targets.iter().enumerate() {
        report.extend(scan_target_leakage(cap, &feats[i], obs_dim, &ys[i], cfg));
    }
    report
}

/// (b) Flag implausibly perfect lockbox scores unless explicitly allowed.
#[must_use]
pub fn check_lockbox_scores(
    scores: &[CapabilityLockboxScore],
    cfg: &LeakageConfig,
) -> LeakageReport {
    let mut report = LeakageReport::default();
    for s in scores {
        if s.rows < cfg.min_rows || cfg.allowed(&s.capability) || !s.candidate.is_finite() {
            continue;
        }
        let implausible = match s.metric {
            EvalMetric::RocAuc | EvalMetric::Accuracy | EvalMetric::Spearman => {
                s.candidate >= cfg.suspicious_score
            }
            EvalMetric::Mae | EvalMetric::Rmse => s.candidate <= cfg.suspicious_error,
        };
        if implausible {
            report.findings.push(LeakFinding {
                capability: s.capability.clone(),
                kind: LeakKind::ImplausibleScore {
                    metric: s.metric.as_str(),
                    value: s.candidate,
                },
            });
        }
    }
    report
}

/// (c) Reject a codec that feeds any outcome-time slot to the model.
pub fn validate_codec_timing<C, Ctx>() -> Result<(), String>
where
    C: crate::guard::FeatureCodec<Ctx>,
{
    let mut report = LeakageReport::default();
    for (i, t) in C::SLOT_TIMING.iter().enumerate().take(C::OBS_DIM) {
        if *t == FieldTiming::OutcomeTime {
            report.findings.push(LeakFinding {
                capability: "<codec>".to_string(),
                kind: LeakKind::OutcomeFieldAsInput {
                    feature: i,
                    name: C::SLOT_NAMES.get(i).copied(),
                },
            });
        }
    }
    report.into_result()
}
