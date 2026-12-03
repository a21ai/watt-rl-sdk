//! Zero-dependency, `#![forbid(unsafe_code)]` Lockbox Evaluation Metrics & Statistical
//! Lower-Confidence-Bound Promotion Gate (`watt_rl_sdk::metrics`, `v0.9.0`).
//!
//! Shared across ASG Glass, Shreddy's Tacos, Clip RL, Quant, and Mission Control so every
//! vertical computes identical, bug-free lockbox classification, regression, and promotion
//! statistics:
//! - [`roc_auc`]: exact tie-aware Mann-Whitney / trapezoidal ROC-AUC (`O(N log N)`).
//! - [`ConfusionMatrix`] & [`confusion_at_threshold`]: TP / FP / TN / FN + precision / recall / F-beta.
//! - [`best_f_beta`]: exact `O(N log N)` sweep over candidate thresholds maximizing `F_beta`.
//! - [`trimmed_mean`]: outlier-resistant top-`k` / symmetric trimmed mean.
//! - [`LcbGate`] & [`LcbGateVerdict`]: unified Bitter-Lesson statistical promotion gate
//!   (`mean - z * std / sqrt(n) >= min_lcb` + safety invariants) replacing ad-hoc threshold heuristics.

/// Binary classification confusion matrix at one score threshold.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConfusionMatrix {
    pub tp: u64,
    pub fp: u64,
    pub tn: u64,
    pub fn_: u64,
}

impl ConfusionMatrix {
    #[inline]
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.tp + self.fp + self.tn + self.fn_
    }

    #[inline]
    #[must_use]
    pub fn precision(&self) -> f32 {
        let denom = self.tp + self.fp;
        if denom == 0 {
            0.0
        } else {
            (self.tp as f64 / denom as f64) as f32
        }
    }

    #[inline]
    #[must_use]
    pub fn recall(&self) -> f32 {
        let denom = self.tp + self.fn_;
        if denom == 0 {
            0.0
        } else {
            (self.tp as f64 / denom as f64) as f32
        }
    }

    /// `F_beta = (1 + beta^2) * TP / ((1 + beta^2) * TP + beta^2 * FN + FP)`.
    #[inline]
    #[must_use]
    pub fn f_beta(&self, beta: f32) -> f32 {
        if !beta.is_finite() || beta <= 0.0 {
            return 0.0;
        }
        let b2 = f64::from(beta) * f64::from(beta);
        let tp = self.tp as f64;
        let denom = (1.0 + b2) * tp + b2 * (self.fn_ as f64) + (self.fp as f64);
        if denom <= 0.0 {
            0.0
        } else {
            (((1.0 + b2) * tp) / denom) as f32
        }
    }

    #[inline]
    #[must_use]
    pub fn accuracy(&self) -> f32 {
        let tot = self.total();
        if tot == 0 {
            0.0
        } else {
            ((self.tp + self.tn) as f64 / tot as f64) as f32
        }
    }
}

/// Compute [`ConfusionMatrix`] for `(scores, labels)` at `score >= threshold` (`0` allocations).
///
/// Non-finite scores are treated as negative predictions (`< threshold`).
#[inline]
#[must_use]
pub fn confusion_at_threshold(
    scores: &[f32],
    labels: &[bool],
    threshold: f32,
) -> ConfusionMatrix {
    let n = scores.len().min(labels.len());
    let mut cm = ConfusionMatrix::default();
    for (&s, &y) in scores[..n].iter().zip(&labels[..n]) {
        let pred = s.is_finite() && s >= threshold;
        match (pred, y) {
            (true, true) => cm.tp += 1,
            (true, false) => cm.fp += 1,
            (false, false) => cm.tn += 1,
            (false, true) => cm.fn_ += 1,
        }
    }
    cm
}

/// Exact tie-aware ROC-AUC (`O(N log N)`) for binary `(scores, labels)`.
///
/// Returns `0.5` when all labels are identical (no positive or no negative examples) or input
/// is empty. Non-finite scores are ignored.
#[must_use]
pub fn roc_auc(scores: &[f32], labels: &[bool]) -> f32 {
    let n = scores.len().min(labels.len());
    if n == 0 {
        return 0.5;
    }
    let mut pairs: Vec<(f32, bool)> = scores[..n]
        .iter()
        .copied()
        .zip(labels[..n].iter().copied())
        .filter(|(s, _)| s.is_finite())
        .collect();
    if pairs.is_empty() {
        return 0.5;
    }
    // Sort ascending by score.
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut total_pos = 0u64;
    let mut total_neg = 0u64;
    for &(_, y) in &pairs {
        if y {
            total_pos += 1;
        } else {
            total_neg += 1;
        }
    }
    if total_pos == 0 || total_neg == 0 {
        return 0.5;
    }

    // Mann-Whitney U with exact mid-rank handling for tied scores.
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let s = pairs[i].0;
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == s {
            j += 1;
        }
        // 1-based average rank for ties in [i..j): ((i + 1) + j) / 2.0
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        let mut pos_in_tie = 0u64;
        for &(_, y) in &pairs[i..j] {
            if y {
                pos_in_tie += 1;
            }
        }
        rank_sum_pos += avg_rank * (pos_in_tie as f64);
        i = j;
    }

    let pos_f = total_pos as f64;
    let neg_f = total_neg as f64;
    let u = rank_sum_pos - 0.5 * pos_f * (pos_f + 1.0);
    (u / (pos_f * neg_f)).clamp(0.0, 1.0) as f32
}

/// Optimal threshold & [`ConfusionMatrix`] returned by [`best_f_beta`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BestFBeta {
    pub f_beta: f32,
    pub threshold: f32,
    pub confusion: ConfusionMatrix,
}

/// Find the threshold in `(scores, labels)` maximizing `F_beta` (e.g. `beta = 2.0` for recall-heavy
/// alert/safety heads, `beta = 1.0` for balanced F1) in `O(N log N)`.
#[must_use]
pub fn best_f_beta(scores: &[f32], labels: &[bool], beta: f32) -> BestFBeta {
    let n = scores.len().min(labels.len());
    if n == 0 || !beta.is_finite() || beta <= 0.0 {
        return BestFBeta::default();
    }
    let mut pairs: Vec<(f32, bool)> = scores[..n]
        .iter()
        .copied()
        .zip(labels[..n].iter().copied())
        .filter(|(s, _)| s.is_finite())
        .collect();
    if pairs.is_empty() {
        return BestFBeta::default();
    }
    // Sort descending so sweeping left-to-right adds one tie-group at a time to predicted positives.
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let total_pos: u64 = pairs.iter().filter(|&&(_, y)| y).count() as u64;
    let total_neg: u64 = (pairs.len() as u64) - total_pos;
    if total_pos == 0 {
        return BestFBeta {
            f_beta: 0.0,
            threshold: pairs[0].0 + 1.0,
            confusion: ConfusionMatrix {
                tp: 0,
                fp: 0,
                tn: total_neg,
                fn_: 0,
            },
        };
    }

    let mut tp = 0u64;
    let mut fp = 0u64;
    let mut best = BestFBeta {
        f_beta: -1.0,
        threshold: pairs[0].0,
        confusion: ConfusionMatrix::default(),
    };

    let mut i = 0usize;
    while i < pairs.len() {
        let th = pairs[i].0;
        let mut j = i;
        while j < pairs.len() && pairs[j].0 == th {
            if pairs[j].1 {
                tp += 1;
            } else {
                fp += 1;
            }
            j += 1;
        }
        let cm = ConfusionMatrix {
            tp,
            fp,
            tn: total_neg - fp,
            fn_: total_pos - tp,
        };
        let score = cm.f_beta(beta);
        if score > best.f_beta {
            best = BestFBeta {
                f_beta: score,
                threshold: th,
                confusion: cm,
            };
        }
        i = j;
    }
    best
}

/// Outlier-resistant trimmed mean dropping the top `trim_top_k` largest finite values
/// (mirrors `EvalSummary::trimmed_mean_top_k` as a standalone zero-dep primitive).
#[must_use]
pub fn trimmed_mean(values: &[f32], trim_top_k: usize) -> f32 {
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_unstable_by(f32::total_cmp);
    let keep = finite.len().saturating_sub(trim_top_k).max(1);
    let sum: f64 = finite[..keep].iter().map(|&v| f64::from(v)).sum();
    (sum / (keep as f64)) as f32
}

/// Unified Bitter-Lesson statistical Lower-Confidence-Bound (LCB) promotion gate (`v0.9.0`).
///
/// Replaces ad-hoc threshold heuristics across lockbox champion promotion, capability auto-arm
/// readiness, and paired candidate-vs-incumbent evaluations:
/// `passes ⇔ n >= min_samples && mean >= min_mean && (mean - z_score * std / sqrt(n)) >= min_lcb`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LcbGate {
    pub min_samples: u64,
    pub z_score: f32,
    pub min_mean: f32,
    pub min_lcb: f32,
}

impl Default for LcbGate {
    fn default() -> Self {
        Self {
            min_samples: 30,
            z_score: 1.96,
            min_mean: 0.0,
            min_lcb: 0.0,
        }
    }
}

/// Structured verdict returned by [`LcbGate::evaluate_samples`] / [`LcbGate::evaluate_paired`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LcbGateVerdict {
    pub passed: bool,
    pub samples: u64,
    pub mean: f32,
    pub std_dev: f32,
    pub lcb: f32,
    pub reason: &'static str,
}

impl LcbGate {
    #[inline]
    #[must_use]
    pub const fn new(min_samples: u64, z_score: f32, min_lcb: f32) -> Self {
        Self {
            min_samples,
            z_score,
            min_mean: min_lcb,
            min_lcb,
        }
    }

    /// Evaluate a slice of scalar outcomes/deltas (`0` allocations).
    #[must_use]
    pub fn evaluate_samples(&self, samples: &[f32]) -> LcbGateVerdict {
        let mut count = 0u64;
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        for &v in samples {
            if !v.is_finite() {
                continue;
            }
            let x = f64::from(v);
            count += 1;
            let d = x - mean;
            mean += d / (count as f64);
            m2 += d * (x - mean);
        }
        self.evaluate_summary(count, mean, m2)
    }

    /// Evaluate paired `(candidate[i] - incumbent[i])` deltas (`0` allocations) — the gold-standard
    /// variance-reduced lockbox promotion test.
    #[must_use]
    pub fn evaluate_paired(&self, candidate: &[f32], incumbent: &[f32]) -> LcbGateVerdict {
        let n = candidate.len().min(incumbent.len());
        let mut count = 0u64;
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        for (&c, &b) in candidate[..n].iter().zip(&incumbent[..n]) {
            if !(c.is_finite() && b.is_finite()) {
                continue;
            }
            let x = f64::from(c) - f64::from(b);
            count += 1;
            let d = x - mean;
            mean += d / (count as f64);
            m2 += d * (x - mean);
        }
        self.evaluate_summary(count, mean, m2)
    }

    #[inline]
    fn evaluate_summary(&self, count: u64, mean: f64, m2: f64) -> LcbGateVerdict {
        let mean_f = mean as f32;
        if count < self.min_samples.max(2) {
            return LcbGateVerdict {
                passed: false,
                samples: count,
                mean: mean_f,
                std_dev: 0.0,
                lcb: f32::NEG_INFINITY,
                reason: "insufficient_samples",
            };
        }
        let std_dev = ((m2 / ((count - 1) as f64)).max(0.0)).sqrt();
        let se = std_dev / (count as f64).sqrt();
        let lcb = (mean - f64::from(self.z_score.max(0.0)) * se) as f32;
        if mean_f < self.min_mean {
            return LcbGateVerdict {
                passed: false,
                samples: count,
                mean: mean_f,
                std_dev: std_dev as f32,
                lcb,
                reason: "mean_below_threshold",
            };
        }
        if lcb < self.min_lcb {
            return LcbGateVerdict {
                passed: false,
                samples: count,
                mean: mean_f,
                std_dev: std_dev as f32,
                lcb,
                reason: "lcb_below_threshold",
            };
        }
        LcbGateVerdict {
            passed: true,
            samples: count,
            mean: mean_f,
            std_dev: std_dev as f32,
            lcb,
            reason: "passed",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roc_auc_f_beta_confusion_trimmed_mean_and_lcb_gate() {
        // 1. Perfect separation -> AUC = 1.0, ties handled cleanly
        let scores = [0.9, 0.8, 0.4, 0.1];
        let labels = [true, true, false, false];
        assert!((roc_auc(&scores, &labels) - 1.0).abs() < 1e-6);

        // Exact tie -> AUC = 0.5
        assert!((roc_auc(&[0.5, 0.5], &[true, false]) - 0.5).abs() < 1e-6);

        // 2. Confusion matrix + F2 sweep
        let cm = confusion_at_threshold(&scores, &labels, 0.5);
        assert_eq!((cm.tp, cm.fp, cm.tn, cm.fn_), (2, 0, 2, 0));
        assert!((cm.f_beta(2.0) - 1.0).abs() < 1e-6);

        let best = best_f_beta(&[0.9, 0.6, 0.5, 0.2], &[true, false, true, false], 2.0);
        assert!(best.f_beta > 0.90);
        assert_eq!(best.threshold, 0.5);
        assert_eq!(best.confusion.tp, 2);

        // 3. Trimmed mean drops outlier
        assert!((trimmed_mean(&[1.0, 2.0, 3.0, 1000.0], 1) - 2.0).abs() < 1e-6);

        // 4. Unified LcbGate (paired candidate vs incumbent)
        let gate = LcbGate::new(10, 1.96, 0.05);
        let cand = [1.2f32; 12];
        let inc = [1.0f32; 12];
        let v = gate.evaluate_paired(&cand, &inc);
        assert!(v.passed);
        assert!((v.mean - 0.2).abs() < 1e-5);
        assert!((v.lcb - 0.2).abs() < 1e-5);

        // Noisy candidate -> fails LCB
        let noisy_cand = [2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0];
        let noisy_inc = [0.9f32; 10];
        let v_noisy = gate.evaluate_paired(&noisy_cand, &noisy_inc);
        assert!(!v_noisy.passed);
        assert_eq!(v_noisy.reason, "lcb_below_threshold");
    }
}
