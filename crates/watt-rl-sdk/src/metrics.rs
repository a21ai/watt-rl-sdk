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
pub fn confusion_at_threshold(scores: &[f32], labels: &[bool], threshold: f32) -> ConfusionMatrix {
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
    let mut pairs: Vec<(f32, bool)> = Vec::with_capacity(n);
    let mut total_pos = 0u64;
    let mut total_neg = 0u64;
    for (&s, &y) in scores[..n].iter().zip(&labels[..n]) {
        if s.is_finite() {
            pairs.push((s, y));
            if y {
                total_pos += 1;
            } else {
                total_neg += 1;
            }
        }
    }
    if total_pos == 0 || total_neg == 0 {
        return 0.5;
    }
    // Sort ascending by score.
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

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
    let mut pairs: Vec<(f32, bool)> = Vec::with_capacity(n);
    let mut total_pos = 0u64;
    for (&s, &y) in scores[..n].iter().zip(&labels[..n]) {
        if s.is_finite() {
            pairs.push((s, y));
            if y {
                total_pos += 1;
            }
        }
    }
    if pairs.is_empty() {
        return BestFBeta::default();
    }
    // Sort descending so sweeping left-to-right adds one tie-group at a time to predicted positives.
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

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
    let mut finite: Vec<f32> = Vec::with_capacity(values.len());
    for &v in values {
        if v.is_finite() {
            finite.push(v);
        }
    }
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

impl From<&crate::capability::ArmReadinessConfig> for LcbGate {
    #[inline]
    fn from(cfg: &crate::capability::ArmReadinessConfig) -> Self {
        Self {
            min_samples: cfg.min_outcomes,
            z_score: cfg.z_score,
            min_mean: cfg.min_mean_reward,
            min_lcb: cfg.min_lcb_reward,
        }
    }
}

impl From<crate::capability::ArmReadinessConfig> for LcbGate {
    #[inline]
    fn from(cfg: crate::capability::ArmReadinessConfig) -> Self {
        Self::from(&cfg)
    }
}

/// Off-Policy Evaluation (OPE) estimate with clipped importance weights, Kish effective sample
/// size, standard error, and conservative lower confidence bound (`0` allocations).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpeEstimate {
    pub estimate: f32,
    pub std_err: f32,
    pub lcb: f32,
    /// Kish effective sample size `(sum w)^2 / sum(w^2)`.
    pub eff_sample_size: f32,
    pub n: usize,
}

/// Clipped Inverse Propensity Scoring (IPS) off-policy value estimator (`0` allocations).
#[must_use]
pub fn ips_estimate(
    rewards: &[f32],
    target_probs: &[f32],
    behavior_probs: &[f32],
    max_weight: f32,
    z_score: f32,
) -> OpeEstimate {
    let n = rewards
        .len()
        .min(target_probs.len())
        .min(behavior_probs.len());
    if n == 0 {
        return OpeEstimate::default();
    }
    let w_cap = max_weight.max(1.0);
    let mut count = 0usize;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut w_sq_sum = 0.0f64;

    for ((&r, &pi), &mu) in rewards[..n]
        .iter()
        .zip(&target_probs[..n])
        .zip(&behavior_probs[..n])
    {
        if !(r.is_finite() && pi.is_finite() && mu.is_finite() && mu > 1e-9 && pi >= 0.0) {
            continue;
        }
        let w = f64::from((pi / mu).clamp(0.0, w_cap));
        let x = w * f64::from(r);
        count += 1;
        let d = x - mean;
        mean += d / (count as f64);
        m2 += d * (x - mean);
        w_sum += w;
        w_sq_sum += w * w;
    }
    if count == 0 {
        return OpeEstimate::default();
    }
    let se = if count > 1 {
        ((m2 / ((count - 1) as f64)).max(0.0) / (count as f64)).sqrt()
    } else {
        0.0
    };
    let ess = if w_sq_sum > 1e-12 {
        (w_sum * w_sum / w_sq_sum) as f32
    } else {
        0.0
    };
    let lcb = (mean - f64::from(z_score.max(0.0)) * se) as f32;
    OpeEstimate {
        estimate: mean as f32,
        std_err: se as f32,
        lcb,
        eff_sample_size: ess,
        n: count,
    }
}

/// Self-Normalized IPS (SNIPS) off-policy value estimator (`0` allocations; lower variance than IPS).
#[must_use]
pub fn snips_estimate(
    rewards: &[f32],
    target_probs: &[f32],
    behavior_probs: &[f32],
    max_weight: f32,
    z_score: f32,
) -> OpeEstimate {
    let n = rewards
        .len()
        .min(target_probs.len())
        .min(behavior_probs.len());
    if n == 0 {
        return OpeEstimate::default();
    }
    let w_cap = max_weight.max(1.0);
    let mut count = 0usize;
    let mut w_sum = 0.0f64;
    let mut w_sq_sum = 0.0f64;
    let mut wr_sum = 0.0f64;
    let mut w2r_sum = 0.0f64;
    let mut w2r2_sum = 0.0f64;
    // Single-pass SNIPS + delta-method variance:
    // sum(w^2 * (r - est)^2) == sum(w^2 * r^2) - 2*est*sum(w^2 * r) + est^2*sum(w^2).
    for ((&r, &pi), &mu) in rewards[..n]
        .iter()
        .zip(&target_probs[..n])
        .zip(&behavior_probs[..n])
    {
        if !(r.is_finite() && pi.is_finite() && mu.is_finite() && mu > 1e-9 && pi >= 0.0) {
            continue;
        }
        let w = f64::from((pi / mu).clamp(0.0, w_cap));
        let rf = f64::from(r);
        let w2 = w * w;
        let w2r = w2 * rf;
        count += 1;
        w_sum += w;
        w_sq_sum += w2;
        wr_sum = w.mul_add(rf, wr_sum);
        w2r_sum += w2r;
        w2r2_sum = w2r.mul_add(rf, w2r2_sum);
    }
    if count == 0 || w_sum <= 1e-12 {
        return OpeEstimate::default();
    }
    let est = wr_sum / w_sum;
    let var_num = (w2r2_sum - 2.0 * est * w2r_sum + est * est * w_sq_sum).max(0.0);
    let se = (var_num / (w_sum * w_sum)).sqrt();
    let ess = if w_sq_sum > 1e-12 {
        (w_sum * w_sum / w_sq_sum) as f32
    } else {
        0.0
    };
    OpeEstimate {
        estimate: est as f32,
        std_err: se as f32,
        lcb: (est - f64::from(z_score.max(0.0)) * se) as f32,
        eff_sample_size: ess,
        n: count,
    }
}

/// Doubly-Robust (DR) off-policy value estimator (`0` allocations):
/// `v_target[i] + w_i * (reward[i] - q_taken[i])`. Unbiased if EITHER the behavior propensities
/// OR the critic model `(q_taken, v_target)` is accurate.
#[must_use]
pub fn doubly_robust_estimate(
    rewards: &[f32],
    target_probs: &[f32],
    behavior_probs: &[f32],
    q_taken: &[f32],
    v_target: &[f32],
    max_weight: f32,
    z_score: f32,
) -> OpeEstimate {
    let n = rewards
        .len()
        .min(target_probs.len())
        .min(behavior_probs.len())
        .min(q_taken.len())
        .min(v_target.len());
    if n == 0 {
        return OpeEstimate::default();
    }
    let w_cap = max_weight.max(1.0);
    let mut count = 0usize;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut w_sq_sum = 0.0f64;

    for i in 0..n {
        let (r, pi, mu, q, v) = (
            rewards[i],
            target_probs[i],
            behavior_probs[i],
            q_taken[i],
            v_target[i],
        );
        if !(r.is_finite()
            && pi.is_finite()
            && mu.is_finite()
            && q.is_finite()
            && v.is_finite()
            && mu > 1e-9
            && pi >= 0.0)
        {
            continue;
        }
        let w = f64::from((pi / mu).clamp(0.0, w_cap));
        let x = f64::from(v) + w * (f64::from(r) - f64::from(q));
        count += 1;
        let d = x - mean;
        mean += d / (count as f64);
        m2 += d * (x - mean);
        w_sum += w;
        w_sq_sum += w * w;
    }
    if count == 0 {
        return OpeEstimate::default();
    }
    let se = if count > 1 {
        ((m2 / ((count - 1) as f64)).max(0.0) / (count as f64)).sqrt()
    } else {
        0.0
    };
    let ess = if w_sq_sum > 1e-12 {
        (w_sum * w_sum / w_sq_sum) as f32
    } else {
        0.0
    };
    OpeEstimate {
        estimate: mean as f32,
        std_err: se as f32,
        lcb: (mean - f64::from(z_score.max(0.0)) * se) as f32,
        eff_sample_size: ess,
        n: count,
    }
}

/// Expected Calibration Error (ECE) over `num_bins` (`1..=16`, `0` heap allocations).
#[must_use]
pub fn expected_calibration_error(probs: &[f32], labels: &[bool], num_bins: usize) -> f32 {
    let n = probs.len().min(labels.len());
    let bins = num_bins.clamp(1, 16);
    if n == 0 {
        return 0.0;
    }
    let mut counts = [0u64; 16];
    let mut prob_sums = [0.0f64; 16];
    let mut acc_sums = [0.0f64; 16];
    let mut total = 0u64;

    for (&p, &y) in probs[..n].iter().zip(&labels[..n]) {
        if !p.is_finite() {
            continue;
        }
        let pc = p.clamp(0.0, 1.0);
        let idx = ((pc * bins as f32) as usize).min(bins - 1);
        counts[idx] += 1;
        prob_sums[idx] += f64::from(pc);
        if y {
            acc_sums[idx] += 1.0;
        }
        total += 1;
    }
    if total == 0 {
        return 0.0;
    }
    let mut ece = 0.0f64;
    for b in 0..bins {
        if counts[b] > 0 {
            ece += (acc_sums[b] - prob_sums[b]).abs();
        }
    }
    (ece / (total as f64)) as f32
}

/// Fit scalar temperature `T` in `[0.05, 10.0]` minimizing binary cross-entropy NLL of
/// `sigmoid(logit / T)` via deterministic golden-section search (`0` heap allocations).
#[must_use]
pub fn fit_temperature(logits: &[f32], labels: &[bool]) -> f32 {
    let n = logits.len().min(labels.len());
    if n == 0 {
        return 1.0;
    }
    let nll = |temp: f64| -> f64 {
        let inv_t = 1.0 / temp;
        let mut loss = 0.0f64;
        let mut cnt = 0usize;
        for (&z, &y) in logits[..n].iter().zip(&labels[..n]) {
            if !z.is_finite() {
                continue;
            }
            let x = f64::from(z) * inv_t;
            // Stable softplus: ln(1 + exp(x)) - y * x
            let sp = if x > 0.0 {
                x + (-x).exp().ln_1p()
            } else {
                x.exp().ln_1p()
            };
            loss += if y { sp - x } else { sp };
            cnt += 1;
        }
        if cnt == 0 {
            0.0
        } else {
            loss / (cnt as f64)
        }
    };

    // Golden-section search in log-temperature space for scale-invariant precision.
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let mut lo = 0.05f64.ln();
    let mut hi = 10.0f64.ln();
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = nll(c.exp());
    let mut fd = nll(d.exp());
    for _ in 0..32 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = nll(c.exp());
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = nll(d.exp());
        }
    }
    ((0.5 * (lo + hi)).exp() as f32).clamp(0.05, 10.0)
}

/// Causal baseline subtracted by [`RollingCausalResidualizer`] (`v0.9.6`). Every variant only
/// sees strictly prior observations.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CausalBaseline {
    /// Mean of the last `window` observations (the `v0.9.5` behavior).
    #[default]
    RollingMean,
    /// Median of the last `window` observations (robust to spikes).
    RollingMedian,
    /// Exponentially weighted mean with smoothing `alpha` in `(0, 1]` (window ignored).
    Ewma { alpha: f32 },
    /// The most recent prior observation (naive persistence forecast).
    LastValue,
    /// The observation exactly `lag` steps ago (seasonal naive, e.g. `lag = 7` for daily rows
    /// with a weekly cycle); falls back to the rolling mean until `lag` rows were seen.
    /// `window` is raised to at least `lag`.
    SeasonalLag { lag: usize },
    /// A fixed constant (e.g. a known long-run mean or `0.0` to disable residualization).
    Fixed(f32),
}

/// Strictly causal rolling baseline residualizer (`0` heap allocations after construction).
///
/// For every chronological target `y_t`, returns `y_t - baseline(y_{<t})` where the baseline is
/// chosen by [`CausalBaseline`] (default: rolling mean), so training never leaks future targets.
#[derive(Debug, Clone)]
pub struct RollingCausalResidualizer {
    ring: Vec<f32>,
    pos: usize,
    count: usize,
    sum: f64,
    kind: CausalBaseline,
    ewma: Option<f32>,
    last: Option<f32>,
    scratch: Vec<f32>,
}

impl RollingCausalResidualizer {
    /// Allocate a fixed-window causal rolling-mean residualizer (`window` clamped to `>= 1`).
    #[must_use]
    pub fn new(window: usize) -> Self {
        Self::with_baseline(window, CausalBaseline::RollingMean)
    }

    /// Allocate a residualizer with an explicit [`CausalBaseline`] (`v0.9.6`).
    #[must_use]
    pub fn with_baseline(window: usize, kind: CausalBaseline) -> Self {
        let cap = match kind {
            CausalBaseline::SeasonalLag { lag } => window.max(lag).max(1),
            _ => window.max(1),
        };
        let scratch = if matches!(kind, CausalBaseline::RollingMedian) {
            vec![0.0f32; cap]
        } else {
            Vec::new()
        };
        Self {
            ring: vec![0.0f32; cap],
            pos: 0,
            count: 0,
            sum: 0.0,
            kind,
            ewma: None,
            last: None,
            scratch,
        }
    }

    #[inline]
    #[must_use]
    pub fn window(&self) -> usize {
        self.ring.len()
    }

    #[inline]
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Configured baseline kind.
    #[inline]
    #[must_use]
    pub const fn baseline_kind(&self) -> CausalBaseline {
        self.kind
    }

    #[inline]
    fn rolling_mean(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            (self.sum / (self.count as f64)) as f32
        }
    }

    /// Current causal baseline over strictly prior observations (`0.0` before the first sample
    /// for data-driven kinds; `0` heap allocations).
    #[must_use]
    pub fn baseline(&self) -> f32 {
        match self.kind {
            CausalBaseline::RollingMean | CausalBaseline::RollingMedian => self.rolling_mean(),
            CausalBaseline::Ewma { .. } => self.ewma.unwrap_or(0.0),
            CausalBaseline::LastValue => self.last.unwrap_or(0.0),
            CausalBaseline::SeasonalLag { lag } => {
                let cap = self.ring.len();
                if lag >= 1 && self.count >= lag {
                    self.ring[(self.pos + cap - lag) % cap]
                } else {
                    self.rolling_mean()
                }
            }
            CausalBaseline::Fixed(v) => v,
        }
    }

    fn current_baseline(&mut self) -> f32 {
        if !matches!(self.kind, CausalBaseline::RollingMedian) || self.count == 0 {
            return self.baseline();
        }
        let n = self.count;
        let buf = &mut self.scratch[..n];
        buf.copy_from_slice(&self.ring[..n]);
        let mid = n / 2;
        let (_, &mut hi, _) = buf.select_nth_unstable_by(mid, f32::total_cmp);
        if n % 2 == 1 {
            hi
        } else {
            let lo = buf[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            0.5 * (lo + hi)
        }
    }

    /// Reset history to empty (`0` heap allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.pos = 0;
        self.count = 0;
        self.sum = 0.0;
        self.ewma = None;
        self.last = None;
    }

    /// Compute leak-free `(residual, causal_baseline)` for `target`, then push `target` into the
    /// history (`0` heap allocations). Non-finite targets yield `(0.0, baseline)` without
    /// polluting the history.
    #[inline]
    pub fn residualize_and_observe(&mut self, target: f32) -> (f32, f32) {
        let base = self.current_baseline();
        if !target.is_finite() {
            return (0.0, base);
        }
        let residual = target - base;
        let cap = self.ring.len();
        if self.count == cap {
            self.sum -= f64::from(self.ring[self.pos]);
        } else {
            self.count += 1;
        }
        self.ring[self.pos] = target;
        self.sum += f64::from(target);
        self.pos += 1;
        if self.pos == cap {
            self.pos = 0;
        }
        if let CausalBaseline::Ewma { alpha } = self.kind {
            let a = if alpha.is_finite() {
                alpha.clamp(1e-6, 1.0)
            } else {
                1.0
            };
            self.ewma = Some(match self.ewma {
                Some(prev) => a.mul_add(target - prev, prev),
                None => target,
            });
        }
        self.last = Some(target);
        (residual, base)
    }

    /// Residualize a chronological slice of targets into `residuals_out` (`0` heap allocations).
    #[inline]
    pub fn residualize_slice_into(&mut self, targets: &[f32], residuals_out: &mut [f32]) -> usize {
        let n = targets.len().min(residuals_out.len());
        for (&t, dst) in targets[..n].iter().zip(residuals_out[..n].iter_mut()) {
            *dst = self.residualize_and_observe(t).0;
        }
        n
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

        // 5. Off-policy evaluation (IPS / SNIPS / DR)
        let rews = [1.0f32, 2.0, 1.5, 2.5, 1.0, 2.0, 1.5, 2.5];
        let pi = [0.5f32; 8];
        let mu = [0.5f32; 8];
        let ips = ips_estimate(&rews, &pi, &mu, 10.0, 1.96);
        let snips = snips_estimate(&rews, &pi, &mu, 10.0, 1.96);
        let dr = doubly_robust_estimate(&rews, &pi, &mu, &[1.75; 8], &[1.75; 8], 10.0, 1.96);
        assert!((ips.estimate - 1.75).abs() < 1e-5);
        assert!((snips.estimate - 1.75).abs() < 1e-5);
        assert!((dr.estimate - 1.75).abs() < 1e-5);
        assert!((ips.eff_sample_size - 8.0).abs() < 1e-4);

        // 6. Calibration (ECE + temperature scaling)
        let ece = expected_calibration_error(&[0.9, 0.9, 0.1, 0.1], &[true, true, false, false], 5);
        assert!(ece < 0.15);
        // Overconfident logits -> fitted T > 1.0
        let t_fit = fit_temperature(
            &[6.0, 6.0, 6.0, -6.0, -6.0, -6.0, 6.0, -6.0],
            &[true, true, false, false, false, true, true, false],
        );
        assert!(
            t_fit > 1.5,
            "expected T > 1.5 for overconfident logits, got {t_fit}"
        );

        // 7. From<&ArmReadinessConfig> / From<ArmReadinessConfig> for LcbGate
        let arm_cfg = crate::capability::ArmReadinessConfig {
            min_outcomes: 32,
            min_mean_reward: 0.15,
            min_lcb_reward: 0.04,
            z_score: 1.645,
        };
        let gate_ref = LcbGate::from(&arm_cfg);
        assert_eq!(gate_ref.min_samples, 32);
        assert!((gate_ref.min_mean - 0.15).abs() < 1e-6);
        assert!((gate_ref.min_lcb - 0.04).abs() < 1e-6);
        assert!((gate_ref.z_score - 1.645).abs() < 1e-6);
        let gate_owned = LcbGate::from(arm_cfg);
        assert_eq!(gate_owned, gate_ref);

        // 8. RollingCausalResidualizer (strictly causal, zero target leakage)
        let mut rez = RollingCausalResidualizer::new(3);
        let (r0, b0) = rez.residualize_and_observe(10.0);
        assert!((b0 - 0.0).abs() < 1e-6 && (r0 - 10.0).abs() < 1e-6);
        let (r1, b1) = rez.residualize_and_observe(20.0);
        assert!((b1 - 10.0).abs() < 1e-6 && (r1 - 10.0).abs() < 1e-6);
        let (r2, b2) = rez.residualize_and_observe(30.0);
        assert!((b2 - 15.0).abs() < 1e-6 && (r2 - 15.0).abs() < 1e-6);
        let (r3, b3) = rez.residualize_and_observe(40.0);
        assert!((b3 - 20.0).abs() < 1e-6 && (r3 - 20.0).abs() < 1e-6);
        // Window=3 evicted 10.0 -> mean(20,30,40) = 30.0
        let (r4, b4) = rez.residualize_and_observe(30.0);
        assert!((b4 - 30.0).abs() < 1e-6 && r4.abs() < 1e-6);
    }
}
