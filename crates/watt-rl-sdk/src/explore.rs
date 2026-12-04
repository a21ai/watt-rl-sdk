//! Logged-propensity exploration and off-policy evaluation from the tape (`v0.9.6`, Clip RL).
//!
//! Exploration only produces usable data when every explored decision's **propensity** (the
//! probability the serving policy gave the action it took) is known exactly. A hash-based
//! "15% exploration" does not provide that. [`ExplorationPolicy`] is a typed serving policy
//! (`softmax(logits / temperature)` mixed with `epsilon` uniform) whose propensity is a pure
//! function of the head's logits. So:
//!
//! 1. **Serve:** `let (action, p) = explore.sample(&logits, &mut rng);` and log the decision with
//!    `TapeRecordBuilder::logits(&logits)` and the action in `actions[slot]` (no new WT02 field:
//!    the propensity is recomputed from the logged logits and the policy's two numbers, which the
//!    project records in champion metadata / `DecisionGates`).
//! 2. **Evaluate a candidate offline:** [`off_policy_eval`] joins delayed rewards by
//!    `decision_seq`, recomputes the behavior propensity from the logged logits, steps the
//!    candidate on every decision, and returns clipped IPS and SNIPS estimates with LCBs.

use crate::eval::PolicyTapeEvaluator;
use crate::metrics::{ips_estimate, snips_estimate, OpeEstimate};
use crate::rng::Rng;
use crate::tape::{RecordKind, TapeRecordRef};

/// Maximum number of actions an [`ExplorationPolicy`] handles without allocating.
pub const EXPLORE_MAX_ACTIONS: usize = 64;

/// Typed serving/exploration policy over one discrete head (`v0.9.6`).
///
/// `pi(a) = (1 - epsilon) * softmax(logits / temperature)[a] + epsilon / n`, with
/// `temperature == 0` meaning greedy (argmax, ties to the lowest index).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExplorationPolicy {
    pub temperature: f32,
    pub epsilon: f32,
}

impl ExplorationPolicy {
    /// Deterministic argmax (a valid *target* policy; never a behavior policy for OPE).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            epsilon: 0.0,
        }
    }

    /// Argmax with `epsilon` uniform exploration (e.g. `0.15`).
    #[must_use]
    pub const fn epsilon_greedy(epsilon: f32) -> Self {
        Self {
            temperature: 0.0,
            epsilon,
        }
    }

    /// `softmax(logits / temperature)` sampling.
    #[must_use]
    pub const fn softmax(temperature: f32) -> Self {
        Self {
            temperature,
            epsilon: 0.0,
        }
    }

    #[must_use]
    pub const fn new(temperature: f32, epsilon: f32) -> Self {
        Self {
            temperature,
            epsilon,
        }
    }

    fn eps(&self) -> f32 {
        if self.epsilon.is_finite() {
            self.epsilon.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Write `pi(·)` for `logits` into `out[..logits.len()]` (`0` allocations). Returns the
    /// number of actions written (capped at [`EXPLORE_MAX_ACTIONS`] and `out.len()`).
    pub fn probs_into(&self, logits: &[f32], out: &mut [f32]) -> usize {
        let n = logits.len().min(out.len()).min(EXPLORE_MAX_ACTIONS);
        if n == 0 {
            return 0;
        }
        let out = &mut out[..n];
        let logits = &logits[..n];
        let greedy = !(self.temperature.is_finite() && self.temperature > 1e-6);
        if greedy {
            let mut best = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > logits[best] || !logits[best].is_finite() {
                    best = i;
                }
            }
            out.fill(0.0);
            out[best] = 1.0;
        } else {
            let inv_t = 1.0 / self.temperature;
            let max_v = logits
                .iter()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, |m, &v| m.max(v * inv_t));
            let mut sum = 0.0f32;
            for (o, &v) in out.iter_mut().zip(logits) {
                *o = if v.is_finite() && max_v.is_finite() {
                    (v * inv_t - max_v).exp()
                } else {
                    0.0
                };
                sum += *o;
            }
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                for o in out.iter_mut() {
                    *o *= inv;
                }
            } else {
                out.fill(1.0 / n as f32);
            }
        }
        let eps = self.eps();
        if eps > 0.0 {
            let u = eps / n as f32;
            for o in out.iter_mut() {
                *o = (1.0 - eps).mul_add(*o, u);
            }
        }
        n
    }

    /// Exact probability this policy gives `action` under `logits` (`0` allocations).
    #[must_use]
    pub fn propensity(&self, logits: &[f32], action: usize) -> f32 {
        let mut buf = [0.0f32; EXPLORE_MAX_ACTIONS];
        let n = self.probs_into(logits, &mut buf);
        if action < n {
            buf[action]
        } else {
            0.0
        }
    }

    /// Sample an action and return `(action, exact_propensity)` (`0` allocations).
    pub fn sample(&self, logits: &[f32], rng: &mut Rng) -> (usize, f32) {
        let mut buf = [0.0f32; EXPLORE_MAX_ACTIONS];
        let n = self.probs_into(logits, &mut buf);
        if n == 0 {
            return (0, 1.0);
        }
        let target = rng.next_f32();
        let mut acc = 0.0f32;
        for (i, &p) in buf[..n].iter().enumerate() {
            acc += p;
            if target < acc {
                return (i, p);
            }
        }
        let last = (0..n).rev().find(|&i| buf[i] > 0.0).unwrap_or(n - 1);
        (last, buf[last])
    }
}

/// Result of [`off_policy_eval`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OffPolicyReport {
    pub ips: OpeEstimate,
    pub snips: OpeEstimate,
    /// Mean logged reward (the behavior policy's own on-policy value).
    pub behavior_value: f32,
    /// Decisions with a joined reward, logged logits, and a logged action.
    pub usable: usize,
    /// Decisions skipped because they had no logged logits/action (not exploration-logged).
    pub missing_logs: usize,
}

/// Settings for [`off_policy_eval`] (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffPolicyConfig {
    /// Candidate head to evaluate.
    pub head_idx: usize,
    /// The [`ExplorationPolicy`] that served the logged decisions; the behavior propensity is
    /// recomputed from each record's logged logits.
    pub behavior: ExplorationPolicy,
    /// How the candidate would act on its own head logits (e.g. `greedy()`).
    pub target: ExplorationPolicy,
    /// Index in `actions` that holds the served action.
    pub action_slot: usize,
    /// Importance-weight clip (e.g. `10.0`).
    pub max_weight: f32,
    /// z-score for the LCBs (e.g. `1.96`).
    pub z_score: f32,
}

impl OffPolicyConfig {
    #[must_use]
    pub const fn new(behavior: ExplorationPolicy, target: ExplorationPolicy) -> Self {
        Self {
            head_idx: 0,
            behavior,
            target,
            action_slot: 0,
            max_weight: 10.0,
            z_score: 1.96,
        }
    }
}

/// Off-policy value of a candidate head on logged exploration data (`v0.9.6`).
///
/// Every decision steps the candidate (recurrent context matches serving); only decisions with
/// a reward joined by `decision_seq` and logged logits + action count.
pub fn off_policy_eval(
    candidate: &mut PolicyTapeEvaluator,
    records: &[&[u8]],
    cfg: &OffPolicyConfig,
) -> OffPolicyReport {
    let OffPolicyConfig {
        head_idx,
        behavior,
        target,
        action_slot,
        max_weight,
        z_score,
    } = *cfg;
    let mut rewards_by_seq = std::collections::HashMap::with_capacity(records.len() / 2);
    for raw in records {
        if let Ok(r) = TapeRecordRef::decode(raw) {
            if r.kind == RecordKind::Reward {
                if let Some(seq) = r.correlated_decision_seq() {
                    *rewards_by_seq.entry(seq).or_insert(0.0f32) += r.reward;
                }
            }
        }
    }
    let mut rewards = Vec::with_capacity(records.len() / 2);
    let mut pi_t = Vec::with_capacity(records.len() / 2);
    let mut mu_b = Vec::with_capacity(records.len() / 2);
    let mut missing_logs = 0usize;
    let mut logged = [0.0f32; EXPLORE_MAX_ACTIONS];
    for raw in records {
        let Ok(rec) = TapeRecordRef::decode(raw) else {
            continue;
        };
        if rec.kind != RecordKind::Decision {
            continue;
        }
        let mut target_p = f32::NAN;
        let action = rec.action(action_slot);
        let stepped = candidate.step_record_heads(&rec, |h, out| {
            if h == head_idx {
                if let Some(a) = action {
                    target_p = usize::try_from(a).map_or(0.0, |a| target.propensity(out, a));
                }
            }
        });
        if stepped.is_err() {
            continue;
        }
        let Some(reward) = rec
            .decision_seq()
            .and_then(|s| rewards_by_seq.get(&s).copied())
        else {
            continue;
        };
        let n_logits = rec.copy_logits_into(&mut logged);
        let (Some(a), true) = (action, n_logits > 0) else {
            missing_logs += 1;
            continue;
        };
        let Ok(a) = usize::try_from(a) else {
            missing_logs += 1;
            continue;
        };
        rewards.push(reward);
        pi_t.push(target_p);
        mu_b.push(behavior.propensity(&logged[..n_logits], a));
    }
    let behavior_value = if rewards.is_empty() {
        0.0
    } else {
        rewards.iter().sum::<f32>() / rewards.len() as f32
    };
    OffPolicyReport {
        ips: ips_estimate(&rewards, &pi_t, &mu_b, max_weight, z_score),
        snips: snips_estimate(&rewards, &pi_t, &mu_b, max_weight, z_score),
        behavior_value,
        usable: rewards.len(),
        missing_logs,
    }
}
