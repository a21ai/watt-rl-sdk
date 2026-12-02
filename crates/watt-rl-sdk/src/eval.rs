//! Zero-dependency deterministic anti-gaming evaluation harness for RL policies.
//!
//! Protects every Watt RL vertical against simulator loopholes, stochastic-vs-deterministic
//! serving divergence, and single-episode outlier reward hacking by computing:
//! - `mean_return` and `median_return`
//! - `trimmed_mean_top_k`: mean return after dropping the top `k` best episodes
//! - `median_active_return`: median across episodes with non-zero activity (`|r| > 1e-9`)
//! - `max_drawdown`: peak-to-trough equity drawdown across the episode return sequence
//! - `latency_decay_ok`: verifies smooth alpha decay under `1..=8`-tick execution latency shifts

/// Summary statistics from a deterministic policy evaluation run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalSummary {
    pub num_episodes: usize,
    pub num_active: usize,
    pub mean_return: f32,
    pub median_return: f32,
    pub median_active_return: f32,
    pub trimmed_mean_top_k: f32,
    pub win_rate: f32,
    pub active_rate: f32,
    pub max_drawdown: f32,
    pub worst_episode: f32,
    pub best_episode: f32,
}

impl EvalSummary {
    /// Returns `true` if mean, top-`k` trimmed mean, and median active return are all strictly
    /// positive and `max_drawdown <= max_allowed_drawdown`.
    #[inline]
    #[must_use]
    pub fn passes_lockbox_gate(&self, min_active_rate: f32, max_allowed_drawdown: f32) -> bool {
        self.num_episodes > 0
            && self.mean_return > 0.0
            && self.trimmed_mean_top_k > 0.0
            && self.median_active_return > 0.0
            && self.active_rate >= min_active_rate
            && self.max_drawdown <= max_allowed_drawdown
    }
}

/// Compute anti-gaming evaluation metrics over `returns` (allocates a temporary sort buffer).
#[must_use]
pub fn summarize_episodes(returns: &[f32], trim_top_k: usize) -> EvalSummary {
    let mut buf = returns.to_vec();
    summarize_episodes_in_place(&mut buf, trim_top_k)
}

/// Compute anti-gaming evaluation metrics in-place (`0` heap allocations; sorts `returns` ascending).
///
/// Computes chronological `max_drawdown` BEFORE sorting `returns`.
#[must_use]
pub fn summarize_episodes_in_place(returns: &mut [f32], trim_top_k: usize) -> EvalSummary {
    let n = returns.len();
    if n == 0 {
        return EvalSummary {
            num_episodes: 0,
            num_active: 0,
            mean_return: 0.0,
            median_return: 0.0,
            median_active_return: 0.0,
            trimmed_mean_top_k: 0.0,
            win_rate: 0.0,
            active_rate: 0.0,
            max_drawdown: 0.0,
            worst_episode: 0.0,
            best_episode: 0.0,
        };
    }

    // 1. Chronological equity curve & max drawdown + basic counts before sorting.
    let mut eq = 0.0f64;
    let mut peak = 0.0f64;
    let mut max_dd = 0.0f64;
    let mut sum = 0.0f64;
    let mut wins = 0usize;
    let mut active = 0usize;
    for r in returns.iter_mut() {
        if !r.is_finite() {
            *r = 0.0;
        }
        let v = f64::from(*r);
        sum += v;
        eq += v;
        if eq > peak {
            peak = eq;
        }
        let dd = peak - eq;
        if dd > max_dd {
            max_dd = dd;
        }
        if *r > 0.0 {
            wins += 1;
        }
        if r.abs() > 1e-9 {
            active += 1;
        }
    }

    // 2. Sort ascending (0 allocations via unstable sort on primitives).
    returns.sort_unstable_by(f32::total_cmp);

    let median_return = if n % 2 == 1 {
        returns[n / 2]
    } else {
        0.5 * (returns[n / 2 - 1] + returns[n / 2])
    };

    // 3. Trimmed mean excluding top `k` best episodes (catches 1-3 outlier reward hacking).
    //    When `trim_top_k <= n / 2`, subtract the `n - keep` trimmed tail from `sum` in O(k)
    //    instead of re-summing `keep` elements in O(N).
    let keep = n.saturating_sub(trim_top_k).max(1);
    let trimmed_sum: f64 = if n - keep <= keep {
        let tail_sum: f64 = returns[keep..].iter().map(|&v| f64::from(v)).sum();
        sum - tail_sum
    } else {
        returns[..keep].iter().map(|&v| f64::from(v)).sum()
    };
    let trimmed_mean_top_k = (trimmed_sum / (keep as f64)) as f32;

    // 4. Median across active episodes (`|r| > 1e-9`) in O(log N) via binary search on the
    //    already-sorted slice (inactive elements `[-1e-9, 1e-9]` form one contiguous band).
    let median_active_return = if active == 0 {
        0.0
    } else {
        let z_lo = returns.partition_point(|&r| r < -1e-9);
        let z_hi = z_lo + returns[z_lo..].partition_point(|&r| r <= 1e-9);
        let z_len = z_hi - z_lo;
        let mid_lo = (active - 1) / 2;
        let mid_hi = active / 2;
        let idx_lo = if mid_lo < z_lo { mid_lo } else { mid_lo + z_len };
        let idx_hi = if mid_hi < z_lo { mid_hi } else { mid_hi + z_len };
        0.5 * (returns[idx_lo] + returns[idx_hi])
    };

    EvalSummary {
        num_episodes: n,
        num_active: active,
        mean_return: (sum / (n as f64)) as f32,
        median_return,
        median_active_return,
        trimmed_mean_top_k,
        win_rate: (wins as f32) / (n as f32),
        active_rate: (active as f32) / (n as f32),
        max_drawdown: max_dd as f32,
        worst_episode: returns[0],
        best_episode: returns[n - 1],
    }
}

/// Latency-shift anti-leak check (`0` allocations).
///
/// Given `(delay_ticks, trimmed_mean_return)` pairs, returns `true` when alpha remains
/// strictly positive through `min_positive_delay` ticks (catching lookahead / same-tick
/// simulator exploits that collapse immediately at `delay = 1`).
#[inline]
#[must_use]
pub fn latency_decay_ok(returns_by_delay: &[(usize, f32)], min_positive_delay: usize) -> bool {
    let mut checked = false;
    for &(delay, ret) in returns_by_delay {
        if delay <= min_positive_delay {
            checked = true;
            if !(ret.is_finite() && ret > 0.0) {
                return false;
            }
        }
    }
    checked
}

/// Audit report returned by [`Wt02LockboxEvaluator::evaluate_correlated`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrelatedEvalReport {
    pub summary: EvalSummary,
    pub decisions_seen: usize,
    pub rewards_seen: usize,
    pub matched_decisions: usize,
    pub unmatched_decisions: usize,
}

/// Strictly sequence-correlated `WT02` lockbox evaluator (`v0.7.4`).
///
/// Joins `RecordKind::Reward` records onto `RecordKind::Decision` records **strictly by
/// `decision_seq`** (`TapeRecordRef::correlated_decision_seq` ↔ `TapeRecordRef::decision_seq`
/// or `TapeKey::seq`), eliminating array-index mismatch bugs when rewards arrive out of order
/// or some decisions never receive delayed rewards.
pub struct Wt02LockboxEvaluator;

impl Wt02LockboxEvaluator {
    /// Evaluate raw `WT02` records (e.g. from `Wt02ShardReader`) by joining `RecordKind::Reward`
    /// onto `RecordKind::Decision` strictly by embedded `decision_seq` (`HAS_DECISION_SEQ`).
    ///
    /// For every matched `(decision_record, joined_reward)` pair, invokes `score_fn(&rec, joined_reward)`
    /// to obtain the candidate's scalar return and summarizes all returns with `trim_top_k`.
    pub fn evaluate_correlated<'a, F>(
        records: &[&'a [u8]],
        trim_top_k: usize,
        mut score_fn: F,
    ) -> CorrelatedEvalReport
    where
        F: FnMut(&crate::tape::TapeRecordRef<'a>, f32) -> f32,
    {
        use crate::tape::{RecordKind, TapeRecordRef};
        use std::collections::HashMap;

        // Single-pass decode: collect rewards and decision views in ONE pass (50% fewer decodes).
        let mut rewards_by_seq: HashMap<u64, f32> = HashMap::with_capacity(records.len() / 2);
        let mut decisions: Vec<(Option<u64>, TapeRecordRef<'a>)> =
            Vec::with_capacity(records.len() / 2);
        let mut rewards_seen = 0usize;
        for raw in records {
            let Ok(rec) = TapeRecordRef::decode(raw) else {
                continue;
            };
            match rec.kind {
                RecordKind::Reward => {
                    rewards_seen += 1;
                    if let Some(seq) = rec.correlated_decision_seq() {
                        *rewards_by_seq.entry(seq).or_insert(0.0) += rec.reward;
                    }
                }
                RecordKind::Decision => {
                    decisions.push((rec.decision_seq(), rec));
                }
                _ => {}
            }
        }

        let decisions_seen = decisions.len();
        let mut unmatched_decisions = 0usize;
        let mut returns: Vec<f32> = Vec::with_capacity(decisions_seen);
        for (seq_opt, rec) in &decisions {
            let Some(seq) = seq_opt else {
                unmatched_decisions += 1;
                continue;
            };
            let Some(&joined_reward) = rewards_by_seq.get(seq) else {
                unmatched_decisions += 1;
                continue;
            };
            returns.push(score_fn(rec, joined_reward));
        }

        let matched_decisions = returns.len();
        let summary = summarize_episodes_in_place(&mut returns, trim_top_k);
        CorrelatedEvalReport {
            summary,
            decisions_seen,
            rewards_seen,
            matched_decisions,
            unmatched_decisions,
        }
    }

    /// Same as [`Self::evaluate_correlated`] for `(TapeKey, &[u8])` streams (e.g. RocksDB
    /// `CF_TAPE`), matching `RecordKind::Reward::correlated_decision_seq()` against either the
    /// record's embedded `decision_seq()` OR `key.seq()`.
    pub fn evaluate_keyed_correlated<'a, F>(
        entries: &[(crate::tape::TapeKey, &'a [u8])],
        trim_top_k: usize,
        mut score_fn: F,
    ) -> CorrelatedEvalReport
    where
        F: FnMut(&crate::tape::TapeRecordRef<'a>, f32) -> f32,
    {
        use crate::tape::{RecordKind, TapeRecordRef};
        use std::collections::HashMap;

        // Single-pass decode: collect rewards and decision views in ONE pass (50% fewer decodes).
        let mut rewards_by_seq: HashMap<u64, f32> = HashMap::with_capacity(entries.len() / 2);
        let mut decisions: Vec<(u64, TapeRecordRef<'a>)> = Vec::with_capacity(entries.len() / 2);
        let mut rewards_seen = 0usize;
        for &(key, raw) in entries {
            let Ok(rec) = TapeRecordRef::decode(raw) else {
                continue;
            };
            match rec.kind {
                RecordKind::Reward => {
                    rewards_seen += 1;
                    if let Some(seq) = rec.correlated_decision_seq() {
                        *rewards_by_seq.entry(seq).or_insert(0.0) += rec.reward;
                    }
                }
                RecordKind::Decision => {
                    let seq = rec.decision_seq().unwrap_or_else(|| key.seq());
                    decisions.push((seq, rec));
                }
                _ => {}
            }
        }

        let decisions_seen = decisions.len();
        let mut unmatched_decisions = 0usize;
        let mut returns: Vec<f32> = Vec::with_capacity(decisions_seen);
        for (seq, rec) in &decisions {
            let Some(&joined_reward) = rewards_by_seq.get(seq) else {
                unmatched_decisions += 1;
                continue;
            };
            returns.push(score_fn(rec, joined_reward));
        }

        let matched_decisions = returns.len();
        let summary = summarize_episodes_in_place(&mut returns, trim_top_k);
        CorrelatedEvalReport {
            summary,
            decisions_seen,
            rewards_seen,
            matched_decisions,
            unmatched_decisions,
        }
    }
}
