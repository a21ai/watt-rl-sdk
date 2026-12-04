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
        let idx_lo = if mid_lo < z_lo {
            mid_lo
        } else {
            mid_lo + z_len
        };
        let idx_hi = if mid_hi < z_lo {
            mid_hi
        } else {
            mid_hi + z_len
        };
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

/// Default per-record entity key for [`PolicyTapeEvaluator`]: `(tenant_id, stream_id)`.
#[inline]
#[must_use]
pub fn tenant_stream_entity_key(rec: &crate::tape::TapeRecordRef<'_>) -> u64 {
    (u64::from(rec.tenant_id) << 16) | u64::from(rec.stream_id)
}

/// Load-once, one-pass policy evaluator over `WT02` lockbox tapes (`v0.9.6`).
///
/// Scoring a `WRL6`/`WRL7`/`DeltaNet`/`WST1` champion on a lockbox used to be written per
/// record (re-loading the checkpoint, re-allocating a state, or replaying history inside the
/// score closure), which ran at a few hundred records/s. This evaluator:
///
/// - parses the checkpoint **once** ([`Self::from_bytes_verified`]),
/// - keeps one recurrent [`crate::runtime::RuntimeState`] per entity (default key
///   [`tenant_stream_entity_key`]) and advances it on **every** decision in tape order, so
///   recurrent context matches live serving,
/// - reuses its join map, obs/logits buffers, and return buffer across calls, so a repeat
///   evaluation over a tape whose entities were already seen performs **0 heap allocations**.
pub struct PolicyTapeEvaluator {
    policy: crate::runtime::RuntimePolicy,
    budget: crate::runtime::ComputeBudget,
    head_idx: usize,
    entity_key: fn(&crate::tape::TapeRecordRef<'_>) -> u64,
    slots: std::collections::HashMap<u64, usize>,
    states: Vec<crate::runtime::RuntimeState>,
    obs: Vec<f32>,
    logits: Vec<f32>,
    rewards_by_seq: std::collections::HashMap<u64, f32>,
    returns: Vec<f32>,
}

impl PolicyTapeEvaluator {
    /// Wrap an already-loaded policy.
    #[must_use]
    pub fn new(
        policy: crate::runtime::RuntimePolicy,
        budget: crate::runtime::ComputeBudget,
    ) -> Self {
        let in_dim = policy.input_dim();
        let out_dim = (0..policy.num_heads())
            .filter_map(|h| policy.head_output_dim(h))
            .max()
            .unwrap_or(1)
            .max(1);
        Self {
            policy,
            budget,
            head_idx: 0,
            entity_key: tenant_stream_entity_key,
            slots: std::collections::HashMap::new(),
            states: Vec::new(),
            obs: vec![0.0; in_dim],
            logits: vec![0.0; out_dim],
            rewards_by_seq: std::collections::HashMap::new(),
            returns: Vec::new(),
        }
    }

    /// Parse and verify a checkpoint once (see [`crate::runtime::RuntimePolicy::from_bytes_verified`]).
    pub fn from_bytes_verified(
        bytes: &[u8],
        expected_schema_hash: u64,
        expected_in_dim: usize,
        budget: crate::runtime::ComputeBudget,
    ) -> Result<Self, crate::policy::PolicyError> {
        let (policy, _) = crate::runtime::RuntimePolicy::from_bytes_verified(
            bytes,
            expected_schema_hash,
            expected_in_dim,
            false,
        )?;
        Ok(Self::new(policy, budget))
    }

    /// Score head `head_idx` instead of head 0.
    #[must_use]
    pub fn with_head(mut self, head_idx: usize) -> Self {
        self.head_idx = head_idx;
        self
    }

    /// Override how records map to recurrent entities (e.g. by a feature-encoded entity id).
    #[must_use]
    pub fn with_entity_key(mut self, key: fn(&crate::tape::TapeRecordRef<'_>) -> u64) -> Self {
        self.entity_key = key;
        self
    }

    /// Pre-size internal maps for `entities` entities and `decisions` decisions per tape.
    #[must_use]
    pub fn with_capacity(mut self, entities: usize, decisions: usize) -> Self {
        self.slots.reserve(entities);
        self.states.reserve(entities);
        self.rewards_by_seq.reserve(decisions);
        self.returns.reserve(decisions);
        self
    }

    /// The wrapped policy.
    #[must_use]
    pub const fn policy(&self) -> &crate::runtime::RuntimePolicy {
        &self.policy
    }

    /// Number of distinct entities seen so far.
    #[must_use]
    pub fn entities(&self) -> usize {
        self.states.len()
    }

    /// Reset every entity's recurrent state to zero without freeing it (`0` allocations).
    pub fn reset_states(&mut self) {
        for st in &mut self.states {
            st.reset();
        }
    }

    /// Advance the entity of `rec` by one step and return `(value, head logits)`.
    ///
    /// Allocates only the first time an entity is seen. Missing trailing features are zero-filled.
    pub fn step_record(
        &mut self,
        rec: &crate::tape::TapeRecordRef<'_>,
    ) -> Result<(f32, &[f32]), crate::policy::PolicyError> {
        let slot = self.slot_for(rec);
        let n = rec.copy_features_into(&mut self.obs);
        self.obs[n..].fill(0.0);
        let dim = self
            .policy
            .head_output_dim(self.head_idx)
            .unwrap_or(0)
            .min(self.logits.len());
        let (value, _) = self.policy.step_head(
            self.head_idx,
            &self.obs,
            &mut self.states[slot],
            self.budget,
            &mut self.logits,
        )?;
        Ok((value, &self.logits[..dim]))
    }

    /// Advance the entity of `rec` by one step and call `f(head_idx, head_output)` for every
    /// head (`0` allocations after the entity is first seen). Returns the value estimate.
    pub fn step_record_heads<F>(
        &mut self,
        rec: &crate::tape::TapeRecordRef<'_>,
        mut f: F,
    ) -> Result<f32, crate::policy::PolicyError>
    where
        F: FnMut(usize, &[f32]),
    {
        let slot = self.slot_for(rec);
        let n = rec.copy_features_into(&mut self.obs);
        self.obs[n..].fill(0.0);
        let dim0 = self.policy.output_dim().min(self.logits.len());
        let (value, _) = self.policy.step_vector(
            &self.obs,
            &mut self.states[slot],
            self.budget,
            &mut self.logits,
        )?;
        f(0, &self.logits[..dim0]);
        for h in 1..self.policy.num_heads() {
            let dim = self
                .policy
                .head_output_dim(h)
                .unwrap_or(0)
                .min(self.logits.len());
            if self
                .policy
                .head_logits(h, &self.states[slot], &mut self.logits[..dim])
                .is_ok()
            {
                f(h, &self.logits[..dim]);
            }
        }
        Ok(value)
    }

    fn slot_for(&mut self, rec: &crate::tape::TapeRecordRef<'_>) -> usize {
        let key = (self.entity_key)(rec);
        if let Some(&s) = self.slots.get(&key) {
            return s;
        }
        let s = self.states.len();
        self.states.push(self.policy.new_state(1));
        self.slots.insert(key, s);
        s
    }

    /// One-pass correlated lockbox evaluation.
    ///
    /// Joins `Reward` records onto `Decision` records by `decision_seq` (like
    /// [`Wt02LockboxEvaluator::evaluate_correlated`]), steps the policy on **every** decision in
    /// tape order, and calls `score_fn(&decision, head_logits, value, joined_reward)` for matched
    /// decisions. Decisions that fail to step count as unmatched.
    pub fn evaluate_correlated<'a, F>(
        &mut self,
        records: &[&'a [u8]],
        trim_top_k: usize,
        mut score_fn: F,
    ) -> CorrelatedEvalReport
    where
        F: FnMut(&crate::tape::TapeRecordRef<'a>, &[f32], f32, f32) -> f32,
    {
        use crate::tape::{RecordKind, TapeRecordRef};

        self.rewards_by_seq.clear();
        self.returns.clear();
        let mut rewards_seen = 0usize;
        for raw in records {
            let Ok(rec) = TapeRecordRef::decode(raw) else {
                continue;
            };
            if rec.kind == RecordKind::Reward {
                rewards_seen += 1;
                if let Some(seq) = rec.correlated_decision_seq() {
                    *self.rewards_by_seq.entry(seq).or_insert(0.0) += rec.reward;
                }
            }
        }

        let mut decisions_seen = 0usize;
        let mut unmatched_decisions = 0usize;
        for raw in records {
            let Ok(rec) = TapeRecordRef::decode(raw) else {
                continue;
            };
            if rec.kind != RecordKind::Decision {
                continue;
            }
            decisions_seen += 1;
            let joined = rec
                .decision_seq()
                .and_then(|seq| self.rewards_by_seq.get(&seq).copied());
            let Ok((value, logits)) = self.step_record(&rec) else {
                unmatched_decisions += 1;
                continue;
            };
            match joined {
                Some(r) => {
                    let score = score_fn(&rec, logits, value, r);
                    self.returns.push(score);
                }
                None => unmatched_decisions += 1,
            }
        }

        let matched_decisions = self.returns.len();
        let summary = summarize_episodes_in_place(&mut self.returns, trim_top_k);
        CorrelatedEvalReport {
            summary,
            decisions_seen,
            rewards_seen,
            matched_decisions,
            unmatched_decisions,
        }
    }
}

/// Lockbox metric for one capability (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalMetric {
    /// Binary ROC-AUC (labels `>= 0.5` are positive). Higher is better.
    RocAuc,
    /// Mean absolute error. Lower is better.
    Mae,
    /// Root mean squared error. Lower is better.
    Rmse,
    /// Fraction of `round(pred) == round(label)`. Higher is better.
    Accuracy,
    /// Spearman rank correlation (tie-aware) for rank/value heads. Higher is better.
    Spearman,
    /// Best F2 over all thresholds (row level). Higher is better.
    BestF2,
    /// ROC-AUC per entity: the entity's max score vs whether any of its rows is positive.
    /// Higher is better.
    EntityRocAuc,
    /// Alerting quality: per entity, the first row whose score crosses the threshold "fires".
    /// A fire within ±1 row of the entity's first positive row is a true positive, any other
    /// fire a false positive, a positive entity without a correct fire a false negative. Best
    /// F2 over thresholds `0.05..=0.95` (step `0.05`). Higher is better.
    FirstFireF2,
}

impl EvalMetric {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RocAuc => "roc_auc",
            Self::Mae => "mae",
            Self::Rmse => "rmse",
            Self::Accuracy => "accuracy",
            Self::Spearman => "spearman",
            Self::BestF2 => "best_f2",
            Self::EntityRocAuc => "entity_roc_auc",
            Self::FirstFireF2 => "first_fire_f2",
        }
    }

    /// Parse [`Self::as_str`] names (plus the aliases `turn_roc_auc`, `auc`,
    /// `conv_roc_auc`/`conversation_roc_auc`, `f2`).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "roc_auc" | "turn_roc_auc" | "auc" => Self::RocAuc,
            "mae" => Self::Mae,
            "rmse" => Self::Rmse,
            "accuracy" => Self::Accuracy,
            "spearman" => Self::Spearman,
            "best_f2" | "f2" => Self::BestF2,
            "entity_roc_auc" | "conv_roc_auc" | "conversation_roc_auc" => Self::EntityRocAuc,
            "first_fire_f2" => Self::FirstFireF2,
            _ => return None,
        })
    }

    /// `true` for an implausibly perfect score (label leakage suspected): at least
    /// `cfg.suspicious_score` for scores, at most `cfg.suspicious_error` for errors.
    #[must_use]
    pub fn is_implausible(self, score: f64, cfg: &crate::leakage::LeakageConfig) -> bool {
        match self.direction() {
            crate::lineage::MetricDirection::HigherIsBetter => score >= cfg.suspicious_score,
            crate::lineage::MetricDirection::LowerIsBetter => score <= cfg.suspicious_error,
        }
    }

    /// `true` when the metric needs entity ids ([`Self::compute_grouped`]).
    #[must_use]
    pub const fn is_grouped(self) -> bool {
        matches!(self, Self::EntityRocAuc | Self::FirstFireF2)
    }

    #[must_use]
    pub const fn direction(self) -> crate::lineage::MetricDirection {
        match self {
            Self::RocAuc
            | Self::Accuracy
            | Self::Spearman
            | Self::BestF2
            | Self::EntityRocAuc
            | Self::FirstFireF2 => crate::lineage::MetricDirection::HigherIsBetter,
            Self::Mae | Self::Rmse => crate::lineage::MetricDirection::LowerIsBetter,
        }
    }

    /// Compute the metric over paired `(prediction, label)` rows (non-finite rows skipped).
    /// Grouped metrics treat every row as its own entity; use [`Self::compute_grouped`].
    #[must_use]
    pub fn compute(self, preds: &[f32], labels: &[f32]) -> f64 {
        if self.is_grouped() {
            let ids: Vec<u64> = (0..preds.len() as u64).collect();
            return self.compute_grouped(preds, labels, &ids);
        }
        let rows = preds
            .iter()
            .zip(labels)
            .filter(|(p, l)| p.is_finite() && l.is_finite());
        match self {
            Self::RocAuc => {
                let (p, l): (Vec<f32>, Vec<bool>) = rows.map(|(&p, &l)| (p, l >= 0.5)).unzip();
                f64::from(crate::metrics::roc_auc(&p, &l))
            }
            Self::Spearman => {
                let (p, l): (Vec<f32>, Vec<f32>) = rows.map(|(&p, &l)| (p, l)).unzip();
                spearman(&p, &l)
            }
            Self::BestF2 => {
                let (p, l): (Vec<f32>, Vec<bool>) = rows.map(|(&p, &l)| (p, l >= 0.5)).unzip();
                f64::from(crate::metrics::best_f_beta(&p, &l, 2.0).f_beta)
            }
            Self::EntityRocAuc | Self::FirstFireF2 => unreachable!("grouped"),
            Self::Mae | Self::Rmse | Self::Accuracy => {
                let mut n = 0usize;
                let mut acc = 0.0f64;
                for (&p, &l) in rows {
                    n += 1;
                    let d = f64::from(p) - f64::from(l);
                    acc += match self {
                        Self::Mae => d.abs(),
                        Self::Rmse => d * d,
                        _ => f64::from(u8::from(p.round() == l.round())),
                    };
                }
                if n == 0 {
                    return f64::NAN;
                }
                let m = acc / n as f64;
                if self == Self::Rmse {
                    m.sqrt()
                } else {
                    m
                }
            }
        }
    }
}

impl EvalMetric {
    /// Compute over rows in time order with each row's entity id (row metrics ignore ids).
    #[must_use]
    pub fn compute_grouped(self, preds: &[f32], labels: &[f32], entities: &[u64]) -> f64 {
        if !self.is_grouped() {
            return self.compute(preds, labels);
        }
        let n = preds.len().min(labels.len()).min(entities.len());
        // Group row indices per entity, keeping time order.
        let mut slot: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for i in 0..n {
            if !preds[i].is_finite() || !labels[i].is_finite() {
                continue;
            }
            let g = *slot.entry(entities[i]).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[g].push(i);
        }
        match self {
            Self::EntityRocAuc => {
                let (p, l): (Vec<f32>, Vec<bool>) = groups
                    .iter()
                    .map(|g| {
                        let mx = g
                            .iter()
                            .map(|&i| preds[i])
                            .fold(f32::NEG_INFINITY, f32::max);
                        (mx, g.iter().any(|&i| labels[i] >= 0.5))
                    })
                    .unzip();
                f64::from(crate::metrics::roc_auc(&p, &l))
            }
            _ => {
                let mut best = 0.0f64;
                for step in 1..=19 {
                    let t = step as f32 * 0.05;
                    let (mut tp, mut fp, mut fneg) = (0u64, 0u64, 0u64);
                    for g in &groups {
                        let first_pos = g.iter().position(|&i| labels[i] >= 0.5);
                        let fire = g.iter().position(|&i| preds[i] >= t);
                        match (first_pos, fire) {
                            (Some(p), Some(f)) if f.abs_diff(p) <= 1 => tp += 1,
                            (Some(_), Some(_)) => {
                                fp += 1;
                                fneg += 1;
                            }
                            (Some(_), None) => fneg += 1,
                            (None, Some(_)) => fp += 1,
                            (None, None) => {}
                        }
                    }
                    let denom = 5 * tp + 4 * fneg + fp;
                    if denom > 0 {
                        best = best.max(5.0 * tp as f64 / denom as f64);
                    }
                }
                best
            }
        }
    }
}

/// Where a [`HeadBinding`] reads a record's ground truth.
#[derive(Debug, Clone, Copy)]
pub enum LabelSource {
    /// WT02 action `idx` (the Dataset builder's label slot; `-1` = masked).
    Action(usize),
    /// Continuous target `idx` (`NaN` = masked).
    ContTarget(usize),
    /// Any function of the record.
    Fn(fn(&crate::tape::TapeRecordRef<'_>) -> Option<f32>),
}

impl LabelSource {
    #[inline]
    #[must_use]
    pub fn read(self, rec: &crate::tape::TapeRecordRef<'_>) -> Option<f32> {
        match self {
            Self::Action(i) => rec.action(i).filter(|a| *a >= 0).map(|a| a as f32),
            Self::ContTarget(i) => rec.cont_target(i).filter(|y| y.is_finite()),
            Self::Fn(f) => f(rec),
        }
    }
}

/// Probability of class 1 from a head's raw output: softmax over 2 logits, sigmoid of 1.
#[inline]
#[must_use]
pub fn binary_prob(out: &[f32]) -> f32 {
    match out {
        [z] => 1.0 / (1.0 + (-z).exp()),
        [a, b, ..] => 1.0 / (1.0 + (a - b).exp()),
        [] => f32::NAN,
    }
}

/// Binds one model head to a capability for [`score_capabilities`] (`v0.9.6`).
#[derive(Debug, Clone)]
pub struct HeadBinding {
    pub capability: String,
    pub head_idx: usize,
    pub metric: EvalMetric,
    /// Ground-truth label for a record (`None` = record not labelled for this capability).
    pub label: LabelSource,
    /// Scalar prediction from the head's raw output.
    pub pred: fn(&[f32]) -> f32,
}

/// The decision path that ships today, scored on the same lockbox rows (`v0.9.6`).
///
/// Implement it for whatever decides in production now (rule parser, old model, hand-tuned
/// blend), so promotion is measured against what actually ships.
pub trait LiveDecisionBaseline {
    /// Name recorded in the ledger (e.g. `"rule_parser_v3"`).
    fn name(&self) -> &str;
    /// Prediction for `capability` on `rec`, in the same units as the model's prediction.
    fn predict(&mut self, capability: &str, rec: &crate::tape::TapeRecordRef<'_>) -> Option<f32>;
}

/// Per-capability result of [`score_capabilities`].
#[derive(Debug, Clone, PartialEq)]
pub struct CapabilityLockboxScore {
    pub capability: String,
    pub metric: EvalMetric,
    pub rows: usize,
    pub candidate: f64,
    /// `(baseline name, score)` of the live decision path on the same rows.
    pub live_baseline: Option<(String, f64)>,
    /// `true` when the candidate is implausibly perfect (AUC/accuracy/Spearman `>= 0.995` or
    /// error `<= 1e-6` on `>= 50` rows, [`crate::leakage::LeakageConfig`] defaults): check for
    /// label leakage before trusting it. [`crate::autoloop::ChampionStore::promote_generation`]
    /// refuses flagged evals unless explicitly allowed.
    pub leak_suspected: bool,
    /// Content hash of the lockbox records scored (ledger v2; see [`crate::elo`]).
    pub lockbox_hash: u64,
}

impl CapabilityLockboxScore {
    /// Convert into a [`crate::fleet::CapabilityEval`] for
    /// [`crate::autoloop::ChampionStore::promote_generation`].
    #[must_use]
    pub fn to_capability_eval(&self) -> crate::fleet::CapabilityEval {
        let mut ev = crate::fleet::CapabilityEval::new(&self.capability, self.candidate);
        if let Some((name, score)) = &self.live_baseline {
            ev = ev.with_live_baseline(name, *score);
        }
        ev.leak_suspected = self.leak_suspected;
        ev.lockbox_hash = Some(self.lockbox_hash);
        ev
    }
}

/// Score every bound head of `evaluator` **and** the live decision path on the same lockbox
/// rows in one pass (`v0.9.6`). Every record steps the model (recurrent context matches
/// serving); only records with a label for a capability count toward it.
pub fn score_capabilities(
    evaluator: &mut PolicyTapeEvaluator,
    records: &[&[u8]],
    heads: &[HeadBinding],
    mut live_baseline: Option<&mut dyn LiveDecisionBaseline>,
) -> Vec<CapabilityLockboxScore> {
    let k = heads.len();
    let mut preds: Vec<Vec<f32>> = vec![Vec::with_capacity(records.len()); k];
    let mut base: Vec<Vec<f32>> = vec![Vec::with_capacity(records.len()); k];
    let mut labels: Vec<Vec<f32>> = vec![Vec::with_capacity(records.len()); k];
    let mut ents: Vec<Vec<u64>> = vec![Vec::with_capacity(records.len()); k];
    let mut row_pred = vec![f32::NAN; k];
    for raw in records {
        let Ok(rec) = crate::tape::TapeRecordRef::decode(raw) else {
            continue;
        };
        row_pred.fill(f32::NAN);
        let stepped = evaluator.step_record_heads(&rec, |h, out| {
            for (i, b) in heads.iter().enumerate() {
                if b.head_idx == h {
                    row_pred[i] = (b.pred)(out);
                }
            }
        });
        if stepped.is_err() {
            continue;
        }
        let ent = (evaluator.entity_key)(&rec);
        for (i, b) in heads.iter().enumerate() {
            let Some(y) = b.label.read(&rec) else {
                continue;
            };
            labels[i].push(y);
            ents[i].push(ent);
            preds[i].push(row_pred[i]);
            let bp = live_baseline
                .as_deref_mut()
                .and_then(|lb| lb.predict(&b.capability, &rec))
                .unwrap_or(f32::NAN);
            base[i].push(bp);
        }
    }
    let base_name = live_baseline.as_ref().map(|lb| lb.name().to_string());
    let mut content = crate::elo::LockboxHasher::new();
    for raw in records {
        content.record(raw);
    }
    heads
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let candidate = b.metric.compute_grouped(&preds[i], &labels[i], &ents[i]);
            let rows = labels[i].len();
            let lc = crate::leakage::LeakageConfig::default();
            let leak_suspected = rows >= lc.min_rows && b.metric.is_implausible(candidate, &lc);
            CapabilityLockboxScore {
                capability: b.capability.clone(),
                metric: b.metric,
                rows,
                candidate,
                live_baseline: base_name.as_ref().map(|n| {
                    (
                        n.clone(),
                        b.metric.compute_grouped(&base[i], &labels[i], &ents[i]),
                    )
                }),
                leak_suspected,
                lockbox_hash: {
                    let mut h = content;
                    h.split_def(&format!(
                        "{}|head={}|{:?}",
                        b.capability, b.head_idx, b.metric
                    ));
                    h.finish()
                },
            }
        })
        .collect()
}

fn average_ranks(v: &[f32]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_unstable_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut ranks = vec![0.0f64; v.len()];
    let mut i = 0usize;
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && v[idx[j]] == v[idx[i]] {
            j += 1;
        }
        let r = (i + j + 1) as f64 / 2.0;
        for &k in &idx[i..j] {
            ranks[k] = r;
        }
        i = j;
    }
    ranks
}

/// Tie-aware Spearman rank correlation (`NaN` for fewer than 2 rows or zero variance).
fn spearman(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return f64::NAN;
    }
    let ra = average_ranks(&a[..n]);
    let rb = average_ranks(&b[..n]);
    let mean = (n as f64 + 1.0) / 2.0;
    let (mut cov, mut va, mut vb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in ra.iter().zip(&rb) {
        cov += (x - mean) * (y - mean);
        va += (x - mean) * (x - mean);
        vb += (y - mean) * (y - mean);
    }
    if va <= 0.0 || vb <= 0.0 {
        return f64::NAN;
    }
    cov / (va.sqrt() * vb.sqrt())
}
