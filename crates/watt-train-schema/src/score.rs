//! Labels and lockbox scoring shared by `watt-train` (eval in the job) and the `watt-rl` CLI:
//! tape events seen through the spec's slot layout, per-head labels from the outcome
//! evaluator, the derived metrics, a paired bootstrap LCB and the leak guard.

use crate::outcome::{EventAccess, Query, ValueType};
use crate::spec::{EventSchema, FieldType, ProjectSpec};

/// A decoded tape event viewed through the spec's slot layout.
#[derive(Debug, Clone, Copy)]
pub struct SlotEvent<'a> {
    pub schema: &'a EventSchema,
    /// The tape's `stream_id`.
    pub kind: u16,
    pub ts_ms: i64,
    /// The tape's features (the derived slot).
    pub features: &'a [f32],
}

/// Inverse of the slot's `symlog`.
#[must_use]
pub fn symexp(y: f64) -> f64 {
    y.signum() * (y.abs().exp() - 1.0)
}

impl EventAccess for SlotEvent<'_> {
    fn kind(&self) -> &str {
        self.schema
            .kinds
            .get(usize::from(self.kind))
            .map_or("", String::as_str)
    }
    fn ts_ms(&self) -> i64 {
        self.ts_ms
    }
    fn category(&self, field: &str) -> Option<&str> {
        let f = self
            .schema
            .fields
            .iter()
            .find(|f| f.name == field && f.ty == FieldType::Category)?;
        let s = f.slot as usize;
        let w = &self.features.get(s..s + f.width as usize)?;
        let (i, v) = w.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        (*v > 0.5)
            .then(|| f.variants.get(i).map(String::as_str))
            .flatten()
    }
    fn number(&self, field: &str) -> Option<f64> {
        let f = self
            .schema
            .fields
            .iter()
            .find(|f| f.name == field && f.ty == FieldType::Number)?;
        self.features
            .get(f.slot as usize)
            .map(|y| symexp(f64::from(*y)))
            .filter(|v| v.is_finite())
    }
}

/// The label of an act head at one decision event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActLabel {
    /// Index into `ActDef::choices` of the choice taken.
    pub choice: u16,
    pub reward: f32,
    /// Probability the logging policy gave the taken choice (`1` for a deterministic rule).
    pub propensity: f32,
}

/// One head's labels for one entity's events.
#[derive(Debug, Clone, PartialEq)]
pub enum HeadLabels {
    Outcome(Vec<Option<f32>>),
    Act(Vec<Option<ActLabel>>),
}

/// A spec with its queries parsed once.
#[derive(Debug, Clone)]
pub struct CompiledSpec {
    pub spec: ProjectSpec,
    outcomes: Vec<Query>,
    rewards: Vec<Query>,
}

impl ProjectSpec {
    /// Validate and parse every query once.
    ///
    /// # Errors
    /// See [`ProjectSpec::validate`].
    pub fn compile(&self) -> Result<CompiledSpec, crate::SchemaError> {
        self.validate()?;
        let parse =
            |q: &str| Query::parse(q).map_err(|m| crate::SchemaError::new("spec", "outcomes", m));
        Ok(CompiledSpec {
            outcomes: self
                .outcomes
                .iter()
                .map(|o| parse(&o.query))
                .collect::<Result<_, _>>()?,
            rewards: self
                .acts
                .iter()
                .map(|a| parse(&a.reward))
                .collect::<Result<_, _>>()?,
            spec: self.clone(),
        })
    }
}

impl CompiledSpec {
    /// Value type of each outcome head (acts are separate).
    #[must_use]
    pub fn outcome_types(&self) -> Vec<ValueType> {
        self.outcomes.iter().map(Query::value_type).collect()
    }

    /// Labels of every head (outcomes then acts, [`ProjectSpec::head_names`] order) for one
    /// entity's events in stream order. `tape_end_ms` is the last timestamp the tape covers.
    #[must_use]
    pub fn labels(&self, events: &[SlotEvent<'_>], tape_end_ms: i64) -> Vec<HeadLabels> {
        let mut out = Vec::with_capacity(self.outcomes.len() + self.rewards.len());
        for q in &self.outcomes {
            let mut l = vec![None; events.len()];
            q.evaluate(events, tape_end_ms, &mut l);
            out.push(HeadLabels::Outcome(l));
        }
        for (a, q) in self.spec.acts.iter().zip(&self.rewards) {
            let mut r = vec![None; events.len()];
            q.evaluate(events, tape_end_ms, &mut r);
            let labels = events
                .iter()
                .zip(r)
                .map(|(e, reward)| {
                    if e.kind() != a.kind {
                        return None;
                    }
                    let taken = e.category(&a.field)?;
                    let choice = a.choices.iter().position(|c| c == taken)?;
                    let propensity = a
                        .propensity
                        .as_deref()
                        .and_then(|f| e.number(f))
                        .map_or(1.0, |p| p as f32);
                    Some(ActLabel {
                        choice: u16::try_from(choice).ok()?,
                        reward: reward?,
                        propensity,
                    })
                })
                .collect();
            out.push(HeadLabels::Act(labels));
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Metrics (higher is better)
// ---------------------------------------------------------------------------------------------

/// ROC-AUC with ties averaged (`0.5` when a class is missing).
#[must_use]
pub fn roc_auc(scores: &[f32], labels: &[bool]) -> f64 {
    let n = scores.len().min(labels.len());
    let mut idx: Vec<usize> = (0..n).filter(|&i| scores[i].is_finite()).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let (mut rank_sum, mut pos) = (0.0f64, 0u64);
    let mut i = 0usize;
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && scores[idx[j]] == scores[idx[i]] {
            j += 1;
        }
        let avg = (i + j + 1) as f64 / 2.0;
        for &k in &idx[i..j] {
            if labels[k] {
                rank_sum += avg;
                pos += 1;
            }
        }
        i = j;
    }
    let neg = idx.len() as u64 - pos;
    if pos == 0 || neg == 0 {
        return 0.5;
    }
    (rank_sum - (pos * (pos + 1)) as f64 / 2.0) / (pos * neg) as f64
}

/// The derived metric of an outcome head over paired `(prediction, label)` rows.
#[must_use]
pub fn outcome_metric(t: ValueType, preds: &[f32], labels: &[f32]) -> f64 {
    match t {
        ValueType::Bool => {
            let l: Vec<bool> = labels.iter().map(|y| *y >= 0.5).collect();
            roc_auc(preds, &l)
        }
        ValueType::Number => {
            let (mut n, mut acc) = (0usize, 0.0f64);
            for (p, y) in preds.iter().zip(labels) {
                if p.is_finite() && y.is_finite() {
                    n += 1;
                    acc += f64::from((p - y).abs());
                }
            }
            if n == 0 {
                f64::NAN
            } else {
                -acc / n as f64
            }
        }
    }
}

/// Inverse-propensity estimate of the mean reward of a policy's choices on logged decisions:
/// `Σ [choice == taken] · reward / propensity / n` (unbiased for the policy's value).
#[must_use]
pub fn act_value(choices: &[u16], logged: &[ActLabel]) -> f64 {
    let n = choices.len().min(logged.len());
    if n == 0 {
        return f64::NAN;
    }
    let s: f64 = choices
        .iter()
        .zip(logged)
        .filter(|(c, l)| **c == l.choice && l.propensity > 0.0)
        .map(|(_, l)| f64::from(l.reward) / f64::from(l.propensity))
        .sum();
    s / n as f64
}

/// Leak guard: an implausibly perfect score on enough rows.
#[must_use]
pub fn leak_suspected(t: ValueType, score: f64, rows: usize) -> bool {
    rows >= 50
        && match t {
            ValueType::Bool => score >= 0.995,
            ValueType::Number => score >= -1e-6,
        }
}

/// Paired bootstrap lower bound (5th percentile, 200 deterministic resamples over entities)
/// of `diff(rows)`, where `diff` scores a row subset (e.g. candidate metric minus baseline
/// metric). `groups[i]` is row `i`'s entity.
pub fn paired_lcb(groups: &[u64], mut diff: impl FnMut(&[usize]) -> f64) -> f64 {
    let mut ents: Vec<u64> = groups.to_vec();
    ents.sort_unstable();
    ents.dedup();
    let rows_of: Vec<Vec<usize>> = ents
        .iter()
        .map(|e| (0..groups.len()).filter(|&i| groups[i] == *e).collect())
        .collect();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut stats: Vec<f64> = Vec::with_capacity(200);
    let mut rows: Vec<usize> = Vec::with_capacity(groups.len());
    for _ in 0..200 {
        rows.clear();
        for _ in 0..rows_of.len() {
            let k = (next() % rows_of.len() as u64) as usize;
            rows.extend_from_slice(&rows_of[k]);
        }
        let d = diff(&rows);
        if d.is_finite() {
            stats.push(d);
        }
    }
    if stats.is_empty() {
        return f64::NAN;
    }
    stats.sort_by(f64::total_cmp);
    stats[stats.len() / 20]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::tests::asg_spec;

    #[test]
    fn labels_come_from_the_spec_over_slot_events() {
        let spec = asg_spec().compile().unwrap();
        let schema = &spec.spec.events;
        // kinds: Inbound 0, Outbound 1, JobBooked 2, MarkedSpam 3, Reply 4;
        // slots: channel one-hot [0,1], amount symlog [2].
        let ev = |kind, ts, f: &'static [f32]| SlotEvent {
            schema,
            kind,
            ts_ms: ts,
            features: f,
        };
        static SMS: [f32; 3] = [1.0, 0.0, 0.0];
        static CALL: [f32; 3] = [0.0, 1.0, 0.0];
        let events = [
            ev(0, 0, &SMS),
            ev(1, 1_000, &CALL),
            ev(4, 2_000, &SMS),
            ev(2, 3_000, &SMS),
        ];
        let l = spec.labels(&events, 30 * 86_400_000);
        assert_eq!(l[0], HeadLabels::Outcome(vec![Some(1.0), None, None, None]));
        assert_eq!(
            l[1],
            HeadLabels::Act(vec![
                None,
                Some(ActLabel {
                    choice: 1,
                    reward: 1.0,
                    propensity: 1.0
                }),
                None,
                None
            ])
        );
        assert_eq!(events[1].category("channel"), Some("Call"));
    }

    #[test]
    fn metrics_lcb_and_leak_guard() {
        assert!(
            (roc_auc(&[0.1, 0.4, 0.35, 0.8], &[false, false, true, true]) - 0.75).abs() < 1e-12
        );
        assert_eq!(roc_auc(&[0.1, 0.2], &[true, true]), 0.5);
        assert!((outcome_metric(ValueType::Number, &[1.0, 3.0], &[2.0, 3.0]) + 0.5).abs() < 1e-12);
        let logged = [
            ActLabel {
                choice: 0,
                reward: 1.0,
                propensity: 0.5,
            },
            ActLabel {
                choice: 1,
                reward: 0.0,
                propensity: 0.5,
            },
        ];
        assert!((act_value(&[0, 0], &logged) - 1.0).abs() < 1e-12);
        assert!(leak_suspected(ValueType::Bool, 0.999, 100));
        assert!(!leak_suspected(ValueType::Bool, 0.999, 10));
        // Per-row score differences; the bound is over entity resamples of their mean.
        let groups: Vec<u64> = (0..200).map(|i| i / 2).collect();
        let mean =
            |d: &[f64], rows: &[usize]| rows.iter().map(|&r| d[r]).sum::<f64>() / rows.len() as f64;
        let better: Vec<f64> = (0..200)
            .map(|i| 0.1 + if i % 3 == 0 { 0.05 } else { -0.02 })
            .collect();
        assert!(paired_lcb(&groups, |rows| mean(&better, rows)) > 0.0);
        let noise: Vec<f64> = (0..200)
            .map(|i| if (i / 2) % 2 == 0 { 0.1 } else { -0.1 })
            .collect();
        assert!(paired_lcb(&groups, |rows| mean(&noise, rows)) < 0.0);
    }
}

// ---------------------------------------------------------------------------------------------
// Label corrections (researcher tooling): latest wins
// ---------------------------------------------------------------------------------------------

crate::field::wire_object! {
    /// Points at one tape event: the `n`-th event of `kind` at `ts_ms` of an entity.
    pub struct EventRef ("event_ref") {
        tenant_id: u32,
        ts_ms: i64,
        kind: String,
        n: u32,
    }
}

crate::field::wire_object! {
    /// A human relabel (`watt-rl relabel`): Mission Control appends it to
    /// `<project>/corrections/<YYYY-MM-DD>/<seq>.jsonl.zst`; labelling applies it latest-wins.
    pub struct LabelCorrection ("label_correction") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        target: EventRef,
        /// Outcome (head) name.
        outcome: String,
        value: f64,
        reason: String,
        author: String,
    }
}

impl EventRef {
    /// The ref of event `i` of one entity's events (`tenant_id` given by the caller).
    #[must_use]
    pub fn of<E: EventAccess>(tenant_id: u32, events: &[E], i: usize) -> Self {
        let e = &events[i];
        let n = events[..i]
            .iter()
            .filter(|x| x.ts_ms() == e.ts_ms() && x.kind() == e.kind())
            .count();
        Self {
            tenant_id,
            ts_ms: e.ts_ms(),
            kind: e.kind().to_string(),
            n: u32::try_from(n).unwrap_or(u32::MAX),
        }
    }
}

/// Apply corrections to one entity's labels (`labels[h]` in [`ProjectSpec::head_names`]
/// order, outcome heads only); corrections are applied in `ts_ms` order, so the latest wins.
pub fn apply_corrections<E: EventAccess>(
    spec: &ProjectSpec,
    tenant_id: u32,
    events: &[E],
    labels: &mut [HeadLabels],
    corrections: &[LabelCorrection],
) {
    let mut mine: Vec<&LabelCorrection> = corrections
        .iter()
        .filter(|c| c.target.tenant_id == tenant_id)
        .collect();
    if mine.is_empty() {
        return;
    }
    mine.sort_by_key(|c| c.ts_ms);
    let names = spec.head_names();
    for c in mine {
        let Some(h) = names.iter().position(|n| *n == c.outcome) else {
            continue;
        };
        let Some(HeadLabels::Outcome(l)) = labels.get_mut(h) else {
            continue;
        };
        if let Some(i) = (0..events.len()).find(|&i| EventRef::of(tenant_id, events, i) == c.target)
        {
            l[i] = Some(c.value as f32);
        }
    }
}

#[cfg(test)]
mod correction_tests {
    use super::*;
    use crate::spec::tests::asg_spec;

    #[test]
    fn a_relabel_overrides_the_derived_label_latest_wins() {
        let spec = asg_spec().compile().unwrap();
        let schema = &spec.spec.events;
        static F: [f32; 3] = [1.0, 0.0, 0.0];
        let ev = |kind, ts| SlotEvent {
            schema,
            kind,
            ts_ms: ts,
            features: &F,
        };
        let events = [ev(0, 0), ev(2, 1_000)];
        let mut labels = spec.labels(&events, 30 * 86_400_000);
        assert_eq!(labels[0], HeadLabels::Outcome(vec![Some(1.0), None]));
        let target = EventRef::of(7, &events, 0);
        assert_eq!(target.kind, "Inbound");
        let c = |ts, v: f64| LabelCorrection {
            schema: 1,
            ts_ms: ts,
            project: "p".into(),
            model: "m".into(),
            target: target.clone(),
            outcome: "measure_alert".into(),
            value: v,
            reason: "operator".into(),
            author: "ops@example".into(),
        };
        apply_corrections(
            &spec.spec,
            7,
            &events,
            &mut labels,
            &[c(20, 1.0), c(10, 0.0)],
        );
        assert_eq!(
            labels[0],
            HeadLabels::Outcome(vec![Some(1.0), None]),
            "latest (ts 20) wins"
        );
        apply_corrections(&spec.spec, 7, &events, &mut labels, &[c(30, 0.0)]);
        assert_eq!(labels[0], HeadLabels::Outcome(vec![Some(0.0), None]));
        let w = c(1, 0.0);
        assert_eq!(LabelCorrection::from_json(&w.to_json()).unwrap(), w);
    }
}
