//! Labels and lockbox scoring shared by `watt-train` (eval in the job) and the `watt-rl` CLI:
//! tape events seen through the spec's slot layout, per-head labels from the outcome
//! evaluator, the derived metrics (act and rank heads by SNIPS) and each head's marginal
//! (constant) predictor score ([`marginal_score`]). Promotion judges these metrics per evidence
//! block ([`crate::rolling`]).

use crate::outcome::{EventAccess, Query, ValueType};
use crate::spec::{EventSchema, FieldType, ImportanceSums, ProjectSpec};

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
            .find(|f| f.name == field && matches!(f.ty, FieldType::Number | FieldType::Bool))?;
        let y = f64::from(*self.features.get(f.slot as usize)?);
        match f.ty {
            // Bool slots are raw 0/1: no symlog to invert.
            FieldType::Bool => Some(if y > 0.5 { 1.0 } else { 0.0 }),
            _ => Some(symexp(y)).filter(|v| v.is_finite()),
        }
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

/// The label of a factored act at one decision event: the joint choice taken and its reward.
#[derive(Debug, Clone, PartialEq)]
pub struct FactoredActLabel {
    /// Per factor (`ActDef::factors` order), the index into that factor's `choices`.
    pub choices: Vec<u16>,
    pub reward: f32,
    /// Probability the logging policy gave the joint choice taken.
    pub propensity: f32,
    /// Per factor (`ActDef::factors` order), the logging policy's probability of that factor's
    /// choice taken (`FactorDef::propensity`; `1` for a deterministic factor). Empty when the
    /// decision has no usable per-factor propensity: [`factored_value`] does not judge it.
    pub propensities: Vec<f32>,
}

/// One head's labels, one entry per event (`None` = no label at that event).
#[derive(Debug, Clone, PartialEq)]
pub enum HeadLabels {
    Outcome(Vec<Option<f32>>),
    Act(Vec<Option<ActLabel>>),
    FactoredAct(Vec<Option<FactoredActLabel>>),
    /// Relevance of each candidate event (`None` at every other event). The candidate set of a
    /// decision is the candidates sharing its group id (`TapeEvent::group`). With
    /// `RankDef::chosen`, only the logged choice is labelled (its relevance is the reward).
    Rank(Vec<Option<f32>>),
}

impl HeadLabels {
    /// Whether event `i` has a label.
    #[must_use]
    pub fn labelled(&self, i: usize) -> bool {
        match self {
            Self::Outcome(l) | Self::Rank(l) => l.get(i).is_some_and(Option::is_some),
            Self::Act(l) => l.get(i).is_some_and(Option::is_some),
            Self::FactoredAct(l) => l.get(i).is_some_and(Option::is_some),
        }
    }

    /// `(labelled, positives)`: events with a label, and of those the values above 0.5 (the
    /// positives of a bool outcome; `0` for acts).
    #[must_use]
    pub fn counts(&self) -> (usize, usize) {
        match self {
            Self::Outcome(l) | Self::Rank(l) => (
                l.iter().flatten().count(),
                l.iter().flatten().filter(|v| **v > 0.5).count(),
            ),
            Self::Act(l) => (l.iter().flatten().count(), 0),
            Self::FactoredAct(l) => (l.iter().flatten().count(), 0),
        }
    }
}

/// A tape event with its stream membership, in tape order (the order `sync` wrote: stream
/// order, global events interleaved by time). "Later" across streams = later tape position.
#[derive(Debug, Clone, Copy)]
pub struct TapeEvent<'a> {
    /// The tape's `tenant_id` (ignored when `global`).
    pub tenant: u32,
    /// `TapeRecordRef::group_id`.
    pub group: Option<u64>,
    /// `TapeRecordRef::is_global`.
    pub global: bool,
    pub event: SlotEvent<'a>,
}

/// A spec with its queries parsed once.
#[derive(Debug, Clone)]
pub struct CompiledSpec {
    pub spec: ProjectSpec,
    outcomes: Vec<Query>,
    rewards: Vec<Query>,
    relevance: Vec<Query>,
}

impl ProjectSpec {
    /// Validate and parse every query once.
    ///
    /// # Errors
    /// See [`ProjectSpec::validate`].
    pub fn compile(&self) -> Result<CompiledSpec, crate::SchemaError> {
        self.validate()?;
        let all = |qs: &mut dyn Iterator<Item = &String>| {
            qs.map(|q| Query::parse(q).map_err(|m| crate::SchemaError::new("spec", "outcomes", m)))
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(CompiledSpec {
            outcomes: all(&mut self.outcomes.iter().map(|o| &o.query))?,
            rewards: all(&mut self.acts.iter().map(|a| &a.reward))?,
            relevance: all(&mut self.ranks.iter().map(|r| &r.relevance))?,
            spec: self.clone(),
        })
    }
}

/// Read a declared propensity field as a finite positive `f32`, or default to `1.0` when
/// undeclared (`None`).
fn read_propensity(event: &SlotEvent<'_>, field: Option<&str>) -> Option<f32> {
    match field {
        Some(f) => event
            .number(f)
            .map(|p| p as f32)
            .filter(|p| p.is_finite() && *p > 0.0),
        None => Some(1.0),
    }
}

/// Events of one stream: tape positions and the events, both in tape order.
#[derive(Default)]
struct Stream<'a> {
    pos: Vec<usize>,
    ev: Vec<SlotEvent<'a>>,
}

impl<'a> Stream<'a> {
    fn push(&mut self, i: usize, e: SlotEvent<'a>) {
        self.pos.push(i);
        self.ev.push(e);
    }
    /// The events after tape position `i`.
    fn after(&self, i: usize) -> &[SlotEvent<'a>] {
        &self.ev[self.pos.partition_point(|&p| p <= i)..]
    }
}

impl CompiledSpec {
    /// Value type of each outcome head (acts and ranks are separate).
    #[must_use]
    pub fn outcome_types(&self) -> Vec<ValueType> {
        self.outcomes.iter().map(Query::value_type).collect()
    }

    /// Labels of every head ([`ProjectSpec::head_names`] order) for ONE stream's events in
    /// stream order: every query, whatever its act's or outcome's [`crate::spec::Scope`], reads
    /// this stream.
    /// Use [`Self::tape_labels`] for group/global scopes. `tape_end_ms` is the last timestamp
    /// the tape covers.
    #[must_use]
    pub fn labels(&self, events: &[SlotEvent<'_>], tape_end_ms: i64) -> Vec<HeadLabels> {
        self.heads(events, |i, _| Some(&events[i + 1..]), tape_end_ms)
    }

    /// Labels of every head for a whole tape (all entities and the global stream, tape order);
    /// entry `i` of each head is tape event `i`'s. Ranks read the event's own stream (its
    /// entity, or the global stream); outcomes and acts read their scope's stream: the
    /// entity's, the decision's group (`None` without a group id), or the global stream (a
    /// scoped outcome only events strictly after the decision's timestamp).
    #[must_use]
    pub fn tape_labels(&self, tape: &[TapeEvent<'_>], tape_end_ms: i64) -> Vec<HeadLabels> {
        use std::collections::HashMap;
        let mut streams: Vec<Stream<'_>> = Vec::new();
        let mut own: Vec<usize> = Vec::with_capacity(tape.len());
        let mut by_key: HashMap<(bool, u32), usize> = HashMap::new();
        let mut groups: HashMap<u64, Stream<'_>> = HashMap::new();
        for (i, t) in tape.iter().enumerate() {
            let key = (t.global, if t.global { 0 } else { t.tenant });
            let s = *by_key.entry(key).or_insert_with(|| {
                streams.push(Stream::default());
                streams.len() - 1
            });
            streams[s].push(i, t.event);
            own.push(s);
            if let (Some(g), false) = (t.group, t.global) {
                groups.entry(g).or_default().push(i, t.event);
            }
        }
        let global = by_key.get(&(true, 0)).map(|&s| &streams[s]);
        let all: Vec<SlotEvent<'_>> = tape.iter().map(|t| t.event).collect();
        self.heads(
            &all,
            |i, scope| match scope {
                crate::spec::Scope::Entity => Some(streams[own[i]].after(i)),
                crate::spec::Scope::Group => groups.get(&tape[i].group?).map(|s| s.after(i)),
                crate::spec::Scope::Global => Some(global.map_or(&[][..], |s| s.after(i))),
            },
            tape_end_ms,
        )
    }

    /// Candidate sets of rank head `rank` (index into `spec.ranks`): for each candidate event,
    /// the tape position of the decision that opened its set, i.e. the latest earlier decision
    /// with the same group id (`None` elsewhere, or with no such decision). These are the
    /// lists the listwise loss and [`ndcg`] group by.
    #[must_use]
    pub fn rank_sets(&self, rank: usize, tape: &[TapeEvent<'_>]) -> Vec<Option<usize>> {
        let Some(r) = self.spec.ranks.get(rank) else {
            return vec![None; tape.len()];
        };
        let mut open: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
        tape.iter()
            .enumerate()
            .map(|(i, t)| {
                let g = t.group?;
                let kind = t.event.kind();
                if kind == r.decision {
                    open.insert(g, i);
                }
                (kind == r.candidate)
                    .then(|| open.get(&g).copied())
                    .flatten()
            })
            .collect()
    }

    /// SNIPS policy value of logged-choice rank head `rank` (index into `spec.ranks`, a rank
    /// with `RankDef::chosen`): per candidate set ([`Self::rank_sets`]) with a labelled chosen
    /// candidate, the policy picks the candidate with the largest finite `scores[i]` (first on
    /// ties); the value is [`act_value`] over those sets (weight `1 / propensity` where the
    /// pick is the logged choice), the propensity read from the chosen candidate's
    /// `RankDef::propensity` field (`1` when undeclared; sets lacking a finite positive
    /// propensity when declared are skipped, as for acts).
    ///
    /// `labels` is the head's [`HeadLabels::Rank`] and `scores` the policy's score per tape
    /// position (both indexed like `tape`). Returns `(value, rows)`, `rows` = [`act_rows`]
    /// (the matched sets: what the eval reports as judged rows). `(NaN, 0)` without a set.
    #[must_use]
    pub fn rank_value(
        &self,
        rank: usize,
        tape: &[TapeEvent<'_>],
        labels: &[Option<f32>],
        scores: &[f32],
    ) -> (f64, u64) {
        /// One candidate set: its size, the policy's pick and the logged choice.
        #[derive(Default)]
        struct Set {
            n: u16,
            best: Option<(u16, f32)>,
            logged: Option<ActLabel>,
        }
        let Some(r) = self.spec.ranks.get(rank) else {
            return (f64::NAN, 0);
        };
        let mut index: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        let mut sets: Vec<Set> = Vec::new();
        for (i, d) in self.rank_sets(rank, tape).into_iter().enumerate() {
            let Some(d) = d else { continue };
            let j = *index.entry(d).or_insert(sets.len());
            if j == sets.len() {
                sets.push(Set::default());
            }
            let s = &mut sets[j];
            let k = s.n;
            s.n = s.n.saturating_add(1);
            if let Some(&v) = scores.get(i).filter(|v| v.is_finite()) {
                if s.best.is_none_or(|(_, b)| v > b) {
                    s.best = Some((k, v));
                }
            }
            if let Some(reward) = labels.get(i).copied().flatten() {
                s.logged =
                    read_propensity(&tape[i].event, r.propensity.as_deref()).map(|propensity| {
                        ActLabel {
                            choice: k,
                            reward,
                            propensity,
                        }
                    });
            }
        }
        let (choices, logged): (Vec<u16>, Vec<ActLabel>) = sets
            .iter()
            .filter_map(|s| Some((s.best.map_or(u16::MAX, |b| b.0), s.logged?)))
            .unzip();
        (act_value(&choices, &logged), act_rows(&choices, &logged))
    }

    /// Every head's labels; `future(i, scope)` is what follows event `i` in `scope`'s stream.
    fn heads<'s, 'e: 's>(
        &self,
        events: &[SlotEvent<'e>],
        future: impl Fn(usize, crate::spec::Scope) -> Option<&'s [SlotEvent<'e>]>,
        end: i64,
    ) -> Vec<HeadLabels> {
        use crate::spec::Scope;
        let own = |i: usize| future(i, Scope::Entity);
        let mut out = Vec::with_capacity(self.spec.head_names().len());
        for (o, q) in self.spec.outcomes.iter().zip(&self.outcomes) {
            let scope = o.stream();
            // A fleet head's window starts strictly after the decision's timestamp: another
            // stream's events at the same ms (the tape orders global after entity) are input
            // to the decision, never its label. Streams are in time order.
            let after = |i: usize| {
                let f = future(i, scope)?;
                Some(if scope == Scope::Entity {
                    f
                } else {
                    let t = events[i].ts_ms;
                    &f[f.partition_point(|x| x.ts_ms <= t)..]
                })
            };
            out.push(HeadLabels::Outcome(
                (0..events.len())
                    .map(|i| q.label_at(&events[i], after(i)?, end))
                    .collect(),
            ));
        }
        for (a, q) in self.spec.acts.iter().zip(&self.rewards) {
            let reward = |i: usize| -> Option<(f32, f32)> {
                let e = &events[i];
                if e.kind() != a.kind {
                    return None;
                }
                let r = q.label_at(e, future(i, a.scope)?, end)?;
                // Undeclared propensity defaults to 1.0 (deterministic logger); when declared,
                // a missing, non-finite or non-positive propensity becomes 0.0 so IPS skips the
                // row instead of treating it as a deterministic weight-1 decision.
                let p = read_propensity(e, a.propensity.as_deref()).unwrap_or(0.0);
                Some((r, p))
            };
            let pick = |e: &SlotEvent<'_>, field: &str, choices: &[String]| {
                let taken = e.category(field)?;
                u16::try_from(choices.iter().position(|c| c == taken)?).ok()
            };
            out.push(if a.factors.is_empty() {
                HeadLabels::Act(
                    (0..events.len())
                        .map(|i| {
                            let (reward, propensity) = reward(i)?;
                            Some(ActLabel {
                                choice: pick(&events[i], &a.field, &a.choices)?,
                                reward,
                                propensity,
                            })
                        })
                        .collect(),
                )
            } else {
                HeadLabels::FactoredAct(
                    (0..events.len())
                        .map(|i| {
                            let (reward, propensity) = reward(i)?;
                            let e = &events[i];
                            let choices = a
                                .factors
                                .iter()
                                .map(|f| pick(e, &f.field, &f.choices))
                                .collect::<Option<_>>()?;
                            // An undeclared factor propensity is a deterministic factor (1)
                            // only when the act logs no joint propensity either.
                            let propensities = a
                                .factors
                                .iter()
                                .map(|f| match &f.propensity {
                                    Some(field) => e
                                        .number(field)
                                        .map(|p| p as f32)
                                        .filter(|p| p.is_finite() && *p > 0.0),
                                    None => a.propensity.is_none().then_some(1.0),
                                })
                                .collect::<Option<Vec<f32>>>()
                                .unwrap_or_default();
                            Some(FactoredActLabel {
                                choices,
                                reward,
                                propensity,
                                propensities,
                            })
                        })
                        .collect(),
                )
            });
        }
        for (r, q) in self.spec.ranks.iter().zip(&self.relevance) {
            // A logged-choice rank labels the chosen candidate only.
            let chosen =
                |e: &SlotEvent<'_>| r.chosen.as_deref().is_none_or(|c| e.number(c) == Some(1.0));
            out.push(HeadLabels::Rank(
                (0..events.len())
                    .map(|i| {
                        (events[i].kind() == r.candidate && chosen(&events[i]))
                            .then(|| q.label_at(&events[i], own(i)?, end))
                            .flatten()
                    })
                    .collect(),
            ));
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

/// Whether `labels` can rank models under the derived metric of a head of type `t` (`None`:
/// not an outcome head): a bool outcome's ROC-AUC needs both classes among the labelled rows
/// (one class: every model scores `0.5`, no ranking information); any other head needs one
/// labelled row. Derived from the labels, never a row count.
#[must_use]
pub fn ranks_models(t: Option<ValueType>, labels: &HeadLabels) -> bool {
    match (t, labels) {
        (Some(ValueType::Bool), HeadLabels::Outcome(l)) => {
            let (mut pos, mut neg) = (false, false);
            for y in l.iter().flatten() {
                pos |= *y >= 0.5;
                neg |= *y < 0.5;
            }
            pos && neg
        }
        _ => labels.counts().0 > 0,
    }
}

/// The derived metric of an outcome head over paired `(prediction, label)` rows.
#[must_use]
pub fn outcome_metric(t: ValueType, preds: &[f32], labels: &[f32]) -> f64 {
    match t {
        ValueType::Bool => {
            let l: Vec<bool> = labels.iter().map(|y| *y >= 0.5).collect();
            roc_auc(preds, &l)
        }
        // Negative MAE: the median's pinball loss is half the absolute error (exact in binary).
        ValueType::Number => 2.0 * neg_pinball(preds, labels, 0.5),
    }
}

/// `num / den`, `NaN` unless `den > 0` (an empty mean).
fn ratio(num: f64, den: f64) -> f64 {
    if den > 0.0 {
        num / den
    } else {
        f64::NAN
    }
}

/// The live decision path's lockbox score of outcome `outcome` (index into `spec.outcomes`),
/// for `OutcomeEval.live`: its `live` field's values on `events`, scored against `labels` (that
/// head's labels, one per event, from [`CompiledSpec::labels`] / [`CompiledSpec::tape_labels`])
/// with the outcome's derived metric (ROC-AUC for bool, negative MAE for number) on exactly the
/// labelled rows the candidate is scored on. `None` when the outcome declares no `live` field,
/// no row is labelled, or a labelled row lacks a finite live value (the live path is then not
/// defined on the candidate's rows).
#[must_use]
pub fn live_score(
    spec: &CompiledSpec,
    outcome: usize,
    events: &[SlotEvent<'_>],
    labels: &[Option<f32>],
) -> Option<f64> {
    let field = spec.spec.outcomes.get(outcome)?.live.as_deref()?;
    let t = spec.outcomes.get(outcome)?.value_type();
    let (mut preds, mut ys) = (Vec::new(), Vec::new());
    for (e, y) in events.iter().zip(labels) {
        if let Some(y) = y {
            let p = e.number(field).filter(|p| p.is_finite())?;
            preds.push(p as f32);
            ys.push(*y);
        }
    }
    (!ys.is_empty()).then(|| outcome_metric(t, &preds, &ys))
}

/// [`crate::spec::JobEval::teacher`] for a job that imitated the live baselines. The field is
/// a comma-separated list of the teachers a job actually used: [`TEACHER_LIVE`] (outcome
/// `.live(..)` fields), [`TEACHER_ACT`] (the logged policy's `p_<choice>` fields), e.g.
/// `"live,act"`; a teacher dropped as degenerate (a near-uniform or state-independent logged
/// policy) is left out.
pub const TEACHER_LIVE: &str = "live";

/// [`crate::spec::JobEval::teacher`] entry for the act teacher (see [`TEACHER_LIVE`]).
pub const TEACHER_ACT: &str = "act";

/// Share of training steps over which the live-baseline imitation weight anneals to 0.
pub const LIVE_TEACHER_ANNEAL: f64 = 0.3;

/// Per-event live-baseline target of outcome `outcome` for warm-start imitation: its `live`
/// field's finite value at each event the outcome scores (its `.at(..)` events, labelled or
/// not; every event without `.at`) (a probability clamped to `[0, 1]` for a bool outcome,
/// the value for a number one), `None` where absent. A **training target only**, never a model
/// input (invariant 10). `None` when the outcome declares no `live` field.
#[must_use]
pub fn live_targets(
    spec: &CompiledSpec,
    outcome: usize,
    events: &[SlotEvent<'_>],
) -> Option<Vec<Option<f32>>> {
    let field = spec.spec.outcomes.get(outcome)?.live.as_deref()?;
    let q = spec.outcomes.get(outcome)?;
    let bool_head = q.value_type() == ValueType::Bool;
    Some(
        events
            .iter()
            .map(|e| {
                // Only the outcome's own decision points (`.at(..)`), labelled or not.
                if q.at.as_ref().is_some_and(|p| !p.matches(e)) {
                    return None;
                }
                let v = e.number(field).filter(|v| v.is_finite())? as f32;
                Some(if bool_head { v.clamp(0.0, 1.0) } else { v })
            })
            .collect(),
    )
}

/// Weight of the live-baseline imitation loss at `step` of `total` steps: `1` at the start,
/// falling linearly to `0` at [`LIVE_TEACHER_ANNEAL`] of training and `0` after, so a model
/// starts near rule level and then learns the real outcomes on top. Derived: no knob.
#[must_use]
pub fn live_teacher_weight(step: u64, total: u64) -> f32 {
    let end = total as f64 * LIVE_TEACHER_ANNEAL;
    if end <= 0.0 {
        return 0.0;
    }
    (1.0 - step as f64 / end).max(0.0) as f32
}

/// Self-normalized IPS (SNIPS) estimate of the mean reward of a policy's choices on logged
/// decisions: `Σ w·r / Σ w`, `w = [choice == taken] / propensity` (the importance weight
/// `π(a|x) / μ(a|x)` of a deterministic policy). Consistent, and a weighted mean of the matched
/// rows' rewards, so it stays inside their range however small a logged propensity is, and it
/// is invariant to a common scale on the weights (plain IPS, `Σ w·r / n`, is `mean(w)` times
/// it: a policy that matches the low-propensity rows inflates plain IPS by its weight mass,
/// not its reward). `NaN` when no row matches.
#[must_use]
pub fn act_value(choices: &[u16], logged: &[ActLabel]) -> f64 {
    snips(
        choices
            .iter()
            .zip(logged)
            .map(|(c, l)| (weight(*c == l.choice, l.propensity), l.reward)),
    )
}

/// One importance weight `[matched] / p` (`0` unless matched with a positive finite `p`).
fn weight(matched: bool, p: f32) -> f64 {
    if matched && p > 0.0 && p.is_finite() {
        1.0 / f64::from(p)
    } else {
        0.0
    }
}

/// `Σ w·r / Σ w` over `(w, r)` rows; `NaN` when `Σ w` is 0.
fn snips(rows: impl Iterator<Item = (f64, f32)>) -> f64 {
    let (mut sw, mut swr) = (0.0f64, 0.0f64);
    for (w, r) in rows {
        sw += w;
        swr += w * f64::from(r);
    }
    ratio(swr, sw)
}

/// The [`ImportanceSums`] of a policy's choices on logged decisions, as [`act_value`] weighs
/// them: `act_value == swr / sw`. A decision whose propensity is not positive and finite is
/// not judged. `unsupported`: decisions with a logged propensity of `1` (a deterministic
/// logger) and another choice: the policy chose what the logger never would.
#[must_use]
pub fn act_sums(choices: &[u16], logged: &[ActLabel]) -> ImportanceSums {
    let mut s = ImportanceSums::default();
    for (c, l) in choices.iter().zip(logged) {
        if !(l.propensity > 0.0 && l.propensity.is_finite()) {
            continue;
        }
        add_row(&mut s, *c == l.choice, l.propensity, l.reward);
    }
    s
}

/// One judged decision into `s`.
fn add_row(s: &mut ImportanceSums, matched: bool, p: f32, r: f32) {
    let w = weight(matched, p);
    s.n += 1;
    s.sw += w;
    s.sw2 += w * w;
    s.swr += w * f64::from(r);
    s.unsupported += u64::from(!matched && p >= 1.0);
}

/// The logging policy's own [`ImportanceSums`] on the decisions [`act_sums`] judges: every
/// weight `1`, so `swr / sw` is the mean reward (the act's `live` score).
#[must_use]
pub fn act_live_sums(logged: &[ActLabel]) -> ImportanceSums {
    live_sums(
        logged
            .iter()
            .filter(|l| l.propensity > 0.0 && l.propensity.is_finite())
            .map(|l| l.reward),
    )
}

/// The logging policy's sums over the judged decisions' `rewards`: every weight `1`.
fn live_sums(rewards: impl Iterator<Item = f32>) -> ImportanceSums {
    let mut s = ImportanceSums::default();
    for r in rewards {
        add_row(&mut s, true, 1.0, r);
    }
    s
}

/// Per factor, the [`ImportanceSums`] of [`factored_value`]'s marginal SNIPS (`V_f = swr_f /
/// sw_f`) over the decisions with a usable per-factor propensity; `unsupported` per factor
/// as in [`act_sums`].
#[must_use]
pub fn factored_sums<C: AsRef<[u16]>, L: std::borrow::Borrow<FactoredActLabel>>(
    choices: &[C],
    logged: &[L],
) -> Vec<ImportanceSums> {
    let mut acc: Vec<ImportanceSums> = Vec::new();
    for (c, l) in choices.iter().zip(logged) {
        let (c, l) = (c.as_ref(), l.borrow());
        if !factored_usable(Some(c), l) {
            continue;
        }
        if acc.len() < c.len() {
            acc.resize(c.len(), ImportanceSums::default());
        }
        for (f, ((c, a), p)) in c.iter().zip(&l.choices).zip(&l.propensities).enumerate() {
            add_row(&mut acc[f], c == a, *p, l.reward);
        }
    }
    acc
}

/// The logging policy's [`ImportanceSums`] on a factored act's usable decisions (one entry:
/// every weight `1`, `swr / sw` = [`factored_live_value`]).
#[must_use]
pub fn factored_live_sums<L: std::borrow::Borrow<FactoredActLabel>>(
    logged: &[L],
) -> ImportanceSums {
    live_sums(
        logged
            .iter()
            .map(L::borrow)
            .filter(|l| factored_usable(None, l))
            .map(|l| l.reward),
    )
}

/// Judged rows of a SNIPS estimate ([`act_value`]): the decisions where the policy's choice is
/// the logged one with a positive propensity (the only ones that carry weight).
#[must_use]
pub fn act_rows(choices: &[u16], logged: &[ActLabel]) -> u64 {
    choices
        .iter()
        .zip(logged)
        .filter(|(c, l)| weight(**c == l.choice, l.propensity) > 0.0)
        .count() as u64
}

/// A decision a factored act judges: one positive, finite propensity per logged factor
/// choice, and `choices` (when given) one choice per factor.
fn factored_usable(choices: Option<&[u16]>, logged: &FactoredActLabel) -> bool {
    let f = logged.choices.len();
    f > 0
        && choices.is_none_or(|c| c.len() == f)
        && logged.propensities.len() == f
        && logged
            .propensities
            .iter()
            .all(|p| p.is_finite() && *p > 0.0)
}

/// Per-factor (marginal) SNIPS value of a policy on a factored act's logged decisions: the
/// mean over factors `f` of `V_f = Σ_i w_{i,f} r_i / Σ_i w_{i,f}`, `w_{i,f} = [π_f(x_i) ==
/// a_{i,f}] / p_f(a_{i,f} | x_i)`, the value of setting factor `f` by the policy while the
/// other factors follow the logging policy (consistent for a logging policy that draws its
/// factors independently, or in order with `p_f` the probability given the factors drawn
/// before it). Each factor matches about `1/|choices_f|` of the decisions, so the estimate has
/// rows where the joint estimate (one match in `Π|choices_f|`) has none. A factor the policy
/// never matches has no `V_f` and is left out of the mean. The logging policy's own value is
/// the mean reward on the same rows ([`factored_live_value`]).
///
/// Over the decisions with a usable per-factor propensity (the others are not judged,
/// [`factored_rows`]); like every head it is scored per evidence block
/// ([`crate::rolling::evidence_blocks`]), the paired deltas `decide` judges.
/// `choices[i]` is the policy's choice per factor at `logged[i]`. `NaN` when no factor
/// matches a usable row.
#[must_use]
pub fn factored_value<C: AsRef<[u16]>, L: std::borrow::Borrow<FactoredActLabel>>(
    choices: &[C],
    logged: &[L],
) -> f64 {
    let (mut n, mut s) = (0u32, 0.0f64);
    for t in factored_sums(choices, logged).iter().filter(|t| t.sw > 0.0) {
        n += 1;
        s += t.swr / t.sw;
    }
    ratio(s, f64::from(n))
}

/// The logging policy's own value over the decisions with a usable per-factor propensity: its
/// importance weights `π/μ` are all 1, so its (SN)IPS value is the mean reward. The factored
/// act's `live` score on the candidate's rows. `NaN` when none is usable.
#[must_use]
pub fn factored_live_value<L: std::borrow::Borrow<FactoredActLabel>>(logged: &[L]) -> f64 {
    let s = factored_live_sums(logged);
    ratio(s.swr, s.sw)
}

/// Judged rows of a factored act ([`factored_value`]): the decisions with a usable per-factor
/// propensity (`OutcomeEval::rows`).
#[must_use]
pub fn factored_rows<L: std::borrow::Borrow<FactoredActLabel>>(logged: &[L]) -> u64 {
    logged
        .iter()
        .filter(|l| factored_usable(None, l.borrow()))
        .count() as u64
}

/// Mean NDCG@`k` (`k == 0` = whole list) over candidate groups: rows sharing `groups[i]` form
/// one list ranked by `scores` descending. Gain is the relevance itself (clamped at 0), so
/// count/amount relevances need no exponent; tied scores rank the less relevant row first (no
/// credit for constant scores). Groups with no positive relevance are skipped; `NaN` when no
/// group counts.
#[must_use]
pub fn ndcg(scores: &[f32], rel: &[f32], groups: &[u64], k: usize) -> f64 {
    let n = scores.len().min(rel.len()).min(groups.len());
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by_key(|&i| groups[i]);
    let dcg = |rows: &[usize]| -> f64 {
        rows.iter()
            .take(if k == 0 { rows.len() } else { k })
            .enumerate()
            .map(|(r, &i)| f64::from(rel[i].max(0.0)) / (r as f64 + 2.0).log2())
            .sum()
    };
    let (mut sum, mut count) = (0.0f64, 0usize);
    for g in idx.chunk_by(|a, b| groups[*a] == groups[*b]) {
        let mut ideal = g.to_vec();
        ideal.sort_by(|a, b| rel[*b].total_cmp(&rel[*a]));
        let best = dcg(&ideal);
        if best <= 0.0 {
            continue;
        }
        let mut ranked = g.to_vec();
        ranked.sort_by(|a, b| {
            let (sa, sb) = (scores[*a], scores[*b]);
            let (sa, sb) = (
                if sa.is_finite() { sa } else { f32::MIN },
                if sb.is_finite() { sb } else { f32::MIN },
            );
            sb.total_cmp(&sa).then(rel[*a].total_cmp(&rel[*b]))
        });
        sum += dcg(&ranked) / best;
        count += 1;
    }
    ratio(sum, count as f64)
}

/// Negative mean pinball loss of quantile-`q` predictions (higher is better): the derived
/// metric of one level of a number outcome with `quantiles`.
#[must_use]
pub fn neg_pinball(preds: &[f32], labels: &[f32], q: f64) -> f64 {
    let (mut n, mut acc) = (0usize, 0.0f64);
    for (p, y) in preds.iter().zip(labels) {
        if p.is_finite() && y.is_finite() {
            let d = f64::from(y - p);
            acc += (q * d).max((q - 1.0) * d);
            n += 1;
        }
    }
    ratio(-acc, n as f64)
}

/// The lower empirical `q`-quantile of the finite `labels` (the `⌈q·n⌉`-th smallest): a
/// minimiser of the mean pinball loss at level `q` (`q = 0.5`: a median, a minimiser of MAE).
/// `None` without a finite label.
fn label_quantile(labels: &[f32], q: f64) -> Option<f32> {
    let mut v: Vec<f32> = labels.iter().copied().filter(|y| y.is_finite()).collect();
    v.sort_unstable_by(f32::total_cmp);
    let n = v.len();
    let k = ((q * n as f64).ceil() as usize).clamp(1, n.max(1));
    v.get(k - 1).copied()
}

/// The marginal (constant) predictor's score on head `head` ([`ProjectSpec::head_names`]
/// order: outcomes, acts, ranks) with the head's own lockbox metric, on the same `labels` the
/// candidate is scored on (that head's entry of [`CompiledSpec::tape_labels`] of `lockbox`,
/// after the same cutoff exclusion). The score a model that ignores its inputs gets: the
/// anchor a first model (no champion) is judged against, in place of a hand-picked constant.
///
/// - **bool outcome** (ROC-AUC): the base rate on every row. Every row ties, so ROC-AUC is
///   `0.5` (ties averaged): that is genuinely the constant predictor's AUC, computed here
///   through [`outcome_metric`], not hand-coded.
/// - **number outcome** (`neg_mae`): the labels' median on every row.
/// - **number outcome with `quantiles`** (mean `neg_pinball` over the levels, as the eval
///   scores a quantile head): each level's label quantile on every row.
/// - **act** ([`act_value`] / [`factored_value`]): the logging policy's own value, the mean
///   reward of its decisions (every weight `1`: [`act_live_sums`] / [`factored_live_value`]),
///   on the decisions the act's score judges.
/// - **rank** (NDCG@[`crate::spec::NDCG_K`] over [`CompiledSpec::rank_sets`]): a constant
///   score on every candidate, through [`ndcg`]. Every candidate ties, and [`ndcg`]'s
///   deterministic tie order ranks the less relevant first (no credit for constant scores),
///   so this is the worst-order NDCG a constant model actually receives from the eval, not
///   the expected NDCG under a random order.
/// - **rank with `chosen`** (SNIPS of the picks): the logging policy's value, the mean reward
///   of the logged choices in a candidate set.
///
/// `None` when `head` is out of range, `labels` is not that head's kind, or the score is not
/// finite (no labelled row).
#[must_use]
pub fn marginal_score(
    compiled: &CompiledSpec,
    head: usize,
    lockbox: &[TapeEvent<'_>],
    labels: &HeadLabels,
) -> Option<f64> {
    let spec = &compiled.spec;
    let (n_out, n_act) = (spec.outcomes.len(), spec.acts.len());
    let s = match labels {
        HeadLabels::Outcome(y) => {
            let o = spec.outcomes.get(head)?;
            let ys: Vec<f32> = y.iter().flatten().copied().collect();
            if ys.is_empty() {
                return None;
            }
            let t = *compiled.outcome_types().get(head)?;
            match t {
                ValueType::Number if !o.quantiles.is_empty() => {
                    let total: f64 = o
                        .quantiles
                        .iter()
                        .map(|&q| {
                            label_quantile(&ys, q)
                                .map_or(f64::NAN, |c| neg_pinball(&vec![c; ys.len()], &ys, q))
                        })
                        .sum();
                    total / o.quantiles.len() as f64
                }
                ValueType::Number => {
                    outcome_metric(t, &vec![label_quantile(&ys, 0.5)?; ys.len()], &ys)
                }
                ValueType::Bool => {
                    let rate = ys.iter().filter(|y| **y >= 0.5).count() as f32 / ys.len() as f32;
                    outcome_metric(t, &vec![rate; ys.len()], &ys)
                }
            }
        }
        HeadLabels::Act(y) => {
            spec.acts.get(head.checked_sub(n_out)?)?;
            let ls: Vec<ActLabel> = y.iter().flatten().copied().collect();
            let live = act_live_sums(&ls);
            ratio(live.swr, live.sw)
        }
        HeadLabels::FactoredAct(y) => {
            spec.acts.get(head.checked_sub(n_out)?)?;
            factored_live_value(&y.iter().flatten().collect::<Vec<_>>())
        }
        HeadLabels::Rank(y) => {
            let rank = head.checked_sub(n_out + n_act)?;
            let r = spec.ranks.get(rank)?;
            let sets = compiled.rank_sets(rank, lockbox);
            let rows: Vec<usize> = (0..y.len().min(sets.len()))
                .filter(|&i| y[i].is_some() && sets[i].is_some())
                .collect();
            let ys: Vec<f32> = rows.iter().filter_map(|&i| y[i]).collect();
            if r.chosen.is_some() {
                ratio(ys.iter().map(|&v| f64::from(v)).sum(), ys.len() as f64)
            } else {
                let gs: Vec<u64> = rows
                    .iter()
                    .filter_map(|&i| sets[i])
                    .map(|g| g as u64)
                    .collect();
                ndcg(&vec![0.0; ys.len()], &ys, &gs, crate::spec::NDCG_K)
            }
        }
    };
    s.is_finite().then_some(s)
}

#[cfg(test)]
mod tests {
    /// Reference recipe for the trainer's live-baseline warm start, on a 3-weight logistic
    /// model: a strong rule `p = σ(2x)` on every row, labels `σ(2x + 2z)` on some. With 12
    /// labels, imitating the rule (weight [`live_teacher_weight`]) lands at least near rule
    /// level; with 3000 labels the model learns `z` and beats the rule. (On this linear toy 12
    /// labels alone also suffice; the warm start matters for deep heads, in the trainer.)
    #[test]
    fn live_teacher_warm_start_reaches_then_beats_the_rule() {
        use super::{live_teacher_weight, roc_auc};
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut unif = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let mut rows = |n: usize| -> Vec<(f64, f64, f64, bool)> {
            (0..n)
                .map(|_| {
                    let (x, z) = (unif() * 4.0 - 2.0, unif() * 4.0 - 2.0);
                    (x, z, sig(2.0 * x), unif() < sig(2.0 * x + 2.0 * z))
                })
                .collect()
        };
        let test = rows(4000);
        let unlabelled = rows(2000);
        let auc = |w: &[f64; 3]| {
            let s: Vec<f32> = test
                .iter()
                .map(|r| (w[0] * r.0 + w[1] * r.1 + w[2]) as f32)
                .collect();
            let y: Vec<bool> = test.iter().map(|r| r.3).collect();
            roc_auc(&s, &y)
        };
        let rule = {
            let s: Vec<f32> = test.iter().map(|r| r.2 as f32).collect();
            roc_auc(&s, &test.iter().map(|r| r.3).collect::<Vec<_>>())
        };
        // SGD on BCE(label) for labelled rows + w(step)·BCE(rule p) for every row.
        let train = |labelled: &[(f64, f64, f64, bool)], teacher: bool| {
            let (mut w, steps, lr) = ([0.0f64; 3], 4000u64, 0.05);
            let all: Vec<_> = labelled.iter().chain(&unlabelled).collect();
            for step in 0..steps {
                let tw = if teacher {
                    f64::from(live_teacher_weight(step, steps))
                } else {
                    0.0
                };
                let mut g = [0.0f64; 3];
                for (k, r) in all.iter().enumerate() {
                    let p = sig(w[0] * r.0 + w[1] * r.1 + w[2]);
                    let mut e = tw * (p - r.2) / all.len() as f64;
                    if k < labelled.len() {
                        e += (p - f64::from(u8::from(r.3))) / labelled.len() as f64;
                    }
                    for (gi, xi) in g.iter_mut().zip([r.0, r.1, 1.0]) {
                        *gi += e * xi;
                    }
                }
                for (wi, gi) in w.iter_mut().zip(g) {
                    *wi -= lr * gi * 10.0;
                }
            }
            auc(&w)
        };
        let few = rows(12);
        let (warm, cold) = (train(&few, true), train(&few, false));
        let many = train(&rows(3000), true);
        eprintln!("rule {rule:.3} warm(12) {warm:.3} cold(12) {cold:.3} warm(3000) {many:.3}");
        assert!(warm >= rule - 0.05, "warm {warm} vs rule {rule}");
        assert!(
            many > rule + 0.02,
            "with signal the model beats the rule: {many} vs {rule}"
        );
    }

    #[test]
    fn live_teacher_weight_anneals_to_zero_at_30_percent() {
        use super::live_teacher_weight as w;
        assert!((w(0, 1000) - 1.0).abs() < 1e-6);
        assert!((w(150, 1000) - 0.5).abs() < 1e-6);
        assert_eq!(w(300, 1000), 0.0);
        assert_eq!(w(900, 1000), 0.0);
        assert_eq!(w(0, 0), 0.0);
    }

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
    fn scoped_factored_and_rank_labels_over_a_tape() {
        use crate::spec::{FactorDef, RankDef, Scope};
        let mut s = asg_spec();
        // Reward = Replies after the decision; Entity / Group / Global scope.
        for (name, scope) in [("g", Scope::Group), ("w", Scope::Global)] {
            let mut a = s.acts[0].clone();
            a.name = name.into();
            a.scope = scope;
            s.acts.push(a);
        }
        s.acts[2].field = String::new();
        s.acts[2].choices.clear();
        s.acts[2].factors = vec![FactorDef {
            field: "channel".into(),
            choices: vec!["Sms".into(), "Call".into()],
            propensity: None,
        }];
        s.ranks.push(RankDef {
            name: "r".into(),
            decision: "Inbound".into(),
            candidate: "Outbound".into(),
            relevance: "occurs(Reply).within(1d).count()".into(),
            chosen: None,
            propensity: None,
        });
        let spec = s.compile().unwrap();
        let schema = &spec.spec.events;
        static SMS: [f32; 3] = [1.0, 0.0, 0.0];
        static CALL: [f32; 3] = [0.0, 1.0, 0.0];
        let t = |tenant, group, global, kind, ts, f: &'static [f32]| TapeEvent {
            tenant,
            group,
            global,
            event: SlotEvent {
                schema,
                kind,
                ts_ms: ts,
                features: f,
            },
        };
        // Entity 1 decides (Outbound) in group 7; entity 2 (same group) and the global stream
        // reply later; entity 1 itself never does.
        let tape = [
            t(1, Some(7), false, 1, 0, &CALL),
            t(2, Some(7), false, 4, 10, &SMS),
            t(0, None, true, 4, 20, &SMS),
            t(3, None, false, 1, 30, &SMS),
        ];
        let day = 86_400_000;
        let l = spec.tape_labels(&tape, 2 * day);
        let reward_at_0 = |h: &HeadLabels| match h {
            HeadLabels::Act(v) => v[0].map(|a| (a.choice, a.reward)),
            HeadLabels::FactoredAct(v) => v[0].as_ref().map(|a| (a.choices[0], a.reward)),
            _ => None,
        };
        assert_eq!(reward_at_0(&l[1]), Some((1, 0.0)), "entity: no own reply");
        assert_eq!(
            reward_at_0(&l[2]),
            Some((1, 1.0)),
            "group: entity 2 replied"
        );
        assert_eq!(
            reward_at_0(&l[3]),
            Some((1, 1.0)),
            "global: the global reply"
        );
        // Without a group id a group-scoped decision has no label.
        let HeadLabels::Act(g) = &l[2] else {
            panic!("group head")
        };
        assert_eq!(g[3], None);
        let HeadLabels::FactoredAct(w) = &l[3] else {
            panic!("factored head")
        };
        assert_eq!(w[3].as_ref().map(|a| a.reward), Some(0.0));
        // Rank relevance at candidates only, over the candidate's own stream.
        assert_eq!(
            l[4],
            HeadLabels::Rank(vec![Some(0.0), None, None, Some(0.0)])
        );
        // `labels` over one stream agrees with the Entity scope.
        let one: Vec<SlotEvent<'_>> = tape.iter().map(|t| t.event).collect();
        assert_eq!(reward_at_0(&spec.labels(&one, 2 * day)[3]), Some((1, 1.0)));
        // Per-factor propensities: an undeclared factor of an act with no joint propensity is
        // deterministic (1); a declared factor field missing at the decision, or an
        // undeclared one beside a joint propensity, leaves none (not judged).
        let props = |s: &CompiledSpec| match &s.tape_labels(&tape, 2 * day)[3] {
            HeadLabels::FactoredAct(v) => v[0].as_ref().map(|a| a.propensities.clone()),
            _ => None,
        };
        assert_eq!(props(&spec), Some(vec![1.0]));
        let mut joint = spec.spec.clone();
        joint.acts[2].propensity = Some("amount".into());
        assert_eq!(props(&joint.compile().unwrap()), Some(vec![]));
        let mut missing = spec.spec.clone();
        missing.acts[2].factors[0].propensity = Some("amount".into());
        assert_eq!(props(&missing.compile().unwrap()), Some(vec![]));
    }

    /// A factorized logging policy (independent factors, each with its own non-uniform
    /// distribution) where one factor value pays: per-factor IPS recovers each policy's true
    /// per-factor value, ranks the policy that sets the paying value above the logger, has
    /// rows at a realistic lockbox size where the joint IPS has none, and leaves out a decision
    /// without per-factor propensities.
    #[test]
    fn per_factor_ips_recovers_a_factorized_logging_policy() {
        // splitmix64 uniforms, deterministic.
        let mut state = 0x1234_5678u64;
        let mut u = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        // Logging distributions of 4 factors (3, 4, 2, 5 choices).
        let logger: [&[f64]; 4] = [
            &[0.6, 0.3, 0.1],
            &[0.4, 0.3, 0.2, 0.1],
            &[0.7, 0.3],
            &[0.2, 0.2, 0.2, 0.2, 0.2],
        ];
        // Reward: factor 1 choice 2 pays 1, plus a little per factor-0 choice, plus noise.
        let mean = |c: &[u16]| f64::from(u8::from(c[1] == 2)) + 0.1 * f64::from(c[0]);
        let draw = |u: &mut dyn FnMut() -> f64, n: usize| -> Vec<FactoredActLabel> {
            (0..n)
                .map(|_| {
                    let (mut choices, mut ps) = (Vec::new(), Vec::new());
                    for dist in logger {
                        let x = u();
                        let mut acc = 0.0;
                        let c = dist
                            .iter()
                            .position(|p| {
                                acc += p;
                                x < acc
                            })
                            .unwrap_or(dist.len() - 1);
                        choices.push(u16::try_from(c).unwrap());
                        ps.push(dist[c] as f32);
                    }
                    let r = mean(&choices) + (u() - 0.5) * 0.2;
                    FactoredActLabel {
                        propensity: ps.iter().product(),
                        choices,
                        reward: r as f32,
                        propensities: ps,
                    }
                })
                .collect()
        };
        // E[r] under the logger, and V_f of a policy setting factor f to `t_f`.
        let (e_pay, e_c0) = (0.2, 0.3 + 0.2);
        let truth = |t: &[u16]| -> f64 {
            (0..4)
                .map(|f| {
                    let pay = if f == 1 {
                        f64::from(u8::from(t[1] == 2))
                    } else {
                        e_pay
                    };
                    let c0 = if f == 0 {
                        0.1 * f64::from(t[0])
                    } else {
                        0.1 * e_c0
                    };
                    pay + c0
                })
                .sum::<f64>()
                / 4.0
        };
        let good: [u16; 4] = [2, 2, 0, 0];
        let bad: [u16; 4] = [0, 0, 1, 4];
        let logged = draw(&mut u, 50_000);
        let v = |t: &[u16; 4]| factored_value(&vec![*t; logged.len()], &logged);
        let live = factored_live_value(&logged);
        for t in [&good, &bad] {
            let (est, want) = (v(t), truth(t));
            assert!((est - want).abs() < 0.03, "{t:?}: {est} vs {want}");
        }
        assert!((live - (e_pay + 0.1 * e_c0)).abs() < 0.01, "{live}");
        assert!(v(&good) > live && live > v(&bad));
        // A realistic lockbox: 199 decisions. Every factor of `good` matches ≥ 10% of them,
        // the joint (P = 0.1 · 0.2 · 0.7 · 0.2 = 0.0028) about none.
        let small = draw(&mut u, 199);
        assert_eq!(factored_rows(&small), 199);
        for (f, g) in good.iter().enumerate() {
            let hits = small.iter().filter(|l| l.choices[f] == *g).count();
            assert!(hits >= 19, "factor {f}: {hits}");
        }
        assert!(small.iter().filter(|l| l.choices == good).count() <= 3);
        assert!(factored_value(&vec![good; 199], &small).is_finite());
        // A decision without per-factor propensities is left out: rows, value and live.
        let mut gap = small.clone();
        gap[0].propensities.clear();
        gap[1].propensities.pop();
        gap[2].propensities[0] = 0.0;
        assert_eq!(factored_rows(&gap), 196);
        for g in &gap[..3] {
            assert!(!factored_usable(Some(&good), g));
        }
        assert!(
            !factored_usable(Some(&good[..3]), &small[3]),
            "one choice per factor"
        );
        let kept: Vec<&FactoredActLabel> = small[3..].iter().collect();
        assert_eq!(
            factored_value(&vec![good; 199], &gap),
            factored_value(&vec![good; 196], &kept)
        );
        assert_eq!(factored_live_value(&gap), factored_live_value(&kept));
        // No usable row: NaN (no champion score), never 0.
        let none: Vec<FactoredActLabel> = gap[..3].to_vec();
        assert!(factored_value(&[good; 3], &none).is_nan());
        assert!(factored_live_value(&none).is_nan());
    }

    /// SNIPS (`act_value`): equal to plain IPS when the weights average 1, invariant to a
    /// common scale on the weights, and bounded by the matched rewards on a heavy tail where
    /// plain IPS explodes (Volta Gen 5's shape: a few shield-forced rows logged at p ≈ 0.006).
    #[test]
    fn snips_matches_ips_at_unit_mean_weight_is_scale_free_and_bounded() {
        let ips = |c: &[u16], l: &[ActLabel]| {
            c.iter()
                .zip(l)
                .filter(|(c, l)| **c == l.choice)
                .map(|(_, l)| f64::from(l.reward) / f64::from(l.propensity))
                .sum::<f64>()
                / l.len() as f64
        };
        let label = |choice, reward, propensity| ActLabel {
            choice,
            reward,
            propensity,
        };
        // Weights 4, 2, 0, 4/3 (mean 1.83...) → rescale propensities to mean weight exactly 1.
        let base = [
            label(0, 3.0, 0.25),
            label(1, -1.0, 0.5),
            label(2, 7.0, 0.5),
            label(0, 2.0, 0.75),
        ];
        let policy = [0u16, 1, 0, 0];
        let wsum: f64 = [4.0, 2.0, 0.0, 4.0 / 3.0].iter().sum();
        let unit: Vec<ActLabel> = base
            .iter()
            .map(|l| ActLabel {
                propensity: (f64::from(l.propensity) * wsum / 4.0) as f32,
                ..*l
            })
            .collect();
        assert!((act_value(&policy, &unit) - ips(&policy, &unit)).abs() < 1e-6);
        // Scaling every propensity by k scales every weight by 1/k: SNIPS does not move,
        // plain IPS moves by 1/k.
        let v = act_value(&policy, &base);
        assert!((v - (4.0 * 3.0 - 2.0 + 4.0 / 3.0 * 2.0) / wsum).abs() < 1e-9);
        for k in [0.01f32, 0.3, 7.0] {
            let scaled: Vec<ActLabel> = base
                .iter()
                .map(|l| ActLabel {
                    propensity: l.propensity * k,
                    ..*l
                })
                .collect();
            assert!((act_value(&policy, &scaled) - v).abs() < 1e-9);
            let ratio = ips(&policy, &scaled) / ips(&policy, &base);
            assert!((ratio - 1.0 / f64::from(k)).abs() < 1e-4, "{ratio}");
        }
        // Heavy tail: 100 decisions, reward ~240 everywhere; the logger's argmax (p 0.97) on
        // 50 rows, a forced choice logged at p 0.006 on the other 50. A policy matching all of
        // them scores ~30× the reward under plain IPS; SNIPS stays in [min r, max r].
        let tail: Vec<ActLabel> = (0..100u16)
            .map(|i| {
                label(
                    i % 2,
                    234.0 + f32::from(i % 9),
                    if i % 2 == 0 { 0.97 } else { 0.006 },
                )
            })
            .collect();
        let copy: Vec<u16> = tail.iter().map(|l| l.choice).collect();
        let mean_r = tail.iter().map(|l| f64::from(l.reward)).sum::<f64>() / 100.0;
        assert!(ips(&copy, &tail) > 50.0 * mean_r, "{}", ips(&copy, &tail));
        let s = act_value(&copy, &tail);
        assert!((234.0..=242.0).contains(&s), "{s}");
        assert_eq!(act_rows(&copy, &tail), 100);
        // No match, or only zero / non-finite propensities: NaN (no score), never 0.
        assert!(act_value(&[5; 100], &tail).is_nan());
        let bad = [
            label(0, 1.0, 0.0),
            label(0, 1.0, f32::NAN),
            label(0, 1.0, f32::INFINITY),
        ];
        assert!(act_value(&[0; 3], &bad).is_nan());
        assert_eq!(act_rows(&[0; 3], &bad), 0);
    }

    /// The factored (per-factor) value is SNIPS per factor, consistently: one factor reduces to
    /// `act_value`; scaling one factor's propensities moves nothing; a heavy-tailed factor
    /// stays inside the reward range; a factor the policy never matches is left out.
    #[test]
    fn factored_value_is_per_factor_snips() {
        let row = |choices: Vec<u16>, propensities: Vec<f32>, reward| FactoredActLabel {
            propensity: propensities.iter().product(),
            choices,
            reward,
            propensities,
        };
        let one: Vec<FactoredActLabel> = (0..40u16)
            .map(|i| {
                row(
                    vec![i % 3],
                    vec![[0.7, 0.2, 0.004][usize::from(i % 3)]],
                    f32::from(i),
                )
            })
            .collect();
        let flat: Vec<ActLabel> = one
            .iter()
            .map(|l| ActLabel {
                choice: l.choices[0],
                reward: l.reward,
                propensity: l.propensities[0],
            })
            .collect();
        for c in 0..3u16 {
            let (a, b) = (factored_value(&[[c]; 40], &one), act_value(&[c; 40], &flat));
            assert!((a - b).abs() < 1e-9, "{c}: {a} vs {b}");
            assert!((0.0..=39.0).contains(&a));
        }
        let two: Vec<FactoredActLabel> = (0..60u16)
            .map(|i| {
                row(
                    vec![i % 2, i % 3],
                    vec![[0.9, 0.003][usize::from(i % 2)], 0.3],
                    100.0 + f32::from(i % 7),
                )
            })
            .collect();
        let policy = vec![[1u16, 2]; 60];
        let v = factored_value(&policy, &two);
        assert!((100.0..=106.0).contains(&v), "{v}");
        let scaled: Vec<FactoredActLabel> = two
            .iter()
            .map(|l| {
                row(
                    l.choices.clone(),
                    vec![l.propensities[0] * 0.1, l.propensities[1]],
                    l.reward,
                )
            })
            .collect();
        assert!((factored_value(&policy, &scaled) - v).abs() < 1e-9);
        // Factor 1 never matches (choice 9): only factor 0's value remains.
        let f0 = factored_value(&vec![[1u16, 9]; 60], &two);
        let only0: Vec<ActLabel> = two
            .iter()
            .map(|l| ActLabel {
                choice: l.choices[0],
                reward: l.reward,
                propensity: l.propensities[0],
            })
            .collect();
        assert!((f0 - act_value(&[1; 60], &only0)).abs() < 1e-9);
    }

    #[test]
    fn fleet_outcomes_read_their_scope_strictly_after_the_decision() {
        use crate::spec::{OutcomeDef, Scope};
        let mut s = asg_spec();
        s.outcomes.clear();
        // Replies within 1h after an Outbound: the entity's, its group's, the fleet's.
        for (name, scope) in [
            ("own", None),
            ("grp", Some(Scope::Group)),
            ("fleet", Some(Scope::Global)),
        ] {
            s.outcomes.push(OutcomeDef {
                name: name.into(),
                query: "occurs(Reply).within(1h).count().at(Outbound)".into(),
                quantiles: Vec::new(),
                live: None,
                scope,
            });
        }
        let spec = s.compile().unwrap();
        let schema = &spec.spec.events;
        static F: [f32; 3] = [1.0, 0.0, 0.0];
        let t = |tenant, group, global, kind, ts| TapeEvent {
            tenant,
            group,
            global,
            event: SlotEvent {
                schema,
                kind,
                ts_ms: ts,
                features: &F,
            },
        };
        // Tape order: at equal ms entity events precede global ones. Entity 1 decides at
        // t = 100 (group 7). Same-ms events of other streams (entity 2's reply, a global
        // reply) are input, not label; so is everything earlier.
        let (out, reply) = (1, 4);
        let tape = [
            t(0, None, true, reply, 50),
            t(2, Some(7), false, reply, 50),
            t(1, Some(7), false, out, 100),
            t(2, Some(7), false, reply, 100),
            t(0, None, true, reply, 100),
            t(1, Some(7), false, reply, 100),
            t(0, None, true, reply, 101),
            t(0, None, true, reply, 200),
            t(2, Some(7), false, reply, 300),
            t(3, Some(8), false, reply, 400),
            t(0, None, true, reply, 3_600_100),
            t(0, None, true, reply, 3_600_101),
        ];
        let l = spec.tape_labels(&tape, 10_000_000);
        let at = |h: usize| outcome_at(&l[h], 2);
        // Entity scope is unchanged: its own later same-ms reply counts (stream order).
        assert_eq!(at(0), Some(1.0), "own");
        // Group: entity 2's reply at 300 (not the same-ms one at 100; group 8 is another).
        assert_eq!(at(1), Some(1.0), "group");
        // Global: 101, 200 and 3_600_100 (= t + 1h); not 50, not the same-ms 100.
        assert_eq!(at(2), Some(3.0), "global");
        // Only the `.at(..)` decision events are labelled.
        for (h, lh) in l.iter().take(3).enumerate() {
            let HeadLabels::Outcome(v) = lh else {
                panic!("outcome head")
            };
            assert_eq!(v.iter().flatten().count(), 1, "head {h}");
        }
        // Censored: the window is not complete before the tape end.
        let l = spec.tape_labels(&tape, 3_000_000);
        assert_eq!(outcome_at(&l[2], 2), None);
    }

    fn outcome_at(h: &HeadLabels, i: usize) -> Option<f32> {
        match h {
            HeadLabels::Outcome(v) => v[i],
            _ => panic!("outcome head"),
        }
    }

    #[test]
    fn logged_choice_rank_labels_the_choice_and_scores_ips() {
        use crate::spec::{FieldSpec, RankDef};
        let mut s = asg_spec();
        s.events.fields.push(FieldSpec {
            name: "taken".into(),
            ty: FieldType::Bool,
            slot: 3,
            width: 1,
            variants: Vec::new(),
            target_only: None,
        });
        s.events.obs_dim = 4;
        s.ranks.push(RankDef {
            name: "r".into(),
            decision: "Inbound".into(),
            candidate: "Outbound".into(),
            relevance: "occurs(Reply).within(1d).count()".into(),
            chosen: Some("taken".into()),
            propensity: Some("amount".into()),
        });
        let spec = s.compile().unwrap();
        let schema = &spec.spec.events;
        // Slots: channel [0,1], amount symlog [2] (the propensity), taken [3].
        static NO: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        static HALF: [f32; 4] = [1.0, 0.0, 0.405_465_1, 1.0]; // symlog(0.5)
        static QUARTER: [f32; 4] = [1.0, 0.0, 0.223_143_55, 1.0]; // symlog(0.25)
        let t = |tenant, group, kind, ts, f: &'static [f32]| TapeEvent {
            tenant,
            group,
            global: false,
            event: SlotEvent {
                schema,
                kind,
                ts_ms: ts,
                features: f,
            },
        };
        // Set 0 (group 7): three candidates, the logger took the middle one (p 0.5), which got
        // a reply. Set 4 (group 8): two candidates, the logger took the first (p 0.25), reply.
        let tape = [
            t(1, Some(7), 0, 0, &NO),
            t(11, Some(7), 1, 1, &NO),
            t(12, Some(7), 1, 2, &HALF),
            t(13, Some(7), 1, 3, &NO),
            t(2, Some(8), 0, 100, &NO),
            t(21, Some(8), 1, 101, &QUARTER),
            t(22, Some(8), 1, 102, &NO),
            t(12, None, 4, 10, &NO),
            t(21, None, 4, 110, &NO),
        ];
        let l = spec.tape_labels(&tape, 2 * 86_400_000);
        let HeadLabels::Rank(y) = &l[2] else {
            panic!("rank head")
        };
        // Only the logged choices are labelled.
        assert_eq!(
            y,
            &[
                None,
                None,
                Some(1.0),
                None,
                None,
                Some(1.0),
                None,
                None,
                None
            ]
        );
        let nan = f32::NAN;
        let value = |scores: &[f32]| spec.rank_value(0, &tape, y, scores);
        // Picks both logged choices: SNIPS (1·2 + 1·4) / (2 + 4) (plain IPS was
        // (1/0.5 + 1/0.25) / 2 sets = 3, three times the best reward).
        let both = [nan, 0.1, 0.9, 0.2, nan, 0.7, 0.3, nan, nan];
        let (v, rows) = value(&both);
        assert!((v - 1.0).abs() < 1e-5 && rows == 2, "{v} {rows}");
        // Ties go to the first candidate (set 4's logged choice).
        let tie = [nan, 0.1, 0.9, 0.2, nan, 0.5, 0.5, nan, nan];
        assert_eq!(value(&tie), value(&both));
        // Picks set 0's logged choice only: its reward (plain IPS: 2 / 2 sets).
        let other = [nan, 0.1, 0.9, 0.2, nan, 0.3, 0.5, nan, nan];
        let (v, rows) = value(&other);
        assert!((v - 1.0).abs() < 1e-5 && rows == 1, "{v} {rows}");
        // No finite score: no pick, no matched set: no value (NaN), 0 rows.
        let (v, rows) = value(&[nan; 9]);
        assert!(v.is_nan() && rows == 0);
        assert!(spec.rank_value(1, &tape, y, &both).0.is_nan());
    }

    /// The marginal (constant) predictor per head kind, hand-computed, and never better than a
    /// candidate that learned the labels.
    #[test]
    fn marginal_score_is_the_constant_predictor_per_head() {
        use super::marginal_score;
        use crate::spec::{FieldSpec, OutcomeDef, RankDef};
        let mut s = asg_spec();
        s.events.fields.push(FieldSpec {
            name: "taken".into(),
            ty: FieldType::Bool,
            slot: 3,
            width: 1,
            variants: Vec::new(),
            target_only: None,
        });
        s.events.obs_dim = 4;
        let number = |name: &str, quantiles: Vec<f64>| OutcomeDef {
            name: name.into(),
            query: "value(amount).sum().within(1d).at(Inbound)".into(),
            quantiles,
            live: None,
            scope: None,
        };
        s.outcomes.push(number("spend", Vec::new()));
        s.outcomes.push(number("spend_q", vec![0.1, 0.5, 0.9]));
        let rank = |name: &str, chosen: Option<&str>| RankDef {
            name: name.into(),
            decision: "Inbound".into(),
            candidate: "Outbound".into(),
            relevance: "occurs(Reply).within(1d).count()".into(),
            chosen: chosen.map(String::from),
            propensity: None,
        };
        s.ranks.push(rank("r", None));
        s.ranks.push(rank("rc", Some("taken")));
        let spec = s.compile().unwrap();
        assert_eq!(
            spec.spec.head_names(),
            [
                "measure_alert",
                "spend",
                "spend_q",
                "missed_call_reply",
                "r",
                "rc"
            ]
        );
        let near = |a: Option<f64>, b: f64| a.is_some_and(|a| (a - b).abs() < 1e-6);
        let some = |v: &[f32]| v.iter().map(|y| Some(*y)).collect::<Vec<_>>();

        // bool: every row ties at the base rate, ROC-AUC 0.5; the labels themselves score 1.
        let y = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let mut yb = some(&y);
        yb.push(None);
        let m = marginal_score(&spec, 0, &[], &HeadLabels::Outcome(yb));
        assert!(near(m, 0.5), "{m:?}");
        assert!(m.unwrap() < outcome_metric(ValueType::Bool, &y, &y));
        // number: the median (3) on every row: MAE (2 + 1 + 0 + 1 + 97) / 5.
        let y = [1.0, 2.0, 3.0, 4.0, 100.0];
        let m = marginal_score(&spec, 1, &[], &HeadLabels::Outcome(some(&y)));
        assert!(near(m, -20.2), "{m:?}");
        assert!(m.unwrap() < outcome_metric(ValueType::Number, &y, &y));
        // No constant beats the median under MAE.
        for c in [2.0, 2.9, 3.1, 4.0, 22.0] {
            assert!(outcome_metric(ValueType::Number, &[c; 5], &y) <= m.unwrap());
        }
        // quantiles 0.1 / 0.5 / 0.9 over 1..=10: each level's label quantile (1, 5, 9) on every
        // row; pinball 0.45, 1.25, 0.45, mean 2.15 / 3.
        let y: Vec<f32> = (1..=10).map(|v| v as f32).collect();
        let m = marginal_score(&spec, 2, &[], &HeadLabels::Outcome(some(&y)));
        assert!(near(m, -2.15 / 3.0), "{m:?}");
        assert!(m.unwrap() < neg_pinball(&y, &y, 0.5));
        // act: the logger's value, the mean reward; a policy that always takes the paying
        // choice scores its reward.
        let a = |choice, reward| ActLabel {
            choice,
            reward,
            propensity: 0.5,
        };
        let logged = [a(0, 1.0), a(1, 0.0), a(0, 1.0), a(1, 0.0)];
        let m = marginal_score(&spec, 3, &[], &HeadLabels::Act(logged.map(Some).to_vec()));
        assert!(near(m, 0.5), "{m:?}");
        assert!(m.unwrap() < act_value(&[0; 4], &logged));
        // factored act: the logger's value over the decisions with usable propensities.
        let f = |c: u16, reward, props: Vec<f32>| {
            Some(FactoredActLabel {
                choices: vec![c],
                reward,
                propensity: 0.5,
                propensities: props,
            })
        };
        let fl = vec![
            f(0, 1.0, vec![0.5]),
            f(1, 0.0, vec![0.5]),
            f(1, 1.0, Vec::new()),
        ];
        let m = marginal_score(&spec, 3, &[], &HeadLabels::FactoredAct(fl));
        assert!(near(m, 0.5), "{m:?}");
        // rank: a constant score through `ndcg`, whose tie order ranks the less relevant
        // first: set 7 rel [1, 0, 0] → DCG 1/log2(4) = 0.5; set 8 rel [0, 2] → 1/log2(3).
        let schema = &spec.spec.events;
        static NO: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        let t = |group, kind, ts| TapeEvent {
            tenant: 1,
            group: Some(group),
            global: false,
            event: SlotEvent {
                schema,
                kind,
                ts_ms: ts,
                features: &NO,
            },
        };
        let tape = [
            t(7, 0, 0),
            t(7, 1, 1),
            t(7, 1, 2),
            t(7, 1, 3),
            t(8, 0, 10),
            t(8, 1, 11),
            t(8, 1, 12),
        ];
        let rel = [
            None,
            Some(1.0),
            Some(0.0),
            Some(0.0),
            None,
            Some(0.0),
            Some(2.0),
        ];
        let m = marginal_score(&spec, 4, &tape, &HeadLabels::Rank(rel.to_vec()));
        let want = f64::midpoint(0.5, 1.0 / 3f64.log2());
        assert!(near(m, want), "{m:?} vs {want}");
        let sets = spec.rank_sets(0, &tape);
        let rows: Vec<usize> = (0..7).filter(|&i| rel[i].is_some()).collect();
        let ys: Vec<f32> = rows.iter().filter_map(|&i| rel[i]).collect();
        let gs: Vec<u64> = rows
            .iter()
            .filter_map(|&i| sets[i])
            .map(|g| g as u64)
            .collect();
        assert!(m.unwrap() < ndcg(&ys, &ys, &gs, crate::spec::NDCG_K));
        // rank with `chosen`: the logger's value, the mean reward of the logged choices; a
        // policy that picks set 7's paying choice and avoids set 8's scores its reward.
        let chosen = [None, None, Some(1.0), None, None, Some(0.0), None];
        let m = marginal_score(&spec, 5, &tape, &HeadLabels::Rank(chosen.to_vec()));
        assert!(near(m, 0.5), "{m:?}");
        let picks = [0.0, 0.1, 0.9, 0.2, 0.0, 0.1, 0.9];
        assert!(m.unwrap() < spec.rank_value(1, &tape, &chosen, &picks).0);
        // No labelled row, a head out of range, or labels of another kind: no score.
        assert_eq!(
            marginal_score(&spec, 0, &[], &HeadLabels::Outcome(vec![None])),
            None
        );
        assert_eq!(
            marginal_score(&spec, 9, &[], &HeadLabels::Outcome(some(&[1.0]))),
            None
        );
        assert_eq!(
            marginal_score(&spec, 0, &[], &HeadLabels::Act(vec![Some(a(0, 1.0))])),
            None
        );
    }

    #[test]
    fn ndcg_and_pinball() {
        // Group 1 ranked perfectly, group 2 inverted; group 3 has no relevant row (skipped).
        let scores = [0.9, 0.1, 0.2, 0.8, 0.5, 0.4];
        let rel = [3.0, 1.0, 3.0, 0.0, 0.0, 0.0];
        let groups = [1, 1, 2, 2, 3, 3];
        let inv = (3.0 / 3f64.log2()) / 3.0;
        assert!((ndcg(&scores, &rel, &groups, 0) - (1.0 + inv) / 2.0).abs() < 1e-9);
        assert!((ndcg(&scores, &rel, &groups[..2], 1) - 1.0).abs() < 1e-9);
        // Constant scores get the pessimistic order.
        assert!(ndcg(&[0.0, 0.0], &[1.0, 0.0], &[1, 1], 0) < 1.0);
        assert!(ndcg(&[0.0], &[0.0], &[1], 0).is_nan());
        assert!((neg_pinball(&[1.0, 1.0], &[2.0, 0.0], 0.9) + 0.5).abs() < 1e-9);
    }

    #[test]
    fn live_score_is_the_live_fields_metric_on_the_labelled_rows() {
        let mut s = asg_spec();
        let id = s.version_id();
        assert!(!s.to_json().contains("\"live\""), "unset live is omitted");
        s.outcomes[0].live = Some("amount".into());
        assert_ne!(s.version_id(), id);
        let back = ProjectSpec::from_json(&s.to_json()).unwrap();
        assert_eq!(back.outcomes[0].live.as_deref(), Some("amount"));
        let spec = s.compile().unwrap();
        let schema = &spec.spec.events;
        // `amount` (slot 2, symlog) holds the live path's P(JobBooked).
        let slots: Vec<[f32; 3]> = [0.9f32, 0.2, 0.6, 0.4, 0.7]
            .iter()
            .map(|p| [1.0, 0.0, p.ln_1p()])
            .collect();
        let events: Vec<SlotEvent<'_>> = slots
            .iter()
            .enumerate()
            .map(|(i, f)| SlotEvent {
                schema,
                kind: 0,
                ts_ms: i as i64,
                features: f,
            })
            .collect();
        // Row 4 (0.7) is unlabelled and must not count: positives {0.9, 0.4} over negatives
        // {0.2, 0.6} order 3 of 4 pairs.
        let labels = [Some(1.0), Some(0.0), Some(0.0), Some(1.0), None];
        let auc = live_score(&spec, 0, &events, &labels).unwrap();
        assert!((auc - 0.75).abs() < 1e-9, "{auc}");
        let labels = [Some(1.0), Some(0.0), Some(1.0), Some(0.0), None];
        let auc = live_score(&spec, 0, &events, &labels).unwrap();
        assert!((auc - 1.0).abs() < 1e-9, "{auc}");
        // Warm-start targets: the live value on every event, labelled or not.
        let t = super::live_targets(&spec, 0, &events).unwrap();
        // Not one of the outcome's decision points (`.at(Inbound)`): no target.
        let off = [SlotEvent {
            kind: 1,
            ..events[0]
        }];
        assert_eq!(super::live_targets(&spec, 0, &off).unwrap(), [None]);
        let want = [0.9f32, 0.2, 0.6, 0.4, 0.7];
        assert!(
            t.iter()
                .zip(want)
                .all(|(a, b)| (a.unwrap() - b).abs() < 1e-5),
            "{t:?}"
        );
        assert_eq!(
            asg_spec()
                .compile()
                .ok()
                .and_then(|c| super::live_targets(&c, 0, &events)),
            None
        );
        // A number outcome scores negative MAE on the same rows.
        let mut n = s.clone();
        n.outcomes[0].query = "value(amount).sum().within(7d).at(Inbound)".into();
        let ns = n.compile().unwrap();
        let mae = live_score(&ns, 0, &events, &[Some(1.0), None, None, None, Some(0.5)]).unwrap();
        assert!((mae + (0.1 + 0.2) / 2.0).abs() < 1e-5, "{mae}");
        // No live field, no labelled row, or a labelled row without the field: undefined.
        assert_eq!(
            asg_spec()
                .compile()
                .ok()
                .and_then(|c| live_score(&c, 0, &events, &labels)),
            None
        );
        assert_eq!(live_score(&spec, 0, &events, &[None; 5]), None);
        let bare: [f32; 2] = [1.0, 0.0];
        let short = [SlotEvent {
            schema,
            kind: 0,
            ts_ms: 0,
            features: &bare,
        }];
        assert_eq!(live_score(&spec, 0, &short, &[Some(1.0)]), None);
        // Validation: the field exists and is a number.
        for bad in ["channel", "nope"] {
            let mut b = s.clone();
            b.outcomes[0].live = Some(bad.into());
            assert!(b
                .validate()
                .unwrap_err()
                .to_string()
                .contains("number field"));
        }
    }

    #[test]
    fn metrics() {
        assert!(
            (roc_auc(&[0.1, 0.4, 0.35, 0.8], &[false, false, true, true]) - 0.75).abs() < 1e-12
        );
        assert_eq!(roc_auc(&[0.1, 0.2], &[true, true]), 0.5);
        // One class ranks nothing under ROC-AUC; a number head needs only a labelled row.
        let one = HeadLabels::Outcome(vec![Some(1.0), None, Some(1.0)]);
        let two = HeadLabels::Outcome(vec![Some(1.0), None, Some(0.0)]);
        assert!(!ranks_models(Some(ValueType::Bool), &one));
        assert!(ranks_models(Some(ValueType::Bool), &two));
        assert!(ranks_models(Some(ValueType::Number), &one));
        assert!(!ranks_models(None, &HeadLabels::Outcome(vec![None])));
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
    }

    #[test]
    fn declared_propensity_skips_missing_or_non_positive_rows_for_act_and_rank() {
        use crate::spec::{FieldSpec, RankDef};
        // Plain act declaring `propensity: Some("amount")`: missing, zero, negative and non-finite
        // propensities must yield `0.0` (excluded from IPS) instead of silently substituting `1.0`.
        let mut s = asg_spec();
        s.acts[0].propensity = Some("amount".into());
        let spec = s.compile().unwrap();
        let schema = &spec.spec.events;
        let symlog = |x: f32| x.signum() * (1.0 + x.abs()).ln();
        let f_ok = [1.0, 0.0, symlog(0.5)];
        let f_zero = [1.0, 0.0, 0.0];
        let f_neg = [1.0, 0.0, symlog(-0.5)];
        let f_nan = [1.0, 0.0, f32::NAN];
        let f_inf = [1.0, 0.0, f32::INFINITY];
        let f_short = [1.0, 0.0]; // slot 2 (amount) absent
        fn ev<'a>(
            schema: &'a EventSchema,
            kind: u16,
            ts_ms: i64,
            features: &'a [f32],
        ) -> SlotEvent<'a> {
            SlotEvent {
                schema,
                kind,
                ts_ms,
                features,
            }
        }
        let events = [
            ev(schema, 1, 0, &f_ok),
            ev(schema, 1, 1, &f_zero),
            ev(schema, 1, 2, &f_neg),
            ev(schema, 1, 3, &f_nan),
            ev(schema, 1, 4, &f_inf),
            ev(schema, 1, 5, &f_short),
            ev(schema, 4, 100, &f_zero), // Reply within 1d so every Outbound has reward 1.0
        ];
        let HeadLabels::Act(act) = &spec.labels(&events, 2 * 86_400_000)[1] else {
            panic!("act head")
        };
        assert_eq!(
            act[0].map(|l| (l.choice, l.reward, (l.propensity - 0.5).abs() < 1e-5)),
            Some((0, 1.0, true))
        );
        let bad_logged: Vec<ActLabel> = act[1..6]
            .iter()
            .enumerate()
            .map(|(i, label)| {
                let l = label.expect("decision still labelled for reward");
                assert_eq!(
                    l.propensity,
                    0.0,
                    "invalid propensity at index {} must not default to 1.0",
                    i + 1
                );
                l
            })
            .collect();
        let picks = vec![0u16; bad_logged.len()];
        assert!(act_value(&picks, &bad_logged).is_nan());
        assert_eq!(act_rows(&picks, &bad_logged), 0);
        assert_eq!(act_sums(&picks, &bad_logged).n, 0);
        assert_eq!(act_live_sums(&bad_logged).n, 0);
        // Undeclared propensity (`None`) still defaults to `1.0`.
        let mut undef = s.clone();
        undef.acts[0].propensity = None;
        let HeadLabels::Act(default_act) =
            &undef.compile().unwrap().labels(&events, 2 * 86_400_000)[1]
        else {
            panic!("act head")
        };
        assert!(default_act[..6]
            .iter()
            .all(|l| l.is_some_and(|x| (x.propensity - 1.0).abs() < 1e-6)));

        // Logged-choice rank declaring `propensity: Some("amount")`: sets whose chosen candidate
        // has missing/zero/negative/non-finite propensity are skipped, never given `1.0`.
        let mut rspec = asg_spec();
        rspec.events.fields.push(FieldSpec {
            name: "taken".into(),
            ty: FieldType::Bool,
            slot: 3,
            width: 1,
            variants: Vec::new(),
            target_only: None,
        });
        rspec.events.obs_dim = 4;
        rspec.ranks.push(RankDef {
            name: "r".into(),
            decision: "Inbound".into(),
            candidate: "Outbound".into(),
            relevance: "occurs(Reply).within(1d).count()".into(),
            chosen: Some("taken".into()),
            propensity: Some("amount".into()),
        });
        let compiled = rspec.compile().unwrap();
        let rschema = &compiled.spec.events;
        let r_no = [1.0, 0.0, 0.0, 0.0];
        let r_ok = [1.0, 0.0, symlog(0.5), 1.0];
        let r_zero = [1.0, 0.0, 0.0, 1.0];
        let r_neg = [1.0, 0.0, symlog(-0.25), 1.0];
        let r_nan = [1.0, 0.0, f32::NAN, 1.0];
        let r_short = [1.0, 0.0]; // amount and taken absent on event; test via direct rank_value
        fn te<'a>(
            schema: &'a EventSchema,
            tenant: u32,
            group: Option<u64>,
            kind: u16,
            ts_ms: i64,
            features: &'a [f32],
        ) -> TapeEvent<'a> {
            TapeEvent {
                tenant,
                group,
                global: false,
                event: SlotEvent {
                    schema,
                    kind,
                    ts_ms,
                    features,
                },
            }
        }
        // Four bad sets (zero, negative, NaN, missing slot) and one valid set (p = 0.5, reward 1).
        let bad_tape = [
            te(rschema, 1, Some(1), 0, 0, &r_no),
            te(rschema, 11, Some(1), 1, 1, &r_zero),
            te(rschema, 2, Some(2), 0, 10, &r_no),
            te(rschema, 21, Some(2), 1, 11, &r_neg),
            te(rschema, 3, Some(3), 0, 20, &r_no),
            te(rschema, 31, Some(3), 1, 21, &r_nan),
            te(rschema, 4, Some(4), 0, 30, &r_no),
            te(rschema, 41, Some(4), 1, 31, &r_short),
        ];
        let bad_labels = [
            None,
            Some(1.0),
            None,
            Some(1.0),
            None,
            Some(1.0),
            None,
            Some(1.0),
        ];
        let scores = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let (v, rows) = compiled.rank_value(0, &bad_tape, &bad_labels, &scores);
        assert!(v.is_nan() && rows == 0, "all bad sets skipped: {v} {rows}");

        // Mix one valid set (reward 2.0, p = 0.5) with a zero-propensity set (reward 100.0):
        // the bad set must be skipped so value is 2.0 over 1 row.
        let mixed_tape = [
            te(rschema, 1, Some(1), 0, 0, &r_no),
            te(rschema, 11, Some(1), 1, 1, &r_zero),
            te(rschema, 2, Some(2), 0, 10, &r_no),
            te(rschema, 21, Some(2), 1, 11, &r_ok),
        ];
        let mixed_labels = [None, Some(100.0), None, Some(2.0)];
        let mixed_scores = [0.0, 1.0, 0.0, 1.0];
        let (v, rows) = compiled.rank_value(0, &mixed_tape, &mixed_labels, &mixed_scores);
        assert!((v - 2.0).abs() < 1e-5 && rows == 1, "{v} {rows}");

        // Undeclared rank propensity defaults to `1.0`.
        let mut r_undef = rspec;
        r_undef.ranks[0].propensity = None;
        let compiled_undef = r_undef.compile().unwrap();
        let (v, rows) = compiled_undef.rank_value(0, &mixed_tape, &mixed_labels, &mixed_scores);
        assert!((v - 51.0).abs() < 1e-5 && rows == 2, "{v} {rows}");
    }
}
