//! Rescore the champion on a candidate's lockbox when the two specs differ (eval in the job
//! after a head-set change: `watt-rl try --drop-head` / `--add-outcome`, a sync that adds or
//! drops an outcome). The champion was trained on its own spec, so it is loaded with that spec
//! (never the candidate's: "champion has 3 heads, the spec 2"), fed the candidate's lockbox
//! gathered by field name into its own input layout ([`Mind::new`]), and its predictions are
//! mapped onto the candidate's heads with [`head_map`]. A new head has no champion prediction; `decide` judges it against `live`.
//!
//! ```ignore
//! let r = champion_rescore(&champion_spec, &champion_bytes, &candidate_spec, &lockbox, &[])?;
//! // Never grade the champion on rows it trained on: drop them for every scorer (paired).
//! exclude_champion_training(&lockbox, &mut labels, champion_cutoff_ms);
//! let scores = champion_scores(&candidate_spec.compile()?, &r, &lockbox, &labels, champion_cutoff_ms);
//! // OutcomeEval.champion = scores[k] for every candidate head k (None = new head);
//! // The candidate and live are scored on the same `labels`.
//! ```
//!
//! ## The champion's training cutoff
//!
//! A champion trained on exactly the records before its dataset's lockbox cutoff, and a later
//! lockbox can start before it (the tape builder moves the cutoff back to power the lockbox).
//! `champion_cutoff_ms` is that cutoff, from the champion's promoted ledger row
//! (`ContentStore::champion_cutoff_ms` of its `lockbox` version, else the row's `ts_ms`, a
//! conservative upper bound); it covers its teachers and ancestors too. The eval records it in
//! `JobEval::champion_cutoff_ms`.

use watt_train_schema::outcome::ValueType;
use watt_train_schema::score::{
    act_live_sums, act_sums, act_value, factored_live_sums, factored_sums, factored_value, ndcg,
    neg_pinball, outcome_metric, ranks_models, ActLabel, CompiledSpec, FactoredActLabel,
    HeadLabels, TapeEvent,
};
use watt_train_schema::spec::{head_map, HeadMap, ImportanceSums, ProjectSpec, NDCG_K};

use crate::event::{Event, FieldDesc};
use crate::mind::{Act, Head, Mind};

/// The champion's predictions for one candidate head, one entry per lockbox event.
#[derive(Debug, Clone, PartialEq)]
pub enum HeadPreds {
    /// Outcome or rank head: the champion's value after the event (`P(true)` for a bool
    /// outcome, the (median) value for a number outcome, the relevance score for a rank head);
    /// `NaN` where it has none (global events, events it could not read).
    Value(Vec<f32>),
    /// Quantile outcome head (the candidate declares `quantiles` and the champion exports the
    /// same levels): the champion's value per level, `levels.len()` per event, event-major;
    /// `NaN` where it has none. Scored by mean pinball over the levels, like the candidate.
    Quantiles { levels: Vec<f64>, values: Vec<f32> },
    /// Act head: the champion's choice per factor (one factor for a single-discrete act),
    /// `factors` entries per event, event-major; [`NO_CHOICE`] where it has none.
    Act { factors: usize, choices: Vec<u16> },
}

/// [`HeadPreds::Act`]'s "no prediction at this event".
pub const NO_CHOICE: u16 = u16::MAX;

impl HeadPreds {
    /// Act head: the choices (one per factor) at event `i`; `None` where there is no
    /// prediction or for a value head.
    #[must_use]
    pub fn choices(&self, i: usize) -> Option<&[u16]> {
        let Self::Act { factors, choices } = self else {
            return None;
        };
        let c = choices.get(i * factors..(i + 1) * factors)?;
        (!c.contains(&NO_CHOICE)).then_some(c)
    }
}

/// [`champion_rescore`]'s result.
#[derive(Debug, Clone, PartialEq)]
pub struct ChampionRescore {
    /// The champion's heads against the candidate's ([`head_map`]).
    pub map: HeadMap,
    /// Per candidate head ([`ProjectSpec::head_names`] order): the champion's predictions on
    /// every lockbox event for a shared head, `None` for a new one.
    pub heads: Vec<Option<HeadPreds>>,
    /// Lockbox events the champion could not read (an event kind its schema does not have, or
    /// a failed step); they have no prediction.
    pub unread: usize,
}

/// One lockbox record as an [`Event`] in the candidate's tape layout.
struct Row<'a> {
    t: &'a TapeEvent<'a>,
    entity: u64,
    text: Option<(f32, &'a [i8])>,
}

impl Event for Row<'_> {
    const FIELDS: &'static [FieldDesc] = &[];
    const KINDS: &'static [&'static str] = &[];
    const OBS_DIM: usize = usize::MAX;
    fn entity(&self) -> u64 {
        self.entity
    }
    fn ts_ms(&self) -> i64 {
        self.t.event.ts_ms
    }
    fn kind(&self) -> u16 {
        self.t.event.kind
    }
    fn encode(&self, slot: &mut [f32]) {
        let f = self.t.event.features;
        let n = f.len().min(slot.len());
        slot[..n].copy_from_slice(&f[..n]);
        slot[n..].fill(0.0);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        self.text
    }
    fn group(&self) -> Option<u64> {
        self.t.group
    }
    fn global(&self) -> bool {
        self.t.global
    }
}

/// Which champion head serves a candidate head.
enum Serve {
    Value(Head),
    Quantiles(Head, Vec<f64>),
    /// The act handle and its factor widths (one entry for a single-discrete act).
    Act(Act, Vec<usize>),
}

/// The champion's predictions on the candidate's lockbox, per candidate head.
///
/// - `champion_spec` / `champion`: the champion's own spec (Mission Control's
///   `GET /v1/projects/{p}/spec?version=<spec_version of its promoted ledger row>`) and bytes.
///   [`Mind`] is built with that spec, so the champion's head count always matches.
/// - `candidate_spec`: the spec the job trains; `lockbox`: its lockbox events in tape order,
///   decoded with the candidate's schema (`SlotEvent::schema` = `candidate_spec.events`).
/// - `text`: per lockbox event the tape's `(scale, emb)` of the text field, or empty for none;
///   used only when the champion's schema has a text field of that width.
///
/// Each event is gathered into the champion's input by field name ([`Mind::new`]); an event of
/// a kind the champion does not know is not observed ([`ChampionRescore::unread`]). Predictions
/// are read after each event, as the candidate's are.
///
/// # Errors
/// A champion that does not load against its own spec.
pub fn champion_rescore(
    champion_spec: &ProjectSpec,
    champion: &[u8],
    candidate_spec: &ProjectSpec,
    lockbox: &[TapeEvent<'_>],
    text: &[Option<(f32, &[i8])>],
) -> Result<ChampionRescore, String> {
    let map = head_map(champion_spec, candidate_spec);
    let mut tenants: Vec<u32> = lockbox.iter().map(|t| t.tenant).collect();
    tenants.sort_unstable();
    tenants.dedup();
    // Every lockbox entity's state must survive the whole replay: entities hash to SHARDS shards
    // unevenly, so room for all of them in every shard (a lockbox is small).
    let mind = Mind::new(
        candidate_spec,
        champion_spec,
        champion,
        (tenants.len() + 1) * crate::mind::SHARDS,
    )
    .map_err(|e| format!("champion does not load against its own spec: {e}"))?;

    let names = candidate_spec.head_names();
    let n_out = candidate_spec.outcomes.len();
    let n_act = candidate_spec.acts.len();
    let serve: Vec<Option<Serve>> = names
        .iter()
        .enumerate()
        .map(|(k, name)| {
            map.shared[k]?;
            if (n_out..n_out + n_act).contains(&k) {
                let a = &candidate_spec.acts[k - n_out];
                let widths = if a.factors.is_empty() {
                    vec![a.choices.len()]
                } else {
                    a.factors.iter().map(|f| f.choices.len()).collect()
                };
                Some(Serve::Act(mind.act(name)?, widths))
            } else {
                let h = mind.head(name)?;
                let levels = candidate_spec
                    .outcomes
                    .get(k)
                    .map(|o| o.quantiles.clone())
                    .unwrap_or_default();
                // A champion that exports the same levels is scored on them; else on its value.
                if !levels.is_empty() && mind.levels(h).as_deref() == Some(levels.as_slice()) {
                    Some(Serve::Quantiles(h, levels))
                } else {
                    Some(Serve::Value(h))
                }
            }
        })
        .collect();
    let n = lockbox.len();
    let mut heads: Vec<Option<HeadPreds>> = serve
        .iter()
        .map(|s| {
            s.as_ref().map(|s| match s {
                Serve::Value(_) => HeadPreds::Value(vec![f32::NAN; n]),
                Serve::Quantiles(_, l) => HeadPreds::Quantiles {
                    levels: l.clone(),
                    values: vec![f32::NAN; n * l.len()],
                },
                Serve::Act(_, w) => HeadPreds::Act {
                    factors: w.len(),
                    choices: vec![NO_CHOICE; n * w.len()],
                },
            })
        })
        .collect();
    let width = candidate_spec
        .acts
        .iter()
        .map(watt_train_schema::spec::ActDef::width)
        .max()
        .unwrap_or(0);
    let mut scores = vec![0.0f32; width];
    let mut unread = 0usize;
    for (i, t) in lockbox.iter().enumerate() {
        let entity = if t.global { 0 } else { u64::from(t.tenant) };
        let e = Row {
            t,
            entity,
            text: text.get(i).copied().flatten(),
        };
        if mind.observe(&e).is_err() {
            unread += 1;
            continue;
        }
        if t.global {
            continue;
        }
        for (s, h) in serve.iter().zip(heads.iter_mut()) {
            match (s, h) {
                (Some(Serve::Value(hd)), Some(HeadPreds::Value(v))) => {
                    v[i] = mind.p(*hd, entity).unwrap_or(f32::NAN);
                }
                (Some(Serve::Quantiles(hd, l)), Some(HeadPreds::Quantiles { values, .. })) => {
                    let out = &mut values[i * l.len()..(i + 1) * l.len()];
                    if mind.quantiles(*hd, entity, out).is_none() {
                        out.fill(f32::NAN);
                    }
                }
                (Some(Serve::Act(a, w)), Some(HeadPreds::Act { factors, choices }))
                    if mind.choose(*a, entity, &mut scores).is_some() =>
                {
                    let out = &mut choices[i * *factors..(i + 1) * *factors];
                    let mut at = 0usize;
                    for (o, &wd) in out.iter_mut().zip(w) {
                        *o = argmax(scores.get(at..at + wd).unwrap_or(&[]));
                        at += wd;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(ChampionRescore { map, heads, unread })
}

/// Drop every label at a lockbox event before the champion's training cutoff (`ts_ms <
/// champion_cutoff_ms`): the champion trained on those rows. Apply it to the labels every scorer
/// uses (candidate, champion and live) so all are scored on the same rows (paired). A rank
/// head's candidate set is dropped whole when any of its candidates precedes the cutoff. Returns
/// per head the labelled rows dropped; all zero for `None`.
pub fn exclude_champion_training(
    lockbox: &[TapeEvent<'_>],
    labels: &mut [HeadLabels],
    champion_cutoff_ms: Option<i64>,
) -> Vec<u64> {
    match champion_cutoff_ms {
        Some(cut) => mask_rows(lockbox, labels, |ts| ts < cut),
        None => vec![0; labels.len()],
    }
}

/// `labels` cut to each window `[origins_ms[i], origins_ms[i + 1])` (the last open-ended; the
/// evidence blocks' starts, as [`block_labels`] cuts them): one label set per window, every
/// label outside the window dropped (a rank set whole when any candidate is outside). Score the
/// candidate, champion and live on each to fill `OutcomeEval::origins`
/// ([`watt_train_schema::spec::RollingOrigin`]); rows before `origins_ms[0]` (the lineage
/// cutoff) are in no window.
#[must_use]
pub fn origin_labels(
    lockbox: &[TapeEvent<'_>],
    labels: &[HeadLabels],
    origins_ms: &[i64],
) -> Vec<Vec<HeadLabels>> {
    (0..origins_ms.len())
        .map(|i| {
            let (lo, hi) = (origins_ms[i], origins_ms.get(i + 1).copied());
            let mut l = labels.to_vec();
            mask_rows(lockbox, &mut l, |ts| ts < lo || hi.is_some_and(|h| ts >= h));
            l
        })
        .collect()
}

/// Head `head`'s evidence blocks ([`watt_train_schema::rolling::evidence_blocks`] of its
/// labelled rows after `lineage_cutoff_ms`; on a bool head with each row's class, so the
/// block count is `min(⌊√n⌋, n_minority)`), each with `labels` cut to it as [`origin_labels`]
/// cuts a window: score the candidate, champion and live on each block's labels exactly as on
/// the whole lockbox and keep head `head`'s scores, one
/// `RollingOrigin { origin_ms: start, rows: the head's labelled rows in the block, .. }` per
/// block returned. `spec` is the candidate's (head `head` indexes its heads, outcomes first).
///
/// A block whose labels still cannot rank models under the head's metric
/// ([`watt_train_schema::score::ranks_models`]: one class on a bool head's ROC-AUC) is cut but
/// not returned: it is no paired unit (every model scores `0.5` there, a zero delta that pulls
/// the posterior to `0`). The other blocks keep their cut.
#[must_use]
pub fn block_labels(
    spec: &CompiledSpec,
    lockbox: &[TapeEvent<'_>],
    labels: &[HeadLabels],
    head: usize,
    lineage_cutoff_ms: Option<i64>,
) -> Vec<((i64, i64), Vec<HeadLabels>)> {
    let t = spec.outcome_types().get(head).copied();
    let rows: Vec<usize> = labels.get(head).map_or_else(Vec::new, |l| {
        (0..lockbox.len()).filter(|&i| l.labelled(i)).collect()
    });
    let ts: Vec<i64> = rows.iter().map(|&i| lockbox[i].event.ts_ms).collect();
    let class: Option<Vec<bool>> = match (t, labels.get(head)) {
        (Some(ValueType::Bool), Some(HeadLabels::Outcome(y))) => Some(
            rows.iter()
                .map(|&i| y[i].is_some_and(|v| v >= 0.5))
                .collect(),
        ),
        _ => None,
    };
    let blocks =
        watt_train_schema::rolling::evidence_blocks(lineage_cutoff_ms, &ts, class.as_deref());
    let starts: Vec<i64> = blocks.iter().map(|b| b.0).collect();
    let mut cut = origin_labels(lockbox, labels, &starts);
    if let (Some(last), Some(&(_, end))) = (cut.last_mut(), blocks.last()) {
        mask_rows(lockbox, last, |t| t >= end);
    }
    blocks
        .into_iter()
        .zip(cut)
        .filter(|(_, l)| l.get(head).is_some_and(|h| ranks_models(t, h)))
        .collect()
}

/// Drop every label at a lockbox event whose `ts_ms` is `out`, and every rank set with a
/// candidate there. Returns per head the labelled rows dropped.
fn mask_rows(
    lockbox: &[TapeEvent<'_>],
    labels: &mut [HeadLabels],
    out: impl Fn(i64) -> bool,
) -> Vec<u64> {
    let gone = |i: usize| lockbox.get(i).is_some_and(|t| out(t.event.ts_ms));
    // Rank sets (group ids) with a candidate outside.
    let stale: std::collections::HashSet<u64> = lockbox
        .iter()
        .filter(|t| out(t.event.ts_ms))
        .filter_map(|t| t.group)
        .collect();
    let in_stale = |i: usize| {
        lockbox
            .get(i)
            .and_then(|t| t.group)
            .is_some_and(|g| stale.contains(&g))
    };
    fn drop<T>(v: &mut [Option<T>], gone: impl Fn(usize) -> bool) -> u64 {
        let mut n = 0u64;
        for (i, x) in v.iter_mut().enumerate() {
            if x.is_some() && gone(i) {
                *x = None;
                n += 1;
            }
        }
        n
    }
    labels
        .iter_mut()
        .map(|l| match l {
            HeadLabels::Outcome(v) => drop(v, gone),
            HeadLabels::Act(v) => drop(v, gone),
            HeadLabels::FactoredAct(v) => drop(v, gone),
            HeadLabels::Rank(v) => drop(v, |i| gone(i) || in_stale(i)),
        })
        .collect()
}

fn argmax(s: &[f32]) -> u16 {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in s.iter().enumerate() {
        if v.is_finite() && best.is_none_or(|(_, bv)| v > bv) {
            best = Some((i, v));
        }
    }
    best.and_then(|(i, _)| u16::try_from(i).ok())
        .unwrap_or(NO_CHOICE)
}

/// The champion's lockbox score per candidate head with the candidate's derived metric on the
/// candidate's `labels` (`CompiledSpec::tape_labels` of the same `lockbox`): what eval-in-job
/// writes to `OutcomeEval.champion`. Outcomes: `outcome_metric` (ROC-AUC / negative MAE) on the
/// labelled rows; acts: `act_value` of the champion's choices on the labelled decisions, a
/// factored act the per-factor SNIPS `factored_value` of its per-factor argmax choices (on the
/// decisions with a usable per-factor propensity: score the candidate with the same function,
/// `rows` = `factored_rows`, `live` = `factored_live_value`); ranks: `ndcg@NDCG_K` over
/// `CompiledSpec::rank_sets`, or with a logged `chosen` field the SNIPS
/// `CompiledSpec::rank_value` of the champion's argmax picks. `None` for a new head, or a score that is not finite (no
/// labelled row the champion read).
///
/// `champion_cutoff_ms`: the champion's training cutoff (module docs). The champion is never
/// scored on a row before it, whatever `labels` holds; pass the same value to
/// [`exclude_champion_training`] on the labels the candidate and live are scored with, so all
/// are compared on the same rows.
#[must_use]
pub fn champion_scores(
    candidate: &CompiledSpec,
    rescore: &ChampionRescore,
    lockbox: &[TapeEvent<'_>],
    labels: &[HeadLabels],
    champion_cutoff_ms: Option<i64>,
) -> Vec<Option<f64>> {
    let mut labels = labels.to_vec();
    exclude_champion_training(lockbox, &mut labels, champion_cutoff_ms);
    let types = candidate.outcome_types();
    let spec = &candidate.spec;
    let (n_out, n_act) = (spec.outcomes.len(), spec.acts.len());
    let n = lockbox.len();
    rescore
        .heads
        .iter()
        .zip(&labels)
        .enumerate()
        .map(|(k, (preds, l))| {
            let s = match (preds.as_ref()?, l) {
                (HeadPreds::Value(p), HeadLabels::Outcome(y)) => {
                    let (rows, ys) = labelled(y, n, |_| true);
                    let ps: Vec<f32> = rows.iter().map(|&i| p[i]).collect();
                    outcome_metric(*types.get(k)?, &ps, &ys)
                }
                (HeadPreds::Quantiles { levels, values }, HeadLabels::Outcome(y)) => {
                    // Mean pinball over the levels: the candidate's own quantile metric.
                    let (rows, ys) = labelled(y, n, |_| true);
                    let l = levels.len();
                    let total: f64 = (0..l)
                        .map(|j| {
                            let ps: Vec<f32> = rows.iter().map(|&i| values[i * l + j]).collect();
                            neg_pinball(&ps, &ys, levels[j])
                        })
                        .sum();
                    total / l.max(1) as f64
                }
                (HeadPreds::Value(p), HeadLabels::Rank(y))
                    if spec
                        .ranks
                        .get(k.checked_sub(n_out + n_act)?)?
                        .chosen
                        .is_some() =>
                {
                    candidate.rank_value(k - n_out - n_act, lockbox, y, p).0
                }
                (HeadPreds::Value(p), HeadLabels::Rank(y)) => {
                    let sets = candidate.rank_sets(k.checked_sub(n_out + n_act)?, lockbox);
                    let (rows, ys) = labelled(y, n.min(sets.len()), |i| sets[i].is_some());
                    let ps: Vec<f32> = rows.iter().map(|&i| p[i]).collect();
                    let gs: Vec<u64> = rows
                        .iter()
                        .filter_map(|&i| sets[i])
                        .map(|g| g as u64)
                        .collect();
                    ndcg(&ps, &ys, &gs, NDCG_K)
                }
                (h @ HeadPreds::Act { .. }, HeadLabels::Act(y)) => {
                    let (cs, ls): (Vec<u16>, Vec<ActLabel>) = (0..n.min(y.len()))
                        .filter_map(|i| Some((h.choices(i)?[0], y[i]?)))
                        .unzip();
                    act_value(&cs, &ls)
                }
                (h @ HeadPreds::Act { .. }, HeadLabels::FactoredAct(y)) => {
                    // Per-factor IPS (`factored_value`), never the joint index: the joint
                    // argmax almost never matches a logged decision.
                    let (cs, ls): (Vec<&[u16]>, Vec<&FactoredActLabel>) = (0..n.min(y.len()))
                        .filter_map(|i| Some((h.choices(i)?, y[i].as_ref()?)))
                        .unzip();
                    factored_value(&cs, &ls)
                }
                _ => return None,
            };
            s.is_finite().then_some(s)
        })
        .collect()
}

/// Per candidate head, the [`ImportanceSums`] of `rescore`'s choices (the candidate's own, or
/// the champion's) on an act head's labelled decisions, the decisions [`champion_scores`]
/// scores (the same `champion_cutoff_ms`): one per factor (a plain act: one), empty for every
/// other head and where `rescore` predicts nothing. An eval writer puts them, per evidence
/// block ([`block_labels`]), in `RollingOrigin::candidate_is` / `champion_is`, with
/// [`live_act_sums`] in `live_is` and [`act_reward_range`] in `reward_min` / `reward_max`; on
/// the whole lockbox, `ImportanceSums::ess` / `support` per factor are `OutcomeEval::ess` /
/// `support`.
#[must_use]
pub fn act_sums_by_head(
    rescore: &ChampionRescore,
    lockbox: &[TapeEvent<'_>],
    labels: &[HeadLabels],
    champion_cutoff_ms: Option<i64>,
) -> Vec<Vec<ImportanceSums>> {
    let mut labels = labels.to_vec();
    exclude_champion_training(lockbox, &mut labels, champion_cutoff_ms);
    let n = lockbox.len();
    rescore
        .heads
        .iter()
        .zip(&labels)
        .map(|(preds, l)| match (preds, l) {
            (Some(h @ HeadPreds::Act { .. }), HeadLabels::Act(y)) => {
                let (cs, ls): (Vec<u16>, Vec<ActLabel>) = (0..n.min(y.len()))
                    .filter_map(|i| Some((h.choices(i)?[0], y[i]?)))
                    .unzip();
                vec![act_sums(&cs, &ls)]
            }
            (Some(h @ HeadPreds::Act { .. }), HeadLabels::FactoredAct(y)) => {
                let (cs, ls): (Vec<&[u16]>, Vec<&FactoredActLabel>) = (0..n.min(y.len()))
                    .filter_map(|i| Some((h.choices(i)?, y[i].as_ref()?)))
                    .unzip();
                factored_sums(&cs, &ls)
            }
            _ => Vec::new(),
        })
        .collect()
}

/// Per head, the logging policy's [`ImportanceSums`] on an act head's labelled decisions (one
/// entry: every weight `1`), empty for every other head: `RollingOrigin::live_is`.
#[must_use]
pub fn live_act_sums(labels: &[HeadLabels]) -> Vec<Vec<ImportanceSums>> {
    labels
        .iter()
        .map(|l| match l {
            HeadLabels::Act(y) => {
                let ls: Vec<ActLabel> = y.iter().flatten().copied().collect();
                vec![act_live_sums(&ls)]
            }
            HeadLabels::FactoredAct(y) => {
                vec![factored_live_sums(&y.iter().flatten().collect::<Vec<_>>())]
            }
            _ => Vec::new(),
        })
        .collect()
}

/// The smallest and largest reward among an act head's labelled decisions
/// (`RollingOrigin::reward_min` / `reward_max`); `None` for another head or no decision.
#[must_use]
pub fn act_reward_range(labels: &HeadLabels) -> Option<(f64, f64)> {
    let r: Vec<f64> = match labels {
        HeadLabels::Act(y) => y.iter().flatten().map(|l| f64::from(l.reward)).collect(),
        HeadLabels::FactoredAct(y) => y.iter().flatten().map(|l| f64::from(l.reward)).collect(),
        _ => return None,
    };
    let lo = r.iter().copied().reduce(f64::min)?;
    Some((lo, r.iter().copied().fold(lo, f64::max)))
}

/// The rows below `n` with a label in `y` that `keep` accepts, and their labels.
fn labelled(y: &[Option<f32>], n: usize, keep: impl Fn(usize) -> bool) -> (Vec<usize>, Vec<f32>) {
    let rows: Vec<usize> = (0..n.min(y.len()))
        .filter(|&i| y[i].is_some() && keep(i))
        .collect();
    let ys = rows.iter().filter_map(|&i| y[i]).collect();
    (rows, ys)
}

#[cfg(test)]
mod tests {
    use super::{argmax, NO_CHOICE};

    #[test]
    fn argmax_skips_non_finite_values() {
        assert_eq!(argmax(&[f32::NAN, 0.5]), 1);
        assert_eq!(argmax(&[f32::INFINITY, 0.5]), 1);
        assert_eq!(argmax(&[0.5, f32::NAN, 0.2]), 0);
        assert_eq!(argmax(&[f32::NAN, f32::NEG_INFINITY]), NO_CHOICE);
        assert_eq!(argmax(&[]), NO_CHOICE);
    }
}
