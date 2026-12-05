//! Rescore the champion on a candidate's lockbox when the two specs differ (eval in the job
//! after a head-set change: `watt-rl try --drop-head` / `--add-outcome`, a sync that adds or
//! drops an outcome). The champion was trained on its own spec, so it is loaded with that spec
//! (never the candidate's: "champion has 3 heads, the spec 2"), fed the lockbox re-encoded for
//! its own event schema, and its predictions are mapped onto the candidate's heads with
//! [`head_map`]. A new head has no champion prediction; `decide` judges it against `live`.
//!
//! ```ignore
//! let r = champion_rescore(&champion_spec, &champion_bytes, &candidate_spec, &lockbox, &[])?;
//! let scores = champion_scores(&candidate_spec.compile()?, &r, &lockbox, &labels);
//! // OutcomeEval.champion = scores[k] for every candidate head k (None = new head).
//! ```

use watt_train_schema::outcome::EventAccess;
use watt_train_schema::score::{
    act_value, ndcg, neg_pinball, outcome_metric, ActLabel, CompiledSpec, HeadLabels, SlotEvent,
    TapeEvent,
};
use watt_train_schema::spec::{head_map, FieldType, HeadMap, ProjectSpec, NDCG_K};

use crate::event::{DynEvent, Value};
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

/// One champion field fed from the candidate's tape: the field's name in both schemas.
struct Feed<'a> {
    name: &'a str,
    ty: FieldType,
    variants: &'a [String],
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
/// Each event is re-encoded for the champion's schema by field name through
/// [`DynEvent`]: a field of the same name and type is carried over (a category only when the
/// champion has that variant), any other champion field is [`Value::Missing`], and candidate
/// fields the champion does not know are skipped. An event of a kind the champion does not
/// know is not observed ([`ChampionRescore::unread`]). Predictions are read after each event,
/// as the candidate's are (the outcome label of event `i` is about what follows it).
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
        champion_spec,
        champion,
        (tenants.len() + 1) * crate::mind::SHARDS,
    )
    .map_err(|e| format!("champion does not load against its own spec: {e}"))?;

    let old = &champion_spec.events;
    let new = &candidate_spec.events;
    let feeds: Vec<Feed<'_>> = old
        .fields
        .iter()
        .filter(|f| f.ty != FieldType::Text)
        .filter(|f| new.fields.iter().any(|g| g.name == f.name && g.ty == f.ty))
        .map(|f| Feed {
            name: &f.name,
            ty: f.ty,
            variants: &f.variants,
        })
        .collect();
    let emb_width = old
        .fields
        .iter()
        .find(|f| f.ty == FieldType::Text)
        .map(|f| f.width as usize);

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
    let mut values: Vec<(&str, Value<'_>)> = Vec::with_capacity(feeds.len());
    let mut unread = 0usize;
    for (i, t) in lockbox.iter().enumerate() {
        let ev = &t.event;
        values.clear();
        values.extend(feeds.iter().map(|f| (f.name, carry(f, ev))));
        let entity = if t.global { 0 } else { u64::from(t.tenant) };
        let Ok(mut e) = DynEvent::new(old, entity, ev.ts_ms, ev.kind(), &values) else {
            unread += 1;
            continue;
        };
        e.group = t.group;
        e.global = t.global;
        if let (Some(w), Some(Some((scale, q)))) = (emb_width, text.get(i)) {
            if q.len() == w {
                e = e.with_text(*scale, q);
            }
        }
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

/// The candidate's value of champion field `f` at `ev`, as the champion encodes it.
fn carry<'a>(f: &Feed<'a>, ev: &SlotEvent<'a>) -> Value<'a> {
    match f.ty {
        FieldType::Number => ev.number(f.name).map_or(Value::Missing, Value::Number),
        FieldType::Bool => ev
            .number(f.name)
            .map_or(Value::Missing, |x| Value::Bool(x > 0.5)),
        FieldType::Category => ev
            .category(f.name)
            .and_then(|c| f.variants.iter().find(|v| *v == c))
            .map_or(Value::Missing, |v| Value::Category(v)),
        FieldType::Text => Value::Missing,
    }
}

fn argmax(s: &[f32]) -> u16 {
    let i = (0..s.len()).fold(0, |b, i| if s[i] > s[b] { i } else { b });
    u16::try_from(i).unwrap_or(NO_CHOICE)
}

/// The champion's lockbox score per candidate head with the candidate's derived metric on the
/// candidate's `labels` (`CompiledSpec::tape_labels` of the same `lockbox`): what eval-in-job
/// writes to `OutcomeEval.champion`. Outcomes: `outcome_metric` (ROC-AUC / negative MAE) on the
/// labelled rows; acts: `act_value` of the champion's choices on the labelled decisions (a
/// factored act's joint choice as one mixed-radix index); ranks: `ndcg@NDCG_K` over
/// `CompiledSpec::rank_sets`, or with a logged `chosen` field the IPS
/// `CompiledSpec::rank_value` of the champion's argmax picks. `None` for a new head, or a score that is not finite (no
/// labelled row the champion read).
#[must_use]
pub fn champion_scores(
    candidate: &CompiledSpec,
    rescore: &ChampionRescore,
    lockbox: &[TapeEvent<'_>],
    labels: &[HeadLabels],
) -> Vec<Option<f64>> {
    let types = candidate.outcome_types();
    let spec = &candidate.spec;
    let (n_out, n_act) = (spec.outcomes.len(), spec.acts.len());
    let n = lockbox.len();
    rescore
        .heads
        .iter()
        .zip(labels)
        .enumerate()
        .map(|(k, (preds, l))| {
            let s = match (preds.as_ref()?, l) {
                (HeadPreds::Value(p), HeadLabels::Outcome(y)) => {
                    let rows: Vec<usize> =
                        (0..n.min(y.len())).filter(|&i| y[i].is_some()).collect();
                    let ps: Vec<f32> = rows.iter().map(|&i| p[i]).collect();
                    let ys: Vec<f32> = rows.iter().filter_map(|&i| y[i]).collect();
                    outcome_metric(*types.get(k)?, &ps, &ys)
                }
                (HeadPreds::Quantiles { levels, values }, HeadLabels::Outcome(y)) => {
                    // Mean pinball over the levels: the candidate's own quantile metric.
                    let rows: Vec<usize> =
                        (0..n.min(y.len())).filter(|&i| y[i].is_some()).collect();
                    let ys: Vec<f32> = rows.iter().filter_map(|&i| y[i]).collect();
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
                    let rows: Vec<usize> = (0..n.min(y.len()).min(sets.len()))
                        .filter(|&i| y[i].is_some() && sets[i].is_some())
                        .collect();
                    let ps: Vec<f32> = rows.iter().map(|&i| p[i]).collect();
                    let ys: Vec<f32> = rows.iter().filter_map(|&i| y[i]).collect();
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
                    let a = spec.acts.get(k.checked_sub(n_out)?)?;
                    let joint = |c: &[u16]| {
                        let j = a
                            .factors
                            .iter()
                            .zip(c)
                            .fold(0usize, |j, (f, x)| j * f.choices.len() + usize::from(*x));
                        u16::try_from(j).ok()
                    };
                    let (cs, ls): (Vec<u16>, Vec<ActLabel>) = (0..n.min(y.len()))
                        .filter_map(|i| {
                            let l = y[i].as_ref()?;
                            Some((
                                joint(h.choices(i)?)?,
                                ActLabel {
                                    choice: joint(&l.choices)?,
                                    reward: l.reward,
                                    propensity: l.propensity,
                                },
                            ))
                        })
                        .unzip();
                    act_value(&cs, &ls)
                }
                _ => return None,
            };
            s.is_finite().then_some(s)
        })
        .collect()
}
