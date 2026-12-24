//! Rescore a champion on a candidate's lockbox across spec/head-set changes.

use std::collections::{HashMap, HashSet};

use watt_train_schema::input::{ColumnMap, GLOBAL_ENTITY_ID, MAX_REF_SLOTS, REF_CTX_DIM};
use watt_train_schema::outcome::ValueType;
use watt_train_schema::score::{
    act_live_sums, act_sums, act_value, factored_live_sums, factored_sums, factored_value, ndcg,
    neg_pinball, outcome_metric, ranks_models, ActLabel, CompiledSpec, FactoredActLabel,
    HeadLabels, TapeEvent,
};
use watt_train_schema::spec::{head_map, ActDef, HeadMap, ImportanceSums, ProjectSpec, NDCG_K};

use crate::event::{Event, FieldDesc};
use crate::mind::{Act, Head, Mind};

#[derive(Debug, Clone, PartialEq)]
pub enum HeadPreds {
    Value(Vec<f32>),
    Quantiles { levels: Vec<f64>, values: Vec<f32> },
    Act { factors: usize, choices: Vec<u16> },
}

pub const NO_CHOICE: u16 = u16::MAX;

impl HeadPreds {
    #[must_use]
    pub fn choices(&self, i: usize) -> Option<&[u16]> {
        let Self::Act { factors, choices } = self else {
            return None;
        };
        let c = choices.get(i * factors..(i + 1) * factors)?;
        (!c.contains(&NO_CHOICE)).then_some(c)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChampionRescore {
    pub map: HeadMap,
    pub heads: Vec<Option<HeadPreds>>,
    pub unread: usize,
}

struct Row<'a> {
    t: &'a TapeEvent<'a>,
    entity: u64,
    text: Option<(f32, &'a [i8])>,
    refs_buf: [Option<u64>; MAX_REF_SLOTS],
    refs_len: usize,
}

impl<'a> Row<'a> {
    fn new(
        t: &'a TapeEvent<'a>,
        entity: u64,
        text: Option<(f32, &'a [i8])>,
        sparse_refs: &[(u8, u32)],
    ) -> Self {
        let mut refs_buf = [None; MAX_REF_SLOTS];
        let mut refs_len = 0usize;
        for &(slot, tid) in sparse_refs {
            let s = usize::from(slot);
            if s < MAX_REF_SLOTS {
                refs_buf[s] = Some(u64::from(tid));
                refs_len = refs_len.max(s + 1);
            }
        }
        Self {
            t,
            entity,
            text,
            refs_buf,
            refs_len,
        }
    }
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
    fn refs(&self) -> &[Option<u64>] {
        &self.refs_buf[..self.refs_len]
    }
}

enum Serve {
    Value(Head),
    Quantiles(Head, Vec<f64>),
    Act(Act, Vec<usize>),
}

fn build_serve(mind: &Mind, candidate_spec: &ProjectSpec, map: &HeadMap) -> Vec<Option<Serve>> {
    let (n_out, n_act) = (candidate_spec.outcomes.len(), candidate_spec.acts.len());
    candidate_spec
        .head_names()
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
                if !levels.is_empty() && mind.levels(h).as_deref() == Some(levels.as_slice()) {
                    Some(Serve::Quantiles(h, levels))
                } else {
                    Some(Serve::Value(h))
                }
            }
        })
        .collect()
}

fn alloc_heads(serve: &[Option<Serve>], n: usize) -> Vec<Option<HeadPreds>> {
    serve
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
        .collect()
}

type RefHistory = HashMap<u32, Vec<(i64, [f32; REF_CTX_DIM])>>;

#[derive(Clone, Copy)]
struct RescoreTape<'a> {
    lockbox: &'a [TapeEvent<'a>],
    text: &'a [Option<(f32, &'a [i8])>],
    refs: &'a [&'a [(u8, u32)]],
    ref_hist: Option<&'a RefHistory>,
}

fn rescore_indices(
    mind: &Mind,
    serve: &[Option<Serve>],
    tape: RescoreTape<'_>,
    indices: &[usize],
    max_act_width: usize,
) -> (Vec<Option<HeadPreds>>, usize) {
    let mut heads = alloc_heads(serve, indices.len());
    let mut scores = vec![0.0f32; max_act_width];
    let mut ref_buf = [0.0f32; MAX_REF_SLOTS * REF_CTX_DIM];
    let ref_k = mind.ref_slots_active();
    let mut unread = 0usize;
    for (local, &i) in indices.iter().enumerate() {
        let t = &tape.lockbox[i];
        if mind.is_target_kind(t.event.kind) {
            continue;
        }
        let entity = if t.global {
            u64::from(GLOBAL_ENTITY_ID)
        } else {
            u64::from(t.tenant)
        };
        let sparse = tape.refs.get(i).copied().unwrap_or(&[]);
        let e = Row::new(t, entity, tape.text.get(i).copied().flatten(), sparse);
        let step_res = if let Some(hist_map) = tape.ref_hist {
            if t.global {
                continue;
            }
            let slice = &mut ref_buf[..ref_k * REF_CTX_DIM];
            slice.fill(0.0);
            for &(tslot, ref_tid) in sparse {
                let Some(mslot) = mind.ref_slot_of(tslot) else {
                    continue;
                };
                if let Some(hist) = hist_map.get(&ref_tid) {
                    let pos = hist.partition_point(|&(ts, _)| ts < t.event.ts_ms);
                    if pos > 0 {
                        let m = usize::from(mslot);
                        slice[m * REF_CTX_DIM..(m + 1) * REF_CTX_DIM]
                            .copy_from_slice(&hist[pos - 1].1);
                    }
                }
            }
            mind.observe_with_ref_ctx(&e, Some(&*slice)).map(|_| ())
        } else {
            mind.observe(&e)
        };
        if step_res.is_err() {
            unread += 1;
            continue;
        }
        if t.global {
            continue;
        }
        for (s, h) in serve.iter().zip(heads.iter_mut()) {
            match (s, h) {
                (Some(Serve::Value(hd)), Some(HeadPreds::Value(v))) => {
                    v[local] = mind.p(*hd, entity).unwrap_or(f32::NAN);
                }
                (Some(Serve::Quantiles(hd, l)), Some(HeadPreds::Quantiles { values, .. })) => {
                    let out = &mut values[local * l.len()..(local + 1) * l.len()];
                    if mind.quantiles(*hd, entity, out).is_none() {
                        out.fill(f32::NAN);
                    }
                }
                (Some(Serve::Act(a, w)), Some(HeadPreds::Act { factors, choices }))
                    if mind.choose(*a, entity, &mut scores).is_some() =>
                {
                    let mut at = 0;
                    for (o, &wd) in choices[local * *factors..(local + 1) * *factors]
                        .iter_mut()
                        .zip(w)
                    {
                        *o = argmax(scores.get(at..at + wd).unwrap_or(&[]));
                        at += wd;
                    }
                }
                _ => {}
            }
        }
    }
    (heads, unread)
}

fn build_ref_history(
    champion: &[u8],
    candidate_spec: &ProjectSpec,
    ref_map: &ColumnMap,
    lockbox: &[TapeEvent<'_>],
    text: &[Option<(f32, &[i8])>],
    refs: &[&[(u8, u32)]],
    workers: usize,
) -> Result<RefHistory, String> {
    let ref_k = ref_map.model_ref_slots();
    if ref_k == 0 || refs.is_empty() {
        return Ok(HashMap::new());
    }
    let mut needed: HashSet<u32> = HashSet::new();
    for row_refs in refs.iter().take(lockbox.len()) {
        for &(tslot, ref_tid) in *row_refs {
            if ref_map.ref_slot(tslot).is_some() {
                needed.insert(ref_tid);
            }
        }
    }
    if needed.is_empty() {
        return Ok(HashMap::new());
    }
    let mut by_ref: HashMap<u32, Vec<usize>> = HashMap::with_capacity(needed.len());
    for (i, t) in lockbox.iter().enumerate() {
        if candidate_spec.events.is_target_kind_id(t.event.kind) {
            continue;
        }
        let ent = if t.global { GLOBAL_ENTITY_ID } else { t.tenant };
        if needed.contains(&ent) {
            by_ref.entry(ent).or_default().push(i);
        }
    }
    if by_ref.is_empty() {
        return Ok(HashMap::new());
    }
    let groups: Vec<(u32, Vec<usize>)> = by_ref.into_iter().collect();
    let n_workers = workers.max(1).min(groups.len());
    let mut buckets: Vec<Vec<(u32, Vec<usize>)>> = (0..n_workers).map(|_| Vec::new()).collect();
    for (idx, g) in groups.into_iter().enumerate() {
        buckets[idx % n_workers].push(g);
    }
    let zeros = vec![0.0f32; ref_k * REF_CTX_DIM];
    let run_bucket = |bucket: Vec<(u32, Vec<usize>)>| -> Result<RefHistory, String> {
        let mind = Mind::new(
            candidate_spec,
            champion,
            (bucket.len() + 1) * crate::mind::SHARDS,
        )
        .map_err(|e| format!("champion does not load: {e}"))?;
        let mut out = HashMap::with_capacity(bucket.len());
        for (ref_tid, idxs) in bucket {
            let mut hist: Vec<(i64, [f32; REF_CTX_DIM])> = Vec::with_capacity(idxs.len());
            for i in idxs {
                let t = &lockbox[i];
                let entity = if t.global {
                    u64::from(GLOBAL_ENTITY_ID)
                } else {
                    u64::from(t.tenant)
                };
                let e = Row::new(t, entity, text.get(i).copied().flatten(), &[]);
                if let Ok(Some(z)) = mind.observe_with_ref_ctx(&e, Some(&zeros)) {
                    if let Some(last) = hist.last_mut().filter(|(ts, _)| *ts == t.event.ts_ms) {
                        last.1 = z;
                    } else {
                        hist.push((t.event.ts_ms, z));
                    }
                }
            }
            if !hist.is_empty() {
                out.insert(ref_tid, hist);
            }
        }
        Ok(out)
    };
    if n_workers == 1 {
        return run_bucket(buckets.into_iter().next().unwrap_or_default());
    }
    let partials: Vec<Result<RefHistory, String>> = std::thread::scope(|sc| {
        let handles: Vec<_> = buckets
            .into_iter()
            .map(|b| sc.spawn(|| run_bucket(b)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| "rescore pass-1 worker panicked".to_string())?
            })
            .collect()
    });
    let mut merged = HashMap::new();
    for part in partials {
        merged.extend(part?);
    }
    Ok(merged)
}

/// Replay `lockbox` through `champion` (mapped onto `candidate_spec` heads via [`head_map`]).
/// Independent entity streams run in parallel across CPU cores when hierarchical (`group`/`global`)
/// memory is absent.
///
/// # Errors
/// If `champion` fails to load.
pub fn champion_rescore(
    champion_spec: &ProjectSpec,
    champion: &[u8],
    candidate_spec: &ProjectSpec,
    lockbox: &[TapeEvent<'_>],
    text: &[Option<(f32, &[i8])>],
) -> Result<ChampionRescore, String> {
    champion_rescore_with_refs(champion_spec, champion, candidate_spec, lockbox, text, &[])
}

/// Replay `lockbox` through `champion` with optional sparse `(slot, ref_tenant_id)` causal
/// references per row. When the champion declares `ref_slots` and `refs` is non-empty, runs
/// a strictly-causal 2-pass parallel DAG evaluation (`Pass 1` on referenced entities with zeroed
/// `ref_ctx` → binary-search join `ts_ref < ts_event` → `Pass 2` parallel entity scoring),
/// matching online [`Mind::observe`] bit-for-bit on 1-hop DAG references.
///
/// # Errors
/// If `champion` fails to load.
pub fn champion_rescore_with_refs(
    champion_spec: &ProjectSpec,
    champion: &[u8],
    candidate_spec: &ProjectSpec,
    lockbox: &[TapeEvent<'_>],
    text: &[Option<(f32, &[i8])>],
    refs: &[&[(u8, u32)]],
) -> Result<ChampionRescore, String> {
    let map = head_map(champion_spec, candidate_spec);
    let mut tenants: Vec<u32> = lockbox.iter().map(|t| t.tenant).collect();
    tenants.sort_unstable();
    tenants.dedup();
    let max_act_width = candidate_spec
        .acts
        .iter()
        .map(ActDef::width)
        .max()
        .unwrap_or(0);
    let parsed_meta = crate::deltanet::split_safetensors(champion)
        .ok()
        .map(|(h, _)| h.meta);
    let is_hier = parsed_meta
        .as_ref()
        .and_then(|m| m.get("memory"))
        .map(String::as_str)
        == Some("hier");
    let model_input = parsed_meta
        .as_ref()
        .and_then(|m| m.get(watt_train_schema::export::INPUT_SCHEMA))
        .and_then(|s| watt_train_schema::input::InputSchema::from_json(s).ok());
    let ref_col_map = model_input
        .as_ref()
        .map(|inp| ColumnMap::new(inp, &candidate_spec.events));
    let use_two_pass = ref_col_map
        .as_ref()
        .is_some_and(|m| m.model_ref_slots() > 0)
        && refs.iter().any(|r| !r.is_empty());
    let any_global = lockbox.iter().any(|t| t.global);
    let avail_workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(8);
    let ref_hist = if use_two_pass {
        Some(build_ref_history(
            champion,
            candidate_spec,
            ref_col_map.as_ref().unwrap(),
            lockbox,
            text,
            refs,
            avail_workers,
        )?)
    } else {
        None
    };
    let workers = avail_workers.min(tenants.len());

    if !is_hier && (!any_global || use_two_pass) && workers >= 2 && lockbox.len() >= 2_048 {
        let mut buckets: Vec<Vec<usize>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, t) in lockbox.iter().enumerate() {
            if use_two_pass && t.global {
                continue;
            }
            buckets[(t.tenant as usize) % workers].push(i);
        }
        let non_empty: Vec<Vec<usize>> = buckets.into_iter().filter(|b| !b.is_empty()).collect();
        if non_empty.len() >= 2 {
            type WorkerOut = Result<(Vec<usize>, Vec<Option<HeadPreds>>, usize), String>;
            let tape_view = RescoreTape {
                lockbox,
                text,
                refs,
                ref_hist: ref_hist.as_ref(),
            };
            let results: Vec<WorkerOut> = std::thread::scope(|sc| {
                let handles: Vec<_> = non_empty
                    .into_iter()
                    .map(|idxs| {
                        let map_ref = &map;
                        sc.spawn(move || {
                            let mut local_t: Vec<u32> =
                                idxs.iter().map(|&i| lockbox[i].tenant).collect();
                            local_t.sort_unstable();
                            local_t.dedup();
                            let mind = Mind::new(
                                candidate_spec,
                                champion,
                                (local_t.len() + 1) * crate::mind::SHARDS,
                            )
                            .map_err(|e| format!("champion does not load: {e}"))?;
                            let serve = build_serve(&mind, candidate_spec, map_ref);
                            let (heads, unread) =
                                rescore_indices(&mind, &serve, tape_view, &idxs, max_act_width);
                            Ok((idxs, heads, unread))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .map_err(|_| "rescore worker panicked".to_string())?
                    })
                    .collect()
            });
            let mut merged: Option<Vec<Option<HeadPreds>>> = None;
            let mut total_unread = 0usize;
            for res in results {
                let (idxs, partial, unread) = res?;
                total_unread += unread;
                let dst_heads = merged.get_or_insert_with(|| {
                    partial
                        .iter()
                        .map(|p| {
                            p.as_ref().map(|hp| match hp {
                                HeadPreds::Value(_) => {
                                    HeadPreds::Value(vec![f32::NAN; lockbox.len()])
                                }
                                HeadPreds::Quantiles { levels, .. } => HeadPreds::Quantiles {
                                    levels: levels.clone(),
                                    values: vec![f32::NAN; lockbox.len() * levels.len()],
                                },
                                HeadPreds::Act { factors, .. } => HeadPreds::Act {
                                    factors: *factors,
                                    choices: vec![NO_CHOICE; lockbox.len() * *factors],
                                },
                            })
                        })
                        .collect()
                });
                for (dst, src) in dst_heads.iter_mut().zip(partial) {
                    match (dst, src) {
                        (Some(HeadPreds::Value(d)), Some(HeadPreds::Value(s))) => {
                            for (local, &i) in idxs.iter().enumerate() {
                                d[i] = s[local];
                            }
                        }
                        (
                            Some(HeadPreds::Quantiles { levels, values: d }),
                            Some(HeadPreds::Quantiles { values: s, .. }),
                        ) => {
                            let l = levels.len();
                            for (local, &i) in idxs.iter().enumerate() {
                                d[i * l..(i + 1) * l]
                                    .copy_from_slice(&s[local * l..(local + 1) * l]);
                            }
                        }
                        (
                            Some(HeadPreds::Act {
                                factors,
                                choices: d,
                            }),
                            Some(HeadPreds::Act { choices: s, .. }),
                        ) => {
                            let f = *factors;
                            for (local, &i) in idxs.iter().enumerate() {
                                d[i * f..(i + 1) * f]
                                    .copy_from_slice(&s[local * f..(local + 1) * f]);
                            }
                        }
                        _ => {}
                    }
                }
            }
            return Ok(ChampionRescore {
                map,
                heads: merged.unwrap_or_default(),
                unread: total_unread,
            });
        }
    }

    let mind = Mind::new(
        candidate_spec,
        champion,
        (tenants.len() + 1) * crate::mind::SHARDS,
    )
    .map_err(|e| format!("champion does not load: {e}"))?;
    let serve = build_serve(&mind, candidate_spec, &map);
    let all: Vec<usize> = (0..lockbox.len()).collect();
    let tape_view = RescoreTape {
        lockbox,
        text,
        refs,
        ref_hist: ref_hist.as_ref(),
    };
    let (heads, unread) = rescore_indices(&mind, &serve, tape_view, &all, max_act_width);
    Ok(ChampionRescore { map, heads, unread })
}

/// Drop labels before `champion_cutoff_ms` (paired across all scorers).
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

/// Cut `labels` to each `[origins_ms[i], origins_ms[i + 1])` window.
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

/// Head `head`'s rankable evidence blocks and per-block masked labels.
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
    let class = match (t, labels.get(head)) {
        (Some(ValueType::Bool), Some(HeadLabels::Outcome(y))) => Some(
            rows.iter()
                .map(|&i| y[i].is_some_and(|v| v >= 0.5))
                .collect::<Vec<_>>(),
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

fn mask_rows(
    lockbox: &[TapeEvent<'_>],
    labels: &mut [HeadLabels],
    out: impl Fn(i64) -> bool,
) -> Vec<u64> {
    let gone = |i: usize| lockbox.get(i).is_some_and(|t| out(t.event.ts_ms));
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
    s.iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .fold(None, |best: Option<(usize, f32)>, (i, &v)| {
            if best.is_none_or(|(_, bv)| v > bv) {
                Some((i, v))
            } else {
                best
            }
        })
        .and_then(|(i, _)| u16::try_from(i).ok())
        .unwrap_or(NO_CHOICE)
}

fn pair_act(h: &HeadPreds, y: &[Option<ActLabel>], n: usize) -> (Vec<u16>, Vec<ActLabel>) {
    (0..n.min(y.len()))
        .filter_map(|i| Some((h.choices(i)?[0], y[i]?)))
        .unzip()
}

fn pair_factored<'a>(
    h: &'a HeadPreds,
    y: &'a [Option<FactoredActLabel>],
    n: usize,
) -> (Vec<&'a [u16]>, Vec<&'a FactoredActLabel>) {
    (0..n.min(y.len()))
        .filter_map(|i| Some((h.choices(i)?, y[i].as_ref()?)))
        .unzip()
}

/// Score `rescore`'s predictions per candidate head on `labels` (excluding rows `< champion_cutoff_ms`).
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
    let (n_out, n_act, n) = (spec.outcomes.len(), spec.acts.len(), lockbox.len());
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
                    let (rows, ys) = labelled(y, n, |_| true);
                    let l = levels.len();
                    (0..l)
                        .map(|j| {
                            let ps: Vec<f32> = rows.iter().map(|&i| values[i * l + j]).collect();
                            neg_pinball(&ps, &ys, levels[j])
                        })
                        .sum::<f64>()
                        / l.max(1) as f64
                }
                (HeadPreds::Value(p), HeadLabels::Rank(y)) => {
                    let ri = k.checked_sub(n_out + n_act)?;
                    if spec.ranks.get(ri)?.chosen.is_some() {
                        candidate.rank_value(ri, lockbox, y, p).0
                    } else {
                        let sets = candidate.rank_sets(ri, lockbox);
                        let (rows, ys) = labelled(y, n.min(sets.len()), |i| sets[i].is_some());
                        let ps: Vec<f32> = rows.iter().map(|&i| p[i]).collect();
                        let gs: Vec<u64> = rows
                            .iter()
                            .filter_map(|&i| sets[i])
                            .map(|g| g as u64)
                            .collect();
                        ndcg(&ps, &ys, &gs, NDCG_K)
                    }
                }
                (h @ HeadPreds::Act { .. }, HeadLabels::Act(y)) => {
                    let (cs, ls) = pair_act(h, y, n);
                    act_value(&cs, &ls)
                }
                (h @ HeadPreds::Act { .. }, HeadLabels::FactoredAct(y)) => {
                    let (cs, ls) = pair_factored(h, y, n);
                    factored_value(&cs, &ls)
                }
                _ => return None,
            };
            s.is_finite().then_some(s)
        })
        .collect()
}

/// Per-head [`ImportanceSums`] for `rescore`'s act choices on `labels`.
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
                let (cs, ls) = pair_act(h, y, n);
                vec![act_sums(&cs, &ls)]
            }
            (Some(h @ HeadPreds::Act { .. }), HeadLabels::FactoredAct(y)) => {
                let (cs, ls) = pair_factored(h, y, n);
                factored_sums(&cs, &ls)
            }
            _ => Vec::new(),
        })
        .collect()
}

/// Per-head logging-policy [`ImportanceSums`] on act heads (`RollingOrigin::live_is`).
#[must_use]
pub fn live_act_sums(labels: &[HeadLabels]) -> Vec<Vec<ImportanceSums>> {
    labels
        .iter()
        .map(|l| match l {
            HeadLabels::Act(y) => vec![act_live_sums(
                &y.iter().flatten().copied().collect::<Vec<_>>(),
            )],
            HeadLabels::FactoredAct(y) => {
                vec![factored_live_sums(&y.iter().flatten().collect::<Vec<_>>())]
            }
            _ => Vec::new(),
        })
        .collect()
}

/// Min and max reward among an act head's labelled decisions.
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
