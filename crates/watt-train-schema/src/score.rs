//! Labels and lockbox scoring shared by `watt-train` and `watt-rl`.

use crate::outcome::{
    bool_value, Agg, Cmp, EventAccess, Measure, Pattern, Pred, Query, ValueType, Window,
};
use crate::spec::{EventSchema, FieldType, ImportanceSums, ProjectSpec};

#[derive(Debug, Clone, Copy)]
pub struct SlotEvent<'a> {
    pub schema: &'a EventSchema,
    pub kind: u16,
    pub ts_ms: i64,
    pub features: &'a [f32],
}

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
        let (i, v) = self
            .features
            .get(s..s + f.width as usize)?
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?;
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
            FieldType::Bool => Some(if y > 0.5 { 1.0 } else { 0.0 }),
            _ => Some(symexp(y)).filter(|v| v.is_finite()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActLabel {
    pub choice: u16,
    pub reward: f32,
    pub propensity: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactoredActLabel {
    pub choices: Vec<u16>,
    pub reward: f32,
    pub propensity: f32,
    pub propensities: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HeadLabels {
    Outcome(Vec<Option<f32>>),
    Act(Vec<Option<ActLabel>>),
    FactoredAct(Vec<Option<FactoredActLabel>>),
    Rank(Vec<Option<f32>>),
}

impl HeadLabels {
    #[must_use]
    pub fn labelled(&self, i: usize) -> bool {
        match self {
            Self::Outcome(l) | Self::Rank(l) => l.get(i).is_some_and(Option::is_some),
            Self::Act(l) => l.get(i).is_some_and(Option::is_some),
            Self::FactoredAct(l) => l.get(i).is_some_and(Option::is_some),
        }
    }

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

#[derive(Debug, Clone, Copy)]
pub struct TapeEvent<'a> {
    pub tenant: u32,
    pub group: Option<u64>,
    pub global: bool,
    pub event: SlotEvent<'a>,
}

#[derive(Debug, Clone, Copy)]
struct CompiledNumField {
    slot: usize,
    is_bool: bool,
}

impl CompiledNumField {
    fn compile(schema: &EventSchema, name: &str) -> Option<Self> {
        let f = schema
            .fields
            .iter()
            .find(|f| f.name == name && matches!(f.ty, FieldType::Number | FieldType::Bool))?;
        Some(Self {
            slot: f.slot as usize,
            is_bool: f.ty == FieldType::Bool,
        })
    }

    #[inline]
    fn read(self, e: &SlotEvent<'_>) -> Option<f64> {
        let y = f64::from(*e.features.get(self.slot)?);
        if self.is_bool {
            Some(if y > 0.5 { 1.0 } else { 0.0 })
        } else {
            Some(symexp(y)).filter(|v| v.is_finite())
        }
    }
}

#[derive(Debug, Clone)]
struct CompiledChoiceField {
    slot: usize,
    width: usize,
    /// Maps one-hot variant index -> choice index (`u16::MAX` if variant is not in choices).
    variant_to_choice: Vec<u16>,
}

impl CompiledChoiceField {
    fn compile(schema: &EventSchema, field: &str, choices: &[String]) -> Option<Self> {
        let f = schema
            .fields
            .iter()
            .find(|f| f.name == field && f.ty == FieldType::Category)?;
        let variant_to_choice = f
            .variants
            .iter()
            .map(|v| {
                choices
                    .iter()
                    .position(|c| c == v)
                    .and_then(|p| u16::try_from(p).ok())
                    .unwrap_or(u16::MAX)
            })
            .collect();
        Some(Self {
            slot: f.slot as usize,
            width: f.width as usize,
            variant_to_choice,
        })
    }

    #[inline]
    fn pick(&self, e: &SlotEvent<'_>) -> Option<u16> {
        let (i, v) = e
            .features
            .get(self.slot..self.slot + self.width)?
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        if *v <= 0.5 {
            return None;
        }
        let c = *self.variant_to_choice.get(i)?;
        (c != u16::MAX).then_some(c)
    }
}

#[derive(Debug, Clone, Copy)]
enum CompiledPred {
    Category {
        slot: usize,
        width: usize,
        variant: Option<usize>,
        eq: bool,
    },
    Number {
        field: CompiledNumField,
        cmp: Cmp,
        val: f64,
    },
    Impossible,
}

impl CompiledPred {
    fn compile(schema: &EventSchema, p: &Pred) -> Self {
        if let Some(f) = schema
            .fields
            .iter()
            .find(|f| f.name == p.field && f.ty == FieldType::Category)
        {
            let variant = f.variants.iter().position(|v| v == &p.value);
            return match p.cmp {
                Cmp::Eq => Self::Category {
                    slot: f.slot as usize,
                    width: f.width as usize,
                    variant,
                    eq: true,
                },
                Cmp::Ne => Self::Category {
                    slot: f.slot as usize,
                    width: f.width as usize,
                    variant,
                    eq: false,
                },
                Cmp::Gt | Cmp::Lt => Self::Impossible,
            };
        }
        if let (Some(field), Some(val)) = (
            CompiledNumField::compile(schema, &p.field),
            p.value.parse::<f64>().ok().or_else(|| bool_value(&p.value)),
        ) {
            return Self::Number {
                field,
                cmp: p.cmp,
                val,
            };
        }
        Self::Impossible
    }

    #[inline]
    fn matches(self, e: &SlotEvent<'_>) -> bool {
        match self {
            Self::Category {
                slot,
                width,
                variant,
                eq,
            } => {
                let Some(slice) = e.features.get(slot..slot + width) else {
                    return false;
                };
                let Some((i, v)) = slice.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
                else {
                    return false;
                };
                if *v <= 0.5 {
                    return false;
                }
                let hit = variant == Some(i);
                if eq {
                    hit
                } else {
                    !hit
                }
            }
            Self::Number { field, cmp, val } => {
                let Some(x) = field.read(e) else {
                    return false;
                };
                match cmp {
                    Cmp::Eq => (x - val).abs() < 1e-9,
                    Cmp::Ne => (x - val).abs() >= 1e-9,
                    Cmp::Gt => x > val,
                    Cmp::Lt => x < val,
                }
            }
            Self::Impossible => false,
        }
    }
}

#[derive(Debug, Clone)]
struct CompiledPattern {
    kind: Option<u16>,
    preds: Vec<CompiledPred>,
}

impl CompiledPattern {
    fn compile(schema: &EventSchema, p: &Pattern) -> Self {
        let kind = schema
            .kinds
            .iter()
            .position(|k| k == &p.kind)
            .and_then(|i| u16::try_from(i).ok());
        let preds = p
            .preds
            .iter()
            .map(|pr| CompiledPred::compile(schema, pr))
            .collect();
        Self { kind, preds }
    }

    #[inline]
    fn matches(&self, e: &SlotEvent<'_>) -> bool {
        self.kind == Some(e.kind) && self.preds.iter().all(|p| p.matches(e))
    }
}

#[derive(Debug, Clone)]
enum CompiledWindow {
    Within(i64),
    Between(i64, i64),
    Until(CompiledPattern),
    AtTrigger,
}

#[derive(Debug, Clone)]
enum CompiledMeasure {
    Occurs {
        pattern: CompiledPattern,
        count: bool,
    },
    Value {
        field: Option<CompiledNumField>,
        agg: Agg,
        on: Option<Option<u16>>,
        preds: Vec<CompiledPred>,
    },
}

#[derive(Debug, Clone)]
struct CompiledQuery {
    measure: CompiledMeasure,
    window: CompiledWindow,
    at: Option<CompiledPattern>,
    unless: Option<CompiledPattern>,
}

impl CompiledQuery {
    fn compile(schema: &EventSchema, q: &Query) -> Self {
        let measure = match &q.measure {
            Measure::Occurs { pattern, count } => CompiledMeasure::Occurs {
                pattern: CompiledPattern::compile(schema, pattern),
                count: *count,
            },
            Measure::Value {
                field,
                agg,
                on,
                preds,
            } => CompiledMeasure::Value {
                field: CompiledNumField::compile(schema, field),
                agg: *agg,
                on: on.as_ref().map(|k| {
                    schema
                        .kinds
                        .iter()
                        .position(|x| x == k)
                        .and_then(|i| u16::try_from(i).ok())
                }),
                preds: preds
                    .iter()
                    .map(|p| CompiledPred::compile(schema, p))
                    .collect(),
            },
        };
        let window = match &q.window {
            Window::Within(d) => CompiledWindow::Within(*d),
            Window::Between(o, d) => CompiledWindow::Between(*o, *d),
            Window::Until(p) => CompiledWindow::Until(CompiledPattern::compile(schema, p)),
            Window::AtTrigger => CompiledWindow::AtTrigger,
        };
        Self {
            measure,
            window,
            at: q.at.as_ref().map(|p| CompiledPattern::compile(schema, p)),
            unless: q
                .unless
                .as_ref()
                .map(|p| CompiledPattern::compile(schema, p)),
        }
    }

    #[inline]
    fn label_at(
        &self,
        e: &SlotEvent<'_>,
        future: &[SlotEvent<'_>],
        tape_end_ms: i64,
    ) -> Option<f32> {
        if e.schema.is_target_kind_id(e.kind) {
            return None;
        }
        if self.at.as_ref().is_some_and(|p| !p.matches(e)) {
            return None;
        }
        let t = e.ts_ms;
        let (slice, lo, hi, complete, until_stop) = match &self.window {
            CompiledWindow::AtTrigger => (std::slice::from_ref(e), i64::MIN, i64::MAX, true, None),
            CompiledWindow::Within(d) => (
                future,
                i64::MIN,
                t.saturating_add(*d),
                tape_end_ms >= t.saturating_add(*d),
                None,
            ),
            CompiledWindow::Between(o, d) => {
                let hi = t.saturating_add(*o).saturating_add(*d);
                (future, t.saturating_add(*o), hi, tape_end_ms >= hi, None)
            }
            CompiledWindow::Until(p) => {
                let end = future.iter().find(|x| p.matches(x)).map(|x| x.ts_ms);
                (
                    future,
                    i64::MIN,
                    end.unwrap_or(i64::MAX),
                    end.is_some(),
                    Some(p),
                )
            }
        };
        if !complete {
            return None;
        }
        let window = slice
            .iter()
            .take_while(|x| until_stop.is_none_or(|p| !p.matches(x)))
            .take_while(|x| x.ts_ms <= hi)
            .filter(|x| x.ts_ms >= lo);
        match &self.measure {
            CompiledMeasure::Occurs {
                pattern,
                count: false,
            } => {
                let mut hit = false;
                for x in window {
                    if self.unless.as_ref().is_some_and(|u| u.matches(x)) {
                        return Some(0.0);
                    }
                    if pattern.matches(x) {
                        if self.unless.is_none() {
                            return Some(1.0);
                        }
                        hit = true;
                    }
                }
                Some(f32::from(u8::from(hit)))
            }
            CompiledMeasure::Occurs {
                pattern,
                count: true,
            } => {
                let n = window.filter(|x| pattern.matches(x)).count();
                Some(n as f32)
            }
            CompiledMeasure::Value {
                field,
                agg,
                on,
                preds,
            } => {
                let field = (*field)?;
                let (mut n, mut acc, mut last, mut mx, mut mn) =
                    (0usize, 0.0f64, None, f64::NEG_INFINITY, f64::INFINITY);
                for x in window {
                    if let Some(k) = on {
                        if *k != Some(x.kind) {
                            continue;
                        }
                    }
                    if !preds.iter().all(|p| p.matches(x)) {
                        continue;
                    }
                    if let Some(v) = field.read(x) {
                        n += 1;
                        acc += v;
                        mx = mx.max(v);
                        mn = mn.min(v);
                        last = Some(v);
                    }
                }
                let r = match agg {
                    Agg::Sum => acc,
                    Agg::Mean if n > 0 => acc / n as f64,
                    Agg::Max if n > 0 => mx,
                    Agg::Min if n > 0 => mn,
                    Agg::Last => last?,
                    _ => return None,
                };
                Some(r as f32)
            }
        }
    }

    /// Evaluate over an entity stream `events` (writing to `out[pos[i]]`), using an `O(m)`
    /// two-stack sliding-window monoid queue when `events` is timestamp-sorted and the window
    /// is `Within` or `Between`, with automatic fallback to `label_at` otherwise.
    fn eval_stream(
        &self,
        events: &[SlotEvent<'_>],
        pos: Option<&[usize]>,
        kind_filter: Option<u16>,
        tape_end_ms: i64,
        out: &mut [Option<f32>],
    ) {
        let m = events.len();
        if m == 0 {
            return;
        }
        let (off, dur) = match &self.window {
            CompiledWindow::Within(d) if events.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms) => {
                (None, *d)
            }
            CompiledWindow::Between(o, d)
                if events.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms) =>
            {
                (Some(*o), *d)
            }
            _ => {
                for i in 0..m {
                    if kind_filter.is_some_and(|k| events[i].kind != k) {
                        continue;
                    }
                    let dst = pos.map_or(i, |p| p[i]);
                    out[dst] = self.label_at(&events[i], &events[i + 1..], tape_end_ms);
                }
                return;
            }
        };
        let mut q = WinQueue::default();
        let (mut l, mut r) = (0usize, 0usize);
        for i in 0..m {
            let t = events[i].ts_ms;
            let (lo, hi) = match off {
                None => (i64::MIN, t.saturating_add(dur)),
                Some(o) => (t.saturating_add(o), t.saturating_add(o).saturating_add(dur)),
            };
            let target_l = {
                let mut nl = l.max(i + 1);
                if off.is_some() {
                    while nl < m && events[nl].ts_ms < lo {
                        nl += 1;
                    }
                }
                nl
            };
            let target_r = {
                let mut nr = r.max(target_l);
                while nr < m && events[nr].ts_ms <= hi {
                    nr += 1;
                }
                nr
            };
            // Advance left pointer first if it jumps past old right (e.g. Between gap).
            if target_l >= r {
                q.clear();
                l = target_l;
                r = target_l;
            } else {
                while l < target_l {
                    q.pop();
                    l += 1;
                }
            }
            while r < target_r {
                q.push(self.item_acc(&events[r]));
                r += 1;
            }
            if events[i].schema.is_target_kind_id(events[i].kind) {
                continue;
            }
            if kind_filter.is_some_and(|k| events[i].kind != k) {
                continue;
            }
            if self.at.as_ref().is_some_and(|p| !p.matches(&events[i])) {
                continue;
            }
            let complete = tape_end_ms >= hi;
            let dst = pos.map_or(i, |p| p[i]);
            out[dst] = self.finish_acc(q.total(), complete);
        }
    }

    #[inline]
    fn item_acc(&self, x: &SlotEvent<'_>) -> WinAcc {
        match &self.measure {
            CompiledMeasure::Occurs {
                pattern,
                count: false,
            } => WinAcc {
                hit: pattern.matches(x),
                vetoed: self.unless.as_ref().is_some_and(|u| u.matches(x)),
                ..WinAcc::IDENTITY
            },
            CompiledMeasure::Occurs {
                pattern,
                count: true,
            } => WinAcc {
                n: usize::from(pattern.matches(x)),
                ..WinAcc::IDENTITY
            },
            CompiledMeasure::Value {
                field, on, preds, ..
            } => {
                let Some(field) = *field else {
                    return WinAcc::IDENTITY;
                };
                if let Some(k) = on {
                    if *k != Some(x.kind) {
                        return WinAcc::IDENTITY;
                    }
                }
                if !preds.iter().all(|p| p.matches(x)) {
                    return WinAcc::IDENTITY;
                }
                match field.read(x) {
                    Some(v) => WinAcc {
                        hit: false,
                        vetoed: false,
                        n: 1,
                        sum: v,
                        max: v,
                        min: v,
                        last: Some(v),
                    },
                    None => WinAcc::IDENTITY,
                }
            }
        }
    }

    #[inline]
    fn finish_acc(&self, a: WinAcc, complete: bool) -> Option<f32> {
        if !complete {
            return None;
        }
        match &self.measure {
            CompiledMeasure::Occurs { count: false, .. } => {
                Some(if a.vetoed || !a.hit { 0.0 } else { 1.0 })
            }
            CompiledMeasure::Occurs { count: true, .. } => Some(a.n as f32),
            CompiledMeasure::Value { agg, .. } => {
                let r = match agg {
                    Agg::Sum => a.sum,
                    Agg::Mean if a.n > 0 => a.sum / a.n as f64,
                    Agg::Max if a.n > 0 => a.max,
                    Agg::Min if a.n > 0 => a.min,
                    Agg::Last => a.last?,
                    _ => return None,
                };
                Some(r as f32)
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct WinAcc {
    hit: bool,
    vetoed: bool,
    n: usize,
    sum: f64,
    max: f64,
    min: f64,
    last: Option<f64>,
}

impl WinAcc {
    const IDENTITY: Self = Self {
        hit: false,
        vetoed: false,
        n: 0,
        sum: 0.0,
        max: f64::NEG_INFINITY,
        min: f64::INFINITY,
        last: None,
    };

    #[inline]
    fn combine(left: Self, right: Self) -> Self {
        Self {
            hit: left.hit | right.hit,
            vetoed: left.vetoed | right.vetoed,
            n: left.n + right.n,
            sum: left.sum + right.sum,
            max: left.max.max(right.max),
            min: left.min.min(right.min),
            last: right.last.or(left.last),
        }
    }
}

/// Amortized `O(1)` two-stack sliding-window monoid queue (zero floating-point subtraction drift).
#[derive(Default)]
struct WinQueue {
    /// `(elem, suffix_acc)` — top is the oldest element in the window.
    front: Vec<(WinAcc, WinAcc)>,
    /// `(elem, prefix_acc)` — top is the newest element in the window.
    back: Vec<(WinAcc, WinAcc)>,
}

impl WinQueue {
    #[inline]
    fn clear(&mut self) {
        self.front.clear();
        self.back.clear();
    }

    #[inline]
    fn push(&mut self, x: WinAcc) {
        let acc = self
            .back
            .last()
            .map_or(x, |&(_, prev)| WinAcc::combine(prev, x));
        self.back.push((x, acc));
    }

    #[inline]
    fn pop(&mut self) {
        if self.front.is_empty() {
            let mut acc = WinAcc::IDENTITY;
            while let Some((x, _)) = self.back.pop() {
                acc = WinAcc::combine(x, acc);
                self.front.push((x, acc));
            }
        }
        self.front.pop();
    }

    #[inline]
    fn total(&self) -> WinAcc {
        match (self.front.last(), self.back.last()) {
            (Some(&(_, f)), Some(&(_, b))) => WinAcc::combine(f, b),
            (Some(&(_, f)), None) => f,
            (None, Some(&(_, b))) => b,
            (None, None) => WinAcc::IDENTITY,
        }
    }
}

#[derive(Debug, Clone)]
struct CompiledAct {
    kind: Option<u16>,
    prop: Option<CompiledNumField>,
    choice: Option<CompiledChoiceField>,
    factors: Vec<(Option<CompiledChoiceField>, Option<CompiledNumField>)>,
    has_act_prop: bool,
}

#[derive(Debug, Clone)]
struct CompiledRank {
    candidate_kind: Option<u16>,
    chosen_field: Option<CompiledNumField>,
    has_chosen: bool,
}

#[derive(Debug, Clone)]
pub struct CompiledSpec {
    pub spec: ProjectSpec,
    outcomes: Vec<Query>,
    c_outcomes: Vec<CompiledQuery>,
    c_rewards: Vec<CompiledQuery>,
    c_acts: Vec<CompiledAct>,
    c_relevance: Vec<CompiledQuery>,
    c_ranks: Vec<CompiledRank>,
}

impl ProjectSpec {
    pub fn compile(&self) -> Result<CompiledSpec, crate::SchemaError> {
        self.validate()?;
        let all = |qs: &mut dyn Iterator<Item = &String>| {
            qs.map(|q| Query::parse(q).map_err(|m| crate::SchemaError::new("spec", "outcomes", m)))
                .collect::<Result<Vec<_>, _>>()
        };
        let outcomes = all(&mut self.outcomes.iter().map(|o| &o.query))?;
        let rewards = all(&mut self.acts.iter().map(|a| &a.reward))?;
        let relevance = all(&mut self.ranks.iter().map(|r| &r.relevance))?;
        let ev = &self.events;
        let kind_id = |name: &str| {
            ev.kinds
                .iter()
                .position(|k| k == name)
                .and_then(|i| u16::try_from(i).ok())
        };
        let c_outcomes = outcomes
            .iter()
            .map(|q| CompiledQuery::compile(ev, q))
            .collect();
        let c_rewards = rewards
            .iter()
            .map(|q| CompiledQuery::compile(ev, q))
            .collect();
        let c_acts = self
            .acts
            .iter()
            .map(|a| CompiledAct {
                kind: kind_id(&a.kind),
                prop: a
                    .propensity
                    .as_deref()
                    .and_then(|f| CompiledNumField::compile(ev, f)),
                choice: a
                    .factors
                    .is_empty()
                    .then(|| CompiledChoiceField::compile(ev, &a.field, &a.choices))
                    .flatten(),
                factors: a
                    .factors
                    .iter()
                    .map(|f| {
                        (
                            CompiledChoiceField::compile(ev, &f.field, &f.choices),
                            f.propensity
                                .as_deref()
                                .and_then(|p| CompiledNumField::compile(ev, p)),
                        )
                    })
                    .collect(),
                has_act_prop: a.propensity.is_some(),
            })
            .collect();
        let c_relevance = relevance
            .iter()
            .map(|q| CompiledQuery::compile(ev, q))
            .collect();
        let c_ranks = self
            .ranks
            .iter()
            .map(|r| CompiledRank {
                candidate_kind: kind_id(&r.candidate),
                chosen_field: r
                    .chosen
                    .as_deref()
                    .and_then(|c| CompiledNumField::compile(ev, c)),
                has_chosen: r.chosen.is_some(),
            })
            .collect();
        Ok(CompiledSpec {
            outcomes,
            c_outcomes,
            c_rewards,
            c_acts,
            c_relevance,
            c_ranks,
            spec: self.clone(),
        })
    }
}

fn read_propensity(event: &SlotEvent<'_>, field: Option<&str>) -> Option<f32> {
    match field {
        Some(f) => event
            .number(f)
            .map(|p| p as f32)
            .filter(|p| p.is_finite() && *p > 0.0),
        None => Some(1.0),
    }
}

#[inline]
fn read_compiled_propensity(
    event: &SlotEvent<'_>,
    has_field: bool,
    field: Option<CompiledNumField>,
) -> Option<f32> {
    if !has_field {
        return Some(1.0);
    }
    field?
        .read(event)
        .map(|p| p as f32)
        .filter(|p| p.is_finite() && *p > 0.0)
}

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
    fn after(&self, i: usize) -> &[SlotEvent<'a>] {
        &self.ev[self.pos.partition_point(|&p| p <= i)..]
    }
}

impl CompiledSpec {
    #[must_use]
    pub fn outcome_types(&self) -> Vec<ValueType> {
        self.outcomes.iter().map(Query::value_type).collect()
    }

    #[must_use]
    pub fn labels(&self, events: &[SlotEvent<'_>], tape_end_ms: i64) -> Vec<HeadLabels> {
        self.heads(events, None, |i, _| Some(&events[i + 1..]), tape_end_ms)
    }

    #[must_use]
    pub fn tape_labels(&self, tape: &[TapeEvent<'_>], tape_end_ms: i64) -> Vec<HeadLabels> {
        use std::collections::HashMap;
        let (mut streams, mut own) = (Vec::<Stream<'_>>::new(), Vec::with_capacity(tape.len()));
        let (mut by_key, mut groups) = (HashMap::new(), HashMap::<u64, Stream<'_>>::new());
        for (i, t) in tape.iter().enumerate() {
            let s = *by_key
                .entry((t.global, if t.global { 0 } else { t.tenant }))
                .or_insert_with(|| {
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
            Some(&streams),
            |i, scope| match scope {
                crate::spec::Scope::Entity => Some(streams[own[i]].after(i)),
                crate::spec::Scope::Group => groups.get(&tape[i].group?).map(|s| s.after(i)),
                crate::spec::Scope::Global => Some(global.map_or(&[][..], |s| s.after(i))),
            },
            tape_end_ms,
        )
    }

    #[must_use]
    pub fn rank_sets(&self, rank: usize, tape: &[TapeEvent<'_>]) -> Vec<Option<usize>> {
        let Some(r) = self.spec.ranks.get(rank) else {
            return vec![None; tape.len()];
        };
        let mut open = std::collections::HashMap::new();
        tape.iter()
            .enumerate()
            .map(|(i, t)| {
                let (g, kind) = (t.group?, t.event.kind());
                if kind == r.decision {
                    open.insert(g, i);
                }
                (kind == r.candidate)
                    .then(|| open.get(&g).copied())
                    .flatten()
            })
            .collect()
    }

    #[must_use]
    pub fn rank_value(
        &self,
        rank: usize,
        tape: &[TapeEvent<'_>],
        labels: &[Option<f32>],
        scores: &[f32],
    ) -> (f64, u64) {
        #[derive(Default)]
        struct Set(u16, Option<(u16, f32)>, Option<ActLabel>);
        let Some(r) = self.spec.ranks.get(rank) else {
            return (f64::NAN, 0);
        };
        let mut index = std::collections::HashMap::new();
        let mut sets = Vec::<Set>::new();
        for (i, d) in self.rank_sets(rank, tape).into_iter().enumerate() {
            let Some(d) = d else { continue };
            let j = *index.entry(d).or_insert_with(|| {
                sets.push(Set::default());
                sets.len() - 1
            });
            let Set(n, best, logged) = &mut sets[j];
            let k = *n;
            *n = n.saturating_add(1);
            if let Some(&v) = scores.get(i).filter(|v| v.is_finite()) {
                if best.is_none_or(|(_, b)| v > b) {
                    *best = Some((k, v));
                }
            }
            if let Some(reward) = labels.get(i).copied().flatten() {
                *logged =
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
            .filter_map(|Set(_, best, l)| Some((best.map_or(u16::MAX, |b| b.0), (*l)?)))
            .unzip();
        (act_value(&choices, &logged), act_rows(&choices, &logged))
    }

    fn heads<'s, 'e: 's>(
        &self,
        events: &[SlotEvent<'e>],
        entity_streams: Option<&[Stream<'e>]>,
        future: impl Fn(usize, crate::spec::Scope) -> Option<&'s [SlotEvent<'e>]>,
        end: i64,
    ) -> Vec<HeadLabels> {
        use crate::spec::Scope;
        let n = events.len();
        let eval_entity = |cq: &CompiledQuery, kind_filter: Option<u16>| -> Vec<Option<f32>> {
            let mut vals = vec![None; n];
            match entity_streams {
                Some(streams) => {
                    for s in streams {
                        cq.eval_stream(&s.ev, Some(&s.pos), kind_filter, end, &mut vals);
                    }
                }
                None => cq.eval_stream(events, None, kind_filter, end, &mut vals),
            }
            vals
        };
        let mut out = Vec::with_capacity(self.spec.head_names().len());
        for (o, cq) in self.spec.outcomes.iter().zip(&self.c_outcomes) {
            let scope = o.stream();
            let vals = if scope == Scope::Entity {
                eval_entity(cq, None)
            } else {
                (0..n)
                    .map(|i| {
                        let f = future(i, scope)?;
                        let f = &f[f.partition_point(|x| x.ts_ms <= events[i].ts_ms)..];
                        cq.label_at(&events[i], f, end)
                    })
                    .collect()
            };
            out.push(HeadLabels::Outcome(vals));
        }
        for ((a, cq), ca) in self.spec.acts.iter().zip(&self.c_rewards).zip(&self.c_acts) {
            let rewards: Vec<Option<f32>> = match ca.kind {
                None => vec![None; n],
                Some(ak) if a.scope == Scope::Entity => eval_entity(cq, Some(ak)),
                Some(ak) => (0..n)
                    .map(|i| {
                        let e = &events[i];
                        (e.kind == ak).then_some(())?;
                        cq.label_at(e, future(i, a.scope)?, end)
                    })
                    .collect(),
            };
            out.push(if a.factors.is_empty() {
                HeadLabels::Act(
                    rewards
                        .into_iter()
                        .enumerate()
                        .map(|(i, r)| {
                            let reward = r?;
                            let e = &events[i];
                            let propensity = read_compiled_propensity(e, ca.has_act_prop, ca.prop)
                                .unwrap_or(0.0);
                            Some(ActLabel {
                                choice: ca.choice.as_ref()?.pick(e)?,
                                reward,
                                propensity,
                            })
                        })
                        .collect(),
                )
            } else {
                HeadLabels::FactoredAct(
                    rewards
                        .into_iter()
                        .enumerate()
                        .map(|(i, r)| {
                            let reward = r?;
                            let e = &events[i];
                            let propensity = read_compiled_propensity(e, ca.has_act_prop, ca.prop)
                                .unwrap_or(0.0);
                            let choices = ca
                                .factors
                                .iter()
                                .map(|(cf, _)| cf.as_ref()?.pick(e))
                                .collect::<Option<_>>()?;
                            let propensities = a
                                .factors
                                .iter()
                                .zip(&ca.factors)
                                .map(|(f, (_, pf))| match f.propensity.as_deref() {
                                    Some(_) => read_compiled_propensity(e, true, *pf),
                                    None => (!ca.has_act_prop).then_some(1.0),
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
        for (cq, cr) in self.c_relevance.iter().zip(&self.c_ranks) {
            let mut vals = match cr.candidate_kind {
                None => vec![None; n],
                Some(ck) => eval_entity(cq, Some(ck)),
            };
            if cr.has_chosen {
                for (i, v) in vals.iter_mut().enumerate() {
                    if v.is_some() && cr.chosen_field.and_then(|f| f.read(&events[i])) != Some(1.0)
                    {
                        *v = None;
                    }
                }
            }
            out.push(HeadLabels::Rank(vals));
        }
        out
    }
}

/// ROC-AUC with ties averaged (`0.5` when a class is missing).
#[must_use]
pub fn roc_auc(scores: &[f32], labels: &[bool]) -> f64 {
    let n = scores.len().min(labels.len());
    let mut idx: Vec<usize> = (0..n).filter(|&i| scores[i].is_finite()).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let (mut rank_sum, mut pos, mut i) = (0.0f64, 0u64, 0usize);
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
        0.5
    } else {
        (rank_sum - (pos * (pos + 1)) as f64 / 2.0) / (pos * neg) as f64
    }
}

#[must_use]
pub fn ranks_models(t: Option<ValueType>, labels: &HeadLabels) -> bool {
    match (t, labels) {
        (Some(ValueType::Bool), HeadLabels::Outcome(l)) => {
            l.iter().flatten().any(|y| *y >= 0.5) && l.iter().flatten().any(|y| *y < 0.5)
        }
        _ => labels.counts().0 > 0,
    }
}

#[must_use]
pub fn outcome_metric(t: ValueType, preds: &[f32], labels: &[f32]) -> f64 {
    match t {
        ValueType::Bool => roc_auc(preds, &labels.iter().map(|y| *y >= 0.5).collect::<Vec<_>>()),
        ValueType::Number => 2.0 * neg_pinball(preds, labels, 0.5),
    }
}

fn ratio(num: f64, den: f64) -> f64 {
    if den > 0.0 {
        num / den
    } else {
        f64::NAN
    }
}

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
            preds.push(e.number(field).filter(|p| p.is_finite())? as f32);
            ys.push(*y);
        }
    }
    (!ys.is_empty()).then(|| outcome_metric(t, &preds, &ys))
}

pub const TEACHER_LIVE: &str = "live";
pub const TEACHER_ACT: &str = "act";
pub const LIVE_TEACHER_ANNEAL: f64 = 0.3;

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
                if q.at.as_ref().is_some_and(|p| !p.matches(e)) {
                    return None;
                }
                let v = e.number(field).filter(|v| v.is_finite())? as f32;
                Some(if bool_head { v.clamp(0.0, 1.0) } else { v })
            })
            .collect(),
    )
}

#[must_use]
pub fn live_teacher_weight(step: u64, total: u64) -> f32 {
    let end = total as f64 * LIVE_TEACHER_ANNEAL;
    if end <= 0.0 {
        0.0
    } else {
        (1.0 - step as f64 / end).max(0.0) as f32
    }
}

fn weight(matched: bool, p: f32) -> f64 {
    if matched && p > 0.0 && p.is_finite() {
        1.0 / f64::from(p)
    } else {
        0.0
    }
}

fn add_row(s: &mut ImportanceSums, matched: bool, p: f32, r: f32) {
    let w = weight(matched, p);
    s.n += 1;
    s.sw += w;
    s.sw2 += w * w;
    s.swr += w * f64::from(r);
    s.unsupported += u64::from(!matched && p >= 1.0);
}

#[must_use]
pub fn act_value(choices: &[u16], logged: &[ActLabel]) -> f64 {
    let s = act_sums(choices, logged);
    ratio(s.swr, s.sw)
}

#[must_use]
pub fn act_sums(choices: &[u16], logged: &[ActLabel]) -> ImportanceSums {
    let mut s = ImportanceSums::default();
    for (c, l) in choices.iter().zip(logged) {
        if l.propensity > 0.0 && l.propensity.is_finite() {
            add_row(&mut s, *c == l.choice, l.propensity, l.reward);
        }
    }
    s
}

/// Self-Normalized Doubly-Robust (SNDR) importance sums using a frozen critic `q_hat`:
/// `q_hat_policy[i] = q_hat(s_i, choices[i])`, `q_hat_logged[i] = q_hat(s_i, logged[i].choice)`.
/// When `q_hat` is shared identically between candidate and champion, paired block deltas remain
/// unbiased while slashing variance whenever `q_hat` correlates with `reward`.
#[must_use]
pub fn act_sums_dr(
    choices: &[u16],
    logged: &[ActLabel],
    q_hat_policy: &[f32],
    q_hat_logged: &[f32],
) -> ImportanceSums {
    let mut s = ImportanceSums::default();
    let (mut dm_sum, mut sw_res) = (0.0f64, 0.0f64);
    for (((c, l), &qp), &ql) in choices
        .iter()
        .zip(logged)
        .zip(q_hat_policy)
        .zip(q_hat_logged)
    {
        if l.propensity > 0.0 && l.propensity.is_finite() && qp.is_finite() && ql.is_finite() {
            let matched = *c == l.choice;
            let w = weight(matched, l.propensity);
            add_row(&mut s, matched, l.propensity, l.reward);
            dm_sum += f64::from(qp);
            sw_res += w * (f64::from(l.reward) - f64::from(ql));
        }
    }
    if s.n > 0 {
        s.dm_sum = Some(dm_sum);
        s.sw_res = Some(sw_res);
    }
    s
}

/// Pooled Self-Normalized Doubly-Robust (SNDR) policy value.
#[must_use]
pub fn act_value_dr(
    choices: &[u16],
    logged: &[ActLabel],
    q_hat_policy: &[f32],
    q_hat_logged: &[f32],
) -> f64 {
    act_sums_dr(choices, logged, q_hat_policy, q_hat_logged).value()
}

#[must_use]
pub fn act_live_sums(logged: &[ActLabel]) -> ImportanceSums {
    live_sums(
        logged
            .iter()
            .filter(|l| l.propensity > 0.0 && l.propensity.is_finite())
            .map(|l| l.reward),
    )
}

fn live_sums(rewards: impl Iterator<Item = f32>) -> ImportanceSums {
    let mut s = ImportanceSums::default();
    rewards.for_each(|r| add_row(&mut s, true, 1.0, r));
    s
}

#[must_use]
pub fn factored_sums<C: AsRef<[u16]>, L: std::borrow::Borrow<FactoredActLabel>>(
    choices: &[C],
    logged: &[L],
) -> Vec<ImportanceSums> {
    let mut acc = Vec::new();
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

#[must_use]
pub fn act_rows(choices: &[u16], logged: &[ActLabel]) -> u64 {
    choices
        .iter()
        .zip(logged)
        .filter(|(c, l)| weight(**c == l.choice, l.propensity) > 0.0)
        .count() as u64
}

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

#[must_use]
pub fn factored_value<C: AsRef<[u16]>, L: std::borrow::Borrow<FactoredActLabel>>(
    choices: &[C],
    logged: &[L],
) -> f64 {
    let (n, s) = factored_sums(choices, logged)
        .iter()
        .filter(|t| t.sw > 0.0)
        .fold((0u32, 0.0f64), |(n, s), t| (n + 1, s + t.swr / t.sw));
    ratio(s, f64::from(n))
}

#[must_use]
pub fn factored_live_value<L: std::borrow::Borrow<FactoredActLabel>>(logged: &[L]) -> f64 {
    let s = factored_live_sums(logged);
    ratio(s.swr, s.sw)
}

#[must_use]
pub fn factored_rows<L: std::borrow::Borrow<FactoredActLabel>>(logged: &[L]) -> u64 {
    logged
        .iter()
        .filter(|l| factored_usable(None, l.borrow()))
        .count() as u64
}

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
            let fin = |x: f32| if x.is_finite() { x } else { f32::MIN };
            fin(scores[*b])
                .total_cmp(&fin(scores[*a]))
                .then(rel[*a].total_cmp(&rel[*b]))
        });
        sum += dcg(&ranked) / best;
        count += 1;
    }
    ratio(sum, count as f64)
}

#[must_use]
pub fn neg_pinball(preds: &[f32], labels: &[f32], q: f64) -> f64 {
    neg_pinball_iter(preds.iter().copied().zip(labels.iter().copied()), q)
}

fn neg_pinball_iter(pairs: impl Iterator<Item = (f32, f32)>, q: f64) -> f64 {
    let (n, acc) = pairs.filter(|(p, y)| p.is_finite() && y.is_finite()).fold(
        (0usize, 0.0f64),
        |(n, acc), (p, y)| {
            let d = f64::from(y - p);
            (n + 1, acc + (q * d).max((q - 1.0) * d))
        },
    );
    ratio(-acc, n as f64)
}

fn label_quantile(labels: &[f32], q: f64) -> Option<f32> {
    let mut v: Vec<f32> = labels.iter().copied().filter(|y| y.is_finite()).collect();
    v.sort_unstable_by(f32::total_cmp);
    let n = v.len();
    v.get(((q * n as f64).ceil() as usize).clamp(1, n.max(1)) - 1)
        .copied()
}

#[must_use]
pub fn marginal_score(
    compiled: &CompiledSpec,
    head: usize,
    lockbox: &[TapeEvent<'_>],
    labels: &HeadLabels,
) -> Option<f64> {
    let spec = &compiled.spec;
    let (n_out, n_act) = (spec.outcomes.len(), spec.acts.len());
    let const_pinball = |ys: &[f32], q: f64| {
        label_quantile(ys, q).map_or(f64::NAN, |c| {
            neg_pinball_iter(ys.iter().map(|&y| (c, y)), q)
        })
    };
    let s = match labels {
        HeadLabels::Outcome(y) => {
            let o = spec.outcomes.get(head)?;
            let ys: Vec<f32> = y.iter().flatten().copied().collect();
            if ys.is_empty() {
                return None;
            }
            match *compiled.outcome_types().get(head)? {
                ValueType::Number if !o.quantiles.is_empty() => {
                    o.quantiles
                        .iter()
                        .map(|&q| const_pinball(&ys, q))
                        .sum::<f64>()
                        / o.quantiles.len() as f64
                }
                ValueType::Number => 2.0 * const_pinball(&ys, 0.5),
                ValueType::Bool => 0.5,
            }
        }
        HeadLabels::Act(y) => {
            spec.acts.get(head.checked_sub(n_out)?)?;
            let live = act_live_sums(&y.iter().flatten().copied().collect::<Vec<_>>());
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
            let (ys, gs): (Vec<f32>, Vec<u64>) = y
                .iter()
                .zip(&sets)
                .filter_map(|(v, g)| Some(((*v)?, (*g)? as u64)))
                .unzip();
            if r.chosen.is_some() {
                ratio(ys.iter().map(|&v| f64::from(v)).sum(), ys.len() as f64)
            } else {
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
        // deterministic (1); an act-level propensity without per-factor propensities is refused
        // at spec validation (so it never fails silently at eval); a declared factor field
        // missing at one decision leaves that row unjudged.
        let props = |s: &CompiledSpec| match &s.tape_labels(&tape, 2 * day)[3] {
            HeadLabels::FactoredAct(v) => v[0].as_ref().map(|a| a.propensities.clone()),
            _ => None,
        };
        assert_eq!(props(&spec), Some(vec![1.0]));
        let mut joint = spec.spec.clone();
        joint.acts[2].propensity = Some("amount".into());
        assert!(joint.compile().is_err());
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
                critical: None,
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
            critical: None,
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

    #[test]
    fn compiled_sliding_window_matches_naive_query_label_at_across_windows_and_aggs() {
        let mut sp = asg_spec();
        sp.outcomes = vec![
            crate::spec::OutcomeDef {
                name: "occ_within".into(),
                query: "occurs(Reply).within(50ms)".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "occ_unless".into(),
                query: "occurs(Reply).within(50ms).unless(Outbound.where(channel==Call))".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "occ_count_between".into(),
                query: "occurs(Reply).between(10ms,40ms).count()".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "val_sum".into(),
                query: "value(amount).where(amount>0).sum().within(50ms)".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "val_mean_between".into(),
                query: "value(amount).mean().between(10ms,40ms)".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "val_max".into(),
                query: "value(amount).max().within(50ms)".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "val_min".into(),
                query: "value(amount).min().within(50ms)".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "val_last".into(),
                query: "value(amount).last().within(50ms)".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
        ];
        let compiled = sp.compile().unwrap();
        let schema = &sp.events;
        let feats: Vec<[f32; 3]> = (0..120usize)
            .map(|i| {
                let amt = ((i as f64 * 1.7).sin() * 10.0) as f32;
                let symlog = amt.signum() * (1.0 + amt.abs()).ln();
                if i % 3 == 0 {
                    [1.0, 0.0, symlog]
                } else {
                    [0.0, 1.0, symlog]
                }
            })
            .collect();
        let events: Vec<SlotEvent<'_>> = (0..120usize)
            .map(|i| SlotEvent {
                schema,
                kind: (i % 3) as u16,
                // Include duplicate timestamps to stress boundary ties.
                ts_ms: ((i / 2) * 7) as i64,
                features: &feats[i],
            })
            .collect();
        let end = 380;
        let fast = compiled.labels(&events, end);
        for (h, o) in sp.outcomes.iter().enumerate() {
            let naive_q = Query::parse(&o.query).unwrap();
            let HeadLabels::Outcome(got) = &fast[h] else {
                panic!("outcome");
            };
            for i in 0..events.len() {
                let want = naive_q.label_at(&events[i], &events[i + 1..], end);
                match (got[i], want) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        assert!(
                            (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                            "head {} row {i}: fast={a} naive={b}",
                            o.name
                        );
                    }
                    (a, b) => panic!("head {} row {i}: fast={a:?} naive={b:?}", o.name),
                }
            }
        }
    }

    #[test]
    fn right_censoring_masks_occurrences_in_incomplete_trailing_horizon() {
        let mut sp = asg_spec();
        sp.outcomes = vec![
            crate::spec::OutcomeDef {
                name: "occ_within".into(),
                query: "occurs(Reply).within(100ms)".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "occ_unless".into(),
                query: "occurs(Reply).within(100ms).unless(Outbound.where(channel==Call))".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
            crate::spec::OutcomeDef {
                name: "occ_between".into(),
                query: "occurs(Reply).between(20ms,80ms)".into(),
                quantiles: vec![],
                live: None,
                scope: None,
                critical: None,
            },
        ];
        let compiled = sp.compile().unwrap();
        let schema = &sp.events;
        let kind_of = |name: &str| schema.kinds.iter().position(|k| k == name).expect(name) as u16;
        let (k_in, k_out, k_rep) = (kind_of("Inbound"), kind_of("Outbound"), kind_of("Reply"));
        let feats = [1.0f32, 0.0, 0.0];
        let call_feats = [0.0f32, 1.0, 0.0];
        // Complete trigger at ts=0 (horizon ends at 100 <= tape_end=150), followed by a Reply at 40.
        // Trailing trigger at ts=100 (horizon ends at 200 > tape_end=150), with BOTH a Reply at 130
        // and a vetoing Call at 140 strictly before tape_end=150.
        let events = vec![
            SlotEvent {
                schema,
                kind: k_in,
                ts_ms: 0,
                features: &feats,
            },
            SlotEvent {
                schema,
                kind: k_rep,
                ts_ms: 40,
                features: &feats,
            },
            SlotEvent {
                schema,
                kind: k_in,
                ts_ms: 100,
                features: &feats,
            },
            SlotEvent {
                schema,
                kind: k_rep,
                ts_ms: 130,
                features: &feats,
            },
            SlotEvent {
                schema,
                kind: k_out,
                ts_ms: 140,
                features: &call_feats,
            },
        ];
        let tape_end = 150;
        let fast = compiled.labels(&events, tape_end);
        // Row 0 (complete window): all 3 heads label cleanly as Some(1.0).
        for (h, o) in sp.outcomes.iter().enumerate() {
            let HeadLabels::Outcome(got) = &fast[h] else {
                panic!("outcome");
            };
            assert_eq!(got[0], Some(1.0), "complete row 0 for {}", o.name);
            // Row 2 (ts_trigger=100 < ts_match=130 <= tape_end=150 < ts_trigger+100=200):
            // MUST be None (censored), NEVER Some(1.0) or Some(0.0)!
            assert_eq!(
                got[2], None,
                "incomplete trailing horizon row 2 for {} must be censored",
                o.name
            );
            // Verify naive Query::label_at matches CompiledQuery::eval_stream bit-for-bit.
            let naive = Query::parse(&o.query).unwrap();
            for i in 0..events.len() {
                assert_eq!(
                    got[i],
                    naive.label_at(&events[i], &events[i + 1..], tape_end),
                    "fast vs naive mismatch on {} row {i}",
                    o.name
                );
            }
        }
    }
}
