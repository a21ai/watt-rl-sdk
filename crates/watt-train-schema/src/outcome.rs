//! Outcomes: declarative queries over an entity's **future** events, and the one evaluator
//! that turns them into labels (the only label path; `watt-train` and the SDK share it).
//!
//! Text form (what the Rust builder writes, what `watt outcome try` takes):
//!
//! ```text
//! occurs(JobBooked).within(7d)                         bool
//! occurs(Msg.where(channel==Sms)).within(2h).count()   number
//! value(amount).sum().over(1d)                         number (sum | mean | max | min | last)
//! value(amount).sum().until(Close)                     window ends at the next Close
//! occurs(Reply).between(1h,1d)                         window [t+1h, t+1d]
//! ... .at(Inbound)                                     label only Inbound events
//! occurs(JobBooked).within(7d).unless(Declined)        0 if a Declined is anywhere in the window
//! occurs(Msg).where_(channel, Sms)                     the builder's filter calls also parse:
//! occurs(Msg).where_(vip, true).where_gt(amount, 4)    `where_(f, v)`, `where_gt`, `where_lt`
//! value(amount).on(Purchase).sum().over(1d)            sum only Purchase events' amount
//! value(amount).where(channel==Sms).sum().over(1d)     ... or only events matching the filter
//! ```
//!
//! Names may be quoted or Rust paths (`"amount"`, `Kind::Inbound`); `.over(d)` is `.within(d)`;
//! durations are `24h` or `hours(24)`; `.quantiles(..)` (a head option) is ignored.
//! `value(f).on(K)` takes `K` or `K.where(..)`, and `value(f)` the same filter calls as
//! `occurs(..)`; without them `value(f)` aggregates `f` over every event in the window.
//! [`Query`]'s `Display` is the canonical form (`occurs(Msg.where(channel==Sms))...`).
//!
//! "Future" is a later **stream position** of the same entity: event `j > i`, never
//! `j == i`, even at the same millisecond. A label whose window is not fully inside the tape
//! is masked unless it is already decided (a bool that has occurred).

use std::fmt::{self, Write as _};

/// Durations: `24h` (units `ms`, `s`, `m`, `h`, `d`) or the Rust builder's `hours(24)`
/// (`ms`, `secs`, `minutes`, `hours`, `days`).
fn parse_dur(s: &str) -> Result<i64, String> {
    let s = s.trim();
    let (n, unit) = match s.strip_suffix(')').and_then(|x| x.split_once('(')) {
        Some((unit, n)) => (n, unit),
        None => s.split_at(s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len())),
    };
    let mul = match unit {
        "ms" => 1,
        "s" | "secs" => 1_000,
        "m" | "minutes" => 60_000,
        "h" | "hours" => 3_600_000,
        "d" | "days" => 86_400_000,
        _ => 0,
    };
    match n.parse::<i64>() {
        Ok(n) if mul > 0 => Ok(n * mul),
        _ => Err(format!(
            "bad duration `{s}`: write e.g. 24h or hours(24) (units ms, s, m, h, d)"
        )),
    }
}

/// A duration in the grammar's spelling (`20d`, `90m`).
struct Dur(i64);

impl fmt::Display for Dur {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_dur(self.0, f)
    }
}

fn fmt_dur(ms: i64, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (unit, m) in [
        ("d", 86_400_000),
        ("h", 3_600_000),
        ("m", 60_000),
        ("s", 1_000),
    ] {
        if ms != 0 && ms % m == 0 {
            return write!(f, "{}{unit}", ms / m);
        }
    }
    write!(f, "{ms}ms")
}

/// Comparison of a field predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Gt,
    Lt,
}

/// `field op value` (`value` is a category variant name or a number).
#[derive(Debug, Clone, PartialEq)]
pub struct Pred {
    pub field: String,
    pub cmp: Cmp,
    pub value: String,
}

/// An event pattern: a kind, optionally narrowed by field predicates.
#[derive(Debug, Clone, PartialEq)]
pub struct Pattern {
    pub kind: String,
    pub preds: Vec<Pred>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agg {
    Sum,
    Mean,
    Max,
    Min,
    Last,
}

/// Which future events count.
#[derive(Debug, Clone, PartialEq)]
pub enum Window {
    /// `(t, t + d]`.
    Within(i64),
    /// `[t + off, t + off + d]`.
    Between(i64, i64),
    /// Up to (and excluding) the next event matching the pattern.
    Until(Pattern),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Measure {
    /// Did a matching event occur (bool), or how many (`count`, number).
    Occurs { pattern: Pattern, count: bool },
    /// Aggregate of a numeric field over the window events of kind `on` (any kind when `None`)
    /// that match `preds`.
    Value {
        field: String,
        agg: Agg,
        on: Option<String>,
        preds: Vec<Pred>,
    },
}

/// Every query operator this build's parser accepts (`occurs(..)`, `.within(..)`, ...): the
/// capability a trainer stamps so a planner never sends a query it can't parse. A test parses
/// each one, so an operator removed from the parser fails the build.
pub const QUERY_OPS: &[&str] = &[
    "occurs",
    "value",
    "within",
    "over",
    "between",
    "until",
    "at",
    "unless",
    "count",
    "on",
    "where",
    "where_",
    "where_gt",
    "where_lt",
    "quantiles",
    "sum",
    "mean",
    "max",
    "min",
    "last",
];

/// A parsed outcome query.
#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    pub measure: Measure,
    pub window: Window,
    /// Only events of this pattern get a label (decision points); `None` = every event.
    pub at: Option<Pattern>,
    /// Bool outcomes: `0` when a matching event is in the window (a human decline wins).
    pub unless: Option<Pattern>,
}

/// Value type of an outcome; it derives the head, the loss and the lockbox metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    Bool,
    Number,
}

impl Query {
    #[must_use]
    pub const fn value_type(&self) -> ValueType {
        match self.measure {
            Measure::Occurs { count: false, .. } => ValueType::Bool,
            _ => ValueType::Number,
        }
    }

    /// The window's length from the event (`None` for `.until(..)`).
    #[must_use]
    pub const fn window_ms(&self) -> Option<i64> {
        match self.window {
            Window::Within(d) => Some(d),
            Window::Between(o, d) => Some(o.saturating_add(d)),
            Window::Until(_) => None,
        }
    }

    /// Parse the text form (see the module docs).
    ///
    /// # Errors
    /// A malformed query.
    pub fn parse(src: &str) -> Result<Self, String> {
        let calls = split_calls(src)?;
        let mut it = calls.into_iter();
        let (head, arg) = it.next().ok_or("empty query")?;
        let mut measure = match head.as_str() {
            "occurs" => Measure::Occurs {
                pattern: Pattern::parse(&arg)?,
                count: false,
            },
            "value" => Measure::Value {
                field: ident(&arg)?,
                agg: Agg::Sum,
                on: None,
                preds: Vec::new(),
            },
            other => {
                return Err(format!(
                    "query must start with occurs(..) or value(..), not `{other}`"
                ))
            }
        };
        let (mut window, mut at, mut unless) = (None, None, None);
        for (name, arg) in it {
            match (name.as_str(), &mut measure) {
                ("within" | "over", _) => window = Some(Window::Within(parse_dur(&arg)?)),
                ("between", _) => {
                    let (a, b) = arg.split_once(',').ok_or("between(offset, duration)")?;
                    window = Some(Window::Between(parse_dur(a)?, parse_dur(b)?));
                }
                ("until", _) => window = Some(Window::Until(Pattern::parse(&arg)?)),
                ("at", _) => at = Some(Pattern::parse(&arg)?),
                ("unless", Measure::Occurs { count: false, .. }) => {
                    unless = Some(Pattern::parse(&arg)?);
                }
                ("count", Measure::Occurs { count, .. }) => *count = true,
                ("on", Measure::Value { on, preds, .. }) => {
                    let p = Pattern::parse(&arg)?;
                    *on = Some(p.kind);
                    preds.extend(p.preds);
                }
                (
                    op @ ("where" | "where_" | "where_gt" | "where_lt"),
                    Measure::Occurs {
                        pattern: Pattern { preds: ps, .. },
                        ..
                    }
                    | Measure::Value { preds: ps, .. },
                ) => {
                    if op == "where" {
                        ps.extend(preds(&arg)?);
                    } else {
                        ps.push(filter(op, &arg)?);
                    }
                }
                // A head option, not part of the labels (callers may note it).
                ("quantiles", _) => {}
                (a @ ("sum" | "mean" | "max" | "min" | "last"), Measure::Value { agg, .. }) => {
                    *agg = match a {
                        "sum" => Agg::Sum,
                        "mean" => Agg::Mean,
                        "max" => Agg::Max,
                        "min" => Agg::Min,
                        _ => Agg::Last,
                    };
                }
                (other, _) => return Err(format!("`.{other}(..)` does not apply here")),
            }
        }
        Ok(Self {
            measure,
            window: window.ok_or(
                "an outcome needs a window: .within(d), .over(d), .between(o,d) or .until(Kind)",
            )?,
            at,
            unless,
        })
    }
}

/// A name as written in Rust: quotes and a `Type::` path are dropped.
fn unquote(s: &str) -> &str {
    let s = s.trim().trim_matches(|c| c == '"' || c == '\'');
    s.rsplit("::").next().unwrap_or(s)
}

/// Why a head's labels cannot train it, if they cannot: no labels, or a bool head (one with
/// `positives`) whose labels are all one class. `q` (an outcome's query) adds the likely cause:
/// a window longer than the tape span (`span_ms`), or an `.unless(..)` veto.
#[must_use]
pub fn label_warning(
    q: Option<&Query>,
    labelled: usize,
    positives: Option<usize>,
    span_ms: i64,
) -> Option<String> {
    let mut w = match positives {
        _ if labelled == 0 => "0 labels".to_string(),
        Some(0) => format!("constant label: 0 positives in {labelled}"),
        Some(p) if p == labelled => format!("constant label: all {labelled} positive"),
        _ => return None,
    };
    if let Some(q) = q {
        if let Some(d) = q.window_ms().filter(|d| *d > span_ms) {
            let _ = write!(
                w,
                "; window {} > tape span {:.1}d: every label is masked or incomplete",
                Dur(d),
                span_ms as f64 / 86_400_000.0
            );
        }
        if let (Some(0), Some(u)) = (positives, &q.unless) {
            let _ = write!(
                w,
                "; `.unless({u})` vetoes on a {u} anywhere in the window, in any order: \
                 for \"unless {u} happens first\" use `.until({u})`"
            );
        }
    }
    Some(w)
}

fn ident(s: &str) -> Result<String, String> {
    let s = unquote(s);
    if s.is_empty()
        || !s
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
    {
        return Err(format!("bad name `{s}`"));
    }
    Ok(s.to_string())
}

/// `a(x).b(y).c()` → `[(a, x), (b, y), (c, "")]`, respecting nested parentheses.
fn split_calls(src: &str) -> Result<Vec<(String, String)>, String> {
    let s: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'.' {
            i += 1;
        }
        let start = i;
        while i < b.len() && b[i] != b'(' {
            i += 1;
        }
        if i >= b.len() {
            return Err(format!("expected `(` after `{}`", &s[start..]));
        }
        let name = s[start..i].to_string();
        let mut depth = 0i32;
        let arg_start = i + 1;
        loop {
            match b.get(i) {
                Some(b'(') => depth += 1,
                Some(b')') => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                Some(_) => {}
                None => return Err("unbalanced parentheses".into()),
            }
            i += 1;
        }
        out.push((name, s[arg_start..i].to_string()));
        i += 1;
    }
    Ok(out)
}

/// The builder's filter calls: `where_(field, value)`, `where_gt(field, n)`, `where_lt(field, n)`.
fn filter(op: &str, arg: &str) -> Result<Pred, String> {
    let (f, v) = arg
        .split_once(',')
        .ok_or_else(|| format!("{op}(field, value), e.g. {op}(channel, Sms)"))?;
    let (cmp, value) = match op {
        "where_" => (Cmp::Eq, ident(v)?),
        _ => {
            let n: f64 = v
                .parse()
                .map_err(|_| format!("{op}({f}, {v}): the value must be a number"))?;
            (
                if op == "where_gt" { Cmp::Gt } else { Cmp::Lt },
                n.to_string(),
            )
        }
    };
    Ok(Pred {
        field: ident(f)?,
        cmp,
        value,
    })
}

/// `field==v,field2>3` (the inside of `.where(..)`).
fn preds(inner: &str) -> Result<Vec<Pred>, String> {
    inner
        .split(',')
        .map(|p| {
            let (op, cmp) = [
                ("==", Cmp::Eq),
                ("!=", Cmp::Ne),
                (">", Cmp::Gt),
                ("<", Cmp::Lt),
            ]
            .into_iter()
            .find(|(op, _)| p.contains(op))
            .ok_or_else(|| format!("predicate `{p}` needs ==, !=, > or <"))?;
            let (f, v) = p.split_once(op).ok_or("predicate")?;
            Ok(Pred {
                field: ident(f)?,
                cmp,
                value: unquote(v).to_string(),
            })
        })
        .collect()
}

impl Pattern {
    /// `Kind` or `Kind.where(field==v,field2>3)`.
    ///
    /// # Errors
    /// A malformed pattern.
    pub fn parse(s: &str) -> Result<Self, String> {
        let (kind, preds) = match s.find(".where(") {
            Some(p) => (
                &s[..p],
                preds(s[p + 7..].strip_suffix(')').ok_or("where(..) must close")?)?,
            ),
            None => (s, Vec::new()),
        };
        Ok(Self {
            kind: ident(kind)?,
            preds,
        })
    }
}

impl fmt::Display for Pred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = match self.cmp {
            Cmp::Eq => "==",
            Cmp::Ne => "!=",
            Cmp::Gt => ">",
            Cmp::Lt => "<",
        };
        write!(f, "{}{op}{}", self.field, self.value)
    }
}

/// `.where(a==b,c>1)`, or nothing without predicates.
struct Where<'a>(&'a [Pred]);

impl fmt::Display for Where<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, p) in self.0.iter().enumerate() {
            f.write_str(if i == 0 { ".where(" } else { "," })?;
            write!(f, "{p}")?;
        }
        if self.0.is_empty() {
            Ok(())
        } else {
            f.write_str(")")
        }
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.kind, Where(&self.preds))
    }
}

impl fmt::Display for Query {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.measure {
            Measure::Occurs { pattern, .. } => write!(f, "occurs({pattern})")?,
            Measure::Value {
                field,
                agg,
                on,
                preds,
            } => {
                write!(f, "value({field})")?;
                if let Some(k) = on {
                    write!(f, ".on({k})")?;
                }
                let agg = match agg {
                    Agg::Sum => "sum",
                    Agg::Mean => "mean",
                    Agg::Max => "max",
                    Agg::Min => "min",
                    Agg::Last => "last",
                };
                write!(f, "{}.{agg}()", Where(preds))?;
            }
        }
        match &self.window {
            Window::Within(d) => {
                f.write_str(".within(")?;
                fmt_dur(*d, f)?;
                f.write_str(")")?;
            }
            Window::Between(o, d) => {
                f.write_str(".between(")?;
                fmt_dur(*o, f)?;
                f.write_str(",")?;
                fmt_dur(*d, f)?;
                f.write_str(")")?;
            }
            Window::Until(p) => write!(f, ".until({p})")?,
        }
        if matches!(self.measure, Measure::Occurs { count: true, .. }) {
            f.write_str(".count()")?;
        }
        if let Some(p) = &self.at {
            write!(f, ".at({p})")?;
        }
        if let Some(p) = &self.unless {
            write!(f, ".unless({p})")?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------

/// What the evaluator needs from an event (implemented over decoded tape records).
pub trait EventAccess {
    fn kind(&self) -> &str;
    fn ts_ms(&self) -> i64;
    /// A category field's variant name.
    fn category(&self, field: &str) -> Option<&str>;
    /// A numeric field's raw value.
    fn number(&self, field: &str) -> Option<f64>;
}

/// A bool predicate value: `true`/`false` (bool fields read as `1.0`/`0.0`).
#[must_use]
pub fn bool_value(s: &str) -> Option<f64> {
    match s {
        "true" | "1" => Some(1.0),
        "false" | "0" => Some(0.0),
        _ => None,
    }
}

/// A numeric predicate value (`true`/`false` read as `1`/`0`).
fn pred_number(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().or_else(|| bool_value(s))
}

impl Pattern {
    /// Does `e` match?
    #[must_use]
    pub fn matches<E: EventAccess>(&self, e: &E) -> bool {
        e.kind() == self.kind && preds_match(&self.preds, e)
    }
}

/// Does `e` satisfy every predicate?
fn preds_match<E: EventAccess>(preds: &[Pred], e: &E) -> bool {
    preds.iter().all(|p| {
        if let Some(c) = e.category(&p.field) {
            match p.cmp {
                Cmp::Eq => c == p.value,
                Cmp::Ne => c != p.value,
                _ => false,
            }
        } else if let (Some(x), Some(v)) = (e.number(&p.field), pred_number(&p.value)) {
            match p.cmp {
                Cmp::Eq => (x - v).abs() < 1e-9,
                Cmp::Ne => (x - v).abs() >= 1e-9,
                Cmp::Gt => x > v,
                Cmp::Lt => x < v,
            }
        } else {
            false
        }
    })
}

impl Query {
    /// Labels for every event of one entity's stream (in stream order): `out[i]` is the
    /// outcome of event `i`, `None` when undefined (not a decision point, or the window is not
    /// fully inside the tape and the answer is not yet decided). `tape_end_ms` is the last
    /// timestamp the tape covers (for every entity).
    pub fn evaluate<E: EventAccess>(
        &self,
        events: &[E],
        tape_end_ms: i64,
        out: &mut [Option<f32>],
    ) {
        for (i, o) in out.iter_mut().enumerate().take(events.len()) {
            *o = self.label_at(&events[i], &events[i + 1..], tape_end_ms);
        }
    }

    /// The label of event `e` given the events that follow it (`future`, in stream order):
    /// the one-event form of [`Self::evaluate`]. Scoped rewards pass another stream's later
    /// events as `future`.
    pub fn label_at<E: EventAccess>(&self, e: &E, future: &[E], tape_end_ms: i64) -> Option<f32> {
        if self.at.as_ref().is_some_and(|p| !p.matches(e)) {
            return None;
        }
        let t = e.ts_ms();
        // Window bounds over later stream positions j > i.
        let (lo, hi, complete) = match &self.window {
            Window::Within(d) => (
                i64::MIN,
                t.saturating_add(*d),
                tape_end_ms >= t.saturating_add(*d),
            ),
            Window::Between(o, d) => {
                let hi = t.saturating_add(*o).saturating_add(*d);
                (t.saturating_add(*o), hi, tape_end_ms >= hi)
            }
            Window::Until(p) => {
                let end = future
                    .iter()
                    .find(|x| p.matches(*x))
                    .map(EventAccess::ts_ms);
                (i64::MIN, end.unwrap_or(i64::MAX), end.is_some())
            }
        };
        let until_stop = match &self.window {
            Window::Until(p) => Some(p),
            _ => None,
        };
        let window = future
            .iter()
            .take_while(|x| until_stop.is_none_or(|p| !p.matches(*x)))
            .take_while(|x| x.ts_ms() <= hi)
            .filter(|x| x.ts_ms() >= lo);
        match &self.measure {
            Measure::Occurs {
                pattern,
                count: false,
            } => {
                let (mut hit, mut vetoed) = (false, false);
                for x in window {
                    vetoed |= self.unless.as_ref().is_some_and(|u| u.matches(x));
                    hit |= pattern.matches(x);
                }
                if vetoed {
                    Some(0.0)
                } else if hit && self.unless.is_none() {
                    Some(1.0)
                } else {
                    // With a veto pattern a hit is final only once the window is complete.
                    complete.then_some(f32::from(u8::from(hit)))
                }
            }
            Measure::Occurs {
                pattern,
                count: true,
            } => {
                let n = window.filter(|x| pattern.matches(*x)).count();
                complete.then_some(n as f32)
            }
            Measure::Value {
                field,
                agg,
                on,
                preds,
            } => {
                if !complete {
                    return None;
                }
                let (mut n, mut acc, mut last) = (0usize, 0.0f64, None);
                let (mut mx, mut mn) = (f64::NEG_INFINITY, f64::INFINITY);
                let mine =
                    |x: &&E| on.as_ref().is_none_or(|k| x.kind() == k) && preds_match(preds, *x);
                for v in window.filter(mine).filter_map(|x| x.number(field)) {
                    n += 1;
                    acc += v;
                    mx = mx.max(v);
                    mn = mn.min(v);
                    last = Some(v);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    struct E {
        kind: &'static str,
        ts: i64,
        channel: Option<&'static str>,
        amount: Option<f64>,
    }
    impl EventAccess for E {
        fn kind(&self) -> &str {
            self.kind
        }
        fn ts_ms(&self) -> i64 {
            self.ts
        }
        fn category(&self, f: &str) -> Option<&str> {
            (f == "channel").then_some(self.channel).flatten()
        }
        fn number(&self, f: &str) -> Option<f64> {
            (f == "amount").then_some(self.amount).flatten()
        }
    }
    fn e(kind: &'static str, ts: i64) -> E {
        E {
            kind,
            ts,
            channel: None,
            amount: None,
        }
    }
    const H: i64 = 3_600_000;
    const D: i64 = 24 * H;

    fn labels(q: &str, ev: &[E], end: i64) -> Vec<Option<f32>> {
        let q = Query::parse(q).unwrap();
        let mut out = vec![None; ev.len()];
        q.evaluate(ev, end, &mut out);
        out
    }

    #[test]
    fn parses_and_prints_round_trip() {
        for s in [
            "occurs(JobBooked).within(7d)",
            "occurs(Msg.where(channel==Sms)).within(2h).count()",
            "value(amount).sum().within(1d)",
            "value(amount).mean().until(Close)",
            "occurs(Reply).between(1h,1d).at(Inbound)",
            "occurs(JobBooked).within(7d).at(Inbound).unless(Declined)",
        ] {
            let q = Query::parse(s).unwrap();
            assert_eq!(q.to_string(), s, "{q:?}");
            assert_eq!(Query::parse(&q.to_string()).unwrap(), q);
        }
        assert_eq!(
            Query::parse("value(amount).sum().over(1d)")
                .unwrap()
                .to_string(),
            "value(amount).sum().within(1d)"
        );
        assert_eq!(
            Query::parse("occurs(X).within(7d)").unwrap().value_type(),
            ValueType::Bool
        );
        assert_eq!(
            Query::parse("occurs(X).within(7d).count()")
                .unwrap()
                .value_type(),
            ValueType::Number
        );
        assert!(Query::parse("occurs(X)").is_err(), "a window is required");
        assert!(Query::parse("occurs(X).within(7y)").is_err());
        assert!(Query::parse("value(amount).count().within(1d)").is_err());
    }

    #[test]
    fn bool_outcomes_are_causal_by_stream_position_and_masked_at_the_tape_end() {
        // Same millisecond: the booking at position 1 is in the FUTURE of position 0, never of
        // itself.
        let ev = [
            e("Inbound", 0),
            e("JobBooked", 0),
            e("Inbound", 2 * D),
            e("Inbound", 9 * D),
        ];
        let l = labels("occurs(JobBooked).within(7d).at(Inbound)", &ev, 10 * D);
        assert_eq!(l, vec![Some(1.0), None, Some(0.0), None]);
        // Already decided even when the window is incomplete.
        let l = labels("occurs(JobBooked).within(7d)", &ev[..2], 0);
        assert_eq!(l[0], Some(1.0));
    }

    #[test]
    fn a_decline_in_the_window_wins() {
        let ev = [
            e("Inbound", 0),
            e("JobBooked", H),
            e("Declined", 2 * H),
            e("Inbound", 3 * D),
        ];
        let q = "occurs(JobBooked).within(7d).at(Inbound).unless(Declined)";
        assert_eq!(labels(q, &ev, 30 * D)[0], Some(0.0));
        let ev = [e("Inbound", 0), e("JobBooked", H)];
        assert_eq!(labels(q, &ev, 30 * D)[0], Some(1.0));
        assert_eq!(labels(q, &ev, D)[0], None, "a veto may still come");
    }

    #[test]
    fn predicates_counts_values_and_windows() {
        let mut ev = vec![e("Open", 0)];
        for (i, (ch, amt)) in [("Sms", 5.0), ("Email", 7.0), ("Sms", 1.0)]
            .into_iter()
            .enumerate()
        {
            ev.push(E {
                kind: "Msg",
                ts: (i as i64 + 1) * H,
                channel: Some(ch),
                amount: Some(amt),
            });
        }
        ev.push(e("Close", 10 * H));
        ev.push(E {
            kind: "Msg",
            ts: 11 * H,
            channel: Some("Sms"),
            amount: Some(100.0),
        });
        let end = 3 * D;
        assert_eq!(
            labels(
                "occurs(Msg.where(channel==Sms)).within(1d).count()",
                &ev,
                end
            )[0],
            Some(3.0)
        );
        assert_eq!(
            labels("value(amount).sum().until(Close)", &ev, end)[0],
            Some(13.0)
        );
        assert_eq!(
            labels("value(amount).max().within(1d)", &ev, end)[0],
            Some(100.0)
        );
        assert_eq!(
            labels("occurs(Msg.where(amount>6)).between(2h,1h)", &ev, end)[0],
            Some(1.0)
        );
        assert_eq!(
            labels("occurs(Msg.where(amount>6)).between(3h,1h)", &ev, end)[0],
            Some(0.0)
        );
        // No Close after the last event: until() is undefined there.
        assert_eq!(
            labels("value(amount).sum().until(Close)", &ev, end)[5],
            None
        );
        // Value outcomes need the full window.
        assert_eq!(labels("value(amount).sum().within(7d)", &ev, end)[0], None);
    }

    #[test]
    fn pasted_builder_calls_parse_or_say_what_to_write() {
        let canon = "occurs(Esc.where(topic==Tech,vip==true,csat>4)).within(1d).at(Open)";
        for pasted in [
            "occurs(Esc).where_(topic, Tech).where_(vip, true).where_gt(csat, 4).within(1d).at(Open)",
            "occurs(Kind::Esc).where_(\"topic\", Topic::Tech).within(1d).where(vip==true,csat>4).at(Kind::Open)",
            canon,
        ] {
            assert_eq!(Query::parse(pasted).unwrap().to_string(), canon, "{pasted}");
        }
        assert_eq!(
            Query::parse("value(\"csat\").sum().over(24h)")
                .unwrap()
                .to_string(),
            "value(csat).sum().within(1d)"
        );
        // Builder durations and `.quantiles(..)` (ignored) paste as written.
        let canon = |q: &str| Query::parse(q).unwrap().to_string();
        assert_eq!(
            canon("value(a).sum().over(days(2)).at(K::X).quantiles(&[0.1,0.5,0.9])"),
            "value(a).sum().within(2d).at(X)"
        );
        assert_eq!(
            canon("occurs(X).between(minutes(90),secs(30)).within(ms(500)).within(hours(24))"),
            "occurs(X).within(1d)"
        );
        let err = |q: &str| Query::parse(q).unwrap_err();
        assert!(err("occurs(X).within(weeks(2))").contains("write e.g. 24h or hours(24)"));
        assert!(err("occurs(X).where_gt(a, many).within(1d)").contains("must be a number"));
        assert!(err("occurs(X).on(Y).within(1d)").contains("does not apply"));
    }

    #[test]
    fn value_filters_by_kind_and_field_and_keeps_the_unfiltered_form() {
        let mut ev = vec![e("Open", 0)];
        for (i, (kind, ch, amt)) in [
            ("Msg", "Sms", 5.0),
            ("Buy", "Sms", 7.0),
            ("Buy", "Email", 1.0),
        ]
        .into_iter()
        .enumerate()
        {
            ev.push(E {
                kind,
                ts: (i as i64 + 1) * H,
                channel: Some(ch),
                amount: Some(amt),
            });
        }
        let end = 3 * D;
        for (q, want, canon) in [
            ("value(amount).sum().over(1d)", 13.0, "value(amount).sum().within(1d)"),
            ("value(amount).on(Buy).sum().over(1d)", 8.0, "value(amount).on(Buy).sum().within(1d)"),
            (
                "value(\"amount\").sum().on(Kind::Buy).where_(\"channel\", Channel::Sms).over(days(1))",
                7.0,
                "value(amount).on(Buy).where(channel==Sms).sum().within(1d)",
            ),
            ("value(amount).on(Buy.where(amount<2)).sum().over(1d)", 1.0, "value(amount).on(Buy).where(amount<2).sum().within(1d)"),
            ("value(amount).where(channel==Sms).max().over(1d)", 7.0, "value(amount).where(channel==Sms).max().within(1d)"),
            ("value(amount).on(Nope).mean().over(1d)", f32::NAN, "value(amount).on(Nope).mean().within(1d)"),
        ] {
            let got = labels(q, &ev, end)[0];
            assert!(got == Some(want) || (want.is_nan() && got.is_none()), "{q}: {got:?}");
            let parsed = Query::parse(q).unwrap();
            assert_eq!(parsed.to_string(), canon);
            assert_eq!(Query::parse(canon).unwrap(), parsed);
        }
    }

    #[test]
    fn label_warnings_name_the_likely_cause() {
        let q = Query::parse("occurs(Esc).within(30d).unless(Resolved)").unwrap();
        assert_eq!(label_warning(Some(&q), 10, Some(4), 14 * D), None);
        assert_eq!(
            label_warning(None, 10, None, 14 * D),
            None,
            "numbers are never constant here"
        );
        let w = label_warning(Some(&q), 10, Some(0), 14 * D).unwrap();
        assert!(w.starts_with("constant label: 0 positives in 10"), "{w}");
        assert!(
            w.contains("window 30d > tape span 14.0d") && w.contains("use `.until(Resolved)`"),
            "{w}"
        );
        assert_eq!(
            label_warning(None, 5, Some(5), D).as_deref(),
            Some("constant label: all 5 positive")
        );
        let q = Query::parse("value(a).sum().over(20d)").unwrap();
        assert!(label_warning(Some(&q), 0, None, 14 * D)
            .unwrap()
            .contains("window 20d > tape span"));
    }
}
