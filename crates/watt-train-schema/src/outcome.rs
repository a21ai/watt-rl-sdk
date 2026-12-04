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
//! occurs(JobBooked).within(7d).unless(Declined)        0 if a Declined is in the window
//! ```
//!
//! "Future" is a later **stream position** of the same entity: event `j > i`, never
//! `j == i`, even at the same millisecond. A label whose window is not fully inside the tape
//! is masked unless it is already decided (a bool that has occurred).

use std::fmt;

/// Durations accept `ms`, `s`, `m`, `h`, `d`.
fn parse_dur(s: &str) -> Result<i64, String> {
    let s = s.trim();
    let split = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (n, unit) = s.split_at(split);
    let n: i64 = n.parse().map_err(|_| format!("bad duration `{s}`"))?;
    let mul = match unit {
        "ms" => 1,
        "s" => 1_000,
        "m" => 60_000,
        "h" => 3_600_000,
        "d" => 86_400_000,
        _ => return Err(format!("bad duration unit in `{s}` (ms, s, m, h, d)")),
    };
    Ok(n * mul)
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
    /// Aggregate of a numeric field over matching window events.
    Value { field: String, agg: Agg },
}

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

fn ident(s: &str) -> Result<String, String> {
    let s = s.trim();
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

impl Pattern {
    /// `Kind` or `Kind.where(field==v,field2>3)`.
    ///
    /// # Errors
    /// A malformed pattern.
    pub fn parse(s: &str) -> Result<Self, String> {
        let (kind, rest) = match s.find(".where(") {
            Some(p) => (&s[..p], Some(&s[p + 7..])),
            None => (s, None),
        };
        let mut preds = Vec::new();
        if let Some(r) = rest {
            let inner = r.strip_suffix(')').ok_or("where(..) must close")?;
            for p in inner.split(',') {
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
                preds.push(Pred {
                    field: ident(f)?,
                    cmp,
                    value: v.trim().to_string(),
                });
            }
        }
        Ok(Self {
            kind: ident(kind)?,
            preds,
        })
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.kind)?;
        if !self.preds.is_empty() {
            f.write_str(".where(")?;
            for (i, p) in self.preds.iter().enumerate() {
                if i > 0 {
                    f.write_str(",")?;
                }
                let op = match p.cmp {
                    Cmp::Eq => "==",
                    Cmp::Ne => "!=",
                    Cmp::Gt => ">",
                    Cmp::Lt => "<",
                };
                write!(f, "{}{op}{}", p.field, p.value)?;
            }
            f.write_str(")")?;
        }
        Ok(())
    }
}

impl fmt::Display for Query {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.measure {
            Measure::Occurs { pattern, .. } => write!(f, "occurs({pattern})")?,
            Measure::Value { field, agg } => write!(
                f,
                "value({field}).{}()",
                match agg {
                    Agg::Sum => "sum",
                    Agg::Mean => "mean",
                    Agg::Max => "max",
                    Agg::Min => "min",
                    Agg::Last => "last",
                }
            )?,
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
        e.kind() == self.kind
            && self.preds.iter().all(|p| {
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
            Measure::Value { field, agg } => {
                if !complete {
                    return None;
                }
                let (mut n, mut acc, mut last) = (0usize, 0.0f64, None);
                let (mut mx, mut mn) = (f64::NEG_INFINITY, f64::INFINITY);
                for v in window.filter_map(|x| x.number(field)) {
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
}
