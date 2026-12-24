//! Declarative outcome queries over future events and their evaluator.

use std::fmt::{self, Write as _};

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

struct Dur(i64);

impl fmt::Display for Dur {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (unit, m) in [
            ("d", 86_400_000),
            ("h", 3_600_000),
            ("m", 60_000),
            ("s", 1_000),
        ] {
            if self.0 != 0 && self.0 % m == 0 {
                return write!(f, "{}{unit}", self.0 / m);
            }
        }
        write!(f, "{}ms", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Gt,
    Lt,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pred {
    pub field: String,
    pub cmp: Cmp,
    pub value: String,
}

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

const AGGS: [(&str, Agg); 5] = [
    ("sum", Agg::Sum),
    ("mean", Agg::Mean),
    ("max", Agg::Max),
    ("min", Agg::Min),
    ("last", Agg::Last),
];

const CMPS: [(&str, Cmp); 4] = [
    ("==", Cmp::Eq),
    ("!=", Cmp::Ne),
    (">", Cmp::Gt),
    ("<", Cmp::Lt),
];

#[derive(Debug, Clone, PartialEq)]
pub enum Window {
    Within(i64),
    Between(i64, i64),
    Until(Pattern),
    /// Score directly on the trigger row itself (e.g. inline `#[watt(target)]` labels with
    /// zero future lookahead and no `+1000ms` overlay events).
    AtTrigger,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Measure {
    Occurs {
        pattern: Pattern,
        count: bool,
    },
    Value {
        field: String,
        agg: Agg,
        on: Option<String>,
        preds: Vec<Pred>,
    },
}

pub const QUERY_OPS: &[&str] = &[
    "occurs",
    "value",
    "within",
    "over",
    "between",
    "until",
    "at_trigger",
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

#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    pub measure: Measure,
    pub window: Window,
    pub at: Option<Pattern>,
    pub unless: Option<Pattern>,
}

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

    #[must_use]
    pub const fn window_ms(&self) -> Option<i64> {
        match self.window {
            Window::Within(d) => Some(d),
            Window::Between(o, d) => Some(o.saturating_add(d)),
            Window::Until(_) => None,
            Window::AtTrigger => Some(0),
        }
    }

    pub fn parse(src: &str) -> Result<Self, String> {
        let mut it = split_calls(src)?.into_iter();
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
        let (mut window, mut at, mut unless, mut explicit_agg) = (None, None, None, false);
        for (name, arg) in it {
            match (name.as_str(), &mut measure) {
                ("within" | "over", _) => window = Some(Window::Within(parse_dur(&arg)?)),
                ("between", _) => {
                    let (a, b) = arg.split_once(',').ok_or("between(offset, duration)")?;
                    window = Some(Window::Between(parse_dur(a)?, parse_dur(b)?));
                }
                ("until", _) => window = Some(Window::Until(Pattern::parse(&arg)?)),
                ("at_trigger", _) => {
                    if !arg.is_empty() {
                        return Err("at_trigger() takes no arguments".into());
                    }
                    window = Some(Window::AtTrigger);
                }
                ("at", _) => at = Some(Pattern::parse(&arg)?),
                ("unless", Measure::Occurs { count: false, .. }) => {
                    unless = Some(Pattern::parse(&arg)?)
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
                ("quantiles", _) => {}
                (a, Measure::Value { agg, .. }) if AGGS.iter().any(|(n, _)| *n == a) => {
                    *agg = AGGS.iter().find(|(n, _)| *n == a).map_or(Agg::Sum, |x| x.1);
                    explicit_agg = true;
                }
                (other, _) => return Err(format!("`.{other}(..)` does not apply here")),
            }
        }
        let window = window.ok_or(
            "an outcome needs a window: .within(d), .over(d), .between(o,d), .until(Kind) or .at_trigger()",
        )?;
        // Default inline `value(col).at_trigger()` to `Agg::Last` so `NaN`-masked `#[watt(target)]`
        // columns evaluate to `None` instead of `Some(0.0)` from `Agg::Sum`.
        if matches!(window, Window::AtTrigger) && !explicit_agg {
            if let Measure::Value { agg, .. } = &mut measure {
                *agg = Agg::Last;
            }
        }
        Ok(Self {
            measure,
            window,
            at,
            unless,
        })
    }
}

fn unquote(s: &str) -> &str {
    let s = s.trim().trim_matches(|c| c == '"' || c == '\'');
    s.rsplit("::").next().unwrap_or(s)
}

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
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.'))
    {
        return Err(format!("bad name `{s}`"));
    }
    Ok(s.to_string())
}

fn split_calls(src: &str) -> Result<Vec<(String, String)>, String> {
    let s: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    let b = s.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        i += usize::from(b[i] == b'.');
        let start = i;
        while i < b.len() && b[i] != b'(' {
            i += 1;
        }
        if i >= b.len() {
            return Err(format!("expected `(` after `{}`", &s[start..]));
        }
        let (name, arg_start, mut depth) = (s[start..i].to_string(), i + 1, 0i32);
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

fn preds(inner: &str) -> Result<Vec<Pred>, String> {
    inner
        .split(',')
        .map(|p| {
            let (op, cmp) = CMPS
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
        let op = CMPS
            .iter()
            .find(|(_, c)| *c == self.cmp)
            .map_or("", |x| x.0);
        write!(f, "{}{op}{}", self.field, self.value)
    }
}

struct Where<'a>(&'a [Pred]);

impl fmt::Display for Where<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, p) in self.0.iter().enumerate() {
            write!(f, "{}{p}", if i == 0 { ".where(" } else { "," })?;
        }
        if !self.0.is_empty() {
            f.write_str(")")?;
        }
        Ok(())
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
                let agg = AGGS.iter().find(|(_, a)| a == agg).map_or("", |x| x.0);
                write!(f, "{}.{agg}()", Where(preds))?;
            }
        }
        match &self.window {
            Window::Within(d) => write!(f, ".within({})", Dur(*d))?,
            Window::Between(o, d) => write!(f, ".between({},{})", Dur(*o), Dur(*d))?,
            Window::Until(p) => write!(f, ".until({p})")?,
            Window::AtTrigger => f.write_str(".at_trigger()")?,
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

pub trait EventAccess {
    fn kind(&self) -> &str;
    fn ts_ms(&self) -> i64;
    fn category(&self, field: &str) -> Option<&str>;
    fn number(&self, field: &str) -> Option<f64>;
}

#[must_use]
pub fn bool_value(s: &str) -> Option<f64> {
    match s {
        "true" | "1" => Some(1.0),
        "false" | "0" => Some(0.0),
        _ => None,
    }
}

impl Pattern {
    #[must_use]
    pub fn matches<E: EventAccess>(&self, e: &E) -> bool {
        e.kind() == self.kind && preds_match(&self.preds, e)
    }
}

fn preds_match<E: EventAccess>(preds: &[Pred], e: &E) -> bool {
    preds.iter().all(|p| {
        if let Some(c) = e.category(&p.field) {
            matches!((p.cmp, c == p.value), (Cmp::Eq, true) | (Cmp::Ne, false))
        } else if let (Some(x), Some(v)) = (
            e.number(&p.field),
            p.value.parse::<f64>().ok().or_else(|| bool_value(&p.value)),
        ) {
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

    pub fn label_at<E: EventAccess>(&self, e: &E, future: &[E], tape_end_ms: i64) -> Option<f32> {
        if self.at.as_ref().is_some_and(|p| !p.matches(e)) {
            return None;
        }
        let t = e.ts_ms();
        let (slice, lo, hi, complete, until_stop) = match &self.window {
            Window::AtTrigger => (std::slice::from_ref(e), i64::MIN, i64::MAX, true, None),
            Window::Within(d) => (
                future,
                i64::MIN,
                t.saturating_add(*d),
                tape_end_ms >= t.saturating_add(*d),
                None,
            ),
            Window::Between(o, d) => {
                let hi = t.saturating_add(*o).saturating_add(*d);
                (future, t.saturating_add(*o), hi, tape_end_ms >= hi, None)
            }
            Window::Until(p) => {
                let end = future
                    .iter()
                    .find(|x| p.matches(*x))
                    .map(EventAccess::ts_ms);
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
            .take_while(|x| until_stop.is_none_or(|p| !p.matches(*x)))
            .take_while(|x| x.ts_ms() <= hi)
            .filter(|x| x.ts_ms() >= lo);
        match &self.measure {
            Measure::Occurs {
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
            Measure::Occurs {
                pattern,
                count: true,
            } => {
                let n = window.filter(|x| pattern.matches(*x)).count();
                Some(n as f32)
            }
            Measure::Value {
                field,
                agg,
                on,
                preds,
            } => {
                let (mut n, mut acc, mut last, mut mx, mut mn) =
                    (0usize, 0.0f64, None, f64::NEG_INFINITY, f64::INFINITY);
                for v in window
                    .filter(|x| on.as_ref().is_none_or(|k| x.kind() == k) && preds_match(preds, *x))
                    .filter_map(|x| x.number(field))
                {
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
        // Right-censoring guard: incomplete windows (`tape_end_ms < t + horizon`) MUST always
        // return `None`, even when a positive occurrence or `.unless(...)` veto happens before
        // `tape_end_ms`; otherwise trailing rows leak P(Y=1|observed)=100% (or 0%).
        let l = labels("occurs(JobBooked).within(7d)", &ev[..2], 0);
        assert_eq!(l[0], None);
        let l_unless = labels(
            "occurs(JobBooked).within(7d).unless(Declined)",
            &[e("Inbound", 0), e("Declined", H)],
            D,
        );
        assert_eq!(l_unless[0], None);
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
