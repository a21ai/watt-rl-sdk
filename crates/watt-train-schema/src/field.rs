//! One field table per training mode drives JSON, strict parsing, CLI args and validation.

use std::fmt::Write as _;

use crate::json::{push_esc, push_str, Value};
use crate::types::ContinuousHeadSpec;

/// How a field is written to JSON and to the `watt-train` command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Emit {
    /// Always written (required fields).
    Plain,
    /// Omitted when unset (`None`, `false`, empty, non-finite).
    Skip,
    /// Like [`Emit::Skip`], and also omitted when zero (`0` means "off").
    SkipZero,
    /// Like [`Emit::Skip`]; the value is clamped to `1..=4` (looped depth).
    Loops,
}

/// Whether `watt-train` implements a field today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// Implemented by `watt-train`.
    Trainer,
    /// Declared in the schema but `watt-train` has no flag yet. Setting it fails
    /// [`crate::TrainJobSpec::validate`] instead of being dropped silently.
    NotYet,
}

/// How a CLI flag takes its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arity {
    /// Presence flag (`--anneal-lr`).
    Flag,
    /// Flag followed by one value (`--hidden 128`).
    Value,
    /// Presence flag with an optional value (`--continuous-head [csv]`).
    OptionalValue,
}

/// One row of a mode's field table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldSpec {
    /// JSON key (snake case).
    pub key: &'static str,
    /// `watt-train` flag, or `None` when the field is not passed as a flag.
    pub cli: Option<&'static str>,
    pub emit: Emit,
    pub support: Support,
}

/// A CLI rendering of one field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliArg {
    Skip,
    Flag,
    Value(String),
}

/// A value type that can appear in a field table.
pub trait FieldValue: Sized {
    /// How the value is taken from the command line.
    const ARITY: Arity = Arity::Value;
    /// `true` when the value carries information (not `None`, `false`, empty or non-finite).
    fn is_set(&self) -> bool;
    /// `true` when the value is numerically zero.
    fn is_zero(&self) -> bool {
        false
    }
    /// The value as a whole number, for an integer field that is set (`None` otherwise).
    fn count(&self) -> Option<i128> {
        None
    }
    /// The value as text, for a string field that is set (`None` otherwise).
    fn text(&self) -> Option<&str> {
        None
    }
    /// Append the JSON value. Only called for values that are written.
    fn write(&self, emit: Emit, out: &mut String);
    /// Parse a JSON value.
    ///
    /// # Errors
    /// Returns a message when the JSON type or range is wrong.
    fn parse(v: &Value) -> Result<Self, String>;
    /// Parse a CLI value (`None` for a bare presence flag).
    ///
    /// # Errors
    /// Returns a message when the text does not parse.
    fn parse_cli(s: Option<&str>) -> Result<Self, String>;
    /// Value used when a wire object omits the key (`None` = the key is required).
    fn absent() -> Option<Self> {
        None
    }
    /// `true` when a wire object leaves the key out (`None`, empty list).
    fn omit(&self) -> bool {
        false
    }
    /// Render for the command line.
    fn cli(&self, emit: Emit) -> CliArg;
}

/// `true` when a field with this policy is written.
pub fn present<T: FieldValue>(v: &T, emit: Emit) -> bool {
    match emit {
        Emit::Plain => true,
        Emit::Skip | Emit::Loops => v.is_set(),
        Emit::SkipZero => v.is_set() && !v.is_zero(),
    }
}

/// CLI rendering honoring the field's policy.
pub fn cli_of<T: FieldValue>(v: &T, emit: Emit) -> CliArg {
    if emit != Emit::Plain && !present(v, emit) {
        return CliArg::Skip;
    }
    v.cli(emit)
}

fn need_value(s: Option<&str>) -> Result<&str, String> {
    s.ok_or_else(|| "flag needs a value".to_string())
}

macro_rules! impl_int {
    ($($t:ty),*) => {$(
        impl FieldValue for $t {
            fn is_set(&self) -> bool {
                true
            }
            fn is_zero(&self) -> bool {
                *self == 0
            }
            fn count(&self) -> Option<i128> {
                Some(i128::from(*self))
            }
            fn write(&self, emit: Emit, out: &mut String) {
                let v = if emit == Emit::Loops { (*self).clamp(1, 4) } else { *self };
                let _ = write!(out, "{v}");
            }
            fn parse(v: &Value) -> Result<Self, String> {
                match v {
                    Value::Num(n) => n
                        .parse::<$t>()
                        .map_err(|_| format!("expected {} integer, got {n}", stringify!($t))),
                    other => Err(format!("expected integer, got {}", other.kind())),
                }
            }
            fn parse_cli(s: Option<&str>) -> Result<Self, String> {
                let s = need_value(s)?;
                s.parse::<$t>().map_err(|_| format!("expected integer, got {s}"))
            }
            fn cli(&self, emit: Emit) -> CliArg {
                let v = if emit == Emit::Loops { (*self).clamp(1, 4) } else { *self };
                CliArg::Value(v.to_string())
            }
        }
    )*};
}

impl_int!(u8, u16, u32, u64, i64);

impl FieldValue for f32 {
    fn is_set(&self) -> bool {
        self.is_finite()
    }
    fn is_zero(&self) -> bool {
        *self == 0.0
    }
    fn write(&self, _: Emit, out: &mut String) {
        if self.is_finite() {
            let _ = write!(out, "{self}");
        } else {
            out.push_str("null");
        }
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Num(n) => n
                .parse::<Self>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("expected finite number, got {n}")),
            other => Err(format!("expected number, got {}", other.kind())),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        let s = need_value(s)?;
        s.parse::<Self>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("expected finite number, got {s}"))
    }
    fn cli(&self, _: Emit) -> CliArg {
        if self.is_finite() {
            CliArg::Value(self.to_string())
        } else {
            CliArg::Skip
        }
    }
}

impl FieldValue for f64 {
    fn is_set(&self) -> bool {
        self.is_finite()
    }
    fn is_zero(&self) -> bool {
        *self == 0.0
    }
    fn write(&self, _: Emit, out: &mut String) {
        if self.is_finite() {
            let _ = write!(out, "{self}");
        } else {
            out.push_str("null");
        }
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Num(n) => n
                .parse::<Self>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("expected finite number, got {n}")),
            // `write` emits a non-finite number as `null` (JSON has no NaN): read it back as
            // NaN, so documents round-trip and a head with no score stays "no finite score".
            Value::Null => Ok(Self::NAN),
            other => Err(format!("expected number, got {}", other.kind())),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        let s = need_value(s)?;
        s.parse::<Self>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("expected finite number, got {s}"))
    }
    fn cli(&self, _: Emit) -> CliArg {
        if self.is_finite() {
            CliArg::Value(self.to_string())
        } else {
            CliArg::Skip
        }
    }
}

impl FieldValue for bool {
    const ARITY: Arity = Arity::Flag;
    fn absent() -> Option<Self> {
        Some(false)
    }
    fn is_set(&self) -> bool {
        *self
    }
    fn write(&self, _: Emit, out: &mut String) {
        out.push_str(if *self { "true" } else { "false" });
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Bool(b) => Ok(*b),
            other => Err(format!("expected bool, got {}", other.kind())),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        match s {
            None | Some("true" | "1") => Ok(true),
            Some("false" | "0") => Ok(false),
            Some(other) => Err(format!("expected bool, got {other}")),
        }
    }
    fn cli(&self, _: Emit) -> CliArg {
        if *self {
            CliArg::Flag
        } else {
            CliArg::Skip
        }
    }
}

/// Join a JSON array of strings/numbers into CSV (`watt-mc` accepts both shapes).
fn csv_of(items: &[Value]) -> Result<String, String> {
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match item {
            Value::Str(s) => out.push_str(s.trim()),
            Value::Num(n) => out.push_str(n),
            other => {
                return Err(format!(
                    "array items must be strings or numbers, got {}",
                    other.kind()
                ))
            }
        }
    }
    Ok(out)
}

impl FieldValue for String {
    fn is_set(&self) -> bool {
        !self.trim().is_empty()
    }
    fn text(&self) -> Option<&str> {
        Some(self)
    }
    fn write(&self, _: Emit, out: &mut String) {
        push_str(out, self);
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Str(s) => Ok(s.clone()),
            Value::Num(n) => Ok(n.clone()),
            Value::Arr(items) => csv_of(items),
            other => Err(format!("expected string, got {}", other.kind())),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        Ok(need_value(s)?.to_string())
    }
    fn cli(&self, _: Emit) -> CliArg {
        let t = self.trim();
        if t.is_empty() {
            CliArg::Skip
        } else {
            CliArg::Value(t.to_string())
        }
    }
}

impl FieldValue for Vec<String> {
    fn absent() -> Option<Self> {
        Some(Self::new())
    }
    fn omit(&self) -> bool {
        self.is_empty()
    }
    fn is_set(&self) -> bool {
        !self.is_empty()
    }
    fn write(&self, _: Emit, out: &mut String) {
        out.push('[');
        for (i, s) in self.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_str(out, s);
        }
        out.push(']');
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Arr(items) => items
                .iter()
                .map(|i| match i {
                    Value::Str(s) => Ok(s.clone()),
                    other => Err(format!("expected string items, got {}", other.kind())),
                })
                .collect(),
            other => Err(format!("expected array, got {}", other.kind())),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        Ok(need_value(s)?.split(',').map(str::to_string).collect())
    }
    fn cli(&self, _: Emit) -> CliArg {
        if self.is_empty() {
            CliArg::Skip
        } else {
            CliArg::Value(self.join(","))
        }
    }
}

impl FieldValue for Vec<f32> {
    fn is_set(&self) -> bool {
        !self.is_empty()
    }
    fn write(&self, _: Emit, out: &mut String) {
        out.push('[');
        for (i, &v) in self.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}", if v.is_finite() { v } else { 1.0 });
        }
        out.push(']');
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Arr(items) => items.iter().map(f32::parse).collect(),
            Value::Num(_) => Ok(vec![f32::parse(v)?]),
            Value::Str(s) => Self::parse_cli(Some(s)),
            other => Err(format!("expected number array, got {}", other.kind())),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        need_value(s)?
            .split(',')
            .map(|p| f32::parse_cli(Some(p.trim())))
            .collect()
    }
    fn cli(&self, _: Emit) -> CliArg {
        if self.is_empty() {
            return CliArg::Skip;
        }
        let mut s = String::new();
        for (i, &v) in self.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{}", if v.is_finite() { v } else { 1.0 });
        }
        CliArg::Value(s)
    }
}

/// A list of finite numbers; optional on the wire (absent = empty, empty is omitted).
impl FieldValue for Vec<f64> {
    fn absent() -> Option<Self> {
        Some(Self::new())
    }
    fn omit(&self) -> bool {
        self.is_empty()
    }
    fn is_set(&self) -> bool {
        !self.is_empty()
    }
    fn write(&self, emit: Emit, out: &mut String) {
        out.push('[');
        for (i, v) in self.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            v.write(emit, out);
        }
        out.push(']');
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Arr(items) => items.iter().map(f64::parse).collect(),
            other => Err(format!("expected number array, got {}", other.kind())),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        need_value(s)?
            .split(',')
            .map(|p| f64::parse_cli(Some(p.trim())))
            .collect()
    }
    fn cli(&self, _: Emit) -> CliArg {
        if self.is_empty() {
            return CliArg::Skip;
        }
        let parts: Vec<String> = self.iter().map(ToString::to_string).collect();
        CliArg::Value(parts.join(","))
    }
}

impl FieldValue for ContinuousHeadSpec {
    const ARITY: Arity = Arity::OptionalValue;
    fn is_set(&self) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Csv(s) => !s.trim().is_empty(),
        }
    }
    fn write(&self, _: Emit, out: &mut String) {
        match self {
            Self::None => out.push_str("false"),
            Self::All => out.push_str("true"),
            Self::Csv(csv) => {
                out.push('"');
                push_esc(out, csv);
                out.push('"');
            }
        }
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Null | Value::Bool(false) => Ok(Self::None),
            Value::Bool(true) => Ok(Self::All),
            Value::Str(s) if s.trim().is_empty() => Ok(Self::None),
            Value::Str(s) if s.trim() == "all" => Ok(Self::All),
            Value::Str(s) => Ok(Self::Csv(s.trim().to_string())),
            Value::Arr(items) if items.is_empty() => Ok(Self::None),
            Value::Arr(items) => Ok(Self::Csv(csv_of(items)?)),
            other => Err(format!(
                "expected bool, string or array, got {}",
                other.kind()
            )),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        Ok(match s {
            None | Some("all") => Self::All,
            Some(csv) => Self::Csv(csv.to_string()),
        })
    }
    fn cli(&self, _: Emit) -> CliArg {
        match self {
            Self::None => CliArg::Skip,
            Self::All => CliArg::Value("all".to_string()),
            Self::Csv(csv) => CliArg::Value(csv.trim().to_string()),
        }
    }
}

impl<T: FieldValue> FieldValue for Option<T> {
    const ARITY: Arity = T::ARITY;
    fn absent() -> Option<Self> {
        Some(None)
    }
    fn omit(&self) -> bool {
        self.is_none()
    }
    fn is_set(&self) -> bool {
        self.as_ref().is_some_and(T::is_set)
    }
    fn is_zero(&self) -> bool {
        self.as_ref().is_some_and(T::is_zero)
    }
    fn count(&self) -> Option<i128> {
        self.as_ref().and_then(T::count)
    }
    fn text(&self) -> Option<&str> {
        self.as_ref().and_then(T::text)
    }
    fn write(&self, emit: Emit, out: &mut String) {
        match self {
            Some(v) => v.write(emit, out),
            None => out.push_str("null"),
        }
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Null => Ok(None),
            other => T::parse(other).map(Some),
        }
    }
    fn parse_cli(s: Option<&str>) -> Result<Self, String> {
        T::parse_cli(s).map(Some)
    }
    fn cli(&self, emit: Emit) -> CliArg {
        match self {
            Some(v) => v.cli(emit),
            None => CliArg::Skip,
        }
    }
}

/// Generate the field table and its JSON/parse/CLI/validation impls for one config struct.
///
/// Every struct field must appear exactly once: the generated code destructures `Self`
/// without `..`, so adding a struct field without a table row fails to compile.
macro_rules! field_table {
    (
        $ty:ident, $ctx:literal, backbones $backbones:expr, aliases [$($alias:literal => $canon:literal),* $(,)?] {
            $($field:ident : $emit:ident, $cli:expr, $sup:ident;)*
        }
    ) => {
        impl $ty {
            /// The canonical field table for this mode.
            pub const FIELDS: &'static [$crate::field::FieldSpec] = &[$(
                $crate::field::FieldSpec {
                    key: stringify!($field),
                    cli: $cli,
                    emit: $crate::field::Emit::$emit,
                    support: $crate::field::Support::$sup,
                }
            ),*];

            /// This mode's backbones and the arch-specific fields each reads.
            pub const BACKBONES: &'static [$crate::Backbone] = $backbones;

            /// JSON context name used in errors (`"wt02"`, `"ppo_cabi"`, ...).
            pub const CONTEXT: &'static str = $ctx;

            /// A config with every field unset: `watt-train` defaults everywhere. Strict
            /// parsing starts from this, so absent JSON keys stay absent.
            #[must_use]
            pub fn empty() -> Self {
                Self { $($field: Default::default()),* }
            }

            /// Append this config as a JSON object.
            pub fn write_json(&self, out: &mut String) {
                let Self { $($field),* } = self;
                let mut first = true;
                out.push('{');
                $(
                    if $crate::field::present($field, $crate::field::Emit::$emit) {
                        $crate::json::push_key(out, stringify!($field), &mut first);
                        $crate::field::FieldValue::write($field, $crate::field::Emit::$emit, out);
                    }
                )*
                out.push('}');
            }

            /// Serialize as a JSON object.
            #[must_use]
            pub fn to_json(&self) -> String {
                let mut out = String::with_capacity(256);
                self.write_json(&mut out);
                out
            }

            /// Strict parse from a JSON object. Absent keys keep [`Self::empty`] values
            /// (`None` = `watt-train` default). Unknown keys are an error.
            ///
            /// # Errors
            /// [`$crate::SchemaError`] on a wrong type or an unknown key.
            pub fn from_json_value(v: &$crate::json::Value) -> Result<Self, $crate::SchemaError> {
                let $crate::json::Value::Obj(fields) = v else {
                    return Err($crate::SchemaError::new($ctx, "", format!("expected object, got {}", v.kind())));
                };
                let mut out = Self::empty();
                for (key, val) in fields {
                    let canon: &str = match key.as_str() {
                        $($alias => $canon,)*
                        k => k,
                    };
                    match canon {
                        $(
                            stringify!($field) => {
                                out.$field = $crate::field::FieldValue::parse(val)
                                    .map_err(|m| $crate::SchemaError::new($ctx, stringify!($field), m))?;
                            }
                        )*
                        _ => return Err($crate::SchemaError::unknown($ctx, key)),
                    }
                }
                Ok(out)
            }

            /// Strict parse from JSON text.
            ///
            /// # Errors
            /// [`$crate::SchemaError`] on syntax errors, wrong types or unknown keys.
            pub fn from_json(text: &str) -> Result<Self, $crate::SchemaError> {
                let v = $crate::json::parse(text).map_err(|e| $crate::SchemaError::new($ctx, "", e.to_string()))?;
                Self::from_json_value(&v)
            }

            /// Append the `watt-train` flags for every set field the trainer supports.
            /// Fields without a flag (`extra_args`, ...) are left to the caller.
            pub fn push_cli_args(&self, args: &mut Vec<String>) {
                let Self { $($field),* } = self;
                $(
                    let row_flag: Option<&'static str> = $cli;
                    if let (Some(flag), $crate::field::Support::Trainer) = (row_flag, $crate::field::Support::$sup) {
                        match $crate::field::cli_of($field, $crate::field::Emit::$emit) {
                            $crate::field::CliArg::Skip => {}
                            $crate::field::CliArg::Flag => args.push(flag.to_string()),
                            $crate::field::CliArg::Value(v) => {
                                args.push(flag.to_string());
                                args.push(v);
                            }
                        }
                    }
                )*
            }

            /// Apply one `watt-train` CLI flag (the reverse of [`Self::push_cli_args`]).
            /// Returns how many tokens were consumed, or `Ok(0)` for an unknown flag.
            ///
            /// # Errors
            /// [`$crate::SchemaError`] when the flag's value does not parse.
            pub fn apply_cli_flag(&mut self, flag: &str, next: Option<&str>) -> Result<usize, $crate::SchemaError> {
                $(
                    let row_flag: Option<&'static str> = $cli;
                    if row_flag == Some(flag) {
                        let (value, used) = $crate::field::cli_value::<_>(&self.$field, next);
                        self.$field = $crate::field::FieldValue::parse_cli(value)
                            .map_err(|m| $crate::SchemaError::new($ctx, stringify!($field), m))?;
                        return Ok(used);
                    }
                )*
                Ok(0)
            }

            /// Keys that are set but not yet implemented by `watt-train`.
            #[must_use]
            pub fn not_yet_supported(&self) -> Vec<&'static str> {
                let Self { $($field),* } = self;
                let mut out = Vec::new();
                $(
                    if $crate::field::Support::$sup == $crate::field::Support::NotYet
                        && $crate::field::FieldValue::is_set($field)
                    {
                        out.push(stringify!($field));
                    }
                )*
                out
            }

            /// Set keys that backbone `arch` does not read ([`Self::BACKBONES`]).
            #[must_use]
            pub fn unread(&self, arch: Option<&str>) -> Vec<&'static str> {
                let Self { $($field),* } = self;
                let mut out = Vec::new();
                $(
                    if !$crate::backbone_reads_in(Self::BACKBONES, arch, stringify!($field))
                        && $crate::field::FieldValue::is_set($field)
                    {
                        out.push(stringify!($field));
                    }
                )*
                out
            }

            /// Reset every field backbone `arch` does not read to its unset value, so it is
            /// never rendered ([`Self::BACKBONES`]).
            pub fn drop_unread(&mut self, arch: Option<&str>) {
                let Self { $($field),* } = self;
                $(
                    if !$crate::backbone_reads_in(Self::BACKBONES, arch, stringify!($field)) {
                        *$field = Default::default();
                    }
                )*
            }

            /// The first [`$crate::REQUIRES`] rule this config breaks: its key is set and its
            /// need is not met.
            #[must_use]
            pub fn unmet(&self) -> Option<&'static $crate::Requires> {
                $crate::Requires::first_broken(self)
            }
        }

        impl $crate::Fields for $ty {
            fn is_set(&self, key: &str) -> bool {
                let Self { $($field),* } = self;
                match key {
                    $(stringify!($field) => $crate::field::FieldValue::is_set($field),)*
                    _ => false,
                }
            }

            fn count(&self, key: &str) -> Option<i128> {
                let Self { $($field),* } = self;
                match key {
                    $(stringify!($field) => $crate::field::FieldValue::count($field),)*
                    _ => None,
                }
            }

            fn text(&self, key: &str) -> Option<&str> {
                let Self { $($field),* } = self;
                match key {
                    $(stringify!($field) => $crate::field::FieldValue::text($field),)*
                    _ => None,
                }
            }

            fn set_cli(&mut self, key: &str, value: Option<&str>) -> bool {
                let Self { $($field),* } = self;
                match key {
                    $(stringify!($field) => match $crate::field::FieldValue::parse_cli(value) {
                        Ok(v) => {
                            *$field = v;
                            true
                        }
                        Err(_) => false,
                    },)*
                    _ => false,
                }
            }

            fn reset(&mut self, key: &str) {
                let Self { $($field),* } = self;
                match key {
                    $(stringify!($field) => *$field = Default::default(),)*
                    _ => {}
                }
            }
        }
    };
}

pub(crate) use field_table;

/// Pick the CLI value token for a field of type `T` and how many tokens it consumes.
pub fn cli_value<'a, T: FieldValue>(_: &T, next: Option<&'a str>) -> (Option<&'a str>, usize) {
    match T::ARITY {
        Arity::Flag => (None, 1),
        Arity::Value => (next, if next.is_some() { 2 } else { 1 }),
        Arity::OptionalValue => match next {
            Some(v) if !v.starts_with('-') => (Some(v), 2),
            _ => (None, 1),
        },
    }
}

/// A strict wire object generated by [`wire_object!`].
pub trait WireObject: Sized {
    /// Append as a JSON object.
    fn write_json(&self, out: &mut String);
    /// Strict parse from a JSON object.
    ///
    /// # Errors
    /// [`crate::SchemaError`] on wrong types, unknown or missing keys.
    fn from_json_value(v: &Value) -> Result<Self, crate::SchemaError>;
}

impl<T: WireObject> FieldValue for Vec<T> {
    fn absent() -> Option<Self> {
        Some(Self::new())
    }
    fn omit(&self) -> bool {
        self.is_empty()
    }
    fn is_set(&self) -> bool {
        !self.is_empty()
    }
    fn write(&self, _: Emit, out: &mut String) {
        out.push('[');
        for (i, v) in self.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            v.write_json(out);
        }
        out.push(']');
    }
    fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::Arr(items) => items
                .iter()
                .map(|i| T::from_json_value(i).map_err(|e| e.to_string()))
                .collect(),
            other => Err(format!("expected array, got {}", other.kind())),
        }
    }
    fn parse_cli(_: Option<&str>) -> Result<Self, String> {
        Err("not a CLI value".to_string())
    }
    fn cli(&self, _: Emit) -> CliArg {
        CliArg::Skip
    }
}

/// Define a strict wire object: the struct, its JSON writer (unset optionals and empty lists
/// omitted) and a parser that rejects unknown keys and requires every non-optional field.
macro_rules! wire_object {
    (
        $(#[$meta:meta])*
        pub struct $name:ident ($ctx:literal) {
            $( $(#[$fmeta:meta])* $field:ident : $ty:ty, )*
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name {
            $( $(#[$fmeta])* pub $field: $ty, )*
        }

        impl $name {
            /// The wire keys this build reads and writes, in declaration order (generated from
            /// the struct, so it never drifts): a reader rejects any other key.
            pub const KEYS: &'static [&'static str] = &[$(stringify!($field)),*];

            /// The wire path a reader's errors name this object by (`eval.rolling_origin`):
            /// the key of its [`KEYS`](Self::KEYS) in `control::wire_fields_json`.
            pub const WIRE: &'static str = $ctx;

            /// Serialize as JSON.
            #[must_use]
            pub fn to_json(&self) -> String {
                let mut out = String::with_capacity(256);
                $crate::field::WireObject::write_json(self, &mut out);
                out
            }

            /// Strict parse from JSON text.
            ///
            /// # Errors
            /// [`$crate::SchemaError`] on syntax errors, wrong types, unknown or missing keys.
            pub fn from_json(text: &str) -> Result<Self, $crate::SchemaError> {
                let v = $crate::json::parse(text)
                    .map_err(|e| $crate::SchemaError::new($ctx, "", e.to_string()))?;
                <Self as $crate::field::WireObject>::from_json_value(&v)
            }
        }

        impl $crate::field::WireObject for $name {
            fn write_json(&self, out: &mut String) {
                let mut first = true;
                out.push('{');
                $(
                    if !$crate::field::FieldValue::omit(&self.$field) {
                        $crate::json::push_key(out, stringify!($field), &mut first);
                        $crate::field::FieldValue::write(&self.$field, $crate::field::Emit::Plain, out);
                    }
                )*
                out.push('}');
            }

            fn from_json_value(v: &$crate::json::Value) -> Result<Self, $crate::SchemaError> {
                let $crate::json::Value::Obj(fields) = v else {
                    return Err($crate::SchemaError::new($ctx, "", format!("expected object, got {}", v.kind())));
                };
                $( let mut $field: Option<$ty> = None; )*
                for (key, val) in fields {
                    match key.as_str() {
                        $(
                            stringify!($field) => {
                                $field = Some(<$ty as $crate::field::FieldValue>::parse(val)
                                    .map_err(|m| $crate::SchemaError::new($ctx, stringify!($field), m))?);
                            }
                        )*
                        _ => return Err($crate::SchemaError::unknown($ctx, key)),
                    }
                }
                Ok(Self {
                    $(
                        $field: match $field {
                            Some(v) => v,
                            None => <$ty as $crate::field::FieldValue>::absent()
                                .ok_or_else(|| $crate::SchemaError::new($ctx, stringify!($field), "missing"))?,
                        },
                    )*
                })
            }
        }

        impl $crate::field::FieldValue for $name {
            fn is_set(&self) -> bool {
                true
            }
            fn write(&self, _: $crate::field::Emit, out: &mut String) {
                $crate::field::WireObject::write_json(self, out);
            }
            fn parse(v: &$crate::json::Value) -> Result<Self, String> {
                <Self as $crate::field::WireObject>::from_json_value(v).map_err(|e| e.to_string())
            }
            fn parse_cli(_: Option<&str>) -> Result<Self, String> {
                Err("not a CLI value".to_string())
            }
            fn cli(&self, _: $crate::field::Emit) -> $crate::field::CliArg {
                $crate::field::CliArg::Skip
            }
        }
    };
}

pub(crate) use wire_object;

/// Define a closed string enum for the wire.
macro_rules! wire_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident $( (default $def:ident) )? { $( $(#[$vmeta:meta])* $variant:ident = $s:literal, )* }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name { $( $(#[$vmeta])* $variant, )* }

        impl $name {
            /// Every variant, in declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$variant),*];

            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $s,)* }
            }

            #[must_use]
            pub fn parse(s: &str) -> Option<Self> {
                match s { $($s => Some(Self::$variant),)* _ => None }
            }
        }

        $( impl Default for $name {
            fn default() -> Self {
                Self::$def
            }
        } )?

        impl $crate::field::FieldValue for $name {
            $(
                /// An omitted key is the default variant, and the default is omitted.
                fn absent() -> Option<Self> {
                    Some(Self::$def)
                }
                fn omit(&self) -> bool {
                    *self == Self::$def
                }
            )?
            fn is_set(&self) -> bool {
                true
            }
            fn write(&self, _: $crate::field::Emit, out: &mut String) {
                out.push('"');
                out.push_str(self.as_str());
                out.push('"');
            }
            fn parse(v: &$crate::json::Value) -> Result<Self, String> {
                match v {
                    $crate::json::Value::Str(s) => Self::parse(s).ok_or_else(|| {
                        format!("unknown value `{s}` (expected one of: {})",
                            Self::ALL.iter().map(|v| v.as_str()).collect::<Vec<_>>().join(", "))
                    }),
                    other => Err(format!("expected string, got {}", other.kind())),
                }
            }
            fn parse_cli(s: Option<&str>) -> Result<Self, String> {
                let s = s.ok_or_else(|| "flag needs a value".to_string())?;
                Self::parse(s).ok_or_else(|| format!("unknown value `{s}`"))
            }
            fn cli(&self, _: $crate::field::Emit) -> $crate::field::CliArg {
                $crate::field::CliArg::Value(self.as_str().to_string())
            }
        }
    };
}

pub(crate) use wire_enum;
