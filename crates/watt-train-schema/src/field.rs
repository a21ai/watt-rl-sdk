//! One field table per training mode drives JSON, strict parsing, CLI args and validation.

use std::fmt::Write as _;

use crate::json::{push_esc, push_str, Value};
use crate::types::ContinuousHeadSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Emit {
    Plain,
    Skip,
    SkipZero,
    Loops,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arity {
    Flag,
    Value,
    OptionalValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldSpec {
    pub key: &'static str,
    pub cli: Option<&'static str>,
    pub emit: Emit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliArg {
    Skip,
    Flag,
    Value(String),
}

pub trait FieldValue: Sized {
    const ARITY: Arity = Arity::Value;
    fn is_set(&self) -> bool;
    fn is_zero(&self) -> bool {
        false
    }
    fn write(&self, emit: Emit, out: &mut String);
    fn parse(v: &Value) -> Result<Self, String>;
    fn parse_cli(s: Option<&str>) -> Result<Self, String>;
    fn absent() -> Option<Self> {
        None
    }
    fn omit(&self) -> bool {
        false
    }
    fn cli(&self, emit: Emit) -> CliArg;
}

pub fn present<T: FieldValue>(v: &T, emit: Emit) -> bool {
    match emit {
        Emit::Plain => true,
        Emit::Skip | Emit::Loops => v.is_set(),
        Emit::SkipZero => v.is_set() && !v.is_zero(),
    }
}

pub fn cli_of<T: FieldValue>(v: &T, emit: Emit) -> CliArg {
    if emit != Emit::Plain && !present(v, emit) {
        CliArg::Skip
    } else {
        v.cli(emit)
    }
}

fn need_value(s: Option<&str>) -> Result<&str, String> {
    s.ok_or_else(|| "flag needs a value".to_string())
}

fn write_array<T>(items: &[T], out: &mut String, f: impl Fn(&T, &mut String)) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        f(item, out);
    }
    out.push(']');
}

macro_rules! impl_int {
    ($($t:ty),*) => {$(
        impl FieldValue for $t {
            fn is_set(&self) -> bool { true }
            fn is_zero(&self) -> bool { *self == 0 }
            fn write(&self, emit: Emit, out: &mut String) {
                let v = if emit == Emit::Loops { (*self).clamp(1, 4) } else { *self };
                let _ = write!(out, "{v}");
            }
            fn parse(v: &Value) -> Result<Self, String> {
                match v {
                    Value::Num(n) => n.parse::<$t>().map_err(|_| format!("expected {} integer, got {n}", stringify!($t))),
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

macro_rules! impl_float {
    ($($t:ty => $null_nan:expr),* $(,)?) => {$(
        impl FieldValue for $t {
            fn is_set(&self) -> bool { self.is_finite() }
            fn is_zero(&self) -> bool { *self == 0.0 }
            fn write(&self, _: Emit, out: &mut String) {
                if self.is_finite() { let _ = write!(out, "{self}"); } else { out.push_str("null"); }
            }
            fn parse(v: &Value) -> Result<Self, String> {
                match v {
                    Value::Num(n) => n
                        .parse::<Self>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| format!("expected finite number, got {n}")),
                    Value::Null if $null_nan => Ok(Self::NAN),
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
                if self.is_finite() { CliArg::Value(self.to_string()) } else { CliArg::Skip }
            }
        }
    )*};
}

impl_float!(f32 => false, f64 => true);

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
        write_array(self, out, |s, o| push_str(o, s));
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
        write_array(self, out, |&v, o| {
            let _ = write!(o, "{}", if v.is_finite() { v } else { 1.0 });
        });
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
        let s: Vec<String> = self
            .iter()
            .map(|&v| if v.is_finite() { v } else { 1.0 }.to_string())
            .collect();
        CliArg::Value(s.join(","))
    }
}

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
        write_array(self, out, |v, o| v.write(emit, o));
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
            CliArg::Skip
        } else {
            CliArg::Value(
                self.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            )
        }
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
        self.as_ref().map_or(CliArg::Skip, |v| v.cli(emit))
    }
}

macro_rules! field_table {
    (
        $ty:ident, $ctx:literal, backbones $backbones:expr, aliases [$($alias:literal => $canon:literal),* $(,)?] {
            $($field:ident : $emit:ident, $cli:expr;)*
        }
    ) => {
        impl $ty {
            pub const FIELDS: &'static [$crate::field::FieldSpec] = &[$(
                $crate::field::FieldSpec {
                    key: stringify!($field),
                    cli: $cli,
                    emit: $crate::field::Emit::$emit,
                }
            ),*];
            pub const BACKBONES: &'static [$crate::Backbone] = $backbones;

            #[must_use]
            pub fn empty() -> Self {
                Self { $($field: Default::default()),* }
            }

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

            #[must_use]
            pub fn to_json(&self) -> String {
                let mut out = String::with_capacity(256);
                self.write_json(&mut out);
                out
            }

            pub fn from_json_value(v: &$crate::json::Value) -> Result<Self, $crate::SchemaError> {
                let $crate::json::Value::Obj(fields) = v else {
                    return Err($crate::SchemaError::new($ctx, "", format!("expected object, got {}", v.kind())));
                };
                let mut out = Self::empty();
                for (key, val) in fields {
                    match match key.as_str() { $($alias => $canon,)* k => k } {
                        $(stringify!($field) => {
                            out.$field = $crate::field::FieldValue::parse(val)
                                .map_err(|m| $crate::SchemaError::new($ctx, stringify!($field), m))?;
                        })*
                        _ => return Err($crate::SchemaError::unknown($ctx, key)),
                    }
                }
                Ok(out)
            }

            pub fn from_json(text: &str) -> Result<Self, $crate::SchemaError> {
                let v = $crate::json::parse(text).map_err(|e| $crate::SchemaError::new($ctx, "", e.to_string()))?;
                Self::from_json_value(&v)
            }

            pub fn push_cli_args(&self, args: &mut Vec<String>) {
                let Self { $($field),* } = self;
                $(
                    if let Some::<&str>(flag) = $cli {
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

            pub fn apply_cli_flag(&mut self, flag: &str, next: Option<&str>) -> Result<usize, $crate::SchemaError> {
                $(
                    if $cli == Some(flag) {
                        let (value, used) = $crate::field::cli_value::<_>(&self.$field, next);
                        self.$field = $crate::field::FieldValue::parse_cli(value)
                            .map_err(|m| $crate::SchemaError::new($ctx, stringify!($field), m))?;
                        return Ok(used);
                    }
                )*
                Ok(0)
            }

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

            pub fn drop_unread(&mut self, arch: Option<&str>) {
                let Self { $($field),* } = self;
                $(
                    if !$crate::backbone_reads_in(Self::BACKBONES, arch, stringify!($field)) {
                        *$field = Default::default();
                    }
                )*
            }
        }
    };
}

pub(crate) use field_table;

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

pub trait WireObject: Sized {
    fn write_json(&self, out: &mut String);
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
        write_array(self, out, WireObject::write_json);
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
            pub const KEYS: &'static [&'static str] = &[$(stringify!($field)),*];
            pub const WIRE: &'static str = $ctx;

            #[must_use]
            pub fn to_json(&self) -> String {
                let mut out = String::with_capacity(256);
                $crate::field::WireObject::write_json(self, &mut out);
                out
            }

            pub fn from_json(text: &str) -> Result<Self, $crate::SchemaError> {
                let v = $crate::json::parse(text).map_err(|e| $crate::SchemaError::new($ctx, "", e.to_string()))?;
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
                        $(stringify!($field) => {
                            $field = Some(<$ty as $crate::field::FieldValue>::parse(val)
                                .map_err(|m| $crate::SchemaError::new($ctx, stringify!($field), m))?);
                        })*
                        _ => return Err($crate::SchemaError::unknown($ctx, key)),
                    }
                }
                Ok(Self {
                    $($field: match $field {
                        Some(v) => v,
                        None => <$ty as $crate::field::FieldValue>::absent()
                            .ok_or_else(|| $crate::SchemaError::new($ctx, stringify!($field), "missing"))?,
                    },)*
                })
            }
        }

        impl $crate::field::FieldValue for $name {
            fn is_set(&self) -> bool { true }
            fn write(&self, _: $crate::field::Emit, out: &mut String) {
                $crate::field::WireObject::write_json(self, out);
            }
            fn parse(v: &$crate::json::Value) -> Result<Self, String> {
                <Self as $crate::field::WireObject>::from_json_value(v).map_err(|e| e.to_string())
            }
            fn parse_cli(_: Option<&str>) -> Result<Self, String> { Err("not a CLI value".to_string()) }
            fn cli(&self, _: $crate::field::Emit) -> $crate::field::CliArg { $crate::field::CliArg::Skip }
        }
    };
}

pub(crate) use wire_object;

macro_rules! wire_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident $( (default $def:ident) )? { $( $(#[$vmeta:meta])* $variant:ident = $s:literal, )* }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name { $( $(#[$vmeta])* $variant, )* }

        impl $name {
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
            fn default() -> Self { Self::$def }
        } )?

        impl $crate::field::FieldValue for $name {
            $(
                fn absent() -> Option<Self> { Some(Self::$def) }
                fn omit(&self) -> bool { *self == Self::$def }
            )?
            fn is_set(&self) -> bool { true }
            fn write(&self, _: $crate::field::Emit, out: &mut String) {
                out.push('"');
                out.push_str(self.as_str());
                out.push('"');
            }
            fn parse(v: &$crate::json::Value) -> Result<Self, String> {
                match v {
                    $crate::json::Value::Str(s) => Self::parse(s).ok_or_else(|| {
                        format!(
                            "unknown value `{s}` (expected one of: {})",
                            Self::ALL.iter().map(|v| v.as_str()).collect::<Vec<_>>().join(", ")
                        )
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
