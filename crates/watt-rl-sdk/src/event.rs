//! The one input type: a project's own tape row with `#[derive(watt::Event)]`.
//!
//! The derive maps raw fields 1:1 into a fixed slot (invariant 1: no hand features, and no
//! access to other events while encoding):
//! - numbers (`f32`, `f64`, integers, `bool`, `Option` of those) → `symlog(x)` in one slot;
//! - enums with `#[derive(watt::Category)]` → one-hot over their variants;
//! - `#[watt(text)]` → the precomputed `i8` embedding (the tape's `emb`);
//! - `#[watt(entity)]`, `#[watt(ts)]`, `#[watt(kind)]` → the recurrence unit, the timestamp
//!   and the event kind (a `Category`).
//! - `#[watt(group)]` → the event's parent unit (an integer or string id, or `Option` of one).
//! - `#[watt(target)]` on a number/bool/category field → encoded into its slot and written to
//!   the tape like any field (labels, propensities, rank `chosen`, teachers read it), but never
//!   a model input: `FieldSpec::target_only`, no column in the model input
//!   (`ProjectSpec::input_schema`, docs/INPUT_LAYOUT.md).
//!
//! `encode` writes into a caller slot with 0 allocations; the same code feeds the tape
//! (`Project::sync`) and the runtime (`Mind::observe`).

use watt_train_schema::hash::{fnv1a_64, fnv1a_extend, FNV_OFFSET};
use watt_train_schema::json::{self, Value as Json};
use watt_train_schema::spec::{EventSchema, FieldSpec, FieldType, RowFormat};

/// `sign(x) · ln(1 + |x|)`.
#[inline]
#[must_use]
pub fn symlog(x: f64) -> f32 {
    (x.signum() * x.abs().ln_1p()) as f32
}

/// A closed set of named values (`#[derive(watt::Category)]` on a unit-only enum).
pub trait Category: Copy {
    const VARIANTS: &'static [&'static str];
    /// Position in [`Self::VARIANTS`].
    fn index(self) -> u16;
    /// The variant at position `i` (the derive implements it; `None` by default).
    fn from_index(i: u16) -> Option<Self> {
        let _ = i;
        None
    }
    /// The variant whose name matches `name` ignoring case and non-alphanumerics
    /// (`"ppo-cabi"` is `PpoCabi`), for mapping external strings onto a category.
    fn from_name(name: &str) -> Option<Self> {
        Self::from_index(variant_index(Self::VARIANTS, name)?)
    }
}

/// The position of the variant in `variants` whose name matches `name` ignoring case and
/// non-alphanumerics ([`Category::from_name`]'s rule, for name lists known only at run time).
#[must_use]
pub fn variant_index(variants: &[&str], name: &str) -> Option<u16> {
    fn norm(s: &str) -> impl Iterator<Item = u8> + '_ {
        s.bytes()
            .filter(u8::is_ascii_alphanumeric)
            .map(|b| b.to_ascii_lowercase())
    }
    let i = variants.iter().position(|v| norm(v).eq(norm(name)))?;
    u16::try_from(i).ok()
}

/// A value `occurs(..).where_(field, v)` compares a field with: a [`Category`] variant, or
/// `true`/`false` for a bool field.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a filter value",
    note = "`.where_(field, v)` takes a category variant (`Kind::X`) or `true`/`false`; \
            numbers use `.where_gt(field, n)` / `.where_lt(field, n)`"
)]
pub trait FilterValue: Copy {
    /// The value as the outcome query writes it.
    fn query_text(self) -> &'static str;
}

impl<C: Category> FilterValue for C {
    fn query_text(self) -> &'static str {
        C::VARIANTS[usize::from(self.index())]
    }
}

impl FilterValue for bool {
    fn query_text(self) -> &'static str {
        ["false", "true"][usize::from(self)]
    }
}

/// How one field encodes into the slot.
pub trait EventField {
    const TYPE: FieldType;
    /// Slots used.
    const WIDTH: usize;
    /// Variant names (categories only).
    fn variants() -> &'static [&'static str] {
        &[]
    }
    /// Write `WIDTH` values into `out` (`0` allocations).
    fn write(&self, out: &mut [f32]);
}

macro_rules! number_field {
    ($($t:ty),*) => {$(
        impl EventField for $t {
            const TYPE: FieldType = FieldType::Number;
            const WIDTH: usize = 1;
            #[inline]
            fn write(&self, out: &mut [f32]) {
                out[0] = symlog(*self as f64);
            }
        }
    )*};
}
number_field!(f32, f64, i8, i16, i32, i64, u8, u16, u32, u64, usize, isize);

impl EventField for bool {
    const TYPE: FieldType = FieldType::Bool;
    const WIDTH: usize = 1;
    #[inline]
    fn write(&self, out: &mut [f32]) {
        out[0] = f32::from(u8::from(*self));
    }
}

impl<T: EventField> EventField for Option<T> {
    const TYPE: FieldType = T::TYPE;
    const WIDTH: usize = T::WIDTH;
    fn variants() -> &'static [&'static str] {
        T::variants()
    }
    #[inline]
    fn write(&self, out: &mut [f32]) {
        match self {
            Some(v) => v.write(out),
            None => out[..T::WIDTH].fill(0.0),
        }
    }
}

/// One-hot encoding of a [`Category`] (used by the derive for category fields).
#[inline]
pub fn write_category<C: Category>(c: C, out: &mut [f32]) {
    let w = C::VARIANTS.len();
    out[..w].fill(0.0);
    if let Some(slot) = out.get_mut(usize::from(c.index())) {
        *slot = 1.0;
    }
}

/// A precomputed text embedding: `(scale, q)` with value `q · scale`.
pub trait EventText {
    fn text(&self) -> Option<(f32, &[i8])>;
}

impl EventText for &[i8] {
    fn text(&self) -> Option<(f32, &[i8])> {
        Some((1.0 / 127.0, self))
    }
}
impl EventText for Vec<i8> {
    fn text(&self) -> Option<(f32, &[i8])> {
        Some((1.0 / 127.0, self.as_slice()))
    }
}
impl EventText for (f32, Vec<i8>) {
    fn text(&self) -> Option<(f32, &[i8])> {
        Some((self.0, self.1.as_slice()))
    }
}
impl<T: EventText> EventText for Option<T> {
    fn text(&self) -> Option<(f32, &[i8])> {
        self.as_ref().and_then(EventText::text)
    }
}

/// The recurrence unit of an event.
pub trait EventEntity {
    fn entity_id(&self) -> u64;
}
macro_rules! int_entity {
    ($($t:ty),*) => {$(
        impl EventEntity for $t {
            #[inline]
            fn entity_id(&self) -> u64 {
                *self as u64
            }
        }
    )*};
}
int_entity!(u32, u64, i64, usize);
impl EventEntity for &str {
    fn entity_id(&self) -> u64 {
        fnv1a_64(self.as_bytes())
    }
}
impl EventEntity for String {
    fn entity_id(&self) -> u64 {
        fnv1a_64(self.as_bytes())
    }
}

/// The `#[watt(group)]` id of an event: a parent unit (a channel, a market, a collection) whose
/// members share memory and form candidate sets. `None` = no group.
pub trait EventGroup {
    fn group_id(&self) -> Option<u64>;
}
macro_rules! group_of_entity {
    ($($t:ty),*) => {$(
        impl EventGroup for $t {
            #[inline]
            fn group_id(&self) -> Option<u64> {
                Some(self.entity_id())
            }
        }
    )*};
}
group_of_entity!(u32, u64, i64, usize, &str, String);
impl<T: EventGroup> EventGroup for Option<T> {
    #[inline]
    fn group_id(&self) -> Option<u64> {
        self.as_ref().and_then(EventGroup::group_id)
    }
}

/// A project event (`#[derive(watt::Event)]`).
pub trait Event {
    /// Field descriptors in slot order: `(name, type, width, variants)`.
    const FIELDS: &'static [FieldDesc];
    /// Kind names (the kind field's `Category::VARIANTS`).
    const KINDS: &'static [&'static str];
    /// Feature slot width.
    const OBS_DIM: usize;
    /// The `#[watt(group)]` field's name: a raw row's group key (`RowFormat::group`).
    const GROUP: Option<&'static str> = None;
    /// Embedding width of the `#[watt(text)]` field (`0` = none); set at runtime from data.
    fn entity(&self) -> u64;
    fn ts_ms(&self) -> i64;
    fn kind(&self) -> u16;
    /// This event's slot width: [`Self::OBS_DIM`], or the spec's for a [`DynEvent`].
    fn slot_width(&self) -> usize {
        Self::OBS_DIM
    }
    /// Write the derived slot (`OBS_DIM` values) with 0 allocations.
    fn encode(&self, slot: &mut [f32]);
    fn text(&self) -> Option<(f32, &[i8])>;
    /// The `#[watt(group)]` id (tape flag `HAS_GROUP`).
    fn group(&self) -> Option<u64> {
        None
    }
    /// A project-wide record (tape flag `GLOBAL`).
    fn global(&self) -> bool {
        false
    }
}

/// One field of the derived slot (generated by the derive).
#[derive(Debug, Clone, Copy)]
pub struct FieldDesc {
    pub name: &'static str,
    pub ty: FieldType,
    pub width: usize,
    pub variants: fn() -> &'static [&'static str],
    /// `#[watt(target)]`: written to the tape, never a model input
    /// ([`FieldSpec::target_only`]: no column in [`watt_train_schema::input::InputSchema`]).
    pub target: bool,
}

/// The spec's event schema of `E` (`emb_dim` from the data's embeddings).
#[must_use]
pub fn schema_of<E: Event>(emb_dim: usize) -> EventSchema {
    let mut slot = 0u32;
    let mut fields = Vec::with_capacity(E::FIELDS.len() + 1);
    let mut h = FNV_OFFSET;
    let mut mix = |s: &str| h = fnv1a_extend(fnv1a_extend(h, s.as_bytes()), &[0xff]);
    for k in E::KINDS {
        mix(k);
    }
    for f in E::FIELDS {
        mix(f.name);
        mix(f.ty.as_str());
        for v in (f.variants)() {
            mix(v);
        }
        fields.push(FieldSpec {
            name: f.name.to_string(),
            ty: f.ty,
            slot,
            width: f.width as u32,
            variants: (f.variants)().iter().map(|s| (*s).to_string()).collect(),
            target_only: f.target.then_some(true),
        });
        slot += f.width as u32;
    }
    if emb_dim > 0 {
        fields.push(FieldSpec {
            name: "text".into(),
            ty: FieldType::Text,
            slot: 0,
            width: emb_dim as u32,
            variants: Vec::new(),
            target_only: None,
        });
    }
    EventSchema {
        kinds: E::KINDS.iter().map(|s| (*s).to_string()).collect(),
        fields,
        obs_dim: slot,
        emb_dim: emb_dim as u32,
        emb_model: None,
        schema_hash: format!("{h:016x}"),
    }
}

/// One field value of a [`DynEvent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value<'a> {
    /// A number field: `symlog(x)` in its slot.
    Number(f64),
    /// A bool field: raw `0`/`1`.
    Bool(bool),
    /// A category field: one-hot of the variant with this exact name.
    Category(&'a str),
    /// No value (an `Option` field's `None`): the field's slots stay `0`.
    Missing,
}

/// Encode one value of field `f` into its slots `out` (`f.width` values) the derive's way:
/// numbers `symlog(x)`, bools raw `0`/`1`, categories one-hot over `f.variants`, missing all
/// `0` ([`DynEvent::new`] and `watt-rl tape map`, which rewrites decoded tape values).
///
/// # Errors
/// A value whose type does not match the field, a category name that is not one of its
/// variants, or an `out` narrower than the field.
pub fn write_value(f: &FieldSpec, v: Value<'_>, out: &mut [f32]) -> Result<(), String> {
    out.fill(0.0);
    match (f.ty, v) {
        (_, Value::Missing) => {}
        (FieldType::Number, Value::Number(x)) => x.write(out),
        (FieldType::Bool, Value::Bool(b)) => b.write(out),
        (FieldType::Category, Value::Category(c)) => {
            let i = f
                .variants
                .iter()
                .position(|x| x == c)
                .ok_or_else(|| format!("`{c}` is not a variant of field `{}`", f.name))?;
            *out.get_mut(i)
                .ok_or_else(|| format!("field `{}` is narrower than its variants", f.name))? = 1.0;
        }
        (ty, v) => return Err(format!("field `{}` is {}, got {v:?}", f.name, ty.as_str())),
    }
    Ok(())
}

/// An event whose layout comes from a spec's [`EventSchema`] at run time instead of a derive,
/// for callers that hold a spec but not the project's event type (Mission Control scoring a
/// Watt-RL champion). The encoding is the derive's, field by field: numbers `symlog(x)`, bools
/// raw `0`/`1`, categories one-hot over the spec's variants, missing values `0`; a `text`
/// field's embedding is attached with [`DynEvent::with_text`] (none by default). The slot is
/// encoded once, at [`DynEvent::new`].
///
/// As an [`Event`] it has no static layout (`FIELDS`/`KINDS` empty, `OBS_DIM = usize::MAX`:
/// the `Mind` clamps to the spec's slot), so it is never a `schema_of` source.
#[derive(Debug, Clone, PartialEq)]
pub struct DynEvent {
    /// The recurrence unit ([`EventEntity::entity_id`] of the derive's `#[watt(entity)]`).
    pub entity: u64,
    pub ts_ms: i64,
    /// Position of the event's kind in the schema's `kinds`.
    pub kind: u16,
    /// The `#[watt(group)]` id.
    pub group: Option<u64>,
    /// A project-wide record ([`Event::global`]).
    pub global: bool,
    features: Vec<f32>,
    /// The `text` field's `(scale, i8 embedding)` ([`DynEvent::with_text`]).
    text: Option<(f32, Vec<i8>)>,
}

impl DynEvent {
    /// Encode an event of kind `kind` (a name in `schema.kinds`) with field `values` by name.
    /// Schema fields absent from `values` encode as [`Value::Missing`]; names the schema does
    /// not have are ignored (the spec decides what the model reads).
    ///
    /// # Errors
    /// An unknown kind, a value whose type does not match its field, a category name that is
    /// not one of the field's variants, or a field outside the schema's slot.
    pub fn new(
        schema: &EventSchema,
        entity: u64,
        ts_ms: i64,
        kind: &str,
        values: &[(&str, Value<'_>)],
    ) -> Result<Self, String> {
        let k = schema
            .kinds
            .iter()
            .position(|x| x == kind)
            .and_then(|i| u16::try_from(i).ok())
            .ok_or_else(|| format!("kind `{kind}` is not in the schema"))?;
        let mut features = vec![0.0f32; schema.obs_dim as usize];
        for f in &schema.fields {
            if f.ty == FieldType::Text {
                continue;
            }
            let (lo, hi) = (f.slot as usize, (f.slot + f.width) as usize);
            let out = features
                .get_mut(lo..hi)
                .ok_or_else(|| format!("field `{}` is outside the slot", f.name))?;
            let v = values
                .iter()
                .find(|(n, _)| *n == f.name)
                .map_or(Value::Missing, |(_, v)| *v);
            write_value(f, v, out)?;
        }
        Ok(Self {
            entity,
            ts_ms,
            kind: k,
            group: None,
            global: false,
            features,
            text: None,
        })
    }

    /// Attach the `text` field's embedding (`scale`, `i8` values; the tape's `emb`).
    #[must_use]
    pub fn with_text(mut self, scale: f32, emb: &[i8]) -> Self {
        self.text = Some((scale, emb.to_vec()));
        self
    }

    /// The encoded slot (`schema.obs_dim` values).
    #[must_use]
    pub fn features(&self) -> &[f32] {
        &self.features
    }
}

impl Event for DynEvent {
    const FIELDS: &'static [FieldDesc] = &[];
    const KINDS: &'static [&'static str] = &[];
    // The Mind clamps to the spec's slot width.
    const OBS_DIM: usize = usize::MAX;
    fn entity(&self) -> u64 {
        self.entity
    }
    fn ts_ms(&self) -> i64 {
        self.ts_ms
    }
    fn kind(&self) -> u16 {
        self.kind
    }
    fn slot_width(&self) -> usize {
        self.features.len()
    }
    fn encode(&self, slot: &mut [f32]) {
        let n = self.features.len().min(slot.len());
        slot[..n].copy_from_slice(&self.features[..n]);
        slot[n..].fill(0.0);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        self.text.as_ref().map(|(s, q)| (*s, q.as_slice()))
    }
    fn group(&self) -> Option<u64> {
        self.group
    }
    fn global(&self) -> bool {
        self.global
    }
}

/// One JSONL row encoded by `schema` and `fmt`: `kind`, `ts_ms`, entity key from `fmt.entities`
/// (hashed as `"<key>:<id>"`; none = global), optional group key `fmt.group`, and every schema
/// field by name. Shared by [`crate::mind::Mind::observe_json`] and `watt::rows::parse_row`.
///
/// # Errors
/// Not a JSON object, a missing or unknown `kind`, a missing or non-integer `ts_ms`, several
/// entity keys, a bad id, or a field value of the wrong type or variant.
pub fn parse_row(schema: &EventSchema, fmt: &RowFormat, line: &str) -> Result<DynEvent, String> {
    let Json::Obj(row) = json::parse(line).map_err(|e| e.to_string())? else {
        return Err("not a JSON object".into());
    };
    let get = |k: &str| row.iter().find(|(n, _)| n == k).map(|(_, v)| v);
    let kind = match get("kind") {
        Some(Json::Str(k)) => k.as_str(),
        Some(v) => return Err(format!("`kind` must be a kind name, got {}", v.kind())),
        None => return Err("missing `kind`".into()),
    };
    let ts_ms = match get("ts_ms") {
        Some(Json::Num(n)) => n
            .parse::<i64>()
            .map_err(|_| format!("`ts_ms` must be integer milliseconds, got {n}"))?,
        Some(v) => return Err(format!("`ts_ms` must be a number, got {}", v.kind())),
        None => return Err("missing `ts_ms`".into()),
    };
    let mut entity = None;
    for key in &fmt.entities {
        if let Some(id) = json_id(get(key), key)? {
            if entity.is_some() {
                let keys: Vec<_> = fmt.entities.iter().map(|k| format!("`{k}`")).collect();
                return Err(format!("give one of {}, not several", keys.join(", ")));
            }
            entity = Some(fnv1a_64(format!("{key}:{id}").as_bytes()));
        }
    }
    let mut values: Vec<(&str, Value<'_>)> = Vec::with_capacity(schema.fields.len());
    let mut text = None;
    for f in &schema.fields {
        let Some(v) = get(&f.name) else { continue };
        let bad = || format!("field `{}` is {}, got {}", f.name, f.ty.as_str(), v.kind());
        let value = match (f.ty, v) {
            (_, Json::Null) => continue,
            // Read as f32 like the derive's `f32` field (serde's f64-then-cast).
            (FieldType::Number, Json::Num(n)) => {
                let x: f64 = n.parse().map_err(|_| bad())?;
                Value::Number(f64::from(x as f32))
            }
            (FieldType::Bool, Json::Bool(b)) => Value::Bool(*b),
            (FieldType::Category, Json::Str(s)) => Value::Category(s),
            (FieldType::Text, Json::Arr(q)) => {
                let q: Result<Vec<i8>, _> = q
                    .iter()
                    .map(|x| match x {
                        Json::Num(n) => n.parse::<i8>().map_err(|_| bad()),
                        _ => Err(bad()),
                    })
                    .collect();
                let q = q?;
                if q.len() != f.width as usize {
                    return Err(format!(
                        "field `{}` is {} i8 values wide, got {}",
                        f.name,
                        f.width,
                        q.len()
                    ));
                }
                text = Some(q);
                continue;
            }
            _ => return Err(bad()),
        };
        values.push((&f.name, value));
    }
    let mut ev = DynEvent::new(schema, entity.unwrap_or(0), ts_ms, kind, &values)?;
    ev.global = entity.is_none();
    ev.group = match &fmt.group {
        Some(g) => json_id(get(g), g)?.map(|id| fnv1a_64(id.as_bytes())),
        None => None,
    };
    if let Some(q) = text {
        ev = ev.with_text(1.0 / 127.0, &q);
    }
    Ok(ev)
}

/// A string id (a number is its decimal text), or absent.
fn json_id<'a>(v: Option<&'a Json>, key: &str) -> Result<Option<&'a str>, String> {
    match v {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Str(s)) if !s.is_empty() => Ok(Some(s)),
        Some(Json::Num(n)) => Ok(Some(n)),
        Some(v) => Err(format!(
            "`{key}` must be a non-empty string id, got {}",
            v.kind()
        )),
    }
}

/// Decode up to `limit` records of one `WT02` train/val shard into a JSON array of named
/// events (`watt-rl export`; Mission Control calls this, never on lockbox shards):
/// `{"tenant_id","ts_ms","kind", <field>: value | variant, ...}`.
///
/// # Errors
/// A malformed shard.
pub fn shard_json(shard: &[u8], schema: &EventSchema, limit: usize) -> Result<String, String> {
    use watt_train_schema::outcome::EventAccess;
    let mut r = crate::tape::Wt02ShardReader::new(shard).map_err(|e| e.to_string())?;
    let mut obs = vec![0.0f32; schema.obs_dim as usize];
    let mut out = String::from("[");
    let mut n = 0usize;
    while let Some(raw) = r.next_raw() {
        if n >= limit {
            break;
        }
        let rec = crate::tape::TapeRecordRef::decode(raw.map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let k = rec.copy_features_into(&mut obs);
        obs[k..].fill(0.0);
        let ev = watt_train_schema::score::SlotEvent {
            schema,
            kind: rec.stream_id,
            ts_ms: rec.ts_ms,
            features: &obs,
        };
        if n > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"tenant_id\":{},\"ts_ms\":{},\"kind\":",
            rec.tenant_id, rec.ts_ms
        ));
        watt_train_schema::json::push_str(&mut out, ev.kind());
        for f in &schema.fields {
            let v = match f.ty {
                FieldType::Number => ev.number(&f.name).map(|x| x.to_string()),
                FieldType::Bool => ev.number(&f.name).map(|x| (x > 0.5).to_string()),
                FieldType::Category => ev.category(&f.name).map(|c| {
                    let mut s = String::new();
                    watt_train_schema::json::push_str(&mut s, c);
                    s
                }),
                FieldType::Text => continue,
            };
            out.push(',');
            watt_train_schema::json::push_str(&mut out, &f.name);
            out.push(':');
            out.push_str(v.as_deref().unwrap_or("null"));
        }
        out.push('}');
        n += 1;
    }
    out.push(']');
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    pub(crate) enum Kind {
        Inbound,
        JobBooked,
    }
    impl Category for Kind {
        const VARIANTS: &'static [&'static str] = &["Inbound", "JobBooked"];
        fn index(self) -> u16 {
            self as u16
        }
    }
    #[derive(Clone, Copy)]
    pub(crate) enum Channel {
        Sms,
        Call,
    }
    impl Category for Channel {
        const VARIANTS: &'static [&'static str] = &["Sms", "Call"];
        fn index(self) -> u16 {
            self as u16
        }
    }

    /// What the derive generates for a small row.
    pub(crate) struct Row<'a> {
        pub thread: u64,
        pub ts: i64,
        pub kind: Kind,
        pub amount: f32,
        pub channel: Channel,
        pub emb: &'a [i8],
    }
    impl Event for Row<'_> {
        const FIELDS: &'static [FieldDesc] = &[
            FieldDesc {
                name: "amount",
                ty: <f32 as EventField>::TYPE,
                width: <f32 as EventField>::WIDTH,
                variants: <f32 as EventField>::variants,
                target: false,
            },
            FieldDesc {
                name: "channel",
                ty: FieldType::Category,
                width: 2,
                variants: || Channel::VARIANTS,
                target: false,
            },
        ];
        const KINDS: &'static [&'static str] = Kind::VARIANTS;
        const OBS_DIM: usize = 3;
        fn entity(&self) -> u64 {
            self.thread.entity_id()
        }
        fn ts_ms(&self) -> i64 {
            self.ts
        }
        fn kind(&self) -> u16 {
            self.kind.index()
        }
        fn encode(&self, slot: &mut [f32]) {
            self.amount.write(&mut slot[0..1]);
            write_category(self.channel, &mut slot[1..3]);
        }
        fn text(&self) -> Option<(f32, &[i8])> {
            self.emb.text()
        }
    }

    #[test]
    fn a_dyn_event_encodes_like_the_derive_from_the_schema() {
        let s = schema_of::<Row<'_>>(2);
        let r = Row {
            thread: 9,
            ts: 5,
            kind: Kind::JobBooked,
            amount: -3.5,
            channel: Channel::Call,
            emb: &[],
        };
        let mut want = [9.0f32; 3];
        r.encode(&mut want);
        let vals = [
            ("amount", Value::Number(-3.5)),
            ("channel", Value::Category("Call")),
            ("not_in_spec", Value::Bool(true)),
        ];
        let d = DynEvent::new(&s, 9u64.entity_id(), 5, "JobBooked", &vals).unwrap();
        let mut got = [9.0f32; 3];
        d.encode(&mut got);
        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits));
        assert_eq!((d.entity(), d.ts_ms(), d.kind()), (r.entity(), 5, r.kind()));
        // Missing fields stay 0; a wider caller slot is zero-filled past the spec's.
        let d = DynEvent::new(&s, 1, 0, "Inbound", &[]).unwrap();
        let mut wide = [9.0f32; 5];
        d.encode(&mut wide);
        assert_eq!(wide, [0.0; 5]);
        // Errors: unknown kind, wrong type, unknown variant.
        let bad = |k: &str, v: &[(&str, Value<'_>)]| DynEvent::new(&s, 1, 0, k, v).is_err();
        assert!(bad("Nope", &[]));
        assert!(bad("Inbound", &[("amount", Value::Bool(true))]));
        assert!(bad("Inbound", &[("channel", Value::Category("Fax"))]));
        assert_eq!(variant_index(Channel::VARIANTS, "call"), Some(1));
    }

    #[test]
    fn encodes_raw_fields_into_the_slot_and_describes_the_schema() {
        let q = [1i8, -2];
        let r = Row {
            thread: 9,
            ts: 5,
            kind: Kind::JobBooked,
            amount: 3.0,
            channel: Channel::Call,
            emb: &q,
        };
        let mut slot = [9.0f32; 3];
        r.encode(&mut slot);
        assert_eq!(slot, [symlog(3.0), 0.0, 1.0]);
        assert_eq!(r.kind(), 1);
        assert_eq!((Kind::Inbound.index(), Channel::Sms.index()), (0, 0));
        let s = schema_of::<Row<'_>>(2);
        assert_eq!(s.kinds, vec!["Inbound", "JobBooked"]);
        assert_eq!(s.obs_dim, 3);
        assert_eq!(s.fields[1].variants, vec!["Sms", "Call"]);
        assert_eq!((s.fields[1].slot, s.fields[1].width), (1, 2));
        assert_eq!(s.fields[2].ty, FieldType::Text);
        assert_eq!(s.schema_hash, schema_of::<Row<'_>>(2).schema_hash);
        // The schema's slot view decodes what encode wrote.
        let ev = watt_train_schema::score::SlotEvent {
            schema: &s,
            kind: r.kind(),
            ts_ms: 5,
            features: &slot,
        };
        use watt_train_schema::outcome::EventAccess;
        assert_eq!(ev.category("channel"), Some("Call"));
        assert!((ev.number("amount").unwrap() - 3.0).abs() < 1e-5);
        assert_eq!(ev.kind(), "JobBooked");
        // Export decodes the tape back into named fields.
        let mut sink = Vec::new();
        {
            let mut w = crate::tape::Wt02ShardWriter::with_header(&mut sink, true).unwrap();
            let mut buf = Vec::new();
            crate::tape::TapeRecordBuilder::new(crate::tape::RecordKind::Event, 5)
                .tenant(3)
                .stream(r.kind())
                .features(&slot)
                .encode_into(&mut buf)
                .unwrap();
            w.write_raw_record(&buf).unwrap();
        }
        let js = shard_json(&sink, &s, 10).unwrap();
        assert!(
            js.contains("\"kind\":\"JobBooked\"") && js.contains("\"channel\":\"Call\""),
            "{js}"
        );
    }
}
