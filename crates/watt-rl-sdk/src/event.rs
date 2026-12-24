//! The one input type: `#[derive(watt::Event)]` maps raw fields 1:1 into a fixed slot with 0
//! allocations (`encode` feeds both tape sync and `Mind::observe`).

use watt_train_schema::hash::{fnv1a_64, fnv1a_extend, FNV_OFFSET};
use watt_train_schema::json::{self, Value as Json};
use watt_train_schema::spec::{EventSchema, FieldSpec, FieldType, RowFormat};

/// `sign(x) · ln(1 + |x|)`.
#[inline]
#[must_use]
pub fn symlog(x: f64) -> f32 {
    (x.signum() * x.abs().ln_1p()) as f32
}

/// Closed set of named values (`#[derive(watt::Category)]` on a unit-only enum).
pub trait Category: Copy {
    const VARIANTS: &'static [&'static str];
    fn index(self) -> u16;
    fn from_index(_i: u16) -> Option<Self> {
        None
    }
    fn from_name(name: &str) -> Option<Self> {
        Self::from_index(variant_index(Self::VARIANTS, name)?)
    }
}

/// Index in `variants` matching `name` ignoring case and non-alphanumerics.
#[must_use]
pub fn variant_index(variants: &[&str], name: &str) -> Option<u16> {
    fn norm(s: &str) -> impl Iterator<Item = u8> + '_ {
        s.bytes()
            .filter(u8::is_ascii_alphanumeric)
            .map(|b| b.to_ascii_lowercase())
    }
    u16::try_from(variants.iter().position(|v| norm(v).eq(norm(name)))?).ok()
}

/// Filter value accepted by `occurs(..).where_(field, v)`: a [`Category`] variant or `bool`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a filter value",
    note = "`.where_(field, v)` takes a category variant (`Kind::X`) or `true`/`false`; \
            numbers use `.where_gt(field, n)` / `.where_lt(field, n)`"
)]
pub trait FilterValue: Copy {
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

/// How one field encodes into the slot (`0` allocations).
pub trait EventField {
    const TYPE: FieldType;
    const WIDTH: usize;
    fn variants() -> &'static [&'static str] {
        &[]
    }
    fn write(&self, out: &mut [f32]);
}

macro_rules! number_field {
    ($($t:ty),*) => {$(
        impl EventField for $t {
            const TYPE: FieldType = FieldType::Number;
            const WIDTH: usize = 1;
            #[inline]
            fn write(&self, out: &mut [f32]) { out[0] = symlog(*self as f64); }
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

/// One-hot encoding of a [`Category`].
#[inline]
pub fn write_category<C: Category>(c: C, out: &mut [f32]) {
    out[..C::VARIANTS.len()].fill(0.0);
    if let Some(slot) = out.get_mut(usize::from(c.index())) {
        *slot = 1.0;
    }
}

/// Precomputed text embedding: `(scale, q)` with value `q · scale`.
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
        Some((1.0 / 127.0, self))
    }
}
impl EventText for (f32, Vec<i8>) {
    fn text(&self) -> Option<(f32, &[i8])> {
        Some((self.0, &self.1))
    }
}
impl<T: EventText> EventText for Option<T> {
    fn text(&self) -> Option<(f32, &[i8])> {
        self.as_ref().and_then(EventText::text)
    }
}

/// Recurrence unit of an event.
pub trait EventEntity {
    fn entity_id(&self) -> u64;
}
macro_rules! impl_entity_group {
    (int $($t:ty),*) => {$(
        impl EventEntity for $t { #[inline] fn entity_id(&self) -> u64 { *self as u64 } }
        impl EventGroup for $t { #[inline] fn group_id(&self) -> Option<u64> { Some(self.entity_id()) } }
    )*};
    (str $($t:ty),*) => {$(
        impl EventEntity for $t { fn entity_id(&self) -> u64 { fnv1a_64(self.as_bytes()) } }
        impl EventGroup for $t { #[inline] fn group_id(&self) -> Option<u64> { Some(self.entity_id()) } }
    )*};
}
impl_entity_group!(int u32, u64, i64, usize);
impl_entity_group!(str & str, String);

/// `#[watt(group)]` parent unit id (`None` = no group).
pub trait EventGroup {
    fn group_id(&self) -> Option<u64>;
}
impl<T: EventGroup> EventGroup for Option<T> {
    #[inline]
    fn group_id(&self) -> Option<u64> {
        self.as_ref().and_then(EventGroup::group_id)
    }
}

/// Project event (`#[derive(watt::Event)]`).
pub trait Event {
    const FIELDS: &'static [FieldDesc];
    const KINDS: &'static [&'static str];
    const OBS_DIM: usize;
    const GROUP: Option<&'static str> = None;
    fn entity(&self) -> u64;
    fn ts_ms(&self) -> i64;
    fn kind(&self) -> u16;
    fn slot_width(&self) -> usize {
        Self::OBS_DIM
    }
    fn encode(&self, slot: &mut [f32]);
    fn text(&self) -> Option<(f32, &[i8])>;
    fn group(&self) -> Option<u64> {
        None
    }
    fn global(&self) -> bool {
        false
    }
    /// Optional causal references to other entities, positional to `EventSchema::ref_slots`
    /// (`Some(0)` = `GLOBAL_ENTITY_ID`, `None` = absent/zeroed).
    fn refs(&self) -> &[Option<u64>] {
        &[]
    }
}

/// Field descriptor generated by `#[derive(watt::Event)]`.
#[derive(Debug, Clone, Copy)]
pub struct FieldDesc {
    pub name: &'static str,
    pub ty: FieldType,
    pub width: usize,
    pub variants: fn() -> &'static [&'static str],
    pub target: bool,
}

/// Build the [`EventSchema`] for `E` with embedding width `emb_dim`.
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
        ref_slots: Vec::new(),
        target_only_kinds: Vec::new(),
    }
}

/// One field value of a [`DynEvent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value<'a> {
    Number(f64),
    Bool(bool),
    Category(&'a str),
    Missing,
}

/// Encode `v` for field `f` into `out` identically to `#[derive(watt::Event)]`.
///
/// # Errors
/// Type mismatch, unknown category variant, or narrow `out`.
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

/// Schema-driven [`Event`] encoded at runtime from an [`EventSchema`].
#[derive(Debug, Clone, PartialEq)]
pub struct DynEvent {
    pub entity: u64,
    pub ts_ms: i64,
    pub kind: u16,
    pub group: Option<u64>,
    pub global: bool,
    pub refs: Vec<Option<u64>>,
    features: Vec<f32>,
    text: Option<(f32, Vec<i8>)>,
}

impl DynEvent {
    /// Encode an event of `kind` with named `values` against `schema`.
    ///
    /// # Errors
    /// Unknown kind, field type/variant mismatch, or out-of-bounds slot.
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
            let out = features
                .get_mut(f.slot as usize..(f.slot + f.width) as usize)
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
            refs: Vec::new(),
            features,
            text: None,
        })
    }

    #[must_use]
    pub fn with_text(mut self, scale: f32, emb: &[i8]) -> Self {
        self.text = Some((scale, emb.to_vec()));
        self
    }

    #[must_use]
    pub fn with_refs(mut self, refs: impl Into<Vec<Option<u64>>>) -> Self {
        self.refs = refs.into();
        self
    }

    #[must_use]
    pub fn features(&self) -> &[f32] {
        &self.features
    }
}

impl Event for DynEvent {
    const FIELDS: &'static [FieldDesc] = &[];
    const KINDS: &'static [&'static str] = &[];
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
    fn refs(&self) -> &[Option<u64>] {
        &self.refs
    }
}

/// Parse one JSONL row against `schema` and `fmt` into a [`DynEvent`].
///
/// # Errors
/// Malformed JSON, missing/invalid `kind`/`ts_ms`/entity/group, or field type/variant mismatch.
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
    let mut values = Vec::with_capacity(schema.fields.len());
    let mut text = None;
    for f in &schema.fields {
        let Some(v) = get(&f.name) else { continue };
        let bad = || format!("field `{}` is {}, got {}", f.name, f.ty.as_str(), v.kind());
        let value = match (f.ty, v) {
            (_, Json::Null) => continue,
            (FieldType::Number, Json::Num(n)) => {
                Value::Number(f64::from(n.parse::<f64>().map_err(|_| bad())? as f32))
            }
            (FieldType::Bool, Json::Bool(b)) => Value::Bool(*b),
            (FieldType::Category, Json::Str(s)) => Value::Category(s),
            (FieldType::Text, Json::Arr(q)) => {
                let q: Vec<i8> = q
                    .iter()
                    .map(|x| match x {
                        Json::Num(n) => n.parse::<i8>().map_err(|_| bad()),
                        _ => Err(bad()),
                    })
                    .collect::<Result<_, _>>()?;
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
        values.push((f.name.as_str(), value));
    }
    let mut ev = DynEvent::new(schema, entity.unwrap_or(0), ts_ms, kind, &values)?;
    ev.global = entity.is_none();
    ev.group = fmt
        .group
        .as_deref()
        .and_then(|g| json_id(get(g), g).transpose())
        .transpose()?
        .map(|id| fnv1a_64(id.as_bytes()));
    if let Some(q) = text {
        ev = ev.with_text(1.0 / 127.0, &q);
    }
    if !schema.ref_slots.is_empty() {
        if let Some(refs_val) = get("refs") {
            match refs_val {
                Json::Null => {}
                Json::Obj(entries) => {
                    let mut refs = vec![None; schema.ref_slots.len()];
                    for (slot_name, val) in entries {
                        let Some(pos) = schema.ref_slots.iter().position(|s| s == slot_name) else {
                            continue;
                        };
                        refs[pos] = match val {
                            Json::Null => None,
                            Json::Num(n) => Some(n.parse::<u64>().map_err(|_| {
                                format!("refs.{slot_name}: expected entity id, got {n}")
                            })?),
                            Json::Str(s) if !s.is_empty() => Some(fnv1a_64(s.as_bytes())),
                            Json::Str(_) => None,
                            other => {
                                return Err(format!(
                                    "refs.{slot_name}: expected string or integer id, got {}",
                                    other.kind()
                                ));
                            }
                        };
                    }
                    if refs.iter().any(Option::is_some) {
                        ev.refs = refs;
                    }
                }
                other => return Err(format!("`refs` must be an object, got {}", other.kind())),
            }
        }
    }
    Ok(ev)
}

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
    }
}
