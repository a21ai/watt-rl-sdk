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
//!
//! `encode` writes into a caller slot with 0 allocations; the same code feeds the tape
//! (`Project::sync`) and the runtime (`Mind::observe`).

use watt_train_schema::spec::{EventSchema, FieldSpec, FieldType};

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
    const TYPE: FieldType = FieldType::Number;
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
        crate::text::fnv1a_64(self.as_bytes())
    }
}
impl EventEntity for String {
    fn entity_id(&self) -> u64 {
        crate::text::fnv1a_64(self.as_bytes())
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
    /// Embedding width of the `#[watt(text)]` field (`0` = none); set at runtime from data.
    fn entity(&self) -> u64;
    fn ts_ms(&self) -> i64;
    fn kind(&self) -> u16;
    /// Write the derived slot (`OBS_DIM` values) with 0 allocations.
    fn encode(&self, slot: &mut [f32]);
    fn text(&self) -> Option<(f32, &[i8])>;
    /// The `#[watt(group)]` id (tape flag `HAS_GROUP`).
    fn group(&self) -> Option<u64> {
        None
    }
}

/// One field of the derived slot (generated by the derive).
#[derive(Debug, Clone, Copy)]
pub struct FieldDesc {
    pub name: &'static str,
    pub ty: FieldType,
    pub width: usize,
    pub variants: fn() -> &'static [&'static str],
}

/// The spec's event schema of `E` (`emb_dim` from the data's embeddings).
#[must_use]
pub fn schema_of<E: Event>(emb_dim: usize) -> EventSchema {
    let mut slot = 0u32;
    let mut fields = Vec::with_capacity(E::FIELDS.len() + 1);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |s: &str| {
        for b in s.bytes().chain([0xff]) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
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
        });
    }
    EventSchema {
        kinds: E::KINDS.iter().map(|s| (*s).to_string()).collect(),
        fields,
        obs_dim: slot,
        emb_dim: emb_dim as u32,
        schema_hash: format!("{h:016x}"),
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
            },
            FieldDesc {
                name: "channel",
                ty: FieldType::Category,
                width: 2,
                variants: || Channel::VARIANTS,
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
