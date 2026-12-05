//! Tape layout vs model input layout (docs/INPUT_LAYOUT.md).
//!
//! The **tape** keeps every field of a spec's [`EventSchema`] at its slot (labels, live
//! baselines, propensities and teachers read them). A **model input** is only the spec's
//! non-target, non-text fields ([`InputSchema`]), packed in field order: a `#[watt(target)]`
//! field occupies no input column, so adding a label or a live baseline never widens a model.
//!
//! A model is fed by field **name**, never by position: [`ColumnMap::new`] maps a tape schema
//! onto a model's input schema once, and [`ColumnMap::gather`] copies one record's tape slots
//! into the model's columns with 0 allocations. A checkpoint carries its input schema
//! ([`crate::export::INPUT_SCHEMA`]; loaders refuse one without it), so a champion keeps
//! loading, rescoring and teaching while later specs add, drop or reorder fields.

use crate::field::{wire_enum, wire_object};
use crate::spec::{EventSchema, FieldSpec, FieldType, ProjectSpec};

wire_enum! {
    /// How a field's value becomes its input columns (the tape's encoding of its type).
    pub enum Encoding {
        /// Numbers: `sign(x) · ln(1 + |x|)` in one column.
        Symlog = "symlog",
        /// Bools: exactly `0.0` / `1.0` in one column.
        Raw = "raw",
        /// Categories: one column per variant, `1.0` at the value's.
        OneHot = "one_hot",
    }
}

impl Encoding {
    /// The tape's encoding of a field type (`None` for text: not an input column).
    #[must_use]
    pub const fn of(ty: FieldType) -> Option<Self> {
        match ty {
            FieldType::Number => Some(Self::Symlog),
            FieldType::Bool => Some(Self::Raw),
            FieldType::Category => Some(Self::OneHot),
            FieldType::Text => None,
        }
    }
}

wire_object! {
    /// One model input field: a non-target, non-text field of the model's spec at its
    /// columns. A missing value (an `Option`'s `None`, or a field the feeding tape lacks) is
    /// all `0`.
    pub struct InputField ("input.field") {
        name: String,
        ty: FieldType,
        /// First input column.
        col: u32,
        /// Columns used (1 for numbers and bools, the variant count for categories).
        width: u32,
        /// Categories: the one-hot column order.
        variants: Vec<String>,
        encoding: Encoding,
    }
}

wire_object! {
    /// A model's input layout: the ordered, name-keyed fields it reads, its event kinds (the
    /// `stream_id` it reads is an index into `kinds`) and its text embedding width. Stored in
    /// the checkpoint ([`crate::export::INPUT_SCHEMA`]) as this JSON.
    pub struct InputSchema ("input.schema") {
        kinds: Vec<String>,
        fields: Vec<InputField>,
        /// Input width (the checkpoint's `obs_dim`).
        dim: u32,
        /// Width of the text embedding the model reads (`0` = none).
        emb_dim: u32,
    }
}

impl InputSchema {
    /// Columns inside `dim`, widths that fit the type (1, or the variant count), each field's
    /// encoding the tape's for its type, unique names, no text field.
    ///
    /// # Errors
    /// The first violation.
    pub fn validate(&self) -> Result<(), String> {
        for (i, f) in self.fields.iter().enumerate() {
            let bad = |m: &str| Err(format!("input field `{}`: {m}", f.name));
            if Encoding::of(f.ty) != Some(f.encoding) {
                return bad("encoding does not match its type");
            }
            let width = if f.ty == FieldType::Category {
                f.variants.len()
            } else {
                1
            };
            if f.width as usize != width {
                return bad("width does not match its type");
            }
            if u64::from(f.col) + u64::from(f.width) > u64::from(self.dim) {
                return bad("columns outside the input");
            }
            if self.fields[..i].iter().any(|g| g.name == f.name) {
                return bad("duplicate name");
            }
        }
        Ok(())
    }
}

fn input_field(f: &FieldSpec, col: u32) -> InputField {
    InputField {
        name: f.name.clone(),
        ty: f.ty,
        col,
        width: f.width,
        variants: f.variants.clone(),
        encoding: Encoding::of(f.ty).unwrap_or(Encoding::Symlog),
    }
}

impl EventSchema {
    fn inputs(&self) -> impl Iterator<Item = &FieldSpec> {
        self.fields
            .iter()
            .filter(|f| f.ty != FieldType::Text && !f.is_target())
    }

    fn input_with(&self, fields: Vec<InputField>, dim: u32) -> InputSchema {
        InputSchema {
            kinds: self.kinds.clone(),
            fields,
            dim,
            emb_dim: self.emb_dim,
        }
    }

    /// The model input schema of this event schema: every non-target, non-text field in field
    /// order, packed from column 0. What a model trained on this spec reads.
    #[must_use]
    pub fn input_schema(&self) -> InputSchema {
        let mut col = 0u32;
        let fields = self
            .inputs()
            .map(|f| {
                let x = input_field(f, col);
                col += f.width;
                x
            })
            .collect();
        self.input_with(fields, col)
    }
}

impl ProjectSpec {
    /// The model input schema of this spec ([`EventSchema::input_schema`]): what a model
    /// trained on it reads, and the layout [`ColumnMap::new`] fills from any tape.
    #[must_use]
    pub fn input_schema(&self) -> InputSchema {
        self.events.input_schema()
    }

    /// The act mask of a model of this spec on its input layout `input` ([`ObsMask`]): per
    /// event kind, the input columns of the choice field(s) of every act deciding at it.
    #[must_use]
    pub fn obs_mask(&self, input: &InputSchema) -> ObsMask {
        let mut decision = vec![Vec::new(); input.kinds.len()];
        for a in &self.acts {
            let Some(k) = input.kinds.iter().position(|x| *x == a.kind) else {
                continue;
            };
            let own =
                |f: &&InputField| f.name == a.field || a.factors.iter().any(|x| x.field == f.name);
            decision[k].extend(
                input
                    .fields
                    .iter()
                    .filter(own)
                    .map(|f| f.col as usize..(f.col + f.width) as usize),
            );
        }
        ObsMask { decision }
    }
}

/// The act mask on a model's input layout ([`ProjectSpec::obs_mask`]): with the champion's
/// `act_mask = "decision"` ([`crate::export::ACT_MASK`]), the choice columns of every act
/// deciding at an entity event's kind are zeroed before anything reads the input. Target
/// fields need no mask: they are not in the input. [`Self::apply`] allocates nothing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ObsMask {
    /// Per model event kind: the choice columns of every act deciding at that kind.
    pub decision: Vec<Vec<std::ops::Range<usize>>>,
}

impl ObsMask {
    /// Zero [`Self::decision`]`[kind]` in `input` (one event's model input) when `act_mask` and
    /// the event is not global. `kind` is the model's kind index; out-of-range columns are
    /// ignored.
    pub fn apply(&self, input: &mut [f32], kind: u16, global: bool, act_mask: bool) {
        if !act_mask || global {
            return;
        }
        let n = input.len();
        for r in self.decision.get(usize::from(kind)).into_iter().flatten() {
            input[r.start.min(n)..r.end.min(n)].fill(0.0);
        }
    }

    /// No column is ever masked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.decision.iter().all(Vec::is_empty)
    }

    /// Serialize as `[[[start,end],...],...]`, indexed by model kind
    /// ([`crate::export::OBS_MASK`]).
    #[must_use]
    pub fn to_json(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::from("[");
        for (i, ranges) in self.decision.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('[');
            for (j, r) in ranges.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(out, "[{},{}]", r.start, r.end);
            }
            out.push(']');
        }
        out.push(']');
        out
    }

    /// Parse [`Self::to_json`] (`[[[start,end],...],...]`), validating non-negative integer
    /// bounds with `start <= end`.
    ///
    /// # Errors
    /// Malformed JSON, wrong structure/types, negative or non-integer bounds, or `start > end`.
    pub fn from_json(src: &str) -> Result<Self, String> {
        use crate::json::{parse, Value};
        let root = parse(src).map_err(|e| format!("obs_mask: {e}"))?;
        let Value::Arr(kinds) = root else {
            return Err(format!("obs_mask: expected array, got {}", root.kind()));
        };
        let bound = |v: &Value| -> Result<usize, String> {
            match v {
                Value::Num(n) => n
                    .parse::<usize>()
                    .map_err(|_| format!("obs_mask: expected non-negative integer, got {n}")),
                other => Err(format!("obs_mask: expected integer, got {}", other.kind())),
            }
        };
        let mut decision = Vec::with_capacity(kinds.len());
        for kind in kinds {
            let Value::Arr(ranges) = kind else {
                return Err(format!(
                    "obs_mask: expected kind range array, got {}",
                    kind.kind()
                ));
            };
            let mut out = Vec::with_capacity(ranges.len());
            for range in ranges {
                let Value::Arr(pair) = range else {
                    return Err(format!(
                        "obs_mask: expected [start, end], got {}",
                        range.kind()
                    ));
                };
                if pair.len() != 2 {
                    return Err(format!(
                        "obs_mask: expected [start, end] of length 2, got {}",
                        pair.len()
                    ));
                }
                let start = bound(&pair[0])?;
                let end = bound(&pair[1])?;
                if start > end {
                    return Err(format!("obs_mask: range start {start} > end {end}"));
                }
                out.push(start..end);
            }
            decision.push(out);
        }
        Ok(Self { decision })
    }
}

/// [`ColumnMap::kind`]'s "the model does not know this kind".
const NO_KIND: u16 = u16::MAX;

/// Tape slots → a model's input columns, by field name ([`ColumnMap::new`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ColumnMap {
    /// `(tape slot, input column, len)` copies, coalesced into contiguous runs.
    runs: Vec<(u32, u32, u32)>,
    /// Per tape kind: the model's kind index ([`NO_KIND`] = unknown).
    kinds: Vec<u16>,
    dim: usize,
    text: bool,
}

impl ColumnMap {
    /// Map `tape` (the schema a record was encoded with) onto `model` (the input schema of the
    /// model reading it). Each model column is fed from the tape slot of the field of the same
    /// name and type: a number or bool slot as is, a category one-hot column by variant name.
    /// A model field the tape lacks (or has with another type or encoding), and a variant the
    /// tape lacks,
    /// stays `0` (the missing value); tape fields and variants the model does not know are
    /// dropped. Whether a field is a target on the tape does not matter: the model's own spec
    /// decided what it reads. Kinds map by name; the text embedding passes when both widths
    /// agree.
    #[must_use]
    pub fn new(model: &InputSchema, tape: &EventSchema) -> Self {
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for m in &model.fields {
            let same = |t: &&FieldSpec| {
                t.name == m.name && t.ty == m.ty && Encoding::of(t.ty) == Some(m.encoding)
            };
            let Some(t) = tape.fields.iter().find(same) else {
                continue;
            };
            if m.ty == FieldType::Category {
                for (j, v) in m.variants.iter().enumerate() {
                    if let Some(i) = t.variants.iter().position(|x| x == v) {
                        pairs.push((t.slot + i as u32, m.col + j as u32));
                    }
                }
            } else {
                pairs.push((t.slot, m.col));
            }
        }
        let mut runs: Vec<(u32, u32, u32)> = Vec::with_capacity(pairs.len());
        for (s, c) in pairs {
            match runs.last_mut() {
                Some((s0, c0, n)) if *s0 + *n == s && *c0 + *n == c => *n += 1,
                _ => runs.push((s, c, 1)),
            }
        }
        let kinds = tape
            .kinds
            .iter()
            .map(|k| {
                model
                    .kinds
                    .iter()
                    .position(|x| x == k)
                    .and_then(|i| u16::try_from(i).ok())
                    .unwrap_or(NO_KIND)
            })
            .collect();
        Self {
            runs,
            kinds,
            dim: model.dim as usize,
            text: model.emb_dim == tape.emb_dim,
        }
    }

    /// Write one record's model input into `out[..dim]` from its tape slots `tape` (`0`
    /// allocations): unmapped columns `0`, tape slots past `tape.len()` read as `0`.
    #[inline]
    pub fn gather(&self, tape: &[f32], out: &mut [f32]) {
        let n = self.dim.min(out.len());
        let out = &mut out[..n];
        out.fill(0.0);
        let t = tape.len();
        for &(s, c, len) in &self.runs {
            let (s, c, len) = (s as usize, c as usize, len as usize);
            let len = len.min(t.saturating_sub(s)).min(n.saturating_sub(c));
            out[c..c + len].copy_from_slice(&tape[s..s + len]);
        }
    }

    /// The model's kind index of tape kind `tape_kind`; `None` when the model does not know
    /// that kind (the record is not a model input).
    #[inline]
    #[must_use]
    pub fn kind(&self, tape_kind: u16) -> Option<u16> {
        self.kinds
            .get(usize::from(tape_kind))
            .copied()
            .filter(|k| *k != NO_KIND)
    }

    /// Model input width.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// The tape's text embedding is the model's (same width).
    #[must_use]
    pub const fn text(&self) -> bool {
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::tests::asg_spec;

    fn field(name: &str, ty: FieldType, slot: u32, width: u32, variants: &[&str]) -> FieldSpec {
        FieldSpec {
            name: name.into(),
            ty,
            slot,
            width,
            variants: variants.iter().map(|s| (*s).to_string()).collect(),
            target_only: None,
        }
    }

    #[test]
    fn targets_take_no_input_column() {
        let mut s = asg_spec();
        assert_eq!(s.input_schema().dim, 3);
        // `amount` (slot 2) a target, `urgent` (slot 3) an input: packed, urgent at column 2.
        s.events.fields[1].target_only = Some(true);
        s.events
            .fields
            .push(field("urgent", FieldType::Bool, 3, 1, &[]));
        s.events.obs_dim = 4;
        let i = s.input_schema();
        assert_eq!(i.dim, 3);
        let cols: Vec<(&str, u32)> = i.fields.iter().map(|f| (f.name.as_str(), f.col)).collect();
        assert_eq!(cols, [("channel", 0), ("urgent", 2)]);
        assert_eq!(i.emb_dim, 128);
        // The checkpoint form: JSON that roundtrips and validates.
        let json = i.to_json();
        assert!(json.contains(r#""encoding":"one_hot""#), "{json}");
        let back = InputSchema::from_json(&json).unwrap();
        assert_eq!(back, i);
        back.validate().unwrap();
        let mut bad = back.clone();
        bad.fields[1].encoding = Encoding::Symlog;
        assert!(bad.validate().unwrap_err().contains("encoding"));
        bad.fields[1].encoding = Encoding::Raw;
        bad.dim = 2;
        assert!(bad.validate().unwrap_err().contains("outside"));
    }

    #[test]
    fn column_map_feeds_by_name_and_drops_or_zeroes_the_rest() {
        let model = asg_spec(); // channel[Sms, Call] @0, amount @2
        let mut tape = asg_spec().events;
        // The tape reorders, adds a variant, adds a field and a kind, and drops nothing.
        tape.kinds.insert(0, "New".into());
        tape.fields = vec![
            field("extra", FieldType::Number, 0, 1, &[]),
            field("amount", FieldType::Number, 1, 1, &[]),
            field(
                "channel",
                FieldType::Category,
                2,
                3,
                &["Fax", "Call", "Sms"],
            ),
        ];
        tape.obs_dim = 5;
        let m = ColumnMap::new(&model.input_schema(), &tape);
        let mut out = [9.0f32; 3];
        m.gather(&[7.0, 2.5, 0.0, 0.0, 1.0], &mut out);
        assert_eq!(out, [1.0, 0.0, 2.5], "Sms one-hot by name, amount by name");
        m.gather(&[7.0, 2.5, 1.0, 0.0, 0.0], &mut out);
        assert_eq!(out, [0.0, 0.0, 2.5], "a variant the model lacks is dropped");
        assert_eq!(m.kind(0), None);
        assert_eq!(m.kind(1), Some(0));
        // A field the tape lacks (or types differently) is missing: 0.
        tape.fields.remove(1);
        let m = ColumnMap::new(&model.input_schema(), &tape);
        m.gather(&[7.0, 2.5, 0.0, 1.0, 0.0], &mut out);
        assert_eq!(out, [0.0, 1.0, 0.0]);
        // Same schema: one run, identity.
        let m = ColumnMap::new(&model.input_schema(), &model.events);
        assert_eq!(m.runs, vec![(0, 0, 3)]);
        m.gather(&[1.0, 0.0, 4.0], &mut out);
        assert_eq!(out, [1.0, 0.0, 4.0]);
        // Short tape rows read as 0.
        m.gather(&[1.0], &mut out);
        assert_eq!(out, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn obs_mask_is_on_the_input_layout() {
        let mut s = asg_spec();
        s.events
            .fields
            .insert(0, field("amount0", FieldType::Number, 0, 1, &[]));
        s.events.fields[0].target_only = Some(true);
        s.events.fields[1].slot = 1;
        s.events.fields[2].slot = 3;
        s.events.obs_dim = 4;
        let i = s.input_schema();
        let m = s.obs_mask(&i);
        assert_eq!(m.decision[1], vec![0..2], "channel at input columns 0..2");
        let mut x = [1.0f32, 2.0, 3.0];
        m.apply(&mut x, 1, false, true);
        assert_eq!(x, [0.0, 0.0, 3.0]);
        let mut x = [1.0f32, 2.0, 3.0];
        m.apply(&mut x, 1, true, true);
        m.apply(&mut x, 1, false, false);
        m.apply(&mut x, 0, false, true);
        assert_eq!(x, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn obs_mask_json_roundtrips_and_rejects_bad_bounds() {
        let empty = ObsMask::default();
        assert_eq!(empty.to_json(), "[]");
        assert_eq!(ObsMask::from_json(&empty.to_json()).unwrap(), empty);

        let m = ObsMask {
            decision: vec![vec![], vec![0..2, 4..5], vec![2..2]],
        };
        let json = m.to_json();
        assert_eq!(json, "[[],[[0,2],[4,5]],[[2,2]]]");
        assert_eq!(ObsMask::from_json(&json).unwrap(), m);

        for bad in [
            "",
            "{}",
            "[1]",
            "[[1]]",
            "[[[0]]]",
            "[[[0,1,2]]]",
            "[[[\"0\",1]]]",
            "[[[-1,2]]]",
            "[[[0.5,2]]]",
            "[[[3,2]]]",
        ] {
            assert!(
                ObsMask::from_json(bad).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }
}
