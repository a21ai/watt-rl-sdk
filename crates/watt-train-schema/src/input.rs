//! Tape layout vs model input layout (`InputSchema`, `ObsMask`, `ColumnMap`) and causal
//! reference slot summaries (`pool_ref_latent`).

use crate::field::{wire_enum, wire_object};
use crate::spec::{EventSchema, FieldSpec, FieldType, ProjectSpec};

/// Maximum number of named causal reference slots (`ref_slots`) on an event schema.
pub const MAX_REF_SLOTS: usize = 4;
/// Number of pooled latent channels in a causal reference summary (`h_last` mean-pooled + RMSNorm).
pub const REF_LATENT_DIM: usize = 32;
/// Total float width of one causal reference slot: `[presence (1.0/0.0), rms_norm(mean_pool_32(h_last))]`.
pub const REF_CTX_DIM: usize = 1 + REF_LATENT_DIM;
/// Reserved `WT02` `tenant_id` (and `Mind` entity key) for `.global()` events.
pub const GLOBAL_ENTITY_ID: u32 = 0;

/// True when `name` is a valid `ref_slots` identifier: non-empty ASCII `[a-z0-9_]+`.
#[must_use]
pub fn is_valid_ref_slot_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Validate a `ref_slots` declaration (`<= MAX_REF_SLOTS`, unique non-empty `[a-z0-9_]+`).
pub fn validate_ref_slots(slots: &[String]) -> Result<(), String> {
    if slots.len() > MAX_REF_SLOTS {
        return Err(format!(
            "ref_slots has {} entries, max is {MAX_REF_SLOTS}",
            slots.len()
        ));
    }
    for (i, s) in slots.iter().enumerate() {
        if !is_valid_ref_slot_name(s) {
            return Err(format!(
                "ref_slots[{i}] (`{s}`): must be non-empty ASCII [a-z0-9_]+"
            ));
        }
        if slots[..i].iter().any(|p| p == s) {
            return Err(format!("ref_slots[{i}] (`{s}`): duplicate ref slot name"));
        }
    }
    Ok(())
}

/// Compute the 33-float causal reference summary from a trunk's final hidden vector `h_last`
/// (`0` allocations): `out[0] = 1.0`, `out[1..33] = rms_norm(mean_pool_32(h_last))`.
#[inline]
pub fn pool_ref_latent(h_last: &[f32], out: &mut [f32; REF_CTX_DIM]) {
    let h = h_last.len();
    if h == 0 {
        out.fill(0.0);
        return;
    }
    out[0] = 1.0;
    let mut sq = 0.0f32;
    for j in 0..REF_LATENT_DIM {
        let start = (j * h) / REF_LATENT_DIM;
        let end = (((j + 1) * h) / REF_LATENT_DIM).max(start + 1).min(h);
        let mut s = 0.0f32;
        for &v in &h_last[start..end] {
            s += v;
        }
        let m = s / (end - start) as f32;
        out[1 + j] = m;
        sq += m * m;
    }
    let inv_rms = 1.0f32 / (sq / REF_LATENT_DIM as f32 + 1e-6f32).sqrt();
    for v in &mut out[1..] {
        *v *= inv_rms;
    }
}

wire_enum! {
    pub enum Encoding {
        Symlog = "symlog",
        Raw = "raw",
        OneHot = "one_hot",
    }
}

impl Encoding {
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
    pub struct InputField ("input.field") {
        name: String,
        ty: FieldType,
        col: u32,
        width: u32,
        variants: Vec<String>,
        encoding: Encoding,
    }
}

wire_object! {
    pub struct InputSchema ("input.schema") {
        kinds: Vec<String>,
        fields: Vec<InputField>,
        dim: u32,
        emb_dim: u32,
        ref_slots: Vec<String>,
    }
}

impl InputSchema {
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
        validate_ref_slots(&self.ref_slots)?;
        Ok(())
    }
}

impl EventSchema {
    #[must_use]
    pub fn input_schema(&self) -> InputSchema {
        let mut col = 0u32;
        let fields = self
            .fields
            .iter()
            .filter(|f| f.ty != FieldType::Text && !f.is_target())
            .map(|f| {
                let x = InputField {
                    name: f.name.clone(),
                    ty: f.ty,
                    col,
                    width: f.width,
                    variants: f.variants.clone(),
                    encoding: Encoding::of(f.ty).unwrap_or(Encoding::Symlog),
                };
                col += f.width;
                x
            })
            .collect();
        let kinds = self
            .kinds
            .iter()
            .filter(|k| !self.is_target_kind(k))
            .cloned()
            .collect();
        InputSchema {
            kinds,
            fields,
            dim: col,
            emb_dim: self.emb_dim,
            ref_slots: self.ref_slots.clone(),
        }
    }
}

impl ProjectSpec {
    #[must_use]
    pub fn input_schema(&self) -> InputSchema {
        self.events.input_schema()
    }

    #[must_use]
    pub fn obs_mask(&self, input: &InputSchema) -> ObsMask {
        let mut decision = vec![Vec::new(); input.kinds.len()];
        for a in &self.acts {
            let Some(k) = input.kinds.iter().position(|x| *x == a.kind) else {
                continue;
            };
            decision[k].extend(
                input
                    .fields
                    .iter()
                    .filter(|f| f.name == a.field || a.factors.iter().any(|x| x.field == f.name))
                    .map(|f| f.col as usize..(f.col + f.width) as usize),
            );
        }
        ObsMask { decision }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ObsMask {
    pub decision: Vec<Vec<std::ops::Range<usize>>>,
}

impl ObsMask {
    pub fn apply(&self, input: &mut [f32], kind: u16, global: bool, act_mask: bool) {
        if !act_mask || global {
            return;
        }
        let n = input.len();
        for r in self.decision.get(usize::from(kind)).into_iter().flatten() {
            input[r.start.min(n)..r.end.min(n)].fill(0.0);
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.decision.iter().all(Vec::is_empty)
    }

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

    pub fn from_json(src: &str) -> Result<Self, String> {
        use crate::json::{parse, Value};
        fn arr<'a>(v: &'a Value, what: &str) -> Result<&'a [Value], String> {
            match v {
                Value::Arr(a) => Ok(a),
                _ => Err(format!("obs_mask: expected {what}, got {}", v.kind())),
            }
        }
        let bound = |v: &Value| match v {
            Value::Num(n) => n
                .parse::<usize>()
                .map_err(|_| format!("obs_mask: expected non-negative integer, got {n}")),
            _ => Err(format!("obs_mask: expected integer, got {}", v.kind())),
        };
        let root = parse(src).map_err(|e| format!("obs_mask: {e}"))?;
        let decision = arr(&root, "array")?
            .iter()
            .map(|kind| {
                arr(kind, "kind range array")?
                    .iter()
                    .map(|range| {
                        let p = arr(range, "[start, end]")?;
                        if p.len() != 2 {
                            return Err(format!(
                                "obs_mask: expected [start, end] of length 2, got {}",
                                p.len()
                            ));
                        }
                        let (s, e) = (bound(&p[0])?, bound(&p[1])?);
                        if s > e {
                            return Err(format!("obs_mask: range start {s} > end {e}"));
                        }
                        Ok(s..e)
                    })
                    .collect()
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self { decision })
    }
}

const NO_KIND: u16 = u16::MAX;
const NO_REF_SLOT: u8 = u8::MAX;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ColumnMap {
    runs: Vec<(u32, u32, u32)>,
    kinds: Vec<u16>,
    ref_slots: Vec<u8>,
    model_ref_slots: usize,
    dim: usize,
    text: bool,
}

impl ColumnMap {
    #[must_use]
    pub fn new(model: &InputSchema, tape: &EventSchema) -> Self {
        let mut pairs = Vec::new();
        for m in &model.fields {
            let Some(t) = tape.fields.iter().find(|t: &&FieldSpec| {
                t.name == m.name && t.ty == m.ty && Encoding::of(t.ty) == Some(m.encoding)
            }) else {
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
        let ref_slots = tape
            .ref_slots
            .iter()
            .map(|r| {
                model
                    .ref_slots
                    .iter()
                    .position(|x| x == r)
                    .and_then(|i| u8::try_from(i).ok())
                    .unwrap_or(NO_REF_SLOT)
            })
            .collect();
        Self {
            runs,
            kinds,
            ref_slots,
            model_ref_slots: model.ref_slots.len(),
            dim: model.dim as usize,
            text: model.emb_dim == tape.emb_dim,
        }
    }

    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.runs.len() == 1 && self.runs[0] == (0, 0, self.dim as u32)
    }

    #[inline]
    pub fn gather(&self, tape: &[f32], out: &mut [f32]) {
        let n = self.dim.min(out.len());
        let out = &mut out[..n];
        if self.is_identity() && tape.len() >= n {
            out.copy_from_slice(&tape[..n]);
            return;
        }
        out.fill(0.0);
        let t = tape.len();
        for &(s, c, len) in &self.runs {
            let (s, c, len) = (s as usize, c as usize, len as usize);
            let len = len.min(t.saturating_sub(s)).min(n.saturating_sub(c));
            out[c..c + len].copy_from_slice(&tape[s..s + len]);
        }
    }

    #[inline]
    #[must_use]
    pub fn kind(&self, tape_kind: u16) -> Option<u16> {
        self.kinds
            .get(usize::from(tape_kind))
            .copied()
            .filter(|k| *k != NO_KIND)
    }

    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub const fn text(&self) -> bool {
        self.text
    }

    #[inline]
    #[must_use]
    pub fn ref_slot(&self, tape_slot: u8) -> Option<u8> {
        self.ref_slots
            .get(usize::from(tape_slot))
            .copied()
            .filter(|&s| s != NO_REF_SLOT)
    }

    #[inline]
    #[must_use]
    pub const fn model_ref_slots(&self) -> usize {
        self.model_ref_slots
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

    #[test]
    fn ref_slots_pool_validation_and_name_mapping() {
        let mut out = [9.0f32; REF_CTX_DIM];
        pool_ref_latent(&[], &mut out);
        assert_eq!(out, [0.0; REF_CTX_DIM]);

        for h in [1usize, 8, 32, 64, 224] {
            let v: Vec<f32> = (0..h)
                .map(|i| ((i as f32 + 1.0) * 0.17).sin() * 2.5)
                .collect();
            pool_ref_latent(&v, &mut out);
            assert_eq!(out[0], 1.0, "presence bit for h={h}");
            let rms = (out[1..].iter().map(|x| x * x).sum::<f32>() / REF_LATENT_DIM as f32).sqrt();
            assert!((rms - 1.0).abs() < 1e-3, "rms={rms} for h={h}");
        }

        // Validation rules: <= 4, unique, non-empty [a-z0-9_]+.
        assert!(validate_ref_slots(&[]).is_ok());
        assert!(validate_ref_slots(&["global".into(), "wallet_1".into()]).is_ok());
        assert!(validate_ref_slots(&["a".into(), "b".into(), "c".into(), "d".into()]).is_ok());
        assert!(
            validate_ref_slots(&["a".into(), "b".into(), "c".into(), "d".into(), "e".into()])
                .is_err()
        );
        assert!(validate_ref_slots(&[String::new()]).is_err());
        assert!(validate_ref_slots(&["Wallet".into()]).is_err());
        assert!(validate_ref_slots(&["my-slot".into()]).is_err());
        assert!(validate_ref_slots(&["global".into(), "global".into()]).is_err());

        // Serialization omits empty ref_slots and round-trips non-empty.
        let mut s = asg_spec();
        assert!(!s.input_schema().to_json().contains("ref_slots"));
        s.events.ref_slots = vec!["global".into(), "wallet".into()];
        let model = s.input_schema();
        assert_eq!(InputSchema::from_json(&model.to_json()).unwrap(), model);

        // ColumnMap maps ref slots by name across reordered / added slots, and ignores them
        // when the champion has no ref_slots.
        let mut tape = asg_spec().events;
        tape.ref_slots = vec!["wallet".into(), "deployer".into(), "global".into()];
        let cm = ColumnMap::new(&model, &tape);
        assert_eq!(cm.model_ref_slots(), 2);
        assert_eq!(cm.ref_slot(0), Some(1)); // wallet -> 1
        assert_eq!(cm.ref_slot(1), None); // deployer -> unmapped
        assert_eq!(cm.ref_slot(2), Some(0)); // global -> 0
        assert_eq!(cm.ref_slot(3), None);

        let old_model = asg_spec().input_schema();
        let old_cm = ColumnMap::new(&old_model, &tape);
        assert_eq!(old_cm.model_ref_slots(), 0);
        assert_eq!(old_cm.ref_slot(0), None);
    }
}
