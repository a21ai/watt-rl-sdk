//! The project spec (`POST /v1/rl/specs`): everything Watt needs to label, train, evaluate
//! and promote a project's one model. Built by `watt_client::Project` from the derived
//! `Event` schema and the declared outcomes; no hyperparameters exist here.

use crate::field::{wire_enum, wire_object};
use crate::outcome::{Query, ValueType};

wire_enum! {
    pub enum FieldType {
        /// `symlog(x)` in one slot.
        Number = "number",
        /// One-hot over `variants`.
        Category = "category",
        /// Precomputed `i8` embedding (the tape's `emb`).
        Text = "text",
    }
}

wire_object! {
    /// One field of the derived event slot.
    pub struct FieldSpec ("spec.field") {
        name: String,
        ty: FieldType,
        /// First feature slot (Number, Category).
        slot: u32,
        /// Slots used (1 for Number, variant count for Category, embedding width for Text).
        width: u32,
        variants: Vec<String>,
    }
}

wire_object! {
    /// The derived event schema of a project's tape.
    pub struct EventSchema ("spec.schema") {
        /// Kind names; the tape's `stream_id` indexes this list.
        kinds: Vec<String>,
        fields: Vec<FieldSpec>,
        obs_dim: u32,
        emb_dim: u32,
        /// Hex hash of kinds + fields (changes when the encoding changes).
        schema_hash: String,
    }
}

wire_object! {
    /// A declared outcome: one model head.
    pub struct OutcomeDef ("spec.outcome") {
        name: String,
        /// [`Query`] text form.
        query: String,
    }
}

wire_object! {
    /// A declared action: one head with one output per choice, trained on the realized reward
    /// of the choice taken (recorded in the tape).
    pub struct ActDef ("spec.act") {
        name: String,
        /// Decision events: the kind whose `field` holds the choice taken.
        kind: String,
        field: String,
        choices: Vec<String>,
        /// Reward [`Query`] evaluated at the decision event.
        reward: String,
        /// Number field on the decision event holding the logging policy's probability of the
        /// choice taken (`None` = a deterministic hand rule, propensity 1). Needed for
        /// unbiased off-policy scoring of `choose()`.
        propensity: Option<String>,
    }
}

wire_object! {
    pub struct ProjectSpec ("spec") {
        schema: u32,
        project: String,
        model: String,
        events: EventSchema,
        outcomes: Vec<OutcomeDef>,
        acts: Vec<ActDef>,
        /// Per-event CPU latency budget (microseconds); sizes the backbone.
        latency_us: Option<u32>,
    }
}

impl ProjectSpec {
    /// Check names, queries and that every pattern refers to a declared kind and field.
    ///
    /// # Errors
    /// The first problem found.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        let err = |f: &str, m: String| crate::SchemaError::new("spec", f, m);
        if self.project.is_empty() || self.model.is_empty() {
            return Err(err("project", "project and model are required".into()));
        }
        if self.outcomes.is_empty() && self.acts.is_empty() {
            return Err(err(
                "outcomes",
                "declare at least one outcome or act".into(),
            ));
        }
        let kinds = &self.events.kinds;
        let check_pattern = |p: &crate::outcome::Pattern| -> Result<(), crate::SchemaError> {
            if !kinds.contains(&p.kind) {
                return Err(err("outcomes", format!("unknown event kind `{}`", p.kind)));
            }
            for pr in &p.preds {
                let Some(f) = self.events.fields.iter().find(|f| f.name == pr.field) else {
                    return Err(err("outcomes", format!("unknown field `{}`", pr.field)));
                };
                if f.ty == FieldType::Category && !f.variants.contains(&pr.value) {
                    return Err(err(
                        "outcomes",
                        format!("`{}` has no variant `{}`", f.name, pr.value),
                    ));
                }
            }
            Ok(())
        };
        let check_query = |q: &str| -> Result<Query, crate::SchemaError> {
            let q = Query::parse(q).map_err(|m| err("outcomes", m))?;
            match &q.measure {
                crate::outcome::Measure::Occurs { pattern, .. } => check_pattern(pattern)?,
                crate::outcome::Measure::Value { field, .. } => {
                    if !self
                        .events
                        .fields
                        .iter()
                        .any(|f| &f.name == field && f.ty == FieldType::Number)
                    {
                        return Err(err("outcomes", format!("`{field}` is not a number field")));
                    }
                }
            }
            if let crate::outcome::Window::Until(p) = &q.window {
                check_pattern(p)?;
            }
            for p in q.at.iter().chain(&q.unless) {
                check_pattern(p)?;
            }
            Ok(q)
        };
        let mut names: Vec<&str> = Vec::new();
        for o in &self.outcomes {
            check_query(&o.query)?;
            names.push(&o.name);
        }
        for a in &self.acts {
            check_query(&a.reward)?;
            if !kinds.contains(&a.kind) {
                return Err(err("acts", format!("unknown event kind `{}`", a.kind)));
            }
            let Some(f) = self.events.fields.iter().find(|f| f.name == a.field) else {
                return Err(err("acts", format!("unknown field `{}`", a.field)));
            };
            if f.ty != FieldType::Category || a.choices.iter().any(|c| !f.variants.contains(c)) {
                return Err(err(
                    "acts",
                    format!("`{}` choices must be variants of `{}`", a.name, a.field),
                ));
            }
            names.push(&a.name);
        }
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != names.len() {
            return Err(err(
                "outcomes",
                "outcome and act names must be unique".into(),
            ));
        }
        Ok(())
    }

    /// Head order of the model: outcomes then acts, as declared.
    #[must_use]
    pub fn head_names(&self) -> Vec<&str> {
        self.outcomes
            .iter()
            .map(|o| o.name.as_str())
            .chain(self.acts.iter().map(|a| a.name.as_str()))
            .collect()
    }

    /// Content id of the spec (`fnv1a` of its canonical JSON, hex).
    #[must_use]
    pub fn version_id(&self) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in self.to_json().bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        format!("{h:016x}")
    }
}

/// Derived lockbox metric of an outcome (higher is better for all of them).
#[must_use]
pub const fn derived_metric(t: ValueType) -> &'static str {
    match t {
        ValueType::Bool => "roc_auc",
        // Scored as negative MAE so every metric is higher-is-better.
        ValueType::Number => "neg_mae",
    }
}

wire_object! {
    /// One outcome's lockbox result in a job's `eval.json`.
    pub struct OutcomeEval ("eval.outcome") {
        name: String,
        /// [`derived_metric`] (higher is better).
        metric: String,
        /// Labelled lockbox rows scored.
        rows: u64,
        candidate: f64,
        /// The champion rescored on the same rows.
        champion: Option<f64>,
        /// The live decision path (hand rules / recorded actions) on the same rows.
        live: Option<f64>,
        /// Paired lower confidence bound of `candidate - max(champion, live)`.
        lcb: Option<f64>,
        leak_suspected: bool,
    }
}

wire_object! {
    /// What the eval stage of a Watt training job writes (`eval.json`); Mission Control writes
    /// the job's ledger rows and decides from it.
    pub struct JobEval ("eval.job") {
        schema: u32,
        project: String,
        model: String,
        job_id: String,
        run_id: String,
        spec_version: String,
        dataset_version: String,
        seed: u64,
        /// Recorded before the lockbox was released (invariant 4).
        model_sha256: String,
        champion_sha256: Option<String>,
        lockbox_version_id: String,
        outcomes: Vec<OutcomeEval>,
        /// Top confident-disagreement rows (`watt-rl audit`), an R2 artifact.
        disagreements: Option<crate::control::ArtifactRef>,
        /// For the meta-optimizer's ledger rows.
        hardware: Option<String>,
        gpu_minutes: Option<f64>,
        curve: Vec<crate::control::CurvePoint>,
    }
}

wire_enum! {
    pub enum DecisionKind {
        Promote = "promote",
        /// Beats everywhere but a confidence bound is not yet positive.
        Hold = "hold",
        Reject = "reject",
    }
}

/// [`decide`]'s verdict with one reason per failing outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub kind: DecisionKind,
    pub reasons: Vec<String>,
}

/// Promotion rule (invariant 5): **Promote** on a strict beat on every outcome over the better
/// of the rescored champion and the live path, with a positive LCB where computed; **Hold**
/// when every outcome beats but some LCB is not positive; otherwise **Reject**. A suspected
/// leak or a non-finite score rejects. With no champion and no live path (first model), any
/// finite score promotes.
#[must_use]
pub fn decide(eval: &JobEval) -> Decision {
    let mut reasons = Vec::new();
    let mut hold = false;
    if eval.outcomes.is_empty() {
        reasons.push("no outcomes scored".to_string());
    }
    for o in &eval.outcomes {
        let bar = match (o.champion, o.live) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        if o.leak_suspected {
            reasons.push(format!(
                "{}: leak suspected ({} = {})",
                o.name, o.metric, o.candidate
            ));
        } else if !o.candidate.is_finite() {
            reasons.push(format!("{}: no finite score", o.name));
        } else if let Some(b) = bar.filter(|b| o.candidate <= *b) {
            reasons.push(format!(
                "{}: {} {:.4} does not beat {:.4}",
                o.name, o.metric, o.candidate, b
            ));
        } else if o.lcb.is_some_and(|l| l <= 0.0) {
            hold = true;
            reasons.push(format!(
                "{}: LCB {:.4} not positive",
                o.name,
                o.lcb.unwrap_or(0.0)
            ));
        }
    }
    let kind = if reasons.is_empty() {
        DecisionKind::Promote
    } else if hold && reasons.iter().all(|r| r.contains("LCB")) {
        DecisionKind::Hold
    } else {
        DecisionKind::Reject
    };
    Decision { kind, reasons }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn asg_spec() -> ProjectSpec {
        let f = |name: &str, ty, slot, width, variants: &[&str]| FieldSpec {
            name: name.into(),
            ty,
            slot,
            width,
            variants: variants.iter().map(|s| (*s).to_string()).collect(),
        };
        ProjectSpec {
            schema: 1,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            events: EventSchema {
                kinds: ["Inbound", "Outbound", "JobBooked", "MarkedSpam", "Reply"]
                    .map(String::from)
                    .to_vec(),
                fields: vec![
                    f("channel", FieldType::Category, 0, 2, &["Sms", "Call"]),
                    f("amount", FieldType::Number, 2, 1, &[]),
                    f("body", FieldType::Text, 0, 128, &[]),
                ],
                obs_dim: 3,
                emb_dim: 128,
                schema_hash: "00ab".into(),
            },
            outcomes: vec![OutcomeDef {
                name: "measure_alert".into(),
                query: "occurs(JobBooked).within(7d).at(Inbound)".into(),
            }],
            acts: vec![ActDef {
                name: "missed_call_reply".into(),
                kind: "Outbound".into(),
                field: "channel".into(),
                choices: vec!["Sms".into(), "Call".into()],
                reward: "occurs(Reply).within(2h)".into(),
                propensity: None,
            }],
            latency_us: Some(5000),
        }
    }

    #[test]
    fn spec_validates_and_roundtrips() {
        let s = asg_spec();
        s.validate().unwrap();
        assert_eq!(ProjectSpec::from_json(&s.to_json()).unwrap(), s);
        assert_eq!(s.head_names(), vec!["measure_alert", "missed_call_reply"]);
        assert_eq!(s.version_id(), asg_spec().version_id());
        let mut bad = asg_spec();
        bad.outcomes[0].query = "occurs(Booked).within(7d)".into();
        assert!(bad
            .validate()
            .unwrap_err()
            .message
            .contains("unknown event kind"));
        let mut bad = asg_spec();
        bad.outcomes[0].query = "occurs(Inbound.where(channel==Fax)).within(7d)".into();
        assert!(bad.validate().unwrap_err().message.contains("no variant"));
        let mut bad = asg_spec();
        bad.acts[0].name = "measure_alert".into();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn decide_needs_a_strict_beat_everywhere() {
        let o = |name: &str, c: f64, ch: Option<f64>, l: Option<f64>| OutcomeEval {
            name: name.into(),
            metric: "roc_auc".into(),
            rows: 100,
            candidate: c,
            champion: ch,
            live: l,
            lcb: None,
            leak_suspected: false,
        };
        let ev = |outcomes: Vec<OutcomeEval>| JobEval {
            schema: 1,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            job_id: "j".into(),
            run_id: "r".into(),
            spec_version: "s".into(),
            dataset_version: "d".into(),
            seed: 1,
            model_sha256: "a".repeat(64),
            champion_sha256: None,
            lockbox_version_id: "asg-glass/Squeegee@0000".into(),
            outcomes,
            disagreements: None,
            hardware: Some("rtx4090".into()),
            gpu_minutes: Some(12.5),
            curve: Vec::new(),
        };
        let k = |outs: Vec<OutcomeEval>| decide(&ev(outs)).kind;
        assert_eq!(
            k(vec![o("a", 0.9, Some(0.8), Some(0.85))]),
            DecisionKind::Promote
        );
        assert_eq!(
            k(vec![o("a", 0.84, Some(0.8), Some(0.85))]),
            DecisionKind::Reject
        );
        assert_eq!(
            k(vec![o("a", 0.8, Some(0.8), None)]),
            DecisionKind::Reject,
            "ties lose"
        );
        assert_eq!(
            k(vec![
                o("a", 0.9, Some(0.8), None),
                o("b", 0.7, Some(0.75), None)
            ]),
            DecisionKind::Reject
        );
        assert_eq!(k(vec![o("a", f64::NAN, None, None)]), DecisionKind::Reject);
        assert_eq!(
            k(vec![o("a", 0.6, None, None)]),
            DecisionKind::Promote,
            "first model"
        );
        let mut held = o("a", 0.9, Some(0.8), None);
        held.lcb = Some(-0.01);
        assert_eq!(k(vec![held]), DecisionKind::Hold);
        let mut leak = o("a", 0.999, Some(0.8), None);
        leak.leak_suspected = true;
        let d = decide(&ev(vec![leak]));
        assert_eq!(d.kind, DecisionKind::Reject);
        assert!(d.reasons[0].contains("leak"));
        assert_eq!(k(vec![]), DecisionKind::Reject);
        let e = ev(vec![o("a", 0.9, Some(0.8), None)]);
        assert_eq!(JobEval::from_json(&e.to_json()).unwrap(), e);
    }
}
