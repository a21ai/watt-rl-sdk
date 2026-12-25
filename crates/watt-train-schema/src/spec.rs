//! Project spec (`POST /v1/rl/specs`): everything Watt needs to label, train, evaluate, and
//! promote a project's model.

use crate::field::{wire_enum, wire_object};
use crate::json::Value;
use crate::outcome::{Query, ValueType};

wire_enum! {
    pub enum FieldType {
        Number = "number",
        Category = "category",
        Text = "text",
        Bool = "bool",
    }
}

wire_object! {
    pub struct FieldSpec ("spec.field") {
        name: String,
        ty: FieldType,
        slot: u32,
        width: u32,
        variants: Vec<String>,
        target_only: Option<bool>,
    }
}

impl FieldSpec {
    #[must_use]
    pub fn is_target(&self) -> bool {
        self.target_only == Some(true)
    }
}

wire_object! {
    pub struct EventSchema ("spec.schema") {
        kinds: Vec<String>,
        fields: Vec<FieldSpec>,
        obs_dim: u32,
        emb_dim: u32,
        emb_model: Option<String>,
        schema_hash: String,
        ref_slots: Vec<String>,
        /// Optional event kinds that exist on the tape ONLY to score `Outcome` / `Act` / `Rank`
        /// labels and must NEVER be fed into the RNN (`Mind::observe` / `watt-train` / `dt_s`).
        /// Omitted when empty for zero `schema_hash` / `version_id` drift.
        target_only_kinds: Vec<String>,
    }
}

fn snake_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for (i, c) in s.chars().enumerate() {
        if c.is_ascii_uppercase() && i > 0 {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

fn names<'a>(xs: impl Iterator<Item = &'a str>) -> String {
    xs.map(|x| format!("`{x}`")).collect::<Vec<_>>().join(", ")
}

impl EventSchema {
    #[must_use]
    pub fn is_target_kind(&self, kind: &str) -> bool {
        !self.target_only_kinds.is_empty() && self.target_only_kinds.iter().any(|k| k == kind)
    }

    #[must_use]
    pub fn is_target_kind_id(&self, kind_id: u16) -> bool {
        !self.target_only_kinds.is_empty()
            && self
                .kinds
                .get(usize::from(kind_id))
                .is_some_and(|k| self.is_target_kind(k))
    }

    pub fn check_kind(&self, k: &str) -> Result<(), String> {
        if self.kinds.iter().any(|x| x == k) {
            return Ok(());
        }
        Err(format!(
            "unknown event kind `{k}` (kinds: {})",
            names(self.kinds.iter().map(String::as_str))
        ))
    }

    fn check_preds(&self, preds: &[crate::outcome::Pred]) -> Result<(), String> {
        use crate::outcome::{bool_value, Cmp};
        for p in preds {
            let Some(f) = self.fields.iter().find(|f| f.name == p.field) else {
                let valid = names(self.fields.iter().map(|f| f.name.as_str()));
                return Err(format!("unknown field `{}` (fields: {valid})", p.field));
            };
            let order = matches!(p.cmp, Cmp::Gt | Cmp::Lt);
            let n = &f.name;
            match f.ty {
                FieldType::Category if order || !f.variants.contains(&p.value) => {
                    let valid = names(f.variants.iter().map(String::as_str));
                    return Err(format!(
                        "`{n}` is a category field: filter with `.where_(\"{n}\", V)` for a \
                         variant V ({valid}), not `{p}`"
                    ));
                }
                FieldType::Bool if order || bool_value(&p.value).is_none() => {
                    return Err(format!(
                        "`{n}` is a bool field: filter with `.where_(\"{n}\", true)` or \
                         `false` (query text `{n}==true`), not `{p}`"
                    ));
                }
                FieldType::Number if p.value.parse::<f64>().is_err() => {
                    return Err(format!(
                        "`{n}` is a number field: filter with `.where_gt(\"{n}\", x)` / \
                         `.where_lt(\"{n}\", x)` (query text `{n}>x`), not `{p}`"
                    ));
                }
                FieldType::Text => return Err(format!("`{n}` is a text field: not filterable")),
                _ => {}
            }
        }
        Ok(())
    }

    fn check_pattern(&self, p: &crate::outcome::Pattern) -> Result<(), String> {
        self.check_kind(&p.kind)?;
        self.check_preds(&p.preds)
    }

    pub fn check_pattern_text(&self, s: &str) -> Result<crate::outcome::Pattern, String> {
        let p = crate::outcome::Pattern::parse(s.trim())?;
        self.check_pattern(&p)?;
        Ok(p)
    }

    pub fn check_query(&self, q: &str) -> Result<Query, String> {
        use crate::outcome::{Measure, Window};
        let q = Query::parse(q)?;
        match &q.measure {
            Measure::Occurs { pattern, .. } => self.check_pattern(pattern)?,
            Measure::Value {
                field, on, preds, ..
            } => {
                let numeric = |f: &&FieldSpec| matches!(f.ty, FieldType::Number | FieldType::Bool);
                if !self.fields.iter().filter(numeric).any(|f| f.name == *field) {
                    let valid = names(self.fields.iter().filter(numeric).map(|f| f.name.as_str()));
                    return Err(format!(
                        "`{field}` is not a number field (number fields: {valid})"
                    ));
                }
                if let Some(k) = on {
                    self.check_kind(k)?;
                }
                self.check_preds(preds)?;
            }
        }
        if let Window::Until(p) = &q.window {
            self.check_pattern(p)?;
        }
        for p in q.at.iter().chain(&q.unless) {
            self.check_pattern(p)?;
        }
        Ok(q)
    }
}

wire_object! {
    #[derive(Default)]
    pub struct OutcomeDef ("spec.outcome") {
        name: String,
        query: String,
        quantiles: Vec<f64>,
        live: Option<String>,
        scope: Option<Scope>,
        critical: Option<bool> [crate::field::is_false_opt],
    }
}

impl OutcomeDef {
    #[must_use]
    pub fn stream(&self) -> Scope {
        self.scope.unwrap_or_default()
    }

    #[must_use]
    pub const fn is_critical(&self) -> bool {
        matches!(self.critical, Some(true))
    }
}

wire_enum! {
    pub enum Scope (default Entity) {
        Entity = "entity",
        Group = "group",
        Global = "global",
    }
}

wire_object! {
    #[derive(Default)]
    pub struct FactorDef ("spec.factor") {
        field: String,
        choices: Vec<String>,
        propensity: Option<String>,
    }
}

wire_object! {
    #[derive(Default)]
    pub struct ActDef ("spec.act") {
        name: String,
        kind: String,
        field: String,
        choices: Vec<String>,
        factors: Vec<FactorDef>,
        reward: String,
        scope: Scope,
        propensity: Option<String>,
        critical: Option<bool> [crate::field::is_false_opt],
        /// Optional per-choice `#[watt(target)]` (`target_only: true`) scalar field names holding
        /// dense counterfactual rewards `[f32; choices]` (`""` = always masked/`NaN`). Omitted
        /// when empty for zero `schema_hash` / `version_id` drift.
        counterfactual_rewards: Vec<String>,
        /// Optional per-act LCB uncertainty weight (`mean - beta * std`, finite `>= 0.0`).
        /// Overrides `ProjectSpec.ensemble_beta` for this act head only; omitted when `None`
        /// for zero `schema_hash` / `version_id` drift.
        ensemble_beta: Option<f32>,
    }
}

pub const MAX_JOINT_CHOICES: u64 = 1 << u32::BITS;
const NARROW_JOINT_CHOICES: u64 = 1 << u16::BITS;
pub const WIDE_JOINT_INDEX: &str = "joint_index_u32";

impl ActDef {
    #[must_use]
    pub const fn is_critical(&self) -> bool {
        matches!(self.critical, Some(true))
    }
    /// Attach per-choice `#[watt(target)]` counterfactual reward field names (`""` = masked).
    #[must_use]
    pub fn counterfactual_rewards(
        mut self,
        fields: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Self {
        self.counterfactual_rewards = fields.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }
    /// Set a per-act LCB uncertainty weight (`mean - beta * std`, finite `>= 0.0`) overriding
    /// `ProjectSpec.ensemble_beta` for this act head.
    #[must_use]
    pub const fn ensemble_beta(mut self, beta: f32) -> Self {
        self.ensemble_beta = Some(beta);
        self
    }
    #[must_use]
    pub fn joint_choices(&self) -> Option<u64> {
        self.factors
            .iter()
            .try_fold(1u64, |n, f| n.checked_mul(f.choices.len() as u64))
    }

    fn all_choices(&self) -> impl Iterator<Item = &String> {
        self.choices
            .iter()
            .chain(self.factors.iter().flat_map(|f| &f.choices))
    }

    #[must_use]
    pub fn width(&self) -> usize {
        if self.factors.is_empty() {
            self.choices.len()
        } else {
            self.factors.iter().map(|f| f.choices.len()).sum()
        }
    }
}

wire_object! {
    #[derive(Default)]
    pub struct RankDef ("spec.rank") {
        name: String,
        decision: String,
        candidate: String,
        relevance: String,
        chosen: Option<String>,
        propensity: Option<String>,
    }
}

impl RankDef {
    #[must_use]
    pub const fn metric(&self) -> &'static str {
        if self.chosen.is_some() {
            "act_value"
        } else {
            RANK_METRIC
        }
    }
}

wire_object! {
    pub struct ParamPrior ("spec.param") {
        name: String,
        center: f64,
        lo: f64,
        hi: f64,
    }
}

wire_object! {
    #[derive(Default)]
    pub struct SimulatorDef ("spec.simulator") {
        name: String,
        reward_terms: Vec<String>,
        curriculum: Vec<ParamPrior>,
        kind: Option<String>,
        /// Optional ordered list of `Act` head names trained jointly by multi-head simulator PPO
        /// (`--sim-acts`; omitted when empty for zero `schema_hash` / `version_id` drift).
        acts: Vec<String>,
    }
}

impl SimulatorDef {
    /// Set the ordered `Act` head names driven jointly by the simulator (`--sim-acts`).
    #[must_use]
    pub fn acts(mut self, acts: &[&str]) -> Self {
        self.acts = acts.iter().map(|s| (*s).to_string()).collect();
        self
    }
}

pub const NDCG_K: usize = 10;
pub const RANK_METRIC: &str = "ndcg";
/// Maximum number of ensemble members supported on ONE `Mind` (`WTENS01`).
pub const MAX_ENSEMBLE: u8 = 8;

wire_object! {
    pub struct RowFormat ("spec.rows") {
        entities: Vec<String>,
        group: Option<String>,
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
        ranks: Vec<RankDef>,
        simulator: Option<SimulatorDef>,
        latency_us: Option<u32>,
        rows: Option<RowFormat>,
        explore_eps: Option<f64>,
        /// Optional target `WTENS01` ensemble size (`1..=MAX_ENSEMBLE`; `None` or `Some(1)` = single model).
        /// Omitted when `None` for zero `schema_hash` / `version_id` drift.
        ensemble_k: Option<u8>,
        /// Optional LCB uncertainty weight (`mean - beta * std`, finite `>= 0.0`; `None` = `0.0`).
        /// Omitted when `None` for zero `schema_hash` / `version_id` drift.
        ensemble_beta: Option<f32>,
    }
}

impl ProjectSpec {
    /// Configure native auto-`WTENS01` ensemble size (`1..=MAX_ENSEMBLE`) and LCB uncertainty
    /// weight (`mean - beta * std`, finite `>= 0.0`).
    #[must_use]
    pub const fn ensemble(mut self, k: u8, beta: f32) -> Self {
        self.ensemble_k = Some(k);
        self.ensemble_beta = Some(beta);
        self
    }

    /// Set native auto-`WTENS01` ensemble size (`1..=MAX_ENSEMBLE`).
    #[must_use]
    pub const fn ensemble_k(mut self, k: u8) -> Self {
        self.ensemble_k = Some(k);
        self
    }

    /// Set LCB uncertainty weight (`mean - beta * std`, finite `>= 0.0`).
    #[must_use]
    pub const fn ensemble_beta(mut self, beta: f32) -> Self {
        self.ensemble_beta = Some(beta);
        self
    }
}

fn expected(path: &str, what: &str, v: &Value) -> String {
    format!("{path}: expected {what}, got {}", v.kind())
}

fn has_dups(names: &[&str]) -> bool {
    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).any(|w| w[0] == w[1])
}

#[must_use]
pub fn capabilities_json() -> String {
    capabilities_json_with(&[])
}

#[must_use]
pub fn capabilities_json_with(features: &[&str]) -> String {
    let paths = crate::control::wire_paths();
    let wire: Vec<&str> = paths.iter().map(String::as_str).collect();
    let entries: [(&str, &[&str]); 11] = [
        ("spec", ProjectSpec::KEYS),
        ("spec.events", EventSchema::KEYS),
        ("spec.field", FieldSpec::KEYS),
        ("spec.outcome", OutcomeDef::KEYS),
        ("spec.act", ActDef::KEYS),
        ("spec.factor", FactorDef::KEYS),
        ("spec.rank", RankDef::KEYS),
        ("spec.simulator", SimulatorDef::KEYS),
        ("query_ops", crate::outcome::QUERY_OPS),
        ("features", features),
        ("wire_fields", &wire),
    ];
    let body: Vec<String> = entries
        .into_iter()
        .map(|(k, vs)| {
            let items: Vec<String> = vs.iter().map(|v| format!("\"{v}\"")).collect();
            format!("\"{k}\":[{}]", items.join(","))
        })
        .collect();
    format!("{{{}}}", body.join(","))
}

pub fn unsupported_by(spec_json: &str, capabilities: &str) -> Result<Vec<String>, String> {
    let spec = crate::json::parse(spec_json).map_err(|e| format!("spec: {e}"))?;
    let caps = crate::json::parse(capabilities).map_err(|e| format!("capabilities: {e}"))?;
    let Value::Obj(entries) = &caps else {
        return Err(expected("capabilities", "object", &caps));
    };
    let mut lists = Vec::with_capacity(entries.len());
    for (path, v) in entries {
        let Value::Arr(items) = v else {
            return Err(expected(&format!("capabilities.{path}"), "array", v));
        };
        let keys = items
            .iter()
            .map(|item| match item {
                Value::Str(k) => Ok(k.as_str()),
                _ => Err(expected(&format!("capabilities.{path}"), "strings", item)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        lists.push((path.as_str(), keys));
    }
    let mut w = Unsupported {
        lists,
        out: Vec::new(),
    };
    let top = w.object("spec", &spec)?;
    if let Some(events) = top.supported_val("events") {
        let ev = w.object("spec.events", events)?;
        if ev.supports("fields") {
            for f in w.array("spec.events.fields", ev.get("fields"))? {
                w.object("spec.field", f)?;
            }
        }
    }
    if top.supports("outcomes") {
        for o in w.array("spec.outcomes", top.get("outcomes"))? {
            let o = w.object("spec.outcome", o)?;
            w.query_ops(o.supported_val("query"));
        }
    }
    if top.supports("acts") {
        for a in w.array("spec.acts", top.get("acts"))? {
            let a = w.object("spec.act", a)?;
            w.query_ops(a.supported_val("reward"));
            if a.supports("factors") {
                let mut joint = 1u64;
                for f in w.array("spec.act.factors", a.get("factors"))? {
                    let f = w.object("spec.factor", f)?;
                    let n = match f.get("choices") {
                        Some(Value::Arr(c)) => c.len() as u64,
                        _ => 1,
                    };
                    joint = joint.saturating_mul(n);
                }
                if joint > NARROW_JOINT_CHOICES
                    && !w
                        .list("features")
                        .is_some_and(|f| f.contains(&WIDE_JOINT_INDEX))
                {
                    w.push(format!("features.{WIDE_JOINT_INDEX}"));
                }
            }
        }
    }
    if top.supports("ranks") {
        for r in w.array("spec.ranks", top.get("ranks"))? {
            let r = w.object("spec.rank", r)?;
            w.query_ops(r.supported_val("relevance"));
        }
    }
    if let Some(sim) = top
        .supported_val("simulator")
        .filter(|v| **v != Value::Null)
    {
        w.object("spec.simulator", sim)?;
    }
    Ok(w.out)
}

struct Unsupported<'c> {
    lists: Vec<(&'c str, Vec<&'c str>)>,
    out: Vec<String>,
}

struct Checked<'v> {
    fields: &'v [(String, Value)],
    supported: Option<Vec<&'v str>>,
}

impl<'v> Checked<'v> {
    fn get(&self, key: &str) -> Option<&'v Value> {
        self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn supports(&self, key: &str) -> bool {
        self.supported.as_ref().is_some_and(|s| s.contains(&key))
    }
    fn supported_val(&self, key: &str) -> Option<&'v Value> {
        self.supports(key).then(|| self.get(key)).flatten()
    }
}

impl Unsupported<'_> {
    fn push(&mut self, item: String) {
        if !self.out.contains(&item) {
            self.out.push(item);
        }
    }

    fn list(&self, path: &str) -> Option<&[&str]> {
        self.lists
            .iter()
            .find(|(p, _)| *p == path)
            .map(|(_, k)| k.as_slice())
    }

    fn object<'v>(&mut self, path: &str, v: &'v Value) -> Result<Checked<'v>, String> {
        let Value::Obj(fields) = v else {
            return Err(expected(path, "object", v));
        };
        let Some(keys) = self.list(path) else {
            self.push(path.to_string());
            return Ok(Checked {
                fields,
                supported: None,
            });
        };
        let mut supported = Vec::with_capacity(fields.len());
        let mut missing = Vec::new();
        for (k, _) in fields {
            if keys.contains(&k.as_str()) {
                supported.push(k.as_str());
            } else {
                missing.push(format!("{path}.{k}"));
            }
        }
        for m in missing {
            self.push(m);
        }
        Ok(Checked {
            fields,
            supported: Some(supported),
        })
    }

    fn array<'v>(&self, path: &str, v: Option<&'v Value>) -> Result<&'v [Value], String> {
        match v {
            None | Some(Value::Null) => Ok(&[]),
            Some(Value::Arr(items)) => Ok(items),
            Some(other) => Err(expected(path, "array", other)),
        }
    }

    fn query_ops(&mut self, q: Option<&Value>) {
        let Some(Value::Str(q)) = q else { return };
        let ops = self.list("query_ops");
        let b = q.as_bytes();
        let mut found = Vec::new();
        for (i, &c) in b.iter().enumerate() {
            if c != b'(' {
                continue;
            }
            let end = b[..i]
                .iter()
                .rposition(|x| !x.is_ascii_whitespace())
                .map_or(0, |p| p + 1);
            let start = b[..end]
                .iter()
                .rposition(|x| !(x.is_ascii_alphanumeric() || *x == b'_'))
                .map_or(0, |p| p + 1);
            if start == end {
                continue;
            }
            match ops {
                None => found.push("query_ops".to_string()),
                Some(ops) if !ops.contains(&&q[start..end]) => {
                    found.push(format!("query_ops.{}", &q[start..end]))
                }
                Some(_) => {}
            }
        }
        for f in found {
            self.push(f);
        }
    }
}

impl ProjectSpec {
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        let err = |f: &str, m: String| crate::SchemaError::new("spec", f, m);
        if self.project.is_empty() || self.model.is_empty() {
            return Err(err("project", "project and model are required".into()));
        }
        if self.outcomes.is_empty() && self.acts.is_empty() && self.ranks.is_empty() {
            return Err(err(
                "outcomes",
                "declare at least one outcome, act or rank".into(),
            ));
        }
        let field = |name: &str| self.events.fields.iter().find(|f| f.name == name);
        let typed = |name: &str, ty: FieldType| field(name).is_some_and(|f| f.ty == ty);
        let check_kind = |ctx: &str, k: &str| self.events.check_kind(k).map_err(|m| err(ctx, m));
        let check_query = |ctx: &str, name: &str, q: &str| {
            self.events
                .check_query(q)
                .map_err(|m| err(&format!("{ctx}[{name}]"), m))
        };
        let check_choices = |act: &str, f: &str, choices: &[String]| {
            let ok = !choices.is_empty()
                && field(f).is_some_and(|fs| {
                    fs.ty == FieldType::Category && choices.iter().all(|c| fs.variants.contains(c))
                });
            ok.then_some(()).ok_or_else(|| {
                err(
                    "acts",
                    format!("`{act}` choices must be variants of category field `{f}`"),
                )
            })
        };
        if !self.events.target_only_kinds.is_empty() {
            let toks: Vec<&str> = self
                .events
                .target_only_kinds
                .iter()
                .map(String::as_str)
                .collect();
            if toks.iter().any(|k| k.trim().is_empty()) || has_dups(&toks) {
                return Err(err(
                    "events.target_only_kinds",
                    "target_only_kinds must be non-empty and unique".into(),
                ));
            }
            for k in &self.events.target_only_kinds {
                self.events
                    .check_kind(k)
                    .map_err(|m| err("events.target_only_kinds", m))?;
            }
            if !self.events.kinds.is_empty()
                && self
                    .events
                    .kinds
                    .iter()
                    .all(|k| self.events.is_target_kind(k))
            {
                return Err(err(
                    "events.target_only_kinds",
                    "target_only_kinds cannot exclude every event kind".into(),
                ));
            }
        }
        let mut names = Vec::new();
        for o in &self.outcomes {
            let q = check_query("outcomes", &o.name, &o.query)?;
            let bad = |m: String| err(&format!("outcomes[{}]", o.name), m);
            if let Some(at) = &q.at {
                if self.events.is_target_kind(&at.kind) {
                    return Err(bad(format!(
                        "outcome trigger `.at({})` cannot be a target_only kind",
                        at.kind
                    )));
                }
            }
            let qs = &o.quantiles;
            if !qs.is_empty() && q.value_type() != ValueType::Number {
                return Err(bad("quantiles need a number outcome".into()));
            }
            if qs.iter().any(|q| !(*q > 0.0 && *q < 1.0)) || qs.windows(2).any(|w| w[0] >= w[1]) {
                return Err(bad(
                    "quantiles must be in (0, 1) and strictly increasing".into()
                ));
            }
            if o.scope == Some(Scope::Entity) {
                return Err(bad("scope `entity` is the default: omit it".into()));
            }
            if let Some(l) = o.live.as_deref().filter(|l| !typed(l, FieldType::Number)) {
                return Err(bad(format!("live field `{l}` must be a number field")));
            }
            names.push(o.name.as_str());
        }
        for a in &self.acts {
            check_query("acts", &a.name, &a.reward)?;
            check_kind("acts", &a.kind)?;
            if self.events.is_target_kind(&a.kind) {
                return Err(err(
                    "acts",
                    format!(
                        "`{}`: act kind `{}` cannot be a target_only kind",
                        a.name, a.kind
                    ),
                ));
            }
            if let Some(p) = a
                .propensity
                .as_deref()
                .filter(|p| !typed(p, FieldType::Number))
            {
                return Err(err(
                    "acts",
                    format!(
                        "`{}`: propensity field `{p}` must be a number field",
                        a.name
                    ),
                ));
            }
            if a.factors.is_empty() {
                check_choices(&a.name, &a.field, &a.choices)?;
            } else if !a.choices.is_empty() || !a.field.is_empty() {
                return Err(err(
                    "acts",
                    format!(
                        "`{}`: a factored act has no top-level field/choices",
                        a.name
                    ),
                ));
            } else {
                for f in &a.factors {
                    check_choices(&a.name, &f.field, &f.choices)?;
                    if let Some(p) = f
                        .propensity
                        .as_deref()
                        .filter(|p| !typed(p, FieldType::Number))
                    {
                        return Err(err(
                            "acts",
                            format!(
                                "`{}`: factor `{}` propensity field `{p}` must be a number field",
                                a.name, f.field
                            ),
                        ));
                    }
                    if a.propensity.is_some() && f.propensity.is_none() {
                        return Err(err(
                            "acts",
                            format!(
                                "`{}`: factored act sets `.propensity(..)` without factor `{}` \
                                 propensity (set `factor(..).propensity(..)` on every factor for \
                                 per-factor IPS, or omit act-level `.propensity(..)`)",
                                a.name, f.field
                            ),
                        ));
                    }
                }
                if a.joint_choices().is_none_or(|n| n > MAX_JOINT_CHOICES) {
                    return Err(err(
                        "acts",
                        format!(
                            "`{}`: the product of the factors' choice counts must be at most \
                             {MAX_JOINT_CHOICES} (the joint choice is one u32 index)",
                            a.name
                        ),
                    ));
                }
            }
            if let Some(b) = a.ensemble_beta.filter(|b| !b.is_finite() || *b < 0.0) {
                return Err(err(
                    "acts",
                    format!("`{}`: ensemble_beta {b} must be finite and >= 0.0", a.name),
                ));
            }
            if !a.counterfactual_rewards.is_empty() {
                if !a.factors.is_empty() {
                    return Err(err(
                        "acts",
                        format!(
                            "`{}`: counterfactual_rewards is only supported on unfactored acts",
                            a.name
                        ),
                    ));
                }
                if a.counterfactual_rewards.len() != a.choices.len() {
                    return Err(err(
                        "acts",
                        format!(
                            "`{}`: counterfactual_rewards len {} != choices len {}",
                            a.name,
                            a.counterfactual_rewards.len(),
                            a.choices.len()
                        ),
                    ));
                }
                for (c, cf_name) in a.counterfactual_rewards.iter().enumerate() {
                    if cf_name.is_empty() {
                        continue;
                    }
                    let Some(fs) = field(cf_name) else {
                        return Err(err(
                            "acts",
                            format!(
                                "`{}`: counterfactual_rewards[{c}] field `{cf_name}` does not exist in spec.events",
                                a.name
                            ),
                        ));
                    };
                    if fs.ty != FieldType::Number || fs.width != 1 {
                        return Err(err(
                            "acts",
                            format!(
                                "`{}`: counterfactual_rewards[{c}] field `{cf_name}` must be a scalar number field",
                                a.name
                            ),
                        ));
                    }
                    if !fs.is_target() {
                        return Err(err(
                            "acts",
                            format!(
                                "`{}`: counterfactual_rewards[{c}] field `{cf_name}` must be marked #[watt(target)] (target_only: true)",
                                a.name
                            ),
                        ));
                    }
                }
            }
            names.push(&a.name);
        }
        for r in &self.ranks {
            check_kind("ranks", &r.decision)?;
            check_kind("ranks", &r.candidate)?;
            if self.events.is_target_kind(&r.decision) {
                return Err(err(
                    "ranks",
                    format!(
                        "`{}`: rank decision kind `{}` cannot be a target_only kind",
                        r.name, r.decision
                    ),
                ));
            }
            if self.events.is_target_kind(&r.candidate) {
                return Err(err(
                    "ranks",
                    format!(
                        "`{}`: rank candidate kind `{}` cannot be a target_only kind",
                        r.name, r.candidate
                    ),
                ));
            }
            check_query("ranks", &r.name, &r.relevance)?;
            let bad = |m: String| err(&format!("ranks[{}]", r.name), m);
            if let Some(c) = r.chosen.as_deref().filter(|c| !typed(c, FieldType::Bool)) {
                return Err(bad(format!("chosen field `{c}` must be a bool field")));
            }
            if let Some(p) = &r.propensity {
                if r.chosen.is_none() {
                    return Err(bad("propensity needs a chosen field".into()));
                }
                if !typed(p, FieldType::Number) {
                    return Err(bad(format!(
                        "propensity field `{p}` must be a number field"
                    )));
                }
            }
            names.push(&r.name);
        }
        if let Some(sim) = &self.simulator {
            if sim.name.is_empty() {
                return Err(err("simulator", "a simulator needs a name".into()));
            }
            if self.acts.is_empty() {
                return Err(err(
                    "simulator",
                    "a simulator responds to acts: declare at least one".into(),
                ));
            }
            if let Some(kind) = &sim.kind {
                self.events
                    .check_kind(kind)
                    .map_err(|m| err("simulator", m))?;
                if !self.acts.iter().any(|a| a.kind == *kind) {
                    return Err(err(
                        "simulator",
                        format!("simulator kind `{kind}` has no act deciding at it"),
                    ));
                }
            }
            if !sim.acts.is_empty() {
                let act_names: Vec<&str> = sim.acts.iter().map(String::as_str).collect();
                if act_names.iter().any(|a| a.trim().is_empty()) || has_dups(&act_names) {
                    return Err(err(
                        "simulator",
                        "simulator acts must be non-empty and unique".into(),
                    ));
                }
                for a in &sim.acts {
                    if !self.acts.iter().any(|d| d.name == *a) {
                        return Err(err(
                            "simulator",
                            format!("simulator act `{a}` is not declared in spec.acts"),
                        ));
                    }
                }
            }
            let terms: Vec<&str> = sim
                .reward_terms
                .iter()
                .map(String::as_str)
                .chain(sim.curriculum.iter().map(|p| p.name.as_str()))
                .collect();
            if terms.iter().any(|t| t.is_empty()) || has_dups(&terms) {
                return Err(err(
                    "simulator",
                    "reward terms and parameters need unique names".into(),
                ));
            }
            if let Some(p) = sim
                .curriculum
                .iter()
                .find(|p| !(p.lo < p.hi && p.lo <= p.center && p.center <= p.hi))
            {
                return Err(err(
                    "simulator",
                    format!("`{}`: need lo <= center <= hi and lo < hi", p.name),
                ));
            }
        }
        if has_dups(&names) {
            return Err(err(
                "outcomes",
                "outcome, act and rank names must be unique".into(),
            ));
        }
        if let Some(e) = self.explore_eps.filter(|e| !(0.0..=1.0).contains(e)) {
            return Err(err("explore_eps", format!("{e} is not in 0..=1")));
        }
        if let Some(k) = self.ensemble_k.filter(|&k| k == 0 || k > MAX_ENSEMBLE) {
            return Err(err(
                "ensemble_k",
                format!("{k} is not in 1..={MAX_ENSEMBLE}"),
            ));
        }
        if let Some(b) = self.ensemble_beta.filter(|b| !b.is_finite() || *b < 0.0) {
            return Err(err(
                "ensemble_beta",
                format!("{b} must be finite and >= 0.0"),
            ));
        }
        if let Some(r) = &self.rows {
            let keys: Vec<&str> = r
                .entities
                .iter()
                .map(String::as_str)
                .chain(r.group.as_deref())
                .collect();
            let bad_key =
                |k: &&str| k.is_empty() || *k == "kind" || *k == "ts_ms" || field(k).is_some();
            if r.entities.is_empty() || keys.iter().any(bad_key) || has_dups(&keys) {
                return Err(err(
                    "rows",
                    "entity and group keys: at least one entity, unique, non-empty, not `kind`, `ts_ms` or a field name"
                        .into(),
                ));
            }
        }
        if let Some(f) = self
            .events
            .fields
            .iter()
            .find(|f| f.target_only == Some(false))
        {
            return Err(err(
                "events",
                format!(
                    "field `{}`: target_only false is the default: omit it",
                    f.name
                ),
            ));
        }
        crate::input::validate_ref_slots(&self.events.ref_slots)
            .map_err(|m| err("events.ref_slots", m))?;
        Ok(())
    }

    #[must_use]
    pub fn manifest(&self, sdk_version: &str) -> crate::control::CapabilityManifest {
        use crate::control::{CapabilityEntry, CapabilityManifest, CapabilityMode, Direction};
        let head = |name: &str| {
            if let Some(o) = self.outcomes.iter().find(|o| o.name == name) {
                return match Query::parse(&o.query).map(|q| q.value_type()) {
                    Ok(ValueType::Number) => ("outcome", derived_metric(ValueType::Number), 0.0),
                    _ => ("outcome", derived_metric(ValueType::Bool), 0.5),
                };
            }
            if self.acts.iter().any(|a| a.name == name) {
                return ("act", "act_value", 0.0);
            }
            let r = self.ranks.iter().find(|r| r.name == name);
            ("rank", r.map_or(RANK_METRIC, RankDef::metric), 0.0)
        };
        let capabilities = self
            .head_names()
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                let (kind, metric, anchor) = head(name);
                CapabilityEntry {
                    id: name.to_string(),
                    kind: kind.into(),
                    write_flag: format!("ARM_{}", name.to_ascii_uppercase()),
                    head: Some(name.to_string()),
                    metric: Some(metric.to_string()),
                    direction: Direction::HigherIsBetter,
                    anchor,
                    primary: i == 0,
                    mode: CapabilityMode::Shadow,
                }
            })
            .collect();
        CapabilityManifest {
            schema: crate::control::WIRE_SCHEMA_VERSION,
            project: self.project.clone(),
            model: self.model.clone(),
            display_name: None,
            sdk_version: sdk_version.to_string(),
            capabilities,
        }
    }

    #[must_use]
    pub fn head_names(&self) -> Vec<&str> {
        self.outcomes
            .iter()
            .map(|o| o.name.as_str())
            .chain(self.acts.iter().map(|a| a.name.as_str()))
            .chain(self.ranks.iter().map(|r| r.name.as_str()))
            .collect()
    }

    /// Names of all outcome and act heads marked `critical: Some(true)`.
    #[must_use]
    pub fn critical_heads(&self) -> Vec<&str> {
        self.outcomes
            .iter()
            .filter(|o| o.is_critical())
            .map(|o| o.name.as_str())
            .chain(
                self.acts
                    .iter()
                    .filter(|a| a.is_critical())
                    .map(|a| a.name.as_str()),
            )
            .collect()
    }

    /// True when every head shared by name between `self` (e.g. champion spec) and `other`
    /// (e.g. candidate spec) has identical target/action/reward semantics. Purely additive
    /// input columns or newly added heads remain compatible; changed `Act` reward/choices or
    /// `Outcome` queries return `false` so distillation from a semantically incompatible
    /// champion is skipped.
    #[must_use]
    pub fn head_semantics_compatible(&self, other: &Self) -> bool {
        let mut any_shared = false;
        for o in &other.outcomes {
            if let Some(prev) = self.outcomes.iter().find(|p| p.name == o.name) {
                any_shared = true;
                if prev.query != o.query || prev.quantiles != o.quantiles || prev.scope != o.scope {
                    return false;
                }
            }
        }
        for a in &other.acts {
            if let Some(prev) = self.acts.iter().find(|p| p.name == a.name) {
                any_shared = true;
                let factors_same = prev.factors.len() == a.factors.len()
                    && prev
                        .factors
                        .iter()
                        .zip(&a.factors)
                        .all(|(x, y)| x.field == y.field && x.choices == y.choices);
                if prev.kind != a.kind
                    || prev.field != a.field
                    || prev.choices != a.choices
                    || !factors_same
                    || prev.reward != a.reward
                    || prev.scope != a.scope
                {
                    return false;
                }
            }
        }
        for r in &other.ranks {
            if let Some(prev) = self.ranks.iter().find(|p| p.name == r.name) {
                any_shared = true;
                if prev.decision != r.decision
                    || prev.candidate != r.candidate
                    || prev.relevance != r.relevance
                    || prev.chosen != r.chosen
                {
                    return false;
                }
            }
        }
        any_shared
    }

    /// Stable 64-bit hex fingerprint of all declared heads' semantics (ignoring input columns).
    #[must_use]
    pub fn head_semantics_hash(&self) -> String {
        let mut buf = String::new();
        for o in &self.outcomes {
            buf.push_str("O:");
            buf.push_str(&o.name);
            buf.push('|');
            buf.push_str(&o.query);
            buf.push('|');
            for q in &o.quantiles {
                buf.push_str(&q.to_bits().to_string());
                buf.push(',');
            }
            buf.push('|');
            buf.push_str(o.stream().as_str());
            buf.push('\n');
        }
        for a in &self.acts {
            buf.push_str("A:");
            buf.push_str(&a.name);
            buf.push('|');
            buf.push_str(&a.kind);
            buf.push('|');
            buf.push_str(&a.field);
            buf.push('|');
            buf.push_str(&a.choices.join(","));
            buf.push('|');
            for f in &a.factors {
                buf.push_str(&f.field);
                buf.push('=');
                buf.push_str(&f.choices.join(","));
                buf.push(';');
            }
            buf.push('|');
            buf.push_str(&a.reward);
            buf.push('|');
            buf.push_str(a.scope.as_str());
            buf.push('\n');
        }
        for r in &self.ranks {
            buf.push_str("R:");
            buf.push_str(&r.name);
            buf.push('|');
            buf.push_str(&r.decision);
            buf.push('|');
            buf.push_str(&r.candidate);
            buf.push('|');
            buf.push_str(&r.relevance);
            buf.push('|');
            buf.push_str(r.chosen.as_deref().unwrap_or(""));
            buf.push('\n');
        }
        format!("{:016x}", crate::hash::fnv1a_64(buf.as_bytes()))
    }

    #[must_use]
    pub fn has_act_teacher(&self) -> bool {
        self.acts.iter().flat_map(ActDef::all_choices).any(|c| {
            let p = format!("p_{}", snake_case(c));
            self.events.fields.iter().any(|f| f.name == p)
        })
    }

    #[must_use]
    pub fn target_warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut check = |name: &str, why: String| {
            if self
                .events
                .fields
                .iter()
                .any(|f| f.name == name && !f.is_target())
            {
                let msg =
                    format!("field `{name}` ({why}) is a model input: mark it #[watt(target)]");
                if !out.contains(&msg) {
                    out.push(msg);
                }
            }
        };
        for a in &self.acts {
            if let Some(p) = &a.propensity {
                check(p, format!("act `{}` propensity", a.name));
            }
            for f in &a.factors {
                if let Some(p) = &f.propensity {
                    check(p, format!("act `{}` factor propensity", a.name));
                }
            }
            for c in a.all_choices() {
                check(
                    &format!("p_{}", snake_case(c)),
                    format!("act `{}` logged policy output", a.name),
                );
            }
        }
        for r in &self.ranks {
            for (f, what) in [(&r.chosen, "chosen"), (&r.propensity, "propensity")] {
                if let Some(f) = f {
                    check(f, format!("rank `{}` {what}", r.name));
                }
            }
        }
        out
    }

    #[must_use]
    pub fn version_id(&self) -> String {
        format!("{:016x}", crate::hash::fnv1a_64(self.to_json().as_bytes()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadMap {
    pub shared: Vec<Option<usize>>,
    pub added: Vec<String>,
    pub dropped: Vec<String>,
}

impl HeadMap {
    #[must_use]
    pub fn unchanged(&self) -> bool {
        self.added.is_empty() && self.dropped.is_empty()
    }
}

#[derive(Debug, PartialEq, Eq)]
enum HeadSig<'a> {
    Outcome(Option<ValueType>, Scope),
    Act(Vec<&'a [String]>),
    Rank(Option<&'a str>),
}

impl ProjectSpec {
    fn head_sigs(&self) -> Vec<(&str, HeadSig<'_>)> {
        let outcomes = self.outcomes.iter().map(|o| {
            (
                o.name.as_str(),
                HeadSig::Outcome(
                    Query::parse(&o.query).ok().map(|q| q.value_type()),
                    o.stream(),
                ),
            )
        });
        let acts = self.acts.iter().map(|a| {
            let c = if a.factors.is_empty() {
                vec![a.choices.as_slice()]
            } else {
                a.factors.iter().map(|f| f.choices.as_slice()).collect()
            };
            (a.name.as_str(), HeadSig::Act(c))
        });
        let ranks = self
            .ranks
            .iter()
            .map(|r| (r.name.as_str(), HeadSig::Rank(r.chosen.as_deref())));
        outcomes.chain(acts).chain(ranks).collect()
    }
}

#[must_use]
pub fn head_map(champion: &ProjectSpec, candidate: &ProjectSpec) -> HeadMap {
    let (old, new) = (champion.head_sigs(), candidate.head_sigs());
    let shared: Vec<Option<usize>> = new
        .iter()
        .map(|(n, s)| {
            (!matches!(s, HeadSig::Outcome(None, _)))
                .then(|| old.iter().position(|(m, t)| m == n && t == s))
                .flatten()
        })
        .collect();
    let added = new
        .iter()
        .zip(&shared)
        .filter(|(_, j)| j.is_none())
        .map(|((n, _), _)| (*n).to_string())
        .collect();
    let dropped = old
        .iter()
        .enumerate()
        .filter(|(j, _)| !shared.contains(&Some(*j)))
        .map(|(_, (n, _))| (*n).to_string())
        .collect();
    HeadMap {
        shared,
        added,
        dropped,
    }
}

#[must_use]
pub const fn derived_metric(t: ValueType) -> &'static str {
    match t {
        ValueType::Bool => "roc_auc",
        ValueType::Number => "neg_mae",
    }
}

wire_object! {
    #[derive(Default)]
    pub struct OutcomeEval ("eval.outcome") {
        name: String,
        metric: String,
        rows: u64,
        positives: Option<u64>,
        candidate: f64,
        champion: Option<f64>,
        live: Option<f64>,
        origins: Vec<RollingOrigin>,
        ess: Vec<f64>,
        support: Vec<f64>,
        marginal: Option<f64>,
        /// Optional per-action greedy pick counts of the candidate policy on the lockbox
        /// (`Act` heads only; omitted when empty for zero wire drift).
        cand_action_counts: Vec<u64>,
        /// Optional per-action greedy pick counts of the incumbent champion on the lockbox
        /// (`Act` heads only; omitted when empty for zero wire drift).
        champ_action_counts: Vec<u64>,
    }
}

impl OutcomeEval {
    /// True when `cand_action_counts` is populated (`>= 2` actions, `sum > 0`) and the candidate
    /// collapsed onto a single action (e.g. `Always-Skip` / `Always-Hold` with `0` non-default picks).
    #[must_use]
    pub fn is_collapsed_act(&self) -> bool {
        self.cand_action_counts.len() >= 2
            && self.cand_action_counts.iter().copied().sum::<u64>() > 0
            && self.cand_action_counts.iter().filter(|&&c| c > 0).count() <= 1
    }
}

wire_object! {
    #[derive(Default)]
    pub struct ImportanceSums ("eval.importance_sums") {
        n: u64,
        sw: f64,
        sw2: f64,
        swr: f64,
        unsupported: u64,
        /// Optional Doubly-Robust direct-method sum `Σ q_hat(s, pi(s))`. Omitted when pure SNIPS.
        dm_sum: Option<f64>,
        /// Optional Doubly-Robust weighted residual sum `Σ w * (r - q_hat(s, a))`. Omitted when pure SNIPS.
        sw_res: Option<f64>,
    }
}

impl ImportanceSums {
    #[must_use]
    pub fn ess(&self) -> f64 {
        if self.sw2 > 0.0 {
            self.sw * self.sw / self.sw2
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn support(&self) -> f64 {
        1.0 - self.unsupported as f64 / self.n as f64
    }

    #[must_use]
    pub fn add(&self, o: &Self) -> Self {
        let sum_opt = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(x), Some(y)) => Some(x + y),
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            (None, None) => None,
        };
        Self {
            n: self.n + o.n,
            sw: self.sw + o.sw,
            sw2: self.sw2 + o.sw2,
            swr: self.swr + o.swr,
            unsupported: self.unsupported + o.unsupported,
            dm_sum: sum_opt(self.dm_sum, o.dm_sum),
            sw_res: sum_opt(self.sw_res, o.sw_res),
        }
    }

    /// Pooled SNDR estimate when DR sums are present, else pure SNIPS (`swr / sw`).
    #[must_use]
    pub fn value(&self) -> f64 {
        if let (Some(dm), Some(res)) = (self.dm_sum, self.sw_res) {
            if self.n > 0 && self.sw > 0.0 {
                return dm / self.n as f64 + res / self.sw;
            }
        }
        if self.sw > 0.0 {
            self.swr / self.sw
        } else {
            f64::NAN
        }
    }
}

wire_object! {
    #[derive(Default)]
    pub struct RollingOrigin ("eval.rolling_origin") {
        origin_ms: i64,
        rows: u64,
        candidate: f64,
        champion: Option<f64>,
        live: Option<f64>,
        candidate_is: Vec<ImportanceSums>,
        champion_is: Vec<ImportanceSums>,
        live_is: Vec<ImportanceSums>,
        reward_min: Option<f64>,
        reward_max: Option<f64>,
    }
}

wire_object! {
    pub struct JobEval ("eval.job") {
        schema: u32,
        project: String,
        model: String,
        job_id: String,
        run_id: String,
        spec_version: String,
        dataset_version: String,
        seed: u64,
        model_sha256: String,
        champion_sha256: Option<String>,
        lockbox_version_id: String,
        outcomes: Vec<OutcomeEval>,
        disagreements: Option<crate::control::ArtifactRef>,
        hardware: Option<String>,
        gpu_minutes: Option<f64>,
        curve: Vec<crate::control::CurvePoint>,
        candidate: Option<String>,
        teacher: Option<String>,
        champion_cutoff_ms: Option<i64>,
        champion_heads: Option<Vec<String>>,
        lineage_cutoff_ms: Option<i64>,
        teacher_model: Option<String>,
    }
}

wire_enum! {
    pub enum DecisionKind {
        Promote = "promote",
        Hold = "hold",
        Reject = "reject",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub kind: DecisionKind,
    pub reasons: Vec<String>,
}

wire_object! {
    pub struct DisagreementRow ("eval.disagreement") {
        event_ref: String,
        entity: u64,
        ts_ms: i64,
        label: f64,
        score: f64,
        confidence: f64,
    }
}

wire_object! {
    pub struct EvalDisagreements ("eval.disagreements") {
        head: String,
        rows: Vec<DisagreementRow>,
    }
}

wire_object! {
    pub struct JobDisagreements ("eval.job_disagreements") {
        schema: u32,
        job_id: String,
        heads: Vec<EvalDisagreements>,
        candidate: Option<String>,
    }
}

pub const MAX_DISAGREEMENTS: usize = 200;

#[must_use]
pub fn disagreement(r: &DisagreementRow) -> f64 {
    let d = (r.score - r.label).abs() * r.confidence;
    if d.is_finite() {
        d
    } else {
        f64::NEG_INFINITY
    }
}

#[must_use]
pub fn top_disagreements(
    head: &str,
    mut rows: Vec<DisagreementRow>,
    n: usize,
) -> EvalDisagreements {
    rows.sort_by(|a, b| disagreement(b).total_cmp(&disagreement(a)));
    rows.truncate(n.min(MAX_DISAGREEMENTS));
    EvalDisagreements {
        head: head.to_string(),
        rows,
    }
}

pub use crate::rolling::{decide, one_promotion_per_sweep};

pub const SWEEP_RUNNER_UP_REASON: &str = "a better candidate of the same sweep promoted";
pub const BOOTSTRAP_REASON: &str = "bootstrap: first champion (no incumbent)";

#[must_use]
pub fn bootstrap(evals: &[JobEval]) -> Option<(usize, Decision)> {
    if evals
        .iter()
        .any(|e| e.champion_sha256.is_some() || e.outcomes.iter().any(|o| o.champion.is_some()))
    {
        return None;
    }
    let best = evals
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            e.outcomes
                .first()
                .filter(|p| p.candidate.is_finite())
                .map(|p| (i, p.candidate))
        })
        .max_by(|(i, a), (j, b)| {
            a.total_cmp(b)
                .then_with(|| evals[*j].job_id.cmp(&evals[*i].job_id))
                .then_with(|| evals[*j].candidate.cmp(&evals[*i].candidate))
        })?
        .0;
    Some((
        best,
        Decision {
            kind: DecisionKind::Promote,
            reasons: vec![BOOTSTRAP_REASON.to_string()],
        },
    ))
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
            target_only: None,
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
                emb_model: None,
                schema_hash: "00ab".into(),
                ref_slots: Vec::new(),
                target_only_kinds: Vec::new(),
            },
            outcomes: vec![OutcomeDef {
                name: "measure_alert".into(),
                query: "occurs(JobBooked).within(7d).at(Inbound)".into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
                critical: None,
            }],
            acts: vec![ActDef {
                name: "missed_call_reply".into(),
                kind: "Outbound".into(),
                field: "channel".into(),
                choices: vec!["Sms".into(), "Call".into()],
                factors: Vec::new(),
                reward: "occurs(Reply).within(2h)".into(),
                scope: Scope::Entity,
                propensity: None,
                critical: None,
                counterfactual_rewards: Vec::new(),
                ensemble_beta: None,
            }],
            ranks: Vec::new(),
            simulator: None,
            latency_us: Some(5000),
            rows: None,
            explore_eps: None,
            ensemble_k: None,
            ensemble_beta: None,
        }
    }

    #[test]
    fn explore_eps_and_rows_are_omitted_when_unset_and_validated() {
        let mut s = asg_spec();
        let (json, id) = (s.to_json(), s.version_id());
        assert!(
            !json.contains("explore_eps") && !json.contains("rows"),
            "{json}"
        );
        s.explore_eps = Some(0.05);
        s.rows = Some(RowFormat {
            entities: vec!["thread".into()],
            group: Some("channel_id".into()),
        });
        s.validate().unwrap();
        assert_ne!(s.version_id(), id);
        assert_eq!(ProjectSpec::from_json(&s.to_json()).unwrap(), s);
        for eps in [-0.1, 1.5, f64::NAN] {
            s.explore_eps = Some(eps);
            assert!(s.validate().is_err(), "{eps}");
        }
        s.explore_eps = Some(1.0);
        s.validate().unwrap();
        for (entities, group) in [
            (vec![], None),
            (vec!["kind"], None),
            (vec!["amount"], None),
            (vec!["a", "a"], None),
            (vec!["a"], Some("a")),
        ] {
            s.rows = Some(RowFormat {
                entities: entities.into_iter().map(String::from).collect(),
                group: group.map(String::from),
            });
            assert!(s.validate().is_err(), "{:?}", s.rows);
        }
    }

    #[test]
    fn bool_fields_take_true_false_predicates_and_rate_values() {
        use crate::outcome::EventAccess;
        let mut s = asg_spec();
        s.events.fields.push(FieldSpec {
            name: "urgent".into(),
            ty: FieldType::Bool,
            slot: 3,
            width: 1,
            variants: Vec::new(),
            target_only: None,
        });
        s.events.obs_dim = 4;
        s.outcomes[0].query = "occurs(JobBooked).within(7d).at(Inbound.where(urgent==true))".into();
        s.validate().unwrap();
        assert!(s.to_json().contains(r#""ty":"bool""#));
        assert_eq!(ProjectSpec::from_json(&s.to_json()).unwrap(), s);
        s.outcomes[0].query = "value(urgent).mean().over(7d).at(Inbound)".into();
        s.validate().unwrap();
        s.outcomes[0].query = "occurs(JobBooked).within(7d).at(Inbound.where(urgent==yes))".into();
        assert!(s.validate().is_err());
        let q = "occurs(Inbound).where_gt(urgent, 0).within(1d)";
        assert!(s
            .events
            .check_query(q)
            .unwrap_err()
            .contains("`urgent` is a bool field"));
        let q =
            "value(amount).on(Inbound).where_(urgent, true).where_gt(amount, 2).mean().over(1d)";
        s.events.check_query(q).unwrap();
        // The slot view reads the raw 0/1 (no symexp) and matches `==true`.
        let feats = [1.0, 0.0, 0.0, 1.0];
        let ev = crate::score::SlotEvent {
            schema: &s.events,
            kind: 0,
            ts_ms: 0,
            features: &feats,
        };
        assert_eq!(ev.number("urgent"), Some(1.0));
        let p = crate::outcome::Pattern::parse("Inbound.where(urgent==true)").unwrap();
        assert!(p.matches(&ev));
        let p = crate::outcome::Pattern::parse("Inbound.where(urgent==false)").unwrap();
        assert!(!p.matches(&ev));
    }

    /// One check for the build and `watt-rl outcome try`; errors name the head and list the
    /// valid names.
    #[test]
    fn bad_queries_fail_at_spec_time_naming_the_head_and_the_valid_names() {
        let msg = |q: &str| {
            let mut s = asg_spec();
            s.outcomes[0].query = q.into();
            let e = s.validate().unwrap_err().to_string();
            assert_eq!(
                s.events.check_query(q).unwrap_err(),
                e.split_once(": ").unwrap().1
            );
            e
        };
        for (q, want) in [
            ("occurs(Bokked).within(7d)", "spec.outcomes[measure_alert]: unknown event kind `Bokked` (kinds: `Inbound`, `Outbound`"),
            ("occurs(Inbound).where_gt(nope, 1).within(1d)", "unknown field `nope` (fields: `channel`, `amount`, `body`)"),
            ("occurs(Inbound.where(channel==Fax)).within(7d)", "`channel` is a category field: filter with `.where_(\"channel\", V)` for a variant V (`Sms`, `Call`), not `channel==Fax`"),
            ("occurs(Inbound).where_gt(channel, 1).within(1d)", "not `channel>1`"),
            ("occurs(Inbound).where_(amount, true).within(1d)", "`amount` is a number field"),
            ("occurs(Inbound).where_(body, x).within(1d)", "`body` is a text field"),
            ("value(channel).sum().over(1d)", "`channel` is not a number field (number fields: `amount`)"),
            ("value(amount).on(Nope).sum().over(1d)", "unknown event kind `Nope`"),
            ("value(amount).where_(channel, Fax).sum().over(1d)", "not `channel==Fax`"),
        ] {
            assert!(msg(q).contains(want), "{q}: {}", msg(q));
        }
        let mut s = asg_spec();
        s.acts[0].reward = "occurs(Nope).within(1d)".into();
        assert!(s
            .validate()
            .unwrap_err()
            .to_string()
            .starts_with("spec.acts[missed_call_reply]: "));
    }

    #[test]
    fn spec_validates_and_roundtrips() {
        let s = asg_spec();
        s.validate().unwrap();
        let m = s.manifest("test");
        m.validate().unwrap();
        assert_eq!(m.capabilities.len(), s.head_names().len());
        assert!(m.capabilities[0].primary);
        let kinds: Vec<&str> = m.capabilities.iter().map(|c| c.kind.as_str()).collect();
        assert_eq!(
            kinds,
            ["outcome", "act"],
            "the manifest carries each head's kind"
        );
        assert_eq!(m.capabilities[1].metric.as_deref(), Some("act_value"));
        assert_eq!(ProjectSpec::from_json(&s.to_json()).unwrap(), s);
        assert_eq!(s.head_names(), vec!["measure_alert", "missed_call_reply"]);
        assert_eq!(s.version_id(), asg_spec().version_id());
        let mut bad = asg_spec();
        bad.acts[0].name = "measure_alert".into();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn target_only_is_omitted_unset_and_roundtrips() {
        let base = asg_spec();
        let id = base.version_id();
        assert!(!base.to_json().contains("target_only"));
        let mut s = asg_spec();
        s.events.fields[1].target_only = Some(true);
        s.validate().unwrap();
        let json = s.to_json();
        assert!(json.contains("\"target_only\":true"), "{json}");
        assert_ne!(s.version_id(), id);
        assert_eq!(ProjectSpec::from_json(&json).unwrap(), s);
        assert!(s.events.fields[1].is_target() && !s.events.fields[0].is_target());
        s.events.fields[1].target_only = Some(false);
        assert!(s.validate().unwrap_err().message.contains("omit"));
    }

    #[test]
    fn target_warnings_name_unmarked_label_fields() {
        assert_eq!(snake_case("BothAi"), "both_ai");
        assert_eq!(snake_case("Efficiency70"), "efficiency70");
        let f = |name: &str, slot| FieldSpec {
            name: name.into(),
            ty: FieldType::Number,
            slot,
            width: 1,
            variants: Vec::new(),
            target_only: None,
        };
        let mut s = asg_spec();
        assert!(s.target_warnings().is_empty());
        s.events.fields.push(f("prop", 3));
        s.events.fields.push(f("p_sms", 4));
        s.events.obs_dim = 5;
        s.acts[0].propensity = Some("prop".into());
        s.validate().unwrap();
        let w = s.target_warnings();
        assert_eq!(w.len(), 2, "{w:?}");
        assert!(
            w[0].contains("`prop`") && w[0].contains("propensity"),
            "{w:?}"
        );
        assert!(
            w[1].contains("`p_sms`") && w[1].contains("logged policy"),
            "{w:?}"
        );
        for x in &mut s.events.fields[3..] {
            x.target_only = Some(true);
        }
        assert!(s.target_warnings().is_empty());
    }

    #[test]
    fn act_teacher_is_an_act_choice_with_its_logged_policy_field() {
        let mut s = asg_spec();
        assert!(!s.has_act_teacher(), "no `p_<choice>` field");
        let c = snake_case(&s.acts[0].choices[0]);
        s.events.fields.push(FieldSpec {
            name: format!("p_{c}"),
            ty: FieldType::Number,
            slot: 3,
            width: 1,
            variants: Vec::new(),
            target_only: Some(true),
        });
        s.events.obs_dim = 4;
        s.validate().unwrap();
        assert!(s.has_act_teacher());
    }

    #[test]
    fn outcome_scope_is_omitted_unset_and_roundtrips() {
        // Unset: no `scope` key, so every existing spec keeps its version_id.
        let base = asg_spec();
        let id = base.version_id();
        assert!(!base.to_json().contains("scope"));
        let mut s = asg_spec();
        s.outcomes[0].scope = None;
        assert_eq!(s.version_id(), id);
        assert_eq!(s.outcomes[0].stream(), Scope::Entity);
        // A pre-scope spec's JSON parses with `scope: None`.
        assert_eq!(ProjectSpec::from_json(&base.to_json()).unwrap(), base);
        // Set: on the wire, a new version_id, roundtrips.
        for (sc, text) in [(Scope::Global, "global"), (Scope::Group, "group")] {
            s.outcomes[0].scope = Some(sc);
            s.validate().unwrap();
            let json = s.to_json();
            assert!(json.contains(&format!("\"scope\":\"{text}\"")), "{json}");
            assert_ne!(s.version_id(), id);
            assert_eq!(ProjectSpec::from_json(&json).unwrap(), s);
            assert_eq!(s.outcomes[0].stream(), sc);
        }
        // `Some(Entity)` would be a second encoding of the default: rejected.
        s.outcomes[0].scope = Some(Scope::Entity);
        assert!(s.validate().unwrap_err().message.contains("omit"));
        let json = base
            .to_json()
            .replace("\"query\"", "\"scope\":\"galaxy\",\"query\"");
        assert!(ProjectSpec::from_json(&json).is_err());
    }

    #[test]
    fn fit_check_fields_validate_and_roundtrip() {
        let msg = |s: ProjectSpec| s.validate().unwrap_err().message;
        // Old specs (no new keys) parse unchanged; defaults are omitted on the wire.
        let json = asg_spec().to_json();
        for k in ["quantiles", "factors", "scope", "ranks", "simulator"] {
            assert!(!json.contains(k), "{k}");
        }
        let mut s = asg_spec();
        s.outcomes.push(OutcomeDef {
            name: "spend".into(),
            query: "value(amount).sum().within(1d)".into(),
            quantiles: vec![0.1, 0.5, 0.9],
            live: None,
            scope: None,
            critical: None,
        });
        s.acts[0].scope = Scope::Global;
        s.acts.push(ActDef {
            name: "factored".into(),
            kind: "Outbound".into(),
            field: String::new(),
            choices: Vec::new(),
            factors: vec![FactorDef {
                field: "channel".into(),
                choices: vec!["Sms".into(), "Call".into()],
                propensity: None,
            }],
            reward: "occurs(Reply).within(2h)".into(),
            scope: Scope::Group,
            propensity: None,
            critical: None,
            counterfactual_rewards: Vec::new(),
            ensemble_beta: None,
        });
        s.ranks.push(RankDef {
            name: "best_reply".into(),
            decision: "Inbound".into(),
            candidate: "Outbound".into(),
            relevance: "occurs(Reply).within(1d).count()".into(),
            chosen: None,
            propensity: None,
        });
        s.simulator = Some(SimulatorDef {
            name: "reply-sim".into(),
            reward_terms: vec!["replies".into(), "cost".into()],
            curriculum: vec![ParamPrior {
                name: "load".into(),
                center: 1.0,
                lo: 0.5,
                hi: 2.0,
            }],
            kind: None,
            acts: Vec::new(),
        });
        s.validate().unwrap();
        assert_eq!(ProjectSpec::from_json(&s.to_json()).unwrap(), s);
        assert_eq!(s.acts[1].width(), 2);
        assert_eq!(s.head_names()[4], "best_reply");
        // A factor's propensity is a number field (omitted on the wire when unset).
        assert!(!s.to_json().contains("\"propensity\""));
        let mut b = s.clone();
        b.acts[1].factors[0].propensity = Some("channel".into());
        assert!(msg(b).contains("must be a number field"));
        let mut b = s.clone();
        b.acts[1].factors[0].propensity = Some("amount".into());
        b.validate().unwrap();
        assert_eq!(ProjectSpec::from_json(&b.to_json()).unwrap(), b);
        let mut b = s.clone();
        b.outcomes[0].quantiles = vec![0.5];
        assert!(msg(b).contains("number outcome"));
        for qs in [vec![0.0, 0.5], vec![0.5, 0.5], vec![0.9, 0.1], vec![1.0]] {
            let mut b = s.clone();
            b.outcomes[1].quantiles = qs;
            assert!(msg(b).contains("strictly increasing"));
        }
        let mut b = s.clone();
        b.acts[1].choices = vec!["Sms".into()];
        assert!(msg(b).contains("factored"));
        let mut b = s.clone();
        b.acts[1].factors[0].choices = vec!["Fax".into()];
        assert!(msg(b).contains("variants"));
        // The joint choice must fit one u32 index: past the old u16 limit (2^16 · 2) and 2^32
        // joint choices pass, one more factor of 2 does not.
        let mut b = s.clone();
        let two = b.acts[1].factors[0].clone();
        b.acts[1].factors = vec![two.clone(); 17];
        assert_eq!(b.acts[1].joint_choices(), Some(2 * NARROW_JOINT_CHOICES));
        b.validate().unwrap();
        b.acts[1].factors = vec![two.clone(); 32];
        assert_eq!(b.acts[1].joint_choices(), Some(MAX_JOINT_CHOICES));
        b.validate().unwrap();
        b.acts[1].factors.push(two);
        assert!(msg(b).contains("at most 4294967296"));
        let mut b = s.clone();
        b.ranks[0].candidate = "Nope".into();
        assert!(msg(b).contains("unknown event kind"));
        let mut b = s.clone();
        b.ranks[0].name = "spend".into();
        assert!(msg(b).contains("unique"));
        // A logged-choice rank: `chosen` a bool field, `propensity` a number field.
        let mut b = s.clone();
        b.events.fields.push(FieldSpec {
            name: "taken".into(),
            ty: FieldType::Bool,
            slot: 3,
            width: 1,
            variants: Vec::new(),
            target_only: None,
        });
        b.ranks[0].chosen = Some("taken".into());
        b.ranks[0].propensity = Some("amount".into());
        b.validate().unwrap();
        assert_eq!(ProjectSpec::from_json(&b.to_json()).unwrap(), b);
        assert_eq!(b.ranks[0].metric(), "act_value");
        assert_eq!(s.ranks[0].metric(), RANK_METRIC);
        let m = b.manifest("test");
        assert_eq!(m.capabilities[4].metric.as_deref(), Some("act_value"));
        let mut c = b.clone();
        c.ranks[0].chosen = Some("amount".into());
        assert!(msg(c).contains("must be a bool field"));
        let mut c = b.clone();
        c.ranks[0].propensity = Some("taken".into());
        assert!(msg(c).contains("must be a number field"));
        let mut c = b.clone();
        c.ranks[0].chosen = None;
        assert!(msg(c).contains("needs a chosen field"));
        // Additive: a rank without them writes neither key (its version_id is unchanged).
        let json = s.to_json();
        assert!(!json.contains("chosen") && !json.contains("\"propensity\""));
        let mut b = s.clone();
        if let Some(sim) = b.simulator.as_mut() {
            sim.curriculum[0].center = 3.0;
        }
        assert!(msg(b).contains("lo <= center"));
        let mut b = s.clone();
        if let Some(sim) = b.simulator.as_mut() {
            sim.reward_terms.push("load".into());
        }
        assert!(msg(b).contains("unique names"));
        // `simulator.kind` is optional (omitted when None), must name a known event kind,
        // and must have at least one Act deciding at that kind.
        assert!(!json[json.find("\"simulator\"").unwrap()..].contains("\"kind\""));
        let mut b = s.clone();
        b.simulator.as_mut().unwrap().kind = Some("Outbound".into());
        b.validate().unwrap();
        assert_eq!(ProjectSpec::from_json(&b.to_json()).unwrap(), b);
        let bj = b.to_json();
        assert!(bj[bj.find("\"simulator\"").unwrap()..].contains("\"kind\":\"Outbound\""));
        let mut b = s.clone();
        b.simulator.as_mut().unwrap().kind = Some("Nope".into());
        assert!(msg(b).contains("unknown event kind"));
        let mut b = s.clone();
        b.simulator.as_mut().unwrap().kind = Some("Reply".into());
        assert!(msg(b).contains("has no act deciding at it"));
        let mut b = s;
        b.acts.clear();
        assert!(msg(b).contains("responds to acts"));
        assert!(ProjectSpec::from_json(
            &json.replace("\"reward\"", "\"scope\":\"galaxy\",\"reward\"")
        )
        .is_err());
    }

    #[test]
    fn eval_round_trips_disagreements_and_bootstrap() {
        let o = |name: &str, c: f64, ch: Option<f64>, l: Option<f64>| OutcomeEval {
            name: name.into(),
            metric: "roc_auc".into(),
            rows: 100,
            candidate: c,
            champion: ch,
            live: l,
            ..OutcomeEval::default()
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
            candidate: None,
            teacher: None,
            champion_cutoff_ms: None,
            champion_heads: None,
            lineage_cutoff_ms: None,
            teacher_model: None,
        };
        let e = ev(vec![o("a", 0.9, Some(0.8), None)]);
        assert_eq!(JobEval::from_json(&e.to_json()).unwrap(), e);
        // A key this build does not read is refused (strict parse).
        let unknown = e
            .to_json()
            .replace("\"name\":\"a\",", "\"name\":\"a\",\"lcb\":-0.01,");
        let err = JobEval::from_json(&unknown).unwrap_err().to_string();
        assert!(err.contains("unknown field"), "{err}");

        let row = |i: u64, label: f64, score: f64, confidence: f64| DisagreementRow {
            event_ref: format!("shard-0#{i}"),
            entity: i,
            ts_ms: 1_000,
            label,
            score,
            confidence,
        };
        let top = top_disagreements(
            "alert",
            vec![
                row(0, 1.0, 0.9, 0.9),
                row(1, 1.0, 0.1, 0.9),
                row(2, 0.0, 0.8, 0.5),
                row(3, 0.0, f64::NAN, 1.0),
            ],
            2,
        );
        assert_eq!(
            top.rows.iter().map(|r| r.entity).collect::<Vec<_>>(),
            [1, 2]
        );
        let job = JobDisagreements {
            schema: 1,
            job_id: "j".into(),
            heads: vec![top],
            candidate: None,
        };
        assert_eq!(JobDisagreements::from_json(&job.to_json()).unwrap(), job);
        let many = (0..500).map(|i| row(i, 1.0, 0.0, 1.0)).collect();
        assert_eq!(
            top_disagreements("alert", many, 10_000).rows.len(),
            MAX_DISAGREEMENTS
        );

        // Bootstrap: no incumbent → the best primary-head score is Gen 1 (watt-meta's sweep).
        let job = |id: &str, auc: f64, nmae: f64| {
            let mut e = ev(vec![
                o("promoted", auc, None, Some(0.5)),
                o("elo", nmae, None, None),
            ]);
            e.job_id = id.into();
            e
        };
        let sweep = [
            job("002", 0.542, -0.0234),
            job("003", 0.686, -0.0555),
            job("004", 0.581, -0.0262),
        ];
        let (i, d) = bootstrap(&sweep).expect("no champion");
        assert_eq!(sweep[i].job_id, "003", "primary head wins, not the others");
        assert_eq!(d.kind, DecisionKind::Promote);
        assert_eq!(d.reasons, [BOOTSTRAP_REASON]);
        let tie = [job("b", 0.6, 0.0), job("a", 0.6, 0.0)];
        assert_eq!(
            tie[bootstrap(&tie).unwrap().0].job_id,
            "a",
            "ties: smaller job_id"
        );
        let mut gen2 = sweep.clone();
        gen2[0].champion_sha256 = Some("c".repeat(64));
        assert!(bootstrap(&gen2).is_none(), "an incumbent means strict beat");
        assert!(bootstrap(&[job("x", f64::NAN, 0.0)]).is_none());
        assert!(bootstrap(&[]).is_none());
    }

    pub(crate) fn eval_with(champion: Option<&str>, outcomes: Vec<OutcomeEval>) -> JobEval {
        JobEval {
            schema: 1,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            job_id: "j".into(),
            run_id: "r".into(),
            spec_version: "s".into(),
            dataset_version: "d".into(),
            seed: 1,
            model_sha256: "a".repeat(64),
            champion_sha256: champion.map(str::to_string),
            lockbox_version_id: "asg-glass/Squeegee@0000".into(),
            outcomes,
            disagreements: None,
            hardware: None,
            gpu_minutes: None,
            curve: Vec::new(),
            candidate: None,
            teacher: None,
            champion_cutoff_ms: None,
            champion_heads: None,
            lineage_cutoff_ms: None,
            teacher_model: None,
        }
    }

    pub(crate) fn head(name: &str, c: f64, ch: Option<f64>, live: Option<f64>) -> OutcomeEval {
        OutcomeEval {
            name: name.into(),
            metric: "roc_auc".into(),
            rows: 100,
            positives: Some(50),
            candidate: c,
            champion: ch,
            live,
            ..OutcomeEval::default()
        }
    }

    /// #62: a logger whose shield vetoes about half the decisions and records the vetoed
    /// model's tiny probability (p ~ 0.01, true ~ 1), under a near-constant fleet-wide reward.
    /// Plain IPS scored a policy matching the vetoed picks at ~30x the reward; the act head's
    /// estimator is SNIPS (`crate::score::act_value`, the one scorer eval and rescore use), so
    /// the candidate scores the reward itself and ties live.
    #[test]
    fn a_shield_vetoed_logger_with_constant_reward_cannot_promote() {
        use crate::score::{act_value, ActLabel};
        let logged: Vec<ActLabel> = (0..104u16)
            .map(|i| ActLabel {
                choice: i % 4,
                reward: 240.0 + f32::from(i % 3) * 0.01,
                propensity: if i % 2 == 0 { 0.01 } else { 0.95 },
            })
            .collect();
        let live = logged.iter().map(|l| f64::from(l.reward)).sum::<f64>() / 104.0;
        // The candidate takes the logged choice where the propensity is tiny (weight ~100).
        let choices: Vec<u16> = logged
            .iter()
            .map(|l| {
                if l.propensity < 0.5 {
                    l.choice
                } else {
                    (l.choice + 1) % 4
                }
            })
            .collect();
        let snips = act_value(&choices, &logged);
        let ips = logged
            .iter()
            .zip(&choices)
            .filter(|(l, c)| l.choice == **c)
            .map(|(l, _)| f64::from(l.reward / l.propensity))
            .sum::<f64>()
            / 104.0;
        assert!(ips > 25.0 * live, "plain IPS explodes: {ips}");
        assert!(
            (snips - live).abs() < 0.02,
            "SNIPS stays at the reward: {snips} vs {live}"
        );
    }

    #[test]
    fn a_head_with_no_candidate_score_round_trips_and_never_fails_the_eval() {
        // A Volta job failed parsing: an unscorable head was written as `"candidate":null`.
        let mut thin = head("node_drop", f64::NAN, None, None);
        thin.positives = Some(0);
        let e = eval_with(None, vec![head("a", 0.9, None, Some(0.8)), thin]);
        let back = JobEval::from_json(&e.to_json()).expect("null reads back");
        assert!(back.outcomes[1].candidate.is_nan());
        let d = decide(&back);
        assert_ne!(d.kind, DecisionKind::Reject, "{:?}", d.reasons);
        assert!(d
            .reasons
            .iter()
            .any(|r| r.starts_with("node_drop: no candidate score")));
    }

    const BASE_SPEC: &str = r#"{"schema":1,"project":"p","model":"m","events":{"kinds":["A","B"],"fields":[{"name":"amount","ty":"number","slot":0,"width":1}],"obs_dim":1,"emb_dim":0,"schema_hash":"00"},"outcomes":[{"name":"alert","query":"occurs(B.where(amount>1)).within(7d)"}],"acts":[{"name":"reply","kind":"A","field":"","choices":[],"factors":[{"field":"amount","choices":["x"]}],"reward":"value(amount).sum().within(1d)"}],"ranks":[],"simulator":{"name":"s"}}"#;

    #[test]
    fn unsupported_by_this_build_is_empty() {
        assert_eq!(unsupported_by(BASE_SPEC, &capabilities_json()), Ok(vec![]));
        let eps = BASE_SPEC.replacen(r#""ranks":[]"#, r#""ranks":[],"explore_eps":0.1"#, 1);
        assert_eq!(unsupported_by(&eps, &capabilities_json()), Ok(vec![]));
    }

    #[test]
    fn unsupported_by_reports_missing_keys_paths_and_ops() {
        let caps = capabilities_json();
        let eps = BASE_SPEC.replacen(r#""ranks":[]"#, r#""ranks":[],"explore_eps":0.1"#, 1);
        let old = caps.replacen(r#","explore_eps""#, "", 1);
        assert_ne!(old, caps);
        assert_eq!(
            unsupported_by(&eps, &old),
            Ok(vec!["spec.explore_eps".to_string()])
        );
        // Nested query ops (`where` inside `occurs(..)`) count too.
        let no_where = caps.replacen(r#""where","#, "", 1);
        assert_eq!(
            unsupported_by(BASE_SPEC, &no_where),
            Ok(vec!["query_ops.where".to_string()])
        );
        let future = BASE_SPEC.replacen(r#""reply","#, r#""reply","future_knob":3,"#, 1);
        assert_eq!(
            unsupported_by(&future, &caps),
            Ok(vec!["spec.act.future_knob".to_string()])
        );
        // A trainer without factored acts: `factors` is an unknown act key, not descended.
        let start = caps.find(r#","spec.factor":"#).unwrap();
        let end = start + caps[start..].find(']').unwrap() + 1;
        let no_factor =
            format!("{}{}", &caps[..start], &caps[end..]).replacen(r#","factors""#, "", 1);
        assert_eq!(
            unsupported_by(BASE_SPEC, &no_factor),
            Ok(vec!["spec.act.factors".to_string()])
        );
        // A whole path missing: that object kind is unsupported.
        let start = caps.find(r#","spec.simulator":"#).unwrap();
        let end = start + caps[start..].find(']').unwrap() + 1;
        let no_sim = format!("{}{}", &caps[..start], &caps[end..]);
        assert_eq!(
            unsupported_by(BASE_SPEC, &no_sim),
            Ok(vec!["spec.simulator".to_string()])
        );
        // `simulator.kind`: passes current capabilities, gated on older trainers lacking it.
        let sim_kind = BASE_SPEC.replacen(
            r#""simulator":{"name":"s"}"#,
            r#""simulator":{"name":"s","kind":"A"}"#,
            1,
        );
        assert_eq!(unsupported_by(&sim_kind, &caps), Ok(vec![]));
        let old_sim = caps.replacen(r#""curriculum","kind","acts"]"#, r#""curriculum"]"#, 1);
        assert_ne!(old_sim, caps);
        assert_eq!(unsupported_by(BASE_SPEC, &old_sim), Ok(vec![]));
        assert_eq!(
            unsupported_by(&sim_kind, &old_sim),
            Ok(vec!["spec.simulator.kind".to_string()])
        );
        let sim_acts = BASE_SPEC.replacen(
            r#""simulator":{"name":"s"}"#,
            r#""simulator":{"name":"s","acts":["reply"]}"#,
            1,
        );
        assert_eq!(unsupported_by(&sim_acts, &caps), Ok(vec![]));
        assert_eq!(
            unsupported_by(&sim_acts, &old_sim),
            Ok(vec!["spec.simulator.acts".to_string()])
        );
        assert!(unsupported_by("{", &caps).is_err());
        assert!(unsupported_by(BASE_SPEC, "[1]").is_err());
        assert!(unsupported_by(r#"{"acts":3}"#, &caps).is_err());
    }

    /// More than 2^16 joint choices need a trainer advertising `joint_index_u32`; at most
    /// 2^16 pass a stamp without it (or without any `features` list, as stamps before it).
    #[test]
    fn unsupported_by_gates_wide_joint_index_on_the_trainer_feature() {
        let factor = r#"{"field":"amount","choices":["x","y"]}"#;
        let with = |n: usize| {
            let fs = vec![factor; n].join(",");
            BASE_SPEC.replacen(
                r#"[{"field":"amount","choices":["x"]}]"#,
                &format!("[{fs}]"),
                1,
            )
        };
        let (narrow, wide) = (with(16), with(17));
        assert_ne!(narrow, BASE_SPEC);
        let caps = capabilities_json();
        let start = caps.find(r#","features":"#).unwrap();
        let old = format!("{}}}", &caps[..start]);
        let u32_caps = capabilities_json_with(&[WIDE_JOINT_INDEX]);
        assert!(
            u32_caps.contains(r#""features":["joint_index_u32"]"#),
            "{u32_caps}"
        );
        for c in [&caps, &old, &u32_caps] {
            assert_eq!(unsupported_by(&narrow, c), Ok(vec![]), "{c}");
        }
        let want = Ok(vec!["features.joint_index_u32".to_string()]);
        assert_eq!(unsupported_by(&wide, &old), want);
        assert_eq!(unsupported_by(&wide, &caps), want);
        assert_eq!(unsupported_by(&wide, &u32_caps), Ok(vec![]));
    }

    #[test]
    fn unsupported_by_every_repo_spec_is_empty() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut specs = Vec::new();
        for dir in ["crates", "champions", "fixtures/golden"] {
            for e in std::fs::read_dir(root.join(dir)).unwrap() {
                let p = e.unwrap().path().join("spec.json");
                if p.is_file() {
                    specs.push(p);
                }
            }
        }
        assert!(specs.len() >= 3, "{specs:?}");
        let caps = capabilities_json();
        for p in specs {
            let text = std::fs::read_to_string(&p).unwrap();
            assert_eq!(unsupported_by(&text, &caps), Ok(vec![]), "{}", p.display());
        }
    }

    #[test]
    fn capabilities_list_every_key_and_query_op() {
        let c = capabilities_json();
        assert!(crate::json::parse(&c).is_ok(), "{c}");
        assert!(
            c.contains("\"query_ops\"") && c.contains("\"target_only\""),
            "{c}"
        );
        assert!(
            ProjectSpec::KEYS.contains(&"outcomes") && FieldSpec::KEYS.contains(&"target_only")
        );
        // Every listed operator parses in some query.
        for op in crate::outcome::QUERY_OPS {
            let q = match *op {
                "occurs" | "within" => "occurs(A).within(1h)".to_string(),
                "value" | "sum" => "value(x).sum().within(1h)".to_string(),
                "over" => "value(x).sum().over(1h)".to_string(),
                "between" => "occurs(A).between(1h,2h)".to_string(),
                "until" => "occurs(A).until(B)".to_string(),
                "at_trigger" => "value(x).at_trigger()".to_string(),
                "at" => "occurs(A).within(1h).at(B)".to_string(),
                "unless" => "occurs(A).within(1h).unless(B)".to_string(),
                "count" => "occurs(A).count().within(1h)".to_string(),
                "on" => "value(x).on(A).sum().within(1h)".to_string(),
                "where" => "value(x).where(c==A).sum().within(1h)".to_string(),
                "where_" | "where_gt" | "where_lt" => {
                    format!("occurs(A).{op}(y, 1).within(1h)")
                }
                "quantiles" => "value(x).sum().within(1h).quantiles(0.5)".to_string(),
                agg => format!("value(x).{agg}().within(1h)"),
            };
            assert!(
                crate::outcome::Query::parse(&q).is_ok(),
                "{op}: `{q}` does not parse"
            );
        }
    }

    fn three_heads() -> ProjectSpec {
        let mut s = asg_spec();
        s.outcomes.push(OutcomeDef {
            name: "spend".into(),
            query: "value(amount).sum().within(1d)".into(),
            quantiles: Vec::new(),
            live: None,
            scope: None,
            critical: None,
        });
        s
    }

    #[test]
    fn head_map_matches_name_kind_and_type() {
        let champ = three_heads();
        assert_eq!(
            champ.head_names(),
            ["measure_alert", "spend", "missed_call_reply"]
        );
        let m = head_map(&champ, &champ);
        assert_eq!(m.shared, [Some(0), Some(1), Some(2)]);
        assert!(m.unchanged());

        // Dropped outcome: the rest shift, the drop is listed.
        let mut c = champ.clone();
        c.outcomes.remove(1);
        let m = head_map(&champ, &c);
        assert_eq!(m.shared, [Some(0), Some(2)]);
        assert!(m.added.is_empty());
        assert_eq!(m.dropped, ["spend"]);

        // Added outcome: None, listed as added.
        let mut c = champ.clone();
        c.outcomes.push(OutcomeDef {
            name: "booked_2d".into(),
            query: "occurs(JobBooked).within(2d)".into(),
            quantiles: Vec::new(),
            live: None,
            scope: None,
            critical: None,
        });
        let m = head_map(&champ, &c);
        assert_eq!(m.shared, [Some(0), Some(1), None, Some(2)]);
        assert_eq!(m.added, ["booked_2d"]);
        assert!(m.dropped.is_empty());

        // Changed query, same type: shared (rescored on the candidate's labels).
        let mut c = champ.clone();
        c.outcomes[0].query = "occurs(JobBooked).within(3d)".into();
        c.acts[0].reward = "occurs(Reply).within(4h)".into();
        assert!(head_map(&champ, &c).unchanged());

        // Changed type: not shared, both added and dropped.
        let mut c = champ.clone();
        c.outcomes[1].query = "occurs(JobBooked).within(1d)".into();
        let m = head_map(&champ, &c);
        assert_eq!(m.shared, [Some(0), None, Some(2)]);
        assert_eq!(
            (m.added.as_slice(), m.dropped.as_slice()),
            (&["spend".to_string()][..], &["spend".to_string()][..])
        );

        // Changed outcome scope: another estimand (the fleet's future), not shared.
        let mut c = champ.clone();
        c.outcomes[0].scope = Some(Scope::Global);
        let m = head_map(&champ, &c);
        assert_eq!(m.shared, [None, Some(1), Some(2)]);
        assert_eq!(m.added, ["measure_alert"]);
        let mut g = champ.clone();
        g.outcomes[0].scope = Some(Scope::Group);
        assert_eq!(head_map(&c, &g).shared[0], None, "group vs global");
        assert!(head_map(&c, &c).unchanged());

        // Changed act choices: not shared.
        let mut c = champ.clone();
        c.acts[0].choices = vec!["Call".into(), "Sms".into()];
        assert_eq!(head_map(&champ, &c).shared[2], None);

        // Same name, other kind: not shared.
        let mut c = champ.clone();
        let o = c.outcomes.remove(0);
        c.ranks.push(RankDef {
            name: o.name,
            decision: "Inbound".into(),
            candidate: "Outbound".into(),
            relevance: "occurs(Reply).within(1d).count()".into(),
            chosen: None,
            propensity: None,
        });
        let m = head_map(&champ, &c);
        assert_eq!(m.shared, [Some(1), Some(2), None]);
        assert_eq!(m.dropped, ["measure_alert"]);

        // A rank whose `chosen` field changed is a different estimand: not shared. Its
        // relevance or propensity changing is fine (rescored on the candidate's labels).
        let mut r = c.clone();
        r.ranks[0].propensity = Some("amount".into());
        r.ranks[0].relevance = "occurs(Reply).within(2d).count()".into();
        assert!(head_map(&c, &r).unchanged());
        r.ranks[0].chosen = Some("taken".into());
        let m = head_map(&c, &r);
        assert_eq!(m.shared[2], None);
        assert_eq!(m.dropped, ["measure_alert"]);
    }

    #[test]
    fn factored_act_with_act_propensity_requires_per_factor_propensity() {
        let mk = |act_p: Option<&str>, f0_p: Option<&str>, f1_p: Option<&str>| ProjectSpec {
            schema: crate::control::WIRE_SCHEMA_VERSION,
            project: "p".into(),
            model: "M".into(),
            events: EventSchema {
                kinds: vec!["Step".into()],
                fields: vec![
                    FieldSpec {
                        name: "a".into(),
                        ty: FieldType::Category,
                        slot: 0,
                        width: 2,
                        variants: vec!["x".into(), "y".into()],
                        target_only: None,
                    },
                    FieldSpec {
                        name: "b".into(),
                        ty: FieldType::Category,
                        slot: 2,
                        width: 2,
                        variants: vec!["u".into(), "v".into()],
                        target_only: None,
                    },
                    FieldSpec {
                        name: "r".into(),
                        ty: FieldType::Number,
                        slot: 4,
                        width: 1,
                        variants: vec![],
                        target_only: None,
                    },
                    FieldSpec {
                        name: "p".into(),
                        ty: FieldType::Number,
                        slot: 5,
                        width: 1,
                        variants: vec![],
                        target_only: Some(true),
                    },
                    FieldSpec {
                        name: "pa".into(),
                        ty: FieldType::Number,
                        slot: 6,
                        width: 1,
                        variants: vec![],
                        target_only: Some(true),
                    },
                    FieldSpec {
                        name: "pb".into(),
                        ty: FieldType::Number,
                        slot: 7,
                        width: 1,
                        variants: vec![],
                        target_only: Some(true),
                    },
                ],
                obs_dim: 8,
                emb_dim: 0,
                emb_model: None,
                schema_hash: "00".into(),
                ref_slots: Vec::new(),
                target_only_kinds: Vec::new(),
            },
            outcomes: vec![],
            acts: vec![ActDef {
                name: "pick".into(),
                kind: "Step".into(),
                field: String::new(),
                choices: vec![],
                factors: vec![
                    FactorDef {
                        field: "a".into(),
                        choices: vec!["x".into(), "y".into()],
                        propensity: f0_p.map(str::to_string),
                    },
                    FactorDef {
                        field: "b".into(),
                        choices: vec!["u".into(), "v".into()],
                        propensity: f1_p.map(str::to_string),
                    },
                ],
                reward: "value(r).sum().within(1d)".into(),
                scope: Scope::Entity,
                propensity: act_p.map(str::to_string),
                critical: None,
                counterfactual_rewards: Vec::new(),
                ensemble_beta: None,
            }],
            ranks: vec![],
            simulator: None,
            latency_us: None,
            rows: None,
            explore_eps: None,
            ensemble_k: None,
            ensemble_beta: None,
        };

        // Act-level propensity without per-factor propensity must fail fast in validate().
        let err = mk(Some("p"), None, None)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("factor `a` propensity"), "{err}");
        let err = mk(Some("p"), Some("pa"), None)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("factor `b` propensity"), "{err}");
        // Missing or non-number act propensity field fails fast too.
        let err = mk(Some("a"), Some("pa"), Some("pb"))
            .validate()
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("propensity field `a` must be a number field"),
            "{err}"
        );

        // Valid configurations: all factors have propensity (with or without act-level propensity),
        // or no act-level propensity at all.
        mk(Some("p"), Some("pa"), Some("pb")).validate().unwrap();
        mk(None, Some("pa"), Some("pb")).validate().unwrap();
        mk(None, None, None).validate().unwrap();
    }
}
