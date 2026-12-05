//! The project spec (`POST /v1/rl/specs`): everything Watt needs to label, train, evaluate
//! and promote a project's one model. Built by `watt_client::Project` from the derived
//! `Event` schema and the declared outcomes; no hyperparameters exist here.

use crate::field::{wire_enum, wire_object};
use crate::json::Value;
use crate::outcome::{Query, ValueType};

wire_enum! {
    pub enum FieldType {
        /// `symlog(x)` in one slot.
        Number = "number",
        /// One-hot over `variants`.
        Category = "category",
        /// Precomputed `i8` embedding (the tape's `emb`).
        Text = "text",
        /// Exactly `0.0` / `1.0` in one slot (no `symlog`).
        Bool = "bool",
    }
}

wire_object! {
    /// One field of the derived event slot.
    pub struct FieldSpec ("spec.field") {
        name: String,
        ty: FieldType,
        /// First feature slot (Number, Bool, Category).
        slot: u32,
        /// Slots used (1 for Number and Bool, variant count for Category, embedding width for
        /// Text).
        width: u32,
        variants: Vec<String>,
        /// `Some(true)`: a target, not an input (`#[watt(target)]`: a label, a live baseline or
        /// a logged fact of the live policy such as its `p_<choice>`, a propensity or a rank's
        /// `chosen`). Its slots are written to the tape, so labels, propensities, `chosen` and
        /// teachers read them, but it has no column in the model input
        /// ([`crate::input::InputSchema`]): adding one never widens a model. `None` (omitted
        /// on the wire, so existing specs keep their `version_id`) = an input; `Some(false)`
        /// is rejected: omit it instead.
        target_only: Option<bool>,
    }
}

impl FieldSpec {
    /// [`Self::target_only`]: a target, never a model input.
    #[must_use]
    pub fn is_target(&self) -> bool {
        self.target_only == Some(true)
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

/// `snake_case` of a variant name: `BothAi` -> `both_ai`, `Efficiency70` -> `efficiency70`
/// (an underscore before each upper-case letter after the first; digits stay attached).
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

/// `` `a`, `b` ``: the valid names an error lists.
fn names<'a>(xs: impl Iterator<Item = &'a str>) -> String {
    xs.map(|x| format!("`{x}`")).collect::<Vec<_>>().join(", ")
}

impl EventSchema {
    /// `k` is a declared kind.
    ///
    /// # Errors
    /// An unknown kind, with the valid ones.
    pub fn check_kind(&self, k: &str) -> Result<(), String> {
        if self.kinds.iter().any(|x| x == k) {
            return Ok(());
        }
        let valid = names(self.kinds.iter().map(String::as_str));
        Err(format!("unknown event kind `{k}` (kinds: {valid})"))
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

    /// Parse an event pattern (`Kind` or `Kind.where(field==v,amount>4)`, the outcome query
    /// grammar's) and check it as [`Self::check_query`] checks the patterns in a query.
    ///
    /// # Errors
    /// A malformed pattern, or an unknown kind or field, or a filter that does not fit its field.
    pub fn check_pattern_text(&self, s: &str) -> Result<crate::outcome::Pattern, String> {
        let p = crate::outcome::Pattern::parse(s.trim())?;
        self.check_pattern(&p)?;
        Ok(p)
    }

    /// Parse `q` and check it against this schema, as spec validation does: every kind and
    /// field is declared, filters fit their field's type, `value(..)` reads a number field.
    ///
    /// # Errors
    /// A malformed query, or the first mismatch (listing the valid kinds, fields or variants).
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
    /// A declared outcome: one model head.
    #[derive(Default)]
    pub struct OutcomeDef ("spec.outcome") {
        name: String,
        /// [`Query`] text form.
        query: String,
        /// Number outcomes only: calibrated quantile levels the head predicts (each in `(0, 1)`,
        /// strictly increasing). Empty = the derived default (median). Scored by pinball loss.
        quantiles: Vec<f64>,
        /// Number field on each scored event holding the live decision path's prediction of
        /// this outcome (a heuristic baseline: a probability for bool outcomes, a value for
        /// number outcomes). `watt-train` scores it with [`crate::score::live_score`] into
        /// [`OutcomeEval::live`], so [`decide`] needs a strict beat over it. `None` = no live
        /// path.
        live: Option<String>,
        /// The stream the query reads after the decision event: `None` = the entity's own
        /// (omitted on the wire, so existing specs keep their `version_id`); `Group` / `Global`
        /// = a fleet head (later events of the decision's group / the global stream, strictly
        /// after the decision's timestamp). `Some(Entity)` is rejected: omit it instead.
        scope: Option<Scope>,
    }
}

impl OutcomeDef {
    /// [`Self::scope`], `Entity` when unset.
    #[must_use]
    pub fn stream(&self) -> Scope {
        self.scope.unwrap_or_default()
    }
}

wire_enum! {
    /// Which stream an act's reward (or a scoped outcome's query) reads after the decision event.
    pub enum Scope (default Entity) {
        /// The deciding entity's own later events (the default; omitted on the wire).
        Entity = "entity",
        /// Later events (tape order) of any entity sharing the decision's `#[watt(group)]` id.
        Group = "group",
        /// Later events (tape order) of the project-wide global stream (`Project::global`).
        Global = "global",
    }
}

wire_object! {
    /// One factor of a factored (multi-discrete) act: the decision event's category `field`
    /// holds the factor's choice taken.
    #[derive(Default)]
    pub struct FactorDef ("spec.factor") {
        field: String,
        choices: Vec<String>,
        /// Number field on the decision event holding the logging policy's probability of this
        /// factor's choice taken (given the factors drawn before it, for a policy that samples
        /// them in order). The factored act is scored by per-factor IPS
        /// ([`crate::score::factored_value`]), which needs one per factor: a decision missing a
        /// declared field is not judged. `None` = a deterministic factor (propensity 1) when
        /// the act declares no `propensity` either, else no per-factor propensity (not judged).
        /// Omitted when unset.
        propensity: Option<String>,
    }
}

wire_object! {
    /// A declared action: one head with one output per choice, trained on the realized reward
    /// of the choice taken (recorded in the tape).
    #[derive(Default)]
    pub struct ActDef ("spec.act") {
        name: String,
        /// Decision events: the kind whose `field` holds the choice taken.
        kind: String,
        /// Single-discrete acts: the category field holding the choice (`""` when factored).
        field: String,
        /// Single-discrete acts: the choices (empty when factored).
        choices: Vec<String>,
        /// Factored (multi-discrete) acts: one choice per factor, taken jointly; the head
        /// outputs every factor's choices concatenated ([`ActDef::width`]). Empty = single.
        factors: Vec<FactorDef>,
        /// Reward [`Query`] evaluated at the decision event over the [`Scope`] stream.
        reward: String,
        scope: Scope,
        /// Number field on the decision event holding the logging policy's probability of the
        /// choice taken (`None` = a deterministic hand rule, propensity 1). Needed for
        /// unbiased off-policy scoring of `choose()`.
        propensity: Option<String>,
    }
}

/// Most joint choices a factored act may have (the product of its factors' choice counts):
/// every value of the joint choice's mixed-radix index, a `u32` on the tape and in the
/// trainer's labels, champion rescore and act head (`index = Σ_f choice_f · Π_{g>f} n_g`,
/// factors in `ActDef::factors` order, the last fastest).
pub const MAX_JOINT_CHOICES: u64 = 1 << u32::BITS;

/// Most joint choices a trainer without [`WIDE_JOINT_INDEX`] takes: it stores the joint index
/// as a `u16`. A spec with more needs a trainer that advertises the feature
/// ([`unsupported_by`] reports `"features.joint_index_u32"`).
pub const NARROW_JOINT_CHOICES: u64 = 1 << u16::BITS;

/// The capability feature ([`capabilities_json_with`]'s `"features"` list) of a trainer that
/// stores a factored act's joint index as a `u32` ([`MAX_JOINT_CHOICES`]).
///
/// For Watt Training, what advertising it promises: every place the trainer encodes, stores or
/// decodes the joint choice of a factored act (the tape's act label column, the label and
/// propensity tables keyed by it, the act head's joint argmax / rescore, any checkpoint field
/// holding it) uses `u32` (not `u16`), with the mixed-radix order of [`MAX_JOINT_CHOICES`]; the
/// spec validation limit is [`MAX_JOINT_CHOICES`]; and its `--version --json` stamp's
/// `spec_schema` is `capabilities_json_with(&[WIDE_JOINT_INDEX])`, so its `features` list
/// carries `"joint_index_u32"`. Per-factor scoring (`score::factored_value`) is unchanged.
pub const WIDE_JOINT_INDEX: &str = "joint_index_u32";

impl ActDef {
    /// The product of the factors' choice counts (`1` for a single-discrete act); `None` when
    /// it overflows `u64`.
    #[must_use]
    pub fn joint_choices(&self) -> Option<u64> {
        self.factors
            .iter()
            .try_fold(1u64, |n, f| n.checked_mul(f.choices.len() as u64))
    }

    /// Every choice name: the single-discrete choices, then each factor's.
    fn all_choices(&self) -> impl Iterator<Item = &String> {
        self.choices
            .iter()
            .chain(self.factors.iter().flat_map(|f| &f.choices))
    }

    /// Outputs of the act's head: `choices.len()`, or the sum over factors.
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
    /// A declared ranking: at a `decision` event the model scores the candidate set, i.e. the
    /// later `candidate` events with the decision's `#[watt(group)]` id, up to that group's next
    /// decision (`CompiledSpec::rank_sets`). Each candidate's label is
    /// its `relevance` [`Query`] evaluated at the candidate event (its own entity's future).
    /// Derived loss: listwise; derived metric: [`RANK_METRIC`] at [`NDCG_K`] per group.
    ///
    /// With `chosen` (a logged choice: off-policy decisions such as "which job a node takes"),
    /// only the candidate the logging policy picked is labelled (its relevance is the reward),
    /// the others are unlabelled, and the head is scored by the IPS policy value of picking
    /// the argmax-score candidate per set ([`crate::score::CompiledSpec::rank_value`], metric
    /// [`RankDef::metric`]).
    #[derive(Default)]
    pub struct RankDef ("spec.rank") {
        name: String,
        decision: String,
        candidate: String,
        relevance: String,
        /// Bool field on candidate events marking the one the logging policy chose (`None` =
        /// every candidate is labelled, scored by NDCG).
        chosen: Option<String>,
        /// Number field on the chosen candidate holding the logging policy's probability of
        /// that choice (`None` = a deterministic rule, propensity 1). Needs `chosen`.
        propensity: Option<String>,
    }
}

impl RankDef {
    /// Derived lockbox metric: [`RANK_METRIC`], or `act_value` (the SNIPS policy value, the
    /// acts' estimator) for a rank with a logged `chosen` field.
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
    /// One curriculum parameter of a simulator: a prior the planner samples around.
    pub struct ParamPrior ("spec.param") {
        name: String,
        center: f64,
        lo: f64,
        hi: f64,
    }
}

wire_object! {
    /// Simulator mode: a hand-written environment (a CABI cartridge named `name`) that
    /// responds to the project's acts. Optional: it accelerates and grounds training; promotion
    /// still happens only on real (lockbox + live) outcomes.
    #[derive(Default)]
    pub struct SimulatorDef ("spec.simulator") {
        name: String,
        /// Reward terms the env reports per step (`watt sim` breaks reward down by term).
        reward_terms: Vec<String>,
        /// Planner-sweepable env parameters.
        curriculum: Vec<ParamPrior>,
    }
}

/// Cutoff of the derived ranking metric (a protocol constant, not a knob).
pub const NDCG_K: usize = 10;

/// Derived lockbox metric of a rank head (higher is better).
pub const RANK_METRIC: &str = "ndcg";

wire_object! {
    /// How raw JSON Lines rows map onto the tape's recurrence units, so a spec alone turns rows
    /// into a tape (`watt::sync_rows`, no compiled event type). A row is one JSON object with
    /// `kind` (a kind name), `ts_ms` (integer Unix milliseconds), every schema field by name
    /// (categories as variant names; absent or `null` = missing; unknown keys ignored), and:
    ///
    /// - the entity: at most one of `entities` as `"<key>":"<id>"`, hashed as the string
    ///   `"<key>:<id>"` (a number id is its decimal text); no entity key = a global record;
    /// - the group: `"<group>":"<id>"`, hashed as `"<id>"` (the derive's string group).
    pub struct RowFormat ("spec.rows") {
        /// Entity id keys (namespaces), e.g. `["node", "job", "pair"]`.
        entities: Vec<String>,
        /// The group id key (the event type's `#[watt(group)]` field name).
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
        /// Per-event CPU latency budget (microseconds); sizes the backbone.
        latency_us: Option<u32>,
        /// The raw row format ([`RowFormat`]); `None` = rows need the project's compiled loader.
        rows: Option<RowFormat>,
        /// Exploration rate in `0..=1` of the serving loops (an act's epsilon) and the planner
        /// (a sweep's epsilon); they read it here instead of constants. `None` = their default.
        explore_eps: Option<f64>,
    }
}

/// `<path>: expected <what>, got <kind of v>`.
fn expected(path: &str, what: &str, v: &Value) -> String {
    format!("{path}: expected {what}, got {}", v.kind())
}

fn has_dups(names: &[&str]) -> bool {
    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).any(|w| w[0] == w[1])
}

/// What this build of the schema crate reads, as JSON: every spec wire key per object and
/// every query operator. A trainer stamps it (`watt-train --version --json`) so a planner can
/// refuse a spec or query the deployed trainer would reject, before any job runs. Its
/// `features` list is empty: [`capabilities_json_with`] for a trainer with features.
#[must_use]
pub fn capabilities_json() -> String {
    capabilities_json_with(&[])
}

/// [`capabilities_json`] with `features`: what the trainer itself implements beyond parsing
/// (e.g. [`WIDE_JOINT_INDEX`]), which the schema crate can't vouch for, so a trainer opts in.
#[must_use]
pub fn capabilities_json_with(features: &[&str]) -> String {
    let list = |keys: &[&str]| {
        let items: Vec<String> = keys.iter().map(|k| format!("\"{k}\"")).collect();
        format!("[{}]", items.join(","))
    };
    format!(
        "{{\"spec\":{},\"spec.events\":{},\"spec.field\":{},\"spec.outcome\":{},\"spec.act\":{},\"spec.factor\":{},\"spec.rank\":{},\"spec.simulator\":{},\"query_ops\":{},\"features\":{}}}",
        list(ProjectSpec::KEYS),
        list(EventSchema::KEYS),
        list(FieldSpec::KEYS),
        list(OutcomeDef::KEYS),
        list(ActDef::KEYS),
        list(FactorDef::KEYS),
        list(RankDef::KEYS),
        list(SimulatorDef::KEYS),
        list(crate::outcome::QUERY_OPS),
        list(features),
    )
}

/// The inverse of [`capabilities_json`]: every part of `spec_json` that a trainer stamping
/// `capabilities` can't parse. Each wire object is checked against its path's key list
/// (`"spec.act.propensity"` = an act uses `propensity`, which the trainer's `spec.act` lacks);
/// a path missing from `capabilities` reports the path itself (`"spec.factor"`: that object
/// kind is unknown there). Every operator called in a query (outcome `query`, act `reward`,
/// rank `relevance`) that `query_ops` lacks reports as `"query_ops.<op>"`. A factored act
/// with more than [`NARROW_JOINT_CHOICES`] joint choices on a trainer whose `features` lack
/// [`WIDE_JOINT_INDEX`] (a stamp without `features` included) reports as
/// `"features.joint_index_u32"`. Order is first
/// occurrence, without duplicates; empty = the trainer parses the spec.
///
/// # Errors
/// Malformed JSON, a capabilities value that is not an object of string lists, or a spec
/// whose wire objects are not objects / arrays of objects.
pub fn unsupported_by(spec_json: &str, capabilities: &str) -> Result<Vec<String>, String> {
    let spec = crate::json::parse(spec_json).map_err(|e| format!("spec: {e}"))?;
    let caps = crate::json::parse(capabilities).map_err(|e| format!("capabilities: {e}"))?;
    let Value::Obj(entries) = &caps else {
        return Err(expected("capabilities", "object", &caps));
    };
    let mut lists: Vec<(&str, Vec<&str>)> = Vec::with_capacity(entries.len());
    for (path, v) in entries {
        let path_of = || format!("capabilities.{path}");
        let Value::Arr(items) = v else {
            return Err(expected(&path_of(), "array", v));
        };
        let keys = items.iter().map(|item| match item {
            Value::Str(k) => Ok(k.as_str()),
            _ => Err(expected(&path_of(), "strings", item)),
        });
        lists.push((path.as_str(), keys.collect::<Result<_, _>>()?));
    }
    let mut w = Unsupported {
        lists,
        out: Vec::new(),
    };
    let top = w.object("spec", &spec)?;
    if top.supports("events") {
        if let Some(events) = top.get("events") {
            let ev = w.object("spec.events", events)?;
            if ev.supports("fields") {
                for f in w.array("spec.events.fields", ev.get("fields"))? {
                    w.object("spec.field", f)?;
                }
            }
        }
    }
    if top.supports("outcomes") {
        for o in w.array("spec.outcomes", top.get("outcomes"))? {
            let o = w.object("spec.outcome", o)?;
            w.query_ops(o.get("query").filter(|_| o.supports("query")));
        }
    }
    if top.supports("acts") {
        for a in w.array("spec.acts", top.get("acts"))? {
            let a = w.object("spec.act", a)?;
            w.query_ops(a.get("reward").filter(|_| a.supports("reward")));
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
                if joint > NARROW_JOINT_CHOICES {
                    w.feature(WIDE_JOINT_INDEX);
                }
            }
        }
    }
    if top.supports("ranks") {
        for r in w.array("spec.ranks", top.get("ranks"))? {
            let r = w.object("spec.rank", r)?;
            w.query_ops(r.get("relevance").filter(|_| r.supports("relevance")));
        }
    }
    if top.supports("simulator") {
        if let Some(sim) = top.get("simulator").filter(|v| **v != Value::Null) {
            w.object("spec.simulator", sim)?;
        }
    }
    Ok(w.out)
}

/// [`unsupported_by`]'s walk state: the capability lists and the findings so far.
struct Unsupported<'c> {
    lists: Vec<(&'c str, Vec<&'c str>)>,
    out: Vec<String>,
}

/// One checked wire object: its fields and the keys the trainer reads (`None` = the whole
/// object kind is unsupported, so nothing under it is descended into).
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

    /// Report `v`'s keys that `path`'s list lacks (or `path` itself when it has no list).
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

    /// Report `"features.<name>"` when the `features` list lacks `name` (or there is none).
    fn feature(&mut self, name: &str) {
        if !self.list("features").is_some_and(|f| f.contains(&name)) {
            self.push(format!("features.{name}"));
        }
    }

    /// The elements of an array-valued key (absent or `null` = none).
    fn array<'v>(&self, path: &str, v: Option<&'v Value>) -> Result<&'v [Value], String> {
        match v {
            None | Some(Value::Null) => Ok(&[]),
            Some(Value::Arr(items)) => Ok(items),
            Some(other) => Err(expected(path, "array", other)),
        }
    }

    /// Report every operator called in a query string (an identifier right before `(`, at
    /// any nesting: `occurs(K.where(..))` calls `occurs` and `where`) that `query_ops` lacks.
    fn query_ops(&mut self, q: Option<&Value>) {
        let Some(Value::Str(q)) = q else { return };
        let ops = self.list("query_ops");
        let mut found = Vec::new();
        let b = q.as_bytes();
        let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        for (i, &c) in b.iter().enumerate() {
            if c != b'(' {
                continue;
            }
            let mut end = i;
            while end > 0 && b[end - 1].is_ascii_whitespace() {
                end -= 1;
            }
            let mut start = end;
            while start > 0 && is_ident(b[start - 1]) {
                start -= 1;
            }
            if start == end {
                continue;
            }
            let op = &q[start..end];
            match ops {
                None => found.push("query_ops".to_string()),
                Some(ops) if !ops.contains(&op) => found.push(format!("query_ops.{op}")),
                Some(_) => {}
            }
        }
        for f in found {
            self.push(f);
        }
    }
}

impl ProjectSpec {
    /// Check names, queries and that every pattern refers to a declared kind and field.
    ///
    /// # Errors
    /// The first problem found.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        fn err(f: &str, m: impl Into<String>) -> crate::SchemaError {
            crate::SchemaError::new("spec", f, m.into())
        }
        if self.project.is_empty() || self.model.is_empty() {
            return Err(err("project", "project and model are required"));
        }
        if self.outcomes.is_empty() && self.acts.is_empty() && self.ranks.is_empty() {
            return Err(err("outcomes", "declare at least one outcome, act or rank"));
        }
        let field = |name: &str| self.events.fields.iter().find(|f| f.name == name);
        let typed = |name: &str, ty: FieldType| field(name).is_some_and(|f| f.ty == ty);
        let check_kind = |ctx: &str, k: &str| self.events.check_kind(k).map_err(|m| err(ctx, m));
        let check_query = |ctx: &str, name: &str, q: &str| {
            self.events
                .check_query(q)
                .map_err(|m| err(&format!("{ctx}[{name}]"), m))
        };
        // Non-empty choices that are variants of a category field.
        let check_choices = |act: &str, f: &str, choices: &[String]| {
            let ok = !choices.is_empty()
                && field(f).is_some_and(|fs| {
                    fs.ty == FieldType::Category && choices.iter().all(|c| fs.variants.contains(c))
                });
            if ok {
                Ok(())
            } else {
                Err(err(
                    "acts",
                    format!("`{act}` choices must be variants of category field `{f}`"),
                ))
            }
        };
        let mut names: Vec<&str> = Vec::new();
        for o in &self.outcomes {
            let q = check_query("outcomes", &o.name, &o.query)?;
            let qs = &o.quantiles;
            let bad = |m: &str| err(&format!("outcomes[{}]", o.name), m);
            if !qs.is_empty() && q.value_type() != ValueType::Number {
                return Err(bad("quantiles need a number outcome"));
            }
            if qs.iter().any(|q| !(*q > 0.0 && *q < 1.0)) || qs.windows(2).any(|w| w[0] >= w[1]) {
                return Err(bad("quantiles must be in (0, 1) and strictly increasing"));
            }
            if o.scope == Some(Scope::Entity) {
                return Err(bad("scope `entity` is the default: omit it"));
            }
            if let Some(l) = &o.live {
                if !typed(l, FieldType::Number) {
                    return Err(bad(&format!("live field `{l}` must be a number field")));
                }
            }
            names.push(&o.name);
        }
        for a in &self.acts {
            check_query("acts", &a.name, &a.reward)?;
            check_kind("acts", &a.kind)?;
            if a.factors.is_empty() {
                check_choices(&a.name, &a.field, &a.choices)?;
            } else if !a.choices.is_empty() || !a.field.is_empty() {
                let n = &a.name;
                return Err(err(
                    "acts",
                    format!("`{n}`: a factored act has no top-level field/choices"),
                ));
            } else {
                for f in &a.factors {
                    check_choices(&a.name, &f.field, &f.choices)?;
                    if let Some(p) = &f.propensity {
                        if !typed(p, FieldType::Number) {
                            return Err(err(
                                "acts",
                                format!(
                                    "`{}`: factor `{}` propensity field `{p}` must be a number \
                                     field",
                                    a.name, f.field
                                ),
                            ));
                        }
                    }
                }
                // The joint choice is one mixed-radix `u32` index (MAX_JOINT_CHOICES).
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
            names.push(&a.name);
        }
        for r in &self.ranks {
            check_kind("ranks", &r.decision)?;
            check_kind("ranks", &r.candidate)?;
            check_query("ranks", &r.name, &r.relevance)?;
            let bad = |m: String| err(&format!("ranks[{}]", r.name), m);
            if let Some(c) = &r.chosen {
                if !typed(c, FieldType::Bool) {
                    return Err(bad(format!("chosen field `{c}` must be a bool field")));
                }
            }
            if let Some(p) = &r.propensity {
                if r.chosen.is_none() {
                    return Err(bad("propensity needs a chosen field".to_string()));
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
            let bad = |m: &str| err("simulator", m);
            if sim.name.is_empty() {
                return Err(bad("a simulator needs a name"));
            }
            if self.acts.is_empty() {
                return Err(bad("a simulator responds to acts: declare at least one"));
            }
            let mut terms: Vec<&str> = sim.reward_terms.iter().map(String::as_str).collect();
            terms.extend(sim.curriculum.iter().map(|p| p.name.as_str()));
            if terms.iter().any(|t| t.is_empty()) || has_dups(&terms) {
                return Err(bad("reward terms and parameters need unique names"));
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
                "outcome, act and rank names must be unique",
            ));
        }
        if let Some(e) = self.explore_eps {
            if !(0.0..=1.0).contains(&e) {
                return Err(err("explore_eps", format!("{e} is not in 0..=1")));
            }
        }
        if let Some(r) = &self.rows {
            let mut keys: Vec<&str> = r.entities.iter().map(String::as_str).collect();
            keys.extend(r.group.as_deref());
            let reserved =
                |k: &str| k.is_empty() || k == "kind" || k == "ts_ms" || field(k).is_some();
            if r.entities.is_empty() || keys.iter().any(|k| reserved(k)) || has_dups(&keys) {
                return Err(err(
                    "rows",
                    "entity and group keys: at least one entity, unique, non-empty, not `kind`, \
                     `ts_ms` or a field name",
                ));
            }
        }
        match self
            .events
            .fields
            .iter()
            .find(|f| f.target_only == Some(false))
        {
            Some(f) => Err(err(
                "events",
                format!(
                    "field `{}`: target_only false is the default: omit it",
                    f.name
                ),
            )),
            None => Ok(()),
        }
    }

    /// The capability manifest Watt shows for this spec: one shadow capability per head, the
    /// first primary, scored by its derived metric. Arming stays the project's product code
    /// (`OpsCapability`), never the spec.
    #[must_use]
    pub fn manifest(&self, sdk_version: &str) -> crate::control::CapabilityManifest {
        use crate::control::{CapabilityEntry, CapabilityManifest, CapabilityMode, Direction};
        // (kind, derived metric, anchor) of a head.
        let head = |name: &str| -> (&'static str, &'static str, f64) {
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
                    ceiling: None,
                    primary: i == 0,
                    decided_by: None,
                    mode: CapabilityMode::Shadow,
                    live_status: None,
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
            outcome: None,
        }
    }

    /// Head order of the model: outcomes, then acts, then ranks, as declared.
    #[must_use]
    pub fn head_names(&self) -> Vec<&str> {
        self.outcomes
            .iter()
            .map(|o| o.name.as_str())
            .chain(self.acts.iter().map(|a| a.name.as_str()))
            .chain(self.ranks.iter().map(|r| r.name.as_str()))
            .collect()
    }

    /// Whether a trainer can imitate the logged policy of an act (the act teacher,
    /// [`crate::score::TEACHER_ACT`]): some act's choice (or factor choice) has its
    /// `p_<choice>` field on the events. The planner then sweeps teacher on/off
    /// (`meta::PlanInputs::act_teacher`).
    #[must_use]
    pub fn has_act_teacher(&self) -> bool {
        self.acts.iter().flat_map(ActDef::all_choices).any(|c| {
            let p = format!("p_{}", snake_case(c));
            self.events.fields.iter().any(|f| f.name == p)
        })
    }

    /// Label fields that are model inputs but should be target-only ([`FieldSpec::target_only`],
    /// `#[watt(target)]`): a rank's `chosen`, an act's or rank's `propensity`, and an act's
    /// logged-policy `p_<choice>` fields (snake_case of each choice). Advisory: one message per
    /// field; empty = clean. (An act's own choice field is covered by the act mask.)
    #[must_use]
    pub fn target_warnings(&self) -> Vec<String> {
        let mut wanted: Vec<(String, String)> = Vec::new();
        for a in &self.acts {
            if let Some(p) = &a.propensity {
                wanted.push((p.clone(), format!("act `{}` propensity", a.name)));
            }
            for f in &a.factors {
                if let Some(p) = &f.propensity {
                    wanted.push((p.clone(), format!("act `{}` factor propensity", a.name)));
                }
            }
            for c in a.all_choices() {
                let p = format!("p_{}", snake_case(c));
                wanted.push((p, format!("act `{}` logged policy output", a.name)));
            }
        }
        for r in &self.ranks {
            let fields = [(&r.chosen, "chosen"), (&r.propensity, "propensity")];
            for (f, what) in fields {
                if let Some(f) = f {
                    wanted.push((f.clone(), format!("rank `{}` {what}", r.name)));
                }
            }
        }
        let mut out = Vec::new();
        for (name, why) in wanted {
            let input = self
                .events
                .fields
                .iter()
                .any(|f| f.name == name && !f.is_target());
            let msg = format!("field `{name}` ({why}) is a model input: mark it #[watt(target)]");
            if input && !out.contains(&msg) {
                out.push(msg);
            }
        }
        out
    }

    /// Content id of the spec (`fnv1a` of its canonical JSON, hex).
    #[must_use]
    pub fn version_id(&self) -> String {
        format!("{:016x}", crate::hash::fnv1a_64(self.to_json().as_bytes()))
    }
}

/// Which champion head serves each head of a candidate spec, for rescoring the champion when
/// the head set changed (`watt-rl try --drop-head` / `--add-outcome`, a sync that adds or drops
/// an outcome). Built by [`head_map`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadMap {
    /// Per candidate head ([`ProjectSpec::head_names`] order): the champion's head index (in
    /// its own `head_names` order) with the same name, the same kind (outcome / act / rank) and
    /// the same type; `None` = a new head (no champion score).
    pub shared: Vec<Option<usize>>,
    /// Candidate heads with `shared == None`, in candidate order.
    pub added: Vec<String>,
    /// Champion heads the candidate does not share, in champion order: removed, or kept by
    /// name with a changed kind, value type or act choices (such a head is in `added` too).
    pub dropped: Vec<String>,
}

impl HeadMap {
    /// Same head set: every candidate head shared and nothing dropped.
    #[must_use]
    pub fn unchanged(&self) -> bool {
        self.added.is_empty() && self.dropped.is_empty()
    }
}

/// A head's identity for [`head_map`]: what must match for the champion's prediction to be
/// scored on the candidate's labels. A changed query, decision kind or reward is fine (the
/// champion is rescored on the candidate's labels); a changed value type, outcome scope,
/// choice set or rank `chosen` field is not (each is a different estimand).
#[derive(Debug, PartialEq, Eq)]
enum HeadSig<'a> {
    /// Value type (`None`: the query does not parse, never shared) and stream: a changed
    /// scope is another estimand (the entity's future vs the fleet's).
    Outcome(Option<ValueType>, Scope),
    /// Single-discrete: one choice list; factored: one per factor.
    Act(Vec<&'a [String]>),
    /// The rank's `chosen` field.
    Rank(Option<&'a str>),
}

impl ProjectSpec {
    fn head_sigs(&self) -> Vec<(&str, HeadSig<'_>)> {
        let outcomes = self.outcomes.iter().map(|o| {
            let t = Query::parse(&o.query).ok().map(|q| q.value_type());
            (o.name.as_str(), HeadSig::Outcome(t, o.stream()))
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

/// Map `candidate`'s heads onto `champion`'s (see [`HeadMap`]): a head is shared when the
/// champion has a head of the same name and kind whose value type and scope (outcomes),
/// choices (acts, per factor) or `chosen` field (ranks) are the same.
#[must_use]
pub fn head_map(champion: &ProjectSpec, candidate: &ProjectSpec) -> HeadMap {
    let old = champion.head_sigs();
    let new = candidate.head_sigs();
    let ok = |s: &HeadSig<'_>| !matches!(s, HeadSig::Outcome(None, _));
    let shared: Vec<Option<usize>> = new
        .iter()
        .map(|(n, s)| old.iter().position(|(m, t)| m == n && t == s && ok(s)))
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
        /// Positive labels among `rows` (bool heads). A one-class lockbox can't rank anything:
        /// fewer than [`MIN_CLASS_ROWS`] of either class is "not judged" in [`decide`].
        positives: Option<u64>,
        /// Number heads: labelled lockbox rows whose label differs from the most common label
        /// value ([`crate::score::off_mode`]). A near-constant lockbox can't separate models
        /// (every MAE is the distance to that value): fewer than [`MIN_CLASS_ROWS`] is "not
        /// judged" in [`decide`], like a one-class bool head. `None` = not computed.
        off_mode: Option<u64>,
        candidate: f64,
        /// The champion rescored on the same rows.
        champion: Option<f64>,
        /// The live decision path (hand rules / recorded actions) on the same rows.
        live: Option<f64>,
        /// Paired lower confidence bound of `candidate - max(champion, live)`.
        lcb: Option<f64>,
        leak_suspected: bool,
        /// Labelled lockbox rows left out because they precede the champion's training cutoff
        /// ([`JobEval::champion_cutoff_ms`]): the champion trained on them, so neither it nor
        /// the candidate (nor `live`) is scored there and `rows` / `positives` / `off_mode`
        /// count only the rest. A head that is then too thin is [`CHAMPION_TRAINED_ON_LOCKBOX`]
        /// in [`decide`], never a free win. `None` (omitted) = no cutoff applied.
        trained_rows: Option<u64>,
        /// Per-block evidence (`docs/FACTOR_DOWN.md` §2, [`crate::rolling`], [`RollingOrigin`]):
        /// this head scored on each evidence block after the eval's lineage cutoff
        /// ([`JobEval::lineage_cutoff_ms`]), oldest first. Empty (omitted) = not computed; [`crate::rolling::decide_posterior`]
        /// then has no paired evidence on the head. Shadow only: [`decide`] ignores it.
        origins: Vec<RollingOrigin>,
    }
}

wire_object! {
    /// One head's scores on one evidence block (`docs/FACTOR_DOWN.md` §2, score-before-train:
    /// every model here trained only on rows before the eval's lineage cutoff, and this block
    /// lies after it). The unit [`crate::rolling::decide_posterior`] pairs.
    ///
    /// Contract for the eval writer:
    /// - Blocks: [`crate::rolling::evidence_blocks`] of the head's labelled rows strictly after
    ///   `max(lineage_cutoff_ms, champion_cutoff_ms)`: contiguous in time, `⌊√n⌋` labelled rows
    ///   each (`n`: the head's rows after the cutoff). `watt_rl_sdk::block_labels` cuts the
    ///   labels per block; one entry per block, oldest first, `origin_ms` = the block start.
    /// - Scores: the head's own metric ([`derived_metric`], the same function as the
    ///   aggregate `OutcomeEval` scores) over the labelled rows in the block only, for the
    ///   candidate, the champion and the live path on the same rows (paired).
    /// - A block with no finite candidate score is omitted. `champion` / `live` are `None`
    ///   where that scorer has no finite score in the block.
    /// - Older writers emit one entry per dataset-sync window
    ///   ([`crate::rolling::rolling_origins`], cut by `watt_rl_sdk::origin_labels`) instead: the
    ///   same shape, read the same way, usually too few entries to judge a head.
    pub struct RollingOrigin ("eval.rolling_origin") {
        /// Window start (inclusive), ms since the epoch.
        origin_ms: i64,
        /// Labelled rows of the head in the window.
        rows: u64,
        candidate: f64,
        champion: Option<f64>,
        live: Option<f64>,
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
        /// The packed candidate this eval scores (`job_eval-<name>.json`; `eval-<name>.json` is
        /// its training summary); `None` (omitted) for a single-model job.
        candidate: Option<String>,
        /// The auxiliary training target, if any: [`crate::score::TEACHER_LIVE`] when the
        /// trainer imitated the outcomes' live baselines early in training
        /// ([`crate::score::live_targets`]). A training target only: eval and [`decide`] are
        /// unchanged. Omitted when unset.
        teacher: Option<String>,
        /// The champion's training cutoff: it trained (train + val) on exactly the records with
        /// `ts_ms <` this, so every head of this eval (champion, candidate and live alike) is
        /// scored only on lockbox rows with `ts_ms >=` it (`watt_rl_sdk::exclude_champion_training`).
        /// Source: the champion's promoted ledger row's `lockbox` →
        /// `LockboxManifest::lockbox_from_ms` (else that row's `ts_ms`, an upper bound).
        /// `None` (omitted) = no champion, or no cutoff known.
        champion_cutoff_ms: Option<i64>,
        /// The champion's own head names (from the spec it trained on: its manifest's
        /// `spec_version`). [`decide`] tells a head-set migration (no name in common: judged
        /// vs live) from a champion that shares heads but came back unscored (not judged:
        /// [`CHAMPION_UNSCORABLE`]) by name, never by whether a score came back. `None`
        /// (omitted) with a champion and no champion score anywhere is unscorable too.
        champion_heads: Option<Vec<String>>,
        /// The rolling-origin lineage cutoff ([`crate::rolling::lineage_cutoff_ms`]): the max
        /// training cutoff over the candidate, its teachers and its champion, inherited through
        /// their teachers and champions. Every [`OutcomeEval::origins`] window starts at or
        /// after it. `None` (omitted) = not computed.
        lineage_cutoff_ms: Option<i64>,
        /// The model identity (a model name or champion sha256) of the teacher the candidate
        /// distilled from, if any ([`Self::teacher`] is the training target, e.g. `live`, not a
        /// model): a lineage parent for [`crate::rolling::lineage_cutoff_ms`]. Omitted when
        /// unset.
        teacher_model: Option<String>,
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

wire_object! {
    /// One lockbox row the candidate gets confidently wrong.
    pub struct DisagreementRow ("eval.disagreement") {
        /// The tape record: `<shard key>#<record index>`.
        event_ref: String,
        entity: u64,
        ts_ms: i64,
        label: f64,
        /// The candidate's prediction (probability, value or choice score) for the label.
        score: f64,
        confidence: f64,
    }
}

wire_object! {
    /// One head's top disagreements, worst first ([`top_disagreements`]).
    pub struct EvalDisagreements ("eval.disagreements") {
        head: String,
        rows: Vec<DisagreementRow>,
    }
}

wire_object! {
    /// The R2 artifact next to `eval.json` that [`JobEval::disagreements`] points at.
    pub struct JobDisagreements ("eval.job_disagreements") {
        schema: u32,
        job_id: String,
        heads: Vec<EvalDisagreements>,
        /// The packed candidate (`disagreements-<name>.json`); omitted for a single model.
        candidate: Option<String>,
    }
}

/// Most rows [`top_disagreements`] keeps per head.
pub const MAX_DISAGREEMENTS: usize = 200;

/// `|score - label| * confidence`, the disagreement rank (non-finite ranks last).
#[must_use]
pub fn disagreement(r: &DisagreementRow) -> f64 {
    let d = (r.score - r.label).abs() * r.confidence;
    if d.is_finite() {
        d
    } else {
        f64::NEG_INFINITY
    }
}

/// The top `n` (at most [`MAX_DISAGREEMENTS`]) rows of `head` by [`disagreement`], worst first;
/// ties keep lockbox order. What `watt-train eval` writes and `watt-rl audit` reads.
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

/// Fewest labelled lockbox rows an outcome needs before [`decide`] judges it.
pub const MIN_JUDGED_ROWS: u64 = 20;

/// Fewest lockbox labels of each class a bool outcome needs before [`decide`] judges it, and
/// fewest labels off the most common value a number outcome needs ([`OutcomeEval::off_mode`]):
/// [`crate::score::MIN_POWER_ROWS`]. Below it a win or a loss is noise (AUC ±0.17 at 18/49),
/// so the head is "not judged: lockbox underpowered"; the tape builder moves the lockbox
/// cutoff back (to a cap) to reach it.
pub const MIN_CLASS_ROWS: u64 = crate::score::MIN_POWER_ROWS;

/// [`decide`]'s note on a new head judged against `live` alone.
pub const NEW_HEAD_VS_LIVE: &str = "new head: judged vs live only (no champion score)";

/// [`decide`]'s reason when a champion exists but could not be rescored on the heads it shares
/// with the candidate (or its heads are unknown and nothing was rescored): not judged, never
/// the head-set-migration path (that needs no head name in common, per
/// [`JobEval::champion_heads`]).
pub const CHAMPION_UNSCORABLE: &str = "not judged: champion unscorable";

/// [`decide`]'s reason when every judged head is new (vs live only) although the champion
/// shares heads with the candidate: a promotion needs a beat over the champion itself.
pub const NO_HEAD_VS_CHAMPION: &str =
    "no head judged against the champion: shared heads were not judged, new heads beat live only";

/// [`decide`]'s note on a head left too thin to judge once the lockbox rows the champion
/// trained on are excluded ([`OutcomeEval::trained_rows`]).
pub const CHAMPION_TRAINED_ON_LOCKBOX: &str = "not judged: champion trained on the lockbox";

/// [`decide`]'s reason for not judging a new head with no `live` score.
pub const NEW_HEAD_UNJUDGED: &str = "new head: no champion or live score";

/// Promotion rule (invariant 5): **Promote** on a strict beat on every outcome over the better
/// of the rescored champion and the live path, with a positive LCB where computed; **Hold**
/// when every outcome beats but some LCB is not positive; otherwise **Reject**. A suspected
/// leak or a non-finite score rejects. With no champion and no live path, any finite score
/// promotes (a project's very first model). A project with no champion at all seeds Gen 1
/// through [`bootstrap`] instead. Outcomes with fewer than [`MIN_JUDGED_ROWS`] labelled lockbox
/// rows are noted and skipped; if every outcome is skipped nothing was judged and the job
/// **Hold**s (no evidence yet: never a loss, and [`crate::control::classify_failure`] classes
/// the reason [`crate::control::ReasonClass::NotJudged`], never a failure).
///
/// Head-set changes ([`head_map`]): a head with no `champion` score while the job has a
/// champion (`champion_sha256`) is a **new head**. With a `live` score it is judged against
/// `live` only and noted ([`NEW_HEAD_VS_LIVE`]); without one it is not judged
/// ([`NEW_HEAD_UNJUDGED`]), like a thin head. A dropped head is simply absent from the eval.
///
/// Champion training rows ([`JobEval::champion_cutoff_ms`]): every score is over the lockbox
/// rows after the champion's training cutoff only. A head those exclusions leave too thin, or
/// with no champion score although rows were excluded (the champion is not missing the head,
/// it only scored nothing past its cutoff), is [`CHAMPION_TRAINED_ON_LOCKBOX`]: noted and not
/// judged, never judged vs live alone.
#[must_use]
pub fn decide(eval: &JobEval) -> Decision {
    let mut reasons = Vec::new();
    let mut hold = false;
    if eval.outcomes.is_empty() {
        reasons.push("no outcomes scored".to_string());
    }
    let mut scored = 0usize;
    let mut skipped = Vec::new();
    let mut notes = Vec::new();
    let mut new_skipped = false;
    // Judged heads the champion was rescored on (not new heads judged vs live only).
    let mut vs_champion = 0usize;
    for o in &eval.outcomes {
        // Rows the champion trained on were excluded: a head too thin after that is noted as
        // such ("not judged: champion trained on the lockbox"), never a free win.
        let trained = o.trained_rows.filter(|n| *n > 0);
        let why = |detail: String| {
            match trained {
            Some(n) => format!(
                "{}: {CHAMPION_TRAINED_ON_LOCKBOX} ({n} labelled rows precede its training cutoff; {detail})",
                o.name
            ),
            None => format!("{}: {detail}", o.name),
        }
        };
        if trained.is_some() && eval.champion_sha256.is_some() && o.champion.is_none() {
            skipped.push(why(format!(
                "no champion score on the {} rows after it",
                o.rows
            )));
            continue;
        }
        // Too few labelled lockbox rows to judge: noted, never failing the job.
        if let Some(p) = o
            .positives
            .filter(|p| (*p).min(o.rows.saturating_sub(*p)) < MIN_CLASS_ROWS)
        {
            skipped.push(why(format!(
                "lockbox underpowered: {p} of {} labels positive, fewer than {MIN_CLASS_ROWS} of one class (not judged)",
                o.rows
            )));
            continue;
        }
        // A near-constant number lockbox: the same rule as a one-class bool head.
        if let Some(n) = o.off_mode.filter(|n| *n < MIN_CLASS_ROWS) {
            skipped.push(why(format!(
                "lockbox underpowered: {n} of {} labels differ from the most common value, fewer than {MIN_CLASS_ROWS} (not judged)",
                o.rows
            )));
            continue;
        }
        if o.rows < MIN_JUDGED_ROWS {
            skipped.push(why(format!(
                "{} labelled lockbox rows < {MIN_JUDGED_ROWS} (not judged)",
                o.rows
            )));
            continue;
        }
        let new_head = eval.champion_sha256.is_some() && o.champion.is_none();
        if new_head {
            if o.live.is_none() {
                skipped.push(format!("{}: {NEW_HEAD_UNJUDGED} (not judged)", o.name));
                new_skipped = true;
                continue;
            }
            notes.push(format!("{}: {NEW_HEAD_VS_LIVE}", o.name));
        } else if o.champion.is_some() {
            vs_champion += 1;
        }
        scored += 1;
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
    // Beating live alone never promotes over a champion that shares heads: at least one
    // judged head must beat the champion itself. Only a champion with no head in common (a
    // full head-set migration) is judged vs live alone.
    if eval.champion_sha256.is_some() {
        let any_score = eval.outcomes.iter().any(|o| o.champion.is_some());
        // Heads the champion shares with the candidate, by name (its own spec's heads).
        let shared: Vec<&str> = match &eval.champion_heads {
            Some(heads) => eval
                .outcomes
                .iter()
                .filter(|o| heads.contains(&o.name))
                .map(|o| o.name.as_str())
                .collect(),
            None => Vec::new(),
        };
        let unscored = !shared.is_empty()
            && eval
                .outcomes
                .iter()
                .filter(|o| shared.contains(&o.name.as_str()))
                .all(|o| o.champion.is_none());
        if unscored || (eval.champion_heads.is_none() && !any_score) {
            reasons.push(format!(
                "{CHAMPION_UNSCORABLE}{}",
                if shared.is_empty() {
                    String::new()
                } else {
                    format!(" (shared heads: {})", shared.join(", "))
                }
            ));
        } else if (any_score || !shared.is_empty()) && vs_champion == 0 && scored > 0 {
            reasons.push(NO_HEAD_VS_CHAMPION.to_string());
        }
    }
    if scored == 0 && !eval.outcomes.is_empty() {
        reasons.push(if new_skipped {
            format!(
                "no outcome judged (each needs {MIN_JUDGED_ROWS}+ labelled lockbox rows and a \
                 champion or live score)"
            )
        } else {
            format!("no outcome has {MIN_JUDGED_ROWS}+ labelled lockbox rows")
        });
    }
    // Nothing judged (every outcome thin, underpowered or without a bar) is no evidence yet:
    // Hold, never a loss and never a failure. A loss on any judged head still rejects.
    let kind = if reasons.is_empty() {
        DecisionKind::Promote
    } else if (scored == 0 && !eval.outcomes.is_empty())
        || (hold && reasons.iter().all(|r| r.contains("LCB")))
    {
        DecisionKind::Hold
    } else {
        DecisionKind::Reject
    };
    reasons.extend(notes);
    reasons.extend(skipped);
    let d = Decision { kind, reasons };
    #[cfg(test)]
    crate::rolling::tests::shadow(eval, &d);
    d
}

/// The reason a sweep's runner-up carries ([`one_promotion_per_sweep`]).
pub const SWEEP_RUNNER_UP_REASON: &str = "a better candidate of the same sweep promoted";

/// One promotion per sweep. Every job (or packed candidate) of a sweep is decided against the
/// champion released at its own hash time, so two can both pass [`decide`] without ever being
/// compared. Apply this once every job of the sweep has a decision: of the `Promote`s, only the
/// one with the highest primary-head (the spec's first outcome) lockbox score promotes (ties:
/// the smaller `job_id`, then `candidate`); every other `Promote` becomes `Hold` with
/// [`SWEEP_RUNNER_UP_REASON`]. Returns the winner's index. `evals[i]` pairs with `decisions[i]`.
pub fn one_promotion_per_sweep(evals: &[JobEval], decisions: &mut [Decision]) -> Option<usize> {
    let primary = |e: &JobEval| {
        e.outcomes
            .first()
            .map_or(f64::NEG_INFINITY, |o| o.candidate)
    };
    let winner = (0..evals.len().min(decisions.len()))
        .filter(|&i| decisions[i].kind == DecisionKind::Promote)
        .max_by(|&i, &j| {
            primary(&evals[i])
                .total_cmp(&primary(&evals[j]))
                .then_with(|| evals[j].job_id.cmp(&evals[i].job_id))
                .then_with(|| evals[j].candidate.cmp(&evals[i].candidate))
        })?;
    for (i, d) in decisions.iter_mut().enumerate() {
        if i != winner && d.kind == DecisionKind::Promote {
            d.kind = DecisionKind::Hold;
            d.reasons.push(SWEEP_RUNNER_UP_REASON.to_string());
        }
    }
    Some(winner)
}

/// [`bootstrap`]'s reason on the promoted ledger row.
pub const BOOTSTRAP_REASON: &str = "bootstrap: first champion (no incumbent)";

/// The single exception to "only the lockbox promotes" (and still lockbox-scored): a project
/// with **no champion yet** seeds Gen 1 from its eval'd candidates. Returns the index into
/// `evals` of the one with the highest primary-head (the spec's first outcome) lockbox score,
/// among those with a finite primary score and no head leak-suspected, and a Promote decision
/// with [`BOOTSTRAP_REASON`] for MC to ledger. Ties go to the smaller `job_id`. `None` when any
/// eval carries a champion (Gen 2+ is [`decide`]'s strict beat) or nothing qualifies.
/// Capabilities stay shadow: this picks the champion, it never flips a capability live.
#[must_use]
pub fn bootstrap(evals: &[JobEval]) -> Option<(usize, Decision)> {
    if evals
        .iter()
        .any(|e| e.champion_sha256.is_some() || e.outcomes.iter().any(|o| o.champion.is_some()))
    {
        return None;
    }
    let primary = |e: &JobEval| {
        let p = e.outcomes.first()?;
        (p.candidate.is_finite() && !e.outcomes.iter().any(|o| o.leak_suspected))
            .then_some(p.candidate)
    };
    let best = evals
        .iter()
        .enumerate()
        .filter_map(|(i, e)| Some((i, primary(e)?)))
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
                schema_hash: "00ab".into(),
            },
            outcomes: vec![OutcomeDef {
                name: "measure_alert".into(),
                query: "occurs(JobBooked).within(7d).at(Inbound)".into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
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
            }],
            ranks: Vec::new(),
            simulator: None,
            latency_us: Some(5000),
            rows: None,
            explore_eps: None,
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
        let mut b = s;
        b.acts.clear();
        assert!(msg(b).contains("responds to acts"));
        assert!(ProjectSpec::from_json(
            &json.replace("\"reward\"", "\"scope\":\"galaxy\",\"reward\"")
        )
        .is_err());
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
            trained_rows: None,
            origins: Vec::new(),
            positives: None,
            off_mode: None,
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
        let mut empty = o("b", f64::NAN, None, None);
        empty.rows = 0;
        let d = decide(&ev(vec![o("a", 0.9, Some(0.8), None), empty.clone()]));
        assert_eq!(
            d.kind,
            DecisionKind::Promote,
            "an unlabelled head is skipped"
        );
        assert!(d.reasons[0].contains("not judged"));
        // Nothing judged is no evidence (#68): Hold, never a loss.
        assert_eq!(k(vec![empty]), DecisionKind::Hold);
        let mut thin = o("act", 0.0, None, Some(0.0));
        thin.rows = MIN_JUDGED_ROWS - 1;
        let d = decide(&ev(vec![o("a", 0.9, Some(0.8), None), thin.clone()]));
        assert_eq!(d.kind, DecisionKind::Promote, "a 2-row act head can't veto");
        thin.rows = MIN_JUDGED_ROWS;
        assert_eq!(
            k(vec![o("a", 0.9, Some(0.8), None), thin]),
            DecisionKind::Reject,
            "judged at the minimum: a tie loses"
        );
        let e = ev(vec![o("a", 0.9, Some(0.8), None)]);
        assert_eq!(JobEval::from_json(&e.to_json()).unwrap(), e);
        // A one-class bool lockbox: AUC is undefined (0.5 for every model), so not judged.
        let mut one_class = o("promoted", 0.5, Some(0.5), None);
        one_class.positives = Some(1);
        let d = decide(&ev(vec![o("a", 0.9, Some(0.8), None), one_class.clone()]));
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
        assert!(d
            .reasons
            .iter()
            .any(|r| r.contains("1 of 100") && r.contains("not judged")));
        one_class.positives = Some(50);
        assert_eq!(
            k(vec![one_class]),
            DecisionKind::Reject,
            "two classes: a tie loses"
        );
        // A near-constant number lockbox (e.g. 0 of 41 non-zero Elo gains): not judged, so
        // the other heads alone decide.
        let mut flat = o("elo_gain", -0.09, None, Some(-5.8));
        flat.off_mode = Some(0);
        let d = decide(&ev(vec![o("a", 0.9, Some(0.8), None), flat.clone()]));
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
        assert!(d
            .reasons
            .iter()
            .any(|r| r.contains("elo_gain: lockbox underpowered: 0 of 100")
                && r.contains("differ from the most common value")
                && r.contains("not judged")));
        flat.off_mode = Some(MIN_CLASS_ROWS);
        flat.candidate = -6.0;
        assert_eq!(
            k(vec![o("a", 0.9, Some(0.8), None), flat]),
            DecisionKind::Reject,
            "enough spread: judged, and a loss rejects"
        );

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

        // One promotion per sweep: the runner-up holds.
        let sweep = [
            ev(vec![o("a", 0.91, Some(0.8), None)]),
            {
                let mut e = ev(vec![o("a", 0.95, Some(0.8), None)]);
                e.job_id = "k".into();
                e
            },
            ev(vec![o("a", 0.5, Some(0.8), None)]),
        ];
        let mut ds: Vec<Decision> = sweep.iter().map(decide).collect();
        assert_eq!(one_promotion_per_sweep(&sweep, &mut ds), Some(1));
        let kinds: Vec<DecisionKind> = ds.iter().map(|d| d.kind).collect();
        assert_eq!(
            kinds,
            [
                DecisionKind::Hold,
                DecisionKind::Promote,
                DecisionKind::Reject
            ]
        );
        assert!(ds[0].reasons.iter().any(|r| r == SWEEP_RUNNER_UP_REASON));
        let mut none: Vec<Decision> = sweep[2..].iter().map(decide).collect();
        assert_eq!(one_promotion_per_sweep(&sweep[2..], &mut none), None);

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
        let mut leaky = sweep.clone();
        leaky[1].outcomes[1].leak_suspected = true;
        assert_eq!(
            leaky[bootstrap(&leaky).unwrap().0].job_id,
            "004",
            "leak guard"
        );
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
            off_mode: None,
            candidate: c,
            champion: ch,
            live,
            lcb: None,
            leak_suspected: false,
            trained_rows: None,
            origins: Vec::new(),
        }
    }

    const CH: Option<&str> = Some("cccc");

    /// #62: a logger whose shield vetoes about half the decisions and records the vetoed
    /// model's tiny probability (p ~ 0.01, true ~ 1), under a near-constant fleet-wide reward.
    /// Plain IPS scored a policy matching the vetoed picks at ~30x the reward; the act head's
    /// estimator is SNIPS (`crate::score::act_value`, the one scorer eval and rescore use), so
    /// the candidate scores the reward itself, ties live, and `decide` cannot promote it.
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
        let act = OutcomeEval {
            metric: "act_value".into(),
            rows: 104,
            positives: None,
            ..head("node_role", snips, Some(live), Some(live))
        };
        let d = decide(&eval_with(CH, vec![act]));
        assert_ne!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
    }

    /// A factored act scored by per-factor IPS (`rows` = decisions with per-factor
    /// propensities, `crate::score::factored_rows`) with too few rows is "not judged": it
    /// never blocks a promotion the other heads earn, and never carries one alone, however
    /// its (noisy) score compares.
    #[test]
    fn decide_never_judges_an_underpowered_factored_act() {
        let factored = |rows: u64, c: f64, ch: Option<f64>, live: Option<f64>| OutcomeEval {
            metric: "act_value".into(),
            rows,
            positives: None,
            ..head("next_config", c, ch, live)
        };
        let not_judged = |d: &Decision, rows: u64| {
            let want = format!(
                "next_config: {rows} labelled lockbox rows < {MIN_JUDGED_ROWS} (not judged)"
            );
            assert!(d.reasons.contains(&want), "{:?}", d.reasons);
        };
        // A losing factored score does not block the judged head's promotion.
        let d = decide(&eval_with(
            CH,
            vec![
                head("beats_incumbent", 0.9, Some(0.8), Some(0.7)),
                factored(12, -5.0, Some(3.0), Some(1.0)),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
        not_judged(&d, 12);
        // A winning factored score alone does not promote (not judged: Hold, #68).
        let d = decide(&eval_with(
            CH,
            vec![factored(12, 9.0, Some(1.0), Some(1.0))],
        ));
        assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
        not_judged(&d, 12);
        // No usable row (no per-factor propensity, or the champion scored nothing: `None`):
        // not judged, never a new head judged vs live.
        let d = decide(&eval_with(
            CH,
            vec![
                head("beats_incumbent", 0.9, Some(0.8), Some(0.7)),
                factored(0, f64::NAN, None, Some(1.0)),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
        not_judged(&d, 0);
        assert!(!d.reasons.iter().any(|r| r.contains(NEW_HEAD_VS_LIVE)));
        // Powered: judged like any act.
        let d = decide(&eval_with(
            CH,
            vec![
                head("beats_incumbent", 0.9, Some(0.8), Some(0.7)),
                factored(MIN_JUDGED_ROWS, -5.0, Some(3.0), Some(1.0)),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Reject, "{:?}", d.reasons);
    }

    #[test]
    fn decide_new_head_with_live_is_judged_vs_live_only() {
        let d = decide(&eval_with(
            CH,
            vec![
                head("a", 0.9, Some(0.8), None),
                head("new", 0.7, None, Some(0.6)),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
        assert_eq!(d.reasons, [format!("new: {NEW_HEAD_VS_LIVE}")]);
        let d = decide(&eval_with(
            CH,
            vec![
                head("a", 0.9, Some(0.8), None),
                head("new", 0.6, None, Some(0.6)),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Reject, "a tie with live loses");
        assert!(d.reasons.iter().any(|r| r.contains("does not beat 0.6000")));
        assert!(d.reasons.iter().any(|r| r.contains(NEW_HEAD_VS_LIVE)));
    }

    #[test]
    fn beating_live_alone_never_promotes_over_a_champion_with_shared_heads() {
        // The shared head is underpowered (not judged); the new head beats live only.
        let mut shared = head("beats_incumbent", 0.51, Some(0.645), Some(0.5));
        shared.positives = Some(18);
        shared.rows = 49;
        let d = decide(&eval_with(
            CH,
            vec![shared, head("margin", -0.07, None, Some(-0.79))],
        ));
        assert_eq!(d.kind, DecisionKind::Reject, "{:?}", d.reasons);
        assert!(
            d.reasons.iter().any(|r| r == NO_HEAD_VS_CHAMPION),
            "{:?}",
            d.reasons
        );
        // A full head-set migration (the champion's spec shares no head name): live decides.
        let mut e = eval_with(CH, vec![head("margin", -0.07, None, Some(-0.79))]);
        e.champion_heads = Some(vec!["edge_autonomy".into()]);
        let d = decide(&e);
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
        // A judged shared head that beats the champion lets the new head ride on live.
        let d = decide(&eval_with(
            CH,
            vec![
                head("a", 0.9, Some(0.8), None),
                head("margin", -0.07, None, Some(-0.79)),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
    }

    #[test]
    fn an_unscorable_champion_is_never_the_migration_path() {
        let live_only = || {
            vec![
                head("margin", -0.07, None, Some(-0.79)),
                head("action", 3.6, None, Some(2.1)),
            ]
        };
        // #51: the champion shares heads by name but came back unscored: not judged.
        let mut e = eval_with(CH, live_only());
        e.champion_heads = Some(vec!["margin".into(), "beats_incumbent".into()]);
        let d = decide(&e);
        assert_eq!(d.kind, DecisionKind::Reject, "{:?}", d.reasons);
        assert!(
            d.reasons
                .iter()
                .any(|r| r.starts_with(CHAMPION_UNSCORABLE) && r.contains("margin")),
            "{:?}",
            d.reasons
        );
        // Heads unknown and nothing rescored: unscorable too (can't tell a migration).
        let d = decide(&eval_with(CH, live_only()));
        assert!(
            d.reasons.iter().any(|r| r.starts_with(CHAMPION_UNSCORABLE)),
            "{:?}",
            d.reasons
        );
        // A real migration: the champion's spec shares no head name -> judged vs live.
        let mut e = eval_with(CH, live_only());
        e.champion_heads = Some(vec!["edge_autonomy".into()]);
        assert_eq!(
            decide(&e).kind,
            DecisionKind::Promote,
            "{:?}",
            decide(&e).reasons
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
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
        assert!(d
            .reasons
            .iter()
            .any(|r| r.starts_with("node_drop: lockbox underpowered")));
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

    /// #68: a lockbox too thin to judge any head is no evidence yet: Hold (never Reject, and
    /// its reason never classes as a failure); a loss on any judged head still rejects.
    #[test]
    fn nothing_judged_holds_and_a_judged_loss_rejects() {
        use crate::control::{classify_failure, ReasonClass};
        let thin = |name: &str| {
            let mut h = head(name, 0.9, Some(0.5), Some(0.5));
            (h.rows, h.positives) = (MIN_JUDGED_ROWS - 1, None);
            h
        };
        let mut underpowered = head("b", 0.9, Some(0.5), None);
        underpowered.positives = Some(1);
        let mut new_head = head("new", 0.9, None, None);
        new_head.rows = 100;
        for (champion, outs) in [
            (CH, vec![thin("a"), underpowered.clone()]),
            (None, vec![thin("a")]),
            (CH, vec![thin("a"), new_head]),
        ] {
            let d = decide(&eval_with(champion, outs));
            assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
            let first = &d.reasons[0];
            assert!(first.starts_with("no outcome"), "{:?}", d.reasons);
            assert_eq!(classify_failure(first), ReasonClass::NotJudged, "{first}");
        }
        let d = decide(&eval_with(
            CH,
            vec![thin("a"), head("c", 0.4, Some(0.5), None)],
        ));
        assert_eq!(d.kind, DecisionKind::Reject, "{:?}", d.reasons);
    }

    #[test]
    fn decide_new_head_without_live_is_not_judged() {
        let d = decide(&eval_with(
            CH,
            vec![
                head("a", 0.9, Some(0.8), None),
                head("new", 0.1, None, None),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
        assert_eq!(
            d.reasons,
            [format!("new: {NEW_HEAD_UNJUDGED} (not judged)")]
        );
        // A NaN on an unjudged new head can't reject either.
        let d = decide(&eval_with(
            CH,
            vec![
                head("a", 0.9, Some(0.8), None),
                head("new", f64::NAN, None, None),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Promote);
        // Only new heads and none judged: hold (no evidence, #68), saying why.
        let d = decide(&eval_with(CH, vec![head("new", 0.9, None, None)]));
        assert_eq!(d.kind, DecisionKind::Hold);
        assert!(
            d.reasons.iter().any(|r| r.starts_with("no outcome judged")),
            "{:?}",
            d.reasons
        );
        // Shared heads still need a strict beat.
        let d = decide(&eval_with(
            CH,
            vec![
                head("a", 0.7, Some(0.8), None),
                head("new", 0.9, None, None),
            ],
        ));
        assert_eq!(d.kind, DecisionKind::Reject);
    }

    #[test]
    fn decide_without_a_champion_is_the_first_model_rule() {
        let d = decide(&eval_with(None, vec![head("a", 0.6, None, None)]));
        assert_eq!(d.kind, DecisionKind::Promote);
        assert!(d.reasons.is_empty(), "no new-head note without a champion");
        let d = decide(&eval_with(None, vec![head("a", 0.6, None, Some(0.7))]));
        assert_eq!(d.kind, DecisionKind::Reject);
        assert!(!d.reasons.iter().any(|r| r.contains("new head")));
    }

    fn three_heads() -> ProjectSpec {
        let mut s = asg_spec();
        s.outcomes.push(OutcomeDef {
            name: "spend".into(),
            query: "value(amount).sum().within(1d)".into(),
            quantiles: Vec::new(),
            live: None,
            scope: None,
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
}
