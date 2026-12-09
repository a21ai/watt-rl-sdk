# Watt minimal interface: build plan and contracts

Design: `~/.area21/docs/watt_minimal_interface.md` (Harrison-approved, 2026-12-04).
Baseline: `watt-rl-sdk` + `watt-client` src = **52,138 LOC** (wip/next `dc9f1d1`). Target ≈ 15k.

## Ownership

| Piece | Owner | Lives in |
|---|---|---|
| `#[derive(watt::Event)]`, `#[derive(watt::Category)]` (zero-dep proc macro) | SDK | `watt-derive` |
| Event schema, tokenizer (`encode` into a fixed slot), tape writer | SDK | `watt-rl-sdk::event` |
| Outcome DSL + the one outcome evaluator (labels), spec wire types, `decide` | SDK (schema) | `watt-train-schema::{spec, outcome}` |
| `Project::...sync()` (tape + spec to Watt) | SDK | `watt-client::project` |
| `Mind` (one runtime: handles, cached heads, `choose`, lock-free swap, report ring) | SDK | `watt-rl-sdk::mind` |
| `watt` researcher CLI | SDK | `watt-client` bin `watt` |
| Labels from tape + spec, derived heads/losses, SSL always on, **eval in the job** | Watt Training | `watt-train` |
| Job lifecycle: plan from spec, lockbox release after model hash, one ledger row per job, promote on strict beat, install, CLI APIs | Watt ops | Mission Control |

## Contracts

**C1. Event tape.** One WT02 record per event, written by `sync` in stream order:
- `tenant_id` = entity (fnv of the `#[watt(entity)]` value), `stream_id` = kind id, `ts_ms`;
- `features` = the derived slot: numbers as `symlog(x)`, bools as exactly `0.0`/`1.0` (no
  symlog), enums one-hot (width = variant count);
- `emb` = the `#[watt(text)]` embedding;
- **no labels, no actions**: labels are computed from the tape by the outcome evaluator, so an
  outcome edit (`watt try`) needs no client rebuild.
- "Future" = later stream position within the entity (same-ms safe).

**C2. Spec** (`spec::ProjectSpec`, posted on every `sync`, versioned by content hash):
event schema (kinds, fields with type and slot, obs/emb width, schema hash), outcomes
(name + query), acts (name, choices, reward query), latency budget. Watt accepts only
planner-built jobs referencing a spec version.
Field types (`FieldSpec.ty`): `"number"` (width 1, `symlog(x)`), `"bool"` (width 1, raw
`0.0`/`1.0`; read back as `0`/`1`, predicates take `true`/`false`, `value(f)` over it is a
rate), `"category"` (one-hot, width = variant count), `"text"` (the `emb` width; not in the
slot). `"bool"` changes no tape bytes (the slot was always raw 0/1) and no spec id of a project
without bool fields; consumers with a strict type parser must accept it.

**C3. Outcome semantics** (`outcome::evaluate`, the only label path): for event `i` of an
entity, a query looks only at events `j > i` of that entity:
- `occurs(kind[.where(field op v)]).within(d)` → bool; `.count()` → number;
- `value(field).sum()|mean()|last().over(d)` → number; `.until(kind)` / `.between(off, d)`;
- `act(name, choices, reward)` → per-choice reward of the choice taken (from the tape);
- events with no full window before the tape end are masked (never a false negative).
Value type derives head + loss + metric: bool → BCE / AUC; number → symlog quantile / MAE;
act → per-choice Q / mean return.

**C5. Fleet fit check** (tape flags + spec fields; old tapes/specs read unchanged):
- Tape (WT02 `record_flags`): bit 10 `HAS_GROUP` → trailing `group_id: u64` LE after every other
  trailer (`TapeRecordRef::group_id()`), from `#[watt(group)]` (`Event::group()`); bit 11
  `GLOBAL` → the project-wide stream, `tenant_id` 0 and ignored (`is_global()`), from
  `Project::global(iter)` (same `Event` type). `sync` now writes the tape in time order
  (stable; at the same ms entity events precede global ones), so "later" across streams =
  later tape position.
- `OutcomeDef.quantiles: Vec<f64>` (number outcomes; each in (0,1), strictly increasing;
  metric `neg_pinball`). Builder: `value(..)...quantiles(&[0.1, 0.5, 0.9])`.
- `RankDef { name, decision, candidate, relevance }` in `ProjectSpec.ranks` (heads after acts):
  a candidate set = later `candidate` events with the decision's group id, up to that group's
  next decision (`CompiledSpec::rank_sets`); label `HeadLabels::Rank` = relevance at each
  candidate (its own entity's future); metric `ndcg(scores, rel, groups, k)` @ `NDCG_K = 10`.
- Logged-choice ranks (off-policy decisions such as "which job does a node take"): optional
  `RankDef.chosen: Option<String>` (a **bool** field on candidate events marking the one the
  logging policy picked) and `RankDef.propensity: Option<String>` (a **number** field on the
  chosen candidate, the logged probability of that choice; needs `chosen`; absent = 1, as for
  acts). With `chosen`, `HeadLabels::Rank` labels the chosen candidate only (its relevance =
  the reward); every other candidate is `None` (unlabelled, never a negative). Scoring:
  `CompiledSpec::rank_value(rank, tape, labels, scores) -> (value, rows)`: per set the policy
  picks the argmax finite score (first on ties); value = `score::act_value` over the labelled
  sets (`reward / propensity` where the pick is the logged choice; one implementation with
  acts); `rows` = `score::act_rows` = the matched sets with propensity > 0 (the acts' rule for
  judged rows). Metric name `RankDef::metric()` = `act_value` (manifest + eval). Validation:
  `chosen` must be a bool field, `propensity` a number field. Wire: both fields additive and
  omitted when `None`, so existing specs keep their `version_id`; `head_map` treats `chosen`
  as part of a rank's identity (a rank whose `chosen` changed is not shared; a changed
  relevance or propensity is). `rescore::champion_scores` and `watt-rl predict --summary` use
  `rank_value` for such ranks. Builder: `.rank(..).chosen("taken").propensity("p")`
  (`.propensity` after a rank applies to the rank, after an act to the act).
- Factored acts: `ActDef.factors: Vec<FactorDef { field, choices }>` (then `field = ""`,
  `choices = []`); head width = Σ factor choices (`ActDef::width`); label
  `HeadLabels::FactoredAct(FactoredActLabel { choices: Vec<u16>, reward, propensity })`.
  Builder: `.factored_act(name, Kind::X, &[factor("side", &[..]), ..], reward)`.
- `ActDef.scope: Scope { Entity (default, omitted), Group, Global }`: the reward query reads the
  entity's, the decision's group's (no group id → no label) or the global stream after the
  decision. `CompiledSpec::tape_labels(&[TapeEvent], end)` applies scopes; `labels(&[SlotEvent])`
  stays one-stream. Builder: `.scope(Scope::Global)` after an act.
- `ProjectSpec.simulator: Option<SimulatorDef { name, reward_terms, curriculum: Vec<ParamPrior
  { name, center, lo, hi }> }>` (needs ≥1 act; unique names; lo ≤ center ≤ hi, lo < hi). No
  runtime env here: CABI cartridges are the envs. Builder: `.simulator(name).reward_terms(&[..])
  .curriculum(name, center, lo, hi)`.

**C6. Head export keys** (`watt_train_schema::export`, the single source of truth; `k` = spec
head index: outcomes, acts, ranks). `Mind` switches each on when the champion carries it; a
champion without them serves exactly as before.
- Quantile heads: metadata `quantiles.{k}` = levels CSV (must equal `OutcomeDef.quantiles`),
  `actor.{k}` one symlog output per level; metadata `quantile_monotone.{k}` = `sort` (default)
  or `cumsoftplus` (`q_0 = r_0`, `q_i = q_{i-1} + softplus(r_i)`). `Mind::quantile` /
  `interval` / `quantiles`; `p` = the median.
- Act Q + V: `q.{k}.weight [H, A_k]` + `q.{k}.bias [A_k]`, optional `v.{k}.weight [H, 1]` +
  `v.{k}.bias [1]` (absent V = `Σ π Q`, `π = softmax(logits / T)`). `choose` and `decide`
  always actuate policy `π` (`argmax(logits)`); `Mind::q` / `value` / `advantage` expose the
  critic explicitly.
- Calibration temperature: `temperature.{k} [1]` (`T > 0`, bool and act heads): logits / T
  before sigmoid / softmax (`Mind::p`, `Mind::probs`).
- Hierarchical memory (champion-wide): metadata `memory = hier` (absent / `entity` = entity
  state only, byte-identical to before). A group tier and an optional global tier, each a
  one-layer MinGRU with the trunk's cell: `group.enc.weight [obs_aug, Hg]` + `.bias [Hg]`,
  `group.layers.0.mingru.weight [Hg, 3Hg]` + `.bias [3Hg]`, `fuse.group.weight [Hg, H]` (no
  bias); the same under `global.*` / `fuse.global.weight [Hb, H]`. Metadata `group.hidden` =
  Hg (> 0), `global.hidden` = Hb (0 = no global tier, no `global.*` / `fuse.global.*`),
  `group.layers` = `global.layers` = `1`. A tier's input is the **augmented vector** (the
  entity trunk's event-token inputs, concatenated raw) `x_aug = [features | onehot(stream_id)
  [V_type] | onehot(entity_bucket) [V_ent] | dt9 [9] | deq(emb_i8) [E]]`, `obs_aug` = its
  width (`obs_dim + V_type + V_ent + 9 + E`; `obs_dim` without event tokens). Entity record:
  its tenant's bucket and `dt` since that tenant's previous non-global record (0 at its first);
  global record: `entity_bucket(0)` and `dt` since the previous global record; global records
  stay out of the tenants' `dt` chains. Each tier caches its MinGRU **output**
  `y = σ(a_p)·s + (1−σ(a_p))·x_t` (zeros before its first step; group states in a bounded CLOCK
  map sized by `max_entities`). Entity event with group g: `x_in = enc(x) + event terms +
  y_grp[g]·fuse.group + y_glb·fuse.global` (previous outputs; no group → no group term; added
  once per record, every loop tick reads the same `x_in`), step the trunk + heads, then
  `y_grp[g] ← MinGRU_grp(enc_grp(x_aug))`. Global event (`Event::global`, or
  `Mind::observe_global`): `y_glb ← MinGRU_glb(enc_glb(x_aug))` only. With `loops > 1` the
  same `x_in` is layer 0's input on every tick and the heads read the last tick. The
  contract is `watt-train`'s own forward, exported as
  `fixtures/golden/memory_hier_trainer/trainer_fixture.json` (2 layers, `loops = 2`, event
  tokens with text, both tiers; checked by `tests/memory_hier_trainer.rs`). Every head reads the entity
  state. `ActDef.scope` names only the stream the reward query reads; the old per-head
  `scope.{k}` export key is retired and `Mind` rejects it.
- Act mask (champion-wide): metadata `act_mask = decision` (absent = no mask, byte-identical
  to before; any other value is rejected at load). For every spec act, on a non-global event
  whose kind is the act's decision `kind`, the act's own choice slots (`field`, or every
  factor field of a factored act; `FieldSpec.slot .. slot + width`) are zeroed in the event
  features before anything reads them: the entity encoder, event tokens and the group tier's
  `x_aug`. Other fields of the event are untouched; global records are never masked. `Mind`
  precomputes the slot ranges per kind at load (0 allocations per event).
- Rank heads: `actor.{k}.weight [H, 1]` + `actor.{k}.bias [1]`, `k` = #outcomes + #acts + i,
  `head_kinds` `continuous`; the raw output is the candidate's score (`Mind::p`). A ranking
  sorts a group's candidate events by score.
- Candidate scoring without state mutation: `Mind::score_candidates(entity, &[E], head,
  &mut out) -> Result<usize, PolicyError>` steps each candidate from the entity's current state
  (fresh before its first event) on a scratch state copied per candidate (`RuntimeState::
  copy_from`, preallocated with the shard), reads `head` (outcome or rank) as `Mind::p` would,
  and leaves the entity state, its cache, the sample ring and every tier untouched (with
  `memory = hier` each candidate reads its group's and the global tier's current outputs; no
  tier steps). Equal, bit for bit, to observing the candidate on a fresh replay; 0 allocations
  after warm-up (`tests/mind_heads.rs`, `tests/mind_hotpath.rs`). A candidate's own
  `entity()` / `global()` are ignored.
- Golden parity fixtures for every key above: `fixtures/golden/` (README for the trainer team);
  generated and checked by `crates/watt-rl-sdk/tests/golden.rs`.

**C4. Eval in the job** (watt-train + MC): train → record model sha256 → MC releases the sealed
lockbox (and champion artifact) to that job only → score candidate, champion, live path with
the derived metric + LCB + leak guard (same forward as `Mind`) → `eval.json` → MC writes the
ledger rows of the job (every job, including failed/cancelled) → `spec::decide` (strict beat on
every outcome, LCB) → promote + install. No project-side eval, no manual promote.

**Invariant: only the lockbox promotes.** A champion changes only through `spec::decide` on a
job's lockbox eval (strict beat on every judged outcome; outcomes with fewer than
`MIN_JUDGED_ROWS` labelled rows are noted, not judged). The single exception is
**bootstrap**: a project with no champion seeds Gen 1 via `spec::bootstrap` (the eval'd
candidate with the highest primary-head (first outcome) lockbox score that passed the leak
guard), ledgered as promoted with reason `bootstrap: first champion (no incumbent)`.
Capabilities stay shadow; from Gen 2 on, strict beat as before. **One promotion per sweep:** once every job (or packed candidate) of a sweep is decided, `spec::one_promotion_per_sweep` keeps only the best `Promote` (primary-head lockbox score) and holds the rest ("a better candidate of the same sweep promoted"), since each was decided against the champion of its own hash time. MC calls these functions; it
does not reimplement them.

**C7. Packed sweep** (watt-train + MC; `meta::pack`, `Wt02TrainConfig::candidates`): for a
small dataset one wt02 job trains K planner candidates over the same loaded shards instead of
K jobs. Each candidate is still its own model, eval and ledger run; only the shard load and the
job's fixed cost are shared.

- When: `meta::should_pack(dataset)`, i.e. `n_records < PACK_BELOW_RECORDS` (200 000: below it
  a candidate trains about 2M record-steps, the same order as a job's fixed cost) and the
  `candidates` row of the wt02 field table is `Trainer`. It is `NotYet` until watt-train ships
  `--candidates`, so `validate` refuses packed jobs and `should_pack` is false; flipping the row
  is the switch.
- MC builds the job with `meta::pack(&meta::select(..))`: the first selected job is the base;
  every selected job becomes a candidate (the first with no overrides, so the base trains as
  itself) named by its planner suffix (`c0`, `c13-moe`; `Feature::of_name` reads the tag). The
  job is `<job>-packed`, its timeout the sum. `pack` returns `None` (submit the jobs one by one)
  for fewer than 2 or more than `MAX_PACKED_CANDIDATES` (8) jobs, a non-wt02 job, a difference
  overrides cannot carry (dataset, heads, ...), or a student whose `distill_from` is not an
  `r2://` checkpoint. A student of the current champion packs: its teacher already exists. A
  student of a sibling candidate cannot: that teacher does not exist until the job ends.
- Wire: `wt02.candidates` is a list of overrides; absent = the base's value, `0` / `""` /
  `false` clears it (watt-train default, or off). Omitted when empty, so unpacked jobs are
  byte-identical. `out` and `eval_out` must be unset (they are per candidate).

```json
{"name":"watt-meta-g3-packed","mode":"wt02",
 "dataset_manifest_url":"r2://watt-meta/datasets/<version>/manifest.json",
 "wt02":{"...":"the base (top) candidate's config","arch":"mingru","hidden":128,"layers":2,
   "loops":2,"epochs":40,"latency_budget_us":50000,
   "candidates":[
     {"name":"c0"},
     {"name":"c13-moe","arch":"auto","moe_experts":4,"moe_top_k":2,"deltanet_heads":2},
     {"name":"c17-larger","arch":"auto","hidden":256,"deltanet_heads":4},
     {"name":"c18-distill","hidden":64,"layers":4,
      "distill_from":"r2://watt-meta/runs/g3/candidate.wrl6"}]},
 "artifact_paths":["candidate-c0.wrl6","eval-c0.json","candidate-c13-moe.wrl6",
   "eval-c13-moe.json","candidate-c17-larger.wrl6","eval-c17-larger.json",
   "candidate-c18-distill.wrl6","eval-c18-distill.json"],
 "gpu":{"backend":"any","min_vram_gb":1},"timeout_secs":7200}
```

  Override keys: `name` (required, unique, `[A-Za-z0-9_-]{1,64}`), `arch`, `hidden`, `layers`,
  `lr`, `batch_size`, `epochs`, `loops`, `moe_experts`, `moe_top_k`, `attn_every`,
  `attn_window`, `seq_len`, `event_tokens`, `deltanet_heads`, `halting`, `vod_head`,
  `distill_from`, `latency_budget_us`. 2 ≤ K ≤ 8, and every candidate's effective config
  (`TrainJobSpec::candidate_jobs`) must pass `validate` on its own.
- MC writes `candidates.json` (`Wt02TrainConfig::candidates_json()`) next to the job and runs
  `watt-train train-wt02 <base flags> --candidates candidates.json` with no `--out`
  (`to_cli_args` emits exactly that).
- watt-train `--candidates <file>` (`Wt02TrainConfig::parse_candidates`), as built: load and
  stage the shards once, then train every candidate in order (its overrides applied to the base
  flags, same as `TrainJobSpec::candidate_jobs`), writing `candidate-<name>.wrl6`. Only after
  all of them have trained does sandboxd run the per-candidate handshake, one candidate at a
  time and in order: hash `candidate-<name>.wrl6` → post `model-hash {sha256, candidate}` →
  that candidate's lockbox release (C4) → eval → post. Each release still happens only after
  that candidate's own hash, so no candidate is ever trained or tuned with its lockbox
  released.
- Files per candidate (`model_file`, `eval_file`, `job_eval_file`, `disagreements_file` with
  `Some(name)` / `name`):
  - `eval-<name>.json`: the training summary (watt-train's `--eval-out` for that candidate),
    not the JobEval;
  - `job_eval-<name>.json`: the candidate's `JobEval` (`JobEval.candidate = name`), the
    document MC decides on;
  - `disagreements-<name>.json`: its `JobDisagreements` (`candidate = name`).
- A failing candidate fails alone: it writes `{"ok":false,"candidate":"<name>",..,"error":
  "<why>"}` as its `eval-<name>.json` summary and posts no JobEval; the others go on. MC's
  failed-row sweep (the job's candidates with no JobEval once it ends) writes that
  candidate's failed ledger row.
- MC ledgers one set of rows per candidate, each with `LedgerRow.candidate = name` and that
  candidate's `model_sha256`, `job_spec` = the candidate's effective job; `run_key` is
  `<job>#<name>`, so runs, promotions and meta outcomes count candidates separately and the
  failed and eval rows of a candidate agree. `spec::decide` runs per candidate unchanged;
  `spec::bootstrap` takes every candidate's `JobEval` (ties break on job then candidate). If
  the job dies, MC writes a failed row per candidate; if it ends with some candidates failed,
  the same failed-row sweep writes a row for each candidate that posted no JobEval.
- Compat: `JobEval.candidate`, `JobDisagreements.candidate` and `LedgerRow.candidate` are
  optional and omitted when `None`. An old (pinned) strict parser rejects exactly these keys
  when present: `wt02.candidates` (job), `candidate` (eval, disagreements, ledger row). It parses
  every unpacked object unchanged.

### Meta vs the heuristic planner

Question: does `watt-meta` (the Meta model over the ledger) beat the heuristic planner
(`meta::rank_candidates`)? It is measured on both of Meta's jobs, on the sealed lockbox, by the
same gate that promotes any model.

- **Prediction heads: live path = the heuristic.** `OutcomeDef.live` (`.live("field")` in the
  `watt` builder) names a number field on each scored event that holds the live decision
  path's prediction (a probability for bool outcomes, a value for number outcomes). Validation:
  the field exists and is a number. `score::live_score(spec, outcome, lockbox events, labels)`
  scores it with the outcome's derived metric (ROC-AUC / negative MAE) on exactly the labelled
  rows the candidate is scored on; `None` when a labelled row lacks the field.
  `watt::ledger::runs` fills the heuristic's fields on every `RunStarted` causally, from
  `outcomes_from_rows(rows strictly before it, minus its own job)` and one estimator,
  `meta::expected_label` (the kernel-weighted mean of a per-job label shrunk toward a prior by
  4 pseudo-observations): `heuristic_p_beats` = `p_label` with the label "the job beat the
  incumbent" (the `Beat` rule on those rows), `heuristic_elo_gain` = `expected_elo_gain` (the
  label `elo_delta`, prior its history mean), `heuristic_margin` = `expected_label` of the
  job's lockbox `margin` (0 for a job without one, prior its history mean), and
  `heuristic_p_beat` = `rank_candidates`' `p_beat` (P(live promotion), an input only).
  watt-meta declares `.live("heuristic_p_beats")` on `beats_incumbent` and
  `.live("heuristic_margin")` on `margin` (`value("margin").sum()`: the job's min margin over
  its judged rows, on its verdict, `> 0` exactly when a `Beat` follows; it replaced `elo_gain`,
  whose label was ~always 0 and never judged): each baseline predicts its head's own label,
  and the live field's name is the baseline's identity (the CLI's gate lines name it per
  head).
  These fields are also model inputs (the live field must be a declared event field, and every
  field is an input): stacking is allowed, since a model that beats the heuristic with the
  heuristic's prediction as an input still beats it on the same rows.
- **Which config next: off-policy value.** The heuristic is deterministic, so IPS of any other
  policy is undefined on its picks. `SweepBudget.explore = Some(Explore { eps, temperature,
  seed })` keeps the top candidate and reserved features deterministic (propensity 1) and draws
  every other slot from the eligible candidates `E` with `eps/|E| + (1-eps) ·
  softmax(score/T)`, deterministic per seed. `select_logged` returns the jobs with
  `PlannedJob.propensity` (the draw's probability); `candidate_set_json` gives the full set
  (`name`, `features`, `score`, `selected`, first draw's `propensity`, summing to 1).
  `watt::ledger` reads `LedgerRow.propensity` into `Run.propensity`; watt-meta's `next_config`
  act has `.propensity("propensity")`, so `score::act_value` is defined on explored runs (rows
  without a propensity add nothing to it).
- **Shadow ranking.** `watt_rl_sdk::meta_rank::meta_scores(spec, champion, ledger, model,
  candidates)` (re-exported as `watt::ledger::meta_scores`; no facade needed) scores each
  candidate config by the Meta champion's expected `elo_gain` for a run of it next by `model`
  (`<project>/<model>`); the label is 0 unless promoted, so this is `P(promoted) · E[gain |
  promoted]`. `ledger` is the rows the heuristic plans from: `model`'s runs are the history
  and the candidate events carry `rank_candidates(outcomes_from_rows(ledger), candidates)`'s
  fields. It builds its own `Mind`, replays the model's history once on a shadow entity and
  scores every candidate from that state with `Mind::score_candidates`, so candidates never
  see each other (O(history + candidates) steps; scores bit-identical to the old
  replay-per-candidate path, pinned by `meta_scores_are_bit_identical_to_the_facade_ones`).
  `meta_rank::ranker(spec, champion, ledger, model)` returns the same scorer as a closure for
  `PlanInputs.ranker = Some(Ranker(&f))`, which makes `plan_with` order by it; `p_beat` and
  `gpu_minutes` stay the heuristic's (so `select`'s budget and `min_p_beat` are unchanged). The
  heuristic stays the default; a NaN score ranks last.
  The ledger→event conversion is `meta_rank::records` (plain `RunRecord`s) and the encoding is
  spec-driven (`event::DynEvent` over `spec.events`), bit-identical to the derived
  `watt::ledger::Run` (which is built from `RunRecord`): one implementation for both.
- **Status.** `watt-rl status <p>` prints, per model, `Meta vs heuristic: promoted 0.81 vs 0.74
  (+0.07), elo_gain -0.21 vs -0.30 (+0.09)` from the latest judged ledger row of each head
  (`score` vs `live_baseline`; the name is `live_baseline_name`, else "heuristic"); `--json`
  carries it as `vs_live`. No line without a `live_baseline`.

**Handover rule.** Mission Control switches `/plan` to the Meta ranker when Meta strictly beats
the heuristic on both: (1) every prediction head, on the lockbox, over `live` (`decide`
promotes: strict beat over `max(champion, live)`); and (2) the IPS value of `next_config`
(`act_value` of Meta's choices) over the heuristic's on the same explored rows. Until then the
Meta pick is shadow-logged only.

What each side does:

- **watt-train** (eval in the job): for every outcome with `live`, call `score::live_score`
  with the lockbox events and that head's labels and write it to `OutcomeEval.live`; `None`
  leaves `live` unset (note it). `decide` is unchanged.
- **Mission Control**: run sweeps with `explore` on (vary and log `seed` per sweep), submit
  `select_logged`'s jobs, and write `propensity` (the job's) and `candidate_set`
  (`candidate_set_json`) on each of the job's ledger rows. On `/plan`, also score the
  candidates with the current watt-meta champion and log the Meta pick next to the heuristic
  pick (shadow); write `live_baseline` (= `OutcomeEval.live`) and `live_baseline_name =
  "heuristic"` on watt-meta's rows. Apply the handover rule, then plan with `PlanInputs.ranker`.
  The exact calls (`spec`: watt-meta's `ProjectSpec`; `champion`: its champion bytes; `rows`:
  the ledger rows `/plan` already passes to `outcomes_from_rows`; `model`: `"<project>/<model>"`):

  ```rust
  use watt_rl_sdk::meta_rank;
  use watt_rl_sdk::planner::{outcomes_from_rows, plan_with, PlanInputs, Ranker};
  let history = outcomes_from_rows(&rows);
  // Shadow: the heuristic plans; the Meta scores of the same candidates are logged.
  let heuristic = plan_with(&base, &history, dataset, inputs);
  let feats: Vec<_> = heuristic.iter().map(|j| j.features.clone()).collect();
  let meta = meta_rank::meta_scores(&spec, &champion, &rows, &model, &feats)?; // NaN = no score
  // Handover: the Meta champion orders the plan.
  let f = meta_rank::ranker(&spec, &champion, &rows, &model)?;
  let planned = plan_with(&base, &history, dataset, PlanInputs { ranker: Some(Ranker(&f)), ..inputs });
  ```
- Caveat: watt-meta's `elo_gain` label is the lockbox score gain on promotion (`score -
  incumbent`), while the heuristic's `E[gain]` is chained `intelligence_elo` from
  `outcomes_from_rows`. Until those units agree, the `elo_gain` comparison is not meaningful;
  `promoted` (AUC) and `next_config` (IPS) are.
- Compat: `OutcomeDef.live`, `LedgerRow.propensity`, `LedgerRow.candidate_set` and the `/plan`
  item's `propensity` are optional and omitted when unset (existing spec ids do not move). An old
  strict parser rejects exactly these keys when present: `live` (spec outcome),
  `propensity`/`candidate_set` (ledger row), `propensity` (plan item).

### Head-set changes (eval in the job, `decide`, Elo)

Researchers change heads all the time (`watt-rl try --drop-head` / `--add-outcome`, a sync
that adds or drops an outcome). The champion was trained on an older spec, so it must never be
loaded with the candidate's spec ("champion has 3 heads, the spec 2"). The shared crates own the
whole rule; watt-train and MC only call it.

- **Head map** (`spec::head_map(champion_spec, candidate_spec) -> HeadMap`): per candidate head
  (`head_names` order: outcomes, acts, ranks) the champion's head index of the same name and
  kind, or `None` (a new head). An outcome whose value type changed (bool vs number) or an act
  whose choices changed (per factor) is not shared; a changed query, decision kind or reward
  is shared (the champion is rescored on the candidate's labels, which is the right comparison).
  `HeadMap.added` = candidate heads with `None`; `HeadMap.dropped` = champion heads not shared
  (removed, or kept by name with a changed type: such a head is in both lists).
- **Rescoring** (`watt_rl_sdk::champion_rescore(champion_spec, champion_bytes, candidate_spec,
  lockbox, text) -> ChampionRescore`): builds `Mind` with the champion's own spec; decodes the
  lockbox once with the candidate's spec (`TapeEvent`s) and re-encodes every event for the
  champion's schema by field name through `event::DynEvent` (same name and type carried; a
  category only if the champion has the variant; champion fields the tape lacks are Missing;
  fields the champion does not know are skipped; an unknown event kind is not observed and
  counted in `unread`). `text` (per event `(scale, emb)`, or `&[]`) feeds a champion text field
  of the same width. Result: `heads[k] = Some(HeadPreds)` for shared heads (`Value` per event:
  P(true) / the median / the rank score; `Act`: the choice per factor per event), `None` for
  new ones. `watt_rl_sdk::champion_scores(compiled_candidate, &rescore, lockbox, labels)` turns
  that into the champion's lockbox score per head with the shared scorers on the candidate's
  labels (`outcome_metric` AUC / neg-MAE on the labelled rows, `act_value` IPS (factored: joint
  mixed-radix index), `ndcg@NDCG_K` over `rank_sets`); `None` = new head or no finite score.
- **`decide`**: a head with `champion: None` while `JobEval.champion_sha256` is set is a **new
  head**. With `live` it is judged against `live` alone (strict beat, LCB as usual) and noted
  `"<head>: new head: judged vs live only (no champion score)"` (`NEW_HEAD_VS_LIVE`); with no
  `live` it is not judged, like a thin head: `"<head>: new head: no champion or live score (not
  judged)"` (`NEW_HEAD_UNJUDGED`). If no head is judged the job rejects ("no outcome judged
  ..."). With no champion at all, the first-model rule is unchanged (any finite score passes
  unless `live` is set). Dropped heads are simply absent from the eval. Tests:
  `spec::tests::decide_new_head_with_live_is_judged_vs_live_only`,
  `decide_new_head_without_live_is_not_judged`, `decide_without_a_champion_is_the_first_model_rule`,
  `head_map_matches_name_kind_and_type`; end to end `toys::head_changes::toy_head_changes`.

**watt-train (eval in the job) must:**

1. Get the champion's own spec with the champion: MC passes it (or a URL to `GET
   /v1/projects/{p}/spec?version=<spec_version of the champion's promoted ledger row>`, the call
   `watt-rl champion pull` already makes) next to the champion bytes.
2. Decode the lockbox once with the candidate's spec (as today) and compute the candidate's
   labels (`CompiledSpec::tape_labels`).
3. Call `champion_rescore(&champion_spec, &champion, &candidate_spec, &lockbox, &texts)` (never
   `Mind::new(&candidate_spec, &candidate_spec, &champion)`), then `champion_scores(&compiled, &r, &lockbox,
   &labels)`.
4. Fill `OutcomeEval.champion = scores[k]` only for shared heads (`None` for new heads); `live`,
   `lcb`, `rows`, `positives` exactly as before (the LCB vs the champion only where `champion`
   is set). Keep `champion_sha256` set: that is how `decide` knows a `None` means "new head".
   Log `r.map.added` / `r.map.dropped` / `r.unread` in the job log.

**Elo across head-set changes (MC writes the rows).** Project Elo is the mean of the
per-capability chains plus an offset (0 until a chain is removed). The trigger is a
**promotion**, not spec ingest (`watt-rl try` posts specs too, and try jobs never promote; the
chain changes only when the champion's head set does): when MC promotes a candidate (bootstrap
included) whose spec's `head_map` against the previous champion's spec is not `unchanged()`, it
writes one `LedgerKind::Rebaseline` row per changed head at `ts_ms` = the promoted row's
`ts_ms - 1` (so replay stops/starts chains right before the promotion is chained), idempotent
per (model, promoted generation, head); the first champion writes none:

```json
{"schema":1,"kind":"rebaseline","ts_ms":<promoted ts - 1>,"project":"<p>","model":"<model>",
 "capability":"<head>","head_set":"dropped","reason":"outcome set changed",
 "spec_version":"<the promoted candidate's spec version>"}
```

with `head_set: "dropped"` for every name in `HeadMap.dropped` and `"added"` for every name in
`HeadMap.added` (a type change writes both). No lockbox fields; `reason` is required;
`applies_before_seq` must be unset. `elo_history` / `elo_timeline`: a `dropped` (or `added`)
row removes that capability's chain if it has one (annotation `capability_dropped`) and
re-solves the offset so project Elo does not move; the chain stops counting from that row on.
An added head's chain starts at its first promotion at the current project Elo (as
`capability_added` always did), so its entry does not move project Elo either; a re-added head
restarts there rather than resuming its stale chain. Test:
`tests::control_plane::head_set_changes_stop_and_start_chains_without_moving_project_elo`.

- Compat: `LedgerRow.head_set` is optional and omitted when unset (existing row ids do not
  move); `AnnotationKind::CapabilityDropped` (`"capability_dropped"`) is a new enum value in
  `EloHistory.annotations`. An old strict parser rejects exactly these when present.

### Fleet-wide outcome heads (C3 scope; implemented: wire, builder, labels, head_map)

Today an outcome (C3) reads only its entity's own later events, so a fleet-level quantity
(the serving queue's wait, an embed-floor breach, total throughput) cannot be a head without
copying the global event into every entity's stream. Acts already pick the stream their reward
reads (`ActDef.scope`, `CompiledSpec::tape_labels`); outcomes should get the same choice.

- **Interface.** `occurs(K).within(d).global()` / `value("f").sum().over(d).global()` (and
  `.group()`, `.scope(Scope::..)`) on the `Outcome` builder, lowering to `OutcomeDef.scope:
  Option<Scope>` (`None` = Entity; `Some(Entity)` rejected by `validate`; default
  `Entity`, omitted on the wire, so existing specs keep their `version_id`). The query text is
  unchanged; scope is a field, as for acts, not query syntax. `head_map` treats a changed
  scope as a different head (another estimand), like a rank's `chosen`.
- **Labelling.** `heads()` already takes `future(i, scope)`; an outcome would call it with its
  own scope instead of `Entity`. The label at entity event `i` is the query over the global
  (or group) stream after tape position `i`; censoring is unchanged (no full window before the
  tape end → masked). `.at(K)` still picks the decision points, so the head is still read per
  entity event: "given this entity's state now, what will the fleet do". The window is the
  scope stream after tape position `i` **and** strictly after the decision's timestamp
  (`CompiledSpec::heads`); `relabel` shows the scope per outcome row. Single-stream
  `CompiledSpec::labels` (`watt::labels`, `timeline`) reads only the stream it is given.
  Not yet done: time-block lockbox splits / LCB resampling and deduplicated judged rows for
  fleet heads (leakage items 1, 3, 4 below are watt-train / MC work).
- **Leakage.** (1) Every entity labelled within the same window shares one future, so labels
  are highly correlated across entities; lockbox splits must be by **time**, never by entity,
  or a global future seen in train reappears in the lockbox. (2) The global stream is also an
  input (the global tier, `Project::global`); a label window must start strictly after the
  decision's tape position, so events at the same ms that the tape orders later (global after
  entity, C5) are future, never input. (3) The paired LCB resamples entities, which
  overstates confidence when every entity shares the label; resample time blocks for
  global-scope heads. (4) Per-entity evaluation weights the fleet future by event volume; a
  fleet head should be judged once per decision time (deduplicated rows), which `decide`'s
  `MIN_JUDGED_ROWS` must count.
- **Not in scope.** Training targets per entity for a fleet quantity is a credit-assignment
  question (which node's action moved the wait?): that belongs to acts with
  `Scope::Global` rewards, not outcomes. Fleet outcomes are predictions, not policies.

## Milestones (SDK)

1. Schema: `spec`, `outcome` (DSL + evaluator + tests per shape), `decide`.
2. `watt-derive` + event schema/tokenizer + tape writer; `Project::sync`.
3. `Mind` (0-alloc hot path, alloc + latency CI gates).
4. ASG on the interface (branch), toy tests, one per shape (`crates/watt/tests/toys/`): `toy_bool`, `toy_quantile`, `toy_rank`, `toy_act_sim_global`.
5. CLI (`data, timeline, outcome try, try, sim, runs/compare, audit/relabel, status,
   rollback, bench`).
6. Delete: autoloop, sweep, lineage writers, promote variants, 5 engines → `Mind`, dataset
   builder, job runner, codecs/HeadSpec/Labeler, `OpsCapability` → `{id, write_flag, propose}`.
