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
  `v.{k}.bias [1]` (absent V = `Σ π Q`, `π = softmax(logits / T)`). `choose` = argmax Q;
  `Mind::value` / `advantage`.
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
Capabilities stay shadow; from Gen 2 on, strict beat as before. MC calls these functions; it
does not reimplement them.

## Milestones (SDK)

1. Schema: `spec`, `outcome` (DSL + evaluator + tests per shape), `decide`.
2. `watt-derive` + event schema/tokenizer + tape writer; `Project::sync`.
3. `Mind` (0-alloc hot path, alloc + latency CI gates).
4. ASG on the interface (branch), toy tests, one per shape (`crates/watt/tests/toys/`): `toy_bool`, `toy_quantile`, `toy_rank`, `toy_act_sim_global`.
5. CLI (`data, timeline, outcome try, try, backtest, sim, runs/compare, audit/relabel, status,
   rollback, bench`).
6. Delete: autoloop, sweep, lineage writers, promote variants, 5 engines → `Mind`, dataset
   builder, job runner, codecs/HeadSpec/Labeler, `OpsCapability` → `{id, write_flag, propose}`.
