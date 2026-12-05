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
- `features` = the derived slot: numbers as `symlog(x)`, enums one-hot (width = variant count);
- `emb` = the `#[watt(text)]` embedding;
- **no labels, no actions**: labels are computed from the tape by the outcome evaluator, so an
  outcome edit (`watt try`) needs no client rebuild.
- "Future" = later stream position within the entity (same-ms safe).

**C2. Spec** (`spec::ProjectSpec`, posted on every `sync`, versioned by content hash):
event schema (kinds, fields with type and slot, obs/emb width, schema hash), outcomes
(name + query), acts (name, choices, reward query), latency budget. Watt accepts only
planner-built jobs referencing a spec version.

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
- watt-train `--candidates <file>` (`Wt02TrainConfig::parse_candidates`): load and stage the
  shards once; then for each candidate in order, apply its overrides to the base flags (same
  as `TrainJobSpec::candidate_jobs`), train, write `candidate-<name>.wrl6`, record its sha256,
  and only then ask MC for the lockbox release for that sha (C4, per candidate); score it and
  write `eval-<name>.json` (`JobEval.candidate = name`) and `disagreements-<name>.json`
  (`JobDisagreements.candidate = name`). A failing candidate fails alone: write its eval with
  no outcomes (`decide` rejects) and go on. Names: `model_file(Some(name))`,
  `eval_file(Some(name))`.
- MC ledgers one set of rows per candidate, each with `LedgerRow.candidate = name` and that
  candidate's `model_sha256`, `job_spec` = the candidate's effective job; `run_key` is
  `<job>#<name>`, so runs, promotions and meta outcomes count candidates separately and the
  failed and eval rows of a candidate agree. `spec::decide` runs per candidate unchanged;
  `spec::bootstrap` takes every candidate's `JobEval` (ties break on job then candidate). If
  the job dies, MC writes a failed row per candidate.
- Compat: `JobEval.candidate`, `JobDisagreements.candidate` and `LedgerRow.candidate` are
  optional and omitted when `None`. An old (pinned) strict parser rejects exactly these keys
  when present: `wt02.candidates` (job), `candidate` (eval, disagreements, ledger row). It parses
  every unpacked object unchanged.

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
  new ones. On this backport line `Mind` has no global stream: a lockbox with a global event is
  an `Err` from `champion_rescore` (no champion score; not judged vs the champion).
  `watt_rl_sdk::champion_scores(compiled_candidate, &rescore, lockbox, labels)` turns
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
  `head_map_matches_name_kind_and_type`; end to end `watt-rl-sdk/tests/head_changes.rs::toy_head_changes`.

**watt-train (eval in the job) must:**

1. Get the champion's own spec with the champion: MC passes it (or a URL to `GET
   /v1/projects/{p}/spec?version=<spec_version of the champion's promoted ledger row>`, the call
   `watt-rl champion pull` already makes) next to the champion bytes.
2. Decode the lockbox once with the candidate's spec (as today) and compute the candidate's
   labels (`CompiledSpec::tape_labels`).
3. Call `champion_rescore(&champion_spec, &champion, &candidate_spec, &lockbox, &texts)` (never
   `Mind::new(&candidate_spec, &champion)`), then `champion_scores(&compiled, &r, &lockbox,
   &labels)`.
4. Fill `OutcomeEval.champion = scores[k]` only for shared heads (`None` for new heads); `live`,
   `lcb`, `rows`, `positives` exactly as before (the LCB vs the champion only where `champion`
   is set). Keep `champion_sha256` set: that is how `decide` knows a `None` means "new head".
   Log `r.map.added` / `r.map.dropped` / `r.unread` in the job log.

**Elo across head-set changes (MC writes the rows).** Project Elo is the mean of the
per-capability chains plus an offset (0 until a chain is removed). When a new spec version's
`head_map` against the champion's spec is not `unchanged()`, MC appends, at that point in the
ledger, one `LedgerKind::Rebaseline` row per changed head:

```json
{"schema":1,"kind":"rebaseline","ts_ms":<now>,"project":"<p>","model":"<model>",
 "capability":"<head>","head_set":"dropped","reason":"outcome set changed",
 "spec_version":"<new spec version>"}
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

## Milestones (SDK)

1. Schema: `spec`, `outcome` (DSL + evaluator + tests per shape), `decide`.
2. `watt-derive` + event schema/tokenizer + tape writer; `Project::sync`.
3. `Mind` (0-alloc hot path, alloc + latency CI gates).
4. ASG on the interface (branch), toy tests: bool, number (`toys.rs`), rank, act+sim+global (`fit_check_toys.rs`).
5. CLI (`data, timeline, outcome try, try, backtest, sim, runs/compare, audit/relabel, status,
   rollback, bench`).
6. Delete: autoloop, sweep, lineage writers, promote variants, 5 engines → `Mind`, dataset
   builder, job runner, codecs/HeadSpec/Labeler, `OpsCapability` → `{id, write_flag, propose}`.
