# Factor down: three invariants instead of patch families (draft for Harrison)

Status: draft, no code changed. Base: `origin/wip/next` at 42b5b62.
`scripts/loc_ratchet.sh`: **src 34892** (watt-train-schema 11682, rest 23210) vs baseline **25605**: **9287 over**.
Principle: *Bitter-Lesson pill everything, no hand rules.* A threshold, cap, ε or special-case string in
the code is a hand rule; replace it with something derived from the data (an evaluation, a posterior, a
name). LOC below are library src lines (ratchet counting); `~` = estimate.

Biggest files: `watt-client/src/bin/watt-rl.rs` 5288, `watt-train-schema/src/control.rs` 2818,
`watt-rl-sdk/src/deltanet.rs` 1940, `watt-client/src/dataset.rs` 1864, `watt-train-schema/src/meta.rs` 1640,
`watt-rl-sdk/src/mind.rs` 1432, `types.rs` 1236, `spec.rs` 1219.

## 1. Fixed positional layouts → name-keyed inputs (DONE: 9907719)

Invariant: **a model input is resolved by field name against the checkpoint's embedded input schema,
never by slot position or width.** `InputSchema`/`Gather` (`watt-train-schema/src/input.rs`, 350) already
do this. What it lets us delete:

| Delete | Where | LOC | When |
|---|---|---|---|
| `input_schema_for` whole-slot fallback (+ `slot_input_schema`) | `input.rs:153-176` | ~25 | no pre-9907719 checkpoint is a champion/teacher |
| Width / schema-hash checks + safetensors schema-hash fallback in champion verify, `teacher_schema_hash` "no student on another schema" gate | `rescore.rs`, `champion_registry.rs`, `meta.rs` `PlanInputs.teacher_schema_hash` (~117 schema_hash/obs_dim refs across CLI/rescore/registry) | ~150 | same |
| Per-schema sealed-shard ledger workaround (6222c65) | `watt-client` sync | ~30 | shards keyed by field set, not width |
| Teacher drop-on-mismatch (1f8fa5d2), leading-slot fallback (4dec97c0) | watt-train | in watt-train, ~80 | no un-schema'd teacher remains |
| Preflight width checks | MC / watt-train | in MC, ~40 | same |

Remaining rule: one name lookup. Gate: list champions + teachers without an embedded schema; zero → delete.

## 2. Case-by-case evaluation correctness → one evaluation invariant

Invariant: **every score is rolling-origin and score-before-train: a model is scored only on rows after
its lineage cutoff (max training cutoff over itself, its teachers, its champion, inherited transitively),
on every origin since its cutoff; one decision rule compares the candidate's paired per-origin deltas vs
the bar (`max(champion, live)` on shared heads) and promotes iff the posterior P(delta > 0) is high.**
Power is then not a threshold: a thin head has a wide posterior and simply cannot win; more origins
accumulate evidence instead of a reach-back cap.

| Patch | Where (LOC) | Fate |
|---|---|---|
| ≥30/class power floor `MIN_POWER_ROWS`/`MIN_CLASS_ROWS` (30fea15) | `score.rs:525`, `spec.rs:953`, decide branches | **delete** → posterior width |
| 35% lockbox reach-back `MAX_SPLIT_FRACTION`, `powered_days`, `LOCKBOX_FRACTION`/`VAL_FRACTION`/`MIN_SPLIT_ENTITIES` (30fea15) | `tape_builder.rs:40-46, 602-658` (~70) | **delete** → rolling origins (cutoff = each origin) |
| `MIN_JUDGED_ROWS`=20 (ac4605a) | `spec.rs:946` + 2 branches | **delete** |
| off_mode rule (#24, 476b947) | `score.rs:115` `off_mode`, `OutcomeEval.off_mode`, wire field in `control.rs:961` (~30) | **delete** (constant lockbox → zero-variance deltas → no win) |
| Low-power warnings `low_power`/`auc_se` (7459afe) | `score.rs:529-576` (~45), CLI `watt-rl.rs:535,1268` (~25) | **delete** → print the posterior |
| Champion-cutoff exclusion `trained_rows`, `CHAMPION_TRAINED_ON_LOCKBOX` (#47 f68f044) | `spec.rs`, `rescore.rs` | **becomes the rule** (lineage cutoff, incl. teachers) |
| `NEW_HEAD_VS_LIVE`, `NEW_HEAD_UNJUDGED`, `NO_HEAD_VS_CHAMPION` (0aaedf4 #46), `CHAMPION_UNSCORABLE` (42b5b62 #51) | `spec.rs:955-975`, `decide` 995-1144 (~150) | **delete** → bar per head = best scorable incumbent on that head; unscorable ⇒ no paired delta ⇒ no win. Head-set migration = same rule with bar = live |
| Sibling leak (074aa55: per-candidate entities) | watt-meta tape | **stays as data layout**; the invariant forbids it generally (siblings share a cutoff) |
| `leak_suspected` | `score.rs:724` | stays until lineage cutoffs are proven; then delete |
| `one_promotion_per_sweep`, `bootstrap` | `spec.rs:1155,1189` (~52) | keep one: "best posterior promotes"; bootstrap = bar is empty |

`decide` + consts + low-power + off_mode + split power: **~330 → ~80**. Tests on these branches shrink too
(not counted by the ratchet).

## 3. Several sources of truth → one computed view

Invariant: **one function computes the project view (incumbents, gate per head, Elo chain, planner
default, live names) from the ledger + spec; MC, CLI and Grafana render it, none recompute.**

| Duplicate | Where (LOC) | Fold into |
|---|---|---|
| Elo vs gate: `elo_timeline` re-derives "follows the gate" (0aaedf4, 28610c2 #50) beside `decide` | `timeline.rs:90` (182), `control.rs` `intelligence_elo`/`elo_history` (86), `meta.rs` `chained_elo_gains` (29) | Elo = a fold over the ledger's `Decision`s; no second gate (~-200) |
| Status vs planner defaults (#29 aa48148, #40 195defb) | `watt-rl.rs` `status` 770 (42), `planner` 1278 (48) | both read `ProjectView` (~-40) |
| CLI vs MC schema: `gate_ctx_json` (32), `live_names`/`fetch_live_names`/`live_names_json` (~50), `gate_text` (72) | `watt-rl.rs:445-707` | MC returns the view; CLI prints it (~-120) |

## 4. Owner's deletion list

| Hand rule | Replacement | LOC removed |
|---|---|---|
| Degenerate act-teacher detector (entropy ≥ 0.95·lnK, state info < 0.02·lnK) | teacher on/off are two planner candidates; the lockbox decides (§2) | in watt-train, ~60 |
| Teacher stopgaps 1f8fa5d2 drop-on-mismatch, 4dec97c0 leading-slot fallback | name-keyed inputs (§1) | in watt-train, ~80 |
| Per-candidate even-share deadline (keep process isolation) | no hand budget: candidates run to the job deadline, a candidate's cost enters the planner's cost model | in watt-train/MC, ~40 |
| Fixed ε: 0.3 (watt-meta), 0.05 (Volta/Ampere); `Explore{eps,temperature}` | Thompson sampling: draw each candidate's value from the planner's posterior, take top-K | in MC ~20; SDK `meta.rs:1102-1145` ~45 → ~15 |
| Reserved `-sim` candidate per sweep (`Feature::Sim`, `46f9c62`): a fixed allocation | `sim` as one knob of the factored `next_config`, chosen by Meta with its logged propensity (the learned policy decides how often to use the simulator) | SDK `meta.rs` Feature::Sim reservation ~15 |
| ≥30/class floor + 35% cap | rolling-origin + lineage cutoffs (§2) | SDK ~150 (counted in §2) |

## 5. SDK-side hand rules found

| Rule | Where | Replacement |
|---|---|---|
| `PRIOR_WEIGHT`=4, prior 1/4 (Beta(1,3)), `median_win` default 20, `mean_cost` default 30 | `meta.rs:423-527` | hierarchical prior fit on the project's ledger (empirical Bayes) |
| Config kernel: mode mismatch ⇒ 0, arch mismatch +1, unit length scale | `meta.rs:393-408` | learned length scales (GP marginal likelihood) or Meta's own ranker (`meta_rank`) as the only ranker |
| `rank_candidates` (52) beside `expected_elo_gain`, `meta_rank` ranker | `meta.rs:465-527`, `meta_rank.rs` 826 | one ranker (posterior per candidate); delete the heuristic path once Meta beats it on the gate |
| `plan_grid` hand-enumerated deltas, `Feature::{Distill,Moe,Larger}` reservations | `meta.rs:652-763` (112), 790-830 | candidates sampled from the posterior over config space |
| `min_p_beat` 0.05, `gpu_minutes` 240 sweep budget | `meta.rs:1074-1095` | Thompson top-K under the cost model |
| `PACK_BELOW_RECORDS`=200k | `meta.rs:1307` | pack iff measured fixed cost > parallel gain (from job timings) |
| `PARAMS_PER_RECORD` 24, `MIN/MAX_HIDDEN`, `BASE_LR` 1.8e-3, `MAX_LR`, `BASE_EPOCHS` 14, `BASE_RECORDS` 90k | `recipe.rs:35-165` (165) | `fit_scaling_law` (`meta.rs:1515`, already there) picks size; LR/epochs become planner dimensions |
| `job_step_us`/`over_budget` latency estimate | `meta.rs:1013-1052`, `recipe.rs:63` `est_step_us` | measured step latency logged per checkpoint |
| `LIVE_TEACHER_ANNEAL` 0.3 | `score.rs:588` | anneal schedule as a planner dimension, or drop (teacher on/off candidates) |
| `best_held_teacher`, `student_of` teacher choice | `meta.rs:1053, 1617` (~42) | teacher identity as a candidate dimension |

## 6. Ordered plan

| # | Step | SDK LOC Δ | Risk |
|---|---|---|---|
| 1 | §3 one `ProjectView` (Elo as fold over decisions; CLI renders MC's view) | ~-400 | Low: replay ledgers, Elo must match the current timeline to ±0 on Meta/Volta/Ampere |
| 2 | §2 evaluation invariant: lineage cutoff + rolling origins + one posterior rule; delete floor/cap/off_mode/low_power/special cases | ~-300 SDK, tape builder ~-70; MC/watt-train follow | **High**: changes what promotes. Shadow both rules for one week, diff decisions |
| 3 | §4 Thompson sampling replaces ε/`Explore` + `select` reservations | ~-80 | Medium: exploration distribution changes; log propensities (IPS stays valid) |
| 4 | §5 planner: one ranker, empirical-Bayes prior, sampled candidates, recipe from scaling law | ~-400 (meta.rs+recipe.rs) | Medium: Meta-vs-heuristic gate must pass first |
| 5 | §1 deletions after the old-checkpoint census; watt-train teacher stopgaps + detector | ~-200 SDK | Low once census = 0 |

Total from these: **~-1.4k SDK src**. That does not close 9287; the rest has to come from structural
cuts: `watt-rl.rs` (5288: the command table + view rendering only, ~-2k plausible after step 1),
`control.rs` wire types (2818), `dataset.rs` (1864), and the second inference stack (`deltanet.rs` 1940 +
`multihead.rs` 818 vs `mind.rs` 1432). Each deserves its own audit.

## Open questions for Harrison

1. Decision rule: posterior P(Δ>0) ≥ q over paired per-origin deltas: is one fixed q acceptable, or must q be
   derived too (e.g. from regret cost of a bad promotion)?
2. Rolling origins cost one rescore per origin per incumbent: OK to pay that compute in MC, or cap by a
   compute budget (itself a hand rule)?
3. Old checkpoints: can we declare a cut-over date after which un-schema'd champions/teachers are retired?
4. Is the baseline 25605 still the target after the projects (watt-fleet/volta/ampere/meta) and the CLI
   moved in, or should project crates and `bin/` be counted separately?
5. Can the heuristic planner be deleted outright once Meta passes its gate, or must it stay as the fallback?
6. Does MC accept consuming one SDK-computed `ProjectView` (dropping its own gate_ctx/Elo code)?

## Decisions (2026-12-05, Dagny for the owner)

1. Promotion threshold: derived. Promote iff the posterior expected paired improvement vs the champion is > 0 on judged heads; no tuned cutoff.
2. Rolling-origin compute: accepted (scoring is cheap).
3. Old checkpoints: dropped at the Volta/Ampere takeover, with the old engine.
4. Project crates and `bin/` do not count against the ratchet; it is informational ("lower is better").
5. Keep the heuristic planner for now (A/B arm and live baseline); delete it once the A/B shows Meta beats it.
6. Mission Control consumes the SDK's `ProjectView`.

Order: §3 ProjectView → §2 evaluation invariant (shadow first, then switch) → §4 Thompson (+ reserved `-sim` slot gone) → §5 planner hand rules → §1 deletions and structural cuts. Every deletion has a test; the grind and the Volta/Ampere loops keep producing data throughout; never publish a spec the live trainer stamp cannot parse.
