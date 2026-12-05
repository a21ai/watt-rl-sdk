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
each incumbent (the champion on shared heads, live wherever scored), judged separately, and promotes iff
the posterior expected improvement is > 0 against every one.**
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
| `leak_suspected` | `score.rs:724` | **deleted** (bl2 #7): blocks start strictly after the lineage cutoff, so no score threshold; the `OutcomeEval`/`LedgerRow` field is parsed, unread, dropped at the next pin bump |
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

## §2 switch-over (shadow result, 2026-12-05)

API: `watt_train_schema::rolling` (`decide_posterior`, `origin_posterior`, `rolling_origins`,
`lineage_cutoff_ms`, `one_promotion_by_posterior`), `watt_rl_sdk::origin_labels`; wire
`OutcomeEval.origins: Vec<RollingOrigin {origin_ms, rows, candidate, champion?, live?}>` and
`JobEval.lineage_cutoff_ms` (both omitted when unset). `decide` is unchanged and still gates.

**Posterior.** Per judged head and incumbent, the paired per-origin deltas `candidate - incumbent`
(the champion on a head it has, live wherever scored, none with neither; never a per-origin
`max(champion, live)`, which biases the bar upward, see *Bar bias* below) under a Normal
likelihood with the Jeffreys prior `p(μ,σ) ∝ 1/σ`: the mean delta is Student-t(n−1, mean(d),
sd(d)/√n). There are no prior constants, and it is scale-invariant across metrics. It is proper only
with n ≥ 2 non-constant deltas and has a mean only with n ≥ 3, so a thin head (or one whose
windows score every model the same: one-class windows, a constant lockbox) has no evidence and
neither wins nor loses. A Bayesian bootstrap was rejected because its posterior mean exists at
n = 1, so a single origin would decide a head. Promote iff E[μ] > 0 on the judged heads with no head
≤ 0, and on one of the champion's heads when it has any. Hold = no loss, evidence missing. The
best E[μ] on the primary head wins the sweep. Note: once a head is proper, E[μ] > 0 is the sign of
the mean delta. The posterior width only gates *whether* a head counts, so this is more
permissive than today's `LCB > 0` (the owner's decision 1).

**Shadow harness.** `rolling/tests.rs::shadow` runs on every `decide` call in the
watt-train-schema tests. It feeds `decide_posterior` the eval as *saturated* evidence (three
origins whose deltas average the recorded aggregate) and asserts the must-agree cases: post-cutoff
evidence only (`post_cutoff_evidence_only`; a near-perfect score is judged by the posterior); `CHAMPION_UNSCORABLE` never promotes; a loss against the same bar (champion
scored on the head) rejects; an old promotion with every head judged promotes.
`shadow_ledgers` (ignored; `WATT_SHADOW_LEDGERS=<dir of watt-rl runs --json>`) replays the
recorded ledgers.

| Data | Jobs | decide vs posterior: promote agree | kind agree | Promotes: recorded / posterior saturated / posterior as recorded |
|---|---|---|---|---|
| decide unit cases (43 calls) | 43 | 37 | 34 | – |
| live, eval-era rows (watt-meta 221, Watt/Ampere 12, Watt/Volta 4) | 237 | 235 | 212 | 6 / 4 / **0** |

On the live rows, the `decide` replay (with `bootstrap` and `one_promotion_per_sweep`) matches the
recorded promote / no-promote on 231 of 237 jobs. The rest is reconstruction: the ledger keeps no
`champion_heads` or `trained_rows`.

The other 12 project models' rows are pre-eval backfills (no `rows`/`metric`), so neither rule can
replay them. "As recorded" means no origins, which is every eval today: the posterior promotes
nothing, because no head has rolling evidence.

| Case | Old → new | Why |
|---|---|---|
| `decide_needs_a_strict_beat_everywhere` (LCB −0.01) | Hold → Promote | old: bootstrap LCB not positive; new: no LCB, E[Δ] > 0 |
| `…strict_beat…` act 19 rows, `promoted` 1/100 positive; `…underpowered_factored_act` 12 rows; watt-meta `1796447593715002` (14/95) | Promote → Reject | old: floor skips the head; new: saturated evidence judges it and it ties or loses. With real origins these heads are mostly improper (one-class windows, few rows), so no evidence: adapter artifact |
| `…underpowered_factored_act` every head thin | Reject → Promote | old: no head has 20 rows; new: saturated +8 wins (adapter artifact, same reason) |
| `decide_new_head_with_live_is_judged_vs_live_only` | Reject → Promote | `champion_heads` unknown: the new rule never infers a new head from a missing score (#51), so no paired delta; old judged it vs live (tie). With `champion_heads` set, new rejects too |
| watt-meta `1796416567999004` (first champion) | Promote → Reject | old: `bootstrap` ignores live; new: a head with a live score has a bar (the empty bar is only "no champion and no live"), and `next_config` ties live |
| unscorable champion (2 unit cases, 7 live), LCB with an unjudged head (6 live) | Reject → Hold | neither promotes; new: no paired delta, evidence may come |
| 10 live | Hold → Reject | old: LCB hold or runner-up with a skipped head; new: a skipped head loses under saturated evidence (adapter artifact) |

**Block evidence (2026-12-05).** A real-data shadow re-run on per-sync origins (207 evals) found
heads with 1 origin: a fresh candidate's only post-cutoff evidence is its own lockbox, so nothing
counted and a loss to the bar never rejected (160/160). The evidence unit is now the **block**
(owner's decision): a head's labelled lockbox rows strictly after `max(lineage, champion)` cutoff,
contiguous in time, `⌊√n⌋` rows per block (the block-bootstrap length; ties never split, the
remainder joins the last block): `rolling::evidence_blocks`, `watt_rl_sdk::block_labels`, one
`RollingOrigin` per block (no new wire field). A head with a proper posterior and E[Δ] ≤ 0
rejects; one with too few blocks is not judged (Hold, #68).

Real re-run: every eval's candidate and champion from R2 (`blobs/sha256/<sha>`), its sealed
lockbox, its specs from Mission Control, re-scored per block with the SDK's own
`champion_rescore` / `champion_scores` / `live_score` (the recorded per-origin scores reproduce
exactly). Coverage 207/207.

| Model | Jobs | promote agree | kind agree | promotions recorded / old / new |
|---|---|---|---|---|
| Watt/Ampere | 29 | 29 | 16 | 0 / 0 / 0 |
| watt-meta/Meta | 148 | 146 | 126 | 1 / 2 / 0 |
| Watt/Volta | 30 | 29 | 26 | 1 / 1 / 2 |

Promote disagreements (all rule-consistent): Meta `1796467847465003` c13-moe and `1796472696497001`
c7 (recorded Promoted): old promoted on an aggregate AUC beat with underpowered heads skipped;
blocks show losses (E[Δ] −0.040 ± 0.019 over 77 blocks; −0.021 ± 0.029 over 53, −0.033 over 8,
−10.1 over 8). Volta `1796459424428002` c11: old held on LCB 0; blocks give node_role E[Δ]
+0.0012 ± 0.079 over 6 (decision 1: E > 0 promotes). Must-agree on real evidence: a loss to the
bar rejects 160/160 (all on heads with a proper posterior); nothing judged holds 4/4; an
unscorable champion and an all-judged old win have no instance in the 207 (unit tests only).
**Switched:** `decide` is the posterior over block evidence, `one_promotion_per_sweep` the best
posterior. Evals from writers without blocks (per-sync origins) hold until watt-train emits
blocks; `decide` cannot cut blocks itself (no per-row scores in an eval).

**Bar bias (2026-12-05).** The switch built deltas as `candidate - max(champion, live)` per block.
`E[max(X,Y)] ≥ max(E[X], E[Y])`, more so the noisier the blocks, so candidates lost systematically:
the first live sweep (watt-meta Meta `1796478043287`) rejected every job. Now each incumbent is a bar
of its own: a head wins iff E[Δ] > 0 against every incumbent with a proper posterior, loses on
E[Δ] ≤ 0 against any, and is not judged when one is too thin; the reason lists the binding (smallest)
first; `one_promotion_per_sweep` ranks by it. Re-run on the 207 block evals, promotions biased → fixed:
Ampere 0 → 1 (`1796459424428003` c0: `action` ties the champion (zero-variance deltas, not judged) and
beats live by +2.09, which the max had turned into −1.70; `earn` wins vs the champion), Meta 0 → 2
(`1796461317456001` c13-moe, `1796472696497001` c12: `margin` −4.32 / −8.73 vs the max is +0.04 / +2.16
vs the champion and +59 / +27 vs live), Volta 2 → 2. The live sweep still rejects all five evals on
the fixed rule, now on real losses: per-block `beats_incumbent_in_flight` AUC loses to live (−0.013 to
−0.082 over 70 blocks; pooled AUC says the opposite, 0.759 vs 0.273: per-block AUC ranks within
blocks only, and one-class blocks score 0.5 for everyone) and job 008's `margin` loses to the champion
by −3631.

Deleted at the switch, each with its replacement test (the bootstrap, `paired_lcb`, tape_builder reach-back rows: kept, see below):

| Delete | Replacement test |
|---|---|
| `MIN_JUDGED_ROWS`, `MIN_CLASS_ROWS`/`score::MIN_POWER_ROWS`, decide's underpowered branches | `rolling::tests::the_posterior_needs_three_unequal_deltas`, `decide_posterior_on_each_bar` (thin head) |
| `score::off_mode`, `OutcomeEval.off_mode`, `LedgerRow.off_mode` | `decide_posterior_on_each_bar` (constant lockbox: improper, hold) |
| `score::low_power`, `auc_se`, CLI `watt-rl.rs` low-power print | print `OriginPosterior` mean ± sd; `the_posterior_needs_three_unequal_deltas` |
| tape_builder `MAX_SPLIT_FRACTION`, `powered_days`, split fractions (`watt-client/src/tape_builder.rs`) | `origins_start_at_the_lineage_cutoff`, `head_changes::champion_never_scored_on_its_training_rows` (origin windows) |
| `NEW_HEAD_VS_LIVE`, `NEW_HEAD_UNJUDGED`, `NO_HEAD_VS_CHAMPION`, `CHAMPION_UNSCORABLE` + branches | `decide_posterior_on_each_bar` (migration vs live, unscorable champion holds, no bar rejects) |
| `CHAMPION_TRAINED_ON_LOCKBOX`, `OutcomeEval.trained_rows` | `the_lineage_cutoff_is_inherited_through_teachers_and_champions` + origin windows |
| `decide`, `one_promotion_per_sweep`, `bootstrap`, `OutcomeEval.lcb`, `score::paired_lcb` | `decide_posterior_on_each_bar` (bootstrap), `the_best_posterior_promotes_once_per_sweep` |
| the `#[cfg(test)]` shadow hook in `decide`, `rolling/tests.rs` shadow harness | – (shadow ends) |

Kept at the switch: tape_builder's power reach-back (`MAX_SPLIT_FRACTION`, `powered_days`,
`MIN_POWER_ROWS` now local to it): blocks partition the lockbox, they do not size it, so the
reach-back still decides how much evidence an eval gets. `bootstrap` (Mission Control calls
it). Dropped at the next pin bump, with a one-time migration of stored rows
(`control::migrate_retired`, `watt-rl ledger migrate`): `OutcomeEval.off_mode`,
`OutcomeEval.lcb`, `OutcomeEval.trained_rows`, `OutcomeEval.leak_suspected`,
`LedgerRow.{off_mode, lcb, leak_suspected}`, `PromotionCapability.lcb`, the views' `power` and
`lcb`, and `score::paired_lcb`. The shadow harness lives at commit 64b0766 (`shadow_evals` on re-scored evals).

## §2 act heads: support and the estimator's own variance (2026-12-05)

Trigger: Volta Gen 6 promoted on `node_role` (SNIPS 0.5076 vs live 0.5037), fleet net fell
$1.85/h → $0.99/h, rolled back after 31 min. Its choices sat where the logger rarely or never
went; the per-block SNIPS ratios scored mostly the decisions it shared with the logger.

Fix (math in `watt_train_schema::rolling` module docs, no new constant):
- **Pooled SNIPS.** With `RollingOrigin::{candidate,champion,live}_is` (`ImportanceSums` per
  factor: `n, Σw, Σw², Σw·r, unsupported`), `decide` judges one SNIPS over all blocks; the
  per-block deltas are its linearised pseudo-values, so the Jeffreys posterior's mean is the
  pooled SNIPS delta and its variance the delta-method variance `Σw²(r−V)²/(Σw)²` plus the
  between-block covariance (cluster-robust). Heavy weights (low ESS) widen it by themselves.
- **Support.** A decision with logged propensity 1 and another choice is unsupported. The value
  is then the identified set `(1−u)·V + u·[r_min, r_max]`; win needs the lower end's
  `E[Δ] > 0`, loss the upper end's `E[Δ] ≤ 0`, a set straddling 0 is not judged.
- Wire (all omitted when empty/None; a pin-line reader must accept and ignore them):
  `OutcomeEval.ess: Vec<f64>`, `OutcomeEval.support: Vec<f64>` (per factor, default `[]`);
  `RollingOrigin.candidate_is / champion_is / live_is: Vec<ImportanceSums>` (default `[]`),
  `RollingOrigin.reward_min / reward_max: Option<f64>` (default `None`); `ImportanceSums`
  (`eval.importance_sums`: `n, sw, sw2, swr, unsupported`); `LedgerRow.ess / support:
  Option<f64>` and `GateHead.ess / support` (default `None`). Writer helpers:
  `watt_rl_sdk::{act_sums_by_head, live_act_sums, act_reward_range}`.

Real re-score (207 evals from R2, same blocks with and without the sums; decide-Promote):

| Model | Evals | Before | After |
|---|---|---|---|
| Watt/Ampere | 29 | 10 | 0 (`action`: pooled E[Δ] −4.98 vs live, ESS 40.8 of 1740) |
| watt-meta/Meta | 148 | 8 | 11 (3 jobs: `next_config` support 0.000, not judged instead of a per-block "loss") |
| Watt/Volta | 30 | 2 | 2 (Gen 6 → Hold; `1796459424428002-c6` pooled +0.31 vs live, per-block mean −0.026) |

Gen 6 `node_role`: ESS 54.0 of 245 decisions, support 0.661; E[Δ] ∈ [−0.0058, +0.0100] vs
champion, [−0.0032, +0.0067] vs live over 11 blocks: not judged, the job holds.
