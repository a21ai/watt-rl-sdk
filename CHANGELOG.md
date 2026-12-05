# Changelog

## Unreleased

- **Old checkpoint formats deleted** (one migration, no fallback, breaking): checkpoints are
  safetensors only (`__metadata__.arch` `mingru` or `deltanet`) with an embedded
  `input_schema`.
  - `RuntimePolicy::from_bytes(bytes, expected_in_dim) -> Result<(RuntimePolicy, InputSchema),
    PolicyError>` replaces `from_bytes_verified`. A file without `input_schema` is refused
    (`checkpoint has no embedded input_schema; re-export it through the trainer`); anything
    else is refused (`unsupported checkpoint format: expected safetensors`).
    `expected_in_dim != 0` still checks the input width. `RuntimePolicy::new_state()` lost its
    unused `max_entities` argument; `arch_name()` reads `"mingru"`.
  - `MultiHeadPolicy::to_safetensors_bytes(&InputSchema)` (and the test-only
    `DeltaNetPolicy` writer) always writes `input_schema`; the `schema_hash` argument and
    metadata are gone. Files that carry `schema_hash` still load (unknown keys are ignored).
  - Deleted: `WRL6` (`MultiHeadPolicy::{from_bytes, to_bytes}`, `HeadKind::from_u8`,
    `POLICY_V6_MAGIC`), the `WMD1` footer (`PolicyMetadata`, `sdk_version_tuple`), the `WIS1`
    input-schema trailer (`split_input_trailer`, `append_input_trailer`,
    `export::INPUT_SCHEMA_TRAILER`), `checkpoint_input_schema` (folded into `from_bytes`),
    `DeltaNetPolicy::{looks_like_safetensors, schema_hash}`, the no-schema fallback
    (`EventSchema::{slot_input_schema, input_schema_for}`), and the schema-hash checks
    (`MultiHeadPolicy::safetensors_schema_hash`, `R2ChampionWatcher::with_expected_schema_hash`;
    `ChampionManifest::verify_wmd1_schema` is now `verify_size`).
  - `Mind::install(spec, bytes)` lost the `loops` override; `ChampionManifest.loops` is
    dropped from the wire (old manifests with it still parse). `ChampionManifest.schema_hash`
    stays on the wire (Mission Control writes it); the SDK no longer checks it.
  - The keyless champion fetch has one path: `POST /v1/datasets/presign-get`. The 404/405
    fallback to `GET /v1/datasets/presign?project=&key=` is gone; a failure is an error.
  - Census: Watt keeps three champions, all safetensors with an embedded schema: Volta gen 6
    (`80e28246`), Ampere gen 10 (`bd1e91e8`), Meta gen 6 (`aee38b03`). watt-placer gen 4
    (`WRL6`) is deleted with the old engine, not converted. Ampere gen 9 (teacher, no schema)
    is not converted: teachers come from the current champion, so a job that references gen 9
    runs without it. Ops strip `loops` from `watt-ampere/champion/manifest.json`,
    `history/gen-000009.json` and `history/gen-000010.json` in the same batch.
  - Other projects (asg-glass, quant, twetch, clip-rl, shreddys-tacos, area21-os) hold or
    snooze on older SDK lines and do not train on `wip/next`, so this deletion cannot affect
    them; each gets its checkpoints converted when it migrates.

- **No fallbacks** (breaking): an act head missing a judged scorer's importance sums on a
  block is not judged (`rolling::decide`; no per-origin path, no live sums synthesized from
  the live mean); `rolling::rolling_origins` removed; `TapeRecordRef::decode` requires the
  `WT02` magic (`TapeError::BadMagic`); `watt-rl runs` shows only a recorded `reason_class`;
  the trainer stamp check needs `spec_schema` and `build`; `WattEmbedClient::embed` no
  longer retries a failed `detect=true` request without detection, and
  `embed_texts_resilient` (drop poisoned texts as `None`) is gone.

- **The one-time ledger migration is gone**: `control::migrate_retired`, `RETIRED_KEYS`,
  `Migrated`, `Reclassified` and `watt-rl ledger migrate`. The cutover ran; a row still
  carrying a retired key fails a strict parse with `unknown field`.

- **A failed Meta proposal is failed slots** (`meta_rank::mixture_sweep`): `meta` is
  `Option<(Result<&Proposer, &ProposeError>, k_m)>`, the `Proposer::new` result as is. On
  `Err(e)` the sweep returns Meta's `min(k_m, K)` slots as `MixtureSweep::failed`
  (`FailedSlot { slot, reason, class }`, `class` = `ProposeError::class`: `model` or `data`)
  and the heuristic draws only its own `K − k_m` slots, with `select_logged`'s propensities
  for that many jobs. Mission Control ledgers each failed slot as a `failed` experiment row
  (`chooser` = `meta`, `reason`, `reason_class`) and stops writing `LedgerRow.meta_error`,
  which is still read and is dropped in the next wire batch.

- **Retired wire keys dropped** (one migration, no compat shim): `OutcomeEval.{off_mode, lcb,
  trained_rows, leak_suspected}`, `LedgerRow.{off_mode, lcb, leak_suspected}`,
  `PromotionCapability.lcb`, the view's `VsLive.power` and `GateHead.{lcb, power}`, and
  `score::paired_lcb`. Parsers stay strict: a row or `eval.json` stored before this bump fails
  with `unknown field` until rewritten once by `control::migrate_retired` (CLI: `watt-rl ledger
  migrate --in F --out F [--eval]`), which strips exactly `control::RETIRED_KEYS` and keeps
  every other key and the stored `row_id` verbatim (a migrated row's `row_id` is no longer its
  recomputed hash; nothing checks it on read).

- **`score::marginal_score(compiled, head, lockbox, labels) -> Option<f64>`**: the marginal
  (constant) predictor's score on a head with the head's own metric, on the labels the
  candidate is scored on: the anchor for a first model in place of `0.5` or the candidate's
  own score. bool: the base rate (ROC-AUC 0.5, through `outcome_metric`); number: the
  median (`neg_mae`); quantiles: each level's label quantile (mean `neg_pinball`); act and
  rank with `chosen`: the logger's mean reward; rank: a constant score through `ndcg` (its
  tie order ranks the less relevant first: the worst-order NDCG a constant model gets).

- **Leak guard removed** (`score::leak_suspected`, its `decide` and `bootstrap` branches): a
  near-perfect score (≥ 0.995 AUC on ≥ 50 rows) no longer rejects. Evidence blocks start
  strictly after the lineage cutoff (score-before-train), so a model is never scored on its
  training rows, and a near-perfect post-cutoff score is judged by the posterior like any
  other. `OutcomeEval::leak_suspected` and `LedgerRow::leak_suspected` stay parseable but are
  unread; drop them at the next pin bump.

- **Dead client API removed** (no caller in this workspace): the `watt_client::train` module
  (`WattTrainClient`, `TrainJobResponse`), `WattControlClient::{fetch_plan, latest_dataset}`,
  `CapabilityRegistry::with_capability` (use `register`) and `VecEnv::drain_stats` (read the
  public counters).

- **`watt-rl predict` read the champion without text** (CLI only; serving and eval were
  right). Its tape events never passed the record's `int8` text embedding to `Mind`, and its
  `Mind` held one entity state per entity spread over 16 shards, so unevenly hashed entities
  were evicted and restarted from a fresh state. On watt-meta's lockbox `beats_incumbent`
  read AUC 0.29 vs eval's 0.60 (`beats_incumbent_in_flight` 0.60 vs 0.71). Now events carry
  the text, `Mind` has room for every entity, and `--summary` is the SDK eval scorer itself
  (`champion_rescore` + `champion_scores`, full-precision values; a quantile head the
  champion exports is `neg_pinball`, ranks NDCG@`NDCG_K`). `synthetic_champion` gives a
  spec with a text field event tokens with a text term.

- **Dead kernel API removed** (no behaviour change for any caller in this workspace):
  `DecisionHead::argmax`, `DeltaNetPolicy::{vod, should_deliberate, head_dim}` and the
  `DeltaNetState::{num_layers, hidden, n_heads}` fields. A checkpoint's `vod.*` tensors and
  `vod_cost` metadata are now ignored at load (nothing read them).
- **Factored acts are scored by per-factor (marginal) IPS** (watt-meta spec
  `fc6f99456acee2cf`, was `db2f408f7f1eb2b4`). The joint IPS through the mixed-radix index
  matched 0 of 199 lockbox decisions on watt-meta's 56 700-choice `next_config` (rows = 0:
  never judged). Now `V_f(π) = mean_i [π_f(x_i) = a_{i,f}] · r_i / p_f(a_{i,f} | x_i)` (factor
  `f` set by the policy, the others as logged; `p_f` given the factors drawn before it for an
  in-order sampler), the head's score is the mean over factors, the logger's own value is the
  mean reward on the same rows, and `rows` = decisions with a usable per-factor propensity
  (`score::factored_value` / `factored_term` / `factored_rows` / `factored_live_value`; additive
  per row, so the paired bootstrap LCB resamples it like `act_value`). `champion_scores` and
  `watt-rl predict --summary` use it; single-discrete acts are unchanged. New optional wire
  fields (omitted when unset): `FactorDef.propensity` (the number field holding that factor's
  probability; undeclared = deterministic factor only when the act logs no joint propensity),
  `LedgerRow.propensities` (per knob, `meta_rank::KNOBS` order). `FactoredActLabel` gains
  `propensities` (empty = not judged). `meta_rank::sample_factored` returns a `FactoredDraw`
  and `meta_rank::propose` a `Proposal { features, propensity, propensities }`: Mission
  Control logs `propensities` on Meta-chosen rows. Heuristic-sampled runs derive each knob's
  marginal from their `candidate_set` draw; a deterministic slot (joint propensity 1) is 1 per
  knob; anything else is not judged. watt-meta: 9 `pick_<knob>_p` target fields (70 to 79
  slots, 61 input columns unchanged), each factor's `propensity` naming its own.

- **watt-meta `next_config` decides at `RunProposed`** (spec `db2f408f7f1eb2b4`, was
  `2acb289e6af89842`): a new ledger-stream kind (`Kind::RunProposed`, appended last, index 10;
  `meta_rank::RUN_PROPOSED`) right before each run's `RunStarted` (same entity and timestamp;
  all of a job's `RunProposed`/`RunStarted` still precede any sibling outcome). It carries the
  run context, hardware, dataset size, mode, the logged `propensity` and the chosen `pick_*`
  bins (the act's choice fields, masked at the decision), but none of the raw config knobs,
  `next`, `gpu_minutes` or heuristic fields (`RunRecord::input`, `RunRecord::proposed`). The
  act head read its own choice at `RunStarted` (the raw knobs were inputs): trivial imitation
  and a train/serve mismatch. Labels (choices, reward, propensity) are unchanged; the outcome
  heads still decide at `RunStarted` / `EpochEnd` with the config. `meta_rank::propose` steps
  the champion to a `RunProposed` with no config (the base job's knobs only seed the decode);
  a champion trained before this spec has no `RunProposed` kind, so `propose` returns `None`
  for it until Meta retrains. Ledger rows are unchanged: the event derives from them.

- **Logged-choice ranks**: `.rank(..).chosen("taken").propensity("p")` (`RankDef.chosen` /
  `RankDef.propensity`, additive optional wire fields, omitted when unset: existing specs keep
  their `version_id`). Only the chosen candidate is labelled; the head is scored by the IPS
  policy value of the argmax-score pick (`CompiledSpec::rank_value`, built on `act_value`;
  judged rows `score::act_rows`; metric `act_value`). `head_map` treats a changed `chosen` as
  a different head. Toy: `crates/watt/tests/toys/rank_ips.rs`.
- **`Mind::score_candidates`**: score K candidate events for an entity on a scratch copy of
  its state (entity, group and global tiers read, never written), 0 allocations.
  `meta_rank::meta_scores` replays the history once and uses it (scores bit-identical).
- **Hierarchical memory** (breaking for the per-head scoped memory): `memory = hier` champions
  carry a group tier and an optional global tier (one-layer MinGRUs) whose last outputs are
  fused into the entity trunk input (`fuse.group.weight`, `fuse.global.weight`); every head
  reads the entity state. Keys in `watt_train_schema::export` (§C6). The per-head `scope.{k}`
  key is retired and rejected; `ActDef.scope` names only the reward query's stream.
  `Event::global()` routes `Mind::observe` to `observe_global`. Golden cases `scope_group` /
  `scope_global` are replaced by `memory_hier_group` / `memory_hier_group_global`.
  The tiers step on the **augmented input** `[features | onehot(stream) | onehot(entity_bucket)
  | dt9 | emb]` (`obs_aug` wide; tier `enc.weight [obs_aug, H_t]`), with a global `dt` chain
  apart from the tenants', matching watt-train's forward exactly
  (`fixtures/golden/memory_hier_trainer`, `tests/memory_hier_trainer.rs`).
- **Removed dead API** (no callers): adaptive looped depth (`ComputeBudget`,
  `LoopedStepConfig` / `LoopedStepReport`, `RuntimePolicy::step_vector`,
  `MultiHeadPolicy::step_looped`; `RuntimePolicy::step_event` loses its budget argument;
  `DeltaNetPolicy::step_looped*` becomes `step_halting`, the PonderNet halting loop), the
  `SplitMix64` copies of the `Rng` helpers and `Rng::{next_u32, next_f64, next_range_f32,
  next_bool, next_normal_f32, shuffle}` / `Xoshiro256StarStar`,
  `WattControlClient::{post_mode_change, post_proposal, post_proposal_outcome}`,
  `WattTrainClient::get_train_job`, `TrainJobResponse::{is_terminal, is_success}` /
  `TrainJobStatus`.
- **Golden parity fixtures** (`fixtures/golden/`, shared with watt-train): baseline, quantile
  (sort / cumsoftplus), Q + V, Q only, temperature, hierarchical memory. Each case has the
  spec, a deterministic champion, events and the expected outputs of an independent `f64`
  reference; `crates/watt-rl-sdk/tests/golden.rs` regenerates them (`WATT_GOLDEN_REGEN=1`),
  fails CI on byte drift and checks `Mind` within 1e-5.
- **Fix: MinGRU / softmax `exp`** was a degree-5 Taylor polynomial off by up to 1.5e-4 (not the
  documented 2.8e-6); it drifted `Mind` up to 1.6e-4 from an exact trainer forward pass after
  12 steps. Now std `exp` (`policy::exp_neg`); `Mind` matches the f64 reference within 1.5e-6.
- **Researcher UX fixes** (from a zero-context friction log). `watt::label_summary` (labelled,
  positives, `warning`) and `relabel` / `outcome try` warnings for a head with 0 labels or a
  bool head with one class, naming the cause (window > tape span, an order-blind `.unless`).
  `occurs(..).where_("flag", true)` (bool filters, `watt::FilterValue`). The query parser also
  takes the builder's `.where_(f, v)` / `.where_gt` / `.where_lt` calls, `.where(..)` chained,
  quoted names and `Type::Name`, and says what to write for `hours(24)` and `.quantiles(..)`
  (`Query`'s canonical `Display` is unchanged; `watt-rl try` sends the canonical form).
  `watt-rl bench --random` (`watt_rl_sdk::mind::synthetic_champion`), `timeline --list`,
  choice names in `timeline`, `entity` column, 6-significant-digit numbers, `runs` reason on
  every row, `compare` errors on unknown run/job ids, no panic on a closed stdout. QUICKSTART
  section 7 is `watt-rl --help` (tested), with the query grammar and where offline inputs
  come from.
- **Shrink to the minimal interface** (breaking; `watt-rl-sdk` + `watt-client` src 52.5k →
  ~19k lines). Training, eval, promotion, sweeps and lineage now live only in Watt jobs / MC.
  Deleted: `autoloop`, `sweep`, `lineage`, `fleet`, `elo`, `promote`, `managed`, `engine`
  (`VerifiedEngine`), `MinGruPolicy`, `SetTransformer`/`quant`, `frontier`, `introspect`,
  `rlvr`, `explore`, `shadow`, `guard` (`FeatureCodec`), `monitor`, `leakage`, `split`,
  `index`, `decision`, `report`, `eval`, `export`, `metrics`, the legacy `export_watt_cabi!`
  macros, tape `DailyWt02Sink`/`SlidingWindowExtractor`/`read_recent_*`, WMD1 stamping;
  watt-client `autoloop_runner`, `autopilot`, `sweep`, `pack`, `promote`, `sandbox`, `hot`,
  `cabi_sign`, `flush_ledger`, train-client wait/download/batch; bins `watt-eval`,
  `watt-elo-history`; the `watt-store` crate. `RuntimePolicy` is `MultiHead | DeltaNet`.
  `OpsCapability` is `id`, `write_flag`, `kind`, `is_armed`, `gate_name`, `propose`.
  `ChampionManifest` drops `model_card` and `gates`. Moved: `lockbox_hash_*`,
  `lockbox_version_id`, `LockboxHasher` → `watt_train_schema::lockbox` (re-exported at the
  old SDK paths). `ChampionStore` (minimal local champion dir) → `watt_client`.
- **Invariant CI** (`scripts/invariants.sh`): #11 no project names in SDK source (doc
  examples now use generic names), per-project ML-LOC budget (`scripts/ml_loc.sh`, ratchet
  in `scripts/ml_loc_baseline.txt`), #2 no hand knobs on `Project` and #3 no `label` hooks on
  `OpsCapability` (`crates/watt/tests/invariants.rs`), and the release zero-alloc/p99 gate.
- **`watt-meta`**: the meta-optimizer as a Watt-RL project (ledger runs as events,
  `promoted_7d` / `elo_7d` outcomes, `next_config` act); `--local <ledger.json>` builds offline.
- `Category::from_index` (derived) and `Category::from_name`; `planner::ledger_runs` /
  `LedgerRun` / `ConfigFeatures::unknown`; `WattControlClient::fetch_projects` /
  `fetch_all_ledgers` (`GET /v1/projects`).
- **MinGRU safetensors with event tokens** (`arch="mingru"`, Watt Training's layout):
  `MultiHeadPolicy::{to,from}_safetensors_bytes`, `step_event` (`loops` ticks of encoder +
  `event.*` + layers), fields `event` / `loops`; `RuntimePolicy` detects it. Shared
  safetensors helpers (`split_safetensors`, `serialize_safetensors`, actor/event tensor
  read/write, `head_names`/`head_kinds` metadata now also written by DeltaNet).
- `EventEngine::with_loops` (WRL6 champions whose loop count lives in the champion manifest):
  the RuntimeEngine and the incumbent lockbox score honour it.
- Fix: `EventEngine::step_record` stepped an empty feature buffer.
- **`watt_client::Project`**: `.events(src).capabilities(reg, state).latency_us(b)` then
  `.serve()` / `.train_once()` / `.run()` (serve + retrain on +10% events). Env-only config.
- **One RuntimeEngine** (`watt_client::RuntimeEngine` over `watt_rl_sdk::serve::EventEngine`):
  per-tenant bounded state, dt + event tokens, champion hot-swap after warm-up replay,
  `ChampionInstalled` on every install. The same `EventEngine` scores the lockbox
  (`serve::score_lockbox`), so eval runs exactly what production runs.
- **`Job::train` / `Job::sweep`** (`watt_client::job`): `/plan` (or local `planner::plan` from
  `base_job`) → `select` → parallel train jobs (`RunEvent`s with config, sweep id, dataset
  version; checkpoints CAS in R2) → sealed-lockbox eval of incumbent + candidates →
  `promote_and_report` (shared with `watt-eval promote`) → champion published to R2.
  **Every job ends as ledger rows**: the winner via promotion, losers `rejected` with the
  reason, failures `failed` (new verdict; no score, `reason` required) — one
  `experiment_seq` per sweep.
- `RuntimePolicy::{step_event, has_event_tokens}`.
- **Project surface** (`watt_rl_sdk::project`): `EventRecord`, `EventSource`, `Heads` /
  `HeadSpec` from a `CapabilityRegistry`; `OpsCapability::label(events, i)` is the
  capability's outcome (training label; `None` = masked, WT02 action `-1`).
- **One Dataset builder** (`watt_client::dataset_builder`): events + outcomes → daily WT02
  shards, dedup, day split (lockbox ≥ 15% newest, val ≥ 15% of the rest, `val_from_ms`),
  leakage scan, sealed lockbox in R2, train/val publish, `DatasetEvent`.
- **Evaluator metrics:** `EvalMetric::{BestF2, EntityRocAuc, FirstFireF2}` (+ `parse`,
  `compute_grouped`, `is_implausible`); `HeadBinding.label` is a `LabelSource`
  (`Action(i)` / `ContTarget(i)` / `Fn`); `binary_prob`.
- wt02 `ssl_next_event` and `loss_weighting` are Trainer (watt-train `01ec3ab2`);
  `val_from_ms` (`--val-from-ms`). `meta::plan_grid` adds the param-matched MinGRU L2 ×2
  alternative to the derived DeltaNet.
- **Planner in the schema** (one implementation for SDK and Mission Control):
  `watt_train_schema::recipe` (moved from the SDK; `derive_recipe` adds lr and epochs),
  `meta::{base_job, plan_grid, apply_features, plan, select, SweepBudget, PlannedJob,
  plan_to_json, parse_plan, wt02_supports}`. Re-exported as `watt_rl_sdk::planner`.
- `DatasetEvent` (`POST /v1/rl/datasets`); `RunEvent.sweep_id` / `dataset_version`;
  `WattControlClient::{post_dataset, fetch_plan, latest_dataset}`.
- Removed the NotYet `project_reward` field: rewards are capability outcomes → head labels.
- `derive_backbone` recalibrated: parameter target `PARAMS_PER_RECORD (24) × n_records`
  (was `n/20`). ASG's 90k records now derive H224 L4 (7 heads), inside the measured
  192–256 AUC optimum; the old rule floored at H64 (−2.3 alert / −3.5 spam AUC).
- `Wt02TrainConfig::event_entity: Option<bool>` (`--event-entity`, Trainer): the event-token
  entity term is opt-in; watt-train defaults it off.
- `WattControlClient`: a 400 for an "unknown field" (Watt runs an older contract than the
  client) is spooled and replayed later instead of dropped. Found when ASG's v0.10.0 events
  met a Watt still on v0.9.12.
- watt-train `747ccea3` trains `event_tokens`, `latency_budget_us` and the derived backbone
  (`--arch auto`) on train-wt02. They are now `Trainer` in the schema, and `arch` accepts
  `"auto"`. **Breaking:** the separate `recipe` field (it was NotYet and unused) is removed;
  use `arch: "auto"`. `event_tokens` and `mm_patch_dim` together are refused, as in the
  trainer.
- Event tokens: `V_ent = 0` turns the entity term off (no `event.ent_emb` tensor). That is
  the recommended default at depth 1, where per-conversation embeddings memorize (ASG
  finding). Entities return with the Phase B hierarchy.

## v0.10.0 — 2026-12-04 (Bitter-Lesson pilot on ASG)

One coherent release (Harrison: no interim tags). Active stack: ASG + SDK + watt-train + Watt
Mission Control. Other projects are on hold.

### Architecture (north star: a project declares event streams, outcomes, its `OpsCapability` registry and a latency budget; everything else is derived)

- **Universal event tokens** (`events`):
  - `EventTokenizer` (bounded per-tenant gap tracking) and `EventEmbeddings`.
  - `DeltaNetPolicy::step_event` computes `enc(features) + type_emb[stream] +
    ent_emb[hash(tenant)] + dt9·W + deq(emb_i8)·W_txt`, with exact formulas (`dt_features`,
    `entity_bucket`, `derive_entity_vocab`) agreed with watt-train.
  - Safetensors keys `event.*` and metadata `event_*`.
  - Hand features are eval baselines only.
- **Learned test-time compute:**
  - PonderNet halting (`HaltingHead`, `halt.*`, `halting="pondernet"`) replaces the hand
    margin threshold in `DeltaNetPolicy::step_looped` when present.
  - A value-of-deliberation head (`vod.*`, `vod_cost`) adds `should_deliberate()` and
    `value_of_deliberation()`.
- **Derived backbone:** `recipe::derive_backbone(n_records, latency_budget_us, CpuProfile)` (`n_heads` = `heads_for(H)`: H/64 when 64 divides H, else H/32, matching watt-train)
  (DeltaNet + one top SWA layer + sparse MoE, sized from data and shrunk to the CPU budget);
  `est_step_us`.
- **Heads:** `HeadKind::Listwise = 3` plus `listwise_probs_into`.
- **Project-level reward:** `CapabilityManifest.outcome: Option<OutcomeSpec>`, the one
  business outcome; capability heads are auxiliaries.
- **Meta-optimizer:** `watt_train_schema::meta` (`features_from_job`,
  `outcomes_from_events`, `rank_candidates`). P(beats champion) and expected chained-Elo gain
  per GPU-minute from the Watt ledger. Mission Control serves `/v1/projects/{p}/plan`.
- **Trainer schema fields, NotYet until watt-train lands each one** (`validate()` and MC
  refuse them): `event_tokens`, `event_v_ent`, `ssl_next_event`, `loss_weighting`,
  `halting`, `halt_max_steps`, `halt_beta`, `vod_head`, `recipe`, `latency_budget_us`,
  `project_reward`, plus `selfplay_pool` on ppo-cabi.

- **Looped inference matches watt-train:** every looped pass is its own schedule slot, with
  its own DeltaNet state, conv taps and attention window (`layer_schedule`, `schedule_len`;
  `DeltaNetState::for_policy` sizes by slot). Before, passes shared one state per layer and
  looped checkpoints served differently from training. Unlooped policies are unchanged.
- **Trainer flags enabled:**
  - watt-train trains `loop_start`, `loop_end`, `short_conv_k`, `ple_vocab`, `ple_dim`,
    `mm_patch_dim` and `moe_shared_expert` on wt02; they are now `Trainer` in the schema.
  - On ppo-cabi the same holds except `short_conv_k`. `attn_every` on ppo-cabi is back to
    NotYet, because ppo-cabi refuses both.

### Control plane

- **Endpoint-deletion contract for ASG:**
  - `ProposalEvent` / `ProposalOutcomeEvent` feed the Watt review queue.
  - `EvalSample` is the line format of `eval_output` R2 artifacts (per-thread evals).
  - `CapabilityView.recent_proposals` and its metric.
  - `RuntimeMetric.key` / `HealthCheck.name` must follow `<scope>.<name>`
    (`is_dashboard_key`, enforced). The SDK drift check is renamed `runtime.feature_drift`,
    and `dashboard_key()` normalizes legacy keys.
  - `DriftPulse.alarm`.
- `WattControlClient::post_proposal` / `post_proposal_outcome`.
- `ArtifactRef.bucket: Option<String>` (`None` = fleet bucket). `ChampionManifest::artifact_ref(bucket)`
  lets the champion watcher post `ChampionInstalled.artifact` for bytes already published in
  a project bucket, without re-uploading.
- **`watt-eval` CLI:** `seal`, `fetch`, `history`, `compare`, `promote` (runs
  `promote_generation` from a JSON spec and posts the `EvalReport` + `PromotionEvent`),
  `flush`.

### Dedup (on ASG's path)

- The DeltaNet safetensors header is parsed by the shared strict JSON parser
  (`watt_train_schema::json`). The private header parser (~230 lines) is deleted.
- `json.rs` (MinGRU / multi-head weight JSON) stays as the streaming numeric parser on
  purpose. The shared value parser keeps numbers as strings, which would allocate once per
  weight on multi-megabyte files.

### Fixes and friction (Quant)

- **Behavior change:** `strictly_beats(x, Some(NaN))` is now `false`; a NaN incumbent fails
  closed.
- `ExperimentVerdict: FromStr`.
- `FleetCorrection::with_run_id` / `targets`: corrections can target one run when
  `experiment_seq` repeats. Mirrored on the wire as `LedgerRow.corrects_run_id`.
- `CartridgeEnv` / `CartridgeMultiEnv`: `step` and `step_ext` default to each other
  (implement either), and `create` is optional with the constructor export form.
- Autopilot:
  - `AutopilotCheck::check_with_prior` sees earlier results.
  - `ProcessState` is `Deserialize`, with `ProcessState::from_check`.
  - `ProcessInfo` and `process_details` give uptime, CPU, RSS and command line in one `ps`
    call, and `ProcessCheck` records them.
- **Breaking:** `AutoLoopScheduler` is **off by default**. It runs only with
  `AutoRetrainConfig::schedule_secs > 0` (`with_schedule_secs`); otherwise `spawn` starts no
  thread (`is_running() == false`). Retraining is meant to come from the Watt control plane.

### Migration (ASG; other projects are on hold)

- **`GenerationCandidate` struct literals:** add `ledger_rows: None`, or pass Watt's rows
  from `WattControlClient::fetch_ledger`, which is required once the local spool is pruned.
- **`DeltaNetPolicy` struct literals** (watt-train): add `event: None, halting: None, vod:
  None`.
- **`CapabilityLockboxScore` literals:** add `lockbox_hash`.
- **Metric keys and check names** must be `<scope>.<name>`.
- **AutoLoop users** who want the old behaviour set `schedule_secs`.

### Storage rule

Local storage rule (Harrison): RocksDB only for small key/values; everything large only in R2,
never duplicated. Locally only a bounded sha256 download cache and a small spool of unsent
events.

- watt-client `ContentStore`:
  - Downloads go through a bounded sha256-keyed cache (`DatasetCache`, default
    `~/.area21/cache`, 20 GiB; `with_cache`). New `get_cached(ref)`; `get_to_file` is removed.
  - **Breaking:** `fetch_lockbox(version_id)` returns `(shard name, cache path)` pairs and
    makes no copy. It refuses a lockbox larger than the cache bound.
  - **Breaking:** `seal_lockbox(.., remove_local)` deletes the local shards once R2 confirms
    every shard.
- `WattControlClient`:
  - `flush_ledger` prunes acknowledged rows from the local lineage JSONL, which now holds only
    unsent rows, and writes the `<slug>.pruned` marker. The offset file is gone.
  - New `fetch_ledger(project, model)` (`GET /v1/projects/{p}/experiments`).
- `promote_generation`:
  - Decides from ledger rows: `GenerationCandidate::ledger_rows` (Watt's rows, merged with
    unacked local rows by `row_id`), or the local spool when offline. With `ledger_rows: None`
    it refuses a pruned spool.
  - It no longer writes local `project_elo` cache rows.
  - **Breaking:** new field `GenerationCandidate::ledger_rows`.
- SDK `lockbox_hash_named` (shards hashed by name from any path, e.g. cache paths) and
  `ledger_pruned_marker`. `DatasetCache::max_bytes`.

## v0.9.12 — 2026-12-04

R2 is the source of truth (Harrison).

- Contract:
  - `ArtifactRef { key, sha256, bytes, kind }` with `ArtifactKind` (`model`, `lockbox`,
    `lockbox_shard`, `eval_output`, `dataset`, `other`). `validate()` rejects local-path or URL
    keys and non-hex SHA-256s.
  - `LockboxManifest` / `LockboxShard`.
  - Canonical keys `blob_key(sha256)` (`blobs/sha256/<sha>`) and
    `lockbox_manifest_key(version_id)`.
  - **Breaking:**
    - `RunEvent.artifacts` is `Vec<ArtifactRef>` (`artifact_sha256` is removed).
    - `PromotionEvent.champion: Option<ArtifactRef>` replaces `champion_sha256`.
    - `EvalReport` gains `lockbox`, `candidate` and `outputs` refs.
    - `ChampionInstalled.artifact` must match the loaded `sha256`, which must be 64 hex digits.
- watt-client `ContentStore`:
  - `put_bytes` / `put_file` upload content-addressed and idempotently.
  - `get_bytes` / `get_to_file` verify size and SHA-256.
  - `seal_lockbox` seals once per version id; re-sealing identical content is a no-op and
    conflicting content is an error.
  - `fetch_lockbox(version_id, dir)` verifies every shard and re-derives the version id from
    the bytes.
- watt-client `WattControlClient`:
  - `post_manifest/run/eval/promotion/champion_installed/mode_change` validate the event, then
    POST. A 4xx is an error; a transport failure, 429 or 5xx spools to
    `<lineage>/spool/events.jsonl`.
  - `flush_spool` replays the spool in order; rejected events move to
    `events.rejected.jsonl`.
  - `flush_ledger(lineage_dir, project)` sends the local lineage JSONL to `/v1/rl/ledger` in
    batches with `row_id`s, resumable from a stored offset.

## v0.9.11 — 2026-12-04

Event contract completed against Harrison's list. No heartbeat, no periodic posting and no
polling.

- `CapabilityManifest` is attached as `manifest` to every `RunEvent`, `EvalReport` and
  `PromotionEvent`, and is validated with them.
- `RunEvent` gains `config` (for train runs, the canonical `TrainJobSpec` JSON, checked
  strictly by `validate()`), `artifact_sha256` and `result` (metrics).
- `PromotionEvent` gains `capability_elos` (chained Elo per capability).
- `CapabilityModeChanged` gains `from_live_status` / `to_live_status` for shadow↔live flips.
  `CapabilityRegistry::mode_changes` fills them for model-backed capabilities.

## v0.9.10 — 2026-12-04

- **Breaking: all training-freeze code is removed** (Harrison). A freeze is Harrison telling
  agents to stop work; it never lives in code.
  - Deleted: `training_freeze_active`, `training_freeze_active_for`, `training_freeze_for`,
    `training_freeze_from`, `set_training_freeze_override`, the `WATT_TRAINING_FREEZE`,
    `~/.area21/TRAINING_FREEZE` and `training_freeze.d` checks, and the autoloop scheduler's
    freeze skip.
  - `WattTrainClient::submit_train_job` and `WattSandboxClient::submit` always submit.
  - Migration: delete any calls to these functions.
- watt-client `R2Config::list_objects(agent, prefix, continuation)` returns `(Vec<(key,
  size)>, next_token)` (S3 ListObjectsV2, presigned with the same SigV4 code as
  `presign_url`). `R2Config::list_all_objects(agent, prefix, max_pages)` follows the
  continuation tokens. Asked for by Watt ops for the R2 ledger rebuild, so Mission Control
  carries no SigV4 of its own. `presign_url` now shares one signer with bucket-level requests.

## v0.9.9 — 2026-12-04

No heartbeat (Harrison): the control plane is event-driven. Nothing is posted on a timer.

- **Breaking:** `CapabilityHeartbeat` and `heartbeat_from_views` are removed. New events in
  `watt_train_schema::control`:
  - `RunEvent` (`started`, `finished`, `failed`, `canceled`);
  - `EvalReport` (`lockbox` or `rebaseline`: its ledger rows plus `observed`, the live
    observations since the last report);
  - `ChampionInstalled` (posted by the champion watcher when production loads a gen/sha);
  - `CapabilityModeChanged` (write flag flips);
  - `PromotionEvent`, unchanged.
- `LiveObservation` carries the `/rl/mind` payload: outcome stats, runtime, model card, recent
  decisions, metrics, checks. It is bounded and rides on `EvalReport` or `ChampionInstalled`.
  `attach_live_mind` now fills a `LiveObservation`. `outcome_pulses(views)` replaces
  `heartbeat_from_views`. `CapabilityRegistry::mode_changes(model, before, after, actor)`
  returns one event per capability whose armed state flipped.
- `project_view(project, model, &ProjectInputs { manifest, last_eval, champion, mode_changes,
  rows })`. `ProjectView` gains `serving_generation`, `champion_installed_ms` and
  `last_eval_ms`. Metrics: `watt_rl_serving_generation`,
  `watt_rl_champion_installed_timestamp_seconds` and `watt_rl_last_eval_timestamp_seconds`
  replace the heartbeat timestamp.
- **Project-scoped training freeze:** `training_freeze_active_for(project)` /
  `training_freeze_for(project, env, home)`.
  - `WATT_TRAINING_FREEZE` = `1`/`true`/`yes`/`on`/`all`/`*` freezes every project; any other
    value is a project list.
  - `~/.area21/TRAINING_FREEZE` still freezes everything, whatever it contains.
  - `~/.area21/training_freeze.d/<slug>` freezes one project. The `.d` is deliberate: macOS
    filesystems are case-insensitive, so `training_freeze/` would be the fleet marker.
  - Train, sandbox and autoloop submissions check their own project.

## v0.9.8 — 2026-12-04

Control-plane refinements (Harrison via Dagny): projects serve no observability or ML
endpoints, and evals stay with the projects.

- The heartbeat now carries everything `/rl/mind`, scorecards, drift alarms and autopilot JSON
  served:
  - `runtime` (`RuntimeReport` with `DriftPulse` and `RewardJoinPulse`);
  - `model_card`;
  - `recent_decisions` (at most 64);
  - `metrics` (`RuntimeMetric`, at most 256);
  - `checks` (`HealthCheck`, at most 128).

  `ProjectView` and `render_metrics` expose runtime, metrics and checks. New series:
  `watt_rl_runtime_*`, `watt_rl_drift_*`, `watt_rl_reward_join_rate`, `watt_rl_metric{key}`,
  `watt_rl_check_status{check}`.
- SDK `report` module: `attach_live_mind(&mut heartbeat, &LiveMindSnapshot)`,
  `runtime_report`, `model_card_report`, `decision_samples`, `runtime_metrics`, `drift_check`
  and `drift_pulse`. watt-client: `AutopilotReport::health_checks()`.
- Eval reporting: verdict `evaluated` for eval-only runs (`ExperimentVerdict::Evaluated` and
  the wire `Verdict::Evaluated`; it never bumps a generation). Ledger rows can carry eval
  detail: `metric`, `rows`, `leak_suspected`, `live_baseline_name`, `incumbent_score`, `lcb`.
- `CapabilityHeartbeat::new`. Heartbeat `validate()` enforces the list bounds.
- Dropped from the plan: eval/promote as Watt job stages.

## v0.9.7 — 2026-12-04

Watt training control plane, wire contract v1 (Harrison via Dagny). See
`docs/WATT_CONTROL_PLANE.md`.

- `watt_train_schema::control` (re-exported as `watt_rl_sdk::wire`), all strict:
  `CapabilityManifest`, `CapabilityHeartbeat`, `LedgerRow` v2 (experiment, rebaseline and
  correction in one kind-tagged row, with `validate()` and an idempotent `row_id`), and
  `PromotionEvent`. Read models `ProjectView` and `EloHistory`.
- Pure functions for Mission Control, so there is one implementation of each rule:
  `elo_history(project, model, &rows)` (the chain-linked replay, now on in-memory rows),
  `incumbents`, `project_view`, `render_metrics` (Prometheus), `parse_ledger_rows` and
  `intelligence_elo`.
- `wire_object!` / `wire_enum!` generate the struct, a strict parser (unknown keys, missing
  required keys and unknown enum values are errors) and the JSON writer.
- SDK:
  - `CapabilityRegistry::manifest(model, display_name, state)` and `heartbeat_from_views`.
  - `ExperimentRecord::{to,from}_ledger_row`, `RebaselineRecord::to_ledger_row`,
    `FleetCorrection::{to_ledger_row, parse_line}`, `read_ledger_rows_from`,
    `ledger_row_from_line`.
  - `compute_intelligence_elo` delegates to the shared formula.
- `TrainJobSpec::capability_manifest` (optional, validated on parse).
- **Breaking:**
  - The `elo` history types are now the wire types. `EloAnnotationKind` is a plain enum;
    annotation details are fields on `EloAnnotation` (`capability`, `old_lockbox`,
    `new_lockbox`, `linked`, `entry_elo`, `from`, `to`).
  - `EloHistory::to_json` lists per-capability Elo as `[{"capability","elo"}]`.

## v0.9.6 — 2026-12-04

Fleet-feedback batch (Dagny, approved by Harrison). No new external dependencies;
`watt-rl-sdk` still has 0 normal dependencies and `#![forbid(unsafe_code)]`. Deliberate
behavior fixes are marked **behavior change**; API breaks (allowed for this WIP) are marked
**breaking**.

### Correctness

1. **Lineage verdicts and strict promotion**
   - `SweepRunner::with_fleet_lineage` now records every trial as `held` by default, writes
     failed jobs and failed lockbox evals as `rejected` (with `job_id` and a short error in
     `metric_desc`), and writes `promoted` only when the new
     `SweepRunner::with_promote_predicate(|eval, artifact| ...)` returns `true`. The sweep's
     in-run best is never a promotion by itself. The optional `LineageLog` uses the same
     verdict. **Behavior change.**
   - `ExperimentVerdict::Baseline` (added in v0.9.4) is unchanged.
   - `ExperimentRecord::with_arch`, `with_job_id_opt`, `with_verdict`;
     `watt_rl_sdk::detect_arch_label(bytes)`. `promote_if_better_with_lineage*` fills an empty
     `arch` from the checkpoint bytes.
   - New `ChampionStore::promote_if_strictly_better` and
     `ChampionStore::promote_if_lcb_and_strictly_better` take a `RescoredPromote` whose
     `incumbent_score` is the incumbent **re-scored on the current lockbox**. Ties and `NaN`
     lose (`watt_rl_sdk::strictly_beats`). Passing `incumbent_score: None` while a champion
     exists is an `InvalidInput` error. Results come back as `PromoteDecision`
     (`outcome`, `verdict`, `beat_incumbent`, `lcb`, `record`).
   - Promoted generations are `max(store, ledger) + 1` in the new methods and in
     `promote_if_better_with_lineage_in`, so an unseeded store never writes a duplicate
     generation into a ledger that is already ahead (Twetch).
   - `promote_if_better` and the AutoLoop eval-only verdict reject ties even with the default
     `min_improvement_delta = 0.0` (ASG gens 1/3/4 tie-promotions). **Behavior change.**
   - Ledger helpers: `read_fleet_incumbent[_from]` (latest valid promotion per
     `(project, model, capability)`), `append_fleet_correction[_to]` + `FleetCorrection`
     (append-only demotion of false `promoted` rows), `parse_record_line`,
     `fleet_counters_in`, and `append_fleet_experiment_scoped_to(.., CounterScope::Capability)`
     for per-capability generation/seq counters.
   - `PromoteOutcome::Held` and `PromoteOutcome::Unseeded` were added in items 15–19 below.

   *Migration:* add `.with_promote_predicate(...)` to sweeps that should promote; replace
   `promote_if_better_with_lineage` with `promote_if_lcb_and_strictly_better` (or
   `promote_if_strictly_better`) and pass the incumbent's score re-run on today's lockbox;
   correct false `promoted` rows with `append_fleet_correction`.

2. **`R2ChampionWatcher` restart gap**
   - The last verified manifest is persisted to `<store dir>/champion_manifest.json`
     (`LOCAL_CHAMPION_MANIFEST_FILENAME`) and reloaded on construction when it matches the
     champion bytes on disk. `R2ChampionWatcher::last_manifest()`,
     `ChampionWatchHandle::last_manifest()`, `local_manifest_path()`.
   - `spawn_with_bytes_callback` / `spawn_with_callback` fire once on the first poll after
     construction when that poll did not install a new champion (up to date, no remote
     manifest, or a network error) but a matching local champion + manifest exist.
   - `ChampionStore::dir()`.

   *Migration:* delete local restart workarounds (e.g. ASG `57f7aab`); read per-champion
   runtime config such as `loops=2` from the callback's manifest or `last_manifest()`.

3. **`download_train_artifact`**: both hops (MC and the `302` presigned R2 follow) use a
   600 s timeout (`DEFAULT_TRAIN_ARTIFACT_TIMEOUT_SECS`) instead of the 45 s API agent, with
   4 attempts and exponential backoff on transport errors, `408`/`429`/`5xx`, and truncated
   bodies (`Content-Length` checked). `WattTrainClient::with_artifact_timeout`,
   `with_artifact_retry`.

   *Migration:* none; remove caller-side retry loops.

4. **`WattTrainClient::list_active`**: `GET /v1/train/jobs?status=active` (live on MC
   `bbdc6b7e`), falling back on `405` to `POST /v1/train/jobs/list` with `{"status":"active"}`.
   It never POSTs to `/v1/train/jobs`, which would submit a job.

   *Migration:* none.

### Fit gaps

5. **Multi-action cartridges**: `CartridgeMultiEnv` + `CartridgeMultiEnvAdapter`, exported with
   `export_cabi_env!(multi MyWorld);` or `export_cabi_env!(multi my_prefix, MyWorld);`, built
   on `export_watt_ppo_cabi_multi!`, which is the blessed multi-action path.

   *Migration:* implement `CartridgeMultiEnv` instead of hand-written `MultiActionEnv` + macro.

6. **`Wt02DatasetBuilder::build_with_options(.., Wt02BuildOptions)`**:
   `with_lockbox_last_days(n)` seals the last `n` UTC days (train/val split the rest in the
   `train_frac : val_frac` ratio); `with_row_transform(|row: &mut Wt02Row, ctx| RowAction)` for
   PII scrubbing or dropping rows (`ctx.day` for per-day logic); `with_residual_baseline`.
   Re-encoding now goes through the lossless `Wt02Row`, which fixes a v0.9.5 bug where
   `with_causal_residual_window` dropped `decision_seq`, logits, `schema_hash`, and `int8`
   embeddings from every record.

   *Migration:* projects with their own lockbox-by-date or scrub passes switch to
   `build_with_options`. Rebuild any v0.9.5 dataset made with `with_causal_residual_window`.

7. **`RollingCausalResidualizer::with_baseline(window, CausalBaseline)`**: `RollingMean`
   (default, unchanged), `RollingMedian`, `Ewma { alpha }`, `LastValue`,
   `SeasonalLag { lag }`, `Fixed(v)`. All causal and 0-alloc per observation.

   *Migration:* none; opt in where a mean baseline is wrong (spiky or seasonal targets).

8. **`submit_and_wait`**: `TrainJobSpec::wt02_for_stream(project, None)`,
   `Wt02TrainConfig::with_all_streams()` / `with_stream(Option<u16>)`, and `--stream all` send
   `"stream":null` (`WT02_ALL_STREAMS`). The artifact download retries (item 3). Failure errors
   (here, in `SweepRunner` and in `submit_and_wait_batch`) now include node, `unschedulable`,
   and the stderr/stdout tails (`TrainJobResponse::failure_summary()`).

   *Migration:* drop `on_status` tail capture used only for error messages.

9. **`AutopilotSnapshot::collect_with_checks(.., &[&dyn AutopilotCheck])`** returns an
   `AutopilotReport` with per-check `DomainCheckResult`s, the worst `CheckStatus`, and
   `step1_monitor_required: true`. A `(name, closure)` tuple implements `AutopilotCheck`.
   Panicking checks report `Fail`. The last-verdict probe skips correction lines.
   `AutopilotSnapshot` is fleet hygiene; it is **not** a replacement for a project's Step-1
   production monitor.

   *Migration:* move domain checks from the `domain_health` closure into `AutopilotCheck`s.

### Perf

10. **`PolicyTapeEvaluator`** (`watt_rl_sdk::eval`): loads a `WRL6`/`WRL7`/`DeltaNet`/`WST1`
    champion once, keeps one recurrent state per entity (default key `(tenant_id, stream_id)`,
    overridable), steps every decision in tape order, and joins delayed rewards by
    `decision_seq`. A repeat evaluation performs **0 heap allocations** (asserted with
    `watt-alloc-count`).

    Release bench (`cargo test --release -p watt-rl-sdk --test v096_fleet_feedback --
    --ignored --nocapture`, Apple M3 Max, 20k decisions × 64 entities, WRL7 2 heads, L=2):

    | Shape | Baseline-only join | Before: per-record load | Before: history replay | After: `PolicyTapeEvaluator` |
    | --- | --- | --- | --- | --- |
    | obs 32, H 128 | 16–20 M rec/s | 40–46 k rec/s, 18 allocs/rec | 22–25 k rec/s | 93–98 k rec/s, p50 10.2 µs/rec, 0 allocs |
    | obs 64, H 256 | 23–25 M rec/s | 14 k rec/s, 18 allocs/rec | 7.5–8.2 k rec/s | 28–30 k rec/s, p50 33–36 µs/rec, 0 allocs |

    Root-caused against the real report (Area21 OS `area21-tape eval`, 249,161 lockbox rows,
    `gen2_tenant_posw.wrl7`, which is a raw `deltanet` SafeTensors checkpoint: H=256, L=2,
    4 heads). The real run now takes **13.7 s = 18,159 rec/s** and matches the SDK microbench on the
    same file (56.6 µs/rec, 17.7k rec/s at `loops=1`; 100 µs/rec at `loops=2`; 0 allocs per
    record; `new_state` 0.4 µs; load 2.9 ms once). A `sample` profile is ~100% DeltaNet
    `matvec_fma4` / `run_layer`. The reported 159–313 rec/s does not reproduce with the current
    binary; it was most likely measured on an older build or a contended machine. Real-checkpoint
    bench: `WATT_BENCH_MODEL=<path> cargo test --release -p watt-rl-sdk --test v096_fleet_feedback
    bench_real_checkpoint -- --ignored --nocapture`. The SDK floor is now the MinGRU trunk GEMV
    (~10 µs at H=128, L=2). A 4-entity `step_trunk_batch4` path was tried and dropped: no
    measurable gain, because the kernel is compute-bound, not bandwidth-bound. Benchmarks use
    a std-only harness (p50 / max-of-5 / allocs per op) to keep 0 new dependencies; criterion
    was not added.

    *Migration:* replace per-record model loading or history replay in lockbox eval with
    `PolicyTapeEvaluator::from_bytes_verified(..).evaluate_correlated(..)`.

### Quant follow-ups

11. **`submit_and_wait` keys on `job_id`**: polls and downloads by `TrainJobResponse::key()`
    (`job_id` when MC returns one, else `id`). `TrainRunResult::submit` exposes the submit
    response (**breaking**: new field on a pub-field struct). New `submit_and_wait_detailed`
    returns a `TrainRunError { submit, status, message }`; failures include node,
    `unschedulable`, and the stderr/stdout tails. `SweepRunner` and `submit_and_wait_batch` key
    on `job_id` too.

    *Migration:* read `result.submit.job_id`; use `submit_and_wait_detailed` where you need the
    node or tails as data.

12. **`promote_if_better_with_lineage` takes a `LineagePromote` args struct**, and
    `promote_if_better_with_lineage_in` is removed (`lineage_dir: Option<&Path>` is in the
    struct). No `#[allow(clippy::too_many_arguments)]` left on it. **Breaking.**

    *Migration:* `store.promote_if_better_with_lineage(&cfg, &LineagePromote { candidate_bytes,
    candidate_returns, incumbent_returns, gate: &gate, experiment: &exp, lineage_dir:
    Some(&dir) })`, or move to `promote_if_lcb_and_strictly_better`.

13. **Cartridge constructors and truncation**: `export_cabi_env!(prefix, MyWorld, ctor)` and
    `export_cabi_env!(multi prefix, MyWorld, ctor)` export a variant built by any
    `fn(u64, i32) -> MyWorld`, so one type ships several cartridges under distinct prefixes.
    `CartridgeEnv::step_ext` / `CartridgeMultiEnv::step_ext` return `CartridgeStep { reward,
    terminated, truncated }` (default: `step` with `truncated = false`). The C ABI ends the
    episode on either; the `Env`/`MultiActionEnv` adapters report them separately.

    *Migration:* Quant: one `export_cabi_env!` per constructor; implement `step_ext` for
    time-limit or data-end truncation.

14. **Autopilot probes**: `AutopilotCheckConfig::with_git_probe(GitProbe::{Full, HeadOnly,
    Off})` and `with_git_cache_ttl(..)` (per-`repo_dir`, in-process);
    `AutopilotSnapshot::git_probe` reports `fresh` / `cached` / `head_only` / `off`. Built-in
    checks: `ProcessCheck` (`pgrep -f`, with `ProcessState::{Running, NotRunning,
    ProbeFailed}`; a failed probe is `Warn`, not "down") and `EndpointCheck` (HTTP `2xx` within a
    timeout, optional body match), plus `probe_process`. These plug into `collect_with_checks`
    (item 9). New pub fields on `AutopilotCheckConfig` / `AutopilotSnapshot`. **Breaking** only
    for struct-literal construction.

    *Migration:* replace hand-written process/endpoint probes with `ProcessCheck` /
    `EndpointCheck`; use `GitProbe::HeadOnly` or a cache TTL on large repos.

### Twetch ledger audit (high priority)

Root bug: every Twetch path marked `promoted` whenever an `LcbGate` against a static baseline
passed, so regressions were promoted (operator gens 4/5/7/8; NFT MAE 0.385→0.445, 0.352→0.449).

15. **Generation numbering**: every promotion path writes `max(store, ledger) + 1` (item 1).
    New `ChampionStore::seed_from_ledger(dir, project, model, capability)` raises a fresh
    store's generation to the ledger's latest promoted generation without touching weights.
16. **Per-capability counters are now the default**: `append_fleet_experiment[_to]` and every
    promote path count `generation` / `experiment_seq` per `(project, model, capability)`
    (`CounterScope::Capability`, the new default; `CounterScope::Model` is opt-in). Identical
    for single-capability models. **Behavior change** for multi-head ledgers: new rows of an
    interleaved model continue from that capability's own maximum.
17. **Ledger incumbent + strict beat**: `watt_rl_sdk::incumbent(project, model, capability)` /
    `read_fleet_incumbent[_from]` return the latest valid promotion (corrections applied).
    `ChampionStore::promote_over_ledger_incumbent(cfg, req, gate, experiment, dir)` promotes only
    on a strict scalar beat in the metric's direction (ties and `NaN` lose) over
    `req.incumbent_score` (the incumbent re-scored today, preferred) or else the ledger
    incumbent's score. With a gate, the paired LCB must also pass. A candidate that beats only a
    static baseline is rejected (regression test included).
18. **`PromoteOutcome::Held`** (strict scalar beat, inconclusive paired LCB) and
    **`PromoteOutcome::Unseeded`** (ledger has a promoted incumbent, the store has no champion,
    and no incumbent score was given: never promote blind). Both are written to the ledger as
    `held`. `RejectedLiveGuard` again means only the live guard. **Breaking** for exhaustive
    `match`es on `PromoteOutcome`.
19. **Append-only corrections**: `append_fleet_correction[_to]` + `FleetCorrection { ..,
    corrects_experiment_seq, corrected_verdict, reason }` (item 1). Correction lines carry
    `"kind":"correction"` and no `verdict`/`experiment_seq` key, so counters, older SDKs, and
    Grafana never count them as experiments.

*Migration (every project, lineage audit):* for each false `promoted` row, call
`append_fleet_correction(&FleetCorrection::new(project, model, capability, seq,
ExperimentVerdict::Rejected, "regression vs incumbent: <metric> a -> b"))`. Then switch promote
calls to `promote_over_ledger_incumbent` (pass the incumbent re-scored on today's lockbox when
you have it), call `seed_from_ledger` on fresh stores, and add `Held` / `Unseeded` arms to any
`match` on `PromoteOutcome`.

### Shreddy's

20. **Typed `champion_meta.json` scores**: `ChampionScores { lockbox_score, live_score, metric,
    direction, paired_delta_mean }`, written by every promote path:
    - `promote_if_better` writes the lockbox `trimmed_mean_top_k`.
    - The strict and ledger paths write the candidate's lockbox score with the experiment's
      `metric_desc` and direction.
    - The LCB paths store the paired delta mean in `paired_delta_mean`, not as a score (before
      v0.9.6 it was written into `score`).
    - `ChampionStore::record_live_score(x)` sets `live_score` (+ timestamp) without touching the
      lockbox score or generation; it never triggers a hot-reload.
    - `ChampionStore::read_meta() -> ChampionMeta` parses the file;
      `ChampionMeta::comparable_lockbox_score(metric, direction)` returns a score only for the
      same metric and direction.
    - A pre-v0.9.6 untyped `score` is exposed as `legacy_score` and never as a lockbox score.
    - `install_verified_champion_scored(bytes, &ChampionScores, remote_gen)`; the legacy
      `install_verified_champion`'s `score` argument is the lockbox score.
    - For old readers, `score` is still written, but only from `lockbox_score`.

    *Migration:* Shreddy's (and anyone writing a rolling live metric to the champion) calls
    `record_live_score` instead of passing the live score into a promote/install call; gates
    that read the incumbent from the meta file use `comparable_lockbox_score` and re-score the
    incumbent when it returns `None`.

### ASG

21. **Ties and NaN never promote** with the default `min_improvement_delta = 0.0`:
    `promote_if_better` and the AutoLoop eval-only verdict require `candidate >
    incumbent + delta` (strict, via `partial_cmp`), matching items 1 and 17. A `NaN` candidate is
    rejected (by the lockbox gate or the strict beat), and so is a comparison against a `NaN`
    incumbent. Tests reproduce ASG `unified_brain` gens 1/3/4 (11.59377 vs 11.59377 → rejected),
    the NaN cases, and a strict beat (11.6 → promoted). **Behavior change.**

    *Migration:* none; tie-promotions stop. ASG can append `FleetCorrection`s for the gens
    1/3/4 tie rows during the lineage audit.

### Fleet direction (Harrison, relayed via ASG): one named model per project

New modules `watt_rl_sdk::fleet` and `watt_rl_sdk::decision`; ASG adopts first.

- **One model per project:** `ProjectModel { id: ModelId, capabilities: Vec<CapabilitySpec>,
  rule: PromotionRule }`. Each capability is a head with `metric`, `direction`, `status`
  (`LiveStatus::{Live, Shadow, LoggedOnly}`), a fixed Elo `anchor`, and an optional `ceiling`.
  The generation counter and Elo belong to `(project, model name)`, so architecture changes
  (MinGRU → DeltaNet) continue the same lineage.
- **Named models:** `ModelId { project, name }`, displayed as `"<Name> Gen N"`
  (`ModelId::display`). The architecture is metadata only:
  - Ledger rows use `model = name` and `arch` as a field.
  - `ChampionMeta` gains `project`, `model_name` and `arch`.
  - `ChampionManifest` gains `model_name`, `arch`, and typed `loops`, which replaces `loops=2`
    in `notes`.
- **Generation promotion:** `ChampionStore::promote_generation(&cfg, &GenerationCandidate)`.
  - Per capability, the bar is the better of the incumbent (re-scored on today's lockbox, or the
    ledger's score) and the **live decision path** score on the same lockbox. Ties and NaN lose.
  - `PromotionRule::{NoRegressionAndOneStrictBeat (default), Primary(cap), AllStrict}`. An
    inconclusive paired LCB on a passing generation gives `Held`.
  - A `Live` capability without a live baseline is an `InvalidInput` error.
  - It writes one ledger row per capability, all sharing one `experiment_seq` and generation,
    each carrying `live_baseline` and `live_status` (new `ExperimentRecord` fields).
- **Project Elo + scorecard:**
  - Every promotion appends a `ProjectEloRecord` (`"kind":"project_elo"`, skipped by counters):
    the mean per-capability Elo against fixed anchors, so it is comparable across architectures.
  - `project_elo_history_from(dir, project, model)` gives Grafana's one line per project.
  - `project_scorecard_from(dir, &ProjectModel) -> ProjectScorecard` is "what the current gen can
    do": per capability, the lockbox score, the live-path baseline, `beats_live_path` and the live
    status.
- **Score the live path:**
  - Implement `LiveDecisionBaseline` for whatever ships today (rule parser, old model, blend).
  - `score_capabilities(&mut PolicyTapeEvaluator, records, &[HeadBinding], Some(&mut baseline))`
    scores every head and the live path on the same rows in one pass (`EvalMetric::{RocAuc, Mae,
    Rmse, Accuracy}`), with a `leak_suspected` flag (AUC/accuracy ≥ 0.999 or error ≤ 1e-6 on
    ≥ 100 rows).
  - `CapabilityLockboxScore::to_capability_eval()` feeds `promote_generation`.
  - `PolicyTapeEvaluator::step_record_heads` yields every head per record.
- **Ledger completeness:**
  - `LiveDecisionRegistry::new(project).register_live_decision_model(decision, &model_id,
    capability)` and `.audit(lineage_dir) -> RegistryAudit` flag live models with no promoted
    ledger record.
  - In watt-client, `LedgerCompletenessCheck` plugs into `AutopilotSnapshot::collect_with_checks`.
- **Zero heuristic deciders:**
  - `Decider::{Model, RuleParser, PhraseList, HandTunedBlend, SideModel}`. Everything but `Model`
    is flagged by the audit.
  - Hard invariants are typed: the `HardInvariant` trait (or a `(name, InvariantKind, predicate)`
    tuple) and `InvariantSet::check` returning the first `InvariantVeto`.
  - `InvariantKind::{KillSwitch, Dedupe, FactJoin, Compliance, RateLimit, Validation}`, attached to
    decisions with `.guarded_by(..)` for audits.

*Migration:* pick a model name, declare a `ProjectModel` with every capability and its live
status, implement `LiveDecisionBaseline` for today's decision path, call `score_capabilities` for
the candidate (and the incumbent), then `promote_generation`. Register every live decision in a
`LiveDecisionRegistry` and add `LedgerCompletenessCheck` to the autopilot. New `ExperimentRecord`
fields (`live_baseline`, `live_status`) and `ChampionMeta`/`ChampionManifest` fields are
**breaking** for struct literals; older ledgers parse with them as `None`.

### Quant

- **Decision gates ship with the champion and fail closed:** `DecisionGates` (`.with("min_prob",
  0.50)`, `.require(name) -> Result<f64, String>`). Pass them as
  `GenerationCandidate::decision_gates` and they are stored in `champion_meta.json`
  (`ChampionMeta::gates`). They also ride in the R2 `ChampionManifest::gates`, which reaches
  serving through the watcher's `last_manifest()`. A missing or non-finite gate is an error,
  never an env default. WMD1 itself stays a fixed 56-byte footer (watt-train writes it), so the
  gates live in the typed metadata next to it. Fixes the `min_prob` 0.30 env fallback vs 0.50
  lockbox skew.

  *Migration (Quant):* read the entry gates with `meta.gates.require("min_prob")?` and
  `require("min_value")?` at startup, and refuse to arm if either is missing; delete the
  `trader.env` defaults. Correct the Gen 10 seed row (score = baseline 0.0008) with
  `append_fleet_correction(..., ExperimentVerdict::Baseline, "seed row, not a promotion")`.

### Shreddy's (audit + feedback)

- **Every install path writes the project ledger:** `ChampionStore::with_ledger(LedgerBinding {
  lineage_dir, model, capabilities, metric, direction })`. AutoLoop promotes, manual installs
  and `R2ChampionWatcher` installs then append one `promoted` row per capability. A row is
  skipped when the ledger already has that generation, so producer and consumer pods don't
  duplicate it. Paths that write their own rows (`promote_generation`, the lineage and strict
  promotes) are not doubled. `ChampionStore::backfill_ledger(run_id)` records a champion that
  was installed outside the ledger (e.g. Intraday Gen 2), and is idempotent.
- **LCB-inconclusive is `Held`, not `Rejected`:** in `promote_if_better_with_lineage`, a
  candidate with a positive paired mean delta that fails the LCB is `PromoteOutcome::Held` and
  ledger verdict `held` (Shreddy's `u8_10`, +0.00017). `promote_generation` already did this.
- **`WattTrainClient::list_jobs(project, status)`:** `GET /v1/train/jobs?project=&status=`, with
  `status` also applied client-side (`"active"` = non-terminal). Use it to find orphaned jobs.
- **Typed meta scores** (`lockbox_score` / `live_score` / `metric` / `direction`) were
  delivered in item 20. **Project probes** go through `AutopilotCheck` (items 9/14);
  `AutopilotReport.step1_monitor_required` is always true, so the project's Step-1 script
  stays.
- **docs/AGENT_BUILDS.md:** a shared `CARGO_TARGET_DIR` per repo, the sccache check, and an
  optional prebuilt RocksDB (`ROCKSDB_LIB_DIR`), with a caveat to check the version first.

*Migration (Shreddy's):* open the daily and intraday stores `with_ledger(..)` for model
"Shredder", run `backfill_ledger` once on the live Intraday Gen 2 champion, write the rolling
live score with `record_live_score`, and point the pod's AutoLoop at the project ledger.

### Clip RL (audit via Dagny)

- **Logged-propensity exploration:** `ExplorationPolicy { temperature, epsilon }`, with
  `greedy()`, `epsilon_greedy(0.15)`, `softmax(t)` and `new(t, eps)`. It gives exact
  `propensity(logits, a)`, `probs_into` and `sample(logits, rng) -> (action, propensity)` with
  0 allocations (≤ 64 actions). Log each explored decision with `TapeRecordBuilder::logits(..)`
  and the action in `actions[slot]`. No new WT02 field is needed, because the propensity is a
  pure function of the logged logits and the policy's two numbers. This replaces Clip's hash
  "15% exploration", which had no propensities.
- **Off-policy evaluation from the tape:** `off_policy_eval(&mut candidate, records,
  &OffPolicyConfig::new(behavior, target))`.
  - It joins delayed rewards by `decision_seq` and recomputes behavior propensities from the
    logged logits.
  - It steps the candidate on every decision.
  - It returns clipped IPS and SNIPS (`OffPolicyReport`, with LCBs, effective sample size,
    behavior value, and `missing_logs`).
  - A test recovers a known greedy-target value within 0.05 from 6,000 logged ε-softmax decisions.
- **`EvalMetric::Spearman`** (tie-aware) for learned rank/value heads that replace hand blends.
- Already covered: live-loop lineage via `ChampionStore::with_ledger`; end-to-end live-path
  scoring via `LiveDecisionBaseline` + `score_capabilities` + `promote_generation`.

*Migration (Clip, "Hookshot"):*
- Serve the layout, caption and packaging heads through `ExplorationPolicy::sample`, logging
  logits and action.
- Score candidates with `off_policy_eval` before promotion.
- Bind the 24h autoloop and the 6h WM stores `with_ledger` for "Hookshot".
- Register the hand blends and phrase lists as `Decider::HandTunedBlend` / `PhraseList` until
  the heads replace them.
- Model the publish invariants (compliance, A/V sync, profanity shield, members-only, dedupe)
  as an `InvariantSet`.

### Clip RL (feedback)

- **Strict beat in every promote path:**
  - `ChampionStore::try_promote_with_gate(cfg, bytes, score, incumbent_score: Option<f32>,
    direction, domain_gate)` now requires a strict beat over the re-scored incumbent before the
    domain gate runs. Ties and NaN lose, and `None` while a champion exists is an error.
    **Breaking.**
  - `promote_with_lcb_gate` (an LCB against a static baseline only: the Twetch/Clip
    false-promotion pattern) is **removed**. Use `promote_if_lcb_and_strictly_better` or
    `promote_generation`.
  - `promote_if_better`, the strict/ledger/generation paths and `promote_if_better_with_lineage`
    were already strict, or now record `held`.
- **Fleet training freeze switch:** `training_freeze_active()` is true when
  `WATT_TRAINING_FREEZE=1|true|yes|on` is set or `~/.area21/TRAINING_FREEZE` exists. While it
  is on:
  - `WattTrainClient::submit_train_job` and `WattSandboxClient::submit` refuse with an error.
  - `AutoLoopScheduler` skips submissions and re-checks every 60 s.
  - The pure form `training_freeze_from(env, home)` is for tests.
  - `set_training_freeze_override(Some(false))` lets mock-server tests run on a frozen host
    (aspen-004 currently has `~/.area21/TRAINING_FREEZE`).
  - Replaces per-project flags such as `CLIP_RL_TRAINING_FREEZE`.
- **AutoLoopRunner writes the fleet ledger:** with `ChampionStore::with_ledger(..)`, held and
  rejected cycle outcomes are mirrored to the project ledger (job_id + verdict note).
  Promotions are already written by the store install.
- **`ExperimentRecord::notes` + `with_notes`:** a free-text note, alongside `with_job_id` and
  `with_arch`. **Breaking** for struct literals.
- **`LookaheadResult::scores()`:** returns the populated scores, clamped to
  `MAX_LOOKAHEAD_CANDIDATES`. Use it instead of slicing `scores` with a count summed across
  chunks (the Clip Studio crash-loop).
- `RuntimePolicy::num_heads()` / `head_logits(i)` already exist for every variant, and
  `PolicyTapeEvaluator::step_record_heads` yields every head. Use these rather than a per-arch
  match (the DeltaNet zero-fill bug).

*Migration (Clip):*
- Pass `Some(incumbent_rescored)` and the metric direction to `try_promote_with_gate`.
- Replace `promote_with_lcb_gate`.
- Bind the 24h/6h stores `with_ledger`.
- Correct job 1796358492940007 with `append_fleet_correction(.., ExperimentVerdict::Rejected,
  "invalid: eval zero-fill + loops ignored")`, or with a `with_notes` record.
- Delete `CLIP_RL_TRAINING_FREEZE` in favour of `WATT_TRAINING_FREEZE`.

### Frontier primitives (Harrison: "fast CPU inference and GPU training", "don't go too crazy")

New module `watt_rl_sdk::frontier` and math helpers. All are 0-allocation on the hot path
(asserted with `watt-alloc-count`).
- **Symlog / TwoHot critics:** `symlog`, `symexp`, `TwoHot { num_bins }` (`DEFAULT` = 41 bins,
  matching `watt-train --symlog-critic`), with `encode(value, out)` and `decode_logits(logits)`.
  DeltaNet's distributional critic now uses `TwoHot`, so there is one implementation.
- **`EntityStates`:** bounded per-entity serving state, with an inactivity reset (e.g. Quant's
  300 s dormancy) and LRU eviction at capacity. Replaces per-project
  `HashMap<u32, (i64, RuntimeState)>` maps.
- **`OpponentPool`:** a frozen-opponent pool for adversarial self-play. Elo (`elo_expected`,
  `record_result`), PFSP sampling (`PfspWeighting::{Hard, Even, Uniform}`), drop-weakest at
  `max_size`, and JSONL persistence.
- **`WorldModelEnv`:** a learned world model (input `[obs, one-hot action]`; heads `next_obs`,
  `reward`, optional `done`) served as an `Env`. Policies can train in imagination through
  `VecEnv` / the `ppo-cabi` cartridge macros (the Dreamer / MuZero-lite split). Resets sample
  real start observations; it truncates at `max_steps`.

Already first-class and tested before this batch: looped / adaptive test-time compute
(`ComputeBudget`, `step_adaptive`), `EnsemblePolicy` LCB, DeltaNet fast-weight memory and its
MoE / middle-loop / Conv1D / PLE / multimodal loaders, cartridges with multiple constructors and
truncation, per-entity eval state (`PolicyTapeEvaluator`), packed `.wt02.zst`, and the
zero-allocation CPU hot path.

**Not added, measured:** an 8-row register-blocked GEMV for DeltaNet (16 FMA chains,
bit-identical). On the real Area21 OS checkpoint it measured 47–51 µs/rec after vs 48–55 µs/rec
before, which is noise, so it was reverted. Further CPU gains need explicit NEON intrinsics,
which `#![forbid(unsafe_code)]` rules out. **Not added, by design:** gradient-based test-time
adaptation. DeltaNet's delta-rule fast weights already adapt at test time; gradient TTA belongs
in watt-train (GPU), not the CPU SDK.

### Leakage guard (Area21 OS head-0 AUC 1.0000: `immediate_success = 1 - obs[28] is_error_flag`)

New module `watt_rl_sdk::leakage`; it fails loudly in builds and evals.
- (a) `scan_target_leakage` / `scan_tape_leakage(records, obs_dim, &[HeadBinding], cfg)` /
  `scan_tape_targets(records, obs_dim, &[(cap, TargetRef)], cfg)` flag a target that is an
  (anti-)correlate of one same-row feature (`|pearson| >= 0.999`) or that one feature separates
  as a decision stump (ROC-AUC `>= 0.99`, binary targets).
  `Wt02BuildOptions::with_leakage_guard(obs_dim, targets, cfg)` makes `build_with_options`
  return `Err` on any finding. A test reproduces the agentd case exactly (feature 28,
  corr = -1).
- (b) `check_lockbox_scores` flags AUC / accuracy / Spearman `>= 0.995` or MAE / RMSE
  `<= 1e-6` (`LeakageConfig` defaults). `score_capabilities` sets `leak_suspected` with the same
  thresholds, and `promote_generation` refuses any flagged `CapabilityEval` (`InvalidData`)
  unless it is explicitly allowed with `.with_leak_allowed()`. Audited exceptions go in
  `LeakageConfig::allowing(cap)`.
- (c) `FeatureCodec::SLOT_TIMING: &[FieldTiming::{DecisionTime, OutcomeTime}]` (and
  `SLOT_NAMES`) are optional associated consts. `validate_codec_timing::<C, Ctx>()` rejects
  any outcome-time slot used as an input.

### OpsCapability is the capability (one registry, one id space)

- `OpsCapability` gains `head()`, `metric()`, `direction()`, `anchor()`, `ceiling()` and
  `decided_by()`, all defaulted, so existing impls compile.
- `CapabilityRegistry::project_model(ModelId, &state)` derives the `ProjectModel` from every
  model-backed capability (`CapabilitySpec` is only the derived value now).
  `live_decision_registry(&model, &state)` derives the audit registry: armed head = model
  decider, anything else = its `decided_by` as a heuristic decider. Ledger rows are keyed by
  `OpsCapability::id()` under the named model and shared generation.
- `CapabilityRegistry::write_snapshot(path, &SnapshotHeader { project_display, model,
  generation }, &state, telemetry_fn, scores_fn)` and `write_snapshot_from_ledger(..)` emit
  exactly `~/.area21/capabilities/SCHEMA.md`, with every capability seeded, including
  `decided_by` and `live_path_baseline`. Projects can delete their hand-written writers.

### Clip (2)

- AutoLoopRunner's local lineage and the fleet ledger now share one verdict mapping:
  - did-not-beat and lockbox-gate failures → `rejected`;
  - live guard, inconclusive LCB and unseeded → `held`.
  - Previously every non-promotion was `held`.
- `promote_if_better` strict / NaN: already fixed in this WIP (ties and NaN never promote).

### Train job schema: shared `watt-train-schema` crate (Harrison's decision #1)

New workspace crate `crates/watt-train-schema` (0 external deps, optional `serde`). It is the
one definition of the `POST /v1/train/jobs` body for the SDK, Mission Control and
`watt-train`. One field table per mode (`field_table!` in `field.rs`) generates the JSON
writer, a strict parser, the `watt-train` CLI args, the reverse CLI parser and validation.
Adding a struct field without a table row does not compile.

- `TrainJobSpec::from_json` / `Wt02TrainConfig::from_json` (etc.): strict parse. Unknown keys
  at any level are errors (`SchemaError { context, field, message }`). Mission Control's
  aliases (`vertical_id`, `act_dims`, `continuous_heads`) and value shapes (CSV strings or
  arrays, `continuous_head` bool/string/array) are accepted. Absent keys stay unset.
- `TrainJobSpec::to_cli_args()`: the exact `watt-train` argv Mission Control builds today
  (`datasets_dir` → `--datasets`, derived from `r2://<project>/manifest.json` when unset;
  `lib_pubkey` → `--pubkey`; `init_adapter_url` → `--init-adapter`; zero means off for
  `huber_delta`, `kl_coef`, `moe_*`, `attn_*`, `recency_decay`, `ssl_weight`, ...; default
  `--out`; `extra_args` last). Every value passes `safe_train_arg` (same rule as MC).
- `TrainJobSpec::validate()`: mode/config match, required fields, ranges (`loops` 1..=4,
  non-negative finite weights, wt02 `arch` ∈ {mingru, deltanet}, `deltanet_heads` ≥ 1), safe
  args, and **refuses fields `watt-train` does not implement yet** (`moe_shared_expert`,
  `loop_start`, `loop_end`, `short_conv_k`, `ple_vocab`, `ple_dim`, `mm_patch_dim`) instead
  of MC dropping them silently. `WattTrainClient::submit_train_job` now calls it before
  POSTing. **Behavior change.**
- New wt02 fields MC and `watt-train` already support: `seq_len`, `stateful`,
  `recency_decay`, `quantiles`, `ssl_weight`. New `TrainGpuPreference::os`.
- **Breaking:** `Wt02TrainConfig::{stream, hidden, layers, epochs, lr, batch_size, loops, out}`
  are now `Option` (`None` = `watt-train` default). `Default` keeps the SDK's previous values
  (`Some(64)`, `Some(3e-4)`, ...) so existing jobs send the same numbers; `empty()` gives an
  all-unset config. `stream: None` means every stream (`WT02_ALL_STREAMS` still works in
  `wt02_default`). Migration: wrap assignments in `Some(..)`.
- **Breaking:** JSON omits unset optional fields instead of writing `null` (`"stream":null`,
  `"continuous_head":false`, `"wt02":null`, ...). Mission Control treats both the same.
- **Breaking:** `TrainJobSpec::from_retrain_config` → free function
  `watt_rl_sdk::train_job_from_retrain_config` (the schema crate cannot depend on
  `AutoRetrainConfig`). It now parses `train_cmd` through the shared table.
- **Fix:** `AutoRetrainConfig::wt02_default`'s `--datasets ${WATT_DATASETS_DIR:-/datasets}/<vid>`
  was copied into `datasets_dir`, which MC's `safe_train_arg` rejects (`$`), so the autoloop
  runner's fallback job could never run. Shell placeholders now keep `/datasets/<vid>`.
- **Breaking:** `TrainJobSpec::gpu` is `Option<TrainGpuPreference>` (Harrison). `None` = no GPU
  requirement: no `gpu` key, no `--device`. `Some` adds `--device cuda|metal|vulkan|gpu` after
  `extra_args` unless one is given (Mission Control's rule). The SDK builders still set
  `Some(default)`. New `TrainGpuPreference::device()` and `TrainJobSpec::artifacts()`.
- Still open: SDK and CLI defaults disagree (hidden 64/128, lr 3e-4/3e-3, batch 256/64). The
  SDK keeps sending its values; switching `Default` to `empty()` is Harrison's call.
- Phase 2 (separate watt branch for review): Mission Control parses requests with this crate
  and builds argv with `to_cli_args`; `watt-train` flags come from the same table.

### Ledger v2: lockbox versions, auto re-baseline, chain-linked Elo (Harrison via Dagny)

New module `watt_rl_sdk::elo`. Projects do not track any of this themselves.

- **Lockbox identity.** `score_capabilities` hashes the lockbox records it scored (FNV-1a,
  length-prefixed, plus `capability|head|metric` as the split definition) into
  `CapabilityLockboxScore::lockbox_hash`; `to_capability_eval` carries it as
  `CapabilityEval::lockbox_hash`. `promote_generation` writes
  `"lockbox":"<project>/<capability>@<hash8>"` on every row. Helpers: `lockbox_hash_records`,
  `lockbox_hash_shards` (sealed shard files, streamed), `lockbox_version_id`, `LockboxHasher`.
- **Auto re-baseline.** When a capability is evaluated on a lockbox other than the
  incumbent's last recorded one, `promote_generation` appends a `"kind":"rebaseline"` row
  (`RebaselineRecord`: old/new lockbox, incumbent generation, old and re-scored score) before
  the experiment rows. No generation bump, no Elo change. A lockbox change without a re-scored
  `CapabilityEval::incumbent` is refused (`InvalidInput`). Other eval paths can call
  `record_rebaseline_if_changed`.
- **Chain-linked Elo.** `project_elo_history(_from)(project, model) -> EloHistory` replays the
  append-only ledger: a capability's new Elo = the incumbent's chained Elo + `Elo(candidate) -
  Elo(incumbent)` on the same lockbox (both against the candidate row's anchor). Project Elo =
  mean of capability chains. A capability promoted for the first time after the project has a
  line enters at the current project level. Demoted rows (`FleetCorrection`) are skipped. Past
  points never change except through an explicit backfill.
- **Reader for Grafana.** `EloHistory { points, annotations, chains }`: one `EloPoint` per
  generation (`display_name`, `arch`, `elo`, per-capability chained Elo) and annotations
  `LockboxUpgraded { linked }`, `CapabilityAdded { entry_elo }`, `ArchChanged`.
  `EloHistory::to_json()`; new binary `watt-elo-history <project> <model>` prints it.
- **Backfill.** `backfill_rebaseline` (and `watt-elo-history backfill ...`) seeds a historical
  lockbox change as a re-baseline that applies just before the first promoted row on the new
  lockbox (`applies_before_seq`), idempotently. Applied to `asg-glass.jsonl`: gen 6 re-scored
  0.649 → 0.6363 on v5c, so Squeegee gen 7 (0.6459) chains to 1140.6 (from 1132.9) instead of
  a fake dip to 1130.3.
- **Breaking:** `lineage::project_elo_history_from` (returned `Vec<ProjectEloRecord>`) is
  replaced by `elo::project_elo_history_from` returning `EloHistory`;
  `ProjectScorecard::elo_history` is an `EloHistory`. `GenerationDecision::project_elo` and the
  `ProjectEloRecord` row are now the chained value. `ExperimentRecord` gains `lockbox`;
  `CapabilityLockboxScore` gains `lockbox_hash`.
- Not backfilled (no re-scored incumbent known): ASG gen 1 → 2 (0.4828 → 0.4376,
  `12m_jobber`), Twetch `nft_true_value` and `treasure_box_operator` drops (Twetch snoozed).

### Promotion rule (Harrison's decision)

`PromotionRule` is removed. A `ProjectModel` now has one `primary` capability: the first
capability by default, `ProjectModel::with_primary(id)` to choose, or `OpsCapability::is_primary()`
when it is derived from the registry. `promote_generation` promotes only when the **primary
strictly beats its bar** (the better of the re-scored incumbent and the live decision path) **and
no other capability regresses** against its own bar. An unknown primary is an `InvalidInput`
error. **Breaking.**

### Architecture-guide gaps (docs/GUIDE_GAP_LIST.md)

- `RuntimePolicy::warmup(&mut state, recent)`: fast-weight / recurrent test-time adaptation by
  replay, for DeltaNet, MinGRU and multi-head; 0 allocations. Warmup was MinGRU-only.
- `SurpriseGate`: the System 1 → System 2 wake decision from an `EnsembleValueSummary` (std or
  LCB trigger, wake budget per window).
- `WorldModelEnsembleEnv`: K frozen world models as one `Env`, with reward = ensemble LCB,
  consensus next obs, and majority `done`. 0 allocations per step.
- `plan_rollouts`: rollout/beam search over candidate action sequences, scored by summed
  ensemble-LCB return.
- `VqCodebook` (k-means++ fit, `nearest`, `snap`) and `WorldModelEnv::with_codebook`: a
  discrete-latent world model whose imagined observations stay on codes.
- `WorldModelEnv::reset_to(obs)` for planning.
- The guide is tracked in `docs/`; the gap list with watt-train end-to-end training status per
  structure is `docs/GUIDE_GAP_LIST.md`.
