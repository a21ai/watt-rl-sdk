# Watt training control plane: wire contract v1 (event-driven)

Watt (Mission Control) does three jobs: training compute, the ledger and registry store, and
the observability APIs and metrics. Grafana reads only Watt APIs, and VictoriaMetrics scrapes
Watt's `/metrics`.

- **Projects serve no observability or ML endpoints.** Everything they used to expose goes
  through the SDK to Watt, and Watt serves it. Projects serve only their product.
- **Evals stay with the projects.** Each project runs its own lockbox evals with the SDK
  tooling: lockbox build, seal and versioning, the evaluator, the live-path baseline, the leak
  guard and `promote_generation`. The SDK reports every eval result, rebaseline and promotion
  to Watt's ledger. Watt does not run evals.

The contract is the `control` module of the shared `watt-train-schema` crate
(`watt_rl_sdk::wire`). Mission Control imports it. It does not mirror it.

- Every message is strict. Unknown keys are errors, required keys must be present, and enums
  are closed.
- Every message carries `"schema": 1`.
- **Event-driven only, with no heartbeat.** A message is posted when something happens: a run
  starts or ends, an eval or rebaseline completes, a promotion is decided, production loads a
  champion, or a write flag flips. Nothing is posted on a timer.
- Rules are implemented once, as pure functions in the same crate. Mission Control stores rows
  and calls them.

## R2 is the source of truth

- **Artifacts:** every model artifact (candidate and champion), sealed lockbox and eval output
  is uploaded content-addressed to R2 at `blobs/sha256/<sha256>` (`control::blob_key`). Events
  reference them only as `ArtifactRef { key, sha256, bytes, kind }`. `validate()` rejects
  keys that look like local paths or URLs, and non-hex SHA-256s.
- **Lockboxes:**
  - A lockbox is sealed once, under its version id: `lockboxes/<project>/<capability>@<hash8>/manifest.json`
    (`control::lockbox_manifest_key`). The manifest is a `LockboxManifest` listing the
    content-addressed shards.
  - watt-client `ContentStore::seal_lockbox(project, capability, shards, split_def)` uploads
    it. Re-sealing identical content is a no-op; different content under the same version id
    is an error.
  - `ContentStore::fetch_lockbox(version_id, dir)` pulls it back by version id, verifies every
    shard's SHA-256 and re-derives the version id from the bytes. Any eval is reproducible from
    R2.
- **Event log:** Watt persists the event log append-only to R2, with its DB as a rebuildable
  index. The local `~/.area21/lineage` JSONL is only an offline spool:
  - watt-client `WattControlClient::flush_ledger` sends it to `/v1/rl/ledger` (idempotent on
    `row_id`, resumable).
  - Events that cannot be delivered are spooled and replayed by `flush_spool`.

### Local storage rule

RocksDB (watt-store) holds only small key/values. Everything large lives only in R2 and is
never duplicated. Locally there are exactly two things:
- **A bounded download cache keyed by sha256** (watt-client `DatasetCache`, used by
  `ContentStore::get_cached` and `fetch_lockbox`). It is evicted freely and always
  re-fetchable. `fetch_lockbox` returns cache paths and makes no other copy.
  `seal_lockbox(.., remove_local: true)` deletes the local shards once R2 confirms them.
- **The small offline spool of unsent events and rows.** It is deleted once Watt acks:
  `flush_spool` empties `events.jsonl`, and `flush_ledger` prunes acknowledged rows from the
  lineage JSONL and writes `<slug>.pruned`. From then on `promote_generation` decides from
  `GenerationCandidate::ledger_rows` (`WattControlClient::fetch_ledger`, merged with unacked
  local rows) and refuses to decide from a pruned local file. It no longer writes a local
  `project_elo` cache.

Events carry R2 keys plus sha256 (`ArtifactRef`), never inline blobs.

## Messages

| Type | Posted when | Endpoint |
|---|---|---|
| `CapabilityManifest` | the registry changes; also attached as `manifest` to every `RunEvent`, `EvalReport` and `PromotionEvent`, and as `capability_manifest` on every train job (built automatically by `CapabilityRegistry::manifest` from the `OpsCapability` impls) | `POST /v1/rl/manifest` |
| `RunEvent` | a run starts, finishes, fails or is canceled (train job, sweep trial, local eval run). Carries the job (`job_id`, `mode`), the `config` (canonical `TrainJobSpec` JSON for train runs) and the result (`artifacts`, `artifact_sha256`, `result` metrics) | `POST /v1/rl/runs` |
| `EvalReport` | a project's lockbox eval or rebaseline completes. Carries its ledger rows plus `observed`, the live observations since the last report | `POST /v1/rl/evals` |
| `PromotionEvent` | `promote_generation` decides: the champion (`generation`, `champion_sha256`, `arch`), per-capability bars and scores, the chained Elo per capability (`capability_elos`) and for the project (`project_elo`) | `POST /v1/rl/promotions` |
| `ChampionInstalled` | the champion watcher sees production actually load a gen/sha (optional `observed`) | `POST /v1/rl/champions` |
| `CapabilityModeChanged` | a capability is armed or disarmed, or flips shadow↔live (`from_mode`/`to_mode`, `from_live_status`/`to_live_status`; from `CapabilityRegistry::mode_changes(before, after)`) | `POST /v1/rl/capability-modes` |
| `ProposalEvent` | a capability proposes an action (proposal_id = dedupe key; payload ≤16 KiB) | `POST /v1/rl/proposals` |
| `ProposalOutcomeEvent` | a proposal is labeled or its reward joins | `POST /v1/rl/proposal-outcomes` |
| `DatasetEvent` | the SDK Dataset builder sealed a dataset version and its lockbox | `POST /v1/rl/datasets` |
| `LedgerRow` | corrections and backfill (one row or an array; idempotent on `row_id`) | `POST /v1/rl/ledger` |

`LiveObservation` is the `/rl/mind` payload. It contains:
- `capabilities`: per-capability outcome stats (`outcome_pulses`);
- `runtime`;
- `model_card`;
- `recent_decisions`;
- `metrics`;
- `checks`.

The SDK fills it with `attach_live_mind(&mut obs, &LiveMindSnapshot)` and watt-client's
`AutopilotReport::health_checks()`. It rides on the next `EvalReport` or `ChampionInstalled`.

### What replaces the project endpoints

| Project endpoint today | Now carried by |
|---|---|
| `/rl/mind` champion gen/sha | `ChampionInstalled` (what prod actually loaded), plus `observed.runtime.champion_generation` |
| `/rl/mind` telemetry (schema hash, steps, entities, reloads, val score) | `observed.runtime` (`RuntimeReport`) on the next eval report or champion install |
| `/rl/mind` drift (`last_drift`) and drift alarms | `observed.runtime.drift` (`DriftPulse`), plus check `feature_drift` |
| `/rl/mind` reward join | `observed.runtime.reward_join` |
| `/rl/mind` model card | `observed.model_card` (also on `ChampionInstalled`) |
| `/rl/mind` recent traces | `observed.recent_decisions` (newest 64) |
| `/capabilities`, `/api/v1/capabilities`, `~/.area21/capabilities/*.json` | manifest, plus `CapabilityModeChanged`, plus `observed.capabilities` (outcome stats) |
| `/scorecard`, metric cards, forecasts for monitoring | `observed.metrics` (`RuntimeMetric`), plus the ledger (lockbox score, live baseline, Elo) via `ProjectView` |
| Autopilot JSON, process and endpoint probes | `observed.checks` (`HealthCheck`: ok, warn, fail, skip) |
| Lineage | ledger rows (from `EvalReport.rows` and `/v1/rl/ledger`) |

Observation lists are bounded: 64 decisions, 256 metrics, 128 checks. `validate()` enforces the
bounds.

**Dashboard naming (enforced):** every `RuntimeMetric.key` and `HealthCheck.name` is
`<scope>.<name>[.<more>]`: lowercase letters, digits and `_`, at least two segments, ≤96 chars
(`control::is_dashboard_key`). The scope is the capability id for capability metrics, otherwise
the subsystem. Examples: `measure_alert.would_alert`, `measure_alert.latency_p95_ms`,
`unified_4head.loops`, `llm.health`, `runtime.feature_drift`. The SDK's `dashboard_key()`
normalizes legacy keys.

**Per-entity eval rows** (e.g. per-thread alert evals) are not inlined in events. They are JSONL
of `EvalSample` rows in R2, referenced from `EvalReport.outputs` with kind `eval_output`.

### Eval results

Every eval a project runs is an `EvalReport`:
- `kind: lockbox`: one `experiment` row per capability scored. The verdict is `evaluated` for
  an eval-only run, or `held`, `rejected` or `promoted` when a promotion was decided; the
  project then also posts the `PromotionEvent`.
- `kind: rebaseline`: the `rebaseline` row, when the lockbox version changes.

Each experiment row can carry eval detail:
- what was scored: `metric`, `rows`, `lockbox`;
- the comparison: `live_baseline` and `live_baseline_name`, `incumbent_score` (the incumbent
  re-scored on the same lockbox), and `lcb`;
- `leak_suspected`.

Mission Control appends `EvalReport.rows` to the ledger, idempotent on `row_id`.
`EvalReport.validate()` rejects rows for another project or model, and corrections; those go to
`/v1/rl/ledger`.

### Ingest rules

- Parse with `X::from_json` for `CapabilityManifest`, `RunEvent`, `EvalReport`,
  `PromotionEvent`, `ChampionInstalled` and `CapabilityModeChanged`, or with
  `control::parse_ledger_rows` for `/v1/rl/ledger`.
- Then call `validate()`. `parse_ledger_rows` already validates each row.
- A parse or validate error is a 400 carrying the `SchemaError` text.
- `row_id`: if the client omits it, fill it with `LedgerRow::compute_row_id()`. A repeated
  `row_id` is a no-op success, so spooled replays are safe.
- Store every event append-only per `(project, model)`. Ledger rows, including those from
  `EvalReport.rows`, are append-only in arrival order per project.

## Reads

| Endpoint | Body | Built with |
|---|---|---|
| `GET /v1/projects` | `[ProjectView]` | `control::project_view(project, model, &ProjectInputs { manifest, last_eval, champion, mode_changes, rows })` |
| `GET /v1/projects/{p}` | `ProjectView` | the same |
| `GET /v1/projects/{p}/elo?model=` | `EloHistory` | `control::elo_history(project, model, rows)`, the same chain-linked replay the SDK uses |
| `GET /v1/projects/{p}/experiments?model=&since_ms=` | `[LedgerRow]` | stored rows |
| `GET /v1/projects/{p}/live?model=` | `LiveObservation` | the newest `observed` from the last eval report or champion install (the old `/rl/mind` panels) |
| `GET /v1/projects/{p}/events?model=&kind=&since_ms=` | events as stored | runs, evals, promotions, champions, capability modes |
| `GET /v1/projects/{p}/capabilities/{id}/proposals` | proposals joined to their latest outcome | the review queue |
| `GET /v1/projects/{p}/plan?model=` | `meta::plan_to_json`: `[{job, features, score}]` | `meta::plan(incumbent job or meta::base_job(latest dataset), history, latest dataset)`; the SDK submits `job` as-is (`meta::select` picks the sweep) |
| `GET /v1/projects/{p}/datasets/latest?model=` | `DatasetEvent` (404 when none) | latest `DatasetEvent` of the model |
| `GET /metrics` | Prometheus text | `control::render_metrics(&views)` |

`render_metrics` series:
- Labels `project` and `model`, plus `capability` on the per-capability series.
- Project: `watt_rl_project_elo`, `watt_rl_champion_generation`, `watt_rl_ledger_rows_total`, `watt_rl_runs_total`,
  `watt_rl_promotions_total`, `watt_rl_serving_generation`,
  `watt_rl_champion_installed_timestamp_seconds`, `watt_rl_last_eval_timestamp_seconds`.
- Per capability: `watt_rl_capability_elo`, `watt_rl_capability_lockbox_score`,
  `watt_rl_capability_live_baseline`, `watt_rl_capability_beats_live_path`,
  `watt_rl_capability_armed`, `watt_rl_capability_arm_ready`, `watt_rl_capability_outcomes`,
  `watt_rl_capability_mean_reward`, `watt_rl_capability_reward_lcb`,
  `watt_rl_capability_last_proposed_timestamp_seconds`.
- Runtime: `watt_rl_runtime_loaded`, `watt_rl_runtime_total_steps`,
  `watt_rl_runtime_active_entities`, `watt_rl_runtime_reloads`, `watt_rl_runtime_val_score`,
  `watt_rl_drift_max_z`, `watt_rl_drift_tripped_slots`, `watt_rl_reward_join_rate`.
- `watt_rl_metric{key}`.
- `watt_rl_check_status{check}`: 0 ok, 1 warn, 2 fail, -1 skip.

## Backfill

`watt_rl_sdk::read_ledger_rows_from(dir, project)` turns `~/.area21/lineage/<project>.jsonl`
into `LedgerRow`s (experiments, rebaselines, corrections; `project_elo` cache rows are
skipped). `watt_rl_sdk::ledger_row_from_line` does the same for a single line. POST them in file
order. ASG's gen 6→7 lockbox rebaseline is already in the file.

## Rollout order

1. Contract: this crate, released in `watt-rl-sdk` v0.9.13.
2. Mission Control ledger store, read APIs and `/metrics`, backfilled from `~/.area21/lineage`.
3. SDK: posting events (manifest on submission, `RunEvent`s from watt-client, `EvalReport`s
   and `PromotionEvent`s from evals, `ChampionInstalled` from the champion watcher,
   `CapabilityModeChanged` on flips) with a local spool fallback, and the `watt-eval` CLI
   (`run`, `compare`, `promote`) for project evals.
4. Per project: delete `/rl/mind`, `/scorecard`, `/capabilities`, autopilot JSON and the other
   ML endpoints once Watt shows the same data.

Projects go ASG first, then Shreddy's, Quant and Clip.
