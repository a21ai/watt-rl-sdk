# Watt training control plane: wire contract v1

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
- Rules are implemented once, as pure functions in the same crate. Mission Control stores rows
  and calls them.

## Messages

| Type | Sender | Endpoint |
|---|---|---|
| `CapabilityManifest` | SDK (`CapabilityRegistry::manifest`) | `POST /v1/rl/manifest`; also inline on every train job as `capability_manifest` |
| `CapabilityHeartbeat` | SDK runtime (`heartbeat_from_views` + `attach_live_mind`, plus watt-client `AutopilotReport::health_checks`) | `POST /v1/rl/heartbeat` |
| `LedgerRow` (`experiment` / `rebaseline` / `correction`) | SDK ledger writers and project evals | `POST /v1/rl/ledger`, with one row or an array; idempotent on `row_id` |
| `PromotionEvent` | `promote_generation` | `POST /v1/rl/promotions` |

### What replaces the project endpoints

| Project endpoint today | Now carried by |
|---|---|
| `/rl/mind` telemetry (champion gen, schema hash, steps, entities, reloads, val score) | heartbeat `runtime` (`RuntimeReport`), plus `champion_generation` and `champion_sha256` |
| `/rl/mind` drift (`last_drift`) and drift alarms | `runtime.drift` (`DriftPulse`), plus check `feature_drift` |
| `/rl/mind` reward join | `runtime.reward_join` |
| `/rl/mind` model card | heartbeat `model_card` |
| `/rl/mind` recent traces | heartbeat `recent_decisions` (newest 64) |
| `/capabilities`, `/api/v1/capabilities`, `~/.area21/capabilities/*.json` | manifest, plus heartbeat `capabilities` |
| `/scorecard`, metric cards, forecasts for monitoring | heartbeat `metrics` (`RuntimeMetric`), plus the ledger (lockbox score, live baseline, Elo) via `ProjectView` |
| Autopilot JSON, process and endpoint probes | heartbeat `checks` (`HealthCheck`: ok, warn, fail, skip) |
| Lineage | ledger rows |

Heartbeat lists are bounded: 64 decisions, 256 metrics, 128 checks. `validate()` enforces the
bounds.

### Eval results

Every eval a project runs is a ledger `experiment` row:
- `verdict: evaluated` for an eval-only run.
- `held`, `rejected` or `promoted` when a promotion was decided. The project also posts the
  `PromotionEvent`.

Each row can carry eval detail:
- what was scored: `metric`, `rows`, `lockbox`;
- the comparison: `live_baseline` and `live_baseline_name`, `incumbent_score` (the incumbent
  re-scored on the same lockbox), and `lcb`;
- `leak_suspected`.

When the lockbox version changes, a `rebaseline` row comes first.

### Ingest rules

- Parse with `CapabilityManifest::from_json`, `CapabilityHeartbeat::from_json`,
  `PromotionEvent::from_json`, or `control::parse_ledger_rows` for the ledger.
- Then call `validate()`. `parse_ledger_rows` already validates each row.
- A parse or validate error is a 400 carrying the `SchemaError` text.
- `row_id`: if the client omits it, fill it with `LedgerRow::compute_row_id()`. A repeated
  `row_id` is a no-op success, so spooled replays are safe.
- Store manifests and heartbeats as "latest per `(project, model)`". Ledger rows are
  append-only, in arrival order per project.

## Reads

| Endpoint | Body | Built with |
|---|---|---|
| `GET /v1/projects` | `[ProjectView]` | `control::project_view(project, model, latest_manifest, latest_heartbeat, rows)` |
| `GET /v1/projects/{p}` | `ProjectView` | the same |
| `GET /v1/projects/{p}/elo?model=` | `EloHistory` | `control::elo_history(project, model, rows)`, the same chain-linked replay the SDK uses |
| `GET /v1/projects/{p}/experiments?model=&since_ms=` | `[LedgerRow]` | stored rows |
| `GET /v1/projects/{p}/runtime?model=` | `CapabilityHeartbeat` | the latest heartbeat as stored: model card, recent decisions, checks |
| `GET /metrics` | Prometheus text | `control::render_metrics(&views)` |

`render_metrics` series:
- Labels `project` and `model`, plus `capability` on the per-capability series.
- Project: `watt_rl_project_elo`, `watt_rl_champion_generation`, `watt_rl_experiments_total`,
  `watt_rl_promotions_total`, `watt_rl_heartbeat_timestamp_seconds`.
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

1. Contract: this crate, released in `watt-rl-sdk` v0.9.8.
2. Mission Control ledger store, read APIs and `/metrics`, backfilled from `~/.area21/lineage`.
3. SDK: auto-manifest on every submission, the runtime heartbeat, ledger writes to Watt with a
   local spool fallback, and the `watt-eval` CLI (`run`, `compare`, `promote`) for project
   evals.
4. Per project: delete `/rl/mind`, `/scorecard`, `/capabilities`, autopilot JSON and the other
   ML endpoints once Watt shows the same data.

Projects go ASG first, then Shreddy's, Quant and Clip.
