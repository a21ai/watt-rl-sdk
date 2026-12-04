# Watt training control plane: wire contract v1

Watt (Mission Control) is the training and research control plane. Grafana reads only Watt
APIs; VictoriaMetrics scrapes Watt's `/metrics`. Projects write no reporting code: the SDK and
watt-client send everything.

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
| `CapabilityHeartbeat` | SDK runtime (`heartbeat_from_views`) | `POST /v1/rl/heartbeat` |
| `LedgerRow` (`experiment` / `rebaseline` / `correction`) | SDK ledger writers | `POST /v1/rl/ledger`, with one row or an array; idempotent on `row_id` |
| `PromotionEvent` | `promote_generation` | `POST /v1/rl/promotions` |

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

## Backfill

`watt_rl_sdk::read_ledger_rows_from(dir, project)` turns `~/.area21/lineage/<project>.jsonl`
into `LedgerRow`s (experiments, rebaselines, corrections; `project_elo` cache rows are
skipped). `watt_rl_sdk::ledger_row_from_line` does the same for a single line. POST them in file
order. ASG's gen 6→7 lockbox rebaseline is already in the file.

## Rollout order

1. Contract (this crate, released in `watt-rl-sdk` v0.9.7).
2. Mission Control ledger store, read APIs and `/metrics`, backfilled from `~/.area21/lineage`.
3. SDK auto-manifest on every submission, and the runtime heartbeat.
4. Eval and promote as Watt job stages.

Projects go ASG first, then Shreddy's, Quant and Clip.
