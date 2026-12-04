# Area21 RL Autopilot & Fleet Experiment Ledger

## Mandatory Lockbox Experiment Reporting (`v0.9.3+`)
- **Every vertical lockbox evaluation (`promoted`, `held`, or `rejected`) MUST record an [`ExperimentRecord`] via `watt_rl_sdk::append_fleet_experiment(&record)`** (which atomically appends to `~/.area21/lineage/<slug>.jsonl`, overridable via `AREA21_LINEAGE_DIR`).
- **Uniform generation semantics:** `generation` increments **ONLY** when `verdict == "promoted"` (held/rejected runs record the `incumbent_generation` they tried to beat); `experiment_seq` auto-increments on **EVERY** recorded experiment per `(project, model)`.
- **Standardized Intelligence Elo:** Always compute `intelligence_elo` via `watt_rl_sdk::compute_intelligence_elo(score, baseline, ceiling, direction)` (`1000.0` = baseline, `+200.0` per halving of remaining error to `ceiling` or doubling of unbounded ratio).
- **Zero manual backfills:** `dagny_watchdog.py` and the Area21 RL Command Center Grafana dashboard ingest `~/.area21/lineage/*.jsonl` automatically so every green/amber/red experiment dot appears live.
