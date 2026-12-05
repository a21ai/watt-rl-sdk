# `watt-rl` coverage audit

Operating model: every research agent runs the one shared `watt-rl` binary
(`crates/watt-client/src/bin/watt-rl.rs`) with no setup, and never writes code to do research.
The only code in a project is the event derive and `project()` (`watt` facade,
docs/QUICKSTART.md sections 1 to 3); a cartridge's only code is its env dynamics.

This table lists each research action with the exact command and one of three marks:

- **CLI**: `watt-rl` does it, or the project binary that `init` generated does (`cargo run`).
- **code (by design)**: the change is to the project surface, the event derive or `project()`.
  It is meant to be code, then `cargo run` syncs it.
- **needs code**: today a researcher would have to write Rust for this. Each one is a missing
  CLI feature; they are ranked at the end.

Audited against `watt-rl --help` at this commit, the `watt` facade (`crates/watt/src/lib.rs`)
and `watt_client::Project`. Local commands read `--tape <dir>` (the `.wt02` shards) and
`--spec <spec.json>`, which `cargo run -- --local <events.json> tape` writes. Every command
takes `--json`.

## Data

| Action | Command | Mark |
|---|---|---|
| Inspect: volume, entities, days, gaps, duplicates, per-kind counts, schema hash | `watt-rl data --tape tape --spec tape/spec.json` | CLI |
| Label and number-field outliers before training: per numeric label (relabel's) and number field n, min/p1/p50/p99/max, the 5 most extreme rows (entity, ts_ms, value), dominance (largest row's share of total \|value\|; act rewards: top 0.1% of rows), `extreme` when max − p99 or p1 − min > (p99 − p1)·ln n | `watt-rl data --tape tape --spec tape/spec.json` (`spread`) | CLI |
| Inspect one entity, with every head's label per event | `watt-rl timeline --tape tape --spec tape/spec.json 42` (`--list`: ids and counts) | CLI |
| Inspect decoded records and the feature slot | `watt-rl export --tape tape --spec tape/spec.json --sample 50` | CLI |
| Sample | `export --sample N` (evenly spaced records, JSON); a sampled tape: `watt-rl tape filter --tape tape --spec tape/spec.json --out small --sample 50 --seed 1` (or `--fraction 0.1`; whole entities) | CLI |
| Export the whole tape (JSONL/CSV) | `watt-rl export --tape tape --spec tape/spec.json --all --format jsonl\|csv [--out F]` (streamed shard by shard; CSV: one column per field and feature slot) | CLI |
| Clean: drop bad rows | `watt-rl tape filter ... --out clean --where 'Purchase.where(amount<1000000)'` (records matching a pattern stay) | CLI |
| Clean: clamp outliers, fix units | `watt-rl tape map ... --out m --clamp amount=0,1000 --winsorize amount=1,99 --scale Purchase.amount=0.01[,offset] --log f --symlog f` (ops in command-line order, on decoded values, re-encoded as the derive does; `Kind.field` scopes one kind) | CLI |
| Fill missing values | `watt-rl tape map ... --fill amount=0 --fill channel=Sms` | CLI |
| Rename or merge kinds | `watt-rl tape map ... --rename-kind Old=New --merge-kinds A,B=Target` (targets must be declared kinds) | CLI |
| Fill a declared field from the same event's fields | `watt-rl tape map ... --derive 'per_item=amount / max(items, 1)'` (`+ - * /`, `min`, `max`, `abs`, `log`; same event only, invariant 1) | CLI. Declaring the field is a code change (the slot layout is the spec's) |
| Dedupe | `data` counts `dupes` (same entity, kind, ts and slot, back to back); `watt-rl tape filter ... --out clean --dedupe` drops exact duplicates by the tape builder's key | CLI |
| Filter (kinds, entities, time window) | `watt-rl tape filter ... --out f [--kind A,B] [--where '<pattern>'] [--drop-entity ID,..] [--since T] [--until T]` | CLI |
| Relabel: label counts under the current spec | `watt-rl relabel --tape tape --spec tape/spec.json [--strict]` (a fleet outcome's row carries `"scope":"global"`/`"group"`) | CLI |
| Fleet-wide outcome head (global / group stream) | `.global()` / `.group()` on the outcome builder (`OutcomeDef.scope`) | code (by design: a spec field, like an act's scope) |
| Relabel under an edited outcome, locally | `watt-rl relabel --tape tape --spec tape/spec.json --outcome 'purchase_6h=<query>'` (`timeline` too); `outcome try` for one bare query | CLI |
| Add or change a field, or a kind | the `#[derive(Event)]` struct | code (by design) |

## Outcomes and rewards

| Action | Command | Mark |
|---|---|---|
| Preview an outcome edit: coverage, mean, positives, warnings, samples | `watt-rl outcome try --tape tape --spec tape/spec.json 'occurs(Purchase).within(6h).at(Visit)'` | CLI |
| Preview a reward edit, per choice | `watt-rl relabel --tape tape --spec tape/spec.json --reward 'reply=<query>'`: per-choice counts and mean reward under the edit; `timeline <entity> --reward ..` per event | CLI |
| Train on an edited outcome or reward without changing code | `watt-rl try acme --outcome 'purchase_6h=<query>' [--reward 'reply=<query>']` (operator key; jobs capped at Hold) | CLI |
| Try a different curriculum, latency budget, or an added or removed head | `watt-rl try acme --curriculum 'level=2,1,4' --latency-us 500 --add-outcome 'spend=<query>' [--quantiles 0.1,0.5,0.9] --drop-head NAME` (edits combine with `--outcome` / `--reward`; each checked as the spec build does, shown in the diff) | CLI. A different simulator (cartridge) is still a `project()` change |
| Adopt an edit (the champion trains on it) | edit `.outcome(..)` / `.act(..)` in `project()`, then `cargo run` | code (by design) |

## Cartridges (simulators)

| Action | Command | Mark |
|---|---|---|
| New cartridge crate | `watt-rl cartridge new acme-amm [--dir D] [--sdk-path P \| --sdk-rev R]` | CLI (new). It writes `Cargo.toml` (`cdylib`), `src/lib.rs` (one `CartridgeMultiEnv`, `export_cabi_env!`, unit tests) and a README |
| Write the dynamics | `src/lib.rs`: `OBS_DIM`, `ACT_SIZES`, `create`, `reset`, `step_ext` | code (by design) |
| Build | `cargo build --release` in the cartridge crate | CLI (cargo) |
| Check: symbols, observation width, NaNs, act sizes, determinism; with `--spec`, every outcome head that declares a live path has its baseline field (gate baselines; a head with no live path is noted as not gated vs live). The cartridge reads the resolved spec via `WATT_SIM_SPEC` (`watt_client::cartridge::sim_spec()`) | `watt-rl cartridge check target/release/libacme_amm.dylib [--spec tape/spec.json]` | CLI (new). A panic becomes a failing `aborted` row. Exits 1 on a fail |
| Publish a build (per target triple) so nobody builds the simulator locally | `watt-rl cartridge publish <lib> --name <library> [--version V] [--triple T] [--spec <spec.json> ...]` (the library's CI: R2 credentials, or without them a Watt API key and `POST /v1/cartridges/<library>/uploads` presigned PUTs) | CLI (new). Content-addressed blob, then `cartridges/<library>/manifest.json` last (one sha256-verified ref per `<os>-<arch>`); both read back (absolute presign-get, no project) and sha256-checked; a blob already in R2 (`exists: true`) is not re-uploaded. Each `--spec` (one per prefix) loads the host build as `cartridge check` does and records `obs_dims: {prefix: width}` for the version (optional field; measured on the host triple, assumed the same on every triple) |
| Check / simulate the spec's simulator by name (`.simulator("<library>:<prefix>")`): the published build for this host, verified and cached | `watt-rl cartridge check <project> [--model M]`, `watt-rl sim <project> [--model M]` (or `--spec spec.json` without a lib) | CLI (new). Clear errors for an unpublished library or no build for this triple. Trainers: `watt_client::cartridge::resolve(&spec, &store)` -> `(path, prefix)` |
| Simulate: reward stats per curriculum level, random policy | `watt-rl cartridge sim --spec tape/spec.json --cartridge <lib>` (= `watt-rl sim`) | CLI |
| Curriculum: declare it, or change its range | `.curriculum("level", center, lo, hi)` in `project()` | code (by design). `--param0 P` on `sim` and `check` tries one level without changing code |
| Train on the simulator | `train` (Mission Control plans `ppo-cabi` jobs from the spec) | CLI. Whether the planner emits `ppo-cabi` jobs for a spec with a simulator is decided in Mission Control, not here |

## Training and results

| Action | Command | Mark |
|---|---|---|
| Start a sweep | `watt-rl train acme [--model M]` (operator key) | CLI |
| Submit a sweep exactly once (#73) | `train` (single shot, `--loop`) and `try` send body `{"request_id":"<32 hex>"}`, a fresh id per sweep (`--loop`: kept across that sweep's retries until a reply arrives, new for the next sweep). A timeout (`WATT_TRAIN_TIMEOUT_SECS`, default 120 s), a transport error or HTTP 502/503/504/524 is retried with the same id (3 times) and Mission Control's replay is taken as the sweep's reply. "This id is being submitted" is waited out by re-POSTing the same id (1 s backoff doubling to 10 s, at most 15 min); assumed shape, for ops to confirm against Mission Control: HTTP 202, or a 409 whose body contains `request_id` or `being submitted`. Any other 409 is "a sweep is running" | CLI |
| Candidates per packed job (a sweep budget, not the spec) | one sweep: `watt-rl train acme --candidates N`; persisted per model: `watt-rl planner acme --model M --candidates N` (logged; shown on the `planner:` line of `planner` and `status`) | CLI (new; Mission Control stores it) |
| Watch a sweep live (a LaunchAgent log that reads like the Mac app) | `watt-rl train acme [--model M] --follow [--pause S (5)] [--json]` (also with `--loop`): polls `GET /v1/train/jobs/{id}` per started job and prints each new event once, prefixed by job id and name (a packed job's eval line by its candidate): the node, each stage with +seconds since submit, `[eval]` lines, the final status (error redacted); stops per job at a terminal status; `--json`: one object per event (`job`, `name`, `kind`, `text`, `t`) | CLI (new) |
| Train continuously, no one in the loop | `watt-rl train acme [--model M] --loop [--follow] [--max N] [--pause S (60)] [--sync CMD | --no-sync] [--json]`: run the project's sync first (`--sync CMD`, default `watt-meta` for watt-meta, so each sweep trains on all rows with a fresh split), submit a sweep, wait until every job has ledger rows, one summary line per sweep (verdicts, champion gen, vs live), submit the next; a running sweep (409) is waited out, other errors back off up to 15 min; Ctrl-C or `--max N` stops | CLI (new) |
| See what a sweep would run, before starting it | `watt-rl plan acme [--model M]`: rank, feature, arch, size, p_beat, expected Elo gain, GPU minutes, score, propensity (`GET /v1/projects/{p}/plan`) | CLI |
| Follow jobs, with failure reasons | `watt-rl runs acme [--model M]` | CLI |
| Compare two runs, per capability | `watt-rl compare acme <run_a> <run_b>`; it warns when the runs used different lockboxes | CLI |
| See which judged scores are too noisy to trust | `status`, `planner`, `runs` and `compare` mark a head whose lockbox has fewer than 30 of either class (number heads: 30 labels off the mode) with `low power (AUC ±x)` (95% Hanley–McNeil interval; `±≥` when the class balance is not recorded) | CLI (new) |
| Audit a job's worst lockbox disagreements | `watt-rl audit --job <id> [--outcome NAME] [--top K]`, or `--eval eval.json` | CLI |
| Project status, and Meta vs the live path | `watt-rl status acme` | CLI |
| Off-policy support of an act head (is its SNIPS score trustworthy?) | `watt-rl status acme [--model M]`: `act support (run R): <head> ESS e of n rows, support s` for the latest run with act heads; `--json`: `view.gates[].heads[].ess` / `support`. `watt-rl compare acme <run_a> <run_b>`: `ess_a`/`support_a`/`ess_b`/`support_b` on act heads. ESS: the candidate's Kish effective sample size `(Σw)²/Σw²`; support: the share of its choices the logger could have made (`OutcomeEval::ess`/`support`, via the ledger row's `ess`/`support`, binding factor). `decide` judges act heads on the pooled SNIPS with its own variance and bounds unsupported choices (`docs/FACTOR_DOWN.md` §2, `watt_train_schema::rolling`) | CLI (new; Mission Control copies `OutcomeEval::ess`/`support` to the ledger row) |
| One project view (incumbents, live paths, gate per run, Elo chain, A/B) | `watt-rl status acme [--model M] --json` → `view`: the SDK's `watt_train_schema::view::ProjectView` (`project_view(project, model, ledger rows, spec)`; Mission Control consumes the same type), computed here from `GET /spec` + `GET /experiments`. Replaces the reply keys `live_names` (now `view.heads[].live_name`), `vs_live` (`view.heads[].champion_vs_live`: the serving champion vs live, the planner gate; `view.heads[].candidate_vs_live`: the latest judged run vs live), `gate_rows` (`view.gates[]`: per run, per head `verdict`/`score`/`champion`/`live`/`live_name`/`power`/`chained_elo`, the run's `spec_version`), `current_spec` (`view.spec_version`) and `ab` (`view.ab`). `planner` and `status` carry the Meta model's view as `gate_view` when the project is not watt-meta (`train` with `meta_shadow` too) | CLI (new) |
| Meta vs heuristic, paired inside one sweep (A/B) | `watt-rl status acme --model M` or `watt-rl planner acme --model M`: `A/B (last N sweeps with both choosers): Meta − heuristic on <primary head> = +x.xxx (95% CI [a, b], n=sweeps)` from the ledger rows' `chooser` (`meta` / `heuristic`): per sweep (rows sharing a `candidate_set`, else a `job_id`), mean primary-head lockbox score of Meta's picks minus the heuristic's, then a t-interval over the last 20 such sweeps (current spec only); `--json`: `view.ab`: `{head, delta, lo, hi, jobs}` | CLI (new) |
| Elo history, live observations | `watt-rl elo acme [--model M]` (generation chain, per-capability Elo, annotations; from `GET /v1/projects/{p}/elo`, or computed with `control::elo_history` over `/experiments` when Mission Control lacks the route) and `watt-rl live acme [--model M]` (`GET /v1/projects/{p}/live`: serving generation, runtime, drift, capability modes, metrics, checks) | CLI |
| Roll back the champion | `watt-rl rollback acme 7 --model M --reason '...'` (operator key; ledgered) | CLI |
| Cancel a running job | none, and no Mission Control route for it is documented | not a CLI gap |

## Setup

| Action | Command | Mark |
|---|---|---|
| Scaffold a project | `watt-rl init acme [--dir D] [--sdk-path P \| --sdk-rev R]` | CLI |
| Build offline: tape and spec | `cargo run -- --local data/events.json tape` (the project binary) | CLI |
| Sync to Watt: spec, dataset, lockbox | `cargo run` (`--watch` keeps syncing) | CLI |
| Print or write the project file's spec | `watt-rl spec build crates/acme [--out spec.json]` (= `cargo run -q --manifest-path crates/acme/Cargo.toml -- --print-spec`, validated) | CLI (new) |
| Store a spec as data (a host's next rows sync uses it, no host build) | `watt-rl spec push spec.json` or `watt-rl spec build crates/acme --push` (operator key; `POST /v1/rl/specs`; refused when the deployed trainer's capability stamp, `GET /v1/train/capabilities[?platform=]`, can't parse it, unless `--force`; no stamp: pushed unchecked with a note); the host calls `watt::sync_rows_with_stored_spec(project, model, rows)` (`GET /v1/projects/{p}/spec?model=M`), which needs `.rows(..)` in the project file (QUICKSTART §5) | CLI (new) |
| Can the deployed trainer parse this spec? | `watt-rl spec check spec.json [--platform linux-x86_64] [--json]`: the trainer build and every spec key, wire path and query op it lacks (`watt_train_schema::spec::unsupported_by` against the stamp's `spec_schema`) | CLI (new) |
| Does the live reader accept every wire key a writer writes? (#78: readers roll out first, then writers) | `watt-rl schema fields [--json]`: this build's wire keys per wire object (`watt_train_schema::control::wire_fields_json`, generated from `wire_object!`; the trainer stamp carries them flat as `spec_schema.wire_fields`). `watt-rl schema compat <writer.json> <reader.json>`: exit 1 with each `<path>.<key>` the reader rejects (`control::wire_compat`; a stamp without `wire_fields` is unknown). Ship-all runs it with the trainer build as writer and live Mission Control as reader and refuses the OTA on any difference | CLI (new) |
| Exploration rate as data | `.explore(eps)` in `project()` → `ProjectSpec.explore_eps`; the planner and the serving loops read it from the spec | code (by design) |
| Wire production events | `fetch()` in `src/lib.rs` | code (by design) |
| Keys | `WATT_API_KEY` → `WATT_API_KEY_FILE` → `~/.config/watt/watt-rl.key`; R2 in `~/.config/watt/r2.env` | CLI (configuration) |
| Same binary for every agent | `watt-rl self-update`, `watt-rl --version` | CLI |

## Mind (serving)

| Action | Command | Mark |
|---|---|---|
| Latency against the spec's budget | `watt-rl bench --spec tape/spec.json --champion <file\|dir> \| --random [--tape tape]` | CLI |
| Get the current champion to a local file | `watt-rl champion pull acme [--model M] [--out DIR]`: the champion from R2 (`<project>-<model>/champion/manifest.json`), sha256-verified into a `ChampionStore` directory, with the spec it trained on as `spec.json` (its promoted ledger row's `spec_version`, `GET /v1/projects/{p}/spec?version=`; the current spec, with a warning, when unknown). Read-only | CLI |
| A champion's scores on local events, next to the labels | `watt-rl predict --tape tape --champion DIR [--entity ID] [--limit N]`; `--summary`: per head the champion metric eval writes (`champion_rescore` + `champion_scores`: AUC / neg-MAE / neg-pinball / act_value / NDCG) | CLI |
| Serve in production | `Mind::new` + `observe` / `p` in the service (QUICKSTART section 8) | code (by design): serving runs inside the product, not the CLI |

## Missing CLI features, in priority order

Ranked by how often a research loop hits the gap, and whether the workaround is writing Rust.

1. ~~**`watt-rl tape filter`**~~ **done**: `--tape in --spec s --out out [--dedupe] [--where
   '<pattern>'] [--kind A,B] [--drop-entity ID,..] [--since T] [--until T] [--sample N |
   --fraction F] [--seed S]`. It copies kept records into same-named `.wt02` shards plus
   `spec.json` and prints kept and dropped per step. Value rewrites: `tape map` (below).
2. ~~**Local spec edits on `relabel` and `timeline`**~~ **done**: `--outcome 'name=<query>'`
   and `--reward 'act=<query>'`, the same edit and checks as `try`, with a one-line diff
   header.
3. ~~**More edits on `try`**~~ **done**: `--curriculum 'name=center,lo,hi'`, `--latency-us N`,
   `--add-outcome 'name=<query>' [--quantiles ..]` and `--drop-head NAME`; one edit
   implementation (`spec_edits` + `apply_edits`) serves `try`, `relabel` and `timeline`.
4. Done: **`watt-rl champion pull <project> [--model M] [--dir D]`**: download and verify the
   current champion into a `ChampionStore` directory. `bench --champion` and any local
   scoring need one; today that takes `mind_sync` code.
5. Done: **`watt-rl predict`** (or `timeline --champion <file|dir>`): a champion's per-event head
   values on a local tape, next to the labels. This is the local version of `audit` for
   questions the lockbox sample does not cover.
6. ~~**`watt-rl plan <project> [--model M]`**~~: done.
7. Done: **Full export**: `export --all [--format jsonl|csv]`, the whole tape, decoded, for
   analysis outside Watt.
8. ~~**`watt-rl elo <project>`** and **`watt-rl live <project>`**~~: done. `elo` falls back to
   `control::elo_history` over `/experiments` (the replay Mission Control runs) when `/elo`
   answers 404.

9. ~~**`watt-rl tape map`**~~ **done**: value rewrites without code: `--clamp`, `--winsorize`,
   `--scale`, `--log`, `--symlog`, `--fill`, `--rename-kind`, `--merge-kinds` and `--derive`
   (a declared field from the same event's fields), in command-line order, re-encoded as the
   derive does; touched and changed per op. `champion pull` now writes the champion's own
   training spec (`spec_version` of its ledger row), so an older champion loads.

Closed: a spec's simulator resolves by name (`cartridge publish`, then `cartridge check <project>` /
`sim <project>` fetch the published build for this host from R2, sha256-verified); before, the
CLI only took a local library path and nobody had the library built.

Closed: 4 (`champion pull`), 5 (`predict`) and 7 (`export --all --format jsonl|csv`). Earlier:
`cartridge new`, `cartridge check` and `cartridge sim`. Writing a
cartridge used to start from a hand-copied example, and nothing checked it beyond `sim`'s
reward statistics.

**Planner handover** (human flip): `watt-rl planner <p> --model M` shows which ranker plans the model's sweeps and the gate (Meta vs heuristic per head; also in `status`); `--set meta|heuristic --reason TEXT` flips it (operator rights, logged, reversible). `watt-rl train` prints Mission Control's `meta_shadow`: the heuristic's and Meta's picks and the per-head gate (`Meta beats heuristic: true|false`). CLI.
