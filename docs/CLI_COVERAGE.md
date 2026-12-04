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
| Inspect one entity, with every head's label per event | `watt-rl timeline --tape tape --spec tape/spec.json 42` (`--list`: ids and counts) | CLI |
| Inspect decoded records and the feature slot | `watt-rl export --tape tape --spec tape/spec.json --sample 50` | CLI |
| Sample | `export --sample N` (evenly spaced records, JSON) | CLI, read-only. A sampled tape (N entities, a date range) to train on **needs code**: a filter in `load()` / `fetch()` |
| Export the whole tape (JSONL/CSV) | none. `export` caps at `--sample N` and has no CSV | **needs code** |
| Clean: drop bad rows, clamp outliers, fix units | none. `data` reports problems but nothing rewrites a tape | **needs code**: a `retain` / `map` in `load()` / `fetch()`, then rebuild |
| Dedupe | `data` counts `dupes` (same entity, kind, ts and slot, back to back). Removing them: none; the tape builder keeps every event | **needs code**: `dedup_by` in `load()` |
| Filter (kinds, entities, time window) | none on the tape | **needs code**: a filter in `load()` / `fetch()` |
| Relabel: label counts under the current spec | `watt-rl relabel --tape tape --spec tape/spec.json [--strict]` | CLI |
| Relabel under an edited outcome, locally | `outcome try` for one query (below). For every head at once: hand-edit a copy of `spec.json`, then `relabel --spec edited.json` | CLI, by editing JSON. No `--outcome name=<q>` flag on `relabel` |
| Add or change a field, or a kind | the `#[derive(Event)]` struct | code (by design) |

## Outcomes and rewards

| Action | Command | Mark |
|---|---|---|
| Preview an outcome edit: coverage, mean, positives, warnings, samples | `watt-rl outcome try --tape tape --spec tape/spec.json 'occurs(Purchase).within(6h).at(Visit)'` | CLI |
| Preview a reward edit, per choice | `outcome try '<reward query>'` gives coverage and mean, not per choice. `relabel` gives per-choice counts and the mean reward under the spec as it is | CLI, partly. A per-choice preview of an edited reward **needs code** (or a hand-edited `spec.json` and `relabel`) |
| Train on an edited outcome or reward without changing code | `watt-rl try acme --outcome 'purchase_6h=<query>' [--reward 'reply=<query>']` (operator key; jobs capped at Hold) | CLI |
| Try a different curriculum, latency budget, or an added or removed head | `watt-rl try acme --curriculum 'level=2,1,4' --latency-us 500 --add-outcome 'spend=<query>' [--quantiles 0.1,0.5,0.9] --drop-head NAME` (edits combine with `--outcome` / `--reward`; each checked as the spec build does, shown in the diff) | CLI. A different simulator (cartridge) is still a `project()` change |
| Adopt an edit (the champion trains on it) | edit `.outcome(..)` / `.act(..)` in `project()`, then `cargo run` | code (by design) |

## Cartridges (simulators)

| Action | Command | Mark |
|---|---|---|
| New cartridge crate | `watt-rl cartridge new acme-amm [--dir D] [--sdk-path P \| --sdk-rev R]` | CLI (new). It writes `Cargo.toml` (`cdylib`), `src/lib.rs` (one `CartridgeMultiEnv`, `export_cabi_env!`, unit tests) and a README |
| Write the dynamics | `src/lib.rs`: `OBS_DIM`, `ACT_SIZES`, `create`, `reset`, `step_ext` | code (by design) |
| Build | `cargo build --release` in the cartridge crate | CLI (cargo) |
| Check: symbols, observation width, NaNs, act sizes, determinism | `watt-rl cartridge check target/release/libacme_amm.dylib [--spec tape/spec.json]` | CLI (new). A panic becomes a failing `aborted` row. Exits 1 on a fail |
| Simulate: reward stats per curriculum level, random policy | `watt-rl cartridge sim --spec tape/spec.json --cartridge <lib>` (= `watt-rl sim`) | CLI |
| Curriculum: declare it, or change its range | `.curriculum("level", center, lo, hi)` in `project()` | code (by design). `--param0 P` on `sim` and `check` tries one level without changing code |
| Train on the simulator | `train` (Mission Control plans `ppo-cabi` jobs from the spec) | CLI. Whether the planner emits `ppo-cabi` jobs for a spec with a simulator is decided in Mission Control, not here |

## Training and results

| Action | Command | Mark |
|---|---|---|
| Start a sweep | `watt-rl train acme [--model M]` (operator key) | CLI |
| See what a sweep would run, before starting it | `watt-rl plan acme [--model M]`: rank, feature, arch, size, p_beat, expected Elo gain, GPU minutes, score, propensity (`GET /v1/projects/{p}/plan`) | CLI |
| Follow jobs, with failure reasons | `watt-rl runs acme [--model M]` | CLI |
| Compare two runs, per capability | `watt-rl compare acme <run_a> <run_b>`; it warns when the runs used different lockboxes | CLI |
| Audit a job's worst lockbox disagreements | `watt-rl audit --job <id> [--outcome NAME] [--top K]`, or `--eval eval.json` | CLI |
| Project status, and Meta vs the live path | `watt-rl status acme` | CLI |
| Elo history, live observations | `watt-rl elo acme [--model M]` (generation chain, per-capability Elo, annotations; from `GET /v1/projects/{p}/elo`, or computed with `control::elo_history` over `/experiments` when Mission Control lacks the route) and `watt-rl live acme [--model M]` (`GET /v1/projects/{p}/live`: serving generation, runtime, drift, capability modes, metrics, checks) | CLI |
| Roll back the champion | `watt-rl rollback acme 7 --model M --reason '...'` (operator key; ledgered) | CLI |
| Cancel a running job | none, and no Mission Control route for it is documented | not a CLI gap |

## Setup

| Action | Command | Mark |
|---|---|---|
| Scaffold a project | `watt-rl init acme [--dir D] [--sdk-path P \| --sdk-rev R]` | CLI |
| Build offline: tape and spec | `cargo run -- --local data/events.json tape` (the project binary) | CLI |
| Sync to Watt: spec, dataset, lockbox | `cargo run` (`--watch` keeps syncing) | CLI |
| Wire production events | `fetch()` in `src/lib.rs` | code (by design) |
| Keys | `WATT_API_KEY` → `WATT_API_KEY_FILE` → `~/.config/watt/watt-rl.key`; R2 in `~/.config/watt/r2.env` | CLI (configuration) |
| Same binary for every agent | `watt-rl self-update`, `watt-rl --version` | CLI |

## Mind (serving)

| Action | Command | Mark |
|---|---|---|
| Latency against the spec's budget | `watt-rl bench --spec tape/spec.json --champion <file\|dir> \| --random [--tape tape]` | CLI |
| Get the current champion to a local file | none. `bench --champion` needs a `ChampionStore` directory, which only `mind_sync::watch_champion` fills, from code | **needs code**: no `watt-rl champion pull` |
| A champion's scores on local events, next to the labels | none. `timeline` shows labels, not predictions | **needs code**: no `watt-rl predict` / `timeline --champion` |
| Serve in production | `Mind::new` + `observe` / `p` in the service (QUICKSTART section 8) | code (by design): serving runs inside the product, not the CLI |

## Missing CLI features, in priority order

Ranked by how often a research loop hits the gap, and whether the workaround is writing Rust.

1. **`watt-rl tape filter`**, to dedupe, filter and sample a tape: `--tape in --spec s --out
   out [--dedupe] [--kinds A,B] [--since T] [--until T] [--entities N | --entity-file F]
   [--drop-entity ID]`. It writes new `.wt02` shards with the same spec. Today every data
   cleaning step is a code change in `load()` / `fetch()`, the most frequent reason a
   researcher would write Rust.
2. **Local spec edits on `relabel` and `timeline`**: `--outcome 'name=<query>'` and
   `--reward 'act=<query>'`, the same flags `try` takes. They would show labels per head,
   per-choice reward and warnings under the edit, without hand-editing `spec.json`. This
   closes the local preview loop before an operator-key `try`.
3. ~~**More edits on `try`**~~: done. `--curriculum 'name=center,lo,hi'`, `--latency-us N`,
   `--add-outcome 'name=<query>' [--quantiles ..]` and `--drop-head NAME`; the edit logic is
   `apply_edits` in `watt-rl.rs`, for `relabel` / `timeline` to reuse.
4. **`watt-rl champion pull <project> [--model M] [--dir D]`**: download and verify the
   current champion into a `ChampionStore` directory. `bench --champion` and any local
   scoring need one; today that takes `mind_sync` code.
5. **`watt-rl predict`** (or `timeline --champion <file|dir>`): a champion's per-event head
   values on a local tape, next to the labels. This is the local version of `audit` for
   questions the lockbox sample does not cover.
6. ~~**`watt-rl plan <project> [--model M]`**~~: done.
7. **Full export**: `export --all [--format jsonl|csv]`, the whole tape, decoded, for
   analysis outside Watt.
8. ~~**`watt-rl elo <project>`** and **`watt-rl live <project>`**~~: done. `elo` falls back to
   `control::elo_history` over `/experiments` (the replay Mission Control runs) when `/elo`
   answers 404.

Closed by this change: `cartridge new`, `cartridge check` and `cartridge sim`. Writing a
cartridge used to start from a hand-copied example, and nothing checked it beyond `sim`'s
reward statistics.
