# Watt-RL quickstart

From zero to a served champion using only this page: define a project, build it offline,
sync it to Watt, read the results, serve the champion. Every snippet compiles against the
current API; the main example was compiled and run end to end, and the outputs shown are real.

**Division of labour.** Your project declares *events* and *what to learn* (outcomes, acts,
ranks). Watt does everything else: labels the tape, plans and trains jobs, scores them on a
sealed lockbox, promotes, and publishes the champion. You serve the champion with `Mind`.
There are no hyperparameters, labels, eval or promotion code in a project.

## Start from zero: `watt-rl init`

```sh
cargo install --git https://github.com/a21ai/watt-rl-sdk.git watt-client --bin watt-rl
watt-rl init my-project            # [--dir D] [--sdk-path <checkout>/crates/watt | --sdk-rev R]
cd my-project
cargo test                                         # builds offline; every head labels
cargo run -- --local data/events.json tape         # tape + tape/spec.json
watt-rl relabel --tape tape --spec tape/spec.json  # label counts per head
```

It writes a crate named after the project (lowercase `[a-z0-9-]`; it refuses a non-empty
directory): one event type (entity, ts, kind, a number, a bool, a category), one bool outcome,
a JSON loader, ~280 synthetic events over 10 days and `tests/local.rs`. `watt` is pinned to
this release's tag (`watt-rl-sdk-v<version>`) unless you pass `--sdk-path` or `--sdk-rev`.
Then replace the events with yours, wire `fetch()`, add keys (section 4) and `cargo run` to sync.

## 1. Set up the crate

```toml
# Cargo.toml
[package]
name = "acme-alerts"
version = "0.1.0"
edition = "2021"

[dependencies]
watt = { git = "https://github.com/a21ai/watt-rl-sdk.git" }         # pin a `rev`
watt-client = { git = "https://github.com/a21ai/watt-rl-sdk.git" }  # serving: hot reload
serde = { version = "1", features = ["derive"] }   # only for the JSON loader below
serde_json = "1"
```

## 2. Define events and the project

One struct is your event type. Attributes say which field is which:

| Attribute | Field type | Meaning |
|---|---|---|
| `#[watt(entity)]` | `u64`, `u32`, `i64`, `usize`, `String`, `&str` | The recurrence unit: one memory per entity (a thread, a store, a trader) |
| `#[watt(ts)]` | `i64` ms | Event time; events are in stream order per entity |
| `#[watt(kind)]` | a `#[derive(Category)]` enum | The event kind; outcomes refer to kinds |
| `#[watt(group)]` | `u64` / `Option<u64>` | Parent unit (a channel, a market): shared memory and rank candidate sets |
| `#[watt(text)]` | `&[i8]`, `Vec<i8>`, `(f32, Vec<i8>)`, `Option<_>` | A precomputed int8 embedding; declare it with `.text(n, "<model>")` (below) |
| `#[watt(skip)]` | anything | Not model input |
| *(none)* | numbers, `bool`, a `Category` enum, `Option<_>` of these | Features: numbers → `symlog` (spec `"number"`), `bool` → raw `0`/`1` (spec `"bool"`, filter with `.where_("f", true)`), categories → one-hot (`"category"`), `None` → zeros |

A `#[watt(text)]` field is declared on the project with `.text(n, "<embedding model>")`: the
spec's `events.emb_dim` is `n` and `events.emb_model` the model, whatever the rows carry, so
`--print-spec` is the synced spec and a new model is a new spec version. In JSON Lines rows
the field is a flat array under its name, `"text":[i8 × n]`, the same key for a serde loader
and `watt::sync_rows`; a row without it encodes no text, a row of another width is refused.
The writer's encoding: embed with that model (`POST /v1/embeddings`, `dimensions: n`),
L2-normalize to unit length, then write each value `x` as `round(x · 127)` clamped to
`[-127, 127]` (scale `1/127`).

`src/lib.rs` (the main example; the toys in `crates/watt/tests/toys/` are the same shapes):

```rust
use serde::Deserialize;
use watt::{hours, ms, occurs, value, Category, Event, Project};

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Category)]
pub enum Kind { Inbound, Outbound, JobBooked }

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Category)]
pub enum Channel { Sms, Call }

#[derive(Debug, Deserialize, Event)]
pub struct Msg {
    #[watt(entity)] pub thread: u64,
    #[watt(ts)]     pub ts_ms: i64,
    #[watt(kind)]   pub kind: Kind,
    pub amount: f32,
    pub channel: Channel,
    pub urgent: Option<bool>,
}

pub fn project(rows: &[Msg]) -> Project<&[Msg]> {
    Project::new("acme-alerts", "Alert")          // project name, model name
        .events(rows)
        .outcome("booked_4h",                     // bool: did a job get booked within 4h?
            occurs(Kind::JobBooked).within(hours(4)).at(Kind::Inbound).unless(Kind::Outbound))
        .outcome("spend_24h",                     // number with a 10/50/90 band
            value("amount").sum().over(hours(24)).quantiles(&[0.1, 0.5, 0.9]))
        .latency(ms(5))                           // per-event CPU budget; sizes the model
}

/// Production events (your DB, API, logs), in stream order per entity.
pub fn fetch() -> Result<Vec<Msg>, String> {
    Err("wire this to your event store".into())
}

/// Offline events for `--local`: a JSON array of `Msg`.
pub fn load(path: &str) -> Result<Vec<Msg>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
}
```

### Outcome shapes

An outcome is one model head: a query over the entity's **future** events (later stream
positions of the same entity, never the event itself). Durations: `ms(n)`, `secs(n)`,
`minutes(n)`, `hours(n)`, `days(n)`. `.over(d)` is the same as `.within(d)` (it reads better
after an aggregate).

| You write | Value | Mirrors |
|---|---|---|
| `occurs(K::X).within(d)` | bool: an `X` within `d` | `toys/bool_outcome.rs` |
| `occurs(K::X).until(K::Y)` | bool: an `X` before the next `Y` | `crates/watt-meta/src/lib.rs` |
| `occurs(K::X).between(off, d)` | bool: an `X` in `[t+off, t+off+d]` | |
| `occurs(K::X).where_("field", C::V)` / `.where_("flag", true)` / `.where_gt("f", v)` / `.where_lt("f", v)` | filter the pattern: a category variant, a bool `true`/`false`, a number bound | |
| `occurs(..).within(d).count()` | number: how many | |
| `value("f").sum()` / `.mean()` / `.max()` / `.min()` / `.last()` then `.over(d)` / `.until(K::Y)` / `.between(..)` | number: `f` over **every** event in the window, whatever its kind | `toys/quantile.rs` |
| `value("f").on(K::X)` / `.where_("field", C::V)` / `.where_gt("f", v)` / `.where_lt("f", v)` | number: only `X` events, or only events matching the filter (e.g. revenue of purchases only) | `toys/declarations.rs` |
| `... .quantiles(&[0.1, 0.5, 0.9])` | number as a calibrated band (levels in (0,1), increasing) | `toys/quantile.rs` |
| `... .at(K::X)` | only `X` events are decision points (get a label) | |
| `... .unless(K::Z)` | 0 if a `Z` occurs **anywhere** in the window, before or after the `X` (a veto). For "X unless Z happens first" use `occurs(K::X).until(K::Z)` | |
| `... .global()` / `.group()` (= `.scope(Scope::Global / Group)`) | a **fleet head**: the query reads the global stream (`.global(..)`) or the decision's `#[watt(group)]` peers instead of the entity, strictly after the decision's timestamp (same-ms global events are input, never label). The decision point (`.at(..)`) is still the entity's event. Changing the scope is a new head (`head_map`). E.g. `value("net_usd").sum().over(minutes(15)).at(Node::RoleStep).global()` | `toys/fleet_outcome.rs` |

Rank, act, simulator and global stream:

```rust
// Rank (toys/rank.rs): at each Slot, score the Shown events with the same #[watt(group)] id;
// a candidate's relevance is the query evaluated at the candidate.
.rank("next_clip", Feed::Slot, Feed::Shown, value("views").sum().over(hours(6)))

// Rank with a logged choice (toys/rank_ips.rs): a node takes ONE of the jobs offered at each
// Free event, so only the taken job's pay is ever seen. `.chosen` names the bool field marking
// the logger's pick, `.propensity` the number field with its probability. Only the chosen
// candidate is labelled (its relevance is the reward); the others are unlabelled, not
// negatives, and the head is scored by the IPS value of picking the top-scored candidate
// (`act_value`), so a model can't win by copying the logger as it can under NDCG.
.rank("take", Node::Free, Node::Job, value("pay").sum().over(hours(6)))
.chosen("taken")                                      // bool field on Job events
.propensity("p")                                      // number field: P(logger took it)

// Act (toys/act_sim_global.rs): at Trade events the `side` field holds the choice taken;
// the reward reads the *global* stream (market ticks) for 5 minutes after the decision.
Project::new("acme-trader", "Trader")
    .events(trades)
    .global(ticks)                                    // same Event type, project-wide stream
    .act("side", Mk::Trade, "side", &[Side::Buy, Side::Sell, Side::Flat],
         value("pnl").sum().over(minutes(5)))
    .scope(Scope::Global)                             // Entity (default) | Group | Global
    .simulator("acme-amm")                            // a ppo-cabi cartridge is the env
    .reward_terms(&["pnl", "fees"])
    .curriculum("vol_bp", 200.0, 50.0, 800.0)         // name, center, lo, hi (integers: see below)
    .latency(ms(2))
```

The cartridge ABI passes one `i32 param0`, so `.curriculum(name, center, lo, hi)` maps to
the levels `lo`, `center` and `hi` of the **first** parameter, each rounded to the nearest
integer (duplicates dropped): `(200.0, 50.0, 800.0)` runs `param0` 50, 200 and 800. Scale the
parameter so the three values are distinct integers (basis points above, not `0.005..0.08`,
which all round to 0); `watt-rl sim` warns when rounding merges levels.

With `.global(..)` the project type is `Project<&[E], watt::Global<&[E]>>`. Factored
(multi-discrete) acts: `.factored_act(name, K::X, &[watt::factor("side", &[..]), ..], reward)`.
To score K alternatives for one entity at serving time (the offers a node could take)
without advancing its state, use `mind.score_candidates(entity, &offers, head, &mut scores)`:
each offer is stepped on a scratch copy of the entity's state, 0 allocations.

Bad declarations (unknown field, quantiles on a bool, decreasing levels, an unnamed
simulator, a simulator with no act) fail at spec time with a message that names the head
and the valid names (``spec.outcomes[spend_2d]: unknown field `nope` (fields: ...)``); see
`toys/declarations.rs`.

## 3. The binary and the offline build

`src/main.rs` is one line:

```rust
fn main() -> Result<(), String> {
    watt::main(acme_alerts::project, acme_alerts::fetch, acme_alerts::load)
}
```

For a project over Watt's own training ledger, `watt::ledger::main(project)` supplies
`fetch`/`load` (see `crates/watt-meta/src/main.rs`).

```sh
$ acme-alerts --local events.json ./tape      # no network, no credentials
864 records, spec 5c1d185ae786f2ec
$ acme-alerts                                  # sync (section 5)
dataset <version>
$ acme-alerts --watch                          # keep syncing: poll 15s, sync 60s after new events
```

`--local <file> <dir>` writes the label-free `WT02` tape into `<dir>` (one `.wt02` shard per
time bucket; earlier shards there are replaced), split by time into train / val / lockbox
(the newest ≥ 15% of records are the lockbox, the newest ≥ 15% of the rest are val), and
writes `<dir>/spec.json` for the `watt-rl` commands below.

**Check labels before you sync.** A test that builds locally and asserts every head gets
labels, and every bool head gets both classes (a head that trains on a constant looks healthy
otherwise):

```rust
// tests/local.rs
#[test]
fn every_head_labels() {
    let rows = acme_alerts::load("events.json").unwrap();
    let dir = std::path::Path::new("tape");
    let (spec, tape) = acme_alerts::project(&rows).build_local(dir).unwrap();
    std::fs::write(dir.join("spec.json"), spec.to_json()).unwrap(); // for `watt-rl` (as --local)
    let heads = watt::label_summary(&spec, &rows, tape.last_ts_ms).unwrap();
    assert!(heads.iter().all(|h| h.warning.is_none()), "{heads:#?}");
}
```

`label_summary` gives per head `labelled`, `positives` (bool outcomes) and a `warning` when the
head has 0 labels or a bool head is all one class, with the likely cause (a window longer
than the data, an `.unless(..)` veto). `watt::label_counts` is just the `labelled` counts.

`watt::labels(&spec, &rows, end_ms)` gives the per-entity labels themselves; they are
computed exactly as `watt-train` computes them from the tape.

## 4. Configuration

| Setting | Lookup order |
|---|---|
| API key | One key for everything (sync and every `watt-rl` command): `WATT_API_KEY` → `WATT_API_KEY_FILE` → `~/.config/watt/watt-rl.key`. `train`/`try`/`rollback`/`spec push` need `ml_operator` on it (ops set it via `/v1/keys/ml-operator`; `WATT_OPERATOR_KEY` optionally overrides the key for those). Keys are minted by ops: ask ops. |
| Watt URL | `WATT_BASE_URL` (or `WATT_MISSION_CONTROL_URL`; a trailing `/v1` is stripped), default `https://watt.area21.io` |
| R2 store | `WATT_R2_ENDPOINT`, `WATT_R2_BUCKET`, `WATT_R2_ACCESS_KEY_ID`, `WATT_R2_SECRET_ACCESS_KEY`, each from the env or else from `~/.config/watt/r2.env` (`KEY=value` lines) |
| Work dir | `WATT_WORK_DIR` (default `~/.area21/watt`), per model `<project>-<model>` lowercased (tape shards, upload ledger, spool) |

```sh
# ~/.config/watt/r2.env
WATT_R2_ENDPOINT=https://<account>.r2.cloudflarestorage.com
WATT_R2_BUCKET=<bucket>
WATT_R2_ACCESS_KEY_ID=<id>
WATT_R2_SECRET_ACCESS_KEY=<secret>
```

## 5. What `sync` does

Running the binary without `--local` calls `Project::sync`:

1. **Spec**: builds the `ProjectSpec` from the derived event schema and your declarations,
   validates it, stores it in R2 (content-addressed) and posts it to Watt. Its version is a
   content hash (`spec 5c1d…` above), so any change to the event type or an outcome is a new
   spec.
2. **Manifest**: posts the capability manifest derived from the spec.
3. **Tape**: builds the label-free tape in the work dir (exact duplicates dropped), splits it.
4. **Sealed lockbox**: the lockbox shards go to R2 sealed (local copies removed); train and val
   are published.
5. **DatasetEvent**: posted to Watt with the spec version; the line printed is
   `dataset <version>`.

A sync only records data: **Watt never trains on its own.** Training starts one way:

```sh
$ watt-rl plan <project> [--model M]    # the ranked candidates train would submit (no GPU time)
$ watt-rl train <project> [--model M]   # Mission Control plans the sweep and prints the job ids
$ watt-rl runs <project>                 # follow them: verdict, score, reason per job
```

Mission Control plans the sweep from the latest dataset (`meta::plan_with`, the champion as the
distillation teacher), checks every input exists, and submits the jobs; labels come from tape +
spec and each job evaluates itself on the lockbox. One sweep per model at a time: a second
`train` while one runs is refused (`a sweep is already running`). `watt-rl try` (outcome, reward,
curriculum, latency budget, an added or dropped head) also starts a sweep on the edited spec.
`watt-rl elo` shows the generation chain and `watt-rl live` production's latest observation.

### The spec as data: edit the project file, no host build

A host that writes raw JSON Lines rows (Mission Control's fleet rows) does not have to link a
project crate: with `.rows(&[..entity keys])` in the project file the spec alone turns rows into
the tape, and the host syncs the latest stored spec:

```rust
// the host, once per sync (replaces the compiled project crate):
watt::sync_rows_with_stored_spec("Watt", "Volta", &[rows_dir])?;
```

The loop for an agent editing the ~25-line project file:

```sh
$EDITOR crates/watt-volta/src/lib.rs               # an outcome, a reward, .explore(eps), ...
cargo test -p watt-volta                           # pins and spec.json (re-pin the version)
watt-rl spec build crates/watt-volta --out crates/watt-volta/spec.json
watt-rl spec push crates/watt-volta/spec.json      # operator key; or `spec build <dir> --push`
# the host's next sync builds with the pushed spec: no host build, no redeploy
```

The row format (`RowFormat`, `watt::rows`): `kind` (a kind name), `ts_ms` (integer ms), the
entity as `"<key>":"<id>"` for one of the declared keys (hashed as `"<key>:<id>"`; no entity key
= a global record), the group as `"<group field>":"<id>"`, every event field by name
(categories as variant names, absent or `null` = missing, unknown keys ignored). Rows encode
exactly as the `#[derive(watt::Event)]` type does (numbers read as `f32`): the tape is
byte-identical to the compiled loader's, under the same spec version
(`crates/watt-fleet/tests/rows_as_data.rs`). Only the project file's declarations travel as
data; a new event field or kind still needs the exporter to write it.

**`explore_eps`** (`.explore(eps)`, `0..=1`, omitted when unset so existing versions do not
move): the exploration rate the serving loops (an act's epsilon: the edge agent, the placer)
and the planner (a sweep's epsilon) read from the spec instead of constants (watt-meta 0.3,
Volta and Ampere 0.05).

## 6. How a champion is chosen

Each job is scored on the lockbox, which is released to the job only after the trained
model's hash is recorded. Per outcome: the candidate, the rescored champion and the live
decision path are scored on the same rows with the derived metric (higher is better: bool →
`roc_auc`, number → `neg_mae`, quantiles → `neg_pinball`, rank → NDCG@10, act → `act_value`,
the mean return of the policy's choices, and a rank with `.chosen(..)` → `act_value` of its
top-scored picks, judged on the sets where the pick is the logged one; `watt-rl status` shows
these names),
plus a paired lower confidence bound (LCB) of candidate − max(champion, live). Every score is
on rows strictly after the lineage cutoff, so a model is never scored on its training rows.
Then `spec::decide`:

| Verdict | When |
|---|---|
| **Promote** | Strict beat (`candidate > max(champion, live)`) on **every judged** outcome, LCB positive where computed |
| **Hold** | Beats everywhere, but some LCB is not positive yet |
| **Reject** | Any judged outcome does not beat, a score is not finite, or no outcome could be judged |

- An outcome with fewer than **`MIN_JUDGED_ROWS` = 20** labelled lockbox rows is *not
  judged*: it is noted in the reasons (`spend_24h: 12 labelled lockbox rows < 20 (not
  judged)`), never fails the job on its own, and cannot help it either.
- **Only the lockbox promotes.** There is no manual promote and no project-side eval.
- **Bootstrap exception:** a project with no champion seeds Gen 1 from its evaluated
  candidates via `spec::bootstrap`: the highest score on the *first* outcome among
  candidates with a finite score, ledgered as promoted with reason
  `bootstrap: first champion (no incumbent)`. From Gen 2 on the strict beat applies.

## 7. The `watt-rl` CLI

```sh
cargo install --git https://github.com/a21ai/watt-rl-sdk.git watt-client --bin watt-rl
```

`watt-rl` reads your spec and tape (local) or calls Watt (remote). It never trains or
promotes by itself. `watt-rl --help` lists every command, `watt-rl <command> --help` one.
**Every command takes `--json`**: the result as JSON on stdout (errors as
`{"error":"..."}` on stdout only, non-zero exit); without it, the same result as text, errors
on stderr. Timestamps show as `ts_ms` and, in `timeline`, `export` and `predict`, also as UTC ISO `ts`. Local commands need
`--tape <dir>` (the `.wt02` shards) and `--spec <spec.json>` (section 3); remote ones the API
key and `WATT_BASE_URL`.

```text
watt-rl init <project> [--dir D] [--sdk-path P | --sdk-rev R]
    scaffold a new project: events, one outcome, a sample, a label test
watt-rl data --tape <dir> --spec <spec.json>
    events, entities, days, dupes, per-kind counts, schema hash; spread: per numeric label (as relabel computes it) and number field n, min/p1/p50/p99/max, the 5 rows farthest from p50 (entity, ts_ms, value), dominance (the share of the total |value| on the largest row; act rewards: the top 0.1% of rows) and extreme (max - p99 or p1 - min > (p99 - p1) * ln n)
watt-rl timeline --tape <dir> --spec <spec.json> <entity> | --list [--outcome 'name=<query>'] [--reward 'act=<query>']
    one entity's events with every head's label; --list: entity ids and event counts; --outcome/--reward: label under that edit of the spec (as try, locally)
watt-rl outcome try --tape <dir> --spec <spec.json> '<query>'
    label coverage and mean of an outcome query
watt-rl relabel --tape <dir> --spec <spec.json> [--strict] [--outcome 'name=<query>'] [--reward 'act=<query>'] | --batch <scored.jsonl> [--out FILE] [--field NAME] [--entity-key KEY] [--strict]
    label counts per head under the current spec (no training; a fleet outcome's row has "scope"), or apply a scored audit batch to an overlay JSONL (skipping null scores, validating finite numbers; default --out `<batch>.overlay.jsonl`); --strict: exit non-zero on any warning (or 0 scored rows in --batch mode); --outcome/--reward: under that edit of the spec (as try, locally)
watt-rl tape filter --tape <dir> --spec <spec.json> --out <dir> [--dedupe] [--where '<pattern>'] [--kind A,B] [--drop-entity ID,..] [--since T] [--until T] [--sample N | --fraction F] [--seed S (0)]
    write a cleaned copy of a tape (same shards, plus spec.json): drop exact duplicates, keep records matching a pattern (Kind.where(amount>4)), drop entities, keep [since, until) (ms or YYYY-MM-DD[THH:MM:SSZ]), keep N or a fraction F of entities (seeded); counts kept and dropped per step
watt-rl tape map --tape <dir> --spec <spec.json> --out <dir> [--clamp f=lo,hi] [--winsorize f=p_lo,p_hi] [--scale f=factor[,offset]] [--log f] [--symlog f] [--fill f=value] [--rename-kind Old=New] [--merge-kinds A,B=Target] [--derive 'f=<expr>']
    write a copy of a tape with values rewritten, ops in command-line order (f: field or Kind.field): clamp, winsorize at percentiles, scale, ln(max(x,1e-9)), symlog of the decoded value, fill missing, rename or merge kinds, derive a declared field from the same event's fields (+ - * / min max abs log); re-encoded as the derive does; touched and changed per op
watt-rl export --tape <dir> --spec <spec.json> [--sample N (10) | --all] [--format json|jsonl|csv] [--out FILE]
    N evenly spaced records (--all: every record, streamed), fields decoded, with feature_names for the slot; jsonl: one record per line, csv: one column per field and slot
watt-rl cartridge new <name> [--dir D] [--sdk-path P | --sdk-rev R]
    scaffold a simulator cartridge crate (cdylib, export_cabi_env!, unit tests); you write the env's dynamics
watt-rl cartridge check <lib> | <project> [--model M] | --spec <spec.json> [--prefix P (watt_env; resolved: the spec's)] [--obs-dim D] [--act-sizes 3,2] [--param0 P] [--steps N (200)] [--seed S (0)]
    load a cartridge (a built <lib>, or the spec's simulator `<library>:<prefix>` resolved by name: its published build for this host, sha256-verified, cached in ~/.cache/watt/cartridges; <project>: the spec from Mission Control): the four symbols, obs width and NaNs per curriculum level, each act's largest choice, determinism per seed; a pass/fail table (exit 1 on a fail)
watt-rl cartridge publish <lib-path> --name <library> [--version V] [--triple T (this host: <os>-<arch>)] [--prefix P] [--spec <spec.json> ...]
    upload a built cartridge for one target triple (R2 credentials WATT_R2_* / ~/.config/watt/r2.env write R2 directly; without them, Mission Control presigns the uploads for the API key): content-addressed blob, then cartridges/<library>/manifest.json {name, version, artifacts: {triple: ref}, obs_dims: {prefix: width}} last, both read back and sha256-verified; a new --version drops the other triples' older builds. Specs name it as .simulator("<library>:<prefix>"). Each --spec (repeat it, one per prefix the library exports) loads the build as cartridge check does and records the observation width its prefix writes in obs_dims; this host's triple only, the width is assumed the same on every triple and kept by their publishes of the same version
watt-rl cartridge sim (same as sim)
    an alias for sim
watt-rl sim <project> [--model M] | --spec <spec.json> [--cartridge <lib> (default: the spec's simulator, resolved by name as cartridge check does)] [--episodes N (100)] [--max-steps S (10000)] [--seed S (0)] [--prefix P (watt_env)] [--obs-dim D (spec)] [--param0 P]
    run the simulator cartridge per curriculum level (param0 = the first parameter's lo, center, hi rounded to i32); reward stats
watt-rl predict --tape <dir> --spec <spec.json> --champion <file|dir> [--champion-spec <spec.json>] [--entity ID] [--limit N (100; 0 = all)] [--summary]
    replay the tape through the champion: every head's output per event next to its label (--spec defaults to <dir>/spec.json); --summary: per head the champion metric eval writes (champion_rescore + champion_scores: AUC / neg-MAE / neg-pinball / act_value / NDCG), full precision
watt-rl champion pull <project> [--model M] [--out DIR (champions/<project>-<model>)]
    download and sha256-verify the current champion into DIR with the spec it trained on (its ledger row's spec_version; the current spec, with a warning, when unknown), for bench and predict --champion DIR (read-only)
watt-rl bench --spec <spec.json> --champion <file|dir> [--champion-spec <spec.json>] | --random [--tape <dir>] [--events N (10000)]
    Mind latency p50/p99 vs the spec's budget (--random: a synthetic champion of the spec's shape)
watt-rl audit [<project>] <job|run> | --job <id> [--candidate NAME] | --eval <eval.json> [--top K (20)] [--outcome NAME] [--out <batch.jsonl>]
    a job's top lockbox disagreements, worst first (the job or a packed candidate's run id `<job>#<c>` positionally, as compare takes runs, or --job); --out writes a ready-to-score JSONL batch (`entity`, `ts_ms`, `head`, `pred`, `label`, `event_ref`, `score: null`, `reason: null`)
watt-rl runs <project> [--model M] [--limit N (100; 0 = all)]
    ledger rows, with each row's reason (why a job failed, a bootstrap, ...)
watt-rl compare <project> <run_a> <run_b> [--model M]
    per-capability score deltas of two runs (run or job ids), and which is better; act heads: each run's ESS and support (ess_a/support_a, ess_b/support_b)
watt-rl status <project> [--model M]
    Mission Control's live view plus the SDK's ProjectView of the model (--json `view`: heads with champion, live path and Meta vs live, the gate per run, the Elo chain), with the A/B readout: Meta - heuristic on the primary head over the last 20 sweeps with both choosers (paired per sweep, 95% t-interval; current spec only), and per act head of the latest run its off-policy ESS and support; text: a summary
watt-rl plan <project> [--model M]
    the planner's ranked candidate jobs (what train would submit): feature, arch, size, p_beat, expected Elo gain, GPU minutes, score
watt-rl elo <project> [--model M]
    the chain-linked Elo history: project and per-capability Elo per generation, lockbox upgrades and other annotations
watt-rl live <project> [--model M]
    the latest live observation: serving generation, runtime, drift, capability modes, metrics, checks
watt-rl try <project> [--model M] [--outcome 'name=<query>'] [--reward 'act=<query>'] [--curriculum 'name=center,lo,hi'] [--latency-us N] [--add-outcome 'name=<query>' [--quantiles 0.1,0.5,0.9]] [--drop-head NAME] [--follow | --wait] [--pause S (5)]
    train on an edited copy of the project's spec (operator rights; edits combine, each checked as the spec build does); its jobs never promote, follow with runs. --follow streams events until every job ends; --wait blocks silently and prints a final summary (non-zero exit on infra failure)
watt-rl train <project> [--model M] [--candidates N] [--follow | --wait] [--pause S (5)] [--loop [--max N] [--pause S (60)] [--sync CMD | --no-sync]]
    start a training sweep (operator rights; the one way training starts); prints job ids, follow with runs. --follow: stream each job live (node, each stage with +seconds since submit, eval lines, final status; --json: one object per event) until every job ends. --wait: wait silently until every job ends, print a concise final summary (job IDs, verdicts, per-head scores; clean JSON with --json), and exit non-zero on infra failure. --loop: sweep after sweep with no one in the loop (waits out a running sweep, one summary line per finished sweep, backs off on errors; Ctrl-C or --max N stops); before each sweep it runs the project's sync (--sync CMD; default `watt-meta` for watt-meta) so every sweep trains on all rows so far with a fresh split
watt-rl planner <project> [--model M] [--set meta|heuristic --reason TEXT] [--candidates N]
    which planner ranks the model's sweeps, the gate (Meta vs heuristic per head, labelled from the Meta model's ProjectView, --json `gate_view`) and the A/B readout (as status); --set flips it (operator rights; logged, reversible). Flip to meta only when train's meta_shadow says Meta beats the heuristic
watt-rl rollback <project> <generation> --model M --reason TEXT
    point the champion back to a generation (operator rights; ledgered)
watt-rl sync <project>/<model> <rows.jsonl|wt02[.zst]|dir>.. [--overlay <labels.jsonl|dir>].. [--val-from-ms MS] [--lockbox-from-ms MS] [--append]
    fetch the stored ProjectSpec from Watt, load JSONL rows or binary .wt02/.wt02.zst shards (plus optional --overlay merged by (entity, ts_ms), optional explicit --val-from-ms / --lockbox-from-ms chronological split boundaries, and optional --append for immutable historical shard reuse), build the tape + lockbox, upload to R2, and post the DatasetEvent (zero project code)
watt-rl spec push <spec.json> [--platform P (linux-x86_64)] [--force]
    store a project spec in Watt (operator rights): the next sync of a host that syncs the spec as data (watt::sync_rows_with_stored_spec) uses it, no host build. Refused when the deployed trainer's capability stamp (GET /v1/train/capabilities) can't parse it, unless --force; no stamp: pushed unchecked, with a note
watt-rl spec check <spec.json> [--platform P (linux-x86_64)]
    whether the deployed trainer (its capability stamp, GET /v1/train/capabilities) parses the spec: its build and every spec key, wire path and query op it lacks; no push
watt-rl spec build <project-crate-dir> [--out FILE] [--push]
    the project file's spec (cargo run -q --manifest-path <dir>/Cargo.toml -- --print-spec), validated; printed, written to FILE, or pushed as spec push
watt-rl schema fields
    the wire keys this build reads and writes, per wire object (eval.rolling_origin, ledger_row, ...), generated from the wire types; --json: {"<path>": [keys]} for schema compat. The trainer stamp carries the same list as spec_schema.wire_fields
watt-rl schema compat <writer.json> <reader.json>
    whether the reader accepts every wire key the writer writes (each a schema fields --json document or a capability stamp with wire_fields; readers roll out first): exit 1 with each <path>.<key> the reader rejects, or when a side is unknown (a stamp without wire_fields)
watt-rl version
    this binary's git sha and build date (also --version)
watt-rl self-update
    point the shared `watt-rl` at the newest build in ~/.area21/bin/watt-rl-releases
Every command takes --json (errors too: {"error":...} on stdout only, non-zero exit).
```

**In-session AI distillation (3-step loop, zero API keys).** Any agent on any harness (T3, Claude Code, Codex, Cursor) can inspect a job's worst lockbox disagreements, score them directly in-session, and apply them as a clean overlay with zero per-project formatting glue:

```sh
watt-rl audit <project> <job> --top 50 --out batch.jsonl        # 1. export ready-to-fill JSONL template
# 2. edit batch.jsonl in-session: fill finite `score` (e.g. 0.0..1.0) & optional `reason`, leave unsure rows `null`
watt-rl relabel --batch batch.jsonl --out overlay.jsonl         # 3. validate & write overlay JSONL (use --field NAME to target a distill field)
watt-rl sync <project>/<model> rows.jsonl --overlay overlay.jsonl
```

**`outcome try` grammar.** The query is the text form of an outcome: paste the Rust builder
call as written (durations like `hours(24)` included; `.quantiles(..)` is ignored with a note),
or write it short. It is checked against the spec exactly as the build checks it: an unknown
kind or field, or a filter that does not fit its field's type, is an error listing the valid
names, never a silent constant label.

| Write | Same as (Rust) | Notes |
|---|---|---|
| `occurs(Booked)` / `occurs(Kind::Booked)` | `occurs(Kind::Booked)` | kinds and fields bare, quoted or as `Type::Name` |
| `value(amount).sum()` / `.mean()` / `.max()` / `.min()` / `.last()` | `value("amount").sum()` | every event in the window |
| `value(amount).on(Purchase)`, `value(amount).where_(channel, Sms)` | `value("amount").on(Kind::Purchase)`, `.where_("channel", Channel::Sms)` | only `Purchase` events, or only matching ones (`.where_gt`, `.where_lt` too) |
| `.within(4h)`, `.over(1d)`, `.between(1h,1d)` | `.within(hours(4))`, `.over(days(1))` | durations `30s`, `15m`, `4h`, `7d`, `500ms` or `secs(30)`, `minutes(15)`, `hours(4)`, `days(7)`, `ms(500)`; `.over` = `.within` |
| `.until(Close)`, `.at(Inbound)`, `.unless(Declined)`, `.count()` | the same calls | |
| `.where_(channel, Sms)`, `.where_(vip, true)`, `.where_gt(amount, 4)`, `.where_lt(amount, 4)` | the same calls | also `occurs(Msg.where(channel==Sms,amount>4)).within(1d)` |
| *(ignored)* | `.quantiles(&[..])` | a head option, not part of the labels |

The echo prints the query as you typed it. A head whose labels cannot train it (0 labels, a
bool head with one class) gets a `warning` in `outcome try` and `relabel`, with the likely
cause, e.g. `window 20d > tape span 13.5d: every label is masked or incomplete`.
`relabel --strict` exits non-zero on any warning (a CI gate); `--local` prints the same
warnings after building.

```sh
watt-rl outcome try --tape tape --spec tape/spec.json 'occurs(Msg.where(channel==Sms,amount>4)).within(1d)'
watt-rl outcome try --tape tape --spec tape/spec.json 'occurs(Kind::Booked).where_("vip", true).within(hours(24)).at(Kind::Inbound)'
watt-rl outcome try --tape tape --spec tape/spec.json 'value(amount).on(Purchase).sum().over(2d).at(View)'
watt-rl outcome try --tape tape --spec tape/spec.json 'value("amount").sum().over(days(2)).quantiles(&[0.1, 0.9])'
```

**Cleaning a tape: `tape filter`.** Writes a filtered copy (`--out`, with `spec.json`) that
every local command reads; nothing in the project changes. Steps run in this order and each
prints records in, kept and dropped: `--dedupe` (exact duplicates, by the tape builder's key),
`--where` (a pattern in the query grammar, e.g. `'Inbound.where(amount>4.5)'`; `--kind A,B`
for bare kinds; a record matching any pattern stays), `--drop-entity 7,9`, `--since` /
`--until` (ms, or a UTC date `2026-01-31` / `2026-01-31T12:00:00Z`; `[since, until)`), then
`--sample N` / `--fraction F` (whole entities, chosen by a `--seed`ed hash). Shards keep their
names and time buckets.

```sh
watt-rl tape filter --tape tape --spec tape/spec.json --out clean --dedupe --since 2026-01-01 --fraction 0.2 --seed 1
watt-rl relabel --tape clean --spec clean/spec.json
```

**Rewriting values: `tape map`.** Writes a copy (`--out`, same shard names, with `spec.json`)
with values rewritten; ops run per record in command-line order and each prints records
touched and values changed. A field is `name` (every record) or `Kind.name` (that kind's).
`--clamp f=lo,hi`; `--winsorize f=p_lo,p_hi` (percentiles 0 to 100 of the tape's values, after
the ops before it: one extra streamed pass); `--scale f=factor[,offset]`; `--log f`
(`ln(max(x, 1e-9))`); `--symlog f`; `--fill f=value` (a category with no variant set, or a
number whose slot is `0`, the same as the value `0`); `--rename-kind Old=New` and
`--merge-kinds A,B=Target` (both sides declared kinds); `--derive 'f=<expr>'`. Every number
in the slot is already `symlog`-encoded: an op sees the decoded value (as `export` shows it,
6 significant digits), and the result is re-encoded the way the derive encodes (numbers
`symlog`, bools `0`/`1`, categories one-hot). So `--symlog f` compresses the value itself, on
top of the slot's own encoding.

`--derive` fills a field the spec already declares (`f` must be in the event type: adding a
slot is a code change) from fields of the same event: field names, numbers, `+ - * /`,
`min(a, b)`, `max(a, b)`, `abs(a)`, `log(a)`. There is no way to name another event or a past
value (invariant 1); a non-finite result leaves the field missing and is counted.

```sh
watt-rl tape map --tape tape --spec tape/spec.json --out mapped --winsorize amount=1,99 --scale Purchase.amount=0.01 --derive 'per_item=amount / max(items, 1)'
watt-rl relabel --tape mapped --spec mapped/spec.json
```

**Previewing an edit locally.** `relabel` and `timeline` take `try`'s flags, `--outcome
'name=<query>'` and `--reward 'act=<query>'` (repeatable). The edit is applied to the loaded spec
in memory and checked as `try` checks it; the output starts with the diff
(`edited: alert (outcome): <old> -> <new>`; `--json`: an `edits` array, and `timeline`'s rows
move under `events`). Preview here, then `try` to train on it.

**`export` features.** `features` is the model's input slot for the event and
`feature_names` names each position: `amount(symlog)` for a number, `vip` for a bool (0/1),
`channel=Sms` per category variant. An act's own choice field (`coupon` at a `Checkout`) is
an input like any other field today: the slot carries the choice taken. Checkpoints trained
with `act_mask = "decision"` zero that field on decision events, so the policy does not read
the action it is choosing; `Mind` applies that mask for you when the champion says so.

**Offline inputs: where they come from.**

| Input | From |
|---|---|
| `bench --champion <file\|dir>` | A `ChampionStore` directory that `watt_client::mind_sync::watch_champion` keeps current (section 8), or the champion artifact named in Mission Control's champion manifest. Without one: `bench --random` times `Mind` on a synthetic champion of your spec's shape. |
| `audit --eval <eval.json>` | A job's eval document: `GET /v1/train/jobs/{id}/eval` with your API key. `audit --job <id>` fetches the disagreements directly. |
| `sim --cartridge <lib>` | Your simulator compiled as a `cdylib` with `export_cabi_env!` (below); the spec names it with `.simulator(..)`. |

**Cartridges** (a simulator for an act: Watt trains the act's policy on it, then promotes on
real outcomes only). The CLI writes and checks everything but the dynamics:

```sh
watt-rl cartridge new acme-amm          # crate: cdylib, one CartridgeMultiEnv, export_cabi_env!, tests
cd acme-amm && cargo test               # edit src/lib.rs: OBS_DIM, ACT_SIZES, create / reset / step_ext
cargo build --release                   # target/release/libacme_amm.dylib (.so on Linux)
watt-rl cartridge check <lib> | <project> [--model M] | --spec <spec.json> [--prefix P (watt_env; resolved: the spec's)] [--obs-dim D] [--act-sizes 3,2] [--param0 P] [--steps N (200)] [--seed S (0)]
    load a cartridge (a built <lib>, or the spec's simulator `<library>:<prefix>` resolved by name: its published build for this host, sha256-verified, cached in ~/.cache/watt/cartridges; <project>: the spec from Mission Control): the four symbols, obs width and NaNs per curriculum level, each act's largest choice, determinism per seed; a pass/fail table (exit 1 on a fail)
watt-rl cartridge publish <lib-path> --name <library> [--version V] [--triple T (this host: <os>-<arch>)] [--prefix P] [--spec <spec.json> ...]
    upload a built cartridge for one target triple (R2 credentials WATT_R2_* / ~/.config/watt/r2.env write R2 directly; without them, Mission Control presigns the uploads for the API key): content-addressed blob, then cartridges/<library>/manifest.json {name, version, artifacts: {triple: ref}, obs_dims: {prefix: width}} last, both read back and sha256-verified; a new --version drops the other triples' older builds. Specs name it as .simulator("<library>:<prefix>"). Each --spec (repeat it, one per prefix the library exports) loads the build as cartridge check does and records the observation width its prefix writes in obs_dims; this host's triple only, the width is assumed the same on every triple and kept by their publishes of the same version
```

`cartridge check` prints a pass/fail table and exits 1 on a fail: the four `watt_env_*`
symbols; per curriculum level (`param0` = the spec's first curriculum parameter's `lo`,
`center`, `hi`, rounded) the observation width (equal to the spec's) and finite values after
`reset` and 200 random steps; each act's largest choice stepping cleanly; the same seed
replaying bit for bit. It runs the cartridge in a child process, so a panic in `step` is a
failing `aborted` row with the panic message. With a spec (`--spec` or `<project>`), `check` and
`sim` set `WATT_SIM_SPEC` to the resolved spec's path before `_create`; the cartridge reads it
with `watt_client::cartridge::sim_spec()` to encode rows in the tape layout. An outcome with no
`.live(..)` path is noted as not gated vs live; only a live path naming no number field fails
`gate baselines`. The project declares the cartridge with
`.act(..).simulator("acme-amm").reward_terms(&[..]).curriculum("level", center, lo, hi)`.

**Published cartridges** (no local build). A simulator named `<library>:<prefix>` in the spec
(`.simulator("acme_sim:amm_cabi")`: the library, then its C-ABI symbol prefix; no `:` means
`watt_env`) resolves by name. The library's CI publishes each build once per target triple
(`<os>-<arch>`: `linux-x86_64`, `macos-aarch64`, ...), with R2 credentials or, without them,
a Watt API key (Mission Control presigns the uploads, skips blobs already in R2, and serves the
read-back as absolute keys, no project):

```sh
watt-rl cartridge publish target/release/libacme_sim.so --name acme_sim --version 1.4.0 \
  --spec node/spec.json --spec agent/spec.json   # one per prefix: acme_sim:node_cabi, acme_sim:agent_cabi
```

That uploads the bytes content-addressed (`blobs/sha256/<sha256>`), then records them in
`cartridges/acme_sim/manifest.json` (last, so a reader never sees a ref to a missing object),
and reads both back to check the sha256:
`{"schema":1,"name":"acme_sim","version":"1.4.0","published_ms":..,"artifacts":{"linux-x86_64":{"key":"blobs/sha256/..","sha256":"..","bytes":..,"kind":"other",..}},"obs_dims":{"agent_cabi":24,"node_cabi":12}}`.
Each `--spec` (repeat it, one per prefix the library exports; its simulator must name
`<library>:<prefix>`) loads the build as `cartridge check` does, with `WATT_SIM_SPEC` set to
that spec, and records the observation width the prefix writes in `obs_dims` (the check's
`obs_width`). A reader (Mission Control) treats the simulator as available for a spec when
`obs_dims[prefix] == spec.events.obs_dim`. The width is measured on this host's triple only
and assumed not to vary by triple: `--spec` with another `--triple` is refused, and the other
triples' publishes of the same version keep the widths (a new version starts without them).
`obs_dims` is optional: manifests published before it parse, and it is omitted when nothing
was measured.
Publish every triple with the same `--version`; a new version drops the older builds of the
other triples (`--triple T` publishes a build made for another host). Then anyone checks or
simulates the project's simulator by project name:

```sh
watt-rl cartridge check acme --model Amm    # spec from Mission Control, build for this host
watt-rl sim acme --model Amm                # or --spec spec.json; --cartridge <lib> still works
```

The build is downloaded, size- and sha256-verified, and cached in `~/.cache/watt/cartridges/<sha256>/`
(`$WATT_CARTRIDGE_CACHE` or `$XDG_CACHE_HOME` move it). Reads use R2 credentials when set, else
Watt's presigned reads with the API key. Errors name what is missing: an unpublished library,
or no build for this triple (with the triples that are published). Trainers resolve the same
way: `watt_client::cartridge::resolve(&spec, &store)` returns the verified library path and
the prefix to `dlopen` with.

**Try** (`try <project> [--model M] --outcome 'name=<query>' [--reward 'act=<query>']`, operator
key) trains on an edited copy of the project's spec: it fetches the spec Watt has, replaces that
outcome's query (or that act's reward), checks it as the build does (an unknown head lists the
valid ones), stores it and starts a sweep labelled by it. It prints the diff (old → new query)
and the jobs. Try jobs are named `…-try` and never promote (capped at Hold); to adopt the edit,
change the project code and sync. To preview labels without training, use `outcome try`.

**Compare across lockboxes.** `compare` shows each run's lockbox per capability. When they
differ the scores are not comparable (`comparable: false` in `--json`, a warning in text): the
run scored on the newer lockbox is the fair one, so rescore the other on it before reading the
delta.

**Rollback** (`rollback <project> <generation> --model M --reason TEXT`) needs operator rights on your key;
Mission Control points the champion back and ledgers the reason. Every other champion change
goes through a lockbox eval (section 6).

Real output from the section 3 tape (`timeline` takes the `#[watt(entity)]` value; `timeline --list` lists them):

```text
$ watt-rl relabel --tape ./tape --spec ./tape/spec.json
spec_version: 5c1d185ae786f2ec
events: 864
tape_end_ms: 844500000
heads:
  head       type    positives  labelled  coverage            mean
  booked_4h  bool    208        624       0.722222
  spend_24h  number             768       0.888889  66.5
```

`audit --eval` reads the disagreements artifact the `eval.json` names from R2 (R2 credentials);
`audit --job` needs only the API key.

## 8. Serving with `Mind`

`Mind` is the one runtime. Build it from the same spec `sync` posted (rebuilt from your
project code, no network; `emb_dim` = your `.text(n, ..)` width, `0` without one) and the
champion bytes. Resolve heads once; then per event, one `observe` and cache reads.

```rust
use std::sync::Arc;
use acme_alerts::{project, Msg};
use watt::{Mind, ProjectSpec};
use watt_client::mind_sync::watch_champion;
use watt_client::{ChampionStore, R2ChampionWatcher};

let spec = project(&[]).spec::<Msg>(0)?;
let store = ChampionStore::open("champion").map_err(|e| e.to_string())?;
let bytes = std::fs::read(store.champion_path()).map_err(|e| e.to_string())?;
// The spec the champion trained on (`champion pull` writes it next to the checkpoint): its
// heads, and its input layout when the checkpoint predates the embedded `input_schema`.
// Events are encoded in `spec` (today's) and read by field name (docs/INPUT_LAYOUT.md).
let champion_spec = ProjectSpec::from_json(&std::fs::read_to_string("champion/spec.json")
    .map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
let mind = Arc::new(Mind::new(&spec, &champion_spec, &bytes, 65_536).map_err(|e| e.to_string())?);

// Hot reload: each promoted champion is verified, swapped in (readers keep serving),
// and reported to Watt. Entity states restart on a swap; replay recent events with `warm`.
let watcher = R2ChampionWatcher::from_env(Some("acme-alerts"), "acme-alerts", store)?;
// Each new champion is installed with the spec of its manifest's `spec_version`.
let fetch_spec = |m: &watt_rl_sdk::ChampionManifest| -> Result<ProjectSpec, String> {
    todo!("GET /v1/projects/acme-alerts/spec?version={:?}", m.spec_version)
};
let _watch = watch_champion(mind.clone(), watcher, "acme-alerts".into(), "Alert".into(), None, fetch_spec);

let booked = mind.head("booked_4h").ok_or("no head")?;
let spend = mind.head("spend_24h").ok_or("no head")?;

mind.observe(&row).map_err(|e| e.to_string())?;           // step the entity, cache every head
let p = mind.p(booked, row.thread);                       // Option<f32>: P(true)
let band = mind.interval(spend, row.thread, 0.1, 0.9);    // Option<(lo, hi)>
let median = mind.quantile(spend, row.thread, 0.5);       // also mind.p(spend, ..)
```

| Call | Returns |
|---|---|
| `observe(&e)` | Steps the entity (and its group's state for a group-scoped act) |
| `observe_global(&e)` | Steps the global stream (for `Scope::Global` acts); no-op otherwise |
| `p(head, entity)` | P(true) for bool, the prediction for number (median for quantile heads); `None` before the entity's first event |
| `quantile(head, e, q)`, `interval(head, e, lo, hi)`, `quantiles(head, e, &mut out)` | Quantile heads; `None` unless the champion exports quantiles |
| `choose(act, e, &mut scores)` | Index of the best choice (`argmax` of policy `π` logits); fills per-choice policy logits |
| `probs(act, e, &mut out)` | `softmax(logits / T)` |
| `q(act, e, &mut out)`, `value(act, e)`, `advantage(act, e, &mut out)` | Critic Q(s,a), V(s), and Q(s,a) − V(s); `None` unless the champion exports Q |
| `act(name)`, `head(name)`, `generation()`, `install(bytes, loops)`, `warm(events)`, `drain(&mut samples)` | Resolve, swap, replay, take decision samples for reporting |

**Head extensions** switch on only when the champion carries them (export keys, `k` = head
index in spec order: outcomes, then acts, then ranks; contract C6 in
`docs/WATT_INTERFACE_PLAN.md`); a champion without them serves exactly as before:
`quantiles.{k}` + `actor.{k}` (quantile heads, `quantile_monotone.{k}` = `sort` |
`cumsoftplus`), `q.{k}.*` / `v.{k}.*` (act Q + V), `temperature.{k}` (calibration, bool and
act heads). Champion-wide: `memory = hier` adds a group tier (one state per group id) and an
optional global tier (`observe_global`, or `observe` on an event whose `global()` is true),
fused into the trunk input; every head still reads the entity state.

**Measured** (`cargo bench -p watt-rl-sdk --bench mind`, H=64 2-layer MinGRU, Apple Silicon,
release; CI fails if any op's p99 reaches 50 µs):

| Op | allocs/op | p50 | p99 |
|---|---|---|---|
| `observe` | 0 | 3.12 µs | 3.96 µs |
| `p` (bool / number) | 0 | 7 ns | 9 ns |
| `choose` | 0 | 10 ns | 13 ns |

Zero allocations hold once an entity's shard is warm; state is 16 preallocated shards with
CLOCK eviction at `max_entities`. On your own champion: `watt-rl bench --spec spec.json
--champion <dir>` (or `--random` before you have one).

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A head has 0 labels, or a bool head is all one class (a `warning` in `relabel`, `outcome try`, `label_summary`) | The window is longer than the tape span: a label whose window does not fit before the tape end is masked (only already-occurred bools survive). Shorten the window or use `.until(K::X)`. All 0 with `.unless(K::Z)`: a `Z` is somewhere in every window (order is ignored); use `.until(K::Z)` for "before Z". Check with `watt-rl outcome try`. |
| Job ledger reason `<outcome>: N labelled lockbox rows < 20 (not judged)` | Too few labels in the lockbox (the newest ~15% of the tape). Not a failure by itself. More data or a denser `.at(..)`. |
| `no outcome has 20+ labelled lockbox rows` | Same, for all outcomes: nothing was judged, so the job is held (no evidence yet), never rejected or failed (reason class `not_judged`). |
| `N shard(s) of events: need at least 3 (train, val, lockbox)` | The tape spans too little time to split. Supply more history. |
| `WATT_API_KEY / WATT_API_KEY_FILE not set and ~/.config/watt/watt-rl.key not found` | Put your key at `~/.config/watt/watt-rl.key` (ask ops for one). |
| `missing R2 config \`WATT_R2_…\` (not in env or r2.env)` | Add the key to the env or `~/.config/watt/r2.env`. |
| `Mind::new` / `install` refuses the champion (head or input width mismatch) | It was given the wrong *champion* spec: pass the spec the champion trained on (`champion pull` writes it as `spec.json`; Watt serves it by the champion's `spec_version`). Spec changes since it trained (added, removed or reordered fields) never need a retrain: it reads events by field name (docs/INPUT_LAYOUT.md). A changed head set needs a new `Mind`, not `install`. |
| `... is not a number field`, `quantiles ... increasing`, `needs a name` | Declaration errors, reported at spec time (`build_local`, `sync`, `spec`). |
