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
| `#[watt(text)]` | `&[i8]`, `Vec<i8>`, `(f32, Vec<i8>)`, `Option<_>` | A precomputed int8 embedding |
| `#[watt(skip)]` | anything | Not model input |
| *(none)* | numbers, `bool`, a `Category` enum, `Option<_>` of these | Features: numbers → `symlog` (spec `"number"`), `bool` → raw `0`/`1` (spec `"bool"`, filter with `.where(f==true)`), categories → one-hot (`"category"`), `None` → zeros |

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
`minutes(n)`, `hours(n)`, `days(n)`.

| You write | Value | Mirrors |
|---|---|---|
| `occurs(K::X).within(d)` | bool: an `X` within `d` | `toys/bool_outcome.rs` |
| `occurs(K::X).until(K::Y)` | bool: an `X` before the next `Y` | `crates/watt-meta/src/lib.rs` |
| `occurs(K::X).between(off, d)` | bool: an `X` in `[t+off, t+off+d]` | |
| `occurs(K::X).where_("field", C::V)` / `.where_gt("f", v)` / `.where_lt("f", v)` | filter the pattern | |
| `occurs(..).within(d).count()` | number: how many | |
| `value("f").sum()` / `.mean()` / `.max()` / `.min()` / `.last()` then `.over(d)` / `.until(K::Y)` / `.between(..)` | number | `toys/quantile.rs` |
| `... .quantiles(&[0.1, 0.5, 0.9])` | number as a calibrated band (levels in (0,1), increasing) | `toys/quantile.rs` |
| `... .at(K::X)` | only `X` events are decision points (get a label) | |
| `... .unless(K::Z)` | 0 if a `Z` occurs in the window (a veto) | |

Rank, act, simulator and global stream:

```rust
// Rank (toys/rank.rs): at each Slot, score the Shown events with the same #[watt(group)] id;
// a candidate's relevance is the query evaluated at the candidate.
.rank("next_clip", Feed::Slot, Feed::Shown, value("views").sum().over(hours(6)))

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
    .curriculum("vol", 0.02, 0.005, 0.08)             // name, center, lo, hi
    .latency(ms(2))
```

With `.global(..)` the project type is `Project<&[E], watt::Global<&[E]>>`. Factored
(multi-discrete) acts: `.factored_act(name, K::X, &[watt::factor("side", &[..]), ..], reward)`.
Bad declarations (unknown field, quantiles on a bool, decreasing levels, an unnamed
simulator, a simulator with no act) fail at spec time with a message; see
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
```

`--local <file> <dir>` writes the label-free `WT02` tape into `<dir>` (one `.wt02` shard per
time bucket; earlier shards there are replaced), split by time into train / val / lockbox
(the newest ≥ 15% of records are the lockbox, the newest ≥ 15% of the rest are val), and
writes `<dir>/spec.json` for the `watt-rl` commands below.

**Check labels before you sync.** A test that builds locally and asserts every head gets labels (this mirrors `crates/watt-meta/tests/meta.rs`):

```rust
// tests/local.rs
#[test]
fn every_head_labels() {
    let rows = acme_alerts::load("events.json").unwrap();
    let dir = std::path::Path::new("tape");
    let (spec, tape) = acme_alerts::project(&rows).build_local(dir).unwrap();
    let counts = watt::label_counts(&spec, &rows, tape.last_ts_ms).unwrap();
    assert!(counts.iter().all(|n| *n > 0), "labelled per head: {counts:?}");
}
```

`watt::labels(&spec, &rows, end_ms)` gives the per-entity labels themselves; they are
computed exactly as `watt-train` computes them from the tape.

## 4. Configuration

| Setting | Lookup order |
|---|---|
| API key | `WATT_API_KEY` → `WATT_API_KEY_FILE` (a path) → `~/.config/watt/<service>.key`. `<service>` is the project name for `sync` (`acme-alerts.key`) and `watt-rl` for the CLI. There is no fallback to a shared key. |
| Watt URL | `WATT_BASE_URL` (or `WATT_MISSION_CONTROL_URL`; a trailing `/v1` is stripped), default `https://watt.area21.io` |
| R2 store | `WATT_R2_ENDPOINT`, `WATT_R2_BUCKET`, `WATT_R2_ACCESS_KEY_ID`, `WATT_R2_SECRET_ACCESS_KEY`, each from the env or else from `~/.config/watt/r2.env` (`KEY=value` lines) |
| Work dir | `WATT_WORK_DIR`, default `~/.area21/watt/<project>` (tape shards, upload ledger, spool) |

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

Watt then trains from the dataset: labels from tape + spec, jobs from the planner, eval in the
job. If no job appears for a new dataset, `watt-rl train <project> --model <M>` submits the
planner's jobs.

## 6. How a champion is chosen

Each job is scored on the lockbox, which is released to the job only after the trained
model's hash is recorded. Per outcome: the candidate, the rescored champion and the live
decision path are scored on the same rows with the derived metric (higher is better: bool →
`roc_auc`, number → `neg_mae`, quantiles → `neg_pinball`, rank → NDCG@10, act → mean return),
plus a paired lower confidence bound (LCB) of candidate − max(champion, live) and a leak guard.
Then `spec::decide`:

| Verdict | When |
|---|---|
| **Promote** | Strict beat (`candidate > max(champion, live)`) on **every judged** outcome, LCB positive where computed |
| **Hold** | Beats everywhere, but some LCB is not positive yet |
| **Reject** | Any judged outcome does not beat, a leak is suspected, a score is not finite, or no outcome could be judged |

- An outcome with fewer than **`MIN_JUDGED_ROWS` = 20** labelled lockbox rows is *not
  judged*: it is noted in the reasons (`spend_24h: 12 labelled lockbox rows < 20 (not
  judged)`), never fails the job on its own, and cannot help it either.
- **Only the lockbox promotes.** There is no manual promote and no project-side eval.
- **Bootstrap exception:** a project with no champion seeds Gen 1 from its evaluated
  candidates via `spec::bootstrap`: the highest score on the *first* outcome among
  candidates with a finite score and no suspected leak, ledgered as promoted with reason
  `bootstrap: first champion (no incumbent)`. From Gen 2 on the strict beat applies.

## 7. The `watt-rl` CLI

```sh
cargo install --git https://github.com/a21ai/watt-rl-sdk.git watt-client --bin watt-rl
```

`watt-rl` reads your spec and tape (local) or calls Watt (remote). It never trains or
promotes by itself. `watt-rl --help` lists every command, `watt-rl <command> --help` one. **Every command takes `--json`**: the result as JSON on stdout (errors as
`{"error":"..."}`, non-zero exit); without it, the same result as text.

Local (need `--tape <dir>` with `.wt02` shards and `--spec <spec.json>`, see section 3):

```text
watt-rl init      <project> [--dir D] [--sdk-path P | --sdk-rev R]   scaffold a new project (see "Start from zero")
watt-rl data      --tape <dir> --spec <spec.json>              events, entities, days, dupes, per-kind counts, schema_hash
watt-rl timeline  --tape <dir> --spec <spec.json> <entity>     one entity's events with every head's label
watt-rl outcome try --tape <dir> --spec <spec.json> '<query>'  label coverage/mean of a query, e.g. 'occurs(JobBooked).within(1h).at(Inbound)'
watt-rl relabel   --tape <dir> --spec <spec.json>              label counts per head under the current spec (no training)
watt-rl export    --tape <dir> --spec <spec.json> --sample N   N evenly spaced records, fields decoded
watt-rl sim       --spec <spec.json> --cartridge <lib> [--episodes N] [--max-steps S]
                  [--seed S] [--prefix watt_env] [--obs-dim D] [--param0 P]
                                                               random-policy reward stats per curriculum level
watt-rl bench     --spec <spec.json> --champion <file|dir> [--tape <dir>] [--events N]
                                                               Mind observe+read p50/p99 vs the spec's latency budget
watt-rl audit     --eval <eval.json> [--top K] [--outcome NAME]
                                                               top confident disagreements of a job's lockbox eval (from R2)
```

Remote (API key + `WATT_BASE_URL`):

```text
watt-rl runs      <project> [--model M]                 ledger rows: seq, run, job, outcome, verdict, score, failure reason
watt-rl compare   <project> <run_a> <run_b> [--model M] per-outcome scores and delta
watt-rl status    <project>                             the project as Watt sees it
watt-rl try       <project> --outcome 'name=<query>' [--reward 'act=<query>']   ask Watt to try an edited outcome/reward (no client rebuild)
watt-rl train     <project> --model M [--jobs N]        submit the planner's best jobs for the latest dataset
watt-rl backtest  <project> <outcome>
watt-rl rollback  <project> <generation>                NOT SUPPORTED: always fails (no control-plane endpoint;
                                                        a champion changes only through spec::decide)
```

Real output from the section 3 tape (`timeline` takes the `#[watt(entity)]` value):

```text
$ watt-rl relabel --tape ./tape --spec ./tape/spec.json
spec_version: 5c1d185ae786f2ec
events: 864
tape_end_ms: 844500000
heads:
  head       type    positives  labelled  coverage            mean
  booked_4h  bool    208        624       0.7222222222222222
  spend_24h  number             768       0.8888888888888888  66.5
```

`audit` needs the job's `eval.json` on disk (Mission Control serves no eval endpoint) and
R2 credentials.

## 8. Serving with `Mind`

`Mind` is the one runtime. Build it from the same spec `sync` posted (rebuilt from your
project code, no network; `emb_dim` = your `#[watt(text)]` width, `0` without one) and the
champion bytes. Resolve heads once; then per event, one `observe` and cache reads.

```rust
use std::sync::Arc;
use acme_alerts::{project, Msg};
use watt::Mind;
use watt_client::mind_sync::watch_champion;
use watt_client::{ChampionStore, R2ChampionWatcher};

let spec = project(&[]).spec::<Msg>(0)?;
let store = ChampionStore::open("champion").map_err(|e| e.to_string())?;
let bytes = std::fs::read(store.champion_path()).map_err(|e| e.to_string())?;
let mind = Arc::new(Mind::new(&spec, &bytes, 65_536).map_err(|e| e.to_string())?);

// Hot reload: each promoted champion is verified, swapped in (readers keep serving),
// and reported to Watt. Entity states restart on a swap; replay recent events with `warm`.
let watcher = R2ChampionWatcher::from_env(Some("acme-alerts"), "acme-alerts", store)?;
let _watch = watch_champion(mind.clone(), watcher, "acme-alerts".into(), "Alert".into(), None);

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
| `choose(act, e, &mut scores)` | Index of the best choice (argmax Q when exported, else policy logits); fills per-choice scores |
| `probs(act, e, &mut out)` | `softmax(logits / T)` |
| `value(act, e)`, `advantage(act, e, &mut out)` | V(s) and Q(s,a) − V(s); `None` unless the champion exports Q |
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
--champion <dir>`.

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A head has 0 labels (`relabel` / `label_counts`), or a bool head is all positives | The window is longer than the tape span: a label whose window does not fit before the tape end is masked (only already-occurred bools survive). Shorten the window or use `.until(K::X)`; check with `watt-rl outcome try`. |
| Job ledger reason `<outcome>: N labelled lockbox rows < 20 (not judged)` | Too few labels in the lockbox (the newest ~15% of the tape). Not a failure by itself; if every outcome is not judged the job rejects. More data or a denser `.at(..)`. |
| `no outcome has 20+ labelled lockbox rows` | Same, for all outcomes. |
| `N shard(s) of events: need at least 3 (train, val, lockbox)` | The tape spans too little time to split. Supply more history. |
| `WATT_API_KEY / WATT_API_KEY_FILE not set and ~/.config/watt/<service>.key not found` | Set one of them; the file name is per service (project name for `sync`, `watt-rl` for the CLI). |
| `missing R2 config \`WATT_R2_…\` (not in env or r2.env)` | Add the key to the env or `~/.config/watt/r2.env`. |
| `Mind::new` / `install` refuses the champion (shape or schema hash mismatch) | The event type or declarations changed since that champion trained: the spec (and `schema_hash`, see `watt-rl data`) differs. Sync the new spec and serve the champion trained on it. |
| `... is not a number field`, `quantiles ... increasing`, `needs a name` | Declaration errors, reported at spec time (`build_local`, `sync`, `spec`). |
| `rollback ... not supported by the control plane` | Expected: there is no rollback; a champion changes only via a lockbox eval. |
