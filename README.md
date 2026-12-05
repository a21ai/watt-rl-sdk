# `watt-rl-sdk`

Write a Watt project in ~40 lines of Rust: derive your event type, declare what you want
predicted or decided, `sync`, then `watt-rl train`. Watt labels the tape, trains, scores on a
sealed lockbox and promotes. You serve the champion with `Mind`. There are no hyperparameters on the project side.

**Full walkthrough: [docs/QUICKSTART.md](docs/QUICKSTART.md).**

**Agents: run `watt-rl`; never build it yourself.** Every agent shares one install (`watt-rl --version` shows the build; `watt-rl self-update` moves to the newest). No per-project setup: one key at `~/.config/watt/watt-rl.key`.

## Start from zero: `watt-rl init`

```sh
watt-rl init my-project && cd my-project   # crate, events, one outcome, sample data, a label test
cargo test                                 # every head labels, offline
cargo run -- --local data/events.json tape && watt-rl relabel --tape tape --spec tape/spec.json
```

## 1. Depend on the facade

```toml
[dependencies]
watt = { git = "https://github.com/a21ai/watt-rl-sdk.git" }   # pin a `rev` in production
watt-client = { git = "https://github.com/a21ai/watt-rl-sdk.git" }  # only to hot-reload champions
```

## 2. Define events and the project (`src/lib.rs`)

```rust
use watt::{hours, ms, occurs, value, Category, Event, Project};

#[derive(Clone, Copy, Debug, PartialEq, Category)]
pub enum Kind { Inbound, Outbound, JobBooked }

#[derive(Clone, Copy, Debug, PartialEq, Category)]
pub enum Channel { Sms, Call }

#[derive(Debug, Event)]
pub struct Msg {
    #[watt(entity)] pub thread: u64,  // one memory per entity
    #[watt(ts)]     pub ts_ms: i64,
    #[watt(kind)]   pub kind: Kind,
    pub amount: f32,                  // number  -> symlog slot
    pub channel: Channel,             // category -> one-hot
    pub urgent: Option<bool>,
}

pub fn project(rows: &[Msg]) -> Project<&[Msg]> {
    Project::new("acme-alerts", "Alert")
        .events(rows)
        .outcome("booked_4h",
            occurs(Kind::JobBooked).within(hours(4)).at(Kind::Inbound).unless(Kind::Outbound))
        .outcome("spend_24h",
            value("amount").sum().over(hours(24)).quantiles(&[0.1, 0.5, 0.9]))
        .latency(ms(5))
}
```

## 3. The binary is one line (`src/main.rs`)

```rust
fn main() -> Result<(), String> {
    watt::main(acme_alerts::project, acme_alerts::fetch, acme_alerts::load)
}
```

`fetch()` returns your production events, `load(path)` reads a file for offline builds
(see the quickstart for both).

```sh
acme-alerts --local events.json ./tape   # offline: "864 records, spec 5c1d185ae786f2ec"
acme-alerts                              # sync:    "dataset <version>" (records data only)
watt-rl train acme-alerts                # the one way training starts; prints job ids
watt-rl runs acme-alerts                 # follow them
```

## 4. Configure (sync and the CLI)

| What | Where |
|---|---|
| API key | One key for everything (sync and every `watt-rl` command): `WATT_API_KEY` → `WATT_API_KEY_FILE` → `~/.config/watt/watt-rl.key`. `train`/`try`/`rollback` need `ml_operator` on it (ops set it via `/v1/keys/ml-operator`; `WATT_OPERATOR_KEY` optionally overrides the key for those three). Keys are minted by ops: ask ops. |
| R2 content store | `WATT_R2_ENDPOINT`, `WATT_R2_BUCKET`, `WATT_R2_ACCESS_KEY_ID`, `WATT_R2_SECRET_ACCESS_KEY` in the env or in `~/.config/watt/r2.env` |
| Watt URL | `WATT_BASE_URL` (default `https://watt.area21.io`) |

## 5. Read results

```sh
cargo install --git https://github.com/a21ai/watt-rl-sdk.git watt-client --bin watt-rl
watt-rl runs acme-alerts            # ledger: verdict, score, why a job failed
watt-rl relabel --tape ./tape --spec ./tape/spec.json   # labels per head, offline; warns on a
                                                        # head with 0 labels or one class
watt-rl --help                      # every command
```

A champion changes **only** when a job's sealed-lockbox eval strictly beats the incumbent on
every judged outcome (≥ 20 labelled lockbox rows), with no suspected leak and a positive
LCB (else *Hold*). The first champion of a project is bootstrapped from the best candidate.

## 6. Serve with `Mind`

```rust
// `spec`: today's (events are encoded in it); `champion_spec`: the one the champion trained
// on. The champion reads events by field name (docs/INPUT_LAYOUT.md).
let mind = watt::Mind::new(&spec, &champion_spec, &champion_bytes, 65_536)?;
let booked = mind.head("booked_4h").unwrap();      // resolve once
mind.observe(&row)?;                               // ~3 µs p50, 0 allocs
let p = mind.p(booked, row.thread);                // ~8 ns cache read
```

`observe` p99 ≈ 4 µs, `p` / `choose` ≈ 10 ns, 0 allocations per op (H=64 MinGRU, release).

## Crates

| Crate | What a project uses it for |
|---|---|
| `watt` | The facade: `Event`/`Category` derives, `Project`, outcome builders, `main`, `Mind` |
| `watt-client` | `watt-rl` CLI, champion hot reload (`mind_sync::watch_champion`) |
| `watt-meta` | The smallest real project (Watt's own meta-optimizer over the training ledger) |
| `watt-rl-sdk`, `watt-train-schema`, `watt-derive` | Internals behind the facade |

Design contracts: `docs/WATT_INTERFACE_PLAN.md`.
