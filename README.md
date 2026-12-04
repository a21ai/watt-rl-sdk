# `watt-rl-sdk`

Public Rust SDK for Area21 / Watt RL projects. The path is: `watt::Project` builder →
`ProjectSpec` + WT02 tape → `sync` (spec → manifest → sealed lockbox → `DatasetEvent`) →
Watt trains and evaluates in the job → `spec::decide` / `spec::bootstrap` → champion →
`Mind` inference. Design and contracts: [`docs/WATT_INTERFACE_PLAN.md`](docs/WATT_INTERFACE_PLAN.md).

- **`watt`**: the facade (`Project`, `#[derive(Event, Category)]`, `Mind`, `ledger`).
- **`watt-rl-sdk`**: zero-dependency core, `#![forbid(unsafe_code)]`: event schema + tokenizer,
  WT02 tape, `Mind` (0-alloc hot path over the `MinGRU` WRL6 and `DeltaNet` kernels),
  capabilities, `int8` embeddings, champion manifest.
- **`watt-train-schema`**: wire contract shared with Mission Control and `watt-train` (spec,
  outcomes, scoring, `decide`, planner, lockbox, `TrainJobSpec`, control-plane types).
- **`watt-client`**: `Project::sync`, R2 datasets and lockbox, control-plane client, champion
  watcher, train/embed/LLM clients, the `watt-rl` CLI.
- **`watt-derive`**, **`watt-alloc-count`** (0-alloc test harness), **`watt-meta`** (dogfood project).

```toml
watt = { git = "https://github.com/a21ai/watt-rl-sdk.git", tag = "<tag>" }
```
