# Watt minimal interface: build plan and contracts

Design: `~/.area21/docs/watt_minimal_interface.md` (Harrison-approved, 2026-12-04).
Baseline: `watt-rl-sdk` + `watt-client` src = **52,138 LOC** (wip/next `dc9f1d1`). Target ≈ 15k.

## Ownership

| Piece | Owner | Lives in |
|---|---|---|
| `#[derive(watt::Event)]`, `#[derive(watt::Category)]` (zero-dep proc macro) | SDK | `watt-derive` |
| Event schema, tokenizer (`encode` into a fixed slot), tape writer | SDK | `watt-rl-sdk::event` |
| Outcome DSL + the one outcome evaluator (labels), spec wire types, `decide` | SDK (schema) | `watt-train-schema::{spec, outcome}` |
| `Project::...sync()` (tape + spec to Watt) | SDK | `watt-client::project` |
| `Mind` (one runtime: handles, cached heads, `choose`, lock-free swap, report ring) | SDK | `watt-rl-sdk::mind` |
| `watt` researcher CLI | SDK | `watt-client` bin `watt` |
| Labels from tape + spec, derived heads/losses, SSL always on, **eval in the job** | Watt Training | `watt-train` |
| Job lifecycle: plan from spec, lockbox release after model hash, one ledger row per job, promote on strict beat, install, CLI APIs | Watt ops | Mission Control |

## Contracts

**C1. Event tape.** One WT02 record per event, written by `sync` in stream order:
- `tenant_id` = entity (fnv of the `#[watt(entity)]` value), `stream_id` = kind id, `ts_ms`;
- `features` = the derived slot: numbers as `symlog(x)`, enums one-hot (width = variant count);
- `emb` = the `#[watt(text)]` embedding;
- **no labels, no actions**: labels are computed from the tape by the outcome evaluator, so an
  outcome edit (`watt try`) needs no client rebuild.
- "Future" = later stream position within the entity (same-ms safe).

**C2. Spec** (`spec::ProjectSpec`, posted on every `sync`, versioned by content hash):
event schema (kinds, fields with type and slot, obs/emb width, schema hash), outcomes
(name + query), acts (name, choices, reward query), latency budget. Watt accepts only
planner-built jobs referencing a spec version.

**C3. Outcome semantics** (`outcome::evaluate`, the only label path): for event `i` of an
entity, a query looks only at events `j > i` of that entity:
- `occurs(kind[.where(field op v)]).within(d)` → bool; `.count()` → number;
- `value(field).sum()|mean()|last().over(d)` → number; `.until(kind)` / `.between(off, d)`;
- `act(name, choices, reward)` → per-choice reward of the choice taken (from the tape);
- events with no full window before the tape end are masked (never a false negative).
Value type derives head + loss + metric: bool → BCE / AUC; number → symlog quantile / MAE;
act → per-choice Q / mean return.

**C4. Eval in the job** (watt-train + MC): train → record model sha256 → MC releases the sealed
lockbox (and champion artifact) to that job only → score candidate, champion, live path with
the derived metric + LCB + leak guard (same forward as `Mind`) → `eval.json` → MC writes the
ledger rows of the job (every job, including failed/cancelled) → `spec::decide` (strict beat on
every outcome, LCB) → promote + install. No project-side eval, no manual promote.

## Milestones (SDK)

1. Schema: `spec`, `outcome` (DSL + evaluator + tests per shape), `decide`.
2. `watt-derive` + event schema/tokenizer + tape writer; `Project::sync`.
3. `Mind` (0-alloc hot path, alloc + latency CI gates).
4. ASG on the interface (branch), toy tests: bool, number, rank, act+sim+global.
5. CLI (`data, timeline, outcome try, try, backtest, sim, runs/compare, audit/relabel, status,
   rollback, bench`).
6. Delete: autoloop, sweep, lineage writers, promote variants, 5 engines → `Mind`, dataset
   builder, job runner, codecs/HeadSpec/Labeler, `OpsCapability` → `{id, write_flag, propose}`.
