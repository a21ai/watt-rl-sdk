# Derived features in the project file (scoping)

Status: scoping only, no code. Owner decision needed before building.

## Problem

Hosts hand-precompute some event fields before writing rows. On the fleet tape, every
`JobOffer` row repeats the job's facts (`ask_memory_mib`, `ask_disk_gib`, `gpu_want`, `yields`,
`native`, `arch`) and the node's (`gpu`, `serving`), plus `dataset_warm`, because a rank head
scores each candidate from its own row and a query reads one entity's stream. `JobEnded` is
written twice (job and pair) for the same reason. Each copy is host code that must match at
tape-build time and at serve time. Today nothing checks that it does.

## Bitter-lesson rule

Prefer raw facts plus a learned model over hand features. A derived column is allowed only when
it is pure data plumbing: a join or copy of a raw fact already on the tape (last value of field
`f` on entity `e`), never a formula that encodes a judgement (ratios, thresholds, scores). If
the model could learn it from the raw facts once they are on the same stream, it is plumbing.
If it needs domain knowledge to write, it is a hand rule and stays out.

## Proposal

A project crate declares derived columns next to its events, and they are compiled into the
spec as data:

```text
.derive("ask_memory_mib", on(Kind::JobOffer), last("ask_memory_mib").of(job_of("pair")))
```

- **Where it lives:** a new `derived` list on `ProjectSpec` (wire object: target field, kind,
  op, source field, key). It changes the spec version. `watt-rl spec check` refuses it against
  a trainer whose capability stamp lacks `spec.derived`, as it does `spec.explore_eps` today.
- **One definition, two call sites:** the tape builder (`build_rows_local`, `sync_rows`) and
  `watt::serve::Server::observe_row` both run the same `derive(&spec, &mut state, &mut row)`
  step after `parse_row`. The state is a bounded per-key table of last values. The host writes
  raw rows only.
- **Precedence:** a value the row already carries wins. Existing hosts keep working, and their
  copies can be removed one at a time.

## Minimal op set

| Op | Meaning |
| --- | --- |
| `last(field).of(key)` | the latest value of `field` seen on the entity named by `key` (copy or join) |
| `key` mappers | `self`, `group`, `part(i)` of a composite id (`pair` `j1@n1` → job `j1` / node `n1`) |
| `mirror(kind).to(key)` | re-emit an event onto a related entity's stream (replaces double writes such as `JobEnded`) |
| `age(field).of(key)` | ms since that value was set: a raw timing fact, not a heuristic |

No arithmetic, no conditionals, no aggregates beyond what outcome queries already do.

## What would move (fleet)

- `JobOffer`: the job facts (`ask_*`, `gpu_want`, `yields`, `native`, `arch`) become
  `last(..).of(part(0))`; the node facts (`gpu`, `serving`) become `last(..).of(part(1))`.
- `JobEnded` on the pair becomes `mirror(JobEnded).to(pair)`.
- `dataset_warm` moves only if the host emits a raw "dataset cached on node" event; it then
  becomes `age`/`last` of that event. As a host-side judgement it stays a raw field.

## Risks

- **Train/serve skew.** This is the main risk and the reason for the single definition. The
  join state must evolve identically in both paths. Mitigations: one function called by both,
  a test that builds a tape and replays the same rows through `Server`, asserting identical
  encoded inputs, and a spec-version bump on any change.
- **Ordering.** A join reads "latest as of this row", so out-of-order rows give different
  values. The tape builder sorts by `ts_ms`, so serve must be fed in time order too. Document
  it and refuse rows older than a key's watermark.
- **Memory.** The per-key state is bounded with the same `max_entities` as `Mind`, with LRU
  eviction. An evicted key yields a missing value, which the model already sees as absent.
- **Scope creep.** Requests for "just one ratio" are hand features. The op set is closed.
  Adding to it needs an owner decision.

## Estimate

About 4 to 6 days: spec wire object, check and capability stamp (1 day); the derive step and
bounded state (1 to 2 days); wiring into the rows sync and `Server` (0.5 day); a skew test plus
fleet migration of `JobOffer` and `JobEnded`, with spec re-pin and tape-equivalence tests
(1.5 to 2 days). Roughly 300 SDK source lines.
