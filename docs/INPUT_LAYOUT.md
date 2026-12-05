# Tape layout vs model input

A model reads its input **by field name**. The input is not the tape's slot layout. Adding,
removing or reordering event fields after a champion trained never breaks it. That covers a
label, a live baseline or a new input. The champion keeps serving, rescoring and teaching, and
its outputs stay bit-identical on the fields it knows.

Code: `watt_train_schema::input` (`InputSchema`, `ColumnMap`, `ObsMask`) and
`watt_rl_sdk::RuntimePolicy::from_bytes`. Tests: `crates/watt-rl-sdk/tests/input_layout.rs`
covers cases (a) to (c) and the refusals. `crates/watt-meta/tests/meta.rs` covers (d):
a Gen-2 champion on today's tape.

## Two layouts

| | Tape record (`EventSchema`) | Model input (`InputSchema`) |
|---|---|---|
| Fields | every field, at its `slot` | non-target, non-text fields only, packed from column 0 in field order |
| Width | `events.obs_dim` | `input_schema().dim` (the checkpoint's `obs_dim`) |
| `#[watt(target)]` fields (labels, live baselines, logged `p_<choice>`, propensities, `chosen`) | present (labels, live paths, IPS and teachers read them) | **no column**: adding one never widens a model |
| Text | `emb` side channel (`emb_dim`) | `emb_dim`: passed when the tape's width matches |
| Kinds | `stream_id` indexes the tape spec's `kinds` | `stream_id` indexes the model's own `kinds`, mapped by name |

Each input field uses the tape's encoding for its type (`InputField.encoding`):

- `number`: `symlog`, `sign(x)·ln(1+|x|)`, in 1 column.
- `bool`: `raw`, exactly `0.0` or `1.0`, in 1 column.
- `category`: `one_hot` over its `variants`, one column per variant.

A **missing** value is all `0`, exactly like an `Option`'s `None` on the tape. A value is
missing when the field is absent from the tape, has another type there, or is a variant the
tape lacks.

## The gather (zero-alloc)

```rust
let map = ColumnMap::new(&model_input, &tape_schema);  // once per (model, tape) pair
let kind = map.kind(record.stream_id)?;                // None: a kind the model never saw
map.gather(&record_features, &mut input[..map.dim()]); // per record, 0 allocations
mask.apply(&mut input, kind, global, act_mask);        // the act mask, on the input layout
```

- Each model column is filled from the tape slot of the field with the **same name, type and
  encoding**. Category columns map by **variant name**. Variants the model does not know are
  dropped; variants the tape lacks stay `0`.
- Fields the model has but the tape lacks stay `0` (missing). Tape fields the model does not
  know are ignored. A field marked as a target on the *tape* is still fed to a model whose own
  spec has it as an input, which keeps old champions bit-identical.
- Copies are coalesced into contiguous runs. For an identical layout, the gather is one
  `memcpy`.
- `ObsMask` (`ProjectSpec::obs_mask(&input)`) holds, per model kind, the input columns of the
  choice field(s) of each act deciding at that kind. It is applied when the checkpoint has
  `act_mask = "decision"`, on non-global events only. Target fields need no mask: they have no
  column.

## Where a checkpoint's input schema comes from

Every checkpoint embeds it: safetensors `__metadata__["input_schema"]` =
`InputSchema::to_json()` (the key is `export::INPUT_SCHEMA`). `RuntimePolicy::from_bytes(bytes,
expected_in_dim)` returns it with the policy. A checkpoint without it is refused
(`checkpoint has no embedded input_schema; re-export it through the trainer`); anything but
`mingru`/`deltanet` safetensors is refused (`unsupported checkpoint format: expected
safetensors`). There is no fallback to the spec.

JSON shape (strict; unknown keys are rejected; empty `variants` may be omitted):

```json
{"kinds":["Open","Close"],
 "fields":[{"name":"x","ty":"number","col":0,"width":1,"encoding":"symlog"},
           {"name":"c","ty":"category","col":1,"width":2,"variants":["Lo","Hi"],"encoding":"one_hot"}],
 "dim":3,"emb_dim":0}
```

`InputSchema::validate` checks the schema on load:
- every encoding matches its type;
- every width is 1, or the variant count for a category;
- every column is inside `dim`;
- names are unique.

The checkpoint's input width must equal `dim`.

The heads (names, kinds, act widths, quantile levels) still come from the champion's own spec.
Pass that spec to `Mind::new` even when the checkpoint embeds its input schema.

## Runtime API (this SDK)

```rust
Mind::new(serving: &ProjectSpec, champion_spec: &ProjectSpec, champion: &[u8], max_entities)
Mind::install(&self, champion_spec: &ProjectSpec, bytes: &[u8]) // same heads
RuntimePolicy::from_bytes(bytes, expected_in_dim) -> (RuntimePolicy, InputSchema)
champion_rescore(champion_spec, champion, candidate_spec, lockbox, text) // champion reads the candidate tape by name
meta_scores(spec, champion_spec, champion, ledger, model, candidates) / ranker(..)
watch_champion(mind, watcher, project, model, control, champion_spec: Fn(&ChampionManifest) -> Result<ProjectSpec, String>)
watt-rl predict|bench --champion DIR [--champion-spec spec.json] // default DIR/spec.json
```

- `serving` is the spec whose tape layout events are encoded in (the project's current one).
- `Mind::new` and `install` build the `ColumnMap` once per champion, from the serving tape to
  the champion's input.
- Every step encodes the event into a preallocated tape scratch, then gathers into the input
  buffer. The hot path still allocates nothing: the `mind_hotpath` release p99 gate runs in
  `scripts/invariants.sh`.
- An event of a kind the champion does not know is refused (`observe` returns `Err`) before any
  state moves. `rescore` counts such events as `unread`; the Meta shadow ranking skips them.

## Contract for `watt-train` (trainer side)

1. **The input schema of the spec it trains**: `spec.input_schema()`
   (`watt_train_schema::spec::ProjectSpec::input_schema`). Size the encoder from its `dim` (the
   checkpoint's `obs_dim`), not from `events.obs_dim`.
2. **Model inputs from tape records**:

   ```rust
   let input_schema = spec.input_schema();
   let map = ColumnMap::new(&input_schema, &tape_spec.events);
   let mask = spec.obs_mask(&input_schema);
   // per record:
   let kind = map.kind(rec.stream_id)?; // skip None
   map.gather(rec.features, &mut x);
   mask.apply(&mut x, kind, rec.is_global(), act_mask);
   // `kind` is the stream_id the model reads (and the tier input's one-hot)
   ```

   Labels, live baselines, propensities, `chosen` and teacher targets keep reading the
   **unmasked tape record** (`SlotEvent` over `tape_spec.events`), never `x`. `tape_spec` is
   the spec the tape was built with (normally the same spec).
3. **Teachers / distillation**: a teacher checkpoint is a model like any other.
   - Get its input schema with `RuntimePolicy::from_bytes(bytes, 0)?.1`; a teacher without one
     is refused (no fallback).
   - Build `ColumnMap::new(&teacher_input, &tape_spec.events)` and its own
     `teacher_spec.obs_mask(&teacher_input)`.
   - Feed the teacher its own gathered input.

   This fixes "teacher reads 29-wide events, this tape has 31".
4. **Write into every checkpoint**: `__metadata__["input_schema"] = input_schema.to_json()`
   (`MultiHeadPolicy::to_safetensors_bytes(&input_schema)`). Keep `spec_version` in `eval.json` (`JobEval`) as today;
   Mission Control copies it into the champion manifest (`spec_version`) on promotion.

## Contract for Mission Control

- Champion manifest: write `spec_version` (the promoted ledger row's).
- Rescore / eval-in-job: `champion_rescore(&champion_spec, ..)` is unchanged in shape. The
  champion now reads the candidate's lockbox by name, so a newer tape never breaks it.
- `meta_scores` / `ranker` take `champion_spec` (the Meta champion's own) after `spec`.

## Migration

- Checkpoints without an embedded `input_schema` (and every `WRL6` one) no longer load:
  re-export them through the trainer. The spec fallback and the whole-slot layout are gone.
- Checkpoints embed their schema and are packed (no target columns).
- `ObsMask` changed: its `targets` field is gone (targets are not in the input).
  `ProjectSpec::obs_mask` takes the input schema the mask applies to.
- Specs: only specs whose fields gained `#[watt(target)]` change `version_id`. Here that is
  watt-meta, `b1a8f78c6a668ee7` → `db0dc64649a846d9`, with tape 35 slots and model input 27.
  Volta (`c4660af2badd7372`) and Ampere (`760f3a2166821524`) are unchanged: their target
  fields were already marked.
