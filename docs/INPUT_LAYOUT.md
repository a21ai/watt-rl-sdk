# Tape layout vs model input

A model reads its input **by field name**. The input is not the tape's slot layout. Adding,
removing or reordering event fields after a champion trained never breaks it. That covers a
label, a live baseline or a new input. The champion keeps serving, rescoring and teaching, and
its outputs stay bit-identical on the fields it knows.

Code: `watt_train_schema::input` (`InputSchema`, `ColumnMap`, `ObsMask`) and
`watt_rl_sdk::checkpoint_input_schema`. Tests: `crates/watt-rl-sdk/tests/input_layout.rs`
covers cases (a) to (c) and the legacy cases. `crates/watt-meta/tests/meta.rs` covers (d):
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

Loaders try these sources in order:

1. **Embedded in the checkpoint** (preferred; every new checkpoint):
   - safetensors: `__metadata__["input_schema"]` = `InputSchema::to_json()`. The key is
     `export::INPUT_SCHEMA`.
   - `WRL6`: a trailer after the payload and before the `WMD1` footer:
     `payload ++ json ++ u32 LE len(json) ++ b"WIS1"`. The magic is
     `export::INPUT_SCHEMA_TRAILER`. Write it with
     `watt_rl_sdk::append_input_trailer(&mut buf, &schema)`.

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
2. **The champion's own spec** (checkpoints written before the key): the spec of the
   champion's `spec_version`, via `GET /v1/projects/{p}/spec?version=..`. The champion manifest
   now carries `spec_version` (`ChampionManifest.spec_version`), so a watcher needs no ledger
   lookup. `EventSchema::input_schema_for(input_dim)` picks the layout:
   - `input_dim == input_schema().dim`: the packed layout.
   - `input_dim == events.obs_dim`: the **whole-slot layout** of checkpoints trained before
     this split. The same input fields sit at their tape slots, and target slots are columns
     nothing fills (always `0`, as the old `ObsMask` left them).
   - Any other width is an error that names both widths.

   When the spec has no target field, the packed and whole-slot layouts are the same.

The heads (names, kinds, act widths, quantile levels) still come from the champion's own spec.
Pass that spec to `Mind::new` even when the checkpoint embeds its input schema.

## Runtime API (this SDK)

```rust
Mind::new(serving: &ProjectSpec, champion_spec: &ProjectSpec, champion: &[u8], max_entities)
Mind::install(&self, champion_spec: &ProjectSpec, bytes: &[u8], loops: Option<u8>) // same heads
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
   - Get its input schema with `checkpoint_input_schema(bytes)?`.
   - If that returns `None`, fall back to
     `teacher_spec.events.input_schema_for(teacher_obs_dim)`.
   - Build `ColumnMap::new(&teacher_input, &tape_spec.events)` and its own
     `teacher_spec.obs_mask(&teacher_input)`.
   - Feed the teacher its own gathered input.

   This fixes "teacher reads 29-wide events, this tape has 31".
4. **Write into every checkpoint**: `__metadata__["input_schema"] = input_schema.to_json()`
   (or the `WIS1` trailer for `WRL6`). Keep `spec_version` in `eval.json` (`JobEval`) as today;
   Mission Control copies it into the champion manifest (`spec_version`) on promotion.
   `spec_version` alone is enough for loaders only for checkpoints written before the key.

## Contract for Mission Control

- Champion manifest: write `spec_version` (the promoted ledger row's).
- Rescore / eval-in-job: `champion_rescore(&champion_spec, ..)` is unchanged in shape. The
  champion now reads the candidate's lockbox by name, so a newer tape never breaks it.
- `meta_scores` / `ranker` take `champion_spec` (the Meta champion's own) after `spec`.

## Migration

- **No champion is re-exported.** Existing safetensors and `WRL6` checkpoints have no
  `input_schema`, so they load through their spec (step 2 above) by input width. One trained
  on the whole slot reads the whole-slot layout with target slots `0`. That is bit-identical
  to what it saw in training.
- New checkpoints embed their schema and are packed (no target columns).
- `ObsMask` changed: its `targets` field is gone (targets are not in the input).
  `ProjectSpec::obs_mask` takes the input schema the mask applies to.
- Specs: only specs whose fields gained `#[watt(target)]` change `version_id`. Here that is
  watt-meta, `b1a8f78c6a668ee7` → `db0dc64649a846d9`, with tape 35 slots and model input 27.
  Volta (`c4660af2badd7372`) and Ampere (`760f3a2166821524`) are unchanged: their target
  fields were already marked.
