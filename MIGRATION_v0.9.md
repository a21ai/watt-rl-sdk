# Migrating to `watt-rl-sdk` `v0.9.0` (Bitter-Lesson Release)

`v0.9.0` consolidates duplicate `v0.7`/`v0.8` abstractions into a cleaner, Bitter-Lesson-aligned surface while preserving **0 external normal dependencies** and `#![forbid(unsafe_code)]` on `watt-rl-sdk`.

## Breaking Changes & 1-Line Fixes

### 1. Unified GAT `CapabilityRegistry` & `OpsCapability` (`watt_rl_sdk::capability`)
- `BorrowedOpsCapability` and `BorrowedCapabilityRegistry` have been merged into **`OpsCapability<F: CtxFamily, State, P = String>`** and **`CapabilityRegistry<F: CtxFamily, State, P = String>`**.
- **Borrowed contexts** (e.g. `TapeContext<'a>`): implement `CtxFamily` and use `OpsCapability<MyCtxFamily, State>` + `CapabilityRegistry<MyCtxFamily, State>` directly.
- **Owned `'static` contexts**: wrap with the zero-boilerplate **`OwnedCtx<MyCtx>`** adapter:
  ```rust
  impl OpsCapability<OwnedCtx<MyCtx>, MyState> for MyCap {
      fn propose<'a>(&self, ctx: &MyCtx) -> Option<ProposedAction<String>> { ... }
  }
  let reg: CapabilityRegistry<OwnedCtx<MyCtx>, MyState> = CapabilityRegistry::new();
  ```

### 2. Unified `Wt02TrainConfig::continuous_head: ContinuousHeadSpec` (`watt_rl_sdk::train`)
- `continuous_head: bool` + `continuous_heads: Option<String>` are collapsed into one typed enum **`ContinuousHeadSpec`** (`None` | `All` | `Csv(String)`).
- Existing builders `.with_continuous_head(bool)` and `.with_continuous_heads(csv)` work unchanged!

### 3. Native `f32` Continuous Targets on `TapeRecord` (`watt_rl_sdk::tape`)
- `TapeRecord` now includes `pub cont_targets: Vec<f32>` (wire flag `record_flags::HAS_CONT_TARGETS = 1 << 8`, 100% backward-compatible with existing `.wt02` shards).
- Prefer the new zero-alloc **`TapeRecordBuilder::new(kind, ts_ms)...cont_targets(&[...]).encode_into(&mut buf)`** over the older positional `encode_record_slices*` helpers.

## New `v0.9.0` Capabilities
- **Architecture-agnostic `RuntimePolicy` + `ComputeBudget`** (`watt_rl_sdk::runtime`): swap between `WRL6` `MultiHeadPolicy`, `MinGruPolicy`, `WST1` `SetTransformer`, and `Q8 SetTransformer` via champion reload with zero caller rewrites.
- **`KnobSpec` Single Source of Truth + `CapabilityOutcomeLedger`** (`watt_rl_sdk::capability`): derive `OutputBound`, clamp `ActionKnob`, and populate `Wt02TrainConfig` head specs from one `KnobSpec` slice.
- **Schema-evolvable `ObservationFrame::encode_entity_tokens_into`** (`watt_rl_sdk::capability`): encode variable-length `(facts | knobs)` directly into `[n_tokens * token_dim]` entity tokens for `SetTransformer` / `RuntimePolicy::score_entities`.
- **Zero-dep Lockbox Metrics & Unified `LcbGate`** (`watt_rl_sdk::metrics`): `roc_auc`, `best_f_beta`, `confusion_at_threshold`, `trimmed_mean`, and paired/single-sample `LcbGate`.
  - **Precision note (`roc_auc`)**: `roc_auc` accumulates Mann–Whitney / Wilcoxon rank sums in `f64` and returns `f32`, which introduces at most `~2e-8` (`f64 -> f32`) truncation compared to a pure-`f64` implementation. Keep parity tolerances at `>= 1e-6` when migrating custom `f64` ROC-AUC evaluators.
- **Pure-Rust Ed25519 Cartridge Signing** (`watt_client::cabi_sign`): `sign_cabi_library(lib_path, key_path) -> Result<SignedCabiLib, String>` + typed `PpoCabiTrainConfig` (`anneal_lr`, `anneal_ent_coef`, `critic_warmup_updates`, `lib_sig`, `lib_pubkey`) and `LoraSftTrainConfig` / `GrpoTrainConfig` (`grad_accum`, `shuffle_seed`, `skip_samples`).
