# Architecture guide → SDK gap list (2026-12-04)

Source: `docs/area21_rl_architecture_guide.md` (Harrison) plus the meta-model/trunk plan and
the self-operating-brain blueprint (`~/.area21/docs/`). Status is for `wip/next`. The "Train"
column checks whether watt-train `origin/main` (with Mission Control `bbdc6b7e`) can train the
structure end to end today.

| # | Structure (guide section) | SDK (inference / runtime) | Train end to end | Notes |
|---|---|---|---|---|
| 1 | Packed `.wt02.zst` shards (§1) | Built: `pack_wt02_zst_shards`, `Wt02DatasetBuilder` (sealed lockbox, PII hook, **leakage guard**) | Yes | |
| 2 | `train-wt02` + `--group-by-tenant` + `--pos-weight` (§1, mode A) | Built: typed fields | Yes | |
| 3 | `ppo-cabi` Rust cartridges (§1, mode B) | Built: `CartridgeEnv` / `CartridgeMultiEnv`, extra constructors, truncation | Yes | DeltaNet `--loops` fixed in `05628c2e` |
| 4 | `lora-sft` / `grpo` (§1, mode C) | Built: typed configs | Yes | Outside the RL runtime |
| 5 | MinGRU (WRL6), rung 1 (§3) | Built | Yes | |
| 6 | DeltaNet (WRL7 / safetensors), rung 2 (§3) | Built | Yes | |
| 7 | 3:1 hybrid DeltaNet + sliding-window attention (§5D), rung 3 | Built | Yes (`attn_every`, `attn_window`) | |
| 8 | Sparse MoE FFN top-1/top-2 (§5C), rung 4 | Built (routed + shared expert) | **Partial**: `moe_experts` / `moe_top_k` yes, `moe_shared_expert` **missing** in MC + train | |
| 9 | Fixed looped recurrence `T=2..4` (§5A) | Built | Yes (`--loops`) | |
| 10 | Adaptive-depth early exit (§5A) | Removed (Mind always ran a fixed tick); DeltaNet PonderNet halting kept (`step_halting`) | n/a (inference) | |
| 11 | `EnsemblePolicy` LCB (§5B) | Built | n/a | |
| 12 | Two-speed System 1 → System 2 (§1 [5], §5B) | **New**: `SurpriseGate` (std / LCB trigger + wake budget) | n/a | Was app-layer only |
| 13 | Beam / rollout search inside the WM ensemble (§2 stage 3b) | **New**: `WorldModelEnsembleEnv` + `plan_rollouts` (summed ensemble LCB) | n/a | `best_of_k_lookahead` (critic) already existed |
| 14 | DeltaNet fast-weight TTA: unroll recent history into `S` (§2 stage 3c) | **New**: `RuntimePolicy::warmup` (DeltaNet, MinGRU, multi-head) | n/a | Warmup was MinGRU-only |
| 15 | Frozen world model inside a cartridge (§2 stage 2) | **New**: `WorldModelEnv`; `WorldModelEnsembleEnv` with LCB reward ("prevents PPO exploiting one WM's hallucination") | **Partial**: works through the cartridge macros, no reference cartridge yet | |
| 16 | Adversary / self-play opponent (§2 stage 2) | **New**: `OpponentPool` (Elo + PFSP) | **Partial**: watt-train has no opponent-pool support; the cartridge must load opponents itself | |
| 17 | Discrete latent world model, categorical / VQ (§3, structure 4) | **New**: `VqCodebook` (k-means fit, nearest, snap) + `WorldModelEnv::with_codebook` | **Missing**: watt-train cannot learn a VQ / categorical latent; the codebook is fit offline | |
| 18 | Symlog / TwoHot critic | Built: `TwoHot`, DeltaNet critic | Yes (`--symlog-critic`) | |
| 19 | Middle-only looping, short Conv1D, PLE, multimodal hMLP (v0.9.5 frontier) | Built | **Missing**: `loop_start`/`loop_end`, `short_conv_k`, `ple_vocab`/`ple_dim`, `mm_patch_dim` are in neither MC nor train; the SDK sends them and **MC silently drops them** | Fix: shared TrainJob schema crate (approved) |
| 20 | SSL next-state head, quantiles, stateful, `seq_len` (meta plan) | **Partial**: no typed SDK fields (only `extra_args`) | Yes | Fix: shared schema crate |
| 21 | Sealed lockbox gate + lineage + Elo (§1 [4]) | Built: strict primary-head rule, live-path baseline, ledger v2, project Elo, leakage guard | n/a | |
| 22 | Continuous-time `dt` gating (meta plan) | **Missing** as a primitive (projects encode `dt` in obs) | Partial (trainer-side) | Parked in the plan |
| 23 | Meta-optimizer `P(beats champion)` (meta plan, track 1) | **Missing** (parked); ledger + Elo history is the training data | — | |
| 24 | Shared trunk + per-client stems (meta plan, track 2) | **Missing** (parked) | **Missing**: watt-train has no multi-dataset stem/head training | |
| 25 | Self-operating company tape (blueprint) | Primitives built: tape, `LiveDecisionRegistry`, `SurpriseGate`, invariants | — | Area21 OS is snoozed |

## What still needs watt-train / MC work (not SDK)

1. `moe_shared_expert`, `loop_start`/`loop_end`, `short_conv_k`, `ple_vocab`/`ple_dim`,
   `mm_patch_dim`: add the flags to watt-train and accept them in MC through the shared
   TrainJob schema with `deny_unknown_fields`. Until then the schema should **refuse** to send
   them.
2. A VQ / categorical latent head in `train-wt02` (structure 17).
3. A reference WM-ensemble cartridge plus opponent loading for self-play (15, 16): SDK side
   done, needs one example cartridge per vertical.
4. Parked by plan: meta-optimizer, shared trunk + stems, `dt` gating.
