# Watt training gaps vs the architecture guide (2026-12-04)

Spec: `docs/area21_rl_architecture_guide.md`. Checked against watt `origin/main`
(`product/fleet/crates/{train,gpu,mission-control}`, MC `bbdc6b7e`). The SDK side of every item
is on watt-rl-sdk `wip/next`. Items are ordered by impact. **Training freeze:** code and tests
only, no training jobs.

## P0: silently dropped fields (correctness)

1. **One shared TrainJob schema** (approved by Harrison). The new `watt-train-schema` crate in
   watt-rl-sdk is used by the SDK, MC and watt-train.
   - MC deserializes it with `deny_unknown_fields`, and watt-train's argv comes from one
     `to_cli_args()`.
   - This deletes MC's `V1TrainJobRequest` / `Wt02TrainConfig` / `PpoCabiTrainConfig` structs and
     its flag builder.
   - Defaults live only in watt-train. The SDK stops sending hidden 64 / lr 3e-4 / batch 256,
     which conflict with the CLI's 128 / 3e-3 / 64.
2. Fields the SDK sends that MC drops and watt-train doesn't implement:
   - **Middle-only looping:** `loop_start` / `loop_end`. Needs train flags plus the DeltaNet
     forward/backward over layers `[start, end) × loops` (wt02 and ppo-cabi), and safetensors
     metadata `loop_start` / `loop_end` / `loop_count` (the SDK loader already reads them).
   - **Short causal Conv1D:** `short_conv_k`. Needs a depthwise conv layer plus its gradient,
     GPU kernels (CUDA, Metal, WGSL), and safetensors tensors `layers.{l}.conv.{weight,bias}`.
   - **PLE:** `ple_vocab` / `ple_dim`. Needs a per-layer embedding table indexed by `tenant_id`,
     `proj` weights, the gradient, and safetensors tensors.
   - **Multimodal hMLP:** `mm_patch_dim`. Needs the 2-layer SiLU branch on the last `mm_dim`
     obs, plus safetensors tensors.
   - **Shared MoE expert:** `moe_shared_expert` (shared + routed MoE). Needs the shared-expert
     FFN added to the routed output, plus safetensors tensors.
   - **Until each lands:** the schema crate rejects that field (fail loudly), so nothing is
     dropped again.
3. Fields MC and watt-train accept that have no typed SDK field: `ssl_weight`, `quantiles`,
   `stateful`, `recency_decay`, `seq_len`, `kl_beta` / `clip_eps`. These are typed in the schema
   crate.

## P1: guide structures with no training path

4. **Sparse MoE FFN** (§5C): `--moe-experts` / `--moe-top-k` exist in `deltanet_ppo.rs`, and
   `gpu/src/moe.rs` has grouped-GEMM kernels.
   - **Verify** that `train-wt02` on CUDA and Metal actually runs MoE on the GPU (`train/src/gpu.rs`
     has 1 MoE reference) and not a CPU fallback.
   - Add a load-balancing auxiliary loss if it's missing.
5. **3:1 hybrid SWA** (§5D): `--attn-every` / `--attn-window` exist in `deltanet_ppo.rs`, with 0
   references in `train/src/gpu.rs`. **Verify** GPU training, and add a ring-buffer attention
   kernel if it's CPU-only. Export works through `deltanet-safetensors`; WRL6/WRL7 have no MoE or
   attention, by design.
6. **Discrete latent world model** (§3, structure 4): no VQ or categorical latent in
   `train-wt02`. Needs a codebook layer, a straight-through estimator or Gumbel-softmax, a
   commitment loss, and the codebook exported in safetensors. The SDK has `VqCodebook`; an
   exported codebook replaces its offline k-means fit.
7. **Frozen WM ensemble inside cartridges** (§2 stage 2): the SDK has `WorldModelEnv` /
   `WorldModelEnsembleEnv` (LCB reward). ppo-cabi needs a reference cartridge that loads K
   frozen safetensors WMs, an `--init-from`-style flag listing the WM paths (or packing them in
   the cartridge), and the eval/export of the trained policy as usual.
8. **Self-play / adversary** (§2 stage 2): the SDK has `OpponentPool` (Elo + PFSP). ppo-cabi has
   no opponent support. Needs a way to load N frozen opponent checkpoints into the cartridge,
   a per-episode opponent choice (PFSP), and win/loss results written back (`record_result`).
9. **Test-time adaptation** (§2 stage 3c): inference-only (`RuntimePolicy::warmup`). Training
   needs `stateful` / `seq_len` truncated BPTT, which exists; type it in the schema.

## P2: parked by plan (no action now)

10. Shared trunk + per-client stems (meta plan, track 2): multi-dataset `train-wt02` with
    per-domain stems and heads.
11. Meta-optimizer `P(beats champion)` (track 1): trains on the ledger + Elo history.
12. Continuous-time `dt` gating as a trunk primitive.

## Already end to end

`train-wt02` (MinGRU and DeltaNet), `--group-by-tenant`, `--pos-weight`, `--loops` (wt02, and
ppo-cabi DeltaNet since `05628c2e`), `--symlog-critic`, `--ssl-weight`, `--quantiles`, ppo-cabi
cartridges, lora-sft / grpo, and `.wt02.zst` shards. Exports are WRL6/WRL7 + WMD1 or
deltanet-safetensors, all loaded by `RuntimePolicy`.
