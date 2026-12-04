# Area21 RL Stack & Scaling Architecture Guide

> A visual reference for how Area21's data tapes, Watt GPU trainers (`train-wt02`, `ppo-cabi`, `lora-sft`/`grpo`), neural backbones (`MinGRU`, `DeltaNet`, `Hybrid`, `Qwen3.5`), Rust Cartridges, Self-Play, and Test-Time Compute fit together — and how to scale intelligence while staying fast and small on CPU.

---

## 1. The Full Stack (Data → Watt GPU → Backbones/MoE/Hybrid → Cartridges → Prod Rust)

```text
  [1] RAW REALITY (Logs, Trades, VODs, POS, Calls, Agent Traces)
       │
       ▼  pack into 1-4 compressed shards (.wt02.zst / .cliptlpack.zst)
  [2] CLOUDFLARE R2  ──(5-20s parallel download)──►  [3] WATT GPU FLEET
                                                     (4090 CUDA + Mac Metal)
                                                          │
         ┌────────────────────────┬───────────────────────┴──────────────────────┐
         ▼                        ▼                                              ▼
  MODE A: `train-wt02`     MODE B: `ppo-cabi`                             MODE C: `lora-sft` / `grpo`
  (World Model / Preds     (Reinforcement Learning                        (LLM Code / Reasoning)
   + --group-by-tenant      inside a Rust Cartridge)                       └─► Qwen3.5-0.8B LoRA
   + --pos-weight)                │                                            + Verifier (cargo test)
         │                        │   ┌──────────────────────────────────┐
         │                        ├──►│  RUST CARTRIDGE (.dll/.so/.dylib)│
         │                        │   │  - Fast C-ABI env (10k-90k SPS!) │
         │                        │   │  - Market / Clip / Twetch / Watt │
         │                        │   │  - Optional: FROZEN WORLD MODEL  │
         │                        │   │  - Optional: ADVERSARY (SelfPlay)│
         │                        │   └──────────────────────────────────┘
         └───────────┬────────────┘
                     ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  THE NEURAL BRAIN (Shared across Mode A & Mode B — 1-5 MB, <1-2ms CPU!)   │
  │  ┌──────────────────────────────────────────────────────────────────────┐  │
  │  │ CORE:   MinGRU (1D state h)  OR  DeltaNet (2D fast-weight matrix S) │  │
  │  │ + MoE:  Optional Sparse MoE FFN (4-8 experts, Top-1/2 active = 0x   │  │
  │  │         extra CPU FLOPs, 4x-8x capacity across stores/regimes!)     │  │
  │  │ + ATTN: Optional 3:1 Hybrid (3x DeltaNet + 1x Sliding-Window Attn   │  │
  │  │         over fixed W=64..128 KV ring buffer = exact recent recall!) │  │
  │  └──────────────────────────────────────────────────────────────────────┘  │
  └──────────────────────────────────────┬─────────────────────────────────────┘
                                         ▼  Exported: WRL6 / WRL7 / safetensors
  [4] TEST-TIME COMPUTE (TTC) + SEALED LOCKBOX GATE (`watt-rl-sdk v0.9.4`)
      ├─ Fixed (`T=2..4`) & Adaptive-Depth Looping (`forward_adaptive`:
      │  T=1 on easy events, T=3..6 on high-surprise states!)
      ├─ `EnsemblePolicy` (K checkpoints -> mean, std, LCB = mean - B*std)
      │  + Beam / Rollout Search inside World Model (blocks hallucinations!)
      └─ Must beat Live Champion on unseen holdout -> PROMOTED / REJECTED
         (logged to ~/.area21/lineage/*.jsonl -> Grafana Elo)
                                         │
                                         ▼
  [5] PRODUCTION TWO-SPEED HIERARCHY (`watt-rl-sdk v0.9.4` — 0 allocs on CPU)
      ├─ SYSTEM 1 (<1ms, 24/7): RuntimePolicy / EnsemblePolicy handles 95%+
      │  of traffic directly on CPU with zero GPU/LLM cost.
      └─ SYSTEM 2 (only on high surprise / std spike): wakes Beam Search,
         Qwen3.5 / T3 deliberation, or human escalation.
```

---

## 2. How Cartridges + Self-Play + Test-Time Compute **Exceed** Training Data

Supervised learning (`train-wt02`) alone can only predict what happened in the past. Breaking past the historical ceiling takes 3 stages:

```text
  STAGE 1: WORLD MODEL (`train-wt02`, DeltaNet or MinGRU)
  Learn the physics of the domain from passive historical logs.
  (e.g. "If I drop a Treasure Box / cut a clip / change staffing -> what happens?")
                     │
                     │  Freeze 3-5 World Model checkpoints (Ensemble)
                     ▼
  STAGE 2: RUST CARTRIDGE (`ppo-cabi` — millions of counterfactual episodes!)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │  POLICY (Agent)  ──action──►  CARTRIDGE SIMULATOR                       │
  │        ▲                        ├─ Physics / Rules / Fees / Latency     │
  │        │                        ├─ Frozen World Model (predicts outcome)│
  │     reward                      └─ ADVERSARY (Self-Play opponent:       │
  │   (LCB: mean - B*std)               farmer bot / market-maker / chaos)  │
  │        └───────────────────────────┘                                    │
  └─────────────────────────────────────────────────────────────────────────┘
  * Why Ensemble LCB? Prevents PPO from exploiting single-WM hallucinations!
                     │
                     ▼
  STAGE 3: TEST-TIME COMPUTE (TTC) AT INFERENCE
  Instead of 1 blind forward pass:
    (a) Looped Recurrence (`--loops 2` train, `T=3..4` eval): brain "thinks"
        3-4 extra passes on the same observation before outputting an action.
    (b) Rollout / Beam Search: sample K=8..16 candidate action sequences,
        score them inside the World Model Ensemble, pick the highest LCB.
    (c) DeltaNet Fast-Weight TTA: unroll recent days/turns through `S` first.
```

---

## 3. Where Transformers Fit — The Memory & Scaling Ladder

Think of `MinGRU` → `DeltaNet` → **Hybrid (`DeltaNet` + Sparse Attention)** → **LLM (`Qwen3.5`)** as a smooth **memory-vs-compute ladder**, not a cliff:

```text
  RUNG  ARCHITECTURE               MEMORY TYPE              CPU COST     WHEN YOU NEED IT
  ────  ─────────────────────────  ───────────────────────  ───────────  ───────────────────────────────
  [1]   MinGRU (WRL6)              1D vector `h`            <0.1 ms      Ultra-fast reflexes, simple
        (fast exponential decay)   (fixed size O(1))                     turn gating, 65k-93k SPS RL

  [2]   DeltaNet (WRL7)            2D associative matrix S  <0.5 ms      Long-range patterns, multi-head
        (fast-weight key-value)    (fixed size O(1))                     forecasting, test-time adaptation

  [3]   3:1 Hybrid (NEXT RUNG!)    3x DeltaNet layers +     <1-2 ms      Exact needle-in-a-haystack
        DeltaNet + Sliding-Window  1x Sliding-Window Attn                recall over last W=64..128
        Attention (1-5 MB CPU)     (exact recent buffer)                 steps + infinite O(1) history

  [4]   Hybrid + Sparse MoE        Same + 4-8 tiny expert   <1-2 ms      4x-8x model capacity at the
        (Top-1 / Top-2 routing)    FFNs (only 1-2 active!)  (same FLOP!) EXACT SAME CPU latency (multi-
                                                                         store, multi-regime, multi-task)

  [5]   Two-Speed System 1 + 2     Rung 2-4 runs 24/7 (<1ms)             Open-ended language, code, or
        (DeltaNet + Qwen3.5/LLM)   wakes Qwen ONLY on                    complex multi-step reasoning
                                   high-surprise events                  (Rust Evolve, Area21 OS)
```

### Why You Rarely Need a Pure Transformer for Fast CPU RL
- A **pure Transformer** stores every single past step in a growing KV-cache (`O(N)` memory, `O(N²)` compute). Great for language/code, slow and memory-heavy for continuous real-time streams.
- Even frontier models (**Qwen3.5**, **Jamba**, **Zamba**) discovered the **3:1 Hybrid rule**: **3 layers of linear recurrence (`DeltaNet`) + 1 layer of Attention** gets ~99% of Transformer exact-recall quality at a fraction of the compute and memory.
- You only need **1 Attention layer** (usually Sliding-Window Attention over the last 64–128 events) when a task genuinely requires **exact comparison to a specific recent event** (e.g., matching a specific orderbook price level 40 ticks ago, or referencing an exact quote 30 seconds earlier in a VOD).

### 4 CPU-Fast Scaling Structures Beyond Plain MinGRU / DeltaNet
1. **3:1 Hybrid (`DeltaNet` + 1 Sliding-Window Attention Layer):** Adds exact short-term recall on top of `DeltaNet`'s infinite compressed `S` state while staying `1–5 MB` and `<2 ms` on CPU.
2. **Sparse Mixture of Experts (MoE) FFN:** Replace each layer's dense MLP with `4–8` small expert MLPs and route each event to **Top-1 or Top-2**. Gives **4×–8× more knowledge capacity** (different market regimes, different restaurant stores, different company streams) with **zero increase in CPU inference FLOPs**.
3. **Adaptive-Depth Looped Recurrence (`T=1..6`):** Keep the model tiny (`<2 MB`), run `T=1` pass on routine events, and dynamically loop `T=3..6` times when entropy/surprise is high. Scales intelligence with **thinking time**, not RAM.
4. **Discrete Latent World Models (Categorical / VQ States):** Compress continuous noisy observations into discrete latent "regimes/tokens" inside the World Model so multi-step Cartridge rollouts stay crisp instead of blurring out over long horizons.

---

## 4. Model Map Across All 8 Area21 Verticals

```text
  VERTICAL         STAGE 1 (World Model)    STAGE 2 (Cartridge / RL)      SCALING AXES
  ───────────────  ───────────────────────  ────────────────────────────  ─────────────────────────
  Clip RL          viral-world-model        clip-selector (`ppo-cabi`,    More VODs + T=3..4 TTC +
                   (ListNet WRL6)           timeline sim cartridge)       WM Beam Search / Dreamer

  Twetch RL        7-head 1.88M Backbone    treasure_box_composer         1.88M+ rows + Composer vs.
                   (NFT + Social WT02)      (`ppo-cabi` economy sim)      Farmer Self-Play + LCB

  Quant            (Next: DeltaNet          solana_micro_alpha (`ppo-     More ticks + Adversarial
                   orderbook WT02 WM)       cabi` orderbook replay sim)   Market-Maker Self-Play

  Shreddy's Tacos  DeltaNet 8h Forecasters  (Next: Staffing/Prep/Inv      Multi-store/cam tape +
                   (residualized WT02)      `ppo-cabi` ops cartridge)     DeltaNet TTA + Ops RL

  ASG Glass        4-Head Comms Backbone    asg-ppo-env (`ppo-cabi`       More threads + T=3 TTC +
                   (MinGRU/DeltaNet WT02)   multi-turn convo cartridge)   Adversarial Spammer Sim

  Area21 OS        6-Stream Company Tape    (Next: Shadow Ops + Chaos-    All company streams +
                   (DeltaNet WT02)          Monkey `ppo-cabi` cartridge)  2-Speed DeltaNet->T3 TTC

  Watt             (Next: Job runtime/VRAM  gpu_placement (`ppo-cabi`     Cluster traces + Workload
                   world model)             cluster scheduler cartridge)  Storm Self-Play + Lookahead

  Rust Evolve      Qwen3.5-0.8B Base        `lora-sft` + `grpo` inside    Best-of-N tree search +
  (OFF overnight)                           cargo test/bench verifier     real Criterion speedups
```

---

## 5. Inside Each CPU-Fast Scaling Structure (ASCII Wiring Diagrams)

### 5A. Fixed vs. Adaptive-Depth Looped Recurrence (Test-Time Compute)
*Status: Fixed `T=2..4` is **LIVE (`v0.9.3`)**; Adaptive Early-Exit ships in **`v0.9.4` tonight**.*

```text
  FIXED LOOPING (`--loops 2` train, `T=3` eval):
  obs_t ──► [ Brain (MinGRU / DeltaNet) ] ──► [ Same Weights ] ──► [ Same Weights ] ──► action
             pass 1 (rough guess)              pass 2 (refine)      pass 3 (final)

  ADAPTIVE-DEPTH EARLY-EXIT (`forward_adaptive`, v0.9.4):
  obs_t ──► [ Pass 1 ] ──► delta < eps? ──(YES: easy event!)──► EXIT FAST (0.1ms!)
                               │
                              (NO: high surprise / hard state!)
                               ▼
                           [ Pass 2 ] ──► delta < eps? ──(YES)──► EXIT (0.2ms)
                               │
                              (NO: still thinking...)
                               ▼
                           [ Pass 3..6 ] ──────────────────────► FINAL ACTION (0.5ms)

  * Same tiny <2 MB weights! Scales intelligence with THINKING TIME, not RAM.
```

---

### 5B. `EnsemblePolicy` (LCB) + Two-Speed Hierarchy (`System 1` → `System 2`)
*Status: App-layer Two-Speed is **LIVE**; `EnsemblePolicy` ships in **`v0.9.4` tonight**.*

```text
  EVERY EVENT (24/7, <1ms on CPU) — SYSTEM 1 (REFLEX + ANOMALY DETECTOR)
  obs_t ──┬──► [ Model 1 (DeltaNet/MinGRU) ] ──► pred_1 ──┐
          ├──► [ Model 2 (seed/arch B)     ] ──► pred_2 ──┼──► mean, std, LCB = mean - B*std
          └──► [ Model 3 (seed/arch C)     ] ──► pred_3 ──┘
                                                                 │
                    ┌────────────────────────────────────────────┴─────────────────────┐
                    ▼ (LOW std / routine event: 95%+ of traffic)                       ▼ (HIGH std / spike!)
             ACT OR LOG IMMEDIATELY (<1ms)                                      WAKE SYSTEM 2 (DELIBERATION)
             - Safe LCB action (blocks WM hallucinations!)                      - Beam / Rollout Search (K=16)
             - Zero LLM / GPU cost                                              - Tool-verified T3 / Qwen3.5
                                                                                - Human escalation if needed
```

---

### 5C. Sparse Mixture of Experts (MoE) FFN (Top-1 / Top-2 Routing)
*Status: **Additive Upgrade** (in progress on `watt-train` -> `v0.9.5`, default off = zero breaking changes).*

```text
  Standard Layer:   x ──► [ 1 Big Dense MLP ] ──► y   (100% of weights run every step)

  Sparse MoE Layer (`--moe-experts 8 --moe-top-k 2`):
                    ┌──► [ Tiny Router ] ──► picks Top-2 experts + weights (w1, w2)
                    │        │
  x (from DeltaNet)─┤        ▼  (ONLY 2 of 8 experts execute on CPU!)
                    │    ┌──────────┐  ┌──────────┐  ┌──────────┐       ┌──────────┐
                    ├───►│ Expert 1 │  │ Expert 2 │  │ Expert 3 │  ...  │ Expert 8 │
                    │    │ (Store A │  │ (Active! │  │ (Idle:   │       │ (Active! │
                    │    │  / idle) │  │  * w1)   │  │  0 FLOP) │       │  * w2)   │
                    │    └──────────┘  └────┬─────┘  └──────────┘       └────┬─────┘
                    │                       └──────────────┬─────────────────┘
                    └──────────── (+ residual) ────────────▼──► y

  * Result: 4x-8x MORE capacity (distinct stores, market regimes, company streams)
    at the EXACT SAME CPU inference FLOPs!
```

---

### 5D. 3:1 Hybrid (`3× DeltaNet` + `1× Sliding-Window Attention`)
*Status: **Additive Upgrade** (Priority 2 on `watt-train` -> `v0.9.5`, default off = zero breaking changes).*

```text
  obs_t ──► [ Layer 1: DeltaNet ]  (2D fast-weight state S_1 — infinite compressed history)
                  │
                  ▼
            [ Layer 2: DeltaNet ]  (2D fast-weight state S_2 — long-range patterns)
                  │
                  ▼
            [ Layer 3: DeltaNet ]  (2D fast-weight state S_3 — multi-head associative recall)
                  │
                  ▼
            [ Layer 4: SLIDING-WINDOW ATTENTION (W = 64..128 fixed ring buffer) ]
            ┌───────────────────────────────────────────────────────────────────┐
            │  KV Ring Buffer: [ k_{t-63}, ..., k_{t-2}, k_{t-1}, k_t ]         │
            │  - Fixed O(1) memory! Oldest slot overwritten each step (0 alloc) │
            │  - Exact needle-in-a-haystack lookup over the last 64-128 events  │
            └───────────────────────────────────────────────────────────────────┘
                  │
                  ▼
               Output Heads (1-5 MB total weights, <1-2ms on CPU!)

  * Same 3:1 ratio used by frontier Qwen3.5 / Jamba — shrunk to fit in CPU L2 cache!
```

---

## 6. Live Status & Upgrade Rollout Checklist

| Structure | Status | Where It Lives |
|---|---|---|
| Fixed Looped Recurrence (`T=2..4`) | **LIVE (`v0.9.3`)** | `watt-train` (`--loops`) + `watt-rl-sdk` |
| Native CUDA `DeltaNet` `ppo-cabi` (`10–20×`) + CUDA Graph `train-wt02` | **LIVE (OTA `30e93d357a41`)** | `watt-train` (all 3 platforms) |
| Adaptive-Depth Early-Exit (`forward_adaptive`) + `EnsemblePolicy` (LCB) | **Shipping Tonight (`v0.9.4`)** | `watt-rl-sdk` (100% additive) |
| `--group-by-tenant` + `--pos-weight` on `train-wt02` | **Ready for OTA (`df93dff7`)** | `watt-train` + `watt-rl-sdk v0.9.4` |
| Sparse MoE FFN (`--moe-experts N --moe-top-k K`) | **In Progress (Unified `v0.9.4`)** | `watt-train` + `watt-rl-sdk v0.9.4` |
| 3:1 Hybrid (`3× DeltaNet` + `1× Sliding-Window Attn`) | **In Progress (Unified `v0.9.4`)** | `watt-train` + `watt-rl-sdk v0.9.4` |

