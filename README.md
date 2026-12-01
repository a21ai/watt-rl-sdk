# `watt-rl-sdk`

Canonical public Rust SDK mirror for Area21 / Watt RL workloads (zero credentials required for `cargo build` / Docker / Kaniko / CI):

- **`watt-rl-sdk`** (`v0.7.1`): Strictly zero-dependency (`default = []`, optional `serde`), `#![forbid(unsafe_code)]`, zero-alloc PufferLib 4.0 `MinGruPolicy` (`forward_step`, `forward_batch_4`) & `MultiHeadPolicy`, 16-wide SIMD `Int8Index` / `top_k_cosine_i8_pre_flat`, `FeatureCodec` + non-breaking 56B `WMD1` footer, `warmup_from_tape`, `head_continuous_guarded`, `WT02` tape, `AutoLoopScheduler`, and branchless math.
- **`watt-client`** (`v0.7.1`): Minimal `ureq`-based Watt API client (`WattConfig`, `WattEmbedClient`, `WattLlmClient`, `WattSandboxClient`, `HotPolicy<P>`, and Cloudflare R2 S3v4 `DatasetCache`).
- **`watt-store`** (`v0.7.1`): Canonical column families (`CF_TAPE`, `CF_RL_STATE`, `CF_SHADOW`), `RocksTuning`, `MemoryKvStore`, and version-agnostic `rocksdb_options!` / `rocksdb_cf_options!` / `define_rocks_tape_store!` macros (`rocksdb 0.22 / 0.23 / 0.24`).
- **`watt-alloc-count`**: Zero-allocation test harness (`CountingAlloc`, `count_allocs`).

## Usage (`Cargo.toml`)
```toml
watt-rl-sdk = { git = "https://github.com/a21ai/watt-rl-sdk.git", tag = "v0.7.1" }
watt-client = { git = "https://github.com/a21ai/watt-rl-sdk.git", tag = "v0.7.1" }
watt-store  = { git = "https://github.com/a21ai/watt-rl-sdk.git", tag = "v0.7.1" }
```
