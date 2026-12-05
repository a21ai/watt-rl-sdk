# `watt-rl-sdk` Versioning & Binary Compatibility Policy

## 1. Crate SemVer (`MAJOR.MINOR.PATCH`)
- **`PATCH` (`0.7.x`):** Bug fixes, SIMD/perf improvements, docs, internal refactors. **100% API and binary compatible.**
- **`MINOR` (`0.x.0`):** New APIs and modules, or a breaking change on the `0.x` line (a removed checkpoint format is announced in `CHANGELOG.md`).
- **`MAJOR` (`x.0.0`):** Breaking Rust API changes only.

## 2. Binary Formats
- **Checkpoints:** safetensors only (`__metadata__.arch` `mingru` or `deltanet`), each carrying its `input_schema`. Optional metadata keys are additive; unknown keys are ignored. The retired `WRL6` payload and `WMD1` footer are refused, with no fallback: re-export through the trainer.
- **Tapes:** `WT02` records, `WRS1` summaries. Mint a new magic only for an irreconcilable record layout change.

## 3. Distribution & Companion Crate Alignment
- Canonical git mirror: `gitlab.com/twetch/watt.git` (tagged `watt-rl-sdk-vX.Y.Z` for every release) + synced to `github.com/a21ai/watt.git`.
- Consuming Rust repos pin by SemVer tag (`tag = "watt-rl-sdk-v0.7.0"`) — no manual `vendor/` copy-pasting.
- Companion crates available in the same release tag: `watt-rl-sdk` (zero-dep), `watt-client` (`ureq` — wrap in `tokio::task::spawn_blocking` inside async Tokio servers), `watt-store`, and `watt-alloc-count` (`crates/alloc-count` for zero-alloc regression tests).
- **`rocksdb` version alignment (`watt-store`):** `watt-store`'s optional `rocksdb-backend` feature pins `rocksdb = "0.22"` (matching `mission-control`, `ow-api`, and `worth`) and is **off by default** so Windows and non-RocksDB builds compile cleanly. Workspaces enabling `rocksdb-backend` must align their `rocksdb` dependency to `0.22` (Cargo forbids two different `librocksdb-sys` versions with `links = "rocksdb"` in one graph).
- Sandbox images pre-bake the offline Cargo cache for `watt-rl-sdk` (pure Rust — no Python SDK dependency).

## 4. GitLab CI / Kaniko Private Git Fetch Snippet
Because `cargo`'s built-in `libgit2` does not honor GitLab `CI_JOB_TOKEN` redirects cleanly, add this 2-line setup in Dockerfiles / Kaniko / GitLab CI before `cargo build`:
```sh
export CARGO_NET_GIT_FETCH_WITH_CLI=true
git config --global url."https://gitlab-ci-token:${CI_JOB_TOKEN}@gitlab.com/".insteadOf "https://gitlab.com/"
```
The `twetch` GitLab group (`11234200`) is allowlisted on `gitlab.com/twetch/watt.git`, so every repo in the group can pin `tag = "watt-rl-sdk-v0.7.1"` with zero vendoring.
