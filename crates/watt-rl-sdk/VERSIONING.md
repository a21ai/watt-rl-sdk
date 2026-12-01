# `watt-rl-sdk` Versioning & Binary Compatibility Policy

## 1. Crate SemVer (`MAJOR.MINOR.PATCH`)
- **`PATCH` (`0.7.x`):** Bug fixes, SIMD/perf improvements, docs, internal refactors. **100% API and binary compatible.**
- **`MINOR` (`0.x.0`):** New additive APIs, new optional modules, new backward-compatible metadata footers (e.g. `WMD1`). **Never breaks existing binary weights or tapes.**
- **`MAJOR` (`x.0.0`):** Breaking Rust API changes only.

## 2. Binary Format Versioning Rule (Strict)
Binary magic headers (`WRL6`, `WT02`, `WRS1`, `WMD1`) are **decoupled from crate SemVer**:
1. **Do NOT bump a binary file format version** for non-breaking SDK upgrades, new Python trainers, or optional metadata additions.
2. **Only mint a new binary format magic** when an irreconcilable breaking tensor or record layout change is required.
3. **Backward-compatible decoding is mandatory:** Every new `watt-rl-sdk` release must continue reading all previously deployed binary formats (`WRL6`, raw PufferLib `.bin`, `WT02`, `WRS1`) cleanly so rolling-update pods never fail `/readyz` against existing PVCs.
4. **Non-breaking extensibility via trailing footers (`WMD1`):** Optional self-describing metadata (shape, `git_sha`, `val_score`, `dataset_hash`, `schema_hash`, SDK sub-version) is appended as a 56-byte trailing footer checked from EOF — older raw `.bin` / `.wrl6` readers ignore it or strip it cleanly, and new readers auto-detect exact shapes & verify `FeatureCodec::schema_hash()` without sidecar JSON files.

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
