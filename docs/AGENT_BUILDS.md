# Fast builds in fresh agent worktrees

A fresh worktree that depends on `watt-rl-sdk` and `rocksdb` can spend 30+ minutes compiling
`librocksdb-sys` (C++) on a loaded build box. Three things keep that bounded.

1. **sccache (already global on aspen-004).** `~/.cargo/config.toml` sets
   `rustc-wrapper = "/opt/homebrew/bin/sccache"` with a 60 GB cache. It caches the C/C++
   objects inside `librocksdb-sys` across worktrees once they have been built once. Check it
   with `sccache --show-stats`.

2. **One target dir per repo, shared by all its worktrees.** Cargo rebuilds everything per
   `target/`. Point every worktree of a repo at one directory:

   ```bash
   export CARGO_TARGET_DIR="$HOME/.cache/cargo-target/<repo-name>"
   ```

   Worktrees on different branches still share most unchanged dependency builds, including
   `librocksdb-sys`. Run only one cargo build per target dir at a time; cargo locks it.

3. **Optional: link a prebuilt RocksDB.** `librocksdb-sys` skips its C++ build when
   `ROCKSDB_LIB_DIR` is set. Homebrew ships RocksDB (`brew install rocksdb snappy lz4 zstd`);
   on aspen-004 it is currently **11.8.1**:

   ```bash
   export ROCKSDB_LIB_DIR=/opt/homebrew/opt/rocksdb/lib
   export SNAPPY_LIB_DIR=/opt/homebrew/opt/snappy/lib
   ```

   Check that the version matches what your `rocksdb` crate expects before relying on it, and
   never use it for release artifacts that ship to Linux nodes.

Fleet build rules still apply: at most one cargo build at a time, with `-j 4`.
