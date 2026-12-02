//! Canonical Watt RL storage presets (`v0.7.0`):
//! - Standard column family names (`CF_TAPE`, `CF_RL_STATE`, `CF_SHADOW`) shared
//!   across ASG, Shreddy's, Twetch, Worth, Clip RL, Quant, and OW API.
//! - Zero-dependency in-memory / file-backed `TapeKvStore` implementation for tests
//!   and lightweight tools.
//! - Optional `rocksdb-backend` feature with canonical 10-bit Bloom filter, LRU block
//!   cache, prefix extractor, and LZ4/Zstd tuning so services don't duplicate RocksDB
//!   boilerplate.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::{Mutex, RwLock};
use watt_rl_sdk::{TapeKey, TapeKvStore};

/// Standard RocksDB / KV column family names across all Watt RL verticals.
pub const CF_TAPE: &str = "rl_tape";
pub const CF_RL_STATE: &str = "rl_state";
pub const CF_SHADOW: &str = "rl_shadow";

/// Canonical key in [`CF_RL_STATE`] persisting the monotonic 8-byte LE `u64` tape sequence counter.
pub const META_TAPE_SEQ_KEY: &[u8] = b"meta:tape_seq";

/// Restart-safe monotonic tape sequence counter persisted in [`CF_RL_STATE`] (`meta:tape_seq`).
///
/// Because [`TapeKey::from_ts_ms`] truncates `ts_ms` to `YYYYMMDD`, restarting a process with
/// `seq = 1` silently overwrites same-day [`CF_TAPE`] records. `PersistedTapeSeq` loads the
/// last persisted sequence from `CF_RL_STATE` on startup and persists every increment so
/// same-day restarts never collide.
#[derive(Debug)]
pub struct PersistedTapeSeq {
    key: Vec<u8>,
    seq: Mutex<u64>,
}

impl PersistedTapeSeq {
    /// Load (or initialize to `0`) the monotonic sequence counter at [`META_TAPE_SEQ_KEY`]
    /// from `state_store` (typically [`CF_RL_STATE`]).
    pub fn load<S: TapeKvStore>(state_store: &S) -> Result<Self, S::Error> {
        Self::load_with_key(state_store, META_TAPE_SEQ_KEY)
    }

    /// Load (or initialize to `0`) a monotonic sequence counter at a custom `key` in `state_store`.
    pub fn load_with_key<S: TapeKvStore>(
        state_store: &S,
        key: impl Into<Vec<u8>>,
    ) -> Result<Self, S::Error> {
        let key = key.into();
        let initial = match state_store.get(&key)? {
            Some(bytes) if bytes.len() >= 8 => u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
            _ => 0,
        };
        Ok(Self {
            key,
            seq: Mutex::new(initial),
        })
    }

    /// Return the most recently allocated sequence number (`0` if none allocated yet).
    #[must_use]
    pub fn current(&self) -> u64 {
        self.seq.lock().map(|g| *g).unwrap_or(0)
    }

    /// Increment the sequence counter, persist it to `state_store`, and return the new `seq >= 1`.
    pub fn next_seq<S: TapeKvStore>(&self, state_store: &S) -> Result<u64, S::Error> {
        let mut guard = self.seq.lock().unwrap_or_else(|e| e.into_inner());
        let next = guard.saturating_add(1);
        state_store.put(&self.key, &next.to_le_bytes())?;
        *guard = next;
        Ok(next)
    }

    /// Reserve a contiguous block of `count` sequence numbers `[start, start + count)` with a
    /// single write to `state_store`, returning `start` (`>= 1`). Returns `current() + 1`
    /// without writing when `count == 0`.
    pub fn reserve_batch<S: TapeKvStore>(
        &self,
        state_store: &S,
        count: u64,
    ) -> Result<u64, S::Error> {
        let mut guard = self.seq.lock().unwrap_or_else(|e| e.into_inner());
        let start = guard.saturating_add(1);
        if count == 0 {
            return Ok(start);
        }
        let end = guard.saturating_add(count);
        state_store.put(&self.key, &end.to_le_bytes())?;
        *guard = end;
        Ok(start)
    }

    /// Convenience helper: allocate & persist the next sequence number and build a collision-free
    /// [`TapeKey`] for `ts_ms`.
    pub fn next_tape_key<S: TapeKvStore>(
        &self,
        state_store: &S,
        ts_ms: i64,
    ) -> Result<TapeKey, S::Error> {
        let seq = self.next_seq(state_store)?;
        Ok(TapeKey::from_ts_ms(ts_ms, seq))
    }
}

/// Canonical RocksDB tuning profile (matches Twetch, ASG, Shreddy's, Worth, Quant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RocksTuning {
    pub block_cache_mib: usize,
    pub bloom_bits_per_key: i32,
    pub write_buffer_mib: usize,
    pub max_background_jobs: i32,
    /// Enable RocksDB pipelined writes for higher concurrent write throughput.
    pub pipelined_write: bool,
    /// Use Zstd compression on the bottommost level for cold historical tapes.
    pub bottommost_zstd: bool,
    /// Pin L0 Bloom filters & index blocks in the LRU block cache.
    pub pin_l0_filters: bool,
}

impl Default for RocksTuning {
    fn default() -> Self {
        Self {
            block_cache_mib: 64,
            bloom_bits_per_key: 10,
            write_buffer_mib: 32,
            max_background_jobs: 4,
            pipelined_write: false,
            bottommost_zstd: false,
            pin_l0_filters: true,
        }
    }
}

/// Thread-safe ordered in-memory [`TapeKvStore`] for tests and ephemeral workers.
#[derive(Debug, Default)]
pub struct MemoryKvStore {
    map: RwLock<BTreeMap<Vec<u8>, Vec<u8>>>,
}

impl MemoryKvStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a batch of `(key, value)` pairs under a single write lock.
    pub fn put_batch(&self, entries: &[(&[u8], &[u8])]) -> Result<(), String> {
        let mut g = self.map.write().map_err(|_| "lock poisoned".to_string())?;
        for &(k, v) in entries {
            g.insert(k.to_vec(), v.to_vec());
        }
        Ok(())
    }

    /// Zero-allocation prefix scan visitor (`0` heap allocs): invokes `visit(key, val)` for up to
    /// `limit` matching entries (stop early by returning `false`).
    pub fn scan_prefix_with<F>(&self, prefix: &[u8], limit: usize, mut visit: F) -> Result<usize, String>
    where
        F: FnMut(&[u8], &[u8]) -> bool,
    {
        let g = self.map.read().map_err(|_| "lock poisoned".to_string())?;
        let mut count = 0usize;
        for (k, v) in g.range::<[u8], _>((Bound::Included(prefix), Bound::Unbounded)) {
            if !k.starts_with(prefix) || count >= limit {
                break;
            }
            count += 1;
            if !visit(k, v) {
                break;
            }
        }
        Ok(count)
    }

    /// Atomically increment & persist [`META_TAPE_SEQ_KEY`] and return a collision-free
    /// [`TapeKey`] for `ts_ms` (restart-safe on same-day timestamps).
    pub fn next_tape_key(&self, ts_ms: i64) -> Result<TapeKey, String> {
        let mut g = self.map.write().map_err(|_| "lock poisoned".to_string())?;
        let cur = g
            .get(META_TAPE_SEQ_KEY)
            .filter(|b| b.len() >= 8)
            .map_or(0u64, |b| {
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            });
        let next = cur.saturating_add(1);
        g.insert(META_TAPE_SEQ_KEY.to_vec(), next.to_le_bytes().to_vec());
        Ok(TapeKey::from_ts_ms(ts_ms, next))
    }
}

impl TapeKvStore for MemoryKvStore {
    type Error = String;

    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, Self::Error> {
        let g = self.map.read().map_err(|_| "lock poisoned".to_string())?;
        Ok(g.get(key).cloned())
    }

    fn put(&self, key: &[u8], val: &[u8]) -> Result<(), Self::Error> {
        let mut g = self.map.write().map_err(|_| "lock poisoned".to_string())?;
        g.insert(key.to_vec(), val.to_vec());
        Ok(())
    }

    fn delete(&self, key: &[u8]) -> Result<(), Self::Error> {
        let mut g = self.map.write().map_err(|_| "lock poisoned".to_string())?;
        g.remove(key);
        Ok(())
    }

    fn scan_prefix(
        &self,
        prefix: &[u8],
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>, Self::Error> {
        let g = self.map.read().map_err(|_| "lock poisoned".to_string())?;
        let mut out = Vec::with_capacity(limit.min(g.len()));
        for (k, v) in g.range::<[u8], _>((Bound::Included(prefix), Bound::Unbounded)) {
            if !k.starts_with(prefix) || out.len() >= limit {
                break;
            }
            out.push((k.clone(), v.clone()));
        }
        Ok(out)
    }
}

/// Build canonical `rocksdb::Options` from a [`RocksTuning`] against the caller's
/// own `rocksdb` crate (`0.22`, `0.23`, or `0.24`) with **zero `librocksdb-sys`
/// link conflicts** across workspaces:
///
/// ```ignore
/// let opts = watt_store::rocksdb_options!(rocksdb, watt_store::RocksTuning::default());
/// ```
#[macro_export]
macro_rules! rocksdb_options {
    ($rocksdb:ident, $tuning:expr) => {{
        let tuning: $crate::RocksTuning = $tuning;
        let mut opts = $rocksdb::Options::default();
        opts.create_if_missing(true);
        opts.create_missing_column_families(true);
        opts.set_max_background_jobs(tuning.max_background_jobs);
        opts.set_write_buffer_size(tuning.write_buffer_mib * 1024 * 1024);
        opts.set_compression_type($rocksdb::DBCompressionType::Lz4);
        if tuning.pipelined_write {
            opts.set_enable_pipelined_write(true);
        }
        if tuning.bottommost_zstd {
            opts.set_bottommost_compression_type($rocksdb::DBCompressionType::Zstd);
        }
        let mut bbo = $rocksdb::BlockBasedOptions::default();
        let cache = $rocksdb::Cache::new_lru_cache(tuning.block_cache_mib * 1024 * 1024);
        bbo.set_block_cache(&cache);
        bbo.set_bloom_filter(f64::from(tuning.bloom_bits_per_key), false);
        if tuning.pin_l0_filters {
            bbo.set_pin_l0_filter_and_index_blocks_in_cache(true);
        }
        opts.set_block_based_table_factory(&bbo);
        opts
    }};
}

/// Build per-column-family `rocksdb::Options` sharing a caller-owned `&rocksdb::Cache`
/// (works across `rocksdb 0.22 / 0.23 / 0.24` with zero `librocksdb-sys` link conflicts).
#[macro_export]
macro_rules! rocksdb_cf_options {
    ($rocksdb:ident, $shared_cache:expr, $tuning:expr) => {{
        let tuning: $crate::RocksTuning = $tuning;
        let mut opts = $rocksdb::Options::default();
        opts.set_write_buffer_size(tuning.write_buffer_mib * 1024 * 1024);
        opts.set_compression_type($rocksdb::DBCompressionType::Lz4);
        if tuning.bottommost_zstd {
            opts.set_bottommost_compression_type($rocksdb::DBCompressionType::Zstd);
        }
        let mut bbo = $rocksdb::BlockBasedOptions::default();
        bbo.set_block_cache($shared_cache);
        bbo.set_bloom_filter(f64::from(tuning.bloom_bits_per_key), false);
        if tuning.pin_l0_filters {
            bbo.set_pin_l0_filter_and_index_blocks_in_cache(true);
        }
        opts.set_block_based_table_factory(&bbo);
        opts
    }};
}

/// Define a prefix-scoped [`watt_rl_sdk::TapeKvStore`] wrapper over a shared `Arc<rocksdb::DB>`
/// (eliminates second RocksDB `LOCK` files on pods like `ow-api` / `worth` / `twetch`).
///
/// ```ignore
/// watt_store::define_rocks_tape_store!(SharedRocksTapeStore, rocksdb);
/// ```
#[macro_export]
macro_rules! define_rocks_tape_store {
    ($vis:vis $name:ident, $rocksdb:ident) => {
        $vis struct $name {
            db: ::std::sync::Arc<$rocksdb::DB>,
            prefix: Vec<u8>,
        }

        impl $name {
            #[must_use]
            pub fn new(db: ::std::sync::Arc<$rocksdb::DB>, prefix: impl Into<Vec<u8>>) -> Self {
                Self {
                    db,
                    prefix: prefix.into(),
                }
            }

            fn prefixed(&self, key: &[u8]) -> Vec<u8> {
                let mut full = Vec::with_capacity(self.prefix.len() + key.len());
                full.extend_from_slice(&self.prefix);
                full.extend_from_slice(key);
                full
            }

            /// Increment & persist [`$crate::META_TAPE_SEQ_KEY`] and return a collision-free
            /// [`::watt_rl_sdk::TapeKey`] for `ts_ms` (restart-safe on same-day timestamps).
            pub fn next_tape_key(
                &self,
                ts_ms: i64,
            ) -> Result<::watt_rl_sdk::TapeKey, $rocksdb::Error> {
                let seq = $crate::PersistedTapeSeq::load(self)?;
                seq.next_tape_key(self, ts_ms)
            }
        }

        impl ::watt_rl_sdk::TapeKvStore for $name {
            type Error = $rocksdb::Error;

            fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, Self::Error> {
                self.db.get(self.prefixed(key))
            }

            fn put(&self, key: &[u8], val: &[u8]) -> Result<(), Self::Error> {
                self.db.put(self.prefixed(key), val)
            }

            fn delete(&self, key: &[u8]) -> Result<(), Self::Error> {
                self.db.delete(self.prefixed(key))
            }

            fn scan_prefix(
                &self,
                prefix: &[u8],
                limit: usize,
            ) -> Result<::watt_rl_sdk::index::KvPairs, Self::Error> {
                let full_prefix = self.prefixed(prefix);
                let mut out = Vec::new();
                for item in self.db.prefix_iterator(&full_prefix) {
                    let (k, v) = item?;
                    if !k.starts_with(&full_prefix) || out.len() >= limit {
                        break;
                    }
                    out.push((k[self.prefix.len()..].to_vec(), v.to_vec()));
                }
                Ok(out)
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_kv_store_put_get_scan_delete() {
        let kv = MemoryKvStore::new();
        kv.put(b"tape:001", b"a").unwrap();
        kv.put(b"tape:002", b"b").unwrap();
        kv.put(b"other:01", b"c").unwrap();
        assert_eq!(kv.get(b"tape:001").unwrap(), Some(b"a".to_vec()));
        let rows = kv.scan_prefix(b"tape:", 10).unwrap();
        assert_eq!(rows.len(), 2);
        kv.delete(b"tape:001").unwrap();
        assert_eq!(kv.get(b"tape:001").unwrap(), None);
    }

    #[test]
    fn persisted_tape_seq_survives_restart_without_same_day_overwrite() {
        let rl_state = MemoryKvStore::new();
        let tape_cf = MemoryKvStore::new();
        let same_day_ts_ms: i64 = 1_760_000_000_000;

        // Run 1: write 3 records on the same day.
        {
            let seq = PersistedTapeSeq::load(&rl_state).unwrap();
            assert_eq!(seq.current(), 0);
            for i in 1..=3u64 {
                let key = seq.next_tape_key(&rl_state, same_day_ts_ms).unwrap();
                assert_eq!(key.seq(), i);
                tape_cf
                    .put(key.as_bytes(), format!("run1-rec-{i}").as_bytes())
                    .unwrap();
            }
            assert_eq!(seq.current(), 3);
        }

        // Simulated process restart: reload PersistedTapeSeq from persisted CF_RL_STATE.
        {
            let seq = PersistedTapeSeq::load(&rl_state).unwrap();
            assert_eq!(seq.current(), 3);
            let k4 = seq.next_tape_key(&rl_state, same_day_ts_ms).unwrap();
            assert_eq!(k4.seq(), 4);
            tape_cf.put(k4.as_bytes(), b"run2-rec-4").unwrap();

            // Batch reservation also persists across restarts.
            let batch_start = seq.reserve_batch(&rl_state, 5).unwrap();
            assert_eq!(batch_start, 5);
            assert_eq!(seq.current(), 9);
        }

        // Second restart confirms batch reservation persisted.
        let seq_after = PersistedTapeSeq::load(&rl_state).unwrap();
        assert_eq!(seq_after.current(), 9);
        assert_eq!(seq_after.next_seq(&rl_state).unwrap(), 10);

        // All 4 same-day records in CF_TAPE must remain intact with zero overwrites!
        let all = tape_cf.scan_prefix(b"", 100).unwrap();
        assert_eq!(all.len(), 4);
        assert_eq!(all[0].1, b"run1-rec-1");
        assert_eq!(all[3].1, b"run2-rec-4");

        // Convenience method directly on MemoryKvStore also persists monotonically.
        let kv = MemoryKvStore::new();
        assert_eq!(kv.next_tape_key(same_day_ts_ms).unwrap().seq(), 1);
        assert_eq!(kv.next_tape_key(same_day_ts_ms).unwrap().seq(), 2);
    }
}
