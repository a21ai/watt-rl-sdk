//! Zero-dependency dynamic packed `int8` vector index, online centroid bank,
//! delayed-reward attribution joiner, and pluggable KV storage trait.
//!
//! Shared across Twetch, Ordinals Wallet, ASG Glass, Shreddy's Tacos, and Quant
//! so services don't duplicate packed `int8` scans, taste-vector EMAs, or
//! decision->outcome joins.

use std::collections::{HashMap, VecDeque};

use crate::embed::{dot4_i8_simd16, dot_i8_simd16, QuantizedVec};

/// Owned `(key, value)` pairs returned by [`TapeKvStore::scan_prefix`].
pub type KvPairs = Vec<(Vec<u8>, Vec<u8>)>;

/// Pluggable key-value storage trait so `watt-rl-sdk` helpers work identically
/// over RocksDB, SQLite WAL, or in-memory/file stores with zero external deps.
pub trait TapeKvStore {
    type Error;
    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, Self::Error>;
    fn put(&self, key: &[u8], val: &[u8]) -> Result<(), Self::Error>;
    fn delete(&self, key: &[u8]) -> Result<(), Self::Error>;
    fn scan_prefix(&self, prefix: &[u8], limit: usize) -> Result<KvPairs, Self::Error>;
}

/// Dynamic packed `int8` vector index with O(1) upsert by `u64` ID, tombstone
/// removal, compaction, precomputed L2 inverse norms, and zero-alloc 16-wide
/// SIMD-friendly top-K cosine search.
#[derive(Debug, Clone)]
pub struct Int8Index {
    dim: usize,
    ids: Vec<u64>,
    alive: Vec<bool>,
    scales: Vec<f32>,
    inv_norms: Vec<f32>,
    /// Contiguous packed `i8` matrix (`len * dim`), cache-line friendly.
    vecs: Vec<i8>,
    pos: HashMap<u64, usize>,
    tombstones: usize,
}

#[inline]
fn inv_norm_i8(v: &[i8]) -> f32 {
    let n2 = dot_i8_simd16(v, v) as f32;
    if n2 > 1e-9 {
        1.0 / n2.sqrt()
    } else {
        0.0
    }
}

impl Int8Index {
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim: dim.max(1),
            ids: Vec::new(),
            alive: Vec::new(),
            scales: Vec::new(),
            inv_norms: Vec::new(),
            vecs: Vec::new(),
            pos: HashMap::new(),
            tombstones: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Insert or overwrite vector for `id`. Returns `false` if `vec.q.len() != dim`.
    pub fn upsert(&mut self, id: u64, vec: &QuantizedVec) -> bool {
        if vec.q.len() != self.dim {
            return false;
        }
        let inv_n = inv_norm_i8(&vec.q);
        if let Some(&slot) = self.pos.get(&id) {
            self.scales[slot] = vec.scale;
            self.inv_norms[slot] = inv_n;
            let off = slot * self.dim;
            self.vecs[off..off + self.dim].copy_from_slice(&vec.q);
            return true;
        }
        let slot = self.ids.len();
        self.ids.push(id);
        self.alive.push(true);
        self.scales.push(vec.scale);
        self.inv_norms.push(inv_n);
        self.vecs.extend_from_slice(&vec.q);
        self.pos.insert(id, slot);
        true
    }

    /// O(1) tombstone delete; auto-compacts when tombstones exceed half the backing buffer.
    pub fn remove(&mut self, id: u64) -> bool {
        let Some(slot) = self.pos.remove(&id) else {
            return false;
        };
        self.alive[slot] = false;
        self.tombstones += 1;
        if self.tombstones > 64 && self.tombstones * 2 >= self.ids.len() {
            self.compact();
        }
        true
    }

    /// Compact tombstoned slots in-place.
    pub fn compact(&mut self) {
        if self.tombstones == 0 {
            return;
        }
        let mut write = 0usize;
        for read in 0..self.ids.len() {
            if !self.alive[read] {
                continue;
            }
            if write != read {
                let id = self.ids[read];
                self.ids[write] = id;
                self.alive[write] = true;
                self.scales[write] = self.scales[read];
                self.inv_norms[write] = self.inv_norms[read];
                let src = read * self.dim;
                let dst = write * self.dim;
                self.vecs.copy_within(src..src + self.dim, dst);
                self.pos.insert(id, write);
            }
            write += 1;
        }
        self.ids.truncate(write);
        self.alive.truncate(write);
        self.scales.truncate(write);
        self.inv_norms.truncate(write);
        self.vecs.truncate(write * self.dim);
        self.tombstones = 0;
    }

    /// Zero-allocation top-`k` cosine scan writing descending `(id, cosine)` pairs into `out`.
    /// Returns the number of matches written (`<= out.len()`).
    pub fn top_k_into(&self, query: &[i8], out: &mut [(u64, f32)]) -> usize {
        self.top_k_into_excluding(query, None, out)
    }

    /// Zero-allocation top-`k` cosine scan with an optional `exclude_id` (e.g. skip self-match
    /// when finding nearest neighbors in Worth / Twetch / OW catalogs).
    pub fn top_k_into_excluding(
        &self,
        query: &[i8],
        exclude_id: Option<u64>,
        out: &mut [(u64, f32)],
    ) -> usize {
        let k = out.len();
        if k == 0 || query.len() != self.dim || self.pos.is_empty() {
            return 0;
        }
        let q_inv = inv_norm_i8(query);
        if q_inv == 0.0 {
            return 0;
        }
        let mut count = 0usize;
        let mut min_raw = f32::NEG_INFINITY;

        #[inline(never)]
        fn insert_top_k(
            id: u64,
            raw_score: f32,
            out: &mut [(u64, f32)],
            count: &mut usize,
            min_raw: &mut f32,
        ) {
            let k = out.len();
            if *count < k {
                let mut pos = *count;
                while pos > 0 && out[pos - 1].1 < raw_score {
                    out[pos] = out[pos - 1];
                    pos -= 1;
                }
                out[pos] = (id, raw_score);
                *count += 1;
                if *count == k {
                    *min_raw = out[k - 1].1;
                }
            } else if raw_score > *min_raw {
                let mut pos = k - 1;
                while pos > 0 && out[pos - 1].1 < raw_score {
                    out[pos] = out[pos - 1];
                    pos -= 1;
                }
                out[pos] = (id, raw_score);
                *min_raw = out[k - 1].1;
            }
        }

        let dim = self.dim;
        if self.tombstones == 0 {
            let n = self.ids.len();
            let exclude_slot = exclude_id.and_then(|eid| self.pos.get(&eid).copied());
            let mut scan_range = |start: usize, end: usize| {
                let mut i = start;
                while i + 4 <= end {
                    let b0 = i * dim;
                    let (d0, d1, d2, d3) = dot4_i8_simd16(
                        query,
                        &self.vecs[b0..b0 + dim],
                        &self.vecs[b0 + dim..b0 + 2 * dim],
                        &self.vecs[b0 + 2 * dim..b0 + 3 * dim],
                        &self.vecs[b0 + 3 * dim..b0 + 4 * dim],
                    );
                    let r0 = (d0 as f32) * self.inv_norms[i];
                    let r1 = (d1 as f32) * self.inv_norms[i + 1];
                    let r2 = (d2 as f32) * self.inv_norms[i + 2];
                    let r3 = (d3 as f32) * self.inv_norms[i + 3];
                    // Fast reject: in the steady state (count == k), >99.9% of 4-packs fail max <= min_raw.
                    if count < k || r0.max(r1).max(r2.max(r3)) > min_raw {
                        if count < k || r0 > min_raw {
                            insert_top_k(self.ids[i], r0, out, &mut count, &mut min_raw);
                        }
                        if count < k || r1 > min_raw {
                            insert_top_k(self.ids[i + 1], r1, out, &mut count, &mut min_raw);
                        }
                        if count < k || r2 > min_raw {
                            insert_top_k(self.ids[i + 2], r2, out, &mut count, &mut min_raw);
                        }
                        if count < k || r3 > min_raw {
                            insert_top_k(self.ids[i + 3], r3, out, &mut count, &mut min_raw);
                        }
                    }
                    i += 4;
                }
                while i < end {
                    let vec = &self.vecs[i * dim..(i + 1) * dim];
                    let r = (dot_i8_simd16(query, vec) as f32) * self.inv_norms[i];
                    if count < k || r > min_raw {
                        insert_top_k(self.ids[i], r, out, &mut count, &mut min_raw);
                    }
                    i += 1;
                }
            };
            match exclude_slot {
                Some(ex) if ex < n => {
                    scan_range(0, ex);
                    scan_range(ex + 1, n);
                }
                _ => scan_range(0, n),
            }
        } else {
            for (((vec, &inv_n), &id), &alive) in self
                .vecs
                .chunks_exact(dim)
                .zip(self.inv_norms.iter())
                .zip(self.ids.iter())
                .zip(self.alive.iter())
            {
                if !alive || exclude_id == Some(id) {
                    continue;
                }
                let r = (dot_i8_simd16(query, vec) as f32) * inv_n;
                if count < k || r > min_raw {
                    insert_top_k(id, r, out, &mut count, &mut min_raw);
                }
            }
        }
        // Apply hoisted `q_inv` scale ONCE to the final `count <= k` winners.
        for slot in out.iter_mut().take(count) {
            slot.1 *= q_inv;
        }
        count
    }

    /// Return the top-`k` `(id, cosine)` pairs sorted descending.
    #[must_use]
    pub fn top_k(&self, query: &[i8], k: usize) -> Vec<(u64, f32)> {
        if k == 0 || query.len() != self.dim || self.pos.is_empty() {
            return Vec::new();
        }
        let mut out = vec![(0u64, f32::NEG_INFINITY); k.min(self.pos.len())];
        let n = self.top_k_into(query, &mut out);
        out.truncate(n);
        out
    }
}

/// Rolling online `int8` centroid bank (e.g. per-user taste vector or collection centroid).
#[derive(Debug, Clone)]
pub struct CentroidBank {
    dim: usize,
    alpha: f32,
    centroids: HashMap<u64, Vec<f32>>,
}

impl CentroidBank {
    #[must_use]
    pub fn new(dim: usize, alpha: f32) -> Self {
        Self {
            dim,
            alpha: alpha.clamp(0.01, 1.0),
            centroids: HashMap::new(),
        }
    }

    /// Update the EMA centroid for `entity_id` from a new quantized vector.
    pub fn update_i8(&mut self, entity_id: u64, vec: &QuantizedVec) {
        if vec.q.len() != self.dim {
            return;
        }
        let scale = vec.scale;
        if let Some(entry) = self.centroids.get_mut(&entity_id) {
            let is_new = entry.first().copied() == Some(0.0) && entry.iter().all(|&v| v == 0.0);
            if is_new {
                for (dst, &q) in entry.iter_mut().zip(&vec.q) {
                    *dst = (q as f32) * scale;
                }
            } else {
                let alpha = self.alpha;
                let inv_alpha = 1.0 - alpha;
                let scale_alpha = scale * alpha;
                for (dst, &q) in entry.iter_mut().zip(&vec.q) {
                    *dst = (q as f32).mul_add(scale_alpha, *dst * inv_alpha);
                }
            }
            return;
        }
        let init: Vec<f32> = vec.q.iter().map(|&q| (q as f32) * scale).collect();
        self.centroids.insert(entity_id, init);
    }

    /// Quantized snapshot of `entity_id`'s current centroid, if present.
    #[must_use]
    pub fn get_quantized(&self, entity_id: u64) -> Option<QuantizedVec> {
        let raw = self.centroids.get(&entity_id)?;
        Some(QuantizedVec::quantize(raw))
    }
}

/// Pending decision waiting for a delayed outcome/reward signal (click, buy, reply, etc.).
#[derive(Debug, Clone)]
pub struct PendingDecision {
    pub decision_id: u64,
    pub ts_ms: i64,
    pub obs: Vec<f32>,
    pub action: i32,
}

/// Bounded TTL delayed-reward joiner (`decision_id -> outcome reward`).
#[derive(Debug)]
pub struct DelayedRewardJoiner {
    ttl_ms: i64,
    max_pending: usize,
    order: VecDeque<(u64, i64)>,
    pending: HashMap<u64, PendingDecision>,
}

impl DelayedRewardJoiner {
    #[must_use]
    pub fn new(ttl_ms: i64, max_pending: usize) -> Self {
        Self {
            ttl_ms: ttl_ms.max(1),
            max_pending: max_pending.max(1),
            order: VecDeque::new(),
            pending: HashMap::new(),
        }
    }

    /// Record a live decision awaiting delayed attribution.
    pub fn record(&mut self, d: PendingDecision) {
        self.evict_expired(d.ts_ms);
        while self.pending.len() >= self.max_pending {
            if let Some((old_id, _)) = self.order.pop_front() {
                self.pending.remove(&old_id);
            } else {
                break;
            }
        }
        self.order.push_back((d.decision_id, d.ts_ms));
        self.pending.insert(d.decision_id, d);
    }

    /// Attribute `reward` to `decision_id`, returning the matched `(PendingDecision, reward)`.
    pub fn attribute(
        &mut self,
        decision_id: u64,
        now_ms: i64,
        reward: f32,
    ) -> Option<(PendingDecision, f32)> {
        self.evict_expired(now_ms);
        let d = self.pending.remove(&decision_id)?;
        Some((d, reward))
    }

    fn evict_expired(&mut self, now_ms: i64) {
        while let Some(&(id, ts)) = self.order.front() {
            if now_ms.saturating_sub(ts) > self.ttl_ms {
                self.order.pop_front();
                self.pending.remove(&id);
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_index_upsert_search_remove_compact() {
        let mut idx = Int8Index::new(4);
        let a = QuantizedVec {
            scale: 0.01,
            q: vec![100, 0, 0, 0],
        };
        let b = QuantizedVec {
            scale: 0.01,
            q: vec![0, 100, 0, 0],
        };
        assert!(idx.upsert(1, &a));
        assert!(idx.upsert(2, &b));
        let top = idx.top_k(&[100, 10, 0, 0], 1);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].0, 1);
        assert!(idx.remove(1));
        idx.compact();
        assert_eq!(idx.len(), 1);
        let top2 = idx.top_k(&[100, 10, 0, 0], 2);
        assert_eq!(top2.len(), 1);
        assert_eq!(top2[0].0, 2);
    }

    #[test]
    fn centroid_bank_and_delayed_reward_joiner_work() {
        let mut bank = CentroidBank::new(4, 0.5);
        bank.update_i8(
            7,
            &QuantizedVec {
                scale: 0.01,
                q: vec![100, 0, 0, 0],
            },
        );
        bank.update_i8(
            7,
            &QuantizedVec {
                scale: 0.01,
                q: vec![0, 100, 0, 0],
            },
        );
        let q = bank.get_quantized(7).expect("centroid");
        assert!(q.q[0] > 50 && q.q[1] > 50);

        let mut joiner = DelayedRewardJoiner::new(60_000, 16);
        joiner.record(PendingDecision {
            decision_id: 42,
            ts_ms: 1_000,
            obs: vec![0.1, 0.2],
            action: 1,
        });
        let (matched, r) = joiner.attribute(42, 5_000, 1.5).expect("matched");
        assert_eq!(matched.action, 1);
        assert_eq!(r, 1.5);
    }
}
