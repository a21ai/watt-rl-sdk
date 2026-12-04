//! Lockbox identity: a content hash of the sealed lockbox records plus the split definition,
//! and the version id `"<project>/<capability>@<hash8>"` every lockbox score carries.

use std::fs;
use std::io::{self, Read as _};
use std::path::Path;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Streaming FNV-1a 64 over the lockbox content. Each record is length-prefixed so record
/// boundaries are part of the identity.
#[derive(Debug, Clone, Copy)]
pub struct LockboxHasher {
    h: u64,
}

impl Default for LockboxHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl LockboxHasher {
    #[must_use]
    pub const fn new() -> Self {
        Self { h: FNV_OFFSET }
    }

    #[inline]
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.h ^= u64::from(x);
            self.h = self.h.wrapping_mul(FNV_PRIME);
        }
    }

    /// Add one record (length-prefixed).
    pub fn record(&mut self, rec: &[u8]) {
        self.bytes(&(rec.len() as u64).to_le_bytes());
        self.bytes(rec);
    }

    /// Add the split definition (e.g. `"last_14_days"`, `"lockbox_days=14"`).
    pub fn split_def(&mut self, def: &str) {
        self.bytes(b"\x00split\x00");
        self.bytes(def.as_bytes());
    }

    #[must_use]
    pub const fn finish(&self) -> u64 {
        self.h
    }
}

/// Content hash of sealed lockbox records plus the split definition.
#[must_use]
pub fn lockbox_hash_records(records: &[&[u8]], split_def: &str) -> u64 {
    let mut h = LockboxHasher::new();
    for r in records {
        h.record(r);
    }
    h.split_def(split_def);
    h.finish()
}

/// Content hash of sealed lockbox shard files (hashed in file-name order, streamed) plus the
/// split definition.
///
/// # Errors
/// I/O errors reading a shard.
pub fn lockbox_hash_shards(paths: &[impl AsRef<Path>], split_def: &str) -> io::Result<u64> {
    let named: Vec<(String, &Path)> = paths
        .iter()
        .map(|p| {
            let p = p.as_ref();
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            (name, p)
        })
        .collect();
    let refs: Vec<(&str, &Path)> = named.iter().map(|(n, p)| (n.as_str(), *p)).collect();
    lockbox_hash_named(&refs, split_def)
}

/// Same hash as [`lockbox_hash_shards`] for files whose shard names differ from their paths
/// (e.g. shards held in a sha256-keyed download cache): `(shard name, path)` pairs, hashed
/// in name order.
///
/// # Errors
/// I/O errors reading a shard.
pub fn lockbox_hash_named(entries: &[(&str, &Path)], split_def: &str) -> io::Result<u64> {
    let mut sorted: Vec<&(&str, &Path)> = entries.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut h = LockboxHasher::new();
    let mut buf = vec![0u8; 1 << 16];
    for (name, p) in sorted {
        h.record(name.as_bytes());
        let mut f = fs::File::open(p)?;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.bytes(&buf[..n]);
        }
    }
    h.split_def(split_def);
    Ok(h.finish())
}

/// `"<project>/<capability>@<hash8>"` (top 32 bits of the content hash, lowercase hex).
#[must_use]
pub fn lockbox_version_id(project: &str, capability: &str, hash: u64) -> String {
    format!("{project}/{capability}@{:08x}", hash >> 32)
}

#[cfg(test)]
mod tests {
    use super::{lockbox_hash_records, lockbox_version_id};

    #[test]
    fn lockbox_hash_tracks_content_split_and_record_boundaries() {
        let a: [&[u8]; 2] = [b"ab", b"c"];
        let b: [&[u8]; 2] = [b"ab", b"d"];
        let joined: [&[u8]; 1] = [b"abc"];
        let h = lockbox_hash_records(&a, "14d");
        assert_eq!(h, lockbox_hash_records(&a, "14d"));
        assert_ne!(h, lockbox_hash_records(&b, "14d"));
        assert_ne!(h, lockbox_hash_records(&a, "7d"));
        assert_ne!(h, lockbox_hash_records(&joined, "14d"));
        assert_eq!(
            lockbox_version_id("p", "cap", 0xdead_beef_0000_0000),
            "p/cap@deadbeef"
        );
    }
}
