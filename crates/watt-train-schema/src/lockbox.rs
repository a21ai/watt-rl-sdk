//! Lockbox content hash and `<project>/<capability>@<hash8>` version id.

use std::fs;
use std::io::{self, Read as _};
use std::path::Path;

use crate::hash::{fnv1a_extend, FNV_OFFSET};

#[derive(Debug, Clone, Copy)]
struct LockboxHasher(u64);

impl LockboxHasher {
    const fn new() -> Self {
        Self(FNV_OFFSET)
    }
    fn bytes(&mut self, b: &[u8]) {
        self.0 = fnv1a_extend(self.0, b);
    }
    fn record(&mut self, rec: &[u8]) {
        self.bytes(&(rec.len() as u64).to_le_bytes());
        self.bytes(rec);
    }
    fn split_def(&mut self, def: &str) {
        self.bytes(b"\x00split\x00");
        self.bytes(def.as_bytes());
    }
    const fn finish(&self) -> u64 {
        self.0
    }
}

pub fn lockbox_hash_shards(paths: &[impl AsRef<Path>], split_def: &str) -> io::Result<u64> {
    let named: Vec<(String, &Path)> = paths
        .iter()
        .map(|p| {
            let p = p.as_ref();
            (
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                p,
            )
        })
        .collect();
    let refs: Vec<(&str, &Path)> = named.iter().map(|(n, p)| (n.as_str(), *p)).collect();
    lockbox_hash_named(&refs, split_def)
}

pub fn lockbox_hash_named(entries: &[(&str, &Path)], split_def: &str) -> io::Result<u64> {
    let mut sorted: Vec<_> = entries.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let (mut h, mut buf) = (LockboxHasher::new(), vec![0u8; 1 << 16]);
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

#[must_use]
pub fn lockbox_version_id(project: &str, capability: &str, hash: u64) -> String {
    format!("{project}/{capability}@{:08x}", hash >> 32)
}

#[cfg(test)]
mod tests {
    use super::{lockbox_version_id, LockboxHasher};

    #[test]
    fn lockbox_hash_tracks_content_split_and_record_boundaries() {
        let hash = |records: &[&[u8]], split_def: &str| {
            let mut h = LockboxHasher::new();
            for r in records {
                h.record(r);
            }
            h.split_def(split_def);
            h.finish()
        };
        let a: [&[u8]; 2] = [b"ab", b"c"];
        let b: [&[u8]; 2] = [b"ab", b"d"];
        let joined: [&[u8]; 1] = [b"abc"];
        let h = hash(&a, "14d");
        assert_eq!(h, hash(&a, "14d"));
        assert_ne!(h, hash(&b, "14d"));
        assert_ne!(h, hash(&a, "7d"));
        assert_ne!(h, hash(&joined, "14d"));
        assert_eq!(
            lockbox_version_id("p", "cap", 0xdead_beef_0000_0000),
            "p/cap@deadbeef"
        );
    }
}
