//! FNV-1a 64: the one content hash of the SDK, Mission Control and `watt-train` (spec and
//! ledger-row ids, lockbox identity, schema hashes, entity ids).

pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Continue an FNV-1a 64 hash `h` over `bytes` (start from [`FNV_OFFSET`]).
#[inline]
#[must_use]
pub const fn fnv1a_extend(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    h
}

/// FNV-1a 64 of `bytes` (`const fn`, `0` allocations).
#[inline]
#[must_use]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_extend(FNV_OFFSET, bytes)
}
