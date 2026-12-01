//! Deterministic, zero-dependency PRNGs (`SplitMix64` and `Xoshiro256**`).

use std::f32::consts::TAU;

/// Golden-ratio increment used for SplitMix64 state stepping and per-env seed mixing.
pub const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// Fast, deterministic 64-bit `SplitMix64` PRNG (`Copy`, zero allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Construct a `SplitMix64` generator from an arbitrary 64-bit seed.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Mix a base seed with a per-environment index to produce an independent seed.
    #[inline]
    #[must_use]
    pub const fn mix_env_seed(base_seed: u64, env_id: i32) -> u64 {
        base_seed.wrapping_add((env_id as u64).wrapping_mul(GOLDEN_GAMMA))
    }

    /// Emit the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(GOLDEN_GAMMA);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Emit a 32-bit pseudorandom word.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Emit a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Emit a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Emit an unbiased uniform `usize` in `0..bound`.
    ///
    /// # Panics
    /// Panics if `bound == 0`.
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "next_usize bound must be > 0");
        ((u128::from(self.next_u64()) * (bound as u128)) >> 64) as usize
    }

    /// Emit `true` with probability `prob` (clamped conceptually to `[0.0, 1.0]`).
    #[inline]
    pub fn next_bool(&mut self, prob: f32) -> bool {
        self.next_f32() < prob
    }

    /// In-place Fisher-Yates shuffle.
    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Fast, deterministic `Xoshiro256**` PRNG seeded via [`SplitMix64`] (`Copy`, zero allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rng {
    s: [u64; 4],
}

/// Explicit alias for [`Rng`] (`Xoshiro256**`).
pub type Xoshiro256StarStar = Rng;

impl Rng {
    /// Seed `Xoshiro256**` from a 64-bit seed via [`SplitMix64`].
    #[inline]
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        // Xoshiro256** must never enter the all-zero state.
        if s == [0, 0, 0, 0] {
            s[0] = GOLDEN_GAMMA;
        }
        Self { s }
    }

    /// Derive a deterministic per-environment RNG from `(base_seed, env_id)`.
    #[inline]
    #[must_use]
    pub fn for_env(base_seed: u64, env_id: i32) -> Self {
        Self::from_seed(SplitMix64::mix_env_seed(base_seed, env_id))
    }

    /// Emit the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Emit a 32-bit pseudorandom word.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Emit a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Emit a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Emit a uniform `f32` in `[lo, hi)`.
    #[inline]
    pub fn next_range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_f32() * (hi - lo)
    }

    /// Emit an unbiased uniform `usize` in `0..bound`.
    ///
    /// # Panics
    /// Panics if `bound == 0`.
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "next_usize bound must be > 0");
        ((u128::from(self.next_u64()) * (bound as u128)) >> 64) as usize
    }

    /// Emit `true` with probability `prob`.
    #[inline]
    pub fn next_bool(&mut self, prob: f32) -> bool {
        self.next_f32() < prob
    }

    /// Emit an approximately standard-normal `N(0, 1)` variate via Box-Muller.
    #[inline]
    pub fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f32().max(f32::MIN_POSITIVE);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

    /// In-place Fisher-Yates shuffle.
    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_reproducibility() {
        let mut a = Rng::from_seed(42);
        let mut b = Rng::from_seed(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut s1 = SplitMix64::new(0);
        let mut s2 = SplitMix64::new(0);
        for _ in 0..256 {
            assert_eq!(s1.next_u64(), s2.next_u64());
        }
    }

    #[test]
    fn ranges_and_bounds() {
        let mut rng = Rng::from_seed(1337);
        for _ in 0..10_000 {
            let f = rng.next_f32();
            assert!((0.0..1.0).contains(&f));
            let u = rng.next_usize(7);
            assert!(u < 7);
        }
    }
}
