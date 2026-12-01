//! Strict chronological `Train / Walk-Forward Val / Sealed Lockbox` dataset splitter.
//!
//! Matches the Watt RL `param0` convention across all verticals:
//! - `0` -> [`SplitKind::Train`]
//! - `1` -> [`SplitKind::Val`]
//! - `2` -> [`SplitKind::Lockbox`]
//! - `3` -> [`SplitKind::Full`]

use std::ops::Range;

/// Canonical dataset split selector matching `watt_cabi.h` `param0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum SplitKind {
    /// Chronological training prefix (default `param0 = 0`).
    Train = 0,
    /// Chronological walk-forward validation window (`param0 = 1`).
    Val = 1,
    /// Chronological sealed out-of-sample lockbox suffix (`param0 = 2`).
    Lockbox = 2,
    /// Full chronological tape (`param0 = 3`, explicit opt-in only).
    Full = 3,
}

impl SplitKind {
    /// Decode `param0` strictly (`None` if outside `0..=3`).
    #[inline]
    #[must_use]
    pub const fn try_from_param0(param0: i32) -> Option<Self> {
        match param0 {
            0 => Some(Self::Train),
            1 => Some(Self::Val),
            2 => Some(Self::Lockbox),
            3 => Some(Self::Full),
            _ => None,
        }
    }

    /// Decode `param0` matching the Watt RL convention (`0=train, 1=val, 2=lockbox, 3=full`,
    /// any unknown value falls back to [`SplitKind::Train`]).
    #[inline]
    #[must_use]
    pub const fn from_param0(param0: i32) -> Self {
        match param0 {
            1 => Self::Val,
            2 => Self::Lockbox,
            3 => Self::Full,
            _ => Self::Train,
        }
    }

    /// Return the canonical `param0` integer for this split.
    #[inline]
    #[must_use]
    pub const fn as_param0(self) -> i32 {
        self as i32
    }
}

/// Chronological percentage-based `Train / Val / Lockbox` range slicer.
///
/// Guarantees strict chronological ordering and zero overlap between `Train`,
/// `Val`, and `Lockbox` for any dataset length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapeSplit {
    train_pct: usize,
    val_end_pct: usize,
}

impl TapeSplit {
    /// Canonical Watt RL 60% Train / 20% Val / 20% Sealed Lockbox split.
    pub const DEFAULT: Self = Self {
        train_pct: 60,
        val_end_pct: 80,
    };

    /// 70% Train / 15% Val / 15% Sealed Lockbox split.
    pub const SPLIT_70_15_15: Self = Self {
        train_pct: 70,
        val_end_pct: 85,
    };

    /// Construct a custom chronological split (`lockbox_pct = 100 - train_pct - val_pct`).
    ///
    /// # Panics
    /// Panics if `train_pct + val_pct > 100`.
    #[inline]
    #[must_use]
    pub const fn new(train_pct: usize, val_pct: usize) -> Self {
        assert!(
            train_pct + val_pct <= 100,
            "TapeSplit requires train_pct + val_pct <= 100"
        );
        Self {
            train_pct,
            val_end_pct: train_pct + val_pct,
        }
    }

    /// Training percentage in `0..=100`.
    #[inline]
    #[must_use]
    pub const fn train_pct(self) -> usize {
        self.train_pct
    }

    /// Validation percentage in `0..=100`.
    #[inline]
    #[must_use]
    pub const fn val_pct(self) -> usize {
        self.val_end_pct - self.train_pct
    }

    /// Sealed lockbox percentage in `0..=100`.
    #[inline]
    #[must_use]
    pub const fn lockbox_pct(self) -> usize {
        100 - self.val_end_pct
    }

    /// Compute the half-open index range `start..end` for `kind` on a tape of `total` items.
    #[inline]
    #[must_use]
    pub const fn bounds(self, total: usize, kind: SplitKind) -> Range<usize> {
        let train_end = (total.saturating_mul(self.train_pct)) / 100;
        let val_end = (total.saturating_mul(self.val_end_pct)) / 100;
        match kind {
            SplitKind::Train => 0..train_end,
            SplitKind::Val => train_end..val_end,
            SplitKind::Lockbox => val_end..total,
            SplitKind::Full => 0..total,
        }
    }

    /// Compute the half-open index range `start..end` directly from a C-ABI `param0`.
    #[inline]
    #[must_use]
    pub const fn bounds_for_param0(self, total: usize, param0: i32) -> Range<usize> {
        self.bounds(total, SplitKind::from_param0(param0))
    }

    /// Slice `items` cleanly for `kind` without allocation.
    #[inline]
    #[must_use]
    pub fn slice<T>(self, items: &[T], kind: SplitKind) -> &[T] {
        &items[self.bounds(items.len(), kind)]
    }

    /// Slice `items` cleanly for a C-ABI `param0` without allocation.
    #[inline]
    #[must_use]
    pub fn slice_for_param0<T>(self, items: &[T], param0: i32) -> &[T] {
        &items[self.bounds_for_param0(items.len(), param0)]
    }
}

impl Default for TapeSplit {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_split_is_strictly_chronological_and_disjoint() {
        for total in [0, 1, 2, 3, 5, 10, 99, 100, 10_000] {
            let tr = TapeSplit::DEFAULT.bounds(total, SplitKind::Train);
            let va = TapeSplit::DEFAULT.bounds(total, SplitKind::Val);
            let lb = TapeSplit::DEFAULT.bounds(total, SplitKind::Lockbox);
            let full = TapeSplit::DEFAULT.bounds(total, SplitKind::Full);

            assert_eq!(tr.start, 0);
            assert_eq!(tr.end, va.start);
            assert_eq!(va.end, lb.start);
            assert_eq!(lb.end, total);
            assert_eq!(full, 0..total);
            assert_eq!(tr.len() + va.len() + lb.len(), total);
        }
    }

    #[test]
    fn param0_mapping_matches_convention() {
        let data: Vec<usize> = (0..100).collect();
        assert_eq!(TapeSplit::DEFAULT.slice_for_param0(&data, 0), &data[0..60]);
        assert_eq!(TapeSplit::DEFAULT.slice_for_param0(&data, 1), &data[60..80]);
        assert_eq!(
            TapeSplit::DEFAULT.slice_for_param0(&data, 2),
            &data[80..100]
        );
        assert_eq!(TapeSplit::DEFAULT.slice_for_param0(&data, 3), &data[0..100]);
        assert_eq!(TapeSplit::DEFAULT.slice_for_param0(&data, 99), &data[0..60]);
    }
}
