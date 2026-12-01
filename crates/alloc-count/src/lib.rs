//! The one counting allocator every allocation-budget test and bench in the
//! workspace measures with (docs/quality/rust-perf.md). A binary has a
//! single `#[global_allocator]`, so a test or bench target installs it once:
//!
//! ```ignore
//! #[global_allocator]
//! static A: watt_alloc_count::Counting = watt_alloc_count::Counting::SYSTEM;
//! ```
//!
//! and measures with [`count`] (this thread only: safe beside other tests
//! running in parallel) or [`count_all`] (every thread: includes work a
//! measured call hands to `spawn_blocking`; run nothing else meanwhile).
//! Without the allocator installed both return 0, so [`assert_installed`]
//! guards a budget test against passing vacuously.
//!
//! Dev-only. Never put this crate in `[dependencies]`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};

/// Forwards to the inner allocator (the system's unless a binary has its
/// own, as the agent does on macOS), counting allocations and reallocations
/// while armed.
pub struct Counting<A = System>(pub A);

impl Counting {
    /// Counting over the system allocator.
    pub const SYSTEM: Self = Self(System);
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static N: Cell<u64> = const { Cell::new(0) };
    /// Bytes this thread has allocated less what it has freed, while armed.
    static HELD: Cell<i64> = const { Cell::new(0) };
}

static ALL_ON: AtomicBool = AtomicBool::new(false);
static ALL_N: AtomicU64 = AtomicU64::new(0);
static ALL_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes every thread has allocated less what it has freed, while
/// [`ALL_ON`].
static ALL_HELD: AtomicI64 = AtomicI64::new(0);

/// This thread's held bytes, and every thread's, move by `delta` while
/// armed.
#[inline]
fn hold(delta: i64) {
    if ON.with(Cell::get) {
        HELD.with(|h| h.set(h.get() + delta));
    }
    if ALL_ON.load(Relaxed) {
        ALL_HELD.fetch_add(delta, Relaxed);
    }
}

#[inline]
fn tick(bytes: usize) {
    if ON.with(Cell::get) {
        N.with(|n| n.set(n.get() + 1));
    }
    if ALL_ON.load(Relaxed) {
        ALL_N.fetch_add(1, Relaxed);
        ALL_BYTES.fetch_add(bytes as u64, Relaxed);
    }
    note_site();
}

thread_local! {
    /// [`sites`] is asking where this thread's allocations come from.
    static TRACE: Cell<bool> = const { Cell::new(false) };
    static SEEN: std::cell::RefCell<Vec<std::backtrace::Backtrace>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The stack of an allocation [`sites`] is watching, kept for it. Taking
/// one allocates, so the watch and the count are off meanwhile.
#[inline]
fn note_site() {
    if !TRACE.with(Cell::get) {
        return;
    }
    TRACE.with(|t| t.set(false));
    let on = ON.with(|o| o.replace(false));
    let stack = std::backtrace::Backtrace::force_capture();
    SEEN.with(|s| s.borrow_mut().push(stack));
    ON.with(|o| o.set(on));
    TRACE.with(|t| t.set(true));
}

/// Runs `f` and returns its value and where its allocations on this
/// thread were made: for each, the innermost `depth` frames in this
/// workspace's own code (`file:line`, joined by ` < `), with how many
/// came from there, the most first. For finding what a budget is spent
/// on; slow (a stack an allocation), so never inside a budget test.
pub fn sites<R>(depth: usize, f: impl FnOnce() -> R) -> (R, Vec<(String, u64)>) {
    SEEN.with(|s| s.borrow_mut().clear());
    TRACE.with(|t| t.set(true));
    let r = f();
    TRACE.with(|t| t.set(false));
    let stacks = SEEN.with(|s| std::mem::take(&mut *s.borrow_mut()));
    let mut by: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for stack in stacks {
        let text = stack.to_string();
        let ours: Vec<&str> = text
            .lines()
            .filter_map(|l| l.trim().strip_prefix("at "))
            .filter(|at| at.starts_with("./") && !at.contains("alloc-count"))
            .take(depth)
            .collect();
        *by.entry(ours.join(" < ")).or_default() += 1;
    }
    let mut out: Vec<(String, u64)> = by.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    (r, out)
}

// SAFETY: forwards every call to the inner allocator unchanged; the counters are
// const-initialised thread-locals with no destructor and atomics, so counting
// never allocates or re-enters the allocator ([`sites`] takes a stack with
// its own watch and the count switched off, so it does not re-enter either).
unsafe impl<A: GlobalAlloc> GlobalAlloc for Counting<A> {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        tick(l.size());
        hold(l.size() as i64);
        // SAFETY: the caller's contract, forwarded.
        unsafe { self.0.alloc(l) }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        tick(l.size());
        hold(l.size() as i64);
        // SAFETY: the caller's contract, forwarded.
        unsafe { self.0.alloc_zeroed(l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        tick(new);
        hold(new as i64 - l.size() as i64);
        // SAFETY: the caller's contract, forwarded.
        unsafe { self.0.realloc(p, l, new) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        hold(-(l.size() as i64));
        // SAFETY: the caller's contract, forwarded.
        unsafe { self.0.dealloc(p, l) }
    }
}

/// Starts counting this thread's allocations from zero. For a measured
/// span that crosses an `.await` on a current-thread runtime; otherwise
/// prefer [`count`].
pub fn start() {
    N.with(|n| n.set(0));
    ON.with(|on| on.set(true));
}

/// Stops counting and returns this thread's allocations since [`start`].
pub fn stop() -> u64 {
    ON.with(|on| on.set(false));
    N.with(Cell::get)
}

/// Runs `f` and returns its value and how many allocations (and
/// reallocations) it made on this thread.
pub fn count<R>(f: impl FnOnce() -> R) -> (R, u64) {
    start();
    let r = f();
    (r, stop())
}

/// Runs `f` and returns its value and how many allocations (and
/// reallocations) every thread made meanwhile.
pub fn count_all<R>(f: impl FnOnce() -> R) -> (R, u64) {
    ALL_N.store(0, Relaxed);
    ALL_ON.store(true, Relaxed);
    let r = f();
    ALL_ON.store(false, Relaxed);
    (r, ALL_N.load(Relaxed))
}

/// [`count_all`], also returning the bytes those allocations asked for
/// (a realloc counts its new size).
pub fn count_all_bytes<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    ALL_BYTES.store(0, Relaxed);
    let (r, n) = count_all(f);
    (r, n, ALL_BYTES.load(Relaxed))
}

/// Runs `f` and returns its value and the heap it left held: the bytes it
/// allocated on this thread less those it freed there. What a structure
/// built on this thread keeps resident, without its transient garbage; an
/// allocation freed on another thread is still counted as held.
pub fn held_bytes<R>(f: impl FnOnce() -> R) -> (R, i64) {
    HELD.with(|h| h.set(0));
    let (r, _) = count(f);
    (r, HELD.with(Cell::get))
}

/// [`held_bytes`] over every thread: the heap `f` and whatever ran
/// meanwhile left held, for structures built on threads of their own (a
/// server's sessions). Run nothing else meanwhile; an allocation from
/// before freed meanwhile counts against it.
pub fn held_bytes_all<R>(f: impl FnOnce() -> R) -> (R, i64) {
    ALL_HELD.store(0, Relaxed);
    let (r, _) = count_all(f);
    (r, ALL_HELD.load(Relaxed))
}

/// Panics unless [`Counting`] is this binary's global allocator.
pub fn assert_installed() {
    let ((), n) = count(|| drop(std::hint::black_box(Box::new(0u8))));
    assert!(
        n > 0,
        "watt_alloc_count::Counting is not the #[global_allocator] of this binary"
    );
}

#[cfg(test)]
mod tests {
    #[global_allocator]
    static A: super::Counting = super::Counting::SYSTEM;

    #[test]
    fn counts_this_thread_and_all_threads() {
        super::assert_installed();
        let (v, n) = super::count(|| std::hint::black_box(vec![1u8; 32]));
        assert_eq!((v.len(), n), (32, 1));
        let ((), n) = super::count(|| ());
        assert_eq!(n, 0);
        let ((), all) = super::count_all(|| {
            std::thread::scope(|s| {
                s.spawn(|| drop(std::hint::black_box(vec![0u8; 8])));
            });
        });
        assert!(all >= 1);
        // (Here, not in a test of its own: tests run in parallel, and the
        // every-thread counters are one set.)
        let (kept, held) = super::held_bytes_all(|| {
            std::thread::scope(|s| s.spawn(|| std::hint::black_box(vec![0u8; 1 << 20])).join())
                .unwrap()
        });
        // At least most of it: the test beside this one frees what it made
        // meanwhile, and every thread's count takes that off.
        assert!(held >= 1 << 19, "{held}");
        drop(kept);
    }

    #[test]
    fn held_bytes_are_what_is_kept() {
        let (v, held) = super::held_bytes(|| {
            drop(std::hint::black_box(vec![0u8; 4096]));
            let mut kept = Vec::with_capacity(100);
            kept.extend_from_slice(&[1u8; 100]);
            kept.reserve_exact(400);
            std::hint::black_box(kept)
        });
        assert_eq!((v.capacity(), held), (500, 500));
        let ((), held) = super::held_bytes(|| drop(std::hint::black_box(v)));
        assert_eq!(held, -500);
    }
}
