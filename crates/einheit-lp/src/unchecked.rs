//! **Debug-checked unchecked slice indexing** — the mechanical-sympathy accessor the hot
//! paths index through instead of the bounds-checked `slice[i]`.
//!
//! Einheit is a racing solver: on the inner loops (the LU factorize/solve, pricing, the ratio test,
//! the DSE recurrence) a bounds check per element access is a branch the CPU pays on every pivot.
//! The indices there are provably in range **by construction** — factor step indices live in `0..m`,
//! basis/column ids in `0..ntot`, and so on — so the range check is pure overhead. This trait removes
//! it in release while keeping the codebase safe in debug/test/CI:
//!
//! - **Release** (`cargo build --release`, benches, the shipped binary): each accessor is
//!   `unsafe { get_unchecked(i) }` — **zero range check**, inlined to nothing at the call site.
//! - **Debug / test / CI** (`debug_assertions` on): a `debug_assert!(i < len)` fires **before** the
//!   unchecked access, so an out-of-range index panics loudly at the offending site instead of
//!   silently reading/writing out of bounds. `cargo test`/nextest run in debug, so the whole suite
//!   certifies every converted `[i]` stays in range — no silent UB can reach a release build without
//!   a debug test tripping first.
//!
//! This generalizes the two hand-rolled `solve_get`/`solve_get_mut` helpers (`basis/sparse_lu/solve.rs`)
//! into one trait every hot path can call, and dovetails with the flat-CSC factorize kernel
//! (which indexes flat arrays unchecked throughout). See `Unchecked indexing on the hot paths — Einheit's inner loops — the LU factorize/solve, pricing, the ratio test, the DSE recurrence — index working vectors millions of times per solve, so they index without bounds checks, safe by construction rather than by a runtime check.`.
//!
//! ## Contract
//!
//! Every `i` passed to an `IndexUnchecked` accessor MUST satisfy `i < self.len()`. This is the
//! caller's invariant — the same invariant a `slice[i]` would panic on, only enforced in debug rather
//! than release. Convert a `[i]` site **only** when its index is in range by construction (a loop
//! `0..len`, an id the model guarantees, a factor step). If an index can be attacker-/input-derived
//! or is merely "probably" in range, keep the checked `[i]`.
//!
//! ```
//! use einheit_lp::unchecked::IndexUnchecked;
//! let mut v = vec![10.0_f64, 20.0, 30.0];
//! assert_eq!(v.iget(1), 20.0);          // `v[1]` by value, no release bounds check
//! *v.iget_mut(2) += 5.0;                // `v[2] += 5.0`
//! v.iset(0, 99.0);                      // `v[0] = 99.0`
//! assert_eq!(v.iref(0), &99.0);         // `&v[0]` (works for non-`Copy` too)
//! ```

// This module is the unchecked indexing itself: ADR 0004 (Hot-path zero-overhead policy).
#![allow(unsafe_code)]

/// Debug-checked unchecked indexing over a `[T]` (and thus `Vec<T>` / `Box<[T]>` / `[T; N]` via
/// deref/unsize). Bring it into scope (`use einheit_lp::unchecked::IndexUnchecked;`) to call the
/// accessors on any slice. See the module docs for the release-unchecked / debug-checked contract.
pub trait IndexUnchecked<T> {
    /// `self[i]` **by value** — the hot-path read for `Copy` elements (`f64`, `usize`, `u32`, `bool`).
    /// Release: `unsafe { *get_unchecked(i) }`, no range check. Debug: `debug_assert!(i < len)` first.
    fn iget(&self, i: usize) -> T
    where
        T: Copy;

    /// `&self[i]` — the reference read, for non-`Copy` elements (e.g. a row `Vec`) or where a borrow
    /// is wanted. Release: `unsafe { get_unchecked(i) }`. Debug: `debug_assert!(i < len)` first.
    fn iref(&self, i: usize) -> &T;

    /// `&mut self[i]` — the read-modify-write accessor (`*x.iget_mut(i) += …`). Release:
    /// `unsafe { get_unchecked_mut(i) }`. Debug: `debug_assert!(i < len)` first.
    fn iget_mut(&mut self, i: usize) -> &mut T;

    /// `self[i] = v` — the value write. Release: `unsafe { *get_unchecked_mut(i) = v }`. Debug:
    /// `debug_assert!(i < len)` first.
    fn iset(&mut self, i: usize, v: T);
}

impl<T> IndexUnchecked<T> for [T] {
    #[inline(always)]
    fn iget(&self, i: usize) -> T
    where
        T: Copy,
    {
        debug_assert!(
            i < self.len(),
            "iget: index {i} out of bounds for len {}",
            self.len()
        );
        // SAFETY: `i < self.len()` by the caller's construction invariant (re-checked above in debug).
        unsafe { *self.get_unchecked(i) }
    }

    #[inline(always)]
    fn iref(&self, i: usize) -> &T {
        debug_assert!(
            i < self.len(),
            "iref: index {i} out of bounds for len {}",
            self.len()
        );
        // SAFETY: `i < self.len()` by the caller's construction invariant (re-checked above in debug).
        unsafe { self.get_unchecked(i) }
    }

    #[inline(always)]
    fn iget_mut(&mut self, i: usize) -> &mut T {
        debug_assert!(
            i < self.len(),
            "iget_mut: index {i} out of bounds for len {}",
            self.len()
        );
        // SAFETY: `i < self.len()` by the caller's construction invariant (re-checked above in debug).
        unsafe { self.get_unchecked_mut(i) }
    }

    #[inline(always)]
    fn iset(&mut self, i: usize, v: T) {
        debug_assert!(
            i < self.len(),
            "iset: index {i} out of bounds for len {}",
            self.len()
        );
        // SAFETY: `i < self.len()` by the caller's construction invariant (re-checked above in debug).
        unsafe {
            *self.get_unchecked_mut(i) = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::IndexUnchecked;

    #[test]
    fn iget_reads_copy_values() {
        let v = [10.0_f64, 20.0, 30.0];
        assert_eq!(v.iget(0), 10.0);
        assert_eq!(v.iget(2), 30.0);
        // usize slice + array + boxed slice all resolve via deref/unsize to `[T]`.
        let ids = [7_usize, 8, 9];
        assert_eq!(ids.iget(1), 8);
        let boxed: Box<[u32]> = vec![1_u32, 2, 3].into_boxed_slice();
        assert_eq!(boxed.iget(2), 3);
    }

    #[test]
    fn iref_reads_non_copy() {
        let rows: Vec<Vec<(usize, f64)>> = vec![vec![(0, 1.0)], vec![(1, 2.0), (2, 3.0)]];
        assert_eq!(rows.iref(1).len(), 2);
        assert_eq!(rows.iref(0)[0], (0, 1.0));
    }

    #[test]
    fn iget_mut_and_iset_write() {
        let mut v = vec![1.0_f64, 2.0, 3.0];
        *v.iget_mut(1) += 10.0;
        v.iset(2, 99.0);
        assert_eq!(v, vec![1.0, 12.0, 99.0]);
    }

    #[test]
    fn matches_checked_indexing_across_the_slice() {
        // The accessors must agree with `[i]` at every in-range index (the whole point: same values,
        // no range check in release).
        let v: Vec<f64> = (0..64).map(|k| k as f64 * 1.5).collect();
        for i in 0..v.len() {
            assert_eq!(v.iget(i), v[i]);
            assert_eq!(v.iref(i), &v[i]);
        }
        let mut a = v.clone();
        for i in 0..a.len() {
            *a.iget_mut(i) *= 2.0;
        }
        let doubled: Vec<f64> = v.iter().map(|x| x * 2.0).collect();
        assert_eq!(a, doubled);
    }

    // The debug-guard arm: an out-of-range access MUST panic in a debug build (nextest/CI run debug),
    // which is what stops a bad index from ever reaching the release unchecked path. In a release test
    // build `debug_assertions` is off and the access would be UB, so gate the panic tests on it.
    #[cfg(debug_assertions)]
    mod debug_guard {
        use super::super::IndexUnchecked;

        #[test]
        #[should_panic(expected = "iget: index 3 out of bounds for len 3")]
        fn iget_oob_panics() {
            let v = [1.0_f64, 2.0, 3.0];
            let _ = v.iget(3);
        }

        #[test]
        #[should_panic(expected = "iref: index 5 out of bounds for len 3")]
        fn iref_oob_panics() {
            let v = [1.0_f64, 2.0, 3.0];
            let _ = v.iref(5);
        }

        #[test]
        #[should_panic(expected = "iget_mut: index 3 out of bounds for len 3")]
        fn iget_mut_oob_panics() {
            let mut v = [1.0_f64, 2.0, 3.0];
            let _ = v.iget_mut(3);
        }

        #[test]
        #[should_panic(expected = "iset: index 9 out of bounds for len 3")]
        fn iset_oob_panics() {
            let mut v = [1.0_f64, 2.0, 3.0];
            v.iset(9, 0.0);
        }
    }
}
