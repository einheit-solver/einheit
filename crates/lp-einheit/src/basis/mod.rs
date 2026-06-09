//! Basis factorization — the pluggable [`Basis`] seam and its implementations.
//!
//! Every [`simplex`](crate::simplex) iteration solves two linear systems against the basis matrix
//! `B` (the columns of `[A | −I]` for the basic variables): **FTRAN** `B x = b` (forward) and
//! **BTRAN** `Bᵀ y = c` (backward). We maintain a factorization of `B` and *update* it cheaply
//! after each pivot rather than refactoring from scratch every step.
//!
//! ## The seam (ADR 0002)
//!
//! [`Basis`] is the strategy interface: a `BasisColumns` view of the current basic columns plus
//! FTRAN / BTRAN / a per-pivot `update` / a full `refactorize`. The driver is generic over it, so
//! the implementation is **statically dispatched** on the hot path (no trait-object cost) yet
//! swappable. Two implementations ship:
//!
//! - [`DenseInverse`] — the milestone 1–2 baseline: an explicit dense `B⁻¹` with a product-form
//!   (eta) update. `O(m²)` storage and per-pivot cost; correct but slow on real `m`.
//! - [`SparseLu`] — the milestone 3 sparse factorization (this module's reason to exist): a
//!   **Markowitz threshold-pivoting** sparse LU with sparse `L`/`U`, a **product-form eta file**
//!   for the per-pivot update, and **periodic / residual-triggered refactorize**. Phase 1 keeps
//!   the *simplest correct* update (eta/PFI); Forrest–Tomlin and hyper-sparsity are Phase 2.
//!
//! See `wiki/architecture/lp-einheit/basis-factorization.md`, `lp-data-layout.md`, `lp-numerics.md`.

mod sparse_lu;

pub use sparse_lu::SparseLu;

/// A read-only view of the current basis: for each basis position `i` (a row of `B`), the
/// nonzeros of the basic variable's column in `[A | −I]`, as `(row, value)`.
///
/// The driver owns the column store and the `basis[i]` → variable map; it hands the factorizer
/// this view to (re)build `B` without copying the matrix.
pub trait BasisColumns {
    /// Number of basis positions (== number of rows `m`).
    fn len(&self) -> usize;
    /// Whether the basis is empty (`m == 0`).
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Visit the nonzeros `(row, value)` of the column basic in position `i`.
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64));
}

/// The basis-factorization strategy (ADR 0002): FTRAN / BTRAN against a maintained factorization
/// of `B`, a cheap per-pivot `update`, and a from-scratch `refactorize`.
///
/// All solves are dense-in / dense-out for Phase 1 (hyper-sparse vectors are Phase 2). The driver
/// owns the working buffers and passes them in, so a solve never allocates on the hot path once
/// warmed.
pub trait Basis {
    /// Rebuild the factorization from scratch for the given basis columns. Returns `false` if the
    /// basis is numerically singular (no usable pivot) — the driver must not let that happen, but
    /// we report it rather than panic.
    fn refactorize(&mut self, cols: &dyn BasisColumns) -> bool;

    /// FTRAN: solve `B x = rhs`, writing `x` into `out` (length `m`).
    fn ftran(&self, rhs: &[f64], out: &mut [f64]);

    /// BTRAN: solve `Bᵀ y = rhs`, writing `y` into `out` (length `m`).
    fn btran(&self, rhs: &[f64], out: &mut [f64]);

    /// Update the factorization after the basic variable in position `leaving` is replaced by a
    /// column whose **pre-pivot FTRAN image** is `ftran_col` (so `ftran_col[leaving]` is the
    /// pivot). The product-form (eta) update: `B_new⁻¹ = E⁻¹ B⁻¹`.
    ///
    /// Returns `false` if the pivot is too small to use (numerically singular update); the driver
    /// should refactorize and retry, or treat the basis as singular.
    fn update(&mut self, leaving: usize, ftran_col: &[f64]) -> bool;

    /// Whether the factorization wants a refactorize before the next pivot (eta file grown past
    /// its budget, or accuracy/age limit). The driver checks this each iteration.
    fn needs_refactorize(&self) -> bool;

    /// Number of product-form updates accumulated since the last refactorize. The driver uses it to
    /// skip its residual check while the chain is too short to have drifted. Defaults to `0` for
    /// factorizations without an eta chain (e.g. the dense inverse).
    fn eta_count(&self) -> usize {
        0
    }
}

// ---------------------------------------------------------------------------------------------
// Dense inverse — the milestone 1–2 baseline, moved behind the seam unchanged in semantics.
// ---------------------------------------------------------------------------------------------

/// Explicit dense `B⁻¹`, row-major `m×m`, with a product-form (eta) update each pivot.
///
/// The *simplest correct* factorization (basis-factorization baseline): `O(m²)` storage and
/// per-pivot work. Kept as the reference implementation behind [`Basis`] — [`SparseLu`] is the
/// performance path; this stands as an oracle and a fallback for tiny `m`.
pub struct DenseInverse {
    m: usize,
    /// `binv[i*m + j]` — row-major inverse.
    binv: Vec<f64>,
}

impl DenseInverse {
    /// A dense inverse sized for `m` rows, initialized to the inverse of the all-logical starting
    /// basis (`−I`, whose inverse is `−I`).
    #[must_use]
    pub fn neg_identity(m: usize) -> Self {
        let mut binv = vec![0.0; m * m];
        for i in 0..m {
            binv[i * m + i] = -1.0;
        }
        Self { m, binv }
    }
}

impl Basis for DenseInverse {
    fn refactorize(&mut self, cols: &dyn BasisColumns) -> bool {
        // Build B dense (column-major in a row-major buffer) and invert by Gauss–Jordan with
        // partial pivoting. Only used by tiny instances / as a resync; not a hot path.
        let m = self.m;
        debug_assert_eq!(cols.len(), m);
        // a[i*m + j] = B[i][j]
        let mut a = vec![0.0; m * m];
        for j in 0..m {
            cols.column(j, &mut |row, val| a[row * m + j] = val);
        }
        let Some(inv) = gauss_jordan_inverse(&a, m) else {
            return false;
        };
        self.binv = inv;
        true
    }

    fn ftran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        for (i, oi) in out.iter_mut().enumerate() {
            let row = &self.binv[i * m..(i + 1) * m];
            *oi = row.iter().zip(rhs).map(|(&b, &vj)| b * vj).sum();
        }
    }

    fn btran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        out.iter_mut().for_each(|y| *y = 0.0);
        for (i, &ci) in rhs.iter().enumerate() {
            if ci != 0.0 {
                let row = &self.binv[i * m..(i + 1) * m];
                for (yj, &bij) in out.iter_mut().zip(row) {
                    *yj += bij * ci;
                }
            }
        }
    }

    fn update(&mut self, leaving: usize, ftran_col: &[f64]) -> bool {
        let p = ftran_col[leaving];
        if p == 0.0 {
            return false;
        }
        let m = self.m;
        let pr = leaving * m;
        let inv_p = 1.0 / p;
        for x in &mut self.binv[pr..pr + m] {
            *x *= inv_p;
        }
        let pivot_row: Vec<f64> = self.binv[pr..pr + m].to_vec();
        for (i, &factor) in ftran_col.iter().enumerate() {
            if i == leaving || factor == 0.0 {
                continue;
            }
            let ir = i * m;
            for (x, &pj) in self.binv[ir..ir + m].iter_mut().zip(&pivot_row) {
                *x -= factor * pj;
            }
        }
        true
    }

    fn needs_refactorize(&self) -> bool {
        // The dense inverse carries no eta file; it never asks to refactorize on its own.
        false
    }
}

/// Invert an `m×m` row-major matrix by Gauss–Jordan with partial pivoting. `None` if singular.
fn gauss_jordan_inverse(a: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut work = a.to_vec();
    let mut inv = vec![0.0; m * m];
    for i in 0..m {
        inv[i * m + i] = 1.0;
    }
    for col in 0..m {
        // Partial pivot: largest magnitude in this column at or below the diagonal.
        let mut piv = col;
        let mut best = work[col * m + col].abs();
        for r in (col + 1)..m {
            let v = work[r * m + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best == 0.0 {
            return None;
        }
        if piv != col {
            for j in 0..m {
                work.swap(col * m + j, piv * m + j);
                inv.swap(col * m + j, piv * m + j);
            }
        }
        let d = work[col * m + col];
        let inv_d = 1.0 / d;
        for j in 0..m {
            work[col * m + j] *= inv_d;
            inv[col * m + j] *= inv_d;
        }
        for r in 0..m {
            if r == col {
                continue;
            }
            let f = work[r * m + col];
            if f == 0.0 {
                continue;
            }
            for j in 0..m {
                work[r * m + j] -= f * work[col * m + j];
                inv[r * m + j] -= f * inv[col * m + j];
            }
        }
    }
    Some(inv)
}
