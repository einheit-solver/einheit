//! Behavioral gate for **hyper-sparse FTRAN/BTRAN** (milestone 3 Phase 1.5,
//! perf's task). Hyper-sparsity is the optimization that, when the right-hand
//! side and solution are sparse, makes the triangular solves touch only a
//! *fraction* of the factors instead of all `m` rows (Basis factorization — the inner-loop bottleneck of the einheit-lp: every simplex iteration solves against the factorized basis.).
//!
//! It is a **performance** change, but it must not alter the answer — and its
//! whole premise is observable: a sparse RHS on a sparse basis yields a sparse
//! solution. These tests pin that behavior through the public [`Basis`] API so
//! the optimization has a *behavioral* gate, not only a correctness one:
//!
//! * **Correctness is preserved** — a sparse RHS still solves to a small residual
//!   `‖B x − rhs‖∞`, and FTRAN/BTRAN still agree with the dense-inverse oracle.
//!   A hyper-sparse fast path that skips the wrong rows would break this first.
//! * **Sparsity is preserved** — on a structurally triangular basis the FTRAN of
//!   a unit RHS has exactly the support the structure dictates (the reachable
//!   set), not a dense fill. This is the signal that the sparse path computes the
//!   same sparse vector a dense solve would, with the zeros *exactly* zero.
//!
//! `ftran`/`btran` are dense-in / dense-out (`&[f64]` → `&mut [f64]`), so "touched
//! count" is not directly observable through the API; the **support of the output
//! vector** is the behavioral proxy, and it is the property a caller actually
//! depends on. Asserts numeric/support correctness, never internal traversal
//! order (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).

// Dense matrix helpers index a buffer by an explicit row/column counter — the
// index is the math; the range loop reads truer than an iterator adapter.
#![allow(clippy::needless_range_loop)]

use einheit::lp::basis::{Basis, BasisColumns, DenseInverse, SparseLu};

/// Residual / agreement tolerances. The bases here are well-conditioned
/// (unit-ish diagonals), so a correct solve lands far inside these.
const RESIDUAL_TOL: f64 = 1e-9;
const AGREE_TOL: f64 = 1e-9;

/// Tiny deterministic LCG (mirrors the other einheit-lp test binaries).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// Dense `m×m` basis that is also a [`BasisColumns`] view (column-major store).
struct DenseBasis {
    m: usize,
    a: Vec<f64>, // a[j*m + i] = B[i][j]
}

impl DenseBasis {
    fn zeros(m: usize) -> Self {
        Self {
            m,
            a: vec![0.0; m * m],
        }
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self.a[j * self.m + i]
    }
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[j * self.m + i] = v;
    }
    fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; m];
        for j in 0..m {
            let xj = x[j];
            if xj != 0.0 {
                for i in 0..m {
                    out[i] += self.at(i, j) * xj;
                }
            }
        }
        out
    }
}

impl BasisColumns for DenseBasis {
    fn len(&self) -> usize {
        self.m
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for r in 0..self.m {
            let v = self.at(r, i);
            if v != 0.0 {
                f(r, v);
            }
        }
    }
}

fn max_abs_diff(v: &[f64], w: &[f64]) -> f64 {
    v.iter()
        .zip(w)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Indices where `v` is nonzero (the support), with a tiny zero threshold so a
/// computed −0.0 / round-off speck doesn't count as support.
fn support(v: &[f64]) -> Vec<usize> {
    v.iter()
        .enumerate()
        .filter(|(_, x)| x.abs() > 1e-12)
        .map(|(i, _)| i)
        .collect()
}

/// A random **sparse, well-conditioned** basis: strong unit-ish diagonal plus a
/// few small off-diagonals (so FTRAN of a sparse RHS stays sparse).
fn sparse_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for i in 0..m {
        b.set(i, i, if rng.below(2) == 0 { 1.0 } else { -1.0 });
        for j in 0..m {
            if i != j && rng.below(20) < 1 {
                b.set(i, j, rng.uniform(-0.25, 0.25));
            }
        }
    }
    b
}

/// **Correctness under a sparse RHS.** A right-hand side with only a couple of
/// nonzeros must still FTRAN to a small residual and agree with the dense oracle.
/// This is the guard that a hyper-sparse fast path doesn't skip a row it needed.
#[test]
fn sparse_rhs_ftran_is_correct_and_matches_oracle() {
    let mut rng = Rng(0x_45A0_0001_0607_2026);
    for _ in 0..120u32 {
        let m = 4 + rng.below(20) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        let mut dense = DenseInverse::neg_identity(m);
        assert!(lu.refactorize(&b), "nonsingular");
        assert!(dense.refactorize(&b), "oracle nonsingular");

        // Sparse RHS: 1–3 nonzeros.
        let mut rhs = vec![0.0; m];
        let nnz = 1 + rng.below(3) as usize;
        for _ in 0..nnz {
            rhs[rng.below(m as u64) as usize] = rng.uniform(-5.0, 5.0);
        }

        let mut x_lu = vec![0.0; m];
        let mut x_de = vec![0.0; m];
        lu.ftran(&rhs, &mut x_lu);
        dense.ftran(&rhs, &mut x_de);

        let r = max_abs_diff(&b.mul_vec(&x_lu), &rhs);
        assert!(
            r <= RESIDUAL_TOL,
            "sparse-RHS FTRAN residual {r:e} (m = {m}, nnz = {nnz})"
        );
        let d = max_abs_diff(&x_lu, &x_de);
        assert!(
            d <= AGREE_TOL,
            "sparse-RHS FTRAN disagreement vs oracle {d:e} (m = {m})"
        );
    }
}

/// Same for BTRAN: a sparse RHS solves `Bᵀ y = rhs` correctly and matches oracle.
#[test]
fn sparse_rhs_btran_is_correct_and_matches_oracle() {
    let mut rng = Rng(0x_B7A0_0002_0607_2026);
    for _ in 0..120u32 {
        let m = 4 + rng.below(20) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        let mut dense = DenseInverse::neg_identity(m);
        assert!(lu.refactorize(&b), "nonsingular");
        assert!(dense.refactorize(&b), "oracle nonsingular");

        let mut rhs = vec![0.0; m];
        let nnz = 1 + rng.below(3) as usize;
        for _ in 0..nnz {
            rhs[rng.below(m as u64) as usize] = rng.uniform(-5.0, 5.0);
        }

        let mut y_lu = vec![0.0; m];
        let mut y_de = vec![0.0; m];
        lu.btran(&rhs, &mut y_lu);
        dense.btran(&rhs, &mut y_de);

        let d = max_abs_diff(&y_lu, &y_de);
        assert!(
            d <= AGREE_TOL,
            "sparse-RHS BTRAN disagreement vs oracle {d:e} (m = {m})"
        );
    }
}

/// **Sparsity is preserved** — the behavioral signature of hyper-sparsity. On a
/// *diagonal* basis, FTRAN of a unit RHS `eₖ` must be a single-nonzero vector
/// (support `{k}`): a correct solve touches only what the structure dictates and
/// leaves every other entry *exactly* zero. A fast path that filled the vector
/// densely (or a slow path with round-off leaking into the zeros) would widen the
/// support and fail here.
#[test]
fn diagonal_basis_keeps_unit_rhs_solution_sparse() {
    let mut rng = Rng(0x_D1A6_0003_0607_2026);
    for _ in 0..40u32 {
        let m = 3 + rng.below(20) as usize;
        // Pure diagonal basis with random nonzero diagonal entries.
        let mut b = DenseBasis::zeros(m);
        for i in 0..m {
            b.set(
                i,
                i,
                rng.uniform(0.5, 4.0) * if rng.below(2) == 0 { 1.0 } else { -1.0 },
            );
        }
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "diagonal basis is nonsingular");

        let k = rng.below(m as u64) as usize;
        let mut rhs = vec![0.0; m];
        rhs[k] = 1.0;

        let mut x = vec![0.0; m];
        lu.ftran(&rhs, &mut x);

        // Solution is e_k / B[k][k]: support is exactly {k}.
        assert_eq!(
            support(&x),
            vec![k],
            "diagonal FTRAN of e_{k} must have support {{{k}}}, got support {:?} (m = {m})",
            support(&x)
        );
        let expected = 1.0 / b.at(k, k);
        assert!(
            (x[k] - expected).abs() <= RESIDUAL_TOL,
            "x[{k}] = {} expected {expected}",
            x[k]
        );
    }
}

/// On a **lower-triangular** basis, FTRAN of `eₖ` has support contained in the
/// reachable set `{k, k+1, …, m−1}` (the structurally forced fill of a forward
/// solve) and is *exactly zero* above `k`. This is a stricter sparsity-structure
/// check than the diagonal case: a hyper-sparse solve must produce the same
/// support a dense forward-substitution would, no wider.
#[test]
fn lower_triangular_basis_bounds_unit_rhs_support() {
    let mut rng = Rng(0x_107A_0004_0607_2026);
    for _ in 0..40u32 {
        let m = 3 + rng.below(16) as usize;
        // Lower-triangular: B[i][j] nonzero only for j <= i, unit-ish diagonal.
        let mut b = DenseBasis::zeros(m);
        for i in 0..m {
            b.set(i, i, if rng.below(2) == 0 { 1.0 } else { -1.0 });
            for j in 0..i {
                if rng.below(4) < 1 {
                    b.set(i, j, rng.uniform(-0.5, 0.5));
                }
            }
        }
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "triangular basis is nonsingular");

        let k = rng.below(m as u64) as usize;
        let mut rhs = vec![0.0; m];
        rhs[k] = 1.0;

        let mut x = vec![0.0; m];
        lu.ftran(&rhs, &mut x);

        // Every entry strictly above k must be exactly zero (forward solve cannot
        // reach earlier rows from row k of a lower-triangular system).
        for (idx, &xi) in x.iter().enumerate().take(k) {
            assert!(
                xi.abs() <= 1e-12,
                "lower-triangular FTRAN of e_{k}: x[{idx}] = {xi} should be 0 (support leaked above k, m = {m})"
            );
        }
        // And the solve is still correct.
        let r = max_abs_diff(&b.mul_vec(&x), &rhs);
        assert!(
            r <= RESIDUAL_TOL,
            "triangular FTRAN residual {r:e} (m = {m})"
        );
    }
}
