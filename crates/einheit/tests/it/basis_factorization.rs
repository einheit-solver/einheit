//! Unit-level correctness tests for the [`basis`](einheit::lp::basis) factorization
//! seam (ADR 0002 (Pluggable strategies)) — the sparse LU that replaces the dense `B⁻¹` in milestone 3.
//!
//! These drive the factorizer **directly** through the [`Basis`] trait, against a
//! basis we construct, so they pin down the linear-algebra contract the simplex
//! relies on every iteration (Basis factorization — the inner-loop bottleneck of the einheit-lp: every simplex iteration solves against the factorized basis., LP numerics — how the einheit-lp stays accurate, the engine-specific application of general numerical-stability practice.):
//!
//! * **FTRAN residual** — `‖B x − a‖∞` small after solving `B x = a`.
//! * **BTRAN residual** — `‖Bᵀ y − c‖∞` small after solving `Bᵀ y = c`.
//! * **Multiply-back is identity** — solving against `B`'s own columns recovers
//!   the unit vectors `eⱼ`.
//! * **SparseLu agrees with the DenseInverse oracle** — both `Basis` impls return
//!   the same FTRAN/BTRAN solution for the same `B` (cross-check, not a
//!   tautology: two independent factorizations must agree).
//! * **Refactorize accuracy** — a fresh `refactorize` reproduces the same solves
//!   (the resync the driver leans on for drift control stays exact).
//! * **Threshold-pivoting stability** — on an ill-conditioned basis the LU's
//!   Markowitz threshold test still yields a small *scaled* residual; a digit-
//!   losing pivot choice would blow it up (Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest.).
//!
//! No external crate — a seeded LCG mirrors the other test binaries. All checks
//! are on numeric residuals / agreement, never on internal pivot order
//! (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)): the LU may pivot however it likes as long as the solves are
//! correct.

// Dense matrix / linear-algebra helpers below index a buffer by an explicit
// row/column counter — the index *is* the math (`a[j*m + i]`, `out[i] += …`), so
// the range loop reads truer than an iterator adapter. Suppress the lint here
// rather than obscure the matrix code.
#![allow(clippy::needless_range_loop)]

use einheit::lp::basis::{Basis, BasisColumns, DenseInverse, SparseLu};

/// Residual bound for a well-conditioned basis. The random bases here are
/// diagonally dominant, so a backward-stable factorization lands far inside this.
const RESIDUAL_TOL: f64 = 1e-9;

/// Agreement bound between the two `Basis` implementations on the same `B`.
const AGREE_TOL: f64 = 1e-7;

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

/// A dense `m×m` basis matrix that also serves as a [`BasisColumns`] view, so the
/// same object both feeds the factorizer and computes the reference `B x` / `Bᵀ y`
/// the residuals are measured against. Column-major access via `col(j)`.
struct DenseBasis {
    m: usize,
    /// Column-major: `a[j*m + i]` is `B[i][j]` (row `i`, column `j`).
    a: Vec<f64>,
}

impl DenseBasis {
    fn zeros(m: usize) -> Self {
        Self {
            m,
            a: vec![0.0; m * m],
        }
    }
    #[inline]
    fn at(&self, i: usize, j: usize) -> f64 {
        self.a[j * self.m + i]
    }
    #[inline]
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[j * self.m + i] = v;
    }
    /// `B x`.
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
    /// `Bᵀ y`.
    fn transpose_mul_vec(&self, y: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; m];
        for j in 0..m {
            let mut s = 0.0;
            for i in 0..m {
                s += self.at(i, j) * y[i];
            }
            out[j] = s;
        }
        out
    }
    /// Column `j` as a dense vector.
    fn column_vec(&self, j: usize) -> Vec<f64> {
        (0..self.m).map(|i| self.at(i, j)).collect()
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

/// `‖v − w‖∞`.
fn max_abs_diff(v: &[f64], w: &[f64]) -> f64 {
    v.iter()
        .zip(w)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// `‖v‖∞`.
fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// A random diagonally-dominant (hence nonsingular, well-conditioned) sparse
/// basis — a stand-in for a typical simplex basis without a singular-draw loop.
fn random_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for i in 0..m {
        let mut off = 0.0;
        for j in 0..m {
            if i != j && rng.below(10) < 3 {
                let v = rng.uniform(-1.0, 1.0);
                b.set(i, j, v);
                off += v.abs();
            }
        }
        let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
        b.set(i, i, sign * (off + rng.uniform(1.0, 3.0)));
    }
    b
}

/// A nonsingular basis that is **not** diagonally dominant — a random permutation
/// matrix (guarantees a nonzero in every row and column, hence nonsingular and
/// well-conditioned) plus sparse off-diagonal fill. Because there is no dominant
/// diagonal, the Markowitz elimination must do *real* pivoting and generate
/// genuine fill — the code path that mishandles bookkeeping (the 25fv47 "empty
/// live row" / `col_cnt` desync class of bug) and that a diagonally-dominant
/// generator never stresses. The permutation skeleton keeps every draw solvable
/// without a rejection loop.
fn random_permuted_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    // Random permutation via Fisher–Yates: a unit (±1) entry at (perm[j], j).
    let mut perm: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        let k = rng.below((i + 1) as u64) as usize;
        perm.swap(i, k);
    }
    for j in 0..m {
        let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
        b.set(perm[j], j, sign * rng.uniform(1.0, 4.0));
    }
    // Sparse off-diagonal fill, small enough not to overwhelm the permutation
    // skeleton's invertibility but dense enough to force fill during elimination.
    for i in 0..m {
        for j in 0..m {
            if b.at(i, j) == 0.0 && rng.below(10) < 2 {
                b.set(i, j, rng.uniform(-0.4, 0.4));
            }
        }
    }
    b
}

/// FTRAN against the sparse LU: solve `B x = a`, residual `‖B x − a‖∞` small.
#[test]
fn sparse_lu_ftran_residual_is_small() {
    let mut rng = Rng(0x_5A4E_0001_0607_2026);
    for _ in 0..120u32 {
        let m = 2 + rng.below(16) as usize;
        let b = random_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(
            lu.refactorize(&b),
            "diagonally dominant basis is nonsingular"
        );

        let a: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
        let mut x = vec![0.0; m];
        lu.ftran(&a, &mut x);

        let r = max_abs_diff(&b.mul_vec(&x), &a);
        assert!(
            r <= RESIDUAL_TOL,
            "SparseLu FTRAN residual ‖Bx − a‖∞ = {r:e} > {RESIDUAL_TOL:e} (m = {m})"
        );
    }
}

/// BTRAN against the sparse LU: solve `Bᵀ y = c`, residual `‖Bᵀ y − c‖∞` small.
#[test]
fn sparse_lu_btran_residual_is_small() {
    let mut rng = Rng(0x_B7A4_0002_0607_2026);
    for _ in 0..120u32 {
        let m = 2 + rng.below(16) as usize;
        let b = random_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "nonsingular");

        let c: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
        let mut y = vec![0.0; m];
        lu.btran(&c, &mut y);

        let r = max_abs_diff(&b.transpose_mul_vec(&y), &c);
        assert!(
            r <= RESIDUAL_TOL,
            "SparseLu BTRAN residual ‖Bᵀy − c‖∞ = {r:e} > {RESIDUAL_TOL:e} (m = {m})"
        );
    }
}

/// Solving the sparse LU against `B`'s own columns recovers the unit vectors —
/// "FTRAN then multiply-back ≈ identity" in its sharpest form: `B⁻¹ B = I`.
#[test]
fn sparse_lu_solve_against_own_columns_is_identity() {
    let mut rng = Rng(0x_1DEE_0003_0607_2026);
    for _ in 0..30u32 {
        let m = 2 + rng.below(12) as usize;
        let b = random_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "nonsingular");

        for j in 0..m {
            let aj = b.column_vec(j);
            let mut x = vec![0.0; m];
            lu.ftran(&aj, &mut x);
            for (k, &xk) in x.iter().enumerate() {
                let expected = if k == j { 1.0 } else { 0.0 };
                let diff = (xk - expected).abs();
                assert!(
                    diff <= RESIDUAL_TOL,
                    "B⁻¹ a_{j} should be e_{j}: x[{k}] = {xk} (|Δ| = {diff:e}, m = {m})"
                );
            }
        }
    }
}

/// The sparse LU and the dense-inverse oracle must return the **same** FTRAN and
/// BTRAN solutions for the same basis — two independently-derived factorizations
/// agreeing is a strong correctness signal that neither is subtly wrong.
#[test]
fn sparse_lu_agrees_with_dense_inverse_oracle() {
    let mut rng = Rng(0x_0AC1_0004_0607_2026);
    for _ in 0..120u32 {
        let m = 2 + rng.below(16) as usize;
        let b = random_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        let mut dense = DenseInverse::neg_identity(m);
        assert!(lu.refactorize(&b), "LU nonsingular");
        assert!(dense.refactorize(&b), "dense nonsingular");

        let rhs: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();

        let mut x_lu = vec![0.0; m];
        let mut x_de = vec![0.0; m];
        lu.ftran(&rhs, &mut x_lu);
        dense.ftran(&rhs, &mut x_de);
        let df = max_abs_diff(&x_lu, &x_de);
        assert!(
            df <= AGREE_TOL,
            "FTRAN disagreement SparseLu vs DenseInverse = {df:e} > {AGREE_TOL:e} (m = {m})"
        );

        let mut y_lu = vec![0.0; m];
        let mut y_de = vec![0.0; m];
        lu.btran(&rhs, &mut y_lu);
        dense.btran(&rhs, &mut y_de);
        let db = max_abs_diff(&y_lu, &y_de);
        assert!(
            db <= AGREE_TOL,
            "BTRAN disagreement SparseLu vs DenseInverse = {db:e} > {AGREE_TOL:e} (m = {m})"
        );
    }
}

/// Refactorizing from scratch must reproduce the same solve — the resync the
/// driver uses for drift control is exact, not a fresh source of error. We solve,
/// refactorize the *same* basis again, and check the solution is unchanged.
#[test]
fn refactorize_reproduces_the_same_solution() {
    let mut rng = Rng(0x_4EFA_0005_0607_2026);
    for _ in 0..60u32 {
        let m = 2 + rng.below(14) as usize;
        let b = random_basis(&mut rng, m);
        let rhs: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();

        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "nonsingular");
        let mut x1 = vec![0.0; m];
        lu.ftran(&rhs, &mut x1);

        // Refactorize the identical basis; the solve must be (essentially) identical.
        assert!(lu.refactorize(&b), "re-refactorize nonsingular");
        let mut x2 = vec![0.0; m];
        lu.ftran(&rhs, &mut x2);

        let d = max_abs_diff(&x1, &x2);
        assert!(
            d <= RESIDUAL_TOL,
            "refactorize changed the FTRAN solution by {d:e} (m = {m})"
        );
    }
}

/// After a column update (one product-form eta), FTRAN must solve against the
/// **new** basis. We replace column `leaving` of `B` with a fresh column `q`,
/// drive the LU's `update` with the pre-pivot FTRAN image of `q`, and check the
/// updated factorization solves `B' x = a` with a small residual against the
/// explicitly-modified basis `B'`. This is the per-pivot path the simplex hits
/// every iteration.
#[test]
fn product_form_update_tracks_a_column_replacement() {
    let mut rng = Rng(0x_07DA_0006_0607_2026);
    let mut checked = 0u32;
    for _ in 0..80u32 {
        let m = 3 + rng.below(12) as usize;
        let b = random_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "nonsingular");

        // A new column q (kept modest so B' stays well-conditioned).
        let q: Vec<f64> = (0..m).map(|_| rng.uniform(-2.0, 2.0)).collect();
        // Pre-pivot FTRAN image d = B⁻¹ q; the pivot is d[leaving].
        let mut d = vec![0.0; m];
        lu.ftran(&q, &mut d);

        let leaving = rng.below(m as u64) as usize;
        if d[leaving].abs() <= 1e-6 {
            continue; // would-be tiny pivot: skip (the driver would pick another)
        }
        // Form B' = B with column `leaving` replaced by q.
        let mut bp = DenseBasis::zeros(m);
        bp.a.copy_from_slice(&b.a);
        for i in 0..m {
            bp.set(i, leaving, q[i]);
        }

        let q_sparse: Vec<(usize, f64)> = q
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(i, &v)| (i, v))
            .collect();
        assert!(
            lu.update(leaving, &d, &q_sparse),
            "update with a usable pivot succeeds"
        );

        // FTRAN against the updated factorization must now solve B' x = a.
        let a: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
        let mut x = vec![0.0; m];
        lu.ftran(&a, &mut x);
        let r = max_abs_diff(&bp.mul_vec(&x), &a);
        assert!(
            r <= 1e-7,
            "post-update FTRAN residual ‖B'x − a‖∞ = {r:e} (m = {m}, leaving = {leaving})"
        );
        checked += 1;
    }
    assert!(
        checked > 0,
        "exercised at least one column-replacement update"
    );
}

/// Threshold pivoting on an **ill-conditioned** basis: diagonal entries span many
/// orders of magnitude. The Markowitz threshold test (`|a| ≥ τ·col-max`) must
/// still pick stable pivots so the *scaled* residual stays near machine epsilon —
/// a naive "smallest Markowitz score" choice that ignored magnitude would lose
/// digits here (Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest., LP numerics — how the einheit-lp stays accurate, the engine-specific application of general numerical-stability practice.).
#[test]
fn threshold_pivoting_keeps_ill_conditioned_solve_accurate() {
    let mut rng = Rng(0x_111C_0007_0607_2026);
    let mut checked = 0u32;
    for _ in 0..60u32 {
        let m = 3 + rng.below(8) as usize;
        let mut b = DenseBasis::zeros(m);
        for i in 0..m {
            let scale = 10f64.powf(rng.uniform(-5.0, 5.0));
            let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            b.set(i, i, sign * scale);
            for j in 0..m {
                if i != j && rng.below(10) < 2 {
                    b.set(i, j, rng.uniform(-1.0, 1.0) * scale * 0.1);
                }
            }
        }
        let mut lu = SparseLu::new(m);
        if !lu.refactorize(&b) {
            continue; // a pathological draw came out singular; skip
        }

        let a: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
        let mut x = vec![0.0; m];
        lu.ftran(&a, &mut x);

        let resid = max_abs_diff(&b.mul_vec(&x), &a);
        let norm_b = b.a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let scaled = resid / (norm_b * norm_inf(&x) + norm_inf(&a) + f64::MIN_POSITIVE);
        assert!(
            scaled <= 1e-10,
            "ill-conditioned scaled FTRAN residual {scaled:e} (raw {resid:e}, m = {m})"
        );
        checked += 1;
    }
    assert!(checked > 0, "at least one ill-conditioned LU solved");
}

/// The sharpest fill-stress: many **non-diagonally-dominant** nonsingular bases
/// (random permutation + sparse fill) factored and solved both ways. This drives
/// the Markowitz pivot selection and fill bookkeeping the way a real LP basis does
/// — the path where a lost-nonzero / `col_cnt` desync surfaces as a *spurious
/// singular* (`refactorize` returning false on an invertible basis) or a wrong
/// solve. Two assertions guard both failure modes:
///
/// * `refactorize` must **succeed** — these bases are nonsingular by construction,
///   so a `false` return is the spurious-singular bug (the 25fv47 family).
/// * the LU FTRAN/BTRAN must **agree with the dense oracle** — a completed-but-
///   wrong factorization (a dropped fill entry) shows up as disagreement.
#[test]
fn sparse_lu_handles_non_diagonally_dominant_fill() {
    let mut rng = Rng(0x_F111_0008_0607_2026);
    for trial in 0..200u32 {
        let m = 3 + rng.below(22) as usize; // 3..=24
        let b = random_permuted_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        let mut dense = DenseInverse::neg_identity(m);
        assert!(
            lu.refactorize(&b),
            "trial {trial}: SparseLu wrongly reported a nonsingular \
             (permutation+fill) basis as singular — spurious-singular / lost-fill bug (m = {m})"
        );
        assert!(
            dense.refactorize(&b),
            "trial {trial}: oracle factorize (m = {m})"
        );

        let rhs: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();

        let mut x_lu = vec![0.0; m];
        let mut x_de = vec![0.0; m];
        lu.ftran(&rhs, &mut x_lu);
        dense.ftran(&rhs, &mut x_de);
        let df = max_abs_diff(&x_lu, &x_de);
        assert!(
            df <= AGREE_TOL,
            "trial {trial}: FTRAN disagreement on fill-heavy basis = {df:e} (m = {m})"
        );
        // Independently: the FTRAN residual against B itself must be small.
        let r = max_abs_diff(&b.mul_vec(&x_lu), &rhs);
        assert!(
            r <= RESIDUAL_TOL,
            "trial {trial}: FTRAN residual ‖Bx − a‖∞ = {r:e} on fill-heavy basis (m = {m})"
        );

        let mut y_lu = vec![0.0; m];
        let mut y_de = vec![0.0; m];
        lu.btran(&rhs, &mut y_lu);
        dense.btran(&rhs, &mut y_de);
        let db = max_abs_diff(&y_lu, &y_de);
        assert!(
            db <= AGREE_TOL,
            "trial {trial}: BTRAN disagreement on fill-heavy basis = {db:e} (m = {m})"
        );
    }
}

/// Part 2: every Markowitz search mode must produce a valid, threshold-stable factorization —
/// different pivot *orders*, but the same `B⁻¹` action. The most aggressive cap (1 = accept the
/// first stable candidate found in count order), the default cap (8), and the **exact** oracle
/// mode (`with_exact_search` — which also keeps the debug per-step exhaustive-argmin assert
/// exercised by the suite now that the capped search is the default) are all driven over the
/// fill-heavy permuted bases, and must factor (no spurious singular), agree with the dense
/// oracle, and keep tiny residuals.
#[test]
fn candidate_limited_search_factors_correctly() {
    let mut rng = Rng(0x_49B2_0005_0610_2026);
    // `None` = exact mode; `Some(n)` = capped at n.
    for &limit in &[Some(1usize), Some(8), None] {
        for trial in 0..120u32 {
            let m = 3 + rng.below(22) as usize; // 3..=24
            let b = if rng.below(2) == 0 {
                random_basis(&mut rng, m)
            } else {
                random_permuted_basis(&mut rng, m)
            };

            let mut lu = match limit {
                Some(n) => SparseLu::with_search_limit(m, n),
                None => SparseLu::with_exact_search(m),
            };
            let mut dense = DenseInverse::neg_identity(m);
            assert!(
                lu.refactorize(&b),
                "trial {trial}: limited search (limit {limit:?}) wrongly reported a \
                 nonsingular basis as singular (m = {m})"
            );
            assert!(
                dense.refactorize(&b),
                "trial {trial}: oracle factorize (m = {m})"
            );

            let rhs: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();

            let mut x_lu = vec![0.0; m];
            let mut x_de = vec![0.0; m];
            lu.ftran(&rhs, &mut x_lu);
            dense.ftran(&rhs, &mut x_de);
            let df = max_abs_diff(&x_lu, &x_de);
            assert!(
                df <= AGREE_TOL,
                "trial {trial}: FTRAN disagreement under limit {limit:?} = {df:e} (m = {m})"
            );
            let r = max_abs_diff(&b.mul_vec(&x_lu), &rhs);
            assert!(
                r <= RESIDUAL_TOL,
                "trial {trial}: FTRAN residual under limit {limit:?} = {r:e} (m = {m})"
            );

            let mut y_lu = vec![0.0; m];
            let mut y_de = vec![0.0; m];
            lu.btran(&rhs, &mut y_lu);
            dense.btran(&rhs, &mut y_de);
            let db = max_abs_diff(&y_lu, &y_de);
            assert!(
                db <= AGREE_TOL,
                "trial {trial}: BTRAN disagreement under limit {limit:?} = {db:e} (m = {m})"
            );
        }
    }
}

/// A **near-rank-deficient** (near-singular) basis: a well-conditioned diagonally
/// dominant start with ONE row overwritten as a near-linear-combination of two
/// *other* rows plus a tiny `eps` perturbation. Row `k` then sits within `eps` of
/// the span of rows `p`, `q`, so the smallest singular value collapses to ~`eps`
/// and the condition number climbs to ~`1/eps`. Distinct from
/// [`threshold_pivoting_keeps_ill_conditioned_solve_accurate`], which stresses
/// ill-*scaling* (entries spanning many orders of magnitude): this basis is
/// well-*scaled* but nearly *rank-deficient*, the regime where a small pivot forces
/// large multipliers and elimination *growth* — the exact place a factorize-kernel
/// rewrite can silently trade accuracy for speed. Returns the basis and its `eps`.
fn near_singular_basis(rng: &mut Rng, m: usize) -> (DenseBasis, f64) {
    debug_assert!(m >= 3, "need three distinct rows for a near-dependency");
    let mut b = random_basis(rng, m); // well-conditioned, diagonally dominant
    // Victim row k and two distinct source rows p, q (all < m).
    let k = rng.below(m as u64) as usize;
    let mut p = rng.below(m as u64) as usize;
    while p == k {
        p = rng.below(m as u64) as usize;
    }
    let mut q = rng.below(m as u64) as usize;
    while q == k || q == p {
        q = rng.below(m as u64) as usize;
    }
    // eps spans singular (rejected by refactorize) to merely ill-conditioned — the
    // survivors of `refactorize` are the near-singular-but-usable draws we gate.
    let eps = 10f64.powf(rng.uniform(-11.0, -4.0));
    let cp = rng.uniform(-2.0, 2.0);
    let cq = rng.uniform(-2.0, 2.0);
    for j in 0..m {
        let v = cp * b.at(p, j) + cq * b.at(q, j) + eps * rng.uniform(-1.0, 1.0);
        b.set(k, j, v);
    }
    (b, eps)
}

/// **Near-singular residual property gate** (the/factorize-kernel rewrite
/// pre-req). On many random near-rank-deficient bases (κ ~ 1/eps), the LU FTRAN and
/// BTRAN must keep a small *scaled* residual — the backward-stability invariant that
/// any correct factorization satisfies, whatever its pivot order (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
/// At κ this large the *solution* `x` is legitimately inaccurate (forward error ~
/// κ·ε), so we assert only that `B x ≈ a` / `Bᵀ y ≈ c` in the scaled (backward) sense
/// — the property a stable solve holds and a growth-blowing pivot choice violates.
/// This catches a rewrite that sails past the well-conditioned draws + the fixed
/// ill-conditioned cases but loses digits on a tiny pivot.
///
/// Two self-guards keep the gate honest: enough draws must survive `refactorize`
/// (else a pivot-tolerance drift silently empties the test), and at least one draw
/// must be *genuinely* near-singular (a large FTRAN amplification `‖x‖/‖a‖`) so we
/// are not vacuously testing benign matrices.
#[test]
fn near_singular_lu_keeps_a_small_scaled_residual() {
    // Backward-stable bar: a correct LU keeps the scaled residual near machine
    // epsilon regardless of κ. The bound catches a *wrong* solve (digit loss), not
    // a tolerance edge — the carry lands orders of magnitude inside it (see the
    // `worst_*` diagnostic printed under `--nocapture`). Calibrated on the carry
    // (400 draws, κ up to ~1e12): worst FTRAN 4.6e-15, worst BTRAN 5.7e-14 — so
    // `1e-10` sits ~1700x above the observed worst (robust to cross-seed/platform
    // FP drift) yet ~4 orders under the 1e-6+ a growth-blowing pivot would produce.
    // Matches the sibling `threshold_pivoting_…` scaled-residual bound.
    const SCALED_RESID_TOL: f64 = 1e-10;
    let mut rng = Rng(0x_9EA5_0912_0607_2026);
    let mut checked = 0u32;
    let (mut worst_ftran, mut worst_btran, mut worst_amp) = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..400u32 {
        let m = 3 + rng.below(20) as usize; // 3..=22
        let (b, _eps) = near_singular_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        if !lu.refactorize(&b) {
            continue; // too near-singular for the kernel's pivot tolerance — skip
        }
        let norm_b = norm_inf(&b.a); // max |entry|, the scaling the residual is measured against

        // FTRAN: B x = a. Scaled residual ‖B x − a‖∞ / (‖B‖·‖x‖ + ‖a‖).
        let a: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
        let mut x = vec![0.0; m];
        lu.ftran(&a, &mut x);
        let rf = max_abs_diff(&b.mul_vec(&x), &a);
        let sf = rf / (norm_b * norm_inf(&x) + norm_inf(&a) + f64::MIN_POSITIVE);

        // BTRAN: Bᵀ y = c. Scaled residual ‖Bᵀ y − c‖∞ / (‖B‖·‖y‖ + ‖c‖).
        let c: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
        let mut y = vec![0.0; m];
        lu.btran(&c, &mut y);
        let rb = max_abs_diff(&b.transpose_mul_vec(&y), &c);
        let sb = rb / (norm_b * norm_inf(&y) + norm_inf(&c) + f64::MIN_POSITIVE);

        // Amplification ‖x‖/‖a‖ is the conditioning proxy: large ⇒ genuinely near-singular.
        let amp = norm_inf(&x) / (norm_inf(&a) + f64::MIN_POSITIVE);
        worst_ftran = worst_ftran.max(sf);
        worst_btran = worst_btran.max(sb);
        worst_amp = worst_amp.max(amp);

        assert!(
            sf <= SCALED_RESID_TOL,
            "near-singular FTRAN scaled residual {sf:e} (raw {rf:e}, m = {m}, amp {amp:e})"
        );
        assert!(
            sb <= SCALED_RESID_TOL,
            "near-singular BTRAN scaled residual {sb:e} (raw {rb:e}, m = {m}, amp {amp:e})"
        );
        checked += 1;
    }
    eprintln!(
        "near_singular_lu: checked={checked} worst_ftran={worst_ftran:e} \
         worst_btran={worst_btran:e} worst_amp={worst_amp:e}"
    );
    assert!(
        checked >= 50,
        "only {checked} near-singular draws survived refactorize — pivot-tolerance drift \
         has emptied the gate; widen the eps range or lower the singular cutoff"
    );
    assert!(
        worst_amp >= 1.0e3,
        "no genuinely near-singular draw exercised (worst amplification {worst_amp:e}) — \
         the generator is producing benign matrices and the gate is vacuous"
    );
}
