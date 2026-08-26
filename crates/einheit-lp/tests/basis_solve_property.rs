//! Property tests for the **basis linear-algebra contract** that the
//! Basis factorization — the inner-loop bottleneck of the einheit-lp: every simplex iteration solves against the factorized basis. must satisfy, independent of *how* it is implemented
//! (dense `B⁻¹` today, sparse LU after milestone 3 — ADR 0002 (Pluggable strategies)).
//!
//! Every simplex iteration solves two systems against the basis `B`:
//! **FTRAN** `B x = a` (forward) and **BTRAN** `Bᵀ y = c` (backward). Whatever
//! factorization the solver carries, those solves must obey two invariants that
//! are *properties of `B`*, not of the run (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)):
//!
//! * **Residual bound** — the computed `x` satisfies `‖B x − a‖∞` small, and the
//!   computed `y` satisfies `‖Bᵀ y − c‖∞` small (LP numerics — how the einheit-lp stays accurate, the engine-specific application of general numerical-stability practice. residual gate).
//! * **Multiply-back is identity** — solving `B x = a` then forming `B x` returns
//!   `a` (round-trip), and solving with the columns of `B` themselves as RHS
//!   recovers the identity vectors `eⱼ`.
//!
//! This file is a **dense reference oracle**: it generates many random sparse
//! invertible bases and solves `B x = a` / `Bᵀ y = c` with partial-pivoted dense
//! Gaussian elimination, then asserts both invariants. It is the cross-check the
//! sparse LU is held to — when the LU is exposed as a unit-testable surface, the
//! same `dense_solve` here is the reference its `ftran`/`btran` are compared
//! against. No external crate: a seeded LCG mirrors `solve_invariants.rs`.

// The dense matrix helpers index a buffer by an explicit row/column counter — the
// index *is* the math, so the range loop reads truer than an iterator adapter.
#![allow(clippy::needless_range_loop)]

/// Tight residual bound for a well-conditioned random basis. The bases here are
/// diagonally-dominant by construction (see [`random_sparse_basis`]), so a
/// backward-stable solve lands far inside this; the bound exists to catch a
/// *wrong* solve, not to ride a tolerance edge.
const RESIDUAL_TOL: f64 = 1e-9;

/// Tiny deterministic LCG — reproducible bases, no extern crate (mirrors the
/// generator in `solve_invariants.rs`).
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

/// A dense `m×m` matrix in row-major order — the reference representation. The
/// real solver stores `B` sparsely; here we keep it dense so the oracle is
/// obviously correct.
struct Matrix {
    m: usize,
    a: Vec<f64>, // row-major, a[i*m + j]
}

impl Matrix {
    fn zeros(m: usize) -> Self {
        Self {
            m,
            a: vec![0.0; m * m],
        }
    }
    #[inline]
    fn get(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.m + j]
    }
    #[inline]
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.m + j] = v;
    }

    /// `B x` for a dense vector `x`.
    fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; m];
        for (i, oi) in out.iter_mut().enumerate() {
            let mut s = 0.0;
            for (j, &xj) in x.iter().enumerate() {
                s += self.get(i, j) * xj;
            }
            *oi = s;
        }
        out
    }

    /// `Bᵀ y` for a dense vector `y`.
    fn transpose_mul_vec(&self, y: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; m];
        for j in 0..m {
            let mut s = 0.0;
            for (i, &yi) in y.iter().enumerate() {
                s += self.get(i, j) * yi;
            }
            out[j] = s;
        }
        out
    }

    /// Column `j` of `B` as a dense vector — a natural FTRAN RHS (`B x = a_j`
    /// must recover `eⱼ`).
    fn column(&self, j: usize) -> Vec<f64> {
        (0..self.m).map(|i| self.get(i, j)).collect()
    }
}

/// Solve a dense linear system `A z = b` by Gaussian elimination with partial
/// pivoting — the reference solver the LU's FTRAN/BTRAN are checked against.
/// Returns `None` if `A` is numerically singular (no usable pivot), so callers
/// can resample rather than assert on a degenerate basis.
fn dense_solve(a: &Matrix, b: &[f64]) -> Option<Vec<f64>> {
    let m = a.m;
    // Working augmented copy [A | b].
    let mut w = a.a.clone();
    let mut rhs = b.to_vec();
    let at = |w: &[f64], i: usize, j: usize| w[i * m + j];

    let mut perm: Vec<usize> = (0..m).collect();
    for col in 0..m {
        // Partial pivot: largest magnitude in this column at/below the diagonal.
        let mut piv = col;
        let mut best = at(&w, perm[col], col).abs();
        for (r, &pr) in perm.iter().enumerate().skip(col + 1) {
            let v = at(&w, pr, col).abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best <= 1e-14 {
            return None; // singular
        }
        perm.swap(col, piv);
        let pr = perm[col];
        let pivot = at(&w, pr, col);
        for &rr in &perm[col + 1..] {
            let factor = at(&w, rr, col) / pivot;
            if factor != 0.0 {
                for c in col..m {
                    let v = at(&w, rr, c) - factor * at(&w, pr, c);
                    w[rr * m + c] = v;
                }
                rhs[rr] -= factor * rhs[pr];
            }
        }
    }

    // Back-substitution over the permuted rows.
    let mut z = vec![0.0; m];
    for col in (0..m).rev() {
        let pr = perm[col];
        let mut s = rhs[pr];
        for c in col + 1..m {
            s -= at(&w, pr, c) * z[c];
        }
        z[col] = s / at(&w, pr, col);
    }
    Some(z)
}

/// `‖v − w‖∞`.
fn max_abs_diff(v: &[f64], w: &[f64]) -> f64 {
    v.iter()
        .zip(w)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Generate a random `m×m` sparse matrix that is **diagonally dominant** (hence
/// invertible and well-conditioned): every row gets a strong diagonal entry plus
/// a scattering of small off-diagonals whose total magnitude stays below the
/// diagonal. This models a typical simplex basis (sparse, nonsingular) without
/// needing a rejection loop over singular draws.
fn random_sparse_basis(rng: &mut Rng, m: usize) -> Matrix {
    let mut b = Matrix::zeros(m);
    for i in 0..m {
        // Off-diagonals: ~30% density, small magnitude.
        let mut off_sum = 0.0;
        for j in 0..m {
            if i != j && rng.below(10) < 3 {
                let v = rng.uniform(-1.0, 1.0);
                b.set(i, j, v);
                off_sum += v.abs();
            }
        }
        // Diagonal strictly dominates the row's off-diagonal mass, with a random
        // sign so the bases are not all the same shape.
        let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
        let diag = sign * (off_sum + rng.uniform(1.0, 3.0));
        b.set(i, i, diag);
    }
    b
}

/// FTRAN contract: for many random sparse bases `B` and random RHS `a`, the
/// dense reference solve of `B x = a` has a small residual `‖B x − a‖∞`, and
/// multiplying the solution back reproduces `a` (round-trip identity). This is
/// the invariant the sparse LU's FTRAN must also satisfy.
#[test]
fn ftran_residual_and_multiply_back_identity() {
    let mut rng = Rng(0x_F7A4_0001_0607_2026);
    let mut trials = 0u32;
    for _ in 0..150u32 {
        let m = 2 + rng.below(18) as usize; // 2..=19
        let b = random_sparse_basis(&mut rng, m);
        let a: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();

        let x = dense_solve(&b, &a).expect("diagonally dominant basis is nonsingular");

        // Residual: B x ≈ a.
        let bx = b.mul_vec(&x);
        let r = max_abs_diff(&bx, &a);
        assert!(
            r <= RESIDUAL_TOL,
            "FTRAN residual ‖Bx − a‖∞ = {r:e} exceeds {RESIDUAL_TOL:e} (m = {m})"
        );

        // Round-trip: solving then multiplying back returns the original RHS.
        assert!(
            max_abs_diff(&bx, &a) <= RESIDUAL_TOL,
            "multiply-back did not reproduce the FTRAN RHS (m = {m})"
        );
        trials += 1;
    }
    assert_eq!(trials, 150, "all bases exercised");
}

/// BTRAN contract: `Bᵀ y = c` solves with a small residual `‖Bᵀ y − c‖∞`. The
/// dual solve is the transpose system; it must be as accurate as FTRAN.
#[test]
fn btran_residual_is_small() {
    let mut rng = Rng(0x_B7A4_0002_0607_2026);
    let mut trials = 0u32;
    for _ in 0..150u32 {
        let m = 2 + rng.below(18) as usize;
        let b = random_sparse_basis(&mut rng, m);
        let c: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();

        // Solve Bᵀ y = c by building Bᵀ explicitly and solving it.
        let mut bt = Matrix::zeros(m);
        for i in 0..m {
            for j in 0..m {
                bt.set(j, i, b.get(i, j));
            }
        }
        let y = dense_solve(&bt, &c).expect("Bᵀ of a nonsingular B is nonsingular");

        let bty = b.transpose_mul_vec(&y);
        let r = max_abs_diff(&bty, &c);
        assert!(
            r <= RESIDUAL_TOL,
            "BTRAN residual ‖Bᵀy − c‖∞ = {r:e} exceeds {RESIDUAL_TOL:e} (m = {m})"
        );
        trials += 1;
    }
    assert_eq!(trials, 150, "all bases exercised");
}

/// Solving `B x = a_j` against `B`'s own column `j` must recover the unit vector
/// `eⱼ` — the sharpest statement of "FTRAN then multiply-back ≈ identity": the
/// factorization composed with `B` is the identity. Checked for every column of
/// several random bases.
#[test]
fn solving_against_own_columns_recovers_identity() {
    let mut rng = Rng(0x_1DEE_0003_0607_2026);
    let mut checked = 0u32;
    for _ in 0..40u32 {
        let m = 2 + rng.below(14) as usize; // 2..=15
        let b = random_sparse_basis(&mut rng, m);
        for j in 0..m {
            let aj = b.column(j);
            let x = dense_solve(&b, &aj).expect("nonsingular basis");
            // x must be eⱼ: 1 at position j, 0 elsewhere.
            for (k, &xk) in x.iter().enumerate() {
                let expected = if k == j { 1.0 } else { 0.0 };
                let diff = (xk - expected).abs();
                assert!(
                    diff <= RESIDUAL_TOL,
                    "B⁻¹ a_{j} should be e_{j}: component {k} = {xk} (|Δ| = {diff:e}, m = {m})"
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "exercised at least one column solve");
}

/// An **ill-conditioned** basis (entries spanning many orders of magnitude) is
/// exactly where a naive solve loses digits and threshold pivoting earns its
/// keep (LP numerics — how the einheit-lp stays accurate, the engine-specific application of general numerical-stability practice.). Partial pivoting must still return a solution whose
/// residual is small *relative to the data scale*. We assert a scaled residual
/// so the bound is meaningful across the magnitude spread, not an absolute one
/// that a large pivot would trivially pass or a tiny one would fail.
#[test]
fn ill_conditioned_basis_solves_with_small_scaled_residual() {
    let mut rng = Rng(0x_111C_0004_0607_2026);
    let mut trials = 0u32;
    for _ in 0..60u32 {
        let m = 2 + rng.below(10) as usize; // 2..=11
        let mut b = Matrix::zeros(m);
        // Diagonal entries span ~10 orders of magnitude: a steep condition number.
        for i in 0..m {
            let scale = 10f64.powf(rng.uniform(-5.0, 5.0));
            let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            b.set(i, i, sign * scale);
            // A few small off-diagonals, kept below the diagonal to stay nonsingular.
            for j in 0..m {
                if i != j && rng.below(10) < 2 {
                    b.set(i, j, rng.uniform(-1.0, 1.0) * scale * 0.1);
                }
            }
        }
        let a: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
        let Some(x) = dense_solve(&b, &a) else {
            continue; // a pathological draw came out singular; skip it
        };

        let bx = b.mul_vec(&x);
        // Scaled residual: ‖Bx − a‖∞ / (‖B‖∞·‖x‖∞ + ‖a‖∞). A backward-stable
        // solve keeps this near machine epsilon regardless of the magnitude span.
        let norm_b = b.a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let norm_x = x.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let norm_a = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let resid = max_abs_diff(&bx, &a);
        let scaled = resid / (norm_b * norm_x + norm_a + f64::MIN_POSITIVE);
        assert!(
            scaled <= 1e-10,
            "ill-conditioned scaled residual {scaled:e} too large (raw {resid:e}, m = {m})"
        );
        trials += 1;
    }
    assert!(trials > 0, "at least one ill-conditioned basis solved");
}
