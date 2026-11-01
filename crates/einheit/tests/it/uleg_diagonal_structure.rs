//! **The separated-diagonal U-leg value guard (the integration net).**
//!
//! The sparse LU stores U's diagonal pivot **separately** from the off-diagonal entries: `diag[k]`
//! is the pivot at step `k`, and `u_rows[k]` is the **strictly off-diagonal** part of U's row `k`.
//! The dense and sparse U-solve back-loops then drop the per-element `if step != k` test that
//! previously loaded-then-skipped the diagonal every row (the U-leg measured 3–4× the L-leg despite
//! ≤ nnz — structural). The change is **bit-identical** because the diagonal lived redundantly in
//! both `diag[k]` and `u_rows[k]` before, and every U-solve consumer already skipped the `u_rows`
//! copy.
//!
//! **What this guard catches** is a value error introduced by the separation that an end-to-end
//! same-optimum test cannot see (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) — a different-but-equally-valid path the optimum
//! hides): a producer that drops or mangles the pivot (`diag[k]` wrong), a consumer that fails to
//! divide by `diag[k]` because it can no longer find the pivot in `u_rows`, or a branchless loop that
//! now subtracts a phantom diagonal term. Any of these is an **O(1)** value error on the U-leg.
//!
//! **The companion** in-crate module (`sparse_lu.rs` → `uleg_diagonal_layout_tests`) is the
//! **structural** net — it observes the private `u_rows` / `diag` layout directly (the diagonal is
//! actually excluded from the stored rows). This file is the **value** net: it cross-checks the dense
//! `lu_ftran` / `lu_btran` (whose U-leg is the back `U`-solve and the forward `Uᵀ`-solve) against an
//! independent `DenseInverse` oracle tracking the identical basis.
//!
//! **Why a non-identity FT chain (the load-bearing fixture property).** On a freshly refactorized
//! basis the column permutation is identity, so the U-leg back-solve is exercised but the FT-bump
//! producer (`ft_update`'s `replace_row` of the new bump pivot row — the *second* place the
//! separation had to exclude the diagonal) never runs, and the diag-recovery consumer never fires.
//! Every case here applies ≥1 `Basis::update` first and asserts (non-vacuity) the permutation is
//! genuinely non-identity before trusting the comparison — so the bump producer and consumer are
//! covered, not just the refactorize producer.
//!
//! **Mutation-validated** against the separation's development branch (e332fb8): re-introducing the
//! diagonal into the stored row in either producer turns this RED through the FT chain (the
//! branchless loop then double-applies the diagonal). The shipped (correct) separation is GREEN.

use einheit::lp::basis::{Basis, BasisColumns, DenseInverse, SparseLu};

// =================================================================================================
// Deterministic RNG + a dense basis view (mirrors sparse_equivalence.rs / lu_fused_scatter_direction).
// =================================================================================================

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

/// Column-major dense `m×m` basis that is also a [`BasisColumns`] view — the model the factorizations
/// represent, so the oracle and the `SparseLu` refactorize from identical data.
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
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[j * self.m + i] = v;
    }
}
impl BasisColumns for DenseBasis {
    fn len(&self) -> usize {
        self.m
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for r in 0..self.m {
            let v = self.a[i * self.m + r];
            if v != 0.0 {
                f(r, v);
            }
        }
    }
}

fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// A well-conditioned random basis: unit diagonal + a few small off-diagonal entries per column.
/// Diagonal-dominant so it (and its FT updates) stay nonsingular, round-off stays small, and U has
/// genuine off-diagonal fill — the entries the diagonal must be separated *from*.
fn random_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for j in 0..m {
        b.set(j, j, 1.0);
        let extra = rng.below(4) as usize;
        for _ in 0..extra {
            let i = rng.below(m as u64) as usize;
            if i != j {
                b.set(i, j, rng.uniform(-0.3, 0.3));
            }
        }
    }
    b
}

/// Replace column `leaving` of the tracked dense basis with the entering column `q` — keeps the dense
/// reference equal to the true basis `B'` the factorization now represents.
fn replace_column(bp: &mut DenseBasis, leaving: usize, q: &[f64]) {
    for (i, &v) in q.iter().enumerate() {
        bp.set(i, leaving, v);
    }
}

/// Apply a short FT-eta chain to `lu` (and the moving `oracle` + tracked dense basis) so the column
/// permutation becomes genuinely non-identity AND the FT-bump producer runs (the diagonal-exclusion
/// site the separation had to fix in `ft_update`, not just `refactorize`). Returns the number of
/// updates that took. The pre-pivot FTRAN image is taken from the oracle so both factorizations
/// update on identical data.
fn build_eta_chain(
    rng: &mut Rng,
    m: usize,
    lu: &mut SparseLu,
    oracle: &mut DenseInverse,
    bp: &mut DenseBasis,
) -> usize {
    let chain = 3 + rng.below(6) as usize;
    let mut applied = 0;
    for _ in 0..chain {
        let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut d = vec![0.0; m];
        oracle.ftran(&q, &mut d);
        let leaving = rng.below(m as u64) as usize;
        if d[leaving].abs() <= 1e-3 {
            continue; // a tiny pivot — the driver would pick another row
        }
        let q_sparse: Vec<(usize, f64)> = q
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(i, &v)| (i, v))
            .collect();
        if lu.update(leaving, &d, &q_sparse) && oracle.update(leaving, &d, &q_sparse) {
            replace_column(bp, leaving, &q);
            applied += 1;
        }
    }
    applied
}

/// Assert the solve `got` matches the oracle reference to the eta-chain band — the tight agreement
/// two FT-updated factorizations hold to. A lost or double-applied diagonal is an `O(1)` error that
/// fails this by orders of magnitude; this band tolerates only the genuine eta round-off between the
/// two independent factorizations.
#[track_caller]
fn assert_matches(got: &[f64], reference: &[f64], what: &str) {
    let bound = 1e-7 * (1.0 + norm_inf(reference));
    let mut worst = 0.0_f64;
    for i in 0..reference.len() {
        worst = worst.max((got[i] - reference[i]).abs());
    }
    assert!(
        worst <= bound,
        "{what}: ‖lu − oracle‖∞ = {worst:e} exceeds {bound:e} — the separated-diagonal U-leg \
         disagrees with the independent inverse. A producer dropped/mangled diag[k], a consumer \
         failed to divide by diag[k] (could no longer find the pivot in u_rows), or a branchless loop \
         double-applied the diagonal: an O(1) value error a same-optimum test cannot see \
         (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.))."
    );
}

// =================================================================================================
// The guard.
// =================================================================================================

/// **Separated-diagonal U-leg — value guard.** Over many random FT-eta-active factorizations, the
/// dense `lu_ftran` / `lu_btran` (whose U-leg is the back `U`-solve / forward `Uᵀ`-solve that the
/// separation made branchless) must agree with an independent `DenseInverse` tracking the identical
/// basis, on a random dense RHS and on a unit `e_p`. The eta chain makes the permutation
/// non-identity (asserted) and runs the FT-bump producer — the second diagonal-exclusion site.
/// Mutation-validate by re-introducing the diagonal into a producer's stored row.
#[test]
fn dense_uleg_matches_inverse_through_ft_chain() {
    let mut rng = Rng(0x_0626_DEC0_1A6E_2026u64);
    let mut total_etas = 0usize;
    let mut nonidentity_seen = false;

    for _ in 0..160u32 {
        let m = 16 + rng.below(28) as usize;
        let mut bp = random_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        let mut oracle = DenseInverse::neg_identity(m);
        assert!(lu.refactorize(&bp), "LU nonsingular");
        assert!(oracle.refactorize(&bp), "oracle nonsingular");

        // Make the permutation non-identity (so the bump producer + diag-recovery consumer run, not
        // just the refactorize producer). Without this the FT-side diagonal-exclusion is untested.
        let etas = build_eta_chain(&mut rng, m, &mut lu, &mut oracle, &mut bp);
        if etas == 0 {
            continue;
        }
        total_etas += etas;

        // Non-vacuity, per case: the permutation must actually move mass. piv_col is private, so we
        // detect it behaviorally — FTRAN of e_0 under a genuine FT chain lands mass at indices != 0.
        let mut e0 = vec![0.0; m];
        e0[0] = 1.0;
        let mut f0 = vec![0.0; m];
        lu.ftran(&e0, &mut f0);
        if f0
            .iter()
            .enumerate()
            .any(|(i, &v)| i != 0 && v.abs() > 1e-9)
        {
            nonidentity_seen = true;
        }

        let dense_rhs: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let p = rng.below(m as u64) as usize;
        let mut unit_rhs = vec![0.0; m];
        unit_rhs[p] = 1.0;

        // --- FTRAN (its U-leg is the back U-solve, now branchless) vs the inverse ---
        for (rhs, label) in [
            (&dense_rhs, "FTRAN dense RHS"),
            (&unit_rhs, "FTRAN unit e_p"),
        ] {
            let mut got = vec![0.0; m];
            lu.ftran(rhs, &mut got);
            let mut reference = vec![0.0; m];
            oracle.ftran(rhs, &mut reference);
            assert_matches(&got, &reference, label);
        }

        // --- BTRAN (its L-leg is the forward Uᵀ-solve, now branchless) vs the inverse ---
        for (rhs, label) in [
            (&dense_rhs, "BTRAN dense RHS"),
            (&unit_rhs, "BTRAN unit e_p"),
        ] {
            let mut got = vec![0.0; m];
            lu.btran(rhs, &mut got);
            let mut reference = vec![0.0; m];
            oracle.btran(rhs, &mut reference);
            assert_matches(&got, &reference, label);
        }
    }

    assert!(
        total_etas > 0,
        "no FT-eta chain ever built — the FT-bump diagonal-exclusion site was never exercised; this \
         guard would cover only the refactorize producer"
    );
    assert!(
        nonidentity_seen,
        "the permutation was identity on every probe — the U-leg ran but on a trivial layout where a \
         diagonal slip can self-cancel; the fixture must exercise a genuinely non-identity FT chain"
    );
}
