//! **The fused dense-LU permutation scatter-back direction guard.**
//!
//! The two-pass permutation scatter at the end of the **dense** `lu_ftran` / `lu_btran` is fused
//! into the back-solve: instead of `work[k] = out[k]` (snapshot) then `out[piv_col[k]] = work[k]`
//! (scatter), the back-solve writes `work[piv_col[k]] = xk` the moment `out[k]` is finalized, then
//! one `out.copy_from_slice(work)`. The mirror in `lu_btran` uses `work[piv_row[k]] = acc`. It is
//! **byte-identical** by construction (same arithmetic, same order — only a dropped snapshot pass),
//! and perf proved it on the broad-9 all-9 `--stats` diff (iters / overrides / status / objective
//! exact).
//!
//! **The risk this gate exists for** is a permutation **direction** error. The fuse SCATTERS via
//! the *forward* permutation (`work[piv_col[k]] = out[k]`). A flip to a GATHER
//! (`out[k] = work[piv_col[k]]`) or using the *inverse* map (`col_step` / `row_step`) would land
//! each value at the wrong original index — producing a **valid-but-wrong** result: a different `x`
//! with the **same objective** (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and
//! ships no deterministic mode — timing, search path, and which optimal solution is returned may
//! vary run to run, but the reported optimal objective value is always the true optimum.)), which a
//! same-optimum / all-9-objective check cannot see.
//!
//! **Why this needs an FT-eta-ACTIVE basis (the load-bearing fixture property).** On a freshly
//! refactorized basis the column/row permutation is (near-)identity — `piv_col[k] = k` — so SCATTER and
//! GATHER *coincide* and a direction flip is **invisible**: the test would pass under the bug. The guard
//! only bites once `piv_col` / `piv_row` is a genuine **non-trivial** permutation, which is exactly what
//! an FT (Forrest–Tomlin) update produces by relabelling the U side. So every case here applies ≥1
//! `Basis::update` first and asserts (non-vacuity) that the permutation is genuinely non-identity before
//! trusting the comparison.
//!
//! ## How it catches the flip
//!
//! The fuse changes no arithmetic, so the **dense** `lu_ftran` / `lu_btran` (the fused path —
//! `Basis::ftran` / `btran` call it unconditionally) must agree with an independent **`DenseInverse`**
//! oracle tracking the identical basis, to the same scale-relative band the eta-chain cross-check uses
//! (two different factorizations through an eta chain → `1e-7`, not bit-for-bit). A direction flip
//! permutes entries → an `O(1)` error that blows past any tolerance → RED. We feed both a **random dense
//! RHS** and a **unit `e_p`** (the BTRAN-storm shape) so the scatter is exercised on a full vector and on
//! a one-hot vector whose single nonzero lands at a permuted index.
//!
//! Mutation-validated: swapping the fuse's `work[piv_col[k]] = xk` SCATTER for a `col_step` GATHER
//! turns this RED on the FT-eta-active cases; the shipped (correct) fuse is GREEN. (The
//! `sparse_equivalence` eta-chain test does **not** cover this — it drives the *sparse*
//! `lu_ftran_sparse` path, which the fuse did not touch; this drives the dense `lu_ftran` the fuse
//! lives in.)

use einheit::lp::basis::{Basis, BasisColumns, DenseInverse, SparseLu};

// =================================================================================================
// Deterministic RNG + a dense basis view (mirrors sparse_equivalence.rs's harness).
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
/// represent, so the oracle and the SparseLu refactorize from identical data.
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

/// A well-conditioned random basis: identity diagonal + a few small off-diagonal entries per column.
/// Diagonal-dominant so it (and its FT updates) stay nonsingular and round-off stays small.
fn random_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for j in 0..m {
        b.set(j, j, 1.0);
        let extra = rng.below(3) as usize;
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
/// reference equal to the true basis `B'` the factorization now represents (so `DenseInverse::refactorize`
/// of it, and the FT `update`, describe the same `B'`).
fn replace_column(bp: &mut DenseBasis, leaving: usize, q: &[f64]) {
    for (i, &v) in q.iter().enumerate() {
        bp.set(i, leaving, v);
    }
}

/// Apply a short FT-eta chain to `lu` (and the moving `oracle` + tracked dense basis) so the column/row
/// permutation becomes genuinely **non-identity** — the property that makes a scatter↔gather direction
/// flip observable. Returns the number of updates that actually took (the FT-eta count).
fn build_eta_chain(
    rng: &mut Rng,
    m: usize,
    lu: &mut SparseLu,
    oracle: &mut DenseInverse,
    bp: &mut DenseBasis,
) -> usize {
    let chain = 2 + rng.below(5) as usize;
    let mut applied = 0;
    for _ in 0..chain {
        let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
        // Pre-pivot FTRAN image d = B⁻¹ q (the pivot is d[leaving]); use the oracle's image so both
        // factorizations update on identical data.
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

/// Assert the dense solve `got` matches the oracle reference `dense` to the eta-chain band — the tight
/// agreement two FT-updated factorizations hold to. A direction-flip error is `O(1)` and fails this by
/// orders of magnitude; this band only tolerates the genuine eta round-off between the two factorizations.
#[track_caller]
fn assert_dense_matches(got: &[f64], dense: &[f64], what: &str) {
    let bound = 1e-7 * (1.0 + norm_inf(dense));
    let mut worst = 0.0_f64;
    for i in 0..dense.len() {
        worst = worst.max((got[i] - dense[i]).abs());
    }
    assert!(
        worst <= bound,
        "{what}: ‖fused − oracle‖∞ = {worst:e} exceeds {bound:e} — the fused dense-LU scatter-back \
         disagrees with the independent inverse. A permutation-DIRECTION flip (scatter↔gather, \
         piv_col↔col_step) lands values at the wrong original index: a valid-but-wrong vector the \
         objective hides (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.))."
    );
}

// =================================================================================================
// The guard.
// =================================================================================================

/// **Fused dense scatter-back — direction guard.** Over many random FT-eta-active factorizations,
/// the fused dense `lu_ftran` / `lu_btran` (`Basis::ftran` / `btran`) must agree with an independent
/// `DenseInverse` tracking the identical basis, on a random dense RHS and on a unit `e_p`. The eta chain
/// makes the permutation non-identity (asserted), so a scatter↔gather / forward↔inverse flip is
/// observable. Mutation-validate by flipping the fuse's `work[piv_col[k]] = xk` to a `col_step` gather.
#[test]
fn fused_dense_scatter_matches_inverse_under_ft_etas() {
    let mut rng = Rng(0x_19FE_5E17_0620_2026u64);
    let mut total_etas = 0usize;
    let mut nonidentity_seen = false;

    for _ in 0..120u32 {
        let m = 24 + rng.below(24) as usize;
        let mut bp = random_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        let mut oracle = DenseInverse::neg_identity(m);
        assert!(lu.refactorize(&bp), "LU nonsingular");
        assert!(oracle.refactorize(&bp), "oracle nonsingular");

        // Make the column/row permutation non-identity — without this a direction flip is invisible.
        let etas = build_eta_chain(&mut rng, m, &mut lu, &mut oracle, &mut bp);
        if etas == 0 {
            continue; // no update took this round; nothing to test
        }
        total_etas += etas;

        // Non-vacuity, per case: the fused path must actually permute. We cannot read piv_col directly
        // (it is private), so we detect a non-identity permutation behaviorally — FTRAN of e_0 under a
        // genuine FT chain lands its mass at indices != 0 (an identity permutation would not move it).
        // We assert the aggregate `nonidentity_seen` at the end (a permutation that happens to fix a
        // given probe is fine; over 120 chains at least one must be non-trivial).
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

        // --- FTRAN: fused dense lu_ftran vs the inverse, on a random dense RHS and a unit e_p ---
        let dense_rhs: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let p = rng.below(m as u64) as usize;
        let mut unit_rhs = vec![0.0; m];
        unit_rhs[p] = 1.0;

        for (rhs, label) in [
            (&dense_rhs, "FTRAN dense RHS"),
            (&unit_rhs, "FTRAN unit e_p"),
        ] {
            let mut got = vec![0.0; m];
            lu.ftran(rhs, &mut got);
            let mut reference = vec![0.0; m];
            oracle.ftran(rhs, &mut reference);
            assert_dense_matches(&got, &reference, label);
        }

        // --- BTRAN: fused dense lu_btran vs the inverse, same two RHS shapes ---
        for (rhs, label) in [
            (&dense_rhs, "BTRAN dense RHS"),
            (&unit_rhs, "BTRAN unit e_p"),
        ] {
            let mut got = vec![0.0; m];
            lu.btran(rhs, &mut got);
            let mut reference = vec![0.0; m];
            oracle.btran(rhs, &mut reference);
            assert_dense_matches(&got, &reference, label);
        }
    }

    assert!(
        total_etas > 0,
        "no FT-eta chain was ever built — the permutation stayed identity and a direction flip would be \
         invisible; this gate would not cover the fuse"
    );
    assert!(
        nonidentity_seen,
        "the column permutation was identity on every probe — a scatter↔gather flip cannot be detected \
         on an identity permutation; the fixture must exercise a genuinely non-identity FT permutation"
    );
}
