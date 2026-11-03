//! **The reach_dfs bit-identity gate** — the durable regression net for the
//! cursor-based Gilbert–Peierls reachability DFS.
//!
//! An earlier change rewrote [`SparseLu::reach_dfs`] from a per-descent child re-scan (`O(deg²)`
//! per node) to a cursor walk over a once-materialized child run (`O(nnz)`), introducing the reused
//! [`Reach::child_buf`] state. That rewrite's correctness claim is **bit-identity**: the traversal
//! still "descends the first not-yet-seen child," so the `topo` finish order is byte-for-byte the
//! same — and, crucially, every `reach_dfs` call site **sorts** `topo` before the numeric solve, so
//! the FTRAN/BTRAN output depends only on the *reachable set*, not the DFS order. The cursor
//! refactor cannot change that set, so the solve output is **provably bit-identical** — not merely
//! tolerance-equal (the `1e-9`/`1e-7` bands that [`sparse_equivalence`] uses against the *dense*
//! oracle, where reassociation is real).
//!
//! This gate is the missing teeth for that "bit-identical" stance, asserted as exact `==`,
//! never a tolerance:
//!
//! 1. **Repeat-determinism (the `child_buf`-reuse net).** The same sparse solve on the
//!    same factorization, issued N times, must produce **byte-identical** `index` + `values`
//!    every time. The new `child_buf` is appended-on-push / truncated-on-pop scratch reused
//!    across solves; a frame whose run is not fully reclaimed, or an epoch/cursor not reset,
//!    would surface as a *divergent second solve* — the exact failure mode the rewrite could
//!    introduce that a single-solve equivalence test (which only ever runs the first solve)
//!    cannot see.
//! 2. **Exact match to the dense path on triangular bases.** On a diagonal or unit
//!    lower-triangular basis the dense `O(m)` sweep and the sparse reachability solve sum the
//!    **same terms in the same order** (no reassociation), so the two outputs are equal *to
//!    the bit*. This anchors "the reachable set is exactly right" as an absolute-equality
//!    check — a dropped or spurious reachable position cannot hide inside a tolerance band.
//! 3. Both properties **through a Forrest–Tomlin chain** — the most complex `reach_dfs`
//!    invocation (the U-frame gather, the row-eta forward apply, and the `u_col_adj`
//!    reachability rebuild), the part of the path where a `child_buf` bookkeeping slip is
//!    most likely.
//!
//! Asserts only on the *output vector* (`index` support + `values`), never on `topo`'s
//! internal order, how many nodes the DFS touched, or which path engaged (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)):
//! the gate fixes the observable answer, not the traversal mechanics. If a future change to
//! `reach_dfs` alters the reachable set (a real correctness regression), determinism alone
//! still holds but the triangular exact-match arm catches it.

// Dense helpers index a column-major buffer by an explicit `j*m + i` counter — the index
// *is* the math, so a range loop reads truer than an iterator adapter here.
#![allow(clippy::needless_range_loop)]

use einheit::lp::basis::{Basis, BasisColumns, SparseLu, SparseVec};

/// Tiny deterministic LCG (mirrors the other einheit-lp test binaries so the fixtures and
/// RNG stream read the same across the suite).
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

/// Column-major dense `m×m` basis that is also a [`BasisColumns`] view — the same shape the
/// other `SparseLu` test binaries refactorize from.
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

/// A random **sparse, well-conditioned** basis: strong unit-ish diagonal plus a few small
/// off-diagonals, so a sparse RHS reaches a non-trivial — but still sparse — set (the hyper-sparse
/// reachability case the rewrite actually accelerates). Mirrors
/// `sparse_equivalence.rs::sparse_basis`.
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

/// A **unit lower-triangular** basis (`B[i][i] = 1`, a few `B[i][j]` for `j < i`). Its inverse
/// is lower-triangular, so the forward L-solve and the sparse reachability solve traverse the
/// rows in the *same* `0..m` order and sum the *same* terms — the dense and sparse outputs are
/// then equal **to the bit** (no reassociation), the absolute anchor for arm (2).
fn unit_lower_triangular(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for i in 0..m {
        b.set(i, i, 1.0);
        for j in 0..i {
            if rng.below(6) < 1 {
                b.set(i, j, rng.uniform(-0.5, 0.5));
            }
        }
    }
    b
}

/// A diagonal basis with random nonzero diagonal — FTRAN of a unit RHS has support exactly the
/// seed row, the sharpest exact-match case.
fn diagonal(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for i in 0..m {
        b.set(
            i,
            i,
            rng.uniform(0.5, 4.0) * if rng.below(2) == 0 { 1.0 } else { -1.0 },
        );
    }
    b
}

/// Build a sparse [`SparseVec`] RHS with `nnz` random nonzeros (the sparse-activate path).
fn sparse_rhs(rng: &mut Rng, m: usize, nnz: usize) -> SparseVec {
    let mut dense = vec![0.0; m];
    for _ in 0..nnz {
        dense[rng.below(m as u64) as usize] = rng.uniform(-5.0, 5.0);
    }
    let mut v = SparseVec::zeros(m);
    v.scatter_from_dense(&dense);
    v
}

/// Assert two sparse results are **byte-for-byte identical** — same support set and the same
/// `f64` bit pattern at every position. Compares `values` (a dense `m`-vector inside
/// [`SparseVec`]) by raw bits so a `-0.0` vs `0.0` or any last-ulp drift fails, and checks the
/// support *as a set* (the `index` may legitimately list explicit zeros in any order — what must
/// not change is the value at every row).
#[track_caller]
fn assert_bit_identical(a: &SparseVec, b: &SparseVec, what: &str) {
    assert_eq!(a.values.len(), b.values.len(), "{what}: length differs");
    for i in 0..a.values.len() {
        assert_eq!(
            a.values[i].to_bits(),
            b.values[i].to_bits(),
            "{what}: values[{i}] differs bit-for-bit: {} vs {}",
            a.values[i],
            b.values[i],
        );
    }
    // Support as a set (order-free, REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)): the index may carry explicit zeros in any
    // order, but the set of recorded positions must be identical run to run.
    let mut sa: Vec<u32> = a.index.clone();
    let mut sb: Vec<u32> = b.index.clone();
    sa.sort_unstable();
    sb.sort_unstable();
    assert_eq!(sa, sb, "{what}: sparse support set differs");
}

/// **Arm 1 — repeat-determinism (the `child_buf`-reuse net).** A sparse FTRAN and BTRAN issued
/// many times on the *same* `SparseLu` must each return a byte-identical vector every time.
/// `child_buf` is reused across solves (appended on push, truncated on pop); the first solve
/// would mask a reclamation/epoch bug, so we compare every later solve against the first.
#[test]
fn repeated_sparse_solves_are_bit_identical() {
    let mut rng = Rng(0x_4820_0001_0618_2026);
    for _ in 0..120u32 {
        let m = 40 + rng.below(24) as usize;
        let b = sparse_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "LU nonsingular");

        let nnz = 1 + rng.below(3) as usize;
        let rhs = sparse_rhs(&mut rng, m, nnz);
        if !rhs.is_sparse(0.10) {
            continue; // keep the sparse reachability path engaged
        }

        // First FTRAN is the reference; interleave BTRANs to dirty `child_buf` differently
        // between repeats, then re-issue the FTRAN — a leaked frame would diverge here.
        let mut first_f = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut first_f);
        let mut first_b = SparseVec::zeros(m);
        lu.btran_sparse(&rhs, &mut first_b);

        for _ in 0..6 {
            let mut got_b = SparseVec::zeros(m);
            lu.btran_sparse(&rhs, &mut got_b);
            assert_bit_identical(&first_b, &got_b, "BTRAN repeat");

            let mut got_f = SparseVec::zeros(m);
            lu.ftran_sparse(&rhs, &mut got_f);
            assert_bit_identical(&first_f, &got_f, "FTRAN repeat");
        }
    }
}

/// **Arm 1, distinct RHS interleave.** Solving a *different* RHS between repeats grows and shrinks
/// `child_buf` to different depths — the strongest stress on the truncate-back-to-`base`
/// reclamation. The original RHS's result must still be byte-identical afterwards.
#[test]
fn interleaved_distinct_rhs_do_not_corrupt_child_buf() {
    let mut rng = Rng(0x_4820_0002_0618_2026);
    for _ in 0..80u32 {
        let m = 48 + rng.below(24) as usize;
        let b = sparse_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "LU nonsingular");

        let nnz_a = 1 + rng.below(2) as usize;
        let rhs_a = sparse_rhs(&mut rng, m, nnz_a);
        if !rhs_a.is_sparse(0.10) {
            continue;
        }
        let mut ref_a = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs_a, &mut ref_a);

        for _ in 0..5 {
            // A heavier RHS drives a deeper/wider DFS, exercising a different `child_buf` extent.
            let nnz_b = 2 + rng.below(2) as usize;
            let rhs_b = sparse_rhs(&mut rng, m, nnz_b);
            let mut scratch = SparseVec::zeros(m);
            lu.ftran_sparse(&rhs_b, &mut scratch);

            let mut got_a = SparseVec::zeros(m);
            lu.ftran_sparse(&rhs_a, &mut got_a);
            assert_bit_identical(&ref_a, &got_a, "FTRAN after distinct-RHS interleave");
        }
    }
}

/// **Arm 2 — diagonal exact match.** FTRAN of a unit RHS `eₖ` on a diagonal basis has support
/// exactly `{k}` and value `1/B[k][k]`. The sparse reachability output must equal the dense output
/// **bit-for-bit at the support** (the single division is the same op on both paths).
///
/// **Root-cause of the former `#[ignore]`.** A whole-array `to_bits()` compare tripped on a
/// *signed-zero* artifact, **not** a solver bug or a reproducibility gap. The dense FTRAN's
/// column-scatter back-solve computes `out[k] = acc / diag[k]` at **every** step `k`, including the
/// off-support ones where `acc == 0.0`; on the diagonal fixture half the pivots are negative
/// (`diagonal` randomizes the sign), so `0.0 / (negative) == -0.0` (bits `0x8000…0000`) lands in
/// `dense_ref` at off-support positions. The sparse reachability path never visits those positions,
/// so they stay at the cleared `+0.0` (bits `0x0`). `-0.0 == +0.0` numerically — both are exactly
/// zero — so this is a *test-strictness* issue: the dense `0..m` sweep injects a `-0.0` the sparse
/// path correctly omits. (`unit_lower_triangular_…` never trips it because its pivots are all `+1.0`,
/// so `0.0 / 1.0 == +0.0`.) The fix asserts exact bit-identity on the **true support** (where the
/// answer lives) and asserts zero-VALUE (`== 0.0`, which equates `±0.0`) off-support — keeping this
/// an exact-`==` arm on the answer without binding a signed-zero technicality the dense path injects.
/// (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) — assert the answer, never an off-support signed-zero artifact.)
#[test]
fn diagonal_sparse_equals_dense_bit_for_bit() {
    let mut rng = Rng(0x_4820_0003_0618_2026);
    for _ in 0..80u32 {
        let m = 8 + rng.below(40) as usize;
        let b = diagonal(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "diagonal nonsingular");

        let k = rng.below(m as u64) as usize;
        let mut rhs = SparseVec::zeros(m);
        rhs.scatter_from_dense(&{
            let mut d = vec![0.0; m];
            d[k] = 1.0;
            d
        });

        let mut dense_ref = vec![0.0; m];
        lu.ftran(&rhs.values, &mut dense_ref);
        let mut sparse = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut sparse);

        for i in 0..m {
            if dense_ref[i] != 0.0 {
                // The answer: a single nonzero at the seed row. Bit-exact — the diagonal solve
                // reassociates nothing, so the one division is the identical op on both paths.
                assert_eq!(
                    sparse.values[i].to_bits(),
                    dense_ref[i].to_bits(),
                    "diagonal FTRAN: sparse vs dense differ at support position {i} ({} vs {})",
                    sparse.values[i],
                    dense_ref[i],
                );
            } else {
                // Off-support: both paths must read exactly zero. `== 0.0` equates `±0.0`, so the
                // dense sweep's `0.0 / (negative) == -0.0` is accepted as the zero it is — what we
                // forbid is a spurious *nonzero* leaking into either output.
                assert_eq!(
                    sparse.values[i], 0.0,
                    "diagonal FTRAN: sparse leaked a nonzero off-support at {i} ({})",
                    sparse.values[i],
                );
            }
        }
    }
}

/// **Arm 2 — unit lower-triangular exact match.** On a unit lower-triangular basis the forward
/// solve visits rows `0..m` in the same order both paths sum their terms, so FTRAN of a sparse RHS
/// is **bit-identical** between the dense sweep and the sparse reachability solve. This is the
/// strongest exact anchor: a non-trivial fill pattern (not just a single position) reproduced to
/// the bit proves the reachable set *and* the accumulation order match, not merely "close enough."
#[test]
fn unit_lower_triangular_sparse_equals_dense_bit_for_bit() {
    let mut rng = Rng(0x_4820_0004_0618_2026);
    let mut nontrivial_fill = 0u32;
    for _ in 0..120u32 {
        let m = 12 + rng.below(40) as usize;
        let b = unit_lower_triangular(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "unit lower-triangular nonsingular");

        // A single seed near the top propagates down through the sub-diagonal couplings → a
        // genuine multi-position reachable set (not a 1-nnz answer).
        let seed = rng.below((m / 4).max(1) as u64) as usize;
        let mut rhs = SparseVec::zeros(m);
        rhs.scatter_from_dense(&{
            let mut d = vec![0.0; m];
            d[seed] = rng.uniform(1.0, 5.0);
            d
        });
        if !rhs.is_sparse(0.10) {
            continue;
        }

        let mut dense_ref = vec![0.0; m];
        lu.ftran(&rhs.values, &mut dense_ref);
        let mut sparse = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut sparse);

        let mut support = 0;
        for i in 0..m {
            assert_eq!(
                sparse.values[i].to_bits(),
                dense_ref[i].to_bits(),
                "unit-lower-tri FTRAN: sparse vs dense differ at {i} ({} vs {}) — the reachable \
                 set or the accumulation order diverged",
                sparse.values[i],
                dense_ref[i],
            );
            if dense_ref[i] != 0.0 {
                support += 1;
            }
        }
        if support >= 3 {
            nontrivial_fill += 1;
        }
    }
    assert!(
        nontrivial_fill >= 20,
        "only {nontrivial_fill}/120 trials produced a ≥3-position fill — the exact-match anchor \
         barely exercised a non-trivial reachable set; widen the coupling density",
    );
}

/// **Arm 3 — bit-identity through a Forrest–Tomlin chain.** The FT-chain `reach_dfs` path (the
/// U-frame gather + row-eta forward apply + `u_col_adj` reachability) is the most complex
/// invocation and the likeliest place a `child_buf` bookkeeping slip hides. After a ≥2-update FT
/// chain, repeated sparse FTRAN/BTRAN must each stay byte-identical (the determinism net under the
/// chain). We drive the chain exactly as `sparse_equivalence.rs` does so the fixture is the same.
#[test]
fn ft_chain_repeated_sparse_solves_are_bit_identical() {
    let mut rng = Rng(0x_4820_0005_0618_2026);
    let mut chains_with_two_plus = 0u32;
    for _ in 0..80u32 {
        let m = 40 + rng.below(20) as usize;
        let b = sparse_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "LU nonsingular");

        // Force a ≥2-update FT chain (the multi-update spike — the hard reach_dfs case).
        let target = 2 + rng.below(5) as usize;
        let mut accepted = 0usize;
        let mut attempts = 0usize;
        while accepted < target && attempts < 200 {
            attempts += 1;
            let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let mut d = vec![0.0; m];
            lu.ftran(&q, &mut d);
            let leaving = rng.below(m as u64) as usize;
            if d[leaving].abs() <= 1e-3 {
                continue; // tiny pivot — the driver would pick another row
            }
            let q_sparse: Vec<(usize, f64)> = q
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v != 0.0)
                .map(|(i, &v)| (i, v))
                .collect();
            if lu.update(leaving, &d, &q_sparse) {
                accepted += 1;
            }
        }
        if accepted < 2 {
            continue;
        }
        chains_with_two_plus += 1;
        assert!(lu.eta_count() >= 2, "FT chain must carry ≥2 etas");

        let nnz = 1 + rng.below(2) as usize;
        let rhs = sparse_rhs(&mut rng, m, nnz);
        if !rhs.is_sparse(0.10) {
            continue;
        }

        let mut first_f = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut first_f);
        let mut first_b = SparseVec::zeros(m);
        lu.btran_sparse(&rhs, &mut first_b);

        for _ in 0..6 {
            let mut got_f = SparseVec::zeros(m);
            lu.ftran_sparse(&rhs, &mut got_f);
            assert_bit_identical(&first_f, &got_f, "FT-chain FTRAN repeat");
            let mut got_b = SparseVec::zeros(m);
            lu.btran_sparse(&rhs, &mut got_b);
            assert_bit_identical(&first_b, &got_b, "FT-chain BTRAN repeat");
        }
    }
    assert!(
        chains_with_two_plus >= 20,
        "only {chains_with_two_plus}/80 trials reached a 2+-update FT chain — the multi-update \
         FT-chain reach_dfs path was barely exercised",
    );
}
