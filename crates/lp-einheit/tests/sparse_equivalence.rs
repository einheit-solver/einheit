//! **The hyper-sparse equivalence gate** (milestone-4-scope, issue #18) — the
//! correctness net that guards the hyper-sparse FTRAN/BTRAN work (#13). The sparse
//! [`ftran_sparse`](lp_einheit::basis::Basis::ftran_sparse) /
//! [`btran_sparse`](lp_einheit::basis::Basis::btran_sparse) path does
//! `O(nnz touched)` reachability work and must compute the **same vector** the dense
//! `O(m)` sweep does — a faster path that drops a row, fills a spurious entry, or
//! loses digits is the one regression we never ship ([[numerical-stability]],
//! REQ-CORRECT-01).
//!
//! ## What "the same vector" means here (and what it does *not*)
//!
//! The gate is **two properties, not bit-for-bit equality**:
//!
//! 1. **Support match.** Every position where the dense result is a genuine nonzero
//!    (`|dense| > 1e-10`) must appear in the sparse result's `index`. The sparse
//!    path may *additionally* carry explicit/cancelled zeros in `index` (the
//!    [`SparseVec`][sv] contract makes the support an *upper* bound, never a missed
//!    nonzero) — so a "spurious" entry is only a failure if it carries a *real*
//!    value the dense path doesn't have. We check both directions: no dense nonzero
//!    is missing from `index`, and no `index` entry holds a value the dense result
//!    lacks.
//! 2. **Scale-relative values.** `‖sparse.values − dense‖∞ ≤ 1e-9·(1 + ‖dense‖∞)`.
//!    **Not** bit-for-bit: the Gilbert–Peierls topological order sums the same terms
//!    in a *different order* than the dense `0..m` sweep, so floating-point
//!    reassociation makes last-ulp differences expected and correct
//!    (milestone-4-scope). A tight *absolute* equality would reject a correct solve;
//!    a scale-relative band is the right tool.
//!
//! ## Both paths are covered
//!
//! [`SparseLu`] switches internally between the reachability solve and a dense
//! sweep on the input density ([`is_sparse`][isparse], `kHyperFtranU ≈ 0.10` /
//! `kHyperBtranU ≈ 0.15`). The gate exercises **both** for FTRAN and BTRAN:
//!
//! * a **sparse RHS** (1–3 nonzeros) → `is_sparse` true → the Gilbert–Peierls path;
//! * a **near-dense RHS** (every position filled) → `is_sparse` false → the dense
//!   fallback + scatter.
//!
//! The dense oracle is [`DenseInverse`], whose `ftran_sparse`/`btran_sparse` come
//! from the trait's **default** (dense solve + scatter) — i.e. it *is* the dense
//! answer — cross-checked against [`SparseLu`]'s own dense `ftran`/`btran`, so the
//! oracle is itself two independent computations.
//!
//! Asserts on support and value only, never on `index` *order* or how many rows the
//! solve touched (REQ-CORRECT-05): the sparse path may visit positions in any
//! reachable order as long as the resulting vector is right.
//!
//! [sv]: lp_einheit::basis::SparseVec
//! [isparse]: lp_einheit::basis::SparseVec::is_sparse

// Dense matrix helpers index a buffer by an explicit row/column counter — the index
// *is* the math (`a[j*m + i]`), so the range loop reads truer than an iterator
// adapter. Suppress the lint here rather than obscure the matrix code.
#![allow(clippy::needless_range_loop)]

use lp_einheit::basis::{Basis, BasisColumns, DenseInverse, SparseLu, SparseVec};

/// A genuine nonzero in the *dense* reference is anything above this. The support
/// match keys off it: every such position must be in the sparse `index`.
const DENSE_NONZERO: f64 = 1e-10;

/// Tiny deterministic LCG (mirrors the other lp-einheit test binaries).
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

fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// A **lower-bidiagonal** basis (`B[i][i] = 1`, `B[i][i-1] = c`) whose inverse is dense-lower-
/// triangular: FTRAN of a 1-nnz RHS `e_0` propagates down every row (`x[i] = −c·x[i-1]`), so a
/// *sparse input* gives a *dense result*. That is exactly what the result-density estimator must
/// react to — used by the parking gate to push the estimate over `K_HYPER` and force a fall-back.
/// `|c| = 0.9` keeps it well-conditioned (no growth) while the fill stays full.
fn dense_result_basis(m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for i in 0..m {
        b.set(i, i, 1.0);
        if i > 0 {
            b.set(i, i - 1, 0.9);
        }
    }
    b
}

/// A random **sparse, well-conditioned** basis: strong unit-ish diagonal plus a few
/// small off-diagonals, so a sparse RHS FTRANs to a genuinely sparse result (the
/// hyper-sparse case worth gating). Mirrors `hyper_sparse.rs::sparse_basis`.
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

/// Build a [`SparseVec`] RHS with `nnz` random nonzeros at random positions (the
/// sparse-activate path: low density → `is_sparse` true).
fn sparse_rhs(rng: &mut Rng, m: usize, nnz: usize) -> SparseVec {
    let mut dense = vec![0.0; m];
    for _ in 0..nnz {
        dense[rng.below(m as u64) as usize] = rng.uniform(-5.0, 5.0);
    }
    let mut v = SparseVec::zeros(m);
    v.scatter_from_dense(&dense);
    v
}

/// Build a **near-dense** [`SparseVec`] RHS (every position a nonzero → high density
/// → `is_sparse` false → the dense-fallback path).
fn dense_rhs(rng: &mut Rng, m: usize) -> SparseVec {
    let dense: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
    let mut v = SparseVec::zeros(m);
    v.scatter_from_dense(&dense);
    v
}

/// The core assertion at the gate's primary `1e-9` value tolerance (a single fresh
/// factorization vs its own dense sweep — the reassociation is the only difference).
#[track_caller]
fn assert_sparse_matches_dense(got: &SparseVec, dense: &[f64], what: &str) {
    assert_sparse_matches_dense_tol(got, dense, 1e-9, what);
}

/// The core assertion: the sparse result `got` matches the dense reference `dense`
/// in **support** and **scale-relative value** `‖got − dense‖∞ ≤ rel·(1 + ‖dense‖∞)`,
/// per the gate's two properties. `rel` is `1e-9` for the same-factorization cases
/// and is loosened (`1e-7`) only when cross-checking two *different* factorizations
/// through an eta chain. `what` names the case for failure messages.
#[track_caller]
fn assert_sparse_matches_dense_tol(got: &SparseVec, dense: &[f64], rel: f64, what: &str) {
    let m = dense.len();
    assert_eq!(got.values.len(), m, "{what}: sparse result wrong length");

    // (1a) Every genuine dense nonzero appears in the sparse support.
    let mut in_index = vec![false; m];
    for &i in &got.index {
        in_index[i as usize] = true;
    }
    for (i, &d) in dense.iter().enumerate() {
        if d.abs() > DENSE_NONZERO {
            assert!(
                in_index[i],
                "{what}: dense nonzero at {i} (= {d:e}) missing from sparse index — \
                 the reachability solve dropped a position the dense sweep reaches"
            );
        }
    }

    // (1b) No spurious *real* value: every index position whose dense value is ~0
    // must itself be ~0 in the sparse values (an explicit/cancelled zero is allowed
    // in `index`, a real value the dense path lacks is not).
    for &i in &got.index {
        let i = i as usize;
        if dense[i].abs() <= DENSE_NONZERO {
            let v = got.values[i];
            assert!(
                v.abs() <= rel * (1.0 + norm_inf(dense)),
                "{what}: sparse index carries a spurious nonzero at {i} (= {v:e}) where the \
                 dense result is ~0 — the sparse path invented a value"
            );
        }
    }

    // (1c) Positions NOT in the sparse index must be exactly the held zero (the
    // SparseVec contract: values off the support are 0.0). Guards a producer that
    // wrote a value but forgot to push its index.
    for (i, &keep) in in_index.iter().enumerate() {
        if !keep {
            assert_eq!(
                got.values[i], 0.0,
                "{what}: position {i} is off the sparse support but values[{i}] = {} ≠ 0 — \
                 a nonzero was written without being recorded in index",
                got.values[i]
            );
        }
    }

    // (2) Scale-relative value match across the whole vector — NOT bit-for-bit
    // (Gilbert–Peierls reassociates the sums vs the dense 0..m sweep).
    let bound = rel * (1.0 + norm_inf(dense));
    let mut worst = 0.0_f64;
    for i in 0..m {
        worst = worst.max((got.values[i] - dense[i]).abs());
    }
    assert!(
        worst <= bound,
        "{what}: ‖sparse − dense‖∞ = {worst:e} exceeds scale-relative tol \
         {rel:e}·(1 + ‖dense‖∞) = {bound:e} (m = {m})"
    );
}

/// FTRAN equivalence on the **sparse-activate** path: a 1–3-nonzero RHS (so
/// `is_sparse` is true and the Gilbert–Peierls solve runs) must give the same vector
/// as the dense `ftran`, in support and scale-relative value.
#[test]
fn ftran_sparse_matches_dense_on_sparse_rhs() {
    let mut rng = Rng(0x_F7A0_0001_0609_2026);
    for _ in 0..150u32 {
        // m large enough that 1–3 nonzeros land below the 0.10 FTRAN density
        // threshold (3/40 = 0.075 < 0.10), so the switch takes the sparse path.
        let m = 40 + rng.below(24) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        let mut oracle = DenseInverse::neg_identity(m);
        assert!(lu.refactorize(&b), "LU nonsingular");
        assert!(oracle.refactorize(&b), "oracle nonsingular");

        let nnz = 1 + rng.below(3) as usize;
        let rhs = sparse_rhs(&mut rng, m, nnz);
        // The case is only meaningful if the switch actually takes the sparse path.
        assert!(
            rhs.is_sparse(0.10),
            "constructed RHS must be sparse enough for the sparse path (nnz = {nnz}, m = {m})"
        );

        // Dense reference: SparseLu's own dense ftran AND the DenseInverse oracle.
        let mut dense_ref = vec![0.0; m];
        lu.ftran(&rhs.values, &mut dense_ref);
        let mut oracle_ref = vec![0.0; m];
        oracle.ftran(&rhs.values, &mut oracle_ref);
        // The two dense computations must themselves agree (oracle sanity).
        let oracle_gap = (0..m)
            .map(|i| (dense_ref[i] - oracle_ref[i]).abs())
            .fold(0.0, f64::max);
        assert!(
            oracle_gap <= 1e-7 * (1.0 + norm_inf(&dense_ref)),
            "FTRAN dense oracle disagreement {oracle_gap:e} (m = {m}) — the reference itself is suspect"
        );

        let mut got = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut got);
        assert_sparse_matches_dense(&got, &dense_ref, "FTRAN sparse-RHS");
    }
}

/// FTRAN equivalence on the **dense-fallback** path: a near-dense RHS (`is_sparse`
/// false) must take the dense sweep inside `ftran_sparse` and still scatter out a
/// result equal to the dense `ftran`.
#[test]
fn ftran_sparse_matches_dense_on_dense_rhs() {
    let mut rng = Rng(0x_F7A0_0002_0609_2026);
    for _ in 0..150u32 {
        let m = 4 + rng.below(24) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "LU nonsingular");

        let rhs = dense_rhs(&mut rng, m);
        assert!(
            !rhs.is_sparse(0.10),
            "constructed RHS must be dense enough to force the dense-fallback path (m = {m})"
        );

        let mut dense_ref = vec![0.0; m];
        lu.ftran(&rhs.values, &mut dense_ref);

        let mut got = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut got);
        assert_sparse_matches_dense(&got, &dense_ref, "FTRAN dense-RHS (fallback)");
    }
}

/// BTRAN equivalence on the **sparse-activate** path — the Devex pivot-row case
/// (`ρ = eᵣᵀ B⁻¹`, a single-nonzero RHS) that motivates hyper-sparse BTRAN. A unit
/// RHS plus a couple extra nonzeros stays sparse; the result must match dense
/// `btran`.
#[test]
fn btran_sparse_matches_dense_on_sparse_rhs() {
    let mut rng = Rng(0x_B7A0_0003_0609_2026);
    for _ in 0..150u32 {
        // m large enough that 1–2 nonzeros stay below the 0.15 BTRAN threshold.
        let m = 40 + rng.below(24) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        let mut oracle = DenseInverse::neg_identity(m);
        assert!(lu.refactorize(&b), "LU nonsingular");
        assert!(oracle.refactorize(&b), "oracle nonsingular");

        // Bias toward the single-nonzero (e_row) case BTRAN actually hits.
        let nnz = 1 + rng.below(2) as usize;
        let rhs = sparse_rhs(&mut rng, m, nnz);
        assert!(
            rhs.is_sparse(0.15),
            "constructed RHS must be sparse enough for the BTRAN sparse path (nnz = {nnz}, m = {m})"
        );

        let mut dense_ref = vec![0.0; m];
        lu.btran(&rhs.values, &mut dense_ref);
        let mut oracle_ref = vec![0.0; m];
        oracle.btran(&rhs.values, &mut oracle_ref);
        let oracle_gap = (0..m)
            .map(|i| (dense_ref[i] - oracle_ref[i]).abs())
            .fold(0.0, f64::max);
        assert!(
            oracle_gap <= 1e-7 * (1.0 + norm_inf(&dense_ref)),
            "BTRAN dense oracle disagreement {oracle_gap:e} (m = {m})"
        );

        let mut got = SparseVec::zeros(m);
        lu.btran_sparse(&rhs, &mut got);
        assert_sparse_matches_dense(&got, &dense_ref, "BTRAN sparse-RHS");
    }
}

/// BTRAN equivalence on the **dense-fallback** path.
#[test]
fn btran_sparse_matches_dense_on_dense_rhs() {
    let mut rng = Rng(0x_B7A0_0004_0609_2026);
    for _ in 0..150u32 {
        let m = 4 + rng.below(24) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "LU nonsingular");

        let rhs = dense_rhs(&mut rng, m);
        assert!(
            !rhs.is_sparse(0.15),
            "constructed RHS must be dense enough to force the BTRAN dense fallback (m = {m})"
        );

        let mut dense_ref = vec![0.0; m];
        lu.btran(&rhs.values, &mut dense_ref);

        let mut got = SparseVec::zeros(m);
        lu.btran_sparse(&rhs, &mut got);
        assert_sparse_matches_dense(&got, &dense_ref, "BTRAN dense-RHS (fallback)");
    }
}

/// **Equivalence through an eta chain** — the path the real solve hits. A fresh
/// `refactorize` has no eta file, so the tests above exercise only the LU
/// reachability solve; but `ftran_sparse`/`btran_sparse` must also be correct
/// *after* product-form `update`s, where the sparse path applies the eta file
/// (`apply_etas_ftran_sparse` / the BTRAN analog) on top of the LU solve. We build a
/// short eta chain by replacing columns (driving `update` with each replacement's
/// pre-pivot FTRAN image), tracking the true basis in `DenseInverse`, then check both
/// sparse solves against that oracle on a sparse RHS. This is the coverage that pins
/// the eta-application support/value bookkeeping, the most bug-prone part of the
/// hyper-sparse path.
#[test]
fn sparse_solves_match_oracle_through_an_eta_chain() {
    let mut rng = Rng(0x_E7A0_0006_0609_2026);
    let mut exercised_etas = false;
    for _ in 0..80u32 {
        // Large m so a sparse RHS stays under the density thresholds.
        let m = 40 + rng.below(20) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        // DenseInverse is the moving oracle: we apply the *same* column replacements
        // to it via its own `update`, so it tracks the identical basis B'.
        let mut oracle = DenseInverse::neg_identity(m);
        assert!(lu.refactorize(&b), "LU nonsingular");
        assert!(oracle.refactorize(&b), "oracle nonsingular");

        // Build a short eta chain: replace a few columns with modest random columns.
        let chain = 1 + rng.below(6) as usize;
        for _ in 0..chain {
            let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
            // Pre-pivot FTRAN image d = B⁻¹ q (the pivot is d[leaving]); use the
            // dense oracle's image so both factorizations update on the same data.
            let mut d = vec![0.0; m];
            oracle.ftran(&q, &mut d);
            let leaving = rng.below(m as u64) as usize;
            if d[leaving].abs() <= 1e-3 {
                continue; // skip a tiny pivot — the driver would pick another row
            }
            // Both factorizations take the identical update (same leaving, same image,
            // and the same raw entering column `q` an FT update needs).
            let q_sparse: Vec<(usize, f64)> = q
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v != 0.0)
                .map(|(i, &v)| (i, v))
                .collect();
            if lu.update(leaving, &d, &q_sparse) && oracle.update(leaving, &d, &q_sparse) {
                exercised_etas = true;
            }
        }

        // Sparse RHS → both sparse solves must match the (moved) dense oracle.
        let nnz = 1 + rng.below(2) as usize;
        let rhs = sparse_rhs(&mut rng, m, nnz);
        if !rhs.is_sparse(0.10) {
            continue;
        }

        let mut f_ref = vec![0.0; m];
        oracle.ftran(&rhs.values, &mut f_ref);
        let mut f_got = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut f_got);
        // Looser scale-relative tol here: the eta chain accumulates more round-off
        // than a fresh LU, and we cross-check two *different* factorizations
        // (sparse-LU+eta vs dense-inverse+eta), so 1e-7 is the agreement band, not
        // bit-for-bit — the support match is still exact.
        assert_sparse_matches_dense_tol(&f_got, &f_ref, 1e-7, "FTRAN through eta chain");

        let mut b_ref = vec![0.0; m];
        oracle.btran(&rhs.values, &mut b_ref);
        let mut b_got = SparseVec::zeros(m);
        lu.btran_sparse(&rhs, &mut b_got);
        assert_sparse_matches_dense_tol(&b_got, &b_ref, 1e-7, "BTRAN through eta chain");
    }
    assert!(
        exercised_etas,
        "no eta chain was ever built — this test would not cover the sparse eta path"
    );
}

/// Replace column `leaving` of the tracked dense basis `bp` with the entering column
/// `q`, so `bp` always holds the *true* basis `B'` the factorization is meant to
/// represent after the update — the reconstruction a from-scratch refactorize uses.
fn replace_column(bp: &mut DenseBasis, leaving: usize, q: &[f64]) {
    for (i, &v) in q.iter().enumerate() {
        bp.set(i, leaving, v);
    }
}

/// **Forrest–Tomlin update vs a from-scratch refactorize, through a multi-update
/// chain.** The eta-chain oracle test above cross-checks the FT [`SparseLu`] against a
/// *different* factorization ([`DenseInverse`]); this is the complement that pins the
/// FT update path against the **same** factorization rebuilt from scratch:
/// `lu` after a chain of `update`s must solve identically to a fresh `SparseLu` that
/// `refactorize`s the reconstructed basis `B'`. That is what exercises the FT-specific
/// bookkeeping the update path maintains incrementally (the `u_col_adj` rebuild and the
/// `u_perm` gather) — the place an FT update could silently diverge from a clean LU of
/// the same columns while still looking plausible against a moving dense oracle.
///
/// The chain is driven to **at least two accepted updates** on purpose: a single FT
/// update is the easy case (it was exact early in development); the multi-update spike,
/// composed over prior FT etas, is the hard one — a one-update gate would pass straight
/// over a second-update bug. We assert FTRAN/BTRAN **results** (support + scale-relative
/// value, never internal eta/U state, which is convention-specific) on both a dense and
/// a sparse RHS after every update, so divergence surfaces at the pivot that caused it.
///
/// **Coverage boundary (#164):** this pins *correctness* through an FT chain, but TODAY —
/// while an FT chain is active — `ftran_sparse`/`btran_sparse` take the **dense fallback**
/// (the `ft_etas` guards in `sparse_lu.rs`), so even the sparse-RHS assertions here run the
/// dense path, not a sparse FT reachability solve (which does not exist yet). It therefore
/// does NOT prove the *sparse path engaged* under the chain. That property is the job of the
/// staged [`ft_chain_sparse_path_engages_and_matches_oracle`] gate below, which flips on with
/// perf's #164 (FT-aware reachability + a path observable).
#[test]
fn ft_update_matches_from_scratch_refactorize_through_a_chain() {
    let mut rng = Rng(0x_F7E7_0006_0610_2026);
    let mut chains_with_two_plus = 0u32;
    for _ in 0..80u32 {
        // m ≥ 40 keeps a sparse RHS under the density thresholds (the hyper-sparse path).
        let m = 40 + rng.below(20) as usize;
        let b = sparse_basis(&mut rng, m);

        // `lu` accumulates FT updates; `bp` tracks the true basis it should represent.
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "LU nonsingular");
        let mut bp = DenseBasis::zeros(m);
        bp.a.copy_from_slice(&b.a);

        // Force a multi-update chain: keep trying replacements until at least two land
        // (a usable pivot is one whose pre-pivot FTRAN image is not tiny in the leaving
        // row), so the second-and-later FT spike — the hard case — is always exercised.
        let target = 2 + rng.below(5) as usize; // aim for 2..=6 accepted updates
        let mut accepted = 0usize;
        let mut attempts = 0usize;
        while accepted < target && attempts < 200 {
            attempts += 1;
            let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
            // Pre-pivot FTRAN image d = B⁻¹ q against the CURRENT factorization (the data
            // the real driver feeds `update`); the pivot is d[leaving].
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
            if !lu.update(leaving, &d, &q_sparse) {
                continue; // FT declined this pivot (its own safety check) — try another
            }
            replace_column(&mut bp, leaving, &q);
            accepted += 1;

            // The from-scratch reference: a clean SparseLu of the reconstructed basis B'.
            // The FT-updated `lu` must solve identically to it (support + scale-relative
            // value), i.e. the update path tracks B'⁻¹ as faithfully as a full rebuild.
            let mut fresh = SparseLu::new(m);
            assert!(
                fresh.refactorize(&bp),
                "reconstructed basis B' must be nonsingular after {accepted} update(s)"
            );

            // Dense RHS → dense-fallback FTRAN/BTRAN agreement.
            let rhs_dense = dense_rhs(&mut rng, m);
            let mut ref_f = SparseVec::zeros(m);
            let mut got_f = SparseVec::zeros(m);
            fresh.ftran_sparse(&rhs_dense, &mut ref_f);
            lu.ftran_sparse(&rhs_dense, &mut got_f);
            assert_sparse_matches_dense_tol(
                &got_f,
                &ref_f.values,
                1e-7,
                "FT FTRAN vs from-scratch refactorize (dense RHS) after a chain",
            );
            let mut ref_b = SparseVec::zeros(m);
            let mut got_b = SparseVec::zeros(m);
            fresh.btran_sparse(&rhs_dense, &mut ref_b);
            lu.btran_sparse(&rhs_dense, &mut got_b);
            assert_sparse_matches_dense_tol(
                &got_b,
                &ref_b.values,
                1e-7,
                "FT BTRAN vs from-scratch refactorize (dense RHS) after a chain",
            );

            // Sparse RHS → the hyper-sparse FTRAN/BTRAN path (where the u_col_adj rebuild
            // and u_perm gather actually matter).
            let nnz = 1 + rng.below(2) as usize;
            let rhs_sparse = sparse_rhs(&mut rng, m, nnz);
            if rhs_sparse.is_sparse(0.10) {
                let mut ref_fs = SparseVec::zeros(m);
                let mut got_fs = SparseVec::zeros(m);
                fresh.ftran_sparse(&rhs_sparse, &mut ref_fs);
                lu.ftran_sparse(&rhs_sparse, &mut got_fs);
                assert_sparse_matches_dense_tol(
                    &got_fs,
                    &ref_fs.values,
                    1e-7,
                    "FT FTRAN vs from-scratch refactorize (sparse RHS) after a chain",
                );
                let mut ref_bs = SparseVec::zeros(m);
                let mut got_bs = SparseVec::zeros(m);
                fresh.btran_sparse(&rhs_sparse, &mut ref_bs);
                lu.btran_sparse(&rhs_sparse, &mut got_bs);
                assert_sparse_matches_dense_tol(
                    &got_bs,
                    &ref_bs.values,
                    1e-7,
                    "FT BTRAN vs from-scratch refactorize (sparse RHS) after a chain",
                );
            }
        }
        if accepted >= 2 {
            chains_with_two_plus += 1;
        }
    }
    // The point of the test is the *multi*-update FT path; if no trial ever reached two
    // accepted updates the hard case went untested and the gate is hollow.
    assert!(
        chains_with_two_plus >= 20,
        "only {chains_with_two_plus}/80 trials reached a 2+-update FT chain — the \
         multi-update spike (the hard FT case) was barely exercised"
    );
}

/// **Structural sparsity preservation.** On a *diagonal* basis, FTRAN of a unit RHS
/// `eₖ` has support exactly `{k}` — the sharpest support check: the sparse path must
/// reach exactly the one reachable position and leave every other entry off the
/// support (and exactly zero), where a dense fill or a leaked round-off speck would
/// widen `index`. (The dense oracle would also be sparse here, but the point is the
/// *sparse path's* `index` is not padded.)
#[test]
fn diagonal_basis_unit_rhs_keeps_support_exact() {
    let mut rng = Rng(0x_D1A6_0005_0609_2026);
    for _ in 0..60u32 {
        let m = 3 + rng.below(24) as usize;
        let mut b = DenseBasis::zeros(m);
        for i in 0..m {
            b.set(
                i,
                i,
                rng.uniform(0.5, 4.0) * if rng.below(2) == 0 { 1.0 } else { -1.0 },
            );
        }
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "diagonal basis nonsingular");

        let k = rng.below(m as u64) as usize;
        let mut rhs = SparseVec::zeros(m);
        rhs.scatter_from_dense(&{
            let mut d = vec![0.0; m];
            d[k] = 1.0;
            d
        });

        let mut got = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut got);

        // The genuine support is exactly {k}. The sparse path may carry explicit
        // zeros, but the only *nonzero* entry must be position k.
        let real_support: Vec<usize> = got
            .index
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| got.values[i].abs() > DENSE_NONZERO)
            .collect();
        assert_eq!(
            real_support,
            vec![k],
            "diagonal FTRAN of e_{k}: nonzero support must be {{{k}}}, got {real_support:?} (m = {m})"
        );
        let expected = 1.0 / b.at(k, k);
        assert!(
            (got.values[k] - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
            "diagonal FTRAN value x[{k}] = {} expected {expected}",
            got.values[k]
        );
    }
}

// =================================================================================================
// The FT-chain hyper-sparse ACTIVATION gate (#164). Staged + `#[ignore]`d until perf wires
// FT-aware reachability, exactly like the staged dual gates (#161/#169) and the EXPAND gate (#120).
//
// WHY A SEPARATE GATE — the coverage boundary of `ft_update_matches_from_scratch_refactorize_*`:
// that test already proves `ftran_sparse`/`btran_sparse` are *correct* through a ≥2-update FT chain.
// But TODAY, while a Forrest–Tomlin chain is active, `sparse_lu.rs` takes the DENSE FALLBACK
// unconditionally (the `!self.ft_etas.is_empty()` guards in `ftran_sparse`/`btran_sparse`: "FT row
// etas are not yet wired into the reachability solve"). So the existing equivalence test, run today,
// only ever exercises the dense fallback under an FT chain — it cannot distinguish "the sparse FT
// path is correct" from "the dense fallback is correct," because the sparse FT path does not exist
// yet. #164 (incremental `u_col_adj` + FT-aware reachability) makes the sparse path ENGAGE under an
// FT chain; the equivalence test will still pass via the new path, but it will NOT prove the sparse
// path was taken. This gate is the missing teeth: it asserts the sparse reachability path ACTUALLY
// ENGAGED under the FT chain (not the dense fallback) AND stayed equivalent to the from-scratch
// oracle — so a #164 that silently kept falling back to dense (no perf win) fails it.
// =================================================================================================

/// **#164 FT-chain hyper-sparse activation gate.** Drives a ≥2-update Forrest–Tomlin chain, then on
/// a sparse RHS asserts BOTH:
///   1. **Equivalence** — `ftran_sparse`/`btran_sparse` match a from-scratch refactorize of the same
///      basis `B'` (support + scale-relative value), the same contract as
///      [`ft_update_matches_from_scratch_refactorize_through_a_chain`]; and
///   2. **Activation** — the *sparse reachability path* was taken under the FT chain, NOT the dense
///      fallback. This is the property #164 must deliver: today the FT chain forces the dense
///      fallback (`sparse_lu.rs` `ft_etas` guard), so the sparse path engaging at all is the win.
///
/// **STAGED `#[ignore]`d** until #164 lands the two things it needs:
///   * FT-aware reachability so `ftran_sparse`/`btran_sparse` no longer fall back to dense while
///     `ft_etas` is non-empty (the behavior under test); and
///   * an **observable** for which path a solve took — a sparse-vs-dense-fallback counter on
///     `SparseLu` (asked of perf; shape TBD, e.g. `sparse_ftran_count()` / a `PathStats` snapshot).
///     The activation half is unbuildable without it: no current API distinguishes the two paths
///     (both produce the same support), so a today-only version would be a tautology.
///
/// The body below is the **equivalence half**, written against current API so the gate is real, not
/// hollow: it drives the FT chain and cross-checks the sparse solves against the from-scratch oracle
/// — which TODAY passes via the dense fallback, and POST-#164 passes via the sparse FT path. When
/// perf's path observable lands, wire the activation assertion at the marked TODO and drop `#[ignore]`.
///
/// **ACTIVE since #164**: the sparse solves are FT-aware (incremental `u_col_adj` patch,
/// `u_perm`/`u_perm_inv` frame moves, in-dense-order eta application) and `SparseLu` exposes the
/// `sparse_ftran_count` / `sparse_btran_count` path observables — both halves below are armed.
#[test]
fn ft_chain_sparse_path_engages_and_matches_oracle() {
    let mut rng = Rng(0x_164F_0006_0610_2026);
    let mut chains_with_two_plus = 0u32;
    let mut sparse_rhs_cases = 0u32;
    for _ in 0..80u32 {
        // m ≥ 40 so a 1–3-nnz RHS clears the FTRAN/BTRAN density threshold (the sparse path).
        let m = 40 + rng.below(20) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "LU nonsingular");
        let mut bp = DenseBasis::zeros(m);
        bp.a.copy_from_slice(&b.a);

        // Force a ≥2-update FT chain (the multi-update spike, composed over prior FT etas, is the
        // hard case #164's reachability must handle — a single update is the easy one).
        let target = 2 + rng.below(5) as usize;
        let mut accepted = 0usize;
        let mut attempts = 0usize;
        while accepted < target && attempts < 200 {
            attempts += 1;
            let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let mut d = vec![0.0; m];
            lu.ftran(&q, &mut d); // pre-pivot image against the CURRENT factorization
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
            if !lu.update(leaving, &d, &q_sparse) {
                continue; // FT declined this pivot — try another
            }
            replace_column(&mut bp, leaving, &q);
            accepted += 1;
        }
        if accepted < 2 {
            continue; // never built the multi-update chain on this trial
        }
        chains_with_two_plus += 1;
        // A non-empty eta file is the precondition: this is the FT-chain regime where today the
        // sparse path is bypassed and #164 must make it engage.
        assert!(
            lu.eta_count() >= 2,
            "FT chain must carry ≥2 etas to exercise the FT-chain path"
        );

        // The from-scratch reference: a clean SparseLu of the reconstructed basis B'.
        let mut fresh = SparseLu::new(m);
        assert!(fresh.refactorize(&bp), "reconstructed basis B' nonsingular");

        // Sparse RHS → the hyper-sparse path is where #164's FT-aware reachability matters.
        let nnz = 1 + rng.below(2) as usize;
        let rhs = sparse_rhs(&mut rng, m, nnz);
        if !rhs.is_sparse(0.10) {
            continue;
        }
        sparse_rhs_cases += 1;

        // --- Equivalence half (pre-#164 this passed via the dense fallback; now via the sparse FT
        // path, which the activation half below proves engaged).
        let before_ftran = lu.sparse_ftran_count();
        let before_btran = lu.sparse_btran_count();
        let mut ref_f = SparseVec::zeros(m);
        let mut got_f = SparseVec::zeros(m);
        fresh.ftran_sparse(&rhs, &mut ref_f);
        lu.ftran_sparse(&rhs, &mut got_f);
        assert_sparse_matches_dense_tol(
            &got_f,
            &ref_f.values,
            1e-7,
            "FT-chain FTRAN sparse vs from-scratch oracle",
        );

        let mut ref_b = SparseVec::zeros(m);
        let mut got_b = SparseVec::zeros(m);
        fresh.btran_sparse(&rhs, &mut ref_b);
        lu.btran_sparse(&rhs, &mut got_b);
        assert_sparse_matches_dense_tol(
            &got_b,
            &ref_b.values,
            1e-7,
            "FT-chain BTRAN sparse vs from-scratch oracle",
        );

        // --- Activation half (#164): the sparse reachability path was taken on the two `lu.*`
        // solves above (NOT the dense fallback) — failure message kept explicit so a regression
        // BACK to the fallback is instantly legible (the lead's note).
        assert!(
            lu.sparse_ftran_count() > before_ftran,
            "dense fallback taken under FT chain — #164 sparse FTRAN path did not engage"
        );
        assert!(
            lu.sparse_btran_count() > before_btran,
            "dense fallback taken under FT chain — #164 sparse BTRAN path did not engage"
        );
    }
    assert!(
        chains_with_two_plus >= 20,
        "only {chains_with_two_plus}/80 trials reached a 2+-update FT chain — the multi-update \
         FT-chain path was barely exercised"
    );
    assert!(
        sparse_rhs_cases >= 5,
        "only {sparse_rhs_cases} sparse-RHS cases cleared the density threshold — the hyper-sparse \
         path was barely exercised; bump m or the trial count"
    );
}

/// **The estimator-PARKING gate (#164, the x1.32-regression direction).** The sparse FT path is a
/// loss when the *result* is dense (chained solves amplify support), so #164 gates engagement on a
/// running result-density estimator: once it predicts dense, a sparse-INPUT solve must **park to the
/// dense fallback** rather than pay reachability + sort for a dense answer. This gate pins that
/// behaviour from the other side of the activation gate: the activation gate proves the sparse path
/// CAN engage; this proves it correctly STOPS engaging when it shouldn't.
///
/// Construction makes the fall-back attributable to the ESTIMATOR alone, not the input: a
/// lower-bidiagonal basis ([`dense_result_basis`]) FTRANs a 1-nnz RHS to a *dense* result, and the
/// RHS we feed is provably `is_sparse` — so the `!rhs.is_sparse` fallback disjunct is false and the
/// only way to park is `predicted_dense` (the estimator over `K_HYPER`). We:
///   1. drive a ≥2-update FT chain (the parking branch needs a non-empty eta file), then
///   2. issue repeated sparse-input solves; the first few take the sparse path (estimator starts
///      optimistic at 0) and ratchet the estimate up on each dense result, until it parks; and
///   3. assert the sparse counter STOPS advancing (parked — i.e. the dense fallback ran) AND every
///      result stays correct vs the from-scratch oracle (parking must not corrupt the answer).
///
/// What this distinguishes (the two signals the lead called out): a counter that *stops* advancing
/// while the result is right = **parked on purpose** (the win-preserving behaviour). A wrong result
/// = the fallback broke. A counter that *keeps* advancing on a dense-result chain = the estimator
/// failed to park = the x1.32 regression direction. This gate fails the last two.
#[test]
fn ft_chain_dense_result_parks_to_fallback_and_stays_correct() {
    let m = 60usize;
    let b = dense_result_basis(m);
    let mut lu = SparseLu::new(m);
    assert!(lu.refactorize(&b), "bidiagonal basis nonsingular");
    let mut bp = DenseBasis::zeros(m);
    bp.a.copy_from_slice(&b.a);

    // A ≥2-update FT chain (the parking branch is guarded on `!ft_etas.is_empty()`). Replace a few
    // interior columns with near-unit + one sub-diagonal coupling, so B' stays well-conditioned and
    // dense-inverse (the result stays dense). Deterministic leaving sequence — no RNG needed.
    let mut accepted = 0usize;
    for leaving in [m / 4, m / 2, 3 * m / 4] {
        let mut q = vec![0.0; m];
        q[leaving] = 1.0;
        q[leaving - 1] = 0.9;
        let mut d = vec![0.0; m];
        lu.ftran(&q, &mut d);
        if d[leaving].abs() <= 1e-3 {
            continue;
        }
        let q_sparse: Vec<(usize, f64)> = q
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(i, &v)| (i, v))
            .collect();
        if !lu.update(leaving, &d, &q_sparse) {
            continue;
        }
        replace_column(&mut bp, leaving, &q);
        accepted += 1;
    }
    assert!(
        accepted >= 2,
        "needed a ≥2-update FT chain for the parking branch"
    );
    assert!(lu.eta_count() >= 2, "FT chain must carry ≥2 etas");

    let mut fresh = SparseLu::new(m);
    assert!(fresh.refactorize(&bp), "reconstructed B' nonsingular");

    // A 1-nnz RHS at row 0 → dense result on a lower-bidiagonal inverse. Provably sparse INPUT, so
    // any fall-back is the estimator's doing, never the `!rhs.is_sparse` disjunct.
    let mut rhs = SparseVec::zeros(m);
    rhs.scatter_from_dense(&{
        let mut v = vec![0.0; m];
        v[0] = 1.0;
        v
    });
    // 0.10 mirrors the crate-private K_HYPER_FTRAN (not re-exported to integration tests); 1/60 nnz
    // is far below it, so the input is unambiguously sparse and parking can only be the estimator.
    assert!(
        rhs.is_sparse(0.10),
        "input RHS must be sparse so parking is attributable to the estimator, not the RHS density"
    );

    // Issue the same solve repeatedly: the estimator climbs on each dense result until it parks.
    let mut parked_after: Option<usize> = None;
    let mut last_count = lu.sparse_ftran_count();
    for k in 0..12usize {
        let before = lu.sparse_ftran_count();
        let mut got = SparseVec::zeros(m);
        lu.ftran_sparse(&rhs, &mut got);
        // Correctness holds on EVERY iteration — sparse path or parked fallback, the answer is the
        // same vector the from-scratch oracle gives.
        let mut ref_f = SparseVec::zeros(m);
        fresh.ftran_sparse(&rhs, &mut ref_f);
        assert_sparse_matches_dense_tol(
            &got,
            &ref_f.values,
            1e-7,
            "parking gate: result correct whether sparse path or parked fallback",
        );
        let advanced = lu.sparse_ftran_count() > before;
        if !advanced && parked_after.is_none() {
            parked_after = Some(k);
        }
        last_count = lu.sparse_ftran_count();
    }
    let _ = last_count;

    // The load-bearing assertions: the estimator DID park (the counter stopped advancing within the
    // window) — a dense-result chain that kept taking the sparse path is the x1.32 regression.
    let parked = parked_after.expect(
        "estimator never parked: the sparse FTRAN path kept engaging on a dense-result chain — \
         the x1.32-regression direction (#164 result-density gate not firing)",
    );
    // And once parked it STAYS parked (the estimate decays slowly; one window must not re-engage).
    let after_park = lu.sparse_ftran_count();
    let mut got = SparseVec::zeros(m);
    lu.ftran_sparse(&rhs, &mut got);
    assert_eq!(
        lu.sparse_ftran_count(),
        after_park,
        "estimator re-engaged the sparse path after parking on a still-dense result (parked at \
         iter {parked}) — the slow-decay guard is not holding"
    );
}
