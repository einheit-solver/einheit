//! **The batched DSE-recompute correctness gate.**
//!
//! [`SparseLu::btran_row_norms_batched`] replaces the DSE-weight recompute's `m` sequential
//! single-RHS BTRANs (`recompute_dse_weights` → `btran_leaving_row` ×m, ~21–28% of ON wall on the
//! Sprint heavies) with ONE cache-blocked multi-RHS transposed pass per tile of `DSE_BATCH_LANES`
//! unit vectors — the L/U factor streamed once per tile, the `B`-lane inner loops vectorized. It
//! computes the same quantity, `w_i = ‖B⁻ᵀ e_i‖²` = the squared `i`-th row-norm of `B⁻¹`, exploiting
//! that the norm is **permutation-invariant** (no un-permute back to original row indices).
//!
//! The lever is **default-ON** since the Sprint-ON flip ([`SparseLu::set_dse_recompute_batched`] is
//! the off-switch) and — like the BTRAN cost model — **NOT bit-identical** to the shipped per-row
//! carry: the carry routes each near-empty unit-`e_i` BTRAN through the hyper-sparse
//! Gilbert–Peierls path (or dense, per the density EWMA), whereas the blocked pass reassociates
//! every RHS into one dense traversal → `‖ρ‖²` differs by ≤1 ulp. So the guarantee is the
//! correctness oracle, in two forms:
//!
//! 1. **Kernel oracle (direct, airtight)** — on random factorizations the batched row-norms must
//!    equal the per-row **dense BTRAN** oracle (`Basis::btran` of each `e_i`, the sparse path's own
//!    reference — ADR 0004 (Hot-path zero-overhead policy)) within a tight scale-relative tolerance. Covered: a *fresh* factor
//!    (no eta file — the layer-3 recompute case, the fast path), an *active FT chain* (mid-solve
//!    recompute — exercises the transposed-eta + `u_perm` branch), and `m` **not** a multiple of the
//!    tile width (the ragged last tile). The armed kernel must also *fire* (`btran_row_norms`
//!    returns `true`) where the disarmed carry declines it (`false`) — the routing is genuinely
//!    engaged, not a silent no-op.
//! 2. **Same-optimum integration** — solving through the production `solve_with_basis` spine (default
//!    dual / DSE steepest-edge, the carry) with the batch OFF vs ON lands the same optimum on the
//!    Netlib roster: same `Optimal` status, same objective within `OPT_TOL`, feasible point.
//!
//! This is the in-suite teeth for the "all-9-Optimal" half of the verdict; the wall half is the
//! Sprint ABBA (owned by the researcher).

use crate::common;

use common::{FeasBand, assert_close_rel, assert_same_optimum, fixture};
use einheit::lp::basis::{Basis, BasisColumns, SparseLu};
use einheit::lp::simplex::{Options, PresolveMode, solve_with_basis};
use einheit::model::mps::parse_mps;

/// Scale-relative tolerance for the batched-vs-dense-oracle row-norm match. Both paths are dense
/// arithmetic over the same factor, differing only in traversal association, so agreement is far
/// tighter than this; the band leaves headroom for the ≤1-ulp/step reassociation across a long
/// accumulation without ever admitting a wrong norm.
const NORM_REL_TOL: f64 = 1e-9;

// --- fixture machinery (mirrors btran_cost_model_oracle.rs so the bases match) ------------------

/// Dense square basis in column-major storage (`a[j*m + i] = B[i][j]`).
struct DenseBasis {
    m: usize,
    a: Vec<f64>,
}
impl DenseBasis {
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

/// A random sparse, well-conditioned basis (unit-ish diagonal + a few small off-diagonals) — the
/// hyper-sparse regime where B⁻¹ is nontrivial but the factor stays sparse.
fn sparse_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis {
        m,
        a: vec![0.0; m * m],
    };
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

/// The per-row **dense BTRAN** oracle: `oracle[i] = ‖B⁻ᵀ e_i‖²` computed one unit RHS at a time
/// through the dense [`Basis::btran`] (the sparse path's own reference — the answer the batched pass
/// must reproduce).
fn dense_row_norms(lu: &SparseLu, m: usize) -> Vec<f64> {
    let mut norms = vec![0.0; m];
    let mut e = vec![0.0; m];
    let mut rho = vec![0.0; m];
    for (i, norm) in norms.iter_mut().enumerate() {
        e[i] = 1.0;
        lu.btran(&e, &mut rho);
        *norm = rho.iter().map(|&r| r * r).sum();
        e[i] = 0.0;
    }
    norms
}

/// Assert the armed batched kernel reproduces the dense per-row oracle within [`NORM_REL_TOL`], and
/// that the routing genuinely engaged (armed → `true`, disarmed → `false`).
#[track_caller]
fn assert_batched_matches_oracle(lu: &SparseLu, m: usize, what: &str) {
    let oracle = dense_row_norms(lu, m);

    // Disarmed: the trait declines the batch (the caller keeps the per-row carry). A fresh
    // `SparseLu` is ARMED by default, so disarm explicitly to exercise the carry path.
    lu.set_dse_recompute_batched(false);
    let mut disarmed = vec![-1.0; m];
    assert!(
        !lu.btran_row_norms(&mut disarmed),
        "{what}: disarmed btran_row_norms must return false (carry path)",
    );

    // Armed: the batch fires and fills the norms.
    lu.set_dse_recompute_batched(true);
    let mut batched = vec![0.0; m];
    assert!(
        lu.btran_row_norms(&mut batched),
        "{what}: armed btran_row_norms must return true (batched path fired)",
    );
    lu.set_dse_recompute_batched(false);

    for i in 0..m {
        assert_close_rel(
            batched[i],
            oracle[i],
            NORM_REL_TOL,
            &format!("{what}: row-norm w[{i}] batched vs dense oracle"),
        );
    }
}

// --- Arm 1a: fresh factor (no eta file) — the layer-3 recompute fast path. ----------------------

/// A spread of sizes, including several that are **not** multiples of the tile width (8), so the
/// ragged last tile — where `lanes < DSE_BATCH_LANES` — is exercised on every run.
#[test]
fn kernel_oracle_fresh_factor() {
    let mut rng = Rng(0x_0922_0001_0705_2026);
    for &m in &[1usize, 2, 7, 8, 9, 15, 16, 17, 31, 40, 63, 64, 65, 100, 137] {
        let b = sparse_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&b), "m={m}: LU nonsingular");
        assert_eq!(lu.eta_count(), 0, "m={m}: fresh factor has no eta file");
        assert_batched_matches_oracle(&lu, m, &format!("fresh m={m}"));
    }
}

// --- Arm 1b: active FT chain — the mid-solve recompute (transposed-eta + u_perm branch). ---------

/// Drive a `target`-update Forrest–Tomlin chain onto a factorization so the eta file is live (the
/// mid-solve recompute regime), mirroring `btran_cost_model_oracle.rs::lu_with_ft_chain`.
fn lu_with_ft_chain(rng: &mut Rng, b: &DenseBasis, m: usize, target: usize) -> SparseLu {
    let mut lu = SparseLu::new(m);
    assert!(lu.refactorize(b), "LU nonsingular");
    let (mut accepted, mut attempts) = (0usize, 0usize);
    while accepted < target && attempts < 400 {
        attempts += 1;
        let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut d = vec![0.0; m];
        lu.ftran(&q, &mut d);
        let leaving = rng.below(m as u64) as usize;
        if d[leaving].abs() <= 1e-3 {
            continue;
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
    lu
}

/// With a live eta file, the batched pass must apply the transposed row etas and the U→base
/// permutation and still reproduce the dense oracle — over sizes on both sides of the tile width.
#[test]
fn kernel_oracle_active_ft_chain() {
    let mut rng = Rng(0x_0922_0002_0705_2026);
    let mut chains = 0u32;
    for _ in 0..30u32 {
        let m = 40 + rng.below(60) as usize;
        let b = sparse_basis(&mut rng, m);
        let lu = lu_with_ft_chain(&mut rng, &b, m, 4);
        if lu.eta_count() < 2 {
            continue; // need a live chain for the eta/perm branch to bite
        }
        chains += 1;
        assert_batched_matches_oracle(&lu, m, &format!("ft-chain m={m} etas={}", lu.eta_count()));
    }
    assert!(
        chains >= 8,
        "only {chains}/30 trials built a live FT chain — fixture too weak to exercise the eta branch",
    );
}

// --- Arm 2: same-optimum integration through the production spine (DSE steepest-edge). -----------

/// Solve `lp` through `solve_with_basis` (default dual / DSE steepest-edge — the carry, so the recompute
/// path is live) with the batched recompute set to `batched`. Presolve off so the comparison is
/// purely the recompute-kernel flip.
fn solve_with_batched(
    lp: &einheit::model::Model,
    batched: bool,
) -> einheit::lp::solution::Solution {
    let basis = SparseLu::new(lp.num_rows());
    basis.set_dse_recompute_batched(batched);
    debug_assert_eq!(basis.dse_recompute_batched_enabled(), batched);
    solve_with_basis(
        lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
        basis,
    )
}

/// The batched recompute lands the carry's optimum on the fast Netlib roster.
#[test]
fn same_optimum_fast_netlib() {
    for (file, band) in [
        ("afiro.mps", FeasBand::Absolute),
        ("adlittle.mps", FeasBand::Relative),
    ] {
        let lp = parse_mps(&fixture(file)).unwrap_or_else(|_| panic!("{file} must parse"));
        let carry = solve_with_batched(&lp, false);
        let challenger = solve_with_batched(&lp, true);
        assert_same_optimum(file, &lp, &carry, &challenger, band);
    }
}

/// The heavies that actually storm the DSE recompute (`25fv47`/`greenbea`/`degen3` — the instances
/// the batched kernel targets) must land the carry's optimum under the batched kernel. Behind
/// `#[ignore]` (large Netlib solves); run with `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LPs; run with --run-ignored all to validate the batched recompute"]
fn same_optimum_heavies() {
    for file in ["25fv47.mps", "greenbea.mps", "degen3.mps"] {
        let lp = parse_mps(&fixture(file)).unwrap_or_else(|_| panic!("{file} must parse"));
        let carry = solve_with_batched(&lp, false);
        let challenger = solve_with_batched(&lp, true);
        assert_same_optimum(file, &lp, &carry, &challenger, FeasBand::Relative);
    }
}
