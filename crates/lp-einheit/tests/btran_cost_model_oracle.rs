//! **The #430 STEP-2 BTRAN cost-model same-optimum oracle gate.**
//!
//! #430 STEP-2 replaces the carry's fixed `K_HYPER_BTRAN` density threshold (whose FT-chain guard
//! blanket-forces a whole eta-chain stretch dense — including the near-empty unit-`e_p` DSE-validation
//! BTRANs riding alongside the genuinely-dense pricing calls) with a per-call cost model
//! ([`SparseLu::set_btran_cost_model`], default off) keyed on the **actual input support**, routing a
//! 1-nnz seed sparse even mid-chain.
//!
//! Unlike the #482 reach_dfs rewrite, this flip is **NOT bit-identical**: re-routing a BTRAN changes
//! the FP reassociation of `‖ρ‖²` → DSE accept/reject → the pivot sequence (math sign-off #430: the
//! reachable *set* stays matched mid-chain — none of `l_col_adj`/`u_rows`/the eta walk goes stale
//! through an FT update — so the residual is benign reassociation, conditioning cleared). So the right
//! guarantee is the **correctness oracle** ([[methodology]] "Correctness oracle"; REQ-CORRECT-01/05):
//! the reported optimum is a property of the *instance*, not the run — flipping the routing may change
//! the path, the iteration count, even which optimal vertex is returned, but the **objective must equal
//! the carry's optimum** and the returned point must be feasible. We assert objective + original-space
//! feasibility within `OPT_TOL`, never an exact `==` and never a specific pivot path (REQ-CORRECT-05).
//!
//! Two arms:
//!
//! 1. **Same-optimum integration gate** — for every fixture, solve through the production `solve_with`
//!    spine (default dual driver / Devex / Standard ratio test, the carry path) **twice**: with the
//!    BTRAN cost model OFF (the shipped carry, the oracle) and ON (the STEP-2 challenger). Both must be
//!    `Optimal` with the **same objective** and a feasible, objective-consistent point in the original
//!    variable space. A wrong reroute that corrupts a solve surfaces here as a moved objective or an
//!    infeasible point — not as a slow result.
//! 2. **Non-vacuity (the flip genuinely re-routes)** — the integration gate is only meaningful if the
//!    cost-model-ON run actually takes a *different* BTRAN route than the carry on at least one input;
//!    otherwise ON ≡ OFF and the same-optimum assertion is empty. We prove the divergence directly on a
//!    `SparseLu` with an active FT chain: the same near-empty `e_p` BTRANs route **sparse** under the
//!    cost model where the carry's EWMA blanket-force sweeps them **dense** (the #430 misroute), so the
//!    public [`SparseLu::sparse_btran_count`] is strictly higher with the cost model on.
//!
//! This gate is the durable in-suite teeth for the "all-9-Optimal" half of the #430 verdict (the wall
//! half is the broad-9 ABBA); it complements the in-solve PROVE canary (1e-9 sparse-vs-dense
//! equivalence) that guards a single solve, by pinning the *answer* across the flip on a roster.

mod common;

use common::{
    OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_feasible_and_consistent_rel, fixture,
};
use lp_einheit::basis::{Basis, BasisColumns, SparseLu};
use lp_einheit::model::{Lp, Sense};
use lp_einheit::mps::parse_mps;
use lp_einheit::simplex::{Options, PresolveMode, solve_with};
use lp_einheit::solution::{Solution, Status};

const INF: f64 = f64::INFINITY;
const NEG_INF: f64 = f64::NEG_INFINITY;

/// Which feasibility band to judge the original-space point on — absolute for well-scaled fixtures,
/// magnitude-relative for the large / ill-conditioned ones (mirrors `presolve_roundtrip_gate`).
#[derive(Clone, Copy)]
enum FeasBand {
    Absolute,
    Relative,
}

/// Assemble an [`Lp`] from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes into CSC — the same
/// shape the other `solve()`-level test binaries use.
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            assert_eq!(coeffs.len(), n, "row {i} width mismatch");
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "btran-cost-model-oracle".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// Solve `lp` through the production `solve_with` spine (the carry's dual driver / Devex / Standard),
/// with the BTRAN cost model set to `cost_model`. Presolve is pinned **off** so the comparison is
/// purely the routing flip — never a presolve difference (the cost model lives on the basis the
/// driver factorizes, so `solve_with` carries the toggle straight through).
fn solve_with_cost_model(lp: &Lp, cost_model: bool) -> Solution {
    let basis = SparseLu::new(lp.num_rows());
    basis.set_btran_cost_model(cost_model);
    debug_assert_eq!(basis.btran_cost_model_enabled(), cost_model);
    solve_with(
        lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
        basis,
    )
}

/// **The same-optimum oracle.** The carry (cost model OFF) is the oracle; the STEP-2 challenger (ON)
/// must reproduce its observable outcome. For `Optimal` it must reach the **same objective** within
/// `OPT_TOL` and a feasible, objective-consistent point in the **original** variable space — never an
/// exact `==`, never a specific pivot path or iteration count (REQ-CORRECT-05; the reroute legitimately
/// changes those). `band` picks the feasibility tolerance for the postsolved point.
#[track_caller]
fn assert_same_optimum(name: &str, lp: &Lp, band: FeasBand) {
    let carry = solve_with_cost_model(lp, false);
    let challenger = solve_with_cost_model(lp, true);

    assert_eq!(
        carry.status,
        Status::Optimal,
        "{name}: carry (cost model OFF) must solve Optimal — it is the oracle",
    );
    assert_eq!(
        challenger.status,
        Status::Optimal,
        "{name}: STEP-2 challenger (cost model ON) must also solve Optimal, not {:?}",
        challenger.status,
    );
    // Same optimum — the reroute is invisible to the answer.
    assert_close(
        challenger.objective,
        carry.objective,
        OPT_TOL,
        &format!("{name}: cost-model-ON objective vs the carry (cost-model-OFF) optimum"),
    );
    // The returned point is feasible + objective-consistent in the original space, under both arms
    // (the challenger may land a different optimal vertex — REQ-CORRECT-05 — but it must be a real one).
    match band {
        FeasBand::Absolute => {
            assert_feasible_and_consistent(lp, &carry);
            assert_feasible_and_consistent(lp, &challenger);
        }
        FeasBand::Relative => {
            assert_feasible_and_consistent_rel(lp, &carry);
            assert_feasible_and_consistent_rel(lp, &challenger);
        }
    }
}

// --- Arm 1: the same-optimum roster (hand-LPs + Netlib known optima). ---

/// Every fast-tier fixture as `(name, Lp, FeasBand)`: tiny hand-computed LPs that exercise the dual
/// driver (and so issue DSE-validation BTRANs the cost model can re-route) across feasible shapes.
fn fast_roster() -> Vec<(&'static str, Lp, FeasBand)> {
    vec![
        // Unique equality system (x+y=3, x−y=1) → x=2, y=1.
        (
            "unique_equality",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(NEG_INF, INF), (NEG_INF, INF)],
                &[(vec![1.0, 1.0], 3.0, 3.0), (vec![1.0, -1.0], 1.0, 1.0)],
            ),
            FeasBand::Absolute,
        ),
        // Chained equality system (Leontief-style) — phase-1-heavy, more eta updates → more chained
        // BTRANs for the cost model to touch.
        (
            "chained_equality",
            build(
                Sense::Minimize,
                &[1.0, 1.0, 1.0, 1.0],
                &[(NEG_INF, INF); 4],
                &[
                    (vec![1.0, 0.0, 0.0, 0.0], 1.0, 1.0),
                    (vec![1.0, 1.0, 0.0, 0.0], 3.0, 3.0),
                    (vec![0.0, 1.0, 1.0, 0.0], 4.0, 4.0),
                    (vec![0.0, 0.0, 1.0, 1.0], 5.0, 5.0),
                ],
            ),
            FeasBand::Absolute,
        ),
        // Beale's cycling example — the reroute must not break anti-cycling.
        (
            "beale_cycling",
            build(
                Sense::Minimize,
                &[-0.75, 150.0, -0.02, 6.0],
                &[(0.0, INF), (0.0, INF), (0.0, 1.0), (0.0, INF)],
                &[
                    (vec![0.25, -60.0, -0.04, 9.0], NEG_INF, 0.0),
                    (vec![0.5, -90.0, -0.02, 3.0], NEG_INF, 0.0),
                ],
            ),
            FeasBand::Absolute,
        ),
        // Box-constrained LP with a non-trivial interior optimum (max 3x+2y s.t. x+y≤4, x+3y≤6).
        (
            "boxed_max",
            build(
                Sense::Maximize,
                &[3.0, 2.0],
                &[(0.0, INF), (0.0, INF)],
                &[
                    (vec![1.0, 1.0], NEG_INF, 4.0),
                    (vec![1.0, 3.0], NEG_INF, 6.0),
                ],
            ),
            FeasBand::Absolute,
        ),
    ]
}

/// **The gate, fast tier.** The STEP-2 reroute lands the carry's optimum on every fixture.
#[test]
fn same_optimum_fast_tier() {
    for (name, lp, band) in fast_roster() {
        assert_same_optimum(name, &lp, band);
    }
}

/// afiro: the cost-model reroute reaches the carry's optimum (the published `-464.75…`).
#[test]
fn same_optimum_afiro() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse");
    assert_same_optimum("afiro", &lp, FeasBand::Absolute);
}

/// adlittle: same optimum under the reroute (published `225494.96…`), relative band (large optimum).
#[test]
fn same_optimum_adlittle() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    assert_same_optimum("adlittle", &lp, FeasBand::Relative);
}

/// Belt-and-braces against numeric drift: pin the absolute published optima too, both arms. The
/// objective is a property of the instance (REQ-CORRECT-01), so the carry AND the challenger must hit
/// it — if the reroute moved the answer, this fails as a correctness regression, not a slow result.
#[test]
fn both_arms_hit_published_netlib_optima() {
    for (file, optimum) in [
        ("afiro.mps", -464.753_142_857_142_9_f64),
        ("adlittle.mps", 225_494.963_162_380_36_f64),
    ] {
        let lp = parse_mps(&fixture(file)).unwrap_or_else(|_| panic!("{file} must parse"));
        for &cost_model in &[false, true] {
            let sol = solve_with_cost_model(&lp, cost_model);
            assert_eq!(
                sol.status,
                Status::Optimal,
                "{file} (cost_model={cost_model}): must solve Optimal",
            );
            assert_close_rel(
                sol.objective,
                optimum,
                OPT_TOL,
                &format!("{file} (cost_model={cost_model}): objective vs published optimum"),
            );
        }
    }
}

/// greenbea (hard tier, the worst broad-9 instance and the one STEP-2 actually re-routes the most —
/// 25.3% of its BTRANs were the misrouted near-empty sweeps) under the cost model must land the carry's
/// optimum. Large-magnitude (≈ −7.26e7) → relative band. Behind `#[ignore]` like the other hard-tier
/// solves; run with `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to validate the #430 cost-model reroute"]
fn same_optimum_greenbea() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    assert_same_optimum("greenbea", &lp, FeasBand::Relative);
}

// --- Arm 2: non-vacuity — the cost model genuinely re-routes. ---

/// A random **sparse, well-conditioned** basis (strong unit-ish diagonal + a few small off-diagonals),
/// so a sparse RHS reaches a non-trivial but still sparse set — the hyper-sparse regime where the
/// routing decision actually bites. Mirrors `sparse_equivalence.rs::sparse_basis`.
struct DenseBasis {
    m: usize,
    a: Vec<f64>, // a[j*m + i] = B[i][j]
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

/// Build a `SparseLu` on `b`, then drive a `target`-update Forrest–Tomlin chain so the FT-chain guard
/// is live (the regime where the carry blanket-forces near-empty BTRANs dense). Returns the factorized
/// LU with an active eta chain. Driven exactly as `sparse_equivalence.rs` so the fixture matches.
fn lu_with_ft_chain(rng: &mut Rng, b: &DenseBasis, m: usize, target: usize) -> SparseLu {
    let mut lu = SparseLu::new(m);
    assert!(lu.refactorize(b), "LU nonsingular");
    let mut accepted = 0usize;
    let mut attempts = 0usize;
    while accepted < target && attempts < 400 {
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
    lu
}

/// Issue `count` near-empty unit-`e_k` BTRANs (1-nnz seeds, the DSE-validation shape) through the
/// already-FT-chained `lu`, and return how many took the **sparse** reachability route. Each seed is a
/// distinct unit vector so we sweep the row space, not one repeated call.
fn count_sparse_routes(lu: &SparseLu, m: usize, count: usize) -> u64 {
    use lp_einheit::basis::SparseVec;
    let before = lu.sparse_btran_count();
    for k in 0..count {
        let mut rhs = SparseVec::zeros(m);
        rhs.scatter_from_dense(&{
            let mut d = vec![0.0; m];
            d[k % m] = 1.0;
            d
        });
        let mut out = SparseVec::zeros(m);
        lu.btran_sparse(&rhs, &mut out);
    }
    lu.sparse_btran_count() - before
}

/// **Non-vacuity: the cost model genuinely re-routes.** With an active FT chain, near-empty `e_k`
/// BTRANs are exactly the calls the carry's EWMA blanket-force sweeps dense (the #430 misroute) but the
/// per-call cost model routes sparse. So `sparse_btran_count` over the identical sequence must be
/// **strictly higher** with the cost model ON — proof the [`assert_same_optimum`] gate is comparing two
/// genuinely different routings, not ON ≡ OFF. We first drive the EWMA dense (a burst of dense-ish
/// BTRANs) so the carry's `predicted_dense` guard is armed against the near-empty seeds.
#[test]
fn cost_model_reroutes_near_empty_btrans_sparse() {
    let mut rng = Rng(0x_0430_0002_0619_2026);
    let mut total_off_sparse = 0u64;
    let mut total_on_sparse = 0u64;
    let mut trials = 0u32;

    for _ in 0..40u32 {
        let m = 60 + rng.below(40) as usize;
        let b = sparse_basis(&mut rng, m);

        // Carry routing (cost model OFF, the default).
        let mut rng_carry = Rng(rng.0); // identical sub-stream for the two arms
        let lu_off = lu_with_ft_chain(&mut rng_carry, &b, m, 3);
        if lu_off.eta_count() < 2 {
            continue; // need a live chain for the blanket-force to bite
        }
        // Arm the EWMA dense: a handful of full-density BTRANs drag the running average up, so the
        // carry's `predicted_dense = !ft_etas.empty && density > K_HYPER_BTRAN` guard fires.
        warm_ewma_dense(&lu_off, m);
        let off_sparse = count_sparse_routes(&lu_off, m, 24);

        // Challenger routing (cost model ON) — rebuilt identically.
        let mut rng_on = Rng(rng.0);
        let lu_on = lu_with_ft_chain(&mut rng_on, &b, m, 3);
        lu_on.set_btran_cost_model(true);
        warm_ewma_dense(&lu_on, m);
        let on_sparse = count_sparse_routes(&lu_on, m, 24);

        trials += 1;
        total_off_sparse += off_sparse;
        total_on_sparse += on_sparse;
        // The per-call cost model must never be MORE conservative than the EWMA blanket-force: on the
        // identical sequence it routes at least as many sparse, every trial.
        assert!(
            on_sparse >= off_sparse,
            "cost model routed FEWER sparse ({on_sparse}) than the carry ({off_sparse}) — the per-call \
             model should never be more conservative than the EWMA blanket-force",
        );
        // Advance the outer stream so successive trials differ.
        rng.next_u64();
    }

    assert!(
        trials >= 10,
        "only {trials}/40 trials built a live FT chain — fixture too weak"
    );
    // Aggregate over the whole sweep (robust, not seed-fragile): with a live chain and the EWMA armed,
    // the carry blanket-forces near-empty `e_k` seeds dense, so it routes almost NONE of the 24×trials
    // BTRANs sparse, while the cost model routes them sparse on input nnz alone. The challenger total
    // must be strictly — and substantially — higher, or the same-optimum gate is vacuous (ON ≡ OFF) and
    // the #430 routing flip is not engaging (check `btran_route_dense` / the EWMA-warming).
    assert!(
        total_on_sparse > total_off_sparse,
        "across {trials} trials the cost model re-routed NO near-empty BTRAN sparse where the carry \
         forced it dense (on={total_on_sparse}, off={total_off_sparse}) — the same-optimum gate would \
         be vacuous (ON ≡ OFF). The #430 STEP-2 routing flip is not engaging.",
    );
}

/// Drag the BTRAN result-density EWMA up by issuing a burst of dense-input BTRANs, so the carry's
/// `predicted_dense` guard (which keys off the running average once an eta file is active) is armed
/// against the near-empty seeds that follow. A full-density RHS routes dense on both arms, but only the
/// carry lets that average then blanket-force the *subsequent* near-empty seeds.
fn warm_ewma_dense(lu: &SparseLu, m: usize) {
    use lp_einheit::basis::SparseVec;
    for _ in 0..8 {
        let mut rhs = SparseVec::zeros(m);
        rhs.scatter_from_dense(&vec![1.0; m]); // fully dense input → dense result → EWMA up
        let mut out = SparseVec::zeros(m);
        lu.btran_sparse(&rhs, &mut out);
    }
}
