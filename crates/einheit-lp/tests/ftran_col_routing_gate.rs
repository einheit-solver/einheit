//! **class-routed entering-column FTRAN — correctness gate.** With
//! [`Options::ftran_col_routing`] on, `ftran_col` solves through [`Basis::ftran_sparse_col`]: the
//! entering column seeded sparse and routed hyper-sparse/dense on the `col_aq` class's **own**
//! result-density estimate (the same per-class density estimate HiGHS keeps — the τ-class estimator is never
//! shared). The reachability solve reorders the triangular arithmetic, so the lever is a
//! same-optimum path change (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)) — never byte-identity. Default **on** (ADR 0019 (the class-routed entering-column FTRAN is the default),
//! promoted on the post-re-race): the no-flag carry is the class-routed arm, pinned
//! bit-identical to explicit-on below; explicit-off is the A-arm of history, pinned dark by the
//! counter (the default-flip drift trap). The wall verdict lives in the
//! `ftran-class-routing-1144` experiment, never here.

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::basis::{Basis, BasisColumns, SparseLu, SparseVec};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

/// Solve with the routing lever on/off (presolve off so the roster models are solved as-is).
fn solve_arm(lp: &Lp, routing: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        ftran_col_routing: routing,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// A banded LP big enough that structural columns pass the strict `K_HYPER_COL_INPUT` gate
/// (3-nnz columns at m = 200 → input density 0.015) with locally-banded factors, so the routed
/// path genuinely fires in PR CI — the guaranteed-trigger fixture the non-vacuity arm needs.
fn band_lp(n: usize) -> Lp {
    let m = n;
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for i in 0..m {
            let d = i.abs_diff(j);
            if d <= 1 {
                row_idx.push(i);
                val.push(if d == 0 { 3.0 } else { 1.0 });
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "ftran-col-routing-gate-band".into(),
        sense: Sense::Minimize,
        obj: vec![1.0; n],
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; n],
        col_upper: vec![f64::INFINITY; n],
        row_lower: vec![1.0; m],
        row_upper: vec![f64::INFINITY; m],
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// **Same-optimum, fast roster**: the always-dense carry (the oracle) vs the class-routed
/// challenger. The routing may change the pivot path; the optimum may not move.
#[test]
fn routing_reaches_same_optimum_on_the_fast_roster() {
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
    }
}

/// **Non-vacuity + same-optimum (fast).** On the banded fixture the routed path must genuinely
/// fire — the guard-only [`Solution::col_ftran_sparse_routes`] counter is `> 0` with the lever on
/// and exactly `0` on the always-dense carry — while the optimum holds.
#[test]
fn routing_fires_and_holds_the_optimum_on_a_banded_lp() {
    let lp = band_lp(200);
    let off = solve_arm(&lp, false);
    let on = solve_arm(&lp, true);
    assert_eq!(off.status, Status::Optimal);
    assert_eq!(on.status, Status::Optimal);
    assert_lever_fired(
        on.col_ftran_sparse_routes,
        off.col_ftran_sparse_routes,
        "class-routed entering-column FTRAN on band-200",
    );
    assert_same_optimum("band-200", &lp, &off, &on, FeasBand::Absolute);
}

/// **Default-pinning (ADR 0019 (the class-routed entering-column FTRAN is the default)).** The no-flag default must be the class-routed arm —
/// bit-identical to an explicit `ftran_col_routing: true` and with the guard counter firing — so
/// a silent re-default cannot make an ABBA's two arms the same lever (the default-flip drift
/// trap). `lp.simplex.solves.ftran_col_routing = false` / an explicit `false` remains the A-arm of history, pinned
/// dark by the counter.
#[test]
fn no_flag_default_is_the_class_routed_arm() {
    assert!(
        Options::default().ftran_col_routing,
        "ADR 0019 (the class-routed entering-column FTRAN is the default): the class routing is the shipped default"
    );
    let lp = band_lp(120);
    let default_arm = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    let explicit_on = solve_arm(&lp, true);
    assert_eq!(default_arm.status, explicit_on.status);
    assert_eq!(
        default_arm.objective.to_bits(),
        explicit_on.objective.to_bits()
    );
    assert_eq!(default_arm.iters, explicit_on.iters);
    assert!(
        default_arm.col_ftran_sparse_routes > 0,
        "the shipped default must actually route the col class on the band fixture"
    );
    let explicit_off = solve_arm(&lp, false);
    assert_eq!(
        explicit_off.col_ftran_sparse_routes, 0,
        "the off arm (the A-arm of history) must never take the class-routed sparse path"
    );
}

// --- basis-level router mechanics (the two-signal gate + the per-class split) -----------------

/// A dense-column basis matrix for driving the router directly.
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

/// A diagonal basis: every unit seed's reachability is exactly itself, so a sparse seed's result
/// is maximally sparse (density `1/m`) and a dense input's result is dense — the two regimes the
/// router must separate.
fn diag_basis(m: usize) -> DenseBasis {
    let mut b = DenseBasis {
        m,
        a: vec![0.0; m * m],
    };
    for i in 0..m {
        b.set(i, i, 2.0);
    }
    b
}

fn unit_seed(m: usize, k: usize) -> SparseVec {
    let mut d = vec![0.0; m];
    d[k] = 1.0;
    let mut s = SparseVec::zeros(m);
    s.scatter_from_dense(&d);
    s
}

fn dense_seed(m: usize) -> SparseVec {
    let mut s = SparseVec::zeros(m);
    s.scatter_from_dense(&vec![1.0; m]);
    s
}

/// **Per-class split (the point of).** Driving the τ-class estimator dense must NOT park
/// the col-class router: after a burst of dense `ftran_sparse` (τ-entry) calls, a sparse col seed
/// still takes the reachability path. One shared estimator — the pre-shape — would
/// blanket-force it dense; the per-class split is what removes the measured 19–21% misroute.
#[test]
fn col_router_ignores_the_tau_class_estimator() {
    let m = 100;
    let mut lu = SparseLu::new(m);
    assert!(lu.refactorize(&diag_basis(m)), "diag basis nonsingular");

    // Drag the τ-class EWMA fully dense (dense input → dense fallback → density ~1 observed).
    let mut out = SparseVec::zeros(m);
    for _ in 0..6 {
        lu.ftran_sparse(&dense_seed(m), &mut out);
    }

    // The col class must be unaffected: a 1-nnz seed routes sparse on its own fresh estimator.
    let before = lu.sparse_col_ftran_count();
    lu.ftran_sparse_col(&unit_seed(m, 3), &mut out);
    assert_eq!(
        lu.sparse_col_ftran_count(),
        before + 1,
        "a sparse col seed must route sparse regardless of the τ-class estimator — the per-class \
         split is the lever"
    );
    assert!((out.values[3] - 0.5).abs() < 1e-12, "D⁻¹·e_3 = e_3/2");
}

/// **The class EWMA parks a dense-running col class (the self-protection).** After the col
/// class's own results run dense, the same sparse seed that routed sparse on a fresh estimator
/// must be forced dense by `K_HYPER_COL_CLASS` — the signal half that makes the input-only gate's
/// measured 45–83% regret impossible.
#[test]
fn col_router_parks_after_dense_col_results() {
    let m = 100;
    let mut lu = SparseLu::new(m);
    assert!(lu.refactorize(&diag_basis(m)), "diag basis nonsingular");
    let mut out = SparseVec::zeros(m);

    // Fresh estimator: the sparse seed routes sparse (the fire arm of this very test).
    lu.ftran_sparse_col(&unit_seed(m, 0), &mut out);
    assert_eq!(
        lu.sparse_col_ftran_count(),
        1,
        "fresh col estimator routes sparse"
    );

    // Drag the col-class EWMA dense (dense inputs fail the input gate → dense fallback feeds the
    // estimator dense results; one observation lifts the EWMA to ~0.5 > K_HYPER_COL_CLASS).
    for _ in 0..3 {
        lu.ftran_sparse_col(&dense_seed(m), &mut out);
    }

    // The identical sparse seed is now parked dense by the class ceiling.
    let before = lu.sparse_col_ftran_count();
    lu.ftran_sparse_col(&unit_seed(m, 0), &mut out);
    assert_eq!(
        lu.sparse_col_ftran_count(),
        before,
        "a dense-running col class must park its sparse path (the class-EWMA half of the gate)"
    );
}

/// **Hard tier (nightly `--run-ignored all`).** greenbea is the probe's biggest prize (55.7% of
/// entering-column results hyper-sparse): the routing must fire heavily and hold the published
/// optimum under the relative band (ill-conditioned row activities ~1e4).
#[test]
#[ignore = "slow large Netlib LP; nightly --run-ignored all"]
fn routing_fires_and_holds_optimum_on_greenbea() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("parse greenbea");
    let off = solve_arm(&lp, false);
    let on = solve_arm(&lp, true);
    assert_lever_fired(
        on.col_ftran_sparse_routes,
        off.col_ftran_sparse_routes,
        "class-routed entering-column FTRAN on greenbea",
    );
    assert_same_optimum("greenbea", &lp, &off, &on, FeasBand::Relative);
}

/// **Hard tier, the protection cell.** 25fv47 is the dead end's regression cell (dense-fanning
/// results); its class EWMA should park the sparse path most of the time, so no firing is asserted
/// — the arm pins that whatever the router does there, the optimum holds under the relative band.
#[test]
#[ignore = "slow large Netlib LP; nightly --run-ignored all"]
fn routing_holds_optimum_on_25fv47() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("parse 25fv47");
    let off = solve_arm(&lp, false);
    let on = solve_arm(&lp, true);
    assert_same_optimum("25fv47", &lp, &off, &on, FeasBand::Relative);
}
