//! Solve-to-known-optimum tests for [`einheit::lp::simplex::solve`].
//!
//! Two layers, both checking *correctness*, never a specific run (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)
//! — no determinism is assumed; we never assert *which* optimal vertex came
//! back, only that the reported objective is the instance's true optimum and the
//! returned point is feasible and objective-consistent):
//!
//! * **Hand-computed LPs** — tiny problems whose optimum is worked out by hand,
//!   checked to 1e-6 (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)). Each also passes the feasibility /
//!   objective-consistency oracle.
//! * **Netlib regression** — afiro (`-464.7531428571`) and adlittle
//!   (`225494.96316238036`), the published optima, guard against numeric drift:
//!   a wrong objective here is a *correctness* failure, not a slow result.

use crate::common;

use common::{
    OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_feasible_and_consistent_rel, fixture,
};
use einheit::lp::simplex::{Options, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;
use einheit::model::{Model, Sense};

const INF: f64 = f64::INFINITY;

/// Build a dense-input [`Model`] from `rows` (each a full-length coefficient vector
/// plus a `[lower, upper]` window) into the crate's CSC form. Keeps the
/// hand-computed cases readable while still hitting the real CSC code paths.
struct Builder {
    sense: Sense,
    obj: Vec<f64>,
    obj_offset: f64,
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    rows: Vec<(Vec<f64>, f64, f64)>,
}

impl Builder {
    fn new(sense: Sense, obj: &[f64]) -> Self {
        let n = obj.len();
        Self {
            sense,
            obj: obj.to_vec(),
            obj_offset: 0.0,
            col_lower: vec![0.0; n],
            col_upper: vec![INF; n],
            rows: Vec::new(),
        }
    }

    fn col_bounds(mut self, j: usize, lo: f64, hi: f64) -> Self {
        self.col_lower[j] = lo;
        self.col_upper[j] = hi;
        self
    }

    /// Add a row `lo ≤ coeffs·x ≤ hi`.
    fn row(mut self, coeffs: &[f64], lo: f64, hi: f64) -> Self {
        assert_eq!(coeffs.len(), self.obj.len(), "row width mismatch");
        self.rows.push((coeffs.to_vec(), lo, hi));
        self
    }

    fn build(self) -> Model {
        let n = self.obj.len();
        let m = self.rows.len();
        // CSC: walk columns, gathering each column's nonzeros across all rows.
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        let mut val = Vec::new();
        for j in 0..n {
            for (i, (coeffs, _, _)) in self.rows.iter().enumerate() {
                if coeffs[j] != 0.0 {
                    row_idx.push(i);
                    val.push(coeffs[j]);
                }
            }
            col_ptr[j + 1] = row_idx.len();
        }
        let row_lower = self.rows.iter().map(|r| r.1).collect();
        let row_upper = self.rows.iter().map(|r| r.2).collect();
        Model {
            name: "handcomputed".into(),
            sense: self.sense,
            obj: self.obj,
            obj_offset: self.obj_offset,
            col_ptr,
            row_idx,
            val,
            col_lower: self.col_lower,
            col_upper: self.col_upper,
            row_lower,
            row_upper,
            col_type: Vec::new(),
            col_names: (0..n).map(|j| format!("x{j}")).collect(),
            row_names: (0..m).map(|i| format!("c{i}")).collect(),
        }
    }
}

/// min x + y s.t. x + y ≥ 1, x,y ≥ 0. Optimum 1 on the whole face x+y=1.
/// We assert the *value* (1.0) and feasibility — never which corner is returned.
#[test]
fn min_sum_with_ge_constraint() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .row(&[1.0, 1.0], 1.0, INF)
        .build();
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 1.0, OPT_TOL, "min x+y s.t. x+y>=1");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A 2-D LP with a unique optimal vertex.
/// max 3x + 2y  s.t.  x + y ≤ 4,  x + 3y ≤ 6,  x,y ≥ 0.
/// Vertices: (0,0)=0, (4,0)=12, (0,2)=4, (3,1)=11. Optimum 12 at (4,0).
#[test]
fn max_two_constraints_unique_vertex() {
    let lp = Builder::new(Sense::Maximize, &[3.0, 2.0])
        .row(&[1.0, 1.0], -INF, 4.0)
        .row(&[1.0, 3.0], -INF, 6.0)
        .build();
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 12.0, OPT_TOL, "max 3x+2y");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Equality-constrained LP with finite variable upper bounds.
/// min -x - 2y  s.t.  x + y = 10,  0 ≤ x ≤ 6,  0 ≤ y ≤ 8.
/// To minimize -x-2y (i.e. maximize x+2y) on x+y=10 push y up: y=8, x=2.
/// Objective = -(2) - 2(8) = -18.
#[test]
fn equality_with_box_bounds() {
    let lp = Builder::new(Sense::Minimize, &[-1.0, -2.0])
        .col_bounds(0, 0.0, 6.0)
        .col_bounds(1, 0.0, 8.0)
        .row(&[1.0, 1.0], 10.0, 10.0)
        .build();
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, -18.0, OPT_TOL, "min -x-2y s.t. x+y=10");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Objective constant offset must flow through to the reported value.
/// min x + 5  s.t.  x ≥ 3  ->  optimum 8 at x=3.
#[test]
fn objective_offset_is_added() {
    let mut b = Builder::new(Sense::Minimize, &[1.0]).row(&[1.0], 3.0, INF);
    b.obj_offset = 5.0;
    let lp = b.build();
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 8.0, OPT_TOL, "min x+5 s.t. x>=3");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A ranged row drives the optimum.
/// min y  s.t.  2 ≤ x + y ≤ 5,  0 ≤ x ≤ 1,  y ≥ 0.
/// Minimize y: pick x as large as possible (x=1) then y=1 to reach the lower
/// edge x+y=2. Optimum y=1.
#[test]
fn ranged_row_optimum() {
    let lp = Builder::new(Sense::Minimize, &[0.0, 1.0])
        .col_bounds(0, 0.0, 1.0)
        .row(&[1.0, 1.0], 2.0, 5.0)
        .build();
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 1.0, OPT_TOL, "min y s.t. 2<=x+y<=5, x<=1");
    assert_feasible_and_consistent(&lp, &sol);
}

/// afiro (Netlib) — published optimum −464.7531428571. Numeric-drift guard.
#[test]
fn afiro_known_optimum() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse");
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "afiro is a feasible, bounded LP"
    );
    assert_close(sol.objective, -464.7531428571, OPT_TOL, "afiro optimum");
    assert_feasible_and_consistent(&lp, &sol);
}

/// adlittle (Netlib) — published optimum 225494.96316238036. Numeric-drift guard.
#[test]
fn adlittle_known_optimum() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "adlittle is a feasible, bounded LP"
    );
    assert_close(
        sol.objective,
        225_494.963_162_380_36,
        OPT_TOL,
        "adlittle optimum",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// `OBJSENSE MAXIMIZE` must flow from the MPS file through to the solve — the
/// "silent correctness trap" where a maximize file is solved as a minimize.
///
/// `maximize.mps` is `max 3x + 2y s.t. x+y ≤ 4, x+3y ≤ 6, x,y ≥ 0`, optimum 12
/// at (4,0). Solved (incorrectly) as a minimize it would be 0 at the origin, so
/// the value 12 — not merely the parsed sense — distinguishes a correct read.
#[test]
fn objsense_maximize_is_solved_as_a_maximize() {
    let lp = parse_mps(&fixture("maximize.mps")).expect("maximize.mps must parse");
    assert_eq!(
        lp.sense,
        Sense::Maximize,
        "OBJSENSE MAXIMIZE must set the model sense"
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        12.0,
        OPT_TOL,
        "max 3x+2y via OBJSENSE (would be 0 if solved as minimize)",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Hard-tier Netlib regression (the broad-9 instances present as fixtures). ---
//
// afiro/adlittle above guard the SMALL instances and run in PR CI. The broad-9 HARD tier
// (greenbea, 25fv47, 80bau3b, degen3) carried NO carry numeric-drift guard against its
// published optimum anywhere — the only hard-tier same-optimum checks were the `#[ignore]`'d
// arm-vs-arm comparisons in `btran_cost_model_oracle.rs` (challenger vs carry, not carry vs
// the published value). These pin the **carry** (the shipped solve) to each instance's
// published optimum, so a numeric drift on the hardest, worst-conditioned instances surfaces
// as a *correctness* failure rather than slipping through. They are `#[ignore]`'d (each is a
// slow large solve) and run by the nightly `cargo nextest --run-ignored all` job;
// invoke locally with `--run-ignored all` (or `--ignored`).
//
// The optimum is a property of the instance (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)), invariant to the driver, so the
// default `solve` spine is the right check — we assert only the objective + feasibility, never
// a vertex or iteration count (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Big-magnitude optima use a *relative* band
// (`assert_close_rel`/`assert_feasible_and_consistent_rel`): a flat 1e-6 absolute band is the
// wrong tool when the objective runs to ~1e7 and row activities to ~1e4 (it would falsely
// reject a point correct to ~1e-12 relative — a pitfall already hit once).
//
// **Anchored to the published high-accuracy optimum, NOT our own solve** — otherwise this test
// just re-asserts our current output and cannot catch drift toward a *wrong* answer. The values
// are Hager's LP-DASA high-precision table (10^-12 tolerance, people.clas.ufl.edu/hager), the
// modern reference. We deliberately do NOT use the Netlib `readme` (MINOS 5.3 on a VAX, 1988):
// it is a known *stale/imprecise* source — its greenbea value (-7.2462405908e7) is wrong to all
// but ~3 significant figures (a MINOS scaling/tolerance artifact; the true optimum is ~-7.25553e7),
// and its 80bau3b value (9.8723216072e5) drifted from the true 9.87224192409e5. Our carry matches
// the DASA values to the relative band on every instance, which is the property under test.

/// greenbea (Netlib) — published optimum −7.255_525_039_16e7 (Hager LP-DASA, 10^-12), the
/// worst-conditioned broad-9 instance. Relative band (large magnitude). The Netlib `readme`
/// value (-7.2462405908e7) is the known-wrong MINOS one — see the section header. Numeric-drift guard.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all (nightly job)"]
fn greenbea_known_optimum() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "greenbea is feasible and bounded"
    );
    assert_close_rel(
        sol.objective,
        -72_555_250.391_6,
        OPT_TOL,
        "greenbea optimum",
    );
    assert_feasible_and_consistent_rel(&lp, &sol);
}

/// 25fv47 (Netlib) — published optimum 5.501_845_888_29e3 (Hager LP-DASA, 10^-12; the Netlib
/// `readme` agrees here). Relative band (large row activities). Numeric-drift guard.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all (nightly job)"]
fn fv47_known_optimum() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "25fv47 is feasible and bounded"
    );
    assert_close_rel(sol.objective, 5_501.845_888_29, OPT_TOL, "25fv47 optimum");
    assert_feasible_and_consistent_rel(&lp, &sol);
}

/// 80bau3b (Netlib) — published optimum 9.872_241_924_09e5 (Hager LP-DASA, 10^-12). Relative band
/// (large magnitude). The Netlib `readme` value (9.8723216072e5) is stale — see the section
/// header. Numeric-drift guard.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all (nightly job)"]
fn bau3b_known_optimum() {
    let lp = parse_mps(&fixture("80bau3b.mps")).expect("80bau3b.mps must parse");
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "80bau3b is feasible and bounded"
    );
    assert_close_rel(sol.objective, 987_224.192_409, OPT_TOL, "80bau3b optimum");
    assert_feasible_and_consistent_rel(&lp, &sol);
}

/// degen3 (Netlib) — published optimum ≈ −987.294, a heavily *degenerate* LP (the anti-cycling
/// stress case). Small magnitude → absolute band. Numeric-drift guard.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all (nightly job)"]
fn degen3_known_optimum() {
    let lp = parse_mps(&fixture("degen3.mps")).expect("degen3.mps must parse");
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "degen3 is feasible and bounded"
    );
    assert_close(sol.objective, -987.294_000_000_0, OPT_TOL, "degen3 optimum");
    assert_feasible_and_consistent(&lp, &sol);
}
