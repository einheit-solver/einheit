//! **Property-based fuzz for reversible presolve** ([`einheit::lp::presolve`]).
//!
//! The hand-built and Netlib cases in `presolve.rs` pin specific reductions; this
//! binary fuzzes the *whole* presolve→solve→postsolve round trip against the
//! plain-solve oracle on many random LPs, so a reduction or postsolve-mapping bug
//! that no hand case happens to hit still surfaces. The invariant is the presolve
//! contract (Presolve — transformations applied before search to shrink and tighten the model; often the single biggest lever on wall time.: "must be reversible … must preserve correctness"):
//!
//! * **Objective agreement** — `solve(presolve(lp))` postsolved reaches the *same
//!   optimum* as `solve(lp)` (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)). The optimum is an instance property;
//!   the reduction must not move it.
//! * **Original-space feasibility** — the postsolved `x` is feasible and
//!   objective-consistent against the **untouched** model (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)), never
//!   merely against the reduced one. A postsolve that incorrectly restores a
//!   fixed/folded column lands an infeasible or inconsistent point here.
//!
//! The generator is the feasible-boxed-LP one shared with `solve_invariants.rs`
//! (boxed columns ⇒ a finite optimum ⇒ the correct status is always `Optimal`),
//! plus a denser, tighter variant that gives presolve more singleton rows / fixable
//! columns to actually reduce. Asserts on objective and feasibility only, never on
//! which reductions fired or in what order (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent};
use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, solve};
use einheit::lp::solution::{Solution, Status};
use einheit::model::{Lp, Sense};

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

/// Outcome of a presolve+postsolve round trip: the presolve verdict, the postsolved
/// solution (when `Reduced`), and whether presolve actually shrank the model (fewer
/// rows or columns than the original) — used to prove the fuzz isn't passing only on
/// no-op reductions.
struct ViaPresolve {
    status: PresolveStatus,
    solution: Option<Solution>,
    shrank: bool,
}

/// Solve `lp` through presolve+postsolve, mapping the reduced solution back to the
/// original variable space. Mirrors `presolve.rs::solve_via_presolve`, and also
/// reports whether the reduced model is strictly smaller than the input.
fn solve_via_presolve(lp: &Lp) -> ViaPresolve {
    let res = DefaultPresolve::default().presolve(lp);
    match res.status {
        PresolveStatus::Infeasible => ViaPresolve {
            status: PresolveStatus::Infeasible,
            solution: None,
            shrank: false,
        },
        PresolveStatus::Reduced => {
            let shrank =
                res.model.num_cols() < lp.num_cols() || res.model.num_rows() < lp.num_rows();
            let reduced = solve(&res.model, &Options::default());
            let x = res.reductions.postsolve(&reduced.x);
            ViaPresolve {
                status: PresolveStatus::Reduced,
                // Only `x` is lifted; struct-update carries the rest (robust to new fields).
                solution: Some(Solution { x, ..reduced }),
                shrank,
            }
        }
    }
}

/// The feasible-boxed-LP generator shared with `solve_invariants.rs`: `n` boxed
/// columns (`[0, ub]`) and `m` two-sided rows with slack windows around the
/// box-midpoint activity, so the model is always feasible and bounded.
fn random_boxed_lp(rng: &mut Rng, n: usize, m: usize, density_half: bool) -> Lp {
    let sense = if rng.below(2) == 0 {
        Sense::Minimize
    } else {
        Sense::Maximize
    };
    let obj: Vec<f64> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
    let col_lower = vec![0.0; n];
    let col_upper: Vec<f64> = (0..n).map(|_| rng.uniform(1.0, 5.0)).collect();

    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    let mut row_lower = vec![f64::NEG_INFINITY; m];
    let mut row_upper = vec![f64::INFINITY; m];

    let mut dense = vec![vec![0.0f64; n]; m];
    for (i, row) in dense.iter_mut().enumerate() {
        let mut activity_mid = 0.0;
        for (j, slot) in row.iter_mut().enumerate() {
            // `density_half`: ~half the entries (the solve_invariants shape).
            // Otherwise sparser (~1 in 4) so more singleton/empty rows appear for
            // presolve to actually reduce.
            let keep = if density_half {
                rng.below(2) == 0
            } else {
                rng.below(4) == 0
            };
            if keep {
                let a = rng.uniform(-2.0, 2.0);
                *slot = a;
                activity_mid += a * (col_upper[j] * 0.5);
            }
        }
        let slack = rng.uniform(2.0, 6.0);
        row_lower[i] = activity_mid - slack;
        row_upper[i] = activity_mid + slack;
    }
    for j in 0..n {
        for (i, row) in dense.iter().enumerate() {
            if row[j] != 0.0 {
                row_idx.push(i);
                val.push(row[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }

    Lp {
        name: "random-presolve".into(),
        sense,
        obj,
        obj_offset: rng.uniform(-2.0, 2.0),
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// **The fuzz.** Over many random feasible boxed LPs, the presolve+postsolve round
/// trip must reach the same optimum as a plain solve and land a point feasible in
/// the original space. A feasible bounded LP is never presolve-infeasible, so the
/// status path is always `Reduced` here.
#[test]
fn presolve_roundtrip_matches_plain_solve_on_random_lps() {
    let mut rng = Rng(0x_9E50_1E50_0609_2026);
    let mut reduced_seen = 0u32;
    let mut shrank = 0u32; // trials where presolve actually removed a row or column
    for trial in 0..400u32 {
        let n = 2 + rng.below(7) as usize; // 2..=8 columns
        let m = 1 + rng.below(7) as usize; // 1..=7 rows
        let density_half = rng.below(2) == 0;
        let lp = random_boxed_lp(&mut rng, n, m, density_half);

        // Plain-solve oracle.
        let plain = solve(&lp, &Options::default());
        assert_eq!(
            plain.status,
            Status::Optimal,
            "trial {trial}: a feasible boxed LP must solve Optimal (oracle), got {:?}",
            plain.status
        );
        assert_feasible_and_consistent(&lp, &plain);

        // Presolve+postsolve.
        let via = solve_via_presolve(&lp);
        assert_eq!(
            via.status,
            PresolveStatus::Reduced,
            "trial {trial}: a feasible LP must not be presolve-proven infeasible"
        );
        let sol = via.solution.expect("Reduced ⇒ a postsolved solution");
        reduced_seen += 1;
        if via.shrank {
            shrank += 1;
        }

        assert_eq!(
            sol.status,
            Status::Optimal,
            "trial {trial}: reduced model must also solve Optimal, got {:?}",
            sol.status
        );
        // Same optimum (instance property — the reduction cannot move it).
        assert_close(
            sol.objective,
            plain.objective,
            OPT_TOL,
            &format!("trial {trial}: presolve+postsolve optimum vs plain solve"),
        );
        // The postsolved point is feasible + objective-consistent in the ORIGINAL
        // space — the load-bearing reversibility check.
        assert_feasible_and_consistent(&lp, &sol);
    }
    assert!(
        reduced_seen > 0,
        "no LP went through the reduce+postsolve path — the fuzz covered nothing"
    );
    // The fuzz is only meaningful if presolve *actually reduced* on a real fraction
    // of trials — otherwise it is just re-testing the plain solver. Empty/singleton
    // rows and box-implied fixings on these sparse random LPs make many shrink.
    assert!(
        shrank > 20,
        "presolve shrank only {shrank}/400 models — the round trip is mostly no-op, \
         so this fuzz isn't exercising postsolve; densify or tighten the generator"
    );
}
