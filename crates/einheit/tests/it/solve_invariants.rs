//! Property-style invariant tests for [`einheit::lp::simplex::solve`].
//!
//! The spirit of property-based testing without a new dependency: a small,
//! seeded generator produces many *feasible, bounded* LPs (boxed variables, so a
//! finite optimum always exists), and for each we assert the invariants that
//! must hold on **every** run regardless of which optimal vertex the solver
//! returns (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)):
//!
//! * status is `Optimal` (a boxed LP with a feasible interior is never
//!   infeasible/unbounded);
//! * the returned `x` is feasible — bounds and rows within tolerance
//!   (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.));
//! * the reported objective equals `cᵀx + c₀` recomputed from the model
//!   (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.));
//! * re-solving the same instance yields the same *objective value* (a property
//!   of the instance, not the run) even though the vertex may differ.
//!
//! When `proptest` is later adopted workspace-wide (a shared-Cargo decision for
//! the lead), these become true generators; the invariants asserted stay the
//! same.

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent};
use einheit::lp::simplex::{Options, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, Sense};

/// Tiny deterministic LCG — reproducible instance generation, no extern crate.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        // Numerical Recipes LCG constants.
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    /// Uniform float in `[lo, hi]`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }
    /// Small integer in `[0, n)`.
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// Generate a random LP with `n` boxed variables (each in `[0, ub]`) and `m`
/// two-sided rows whose windows are deliberately slack enough to stay feasible
/// (lower well below, upper well above the activity at the box midpoint). Boxed
/// columns guarantee a finite optimum, so the correct status is always Optimal.
fn random_boxed_lp(rng: &mut Rng, n: usize, m: usize) -> Model {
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

    // Build dense rows first (so we can size windows around the box midpoint),
    // then transpose into CSC.
    let mut dense = vec![vec![0.0f64; n]; m];
    for (i, row) in dense.iter_mut().enumerate() {
        let mut activity_mid = 0.0;
        for (j, slot) in row.iter_mut().enumerate() {
            // sparse-ish: keep ~half the entries
            if rng.below(2) == 0 {
                let a = rng.uniform(-2.0, 2.0);
                *slot = a;
                activity_mid += a * (col_upper[j] * 0.5);
            }
        }
        // Window straddles the midpoint activity with generous slack -> feasible.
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

    Model {
        name: "random".into(),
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

#[test]
fn feasible_boxed_lps_satisfy_optimality_invariants() {
    let mut rng = Rng(0x5151_2025_0607_abcd);
    let mut checked = 0u32;
    for trial in 0..200u32 {
        let n = 1 + (rng.below(5) as usize); // 1..=5 variables
        let m = rng.below(5) as usize; // 0..=4 rows
        let lp = random_boxed_lp(&mut rng, n, m);

        let sol = solve(&lp, &Options::default());
        assert_eq!(
            sol.status,
            Status::Optimal,
            "trial {trial}: a boxed (hence bounded) feasible LP must solve to Optimal, got {:?}",
            sol.status
        );
        // Invariants that hold for whatever optimal vertex was returned.
        assert_feasible_and_consistent(&lp, &sol);

        // Same instance -> same optimal *objective* (instance property, not run
        // property): re-solve and compare values only, never the vertex.
        let sol2 = solve(&lp, &Options::default());
        assert_eq!(
            sol2.status,
            Status::Optimal,
            "trial {trial}: re-solve status"
        );
        assert_close(
            sol2.objective,
            sol.objective,
            OPT_TOL,
            &format!("trial {trial}: optimal objective is an instance invariant"),
        );
        checked += 1;
    }
    assert_eq!(checked, 200, "all generated instances were exercised");
}
