//! **eta-budget override — correctness gate.** The chainable
//! [`SparseLu::eta_budget`] combinator (+ `lp.simplex.factorization.eta_budget = K`) makes the refactorize-vs-drift axis
//! constructible below the 200 default (only ever measured upward). The override changes the
//! refactorize cadence → different FT-update chains → a different (legitimately moving) pivot
//! path, so it earns the two-arm same-optimum + non-vacuity gate; the wall verdict lives in the
//! experiment's Sprint ABBA, never here.

use einheit_lp::basis::SparseLu;
use einheit_lp::simplex::{Options, PresolveMode, solve_with_basis};
use einheit_lp::solution::Status;
use einheit_model::{Lp, Sense};

const OPT_TOL: f64 = 1e-6;

/// A dense-ish LP big enough to force several basis updates (so a tiny eta budget genuinely
/// changes the rebuild cadence): min Σxᵢ over x ≥ 0 with a band of coupling rows.
fn band_lp(n: usize) -> Lp {
    let m = n;
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for i in 0..m {
            let d = i.abs_diff(j);
            if d <= 2 {
                row_idx.push(i);
                val.push(if d == 0 { 3.0 } else { 1.0 });
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "eta-budget-gate".into(),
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

fn solve_at(lp: &Lp, budget: Option<usize>) -> einheit_lp::solution::Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let basis = match budget {
        Some(k) => SparseLu::new(lp.num_rows()).eta_budget(k),
        None => SparseLu::new(lp.num_rows()),
    };
    solve_with_basis(lp, &opts, basis)
}

/// **Same-optimum + non-vacuity.** A budget of 1 forces a rebuild after every update —
/// `eta_budget_refactorizes` must strictly exceed the carry's (the public counter is the
/// non-vacuity observable) while the objective stays the carry optimum.
#[test]
fn tiny_budget_fires_and_holds_the_optimum() {
    let lp = band_lp(60);
    let carry = solve_at(&lp, None);
    let tiny = solve_at(&lp, Some(1));

    assert_eq!(carry.status, Status::Optimal);
    assert_eq!(tiny.status, Status::Optimal);
    assert!(
        tiny.eta_budget_refactorizes > carry.eta_budget_refactorizes,
        "budget=1 must force strictly more eta-budget rebuilds ({} !> {})",
        tiny.eta_budget_refactorizes,
        carry.eta_budget_refactorizes
    );
    assert!(
        (tiny.objective - carry.objective).abs() < OPT_TOL * (1.0 + carry.objective.abs()),
        "same-optimum: {} vs {}",
        tiny.objective,
        carry.objective
    );
}

/// **Default pinning.** An explicit `eta_budget(200)` is byte-identical to the no-override carry
/// (the default IS 200) — the A arm of any ABBA cannot silently become the lever.
#[test]
fn explicit_default_budget_is_the_carry() {
    let lp = band_lp(60);
    let carry = solve_at(&lp, None);
    let explicit = solve_at(&lp, Some(200));
    assert_eq!(
        carry.iters, explicit.iters,
        "iteration path must be identical"
    );
    assert_eq!(
        carry.eta_budget_refactorizes,
        explicit.eta_budget_refactorizes
    );
    assert_eq!(carry.objective.to_bits(), explicit.objective.to_bits());
}
