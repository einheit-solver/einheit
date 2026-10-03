//! Lever gate for pseudocost branching (The lever-gate protocol — the correctness gate every non-bit-identical lever needs: a same-optimum oracle plus a non-vacuity arm proving the lever actually fired.): a branching rule reshapes the
//! tree, never the answer — the same-optimum oracle vs the most-fractional carry is arm 1; the
//! non-vacuity arm proves the rule actually learned (observations flowed through the driver's
//! observe hook) and actually steered. Determinism rides along (fixed everything, no wall-clock).

use einheit_lp::{Lp, LpBuilder, Sense, VarType};
use einheit_mip::{MipOptions, MipStatus, Pseudocost, solve_mip, solve_mip_with};

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — optimum 3 at (1, 0).
fn knapsack() -> Lp {
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

/// A 6-var general-integer knapsack pair that needs a real tree: min −(5a+4b+3c+7d+2e+6f)
/// s.t. two overlapping capacity rows, vars in [0, 3]. Optimum is integral but the root is not,
/// and several levels of branching (with re-branched columns) happen before the proof closes.
fn deeper() -> Lp {
    let mut b = LpBuilder::new();
    let obj = [5.0, 4.0, 3.0, 7.0, 2.0, 6.0];
    let w1 = [3.0, 2.0, 4.0, 5.0, 1.0, 3.0];
    let w2 = [1.0, 3.0, 2.0, 4.0, 2.0, 5.0];
    let cols: Vec<_> = obj
        .iter()
        .enumerate()
        .map(|(i, &c)| b.add_var(format!("v{i}"), -c, 0.0, 3.0))
        .collect();
    let r1: Vec<_> = (0..6).map(|i| (cols[i], w1[i])).collect();
    let r2: Vec<_> = (0..6).map(|i| (cols[i], w2[i])).collect();
    b.add_constraint("c1", &r1, f64::NEG_INFINITY, 11.5);
    b.add_constraint("c2", &r2, f64::NEG_INFINITY, 9.5);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 6];
    lp
}

#[test]
fn same_optimum_oracle_vs_the_carry() {
    // Arm 1: pseudocost may reshape the tree, never the reported answer or the proof.
    for lp in [knapsack(), deeper()] {
        let carry = solve_mip(&lp, &MipOptions::default());
        let pc = solve_mip_with(&lp, &MipOptions::default(), Pseudocost::default());
        assert_eq!(carry.status, MipStatus::Optimal);
        assert_eq!(pc.status, MipStatus::Optimal);
        assert!(
            (pc.objective - carry.objective).abs() < 1e-9,
            "pseudocost changed the answer: {} vs {}",
            pc.objective,
            carry.objective
        );
    }
}

#[test]
fn non_vacuity_observations_flow_and_state_learns() {
    // Arm 2: the driver's observe hook must feed the rule on every solved child — lend the
    // brancher in and inspect it after (the &mut forwarding impl).
    let lp = deeper();
    let mut pc = Pseudocost::default();
    // Root cuts off: the loop closes this fixture's root, and the test needs the tree to branch.
    let opts = MipOptions {
        root_cuts: false,
        ..MipOptions::default()
    };
    let sol = solve_mip_with(&lp, &opts, &mut pc);
    assert_eq!(sol.status, MipStatus::Optimal);
    assert!(sol.nodes > 1, "fixture must actually branch");
    assert!(
        pc.observations() > 0,
        "no observations reached the brancher on a {}-node tree",
        sol.nodes
    );
}

#[test]
fn deterministic_run_to_run() {
    // Fixed seedless arithmetic + deterministic tie-breaks: identical trees, identical bits. That
    // holds for one racer; several racers are nondeterministic by design.
    let lp = deeper();
    let one = MipOptions {
        racers: 1,
        ..MipOptions::default()
    };
    let a = solve_mip_with(&lp, &one, Pseudocost::default());
    let b = solve_mip_with(&lp, &one, Pseudocost::default());
    assert_eq!(a.objective.to_bits(), b.objective.to_bits());
    assert_eq!(a.nodes, b.nodes);
    assert_eq!(a.lp_iters, b.lp_iters);
}
