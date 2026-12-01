//! The parity check through the solve: the same answer with it on and off, and on a proof, no LP.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::parity::ParityOutcome;
use einheit::model::ModelBuilder;

/// Lights Out on a row of `n` cells: pressing cell `j` toggles `j` and its neighbours, and light
/// `i` must end `targets[i]` (`Σ presses − 2·y_i = target_i`, `y_i` integer). The objective counts
/// presses. `n = 2` has a singular system; `n = 3` a regular one.
fn lights_out_row(targets: &[f64]) -> Model {
    let n = targets.len();
    let mut b = ModelBuilder::new();
    b.sense(Sense::Minimize);
    let press: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
        .collect();
    let slack: Vec<_> = (0..n)
        .map(|i| b.add_var(format!("y{i}"), 0.0, 0.0, 2.0))
        .collect();
    for (i, &t) in targets.iter().enumerate() {
        let mut terms: Vec<_> = (i.saturating_sub(1)..(i + 2).min(n))
            .map(|j| (press[j], 1.0))
            .collect();
        terms.push((slack[i], -2.0));
        b.add_constraint(format!("light{i}"), &terms, t, t);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = (0..2 * n)
        .map(|j| {
            if j < n {
                VarType::Binary
            } else {
                VarType::Integer
            }
        })
        .collect();
    lp
}

fn solve(lp: &Model, parity: bool) -> einheit::mip::Solution {
    // One racer: the two arms compare statuses and optima, not paths.
    let opts = mip::Options {
        parity,
        workers: Some(1),
        ..mip::Options::default()
    };
    mip::solve(
        lp,
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    )
}

#[test]
fn an_infeasible_board_is_proved_before_any_lp() {
    let lp = lights_out_row(&[1.0, 0.0]);
    let off = solve(&lp, false);
    let on = solve(&lp, true);
    assert_eq!(
        off.status,
        mip::Status::Infeasible,
        "the search's own answer"
    );
    assert_eq!(on.status, mip::Status::Infeasible);
    assert_eq!(on.parity.outcome, ParityOutcome::Infeasible);
    assert_eq!(
        (on.nodes, on.lp_iters),
        (0, 0),
        "no LP after a parity proof"
    );
    assert_eq!(off.parity.outcome, ParityOutcome::Off);
}

#[test]
fn a_solvable_board_keeps_its_optimum() {
    for targets in [&[1.0, 1.0][..], &[1.0, 0.0, 1.0], &[1.0, 1.0, 1.0]] {
        let lp = lights_out_row(targets);
        let off = solve(&lp, false);
        let on = solve(&lp, true);
        assert_eq!(off.status, mip::Status::Optimal, "{targets:?}");
        assert_eq!(on.status, mip::Status::Optimal, "{targets:?}");
        assert_eq!(on.objective, off.objective, "{targets:?}");
        assert_eq!(on.parity.outcome, ParityOutcome::Consistent, "{targets:?}");
    }
}
