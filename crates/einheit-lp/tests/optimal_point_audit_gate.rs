//! **The final feasibility audit — `Optimal` is a claim about the returned point (#1710).**
//!
//! On Mészáros `misc/dano3mip` (presolve off) the shipped dual carry declared `Optimal 289.5746`
//! where HiGHS, CLP, GLOP and SoPlex read `576.2316` on the same file. The returned point violated
//! 664 rows and 763 column bounds: two #322 singular-basis repairs on the bound-flip handoff had
//! moved the vertex, and the primal cleanup — whose contract is a primal-feasible basis — priced
//! on regardless and concluded. Two fixes: the loops re-establish primal feasibility after a
//! repair (the dual at the true costs on the handoff path; primal phase 1 inside the primal loop),
//! and `finish` audits every `Optimal` point against the model — every column and every row at
//! the engine tolerance — downgrading a violating point to `IterationLimit` /
//! `StopReason::InfeasiblePoint` rather than lying.
//!
//! * **OPA-1** ([`dano3mip_never_returns_optimal_on_an_infeasible_point`], slow, `#[ignore]`):
//!   the reproducer — an `Optimal` must be the field's 576.2316 with a feasible point; any other
//!   outcome must not be `Optimal`.
//! * **OPA-2** ([`the_audit_reason_is_wired`]): the new stop reason has its wire name and
//!   description.

mod common;

use common::cache_dirs;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Status, StopReason};

/// **OPA-1.** dano3mip, presolve off, the shipped dual carry. ~10 minutes.
#[test]
#[ignore = "slow (dano3mip, ~10 min); --run-ignored lane"]
fn dano3mip_never_returns_optimal_on_an_infeasible_point() {
    let path = cache_dirs("meszaros")
        .into_iter()
        .map(|d| d.join("misc/dano3mip.mps"))
        .find(|p| p.exists());
    let Some(path) = path else {
        panic!(
            "misc/dano3mip.mps not found in labs/cache/meszaros — fetch the Circuit's meszaros suite"
        );
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            max_iters: 2_000_000,
            ..Options::default()
        },
    );
    if sol.status == Status::Optimal {
        assert!(
            (sol.objective - 576.231_620_27).abs() <= 1e-6 * 576.23,
            "an Optimal on dano3mip must be the field's 576.2316, got {}",
            sol.objective
        );
        common::assert_feasible_and_consistent_rel(&lp, &sol);
    } else {
        // Honest non-optimal outcomes are allowed here (the cell is hard); a lie is not.
        assert_ne!(
            sol.stop_reason,
            StopReason::Concluded,
            "a non-Optimal status must carry a reason"
        );
    }
}

/// **OPA-2.** The audit's stop reason is on the wire.
#[test]
fn the_audit_reason_is_wired() {
    assert_eq!(StopReason::InfeasiblePoint.as_str(), "infeasible_point");
    assert!(
        StopReason::InfeasiblePoint
            .describe()
            .contains("feasibility audit")
    );
}
