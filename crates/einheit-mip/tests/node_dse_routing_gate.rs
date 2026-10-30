//! **The narrow-reopt DSE routing gate, MILP level** (The lever-gate protocol — the correctness gate every non-bit-identical lever needs: a same-optimum oracle plus a non-vacuity arm proving the lever actually fired.): with
//! `--dse-reopt-per-row-below` armed, every node **re-solve** below the bar recomputes DSE
//! weights through the per-row carry kernel while the cold root keeps the batched default — the
//! answer (status + objective) must not move, and the public node-stream counters
//! (`mip::Solution::lp_dse_recomputes` / `lp_dse_batched_recomputes`) must prove the routing
//! actually engaged (non-vacuity) and stop exactly at the root's share.
//!
//! Recomputes are forced with the shipped `dual.dse.recompute_interval = Some(1)` probe seam in
//! BOTH arms (the fixtures are tiny; without it a node re-solve may run zero recomputes and the
//! same-optimum arm would be vacuous). The arms differ only in the routing bar.

use einheit_lp::{Lp, Sense, VarType};
use einheit_mip as mip;
use einheit_model::LpBuilder;

/// Both-arms base: the MIP carry with the recompute probe forced. `bar` is the lever under test.
fn opts(bar: Option<usize>) -> mip::Options {
    let mut o = mip::Options::default();
    // Pinned to the carry FT scheme: this gate is about the node stream's DSE-recompute
    // ROUTING, and the batched recompute walks the carry's U frames, which the packed sequence
    // leaves after the first update — under the shipped packed default the interval-1 probe's
    // recomputes would read per-row for a reason that is not the routing rule under test.
    o.lp.ft_scheme_packed = false;
    o.lp.dual.dse.recompute_interval = Some(1);
    o.lp.dse_reopt_per_row_below = bar;
    // One racer: the arms are compared on exact node, iteration and recompute counts, which only
    // a single racer reproduces run to run, and only from the dual-simplex root (a raced root can
    // take either method's basis).
    o.racers = 1;
    o.root_lp = mip::RootLp::Dual;
    // The stateless node re-solve: the routing bar is read by `einheit_lp::reoptimize`, which
    // the node LPs take only with the node handle off (ADR 0140: the node handle runs by default).
    o.node_handle = false;
    o
}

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

/// A 6-var general-integer knapsack pair that needs a real tree (mirrors `pc_lever`): several
/// levels of branching — and therefore a real warm re-solve stream — before the proof closes.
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

/// The cold root's own recompute share, reproduced through the same LP configuration the driver
/// forces on node LPs (dual + presolve off). The routed arm's batched total must stop exactly
/// here: the root is a cold solve and the bar never touches cold solves.
fn root_share(lp: &Lp, bar: Option<usize>) -> u64 {
    let mut o = opts(bar).lp.clone();
    o.driver = einheit_lp::Driver::Dual;
    o.presolve = einheit_lp::PresolveMode::Off;
    einheit_lp::solve(lp, &o).dse_batched_recomputes
}

fn solve_arm(lp: &Lp, bar: Option<usize>) -> mip::Solution {
    mip::solve(
        lp,
        &opts(bar).with_brancher(mip::BranchingRule::most_fractional()),
    )
}

/// Arm 1 — same optimum: the routing bar may reshape per-node linear algebra, never the answer.
#[test]
fn same_optimum_vs_the_carry() {
    for lp in [knapsack(), deeper()] {
        let carry = solve_arm(&lp, None);
        let routed = solve_arm(&lp, Some(600));
        assert_eq!(carry.status, mip::Status::Optimal);
        assert_eq!(routed.status, mip::Status::Optimal);
        assert!(
            (routed.objective - carry.objective).abs() < 1e-9,
            "the routing bar changed the answer: {} vs {}",
            routed.objective,
            carry.objective
        );
    }
}

/// Arm 2 — non-vacuity on the public counters. Carry: every recompute in the stream is
/// batched-serviced (pins that the no-flag default is still the batched kernel — the A-arm
/// drift trap). Routed: the batched total collapses to exactly the cold root's share, while
/// recomputes keep firing — the node re-solves genuinely went per-row.
#[test]
fn node_stream_routes_per_row_below_the_bar() {
    let lp = deeper();
    let carry = solve_arm(&lp, None);
    assert!(
        carry.lp_dse_recomputes > 0,
        "zero recomputes in the whole node stream — the probe seam failed; the gate is vacuous"
    );
    assert_eq!(
        carry.lp_dse_batched_recomputes, carry.lp_dse_recomputes,
        "the no-flag carry is no longer batched everywhere — the A arm drifted"
    );

    let routed = solve_arm(&lp, Some(600));
    assert!(
        routed.lp_dse_recomputes > 0,
        "routed arm ran zero recomputes — vacuous"
    );
    assert!(
        routed.lp_dse_batched_recomputes < routed.lp_dse_recomputes,
        "the bar never engaged: every recompute is still batched (batched {} of {})",
        routed.lp_dse_batched_recomputes,
        routed.lp_dse_recomputes
    );
    assert_eq!(
        routed.lp_dse_batched_recomputes,
        root_share(&lp, Some(600)),
        "the routed arm's batched share must be exactly the cold root's (the bar must not leak \
         into cold solves, and must catch every warm re-solve)"
    );
}

/// Arm 3 — a bar the model width never crosses (`m ≥ bar`) is the exact carry: identical tree,
/// identical iteration count, identical objective bits, identical routing.
#[test]
fn bar_below_the_width_is_the_exact_carry() {
    let lp = deeper();
    let carry = solve_arm(&lp, None);
    let kept = solve_arm(&lp, Some(1)); // m = 2 rows: 2 < 1 is false — never fires
    assert_eq!(kept.status, carry.status);
    assert_eq!(kept.objective.to_bits(), carry.objective.to_bits());
    assert_eq!(kept.nodes, carry.nodes);
    assert_eq!(kept.lp_iters, carry.lp_iters);
    assert_eq!(kept.lp_dse_recomputes, carry.lp_dse_recomputes);
    assert_eq!(
        kept.lp_dse_batched_recomputes,
        carry.lp_dse_batched_recomputes
    );
    assert!(
        carry.lp_dse_batched_recomputes > 0,
        "identity comparison is vacuous without recomputes"
    );
}
