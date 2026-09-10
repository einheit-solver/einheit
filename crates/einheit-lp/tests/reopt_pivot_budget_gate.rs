//! **The warm child's pivot budget** — on the persistent handle a Devex child (ADR 0081: a warm child re-solved on the handle prices on a fresh Devex framework; a warm
//! child re-solved on the handle prices on Devex) gets a pivot budget equal to the root solve's
//! own pivot count; a child that spends it without concluding is aborted and re-entered on the
//! same node from the parent's basis on exact steepest-edge weights, and the handle prices every
//! later child on steepest-edge for the rest of the dive. No fitted constant: the bar is 1× the
//! root's pivots, and the caller says what the root took (`LpReopt::set_root_pivots`).
//!
//! * **RPB-1** ([`a_child_that_spends_its_budget_is_re_entered_on_steepest_edge`]): the
//!   mechanism, driven with a root count of one pivot on a node that needs several — the child
//!   returns Optimal at the cold node optimum, reports the abort and the pivots it discarded,
//!   prices on steepest-edge, and the handle is latched: the next child runs steepest-edge with
//!   no budget and no abort.
//! * **RPB-2** ([`the_budget_is_inert_off_or_untold_or_unspent`]): the non-vacuity complement —
//!   the same node with the budget off, with the root count untold, and with a root count the
//!   child never reaches, runs Devex and reports no abort; and a `max_iters` the caller set at or
//!   below the budget is the caller's cap, not the budget's signal.

use einheit_lp::simplex::{EdgeWeightMode, PresolveMode, ReoptEdgeWeight};
use einheit_lp::{
    Driver, Lp, LpBuilder, LpReopt, Options, Sense, Status, StopReason, WarmStart, solve,
};

fn dual_opts(budget: bool) -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        reopt_edge_weight: ReoptEdgeWeight::Devex,
        reopt_pivot_budget: budget,
        ..Options::default()
    }
}

/// `min Σ x_i` over the cyclic cover `x_i + x_{i+1 mod m} ≥ 1`, `x ≥ 0`, odd `m`: the root
/// optimum is every `x_i = ½`; fixing several columns to 1 is a re-solve of at least as many
/// pivots (the columns are unboxed so no bound flip can stand in for a pivot).
fn cyclic_cover(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("CYCLIC_COVER");
    b.sense(Sense::Minimize);
    let xs: Vec<_> = (0..m)
        .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        b.add_constraint(
            format!("c{i}"),
            &[(xs[i], 1.0), (xs[(i + 1) % m], 1.0)],
            1.0,
            f64::INFINITY,
        );
    }
    b.build().expect("valid")
}

fn cold_with_bounds(lp: &Lp, bounds: &[(usize, f64, f64)], opts: &Options) -> f64 {
    let mut node = lp.clone();
    for &(j, lo, hi) in bounds {
        node.col_lower[j] = lo;
        node.col_upper[j] = hi;
    }
    let s = solve(&node, opts);
    assert_eq!(s.status, Status::Optimal);
    s.objective
}

const M: usize = 51;
/// Five columns fixed to 1 around the cycle: each is a basic variable pushed off its value, so
/// the child needs at least five pivots (a single fix is one pivot, which a budget of one could
/// conclude on).
const NODE_1: [(usize, f64, f64); 5] = [
    (0, 1.0, 1.0),
    (10, 1.0, 1.0),
    (20, 1.0, 1.0),
    (30, 1.0, 1.0),
    (40, 1.0, 1.0),
];
const NODE_2: [(usize, f64, f64); 7] = [
    (0, 1.0, 1.0),
    (10, 1.0, 1.0),
    (20, 1.0, 1.0),
    (30, 1.0, 1.0),
    (40, 1.0, 1.0),
    (5, 1.0, 1.0),
    (25, 1.0, 1.0),
];

/// **RPB-1.**
#[test]
fn a_child_that_spends_its_budget_is_re_entered_on_steepest_edge() {
    let lp = cyclic_cover(M);
    let opts = dual_opts(true);
    let root = solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal);
    let node1_obj = cold_with_bounds(&lp, &NODE_1, &opts);
    let node2_obj = cold_with_bounds(&lp, &NODE_2, &opts);

    let mut handle = LpReopt::new();
    // a root of one pivot: any child that needs more than one has "spent the root".
    handle.set_root_pivots(1);
    let child = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &NODE_1,
        },
        &opts,
    );
    assert_eq!(
        (child.status, child.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "the re-entry concludes the node"
    );
    assert!(
        (child.objective - node1_obj).abs() < 1e-9,
        "re-entered child {} vs cold node {node1_obj}",
        child.objective
    );
    assert_eq!(
        child.reopt_budget_abort,
        Some(1),
        "the Devex child spent its one-pivot budget and was aborted"
    );
    assert_eq!(
        child.reopt_pricer,
        Some(EdgeWeightMode::DualSteepestEdge),
        "the re-entry prices on steepest-edge"
    );
    assert!(child.iters > 1, "the node needs more than the budget");
    assert!(handle.steepest_latched());
    assert_eq!(handle.budget_aborts(), 1);

    // latched: the next child runs steepest-edge from the handle's own basis, no budget, no
    // abort — the inherited weights carry the rest of the dive.
    let next = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &child.var_status,
            bound_changes: &NODE_2,
        },
        &opts,
    );
    assert_eq!(next.status, Status::Optimal);
    assert!((next.objective - node2_obj).abs() < 1e-9);
    assert_eq!(next.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
    assert_eq!(next.reopt_budget_abort, None);
    assert_eq!(handle.budget_aborts(), 1);
}

/// **RPB-2.**
#[test]
fn the_budget_is_inert_off_or_untold_or_unspent() {
    let lp = cyclic_cover(M);
    let root = solve(&lp, &dual_opts(true));
    assert_eq!(root.status, Status::Optimal);
    let node1_obj = cold_with_bounds(&lp, &NODE_1, &dual_opts(true));
    let warm = WarmStart {
        basis: &root.var_status,
        bound_changes: &NODE_1,
    };

    // off: the ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework) child, whatever the root took.
    let mut off = LpReopt::new();
    off.set_root_pivots(1);
    let s = off.reoptimize(&lp, &warm, &dual_opts(false));
    assert_eq!(s.status, Status::Optimal);
    assert!((s.objective - node1_obj).abs() < 1e-9);
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualDevex));
    assert_eq!(s.reopt_budget_abort, None);
    assert!(
        s.iters > 1,
        "the fixture must need more than one pivot, or RPB-1 proves nothing"
    );
    assert!(!off.steepest_latched());

    // on but untold: the handle never saw the root, so no budget is armed.
    let mut untold = LpReopt::new();
    let s = untold.reoptimize(&lp, &warm, &dual_opts(true));
    assert_eq!(s.status, Status::Optimal);
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualDevex));
    assert_eq!(s.reopt_budget_abort, None);
    assert!(!untold.steepest_latched());

    // on and told a root the child never reaches: Devex concludes inside the budget.
    let mut roomy = LpReopt::new();
    roomy.set_root_pivots(10_000);
    let s = roomy.reoptimize(&lp, &warm, &dual_opts(true));
    assert_eq!(s.status, Status::Optimal);
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualDevex));
    assert_eq!(s.reopt_budget_abort, None);
    assert!(!roomy.steepest_latched());

    // the caller's own cap at or below the budget is the caller's signal, not the budget's: the
    // child stops on it, on Devex, with no abort and no latch.
    let mut capped = LpReopt::new();
    capped.set_root_pivots(1);
    let s = capped.reoptimize(
        &lp,
        &warm,
        &Options {
            max_iters: 1,
            ..dual_opts(true)
        },
    );
    assert_eq!(
        (s.status, s.stop_reason),
        (Status::IterationLimit, StopReason::IterationCap)
    );
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualDevex));
    assert_eq!(s.reopt_budget_abort, None);
    assert!(!capped.steepest_latched());
}
