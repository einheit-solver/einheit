//! **The warm child's root restart** — on the persistent handle a steepest-edge child after the
//! dive's first is paused at the root solve's own pivot count; the root's optimal basis is then
//! entered under the same node bounds, and the child goes on from whichever point is closer to
//! feasible (the sum of primal infeasibilities): from the root's basis (a restart), or from where
//! it paused, resumed in place (`Options::reopt_root_restart`). The caller says what the root
//! took (`LpReopt::set_root_pivots`), and the handle keeps the first child's parent statement as
//! the root's basis.
//!
//! * **RRR-1** ([`a_child_further_from_feasible_than_the_root_restarts_from_its_basis`]): driven
//!   with a root count of one pivot, the second child drops the first child's fixings, so the
//!   root's basis starts feasible where the paused child does not. It is restarted, returns
//!   Optimal at the cold node optimum and reports the pivot it discarded; the first child is never
//!   armed.
//! * **RRR-2** ([`the_restart_is_inert_off_or_untold_or_unspent`]): the non-vacuity complement —
//!   the second child with the restart off, with the root count untold, and with a root count it
//!   never reaches takes the same pivots on each and reports no restart; and a `max_iters` the
//!   caller set below the root's count is the caller's cap, not the signal.
//! * **RRR-3** ([`a_child_closer_than_the_root_resumes_where_it_paused`]): the second child adds
//!   fixings to the first child's, so the root's basis starts further away. The child goes on
//!   from where it paused: no restart, one declined, and the same pivots and optimum as the child
//!   with the restart off — the pause costs no pivot.

use einheit::lp::simplex::{EdgeWeightMode, PresolveMode};
use einheit::lp::{
    Driver, LpReopt, Model, Options, Sense, Solution, Status, StopReason, WarmStart, solve,
};
use einheit::model::ModelBuilder;

/// The restart pinned either way: the gate reads both arms whatever the default is.
fn dual_opts(restart: bool) -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        reopt_root_restart: restart,
        ..Options::default()
    }
}

/// `min Σ x_i` over the cyclic cover `x_i + x_{i+1 mod m} ≥ 1`, `x ≥ 0`, odd `m`: the root
/// optimum is every `x_i = ½`; fixing several columns to 1 is a re-solve of at least as many
/// pivots (the columns are unboxed so no bound flip can stand in for a pivot).
fn cyclic_cover(m: usize) -> Model {
    let mut b = ModelBuilder::new().named("CYCLIC_COVER");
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

fn cold_with_bounds(lp: &Model, bounds: &[(usize, f64, f64)], opts: &Options) -> f64 {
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
const NODE_1: [(usize, f64, f64); 5] = [
    (0, 1.0, 1.0),
    (10, 1.0, 1.0),
    (20, 1.0, 1.0),
    (30, 1.0, 1.0),
    (40, 1.0, 1.0),
];
/// Node 1 and four more columns fixed to 1: each pushes a basic variable off its value, so the
/// second child needs several pivots from the first child's basis.
const NODE_2: [(usize, f64, f64); 9] = [
    (0, 1.0, 1.0),
    (10, 1.0, 1.0),
    (20, 1.0, 1.0),
    (30, 1.0, 1.0),
    (40, 1.0, 1.0),
    (5, 1.0, 1.0),
    (15, 1.0, 1.0),
    (25, 1.0, 1.0),
    (35, 1.0, 1.0),
];

/// Back at the root's own box: none of node 1's fixings. Node 1's vertex re-parks the five
/// columns node 1 held at 1 onto their lower bound and starts infeasible, while the root's basis is
/// the optimum of exactly this box and starts feasible.
const NODE_ROOT_BOX: [(usize, f64, f64); 0] = [];

/// The dive's first two children on one handle told `root_pivots` (or untold, `None`).
fn dive(
    lp: &Model,
    root: &Solution,
    root_pivots: Option<u64>,
    second_bounds: &[(usize, f64, f64)],
    opts: &Options,
) -> (Solution, Solution, LpReopt) {
    let mut handle = LpReopt::new();
    if let Some(p) = root_pivots {
        handle.set_root_pivots(p);
    }
    let first = handle.reoptimize(
        lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &NODE_1,
        },
        opts,
    );
    assert_eq!(first.status, Status::Optimal);
    let second = handle.reoptimize(
        lp,
        &WarmStart {
            basis: &first.var_status,
            bound_changes: second_bounds,
        },
        opts,
    );
    (first, second, handle)
}

/// **RRR-1.**
#[test]
fn a_child_further_from_feasible_than_the_root_restarts_from_its_basis() {
    let lp = cyclic_cover(M);
    let opts = dual_opts(true);
    let root = solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal);
    let node1_obj = cold_with_bounds(&lp, &NODE_1, &opts);
    let root_box_obj = cold_with_bounds(&lp, &NODE_ROOT_BOX, &opts);

    // a root of one pivot: any child that needs more than one has "spent the root".
    let (first, second, handle) = dive(&lp, &root, Some(1), &NODE_ROOT_BOX, &opts);
    assert!((first.objective - node1_obj).abs() < 1e-9);
    assert!(
        first.iters > 1,
        "the first child needs more than the root's count"
    );
    assert_eq!(
        first.reopt_root_restart, None,
        "the dive's first child starts from the root's basis and is never restarted"
    );
    assert_eq!(
        (second.status, second.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "the restart concludes the node"
    );
    assert!(
        (second.objective - root_box_obj).abs() < 1e-9,
        "restarted child {} vs cold node {root_box_obj}",
        second.objective
    );
    assert_eq!(
        second.reopt_root_restart,
        Some(1),
        "the second child spent the root's one pivot and was restarted"
    );
    assert_eq!(second.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
    assert_eq!(
        (handle.root_restarts(), handle.root_restarts_declined()),
        (1, 0)
    );
}

/// **RRR-3.**
#[test]
fn a_child_closer_than_the_root_resumes_where_it_paused() {
    let lp = cyclic_cover(M);
    let root = solve(&lp, &dual_opts(true));
    assert_eq!(root.status, Status::Optimal);
    let node2_obj = cold_with_bounds(&lp, &NODE_2, &dual_opts(true));

    let (_, off, _) = dive(&lp, &root, Some(1), &NODE_2, &dual_opts(false));
    let (_, on, handle) = dive(&lp, &root, Some(1), &NODE_2, &dual_opts(true));
    assert!(off.iters > 1, "the child must pass the root's one pivot");
    assert_eq!(on.status, Status::Optimal);
    assert!((on.objective - node2_obj).abs() < 1e-9);
    assert_eq!(on.reopt_root_restart, None, "the paused child is closer");
    assert_eq!(
        (handle.root_restarts(), handle.root_restarts_declined()),
        (0, 1),
        "the child reached the root's count and went on from where it paused"
    );
    assert_eq!(
        on.iters, off.iters,
        "resumed in place, the child takes the pivots it takes unpaused"
    );
}

/// **RRR-2.**
#[test]
fn the_restart_is_inert_off_or_untold_or_unspent() {
    let lp = cyclic_cover(M);
    let root = solve(&lp, &dual_opts(true));
    assert_eq!(root.status, Status::Optimal);
    let node2_obj = cold_with_bounds(&lp, &NODE_2, &dual_opts(true));

    // off: the shipped child, whatever the root took.
    let (_, off, h) = dive(&lp, &root, Some(1), &NODE_2, &dual_opts(false));
    assert_eq!(off.status, Status::Optimal);
    assert!((off.objective - node2_obj).abs() < 1e-9);
    assert_eq!(off.reopt_root_restart, None);
    assert_eq!(h.root_restarts(), 0);
    assert!(
        off.iters > 1,
        "the fixture must need more than one pivot, or RRR-1 proves nothing"
    );

    // on but untold, and on with a root the child never reaches: the shipped child's pivots.
    for told in [None, Some(10_000)] {
        let (_, s, h) = dive(&lp, &root, told, &NODE_2, &dual_opts(true));
        assert_eq!(s.status, Status::Optimal);
        assert_eq!(s.reopt_root_restart, None, "told {told:?}");
        assert_eq!(
            s.iters, off.iters,
            "told {told:?}: inert means pivot-identical"
        );
        assert_eq!((h.root_restarts(), h.root_restarts_declined()), (0, 0));
    }

    // a cap the caller set below the root's count is the caller's: no restart.
    let capped = Options {
        max_iters: 1,
        ..dual_opts(true)
    };
    let mut handle = LpReopt::new();
    handle.set_root_pivots(10);
    let first = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &NODE_1,
        },
        &dual_opts(true),
    );
    let s = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &first.var_status,
            bound_changes: &NODE_2,
        },
        &capped,
    );
    assert_eq!(s.status, Status::IterationLimit);
    assert_eq!(s.reopt_root_restart, None);
    assert_eq!(handle.root_restarts(), 0);
}
