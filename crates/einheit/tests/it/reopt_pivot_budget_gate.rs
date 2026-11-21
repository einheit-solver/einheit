//! **The warm child's pivot budget** — on the persistent handle a Devex child (ADR 0081: a warm child re-solved on the handle prices on a fresh Devex framework; a warm
//! child re-solved on the handle prices on Devex) gets a pivot budget equal to the root solve's
//! own pivot count; a child that spends it without concluding is aborted and re-entered on the
//! same node from the parent's basis on exact steepest-edge weights, and the handle prices every
//! later child on steepest-edge for the rest of the dive. The bar is
//! `Options::reopt_pivot_budget_ratio` × the root's pivots, and the caller says what the root
//! took (`LpReopt::set_root_pivots`).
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
//! * **RPB-3** ([`the_ratio_scales_the_budget`]): the budget is `ceil(ratio × root_pivots)`, read
//!   off the abort's own report of the pivots it discarded — `1.0` is the whole root (ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge)'s
//!   shipped bar), a fraction is that fraction rounded up, and a ratio small enough to put the
//!   budget under the child's Devex path aborts a child that the whole root lets conclude.

use einheit::lp::simplex::{EdgeWeightMode, PresolveMode, ReoptEdgeWeight};
use einheit::lp::{Driver, LpReopt, Model, Options, Sense, Status, StopReason, WarmStart, solve};
use einheit::model::ModelBuilder;

fn dual_opts(budget: bool) -> Options {
    ratio_opts(budget, 1.0)
}

/// The same options at an explicit budget ratio — `1.0` is ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge)'s shipped bar, pinned here
/// rather than read off the default so these tests keep testing the bar when the forge re-fits it.
fn ratio_opts(budget: bool, ratio: f64) -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        reopt_edge_weight: ReoptEdgeWeight::Devex,
        reopt_pivot_budget: budget,
        reopt_pivot_budget_ratio: ratio,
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

/// Seventeen columns fixed to 1, every third around the cycle: each is a basic variable pushed
/// off its value, so the child's Devex path is long enough for a ten-pivot budget to sit strictly
/// inside it — which is what makes the ratios below distinguishable at all.
const NODE_LONG: [(usize, f64, f64); 17] = {
    let mut n = [(0usize, 1.0, 1.0); 17];
    let mut i = 0;
    while i < 17 {
        n[i] = (i * 3, 1.0, 1.0);
        i += 1;
    }
    n
};

/// **RPB-3.**
#[test]
fn the_ratio_scales_the_budget() {
    let lp = cyclic_cover(M);
    let root = solve(&lp, &dual_opts(true));
    assert_eq!(root.status, Status::Optimal);
    let node_obj = cold_with_bounds(&lp, &NODE_LONG, &dual_opts(true));
    let warm = WarmStart {
        basis: &root.var_status,
        bound_changes: &NODE_LONG,
    };

    // what the child costs on Devex with no budget in the way — the length every bar below is
    // placed against, measured rather than assumed.
    let mut free = LpReopt::new();
    let devex = free.reoptimize(&lp, &warm, &dual_opts(false));
    assert_eq!(devex.status, Status::Optimal);
    let devex_iters = devex.iters;
    assert!(
        devex_iters > 10,
        "the fixture must need more than the largest bar under test, took {devex_iters}"
    );

    // A root of ten pivots. The budget is `ceil(ratio × 10)` and the abort reports exactly the
    // pivots it discarded, so the arithmetic is observable — including the rounding UP that keeps
    // a small ratio from silently becoming a smaller budget than asked for.
    for (ratio, want) in [(1.0, 10u64), (0.5, 5), (0.44, 5), (0.1, 1)] {
        let opts = ratio_opts(true, ratio);
        let mut handle = LpReopt::new();
        handle.set_root_pivots(10);
        let child = handle.reoptimize(&lp, &warm, &opts);
        assert_eq!(
            child.reopt_budget_abort,
            Some(want),
            "ratio {ratio} of a ten-pivot root is a budget of {want}"
        );
        assert_eq!(child.status, Status::Optimal, "the re-entry concludes");
        assert!(
            (child.objective - node_obj).abs() < 1e-9,
            "ratio {ratio}: re-entered child {} vs cold node {node_obj}",
            child.objective
        );
        assert_eq!(child.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
        assert!(handle.steepest_latched());
    }

    // The bar that separates the ratio from the whole root: a root the child concludes inside at
    // 1.0 — no abort, ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge)'s shipped behaviour — aborts once the ratio puts the budget under
    // the child's own Devex path. Without this the knob could be inert and RPB-3 would still pass.
    let roomy_root = devex_iters + 1;
    let mut whole = LpReopt::new();
    whole.set_root_pivots(roomy_root);
    let s = whole.reoptimize(&lp, &warm, &ratio_opts(true, 1.0));
    assert_eq!(
        s.reopt_budget_abort, None,
        "the whole root covers the child"
    );
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualDevex));
    assert!(!whole.steepest_latched());

    let mut cut = LpReopt::new();
    cut.set_root_pivots(roomy_root);
    let s = cut.reoptimize(&lp, &warm, &ratio_opts(true, 0.5));
    assert_eq!(
        s.reopt_budget_abort,
        Some(roomy_root.div_ceil(2)),
        "half that root does not, and the child is aborted on it"
    );
    assert_eq!(s.status, Status::Optimal);
    assert!((s.objective - node_obj).abs() < 1e-9);
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
}
