//! **The warm child's τ-cost guard** — on the persistent handle a child priced on its parent's
//! inherited steepest-edge weights (`ReoptEdgeWeight::Inherit`) watches what its `τ = B⁻¹ρ`
//! solve costs; once the abandonment switch's affordability criterion has held on more than its
//! fraction of the pivots evaluated after the guard's settle, the child is aborted and the same
//! node is re-entered from the parent's basis on a fresh Devex framework, and the handle prices
//! every later child of the dive on Devex (`Options::reopt_tau_guard`).
//!
//! * **RTG-1** ([`a_dense_tau_child_is_re_entered_on_devex`]): the mechanism, on a dive whose
//!   every basis carries a dense column — the child returns Optimal at the cold node optimum,
//!   reports the abort and the pivots it discarded (at least the settle, fewer than the node
//!   needs), prices on Devex, and the handle is latched: the next child runs Devex with no abort.
//! * **RTG-2** ([`the_guard_is_inert_off_or_on_a_sparse_tau_dive`]): the non-vacuity
//!   complement — the same dense-τ node with the guard off concludes on steepest-edge with no
//!   abort and no latch, so RTG-1's abort is the guard's and not the node's; and a dive whose τ
//!   is sparse (the cyclic cover) runs every child on steepest-edge under the guard without a
//!   trip.
//! * **RTG-3** ([`the_guard_never_arms_on_a_devex_child`]): under the ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework) arm
//!   (`ReoptEdgeWeight::Devex`) the dense-τ node runs Devex and reports no τ abort — the guard
//!   is a property of the inheriting child alone.
//! * **RTG-4** ([`an_inheriting_child_on_a_restored_basis_starts_on_exact_weights`]): the
//!   dive's first child on a fresh handle restores the parent's basis; its steepest-edge weights
//!   are re-established exactly for it (one recompute), not left at unit — what "inherit" means
//!   on a handle that never saw the parent's solve.

use einheit::lp::simplex::{EdgeWeightMode, PresolveMode, ReoptEdgeWeight};
use einheit::lp::{Driver, LpReopt, Model, Options, Sense, Status, StopReason, WarmStart, solve};
use einheit::model::ModelBuilder;

/// The inheriting child under the guard, at an explicit settle so the test pins the mechanism
/// rather than the shipped constant.
fn inherit_opts(guard: bool, settle: u64) -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        reopt_edge_weight: ReoptEdgeWeight::Inherit,
        reopt_tau_guard: guard,
        reopt_tau_guard_min_pivots: settle,
        ..Options::default()
    }
}

/// A model whose every optimal basis carries one dense column, so a steepest-edge child's
/// `τ = B⁻¹ρ` is dense on every pivot while the pivotal row `ρ` and the entering column stay
/// sparse — the shape the guard's ratio term is made of.
///
/// `min x₀ + 2·Σ xᵢ` with `x₀ = 3/2` pinned by an equality row and `x₀ + xᵢ ≥ bᵢ`,
/// `bᵢ = 1 + i/m`, on every other row. `x₀` is basic in every basis (its value is strictly
/// inside its bounds), and its column touches every row, so `B⁻¹` has one dense column; the rows
/// of `B⁻¹` have two nonzeros. At the root `xᵢ = bᵢ − 3/2` is basic on the rows with `bᵢ > 3/2`
/// and the slack is basic elsewhere.
fn dense_column_cover(m: usize) -> Model {
    let mut b = ModelBuilder::new().named("DENSE_COLUMN_COVER");
    b.sense(Sense::Minimize);
    let x0 = b.add_var("x0", 1.0, 0.0, f64::INFINITY);
    let xs: Vec<_> = (1..=m)
        .map(|i| b.add_var(format!("x{i}"), 2.0, 0.0, f64::INFINITY))
        .collect();
    b.add_constraint("pin", &[(x0, 1.0)], 1.5, 1.5);
    for (i, &xi) in xs.iter().enumerate() {
        let bi = 1.0 + (i + 1) as f64 / m as f64;
        b.add_constraint(
            format!("c{}", i + 1),
            &[(x0, 1.0), (xi, 1.0)],
            bi,
            f64::INFINITY,
        );
    }
    b.build().expect("valid")
}

/// A child of [`dense_column_cover`]: raise the lower bound of `count` basic `xᵢ` above their
/// value, from `first` on. Each such column is pushed below its new bound and leaves the basis
/// for it, its row's slack entering — one pivot per column, `x₀` basic throughout.
fn raise_lower_bounds(first: usize, count: usize) -> Vec<(usize, f64, f64)> {
    // column index of `xᵢ` is `i` (x₀ is column 0); the basic ones are `i > m/2`.
    (first..first + count)
        .map(|i| (i, 0.6, f64::INFINITY))
        .collect()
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

const M: usize = 200;
const SETTLE: u64 = 4;

/// **RTG-1.**
#[test]
fn a_dense_tau_child_is_re_entered_on_devex() {
    let lp = dense_column_cover(M);
    let opts = inherit_opts(true, SETTLE);
    let root = solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal);
    let node1 = raise_lower_bounds(M / 2 + 1, 50);
    let mut node2 = node1.clone();
    node2.extend(raise_lower_bounds(M / 2 + 51, 50));
    let node1_obj = cold_with_bounds(&lp, &node1, &opts);
    let node2_obj = cold_with_bounds(&lp, &node2, &opts);

    let mut handle = LpReopt::new();
    let child = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &node1,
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
    let wasted = child
        .reopt_tau_abort
        .expect("the steepest-edge child measured its τ solve dense and was aborted");
    assert!(
        wasted >= SETTLE,
        "the guard waits for its settle before it reads the fraction: discarded {wasted}"
    );
    assert!(
        wasted < 50,
        "the guard trips well before the node concludes: discarded {wasted} of a 50-pivot node"
    );
    assert_eq!(
        child.reopt_pricer,
        Some(EdgeWeightMode::DualDevex),
        "the re-entry prices on Devex"
    );
    assert_eq!(child.reopt_budget_abort, None);
    assert!(handle.devex_latched());
    assert!(!handle.steepest_latched());
    assert_eq!(handle.tau_guard_aborts(), 1);

    // latched: the next child runs Devex from the handle's own basis, no guard, no abort.
    let next = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &child.var_status,
            bound_changes: &node2,
        },
        &opts,
    );
    assert_eq!(next.status, Status::Optimal);
    assert!((next.objective - node2_obj).abs() < 1e-9);
    assert_eq!(next.reopt_pricer, Some(EdgeWeightMode::DualDevex));
    assert_eq!(next.reopt_tau_abort, None);
    assert_eq!(handle.tau_guard_aborts(), 1);

    // `clear` drops the latch with the parts.
    handle.clear();
    assert!(!handle.devex_latched());
}

/// **RTG-2.**
#[test]
fn the_guard_is_inert_off_or_on_a_sparse_tau_dive() {
    let lp = dense_column_cover(M);
    let off = inherit_opts(false, SETTLE);
    let root = solve(&lp, &off);
    assert_eq!(root.status, Status::Optimal);
    let node1 = raise_lower_bounds(M / 2 + 1, 50);
    let node1_obj = cold_with_bounds(&lp, &node1, &off);
    let warm = WarmStart {
        basis: &root.var_status,
        bound_changes: &node1,
    };

    // off: the same node concludes on the inherited steepest-edge weights — the complement that
    // makes RTG-1's abort the guard's rather than the node's.
    let mut handle = LpReopt::new();
    let s = handle.reoptimize(&lp, &warm, &off);
    assert_eq!(
        (s.status, s.stop_reason),
        (Status::Optimal, StopReason::Concluded)
    );
    assert!((s.objective - node1_obj).abs() < 1e-9);
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
    assert_eq!(s.reopt_tau_abort, None);
    assert!(
        s.iters >= 50,
        "the fixture must need a pivot per raised column ({}), or RTG-1 proves nothing",
        s.iters
    );
    assert!(!handle.devex_latched());

    // a sparse-τ dive under the guard at the shortest settle there is — the fraction is read
    // after every pivot — and still every child runs steepest-edge to the end, never a trip.
    let cover = cyclic_cover(51);
    let on = inherit_opts(true, 1);
    let root = solve(&cover, &on);
    assert_eq!(root.status, Status::Optimal);
    let fix: Vec<(usize, f64, f64)> = [0usize, 10, 20, 30, 40]
        .iter()
        .map(|&j| (j, 1.0, 1.0))
        .collect();
    let fix_obj = cold_with_bounds(&cover, &fix, &on);
    let mut handle = LpReopt::new();
    let s = handle.reoptimize(
        &cover,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &fix,
        },
        &on,
    );
    assert_eq!(
        (s.status, s.stop_reason),
        (Status::Optimal, StopReason::Concluded)
    );
    assert!((s.objective - fix_obj).abs() < 1e-9);
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
    assert_eq!(s.reopt_tau_abort, None);
    assert!(
        s.iters > 1,
        "the sparse dive must take more than one pivot ({}) for the no-trip to mean anything",
        s.iters
    );
    assert!(!handle.devex_latched());
    assert_eq!(handle.tau_guard_aborts(), 0);
}

/// **RTG-3.**
#[test]
fn the_guard_never_arms_on_a_devex_child() {
    let lp = dense_column_cover(M);
    let opts = Options {
        reopt_edge_weight: ReoptEdgeWeight::Devex,
        ..inherit_opts(true, SETTLE)
    };
    let root = solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal);
    let node1 = raise_lower_bounds(M / 2 + 1, 50);
    let node1_obj = cold_with_bounds(&lp, &node1, &opts);
    let mut handle = LpReopt::new();
    let s = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &node1,
        },
        &opts,
    );
    assert_eq!(
        (s.status, s.stop_reason),
        (Status::Optimal, StopReason::Concluded)
    );
    assert!((s.objective - node1_obj).abs() < 1e-9);
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualDevex));
    assert_eq!(s.reopt_tau_abort, None);
    assert!(!handle.devex_latched());
}

/// **RTG-4.**
#[test]
fn an_inheriting_child_on_a_restored_basis_starts_on_exact_weights() {
    let lp = dense_column_cover(M);
    let opts = inherit_opts(false, SETTLE);
    let root = solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal);
    let node1 = raise_lower_bounds(M / 2 + 1, 50);
    let mut handle = LpReopt::new();
    let s = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &node1,
        },
        &opts,
    );
    assert_eq!(s.status, Status::Optimal);
    assert_eq!(s.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
    // the restore's own exact recompute: one, before any pivot, on a fresh handle.
    assert!(
        s.dse_recomputes >= 1,
        "a restored inheriting child re-establishes its weights exactly (dse_recomputes = {})",
        s.dse_recomputes
    );
    // and on the handle's own basis the next child keeps its weights: no restore, no recompute
    // charged to the entry.
    let mut node2 = node1.clone();
    node2.extend(raise_lower_bounds(M / 2 + 51, 50));
    let n = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &s.var_status,
            bound_changes: &node2,
        },
        &opts,
    );
    assert_eq!(n.status, Status::Optimal);
    assert_eq!(n.refactorizes, 0, "the handle's own basis needs no restore");
}

/// `min Σ x_i` over the cyclic cover `x_i + x_{i+1 mod m} ≥ 1`, `x ≥ 0`, odd `m` — the
/// pivot-budget gate's fixture, whose bases are sparse throughout.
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
