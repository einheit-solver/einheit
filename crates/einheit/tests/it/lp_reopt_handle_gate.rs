//! **The persistent-handle gate** — `LpReopt` must be the stateless `reoptimize` minus exactly
//! the per-call rebuild and the cold factorize: (1) the **same optimum** as the stateless entry
//! and as a cold solve of the identical node bounds, on every node of a plunge; (2) a child
//! warm-started from the basis the handle already holds reports **`refactorizes == 0`** — the
//! parent's LU and edge weights carried over — where the stateless entry reports at least one;
//! (3) a node's bounds **never leak** into the next call; (4) a basis statement the handle does
//! not hold restores and refactorizes like the stateless entry; (5) a different model is a panic,
//! never a silent restart.

use einheit::lp::simplex::{EdgeWeightMode, PresolveMode, ReoptEdgeWeight};
use einheit::lp::{
    BasisStatus, Driver, LpReopt, Model, Options, Sense, Solution, Status, WarmStart, reoptimize,
    solve,
};
use einheit::model::ModelBuilder;

fn dual_opts() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

/// max 5x + 4y  s.t.  6x + 4y <= 24,  x + 2y <= 6,  x, y in [0, 10] — LP optimum (3, 1.5), 21.
fn branching_lp() -> Model {
    let mut b = ModelBuilder::new().named("REOPT_HANDLE_GATE");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    b.build().expect("branching model is valid")
}

fn cold_with_bounds(lp: &Model, bounds: &[(usize, f64, f64)], opts: &Options) -> Solution {
    let mut node = lp.clone();
    for &(j, lo, hi) in bounds {
        node.col_lower[j] = lo;
        node.col_upper[j] = hi;
    }
    solve(&node, opts)
}

fn same_point(a: &Solution, b: &Solution) {
    assert_eq!(a.status, Status::Optimal);
    assert_eq!(b.status, Status::Optimal);
    assert!(
        (a.objective - b.objective).abs() < 1e-9,
        "objective {} vs {}",
        a.objective,
        b.objective
    );
    for (i, (p, q)) in a.x.iter().zip(&b.x).enumerate() {
        assert!((p - q).abs() < 1e-9, "x[{i}] {p} vs {q}");
    }
}

#[test]
fn a_plunge_on_the_handle_matches_the_stateless_entry_and_skips_the_factorize() {
    let lp = branching_lp();
    let opts = dual_opts();
    let root = solve(&lp, &opts);
    let mut handle = LpReopt::new();
    assert!(!handle.is_warm());

    // Node 1: y <= 1. The first call builds the solver: same answer as stateless, one factorize.
    let b1 = [(1usize, 0.0, 1.0)];
    let w1 = WarmStart {
        basis: &root.var_status,
        bound_changes: &b1,
    };
    let h1 = handle.reoptimize(&lp, &w1, &opts);
    let s1 = reoptimize(&lp, &w1, &opts);
    same_point(&h1, &s1);
    same_point(&h1, &cold_with_bounds(&lp, &b1, &opts));
    assert!(handle.is_warm());
    assert!(
        h1.refactorizes >= 1,
        "the first call on an empty handle factorizes"
    );

    // Node 2: y <= 1 and x <= 3, warm from node 1's basis — the basis the handle holds. The
    // stateless entry restores and factorizes it again; the handle continues on its own LU.
    let b2 = [(1usize, 0.0, 1.0), (0usize, 0.0, 3.0)];
    let w2 = WarmStart {
        basis: &h1.var_status,
        bound_changes: &b2,
    };
    let h2 = handle.reoptimize(&lp, &w2, &opts);
    let s2 = reoptimize(&lp, &w2, &opts);
    same_point(&h2, &s2);
    same_point(&h2, &cold_with_bounds(&lp, &b2, &opts));
    assert!((h2.objective - 19.0).abs() < 1e-9);
    assert_eq!(
        h2.refactorizes, 0,
        "the handle's own basis needs no factorize"
    );
    assert!(
        s2.refactorizes >= 1,
        "the stateless entry factorizes every call"
    );
    assert_eq!(h2.phases.phase1.iters, 0);
    assert_eq!(h2.phases.primal2.iters, 0);
}

/// A statement that differs from the held one only in the side label of a fixed nonbasic is the
/// handle's own basis: the variable sits at the same value on either side, and dual phase 1
/// relabels it to its reduced cost's sign without moving it, so two LP paths can hand over such
/// statements at one vertex. Both a column the model fixes (`z ∈ [2, 2]`) and one the node's
/// bounds fix (`y ∈ [0, 0]`, basic at the root and driven out by the node) count; the call keeps the fast path and the same optimum.
#[test]
fn a_fixed_nonbasics_side_label_does_not_miss_the_fast_path() {
    let mut b = ModelBuilder::new().named("REOPT_HANDLE_FIXED_LABEL");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    let z = b.add_var("z", 1.0, 2.0, 2.0);
    b.add_constraint(
        "c1",
        &[(x, 6.0), (y, 4.0), (z, 1.0)],
        f64::NEG_INFINITY,
        26.0,
    );
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    let lp = b.build().expect("model is valid");
    let opts = dual_opts();
    let root = solve(&lp, &opts);
    let mut handle = LpReopt::new();
    let flip = |st: &[BasisStatus], k: usize| {
        let mut st = st.to_vec();
        st[k] = match st[k] {
            BasisStatus::NonbasicLower => BasisStatus::NonbasicUpper,
            BasisStatus::NonbasicUpper => BasisStatus::NonbasicLower,
            other => panic!("column {k} is {other:?}, not a nonbasic on a side"),
        };
        st
    };

    // The model's fixed column: the root's statement with z's label flipped.
    let h1 = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &[],
        },
        &opts,
    );
    same_point(&h1, &root);
    let relabelled = flip(&h1.var_status, 2);
    let h2 = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &relabelled,
            bound_changes: &[],
        },
        &opts,
    );
    same_point(&h2, &root);
    assert_eq!(
        h2.refactorizes, 0,
        "z's side label alone is not another basis"
    );

    // A column the node's bounds fix: y ∈ [0, 0] drives y out of the basis; its label flipped.
    let fix_y = [(1usize, 0.0, 0.0)];
    let h3 = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &h2.var_status,
            bound_changes: &fix_y,
        },
        &opts,
    );
    same_point(&h3, &cold_with_bounds(&lp, &fix_y, &opts));
    let relabelled = flip(&h3.var_status, 1);
    let h4 = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &relabelled,
            bound_changes: &fix_y,
        },
        &opts,
    );
    same_point(&h4, &h3);
    assert_eq!(
        h4.refactorizes, 0,
        "y's side label alone is not another basis"
    );
}

#[test]
fn a_nodes_bounds_never_leak_into_the_next_call() {
    let lp = branching_lp();
    let opts = dual_opts();
    let root = solve(&lp, &opts);
    let mut handle = LpReopt::new();
    let b = [(1usize, 0.0, 1.0), (0usize, 0.0, 3.0)];
    let tight = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &b,
        },
        &opts,
    );
    assert!((tight.objective - 19.0).abs() < 1e-9);
    // Back to the root's bounds, from the tight node's basis: the overrides of the previous call
    // must be gone, or this reads 19 instead of 21.
    let back = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &tight.var_status,
            bound_changes: &[],
        },
        &opts,
    );
    same_point(&back, &root);
    assert!((back.objective - 21.0).abs() < 1e-9);
}

#[test]
fn a_basis_the_handle_does_not_hold_restores_and_refactorizes() {
    let lp = branching_lp();
    let opts = dual_opts();
    let root = solve(&lp, &opts);
    let mut handle = LpReopt::new();
    let b1 = [(1usize, 0.0, 1.0)];
    let h1 = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &b1,
        },
        &opts,
    );
    assert_eq!(h1.status, Status::Optimal);
    // The all-logical statement — not what the handle left on — under the same node bounds.
    let n = lp.num_cols();
    let m = lp.num_rows();
    let alien: Vec<BasisStatus> = (0..n + m)
        .map(|k| {
            if k < n {
                BasisStatus::NonbasicLower
            } else {
                BasisStatus::Basic
            }
        })
        .collect();
    let h2 = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &alien,
            bound_changes: &b1,
        },
        &opts,
    );
    same_point(&h2, &cold_with_bounds(&lp, &b1, &opts));
    assert!(h2.refactorizes >= 1, "a restored basis is factorized");
    // And the handle is warm on THAT basis now: a child from h2's statement is the fast path.
    let b2 = [(1usize, 0.0, 1.0), (0usize, 0.0, 3.0)];
    let h3 = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &h2.var_status,
            bound_changes: &b2,
        },
        &opts,
    );
    same_point(&h3, &cold_with_bounds(&lp, &b2, &opts));
    assert_eq!(h3.refactorizes, 0);
}

#[test]
#[should_panic(expected = "use one handle per model")]
fn a_different_model_is_refused_not_silently_restarted() {
    let lp = branching_lp();
    let opts = dual_opts();
    let root = solve(&lp, &opts);
    let mut handle = LpReopt::new();
    let _ = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &[],
        },
        &opts,
    );
    let mut b = ModelBuilder::new().named("OTHER");
    let x = b.add_var("x", 1.0, 0.0, 1.0);
    b.add_constraint("c", &[(x, 1.0)], f64::NEG_INFINITY, 1.0);
    let other = b.build().expect("valid");
    let alien = vec![BasisStatus::NonbasicLower, BasisStatus::Basic];
    let _ = handle.reoptimize(
        &other,
        &WarmStart {
            basis: &alien,
            bound_changes: &[],
        },
        &opts,
    );
}

#[test]
fn a_warm_child_runs_the_pricer_the_option_names_and_says_so() {
    let lp = branching_lp();
    let root = solve(&lp, &dual_opts());
    let b1 = [(1usize, 0.0, 1.0)];
    let warm = WarmStart {
        basis: &root.var_status,
        bound_changes: &b1,
    };
    let reference = cold_with_bounds(&lp, &b1, &dual_opts());
    // The default is the field's rule (ADR 0093 (a warm child inherits its parent's steepest-edge weights)): the parent's steepest-edge weights on every
    // child, re-established exactly on a restored entry.
    let mut handle = LpReopt::new();
    let default = handle.reoptimize(&lp, &warm, &dual_opts());
    same_point(&default, &reference);
    assert_eq!(default.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
    // Inherit, named explicitly: the same child, and it says so.
    let opts = Options {
        reopt_edge_weight: ReoptEdgeWeight::Inherit,
        ..dual_opts()
    };
    let mut handle = LpReopt::new();
    let inherit = handle.reoptimize(&lp, &warm, &opts);
    same_point(&inherit, &reference);
    assert_eq!(inherit.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
    assert_eq!(
        root.reopt_pricer, None,
        "a cold solve names no child pricer"
    );
    // Devex on every child (the off-switch, ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s arm): a fresh framework from pivot 0,
    // the same optimum.
    let opts = Options {
        reopt_edge_weight: ReoptEdgeWeight::Devex,
        ..dual_opts()
    };
    let mut handle = LpReopt::new();
    let devex = handle.reoptimize(&lp, &warm, &opts);
    same_point(&devex, &reference);
    assert_eq!(devex.reopt_pricer, Some(EdgeWeightMode::DualDevex));
    // Auto on a two-row model: under the row floor the regime can never read dense, so the
    // child keeps steepest-edge whatever the parent's τ density was.
    let opts = Options {
        reopt_edge_weight: ReoptEdgeWeight::Auto,
        ..dual_opts()
    };
    let mut handle = LpReopt::new();
    let auto = handle.reoptimize(&lp, &warm, &opts);
    same_point(&auto, &reference);
    assert_eq!(auto.reopt_pricer, Some(EdgeWeightMode::DualSteepestEdge));
}
