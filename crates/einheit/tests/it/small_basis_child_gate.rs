//! **The small-basis child gate** (`Options::reopt_dual_form`): a warm child re-solved on the
//! model's LP dual reaches the shipped child's optimum on every node of a dive, and says so.
//!
//! Three things a lever that changes the answer path but must not change the answer owes:
//!
//! - **same optimum** — objective and point on every node, against the shipped child on the same
//!   handle protocol and against a cold solve of the node's model;
//! - **non-vacuity** — every node reads `Solution::reopt_form == Some(Dual)`, so the arm that
//!   passed is the arm that ran, and the carried statement seats exactly `m` primal basics so the
//!   next node warm-starts from it;
//! - **the fallback is observable** — a node whose bound change the dual form has no column for
//!   (a bound that turns finite) reads `Some(Primal)` and still reaches the optimum.

use einheit::lp::simplex::{PresolveMode, ReoptDualForm};
use einheit::lp::solution::ReoptForm;
use einheit::lp::{
    BasisStatus, Driver, LpReopt, Model, Options, Sense, Solution, Status, WarmStart, solve,
};
use einheit::model::ModelBuilder;

fn dual_opts() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

fn small_basis_opts() -> Options {
    Options {
        reopt_dual_form: ReoptDualForm::On,
        ..dual_opts()
    }
}

/// max 5x + 4y  s.t.  6x + 4y ≤ 24,  x + 2y ≤ 6,  0 ≤ x, y ≤ 10 — root x = 3, y = 1.5.
fn branching_lp() -> Model {
    let mut b = ModelBuilder::new().named("SMALL_BASIS_GATE");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    b.build().expect("branching model is valid")
}

/// A taller model with an equality row, a fixed column and a ranged row, so every dual column
/// kind (`y`, `y±`, `z±`, `s`) is on the map: min x + 2y + 3z + w  s.t.
/// x + y + z + w = 4 (equality), x − y ≥ −1, y + z ≤ 3, 0.5 ≤ x + w ≤ 5 (ranged),
/// 0 ≤ x ≤ 3, 0 ≤ y ≤ 3, 0 ≤ z ≤ 3, w = 1 (fixed).
fn kinds_lp() -> Model {
    let mut b = ModelBuilder::new().named("SMALL_BASIS_KINDS");
    b.sense(Sense::Minimize);
    let x = b.add_var("x", 1.0, 0.0, 3.0);
    let y = b.add_var("y", 2.0, 0.0, 3.0);
    let z = b.add_var("z", 3.0, 0.0, 3.0);
    let w = b.add_var("w", 1.0, 1.0, 1.0);
    b.add_constraint("eq", &[(x, 1.0), (y, 1.0), (z, 1.0), (w, 1.0)], 4.0, 4.0);
    b.add_constraint("ge", &[(x, 1.0), (y, -1.0)], -1.0, f64::INFINITY);
    b.add_constraint("le", &[(y, 1.0), (z, 1.0)], f64::NEG_INFINITY, 3.0);
    b.add_constraint("rg", &[(x, 1.0), (w, 1.0)], 0.5, 5.0);
    b.build().expect("kinds model is valid")
}

fn cold_with_bounds(lp: &Model, bounds: &[(usize, f64, f64)], opts: &Options) -> Solution {
    let mut node = lp.clone();
    for &(j, lo, hi) in bounds {
        node.col_lower[j] = lo;
        node.col_upper[j] = hi;
    }
    solve(&node, opts)
}

fn same_point(a: &Solution, b: &Solution, what: &str) {
    assert_eq!(a.status, Status::Optimal, "{what}: a not optimal");
    assert_eq!(b.status, Status::Optimal, "{what}: b not optimal");
    assert!(
        (a.objective - b.objective).abs() < 1e-7,
        "{what}: objective {} vs {}",
        a.objective,
        b.objective
    );
    assert_eq!(a.x.len(), b.x.len(), "{what}: point lengths");
    for (i, (p, q)) in a.x.iter().zip(&b.x).enumerate() {
        assert!((p - q).abs() < 1e-7, "{what}: x[{i}] {p} vs {q}");
    }
}

/// Walk `nodes` (each the node's absolute bound changes) on a handle under `opts`, returning the
/// per-node solutions.
fn walk(lp: &Model, nodes: &[Vec<(usize, f64, f64)>], opts: &Options) -> Vec<Solution> {
    let root = solve(lp, &dual_opts());
    assert_eq!(root.status, Status::Optimal);
    let mut handle = LpReopt::new();
    let mut parent = root.var_status.clone();
    let mut out = Vec::new();
    for bounds in nodes {
        let warm = WarmStart {
            basis: &parent,
            bound_changes: bounds,
        };
        let sol = handle.reoptimize(lp, &warm, opts);
        parent = sol.var_status.clone();
        out.push(sol);
    }
    out
}

#[test]
fn every_child_on_the_dual_form_reaches_the_shipped_optimum_and_says_so() {
    let lp = branching_lp();
    // a dive: x ≥ 3 (root x = 3), then y ≤ 1, then x ≤ 3 → x fixed at 3, then y ≥ 1.
    let nodes = vec![
        vec![(0usize, 3.0, 10.0)],
        vec![(0, 3.0, 10.0), (1, 0.0, 1.0)],
        vec![(0, 3.0, 3.0), (1, 0.0, 1.0)],
        vec![(0, 3.0, 3.0), (1, 1.0, 1.0)],
    ];
    let shipped = walk(&lp, &nodes, &dual_opts());
    let small = walk(&lp, &nodes, &small_basis_opts());
    let m = lp.num_rows();
    for (k, ((s, d), bounds)) in shipped.iter().zip(&small).zip(&nodes).enumerate() {
        same_point(s, d, &format!("node {k} vs shipped"));
        same_point(
            &cold_with_bounds(&lp, bounds, &dual_opts()),
            d,
            &format!("node {k} vs cold"),
        );
        assert_eq!(
            s.reopt_form,
            Some(ReoptForm::Primal),
            "the shipped child says which form it ran"
        );
        assert_eq!(
            d.reopt_form,
            Some(ReoptForm::Dual),
            "node {k}: the dual-form child ran, not the fallback"
        );
        assert!(d.dualized, "node {k}: the counts are the dual form's");
        let basics = d
            .var_status
            .iter()
            .filter(|&&st| st == BasisStatus::Basic)
            .count();
        assert_eq!(
            basics, m,
            "node {k}: the carried statement seats m primal basics"
        );
        assert_eq!(d.basic_vars.len(), m);
    }
}

#[test]
fn every_dual_column_kind_carries_a_basis_across_a_dive() {
    let lp = kinds_lp();
    // branch on x and z, then tighten y.
    let nodes = vec![
        vec![(0usize, 1.0, 3.0)],
        vec![(0, 1.0, 3.0), (2, 0.0, 1.0)],
        vec![(0, 1.0, 3.0), (2, 0.0, 1.0), (1, 2.0, 3.0)],
        vec![(0, 2.0, 2.0), (2, 0.0, 1.0), (1, 2.0, 3.0)],
    ];
    let small = walk(&lp, &nodes, &small_basis_opts());
    for (k, (d, bounds)) in small.iter().zip(&nodes).enumerate() {
        let cold = cold_with_bounds(&lp, bounds, &dual_opts());
        if cold.status == Status::Optimal {
            same_point(&cold, d, &format!("kinds node {k}"));
            assert_eq!(d.reopt_form, Some(ReoptForm::Dual), "kinds node {k}");
        } else {
            assert_eq!(d.status, cold.status, "kinds node {k}: status agrees");
        }
    }
}

#[test]
fn a_bound_the_dual_form_has_no_column_for_falls_back_observably() {
    // y has no upper bound at the root, so a child that gives it one has no `z⁻_y` to price it.
    let mut lp = branching_lp();
    lp.col_upper[1] = f64::INFINITY;
    let nodes = vec![
        vec![(0usize, 3.0, 10.0)],           // carried on the dual form
        vec![(0, 3.0, 10.0), (1, 0.0, 1.0)], // y's upper bound turns finite: the shipped child
        // y's bound is infinite again, but the parent statement the shipped child hands on seats
        // y at the upper bound it had, which the form still has no column for: the shipped child
        // again — the dive returns to the dual form only once every seat is one the form prices.
        vec![(0, 3.0, 10.0)],
    ];
    let small = walk(&lp, &nodes, &small_basis_opts());
    let forms: Vec<_> = small.iter().map(|s| s.reopt_form).collect();
    assert_eq!(
        forms,
        vec![
            Some(ReoptForm::Dual),
            Some(ReoptForm::Primal),
            Some(ReoptForm::Primal)
        ]
    );
    for (k, (d, bounds)) in small.iter().zip(&nodes).enumerate() {
        same_point(
            &cold_with_bounds(&lp, bounds, &dual_opts()),
            d,
            &format!("fallback node {k}"),
        );
    }
}

/// The child's anti-degeneracy pieces — the long step over the `z±` pairs, the inherited Devex
/// frame, the right-hand-side perturbation — are on by default inside the child and must not
/// move the optimum: every node of the branching dive reaches the cold solve's point with them
/// on and with each of them off, and the perturbation reports the rows it touched on a child
/// whose parent statement seats a `z` (the branching column at its new bound).
#[test]
fn the_anti_degeneracy_pieces_keep_the_optimum_and_the_perturbation_fires() {
    let lp = branching_lp();
    let nodes = vec![
        vec![(0usize, 3.0, 10.0)],
        vec![(0, 3.0, 10.0), (1, 0.0, 1.0)],
        vec![(0, 3.0, 3.0), (1, 0.0, 1.0)],
        vec![(0, 3.0, 3.0), (1, 1.0, 1.0)],
    ];
    let arms = [
        ("all on", small_basis_opts()),
        (
            "long step off",
            Options {
                reopt_dual_long_step: false,
                ..small_basis_opts()
            },
        ),
        (
            "inherited frame off",
            Options {
                reopt_dual_inherit_weights: false,
                ..small_basis_opts()
            },
        ),
        (
            "perturbation off",
            Options {
                reopt_dual_perturb: false,
                ..small_basis_opts()
            },
        ),
        (
            "steepest-edge mirror, root seed",
            Options {
                reopt_dual_steepest_edge: true,
                ..small_basis_opts()
            },
        ),
        (
            "steepest-edge mirror, unit seed",
            Options {
                reopt_dual_steepest_edge: true,
                reopt_dual_steepest_unit_seed: true,
                ..small_basis_opts()
            },
        ),
    ];
    for (name, opts) in arms {
        let small = walk(&lp, &nodes, &opts);
        for (k, (d, bounds)) in small.iter().zip(&nodes).enumerate() {
            same_point(
                &cold_with_bounds(&lp, bounds, &dual_opts()),
                d,
                &format!("{name}, node {k}"),
            );
            assert_eq!(d.reopt_form, Some(ReoptForm::Dual), "{name}, node {k}");
            if !opts.reopt_dual_perturb {
                assert_eq!(
                    d.primal_rhs_perturbed, 0,
                    "{name}, node {k}: nothing perturbed"
                );
            }
        }
        if opts.reopt_dual_perturb {
            let perturbed: u64 = small.iter().map(|s| s.primal_rhs_perturbed).sum();
            assert!(
                perturbed > 0,
                "{name}: the perturbation fired on some child"
            );
        }
    }
}

/// The route (`ReoptDualForm::Auto`) takes the dual form exactly where its basis is the smaller
/// one: a tall model's children read `Dual`, a wide model's `Primal`, and both reach the cold
/// solve's point.
#[test]
fn the_route_takes_the_dual_form_only_where_its_basis_is_smaller() {
    let auto_opts = Options {
        reopt_dual_form: ReoptDualForm::Auto,
        ..dual_opts()
    };
    // kinds_lp: 4 rows x 4 columns — a square model routes to the shipped child; add a row to
    // make it tall.
    let square = kinds_lp();
    assert_eq!(square.num_rows(), 4);
    assert_eq!(square.num_cols(), 4);
    let nodes = vec![vec![(0usize, 1.0, 3.0)], vec![(0, 1.0, 3.0), (2, 0.0, 1.0)]];
    let on_square = walk(&square, &nodes, &auto_opts);
    for (k, s) in on_square.iter().enumerate() {
        assert_eq!(
            s.reopt_form,
            Some(ReoptForm::Primal),
            "square model, node {k}"
        );
    }
    let mut tall = ModelBuilder::new().named("SMALL_BASIS_ROUTE_TALL");
    tall.sense(Sense::Minimize);
    let x = tall.add_var("x", 1.0, 0.0, 3.0);
    let y = tall.add_var("y", 2.0, 0.0, 3.0);
    tall.add_constraint("r0", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
    tall.add_constraint("r1", &[(x, 1.0), (y, -1.0)], -1.0, f64::INFINITY);
    tall.add_constraint("r2", &[(x, 2.0), (y, 1.0)], f64::NEG_INFINITY, 5.0);
    let tall = tall.build().expect("tall model is valid");
    assert!(tall.num_rows() > tall.num_cols());
    let nodes = vec![vec![(0usize, 1.0, 3.0)], vec![(0, 1.0, 3.0), (1, 1.0, 3.0)]];
    let on_tall = walk(&tall, &nodes, &auto_opts);
    // the first child is raced: both arms solved it, the other arm's pivots are reported, and
    // the form the race chose is the form every later child runs on.
    assert!(
        on_tall[0].reopt_race.is_some(),
        "the tall model's first child was raced"
    );
    let chosen = on_tall[0].reopt_form.expect("the race names a form");
    for (k, (d, bounds)) in on_tall.iter().zip(&nodes).enumerate() {
        assert_eq!(
            d.reopt_form,
            Some(chosen),
            "tall model, node {k}: the race's form holds"
        );
        same_point(
            &cold_with_bounds(&tall, bounds, &dual_opts()),
            d,
            &format!("tall node {k}"),
        );
    }
    for (k, d) in on_square.iter().enumerate() {
        assert_eq!(d.reopt_race, None, "square model, node {k}: no race");
    }
}

#[test]
fn an_infeasible_child_is_pruned_on_the_dual_form() {
    let lp = branching_lp();
    // 6x + 4y ≤ 24 with x ≥ 5 forces y ≤ −1.5: infeasible.
    let nodes = vec![vec![(0usize, 5.0, 10.0)]];
    let small = walk(&lp, &nodes, &small_basis_opts());
    let cold = cold_with_bounds(&lp, &nodes[0], &dual_opts());
    assert_eq!(cold.status, Status::Infeasible);
    assert_eq!(small[0].status, Status::Infeasible);
}
