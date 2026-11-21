//! The dual-form root by the small-basis child's primal loop (`Options::dualize_loop`): the
//! model's slack basis mapped onto the dual form as the `z` basis, no phase 1, the shipped
//! root's optimum on every model the map can seat — a maximisation with boxed columns, a mixed
//! model with every dual column kind, and a model whose cost-favoured bound is infinite (the
//! `z` basis is then infeasible for the dual form and the loop's phase 1 repairs it).

use einheit::lp::simplex::{Driver, DualizeLoop, Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::ModelBuilder;
use einheit::model::{Model, Sense};

fn shipped() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

fn dual_form_primal() -> Options {
    Options {
        dualize: true,
        dualize_loop: DualizeLoop::Primal,
        ..shipped()
    }
}

fn boxed_max() -> Model {
    let mut b = ModelBuilder::new().named("DUAL_FORM_ROOT_BOXED");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    b.build().expect("valid")
}

fn kinds() -> Model {
    let mut b = ModelBuilder::new().named("DUAL_FORM_ROOT_KINDS");
    b.sense(Sense::Minimize);
    let x = b.add_var("x", 1.0, 0.0, 3.0);
    let y = b.add_var("y", 2.0, 0.0, 3.0);
    let z = b.add_var("z", 3.0, 0.0, 3.0);
    let w = b.add_var("w", 1.0, 1.0, 1.0);
    b.add_constraint("eq", &[(x, 1.0), (y, 1.0), (z, 1.0), (w, 1.0)], 4.0, 4.0);
    b.add_constraint("ge", &[(x, 1.0), (y, -1.0)], -1.0, f64::INFINITY);
    b.add_constraint("le", &[(y, 1.0), (z, 1.0)], f64::NEG_INFINITY, 3.0);
    b.add_constraint("rg", &[(x, 1.0), (w, 1.0)], 0.5, 5.0);
    b.build().expect("valid")
}

/// min −x − y with x, y ≥ 0 unbounded above: the cost favours the upper bound, which is
/// infinite, so the `z` basis seats `z⁺` at a negative value and the dual form starts primal
/// infeasible.
fn favoured_bound_infinite() -> Model {
    let mut b = ModelBuilder::new().named("DUAL_FORM_ROOT_INFINITE");
    b.sense(Sense::Minimize);
    let x = b.add_var("x", -1.0, 0.0, f64::INFINITY);
    let y = b.add_var("y", -1.0, 0.0, f64::INFINITY);
    b.add_constraint("c1", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 4.0);
    b.add_constraint("c2", &[(x, 3.0), (y, 1.0)], f64::NEG_INFINITY, 6.0);
    b.build().expect("valid")
}

fn same_optimum(lp: &Model, what: &str) {
    let a = solve(lp, &shipped());
    let b = solve(lp, &dual_form_primal());
    assert_eq!(a.status, Status::Optimal, "{what}: shipped");
    assert_eq!(b.status, Status::Optimal, "{what}: dual-form primal loop");
    assert!(
        (a.objective - b.objective).abs() <= 1e-7 * (1.0 + a.objective.abs()),
        "{what}: {} vs {}",
        a.objective,
        b.objective
    );
    assert!(b.dualized, "{what}: the solve says it ran on the dual form");
    assert_eq!(
        b.x.len(),
        lp.num_cols(),
        "{what}: the primal point is mapped back"
    );
    for (j, &xj) in b.x.iter().enumerate() {
        assert!(
            xj >= lp.col_lower[j] - 1e-7 && xj <= lp.col_upper[j] + 1e-7,
            "{what}: x[{j}] = {xj} inside its bounds"
        );
    }
}

#[test]
fn the_z_basis_root_reaches_the_shipped_optimum_on_a_boxed_maximisation() {
    same_optimum(&boxed_max(), "boxed max");
}

#[test]
fn the_z_basis_root_reaches_the_shipped_optimum_with_every_dual_column_kind() {
    same_optimum(&kinds(), "kinds");
}

#[test]
fn a_favoured_bound_that_is_infinite_still_reaches_the_optimum() {
    same_optimum(&favoured_bound_infinite(), "infinite favoured bound");
}

/// The other loop on the dual form, the dual simplex, reaches the same optimum on every dual
/// column kind.
#[test]
fn the_dual_loop_reaches_the_shipped_optimum_with_every_dual_column_kind() {
    let lp = kinds();
    let a = solve(&lp, &shipped());
    let d = solve(
        &lp,
        &Options {
            dualize: true,
            dualize_loop: DualizeLoop::Dual,
            ..shipped()
        },
    );
    assert_eq!(d.status, Status::Optimal);
    assert!(d.dualized, "the solve says it ran on the dual form");
    assert!((a.objective - d.objective).abs() <= 1e-7 * (1.0 + a.objective.abs()));
}
