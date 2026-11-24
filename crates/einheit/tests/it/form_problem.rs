//! A form problem: bound for the solver its request names, and solved by `einheit::solve` like any
//! other model — on einheit-form's cross-language fixtures.

#![cfg(feature = "form")]

use std::path::PathBuf;

use einheit::Status;
use einheit::form::{self, Binding, Data, Model, ProblemError, SolverRequest, Value};

fn fixture(name: &str) -> (Model, form::Input) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/form/fixtures")
        .join(name);
    let model = Model::decode(&std::fs::read(dir.join("model.efm")).expect("model"))
        .expect("a valid model");
    let data = Data::decode(&std::fs::read(dir.join("data.efd")).expect("data")).expect("data");
    let input = form::read_data(&model, &data).expect("the data reads");
    (model, input)
}

fn bound(name: &str, solver: SolverRequest) -> Result<form::Problem, ProblemError> {
    let (model, input) = fixture(name);
    form::bind(
        model,
        input,
        Binding {
            solver,
            ..Binding::default()
        },
    )
}

#[test]
fn einheit_solve_takes_a_form_problem() {
    // The knapsack fixture's independent optimum is 29.5.
    let problem = bound("knapsack", SolverRequest::default()).expect("binds");
    let sol = einheit::solve(&problem);
    assert_eq!(sol.status(), Status::Optimal);
    assert!((sol.objective() - 29.5).abs() < 1e-6, "{}", sol.objective());
    let form = sol.form().expect("a form solution");
    assert_eq!(sol.x().len(), form.values.len());
    assert!(sol.lp().is_none() && sol.mip().is_none());
}

#[test]
fn a_problem_bound_for_branch_and_bound_may_pick_an_indicator() {
    // `implication-native` states its implication as an indicator, which only a solver that
    // enforces indicators may be handed.
    let problem = bound("implication-native", SolverRequest::default()).expect("binds");
    assert!(problem.capabilities().indicators);
    assert_eq!(problem.flat().indicators.len(), 2);
    let sol = einheit::solve(&problem);
    assert_eq!(sol.status(), Status::Optimal);
    assert!((sol.objective() - 6.0).abs() < 1e-6, "{}", sol.objective());
}

#[test]
fn a_problem_bound_for_the_lp_solver_is_handed_no_indicator() {
    // The same model bound for `einheit.lp`, which enforces none: bind picks a formulation
    // without an indicator, or reports that none is eligible — never hands one over.
    match bound("implication-native", SolverRequest::new("einheit.lp")) {
        Ok(problem) => {
            assert!(!problem.capabilities().indicators);
            assert!(problem.flat().indicators.is_empty());
        }
        Err(ProblemError::Gap(report)) => assert!(!report.unrealizable.is_empty()),
        Err(other) => panic!("unexpected: {other}"),
    }
}

#[test]
fn the_lp_solver_solves_the_relaxation_and_says_so() {
    let problem = bound("knapsack", SolverRequest::new("einheit.lp")).expect("binds");
    let sol = einheit::solve(&problem);
    assert_eq!(sol.status(), Status::Optimal);
    // A maximization: the relaxation's optimum is at least the integer one.
    assert!(sol.objective() >= 29.5 - 1e-6, "{}", sol.objective());
    let notes = &sol.form().expect("a form solution").notes;
    assert!(
        notes.iter().any(|n| n.contains("linear relaxation")),
        "{notes:?}"
    );
}

#[test]
fn a_preferred_solver_einheit_lacks_is_stood_in_for_and_reported() {
    let problem = bound("knapsack", SolverRequest::new("acme.decompose")).expect("binds");
    let sol = einheit::solve(&problem);
    assert_eq!(sol.status(), Status::Optimal);
    assert!((sol.objective() - 29.5).abs() < 1e-6);
    let notes = &sol.form().expect("a form solution").notes;
    assert!(
        notes
            .iter()
            .any(|n| n.contains("acme.decompose") && n.contains("einheit.mip solved it")),
        "{notes:?}"
    );
}

#[test]
fn a_required_solver_einheit_lacks_is_reported_and_nothing_is_solved() {
    let problem =
        bound("knapsack", SolverRequest::new("acme.decompose").required()).expect("binds");
    let sol = einheit::solve(&problem);
    assert_eq!(sol.status(), Status::Unsupported);
    assert!(sol.objective().is_nan());
    assert!(sol.x().is_empty());
    let notes = &sol.form().expect("a form solution").notes;
    assert!(
        notes
            .iter()
            .any(|n| n.contains("acme.decompose") && n.contains("required")),
        "{notes:?}"
    );
}

#[test]
fn a_version_einheit_does_not_meet_counts_as_missing() {
    let problem = bound(
        "knapsack",
        SolverRequest::new("einheit.mip")
            .version(">=999")
            .required(),
    )
    .expect("binds");
    let sol = einheit::solve(&problem);
    assert_eq!(sol.status(), Status::Unsupported);
}

#[test]
fn a_setting_the_solver_does_not_read_is_refused() {
    let unknown = bound(
        "knapsack",
        SolverRequest::default().set("depth", Value::Int(3)),
    );
    let Err(ProblemError::Bind(error)) = unknown else {
        panic!("an unknown setting must be refused");
    };
    assert!(error.to_string().contains("no setting depth"), "{error}");
    let wrong_kind = bound(
        "knapsack",
        SolverRequest::default().set("cuts", Value::Int(1)),
    );
    assert!(matches!(wrong_kind, Err(ProblemError::Bind(_))));
    let lp_rounds = bound(
        "knapsack",
        SolverRequest::new("einheit.lp").set("rounds", Value::Int(3)),
    );
    assert!(
        matches!(lp_rounds, Err(ProblemError::Bind(_))),
        "einheit.lp runs no loop, so it reads no rounds"
    );
}

#[test]
fn a_problem_lists_its_instances_with_their_ports_and_algorithms() {
    // `circuit-subtours` attaches one tour structure, `tour`, whose DFJ formulation completes
    // itself with lazy subtour cuts.
    let (model, input) = fixture("circuit-subtours");
    let problem = form::bind(
        model,
        input,
        Binding {
            select: form::Selection::from([("tour".to_owned(), "dfj".to_owned())]),
            ..Binding::default()
        },
    )
    .expect("binds");
    let instances = problem.instances();
    let tour = instances
        .iter()
        .find(|i| i.name == "tour")
        .expect("the tour");
    assert_eq!(tour.formulation, "dfj");
    assert!(tour.algorithms.iter().any(|a| a.role == "lazy"));
    assert!(
        !tour
            .ports
            .as_ref()
            .expect("its ports are variables")
            .is_empty()
    );
    let sol = einheit::solve(&problem);
    assert_eq!(sol.status(), Status::Optimal);
    assert!((sol.objective() - 22.0).abs() < 1e-9);
    assert!(sol.form().expect("a form solution").cuts > 0);
}

#[test]
fn a_lexicographic_objective_is_solved_level_by_level() {
    // x is maximized first (10 of the capacity 10), then y with x held there (0). Weighted at
    // one priority, 1·x + 2·y would pick y = 10 instead.
    let problem = bound("lexicographic", SolverRequest::default()).expect("binds");
    assert_eq!(problem.flat().secondary.len(), 1);
    let sol = einheit::solve(&problem);
    assert_eq!(sol.status(), Status::Optimal);
    let form = sol.form().expect("a form solution");
    let value = |name: &str| {
        form.values
            .iter()
            .find(|(n, _)| n == name)
            .map(|&(_, v)| v)
            .expect("a column")
    };
    assert!((value("x") - 10.0).abs() < 1e-6, "x = {}", value("x"));
    assert!(value("y").abs() < 1e-6, "y = {}", value("y"));
    assert_eq!(form.objectives.len(), 2);
    assert!((form.objectives[0] - 10.0).abs() < 1e-6 && form.objectives[1].abs() < 1e-6);
    assert!((sol.objective() - 10.0).abs() < 1e-6);
}
