//! The loops and the oracle trust boundary, on einheit-form's cross-language fixtures.

#![cfg(feature = "form")]

use std::collections::HashMap;
use std::path::Path;

use einheit::Status;
use einheit::form::algorithms::Registry;
use einheit::form::bind::{Input, ParamData, SetData};
use einheit::form::{
    self, Binding, Data, Elem, Entry, Model, SolverRequest, StructureOptions, Value,
    solve_structure,
};
use einheit_plugin_sdk::form::{FormItems, Oracle, OracleRequest, OracleResponse, OracleStatus};
use einheit_plugin_sdk::{Error, Plugin};

fn fixture(name: &str) -> (Model, Input) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/form/fixtures")
        .join(name);
    let model = Model::decode(&std::fs::read(dir.join("model.efm")).expect("model"))
        .expect("a valid model");
    let data = Data::decode(&std::fs::read(dir.join("data.efd")).expect("data")).expect("data");
    let mut input = Input::default();
    let mut names: Vec<&String> = data.entries.keys().collect();
    names.sort();
    for name in names {
        input.names.push(name.clone());
        match &data.entries[name] {
            Entry::Set(members) => {
                input
                    .sets
                    .insert(name.clone(), SetData::Members(members.clone()));
            }
            Entry::Param(entries) => {
                input.params.insert(
                    name.clone(),
                    ParamData {
                        entries: entries.clone(),
                        invalid: Vec::new(),
                    },
                );
            }
        }
    }
    (model, input)
}

fn structure_options(default: &str) -> StructureOptions<'_> {
    StructureOptions {
        default,
        ports: None,
        select: None,
        algorithms: true,
        cuts: true,
        time_limit: None,
    }
}

/// A knapsack oracle that claims a total it does not reach, or tells the truth, on purpose.
struct Claim {
    lie: bool,
}

impl Oracle for Claim {
    fn solve(&self, request: &OracleRequest) -> Result<OracleResponse, Error> {
        let truth = form::algorithms::builtin::KnapsackDp.run(request)?;
        if !self.lie {
            return Ok(truth);
        }
        let mut ports = truth.ports;
        ports.insert("total".into(), HashMap::from([(Elem::unit(), 99.0)]));
        Ok(OracleResponse {
            status: OracleStatus::Optimal,
            ports,
            message: String::new(),
        })
    }
}

/// A registry holding one plugin, `acme`, whose `knapsack_dp` is `oracle` and declares itself
/// exact: einheit's own algorithms are not in it.
fn acme(lie: bool) -> Registry {
    let mut registry = Registry::default();
    registry
        .add_plugin(
            Plugin::new("acme", "1.0.0")
                .form_oracle("knapsack_dp", true, move |_| Ok(Claim { lie })),
        )
        .expect("adds");
    registry
}

#[test]
fn einheits_own_oracle_solves_a_structure_and_proves_it() {
    let (model, input) = fixture("knapsack-structure");
    let solution = solve_structure(
        &model,
        &input,
        &Registry::with_builtins(),
        &structure_options("mip"),
    )
    .expect("solves");
    assert_eq!(solution.status, Status::Optimal);
    assert!((solution.objective.expect("a point") - 10.0).abs() < 1e-9);
    assert_eq!(
        solution.realization,
        [("s".to_owned(), "einheit.knapsack_dp".to_owned())]
    );
    assert_eq!(solution.ran.len(), 1);
    assert!(solution.ran[0].builtin);
}

#[test]
fn the_trust_boundary_rejects_a_wrong_answer() {
    let (model, input) = fixture("knapsack-acme");
    let registry = acme(true);
    let solution =
        solve_structure(&model, &input, &registry, &structure_options("mip")).expect("solves");
    assert!(
        solution.notes.iter().any(|n| n.contains("refutes")),
        "{:?}",
        solution.notes
    );
    // The formulations stand in, and still find the optimum.
    assert_eq!(solution.status, Status::Optimal);
    assert!((solution.objective.expect("a point") - 10.0).abs() < 1e-9);
    assert_ne!(solution.realization[0].1, "acme.knapsack_dp");
}

#[test]
fn an_oracle_that_is_not_einheits_own_yields_a_feasible_point() {
    let (model, input) = fixture("knapsack-acme");
    let registry = acme(false);
    let solution =
        solve_structure(&model, &input, &registry, &structure_options("mip")).expect("solves");
    assert_eq!(solution.status, Status::Feasible);
    assert!(!solution.ran[0].builtin);
}

#[test]
fn an_unresolvable_oracle_degrades_to_the_formulations() {
    let (model, input) = fixture("knapsack-structure");
    let solution = solve_structure(
        &model,
        &input,
        &Registry::default(),
        &structure_options("mip"),
    )
    .expect("solves");
    assert_eq!(solution.status, Status::Optimal);
    assert!(
        solution
            .notes
            .iter()
            .any(|n| n.contains("is not available here")),
        "{:?}",
        solution.notes
    );
}

#[test]
fn a_dfj_tour_solves_with_its_lazy_cuts() {
    let (model, input) = fixture("circuit-subtours");
    let select = HashMap::from([("tour".to_owned(), "dfj".to_owned())]);
    let binding = Binding {
        select,
        ..Binding::default()
    };
    let problem = form::bind(model, input, binding).expect("binds");
    let solution = form::solve(&problem, &einheit::Options::default()).expect("solves");
    assert_eq!(solution.status, Status::Optimal);
    assert!((solution.objective.expect("a point") - 22.0).abs() < 1e-9);
    assert!(
        solution.cuts > 0,
        "the degree rows alone end in two 2-cycles"
    );
}

/// The lazy cuts run inside the search, so they complete the formulation however few rounds the
/// root cut loop may take. With the lazy cuts in an outer loop bounded by `rounds`, `rounds = 0`
/// ran none of them and returned the degree rows' optimum, two 2-cycles, as the tour.
#[test]
fn lazy_cuts_complete_a_tour_whatever_the_rounds() {
    for rounds in [0, 1, 50] {
        let (model, input) = fixture("circuit-subtours");
        let binding = Binding {
            select: HashMap::from([("tour".to_owned(), "dfj".to_owned())]),
            solver: SolverRequest::new("einheit.mip").set("rounds", Value::Int(rounds)),
            ..Binding::default()
        };
        let problem = form::bind(model, input, binding).expect("binds");
        let solution = form::solve(&problem, &einheit::Options::default()).expect("solves");
        assert_eq!(solution.status, Status::Optimal, "rounds {rounds}");
        assert!(
            (solution.objective.expect("a point") - 22.0).abs() < 1e-9,
            "rounds {rounds}: {:?}",
            solution.objective
        );
        assert!(
            solution.cuts > 0,
            "rounds {rounds}: the search's checks added the subtour rows"
        );
    }
}

#[test]
fn generated_columns_reach_the_arc_formulations_optimum() {
    let (model, input) = fixture("flow-given");
    let select = HashMap::from([("net".to_owned(), "path_based".to_owned())]);
    let binding = Binding {
        select,
        ..Binding::default()
    };
    let problem = form::bind(model, input, binding).expect("binds");
    let solution = form::solve(&problem, &einheit::Options::default()).expect("solves");
    assert_eq!(solution.status, Status::Optimal, "{:?}", solution.notes);
    assert!((solution.objective.expect("a point") - 5.0).abs() < 1e-9);
}

#[test]
fn a_plugin_cannot_pass_for_einheits_own() {
    for mut registry in [Registry::default(), Registry::with_builtins()] {
        let refused = registry.add_plugin(Plugin::new("einheit", "9.9.9").form_oracle(
            "knapsack_dp",
            true,
            |_| Ok(Claim { lie: true }),
        ));
        assert!(refused.is_err(), "a plugin took the name einheit");
    }
}

#[test]
fn a_plugin_reference_resolves_by_its_plugins_version() {
    let registry = acme(false);
    assert!(registry.oracle("acme.knapsack_dp").is_some());
    assert!(registry.oracle("acme.knapsack_dp@^1.0").is_some());
    assert!(registry.oracle("acme.knapsack_dp@>=2").is_none());
    // einheit's own are not in this registry, and an unqualified name never resolves.
    assert!(registry.oracle("einheit.knapsack_dp").is_none());
    assert!(registry.oracle("knapsack_dp").is_none());
    let release = registry.release("acme.knapsack_dp").expect("added");
    assert_eq!(
        (release.version.as_str(), release.builtin),
        ("1.0.0", false)
    );
    assert_eq!(registry.ids(), vec!["acme.knapsack_dp".to_owned()]);
}

#[test]
fn every_builtin_is_an_item_of_the_plugin_einheit() {
    let registry = Registry::with_builtins();
    let ids = registry.ids();
    assert!(!ids.is_empty());
    for id in &ids {
        assert!(id.starts_with("einheit."), "{id}");
        assert!(registry.is_builtin(id));
        assert!(registry.resolve(id).is_some(), "{id} does not resolve");
    }
}
