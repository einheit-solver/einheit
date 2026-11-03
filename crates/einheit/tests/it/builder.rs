//! The Rust builder writes the models the Python frontend writes: the same file, so the same
//! fingerprint, for the cross-language fixtures built either way; and a model it builds binds the
//! fixture's data and solves to the fixture's optimum. Every fixture's model file also reads back
//! into a graph that writes it again byte for byte.

#![cfg(feature = "form")]

use std::path::{Path, PathBuf};

use einheit::form::builder::{Builder, DType, Template, VarType};
use einheit::form::{Data, Graph, Model, flatten};
use einheit::mip;

fn dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/form/fixtures")
        .join(name)
}

fn read(name: &str, file: &str) -> Vec<u8> {
    std::fs::read(dir(name).join(file)).expect("the fixture file reads")
}

fn fixture_model(name: &str) -> Model {
    Model::decode(&read(name, "model.efm")).expect("the fixture decodes")
}

/// `max Σ v[i]·x[i]` subject to `Σ w[i]·x[i] <= C`, as `tests/cross_language.py` writes it.
fn knapsack() -> Result<Builder, einheit::form::BuildError> {
    let mut m = Builder::new();
    let items = m.set("Items")?;
    let value = m.param("v", items, DType::Real)?;
    let weight = m.param("w", items, DType::Int)?;
    let capacity = m.scalar_param("C", DType::Real)?;
    let pick = m.var("x", items, VarType::Bin, 0.0, f64::INFINITY)?;
    let load = m.sum(items, |m, i| {
        let (w, x) = (m.param_at(weight, &[i])?, m.var_at(pick, &[i])?);
        Ok(m.mul(w, x))
    })?;
    let fits = m.le(load, capacity);
    m.add(fits, Some("capacity"))?;
    let total = m.sum(items, |m, i| {
        let (v, x) = (m.param_at(value, &[i])?, m.var_at(pick, &[i])?);
        Ok(m.mul(v, x))
    })?;
    m.maximize(total)?;
    Ok(m)
}

#[test]
fn the_builder_writes_the_knapsack_as_python_does() {
    let m = knapsack().expect("builds");
    assert_eq!(m.fingerprint(), fixture_model("knapsack").fingerprint());
}

#[test]
fn the_builder_writes_the_transport_model_as_python_does() {
    let mut m = Builder::new();
    let (s_set, d_set) = (m.set("S").unwrap(), m.set("D").unwrap());
    let routes = m.product(&[("s", s_set), ("d", d_set)]);
    let supply = m.param("supply", s_set, DType::Real).unwrap();
    let demand = m.param("demand", d_set, DType::Real).unwrap();
    let cost = m.param("cost", routes, DType::Real).unwrap();
    let ship = m.var("x", routes, VarType::Int, 0.0, 5.0).unwrap();
    let rows = m
        .forall(s_set, Some("supply"), |m, s| {
            let shipped = m.sum(d_set, |m, d| m.var_at(ship, &[s, d]))?;
            let cap = m.param_at(supply, &[s])?;
            Ok(m.le(shipped, cap))
        })
        .unwrap();
    m.add_family(rows).unwrap();
    let rows = m
        .forall(d_set, Some("demand"), |m, d| {
            let received = m.sum(s_set, |m, s| m.var_at(ship, &[s, d]))?;
            let need = m.param_at(demand, &[d])?;
            Ok(m.ge(received, need))
        })
        .unwrap();
    m.add_family(rows).unwrap();
    let spend = m
        .sum(routes, |m, r| {
            let (c, x) = (m.param_at(cost, &[r])?, m.var_at(ship, &[r])?);
            Ok(m.mul(c, x))
        })
        .unwrap();
    m.minimize(spend).unwrap();
    assert_eq!(m.fingerprint(), fixture_model("transport").fingerprint());
}

#[test]
fn a_built_knapsack_binds_and_solves_to_its_optimum() {
    let model = knapsack().expect("builds").model().expect("closed");
    // The fixture's data file names the model it was bound for: the built model is that model.
    let data = Data::decode(&read("knapsack", "data.efd")).expect("decodes");
    let flat = flatten(&model, &data).expect("binds");
    let solution = mip::solve_model(
        &flat.to_model("knapsack").expect("builds"),
        &mip::Options::default(),
    );
    assert_eq!(solution.status, mip::Status::Optimal);
    assert!(
        (solution.objective - 29.5).abs() < 1e-9,
        "{}",
        solution.objective
    );
}

#[test]
fn an_attached_template_writes_the_model_python_attaches() {
    let template = Template::decode(&read("knapsack-structure", "structure.efm")).expect("decodes");
    assert_eq!(template.name(), "Knapsack");
    let mut m = Builder::new();
    let s = m.attach(&template, "s").expect("attaches");
    let total = s.port("total").expect("a cost port");
    let objective = m.var_at(total, &[]).expect("a scalar port");
    m.maximize(objective).expect("pushes the max port up");
    assert_eq!(
        m.fingerprint(),
        fixture_model("knapsack-structure").fingerprint()
    );
    // Minimizing a `max` cost port would not make it tight.
    let mut wrong = Builder::new();
    let s = wrong.attach(&template, "s").unwrap();
    let total = wrong.var_at(s.port("total").unwrap(), &[]).unwrap();
    assert!(matches!(
        wrong.minimize(total),
        Err(einheit::form::BuildError::CostPortSign(_))
    ));
    assert!(
        wrong.attach(&template, "s").is_err(),
        "one instance per name"
    );
}

#[test]
fn every_fixture_model_reads_back_into_a_graph_that_writes_it_again() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/form/fixtures");
    let mut count = 0;
    for entry in std::fs::read_dir(root).expect("the fixtures") {
        let path = entry.expect("an entry").path().join("model.efm");
        let bytes = std::fs::read(&path).expect("reads");
        let model = Model::decode(&bytes).expect("decodes");
        let (graph, roots) = Graph::decode(&bytes).expect("reads into a graph");
        assert_eq!(
            graph.encode_model(&roots, model.producer()),
            bytes,
            "{}",
            path.display()
        );
        count += 1;
    }
    assert!(count >= 26, "{count} fixtures");
}
