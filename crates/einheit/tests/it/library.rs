//! The structure library, written in Rust, builds every structure as the Python library traced
//! it: each template's canonical body is the one under `tests/form/library/`, which the
//! Python classes wrote before the library moved.

#![cfg(feature = "form")]

use std::path::Path;

use einheit::form::builder::Template;
use einheit::form::graph::Graph;
use einheit::form::library::{self, Rng, SampleValue};

fn golden(name: &str) -> (Graph, u32) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/form/library")
        .join(format!("{name}.efm"));
    let (graph, roots) = Graph::decode(&std::fs::read(path).expect("golden")).expect("decodes");
    (graph, roots[0])
}

#[test]
fn every_structure_is_the_one_the_python_library_traced() {
    let mut wrong = Vec::new();
    for name in library::NAMES {
        let built = &library::structure(name).expect("builds").template;
        let (graph, decl) = built.graph();
        let (want, want_decl) = golden(name);
        if graph.encode_body(&[decl]) != want.encode_body(&[want_decl]) {
            wrong.push(name);
        }
    }
    assert!(
        wrong.is_empty(),
        "built differently from Python's trace: {wrong:?}"
    );
}

#[test]
fn a_structure_reads_back_as_the_template_it_is() {
    for name in library::NAMES {
        let built = &library::structure(name).expect("builds").template;
        let bytes = built.to_bytes("einheit-form test");
        let read = Template::decode(&bytes).expect("reads");
        assert_eq!(read.fingerprint(), built.fingerprint(), "{name}");
    }
}

#[test]
fn every_structure_samples_the_same_instance_from_the_same_seed() {
    for name in library::NAMES {
        let a = library::sample(name, &mut Rng::new(7), &[]).expect("samples");
        let b = library::sample(name, &mut Rng::new(7), &[]).expect("samples");
        assert_eq!(a, b, "{name}");
    }
    let lots =
        library::sample("LotSizing", &mut Rng::new(1), &[("capacitated", 1.0)]).expect("samples");
    assert!(
        lots.iter()
            .any(|(n, v)| n == "capacity" && matches!(v, SampleValue::Table(_)))
    );
    assert!(library::sample("Knapsack", &mut Rng::new(1), &[("capacitated", 1.0)]).is_err());
}
