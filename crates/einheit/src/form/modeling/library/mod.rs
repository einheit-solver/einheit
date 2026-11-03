//! The standard structure library — reusable structures, written once here and reaching Python
//! through the wrapper, each with a `sample` instance generator so its projection contract can be
//! checked on einheit.
//!
//! - Tier A, expression-level helpers ([`expressions`]): `Abs`, `Distance`, `PiecewiseLinear`,
//!   `Implication`, `IndexedImplication`, `Cardinality`.
//! - Tier B, combinatorial cores ([`combinatorial`]): `NetworkFlow`, `ShortestPath`, `Knapsack`,
//!   `Assignment`, `Circuit`.
//! - Tier C, planning blocks ([`planning`]): `FacilityLocation`, `LotSizing`, `SetCover`,
//!   `SetPartition`.
//! - Tier D, a domain showcase ([`showcase`]): `BestSubsetSelection`.
//!
//! Each structure is built once per process ([`structure`]) through [`crate::form::modeling::structure`], whose
//! every operation interns the node the Python surface interns for the same declaration.

pub mod combinatorial;
pub mod expressions;
pub mod planning;
mod sample;
pub mod showcase;

use std::collections::HashMap;
use std::sync::OnceLock;

pub use sample::{Rng, Sample, SampleValue};

use crate::form::modeling::builder::BuildError;
use crate::form::modeling::structure::Library;

/// Every structure of the library, in the order the Python package lists them.
pub const NAMES: [&str; 16] = [
    "Abs",
    "Assignment",
    "BestSubsetSelection",
    "Cardinality",
    "Circuit",
    "Distance",
    "FacilityLocation",
    "Implication",
    "IndexedImplication",
    "Knapsack",
    "LotSizing",
    "NetworkFlow",
    "PiecewiseLinear",
    "SetCover",
    "SetPartition",
    "ShortestPath",
];

fn build(name: &str) -> Result<Library, BuildError> {
    match name {
        "Abs" => expressions::abs(),
        "Distance" => expressions::distance(),
        "PiecewiseLinear" => expressions::piecewise_linear(),
        "Implication" => expressions::implication(),
        "IndexedImplication" => expressions::indexed_implication(),
        "Cardinality" => expressions::cardinality(),
        "NetworkFlow" => combinatorial::network_flow(),
        "ShortestPath" => combinatorial::shortest_path(),
        "Knapsack" => combinatorial::knapsack(),
        "Assignment" => combinatorial::assignment(),
        "Circuit" => combinatorial::circuit(),
        "FacilityLocation" => planning::facility_location(),
        "LotSizing" => planning::lot_sizing(),
        "SetCover" => planning::set_cover(),
        "SetPartition" => planning::set_partition(),
        "BestSubsetSelection" => showcase::best_subset_selection(),
        other => Err(BuildError::TypeMismatch(format!(
            "the library has no structure '{other}'"
        ))),
    }
}

/// The library's structure `name`, built on first use.
///
/// # Errors
/// When the library has no structure `name`.
///
/// # Panics
/// When a structure of the library does not build, which its tests rule out.
pub fn structure(name: &str) -> Result<&'static Library, BuildError> {
    static BUILT: OnceLock<HashMap<&'static str, Library>> = OnceLock::new();
    let built = BUILT.get_or_init(|| {
        NAMES
            .iter()
            .map(|&n| (n, build(n).expect("every library structure builds")))
            .collect()
    });
    built
        .get(name)
        .ok_or_else(|| BuildError::TypeMismatch(format!("the library has no structure '{name}'")))
}

/// A sampled instance of the library's structure `name`, drawn from `rng`. `options` are the
/// structure's sampler options by name (`facilities` and `customers` for `FacilityLocation`,
/// `capacitated` for `LotSizing`); an unknown one is refused.
///
/// # Errors
/// When the library has no structure `name`, or an option is not the structure's.
pub fn sample(name: &str, rng: &mut Rng, options: &[(&str, f64)]) -> Result<Sample, BuildError> {
    let allowed: &[&str] = match name {
        "FacilityLocation" => &["facilities", "customers"],
        "LotSizing" => &["capacitated"],
        _ => &[],
    };
    if let Some((bad, _)) = options.iter().find(|(o, _)| !allowed.contains(o)) {
        return Err(BuildError::TypeMismatch(format!(
            "{name}.sample takes no option '{bad}'"
        )));
    }
    let option = |key: &str, default: f64| {
        options
            .iter()
            .find(|(o, _)| *o == key)
            .map_or(default, |&(_, v)| v)
    };
    Ok(match name {
        "Abs" | "Distance" => Sample::new(),
        "PiecewiseLinear" => expressions::sample_piecewise_linear(rng),
        "Implication" => expressions::sample_implication(rng),
        "IndexedImplication" => expressions::sample_indexed_implication(rng),
        "Cardinality" => expressions::sample_cardinality(rng),
        "NetworkFlow" => combinatorial::sample_network_flow(rng),
        "ShortestPath" => combinatorial::sample_shortest_path(rng),
        "Knapsack" => combinatorial::sample_knapsack(rng),
        "Assignment" => combinatorial::sample_assignment(rng),
        "Circuit" => combinatorial::sample_circuit(rng),
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        "FacilityLocation" => planning::sample_facility_location(
            rng,
            option("facilities", 2.0) as usize,
            option("customers", 3.0) as usize,
        ),
        "LotSizing" => planning::sample_lot_sizing(rng, option("capacitated", 0.0) != 0.0),
        "SetCover" | "SetPartition" => planning::sample_family(rng),
        "BestSubsetSelection" => showcase::sample_best_subset_selection(rng),
        other => {
            return Err(BuildError::TypeMismatch(format!(
                "the library has no structure '{other}'"
            )));
        }
    })
}

/// A `when=` predicate: no member of `members` has `values[member] < bound`.
pub(crate) fn none_below(
    m: &mut crate::form::modeling::builder::Builder,
    members: crate::form::modeling::builder::Set,
    values: crate::form::modeling::builder::Param,
    bound: f64,
) -> Result<crate::form::modeling::builder::Rel, BuildError> {
    let below = m.filter(members, |m, e| {
        let v = m.param_at(values, &[e])?;
        let b = m.constant(bound);
        Ok(m.lt(v, b))
    })?;
    let count = m.card(below);
    let zero = m.constant(0.0);
    Ok(m.eq(count, zero))
}
