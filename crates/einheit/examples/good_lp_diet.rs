//! The diet problem: buy the cheapest set of foods that still meets every
//! nutritional minimum.
//!
//! George Stigler posed it in 1945 — what is the least a person can spend and
//! still eat adequately? — and answered it with a heuristic, because no method
//! he knew of could solve a system that size. It became the first large-scale
//! test of the simplex method two years later, and it is still the clearest
//! example of a model whose answer nobody can guess.
//!
//! The food and nutrient figures below are illustrative round numbers chosen to
//! keep the model readable. They are not Stigler's table and not a dietary
//! recommendation.
//!
//! Run it:
//!
//! ```sh
//! cargo run -p einheit --features good_lp --example good_lp_diet
//! ```
//!
//! The documentation page that embeds this file is at
//! <https://docs.einheit.tech/guides/modeling/diet/>.

use einheit::good_lp::einheit;
use good_lp::{Expression, Solution, SolverModel, Variable, constraint, variable, variables};

/// One food: what a serving costs, and what a serving contains.
struct Food {
    name: &'static str,
    cost: f64,
    /// Energy (kcal), protein (g), calcium (mg), iron (mg) — in the order of `MINIMUMS`.
    nutrients: [f64; 4],
}

const NUTRIENTS: [&str; 4] = ["energy (kcal)", "protein (g)", "calcium (mg)", "iron (mg)"];

/// The daily minimum for each nutrient, in the order of `NUTRIENTS`.
const MINIMUMS: [f64; 4] = [2000.0, 55.0, 800.0, 10.0];

/// Nobody eats nine servings of one thing, so each food is capped. Without a cap
/// the cheapest single energy source wins outright and the answer is inedible.
const MAX_SERVINGS: f64 = 4.0;

impl Food {
    /// `cost` is per serving; `nutrients` is one serving's contribution, in the
    /// order of `NUTRIENTS`.
    const fn new(name: &'static str, cost: f64, nutrients: [f64; 4]) -> Self {
        Self {
            name,
            cost,
            nutrients,
        }
    }
}

const FOODS: [Food; 6] = [
    Food::new("oatmeal", 0.18, [380.0, 13.0, 54.0, 4.2]),
    Food::new("chicken", 1.12, [165.0, 31.0, 15.0, 1.0]),
    Food::new("eggs", 0.44, [156.0, 13.0, 56.0, 1.8]),
    Food::new("milk", 0.28, [160.0, 8.0, 300.0, 0.1]),
    Food::new("beans", 0.35, [127.0, 9.0, 50.0, 2.1]),
    Food::new("spinach", 0.52, [23.0, 3.0, 99.0, 2.7]),
];

fn main() {
    let mut vars = variables!();

    // One variable per food: how many servings to buy. Continuous — half a
    // serving is a real quantity here.
    let servings: Vec<Variable> = FOODS
        .iter()
        .map(|f| vars.add(variable().min(0.0).max(MAX_SERVINGS).name(f.name)))
        .collect();

    let cost: Expression = FOODS.iter().zip(&servings).map(|(f, &s)| f.cost * s).sum();

    let mut model = vars.minimise(cost).using(einheit);

    // One constraint per nutrient: the diet must supply at least the minimum.
    for (n, minimum) in MINIMUMS.iter().enumerate() {
        let supplied: Expression = FOODS
            .iter()
            .zip(&servings)
            .map(|(f, &s)| f.nutrients[n] * s)
            .sum();
        model = model.with(constraint!(supplied >= *minimum));
    }

    let solution = model.solve().expect("the model is feasible and bounded");

    let bought: Vec<f64> = servings.iter().map(|&s| solution.value(s)).collect();
    let total: f64 = FOODS.iter().zip(&bought).map(|(f, q)| f.cost * q).sum();

    println!("servings");
    for (f, q) in FOODS.iter().zip(&bought) {
        println!("  {:<22}{q:>10.2}", f.name);
    }
    println!("nutrients supplied");
    for (n, name) in NUTRIENTS.iter().enumerate() {
        let supplied: f64 = FOODS
            .iter()
            .zip(&bought)
            .map(|(f, q)| f.nutrients[n] * q)
            .sum();
        println!(
            "  {name:<22}{supplied:>10.2} of {:.0} required",
            MINIMUMS[n]
        );
    }
    println!("cost");
    println!("  {:<22}{total:>10.2}", "daily total");

    // The example is also its own check: every minimum is met, within the
    // tolerance the solver reports feasibility at.
    for (n, minimum) in MINIMUMS.iter().enumerate() {
        let supplied: f64 = FOODS
            .iter()
            .zip(&bought)
            .map(|(f, q)| f.nutrients[n] * q)
            .sum();
        assert!(
            supplied >= minimum - 1e-4,
            "{} short: {supplied}",
            NUTRIENTS[n]
        );
    }
    for (f, q) in FOODS.iter().zip(&bought) {
        assert!(*q >= -1e-6 && *q <= MAX_SERVINGS + 1e-6, "{}: {q}", f.name);
    }
}
