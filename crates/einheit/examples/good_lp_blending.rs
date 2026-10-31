//! Blending: mix raw ingredients into a batch that meets a specification, as
//! cheaply as possible.
//!
//! The model is worth knowing for one detail. A blending specification is
//! usually written as a *proportion* — "at least 26% protein" — and a proportion
//! is a ratio, which is not linear. It becomes linear the moment you multiply
//! through by the batch size, and that rearrangement is the whole technique:
//!
//! ```text
//!   (protein in the batch) / (batch size)  >=  0.26
//!    protein in the batch                  >=  0.26 * batch size
//! ```
//!
//! With a batch size fixed by the order, the right-hand side is a constant and
//! the constraint is an ordinary linear row. When the batch size is itself a
//! variable, move it to the left instead — `sum (p_i - 0.26) * x_i >= 0` — which
//! is linear as well.
//!
//! Run it:
//!
//! ```sh
//! cargo run -p einheit --features good_lp --example good_lp_blending
//! ```
//!
//! The documentation page that embeds this file is at
//! <https://docs.einheit.tech/guides/modeling/blending/>.

use einheit::good_lp::einheit;
use good_lp::{Expression, Solution, SolverModel, Variable, constraint, variable, variables};

/// One raw ingredient: price per kilogram and its composition, as fractions of
/// its own weight.
struct Ingredient {
    name: &'static str,
    cost: f64,
    protein: f64,
    fibre: f64,
}

impl Ingredient {
    /// `cost` is per kilogram; `protein` and `fibre` are fractions of this
    /// ingredient's own weight.
    const fn new(name: &'static str, cost: f64, protein: f64, fibre: f64) -> Self {
        Self {
            name,
            cost,
            protein,
            fibre,
        }
    }
}

const INGREDIENTS: [Ingredient; 4] = [
    Ingredient::new("corn", 0.28, 0.09, 0.02),
    Ingredient::new("soybean meal", 0.52, 0.48, 0.07),
    Ingredient::new("wheat bran", 0.31, 0.16, 0.11),
    Ingredient::new("fish meal", 0.98, 0.62, 0.01),
];

/// The order: one batch of this many kilograms.
const BATCH_KG: f64 = 1000.0;
/// The specification, as fractions of the finished batch.
const MIN_PROTEIN: f64 = 0.26;
const MAX_FIBRE: f64 = 0.04;
/// Fish meal is supply-limited this month.
const FISH_MEAL_MAX_KG: f64 = 100.0;

fn main() {
    let mut vars = variables!();

    // One variable per ingredient: kilograms of it in the batch.
    let amount: Vec<Variable> = INGREDIENTS
        .iter()
        .map(|ing| {
            let cap = if ing.name == "fish meal" {
                FISH_MEAL_MAX_KG
            } else {
                BATCH_KG
            };
            vars.add(variable().min(0.0).max(cap).name(ing.name))
        })
        .collect();

    let cost: Expression = INGREDIENTS
        .iter()
        .zip(&amount)
        .map(|(i, &x)| i.cost * x)
        .sum();

    let weight: Expression = amount.iter().map(|&x| Expression::from(x)).sum();
    let protein: Expression = INGREDIENTS
        .iter()
        .zip(&amount)
        .map(|(i, &x)| i.protein * x)
        .sum();
    let fibre: Expression = INGREDIENTS
        .iter()
        .zip(&amount)
        .map(|(i, &x)| i.fibre * x)
        .sum();

    let solution = vars
        .minimise(cost)
        .using(einheit)
        // The batch is exactly the size the order asks for.
        .with(constraint!(weight == BATCH_KG))
        // The two specification rows, already multiplied through by the batch size.
        .with(constraint!(protein >= MIN_PROTEIN * BATCH_KG))
        .with(constraint!(fibre <= MAX_FIBRE * BATCH_KG))
        .solve()
        .expect("the specification is reachable from these ingredients");

    let kg: Vec<f64> = amount.iter().map(|&x| solution.value(x)).collect();
    let total_weight: f64 = kg.iter().sum();
    let total_protein: f64 = INGREDIENTS
        .iter()
        .zip(&kg)
        .map(|(i, w)| i.protein * w)
        .sum();
    let total_fibre: f64 = INGREDIENTS.iter().zip(&kg).map(|(i, w)| i.fibre * w).sum();
    let total_cost: f64 = INGREDIENTS.iter().zip(&kg).map(|(i, w)| i.cost * w).sum();

    println!("batch (kg)");
    for (ing, w) in INGREDIENTS.iter().zip(&kg) {
        println!("  {:<22}{w:>10.2}", ing.name);
    }
    println!("composition");
    println!("  {:<22}{total_weight:>10.2} kg", "batch weight");
    println!(
        "  {:<22}{:>10.2} % (min {:.0})",
        "protein",
        100.0 * total_protein / total_weight,
        100.0 * MIN_PROTEIN
    );
    println!(
        "  {:<22}{:>10.2} % (max {:.0})",
        "fibre",
        100.0 * total_fibre / total_weight,
        100.0 * MAX_FIBRE
    );
    println!("cost");
    println!("  {:<22}{total_cost:>10.2}", "batch total");

    // The example is also its own check: the batch is the right size and meets
    // the specification it was written against.
    assert!(
        (total_weight - BATCH_KG).abs() < 1e-3,
        "batch weight: {total_weight}"
    );
    assert!(
        total_protein >= MIN_PROTEIN * BATCH_KG - 1e-3,
        "protein short: {total_protein}"
    );
    assert!(
        total_fibre <= MAX_FIBRE * BATCH_KG + 1e-3,
        "fibre over: {total_fibre}"
    );
}
