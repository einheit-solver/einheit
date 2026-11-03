//! The transportation problem: ship goods from plants to warehouses at the
//! lowest total cost, without exceeding what any plant can make or leaving any
//! warehouse short.
//!
//! This is the first model most people meet where the variables are *indexed* —
//! one per (plant, warehouse) pair rather than one per named thing. The
//! formulation stays two lines; the model grows with the data.
//!
//! Run it:
//!
//! ```sh
//! cargo run -p einheit --features good_lp --example good_lp_transportation
//! ```
//!
//! The documentation page that embeds this file is at
//! <https://docs.einheit.tech/guides/modeling/transportation/>.

use einheit::good_lp::einheit;
use good_lp::{Expression, Solution, SolverModel, Variable, constraint, variable, variables};

const PLANTS: [&str; 3] = ["antwerp", "bilbao", "cork"];
const WAREHOUSES: [&str; 4] = ["north", "east", "south", "west"];

/// Units each plant can make this period.
const SUPPLY: [f64; 3] = [120.0, 150.0, 130.0];
/// Units each warehouse must receive.
const DEMAND: [f64; 4] = [90.0, 110.0, 100.0, 100.0];

/// Cost of shipping one unit, `COST[plant][warehouse]`.
const COST: [[f64; 4]; 3] = [
    [4.0, 6.0, 9.0, 5.0],
    [5.0, 3.0, 8.0, 6.0],
    [7.0, 8.0, 2.0, 4.0],
];

fn main() {
    let mut vars = variables!();

    // One variable per route: how many units travel from plant i to warehouse j.
    // The name is what the solver reports back, so it has to be unique per route.
    let ship: Vec<Vec<Variable>> = PLANTS
        .iter()
        .map(|p| {
            WAREHOUSES
                .iter()
                .map(|w| vars.add(variable().min(0.0).name(format!("ship_{p}_{w}"))))
                .collect()
        })
        .collect();

    let total_cost: Expression = (0..PLANTS.len())
        .flat_map(|i| (0..WAREHOUSES.len()).map(move |j| (i, j)))
        .map(|(i, j)| COST[i][j] * ship[i][j])
        .sum();

    let mut model = vars.minimise(total_cost).using(einheit);

    // Nothing leaves a plant that it did not make.
    for (i, supply) in SUPPLY.iter().enumerate() {
        let shipped_out: Expression = (0..WAREHOUSES.len())
            .map(|j| Expression::from(ship[i][j]))
            .sum();
        model = model.with(constraint!(shipped_out <= *supply));
    }

    // Every warehouse is served in full.
    for (j, demand) in DEMAND.iter().enumerate() {
        let shipped_in: Expression = (0..PLANTS.len())
            .map(|i| Expression::from(ship[i][j]))
            .sum();
        model = model.with(constraint!(shipped_in >= *demand));
    }

    let solution = model
        .solve()
        .expect("supply covers demand, so the model is feasible");

    let moved: Vec<Vec<f64>> = ship
        .iter()
        .map(|row| row.iter().map(|&v| solution.value(v)).collect())
        .collect();

    println!("shipments");
    for (i, plant) in PLANTS.iter().enumerate() {
        for (j, warehouse) in WAREHOUSES.iter().enumerate() {
            if moved[i][j] > 1e-6 {
                let route = format!("{plant} -> {warehouse}");
                println!("  {route:<22}{:>10.2}", moved[i][j]);
            }
        }
    }
    println!("plant output");
    for (i, plant) in PLANTS.iter().enumerate() {
        let out: f64 = moved[i].iter().sum();
        println!("  {plant:<22}{out:>10.2} of {:.0} available", SUPPLY[i]);
    }
    let total: f64 = (0..PLANTS.len())
        .flat_map(|i| (0..WAREHOUSES.len()).map(move |j| (i, j)))
        .map(|(i, j)| COST[i][j] * moved[i][j])
        .sum();
    println!("cost");
    println!("  {:<22}{total:>10.2}", "total shipping");

    // The example is also its own check: every warehouse is served, no plant
    // over-ships, and nothing travels backwards.
    for (j, demand) in DEMAND.iter().enumerate() {
        let received: f64 = (0..PLANTS.len()).map(|i| moved[i][j]).sum();
        assert!(
            received >= demand - 1e-4,
            "{} short: {received}",
            WAREHOUSES[j]
        );
    }
    for (i, supply) in SUPPLY.iter().enumerate() {
        let sent: f64 = moved[i].iter().sum();
        assert!(sent <= supply + 1e-4, "{} over-ships: {sent}", PLANTS[i]);
    }
}
