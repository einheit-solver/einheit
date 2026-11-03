//! The plugin `greedy`: a knapsack oracle, `greedy.knapsack`, that takes items by value per unit
//! of weight while they fit. It is not exact, and says so: einheit checks its answer against the
//! structure's formulation and reports a feasible point.

use std::collections::HashMap;

use einheit_plugin_sdk::form::{Elem, FormItems, Oracle, OracleRequest, OracleResponse, PortValues};
use einheit_plugin_sdk::{Error, Plugin};

struct Greedy;

impl Oracle for Greedy {
    fn solve(&self, request: &OracleRequest) -> Result<OracleResponse, Error> {
        let inputs = &request.inputs;
        let items = inputs.set("items")?;
        let (value, weight) = (inputs.table("value")?, inputs.table("weight")?);
        let capacity = inputs.scalar("capacity")?;
        let bounds = request.ports.get("pick");
        let bound = |item: &Elem| bounds.and_then(|b| b.get(item)).copied().unwrap_or((0.0, 1.0));
        // Forced items first, then the rest by value per weight while they fit.
        let mut pick: HashMap<Elem, f64> = HashMap::new();
        let mut room = capacity;
        for item in items {
            if bound(item).0 > 0.5 {
                room -= weight.get(item).copied().unwrap_or(0.0);
                pick.insert(item.clone(), 1.0);
            }
        }
        if room < -1e-9 {
            return Ok(OracleResponse::infeasible("the forced items do not fit"));
        }
        let mut free: Vec<&Elem> = items
            .iter()
            .filter(|item| bound(item).0 <= 0.5 && bound(item).1 >= 0.5)
            .collect();
        let ratio = |item: &Elem| {
            let w = weight.get(item).copied().unwrap_or(0.0);
            let v = value.get(item).copied().unwrap_or(0.0);
            if w > 0.0 { v / w } else { f64::INFINITY }
        };
        free.sort_by(|a, b| ratio(b).total_cmp(&ratio(a)));
        for item in free {
            let w = weight.get(item).copied().unwrap_or(0.0);
            if w <= room + 1e-9 {
                room -= w;
                pick.insert(item.clone(), 1.0);
            }
        }
        let total: f64 = pick
            .keys()
            .map(|item| value.get(item).copied().unwrap_or(0.0))
            .sum();
        for item in items {
            pick.entry(item.clone()).or_insert(0.0);
        }
        let ports: PortValues = HashMap::from([
            ("pick".to_owned(), pick),
            ("total".to_owned(), HashMap::from([(Elem::unit(), total)])),
        ]);
        Ok(OracleResponse::optimal(ports))
    }
}

fn plugin() -> Plugin {
    Plugin::new("greedy", "0.1.0").form_oracle("knapsack", false, |_| Ok(Greedy))
}

einheit_plugin_sdk::export_plugin!(plugin);
