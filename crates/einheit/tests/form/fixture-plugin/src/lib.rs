//! The plugin `acme`: a knapsack oracle, `acme.knapsack_dp`, that solves a small knapsack by trying
//! every subset of the items its port bounds leave free. It declares itself exact; einheit, which
//! trusts only its own oracles as proofs, takes its answer as a feasible point.

use std::collections::HashMap;

use einheit_plugin_sdk::form::{Elem, FormItems, Oracle, OracleRequest, OracleResponse, PortValues};
use einheit_plugin_sdk::{Error, Plugin};

struct Knapsack;

impl Oracle for Knapsack {
    fn solve(&self, request: &OracleRequest) -> Result<OracleResponse, Error> {
        let inputs = &request.inputs;
        let items = inputs.set("items")?;
        let (value, weight) = (inputs.table("value")?, inputs.table("weight")?);
        let capacity = inputs.scalar("capacity")?;
        if items.len() > 20 {
            return Ok(OracleResponse::inapplicable("more than 20 items"));
        }
        let bounds = request.ports.get("pick");
        let fixed = |item: &Elem| bounds.and_then(|b| b.get(item)).copied();
        let mut best: Option<(f64, u32)> = None;
        for subset in 0u32..(1 << items.len()) {
            let mut fits = true;
            let (mut v, mut w) = (0.0, 0.0);
            for (k, item) in items.iter().enumerate() {
                let take = subset >> k & 1 == 1;
                let x = if take { 1.0 } else { 0.0 };
                if let Some((lo, hi)) = fixed(item)
                    && (x < lo - 1e-9 || x > hi + 1e-9)
                {
                    fits = false;
                }
                if take {
                    v += value.get(item).copied().unwrap_or(0.0);
                    w += weight.get(item).copied().unwrap_or(0.0);
                }
            }
            if fits && w <= capacity + 1e-9 && best.is_none_or(|(b, _)| v > b) {
                best = Some((v, subset));
            }
        }
        let Some((total, subset)) = best else {
            return Ok(OracleResponse::infeasible("no subset respects the bounds"));
        };
        let pick: HashMap<Elem, f64> = items
            .iter()
            .enumerate()
            .map(|(k, item)| (item.clone(), f64::from(subset >> k & 1)))
            .collect();
        let ports: PortValues = HashMap::from([
            ("pick".to_owned(), pick),
            ("total".to_owned(), HashMap::from([(Elem::unit(), total)])),
        ]);
        Ok(OracleResponse::optimal(ports))
    }
}

fn plugin() -> Plugin {
    Plugin::new("acme", "0.1.0").form_oracle("knapsack_dp", true, |_| Ok(Knapsack))
}

einheit_plugin_sdk::export_plugin!(plugin);
