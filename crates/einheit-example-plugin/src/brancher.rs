//! The brancher `max-cost`: branches on the fractional column with the largest objective
//! coefficient, and can log each decision.

use einheit_plugin_sdk::mip::{Branch, Brancher, Ctx, Node};
use einheit_plugin_sdk::{Config, Error};

/// Branches on the fractional integer column whose objective coefficient is largest in absolute
/// value. With its setting `log`, it prints each decision to standard error.
#[derive(Debug, Clone, Copy)]
pub struct MaxCost {
    log: bool,
}

impl MaxCost {
    /// The brancher with `log` from its settings.
    #[must_use]
    pub fn new(config: &Config) -> Self {
        Self {
            log: config.bool("log").unwrap_or(false),
        }
    }
}

impl Brancher for MaxCost {
    fn branch(&mut self, ctx: &Ctx<'_>, node: &Node<'_>) -> Result<Branch, Error> {
        let lp = ctx.lp();
        let mut best: Option<usize> = None;
        for (j, &v) in node.x.iter().enumerate() {
            let fractional = (v - v.round()).abs() > node.int_tol;
            let integer = lp.col_type[j] != einheit_plugin_sdk::ColType::Continuous;
            if integer && fractional && best.is_none_or(|b| lp.obj[j].abs() > lp.obj[b].abs()) {
                best = Some(j);
            }
        }
        let Some(col) = best else {
            return Ok(Branch::Default);
        };
        if self.log {
            eprintln!(
                "max-cost: depth {}, branch on column {col} at {:.4}",
                node.depth, node.x[col]
            );
        }
        Ok(Branch::On {
            col,
            value: node.x[col],
        })
    }
}
