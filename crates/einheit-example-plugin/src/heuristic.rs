//! The primal heuristic `round-down`: rounds an LP point's integer columns down and offers the
//! result.

use einheit_plugin_sdk::mip::{Ctx, Heuristic};
use einheit_plugin_sdk::{ColType, Error};

/// Rounds each integer column of the LP point down, within its bounds, and offers the point. On a
/// model whose rows are `<=` rows with nonnegative coefficients, such as a knapsack, the point is
/// feasible. einheit checks every offered point, so on another model an infeasible one is dropped.
#[derive(Debug, Clone, Copy)]
pub struct RoundDown;

impl Heuristic for RoundDown {
    fn run(&self, ctx: &Ctx<'_>, x: &[f64]) -> Result<(), Error> {
        let lp = ctx.lp();
        let mut point = x.to_vec();
        let mut objective = lp.obj_offset;
        for (j, v) in point.iter_mut().enumerate() {
            if lp.col_type[j] != ColType::Continuous {
                *v = (*v + 1e-9).floor().clamp(lp.col_lower[j], lp.col_upper[j]);
            }
            objective += lp.obj[j] * *v;
        }
        eprintln!("round-down: offering a point with objective {objective}");
        ctx.offer_point(&point)
    }
}
