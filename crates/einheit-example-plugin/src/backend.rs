//! The LP backend `dantzig`: einheit's own simplex with Dantzig's rule for the dual pricer, run as
//! a whole backend.

use einheit::lp::simplex::solve;
use einheit::lp::{EdgeWeightMode, Options};
use einheit_plugin_sdk::{Error, LpBackend, LpView, SolutionOut, SolveCtx};

/// The built-in simplex with Dantzig's rule for the dual pricer, as a whole backend.
#[derive(Debug, Clone, Copy)]
pub struct DantzigSimplex;

impl LpBackend for DantzigSimplex {
    fn solve(
        &mut self,
        lp: &LpView<'_>,
        ctx: &SolveCtx<'_>,
        out: &mut SolutionOut<'_>,
    ) -> Result<(), Error> {
        let model = einheit::plugin::lp_from_view(lp);
        let defaults = Options::default();
        let options = Options {
            time_limit: ctx.time_limit(),
            max_iters: ctx.iteration_limit().unwrap_or(defaults.max_iters),
            edge_weight: EdgeWeightMode::DualDantzig,
            ..defaults
        };
        let solution = solve(&model, &options);
        einheit::plugin::write_solution(&solution, out)
    }
}
