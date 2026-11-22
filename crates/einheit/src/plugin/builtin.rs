//! einheit's own parts, as the plugin `einheit`. They are written with the plugin SDK and enter
//! the registry through the same C function tables as any plugin's.

use crate::lp::{Model, Options, Sense, Solution, Status, StopReason, VarType};
use einheit_plugin_sdk::{
    ColType, Error, LpBackend, LpView, Plugin, SolutionOut, SolveCtx, Status as SdkStatus,
    StopReason as SdkStop,
};

/// The name einheit's own parts register under.
pub(crate) const BUILTIN: &str = "einheit";

einheit_plugin_sdk::plugin_entry!(
    /// einheit's own plugin.
    pub(crate) fn entry = plugin
);

fn plugin() -> Plugin {
    let plugin = Plugin::new(BUILTIN, crate::plugin::VERSION)
        // The built-in simplex reads every einheit setting.
        .lp_backend("simplex", &["*"], |_| Ok(Simplex))
        // The dual simplex's own pricers. In this binary the registry hands them over as the
        // dual simplex's own types (`Registry::dual_pricer`); through the table they run the
        // textbook rules of the same name.
        .dual_pricer("steepest", |_| {
            Ok(TextbookPricer(crate::lp::DualSteepestEdge::default()))
        })
        .dual_pricer("devex", |_| {
            Ok(TextbookPricer(crate::lp::DualDevex::default()))
        })
        .dual_pricer("dantzig", |_| Ok(TextbookPricer(crate::lp::DualDantzig)));
    #[cfg(feature = "tracing")]
    let plugin = plugin.observer("tracing", |_| {
        Ok(crate::plugin::tracing_observer::TracingObserver)
    });
    plugin
}

/// A model built from a plugin's view of one: the arrays copied, every column and row named by
/// its index.
#[must_use]
pub fn lp_from_view(view: &LpView<'_>) -> Model {
    Model {
        name: view.name.to_owned(),
        sense: match view.sense {
            einheit_plugin_sdk::Sense::Minimize => Sense::Minimize,
            einheit_plugin_sdk::Sense::Maximize => Sense::Maximize,
        },
        obj: view.obj.to_vec(),
        obj_offset: view.obj_offset,
        col_ptr: view.col_ptr.to_vec(),
        row_idx: view.row_idx.to_vec(),
        val: view.val.to_vec(),
        col_lower: view.col_lower.to_vec(),
        col_upper: view.col_upper.to_vec(),
        row_lower: view.row_lower.to_vec(),
        row_upper: view.row_upper.to_vec(),
        col_type: view
            .col_type
            .iter()
            .map(|t| match t {
                ColType::Continuous => VarType::Continuous,
                ColType::Integer => VarType::Integer,
                ColType::Binary => VarType::Binary,
            })
            .collect(),
        col_names: (0..view.n_cols).map(|j| format!("c{j}")).collect(),
        row_names: (0..view.n_rows).map(|i| format!("r{i}")).collect(),
    }
}

/// Write `solution` through a plugin's sink, as a backend in a loaded library does: the status,
/// the objective and the iterations, and for an optimal solve the point and, when they are the
/// model's own (not a presolved model's), the row duals.
pub fn write_solution(solution: &Solution, out: &mut SolutionOut<'_>) -> Result<(), Error> {
    let status = match solution.status {
        Status::Optimal => SdkStatus::Optimal,
        Status::Infeasible => SdkStatus::Infeasible,
        Status::Unbounded => SdkStatus::Unbounded,
        Status::IterationLimit => SdkStatus::Stopped,
    };
    let stop = match solution.stop_reason {
        StopReason::Concluded => SdkStop::Concluded,
        StopReason::IterationCap => SdkStop::IterationLimit,
        StopReason::TimeLimit => SdkStop::TimeLimit,
        StopReason::Stopped => SdkStop::Controller,
        StopReason::SingularBasis | StopReason::InfeasiblePoint | StopReason::RefactorChurn => {
            SdkStop::Numerical
        }
        _ => SdkStop::Other,
    };
    out.set_status(status, stop);
    out.set_objective(solution.objective);
    out.set_iterations(solution.iters);
    if solution.status == Status::Optimal {
        out.set_x(&solution.x)?;
        // A solve under presolve keeps the duals of the reduced model; only the model's own rows'
        // duals are passed on.
        if solution.row_duals.len() == out.n_rows() {
            out.set_row_duals(&solution.row_duals)?;
        }
    }
    Ok(())
}

/// One of the dual simplex's own pricers behind the SDK's interface.
struct TextbookPricer<P>(P);

impl<P: crate::lp::DualPricer> einheit_plugin_sdk::DualPricer for TextbookPricer<P> {
    fn requests(&self) -> einheit_plugin_sdk::PricerRequests {
        einheit_plugin_sdk::PricerRequests {
            tau: self.0.requests().tau,
        }
    }

    fn start(&mut self, rows: usize) {
        self.0.start(rows);
    }

    fn resume(&mut self, rows: usize, same_basis: bool) {
        self.0.resume(rows, same_basis);
    }

    fn phase_start(&mut self, phase: einheit_plugin_sdk::Phase) {
        self.0.phase_start(match phase {
            einheit_plugin_sdk::Phase::DualPhase1 => crate::lp::DualPricerPhase::Phase1,
            _ => crate::lp::DualPricerPhase::Phase2,
        });
    }

    fn refactorized(&mut self) {
        self.0.refactorized();
    }

    fn choose_leaving(&mut self, infeasibility: &[f64]) -> Option<usize> {
        self.0
            .choose_leaving(&crate::lp::LeavingView { infeasibility })
    }

    fn update(&mut self, pivot: &einheit_plugin_sdk::DualPivot<'_>) {
        self.0.update(&crate::lp::DualPivot {
            row: pivot.row,
            column: pivot.column,
            rho_norm2: pivot.rho_norm2,
            tau: pivot.tau,
        });
    }
}

/// The built-in simplex, `simplex`: [`crate::lp::solve`] under the run's options.
struct Simplex;

impl LpBackend for Simplex {
    fn solve(
        &mut self,
        lp: &LpView<'_>,
        ctx: &SolveCtx<'_>,
        out: &mut SolutionOut<'_>,
    ) -> Result<(), Error> {
        // In this binary the registry hands over its own model and options; a view from anywhere
        // else is copied into a model of our own, with the context's limits.
        let owned_lp;
        let model = if let Some(native) = crate::plugin::abi::native_lp(lp) {
            native
        } else {
            owned_lp = lp_from_view(lp);
            &owned_lp
        };
        let owned_options;
        let options = if let Some(native) = crate::plugin::abi::native_options(ctx) {
            native
        } else {
            let defaults = Options::default();
            owned_options = Options {
                time_limit: ctx.time_limit(),
                max_iters: ctx.iteration_limit().unwrap_or(defaults.max_iters),
                ..defaults
            };
            &owned_options
        };
        let solution = crate::lp::solve(model, options);
        match crate::plugin::abi::put_native(out, solution) {
            None => Ok(()),
            Some(solution) => write_solution(&solution, out),
        }
    }
}
