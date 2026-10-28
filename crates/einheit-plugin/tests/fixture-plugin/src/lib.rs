//! A plugin library for the registry's load tests: a backend that writes `x_j = upper_j`, an
//! observer that does nothing, and a controller that stops at a set iteration; the backend and
//! the controller each declare a setting.

use einheit_plugin_sdk::{
    Config, Control, Controller, Error, LpBackend, LpView, Observer, Plugin, Progress, Setting,
    SolutionOut, SolveCtx, Status, StopReason,
};

/// Writes every column at its upper bound, after one progress report.
struct Upper;

impl LpBackend for Upper {
    fn solve(
        &mut self,
        lp: &LpView<'_>,
        ctx: &SolveCtx<'_>,
        out: &mut SolutionOut<'_>,
    ) -> Result<(), Error> {
        let x: Vec<f64> = lp.col_upper.to_vec();
        let objective = lp.obj_offset + lp.obj.iter().zip(&x).map(|(c, v)| c * v).sum::<f64>();
        let report = Progress {
            phase: einheit_plugin_sdk::Phase::Other,
            event: einheit_plugin_sdk::ProgressEvent::Periodic,
            iterations: 1,
            objective,
            primal_infeasibility: 0.0,
            dual_infeasibility: 0.0,
            elapsed: 0.0,
        };
        if ctx.report(&report) == Control::Stop {
            out.set_status(Status::Stopped, StopReason::Controller);
            return Ok(());
        }
        out.set_x(&x)?;
        out.set_objective(objective);
        out.set_iterations(1);
        out.set_status(Status::Optimal, StopReason::Concluded);
        Ok(())
    }
}

/// Fails every solve, to test that a backend's error reaches the caller.
struct Broken;

impl LpBackend for Broken {
    fn solve(
        &mut self,
        _: &LpView<'_>,
        _: &SolveCtx<'_>,
        _: &mut SolutionOut<'_>,
    ) -> Result<(), Error> {
        Err("the fixture backend always fails".into())
    }
}

struct Quiet;
impl Observer for Quiet {}

struct StopAt(u64);

impl Controller for StopAt {
    fn poll(&self, p: &Progress) -> Control {
        if p.iterations >= self.0 {
            Control::Stop
        } else {
            Control::Continue
        }
    }
}

fn stop_at(config: &Config) -> u64 {
    u64::try_from(config.int("stop_at").unwrap_or(i64::MAX)).unwrap_or(0)
}

fn plugin() -> Plugin {
    Plugin::new("fixture", "0.1.0")
        .lp_backend("upper", &[], |_| Ok(Upper))
        .setting(Setting::choice("mode", &["a", "b"], "a", "A choice."))
        .lp_backend("broken", &[], |_| Ok(Broken))
        .observer("quiet", |_| Ok(Quiet))
        .controller("stop", |c| Ok(StopAt(stop_at(c))))
        .setting(Setting::int(
            "stop_at",
            1_000_000,
            "Stop at this iteration.",
        ))
}

einheit_plugin_sdk::export_plugin!(plugin);
