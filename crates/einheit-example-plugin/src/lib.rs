//! An example Einheit plugin: an LP backend, an observer, and a controller with a setting.
//!
//! `einheit plugin add` expects a plugin crate to export `pub fn plugin() -> impl Plugin`; this
//! crate's is [`plugin`].

use std::sync::Arc;

use einheit::lp::simplex::{Carry, SeatFns, WithDualPricer, solve_as};
use einheit::lp::{Control, Controller, DualDantzig, Lp, Progress, Solution};
use einheit::plugin::{
    LpBackend, Plugin, PluginConfig, Registrar, SettingKind, SettingSpec, SolveCtx, Value,
};

/// The plugin value `einheit plugin add` registers.
#[must_use]
pub fn plugin() -> ExamplePlugin {
    ExamplePlugin
}

/// The example plugin.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExamplePlugin;

impl Plugin for ExamplePlugin {
    fn name(&self) -> &'static str {
        "einheit-example-plugin"
    }

    fn version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    fn register(&self, r: &mut Registrar<'_>) {
        r.lp_backend("dantzig", |_config| Box::new(DantzigSimplex));
        // The same rule as a seat: the built-in simplex with Dantzig's dual pricer, every other
        // seat still chosen by the settings.
        r.seat("dantzig-pricer", SeatFns::dual_pricer::<DualDantzig>());
        r.observer("log", |_config| {
            Arc::new(|p: &Progress| {
                eprintln!(
                    "[example] {:>8} pivots  {}  {:?}",
                    p.iters, p.phase, p.event
                );
            })
        });
        r.controller("pivot-budget", |config| {
            Arc::new(PivotBudget {
                max_pivots: max_pivots(config),
            })
        });
        r.setting(SettingSpec::new(
            "max_pivots",
            SettingKind::Int,
            Value::Int(10_000),
            "The pivot count after which `pivot-budget` stops a solve.",
        ));
    }
}

/// The built-in simplex with Dantzig's rule for the dual pricer, as a whole backend.
#[derive(Debug, Clone, Copy)]
pub struct DantzigSimplex;

impl LpBackend for DantzigSimplex {
    fn solve(&mut self, lp: &Lp, ctx: &SolveCtx<'_>) -> Solution {
        solve_as::<WithDualPricer<Carry, DualDantzig>>(lp, ctx.options)
    }
}

/// Stops a solve once it has taken `max_pivots` pivots, checked at each progress report.
#[derive(Debug, Clone, Copy)]
pub struct PivotBudget {
    max_pivots: u64,
}

impl Controller for PivotBudget {
    fn name(&self) -> &str {
        "einheit-example-plugin.pivot-budget"
    }

    fn poll(&self, progress: &Progress) -> Control {
        if progress.iters >= self.max_pivots {
            Control::Stop
        } else {
            Control::Continue
        }
    }
}

/// `max_pivots` from the plugin's settings; a negative value counts as zero.
fn max_pivots(config: &PluginConfig) -> u64 {
    match config.get("max_pivots") {
        Some(Value::Int(n)) => u64::try_from(*n).unwrap_or(0),
        _ => 10_000,
    }
}
