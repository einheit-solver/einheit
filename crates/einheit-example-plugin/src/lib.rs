//! An example Einheit plugin with an item of nine kinds: an LP backend, a dual pricer, a primal
//! pricer, a ratio test, an observer, a controller with a setting, and the MILP search's brancher,
//! primal heuristic and cut separator.
//!
//! Built as a `cdylib`, this crate is a plugin library: `einheit` loads it from a plugin path and
//! finds the plugin through the `einheit_plugin_entry` function [`export_plugin!`] defines.
//!
//! [`export_plugin!`]: einheit_plugin_sdk::export_plugin

mod backend;
mod brancher;
mod controller;
mod heuristic;
mod observer;
mod pricer;
mod primal;
mod separator;

pub use backend::DantzigSimplex;
pub use brancher::MaxCost;
pub use controller::PivotBudget;
pub use heuristic::RoundDown;
pub use observer::Log;
pub use pricer::SteepestEdge;
pub use primal::{Devex, Textbook};
pub use separator::Cover;

use einheit_plugin_sdk::mip::{AtRoot, MipItems};
use einheit_plugin_sdk::{Plugin, Setting};

/// The plugin: its name and its items. A setting belongs to the item added just before it.
#[must_use]
pub fn plugin() -> Plugin {
    Plugin::new("einheit-example-plugin", env!("CARGO_PKG_VERSION"))
        .lp_backend("dantzig", &[], |_| Ok(DantzigSimplex))
        .dual_pricer("steepest-edge", |_| Ok(SteepestEdge::default()))
        .primal_pricer("devex", |_| Ok(Devex::default()))
        .ratio_test("textbook", |_| Ok(Textbook))
        .observer("log", |_| Ok(Log))
        .controller("pivot-budget", |config| Ok(PivotBudget::new(config)))
        .setting(Setting::int(
            "max_pivots",
            10_000,
            "The pivot count after which `pivot-budget` stops a solve.",
        ))
        .mip_brancher("max-cost", |config| Ok(MaxCost::new(config)))
        .setting(Setting::bool(
            "log",
            false,
            "Print each branching decision to standard error.",
        ))
        // At the root, after the cut loop; never at a node.
        .mip_heuristic("round-down", AtRoot::Inline, 0, |_| Ok(RoundDown))
        // At the root only.
        .mip_separator("cover", 0, |_| Ok(Cover))
}

einheit_plugin_sdk::export_plugin!(plugin);
