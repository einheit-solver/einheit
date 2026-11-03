//! **Plugins** — shared libraries that add parts to einheit, selected by name at run time.
//!
//! This crate is re-exported by the `einheit` crate as `einheit::plugin`.
//!
//! A plugin is a library built against the plugin C ABI ([`einheit_plugin_sdk::abi`]); in Rust it is
//! written with [`einheit_plugin_sdk`]. It has a name, a version, the settings it declares, and
//! its items: an LP backend that replaces the whole solve, an observer that watches a solve, or a
//! controller that may stop one. [`Registry::load`] loads a plugin library; loading makes its
//! items available, and nothing runs until a caller selects one by name.
//!
//! A plugin's item is named `<plugin>.<item>`. einheit's own parts are the plugin `einheit` and
//! enter the registry through the same function tables, but are named without the plugin: the
//! built-in simplex is the backend `simplex`, and no plugin may take one of their names. A name
//! without a dot names einheit's own item of that name, or otherwise the item of that kind and
//! name when exactly one plugin has it.
//!
//! ```
//! use einheit::lp::{Options, Progress, Sense, Status};
//! use einheit::model::LpBuilder;
//! use einheit::plugin::Registry;
//! use einheit_plugin_sdk::{Observer, Plugin};
//!
//! struct Quiet;
//! impl Observer for Quiet {
//!     fn on_progress(&self, _p: &einheit_plugin_sdk::Progress) {}
//! }
//!
//! fn counting() -> Plugin {
//!     Plugin::new("counting", "0.1.0").observer("reports", |_config| Ok(Quiet))
//! }
//! einheit_plugin_sdk::plugin_entry!(fn entry = counting);
//!
//! let registry = Registry::builtin().with(entry()).unwrap();
//! let mut b = LpBuilder::new();
//! b.sense(Sense::Maximize);
//! let x = b.add_var("x", 1.0, 0.0, 4.0);
//! b.add_constraint("c", &[(x, 1.0)], f64::NEG_INFINITY, 3.0);
//! let lp = b.build().unwrap();
//!
//! let callbacks = registry.callbacks(&["counting.reports"], &[]).unwrap();
//! let options = Options { callbacks, ..Options::default() };
//! let solved = registry.solve("simplex", &lp, &options).unwrap();
//! assert_eq!(solved.solution.status, Status::Optimal);
//! assert_eq!(solved.backend, "simplex");
//! ```

mod abi;
mod builtin;
mod config;
mod name;
mod registry;
#[cfg(feature = "tracing")]
mod tracing_observer;

pub use abi::with_lp_raw as with_lp_view;
pub use builtin::{lp_from_view, write_solution};
pub use config::{PluginConfig, SettingKind, SettingSpec, Value};
pub use einheit_plugin_sdk as sdk;
pub use einheit_plugin_sdk::discover;
pub use name::{Kind, RegistryError};
pub use registry::{
    ForeignItem, PLUGIN_PATH_VAR, PluginInfo, Registry, Solved, libraries, plugin_path_var,
};
#[cfg(feature = "tracing")]
pub use tracing_observer::TracingObserver;

/// The crate version, which is also the version of einheit's own plugin, `einheit`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
