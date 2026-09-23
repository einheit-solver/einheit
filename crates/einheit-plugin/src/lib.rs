//! **Plugins** — crates that add solver parts to einheit, selected by name at run time.
//!
//! This crate is re-exported by the `einheit` crate as `einheit::plugin`.
//!
//! A plugin is a value implementing [`Plugin`]. Its [`register`](Plugin::register) method adds
//! named items to a [`Registrar`]: an [`LpBackend`] that replaces the whole LP solve, an
//! [`Observer`](einheit_lp::Observer) or a [`Controller`](einheit_lp::Controller), or an item of a
//! kind another crate defines ([`Registrar::extension`]). Registering an item only makes it
//! available; nothing runs until a caller selects it by name.
//!
//! Every item is named `<plugin>.<item>`, where `<plugin>` is the plugin's name (by convention its
//! crate name). einheit's own parts register the same way, as the plugin `einheit`: the built-in
//! simplex is the backend `einheit.simplex`. A name without a dot is accepted when exactly one
//! plugin has an item of that kind with that name.
//!
//! ```
//! use einheit_lp::{LpBuilder, Options, Progress, Sense, Status};
//! use einheit_plugin::{Plugin, Registrar, Registry};
//! use std::sync::Arc;
//!
//! struct Counting;
//!
//! impl Plugin for Counting {
//!     fn name(&self) -> &'static str { "counting" }
//!     fn version(&self) -> &'static str { "0.1.0" }
//!     fn register(&self, r: &mut Registrar<'_>) {
//!         r.observer("reports", |_config| Arc::new(|_p: &Progress| {}));
//!     }
//! }
//!
//! let registry = Registry::builtin().with(Counting).unwrap();
//! let mut b = LpBuilder::new();
//! b.sense(Sense::Maximize);
//! let x = b.add_var("x", 1.0, 0.0, 4.0);
//! b.add_constraint("c", &[(x, 1.0)], f64::NEG_INFINITY, 3.0);
//! let lp = b.build().unwrap();
//!
//! let callbacks = registry.callbacks(&["counting.reports"], &[]).unwrap();
//! let options = Options { callbacks, ..Options::default() };
//! let solved = registry.solve("einheit.simplex", &lp, &options).unwrap();
//! assert_eq!(solved.solution.status, Status::Optimal);
//! assert_eq!(solved.backend, "einheit.simplex");
//! ```

mod backend;
mod config;
mod name;
mod registry;
#[cfg(feature = "tracing")]
mod tracing_observer;

pub use backend::{LpBackend, SimplexBackend, SolveCtx, Solved, WarmResolve};
pub use config::{PluginConfig, SettingKind, SettingSpec, Value};
pub use name::{Kind, RegistryError};
pub use registry::{Plugin, PluginInfo, Registrar, Registry};
#[cfg(feature = "tracing")]
pub use tracing_observer::TracingObserver;

/// The crate version, which is also the version of einheit's own plugin, `einheit`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
