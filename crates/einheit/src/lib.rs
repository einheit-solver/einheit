//! # Einheit
//!
//! The **umbrella crate**: solver components live in sibling crates
//! under `crates/` and are re-exported here so they share one public root — today that is
//! [`einheit::lp`](lp), Einheit's sparse LP solver.
//!
//! Mixed-integer support is in development and is not part of this crate or its release. It is
//! kept unwired from the umbrella because a published crate cannot depend on an unpublished one —
//! not even optionally, since crates.io rejects that too — and that is what lets the LP side ship
//! on its own schedule.
//!
//! It also owns the project's one command-line entrypoint, the `einheit` binary — see `cli`, built
//! with the default `cli` feature.
//!
//! The guides, the option reference and the API docs are at <https://docs.einheit.tech>.
//!
//! ## Building a model
//!
//! There are three ways to get an LP into the solver. All produce the same canonical [`lp::Lp`]
//! that [`lp::solve`] consumes.
//!
//! ### Parse from MPS
//!
//! The classic path for research instances (MIPLIB, Netlib):
//!
//! ```no_run
//! use einheit::lp::{mps, simplex};
//!
//! let text = std::fs::read_to_string("afiro.mps").unwrap();
//! let lp   = mps::parse_mps(&text).unwrap();
//! let sol  = simplex::solve(&lp, &Default::default());
//! println!("{:?}  obj = {}", sol.status, sol.objective);
//! ```
//!
//! ### Parse from LP format
//!
//! The human-readable algebraic alternative to MPS (CPLEX / Gurobi LP format):
//!
//! ```no_run
//! use einheit::lp::{lp_format, simplex};
//!
//! let text = std::fs::read_to_string("model.lp").unwrap();
//! let lp   = lp_format::parse_lp(&text).unwrap();
//! let sol  = simplex::solve(&lp, &Default::default());
//! println!("{:?}  obj = {}", sol.status, sol.objective);
//! ```
//!
//! ### Build in code with [`lp::LpBuilder`]
//!
//! Construct an LP programmatically — no file needed. Each call to
//! [`add_var`](lp::LpBuilder::add_var) returns a [`lp::VarRef`] you pass into
//! [`add_constraint`](lp::LpBuilder::add_constraint). Constraints take `(lower, upper)` bounds so
//! every constraint kind is uniform: `(NEG_INFINITY, rhs)` for `≤`, `(rhs, INFINITY)` for `≥`,
//! `(rhs, rhs)` for `=`, and `(lo, hi)` for a ranged row.
//!
//! ```
//! use einheit::lp::{LpBuilder, Sense, simplex, Status};
//!
//! // maximize  3x + 2y   s.t.  x + y ≤ 4,  x + 3y ≤ 6,  x, y ≥ 0
//! let mut b = LpBuilder::new().named("demo");
//! b.sense(Sense::Maximize);
//! let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
//! let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
//! b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
//! b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
//!
//! let lp  = b.build().unwrap();
//! let sol = simplex::solve(&lp, &Default::default());
//! assert_eq!(sol.status, Status::Optimal);
//! assert!((sol.objective - 12.0).abs() < 1e-6);
//! ```
//!
//! ## Checking the result
//!
//! [`lp::Solution`] carries a [`lp::Status`], the optimal objective, and the primal vector `x`.
//! Always match on `status` before reading `objective` or `x` — they are `NaN` / empty on
//! non-optimal outcomes:
//!
//! ```
//! use einheit::lp::{LpBuilder, simplex, Status};
//!
//! let mut b = LpBuilder::new();
//! let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
//! b.add_constraint("c1", &[(x, 1.0)], 3.0, f64::INFINITY);
//! let lp  = b.build().unwrap();
//! let sol = simplex::solve(&lp, &Default::default());
//!
//! match sol.status {
//!     Status::Optimal        => println!("obj = {}", sol.objective),
//!     Status::Infeasible     => println!("no feasible point"),
//!     Status::Unbounded      => println!("objective is unbounded"),
//!     Status::IterationLimit => println!("hit iteration cap"),
//! }
//! ```
//!
//! ## Options
//!
//! [`lp::simplex::Options`] controls tolerances, the iteration cap, driver choice (primal / dual),
//! and presolve. The defaults match HiGHS/SCIP tolerances (`1e-7`) and use tier-gated presolve:
//!
//! ```
//! use einheit::lp::simplex::{Driver, Options, PresolveMode};
//!
//! let opts = Options {
//!     driver:   Driver::Dual,          // use the dual simplex
//!     presolve: PresolveMode::Off,     // solve the raw model (A/B benchmarking, escape hatch)
//!     ..Default::default()
//! };
//! ```

#[cfg(feature = "cli")]
pub mod cli;

/// Plugins — the [`einheit-plugin`](einheit_plugin) crate, re-exported as `einheit::plugin`: the
/// registry of LP backends, observers, controllers and other named parts a caller selects at run
/// time.
#[doc(inline)]
pub use einheit_plugin as plugin;

/// Einheit's LP solver — the [`einheit-lp`](einheit_lp) crate, re-exported as `einheit::lp` so it
/// is reachable through the umbrella. Solves the LP relaxation at every node of the racing search.
#[doc(inline)]
pub use einheit_lp as lp;

/// The crate version, as reported by Cargo at build time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The source this build was compiled from (`git describe --tags --long --dirty --always`, or
/// `unknown`) and its full commit hash. [`VERSION`] is written once per release and so cannot tell
/// two builds of one release cycle apart; these can. Printed by `einheit --version` and exposed to
/// Python as `einheit.__build__` / `einheit.__build_commit__`.
pub use einheit_lp::{BUILD, BUILD_COMMIT};

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_reported() {
        assert!(!super::VERSION.is_empty());
    }

    #[test]
    fn the_build_stamp_is_the_lp_crates() {
        // One probe, one stamp: the umbrella never carries a second, possibly different, one.
        assert_eq!(super::BUILD, super::lp::BUILD);
        assert_eq!(super::BUILD_COMMIT, super::lp::BUILD_COMMIT);
        assert!(!super::BUILD.is_empty());
    }

    #[test]
    fn lp_is_reexported() {
        // `einheit::lp` resolves to the einheit-lp crate's public API.
        assert!(!super::lp::VERSION.is_empty());
    }
}

/// The README's examples, compiled and run as doctests.
///
/// A README is the first code a crates.io visitor sees and the last thing anything checks — it is
/// not compiled, so it can drift from the API for an entire release with nothing noticing. This
/// makes `cargo test` compile and run every ```rust block in it. `cfg(doctest)` keeps the file
/// out of the rendered documentation, where the crate's own docs already say all this.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
