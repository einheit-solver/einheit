//! # Einheit
//!
//! The **umbrella crate** and the supported entry point to Einheit. [`solve`] solves any model:
//! by the simplex when it is an LP, by branch and bound when it has integer columns. The engines
//! live in sibling crates and are re-exported here: [`einheit::lp`](lp), the sparse LP solver, and
//! `einheit::mip`, the branch-and-bound MILP solver. Each has its own `solve` for a caller who wants
//! that engine's options and result in full.
//!
//! **The MILP solver is a preview**: its interfaces and defaults may change between releases. It
//! sits behind the `mip` feature, on by default; a build without it is the LP solver alone, and
//! [`solve`] reports [`Status::Unsupported`] for a model with integer columns.
//!
//! It also owns the project's one command-line entrypoint, the `einheit` binary — see `cli`, built
//! with the default `cli` feature.
//!
//! The guides, the option reference and the API docs are at <https://docs.einheit.tech>.
//!
//! ## Solving a model
//!
//! ```
//! use einheit::{LpBuilder, Sense, Status};
//!
//! // maximize  3x + 2y   s.t.  x + y ≤ 4,  x + 3y ≤ 6,  x, y ≥ 0
//! let mut b = LpBuilder::new().named("demo");
//! b.sense(Sense::Maximize);
//! let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
//! let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
//! b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
//! b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
//! let model = b.build().unwrap();
//!
//! let sol = einheit::solve(&model);
//! assert_eq!(sol.status(), Status::Optimal);
//! assert!((sol.objective() - 12.0).abs() < 1e-6);
//! ```
//!
//! The same call solves a model with integer columns, by branch and bound with the components the
//! `einheit` command runs by default.
//!
//! ## Building a model
//!
//! There are three ways to get a model into the solver, all at the crate root (they live in the
//! `einheit-model` crate). All produce the same canonical [`Lp`], with integer columns marked in
//! [`Lp::col_type`].
//!
//! ### Parse from MPS
//!
//! The classic path for research instances (MIPLIB, Netlib):
//!
//! ```no_run
//! use einheit::mps;
//!
//! let text  = std::fs::read_to_string("afiro.mps").unwrap();
//! let model = mps::parse_mps(&text).unwrap();
//! let sol   = einheit::solve(&model);
//! println!("{}  obj = {}", sol.status().as_str(), sol.objective());
//! ```
//!
//! ### Parse from LP format
//!
//! The human-readable algebraic alternative to MPS (CPLEX / Gurobi LP format):
//!
//! ```no_run
//! use einheit::lp_format;
//!
//! let text  = std::fs::read_to_string("model.lp").unwrap();
//! let model = lp_format::parse_lp(&text).unwrap();
//! let sol   = einheit::solve(&model);
//! println!("{}  obj = {}", sol.status().as_str(), sol.objective());
//! ```
//!
//! ### Build in code with [`LpBuilder`]
//!
//! Each call to [`add_var`](LpBuilder::add_var) returns a [`VarRef`] you pass into
//! [`add_constraint`](LpBuilder::add_constraint). Constraints take `(lower, upper)` bounds so
//! every constraint kind is uniform: `(NEG_INFINITY, rhs)` for `≤`, `(rhs, INFINITY)` for `≥`,
//! `(rhs, rhs)` for `=`, and `(lo, hi)` for a ranged row. The example under
//! [Solving a model](#solving-a-model) builds one.
//!
//! ## Checking the result
//!
//! [`Solution`] carries a [`Status`], the objective and the point `x`. Match on the status before
//! reading the objective or `x` — they are `NaN` / empty when there is no point:
//!
//! ```
//! use einheit::LpBuilder;
//! use einheit::Status;
//!
//! let mut b = LpBuilder::new();
//! let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
//! b.add_constraint("c1", &[(x, 1.0)], 3.0, f64::INFINITY);
//! let model = b.build().unwrap();
//! let sol   = einheit::solve(&model);
//!
//! match sol.status() {
//!     Status::Optimal    => println!("obj = {}", sol.objective()),
//!     Status::Infeasible => println!("no feasible point"),
//!     Status::Unbounded  => println!("objective is unbounded"),
//!     other              => println!("stopped: {}", other.as_str()),
//! }
//! ```
//!
//! The engine's own result is there too: [`Solution::lp`] for the simplex's iterations and basis,
//! `Solution::mip` for branch and bound's nodes, dual bound and gap.
//!
//! ## Options
//!
//! [`solve_with`] takes [`Options`]: what both engines share (the time limit, solving the
//! relaxation) and a section per engine, [`lp::Options`] for the simplex — tolerances, the
//! iteration cap, the driver, presolve — and `mip::Options` for the search. [`solve`] is
//! [`solve_with`] under `Options::default()`.
//!
//! ```
//! use einheit::Options;
//! use einheit::lp::simplex::{Driver, PresolveMode};
//!
//! let mut opts = Options {
//!     time_limit: Some(60.0),
//!     ..Default::default()
//! };
//! opts.lp.driver = Driver::Dual;          // use the dual simplex
//! opts.lp.presolve = PresolveMode::Off;   // solve the raw model
//! ```

#[cfg(feature = "cli")]
pub mod cli;

#[cfg(feature = "form")]
pub mod form;

mod solve;
pub use solve::{Options, Solution, Solvable, Status, solve, solve_with};

/// Plugins — the [`einheit-plugin`](einheit_plugin) crate, re-exported as `einheit::plugin`: the
/// registry of LP backends, observers, controllers and other named parts a caller selects at run
/// time.
#[doc(inline)]
pub use einheit_plugin as plugin;

/// Einheit's MILP solver — the `einheit-mip` crate, re-exported as `einheit::mip`: branch and
/// bound over [`lp`]'s dual warm start, racing several searchers over one tree. **A preview**: its
/// interfaces and defaults may change between releases. Behind the `mip` feature.
#[cfg(feature = "mip")]
#[doc(inline)]
pub use einheit_mip as mip;

/// Einheit's LP solver — the [`einheit-lp`](einheit_lp) crate, re-exported as `einheit::lp` so it
/// is reachable through the umbrella. Solves the LP relaxation at every node of the racing search.
#[doc(inline)]
pub use einheit_lp as lp;

/// The model both solvers read and the ways to get one — the [`einheit-model`](einheit_model)
/// crate's readers, builder and model types at the umbrella's root. An LP and a MILP are the same
/// [`Lp`]; a column's [`VarType`] is what makes it integer.
pub use einheit_model::{
    BuildError, Lp, LpBuilder, LpError, MpsError, MpsFormat, Sense, VarRef, VarType, lp_format,
    mps, parse_lp, parse_mps,
};

/// The [`einheit-model`](einheit_model) crate, re-exported as `einheit::model` beside `einheit::lp`
/// and `einheit::mip`. Its readers and builder are also at the root above.
#[doc(inline)]
pub use einheit_model as model;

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

    #[cfg(feature = "mip")]
    #[test]
    fn mip_is_reexported() {
        // `einheit::mip` resolves to the einheit-mip crate's public API.
        assert_eq!(super::mip::Status::Optimal.as_str(), "optimal");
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
