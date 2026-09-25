//! # lp einheit
//!
//! Einheit's own sparse LP solver — the workhorse that solves the
//! [LP relaxation](https://en.wikipedia.org/wiki/Linear_programming_relaxation) at every node of
//! the racing search. The guides and the option reference are at <https://docs.einheit.tech>.
//!
//! A primal and dual simplex over a sparse LU factorization, with presolve, warm start, and
//! steepest-edge pricing.
//!
//! ## Shape of the API
//!
//! **Model construction** — three interchangeable paths, all producing the same [`Lp`]:
//!
//! - [`mps::parse_mps`] — parse an MPS file (MIPLIB / Netlib format) into an [`Lp`].
//! - [`lp_format::parse_lp`] — parse a CPLEX / Gurobi LP-format file into an [`Lp`].
//! - [`LpBuilder`] — build an [`Lp`] in code with `add_var` / `add_constraint` / `build`.
//!
//! **Solve**:
//!
//! - [`simplex::solve`] — solve an [`Lp`] with the shipped composition, returning a [`Solution`].
//! - [`simplex::Options`] — tolerances, iteration cap, driver (primal / dual), presolve toggle.
//! - [`simplex::solve_as`] — solve with a strategy composition named as a type: the shipped
//!   [`simplex::Carry`] with any of its nine seats overridden through the `With*` adapters, so a
//!   strategy of your own can take a seat.
//!
//! ### Quick start (builder)
//!
//! ```
//! use einheit_lp::{LpBuilder, Sense, simplex, Status};
//!
//! // maximize  3x + 2y   s.t.  x + y ≤ 4,  x + 3y ≤ 6,  x, y ≥ 0
//! let mut b = LpBuilder::new();
//! b.sense(Sense::Maximize);
//! let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
//! let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
//! b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
//! b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
//! let lp  = b.build().unwrap();
//! let sol = simplex::solve(&lp, &Default::default());
//! assert_eq!(sol.status, Status::Optimal);
//! assert!((sol.objective - 12.0).abs() < 1e-6);
//! ```
//!
//! ### Quick start (MPS)
//!
//! ```no_run
//! use einheit_lp::{mps, simplex};
//!
//! let lp = mps::parse_mps(&std::fs::read_to_string("afiro.mps").unwrap()).unwrap();
//! let sol = simplex::solve(&lp, &Default::default());
//! println!("{:?} {}", sol.status, sol.objective);
//! ```

pub mod adaptive;
pub mod basis;
pub mod builder;
/// Firing canaries proving a default-off code path ran (measurement only, `stats`-gated).
#[cfg(feature = "stats")]
pub mod canary;
pub mod compensated;
pub mod dual_phase1;
pub mod dual_pricing;
pub mod dual_ratio_test;
pub mod fingerprint;
pub mod lp_format;
pub mod model;
pub mod mps;
pub mod orchestrator;
pub mod presolve;
pub mod pricing;
pub mod ratio_test;
pub mod scaling;
pub mod simplex;
pub mod solution;
pub mod unchecked;

pub use basis::{Basis, DenseInverse, SparseLu, SparseVec};
pub use builder::{BuildError, LpBuilder, VarRef};
pub use dual_phase1::{BoundFlipPhase1, CostShiftPhase1, DualPhase1};
pub use dual_pricing::{DualDantzig, DualDevex, DualPricer, DualSteepestEdge};
pub use dual_ratio_test::{DualBfrtRatio, DualBfrtScreenedRatio, DualRatioTest, DualTextbookRatio};
pub use fingerprint::{fnv1a_f64s, fnv1a_usizes};
pub use lp_format::{LpError, parse_lp};
pub use model::{Lp, Sense, VarType};
pub use orchestrator::{Runtime, Serial, SerialRuntime, SolveOrchestrator};
pub use presolve::{
    DefaultPresolve, IdentityPresolve, ImpliedLayer, PresolveResult, PresolveStats, PresolveStatus,
    Presolver, Reductions,
};
pub use pricing::{Dantzig, Devex, Pricing};
pub use ratio_test::{Expand, Harris, RatioTest, Standard};
pub use scaling::{GeometricMean, Scaler, Scaling};
pub use simplex::{
    Callbacks, Carry, Composition, Control, Controller, Driver, EdgeWeightMode, LpReopt, Observer,
    Options, PRESOLVE_AUTO_ROWS_THRESHOLD, PresolveMode, Progress, ProgressEvent, ProgressPhase,
    SearchEvent, SolveInfo, Strategy, WarmStart, WithBasis, WithDualPhase1, WithDualPricer,
    WithDualRatioTest, WithOrchestrator, WithPresolver, WithPricing, WithRatioTest, WithScaler,
    carry_composition, farkas_ray_is_valid, reoptimize, solve, solve_as, solve_with,
    solve_with_presolve, solve_with_pricing, solve_with_ratio_test, solve_with_scaler,
};
pub use solution::{BasisStatus, PhaseBreakdown, PhaseStats, Solution, Status, StopReason};
pub use unchecked::IndexUnchecked;

/// The crate version, as reported by Cargo at build time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The source this build was compiled from: `git describe --tags --long --dirty --always` of the
/// checkout at build time (for example `v0.5.0-rc.1-0-g707fb4d4`), or `unknown` when the crate
/// was built outside a git checkout. [`VERSION`] is written once per release, so during a release
/// cycle every commit reports the same number; this is what tells two builds apart. `-dirty` at
/// the end means the tree had uncommitted changes to tracked files.
pub const BUILD: &str = env!("EINHEIT_BUILD_DESCRIBE");

/// The full commit hash of the tree this build was compiled from, or `unknown` outside a git
/// checkout. The machine-comparable half of [`BUILD`].
pub const BUILD_COMMIT: &str = env!("EINHEIT_BUILD_COMMIT");

#[cfg(test)]
mod build_stamp_tests {
    use super::{BUILD, BUILD_COMMIT};

    #[test]
    fn the_stamp_is_a_describe_string_or_unknown() {
        assert!(!BUILD.is_empty());
        // A describe string ends in the abbreviated commit (`-g<hex>`), optionally `-dirty`, or is
        // the bare abbreviated commit when no tag is reachable; `unknown` is the only other value.
        let core = BUILD.strip_suffix("-dirty").unwrap_or(BUILD);
        let hex_tail = core.rsplit("-g").next().unwrap_or(core);
        assert!(
            BUILD == "unknown" || hex_tail.chars().all(|c| c.is_ascii_hexdigit()),
            "unexpected build stamp {BUILD:?}"
        );
    }

    #[test]
    fn the_commit_is_forty_hex_digits_or_unknown() {
        assert!(
            BUILD_COMMIT == "unknown"
                || (BUILD_COMMIT.len() == 40
                    && BUILD_COMMIT.chars().all(|c| c.is_ascii_hexdigit())),
            "unexpected build commit {BUILD_COMMIT:?}"
        );
    }

    #[test]
    fn the_two_halves_describe_one_tree() {
        // Both come from the same `git` probe in build.rs, so either both are known or neither is.
        assert_eq!(BUILD == "unknown", BUILD_COMMIT == "unknown");
        if BUILD_COMMIT != "unknown" {
            let core = BUILD.strip_suffix("-dirty").unwrap_or(BUILD);
            let short = core.rsplit("-g").next().unwrap_or(core);
            assert!(
                BUILD_COMMIT.starts_with(short),
                "{BUILD:?} is not a describe of {BUILD_COMMIT}"
            );
        }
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
