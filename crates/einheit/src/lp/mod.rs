//! # `einheit::lp` — the LP solver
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
//! **Model construction** lives in [`crate::model`], which this module re-exports [`Model`],
//! [`Sense`] and [`VarType`] from. Three interchangeable paths, all producing the same [`Model`]:
//!
//! - [`crate::model::mps::parse_mps`] — parse an MPS file (MIPLIB / Netlib format).
//! - [`crate::model::lp_format::parse_lp`] — parse a CPLEX / Gurobi LP-format file.
//! - [`crate::model::ModelBuilder`] — build a model in code with `add_var` / `add_constraint` /
//!   `build`.
//!
//! **Solve**:
//!
//! - [`simplex::solve`] — solve a [`Model`] with the shipped composition, returning a [`Solution`].
//! - [`simplex::Options`] — tolerances, iteration cap, driver (primal / dual), presolve toggle,
//!   and the run-time selectors that choose each strategy's component.
//!
//! ### Quick start (builder)
//!
//! ```
//! use einheit::lp::{Sense, simplex, Status};
//! use einheit::model::ModelBuilder;
//!
//! // maximize  3x + 2y   s.t.  x + y ≤ 4,  x + 3y ≤ 6,  x, y ≥ 0
//! let mut b = ModelBuilder::new();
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
//! use einheit::lp::simplex;
//! use einheit::model::mps;
//!
//! let lp = mps::parse_mps(&std::fs::read_to_string("afiro.mps").unwrap()).unwrap();
//! let sol = simplex::solve(&lp, &Default::default());
//! println!("{:?} {}", sol.status, sol.objective);
//! ```

pub mod adaptive;
pub mod basis;
/// Firing canaries proving a default-off code path ran (measurement only, `stats`-gated).
#[cfg(feature = "stats")]
pub mod canary;
pub mod compensated;
pub mod deadline;
pub mod dual_phase1;
pub mod dual_pricing;
pub mod dual_ratio_test;
// Only the CLI writes duals (`--solution-file`); without it the module would be dead code.
#[cfg(any(test, feature = "cli"))]
pub(crate) mod duals;
#[cfg(feature = "exact")]
pub mod exact;
pub mod fingerprint;
pub mod ipm;
pub mod orchestrator;
pub mod presolve;
pub mod pricing;
pub mod ratio_test;
pub mod scaling;
pub mod simplex;
pub mod solution;
pub mod unchecked;

pub use basis::{Basis, DenseInverse, SparseLu, SparseVec};
pub use dual_phase1::{BoundFlipPhase1, CostShiftPhase1, DualPhase1};
pub use dual_pricing::{
    DualDantzig, DualDevex, DualPivot, DualPricer, DualPricerFactory, DualPricerPhase,
    DualPricerRequests, DualSteepestEdge, LeavingView, LoopRule,
};
pub use dual_ratio_test::{DualBfrtRatio, DualBfrtScreenedRatio, DualRatioTest, DualTextbookRatio};
pub use fingerprint::{fnv1a_f64s, fnv1a_usizes};
// The model the simplex solves, re-exported because every solve signature names it. The parsers and
// the builder are not: they belong to `crate::model`, and `einheit` re-exports them at its root.
pub use crate::model::{Model, Sense, VarType};
pub use orchestrator::{Runtime, Serial, SerialRuntime, SolveOrchestrator};
pub use presolve::{
    DefaultPresolve, IdentityPresolve, ImpliedLayer, PresolveResult, PresolveStats, PresolveStatus,
    Presolver, Reductions,
};
pub use pricing::{Dantzig, Devex, Pricing, PrimalPricerFactory};
pub use ratio_test::{Expand, Harris, RatioTest, RatioTestFactory, Standard};
pub use scaling::{GeometricMean, Scaler, Scaling};
pub use simplex::{
    Callbacks, Control, Controller, Driver, EdgeWeightMode, LpReopt, Observer, Options,
    PRESOLVE_AUTO_ROWS_THRESHOLD, PresolveMode, PrimalRatioTest, Progress, ProgressEvent,
    ProgressPhase, SearchEvent, SolveInfo, WarmStart, carry_composition, farkas_ray_is_valid,
    reoptimize, solve, solve_with_basis, solve_with_presolve, solve_with_pricing,
    solve_with_ratio_test, solve_with_scaler,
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

/// The Cargo profile this build used, by its output directory: `dist` for a shipped or
/// benchmarked binary, `release` for the fast-building profile, `debug` for the dev and test
/// profiles. One commit built with two profiles runs at two speeds, so a benchmark harness checks
/// this before it times anything.
pub const BUILD_PROFILE: &str = env!("EINHEIT_BUILD_PROFILE");

/// The profile-guided optimization profile this build used: `none`, or `fnv64:` and a hash of the
/// `.profdata` file passed with `-Cprofile-use`. A profiled build runs the same pivots faster than
/// an unprofiled one from the same commit, so a benchmark harness compares like with like by this.
pub const BUILD_PGO: &str = env!("EINHEIT_BUILD_PGO");

#[cfg(test)]
mod build_stamp_tests {
    use super::{BUILD, BUILD_COMMIT, BUILD_PROFILE};

    #[test]
    #[cfg_attr(
        miri,
        ignore = "reads the test binary's path, which Miri's isolation refuses"
    )]
    fn the_profile_is_the_output_directory_cargo_built_into() {
        // The test binary is built in the dev/test profile, whose output directory is `debug`;
        // a `--release` or `--profile <name>` test run builds into the profile's own directory.
        let exe = std::env::current_exe().expect("the test binary has a path");
        let dir = exe
            .ancestors()
            .find(|p| p.file_name().is_some_and(|n| n == BUILD_PROFILE))
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned());
        assert_eq!(
            dir.as_deref(),
            Some(BUILD_PROFILE),
            "{} is not under a {BUILD_PROFILE:?} directory",
            exe.display()
        );
    }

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
