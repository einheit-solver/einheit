//! # lp einheit
//!
//! Einheit's own sparse LP solver — the workhorse that solves the
//! [LP relaxation](https://en.wikipedia.org/wiki/Linear_programming_relaxation) at every node of
//! the racing search. See the design in `wiki/architecture/lp-einheit.md` and its sub-pages.
//!
//! This crate is **correctness first** (issue #4, milestones 1–2): a problem model, an MPS
//! parser, and a working primal [`simplex`] driver validated against known optima. Sparse LU
//! with updates, the dual driver, and warm-start are later milestones.
//!
//! ## Shape of the API
//!
//! - [`model::Lp`] — the linear program in sparse column-major (CSC) form: the **problem model**.
//! - [`mps::parse_mps`] — parse an MPS file into an [`model::Lp`].
//! - [`simplex::solve`] — solve an [`model::Lp`], returning a [`solution::Solution`].
//!
//! ```no_run
//! use lp_einheit::{mps, simplex};
//!
//! let lp = mps::parse_mps(&std::fs::read_to_string("afiro.mps").unwrap()).unwrap();
//! let sol = simplex::solve(&lp, &Default::default());
//! println!("{:?} {}", sol.status, sol.objective);
//! ```

pub mod basis;
pub mod builder;
pub mod lp_format;
pub mod model;
pub mod mps;
pub mod presolve;
pub mod pricing;
pub mod ratio_test;
pub mod scaling;
pub mod simplex;
pub mod solution;

pub use basis::{Basis, DenseInverse, SparseLu, SparseVec};
pub use builder::{BuildError, LpBuilder, VarRef};
pub use lp_format::{LpError, parse_lp};
pub use model::{Lp, Sense};
pub use presolve::{
    DefaultPresolve, IdentityPresolve, PresolveResult, PresolveStats, PresolveStatus, Presolver,
    Reductions,
};
pub use pricing::{Dantzig, Devex, Pricing};
pub use ratio_test::{Expand, Harris, RatioTest, Standard};
pub use scaling::{GeometricMean, Scaler, Scaling};
pub use simplex::{
    Driver, EdgeWeightMode, Options, farkas_ray_is_valid, solve, solve_with, solve_with_presolve,
    solve_with_pricing, solve_with_ratio_test, solve_with_scaler,
};
pub use solution::{Solution, Status};

/// The crate version, as reported by Cargo at build time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
