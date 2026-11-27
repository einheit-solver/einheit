//! # `einheit::model` — the model
//!
//! The optimization model every Einheit solver reads, and the ways to get one: a linear objective
//! over bounded columns, two-sided ranged rows in sparse column-major form, and a declared
//! integrality per column. An LP and a MILP are the same [`Model`]: a column's [`VarType`] is what
//! makes it integer, and only a MILP solver reads it.
//!
//! An [`IndicatorModel`] is a [`Model`] with **indicator constraints** ([`Indicator`]), rows that hold only
//! where a binary column takes its active value; a solver that enforces indicators reads it.
//!
//! The module holds no solver. `einheit::lp` and `einheit::mip` both read it, and the `einheit`
//! crate re-exports its parsers and builder at its root (`einheit::mps`, `einheit::lp_format`,
//! `einheit::ModelBuilder`) so a model is read the same way whichever solver runs it.
//!
//! **Three interchangeable paths**, all producing the same [`Model`]:
//!
//! - [`mps::parse_mps`] — an MPS file, the format MIPLIB and Netlib ship in.
//! - [`lp_format::parse_lp`] — a CPLEX / Gurobi LP-format file.
//! - [`ModelBuilder`] — a model built in code with `add_var` / `add_constraint` / `build`.
//!
//! ```
//! use einheit::model::{ModelBuilder, Sense, VarType};
//!
//! // maximize 3x + 2y  s.t.  x + y ≤ 4,  x + 3y ≤ 6,  x, y ≥ 0
//! let mut b = ModelBuilder::new();
//! b.sense(Sense::Maximize);
//! let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
//! let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
//! b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
//! b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
//! let mut model = b.build().unwrap();
//!
//! // Declaring y integer turns the same model into a MILP.
//! model.col_type[y.index()] = VarType::Integer;
//! assert!(model.col_type[y.index()].is_integer());
//! ```

mod builder;
mod indicator;
mod limits;
pub mod lp_format;
// The model types themselves, inside the module named for them.
#[allow(clippy::module_inception)]
mod model;
pub mod mps;
// Reading an instance file, plain or gzipped: the CLI's LP path and the MIP command line.
#[cfg(any(feature = "cli", feature = "mip"))]
pub(crate) mod instance_file;
// `--solution-file`: the CLI's LP path and the MIP search's command line both write it.
#[cfg(any(feature = "cli", feature = "mip"))]
pub(crate) mod solution_file;

pub use builder::{BuildError, ModelBuilder, VarRef};
pub use indicator::{Indicator, IndicatorModel};
pub use limits::{LARGE_MATRIX_VALUE, LargeMatrixValues, check_matrix_values};
pub use lp_format::{LpError, parse_lp};
pub use model::{Model, Sense, VarType};
pub use mps::{MpsError, MpsFormat, parse_mps, parse_mps_model};
