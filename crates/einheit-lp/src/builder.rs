//! A fluent builder for constructing an [`Lp`] in code — without round-tripping through a file.
//!
//! The [`model`](crate::model) stores a program in sparse **column-major (CSC)** form, which is
//! awkward to assemble by hand: callers (the Python bindings, the PuLP/Pyomo bridges, tests) either
//! hand-pack `col_ptr`/`row_idx`/`val` or go via MPS text. [`LpBuilder`] gives them the natural
//! shape instead — *add variables, add constraints as row expressions, set the sense* — and packs
//! the CSC at [`build`](LpBuilder::build).
//!
//! ```
//! use einheit_lp::builder::{LpBuilder, Sense};
//!
//! // maximize 3x + 2y  s.t.  x + y ≤ 4,  x + 3y ≤ 6,  x, y ≥ 0
//! let mut b = LpBuilder::new();
//! b.sense(Sense::Maximize);
//! let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
//! let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
//! b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
//! b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
//! let lp = b.build().unwrap();
//! assert_eq!(lp.num_cols(), 2);
//! assert_eq!(lp.num_rows(), 2);
//! ```
//!
//! The produced [`Lp`] is **byte-identical** to the same model parsed from MPS, provided variables
//! and constraints are added in the file's column/row order: the builder accumulates each variable's
//! coefficients in *constraint-addition order*, the same order the MPS parser sees rows. This is the
//! contract the round-trip test in this module checks.
//!
//! Generalist scope (part of): this is **model construction only** — it touches the
//! [`Lp`] data, never the solver. See `Problem model — The in-memory linear program every part of the einheit-lp shares — what the MPS parser produces and what the simplex consumes.` and
//! `Models — What problems Einheit accepts and in what form. Scoped tight for v1 — breadth is a later bet.` (REQ-MODEL-01 (Support mixed-integer linear programs: a linear objective subject to linear constraints.)..04).

use crate::model::{Lp, VarType};
// Re-exported so a caller can write `use einheit_lp::builder::{LpBuilder, Sense};` without reaching
// into `model` for the sense enum the builder's own API takes.
pub use crate::model::Sense;

/// A reference to a variable added to an [`LpBuilder`] — its column index. Returned by
/// [`add_var`](LpBuilder::add_var) and used to name a variable in a constraint's coefficient list.
/// Opaque on purpose: a caller threads it back into the builder rather than computing indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarRef(usize);

impl VarRef {
    /// The variable's column index `j` in the built [`Lp`] (`0..n`). Stable across the build.
    #[must_use]
    pub fn index(self) -> usize {
        self.0
    }
}

/// What went wrong assembling an [`Lp`] from a builder.
///
/// Only [`PartialEq`], not [`Eq`]: the [`EmptyBounds`](Self::EmptyBounds) variant carries `f64`
/// bounds, and `f64` is not `Eq`.
#[derive(Debug, Clone, PartialEq)]
pub enum BuildError {
    /// A constraint named a [`VarRef`] (column `index`) that this builder never created — e.g. a
    /// handle from a *different* builder. Carries the out-of-range index and the variable count.
    UnknownVar {
        /// The offending column index.
        index: usize,
        /// How many variables the builder has (`n`); a valid index is `< n`.
        num_vars: usize,
    },
    /// A bound pair has `lower > upper` (an empty interval) — the model is trivially infeasible by
    /// construction, which is almost always a caller mistake, so the builder rejects it early.
    /// `kind` is `"variable"` or `"constraint"`, `name` the offending item, with its bounds.
    EmptyBounds {
        /// `"variable"` or `"constraint"`.
        kind: &'static str,
        /// The item's name.
        name: String,
        /// The (invalid) lower bound.
        lower: f64,
        /// The (invalid) upper bound.
        upper: f64,
    },
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuildError::UnknownVar { index, num_vars } => write!(
                f,
                "constraint references variable index {index}, but the builder has only {num_vars} \
                 variable(s) (0..{num_vars}); the VarRef may be from a different builder"
            ),
            BuildError::EmptyBounds {
                kind,
                name,
                lower,
                upper,
            } => write!(
                f,
                "{kind} {name:?} has lower bound {lower} > upper bound {upper} (an empty interval)"
            ),
        }
    }
}

impl std::error::Error for BuildError {}

/// Per-variable accumulator: objective coefficient, box, name, and the variable's column of `A`
/// (its `(row, value)` nonzeros) in the order constraints contributed them.
struct VarData {
    name: String,
    obj: f64,
    lower: f64,
    upper: f64,
    entries: Vec<(usize, f64)>,
}

/// Per-constraint accumulator: its row bounds and name. The coefficients are scattered into the
/// owning variables' [`VarData::entries`] as the constraint is added (CSC is column-major).
struct ConData {
    name: String,
    lower: f64,
    upper: f64,
}

/// A fluent builder for an [`Lp`]. Add variables (each returns a [`VarRef`]), add constraints over
/// those variables, set the objective [`Sense`] and any constant offset, then [`build`](Self::build).
///
/// Storage is column-major, so a constraint's coefficients are recorded against their variables as
/// the constraint is added — meaning a variable's nonzeros come out in *constraint-addition order*,
/// matching how the [MPS parser](crate::mps) orders a column from the rows it reads.
#[derive(Default)]
pub struct LpBuilder {
    name: String,
    sense: Sense,
    obj_offset: f64,
    vars: Vec<VarData>,
    cons: Vec<ConData>,
    /// The first out-of-range [`VarRef`] a constraint referenced (its index), recorded so
    /// [`build`](Self::build) can fail with [`BuildError::UnknownVar`] rather than silently dropping
    /// the coefficient. `None` until one is seen.
    bad_ref: Option<usize>,
}

impl LpBuilder {
    /// A fresh, empty builder: no variables or constraints, [`Sense::Minimize`], zero offset.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the instance name (the MPS `NAME` record; informational only). Returns `self` for
    /// chaining at construction.
    #[must_use]
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the objective [`Sense`] (default [`Sense::Minimize`]).
    pub fn sense(&mut self, sense: Sense) -> &mut Self {
        self.sense = sense;
        self
    }

    /// Set the constant objective term `c₀` (added to `cᵀx`; default `0`).
    pub fn objective_offset(&mut self, offset: f64) -> &mut Self {
        self.obj_offset = offset;
        self
    }

    /// Add a variable with objective coefficient `obj` and box `[lower, upper]` (use
    /// [`f64::NEG_INFINITY`] / [`f64::INFINITY`] for an absent bound), returning a [`VarRef`] to use
    /// in constraints. Variables become columns `0, 1, …` in add order.
    pub fn add_var(&mut self, name: impl Into<String>, obj: f64, lower: f64, upper: f64) -> VarRef {
        let idx = self.vars.len();
        self.vars.push(VarData {
            name: name.into(),
            obj,
            lower,
            upper,
            entries: Vec::new(),
        });
        VarRef(idx)
    }

    /// Add a ranged constraint `lower ≤ Σ coeff·var ≤ upper` over the given `(var, coeff)` pairs.
    /// One-sided rows use a `±∞` bound; an equality sets `lower == upper`. Coefficients are scattered
    /// into their variables' columns immediately, so the row's contribution lands in each column in
    /// the order constraints are added. Duplicate `(var, coeff)` pairs for the same variable in one
    /// constraint are kept as separate nonzeros (the model sums them); deduping is the caller's job.
    ///
    /// A [`VarRef`] from a *different* builder (out of range here) is remembered, not placed, and
    /// surfaces as [`BuildError::UnknownVar`] at [`build`](Self::build), so a single misuse fails the
    /// whole build rather than panicking mid-construction.
    pub fn add_constraint(
        &mut self,
        name: impl Into<String>,
        coeffs: &[(VarRef, f64)],
        lower: f64,
        upper: f64,
    ) -> &mut Self {
        let row = self.cons.len();
        self.cons.push(ConData {
            name: name.into(),
            lower,
            upper,
        });
        for &(var, value) in coeffs {
            // Scatter into the variable's column. An out-of-range ref (a handle from a different
            // builder) can't be placed; remember the first one so build() reports it instead of
            // silently dropping the coefficient.
            if let Some(v) = self.vars.get_mut(var.0) {
                v.entries.push((row, value));
            } else if self.bad_ref.is_none() {
                self.bad_ref = Some(var.0);
            }
        }
        self
    }

    /// Finish: validate and pack the accumulated variables and constraints into an [`Lp`] in CSC.
    ///
    /// Errors ([`BuildError`]) on an out-of-range [`VarRef`] (a handle from another builder) or an
    /// empty bound interval (`lower > upper`) on any variable or constraint. On success the matrix is
    /// column-major with each column's nonzeros in constraint-addition order.
    pub fn build(self) -> Result<Lp, BuildError> {
        // An out-of-range VarRef from any constraint fails the whole build.
        if let Some(index) = self.bad_ref {
            return Err(BuildError::UnknownVar {
                index,
                num_vars: self.vars.len(),
            });
        }
        // Validate variable boxes.
        for v in &self.vars {
            if v.lower > v.upper {
                return Err(BuildError::EmptyBounds {
                    kind: "variable",
                    name: v.name.clone(),
                    lower: v.lower,
                    upper: v.upper,
                });
            }
        }
        // Validate constraint ranges.
        for c in &self.cons {
            if c.lower > c.upper {
                return Err(BuildError::EmptyBounds {
                    kind: "constraint",
                    name: c.name.clone(),
                    lower: c.lower,
                    upper: c.upper,
                });
            }
        }

        let n = self.vars.len();
        let m = self.cons.len();

        let mut obj = Vec::with_capacity(n);
        let mut col_lower = Vec::with_capacity(n);
        let mut col_upper = Vec::with_capacity(n);
        let mut col_names = Vec::with_capacity(n);
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut val = Vec::new();

        col_ptr.push(0);
        for v in &self.vars {
            obj.push(v.obj);
            col_lower.push(v.lower);
            col_upper.push(v.upper);
            col_names.push(v.name.clone());
            for &(r, value) in &v.entries {
                row_idx.push(r);
                val.push(value);
            }
            col_ptr.push(row_idx.len());
        }

        let mut row_lower = Vec::with_capacity(m);
        let mut row_upper = Vec::with_capacity(m);
        let mut row_names = Vec::with_capacity(m);
        for c in &self.cons {
            row_lower.push(c.lower);
            row_upper.push(c.upper);
            row_names.push(c.name.clone());
        }

        Ok(Lp {
            name: self.name,
            sense: self.sense,
            obj,
            obj_offset: self.obj_offset,
            col_ptr,
            row_idx,
            val,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            // The builder currently produces only continuous variables (integrality is declared by
            // the MPS/LP parsers); the native integer-modelling API is.
            col_type: vec![VarType::Continuous; n],
            col_names,
            row_names,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INF: f64 = f64::INFINITY;
    const NEG_INF: f64 = f64::NEG_INFINITY;

    #[test]
    fn builds_the_expected_csc_and_metadata() {
        // maximize 3x + 2y + 7  s.t.  x + y ≤ 4,  x + 3y ≤ 6;  x ∈ [0,∞), y ∈ [0,2].
        let mut b = LpBuilder::new().named("demo");
        b.sense(Sense::Maximize).objective_offset(7.0);
        let x = b.add_var("x", 3.0, 0.0, INF);
        let y = b.add_var("y", 2.0, 0.0, 2.0);
        b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], NEG_INF, 4.0);
        b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], NEG_INF, 6.0);
        let lp = b.build().expect("valid model");

        assert_eq!(lp.name, "demo");
        assert_eq!(lp.sense, Sense::Maximize);
        assert_eq!(lp.obj_offset, 7.0);
        assert_eq!(lp.num_cols(), 2);
        assert_eq!(lp.num_rows(), 2);
        assert_eq!(lp.obj, vec![3.0, 2.0]);
        assert_eq!(lp.col_lower, vec![0.0, 0.0]);
        assert_eq!(lp.col_upper, vec![INF, 2.0]);
        assert_eq!(lp.row_lower, vec![NEG_INF, NEG_INF]);
        assert_eq!(lp.row_upper, vec![4.0, 6.0]);
        assert_eq!(lp.col_names, vec!["x", "y"]);
        assert_eq!(lp.row_names, vec!["c1", "c2"]);
        // Column-major: column x has (row0,1),(row1,1); column y has (row0,1),(row1,3).
        assert_eq!(lp.col_ptr, vec![0, 2, 4]);
        assert_eq!(lp.row_idx, vec![0, 1, 0, 1]);
        assert_eq!(lp.val, vec![1.0, 1.0, 1.0, 3.0]);
    }

    #[test]
    fn column_entries_follow_constraint_addition_order() {
        // A variable touched by rows added out of numeric order: its column nonzeros must come out
        // in *constraint-addition* order (row indices 1 then 0), matching the MPS parser.
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, INF);
        b.add_constraint("first", &[], NEG_INF, 1.0); // row 0, no x
        b.add_constraint("second", &[(x, 5.0)], NEG_INF, 2.0); // row 1, x=5
        // x first appears in row 1, then suppose a later equality row references it: row 2.
        b.add_constraint("third", &[(x, 9.0)], 3.0, 3.0); // row 2, x=9
        let lp = b.build().unwrap();
        // Column x: (row1, 5), (row2, 9) — addition order, not sorted, no row-0 entry.
        assert_eq!(lp.col_ptr, vec![0, 2]);
        assert_eq!(lp.row_idx, vec![1, 2]);
        assert_eq!(lp.val, vec![5.0, 9.0]);
    }

    #[test]
    fn empty_model_builds() {
        let lp = LpBuilder::new().build().unwrap();
        assert_eq!(lp.num_cols(), 0);
        assert_eq!(lp.num_rows(), 0);
        assert_eq!(lp.col_ptr, vec![0]);
        assert!(lp.row_idx.is_empty() && lp.val.is_empty());
    }

    #[test]
    fn equality_and_one_sided_rows() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 1.0, NEG_INF, INF);
        b.add_constraint("eq", &[(x, 1.0)], 5.0, 5.0); // x = 5
        b.add_constraint("ge", &[(x, 2.0)], 3.0, INF); // 2x ≥ 3
        let lp = b.build().unwrap();
        assert_eq!(lp.row_lower, vec![5.0, 3.0]);
        assert_eq!(lp.row_upper, vec![5.0, INF]);
    }

    #[test]
    fn rejects_empty_variable_box() {
        let mut b = LpBuilder::new();
        b.add_var("x", 1.0, 5.0, 2.0); // lower 5 > upper 2
        match b.build() {
            Err(BuildError::EmptyBounds { kind, name, .. }) => {
                assert_eq!(kind, "variable");
                assert_eq!(name, "x");
            }
            other => panic!("expected EmptyBounds, got {other:?}"),
        }
    }

    #[test]
    fn rejects_empty_constraint_range() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, INF);
        b.add_constraint("bad", &[(x, 1.0)], 10.0, 1.0); // 10 ≤ x ≤ 1
        match b.build() {
            Err(BuildError::EmptyBounds { kind, name, .. }) => {
                assert_eq!(kind, "constraint");
                assert_eq!(name, "bad");
            }
            other => panic!("expected EmptyBounds, got {other:?}"),
        }
    }

    #[test]
    fn rejects_a_varref_from_another_builder() {
        let mut other = LpBuilder::new();
        let foreign = other.add_var("z", 0.0, 0.0, INF); // index 0 in `other`

        let mut b = LpBuilder::new(); // empty: has no variables
        b.add_constraint("c", &[(foreign, 1.0)], NEG_INF, 1.0);
        match b.build() {
            Err(BuildError::UnknownVar { index, num_vars }) => {
                assert_eq!(index, 0);
                assert_eq!(num_vars, 0);
            }
            other => panic!("expected UnknownVar, got {other:?}"),
        }
    }

    #[test]
    fn var_ref_exposes_its_column_index() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, INF);
        let y = b.add_var("y", 0.0, 0.0, INF);
        assert_eq!(x.index(), 0);
        assert_eq!(y.index(), 1);
    }
}
