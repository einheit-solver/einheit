//! The **problem model**: a linear program in sparse column-major form.
//!
//! This is the computational form every part of [`lp einheit`](crate) shares. Constraints are
//! stored as **two-sided ranged rows** (`row_lower ≤ Aᵢx ≤ row_upper`) and variables as
//! **bounded columns** (`col_lower ≤ xⱼ ≤ col_upper`) — the uniform form real simplex codes use,
//! which turns every constraint kind (`≤`, `≥`, `=`, ranged) and every bound kind into the same
//! two numbers. Infinite bounds are [`f64::INFINITY`] / [`f64::NEG_INFINITY`].
//!
//! See `wiki/architecture/einheit-lp/lp-data-layout.md` and `wiki/requirements/models.md`
//! (REQ-MODEL-01..04).

/// Optimization sense of the objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sense {
    /// Minimize the objective.
    #[default]
    Minimize,
    /// Maximize the objective.
    Maximize,
}

/// A linear program: `optimize cᵀx + c₀` s.t. `row_lower ≤ Ax ≤ row_upper`,
/// `col_lower ≤ x ≤ col_upper`.
///
/// `A` is `m × n` (m constraints, n variables), stored **column-major (CSC)**: column `j`'s
/// nonzeros are `row_idx[col_ptr[j]..col_ptr[j + 1]]` paired with `val[..]`. All coefficient
/// vectors are in the model's original [`Sense`]; the solver normalizes internally.
#[derive(Debug, Clone, Default)]
pub struct Lp {
    /// Instance name (from the MPS `NAME` record), informational only.
    pub name: String,
    /// Optimization sense.
    pub sense: Sense,

    /// Objective coefficients `c`, length `n`.
    pub obj: Vec<f64>,
    /// Constant objective term `c₀` (MPS objective-row RHS, negated per convention).
    pub obj_offset: f64,

    // --- constraint matrix A in CSC ---
    /// Column start offsets into [`Self::row_idx`] / [`Self::val`], length `n + 1`.
    pub col_ptr: Vec<usize>,
    /// Row index of each nonzero, length `nnz`.
    pub row_idx: Vec<usize>,
    /// Value of each nonzero, length `nnz`.
    pub val: Vec<f64>,

    // --- bounds ---
    /// Per-variable lower bounds, length `n` (may be [`f64::NEG_INFINITY`]).
    pub col_lower: Vec<f64>,
    /// Per-variable upper bounds, length `n` (may be [`f64::INFINITY`]).
    pub col_upper: Vec<f64>,
    /// Per-row lower bounds, length `m` (may be [`f64::NEG_INFINITY`]).
    pub row_lower: Vec<f64>,
    /// Per-row upper bounds, length `m` (may be [`f64::INFINITY`]).
    pub row_upper: Vec<f64>,

    // --- names (informational; index-aligned) ---
    /// Variable names, length `n`.
    pub col_names: Vec<String>,
    /// Constraint (row) names, length `m`.
    pub row_names: Vec<String>,
}

impl Lp {
    /// Number of variables `n`.
    #[must_use]
    pub fn num_cols(&self) -> usize {
        self.obj.len()
    }

    /// Number of constraints `m`.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.row_lower.len()
    }

    /// Number of structural nonzeros in `A`.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.val.len()
    }
}
