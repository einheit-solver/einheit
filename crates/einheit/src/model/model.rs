//! The **problem model**: a linear program in sparse column-major form.
//!
//! This is the computational form every part of Einheit shares — the LP engine and the MILP solver alike. Constraints are
//! stored as **two-sided ranged rows** (`row_lower ≤ Aᵢx ≤ row_upper`) and variables as
//! **bounded columns** (`col_lower ≤ xⱼ ≤ col_upper`) — the uniform form real simplex codes use,
//! which turns every constraint kind (`≤`, `≥`, `=`, ranged) and every bound kind into the same
//! two numbers. Infinite bounds are [`f64::INFINITY`] / [`f64::NEG_INFINITY`].
//!
//! See `LP data layout — Mechanical sympathy for the einheit-lp: the simplex inner loop is memory-bound, so layout decides speed as much as the algorithm does.`
//! — REQ-PERF-02 (Hot data structures (node store, LP working set, factorization) are laid out to stream through CPU cache; validated by profiling (cache-miss rate tracked over time).) — and `Models — What problems Einheit accepts and in what form. Scoped tight for v1 — breadth is a later bet.`
//! (REQ-MODEL-01 (Support mixed-integer linear programs: a linear objective subject to linear constraints.)..04).

/// Optimization sense of the objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sense {
    /// Minimize the objective.
    #[default]
    Minimize,
    /// Maximize the objective.
    Maximize,
}

/// The declared **integrality** of a variable. Recorded per column in [`Model::col_type`].
///
/// This is *inert for the LP relaxation*: the continuous simplex reads only the objective, matrix,
/// and bounds — never the type — so relaxing a model is exactly solving it with every column treated
/// [`Continuous`](VarType::Continuous). The branch-and-bound layer is the sole consumer: it reads the
/// type vector to decide which fractional variables to branch on. `Binary` is `Integer` with the
/// declared box `[0, 1]`; the distinction is preserved because MPS/LP formats and B&B branching both
/// care about it, but the relaxation treats them identically (the box does the work).
///
/// The discriminants are fixed (`repr(u8)`: 0, 1, 2) because they are the column-type codes of the
/// plugin C ABI, which hands a plugin the model's column types without a copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum VarType {
    /// A real-valued variable — the default, and the only kind the relaxation ever sees.
    #[default]
    Continuous = 0,
    /// An integer variable (its box comes from [`Model::col_lower`]/[`Model::col_upper`]).
    Integer = 1,
    /// A binary variable — integer with the declared box `[0, 1]`.
    Binary = 2,
}

impl VarType {
    /// Whether this type constrains the variable to integer values (`Integer` or `Binary`) — i.e.
    /// whether branch-and-bound may branch on it. `Continuous` returns `false`.
    #[must_use]
    pub fn is_integer(self) -> bool {
        matches!(self, VarType::Integer | VarType::Binary)
    }
}

/// A linear program: `optimize cᵀx + c₀` s.t. `row_lower ≤ Ax ≤ row_upper`,
/// `col_lower ≤ x ≤ col_upper`.
///
/// `A` is `m × n` (m constraints, n variables), stored **column-major (CSC)**: column `j`'s
/// nonzeros are `row_idx[col_ptr[j]..col_ptr[j + 1]]` paired with `val[..]`. All coefficient
/// vectors are in the model's original [`Sense`]; the solver normalizes internally.
#[derive(Debug, Clone, Default)]
pub struct Model {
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

    // --- integrality ---
    /// Per-variable declared [`VarType`], index-aligned with [`Self::obj`] and the column bounds.
    /// **Inert for the LP relaxation** — the simplex never reads it; only the branch-and-bound layer
    /// does. All-[`Continuous`](VarType::Continuous) means a pure LP.
    ///
    /// Invariant: `col_type` is **either empty (every variable continuous) or has length
    /// [`num_cols()`](Self::num_cols)**. The parsers and [`ModelBuilder`](crate::model::ModelBuilder) produce the
    /// canonical full-length form; a hand-built `Model` may leave it empty to mean all-continuous. Always
    /// read it through [`is_integer`](Self::is_integer) (which treats an out-of-range/empty entry as
    /// continuous) — never index it directly.
    pub col_type: Vec<VarType>,

    // --- names (informational; index-aligned) ---
    /// Variable names, length `n`.
    pub col_names: Vec<String>,
    /// Constraint (row) names, length `m`.
    pub row_names: Vec<String>,
}

impl Model {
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

    /// Whether variable `j` is declared integer or binary — i.e. a branch-and-bound
    /// candidate. `false` for a continuous variable. An empty `col_type` (a model built before the
    /// integrality field was populated) reads every column as continuous.
    #[must_use]
    pub fn is_integer(&self, j: usize) -> bool {
        self.col_type
            .get(j)
            .copied()
            .unwrap_or_default()
            .is_integer()
    }

    /// Whether the model declares **any** integer or binary variable — i.e. it is a MILP rather than
    /// a pure LP. `false` for an all-continuous model (the relaxation and the model then coincide).
    #[must_use]
    pub fn has_integer_vars(&self) -> bool {
        self.col_type.iter().any(|t| t.is_integer())
    }

    /// How many variables are declared integer or binary.
    #[must_use]
    pub fn num_integer_vars(&self) -> usize {
        self.col_type.iter().filter(|t| t.is_integer()).count()
    }
}
