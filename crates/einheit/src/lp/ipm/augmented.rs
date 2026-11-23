//! The **augmented system** of an interior-point step,
//!
//! ```text
//!   [ −(Θ⁻¹ + ρI)   Aᵀ ] [Δx]   [r_d]
//!   [      A        δI ] [Δy] = [r_p]
//! ```
//!
//! factored as `L D Lᵀ` with the primal and dual regularizations `ρ, δ > 0` that make it
//! quasi-definite. It is the alternative to the normal equations when forming `A Θ Aᵀ` would fill
//! in badly — a model with many more rows than columns, or with columns that couple many rows —
//! since the ordering is free to eliminate rows and columns in whatever mix keeps the factor
//! sparse. The caller's iterative refinement runs against the regularized system, whose
//! regularizations act as proximal terms centered at the current iterate, so it removes the
//! rounding and the pivots the factorization had to regularize, not the regularization itself.

use super::amd::amd_order;
use super::cholesky::{Numeric, Symbolic};
use super::form::IpmForm;

/// The augmented system of one [`IpmForm`]: its pattern, analysis and factor.
#[derive(Debug, Clone)]
pub(crate) struct AugmentedSystem {
    n: usize,
    m: usize,
    /// The lower pattern over `n + m` unknowns (primal columns first): column `j < n` holds its
    /// diagonal then the rows `n + i` of `A`'s column `j`, in the form's order; column `n + i`
    /// holds only its diagonal.
    col_ptr: Vec<usize>,
    val: Vec<f64>,
    sign: Vec<f64>,
    sym: Symbolic,
    num: Numeric,
}

impl AugmentedSystem {
    /// Analyze the augmented system of `form`.
    pub(crate) fn new(form: &IpmForm) -> Self {
        let (n, m) = (form.n, form.m);
        let nt = n + m;
        let mut col_ptr = Vec::with_capacity(nt + 1);
        let mut row_idx = Vec::with_capacity(nt + form.a_row.len());
        let mut val = Vec::with_capacity(nt + form.a_row.len());
        col_ptr.push(0);
        for j in 0..n {
            row_idx.push(j);
            val.push(0.0);
            for k in form.a_ptr[j]..form.a_ptr[j + 1] {
                row_idx.push(n + form.a_row[k]);
                val.push(form.a_val[k]);
            }
            col_ptr.push(row_idx.len());
        }
        for i in 0..m {
            row_idx.push(n + i);
            val.push(0.0);
            col_ptr.push(row_idx.len());
        }
        let order = amd_order(nt, &col_ptr, &row_idx);
        let sym = Symbolic::analyze(nt, &col_ptr, &row_idx, &order);
        let num = Numeric::new(&sym);
        let sign = (0..nt).map(|k| if k < n { -1.0 } else { 1.0 }).collect();
        Self {
            n,
            m,
            col_ptr,
            val,
            sign,
            sym,
            num,
        }
    }

    /// Nonzeros of the factor.
    pub(crate) fn factor_nnz(&self) -> usize {
        self.sym.l_nnz()
    }

    /// Floating-point operations of one factorization.
    pub(crate) fn factor_flops(&self) -> f64 {
        self.sym.flops()
    }

    /// Nonzeros of the lower triangle of the system.
    pub(crate) fn matrix_nnz(&self) -> usize {
        self.val.len()
    }

    /// Pivots the last factorization regularized beyond the static regularization.
    pub(crate) fn replaced_pivots(&self) -> usize {
        self.num.replaced_pivots()
    }

    /// Whether the system refused memory for the factor ([`Numeric::refused`]).
    pub(crate) fn refused(&self) -> bool {
        self.num.refused()
    }

    /// Factor the system for the primal diagonal `dinv` (`Θ⁻¹ + ρ` per column, positive) and the
    /// dual regularization `delta`; a pivot cancelled below `rel_tol` of its diagonal entry is
    /// regularized to magnitude `reg`.
    pub(crate) fn factorize(&mut self, dinv: &[f64], delta: f64, rel_tol: f64, reg: f64) {
        for j in 0..self.n {
            self.val[self.col_ptr[j]] = -dinv[j];
        }
        for i in 0..self.m {
            self.val[self.col_ptr[self.n + i]] = delta;
        }
        self.num
            .factorize_ldl(&self.sym, &self.val, &self.sign, rel_tol, reg);
    }

    /// Solve the factored system in place: `rhs` is `[r_d; r_p]` on entry, `[Δx; Δy]` on exit.
    pub(crate) fn solve(&mut self, rhs: &mut [f64]) {
        self.num.solve(&self.sym, rhs);
    }
}
