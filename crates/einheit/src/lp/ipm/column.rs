//! The **column-space normal equations** of an interior-point form whose rows are all
//! inequalities: `K = Θ_S⁻¹ + A_Sᵀ Θ_L⁻¹ A_S`, of the size of the structural columns `S`.
//!
//! Every row `i` of such a form reads `a_iᵀ x_S − s_i = 0` with its slack `s_i` (column `l(i)`,
//! `−e_i`). Eliminating the slacks and the row multipliers from the Newton system
//!
//! ```text
//!   −Θ_S⁻¹ dx_S + A_Sᵀ dy = r_S
//!   −Θ_L⁻¹ dx_L −     dy = r_L
//!     A_S dx_S −    dx_L = r_p
//! ```
//!
//! leaves `K dx_S = A_Sᵀ (Θ_L⁻¹ r_p − r_L) − r_S`, then `dx_L = A_S dx_S − r_p` and
//! `dy = −Θ_L⁻¹ dx_L − r_L`. This is the normal-equations matrix of the dual problem: where a
//! model has far more rows than columns, `A Θ Aᵀ` is a matrix of the rows' size and `K` one of the
//! columns' size (support10: 105,209 against 8,955), the same choice as solving the dual. `K` is
//! assembled and factored by [`NormalEquations`] on the transposed form `[A_Sᵀ | I]` with the
//! column scaling `(Θ_L⁻¹, Θ_S⁻¹)`, so a dense row of `A` is split off as that form's dense column.

use super::form::IpmForm;
use super::normal::{NormalEquations, NormalPlan};

const NONE: usize = usize::MAX;

/// The column-space normal equations of one form.
pub(crate) struct ColumnEquations {
    /// The transposed form `[A_Sᵀ | I]`: one column per row of `A`, then one unit column per
    /// structural column.
    t: IpmForm,
    ne: NormalEquations,
    /// Structural columns of the form (its first `ns` columns).
    ns: usize,
    /// The slack column of each row.
    slack: Vec<usize>,
    /// The transposed form's column scaling.
    theta_t: Vec<f64>,
    /// Scratch: a vector over the rows, one over the structural columns, one over the form.
    wm: Vec<f64>,
    ws: Vec<f64>,
    wn: Vec<f64>,
}

/// The analysis of the column-space system, before its factor is allocated.
pub(crate) struct ColumnPlan {
    t: IpmForm,
    plan: NormalPlan,
}

impl ColumnPlan {
    /// The modeled per-iteration cost.
    pub(crate) fn cost(&self) -> f64 {
        self.plan.cost()
    }
}

impl ColumnEquations {
    /// Analyze the column-space system of `form`; `None` when a row has no slack (an equality
    /// row), when the form has no fewer structural columns than rows (the system would be no
    /// smaller than the normal equations, and its analysis is not free: 2.6 s on neos-933966's
    /// root), or when no split of the transposed form fits `budget`.
    pub(crate) fn plan(form: &IpmForm, budget: f64) -> Option<ColumnPlan> {
        if form.slack_of_row.contains(&NONE) {
            return None;
        }
        let (m, n) = (form.m, form.n);
        let ns = n - m;
        if ns >= m {
            return None;
        }
        // [A_Sᵀ | I] column-wise: column i holds row i of A_S, rows (= structural columns)
        // ascending; then the unit columns.
        let mut a_ptr = vec![0usize; m + ns + 1];
        for j in 0..ns {
            for k in form.a_ptr[j]..form.a_ptr[j + 1] {
                a_ptr[form.a_row[k] + 1] += 1;
            }
        }
        for i in 0..m {
            a_ptr[i + 1] += a_ptr[i];
        }
        let nnz_s = a_ptr[m];
        let mut a_row = vec![0usize; nnz_s + ns];
        let mut a_val = vec![0.0f64; nnz_s + ns];
        let mut next = a_ptr[..m].to_vec();
        for j in 0..ns {
            for k in form.a_ptr[j]..form.a_ptr[j + 1] {
                let i = form.a_row[k];
                a_row[next[i]] = j;
                a_val[next[i]] = form.a_val[k];
                next[i] += 1;
            }
        }
        for j in 0..ns {
            a_ptr[m + j + 1] = nnz_s + j + 1;
            a_row[nnz_s + j] = j;
            a_val[nnz_s + j] = 1.0;
        }
        let t = IpmForm {
            m: ns,
            n: m + ns,
            a_ptr,
            a_row,
            a_val,
            b: vec![0.0; ns],
            c: vec![0.0; m + ns],
            lo: vec![f64::NEG_INFINITY; m + ns],
            hi: vec![f64::INFINITY; m + ns],
            form_col: Vec::new(),
            slack_of_row: Vec::new(),
            sign: 1.0,
        };
        let plan = NormalEquations::plan(&t, budget)?;
        Some(ColumnPlan { t, plan })
    }

    /// The system `plan` describes for `form`, its factor allocated.
    pub(crate) fn from_plan(form: &IpmForm, plan: ColumnPlan) -> Self {
        let (m, n) = (form.m, form.n);
        let ne = NormalEquations::from_plan(&plan.t, plan.plan);
        Self {
            ns: n - m,
            slack: form.slack_of_row.clone(),
            theta_t: vec![0.0; n],
            wm: vec![0.0; m],
            ws: vec![0.0; n - m],
            wn: vec![0.0; n],
            t: plan.t,
            ne,
        }
    }

    pub(crate) fn factor_nnz(&self) -> usize {
        self.ne.factor_nnz()
    }

    pub(crate) fn factor_flops(&self) -> f64 {
        self.ne.factor_flops()
    }

    pub(crate) fn matrix_nnz(&self) -> usize {
        self.ne.matrix_nnz()
    }

    pub(crate) fn dense_columns(&self) -> usize {
        self.ne.dense_columns()
    }

    pub(crate) fn replaced_pivots(&self) -> usize {
        self.ne.replaced_pivots()
    }

    /// Whether the system refused memory for the factor.
    pub(crate) fn refused(&self) -> bool {
        self.ne.refused()
    }

    /// Factor `K + δ I` for the form's column scaling `theta`.
    pub(crate) fn factorize(&mut self, theta: &[f64], delta: f64, pivot_tol: f64) {
        let m = self.slack.len();
        for i in 0..m {
            self.theta_t[i] = 1.0 / theta[self.slack[i]];
        }
        for j in 0..self.ns {
            self.theta_t[m + j] = 1.0 / theta[j];
        }
        self.ne.factorize(&self.t, &self.theta_t, delta, pivot_tol);
    }

    /// Replace `sol`, holding `[r_d; r_p]` over the form's columns and rows, by `[dx; dy]`.
    pub(crate) fn solve(&mut self, form: &IpmForm, theta: &[f64], sol: &mut [f64]) {
        let (n, m, ns) = (form.n, form.m, self.ns);
        let (rd, rp) = sol.split_at_mut(n);
        // w = Θ_L⁻¹ r_p − r_L, then rhs = A_Sᵀ w − r_S.
        for i in 0..m {
            let l = self.slack[i];
            self.wm[i] = rp[i] / theta[l] - rd[l];
        }
        form.mul_t(&self.wm, &mut self.wn);
        for j in 0..ns {
            self.ws[j] = self.wn[j] - rd[j];
        }
        self.ne.solve(&self.t, &mut self.ws);
        // dx_L = A_S dx_S − r_p, dy = −Θ_L⁻¹ dx_L − r_L.
        self.wn[..ns].copy_from_slice(&self.ws);
        self.wn[ns..].fill(0.0);
        form.mul(&self.wn, &mut self.wm);
        for i in 0..m {
            let l = self.slack[i];
            let dxl = self.wm[i] - rp[i];
            rp[i] = -dxl / theta[l] - rd[l];
            rd[l] = dxl;
        }
        rd[..ns].copy_from_slice(&self.ws);
    }
}
