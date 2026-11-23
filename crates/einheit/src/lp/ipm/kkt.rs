//! The **Newton-step linear system** of the interior-point method,
//!
//! ```text
//!   −Θ⁻¹ Δx + Aᵀ Δy = r̂_d
//!      A Δx         = r_p
//! ```
//!
//! solved through one of three systems: the normal equations `A Θ Aᵀ Δy = r_p + A Θ r̂_d`
//! (positive definite, `m × m`), the column-space normal equations `Θ_S⁻¹ + A_Sᵀ Θ_L⁻¹ A_S` for a
//! form whose rows are all inequalities, or the augmented system itself (quasi-definite,
//! `(n + m) × (n + m)`). Under [`KktChoice::Auto`] the choice is made once per solve by a cost
//! model over the symbolic factorizations: the augmented system is analyzed first, since that is
//! cheap, its cost is its factor's operations plus four per factor entry, both normal-equations
//! systems are planned under a pattern budget derived from it, and the cheaper of the two is taken
//! when its modeled cost is within a factor of 1.5 of the augmented system's. Every solve is
//! iteratively refined (see [`KktSolver::solve`] for what against).

use super::augmented::AugmentedSystem;
use super::column::ColumnEquations;
use super::form::IpmForm;
use super::normal::NormalEquations;

/// Dual regularization of either system's dual block.
const DUAL_REG: f64 = 1e-12;
/// Primal proximal regularization of the augmented system, `ρ_j = AUG_PRIMAL_REG / (1 + |x_j|)`:
/// enough to keep a column with a vanishing `Θ⁻¹` from pivoting on nothing, and scaled down on a
/// large coordinate, since on a column drifting along the optimal face the proximal term leaves a
/// dual residual of `ρ_j·Δx_j`.
const AUG_PRIMAL_REG: f64 = 1e-10;
/// Dual regularization of the augmented system.
const AUG_DUAL_REG: f64 = 1e-10;
/// The primal and dual regularization of an augmented system whose iterations failed under the
/// static ones ([`KktSolver::escalate_regularization`]). As a static value it is flat in cost from
/// `1e-10` to `1e-6`, slower from `1e-5` and failing from `1e-4`, and it held some models' primal
/// residual above the tolerance, so it is taken only by a run that has already failed.
// The primal and dual regularization of an augmented system whose iterations failed under the
// static ones ([`KktSolver::escalate_regularization`]). Fitted on a forge LP corpus as a static
// value (flat from `1e-10` to `1e-6`, slower from `1e-5`, failing from `1e-4`); as a static value
// it held some suite models' primal residual above the tolerance, so it is taken only by a run
// that has already failed.
const AUG_ESCALATED_REG: f64 = 1e-6;
/// An augmented pivot cancelled below this fraction of its diagonal entry is regularized ...
const AUG_PIVOT_REL: f64 = 1e-6;
/// ... to this magnitude.
const AUG_PIVOT_REG: f64 = 1e-8;
/// A normal-equations pivot below this fraction of its column's diagonal entry is rejected.
const PIVOT_TOL: f64 = 1e-14;
/// The normal equations are taken when their modeled cost is within this factor of the augmented
/// system's: they are the smaller and better-conditioned system.
const NORMAL_PREFERENCE: f64 = 1.5;
/// Most iterative-refinement steps per solve.
const MAX_REFINE: u32 = 8;
/// Refinement stops once the residual is this small relative to the right-hand side.
const REFINE_TARGET: f64 = 1e-12;

/// Which linear system the interior-point steps are solved through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KktChoice {
    /// The cheaper of the two by their symbolic factorizations (the default).
    #[default]
    Auto,
    /// The normal equations `A Θ Aᵀ`, with dense columns split off where that pays.
    Normal,
    /// The quasi-definite augmented system.
    Augmented,
    /// The column-space normal equations `Θ_S⁻¹ + A_Sᵀ Θ_L⁻¹ A_S`, for a form whose rows are all
    /// inequalities (otherwise the normal equations).
    Column,
}

enum System {
    Normal(Box<NormalEquations>),
    Augmented(Box<AugmentedSystem>),
    Column(Box<ColumnEquations>),
}

/// The Newton-step solver: the chosen system, the current `Θ`, and the solve workspace.
pub(crate) struct KktSolver {
    system: System,
    theta: Vec<f64>,
    m: usize,
    n: usize,
    /// The augmented system's primal regularization per column.
    preg: Vec<f64>,
    /// The augmented system's primal and dual regularization scale: [`AUG_PRIMAL_REG`] and
    /// [`AUG_DUAL_REG`], or [`AUG_ESCALATED_REG`] for both once escalated.
    aug_primal_reg: f64,
    aug_dual_reg: f64,
    rhs: Vec<f64>,
    sol: Vec<f64>,
    res: Vec<f64>,
    trial: Vec<f64>,
    tn: Vec<f64>,
    tm: Vec<f64>,
    #[cfg(feature = "ipm-trace")]
    trace_factor_secs: f64,
    #[cfg(feature = "ipm-trace")]
    trace_solve_secs: f64,
    #[cfg(feature = "ipm-trace")]
    trace_solves: u64,
}

impl KktSolver {
    /// Analyze the system to solve `form`'s steps with: the cheaper one under `choice`'s
    /// [`KktChoice::Auto`], or the one it names.
    pub(crate) fn new(form: &IpmForm, choice: KktChoice) -> Self {
        let system = match choice {
            KktChoice::Normal => match NormalEquations::new(form, f64::INFINITY, f64::INFINITY) {
                Some(normal) => System::Normal(Box::new(normal)),
                None => System::Augmented(Box::new(AugmentedSystem::new(form))),
            },
            KktChoice::Augmented => System::Augmented(Box::new(AugmentedSystem::new(form))),
            KktChoice::Column => match ColumnEquations::plan(form, f64::INFINITY) {
                Some(plan) => System::Column(Box::new(ColumnEquations::from_plan(form, plan))),
                None => Self::new(form, KktChoice::Normal).system,
            },
            KktChoice::Auto => {
                #[cfg(feature = "ipm-trace")]
                let t0 = std::time::Instant::now();
                let aug = AugmentedSystem::new(form);
                #[allow(clippy::cast_precision_loss)]
                let aug_cost = aug.factor_flops() + 4.0 * aug.factor_nnz() as f64;
                #[cfg(feature = "ipm-trace")]
                eprintln!(
                    "ipm-trace: augmented L={} flops={:.3e} in {:.3}s",
                    aug.factor_nnz(),
                    aug.factor_flops(),
                    t0.elapsed().as_secs_f64()
                );
                // The normal equations' pattern is a floor under their factor's size, so a split
                // whose pattern already outgrows the augmented factor is not worth analyzing —
                // unless the augmented factor is itself dense enough that a dense normal matrix
                // can still be cheaper (a fiftieth of its operations bounds the pattern then).
                #[allow(clippy::cast_precision_loss)]
                let pattern_budget = (2.0 * aug.factor_nnz() as f64).max(aug.factor_flops() / 50.0);
                // The two normal-equations systems are analyzed under the same budget and the
                // cheaper is taken when it is within the preference of the augmented system's
                // cost; only the system taken allocates its factor.
                let normal = NormalEquations::plan(form, pattern_budget);
                let column = ColumnEquations::plan(form, pattern_budget);
                #[cfg(feature = "ipm-trace")]
                if let Some(c) = &column {
                    eprintln!("ipm-trace: column-space system cost={:.3e}", c.cost());
                }
                let cap = NORMAL_PREFERENCE * aug_cost;
                let normal_cost = normal.as_ref().map_or(f64::INFINITY, |p| p.cost());
                let column_cost = column.as_ref().map_or(f64::INFINITY, |p| p.cost());
                match (normal, column) {
                    (_, Some(c)) if column_cost <= cap && column_cost < normal_cost => {
                        System::Column(Box::new(ColumnEquations::from_plan(form, c)))
                    }
                    (Some(p), _) if normal_cost <= cap => {
                        System::Normal(Box::new(NormalEquations::from_plan(form, p)))
                    }
                    _ => System::Augmented(Box::new(aug)),
                }
            }
        };
        let (n, m) = (form.n, form.m);
        let len = n + m;
        Self {
            system,
            theta: vec![1.0; n],
            m,
            n,
            preg: vec![0.0; n],
            aug_primal_reg: AUG_PRIMAL_REG,
            aug_dual_reg: AUG_DUAL_REG,
            rhs: vec![0.0; len],
            sol: vec![0.0; len],
            res: vec![0.0; len],
            trial: vec![0.0; len],
            tn: vec![0.0; n],
            tm: vec![0.0; m],
            #[cfg(feature = "ipm-trace")]
            trace_factor_secs: 0.0,
            #[cfg(feature = "ipm-trace")]
            trace_solve_secs: 0.0,
            #[cfg(feature = "ipm-trace")]
            trace_solves: 0,
        }
    }

    /// `"normal"`, `"augmented"` or `"column"`.
    pub(crate) fn kind(&self) -> &'static str {
        match self.system {
            System::Normal(_) => "normal",
            System::Augmented(_) => "augmented",
            System::Column(_) => "column",
        }
    }

    pub(crate) fn factor_nnz(&self) -> usize {
        match &self.system {
            System::Normal(s) => s.factor_nnz(),
            System::Augmented(s) => s.factor_nnz(),
            System::Column(s) => s.factor_nnz(),
        }
    }

    pub(crate) fn factor_flops(&self) -> f64 {
        match &self.system {
            System::Normal(s) => s.factor_flops(),
            System::Augmented(s) => s.factor_flops(),
            System::Column(s) => s.factor_flops(),
        }
    }

    pub(crate) fn matrix_nnz(&self) -> usize {
        match &self.system {
            System::Normal(s) => s.matrix_nnz(),
            System::Augmented(s) => s.matrix_nnz(),
            System::Column(s) => s.matrix_nnz(),
        }
    }

    pub(crate) fn dense_columns(&self) -> usize {
        match &self.system {
            System::Normal(s) => s.dense_columns(),
            System::Augmented(_) => 0,
            System::Column(s) => s.dense_columns(),
        }
    }

    /// Whether the system refused memory for the factor of the system in use: the last
    /// factorization is not usable.
    pub(crate) fn refused(&self) -> bool {
        match &self.system {
            System::Normal(s) => s.refused(),
            System::Augmented(s) => s.refused(),
            System::Column(s) => s.refused(),
        }
    }

    pub(crate) fn replaced_pivots(&self) -> usize {
        match &self.system {
            System::Normal(s) => s.replaced_pivots(),
            System::Augmented(s) => s.replaced_pivots(),
            System::Column(s) => s.replaced_pivots(),
        }
    }

    /// Factor the system for the scaling `theta` (`Θ`, positive per column) at the primal point
    /// `x`.
    pub(crate) fn factorize(&mut self, form: &IpmForm, theta: &[f64], x: &[f64]) {
        #[cfg(feature = "ipm-trace")]
        let t = std::time::Instant::now();
        self.factorize_inner(form, theta, x);
        #[cfg(feature = "ipm-trace")]
        {
            self.trace_factor_secs += t.elapsed().as_secs_f64();
        }
    }

    fn factorize_inner(&mut self, form: &IpmForm, theta: &[f64], x: &[f64]) {
        self.theta.copy_from_slice(theta);
        match &mut self.system {
            System::Normal(s) => s.factorize(form, theta, DUAL_REG, PIVOT_TOL),
            System::Column(s) => s.factorize(theta, DUAL_REG, PIVOT_TOL),
            System::Augmented(s) => {
                for j in 0..self.n {
                    self.preg[j] = self.aug_primal_reg / (1.0 + x[j].abs());
                    self.tn[j] = 1.0 / theta[j] + self.preg[j];
                }
                s.factorize(&self.tn, self.aug_dual_reg, AUG_PIVOT_REL, AUG_PIVOT_REG);
            }
        }
    }

    /// Wall seconds spent factoring and solving, and solves made (trace builds only).
    #[cfg(feature = "ipm-trace")]
    pub(crate) fn trace_totals(&self) -> (f64, f64, u64) {
        (
            self.trace_factor_secs,
            self.trace_solve_secs,
            self.trace_solves,
        )
    }

    /// Solve `−Θ⁻¹ dx + Aᵀ dy = rhat`, `A dx = rp` with the last factorization.
    pub(crate) fn solve(
        &mut self,
        form: &IpmForm,
        rhat: &[f64],
        rp: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
    ) {
        let (n, m) = (self.n, self.m);
        self.rhs[..n].copy_from_slice(rhat);
        self.rhs[n..].copy_from_slice(rp);
        // First solve.
        self.sol.copy_from_slice(&self.rhs);
        self.solve_regularized_in_sol(form);
        // Refinement, undoing any correction that hurts, until the residual is down to the
        // rounding level of the right-hand side.
        let rhs_norm = self.rhs.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let enough = REFINE_TARGET * (1.0 + rhs_norm);
        let mut res = self.residual_of_sol(form);
        for _ in 0..MAX_REFINE {
            if res <= enough {
                break;
            }
            // sol ← sol + K⁻¹ (rhs − K0 sol), keeping the previous solution in `trial`.
            self.trial.copy_from_slice(&self.sol);
            self.sol.copy_from_slice(&self.res);
            self.solve_regularized_in_sol(form);
            for k in 0..n + m {
                self.sol[k] += self.trial[k];
            }
            let next = self.residual_of_sol(form);
            #[cfg(feature = "ipm-trace")]
            eprintln!("ipm-trace:     refine res={res:.2e} -> {next:.2e}");
            if next >= res {
                self.sol.copy_from_slice(&self.trial);
                break;
            }
            let improved = next < 0.5 * res;
            res = next;
            if !improved {
                break;
            }
        }
        dx.copy_from_slice(&self.sol[..n]);
        dy.copy_from_slice(&self.sol[n..]);
    }

    /// Raise the augmented system's regularization to [`AUG_ESCALATED_REG`], once; `false` when
    /// the system is not the augmented one or was already escalated. The caller refactors.
    pub(crate) fn escalate_regularization(&mut self) -> bool {
        if !matches!(self.system, System::Augmented(_)) || self.aug_dual_reg >= AUG_ESCALATED_REG {
            return false;
        }
        self.aug_primal_reg = AUG_ESCALATED_REG;
        self.aug_dual_reg = AUG_ESCALATED_REG;
        true
    }

    /// Replace `sol` (holding a right-hand side `[r_d; r_p]`) by the regularized system's
    /// solution `[dx; dy]`.
    fn solve_regularized_in_sol(&mut self, form: &IpmForm) {
        #[cfg(feature = "ipm-trace")]
        let t = std::time::Instant::now();
        self.solve_regularized_inner(form);
        #[cfg(feature = "ipm-trace")]
        {
            self.trace_solve_secs += t.elapsed().as_secs_f64();
            self.trace_solves += 1;
        }
    }

    fn solve_regularized_inner(&mut self, form: &IpmForm) {
        let n = self.n;
        match &mut self.system {
            System::Augmented(s) => s.solve(&mut self.sol),
            System::Column(s) => s.solve(form, &self.theta, &mut self.sol),
            System::Normal(s) => {
                // dy = (A Θ Aᵀ)⁻¹ (r_p + A Θ r_d), dx = Θ (Aᵀ dy − r_d).
                for j in 0..n {
                    self.tn[j] = self.theta[j] * self.sol[j];
                }
                form.mul(&self.tn, &mut self.tm);
                let (rd, dy) = self.sol.split_at_mut(n);
                for (d, &t) in dy.iter_mut().zip(&self.tm) {
                    *d += t;
                }
                s.solve(form, dy);
                form.mul_t(dy, &mut self.tn);
                for j in 0..n {
                    rd[j] = self.theta[j] * (self.tn[j] - rd[j]);
                }
            }
        }
    }

    /// `res = rhs − K₀ sol`; returns its infinity norm. For the normal equations `K₀` is the
    /// unregularized system, so the refinement also removes the dual regularization. For the
    /// augmented system `K₀` keeps the regularizations, which act as proximal terms centered at
    /// the current iterate (Altman & Gondzio 1999; Friedlander & Orban 2012), so the
    /// refinement removes the rounding and the pivots the factorization had to regularize.
    fn residual_of_sol(&mut self, form: &IpmForm) -> f64 {
        let n = self.n;
        let (aug, dr) = match self.system {
            System::Normal(_) | System::Column(_) => (false, 0.0),
            System::Augmented(_) => (true, self.aug_dual_reg),
        };
        let (dx, dy) = self.sol.split_at(n);
        form.mul_t(dy, &mut self.tn);
        form.mul(dx, &mut self.tm);
        let mut r = 0.0f64;
        for j in 0..n {
            let pr = if aug { self.preg[j] } else { 0.0 };
            let v = self.rhs[j] - (-dx[j] * (1.0 / self.theta[j] + pr) + self.tn[j]);
            self.res[j] = v;
            r = r.max(v.abs());
        }
        for i in 0..self.m {
            let v = self.rhs[n + i] - (self.tm[i] + dr * dy[i]);
            self.res[n + i] = v;
            r = r.max(v.abs());
        }
        r
    }
}
