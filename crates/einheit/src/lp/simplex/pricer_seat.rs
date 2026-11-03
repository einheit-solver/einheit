//! **The dual pricer through its interface.** When the solve's dual pricer is not one of the
//! loop's own (steepest edge, Devex, Dantzig, which run inline in `dual.rs`, `dse.rs` and
//! `devex.rs`), the loop calls it through [`DualPricer`](crate::lp::DualPricer): once per choice of the
//! leaving row and once per pivot. These are the three call sites.
//!
//! The pricer owns the whole choice: the positive-edge preference, a filter over the loop's own
//! pricers' candidates, is not armed for it. The loop keeps correctness whatever the pricer does. The view holds only the rows that may
//! leave — anti-cycling taboos masked, dual Bland not consulted at all — and a pick outside them,
//! or no pick while one exists, is replaced by the largest infeasibility and counted
//! ([`pricer_fallbacks`](super::dual_simplex::DualSimplex::pricer_fallbacks)).

use super::*;
use crate::lp::dual_pricing::{DualPivot, LeavingView};

impl Solver<'_> {
    /// Fill the pricer's view and ask it for the leaving row. Returns the same
    /// `(row, snap-bound, Δ, positive-edge override)` as
    /// [`dual_choose_leaving`](Self::dual_choose_leaving); positive-edge does not apply.
    pub(super) fn interface_choose_leaving(&mut self) -> Option<(usize, NonbasicAt, f64, bool)> {
        let feas = self.core.opts.feasibility_tol;
        let m = self.core.m;
        let mut any = false;
        for i in 0..m {
            let b = self.core.basis[i];
            let x = self.core.x[b];
            let below = self.core.lo[b] - x;
            let above = x - self.core.hi[b];
            let viol = if self.dual.dual_taboo_rows[i] || self.dual_cycle_tabooed(i) {
                0.0
            } else if below > feas {
                below
            } else if above > feas {
                above
            } else {
                0.0
            };
            any |= viol > 0.0;
            self.dual.pricer_view[i] = viol;
        }
        let dual = &mut self.dual;
        let pick = dual.pricer.as_mut().and_then(|p| {
            p.choose_leaving(&LeavingView {
                infeasibility: &dual.pricer_view,
            })
        });
        let row = match pick {
            Some(i) if i < m && self.dual.pricer_view[i] > 0.0 => i,
            None if !any => return None,
            _ => {
                self.dual.pricer_fallbacks += 1;
                let view = &self.dual.pricer_view;
                let mut best = None;
                let mut best_viol = 0.0;
                for (i, &v) in view.iter().enumerate() {
                    if v > best_viol {
                        best_viol = v;
                        best = Some(i);
                    }
                }
                best?
            }
        };
        let b = self.core.basis[row];
        let x = self.core.x[b];
        if self.core.lo[b] - x > feas {
            Some((row, NonbasicAt::Lower, self.core.lo[b] - x, false))
        } else {
            Some((row, NonbasicAt::Upper, self.core.hi[b] - x, false))
        }
    }

    /// `τ = B⁻¹ρ` for a pricer that requested it, from the `ρ` the accepted leaving row's BTRAN
    /// left in `rho_buf`.
    pub(super) fn interface_form_tau(&mut self) {
        if self.dual.pricer_tau.values.is_empty() {
            return;
        }
        self.core.orchestrator.ftran_sparse_dense_ok(
            &*self.core.basis_fact,
            &self.core.rho_buf,
            &mut self.dual.pricer_tau,
        );
    }

    /// Tell the pricer about the pivot on row `p` with entering column `col`. `refactorized`: a
    /// refactorization fell between forming `τ` and this pivot, so `τ` is withheld.
    pub(super) fn interface_update(&mut self, p: usize, col: &[f64], refactorized: bool) {
        let dual = &mut self.dual;
        let tau = (!dual.pricer_tau.values.is_empty() && !refactorized)
            .then_some(dual.pricer_tau.values.as_slice());
        if let Some(pricer) = dual.pricer.as_mut() {
            pricer.update(&DualPivot {
                row: p,
                column: col,
                rho_norm2: dual.pricer_rho_norm2,
                tau,
            });
        }
    }
}
