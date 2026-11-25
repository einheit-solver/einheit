//! Dual pricing — the dual simplex's leaving-row rule, as a component (ADR 0002 (Pluggable
//! strategies)).
//!
//! Where [`Pricing`](crate::lp::pricing::Pricing) is the *primal* entering-variable rule, a
//! [`DualPricer`] is its dual counterpart: which **basic** variable **leaves**. It is chosen once per
//! solve and called twice per dual pivot:
//!
//! - [`choose_leaving`](DualPricer::choose_leaving) picks a row from the rows that may leave — each
//!   with its primal infeasibility past tolerance, the rows that may not leave (feasible, or masked
//!   this pass by the loop's anti-cycling taboos) set to `0.0`;
//! - [`update`](DualPricer::update) is told about the pivot that followed, with the entering column
//!   `α = B⁻¹a_q`, the exact `‖ρ‖² = ‖B⁻ᵀe_r‖²` of the leaving row, and — only when the pricer asked
//!   for it — `τ = B⁻¹ρ`.
//!
//! A pricer owns its state (its edge weights) and declares at construction which costly quantities
//! it needs ([`DualPricerRequests`]); the loop computes only those. `τ` costs one FTRAN per pivot.
//! The loop also tells it when a phase starts ([`phase_start`](DualPricer::phase_start)), when the
//! basis is refactorized ([`refactorized`](DualPricer::refactorized)), and, on a persistent
//! warm-start handle, when a re-solve continues with the pricer of the previous solve
//! ([`resume`](DualPricer::resume)), so it can keep or reset its weights.
//!
//! ## The built-in pricers
//!
//! Three ship, matching the three [`EdgeWeightMode`](crate::lp::simplex::EdgeWeightMode) values:
//! - [`DualDantzig`] — the largest raw infeasibility `Δᵢ`. No state, nothing requested.
//! - [`DualSteepestEdge`] — `Δᵢ² / wᵢ` against edge weights `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`, maintained by the
//!   Forrest–Goldfarb update (Forrest & Goldfarb 1992), which needs `τ`. The default.
//! - [`DualDevex`] — the same scoring against reference-framework weights (Forrest & Goldfarb's
//!   dual Devex), which need no extra solve.
//!
//! Each declares, through [`DualPricerRequests::loop_rule`], the [`LoopRule`] the dual simplex runs
//! for it as part of its loop: the default steepest edge validates a chosen row's weight against
//! the exact `‖ρ‖²` before accepting it, recomputes weights after a refactorization, keeps candidate
//! lists, and may switch to Devex when steepest edge stops paying, all of which reach state only the
//! loop holds. The loop reads the declaration, not the pricer's type, so any pricer may ask for one
//! of these rules. The built-in pricers' [`choose_leaving`](DualPricer::choose_leaving) and
//! [`update`](DualPricer::update) methods implement the textbook rules over this interface and are
//! what a solve runs when the same rule is wrapped without its loop rule; the reported optimum is
//! the same either way.
//!
//! ## Semantics, not policy
//!
//! A dual pricer may pick *any* row that may leave — that only changes *which* optimal vertex and
//! how many iterations, never the optimum (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
//! The loop keeps correctness: dual Bland after enough degenerate steps overrides the pricer, and a
//! pick that is not a row that may leave — or no pick while one exists — is replaced by the
//! largest infeasibility.
// - [`DualSteepestEdge`] — `Δᵢ² / wᵢ` against edge weights `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`, maintained by the
//   Forrest–Goldfarb update (Forrest & Goldfarb 1992), which needs `τ`. The shipped carry.

use std::any::Any;

/// What a [`DualPricer`] asks of the loop. Default: nothing, and the pricer makes every choice
/// through [`choose_leaving`](DualPricer::choose_leaving).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DualPricerRequests {
    /// `τ = B⁻¹ρ`, the FTRAN of the leaving row's BTRAN image `ρ = B⁻ᵀe_r` — what the
    /// steepest-edge update needs. One extra FTRAN per pivot.
    pub tau: bool,
    /// One of the rules the loop runs with its own machinery ([`LoopRule`]). When set, the loop
    /// chooses the leaving row and maintains any edge weights itself, and does not call
    /// [`choose_leaving`](DualPricer::choose_leaving) or [`update`](DualPricer::update).
    pub loop_rule: Option<LoopRule>,
}

/// A leaving-row rule the dual simplex runs with machinery only it holds: candidate lists kept
/// across pivots, the steepest-edge weight's validation against the exact `‖ρ‖²` of a chosen row,
/// the exact recompute after a refactorization, and the switch to Devex when steepest edge stops
/// paying. A pricer requests one through [`DualPricerRequests::loop_rule`]; the built-in pricers
/// request theirs, which is how the loop runs them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LoopRule {
    /// The largest primal infeasibility `Δᵢ`.
    Dantzig,
    /// `Δᵢ² / wᵢ` against exact steepest-edge norms, maintained by the Forrest–Goldfarb update.
    SteepestEdge,
    /// `Δᵢ² / wᵢ` against Devex reference-framework weights.
    Devex,
}

/// The phase of the dual simplex a [`DualPricer`] is told is starting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DualPricerPhase {
    /// Dual phase 1: reaching a dual-feasible basis.
    Phase1,
    /// Dual phase 2: reaching primal feasibility from a dual-feasible basis.
    Phase2,
}

/// The rows a [`DualPricer`] chooses the leaving row from.
#[derive(Debug, Clone, Copy)]
pub struct LeavingView<'a> {
    /// Per basis row, the primal infeasibility of its basic variable past the feasibility tolerance:
    /// `> 0.0` for a row that may leave, `0.0` for one that may not.
    pub infeasibility: &'a [f64],
}

/// One dual pivot, as a [`DualPricer`]'s [`update`](DualPricer::update) sees it. Every vector is
/// indexed by basis row and taken before the pivot.
#[derive(Debug, Clone, Copy)]
pub struct DualPivot<'a> {
    /// The leaving row `r`.
    pub row: usize,
    /// The entering column `α = B⁻¹a_q`; the pivot element is `column[row]`.
    pub column: &'a [f64],
    /// `‖ρ‖² = ‖B⁻ᵀe_r‖²`, exact.
    pub rho_norm2: f64,
    /// `τ = B⁻¹ρ`, present when the pricer requested it and no refactorization intervened between
    /// forming it and this pivot.
    pub tau: Option<&'a [f64]>,
}

/// The dual simplex's leaving-row rule (ADR 0002 (Pluggable strategies)): a component chosen once
/// per solve. See the module docs.
pub trait DualPricer: Any + Send {
    /// The component's name, as [`Solution::composition`](crate::lp::Solution::composition) reports it.
    fn name(&self) -> &str {
        std::any::type_name::<Self>()
    }

    /// What the pricer needs the loop to compute at each pivot.
    fn requests(&self) -> DualPricerRequests {
        DualPricerRequests::default()
    }

    /// A solve over `rows` basis rows starts from a basis the pricer has not seen. Called once,
    /// before the first choice, unless the solve resumes a warm-start handle's pricer
    /// ([`resume`](Self::resume)).
    fn start(&mut self, rows: usize) {
        let _ = rows;
    }

    /// A warm re-solve on a persistent warm-start handle continues with the pricer the handle's
    /// previous solve left. `same_basis`: it enters on the basis that solve left on, so state kept
    /// for that basis (edge weights) is still current; otherwise the basis was restored from
    /// another statement. Default: forget everything, as [`start`](Self::start).
    fn resume(&mut self, rows: usize, same_basis: bool) {
        let _ = same_basis;
        self.start(rows);
    }

    /// A dual phase starts.
    fn phase_start(&mut self, phase: DualPricerPhase) {
        let _ = phase;
    }

    /// The basis was refactorized from scratch: the same basis, a fresh factorization. A pricer
    /// whose state drifts with the update sequence may resynchronize here.
    fn refactorized(&mut self) {}

    /// The leaving row: an index whose `view.infeasibility` is positive, or `None` when there is
    /// none.
    fn choose_leaving(&mut self, view: &LeavingView<'_>) -> Option<usize>;

    /// The pivot on the row this pricer chose has been taken.
    fn update(&mut self, pivot: &DualPivot<'_>) {
        let _ = pivot;
    }
}

/// The largest score `infeasibility[i]² / weight[i]` (`weight` empty: `infeasibility[i]`) over the
/// rows that may leave; the first of equal scores wins.
fn argmax(infeasibility: &[f64], weight: &[f64]) -> Option<usize> {
    let mut best = None;
    let mut best_score = 0.0_f64;
    for (i, &d) in infeasibility.iter().enumerate() {
        if d <= 0.0 {
            continue;
        }
        let score = if weight.is_empty() {
            d
        } else {
            d * d / weight[i]
        };
        if score > best_score {
            best_score = score;
            best = Some(i);
        }
    }
    best
}

/// The floor every maintained weight is held above, so a score never divides by zero.
const MIN_WEIGHT: f64 = 1e-4;

/// Dual Dantzig: the leaving row with the largest raw infeasibility `Δᵢ`. No state, no extra
/// solve — the cheap baseline and the steepest-edge oracle.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualDantzig;

impl DualPricer for DualDantzig {
    fn requests(&self) -> DualPricerRequests {
        DualPricerRequests {
            loop_rule: Some(LoopRule::Dantzig),
            ..DualPricerRequests::default()
        }
    }

    fn choose_leaving(&mut self, view: &LeavingView<'_>) -> Option<usize> {
        argmax(view.infeasibility, &[])
    }
}

/// Dual steepest edge: score each row by `Δᵢ² / wᵢ` with `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`, the edge weights the
/// Forrest–Goldfarb update keeps from `τ`. Far fewer iterations than Dantzig for one extra FTRAN
/// per pivot. The default; tuned by [`DseConfig`](crate::lp::simplex::DseConfig).
// Dual steepest edge: score each row by `Δᵢ² / wᵢ` with `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`, the edge weights the
// Forrest–Goldfarb update keeps from `τ`. Far fewer iterations than Dantzig for one extra FTRAN
// per pivot. The shipped carry; tuned by [`DseConfig`](crate::lp::simplex::DseConfig).
#[derive(Debug, Default, Clone)]
pub struct DualSteepestEdge {
    weight: Vec<f64>,
}

impl DualPricer for DualSteepestEdge {
    fn requests(&self) -> DualPricerRequests {
        DualPricerRequests {
            tau: true,
            loop_rule: Some(LoopRule::SteepestEdge),
        }
    }

    fn start(&mut self, rows: usize) {
        self.weight.clear();
        self.weight.resize(rows, 1.0);
    }

    /// Keeps the weights on the basis they were maintained for; resets them on a restored basis.
    fn resume(&mut self, rows: usize, same_basis: bool) {
        if !same_basis || self.weight.len() != rows {
            self.start(rows);
        }
    }

    fn choose_leaving(&mut self, view: &LeavingView<'_>) -> Option<usize> {
        argmax(view.infeasibility, &self.weight)
    }

    /// `w_r ← ‖ρ‖² / α_r²`; for `i ≠ r`, `w_i ← max(w_i − 2(α_i/α_r)τ_i + (α_i/α_r)²‖ρ‖², ε)`.
    fn update(&mut self, pivot: &DualPivot<'_>) {
        let r = pivot.row;
        let alpha_r = pivot.column[r];
        if alpha_r == 0.0 {
            return;
        }
        let rho2 = pivot.rho_norm2;
        if let Some(tau) = pivot.tau {
            for (i, (&a, &t)) in pivot.column.iter().zip(tau).enumerate() {
                if i == r || a == 0.0 {
                    continue;
                }
                let k = a / alpha_r;
                self.weight[i] = (self.weight[i] - 2.0 * k * t + k * k * rho2).max(MIN_WEIGHT);
            }
        }
        self.weight[r] = (rho2 / (alpha_r * alpha_r)).max(MIN_WEIGHT);
    }
}

/// Dual Devex: score each row by `Δᵢ² / wᵢ` against reference-framework weights rather than exact
/// edge norms. Every weight starts at `1`, and each pivot raises the weights on the entering
/// column's support to at least `(α_i/α_r)² w_r`, so Devex needs no extra solve.
///
/// Default-off. Its role in the slipstream configuration is the *destination* — the rule a
/// DSE-affordability switch can fall back to on instances where the steepest-edge tax does not pay.
#[derive(Debug, Default, Clone)]
pub struct DualDevex {
    weight: Vec<f64>,
}

impl DualPricer for DualDevex {
    fn requests(&self) -> DualPricerRequests {
        DualPricerRequests {
            loop_rule: Some(LoopRule::Devex),
            ..DualPricerRequests::default()
        }
    }

    fn start(&mut self, rows: usize) {
        self.weight.clear();
        self.weight.resize(rows, 1.0);
    }

    /// Keeps the reference framework on the basis it was built for; resets it otherwise.
    fn resume(&mut self, rows: usize, same_basis: bool) {
        if !same_basis || self.weight.len() != rows {
            self.start(rows);
        }
    }

    fn choose_leaving(&mut self, view: &LeavingView<'_>) -> Option<usize> {
        argmax(view.infeasibility, &self.weight)
    }

    /// `w_i ← max(w_i, (α_i/α_r)² w_r)` for `i ≠ r`, then `w_r ← max(w_r / α_r², 1)`.
    fn update(&mut self, pivot: &DualPivot<'_>) {
        let r = pivot.row;
        let alpha_r = pivot.column[r];
        if alpha_r == 0.0 {
            return;
        }
        let wr = self.weight[r];
        for (i, &a) in pivot.column.iter().enumerate() {
            if i == r || a == 0.0 {
                continue;
            }
            let k = a / alpha_r;
            self.weight[i] = self.weight[i].max(k * k * wr);
        }
        self.weight[r] = (wr / (alpha_r * alpha_r)).max(1.0);
    }
}

/// How a solve chooses its dual pricer: by name, through a constructor that builds a fresh pricer
/// for every solve. Set it on [`Options::dual_pricer`](crate::lp::simplex::Options::dual_pricer) to run
/// a pricer the [`EdgeWeightMode`](crate::lp::simplex::EdgeWeightMode) selector cannot name.
#[derive(Clone)]
pub struct DualPricerFactory {
    name: std::sync::Arc<str>,
    make: std::sync::Arc<dyn Fn() -> Box<dyn DualPricer> + Send + Sync>,
}

impl DualPricerFactory {
    /// A factory named `name` whose pricers `make` builds.
    pub fn new(
        name: impl Into<std::sync::Arc<str>>,
        make: impl Fn() -> Box<dyn DualPricer> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            make: std::sync::Arc::new(make),
        }
    }

    /// The name the factory was registered under.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// A fresh pricer for one solve.
    #[must_use]
    pub fn make(&self) -> Box<dyn DualPricer> {
        (self.make)()
    }
}

impl std::fmt::Debug for DualPricerFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualPricerFactory")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dantzig_picks_the_largest_infeasibility_and_skips_rows_that_may_not_leave() {
        let view = LeavingView {
            infeasibility: &[0.0, 2.0, 5.0, 5.0, 0.0],
        };
        assert_eq!(DualDantzig.choose_leaving(&view), Some(2));
        let none = LeavingView {
            infeasibility: &[0.0, 0.0],
        };
        assert_eq!(DualDantzig.choose_leaving(&none), None);
    }

    /// One pivot of the steepest-edge update on `B = I`: the new weights are the exact
    /// `‖B'⁻ᵀeᵢ‖²` of the next basis.
    #[test]
    fn the_steepest_edge_update_is_exact_on_an_identity_basis() {
        // B = I, entering column a_q = (2, 1, 0): B' = [a_q, e_1, e_2]. ρ = e_0, τ = e_0.
        let mut p = DualSteepestEdge::default();
        p.start(3);
        let column = [2.0, 1.0, 0.0];
        let tau = [1.0, 0.0, 0.0];
        p.update(&DualPivot {
            row: 0,
            column: &column,
            rho_norm2: 1.0,
            tau: Some(&tau),
        });
        // B'⁻¹ rows: e_0/2, e_1 − e_0/2, e_2 → norms² 0.25, 1.25, 1.
        assert_eq!(p.weight, vec![0.25, 1.25, 1.0]);
    }
}
