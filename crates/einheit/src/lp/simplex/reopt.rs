//! **The LP↔B&B reoptimization entry** (surfaces 1+2, the build): solve a node
//! relaxation by a dual warm start from a parent basis instead of a cold solve.
//!
//! The contract is **stateless by design**: the root `Model` stays immutable and shared; each call
//! carries the node's warm state — the parent's per-variable [`BasisStatus`] statement plus the
//! node's **absolute** bound overrides. v1 semantics, deliberately bounded: the internal `[A|−I]`
//! form is rebuilt and the restored basis is cold-refactorized every call, DSE weights reset to
//! unit — and [`LpReopt`], the persistent handle, is the same path minus exactly those three costs
//! when the child's basis is the one the handle holds; presolve/scaling are **not** applied here
//! (the caller owns the model space — LP presolve is not MIP-sound).
//!
//! Mechanics of the dual warm start: restore the basis *selection* → fresh LU (a
//! restore that factorizes **singular** is abandoned to the all-logical start — the cold dual from
//! `B = −I` — never the O(m³) exact repair; observable via `Solution::warm_restart_abandoned`) →
//! park nonbasics on their restored sides against the node bounds → cost-shifting dual phase 1,
//! which on a dual-feasible parent basis is a **pivot-free no-op** (zero shifts — phase 1 skipped)
//! → dual phase 2 → the ordinary handoff. A stale/donated basis that is *not* dual-feasible falls
//! back to real phase-1 work inside the same call — never an error, observable via
//! `Solution::phases.primal2.iters > 0` (the post-shift cleanup) rather than a failed solve.

use super::*;
use crate::lp::solution::BasisStatus;

/// The warm state a node hands [`reoptimize`]: the parent's basis statement plus this node's
/// **absolute** bound overrides, applied on top of `lp`'s bounds at entry.
///
/// `basis` borrows the parent's [`Solution::var_status`] unchanged (surface 3 round-trips into
/// surface 2 with no copy); `bound_changes` is the node's accumulated path-delta — `(col, lo, hi)`
/// with **structural** column indices.
#[derive(Debug, Clone, Copy)]
pub struct WarmStart<'a> {
    /// Per-variable basis statement, length `ntot = n + m` (structurals then logicals) — exactly
    /// [`Solution::var_status`] of the parent solve.
    pub basis: &'a [BasisStatus],
    /// Absolute node bounds `(col, lo, hi)` overriding `lp`'s column bounds, `col < n`.
    pub bound_changes: &'a [(usize, f64, f64)],
}

/// Solve `lp` by the **primal** simplex from the basis statement `warm.basis` (`warm`'s node
/// bounds applied first).
///
/// The counterpart of [`reoptimize`] for a starting basis that is primal feasible or nearly so but
/// not dual feasible — the basis a crossover hands over after pushing an interior solution to a
/// vertex. Primal phase 1 removes whatever bound violations remain, then primal phase 2 drives
/// out the dual infeasibilities from there; the dual entry would instead shift costs to reach
/// dual feasibility and lose the primal feasibility the starting basis already has.
///
/// Runs the shipped primal composition on the model as given (no presolve, no scaling). A
/// statement that factorizes singular is abandoned to the all-logical start, as in
/// [`reoptimize`].
#[must_use]
pub fn reoptimize_primal(lp: &Model, warm: &WarmStart, opts: &Options) -> Solution {
    let opts = Options {
        driver: Driver::Primal,
        start_crash: false,
        ..opts.clone()
    };
    Solver::build(
        lp,
        &opts,
        SolverSeed::Fresh(Box::new(fresh_lu(lp, &opts))),
        Box::new(Devex::new()),
        opts.primal_ratio_test.rule(),
        Box::new(Serial),
        DualCaps::resolve(&opts),
    )
    .warm_run_primal(warm)
}

/// The route's race (`ReoptDualForm::Auto`): the shipped arm's pivots in the first round. The
/// work they take ([`Solution::work`]) is the first round's target, which every later round
/// doubles. A granularity — the outcome is all but independent of it — not a fitted value.
const RACE_FIRST_CHUNK: u64 = 32;

/// Solve `lp` under `warm`'s node bounds by dual warm-start from `warm.basis` (surfaces 1+2).
///
/// Runs the **carry composition** ([`SparseLu`] + the dual driver) directly — no presolve, no
/// scaling (the caller owns the model space; see the contract page). `opts.driver` must be
/// [`Driver::Dual`]; the phase-1 *selection* in `opts` is irrelevant here (a warm start enters
/// through the cost-shift path, which is a no-op on a dual-feasible parent basis).
///
/// Returns the ordinary [`Solution`]: status / objective (the node dual bound) / `x` (for
/// branching) / `farkas_ray` on Infeasible (surface 4) / `var_status` + `basic_vars` for the
/// children (surface 3).
#[must_use]
pub fn reoptimize(lp: &Model, warm: &WarmStart, opts: &Options) -> Solution {
    warm_dispatch(
        lp,
        opts,
        SolverSeed::Fresh(Box::new(fresh_lu(lp, opts))),
        warm,
        WarmEntry::default(),
    )
    .0
}

/// The factorization a stateless call starts from, with the narrow-reopt DSE routing applied.
fn fresh_lu(lp: &Model, opts: &Options) -> SparseLu {
    let basis = SparseLu::new(lp.num_rows());
    narrow_reopt_hint(&basis, lp, opts);
    basis
}

/// narrow-reopt DSE routing: below the bar, this re-solve's DSE recomputes take the per-row
/// hyper-sparse kernel — on tiny warm solves the batched pass's fixed setup never amortizes. One
/// compare per re-solve, before the solve begins; `None` (the default) leaves the basis untouched —
/// byte-identical. Not per-instance prediction (the entry stays prediction-free): the bar is a
/// hand-picked constant.
// narrow-reopt DSE routing: below the bar, this re-solve's DSE recomputes take the per-row
// hyper-sparse carry kernel — on tiny warm solves the batched pass's fixed setup never amortizes
// (measured as a node-leg regression). One compare per re-solve, before
// the solve begins; `None` (the default) leaves the basis untouched — byte-identical carry. NOT
// per-instance prediction (the entry stays prediction-free — is rung 2): the bar is a hand-picked
// constant, so this belongs to plain einheit.
fn narrow_reopt_hint(basis: &dyn Basis, lp: &Model, opts: &Options) {
    if opts
        .dse_reopt_per_row_below
        .is_some_and(|bar| lp.num_rows() < bar)
    {
        basis.set_dse_recompute_batched_hint(false);
    }
}

/// The persistent warm-start handle: one solver's internal form, factorization and edge weights,
/// kept alive across the nodes of a dive and handed from one [`reoptimize`](Self::reoptimize) to
/// the next. A child warm-started from the basis the handle already holds — the common case, a
/// plunge from the node it just solved — skips the `[A|−I]` rebuild **and** the cold factorize:
/// the node's bounds are applied, the nonbasics re-parked, and the dual loop continues on the
/// parent's LU with the parent's steepest-edge weights, exactly as a branch-and-bound's LP engine
/// does. Any other basis statement restores and refactorizes as the stateless entry does.
///
/// Same call shape and same semantics as [`reoptimize`] otherwise — the root `Model` stays
/// immutable and is passed per call, the node's bounds are absolute overrides on top of it and
/// never leak into the next call, `opts` may differ per call (a per-node time limit), and the
/// returned [`Solution`] is the ordinary one. Observable: a re-solve on the handle's own basis
/// reports `refactorizes == 0` where the stateless entry reports at least one.
#[derive(Default)]
pub struct LpReopt {
    persist: Option<Persist>,
    /// The small-basis child's state (`Options::reopt_dual_form`): the model's dual form, the
    /// dual-form solver's persisted parts, and the fallback latch. Built on the first child that
    /// asks for it; dropped by `clear`.
    dual_dive: Option<super::small_basis::DualDive>,
    /// The root solve's pivot count — the warm child's pivot budget under
    /// `Options::reopt_pivot_budget`. `None` until the caller says (`set_root_pivots`), and then
    /// no budget is armed: the handle never sees the root solve itself.
    root_pivots: Option<u64>,
    /// The root solve's dual steepest-edge weights, per **variable** (the weight of the row each
    /// basic variable held; 0 for a nonbasic), told by the caller (`set_root_edge_weights`). The
    /// small-basis child seeds its exact primal steepest-edge weights from them: a dual column's
    /// norm over the slack part is the primal row's weight.
    root_edge_weight: Vec<f64>,
    /// The route's decision for this dive (`ReoptDualForm::Auto`): `Some(true)` the dual form,
    /// `Some(false)` the shipped child, `None` not yet raced.
    route_latch: Option<bool>,
    /// The work the race spent, both arms together, when the dual form won it: a later child the
    /// dual form has not concluded within that much work leaves the dual form to the shipped
    /// child, for the rest of the dive.
    race_work: Option<u64>,
    /// Latched by the first budget abort: every later child prices on steepest-edge, the
    /// inherited weights, for the rest of the dive.
    steepest_latched: bool,
    /// How many children this handle aborted on their budget and re-entered on steepest-edge.
    budget_aborts: u64,
    /// The root's optimal basis statement (`Options::reopt_root_restart`): the parent statement
    /// of the dive's first child, the one point of the dive that did not come out of the chain.
    /// Captured on that child; a child that spends the root's pivots re-enters from it.
    root_basis: Option<Vec<BasisStatus>>,
    /// Set by `set_root_pivots`: the next child is the dive's first, and its parent statement is
    /// the root's basis.
    root_basis_pending: bool,
    /// Whether this call's child may restart from the root's basis: every child but the first,
    /// whose own start is the root's basis.
    root_restart_armed: bool,
    /// How many children this handle restarted from the root's basis.
    root_restarts: u64,
    /// How many children reached the root's pivot count and went on from their own point,
    /// which was closer to feasible than the root's basis.
    root_restarts_declined: u64,
    /// How many children of a dive latched onto the dual form left it for the shipped child.
    latched_fallbacks: u64,
    /// Latched by the first τ-cost abort (`Options::reopt_tau_guard`): every later child prices
    /// on a fresh Devex framework for the rest of the dive — the dive's children have shown
    /// steepest-edge's extra solve is dense on the bases they inherit.
    devex_latched: bool,
    /// How many children this handle aborted on their τ cost and re-entered on Devex.
    tau_guard_aborts: u64,
}

impl LpReopt {
    /// An empty handle; the first [`reoptimize`](Self::reoptimize) builds and keeps the solver.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether a previous solve's parts are held — the next call on the same basis is the fast path.
    #[must_use]
    pub fn is_warm(&self) -> bool {
        self.persist.is_some()
    }

    /// Drop the held parts; the next call rebuilds from scratch (a different model, or a reset).
    /// The root's pivot count and the steepest-edge latch are dropped with them.
    pub fn clear(&mut self) {
        self.persist = None;
        self.dual_dive = None;
        self.root_edge_weight.clear();
        self.route_latch = None;
        self.race_work = None;
        self.root_pivots = None;
        self.root_basis = None;
        self.root_basis_pending = false;
        self.steepest_latched = false;
        self.devex_latched = false;
    }

    /// Tell the handle how many pivots the dive's **root** solve took: the pivot budget every
    /// Devex child gets under [`Options::reopt_pivot_budget`]. Without it no budget is armed.
    pub fn set_root_pivots(&mut self, pivots: u64) {
        self.root_pivots = Some(pivots);
        // the next child is the dive's first: its parent statement is the root's basis, which
        // the root restart re-enters from (`Options::reopt_root_restart`).
        self.root_basis = None;
        self.root_basis_pending = true;
    }

    /// Tell the handle the root solve's dual steepest-edge weights: `row_weights[r]` is the weight
    /// of row `r`, `basic_vars[r]` the variable basic there (`Solution::dse_weights`,
    /// `Solution::basic_vars`). The small-basis child (`Options::reopt_dual_form`) seeds its exact
    /// primal steepest-edge frame from them; without them it starts from unit weights.
    pub fn set_root_edge_weights(
        &mut self,
        row_weights: &[f64],
        basic_vars: &[usize],
        ntot: usize,
    ) {
        let mut by_var = vec![0.0; ntot];
        for (&w, &v) in row_weights.iter().zip(basic_vars) {
            if v < ntot {
                by_var[v] = w;
            }
        }
        self.root_edge_weight = by_var;
    }

    /// The root pivot count the handle was told, if any.
    #[must_use]
    pub fn root_pivots(&self) -> Option<u64> {
        self.root_pivots
    }

    /// Whether a budget abort has latched this handle onto steepest-edge for the rest of the dive.
    #[must_use]
    pub fn steepest_latched(&self) -> bool {
        self.steepest_latched
    }

    /// How many children of a dive the race latched onto the dual form left it, past the race's
    /// spend or short of the optimum, for the shipped child.
    #[must_use]
    pub fn latched_fallbacks(&self) -> u64 {
        self.latched_fallbacks
    }

    /// How many children this handle aborted on their pivot budget and re-entered on
    /// steepest-edge.
    #[must_use]
    pub fn budget_aborts(&self) -> u64 {
        self.budget_aborts
    }

    /// How many children this handle restarted from the root's basis
    /// (`Options::reopt_root_restart`).
    #[must_use]
    pub fn root_restarts(&self) -> u64 {
        self.root_restarts
    }

    /// How many children reached the root's pivot count and went on from their own point,
    /// closer to feasible than the root's basis (`Options::reopt_root_restart`).
    #[must_use]
    pub fn root_restarts_declined(&self) -> u64 {
        self.root_restarts_declined
    }

    /// Whether a τ-cost abort has latched this handle onto Devex for the rest of the dive.
    #[must_use]
    pub fn devex_latched(&self) -> bool {
        self.devex_latched
    }

    /// How many children this handle aborted on their τ cost and re-entered on Devex.
    #[must_use]
    pub fn tau_guard_aborts(&self) -> u64 {
        self.tau_guard_aborts
    }

    /// Solve `lp` under `warm`'s node bounds from `warm.basis`, reusing what the previous call
    /// on this handle left. See [`reoptimize`] for the contract; `lp` must be the model every
    /// previous call used (a different variable count is a panic, not a silent restart).
    #[must_use]
    pub fn reoptimize(&mut self, lp: &Model, warm: &WarmStart, opts: &Options) -> Solution {
        // The root restart (`Options::reopt_root_restart`): the dive's first child starts from the
        // root's basis, so it keeps that statement and is never restarted itself.
        let first_child = std::mem::take(&mut self.root_basis_pending);
        if first_child && opts.reopt_root_restart {
            self.root_basis = Some(warm.basis.to_vec());
        }
        self.root_restart_armed = !first_child;
        // The small-basis child (`Options::reopt_dual_form`): the child re-solved on the model's
        // LP dual from the parent's basis carried onto that form. A node the dual form cannot
        // carry hands back `None` and the shipped child below solves it; the fallback is
        // observable per node on `Solution::reopt_form`.
        let dual_form = match opts.reopt_dual_form {
            ReoptDualForm::On => true,
            ReoptDualForm::Off => false,
            ReoptDualForm::Auto => match self.route_latch {
                Some(latched) => latched,
                // a dive whose dual form has the smaller basis is raced on its first child; a
                // wider one takes the shipped child without asking.
                None if lp.num_rows() > lp.num_cols() => return self.race_forms(lp, warm, opts),
                None => {
                    self.route_latch = Some(false);
                    false
                }
            },
        };
        let mut spent = (0u64, 0u64);
        if dual_form {
            // A dive the race latched onto the dual form gives each later child the race's
            // whole spend: the race measured the dual form on the first child only.
            let cap = if self.route_latch == Some(true) {
                self.race_work
            } else {
                None
            };
            let root_edge_weight = std::mem::take(&mut self.root_edge_weight);
            let dive = self
                .dual_dive
                .get_or_insert_with(|| super::small_basis::DualDive::new(lp));
            let out = dive.reoptimize(lp, warm, opts, &root_edge_weight, cap);
            self.root_edge_weight = root_edge_weight;
            match out {
                // Past its cap, or ending anywhere but the optimum, a latched child is decided by
                // the shipped child, which the dive keeps from here, as when the shipped child
                // wins the race.
                Some(sol)
                    if cap.is_some()
                        && sol.status != Status::Optimal
                        && sol.iters < opts.max_iters =>
                {
                    spent = (sol.iters, sol.work);
                    self.route_latch = Some(false);
                    self.dual_dive = None;
                    self.race_work = None;
                    self.latched_fallbacks += 1;
                }
                Some(sol) => return sol,
                None => {}
            }
        }
        let mut sol = self.reoptimize_primal_form(lp, warm, opts, None);
        sol.iters += spent.0;
        sol.work += spent.1;
        sol.reopt_form = Some(crate::lp::solution::ReoptForm::Primal);
        sol
    }

    /// The route's race on a dive's first child, both forms interleaved in rounds **of equal
    /// work** ([`Solution::work`] — the elements the solves, the PRICE passes and the scans touch,
    /// a deterministic count): the shipped child runs [`RACE_FIRST_CHUNK`] pivots and the work they
    /// take is the first round's target; each arm then runs until its own work reaches the
    /// round's target, the shipped child first, and the target doubles each round until one arm
    /// concludes. Each arm re-enters on the basis its round left it at (the persisted parts carry
    /// it), so the loser's spend is at most one round more than the winner's, whichever wins: the
    /// race costs about the winner's child twice, never the loser's child in full, and a form
    /// whose pivots cost more than the other's is given fewer of them — the exchange rate is what
    /// each arm's pivots are measured to cost, not the row counts. A dual form that concludes
    /// takes the dive (its solution, the same optimum, is returned and the handle continues on the
    /// dual form); a shipped child that concludes first, or a dual form that cannot carry the
    /// node, drops the dual form and the dive continues on the shipped path. Both arms' pivots and
    /// work are spent and both are reported (`Solution::reopt_race`,
    /// `Solution::reopt_race_work`); the decision reads counts, never a clock, so the same dive
    /// takes the same form every run.
    fn race_forms<'s>(&mut self, lp: &'s Model, warm: &WarmStart, opts: &'s Options) -> Solution {
        let (mut shipped_iters, mut dual_iters) = (0u64, 0u64);
        let (mut shipped_work, mut dual_work) = (0u64, 0u64);
        // the round's work target: unset until the shipped arm's first round measures it.
        let mut target: Option<u64> = None;
        // the shipped arm's own statement after its last round, for the re-entry.
        let mut shipped_basis: Option<Vec<BasisStatus>> = None;
        // the shipped arm paused at its last round's cut, resumed in place by the next round.
        let mut paused: Option<Box<PausedChild<'s>>> = None;
        // the shipped arm has not run yet; a pausable plan then runs it on a paused solver.
        let mut shipped_started = false;
        let mut dual_live = true;
        let mut dual_entered = false;
        loop {
            let shipped_left = opts.max_iters.saturating_sub(shipped_iters).max(1);
            // the first round is pivots, every later one the work its target leaves this arm.
            let (round_iters, round_cap) = match target {
                None => (RACE_FIRST_CHUNK.min(shipped_left), None),
                Some(w) => (shipped_left, Some(w.saturating_sub(shipped_work))),
            };
            if round_cap != Some(0) {
                let round = Options {
                    max_iters: round_iters,
                    ..opts.clone()
                };
                // The shipped arm's round: on its paused solver while it has one — the first
                // round enters it, every later one resumes it where the last cut stopped it —
                // and otherwise re-entered from the basis its last round left.
                let first = !shipped_started;
                shipped_started = true;
                let pausing = if first {
                    self.enter_paused(lp, warm, opts)
                } else {
                    paused.take()
                };
                let shipped = if let Some(mut child) = pausing {
                    match child.round(first, target) {
                        Ok(()) => {
                            // the cut: the paused solver holds the arm's whole spend so far.
                            shipped_iters = child.solver.core.iters;
                            shipped_work = child.solver.core.work_done();
                            paused = Some(child);
                            None
                        }
                        Err(status) => {
                            // anything but a cut ends the paused solve, and a stop the race
                            // cannot resume leaves the arm to the re-entering rounds.
                            let PausedChild {
                                solver,
                                entered,
                                plan,
                            } = *child;
                            let (mut sol, persist) = solver.warm_conclude(entered, status);
                            self.persist = Some(persist);
                            sol.reopt_pricer = Some(opts.edge_weight);
                            // this round's share of the paused solve's totals, as a re-entering
                            // round would report it.
                            sol.iters -= shipped_iters;
                            sol.work = sol.work.saturating_sub(shipped_work);
                            Some(self.after_child(lp, warm, &round, &plan, sol, round_cap))
                        }
                    }
                } else {
                    let entry = WarmStart {
                        basis: shipped_basis.as_deref().unwrap_or(warm.basis),
                        bound_changes: warm.bound_changes,
                    };
                    Some(self.reoptimize_primal_form(lp, &entry, &round, round_cap))
                };
                if let Some(mut shipped) = shipped {
                    shipped_iters += shipped.iters;
                    shipped_work += shipped.work;
                    if shipped.status != Status::IterationLimit || shipped_iters >= opts.max_iters {
                        // the shipped child concluded (or the caller's cap is spent): the dive
                        // stays on the shipped path.
                        self.route_latch = Some(false);
                        self.dual_dive = None;
                        shipped.iters = shipped_iters;
                        shipped.work = shipped_work;
                        shipped.reopt_form = Some(crate::lp::solution::ReoptForm::Primal);
                        shipped.reopt_race = Some(dual_iters);
                        shipped.reopt_race_work = Some(dual_work);
                        return shipped;
                    }
                    shipped_basis = Some(std::mem::take(&mut shipped.var_status));
                }
            }
            // never a zero target: a round with nothing to spend could not move either arm.
            let w = *target.get_or_insert(shipped_work.max(1));
            if dual_live && dual_work < w {
                let dual_left = opts.max_iters.saturating_sub(dual_iters).max(1);
                let dual_round = Options {
                    max_iters: dual_left,
                    ..opts.clone()
                };
                let root_edge_weight = std::mem::take(&mut self.root_edge_weight);
                let built = self.dual_dive.is_none();
                let dive = self
                    .dual_dive
                    .get_or_insert_with(|| super::small_basis::DualDive::new(lp));
                if built {
                    // building the dual form is the dual arm's work too.
                    dual_work += dive.build_work();
                }
                let cap = Some(w.saturating_sub(dual_work).max(1));
                let out = if dual_entered {
                    dive.resume(lp, warm, &dual_round, cap)
                } else {
                    dive.reoptimize(lp, warm, &dual_round, &root_edge_weight, cap)
                };
                dual_entered = true;
                self.root_edge_weight = root_edge_weight;
                match out {
                    Some(mut dual) if dual.status == Status::Optimal => {
                        dual_iters += dual.iters;
                        dual_work += dual.work;
                        // the shipped arm loses paused: it ends where its last cut stopped it,
                        // and the handle keeps its parts as a re-entering round would leave them.
                        if let Some(child) = paused.take() {
                            let PausedChild {
                                solver, entered, ..
                            } = *child;
                            let (_, persist) =
                                solver.warm_conclude(entered, Status::IterationLimit);
                            self.persist = Some(persist);
                        }
                        self.route_latch = Some(true);
                        self.race_work = Some(shipped_work + dual_work);
                        dual.iters = dual_iters;
                        dual.work = dual_work;
                        dual.reopt_race = Some(shipped_iters);
                        dual.reopt_race_work = Some(shipped_work);
                        return dual;
                    }
                    Some(dual) if dual.status == Status::IterationLimit => {
                        dual_iters += dual.iters;
                        dual_work += dual.work;
                        if dual_iters >= opts.max_iters {
                            dual_live = false;
                            self.dual_dive = None;
                        }
                    }
                    // the form cannot carry the node, or says infeasible where the shipped child
                    // must decide: out of the race, the dive stays on the shipped path.
                    _ => {
                        dual_live = false;
                        self.dual_dive = None;
                    }
                }
            }
            target = Some(w.saturating_mul(2));
        }
    }

    /// The shipped child: the dual simplex on the model as given, from the parent's basis. A
    /// `work_cap` (the race's round) stops the child at the first loop top past that much work
    /// ([`Solution::work`]); a re-entry below spends what the aborted dispatch left of it, and the
    /// returned `work` counts both.
    fn reoptimize_primal_form(
        &mut self,
        lp: &Model,
        warm: &WarmStart,
        opts: &Options,
        work_cap: Option<u64>,
    ) -> Solution {
        let ntot = lp.num_cols() + lp.num_rows();
        let plan = self.child_plan(lp, opts);
        let child_opts;
        let child = if plan.devex_child && opts.edge_weight != EdgeWeightMode::DualDevex {
            child_opts = Options {
                edge_weight: EdgeWeightMode::DualDevex,
                max_iters: plan.budget.unwrap_or(opts.max_iters),
                ..opts.clone()
            };
            &child_opts
        } else if let Some(b) = plan.budget {
            child_opts = Options {
                max_iters: b,
                ..opts.clone()
            };
            &child_opts
        } else {
            opts
        };
        if let (Some(budget), None, false) = (plan.root_restart, work_cap, plan.tau_guard) {
            return self.child_with_root_check(lp, warm, opts, &plan, budget);
        }
        let seed = self.take_seed(lp, child, ntot);
        let (mut sol, persist) = warm_dispatch(lp, child, seed, warm, plan.entry(work_cap));
        self.persist = Some(persist);
        sol.reopt_pricer = Some(child.edge_weight);
        self.after_child(lp, warm, opts, &plan, sol, work_cap)
    }

    /// The shipped child under the root restart (`Options::reopt_root_restart`): run on a live
    /// solver until it concludes or spends `budget` (the root's pivot count). At the budget the
    /// root's basis is entered on a second solver under the same node bounds, and the child goes
    /// on from whichever point is closer to feasible — the sum of primal infeasibilities, the
    /// same measure on both: the root's basis when it starts closer (the restart), the paused
    /// child resumed in place otherwise, pivot for pivot as if never paused.
    fn child_with_root_check(
        &mut self,
        lp: &Model,
        warm: &WarmStart,
        opts: &Options,
        plan: &ChildPlan,
        budget: u64,
    ) -> Solution {
        let ntot = lp.num_cols() + lp.num_rows();
        let build = |seed| {
            Solver::build(
                lp,
                opts,
                seed,
                Box::new(Devex::new()),
                opts.primal_ratio_test.rule(),
                Box::new(Serial),
                DualCaps::resolve(opts),
            )
        };
        let seed = self.take_seed(lp, opts, ntot);
        let mut solver = build(seed);
        let Some(mut entered) = solver.warm_enter(warm, plan.entry(None)) else {
            let sol = solver.solve_no_rows();
            self.persist = Some(solver.into_persist());
            return sol;
        };
        solver.core.round_iter_cap = solver.core.iters.saturating_add(budget);
        let status = solver.warm_dual_loop(&mut entered, false);
        let paused = solver.paused_at_round_cut(status);
        solver.core.round_iter_cap = u64::MAX;
        let finish = |this: &mut Self, solver: Solver<'_>, entered: WarmEntered, status: Status| {
            let (mut sol, persist) = solver.warm_conclude(entered, status);
            this.persist = Some(persist);
            sol.reopt_pricer = Some(opts.edge_weight);
            sol
        };
        if !paused {
            return finish(self, solver, entered, status);
        }
        let Some(root) = self.root_basis.take() else {
            let status = solver.warm_dual_loop(&mut entered, true);
            return finish(self, solver, entered, status);
        };
        let warm_infeasibility = solver.primal_infeasibility();
        let mut restart = build(SolverSeed::Fresh(Box::new(fresh_lu(lp, opts))));
        let from_root = WarmStart {
            basis: &root,
            bound_changes: warm.bound_changes,
        };
        let entry = WarmEntry {
            exact_dse_on_entry: false,
            exact_dse_on_restore: true,
            tau_guard: false,
            work_cap: None,
        };
        let restarted = restart.warm_enter(&from_root, entry);
        self.root_basis = Some(root);
        match restarted {
            Some(mut restarted) if restart.primal_infeasibility() < warm_infeasibility => {
                let wasted = solver.core.iters;
                let wasted_work = solver.core.work_done();
                self.root_restarts += 1;
                let status = restart.warm_dual_loop(&mut restarted, false);
                let mut sol = finish(self, restart, restarted, status);
                sol.reopt_root_restart = Some(wasted);
                sol.work += wasted_work;
                sol
            }
            _ => {
                // the paused child is closer: it goes on exactly where the budget stopped it, and
                // the probe's entry is spent work.
                self.root_restarts_declined += 1;
                let probe_work = restart.core.work_done();
                let status = solver.warm_dual_loop(&mut entered, true);
                let mut sol = finish(self, solver, entered, status);
                sol.work += probe_work;
                sol
            }
        }
    }

    /// The race's shipped arm on a solver kept live between rounds: built on the handle's seed and
    /// entered on `warm`, ready for its first round. `None` when the plan is not pausable (a
    /// Devex child, or one under the pivot budget): that arm re-enters every round instead.
    fn enter_paused<'s>(
        &mut self,
        lp: &'s Model,
        warm: &WarmStart,
        opts: &'s Options,
    ) -> Option<Box<PausedChild<'s>>> {
        let plan = self.child_plan(lp, opts);
        if !plan.pausable() {
            return None;
        }
        let ntot = lp.num_cols() + lp.num_rows();
        let seed = self.take_seed(lp, opts, ntot);
        let mut solver = Solver::build(
            lp,
            opts,
            seed,
            Box::new(Devex::new()),
            opts.primal_ratio_test.rule(),
            Box::new(Serial),
            DualCaps::resolve(opts),
        );
        let Some(entered) = solver.warm_enter(warm, plan.entry(None)) else {
            // a model without rows is never raced (it has no more rows than columns); the
            // re-entering dispatch answers it.
            self.persist = Some(solver.into_persist());
            return None;
        };
        Some(Box::new(PausedChild {
            solver,
            entered,
            plan,
        }))
    }

    /// How the shipped child is priced and guarded: decided once, before its seed is taken.
    fn child_plan(&self, lp: &Model, opts: &Options) -> ChildPlan {
        // The child's pricer (`ReoptEdgeWeight`): decided from the parent's persisted τ regime
        // before the seed is consumed, and applied by dispatching this call with `edge_weight`
        // overridden — a fresh Devex framework on the parent's basis, never a mid-solve switch.
        let parent_tau = self.persist.as_ref().map_or(0.0, |p| p.parts.tau_density);
        // A latched handle prices every child the way its abort decided, for the rest of the
        // dive: on steepest-edge (the inherited weights) after a budget abort showed the
        // children are not short, on Devex after a τ-cost abort showed steepest-edge's extra
        // solve is dense on the bases they inherit. The two latches are exclusive by
        // construction — each is set only on a child the other could not have dispatched.
        let devex_child = self.devex_latched
            || (!self.steepest_latched
                && match opts.reopt_edge_weight {
                    ReoptEdgeWeight::Inherit => false,
                    ReoptEdgeWeight::Devex => true,
                    ReoptEdgeWeight::Auto => {
                        parent_tau >= super::dse::DSE_ABANDON_ABS_MIN_TAU_DENSITY
                            && lp.num_rows() as f64 >= super::dse::DSE_ABANDON_ABS_MIN_TAU_SUPPORT
                    }
                });
        // A steepest-edge child the handle has not latched either way runs under the τ-cost
        // guard: a budget-latched child was re-entered on steepest-edge because Devex ran long
        // and must not flip back, and a guard-latched child is on Devex already.
        let steepest_child = !devex_child && opts.edge_weight == EdgeWeightMode::DualSteepestEdge;
        let tau_guard = steepest_child && opts.reopt_tau_guard && !self.steepest_latched;
        // The pivot budget: a Devex child gets `reopt_pivot_budget_ratio` of the root's own pivot
        // count as its `max_iters` (never more than the caller's cap); spending it is the abort
        // signal below. Armed only when the budget is on, the child prices on Devex, and the
        // root's count is known.
        let budget = (opts.reopt_pivot_budget && devex_child)
            .then_some(self.root_pivots)
            .flatten()
            .map(|root| scaled_budget(root, opts.reopt_pivot_budget_ratio))
            .filter(|&b| b < opts.max_iters);
        // The root restart: a steepest-edge child after the dive's first gets the root's own
        // pivot count; spending it is the check in `child_with_root_check`. Armed only when the
        // restart is on, the root's count and basis are known, and the child is not the first.
        let root_restart = (opts.reopt_root_restart
            && steepest_child
            && self.root_restart_armed
            && self.root_basis.is_some())
        .then_some(self.root_pivots)
        .flatten()
        .filter(|&b| b < opts.max_iters);
        ChildPlan {
            devex_child,
            steepest_child,
            tau_guard,
            budget,
            root_restart,
        }
    }

    /// The shipped child's dispatched solution, and the re-entries its guards order: the τ-cost
    /// abort's on Devex and the budget abort's on steepest-edge, each from `warm` under what
    /// `work_cap` leaves after the aborted dispatch's work.
    fn after_child(
        &mut self,
        lp: &Model,
        warm: &WarmStart,
        opts: &Options,
        plan: &ChildPlan,
        sol: Solution,
        work_cap: Option<u64>,
    ) -> Solution {
        let ntot = lp.num_cols() + lp.num_rows();
        // The τ-cost abort: the steepest-edge child measured its `τ = B⁻¹ρ` solve unaffordable
        // over its first pivots (`Options::reopt_tau_guard`) and stopped. Re-enter the SAME node
        // from the parent's basis on a fresh Devex framework — the sound shape, never a mid-solve
        // switch — and latch the handle onto Devex for the rest of the dive.
        if plan.tau_guard && sol.stop_reason == StopReason::TauCostAbort {
            let wasted = sol.iters;
            let wasted_work = sol.work;
            self.devex_latched = true;
            self.tau_guard_aborts += 1;
            let devex_opts = Options {
                edge_weight: EdgeWeightMode::DualDevex,
                ..opts.clone()
            };
            let seed = self.take_seed(lp, &devex_opts, ntot);
            let entry = WarmEntry {
                work_cap: work_cap.map(|c| c.saturating_sub(wasted_work).max(1)),
                ..WarmEntry::default()
            };
            let (mut sol, persist) = warm_dispatch(lp, &devex_opts, seed, warm, entry);
            self.persist = Some(persist);
            sol.reopt_pricer = Some(EdgeWeightMode::DualDevex);
            sol.reopt_tau_abort = Some(wasted);
            sol.work += wasted_work;
            return sol;
        }

        // The budget abort: the Devex child spent the root's pivots and did not conclude. It has
        // left the warm regime — re-enter the SAME node from the parent's basis on steepest-edge
        // with the weights re-established exactly for that basis (one all-row sweep), and latch
        // the handle onto steepest-edge for the rest of the dive. A cap the caller set (the time
        // limit, or a `max_iters` below the budget) is not the budget's signal and is returned as
        // it stands.
        let aborted = plan.budget.is_some_and(|b| {
            sol.status == Status::IterationLimit
                && sol.stop_reason == StopReason::IterationCap
                && sol.iters >= b
        });
        if !aborted {
            return sol;
        }
        let wasted = sol.iters;
        let wasted_work = sol.work;
        self.steepest_latched = true;
        self.budget_aborts += 1;
        let steep_opts;
        let steep = if opts.edge_weight == EdgeWeightMode::DualSteepestEdge {
            opts
        } else {
            steep_opts = Options {
                edge_weight: EdgeWeightMode::DualSteepestEdge,
                ..opts.clone()
            };
            &steep_opts
        };
        let seed = self.take_seed(lp, steep, ntot);
        let entry = WarmEntry {
            exact_dse_on_entry: true,
            exact_dse_on_restore: false,
            tau_guard: false,
            work_cap: work_cap.map(|c| c.saturating_sub(wasted_work).max(1)),
        };
        let (mut sol, persist) = warm_dispatch(lp, steep, seed, warm, entry);
        self.persist = Some(persist);
        sol.reopt_pricer = Some(steep.edge_weight);
        sol.reopt_budget_abort = Some(wasted);
        sol.work += wasted_work;
        sol
    }

    /// The seed the next dispatch starts from: the persisted parts when they fit this model,
    /// a fresh factorization on the first call.
    fn take_seed(&mut self, lp: &Model, opts: &Options, ntot: usize) -> SolverSeed {
        match self.persist.take() {
            Some(p) if p.parts.status.len() == ntot => {
                narrow_reopt_hint(&*p.basis_fact, lp, opts);
                SolverSeed::Persisted(Box::new(p))
            }
            Some(p) => panic!(
                "LpReopt holds a solver for {} variables; this model has {ntot} — use one handle \
                 per model (or `clear()` it)",
                p.parts.status.len()
            ),
            None => SolverSeed::Fresh(Box::new(fresh_lu(lp, opts))),
        }
    }
}

/// The warm child's pivot budget: `ceil(ratio x root_pivots)`, saturating.
///
/// `ratio == 1.0` is exactly `root_pivots` (the ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge) bar) for every count a solve can reach.
/// A ratio of zero — or a root that took no pivots — is a budget of zero, which aborts the first
/// Devex child on entry and prices the rest of the dive on steepest-edge; that is a meaningful
/// end of the sweep, not a degenerate case, so it is not floored away. A non-finite or negative
/// ratio reads as zero rather than panicking in the middle of a solve.
fn scaled_budget(root_pivots: u64, ratio: f64) -> u64 {
    let scaled = root_pivots as f64 * ratio;
    // Spelled out rather than `!(scaled > 0.0)`: NaN, a negative ratio and zero
    // all read as no budget, and no comparison here is a negated partial one.
    if scaled.is_nan() || scaled <= 0.0 {
        return 0;
    }
    if scaled >= u64::MAX as f64 {
        return u64::MAX;
    }
    // exact for every count a solve can reach: `root as f64` is lossless below 2^53 and `ratio
    // == 1.0` leaves it untouched, so the round-trip through f64 returns `root_pivots` itself.
    scaled.ceil() as u64
}

/// How a warm solve enters: the weight work the handle asks for before the first pivot, and
/// whether the τ-cost guard is up. The stateless entry and a Devex child take the default —
/// nothing re-established, no guard.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct WarmEntry {
    /// Re-establish the steepest-edge weights exactly for the basis the solve enters on,
    /// whatever the handle holds — the budget abort's re-entry, whose persisted weights are the
    /// aborted Devex child's framework, not edge norms.
    exact_dse_on_entry: bool,
    /// Re-establish them exactly only if the entry RESTORES the basis (a fresh handle, or a
    /// statement the handle does not hold) — where unit weights would otherwise stand in for the
    /// parent's. A child on the handle's own basis keeps the weights it holds.
    exact_dse_on_restore: bool,
    /// Arm the τ-cost guard (`Options::reopt_tau_guard`) on this child.
    tau_guard: bool,
    /// Stop the child at the first loop top past this much work ([`Solution::work`]) — the
    /// route's race round; `None`, every other entry, never stops on work.
    work_cap: Option<u64>,
}

/// How the handle dispatches a shipped child (`LpReopt::child_plan`): on a fresh Devex framework
/// or the inherited steepest-edge weights, under the τ-cost guard or not, and under the Devex
/// child's pivot budget or not.
struct ChildPlan {
    devex_child: bool,
    steepest_child: bool,
    tau_guard: bool,
    budget: Option<u64>,
    /// The steepest-edge child's root-restart budget (`Options::reopt_root_restart`).
    root_restart: Option<u64>,
}

impl ChildPlan {
    /// The child's warm entry under this plan, stopped at `work_cap` when the race sets one.
    fn entry(&self, work_cap: Option<u64>) -> WarmEntry {
        WarmEntry {
            exact_dse_on_entry: false,
            // A steepest-edge child entering on a RESTORED basis — the dive's first child on a
            // fresh handle, or a backtrack to a basis the handle does not hold — would otherwise
            // start on unit weights (`warm_run_persist` resets them on a restore). The parent's
            // exact norms are what "inherit" means, so they are re-established for that basis;
            // a child on the handle's own basis skips this and keeps the weights it holds.
            exact_dse_on_restore: self.steepest_child,
            tau_guard: self.tau_guard,
            work_cap,
        }
    }

    /// Whether the child runs on the caller's own options — no Devex override, no budget — so
    /// the race can pause it at a round's cut and resume it in place.
    fn pausable(&self) -> bool {
        !self.devex_child && self.budget.is_none() && self.root_restart.is_none()
    }
}

/// The route's race's shipped arm between rounds: its solver, live, paused at the last round's cut,
/// what its entry left for the conclusion, and the plan it was dispatched under. Each round
/// resumes the dual loop in place, so the arm pivots exactly as the unraced child would, wherever
/// the cuts fall.
struct PausedChild<'s> {
    solver: Solver<'s>,
    entered: WarmEntered,
    plan: ChildPlan,
}

impl PausedChild<'_> {
    /// Run one round: the first [`RACE_FIRST_CHUNK`] pivots, every later one until the arm's
    /// whole work since its entry reaches `target`. `Ok` when the round's cut paused it, the
    /// loop's status when it stopped for any other reason.
    fn round(&mut self, first: bool, target: Option<u64>) -> Result<(), Status> {
        let core = &mut self.solver.core;
        match target {
            None => {
                core.round_iter_cap = core.iters + RACE_FIRST_CHUNK;
                core.work_cap = u64::MAX;
            }
            Some(w) => {
                core.round_iter_cap = u64::MAX;
                core.work_cap = w.max(1);
            }
        }
        let status = self.solver.warm_dual_loop(&mut self.entered, !first);
        if self.solver.paused_at_round_cut(status) {
            return Ok(());
        }
        // the conclusion runs the cleanup unbounded by the race, as the unraced child does.
        self.solver.core.round_iter_cap = u64::MAX;
        self.solver.core.work_cap = u64::MAX;
        Err(status)
    }
}

/// What [`Solver::warm_enter`] leaves for the conclusion of the solve: the phase-1 shifts, whether
/// the entry perturbed the costs, and the dual loop's phase totals over every resumption.
pub(super) struct WarmEntered {
    shift: Vec<f64>,
    perturbed: bool,
    dual_loop: PhaseStats,
}

/// The one warm dispatch both entries share: resolve the dual strategies from `opts` through the same
/// [`DualCaps::resolve`] the cold entry uses, and run the warm path on `seed`. The two entries once
/// resolved the ratio test through separate tables, and the warm one named the unscreened BFRT
/// while the root ran the screened one; one resolution keeps them from diverging again.
fn warm_dispatch(
    lp: &Model,
    opts: &Options,
    seed: SolverSeed,
    warm: &WarmStart,
    entry: WarmEntry,
) -> (Solution, Persist) {
    assert_eq!(
        opts.driver,
        Driver::Dual,
        "reoptimize is the dual warm-start entry — the whole point is skipping phase 1 on a \
         dual-feasible parent basis (opts.driver must be Driver::Dual)"
    );
    Solver::build(
        lp,
        opts,
        seed,
        Box::new(Devex::new()),
        opts.primal_ratio_test.rule(),
        Box::new(Serial),
        DualCaps::resolve(opts),
    )
    .warm_run_persist(warm, entry)
}

impl Solver<'_> {
    /// Drive [`reoptimize_primal`]: restore `warm`'s bounds and statuses, factorize the restored
    /// basis (abandoning a singular one to the all-logical start), park the nonbasics on their
    /// restored sides, and run primal phase 1 and phase 2.
    fn warm_run_primal(mut self, warm: &WarmStart) -> Solution {
        assert_eq!(
            warm.basis.len(),
            self.core.ntot,
            "warm basis statement must cover every variable (n + m = {})",
            self.core.ntot
        );
        for &(j, lo, hi) in warm.bound_changes {
            assert!(j < self.core.n, "bound change on column {j} out of range");
            self.core.lo[j] = lo;
            self.core.hi[j] = hi;
        }
        if self.core.m == 0 {
            return self.solve_no_rows();
        }
        self.core.basis.clear();
        for (k, &st) in warm.basis.iter().enumerate() {
            self.core.status[k] = match st {
                BasisStatus::Basic => {
                    self.core.basis.push(k);
                    VarStatus::Basic
                }
                BasisStatus::NonbasicLower => VarStatus::Nonbasic(NonbasicAt::Lower),
                BasisStatus::NonbasicUpper => VarStatus::Nonbasic(NonbasicAt::Upper),
                BasisStatus::NonbasicFree => VarStatus::Nonbasic(NonbasicAt::Zero),
            };
        }
        assert_eq!(
            self.core.basis.len(),
            self.core.m,
            "a warm basis must have exactly m = {} basic variables",
            self.core.m
        );
        self.core.startup_no_repair = true;
        self.refactorize_basis();
        self.core.startup_no_repair = false;
        if self.core.singular_basis {
            self.core.singular_basis = false;
            self.core.warm_restart_abandoned = true;
            self.abandon_to_all_logical();
        }
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
            let (at, xk) = match at {
                NonbasicAt::Lower if lo.is_finite() => (NonbasicAt::Lower, lo),
                NonbasicAt::Upper if hi.is_finite() => (NonbasicAt::Upper, hi),
                _ if lo.is_finite() => (NonbasicAt::Lower, lo),
                _ if hi.is_finite() => (NonbasicAt::Upper, hi),
                _ => (NonbasicAt::Zero, 0.0),
            };
            self.core.status[k] = VarStatus::Nonbasic(at);
            self.core.x[k] = xk;
        }
        self.core.recompute_basic_values();
        if self.hit_resource_limit() {
            return self.finish(Status::IterationLimit);
        }
        let snap = self.phase_snap();
        let early = self.phase1();
        self.core.phases.phase1 = self.phase_delta(snap);
        if let Some(status) = early {
            return self.finish(status);
        }
        let snap = self.phase_snap();
        let status = self.phase2();
        self.core.phases.primal2 = self.phase_delta(snap);
        self.finish(status)
    }
}

impl<'a> Solver<'a> {
    /// Drive a warm-started dual solve: restore `warm`'s statuses and node bounds over the cold
    /// constructor state, factorize the restored basis, and run the cost-shift dual path (phase 1
    /// a no-op when the parent basis is dual-feasible). See the module docs for the recipe.
    ///
    /// `entry.exact_dse_on_entry` re-establishes the steepest-edge weights exactly for the basis
    /// the solve enters on — one all-row sweep — before any pivot: the budget abort's re-entry,
    /// whose persisted weights are the aborted Devex child's reference weights, not edge norms.
    /// `entry.exact_dse_on_restore` does the same only when this entry restores the basis (the
    /// weights would otherwise be unit). `entry.tau_guard` arms the τ-cost guard. All three are
    /// no-ops under any pricer but steepest-edge.
    ///
    /// The three stages — [`warm_enter`](Self::warm_enter), [`warm_dual_loop`](Self::warm_dual_loop),
    /// [`warm_conclude`](Self::warm_conclude) — are separate so the route's race can pause the
    /// shipped child between its rounds and resume it in place.
    pub(super) fn warm_run_persist(
        mut self,
        warm: &WarmStart,
        entry: WarmEntry,
    ) -> (Solution, Persist) {
        let Some(mut entered) = self.warm_enter(warm, entry) else {
            let sol = self.solve_no_rows();
            return (sol, self.into_persist());
        };
        let status = self.warm_dual_loop(&mut entered, false);
        self.warm_conclude(entered, status)
    }

    /// The warm solve up to its dual loop: the node's bounds, the restored (or held) basis, the
    /// parked nonbasics, the cost-shift phase 1 and the entry-time perturbation. `None` on a model
    /// without rows, which [`solve_no_rows`](Self::solve_no_rows) answers.
    pub(super) fn warm_enter(&mut self, warm: &WarmStart, entry: WarmEntry) -> Option<WarmEntered> {
        assert_eq!(
            warm.basis.len(),
            self.core.ntot,
            "warm basis statement must cover every variable (n + m = {})",
            self.core.ntot
        );
        self.core.work_cap = entry.work_cap.unwrap_or(u64::MAX);

        // 1. The node's bounds — surface 1. Absolute overrides on top of the model's bounds
        //    (structural columns only; logical boxes are the row activities, owned by the model).
        for &(j, lo, hi) in warm.bound_changes {
            assert!(
                j < self.core.n,
                "bound change on column {j} out of range (n = {})",
                self.core.n
            );
            self.core.lo[j] = lo;
            self.core.hi[j] = hi;
        }

        // Trivial model (no rows): nothing to warm-start — same shortcut as the cold `run`.
        if self.core.m == 0 {
            return None;
        }

        // 2. Restore the basis *selection* — surface 2, recipe step 1 — unless the solver was
        //    persisted on exactly this statement (a persistent handle plunging from the node it
        //    just solved): then the basis, its row assignment, its factorization and its edge
        //    weights are all current, and steps 2 and 3 are skipped whole. That skip IS the
        //    handle's prize; a fresh solver, or a statement that differs anywhere, restores.
        //    Row assignment is free on a restore (any order of the same basic set spans the same
        //    B; Markowitz reorders inside the LU anyway), so basics take rows in ascending
        //    variable order. A nonbasic whose node bounds are equal matches either side label:
        //    `x` is the same on both sides, and dual phase 1 relabels such a variable to its
        //    reduced cost's sign without moving it, so the statement the handle holds and one
        //    another LP path produced at the same vertex can differ only there. Step 4 then keeps
        //    the held label.
        let (lo, hi) = (&self.core.lo, &self.core.hi);
        let same_basis = self.core.lu_valid
            && !self.core.singular_basis
            && warm
                .basis
                .iter()
                .zip(&self.core.status)
                .enumerate()
                .all(|(k, (w, s))| match (w, s) {
                    (BasisStatus::Basic, VarStatus::Basic)
                    | (BasisStatus::NonbasicLower, VarStatus::Nonbasic(NonbasicAt::Lower))
                    | (BasisStatus::NonbasicUpper, VarStatus::Nonbasic(NonbasicAt::Upper))
                    | (BasisStatus::NonbasicFree, VarStatus::Nonbasic(NonbasicAt::Zero)) => true,
                    (
                        BasisStatus::NonbasicLower | BasisStatus::NonbasicUpper,
                        VarStatus::Nonbasic(NonbasicAt::Lower | NonbasicAt::Upper),
                    ) => lo[k] == hi[k],
                    _ => false,
                });
        // the entry's own passes over the variables: the statement compared above, the restore
        // below when it differs, and the parking of the nonbasics.
        self.core
            .charge(self.core.ntot * if same_basis { 2 } else { 3 });
        if self.dual.pricer_resume_pending {
            self.dual.pricer_resume_pending = false;
            if let Some(pricer) = self.dual.pricer.as_mut() {
                pricer.resume(self.core.m, same_basis);
            }
        }
        if !same_basis {
            self.core.basis.clear();
            for (k, &st) in warm.basis.iter().enumerate() {
                self.core.status[k] = match st {
                    BasisStatus::Basic => {
                        self.core.basis.push(k);
                        VarStatus::Basic
                    }
                    BasisStatus::NonbasicLower => VarStatus::Nonbasic(NonbasicAt::Lower),
                    BasisStatus::NonbasicUpper => VarStatus::Nonbasic(NonbasicAt::Upper),
                    BasisStatus::NonbasicFree => VarStatus::Nonbasic(NonbasicAt::Zero),
                };
            }
            assert_eq!(
                self.core.basis.len(),
                self.core.m,
                "a warm basis must have exactly m = {} basic variables",
                self.core.m
            );
            // Persisted weights belong to the basis the handle left on; on a restore they are
            // reset to unit, which is what the stateless entry starts from.
            self.dual.dse_weight.iter_mut().for_each(|w| *w = 1.0);
            self.dual.note_weights_rewritten();
        }

        // 3. Fresh LU over the restored basis — recipe step 1's second half. A restored basis
        //    that factorizes singular is **abandoned to the all-logical start**, never repaired:
        //    the rank-completion repair's exact elimination is O(m³), bounded only by the solve's
        //    deadline, and on a 20k-row node it consumed the entire time cap at zero iterations
        //    before reporting `singular_basis`. A parent basis that does not factor is a bad warm
        //    start, and a bad warm start's fallback is the cold dual from `B = −I` (cost-shift
        //    phase 1 does the rest, exactly as on a stale basis) — an answer in bounded time,
        //    observable via `Solution::warm_restart_abandoned`. The guard is armed around this
        //    one factorize only; a mid-solve singular keeps the repair path byte-identically.
        if !same_basis {
            self.core.startup_no_repair = true;
            self.refactorize_basis();
            self.core.startup_no_repair = false;
            if self.core.singular_basis {
                self.core.singular_basis = false;
                self.core.warm_restart_abandoned = true;
                self.abandon_to_all_logical();
                debug_assert!(!self.core.singular_basis);
            }
        }

        // 3b. The budget abort's re-entry: the weights the handle holds describe the aborted
        //     Devex child's framework, not this basis's edge norms. Re-establish them exactly —
        //     the same all-row sweep a from-scratch refactorize pays under the smart refresh —
        //     so the steepest-edge child starts on the truth, not on unit weights. The same
        //     sweep serves an inheriting child whose entry RESTORED the basis (step 2 reset the
        //     weights to unit): "the parent's weights" on a fresh handle are the norms of the
        //     basis it handed over, and the dive's first child is the one that walks furthest on
        //     them.
        let exact_dse = entry.exact_dse_on_entry || (entry.exact_dse_on_restore && !same_basis);
        if exact_dse && self.dual.caps.steepest_edge && !self.dual.dse_weight.is_empty() {
            self.dual.dse_weight.iter_mut().for_each(|w| *w = 1.0);
            self.dual.note_weights_rewritten();
            if self.recompute_dse_weights() {
                self.dual.dse_recomputes += 1;
                self.dual.last_dse_recompute_iter = self.core.iters;
            }
        }
        // 3c. The τ-cost guard (`Options::reopt_tau_guard`): armed only on a steepest-edge child
        //     the handle asked it for, before any pivot, so the sensor is live from the first.
        //     Under any other pricer the flag stays down and the sensor is never maintained.
        self.dual.reopt_tau_guard_armed = entry.tau_guard && self.dual.caps.steepest_edge;

        // 4. Park every nonbasic on its *restored* side against the *node* bounds (never the
        //    lower-preferring cold parking — that would clobber the parent's vertex). A restored
        //    side whose bound is no longer finite re-parks like the cold path (finite side, else
        //    free at 0). Then compute x_B from the parked nonbasics.
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
            let (at, xk) = match at {
                NonbasicAt::Lower if lo.is_finite() => (NonbasicAt::Lower, lo),
                NonbasicAt::Upper if hi.is_finite() => (NonbasicAt::Upper, hi),
                _ if lo.is_finite() => (NonbasicAt::Lower, lo),
                _ if hi.is_finite() => (NonbasicAt::Upper, hi),
                _ => (NonbasicAt::Zero, 0.0),
            };
            self.core.status[k] = VarStatus::Nonbasic(at);
            self.core.x[k] = xk;
        }
        self.core.recompute_basic_values();

        // 5. The cost-shift dual path — identical to `run`'s cost-shift branch. On a dual-feasible
        //    parent basis `dual_phase1` is a pivot-free no-op (zero shifts, free bound-side fixes
        //    only) — *this* is "phase 1 skipped"; on a stale basis it shifts and the ordinary
        //    handoff cleans up (`phases.primal2`), never an error.
        let snap = self.phase_snap();
        let shift = self.dual_phase1();
        self.core.phases.phase1 = self.phase_delta(snap);
        // The entry-time perturbation, in its two arms. The carry gates it: a near-optimal child
        // declines, so a genuinely short re-solve does not pay the perturbation's strip and primal
        // cleanup, and a wrong decline is repaired at the first recompute that exposes the drift
        // (`dual_correct_infeasibilities_at_recompute`). `perturb_warm_at_entry` applies it
        // unconditionally instead. Default `false` is byte-identical to the carry.
        let perturbed =
            self.dual_apply_perturbation_gated(!self.core.opts.dual.perturb_warm_at_entry);
        if perturbed {
            self.dual.dual_d_valid = false;
            self.dual.perturb_warm_entry_applied += 1;
        } else if self.dual.perturb_declined {
            // The gate turned it down. Counted on BOTH arms on purpose: under the carry this is
            // the whole opportunity the ungated arm has, and under the arm it must be zero.
            self.dual.perturb_warm_entry_declined += 1;
        }
        Some(WarmEntered {
            shift,
            perturbed,
            dual_loop: PhaseStats::default(),
        })
    }

    /// The warm solve's dual loop, from [`warm_enter`](Self::warm_enter) or — `resume` — from
    /// where a race round's cut ([`SimplexCore::work_cap`], [`SimplexCore::round_iter_cap`])
    /// paused it, with nothing in between re-entered: the perturbation, the shifts, the
    /// maintained reduced costs and the visited-basis taboo carry on as the cut left them.
    pub(super) fn warm_dual_loop(&mut self, entered: &mut WarmEntered, resume: bool) -> Status {
        let snap = self.phase_snap();
        let status = if resume {
            self.dual_phase2_loop()
        } else {
            self.dual_phase2()
        };
        let round = self.phase_delta(snap);
        entered.dual_loop.iters += round.iters;
        entered.dual_loop.wall_secs += round.wall_secs;
        entered.dual_loop.refactorizes += round.refactorizes;
        status
    }

    /// Whether the dual loop's `IterationLimit` is a race round's cut rather than any other stop
    /// — the caller's caps, the deadline, the τ-cost guard, a singular basis: only a cut is
    /// resumed in place.
    pub(super) fn paused_at_round_cut(&self, status: Status) -> bool {
        status == Status::IterationLimit
            && self.derive_stop_reason(status) == StopReason::Unattributed
            && (self.core.iters >= self.core.round_iter_cap
                || self.core.work_done() >= self.core.work_cap)
    }

    /// The warm solve after its dual loop: strip the perturbation and the shifts, run the primal
    /// cleanup they leave owed, and hand back the solution and the parts the handle keeps.
    pub(super) fn warm_conclude(
        mut self,
        entered: WarmEntered,
        status: Status,
    ) -> (Solution, Persist) {
        let WarmEntered {
            shift,
            perturbed,
            dual_loop,
        } = entered;
        self.core.phases.dual_loop = dual_loop;
        if status != Status::Optimal {
            self.dual_strip_perturbation();
            return self.finish_persist(status);
        }
        let had_shift = shift.iter().any(|&s| s != 0.0);
        if had_shift {
            for (c, s) in self.core.cost.iter_mut().zip(&shift) {
                *c -= s;
            }
        }
        // phase 2 may have shifted costs even when no perturbation was applied (a
        // wrong-signed entering variable, or a recompute repair); a non-empty record means the
        // costs the loop optimized were not the true ones, so the cleanup below is owed.
        let shifted = !self.dual.perturb.is_empty();
        self.dual_strip_perturbation();
        // the final read at the per-variable tolerance (see `run`).
        if had_shift || perturbed || shifted || self.final_dual_infeasibility_count() > 0 {
            let snap = self.phase_snap();
            let status = self.phase2();
            self.core.phases.primal2 = self.phase_delta(snap);
            return self.finish_persist(status);
        }
        self.finish_persist(status)
    }
}
