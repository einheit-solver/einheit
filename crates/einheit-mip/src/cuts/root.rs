//! The root separation loop: after the root LP is optimal and before the tree starts, repeat
//! *separate → select → append → re-solve warm* until a round adds nothing, the bound stops
//! moving, or the round cap binds; then freeze what is left into the pool the tree solves
//! against (ADR 0056 (the node LP view is (original model + global cut pool by reference))).
//!
//! **Separation.** Each round offers the manager two families at the current root point:
//! single-row c-MIR cuts from the **original** rows ([`separate_cmir`]) and GMI cuts from the
//! current relaxation's optimal tableau ([`separate_gmi`]) — whose rows include earlier rounds'
//! cuts, so a GMI cut's rank can grow round by round; validity does not depend on rank, since
//! every derivation is exact.
//!
//! **Warm re-solve.** A round's cuts enter as new rows with their logicals basic. The previous
//! optimal basis plus those logicals is a basis of the extended model: the new rows' duals are
//! zero, so every reduced cost is unchanged and the basis stays **dual feasible**; only the new
//! rows are primal infeasible (the cuts are violated). That is exactly the start the dual simplex
//! wants, so each round is one [`reoptimize`] with no bound changes.
//!
//! **What never happens here.** A round whose re-solve does not end `Optimal` (a budget stop, a
//! numerical failure, even a claimed infeasibility) is dropped whole and the loop ends on the
//! previous relaxation — the loop never claims anything about the MIP; the tree does. Every cut
//! is valid for every integer-feasible point by construction (the exact derivation in [`mir`]),
//! and incumbents are still verified against the original model alone.
//!
//! **At the freeze**, cuts whose logical is basic in the final root basis are dropped: removing a
//! row whose logical is basic keeps the remaining basis primal and dual feasible, so the root
//! bound is unchanged while every node LP is smaller. A dropped cut can become binding deeper in
//! the tree; without in-tree separation it is not re-added (provisional policy).
//!
//! [`mir`]: super::mir

use super::{
    Cut, CutPool, ManagerParams, MirParams, RowView, select_indices, separate_cmir, separate_gmi,
    with_cuts,
};
use einheit_lp::solution::BasisStatus;
use einheit_lp::{Lp, Options, Sense, Solution, Status, WarmStart, reoptimize};
use std::time::Instant;

/// Round cap. Provisional — not fitted (fitting belongs on the forge); bounds the loop when every
/// round keeps finding violated cuts that move the bound a little.
const MAX_ROUNDS: u32 = 10;

/// Tail-off: stop once a round raises the root bound by less than this, relative to
/// `max(1, |bound|)`. Provisional — not fitted; the scoping's value.
const TAILOFF: f64 = 1e-4;

/// Parameters of the root loop. The defaults are provisional values, not fitted ones.
#[derive(Debug, Clone, Copy)]
pub struct RootCutParams {
    /// Stop after this many rounds that added cuts.
    pub max_rounds: u32,
    /// Stop once a round's relative root-bound improvement falls below this.
    pub tailoff: f64,
    /// Generation-side rejection rules of the MIR core.
    pub mir: MirParams,
    /// Per-round selection (efficacy floor, parallelism, cap).
    pub manager: ManagerParams,
    /// Separate single-row c-MIR cuts from the original rows.
    pub cmir: bool,
    /// Separate GMI cuts from the optimal tableau.
    pub gmi: bool,
}

impl Default for RootCutParams {
    fn default() -> Self {
        RootCutParams {
            max_rounds: MAX_ROUNDS,
            tailoff: TAILOFF,
            mir: MirParams::default(),
            manager: ManagerParams::default(),
            cmir: true,
            gmi: true,
        }
    }
}

/// What the root loop did.
#[derive(Debug)]
pub struct RootCutRun {
    /// The relaxation the tree solves — the original model with the pool's rows appended — and
    /// its optimal root solution (a basis `n + m + k` long). `None` when no cut survived to the
    /// freeze: the tree then solves the original model from the original root solution.
    pub relaxation: Option<(Lp, Solution)>,
    /// The frozen pool; its cuts are the appended rows, in order.
    pub pool: CutPool,
    /// How many of the pool's cuts are GMI cuts (the rest are c-MIR).
    pub pool_gmi: u64,
    /// Rounds whose cuts were kept (a round whose re-solve failed is not counted).
    pub rounds: u32,
    /// Cuts accepted over all kept rounds, before the freeze dropped the non-binding ones.
    pub separated: u64,
    /// LP work of the re-solves (kept and dropped rounds alike).
    pub lp_iters: u64,
    pub lp_dse_recomputes: u64,
    pub lp_dse_batched_recomputes: u64,
    /// The root LP objective before any cut (model sense).
    pub bound_before: f64,
    /// The root LP objective of the relaxation the tree solves (model sense).
    pub bound_after: f64,
    /// Wall seconds spent in the loop.
    pub secs: f64,
}

impl RootCutRun {
    fn add_lp(&mut self, sol: &Solution) {
        self.lp_iters += sol.iters;
        self.lp_dse_recomputes += sol.dse_recomputes;
        self.lp_dse_batched_recomputes += sol.dse_batched_recomputes;
    }
}

/// Seconds left before `deadline`; `None` = no deadline, `Some(0.0)` = expired.
fn left(deadline: Option<Instant>) -> Option<f64> {
    deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64())
}

/// Run the root separation loop on `lp` from its optimal root solution `root` (`var_status`
/// `n + m` long). `lp_opts` are the node-LP options (dual driver, presolve off); `deadline`
/// bounds the loop's wall time. See the module docs for the loop and its stopping rules.
#[must_use]
pub fn root_cut_loop(
    lp: &Lp,
    root: &Solution,
    lp_opts: &Options,
    params: &RootCutParams,
    deadline: Option<Instant>,
) -> RootCutRun {
    let started = Instant::now();
    let (n, m) = (lp.num_cols(), lp.num_rows());
    debug_assert_eq!(root.status, Status::Optimal);
    debug_assert_eq!(root.var_status.len(), n + m);
    let dir = match lp.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    let mut run = RootCutRun {
        relaxation: None,
        pool: CutPool::new(),
        pool_gmi: 0,
        rounds: 0,
        separated: 0,
        lp_iters: 0,
        lp_dse_recomputes: 0,
        lp_dse_batched_recomputes: 0,
        bound_before: root.objective,
        bound_after: root.objective,
        secs: 0.0,
    };
    let mut rows = RowView::new(lp);
    let mut cuts: Vec<Cut> = Vec::new();
    // Per pooled cut: whether it is a GMI cut (else c-MIR).
    let mut is_gmi: Vec<bool> = Vec::new();
    let mut cur: Option<(Lp, Solution)> = None;
    // The current relaxation's rows, for GMI's aggregation (the original rows until a round
    // keeps cuts).
    let mut cur_rows: Option<RowView> = None;
    let mut key = dir * root.objective;
    let mut warm: Vec<BasisStatus> = Vec::with_capacity(n + m);

    for _ in 0..params.max_rounds {
        let budget = left(deadline);
        if budget == Some(0.0) {
            break;
        }
        let (model, x, basis) = match &cur {
            Some((r, s)) => (r, &s.x, &s.var_status),
            None => (lp, &root.x, &root.var_status),
        };
        let mut candidates = if params.cmir {
            separate_cmir(&mut rows, lp, x, &params.mir, params.manager.min_efficacy)
        } else {
            Vec::new()
        };
        let n_cmir = candidates.len();
        if params.gmi {
            candidates.extend(separate_gmi(
                model,
                cur_rows.as_ref().unwrap_or(&rows),
                x,
                basis,
                &params.mir,
                params.manager.min_efficacy,
                params.manager.max_per_round,
                deadline,
            ));
        }
        let accepted = select_indices(&candidates, x, &params.manager);
        if accepted.is_empty() {
            break;
        }
        warm.clear();
        warm.extend_from_slice(basis);
        warm.extend(std::iter::repeat_n(BasisStatus::Basic, accepted.len()));
        let kept = cuts.len();
        let added = accepted.len();
        for &i in &accepted {
            cuts.push(candidates[i].clone());
            is_gmi.push(i >= n_cmir);
        }
        let relax = with_cuts(lp, &cuts);
        let mut o = lp_opts.clone();
        o.time_limit = budget.or(lp_opts.time_limit);
        let sol = reoptimize(
            &relax,
            &WarmStart {
                basis: &warm,
                bound_changes: &[],
            },
            &o,
        );
        run.add_lp(&sol);
        if sol.status != Status::Optimal {
            cuts.truncate(kept); // the round is dropped whole
            is_gmi.truncate(kept);
            break;
        }
        run.rounds += 1;
        run.separated += added as u64;
        let new_key = dir * sol.objective;
        let gain = (new_key - key) / key.abs().max(1.0);
        key = new_key;
        cur_rows = Some(RowView::new(&relax));
        cur = Some((relax, sol));
        if gain < params.tailoff {
            break;
        }
    }

    // The freeze: keep only the cuts whose logical is nonbasic (binding) at the final root.
    if let Some((relax, sol)) = cur.take() {
        let binding: Vec<bool> = (0..cuts.len())
            .map(|r| sol.var_status[n + m + r] != BasisStatus::Basic)
            .collect();
        if binding.iter().all(|&b| b) {
            cur = Some((relax, sol));
        } else if binding.iter().any(|&b| b) {
            let kept: Vec<Cut> = cuts
                .iter()
                .zip(&binding)
                .filter(|(_, b)| **b)
                .map(|(c, _)| c.clone())
                .collect();
            warm.clear();
            warm.extend_from_slice(&sol.var_status[..n + m]);
            warm.extend(
                sol.var_status[n + m..]
                    .iter()
                    .zip(&binding)
                    .filter(|(_, b)| **b)
                    .map(|(s, _)| *s),
            );
            let smaller = with_cuts(lp, &kept);
            let mut o = lp_opts.clone();
            o.time_limit = left(deadline).or(lp_opts.time_limit);
            let resolved = reoptimize(
                &smaller,
                &WarmStart {
                    basis: &warm,
                    bound_changes: &[],
                },
                &o,
            );
            run.add_lp(&resolved);
            if resolved.status == Status::Optimal {
                cuts = kept;
                is_gmi = is_gmi
                    .iter()
                    .zip(&binding)
                    .filter(|(_, b)| **b)
                    .map(|(g, _)| *g)
                    .collect();
                cur = Some((smaller, resolved));
            } else {
                cur = Some((relax, sol)); // keep the unreduced relaxation rather than fail
            }
        } else {
            // No cut binds at the final root: the original model's optimum is optimal here too.
            cuts.clear();
            is_gmi.clear();
        }
    }

    if let Some((_, sol)) = &cur {
        run.bound_after = sol.objective;
    }
    run.pool_gmi = is_gmi.iter().filter(|&&g| g).count() as u64;
    for c in cuts {
        run.pool.push(c);
    }
    run.pool.freeze();
    run.relaxation = cur;
    run.secs = started.elapsed().as_secs_f64();
    run
}
