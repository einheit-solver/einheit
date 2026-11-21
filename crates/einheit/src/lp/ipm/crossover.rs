//! **Crossover**: from an optimal interior point to an optimal basis.
//!
//! An interior-point method converges to the analytic center of the optimal face, where the
//! variables basic in some optimal basis sit away from their bounds with near-zero reduced costs,
//! and the others sit at a bound. By default the crossover first makes the interior point
//! complementary and pushes it to a basis consistent with it (`super::complementary`), and races
//! the dual simplex from that basis against the ranked guess below. With that start off, it works
//! in three steps:
//!
//! 1. **A starting basis.** Every variable (structurals and row logicals) is ranked by its
//!    distance to its nearest bound over its reduced cost, and the `m` best form the basis; a
//!    dependent column is swapped for the logical of the row it leaves unpivoted. The other
//!    variables keep their interior values, so the basic solution reproduces the interior point.
//! 2. **The primal push** (Megiddo 1991; Bixby & Saltzman 1994): every nonbasic variable that is
//!    not at a bound — a *superbasic* — is moved to a bound along its own column, the basic
//!    variables following so the rows stay satisfied. When a basic variable reaches its bound
//!    first, the two trade places. The objective barely moves, since a superbasic's reduced cost
//!    is near zero, and primal feasibility is kept by the ratio test, so the push ends at a
//!    basic solution as good as the interior point.
//! 3. **The simplex cleanup.** The dual simplex starts from the pushed basis and repairs the dual
//!    infeasibilities the push left (cost shifting, then the primal cleanup), which certifies the
//!    basis optimal with the simplex's own guarantees.

use crate::model::Model;

use super::form::IpmForm;
use super::{CrossoverWinner, IpmReport, Point, plain};
use crate::lp::basis::{Basis, BasisColumns, SparseLu, SparseVec};
use crate::lp::simplex::{Options, WarmStart, reoptimize, reoptimize_primal};
use crate::lp::solution::{BasisStatus, Solution, Status, StopReason};

const NONE: usize = usize::MAX;
/// Smallest `|α|` a basic variable may block a push with (smaller entries are rounding noise).
const PIVOT_TOL: f64 = 1e-9;
/// A superbasic farther than this (relative) from its nearest bound enters the basis instead of
/// being pushed.
const FAR_PUSH: f64 = 1e3;
/// An `|α|` below this fraction of the column's largest entry never blocks a push.
const PIVOT_REL: f64 = 1e-7;
/// A basic variable at a bound leaves in the dual push when its interior reduced cost points out
/// of the basis by more than this.
const DUAL_PUSH_TOL: f64 = 1e-6;
/// Reduced-cost violation the dual push's ratio test tolerates when choosing among near ties.
const DUAL_HARRIS_TOL: f64 = 1e-9;
/// Bound violation a ratio test tolerates when choosing among near-tied blockers (Harris 1973).
const HARRIS_TOL: f64 = 1e-9;
/// A nonbasic variable this close to a bound (relative) is snapped to it rather than pushed.
const SNAP_TOL: f64 = 1e-9;
/// A candidate column is independent of the columns already chosen when its remainder after
/// elimination has an entry this large relative to the column's own largest entry.
const INDEPENDENCE_TOL: f64 = 1e-7;
/// A pivot within this factor of the column's largest eligible entry may be chosen for sparsity.
const PIVOT_THRESHOLD: f64 = 0.1;

/// The first round's wall budget of each cleanup, as a fraction of the interior-point iterations'
/// own wall (with a floor); every round doubles it. Both cleanups get the same seconds, the one
/// currency their very different pivots share.
const RACE_FIRST_SHARE: f64 = 0.25;
const RACE_FIRST_FLOOR_SECS: f64 = 0.02;
/// The floor of the complementary pushes' first slice of the race (see `run`).
const PUSH_FIRST_FLOOR_SECS: f64 = 2.0;
/// The floor of the complementary arm's first cleanup: the simplex's setup on a dense basis is
/// not interruptible, and a slot shorter than it ends at zero pivots and pays it again next round
/// (cod105: 0.25 s).
const CLEANUP_FIRST_FLOOR_SECS: f64 = 0.5;
/// The complementary arm's seconds per round, as a multiple of the guess's.
const COMPLEMENTARY_SHARE: f64 = 2.0;
/// Rounds of the race before the cleanup still standing runs unbudgeted.
const RACE_ROUNDS: u32 = 12;

/// Run the crossover from the converged interior `pt` of `form` (built from `lp`).
///
/// Two cleanups race (see the module docs): the dual simplex's warm entry from the ranked guess
/// and from the pushed basis. Neither wins everywhere — from a pushed basis the cost shifting
/// leaves a short walk (kumeu: 11,410 pivots against a singular breakdown from the guess), but a
/// push that leaks infeasibility leaves a long one the guess avoids — so they take turns under a
/// wall budget that doubles every round, and the first to finish answers. An arm stopped by its budget resumes next round from the
/// basis it stopped at, so the turns waste nothing but the loser's share. The dual goes first
/// because it needs no setup; the push is built, under the round's budget, the first time the
/// primal arm runs. An arm that ends in a numerical failure (a singular basis it could not
/// repair) drops out; with both out the caller solves from scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    lp: &Model,
    form: &IpmForm,
    pt: &Point,
    opts: &Options,
    push: bool,
    dual_push: bool,
    complementary: bool,
    deadline: Option<std::time::Instant>,
    ipm_secs: f64,
    report: &mut IpmReport,
) -> Solution {
    #[cfg(feature = "ipm-trace")]
    let t0 = std::time::Instant::now();
    // Each arm's current basis statement: its start, then wherever its budget stopped it.
    // The arms: the dual simplex from the guess and from the pushed basis. Each holds its
    // current statement: its start, then wherever its budget stopped it. The push is built
    // once, the first time an arm needs it. (The primal simplex from the pushed basis won only
    // where the push ended exactly primal feasible, and lost badly where it did not; raced as a
    // third arm, its share of every round cost more than it saved.)
    let mut arms: [Arm; 2] = [
        Arm::new(
            Some(guess_basis(lp, form, pt)),
            false,
            CrossoverWinner::Guess,
        ),
        Arm::new(None, false, CrossoverWinner::Push),
    ];
    // The complementary arm (see the module docs): its pushes run in the race's slices like a
    // cleanup, then its basis is cleaned up by the dual simplex. It goes first and takes
    // `COMPLEMENTARY_SHARE` times the guess's seconds per round, being the arm that usually wins;
    // its first cleanup is budgeted by a share of what the interior point and the pushes cost,
    // since the simplex's own setup on a dense basis can outlast a slot (cod105's takes 0.25 s).
    let mut pusher: Option<super::complementary::Pusher> = None;
    let mut push_secs = 0.0;
    if complementary {
        match super::complementary::Pusher::new(lp, form, pt, opts) {
            Some(p) => {
                pusher = Some(p);
                arms.swap(0, 1);
            }
            None => arms[1].alive = false,
        }
    } else if !push {
        arms[1].alive = false;
    }
    let mut pushed: Option<Vec<BasisStatus>> = None;
    let base = plain(opts);
    let mut spent = 0u64;
    let mut secs = (RACE_FIRST_SHARE * ipm_secs).max(RACE_FIRST_FLOOR_SECS);
    let mut failed: Option<Solution> = None;
    for round in 0..=RACE_ROUNDS {
        for arm in 0..arms.len() {
            if !arms[arm].alive {
                continue;
            }
            let last = round == RACE_ROUNDS;
            let share = if pusher.is_some() && arm == 0 {
                COMPLEMENTARY_SHARE
            } else {
                1.0
            };
            let mut budget = share * secs;
            if arm == 0
                && arms[0].basis.is_none()
                && let Some(p) = pusher.as_mut()
            {
                let t = std::time::Instant::now();
                let slice = if last {
                    deadline
                } else {
                    // The first slice has a floor: the guess's first round can outlast its budget
                    // by seconds (the simplex's setup on a dense basis is not interruptible:
                    // cod105's took 2.5 s against 0.02 s), and pushes that finish inside the
                    // floor never meet it.
                    let first = if round == 0 {
                        PUSH_FIRST_FLOOR_SECS
                    } else {
                        0.0
                    };
                    let end = crate::lp::deadline::after(t, budget.max(first));
                    match (deadline, end) {
                        (Some(d), Some(e)) => Some(d.min(e)),
                        (d, e) => d.or(e),
                    }
                };
                let done = p.advance(slice);
                push_secs += t.elapsed().as_secs_f64();
                if !done && deadline.is_none_or(|d| std::time::Instant::now() < d) {
                    continue;
                }
                report.crossover_superbasics = p.counts.primal_pushes;
                report.crossover_pushes = p.counts.primal_pivots + p.counts.dual_pivots;
                report.crossover_dual_pushes = p.counts.dual_pivots;
                arms[0].basis = Some(p.statuses(form));
                budget = budget
                    .max(RACE_FIRST_SHARE * (ipm_secs + push_secs))
                    .max(CLEANUP_FIRST_FLOOR_SECS);
                #[cfg(feature = "ipm-trace")]
                eprintln!(
                    "ipm-trace: complementary push done {:.3}s ({push_secs:.3}s pushing)",
                    t0.elapsed().as_secs_f64()
                );
            }
            if arms[arm].basis.is_none() {
                if pushed.is_none() {
                    match Push::new(lp, form, pt) {
                        Some(mut p) => {
                            report.crossover_superbasics = p.superbasics();
                            p.run(crate::lp::deadline::after(std::time::Instant::now(), secs));
                            if dual_push && !p.broken {
                                report.crossover_dual_pushes = p.dual_push();
                            }
                            report.crossover_pushes = p.pivots;
                            #[cfg(feature = "ipm-trace")]
                            {
                                p.recompute_basics();
                                let (dc, ds) = p.dual_infeasibility(1e-7);
                                eprintln!(
                                    "ipm-trace: crossover push done {:.3}s ({} pivots), \
                                     infeasibility max {:.3e} sum {:.3e}, dual infeasible {dc} \
                                     sum {ds:.3e}",
                                    t0.elapsed().as_secs_f64(),
                                    p.pivots,
                                    p.primal_violation(),
                                    p.primal_infeasibility(),
                                );
                            }
                            pushed = Some(p.statuses());
                        }
                        None => {
                            arms[1].alive = false;
                            continue;
                        }
                    }
                }
                arms[arm].basis.clone_from(&pushed);
            }
            let primal = arms[arm].primal;
            let remaining = deadline.map(|d| {
                d.saturating_duration_since(std::time::Instant::now())
                    .as_secs_f64()
            });
            let mut o = base.clone();
            o.time_limit = if last {
                remaining
            } else {
                Some(remaining.map_or(budget, |r| r.min(budget)))
            };
            let warm = WarmStart {
                basis: arms[arm].basis.as_deref().expect("set above"),
                bound_changes: &[],
            };
            let sol = if primal {
                reoptimize_primal(lp, &warm, &o)
            } else {
                reoptimize(lp, &warm, &o)
            };
            spent += sol.iters;
            #[cfg(feature = "ipm-trace")]
            eprintln!(
                "ipm-trace: crossover round {round} arm {arm} ({}) {:?}/{:?} after {} iters ({:.3}s): \
                 phase 1 {}, dual {}, primal {}",
                if primal { "primal" } else { "dual" },
                sol.status,
                sol.stop_reason,
                sol.iters,
                t0.elapsed().as_secs_f64(),
                sol.phases.phase1.iters,
                sol.phases.dual_loop.iters,
                sol.phases.primal2.iters,
            );
            let out_of_time = deadline.is_some_and(|d| std::time::Instant::now() >= d);
            match (sol.status, sol.stop_reason) {
                (Status::IterationLimit, StopReason::TimeLimit) if !last && !out_of_time => {
                    if sol.var_status.len() == lp.num_cols() + lp.num_rows() {
                        arms[arm].basis = Some(sol.var_status);
                    }
                }
                (Status::IterationLimit, StopReason::SingularBasis) if !out_of_time => {
                    arms[arm].alive = false;
                    failed = Some(sol);
                }
                _ => {
                    report.crossover_iters = spent;
                    if sol.status == Status::Optimal {
                        report.crossover_winner = arms[arm].kind;
                    }
                    return sol;
                }
            }
            if !arms.iter().any(|a| a.alive) {
                report.crossover_iters = spent;
                return failed.expect("an arm failed");
            }
        }
        secs *= 2.0;
    }
    report.crossover_iters = spent;
    failed.unwrap_or_else(|| {
        // Unreachable in practice (the last round runs unbudgeted); a non-optimal ending sends
        // the caller to the simplex from scratch, never to a wrong status.
        let mut sol = Solution::structurally_infeasible();
        sol.status = Status::IterationLimit;
        sol.stop_reason = StopReason::IterationCap;
        sol
    })
}

/// One cleanup of the race: the basis statement it resumes from (`None` until the push builds
/// it), which simplex finishes, and whether it is still racing.
struct Arm {
    basis: Option<Vec<BasisStatus>>,
    primal: bool,
    alive: bool,
    /// Which cleanup this arm is, for [`IpmReport::crossover_winner`].
    kind: CrossoverWinner,
}

impl Arm {
    fn new(basis: Option<Vec<BasisStatus>>, primal: bool, kind: CrossoverWinner) -> Self {
        Self {
            basis,
            primal,
            alive: true,
            kind,
        }
    }
}

/// The columns of `[A | −I]` a basis is built from.
pub(super) struct Columns<'a> {
    pub(super) lp: &'a Model,
    pub(super) basis: &'a [usize],
}

impl BasisColumns for Columns<'_> {
    fn len(&self) -> usize {
        self.basis.len()
    }

    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        let v = self.basis[i];
        let n = self.lp.num_cols();
        if v < n {
            for k in self.lp.col_ptr[v]..self.lp.col_ptr[v + 1] {
                f(self.lp.row_idx[k], self.lp.val[k]);
            }
        } else {
            f(v - n, -1.0);
        }
    }
}

/// The primal push's state: values, bounds, reduced costs and the basis of `[A | −I]`.
struct Push<'a> {
    lp: &'a Model,
    n: usize,
    m: usize,
    lo: Vec<f64>,
    hi: Vec<f64>,
    v: Vec<f64>,
    /// Reduced cost of every variable at the interior point, in the minimization sense.
    d: Vec<f64>,
    /// Cost of every variable in the minimization sense (zero for a logical).
    c: Vec<f64>,
    /// `basis[i]` = the variable basic in position `i`.
    basis: Vec<usize>,
    /// The position of each basic variable, `NONE` for a nonbasic one.
    pos: Vec<usize>,
    lu: SparseLu,
    /// The pushed column's FTRAN image `B⁻¹ a_k`, by basis position.
    alpha: SparseVec,
    rhs: SparseVec,
    work: Vec<f64>,
    pivots: u64,
    /// The factorization could not be rebuilt; no further push is attempted.
    broken: bool,
    /// The variables that already entered the basis in place (see `enter_far`).
    entered_far: Vec<bool>,
}

impl<'a> Push<'a> {
    /// The starting basis from the interior point, or `None` when no nonsingular basis was found.
    fn new(lp: &'a Model, form: &IpmForm, pt: &Point) -> Option<Self> {
        let n = lp.num_cols();
        let m = lp.num_rows();
        let nt = n + m;
        let mut lo = Vec::with_capacity(nt);
        let mut hi = Vec::with_capacity(nt);
        let mut v = vec![0.0; nt];
        let mut d = vec![0.0; nt];
        let mut c = vec![0.0; nt];
        lo.extend_from_slice(&lp.col_lower);
        lo.extend_from_slice(&lp.row_lower);
        hi.extend_from_slice(&lp.col_upper);
        hi.extend_from_slice(&lp.row_upper);
        for j in 0..n {
            match form.form_col[j] {
                NONE => v[j] = lp.col_lower[j],
                f => {
                    v[j] = pt.x[f];
                    d[j] = pt.zl[f] - pt.zu[f];
                    c[j] = form.c[f];
                }
            }
        }
        // A row's logical is its activity; an equality row's is fixed at its right-hand side.
        for i in 0..m {
            let s = form.slack_of_row[i];
            if s == NONE {
                v[n + i] = lp.row_lower[i];
                d[n + i] = pt.y[i];
            } else {
                v[n + i] = pt.x[s];
                d[n + i] = pt.zl[s] - pt.zu[s];
            }
        }

        // Rank: far from its bounds and with a small reduced cost means likely basic.
        let mut ranked: Vec<(f64, usize)> = (0..nt)
            .filter(|&k| lo[k] < hi[k])
            .map(|k| {
                let near = (v[k] - lo[k]).min(hi[k] - v[k]).max(0.0);
                (near / (d[k].abs() + 1e-300), k)
            })
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let order: Vec<usize> = ranked.iter().map(|&(_, k)| k).collect();
        let basis = select_basis(lp, &order);
        let mut lu = SparseLu::new(m);
        if !lu.refactorize(&Columns { lp, basis: &basis }) {
            return None;
        }
        let mut pos = vec![NONE; nt];
        for (i, &k) in basis.iter().enumerate() {
            pos[k] = i;
        }
        let mut push = Self {
            lp,
            n,
            m,
            lo,
            hi,
            v,
            d,
            c,
            basis,
            pos,
            lu,
            alpha: SparseVec::zeros(m),
            rhs: SparseVec::zeros(m),
            work: vec![0.0; m],
            pivots: 0,
            broken: false,
            entered_far: vec![false; nt],
        };
        // Nonbasic variables within rounding of a bound sit on it.
        for k in 0..nt {
            if push.pos[k] == NONE {
                push.snap(k);
            }
        }
        push.recompute_basics();
        Some(push)
    }

    fn snap(&mut self, k: usize) {
        let (l, u) = (self.lo[k], self.hi[k]);
        if l.is_finite() && self.v[k] - l <= SNAP_TOL * (1.0 + l.abs()) {
            self.v[k] = l;
        } else if u.is_finite() && u - self.v[k] <= SNAP_TOL * (1.0 + u.abs()) {
            self.v[k] = u;
        }
    }

    fn is_superbasic(&self, k: usize) -> bool {
        self.pos[k] == NONE && self.v[k] != self.lo[k] && self.v[k] != self.hi[k] && {
            // A free nonbasic variable belongs at 0.
            !(self.lo[k].is_infinite() && self.hi[k].is_infinite() && self.v[k] == 0.0)
        }
    }

    fn superbasics(&self) -> usize {
        (0..self.n + self.m)
            .filter(|&k| self.is_superbasic(k))
            .count()
    }

    /// The sum of bound violations over all variables (basics recomputed first by the caller).
    #[cfg(feature = "ipm-trace")]
    fn primal_infeasibility(&self) -> f64 {
        (0..self.n + self.m)
            .map(|k| {
                (self.lo[k] - self.v[k])
                    .max(self.v[k] - self.hi[k])
                    .max(0.0)
            })
            .sum()
    }

    /// The count and sum of the dual infeasibilities of the current basis: nonbasic reduced costs
    /// `c_j − a_jᵀy` (with `Bᵀy = c_B`) whose sign the variable's bound does not allow.
    #[cfg(feature = "ipm-trace")]
    fn dual_infeasibility(&mut self, tol: f64) -> (usize, f64) {
        let mut cb = vec![0.0; self.m];
        for i in 0..self.m {
            cb[i] = self.c[self.basis[i]];
        }
        let mut y = vec![0.0; self.m];
        self.lu.btran(&cb, &mut y);
        let (mut count, mut sum) = (0usize, 0.0f64);
        for k in 0..self.n + self.m {
            if self.pos[k] != NONE {
                continue;
            }
            let dk = if k < self.n {
                let mut t = self.c[k];
                for q in self.lp.col_ptr[k]..self.lp.col_ptr[k + 1] {
                    t -= self.lp.val[q] * y[self.lp.row_idx[q]];
                }
                t
            } else {
                y[k - self.n]
            };
            let (l, u, x) = (self.lo[k], self.hi[k], self.v[k]);
            if l == u {
                continue;
            }
            let wrong = if x <= l {
                -dk
            } else if x >= u {
                dk
            } else {
                dk.abs()
            };
            if wrong > tol {
                count += 1;
                sum += wrong;
            }
        }
        (count, sum)
    }

    /// The largest bound violation over all variables.
    #[cfg(feature = "ipm-trace")]
    fn primal_violation(&self) -> f64 {
        (0..self.n + self.m)
            .map(|k| {
                (self.lo[k] - self.v[k])
                    .max(self.v[k] - self.hi[k])
                    .max(0.0)
            })
            .fold(0.0, f64::max)
    }

    /// `x_B = B⁻¹ (−N x_N)` from the nonbasic values.
    fn recompute_basics(&mut self) {
        let n = self.n;
        self.work.fill(0.0);
        for k in 0..n + self.m {
            if self.pos[k] != NONE {
                continue;
            }
            let vk = self.v[k];
            if vk == 0.0 {
                continue;
            }
            if k < n {
                for q in self.lp.col_ptr[k]..self.lp.col_ptr[k + 1] {
                    self.work[self.lp.row_idx[q]] -= self.lp.val[q] * vk;
                }
            } else {
                self.work[k - n] += vk;
            }
        }
        let rhs = self.work.clone();
        self.lu.ftran(&rhs, &mut self.work);
        for i in 0..self.m {
            self.v[self.basis[i]] = self.work[i];
        }
    }

    /// Push every superbasic variable to a bound, stopping at `deadline` (the superbasics left
    /// are parked at their nearer bound by [`Push::statuses`], for the simplex to settle).
    fn run(&mut self, deadline: Option<std::time::Instant>) {
        let nt = self.n + self.m;
        let mut order: Vec<usize> = (0..nt).filter(|&k| self.is_superbasic(k)).collect();
        // Nearest to a bound first: those moves are short and rarely block.
        order.sort_unstable_by(|&a, &b| {
            let da = (self.v[a] - self.lo[a]).min(self.hi[a] - self.v[a]);
            let db = (self.v[b] - self.lo[b]).min(self.hi[b] - self.v[b]);
            da.total_cmp(&db).then(a.cmp(&b))
        });
        for (idx, k) in order.into_iter().enumerate() {
            if idx % 64 == 0 && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return;
            }
            // A push can leave one more variable off its bounds (see `enter_far`); it is pushed
            // next, so the chain runs as a loop, not as recursion.
            let mut next = Some(k);
            while let Some(v) = next {
                if self.broken || !self.is_superbasic(v) {
                    break;
                }
                next = self.push_one(v);
            }
            if self.broken {
                return;
            }
        }
    }

    /// Push `k` to a bound; returns a variable the push left off its bounds, to push next.
    fn push_one(&mut self, k: usize) -> Option<usize> {
        let (l, u, x) = (self.lo[k], self.hi[k], self.v[k]);
        self.ftran_column(k);
        // Far from every bound (or free): a push would be a long move dragging every basic with
        // it, where rounding in the small entries of α turns into large infeasibilities.
        let near = (x - l).min(u - x);
        if near > FAR_PUSH * (1.0 + x.abs().min(l.abs().min(u.abs()))) {
            // Each variable enters this way at most once, so an exchange chain cannot cycle; one
            // met again stays where it is and the cleanup settles it.
            if self.entered_far[k] {
                return None;
            }
            self.entered_far[k] = true;
            return self.enter_far(k);
        }
        // The target bound: the one the reduced cost favors, else the nearer one.
        let target = match (l.is_finite(), u.is_finite()) {
            (true, false) => l,
            (false, true) => u,
            _ => {
                if self.d[k] > 0.0 && (x - l) <= 10.0 * (u - x) {
                    l
                } else if self.d[k] < 0.0 && (u - x) <= 10.0 * (x - l) {
                    u
                } else if x - l <= u - x {
                    l
                } else {
                    u
                }
            }
        };
        let delta = target - x;
        if delta == 0.0 {
            return None;
        }
        let dir = delta.signum();
        // v_B(t) = v_B − t·dir·α: a two-pass (Harris) ratio test over the support of α. An entry
        // small against the column's largest is rounding noise and would make an unstable pivot.
        let tiny = self.tiny_alpha();
        let mut t_max = delta.abs();
        for &i in &self.alpha.index {
            let i = i as usize;
            let a = self.alpha.values[i];
            if a.abs() <= tiny {
                continue;
            }
            let b = self.basis[i];
            let rate = -dir * a;
            let room = if rate < 0.0 {
                self.v[b] - self.lo[b] + HARRIS_TOL
            } else {
                self.hi[b] - self.v[b] + HARRIS_TOL
            };
            // A basic already outside its bound (the interior point's own residual) does not
            // block: stopping every push on it would stall the push, and the cleanup repairs it.
            if room.is_finite() && room >= 0.0 {
                t_max = t_max.min(room / rate.abs());
            }
        }
        let mut leave = NONE;
        let mut t_leave = t_max;
        if t_max < delta.abs() {
            let mut best = 0.0f64;
            for &i in &self.alpha.index {
                let i = i as usize;
                let a = self.alpha.values[i];
                if a.abs() <= tiny {
                    continue;
                }
                let b = self.basis[i];
                let rate = -dir * a;
                let room = if rate < 0.0 {
                    self.v[b] - self.lo[b]
                } else {
                    self.hi[b] - self.v[b]
                };
                if !room.is_finite() || room < -HARRIS_TOL {
                    continue;
                }
                let t = room.max(0.0) / rate.abs();
                if t <= t_max && a.abs() > best {
                    best = a.abs();
                    leave = i;
                    t_leave = t;
                }
            }
        }
        if leave == NONE {
            // The superbasic reaches its own bound.
            self.step(delta);
            self.v[k] = target;
            return None;
        }
        let t = t_leave;
        self.step(t * dir);
        self.v[k] = x + dir * t;
        let b = self.basis[leave];
        let rate = -dir * self.alpha.values[leave];
        self.v[b] = if rate < 0.0 { self.lo[b] } else { self.hi[b] };
        self.pivot(leave, k);
        None
    }

    /// A superbasic far from its bounds (or free) enters the basis where it stands, in exchange
    /// for the basic variable with the largest entry of its column, preferring a bounded one; that
    /// variable keeps its value and, if it is off its bounds, is returned to be pushed next.
    fn enter_far(&mut self, k: usize) -> Option<usize> {
        let tiny = self.tiny_alpha();
        let mut leave = NONE;
        let mut best = (false, 0.0f64);
        for &i in &self.alpha.index {
            let i = i as usize;
            let a = self.alpha.values[i].abs();
            if a <= tiny {
                continue;
            }
            let b = self.basis[i];
            let bounded = self.lo[b].is_finite() || self.hi[b].is_finite();
            if (bounded, a) > best {
                best = (bounded, a);
                leave = i;
            }
        }
        if leave == NONE {
            return None;
        }
        let b = self.basis[leave];
        self.pivot(leave, k);
        if self.pos[b] != NONE || self.broken {
            return None;
        }
        self.snap(b);
        self.is_superbasic(b).then_some(b)
    }

    /// The smallest `|α|` that may pivot: rounding noise against the column's largest entry
    /// otherwise.
    fn tiny_alpha(&self) -> f64 {
        let alpha_max = self
            .alpha
            .index
            .iter()
            .fold(0.0f64, |a, &i| a.max(self.alpha.values[i as usize].abs()));
        PIVOT_TOL.max(PIVOT_REL * alpha_max)
    }

    /// `alpha = B⁻¹ a_k`, with `rhs` left holding `a_k`.
    fn ftran_column(&mut self, k: usize) {
        self.rhs.clear();
        if k < self.n {
            for q in self.lp.col_ptr[k]..self.lp.col_ptr[k + 1] {
                let r = self.lp.row_idx[q];
                if self.rhs.values[r] == 0.0 {
                    self.rhs.index.push(u32::try_from(r).expect("rows fit u32"));
                }
                self.rhs.values[r] += self.lp.val[q];
            }
        } else {
            self.rhs.values[k - self.n] = -1.0;
            self.rhs
                .index
                .push(u32::try_from(k - self.n).expect("rows fit u32"));
        }
        self.alpha.clear();
        self.lu.ftran_sparse(&self.rhs, &mut self.alpha);
        if self.alpha.is_dense() {
            self.alpha.index = (0..self.m)
                .filter(|&i| self.alpha.values[i] != 0.0)
                .map(|i| u32::try_from(i).expect("rows fit u32"))
                .collect();
            self.alpha.dense = false;
            self.alpha.dense_support = 0;
        }
    }

    /// Replace the basic variable in position `leave` by `k`, whose column image is `alpha`.
    fn pivot(&mut self, leave: usize, k: usize) {
        let b = self.basis[leave];
        let col: Vec<(usize, f64)> = self
            .rhs
            .index
            .iter()
            .map(|&r| (r as usize, self.rhs.values[r as usize]))
            .collect();
        let ok = self.lu.update(leave, &self.alpha.values, &col);
        self.basis[leave] = k;
        self.pos[k] = leave;
        self.pos[b] = NONE;
        self.pivots += 1;
        if !ok || self.lu.needs_refactorize() {
            let cols = Columns {
                lp: self.lp,
                basis: &self.basis,
            };
            if !self.lu.refactorize(&cols) {
                // Undo the pivot; the cleanup will handle this variable.
                self.basis[leave] = b;
                self.pos[b] = leave;
                self.pos[k] = NONE;
                let cols = Columns {
                    lp: self.lp,
                    basis: &self.basis,
                };
                if !self.lu.refactorize(&cols) {
                    // No usable factorization left: stop pushing, the cleanup starts from here.
                    #[cfg(feature = "ipm-trace")]
                    eprintln!(
                        "ipm-trace: crossover push broke after {} pivots",
                        self.pivots
                    );
                    self.broken = true;
                    return;
                }
            }
            #[cfg(feature = "ipm-trace")]
            let before = self.primal_violation();
            self.recompute_basics();
            #[cfg(feature = "ipm-trace")]
            eprintln!(
                "ipm-trace:   refactor at {} pivots: violation {before:.2e} -> {:.2e}",
                self.pivots,
                self.primal_violation()
            );
        }
    }

    /// Move the basics for a change `delta_k` of the entering variable: `v_B −= Δ·α`.
    fn step(&mut self, delta_k: f64) {
        for &i in &self.alpha.index {
            let i = i as usize;
            self.v[self.basis[i]] -= delta_k * self.alpha.values[i];
        }
    }

    /// **The dual push**: take out of the basis every basic variable that sits at a bound and
    /// whose interior-point reduced cost says it belongs there, keeping the reduced costs of the
    /// nonbasics on their feasible side.
    ///
    /// Leaving at its bound, the variable keeps its value, and so does the variable that enters
    /// at its own bound: the exchange is primal degenerate, so the primal push's feasibility
    /// survives. The entering variable is the dual ratio test's: along the leaving variable's row
    /// `r = e_pᵀ B⁻¹ [A | −I]`, the nonbasic reduced costs move as `d_j + s τ r_j` while the
    /// leaving one's becomes `s τ` (`s` the sign its bound allows), and the first `d_j` to reach
    /// its bound stops `τ`. Returns the number of exchanges.
    fn dual_push(&mut self) -> u64 {
        let (n, m) = (self.n, self.m);
        let nt = n + m;
        // Row-wise copy of A for the pivot rows.
        let mut csr_ptr = vec![0usize; m + 1];
        for &r in &self.lp.row_idx {
            csr_ptr[r + 1] += 1;
        }
        for i in 0..m {
            csr_ptr[i + 1] += csr_ptr[i];
        }
        let mut next = csr_ptr.clone();
        let mut csr_col = vec![0usize; self.lp.row_idx.len()];
        let mut csr_val = vec![0.0f64; self.lp.row_idx.len()];
        for j in 0..n {
            for q in self.lp.col_ptr[j]..self.lp.col_ptr[j + 1] {
                let r = self.lp.row_idx[q];
                csr_col[next[r]] = j;
                csr_val[next[r]] = self.lp.val[q];
                next[r] += 1;
            }
        }
        // Reduced costs of the current basis.
        let mut cb = vec![0.0; m];
        for i in 0..m {
            cb[i] = self.c[self.basis[i]];
        }
        let mut y = vec![0.0; m];
        self.lu.btran(&cb, &mut y);
        let mut d = vec![0.0f64; nt];
        for k in 0..nt {
            if self.pos[k] != NONE {
                continue;
            }
            d[k] = if k < n {
                let mut t = self.c[k];
                for q in self.lp.col_ptr[k]..self.lp.col_ptr[k + 1] {
                    t -= self.lp.val[q] * y[self.lp.row_idx[q]];
                }
                t
            } else {
                y[k - n]
            };
        }
        // Candidates: basics at a bound whose interior reduced cost points out of the basis.
        let at = |push: &Self, k: usize| -> f64 {
            let (l, u, x) = (push.lo[k], push.hi[k], push.v[k]);
            if l.is_finite() && (x - l).abs() <= SNAP_TOL * (1.0 + l.abs()) {
                1.0
            } else if u.is_finite() && (u - x).abs() <= SNAP_TOL * (1.0 + u.abs()) {
                -1.0
            } else {
                0.0
            }
        };
        let mut cand: Vec<(f64, usize)> = (0..nt)
            .filter(|&k| self.pos[k] != NONE && self.lo[k] < self.hi[k])
            .filter_map(|k| {
                let s = at(self, k);
                (s != 0.0 && s * self.d[k] > DUAL_PUSH_TOL).then(|| (s * self.d[k], k))
            })
            .collect();
        cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        #[cfg(feature = "ipm-trace")]
        eprintln!("ipm-trace: dual push candidates {}", cand.len());
        let mut rho = SparseVec::zeros(m);
        let mut unit = SparseVec::zeros(m);
        let mut row = vec![0.0f64; nt];
        let mut touched: Vec<usize> = Vec::new();
        let mut in_row = vec![false; nt];
        let mut exchanges = 0u64;
        for &(_, p) in &cand {
            if self.broken {
                break;
            }
            let i = self.pos[p];
            if i == NONE {
                continue;
            }
            let s = at(self, p);
            if s == 0.0 {
                continue;
            }
            // ρ = B⁻ᵀ e_i and the row r over the nonbasics.
            unit.clear();
            unit.values[i] = 1.0;
            unit.index.push(u32::try_from(i).expect("rows fit u32"));
            rho.clear();
            self.lu.btran_sparse(&unit, &mut rho);
            let support: Vec<usize> = if rho.is_dense() {
                (0..m).filter(|&r| rho.values[r] != 0.0).collect()
            } else {
                rho.index.iter().map(|&r| r as usize).collect()
            };
            for &r in &support {
                let pr = rho.values[r];
                for q in csr_ptr[r]..csr_ptr[r + 1] {
                    let j = csr_col[q];
                    if self.pos[j] != NONE {
                        continue;
                    }
                    if !in_row[j] {
                        in_row[j] = true;
                        touched.push(j);
                    }
                    row[j] += pr * csr_val[q];
                }
                let lj = n + r;
                if self.pos[lj] == NONE {
                    if !in_row[lj] {
                        in_row[lj] = true;
                        touched.push(lj);
                    }
                    row[lj] -= pr;
                }
            }
            let rmax = touched.iter().fold(0.0f64, |a, &j| a.max(row[j].abs()));
            let tiny = PIVOT_TOL.max(PIVOT_REL * rmax);
            // Two-pass dual ratio test on τ ≥ 0: d_j + s τ r_j must stay on its feasible side.
            let side = |push: &Self, j: usize| -> f64 {
                let (l, u, x) = (push.lo[j], push.hi[j], push.v[j]);
                if l == u {
                    0.0 // fixed: any reduced cost is feasible
                } else if l.is_finite() && x <= l {
                    1.0 // at lower: needs d ≥ 0
                } else if u.is_finite() && x >= u {
                    -1.0 // at upper: needs d ≤ 0
                } else {
                    2.0 // off its bounds (free or superbasic): needs d = 0
                }
            };
            let mut tau_max = f64::INFINITY;
            for &j in &touched {
                let rj = row[j];
                if rj.abs() <= tiny {
                    continue;
                }
                let sd = side(self, j);
                let rate = s * rj;
                let lim = if sd == 1.0 && rate < 0.0 {
                    (d[j] + DUAL_HARRIS_TOL).max(0.0) / -rate
                } else if sd == -1.0 && rate > 0.0 {
                    (-d[j] + DUAL_HARRIS_TOL).max(0.0) / rate
                } else if sd == 2.0 {
                    0.0
                } else {
                    continue;
                };
                tau_max = tau_max.min(lim);
            }
            let mut enter = NONE;
            let mut best = 0.0f64;
            let mut tau = 0.0f64;
            if tau_max.is_finite() {
                for &j in &touched {
                    let rj = row[j];
                    if rj.abs() <= tiny {
                        continue;
                    }
                    let sd = side(self, j);
                    let rate = s * rj;
                    let lim = if sd == 1.0 && rate < 0.0 {
                        d[j].max(0.0) / -rate
                    } else if sd == -1.0 && rate > 0.0 {
                        (-d[j]).max(0.0) / rate
                    } else if sd == 2.0 {
                        0.0
                    } else {
                        continue;
                    };
                    if lim <= tau_max && rj.abs() > best {
                        best = rj.abs();
                        enter = j;
                        tau = lim;
                    }
                }
            } else {
                // Nothing blocks: a degenerate exchange with the largest entry of the row.
                for &j in &touched {
                    if self.lo[j] < self.hi[j] && row[j].abs() > best.max(tiny) {
                        best = row[j].abs();
                        enter = j;
                    }
                }
            }
            if enter != NONE {
                // Reduced costs move along the row; the leaving variable's becomes s τ.
                for &j in &touched {
                    d[j] += s * tau * row[j];
                }
                d[enter] = 0.0;
                d[p] = s * tau;
                // The exchange: the entering variable's column image, then the update.
                self.ftran_column(enter);
                let b = p;
                self.v[b] = if s > 0.0 { self.lo[b] } else { self.hi[b] };
                self.pivot(i, enter);
                if self.pos[enter] == i {
                    exchanges += 1;
                }
            }
            for &j in &touched {
                row[j] = 0.0;
                in_row[j] = false;
            }
            touched.clear();
        }
        exchanges
    }

    /// The basis statement einheit's warm start takes.
    fn statuses(&self) -> Vec<BasisStatus> {
        (0..self.n + self.m)
            .map(|k| {
                if self.pos[k] != NONE {
                    return BasisStatus::Basic;
                }
                let (l, u, x) = (self.lo[k], self.hi[k], self.v[k]);
                match (l.is_finite(), u.is_finite()) {
                    (false, false) => BasisStatus::NonbasicFree,
                    (true, false) => BasisStatus::NonbasicLower,
                    (false, true) => BasisStatus::NonbasicUpper,
                    (true, true) => {
                        if x - l <= u - x {
                            BasisStatus::NonbasicLower
                        } else {
                            BasisStatus::NonbasicUpper
                        }
                    }
                }
            })
            .collect()
    }
}

/// Choose `m` linearly independent columns of `[A | −I]`, taking the candidates in `order` (most
/// preferred first) and completing with row logicals.
///
/// A left-looking sparse LU with threshold pivoting (Gilbert & Peierls 1988) runs over the
/// candidates: each column is eliminated against the columns already accepted, and it is accepted
/// when the remainder has a usable pivot in a row not yet pivoted, otherwise skipped as dependent.
/// The logicals among the `m` best candidates go first — a logical is a unit column, so it costs
/// nothing to eliminate against and adds no fill — then the structurals in order, then the other
/// logicals. Among the rows whose entry passes the threshold, the pivot is the row with the fewest
/// nonzeros in `A`, which keeps the factor sparse. The rows left unpivoted get their logicals,
/// independent by construction.
pub(super) fn select_basis(lp: &Model, order: &[usize]) -> Vec<usize> {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let mut row_len = vec![0usize; m];
    for &r in &lp.row_idx {
        row_len[r] += 1;
    }
    let top = order.len().min(m);
    let staged: Vec<usize> = order[..top]
        .iter()
        .copied()
        .filter(|&v| v >= n)
        .chain(order.iter().copied().filter(|&v| v < n))
        .chain(order[top..].iter().copied().filter(|&v| v >= n))
        .collect();
    let order = &staged[..];
    let mut basis: Vec<usize> = Vec::with_capacity(m);
    // The L factor column by column: pivot row, then the multipliers' rows and values.
    let mut l_ptr: Vec<usize> = vec![0];
    let mut l_row: Vec<usize> = Vec::new();
    let mut l_val: Vec<f64> = Vec::new();
    let mut pivot_row: Vec<usize> = Vec::new();
    let mut pivot_of_row = vec![NONE; m];
    let mut x = vec![0.0f64; m];
    let mut touched: Vec<usize> = Vec::new();
    let mut in_touched = vec![false; m];
    let mut mark = vec![false; m]; // DFS visited, by pivot index (at most m pivots)
    let mut topo: Vec<usize> = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for &v in order {
        if basis.len() == m {
            break;
        }
        // Scatter the column.
        let mut col_max = 0.0f64;
        let mut push_entry = |r: usize, a: f64, x: &mut [f64], touched: &mut Vec<usize>| {
            if !in_touched[r] {
                in_touched[r] = true;
                touched.push(r);
            }
            x[r] += a;
        };
        if v < n {
            for q in lp.col_ptr[v]..lp.col_ptr[v + 1] {
                push_entry(lp.row_idx[q], lp.val[q], &mut x, &mut touched);
                col_max = col_max.max(lp.val[q].abs());
            }
        } else {
            push_entry(v - n, -1.0, &mut x, &mut touched);
            col_max = 1.0;
        }
        if col_max == 0.0 {
            for &r in &touched {
                x[r] = 0.0;
                in_touched[r] = false;
            }
            touched.clear();
            continue;
        }
        // Reach: the pivots this column's elimination visits, in topological order.
        topo.clear();
        for t in 0..touched.len() {
            let start = pivot_of_row[touched[t]];
            if start == NONE || mark[start] {
                continue;
            }
            mark[start] = true;
            stack.push((start, l_ptr[start]));
            while let Some(&(k, next)) = stack.last() {
                let mut q = next;
                let mut child = NONE;
                while q < l_ptr[k + 1] {
                    let kk = pivot_of_row[l_row[q]];
                    q += 1;
                    if kk != NONE && !mark[kk] {
                        child = kk;
                        break;
                    }
                }
                let top = stack.len() - 1;
                stack[top].1 = q;
                if child == NONE {
                    stack.pop();
                    topo.push(k);
                } else {
                    mark[child] = true;
                    stack.push((child, l_ptr[child]));
                }
            }
        }
        // Eliminate in topological order (the reverse of the DFS finish order).
        for &k in topo.iter().rev() {
            mark[k] = false;
            let xk = x[pivot_row[k]];
            if xk == 0.0 {
                continue;
            }
            for q in l_ptr[k]..l_ptr[k + 1] {
                let r = l_row[q];
                if !in_touched[r] {
                    in_touched[r] = true;
                    touched.push(r);
                }
                x[r] -= l_val[q] * xk;
            }
        }
        // Threshold pivoting over the unpivoted rows: the sparsest row among those within a
        // factor of the largest entry.
        let mut max_abs = 0.0f64;
        for &r in &touched {
            if pivot_of_row[r] == NONE {
                max_abs = max_abs.max(x[r].abs());
            }
        }
        let mut best = NONE;
        let mut best_abs = 0.0f64;
        if max_abs >= INDEPENDENCE_TOL * col_max {
            for &r in &touched {
                let a = x[r].abs();
                if pivot_of_row[r] == NONE
                    && a >= PIVOT_THRESHOLD * max_abs
                    && (best == NONE || row_len[r] < row_len[best])
                {
                    best = r;
                    best_abs = a;
                }
            }
        }
        if best != NONE && best_abs >= INDEPENDENCE_TOL * col_max {
            let k = pivot_row.len();
            let p = x[best];
            for &r in &touched {
                if pivot_of_row[r] == NONE && r != best && x[r] != 0.0 {
                    l_row.push(r);
                    l_val.push(x[r] / p);
                }
            }
            l_ptr.push(l_row.len());
            pivot_row.push(best);
            pivot_of_row[best] = k;
            basis.push(v);
        }
        for &r in &touched {
            x[r] = 0.0;
            in_touched[r] = false;
        }
        touched.clear();
    }
    for r in 0..m {
        if basis.len() == m {
            break;
        }
        if pivot_of_row[r] == NONE {
            basis.push(n + r);
        }
    }
    basis
}

/// The ranked basis guess alone (no factorization): the `m` variables farthest from their bounds
/// relative to their reduced costs, completed with the logicals of the rows with the smallest
/// duals. The warm start repairs whatever is dependent.
fn guess_basis(lp: &Model, form: &IpmForm, pt: &Point) -> Vec<BasisStatus> {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let mut status = vec![BasisStatus::NonbasicLower; n + m];
    let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(n + m);
    let mut place = |v: usize, x: f64, l: f64, u: f64, d: f64, status: &mut [BasisStatus]| {
        let dl = x - l;
        let du = u - x;
        status[v] = match (l.is_finite(), u.is_finite()) {
            (false, false) => BasisStatus::NonbasicFree,
            (true, false) => BasisStatus::NonbasicLower,
            (false, true) => BasisStatus::NonbasicUpper,
            (true, true) => {
                if dl <= du {
                    BasisStatus::NonbasicLower
                } else {
                    BasisStatus::NonbasicUpper
                }
            }
        };
        if l == u {
            return;
        }
        let near = dl.min(du).max(0.0);
        ranked.push((near / (d.abs() + 1e-300), v));
    };
    for j in 0..n {
        let f = form.form_col[j];
        if f == NONE {
            continue;
        }
        place(
            j,
            pt.x[f],
            lp.col_lower[j],
            lp.col_upper[j],
            pt.zl[f] - pt.zu[f],
            &mut status,
        );
    }
    for i in 0..m {
        let s = form.slack_of_row[i];
        if s == NONE {
            continue;
        }
        place(
            n + i,
            pt.x[s],
            lp.row_lower[i],
            lp.row_upper[i],
            pt.zl[s] - pt.zu[s],
            &mut status,
        );
    }
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for &(_, v) in ranked.iter().take(m) {
        status[v] = BasisStatus::Basic;
    }
    let have = ranked.len().min(m);
    if have < m {
        let mut rows: Vec<(f64, usize)> = (0..m)
            .filter(|&i| status[n + i] != BasisStatus::Basic)
            .map(|i| (pt.y[i].abs(), i))
            .collect();
        rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, i) in rows.iter().take(m - have) {
            status[n + i] = BasisStatus::Basic;
        }
    }
    status
}
