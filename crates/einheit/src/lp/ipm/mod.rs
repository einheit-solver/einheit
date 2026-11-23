//! # The interior-point method
//!
//! A primal-dual path-following interior-point solver for linear programs, standing beside the
//! simplex as a second LP engine: Mehrotra's predictor-corrector (Mehrotra 1992) with Gondzio's
//! multiple centrality correctors (Gondzio 1996). Each step is solved through the normal equations
//! `A Θ Aᵀ Δy = r` or the quasi-definite augmented system, whichever a symbolic cost comparison
//! makes cheaper, by a supernodal multifrontal factorization over an approximate minimum degree
//! ordering.
//!
//! The interior solution has no basis, so a **crossover** (on by default) turns it into an optimal
//! basic solution: the interior point is made complementary and pushed to a basis consistent with
//! it (Megiddo 1991; Bixby & Saltzman 1994), a second basis is guessed from the interior point's
//! primal and dual values, and the dual simplex races from both, which makes the result
//! interchangeable with a simplex solve's.
//!
//! The method never answers wrongly: an iterate that stops converging, or a model that turns out
//! infeasible or unbounded, falls back to the dual simplex, which certifies the status.
//!
//! [`solve`] runs the whole pipeline (presolve, scaling, the interior-point solve, crossover);
//! [`solve_model`] solves a model as given.

// The kernels here index several parallel flat arrays by one running index (a column, a row, a
// supernode); a range loop says that more plainly than zipped iterators.
#![allow(clippy::needless_range_loop)]
mod amd;
mod augmented;
mod cholesky;
mod column;
mod complementary;
mod crash;
mod crossover;
mod dense;
mod form;
mod kkt;
mod normal;

use std::time::Instant;

use crate::model::Model;

use crate::lp::simplex::{self, Options};
use crate::lp::solution::{Solution, Status, StopReason};
use form::IpmForm;
pub use kkt::KktChoice;
use kkt::KktSolver;

/// Settings of the interior-point method.
#[derive(Debug, Clone, PartialEq)]
pub struct IpmOptions {
    /// Turn the interior solution into an optimal basic one (see the module docs).
    pub crossover: bool,
    /// Race the dual simplex from the pushed basis beside the dual simplex from the ranked guess
    /// (the push moves the superbasic variables to bounds first); off, only the guess is cleaned
    /// up.
    pub crossover_push: bool,
    /// After the primal push, also push basic variables that sit at a bound out of the basis
    /// (the dual push).
    pub crossover_dual_push: bool,
    /// Race the dual simplex from the complementary push's basis (the interior point made
    /// complementary, then dual and primal pushes to a basis consistent with it) in place of the
    /// primal push's. On by default; off, `crossover_push` and `crossover_dual_push` decide the
    /// second arm.
    pub crossover_complementary: bool,
    /// Relative primal infeasibility, dual infeasibility and duality gap at which the iterate is
    /// optimal.
    pub tolerance: f64,
    /// Interior-point iterations before the method gives up and the simplex takes over.
    pub max_iters: u32,
    /// Most Gondzio centrality correctors per iteration.
    pub max_correctors: u32,
    /// The linear system the steps are solved through.
    pub system: KktChoice,
}

impl Default for IpmOptions {
    fn default() -> Self {
        Self {
            crossover: true,
            crossover_push: true,
            crossover_dual_push: false,
            crossover_complementary: true,
            tolerance: 1e-8,
            max_iters: 200,
            max_correctors: 4,
            system: KktChoice::Auto,
        }
    }
}

/// Which of the crossover's two racing cleanups produced the returned basis
/// ([`IpmReport::crossover_winner`]). The arms take turns under wall budgets, so which one finishes
/// first can change from run to run on the same model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CrossoverWinner {
    /// No crossover cleanup produced the solution: the crossover was off, did not run, or both
    /// arms failed.
    #[default]
    None,
    /// The dual simplex from the pushed basis (the complementary push's, or the primal push's).
    Push,
    /// The dual simplex from the ranked guess.
    Guess,
}

impl CrossoverWinner {
    /// The `--stats` name: `none`, `push` or `guess`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            CrossoverWinner::None => "none",
            CrossoverWinner::Push => "push",
            CrossoverWinner::Guess => "guess",
        }
    }
}

/// What the interior-point phase did, carried on [`Solution::ipm`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IpmReport {
    /// Interior-point steps taken, over every run of the solve (the run repeated under raised
    /// regularization included).
    pub iters: u32,
    /// Centrality correctors accepted, over all iterations.
    pub correctors: u32,
    /// Whether the interior-point phase reached its tolerance, or handed its best iterate to the
    /// crossover in place of a converged one ([`IpmReport::handed_off`]).
    pub converged: bool,
    /// Whether the iterations stopped short of the tolerance and handed their best iterate, close
    /// enough to optimal for the crossover's cleanup, to the crossover. [`IpmReport::converged`]
    /// is set too, so the two together tell a converged run from a handed-off one.
    pub handed_off: bool,
    /// Whether the dual simplex had to take over from scratch (the interior phase failed).
    pub fell_back: bool,
    /// Whether the system refused memory for the factor, which ended the interior phase: the
    /// dual simplex took over ([`fell_back`](Self::fell_back) is set too).
    pub factor_refused: bool,
    /// Simplex iterations of the crossover's cleanup (0 without crossover).
    pub crossover_iters: u64,
    /// The racing cleanup whose optimal basis the crossover returned.
    pub crossover_winner: CrossoverWinner,
    /// Superbasic variables (nonbasic, off their bounds) the crossover's primal push started with.
    pub crossover_superbasics: usize,
    /// Basis changes the primal and dual pushes made, and those of the dual push alone.
    pub crossover_pushes: u64,
    pub crossover_dual_pushes: u64,
    /// The linear system the steps were solved through: `"normal"`, `"augmented"` or `"column"`
    /// (the column-space normal equations), or `""` when the model has no rows and the simplex
    /// settled the columns without an interior-point step.
    pub system: &'static str,
    /// Rows of `A`, nonzeros of the lower triangle of the factored system, and of its factor; the
    /// system that ended the run, after a switch to the augmented system too.
    pub normal_rows: usize,
    pub normal_nnz: usize,
    pub factor_nnz: usize,
    /// Floating-point operations of one factorization.
    pub factor_flops: f64,
    /// Columns the normal equations split off as dense.
    pub dense_columns: usize,
    /// Wall seconds of the analysis (ordering and symbolic factorization).
    pub analyze_secs: f64,
    /// Wall seconds of the interior-point iterations.
    pub iterate_secs: f64,
    /// Wall seconds of the crossover.
    pub crossover_secs: f64,
    /// The most pivots one factorization had to replace or regularize.
    pub regularized_pivots: usize,
    /// Whether the augmented system's iterations failed and were run again under the raised
    /// regularization.
    pub regularization_escalated: bool,
    /// Relative primal infeasibility, dual infeasibility and gap of the iterate the run ended on:
    /// the converged one, the one handed to the crossover, or else the last one checked.
    pub primal_infeas: f64,
    pub dual_infeas: f64,
    pub gap: f64,
}

/// Solve `lp` by the interior-point method under the shipped pipeline: presolve and scaling as
/// `opts` asks (the same composition [`simplex::solve`] runs), then [`solve_model`].
#[must_use]
pub fn solve(lp: &Model, opts: &Options, ipm: &IpmOptions) -> Solution {
    simplex::solve_pipeline(lp, opts, |model, use_opts| {
        solve_model(model, use_opts, ipm)
    })
}

/// Solve `lp` as given (no presolve, no scaling) by the interior-point method, with crossover
/// when [`IpmOptions::crossover`] asks for it. `opts` carries the time limit and the settings the
/// simplex runs under when it finishes the crossover or takes over.
#[must_use]
pub fn solve_model(lp: &Model, opts: &Options, ipm: &IpmOptions) -> Solution {
    let started = Instant::now();
    let deadline = opts
        .time_limit
        .and_then(|t| crate::lp::deadline::after(started, t));
    let mut report = IpmReport::default();
    let form = IpmForm::of(lp);
    if form.m == 0 {
        // Nothing couples the columns: the simplex settles each at its best bound.
        let mut sol = simplex::solve_with_presolve(lp, false, |m| simplex::solve(m, &plain(opts)));
        sol.ipm = Some(report);
        return sol;
    }
    let t_an = Instant::now();
    let mut kkt = KktSolver::new(&form, ipm.system);
    report.analyze_secs = t_an.elapsed().as_secs_f64();
    report.normal_rows = form.m;

    let t_it = Instant::now();
    let mut outcome = iterate(&form, &mut kkt, ipm, deadline, opts, started, &mut report);
    // An augmented run whose factorization broke down is run once more from the start under the
    // raised regularization.
    if matches!(outcome, Iterate::BrokeDown) && kkt.escalate_regularization() {
        report.regularization_escalated = true;
        outcome = iterate(&form, &mut kkt, ipm, deadline, opts, started, &mut report);
    }
    report.iterate_secs = t_it.elapsed().as_secs_f64();
    // The system's measures are read after the iterations, so they describe the system that
    // ended the run, also after a switch to the augmented system.
    report.system = kkt.kind();
    report.normal_nnz = kkt.matrix_nnz();
    report.factor_nnz = kkt.factor_nnz();
    report.factor_flops = kkt.factor_flops();
    report.dense_columns = kkt.dense_columns();
    report.handed_off = matches!(outcome, Iterate::HandedOff(..));
    // A handed-off run reports the measures of the iterate the crossover received, not of the
    // last iterate it checked.
    if let Iterate::HandedOff(_, measures) = &outcome {
        (report.primal_infeas, report.dual_infeas, report.gap) = *measures;
    }
    #[cfg(feature = "ipm-trace")]
    {
        let (f, s, k) = kkt.trace_totals();
        eprintln!(
            "ipm-trace: iterate {:.3}s = factor {f:.3}s + {k} solves {s:.3}s + rest {:.3}s",
            report.iterate_secs,
            report.iterate_secs - f - s
        );
    }

    let mut sol = match outcome {
        Iterate::Converged(point) | Iterate::HandedOff(point, _) => {
            report.converged = true;
            if ipm.crossover {
                let t_cr = Instant::now();
                let mut sol = crossover::run(
                    lp,
                    &form,
                    &point,
                    opts,
                    ipm.crossover_push,
                    ipm.crossover_dual_push,
                    ipm.crossover_complementary,
                    deadline,
                    report.iterate_secs,
                    &mut report,
                );
                report.crossover_secs = t_cr.elapsed().as_secs_f64();
                if sol.status != Status::Optimal && sol.stop_reason != StopReason::TimeLimit {
                    // The cleanup disagreed with the interior point; let the simplex decide alone,
                    // on what is left of the time limit.
                    report.fell_back = true;
                    let o = fallback_options(opts, deadline);
                    sol = simplex::solve_with_presolve(lp, false, |m| simplex::solve(m, &o));
                }
                sol
            } else {
                interior_solution(lp, &form, &point)
            }
        }
        Iterate::TimeLimit => {
            let mut sol = Solution::structurally_infeasible();
            sol.status = Status::IterationLimit;
            sol.stop_reason = StopReason::TimeLimit;
            sol
        }
        Iterate::Stopped(name) => {
            let mut sol = Solution::structurally_infeasible();
            sol.status = Status::IterationLimit;
            sol.stop_reason = StopReason::Stopped;
            sol.stopped_by = Some(name);
            sol
        }
        Iterate::Failed | Iterate::BrokeDown | Iterate::Refused => {
            report.factor_refused = matches!(outcome, Iterate::Refused);
            report.fell_back = true;
            let o = fallback_options(opts, deadline);
            simplex::solve_with_presolve(lp, false, |m| simplex::solve(m, &o))
        }
    };
    sol.ipm = Some(report);
    sol
}

/// The options the dual simplex falls back under, after failed iterations or a failed crossover:
/// [`plain`]'s, with the time limit cut to what `deadline` leaves, so a fallback never runs the
/// caller's whole limit a second time.
fn fallback_options(opts: &Options, deadline: Option<Instant>) -> Options {
    Options {
        time_limit: deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64()),
        ..plain(opts)
    }
}

/// The simplex options a fallback or a crossover cleanup runs under: the caller's, with presolve
/// and scaling off (the model is already the pipeline's) and the dual driver.
fn plain(opts: &Options) -> Options {
    Options {
        presolve: simplex::PresolveMode::Off,
        scale: false,
        driver: simplex::Driver::Dual,
        ..opts.clone()
    }
}

/// An interior iterate of the form.
#[derive(Debug, Clone)]
pub(crate) struct Point {
    pub(crate) x: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) zl: Vec<f64>,
    pub(crate) zu: Vec<f64>,
}

/// An iterate's relative primal infeasibility, dual infeasibility and gap.
type Measures = (f64, f64, f64);

enum Iterate {
    Converged(Point),
    /// Stopped short of the tolerance with a best iterate close enough to optimal for the
    /// crossover to finish from.
    HandedOff(Point, Measures),
    TimeLimit,
    /// A controller on [`Options::callbacks`] asked to stop; it is named.
    Stopped(String),
    Failed,
    /// Failed on a factorization that broke down: a NaN in the iterate or the direction, or an
    /// iterate that diverged.
    BrokeDown,
    /// The system refused memory for the factor ([`KktSolver::refused`]).
    Refused,
}

/// The step-to-boundary fraction.
const STEP_FRACTION: f64 = 0.9995;
/// Primal regularization of a free column (its `Θ⁻¹`, which has no bound term to keep it away
/// from zero).
const PRIMAL_REG: f64 = 1e-10;
/// Gondzio's target box around `σμ` and the least step improvement a corrector must buy.
const GONDZIO_BETA_MIN: f64 = 0.1;
const GONDZIO_BETA_MAX: f64 = 10.0;
const GONDZIO_ACCEPT: f64 = 1.01;
/// An iterate whose relative residuals and gap are all below this is handed to the crossover when
/// the iterations stall or break down (the simplex cleanup absorbs the rest, far cheaper than a
/// solve from scratch).
const HANDOFF_TOL: f64 = 1e-3;
/// A primal residual this many times what the last step should have left marks a solve that lost
/// its accuracy (see `iterate`).
const ACCURACY_LOSS: f64 = 100.0;
/// Iterates whose norm exceeds this are taken as divergence (an infeasible or unbounded model).
const DIVERGENCE: f64 = 1e30;

/// Which bounds each column has.
struct Bounds {
    has_l: Vec<bool>,
    has_u: Vec<bool>,
    n_compl: usize,
}

impl Bounds {
    fn of(form: &IpmForm) -> Self {
        let has_l: Vec<bool> = form.lo.iter().map(|v| v.is_finite()).collect();
        let has_u: Vec<bool> = form.hi.iter().map(|v| v.is_finite()).collect();
        let n_compl = has_l.iter().filter(|&&b| b).count() + has_u.iter().filter(|&&b| b).count();
        Self {
            has_l,
            has_u,
            n_compl,
        }
    }
}

/// The workspace of one Newton direction.
struct Direction {
    dx: Vec<f64>,
    dy: Vec<f64>,
    dzl: Vec<f64>,
    dzu: Vec<f64>,
}

impl Direction {
    fn new(n: usize, m: usize) -> Self {
        Self {
            dx: vec![0.0; n],
            dy: vec![0.0; m],
            dzl: vec![0.0; n],
            dzu: vec![0.0; n],
        }
    }
}

/// The scratch vectors of the Newton solves.
struct Scratch {
    rhat: Vec<f64>,
    tn: Vec<f64>,
}

/// Solve the Newton system for the right-hand side `(rp, rd, rcl, rcu)`:
///
/// ```text
///   A dx              = rp
///   Aᵀdy + dzl − dzu  = rd
///   Zl dx + Xl dzl    = rcl
///  −Zu dx + Xu dzu    = rcu
/// ```
///
/// with `Xl = x − l`, `Xu = u − x`, through the normal equations of the last factorization.
#[allow(clippy::too_many_arguments)]
fn newton_solve(
    form: &IpmForm,
    kkt: &mut KktSolver,
    bounds: &Bounds,
    xl: &[f64],
    xu: &[f64],
    pt: &Point,
    rp: &[f64],
    rd: &[f64],
    rcl: &[f64],
    rcu: &[f64],
    s: &mut Scratch,
    d: &mut Direction,
) {
    let n = form.n;
    for j in 0..n {
        let mut r = rd[j];
        if bounds.has_l[j] {
            r -= rcl[j] / xl[j];
        }
        if bounds.has_u[j] {
            r += rcu[j] / xu[j];
        }
        s.rhat[j] = r;
    }
    kkt.solve(form, &s.rhat, rp, &mut d.dx, &mut d.dy);
    for j in 0..n {
        let dx = d.dx[j];
        d.dzl[j] = if bounds.has_l[j] {
            (rcl[j] - pt.zl[j] * dx) / xl[j]
        } else {
            0.0
        };
        d.dzu[j] = if bounds.has_u[j] {
            (rcu[j] + pt.zu[j] * dx) / xu[j]
        } else {
            0.0
        };
    }
}

/// The longest primal and dual steps (capped at 1) that keep the iterate inside its bounds.
fn max_steps(bounds: &Bounds, xl: &[f64], xu: &[f64], pt: &Point, d: &Direction) -> (f64, f64) {
    let mut ap = 1.0f64;
    let mut ad = 1.0f64;
    for j in 0..d.dx.len() {
        let dx = d.dx[j];
        if bounds.has_l[j] {
            if dx < 0.0 {
                ap = ap.min(-xl[j] / dx);
            }
            if d.dzl[j] < 0.0 {
                ad = ad.min(-pt.zl[j] / d.dzl[j]);
            }
        }
        if bounds.has_u[j] {
            if dx > 0.0 {
                ap = ap.min(xu[j] / dx);
            }
            if d.dzu[j] < 0.0 {
                ad = ad.min(-pt.zu[j] / d.dzu[j]);
            }
        }
    }
    (ap, ad)
}

/// The infinity norm, `NaN` when any entry is `NaN` (so a broken iterate cannot read as small).
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, &x| {
        if x.is_nan() || a.is_nan() {
            f64::NAN
        } else {
            a.max(x.abs())
        }
    })
}

/// Mehrotra's predictor-corrector iterations from Mehrotra's starting point.
#[allow(clippy::too_many_lines)]
fn iterate(
    form: &IpmForm,
    kkt: &mut KktSolver,
    ipm: &IpmOptions,
    deadline: Option<Instant>,
    opts: &Options,
    started: Instant,
    report: &mut IpmReport,
) -> Iterate {
    let (m, n) = (form.m, form.n);
    let bounds = Bounds::of(form);
    let mut theta = vec![1.0; n];
    let mut s = Scratch {
        rhat: vec![0.0; n],
        tn: vec![0.0; n],
    };
    #[cfg(feature = "ipm-trace")]
    eprintln!(
        "ipm-trace: form m={m} n={n} free={} lower-only={} upper-only={} boxed={}",
        (0..n)
            .filter(|&j| !bounds.has_l[j] && !bounds.has_u[j])
            .count(),
        (0..n)
            .filter(|&j| bounds.has_l[j] && !bounds.has_u[j])
            .count(),
        (0..n)
            .filter(|&j| !bounds.has_l[j] && bounds.has_u[j])
            .count(),
        (0..n)
            .filter(|&j| bounds.has_l[j] && bounds.has_u[j])
            .count(),
    );
    let b_norm = inf_norm(&form.b);
    let c_norm = inf_norm(&form.c);

    // ---- Starting point ------------------------------------------------------------------
    let mut pt = match starting_point(form, kkt, &bounds, &mut s) {
        Some(p) => p,
        None if kkt.refused() => return Iterate::Refused,
        None => return Iterate::Failed,
    };
    let mut xl = vec![0.0; n];
    let mut xu = vec![0.0; n];
    let mut rp = vec![0.0; m];
    let mut rd = vec![0.0; n];
    let mut rcl = vec![0.0; n];
    let mut rcu = vec![0.0; n];
    let mut aff = Direction::new(n, m);
    let mut dir = Direction::new(n, m);
    let mut cor = Direction::new(n, m);
    let mut best_merit = f64::INFINITY;
    let mut stalls = 0u32;
    // The best iterate so far, by its worst relative residual: a crossover can finish from it
    // when the iterations stall short of the tolerance.
    let mut best: Option<(f64, Point, Measures)> = None;
    // The iterations of earlier runs on this report (the run before a regularization
    // escalation), so `iters` counts the steps of every run, as `correctors` does.
    let base_iters = report.iters;
    // Whether the iterations have moved to the augmented system (see `switch_to_augmented`).
    let mut switched = false;
    // The primal residual the last step should have left, and the point before it.
    let mut last_step: Option<(f64, Point)> = None;

    // One pass past the last step measures the iterate that step left: it is checked for
    // convergence like every other, and is a candidate for the handoff, before the run gives up.
    for iter in 0..=ipm.max_iters {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Iterate::TimeLimit;
        }
        // The controllers are polled once per iteration, in the phase a non-simplex backend
        // reports in; the iterate's objective and residuals are not computed for them.
        if !opts.callbacks.is_empty() {
            let progress = simplex::Progress {
                phase: simplex::ProgressPhase::Backend,
                event: simplex::ProgressEvent::Periodic,
                iters: u64::from(iter),
                objective: f64::NAN,
                primal_infeasibility: f64::NAN,
                dual_infeasibility: f64::NAN,
                elapsed: started.elapsed(),
            };
            if let Some(name) = opts.callbacks.report_progress(&progress) {
                return Iterate::Stopped(name);
            }
        }
        // ---- Residuals, complementarity, convergence -------------------------------------
        let mut compl = 0.0;
        for j in 0..n {
            if bounds.has_l[j] {
                xl[j] = pt.x[j] - form.lo[j];
                compl += xl[j] * pt.zl[j];
            }
            if bounds.has_u[j] {
                xu[j] = form.hi[j] - pt.x[j];
                compl += xu[j] * pt.zu[j];
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let mu = if bounds.n_compl > 0 {
            compl / bounds.n_compl as f64
        } else {
            0.0
        };
        form.mul(&pt.x, &mut rp);
        for i in 0..m {
            rp[i] = form.b[i] - rp[i];
        }
        form.mul_t(&pt.y, &mut rd);
        let mut pobj = 0.0;
        let mut dobj = 0.0;
        for i in 0..m {
            dobj += form.b[i] * pt.y[i];
        }
        for j in 0..n {
            rd[j] = form.c[j] - rd[j] - pt.zl[j] + pt.zu[j];
            pobj += form.c[j] * pt.x[j];
            if bounds.has_l[j] {
                dobj += form.lo[j] * pt.zl[j];
            }
            if bounds.has_u[j] {
                dobj -= form.hi[j] * pt.zu[j];
            }
        }
        let pinf = inf_norm(&rp) / (1.0 + b_norm);
        let dinf = inf_norm(&rd) / (1.0 + c_norm);
        // A step scales the primal residual by `1 − α_p` when its direction solves `A Δx = r_p`;
        // one that grew it by orders of magnitude past that came from a solve that lost its
        // accuracy (the normal equations near the optimum, where Θ spans many orders: dano3_3's
        // residual went from 4e-10 to 5e-6 on a 0.53 step). The step is taken back and the
        // iterations go on in the augmented system.
        if let Some((expected, back)) = last_step.take()
            && pinf > ACCURACY_LOSS * expected.max(ipm.tolerance)
            && switch_to_augmented(form, kkt, &mut switched)
        {
            pt = back;
            continue;
        }
        let gap = (pobj - dobj).abs() / (1.0 + pobj.abs());
        report.iters = base_iters + iter;
        report.primal_infeas = pinf;
        report.dual_infeas = dinf;
        report.gap = gap;
        if pinf <= ipm.tolerance && dinf <= ipm.tolerance && gap <= ipm.tolerance {
            return Iterate::Converged(pt);
        }
        if !(pinf.is_finite() && dinf.is_finite() && gap.is_finite() && mu.is_finite())
            || inf_norm(&pt.x) > DIVERGENCE
            || inf_norm(&pt.y) > DIVERGENCE
        {
            return broke_down(best, ipm);
        }
        #[cfg(feature = "ipm-trace")]
        eprintln!(
            "ipm-trace: it={iter} pobj={pobj:.10e} dobj={dobj:.10e} pinf={pinf:.2e} dinf={dinf:.2e} gap={gap:.2e} mu={mu:.2e} |x|={:.2e} |y|={:.2e}",
            inf_norm(&pt.x),
            inf_norm(&pt.y)
        );
        let merit = if gap.is_finite() {
            pinf.max(dinf).max(gap)
        } else {
            f64::INFINITY
        };
        if best.as_ref().is_none_or(|(m, _, _)| merit < *m) {
            best = Some((merit, pt.clone(), (pinf, dinf, gap)));
        }
        if iter == ipm.max_iters {
            break; // the steps are spent: this pass only measured the last one's iterate
        }
        if merit < 0.5 * best_merit {
            best_merit = merit;
            stalls = 0;
        } else {
            stalls += 1;
            let patience = if best_merit <= HANDOFF_TOL { 5 } else { 30 };
            if stalls > patience {
                // The normal equations lose accuracy near the optimum on some models (their
                // pivots cancel as Θ spreads), where the augmented system's regularized `LDLᵀ`
                // does not: on dano3_3 the normal equations stall at a primal residual of 2e-4,
                // and the augmented system converges to 3e-14. The iterations go on from the
                // current point once in the augmented system before they give up.
                // Only a stall on a feasible iterate (the gap alone stuck) is the accuracy loss
                // the switch repairs; an iterate still far from feasible crawls in both systems
                // (proteindesign121hz512p9: primal infeasibility 15 at the stall) and goes to
                // the fallback as before.
                if pinf.max(dinf) <= HANDOFF_TOL && switch_to_augmented(form, kkt, &mut switched) {
                    stalls = 0;
                    best_merit = merit;
                } else {
                    return give_up(best, ipm);
                }
            }
        }

        // ---- Factor the normal equations ---------------------------------------------------
        for j in 0..n {
            let mut dj = if bounds.has_l[j] || bounds.has_u[j] {
                0.0
            } else {
                PRIMAL_REG
            };
            if bounds.has_l[j] {
                dj += pt.zl[j] / xl[j];
            }
            if bounds.has_u[j] {
                dj += pt.zu[j] / xu[j];
            }
            theta[j] = 1.0 / dj;
        }
        kkt.factorize(form, &theta, &pt.x);
        if kkt.refused() {
            return Iterate::Refused;
        }
        report.regularized_pivots = report.regularized_pivots.max(kkt.replaced_pivots());

        // ---- Predictor ---------------------------------------------------------------------
        for j in 0..n {
            rcl[j] = if bounds.has_l[j] {
                -xl[j] * pt.zl[j]
            } else {
                0.0
            };
            rcu[j] = if bounds.has_u[j] {
                -xu[j] * pt.zu[j]
            } else {
                0.0
            };
        }
        newton_solve(
            form, kkt, &bounds, &xl, &xu, &pt, &rp, &rd, &rcl, &rcu, &mut s, &mut aff,
        );
        // A factorization that broke down (a NaN in the direction) ends the iterations here,
        // before a step can carry the breakdown into the iterate.
        if !(inf_norm(&aff.dx).is_finite() && inf_norm(&aff.dy).is_finite()) {
            if switch_to_augmented(form, kkt, &mut switched) {
                continue;
            }
            return broke_down(best, ipm);
        }
        let (ap_aff, ad_aff) = max_steps(&bounds, &xl, &xu, &pt, &aff);
        let mut compl_aff = 0.0;
        for j in 0..n {
            if bounds.has_l[j] {
                compl_aff += (xl[j] + ap_aff * aff.dx[j]) * (pt.zl[j] + ad_aff * aff.dzl[j]);
            }
            if bounds.has_u[j] {
                compl_aff += (xu[j] - ap_aff * aff.dx[j]) * (pt.zu[j] + ad_aff * aff.dzu[j]);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let mu_aff = compl_aff / bounds.n_compl.max(1) as f64;
        let sigma = if mu > 0.0 && mu_aff.is_finite() {
            (mu_aff / mu).powi(3).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let target = sigma * mu;

        // ---- Corrector ---------------------------------------------------------------------
        for j in 0..n {
            if bounds.has_l[j] {
                rcl[j] = target - xl[j] * pt.zl[j] - aff.dx[j] * aff.dzl[j];
            }
            if bounds.has_u[j] {
                rcu[j] = target - xu[j] * pt.zu[j] + aff.dx[j] * aff.dzu[j];
            }
        }
        newton_solve(
            form, kkt, &bounds, &xl, &xu, &pt, &rp, &rd, &rcl, &rcu, &mut s, &mut dir,
        );
        let (mut ap, mut ad) = max_steps(&bounds, &xl, &xu, &pt, &dir);

        // ---- Gondzio's centrality correctors -----------------------------------------------
        for _ in 0..ipm.max_correctors {
            if ap >= 1.0 && ad >= 1.0 {
                break;
            }
            let ap_t = (1.5 * ap + 0.1).min(1.0);
            let ad_t = (1.5 * ad + 0.1).min(1.0);
            let lo_t = GONDZIO_BETA_MIN * target;
            let hi_t = GONDZIO_BETA_MAX * target;
            // The corrector's complementarity right-hand side: push each trial product back into
            // the target box, on top of the current direction's own right-hand side.
            let mut any = false;
            for j in 0..n {
                let mut extra_l = 0.0;
                if bounds.has_l[j] {
                    let v = (xl[j] + ap_t * dir.dx[j]) * (pt.zl[j] + ad_t * dir.dzl[j]);
                    extra_l = if v < lo_t {
                        lo_t - v
                    } else if v > hi_t {
                        (hi_t - v).max(-hi_t)
                    } else {
                        0.0
                    };
                }
                let mut extra_u = 0.0;
                if bounds.has_u[j] {
                    let v = (xu[j] - ap_t * dir.dx[j]) * (pt.zu[j] + ad_t * dir.dzu[j]);
                    extra_u = if v < lo_t {
                        lo_t - v
                    } else if v > hi_t {
                        (hi_t - v).max(-hi_t)
                    } else {
                        0.0
                    };
                }
                any |= extra_l != 0.0 || extra_u != 0.0;
                cor.dzl[j] = rcl[j] + extra_l;
                cor.dzu[j] = rcu[j] + extra_u;
            }
            if !any {
                break;
            }
            let (ncl, ncu) = (cor.dzl.clone(), cor.dzu.clone());
            newton_solve(
                form, kkt, &bounds, &xl, &xu, &pt, &rp, &rd, &ncl, &ncu, &mut s, &mut cor,
            );
            let (cp, cd) = max_steps(&bounds, &xl, &xu, &pt, &cor);
            if cp + cd >= GONDZIO_ACCEPT * (ap + ad) {
                std::mem::swap(&mut dir, &mut cor);
                rcl.copy_from_slice(&ncl);
                rcu.copy_from_slice(&ncu);
                ap = cp;
                ad = cd;
                report.correctors += 1;
            } else {
                break;
            }
        }

        // ---- Step ---------------------------------------------------------------------------
        #[cfg(feature = "ipm-trace")]
        eprintln!(
            "ipm-trace:   sigma={sigma:.2e} ap={ap:.3e} ad={ad:.3e} replaced={}",
            kkt.replaced_pivots()
        );
        let ap = (STEP_FRACTION * ap).min(1.0);
        let ad = (STEP_FRACTION * ad).min(1.0);
        if !switched {
            last_step = Some(((1.0 - ap) * pinf, pt.clone()));
        }
        for j in 0..n {
            pt.x[j] += ap * dir.dx[j];
            // Rounding can land a large coordinate exactly on its bound; keep it strictly inside.
            if bounds.has_l[j] && pt.x[j] <= form.lo[j] {
                pt.x[j] = form.lo[j] + f64::EPSILON * form.lo[j].abs().max(1.0);
            }
            if bounds.has_u[j] && pt.x[j] >= form.hi[j] {
                pt.x[j] = form.hi[j] - f64::EPSILON * form.hi[j].abs().max(1.0);
            }
            if bounds.has_l[j] {
                pt.zl[j] += ad * dir.dzl[j];
            }
            if bounds.has_u[j] {
                pt.zu[j] += ad * dir.dzu[j];
            }
        }
        for i in 0..m {
            pt.y[i] += ad * dir.dy[i];
        }
    }
    // Every step ran and the last one's iterate was checked above without converging; `iters`
    // counts the steps.
    report.iters = base_iters + ipm.max_iters;
    give_up(best, ipm)
}

/// Replace a normal-equations system (either kind) by the augmented system for the rest of the
/// iterations, once; returns whether it did.
fn switch_to_augmented(form: &IpmForm, kkt: &mut KktSolver, switched: &mut bool) -> bool {
    if *switched || kkt.kind() == "augmented" {
        return false;
    }
    #[cfg(feature = "ipm-trace")]
    eprintln!(
        "ipm-trace: the {} system stalled; switching to the augmented system",
        kkt.kind()
    );
    *kkt = KktSolver::new(form, KktChoice::Augmented);
    *switched = true;
    true
}

/// The outcome when the iterations stop short of the tolerance: a crossover finishes from the
/// best iterate when that iterate is close enough to optimal for the simplex to clean up cheaply;
/// otherwise the simplex takes over from scratch.
fn give_up(best: Option<(f64, Point, Measures)>, ipm: &IpmOptions) -> Iterate {
    match best {
        Some((merit, pt, measures)) if ipm.crossover && merit <= HANDOFF_TOL => {
            Iterate::HandedOff(pt, measures)
        }
        _ => Iterate::Failed,
    }
}

/// [`give_up`] on a factorization that broke down.
fn broke_down(best: Option<(f64, Point, Measures)>, ipm: &IpmOptions) -> Iterate {
    match give_up(best, ipm) {
        Iterate::Failed => Iterate::BrokeDown,
        other => other,
    }
}

/// Mehrotra's starting point, adapted to bounded columns: least-squares `x` and `(y, z)`, shifted
/// into the interior of the bounds and the dual cone, then balanced (Mehrotra 1992, §7).
fn starting_point(
    form: &IpmForm,
    kkt: &mut KktSolver,
    bounds: &Bounds,
    s: &mut Scratch,
) -> Option<Point> {
    let (m, n) = (form.m, form.n);
    let theta = vec![1.0; n];
    let origin = vec![0.0; n];
    kkt.factorize(form, &theta, &origin);
    if kkt.refused() {
        return None;
    }
    // x = Aᵀ (A Aᵀ)⁻¹ b: the step system with Θ = I, r̂_d = 0, r_p = b.
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; m];
    s.rhat.fill(0.0);
    kkt.solve(form, &s.rhat, &form.b, &mut x, &mut w);
    // y = (A Aᵀ)⁻¹ A c, z = c − Aᵀ y: r̂_d = c, r_p = 0.
    let mut y = vec![0.0; m];
    let zero = vec![0.0; m];
    kkt.solve(form, &form.c, &zero, &mut s.tn, &mut y);
    form.mul_t(&y, &mut s.tn);
    let z: Vec<f64> = (0..n).map(|j| form.c[j] - s.tn[j]).collect();
    if x.iter().chain(&y).any(|v| !v.is_finite()) {
        return None;
    }
    // Primal shift: every finite gap at least `dp`.
    let mut min_gap = f64::INFINITY;
    for j in 0..n {
        if bounds.has_l[j] {
            min_gap = min_gap.min(x[j] - form.lo[j]);
        }
        if bounds.has_u[j] {
            min_gap = min_gap.min(form.hi[j] - x[j]);
        }
    }
    let dp = (-1.5 * min_gap).max(0.0);
    let mut zl = vec![0.0; n];
    let mut zu = vec![0.0; n];
    let mut min_z = f64::INFINITY;
    for j in 0..n {
        match (bounds.has_l[j], bounds.has_u[j]) {
            (true, true) => {
                zl[j] = z[j].max(0.0);
                zu[j] = (-z[j]).max(0.0);
                min_z = min_z.min(zl[j]).min(zu[j]);
            }
            (true, false) => {
                zl[j] = z[j];
                min_z = min_z.min(zl[j]);
            }
            (false, true) => {
                zu[j] = -z[j];
                min_z = min_z.min(zu[j]);
            }
            (false, false) => {}
        }
    }
    let dd = (-1.5 * min_z).max(0.0);
    // Place each column: a gap of at least `dp` (half the box when the box is narrower).
    let mut gaps_l = vec![0.0; n];
    let mut gaps_u = vec![0.0; n];
    for j in 0..n {
        let (l, u) = (form.lo[j], form.hi[j]);
        match (bounds.has_l[j], bounds.has_u[j]) {
            (true, true) => {
                let t = dp.max(1e-2 * (u - l));
                x[j] = clamp_inside(x[j], l, u, t);
                gaps_l[j] = x[j] - l;
                gaps_u[j] = u - x[j];
            }
            (true, false) => {
                x[j] = x[j].max(l) + dp;
                gaps_l[j] = x[j] - l;
            }
            (false, true) => {
                x[j] = x[j].min(u) - dp;
                gaps_u[j] = u - x[j];
            }
            (false, false) => {}
        }
        if bounds.has_l[j] {
            zl[j] += dd;
        }
        if bounds.has_u[j] {
            zu[j] += dd;
        }
    }
    // Mehrotra's balancing shift.
    let mut xz = 0.0;
    let mut sum_gap = 0.0;
    let mut sum_z = 0.0;
    for j in 0..n {
        if bounds.has_l[j] {
            xz += gaps_l[j] * zl[j];
            sum_gap += gaps_l[j];
            sum_z += zl[j];
        }
        if bounds.has_u[j] {
            xz += gaps_u[j] * zu[j];
            sum_gap += gaps_u[j];
            sum_z += zu[j];
        }
    }
    let dp2 = if sum_z > 0.0 { 0.5 * xz / sum_z } else { 0.0 };
    let dd2 = if sum_gap > 0.0 {
        0.5 * xz / sum_gap
    } else {
        0.0
    };
    for j in 0..n {
        let (l, u) = (form.lo[j], form.hi[j]);
        match (bounds.has_l[j], bounds.has_u[j]) {
            (true, true) => {
                x[j] = clamp_inside(x[j], l, u, gaps_l[j].min(gaps_u[j]) + dp2);
            }
            (true, false) => x[j] += dp2,
            (false, true) => x[j] -= dp2,
            (false, false) => {}
        }
        // Keep every dual strictly positive even when the least-squares duals were all zero.
        if bounds.has_l[j] {
            zl[j] = (zl[j] + dd2).max(1e-4);
        }
        if bounds.has_u[j] {
            zu[j] = (zu[j] + dd2).max(1e-4);
        }
    }
    Some(Point { x, y, zl, zu })
}

/// `x` moved to at least `t` inside the box `[l, u]`, or to its middle when the box is narrower
/// than `2t`.
fn clamp_inside(x: f64, l: f64, u: f64, t: f64) -> f64 {
    if 2.0 * t >= u - l {
        0.5 * (l + u)
    } else {
        x.max(l + t).min(u - t)
    }
}

/// The model-space solution of a converged interior point, without crossover.
fn interior_solution(lp: &Model, form: &IpmForm, pt: &Point) -> Solution {
    let mut sol = Solution::structurally_infeasible();
    sol.status = Status::Optimal;
    sol.x = form.model_x(lp, &pt.x);
    let obj: f64 = lp.obj.iter().zip(&sol.x).map(|(&c, &x)| c * x).sum();
    sol.objective = obj + lp.obj_offset;
    sol.row_duals = pt.y.iter().map(|&y| form.sign * y).collect();
    sol
}

#[cfg(test)]
mod tests;
