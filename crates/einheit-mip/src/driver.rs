//! The single-racer branch-and-bound loop (Branch-and-bound search — how Einheit walks the branch-and-bound tree on the racing fabric., 2026-07-10-bnb-core-build (Branch-and-bound search (successor of a retired planning page; see this manifest's dead-reference list).)).
//!
//! One racer, no fabric: pop a node (plunge target first, best-bound on backtrack) → prune
//! against the cached incumbent (the [`PruneRule`] cutoff, never-over-prune) → rebuild the bound
//! trail → [`reoptimize`] the node LP by dual warm-start → dispatch on the outcome
//! {Infeasible: prune · integral: verify-then-incumbent · fractional: branch, plunge one child}.
//! A racer solves every node it picks up **to completion** — no mid-solve polling, no bail
//! (racer-speed-first; Method placement — what runs on which racing-fabric level (the racing fabric places data at L0/L1/L2; this is the matching placement rule for computation).).
//!
//! **Key space.** All bound/incumbent comparisons run in *minimization key space*:
//! `key(v) = v` for a `Minimize` model, `key(v) = -v` for `Maximize` — one comparator, no
//! sense-branching on the hot path. Reported values are mapped back to the model's sense.

use crate::brancher::{BranchDir, Brancher, MostFractional};
use crate::dive;
use crate::fp;
use crate::incumbent::{self, Incumbent};
use crate::prune::PruneRule;
use crate::pump::EventPump;
use crate::reporter::{Reporter, SearchEvent, Silent};
use crate::tree::{BranchStep, NodeId, Tree};
use crate::{MipOptions, MipSolution, MipStatus};
use einheit_lp::solution::BasisStatus;
use einheit_lp::{
    Driver, Lp, Options, PresolveMode, Sense, Solution, Status, WarmStart, reoptimize, solve,
};
use std::time::Instant;

/// Solve `lp` as a MIP with most-fractional branching — the stateless baseline (and the
/// lever-gate oracle arm). The shipped CLI default is pseudocost since the flip.
#[must_use]
pub fn solve_mip(lp: &Lp, opts: &MipOptions) -> MipSolution {
    solve_mip_with(lp, opts, MostFractional)
}

/// Solve `lp` as a MIP with a caller-chosen [`Brancher`] (ADR 0002 (Pluggable strategies) —
/// static dispatch; the racing seam for whole search shapes is ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds)), not this hook).
#[must_use]
pub fn solve_mip_with<Br: Brancher>(lp: &Lp, opts: &MipOptions, brancher: Br) -> MipSolution {
    solve_mip_reported(lp, opts, brancher, &mut Silent)
}

/// Solve with a caller-chosen [`Brancher`] AND [`Reporter`]. Both are monomorphized in;
/// [`Silent`] (`ACTIVE = false`) makes every reporting site statically dead — `solve_mip` /
/// `solve_mip_with` ARE this function under `Silent`, cycle-identical to a build without the
/// seam. The caller owns the reporter and calls [`Reporter::on_done`] itself after the solve.
#[must_use]
pub fn solve_mip_reported<Br: Brancher, R: Reporter>(
    lp: &Lp,
    opts: &MipOptions,
    brancher: Br,
    rep: &mut R,
) -> MipSolution {
    Search::new(lp, opts, brancher, rep).run()
}

/// Why the main loop stopped.
enum Stop {
    /// Frontier exhausted — the proof is closed.
    Proven,
    Time,
    Nodes,
    /// The global relative gap closed to [`MipOptions::mip_gap`] — proven within-gap.
    Gap,
    /// A node LP ended without a conclusion (iteration cap) — no trustworthy bound.
    Unknown,
    /// A controller in [`MipOptions::callbacks`] asked to stop.
    Stopped,
}

struct Search<'a, Br: Brancher, R: Reporter> {
    lp: &'a Lp,
    /// The output seam: every use sits behind `if R::ACTIVE` — statically dead under
    /// [`Silent`].
    rep: &'a mut R,
    opts: &'a MipOptions,
    brancher: Br,
    /// Node-LP options: the caller's [`MipOptions::lp`] with the v1 invariants forced.
    lp_opts: Options,
    /// `+1.0` for Minimize, `-1.0` for Maximize — `key(v) = dir * v`.
    dir: f64,
    rule: PruneRule,
    start: Instant,

    tree: Tree,
    /// The plunge target: dive here next, skipping the frontier (Branch-and-bound search — how Einheit walks the branch-and-bound tree on the racing fabric.).
    plunge: Option<NodeId>,
    incumbent: Option<Incumbent>,
    /// Prune threshold in key space (`+inf` until the first incumbent verifies).
    cutoff_key: f64,

    nodes: u64,
    lp_iters: u64,
    /// DSE recompute totals across every LP the search runs (root + nodes + dives + probes) —
    /// the [`MipSolution::lp_dse_recomputes`] / [`MipSolution::lp_dse_batched_recomputes`] pair.
    lp_dse_recomputes: u64,
    lp_dse_batched_recomputes: u64,
    /// LP reoptimizations spent by the rounding dive — the lever's public non-vacuity
    /// observable. Kept OUT of `nodes` (the tree-size diagnostic): a dive is a probe, not search.
    dive_solves: u64,
    /// Candidates the node LP called integral that FAILED original-model re-verification —
    /// zero on a healthy solve; a nonzero count is a correctness alarm, reported not swallowed.
    failed_verifications: u64,
    /// Incumbents installed by a primal heuristic — the lever's non-vacuity observable.
    heur_incumbents: u64,
    /// Feasibility-pump counters (pump LP count + found flag), reported under `--stats`.
    fp_stats: fp::FpStats,
    /// The event pump to [`MipOptions::callbacks`]; `None` when there are none.
    pump: Option<EventPump>,
    /// When the last periodic snapshot went to the pump, seconds into the solve.
    last_snapshot: f64,
    /// Level-2 incumbents installed / refused by verification.
    level2_imports: u64,
    level2_rejects: u64,
}

/// Nodes between two checks of the clock for a periodic snapshot to the callbacks.
const SNAPSHOT_CHECK_NODES: u64 = 64;
/// Seconds between two periodic snapshots to the callbacks. A reporting cadence: it changes what
/// observers see and when a controller is asked, never the search path.
const SNAPSHOT_SECS: f64 = 0.1;

/// While no incumbent exists, re-dive every this-many tree nodes — the root dive is the
/// main weapon; this is the cheap periodic retry as the tree's LP points drift. Small enough to
/// re-fire within the Sprint cap even at slow-node rates, large enough to stay noise on fast-node
/// instances (a dive is ≤ #integer-columns LP solves, run only while the cutoff is +inf).
const DIVE_RETRY_NODES: u64 = 5_000;

impl<'a, Br: Brancher, R: Reporter> Search<'a, Br, R> {
    fn new(lp: &'a Lp, opts: &'a MipOptions, brancher: Br, rep: &'a mut R) -> Self {
        // Force the two v1 contract invariants regardless of what rode in on `opts.lp`:
        // dual simplex (reoptimize's entry requirement) and presolve OFF (the LP presolve is not
        // MIP-sound — it substitutes away integer columns; The LP<->B&B reoptimization contract — what einheit-lp exposes so the bnb-search core can warm-start each node off its parent's basis.).
        // The node LPs report nothing: the search reports through its own callbacks.
        let lp_opts = Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            callbacks: einheit_lp::Callbacks::new(),
            ..opts.lp.clone()
        };
        Search {
            lp,
            rep,
            opts,
            brancher,
            lp_opts,
            dir: match lp.sense {
                Sense::Minimize => 1.0,
                Sense::Maximize => -1.0,
            },
            rule: PruneRule::for_model(lp),
            start: Instant::now(),
            tree: Tree::new(),
            plunge: None,
            incumbent: None,
            cutoff_key: f64::INFINITY,
            nodes: 0,
            lp_iters: 0,
            lp_dse_recomputes: 0,
            lp_dse_batched_recomputes: 0,
            dive_solves: 0,
            failed_verifications: 0,
            heur_incumbents: 0,
            fp_stats: fp::FpStats::default(),
            pump: EventPump::start(&opts.callbacks),
            last_snapshot: 0.0,
            level2_imports: 0,
            level2_rejects: 0,
        }
    }

    fn key(&self, v: f64) -> f64 {
        self.dir * v
    }

    fn elapsed(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// Seconds left in the global budget; `None` = no limit. `Some(<=0)` = expired.
    fn remaining(&self) -> Option<f64> {
        self.opts.time_limit.map(|t| t - self.elapsed())
    }

    fn run(mut self) -> MipSolution {
        // A model with no integer columns IS its relaxation — solve once, report as-is.
        if !self.lp.has_integer_vars() {
            return self.solve_as_pure_lp();
        }

        // Root: a cold solve seeds the first basis (2026-07-10-bnb-core-build (Branch-and-bound search (successor of a retired planning page; see this manifest's dead-reference list).)).
        let root = self.solve_lp(None);
        self.nodes += 1;
        self.lp_iters += root.iters;
        self.lp_dse_recomputes += root.dse_recomputes;
        self.lp_dse_batched_recomputes += root.dse_batched_recomputes;
        let stop = match root.status {
            Status::Optimal => {
                assert_eq!(
                    root.var_status.len(),
                    self.lp.num_cols() + self.lp.num_rows(),
                    "root solve returned no complete basis statement — cannot warm-start children"
                );
                match self.process_solved(None, 0, &root) {
                    Some(stop) => stop,
                    None => {
                        if R::ACTIVE {
                            let e = self.event();
                            self.rep.on_root(&e);
                        }
                        if let Some(pump) = &self.pump {
                            pump.root(self.event());
                        }
                        // /: with a fractional root and NO incumbent the cutoff is
                        // +inf and nothing can prune — the root heuristics fire here, before the
                        // tree walk, each behind its own flag: the feasibility pump first (the
                        // measured converter on binkar-class instances), then one bounded
                        // rounding dive if there is STILL no incumbent. Every candidate goes
                        // through the same original-model verification and only tightens the
                        // cutoff.
                        self.maybe_pump_root(&root.x);
                        if self.opts.dive && self.incumbent.is_none() {
                            self.try_dive(&[], &root.var_status, &root.x);
                        }
                        self.run_plugin_heuristics(&root.x);
                        self.pull_level2();
                        self.main_loop()
                    }
                }
            }
            Status::Infeasible => return self.finish(MipStatus::Infeasible, f64::INFINITY),
            Status::Unbounded => return self.resolve_unbounded_root(),
            Status::IterationLimit => Stop::from_inconclusive(self.remaining()),
        };
        let dual_key = self.global_dual_key();
        match stop {
            Stop::Proven => {
                // Frontier exhausted: the incumbent is THE optimum (or none exists).
                match self.incumbent.is_some() {
                    true => self.finish(MipStatus::Optimal, f64::NAN), // dual = objective below
                    false => self.finish(MipStatus::Infeasible, f64::INFINITY),
                }
            }
            Stop::Time => self.finish(MipStatus::TimeLimit, dual_key),
            Stop::Nodes => self.finish(MipStatus::NodeLimit, dual_key),
            Stop::Gap => self.finish(MipStatus::GapLimit, dual_key),
            Stop::Unknown => self.finish(MipStatus::Unknown, dual_key),
            Stop::Stopped => self.finish(MipStatus::Stopped, dual_key),
        }
    }

    /// Take the level-2 boundary's best incumbent if it beats this search's: verify it on the
    /// original model first, and count it as imported or rejected. Not re-published.
    fn pull_level2(&mut self) {
        let Some(l2) = &self.opts.level2 else {
            return;
        };
        let Some(shared) = l2.best() else {
            return;
        };
        if shared.x.len() != self.lp.num_cols()
            || self.key(shared.objective) >= self.incumbent_key()
        {
            return;
        }
        match incumbent::verify(self.lp, &shared.x, self.opts.int_tol, self.opts.feas_tol) {
            Some(inc) => {
                self.level2_imports += 1;
                self.install_incumbent(inc, false);
            }
            None => self.level2_rejects += 1,
        }
    }

    /// The plugin heuristics of [`MipOptions::heuristics`], once, while no incumbent exists. Each
    /// proposal is verified on the original model before it is offered, as a leaf's is.
    fn run_plugin_heuristics(&mut self, root_x: &[f64]) {
        for h in &self.opts.heuristics {
            if self.incumbent.is_some() {
                return;
            }
            let Some(x) = h.run(self.lp, root_x, self.remaining()) else {
                continue;
            };
            match incumbent::verify(self.lp, &x, self.opts.int_tol, self.opts.feas_tol) {
                Some(inc) => {
                    self.offer_incumbent(inc);
                    self.heur_incumbents += 1;
                }
                None => eprintln!(
                    "einheit-mip: heuristic `{}` proposed a point that failed original-model \
                     verification; ignored",
                    h.name()
                ),
            }
        }
    }

    /// Root feasibility pump: fires only when enabled AND no incumbent exists yet. The
    /// pump proposes; [`incumbent::verify`] (inside [`fp`]) disposes — and the driver installs
    /// through the same better-than-cached comparison as a node incumbent.
    fn maybe_pump_root(&mut self, root_x: &[f64]) {
        if !self.opts.heur_fp || self.incumbent.is_some() {
            return;
        }
        let (start, time_limit) = (self.start, self.opts.time_limit);
        let remaining = move || time_limit.map(|t| t - start.elapsed().as_secs_f64());
        if let Some(inc) = fp::feasibility_pump(
            self.lp,
            root_x,
            self.opts.int_tol,
            self.opts.feas_tol,
            remaining,
            &mut self.fp_stats,
        ) {
            // No incumbent existed (guard above), so the offer always installs.
            self.offer_incumbent(inc);
            self.heur_incumbents += 1;
        }
    }

    /// The node loop: plunge target first, best-bound backtrack, prune-at-pop, budget checks.
    fn main_loop(&mut self) -> Stop {
        loop {
            if self.pump.as_ref().is_some_and(EventPump::stop_requested) {
                return Stop::Stopped;
            }
            if self.remaining().is_some_and(|r| r <= 0.0) {
                return Stop::Time;
            }
            if self.opts.node_limit.is_some_and(|cap| self.nodes >= cap) {
                return Stop::Nodes;
            }
            // Gap limit: a global stop beside the budgets, exactly the field's semantics
            // (SCIP `limits/gap` et al.). Checked at the loop top so it fires as soon as an
            // improved incumbent or a drained frontier brings the proof within `mip_gap`.
            if self.opts.mip_gap > 0.0 && self.global_gap().is_some_and(|g| g <= self.opts.mip_gap)
            {
                return Stop::Gap;
            }
            let Some(id) = self.plunge.take().or_else(|| self.tree.pop_best()) else {
                return Stop::Proven; // frontier empty — proof closed
            };
            // Prune-at-pop: the cutoff may have tightened since this node was stored.
            if self.tree.node(id).bound_key >= self.cutoff_key {
                continue;
            }

            let trail = self.tree.trail(id);
            let warm = WarmStart {
                basis: &self.tree.node(id).basis,
                bound_changes: &trail,
            };
            let sol = {
                let mut o = self.lp_opts.clone();
                // Clamp at 0: `remaining()` can go (slightly) negative between the loop's budget
                // check and here, and einheit-lp converts the limit to a `Duration` (negative
                // panics). A 0 s budget makes the node LP exit immediately as IterationLimit,
                // which `Stop::from_inconclusive` reads as the timeout it is.
                o.time_limit = self.remaining().map(|r| r.max(0.0));
                reoptimize(self.lp, &warm, &o)
            };
            self.nodes += 1;
            self.lp_iters += sol.iters;
            self.lp_dse_recomputes += sol.dse_recomputes;
            self.lp_dse_batched_recomputes += sol.dse_batched_recomputes;
            // Output tick: rate-limit FIRST (a cheap time compare), only then assemble
            // the event snapshot. Statically dead under `Silent`.
            if R::ACTIVE && self.rep.progress_due(self.elapsed()) {
                let e = self.event();
                self.rep.on_progress(&e);
            }
            if self.opts.level2.is_some() && self.nodes.is_multiple_of(SNAPSHOT_CHECK_NODES) {
                self.pull_level2();
            }
            if self.pump.is_some() && self.nodes.is_multiple_of(SNAPSHOT_CHECK_NODES) {
                let now = self.elapsed();
                if now - self.last_snapshot >= SNAPSHOT_SECS {
                    self.last_snapshot = now;
                    let e = self.event();
                    if let Some(pump) = &self.pump {
                        pump.nodes(e);
                    }
                }
            }

            match sol.status {
                Status::Optimal => {
                    let (depth, ncol, nstep, nbound) = {
                        let n = self.tree.node(id);
                        (n.depth, n.col, n.step, n.bound_key)
                    };
                    // Pseudocost learning signal: credit the realized LP-bound rise of
                    // this branch to its column/side. A no-op (inlined away) for stateless
                    // branchers like the most-fractional carry.
                    self.brancher.observe(
                        ncol as usize,
                        if nstep.up {
                            BranchDir::Up
                        } else {
                            BranchDir::Down
                        },
                        f64::from(nstep.frac_dist),
                        (self.key(sol.objective) - nbound).max(0.0),
                    );
                    if let Some(stop) = self.process_solved(Some(id), depth, &sol) {
                        return stop;
                    }
                    // Periodic dive retry (opt-in): only while NO incumbent exists — the
                    // zero-pruning pathology this heuristic targets. The node's trail + basis are
                    // already in hand; the dive is a probe, its fixings never enter the tree.
                    if self.opts.dive
                        && self.incumbent.is_none()
                        && self.nodes.is_multiple_of(DIVE_RETRY_NODES)
                    {
                        self.try_dive(&trail, &sol.var_status, &sol.x);
                    }
                }
                // Node LP infeasible: prune. (The Farkas ray is conflict-analysis fuel — a later
                // ingredient, deliberately unused in v1.)
                Status::Infeasible => {}
                Status::Unbounded => {
                    // Tightening bounds cannot unbound a bounded root relaxation; reaching this
                    // means something is deeply wrong — stop without a claim rather than guess.
                    eprintln!(
                        "einheit-mip: node LP reported Unbounded under a bounded root — stopping"
                    );
                    return Stop::Unknown;
                }
                Status::IterationLimit => return Stop::from_inconclusive(self.remaining()),
            }
        }
    }

    /// Dispatch one OPTIMAL node LP: prune on bound, else incumbent-or-branch.
    /// `Some(stop)` bubbles a budget stop discovered here; `None` = keep looping.
    fn process_solved(&mut self, id: Option<NodeId>, depth: u32, sol: &Solution) -> Option<Stop> {
        let bound_key = self.key(sol.objective);
        if bound_key >= self.cutoff_key {
            return None; // the node's own (tighter) bound is hopeless — prune, don't branch
        }

        let Some((col, val)) = self.brancher.select(self.lp, &sol.x, self.opts.int_tol) else {
            // Integral point. Verify against the ORIGINAL model before it may cut anything.
            match incumbent::verify(self.lp, &sol.x, self.opts.int_tol, self.opts.feas_tol) {
                Some(inc) => self.offer_incumbent(inc),
                None => {
                    self.failed_verifications += 1;
                    eprintln!(
                        "einheit-mip: node LP claimed an integral point that FAILED \
                         original-model verification (correctness alarm)"
                    );
                }
            }
            return None;
        };

        // Branch col at val: children take the floor/ceil halves of its effective node domain.
        let (eff_lo, eff_hi) = match id {
            Some(id) => {
                self.tree
                    .effective_bounds(id, col, self.lp.col_lower[col], self.lp.col_upper[col])
            }
            None => (self.lp.col_lower[col], self.lp.col_upper[col]),
        };
        let (fl, ce) = (val.floor(), val.ceil());
        debug_assert!(ce > fl, "brancher returned a non-fractional value");
        let col32 = u32::try_from(col).expect("column index outgrew u32");

        // An empty half is simply not created (its integer domain is empty — nothing to lose).
        let down_ok = fl >= eff_lo;
        let up_ok = ce <= eff_hi;
        // Plunge toward the rounding side of the fractional value (warm-start locality).
        let down_first = val - fl < 0.5;

        // The branch signals for pseudocost learning: rounding distance each side moves.
        let down_step = BranchStep {
            up: false,
            frac_dist: (val - fl) as f32,
        };
        let up_step = BranchStep {
            up: true,
            frac_dist: (ce - val) as f32,
        };
        let mut mk = |lo: f64, hi: f64, step: BranchStep, plunged: bool| {
            let basis: Box<[BasisStatus]> = sol.var_status.clone().into_boxed_slice();
            if plunged {
                let nid = self
                    .tree
                    .store(id, col32, lo, hi, step, bound_key, depth + 1, basis);
                self.plunge = Some(nid);
            } else {
                self.tree
                    .push(id, col32, lo, hi, step, bound_key, depth + 1, basis);
            }
        };
        match (down_ok, up_ok) {
            (true, true) => {
                // Sibling first so the plunge target is stored (and dived into) second… order is
                // irrelevant to correctness; ids stay allocation-ordered for determinism.
                mk(eff_lo, fl, down_step, down_first);
                mk(ce, eff_hi, up_step, !down_first);
            }
            (true, false) => mk(eff_lo, fl, down_step, true),
            (false, true) => mk(ce, eff_hi, up_step, true),
            // Both halves empty: no integer value exists in the domain — integer-infeasible node.
            (false, false) => {}
        }
        None
    }

    /// Install a VERIFIED candidate if it beats the cached incumbent (key space); tightens the
    /// prune cutoff with it. The single incumbent gate — leaves and dives both land here, so a
    /// heuristic can never install anything a leaf couldn't.
    fn offer_incumbent(&mut self, inc: Incumbent) {
        self.install_incumbent(inc, true);
    }

    /// [`offer_incumbent`](Self::offer_incumbent), publishing the point on the level-2 boundary
    /// when `publish` (a point found here; a point taken from level 2 is not sent back).
    fn install_incumbent(&mut self, inc: Incumbent, publish: bool) {
        if self.key(inc.objective) < self.incumbent_key() {
            if publish && let Some(l2) = &self.opts.level2 {
                l2.publish(&crate::level2::SharedIncumbent {
                    objective: inc.objective,
                    x: inc.x.clone(),
                });
            }
            self.cutoff_key = self.rule.cutoff(self.key(inc.objective));
            self.incumbent = Some(inc);
            if R::ACTIVE {
                let e = self.event();
                self.rep.on_incumbent(&e);
            }
            if let Some(pump) = &self.pump {
                pump.incumbent(self.event());
            }
        }
    }

    /// Snapshot the search for the reporter (model sense; only built when a hook will consume
    /// it — every call site is `R::ACTIVE`-gated).
    fn event(&self) -> SearchEvent {
        let dual_key = self.global_dual_key();
        SearchEvent {
            nodes: self.nodes,
            frontier: self.tree.open_len(),
            incumbent: self.incumbent.as_ref().map(|i| i.objective),
            dual_bound: dual_key.is_finite().then_some(self.dir * dual_key),
            gap: self.global_gap(),
            lp_iters: self.lp_iters,
            elapsed: self.elapsed(),
        }
    }

    /// Run one bounded rounding dive from a solved fractional point and account its work.
    fn try_dive(&mut self, base_trail: &[(usize, f64, f64)], basis: &[BasisStatus], x: &[f64]) {
        let out = dive::rounding_dive(
            self.lp,
            &self.lp_opts,
            base_trail,
            basis,
            x,
            self.opts.int_tol,
            self.opts.feas_tol,
            self.remaining(),
        );
        self.dive_solves += out.lp_solves;
        self.lp_iters += out.lp_iters;
        self.lp_dse_recomputes += out.dse_recomputes;
        self.lp_dse_batched_recomputes += out.dse_batched_recomputes;
        if let Some(inc) = out.incumbent {
            self.offer_incumbent(inc);
        }
    }

    fn incumbent_key(&self) -> f64 {
        self.incumbent
            .as_ref()
            .map_or(f64::INFINITY, |i| self.key(i.objective))
    }

    /// The current global relative gap `(incumbent − best open bound) / max(1, |incumbent|)`, in
    /// key space. `None` when it cannot stop the search: no incumbent, an empty frontier (the
    /// next pop closes the exact proof — report `Optimal`, not an under-claimed `GapLimit`), or
    /// a bound already at/above the incumbent (ditto: pruning drains those nodes to `Proven`).
    fn global_gap(&self) -> Option<f64> {
        let inc_key = self.key(self.incumbent.as_ref()?.objective);
        let mut bound = self.tree.best_open_bound().unwrap_or(f64::INFINITY);
        if let Some(p) = self.plunge {
            bound = bound.min(self.tree.node(p).bound_key);
        }
        let raw = inc_key - bound;
        (bound.is_finite() && raw > 0.0).then(|| raw / inc_key.abs().max(1.0))
    }

    /// The global dual bound in key space at a premature stop: the weakest open promise.
    fn global_dual_key(&self) -> f64 {
        let mut k = self.tree.best_open_bound().unwrap_or(f64::INFINITY);
        if let Some(p) = self.plunge {
            k = k.min(self.tree.node(p).bound_key);
        }
        k.min(self.incumbent_key())
    }

    /// Root LP unbounded. That alone proves the MIP is **unbounded OR integer-infeasible** —
    /// never which one: the LP ray need not pass through integer points (max x s.t.
    /// 2x − 2y = 1, x,y ≥ 0 integer — the relaxation runs to ∞ along x = y + ½, yet no integer
    /// point satisfies the row, so the MIP is infeasible). Claiming `Unbounded` outright would
    /// be a wrong status on that class (soul: honest and exact).
    ///
    /// Disambiguate with a **zero-objective feasibility probe** under the caller's remaining
    /// budgets: for rational data, a feasible integer point + an unbounded relaxation proves the
    /// MIP unbounded (the rational recession ray scales to an integer ray), and a closed empty
    /// probe proves it infeasible. A budget-stopped probe passes its honest not-proven status
    /// through — never a guessed claim. (With no budgets set the probe, like the main search,
    /// runs to its proof; the ray-without-integer-points class can branch unboundedly there —
    /// the benchmark reality always carries a `time_limit`.)
    fn resolve_unbounded_root(mut self) -> MipSolution {
        let mut feas = self.lp.clone();
        feas.obj.iter_mut().for_each(|c| *c = 0.0);
        feas.obj_offset = 0.0;
        let probe_opts = MipOptions {
            time_limit: self.remaining().map(|r| r.max(0.0)),
            node_limit: self
                .opts
                .node_limit
                .map(|cap| cap.saturating_sub(self.nodes)),
            // The probe solves a zero-objective model: its incumbents are not comparable with the
            // other searches' on the boundary, so it stays off level 2.
            level2: None,
            ..self.opts.clone()
        };
        let probe = solve_mip(&feas, &probe_opts);
        self.nodes += probe.nodes;
        self.lp_iters += probe.lp_iters;
        self.lp_dse_recomputes += probe.lp_dse_recomputes;
        self.lp_dse_batched_recomputes += probe.lp_dse_batched_recomputes;
        let status = match probe.status {
            // An integer-feasible point exists and the relaxation is unbounded ⇒ proven unbounded.
            // A gap-limit stop carries a verified incumbent too — feasibility is all we need here.
            MipStatus::Optimal | MipStatus::GapLimit => MipStatus::Unbounded,
            // No integer point anywhere ⇒ the MIP is infeasible; the unbounded ray is irrelevant.
            MipStatus::Infeasible => MipStatus::Infeasible,
            // Budget stops pass through honestly — unbounded-or-infeasible stays UNPROVEN.
            MipStatus::TimeLimit => MipStatus::TimeLimit,
            MipStatus::NodeLimit => MipStatus::NodeLimit,
            // A zero objective cannot be unbounded; treat any residual oddity as inconclusive.
            MipStatus::Unbounded | MipStatus::Unknown => MipStatus::Unknown,
            // A controller stopped the probe (it runs with the caller's callbacks): pass it on.
            MipStatus::Stopped => MipStatus::Stopped,
        };
        let dual_key = match status {
            MipStatus::Infeasible => f64::INFINITY,
            _ => f64::NEG_INFINITY, // unbounded / unresolved: the relaxation's vacuous bound
        };
        let mut sol = self.finish(status, dual_key);
        if status == MipStatus::Stopped {
            sol.stopped_by = probe.stopped_by;
        }
        sol
    }

    /// One node, no integers: the model IS its LP relaxation.
    fn solve_as_pure_lp(mut self) -> MipSolution {
        let pump = self.pump.take();
        let sol = self.solve_lp(None);
        self.nodes = 1;
        self.lp_iters = sol.iters;
        self.lp_dse_recomputes = sol.dse_recomputes;
        self.lp_dse_batched_recomputes = sol.dse_batched_recomputes;
        let (status, obj, x) = match sol.status {
            Status::Optimal => (MipStatus::Optimal, sol.objective, sol.x),
            Status::Infeasible => (MipStatus::Infeasible, f64::NAN, Vec::new()),
            Status::Unbounded => (MipStatus::Unbounded, f64::NAN, Vec::new()),
            Status::IterationLimit => match Stop::from_inconclusive(self.remaining()) {
                Stop::Time => (MipStatus::TimeLimit, f64::NAN, Vec::new()),
                _ => (MipStatus::Unknown, f64::NAN, Vec::new()),
            },
        };
        MipSolution {
            status,
            objective: obj,
            x,
            dual_bound: obj,
            gap: if status == MipStatus::Optimal {
                0.0
            } else {
                f64::INFINITY
            },
            nodes: self.nodes,
            lp_iters: self.lp_iters,
            lp_dse_recomputes: self.lp_dse_recomputes,
            lp_dse_batched_recomputes: self.lp_dse_batched_recomputes,
            heur_incumbents: self.heur_incumbents,
            fp_pumps: self.fp_stats.pumps,
            dive_solves: self.dive_solves,
            wall_secs: self.elapsed(),
            stopped_by: None,
            level2_imports: self.level2_imports,
            level2_rejects: self.level2_rejects,
        }
        .reported(pump, self.tree.open_len())
    }

    /// A cold LP solve (root / pure-LP path) under the remaining global budget.
    fn solve_lp(&self, _from: Option<()>) -> Solution {
        let mut o = self.lp_opts.clone();
        // Clamp at 0 — see the node loop: a negative budget must reach einheit-lp as "no time",
        // never as a negative `Duration`.
        o.time_limit = self.remaining().map(|r| r.max(0.0)).or(o.time_limit);
        solve(self.lp, &o)
    }

    /// Assemble the result. `dual_key` is the proven global bound in key space; `NaN` on
    /// [`MipStatus::Optimal`] (the proof closed — the incumbent IS the bound).
    fn finish(mut self, status: MipStatus, dual_key: f64) -> MipSolution {
        let pump = self.pump.take();
        if self.failed_verifications > 0 {
            eprintln!(
                "einheit-mip: {} incumbent candidate(s) failed re-verification",
                self.failed_verifications
            );
        }
        let (objective, x) = match &self.incumbent {
            Some(i) => (i.objective, i.x.clone()),
            None => (f64::NAN, Vec::new()),
        };
        let (dual_bound, gap) = match status {
            MipStatus::Optimal => (objective, 0.0),
            _ => {
                let db = self.dir * dual_key; // back to model sense
                let gap = if objective.is_nan() || !db.is_finite() {
                    f64::INFINITY
                } else {
                    (objective - db).abs() / objective.abs().max(1.0)
                };
                (db, gap)
            }
        };
        MipSolution {
            status,
            objective,
            x,
            dual_bound,
            gap,
            nodes: self.nodes,
            lp_iters: self.lp_iters,
            lp_dse_recomputes: self.lp_dse_recomputes,
            lp_dse_batched_recomputes: self.lp_dse_batched_recomputes,
            heur_incumbents: self.heur_incumbents,
            fp_pumps: self.fp_stats.pumps,
            dive_solves: self.dive_solves,
            wall_secs: self.elapsed(),
            stopped_by: None,
            level2_imports: self.level2_imports,
            level2_rejects: self.level2_rejects,
        }
        .reported(pump, self.tree.open_len())
    }
}

impl MipSolution {
    /// Hand the final snapshot to the callbacks, wait for them, and name the controller on a
    /// stopped search.
    fn reported(mut self, pump: Option<EventPump>, frontier: usize) -> Self {
        if let Some(pump) = pump {
            let finite = |v: f64| v.is_finite().then_some(v);
            let stopped_by = pump.finish(SearchEvent {
                nodes: self.nodes,
                frontier,
                incumbent: finite(self.objective),
                dual_bound: finite(self.dual_bound),
                gap: finite(self.gap),
                lp_iters: self.lp_iters,
                elapsed: self.wall_secs,
            });
            if self.status == MipStatus::Stopped {
                self.stopped_by = stopped_by;
            }
        }
        self
    }
}

impl Stop {
    /// Classify an inconclusive node LP (`Status::IterationLimit`): the wall budget expiring is a
    /// timeout; a genuine iteration-cap exit is `Unknown` (no trustworthy bound — stop honestly).
    fn from_inconclusive(remaining: Option<f64>) -> Stop {
        match remaining {
            Some(r) if r <= 0.0 => Stop::Time,
            _ => Stop::Unknown,
        }
    }
}
