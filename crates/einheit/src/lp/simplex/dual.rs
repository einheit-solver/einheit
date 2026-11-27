//! The **dual simplex driver** carved out of the `Solver` loop: phase-1
//! (cost-shift / bound-flip to dual feasibility), the phase-2 spine, CHUZR (choose-leaving +
//! the DSE-validated re-choose), the dual ratio test (smallest-ratio, the large-alpha
//! band, and the BFRT long step), and the bound-flip primitives. Additional
//! `impl Solver` methods, moved verbatim; the loop in [`super`] calls them unchanged.

use super::*;
use crate::lp::unchecked::IndexUnchecked;

/// A maintained-sweep argmax: the winning `(row, score)`, or `None` when no row scored.
type ScanBest = Option<(usize, f64)>;

/// **The merit-cutoff CHUZR list's thresholds** ([`Options::row_choice_cutoff_list`]) — published
/// values, carried as constants until fitted. The list goes sparse only when at least
/// `max(CHUZR_LIST_MIN_INFEAS, m/100)` rows are infeasible — below that the exact infeasible set is
/// short enough to scan whole — and then keeps the top `max(CHUZR_LIST_MIN_KEEP, infeasible/1000)`
/// rows by merit. A list longer than `CHUZR_LIST_DENSE_FRACTION · m` is not worth maintaining: the
/// sweep runs until the next rebuild.
// **The merit-cutoff CHUZR list's thresholds** ([`Options::row_choice_cutoff_list`]) — the same values
// as HiGHS's leaving-row list, carried as constants until a forge fit says otherwise (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate)).
// The list goes sparse only when at least `max(CHUZR_LIST_MIN_INFEAS, m/100)` rows are
// infeasible — below that the exact infeasible set is short enough to scan whole — and then keeps
// the top `max(CHUZR_LIST_MIN_KEEP, infeasible/1000)` rows by merit. A list longer than
// `CHUZR_LIST_DENSE_FRACTION · m` is not worth maintaining: the sweep runs until the next rebuild.
const CHUZR_LIST_MIN_INFEAS: usize = 500;
const CHUZR_LIST_MIN_KEEP: usize = 500;
const CHUZR_LIST_DENSE_FRACTION: f64 = 0.2;
/// The list is maintained only while the entering columns are sparse — the field's `0.05` on the
/// running density of the column's support. Dense columns touch most rows on every pivot, so
/// the `O(touched)` maintenance becomes an `O(m)` pass with a queue on top of the sweep's cost;
/// the sweep runs instead until a rebuild finds the columns sparse again.
const CHUZR_LIST_MAX_COL_DENSITY: f64 = 0.05;
/// Per-row marks for the list: a member, and a row touched since the last choice.
pub(super) const CHUZR_IN_LIST: u8 = 1;
pub(super) const CHUZR_DIRTY: u8 = 2;

/// A basic row's **signed bound gap** in the CHUZR sweep's exact expressions: `lo − x` when the
/// row is below its lower bound past `feas` (the sweep's priority), else `hi − x` when above its
/// upper bound past `feas`, else `0.0`. The one expression every writer of the violation cache
/// uses, so the cache and the gather sweep cannot drift: `x − hi > feas ⇔ hi − x < −feas`
/// bitwise (IEEE negation is exact), which is what lets the second test read select-shaped.
#[inline(always)]
pub(super) fn chuzr_gap(x: f64, lo: f64, hi: f64, feas: f64) -> f64 {
    let below = lo - x;
    let above = hi - x;
    let d = if above < -feas { above } else { 0.0 };
    if below > feas { below } else { d }
}

/// LANE-1 probe: degenerate dual-step counter (zero cost when the feature is off — the
/// counter, its increments, and the prints all compile out).
#[cfg(feature = "phase1-probe")]
static PROBE_DEGEN_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// **pace check** (`Options::phase1_pace_check`) — the post-handoff loop samples its basic-value
/// primal-infeasibility count every `PACE_CHECK_PERIOD` committed pivots (an O(m) scan, ~1% of a
/// pivot's own work amortized). The first `PACE_CHECK_WARMUP` post-handoff pivots are never judged:
/// the bound restore makes the count RISE before the loop can drive it down, so a rate read across
/// the injection would misfire on healthy solves. From `WARMUP + WINDOW` on, the trailing
/// `PACE_CHECK_WINDOW`-pivot removal rate projects the pivots still needed; see the check in
/// [`Solver::dual_phase2`]'s commit epilogue. Grinding and healthy loops differ in removal rate by
/// about an order of magnitude, so the projection separates them with margin.
// **pace check** (`Options::phase1_pace_check`) — the post-handoff loop samples its
// basic-value primal-infeasibility count every `PACE_CHECK_PERIOD` committed pivots (an O(m) scan,
// ~1% of a pivot's own work amortized). The first `PACE_CHECK_WARMUP` post-handoff pivots are never
// judged: the bound restore makes the count RISE before the loop can drive it down (greenbea
// 5 → 699 over its first ~260 post-handoff pivots), so a rate read across the injection would
// misfire on healthy cells. From `WARMUP + WINDOW` on, the trailing `PACE_CHECK_WINDOW`-pivot
// removal rate projects the pivots still needed; see the check in [`Solver::dual_phase2`]'s commit
// epilogue. Traced: atrato removes ~0.07 infeasibilities/pivot where traininstance6 does
// 0.7 and 80bau3b 0.24 — an order of magnitude, so the projection separates them with margin.
const PACE_CHECK_PERIOD: u64 = 100;
const PACE_CHECK_WARMUP: u64 = 1000;
const PACE_CHECK_WINDOW: u64 = 1000;
/// Consecutive judged samples that must ALL read "cannot finish" before the trip fires. A single
/// sample is not enough: the census sawtooths (transient mid-loop infeasibility rises appear in
/// every healthy trace, and read as `rate ≤ 0` for one window), so a single bad sample would trip
/// converging loops. A genuine grinder's deficit persists; a transient rise heals within a sample
/// or two.
// Consecutive judged samples that must ALL read "cannot finish" before the trip fires. A single
// sample is not enough: the census sawtooths (transient mid-loop infeasibility rises appear in
// every healthy trace, and read as `rate ≤ 0` for one window), and the forge validation measured
// exactly that — 4/24 tuning and 4/16 held-out cells with 3.5–5.5k-pivot *converging* loops
// tripped on a single bad sample. A genuine grinder's deficit persists (atrato's projection reads
// ≥ 2× the remaining budget from pivot 2000 to the cap); a transient rise heals within a sample
// or two.
const PACE_CHECK_STREAK: u32 = 3;
/// **dual-side strip** ([`Solver::dual_strip_shift_rounds`]) — how many strip → repair →
/// re-solve rounds the cost-shift path may take before conceding the residual to the primal
/// cleanup. Each round re-enters the dual from the basis the previous round left (warm — the
/// re-solves are short), and the residual shrinks fast in practice (the one-shot strip ground
/// mcsched 296 988 primal pivots to the cap; the rounds converge it). A residual that persists
/// past the budget is exactly the pre-case and takes the pre-path.
const MAX_STRIP_ROUNDS: u32 = 6;
/// **peak-armed window** (`Options::phase1_pace_peak_arming`, default off): instead of the fixed
/// `PACE_CHECK_WARMUP`, the judged region opens once the census peak has not risen for
/// `PACE_CHECK_WINDOW_PEAK` pivots — the bound-restore injection's END is an observable event, so
/// the probing cost before a trip shrinks to what the model actually needs. A mid-loop rise moves
/// the peak forward and judgment self-postpones. The shorter window sharpens the trip at the cost
/// of a noisier trailing rate; the streak is unchanged.
// **peak-armed window** (`Options::phase1_pace_peak_arming`, default off): instead of the
// fixed `PACE_CHECK_WARMUP`, the judged region opens once the census peak has not risen for
// `PACE_CHECK_WINDOW_PEAK` pivots — the bound-restore injection's END is an observable event, so
// the probing tax before a trip shrinks to what the cell actually needs. Traced: the new
// trip cells peak immediately (neos-662469 at pivot 63, loue at 0, mcsched at 2; atrato's ~800 is
// the outlier), while v1's fixed warmup made them pay 2200-3300 probing pivots. A mid-loop rise
// moves the peak forward and judgment self-postpones — the forge mcf class's rising phases gate
// themselves. The shorter window sharpens the trip at the cost of a noisier trailing rate; the
// streak is unchanged.
const PACE_CHECK_WINDOW_PEAK: u64 = 500;

// LANE-1 probe: boxed re-seat census (boxed, upper, sum|x|, max|x|, thin-margin-upper).
#[cfg(feature = "phase1-probe")]
thread_local! {
    static PROBE_RESEAT: std::cell::RefCell<(usize, usize, f64, f64, usize)> =
        const { std::cell::RefCell::new((0, 0, 0.0, 0.0, 0)) };
}

impl<'a> Solver<'a> {
    /// Dual **phase 1**: make the current (cold-root) basis **dual-feasible** before the
    /// [`dual_phase2`](Self::dual_phase2) loop runs, by the **cost-shifting** approach
    /// (as HiGHS and Koberstein do — never big-M). Two cheap structural devices, no separate
    /// driver:
    ///
    /// 1. **Bound flips (free).** A nonbasic variable whose reduced cost is wrong-signed *and* has a
    ///    finite opposite bound is simply moved to that bound — the side where its reduced-cost sign is
    ///    valid. No pivot, no basis change; it just fixes dual feasibility for that column outright.
    /// 2. **Cost shift (the remainder).** A nonbasic variable still wrong-signed after (1) — i.e. it has
    ///    no finite opposite bound to flip to — gets its cost **temporarily shifted** by exactly its
    ///    reduced cost, so `d̄_j` becomes 0 (boundary-valid). After shifting every such offender the
    ///    basis is dual-feasible for the **shifted** costs, so [`dual_phase2`](Self::dual_phase2) can run.
    ///
    /// The shift is removed by the caller after phase 2 reaches the shifted optimum (a **primal-feasible**
    /// basis), which a short primal [`phase2`](Self::phase2) then re-optimizes under the true costs — the
    /// clean handoff (a primal-feasible basis is exactly the primal's start; only a few cleanup pivots).
    /// Returns the shift vector `c_shift` (length `ntot`, the amount added to each cost — zero except on
    /// shifted columns) so the caller can subtract it back out. A variable with a wrong-signed cost and
    /// **both** bounds infinite (a free variable that cannot be made dual-feasible) signals the original
    /// LP is **dual-infeasible** — caught downstream as the dual-unbounded / primal-unbounded case.
    ///
    /// At the all-logical start `y = 0`, so `d̄_j = c_j` for every nonbasic `j` — phase 1 reads costs
    /// directly. (After future warm starts the parent basis is already dual-feasible and phase 1 is a
    /// no-op, the B&B hot path.)
    /// **Cold-start dual-infeasibility census.** At the all-logical basis `y = 0` and `d̄_j = c_j`,
    /// so a wrong-signed nonbasic structural is one whose cost has the wrong sign for the bound it
    /// sits at (the seat `init_nonbasic_at_bounds` gave it). Split by what makes it dual-feasible:
    /// **flippable** — a finite opposite bound (a bound flip fixes it for free, both phase 1s do
    /// exactly that) — or **shiftable** — one-sided / free, reachable only by a cost shift
    /// (cost-shift phase 1) or an artificial bound (bound-flip phase 1). Both phase 1s see the
    /// same census; they differ only in what they do with the shiftable part, which is why its
    /// share is the route feature. One O(ntot) pass, once per solve, before phase 1.
    pub(super) fn phase1_coldstart_census(&mut self) {
        let opt = self.core.opts.optimality_tol;
        let (mut flippable, mut shiftable) = (0u64, 0u64);
        for k in 0..self.core.n {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let d = self.core.cost[k];
            match at {
                NonbasicAt::Lower if d < -opt => {
                    if self.core.hi[k].is_finite() {
                        flippable += 1;
                    } else {
                        shiftable += 1;
                    }
                }
                NonbasicAt::Upper if d > opt => {
                    if self.core.lo[k].is_finite() {
                        flippable += 1;
                    } else {
                        shiftable += 1;
                    }
                }
                NonbasicAt::Zero if d.abs() > opt => shiftable += 1,
                _ => {}
            }
        }
        self.dual.phase1_coldstart_flippable = flippable;
        self.dual.phase1_coldstart_shiftable = shiftable;
    }

    /// **`Options::phase1_auto_shift_share`** — route this solve to the cost-shift phase 1 iff the
    /// census's shiftable share `shiftable / (flippable + shiftable)` is at most the bar (an empty
    /// census routes too: nothing to shift, the cost-shift path is the plain dual). `None` (the
    /// default) never routes.
    // **`Options::phase1_auto_shift_share`** — route this solve to the cost-shift phase 1 iff the
    // census's shiftable share `shiftable / (flippable + shiftable)` is at most the bar (an empty
    // census routes too: nothing to shift, the cost-shift path is the plain dual). `None` = the
    // carry, never routes.
    pub(super) fn phase1_route_costshift(&self) -> bool {
        let Some(bar) = self.core.opts.phase1_auto_shift_share else {
            return false;
        };
        let f = self.dual.phase1_coldstart_flippable;
        let s = self.dual.phase1_coldstart_shiftable;
        if f + s == 0 {
            return true;
        }
        #[allow(clippy::cast_precision_loss)]
        let share = s as f64 / (f + s) as f64;
        share <= bar
    }

    pub(super) fn dual_phase1(&mut self) -> Vec<f64> {
        let opt = self.core.opts.optimality_tol;
        let y = self.core.btran(&self.core.cost.clone());
        let mut shift = vec![0.0; self.core.ntot];
        // the pass's work: the basic costs gathered, every column priced against `y`.
        self.core
            .charge(self.core.m + self.core.ntot + self.core.col_csc.idx.len());

        // Indexes several parallel per-variable arrays (`status`, `cost`, `x`, `lo`/`hi`) plus
        // `shift` by `k` — the loop is over variables, not over one collection.
        #[allow(clippy::needless_range_loop)]
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let d = self.reduced_cost(k, &self.core.cost, &y);
            match at {
                // At lower bound, dual feasibility wants `d̄ ≥ 0`. A negative reduced cost is wrong.
                NonbasicAt::Lower if d < -opt => {
                    if self.core.hi[k].is_finite() {
                        // Flip to the upper bound, where `d̄ ≤ 0` is the valid sign — free fix.
                        self.core.status[k] = VarStatus::Nonbasic(NonbasicAt::Upper);
                        self.core.x[k] = self.core.hi[k];
                    } else {
                        // No finite upper to flip to: shift the cost so `d̄_k` becomes 0.
                        shift[k] = -d;
                        self.core.cost[k] -= d;
                    }
                }
                // At upper bound, dual feasibility wants `d̄ ≤ 0`. A positive reduced cost is wrong.
                NonbasicAt::Upper if d > opt => {
                    if self.core.lo[k].is_finite() {
                        self.core.status[k] = VarStatus::Nonbasic(NonbasicAt::Lower);
                        self.core.x[k] = self.core.lo[k];
                    } else {
                        shift[k] = -d;
                        self.core.cost[k] -= d;
                    }
                }
                // A free nonbasic (parked at 0) wants `d̄ = 0`. Any nonzero reduced cost is a dual
                // infeasibility with no bound to flip to — shift it to 0 (a free var that cannot be
                // shifted feasibly surfaces as dual-unbounded in phase 2).
                NonbasicAt::Zero if d.abs() > opt => {
                    shift[k] = -d;
                    self.core.cost[k] -= d;
                }
                _ => {}
            }
        }

        // Bound flips moved some nonbasic values, so the basic variables must be recomputed to keep
        // `A x − I s = 0` before phase 2 reads them.
        self.core.recompute_basic_values();
        shift
    }

    /// **dual-side strip** — remove everything the cost-shift path's dual loop optimized
    /// that is not the true cost — the [`dual_phase1`](Self::dual_phase1) shift, the
    /// perturbation, and the in-loop shifts (all of [`perturb`](DualSimplex::perturb)) — on
    /// the dual's own terms instead of handing the stripped basis to the primal cleanup wholesale.
    ///
    /// The one-shot strip re-prices every nonbasic at the true costs at once, and on a massively
    /// degenerate model the exposed wrong-sign set is huge even when the *phase-1 shift* was tiny:
    /// shifting a single column can still leave a primal cleanup that grinds to its iteration cap —
    /// the cleanup is the *perturbation* strip's tail, a degenerate Devex primal walk with no
    /// anti-degeneracy story. The repair mirrors the recompute-time dual-infeasibility correction
    /// ([`dual_correct_infeasibilities_at_recompute`](Self::dual_correct_infeasibilities_at_recompute))
    /// split, one bounded round at a time:
    ///
    /// 1. strip the current shift **and** perturbation from the costs;
    /// 2. re-price the nonbasics: a **boxed** wrong-signed column is *flipped* to its other bound
    ///    (dual feasibility restored at zero cost — the primal infeasibility this creates is the
    ///    dual loop's own job), a **one-sided/free** one is *re-shifted* by exactly `−d̄_k`;
    /// 3. re-run the dual phase-2 spine, which drives out the flip-created primal infeasibility and
    ///    re-optimizes under the (much smaller) residual shifts; iterate — a re-run may land new
    ///    in-loop shifts in [`perturb`](DualSimplex::perturb), which the next round strips.
    ///
    /// The rounds terminate at [`MAX_STRIP_ROUNDS`] — a residual that will not shrink is stripped
    /// and left to the primal cleanup exactly as before, so the pre-path is the unbounded
    /// fall-back, never lost. A non-`Optimal` round exit strips the remaining shift first
    /// (declaring on shifted costs is a false objective — the strip-before-declare rule).
    /// Every successful exit leaves `shift` all-zero and `perturb` empty. Observables:
    /// [`strip_rounds`](DualSimplex::strip_rounds) / [`strip_flips`](DualSimplex::strip_flips) /
    /// [`strip_reshifts`](DualSimplex::strip_reshifts).
    // The one-shot strip re-prices every nonbasic at the true costs at once, and on a massively
    // degenerate cell the exposed wrong-sign set is huge even when the *phase-1 shift* was tiny:
    // the census measured mcsched shifting **one** column yet grinding 296 988 primal
    // pivots to the cap — the cleanup is the *perturbation* strip's tail,
    // a degenerate Devex primal walk with no
    // anti-degeneracy story. The repair mirrors the recompute-time dual-infeasibility correction
    // ([`dual_correct_infeasibilities_at_recompute`](Self::dual_correct_infeasibilities_at_recompute))
    // split, one bounded round at a time:
    pub(super) fn dual_strip_shift_rounds(&mut self, shift: &mut [f64]) -> Status {
        let opt = self.core.opts.optimality_tol;
        for _ in 0..MAX_STRIP_ROUNDS {
            // 1. Strip whatever shift and perturbation are currently applied.
            let mut had = false;
            for (c, s) in self.core.cost.iter_mut().zip(shift.iter_mut()) {
                if *s != 0.0 {
                    *c -= *s;
                    *s = 0.0;
                    had = true;
                }
            }
            if !self.dual.perturb.is_empty() {
                self.dual_strip_perturbation();
                had = true;
            }
            if !had {
                return Status::Optimal;
            }
            // 2. Re-price at the stripped costs: flip boxed wrong signs, re-shift the rest.
            let y = self.core.btran(&self.core.cost.clone());
            let mut flipped = false;
            let mut reshifted = false;
            // Indexes several parallel per-variable arrays (`status`, `cost`, `x`, `lo`/`hi`) plus
            // `shift` by `k` — the loop is over variables, not over one collection.
            #[allow(clippy::needless_range_loop)]
            for k in 0..self.core.ntot {
                let VarStatus::Nonbasic(at) = self.core.status[k] else {
                    continue;
                };
                let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
                if lo == hi {
                    continue; // fixed: no sign condition (HiGHS's fixed-variable exclusion)
                }
                let d = self.reduced_cost(k, &self.core.cost, &y);
                let bad = match at {
                    NonbasicAt::Lower => d < -opt,
                    NonbasicAt::Upper => d > opt,
                    NonbasicAt::Zero => d.abs() > opt,
                };
                if !bad {
                    continue;
                }
                let boxed = lo.is_finite() && hi.is_finite();
                // strip census: which nonbasics the strip exposes, and what covered them —
                // the perturbation / in-loop shift record, seat, box, and structural-or-logical.
                #[cfg(feature = "iter-profile")]
                {
                    use std::sync::OnceLock;
                    static ON: OnceLock<bool> = OnceLock::new();
                    if *ON.get_or_init(|| std::env::var_os("EINHEIT_ITER_TRACE").is_some()) {
                        let rec = self.dual.perturb.get(k).copied().unwrap_or(0.0);
                        eprintln!(
                            "strip.bad k={k} logical={} at={at:?} boxed={boxed} d={d:.4e} record={rec:.4e} cost={:.4e}",
                            k >= self.core.n,
                            self.core.cost[k]
                        );
                    }
                }
                let flip_to = match at {
                    NonbasicAt::Lower if boxed => Some(NonbasicAt::Upper),
                    NonbasicAt::Upper if boxed => Some(NonbasicAt::Lower),
                    _ => None,
                };
                if let Some(new_at) = flip_to {
                    self.core.status[k] = VarStatus::Nonbasic(new_at);
                    self.core.x[k] = self.core.nonbasic_value(k, new_at);
                    flipped = true;
                    self.dual.strip_flips += 1;
                } else {
                    shift[k] = -d;
                    self.core.cost[k] -= d;
                    reshifted = true;
                    self.dual.strip_reshifts += 1;
                }
            }
            if !flipped && !reshifted {
                // The strip exposed nothing past the tolerance: dual-feasible at the true costs.
                return Status::Optimal;
            }
            if flipped {
                // Flips moved nonbasic values; rebuild `x_B` before the loop reads it.
                self.core.recompute_basic_values();
            }
            self.dual.strip_rounds += 1;
            self.dual.dual_d_valid = false;
            // 3. Re-run the dual: it drives out the flips' primal infeasibility and re-optimizes
            //    under the shrunken shifts.
            let iters_before = self.core.iters;
            let status = self.dual_phase2();
            if status == Status::Optimal && !flipped && self.core.iters == iters_before {
                // A reshift-only round whose re-solve took zero pivots changed nothing — the next
                // strip re-exposes the identical set (a genuinely unbounded-direction shift, e.g. a
                // wrong-signed free column no pivot can seat). Concede it to the primal cleanup now
                // instead of spinning the round budget on it.
                break;
            }
            if status != Status::Optimal {
                // Strip-before-declare: never conclude on shifted costs.
                self.strip_shift_and_perturbation(shift);
                return status;
            }
        }
        // Round budget spent with shifts still landing: strip and let the primal cleanup take the
        // residual — the pre-behaviour, now on a far smaller set of wrong signs.
        self.strip_shift_and_perturbation(shift);
        Status::Optimal
    }

    /// Remove any still-applied phase-1 shift and the whole [`perturb`](DualSimplex::perturb)
    /// record from the costs — the [`dual_strip_shift_rounds`](Self::dual_strip_shift_rounds)
    /// exit invariant (`shift` all-zero, `perturb` empty).
    fn strip_shift_and_perturbation(&mut self, shift: &mut [f64]) {
        for (c, s) in self.core.cost.iter_mut().zip(shift.iter_mut()) {
            if *s != 0.0 {
                *c -= *s;
                *s = 0.0;
            }
        }
        self.dual_strip_perturbation();
    }

    // --- anti-degeneracy cost perturbation -------------------------------------------------

    /// **Effective dual perturbation decision.** The cost perturbation is the dual's
    /// anti-degeneracy channel (HiGHS makes it the *primary* one — DSE weights do zero anti-cycling).
    /// It is **default-on whenever dual steepest-edge is selected** (`edge_weight == DualSteepestEdge`):
    /// DSE without perturbation cycles on degenerate instances (degen3: 58 s vs 1.7 s with it, the
    /// clamp-removal regression). Under the default Dantzig dual it stays **off** (perturbation is
    /// iter-neutral-to-negative there and does not help — degen3+Dantzig stalls regardless), unless
    /// explicitly enabled via [`DualConfig::perturb`]. So: on iff `perturb || a weighted pricer`.
    ///
    /// puts Devex on the same side as DSE. The reason perturbation is needed is the *weighting*,
    /// not the exactness: a `Δ²/wᵢ` rule keeps re-selecting the same degenerate row when the weights
    /// cannot separate it, which is what stalled DSE on degen3, and Devex's weights are a coarser
    /// approximation of the same quantity. Both pre-existing arms read exactly as before.
    fn effective_dual_perturb(&self) -> bool {
        self.core.opts.dual.perturb || self.dual.caps.edge_weights
    }

    /// **Apply the dual cost perturbation** (HiGHS's cost-perturbation step), gated on **not
    /// near-optimal**. Perturbs each non-free/non-fixed variable's cost **toward the dual-feasible
    /// direction for its nonbasic bound** (lower→`+`, upper→`−`, boxed→`sign(c)`), so the perturbed
    /// problem stays dual-feasible while breaking the degenerate ties that stall the dual on
    /// ill-conditioned bases. The applied vector is stashed in [`perturb`](DualSimplex::perturb)
    /// for exact removal. No-op (and no allocation) when [`perturb`](DualConfig::perturb) is off or
    /// the basis is near-optimal (nothing to break, nothing to pay to remove). Costs are the only
    /// thing touched; reduced costs are recomputed by the caller before phase 2 reads them.
    ///
    /// The gate, as in HiGHS: near-optimal iff the basis is (nearly) primal-feasible — fewer than
    /// 1000 primal infeasibilities **and** the worst below `1e-3`. The magnitude follows the trace:
    /// `base = 5e-7 · max|c|` (damped by `√√` if `max|c| > 100`, capped at 1 when few vars are boxed),
    /// `xpert = (1 + rand) · (|c| + 1) · base` with a fixed-seed RNG (ADR 0003 (Benchmark harness orchestration)). Returns `true` if any
    /// perturbation was applied.
    pub(super) fn dual_apply_perturbation(&mut self) -> bool {
        self.dual_apply_perturbation_gated(true)
    }

    /// [`dual_apply_perturbation`](Self::dual_apply_perturbation) with the near-optimal gate
    /// optional. `gated == false` applies the perturbation unconditionally — the recompute-time
    /// correction's use, once a declined gate has been proved wrong by the solve itself.
    pub(super) fn dual_apply_perturbation_gated(&mut self, gated: bool) -> bool {
        if !self.effective_dual_perturb() {
            return false;
        }
        if gated {
            // The near-optimal gate: count primal infeasibilities and the worst violation.
            self.core.charge(self.core.m);
            let mut num_inf = 0usize;
            let mut max_inf = 0.0f64;
            for i in 0..self.core.m {
                let b = self.core.basis[i];
                let v = self.core.x[b];
                let tol = self.bound_violation_tol(v, self.core.lo[b], self.core.hi[b]);
                let viol = if v > self.core.hi[b] + tol {
                    v - self.core.hi[b]
                } else if v < self.core.lo[b] - tol {
                    self.core.lo[b] - v
                } else {
                    0.0
                };
                if viol > 0.0 {
                    num_inf += 1;
                    max_inf = max_inf.max(viol);
                }
            }
            if num_inf < PERTURB_NEAR_OPTIMAL_COUNT && max_inf < PERTURB_NEAR_OPTIMAL_MAX {
                // Near-optimal: nothing to break, don't pay the removal cost. Remembered, so a
                // recompute that later exposes the degeneracy this would have prevented can
                // revisit the decision (`dual_correct_infeasibilities_at_recompute`).
                self.dual.perturb_declined = true;
                return false;
            }
        }
        self.dual.perturb_declined = false;
        // the application's passes: the cost scan, the box count and the perturbation itself.
        self.core.charge(3 * self.core.ntot);

        // Magnitude base, as in HiGHS. `boxed_rate` = fraction of variables with a finite box.
        let max_abs_cost = self.core.cost.iter().fold(0.0f64, |m, &c| m.max(c.abs()));
        let mut base_cost = max_abs_cost;
        if base_cost > 100.0 {
            base_cost = base_cost.sqrt().sqrt(); // damp huge costs
        }
        let boxed = (0..self.core.ntot)
            .filter(|&k| self.core.lo[k].is_finite() && self.core.hi[k].is_finite())
            .count();
        let boxed_rate = boxed as f64 / self.core.ntot.max(1) as f64;
        if boxed_rate < 0.01 {
            base_cost = base_cost.min(1.0); // few boxed → cap at 1
        }
        let multiplier = self.core.opts.dual.perturb_multiplier;
        let base = multiplier * PERTURB_SCALE * base_cost;
        if base == 0.0 {
            return false; // zero-cost problem: nothing to perturb
        }

        // A fixed-seed xorshift64 RNG (ADR 0003 (Benchmark harness orchestration) reproducibility — no `rand` dependency).
        let mut rng_state: u64 = PERTURB_SEED;
        let mut next_rand = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            // Map to [0, 1): take the top 53 bits as an f64 mantissa.
            (rng_state >> 11) as f64 / (1u64 << 53) as f64
        };

        // the buffer may already hold phase-2 cost shifts (allocated on demand); take them
        // back off the costs before the perturbation claims the vector, or they would leak.
        self.dual_strip_perturbation();
        self.dual.perturb.resize(self.core.ntot, 0.0);
        let mut applied = false;
        if self.core.opts.dual.perturb_scope == PerturbScope::All {
            // The published scope (Koberstein 2005; Huangfu & Hall 2018): every structural's
            // cost is perturbed by its BOUND TYPE regardless of the basis — lower-only `+`,
            // upper-only `−`, boxed toward `sign(c)`, free and fixed untouched — and every
            // logical by a `(0.5 − rand) · 1e-12` tie-breaker. A basic column's `d̄` stays 0
            // by definition, but its perturbed cost enters `y = B⁻ᵀ c_B`, so every nonbasic's
            // reduced cost moves by a tiny random amount: the ties a seat-directed, nonbasic-only
            // perturbation leaves intact on the columns that were basic when it was applied are
            // broken too. A nonbasic pushed the wrong way by the bound-type direction (a boxed at
            // Upper with `c ≥ 0`) is a dual infeasibility at the perturbed costs, and the loop
            // top's from-scratch recompute repairs it exactly as HiGHS's rebuild does — flip a
            // boxed, shift the rest (`dual_correct_infeasibilities_at_recompute`) — so the loop
            // starts dual-feasible at the perturbed costs. The RNG draws once per structural and
            // once per logical, in index order, as the published form does.
            let n = self.core.n;
            let mut basic_touched = 0u64;
            #[allow(clippy::needless_range_loop)]
            // indexes cost/lo/hi/status/perturb together, by variable
            for k in 0..self.core.ntot {
                let p = if k < n {
                    let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
                    let c = self.core.cost[k];
                    let xpert = (1.0 + next_rand()) * (c.abs() + 1.0) * base;
                    if lo == f64::NEG_INFINITY && hi == f64::INFINITY {
                        0.0 // free: no perturbation
                    } else if hi == f64::INFINITY {
                        xpert // lower-bounded only
                    } else if lo == f64::NEG_INFINITY {
                        -xpert // upper-bounded only
                    } else if lo != hi {
                        if c >= 0.0 { xpert } else { -xpert } // boxed: toward sign(c)
                    } else {
                        0.0 // fixed: no perturbation
                    }
                } else {
                    (0.5 - next_rand()) * multiplier * PERTURB_LOGICAL_BASE
                };
                if p == 0.0 {
                    continue;
                }
                if matches!(self.core.status[k], VarStatus::Basic) {
                    basic_touched += 1;
                }
                self.dual.perturb[k] = p;
                self.core.cost[k] += p;
                applied = true;
            }
            // firing observable: `0` under the carry scope by construction (it never touches a
            // basic variable), `> 0` here on every solve that perturbs at all.
            self.dual.perturb_basic_applied += basic_touched;
            if !applied {
                self.dual.perturb.clear();
                self.dual.absorbed_shift.clear();
            }
            return applied;
        }
        let mut nonbasic_touched = 0u64;
        #[allow(clippy::needless_range_loop)]
        // indexes cost/lo/hi/status/perturb together, by variable
        for k in 0..self.core.ntot {
            // Sign toward the dual-feasible direction for the side the variable **currently sits at**
            // (phase 1 has already placed every nonbasic). Lower wants `d̄ ≥ 0` → `+`; Upper wants
            // `d̄ ≤ 0` → `−`; a free `Zero` nonbasic and basic variables get none (a basic var's `d̄` is
            // 0 by definition; perturbing its cost would only inject a spurious reduced cost). Keying off
            // the *placement* — not the bound type / `sign(c)` — is the correctness crux: it guarantees
            // the perturbation pushes `d̄` further into the feasible sign, never across zero, so the
            // perturbed basis stays dual-feasible.
            let sign = match self.core.status[k] {
                VarStatus::Nonbasic(NonbasicAt::Lower) => 1.0,
                VarStatus::Nonbasic(NonbasicAt::Upper) => -1.0,
                VarStatus::Nonbasic(NonbasicAt::Zero) | VarStatus::Basic => 0.0,
            };
            if sign == 0.0 {
                continue;
            }
            let xpert = (1.0 + next_rand()) * (self.core.cost[k].abs() + 1.0) * base;
            let p = sign * xpert;
            self.dual.perturb[k] = p;
            self.core.cost[k] += p;
            applied = true;
            nonbasic_touched += 1;
        }
        // firing observable of the carry scope: how many nonbasic costs this application moved
        // (`0` when the near-optimal gate declined).
        self.dual.perturb_nonbasic_applied += nonbasic_touched;
        if !applied {
            self.dual.perturb.clear();
            self.dual.absorbed_shift.clear(); // nothing applied (all basic / free-Zero): free the buffer
        }
        applied
    }

    /// **Strip the perturbation** (`cost −= perturb`) and clear it, so subsequent work is at the
    /// **true** costs. Idempotent / no-op when no perturbation is live. The caller must recompute the
    /// reduced costs after this (the maintained `dual_d` is now stale) and re-optimize from the
    /// primal-feasible basis — declaring any status on a still-perturbed basis is a false status
    /// (``/`` strip-before-declare).
    /// **phase-2 cost shift** — the cost-shifting dual-feasibility repair (Koberstein 2005).
    /// Add `amount` to variable `k`'s working cost
    /// and record it beside the perturbation so [`dual_strip_perturbation`](Self::dual_strip_perturbation)
    /// takes it back off at the cleanup boundary. Allocates the record on first use (the
    /// unperturbed paths never touch it otherwise).
    fn record_cost_shift(&mut self, k: usize, amount: f64) {
        if self.dual.perturb.is_empty() {
            self.dual.perturb.resize(self.core.ntot, 0.0);
        }
        self.dual.perturb[k] += amount;
        self.core.cost[k] += amount;
    }

    /// **A wrong-signed entering variable takes a zero dual step and a cost shift**
    /// (the same dual-update handling as HiGHS: a zero dual step pairs with shifting the entering
    /// variable's cost by minus its reduced cost). The ratio
    /// test prices a dual-infeasible candidate at breakpoint 0 ([`dual_breakpoint_ratio`]), so it
    /// enters first; but folding its wrong-signed `d̄_q` through `delta = d̄_q / α_pq` would move
    /// every other dual *backwards* by `delta·α_pj` — a negative dual step that undoes progress and
    /// seeds new wrong signs. Instead shift `c_q` by `−d̄_q`: `d̄_q` reads exactly 0, the dual step is
    /// exactly 0, no other reduced cost moves, and the shift is stripped with the perturbation (the
    /// primal cleanup that follows re-optimizes at the true costs). Only a seated (`Lower`/`Upper`)
    /// entering is judged — a free `Zero` nonbasic's `d̄_q ≠ 0` is its genuine step.
    fn dual_shift_wrong_signed_entering(&mut self, q: usize) {
        let dq = self.dual.dual_d[q];
        let wrong = match self.core.status[q] {
            VarStatus::Nonbasic(NonbasicAt::Lower) => dq < 0.0,
            VarStatus::Nonbasic(NonbasicAt::Upper) => dq > 0.0,
            _ => false,
        };
        if wrong {
            self.record_cost_shift(q, -dq);
            self.dual.dual_d[q] = 0.0;
            self.dual.entering_cost_shifts += 1;
        }
    }

    /// **Correct the dual infeasibilities a from-scratch recompute exposes**, the same
    /// repair HiGHS runs at every rebuild. The maintained duals drift between
    /// refactorizes, and the Harris band / BFRT group members the last steps overshot sit a hair
    /// past their sign; left alone they are amplified by every step that passes them. A **boxed**
    /// nonbasic (both bounds finite) is repaired by **flipping** it to the bound whose sign its
    /// `d̄` already satisfies — a primal move the dual loop then drives out, the same
    /// bound-flip [`bound_flip_correct_dual_infeasibilities`](Self::bound_flip_correct_dual_infeasibilities)
    /// phase 1 is built on; a **fixed** one has no
    /// sign condition at all (same exclusion as HiGHS: a fixed variable can never carry a dual
    /// infeasibility) and is left alone; a **one-sided or
    /// free** nonbasic has no opposite bound and is **shifted**
    /// (`c_k −= d̄_k`, recorded for the strip). Judged at the optimality tolerance — a `d̄` inside it
    /// is not an infeasibility. Returns whether any flip moved a nonbasic value (the caller owes
    /// one `recompute_basic_values`).
    pub(super) fn dual_correct_infeasibilities_at_recompute(&mut self) -> bool {
        let opt = self.core.opts.optimality_tol;
        // A new recompute interval for `absorb_once`: every column may be absorbed once more.
        self.dual.absorbed_in_interval.fill(false);
        // A declined perturbation, and the recompute exposes what it would have prevented: on a
        // dual-degenerate node every pivot's tie group passes hundreds of zero-reduced-cost
        // columns, each overshooting its sign by up to the tolerance, and by the next recompute
        // thousands sit a hair past it. Flipping them all moves the primal point by
        // `Σ width·B⁻¹a_j` — on a big-M model that is a primal infeasibility of 1e9 or more,
        // from which the loop never recovers, and the same storm recurs at every refactorize.
        // The perturbation pushes every one of them back into the feasible sign at once (its
        // magnitude is orders above the overshoot) and keeps the tie groups small from here on:
        // exactly the anti-degeneracy it was declined for at entry, applied now that the solve
        // has shown it is not the short re-solve the entry census predicted. Applied at most once
        // per decline (the perturbation clears the flag); the recompute below reprices at the
        // perturbed costs so the flip/shift pass then sees only what the perturbation could not
        // reach.
        if self.dual.perturb_declined
            && self.maintained_dual_infeasibility_exists(opt)
            && self.dual_apply_perturbation_gated(false)
        {
            self.dual.recompute_perturbations += 1;
            self.recompute_dual_reduced_costs();
        }
        let mut moved = false;
        let mut flips_here = 0u64;
        // the correction reads every column once.
        self.core.charge(self.core.ntot);
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
            if lo == hi {
                // A fixed nonbasic cannot move, so no sign condition on its reduced cost holds
                // it (HiGHS: its fixed-variable exclusion, never a dual infeasibility) — an equality row's
                // logical carries `−y_i` of either sign. Nothing to repair.
                continue;
            }
            let dk = self.dual.dual_d[k];
            let infeasible = match at {
                NonbasicAt::Lower => dk < -opt,
                NonbasicAt::Upper => dk > opt,
                NonbasicAt::Zero => dk.abs() > opt,
            };
            if !infeasible {
                continue;
            }
            // Census (feature `stats`): how far past the tolerance the wrong-signed reduced cost
            // sits, bucketed by decade — the number that says whether a recompute-time repair is
            // undoing a ~1e-6 cost perturbation (the tied-node storm) or catching a
            // genuine drift. Measurement only; compiles out.
            #[cfg(feature = "stats")]
            {
                let mag = dk.abs();
                let b = if mag <= 1e-6 {
                    0
                } else if mag <= 1e-5 {
                    1
                } else if mag <= 1e-4 {
                    2
                } else {
                    3
                };
                self.dual.recompute_wrongsign_buckets[b] += 1;
                if mag > self.dual.recompute_wrongsign_max {
                    self.dual.recompute_wrongsign_max = mag;
                }
            }
            let boxed = lo.is_finite() && hi.is_finite();
            let flip_to = match at {
                NonbasicAt::Lower if boxed => Some(NonbasicAt::Upper),
                NonbasicAt::Upper if boxed => Some(NonbasicAt::Lower),
                // A free nonbasic with a wrong `d̄` has no seat to flip to; shift it (below).
                _ => None,
            };
            if let Some(new_at) = flip_to {
                self.core.status[k] = VarStatus::Nonbasic(new_at);
                self.core.x[k] = self.core.nonbasic_value(k, new_at);
                moved = true;
                self.dual.recompute_dual_flips += 1;
                flips_here += 1;
            } else {
                self.record_cost_shift(k, -dk);
                self.dual.dual_d[k] = 0.0;
                self.dual.recompute_dual_shifts += 1;
            }
        }
        // The storm signature for the absorption's gate (`AbsorbGate::AfterStorm`): this
        // recompute flipped more boxed columns than the pivots that produced them. Latched —
        // the storm is a property of the model's tied structure, not of one recompute.
        let since = self.core.iters.saturating_sub(self.dual.recompute_at_iters);
        self.dual.recompute_at_iters = self.core.iters;
        // The solve-start recompute (no pivots yet) reads nothing; the first one after pivots is
        // the signature's first read.
        #[cfg(feature = "stats")]
        if !self.dual.first_recompute_seen && since > 0 {
            self.dual.first_recompute_seen = true;
            self.dual.first_recompute_flips = flips_here;
            self.dual.first_recompute_iters = since;
        }
        if !self.dual.absorb_armed && flips_here > since {
            self.dual.absorb_armed = true;
            self.dual.absorb_armed_at = Some(self.core.iters);
        }
        moved
    }

    /// Whether any non-fixed nonbasic's **maintained** reduced cost is wrong-signed past `opt` —
    /// the predicate [`dual_correct_infeasibilities_at_recompute`](Self::dual_correct_infeasibilities_at_recompute)
    /// repairs, asked once before it decides how.
    fn maintained_dual_infeasibility_exists(&self, opt: f64) -> bool {
        (0..self.core.ntot).any(|k| {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                return false;
            };
            if self.core.lo[k] == self.core.hi[k] {
                return false;
            }
            let dk = self.dual.dual_d[k];
            match at {
                NonbasicAt::Lower => dk < -opt,
                NonbasicAt::Upper => dk > opt,
                NonbasicAt::Zero => dk.abs() > opt,
            }
        })
    }

    pub(super) fn dual_strip_perturbation(&mut self) {
        if self.dual.perturb.is_empty() {
            return;
        }
        self.core.charge(self.core.ntot);
        for (c, p) in self.core.cost.iter_mut().zip(&self.dual.perturb) {
            *c -= *p;
        }
        self.dual.perturb.clear();
        self.dual.absorbed_shift.clear();
    }

    /// The bound-flip phase 1's strip, where the dual loop re-enters afterwards (the next round, or
    /// the true-bounds phase 2 after the handoff). A strip that changes a cost while the maintained
    /// reduced costs are marked valid leaves them describing the costs before the strip. Under
    /// [`Options::costshift_strip_recompute`] they are marked stale, so the next loop recomputes them
    /// from scratch; by default they are kept, with a record that they predate the strip.
    // The bound-flip phase 1's strip, where the dual loop re-enters afterwards (the next round,
    // or the true-bounds phase 2 after the handoff). A strip that changes a cost while the
    // maintained reduced costs are marked valid leaves them describing the costs before the
    // strip. Under [`Options::costshift_strip_recompute`] they are marked stale, so the next loop
    // recomputes them from scratch; the carry keeps them and records that they predate the strip.
    fn dual_strip_perturbation_in_phase1(&mut self) {
        let changes_a_cost = self.dual.perturb.iter().any(|&p| p != 0.0);
        self.dual_strip_perturbation();
        if changes_a_cost && self.dual.dual_d_valid {
            if self.core.opts.costshift_strip_recompute {
                self.dual.dual_d_valid = false;
                self.dual.phase1_strip_recomputes += 1;
            } else {
                self.dual.d_predates_strip = true;
            }
        }
    }

    /// Before a phase-1 round or the handoff's phase 2 starts: count it when it is about to price
    /// on reduced costs that predate a strip (still marked valid, no recompute since).
    fn note_phase1_stale_entry(&mut self) {
        if self.dual.dual_d_valid && self.dual.d_predates_strip {
            self.dual.phase1_stale_entries += 1;
        }
    }

    /// **Bound-flipping dual phase 1** (the structural fix). Reaches dual feasibility at the
    /// **true** costs by running the dual simplex itself on a **synthetic-bound subproblem**, instead
    /// of the [`dual_phase1`](Self::dual_phase1) cost-shift that strands the basis and pays a primal
    /// cleanup.
    ///
    /// Opt-in behind [`DualPhase1Mode::BoundFlip`] (default [`DualPhase1Mode::CostShift`]). It can
    /// eliminate most of a model's primal cleanup. The bound swap **alone** does nothing — at the
    /// raw synthetic start `x_B = 0` lies inside every synthetic box, so the primal-infeasibility
    /// CHUZR finds no leaving row; the essential step is the bound-flip dual-infeasibility
    /// correction (see
    /// [`bound_flip_correct_dual_infeasibilities`](Self::bound_flip_correct_dual_infeasibilities))
    /// that injects each nonbasic dual infeasibility into `x_B`.
    ///
    /// Construction (costs are **never** touched — they stay the true LP costs throughout). Replace the
    /// box of **every** variable (structural *and* logical) by a synthetic one chosen **by its true
    /// bound type** (the side by **type, not cost sign**):
    ///
    /// | true bound type        | synthetic box   | nonbasic side |
    /// |------------------------|-----------------|---------------|
    /// | free `(−∞, +∞)`        | `[−1000, 1000]` | Zero (0)      |
    /// | upper-only `(−∞, u]`   | `[−1, 0]`       | Upper (0)     |
    /// | lower-only `[l, +∞)`   | `[0, 1]`        | Lower (0)     |
    /// | boxed / fixed          | `[0, 0]`        | (fixed, 0)    |
    ///
    /// Every nonbasic sits at value **0**. The all-logical start is deliberately dual-infeasible. The
    /// loop run below (the phase-2 spine on the synthetic problem) is the **placeholder** that the
    /// phase-1 CHUZR will replace; when the sum of dual infeasibilities reaches zero the basis is
    /// dual-feasible **at the true costs**, and a genuine residual (a free direction that cannot be
    /// zeroed) surfaces as the true primal being unbounded.
    ///
    /// Handoff: restore the true bounds, then re-seat every nonbasic at the **dual-feasible** true
    /// bound — the bound where its true-cost reduced cost `d̄_k` is valid-signed (HiGHS
    /// its nonbasic re-initialization at the 1→2 transition). Phase 1 fixes **boxed** variables at the
    /// synthetic `[0,0]`, so it never decides their dual side; on restore each nonbasic (boxed ones
    /// included) is placed at the bound that keeps the basis dual-feasible at the true costs — a free
    /// bound flip, *not* a cost shift. Recompute `x_B` and run the true-problem phase 2, which drives
    /// out the (genuine, small) primal infeasibility the bound-value restore introduced. **No cost
    /// shift to remove, no handoff distance** — the ~44% greenbea primal cleanup is gone structurally.
    /// Returns the **true-problem** status.
    // Opt-in behind [`DualPhase1Mode::BoundFlip`] (default [`DualPhase1Mode::CostShift`]). Correct on the full
    // broad-9; eliminates greenbea's ~44 % primal cleanup (5.82 s → 3.24 s).
    // The bound swap **alone** does nothing — at the raw
    // synthetic start `x_B = 0` lies inside every synthetic box, so the primal-infeasibility CHUZR finds
    // no leaving row (afiro → 0); the
    // load-bearing step is the bound-flip dual-infeasibility correction (see
    // [`bound_flip_correct_dual_infeasibilities`](Self::bound_flip_correct_dual_infeasibilities)) that
    // injects each nonbasic dual infeasibility into `x_B`.
    pub(super) fn dual_phase1_bound_flip(&mut self) -> Status {
        // attribution: term A, the entry setup (two O(ntot) clones + the synthetic seat loop).
        #[cfg(feature = "iter-profile")]
        let p1bf_t_setup = std::time::Instant::now();
        // `DualConfig::perturb_before_phase1` — the published timing: the cost perturbation is
        // applied at the START of the dual solve (Koberstein 2005; Huangfu & Hall 2018), so the
        // phase-1 subproblem itself runs on perturbed costs and the perturbation rides through the
        // handoff into the true-bounds phase 2, where that path's own exits strip it. The carry
        // (off) runs the subproblem at the exact costs and perturbs only at the handoff. Applied on
        // the TRUE bounds before the synthetic seating, so the near-optimal gate reads the true
        // problem's state (as the published form does); the sign is keyed on the cold seats
        // (`init_nonbasic_at_bounds`: lower-finite → Lower `+`, else Upper `−`, free Zero none),
        // which coincide with the synthetic seats below. For a nonbasic that is dual-INFEASIBLE at
        // its seat — the normal case at a cold start — the perturbation still points toward the
        // seat's feasible sign: it shrinks the wrong-signed `d̄` by `O(base)` and never crosses
        // zero, and the subproblem drives out what remains; nothing is ever perturbed across the
        // sign it must reach. `p1_perturb_live` tracks whether that perturbation is still on the
        // costs; the carry never sets it.
        let mut p1_perturb_live =
            self.core.opts.dual.perturb_before_phase1 && self.dual_apply_perturbation();
        if p1_perturb_live {
            self.dual.dual_d_valid = false;
            // firing observable: the costs the entry perturbation touched.
            self.dual.perturb_before_phase1_applied +=
                self.dual.perturb.iter().filter(|p| **p != 0.0).count() as u64;
        }
        // Save the true boxes for every variable (structurals + logicals) for the phase-1→2 restore.
        let true_lo = self.core.lo.clone();
        let true_hi = self.core.hi.clone();

        // Synthetic bounds by true bound type, on EVERY variable (HiGHS's synthetic-bound table).
        // Nonbasics are re-seated at the synthetic side (value 0); basic variables only get the box.
        for k in 0..self.core.ntot {
            let lo_fin = true_lo[k].is_finite();
            let hi_fin = true_hi[k].is_finite();
            let (slo, shi, at) = match (lo_fin, hi_fin) {
                (false, false) => (-1000.0, 1000.0, NonbasicAt::Zero), // free surrogate
                (false, true) => (-1.0, 0.0, NonbasicAt::Upper),       // upper-only: d̄ ≤ 0
                (true, false) => (0.0, 1.0, NonbasicAt::Lower),        // lower-only: d̄ ≥ 0
                (true, true) => (0.0, 0.0, NonbasicAt::Lower), // boxed/fixed: no contribution
            };
            self.core.lo[k] = slo;
            self.core.hi[k] = shi;
            if let VarStatus::Nonbasic(_) = self.core.status[k] {
                self.core.status[k] = VarStatus::Nonbasic(at);
                self.core.x[k] = 0.0; // every synthetic seat is at value 0
            }
        }
        // resync `x_B` to the seating we just imposed. Every nonbasic moved to synthetic value
        // 0 above, so `x_B` is stale against the true-bound seating it was last computed under — and
        // the loop below tests it against SYNTHETIC boxes. Without this the only resync is the
        // in-loop one, gated on `flipped > 0`, so a round that finds nothing to flip enters
        // `dual_phase2` on stale values: measured 8576 of 8580 basic variables outside their
        // synthetic box on `mushroom-best`, violations up to 19.375 against a ~1e-7 tolerance, and
        // one attempted-never-committed pivot per infeasible row.
        //
        // With all nonbasics at 0 the RHS is 0, so this establishes `x_B = 0` — exactly the premise
        // the comment below states and the loop was always written against. It costs one O(m + nnz)
        // build plus a solve, once per phase-1 entry (NOT per round).
        if self.core.opts.boundflip_seat_resync {
            self.core.recompute_basic_values();
        }
        // every seat moved to its synthetic side under whatever `d̄` is maintained
        self.absorb_standing_rebuild();

        // Phase 1 driven by the **bound-flip dual-infeasibility correction** (trace — the
        // load-bearing step), wrapped in a **correct-and-resolve loop** that mirrors HiGHS running
        // the same correction at every rebuild. With every nonbasic seated at synthetic value
        // 0, `x_B = 0` lies inside every synthetic basic box, so the primal-infeasibility CHUZR finds
        // nothing and phase 1 does zero work. The flip bridges dual→primal infeasibility: for each
        // nonbasic whose true-cost reduced cost `d̄` is wrong-signed for its synthetic side (a dual
        // infeasibility), flip it to the opposite synthetic bound — a **nonzero** value — so the
        // resulting `x_B` carries that dual infeasibility as a synthetic primal infeasibility CHUZR can
        // drive out. The dual loop then drives it out; but reaching synthetic-primal-feasibility once is
        // NOT enough — a mid-loop refactorize recomputes the reduced costs and can surface *new*
        // dual infeasibilities the single entry flip never saw. So: flip, solve the synthetic problem,
        // and **re-flip any residual dual infeasibilities, re-solving, until none remain** — exactly the
        // phase-1 exit `no leaving row && dual_obj == 0`. Costs are never touched (every nonbasic is
        // synthetic-boxed, so the correction is always a bound flip, never a cost shift).
        // Safety cap on correct-and-resolve rounds: each round either drives the dual-infeasibility
        // count down (progress) or, pathologically, oscillates — bound it so a degenerate instance can
        // never spin. `ntot` rounds is far more than the count can require (each round removes ≥1 and
        // re-introduces fewer); past it, fall through to the terminal handling.
        #[cfg(feature = "iter-profile")]
        self.dual
            .p1bf_setup_nanos
            .set(self.dual.p1bf_setup_nanos.get() + p1bf_t_setup.elapsed().as_nanos() as u64);
        let max_rounds = self.core.ntot.max(1);
        let mut synth_status = Status::Optimal;

        // LANE-1 probe: the phase-1 ENTRY census — wrong-signed nonbasics by TRUE-bound class.
        // Sizes the dual-feasibility-crash lever: which class feeds the synthetic subproblem's pivots?
        #[cfg(feature = "phase1-probe")]
        {
            let opt = self.core.opts.optimality_tol;
            let y = self.core.btran(&self.core.cost.clone());
            // [class][ok/wrong]: fixed, boxed, lower-only, upper-only, free (by TRUE bounds).
            let mut census = [[0usize; 2]; 5];
            for k in 0..self.core.ntot {
                let VarStatus::Nonbasic(at) = self.core.status[k] else {
                    continue;
                };
                let d = self.reduced_cost(k, &self.core.cost, &y);
                let wrong = match at {
                    NonbasicAt::Lower => d < -opt,
                    NonbasicAt::Upper => d > opt,
                    NonbasicAt::Zero => d.abs() > opt,
                };
                let class = match (true_lo[k].is_finite(), true_hi[k].is_finite()) {
                    (true, true) if true_lo[k] == true_hi[k] => 0, // fixed
                    (true, true) => 1,                             // boxed
                    (true, false) => 2,                            // lower-only
                    (false, true) => 3,                            // upper-only
                    (false, false) => 4,                           // free
                };
                census[class][usize::from(wrong)] += 1;
            }
            eprintln!(
                "phase1-probe entry: fixed {}/{} boxed {}/{} lower {}/{} upper {}/{} free {}/{} (wrong/total per class)",
                census[0][1],
                census[0][0] + census[0][1],
                census[1][1],
                census[1][0] + census[1][1],
                census[2][1],
                census[2][0] + census[2][1],
                census[3][1],
                census[3][0] + census[3][1],
                census[4][1],
                census[4][0] + census[4][1],
            );
        }

        #[cfg(feature = "phase1-probe")]
        let mut probe_round = 0usize;
        for _ in 0..max_rounds {
            // attribution: term B, the correction pass (a btran(cost) + an O(ntot) sweep).
            #[cfg(feature = "iter-profile")]
            let p1bf_t = std::time::Instant::now();
            let flipped = self.bound_flip_correct_dual_infeasibilities();
            if flipped > 0 {
                // the correction flips on fresh reduced costs; the maintained `d̄` the loop reads
                // can be crossed at a flipped column's new seat
                self.absorb_standing_rebuild();
            }
            #[cfg(feature = "iter-profile")]
            {
                self.dual
                    .p1bf_correct_nanos
                    .set(self.dual.p1bf_correct_nanos.get() + p1bf_t.elapsed().as_nanos() as u64);
                self.dual.p1bf_rounds.set(self.dual.p1bf_rounds.get() + 1);
                self.dual
                    .p1bf_flips
                    .set(self.dual.p1bf_flips.get() + flipped as u64);
            }
            if flipped > 0 {
                // attribution: term C, the per-flipping-round primal resync.
                #[cfg(feature = "iter-profile")]
                let p1bf_t = std::time::Instant::now();
                // The flips moved nonbasic values; recompute `x_B` so CHUZR sees the new infeasibility.
                self.core.recompute_basic_values();
                #[cfg(feature = "iter-profile")]
                self.dual
                    .p1bf_recompute_nanos
                    .set(self.dual.p1bf_recompute_nanos.get() + p1bf_t.elapsed().as_nanos() as u64);
            }
            #[cfg(feature = "phase1-probe")]
            let (iters_before, degen_before, bflips_before, bfsteps_before) = (
                self.core.iters,
                PROBE_DEGEN_STEPS.load(std::sync::atomic::Ordering::Relaxed),
                self.dual.bound_flips,
                self.dual.bound_flip_steps,
            );
            let snap = self.phase_snap();
            // spurious-work census: the synthetic problem's primal state as the loop finds
            // it. Read-only — it inspects `x`/`lo`/`hi` and mutates nothing, so the probe binary
            // stays the shipped solver (calling `recompute_basic_values` here to "check" would make
            // it a different one, and that is the LEVER question, not this measurement).
            #[cfg(feature = "iter-profile")]
            {
                let feas = self.core.opts.feasibility_tol;
                let (mut n, mut worst) = (0u64, 0.0f64);
                for i in 0..self.core.m {
                    let k = self.core.basis[i];
                    let (v, lo, hi) = (self.core.x[k], self.core.lo[k], self.core.hi[k]);
                    let viol = (lo - v).max(v - hi);
                    if viol > feas {
                        n += 1;
                        worst = worst.max(viol);
                    }
                }
                self.dual
                    .p1sw_entry_infeas
                    .set(self.dual.p1sw_entry_infeas.get() + n);
                self.dual
                    .p1sw_entry_infeas_max
                    .set(self.dual.p1sw_entry_infeas_max.get().max(worst));
            }
            // attribution: term D, the synthetic pivot loop.
            #[cfg(feature = "iter-profile")]
            let p1bf_t = std::time::Instant::now();
            // arm the stall budget for the SYNTHETIC solve only, so a real phase-2 can
            // never be abandoned by it. Same arm/disarm shape as `bound_flip_handoff_cap`.
            self.dual.phase1_stall_cap = self.core.opts.phase1_stall_budget.then(|| {
                self.core
                    .opts
                    .debug
                    .phase1_stall_cap
                    .unwrap_or(crate::lp::simplex::options::PHASE1_STALL_CAP)
            });
            self.core.stall_since_commit = 0;
            self.note_phase1_stale_entry();
            synth_status = self.dual_phase2();
            self.dual.phase1_stall_cap = None;
            #[cfg(feature = "iter-profile")]
            self.dual
                .p1bf_phase2_nanos
                .set(self.dual.p1bf_phase2_nanos.get() + p1bf_t.elapsed().as_nanos() as u64);
            self.core.phases.dual_loop = self.phase_delta(snap);
            #[cfg(feature = "phase1-probe")]
            {
                probe_round += 1;
                eprintln!(
                    "phase1-probe round {probe_round}: flipped {flipped}, synth iters {}, degen steps {}, bfrt flips {} in {} steps, status {synth_status:?}",
                    self.core.iters - iters_before,
                    PROBE_DEGEN_STEPS.load(std::sync::atomic::Ordering::Relaxed) - degen_before,
                    self.dual.bound_flips - bflips_before,
                    self.dual.bound_flip_steps - bfsteps_before,
                );
            }
            if p1_perturb_live && !self.core.singular_basis && synth_status == Status::Infeasible {
                // a nonzero phase-1 optimum on PERTURBED costs may be perturbation noise rather
                // than a true dual infeasibility: strip, re-judge at the exact costs, and continue
                // the rounds unperturbed — the published form's assessment of phase-1 optimality.
                // Only an exact-cost round may declare the primal unbounded.
                self.dual_strip_perturbation();
                p1_perturb_live = false;
                self.dual.dual_d_valid = false;
                synth_status = Status::Optimal;
                if self.bound_flip_count_dual_infeasibilities() == 0 {
                    break; // dual-feasible at the exact costs: the handoff, unperturbed
                }
                continue; // residual at the exact costs: flip and re-solve, as the carry does
            }
            if self.core.singular_basis || synth_status != Status::Optimal {
                break; // singular / iteration-limit: terminal, handled below
            }
            // Synthetic-optimal: if no nonbasic is still dual-infeasible at the true costs, the basis is
            // dual-feasible at the true costs — phase 1 is done. Otherwise correct the residuals and
            // re-solve on the next round.
            // attribution: term E, the verification pass — a SECOND btran(cost) + O(ntot)
            // sweep each round, timed separately from B on purpose.
            #[cfg(feature = "iter-profile")]
            let p1bf_t = std::time::Instant::now();
            // the synthetic rounds may have shifted costs (wrong-signed entering / recompute
            // repairs); the residual is judged at the TRUE costs, so take them off first — any
            // infeasibility a shift was covering is exactly what the next round's flip must see.
            // with the entry perturbation live the residual is judged at the WORKING costs and
            // the perturbation rides through the handoff (the published form enters phase 2 still
            // perturbed when the phase-1 objective is zero); the carry strips here.
            if !p1_perturb_live {
                self.dual_strip_perturbation_in_phase1();
            }
            let residual = self.bound_flip_count_dual_infeasibilities();
            #[cfg(feature = "iter-profile")]
            self.dual
                .p1bf_count_nanos
                .set(self.dual.p1bf_count_nanos.get() + p1bf_t.elapsed().as_nanos() as u64);
            #[cfg(feature = "phase1-probe")]
            eprintln!("phase1-probe round {probe_round}: residual dual infeasibilities {residual}");
            if residual == 0 {
                break;
            }
        }
        // the subproblem's rounds are over: its phase ends here, on its own bounds and costs.
        self.progress_phase(None);
        // attribution: term F, the exit restore.
        #[cfg(feature = "iter-profile")]
        let p1bf_t = std::time::Instant::now();
        // a round that broke out early (singular / iteration limit / unbounded) did not
        // reach the per-round strip above — take any cost shifts off before anything downstream
        // (the cost-shift fallback, the Unbounded read) sees the costs.
        // (with the entry perturbation live on a clean synthetic optimum it stays on: the handoff
        // below is dual-feasible at the perturbed costs, and the true-bounds phase 2's exits strip.)
        if !(p1_perturb_live && !self.core.singular_basis && synth_status == Status::Optimal) {
            self.dual_strip_perturbation_in_phase1();
            p1_perturb_live = false;
        }
        // Restore the true bounds before interpreting the synthetic outcome.
        self.core.lo = true_lo;
        self.core.hi = true_hi;
        #[cfg(feature = "iter-profile")]
        self.dual
            .p1bf_restore_nanos
            .set(self.dual.p1bf_restore_nanos.get() + p1bf_t.elapsed().as_nanos() as u64);
        // robustness fallback. Bound-flip phase 1 can FAIL TO ESTABLISH A CLEAN DUAL-FEASIBLE
        // HANDOFF on degenerate small/boxed instances: the synthetic-box table collapses a *boxed*
        // variable (both true bounds finite) to a degenerate `[0,0]` point box (`(true,true) =>
        // (0.0,0.0,Lower)` above), and on e.g. a 2×1 boxed-var + single-range-row reduced LP the
        // synthetic dual stalls before any pivot — the synthetic solve returns `IterationLimit`
        // (sometimes via a mid-solve singular refactorize, `singular_basis`; sometimes a zero-progress
        // no-handoff exit). Neither is a property of the instance: the robust cost-shifting phase 1
        // solves the *same* LP in one pivot. So do NOT surface a false `IterationLimit` —
        // signal the dispatch ([`run`](Self::run)) to retry this solve via cost-shifting phase 1. A
        // pure robustness fallback: it fires only when bound-flip cannot reach a handoff, never on
        // instances where it does (the entire broad-9), so the bound-flip carry is unchanged there.
        if self.core.singular_basis || synth_status == Status::IterationLimit {
            self.core.singular_basis = false; // consumed — the fallback refactorizes the cold basis afresh
            self.dual.bound_flip_phase1_fell_back = true;
            return Status::IterationLimit; // sentinel; the dispatch checks the flag, not this status
        }
        match synth_status {
            // Clean dual-feasible handoff → run the true-problem phase 2 below.
            Status::Optimal => {}
            // A synthetic `Infeasible` means the dual-infeasibility sum cannot be driven to zero: a
            // residual dual infeasibility at the true costs ⇒ the true primal is **unbounded**. (The
            // synthetic LP is itself always primal-feasible — `[0,0]`/`[±1,0]`/`[-1000,1000]` boxes
            // around the logical basis — so an `Infeasible` verdict is the dual-side unboundedness
            // signal, not a true primal infeasibility.)
            Status::Infeasible => return Status::Unbounded,
            // Anything else (Optimal/Infeasible/IterationLimit are exhaustive for the synthetic solve):
            // terminal, surface as-is.
            other => return other,
        }

        // Re-seat every nonbasic at the dual-feasible true bound, then recompute `x_B`. The reduced
        // costs are taken against the post-phase-1 basis (`y = c_B B⁻¹`); since `y` does not depend on
        // nonbasic placement, one BTRAN before the loop is exact for every `k`.
        let opt = self.core.opts.optimality_tol;
        let y = self.core.btran(&self.core.cost.clone());
        for k in 0..self.core.ntot {
            if let VarStatus::Nonbasic(_) = self.core.status[k] {
                let d = self.reduced_cost(k, &self.core.cost, &y);
                // Dual feasibility wants `d̄ ≥ 0` at Lower, `d̄ ≤ 0` at Upper, `d̄ = 0` at a free Zero.
                // Pick the side whose sign `d̄` satisfies; if only one bound is finite, that side; if
                // both (boxed), the side matching the sign of `d̄`; if neither (free), Zero.
                let lo_fin = self.core.lo[k].is_finite();
                let hi_fin = self.core.hi[k].is_finite();
                let at = match (lo_fin, hi_fin) {
                    (true, true) => {
                        // Boxed: place where d̄ is valid-signed (d̄ ≥ 0 → Lower, else Upper).
                        if d >= -opt {
                            NonbasicAt::Lower
                        } else {
                            NonbasicAt::Upper
                        }
                    }
                    (true, false) => NonbasicAt::Lower, // lower-only: d̄ should be ≥ 0
                    (false, true) => NonbasicAt::Upper, // upper-only: d̄ should be ≤ 0
                    (false, false) => NonbasicAt::Zero, // free: d̄ should be ≈ 0
                };
                self.core.status[k] = VarStatus::Nonbasic(at);
                self.core.x[k] = self.core.nonbasic_value(k, at);
                // LANE-1 probe: census the boxed re-seat — Upper seats are the injection
                // suspects (value jumps 0→hi through every row the column touches).
                #[cfg(feature = "phase1-probe")]
                if lo_fin && hi_fin && self.core.lo[k] != self.core.hi[k] {
                    let up = at == NonbasicAt::Upper;
                    PROBE_RESEAT.with(|c| {
                        let mut c = c.borrow_mut();
                        c.0 += 1; // boxed re-seats
                        if up {
                            c.1 += 1; // seated Upper
                            c.2 += self.core.x[k].abs(); // sum |x| at Upper seats
                            c.3 = f64::max(c.3, self.core.x[k].abs()); // max |x| at an Upper seat
                            c.4 += usize::from(d.abs() < 10.0 * opt); // thin-margin Upper seats
                        }
                    });
                }
            }
        }
        #[cfg(feature = "phase1-probe")]
        PROBE_RESEAT.with(|c| {
            let c = c.borrow();
            eprintln!(
                "phase1-probe reseat: boxed {} upper {} sum|x| {:.4e} max|x| {:.4e} thin-margin-upper {}",
                c.0, c.1, c.2, c.3, c.4
            );
        });
        self.core.recompute_basic_values();
        // the true boxes and seats replaced the synthetic ones; `d̄` stays valid unless the handoff
        // perturbs below
        self.absorb_standing_rebuild();
        // early-abandon budget. On some severely primal-degenerate roots (assignment / QAP:
        // `qap10`, `sct2`, `neos-5107597-kakapo`) the true-bounds bound-restore injects a large
        // primal infeasibility this post-handoff dual loop degenerate-grinds without converging,
        // while cost-shifting phase 1 solves the same LP in a fraction of the iterations
        // (measured: `qap10` 22k vs >285k; `sct2` 7.3k vs >194k; `kakapo` 1.7k vs >58k). Arm an
        // **internal** budget so the loop abandons *early* — before the user's cap / wall deadline is
        // spent — and the [`run`](Self::run) dispatch can fall back to cost-shift with a fair budget.
        // The budget is `max(ntot, HANDOFF_ABANDON_FLOOR)` post-handoff iterations, capped at the
        // user's `max_iters` (never extends it, only shortens). The floor is set generously above the
        // entire broad-9's healthy post-handoff convergence envelope (≤ ~7k iters — greenbea 5639,
        // 80bau3b 6644, measured across the broad-9 roots) with a wide margin, so the carry path never trips
        // it; the `ntot` term keeps the budget proportional for genuinely larger instances. Tripping
        // it means the loop is clearly grinding, not converging slowly. (HiGHS itself never reaches
        // this state — its dual is robust on these roots — so the fallback is a buildable analogue of
        // the field's robustness, routed through our own proven cost-shift path.)
        // In production (`bound_flip_abandon_floor == None`) the window is the
        // [`Phase1Strategy`](crate::lp::simplex::Phase1Strategy) policy's `max(ntot, floor)`: the
        // `ntot` term keeps it proportional for large instances, the floor keeps it above the broad-9's
        // healthy envelope (carry floor `20000`; the `Adaptive` lever tightens it to `5000` so degenerate
        // roots hand off to cost-shift sooner). A correctness gate sets `Some(n)` to use the window
        // **exactly** `n` (NOT `max(ntot, n)`): the test needs to trip the budget on a *tiny* LP whose
        // post-handoff loop grinds only a few dozen iters — far below its own `ntot` — so the override
        // must be able to set the window *below* `ntot`, which `max(ntot, n)` could never do (seam,
        // tester-found). With `max_iters` left high, `c < max_iters` holds, so the *internal* abandon —
        // not a genuine cap — fires. `Some(n)` is test-only (no CLI flag, `None` in `Options::default()`),
        // so production is unchanged.
        let abandon_window = match self.core.opts.debug.bound_flip_abandon_floor {
            Some(n) => n,
            None => self.core.opts.boundflip_pace.abandon_window(self.core.ntot),
        };
        self.dual.bound_flip_handoff_cap = Some(
            self.core
                .iters
                .saturating_add(abandon_window)
                .min(self.core.opts.max_iters),
        );
        // arm the pace check with the window — samples restart at every handoff.
        self.dual.pace_armed_at = self.core.iters;
        self.dual.pace_samples.clear();
        self.dual.pace_bad_streak = 0;
        self.dual.pace_peak = 0;
        self.dual.pace_peak_at = 0;
        // LANE-1 probe: the handoff-basis quality — the objective `c·x` at true-bounds phase-2
        // entry (comparable to HiGHS's own dual phase-2 start objective, as printed in its own
        // iteration log), plus phase-2 dynamics.
        #[cfg(feature = "phase1-probe")]
        {
            // Primal infeasibility census at handoff (comparable to HiGHS's own iteration-log
            // primal-infeasibility summary) + the
            // largest |c·x| objective contributors (who blew the entry objective).
            let mut pinf_n = 0usize;
            let mut pinf_sum = 0.0f64;
            for &k in &self.core.basis {
                let v = self.core.x[k];
                let viol = (self.core.lo[k] - v).max(v - self.core.hi[k]).max(0.0);
                if viol > self.core.opts.feasibility_tol {
                    pinf_n += 1;
                    pinf_sum += viol;
                }
            }
            let mut top: Vec<(f64, usize)> = (0..self.core.ntot)
                .filter(|&k| self.core.cost[k] != 0.0)
                .map(|k| (self.core.cost[k] * self.core.x[k], k))
                .collect();
            top.sort_by(|a, b| a.0.abs().partial_cmp(&b.0.abs()).unwrap().reverse());
            eprint!("phase1-probe handoff pinf {pinf_n}({pinf_sum:.4e}), top c*x:");
            for (_cx, k) in top.iter().take(5) {
                let basic = matches!(self.core.status[*k], VarStatus::Basic);
                eprint!(
                    " [k{k} {}{} c={:.2e} x={:.2e} lo={:.2e} hi={:.2e}]",
                    if basic { "B" } else { "N" },
                    if basic { "" } else { "?" },
                    self.core.cost[*k],
                    self.core.x[*k],
                    self.core.lo[*k],
                    self.core.hi[*k],
                );
            }
            eprintln!();
        }
        #[cfg(feature = "phase1-probe")]
        let (p2_obj0, p2_degen0, p2_bflips0, p2_bfsteps0, p2_iters0) = (
            self.core
                .cost
                .iter()
                .zip(&self.core.x)
                .map(|(c, x)| c * x)
                .sum::<f64>(),
            PROBE_DEGEN_STEPS.load(std::sync::atomic::Ordering::Relaxed),
            self.dual.bound_flips,
            self.dual.bound_flip_steps,
            self.core.iters,
        );
        // perturb the true-bounds phase 2 on this path too, when asked. The handoff basis is
        // dual-feasible, so the placement-keyed sign pushes every reduced cost further into its
        // feasible sign; the strip happens on every exit below, before any status is declared and
        // before the primal cleanup (mirroring the cost-shift path in `driver.rs`).
        // With the perturbation live since the phase-1 entry it is NOT re-applied here — a
        // re-application would strip and re-draw it against the new seats, a second perturbation
        // rather than the published one carried through; the exits below strip it exactly as they
        // strip the handoff-applied one.
        let perturbed = p1_perturb_live
            || (self.core.opts.dual.perturb_on_boundflip_phase1 && self.dual_apply_perturbation());
        if perturbed {
            self.dual.dual_d_valid = false;
            // ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve) firing observable: how many nonbasic costs the perturbation touched
            // AT the handoff (`0` when the entry perturbation is the one carried through).
            if !p1_perturb_live {
                self.dual.perturb_bound_flip_applied +=
                    self.dual.perturb.iter().filter(|p| **p != 0.0).count() as u64;
            }
        }
        self.progress_phase(Some(ProgressPhase::DualPhase2));
        let snap = self.phase_snap();
        self.note_phase1_stale_entry();
        let status = self.dual_phase2();
        self.core.phases.primal2 = self.phase_delta(snap);
        #[cfg(feature = "phase1-probe")]
        eprintln!(
            "phase1-probe handoff: entry obj {p2_obj0:.6e}, phase2 iters {}, degen steps {}, bfrt flips {} in {} steps, status {status:?}",
            self.core.iters - p2_iters0,
            PROBE_DEGEN_STEPS.load(std::sync::atomic::Ordering::Relaxed) - p2_degen0,
            self.dual.bound_flips - p2_bflips0,
            self.dual.bound_flip_steps - p2_bfsteps0,
        );
        // observable: record the post-handoff iteration count *before* any cost-shift retry below
        // overwrites `phases.primal2`. On an abandon this reads the [`Phase1Strategy`] window; on a clean
        // convergence it reads the converged count — the non-vacuity observable proving the lever fired.
        self.dual.bound_flip_handoff_iters = self.core.phases.primal2.iters;
        // if the internal budget tripped (the loop hit the early-abandon cap *before* the user's
        // real iteration cap), this is the degenerate-grind pathology — abandon bound-flip and signal
        // the dispatch to retry via the robust cost-shifting phase 1, exactly as the synthetic-stall
        // fallback does. A *genuine* user-cap exhaustion (the real `max_iters` reached) is NOT this
        // case — it stands as a true `IterationLimit`. Disarm the internal budget either way.
        let internal_budget = self.dual.bound_flip_handoff_cap;
        self.dual.bound_flip_handoff_cap = None;
        if status == Status::IterationLimit
            && internal_budget.is_some_and(|c| self.core.iters >= c && c < self.core.opts.max_iters)
        {
            self.dual_strip_perturbation(); // never hand a perturbed cost vector to the retry
            self.dual.bound_flip_phase1_fell_back = true;
            return Status::IterationLimit; // sentinel; the dispatch checks the flag, not this status
        }
        if status != Status::Optimal {
            self.dual_strip_perturbation(); // strip before declaring
            return status;
        }
        // strip the perturbation before the cleanup; the exposed directed dual infeasibilities
        // are exactly what the primal cleanup below removes (the same shape as the cost-shift path).
        self.dual_strip_perturbation();
        // The true-bounds dual phase 2 hands back a **primal-feasible** basis. In exact arithmetic that
        // is optimal (dual feasibility was maintained); but on the hard tier the bound restore can leave
        // a large primal infeasibility that the dual drives out over a long eta chain, and the
        // maintained reduced costs drift enough that phase 2 stops at primal feasibility on a basis
        // carrying a few residual **dual** infeasibilities (the drift family — a *primal*-feasible
        // but not-quite-dual-feasible vertex, slightly suboptimal). The dual loop cannot repair these (it
        // only pivots on primal-infeasible rows, and there are none). A short **primal** phase-2 cleanup
        // does exactly the right thing: it drives out the residual dual infeasibilities while preserving
        // primal feasibility, landing the true optimum. With a dual-feasible handoff this is a no-op; the
        // cleanup is bounded by the (small, drift-sized) number of residual violations — *not* the
        // cost-shift path's 1147-violation cascade.
        // the post-handoff primal-cleanup pre-factor is an *uncategorized* refactorize — count
        // it so the choke-point total partitions exactly.
        self.core.other_refactorizes += 1;
        self.refactorize_basis();
        if self.core.singular_basis {
            return Status::IterationLimit;
        }
        self.core.recompute_basic_values();
        // that refactorize may have REPAIRED a singular basis (evicts structurals to
        // their bounds and seats logicals), which moves the vertex — the resynced basics need not
        // be primal-feasible any more, and the primal cleanup below assumes they are. Restore
        // primal feasibility with the dual at the true costs first; a non-Optimal outcome stands.
        // (dano3mip: two repairs on this path handed the cleanup an infeasible vertex, and it
        // declared `Optimal 289.57` on a point violating 664 rows — the field reads 576.23.)
        if self.primal_infeasibility() > 0.0 {
            self.dual.dual_d_valid = false;
            let status = self.dual_phase2();
            // that loop may have shifted costs; the dual-infeasibility read below is at the
            // true costs, and the cleanup it routes to re-optimizes there.
            self.dual_strip_perturbation();
            if status != Status::Optimal {
                return status;
            }
            self.core.recompute_basic_values();
        }
        // the final read is at the per-variable tolerance — a tolerance-level reduced cost on
        // a wide-reach column is an objective error the field does not accept (pilot87 1.6e-6).
        if self.final_dual_infeasibility_count() == 0 {
            return Status::Optimal; // genuinely optimal: primal- and dual-feasible at the true costs
        }
        self.progress_phase(Some(ProgressPhase::Cleanup));
        let snap = self.phase_snap();
        let status = self.phase2();
        self.core.phases.primal2 = self.phase_delta(snap);
        status
    }

    /// **The bound-flip dual-infeasibility correction** (bound-flip phase 1, trace). For each nonbasic
    /// variable whose reduced cost `d̄_k = c_k − yᵀa_k` is **dual-infeasible** for the synthetic side it
    /// sits at, flip it to the **opposite synthetic bound**. The flip turns each dual infeasibility (on
    /// the nonbasic reduced cost) into a **nonzero** nonbasic value, so the resulting `x_B` carries the
    /// synthetic primal infeasibility the shared CHUZR drives out. Run before each phase-1 CHUZR
    /// (entry + after a rebuild). Costs are untouched: under the synthetic bounds every nonbasic is
    /// boxed, so the correction is always a bound flip (never a cost shift). Returns the number flipped.
    fn bound_flip_correct_dual_infeasibilities(&mut self) -> usize {
        let opt = self.core.opts.optimality_tol;
        let y = self.core.btran(&self.core.cost.clone());
        let mut flipped = 0;
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let d = self.reduced_cost(k, &self.core.cost, &y);
            // Dual feasibility wants `d̄ ≥ 0` at Lower, `d̄ ≤ 0` at Upper, `d̄ = 0` at a free Zero. A
            // wrong-signed `d̄` is a dual infeasibility; flip to the opposite synthetic bound to make it
            // a (nonzero-valued) primal infeasibility the dual loop then removes.
            let flip = match at {
                NonbasicAt::Lower if d < -opt => Some(NonbasicAt::Upper),
                NonbasicAt::Upper if d > opt => Some(NonbasicAt::Lower),
                // A free nonbasic (synthetic `[−1000, 1000]` at Zero) with nonzero `d̄` is dual-infeasible
                // with no single opposite bound; send it to the synthetic bound whose side `d̄` violates
                // toward (HiGHS seats free vars to the surrogate bound the dual step drives against).
                NonbasicAt::Zero if d > opt => Some(NonbasicAt::Lower),
                NonbasicAt::Zero if d < -opt => Some(NonbasicAt::Upper),
                _ => None,
            };
            if let Some(new_at) = flip {
                self.core.status[k] = VarStatus::Nonbasic(new_at);
                self.core.x[k] = self.core.nonbasic_value(k, new_at);
                flipped += 1;
            }
        }
        flipped
    }

    /// **The FINAL dual-feasibility read**, at the per-variable tolerance
    /// ([`SimplexCore::dual_tol`]): nonbasics wrong-signed at the true costs past the tolerance their
    /// column's reach earns. Zero ⇒ the vertex is optimal to the precision the field reports; a
    /// non-zero count routes to the primal cleanup ([`phase2`](Self::phase2)), which prices at the
    /// same per-variable tolerance and so removes exactly these. Never used inside a loop's own
    /// exit test — the synthetic phase-1 rounds flip and count at the absolute tolerance, and a
    /// tighter count there would spin them.
    pub(super) fn final_dual_infeasibility_count(&self) -> usize {
        let y = self.core.btran(&self.core.cost.clone());
        let mut n = 0;
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            if self.core.lo[k] == self.core.hi[k] {
                continue; // fixed: no sign condition
            }
            let d = self.reduced_cost(k, &self.core.cost, &y);
            let tol = self.core.dual_tol[k];
            let bad = match at {
                NonbasicAt::Lower => d < -tol,
                NonbasicAt::Upper => d > tol,
                NonbasicAt::Zero => d.abs() > tol,
            };
            if bad {
                n += 1;
            }
        }
        n
    }

    /// Count nonbasics dual-infeasible at the **true** costs (the bound-flip phase-1 exit test). Zero ⇒
    /// the basis is dual-feasible at the true costs and phase 1 is done. Same predicate as the flip,
    /// without mutating — used to decide whether another correct-and-resolve round is needed.
    fn bound_flip_count_dual_infeasibilities(&self) -> usize {
        let opt = self.core.opts.optimality_tol;
        let y = self.core.btran(&self.core.cost.clone());
        let mut n = 0;
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let d = self.reduced_cost(k, &self.core.cost, &y);
            let bad = match at {
                NonbasicAt::Lower => d < -opt,
                NonbasicAt::Upper => d > opt,
                NonbasicAt::Zero => d.abs() > opt,
            };
            if bad {
                n += 1;
            }
        }
        n
    }

    // --- Dual phase 2 (the spine) -----------------------------------------------------

    /// The **dual simplex** phase-2 loop (spine). Assumes a **dual-feasible** start (all reduced
    /// costs valid-signed; for a cold root that is dual phase 1's cost-shifted basis or the gate's
    /// dual-feasible fixtures, and on a B&B node the warm-started parent basis). Keeps dual feasibility
    /// and drives out **primal** infeasibility — the mirror of [`phase2`](Self::phase2). One
    /// iteration:
    ///
    /// 1. **Price (choose leaving row `p`)** — a primal-infeasible basic variable, Dantzig =
    ///    most-infeasible (DSE is a later sub-issue).
    /// 2. **Pivotal row** — `α_pj = (B⁻¹ a_j)_p = ρᵀ a_j` via [`compute_pivot_row`](SimplexCore::compute_pivot_row)
    ///    (BTRAN of `e_p`, then the hyper-sparse projection — reused verbatim from Devex).
    /// 3. **Dual ratio test (choose entering `q`)** — the nonbasic `j` of the right sign that bounds the
    ///    dual step `|d̄_j / α_pj|` (exact, largest-pivot tiebreak; bound-flipping/BFRT is a later
    ///    sub-issue).
    /// 4. **FTRAN** the entering column and **pivot** — `apply_step` (FT update + basis swap), then
    ///    update the reduced costs from the dual step.
    ///
    /// Termination: no primal-infeasible basic var → **optimal**; the dual ratio test finds no bounding
    /// entering var → *possibly* primal infeasible, gated through the **safeguard**
    /// ([`dual_handle_no_entering`](Self::dual_handle_no_entering)) — never declared from the inner
    /// pivot signal alone, only after a fresh refactorize and a **verified** Farkas ray;
    /// an unverified ray taboos the row and the solve continues.
    pub(super) fn dual_phase2(&mut self) -> Status {
        // visited-basis taboo: seed the basis-set hash from the starting basis and clear any
        // stale visited set / cycle telemetry from a prior driver phase. From here the hash is
        // maintained incrementally per pivot and re-derived on every refactorize.
        self.rehash_basis();
        self.dual.dual_visited_bases.clear();
        self.dual
            .dual_visited_bases
            .insert(self.dual.dual_basis_hash);
        self.dual.dual_last_cycle_iter = None;
        self.dual_phase2_loop()
    }

    /// The loop of [`dual_phase2`](Self::dual_phase2), entered without re-seeding the
    /// visited-basis taboo: the route's race resumes a paused child here, so the loop goes on
    /// from the state its round's cut left, as if it had never stopped.
    pub(super) fn dual_phase2_loop(&mut self) -> Status {
        // The churn guard's window: where it started, in pivots and in rebuilds.
        let (mut window_iters, mut window_refactorizes) = (self.core.iters, self.core.refactorizes);
        loop {
            if self.core.singular_basis {
                return Status::IterationLimit; // mid-solve singular refactorize
            }
            if self.core.iters >= window_iters + REFACTOR_CHURN_WINDOW {
                let rebuilds = self.core.refactorizes - window_refactorizes;
                if rebuilds * REFACTOR_CHURN_EVERY >= self.core.iters - window_iters {
                    self.core.refactor_churn = true;
                    return Status::IterationLimit;
                }
                (window_iters, window_refactorizes) = (self.core.iters, self.core.refactorizes);
            }
            // The warm child's τ-cost guard tripped on the previous pivot: stop here, on a
            // completed pivot, and let the handle re-enter the node on Devex
            // (`StopReason::TauCostAbort`).
            if self.dual.caps.steepest_edge && self.dual.reopt_tau_guard_tripped {
                return Status::IterationLimit;
            }
            if self.hit_resource_limit() {
                return Status::IterationLimit;
            }

            // ensure the maintained reduced costs are valid — recomputed fresh after any
            // from-scratch refactorize (one dense cost-BTRAN per refactorize instead of per
            // iteration; between refactorizes the per-pivot update below keeps them current).
            if !self.dual.dual_d_valid {
                self.recompute_dual_reduced_costs();
                // repair what the recompute exposed — flips for boxed, shifts for the rest
                // (the same correction HiGHS runs at every rebuild). A flip moves a nonbasic
                // value, so `x_B` is rebuilt before CHUZR reads it.
                if self.dual_correct_infeasibilities_at_recompute() {
                    self.core.recompute_basic_values();
                }
            }

            // positive-edge: rebuild the per-row compatibility partition on the cadence (one FTRAN
            // of the dual-degenerate-column aggregate per refresh, ~every POSITIVE_EDGE_CADENCE pivots —
            // NOT per pivot, so it amortizes). `positive_edge_next_refresh` is set to `iters` on a
            // from-scratch refactorize (jump-detection), forcing an immediate rebuild here. No-op +
            // unallocated unless armed. Requires valid reduced costs — guaranteed by the recompute above.
            if !self.dual.positive_edge_compatible.is_empty()
                && self.core.iters >= self.dual.positive_edge_next_refresh
            {
                self.positive_edge_refresh();
                self.dual.positive_edge_next_refresh = self.core.iters + POSITIVE_EDGE_CADENCE;
            }

            // 1. Choose the leaving row, with the DSE **write-back-on-select** drift control (HiGHS's
            //    entire DSE drift control — no weight recompute anywhere). Pick the candidate by the
            //    cheap weight, BTRAN its `e_p` to get the exact `ρᵀρ = ‖B⁻ᵀe_p‖²` (free — it is the
            //    pivot-row BTRAN), and if the cheap weight had rotted *too small* (so the row looked
            //    over-attractive), write back the exact weight and re-choose. A collapsed non-pivotal
            //    weight thus self-corrects exactly when it would wrongly win selection. Under Dantzig the
            //    validate loop is a single pass (no DSE state). On accept, `ρ` is live in `rho_buf`.
            //    Taboo rows are skipped inside `dual_choose_leaving`.
            #[cfg(feature = "iter-profile")]
            let ip_t = std::time::Instant::now();
            let chosen = self.dual_choose_leaving_validated();
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_nanos
                .set(self.dual.ip_chuzr_nanos.get() + ip_t.elapsed().as_nanos() as u64);
            let Some((p, leave_at, infeas)) = chosen else {
                // No leaving candidate. On exact (fresh) data with no taboo masking, that means primal
                // feasible ⇒ optimal (the same conclusion HiGHS draws from an empty CHUZR). But if a
                // taboo masked the only infeasible row(s), or the data may be drifted, we must NOT
                // conclude Optimal on a still-infeasible point. Resolve against exact data.
                match self.dual_recheck_feasibility() {
                    Some(status) => return status,
                    None => continue, // refactorized + un-tabooed on stale data; re-pick on fresh data
                }
            };

            // 2. Pivotal row α_pj = (B⁻¹ a_j)_p over all nonbasic j — projected from the `ρ` the
            //    accepting BTRAN already left in `rho_buf` (no repeat BTRAN).
            // one attempt — counted at the top of the iteration, BEFORE `alpha_buf` is
            // taken. Placement is load-bearing: `alpha_buf` is moved out below and restored only on
            // the normal path, so an early `return` from *inside* that window leaves it empty and
            // the next solve indexes a zero-length buffer. Counting and deciding before the take
            // means the abandon needs no restoration site of its own.
            self.core.stall_since_commit += 1;
            if self.core.stall_since_commit > self.core.max_stall_since_commit {
                self.core.max_stall_since_commit = self.core.stall_since_commit;
            }
            // the budget. Armed only inside the synthetic phase-1 loop. `IterationLimit` is
            // the sentinel the dispatch already understands — the abandon PATH is unchanged,
            // only its trigger is new.
            if let Some(cap) = self.dual.phase1_stall_cap
                && self.core.stall_since_commit >= cap
            {
                self.dual.phase1_stall_abandons += 1;
                return Status::IterationLimit;
            }
            let mut alpha = std::mem::take(&mut self.core.alpha_buf);
            #[cfg(feature = "iter-profile")]
            let ip_t = std::time::Instant::now();
            self.core.project_pivot_row(&mut alpha);
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_project_nanos
                .set(self.dual.ip_project_nanos.get() + ip_t.elapsed().as_nanos() as u64);
            // The PRICE row's density is the third denominator term of the affordability
            // measure (HiGHS's pivot-row density). The tracked projection already holds its touched
            // set, an O(1) read; an untracked projection counts as the whole row — there ρ was at
            // least 12.5% dense, so the ratio term could not clear its bar in any case, and no
            // O(ntot) scan is spent confirming it.
            if self.dse_cost_sensor_live() {
                let support = if self.core.alpha_dense {
                    self.core.ntot
                } else {
                    self.core.alpha_touched.len()
                };
                self.dual.dse_cost_ap_density =
                    Self::dse_cost_ewma(self.dual.dse_cost_ap_density, support, self.core.ntot);
            }

            // DSE: form the DSE column `τ = B⁻¹ρ` (one extra FTRAN — DSE's whole marginal cost over
            // Dantzig) from the live `ρ`, before the entering-column FTRAN guard can refactorize.
            #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
            let tau_t0 = std::time::Instant::now();
            self.dse_form_tau();
            self.interface_form_tau();
            #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
            {
                self.dual.tau_ftran_nanos += tau_t0.elapsed().as_nanos() as u64;
            }

            // 3. Dual ratio test: the entering q that bounds the dual step. The reduced costs d̄_j
            // it reads are the **maintained** vector — no per-iteration cost-BTRAN.
            //
            // BFRT: when enabled, take the **long step** — `dual_ratio_test_bfrt` returns the
            // entering `q` plus a set of **boxed** nonbasics to flip past. Apply the flips (one
            // aggregated FTRAN folds them into `x_B`), then compute the pivot's `(dir, t)` from the
            // **residual** leaving-row motion (the flips have already absorbed part of `infeas`). With
            // BFRT off, or when the flip set is empty (no boxed breakpoints — `degen3`/`25fv47`), this is
            // bit-identical to the standard smallest-ratio test.
            // the ratio test walks the pivot row: all of it when it is dense, its support
            // otherwise (a retry walks it again).
            let ratio_row = if self.core.alpha_dense {
                alpha.len()
            } else {
                self.core.alpha_touched.len()
            };
            self.core.charge(ratio_row);
            let entering = if self.dual.caps.bound_flip_ratio {
                let pick = self.dual_ratio_test_bfrt(leave_at, infeas, &alpha, &self.dual.dual_d);
                // the relative small-pivot floor: a chosen pivot that is numerically zero
                // relative to its row is refused and the test re-run with the floor raised
                // (cold; `None` from the bar means the pick stands).
                let mut pick = match self.small_pivot_bar(pick.as_ref().map(|p| p.0), &alpha) {
                    None => pick,
                    Some(bar) => self.dual_ratio_test_bfrt_retry(
                        bar,
                        leave_at,
                        infeas,
                        &alpha,
                        &self.dual.dual_d,
                    ),
                };
                // a pivot below the resolution of its entering column is refused the same way,
                // until a pick stands or the row has no entering.
                while let Some(q) = pick.as_ref().map(|e| e.0)
                    && let Some(bar) = {
                        let scale = self.unresolved_scan_scale(alpha[q], &alpha);
                        self.unresolved_pivot_bar(p, q, alpha[q], scale)
                    }
                {
                    pick = self.dual_ratio_test_bfrt_retry(
                        bar,
                        leave_at,
                        infeas,
                        &alpha,
                        &self.dual.dual_d,
                    );
                }
                pick
            } else {
                None
            };
            self.core.alpha_buf = alpha;

            // path trace: the flip set's size, read before the flips are applied.
            #[cfg(feature = "iter-profile")]
            let trace_flips = entering.as_ref().map_or(0, |(_, f)| f.len());
            let (q, dir, t) = if let Some((q, flips)) = entering {
                // Apply the boxed flips first (a guard-fallback to a single pivot if a flip target is
                // non-finite — should never fire). Then the residual the pivot must still drive out is
                // `bound_p − x[basis[p]]` against the updated `x_B`.
                #[cfg(feature = "iter-profile")]
                let ip_t = std::time::Instant::now();
                let pivot_only = !self.apply_bound_flips(&flips);
                if self.absorb_standing_active() {
                    // a flipped column's sign condition changed under an unchanged reduced cost
                    for &(j, _) in &flips {
                        self.absorb_standing_push(j);
                    }
                }
                #[cfg(feature = "iter-profile")]
                self.dual
                    .ip_flip_nanos
                    .set(self.dual.ip_flip_nanos.get() + ip_t.elapsed().as_nanos() as u64);
                if !flips.is_empty() && !pivot_only {
                    self.dual.bound_flips += flips.len() as u64;
                    self.dual.bound_flip_steps += 1;
                }
                let bound_p = self.core.nonbasic_value(self.core.basis[p], leave_at);
                let residual = bound_p - self.core.x[self.core.basis[p]];
                // x_B[p] changes by −dir·α_pq·t under a step `t·dir`; solve −dir·α_pq·t = residual.
                let signed = residual / -self.core.alpha_buf[q];
                let dir = if signed >= 0.0 { 1.0 } else { -1.0 };
                (q, dir, signed.abs())
            } else if self.dual.caps.bound_flip_ratio {
                // BFRT enabled but no eligible entering — the dual no-entering signal.
                match self.dual_handle_no_entering(p, leave_at) {
                    Some(status) => return status,
                    None => continue,
                }
            } else {
                // Standard smallest-ratio test (BFRT off) — reads the pivot row back from `alpha_buf`
                // (all immutable borrows of `self`; no clone, so the default path is unchanged).
                let pick =
                    self.dual_ratio_test(leave_at, infeas, &self.core.alpha_buf, &self.dual.dual_d);
                // the relative small-pivot floor (see the BFRT arm above).
                let mut pick = match self.small_pivot_bar(pick.map(|p| p.0), &self.core.alpha_buf) {
                    None => pick,
                    Some(bar) => self.dual_ratio_test_retry(
                        bar,
                        leave_at,
                        infeas,
                        &self.core.alpha_buf,
                        &self.dual.dual_d,
                    ),
                };
                // a pivot below the resolution of its entering column (see the BFRT arm above).
                while let Some(q) = pick.map(|e| e.0)
                    && let Some(bar) = {
                        let scale = self
                            .unresolved_scan_scale(self.core.alpha_buf[q], &self.core.alpha_buf);
                        self.unresolved_pivot_bar(p, q, self.core.alpha_buf[q], scale)
                    }
                {
                    pick = self.dual_ratio_test_retry(
                        bar,
                        leave_at,
                        infeas,
                        &self.core.alpha_buf,
                        &self.dual.dual_d,
                    );
                }
                let Some((q, dir, t)) = pick else {
                    match self.dual_handle_no_entering(p, leave_at) {
                        Some(status) => return status,
                        None => continue,
                    }
                };
                (q, dir, t)
            };

            // 3b. visited-basis cycling detection — the deterministic anti-cycling backstop that
            // perturbation and EXPAND (which only *prevent / resist* cycling) lack. The pivot
            // `(leaving = basis[p], entering = q)` would move the basis *set* to a known hash; XOR the
            // leaving column out and the entering column in (a real basis change — this phase-2 spine
            // takes no bound flips, so every committed step is exactly this swap). If that prospective
            // basis was already visited *and* the previous revisit was on the immediately preceding
            // iteration, we are in a live cycle (the same back-to-back-revisit discriminator HiGHS
            // uses — a lone revisit can be a benign degenerate touch and is tolerated). Break
            // it deterministically: taboo the leaving row so CHUZR must pick a different one, and force a
            // fresh refactorize so the next pass prices on exact factors. The taboo is set *after* the
            // refactorize (which clears the mask) so it survives, and is a one-iteration mask cleared
            // on the next commit below.
            if !self.dual.dual_cycle_taboo.is_empty() {
                let prospective =
                    self.dual.dual_basis_hash ^ column_hash(self.core.basis[p]) ^ column_hash(q);
                if self.dual.dual_visited_bases.contains(&prospective) {
                    let consecutive =
                        self.dual.dual_last_cycle_iter == Some(self.core.iters.wrapping_sub(1));
                    self.dual.dual_last_cycle_iter = Some(self.core.iters);
                    // Only taboo when there is **another** infeasible row to fall back to. Tabooing the
                    // *sole* infeasible row would mask it from the next CHUZR, which would then find no
                    // candidate and (after a fresh recheck) stop with a **false** IterationLimit — the
                    // taboo must never manufacture a termination the un-tabooed solve wouldn't reach. A
                    // confirmed cycle whose only escape row is the one we are leaving cannot be broken
                    // by row-masking anyway; fall through and let the pivot commit (the iteration cap /
                    // Bland are the backstop there). The same row-taboo anti-cycling device HiGHS
                    // runs (Gill, Murray, Saunders & Wright 1989) zeros one row's
                    // infeasibility but its CHUZR still has the rest of the infeasible set to choose
                    // from; this guards the degenerate case where it does not.
                    if consecutive && self.has_alternative_infeasible_row(p) {
                        // Live cycle: refactorize (clears taboos, re-derives the hash, wipes the
                        // visited set), then taboo row `p` so the very next CHUZR cannot re-take the
                        // cycling pivot. No iteration is consumed — re-pick on the fresh, masked basis.
                        // an *uncategorized* refactorize (the `dual_cycle_breaks` event counter
                        // below is a separate metric — it under-counts on the singular early-return, so
                        // the partition uses `other`, not it). Counted before the call so the singular
                        // early-return path still attributes the refactorize it triggered.
                        self.core.other_refactorizes += 1;
                        self.refactorize_basis();
                        if self.core.singular_basis {
                            return Status::IterationLimit; // singular refactorize
                        }
                        self.core.recompute_basic_values();
                        self.dual.dual_cycle_taboo[p] = true;
                        self.dual.dual_cycle_breaks += 1;
                        continue;
                    }
                    // A lone (non-consecutive) revisit, or a confirmed cycle with no fallback row —
                    // recorded above, tolerated. Fall through and commit the pivot as normal.
                }
            }

            // 4. FTRAN the entering column, guard against eta drift, then pivot. `col[p]` is the
            // pivot α_pq; the leaving basic snaps exactly onto `leave_at` in `apply_step`. Snapshot the
            // refactorize count first: if the FTRAN guard (or the post-pivot eta-budget rebuild) rebuilds
            // the basis, `τ`/ρ become images under the *old* B and must not feed the cheap DSE update.
            let refac_before = self.core.refactorizes;
            // Devex: take the exact reference-framework weight of the pivotal row from the row
            // still in `alpha_buf`, while the basis — and therefore which of its entries are nonbasic —
            // is still the pre-pivot one. Costs one walk of that row's support and no solve. Compiled
            // out of every non-Devex arm; reached in a steepest-edge build only after the
            // affordability switch has latched.
            if self.devex_pricing_active() {
                self.devex_capture_pivotal_weight();
            }
            // path trace: the entering's reduced cost as the ratio test read it (before the
            // wrong-sign shift below zeroes it), and its seat.
            #[cfg(feature = "iter-profile")]
            let trace_dq = self.dual.dual_d[q];
            #[cfg(feature = "iter-profile")]
            let trace_at = self.core.status[q];
            // a wrong-signed entering reduced cost is a zero dual step plus a cost shift —
            // never a backwards fold through `delta = d̄_q / α_pq` (see the method).
            if self.dual.dual_d_valid {
                self.dual_shift_wrong_signed_entering(q);
            }
            // LANE-2: direct per-pivot entering-column FTRAN wall — the genuine `col = B⁻¹ a_q`
            // solve the greenbea ON decomposition put at ~13% of wall. Sized here to compare per-op vs
            // HiGHS's own per-solve FTRAN timing counter.
            #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
            let ent_t0 = std::time::Instant::now();
            let col = self.core.ftran_col(q);
            #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
            {
                self.core.entering_ftran_nanos += ent_t0.elapsed().as_nanos() as u64;
                self.core.entering_ftran_calls += 1;
            }
            // col_aq-class probe: result density + input nnz of the entering-column FTRAN —
            // sizes the per-class hyper-sparse routing lever. The O(m) support scan compiles out
            // with the feature (probe-only; never ships in a default build).
            #[cfg(feature = "ftran-profile")]
            {
                let support = col.iter().filter(|&&v| v != 0.0).count();
                let dens = support as f64 / self.core.m as f64;
                let bucket = ((dens / 0.05) as usize).min(19);
                self.core.col_ftran_result_hist[bucket] += 1;
                if dens < crate::lp::basis::K_HYPER_FTRAN {
                    self.core.col_ftran_below_k += 1;
                }
                self.core.col_ftran_input_nnz += self.core.col_csc.col_len(q) as u64;
                self.core
                    .col_ftran_seq
                    .push((self.core.col_csc.col_len(q) as u32, support as u32));
            }
            // trace: small pivots (the singular-basis suspects) — the row pivot `α_pq` the
            // ratio test chose and the column pivot the FTRAN produced, plus the entering's
            // reduced cost and seat.
            #[cfg(feature = "iter-profile")]
            {
                use std::sync::OnceLock;
                static ON: OnceLock<bool> = OnceLock::new();
                if *ON.get_or_init(|| std::env::var_os("EINHEIT_ITER_TRACE").is_some())
                    && (col[p].abs() < 1e-4 || self.core.alpha_buf[q].abs() < 1e-4)
                {
                    eprintln!(
                        "small.pivot iter={} p={p} q={q} alpha_row={:.3e} alpha_col={:.3e} d_q={:.3e} at={:?} t={t:.3e} dir={dir}",
                        self.core.iters,
                        self.core.alpha_buf[q],
                        col[p],
                        self.dual.dual_d[q],
                        self.core.status[q]
                    );
                }
            }
            let repairs_before = self.core.singular_repairs;
            let col = self.dual_drift_guard(p, q, col);
            if self.core.singular_basis {
                return Status::IterationLimit; // mid-solve singular refactorize
            }
            // The cross-check's rebuild was singular and repaired: the repair seated logicals in
            // place of dependent columns, so the basis this iteration chose its leaving row `p`,
            // entering column `q` and step `t` in is gone, and the re-solved column's entry in
            // row `p` can be exactly zero. The choice is dropped and made again on the repaired
            // basis, with the reduced costs recomputed from it (the primal loop's guard for the
            // same case re-enters phase 1).
            if self.core.singular_repairs != repairs_before {
                self.core.recycle_col(col);
                self.dual.dual_d_valid = false;
                self.dual.stale_after_repair += 1;
                continue;
            }
            // sustain, case A: the drift guard just replaced the factor `τ` was formed under
            // with a fresh factorization of the SAME basis `B`. `ρ` (rho_buf) is still `B`-valid
            // pre-pivot, so re-form `τ = B⁻¹ρ` against the fresh factor — one FTRAN — and the
            // rank-1 sweep below runs with trustworthy inputs instead of being skipped.
            if self.dual.dse_sustain_active && self.core.refactorizes != refac_before {
                self.dse_form_tau();
            }
            let leaving_var = self.core.basis[p];
            // LANE-1 probe: count degenerate dual steps (zero dual-objective progress) — sizes
            // how much of the synthetic phase-1 subproblem is a degeneracy grind vs real progress.
            #[cfg(feature = "phase1-probe")]
            if t <= 1e-12 {
                PROBE_DEGEN_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "iter-profile")]
            let ip_t = std::time::Instant::now();
            let committed = self.apply_step(q, dir, t, &col, Some((p, col[p], leave_at)));
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_pivot_nanos
                .set(self.dual.ip_pivot_nanos.get() + ip_t.elapsed().as_nanos() as u64);
            if !committed {
                return Status::Optimal;
            }
            if self.core.singular_basis {
                // Mid-step singular refactorize inside `apply_step`: the factorization is a
                // partially-built carcass, so any post-pivot work touching it would walk garbage
                // structure. Exit here exactly as the loop top would — the loop-top guard alone is
                // too late for this path.
                return Status::IterationLimit;
            }
            // degeneracy characterization: a dual pivot's objective progress is `|d̄_q| · t`,
            // so record the two independent ways it can be zero. `d̄_q` is read *before* the
            // reduced-cost fold below, so it is the same value the ratio test chose `q` on. Both
            // reads are O(1) on values already in hand — no scan — and counted after the commit so
            // the denominator is exactly `core.iters`, which `apply_step` just advanced. Both use
            // the solver's own `feasibility_tol` as the bar rather than a probe-local epsilon: it is
            // what this solve already treats as zero, on the same vector the ratio test read.
            #[cfg(feature = "stats")]
            {
                let tol = self.core.opts.feasibility_tol;
                if self.dual.dual_d[q].abs() <= tol {
                    self.dual.degenerate_dual_pivots += 1;
                }
                if t <= tol {
                    self.dual.zero_primal_step_pivots += 1;
                }
            }
            // fold the pivot into the maintained reduced costs from the pivotal row still in
            // `alpha_buf`. Skipped if a mid-step refactorize (drift guard / eta budget) already
            // invalidated them — the loop top recomputes.
            if self.dual.dual_d_valid {
                #[cfg(feature = "iter-profile")]
                let ip_t = std::time::Instant::now();
                let absorbing = self.core.opts.dual.absorb_crossings
                    && (self.core.opts.dual.absorb_gate == AbsorbGate::Always
                        || self.dual.absorb_armed);
                self.dual_update_reduced_costs(q, leaving_var, absorbing);
                if absorbing {
                    self.dual_absorb_crossings(q, leaving_var);
                }
                #[cfg(feature = "iter-profile")]
                self.dual
                    .ip_upd_duals_nanos
                    .set(self.dual.ip_upd_duals_nanos.get() + ip_t.elapsed().as_nanos() as u64);
            }
            // No pricer notify: the dual loop never reads the primal pricer
            // (`dual_choose_leaving` is Dantzig-by-infeasibility, the ratio test consults nothing,
            // and DSE lives on `EdgeWeightMode` with its own recurrence below — not the
            // `Pricing` trait), and the only later consumer — the phase-1-shift cleanup
            // [`phase2`](Self::phase2) — resets the Devex reference frame on entry, discarding any
            // weights maintained here. The notify cost one extra BTRAN + pivot-row projection per
            // dual pivot (~14.6 % of the dual greenbea wall) feeding state with no reader. NOT
            // bit-for-bit: the removed BTRAN also fed the result-density EWMA, so the sparse/dense
            // kernel gate can flip at different pivots and hyper-sparse instances may take a
            // slightly different — equally valid — pivot path; dense-ρ instances are bit-identical.
            // 5. Edge-weight update. Under Devex that is the reference-framework `max`
            // recurrence plus the staleness test — no refactorize guard, because every input belongs
            // to the pre-pivot basis and was produced by the factor this pivot itself used. The arm is
            // selected by the pricer's capability plus the abandonment latch, so a Dantzig solve
            // and an unarmed steepest-edge solve pay only a never-taken flag read.
            if self.dual.pricer.is_some() {
                let refactorized = self.core.refactorizes != refac_before;
                self.interface_update(p, &col, refactorized);
            }
            if self.devex_pricing_active() {
                #[cfg(feature = "iter-profile")]
                let ip_t = std::time::Instant::now();
                self.devex_update(p, &col);
                // The same profile leg as the DSE recurrence — they are the same phase of the
                // iteration, and sharing the leg is what makes the two pricers comparable in the table.
                #[cfg(feature = "iter-profile")]
                self.dual
                    .ip_dse_nanos
                    .set(self.dual.ip_dse_nanos.get() + ip_t.elapsed().as_nanos() as u64);
            } else if !self.dual.dse_weight.is_empty() {
                // The DSE rank-1 Forrest–Goldfarb sweep. The leaving weight `w[p]` was already
                // CHUZR-validated against the exact `ρᵀρ` at selection, so the recurrence consumes it
                // directly. If a refactorize fired between forming `τ` and here, the sweep is skipped
                // (`τ` may be from a drifted factor) — only `w[p]` is set. No-op under Dantzig.
                let refactorized = self.core.refactorizes != refac_before;
                // sustain: don't skip the sweep on benign rebuilds. A pre-pivot drift
                // rebuild re-formed `τ` above (case A); a post-pivot *eta-budget* rebuild (case B)
                // is representational — the factor that produced `col`/`τ` was healthy, so the
                // pre-rebuild values remain the recurrence's correct inputs. A *rejected* FT
                // update, however, is a numerical red flag on this very pivot (measured: sweeping
                // across csched007-ON's rejection rebuilds injected garbage weights → a
                // rebuild/recompute storm), so those keep the carry's skip.
                let skip_sweep =
                    refactorized && (!self.dual.dse_sustain_active || self.dual.ft_update_rejected);
                if refactorized && !skip_sweep {
                    // Sustain change *a* fired: the sweep ran across a rebuild the carry skips —
                    // the cert's non-vacuity observable for the sweep half of the lever.
                    self.dual.dse_refactor_sweeps += 1;
                }
                #[cfg(feature = "iter-profile")]
                let ip_t = std::time::Instant::now();
                self.dse_update(p, &col, skip_sweep);
                #[cfg(feature = "iter-profile")]
                self.dual
                    .ip_dse_nanos
                    .set(self.dual.ip_dse_nanos.get() + ip_t.elapsed().as_nanos() as u64);
                // weight-rot guard. The refactorize layer (3) is handled in `refactorize_basis`; here
                // we apply the per-pivot layers: the explicit fixed-interval probe
                // (`dse.recompute_interval`, the measurement seam) and/or the smart trigger
                // (`dse.smart_refresh` — divergence-ratio>9 OR the periodic floor). A recompute
                // discards the Forrest–Goldfarb round-off before it forces the CHUZR re-choose storm.
                let it = self.core.iters + 1;
                let interval_due = self
                    .core
                    .opts
                    .dual
                    .dse
                    .recompute_interval
                    .is_some_and(|n| n > 0 && it.is_multiple_of(n));
                let smart_due = self.core.opts.dual.dse.smart_refresh
                    && (self.dual.dse_max_divergence
                        > self.core
                            .opts
                            .dual
                            .dse
                            .divergence_max
                            .unwrap_or(DSE_DIVERGENCE_RATIO_MAX)
                        // sustain: the periodic floor is off (with layer 3 gone,
                        // `last_dse_recompute_iter` never advances — the floor would re-instate
                        // the storm every ~250 pivots); divergence>9 is the only reset.
                        || (!self.dual.dse_sustain_active
                            && it.saturating_sub(self.dual.last_dse_recompute_iter)
                                >= self.dse_recompute_period()));
                // Skip if a refactorize already fired this pivot — under the carry, layer 3
                // refreshed the weights exactly there, so a second recompute is wasted work.
                // Under sustain layer 3 never runs, so the divergence net must fire regardless.
                if (interval_due || smart_due) && (!refactorized || self.dual.dse_sustain_active) {
                    #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
                    let rc_t0 = std::time::Instant::now();
                    let batched = self.recompute_dse_weights();
                    #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
                    {
                        let dt = rc_t0.elapsed().as_nanos() as u64;
                        self.dual.dse_recompute_nanos += dt;
                        // The per-sample histogram allocates; keep it to `ftran-profile` so the
                        // `iter-profile` leg table stays a fair comparison against its other legs.
                        #[cfg(feature = "ftran-profile")]
                        self.dual.dse_recompute_samples.push(dt);
                    }
                    self.dual.dse_recomputes += 1;
                    self.dual.dse_batched_recomputes += u64::from(batched);
                    self.dual.last_dse_recompute_iter = it;
                }
                // DSE abandonment. Asked once per pivot, and asked HERE — after the pivot's own
                // steepest-edge update has completed, the same point HiGHS's own per-iteration
                // bookkeeping asks it.
                // The pivot that detects an unaffordable DSE is still a DSE pivot; the framework is
                // built at the end of it, so the *next* pivot is cleanly a Devex pivot with nothing
                // half-applied across the boundary. `dse_abandon_armed` is only ever true under
                // steepest-edge, and the capability test keeps the other pricers from reaching it.
                if self.dual.caps.steepest_edge
                    && self.dual.dse_abandon_armed
                    && !self.dual.dse_abandoned
                {
                    self.dse_abandon_check();
                }
                // The warm child's τ-cost guard, asked at the same point for the same reason. It
                // never switches the pricer here: it trips, and the loop exits at its next top.
                if self.dual.caps.steepest_edge
                    && self.dual.reopt_tau_guard_armed
                    && !self.dual.reopt_tau_guard_tripped
                {
                    self.reopt_tau_guard_check();
                }
            }
            // A pivot changed the basis and added an eta: the factors are no longer fresh, and any
            // taboo earned on the prior basis no longer applies. Both are reset here, the single
            // post-pivot point, so the no-entering branch always sees an accurate `dual_fresh_factors`.
            self.dual.dual_fresh_factors = false;
            self.dual
                .dual_taboo_rows
                .iter_mut()
                .for_each(|t| *t = false);
            // maintain the basis-set hash and record the landed basis as visited. If a from-scratch
            // refactorize fired anywhere in the pivot (drift guard or eta budget), `refactorize_basis`
            // already re-derived the hash from the new `self.core.basis` — skip the incremental update;
            // otherwise XOR the leaving column out and the entering column in (the swap `apply_step`
            // just made). Then insert the new hash into the visited set and clear the one-iteration
            // cycle-taboo mask, the same point HiGHS clears its own after the basis change commits.
            if !self.dual.dual_cycle_taboo.is_empty() {
                let refactorized = self.core.refactorizes != refac_before;
                if !refactorized {
                    self.dual.dual_basis_hash ^= column_hash(leaving_var) ^ column_hash(q);
                }
                self.dual
                    .dual_visited_bases
                    .insert(self.dual.dual_basis_hash);
                self.dual
                    .dual_cycle_taboo
                    .iter_mut()
                    .for_each(|t| *t = false);
            }
            self.core.recycle_col(col); // hand the entering column back to the pool
            self.core.iters += 1;
            self.core.stall_since_commit = 0; // progress resets the stall
            // pace check: while the abandon window is armed, judge the post-handoff
            // loop's pace and trip the cap early when it cannot finish inside the window. Tripping
            // shrinks the cap to the current iteration, so the loop top's resource check exits and
            // the existing dispatch falls back to cost-shift — no second mechanism.
            if self.core.opts.phase1_pace_check
                && let Some(cap) = self.dual.bound_flip_handoff_cap
            {
                // seam: the gate substitutes tiny constants so the trip is reachable on a
                // ~55-pivot CI fixture; production always takes the consts (seam `None`).
                let (period, warmup, window) = self.core.opts.debug.pace_check_consts.unwrap_or((
                    PACE_CHECK_PERIOD,
                    PACE_CHECK_WARMUP,
                    PACE_CHECK_WINDOW,
                ));
                let elapsed = self.core.iters - self.dual.pace_armed_at;
                if elapsed.is_multiple_of(period) {
                    let tol = self.core.opts.feasibility_tol;
                    let mut pinf_n: u32 = 0;
                    for &k in &self.core.basis {
                        let v = self.core.x[k];
                        if self.core.lo[k] - v > tol || v - self.core.hi[k] > tol {
                            pinf_n += 1;
                        }
                    }
                    self.dual.pace_samples.push(pinf_n);
                    // peak tracking: the injection is over once the census stops rising.
                    if pinf_n > self.dual.pace_peak {
                        self.dual.pace_peak = pinf_n;
                        self.dual.pace_peak_at = elapsed;
                    }
                    let (window, judged) = if self.core.opts.phase1_pace_peak_arming {
                        let w = if self.core.opts.debug.pace_check_consts.is_some() {
                            window
                        } else {
                            PACE_CHECK_WINDOW_PEAK
                        };
                        (w, elapsed >= self.dual.pace_peak_at + w)
                    } else {
                        (window, elapsed >= warmup + window)
                    };
                    let window_samples = (window / period) as usize;
                    let n = self.dual.pace_samples.len();
                    // trace: every sample, with the judgement it produced.
                    #[cfg(feature = "iter-profile")]
                    let mut pace_trace_rate = f64::NAN;
                    if judged && n > window_samples {
                        let prev = self.dual.pace_samples[n - 1 - window_samples];
                        let rate = (f64::from(prev) - f64::from(pinf_n)) / window as f64;
                        #[cfg(feature = "iter-profile")]
                        {
                            pace_trace_rate = rate;
                        }
                        let remaining = (cap - self.core.iters.min(cap)) as f64;
                        if rate <= 0.0 || f64::from(pinf_n) / rate > remaining {
                            self.dual.pace_bad_streak += 1;
                            if self.dual.pace_bad_streak >= PACE_CHECK_STREAK {
                                self.dual.bound_flip_handoff_cap = Some(self.core.iters);
                                self.dual.pace_check_trip_iter = elapsed;
                            }
                        } else {
                            self.dual.pace_bad_streak = 0;
                        }
                    }
                    #[cfg(feature = "iter-profile")]
                    {
                        use std::sync::OnceLock;
                        static ON: OnceLock<bool> = OnceLock::new();
                        if *ON.get_or_init(|| std::env::var_os("EINHEIT_ITER_TRACE").is_some()) {
                            let tol = self.core.opts.feasibility_tol;
                            let mut pinf_sum = 0.0f64;
                            for &k in &self.core.basis {
                                let v = self.core.x[k];
                                let viol = (self.core.lo[k] - v).max(v - self.core.hi[k]);
                                if viol > tol {
                                    pinf_sum += viol;
                                }
                            }
                            eprintln!(
                                "pace.sample elapsed={elapsed} iter={} pinf_n={pinf_n} pinf_sum={pinf_sum:.6e} peak={} peak_at={} judged={judged} rate={pace_trace_rate:.6} streak={} cap={cap}",
                                self.core.iters,
                                self.dual.pace_peak,
                                self.dual.pace_peak_at,
                                self.dual.pace_bad_streak
                            );
                        }
                    }
                }
            }
            // path trace: one line per committed dual pivot — iteration and the objective at
            // the working costs (shifted / perturbed as the phase has them). adds the primal-
            // infeasibility census over the basis (count + Σ violation vs the working bounds) — the
            // quantity the dual loop drives out, i.e. the progress axis for the post-handoff
            // converging-vs-grinding read. Compiled out without `iter-profile`; with it, printed only
            // when `EINHEIT_ITER_TRACE` is set (read once).
            #[cfg(feature = "iter-profile")]
            {
                use std::sync::OnceLock;
                static ON: OnceLock<bool> = OnceLock::new();
                if *ON.get_or_init(|| std::env::var_os("EINHEIT_ITER_TRACE").is_some()) {
                    let obj: f64 = self
                        .core
                        .cost
                        .iter()
                        .zip(self.core.x.iter())
                        .map(|(c, x)| c * x)
                        .sum();
                    let tol = self.core.opts.feasibility_tol;
                    let mut pinf_n = 0u64;
                    let mut pinf_sum = 0.0f64;
                    for &k in &self.core.basis {
                        let v = self.core.x[k];
                        let viol = (self.core.lo[k] - v).max(v - self.core.hi[k]);
                        if viol > tol {
                            pinf_n += 1;
                            pinf_sum += viol;
                        }
                    }
                    // the maintained-dual infeasibility census (nonbasic, non-fixed, wrong-signed
                    // past the optimality tolerance) — which pivot manufactures the infeasibilities
                    // the next recompute will flip.
                    let opt = self.core.opts.optimality_tol;
                    let (mut dinf_m, mut dinf_m_max) = (0u64, 0.0f64);
                    for k in 0..self.core.ntot {
                        let VarStatus::Nonbasic(at) = self.core.status[k] else {
                            continue;
                        };
                        if self.core.lo[k] == self.core.hi[k] {
                            continue;
                        }
                        let dk = self.dual.dual_d[k];
                        let inf = match at {
                            NonbasicAt::Lower => -dk,
                            NonbasicAt::Upper => dk,
                            NonbasicAt::Zero => dk.abs(),
                        };
                        if inf > opt {
                            dinf_m += 1;
                            dinf_m_max = dinf_m_max.max(inf);
                        }
                    }
                    eprintln!(
                        "iter.trace iter={} obj={obj:.10e} pinf_n={pinf_n} pinf_sum={pinf_sum:.10e} p={p} q={q} dq={trace_dq:.3e} at={trace_at:?} t={t:.3e} flips={trace_flips} dinf_m={dinf_m} dinf_m_max={dinf_m_max:.3e} alpha={:.3e}",
                        self.core.iters, self.core.alpha_buf[q]
                    );
                }
            }
        }
    }

    /// **safeguard — the dual no-entering branch.** The dual ratio test found no eligible entering
    /// variable for leaving row `p`: the dual step is *suspected* unbounded, so the primal is
    /// *possibly* infeasible. HiGHS never declares from this signal alone; neither do we.
    /// Returns:
    /// - `None` ⇒ the loop should `continue` (the suspicion was resolved without a conclusion — either
    ///   a fresh refactorize to retry on exact data, or row `p` tabooed as spurious);
    /// - `Some(Status::Infeasible)` ⇒ a **verified** Farkas ray (`farkas_ray_is_valid`) certifies the
    ///   primal is infeasible — declare it, with the validated ray seeded for [`finish`].
    ///
    /// Never returns `Unbounded`: a dual no-entering is a *primal-infeasibility* signal, never a
    /// primal-unboundedness one (primal unboundedness is a dual-*infeasibility* condition, caught
    /// earlier in phase 1). The two are not interchangeable.
    pub(super) fn dual_handle_no_entering(
        &mut self,
        p: usize,
        leave_at: NonbasicAt,
    ) -> Option<Status> {
        // Step 1: if the data may be drifted (we have pivoted since the last from-scratch factor),
        // a fresh refactorize can make the spurious no-entering disappear — the basis is fine, the
        // eta chain merely misled the ratio test. Reinvert, resync the basic values, and retry the
        // whole leaving/ratio step on exact data. (`refactorize_basis` sets `dual_fresh_factors` and
        // clears taboos.) No iteration is consumed; the next loop turn re-picks row `p` on fresh data.
        if !self.dual.dual_fresh_factors {
            // uncategorized drift-retry refactorize — count for the choke-point partition.
            self.core.other_refactorizes += 1;
            self.refactorize_basis();
            if self.core.singular_basis {
                // Singular refactorize: cannot reinvert — the loop will see
                // `singular_basis` at its top and exit with `IterationLimit`.
                return Some(Status::IterationLimit);
            }
            self.core.recompute_basic_values();
            return None; // continue: retry on the fresh basis
        }

        // Step 2: still no entering on freshly-factorized, exact data. Reconstruct the Farkas ray
        // `y = sign·B⁻ᵀe_p` and verify it actually certifies primal infeasibility (the box-interval
        // proof — our analog of HiGHS's primal-infeasibility proof).
        let sign = match leave_at {
            NonbasicAt::Lower => 1.0,
            NonbasicAt::Upper => -1.0,
            NonbasicAt::Zero => 1.0,
        };
        let mut e = vec![0.0; self.core.m];
        e[p] = 1.0;
        let mut ray = vec![0.0; self.core.m];
        self.core
            .orchestrator
            .btran(&*self.core.basis_fact, &e, &mut ray);
        for yi in &mut ray {
            *yi *= sign;
        }

        // Certify against the solver's **working** boxes (`self.core.lo`/`self.core.hi`), not `self.core.lp`'s: on
        // the warm path the node's tightened bounds live only in the working arrays, and a node
        // made infeasible by branching alone must certify against *those* bounds — validating against
        // the immutable root `lp` would reject a genuine node certificate and stall into a false
        // `IterationLimit`. Cold-path bounds are copied from `lp`, so this is unchanged there.
        let valid = farkas_ray_certifies(
            self.core.lp,
            &ray,
            self.core.opts.feasibility_tol,
            &self.core.lo[..self.core.n],
            &self.core.hi[..self.core.n],
            &self.core.lo[self.core.n..],
            &self.core.hi[self.core.n..],
        );
        if valid {
            // Verified: the primal genuinely has no feasible point. Declare, seeding the ray for
            // `finish` (which reconstructs it identically — one BTRAN, the lazy path).
            self.dual.farkas_seed = Some((p, sign));
            Some(Status::Infeasible)
        } else {
            // Spurious: the "proof" does not prove out (the bogus-ray case — DSE `greenbea`). Taboo
            // row `p` so it is not re-picked, and continue solving on a different infeasible row.
            self.dual.dual_taboo_rows[p] = true;
            None // continue
        }
    }

    /// **safeguard — no leaving candidate.** [`dual_choose_leaving`] found no (non-tabooed)
    /// infeasible row. Decide what that means without ever declaring Optimal on an infeasible point:
    /// - genuinely primal feasible ⇒ `Some(Status::Optimal)` (the common, benign case);
    /// - infeasible but masked by taboos, on possibly-drifted data ⇒ refactorize + clear taboos, then
    ///   `None` (re-pick on fresh data — a transient taboo/drift dissolves here);
    /// - infeasible and still masked **after** a fresh refactorize ⇒ every infeasible row's ray failed
    ///   the proof on exact data and none had an entering: the dual cannot make honest progress ⇒
    ///   `Some(Status::IterationLimit)` (never a false Optimal, never a false Infeasible).
    fn dual_recheck_feasibility(&mut self) -> Option<Status> {
        // Judged on the SETTLED point — recomputed and refined, the point the final audit reads —
        // never on the values the pivots maintained. After a pivot on a tiny `α` the eta-updated
        // factorization can carry an error far above the feasibility tolerance (noswot, a warm
        // child: a basic logical maintained inside its box sat `1.5e-4` outside it once refined),
        // and a loop that concludes on the maintained values hands the audit a point it rejects.
        // Paid once per no-candidate event, never per pivot.
        self.core.settle_basic_values();
        if self.primal_infeasibility() <= 0.0 {
            return Some(Status::Optimal); // feasible + dual-feasible ⇒ optimal
        }
        // a no-candidate CHUZR must never be caused by a *cycle* taboo masking the last infeasible
        // row — that would be a false IterationLimit (the un-tabooed solve still has a move). Drop the
        // one-iteration cycle mask before re-deciding so the recheck assesses the true infeasible set.
        // (The taboo's job is to deflect the *next* pivot, not to permanently hide a row; once CHUZR has
        // already found nothing, the deflection is spent.)
        let had_cycle_taboo = self.dual.dual_cycle_taboo.iter().any(|&t| t);
        if had_cycle_taboo {
            self.dual
                .dual_cycle_taboo
                .iter_mut()
                .for_each(|t| *t = false);
            return None; // continue: re-pick with the cycle mask lifted (the row is still infeasible)
        }
        // Still infeasible, but no non-tabooed leaving row. If the data may be drifted or taboos are
        // masking the only infeasible rows, a fresh refactorize (which clears taboos) lets us re-pick.
        if !self.dual.dual_fresh_factors {
            // uncategorized drift/taboo-clear retry refactorize — count for the partition.
            self.core.other_refactorizes += 1;
            self.refactorize_basis();
            if self.core.singular_basis {
                // Singular refactorize: cannot reinvert — exit gracefully.
                return Some(Status::IterationLimit);
            }
            self.core.recompute_basic_values();
            return None; // continue: re-pick on the fresh, un-tabooed basis
        }
        // Fresh data, infeasible, yet every infeasible row is tabooed (each gave a bogus ray AND had no
        // entering): no honest dual move remains *under the current admission rules*. Before
        // stopping, spend the one relaxation the floor allows.
        //
        // The relative small-pivot floor refuses a chosen pivot below `rel · max|α_p·|`. On a row
        // whose only eligible entries are that small, the refusal reads downstream as "no
        // entering", which sends the row through the Farkas check, which fails, which taboos it —
        // so a numerical safeguard can taboo every infeasible row and leave nothing to pivot on.
        // The taboos are evidence gathered under that regime and do not survive it, so they are
        // cleared with it.
        //
        // Reaching here means the alternative is stopping with no answer at all, so this cannot
        // cost a conclusion: it either finds one or arrives back here with the latch spent. The
        // iteration and time caps bound whatever follows.
        if self.core.opts.dual.ratio.small_pivot_rel.is_some()
            && !self.dual.small_pivot_relaxed.replace(true)
        {
            self.dual
                .dual_taboo_rows
                .iter_mut()
                .for_each(|t| *t = false);
            return None; // continue: re-pick with every pivot admissible
        }
        Some(Status::IterationLimit)
    }

    /// Choose the leaving basic variable for a dual pivot. Returns the basis row `p`, the bound it
    /// must snap to ([`NonbasicAt::Lower`] if below its lower bound, [`NonbasicAt::Upper`] if above its
    /// upper), and the **signed** infeasibility `Δ = bound − x_p` (how far and which way the leaving
    /// variable must move). `None` when every (non-tabooed) basic variable is within `feasibility_tol`
    /// of its box — primal feasible, so the dual is done.
    ///
    /// The selection metric depends on [`Options::edge_weight`]:
    /// - [`EdgeWeightMode::DualDantzig`] — the **most primal-infeasible** row (raw `|Δ|`). Cheap, the
    ///   spine's rule.
    /// - [`EdgeWeightMode::DualSteepestEdge`] — the row maximizing `Δ² / wᵢ`, where `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`
    ///   is the reference edge weight: infeasibility **per unit edge norm**, the dual steepest-edge
    ///   rule. Fewer pivots on hard models. Picking the score as `Δ²/wᵢ` (not `|Δ|/√wᵢ`) keeps the
    ///   comparison division-and-multiply-only — no per-row `sqrt`.
    ///
    /// Both gate a row on its raw violation exceeding `feasibility_tol`, so the candidate set is
    /// identical; only the tiebreak/preference among infeasible rows differs.
    ///
    /// **safeguard:** rows in [`dual_taboo_rows`](DualSimplex::dual_taboo_rows) are skipped — a row whose
    /// no-entering Farkas ray failed the infeasibility proof on the current fresh basis is not re-picked
    /// (the same taboo HiGHS keeps for a failed proof), so the solve continues on a different infeasible row.
    ///
    /// Whether row `i` is currently cycle-tabooed by the visited-basis detector. `false` off
    /// the dual path (the mask is empty), so CHUZR's skip check is panic-free everywhere.
    // - [`EdgeWeightMode::DualSteepestEdge`] — the row maximizing `Δ² / wᵢ`, where
    //   `wᵢ ≈ ‖B⁻ᵀeᵢ‖²` is the reference edge weight: infeasibility **per unit edge norm**, the dual
    //   steepest-edge rule. Fewer pivots on the hard tier. Picking the score as
    //   `Δ²/wᵢ` (not `|Δ|/√wᵢ`) keeps the comparison division-and-multiply-only — no per-row `sqrt`.
    #[inline]
    pub(super) fn dual_cycle_tabooed(&self, i: usize) -> bool {
        self.dual.dual_cycle_taboo.get(i).copied().unwrap_or(false)
    }

    /// Whether some infeasible basic row **other than `except`** exists that the visited-basis
    /// taboo could fall back to (skipping rows already- or cycle-tabooed). Used to refuse a
    /// cycle-taboo that would mask the *only* remaining infeasible row — which would manufacture a false
    /// `IterationLimit` (the un-tabooed solve would not stop there). A plain scan against the same
    /// violation bar CHUZR uses; cheap relative to the per-pivot BTRAN/FTRAN.
    fn has_alternative_infeasible_row(&self, except: usize) -> bool {
        let feas = self.core.opts.feasibility_tol;
        (0..self.core.m).any(|i| {
            if i == except || self.dual.dual_taboo_rows[i] || self.dual_cycle_tabooed(i) {
                return false;
            }
            let b = self.core.basis[i];
            let x = self.core.x[b];
            self.core.lo[b] - x > feas || x - self.core.hi[b] > feas
        })
    }

    /// **backstop:** rows in [`dual_cycle_taboo`](DualSimplex::dual_cycle_taboo) are skipped too — the
    /// visited-basis detector flagged that row's pivot as closing a live cycle, so it is masked for one
    /// CHUZR pass to force a different leaving choice.
    /// Returns the chosen `(row, snap-bound, Δ)` plus a `pe_overrode` flag: `true` when the
    /// positive-edge compatibility preference picked a **different** row than the plain base-pricer
    /// (Dantzig/DSE) max would have — the non-vacuity signal the validated wrapper folds into
    /// [`positive_edge_overrides`](DualSimplex::positive_edge_overrides). `false` whenever positive-edge is
    /// off, in the Bland path, or the compatible preference coincided with the base max.
    pub(super) fn dual_choose_leaving(&mut self) -> Option<(usize, NonbasicAt, f64, bool)> {
        // A pricer that is not one of the loop's own chooses through its interface; under dual
        // Bland the loop's lowest-index rule below owns the choice.
        if self.dual.pricer.is_some() && !self.dual_bland_active() {
            // an interface pricer's choice is counted as the sweep it replaces.
            self.core.charge(self.core.m);
            return self.interface_choose_leaving();
        }
        // The index-driven arm (HiGHS's maintained candidate set shape) — scan the maintained
        // candidate set instead of all `m` rows. Byte-identical to the sweep: members re-check
        // the sweep's exact predicate on the same floats in ascending order (non-members would
        // `continue` in the sweep), so the candidate sequence — and the strict-`>` argmax pick —
        // is the same. Default off (`Options::slipstream_candidate_set`); the sweep below is the carry.
        // the merit-cutoff list (HiGHS's shape on large models): a short list of the rows
        // whose merit reaches a cutoff, maintained `O(touched)`, rebuilt from all rows when it
        // runs out. Byte-identical to the sweep by the invariant `chuzr_list_scan` states; the
        // debug build re-derives the sweep's pick beside every list pick. Default off
        // (`Options::row_choice_cutoff_list`).
        if self.dual.chuzr_list_enabled {
            let pe_psi = if self.dual.positive_edge_compatible.is_empty() {
                None
            } else {
                let psi = self
                    .core
                    .opts
                    .dual
                    .positive_edge
                    .psi
                    .unwrap_or(POSITIVE_EDGE_DEFAULT_PSI);
                (psi < 1.0).then_some(psi)
            };
            if self.dual.chuzr_set_epoch != self.core.xb_epoch
                || self.dual.chuzr_list_weights_epoch != self.dual.chuzr_weights_epoch
            {
                #[cfg(feature = "iter-profile")]
                let ipr_t0 = std::time::Instant::now();
                if self.core.opts.row_choice_lean_list
                    && self.dual.chuzr_cutoff > 0.0
                    && !self.dual.chuzr_list_dense
                {
                    self.chuzr_list_refresh(pe_psi);
                } else {
                    self.chuzr_list_rebuild(pe_psi);
                }
                #[cfg(feature = "iter-profile")]
                self.dual.ip_chuzr_rebuild_nanos.set(
                    self.dual.ip_chuzr_rebuild_nanos.get() + ipr_t0.elapsed().as_nanos() as u64,
                );
            }
            if !self.dual_bland_active() {
                let dse = !self.dual.dse_weight.is_empty();
                if let Some((best, comp)) = self.chuzr_list_scan(dse, pe_psi) {
                    self.dual.chuzr_list_scans += 1;
                    #[cfg(debug_assertions)]
                    {
                        // The differential: the sweep's own pick over every row, on the same
                        // cache and weights, must be the list's — row and score.
                        let viol = &self.dual.chuzr_viol[..self.core.m];
                        let (sb, sc) = match (dse, pe_psi.is_some()) {
                            (true, true) => Self::maintained_scan::<true, true>(
                                viol,
                                &self.dual.dse_weight[..self.core.m],
                                &self.dual.positive_edge_compatible[..self.core.m],
                            ),
                            (true, false) => Self::maintained_scan::<true, false>(
                                viol,
                                &self.dual.dse_weight[..self.core.m],
                                &[],
                            ),
                            (false, true) => Self::maintained_scan::<false, true>(
                                viol,
                                &[],
                                &self.dual.positive_edge_compatible[..self.core.m],
                            ),
                            (false, false) => Self::maintained_scan::<false, false>(viol, &[], &[]),
                        };
                        debug_assert_eq!(
                            best.map(|(i, s)| (i, s.to_bits())),
                            sb.map(|(i, s)| (i, s.to_bits())),
                            "merit-cutoff list: the list's argmax diverged from the sweep's (cutoff {})",
                            self.dual.chuzr_cutoff
                        );
                        // The compatible argmax is compared through the decision it feeds: the
                        // list holds the compatible rows down to `psi · cutoff`, so its
                        // compatible best is the sweep's whenever the sweep's clears `psi · best`
                        // — and when it does not, neither is picked and the two may differ.
                        let decide = |b: ScanBest, c: ScanBest| -> Option<usize> {
                            match (pe_psi, c) {
                                (Some(psi), Some((ci, cs)))
                                    if cs >= psi * b.map_or(0.0, |(_, s)| s) =>
                                {
                                    Some(ci)
                                }
                                _ => b.map(|(i, _)| i),
                            }
                        };
                        debug_assert_eq!(
                            decide(best, comp),
                            decide(sb, sc),
                            "merit-cutoff list: the list's pick diverged from the sweep's (cutoff {}, \
                             list comp {:?}, sweep comp {:?})",
                            self.dual.chuzr_cutoff,
                            comp,
                            sc
                        );
                    }
                    return self.chuzr_finish(best, comp, pe_psi);
                }
            }
            // Dense for this rebuild, or Bland: the maintained sweep (the epoch it shares with
            // the list is stamped by the rebuild above, and its Bland case is the gather sweep).
            // Either reads every row.
            self.core.charge(self.core.m);
            if self.dual.chuzr_sweep_maintained {
                self.dual.chuzr_maintained_scans += 1;
                #[cfg(feature = "iter-profile")]
                let ipm_t0 = std::time::Instant::now();
                let picked = self.dual_choose_leaving_maintained();
                #[cfg(feature = "iter-profile")]
                self.dual
                    .ip_chuzr_maint_nanos
                    .set(self.dual.ip_chuzr_maint_nanos.get() + ipm_t0.elapsed().as_nanos() as u64);
                return picked;
            }
            return self.dual_choose_leaving_sweep();
        }
        if self.dual.chuzr_set_enabled {
            if self.dual.chuzr_set_epoch != self.core.xb_epoch {
                // the rebuild notes every row.
                self.core.charge(self.core.m);
                self.chuzr_set_rebuild();
            }
            self.dual.chuzr_set_scans += 1;
            let picked = self.dual_choose_leaving_from_set();
            // Differential net (debug builds, suite-wide): the post-scan set must still contain
            // every genuinely infeasible row — a missed touch site fails here, at the step it
            // happens, not as a silent wrong pick.
            #[cfg(debug_assertions)]
            {
                let feas = self.core.opts.feasibility_tol;
                for i in 0..self.core.m {
                    let b = self.core.basis[i];
                    let x = self.core.x[b];
                    if self.core.lo[b] - x > feas || x - self.core.hi[b] > feas {
                        debug_assert!(
                            self.dual.chuzr_bits[i >> 6] & (1u64 << (i & 63)) != 0,
                            "superset invariant violated: infeasible row {i} not in the \
                             CHUZR candidate set (a missed x_B touch site)"
                        );
                    }
                }
            }
            return picked;
        }
        // the maintained full-scan sweep: the same `0..m` walk as the gather sweep below,
        // reading the violation cache beside the edge weight instead of gathering
        // `basis/x/lo/hi` per row, with the taboo masks hoisted onto the winner. Byte-identical
        // by the set arm's argument (one cached signed gap reproduces the sweep's exact triple).
        if self.dual.chuzr_sweep_maintained {
            if self.dual.chuzr_set_epoch != self.core.xb_epoch {
                self.core.charge(self.core.m);
                self.chuzr_set_rebuild();
            }
            self.dual.chuzr_maintained_scans += 1;
            // the scan reads every row.
            self.core.charge(self.core.m);
            // Differential net (debug builds, suite-wide): every row's cached gap must equal
            // the fresh derivation to the bit — a missed `x_B`/frame touch site fails here, at
            // the step it happens, not as a silent wrong pick. Stronger than the set arm's
            // superset check: the sweep reads every row, so every row is checked.
            #[cfg(debug_assertions)]
            {
                let feas = self.core.opts.feasibility_tol;
                for i in 0..self.core.m {
                    let b = self.core.basis[i];
                    let x = self.core.x[b];
                    let below = self.core.lo[b] - x;
                    let above = x - self.core.hi[b];
                    let fresh = if below > feas {
                        self.core.lo[b] - x
                    } else if above > feas {
                        self.core.hi[b] - x
                    } else {
                        0.0
                    };
                    debug_assert!(
                        fresh.to_bits() == self.dual.chuzr_viol[i].to_bits(),
                        "maintained CHUZR sweep: cached gap for row {i} is stale ({} vs fresh {fresh}) \
                         — a missed x_B / bound touch site",
                        self.dual.chuzr_viol[i]
                    );
                }
            }
            #[cfg(feature = "iter-profile")]
            let ipm_t0 = std::time::Instant::now();
            let picked = self.dual_choose_leaving_maintained();
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_maint_nanos
                .set(self.dual.ip_chuzr_maint_nanos.get() + ipm_t0.elapsed().as_nanos() as u64);
            return picked;
        }
        // the gather sweep reads every row.
        self.core.charge(self.core.m);
        self.dual_choose_leaving_sweep()
    }

    /// **the maintained full-scan CHUZR** ([`ChuzrSweep::Maintained`](super::ChuzrSweep::Maintained)):
    /// `max_i chuzr_viol[i]² / wᵢ` over `0..m` as one pass over two sequential arrays (three with
    /// the positive-edge compatibility mask), no per-row gathers and no per-row mask reads.
    ///
    /// **Why the hoisted taboo test is exact.** The gather sweep is the strict-`>` argmax over the
    /// *unmasked* rows. This scan takes the argmax over *all* rows; if that winner is unmasked, its
    /// score is the maximum over the unmasked rows too, and no earlier index reaches that score
    /// (strict `>` would have kept it), so it is the same first-index pick. The same holds for the
    /// best *compatible* row the positive-edge preference tracks, and the preference then compares
    /// the same two scores. Only when a winner IS masked can the two scans differ — that case falls
    /// back to the per-row-checked scan, whose semantics are the reference by definition. Bland's
    /// rule (lowest-index, per-row masked) takes the per-row scan outright: it is rare and its
    /// contract is order, not score.
    // **Why the hoisted taboo test is exact.** The gather sweep is the strict-`>` argmax over the
    // *unmasked* rows. This scan takes the argmax over *all* rows; if that winner is unmasked,
    // its score is the maximum over the unmasked rows too, and no earlier index reaches that
    // score (strict `>` would have kept it), so it is the same first-index pick. The same holds
    // for the best *compatible* row the positive-edge preference tracks, and the preference then
    // compares the same two scores. Only when a winner IS masked can the two scans differ — that
    // case falls back to the per-row-checked scan, whose semantics are the carry's by definition.
    // Bland's rule (lowest-index, per-row masked) takes the carry's scan outright: it is rare and
    // its contract is order, not score.
    fn dual_choose_leaving_maintained(&mut self) -> Option<(usize, NonbasicAt, f64, bool)> {
        if self.dual_bland_active() {
            return self.dual_choose_leaving_sweep();
        }
        let pe_psi = if self.dual.positive_edge_compatible.is_empty() {
            None
        } else {
            let psi = self
                .core
                .opts
                .dual
                .positive_edge
                .psi
                .unwrap_or(POSITIVE_EDGE_DEFAULT_PSI);
            (psi < 1.0).then_some(psi)
        };
        let dse = !self.dual.dse_weight.is_empty();
        let viol = &self.dual.chuzr_viol[..self.core.m];
        // Four static shapes (DSE × positive-edge) so the hot loop carries no per-row branch on
        // either mode; each is the sweep's arithmetic on the cached gap (`d·d ≡ |d|·|d|` bitwise,
        // and Dantzig's raw violation is `|d|`).
        let (best, comp) = match (dse, pe_psi.is_some()) {
            (true, true) => Self::maintained_scan::<true, true>(
                viol,
                &self.dual.dse_weight[..self.core.m],
                &self.dual.positive_edge_compatible[..self.core.m],
            ),
            (true, false) => Self::maintained_scan::<true, false>(
                viol,
                &self.dual.dse_weight[..self.core.m],
                &[],
            ),
            (false, true) => Self::maintained_scan::<false, true>(
                viol,
                &[],
                &self.dual.positive_edge_compatible[..self.core.m],
            ),
            (false, false) => Self::maintained_scan::<false, false>(viol, &[], &[]),
        };
        self.chuzr_finish(best, comp, pe_psi)
    }

    /// The maintained shapes' shared tail: a masked winner falls back to the per-row-checked sweep
    /// (the reference semantics exactly), the positive-edge preference chooses between the
    /// compatible best and the base best, and the sweep's `(row, side, Δ)` triple is derived from
    /// the cached gap — the sign is the side, `|d|` the violation, `d` the snap delta, bit-for-bit
    /// the gather sweep's.
    // The maintained shapes' shared tail: a masked winner falls back to the per-row-checked
    // sweep (the carry's semantics exactly), the positive-edge preference chooses between the
    // compatible best and the base best, and the sweep's `(row, side, Δ)` triple is derived from
    // the cached gap — the sign is the side, `|d|` the violation, `d` the snap delta, bit-for-bit
    // the gather sweep's.
    fn chuzr_finish(
        &mut self,
        best: ScanBest,
        comp: ScanBest,
        pe_psi: Option<f64>,
    ) -> Option<(usize, NonbasicAt, f64, bool)> {
        let masked = |i: usize| self.dual.dual_taboo_rows[i] || self.dual_cycle_tabooed(i);
        if best.is_some_and(|(i, _)| masked(i)) || comp.is_some_and(|(i, _)| masked(i)) {
            // A masked winner: the argmax over the unmasked rows is not this one — take the
            // per-row-checked scan, which is the carry's semantics exactly.
            self.dual.chuzr_taboo_rescans += 1;
            return self.dual_choose_leaving_sweep();
        }
        let viol = &self.dual.chuzr_viol[..self.core.m];
        let triple = |i: usize| {
            let d = viol[i];
            if d > 0.0 {
                (i, NonbasicAt::Lower, d)
            } else {
                (i, NonbasicAt::Upper, d)
            }
        };
        if let (Some(psi), Some((ci, comp_score))) = (pe_psi, comp)
            && comp_score >= psi * best.map_or(0.0, |(_, s)| s)
        {
            let pe_overrode = best.map(|(i, _)| i) != Some(ci);
            let (i, at, delta) = triple(ci);
            return Some((i, at, delta, pe_overrode));
        }
        best.map(|(i, _)| {
            let (i, at, delta) = triple(i);
            (i, at, delta, false)
        })
    }

    /// The maintained sweep's inner pass: the strict-`>` argmax of the score over all rows, plus
    /// (under positive-edge) the argmax over the compatible ones. Returns `(row, score)` pairs
    /// ([`ScanBest`]); `None` when no row is infeasible. `w` is read only when `DSE`, `compat`
    /// only when `PE` (the callers pass `&[]` otherwise).
    ///
    /// **Branchless on the row.** A feasible row's gap is `0.0`, so its score is `0/wᵢ = 0.0`
    /// (Dantzig: `|0| = 0.0`), and the best score starts at `0.0` under strict `>` exactly as the
    /// gather sweep's — a feasible row can never win, so it is scored rather than skipped: a
    /// data-dependent `continue` on a mixed infeasibility pattern mispredicts on every other row
    /// (measured 14 µs/call on fastxgemm against the candidate set's 5.8 µs over the same rows),
    /// while the two running-max compares are taken rarely and predict. The compatibility gate
    /// is a multiply by `0.0`/`1.0` for the same reason (`score × 1.0 ≡ score` bitwise, and the
    /// scores are finite).
    #[inline(always)]
    fn maintained_scan<const DSE: bool, const PE: bool>(
        viol: &[f64],
        w: &[f64],
        compat: &[bool],
    ) -> (ScanBest, ScanBest) {
        let mut best: ScanBest = None;
        let mut best_score = 0.0_f64;
        let mut comp: ScanBest = None;
        let mut comp_score = 0.0_f64;
        // A feasible row's cached gap is exactly `±0.0`, and its score `0·0/w` (or `|0|`) is
        // `0.0`, `-0.0` or NaN — never `> best_score ≥ 0`, nor `> comp_score ≥ 0` once gated — so
        // skipping it leaves both picks bit-identical and saves the division, the scan's whole
        // cost. The skip is taken a block of rows at a time, on one OR of the gaps' magnitude
        // bits, so a block holding any infeasible row is scored row by row exactly as before and
        // the branch stays predictable whether the infeasible rows are sparse or crowded.
        const BLOCK: usize = 8;
        const MAG: u64 = !(1u64 << 63);
        let mut i0 = 0usize;
        for block in viol.chunks(BLOCK) {
            let any = block.iter().fold(0u64, |a, &d| a | (d.to_bits() & MAG));
            if any != 0 {
                for (k, &d) in block.iter().enumerate() {
                    let i = i0 + k;
                    let score = if DSE { d * d / w.iget(i) } else { d.abs() };
                    if score > best_score {
                        best_score = score;
                        best = Some((i, score));
                    }
                    if PE {
                        let gated = score * f64::from(u8::from(compat.iget(i)));
                        if gated > comp_score {
                            comp_score = gated;
                            comp = Some((i, gated));
                        }
                    }
                }
            }
            i0 += block.len();
        }
        (best, comp)
    }

    /// Rebuild the CHUZR candidate bitset from a full sweep of the current basic
    /// values (exactly today's scan cost — the graceful-degradation path after any wholesale
    /// x_B rewrite), and stamp the epoch it was built against.
    fn chuzr_set_rebuild(&mut self) {
        self.dual.chuzr_bits.iter_mut().for_each(|w| *w = 0);
        // Stamp the epoch FIRST so the notes below pass their staleness guard.
        self.dual.chuzr_set_epoch = self.core.xb_epoch;
        for i in 0..self.core.m {
            self.chuzr_note_row(i);
        }
    }

    /// **v3** note that row `i`'s basic value (or its feasibility frame) changed:
    /// recompute its **signed bound gap** with the sweep's exact expressions (the fused
    /// `work_infeasibility` maintenance, — the row's `x[b]`/bounds are cache-hot at every
    /// call site), store it in the violation cache, and set/clear its candidate bit. The set is
    /// therefore *exact* at write time; the scan derives the sweep's triple from the cache alone.
    /// A stale set (epoch mismatch) skips — the next CHUZR rebuilds wholesale. Called with `i`
    /// in `0..m` and a settled `basis[i]`/`x` (after the swap on the pivot row).
    #[inline]
    pub(super) fn chuzr_note_row(&mut self, i: usize) {
        if self.dual.chuzr_set_epoch != self.core.xb_epoch {
            return;
        }
        let feas = self.core.opts.feasibility_tol;
        let b = self.core.basis[i];
        // The sweep's priority order: below first, then above; else feasible (gap 0.0).
        let d = chuzr_gap(self.core.x[b], self.core.lo[b], self.core.hi[b], feas);
        self.dual.chuzr_viol[i] = d;
        // The membership bit is the candidate set's alone; the maintained sweep reads the
        // gap array directly and skips the read-modify-write chain on the shared word.
        if self.dual.chuzr_set_enabled {
            if d == 0.0 {
                self.dual.chuzr_bits[i >> 6] &= !(1u64 << (i & 63));
            } else {
                self.dual.chuzr_bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        // The list arm queues the row once; the next choice re-checks it against the cutoff
        // with whatever value and weight it has by then (a weight update touches the same rows).
        // In dense mode the sweep chooses and the queue is not read, so nothing is queued.
        if self.dual.chuzr_list_enabled
            && !self.dual.chuzr_list_dense
            && self.dual.chuzr_list_mark[i] & CHUZR_DIRTY == 0
        {
            self.dual.chuzr_list_mark[i] |= CHUZR_DIRTY;
            self.dual.chuzr_dirty.push(i as u32);
        }
    }

    /// **The merit-cutoff list's column-density observation**: the fold's touched share of `m`,
    /// folded into the field's 0.05 running average that the rebuild reads
    /// ([`CHUZR_LIST_MAX_COL_DENSITY`]).
    #[inline]
    pub(super) fn chuzr_observe_column(&mut self, touched: usize) {
        self.dual.chuzr_col_density =
            Self::dse_cost_ewma(self.dual.chuzr_col_density, touched, self.core.m);
    }

    /// **The merit-cutoff list's weight touch.** A per-pivot edge-weight update changes a row's
    /// merit without moving its value — and on a degenerate pivot (`t == 0`) the fold notes
    /// nothing, so the value-side note above cannot be relied on to queue it. The weight update
    /// loops call this for every row they write; the next choice re-checks the row against the
    /// cutoff. No gap recompute (the value did not move), one mark, one push.
    #[inline]
    pub(super) fn chuzr_touch_row(&mut self, i: usize) {
        if self.dual.chuzr_set_epoch != self.core.xb_epoch || self.dual.chuzr_list_dense {
            return;
        }
        if self.dual.chuzr_list_mark[i] & CHUZR_DIRTY == 0 {
            self.dual.chuzr_list_mark[i] |= CHUZR_DIRTY;
            self.dual.chuzr_dirty.push(i as u32);
        }
    }

    /// **The merit-cutoff list's rebuild** ([`Options::row_choice_cutoff_list`]): one pass over all
    /// rows refreshing the violation cache, then the list of rows whose merit reaches the cutoff
    /// — the top `max(500, 0.1%)` of the infeasible rows by merit when enough are infeasible,
    /// every infeasible row (cutoff `0.0`) otherwise. Stamps both epochs. One sweep's cost, paid
    /// on a wholesale `x_B` or weight rewrite and when the list runs out.
    fn chuzr_list_rebuild(&mut self, pe_psi: Option<f64>) {
        self.dual.chuzr_list_rebuilds += 1;
        self.dual.chuzr_set_epoch = self.core.xb_epoch;
        self.dual.chuzr_list_weights_epoch = self.dual.chuzr_weights_epoch;
        let m = self.core.m;
        let feas = self.core.opts.feasibility_tol;
        let dse = !self.dual.dse_weight.is_empty();
        self.dual.chuzr_list_mark[..m].fill(0);
        self.dual.chuzr_dirty.clear();
        let mut list = std::mem::take(&mut self.dual.chuzr_list);
        list.clear();
        // Refresh every gap (the note's own expression) and collect the infeasible rows with
        // their merits — the sweep's arithmetic on the same floats.
        let mut merits: Vec<f64> = Vec::with_capacity(list.capacity());
        for i in 0..m {
            let b = self.core.basis[i];
            let d = chuzr_gap(self.core.x[b], self.core.lo[b], self.core.hi[b], feas);
            self.dual.chuzr_viol[i] = d;
            if d != 0.0 {
                list.push(i as u32);
                merits.push(if dse {
                    d * d / self.dual.dse_weight[i]
                } else {
                    d.abs()
                });
            }
        }
        let n_inf = list.len();
        // the rebuild's work: the mark fill, the gap sweep and the selection over the merits.
        self.core.charge(2 * m + 2 * n_inf);
        let mut cutoff = 0.0_f64;
        let sparse_columns = self.dual.chuzr_col_density < CHUZR_LIST_MAX_COL_DENSITY;
        if sparse_columns && n_inf > CHUZR_LIST_MIN_INFEAS.max(m / 100) {
            // The k-th largest merit is the cutoff; everything at or above it stays. Exact — no
            // slack on either side — so the list is precisely the rows the invariant names.
            let keep = CHUZR_LIST_MIN_KEEP.max(n_inf / 1000).min(n_inf);
            let mut order: Vec<(f64, u32)> =
                merits.iter().copied().zip(list.iter().copied()).collect();
            order.select_nth_unstable_by(keep - 1, |a, b| b.0.total_cmp(&a.0));
            cutoff = order[keep - 1].0;
            list.clear();
            // Under positive edge a compatible row is picked whenever its merit clears
            // `psi · best`, so the compatible rows down to `psi · cutoff` are members too.
            let band = pe_psi.map_or(cutoff, |psi| psi * cutoff);
            #[cfg(feature = "iter-profile")]
            let (mut rb_above, mut rb_tied, mut rb_band) = (0u64, 0u64, 0u64);
            if self.core.opts.row_choice_lean_list {
                self.chuzr_lean_refill(&order, cutoff, band, pe_psi.is_some(), keep, &mut list);
            } else {
                for &(merit, row) in &order {
                    if merit >= cutoff
                        || (merit >= band && self.dual.positive_edge_compatible.iget(row as usize))
                    {
                        list.push(row);
                        #[cfg(feature = "iter-profile")]
                        {
                            if merit > cutoff {
                                rb_above += 1;
                            } else if merit == cutoff {
                                rb_tied += 1;
                            } else {
                                rb_band += 1;
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "iter-profile")]
            {
                self.dual
                    .ip_chuzr_rb_above
                    .set(self.dual.ip_chuzr_rb_above.get() + rb_above);
                self.dual
                    .ip_chuzr_rb_tied
                    .set(self.dual.ip_chuzr_rb_tied.get() + rb_tied);
                self.dual
                    .ip_chuzr_rb_band
                    .set(self.dual.ip_chuzr_rb_band.get() + rb_band);
            }
            self.dual.chuzr_list_cutoff_rebuilds += 1;
        }
        self.dual.chuzr_cutoff = cutoff;
        // Dense mode — the sweep until the next rebuild, and no queue maintenance meanwhile —
        // when the columns are dense or the list is a fifth of the rows.
        self.dual.chuzr_list_dense =
            !sparse_columns || list.len() as f64 > CHUZR_LIST_DENSE_FRACTION * m as f64;
        for &row in &list {
            self.dual.chuzr_list_mark[row as usize] |= CHUZR_IN_LIST;
        }
        self.dual.chuzr_list = list;
    }

    /// **The merit-cutoff list's choice.** Drains the rows touched since the last choice against
    /// the cutoff, scans the list (compacting members that fell below it), and — when no member
    /// reaches the cutoff any more — rebuilds and scans once more. Returns the sweep's
    /// `(best, comp)` pair over the whole row set, by the invariant that every row at or above the
    /// cutoff is a member: a member at or above it beats every non-member, and ties go to the
    /// lowest index as the ascending sweep's strict `>` does. `None` when the list arm is dense
    /// for this rebuild (the caller runs the sweep).
    /// Lean list — the refill shared by the rebuild and the refresh: every row above the cutoff
    /// joins the list; the rows tied at it join lowest-index first up to `keep` (the sweep's tie
    /// rule picks the lowest index; a touched excluded row re-enters through the dirty queue; a
    /// list that runs out rebuilds); the positive-edge band's compatible rows below the cutoff go
    /// to the reserve, merit descending and index ascending within a merit, which the scan walks
    /// only as far as `psi` times the list's best.
    ///
    /// `pe` is whether positive edge is choosing (`pe_psi.is_some()`). Without it the scan never
    /// walks the reserve, and the compatibility array may be empty (it is allocated only when
    /// positive edge is on), so nothing here may read it.
    fn chuzr_lean_refill(
        &mut self,
        order: &[(f64, u32)],
        cutoff: f64,
        band: f64,
        pe: bool,
        keep: usize,
        list: &mut Vec<u32>,
    ) {
        let mut tied = std::mem::take(&mut self.dual.chuzr_tied);
        let mut reserve = std::mem::take(&mut self.dual.chuzr_reserve);
        tied.clear();
        reserve.clear();
        for &(merit, row) in order {
            if merit > cutoff {
                list.push(row);
            } else if merit == cutoff {
                tied.push(row);
            } else if pe && merit >= band && self.dual.positive_edge_compatible.iget(row as usize) {
                reserve.push((merit, row));
            }
        }
        // The tied rows lowest-index first up to the keep; the excluded tied rows that are
        // compatible go to the reserve at the cutoff, since the positive-edge pick is the
        // lowest-index compatible row at the top compatible merit, which need not be among the
        // lowest indices overall.
        tied.sort_unstable();
        let take_n = keep.saturating_sub(list.len()).max(1).min(tied.len());
        list.extend_from_slice(&tied[..take_n]);
        if pe {
            for &row in &tied[take_n..] {
                if self.dual.positive_edge_compatible.iget(row as usize) {
                    reserve.push((cutoff, row));
                }
            }
        }
        reserve.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        self.dual.chuzr_tied = tied;
        self.dual.chuzr_reserve = reserve;
    }

    /// Lean list — an `x_B` or weight epoch served under the **current cutoff**: the gap sweep
    /// and the refill, no re-selection. Exact for any cutoff at or below the current best merit
    /// (every row at or above it is a member); a list that comes out empty falls back to the full
    /// rebuild, which re-selects.
    fn chuzr_list_refresh(&mut self, pe_psi: Option<f64>) {
        self.dual.chuzr_list_refreshes += 1;
        self.dual.chuzr_set_epoch = self.core.xb_epoch;
        self.dual.chuzr_list_weights_epoch = self.dual.chuzr_weights_epoch;
        let m = self.core.m;
        let feas = self.core.opts.feasibility_tol;
        let dse = !self.dual.dse_weight.is_empty();
        self.dual.chuzr_list_mark[..m].fill(0);
        self.dual.chuzr_dirty.clear();
        let mut order = std::mem::take(&mut self.dual.chuzr_order);
        order.clear();
        for i in 0..m {
            let b = self.core.basis[i];
            let d = chuzr_gap(self.core.x[b], self.core.lo[b], self.core.hi[b], feas);
            self.dual.chuzr_viol[i] = d;
            if d != 0.0 {
                let merit = if dse {
                    d * d / self.dual.dse_weight[i]
                } else {
                    d.abs()
                };
                order.push((merit, i as u32));
            }
        }
        let n_inf = order.len();
        // the refresh's work: the mark fill, the gap sweep and the refill over the merits.
        self.core.charge(2 * m + 2 * n_inf);
        let cutoff = self.dual.chuzr_cutoff;
        let band = pe_psi.map_or(cutoff, |psi| psi * cutoff);
        let keep = CHUZR_LIST_MIN_KEEP.max(n_inf / 1000).min(n_inf);
        let mut list = std::mem::take(&mut self.dual.chuzr_list);
        list.clear();
        self.chuzr_lean_refill(&order, cutoff, band, pe_psi.is_some(), keep, &mut list);
        self.dual.chuzr_order = order;
        if list.is_empty() {
            self.dual.chuzr_list = list;
            self.chuzr_list_rebuild(pe_psi);
            return;
        }
        let sparse_columns = self.dual.chuzr_col_density < CHUZR_LIST_MAX_COL_DENSITY;
        self.dual.chuzr_list_dense =
            !sparse_columns || list.len() as f64 > CHUZR_LIST_DENSE_FRACTION * m as f64;
        for &row in &list {
            self.dual.chuzr_list_mark[row as usize] |= CHUZR_IN_LIST;
        }
        self.dual.chuzr_list = list;
    }

    fn chuzr_list_scan(&mut self, dse: bool, pe_psi: Option<f64>) -> Option<(ScanBest, ScanBest)> {
        if self.dual.chuzr_list_dense {
            return None;
        }
        let pe = pe_psi.is_some();
        for _round in 0..2 {
            let cutoff = self.dual.chuzr_cutoff;
            // The compatible band below the cutoff (positive edge), `cutoff` itself otherwise.
            let band = pe_psi.map_or(cutoff, |psi| psi * cutoff);
            // 1. The touched rows: a non-member whose merit now reaches the cutoff joins.
            #[cfg(feature = "iter-profile")]
            let ipd_t0 = std::time::Instant::now();
            let mut dirty = std::mem::take(&mut self.dual.chuzr_dirty);
            // the scan's work: the touched rows drained and the members scored.
            self.core.charge(dirty.len() + self.dual.chuzr_list.len());
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_dirty_drained
                .set(self.dual.ip_chuzr_dirty_drained.get() + dirty.len() as u64);
            for &iu in &dirty {
                let i = iu as usize;
                let mark = self.dual.chuzr_list_mark.iget(i) & !CHUZR_DIRTY;
                self.dual.chuzr_list_mark.iset(i, mark);
                if mark & CHUZR_IN_LIST == 0 {
                    let d = self.dual.chuzr_viol.iget(i);
                    if d != 0.0 {
                        let score = if dse {
                            d * d / self.dual.dse_weight.iget(i)
                        } else {
                            d.abs()
                        };
                        if score >= cutoff
                            || (pe && score >= band && self.dual.positive_edge_compatible.iget(i))
                        {
                            self.dual.chuzr_list.push(iu);
                            self.dual.chuzr_list_mark.iset(i, mark | CHUZR_IN_LIST);
                        }
                    }
                }
            }
            dirty.clear();
            self.dual.chuzr_dirty = dirty;
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_dirty_nanos
                .set(self.dual.ip_chuzr_dirty_nanos.get() + ipd_t0.elapsed().as_nanos() as u64);
            #[cfg(feature = "iter-profile")]
            let ips_t0 = std::time::Instant::now();
            // 2. The list: score every member; a member below the cutoff (a healed row scores
            // `0.0`) leaves. Ties break to the lowest index — the ascending sweep's rule.
            let mut list = std::mem::take(&mut self.dual.chuzr_list);
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_list_scanned
                .set(self.dual.ip_chuzr_list_scanned.get() + list.len() as u64);
            let mut best: ScanBest = None;
            let mut best_score = 0.0_f64;
            let mut comp: ScanBest = None;
            let mut comp_score = 0.0_f64;
            let mut kept = 0usize;
            for k in 0..list.len() {
                let iu = list.iget(k);
                let i = iu as usize;
                let d = self.dual.chuzr_viol.iget(i);
                let score = if dse {
                    d * d / self.dual.dse_weight.iget(i)
                } else {
                    d.abs()
                };
                let compat = pe && self.dual.positive_edge_compatible.iget(i);
                if d == 0.0 || (score < cutoff && !(compat && score >= band)) {
                    let mark = self.dual.chuzr_list_mark.iget(i) & !CHUZR_IN_LIST;
                    self.dual.chuzr_list_mark.iset(i, mark);
                    continue;
                }
                list.iset(kept, iu);
                kept += 1;
                if score > best_score || (score == best_score && best.is_some_and(|(bi, _)| i < bi))
                {
                    best_score = score;
                    best = Some((i, score));
                }
                if compat {
                    // The sweep gates by `score × 1.0` for a compatible row — bitwise `score`.
                    let gated = score;
                    if gated > comp_score
                        || (gated == comp_score && comp.is_some_and(|(ci, _)| i < ci))
                    {
                        comp_score = gated;
                        comp = Some((i, gated));
                    }
                }
            }
            list.truncate(kept);
            self.dual.chuzr_list = list;
            // Lean list: the band's reserve, walked only while the stored merit reaches
            // `psi × best` — every compatible row that could clear `psi · best` is either in the
            // list (touched) or in this prefix (untouched, its stored merit exact). A touched row
            // that dropped below the band sits stale in the reserve and fails the recomputed
            // score; one that re-entered carries the in-list mark and is skipped here.
            if self.core.opts.row_choice_lean_list && pe && best.is_some() && best_score >= cutoff {
                let thresh = pe_psi.unwrap_or(1.0) * best_score;
                let reserve = std::mem::take(&mut self.dual.chuzr_reserve);
                for &(stored, iu) in &reserve {
                    if stored < thresh {
                        break;
                    }
                    let i = iu as usize;
                    if self.dual.chuzr_list_mark.iget(i) & CHUZR_IN_LIST != 0 {
                        continue;
                    }
                    let d = self.dual.chuzr_viol.iget(i);
                    if d == 0.0 {
                        continue;
                    }
                    let score = if dse {
                        d * d / self.dual.dse_weight.iget(i)
                    } else {
                        d.abs()
                    };
                    if score < band {
                        continue;
                    }
                    if score > comp_score
                        || (score == comp_score && comp.is_some_and(|(ci, _)| i < ci))
                    {
                        comp_score = score;
                        comp = Some((i, score));
                    }
                }
                self.dual.chuzr_reserve = reserve;
            }
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_scan_nanos
                .set(self.dual.ip_chuzr_scan_nanos.get() + ips_t0.elapsed().as_nanos() as u64);
            // 3. A member at or above the cutoff is the global argmax. Otherwise the answer is
            // outside the list — or there is none — and only a rebuild can tell.
            if best.is_some() && best_score >= cutoff {
                return Some((best, comp));
            }
            #[cfg(feature = "iter-profile")]
            let ipr_t0 = std::time::Instant::now();
            self.chuzr_list_rebuild(pe_psi);
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_rebuild_nanos
                .set(self.dual.ip_chuzr_rebuild_nanos.get() + ipr_t0.elapsed().as_nanos() as u64);
            if self.dual.chuzr_list_dense {
                return None;
            }
            if self.dual.chuzr_list.is_empty() {
                // No infeasible row at all.
                return Some((None, None));
            }
        }
        // Not reached: a rebuilt list's best is at or above its own cutoff. The sweep is the
        // safe answer if it ever were.
        None
    }

    /// The set-arm CHUZR body: scan the candidate set ascending, compacting healed
    /// members in place (two-pointer write-back — zero extra passes), scoring survivors with the
    /// sweep's exact arithmetic. Under Bland the first eligible member is recorded (not
    /// early-returned, so the compaction still completes — same pick, ascending order = lowest
    /// index). Taboo'd members keep their membership (their feasibility is not re-checked, the
    /// sweep never checked it either — superset preserved).
    fn dual_choose_leaving_from_set(&mut self) -> Option<(usize, NonbasicAt, f64, bool)> {
        let feas = self.core.opts.feasibility_tol;
        let bland = self.dual_bland_active();
        let pe_psi = if self.dual.positive_edge_compatible.is_empty() {
            None
        } else {
            let psi = self
                .core
                .opts
                .dual
                .positive_edge
                .psi
                .unwrap_or(POSITIVE_EDGE_DEFAULT_PSI);
            (psi < 1.0).then_some(psi)
        };
        let dse = !self.dual.dse_weight.is_empty();
        let mut bland_pick: Option<(usize, NonbasicAt, f64)> = None;
        let mut best_row = None;
        let mut best_score = 0.0_f64;
        let mut best_comp_row = None;
        let mut best_comp_score = 0.0_f64;
        // Word-walk the bitset: members ascend for free via `trailing_zeros`; a healed member is
        // cleared in place (one AND on the stored word — the compaction). The snapshot copy `word`
        // drives the iteration while `chuzr_bits[w]` takes the clears, so both stay consistent.
        // the scan's work: the bitset's words and the members it reads.
        let mut members = self.dual.chuzr_bits.len();
        for w in 0..self.dual.chuzr_bits.len() {
            let mut word = self.dual.chuzr_bits[w];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let i = (w << 6) | bit;
                members += 1;
                if self.dual.dual_taboo_rows[i] || self.dual_cycle_tabooed(i) {
                    continue; // masked this pass — feasibility unknown, membership kept
                }
                // v3: the fused violation cache — one load replaces the basis/x/lo/hi
                // derivation. `d`'s sign encodes the side; `|hi−x| ≡ x−hi` bitwise (IEEE negation
                // is exact), so (viol, at, delta) — and the DSE score — stay byte-identical to
                // the sweep's floats. The heal branch is defensive (notes keep the set exact).
                let d = self.dual.chuzr_viol[i];
                if d.abs() <= feas {
                    self.dual.chuzr_bits[w] &= !(1u64 << bit); // healed — compacted out
                    continue;
                }
                let (viol, at, delta) = if d > 0.0 {
                    (d, NonbasicAt::Lower, d)
                } else {
                    (-d, NonbasicAt::Upper, d)
                };
                #[cfg(debug_assertions)]
                {
                    let b = self.core.basis[i];
                    let x = self.core.x[b];
                    let below = self.core.lo[b] - x;
                    let above = x - self.core.hi[b];
                    let (fviol, fat, fdelta) = if below > feas {
                        (below, NonbasicAt::Lower, self.core.lo[b] - x)
                    } else if above > feas {
                        (above, NonbasicAt::Upper, self.core.hi[b] - x)
                    } else {
                        panic!("v3: cached member row {i} is fresh-feasible — stale cache");
                    };
                    debug_assert!(
                        fviol.to_bits() == viol.to_bits()
                            && fat == at
                            && fdelta.to_bits() == delta.to_bits(),
                        "v3: cached derivation diverged from the fresh sweep at row {i}"
                    );
                }
                if bland {
                    if bland_pick.is_none() {
                        bland_pick = Some((i, at, delta));
                    }
                    continue;
                }
                let score = if dse {
                    viol * viol / self.dual.dse_weight[i]
                } else {
                    viol
                };
                if score > best_score {
                    best_score = score;
                    best_row = Some((i, at, delta));
                }
                if pe_psi.is_some()
                    && self.dual.positive_edge_compatible[i]
                    && score > best_comp_score
                {
                    best_comp_score = score;
                    best_comp_row = Some((i, at, delta));
                }
            }
        }
        self.core.charge(members);
        if bland {
            return bland_pick.map(|(i, at, delta)| (i, at, delta, false));
        }
        if let (Some(psi), Some(comp)) = (pe_psi, best_comp_row)
            && best_comp_score >= psi * best_score
        {
            let pe_overrode = best_row.map(|(i, ..)| i) != Some(comp.0);
            return Some((comp.0, comp.1, comp.2, pe_overrode));
        }
        best_row.map(|(i, at, delta)| (i, at, delta, false))
    }

    /// The full-`0..m` **gather** sweep CHUZR (the reference shape; the candidate set and the
    /// maintained sweep above are the alternatives, and the maintained sweep's Bland and
    /// masked-winner cases come back here). Per row: the two taboo masks, then `basis[i] → x[b],
    /// lo[b], hi[b]`.
    // The full-`0..m` **gather** sweep CHUZR (the shipped carry; the set arm and the maintained
    // sweep above are the opt-ins, and the maintained sweep's Bland and masked-winner cases come
    // back here). Per row: the two taboo masks, then `basis[i] → x[b], lo[b], hi[b]`.
    fn dual_choose_leaving_sweep(&self) -> Option<(usize, NonbasicAt, f64, bool)> {
        let feas = self.core.opts.feasibility_tol;

        // **Bland anti-cycling override** (mirrors the primal [`price`](Self::price) Bland switch).
        // After many iterations the dual loop is presumed stuck in a degenerate cycle — zero-length
        // dual steps over a near-degenerate vertex, where which *equally valid* factorization the loop
        // runs over decides termination. Bland's rule guarantees termination on the dual
        // exactly as on the primal: pick the **lowest-index** infeasible basic variable to leave (and
        // the ratio test breaks its entering tie by lowest index too). Deterministic, order-independent.
        // Tabooed rows are still skipped so a Bland pass can't re-pick a spurious-no-entering row.
        // Positive-edge does NOT apply in the Bland path — anti-cycling termination must own the choice
        // (and stay lowest-index), so the degeneracy steering is suppressed here.
        if self.dual_bland_active() {
            for i in 0..self.core.m {
                if self.dual.dual_taboo_rows[i] || self.dual_cycle_tabooed(i) {
                    continue;
                }
                let b = self.core.basis[i];
                let x = self.core.x[b];
                if self.core.lo[b] - x > feas {
                    return Some((i, NonbasicAt::Lower, self.core.lo[b] - x, false));
                }
                if x - self.core.hi[b] > feas {
                    return Some((i, NonbasicAt::Upper, self.core.hi[b] - x, false));
                }
            }
            return None;
        }

        // positive-edge is active only when the partition is armed and the effective band factor
        // `psi < 1` (psi ≥ 1 disables the preference — the off-as-tie-break config; `None` ⇒ the armed
        // default POSITIVE_EDGE_DEFAULT_PSI). When active we track the best *compatible* candidate
        // separately so the gated preference can choose between it and the base max after the scan.
        let pe_psi = if self.dual.positive_edge_compatible.is_empty() {
            None
        } else {
            let psi = self
                .core
                .opts
                .dual
                .positive_edge
                .psi
                .unwrap_or(POSITIVE_EDGE_DEFAULT_PSI);
            (psi < 1.0).then_some(psi)
        };

        // Normal (non-Bland) selection: Dantzig raw violation, or DSE `Δ²/wᵢ`.
        let dse = !self.dual.dse_weight.is_empty();
        let mut best_row = None;
        let mut best_score = 0.0_f64; // Dantzig: worst raw violation; DSE: worst Δ²/wᵢ
        let mut best_comp_row = None; // best *compatible* candidate (positive-edge only)
        let mut best_comp_score = 0.0_f64;
        for i in 0..self.core.m {
            if self.dual.dual_taboo_rows[i] || self.dual_cycle_tabooed(i) {
                // spurious-no-entering row, or cycle-taboo row — masked this pass.
                continue;
            }
            let b = self.core.basis[i];
            let x = self.core.x[b];
            let below = self.core.lo[b] - x; // > 0 ⇒ below lower bound
            let above = x - self.core.hi[b]; // > 0 ⇒ above upper bound
            // The (signed) violation past tolerance, and the bound the leaving var snaps to.
            let (viol, at, delta) = if below > feas {
                (below, NonbasicAt::Lower, self.core.lo[b] - x)
            } else if above > feas {
                (above, NonbasicAt::Upper, self.core.hi[b] - x)
            } else {
                continue; // within its box past tolerance — not a candidate
            };
            // Dantzig scores the raw violation; DSE scores it per unit edge norm (Δ²/wᵢ). The DSE
            // weight is floored at `DSE_MIN_WEIGHT` on update, so the divide is always well-posed.
            let score = if dse {
                viol * viol / self.dual.dse_weight[i]
            } else {
                viol
            };
            if score > best_score {
                best_score = score;
                best_row = Some((i, at, delta));
            }
            // Positive-edge: among the same eligible infeasible rows, track the best *compatible* one
            // (a non-degenerate-step pivot). This never adds an ineligible row — the same-optimum
            // contract — it only re-orders the choice among already-eligible candidates.
            if pe_psi.is_some() && self.dual.positive_edge_compatible[i] && score > best_comp_score
            {
                best_comp_score = score;
                best_comp_row = Some((i, at, delta));
            }
        }
        // Gated preference: prefer the best compatible row when its merit clears the
        // psi-relaxed bar `psi · best_incompatible` — i.e. accept a compatible row whose base merit is
        // up to `1/psi×` worse than the incompatible best, trading that much pricing quality for a
        // guaranteed productive (non-degenerate) step. Falls back to the base max otherwise.
        if let (Some(psi), Some(comp)) = (pe_psi, best_comp_row)
            && best_comp_score >= psi * best_score
        {
            let pe_overrode = best_row.map(|(i, ..)| i) != Some(comp.0);
            return Some((comp.0, comp.1, comp.2, pe_overrode));
        }
        best_row.map(|(i, at, delta)| (i, at, delta, false))
    }

    /// Choose the leaving row **and BTRAN it** (`ρ = B⁻ᵀe_p` left in `rho_buf` for the caller's
    /// pivot-row projection), applying the DSE **write-back-on-select** drift control. Returns the same
    /// `(p, at, Δ)` as [`dual_choose_leaving`](Self::dual_choose_leaving); `None` at optimality.
    ///
    /// Under [`EdgeWeightMode::DualSteepestEdge`] this is HiGHS's *entire* DSE drift control: pick the
    /// candidate by the cheap weight, form the exact `‖B⁻ᵀe_p‖² = ρᵀρ` from its BTRAN (free — that BTRAN
    /// is the pivot row the dual loop needs anyway), and if the cheap weight had rotted to below
    /// [`DSE_ACCEPT_RATIO`] of the exact (so the row looked over-attractive), **write back** the exact
    /// weight and **re-choose**. Each write-back strictly raises that row's weight to its exact value,
    /// so a row is rejected at most once and the loop terminates in `≤ m` re-choices ([`DSE_MAX_RECHOOSE`]
    /// caps it as a paranoia backstop). **On accept the exact weight is written too** (ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence),
    /// [`DseConfig::exact_on_accept`] — the same choice HiGHS makes in its own row-choice step: the
    /// accepted row's weight is set to the exact `ρᵀρ` from its BTRAN
    /// before the test on every candidate), so the recurrence downstream forms `γ_new` from the exact
    /// value rather than an approximation the one-sided test bounds only from below. The accepted
    /// row's `ρ` is the one left in `rho_buf`.
    ///
    /// Under [`EdgeWeightMode::DualDantzig`] (no DSE weights) there is nothing to validate, so it is a
    /// single `dual_choose_leaving` + the one BTRAN the pivot row needs — identical to before.
    pub(super) fn dual_choose_leaving_validated(&mut self) -> Option<(usize, NonbasicAt, f64)> {
        // the write-back is a *steepest-edge* drift control — it compares the stored weight
        // against the exact `ρᵀρ` and repairs it, which only means anything when the weight is
        // supposed to be that norm. Devex weights are reference-framework bounds and are deliberately
        // NOT `‖B⁻ᵀe_p‖²`, so validating them would reject every candidate and rewrite the vector into
        // a different pricer. Devex therefore takes the same single-pass path Dantzig takes; its own
        // accuracy control is the framework restart (the `devex` module). Const-first, so both
        // pre-existing arms read exactly as they did (`true && …` for DSE, folded away for Dantzig).
        //
        // An **abandoned** steepest-edge solve is in the same position as the Devex pricer proper:
        // the vector holds reference-framework weights from the switch onward, so validating them
        // against `ρᵀρ` would reject every candidate and rewrite them back into edge norms — undoing
        // the switch one row at a time.
        let dse = self.dual.caps.steepest_edge
            && !self.dual.dse_weight.is_empty()
            && !self.dual.dse_abandoned;
        // Sweep seams resolved ONCE per CHUZR call (None ⇒ compiled const → byte-identical):
        // the accept threshold is hoisted out of the per-candidate loop below so the hot path pays no
        // per-candidate Option branch.
        let max_rechoose = self
            .core
            .opts
            .dual
            .dse
            .max_rechoose_per_row
            .unwrap_or(DSE_MAX_RECHOOSE_PER_M)
            * self.core.m as u32;
        let accept_ratio = self
            .core
            .opts
            .dual
            .dse
            .accept_ratio
            .unwrap_or(DSE_ACCEPT_RATIO);
        let mut rechoices = 0u32;
        // arming observable: classify every ACCEPTED pick below by the regime that chose it.
        // `iters` does not move inside a CHUZR call, so one read serves both accept sites — and it is
        // the same predicate `dual_choose_leaving` branches on, so the classification cannot drift
        // from the actual rule.
        let bland = self.dual_bland_active();
        // smart trigger: track the worst per-candidate weight divergence this CHUZR. Reset to 1.0
        // (no divergence) and updated below from the same `exact` vs cheap the accept-threshold forms —
        // free. Only consulted when `dual_dse_smart_refresh` is armed; harmless to maintain otherwise.
        self.dual.dse_max_divergence = 1.0;
        loop {
            // scan-share probe: each loop turn runs one full O(m) `dual_choose_leaving` sweep
            // (the terminal turn that finds no candidate still scans all m rows, so the count + wall
            // attribution must include it — record before the `?`-exit). Pure measurement: the two clock
            // reads + the counter compile out of a default release build entirely.
            #[cfg(feature = "stats")]
            let chuzr_t0 = std::time::Instant::now();
            #[cfg(feature = "iter-profile")]
            let ipc_t0 = std::time::Instant::now();
            #[cfg(feature = "iter-profile")]
            if rechoices > 0 {
                self.dual
                    .ip_chuzr_rechoices
                    .set(self.dual.ip_chuzr_rechoices.get() + 1);
            }
            let chosen = self.dual_choose_leaving();
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_choose_nanos
                .set(self.dual.ip_chuzr_choose_nanos.get() + ipc_t0.elapsed().as_nanos() as u64);
            #[cfg(feature = "stats")]
            {
                self.dual.chuzr_sweep_calls += 1;
                self.dual.chuzr_sweep_nanos += chuzr_t0.elapsed().as_nanos() as u64;
            }
            let (p, at, delta, pe_overrode) = chosen?;
            // BTRAN the candidate's e_p → ρ in `rho_buf`; rho_sq = exact ‖B⁻ᵀe_p‖².
            #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
            let vbtran_t0 = std::time::Instant::now();
            // Snapshot the factorization's sparse-BTRAN counter so the block below can tell which
            // path THIS call took. Gated: a default release build reads nothing here.
            #[cfg(feature = "stats")]
            let sparse_btrans_before = self.core.basis_fact.sparse_btran_count();
            let exact = self.core.btran_leaving_row(p);
            self.dual.pricer_rho_norm2 = exact;
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_chuzr_vbtran_nanos
                .set(self.dual.ip_chuzr_vbtran_nanos.get() + vbtran_t0.elapsed().as_nanos() as u64);
            #[cfg(feature = "ftran-profile")]
            {
                self.dual.validation_btran_nanos += vbtran_t0.elapsed().as_nanos() as u64;
            }
            if dse {
                // per-role density instrumentation (observation only — zero behavior change). The
                // validation BTRAN's result `ρ=B⁻ᵀe_p` now sits in `rho_buf`; record its support so we can
                // size how many are sparse-yet-forced-dense by the shared `btran_density` EWMA. "Sparse-
                // routable" mirrors `SparseVec::is_sparse(K_HYPER_BTRAN)`: result density below the gate.
                //
                // pure measurement — gated behind `#[cfg(feature = "stats")]` so the `len`/density
                // scan compiles out of a default release build. This block ran every CHUZR once made
                // dual+DSE the compiled default; the load-bearing `dse_max_divergence` below stays always-on.
                #[cfg(feature = "stats")]
                {
                    let support = self.core.rho_buf.index.len();
                    self.dual.validation_btran_count += 1;
                    self.dual.validation_btran_support_sum += support as u64;
                    let density = if self.core.m == 0 {
                        0.0
                    } else {
                        support as f64 / self.core.m as f64
                    };
                    if density < crate::lp::basis::K_HYPER_BTRAN {
                        self.dual.validation_btran_sparse_routable += 1;
                    }
                    // …and which path it actually took. The counter above says how many COULD have
                    // gone sparse; this says how many DID, and only the difference is a misroute.
                    if self.core.basis_fact.sparse_btran_count() > sparse_btrans_before {
                        self.dual.validation_btran_routed_sparse += 1;
                    }
                }
                // This same ρ = B⁻ᵀe_p is the vector HiGHS tracks as its own DSE row solve — a
                // denominator term of the DSE-affordability measure, because pivoting needs it
                // regardless of pricing. Split out of the `stats` block above because the switch
                // reads it: under the arm this is decision input, not a readout. `index.len()` is
                // O(1).
                if self.dse_cost_sensor_live() {
                    let support = self.core.rho_buf.index.len();
                    self.dual.dse_cost_ep_density =
                        Self::dse_cost_ewma(self.dual.dse_cost_ep_density, support, self.core.m);
                }
                // Observe the divergence of the cheap weight from the exact — both directions (a rotted-
                // *large* weight never trips the accept-threshold but still signals broad rot worth a
                // refresh). The accept-threshold below only checks the one-sided under-estimate.
                let cheap = self.dual.dse_weight[p];
                if cheap > 0.0 && exact > 0.0 {
                    let ratio = (cheap / exact).max(exact / cheap);
                    // trip anatomy: each trip-level observation, with the side (an "under"
                    // candidate gets repaired by the write-back below; an "over" one does NOT —
                    // its exact is in hand but discarded) and whether earlier candidates this
                    // CHUZR were already repaired (`rechoices > 0`).
                    #[cfg(feature = "dse-trip-probe")]
                    if ratio
                        > self
                            .core
                            .opts
                            .dual
                            .dse
                            .divergence_max
                            .unwrap_or(DSE_DIVERGENCE_RATIO_MAX)
                    {
                        eprintln!(
                            "dse-trip-probe trip@iter {}: row {p} side {} cheap {cheap:.3e} exact {exact:.3e} ratio {ratio:.3e} rechoices {rechoices}",
                            self.core.iters,
                            if cheap > exact { "over" } else { "under" },
                        );
                    }
                    if ratio > self.dual.dse_max_divergence {
                        self.dual.dse_max_divergence = ratio;
                    }
                }
            }
            if !dse || rechoices >= max_rechoose {
                // Dantzig, or the backstop — accept this candidate.
                if dse && self.core.opts.dual.dse.exact_on_accept {
                    self.dual.dse_weight[p] = exact.max(DSE_MIN_WEIGHT);
                    self.dual.dse_exact_writes += 1;
                }
                if pe_overrode {
                    self.dual.positive_edge_overrides += 1; // non-vacuity: PE picked over the base max
                }
                if bland {
                    self.dual.bland_picks += 1; // non-vacuity: the Bland rule chose this pivot
                } else {
                    self.dual.ordinary_picks += 1;
                }
                return Some((p, at, delta));
            }
            // Reject iff the cheap weight rotted *too small* (one-sided: only an under-estimate makes a
            // row spuriously win Δ²/w). Write back the exact weight and re-choose.
            if self.dual.dse_weight[p] < accept_ratio * exact {
                self.dual.dse_weight[p] = exact.max(DSE_MIN_WEIGHT);
                rechoices += 1;
                self.dual.dse_rechooses += 1; // storm diagnostic (total across the solve)
                continue;
            }
            // The same choice HiGHS makes in its own row-choice step: the accepted row's weight is
            // overwritten with the exact `ρᵀρ`
            // BEFORE the recurrence forms `γ_new = w[p]/α_p²`. The carry consumes the stored
            // approximation here — bounded from below by the accept test, unbounded above — and
            // every row the sweep touches inherits that error (`DseConfig::exact_on_accept`).
            if self.core.opts.dual.dse.exact_on_accept {
                self.dual.dse_weight[p] = exact.max(DSE_MIN_WEIGHT);
                self.dual.dse_exact_writes += 1;
            }
            if pe_overrode {
                self.dual.positive_edge_overrides += 1; // non-vacuity: PE picked over the base max
            }
            if bland {
                self.dual.bland_picks += 1; // non-vacuity: the Bland rule chose this pivot
            } else {
                self.dual.ordinary_picks += 1;
            }
            return Some((p, at, delta));
        }
    }

    /// Whether the dual loop should use **Bland's anti-cycling rule** — the same trigger shape as the
    /// primal ([`price`](Self::price)): only after enough iterations that a non-degenerate solve would
    /// have finished, so a still-running loop is presumed cycling. Bland then guarantees termination at
    /// the cost of slower (lowest-index) pivots, so it must stay off the fast path until then. The
    /// trigger is overridable via [`DebugSeams::dual_bland_iters`] (default `None` = `ntot·8 + 200`),
    /// the seam the anti-cycling gate uses to force the Bland path on a real instance.
    pub(super) fn dual_bland_active(&self) -> bool {
        let trigger = self
            .core
            .opts
            .debug
            .dual_bland_iters
            .unwrap_or((self.core.ntot as u64) * 8 + 200);
        self.core.iters > trigger
    }

    /// **Full recompute of the maintained reduced costs** — one dense cost-BTRAN
    /// (`y = B⁻ᵀ c_B`) plus a per-column dot, exactly the work the dual loop used to do every
    /// iteration, now paid only on a stale vector (startup and after each from-scratch
    /// refactorize). Basic columns are pinned to an exact `0.0` (their `d̄` is zero by definition;
    /// the recompute would only produce round-off noise the ratio test never reads).
    pub(super) fn recompute_dual_reduced_costs(&mut self) {
        // `self.core.cost` is immutable for this computation; take it out so the `&self` calls don't
        // alias the `&mut self.dual.dual_d` writes, then restore (a Vec move each way, zero-copy).
        let cost = std::mem::take(&mut self.core.cost);
        let y = self.core.btran(&cost);
        // the recompute's work: the basic costs gathered, every column priced against `y`.
        self.core
            .charge(self.core.m + self.core.ntot + self.core.col_csc.idx.len());
        let mut d = std::mem::take(&mut self.dual.dual_d);
        if self.absorb_standing_active() {
            // `absorb_collect_sparse`: the from-scratch reduced costs may leave crossings inside
            // the tolerance standing (the correction after this repairs only what lies beyond
            // it), and the per-pivot update re-tests a column only when its row touches it —
            // so the zero-step absorption walks a standing-candidate list, rebuilt here from
            // every nonbasic candidate on the value just computed, in this same loop.
            let opt = self.core.opts.optimality_tol;
            let ntot = self.core.ntot;
            if self.dual.absorb_standing_mark.len() != ntot {
                self.dual.absorb_standing_mark = vec![0; ntot];
            }
            let mut standing = std::mem::take(&mut self.dual.absorb_standing);
            for &j in &standing {
                self.dual.absorb_standing_mark[j as usize] = 0;
            }
            standing.clear();
            for (k, dk) in d.iter_mut().enumerate() {
                *dk = match self.core.status[k] {
                    VarStatus::Basic => 0.0,
                    VarStatus::Nonbasic(_) => {
                        let v = self.reduced_cost(k, &cost, &y);
                        if crossing_candidate(v, opt) {
                            standing.push(k as u32);
                            self.dual.absorb_standing_mark[k] = 1;
                        }
                        v
                    }
                };
            }
            self.dual.absorb_standing = standing;
        } else {
            for (k, dk) in d.iter_mut().enumerate() {
                *dk = match self.core.status[k] {
                    VarStatus::Basic => 0.0,
                    VarStatus::Nonbasic(_) => self.reduced_cost(k, &cost, &y),
                };
            }
        }
        self.dual.dual_d = d;
        // probe: GLOP's `dual_residual_error` — `max |c_k - a_k^T y|` over the BASIC variables at
        // this from-scratch recompute. A basic variable's reduced cost is exactly `0` in exact
        // arithmetic, so its deviation IS this basis's reduced-cost noise floor, and GLOP raises
        // its working dual-feasibility tolerance to it when it exceeds the nominal one "otherwise
        // we may never terminate". The loop above ASSIGNS basics `0.0` rather than computing them,
        // so nothing in the carry forms this quantity; the probe re-derives it from the same `y`.
        //
        // Runs before `cost` is moved back, while `y` is still alive. O(nnz(A_B)) per recompute —
        // pure measurement, and the whole block compiles out of a default build.
        #[cfg(feature = "dual-residual-probe")]
        {
            let mut worst = 0.0_f64;
            for k in 0..self.core.ntot {
                if matches!(self.core.status[k], VarStatus::Basic) {
                    worst = worst.max(self.reduced_cost(k, &cost, &y).abs());
                }
            }
            let tol = self.core.opts.feasibility_tol;
            eprintln!(
                "dual.residual iter={} basic_residual_max={worst:e} feasibility_tol={tol:e} fired={}",
                self.core.iters,
                u8::from(worst > tol),
            );
        }
        self.core.cost = cost;
        self.dual.dual_d_valid = true;
        self.dual.d_predates_strip = false;
        // trace: the dual-infeasibility census over the nonbasics at every from-scratch
        // recompute — how far the maintained duals had drifted wrong-signed since the last one.
        #[cfg(feature = "iter-profile")]
        {
            use std::sync::OnceLock;
            static ON: OnceLock<bool> = OnceLock::new();
            if *ON.get_or_init(|| std::env::var_os("EINHEIT_ITER_TRACE").is_some()) {
                let opt = self.core.opts.optimality_tol;
                let (mut n_inf, mut sum_inf, mut max_inf) = (0u64, 0.0f64, 0.0f64);
                let (mut n_boxed_inf, mut n_upper) = (0u64, 0u64);
                for k in 0..self.core.ntot {
                    let VarStatus::Nonbasic(at) = self.core.status[k] else {
                        continue;
                    };
                    if self.core.lo[k] == self.core.hi[k] {
                        continue; // fixed: no sign condition
                    }
                    if at == NonbasicAt::Upper {
                        n_upper += 1;
                    }
                    let dk = self.dual.dual_d[k];
                    let inf = match at {
                        NonbasicAt::Lower => -dk,
                        NonbasicAt::Upper => dk,
                        NonbasicAt::Zero => dk.abs(),
                    };
                    if inf > opt {
                        n_inf += 1;
                        sum_inf += inf;
                        max_inf = max_inf.max(inf);
                        if self.core.lo[k].is_finite() && self.core.hi[k].is_finite() {
                            n_boxed_inf += 1;
                        }
                    }
                }
                eprintln!(
                    "dual.recompute iter={} dinf_n={n_inf} dinf_boxed={n_boxed_inf} dinf_sum={sum_inf:.6e} dinf_max={max_inf:.6e} nb_upper={n_upper}",
                    self.core.iters
                );
            }
        }
    }

    /// **Per-pivot update of the maintained reduced costs**, from the pivotal row the dual
    /// iteration already computed for its ratio test (still in `alpha_buf` — the caller runs this
    /// *before* `notify_pricer` overwrites it). The duals move by `y ← y + delta·ρ_p` with
    /// `delta = d̄_q/α_pq` (the value that zeroes the entering `d̄_q`), so every column moves by
    /// `d̄_j ← d̄_j − delta·α_pj`:
    ///
    /// - basic `j` (≠ leaving) stay 0 — their `α_pj = (B⁻¹a_j)_p = (e_i)_p = 0` exactly, so the
    ///   touched-support walk merely adds round-off noise there, which the ratio test never reads
    ///   (it skips basic columns) and the next refactorize-recompute re-pins to `0.0`;
    /// - the **leaving** variable (basic in row `p`, `α = 1`) gets exactly `−delta`;
    /// - the **entering** `q` gets exactly `0` (that is how `delta` was chosen).
    ///
    /// O(|pivot-row support|) via `alpha_touched` when the sparse scatter filled it, O(ntot) after
    /// a dense sweep — either way no BTRAN and no per-column dots.
    /// `lp.simplex.method.dual.ratio_test.absorb.crossings`: walk the pivot row's support the
    /// update just touched and shift every nonbasic whose reduced cost now sits on the wrong side
    /// of its bound by at most the tolerance back to exactly zero — the recorded shift
    /// `record_cost_shift` keeps, stripped at the end with the perturbation. A crossing is what the
    /// ratio test's tie window allows a passed candidate per pivot; left standing it accumulates
    /// across a tie until the recompute flips or shifts it, and on all-boxed tied nodes the flips
    /// become a storm. Beyond the tolerance nothing is touched here (that stays the recompute's
    /// repair). The entering `q` (now basic) and the leaving variable (its reduced cost is
    /// `-delta`, right-signed by the ratio test) are skipped; fixed columns carry no sign
    /// condition.
    /// `absorb_collect_sparse`'s standing-candidate machinery is live only under the default
    /// absorption settings: every pass absorbing (`AbsorbGate::Always`), no deferral
    /// (`absorb_once`, `absorb_bounded` off) — under a deferral option a deferred crossing's
    /// re-encounter is what the option counts, and under a gate a non-absorbing pass leaves
    /// candidates nobody collected.
    /// Put `j` on the standing-candidate list unless it is there already (the mark keeps the list a
    /// set). Sized on first use — the recompute's rebuild runs before any push.
    // O(|pivot-row support|) via `alpha_touched` when the sparse scatter filled it, O(ntot)
    // after a dense sweep — either way no BTRAN and no per-column dots.
    // `lp.simplex.method.dual.ratio_test.absorb.crossings`: walk the pivot row's support the update just touched and shift
    // every nonbasic whose reduced cost now sits on the wrong side of its bound by at most the
    // tolerance back to exactly zero — the recorded shift `record_cost_shift` keeps, stripped at
    // the end with the perturbation. A crossing is what the ratio test's tie window allows a
    // passed candidate per pivot; left standing it accumulates across a tie until the recompute
    // flips or shifts it, and on the all-boxed tied nodes the flips are the storm. Beyond the
    // tolerance nothing is touched here (that stays the recompute's repair). The entering `q`
    // (now basic) and the leaving variable (its reduced cost is `-delta`, right-signed by the
    // ratio test) are skipped; fixed columns carry no sign condition.
    // `absorb_collect_sparse`'s standing-candidate machinery is live only under the carry's
    // absorption arms: every pass absorbing (`AbsorbGate::Always`), no deferral (`absorb_once`,
    // `absorb_bounded` off) — under a deferral arm a deferred crossing's re-encounter is what
    // the arm counts, and under a gate a non-absorbing pass leaves candidates nobody collected.
    // Put `j` on the standing-candidate list unless it is there already (the mark keeps the
    // list a set). Sized on first use — the recompute's rebuild runs before any push.
    #[inline]
    fn absorb_standing_push(&mut self, j: usize) {
        if self.dual.absorb_standing_mark.len() != self.core.ntot {
            self.dual.absorb_standing_mark = vec![0; self.core.ntot];
        }
        if self.dual.absorb_standing_mark[j] == 0 {
            self.dual.absorb_standing_mark[j] = 1;
            self.dual.absorb_standing.push(j as u32);
        }
    }

    /// Rebuild the standing-candidate list from the maintained reduced costs, the way the recompute
    /// rebuilds it from fresh ones: every nonbasic whose `d̄` is a crossing candidate. The list is
    /// otherwise kept by the events that can make a crossing — a moved `d̄` (the update's candidates),
    /// a flipped seat (the ratio test's flips, the leaving variable). Phase 1's correction pass and
    /// its re-seats move many seats at once under a still-valid `d̄`, and a column is only crossed at
    /// its new seat, so after them the list is rebuilt whole. `O(ntot)`, once per such event —
    /// the same order as the pass that moved the seats. A no-op when the list is not live or `d̄`
    /// is stale (the next recompute rebuilds it).
    fn absorb_standing_rebuild(&mut self) {
        if !self.absorb_standing_active() || !self.dual.dual_d_valid {
            return;
        }
        let opt = self.core.opts.optimality_tol;
        let ntot = self.core.ntot;
        if self.dual.absorb_standing_mark.len() != ntot {
            self.dual.absorb_standing_mark = vec![0; ntot];
        }
        let mut standing = std::mem::take(&mut self.dual.absorb_standing);
        for &j in &standing {
            self.dual.absorb_standing_mark[j as usize] = 0;
        }
        standing.clear();
        for k in 0..ntot {
            if matches!(self.core.status[k], VarStatus::Nonbasic(_))
                && crossing_candidate(self.dual.dual_d[k], opt)
            {
                standing.push(k as u32);
                self.dual.absorb_standing_mark[k] = 1;
            }
        }
        self.dual.absorb_standing = standing;
    }

    /// The absorption's own predicate on one column, for the differential net: what
    /// `dual_absorb_crossings`'s closure absorbs under the default settings (no deferral).
    // The absorption's own predicate on one column, for the differential net: what
    // `dual_absorb_crossings`'s closure absorbs under the carry's arms (no deferral).
    #[cfg(debug_assertions)]
    fn absorb_would_fire(&self, j: usize, q: usize, leaving_var: usize) -> bool {
        if j == q || j == leaving_var {
            return false;
        }
        let VarStatus::Nonbasic(at) = self.core.status[j] else {
            return false;
        };
        if self.core.lo[j] == self.core.hi[j]
            || !(self.core.lo[j].is_finite() && self.core.hi[j].is_finite())
        {
            return false;
        }
        crossed(self.dual.dual_d[j], at, self.core.opts.optimality_tol)
    }

    #[inline]
    fn absorb_standing_active(&self) -> bool {
        let o = &self.core.opts.dual;
        o.absorb_collect_sparse
            && o.absorb_crossings
            && o.absorb_gate == AbsorbGate::Always
            && !o.absorb_once
            && !o.absorb_bounded
    }

    fn dual_absorb_crossings(&mut self, q: usize, leaving_var: usize) {
        let opt = self.core.opts.optimality_tol;
        let once = self.core.opts.dual.absorb_once;
        if once && self.dual.absorbed_in_interval.len() != self.core.ntot {
            // Sized on first use, never per step; cleared at every recompute repair.
            self.dual.absorbed_in_interval = vec![false; self.core.ntot];
        }
        let bounded = self.core.opts.dual.absorb_bounded;
        if bounded && self.dual.absorbed_shift.len() != self.core.ntot {
            // Sized on first use; cleared with the perturbation it is part of.
            self.dual.absorbed_shift = vec![0.0; self.core.ntot];
        }
        let alpha = std::mem::take(&mut self.core.alpha_buf);
        let absorbed = std::cell::Cell::new(0u64);
        let mut deferred = 0u64;
        let mut bounded_deferred = 0u64;
        let mut absorb = |this: &mut Self, j: usize| {
            if j == q || j == leaving_var {
                return;
            }
            let VarStatus::Nonbasic(at) = this.core.status[j] else {
                return;
            };
            if this.core.lo[j] == this.core.hi[j] {
                return;
            }
            // Only what the recompute would FLIP is absorbed: a boxed candidate. A non-boxed
            // crossing is shifted at the recompute anyway, and shifting it earlier only moves
            // the path (measured 2026-09-02, unconditional form: sparse leg +8%, dense +3%,
            // gen4 to the same 1.7e-6 the cap left); a boxed crossing left standing becomes a
            // primal flip at the recompute, and on the all-boxed tied nodes the flips are the
            // storm.
            if !(this.core.lo[j].is_finite() && this.core.hi[j].is_finite()) {
                return;
            }
            let dj = this.dual.dual_d[j];
            if crossed(dj, at, opt) {
                if once {
                    // Absorbed once already in this interval: the column wants its other bound.
                    // Leave the crossing standing for the recompute's flip.
                    if this.dual.absorbed_in_interval[j] {
                        deferred += 1;
                        return;
                    }
                    this.dual.absorbed_in_interval[j] = true;
                }
                if bounded {
                    // Past the tolerance the column is genuinely infeasible at the true costs:
                    // leave its crossing to the recompute's flip.
                    let total = this.dual.absorbed_shift[j] - dj;
                    if total.abs() > opt {
                        bounded_deferred += 1;
                        return;
                    }
                    this.dual.absorbed_shift[j] = total;
                }
                this.record_cost_shift(j, -dj);
                this.dual.dual_d[j] = 0.0;
                absorbed.set(absorbed.get() + 1);
            }
        };
        #[cfg(feature = "iter-profile")]
        let mut ip_full_walk_entries = 0u64;
        if self.absorb_standing_active() && self.dual.absorb_zero_step {
            // `absorb_collect_sparse`, a zero dual step: no reduced cost moved, so the only
            // columns this pass can absorb are standing candidates the row touches — the list
            // holds every column whose crossing the per-pivot update has not re-tested since
            // it arose (the recompute's candidates, the flipped columns, the leaving
            // variables), and the row buffer is zero off its support in both α routes.
            // the differential net (debug builds): every column the carry's support walk would
            // absorb must be on the list — checked before the walk, by the predicate, so a miss
            // names its column.
            #[cfg(debug_assertions)]
            {
                let touched = std::mem::take(&mut self.core.alpha_touched);
                let support: Vec<usize> = if self.core.alpha_dense {
                    (0..self.core.ntot).filter(|&j| alpha[j] != 0.0).collect()
                } else {
                    touched.iter().map(|&j| j as usize).collect()
                };
                for &j in &support {
                    if self.absorb_would_fire(j, q, leaving_var) {
                        assert!(
                            self.dual.absorb_standing_mark[j] != 0,
                            "standing-candidate list missed column {j}: d={:e} alpha={:e} status={:?} \
                             lo={} hi={} dense={} iter={}",
                            self.dual.dual_d[j],
                            alpha[j],
                            self.core.status[j],
                            self.core.lo[j],
                            self.core.hi[j],
                            self.core.alpha_dense,
                            self.core.iters
                        );
                    }
                }
                self.core.alpha_touched = touched;
            }
            let mut standing = std::mem::take(&mut self.dual.absorb_standing);
            if self.core.alpha_dense {
                for &j in &standing {
                    if alpha[j as usize] != 0.0 {
                        absorb(self, j as usize);
                    }
                }
            } else {
                // the touched support against the list's mark: the carry visits every touched
                // column, a cancelled `α_j = 0` included
                let touched = std::mem::take(&mut self.core.alpha_touched);
                for &j in &touched {
                    if self.dual.absorb_standing_mark[j as usize] != 0 {
                        absorb(self, j as usize);
                    }
                }
                self.core.alpha_touched = touched;
            }
            let opt = self.core.opts.optimality_tol;
            let d = &self.dual.dual_d;
            let mark = &mut self.dual.absorb_standing_mark;
            standing.retain(|&j| {
                let keep = crossing_candidate(d[j as usize], opt);
                if !keep {
                    mark[j as usize] = 0;
                }
                keep
            });
            self.dual.absorb_standing = standing;
            self.dual.absorb_standing_walks += 1;
        } else if self.core.alpha_dense {
            if self.dual.absorb_candidates_valid {
                let candidates = std::mem::take(&mut self.dual.absorb_candidates);
                for &j in &candidates {
                    absorb(self, j as usize);
                }
                self.dual.absorb_candidates = candidates;
            } else {
                // The update took its early return on a zero dual step, so no reduced cost moved
                // and it collected nothing. Nothing NEW can have crossed — but a crossing this
                // pass deferred earlier (`absorb_once`, `absorb_bounded`) is still standing, and
                // re-walking keeps those deferral counts exactly what the unfused pass reported.
                for (j, &aj) in alpha.iter().enumerate() {
                    if aj != 0.0 {
                        #[cfg(feature = "iter-profile")]
                        {
                            ip_full_walk_entries += 1;
                        }
                        absorb(self, j);
                    }
                }
            }
        } else if self.dual.absorb_candidates_valid {
            // `absorb_collect_sparse`: the update collected the touched columns whose fresh
            // reduced cost is a `crossing_candidate` — a superset of `crossed`, in touched order
            // — so the survivors are the only columns this pass could absorb.
            let candidates = std::mem::take(&mut self.dual.absorb_candidates);
            for &j in &candidates {
                absorb(self, j as usize);
            }
            self.dual.absorb_candidates = candidates;
            self.dual.absorb_sparse_candidate_walks += 1;
        } else {
            let touched = std::mem::take(&mut self.core.alpha_touched);
            #[cfg(feature = "iter-profile")]
            {
                ip_full_walk_entries += touched.len() as u64;
            }
            for &j in &touched {
                absorb(self, j as usize);
            }
            self.core.alpha_touched = touched;
        }
        #[cfg(feature = "iter-profile")]
        if ip_full_walk_entries > 0 || !self.dual.absorb_candidates_valid {
            // a full walk (no candidates collected: a zero dual step, or the sparse carry path)
            self.dual
                .ip_absorb_full_walks
                .set(self.dual.ip_absorb_full_walks.get() + 1);
            self.dual
                .ip_absorb_full_walk_entries
                .set(self.dual.ip_absorb_full_walk_entries.get() + ip_full_walk_entries);
            self.dual
                .ip_absorb_full_walk_absorbed
                .set(self.dual.ip_absorb_full_walk_absorbed.get() + absorbed.get());
        }
        self.dual.absorbed_crossings += absorbed.get();
        self.dual.absorb_once_deferred += deferred;
        self.dual.absorb_bounded_deferred += bounded_deferred;
        self.core.alpha_buf = alpha;
    }

    /// `collect_crossings`: gather the columns the absorption might want while updating them, so it
    /// does not walk all `n` a second time. Only the dense-α path needs it — the sparse path's
    /// absorption already walks `alpha_touched` rather than the whole buffer, so the extra scan
    /// only ever costs dense-α solves.
    // `collect_crossings`: gather the columns the absorption might want while updating them, so
    // it does not walk all `n` a second time. Only the dense-α path needs it — the sparse path's
    // absorption already walks `alpha_touched` rather than the whole buffer, which is why the
    // scan only ever cost the dense-α cells (measured: air05 1.128, supportcase6 1.244, both
    // bit-identical paths absorbing 0 and 3 crossings).
    fn dual_update_reduced_costs(&mut self, q: usize, leaving_var: usize, collect_crossings: bool) {
        let alpha = std::mem::take(&mut self.core.alpha_buf);
        let delta = self.dual.dual_d[q] / alpha[q];
        // the fold walks the pivot row: all of it when it is dense, its support otherwise.
        let row = if self.core.alpha_dense {
            alpha.len()
        } else {
            self.core.alpha_touched.len()
        };
        self.core.charge(row);
        let mut candidates = std::mem::take(&mut self.dual.absorb_candidates);
        candidates.clear();
        self.dual.absorb_candidates_valid = false;
        if delta != 0.0 {
            if self.core.alpha_dense {
                if collect_crossings {
                    // Every `crossed` arm of the absorption requires `dj != 0` and `|dj| <= opt`,
                    // so this pair of compares is a SUPERSET of its predicate — on a value already
                    // in a register, having just been written. The full test, which needs the
                    // column's status and bounds, then runs over the survivors in the same
                    // ascending-`j` order the second walk visited them in.
                    let opt = self.core.opts.optimality_tol;
                    for (j, (dj, &aj)) in self.dual.dual_d.iter_mut().zip(&alpha).enumerate() {
                        if aj != 0.0 {
                            *dj -= delta * aj;
                            if crossing_candidate(*dj, opt) {
                                candidates.push(j as u32);
                            }
                        }
                    }
                    self.dual.absorb_candidates_valid = true;
                } else {
                    for (dj, &aj) in self.dual.dual_d.iter_mut().zip(&alpha) {
                        if aj != 0.0 {
                            *dj -= delta * aj;
                        }
                    }
                }
            } else if collect_crossings && self.core.opts.dual.absorb_collect_sparse {
                // `absorb_collect_sparse`: the same fused candidate test as the dense path, on
                // the value just written, over the touched support in its own order — the
                // absorption then walks the survivors instead of the support.
                let opt = self.core.opts.optimality_tol;
                for &j in &self.core.alpha_touched {
                    let dj = &mut self.dual.dual_d[j as usize];
                    *dj -= delta * alpha[j as usize];
                    if crossing_candidate(*dj, opt) {
                        candidates.push(j);
                    }
                }
                self.dual.absorb_candidates_valid = true;
            } else {
                for &j in &self.core.alpha_touched {
                    self.dual.dual_d[j as usize] -= delta * alpha[j as usize];
                }
            }
        }
        // Exact pivotal values, independent of the loop above (which may have touched both).
        self.dual.dual_d[q] = 0.0;
        self.dual.dual_d[leaving_var] = -delta;
        self.dual.absorb_zero_step = delta == 0.0;
        if self.absorb_standing_active()
            && crossing_candidate(-delta, self.core.opts.optimality_tol)
        {
            // the leaving variable is skipped by this pass's absorption and re-tested only when
            // a later row touches it
            self.absorb_standing_push(leaving_var);
        }
        self.dual.absorb_candidates = candidates;
        self.core.alpha_buf = alpha;
    }
}

/// Cheap necessary condition for [`crossed`]: a reduced cost that has moved off zero but is still
/// inside the optimality tolerance.
///
/// This is what the reduced-cost update tests while it walks, so the absorption does not have to
/// walk `n` a second time. It **must stay a superset of [`crossed`]** — a column it rejects is one
/// the absorption never sees — which `crossing_candidate_is_a_superset_of_crossed` pins.
#[inline]
pub(super) fn crossing_candidate(dj: f64, opt: f64) -> bool {
    dj != 0.0 && dj.abs() <= opt
}

/// A nonbasic column's reduced cost has crossed its sign but has not left the optimality tolerance,
/// so the recompute would flip it. Which side counts as crossed depends on the bound it sits at.
#[inline]
pub(super) fn crossed(dj: f64, at: NonbasicAt, opt: f64) -> bool {
    match at {
        NonbasicAt::Lower => dj < 0.0 && dj >= -opt,
        NonbasicAt::Upper => dj > 0.0 && dj <= opt,
        NonbasicAt::Zero => dj != 0.0 && dj.abs() <= opt,
    }
}

#[cfg(test)]
mod absorb_predicate_tests {
    use super::{NonbasicAt, crossed, crossing_candidate};

    /// The fused reduced-cost walk pushes a column only when [`crossing_candidate`] holds, and the
    /// absorption then decides with [`crossed`]. If the cheap test ever stops implying the real
    /// one, the absorption silently stops seeing columns it used to absorb — a behaviour change
    /// with no compile error, no assertion, and no visible symptom beyond a moved pivot path.
    ///
    /// Exhaustive over the bound states, and over reduced costs placed on both sides of zero and
    /// of the tolerance, including exactly on it. `crossed` is the source of truth; the candidate
    /// filter is what has to keep up with it.
    #[test]
    fn crossing_candidate_is_a_superset_of_crossed() {
        let opt = 1e-7_f64;
        let magnitudes = [
            0.0,
            f64::MIN_POSITIVE,
            1e-30,
            opt * 0.5,
            opt * (1.0 - f64::EPSILON),
            opt,
            opt * (1.0 + f64::EPSILON),
            opt * 2.0,
            1.0,
            f64::MAX,
            f64::INFINITY,
        ];
        for at in [NonbasicAt::Lower, NonbasicAt::Upper, NonbasicAt::Zero] {
            for m in magnitudes {
                for dj in [m, -m] {
                    assert!(
                        !crossed(dj, at, opt) || crossing_candidate(dj, opt),
                        "crossed({dj:e}, {at:?}) but the candidate filter rejects it: the fused \
                         walk would never offer this column to the absorption"
                    );
                }
            }
        }
    }

    /// NaN must not be routed either way. It cannot be `crossed` (every comparison is false), so
    /// the implication holds trivially — the assertion here is that neither predicate *panics* or
    /// quietly admits it, since a NaN reduced cost reaching `record_cost_shift` would poison the
    /// perturbation for the rest of the solve.
    #[test]
    fn a_nan_reduced_cost_is_never_crossed() {
        let opt = 1e-7_f64;
        for at in [NonbasicAt::Lower, NonbasicAt::Upper, NonbasicAt::Zero] {
            assert!(!crossed(f64::NAN, at, opt));
        }
        assert!(!crossing_candidate(f64::NAN, opt));
    }
}

#[cfg(test)]
mod maintained_scan_tests {
    use super::{ScanBest, Solver};

    /// The scan before it skipped feasible rows: every row scored, the strict-`>` argmax.
    fn reference<const DSE: bool, const PE: bool>(
        viol: &[f64],
        w: &[f64],
        compat: &[bool],
    ) -> (ScanBest, ScanBest) {
        let (mut best, mut best_score): (ScanBest, f64) = (None, 0.0);
        let (mut comp, mut comp_score): (ScanBest, f64) = (None, 0.0);
        for (i, &d) in viol.iter().enumerate() {
            let score = if DSE { d * d / w[i] } else { d.abs() };
            if score > best_score {
                best_score = score;
                best = Some((i, score));
            }
            if PE {
                let gated = score * f64::from(u8::from(compat[i]));
                if gated > comp_score {
                    comp_score = gated;
                    comp = Some((i, gated));
                }
            }
        }
        (best, comp)
    }

    fn same(a: (ScanBest, ScanBest), b: (ScanBest, ScanBest)) -> bool {
        let eq = |x: ScanBest, y: ScanBest| match (x, y) {
            (None, None) => true,
            (Some((i, s)), Some((j, t))) => i == j && s.to_bits() == t.to_bits(),
            _ => false,
        };
        eq(a.0, b.0) && eq(a.1, b.1)
    }

    /// Skipping a row whose cached gap is `0.0` must leave both picks bit-identical, including
    /// against the weights that make `0·0/w` something other than `+0.0`: a zero weight (NaN), a
    /// negative one (`-0.0`), an infinite one, and an all-feasible column (no pick at all).
    #[test]
    fn skipping_feasible_rows_keeps_the_pick() {
        let gaps = [0.0, -0.0, 1e-9, -1e-9, 0.5, -2.0, 3.0, 0.0, -3.0];
        let weights = [1.0, 0.0, -1.0, f64::INFINITY, 1e-300, 4.0, 0.25, 1e300, 9.0];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let m = 1 + (next() % 24) as usize;
            let viol: Vec<f64> = (0..m).map(|_| gaps[(next() % 9) as usize]).collect();
            let w: Vec<f64> = (0..m).map(|_| weights[(next() % 9) as usize]).collect();
            let compat: Vec<bool> = (0..m).map(|_| next() % 2 == 0).collect();
            assert!(same(
                Solver::maintained_scan::<true, true>(&viol, &w, &compat),
                reference::<true, true>(&viol, &w, &compat)
            ));
            assert!(same(
                Solver::maintained_scan::<true, false>(&viol, &w, &[]),
                reference::<true, false>(&viol, &w, &[])
            ));
            assert!(same(
                Solver::maintained_scan::<false, true>(&viol, &[], &compat),
                reference::<false, true>(&viol, &[], &compat)
            ));
            assert!(same(
                Solver::maintained_scan::<false, false>(&viol, &[], &[]),
                reference::<false, false>(&viol, &[], &[])
            ));
        }
    }
}
