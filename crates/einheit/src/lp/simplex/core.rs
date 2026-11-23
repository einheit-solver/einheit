//! The **simplex core** — the per-pivot machinery both drivers share (Phase 4).
//!
//! [`SimplexCore`] is the state a simplex pivot needs *regardless of which driver is pivoting*: the
//! model in solver coordinates (`[A | −I]`, the internal costs and boxes), the basis statement
//! (`status`/`basis`/`x`), the two structural seams the per-pivot linear algebra runs through —
//! [`Basis`] (Seam F, the factorization) and [`SolveOrchestrator`] (Seam O, how the FTRAN/BTRAN
//! steps are dispatched, ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds))) — the reusable FTRAN/BTRAN and
//! pivot-row scratch, and the factorization/iteration counters.
//!
//! It is deliberately **driver-agnostic**: nothing here knows about dual steepest-edge weights,
//! bound-flip phase 1, Devex reference frames, or a ratio test. Those live with the driver that
//! owns them. That split is what lets a driver own its strategies' state instead of one monolith holding
//! every strategy's state at once: a driver composes the core it pivots against, rather than
//! inheriting it.
//!
//! ## Two strategies, resolved once per solve
//!
//! The core holds exactly the two strategies the **per-pivot** path crosses — the factorization and the
//! orchestrator — as components resolved before the first pivot (`Box<dyn Basis + Send>`,
//! `Box<dyn SolveOrchestrator + Send>`). Each FTRAN, BTRAN or update is one call through the component's
//! table, never one per entry of a solve. The *policy* strategies (pricer, ratio test, phase 1) belong to the **driver**, not to the
//! core — the core never dispatches on them.
//!
//! ## This phase: state, not behaviour
//!
//! Phase 4 carves the core's **state** out of the driver monolith; the methods that read it
//! still live on the driver (`impl Solver`), reaching it through `self.core`. So no floating-point
//! operation moves and the carve is byte-identical by construction, verified by the
//! refactor-gate fingerprint. The per-pivot plumbing methods (`refactorize_basis`, `apply_step`,
//! FTRAN/BTRAN) migrate onto `impl SimplexCore` in the follow-on phase, once the driver-owned state
//! they touch has moved to its driver.

use super::*;

/// The per-pivot machinery every simplex driver shares — model, basis statement, the [`Basis`] /
/// [`SolveOrchestrator`] seams, the reusable solve scratch, and the factorization counters.
///
/// See the [module docs](self) for why this is split out of the driver and what stays behind.
pub(super) struct SimplexCore<'a> {
    pub(super) lp: &'a Model,
    pub(super) opts: &'a Options,

    pub(super) n: usize,    // structural variables
    pub(super) m: usize,    // rows == logical variables
    pub(super) ntot: usize, // n + m

    /// Internal (minimization) objective cost per variable, length `ntot`. Logical vars cost 0.
    /// This is `c` negated when the model sense is `Maximize`.
    pub(super) cost: Vec<f64>,
    /// Lower/upper box per variable (structural then logical), length `ntot`.
    pub(super) lo: Vec<f64>,
    pub(super) hi: Vec<f64>,
    /// **The per-variable dual tolerance the FINAL optimality read and the primal cleanup
    /// judge by**: `optimality_tol / max(1, 1/√(max|a_ij|·min|a_ij|))` for a structural column, the
    /// plain `optimality_tol` for a logical. A reduced cost is an objective rate *per unit of x_j*,
    /// and a column with small coefficients moves its rows little per unit, so its feasible reach is
    /// large and a tolerance-level `d̄_j` on it buys a large objective error: pilot87's vertex at the
    /// absolute 1e-7 sat 4.8e-4 (1.6e-6 relative) above the optimum on two columns with `|a| ~ 0.1`,
    /// `|d̄| ~ 1e-8`, reach 6e3. HiGHS reaches the optimum because it prices in *scaled* space, where
    /// the same 1e-7 on `d̄_j·c_j` is `1e-7/c_j` in original units (`c_j = 1/√(max·min)`, the
    /// geometric-mean column factor) — and its unscaled refinement caps the other direction at 1e-7,
    /// so its effective tolerance is the **tighter** of the two. This vector is that: the scaled-space
    /// tolerance for columns whose factor would tighten it, never looser than the absolute one. Only
    /// the final read and the cleanup consult it — the dual loop's own repairs keep the absolute
    /// tolerance (a loop-health criterion, and the synthetic phase-1 rounds flip at it).
    pub(super) dual_tol: Vec<f64>,

    /// **The final feasibility audit failed**: a loop concluded `Optimal` but the returned
    /// point violates the model at the engine tolerance; the status was downgraded
    /// ([`StopReason::InfeasiblePoint`](crate::lp::solution::StopReason::InfeasiblePoint)).
    pub(super) infeasible_point: bool,
    /// The dual loop stopped because it rebuilt the factorization on most of its last pivots
    /// ([`StopReason::RefactorChurn`](crate::lp::solution::StopReason::RefactorChurn)).
    pub(super) refactor_churn: bool,
    /// The name of the first controller that asked the solve to stop
    /// ([`StopReason::Stopped`](crate::lp::solution::StopReason::Stopped)); `None` while none has.
    pub(super) stopped_by: Option<String>,
    /// `status[k]` — basic / nonbasic-at-bound. Length `ntot`.
    pub(super) status: Vec<VarStatus>,
    /// The `m` basic variable indices, `basis[i]` is the variable basic in row `i`.
    pub(super) basis: Vec<usize>,
    /// Current value of every variable, length `ntot` (kept consistent with the basis).
    pub(super) x: Vec<f64>,

    /// The pluggable basis factorization (sparse LU / dense inverse), maintained across pivots
    /// (ADR 0002 (Pluggable strategies)).
    pub(super) basis_fact: Box<dyn Basis + Send>,
    /// `basis_fact` factors `basis` as it stands (a persisted handle's factorization, or a solve
    /// that has refactorized at least once). False on a fresh solver until the first factorize.
    pub(super) lu_valid: bool,
    /// The pluggable **per-pivot solve orchestrator**
    /// (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds)),
    /// Seam O): how the FTRAN/BTRAN solves are dispatched against [`Basis`]. The default [`Serial`]
    /// is a zero-sized pass-through, so the default composition is byte-identical to a direct call.
    // The pluggable **per-pivot solve orchestrator** (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds)), Seam O): how the FTRAN/BTRAN
    // solves are dispatched against [`Basis`]. The carry [`Serial`]
    // is a zero-sized pass-through, so the default composition is byte-identical to a direct call.
    pub(super) orchestrator: Box<dyn SolveOrchestrator + Send>,
    /// Dense scratch RHS for FTRAN/BTRAN, length `m`; reused to avoid per-iteration allocation.
    pub(super) rhs_buf: Vec<f64>,
    /// Dense scratch result for FTRAN/BTRAN, length `m`; reused likewise.
    pub(super) out_buf: Vec<f64>,

    /// Hyper-sparse working vectors for the Devex pivot-row solve (`ρ = e_rᵀ B⁻¹`): the unit RHS
    /// `e_row` and the BTRAN result `ρ`, both dual-form ([`SparseVec`]) and reused across pivots so
    /// the pivot-row BTRAN never allocates. `ρ` comes back hyper-sparse on the big LPs (its support
    /// is most of the projection's saving).
    pub(super) e_buf: SparseVec,
    pub(super) rho_buf: SparseVec,
    /// **seam handshake**: the row whose `ρ = B⁻ᵀe_row` currently sits in [`rho_buf`]
    /// (set by the one writer, [`btran_leaving_row`](Self::btran_leaving_row); consumed by
    /// `apply_step`'s factorization update, which clears it — ρ is never valid across a pivot).
    /// `Some(row)` ⇒ the dual spine's CHUZR selection BTRAN produced ρ for `row` under the
    /// current basis `B` (still true after a mid-iteration refactorize — same `B`, fresh
    /// factors). The primal loops never set it, so they route through plain `update`.
    ///
    /// [`rho_buf`]: Self::rho_buf
    pub(super) rho_row: Option<usize>,
    /// **x_B generation counter.** Bumped by every **wholesale** rewrite of the basic
    /// values or their feasibility frame (`recompute_basic_values`, the phase-1 synthetic-bound
    /// swaps, the flip re-seats, the repair evictions) — anything that can change row
    /// feasibility *without* going through `apply_step`'s incremental column-support touches.
    /// The dual CHUZR candidate set records the epoch it was built against and rebuilds on
    /// mismatch (a rebuild is exactly today's full sweep — graceful degradation, never wrong).
    /// Monotone; wrap is unreachable (`u64`).
    pub(super) xb_epoch: u64,
    /// class-routed entering-column FTRAN scratch: the sparse seed built from `a_q`'s `(row, val)`
    /// pairs. Reused across pivots — no per-pivot allocation on the routed path.
    /// **Pooled BFRT flip buffers.** Fresh `vec![0.0; m]` buffers on every call would cost two
    /// mallocs plus two `O(m)` memsets per bound-flip step. `bfrt_rhs` is kept zero between calls
    /// by clearing exactly the rows the last call touched (`bfrt_touched`); `bfrt_col` needs no
    /// clearing at all, because the dense FTRAN overwrites all `m` entries.
    /// seam: route the BFRT flip FTRAN sparsely. Default `false`.
    // class-routed entering-column FTRAN scratch: the sparse seed built from `a_q`'s
    // `(row, val)` pairs. Reused across pivots — no per-pivot allocation on the routed path.
    // **Pooled BFRT flip buffers.** `apply_bound_flips` allocated two fresh `vec![0.0; m]`
    // on *every* call — two mallocs plus two `O(m)` memsets per bound-flip step, on a path HiGHS
    // runs out of a reused a reusable sparse workspace. `bfrt_rhs` is kept zero between calls by clearing exactly the
    // rows the last call touched (`bfrt_touched`); `bfrt_col` needs no clearing at all, because the
    // dense FTRAN overwrites all `m` entries.
    // seam: route the BFRT flip FTRAN sparsely. Default `false` — the carry.
    pub(super) long_step_flip_sparse: bool,
    pub(super) bfrt_rhs: Vec<f64>,
    pub(super) bfrt_col: Vec<f64>,
    pub(super) bfrt_touched: Vec<usize>,
    /// sparse arm: the aggregated flip RHS and its FTRAN image, in sparse form.
    pub(super) bfrt_rhs_sp: SparseVec,
    pub(super) bfrt_col_sp: SparseVec,
    pub(super) col_rhs_buf: SparseVec,
    /// the dual-form result of the class-routed entering-column FTRAN (its dense `values`
    /// is the column image the callers consume). Reused across pivots.
    pub(super) col_out_buf: SparseVec,
    /// **The entering column's support, captured from the sparse route.** The DSE weight
    /// sweep updates each row independently (`w[i]` depends only on `alpha_i`, `tau[i]`, `w[i]` —
    /// no accumulator across rows), so visiting the support instead of `0..m` is **bit-identical**,
    /// not merely same-optimum. Measured dead scan: 80bau3b touches 2021 entries to perform 33
    /// updates (mean support/m = 0.016), and 98.6% of its entering FTRANs route sparse.
    ///
    /// Valid **only** for the pivot whose sparse-routed `ftran_col` filled it: armed there and
    /// retired by the dense route, exactly like [`Basis::arm_spike_stash`]'s protocol (ADR 0030 (the FT update reuses the entering FTRAN's intermediate instead of recomputing it)).
    /// A stale support would silently skip weight updates, so absence must fall back to the scan,
    /// never be assumed empty.
    pub(super) col_support: Vec<u32>,
    /// Whether [`col_support`](Self::col_support) describes the column most recently returned by
    /// `ftran_col`. False after a dense-routed solve.
    pub(super) col_support_valid: bool,
    /// the dense-route seed buffer, **support-clean by invariant** (zeroed over `cols[q]`
    /// after each use — O(nnz), never O(m)).
    /// the entering-column buffer pool (one slot — the pivot loop holds at most one column
    /// at a time). Filled by [`recycle_col`](SimplexCore::recycle_col); never zeroed.
    pub(super) col_pool: Vec<f64>,
    /// Whether [`col_out_buf`](Self::col_out_buf)'s `values` are out on loan as the column
    /// [`ftran_col`](Self::ftran_col) last returned. The routed solve's dual-form image is handed
    /// to the caller by moving the vector, not by an `m`-length copy; the support stays behind in
    /// `col_out_buf.index`, so when [`recycle_col`](Self::recycle_col) brings the same buffer home
    /// the next solve's `clear()` zeroes exactly those positions. A column that never comes home
    /// costs one fresh zeroed buffer on the next call, like the pool it rides beside.
    pub(super) col_out_lent: bool,
    /// Dense pivot-row scratch `α_j = ρᵀ a_j`, length `ntot`; reused and zeroed in `O(touched)` via
    /// [`alpha_touched`](Self::alpha_touched) so the projection never allocates or sweeps `ntot`.
    pub(super) alpha_buf: Vec<f64>,
    /// CSR row-view of `[A | −I]` for the fully sparse projection (see [`RowView`]). Built only
    /// when the pricer asks for pivot rows (Devex) — Dantzig never pays for it.
    pub(super) row_view: Option<RowView>,
    /// The flat CSC of [`Self::cols`] — same entries, same per-column order, one contiguous
    /// allocation per lane. Read by the `x_B` resync, whose assembly walks a large share of the
    /// columns per call and paid a dependent load per column against `cols`.
    pub(super) col_csc: ColCsc,
    /// Scratch: the scatter's `(j·2^RANK_BITS + rank, ρ_r·a_rj)` pairs, sorted so each `α_j`'s
    /// products are summed in the dense sweep's exact (storage) order — bit-identical sums, not
    /// merely the same support. Reused so the projection never allocates.
    pub(super) scatter_buf: Vec<(u64, f64)>,
    /// Scratch: the same products regrouped into per-column runs as `(rank, value)`. Each
    /// run is rank-ordered in place before it is summed, which is what keeps the sparse path
    /// bit-identical to the dense sweep without a global sort.
    pub(super) scatter_dst: Vec<(u32, f64)>,
    /// Scratch: per-column product count for the current projection, `ntot`-sized. Reset to
    /// zero column-by-column as each run is consumed, so it never costs an `O(ntot)` clear.
    pub(super) col_count: Vec<u32>,
    /// Scratch: per-column write cursor into `scatter_dst`, `ntot`-sized. Rewritten from
    /// `col_count` on every projection, so it needs no clearing.
    pub(super) col_cursor: Vec<u32>,
    /// Scratch: every `α` position the previous scatter wrote. Zeroing exactly these before the
    /// next scatter keeps `alpha_buf` all-zero off the live support without an `O(ntot)` clear.
    pub(super) alpha_touched: Vec<u32>,
    /// Scratch (`Options::price_accumulate`): one bit per column, set as the row-wise accumulate
    /// arm touches `α_j`, then walked word-by-word to emit `alpha_touched` in ascending `j` — an
    /// `O(ntot/64 + touched)` order the ratio test needs, where a sort would be `O(t log t)`.
    /// All-zero between projections (the walk clears each word it reads).
    pub(super) alpha_bits: Vec<u64>,
    /// **`Options::price_accumulate` firing counter** — projections the row-wise accumulate paths
    /// served (hyper-sparse tracked + medium untracked). `0` with the option off (its paths are
    /// then the rank-ordered scatter and the sweep), so a same-optimum test can prove the option
    /// engaged. One `+= 1` on the option's own branch — nothing when off. Surfaced on
    /// [`Solution::price_accumulate_projections`].
    // **`Options::price_accumulate` firing observable** — projections the row-wise accumulate arms
    // served (hyper-sparse tracked + medium untracked). `0` under the carry (its arms are the
    // rank-ordered scatter and the sweep), so a same-optimum gate can prove the lever engaged.
    // One `+= 1` on the lever's own branch — nothing when off. Surfaced on
    // [`Solution::price_accumulate_projections`].
    pub(super) price_accumulate_projections: u64,
    /// `alpha_buf` currently holds a full dense-sweep write (every entry live, no touched
    /// record), so the next scatter must clear it wholesale before relying on zeros-off-support.
    pub(super) alpha_dense: bool,

    /// **decomposition probe (measurement-only, `iter-profile`).** Which arm
    /// [`Self::project_pivot_row`] took, and — in the dense arm — how many `(row, value)` pairs it
    /// STEPPED OVER against how many it actually multiplied.
    ///
    /// The dense arm's `rr != 0.0` guard removes the *multiply*, never the load or the loop step,
    /// so `1 − multiplied / visited` is the share a `supp(ρ)`-driven form would never touch at all
    /// — the removable half of the block's cost. Counting only the surviving multiply would make
    /// that fraction unmeasurable by construction (the denominator trap: a per-step
    /// cost in the LU kernel must divide by the bump, not by `m`), which is why
    /// `visited` counts the trip and not the product.
    ///
    /// The field itself is gated, so a default release build has neither the counter nor its
    /// arithmetic — `alpha_dense` above is the routing state the solver genuinely needs and stays
    /// ungated.
    #[cfg(feature = "iter-profile")]
    pub(super) proj_sparse_arm: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) proj_dense_arm: u64,
    /// Σ `|supp ρ|` over projections — against the `m / DENSITY_DEN` bar, so a *near-miss* route is
    /// visible rather than just the binary outcome.
    #[cfg(feature = "iter-profile")]
    pub(super) proj_rho_supp_sum: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) proj_dense_visited: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) proj_dense_multiplied: u64,
    /// **How sparse the pivot row actually is** (measurement-only, `iter-profile`) — `nnz(α)`
    /// summed over projections, against `proj_alpha_ntot_sum` (the `ntot` each was taken over).
    ///
    /// The row-wise path that runs when `ρ` is between the hyper-sparse bar and `PRICE_COL_DENSITY`
    /// **asserts** that "the result touches most columns, so tracking them buys the ratio test
    /// nothing", and drops the touched record on that basis. That assertion has never been
    /// measured, and it decides the wide-form pivot question: if `α` is sparse on a wide model, the
    /// ratio-test collect and the dual update can both run over its support instead of over all
    /// `n`. If `α` is genuinely dense, the sweep is the work and the remaining cost is per entry.
    // The row-wise arm that runs when `ρ` is between the hyper-sparse bar and
    // `PRICE_COL_DENSITY` **asserts** that "the result touches most columns, so tracking them
    // buys the ratio test nothing", and drops the touched record on that basis. That assertion
    // has never been measured, and it is the hinge of the wide-form pivot question: if `α` is
    // sparse on a wide model, the ratio-test collect and the dual update can both run over its
    // support instead of over all `n`, which is 1.21 ms of support10's 2.6 ms pivot. If `α` is
    // genuinely dense, the sweep IS the work and the lever is per-entry cost instead.
    #[cfg(feature = "iter-profile")]
    pub(super) proj_alpha_nnz_sum: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) proj_alpha_ntot_sum: u64,
    /// Projections whose `α` was under 10% dense — the share a support-only collect could serve.
    #[cfg(feature = "iter-profile")]
    pub(super) proj_alpha_sparse_calls: u64,

    /// **x_B resync split (measurement-only, `iter-profile`).** The three parts of
    /// [`Self::recompute_basic_values`] — the `N x_N` right-hand-side assembly, the FTRAN, and the
    /// scatter back into `x` — timed separately, plus what the assembly actually walked.
    ///
    /// The leg table charges the whole resync to `ptail_longchain` / `ptail_periodic` /
    /// `ptail_rebuild`, which cannot say whether the assembly is bound by **dereferencing** the
    /// column store or merely by **scanning** `0..ntot` past columns whose `x_k` is zero. Those
    /// two have different cures and only one of them is a data-layout change, so `cols_deref`
    /// (columns whose entries were actually walked) against `calls * ntot` is the discriminator —
    /// counted on the branch that already runs, never as a new scan.
    #[cfg(feature = "iter-profile")]
    pub(super) xb_asm_nanos: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) xb_ftran_nanos: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) xb_scatter_nanos: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) xb_calls: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) xb_cols_deref: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) xb_nnz_touched: u64,

    pub(super) iters: u64,
    /// **The work this solve's own passes have done**, in deterministic units — one an element:
    /// a pass over an `m`- or `ntot`-length vector counts its length (its support when it walks
    /// only that), a PRICE counts the matrix entries it reads, a candidate scan the candidates
    /// it reads, a rebuild of the reduced costs the matrix and the columns. The factorization
    /// counts its own solves, updates and rebuilds ([`Basis::work`]); [`work_done`](Self::work_done)
    /// adds the two. Algorithm-essential state, not instrumentation: the small-basis route's race
    /// prices its rounds by it, so it is never gated (`instrumentation-gating` §3), and every
    /// charge is one add per pass, never one per element.
    pub(super) work: u64,
    /// The factorization's own count ([`Basis::work`]) when this solver was built — the solve's
    /// share is the difference (a persisted factorization carries its count across solves).
    pub(super) lu_work_base: u64,
    /// The work at which the solve stops with [`Status::IterationLimit`], read beside
    /// `max_iters` at the top of every simplex loop. `u64::MAX` — the default, and every solve
    /// but a round of the small-basis route's race — never stops and skips the read.
    pub(super) work_cap: u64,
    /// The pivot count at which the solve pauses with [`Status::IterationLimit`] — the first round
    /// of the route's race, which the shipped child's paused solver runs in pivots rather than
    /// work. `u64::MAX` on every other solve. Unlike `max_iters` it is the race's own cut: a
    /// solve paused here resumes in place.
    pub(super) round_iter_cap: u64,
    /// The primal pricing's tolerance as a share of each column's own (`dual_tol`): `1.0` but in
    /// the exact final cleanup of the cost-shift path, which prices at
    /// [`EXACT_CLEANUP_TOL_FACTOR`](super::driver::EXACT_CLEANUP_TOL_FACTOR) of it.
    pub(super) pricing_tol_factor: f64,
    /// **stall budget.** Consecutive dual pivot ATTEMPTS that committed nothing — incremented
    /// once per attempt, reset to 0 on every commit. A healthy loop resets it constantly; a stalling
    /// one grows it monotonically, which is the discriminator every commit-keyed sensor misses.
    ///
    /// Ungated: a budget reads it at run time, so it is state the solver needs rather than
    /// instrumentation (`instrumentation-gating` §3). One `+= 1` on a path that already runs a
    /// projection.
    pub(super) stall_since_commit: u64,
    /// The high-water mark of [`Self::stall_since_commit`] over the solve — the measurement that
    /// picks the budget's constant, since a bar must clear the *healthy* tail and no census has
    /// measured that (the grinders' totals say nothing about how long a legitimate degenerate
    /// stretch runs between commits).
    pub(super) max_stall_since_commit: u64,
    /// Wall-clock deadline derived from [`Options::time_limit`] at construction; `None` when no
    /// limit is set, so the common (unlimited) path never reads the clock. Checked by
    /// `hit_resource_limit` at the top of every simplex loop — one
    /// `Instant::now()` per *iteration* (an FTRAN/BTRAN dwarfs a clock read), never per inner step.
    pub(super) deadline: Option<std::time::Instant>,
    /// How many times the **residual-triggered** refactorize fired (the `refactorize_if_drifted`
    /// path: entering-column FTRAN residual past `REFACTOR_RESIDUAL_TOL`). Diagnostics only —
    /// surfaced on [`Solution::residual_refactorizes`]. Distinct from eta-budget / singular-update /
    /// startup refactorizes, which are a different mechanism and are not counted here. Lets a gate
    /// assert the drift trigger *demonstrably fired* and feeds Forrest–Tomlin's
    /// refactorize-frequency telemetry.
    pub(super) residual_refactorizes: u64,
    /// Refactorizes the periodic `x_B` resync's measured drift asked for
    /// (`Options::rebuild_on_drift`): the resync replaced a drift above the quiet bar and
    /// requested the next pivot's rebuild. Surfaced on [`Solution::drift_refactorizes`].
    pub(super) drift_refactorizes: u64,
    /// How many times the factorization's threshold-pivoting tolerance was **escalated** on
    /// numerical trouble (`Options::pivot_threshold_escalation`): the α cross-check fired within
    /// `PIVOT_ESCALATION_UPDATE_WINDOW` etas of a rebuild, and the next rebuild was built at a
    /// larger τ. Guard-only: `0` with the option off. Surfaced on
    /// [`Solution::pivot_threshold_escalations`].
    // How many times the factorization's threshold-pivoting tolerance was **escalated** on
    // numerical trouble (`Options::pivot_threshold_escalation`, the same escalation HiGHS
    // runs): the α cross-check fired within
    // `PIVOT_ESCALATION_UPDATE_WINDOW` etas of a rebuild, and the next rebuild was built at a
    // larger τ. Guard-only: `0` under the carry. Surfaced on
    // [`Solution::pivot_threshold_escalations`].
    pub(super) pivot_threshold_escalations: u64,
    /// How many **eta-budget / singular-update** refactorizes fired (the post-pivot
    /// `!updated || needs_refactorize()` path). Surfaced on [`Solution::eta_budget_refactorizes`];
    /// this is the refactorize frequency Forrest–Tomlin cuts. Diagnostics only.
    pub(super) eta_budget_refactorizes: u64,
    /// **Total** from-scratch factorizations, incremented inside `refactorize_basis` so it
    /// catches every trigger at the one choke point. Partitions exactly by trigger: startup +
    /// residual + eta-budget + [`other`](Self::other_refactorizes). `singular_repairs` is an
    /// overlay on those triggers, not a partition member. Surfaced on [`Solution::refactorizes`].
    /// Diagnostics only.
    pub(super) refactorizes: u64,
    /// **LU-fill characterization.** Peak `nnz(L) + nnz(U)` of the base factors over every
    /// refactorize this solve — the densest the ordering ever made the factors. With `lu_fill_sum`
    /// (their total) and `refactorizes` (their count) this gives the mean factor fill, the metric for
    /// the presolve-on densification (`ganges`/`25fv47`): a sparser reduced matrix that nonetheless
    /// factorizes denser. Sampled at the `refactorize_basis` choke point; diagnostics only,
    /// bit-identical (read-only `Basis::base_lu_nnz`).
    pub(super) lu_fill_peak: u64,
    /// `nnz(L)+nnz(U)` of the **first** from-scratch factorization — the synthetic clock's own
    /// denominator at the moment it starts running. Unlike the peak and the sum, this is
    /// arm-invariant: the initial factor precedes any clock decision, so every α arm sees the
    /// same value, which is what lets an instance-adaptive unit read it as a feature rather than as
    /// an outcome. `0` until the first factorization lands.
    pub(super) lu_fill_first: u64,
    /// Sum of base `nnz(L) + nnz(U)` over every refactorize this solve (see `lu_fill_peak`). Mean
    /// per-factor fill = `lu_fill_sum / refactorizes`. Diagnostics only.
    pub(super) lu_fill_sum: u64,
    /// How many **x_B long-chain resyncs** fired — pivots where the eta chain entered the final
    /// `XB_RESYNC_MARGIN` steps before the budget and triggered a from-scratch basic-values resync
    /// (distinct from the periodic-64 path). Surfaced on [`Solution::xb_resyncs`]; lets a gate
    /// assert the drift guard demonstrably fires on a budget-150 ill-conditioned solve.
    /// Diagnostics only.
    pub(super) xb_resyncs: u64,
    /// **Adaptive long-chain cadence state** ([`Options::resync_margin_adaptive`]): how long the
    /// current skip run is, and how much of it is left. `skip_run` doubles (plus one) after every
    /// firing that replaced a quiet drift and drops to `0` after one that did not; `skips_left`
    /// counts down over the firing opportunities the guard then passes over. Both stay `0` when the
    /// cadence is off, and neither is read there.
    pub(super) xb_lc_skip_run: u32,
    pub(super) xb_lc_skips_left: u32,
    /// How many long-chain firing opportunities the adaptive cadence **passed over** — the option's
    /// firing counter, and `0` under the positional cadence by construction. Surfaced on
    /// [`Solution::xb_adaptive_skips`]. Diagnostics only.
    // How many long-chain firing opportunities the adaptive cadence **passed over** — the lever's
    // firing observable, and `0` under the positional carry by construction. Surfaced on
    // [`Solution::xb_adaptive_skips`]. Diagnostics only.
    pub(super) xb_adaptive_skips: u64,
    /// **Adaptive periodic cadence state** ([`Options::resync_period_adaptive`]) — the same pair as
    /// the long-chain one above, kept apart because the two triggers fire at different rates and
    /// one shared run would let the every-64 trigger decide for the every-pivot one. Both stay `0`
    /// when the flag is off, and neither is read there.
    pub(super) xb_pp_skip_run: u32,
    pub(super) xb_pp_skips_left: u32,
    /// How many periodic firing opportunities the adaptive periodic cadence **passed over** — its
    /// firing counter, `0` under the default cadence by construction. Surfaced on
    /// [`Solution::xb_periodic_skips`]. Diagnostics only.
    // How many periodic firing opportunities the adaptive periodic cadence **passed over** — its
    // firing observable, `0` under the carry by construction. Surfaced on
    // [`Solution::xb_periodic_skips`]. Diagnostics only.
    pub(super) xb_periodic_skips: u64,
    /// **Drift measured at the last [`recompute_basic_values`](Self::recompute_basic_values)**:
    /// `max_i |x_B_maintained[i] − x_B_recomputed[i]|` over the `m` basic rows,
    /// taken **before** the recompute overwrites the maintained vector. This is the quantity every
    /// resync guard exists to bound, read at the moment a guard replaces the vector — so it is what
    /// the guard actually prevented, rather than the downstream wrong answer that drift sometimes
    /// causes. Two readers: the `stats` census buckets it, and the adaptive cadence
    /// ([`Options::resync_margin_adaptive`]) decides on it — which is why the field is not itself behind
    /// the `stats` gate. **The scan that fills it is**, and it runs only when one of the two
    /// readers exists; with neither, `recompute_basic_values` touches nothing extra.
    pub(super) xb_last_drift: f64,
    /// **Long-chain guard drift census** (feature `stats`): the largest drift the guard ever
    /// replaced, and its distribution by decade — `[≤1e-12, ≤1e-10, ≤1e-9, ≤1e-8, ≤1e-7, >1e-7]`.
    /// The last bucket is the one that matters: a firing whose drift exceeds the primal
    /// feasibility tolerance is a firing that could have changed a ratio-test decision.
    #[cfg(feature = "stats")]
    pub(super) xb_lc_drift_max: f64,
    #[cfg(feature = "stats")]
    pub(super) xb_lc_drift_buckets: [u64; 6],
    /// The same census for the periodic short-chain resync, so the two cadences are comparable.
    #[cfg(feature = "stats")]
    pub(super) xb_pp_drift_max: f64,
    #[cfg(feature = "stats")]
    pub(super) xb_pp_drift_buckets: [u64; 6],
    /// How many pivot commits folded `x_B` over the entering column's **armed support** instead of
    /// the dense 0..m scan — the slipstream member-2 non-vacuity observable, surfaced on
    /// [`Solution::xfold_sparse_folds`]. Zero whenever [`Options::slipstream_sparse_basic_update`] is off or no
    /// support was armed (the dense FTRAN route). Diagnostics only.
    pub(super) xb_sparse_folds: u64,
    /// How many **periodic short-chain `x_B` resyncs** fired — the every-`XB_RESYNC_PERIOD`
    /// (compiled 64, seam-overridable) from-scratch basic-values recompute off the margin window.
    /// Surfaced on [`Solution::xb_periodic_resyncs`]; the sweep seam's non-vacuity observable —
    /// a knob that cannot be shown to have fired is not one worth shipping. Diagnostics only.
    pub(super) xb_periodic_resyncs: u64,
    /// **basis repairs.** How many mid-solve singular refactorizes were *repaired* by
    /// rank-completion with logicals (rather than aborting the solve with `IterationLimit`): each is
    /// one singular event where [`Basis::dependent_rows`] returned a non-empty deterministic
    /// dependent set, the driver substituted the logical `−eᵣ` for each dependent basic column, and
    /// the confirming exact refactorize succeeded. Surfaced on [`Solution::singular_repairs`] so a
    /// gate can assert the repair path demonstrably fired on the `25fv47` dual+cap8 case. 0 on every
    /// solve that never goes singular. Diagnostics only.
    pub(super) singular_repairs: u64,
    /// The pivot sets `(position, row)` of this solve's singular repairs, one per repair. A
    /// repair that would repeat one of them is declined: the solve has come back to the
    /// dependent columns it already replaced (see `repair_singular_basis`). Empty on every solve
    /// that never goes singular.
    pub(super) repaired_pivots: Vec<Vec<(usize, usize)>>,
    /// **Other (uncategorized-trigger) refactorizes.** From-scratch rebuilds through the
    /// `refactorize_basis` choke point under none of the named triggers — the dual-loop
    /// cycle-break, the no-entering / no-leaving drift-retry reinverts, the post-handoff
    /// primal-cleanup pre-factor, the primal no-progress retry, and the bound-flip→cost-shift
    /// fallback reset. Bumped at each call site right where `refactorizes` increments (mirroring
    /// `eta_budget_refactorizes`), it is the fourth trigger that completes the choke-point trigger
    /// partition `refactorizes == 1 + residual + eta_budget + other`. (`singular_repairs` is an
    /// overlay on those triggers, not a partition member — see [`Self::refactorizes`].) Surfaced on
    /// [`Solution::other_refactorizes`]. Diagnostics only.
    pub(super) other_refactorizes: u64,
    /// **Entering-column FTRAN time (feature `ftran-profile`).** Total nanoseconds spent in the
    /// per-pivot entering-column FTRAN `col = B⁻¹ a_q` (`ftran_col`, timed at the dual phase-2 call
    /// site), so the per-op cost (÷ [`entering_ftran_calls`]) can be read directly. Printed at
    /// solve end.
    // **Entering-column FTRAN wall — greenbea LANE-2 sizing (feature `ftran-profile`).**
    // Total nanoseconds spent in the per-pivot entering-column FTRAN `col = B⁻¹ a_q`
    // (`ftran_col`, timed at the dual phase-2 spine call site). This is the genuine
    // per-pivot solve to which a samply profile attributed ~13% of greenbea's presolve-on wall —
    // direct-timed here so the per-op cost (÷ [`entering_ftran_calls`]) can be compared to
    // HiGHS's own per-solve FTRAN timing counter to size the LANE-2 ~2× per-op kernel gap. Printed at solve end.
    #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
    pub(super) entering_ftran_nanos: u64,
    /// Number of entering-column FTRANs — the divisor for the per-op entering-FTRAN cost above.
    #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
    pub(super) entering_ftran_calls: u64,
    /// **col_aq-class result-density probe (feature `ftran-profile`).** Histogram of the
    /// entering-column FTRAN's result density `support/m` in 20 buckets of width 0.05 — the sizing
    /// probe for per-class hyper-sparse routing: with routing off `ftran_col` is always dense, so
    /// this measures how often its result was hyper-sparse enough (`< K_HYPER_FTRAN`) for the
    /// reachability path. Printed at solve end alongside the τ-class `ftran-profile` histogram.
    // **col_aq-class result-density probe (feature `ftran-profile`).** Histogram of the
    // entering-column FTRAN's result density `support/m` in 20 buckets of width 0.05 — the sizing
    // probe for per-class hyper-sparse routing (the same per-class density estimate HiGHS keeps): `ftran_col` is
    // always-dense in the carry, so this measures how often its result was hyper-sparse enough
    // (`< K_HYPER_FTRAN`) for the reachability path the router never offered it. Printed at solve
    // end alongside the τ-class `ftran-profile` histogram.
    #[cfg(feature = "ftran-profile")]
    pub(super) col_ftran_result_hist: [u64; 20],
    /// Of the entering-column FTRANs, how many had result density `< K_HYPER_FTRAN`.
    #[cfg(feature = "ftran-profile")]
    pub(super) col_ftran_below_k: u64,
    /// Total input nnz over all entering columns `a_q` — the seed-side sparsity.
    #[cfg(feature = "ftran-profile")]
    pub(super) col_ftran_input_nnz: u64,
    /// Per-call `(input_nnz, result_support)` sequence for the col_aq class — the offline
    /// router-simulation input: candidate per-class gates (EWMA shapes, per-call input thresholds)
    /// are simulated against this recorded sequence before any router is built.
    #[cfg(feature = "ftran-profile")]
    pub(super) col_ftran_seq: Vec<(u32, u32)>,
    /// **Factorize (from-scratch LU rebuild) time (feature `ftran-profile`).** Total nanoseconds
    /// spent in the from-scratch LU factorization (`BasisFactorization::refactorize`, timed at the
    /// single choke point [`refactorize_basis`]), giving the per-rebuild cost (÷ [`refactorizes`]).
    /// Printed at solve end with the sum and the per-rebuild distribution ([`factorize_samples`]).
    // **Factorize (from-scratch LU rebuild) wall — greenbea LANE-2 sizing (feature
    // `ftran-profile`).** Total nanoseconds spent in the from-scratch LU factorization
    // (`BasisFactorization::refactorize`, timed at the single choke point [`refactorize_basis`]). The
    // same samply profile attributed ~21% of greenbea's presolve-on wall to this fresh,
    // un-explored bucket (~23 rebuilds); direct-timing it here gives the per-rebuild cost (÷
    // [`refactorizes`]) to compare to HiGHS's own refactorization timing counter. Printed at solve end with the sum and the
    // per-rebuild distribution ([`factorize_samples`]).
    #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
    pub(super) factorize_nanos: u64,
    /// Per-rebuild factorize nanos in call order (feature `ftran-profile`) — the distribution behind the
    /// sum, to expose a fat tail (a late expensive rebuild vs uniform per-rebuild cost).
    #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
    pub(super) factorize_samples: Vec<u64>,
    /// Per-phase iteration/wall/refactorize breakdown, recorded at the phase boundaries in
    /// `run` — never touched per-iteration. Surfaced on [`Solution::phases`].
    pub(super) phases: PhaseBreakdown,
    /// True when a mid-solve `refactorize_basis` call returned `false` (the current basis columns
    /// are linearly dependent — the factorization cannot be rebuilt). Set in `refactorize_basis`,
    /// checked at the top of each simplex loop: a singular mid-solve refactorize is an unrecoverable
    /// failure for the current basis and causes the solve to exit with `IterationLimit`.
    ///
    /// Distinct from the degenerate-pivot `apply_step` `false` (a zero-length step, which the primal
    /// Bland rule handles) and from the `update()`-returns-`false` singular-pivot path (which
    /// immediately triggers a refactorize, caught here too). The all-logical startup refactorize in
    /// `run()` is guarded by a hard `assert!` instead — `B = −I` is never singular.
    pub(super) singular_basis: bool,
    /// **crash counter.** How many structural columns the primal start-construction crash
    /// ([`construct_crash_start`](crate::lp::simplex)) seated into the starting basis (displacing
    /// their pivot-row logical). `0` on every solve where the crash did not run (the default dual,
    /// the no-crash primal) — a guard-only counter a correctness test reads to prove the crash
    /// actually fired (`> 0` with `lp.simplex.method.primal.start_crash`, `0` without). Set
    /// **once** at solve start, never per-pivot; surfaced on [`Solution::crash_seated`].
    /// Algorithm-essential (the test asserts on it), so un-gated per the instrumentation rule.
    // **crash non-vacuity counter.** How many structural columns the primal
    // start-construction crash ([`construct_crash_start`](crate::lp::simplex)) seated into the starting
    // basis (displacing their pivot-row logical). `0` on every solve where the crash did not run
    // (the dual carry, the no-crash primal) — a guard-only observable the correctness gate reads to
    // prove the crash actually fired (`> 0` with `lp.simplex.method.primal.start_crash`, `0` without). Set **once** at
    // solve start, never per-pivot; surfaced on [`Solution::crash_seated`]. Algorithm-essential (the
    // gate asserts on it), so un-gated per the instrumentation rule.
    pub(super) crash_seated: usize,
    /// **startup no-repair guard.** When `true`, a singular basis reported by `refactorize`
    /// skips the O(m³) rank-completion repair and sets `singular_basis` directly, so a startup
    /// that factorizes a *donated* basis — the crash's, or a warm restore's parent basis — can
    /// abandon to the all-logical basis instead of paying the unbounded repair. Armed **only**
    /// around those two startup factorizes (cleared immediately after), so every other
    /// refactorize keeps the repair path byte-identically. Never surfaced.
    pub(super) startup_no_repair: bool,
    /// **crash-abandon observable.** `true` when a crash basis factorized singular and
    /// was abandoned to the all-logical start (a plain-primal fallback). `0`/false on every other
    /// solve. Surfaced on [`Solution::crash_abandoned`] so the safety gate can prove the abandon
    /// path fired on the wedge instances (and stayed dark elsewhere). Set once at solve start.
    pub(super) crash_abandoned: bool,
    /// Primal phase 1 ended without a certified ray and the dual driver finished the solve from
    /// its basis. Surfaced on [`Solution::phase1_dual_handoff`].
    pub(super) phase1_dual_handoff: bool,
    /// **warm-restart abandon observable.** `true` when a warm re-solve's restored parent basis
    /// factorized singular and was abandoned to the all-logical start (the cold dual from
    /// `B = −I`, cost-shift phase 1 and all), instead of the exact rank-completion repair whose
    /// O(m³) elimination ran to the node's time cap on a 20k-row basis. Surfaced on
    /// [`Solution::warm_restart_abandoned`]. Set once at re-entry, never per-pivot.
    pub(super) warm_restart_abandoned: bool,
}

impl SimplexCore<'_> {
    /// The work this solve has done: its own passes ([`work`](Self::work)) and the
    /// factorization's solves, updates and rebuilds since the solver was built.
    #[inline]
    pub(super) fn work_done(&self) -> u64 {
        self.work + self.basis_fact.work().saturating_sub(self.lu_work_base)
    }

    /// Count a pass over `units` elements into [`work`](Self::work).
    #[inline]
    pub(super) fn charge(&mut self, units: usize) {
        self.work += units as u64;
    }

    pub(super) fn nonbasic_value(&self, k: usize, at: NonbasicAt) -> f64 {
        match at {
            NonbasicAt::Lower => self.lo[k],
            NonbasicAt::Upper => self.hi[k],
            NonbasicAt::Zero => 0.0,
        }
    }

    /// Recompute the basic variables' values so that `A x − I s = 0` given the nonbasic values.
    /// `x_B = B⁻¹ (−N x_N)` (an FTRAN), where `N x_N` is the contribution of the nonbasic columns
    /// to each row.
    pub(super) fn recompute_basic_values(&mut self) {
        // a wholesale x_B rewrite — the CHUZR candidate set rebuilds on epoch mismatch.
        self.xb_epoch += 1;
        // rhs_i = − Σ_{k nonbasic} a_{i,k} x_k   (the augmented system's RHS is 0)
        #[cfg(feature = "iter-profile")]
        let xb_t = std::time::Instant::now();
        self.rhs_buf.iter_mut().for_each(|r| *r = 0.0);
        // the work: the clear, the `0..ntot` scan, the entries walked and the scatter back.
        let mut walked = 0usize;
        for k in 0..self.ntot {
            if let VarStatus::Nonbasic(_) = self.status[k] {
                let xk = self.x[k];
                if xk != 0.0 {
                    // resync split: this is the branch that dereferences the column store,
                    // so counting it here (and not the loop trip above) is what separates a
                    // pointer-chase cost from a plain `0..ntot` scan.
                    let (s, e) = (
                        self.col_csc.ptr[k] as usize,
                        self.col_csc.ptr[k + 1] as usize,
                    );
                    walked += e - s;
                    #[cfg(feature = "iter-profile")]
                    {
                        self.xb_cols_deref += 1;
                        self.xb_nnz_touched += (e - s) as u64;
                    }
                    // Same entries in the same order as `cols[k]`, so the sum accumulates
                    // identically — the flat lanes change where the bytes are, never the arithmetic.
                    for t in s..e {
                        self.rhs_buf[self.col_csc.idx[t] as usize] -= self.col_csc.val[t] * xk;
                    }
                }
            }
        }
        #[cfg(feature = "iter-profile")]
        {
            self.xb_asm_nanos += xb_t.elapsed().as_nanos() as u64;
            self.xb_calls += 1;
        }
        #[cfg(feature = "iter-profile")]
        let xb_f = std::time::Instant::now();
        self.orchestrator
            .ftran(&*self.basis_fact, &self.rhs_buf, &mut self.out_buf);
        #[cfg(feature = "iter-profile")]
        {
            self.xb_ftran_nanos += xb_f.elapsed().as_nanos() as u64;
        }
        // How far the maintained vector had drifted from the value a from-scratch solve produces,
        // read before the overwrite erases it. The two adaptive cadences decide on it and the
        // `stats` census buckets it; with no reader the loop does not run — the gate is on the
        // scan, not on the store.
        if self.opts.resync_margin_adaptive
            || self.opts.resync_period_adaptive
            || cfg!(feature = "stats")
        {
            let mut d = 0.0f64;
            for i in 0..self.m {
                d = d.max((self.x[self.basis[i]] - self.out_buf[i]).abs());
            }
            self.xb_last_drift = d;
        }
        #[cfg(feature = "iter-profile")]
        let xb_s = std::time::Instant::now();
        for i in 0..self.m {
            self.x[self.basis[i]] = self.out_buf[i];
        }
        self.charge(2 * self.m + self.ntot + walked);
        #[cfg(feature = "iter-profile")]
        {
            self.xb_scatter_nanos += xb_s.elapsed().as_nanos() as u64;
        }
    }

    /// Fold the drift this firing just replaced into the adaptive long-chain cadence
    /// ([`Options::resync_margin_adaptive`]): a quiet one doubles the skip run, a loud one collapses it.
    ///
    /// "Quiet" is [`XB_ADAPTIVE_QUIET_FRACTION`] of [`Options::feasibility_tol`] — far enough below
    /// the tolerance that drift has room to grow between checks, and, per the 2026-09-10 census,
    /// nowhere near either population it separates (the quiet models replace `1.3e-11` and below,
    /// the loud ones `1e-4` and above).
    pub(super) fn note_adaptive_drift(&mut self) {
        self.xb_lc_skip_run = self.next_skip_run(self.xb_lc_skip_run);
        self.xb_lc_skips_left = self.xb_lc_skip_run;
    }

    /// The same rule for the periodic trigger ([`Options::resync_period_adaptive`]), on its own run:
    /// a periodic firing that replaced a quiet drift doubles the run of periodic opportunities the
    /// cadence passes over, one that did not collapses it. Independent of the long-chain run above
    /// — the two triggers fire at different rates, and the flags are separate so each cadence can
    /// be switched on its own.
    // The same rule for the periodic trigger ([`Options::resync_period_adaptive`]), on its own run:
    // a periodic firing that replaced a quiet drift doubles the run of periodic opportunities the
    // cadence passes over, one that did not collapses it. Independent of the long-chain run above
    // — the two triggers fire at different rates, and the flags are separate so each cadence can
    // be measured against the carry on its own.
    pub(super) fn note_periodic_drift(&mut self) {
        self.xb_pp_skip_run = self.next_skip_run(self.xb_pp_skip_run);
        self.xb_pp_skips_left = self.xb_pp_skip_run;
    }

    /// The skip-run rule both adaptive cadences share, applied to `run` on the drift the last
    /// recompute replaced ([`xb_last_drift`](Self::xb_last_drift)): quiet doubles (plus one) up to
    /// the cap, loud resets to zero.
    fn next_skip_run(&self, run: u32) -> u32 {
        // Both take the compiled constant unless overridden: the values are fitted on the forge
        // (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate)) and the override exists so a sweep can vary them per solve rather than per
        // binary, exactly as `refactor_clock` does.
        let quiet = self
            .opts
            .resync_quiet_share
            .unwrap_or(XB_ADAPTIVE_QUIET_FRACTION);
        let cap = self.opts.resync_skip_cap.unwrap_or(XB_ADAPTIVE_SKIP_CAP);
        if self.xb_last_drift < self.opts.feasibility_tol * quiet {
            (run * 2 + 1).min(cap)
        } else {
            // One loud firing puts the guard back on every opportunity. That is what makes an
            // armed cadence strictly tighter than the mechanism-off arm rather than a gamble.
            0
        }
    }

    /// Bucket [`xb_last_drift`](Self::xb_last_drift) into a resync guard's own census
    /// (feature `stats`). `long_chain` picks the long-chain window's census over the periodic
    /// one, so the two cadences are counted apart and can be compared.
    #[cfg(feature = "stats")]
    pub(super) fn record_xb_drift(&mut self, long_chain: bool) {
        let d = self.xb_last_drift;
        let b = if d <= 1e-12 {
            0
        } else if d <= 1e-10 {
            1
        } else if d <= 1e-9 {
            2
        } else if d <= 1e-8 {
            3
        } else if d <= 1e-7 {
            4
        } else {
            5
        };
        if long_chain {
            self.xb_lc_drift_buckets[b] += 1;
            self.xb_lc_drift_max = self.xb_lc_drift_max.max(d);
        } else {
            self.xb_pp_drift_buckets[b] += 1;
            self.xb_pp_drift_max = self.xb_pp_drift_max.max(d);
        }
    }

    /// **One step of iterative refinement on `x_B`.** [`recompute_basic_values`] solves
    /// `B x_B = −N x_N` to the factorization's accuracy; on an ill-conditioned basis the residual
    /// `r = B x_B + N x_N = A x − s` of the returned point can sit above the feasibility tolerance
    /// (pilot87's final basis: a row activity of `9.0e-6` where the basic logical reads `0`). One
    /// correction `x_B −= B⁻¹ r` removes the factorization's own error (the residual is computed
    /// from the exact columns, so this is classical iterative refinement), at the price of one pass
    /// over the nonzeros and one FTRAN — paid once, at the final read, never per pivot. Returns the
    /// max-norm of the residual it removed.
    pub(super) fn refine_basic_values(&mut self) -> f64 {
        self.rhs_buf.iter_mut().for_each(|r| *r = 0.0);
        let mut walked = 0usize;
        for k in 0..self.ntot {
            let xk = self.x[k];
            if xk != 0.0 {
                let (rows, vals) = self.col_csc.col(k);
                walked += rows.len();
                for (&row, &val) in rows.iter().zip(vals) {
                    self.rhs_buf[row as usize] += val * xk;
                }
            }
        }
        let max_res = self.rhs_buf.iter().fold(0.0f64, |m, r| m.max(r.abs()));
        // the clear, the scan, the entries, the max and the correction below.
        self.charge(3 * self.m + self.ntot + walked);
        if max_res == 0.0 {
            return 0.0;
        }
        self.orchestrator
            .ftran(&*self.basis_fact, &self.rhs_buf, &mut self.out_buf);
        for i in 0..self.m {
            self.x[self.basis[i]] -= self.out_buf[i];
        }
        self.xb_epoch += 1;
        max_res
    }

    /// **The point a verdict is read on.** [`recompute_basic_values`] followed by two steps of
    /// [`refine_basic_values`]: the basic values to the factorization's accuracy, then with the
    /// factorization's own error removed (the second step is a no-op on a well-conditioned basis).
    /// This is what the final audit judges, and it is what every loop must judge before it
    /// declares optimality — the two must read the same point, or a loop can conclude on values
    /// the audit then rejects. On a noswot node warm-started from its parent's basis, a pivot on
    /// an `α` of `1.2e-6` left the eta-updated factorization inaccurate by `1.5e-4` on one basic
    /// logical: the dual saw no leaving row on its maintained values, the primal cleanup's
    /// recompute agreed, and the audit's refined point put that row `1.5e-4` outside its bound.
    /// Settling here lets the loop see what the audit sees and pivot the row out itself.
    pub(super) fn settle_basic_values(&mut self) {
        self.recompute_basic_values();
        self.refine_basic_values();
        self.refine_basic_values();
    }

    /// BTRAN the leaving row's unit RHS `e_row` into `rho_buf` (`ρ = B⁻ᵀe_row`, the pivotal row of
    /// `B⁻¹`) and return the **exact** DSE weight `ρᵀρ = ‖B⁻ᵀe_row‖²`. This is the cheap half of
    /// [`compute_pivot_row`](Self::compute_pivot_row) — used on its own by the CHUZR write-back-on-select
    /// validation, which needs the exact weight of a *candidate* leaving row without the (more
    /// expensive) full pivot-row projection. The accepted candidate reuses the `ρ` left in `rho_buf`
    /// for [`project_pivot_row`](Self::project_pivot_row), so no BTRAN is repeated.
    /// BTRAN a weighted sum of unit rows, `ρ = B⁻ᵀ Σ w_i e_i`, into `rho_buf` — the row-space
    /// vector whose projection (`project_pivot_row`) is `Σ w_i · (row i of B⁻¹[A | −I])`. The
    /// long-step ratio test's flips move every reduced cost by that combination, one solve for all
    /// of them. `rho_row` is cleared: this ρ is no single row and the update seam must not read it.
    /// BTRAN a dense row-space vector: `out = B⁻ᵀ rhs`, both of length `m`. The steepest-edge
    /// update's `w = B⁻ᵀ(B⁻¹a_q)`.
    pub(super) fn btran_dense(&self, rhs: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.resize(self.m, 0.0);
        self.orchestrator.btran(&*self.basis_fact, rhs, out);
    }

    pub(super) fn btran_weighted_rows(&mut self, rows: &[(usize, f64)]) {
        self.e_buf.clear();
        for &(i, w) in rows {
            self.e_buf.push(i, w);
        }
        self.orchestrator
            .btran_sparse(&*self.basis_fact, &self.e_buf, &mut self.rho_buf);
        self.rho_row = None;
    }

    pub(super) fn btran_leaving_row(&mut self, row: usize) -> f64 {
        self.e_buf.clear();
        self.e_buf.push(row, 1.0);
        // this BTRAN's `Uᵀ`-leg partial is the packed FT scheme's row eta — arm the capture.
        // Advisory and self-retiring, like `arm_spike_stash`.
        self.basis_fact.arm_pivot_row_stash(row);
        self.orchestrator
            .btran_sparse(&*self.basis_fact, &self.e_buf, &mut self.rho_buf);
        self.rho_row = Some(row); // tag ρ's row for the update seam's handshake
        let rho = &self.rho_buf.values;
        let mut rho_sq = 0.0;
        for &i in &self.rho_buf.index {
            let r = rho[i as usize];
            rho_sq += r * r;
        }
        let support = self.rho_buf.index.len();
        self.charge(support);
        rho_sq
    }

    /// Project the pivotal row `α_j = ρᵀ a_j` for the `ρ` currently in `rho_buf` (from a prior
    /// [`btran_leaving_row`](Self::btran_leaving_row)) into `alpha`. The expensive half of the pivot row.
    pub(super) fn project_pivot_row(&mut self, alpha: &mut [f64]) {
        // probe: accumulated into locals and folded back after the `match`, because `rho`
        // holds an immutable borrow of `self` for the whole body. Set inside the arms rather than
        // re-evaluating the route predicate here — a duplicated predicate is one refactor away
        // from reporting an arm the solver did not take.
        #[cfg(feature = "iter-profile")]
        let (mut took_sparse, mut dense_visited, mut dense_multiplied) = (false, 0u64, 0u64);
        // the projection's work, charged after the match: the matrix entries read, the α
        // entries cleared, written and listed.
        let mut price_work = 0usize;
        let rho = &self.rho_buf.values;
        let sparse_rho = self.rho_buf.index.len() * DENSITY_DEN <= self.m;
        // `Options::price_accumulate`: row-wise until ρ is denser than PRICE_COL_DENSITY (HiGHS's
        // 0.75), plain accumulation into the dense α — the switch is a different one from
        // `DENSITY_DEN` because the arm's per-product cost is a different one.
        let accumulate = self.opts.price_accumulate
            && self.rho_buf.index.len() * PRICE_COL_DENSITY_DEN <= self.m * PRICE_COL_DENSITY_NUM;
        match &self.row_view {
            Some(view) if accumulate && sparse_rho => {
                // Hyper-sparse ρ: accumulate in row order and track the touched columns, so the
                // ratio test walks a short ascending list. Basic columns are skipped (—
                // their pivot-row entry is the identity row of B⁻¹B and the ratio test never reads
                // it). The products of one column are summed in row order — NOT the column's
                // storage order — which is what makes this arm not bit-identical to the sweep, and
                // what lets it drop the `(column, rank)` scatter and the per-column rank sort.
                #[cfg(feature = "iter-profile")]
                {
                    took_sparse = true;
                }
                if self.alpha_dense {
                    alpha.fill(0.0);
                    self.alpha_dense = false;
                    price_work += self.ntot;
                } else {
                    for &j in &self.alpha_touched {
                        alpha[j as usize] = 0.0;
                    }
                    price_work += self.alpha_touched.len();
                }
                self.alpha_touched.clear();
                self.price_accumulate_projections += 1;
                let bits = &mut self.alpha_bits;
                for &r in &self.rho_buf.index {
                    let rr = rho[r as usize];
                    if rr == 0.0 {
                        continue;
                    }
                    price_work += view.ptr[r as usize + 1] - view.ptr[r as usize];
                    for k in view.ptr[r as usize]..view.ptr[r as usize + 1] {
                        let j = view.col[k] as usize;
                        if matches!(self.status[j], VarStatus::Basic) {
                            continue;
                        }
                        alpha[j] += rr * view.val[k];
                        bits[j >> 6] |= 1u64 << (j & 63);
                    }
                }
                // Emit the touched columns ascending by walking the bitset, clearing as we go
                // (`alpha_touched` MUST ascend in `j`: the dual ratio test's breakpoint selection
                // is order-sensitive). O(ntot/64) words plus one push per touched column.
                price_work += bits.len();
                for (w, word) in bits.iter_mut().enumerate() {
                    let mut x = *word;
                    if x == 0 {
                        continue;
                    }
                    *word = 0;
                    let base = (w << 6) as u32;
                    while x != 0 {
                        let b = x.trailing_zeros();
                        self.alpha_touched.push(base + b);
                        x &= x - 1;
                    }
                }
            }
            Some(view) if accumulate => {
                // ρ between the hyper-sparse bar and PRICE_COL_DENSITY: row-wise still visits only
                // `density(ρ)·nnz(A)` entries against the sweep's `nnz(A)`, but the result touches
                // most columns, so tracking them buys the ratio test nothing — accumulate into a
                // freshly zeroed dense α with no touched record (the sweep's own contract:
                // `alpha_dense`, the ratio test scans `ntot`, basic entries guard-skipped there).
                // The inner loop is one FMA into α per entry and nothing else.
                self.price_accumulate_projections += 1;
                alpha.fill(0.0);
                price_work += self.ntot;
                for &r in &self.rho_buf.index {
                    let rr = rho[r as usize];
                    if rr == 0.0 {
                        continue;
                    }
                    price_work += view.ptr[r as usize + 1] - view.ptr[r as usize];
                    for k in view.ptr[r as usize]..view.ptr[r as usize + 1] {
                        alpha[view.col[k] as usize] += rr * view.val[k];
                    }
                }
                self.alpha_touched.clear();
                self.alpha_dense = true;
            }
            Some(view) if sparse_rho => {
                #[cfg(feature = "iter-profile")]
                {
                    took_sparse = true;
                }
                // Restore alpha's all-zero-off-support invariant: clear only what the previous
                // scatter wrote — or everything, once, if a dense sweep last filled it.
                if self.alpha_dense {
                    alpha.fill(0.0);
                    self.alpha_dense = false;
                    price_work += self.ntot;
                } else {
                    for &j in &self.alpha_touched {
                        alpha[j as usize] = 0.0;
                    }
                    price_work += self.alpha_touched.len();
                }
                self.alpha_touched.clear();
                // bucket the products by column instead of sorting all of them.
                //
                // The sum for `α_j` must run in rank (= storage) order — that is what makes this
                // path bit-identical to the dense sweep. But `α` writes are INDEPENDENT ACROSS
                // COLUMNS, so no *global* order is required: only each column's own run must be
                // rank-ordered. The carry paid `O(n log n)` over every product (~10³ per pivot) to
                // get an order it only needed within each small group.
                //
                // Counting-scatter instead: count per column, lay the runs out contiguously, then
                // rank-order each run in place. Runs hold one entry per support row that hits the
                // column — 1–3 here — so the in-place pass is a short insertion sort and the whole
                // regroup is O(n) plus a negligible tail. **Bit-identical**: every `α_j` sums the
                // same products in the same rank order as before.
                let rank_mask: u64 = (1u64 << RANK_BITS) - 1;
                self.scatter_buf.clear();
                for &r in &self.rho_buf.index {
                    let rr = rho[r as usize];
                    if rr == 0.0 {
                        continue; // same skip as the dense sweep's guard (explicit-zero support)
                    }
                    price_work += view.ptr[r as usize + 1] - view.ptr[r as usize];
                    for k in view.ptr[r as usize]..view.ptr[r as usize + 1] {
                        let j = view.col[k] as usize;
                        // a BASIC column's pivot-row entry is analytically known — `α_p` is the
                        // p-th row of `B⁻¹B = I`, so it is 1 at `basis[p]` and 0 at every other basic
                        // column — and the dual ratio test only ever selects a NONBASIC entering
                        // column. Computing them numerically is pure waste: measured **48.7%** of
                        // degen3's PRICE products, 21–31% on 25fv47/greenbea/80bau3b. Skipping here
                        // drops the scatter push, the bucket bookkeeping, the per-column rank sort and
                        // the sum for that share, and shrinks `alpha_touched` (which `dual_ratio.rs`
                        // then walks) by the same amount.
                        //
                        // **Behaviour-preserving, not merely same-optimum**: identical iteration counts
                        // AND identical objectives on all 16 Cruise cells. `alpha_touched` still
                        // ascends in `j` — entries are omitted, never reordered — which the dual ratio
                        // test depends on and which's rewrite broke.
                        if matches!(self.status[j], VarStatus::Basic) {
                            continue;
                        }
                        // First product for this column in this projection: it joins the bucket
                        // list, which doubles as `alpha_touched` (the next call's clear list).
                        if self.col_count[j] == 0 {
                            #[allow(clippy::cast_possible_truncation)] // j came from a u32 index
                            self.alpha_touched.push(j as u32);
                        }
                        self.col_count[j] += 1;
                        let key = (u64::from(view.col[k]) << RANK_BITS) | u64::from(view.rank[k]);
                        self.scatter_buf.push((key, rr * view.val[k]));
                    }
                }
                // `alpha_touched` MUST ascend in `j`: the dual ratio test walks it as its candidate
                // list and its breakpoint selection is order-sensitive (`dual_ratio.rs`: "`alpha_
                // touched` ascends in `j` (the scatter is sorted …)"). The carry got that ordering
                // free from the global sort; the bucket regroup has to restore it explicitly.
                //
                // This is still the cheap side of the trade: `t` u32 column ids rather than `n`
                // 16-byte `(key, value)` pairs, and `t <= n` always.
                self.alpha_touched.sort_unstable();
                // the regroup: the touched columns sorted, each product laid down and summed.
                price_work += self.alpha_touched.len() + 2 * self.scatter_buf.len();
                // Bucket starts, assigned in ascending column order.
                let mut off: u32 = 0;
                for &jj in &self.alpha_touched {
                    self.col_cursor[jj as usize] = off;
                    off += self.col_count[jj as usize];
                }
                // Lay each product down in its column's run, in gather order for now.
                self.scatter_dst.clear();
                self.scatter_dst.resize(self.scatter_buf.len(), (0, 0.0));
                for &(key, v) in &self.scatter_buf {
                    let j = (key >> RANK_BITS) as usize;
                    let p = self.col_cursor[j] as usize;
                    self.col_cursor[j] += 1;
                    // `rank` fits RANK_BITS by construction (it was packed from a u32).
                    #[allow(clippy::cast_possible_truncation)]
                    let rank = (key & rank_mask) as u32;
                    self.scatter_dst[p] = (rank, v);
                }
                // Rank-order each run, then sum it — the dense sweep's exact addition sequence.
                let mut base = 0usize;
                for &jj in &self.alpha_touched {
                    let j = jj as usize;
                    let n = self.col_count[j] as usize;
                    let run = &mut self.scatter_dst[base..base + n];
                    for i in 1..n {
                        let x = run[i];
                        let mut t = i;
                        while t > 0 && run[t - 1].0 > x.0 {
                            run[t] = run[t - 1];
                            t -= 1;
                        }
                        run[t] = x;
                    }
                    let mut s = 0.0;
                    for &(_, v) in run.iter() {
                        s += v;
                    }
                    alpha[j] = s;
                    self.col_count[j] = 0; // reset for the next projection
                    base += n;
                }
            }
            _ => {
                // Phase-1 path (no row-view, or ρ too dense for the scatter to pay): α_j = ρᵀ a_j
                // over the sparse columns of [A | −I], skipping rows where ρ is zero. `ρ.values`
                // is dense (O(1) read) and zero off its support, so the guard drops the dead
                // multiplies. Every entry is overwritten, so the touched record is irrelevant —
                // flag the full write for the next scatter's clear instead.
                price_work += self.ntot + self.col_csc.idx.len();
                for (j, aj) in alpha.iter_mut().enumerate() {
                    let mut s = 0.0;
                    #[cfg(feature = "iter-profile")]
                    {
                        dense_visited += self.col_csc.col_len(j) as u64;
                    }
                    let (rows, vals) = self.col_csc.col(j);
                    for (&r, &v) in rows.iter().zip(vals) {
                        let rr = rho[r as usize];
                        if rr != 0.0 {
                            s += rr * v;
                            #[cfg(feature = "iter-profile")]
                            {
                                dense_multiplied += 1;
                            }
                        }
                    }
                    *aj = s;
                }
                self.alpha_touched.clear();
                self.alpha_dense = true;
            }
        }

        // a field write, not `charge`: the debug gate below still reads `rho`.
        self.work += price_work as u64;

        // probe: fold the arm's locals back now that `rho`'s borrow has ended.
        #[cfg(feature = "iter-profile")]
        {
            self.proj_rho_supp_sum += self.rho_buf.index.len() as u64;
            if took_sparse {
                self.proj_sparse_arm += 1;
            } else {
                self.proj_dense_arm += 1;
            }
            self.proj_dense_visited += dense_visited;
            self.proj_dense_multiplied += dense_multiplied;
            // nnz(α) — the measurement the instrumentation's scope asks for. Counted over the touched list in
            // the sparse arms (every nonzero is a touched position; a touched position that
            // cancelled to zero is not counted), and by a scan only in the dense arm, which is
            // O(ntot) itself. The earlier form scanned `ntot` on every call and booked ~25 µs a
            // pivot to `project` on stormg2-125 (181k columns, 48 nonzeros in α), inflating the
            // ranked term seven-fold; the profile's `project` is the arithmetic again.
            let ntot = self.ntot;
            let nnz = if self.alpha_dense {
                alpha[..ntot].iter().filter(|v| **v != 0.0).count() as u64
            } else {
                self.alpha_touched
                    .iter()
                    .filter(|&&j| alpha[j as usize] != 0.0)
                    .count() as u64
            };
            self.proj_alpha_nnz_sum += nnz;
            self.proj_alpha_ntot_sum += ntot as u64;
            if nnz * 10 < ntot as u64 {
                self.proj_alpha_sparse_calls += 1;
            }
        }

        // Debug-only bit-stability gate: the scatter must reproduce the dense column sweep
        // exactly (to the bit, including signed zeros) — same playbook as the ColStats gate.
        // `alpha` is indexed by the same `j` the store is, so the two are walked together rather
        // than with a bare range (clippy's `needless_range_loop`, and the pairing is the invariant
        // the gate is about).
        #[cfg(debug_assertions)]
        for (j, &alpha_j) in alpha.iter().enumerate() {
            // narrowed the contract: the scatter no longer computes `α` for BASIC columns (their
            // value is the identity row of `B⁻¹B` and the dual ratio test never reads it), so the
            // sparse-vs-dense equivalence is asserted over the NONBASIC columns the projection still
            // produces. Asserting over basic `j` compares against a value we deliberately do not
            // compute — the gate would be checking the pre-contract against post-code.
            if matches!(self.status[j], VarStatus::Basic) {
                continue;
            }
            let mut s = 0.0;
            let mut mag = 0.0;
            let (col_rows, col_vals) = self.col_csc.col(j);
            for (&r, &v) in col_rows.iter().zip(col_vals) {
                let rr = rho[r as usize];
                if rr != 0.0 {
                    s += rr * v;
                    mag += (rr * v).abs();
                }
            }
            if accumulate {
                // The accumulate arm sums each α_j in row order — the same products, a different
                // association — so it is exact only up to round-off: check it to a tolerance
                // scaled by the products' magnitude (cancellation makes a relative-to-|s| bar
                // meaningless), never to the bit.
                debug_assert!(
                    (alpha_j - s).abs() <= 1e-9 * (1.0 + mag),
                    "accumulate pivot-row projection drifted from the dense sweep at α_{j}: {} vs {} (Σ|products| {mag})",
                    alpha_j,
                    s
                );
            } else {
                debug_assert!(
                    alpha_j.to_bits() == s.to_bits(),
                    "sparse pivot-row projection drifted from the dense sweep at α_{j}: {} vs {}",
                    alpha_j,
                    s
                );
            }
        }
    }

    // --- Linear algebra against the basis (through the pluggable factorization) ------------

    /// FTRAN: solve `B d = a_q`, returning `d = B⁻¹ a_q` (the entering column in the basis).
    ///
    /// **Routing:** with [`Options::ftran_col_routing`] on, the solve goes through the basis's
    /// class-routed sparse entry ([`Basis::ftran_sparse_col`]) — seeded straight from `a_q`'s
    /// `(row, val)` pairs, routed hyper-sparse/dense on the `col_aq` class's own result-density
    /// estimate. The returned image is the dual-form dense `values`, so the callers' dense
    /// consumption (the pivot read, the DSE Forrest–Goldfarb sweep) is unchanged. With the flag off
    /// the solve is the always-dense one below.
    ///
    /// [`Basis::ftran_sparse_col`]: crate::lp::basis::Basis::ftran_sparse_col
    // **Routing:** with [`Options::ftran_col_routing`] on, the solve goes through the
    // basis's class-routed sparse entry ([`Basis::ftran_sparse_col`]) — seeded straight from
    // `a_q`'s `(row, val)` pairs, routed hyper-sparse/dense on the `col_aq` class's own
    // result-density estimate (the same per-class density estimate HiGHS keeps). The returned image is the
    // dual-form dense `values`, so the callers' dense consumption (the pivot read, the DSE
    // Forrest–Goldfarb sweep) is unchanged. Default-off: the carry is the always-dense solve
    // below, byte-identical when the flag is off.
    pub(super) fn ftran_col(&mut self, q: usize) -> Vec<f64> {
        // this is the one solve whose pre-U intermediate the FT update needs. Arm the stash
        // so the dense route hands it over instead of letting `ft_update` rebuild it from the raw
        // column. Advisory and self-retiring — see `Basis::arm_spike_stash`.
        self.basis_fact.arm_spike_stash();
        // routed arm, sparse route only: the dense route below stays the carry's exact shape
        // (no dual-form scatter, no extra copy — the first ABBA measured that fallback overhead at
        // +3–11% wall on the never-firing cells), with a subsampled estimator feed so a parked
        // class can still un-park.
        // the routed image never came home (a caller returned early): its support in
        // `col_out_buf.index` describes a buffer we no longer hold, so start from a clean one.
        if self.col_out_lent {
            self.col_out_buf = SparseVec::zeros(self.m);
            self.col_out_lent = false;
        }
        if self.opts.ftran_col_routing && self.basis_fact.col_route_sparse(self.col_csc.col_len(q))
        {
            self.col_rhs_buf.clear();
            let (rows, vals) = self.col_csc.col(q);
            for (&row, &val) in rows.iter().zip(vals) {
                self.col_rhs_buf.push(row as usize, val);
            }
            self.orchestrator.ftran_sparse_col(
                &*self.basis_fact,
                &self.col_rhs_buf,
                &mut self.col_out_buf,
            );
            // the dual-form `values` IS the dense image: move it out instead of copying `m`
            // doubles into a pooled column. `col_out_buf.index` keeps its support, and
            // `recycle_col` brings the same buffer home for the next solve's `clear()` to zero
            // over that support alone — O(nnz) a pivot where the copy was O(m).
            debug_assert!(
                !self.col_out_buf.is_dense(),
                "the routed image lists its support"
            );
            let col = std::mem::take(&mut self.col_out_buf.values);
            self.col_out_lent = true;
            // arm the support for the DSE sweep. The solve already computed it; the carry
            // threw it away and then re-derived it by scanning all `m`.
            self.col_support.clear();
            self.col_support.extend_from_slice(&self.col_out_buf.index);
            self.col_support_valid = true;
            return col;
        }
        // the dense route has no support — retire the arm so the sweep falls back to the
        // scan rather than iterating a previous pivot's positions.
        self.col_support_valid = false;
        // Dense route, pooled: the solve is seeded straight from the column's `(row, value)`
        // pairs — the basis scatters them into its own work vector, so no `m`-length seed buffer
        // is built here and no `m`-length permutation gather runs there. The result buffer needs
        // no zeroing — `Basis::ftran_seeded` fully overwrites its output (a pure out-parameter).
        // The output buffer is taken BEFORE the store is borrowed: `take_col_buf` needs `&mut
        // self`.
        let mut out = self.take_col_buf();
        let (seed_rows, seed_vals) = self.col_csc.col(q);
        let mut seeds = seed_rows
            .iter()
            .zip(seed_vals)
            .map(|(&row, &val)| (row, val));
        self.orchestrator
            .ftran_seeded(&*self.basis_fact, &mut seeds, &mut out);
        if self.opts.ftran_col_routing {
            self.basis_fact.observe_col_result(&out);
        }
        out
    }

    /// take a pooled `m`-length column buffer. Fresh-allocated only when the pool is
    /// empty — a caller that misses [`recycle_col`](Self::recycle_col) self-heals at one
    /// allocation. Never zeroed on take: every consumer fully overwrites it.
    fn take_col_buf(&mut self) -> Vec<f64> {
        let mut col = std::mem::take(&mut self.col_pool);
        col.resize(self.m, 0.0);
        col
    }

    /// hand an entering-column buffer back to the pool at the end of its iteration (the
    /// dual spine and both primal loops recycle; a skipped hand-back merely costs one fresh
    /// allocation on the next pivot).
    pub(super) fn recycle_col(&mut self, col: Vec<f64>) {
        if self.col_out_lent {
            // the routed image comes home: `col_out_buf.index` still lists its support, so the
            // next routed solve's `clear()` zeroes exactly those positions and nothing else.
            debug_assert_eq!(col.len(), self.m);
            self.col_out_buf.values = col;
            self.col_out_lent = false;
        } else {
            self.col_pool = col;
        }
    }

    /// How far the entering column `q`'s FTRAN image `col` misses `a_q` **beyond the rounding the
    /// residual's own arithmetic can carry**: over the rows, `max_i (|(B·col − a_q)_i| − γ_k·S_i)`,
    /// floored at zero, where `S_i = |a_qi| + Σ_j |b_ij·col_j|` is the size of row `i`'s terms and
    /// `γ_k = k·u / (1 − k·u)` the standard bound on the rounding of a `k`-term sum of products
    /// (Higham, *Accuracy and Stability of Numerical Algorithms*, §3.1), `k` the column's nonzeros
    /// plus one and `u` the unit roundoff. Zero in exact arithmetic; it grows as the product-form
    /// eta chain accumulates round-off, so it is the drift signal for a refactorize.
    ///
    /// The floor is what the computed residual can read when nothing has drifted at all: on a row
    /// whose terms reach `1e12` it is `~1e-4`, so an absolute bar there reads rounding as drift —
    /// and a rebuild cannot lower it, because the fresh factors leave the same rounding. On terms of
    /// order one the floor is `~1e-15` and the reading is the absolute one. Dividing by the terms
    /// instead is not the same thing: it also scales away a real miss on a column whose terms are
    /// tens, where drift that cancels into a residual of `1e-6` would go unrebuilt.
    ///
    /// `B·col = Σ_i col[i]·(column of the variable basic in row i)`; subtract `a_q`. Sparse in both
    /// the basis columns and `a_q`; the two accumulators are the FTRAN scratch, free between solves.
    pub(super) fn ftran_residual(&mut self, q: usize, col: &[f64]) -> f64 {
        let bx = &mut self.rhs_buf;
        let size = &mut self.out_buf;
        bx.iter_mut().for_each(|v| *v = 0.0);
        size.iter_mut().for_each(|v| *v = 0.0);
        // Accumulate B·col over the basic columns, and the size of each row's terms beside it.
        let mut terms = 1usize;
        for (i, &ci) in col.iter().enumerate() {
            if ci != 0.0 {
                terms += 1;
                let (rows, vals) = self.col_csc.col(self.basis[i]);
                for (&row, &val) in rows.iter().zip(vals) {
                    let t = val * ci;
                    bx[row as usize] += t;
                    size[row as usize] += t.abs();
                }
            }
        }
        // Subtract a_q (the entering column).
        let (rows, vals) = self.col_csc.col(q);
        for (&row, &val) in rows.iter().zip(vals) {
            bx[row as usize] -= val;
            size[row as usize] += val.abs();
        }
        // γ_k: no row sums more than `terms` products, so it bounds every row's rounding.
        let ku = terms as f64 * (f64::EPSILON / 2.0);
        let gamma = ku / (1.0 - ku);
        bx.iter()
            .zip(size.iter())
            .fold(0.0_f64, |acc, (&r, &t)| acc.max(r.abs() - gamma * t))
    }

    /// The row duals at the current basis in the model's own objective sense: `Bᵀy = c_B` on the
    /// internal minimization cost, negated for a maximization model. One BTRAN; read at an
    /// `Optimal` finish, where every perturbation and shift has been stripped from `cost`.
    pub(super) fn model_sense_duals(&self) -> Vec<f64> {
        let mut y = self.btran(&self.cost);
        if self.lp.sense == crate::model::Sense::Maximize {
            for v in &mut y {
                *v = -*v;
            }
        }
        y
    }

    /// BTRAN: solve `Bᵀ y = c_B`, returning the dual vector `y = (B⁻¹)ᵀ c_B`.
    pub(super) fn btran(&self, cost: &[f64]) -> Vec<f64> {
        // c_B[i] = cost of the variable basic in row i.
        let mut cb = vec![0.0; self.m];
        for (i, cbi) in cb.iter_mut().enumerate() {
            *cbi = cost[self.basis[i]];
        }
        let mut y = vec![0.0; self.m];
        self.orchestrator.btran(&*self.basis_fact, &cb, &mut y);
        y
    }

    /// Place each nonbasic variable at a finite bound, preferring the lower bound; a free variable
    /// (both bounds infinite) is parked at 0.
    pub(super) fn init_nonbasic_at_bounds(&mut self) {
        for k in 0..self.ntot {
            if let VarStatus::Nonbasic(_) = self.status[k] {
                let at = if self.lo[k].is_finite() {
                    NonbasicAt::Lower
                } else if self.hi[k].is_finite() {
                    NonbasicAt::Upper
                } else {
                    NonbasicAt::Zero
                };
                self.status[k] = VarStatus::Nonbasic(at);
                self.x[k] = self.nonbasic_value(k, at);
            }
        }
    }

    /// Compute the Devex pivot row `α_j = ρᵀ a_j` (with `ρ = e_rᵀ B⁻¹`) into `alpha` (length `ntot`).
    ///
    /// The BTRAN of the unit RHS `e_row` is a **trivially sparse** solve, so it goes through the
    /// hyper-sparse [`btran_sparse`](Basis::btran_sparse): on the large LPs `ρ` comes back 98–99 %
    /// zeros (`80bau3b`/`greenbea`), and the entry's own density switch falls back to a dense sweep
    /// when `ρ` is dense (`25fv47`).
    ///
    /// **Phase 2 (this path, hyper-sparse):** with the [`RowView`] the
    /// projection is fully sparse — gather `ρ`'s support against the matching CSR rows into
    /// rank-keyed `(j, ρ_r·a_rj)` products, sort, and sum each column's run, touching only
    /// `O(T log T)` work for `T = Σ |row_r|, r ∈ supp ρ` instead of sweeping all of `[A | −I]`.
    /// The rank keys make every `α_j` sum in the dense sweep's exact storage order — for any
    /// column ordering — and the `ρ[r] ≠ 0` skip is preserved, so the result is **bit-identical**
    /// (the debug gate below asserts it per pivot). When ρ's support is too dense for the sort to
    /// pay (the [`DENSITY_DEN`] switch; `25fv47`), the phase-1 guarded column sweep runs instead
    /// — same bits either way. `α` is zeroed in `O(touched)` from the previous scatter's record.
    pub(super) fn compute_pivot_row(&mut self, row: usize, alpha: &mut [f64]) {
        // BTRAN solves Bᵀ ρ = e_row — a single-nonzero (hyper-sparse) RHS — leaving ρ in `rho_buf`.
        self.btran_leaving_row(row);
        self.project_pivot_row(alpha);
    }

    /// Objective `cᵀx + c₀` in the model's **original** sense.
    pub(super) fn report_objective(&self, x: &[f64]) -> f64 {
        let dot: f64 = self.lp.obj.iter().zip(x).map(|(&c, &xj)| c * xj).sum();
        dot + self.lp.obj_offset
    }
}
