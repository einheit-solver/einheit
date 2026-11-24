//! `einheit lp` — parse an MPS or CPLEX LP file, solve its LP, and print a HiGHS-style report.
//!
//! The input format is chosen by extension — `.lp` is read as [CPLEX LP format](crate::model::lp_format),
//! anything else (incl. `.mps`) as [MPS](crate::model::mps). Output is line-oriented and intentionally
//! mirrors HiGHS so the benchmark harness's solver adapters can parse it with the
//! same regexes:
//!
//! ```text
//! Running einheit-lp 0.3.0
//! Model status: Optimal
//! Objective value: -464.7531428571
//! Simplex iterations: 42
//! ```
//!
//! The banner names **`einheit-lp`, the engine**, not the binary — deliberately. It is the pinned
//! half of a contract the harness parses with the same code it parses HiGHS's `Running HiGHS …`
//! with, and it is still accurate: `einheit lp` runs the einheit-lp engine. The unification
//! renamed the *binary*, and renaming the banner with it would have been a contract change for no
//! gain.
//!
//! On an integer model this solves the **relaxation** — a legitimate thing to ask for, and the
//! reason the explicit subcommand always beats [auto-detection](super::detect).
//!
//! The options are declared in `cli::flags`; `einheit lp --help` lists every one with its
//! default. The notes below record why the less obvious ones exist and what reads them.
//!
//! **Every flag below defaults to the shipped default, not to a hardcoded value.** The CLI seeds
//! its defaults from `Options::default()` (see `cli::flags::Settings`), so `einheit lp <file>` with
//! no flags runs exactly the compiled default — today dual + DSE + bound-flip phase 1 +
//! presolve-on. A flag only ever *overrides* that. Do not read a variant's `#[derive(Default)]` to
//! learn what runs: those are the historical baselines each knob was introduced against, and
//! `Options::default()` overrides them (see `simplex::options`).
//!
//! - `lp.simplex.method.primal.pricing.use = "devex" | "dantzig"`: entering-variable rule
//!   (ADR 0002 (Pluggable strategies)); default `devex`.
//! - `lp.simplex.method.use = "primal" | "dual"`: which simplex driver runs the solve (ADR 0002);
//!   **default `dual`**.
//!   `primal` selects the cross-check driver.
//! - `lp.simplex.method.primal.start_crash`: **primal start-construction** — replace the
//!   all-logical start with a nonsingular structural crash basis (a network spanning forest +
//!   Hellerman–Rarick singleton cascade) before the first factorization. Default off; meaningful
//!   only under `lp.simplex.method.use = "primal"`, ignored by the default dual.
//!   `lp.simplex.method.primal.start_crash = false` turns it off.
//! - `lp.simplex.method.primal.ratio_test = "standard" | "harris"`: the ratio test of the primal
//!   loops, under either driver: the dual hands its basis to the primal for a cleanup once it has
//!   concluded. `harris` (default) takes the largest pivot among the rows that block within the
//!   feasibility tolerance of the first, which keeps the cleanup off near-zero pivots at a
//!   degenerate vertex; `standard` takes the exact minimum ratio.
//! - `lp.simplex.method.use = "by_shape"`: the **node-shape method selector**. Scans the post-presolve
//!   model for network-likeness (2-entry-column share + max row degree) and routes a network-like
//!   model to primal+crash, everything else to the default dual. Default off; when on it OVERRIDES
//!   `lp.simplex.method.use`/`lp.simplex.method.primal.start_crash` per instance (it is the routing
//!   policy). The route is on `stats.node_shape_route` (off|carry|crash).
//!   `lp.simplex.method.use = "dual"` turns it off.
//! - `lp.simplex.method.dual.slipstream.mode = "by_size"`: **the slipstream configuration — not the default
//!   since
//!   ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried).**
//!   A cross-phase per-iteration-sparsity configuration, switched as one unit. Its members are the
//!   sparse CHUZR (`lp.simplex.method.dual.slipstream.candidate_set`) and the sparse `x_B` fold
//!   (`lp.simplex.method.dual.slipstream.sparse_basic_update`), and it runs as **arm + route**: the solve
//!   entry decides from the post-presolve model's shape whether the members engage, because both
//!   replace a dense `0..m` pass with a sparse one and only repay their per-pivot maintenance above
//!   a size crossover. Setting this flag re-arms the route after an earlier
//!   `lp.simplex.method.dual.slipstream.mode = "off"`. Naming a member knob directly pins it and
//!   disarms the route; `lp.simplex.method.dual.slipstream.mode = "always"` runs the unrouted configuration;
//!   **`lp.simplex.method.dual.slipstream.mode = "off"` disarms the route and returns both
//!   members to their compiled defaults.** The resolved state is echoed on `stats.slipstream` (`0`
//!   off · `1` engaged · `2` armed but routed off); each member reports its own counters
//!   (`stats.chuzr_set_scans`, `stats.xfold_sparse_folds`). The DSE abandonment switch
//!   (`lp.simplex.method.dual.pricing.steepest.fallback = "devex"`) is not a member — see its own bullet.
//! - `lp.simplex.method.dual.slipstream.mode = "always"`: **the unrouted slipstream configuration** — every
//!   member engaged whatever the model's size.
//! - `lp.simplex.method.dual.slipstream.sparse_basic_update`: **slipstream member 2** — the pivot
//!   commit's `x_B` fold rides the entering column's armed support instead of the dense `0..m` scan
//!   (falls back to the dense fold on pivots with no armed support). Its compiled default is
//!   `false`; on the shipped configuration the slipstream route turns it on per solve, and naming
//!   this flag pins it and disarms that route. `lp.simplex.method.dual.slipstream.sparse_basic_update =
//!   false` turns it off; fired-count on `stats.xfold_sparse_folds`.
//! - `lp.simplex.method.dual.pricing.steepest.fallback = "devex"`: **the DSE→Devex abandonment switch** —
//!   maintain a per-role solve-density sensor and, once steepest-edge's `tau = B^-1 rho` FTRAN is
//!   measurably not paying for itself on this instance, abandon it for the Devex reference
//!   framework for the rest of the solve (one-way; a fresh framework is initialised at the switch).
//!   The criterion carries a ratio term and an absolute term, and **its constants are
//!   provisional**. No-op under any pricer but steepest-edge.
//!   `lp.simplex.method.dual.pricing.steepest.fallback = "off"` turns it off; it reports
//!   `stats.dse_abandoned` (0/1) and `stats.dse_abandon_iter` (the pivot it fired on, 0 if never).
//!
//!   **Default off, and not a `lp.simplex.method.dual.slipstream.mode = "by_size"` member.** Switching to
//!   Devex mid-solve can cost far more than starting the solve on Devex
//!   (`lp.simplex.method.dual.pricing.use = "devex"`), so the switch is kept as an option rather
//!   than a default.
//! - `lp.simplex.method.dual.pricing.steepest.exact_on_accept` /
//!   `lp.simplex.method.dual.pricing.steepest.exact_on_accept = false`:
//!   **ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) — the accepted
//!   leaving row's DSE weight is replaced by its exact `ρᵀρ` before the Forrest–Goldfarb recurrence
//!   consumes it**, so the recurrence never propagates the error of an approximate weight to the
//!   rows it touches. **Default on**; `--no-…` writes the exact weight back only on a reject. It
//!   reports `stats.dse_exact_writes` (one per accepted DSE CHUZR; 0 under `--no-…`), and
//!   `stats.dse_rechooses` / `stats.dse_recomputes` show its effect.
//! - `lp.simplex.method.dual.price_accumulate` / `lp.simplex.method.dual.price_accumulate = false`:
//!   **ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75) — row-wise
//!   PRICE by plain accumulation**: the pivot row `α = ρᵀ[A | −I]` is folded row-wise into the
//!   dense `α` — a touched bitset while ρ is hyper-sparse (≤ 12.5%), an untracked fold up to 0.75 ρ
//!   density, the column sweep above. **Default on**; `--no-…` uses a rank-ordered row-wise scatter
//!   that switches to the sweep at 12.5%. It reports `stats.price_accumulate_projections` (0 under
//!   `--no-…`).
//! - `lp.simplex.method.dual.pricing.steepest.recompute = "auto"`: **instance-adaptive DSE recompute** — decide, per instance,
//!   whether the batched B⁻ᵀ DSE recompute or the per-row recompute runs, from the solve-time model
//!   dimensions (a fitted decision tree). Default off; a fixed `lp.simplex.method.dual.pricing.steepest.recompute`
//!   turns it off, and an explicit `lp.simplex.method.dual.pricing.steepest.recompute`
//!   always wins over the predictor. The routed decision is on `stats.adaptive.dse_batch` (1 =
//!   batched, 0 = per-row; absent when the predictor did not run).
//! - `lp.simplex.factorization.rebuild.fill_clock = "auto"`: **instance-adaptive refactorize clock** — decide, per
//!   instance, which synthetic refactorize clock α this model runs under (the shipped constant, the
//!   eager α=1.0, or the clock disarmed), from the same solve-time model dimensions. Default off;
//!   a fixed `lp.simplex.factorization.rebuild.fill_clock` turns it off, and an explicit
//!   `lp.simplex.factorization.rebuild.fill_clock` always wins over the predictor. The routed α is on
//!   `stats.adaptive.refactor_clock` — the α itself, with `0` meaning DISARMED (α is floored at
//!   `f64::MIN_POSITIVE`, so `0` is unambiguous and the stats block stays numeric throughout).
//! - `lp.simplex.factorization.update.scheme = "auto"`: **instance-adaptive FT chain** — decide, per instance, which
//!   refactor-clock × FT-update-scheme pair this model runs under (the shipped pair, the clock
//!   disarmed, or the append scheme), from the same solve-time model dimensions. Default off;
//!   a fixed `lp.simplex.factorization.update.scheme` turns it off, and an explicit
//!   `lp.simplex.factorization.rebuild.fill_clock` or `lp.simplex.factorization.update.scheme` — a pin
//!   on a routed knob itself — always wins over the route. The routed pair is on
//!   `stats.adaptive.ft_chain` (`0` default, `1` clock off, `2` append; absent when the route did
//!   not run); it is a firing canary only — pair `1` with `stats.refactorizes` and `2` with
//!   `stats.append_updates` to prove the knob actually moved.
//! - `lp.simplex.method.dual.pricing.use = "auto"`: **instance-adaptive dual pricer** — the `compound` unit:
//!   decide, per instance, which pricer the whole solve runs under, the **hard** compound (steepest
//!   edge, the default) or the **soft** one (Devex), from the same solve-time model dimensions.
//!   Chosen once before the solve and kept for all of it, because a reference-framework pricer
//!   cannot be entered mid-solve. Default off; a fixed `lp.simplex.method.dual.pricing.use` turns it off,
//!   and an explicit `lp.simplex.method.dual.pricing.use` — a pin on the routed knob itself —
//!   always wins over the route. The routed compound is on `stats.adaptive.compound`
//!   (`hard`|`soft`; absent when the route did not run). `hard` is the default pricer, so pair it
//!   with `stats.devex_iters` to see whether the pricer actually changed. **The routing tree is a
//!   placeholder** — it answers `hard` for every model, so turning the unit on changes nothing yet.
//! - `lp.simplex.method.dual.pricing.use = "dantzig" | "steepest" | "devex"`: the **dual**
//!   leaving-row rule, ignored by the primal driver; **default `steepest`** (dual steepest-edge).
//!   `dantzig` is the simplest rule and the DSE oracle. `devex` is the reference-framework rule —
//!   the same `Δ²/w` selection with weights maintained from data the pivot already computed, so no
//!   `τ` FTRAN and no exact recompute.
//! - `lp.simplex.method.dual.phase1.use = "costshift" | "boundflip"`: how the dual reaches dual
//!   feasibility from a cold root; **default `boundflip`**, the synthetic-bound phase 1.
//!   `costshift` is the fallback `boundflip` drops to on a degenerate root.
//! - `lp.simplex.method.dual.phase1.boundflip.pace = "conservative" | "adaptive"`: how aggressively
//!   `boundflip` phase 1 abandons a degenerate-grinding post-handoff loop to the cost-shift
//!   fallback. `adaptive` (default) is the `max(ntot, 5000)` window; `conservative` widens the
//!   floor to `20000`. The floor only bites on degenerate roots. Ignored unless
//!   `lp.simplex.method.dual.phase1.use = "boundflip"`.
//! - `lp.simplex.method.dual.phase1.costshift.strip = false`: disable the dual-side strip on the
//!   cost-shift phase-1 path (the bounded strip → flip/re-shift → re-solve rounds that remove the
//!   phase-1 cost shift and the perturbation/in-loop shifts on the dual's own terms), reverting to
//!   a one-shot strip whose exposed wrong signs all land on the Devex primal cleanup. No effect on
//!   the bound-flip phase 1, which returns before this point.
//! - `lp.simplex.method.primal.fixed_screen = false`: disable the primal pricing's movability
//!   screen — a fixed nonbasic (`lo == hi`) is never priced as an entering candidate (it cannot
//!   move and carries no dual sign condition), so the perturbation cleanup after a dual solve stops
//!   "flipping" every equality-row slack whose reduced cost is wrong-signed for its arbitrary seat
//!   at zero step. **The default since ADR 0076 (the primal pricing screens fixed nonbasics)**;
//!   `--no-…` restores the unscreened pricing. It changes the pivot path, not the optimum.
//! - `lp.simplex.dualize.mode = "auto"`: **the instance-adaptive dualize route** — decide per instance,
//!   from the presolved model's dimensions, whether to solve the LP dual (`lp.simplex.dualize.mode =
//!   "on"`) or the model as given; a fixed `lp.simplex.dualize.mode` turns it off, and an
//!   explicit `lp.simplex.dualize.mode` pins the knob and stands the route down. Refused while the tree
//!   is the pre-fit placeholder. The decision is on `stats.adaptive.dualize` (`primal|dual`).
//! - `lp.simplex.dualize.mode = "on" | "off"`: **the dualizer** — solve the LP dual of the presolved
//!   model and map the solution back; the basis is one row per primal column. Default `off`;
//!   `stats.dualized` echoes the setting.
//! - `lp.simplex.dualize.loop = "dual" | "primal"`: with `lp.simplex.dualize.mode = "on"` (or the
//!   route), **which loop solves the dual form**. `dual` (default): the dual simplex from the
//!   form's slack basis, which needs a dual phase 1 — on a form with nothing to flip, the
//!   bound-flip method can be abandoned after tens of thousands of pivots. `primal`: the
//!   small-basis child's maintained primal loop from the `z` basis (one `z` column per dual row,
//!   primal feasible by construction), so no phase 1 runs; a `z` basis the form cannot seat falls
//!   back to `dual`.
//! - `lp.simplex.presolve.implied.lone_infinite = "on" | "off"`: with the implied column-bound
//!   layer on, record a member's implied bound even when that member is its row's one unbounded
//!   contributor on that side, in the layer only — never materialized. `on` since
//!   ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's).
//!   Without it, a `[0, ∞)` column whose lower bound is implied by its own row is never admitted as
//!   implied free, because the residual reads `−∞` the moment any member — itself included — is
//!   unbounded. The same ADR set the aggregator's fill discipline: net cap 10, no per-row cap
//!   (`lp.simplex.presolve.aggregator.fill_cap = 5 lp.simplex.presolve.aggregator.row_fill = 20` is the earlier pair).
//! - `--presolve-dump PATH`: diagnostic — write the PRESOLVED model (the exact reduced LP the
//!   simplex walks) as free-format MPS to PATH before solving, so another solver can be handed it.
//! - `lp.simplex.method.dual.perturbation.on_boundflip_phase1`: probe — apply the perturbation on the bound-flip phase-1
//!   path too (the default path never perturbs; only the cost-shift fallback does). Off by default.
//! - `lp.simplex.method.dual.perturbation.before_phase1`: apply the cost perturbation before the
//!   synthetic phase-1 subproblem (the published timing) and carry it through the handoff; by
//!   default the solver perturbs at the handoff. Off by default.
//! - `lp.simplex.method.dual.perturbation.warm_entry`: perturb a WARM re-solve at entry
//!   unconditionally. By default the entry-time perturbation is gated on the child's distance from
//!   optimality, so a near-optimal child declines it and pays neither the strip nor the primal
//!   cleanup; a wrong decline is repaired at the first recompute that exposes the drift. Off by
//!   default.
//! - `lp.simplex.method.dual.perturbation.enabled`: enable the anti-degeneracy dual cost perturbation (off by default); the
//!   directed-sign perturbation is applied when not near-optimal and stripped at cleanup.
//! - `lp.simplex.method.dual.perturbation.scope = "nonbasic" | "all"`: which costs the perturbation
//!   touches. `nonbasic` (the default) perturbs nonbasic variables only, toward their seat; `all`
//!   is the published form (Koberstein 2005; Huangfu & Hall 2018) — every structural by bound type,
//!   basic included, boxed toward `sign(c)`, logicals at a `1e-12` base — so the ties on columns
//!   basic at the perturbation instant are broken too. Changes the pivot path, not the optimum;
//!   firing observable `stats.perturb_basic_applied`.
//! - `lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort = false`: run the BFRT walk on every
//!   first-group absorption stop. The default
//!   (ADR 0100 (the first group's stop is decided before the heap is built)) is the walk-skip
//!   pre-check also deciding the first group's absorption stop from the unsorted breakpoints (the
//!   group all boxed, its `Σ|α|·width` covering the step by a `1e-8` margin) and skipping the
//!   heapify and the walk as the non-boxed skip does. Both pick the same candidates;
//!   `stats.bfrt_g1_absorb_skips` counts the calls it decided.
//!   `lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort` is the explicit on.
//! - `lp.simplex.method.dual.ratio_test.unresolved_pivot = false`: take a pivot that is below the
//!   resolution of its entering column. The default refuses a chosen pivot under `1e-6` whose
//!   entering column holds an entry more than `1 / (2^8 eps)` times it, and re-runs the ratio test
//!   without it; `stats.dual_unresolved_pivot_rejects` counts the refusals.
//! - `lp.simplex.method.dual.ratio_test.crossing_cap`: (default off) — on a WIDE tie in the BFRT
//!   collect (sixteen or more breakpoints inside the tie band at the smallest ratio), a candidate
//!   the ratio test passes may cross its sign by at most what remains of the feasibility tolerance
//!   after what it has already crossed, instead of a full tolerance per pivot; a narrower tie keeps
//!   the default rule. Observables: `stats.crossing_cap_wide_ties` (collects that ran the budgeted
//!   pass) and `stats.crossing_cap_clamps` (candidates budgeted below a full tolerance).
//! - `lp.simplex.method.dual.ratio_test.absorb.gate = "always" | "storm"`: (default `always`) —
//!   when the absorption below is live. `storm` leaves boxed crossings to the recompute until one
//!   recompute flips more of them than the pivots since the previous recompute (the signature of a
//!   tied-candidate storm), then absorbs for the rest of the solve; `stats.absorb_armed_at` says
//!   the pivot it armed at, or `never`. Why: always-on absorption can shift the same boxed columns
//!   many times, and the accumulated shifts cost pivots where the recompute would have flipped them
//!   once.
//! - `lp.simplex.method.dual.ratio_test.absorb.once`: (default off) — absorb each boxed column at
//!   most once per recompute interval; a second crossing of the same column since the last
//!   from-scratch recompute is left standing for the recompute to flip (the column wants its other
//!   bound). Why: repeated re-absorption of the same columns accumulates shifts that cost pivots.
//!   Constant-free; `stats.absorb_once_deferred` counts the crossings left to the recompute.
//! - `lp.simplex.method.dual.ratio_test.absorb.bounded`: (default off) — absorb a boxed column only
//!   while its accumulated absorbed shift stays within `optimality_tol`; past it the column is
//!   genuinely infeasible at the true costs and its crossing is left to the recompute's flip. The
//!   bound is the tolerance the crossings are already judged by — no new constant.
//!   `stats.absorb_bounded_deferred` counts the crossings left to the recompute.
//! - `lp.simplex.method.dual.ratio_test.absorb.collect_sparse = false`: the absorption walks the
//!   whole touched support on every sparse-α pass, and the whole support again on a zero dual step.
//!   The default (ADR 0101 (the absorption walks only what can have crossed)) has the sparse update
//!   collect the absorption's candidates as it writes them, and on a zero dual step walks a
//!   standing-candidate list (the recompute's candidates, the flipped columns, the leaving
//!   variables) against the row. Both give the same result; `stats.absorb_sparse_candidate_walks`
//!   and `stats.absorb_standing_walks` count the passes it served.
//!   `lp.simplex.method.dual.ratio_test.absorb.collect_sparse` is the explicit on.
//! - `lp.simplex.method.dual.ratio_test.absorb.crossings = false`: a boxed candidate's sign
//!   crossing is left standing until the next recompute flips it. The default
//!   (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute))
//!   absorbs it at the pass: after each dual update, a boxed nonbasic in the pivot row's support
//!   whose reduced cost has crossed its sign by at most the tolerance is cost-shifted back to
//!   exactly zero (the recorded shift, stripped at the end with the perturbation), so no crossing
//!   accumulates across a tie and the recompute has nothing to flip. Non-boxed crossings stay the
//!   recompute's; the entering choice is unchanged. Observables: `stats.absorbed_crossings` and
//!   `stats.dual_recompute_flips`.
//! - `lp.simplex.method.dual.perturbation.multiplier = F`: diagnostic — scale the dual cost
//!   perturbation's magnitude (a `5e-7` base times `F`; `1.0` is the default). It reports
//!   `stats.perturb_nonbasic_applied` (nonbasic costs moved; `0` = the near-optimal gate declined
//!   every application).
//! - `lp.simplex.solves.btran_cost_model`: route each hyper-sparse BTRAN sparse-vs-dense by a per-call cost estimate
//!   instead of the fixed `K_HYPER_BTRAN` density threshold; off by default. NOT
//!   bit-identical (re-routing changes ‖ρ‖² → pivot order), so math-gated; only bites under
//!   `lp.simplex.method.dual.pricing.use = "steepest"` (the DSE validation-BTRAN storm).
//! - `lp.simplex.solves.ftran_col_routing`: route the entering-column FTRAN through the
//!   hyper-sparse machinery on the entering-column class's own result-density estimate instead of
//!   the always-dense sweep; **the default since
//!   ADR 0019 (the class-routed entering-column FTRAN is the default)**. The reachability solve
//!   reorders the triangular arithmetic, so the pivot path can differ while the optimum does not.
//!   `lp.simplex.solves.ftran_col_routing = false` restores the always-dense sweep.
//! - `lp.simplex.solves.density_sampling`: feed the entering-column class's density estimator on EVERY dense-routed
//!   solve from a strided sample of the result, instead of on every eighth solve from all of it.
//!   Identical scan budget; what changes is that a parked class observes a sparse regime when it
//!   turns rather than up to eight dense-routed solves later. Default off (`lp.simplex.solves.density_sampling = false`).
//! - `lp.simplex.solves.drift_check`: the dual simplex's per-pivot drift signal is a scalar
//!   alpha cross-check (compare the pivot element row-wise vs column-wise, `||α_col|−|α_row|| >
//!   1e-7·min`) instead of an O(nnz B) FTRAN-residual sweep; **the default since
//!   ADR 0020 (the alpha cross-check is the dual spine's drift signal)**. Where either signal
//!   fires, refactorize timing moves, so the pivot path can differ while the optimum does not.
//!   `lp.simplex.solves.drift_check = false` restores the residual sweep. Dual only; the
//!   primal loops keep the residual sweep either way.
//! - `lp.simplex.factorization.markowitz_limit = N | "exact"`: cap the bucketed Markowitz
//!   pivot-candidate scan to `N` entries; `exact` pins the exhaustive-equivalent order. **The
//!   default is the cap at `DEFAULT_SEARCH_LIMIT = 8`**, because the exact search causes more fill
//!   on dense bumps — `SparseLu::new` sets `search_limit: Some(8)`, so no flag and
//!   `lp.simplex.factorization.markowitz_limit = 8` are the same run. The cap **does** reach the
//!   shipped `bump` kernel: `BumpInvert::invert` forwards it to `markowitz_eliminate_flat` →
//!   `choose_pivot_flat`, and tightening it moves the pivot sequence, `lu_fill_*` and the iteration
//!   count. Its effect on solve time is small, because the arithmetic-free triangular peel takes
//!   95%+ of the elimination steps and performs no pivot search at all. Pinned by
//!   `factorize_documented_defaults_pin`.
//! - `lp.simplex.factorization.use = "bump" | "markowitz" | "flat_csc"`: which from-scratch INVERT
//!   kernel factorizes the basis (ADR 0002 (Pluggable strategies)'s pluggable seam). **The default
//!   is `bump`** — the peel+bump kernel
//!   (ADR 0016 (The default INVERT backend is the peel+bump kernel)). `markowitz` and `flat_csc`
//!   (byte-identical to `markowitz`) are **older kernels kept for comparison**, and they are much
//!   slower on large models. Passing this flag "to select the default" therefore selects a slower
//!   kernel unless it names `bump`. To check which kernel ran, read `SparseLu::invert_backend_name`
//!   — **`stats.composition` does NOT name the INVERT kernel** (it reports the basis *type* plus
//!   the pricer / ratio-test / phase-1 tuple, so it reads identically under all three backends).
//!   Pinned by `factorize_documented_defaults_pin`.
//! - `lp.simplex.factorization.rebuild.on_drift = true|false`: **the drift-triggered rebuild** — the periodic
//!   `x_B` resync (every 64 pivots) requests the next pivot's refactorize when the drift it measured
//!   is above the quiet bar (`feasibility_tol / 64`), and the eta-count cap rises to a memory guard
//!   (4000) so a chain on a near-diagonal factor is no longer cut every 200 pivots. Default `false`;
//!   an explicit `lp.simplex.factorization.rebuild.eta_budget` wins over the guard. `stats.drift_refactorizes` counts
//!   the rebuilds it asked for.
//! - `lp.simplex.factorization.rebuild.amortized_clock = true|false`: **the amortized refactorize clock** —
//!   the forward solves tick the work spent in the update part (the Forrest–Tomlin etas and the
//!   appended columns of `U`), and a chain that reaches the eta-count budget runs on while those
//!   ticks are below the fresh factor's own build cost, up to the memory guard (4000): it only
//!   lengthens a chain where the rebuild would not yet pay. Default `true`;
//!   `stats.amortized_clock_refactorizes` counts the chains it lengthened.
//! - `lp.simplex.factorization.rebuild.work_clock = RHO|off`: **the eta-walk work clock** — every
//!   hyper-sparse solve leg ticks the nodes its reach visited (a dense leg ticks `m`) and the basis
//!   is rebuilt once the ticks since the last rebuild exceed `RHO` times the fresh factor's
//!   nonzeros: both sides of the refactorize trade in deterministic counts, under one constant.
//!   Default `off`; while armed the eta-count cap is the memory guard (4000) unless set explicitly.
//!   `stats.work_clock_refactorizes` counts the rebuilds it ordered.
//! - `lp.simplex.factorization.rebuild.eta_budget = K`: the eta-count backstop at which a rebuild is forced regardless of the
//!   residual trigger; compiled default **200** (`DEFAULT_ETA_BUDGET`). Below the default is
//!   the direction never measured.
//! - `lp.simplex.factorization.rebuild.fill_clock = A | "off"`: the synthetic-clock refactorize trigger
//!   — additionally rebuild once the accumulated eta-file nnz exceeds `A × base_fill`. Compiled
//!   default **α = 2.0** (`DEFAULT_REFACTOR_CLOCK_ALPHA`,
//!   ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)); `off` disarms
//!   it and leaves only the count budget. Work units, not wall clocks, so the trigger stays
//!   deterministic.
//! - `--max-iters N` / `--time-limit SECS`: the benchmark guard rails. Cap the solve at `N`
//!   simplex iterations (default 1,000,000) and/or `SECS` wall seconds (default unlimited);
//!   exceeding either exits with `Model status: Iteration limit` — a resource-cap exit, never a
//!   false Optimal/Infeasible. The benchmark harness passes both so a non-converging arm fails
//!   fast instead of grinding the machine.
//! - `--dive PATH`: after the root solve, replay a branch-and-bound **dive** by dual warm start —
//!   the workload a MIP solver actually poses to its LP engine. `PATH` is a text file, one node per
//!   line, each line the node's **absolute, cumulative** column bounds as `col lo hi` triples
//!   (`inf` / `-inf` allowed, `#` starts a comment). Node `k` is re-solved from node `k-1`'s optimal
//!   basis (the root's for `k = 1`) through the warm-start entry a branch-and-bound driver calls on
//!   every branch, with this command's solver options; presolve must be `off` and the driver `dual`, since
//!   a node re-solve owns the model space and enters through the dual. The dive stops at the first
//!   node that is not Optimal (an Infeasible child is the normal end of a chain). Emits a
//!   `dive.*=value` block after the root's report:
//!
//!   ```text
//!   dive.nodes=10                      nodes in the file
//!   dive.node.1.status=Optimal         per node: Optimal | Infeasible | Unbounded | Iteration limit
//!   dive.node.1.objective=-30.0        only when Optimal
//!   dive.node.1.iters=17
//!   dive.node.1.degenerate_dual_pivots=4   feature `stats`: the CHILD's own zero-dual-step pivots
//!   dive.node.1.refactorizes=1
//!   dive.node.1.residual_refactorizes=0   feature `stats`: the child's rebuilds by trigger —
//!   dive.node.1.eta_budget_refactorizes=0   `refactorizes` is one startup plus these three,
//!   dive.node.1.other_refactorizes=0        and a singular repair overlays any of them
//!   dive.node.1.wall_secs=0.000412     the re-solve alone, on the solver's own clock
//!   dive.resolves=10                   nodes actually re-solved
//!   dive.resolve_iters=131             sums over the re-solves — the root is NOT pooled in
//!   dive.resolve_refactorizes=10
//!   dive.perturb_warm_entry_applied=10  re-solves that perturbed at entry
//!   dive.perturb_warm_entry_declined=0   ...and those the near-optimal gate turned down
//!   dive.resolve_wall_secs=0.004910
//!   dive.stopped_at=4                  only when the dive ended before the last node
//!   ```
//! - `lp.simplex.dive.handle = false`: with `--dive`, replay through the stateless
//!   `reoptimize` entry instead of the **persistent warm-start handle** (`LpReopt`, the default).
//!   The handle keeps one solver alive across the chain: every child is re-solved on its parent's
//!   LU and edge weights with no `[A|−I]` rebuild and no cold factorize. `dive.reopt_handle=1|0`
//!   says which ran, and a child on the handle reports `refactorizes=0` unless the solve's own
//!   refactorize triggers fire.
//! - `lp.simplex.dive.pivot_budget = "on" | "off"`: with `--dive` on the handle, a Devex child gets a pivot
//!   budget equal to the root's own pivot count; a child that spends it is aborted and re-entered
//!   on the same node from the parent's basis on exact steepest-edge weights, and the handle
//!   prices every later child on steepest-edge. `dive.node.K.budget_abort=<pivots discarded>` on
//!   the child it fired on; `dive.budget_aborts` sums them. Off by default.
//! - `lp.simplex.dive.pivot_budget = F`: how much of the root's pivot count that budget
//!   is (default: a fitted constant). `1.0` is one whole root — what
//!   ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge) shipped `on`
//!   with; `0.0` aborts the first Devex child on entry, so the dive prices steepest-edge from its
//!   second node. Read only when `lp.simplex.dive.pivot_budget = "on"`.
//! - `lp.simplex.dive.root_restart = "on" | "off"`: with `--dive` on the handle, a
//!   steepest-edge child after the first is paused at the root's own pivot count, and goes on
//!   from the root's basis when that starts closer to feasible (the sum of primal
//!   infeasibilities) than the paused child stands, and from where it paused otherwise.
//!   `dive.node.K.root_restart=<pivots discarded>` on the child it restarted; `dive.root_restarts`
//!   and `dive.root_restarts_declined` count both outcomes. On by default; `"off"` turns it off.
//! - `lp.simplex.dive.tau_guard = "on" | "off"`: with `--dive` on the handle, a child priced
//!   on its parent's inherited steepest-edge weights (`lp.simplex.dive.edge_weight =
//!   "inherit"`) watches what its `τ = B⁻¹ρ` solve costs — the abandonment switch's own
//!   affordability criterion — and once that has held on more than 5 % of the pivots evaluated
//!   after the sensor's settle, the child is aborted and re-entered on the same node from the
//!   parent's basis on a fresh Devex framework; the handle prices every later child on Devex.
//!   `dive.node.K.tau_abort=<pivots discarded>` on the child it fired on; `dive.tau_aborts` sums
//!   them. **Off by default**: no density criterion reliably separates the dives it helps from the
//!   dives where inherited steepest-edge is faster. Inert on a Devex child.
//! - `lp.simplex.dive.edge_weight = "inherit" | "devex" | "auto"`: the pricer a warm child
//!   re-solved on the handle runs (default `inherit`, ADR 0093: a warm child inherits its parent's
//!   steepest-edge weights — carried on the handle's own basis, re-established exactly by one
//!   recompute on a restored entry). `devex` is the off-switch:
//!   ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s fresh
//!   Devex framework on every child, which
//!   ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge)'s pivot
//!   budget rides. `auto` picks Devex only when the parent's τ-density sensor read steepest-edge's
//!   `τ = B⁻¹ρ` solve dense (at or above 0.10 with at least 2,000 rows, the abandonment switch's
//!   own bar). A child is a new solve entered from pivot 0, so this is not the mid-solve switch a
//!   reference framework cannot take. `dive.node.K.pricer` says what each child ran.
//! - `lp.simplex.dive.dual_form.long_step = "on" | "off"`: with `lp.simplex.dive.dual_form.mode = "on"`, whether the small-basis child
//!   runs the primal driver's **long-step ratio test** over its `z±` pairs — the mirror of the
//!   bound-flipping dual ratio test: a basic pair member driven to zero hands its row to its
//!   partner and the step continues while the slope stays improving. Default `on`; `off` is the
//!   read of what the long step is worth. Inert without `lp.simplex.dive.dual_form.mode = "on"`. Each node prints
//!   `dive.node.N.pair_flips`.
//! - `lp.simplex.dive.dual_form.inherit_weights = "on" | "off"`: with `lp.simplex.dive.dual_form.mode = "on"`, whether the small-basis
//!   child carries its Devex reference frame from one child to the next on the handle (the
//!   mirror of the shipped child's inherited steepest-edge weights) or starts every child on a
//!   unit frame. Default `on`; `off` is the read of what the inherited frame is worth. Inert
//!   without `lp.simplex.dive.dual_form.mode = "on"`.
//! - `lp.simplex.dive.dual_form.perturb = "on" | "off"`: with `lp.simplex.dive.dual_form.mode =
//!   "on"`, whether the small-basis child perturbs its dual form's right-hand sides at entry by the
//!   default cost-perturbation formula — the mirror of the shipped child's warm-entry cost
//!   perturbation, which keeps the share of degenerate pivots low. Default `on`. Inert without
//!   `lp.simplex.dive.dual_form.mode = "on"`. Each node prints `dive.node.N.rhs_perturbed`.
//! - `lp.simplex.dive.dual_form.steepest_edge = "on" | "off"`: with
//!   `lp.simplex.dive.dual_form.mode = "on"`, whether the small-basis child prices on **the mirror
//!   of the shipped child's dual steepest edge** — the Forrest–Goldfarb recurrence on the dual
//!   form, the norm restricted to the basic positions the `y` columns hold (which is the primal's
//!   dual steepest-edge weight of the row the column's counterpart is basic in), seeded from the
//!   root's dual steepest-edge weights — or on the Devex frame. Default `off`. Inert without
//!   `lp.simplex.dive.dual_form.mode = "on"`.
//! - `lp.simplex.dive.dual_form.steepest_unit_seed = "on" | "off"`: with `lp.simplex.dive.dual_form.steepest_edge = "on"`, start the
//!   mirror's frame from unit weights (projected steepest edge, the first child's basis as the
//!   reference frame) instead of the root's dual steepest-edge weights — the honest seed where the
//!   root solved scaled and the children solve the model as given. Default `off`.
//! - `lp.simplex.method.primal.price_maintained = "on" | "off"`: the primal driver prices from
//!   **maintained reduced costs** and an infeasibility list instead of recomputing every reduced
//!   cost (and BTRANning twice) per pivot. Default `off`; the small-basis child turns it on for its
//!   own solves. Exposed so the cold primal driver can run with it (`lp.simplex.method.use =
//!   "primal"`).
//! - `lp.simplex.dive.dual_form.mode = "on" | "off" | "auto"`: **the small-basis child** — with
//!   `--dive` on the handle, every warm child is re-solved on the model's **LP dual** (one row per
//!   primal column) from the parent's basis carried onto that form by complementarity; a primal
//!   bound change is a cost change there, so the child is a primal simplex phase 2 on a basis of
//!   `n` rows, which is much smaller on a tall model. Default `auto` (the route,
//!   ADR 0105 (a warm child on a tall model is raced onto the dual form); `off` is the off-switch).
//!   `auto` is the route: on a model with more rows than columns (the dual form's basis is the
//!   smaller one) the first child is **raced** — the two forms interleaved in rounds of equal work
//!   (the deterministic count `stats.work` reports): the shipped child's first 32 pivots set the
//!   first round's work, each form then runs until its work reaches the round's, the target
//!   doubling each round, each form re-entering on the basis its round left it at — and the dive
//!   continues on the form that concluded first (the node prints `race_other_iters` and
//!   `race_other_work`, the losing form's pivots and work; the pivots are pooled into the totals);
//!   a wider model takes the shipped child without asking. Each node prints its `work`, and
//!   `dive.node.N.form=dual|primal`; a node the dual form cannot carry (a bound that turns finite,
//!   a statement the map cannot seat) falls back to the shipped child and reads `primal`.
//! - `--stats`: after the solve, append a `stats.*=value` block to **stdout** (one key per line).
//!   The benchmark harness only parses `proc.stdout`; `stats.*` keys use `=` not `:` as the
//!   separator, so they don't collide with the existing `Key: value` report lines. Every key is
//!   numeric **except the identity/route keys** — `stats.composition`, which names the
//!   strategy composition that ran, `stats.node_shape_route`, and `stats.adaptive.compound`, which
//!   name a chosen route; the harness's `stats.<key>=<number>` regex simply skips them, which is
//!   deliberate — they are there to be read, not aggregated.
//!   Keys emitted:
//!
//! ```text
//! stats.composition=(einheit::lp::basis::sparse_lu::SparseLu, einheit::lp::pricing::Devex, …)
//! stats.iters=417
//! stats.iters_total=417
//! stats.work=1834220
//! stats.wall_secs=0.042
//! stats.adaptive.refactor_clock=1
//! stats.adaptive.compound=hard
//! stats.refactorizes=3
//! stats.residual_refactorizes=1
//! stats.eta_budget_refactorizes=2
//! stats.other_refactorizes=0
//! stats.xb_resyncs=0
//! stats.xb_periodic_resyncs=34
//! stats.xb_periodic_skips=0
//! stats.lu_fill_peak=4821
//! stats.lu_fill_first=4102
//! stats.lu_fill_sum=14463
//! stats.phase1.iters=120
//! stats.phase1.wall_secs=0.004
//! stats.phase1.refactorizes=1
//! stats.dual_loop.iters=0
//! stats.dual_loop.wall_secs=0.000000
//! stats.dual_loop.refactorizes=0
//! stats.primal2.iters=297
//! stats.primal2.wall_secs=0.038
//! stats.primal2.refactorizes=2
//! stats.presolve.rows_before=1761
//! stats.presolve.rows_after=937
//! stats.presolve.cols_before=1500
//! stats.presolve.cols_after=1421
//! stats.presolve.nnz_before=5765
//! stats.presolve.nnz_after=4210
//! stats.presolve.fixed_columns=79
//! stats.presolve.merged_columns=0
//! stats.presolve.row_nnz_max=14
//! stats.presolve.row_nnz_p95=9
//! stats.presolve.col_nnz_max=11
//! stats.presolve.col_nnz_p95=7
//! stats.presolve.dup_obj_cols=812
//! stats.presolve.eq_rows=311
//! stats.presolve.zero_rhs_rows=402
//! stats.presolve.degen_start_rows=402
//! stats.presolve.infeas_start_rows=0
//! stats.presolve.zero_obj_cols=609
//! ```
//!
//! - `--fingerprint`: after the solve, append the full **behavior fingerprint** — the objective
//!   pinned to the bit plus FNV-1a hashes of the vertex and basis — as a `fp.*=value` block on
//!   **stdout** (independent of `--stats`), so two builds can be compared field-for-field. Keys:
//!   `fp.status`, `fp.obj_bits`, `fp.x_fnv`, `fp.bv_fnv`, `fp.x_len`, `fp.bv_len`. Intended for
//!   `lp.simplex.presolve.mode = "off"`: under presolve the reported `x` is post-solved while
//!   `basic_vars` is the reduced basis, so the pair is only coherent with presolve off.
//! - `--solution`: print the returned primal point, one `sol.NAME=value` line per column, in the
//!   ORIGINAL model's space (post-postsolve).
//!
//! The `stats.presolve.*` keys are only emitted when presolve actually ran (on, or auto and
//! model rows ≥ threshold); they are absent otherwise. The `stats.eta_budget_refactorizes` value is the refactorize
//! frequency that Forrest–Tomlin reduces (it measures full from-scratch rebuilds forced by
//! eta-budget exhaustion or a singular update). Use it as the FT before/after headline in
//! benchmark studies.
// **Every flag below defaults to the shipped carry, not to a hardcoded value.** The CLI seeds its
// defaults from `Options::default()` (see `cli::flags::Settings`), so `einheit lp <file>` with no flags runs exactly
// the compiled carry — today dual + DSE + bound-flip phase 1 + presolve-on. A flag only
// ever *overrides* that. Do not read a variant's `#[derive(Default)]` to learn what runs: those are
// the historical baselines each knob was introduced against, and `Options::default()` overrides
// them (see `simplex::options`).
//
// - `lp.simplex.method.primal.pricing.use = "devex" | "dantzig"`: entering-variable rule (ADR 0002 (Pluggable strategies)); carry `devex`.
//
// - `lp.simplex.method.use = "primal" | "dual"`: which simplex driver runs the solve (ADR 0002); **carry `dual`**.
//   `primal` selects the cross-check driver.
//
// - `lp.simplex.method.primal.start_crash`: **primal start-construction** — replace the all-logical start with a
//   nonsingular structural crash basis (a network spanning forest + Hellerman–Rarick singleton
//   cascade) before the first factorization. Default-off race component (the node-shape method
//   race); meaningful only under `lp.simplex.method.use = "primal"`, ignored by the dual carry. `lp.simplex.method.primal.start_crash = false`
//   is the OFF arm.
//
// - `lp.simplex.method.primal.ratio_test = "standard" | "harris"`: the ratio test of the primal loops, the
//   cleanup after the dual included. `harris` (default) is the two-pass test (Harris 1973);
//   `standard` is the exact minimum ratio with a largest-pivot tiebreak among exact ties, the
//   default until the Harris test passed the LP and the MILP gate.
//
// - `lp.simplex.method.use = "by_shape"`: **increment 2** — the node-shape method selector. Scans the
//   post-presolve model for network-likeness (2-entry-column share + max row degree) and routes a
//   network-like model to primal+crash, everything else to the dual carry. Default-off; when on it
//   OVERRIDES `lp.simplex.method.use`/`lp.simplex.method.primal.start_crash` per instance (it is the routing policy). The route is on
//   `stats.node_shape_route` (off|carry|crash). `lp.simplex.method.use = "dual"` is the OFF arm.
//
// - `lp.simplex.method.dual.slipstream.sparse_basic_update`: **slipstream member 2** — the pivot commit's `x_B` fold rides the
//   entering column's armed support instead of the dense `0..m` scan (the pattern; falls
//   back to the dense fold on pivots with no armed support). Its compiled default is `false`; on
//   the shipped configuration the slipstream route turns it on per solve, and naming this flag
//   pins it and disarms that route. `lp.simplex.method.dual.slipstream.sparse_basic_update = "off"` is the OFF arm; fired-count on
//   `stats.xfold_sparse_folds`.
//
// - `lp.simplex.factorization.update.scheme = "auto"`: **instance-adaptive FT chain** — decide, per instance, which
//   refactor-clock × FT-update-scheme pair this model runs under (the shipped pair, the clock
//   disarmed, or the append scheme), from the same solve-time model dimensions. Default-off race
//   arm; a fixed `lp.simplex.factorization.update.scheme` is the OFF arm, and an explicit `lp.simplex.factorization.rebuild.fill_clock` or
//   `lp.simplex.factorization.update.scheme` — a pin on a routed knob itself — always wins over the route. The routed pair is
//   on `stats.adaptive.ft_chain` (`0` carry, `1` clock off, `2` append; absent when the route did
//   not run); it is a firing canary only — pair `1` with `stats.refactorizes` and `2` with
//   `stats.append_updates` to prove the knob actually moved.
//
// - `lp.simplex.method.dual.pricing.use = "dantzig" | "steepest" | "devex"`: the **dual** leaving-row rule, ignored by the
//   primal driver; **carry `steepest`** (dual steepest-edge). `dantzig` is the spine / DSE
//   oracle. `devex` is the reference-framework rule — the same `Δ²/w` selection with weights
//   maintained from data the pivot already computed, so no `τ` FTRAN and no exact recompute.
//
// - `lp.simplex.method.dual.phase1.use = "costshift" | "boundflip"`: how the dual reaches dual feasibility from a cold root
//   **carry `boundflip`**, the synthetic-bound phase 1. `costshift` is the spine, and
//   the fallback `boundflip` drops to on a degenerate root.
//
// - `lp.simplex.dualize.mode = "auto"`: **the instance-adaptive dualize route** — decide per instance, from the
//   presolved model's dimensions, whether to solve the LP dual (`lp.simplex.dualize.mode = "on"`) or the model as
//   given; a fixed `lp.simplex.dualize.mode` is the OFF arm, and an explicit `lp.simplex.dualize.mode` pins the knob and
//   stands the route down. Refused while the tree is the pre-fit placeholder. The decision is on
//   `stats.adaptive.dualize` (`primal|dual`).
//
// - `lp.simplex.method.dual.perturbation.scope = "nonbasic" | "all"`: which costs the perturbation touches. `nonbasic` (the
//   carry) perturbs nonbasic variables only, toward their seat; `all` is the published form
//   (Koberstein 2005; Huangfu & Hall 2018) — every structural by bound type, basic included,
//   boxed toward `sign(c)`, logicals at a `1e-12` base — so the ties on columns basic at the
//   perturbation instant are broken too. Same-optimum path change, math-gated; firing
//   observable `stats.perturb_basic_applied`.
//
// - `lp.simplex.factorization.rebuild.fill_clock = A | "off"`: the synthetic-clock refactorize trigger — additionally rebuild
//   once the accumulated eta-file nnz exceeds `A × base_fill`. Compiled default **α = 2.0**
//   (`DEFAULT_REFACTOR_CLOCK_ALPHA`, ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)); `off` disarms it to the pre-count-budget-only
//   carry. Work units, not wall clocks, so the trigger stays deterministic.
//
// - `lp.simplex.dive.dual_form.mode = "on" | "off" | "auto"`: **the small-basis child** — with `--dive` on the handle, every
//   warm child is re-solved on the model's **LP dual** (one row per primal column) from the
//   parent's basis carried onto that form by complementarity; a primal bound change is a cost
//   change there, so the child is a primal simplex phase 2 on a basis of `n` rows — the
//   mechanism SoPlex's row representation and GLOP's dualizer win the tall cells with. Default
//   `auto` (the route, ADR 0105 (a warm child on a tall model is raced onto the dual form); `off`
//   is the off-switch). `auto` is
//   the route: on a model with more rows than columns (the dual form's basis is the smaller one)
//   the first child is **raced** — the two forms interleaved in rounds of equal work (the
//   deterministic count `stats.work` reports): the shipped child's first 32 pivots set the first
//   round's work, each arm then runs until its work reaches the round's, the target doubling each
//   round, each arm re-entering on the basis its round left it at — and the dive continues on
//   the form that concluded first (the node prints `race_other_iters` and `race_other_work`, the
//   losing arm's pivots and work; the pivots are pooled into the totals); a wider model takes the
//   shipped child without asking. Each node prints its `work`, and
//   `dive.node.N.form=dual|primal`; a node the dual form cannot carry (a bound that turns finite,
//   a statement the map cannot seat) falls back to the shipped child and reads `primal`.
// - `lp.simplex.method.dual.slipstream.mode = "by_size"`: **the slipstream configuration — NOT the default since ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried).** The
//   cross-phase per-iteration-sparsity configuration (build-gate charter
//   `2026-08-12-racing-charter-slipstream-1545 (The build-gate charter for slipstream — the cross-phase per-iteration-sparsity configuration (chuzr-set regime routing, sparse x_B fold with INVERT-anchored resync, per-role density sensor, dual Devex, DSE abandonment) raced as one whole configuration against the dense-sweep carry. Rung 1; debt owner: the LP specialist.)`), raced as ONE configuration against the carry and
//   never lever-swapped in piecewise. The member set is the sparse CHUZR (`lp.simplex.method.dual.slipstream.candidate_set`) and
//   the sparse `x_B` fold (`lp.simplex.method.dual.slipstream.sparse_basic_update`), and the shipped configuration is **arm + route**: the
//   solve entry decides from the post-presolve model's shape whether the members engage, because
//   both replace a dense `0..m` pass with a sparse one and only repay their per-pivot maintenance
//   above a size crossover. A default solve is therefore already route-armed and this flag merely
//   restates it (it still re-arms the route after an earlier `lp.simplex.method.dual.slipstream.mode = "off"`). Naming a member
//   knob directly pins it and disarms the route; `lp.simplex.method.dual.slipstream.mode = "always"` runs the unrouted arm;
//   **`lp.simplex.method.dual.slipstream.mode = "off"` is the off-switch — it disarms the route and returns both members to their
//   compiled defaults, which is the pre-flip carry wholesale.** The resolved arm is echoed on
//   `stats.slipstream` (`0` off · `1` engaged · `2` armed but routed to the carry); member
//   non-vacuity rides the members' own counters (`stats.chuzr_set_scans`,
//   `stats.xfold_sparse_folds`). The DSE abandonment switch (`lp.simplex.method.dual.pricing.steepest.fallback = "devex"`) was built as a
//   candidate member and is deliberately NOT in the set — see its own bullet.
//
// - `lp.simplex.method.dual.slipstream.mode = "always"`: **the unrouted slipstream arm** — every member engaged whatever the
//   model's size, i.e. `lp.simplex.method.dual.slipstream.mode = "by_size"` as increments 1-5 measured it. The A/B arm for re-racing the
//   route itself, and the arm the size route's training corpus is drawn against.
//
// - `lp.simplex.method.dual.pricing.steepest.fallback = "devex"`: **the DSE→Devex abandonment switch** — maintain a per-role
//   solve-density sensor and, once steepest-edge's `tau = B^-1 rho` FTRAN is measurably not paying
//   for itself on this instance, abandon it for the Devex reference framework for the rest of the
//   solve (one-way; a fresh framework is initialised at the switch). The criterion carries a ratio
//   term and an absolute term, and **its constants are provisional pending a forge fitting**.
//   No-op under any pricer but steepest-edge. `lp.simplex.method.dual.pricing.steepest.fallback = "off"` is the OFF arm; firing
//   observables `stats.dse_abandoned` (0/1) and `stats.dse_abandon_iter` (the pivot it fired on,
//   0 if never).
//
//   **Default-off and NOT a `lp.simplex.method.dual.slipstream.mode = "by_size"` member.** The criterion picks the right instances, but
//   the mid-solve delivery does not: measured on fastxgemm-n2r6s0t2, entering Devex at pivot 525
//   costs 11.2x the carry's wall while entering it at pivot 0 (`lp.simplex.method.dual.pricing.use = "devex"`) *wins* at
//   0.80x. It is kept in-tree as a parallel investment; the run page
//   `2026-08-12-dse-abandonment-switch-increment-5 (Slipstream increment 5 — the per-role density sensor and the DSE→Devex abandonment switch land as `--dse-abandon`, default-off. The criterion works: it fires on exactly the cells where Devex is the better pricer and stays silent on the controls. The mid-solve DELIVERY does not: on fastxgemm-n2r6s0t2 entering Devex at pivot 525 costs 11.16x the carry while entering it at pivot 0 WINS at 0.80x. The switch is therefore NOT a slipstream member; the destination is, and the follow-up is an instance-adaptive route.)` holds the numbers.
//
// - `lp.simplex.method.dual.pricing.steepest.exact_on_accept` / `lp.simplex.method.dual.pricing.steepest.exact_on_accept = false`: **ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) — the accepted leaving row's
//   DSE weight is replaced by its exact `ρᵀρ` before the Forrest–Goldfarb recurrence consumes it**
//   (the same choice HiGHS makes in its own row-choice step: the exact weight is written on every candidate; the
//   pre-flip carry wrote it back only on a reject, so the recurrence consumed an approximation the
//   one-sided accept test bounds only from below and propagated its error to every touched row).
//   **Default ON** (Cruise ship-gate 0.8670, Sprint 0.8095, 22/22 same optimum); `--no-…` is the
//   pre-flip carry, the A arm of any re-race. Firing observable `stats.dse_exact_writes` (one per
//   accepted DSE CHUZR; 0 under `--no-…`); mechanism readout `stats.dse_rechooses` /
//   `stats.dse_recomputes`, which fall to 0 on the large-m cells (seymour 415/19 → 0/0).
//
// - `lp.simplex.method.dual.price_accumulate` / `lp.simplex.method.dual.price_accumulate = false`: **ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75) — row-wise PRICE by plain
//   accumulation** (the same row-wise PRICE shape HiGHS runs): the pivot row `α = ρᵀ[A | −I]` is folded row-wise
//   into the dense `α` — a touched bitset while ρ is hyper-sparse (≤ 12.5%), an untracked fold up
//   to 0.75 ρ density (HiGHS's own switch point), the column sweep above. The
//   pre-flip carry's row-wise arm was a rank-ordered scatter kept bit-identical to the sweep, and
//   switched to the sweep at 12.5%. **Default ON** (Cruise 0.9241, Sprint 0.9456, 22/22 same
//   optimum; PRICE 249 → 30 µs/iter on neos-662469); `--no-…` is the pre-flip carry. Firing
//   observable `stats.price_accumulate_projections` (0 under `--no-…`).
//
// - `lp.simplex.method.dual.pricing.steepest.recompute = "auto"`: **instance-adaptive DSE recompute** — decide, per instance, whether the
//   batched B⁻ᵀ DSE recompute or the per-row carry runs, from the solve-time model dimensions
//   (a decision tree fitted on a forge tuning corpus,; the crossover). Default-off
//   race arm; a fixed `lp.simplex.method.dual.pricing.steepest.recompute` is the OFF arm, and an explicit
//   `lp.simplex.method.dual.pricing.steepest.recompute` always wins over the predictor. The routed decision is on
//   `stats.adaptive.dse_batch` (1 = batched, 0 = per-row; absent when the predictor did not run).
//
// - `lp.simplex.factorization.rebuild.fill_clock = "auto"`: **instance-adaptive refactorize clock** — decide, per instance, which
//   synthetic refactorize clock α this model runs under (the shipped constant, the eager α=1.0
//   arm, or the clock disarmed), from the same solve-time model dimensions. Default-off race arm;
//   a fixed `lp.simplex.factorization.rebuild.fill_clock` is the OFF arm, and an explicit `lp.simplex.factorization.rebuild.fill_clock` always wins
//   over the predictor. The routed α is on `stats.adaptive.refactor_clock` — the α itself, with
//   `0` meaning DISARMED (α is floored at `f64::MIN_POSITIVE`, so `0` is unambiguous and the
//   stats block stays numeric throughout).
//
// - `lp.simplex.method.dual.pricing.use = "auto"`: **instance-adaptive dual pricer** — the `compound` unit: decide,
//   per instance, which pricer the whole solve runs under, the **hard** compound (steepest edge,
//   the default) or the **soft** one (Devex), from the same solve-time model dimensions. Chosen
//   once before the solve and kept for all of it, because a reference-framework pricer cannot be entered
//   mid-solve (`2026-08-12-a-reference-framework-pricer-cannot-be-entered-mid-solve (Devex from pivot 0 wins 0.80x on fastxgemm; Devex entered at pivot 525 of the same solve costs 11.16x — 14x worse than the constant it was reaching for, with a fresh framework initialised at the switch. A reference-framework pricer's quality depends on the pivot path that produced its anchor basis, so a clean entry is not enough to make it switchable mid-solve.)`): the prize is
//   the spread increment 5 measured, Devex from pivot 0 winning 0.83× on fastxgemm-n2r6s0t2
//   and 0.648× on CMS750_4 while losing 1.98× on seymour. Default-off race arm;
//   a fixed `lp.simplex.method.dual.pricing.use` is the OFF arm, and an explicit `lp.simplex.method.dual.pricing.use` — a pin on the routed
//   knob itself — always wins over the route. The routed compound is on `stats.adaptive.compound`
//   (`hard`|`soft`; absent when the route did not run), and it is a **firing canary only**: `hard`
//   IS the carry pricer, so pair it with `stats.devex_iters` to prove the pricer actually changed.
//   **The routing tree is still the placeholder** — it answers `hard` for every model, so an
//   armed unit is a no-op against the carry until the forge fit lands.
//
// - `lp.simplex.method.dual.phase1.boundflip.pace = "conservative" | "adaptive"`: how aggressively `boundflip` phase 1 abandons a
//   degenerate-grinding post-handoff loop to the cost-shift fallback. `adaptive`
//   (default) is the `max(ntot, 5000)` window; `conservative` widens the floor to `20000` (the
//   pre-behaviour). Both are byte-identical on the broad-9; the floor only bites on degenerate
//   roots. Ignored unless `lp.simplex.method.dual.phase1.use = "boundflip"`.
//
// - `lp.simplex.method.dual.phase1.costshift.strip = false`: — disable the dual-side strip on the cost-shift phase-1
//   path (the bounded strip → flip/re-shift → re-solve rounds that remove the phase-1 cost shift
//   AND the perturbation/in-loop shifts on the dual's own terms), reverting to the pre-
//   one-shot strip whose exposed wrong signs all land on the Devex primal cleanup. The A arm of
//   any strip re-race; no effect on the bound-flip carry, which returns before this seam.
//
// - `lp.simplex.method.primal.fixed_screen = false`: disable the primal pricing's movability screen — a fixed
//   nonbasic (`lo == hi`) is never priced as an entering candidate (it cannot move and carries
//   no dual sign condition), so the perturbation cleanup after a dual solve stops "flipping"
//   every equality-row slack whose reduced cost is wrong-signed for its arbitrary seat at zero
//   step (dfl001: 781 such pivots on an already-optimal basis). **The carry default since ADR
//   0076 (the primal pricing screens fixed nonbasics)** (Tempo ship-gate 0.9905 at 16 cycles,
//   Sprint 0.9884); `--no-…` reaches the pre-flip A arm. Same-optimum path change, math-gated.
//
// - `lp.simplex.dualize.mode = "on" | "off"`: **the dualizer** — solve the LP dual of the presolved model and map
//   the solution back; the basis is one row per primal column, the mechanism GLOP's dualizer uses.
//   Default `off` (a rung-1 static variant, measured per cell); `stats.dualized` echoes the arm.
//
// - `lp.simplex.dualize.loop = "dual" | "primal"`: with `lp.simplex.dualize.mode = "on"` (or the route), **which loop solves the
//   dual form**. `dual` (default): the dual simplex from the form's slack basis, which needs a
//   dual phase 1 — on a form with nothing to flip the bound-flip method is abandoned after tens
//   of thousands of pivots (support10). `primal`: the small-basis child's maintained primal loop
//   from the `z` basis (one `z` column per dual row, primal feasible by construction — the
//   shipped root's slack-basis start seen from the other side), so no phase 1 runs; a `z` basis
//   the form cannot seat falls back to `dual`. Default `dual` — a rung-0 read of the dualizer's
//   root, measured on istanbul-no-cutoff and support10 (the 2026-09-19 dual-form-root experiment).
//
// - `lp.simplex.presolve.implied.lone_infinite = "on" | "off"`: with the implied column-bound layer on, record a
//   member's implied bound even when that member is its row's one unbounded contributor on
//   that side (HiGHS's single-infinite-contributor rule), in the layer only — never
//   materialized. `on` since ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's; Tempo 0.9151); `off` is the
//   pre-flip carry. Why: a `[0, ∞)` column whose lower bound is implied by its own row was never
//   admitted as implied free, because the carry's residual reads `−∞` the moment any member —
//   itself included — is unbounded; on gen1 that is every row's sole negative doubleton, the 251
//   substitutions that take it from 2.4 s to 0.14 s. The same ADR set the aggregator's fill
//   discipline to the field's: net cap 10, no per-row cap (`lp.simplex.presolve.aggregator.fill_cap = 5
//   lp.simplex.presolve.aggregator.row_fill = 20` is the pre-flip pair).
//
// - `lp.simplex.method.dual.perturbation.before_phase1`: race arm — apply the cost perturbation before the synthetic
//   phase-1 subproblem (the published timing) and carry it through the handoff; the carry
//   perturbs at the handoff. Off by default; `lp.simplex.method.dual.perturbation.before_phase1 = false` is the carry.
//
// - `lp.simplex.method.dual.perturbation.warm_entry`: race arm — perturb a WARM re-solve at entry unconditionally.
//   The carry gates the entry-time perturbation on the child's distance from optimality, so a
//   near-optimal child declines it and pays neither the strip nor the primal cleanup; a wrong
//   decline is repaired at the first recompute that exposes the drift. Off by default;
//   `lp.simplex.method.dual.perturbation.warm_entry = false` is the carry.
//
// - `lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort = false`: the carry's BFRT walk on every first-group absorption stop.
//   The default (ADR 0100 (the first group's stop is decided before the heap is built)) is the walk-skip pre-check also deciding the first group's absorption
//   stop from the unsorted breakpoints (the group all boxed, its `Σ|α|·width` covering the step
//   by a `1e-8` margin) and skipping the heapify and the walk as the non-boxed skip does.
//   Byte-identical picks; `stats.bfrt_g1_absorb_skips` counts the calls it decided.
//   `lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort` is the explicit on.
//
// - `lp.simplex.method.dual.ratio_test.crossing_cap`: RACE ARM (default off) — on a WIDE tie in the BFRT collect (sixteen
//   or more breakpoints inside the tie band at the smallest ratio, the tied-candidate storm's
//   kind), a candidate the ratio test passes may cross its sign by at most what remains of the
//   feasibility tolerance after what it has already crossed, instead of a full tolerance per
//   pivot; a narrower tie keeps the carry's rule. The unconditional form won Tempo 0.83 and was
//   refused on gen4's optimum (2026-09-02); this is its second form. Observables:
//   `stats.crossing_cap_wide_ties` (collects that ran the budgeted pass) and
//   `stats.crossing_cap_clamps` (candidates budgeted below a full tolerance).
//
// - `lp.simplex.method.dual.ratio_test.absorb.gate = "always" | "storm"`: RACE ARM (default `always`) — when the absorption below
//   is live. `storm` leaves boxed crossings to the recompute until one recompute flips more of
//   them than the pivots since the previous recompute (the storm signature: neos-957323's tied
//   nodes flip ~1,000 a call, support10 flips 13), then absorbs for the rest of the solve;
//   `stats.absorb_armed_at` says the pivot it armed at, or `never`. Why: on support10 the
//   always-on absorption shifts the same boxed columns 700k times over 54k pivots and the
//   accumulated shifts cost 57% more pivots, where the recompute would have flipped 2,691.
//
// - `lp.simplex.method.dual.ratio_test.absorb.once`: RACE ARM (default off) — absorb each boxed column at most once per
//   recompute interval; a second crossing of the same column since the last from-scratch
//   recompute is left standing for the recompute to flip (the column wants its other bound).
//   Why: the absorption's named loss is re-absorption — support10 shifts the same columns 700k
//   times over 54k pivots and pays 57% more pivots for the accumulated shifts. Constant-free;
//   `stats.absorb_once_deferred` counts the crossings left to the recompute.
//
// - `lp.simplex.method.dual.ratio_test.absorb.bounded`: RACE ARM (default off) — absorb a boxed column only while its
//   accumulated absorbed shift stays within `optimality_tol`; past it the column is genuinely
//   infeasible at the true costs and its crossing is left to the recompute's flip. The bound is
//   the tolerance the crossings are already judged by — no new constant.
//   `stats.absorb_bounded_deferred` counts the crossings left to the recompute.
//
// - `lp.simplex.method.dual.ratio_test.absorb.collect_sparse = false`: the carry's absorption walks — the whole touched support
//   on every sparse-α pass, the whole support again on a zero dual step. The default (ADR 0101 (the absorption walks only what can have crossed))
//   has the sparse update collect the absorption's candidates as it writes them, and on a zero
//   dual step walks a standing-candidate list (the recompute's candidates, the flipped columns,
//   the leaving variables) against the row. Byte-identical; `stats.absorb_sparse_candidate_walks`
//   and `stats.absorb_standing_walks` count the passes it served. `lp.simplex.method.dual.ratio_test.absorb.collect_sparse`
//   is the explicit on.
//
// - `lp.simplex.method.dual.ratio_test.absorb.crossings = false`: the pre-promotion carry — a boxed candidate's sign crossing
//   is left standing until the next recompute flips it. The default since 2026-09-03 (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute))
//   absorbs it at the pass: after each dual update, a boxed nonbasic in the pivot row's support
//   whose reduced cost has crossed its sign by at most the tolerance is cost-shifted back to
//   exactly zero (the recorded shift, stripped at the end with the perturbation), so no
//   crossing accumulates across a tie and the recompute has nothing to flip. Non-boxed
//   crossings stay the recompute's; the entering choice is the carry's. Tempo ABBA 0.8571 at the
//   same optimum on every cell (neos-957323's dive 50.9 s → 1.1 s). Observables:
//   `stats.absorbed_crossings` and `stats.dual_recompute_flips`.
//
// - `lp.simplex.method.dual.perturbation.multiplier = F`: PROBE — scale the dual cost perturbation's magnitude (HiGHS's
//   `5e-7` base times `F`; `1.0` is the carry). Firing observable `stats.perturb_nonbasic_applied`
//   (nonbasic costs moved; `0` = the near-optimal gate declined every application).
//
// - `lp.simplex.solves.ftran_col_routing`: route the entering-column FTRAN through the hyper-sparse machinery on
//   the entering-column class's own result-density estimate (the same per-class density
//   estimate HiGHS keeps) instead
//   of the always-dense sweep; **the carry default since ADR 0019 (the class-routed entering-column FTRAN is the default)** (promoted on the post-
//   re-race, Sprint ship-gate 0.9955/0.9945). NOT bit-identical (the reachability solve reorders
//   the triangular arithmetic → same-optimum path change), so math-gated.
//   `lp.simplex.solves.ftran_col_routing = false` reaches the pre-flip always-dense A-arm (A-arm discipline).
//
// - `lp.simplex.solves.drift_check`: the dual spine's per-pivot drift signal is the same scalar alpha
//   cross-check HiGHS runs (— compare the pivot element row-wise vs column-wise,
//   `||α_col|−|α_row|| > 1e-7·min`) instead of the pre-flip O(nnz B) FTRAN-residual sweep;
//   **the carry default since ADR 0020 (the alpha cross-check is the dual spine's drift signal)** (Sprint ship-gate B/A 0.9609, all ten cells < 1). NOT
//   bit-identical on instances where either signal fires (refactorize timing moves →
//   same-optimum path change), so math-gated. `lp.simplex.solves.drift_check = false` reaches the residual-sweep
//   A-arm (A-arm discipline). Dual-only; the primal loops keep the residual sweep either way.
//
// - `lp.simplex.factorization.markowitz_limit = N | "exact"`: cap the bucketed Markowitz pivot-candidate scan to `N` entries;
//   `exact` pins the exhaustive-equivalent order. **The default is the cap at
//   `DEFAULT_SEARCH_LIMIT = 8`** (the same cap HiGHS applies to its own candidate count; promoted 2026-08-20 — Cruise 0.9401
//   same-binary ABBA, the exact search is fill-adverse on dense bumps: maros-r7 fill 219,810
//   exact vs 139,581 capped, wall 1.49×) — `SparseLu::new` sets `search_limit: Some(8)`, so
//   no-flag and `lp.simplex.factorization.markowitz_limit = 8` are the same run and `lp.simplex.factorization.markowitz_limit = "exact"` reaches the
//   pre-promotion oracle arm. (History: pinned that cap-8 was NOT the default after the
//   help text claimed it aspirationally; the 2026-06-15 refusal was re-raced and superseded
//   on the flat_csc carry, where 25fv47's old 3.6× fill explosion no longer reproduces.) The cap **does** reach the shipped
//   `bump` kernel: `BumpInvert::invert` forwards it to `markowitz_eliminate_flat` →
//   `choose_pivot_flat`, and tightening it measurably moves the pivot sequence, `lu_fill_*` and the
//   iteration count. Its **wall** effect is small, which is not the same as inert — the
//   arithmetic-free triangular peel takes 95%+ of the elimination steps and performs no pivot search
//   at all, so the cap only reaches the few percent of steps that reach the bump. Pinned by
//   `factorize_documented_defaults_pin`.
//
// - `lp.simplex.factorization.use = "bump" | "markowitz" | "flat_csc"`: which from-scratch INVERT kernel factorizes the
//   basis (ADR 0002 (Pluggable strategies)'s pluggable seam). **The shipped default is `bump`** — the peel+bump
//   kernel, promoted by ADR 0016 (The default INVERT backend is the peel+bump kernel) after winning the Sprint ship-gate. `markowitz` (the pre-
//   bucketed-Markowitz lineage) and `flat_csc` (byte-identical to `markowitz`) are
//   **superseded lineages retained as measurement seams**, and they are slow: on a large forge
//   instance the same binary reads 0.72 s with no flag against 5.43 s (`markowitz`) and 4.51 s
//   (`flat_csc`) — **6–8× slower**. So passing this flag "to select the default" silently selects a
//   much slower kernel, and **neither superseded lineage is a valid A-arm for a carry comparison**:
//   the A arm of a carry ABBA is the no-flag path. To check which kernel ran, read
//   `SparseLu::invert_backend_name` — **`stats.composition` does NOT name the INVERT kernel** (it
//   reports the basis *type* plus the pricer / ratio-test / phase-1 tuple, so it reads identically
//   under all three backends). Pinned by `factorize_documented_defaults_pin`.
//
// - `lp.simplex.factorization.rebuild.work_clock = RHO|off`: **the eta-walk work clock** — every hyper-sparse
//   solve leg ticks the nodes its reach visited (a dense leg ticks `m`) and the basis is rebuilt
//   once the ticks since the last rebuild exceed `RHO` times the fresh factor's nonzeros: both sides
//   of the refactorize trade in deterministic counts, one constant fitted on the forge. Default
//   `off`; while armed the eta-count cap is the memory guard (4000) unless set explicitly.
//   `stats.work_clock_refactorizes` counts the rebuilds it ordered.
//
// - `lp.simplex.dive.handle = false`: with `--dive`, replay through the stateless `reoptimize` entry instead
//   of the **persistent warm-start handle** (`LpReopt`, the default since 2026-09-02 — Tempo
//   0.906, node leg 0.792 at the same optimum on every cell). The handle keeps one solver alive
//   across the chain: every child is re-solved on its parent's LU and edge weights with no
//   `[A|−I]` rebuild and no cold factorize. `dive.reopt_handle=1|0` says which ran, and a child
//   on the handle reports `refactorizes=0` unless the solve's own refactorize triggers fire.
//   The stateless replay is the A/A control, kept for exactly that.
//
// - `lp.simplex.dive.pivot_budget = F`: how much of the root's pivot count that budget is (default
//   the forge-fitted constant). `1.0` is one whole root — what ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge) shipped `on` with;
//   `0.0` aborts the first Devex child on entry, so the dive prices steepest-edge from its
//   second node. Read only when `lp.simplex.dive.pivot_budget = "on"`.
//
// - `lp.simplex.dive.tau_guard = "on" | "off"`: with `--dive` on the handle, a child priced on its parent's
//   inherited steepest-edge weights (`lp.simplex.dive.edge_weight = "inherit"`) watches what its `τ = B⁻¹ρ`
//   solve costs — the abandonment switch's own affordability criterion — and once that has held
//   on more than 5 % of the pivots evaluated after the sensor's settle, the child is aborted and
//   re-entered on the same node from the parent's basis on a fresh Devex framework; the handle
//   prices every later child on Devex. `dive.node.K.tau_abort=<pivots discarded>` on the child it
//   fired on; `dive.tau_aborts` sums them. **Off by default** — a race arm: measured per node on
//   twenty-two dives, no density criterion separates the one dive it exists for from the dives
//   inherited steepest-edge wins by 2–5× at the same τ densities. Inert on a Devex child.
//
// - `lp.simplex.dive.edge_weight = "inherit" | "devex" | "auto"`: the pricer a warm child re-solved on the handle
//   runs (default `inherit`, ADR 0093: a warm child inherits its parent's steepest-edge weights
//   — carried on the handle's own basis, re-established exactly by one recompute on a restored
//   entry, the field's rule). `devex` is the off-switch: ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s fresh Devex framework on
//   every child, which ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge)'s pivot budget rides. `auto` (a refused race arm, kept for the read)
//   picks Devex only when the parent's τ-density sensor read steepest-edge's `τ = B⁻¹ρ` solve
//   dense (at or above 0.10 with at least 2,000 rows, the abandonment switch's own bar). A child
//   is a new solve entered from pivot 0, so this is not the mid-solve switch a reference
//   framework cannot take. `dive.node.K.pricer` says what each child ran.
//
// - `lp.simplex.dive.dual_form.perturb = "on" | "off"`: with `lp.simplex.dive.dual_form.mode = "on"`, whether the small-basis child
//   perturbs its dual form's right-hand sides at entry by the carry's cost-perturbation formula —
//   the mirror of the shipped child's warm-entry cost perturbation, which is what keeps its
//   degenerate pivots at 5–28% where the unperturbed dual-form child read 76–99%. Default `on`;
//   `off` is the read of what it is worth. Inert without `lp.simplex.dive.dual_form.mode = "on"`. Each node prints
//   `dive.node.N.rhs_perturbed`.
//
// - `lp.simplex.dive.dual_form.steepest_edge = "on" | "off"`: with `lp.simplex.dive.dual_form.mode = "on"`, whether the small-basis
//   child prices on **the mirror of the shipped child's dual steepest edge** — the
//   Forrest–Goldfarb recurrence on the dual form, the norm restricted to the basic positions the
//   `y` columns hold (which is the primal's dual steepest-edge weight of the row the column's
//   counterpart is basic in), seeded from the root's dual steepest-edge weights — or on the Devex
//   frame. Default `off`: the full-norm frame was refused at rung 0 on the three tall dives
//   (fewer pivots on one, 30–60% more on two, a costlier pivot on all); the restricted frame
//   halves sorrell3 and loses istanbul-no-cutoff and rahue on wall, a race arm. Inert without
//   `lp.simplex.dive.dual_form.mode = "on"`.
//
// - `lp.simplex.method.primal.price_maintained = "on" | "off"`: the primal driver prices from **maintained reduced
//   costs** and an infeasibility list instead of recomputing every reduced cost (and BTRANning
//   twice) per pivot. Default `off` on the carry; the small-basis child arms it for its own
//   solves. Exposed so the cold primal driver can be read with it (`lp.simplex.method.use = "primal"`).
//
// - `--fingerprint`: after the solve, append the full **behavior fingerprint** — the objective
//   pinned to the bit plus FNV-1a hashes of the vertex and basis — as a `fp.*=value` block on
//   **stdout** (independent of `--stats`), so the cross-binary campaign gate
//   (the benchmark harness's campaign gate) can compare a carry binary against a lever binary
//   field-for-field. Keys: `fp.status`, `fp.obj_bits`, `fp.x_fnv`, `fp.bv_fnv`, `fp.x_len`,
//   `fp.bv_len`. Intended for `lp.simplex.presolve.mode = "off"` (the ABBA engine config): under presolve the
//   reported `x` is post-solved while `basic_vars` is the reduced basis, so the pair is only
//   coherent with presolve off.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use crate::lp::adaptive::instance::{CompoundRoute, DUALIZE_DEFAULT, DualizeRoute};
use crate::lp::presolve::{
    DefaultPresolve, ImpliedLayer, PresolveStats, PresolveStatus, Presolver,
};
use crate::lp::simplex::{PRESOLVE_AUTO_ROWS_THRESHOLD, PresolveMode};
use crate::lp::solution::{NodeShapeRoute, Solution, Status};
use crate::lp::{
    Dantzig, Devex, GeometricMean, Scaler, SparseLu, fnv1a_f64s, fnv1a_usizes, simplex,
};
use crate::model::Model;

use super::display::Reporter;
use super::flags::Settings;
use super::plugins::{BUILTIN_BACKEND, Selection};
use crate::lp::simplex::SolveInfo;
use crate::plugin::Registry;

/// Everything the `--presolve-*` family parsed, in one place, so the flag→presolver mapping is a
/// single testable unit. `Default` IS the no-flag CLI invocation — the pin test asserts it builds
/// exactly [`DefaultPresolve::shipped()`], which is what catches the next default-flip drift
/// (: a plain on-switch chained unconditionally re-applied its local `false` and un-shipped
/// the flipped `parallel_rows` default on every no-flag run; the library-side pin cannot see that).
#[derive(Clone, Debug, Default)]
pub(crate) struct PresolveFlags {
    pub(crate) strict: bool,
    /// `lp.simplex.presolve.aggregator.fill_cap`; `None` keeps the base presolve's cap.
    pub(crate) fill_cap: Option<isize>,
    /// `lp.simplex.presolve.aggregator.row_fill`; `None` keeps the base presolve's per-row cap.
    pub(crate) row_fill: Option<usize>,
    /// `lp.simplex.presolve.aggregator.enabled`; `None` keeps the base presolve's choice.
    pub(crate) aggregator: Option<bool>,
    pub(crate) multi_sub: bool,
    /// `lp.simplex.presolve.aggregator.keep_share`: `Some(None)` is no gate; `None` keeps the base's.
    pub(crate) agg_gate: Option<Option<f64>>,
    /// `lp.simplex.presolve.doubleton_fill_cap`; `None` keeps the shipped rule, under which
    /// doubletons are exempt from the cap.
    pub(crate) doubleton_fill_cap: Option<bool>,
    /// `lp.simplex.presolve.implied.free`: per-side implied-free admission (`Some(true)`) or the
    /// two-sided rule (`Some(false)`); `None` keeps the shipped rule.
    pub(crate) implied_free_per_side: Option<bool>,
    /// `lp.simplex.presolve.implied.width_bar`: `Some(None)` is no bar; `None` keeps the base's.
    pub(crate) implied_width_bar: Option<Option<f64>>,
    pub(crate) drain: Option<bool>,
    pub(crate) revert_sub: Option<bool>,
    pub(crate) parallel_rows: Option<bool>,
    pub(crate) dup_cols: Option<bool>,
    pub(crate) absorb_slack: Option<bool>,
    /// `lp.simplex.presolve.propagation`: `Some(true)` is `fixpoint`, `Some(false)` is `once`.
    pub(crate) propagation_fixpoint: Option<bool>,
    /// The dominated-column rule (`lp.simplex.presolve.dominated_cols = "on" | "off"`). Chained
    /// only when passed.
    // The dominated-column rule (`lp.simplex.presolve.dominated_cols = "on" | "off"`; `off` is the pre-flip
    // carry). Chained only when passed.
    pub(crate) dominated_cols: Option<bool>,
    /// The implied-free singleton rule (`lp.simplex.presolve.free_singleton = "on" | "off"`). Chained only when
    /// passed.
    pub(crate) free_singleton: Option<bool>,
    pub(crate) implied_layer: Option<ImpliedLayer>,
    /// Lone-infinite implied bounds in the layer (`lp.simplex.presolve.implied.lone_infinite`).
    pub(crate) implied_lone_infinite: Option<bool>,
    pub(crate) dual_pin: Option<bool>,
    pub(crate) dual_pin_all_passes: Option<bool>,
}

impl PresolveFlags {
    /// Map the parsed flags onto a presolver. The module-doc contract ("every flag defaults to the
    /// shipped default") holds only if a field is applied **when its flag was passed** — an
    /// unconditional setter call re-applies the CLI's local default over whatever the library
    /// ships, so every override below chains on `Some`/`true`.
    // Map the parsed flags onto a presolver. The module-doc contract ("every flag defaults to the
    // shipped carry") holds only if a field is applied **when its flag was passed** — an
    // unconditional setter call re-applies the CLI's local default over whatever the library
    // ships, so every override below chains on `Some`/`true`.
    fn build(&self) -> DefaultPresolve {
        // / ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)): the base is the shipped aggressive config (`DefaultPresolve::shipped()` —
        // fill 5/20 + multi-sub + gate 0.20 + parallel-rows + dup-cols, identical to
        // `solve_with_presolve`'s library default). `lp.simplex.presolve.mode = "strict"` forces the pre-
        // doubleton-only carry as the base instead.
        //
        // the aggregator family AMENDS that base like every other flag here. It used to
        // rebuild from `with_aggregator*`, which are presets predating `shipped()` and switch
        // `parallel_rows` / `dup_cols` / `multi_substitution` OFF — so `lp.simplex.presolve.aggregator.fill_cap = 10`
        // silently measured a weaker presolve than the carry, and `CMS750_4`'s post-presolve rows
        // went UP (14875 -> 16377, exactly HiGHS's parallel-rows-off count). A rows-only rule
        // cannot raise a row count; that impossibility is what exposed it.
        let presolver = if self.strict {
            DefaultPresolve::default()
        } else {
            DefaultPresolve::shipped()
        };
        // Each override chains only when its flag was passed — the discipline the rest of
        // this function already follows.
        // The caps and the switch are three settings: a cap given alone keeps the base's other
        // cap, and setting a cap never turns the aggregator on or off by itself.
        let base_aggregates = presolver.aggregates();
        let presolver = if self.fill_cap.is_some() || self.row_fill.is_some() {
            let (cap, row_fill) = presolver.fill_caps();
            presolver
                .aggregator_fill(
                    self.fill_cap.unwrap_or(cap),
                    self.row_fill.unwrap_or(row_fill),
                )
                .aggregator(base_aggregates)
        } else {
            presolver
        };
        let presolver = match self.aggregator {
            Some(on) => presolver.aggregator(on),
            None => presolver,
        };
        let presolver = if self.multi_sub {
            presolver.multi_substitution(true)
        } else {
            presolver
        };
        let presolver = if let Some(gate) = self.agg_gate {
            presolver.aggregator_row_gate(gate)
        } else {
            presolver
        };
        // / ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default): chained only when a switch was passed — the shipped default (ON since
        // ADR 0047) is left alone otherwise. `lp.simplex.presolve.doubleton_fill_cap = true` is the pre-flip carry.
        let presolver = match self.doubleton_fill_cap {
            Some(capped) => presolver.doubleton_uncapped(!capped),
            None => presolver,
        };
        // per-side implied-free admission: chained only when a switch was passed — the shipped
        // default (ON) is left alone otherwise. `lp.simplex.presolve.implied.free = "two_sided"` is the
        // pre-flip carry.
        let presolver = match self.implied_free_per_side {
            Some(per_side) => presolver.implied_free_per_side(per_side),
            None => presolver,
        };
        // ditto — a CLI `None` means "flag unset", never "explicitly no bar".
        let presolver = match self.implied_width_bar {
            Some(bar) => presolver.implied_width_bar(bar),
            None => presolver,
        };
        // the drain-scan override chains AFTER construction; no flag = the compiled default.
        let presolver = match self.drain {
            Some(on) => presolver.drain_cursor(on),
            None => presolver,
        };
        // the revert-sub override chains AFTER construction; no flag = the compiled default.
        let presolver = match self.revert_sub {
            Some(on) => presolver.revert_multi_sub(on),
            None => presolver,
        };
        // /: ditto for the parallel-row merge.
        let presolver = match self.parallel_rows {
            Some(on) => presolver.parallel_rows(on),
            None => presolver,
        };
        // Duplicate-column merge: same chain-on-Some contract (— a CLI-layer default must
        // never clobber a future library flip).
        let presolver = match self.dup_cols {
            Some(on) => presolver.dup_cols(on),
            None => presolver,
        };
        // zero-cost singleton-column absorption: same chain-on-Some contract.
        let presolver = match self.absorb_slack {
            Some(on) => presolver.absorb_slack_cols(on),
            None => presolver,
        };
        // bound propagation to a fixpoint: same chain-on-Some contract.
        let presolver = match self.propagation_fixpoint {
            Some(on) => presolver.propagation_fixpoint(on),
            None => presolver,
        };
        // the dominated-column rule: same chain-on-Some contract.
        let presolver = match self.dominated_cols {
            Some(on) => presolver.dominated_cols(on),
            None => presolver,
        };
        let presolver = match self.free_singleton {
            Some(on) => presolver.free_singleton(on),
            None => presolver,
        };
        // implied column-bound layer: same chain-on-Some contract.
        let presolver = match self.implied_layer {
            Some(mode) => presolver.implied_layer(mode),
            None => presolver,
        };
        let presolver = match self.implied_lone_infinite {
            Some(on) => presolver.implied_lone_infinite(on),
            None => presolver,
        };
        // the dual pin: same chain-on-Some contract.
        let presolver = match self.dual_pin {
            Some(on) => presolver.dual_pin(on),
            None => presolver,
        };
        // all-passes: re-enables the fixpoint form the first-pass restriction retires, and
        // re-arms the pre-registered threshold criterion with it.
        match self.dual_pin_all_passes {
            Some(on) => presolver.dual_pin_all_passes(on),
            None => presolver,
        }
    }
}

/// Run `einheit lp` on `path` under the parsed `settings`.
///
/// `preloaded` carries the model auto-detection already parsed, so the auto path reads the instance
/// exactly once.
pub(crate) fn run(
    settings: Settings,
    path: &str,
    preloaded: Option<(Model, Duration)>,
    registry: &Registry,
    selection: Selection,
) -> ExitCode {
    let Settings {
        mps_format,
        opts,
        pricer,
        presolve,
        presolve_flags,
        presolve_dump,
        dualize,
        ipm,
        ipm_opts,
        slipstream,
        markowitz_limit,
        eta_budget,
        hyper_ftran,
        hyper_btran,
        adj_guard_num,
        adj_guard_den,
        u_row_growth,
        ft_spike_reuse,
        ft_spike_reuse_sparse,
        ft_spike_sparse_clear,
        ft_spike_scan_sparse,
        adj_warm_on_cold,
        abover_touched_only,
        factorize_backend,
        refactor_clock,
        btran_cost_model,
        recip_pivots,
        hyper_cancel,
        hyper_triangle,
        solve_mark_walk,
        solve_reach_in_place,
        solve_key_order,
        invert_single_pass,
        invert_persist,
        dense_solve_lean,
        invert_col_repair,
        dse_recompute_batched,
        dse_batch_tile,
        dive: dive_path,
        reopt_handle,
        stats,
        fingerprint,
        solution,
        solution_file,
        solution_format,
        display,
        color,
        ..
    } = settings;
    let scale = opts.scale;
    let method_by_shape = opts.method_by_shape;
    // The interior-point method solves the model as presolve hands it over; the dual form is a
    // simplex route, so neither the pin nor the instance-adaptive route applies to it.
    let dualize = dualize && !ipm;
    let adaptive_dualize = if ipm {
        Some(false)
    } else {
        opts.adaptive_dualize
    };

    // setup attribution (feature `iter-profile`): the parse's own wall, printed once —
    // beside the construct/first-factorize timers in einheit-lp. Compiles out of default release.
    let reporter = Reporter::new(display, color);
    let read_start = Instant::now();
    let (lp, read_time) = match preloaded {
        Some(loaded) => loaded,
        None => match super::load_with(path, mps_format) {
            Ok(model) => (model, read_start.elapsed()),
            Err(e) => {
                eprintln!("einheit lp: {e}");
                return ExitCode::FAILURE;
            }
        },
    };
    #[cfg(feature = "iter-profile")]
    eprintln!("setup-profile: parse_nanos={}", read_time.as_nanos());

    reporter.loaded(path, &lp, read_time);

    if !selection.is_builtin() {
        let out = Outputs {
            solution,
            solution_file: solution_file.as_deref(),
            solution_format,
            fingerprint,
            scale,
            duals_from: None,
        };
        return run_backend(&lp, opts, registry, selection, &reporter, out);
    }

    // The solve_fn is the pricer-dispatched inner solver. Both pricers run on the default
    // sparse-LU basis (ADR 0002 (Pluggable strategies)); only the entering rule varies. `opts.driver` (primal/dual)
    // composes with either pricer through the shared `solve_with*` path.
    // inc2: decide the node-shape route on the **RAW** (pre-presolve) model — its network
    // character predicts the crash win even after presolve reshapes the matrix (a post-presolve scan
    // mispredicts: collapses ic97's 2-entry columns, yet its crash still wins). Build the
    // effective opts once (primal + start-crash on the crash route); the crash still RUNS on the
    // reduced model. `node_route` is `None` when the selector is disarmed, so `eff_opts` == `opts`
    // and the path is byte-identical. `shape_metrics` are the raw-model signals for `--stats`.
    // A plugin's dual pricer, when `lp.simplex.method.dual.pricing.use` named one: every solve of
    // this run, the dive's warm re-solves included, runs it.
    // Likewise a plugin's primal pricer and ratio test, for every primal loop of the run.
    let opts = simplex::Options {
        dual_pricer: selection.dual_pricer.clone().or(opts.dual_pricer),
        primal_pricer: selection.primal_pricer.clone().or(opts.primal_pricer),
        primal_ratio_rule: selection.ratio_test.clone().or(opts.primal_ratio_rule),
        ..opts
    };
    let node_route = method_by_shape.then(|| simplex::node_shape_route(&lp));
    // The raw-model signals are a `--stats`-only diagnostic (gated so a normal solve pays no scan).
    let shape_metrics = stats.then(|| simplex::node_shape_metrics(&lp));
    let eff_opts = match node_route {
        Some(NodeShapeRoute::Crash) => simplex::Options {
            driver: simplex::Driver::Primal,
            start_crash: true,
            ..opts.clone()
        },
        _ => opts.clone(),
    };
    // The live status line, an observer set only for a pretty solve on a terminal: every other run
    // has no callbacks. A solve that may run on the LP dual reports the dual form's objective, not the
    // model's, so the line leaves the objective out there.
    let may_dualize = dualize || adaptive_dualize.unwrap_or(DUALIZE_DEFAULT);
    let mut callbacks = reporter.callbacks(!may_dualize);
    callbacks.extend(selection.callbacks);
    let eff_opts = simplex::Options {
        callbacks,
        ..eff_opts
    };

    // The pricer-dispatched inner solve for one (already presolved, maybe scaled) model. Sizes its
    // own basis from the model it is handed (presolve choke-point contract).
    let inner_solve = |model: &Model| -> Solution {
        if ipm {
            return crate::lp::ipm::solve_model(model, &eff_opts, &ipm_opts);
        }
        // the basis honors lp.simplex.factorization.markowitz_limit (exact bucketed default, cap opt-in; ADR 0002 (Pluggable strategies)).
        let basis = match markowitz_limit {
            Some(Some(n)) => SparseLu::with_search_limit(model.num_rows(), n),
            Some(None) => SparseLu::with_exact_search(model.num_rows()),
            None => SparseLu::new(model.num_rows()),
        };
        // the eta-budget override chains AFTER construction so the no-flag path is untouched.
        let basis = match eta_budget {
            Some(k) => basis.eta_budget(k),
            None if eff_opts.rebuild_on_drift || eff_opts.rebuild_work_clock.is_some() => {
                basis.eta_budget(simplex::ETA_CHAIN_GUARD)
            }
            None => basis,
        };
        let basis = match hyper_ftran {
            Some(d) => basis.hyper_ftran(d),
            None => basis,
        };
        let basis = match hyper_btran {
            Some(d) => basis.hyper_btran(d),
            None => basis,
        };
        let basis = match (adj_guard_num, adj_guard_den) {
            (None, None) => basis,
            (n, d) => {
                let (num, den) = SparseLu::shipped().adj_guard;
                basis.adj_guard_ratio(n.unwrap_or(num), d.unwrap_or(den))
            }
        };
        let basis = match u_row_growth {
            Some(g) => basis.u_row_growth(g),
            None => basis,
        };
        let basis = match ft_spike_reuse {
            Some(on) => basis.ft_spike_reuse(on),
            None => basis,
        };
        let basis = basis.ft_spike_reuse_sparse(ft_spike_reuse_sparse);
        // the support-only spike clear. Raced as a PAIR with the stash above — the
        // refused-alone verdict named this clear as the missing half.
        let basis = basis.ft_spike_sparse_clear(ft_spike_sparse_clear);
        // the update's two remaining O(m) spike gathers ride the same support.
        let basis = basis.ft_spike_scan_sparse(ft_spike_scan_sparse);
        // keep the column adjacency warm so the cheap above-window path is taken.
        let basis = basis.adj_warm_on_cold(adj_warm_on_cold);
        let basis = basis.abover_touched_only(abover_touched_only);
        // explicit INVERT backend (validated at parse; expect can't fire).
        let basis = match factorize_backend.as_deref() {
            Some(name) => basis
                .invert_backend(name)
                .expect("backend validated at flag parse"),
            None => basis,
        };
        // the synthetic-clock override chains AFTER construction; no flag = the compiled
        // clocked default (α=2, ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)), `off` = the disarmed pre-carry.
        let basis = match refactor_clock {
            Some(Some(alpha)) => basis.refactor_clock(alpha),
            Some(None) => basis.refactor_clock_off(),
            None => basis,
        };
        // opt into the per-call BTRAN routing cost model (default off → shipped path is the
        // fixed `K_HYPER_BTRAN` threshold, byte-for-byte unchanged).
        basis.set_btran_cost_model(btran_cost_model);
        basis.set_recip_pivots(recip_pivots);
        // the hyper-sparse cancel: chained only when the flag was passed (no flag = the
        // compiled default).
        if let Some(fraction) = hyper_cancel {
            basis.set_hyper_cancel(fraction);
        }
        if let Some(fraction) = hyper_triangle {
            basis.set_hyper_triangle(fraction);
        }
        if let Some(on) = solve_mark_walk {
            basis.set_solve_mark_walk(on);
        }
        if let Some(on) = solve_reach_in_place {
            basis.set_solve_reach_in_place(on);
        }
        if let Some(on) = solve_key_order {
            basis.set_solve_key_order(on);
        }
        if let Some(on) = invert_single_pass {
            basis.set_invert_single_pass(on);
        }
        if let Some(on) = invert_persist {
            basis.set_invert_persist(on);
        }
        if let Some(on) = dense_solve_lean {
            basis.set_dense_solve_lean(on);
        }
        if let Some(on) = invert_col_repair {
            basis.set_invert_col_repair(on);
        }
        // the blocked B⁻ᵀ row-norms DSE recompute is the shipped default (Sprint-ON flip);
        // `lp.simplex.method.dual.pricing.steepest.recompute = "per_row"` sets `dse_recompute_batched=false` → the per-row BTRAN carry.
        basis.set_dse_recompute_batched(dse_recompute_batched);
        if let Some(lanes) = dse_batch_tile {
            basis.set_dse_batch_tile(lanes);
        }
        // `eff_opts` already carries the inc2 routing decision (computed on the RAW model
        // above — its network character predicts the crash win even after presolve reshapes it).
        match pricer {
            // A plugin's primal pricer: `solve_with_basis` prices with `eff_opts.primal_pricer`.
            _ if eff_opts.primal_pricer.is_some() => {
                simplex::solve_with_basis(model, &eff_opts, basis)
            }
            "dantzig" => simplex::solve_with_pricing(model, &eff_opts, basis, Dantzig),
            _ => simplex::solve_with_pricing(model, &eff_opts, basis, Devex::new()),
        }
    };
    // /: when `lp.simplex.scaling.enabled` is on, scale the (presolved) model with the geometric-mean scaler
    // before the inner solve and unscale the primal on return — composing through the `solve_scaled`
    // choke point so the scaler no-ops (no clone) on an already-balanced model. Off by default → the
    // inner solve runs on the raw model, byte-for-byte the shipped path.
    // An optimum reached unscaled is checked in the row-scaled space and, when it fails there,
    // solved again scaled (`solve_scaled_checked`), as the library entry does.
    let solve_fn = |model: &Model| -> Solution {
        simplex::solve_scaled_checked(model, scale, eff_opts.optimality_tol, inner_solve)
    };

    // Resolve the PresolveMode to a concrete on/off decision for this model. `Auto` gates on rows.
    let presolve_enabled = match presolve {
        PresolveMode::Off => false,
        PresolveMode::On => true,
        PresolveMode::Auto => lp.num_rows() >= PRESOLVE_AUTO_ROWS_THRESHOLD,
    };
    // A dive re-solves NODES of the model as loaded: the parent basis it restores is a statement
    // about the raw columns and rows, so presolve (which rewrites them) cannot be on, and the warm
    // entry is the dual's. Both are refused here, before any solve, rather than silently ignored.
    let dive_nodes = match dive_path.as_deref() {
        None => None,
        Some(path) => {
            if presolve_enabled {
                eprintln!(
                    "einheit lp: --dive requires lp.simplex.presolve.mode = off (a node re-solve owns the model space)"
                );
                return ExitCode::FAILURE;
            }
            if opts.driver != simplex::Driver::Dual {
                eprintln!(
                    "einheit lp: --dive requires lp.simplex.method.use = dual (the warm-start entry is the dual's)"
                );
                return ExitCode::FAILURE;
            }
            let text = match std::fs::read_to_string(path) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("einheit lp: --dive {path}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match parse_dive(&text, lp.num_cols()) {
                Ok(nodes) => Some(nodes),
                Err(e) => {
                    eprintln!("einheit lp: --dive {path}: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    };

    // When --stats is on and presolve is enabled, run presolve explicitly so we can capture the
    // reduction footprint before solving. When stats are not needed (the common case), defer to
    // the `solve_with_presolve` convenience wrapper — same result, no extra allocation.
    eff_opts.callbacks.solve_started(&SolveInfo::new(
        BUILTIN_BACKEND,
        lp.num_rows(),
        lp.num_cols(),
        lp.nnz(),
    ));
    let t0 = Instant::now();
    let presolver = presolve_flags.build();
    // the structure scan below is measurement OUTPUT, so its cost is timed and subtracted
    // from the reported wall. It runs on every arm equally, but adding a constant to all arms
    // compresses their ratios toward 1 and would push real wins into the labeler's don't-care
    // band — the clock a training row is labeled on must measure the solve, not the reporting.
    let mut stats_scan_cost = std::time::Duration::ZERO;
    let mut presolve_time = Duration::ZERO;
    let mut dims: Option<crate::lp::adaptive::instance::ModelDims> = None;
    let (mut sol, presolve_stats, solve_dims) = if presolve_enabled {
        // Presolve on — run the (possibly aggregator) presolver explicitly so the footprint can be
        // captured under --stats and so lp.simplex.presolve.aggregator.enabled can select the longer substitution
        // (solve_with_presolve always uses DefaultPresolve::default, doubletons only).
        let presolve_start = Instant::now();
        let result = presolver.presolve(&lp);
        let presolve_took = presolve_start.elapsed();
        presolve_time = presolve_took;
        // the pretty report's presolve line is output, not solve: its cost is subtracted from the
        // reported wall like the structure scan below (plain mode prints nothing here).
        let shown = Instant::now();
        match result.status {
            PresolveStatus::Infeasible => reporter.presolve_decided(presolve_took),
            PresolveStatus::Reduced => reporter.presolved(&result.model, presolve_took),
        }
        stats_scan_cost += shown.elapsed();
        if let Some(path) = presolve_dump.as_deref() {
            // the reduced model, exactly as the simplex will see it (names carried through).
            if let Err(e) = std::fs::write(path, crate::model::mps::write_mps(&result.model)) {
                eprintln!("einheit lp: --presolve-dump {path}: {e}");
                return ExitCode::FAILURE;
            }
        }
        let ps = stats.then(|| result.stats(&lp));
        // the SOLVE-TIME model's cheap structure, computed by the very function the
        // predictors call, so a training row and an inference call cannot derive it two ways.
        // Only under `--stats` — plain einheit pays nothing for it.
        // The structure scan runs AFTER the solve (below), never before it: touching the CSC
        // arrays first would warm the cache for the solve, and a lever binary that warms its own
        // cache while the carry binary does not is a bias no subtraction can undo.
        let sol = match result.status {
            PresolveStatus::Infeasible => Solution::structurally_infeasible(),
            PresolveStatus::Reduced => {
                // The dualize route decides here, from the reduced model's dimensions — the
                // coordinates its corpus was measured in — unless an explicit `lp.simplex.dualize.mode` pin
                // already decided. Only a routed solve pays the dimension scan before the solve;
                // the carry path touches nothing until after it (below).
                let routed = (!dualize && adaptive_dualize.unwrap_or(DUALIZE_DEFAULT)).then(|| {
                    crate::lp::adaptive::instance::dualize(
                        &crate::lp::adaptive::instance::ModelDims::of(&result.model),
                    )
                });
                let to_dual = dualize || matches!(routed, Some(DualizeRoute::Dual));
                let mut s = if to_dual {
                    simplex::solve_dual_form(&result.model, &opts, solve_fn)
                } else {
                    solve_fn(&result.model)
                };
                s.adaptive_dualize = routed;
                if s.status == Status::Optimal {
                    let x = result.reductions.postsolve(&s.x);
                    let dot: f64 = lp.obj.iter().zip(&x).map(|(&c, &xj)| c * xj).sum();
                    s.objective = dot + lp.obj_offset;
                    s.x = x;
                }
                let scan = std::time::Instant::now();
                dims = stats.then(|| crate::lp::adaptive::instance::ModelDims::of(&result.model));
                stats_scan_cost += scan.elapsed();
                s
            }
        };
        (sol, ps, dims)
    } else {
        // Presolve off — solve the original model directly, so IT is the solve-time model, and
        // the dualize route reads it as such.
        let routed = (!dualize && adaptive_dualize.unwrap_or(DUALIZE_DEFAULT)).then(|| {
            crate::lp::adaptive::instance::dualize(&crate::lp::adaptive::instance::ModelDims::of(
                &lp,
            ))
        });
        let mut sol = if dualize || matches!(routed, Some(DualizeRoute::Dual)) {
            simplex::solve_dual_form(&lp, &opts, solve_fn)
        } else {
            simplex::solve_with_presolve(&lp, false, solve_fn)
        };
        sol.adaptive_dualize = routed;
        let scan = std::time::Instant::now();
        dims = stats.then(|| crate::lp::adaptive::instance::ModelDims::of(&lp));
        stats_scan_cost += scan.elapsed();
        (sol, None, dims)
    };
    // inc2: stamp the routing DECISION (made on the raw model above) onto the result — the CLI
    // solve path does not thread it through `solve_with_pricing`, so record it here. `None` (selector
    // disarmed) leaves the default `Off`.
    if let Some(r) = node_route {
        sol.node_shape_route = r;
    }
    let wall_secs = (t0.elapsed().saturating_sub(stats_scan_cost)).as_secs_f64();

    let status = match sol.status {
        Status::Optimal => "Optimal",
        Status::Infeasible => "Infeasible",
        Status::Unbounded => "Unbounded",
        Status::IterationLimit => "Iteration limit",
    };
    let method = match (eff_opts.driver, sol.dualized) {
        (simplex::Driver::Dual, false) => "dual simplex",
        (simplex::Driver::Primal, false) => "primal simplex",
        (simplex::Driver::Dual, true) => "dual simplex on the LP dual",
        (simplex::Driver::Primal, true) => "primal simplex on the LP dual",
    };
    let method = if ipm {
        ipm_method_label(sol.ipm.as_ref(), ipm_opts.crossover)
    } else {
        method
    };
    let total = Duration::from_secs_f64(wall_secs);
    eff_opts.callbacks.solve_ended(&sol);
    reporter.solved(&sol, method, total.saturating_sub(presolve_time), total);

    if let Err(code) = write_outputs(
        &lp,
        &sol,
        status,
        Outputs {
            solution,
            solution_file: solution_file.as_deref(),
            solution_format,
            fingerprint,
            scale,
            duals_from: Some((&eff_opts, !presolve_enabled)),
        },
    ) {
        return code;
    }

    // --stats: machine-readable counters on stdout, one key=value per line, appended after the
    // standard report.  The benchmark harness only reads proc.stdout (proc.stderr is captured and
    // dropped), so stats must be on stdout to be parseable.  The stats.* prefix and = separator
    // are distinct from the existing `Key: value` lines so harness regexes don't collide.
    // eta_budget_refactorizes is the FT before/after headline — the frequency FT cuts.
    if stats {
        // Which composition produced this answer (Phase 5). A racing solver runs several
        // compositions over time, so a result that does not name the one that produced it is half a
        // measurement — this makes the seven ADR-0002 (Pluggable strategies) strategy choices readable straight off a
        // benchmark log, with no inference from flags. Empty when presolve concluded without a solve.
        // The only non-numeric `stats.*` key: the harness's `stats.<key>=<number>` regex skips it, so
        // it never enters an aggregate. Printed first so it heads the block it describes.
        println!("stats.composition={}", sol.composition);
        // `iters` is the counter `--max-iters` reads: it restarts when an abandoned bound-flip
        // phase 1 is retried. `iters_total` adds the abandoned attempt's pivots.
        println!("stats.iters={}", sol.iters);
        println!("stats.iters_total={}", sol.iters_total());
        // the solve's deterministic work count — what the small-basis route's race prices its
        // rounds by; read beside the wall it stands in for.
        println!("stats.work={}", sol.work);
        // primal start-construction (crash) non-vacuity signal: how many structural columns
        // the crash seated into the starting basis. `0` unless `--set lp.simplex.method.use=primal --set lp.simplex.method.primal.start_crash=true` ran
        // and the construction fired — the guard-only observable the correctness gate + the
        // node-ladder ABBA read to prove the crash engaged (a silent no-op crash would make a
        // same-optimum pass vacuous). Costs nothing in a normal solve (one usize on the Solution).
        println!("stats.crash_seated={}", sol.crash_seated);
        // whether a singular crash basis was abandoned to the all-logical start (the wedge
        // fix). `1` only when a mis-routed crash's basis factorized singular. The safety gate reads it.
        println!("stats.crash_abandoned={}", u8::from(sol.crash_abandoned));
        // whether primal phase 1 ended without a certified ray and the dual driver decided the
        // model from there. `1` only under the primal driver.
        println!(
            "stats.phase1_dual_handoff={}",
            u8::from(sol.phase1_dual_handoff)
        );
        println!(
            "stats.warm_restart_abandoned={}",
            u8::from(sol.warm_restart_abandoned)
        );
        // increment 2: how the node-shape selector routed this solve (Off unless
        // `lp.simplex.method.use = "by_shape"`; else Carry|Crash). The non-vacuity / carry-tax observable — a
        // benchmark or gate reads it to prove the selector routed to crash on a network shape and
        // to carry everywhere else. Non-numeric like stats.composition (the harness's numeric regex
        // skips it), so it never enters an aggregate.
        println!(
            "stats.node_shape_route={}",
            match sol.node_shape_route {
                NodeShapeRoute::Off => "off",
                NodeShapeRoute::Carry => "carry",
                NodeShapeRoute::Crash => "crash",
            }
        );
        // inc2: the two structural signals the detector thresholds, measured on the RAW
        // (pre-presolve) model — what the selector actually reads — for calibrating / auditing it.
        if let Some((net_share, net_maxdeg)) = shape_metrics {
            println!("stats.net_2entry_share={net_share:.4}");
            println!("stats.net_max_row_degree={net_maxdeg}");
        }
        // the routed DSE-recompute decision, present only when the route ran (armed by
        // `lp.simplex.method.dual.pricing.steepest.recompute = "auto"` or its compiled default, and not pinned away by an explicit knob
        // flag). `1` = the batched B⁻ᵀ kernel, `0` = the per-row carry. The non-vacuity observable.
        if let Some(batched) = sol.adaptive_dse_batch {
            println!("stats.adaptive.dse_batch={}", u8::from(batched));
        }
        // the routed α, present only when the route ran. `0` is the disarmed route — not a
        // reachable α, so the encoding is unambiguous and the whole stats block stays parseable as
        // numbers.
        if let Some(route) = sol.adaptive_refactor_clock {
            println!(
                "stats.adaptive.refactor_clock={}",
                route.alpha().unwrap_or(0.0)
            );
        }
        // the routed compound, present only when the route ran. A NAMED route rather than a
        // number (`stats.node_shape_route`'s precedent, not the clock's): the two classes are pricer
        // identities, not a magnitude, and the harness's `stats.<key>=<number>` regex skips it so it
        // never enters an aggregate. A FIRING canary only — `hard` IS the carry pricer, so this key
        // alone cannot say the pricer changed; a gate pairs it with `stats.devex_iters` (nonzero on
        // a `soft` solve, zero on a `hard` one unless the default-off `lp.simplex.method.dual.pricing.steepest.fallback = "devex"` switch ran)
        // to claim non-vacuity.
        if let Some(route) = sol.adaptive_compound {
            println!(
                "stats.adaptive.compound={}",
                match route {
                    CompoundRoute::Hard => "hard",
                    CompoundRoute::Soft => "soft",
                }
            );
        }
        if let Some(route) = sol.adaptive_dualize {
            println!(
                "stats.adaptive.dualize={}",
                match route {
                    crate::lp::adaptive::instance::DualizeRoute::Primal => "primal",
                    crate::lp::adaptive::instance::DualizeRoute::Dual => "dual",
                }
            );
        }
        // the routed FT-chain pair, present only when the route ran — the class id, so the whole
        // stats block stays parseable as numbers; `0` IS the carry, so it is a firing canary only.
        if let Some(route) = sol.adaptive_ft_chain {
            println!("stats.adaptive.ft_chain={}", route.class_id());
        }
        println!("stats.wall_secs={wall_secs:.6}");
        if let Some(r) = &sol.ipm {
            println!("stats.ipm.iters={}", r.iters);
            println!("stats.ipm.correctors={}", r.correctors);
            println!("stats.ipm.converged={}", u8::from(r.converged));
            println!("stats.ipm.handed_off={}", u8::from(r.handed_off));
            println!("stats.ipm.fell_back={}", u8::from(r.fell_back));
            println!("stats.ipm.factor_refused={}", u8::from(r.factor_refused));
            println!(
                "stats.ipm.regularization_escalated={}",
                u8::from(r.regularization_escalated)
            );
            println!("stats.ipm.crossover_iters={}", r.crossover_iters);
            println!("stats.ipm.crossover_winner={}", r.crossover_winner.as_str());
            println!(
                "stats.ipm.crossover_superbasics={}",
                r.crossover_superbasics
            );
            println!("stats.ipm.crossover_pushes={}", r.crossover_pushes);
            println!(
                "stats.ipm.crossover_dual_pushes={}",
                r.crossover_dual_pushes
            );
            println!("stats.ipm.system={}", r.system);
            println!("stats.ipm.normal_rows={}", r.normal_rows);
            println!("stats.ipm.normal_nnz={}", r.normal_nnz);
            println!("stats.ipm.factor_nnz={}", r.factor_nnz);
            println!("stats.ipm.factor_flops={:.3e}", r.factor_flops);
            println!("stats.ipm.dense_columns={}", r.dense_columns);
            println!("stats.ipm.regularized_pivots={}", r.regularized_pivots);
            println!("stats.ipm.analyze_secs={:.6}", r.analyze_secs);
            println!("stats.ipm.iterate_secs={:.6}", r.iterate_secs);
            println!("stats.ipm.crossover_secs={:.6}", r.crossover_secs);
            println!("stats.ipm.primal_infeas={:.3e}", r.primal_infeas);
            println!("stats.ipm.dual_infeas={:.3e}", r.dual_infeas);
            println!("stats.ipm.gap={:.3e}", r.gap);
        }
        println!("stats.refactorizes={}", sol.refactorizes);
        println!("stats.residual_refactorizes={}", sol.residual_refactorizes);
        println!("stats.drift_refactorizes={}", sol.drift_refactorizes);
        println!(
            "stats.work_clock_refactorizes={}",
            sol.work_clock_refactorizes
        );
        println!(
            "stats.amortized_clock_refactorizes={}",
            sol.amortized_clock_refactorizes
        );
        println!(
            "stats.pivot_threshold_escalations={}",
            sol.pivot_threshold_escalations
        ); // LU τ escalations on trouble
        println!(
            "stats.eta_budget_refactorizes={}",
            sol.eta_budget_refactorizes
        );
        // the uncategorized-trigger bucket that completes the choke-point trigger partition
        // (refactorizes == 1 + residual + eta_budget + other; singular_repairs is an overlay).
        println!("stats.other_refactorizes={}", sol.other_refactorizes);
        // rank-completion repairs — an overlay on the trigger partition. Load-bearing for the
        // crash: a rank-deficient crash basis is repaired here (each is an exact dependent-set
        // analysis), so a nonzero count on a `lp.simplex.method.primal.start_crash` run flags a non-triangular construction.
        println!("stats.singular_repairs={}", sol.singular_repairs);
        println!("stats.xb_resyncs={}", sol.xb_resyncs);
        println!("stats.xb_adaptive_skips={}", sol.xb_adaptive_skips);
        // long-chain firing opportunities the adaptive cadence passed over; `0` under the
        // positional carry, so with `xb_resyncs` it says what the lever actually skipped.
        println!("stats.xb_periodic_resyncs={}", sol.xb_periodic_resyncs);
        // periodic opportunities the adaptive periodic cadence passed over; `0` under the carry.
        println!("stats.xb_periodic_skips={}", sol.xb_periodic_skips);
        println!(
            "stats.col_ftran_sparse_routes={}",
            sol.col_ftran_sparse_routes
        );
        // how often the col-class density estimator was fed from a dense-routed solve. The
        // observation scheme's non-vacuity read: the time-strided carry feeds it
        // `dense_routed / 8`, `lp.simplex.solves.density_sampling` feeds it `dense_routed`, on the same scan
        // budget — so the ratio between the two arms is the whole of what the lever changes.
        println!("stats.col_obs_feeds={}", sol.col_obs_feeds);
        // consumption-aware guard rescues (relaxed-guard patches the shipped ×3 guard would
        // have declined). The guard lives in the carry FT scheme's update with the anchored store
        // off, so this is `> 0` only under `--set lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false` (the CLI-delivery
        // canary reads it there) and `0` on a no-flag solve, where the packed scheme runs.
        println!(
            "stats.adj_guard_relaxed_patches={}",
            sol.adj_guard_relaxed_patches
        );
        // append Forrest-Tomlin-update scheme firings (0 under the carry) — the benchmark harness's
        // non-vacuity check that `lp.simplex.factorization.update.scheme = "append"` genuinely routed.
        println!("stats.append_updates={}", sol.append_updates);
        // packed FT-update scheme firings (the shipped default; 0 under `lp.simplex.factorization.update.scheme = "carry"`) —
        // the same non-vacuity check.
        println!("stats.packed_updates={}", sol.packed_updates);
        // anchored-store commits and the shifted-row append's firings: both are carry-scheme
        // mechanisms, so they read `> 0` only under `lp.simplex.factorization.update.scheme = "carry"`.
        println!("stats.anchor_updates={}", sol.anchor_updates);
        println!("stats.shift_elim_updates={}", sol.shift_elim_updates);
        println!("stats.shift_elim_entries={}", sol.shift_elim_entries);
        // set-arm CHUZR scans (0 under the carry) — the non-vacuity check that
        // lp.simplex.method.dual.slipstream.candidate_set genuinely routed.
        println!("stats.chuzr_set_scans={}", sol.chuzr_set_scans);
        println!("stats.chuzr_list_scans={}", sol.chuzr_list_scans);
        println!("stats.chuzr_list_rebuilds={}", sol.chuzr_list_rebuilds);
        println!("stats.chuzr_list_refreshes={}", sol.chuzr_list_refreshes);
        println!(
            "stats.chuzr_list_cutoff_rebuilds={}",
            sol.chuzr_list_cutoff_rebuilds
        );
        // lp.simplex.method.dual.row_choice.sweep = "maintained" genuinely scanned (and how often its hoisted taboo test
        // fell back to the per-row-checked scan).
        println!(
            "stats.chuzr_maintained_scans={}",
            sol.chuzr_maintained_scans
        );
        println!("stats.chuzr_taboo_rescans={}", sol.chuzr_taboo_rescans);
        println!("stats.devex_iters={}", sol.devex_iters);
        println!("stats.devex_resets={}", sol.devex_resets);
        // the slipstream arm says plainly which configuration ran (soul: every run says
        // what it chose) — the race harness reads this as the arm identity check. The member
        // counter below is member 2's non-vacuity observable.
        //
        // Three states, and since ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried) the SHIPPED
        // value is `0`: the arm is not armed, because the route is no longer carried. `1` the
        // members engaged (routed in, `lp.simplex.method.dual.slipstream.mode = "by_size"`, or `lp.simplex.method.dual.slipstream.mode = "always"`); `2` the arm was
        // armed and the route sent this model to the carry because it sits below member 1's
        // break-even — a carry solve that says so, which is what lets a gate tell "routed out"
        // apart from "off" without re-reading the argv.
        //
        // This value says nothing about the sparse x_B fold any more: the fold ships
        // unconditionally and outside the route, so its observable is `stats.xfold_sparse_folds`
        // below and nothing else.
        println!(
            "stats.slipstream={}",
            match (slipstream, sol.slipstream_by_size) {
                (false, _) => 0,
                (true, Some(false)) => 2,
                (true, _) => 1,
            }
        );
        println!("stats.xfold_sparse_folds={}", sol.xfold_sparse_folds);
        // member 3: did the DSE->Devex switch fire, and on which pivot. `dse_abandon_iter`
        // is 0 when it never fired, which is also pivot 0 — `dse_abandoned` is the discriminator.
        println!("stats.dse_abandoned={}", u8::from(sol.dse_abandoned));
        println!("stats.dse_abandon_iter={}", sol.dse_abandon_iter);
        // LU-fill characterization: base nnz(L)+nnz(U) peak + mean over refactorizes
        println!("stats.lu_fill_peak={}", sol.lu_fill_peak);
        println!("stats.lu_fill_first={}", sol.lu_fill_first);
        println!("stats.lu_fill_sum={}", sol.lu_fill_sum);
        println!("stats.dse_rechooses={}", sol.dse_rechooses); // per-pivot storm diagnostic
        println!("stats.dse_recomputes={}", sol.dse_recomputes); // weight-rot guard recomputes
        println!(
            "stats.dse_batched_recomputes={}",
            sol.dse_batched_recomputes
        ); // batched-kernel firing (guard-only)
        println!("stats.dse_refactor_sweeps={}", sol.dse_refactor_sweeps); // sustain sweeps across rebuilds
        println!("stats.dse_exact_writes={}", sol.dse_exact_writes); // exact-on-accept: accepted rows written exact
        println!(
            "stats.price_accumulate_projections={}",
            sol.price_accumulate_projections
        ); // row-wise accumulate PRICE
        println!(
            "stats.perturb_bound_flip_applied={}",
            sol.perturb_bound_flip_applied
        ); // ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve): costs perturbed at the bound-flip handoff
        println!(
            "stats.perturb_before_phase1_applied={}",
            sol.perturb_before_phase1_applied
        ); // costs perturbed at the bound-flip phase-1 entry (the published timing; default-off)
        println!(
            "stats.perturb_warm_entry_applied={}",
            sol.perturb_warm_entry_applied
        ); // warm re-solve entries that perturbed
        println!(
            "stats.perturb_warm_entry_declined={}",
            sol.perturb_warm_entry_declined
        ); // ...and those the near-optimal gate turned down — the ungated arm's whole opportunity
        println!("stats.perturb_basic_applied={}", sol.perturb_basic_applied);
        // the carry scope's own firing observable: nonbasic costs moved, `0` = every application
        // declined by the near-optimal gate.
        println!(
            "stats.perturb_nonbasic_applied={}",
            sol.perturb_nonbasic_applied
        );
        // the crossing cap's firing observable (`lp.simplex.method.dual.ratio_test.crossing_cap`): `0` by construction off.
        println!("stats.crossing_cap_clamps={}", sol.crossing_cap_clamps);
        println!("stats.bfrt_g1_absorb_skips={}", sol.bfrt_g1_absorb_skips); // lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort
        println!(
            "stats.crossing_cap_wide_ties={}",
            sol.crossing_cap_wide_ties
        );
        println!("stats.dualized={}", u8::from(sol.dualized));
        println!("stats.absorbed_crossings={}", sol.absorbed_crossings); // lp.simplex.method.dual.perturbation.scope = "all": basic costs perturbed
        println!(
            "stats.absorb_sparse_candidate_walks={}",
            sol.absorb_sparse_candidate_walks
        ); // lp.simplex.method.dual.ratio_test.absorb.collect_sparse
        println!("stats.absorb_standing_walks={}", sol.absorb_standing_walks); // lp.simplex.method.dual.ratio_test.absorb.collect_sparse
        // the pivot a recompute read the flip storm at (`lp.simplex.method.dual.ratio_test.absorb.gate = "storm"` arms there;
        // under `always` and the off switch it is a diagnostic), or `never`.
        println!(
            "stats.absorb_armed_at={}",
            sol.absorb_armed_at
                .map_or("never".to_string(), |n| n.to_string())
        );
        println!("stats.absorb_once_deferred={}", sol.absorb_once_deferred); // lp.simplex.method.dual.ratio_test.absorb.once
        println!(
            "stats.absorb_bounded_deferred={}",
            sol.absorb_bounded_deferred
        ); // lp.simplex.method.dual.ratio_test.absorb.bounded

        // dual-infeasibility repairs inside the dual loop — the wrong-signed entering
        // shifts and the recompute-time flips / shifts. Zero when the maintained duals never drifted.
        println!(
            "stats.dual_entering_cost_shifts={}",
            sol.dual_entering_cost_shifts
        );
        println!("stats.dual_recompute_flips={}", sol.dual_recompute_flips);
        println!("stats.dual_recompute_shifts={}", sol.dual_recompute_shifts);
        // relative small-pivot rejections in the dual ratio test — the floor's firing
        // observable; zero on a solve whose chosen pivots are all genuine row entries.
        println!(
            "stats.dual_small_pivot_rejects={}",
            sol.dual_small_pivot_rejects
        );
        println!(
            "stats.dual_unresolved_pivot_rejects={}",
            sol.dual_unresolved_pivot_rejects
        );
        println!(
            "stats.dual_small_pivot_relaxed={}",
            sol.dual_small_pivot_relaxed
        );
        println!("stats.hyper_cancels={}", sol.hyper_cancels);
        println!(
            "stats.hyper_triangle_dense_legs={}",
            sol.hyper_triangle_dense_legs
        );
        println!("stats.solve_mark_walk_emits={}", sol.solve_mark_walk_emits);
        println!(
            "stats.invert_single_pass_inverts={}",
            sol.invert_single_pass_inverts
        );
        println!(
            "stats.dense_solve_lean_solves={}",
            sol.dense_solve_lean_solves
        );
        println!(
            "stats.dense_solve_seeded_solves={}",
            sol.dense_solve_seeded_solves
        ); // lp.simplex.solves.dense_lean
        println!(
            "stats.recip_pivots={}",
            if recip_pivots { "on" } else { "off" }
        );
        // dual-side strip rounds on the cost-shift phase-1 path — the flips / re-shifts the
        // strip applied. Zero on the bound-flip carry and under lp.simplex.method.dual.phase1.costshift.strip = false.
        println!("stats.dual_strip_rounds={}", sol.dual_strip_rounds);
        println!("stats.dual_strip_flips={}", sol.dual_strip_flips);
        println!("stats.exact_cleanup_pivots={}", sol.exact_cleanup_pivots);
        println!(
            "stats.dual_choices_dropped_after_repair={}",
            sol.dual_choices_dropped_after_repair
        );
        println!("stats.dual_strip_reshifts={}", sol.dual_strip_reshifts);
        // phase-1 rounds / handoff phase 2s that started on reduced costs predating a strip (the
        // carry), and the strips the lever answered with a recompute (0 unless
        // lp.simplex.method.dual.phase1.costshift.strip_recompute).
        println!(
            "stats.dual_phase1_stale_entries={}",
            sol.dual_phase1_stale_entries
        );
        println!(
            "stats.dual_phase1_strip_recomputes={}",
            sol.dual_phase1_strip_recomputes
        );
        // positive-edge: how many committed pivots the compatibility filter overrode the base DSE
        // leaving choice (0 unless lp.simplex.method.dual.ratio_test.positive_edge with effective psi < 1). The non-vacuity signal.
        println!(
            "stats.positive_edge_overrides={}",
            sol.positive_edge_overrides
        );
        // per-role density (measure-first): the validation-BTRAN storm role's result density.
        // `sparse_routable / count` = fraction whose ρ is sparse enough for the hyper-sparse path,
        // sizing the per-role-estimator lever before any (math-gated) routing change.: these
        // counters are gated behind `#[cfg(feature = "stats")]`, so they only print on a `stats` build.
        #[cfg(feature = "stats")]
        {
            println!(
                "stats.validation_btran_count={}",
                sol.validation_btran_count
            );
            // BFRT prefix probe: total-vs-consumed breakpoints (the removable sort tail).
            println!("stats.bfrt_bp_total={}", sol.bfrt_bp_total);
            println!("stats.bfrt_bp_consumed={}", sol.bfrt_bp_consumed);
            println!("stats.bfrt_calls={}", sol.bfrt_calls);
            println!("stats.bfrt_bp_fixed={}", sol.bfrt_bp_fixed);
            println!("stats.bfrt_bp_fixed_logical={}", sol.bfrt_bp_fixed_logical);
            println!(
                "stats.bfrt_fixed_won_logical={}",
                sol.bfrt_fixed_won_logical
            );
            println!("stats.bfrt_scanned_total={}", sol.bfrt_scanned_total);
            println!("stats.bfrt_scanned_fixed={}", sol.bfrt_scanned_fixed);
            println!("stats.bfrt_fixed_won={}", sol.bfrt_fixed_won);
            // walk-skip probe: BFRT walk stop-cause split.
            println!("stats.bfrt_g1_nonboxed={}", sol.bfrt_g1_nonboxed);
            println!("stats.bfrt_g1_absorb={}", sol.bfrt_g1_absorb);
            println!("stats.bfrt_multi_group={}", sol.bfrt_multi_group);
            println!(
                "stats.validation_btran_support_sum={}",
                sol.validation_btran_support_sum
            );
            println!(
                "stats.validation_btran_sparse_routable={}",
                sol.validation_btran_sparse_routable
            );
            // How many of those the router ACTUALLY sent sparse. `sparse_routable` says how many
            // could have; the difference between the two is the misroute, and it is the only one of
            // the three that sizes a re-routing lever — a 100% routable share buys nothing if the
            // router already sends them sparse.
            println!(
                "stats.validation_btran_routed_sparse={}",
                sol.validation_btran_routed_sparse
            );
            // DSE-affordability sensor: the same affordability-ratio inputs HiGHS measures and the
            // "would HiGHS's own switch to Devex pricing have fired?" counters, evaluated on our solves. The ratio
            // `dse_cost_costly_iters / dse_cost_eval_iters` is the 5% bar; `dse_cost_measure_max`
            // says how far a non-firing cell was from the 1000 limit, which a bare zero cannot.
            println!("stats.dse_cost_tau_density={}", sol.dse_cost_tau_density);
            println!("stats.dse_cost_ep_density={}", sol.dse_cost_ep_density);
            println!("stats.dse_cost_aq_density={}", sol.dse_cost_aq_density);
            println!("stats.dse_cost_ap_density={}", sol.dse_cost_ap_density);
            println!("stats.dse_cost_costly_iters={}", sol.dse_cost_costly_iters);
            println!("stats.dse_cost_eval_iters={}", sol.dse_cost_eval_iters);
            println!("stats.dse_cost_measure_max={}", sol.dse_cost_measure_max);
            // CHUZR scan-share: sweeps run = chuzr_sweep_calls; total row-visits = ·m;
            // re-choose amplification = chuzr_sweep_calls / iters; wall fraction = chuzr_sweep_nanos / wall.
            println!("stats.chuzr_sweep_calls={}", sol.chuzr_sweep_calls);
            println!("stats.chuzr_sweep_nanos={}", sol.chuzr_sweep_nanos);
        }
        println!("stats.dual_cycle_breaks={}", sol.dual_cycle_breaks); // visited-basis taboo fires
        println!(
            "stats.primal_stall_perturbations={}",
            sol.primal_stall_perturbations
        );
        #[cfg(feature = "stats")]
        {
            // What each x_B resync guard actually replaced: the maintained-vs-recomputed drift at
            // the moment it fired. `over_1e7` is the count that could have moved a ratio test.
            println!("stats.xb_lc_drift_max={:e}", sol.xb_lc_drift_max);
            let b = sol.xb_lc_drift_buckets;
            println!(
                "stats.xb_lc_drift_buckets={},{},{},{},{},{}",
                b[0], b[1], b[2], b[3], b[4], b[5]
            );
            println!("stats.xb_pp_drift_max={:e}", sol.xb_pp_drift_max);
            let p = sol.xb_pp_drift_buckets;
            println!(
                "stats.xb_pp_drift_buckets={},{},{},{},{},{}",
                p[0], p[1], p[2], p[3], p[4], p[5]
            );
        }
        #[cfg(feature = "stats")]
        {
            // degeneracy characterization — the two zero-progress pivot classes.
            println!(
                "stats.degenerate_dual_pivots={}",
                sol.degenerate_dual_pivots
            );
            println!(
                "stats.recompute_wrongsign_le1e6={}",
                sol.recompute_wrongsign_buckets[0]
            );
            println!(
                "stats.recompute_wrongsign_le1e5={}",
                sol.recompute_wrongsign_buckets[1]
            );
            println!(
                "stats.recompute_wrongsign_le1e4={}",
                sol.recompute_wrongsign_buckets[2]
            );
            println!(
                "stats.recompute_wrongsign_gt1e4={}",
                sol.recompute_wrongsign_buckets[3]
            );
            println!(
                "stats.recompute_wrongsign_max={:.3e}",
                sol.recompute_wrongsign_max
            );
            println!(
                "stats.first_recompute_flips={}\nstats.first_recompute_iters={}",
                sol.first_recompute_flips, sol.first_recompute_iters
            );
            println!(
                "stats.zero_primal_step_pivots={}",
                sol.zero_primal_step_pivots
            );
        }
        println!("stats.bound_flips={}", sol.bound_flips); // BFRT total bound flips
        println!("stats.bound_flip_steps={}", sol.bound_flip_steps); // BFRT long-step pivots
        // phase-1 handoff observables: whether the BoundFlip→CostShift fallback fired, and the
        // post-handoff iters spent (= the Phase1Strategy abandon window on a degenerate handoff). The
        // Adaptive-vs-Conservative non-vacuity signal — handoff_iters drops (20000 → 5000/ntot) when
        // the lever cuts the wasted bound-flip pass.
        println!(
            "stats.bound_flip_phase1_fell_back={}",
            sol.bound_flip_phase1_fell_back
        );
        println!(
            "stats.bound_flip_handoff_iters={}",
            sol.bound_flip_handoff_iters
        );
        // the post-handoff pivot at which the pace check tripped the abandon cap (0 = never).
        println!("stats.pace_check_trip_iter={}", sol.pace_check_trip_iter);
        println!(
            "stats.phase1_coldstart_flippable={}",
            sol.phase1_coldstart_flippable
        ); // census
        println!(
            "stats.phase1_coldstart_shiftable={}",
            sol.phase1_coldstart_shiftable
        );
        println!(
            "stats.phase1_routed_costshift={}",
            u8::from(sol.phase1_routed_costshift)
        );
        // the longest commitless run of dual pivot attempts. The measurement that sets the
        // stall budget's constant — the bar has to clear the healthy tail, not just the grinders.
        println!(
            "stats.max_stall_since_commit={}",
            sol.max_stall_since_commit
        );
        println!("stats.phase1_stall_abandons={}", sol.phase1_stall_abandons);
        // the abandoned bound-flip attempt's own wall and pivot count, captured before the
        // fallback resets `iters` and re-takes the phase snapshots. Without these, a census
        // differencing `wall_secs` against the phase buckets books the grind as setup — which is
        // exactly how mushroom-best's 1.13 s was once attributed to form build. Both read `0` when
        // phase 1 did not abandon, so pair them with `bound_flip_phase1_fell_back`.
        println!(
            "stats.phase1_abandoned_wall_secs={:.6}",
            sol.phase1_abandoned_wall_secs
        );
        println!(
            "stats.phase1_abandoned_iters={}",
            sol.phase1_abandoned_iters
        );
        // Per-phase breakdown. The counter→loop mapping depends on the driver + dual phase-1
        // mode — read it carefully, it is NOT "primal" under the dual driver (diagnostic trap):
        //   * Primal driver: phase1 = primal phase 1; dual_loop = 0; primal2 = primal phase 2.
        //   * Dual + CostShift phase 1: phase1 = the cost-shift setup; dual_loop = the dual phase-2
        //     loop; primal2 = the short primal phase-2 cleanup after the shift strip.
        //   * Dual + BoundFlip phase 1 (the carry default): phase1 spans the WHOLE
        //     `dual_phase1_bound_flip` (so it overlaps the two below); dual_loop = the SYNTHETIC-bounds
        //     dual phase-2 (the handoff); **primal2 = the TRUE-bounds dual phase-2** (a DUAL loop,
        //     `dual.rs` `dual_phase2`, NOT primal phase 2) — the primal cleanup it can run afterwards is
        //     a no-op unless that dual loop reached Optimal. So a stall showing all the work in `primal2`
        //     with `dual_loop=0` under the carry is the *dual* loop grinding, not a primal phase.
        for (name, ph) in [
            ("phase1", sol.phases.phase1),
            ("dual_loop", sol.phases.dual_loop),
            ("primal2", sol.phases.primal2),
        ] {
            println!("stats.{name}.iters={}", ph.iters);
            println!("stats.{name}.wall_secs={:.6}", ph.wall_secs);
            println!("stats.{name}.refactorizes={}", ph.refactorizes);
        }
        // Presolve footprint — only when presolve was on (absent when lp.simplex.presolve.mode = "off").
        if let Some(PresolveStats {
            rows_before,
            rows_after,
            cols_before,
            cols_after,
            nnz_before,
            nnz_after,
            fixed_columns,
            merged_columns,
            absorbed_columns,
            passes,
            pinned_rows,
            pin_fallback,
            per_side_pivots,
            dominated_columns,
            free_singletons,
            // The MIP mode's own rules; an LP solve never runs that mode, so they are always 0.
            probed_columns: _,
            dominated_twins: _,
            equation_singletons: _,
            cancelled_rows: _,
            lock_pinned_rows: _,
            implied_rows: _,
            dominated_pairs: _,
        }) = presolve_stats
        {
            println!("stats.presolve.rows_before={rows_before}");
            println!("stats.presolve.rows_after={rows_after}");
            println!("stats.presolve.cols_before={cols_before}");
            println!("stats.presolve.cols_after={cols_after}");
            println!("stats.presolve.nnz_before={nnz_before}");
            println!("stats.presolve.nnz_after={nnz_after}");
            println!("stats.presolve.fixed_columns={fixed_columns}");
            println!("stats.presolve.merged_columns={merged_columns}");
            println!("stats.presolve.absorbed_columns={absorbed_columns}");
            println!("stats.presolve.passes={passes}");
            println!("stats.presolve.pinned_rows={pinned_rows}");
            println!("stats.presolve.pin_fallback={pin_fallback}");
            println!("stats.presolve.per_side_pivots={per_side_pivots}");
            println!("stats.presolve.dominated_columns={dominated_columns}");
            println!("stats.presolve.free_singletons={free_singletons}");
        }
        // structure features of the solve-time model — the degree tails and the tie proxy
        // the refactor-clock router reads. Named under `presolve.` beside the other solve-time
        // dimensions the trainer already parses; present under `--stats` on every solve that ran.
        if let Some(d) = solve_dims {
            println!("stats.presolve.row_nnz_max={}", d.row_nnz_max);
            println!("stats.presolve.row_nnz_p95={}", d.row_nnz_p95);
            println!("stats.presolve.col_nnz_max={}", d.col_nnz_max);
            println!("stats.presolve.col_nnz_p95={}", d.col_nnz_p95);
            println!("stats.presolve.dup_obj_cols={}", d.dup_obj_cols);
            println!("stats.presolve.eq_rows={}", d.eq_rows);
            println!("stats.presolve.zero_rhs_rows={}", d.zero_rhs_rows);
            println!("stats.presolve.degen_start_rows={}", d.degen_start_rows);
            println!("stats.presolve.infeas_start_rows={}", d.infeas_start_rows);
            println!("stats.presolve.zero_obj_cols={}", d.zero_obj_cols);
        }
    }

    if let Some(nodes) = dive_nodes.as_deref() {
        run_dive(&lp, &sol, nodes, &opts, reopt_handle);
    }

    ExitCode::SUCCESS
}

/// One node of a `--dive` file: the node's **absolute** column bounds, cumulative along the chain.
type DiveNode = Vec<(usize, f64, f64)>;

/// Solve `lp` on a plugin backend: the registry builds it, the run's options reach it with the
/// display's and the selected callbacks, and its solution is reported and written like the built-in
/// simplex's. The backend owns its pipeline: the CLI's presolve, scaling and dual form are the
/// built-in simplex's and do not run here.
fn run_backend(
    lp: &Model,
    opts: simplex::Options,
    registry: &Registry,
    selection: Selection,
    reporter: &Reporter,
    out: Outputs<'_>,
) -> ExitCode {
    let mut callbacks = reporter.callbacks(true);
    callbacks.extend(selection.callbacks);
    let opts = simplex::Options { callbacks, ..opts };
    let t0 = Instant::now();
    let solved = match registry.solve(&selection.backend, lp, &opts) {
        Ok(solved) => solved,
        Err(e) => {
            eprintln!("einheit lp: `lp.use`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let total = t0.elapsed();
    let sol = &solved.solution;
    let status = match sol.status {
        Status::Optimal => "Optimal",
        Status::Infeasible => "Infeasible",
        Status::Unbounded => "Unbounded",
        Status::IterationLimit => "Iteration limit",
    };
    let method = format!("{} ({})", solved.backend, solved.plugin);
    reporter.solved(sol, &method, total, total);
    match write_outputs(lp, sol, status, out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => code,
    }
}

/// What a finished solve writes besides the report: the run-level output options.
struct Outputs<'a> {
    solution: bool,
    solution_file: Option<&'a str>,
    solution_format: super::flags::SolutionFormat,
    fingerprint: bool,
    /// Whether scaling was on, for the fingerprint's scaling line.
    scale: bool,
    /// Where a JSON solution file's duals come from: the options the solve ran with, and whether
    /// it ran on the model as given (no presolve), so its row duals are the model's. `None` for a
    /// plugin backend, whose solution carries no duals.
    duals_from: Option<(&'a simplex::Options, bool)>,
}

/// Write `--solution`, `--solution-file` and `--fingerprint` for `sol`, a solve of `lp` that ended
/// with the display `status`. Shared by the built-in simplex and a plugin backend.
/// The pretty display's method label for a solve with the interior-point method on: the path that
/// produced the answer. With no report, presolve decided the model and no solver ran after it; an
/// empty `system` means presolve left no rows, so the simplex settled the columns at their bounds
/// and the IPM never iterated.
fn ipm_method_label(report: Option<&crate::lp::ipm::IpmReport>, crossover: bool) -> &'static str {
    match report {
        None => "presolve (no solver ran after it)",
        Some(r) if r.factor_refused => {
            "dual simplex (no memory for the interior-point method's factor)"
        }
        Some(r) if r.fell_back => "dual simplex (the interior-point method gave up)",
        Some(r) if r.system.is_empty() => {
            "dual simplex (presolve left no rows for the interior-point method)"
        }
        Some(_) if crossover => "interior point with crossover",
        Some(_) => "interior point",
    }
}

fn write_outputs(
    lp: &Model,
    sol: &Solution,
    status: &str,
    out: Outputs<'_>,
) -> Result<(), ExitCode> {
    // `--solution` — the returned primal point in the ORIGINAL model's space (post-postsolve),
    // one `sol.NAME=value` line per column. The
    // point is what a correctness check reads: a status alone cannot say whether an `Optimal`
    // is feasible.
    //
    // Only an optimal solve has a point to print. Postsolve maps `x` back to the model's columns
    // only on `Optimal`, so under presolve any other status leaves `x` in the REDUCED model's
    // coordinates, and zipping it against the original names would label values with the wrong
    // columns.
    let point =
        (sol.status == Status::Optimal && sol.x.len() == lp.num_cols()).then_some(&sol.x[..]);
    if out.solution
        && let Some(x) = point
    {
        for (name, v) in lp.col_names.iter().zip(x) {
            println!("sol.{name}={v}");
        }
    }
    if let Some(file) = out.solution_file {
        let format = crate::model::solution_file::resolve(out.solution_format, file);
        // The duals, for JSON only: under presolve they cost a short re-solve on the model.
        let duals = match (format, out.duals_from) {
            (crate::model::solution_file::SolutionFormat::Json, Some((opts, on_model))) => {
                crate::lp::duals::of(lp, sol, opts, on_model)
            }
            _ => None,
        };
        let report = crate::model::solution_file::Report {
            status,
            objective: sol.objective,
            iterations: sol.iters,
            x: point,
            duals: duals
                .as_ref()
                .map(|d| (d.rows.as_slice(), d.reduced_costs.as_slice())),
        };
        let text = crate::model::solution_file::render(format, lp, &report);
        if let Err(e) = std::fs::write(file, text) {
            eprintln!("einheit lp: --solution-file {file}: {e}");
            return Err(ExitCode::FAILURE);
        }
    }
    // --fingerprint: the full behavior fingerprint on stdout, so a cross-binary gate
    // (the benchmark harness's campaign gate) can compare a carry binary against a lever binary field-for-
    // field. The objective is pinned to the BIT (to_bits) — a 12-decimal print would miss a
    // last-ulp SIMD reassociation, exactly the perf-brick drift the byte-identity arm must catch —
    // and the vertex / basis are FNV-1a hashed via `einheit::lp::fingerprint`, the *same* hashing
    // the in-crate gate uses (tied bit-for-bit in `tests/it/fingerprint_fnv.rs`). Emitted
    // independently of --stats, distinct `fp.` namespace with the `=` separator so it never
    // collides with the `Key: value` report lines or the `stats.*` keys. Meant for `lp.simplex.presolve.mode
    // off`: under presolve the reported `x` is post-solved (original coords) while `basic_vars` is
    // the reduced basis, so the pair is only coherent with presolve off (the ABBA engine config).
    if out.fingerprint {
        println!("fp.status={status}");
        println!("fp.obj_bits={}", sol.objective.to_bits());
        println!("fp.x_fnv={}", fnv1a_f64s(&sol.x));
        println!("fp.bv_fnv={}", fnv1a_usizes(&sol.basic_vars));
        println!("fp.x_len={}", sol.x.len());
        println!("fp.bv_len={}", sol.basic_vars.len());
        // scaling non-vacuity signal: whether the geometric-mean scaler would FIRE on this
        // model (a non-identity scaling), so the campaign gate's scaling arm can prove
        // `lp.simplex.scaling.enabled` actually engaged rather than silently no-oping via the no-scale band / the
        // improvement gate — a silent no-op would trivially "preserve the optimum" and make the
        // same-optimum pass vacuous. Computed on the model handed to the solve, so it is EXACT
        // under `lp.simplex.presolve.mode = "off"` (the ABBA engine config); under presolve it is a proxy (scaling
        // runs on the reduced model). `0` whenever `lp.simplex.scaling.enabled` is off. Only computed under the flag,
        // so it costs nothing in a normal solve.
        let scaling_applied = out.scale && !GeometricMean::default().compute(lp).is_identity();
        println!("fp.scaling_applied={}", u8::from(scaling_applied));
    }
    Ok(())
}

/// Parse a `--dive` file: one node per non-comment line, `col lo hi` triples, `col < n`.
fn parse_dive(text: &str, n: usize) -> Result<Vec<DiveNode>, String> {
    let mut nodes = Vec::new();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if !tokens.len().is_multiple_of(3) {
            return Err(format!(
                "line {}: expected `col lo hi` triples, got {} tokens",
                lineno + 1,
                tokens.len()
            ));
        }
        let mut node = Vec::with_capacity(tokens.len() / 3);
        for t in tokens.chunks(3) {
            let col: usize = t[0]
                .parse()
                .map_err(|_| format!("line {}: bad column index {:?}", lineno + 1, t[0]))?;
            if col >= n {
                return Err(format!(
                    "line {}: column {col} is out of range (the model has {n} columns)",
                    lineno + 1
                ));
            }
            let lo: f64 = t[1]
                .parse()
                .map_err(|_| format!("line {}: bad lower bound {:?}", lineno + 1, t[1]))?;
            let hi: f64 = t[2]
                .parse()
                .map_err(|_| format!("line {}: bad upper bound {:?}", lineno + 1, t[2]))?;
            if lo.is_nan() || hi.is_nan() || lo > hi {
                return Err(format!(
                    "line {}: column {col} has an empty bound interval [{lo}, {hi}]",
                    lineno + 1
                ));
            }
            node.push((col, lo, hi));
        }
        nodes.push(node);
    }
    Ok(nodes)
}

/// Replay a dive from the root solution: node `k` is re-solved by dual warm start from node
/// `k-1`'s basis under node `k`'s bounds, and every re-solve is reported on its own line. The root
/// is never pooled into the totals — it is the cold quantity, already reported above.
fn run_dive(
    lp: &Model,
    root: &Solution,
    nodes: &[DiveNode],
    opts: &simplex::Options,
    reopt_handle: bool,
) {
    println!("dive.nodes={}", nodes.len());
    println!("dive.reopt_handle={}", u8::from(reopt_handle));
    let mut handle = simplex::LpReopt::new();
    // the Devex child's pivot budget is the root's own count (`lp.simplex.dive.pivot_budget`).
    handle.set_root_pivots(root.iters);
    // the small-basis child's steepest-edge seed: the root's dual steepest-edge weights by row.
    if let Some(w) = &root.dse_weights {
        handle.set_root_edge_weights(w, &root.basic_vars, lp.num_cols() + lp.num_rows());
    }
    let mut resolves = 0usize;
    let (mut iters, mut refactorizes, mut wall) = (0u64, 0u64, 0.0f64);
    let mut budget_aborts = 0u64;
    let mut tau_aborts = 0u64;
    let mut root_restarts = 0u64;
    // the entry-time perturbation, summed over the re-solves: how many perturbed, and how many
    // the near-optimal gate turned down (`lp.simplex.method.dual.perturbation.warm_entry` drives the second to zero).
    let (mut warm_entry_perturbed, mut warm_entry_declined) = (0u64, 0u64);
    let mut stopped_at: Option<usize> = None;
    if root.status != Status::Optimal {
        stopped_at = Some(0);
    } else {
        let mut parent = root.var_status.clone();
        for (k, bounds) in nodes.iter().enumerate() {
            let warm = simplex::WarmStart {
                basis: &parent,
                bound_changes: bounds,
            };
            let t = Instant::now();
            let sol = if reopt_handle {
                handle.reoptimize(lp, &warm, opts)
            } else {
                simplex::reoptimize(lp, &warm, opts)
            };
            let secs = t.elapsed().as_secs_f64();
            let status = match sol.status {
                Status::Optimal => "Optimal",
                Status::Infeasible => "Infeasible",
                Status::Unbounded => "Unbounded",
                Status::IterationLimit => "Iteration limit",
            };
            let id = k + 1;
            println!("dive.node.{id}.status={status}");
            if sol.status == Status::Optimal {
                println!("dive.node.{id}.objective={:.12}", sol.objective);
            }
            println!("dive.node.{id}.iters={}", sol.iters);
            println!("dive.node.{id}.work={}", sol.work);
            #[cfg(feature = "stats")]
            {
                // The CHILD's own degeneracy, not the root's. `stats.degenerate_dual_pivots` above
                // reports the cold root and is unchanged by a dive, so without this line the warm
                // path's degeneracy cannot be read at all — the question every warm-node lever is
                // reasoned from. Each re-solve builds its own dual state, so this is per node.
                println!(
                    "dive.node.{id}.degenerate_dual_pivots={}",
                    sol.degenerate_dual_pivots
                );
                // The child's own affordability sensor at its end — what the τ-cost guard read,
                // per node, so a trip (or its absence) can be attributed to the densities that
                // produced it rather than inferred from the wall.
                println!("dive.node.{id}.tau_density={}", sol.dse_cost_tau_density);
                println!("dive.node.{id}.ep_density={}", sol.dse_cost_ep_density);
                println!("dive.node.{id}.aq_density={}", sol.dse_cost_aq_density);
                println!("dive.node.{id}.ap_density={}", sol.dse_cost_ap_density);
            }
            if let Some(form) = sol.reopt_form {
                let name = match form {
                    crate::lp::solution::ReoptForm::Primal => "primal",
                    crate::lp::solution::ReoptForm::Dual => "dual",
                };
                println!("dive.node.{id}.form={name}");
                println!("dive.node.{id}.pair_flips={}", sol.primal_pair_flips);
                println!("dive.node.{id}.rhs_perturbed={}", sol.primal_rhs_perturbed);
            }
            if let Some(other) = sol.reopt_race {
                // the route's race on the first child: the other arm's pivots were spent too.
                println!("dive.node.{id}.race_other_iters={other}");
                iters += other;
            }
            if let Some(other) = sol.reopt_race_work {
                // ...and its work: the race gives both arms the same work a round.
                println!("dive.node.{id}.race_other_work={other}");
            }
            if let Some(pricer) = sol.reopt_pricer {
                let name = match pricer {
                    simplex::EdgeWeightMode::DualDantzig => "dantzig",
                    simplex::EdgeWeightMode::DualSteepestEdge => "steepest",
                    simplex::EdgeWeightMode::DualDevex => "devex",
                };
                println!("dive.node.{id}.pricer={name}");
            }
            if let Some(wasted) = sol.reopt_budget_abort {
                // the Devex child spent its budget and was re-entered on steepest-edge: the
                // discarded pivots are pooled into the totals — they were spent.
                println!("dive.node.{id}.budget_abort={wasted}");
                budget_aborts += 1;
                iters += wasted;
            }
            if let Some(wasted) = sol.reopt_root_restart {
                // the steepest-edge child spent the root's pivots and was re-entered from the
                // root's basis: the discarded pivots are pooled the same way — they were spent.
                println!("dive.node.{id}.root_restart={wasted}");
                root_restarts += 1;
                iters += wasted;
            }
            if let Some(wasted) = sol.reopt_tau_abort {
                // the steepest-edge child measured its τ solve unaffordable and was re-entered
                // on Devex: the discarded pivots are pooled the same way — they were spent.
                println!("dive.node.{id}.tau_abort={wasted}");
                tau_aborts += 1;
                iters += wasted;
            }
            println!("dive.node.{id}.refactorizes={}", sol.refactorizes);
            #[cfg(feature = "stats")]
            {
                // The child's rebuilds by trigger — `refactorizes` is one startup plus the
                // residual, eta-budget and other triggers; a singular repair overlays any of them.
                println!(
                    "dive.node.{id}.residual_refactorizes={}",
                    sol.residual_refactorizes
                );
                println!(
                    "dive.node.{id}.eta_budget_refactorizes={}",
                    sol.eta_budget_refactorizes
                );
                println!(
                    "dive.node.{id}.other_refactorizes={}",
                    sol.other_refactorizes
                );
                println!("dive.node.{id}.singular_repairs={}", sol.singular_repairs);
                println!(
                    "dive.node.{id}.drift_refactorizes={}",
                    sol.drift_refactorizes
                );
                println!(
                    "dive.node.{id}.pivot_threshold_escalations={}",
                    sol.pivot_threshold_escalations
                );
            }
            println!("dive.node.{id}.wall_secs={secs:.6}");
            resolves += 1;
            iters += sol.iters;
            warm_entry_perturbed += sol.perturb_warm_entry_applied;
            warm_entry_declined += sol.perturb_warm_entry_declined;
            refactorizes += sol.refactorizes;
            wall += secs;
            if sol.status != Status::Optimal {
                if id < nodes.len() {
                    stopped_at = Some(id);
                }
                break;
            }
            parent = sol.var_status;
        }
    }
    println!("dive.resolves={resolves}");
    println!("dive.resolve_iters={iters}");
    println!("dive.budget_aborts={budget_aborts}");
    println!("dive.tau_aborts={tau_aborts}");
    println!("dive.root_restarts={root_restarts}");
    println!(
        "dive.root_restarts_declined={}",
        handle.root_restarts_declined()
    );
    println!("dive.latched_fallbacks={}", handle.latched_fallbacks());
    println!("dive.perturb_warm_entry_applied={warm_entry_perturbed}");
    println!("dive.perturb_warm_entry_declined={warm_entry_declined}");
    println!("dive.resolve_refactorizes={refactorizes}");
    println!("dive.resolve_wall_secs={wall:.6}");
    if let Some(k) = stopped_at {
        println!("dive.stopped_at={k}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The lever-gate CLI pin: the no-flag invocation IS the shipped carry, field for
    // field. This is the arm the library-side `shipped_default_matches_measured_b_arm` cannot
    // see — the CLI's own mapping used to clobber the flipped `parallel_rows` default back to
    // off, so the shipped default existed only at the library layer while every no-flag run
    // (the standings included) measured the pre-flip carry.
    #[test]
    fn no_flag_presolver_is_the_shipped_default() {
        assert_eq!(PresolveFlags::default().build(), DefaultPresolve::shipped());
    }

    // `off` must reach the equality-only A arm (the default-flip drift rule: an off-switch is
    // the only route back to a pre-flip carry once a default ships ON) and must differ from the
    // shipped default — which proves the flag is genuinely applied, not swallowed.
    #[test]
    fn parallel_rows_off_reaches_the_a_arm() {
        let off = PresolveFlags {
            parallel_rows: Some(false),
            ..Default::default()
        }
        .build();
        assert_eq!(off, DefaultPresolve::shipped().parallel_rows(false));
        assert_ne!(off, DefaultPresolve::shipped());
    }

    /// `lp.simplex.presolve.aggregator.fill_cap` used to route through `with_aggregator_fill`, a preset that predates
    /// `shipped()` and switches `parallel_rows` / `dup_cols` / `multi_substitution` OFF. So the
    /// arm meant to loosen one cap silently measured a weaker presolve, and `CMS750_4`'s
    /// post-presolve row count went **up** — 14875 → 16377, exactly HiGHS's parallel-rows-off
    /// figure. A rule that only removes rows cannot raise a row count, and that impossibility is
    /// what caught it; the 7% wall difference alone read as a plausible fill penalty.
    // **— the aggregator family AMENDS the carry, it does not replace it.**
    #[test]
    fn a_fill_cap_override_keeps_the_rest_of_the_carry() {
        let capped = PresolveFlags {
            fill_cap: Some(10),
            row_fill: Some(10),
            ..Default::default()
        }
        .build();

        // The one thing asked for changed...
        assert_ne!(
            capped,
            DefaultPresolve::shipped(),
            "the cap must actually apply"
        );
        assert_eq!(capped, DefaultPresolve::shipped().aggregator_fill(10, 10));

        // ...and nothing else did. These are the rules the old preset silently dropped.
        assert_eq!(
            capped,
            DefaultPresolve::shipped()
                .aggregator_fill(10, 10)
                .parallel_rows(true)
                .dup_cols(true)
                .multi_substitution(true),
            "a fill-cap override must not switch off parallel-rows, dup-cols or multi-substitution",
        );
    }

    /// A cap given alone keeps the base presolve's other cap and its aggregator switch: on the
    /// strict base, whose aggregator is off, a cap does not turn the aggregator on, and the shipped
    /// base keeps its per-row cap.
    #[test]
    fn a_cap_alone_keeps_the_other_cap_and_the_switch() {
        let strict_capped = PresolveFlags {
            strict: true,
            fill_cap: Some(5),
            ..Default::default()
        }
        .build();
        assert!(!strict_capped.aggregates());
        let shipped = DefaultPresolve::shipped();
        let capped = PresolveFlags {
            fill_cap: Some(5),
            ..Default::default()
        }
        .build();
        assert_eq!(capped.fill_caps(), (5, shipped.fill_caps().1));
        assert_eq!(capped.aggregates(), shipped.aggregates());
    }

    /// The same contract for the other three members of the family, so none of them can regress
    /// back into preset behaviour independently.
    #[test]
    fn every_aggregator_flag_amends_rather_than_replaces() {
        for (label, flags) in [
            (
                "lp.simplex.presolve.aggregator.enabled",
                PresolveFlags {
                    aggregator: Some(true),
                    ..Default::default()
                },
            ),
            (
                "lp.simplex.presolve.multi_sub",
                PresolveFlags {
                    multi_sub: true,
                    ..Default::default()
                },
            ),
            (
                "lp.simplex.presolve.aggregator.keep_share",
                PresolveFlags {
                    agg_gate: Some(Some(0.5)),
                    ..Default::default()
                },
            ),
        ] {
            let built = flags.build();
            let shipped = DefaultPresolve::shipped();
            assert_eq!(
                built.parallel_rows(true).dup_cols(true),
                built,
                "{label}: must leave parallel-rows and dup-cols as the carry has them",
            );
            assert_eq!(
                built.multi_substitution(true),
                built,
                "{label}: must leave multi-substitution as the carry has it",
            );
            // `lp.simplex.presolve.aggregator.enabled` and `lp.simplex.presolve.multi_sub` restate what `shipped()` already
            // does, so they are no-ops on it; only the gate override changes anything here.
            if label == "lp.simplex.presolve.aggregator.keep_share" {
                assert_ne!(built, shipped, "{label}: the override must apply");
            } else {
                assert_eq!(
                    built, shipped,
                    "{label}: restating a shipped value is a no-op"
                );
            }
        }
    }
}
