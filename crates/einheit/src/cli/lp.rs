//! `einheit lp` — parse an MPS or CPLEX LP file, solve its LP, and print a HiGHS-style report.
//!
//! The input format is chosen by extension — `.lp` is read as [CPLEX LP format](einheit_lp::lp_format),
//! anything else (incl. `.mps`) as [MPS](einheit_lp::mps). Output is line-oriented and intentionally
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
//! Usage: `einheit lp <instance.mps|instance.lp> [--pricer devex|dantzig] [--driver primal|dual] [--start-crash] [--node-shape-select] [--no-slipstream] [--slipstream-force] [--xfold-sparse] [--chuzr-sweep gather|maintained] [--no-chuzr-cutoff-list] [--no-chuzr-list-lean] [--no-solve-mark-walk] [--no-solve-reach-in-place] [--no-invert-single-pass] [--no-invert-persist] [--no-invert-col-repair] [--no-dense-solve-lean] [--dse-abandon] [--dse-exact-on-accept] [--price-accumulate] [--adaptive-dse-batch] [--adaptive-refactor-clock] [--adaptive-compound] [--adaptive-ft-chain] [--edge-weight dantzig|steepest|devex] [--dual-phase1 costshift|boundflip] [--phase1-strategy conservative|adaptive] [--dual-perturb] [--dual-perturb-bound-flip] [--dual-perturb-before-phase1] [--dual-perturb-warm-entry] [--dual-perturb-scope nonbasic|all] [--dual-perturb-multiplier F] [--dual-small-pivot-rel F|off] [--dual-crossing-cap] [--bfrt-g1-absorb-skip] [--no-dual-absorb-crossings] [--dual-absorb-gate always|storm] [--dual-absorb-once] [--dual-absorb-bounded] [--btran-cost-model] [--hyper-cancel F|off] [--hyper-triangle F|off] [--recip-pivots] [--ftran-col-routing] [--col-obs-sampled] [--drift-check-alpha] [--phase1-route-shift-share F] [--no-costshift-dual-strip] [--no-primal-fixed-screen] [--pivot-threshold-escalation] [--presolve on|off|auto] [--presolve-aggregator] [--presolve-fill-cap N] [--presolve-row-fill N] [--presolve-agg-gate F] [--presolve-doubleton-uncapped] [--presolve-doubleton-capped] [--presolve-implied-free-per-side] [--presolve-implied-free-two-sided] [--presolve-dominated-cols on|off] [--presolve-free-singleton on|off] [--presolve-drain cursor|rescan] [--presolve-revert-sub multi|single] [--presolve-parallel-rows on|off] [--presolve-dup-cols on|off] [--presolve-implied-width-bar W] [--presolve-implied-layer off|admit|full] [--presolve-implied-lone-infinite on|off] [--dual-movability-screen on|off] [--presolve-dual-pin on|off] [--presolve-dual-pin-all-passes on|off] [--presolve-strict] [--presolve-dump PATH] [--markowitz-limit N|exact] [--eta-budget K] [--xb-resync-adaptive] [--xb-periodic-adaptive] [--xb-adaptive-quiet-fraction F] [--xb-adaptive-skip-cap N] [--factorize-backend bump|markowitz|flat_csc] [--refactor-clock A|off] [--dse-sustain-min-rows N] [--max-iters N] [--time-limit SECS] [--dive PATH] [--no-reopt-handle] [--reopt-edge-weight inherit|devex|auto] [--reopt-dual-form on|off|auto] [--reopt-dual-long-step on|off] [--reopt-dual-inherit-weights on|off] [--reopt-dual-perturb on|off] [--reopt-dual-steepest-edge on|off] [--primal-price-maintained on|off] [--reopt-pivot-budget on|off] [--reopt-pivot-budget-ratio F] [--reopt-tau-guard on|off] [--stats] [--fingerprint] [--solution]`.
//!
//! **Every flag below defaults to the shipped carry, not to a hardcoded value.** The CLI seeds its
//! defaults from `Options::default()` (see `run` below), so `einheit lp <file>` with no flags runs exactly
//! the compiled carry — today dual + DSE + bound-flip phase 1 + presolve-on. A flag only
//! ever *overrides* that. Do not read a variant's `#[derive(Default)]` to learn what runs: those are
//! the historical baselines each knob was introduced against, and `Options::default()` overrides
//! them (see `simplex::options`).
//!
//! - `--pricer devex|dantzig`: entering-variable rule (ADR 0002 (Pluggable strategies)); carry `devex`.
//! - `--driver primal|dual`: which simplex driver runs the solve (ADR 0002); **carry `dual`**.
//!   `primal` selects the cross-check driver.
//! - `--start-crash`: **primal start-construction** — replace the all-logical start with a
//!   nonsingular structural crash basis (a network spanning forest + Hellerman–Rarick singleton
//!   cascade) before the first factorization. Default-off race component (the node-shape method
//!   race); meaningful only under `--driver primal`, ignored by the dual carry. `--no-start-crash`
//!   is the OFF arm.
//! - `--node-shape-select`: **increment 2** — the node-shape method selector. Scans the
//!   post-presolve model for network-likeness (2-entry-column share + max row degree) and routes a
//!   network-like model to primal+crash, everything else to the dual carry. Default-off; when on it
//!   OVERRIDES `--driver`/`--start-crash` per instance (it is the routing policy). The route is on
//!   `stats.node_shape_route` (off|carry|crash). `--no-node-shape-select` is the OFF arm.
//! - `--slipstream`: **the slipstream configuration — NOT the default since ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried).** The
//!   cross-phase per-iteration-sparsity configuration (build-gate charter
//!   `2026-08-12-racing-charter-slipstream-1545 (The build-gate charter for slipstream — the cross-phase per-iteration-sparsity configuration (chuzr-set regime routing, sparse x_B fold with INVERT-anchored resync, per-role density sensor, dual Devex, DSE abandonment) raced as one whole configuration against the dense-sweep carry. Rung 1; debt owner: the LP specialist.)`), raced as ONE configuration against the carry and
//!   never lever-swapped in piecewise. The member set is the sparse CHUZR (`--chuzr-set`) and
//!   the sparse `x_B` fold (`--xfold-sparse`), and the shipped configuration is **arm + route**: the
//!   solve entry decides from the post-presolve model's shape whether the members engage, because
//!   both replace a dense `0..m` pass with a sparse one and only repay their per-pivot maintenance
//!   above a size crossover. A default solve is therefore already route-armed and this flag merely
//!   restates it (it still re-arms the route after an earlier `--no-slipstream`). Naming a member
//!   knob directly pins it and disarms the route; `--slipstream-force` runs the unrouted arm;
//!   **`--no-slipstream` is the off-switch — it disarms the route and returns both members to their
//!   compiled defaults, which is the pre-flip carry wholesale.** The resolved arm is echoed on
//!   `stats.slipstream` (`0` off · `1` engaged · `2` armed but routed to the carry); member
//!   non-vacuity rides the members' own counters (`stats.chuzr_set_scans`,
//!   `stats.xfold_sparse_folds`). The DSE abandonment switch (`--dse-abandon`) was built as a
//!   candidate member and is deliberately NOT in the set — see its own bullet.
//! - `--slipstream-force`: **the unrouted slipstream arm** — every member engaged whatever the
//!   model's size, i.e. `--slipstream` as increments 1-5 measured it. The A/B arm for re-racing the
//!   route itself, and the arm the size route's training corpus is drawn against.
//! - `--xfold-sparse`: **slipstream member 2** — the pivot commit's `x_B` fold rides the
//!   entering column's armed support instead of the dense `0..m` scan (the pattern; falls
//!   back to the dense fold on pivots with no armed support). Its compiled default is `false`; on
//!   the shipped configuration the slipstream route turns it on per solve, and naming this flag
//!   pins it and disarms that route. `--no-xfold-sparse` is the OFF arm; fired-count on
//!   `stats.xfold_sparse_folds`.
//! - `--dse-abandon`: **the DSE→Devex abandonment switch** — maintain a per-role
//!   solve-density sensor and, once steepest-edge's `tau = B^-1 rho` FTRAN is measurably not paying
//!   for itself on this instance, abandon it for the Devex reference framework for the rest of the
//!   solve (one-way; a fresh framework is initialised at the switch). The criterion carries a ratio
//!   term and an absolute term, and **its constants are provisional pending a forge fitting**.
//!   No-op under any pricer but steepest-edge. `--no-dse-abandon` is the OFF arm; firing
//!   observables `stats.dse_abandoned` (0/1) and `stats.dse_abandon_iter` (the pivot it fired on,
//!   0 if never).
//!
//!   **Default-off and NOT a `--slipstream` member.** The criterion picks the right instances, but
//!   the mid-solve delivery does not: measured on fastxgemm-n2r6s0t2, entering Devex at pivot 525
//!   costs 11.2x the carry's wall while entering it at pivot 0 (`--edge-weight devex`) *wins* at
//!   0.80x. It is kept in-tree as a parallel investment; the run page
//!   `2026-08-12-dse-abandonment-switch-increment-5 (Slipstream increment 5 — the per-role density sensor and the DSE→Devex abandonment switch land as `--dse-abandon`, default-off. The criterion works: it fires on exactly the cells where Devex is the better pricer and stays silent on the controls. The mid-solve DELIVERY does not: on fastxgemm-n2r6s0t2 entering Devex at pivot 525 costs 11.16x the carry while entering it at pivot 0 WINS at 0.80x. The switch is therefore NOT a slipstream member; the destination is, and the follow-up is an instance-adaptive route.)` holds the numbers.
//! - `--dse-exact-on-accept` / `--no-dse-exact-on-accept`: **ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) — the accepted leaving row's
//!   DSE weight is replaced by its exact `ρᵀρ` before the Forrest–Goldfarb recurrence consumes it**
//!   (the same choice HiGHS makes in its own row-choice step: the exact weight is written on every candidate; the
//!   pre-flip carry wrote it back only on a reject, so the recurrence consumed an approximation the
//!   one-sided accept test bounds only from below and propagated its error to every touched row).
//!   **Default ON** (Cruise ship-gate 0.8670, Sprint 0.8095, 22/22 same optimum); `--no-…` is the
//!   pre-flip carry, the A arm of any re-race. Firing observable `stats.dse_exact_writes` (one per
//!   accepted DSE CHUZR; 0 under `--no-…`); mechanism readout `stats.dse_rechooses` /
//!   `stats.dse_recomputes`, which fall to 0 on the large-m cells (seymour 415/19 → 0/0).
//! - `--price-accumulate` / `--no-price-accumulate`: **ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75) — row-wise PRICE by plain
//!   accumulation** (the same row-wise PRICE shape HiGHS runs): the pivot row `α = ρᵀ[A | −I]` is folded row-wise
//!   into the dense `α` — a touched bitset while ρ is hyper-sparse (≤ 12.5%), an untracked fold up
//!   to 0.75 ρ density (HiGHS's own switch point), the column sweep above. The
//!   pre-flip carry's row-wise arm was a rank-ordered scatter kept bit-identical to the sweep, and
//!   switched to the sweep at 12.5%. **Default ON** (Cruise 0.9241, Sprint 0.9456, 22/22 same
//!   optimum; PRICE 249 → 30 µs/iter on neos-662469); `--no-…` is the pre-flip carry. Firing
//!   observable `stats.price_accumulate_projections` (0 under `--no-…`).
//! - `--adaptive-dse-batch`: **instance-adaptive DSE recompute** — decide, per instance, whether the
//!   batched B⁻ᵀ DSE recompute or the per-row carry runs, from the solve-time model dimensions
//!   (a decision tree fitted on a forge tuning corpus,; the crossover). Default-off
//!   race arm; `--no-adaptive-dse-batch` is the OFF arm, and an explicit
//!   `--[no-]dse-recompute-batched` always wins over the predictor. The routed decision is on
//!   `stats.adaptive.dse_batch` (1 = batched, 0 = per-row; absent when the predictor did not run).
//! - `--adaptive-refactor-clock`: **instance-adaptive refactorize clock** — decide, per instance, which
//!   synthetic refactorize clock α this model runs under (the shipped constant, the eager α=1.0
//!   arm, or the clock disarmed), from the same solve-time model dimensions. Default-off race arm;
//!   `--no-adaptive-refactor-clock` is the OFF arm, and an explicit `--refactor-clock` always wins
//!   over the predictor. The routed α is on `stats.adaptive.refactor_clock` — the α itself, with
//!   `0` meaning DISARMED (α is floored at `f64::MIN_POSITIVE`, so `0` is unambiguous and the
//!   stats block stays numeric throughout).
//! - `--adaptive-ft-chain`: **instance-adaptive FT chain** — decide, per instance, which
//!   refactor-clock × FT-update-scheme pair this model runs under (the shipped pair, the clock
//!   disarmed, or the append scheme), from the same solve-time model dimensions. Default-off race
//!   arm; `--no-adaptive-ft-chain` is the OFF arm, and an explicit `--refactor-clock` or
//!   `--ft-scheme` — a pin on a routed knob itself — always wins over the route. The routed pair is
//!   on `stats.adaptive.ft_chain` (`0` carry, `1` clock off, `2` append; absent when the route did
//!   not run); it is a firing canary only — pair `1` with `stats.refactorizes` and `2` with
//!   `stats.append_updates` to prove the knob actually moved.
//! - `--adaptive-compound`: **instance-adaptive dual pricer** — the `compound` unit: decide,
//!   per instance, which pricer the whole solve runs under, the **hard** compound (steepest edge,
//!   the carry) or the **soft** one (Devex), from the same solve-time model dimensions. Chosen on
//!   the grid and held for the race, because a reference-framework pricer cannot be entered
//!   mid-solve (`2026-08-12-a-reference-framework-pricer-cannot-be-entered-mid-solve (Devex from pivot 0 wins 0.80x on fastxgemm; Devex entered at pivot 525 of the same solve costs 11.16x — 14x worse than the constant it was reaching for, with a fresh framework initialised at the switch. A reference-framework pricer's quality depends on the pivot path that produced its anchor basis, so a clean entry is not enough to make it switchable mid-solve.)`): the prize is
//!   the spread increment 5 measured, Devex from pivot 0 winning 0.83× on fastxgemm-n2r6s0t2
//!   and 0.648× on CMS750_4 while losing 1.98× on seymour. Default-off race arm;
//!   `--no-adaptive-compound` is the OFF arm, and an explicit `--edge-weight` — a pin on the routed
//!   knob itself — always wins over the route. The routed compound is on `stats.adaptive.compound`
//!   (`hard`|`soft`; absent when the route did not run), and it is a **firing canary only**: `hard`
//!   IS the carry pricer, so pair it with `stats.devex_iters` to prove the pricer actually changed.
//!   **The routing tree is still the placeholder** — it answers `hard` for every model, so an
//!   armed unit is a no-op against the carry until the forge fit lands.
//! - `--edge-weight dantzig|steepest|devex`: the **dual** leaving-row rule, ignored by the
//!   primal driver; **carry `steepest`** (dual steepest-edge). `dantzig` is the spine / DSE
//!   oracle. `devex` is the reference-framework rule — the same `Δ²/w` selection with weights
//!   maintained from data the pivot already computed, so no `τ` FTRAN and no exact recompute.
//! - `--dual-phase1 costshift|boundflip`: how the dual reaches dual feasibility from a cold root
//!   **carry `boundflip`**, the synthetic-bound phase 1. `costshift` is the spine, and
//!   the fallback `boundflip` drops to on a degenerate root.
//! - `--phase1-strategy conservative|adaptive`: how aggressively `boundflip` phase 1 abandons a
//!   degenerate-grinding post-handoff loop to the cost-shift fallback. `adaptive`
//!   (default) is the `max(ntot, 5000)` window; `conservative` widens the floor to `20000` (the
//!   pre-behaviour). Both are byte-identical on the broad-9; the floor only bites on degenerate
//!   roots. Ignored unless `--dual-phase1 boundflip`.
//! - `--no-costshift-dual-strip`: — disable the dual-side strip on the cost-shift phase-1
//!   path (the bounded strip → flip/re-shift → re-solve rounds that remove the phase-1 cost shift
//!   AND the perturbation/in-loop shifts on the dual's own terms), reverting to the pre-
//!   one-shot strip whose exposed wrong signs all land on the Devex primal cleanup. The A arm of
//!   any strip re-race; no effect on the bound-flip carry, which returns before this seam.
//! - `--no-primal-fixed-screen`: disable the primal pricing's movability screen — a fixed
//!   nonbasic (`lo == hi`) is never priced as an entering candidate (it cannot move and carries
//!   no dual sign condition), so the perturbation cleanup after a dual solve stops "flipping"
//!   every equality-row slack whose reduced cost is wrong-signed for its arbitrary seat at zero
//!   step (dfl001: 781 such pivots on an already-optimal basis). **The carry default since ADR
//!   0076 (the primal pricing screens fixed nonbasics)** (Tempo ship-gate 0.9905 at 16 cycles,
//!   Sprint 0.9884); `--no-…` reaches the pre-flip A arm. Same-optimum path change, math-gated.
//! - `--adaptive-dualize`: **the instance-adaptive dualize route** — decide per instance, from the
//!   presolved model's dimensions, whether to solve the LP dual (`--dualize on`) or the model as
//!   given; `--no-adaptive-dualize` is the OFF arm, and an explicit `--dualize` pins the knob and
//!   stands the route down. Refused while the tree is the pre-fit placeholder. The decision is on
//!   `stats.adaptive.dualize` (`primal|dual`).
//! - `--dualize on|off`: **the dualizer** — solve the LP dual of the presolved model and map
//!   the solution back; the basis is one row per primal column, the mechanism GLOP's dualizer uses.
//!   Default `off` (a rung-1 static variant, measured per cell); `stats.dualized` echoes the arm.
//! - `--presolve-implied-lone-infinite on|off`: with the implied column-bound layer on, record a
//!   member's implied bound even when that member is its row's one unbounded contributor on
//!   that side (HiGHS's single-infinite-contributor rule), in the layer only — never
//!   materialized. `on` since ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's; Tempo 0.9151); `off` is the
//!   pre-flip carry. Why: a `[0, ∞)` column whose lower bound is implied by its own row was never
//!   admitted as implied free, because the carry's residual reads `−∞` the moment any member —
//!   itself included — is unbounded; on gen1 that is every row's sole negative doubleton, the 251
//!   substitutions that take it from 2.4 s to 0.14 s. The same ADR set the aggregator's fill
//!   discipline to the field's: net cap 10, no per-row cap (`--presolve-fill-cap 5
//!   --presolve-row-fill 20` is the pre-flip pair).
//! - `--presolve-dump PATH`: diagnostic — write the PRESOLVED model (the exact reduced LP the
//!   simplex walks) as free-format MPS to PATH before solving, so another solver can be handed it.
//! - `--dual-perturb-bound-flip`: probe — apply the perturbation on the bound-flip phase-1
//!   path too (the default path never perturbs; only the cost-shift fallback does). Off by default.
//! - `--dual-perturb-before-phase1`: race arm — apply the cost perturbation before the synthetic
//!   phase-1 subproblem (the published timing) and carry it through the handoff; the carry
//!   perturbs at the handoff. Off by default; `--no-dual-perturb-before-phase1` is the carry.
//! - `--dual-perturb-warm-entry`: race arm — perturb a WARM re-solve at entry unconditionally.
//!   The carry gates the entry-time perturbation on the child's distance from optimality, so a
//!   near-optimal child declines it and pays neither the strip nor the primal cleanup; a wrong
//!   decline is repaired at the first recompute that exposes the drift. Off by default;
//!   `--no-dual-perturb-warm-entry` is the carry.
//! - `--dual-perturb`: enable the anti-degeneracy dual cost perturbation (off by default); the
//!   directed-sign perturbation is applied when not near-optimal and stripped at cleanup.
//! - `--dual-perturb-scope nonbasic|all`: which costs the perturbation touches. `nonbasic` (the
//!   carry) perturbs nonbasic variables only, toward their seat; `all` is the published form
//!   (Koberstein 2005; Huangfu & Hall 2018) — every structural by bound type, basic included,
//!   boxed toward `sign(c)`, logicals at a `1e-12` base — so the ties on columns basic at the
//!   perturbation instant are broken too. Same-optimum path change, math-gated; firing
//!   observable `stats.perturb_basic_applied`.
//! - `--no-bfrt-g1-absorb-skip`: the carry's BFRT walk on every first-group absorption stop.
//!   The default (ADR 0100 (the first group's stop is decided before the heap is built)) is the walk-skip pre-check also deciding the first group's absorption
//!   stop from the unsorted breakpoints (the group all boxed, its `Σ|α|·width` covering the step
//!   by a `1e-8` margin) and skipping the heapify and the walk as the non-boxed skip does.
//!   Byte-identical picks; `stats.bfrt_g1_absorb_skips` counts the calls it decided.
//!   `--bfrt-g1-absorb-skip` is the explicit on.
//! - `--dual-crossing-cap`: RACE ARM (default off) — on a WIDE tie in the BFRT collect (sixteen
//!   or more breakpoints inside the tie band at the smallest ratio, the tied-candidate storm's
//!   kind), a candidate the ratio test passes may cross its sign by at most what remains of the
//!   feasibility tolerance after what it has already crossed, instead of a full tolerance per
//!   pivot; a narrower tie keeps the carry's rule. The unconditional form won Tempo 0.83 and was
//!   refused on gen4's optimum (2026-09-02); this is its second form. Observables:
//!   `stats.crossing_cap_wide_ties` (collects that ran the budgeted pass) and
//!   `stats.crossing_cap_clamps` (candidates budgeted below a full tolerance).
//! - `--dual-absorb-gate always|storm`: RACE ARM (default `always`) — when the absorption below
//!   is live. `storm` leaves boxed crossings to the recompute until one recompute flips more of
//!   them than the pivots since the previous recompute (the storm signature: neos-957323's tied
//!   nodes flip ~1,000 a call, support10 flips 13), then absorbs for the rest of the solve;
//!   `stats.absorb_armed_at` says the pivot it armed at, or `never`. Why: on support10 the
//!   always-on absorption shifts the same boxed columns 700k times over 54k pivots and the
//!   accumulated shifts cost 57% more pivots, where the recompute would have flipped 2,691.
//! - `--dual-absorb-once`: RACE ARM (default off) — absorb each boxed column at most once per
//!   recompute interval; a second crossing of the same column since the last from-scratch
//!   recompute is left standing for the recompute to flip (the column wants its other bound).
//!   Why: the absorption's named loss is re-absorption — support10 shifts the same columns 700k
//!   times over 54k pivots and pays 57% more pivots for the accumulated shifts. Constant-free;
//!   `stats.absorb_once_deferred` counts the crossings left to the recompute.
//! - `--dual-absorb-bounded`: RACE ARM (default off) — absorb a boxed column only while its
//!   accumulated absorbed shift stays within `optimality_tol`; past it the column is genuinely
//!   infeasible at the true costs and its crossing is left to the recompute's flip. The bound is
//!   the tolerance the crossings are already judged by — no new constant.
//!   `stats.absorb_bounded_deferred` counts the crossings left to the recompute.
//! - `--no-dual-absorb-collect-sparse`: the carry's absorption walks — the whole touched support
//!   on every sparse-α pass, the whole support again on a zero dual step. The default (ADR 0101 (the absorption walks only what can have crossed))
//!   has the sparse update collect the absorption's candidates as it writes them, and on a zero
//!   dual step walks a standing-candidate list (the recompute's candidates, the flipped columns,
//!   the leaving variables) against the row. Byte-identical; `stats.absorb_sparse_candidate_walks`
//!   and `stats.absorb_standing_walks` count the passes it served. `--dual-absorb-collect-sparse`
//!   is the explicit on.
//! - `--no-dual-absorb-crossings`: the pre-promotion carry — a boxed candidate's sign crossing
//!   is left standing until the next recompute flips it. The default since 2026-09-03 (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute))
//!   absorbs it at the pass: after each dual update, a boxed nonbasic in the pivot row's support
//!   whose reduced cost has crossed its sign by at most the tolerance is cost-shifted back to
//!   exactly zero (the recorded shift, stripped at the end with the perturbation), so no
//!   crossing accumulates across a tie and the recompute has nothing to flip. Non-boxed
//!   crossings stay the recompute's; the entering choice is the carry's. Tempo ABBA 0.8571 at the
//!   same optimum on every cell (neos-957323's dive 50.9 s → 1.1 s). Observables:
//!   `stats.absorbed_crossings` and `stats.dual_recompute_flips`.
//! - `--dual-perturb-multiplier F`: PROBE — scale the dual cost perturbation's magnitude (HiGHS's
//!   `5e-7` base times `F`; `1.0` is the carry). Firing observable `stats.perturb_nonbasic_applied`
//!   (nonbasic costs moved; `0` = the near-optimal gate declined every application).
//! - `--btran-cost-model`: route each hyper-sparse BTRAN sparse-vs-dense by a per-call cost estimate
//!   instead of the fixed `K_HYPER_BTRAN` density threshold; off by default. NOT
//!   bit-identical (re-routing changes ‖ρ‖² → pivot order), so math-gated; only bites under
//!   `--edge-weight steepest` (the DSE validation-BTRAN storm).
//! - `--ftran-col-routing`: route the entering-column FTRAN through the hyper-sparse machinery on
//!   the entering-column class's own result-density estimate (the same per-class density
//!   estimate HiGHS keeps) instead
//!   of the always-dense sweep; **the carry default since ADR 0019 (the class-routed entering-column FTRAN is the default)** (promoted on the post-
//!   re-race, Sprint ship-gate 0.9955/0.9945). NOT bit-identical (the reachability solve reorders
//!   the triangular arithmetic → same-optimum path change), so math-gated.
//!   `--no-ftran-col-routing` reaches the pre-flip always-dense A-arm (A-arm discipline).
//! - `--col-obs-sampled`: feed the entering-column class's density estimator on EVERY dense-routed
//!   solve from a strided sample of the result, instead of on every eighth solve from all of it.
//!   Identical scan budget; what changes is that a parked class observes a sparse regime when it
//!   turns rather than up to eight dense-routed solves later. Default off (`--no-col-obs-sampled`).
//! - `--drift-check-alpha`: the dual spine's per-pivot drift signal is the same scalar alpha
//!   cross-check HiGHS runs (— compare the pivot element row-wise vs column-wise,
//!   `||α_col|−|α_row|| > 1e-7·min`) instead of the pre-flip O(nnz B) FTRAN-residual sweep;
//!   **the carry default since ADR 0020 (the alpha cross-check is the dual spine's drift signal)** (Sprint ship-gate B/A 0.9609, all ten cells < 1). NOT
//!   bit-identical on instances where either signal fires (refactorize timing moves →
//!   same-optimum path change), so math-gated. `--no-drift-check-alpha` reaches the residual-sweep
//!   A-arm (A-arm discipline). Dual-only; the primal loops keep the residual sweep either way.
//! - `--markowitz-limit N|exact`: cap the bucketed Markowitz pivot-candidate scan to `N` entries;
//!   `exact` pins the exhaustive-equivalent order. **The default is the cap at
//!   `DEFAULT_SEARCH_LIMIT = 8`** (the same cap HiGHS applies to its own candidate count; promoted 2026-08-20 — Cruise 0.9401
//!   same-binary ABBA, the exact search is fill-adverse on dense bumps: maros-r7 fill 219,810
//!   exact vs 139,581 capped, wall 1.49×) — `SparseLu::new` sets `search_limit: Some(8)`, so
//!   no-flag and `--markowitz-limit 8` are the same run and `--markowitz-limit exact` reaches the
//!   pre-promotion oracle arm. (History: pinned that cap-8 was NOT the default after the
//!   help text claimed it aspirationally; the 2026-06-15 refusal was re-raced and superseded
//!   on the flat_csc carry, where 25fv47's old 3.6× fill explosion no longer reproduces.) The cap **does** reach the shipped
//!   `bump` kernel: `BumpInvert::invert` forwards it to `markowitz_eliminate_flat` →
//!   `choose_pivot_flat`, and tightening it measurably moves the pivot sequence, `lu_fill_*` and the
//!   iteration count. Its **wall** effect is small, which is not the same as inert — the
//!   arithmetic-free triangular peel takes 95%+ of the elimination steps and performs no pivot search
//!   at all, so the cap only reaches the few percent of steps that reach the bump. Pinned by
//!   `factorize_documented_defaults_pin`.
//! - `--factorize-backend bump|markowitz|flat_csc`: which from-scratch INVERT kernel factorizes the
//!   basis (ADR 0002 (Pluggable strategies)'s pluggable seam). **The shipped default is `bump`** — the peel+bump
//!   kernel, promoted by ADR 0016 (The default INVERT backend is the peel+bump kernel) after winning the Sprint ship-gate. `markowitz` (the pre-
//!   bucketed-Markowitz lineage) and `flat_csc` (byte-identical to `markowitz`) are
//!   **superseded lineages retained as measurement seams**, and they are slow: on a large forge
//!   instance the same binary reads 0.72 s with no flag against 5.43 s (`markowitz`) and 4.51 s
//!   (`flat_csc`) — **6–8× slower**. So passing this flag "to select the default" silently selects a
//!   much slower kernel, and **neither superseded lineage is a valid A-arm for a carry comparison**:
//!   the A arm of a carry ABBA is the no-flag path. To check which kernel ran, read
//!   `SparseLu::invert_backend_name` — **`stats.composition` does NOT name the INVERT kernel** (it
//!   reports the basis *type* plus the pricer / ratio-test / phase-1 tuple, so it reads identically
//!   under all three backends). Pinned by `factorize_documented_defaults_pin`.
//! - `--eta-budget K`: the eta-count backstop at which a rebuild is forced regardless of the
//!   residual trigger; compiled default **200** (`DEFAULT_ETA_BUDGET`). Below the default is
//!   the direction never measured.
//! - `--refactor-clock A|off`: the synthetic-clock refactorize trigger — additionally rebuild
//!   once the accumulated eta-file nnz exceeds `A × base_fill`. Compiled default **α = 2.0**
//!   (`DEFAULT_REFACTOR_CLOCK_ALPHA`, ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)); `off` disarms it to the pre-count-budget-only
//!   carry. Work units, not wall clocks, so the trigger stays deterministic.
//! - `--max-iters N` / `--time-limit SECS`: the benchmark guard rails. Cap the solve at `N`
//!   simplex iterations (default 1,000,000) and/or `SECS` wall seconds (default unlimited);
//!   exceeding either exits with `Model status: Iteration limit` — a resource-cap exit, never a
//!   false Optimal/Infeasible. The benchmark harness passes both so a non-converging arm fails
//!   fast instead of grinding the machine.
//! - `--dive PATH`: after the root solve, replay a branch-and-bound **dive** by dual warm start —
//!   the workload a MIP solver actually poses to its LP engine. `PATH` is a text file, one node per
//!   line, each line the node's **absolute, cumulative** column bounds as `col lo hi` triples
//!   (`inf` / `-inf` allowed, `#` starts a comment). Node `k` is re-solved from node `k-1`'s optimal
//!   basis (the root's for `k = 1`) through the same entry `einheit-mip`'s driver uses on every
//!   branch, with this command's solver options; presolve must be `off` and the driver `dual`, since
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
//!   dive.node.1.wall_secs=0.000412     the re-solve alone, on the solver's own clock
//!   dive.resolves=10                   nodes actually re-solved
//!   dive.resolve_iters=131             sums over the re-solves — the root is NOT pooled in
//!   dive.resolve_refactorizes=10
//!   dive.perturb_warm_entry_applied=10  re-solves that perturbed at entry
//!   dive.perturb_warm_entry_declined=0   ...and those the near-optimal gate turned down
//!   dive.resolve_wall_secs=0.004910
//!   dive.stopped_at=4                  only when the dive ended before the last node
//!   ```
//! - `--no-reopt-handle`: with `--dive`, replay through the stateless `reoptimize` entry instead
//!   of the **persistent warm-start handle** (`LpReopt`, the default since 2026-09-02 — Tempo
//!   0.906, node leg 0.792 at the same optimum on every cell). The handle keeps one solver alive
//!   across the chain: every child is re-solved on its parent's LU and edge weights with no
//!   `[A|−I]` rebuild and no cold factorize. `dive.reopt_handle=1|0` says which ran, and a child
//!   on the handle reports `refactorizes=0` unless the solve's own refactorize triggers fire.
//!   The stateless replay is the A/A control, kept for exactly that.
//! - `--reopt-pivot-budget on|off`: with `--dive` on the handle, a Devex child gets a pivot
//!   budget equal to the root's own pivot count; a child that spends it is aborted and re-entered
//!   on the same node from the parent's basis on exact steepest-edge weights, and the handle
//!   prices every later child on steepest-edge. `dive.node.K.budget_abort=<pivots discarded>` on
//!   the child it fired on; `dive.budget_aborts` sums them. Off by default.
//! - `--reopt-pivot-budget-ratio F`: how much of the root's pivot count that budget is (default
//!   the forge-fitted constant). `1.0` is one whole root — what ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge) shipped `on` with;
//!   `0.0` aborts the first Devex child on entry, so the dive prices steepest-edge from its
//!   second node. Read only when `--reopt-pivot-budget on`.
//! - `--reopt-tau-guard on|off`: with `--dive` on the handle, a child priced on its parent's
//!   inherited steepest-edge weights (`--reopt-edge-weight inherit`) watches what its `τ = B⁻¹ρ`
//!   solve costs — the abandonment switch's own affordability criterion — and once that has held
//!   on more than 5 % of the pivots evaluated after the sensor's settle, the child is aborted and
//!   re-entered on the same node from the parent's basis on a fresh Devex framework; the handle
//!   prices every later child on Devex. `dive.node.K.tau_abort=<pivots discarded>` on the child it
//!   fired on; `dive.tau_aborts` sums them. **Off by default** — a race arm: measured per node on
//!   twenty-two dives, no density criterion separates the one dive it exists for from the dives
//!   inherited steepest-edge wins by 2–5× at the same τ densities. Inert on a Devex child.
//! - `--reopt-edge-weight inherit|devex|auto`: the pricer a warm child re-solved on the handle
//!   runs (default `inherit`, ADR 0093: a warm child inherits its parent's steepest-edge weights
//!   — carried on the handle's own basis, re-established exactly by one recompute on a restored
//!   entry, the field's rule). `devex` is the off-switch: ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s fresh Devex framework on
//!   every child, which ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge)'s pivot budget rides. `auto` (a refused race arm, kept for the read)
//!   picks Devex only when the parent's τ-density sensor read steepest-edge's `τ = B⁻¹ρ` solve
//!   dense (at or above 0.10 with at least 2,000 rows, the abandonment switch's own bar). A child
//!   is a new solve entered from pivot 0, so this is not the mid-solve switch a reference
//!   framework cannot take. `dive.node.K.pricer` says what each child ran.
//! - `--reopt-dual-long-step on|off`: with `--reopt-dual-form on`, whether the small-basis child
//!   runs the primal driver's **long-step ratio test** over its `z±` pairs — the mirror of the
//!   bound-flipping dual ratio test: a basic pair member driven to zero hands its row to its
//!   partner and the step continues while the slope stays improving. Default `on`; `off` is the
//!   read of what the long step is worth. Inert without `--reopt-dual-form on`. Each node prints
//!   `dive.node.N.pair_flips`.
//! - `--reopt-dual-inherit-weights on|off`: with `--reopt-dual-form on`, whether the small-basis
//!   child carries its Devex reference frame from one child to the next on the handle (the
//!   mirror of the shipped child's inherited steepest-edge weights) or starts every child on a
//!   unit frame. Default `on`; `off` is the read of what the inherited frame is worth. Inert
//!   without `--reopt-dual-form on`.
//! - `--reopt-dual-perturb on|off`: with `--reopt-dual-form on`, whether the small-basis child
//!   perturbs its dual form's right-hand sides at entry by the carry's cost-perturbation formula —
//!   the mirror of the shipped child's warm-entry cost perturbation, which is what keeps its
//!   degenerate pivots at 5–28% where the unperturbed dual-form child read 76–99%. Default `on`;
//!   `off` is the read of what it is worth. Inert without `--reopt-dual-form on`. Each node prints
//!   `dive.node.N.rhs_perturbed`.
//! - `--reopt-dual-steepest-edge on|off`: with `--reopt-dual-form on`, whether the small-basis
//!   child prices on **exact primal steepest edge** (the Forrest–Goldfarb recurrence, seeded from
//!   the root's dual steepest-edge weights — the mirror of the shipped child's inherited
//!   steepest-edge pricer) or on the Devex frame. Default `off`: refused at rung 0 on the three
//!   tall dives (fewer pivots on one, 30–60% more on two, a costlier pivot on all), kept as a race
//!   arm. Inert without `--reopt-dual-form on`.
//! - `--primal-price-maintained on|off`: the primal driver prices from **maintained reduced
//!   costs** and an infeasibility list instead of recomputing every reduced cost (and BTRANning
//!   twice) per pivot. Default `off` on the carry; the small-basis child arms it for its own
//!   solves. Exposed so the cold primal driver can be read with it (`--driver primal`).
//! - `--reopt-dual-form on|off|auto`: **the small-basis child** — with `--dive` on the handle, every
//!   warm child is re-solved on the model's **LP dual** (one row per primal column) from the
//!   parent's basis carried onto that form by complementarity; a primal bound change is a cost
//!   change there, so the child is a primal simplex phase 2 on a basis of `n` rows — the
//!   mechanism SoPlex's row representation and GLOP's dualizer win the tall cells with. Default
//!   `off` (a rung-1 static variant, default-off until the route wins the ship-gate). `auto` is
//!   the route: on a model with more rows than columns (the dual form's basis is the smaller one)
//!   the first child is **raced** — the two forms interleaved in rounds, the shipped child `c`
//!   pivots and the dual form `ceil(c · m / n)` (the same spend under the law that a pivot costs
//!   its basis's row count), `c` doubling each round, each arm re-entering on the basis its round
//!   left it at — and the dive continues on the form that concluded first (the node prints
//!   `race_other_iters`, the losing arm's pivots, which are pooled into the totals); a wider model
//!   takes the shipped child without asking. Each node prints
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
//! stats.composition=(einheit_lp::basis::sparse_lu::SparseLu, einheit_lp::pricing::Devex, …)
//! stats.iters=417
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
//!   **stdout** (independent of `--stats`), so the cross-binary campaign gate
//!   (the benchmark harness's campaign gate) can compare a carry binary against a lever binary
//!   field-for-field. Keys: `fp.status`, `fp.obj_bits`, `fp.x_fnv`, `fp.bv_fnv`, `fp.x_len`,
//!   `fp.bv_len`. Intended for `--presolve off` (the ABBA engine config): under presolve the
//!   reported `x` is post-solved while `basic_vars` is the reduced basis, so the pair is only
//!   coherent with presolve off.
//! - `--solution`: print the returned primal point, one `sol.NAME=value` line per column, in the
//!   ORIGINAL model's space (post-postsolve) — the same shape `einheit mip --solution` prints.
//!
//! The `stats.presolve.*` keys are only emitted when presolve actually ran (on, or auto and
//! model rows ≥ threshold); they are absent otherwise. The `stats.eta_budget_refactorizes` value is the refactorize
//! frequency that Forrest–Tomlin reduces (it measures full from-scratch rebuilds forced by
//! eta-budget exhaustion or a singular update). Use it as the FT before/after headline in
//! benchmark studies.

use std::process::ExitCode;
use std::time::Instant;

use einheit_lp::adaptive::instance::{CompoundRoute, DUALIZE_DEFAULT, DualizeRoute};
use einheit_lp::model::Lp;
use einheit_lp::presolve::{
    DefaultPresolve, ImpliedLayer, PresolveStats, PresolveStatus, Presolver,
};
use einheit_lp::simplex::{PRESOLVE_AUTO_ROWS_THRESHOLD, PresolveMode};
use einheit_lp::solution::{NodeShapeRoute, Solution, Status};
use einheit_lp::{
    Dantzig, Devex, GeometricMean, Scaler, SparseLu, VERSION, fnv1a_f64s, fnv1a_usizes, simplex,
};

use super::Preloaded;

/// The flags that consume the NEXT argument as their value — the list the auto-mode instance-path
/// scanner in [`super`] needs so it can skip a flag's VALUE while hunting for the model. Kept here,
/// beside the parser that consumes them, so a new value-flag is added in one place.
pub const VALUE_FLAGS: &[&str] = &[
    "--mps-format",
    "--dive",
    "--reopt-edge-weight",
    "--reopt-dual-form",
    "--reopt-dual-long-step",
    "--reopt-dual-inherit-weights",
    "--reopt-dual-perturb",
    "--reopt-dual-steepest-edge",
    "--primal-price-maintained",
    "--reopt-pivot-budget",
    "--reopt-pivot-budget-ratio",
    "--reopt-tau-guard",
    "--dual-absorb-gate",
    "--dual-perturb-multiplier",
    "--pricer",
    "--driver",
    "--edge-weight",
    "--dual-phase1",
    "--phase1-strategy",
    "--dual-pivot-growth",
    "--dual-small-pivot-rel",
    "--dse-recompute-interval",
    "--dse-accept-ratio",
    "--dse-divergence-max",
    "--dse-max-rechoose-per-m",
    "--dse-sustain-min-rows",
    "--dual-positive-edge-psi",
    "--dse-batch-tile",
    "--presolve",
    "--presolve-agg-gate",
    "--presolve-implied-width-bar",
    "--presolve-fill-cap",
    "--presolve-row-fill",
    "--max-iters",
    "--time-limit",
    "--markowitz-limit",
    "--eta-budget",
    "--xb-adaptive-quiet-fraction",
    "--xb-adaptive-skip-cap",
    "--hyper-ftran",
    "--u-row-growth",
    "--adj-guard-num",
    "--adj-guard-den",
    "--hyper-btran",
    "--xb-resync-margin",
    "--factorize-backend",
    "--refactor-clock",
    "--presolve-drain",
    "--presolve-revert-sub",
    "--presolve-parallel-rows",
    // `--presolve-dup-cols` consumes a value too and was missing here, so auto-mode read its
    // `on`/`off` as the instance path. Same shape as the flag below.
    "--presolve-dup-cols",
    "--presolve-absorb-slack",
    "--presolve-dominated-cols",
    "--presolve-free-singleton",
    "--hyper-cancel",
    "--hyper-triangle",
    "--presolve-implied-layer",
    "--presolve-implied-lone-infinite",
    "--dual-movability-screen",
    "--presolve-dual-pin",
    "--presolve-dual-pin-all-passes",
];

/// Everything the `--presolve-*` family parsed, in one place, so the flag→presolver mapping is a
/// single testable unit. `Default` IS the no-flag CLI invocation — the pin test asserts it builds
/// exactly [`DefaultPresolve::shipped()`], which is what catches the next default-flip drift
/// (: a plain on-switch chained unconditionally re-applied its local `false` and un-shipped
/// the flipped `parallel_rows` default on every no-flag run; the library-side pin cannot see that).
#[derive(Default)]
struct PresolveFlags {
    strict: bool,
    fill: Option<(isize, usize)>,
    aggregator: bool,
    multi_sub: bool,
    agg_gate: Option<f64>,
    doubleton_uncapped: bool,
    /// ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default): `--presolve-doubleton-capped` — the pre-flip carry (doubletons under the net-fill
    /// cap), the A arm of the exemption's re-race.
    doubleton_capped: bool,
    /// Per-side implied-free admission (`--presolve-implied-free-per-side`) and its pre-flip
    /// carry (`--presolve-implied-free-two-sided`, the A arm of the flip's re-race).
    implied_free_per_side: bool,
    implied_free_two_sided: bool,
    implied_width_bar: Option<f64>,
    drain: Option<bool>,
    revert_sub: Option<bool>,
    parallel_rows: Option<bool>,
    dup_cols: Option<bool>,
    absorb_slack: Option<bool>,
    /// The dominated-column rule (`--presolve-dominated-cols on|off`; `off` is the pre-flip
    /// carry). Chained only when passed.
    dominated_cols: Option<bool>,
    /// The implied-free singleton rule (`--presolve-free-singleton on|off`). Chained only when
    /// passed.
    free_singleton: Option<bool>,
    implied_layer: Option<ImpliedLayer>,
    /// Lone-infinite implied bounds in the layer (`--presolve-implied-lone-infinite`).
    implied_lone_infinite: Option<bool>,
    dual_pin: Option<bool>,
    dual_pin_all_passes: Option<bool>,
}

impl PresolveFlags {
    /// Map the parsed flags onto a presolver. The module-doc contract ("every flag defaults to the
    /// shipped carry") holds only if a field is applied **when its flag was passed** — an
    /// unconditional setter call re-applies the CLI's local default over whatever the library
    /// ships, so every override below chains on `Some`/`true`.
    fn build(&self) -> DefaultPresolve {
        // / ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)): the base is the shipped aggressive config (`DefaultPresolve::shipped()` —
        // fill 5/20 + multi-sub + gate 0.20 + parallel-rows + dup-cols, identical to
        // `solve_with_presolve`'s library default). `--presolve-strict` forces the pre-
        // doubleton-only carry as the base instead.
        //
        // the aggregator family AMENDS that base like every other flag here. It used to
        // rebuild from `with_aggregator*`, which are presets predating `shipped()` and switch
        // `parallel_rows` / `dup_cols` / `multi_substitution` OFF — so `--presolve-fill-cap 10`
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
        let presolver = match self.fill {
            Some((cap, row_fill)) => presolver.aggregator_fill(cap, row_fill),
            None => presolver,
        };
        let presolver = if self.aggregator {
            presolver.aggregator(true)
        } else {
            presolver
        };
        let presolver = if self.multi_sub {
            presolver.multi_substitution(true)
        } else {
            presolver
        };
        let presolver = if self.agg_gate.is_some() {
            presolver.aggregator_row_gate(self.agg_gate)
        } else {
            presolver
        };
        // / ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default): chained only when a switch was passed — the shipped default (ON since
        // ADR 0047) is left alone otherwise. `--presolve-doubleton-capped` is the pre-flip carry.
        let presolver = if self.doubleton_uncapped {
            presolver.doubleton_uncapped(true)
        } else if self.doubleton_capped {
            presolver.doubleton_uncapped(false)
        } else {
            presolver
        };
        // per-side implied-free admission: chained only when a switch was passed — the shipped
        // default (ON) is left alone otherwise. `--presolve-implied-free-two-sided` is the
        // pre-flip carry.
        let presolver = if self.implied_free_per_side {
            presolver.implied_free_per_side(true)
        } else if self.implied_free_two_sided {
            presolver.implied_free_per_side(false)
        } else {
            presolver
        };
        // ditto — a CLI `None` means "flag unset", never "explicitly no bar".
        let presolver = match self.implied_width_bar {
            Some(bar) => presolver.implied_width_bar(Some(bar)),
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

/// Run `einheit lp` over `argv` (the arguments after the subcommand, or the whole command line when
/// the mode came from auto-detection).
///
/// `preloaded` carries the model auto-detection already parsed, so the auto path reads the instance
/// exactly once. It is used only when it names the same path this parser resolved — a mismatch
/// falls back to a fresh load rather than silently solving the wrong file.
pub(crate) fn run(argv: &[String], preloaded: Preloaded<'_>) -> ExitCode {
    let mut path: Option<&str> = None;
    let mut pricer = "devex";
    // CLI arg defaults are seeded from the library `Options::default()` so the binary's no-flag
    // behavior IS the compiled carry (: dual + DSE + bound-flip + cheaper-). Hard-coding them
    // here previously let the library default and the CLI default drift apart — a default flip in
    // `Options::default()` would not change what `einheit lp <file>` actually runs. Seeding from the
    // struct keeps the two in lockstep forever; an explicit flag still overrides per-field below.
    let defaults = simplex::Options::default();
    let mut driver = defaults.driver;
    let mut edge_weight = defaults.edge_weight;
    let mut dual_phase1 = defaults.dual_phase1;
    let mut phase1_strategy = defaults.phase1_strategy;
    // Pluggability Phase 1: the dual levers now default off the nested strategy configs (the
    // CLI reads the carry value from `defaults.dual.<strategy>.<field>`, then a flag may override it).
    let mut dual_perturb = defaults.dual.perturb;
    let mut dual_perturb_bound_flip = defaults.dual.perturb_bound_flip;
    let mut dual_perturb_before_phase1 = defaults.dual.perturb_before_phase1;
    let mut dual_perturb_warm_at_entry = defaults.dual.perturb_warm_at_entry;
    let mut dual_perturb_multiplier = defaults.dual.perturb_multiplier; // probe: the magnitude
    let mut dual_crossing_cap = defaults.dual.ratio.crossing_cap; // race arm: the tie window's crossing budget
    let mut bfrt_g1_absorb_skip = defaults.dual.ratio.g1_absorb_skip; // ADR 0100 (the first group's stop is decided before the heap is built): the first group's absorption stop before the heap (default on)
    let mut dual_absorb_crossings = defaults.dual.absorb_crossings; // the carry: boxed crossings absorbed at the pass
    let mut dual_absorb_gate = defaults.dual.absorb_gate; // race arm: absorb only after a flip storm
    let mut dual_absorb_once = defaults.dual.absorb_once; // race arm: absorb each column once per recompute interval
    let mut dual_absorb_bounded = defaults.dual.absorb_bounded; // race arm: absorb within the tolerance per column
    let mut dual_absorb_collect_sparse = defaults.dual.absorb_collect_sparse; // ADR 0101: the absorption walks only what can have crossed (default on)
    let mut dual_perturb_scope = defaults.dual.perturb_scope; // which costs the perturbation touches
    let mut bound_flip_ratio = defaults.dual.ratio.bound_flip;
    // movability screen: refuse ratio-test candidacy to fixed nonbasics. Default-off.
    let mut dual_movability_screen = defaults.dual.ratio.movability_screen;
    let mut scale = defaults.scale; // residual-gated geometric-mean scaling (default-ON, --no-scale off-switch)
    let mut start_crash = defaults.start_crash; // primal start-construction crash (default-off, --start-crash)
    let mut node_shape_select = defaults.node_shape_select; // inc2 node-shape selector (default-off)
    let mut u_back_colscatter = defaults.u_back_colscatter; // column-scatter U-back-solve
    let mut ft_scheme_append = defaults.ft_scheme_append; // append Forrest-Tomlin-update scheme
    let mut ft_scheme_packed = defaults.ft_scheme_packed; // packed FT-update scheme
    let mut ft_update_column_u = defaults.ft_update_column_u; // B column-driven FT-update
    let mut adj_guard_consumption = defaults.adj_guard_consumption; // consumption-aware guard
    let mut u_anchor = defaults.u_anchor; // the anchored column store
    let mut ft_shift_rides_elim = defaults.ft_shift_rides_elim; // shifted-row append off elim
    let mut chuzr_set = defaults.chuzr_set; // index-driven dual CHUZR
    let mut chuzr_cutoff_list = defaults.chuzr_cutoff_list; // the merit-cutoff CHUZR list
    let mut chuzr_list_lean = defaults.chuzr_list_lean; // the lean list: refresh, ties, band reserve
    let mut chuzr_sweep = defaults.chuzr_sweep; // the full-scan sweep's shape (not a member)
    let mut phase1_stall_budget = defaults.phase1_stall_budget; // synthetic-loop stall budget
    let mut phase1_seat_resync = defaults.phase1_seat_resync; // synthetic-seat x_B resync
    let mut phase1_pace_check = defaults.phase1_pace_check; // post-handoff pace check
    let mut phase1_pace_peak_arming = defaults.phase1_pace_peak_arming; // peak-armed window
    let mut phase1_route_shift_share = defaults.phase1_route_shift_share; // census route
    let mut costshift_dual_strip = defaults.costshift_dual_strip; // dual-side strip
    let mut primal_fixed_screen = defaults.primal_fixed_screen; // primal pricing's fixed screen
    // / ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried): the slipstream configuration does NOT ship route-armed; so the arm identity tracks
    // these start from the compiled defaults — route `false`, member 1 `false`, member 2 `true` —
    // so a no-flag run takes the fold, consults no route, and reports `stats.slipstream=0`.
    // `--no-xfold-sparse` is the pre-flip carry.
    let mut slipstream = defaults.slipstream_route;
    let mut slipstream_route = defaults.slipstream_route; // inc6: the arm's size route
    // inc6: did the argv name a member knob directly? An explicit pin outranks the route.
    let mut member_pinned = false;
    let mut xfold_sparse = defaults.xfold_sparse; // member 2: the sparse x_B fold
    let mut dse_abandon = defaults.dual.dse.abandon; // member 3: the DSE->Devex switch
    let mut dse_exact_on_accept = defaults.dual.dse.exact_on_accept; // exact weight into the recurrence
    let mut ftran_col_routing = defaults.ftran_col_routing; // class-routed entering-column FTRAN
    let mut col_obs_sampled = defaults.col_obs_sampled; // sampled col-class density observation
    let mut drift_check_alpha = defaults.drift_check_alpha; // alpha cross-check drift signal
    let mut pivot_threshold_escalation = defaults.pivot_threshold_escalation; // LU τ escalation on trouble
    let mut dual_pivot_growth: Option<f64> = defaults.dual.ratio.pivot_growth; // large-alpha Harris band
    // relative small-pivot rejection floor (the carry: 1e-9); `off` is the pre-fix carry.
    let mut dual_small_pivot_rel: Option<f64> = defaults.dual.ratio.small_pivot_rel;
    let mut dual_dse_recompute_interval: Option<u64> = defaults.dual.dse.recompute_interval; // probe
    let mut dual_dse_smart_refresh = defaults.dual.dse.smart_refresh; // productized smart trigger
    let mut dual_dse_sustain = defaults.dual.dse.sustain; // trust-the-recurrence schedule
    // /csched007 DSE-storm sweep seams (None ⇒ compiled const → byte-identical carry).
    let mut dual_dse_accept_ratio: Option<f64> = defaults.dual.dse.accept_ratio;
    let mut dual_dse_divergence_max: Option<f64> = defaults.dual.dse.divergence_max;
    let mut dual_dse_max_rechoose_per_m: Option<u32> = defaults.dual.dse.max_rechoose_per_m;
    // override the sustain size-gate DSE_SUSTAIN_MIN_ROWS (600). None = compiled const.
    let mut dual_dse_sustain_min_rows: Option<usize> = defaults.dual.dse.sustain_min_rows;
    let mut dual_positive_edge = defaults.dual.positive_edge.enabled; // positive-edge degeneracy filter (default-off)
    let mut dual_positive_edge_psi = defaults.dual.positive_edge.psi; // PE band factor (None ⇒ armed default)
    // BTRAN hyper-sparse routing cost model (default off). When on, `SparseLu::btran_sparse`
    // routes each solve sparse-vs-dense by a per-call cost estimate instead of the fixed
    // `K_HYPER_BTRAN` density threshold. NOT bit-identical — re-routing changes the FP
    // reassociation of ‖ρ‖² → DSE accept/reject → pivot order, so it is math-gated (only meaningful
    // under `--edge-weight steepest`, where the DSE validation-BTRAN storm exercises the gate).
    let mut btran_cost_model = false;
    // reciprocal pivots in every triangular solve (default off, math-gated).
    let mut recip_pivots = false;
    // the hyper-sparse cancel: `--hyper-cancel F` arms it at fraction F of m, `off` is the carry.
    let mut hyper_cancel: Option<Option<f64>> = None;
    // per-triangle routing: `--hyper-triangle F` arms it at fraction F of m, `off` is the carry.
    let mut hyper_triangle: Option<Option<f64>> = None;
    // the packed sparse solves' two byte-identical seams — the mark-walk ordering of the reached
    // set and the in-place reach DFS — both the default since ADR 0095 (the packed sparse solves order their reached set by a mark-walk and reach in place); `--no-` reaches the
    // sort-and-copy path. No flag = the compiled default.
    let mut solve_mark_walk: Option<bool> = None;
    let mut solve_reach_in_place: Option<bool> = None;
    // the inversion's two byte-identical seams — the single-pass build and the persistent
    // working set — both the default since ADR 0096 (the inversion builds its working set in one pass and keeps it across inverts); `--no-` reaches the callback build and
    // the per-call allocation. No flag = the compiled default.
    let mut invert_single_pass: Option<bool> = None;
    let mut invert_persist: Option<bool> = None;
    let mut dense_solve_lean: Option<bool> = None; // race arm: the dense FTRAN touches only what carries a value
    // the elimination's column-wise statistics repair seam (byte-identical, default off).
    let mut invert_col_repair: Option<bool> = None;
    // route the DSE-weight recompute through the blocked B⁻ᵀ row-norms kernel (one factor
    // stream per tile) instead of m per-row BTRANs. NOT bit-identical (reassociates each ‖ρ‖² by
    // ≤1 ulp) → same-optimum-gated; only meaningful under `--edge-weight steepest`. **Default-ON**
    // (Sprint-ON ABBA B/A=0.899); `--no-dse-recompute-batched` restores the per-row carry.
    let mut dse_recompute_batched = true;
    // route the batched-vs-per-row DSE recompute per instance. Tri-state: `None` takes the
    // compiled default; `Some(_)` is an explicit pin that wins in either direction. An explicit
    // `--[no-]dse-recompute-batched` — a pin on the routed knob itself — outranks both, tracked by
    // `dse_explicit`: a user who pinned the knob pinned the knob.
    let mut adaptive_dse_batch = defaults.adaptive_dse_batch;
    let mut adaptive_refactor_clock = defaults.adaptive_refactor_clock;
    let mut dse_explicit = false;
    // route the dual pricer per instance (`compound`). Same tri-state shape; an explicit
    // `--edge-weight` — a pin on the routed knob itself — outranks it, tracked by
    // `edge_weight_explicit` exactly as `dse_explicit` tracks the knob's pin.
    let mut adaptive_compound = defaults.adaptive_compound;
    let mut adaptive_dualize = defaults.adaptive_dualize;
    let mut dualize_explicit = false;
    let mut adaptive_ft_chain = defaults.adaptive_ft_chain;
    // an explicit `--ft-scheme` pins a knob the FT-chain route would decide (`refactor_clock`'s
    // `Option` already tracks the other), so the route stands down.
    let mut ft_scheme_explicit = false;
    let mut edge_weight_explicit = false;
    // sizing knob: batched-recompute tile width (unit-RHS lanes per blocked pass). `None` keeps
    // the compiled default; a value dispatches the const-generic kernel over {4,8,16,32,64}.
    let mut dse_batch_tile: Option<usize> = None;
    // / ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)): default flipped Auto@2000 → On (the revisit — the reduction set changed,
    // the medium-tier presolve regression is gone). --presolve off|auto restore the old behaviours;
    // with no presolve-config flags the presolver is `DefaultPresolve::shipped()` (aggressive + gate).
    let mut presolve = PresolveMode::On;
    let mut dualize = false;
    // Force the strict doubleton-only presolve (the pre-carry) even under the new On default —
    // the escape for A/B and benchmark baselines. Overrides the shipped aggressive default.
    let mut presolve_strict = false;
    // Measurement seam for: select the longer aggregator / free-column equality substitution
    // (DefaultPresolve::with_aggregator) instead of the doubleton-only default. Opt-in, ignored
    // when --presolve off. Lets the harness drive the aggregator-on vs doubleton-only re-measure.
    let mut presolve_aggregator = false;
    // aggregator fill-cap lever: relax the equality-substitution fill discipline so the
    // aggregator actually fires (HiGHS ships net cap +10; our strict default is 0). `Some((cap,
    // row_fill))` selects `DefaultPresolve::with_aggregator_fill`; `None` keeps the strict default.
    // Implies the aggregator. Measured against the broad-9 wall before any default flip.
    let mut presolve_fill: Option<(isize, usize)> = None;
    let mut presolve_multi_sub = false; // multi-substitution-per-pass fixpoint (default off = carry)
    // per-instance aggregator gate: keep the aggressive aggregator reduction only where its
    // achieved incremental row-reduction fraction clears THRESHOLD, else revert to the byte-identical
    // carry-strict result. Only consulted when the aggregator is on (--presolve-fill-cap /
    // --presolve-aggregator). Default `None` = ungated (fire the aggregator everywhere it is enabled).
    let mut presolve_agg_gate: Option<f64> = None;
    let mut presolve_dump: Option<String> = None;
    // `--dive PATH`: a warm-start dive replayed after the root solve (see the module doc).
    let mut dive_path: Option<String> = None;
    let mut reopt_handle = true;
    let mut reopt_edge_weight = defaults.reopt_edge_weight; // the warm child's pricer (ADR 0093 (a warm child inherits its parent's steepest-edge weights))
    let mut reopt_pivot_budget = defaults.reopt_pivot_budget; // the Devex child's pivot budget
    // how much of the root's pivot count that budget is (the forge-fitted default).
    let mut reopt_pivot_budget_ratio = defaults.reopt_pivot_budget_ratio;
    // the τ-cost guard on an inheriting steepest-edge child (re-entered on Devex when its τ
    // solve measures unaffordable).
    let mut reopt_tau_guard = defaults.reopt_tau_guard;
    let mut reopt_dual_form = defaults.reopt_dual_form;
    let mut reopt_dual_long_step = defaults.reopt_dual_long_step;
    let mut reopt_dual_inherit_weights = defaults.reopt_dual_inherit_weights;
    let mut reopt_dual_perturb = defaults.reopt_dual_perturb;
    let mut reopt_dual_steepest_edge = defaults.reopt_dual_steepest_edge;
    let mut primal_price_maintained = defaults.primal_price_maintained;
    // doubleton fill exemption: doubleton substitutions bypass the matrix-wide net-fill cap
    // (HiGHS rule-9 parity). Applies on every path incl. the-gate REVERT (degen3's path).
    // Default off = the byte-identical carry.
    let mut presolve_doubleton_uncapped = false;
    let mut presolve_doubleton_capped = false;
    // per-side implied-free admission (the shipped default) and its pre-flip carry.
    let mut presolve_implied_free_per_side = false;
    let mut presolve_implied_free_two_sided = false;
    // drain-cursor seam (gate wiring): Some(true)=cursor, Some(false)=rescan (the pre-
    // carry), None = the compiled default.
    let mut presolve_drain: Option<bool> = None;
    // revert-arm substitution seam (gate wiring): Some(true)=multi (the drip fix),
    // Some(false)=single (the one-substitution-per-pass carry). No flag = the compiled default.
    let mut presolve_revert_sub: Option<bool> = None;
    // parallel-row merge (gate wiring): Some(true)=merge, Some(false)=the equality-only
    // pre-flip carry (the A arm — `off` is the only route to it now that the shipped default
    // merges). No flag = the compiled default. A plain on-switch here clobbered the flipped
    // shipped default back to off on every no-flag run.
    let mut presolve_parallel_rows: Option<bool> = None;
    let mut presolve_dup_cols: Option<bool> = None;
    let mut presolve_absorb_slack: Option<bool> = None;
    let mut presolve_dominated_cols: Option<bool> = None;
    let mut presolve_free_singleton: Option<bool> = None;
    let mut presolve_implied_layer: Option<ImpliedLayer> = None;
    let mut presolve_implied_lone_infinite: Option<bool> = None; // race arm
    let mut presolve_dual_pin: Option<bool> = None;
    let mut presolve_dual_pin_all_passes: Option<bool> = None;
    // implied-bound width bar: Some(W) suppresses materializing propagation-derived bounds
    // that would leave a box wider than W on a previously one-sided column (the greenbea
    // injection lever). None = the byte-identical carry.
    let mut presolve_implied_width_bar: Option<f64> = None;
    // eta-budget override: Some(k) chains SparseLu::eta_budget(k) onto whatever construction
    // built (the downward re-test lane — only ever measured upward). None = untouched carry.
    let mut eta_budget: Option<usize> = None;
    let mut xb_adaptive_quiet_fraction: Option<f64> = None;
    let mut xb_adaptive_skip_cap: Option<u32> = None;
    // Hyper-sparse routing sweep seams (None => the compiled K_HYPER_* consts, carry-identical).
    let mut hyper_ftran: Option<f64> = None;
    let mut u_row_growth: Option<u32> = None;
    let mut adj_guard_num: Option<usize> = None;
    let mut adj_guard_den: Option<usize> = None;
    let mut ft_spike_reuse: Option<bool> = None;
    let mut ft_spike_reuse_sparse = true; // / ADR 0033 (the FT update's spike path rides the support, and the sparse stash is un-refused) — default ON
    let mut ft_spike_sparse_clear = true; // / ADR 0033 — paired with the above
    let mut ft_spike_scan_sparse = true; // / ADR 0034 (the FT update's two remaining spike scans ride the support) — default ON
    let mut adj_warm_on_cold = false; // — default OFF
    let mut abover_touched_only = true; // / ADR 0035 (the above-window pass writes only the rows that change) — default ON
    let mut bfrt_flip_sparse = defaults.bfrt_flip_sparse; // / ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry) — default ON
    let mut dse_sweep_sparse = defaults.dse_sweep_sparse; // — default OFF
    let mut price_accumulate = defaults.price_accumulate; // row-wise accumulate PRICE
    let mut hyper_btran: Option<f64> = None;
    // x_B resync cadence sweep seams (None ⇒ the compiled consts → byte-identical carry).
    let mut xb_resync_margin: Option<usize> = defaults.xb_resync_margin;
    let mut xb_resync_period: Option<u64> = defaults.xb_resync_period;
    let mut xb_resync_adaptive = defaults.xb_resync_adaptive;
    let mut xb_periodic_adaptive = defaults.xb_periodic_adaptive;
    // INVERT-backend selection: Some(name) chains SparseLu::invert_backend(name) onto every
    // constructed basis (markowitz|flat_csc|bump). None = the shipped carry, untouched.
    let mut factorize_backend: Option<String> = None;
    // synthetic-clock refactorize trigger (compiled default α=2, ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)). Outer None =
    // no flag (the clocked default); Some(Some(α)) = explicit ratio; Some(None) = `off`, the
    // disarmed pre-carry — the ONLY way to reach that A arm (the --no-* family rule).
    let mut refactor_clock: Option<Option<f64>> = None;
    let mut stats = false;
    // cross-binary correctness gate: emit the full behavior fingerprint (objective bits +
    // FNV hashes of the vertex/basis) on stdout so the benchmark harness's campaign gate can compare a carry
    // binary against a lever binary field-for-field. Independent of --stats. Intended for
    // `--presolve off` (the campaign ABBA engine config); see the flag doc at the top of the file.
    let mut fingerprint = false;
    let mut solution = false; // --solution: one `sol.NAME=value` line per column, original space
    // benchmark guard rails: cap iterations / wall time so a non-converging solve fails fast
    // as `Iteration limit` instead of grinding toward the built-in 1M-iteration cap. `None` keeps
    // the library defaults (1M iters, no time limit).
    let mut max_iters: Option<u64> = None;
    let mut time_limit: Option<f64> = None;
    // `None` = the default capped search; `Some(Some(n))` = explicit cap; `Some(None)` = exact.
    let mut markowitz_limit: Option<Option<usize>> = None;
    let mut args = argv.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            // Value-checked here for an immediate rejection; the format itself reaches the loader
            // via `super::mps_format_from_args` below, shared with the auto front-end (which must
            // read it before the subcommand is known).
            "--mps-format" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --mps-format needs a value (free|fixed|auto)");
                    return ExitCode::FAILURE;
                };
                if !matches!(value, "free" | "fixed" | "auto") {
                    eprintln!("einheit lp: unknown mps-format '{value}' (want free|fixed|auto)");
                    return ExitCode::FAILURE;
                }
            }
            "--pricer" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --pricer needs a value (devex|dantzig)");
                    return ExitCode::FAILURE;
                };
                pricer = match value {
                    "devex" => "devex",
                    "dantzig" => "dantzig",
                    other => {
                        eprintln!("einheit lp: unknown pricer '{other}' (want devex|dantzig)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--driver" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --driver needs a value (primal|dual)");
                    return ExitCode::FAILURE;
                };
                driver = match value {
                    "primal" => simplex::Driver::Primal,
                    "dual" => simplex::Driver::Dual,
                    other => {
                        eprintln!("einheit lp: unknown driver '{other}' (want primal|dual)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--edge-weight" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --edge-weight needs a value (dantzig|steepest|devex)");
                    return ExitCode::FAILURE;
                };
                edge_weight = match value {
                    "dantzig" => simplex::EdgeWeightMode::DualDantzig,
                    "steepest" | "dse" => simplex::EdgeWeightMode::DualSteepestEdge,
                    "devex" => simplex::EdgeWeightMode::DualDevex,
                    other => {
                        eprintln!(
                            "einheit lp: unknown edge-weight '{other}' (want dantzig|steepest|devex)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
                // naming the pricer IS the decision the `compound` route would take, so the
                // route stands down below. Set even for `steepest` — a user who pinned the carry
                // pinned the carry, and an ABBA arm that spells its pricer out must not be silently
                // re-routed away from it.
                edge_weight_explicit = true;
            }
            "--dual-phase1" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dual-phase1 needs a value (costshift|boundflip)");
                    return ExitCode::FAILURE;
                };
                dual_phase1 = match value {
                    "costshift" | "cost-shift" => simplex::DualPhase1Mode::CostShift,
                    "boundflip" | "bound-flip" => simplex::DualPhase1Mode::BoundFlip,
                    other => {
                        eprintln!(
                            "einheit lp: unknown dual-phase1 '{other}' (want costshift|boundflip)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--phase1-strategy" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --phase1-strategy needs a value (conservative|adaptive)"
                    );
                    return ExitCode::FAILURE;
                };
                phase1_strategy = match value {
                    "conservative" => simplex::Phase1Strategy::Conservative,
                    "adaptive" => simplex::Phase1Strategy::Adaptive,
                    other => {
                        eprintln!(
                            "einheit lp: unknown phase1-strategy '{other}' (want conservative|adaptive)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--dual-perturb" => dual_perturb = true,
            // apply the perturbation on the bound-flip phase-1 path too (probe flag).
            "--dual-perturb-bound-flip" => dual_perturb_bound_flip = true,
            "--no-dual-perturb-bound-flip" => dual_perturb_bound_flip = false, // ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve) pre-flip carry
            // perturb the costs BEFORE the synthetic phase 1 (the published timing) and carry the
            // perturbation through the handoff; default-off race arm, the carry perturbs at the handoff.
            "--dual-perturb-before-phase1" => dual_perturb_before_phase1 = true,
            "--no-dual-perturb-before-phase1" => dual_perturb_before_phase1 = false,
            // perturb a WARM re-solve at entry unconditionally; the carry lets a near-optimal
            // child decline. Default-off race arm.
            "--dual-perturb-warm-entry" => dual_perturb_warm_at_entry = true,
            "--no-dual-perturb-warm-entry" => dual_perturb_warm_at_entry = false,
            // which costs the perturbation touches: the carry's seat-directed nonbasic-only form,
            // or the published every-structural form (basic included, boxed toward sign(c)).
            "--dual-perturb-scope" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dual-perturb-scope needs a value (nonbasic|all)");
                    return ExitCode::FAILURE;
                };
                dual_perturb_scope = match value {
                    "nonbasic" => simplex::PerturbScope::Nonbasic,
                    "all" => simplex::PerturbScope::All,
                    other => {
                        eprintln!(
                            "einheit lp: unknown dual-perturb-scope '{other}' (want nonbasic|all)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--dual-crossing-cap" => dual_crossing_cap = true,
            "--bfrt-g1-absorb-skip" => bfrt_g1_absorb_skip = true,
            "--no-bfrt-g1-absorb-skip" => bfrt_g1_absorb_skip = false,
            "--dual-absorb-crossings" => dual_absorb_crossings = true,
            "--no-dual-absorb-crossings" => dual_absorb_crossings = false,
            "--dual-absorb-once" => dual_absorb_once = true,
            "--dual-absorb-bounded" => dual_absorb_bounded = true,
            "--dual-absorb-collect-sparse" => dual_absorb_collect_sparse = true,
            "--no-dual-absorb-collect-sparse" => dual_absorb_collect_sparse = false,
            "--dual-absorb-gate" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dual-absorb-gate needs a value (always|storm)");
                    return ExitCode::FAILURE;
                };
                dual_absorb_gate = match value {
                    "always" => simplex::AbsorbGate::Always,
                    "storm" => simplex::AbsorbGate::AfterStorm,
                    other => {
                        eprintln!(
                            "einheit lp: unknown --dual-absorb-gate '{other}' (always|storm)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--dual-perturb-multiplier" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dual-perturb-multiplier needs a value (F > 0)");
                    return ExitCode::FAILURE;
                };
                dual_perturb_multiplier = match value.parse::<f64>() {
                    Ok(f) if f > 0.0 && f.is_finite() => f,
                    _ => {
                        eprintln!("einheit lp: --dual-perturb-multiplier wants a positive number");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--bound-flip-ratio" => bound_flip_ratio = true, // BFRT long step
            // off-switch: BFRT is ON by the compiled default since the promotion, so the
            // explicit `--bound-flip-ratio` above is a no-op for the carry. `--no-bound-flip-ratio`
            // turns it OFF — the A-baseline (pre-BFRT carry) arm a composition ABBA needs against the
            // new default (without it, a no-flag binary IS the BFRT carry → default-flip-drift-trap-16).
            "--no-bound-flip-ratio" => bound_flip_ratio = false,
            // /: geometric-mean matrix scaling. Default-OFF (gated until the broad-9 ABBA
            // earns it); `--no-scale` is the explicit off-switch so a future default-on flip still has
            // an in-binary OFF arm for the verdict ABBA (the default-flip off-switch discipline).
            "--scale" => scale = true,
            "--no-scale" => scale = false,
            // primal start-construction (crash): a default-off race component (the node-shape
            // method race, charter). Meaningful only under `--driver primal`; the dual carry
            // ignores it. `--no-start-crash` keeps a clean OFF arm for the verdict ABBA.
            "--start-crash" => start_crash = true,
            "--no-start-crash" => start_crash = false,
            // increment 2: the node-shape method selector — route network-like models to
            // primal+crash, everything else to the dual carry (a pure routing choice). Default-off;
            // when on it OVERRIDES --driver/--start-crash per instance (it is the routing policy).
            // `--no-node-shape-select` keeps a clean OFF arm for the verdict ABBA.
            "--node-shape-select" => node_shape_select = true,
            "--no-node-shape-select" => node_shape_select = false,
            // column-scatter U-back-solve (opt-in, default off). The off-switch keeps a clean
            // A-arm if the compiled default ever flips (default-flip-drift-trap-16 discipline).
            "--u-back-colscatter" => u_back_colscatter = true,
            "--no-u-back-colscatter" => u_back_colscatter = false,
            // Commit B column-driven FT-update delete bookkeeping (byte-identical opt-in,
            // default off). The off-switch keeps a clean A-arm if the compiled default ever flips
            // (default-flip-drift-trap-16 discipline).
            "--ft-update-column-u" => ft_update_column_u = true,
            "--no-ft-update-column-u" => ft_update_column_u = false,
            // consumption-aware adjacency guard — no-op unless --ft-update-column-u is also on
            // (the paired race config); the off-switch keeps a clean A-arm.
            "--adj-guard-consumption" => adj_guard_consumption = true,
            "--no-adj-guard-consumption" => adj_guard_consumption = false,
            // the anchored column store — base-id labels, unordered lists,
            // swap-with-last delete; no class-3 relabel sweep, so no width guard.
            "--u-anchor" => u_anchor = true,
            "--no-u-anchor" => u_anchor = false,
            // the shifted-row append reads the nonzeros the elimination already walked
            // past, instead of gathering the bump window a second time.
            "--ft-shift-rides-elim" => ft_shift_rides_elim = true,
            "--no-ft-shift-rides-elim" => ft_shift_rides_elim = false,
            // FT-update scheme selector (opt-in challenger, default `carry`). A named value
            // — not a bare `--flag` — so an unknown scheme fails loudly instead of silently
            // timing the carry, and the explicit `carry` value is the A-arm if the compiled
            // default ever flips (default-flip-drift-trap-16 discipline).
            "--ft-scheme" => {
                ft_scheme_explicit = true;
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --ft-scheme needs a value (carry|append|packed)");
                    return ExitCode::FAILURE;
                };
                (ft_scheme_append, ft_scheme_packed) = match value {
                    "carry" => (false, false),
                    "append" => (true, false),
                    "packed" => (false, true),
                    other => {
                        eprintln!(
                            "einheit lp: unknown --ft-scheme '{other}' (carry|append|packed)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            // class-routed entering-column FTRAN (opt-in, default off). The off-switch keeps
            // a clean A-arm if the compiled default ever flips (default-flip-drift-trap-16
            // discipline).
            "--ftran-col-routing" => ftran_col_routing = true,
            "--no-ftran-col-routing" => ftran_col_routing = false,
            "--col-obs-sampled" => col_obs_sampled = true,
            "--no-col-obs-sampled" => col_obs_sampled = false,
            // alpha cross-check drift signal (the carry default since ADR 0020 (the alpha cross-check is the dual spine's drift signal)). The
            // off-switch is the A-arm of history (default-flip-drift-trap-16 discipline).
            // index-driven dual CHUZR (byte-identical opt-in, default off). The
            // off-switch keeps a clean A-arm if the compiled default ever flips.
            // synthetic-seat resync (default OFF — the carry is sacrosanct until the ABBA).
            // BOTH directions exist so the A arm stays reachable if the compiled default ever flips.
            "--phase1-seat-resync" => phase1_seat_resync = true,
            "--no-phase1-seat-resync" => phase1_seat_resync = false,
            "--phase1-pace-check" => phase1_pace_check = true,
            "--no-phase1-pace-check" => phase1_pace_check = false,
            "--phase1-pace-peak-arming" => phase1_pace_peak_arming = true,
            "--no-phase1-pace-peak-arming" => phase1_pace_peak_arming = false,
            // census route: cost-shift phase 1 when the shiftable share of the cold-start
            // dual infeasibilities is at most F.
            "--phase1-route-shift-share" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --phase1-route-shift-share needs a value in [0, 1]");
                    return ExitCode::FAILURE;
                };
                phase1_route_shift_share = match value.parse::<f64>() {
                    Ok(f) if (0.0..=1.0).contains(&f) => Some(f),
                    _ => {
                        eprintln!(
                            "einheit lp: --phase1-route-shift-share wants a number in [0, 1], got '{value}'"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--no-phase1-route-shift-share" => phase1_route_shift_share = None,
            // dual-side strip on the cost-shift phase-1 path — the default.
            // `--no-costshift-dual-strip` is the pre-one-shot strip (the A arm).
            "--costshift-dual-strip" => costshift_dual_strip = true,
            "--no-costshift-dual-strip" => costshift_dual_strip = false,
            // the primal pricing's movability screen — the default since ADR 0076 (the primal pricing screens fixed nonbasics); `--no-…`
            // is the pre-flip A arm.
            "--primal-fixed-screen" => primal_fixed_screen = true,
            "--no-primal-fixed-screen" => primal_fixed_screen = false,
            // / ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause) stall budget — the default. `--no-phase1-stall-budget` is the
            // carry-escape and reaches the pre-flip carry.
            "--phase1-stall-budget" => phase1_stall_budget = true,
            "--no-phase1-stall-budget" => phase1_stall_budget = false,
            "--chuzr-set" => {
                chuzr_set = true;
                member_pinned = true;
            }
            "--no-chuzr-set" => {
                chuzr_set = false;
                member_pinned = true;
            }
            // the merit-cutoff CHUZR list (the same approach as HiGHS's on large models); default
            // ON since ADR 0094 (the dual leaving-row choice reads a merit-cutoff list), `--no-` reaches the maintained sweep.
            "--chuzr-cutoff-list" => chuzr_cutoff_list = true,
            "--no-chuzr-cutoff-list" => chuzr_cutoff_list = false,
            // the lean merit-cutoff list (an epoch refreshes, ties by lowest index, the band in a
            // sorted reserve); byte-identical, default ON since ADR 0097 (the merit-cutoff list refreshes at an epoch, keeps its ties by index and its band in a reserve), `--no-` reaches ADR 0094 (the dual leaving-row choice reads a merit-cutoff list)'s
            // list as it was.
            "--chuzr-list-lean" => chuzr_list_lean = true,
            "--no-chuzr-list-lean" => chuzr_list_lean = false,
            // The full-scan sweep's shape. A named value, not a bare flag, so an unknown arm
            // fails loudly; `maintained` restates the shipped default —
            // ADR 0075 (the maintained-violation CHUZR sweep is the shipped default)
            // — and `gather` is the off-switch that reaches the pre-flip carry. NOT a
            // slipstream member: it does not pin the size route (the route decides whether the
            // sweep runs at all; this decides how it reads its rows when it does).
            "--chuzr-sweep" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --chuzr-sweep needs a value (gather|maintained)");
                    return ExitCode::FAILURE;
                };
                chuzr_sweep = match value {
                    "gather" => simplex::ChuzrSweep::Gather,
                    "maintained" => simplex::ChuzrSweep::Maintained,
                    other => {
                        eprintln!(
                            "einheit lp: unknown --chuzr-sweep '{other}' (gather|maintained)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            // slipstream — the cross-phase per-iteration-sparsity configuration. NOT the
            // default since ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried): this flag opts INTO the
            // route rather than restating it, which is also how a run re-arms it after an earlier
            // `--no-slipstream` on the same argv, and how every increment-1..6 gate script names
            // it. Note it sets member 2 too, which the carry already has on — harmless, and kept
            // so the flag still means "the whole configuration as it was raced". Sugar for its member variants at this argv position, so a later
            // explicit member flag still wins. Member set: the sparse CHUZR (increment 1) and
            // the sparse x_B fold (increment 2).
            "--slipstream" => {
                slipstream = true;
                chuzr_set = true;
                xfold_sparse = true;
                slipstream_route = true;
            }
            // increment 6: the unrouted arm — every member engaged on every model, whatever
            // its size. This is what the increment-1..5 gates measured as B, so it stays reachable
            // by name for an A/B arm and for the training corpus's arm.
            "--slipstream-force" => {
                slipstream = true;
                chuzr_set = true;
                xfold_sparse = true;
                slipstream_route = false;
            }
            // The slipstream configuration's off-switch: disarm the route and return both members
            // to their compiled defaults.
            //
            // This NO LONGER reaches the pre-flip carry on its own. Member 2 (the sparse x_B fold)
            // ships unconditionally now and has left the configuration, so its compiled default is
            // `true` and this switch leaves it running. That is the honest meaning — "no slipstream
            // configuration", not "no fold" — but it means the pre-flip carry is now spelled
            // `--no-xfold-sparse` (which also disarms the route by pinning a member), and that is
            // the A arm any re-race runs against.
            "--no-slipstream" => {
                slipstream = false;
                chuzr_set = defaults.chuzr_set;
                xfold_sparse = defaults.xfold_sparse;
                slipstream_route = false;
            }
            // member 2 standalone switches, so the member can be raced/ablated on its own
            // and the A arm stays reachable if the default ever flips. Naming a member explicitly
            // pins it (`member_pinned` below disarms the route) — the same explicit-knob-wins rule
            // `--refactor-clock` holds over its predictor.
            "--xfold-sparse" => {
                xfold_sparse = true;
                member_pinned = true;
            }
            "--no-xfold-sparse" => {
                xfold_sparse = false;
                member_pinned = true;
            }
            "--dse-abandon" => dse_abandon = true,
            "--no-dse-abandon" => dse_abandon = false,
            "--dse-exact-on-accept" => dse_exact_on_accept = true,
            "--no-dse-exact-on-accept" => dse_exact_on_accept = false,
            "--drift-check-alpha" => drift_check_alpha = true,
            "--no-drift-check-alpha" => drift_check_alpha = false,
            // The same threshold-pivoting escalation HiGHS runs: escalate the LU's τ (0.1 -> 0.5) when the α
            // cross-check fires within 10 etas of a rebuild.
            "--pivot-threshold-escalation" => pivot_threshold_escalation = true,
            "--no-pivot-threshold-escalation" => pivot_threshold_escalation = false,
            "--dual-pivot-growth" => {
                // large-alpha Harris band tolerance (e.g. 1e-2). Off when absent.
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dual-pivot-growth needs a value (e.g. 1e-2)");
                    return ExitCode::FAILURE;
                };
                dual_pivot_growth = match value.parse::<f64>() {
                    Ok(t) if t >= 0.0 && t.is_finite() => Some(t),
                    _ => {
                        eprintln!("einheit lp: --dual-pivot-growth wants a non-negative float");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--dual-small-pivot-rel" => {
                // relative small-pivot rejection floor: a chosen pivot below `rel · max|α_p·|`
                // is refused and the test re-selects (the relative pivot-growth floor). `off`
                // disables it — the pre-fix carry, the A arm of its ABBA.
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --dual-small-pivot-rel needs a value (e.g. 1e-9, or `off`)"
                    );
                    return ExitCode::FAILURE;
                };
                dual_small_pivot_rel = if value == "off" {
                    None
                } else {
                    match value.parse::<f64>() {
                        Ok(r) if r > 0.0 && r.is_finite() => Some(r),
                        _ => {
                            eprintln!(
                                "einheit lp: --dual-small-pivot-rel wants a positive float or `off`"
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                };
            }
            "--dse-recompute-interval" => {
                // DSE weight-rot measurement probe: exact whole-vector recompute every N pivots.
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --dse-recompute-interval needs a value (positive integer)"
                    );
                    return ExitCode::FAILURE;
                };
                dual_dse_recompute_interval = match value.parse::<u64>() {
                    Ok(n) if n >= 1 => Some(n),
                    _ => {
                        eprintln!("einheit lp: --dse-recompute-interval wants a positive integer");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--dse-smart-refresh" => {
                // productized smart trigger: divergence-ratio>9 OR periodic max(25,m/100) OR
                // refactorize. Carry-ON greenbea/25fv47 storm-killer.
                dual_dse_smart_refresh = true;
            }
            // sizing seam: turn the smart guard OFF (weights left to the lazy CHUZR write-back)
            // to measure the recompute-on-refactorize BTRAN cost vs the storm it prevents.
            "--no-dse-smart-refresh" => dual_dse_smart_refresh = false,
            "--dse-sustain" => dual_dse_sustain = true, // trust-the-recurrence schedule
            "--no-dse-sustain" => dual_dse_sustain = false, // the pre-recompute schedule (A/B seam)
            // /csched007 DSE-storm sweep seams (default None ⇒ compiled const → byte-identical).
            "--dse-accept-ratio" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dse-accept-ratio needs a value (e.g. 0.1)");
                    return ExitCode::FAILURE;
                };
                dual_dse_accept_ratio = match value.parse::<f64>() {
                    Ok(r) if r > 0.0 && r.is_finite() => Some(r),
                    _ => {
                        eprintln!("einheit lp: --dse-accept-ratio wants a positive float");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--dse-divergence-max" => {
                // The DSE divergence reset's bar (ADR 0029 (relax the DSE divergence trigger 9 → 30): 30), or `off` — no divergence-triggered
                // exact recompute at all, the field's schedule (HiGHS never recomputes mid-solve);
                // the per-CHUZR exact write and the refactorize sweep stay.
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --dse-divergence-max needs a value (ratio > 1, or `off`)"
                    );
                    return ExitCode::FAILURE;
                };
                dual_dse_divergence_max = if value.eq_ignore_ascii_case("off") {
                    Some(f64::INFINITY)
                } else {
                    match value.parse::<f64>() {
                        Ok(r) if r > 1.0 => Some(r),
                        _ => {
                            eprintln!(
                                "einheit lp: --dse-divergence-max wants a ratio > 1, or `off`"
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                };
            }
            "--dse-max-rechoose-per-m" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --dse-max-rechoose-per-m needs a value (positive integer)"
                    );
                    return ExitCode::FAILURE;
                };
                dual_dse_max_rechoose_per_m = match value.parse::<u32>() {
                    Ok(n) if n >= 1 => Some(n),
                    _ => {
                        eprintln!("einheit lp: --dse-max-rechoose-per-m wants a positive integer");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // override the sustain size-gate (rows below which sustain stays inactive).
            "--dse-sustain-min-rows" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --dse-sustain-min-rows needs a value (row-count bar; 0 = always active)"
                    );
                    return ExitCode::FAILURE;
                };
                dual_dse_sustain_min_rows = match value.parse::<usize>() {
                    Ok(n) => Some(n),
                    _ => {
                        eprintln!(
                            "einheit lp: --dse-sustain-min-rows wants a non-negative integer"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--dual-positive-edge" => {
                // positive-edge degeneracy filter on the dual leaving-row choice (default-off).
                // Rebuilds the per-row compatibility partition on a cadence (one FTRAN of the
                // dual-degenerate-column aggregate per refresh) and prefers a compatible (non-degenerate-
                // step) leaving row among DSE near-ties. Only meaningful under the dual+DSE driver.
                dual_positive_edge = true;
            }
            "--dual-positive-edge-psi" => {
                // band/preference factor psi ∈ (0,1]: a compatible row wins if its DSE merit clears
                // psi·best_incompatible. Smaller = more aggressive; psi ≥ 1 disables the override. Implies
                // --dual-positive-edge (the partition must be built to be read).
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dual-positive-edge-psi needs a value (0 < psi <= 1)");
                    return ExitCode::FAILURE;
                };
                match value.parse::<f64>() {
                    Ok(psi) if psi > 0.0 => {
                        dual_positive_edge = true;
                        dual_positive_edge_psi = Some(psi);
                    }
                    _ => {
                        eprintln!("einheit lp: --dual-positive-edge-psi needs 0 < psi <= 1");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--hyper-triangle" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --hyper-triangle needs a value (F|off)");
                    return ExitCode::FAILURE;
                };
                hyper_triangle = if value.eq_ignore_ascii_case("off") {
                    Some(None)
                } else {
                    match value.parse::<f64>() {
                        Ok(f) if f > 0.0 && f <= 1.0 => Some(Some(f)),
                        _ => {
                            eprintln!("einheit lp: --hyper-triangle needs 0 < F <= 1 or off");
                            return ExitCode::FAILURE;
                        }
                    }
                };
            }
            "--hyper-cancel" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --hyper-cancel needs a value (F|off)");
                    return ExitCode::FAILURE;
                };
                hyper_cancel = if value.eq_ignore_ascii_case("off") {
                    Some(None)
                } else {
                    match value.parse::<f64>() {
                        Ok(f) if f > 0.0 && f <= 1.0 => Some(Some(f)),
                        _ => {
                            eprintln!("einheit lp: --hyper-cancel needs 0 < F <= 1 or off");
                            return ExitCode::FAILURE;
                        }
                    }
                };
            }
            "--recip-pivots" => recip_pivots = true,
            "--solve-mark-walk" => solve_mark_walk = Some(true),
            "--no-solve-mark-walk" => solve_mark_walk = Some(false),
            "--solve-reach-in-place" => solve_reach_in_place = Some(true),
            "--no-solve-reach-in-place" => solve_reach_in_place = Some(false),
            "--invert-single-pass" => invert_single_pass = Some(true),
            "--no-invert-single-pass" => invert_single_pass = Some(false),
            "--invert-persist" => invert_persist = Some(true),
            "--no-invert-persist" => invert_persist = Some(false),
            "--dense-solve-lean" => dense_solve_lean = Some(true),
            "--no-dense-solve-lean" => dense_solve_lean = Some(false),
            "--invert-col-repair" => invert_col_repair = Some(true),
            "--no-invert-col-repair" => invert_col_repair = Some(false),
            "--btran-cost-model" => {
                // per-call BTRAN sparse-vs-dense routing cost model (default off, math-gated).
                btran_cost_model = true;
            }
            // blocked B⁻ᵀ row-norms DSE recompute (default-ON since the Sprint-ON flip). The
            // explicit `--dse-recompute-batched` re-affirms the default (a no-op that keeps ABBA arms
            // symmetric); `--no-dse-recompute-batched` is the off-switch to the per-row carry — the
            // A/B seam a future ratio re-measure needs (default-flip-drift-trap-16: a no-flag binary
            // IS the new default, so the carry arm MUST pass the explicit off-switch).
            "--dse-recompute-batched" => {
                dse_recompute_batched = true;
                dse_explicit = true; // an explicit pin always wins over the predictor
            }
            "--no-dse-recompute-batched" => {
                dse_recompute_batched = false;
                dse_explicit = true; // an explicit pin always wins over the predictor
            }
            // per-instance routing of the knob above by the fitted tree. Either form is an
            // EXPLICIT pin (`Some(_)`) that outranks the compiled default; with no flag the unit is
            // unset and takes that default. `--no-adaptive-dse-batch` is also the off-switch a
            // future flip's A-arm needs (default-flip-drift-trap-16).
            "--adaptive-dse-batch" => adaptive_dse_batch = Some(true),
            "--no-adaptive-dse-batch" => adaptive_dse_batch = Some(false),
            // the same tri-state shape for the refactorize-clock route.
            "--adaptive-refactor-clock" => adaptive_refactor_clock = Some(true),
            "--no-adaptive-refactor-clock" => adaptive_refactor_clock = Some(false),
            // and for the dual-pricer route (`compound`). While the tree is the placeholder,
            // arming it is a no-op — it answers the hard compound (the carry pricer) for every model.
            "--adaptive-compound" => adaptive_compound = Some(true),
            "--no-adaptive-compound" => adaptive_compound = Some(false),
            "--adaptive-dualize" => adaptive_dualize = Some(true),
            "--no-adaptive-dualize" => adaptive_dualize = Some(false),
            "--adaptive-ft-chain" => adaptive_ft_chain = Some(true),
            "--no-adaptive-ft-chain" => adaptive_ft_chain = Some(false),
            "--dse-batch-tile" => {
                // sizing sweep: unit-RHS lanes per blocked pass (dispatched over {4,8,16,32,64}).
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dse-batch-tile needs a value (e.g. 8|16|32)");
                    return ExitCode::FAILURE;
                };
                match value.parse::<usize>() {
                    Ok(n) if n > 0 => dse_batch_tile = Some(n),
                    _ => {
                        eprintln!("einheit lp: --dse-batch-tile needs a positive integer");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--dualize" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dualize needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                dualize_explicit = true;
                dualize = match value {
                    "on" => true,
                    "off" => false,
                    other => {
                        eprintln!("einheit lp: unknown dualize '{other}' (want on|off)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--presolve" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve needs a value (on|off|auto)");
                    return ExitCode::FAILURE;
                };
                presolve = match value {
                    "on" => PresolveMode::On,
                    "off" => PresolveMode::Off,
                    "auto" => PresolveMode::Auto,
                    other => {
                        eprintln!("einheit lp: unknown presolve '{other}' (want on|off|auto)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--presolve-aggregator" => presolve_aggregator = true,
            "--presolve-strict" => presolve_strict = true,
            // multi-substitution-per-pass fixpoint — the aggregator pass-count lever. A
            // same-optimum semantics change when the fill-cap is active (reduction order shifts);
            // default off = the carry's one-substitution-per-pass fixpoint.
            "--presolve-multi-sub" => presolve_multi_sub = true,
            // exempt doubleton substitutions from the matrix-wide net-fill cap.
            "--presolve-doubleton-uncapped" => presolve_doubleton_uncapped = true,
            // ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default): the pre-flip carry — doubletons back under the net-fill cap.
            "--presolve-doubleton-capped" => presolve_doubleton_capped = true,
            // per-side implied-free admission for substitution pivots (+ the empty-column
            // rule); the two-sided switch is the pre-flip carry.
            "--presolve-implied-free-per-side" => presolve_implied_free_per_side = true,
            "--presolve-implied-free-two-sided" => presolve_implied_free_two_sided = true,
            // diagnostic: dump the presolved model as MPS before solving.
            "--presolve-dump" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-dump needs a path");
                    return ExitCode::FAILURE;
                };
                presolve_dump = Some(value.to_string());
            }
            // the dive replay's warm entry: the persistent handle (the carry since 2026-09-02,
            // Tempo 0.906) or the stateless `reoptimize` — the A/A control, never the default.
            "--reopt-handle" => reopt_handle = true,
            "--no-reopt-handle" => reopt_handle = false,
            // the warm child's pricer on the handle: the parent's (inherit, the carry), Devex
            // on every child, or Devex when the parent's τ regime says steepest-edge is dense.
            "--reopt-pivot-budget" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-pivot-budget needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                reopt_pivot_budget = match value {
                    "on" => true,
                    "off" => false,
                    other => {
                        eprintln!("einheit lp: unknown --reopt-pivot-budget '{other}' (on|off)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // how much of the root's pivot count the Devex child's budget is: 1.0 is one whole
            // root (what ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge) shipped), 0.0 aborts the first Devex child outright.
            "--reopt-pivot-budget-ratio" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-pivot-budget-ratio needs a value (>= 0)");
                    return ExitCode::FAILURE;
                };
                match value.parse::<f64>() {
                    Ok(r) if r.is_finite() && r >= 0.0 => reopt_pivot_budget_ratio = r,
                    _ => {
                        eprintln!(
                            "einheit lp: --reopt-pivot-budget-ratio wants a finite value >= 0, \
                             got '{value}'"
                        );
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--reopt-tau-guard" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-tau-guard needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                reopt_tau_guard = match value {
                    "on" => true,
                    "off" => false,
                    other => {
                        eprintln!("einheit lp: unknown --reopt-tau-guard '{other}' (on|off)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--primal-price-maintained" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --primal-price-maintained needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                primal_price_maintained = match value {
                    "on" => true,
                    "off" => false,
                    other => {
                        eprintln!(
                            "einheit lp: unknown --primal-price-maintained '{other}' (on|off)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--reopt-dual-steepest-edge" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-dual-steepest-edge needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                reopt_dual_steepest_edge = match value {
                    "on" => true,
                    "off" => false,
                    other => {
                        eprintln!(
                            "einheit lp: unknown --reopt-dual-steepest-edge '{other}' (on|off)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--reopt-dual-perturb" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-dual-perturb needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                reopt_dual_perturb = match value {
                    "on" => true,
                    "off" => false,
                    other => {
                        eprintln!("einheit lp: unknown --reopt-dual-perturb '{other}' (on|off)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--reopt-dual-inherit-weights" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-dual-inherit-weights needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                reopt_dual_inherit_weights = match value {
                    "on" => true,
                    "off" => false,
                    other => {
                        eprintln!(
                            "einheit lp: unknown --reopt-dual-inherit-weights '{other}' (on|off)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--reopt-dual-long-step" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-dual-long-step needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                reopt_dual_long_step = match value {
                    "on" => true,
                    "off" => false,
                    other => {
                        eprintln!("einheit lp: unknown --reopt-dual-long-step '{other}' (on|off)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--reopt-dual-form" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-dual-form needs a value (on|off|auto)");
                    return ExitCode::FAILURE;
                };
                reopt_dual_form = match value {
                    "on" => simplex::ReoptDualForm::On,
                    "off" => simplex::ReoptDualForm::Off,
                    "auto" => simplex::ReoptDualForm::Auto,
                    other => {
                        eprintln!("einheit lp: unknown --reopt-dual-form '{other}' (on|off|auto)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--reopt-edge-weight" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --reopt-edge-weight needs a value (inherit|devex|auto)");
                    return ExitCode::FAILURE;
                };
                reopt_edge_weight = match value {
                    "inherit" => simplex::ReoptEdgeWeight::Inherit,
                    "devex" => simplex::ReoptEdgeWeight::Devex,
                    "auto" => simplex::ReoptEdgeWeight::Auto,
                    other => {
                        eprintln!(
                            "einheit lp: unknown --reopt-edge-weight '{other}' (inherit|devex|auto)"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--dive" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dive needs a path");
                    return ExitCode::FAILURE;
                };
                dive_path = Some(value.to_string());
            }
            // the generalized parallel-row merge; `off` reaches the equality-only A arm.
            "--presolve-parallel-rows" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-parallel-rows needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                presolve_parallel_rows = match value {
                    v if v.eq_ignore_ascii_case("on") => Some(true),
                    v if v.eq_ignore_ascii_case("off") => Some(false),
                    _ => {
                        eprintln!("einheit lp: --presolve-parallel-rows '{value}' is not on|off");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // Duplicate-column merge (HiGHS rule 13's column half); `off` pins the carry.
            "--presolve-dup-cols" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-dup-cols needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                presolve_dup_cols = match value {
                    v if v.eq_ignore_ascii_case("on") => Some(true),
                    v if v.eq_ignore_ascii_case("off") => Some(false),
                    _ => {
                        eprintln!("einheit lp: --presolve-dup-cols '{value}' is not on|off");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // the dominated-column rule; `off` is the pre-flip carry.
            "--presolve-free-singleton" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-free-singleton needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                presolve_free_singleton = match value {
                    v if v.eq_ignore_ascii_case("on") => Some(true),
                    v if v.eq_ignore_ascii_case("off") => Some(false),
                    _ => {
                        eprintln!("einheit lp: --presolve-free-singleton '{value}' is not on|off");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--presolve-dominated-cols" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-dominated-cols needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                presolve_dominated_cols = match value {
                    v if v.eq_ignore_ascii_case("on") => Some(true),
                    v if v.eq_ignore_ascii_case("off") => Some(false),
                    _ => {
                        eprintln!("einheit lp: --presolve-dominated-cols '{value}' is not on|off");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // absorb zero-cost singleton columns into their row's bounds (the column-side
            // dual of the singleton-row fold); `off` pins the carry.
            "--presolve-absorb-slack" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-absorb-slack needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                presolve_absorb_slack = match value {
                    v if v.eq_ignore_ascii_case("on") => Some(true),
                    v if v.eq_ignore_ascii_case("off") => Some(false),
                    _ => {
                        eprintln!("einheit lp: --presolve-absorb-slack '{value}' is not on|off");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // keep propagation-derived column bounds in a separate layer (the same
            // layered structure HiGHS keeps) instead of materializing them into the model's own bounds;
            // `admit` is the shipped default since ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day), `off` the pre-flip arm. Subsumes
            // --presolve-implied-width-bar when on.
            "--presolve-implied-lone-infinite" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --presolve-implied-lone-infinite needs a value (on|off)"
                    );
                    return ExitCode::FAILURE;
                };
                presolve_implied_lone_infinite = match value {
                    "on" => Some(true),
                    "off" => Some(false),
                    other => {
                        eprintln!(
                            "einheit lp: --presolve-implied-lone-infinite '{other}' is not on|off"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--presolve-implied-layer" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --presolve-implied-layer needs a value (off|admit|full)"
                    );
                    return ExitCode::FAILURE;
                };
                presolve_implied_layer = match value {
                    v if v.eq_ignore_ascii_case("off") => Some(ImpliedLayer::Off),
                    // Layer feeds the implied-free predicate; box geometry unchanged.
                    v if v.eq_ignore_ascii_case("admit") => Some(ImpliedLayer::Admit),
                    // …and derived bounds that would box a column stay out of the model.
                    v if v.eq_ignore_ascii_case("full") => Some(ImpliedLayer::Full),
                    _ => {
                        eprintln!(
                            "einheit lp: --presolve-implied-layer '{value}' is not off|admit|full"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            // run the pin on EVERY fixpoint pass instead of only the first. The shipped
            // shape is first-pass-only, where the derivation reads exact model data; this restores
            // the fixpoint form AND re-arms the pre-registered threshold criterion with it.
            "--presolve-dual-pin-all-passes" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-dual-pin-all-passes needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                presolve_dual_pin_all_passes = match value {
                    v if v.eq_ignore_ascii_case("on") => Some(true),
                    v if v.eq_ignore_ascii_case("off") => Some(false),
                    _ => {
                        eprintln!(
                            "einheit lp: --presolve-dual-pin-all-passes '{value}' is not on|off"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            // rewrite rows whose dual is provably one-signed into equations in place, so
            // the equality-gated substitution rules acquire candidates on a model that has none
            // (80bau3b: 2227 G + 35 L, zero E). `off` pins the carry.
            // a nonbasic that cannot move imposes no dual sign condition, so the ratio it
            // contributes bounds the dual step against a wall that is not there. `on` screens the
            // class out of candidacy (HiGHS's fixed-variable exclusion); `off` pins the carry.
            "--dual-movability-screen" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --dual-movability-screen needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                dual_movability_screen = match value {
                    v if v.eq_ignore_ascii_case("on") => true,
                    v if v.eq_ignore_ascii_case("off") => false,
                    _ => {
                        eprintln!("einheit lp: --dual-movability-screen '{value}' is not on|off");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--presolve-dual-pin" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-dual-pin needs a value (on|off)");
                    return ExitCode::FAILURE;
                };
                presolve_dual_pin = match value {
                    v if v.eq_ignore_ascii_case("on") => Some(true),
                    v if v.eq_ignore_ascii_case("off") => Some(false),
                    _ => {
                        eprintln!("einheit lp: --presolve-dual-pin '{value}' is not on|off");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // select the multi-substitution drain scan (cursor vs the rescan carry).
            "--presolve-drain" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-drain needs a value (cursor|rescan)");
                    return ExitCode::FAILURE;
                };
                presolve_drain = match value {
                    v if v.eq_ignore_ascii_case("cursor") => Some(true),
                    v if v.eq_ignore_ascii_case("rescan") => Some(false),
                    _ => {
                        eprintln!("einheit lp: --presolve-drain '{value}' is not cursor|rescan");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // the-gate revert arm's substitution mode (multi drains the drip).
            "--presolve-revert-sub" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-revert-sub needs a value (multi|single)");
                    return ExitCode::FAILURE;
                };
                presolve_revert_sub = match value {
                    v if v.eq_ignore_ascii_case("multi") => Some(true),
                    v if v.eq_ignore_ascii_case("single") => Some(false),
                    _ => {
                        eprintln!(
                            "einheit lp: --presolve-revert-sub '{value}' is not multi|single"
                        );
                        return ExitCode::FAILURE;
                    }
                };
            }
            // the implied-bound width bar (propagation-phase materialization suppression).
            // override the eta budget (refactorize-vs-drift trade; default 200).
            "--eta-budget" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --eta-budget needs a value (eta count before forced rebuild)"
                    );
                    return ExitCode::FAILURE;
                };
                let Ok(k) = value.parse::<usize>() else {
                    eprintln!("einheit lp: --eta-budget '{value}' is not an integer");
                    return ExitCode::FAILURE;
                };
                if k == 0 {
                    eprintln!("einheit lp: --eta-budget must be >= 1");
                    return ExitCode::FAILURE;
                }
                eta_budget = Some(k);
            }
            // The adaptive long-chain resync cadence's two constants, exposed so a forge sweep can
            // vary them per solve instead of per binary. Both are fitted values owed to the forge
            // (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate)); the compiled defaults stand when the flags are absent, so an unflagged
            // run is byte-identical to the carry.
            "--xb-adaptive-quiet-fraction" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --xb-adaptive-quiet-fraction needs a value (fraction of the \
                         feasibility tolerance below which a firing counts as quiet)"
                    );
                    return ExitCode::FAILURE;
                };
                let Ok(f) = value.parse::<f64>() else {
                    eprintln!("einheit lp: --xb-adaptive-quiet-fraction '{value}' is not a number");
                    return ExitCode::FAILURE;
                };
                if !(f.is_finite() && f > 0.0) {
                    eprintln!("einheit lp: --xb-adaptive-quiet-fraction must be finite and > 0");
                    return ExitCode::FAILURE;
                }
                xb_adaptive_quiet_fraction = Some(f);
            }
            "--xb-adaptive-skip-cap" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --xb-adaptive-skip-cap needs a value (ceiling on the doubling \
                         backoff's skip run)"
                    );
                    return ExitCode::FAILURE;
                };
                let Ok(k) = value.parse::<u32>() else {
                    eprintln!("einheit lp: --xb-adaptive-skip-cap '{value}' is not an integer");
                    return ExitCode::FAILURE;
                };
                xb_adaptive_skip_cap = Some(k);
            }
            // Hyper-sparse routing thresholds, at the same shape as HiGHS's own FTRAN/BTRAN
            // switch points, but measured our reachability machinery at ~10-15x HiGHS's per-touched-nonzero
            // cost, so a break-even copied from their implementation may sit too high for ours.
            "--hyper-ftran" | "--hyper-btran" => {
                let flag = arg;
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: {flag} needs a value (result density in [0,1])");
                    return ExitCode::FAILURE;
                };
                let Ok(d) = value.parse::<f64>() else {
                    eprintln!("einheit lp: {flag} '{value}' is not a number");
                    return ExitCode::FAILURE;
                };
                if !(d.is_finite() && (0.0..=1.0).contains(&d)) {
                    eprintln!("einheit lp: {flag} must be a density in [0,1]");
                    return ExitCode::FAILURE;
                }
                if flag == "--hyper-ftran" {
                    hyper_ftran = Some(d)
                } else {
                    hyper_btran = Some(d)
                }
            }
            // rung 1 — U-row relocation growth. At the shipped `1` a relocated row claims an
            // EXACT fit, so its next append relocates again and copies the whole row; HiGHS's
            // `ur_space` reserves and doubles instead, and its UPDATE_FACTOR measures 11-42x
            // cheaper than our pivot_ftupd per call. Layout only — bit-identical results.
            // reuse the entering FTRAN's pre-U intermediate in the FT update instead of
            // recomputing L^-1 P a_q and the eta pass from the raw column.
            "--ft-spike-reuse" => {
                ft_spike_reuse = Some(true);
            }
            "--no-ft-spike-reuse" => {
                ft_spike_reuse = Some(false);
            }
            // also stash from the sparse-routed entering FTRAN. Refused at Sprint 1.0073;
            // seam retained so the question can be re-asked in one ABBA.
            "--ft-spike-reuse-sparse" => {
                ft_spike_reuse_sparse = true;
            }
            "--no-ft-spike-reuse-sparse" => {
                ft_spike_reuse_sparse = false;
            }
            // zero only the previous support instead of the whole m-length spike.
            "--ft-spike-sparse-clear" => {
                ft_spike_sparse_clear = true;
            }
            "--no-ft-spike-sparse-clear" => {
                ft_spike_sparse_clear = false;
            }
            // walk the spike's support for the bump-extent scan and the column-driven
            // injection instead of gathering every U-position.
            "--ft-spike-scan-sparse" => {
                ft_spike_scan_sparse = true;
            }
            "--no-ft-spike-scan-sparse" => {
                ft_spike_scan_sparse = false;
            }
            // rebuild u_col_adj at FT-update entry when stale, so the column-driven
            // above-window path is taken instead of the row-driven rewrite.
            "--adj-warm-on-cold" => {
                adj_warm_on_cold = true;
            }
            "--no-adj-warm-on-cold" => {
                adj_warm_on_cold = false;
            }
            // write only the above-window rows that actually change.
            "--abover-touched-only" => {
                abover_touched_only = true;
            }
            "--no-abover-touched-only" => {
                abover_touched_only = false;
            }
            // / ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry): route the BFRT bound-flip FTRAN sparsely instead of forcing a dense
            // O(m) solve. Default ON since the promotion; `--no-` restores the dense A arm.
            "--bfrt-flip-sparse" => {
                bfrt_flip_sparse = true;
            }
            "--no-bfrt-flip-sparse" => {
                bfrt_flip_sparse = false;
            }
            // DSE weight sweep visits the entering column support, not 0..m.
            "--dse-sweep-sparse" => {
                dse_sweep_sparse = true;
            }
            "--no-dse-sweep-sparse" => {
                dse_sweep_sparse = false;
            }
            // Row-wise accumulate PRICE (the same row-wise PRICE shape HiGHS runs; column sweep only above 0.75).
            "--price-accumulate" => price_accumulate = true,
            "--no-price-accumulate" => price_accumulate = false,
            // the consumption guard's ratio. A decline invalidates the column adjacency and
            // forces the next update onto the `abover` scan (1.9-4.6% of wall).
            "--adj-guard-num" | "--adj-guard-den" => {
                let flag = arg;
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: {flag} needs a positive integer");
                    return ExitCode::FAILURE;
                };
                let Ok(v) = value.parse::<usize>() else {
                    eprintln!("einheit lp: {flag} '{value}' is not an integer");
                    return ExitCode::FAILURE;
                };
                if v == 0 {
                    eprintln!("einheit lp: {flag} must be >= 1");
                    return ExitCode::FAILURE;
                }
                if flag == "--adj-guard-num" {
                    adj_guard_num = Some(v)
                } else {
                    adj_guard_den = Some(v)
                }
            }
            "--u-row-growth" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --u-row-growth needs an integer factor in [1,8]");
                    return ExitCode::FAILURE;
                };
                let Ok(g) = value.parse::<u32>() else {
                    eprintln!("einheit lp: --u-row-growth '{value}' is not an integer");
                    return ExitCode::FAILURE;
                };
                if !(1..=8).contains(&g) {
                    eprintln!("einheit lp: --u-row-growth must be in [1,8]");
                    return ExitCode::FAILURE;
                }
                u_row_growth = Some(g);
            }
            // x_B resync cadence seams. The guard calls `recompute_basic_values` — an O(nnz(A))
            // nonbasic sweep plus a dense FTRAN — on the last `margin` pivots of every eta chain,
            // and every 64 pivots otherwise. With the compiled 50/200 pair that is 25% of all
            // pivots and 6-14% of wall on the Cruise heavies (2026-08-02 cost anatomy). `0` disarms
            // the margin window (the periodic resync and the post-refactorize one still run).
            "--xb-resync-margin" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --xb-resync-margin needs a value (pivots before the budget)"
                    );
                    return ExitCode::FAILURE;
                };
                let Ok(k) = value.parse::<usize>() else {
                    eprintln!(
                        "einheit lp: --xb-resync-margin '{value}' is not a non-negative integer"
                    );
                    return ExitCode::FAILURE;
                };
                xb_resync_margin = Some(k);
            }
            // The sibling cadence seam: the periodic short-chain resync period (compiled 64).
            // `0` disables the periodic path (margin window + refactorize recomputes remain).
            // fire the long-chain guard on the drift its last firing replaced instead of on
            // position in the eta window; default-off race arm.
            "--xb-resync-adaptive" => xb_resync_adaptive = true,
            "--no-xb-resync-adaptive" => xb_resync_adaptive = false,
            // the periodic resync fires on the drift its last firing replaced — ADR 0091 (the long-chain x_B guard fires on measured drift)'s rule
            // on the second trigger; default-off race arm.
            "--xb-periodic-adaptive" => xb_periodic_adaptive = true,
            "--no-xb-periodic-adaptive" => xb_periodic_adaptive = false,
            "--xb-resync-period" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --xb-resync-period requires a value");
                    return ExitCode::FAILURE;
                };
                let Ok(k) = value.parse::<u64>() else {
                    eprintln!(
                        "einheit lp: --xb-resync-period '{value}' is not a non-negative integer"
                    );
                    return ExitCode::FAILURE;
                };
                xb_resync_period = Some(k);
            }
            // INVERT-backend selection (gate wiring: the B arm of the kernel ABBA). Chains
            // `SparseLu::invert_backend` per constructed basis — no process-wide env, so presolve
            // resizing and multi-solve paths all carry the selected kernel. Validated eagerly; a
            // typo must fail the run, never silently solve on the carry.
            "--factorize-backend" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --factorize-backend needs a value (bump|markowitz|flat_csc)"
                    );
                    return ExitCode::FAILURE;
                };
                if SparseLu::new(1).invert_backend(value).is_none() {
                    eprintln!(
                        "einheit lp: --factorize-backend '{value}' is not a known backend \
                         (bump|markowitz|flat_csc)"
                    );
                    return ExitCode::FAILURE;
                }
                factorize_backend = Some(value.to_string());
            }
            // override the synthetic-clock refactorize trigger (eta-nnz > α × base fill;
            // compiled default α=2, ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)). `off` disarms to the pre-count-only carry.
            "--refactor-clock" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --refactor-clock needs a value (alpha ratio, or `off`)");
                    return ExitCode::FAILURE;
                };
                if value.eq_ignore_ascii_case("off") {
                    refactor_clock = Some(None);
                } else {
                    let Ok(alpha) = value.parse::<f64>() else {
                        eprintln!(
                            "einheit lp: --refactor-clock '{value}' is not a number or `off`"
                        );
                        return ExitCode::FAILURE;
                    };
                    if !(alpha.is_finite() && alpha > 0.0) {
                        eprintln!("einheit lp: --refactor-clock must be positive and finite");
                        return ExitCode::FAILURE;
                    }
                    refactor_clock = Some(Some(alpha));
                }
            }
            "--presolve-implied-width-bar" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-implied-width-bar needs a value (box width)");
                    return ExitCode::FAILURE;
                };
                let Ok(bar) = value.parse::<f64>() else {
                    eprintln!("einheit lp: --presolve-implied-width-bar '{value}' is not a number");
                    return ExitCode::FAILURE;
                };
                if !(bar.is_finite() && bar > 0.0) {
                    eprintln!(
                        "einheit lp: --presolve-implied-width-bar must be positive and finite"
                    );
                    return ExitCode::FAILURE;
                }
                presolve_implied_width_bar = Some(bar);
            }
            // per-instance aggregator gate — retired from `shipped()` by ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day); passing
            // the flag re-engages the machinery. `--presolve-agg-gate F` keeps the aggregator only
            // where its TOTAL row-reduction fraction ≥ F (F in [0, 1], e.g. 0.20); below F the
            // instance reverts to the carry-strict result. Read off the aggressive pass alone so a
            // KEEP cashes its full win with no second presolve. Only active with the aggregator.
            "--presolve-agg-gate" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --presolve-agg-gate needs a value (row-reduction fraction in [0, 1])"
                    );
                    return ExitCode::FAILURE;
                };
                let Ok(frac) = value.parse::<f64>() else {
                    eprintln!("einheit lp: --presolve-agg-gate '{value}' is not a number");
                    return ExitCode::FAILURE;
                };
                if !(0.0..=1.0).contains(&frac) {
                    eprintln!(
                        "einheit lp: --presolve-agg-gate '{value}' out of range (want a fraction in [0, 1])"
                    );
                    return ExitCode::FAILURE;
                }
                presolve_agg_gate = Some(frac);
            }
            // aggregator fill-cap lever. `--presolve-fill-cap N` sets the net fill cap (HiGHS
            // ships 10); `--presolve-row-fill N` the per-row cap (defaults to 4·cap when unset).
            // Either flag implies the aggregator.
            "--presolve-fill-cap" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --presolve-fill-cap needs a value (net new-nonzero cap)"
                    );
                    return ExitCode::FAILURE;
                };
                let Ok(cap) = value.parse::<isize>() else {
                    eprintln!("einheit lp: --presolve-fill-cap '{value}' is not an integer");
                    return ExitCode::FAILURE;
                };
                let (_, row) = presolve_fill.unwrap_or((cap, (cap.max(0) as usize) * 4));
                presolve_fill = Some((cap, row));
                presolve_aggregator = true;
            }
            "--presolve-row-fill" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --presolve-row-fill needs a value (per-row fill cap)");
                    return ExitCode::FAILURE;
                };
                let Ok(row) = value.parse::<usize>() else {
                    eprintln!(
                        "einheit lp: --presolve-row-fill '{value}' is not a non-negative integer"
                    );
                    return ExitCode::FAILURE;
                };
                let (cap, _) = presolve_fill.unwrap_or((10, row));
                presolve_fill = Some((cap, row));
                presolve_aggregator = true;
            }
            "--stats" => stats = true,
            "--fingerprint" => fingerprint = true, // cross-binary behavior fingerprint
            "--solution" => solution = true, // like `einheit mip --solution`: the primal point, NAME-keyed
            // guard rails: iteration / wall-time caps. Exceeding either exits with
            // `Model status: Iteration limit` (a resource-cap exit, never a false status).
            "--max-iters" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --max-iters needs a value (positive iteration count)");
                    return ExitCode::FAILURE;
                };
                max_iters = match value.parse::<u64>() {
                    Ok(n) if n >= 1 => Some(n),
                    _ => {
                        eprintln!("einheit lp: --max-iters wants a positive integer");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--time-limit" => {
                let Some(value) = args.next() else {
                    eprintln!("einheit lp: --time-limit needs a value (wall seconds)");
                    return ExitCode::FAILURE;
                };
                time_limit = match value.parse::<f64>() {
                    Ok(s) if s > 0.0 && s.is_finite() => Some(s),
                    _ => {
                        eprintln!("einheit lp: --time-limit wants a positive number of seconds");
                        return ExitCode::FAILURE;
                    }
                };
            }
            // Measurement seam for Part 2 (markowitz-candidate-limit): cap the bucketed
            // Markowitz pivot search's candidates (8 = the math-signed HiGHS form, opt-in until
            // the-class fix), or pin `exact` — the default exhaustive-equivalent order.
            "--markowitz-limit" => {
                let Some(value) = args.next() else {
                    eprintln!(
                        "einheit lp: --markowitz-limit needs a value (candidate count, or 'exact')"
                    );
                    return ExitCode::FAILURE;
                };
                markowitz_limit = match value {
                    "exact" => Some(None),
                    _ => match value.parse::<usize>() {
                        Ok(n) if n >= 1 => Some(Some(n)),
                        _ => {
                            eprintln!(
                                "einheit lp: --markowitz-limit wants a positive integer or 'exact'"
                            );
                            return ExitCode::FAILURE;
                        }
                    },
                };
            }
            // An unrecognized `-…` is a bad FLAG, never the instance. (Before it fell into
            // the positional arm and became the path, so `--typo` surfaced as "cannot read --typo"
            // — and under auto-detection it would fight the front-end's own path scan.)
            other if other.starts_with('-') => {
                eprintln!("einheit lp: unknown flag '{other}'");
                return ExitCode::FAILURE;
            }
            _ if path.is_none() => path = Some(arg),
            other => {
                eprintln!("einheit lp: unexpected argument '{other}'");
                return ExitCode::FAILURE;
            }
        }
    }
    let Some(path) = path else {
        eprintln!(
            "usage: einheit lp <instance.mps|instance.lp> [--mps-format free|fixed|auto] [--pricer devex|dantzig] [--driver primal|dual] [--start-crash] [--node-shape-select] [--no-slipstream] [--slipstream-force] [--xfold-sparse] [--chuzr-sweep gather|maintained] [--no-chuzr-cutoff-list] [--no-chuzr-list-lean] [--no-solve-mark-walk] [--no-solve-reach-in-place] [--no-invert-single-pass] [--no-invert-persist] [--no-invert-col-repair] [--no-dense-solve-lean] [--dse-abandon] [--dse-exact-on-accept] [--price-accumulate] [--adaptive-dse-batch] [--adaptive-refactor-clock] [--adaptive-compound] [--adaptive-ft-chain] [--edge-weight dantzig|steepest|devex] [--dual-phase1 costshift|boundflip] [--phase1-strategy conservative|adaptive] [--dual-perturb] [--dual-perturb-bound-flip] [--dual-perturb-before-phase1] [--dual-perturb-warm-entry] [--dual-perturb-scope nonbasic|all] [--dual-perturb-multiplier F] [--dual-small-pivot-rel F|off] [--dual-crossing-cap] [--bfrt-g1-absorb-skip] [--no-dual-absorb-crossings] [--dual-absorb-gate always|storm] [--dual-absorb-once] [--dual-absorb-bounded] [--no-costshift-dual-strip] [--no-primal-fixed-screen] [--presolve on|off|auto] [--presolve-aggregator] [--presolve-fill-cap N] [--presolve-row-fill N] [--presolve-agg-gate F] [--presolve-doubleton-uncapped] [--presolve-doubleton-capped] [--presolve-implied-free-per-side] [--presolve-implied-free-two-sided] [--presolve-dominated-cols on|off] [--presolve-free-singleton on|off] [--presolve-drain cursor|rescan] [--presolve-revert-sub multi|single] [--presolve-parallel-rows on|off] [--presolve-implied-width-bar W] [--presolve-implied-layer off|admit|full] [--presolve-implied-lone-infinite on|off] [--dual-movability-screen on|off] [--presolve-dual-pin on|off] [--presolve-dual-pin-all-passes on|off] [--presolve-strict] [--presolve-dump PATH] [--markowitz-limit N|exact] [--eta-budget K] [--xb-resync-adaptive] [--xb-periodic-adaptive] [--xb-adaptive-quiet-fraction F] [--xb-adaptive-skip-cap N] [--factorize-backend bump|markowitz|flat_csc] [--refactor-clock A|off] [--dse-sustain-min-rows N] [--max-iters N] [--time-limit SECS] [--dive PATH] [--no-reopt-handle] [--reopt-edge-weight inherit|devex|auto] [--reopt-pivot-budget on|off] [--reopt-pivot-budget-ratio F] [--reopt-tau-guard on|off] [--stats] [--fingerprint] [--solution]"
        );
        return ExitCode::FAILURE;
    };

    // the consumption-aware guard is inert without the column-driven delete it is tuned for
    // (its FT-commit branch requires `ft_update_column_u`). Reject the orphan form LOUDLY rather than
    // swallowing it — a silently-inert flag would let a future ABBA pass the guard alone and measure
    // carry-vs-carry ≈ 1.00× (the flag-pinning trap). Both-on or both-off (or `--adj-guard-consumption`
    // with `--ft-update-column-u`, or Commit-B-alone via `--no-adj-guard-consumption`) are all valid.
    if adj_guard_consumption && !ft_update_column_u {
        eprintln!(
            "einheit lp: --adj-guard-consumption requires --ft-update-column-u — the relaxed patch \
             guard is tuned for that every-update consumer and is inert without it; pass both, or \
             neither, or add --no-adj-guard-consumption for Commit-B-alone"
        );
        return ExitCode::FAILURE;
    }
    // same flag-pinning rule for the anchored store — its payoff IS keeping the
    // column-driven above-window pass warm, so `--u-anchor --no-ft-update-column-u` would run the
    // anchored labels with none of the mechanism they exist to serve and read ≈ 1.00×.
    //
    // NOTE since the flip: `u_anchor` is now default-ON, so `--no-ft-update-column-u` alone orphans
    // it and lands here. That is deliberate and mirrors `--adj-guard-consumption`, which has been
    // default-ON with the same shape since ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default) — the pre-carry escape hatch simply grows
    // one flag, and the message names it rather than leaving the user to guess.
    if u_anchor && !ft_update_column_u {
        eprintln!(
            "einheit lp: --u-anchor requires --ft-update-column-u — the anchored store's whole \
             payoff is the column-driven above-window pass it keeps warm. It is default-ON, so \
             the full pre-carry is \
             `--no-ft-update-column-u --no-adj-guard-consumption --no-u-anchor`"
        );
        return ExitCode::FAILURE;
    }

    // Auto-detection already read this instance — reuse that parse rather than paying for a second
    // one. Anything else (an explicit subcommand, or a path this parser resolved differently) loads
    // here; `super::load` owns the by-extension format routing both modes share.
    // setup attribution (feature `iter-profile`): the parse's own wall, printed once —
    // beside the construct/first-factorize timers in einheit-lp. Compiles out of default release.
    #[cfg(feature = "iter-profile")]
    let sp_parse = std::time::Instant::now();
    let lp = match preloaded {
        Some((detected, model)) if detected == path => model,
        _ => match super::mps_format_from_args(argv).and_then(|f| super::load_with(path, f)) {
            Ok(model) => model,
            Err(e) => {
                eprintln!("einheit lp: {e}");
                return ExitCode::FAILURE;
            }
        },
    };
    #[cfg(feature = "iter-profile")]
    eprintln!(
        "setup-profile: parse_nanos={}",
        sp_parse.elapsed().as_nanos()
    );

    println!("Running einheit-lp {VERSION}");
    // an explicit `--[no-]dse-recompute-batched` pins the routed knob itself, which outranks
    // the per-unit flag — so the route stands down as an explicit `Some(false)`, not as "unset"
    // (which would hand the decision straight back to the compiled default).
    if dse_explicit {
        adaptive_dse_batch = Some(false);
    }
    // likewise, an explicit `--refactor-clock A|off` pins the routed knob itself and
    // outranks the per-unit flag.
    if refactor_clock.is_some() {
        adaptive_refactor_clock = Some(false);
    }
    // likewise, an explicit `--edge-weight` pins the pricer the `compound` route would
    // choose, so the route stands down. `Some(false)` — an EXPLICIT stand-down — not `None`, which
    // would hand the decision straight back to `COMPOUND_DEFAULT` and let a future default flip
    // silently override the flag the user typed.
    if edge_weight_explicit {
        adaptive_compound = Some(false);
    }
    // likewise, an explicit `--dualize` pins the form the dualize route would choose.
    if dualize_explicit {
        adaptive_dualize = Some(false);
    }
    // A dualized root has no primal basis to warm-start from (a bound change on the primal is an
    // objective change on the dual): the dive path is the dualizer's second increment, so until
    // it exists `--dualize on` is refused with `--dive` and the dualize route stands down on
    // every dive run — the node leg measures the carry.
    if dive_path.is_some() {
        if dualize {
            eprintln!(
                "einheit lp: --dive cannot run on the dual form (--dualize on): a dualized root \
                 carries no primal basis to warm-start the children from"
            );
            return ExitCode::FAILURE;
        }
        adaptive_dualize = Some(false);
    }
    // the route cannot be armed on the placeholder tree: nothing fitted decides there.
    if adaptive_dualize == Some(true) && !einheit_lp::adaptive::instance::DUALIZE_FITTED {
        eprintln!(
            "einheit lp: --adaptive-dualize: the dualize tree is the pre-fit placeholder \
             (DUALIZE_FITTED is false); fit it first"
        );
        return ExitCode::FAILURE;
    }
    // likewise, an explicit `--refactor-clock` or `--ft-scheme` pins a knob the FT-chain route
    // would decide, so that route stands down — `Some(false)`, an explicit stand-down, for the
    // same reason as above.
    if refactor_clock.is_some() || ft_scheme_explicit {
        adaptive_ft_chain = Some(false);
    }
    // inc6: likewise, naming a slipstream member knob directly (`--chuzr-set`,
    // `--xfold-sparse`, or either negation) pins what the route would decide, so the route stands
    // down and the argv's members are what run. `--slipstream-force` is the same intent spelled as
    // one flag, and disarms it in its own arm.
    if member_pinned {
        slipstream_route = false;
    }
    let defaults = simplex::Options::default();
    let opts = simplex::Options {
        bfrt_flip_sparse,
        dse_sweep_sparse,
        price_accumulate,
        driver,
        edge_weight,
        reopt_edge_weight,
        primal_price_maintained,
        reopt_dual_form,
        reopt_dual_long_step,
        reopt_dual_inherit_weights,
        reopt_dual_perturb,
        reopt_dual_steepest_edge,
        reopt_pivot_budget,
        reopt_pivot_budget_ratio,
        reopt_tau_guard,
        dual_phase1,
        phase1_strategy,
        // Pluggability Phase 1: the dual tuning levers nest into the dual driver's strategy
        // configs. The CLI is the runtime facade — it parses the flags into local vars, then composes
        // them into the typed config here (§4.1 of the pluggability plan).
        dual: simplex::DualConfig {
            dse: simplex::DseConfig {
                recompute_interval: dual_dse_recompute_interval,
                smart_refresh: dual_dse_smart_refresh,
                sustain: dual_dse_sustain,
                accept_ratio: dual_dse_accept_ratio,
                divergence_max: dual_dse_divergence_max,
                max_rechoose_per_m: dual_dse_max_rechoose_per_m,
                sustain_min_rows: dual_dse_sustain_min_rows,
                abandon: dse_abandon,
                exact_on_accept: dse_exact_on_accept,
            },
            ratio: simplex::DualRatioConfig {
                bound_flip: bound_flip_ratio,
                pivot_growth: dual_pivot_growth,
                movability_screen: dual_movability_screen,
                small_pivot_rel: dual_small_pivot_rel,
                crossing_cap: dual_crossing_cap,
                g1_absorb_skip: bfrt_g1_absorb_skip,
            },
            positive_edge: simplex::PositiveEdgeConfig {
                enabled: dual_positive_edge,
                psi: dual_positive_edge_psi,
            },
            perturb: dual_perturb,
            perturb_bound_flip: dual_perturb_bound_flip,
            perturb_before_phase1: dual_perturb_before_phase1,
            perturb_warm_at_entry: dual_perturb_warm_at_entry,
            perturb_scope: dual_perturb_scope,
            perturb_multiplier: dual_perturb_multiplier,
            absorb_crossings: dual_absorb_crossings,
            absorb_gate: dual_absorb_gate,
            absorb_once: dual_absorb_once,
            absorb_bounded: dual_absorb_bounded,
            absorb_collect_sparse: dual_absorb_collect_sparse,
        },
        u_back_colscatter,
        ft_scheme_append,
        ft_scheme_packed,
        ft_update_column_u,
        adj_guard_consumption,
        u_anchor,
        ft_shift_rides_elim,
        chuzr_set,
        chuzr_cutoff_list,
        chuzr_list_lean,
        chuzr_sweep,
        phase1_stall_budget,
        phase1_seat_resync,
        phase1_pace_check,
        phase1_pace_peak_arming,
        phase1_route_shift_share,
        costshift_dual_strip,
        primal_fixed_screen,
        xfold_sparse,
        ftran_col_routing,
        col_obs_sampled,
        drift_check_alpha,
        pivot_threshold_escalation,
        scale,
        start_crash,
        node_shape_select,
        xb_resync_margin,
        xb_resync_period,
        xb_resync_adaptive,
        xb_periodic_adaptive,
        xb_adaptive_quiet_fraction,
        xb_adaptive_skip_cap,
        adaptive_dse_batch,
        adaptive_refactor_clock,
        adaptive_compound,
        adaptive_dualize,
        adaptive_ft_chain,
        slipstream_route,
        // guard rails — CLI caps over the library defaults (1M iters, no time limit).
        max_iters: max_iters.unwrap_or(defaults.max_iters),
        time_limit,
        ..defaults
    };

    // The solve_fn is the pricer-dispatched inner solver. Both pricers run on the default
    // sparse-LU basis (ADR 0002 (Pluggable strategies)); only the entering rule varies. `opts.driver` (primal/dual)
    // composes with either pricer through the shared `solve_with*` path.
    // inc2: decide the node-shape route on the **RAW** (pre-presolve) model — its network
    // character predicts the crash win even after presolve reshapes the matrix (a post-presolve scan
    // mispredicts: collapses ic97's 2-entry columns, yet its crash still wins). Build the
    // effective opts once (primal + start-crash on the crash route); the crash still RUNS on the
    // reduced model. `node_route` is `None` when the selector is disarmed, so `eff_opts` == `opts`
    // and the path is byte-identical. `shape_metrics` are the raw-model signals for `--stats`.
    let node_route = node_shape_select.then(|| simplex::node_shape_route(&lp));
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

    // The pricer-dispatched inner solve for one (already presolved, maybe scaled) model. Sizes its
    // own basis from the model it is handed (presolve choke-point contract).
    let inner_solve = |model: &Lp| -> Solution {
        // the basis honors --markowitz-limit (exact bucketed default, cap opt-in; ADR 0002 (Pluggable strategies)).
        let basis = match markowitz_limit {
            Some(Some(n)) => SparseLu::with_search_limit(model.num_rows(), n),
            Some(None) => SparseLu::with_exact_search(model.num_rows()),
            None => SparseLu::new(model.num_rows()),
        };
        // the eta-budget override chains AFTER construction so the no-flag path is untouched.
        let basis = match eta_budget {
            Some(k) => basis.eta_budget(k),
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
            (n, d) => basis.adj_guard_ratio(n.unwrap_or(7), d.unwrap_or(5)),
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
        // `--no-dse-recompute-batched` sets `dse_recompute_batched=false` → the per-row BTRAN carry.
        basis.set_dse_recompute_batched(dse_recompute_batched);
        if let Some(lanes) = dse_batch_tile {
            basis.set_dse_batch_tile(lanes);
        }
        // `eff_opts` already carries the inc2 routing decision (computed on the RAW model
        // above — its network character predicts the crash win even after presolve reshapes it).
        match pricer {
            "dantzig" => simplex::solve_with_pricing(model, &eff_opts, basis, Dantzig),
            _ => simplex::solve_with_pricing(model, &eff_opts, basis, Devex::new()),
        }
    };
    // /: when `--scale` is on, scale the (presolved) model with the geometric-mean scaler
    // before the inner solve and unscale the primal on return — composing through the `solve_scaled`
    // choke point so the scaler no-ops (no clone) on an already-balanced model. Off by default → the
    // inner solve runs on the raw model, byte-for-byte the shipped path.
    let solve_fn = |model: &Lp| -> Solution {
        if scale {
            // Borrow `inner_solve` (a fresh `FnOnce` per call) so `solve_fn` stays `Fn`.
            simplex::solve_scaled(model, &GeometricMean::default(), |m| inner_solve(m))
        } else {
            inner_solve(model)
        }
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
                    "einheit lp: --dive requires --presolve off (a node re-solve owns the model space)"
                );
                return ExitCode::FAILURE;
            }
            if opts.driver != simplex::Driver::Dual {
                eprintln!(
                    "einheit lp: --dive requires --driver dual (the warm-start entry is the dual's)"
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
    let t0 = Instant::now();
    let presolver = PresolveFlags {
        strict: presolve_strict,
        fill: presolve_fill,
        aggregator: presolve_aggregator,
        multi_sub: presolve_multi_sub,
        agg_gate: presolve_agg_gate,
        doubleton_uncapped: presolve_doubleton_uncapped,
        doubleton_capped: presolve_doubleton_capped,
        implied_free_per_side: presolve_implied_free_per_side,
        implied_free_two_sided: presolve_implied_free_two_sided,
        implied_width_bar: presolve_implied_width_bar,
        drain: presolve_drain,
        revert_sub: presolve_revert_sub,
        parallel_rows: presolve_parallel_rows,
        dup_cols: presolve_dup_cols,
        absorb_slack: presolve_absorb_slack,
        dominated_cols: presolve_dominated_cols,
        free_singleton: presolve_free_singleton,
        implied_layer: presolve_implied_layer,
        implied_lone_infinite: presolve_implied_lone_infinite,
        dual_pin: presolve_dual_pin,
        dual_pin_all_passes: presolve_dual_pin_all_passes,
    }
    .build();
    // the structure scan below is measurement OUTPUT, so its cost is timed and subtracted
    // from the reported wall. It runs on every arm equally, but adding a constant to all arms
    // compresses their ratios toward 1 and would push real wins into the labeler's don't-care
    // band — the clock a training row is labeled on must measure the solve, not the reporting.
    let mut stats_scan_cost = std::time::Duration::ZERO;
    let mut dims: Option<einheit_lp::adaptive::instance::ModelDims> = None;
    let (mut sol, presolve_stats, solve_dims) = if presolve_enabled {
        // Presolve on — run the (possibly aggregator) presolver explicitly so the footprint can be
        // captured under --stats and so --presolve-aggregator can select the longer substitution
        // (solve_with_presolve always uses DefaultPresolve::default, doubletons only).
        let result = presolver.presolve(&lp);
        if let Some(path) = presolve_dump.as_deref() {
            // the reduced model, exactly as the simplex will see it (names carried through).
            if let Err(e) = std::fs::write(path, einheit_lp::mps::write_mps(&result.model)) {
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
                // coordinates its corpus was measured in — unless an explicit `--dualize` pin
                // already decided. Only a routed solve pays the dimension scan before the solve;
                // the carry path touches nothing until after it (below).
                let routed = (!dualize && adaptive_dualize.unwrap_or(DUALIZE_DEFAULT)).then(|| {
                    einheit_lp::adaptive::instance::dualize(
                        &einheit_lp::adaptive::instance::ModelDims::of(&result.model),
                    )
                });
                let to_dual = dualize || matches!(routed, Some(DualizeRoute::Dual));
                let mut s = if to_dual {
                    simplex::solve_dualized(&result.model, solve_fn)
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
                dims = stats.then(|| einheit_lp::adaptive::instance::ModelDims::of(&result.model));
                stats_scan_cost += scan.elapsed();
                s
            }
        };
        (sol, ps, dims)
    } else {
        // Presolve off — solve the original model directly, so IT is the solve-time model, and
        // the dualize route reads it as such.
        let routed = (!dualize && adaptive_dualize.unwrap_or(DUALIZE_DEFAULT)).then(|| {
            einheit_lp::adaptive::instance::dualize(&einheit_lp::adaptive::instance::ModelDims::of(
                &lp,
            ))
        });
        let mut sol = if dualize || matches!(routed, Some(DualizeRoute::Dual)) {
            simplex::solve_dualized(&lp, solve_fn)
        } else {
            simplex::solve_with_presolve(&lp, false, solve_fn)
        };
        sol.adaptive_dualize = routed;
        let scan = std::time::Instant::now();
        dims = stats.then(|| einheit_lp::adaptive::instance::ModelDims::of(&lp));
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
    // `Iteration limit` is the wire status for four different endings — the iteration cap,
    // the wall deadline, an unrepairable singular basis, and the early-abandon. The status
    // line names WHICH, so a numerical give-up is never read as a spent budget. The wire status
    // itself is unchanged (einheit-py documents exactly four values and the harness buckets on it).
    if sol.status == Status::IterationLimit {
        println!("Model status: {status} ({})", sol.stop_reason.describe());
    } else {
        println!("Model status: {status}");
    }
    if sol.status == Status::Optimal {
        println!("Objective value: {:.12}", sol.objective);
    }
    println!("Simplex iterations: {}", sol.iters);

    // --fingerprint: the full behavior fingerprint on stdout, so a cross-binary gate
    // (the benchmark harness's campaign gate) can compare a carry binary against a lever binary field-for-
    // field. The objective is pinned to the BIT (to_bits) — a 12-decimal print would miss a
    // last-ulp SIMD reassociation, exactly the perf-brick drift the byte-identity arm must catch —
    // and the vertex / basis are FNV-1a hashed via `einheit_lp::fingerprint`, the *same* hashing
    // the in-crate gate uses (tied bit-for-bit in `tests/fingerprint_fnv.rs`). Emitted
    // independently of --stats, distinct `fp.` namespace with the `=` separator so it never
    // collides with the `Key: value` report lines or the `stats.*` keys. Meant for `--presolve
    // off`: under presolve the reported `x` is post-solved (original coords) while `basic_vars` is
    // the reduced basis, so the pair is only coherent with presolve off (the ABBA engine config).
    // `--solution` — the returned primal point in the ORIGINAL model's space (post-postsolve),
    // one `sol.NAME=value` line per column, the same shape `einheit mip --solution` prints. The
    // point is what a correctness check reads: a status alone cannot say whether an `Optimal`
    // is feasible.
    if solution && !sol.x.is_empty() {
        for (name, v) in lp.col_names.iter().zip(&sol.x) {
            println!("sol.{name}={v}");
        }
    }
    if fingerprint {
        println!("fp.status={status}");
        println!("fp.obj_bits={}", sol.objective.to_bits());
        println!("fp.x_fnv={}", fnv1a_f64s(&sol.x));
        println!("fp.bv_fnv={}", fnv1a_usizes(&sol.basic_vars));
        println!("fp.x_len={}", sol.x.len());
        println!("fp.bv_len={}", sol.basic_vars.len());
        // scaling non-vacuity signal: whether the geometric-mean scaler would FIRE on this
        // model (a non-identity scaling), so the campaign gate's scaling arm can prove
        // `--scale` actually engaged rather than silently no-oping via the no-scale band / the
        // improvement gate — a silent no-op would trivially "preserve the optimum" and make the
        // same-optimum pass vacuous. Computed on the model handed to the solve, so it is EXACT
        // under `--presolve off` (the ABBA engine config); under presolve it is a proxy (scaling
        // runs on the reduced model). `0` whenever `--scale` is off. Only computed under the flag,
        // so it costs nothing in a normal solve.
        let scaling_applied = scale && !GeometricMean::default().compute(&lp).is_identity();
        println!("fp.scaling_applied={}", u8::from(scaling_applied));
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
        println!("stats.iters={}", sol.iters);
        // primal start-construction (crash) non-vacuity signal: how many structural columns
        // the crash seated into the starting basis. `0` unless `--driver primal --start-crash` ran
        // and the construction fired — the guard-only observable the correctness gate + the
        // node-ladder ABBA read to prove the crash engaged (a silent no-op crash would make a
        // same-optimum pass vacuous). Costs nothing in a normal solve (one usize on the Solution).
        println!("stats.crash_seated={}", sol.crash_seated);
        // whether a singular crash basis was abandoned to the all-logical start (the wedge
        // fix). `1` only when a mis-routed crash's basis factorized singular. The safety gate reads it.
        println!("stats.crash_abandoned={}", u8::from(sol.crash_abandoned));
        println!(
            "stats.warm_restart_abandoned={}",
            u8::from(sol.warm_restart_abandoned)
        );
        // increment 2: how the node-shape selector routed this solve (Off unless
        // --node-shape-select; else Carry|Crash). The non-vacuity / carry-tax observable — a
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
        // `--adaptive-dse-batch` or its compiled default, and not pinned away by an explicit knob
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
        // a `soft` solve, zero on a `hard` one unless the default-off `--dse-abandon` switch ran)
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
                    einheit_lp::adaptive::instance::DualizeRoute::Primal => "primal",
                    einheit_lp::adaptive::instance::DualizeRoute::Dual => "dual",
                }
            );
        }
        // the routed FT-chain pair, present only when the route ran — the class id, so the whole
        // stats block stays parseable as numbers; `0` IS the carry, so it is a firing canary only.
        if let Some(route) = sol.adaptive_ft_chain {
            println!("stats.adaptive.ft_chain={}", route.class_id());
        }
        println!("stats.wall_secs={wall_secs:.6}");
        println!("stats.refactorizes={}", sol.refactorizes);
        println!("stats.residual_refactorizes={}", sol.residual_refactorizes);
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
        // analysis), so a nonzero count on a `--start-crash` run flags a non-triangular construction.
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
        // `dense_routed / 8`, `--col-obs-sampled` feeds it `dense_routed`, on the same scan
        // budget — so the ratio between the two arms is the whole of what the lever changes.
        println!("stats.col_obs_feeds={}", sol.col_obs_feeds);
        // consumption-aware guard rescues (relaxed-guard patches the shipped ×3 guard would
        // have declined). The guard lives in the carry FT scheme's update with the anchored store
        // off, so this is `> 0` only under `--ft-scheme carry --no-u-anchor` (the CLI-delivery
        // canary reads it there) and `0` on a no-flag solve, where the packed scheme runs.
        println!(
            "stats.adj_guard_relaxed_patches={}",
            sol.adj_guard_relaxed_patches
        );
        // append Forrest-Tomlin-update scheme firings (0 under the carry) — the benchmark harness's
        // non-vacuity check that `--ft-scheme append` genuinely routed.
        println!("stats.append_updates={}", sol.append_updates);
        // packed FT-update scheme firings (the shipped default; 0 under `--ft-scheme carry`) —
        // the same non-vacuity check.
        println!("stats.packed_updates={}", sol.packed_updates);
        // anchored-store commits and the shifted-row append's firings: both are carry-scheme
        // mechanisms, so they read `> 0` only under `--ft-scheme carry`.
        println!("stats.anchor_updates={}", sol.anchor_updates);
        println!("stats.shift_elim_updates={}", sol.shift_elim_updates);
        println!("stats.shift_elim_entries={}", sol.shift_elim_entries);
        // set-arm CHUZR scans (0 under the carry) — the non-vacuity check that
        // --chuzr-set genuinely routed.
        println!("stats.chuzr_set_scans={}", sol.chuzr_set_scans);
        println!("stats.chuzr_list_scans={}", sol.chuzr_list_scans);
        println!("stats.chuzr_list_rebuilds={}", sol.chuzr_list_rebuilds);
        println!("stats.chuzr_list_refreshes={}", sol.chuzr_list_refreshes);
        println!(
            "stats.chuzr_list_cutoff_rebuilds={}",
            sol.chuzr_list_cutoff_rebuilds
        );
        // --chuzr-sweep maintained genuinely scanned (and how often its hoisted taboo test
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
        // members engaged (routed in, `--slipstream`, or `--slipstream-force`); `2` the arm was
        // armed and the route sent this model to the carry because it sits below member 1's
        // break-even — a carry solve that says so, which is what lets a gate tell "routed out"
        // apart from "off" without re-reading the argv.
        //
        // This value says nothing about the sparse x_B fold any more: the fold ships
        // unconditionally and outside the route, so its observable is `stats.xfold_sparse_folds`
        // below and nothing else.
        println!(
            "stats.slipstream={}",
            match (slipstream, sol.slipstream_route) {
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
        // the crossing cap's firing observable (`--dual-crossing-cap`): `0` by construction off.
        println!("stats.crossing_cap_clamps={}", sol.crossing_cap_clamps);
        println!("stats.bfrt_g1_absorb_skips={}", sol.bfrt_g1_absorb_skips); // --bfrt-g1-absorb-skip
        println!(
            "stats.crossing_cap_wide_ties={}",
            sol.crossing_cap_wide_ties
        );
        println!("stats.dualized={}", u8::from(sol.dualized));
        println!("stats.absorbed_crossings={}", sol.absorbed_crossings); // --dual-perturb-scope all: basic costs perturbed
        println!(
            "stats.absorb_sparse_candidate_walks={}",
            sol.absorb_sparse_candidate_walks
        ); // --dual-absorb-collect-sparse
        println!("stats.absorb_standing_walks={}", sol.absorb_standing_walks); // --dual-absorb-collect-sparse
        // the pivot a recompute read the flip storm at (`--dual-absorb-gate storm` arms there;
        // under `always` and the off switch it is a diagnostic), or `never`.
        println!(
            "stats.absorb_armed_at={}",
            sol.absorb_armed_at
                .map_or("never".to_string(), |n| n.to_string())
        );
        println!("stats.absorb_once_deferred={}", sol.absorb_once_deferred); // --dual-absorb-once
        println!(
            "stats.absorb_bounded_deferred={}",
            sol.absorb_bounded_deferred
        ); // --dual-absorb-bounded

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
        ); // --dense-solve-lean
        println!(
            "stats.recip_pivots={}",
            if recip_pivots { "on" } else { "off" }
        );
        // dual-side strip rounds on the cost-shift phase-1 path — the flips / re-shifts the
        // strip applied. Zero on the bound-flip carry and under --no-costshift-dual-strip.
        println!("stats.dual_strip_rounds={}", sol.dual_strip_rounds);
        println!("stats.dual_strip_flips={}", sol.dual_strip_flips);
        println!("stats.dual_strip_reshifts={}", sol.dual_strip_reshifts);
        // positive-edge: how many committed pivots the compatibility filter overrode the base DSE
        // leaving choice (0 unless --dual-positive-edge with effective psi < 1). The non-vacuity signal.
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
        // Presolve footprint — only when presolve was on (absent when --presolve off).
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
    lp: &Lp,
    root: &Solution,
    nodes: &[DiveNode],
    opts: &simplex::Options,
    reopt_handle: bool,
) {
    println!("dive.nodes={}", nodes.len());
    println!("dive.reopt_handle={}", u8::from(reopt_handle));
    let mut handle = simplex::LpReopt::new();
    // the Devex child's pivot budget is the root's own count (`--reopt-pivot-budget`).
    handle.set_root_pivots(root.iters);
    // the small-basis child's steepest-edge seed: the root's dual steepest-edge weights by row.
    if let Some(w) = &root.dse_weights {
        handle.set_root_edge_weights(w, &root.basic_vars, lp.num_cols() + lp.num_rows());
    }
    let mut resolves = 0usize;
    let (mut iters, mut refactorizes, mut wall) = (0u64, 0u64, 0.0f64);
    let mut budget_aborts = 0u64;
    let mut tau_aborts = 0u64;
    // the entry-time perturbation, summed over the re-solves: how many perturbed, and how many
    // the near-optimal gate turned down (`--dual-perturb-warm-entry` drives the second to zero).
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
                    einheit_lp::solution::ReoptForm::Primal => "primal",
                    einheit_lp::solution::ReoptForm::Dual => "dual",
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
            if let Some(wasted) = sol.reopt_tau_abort {
                // the steepest-edge child measured its τ solve unaffordable and was re-entered
                // on Devex: the discarded pivots are pooled the same way — they were spent.
                println!("dive.node.{id}.tau_abort={wasted}");
                tau_aborts += 1;
                iters += wasted;
            }
            println!("dive.node.{id}.refactorizes={}", sol.refactorizes);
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

    /// The lever-gate CLI pin: the no-flag invocation IS the shipped carry, field for
    /// field. This is the arm the library-side `shipped_default_matches_measured_b_arm` cannot
    /// see — the CLI's own mapping used to clobber the flipped `parallel_rows` default back to
    /// off, so the shipped default existed only at the library layer while every no-flag run
    /// (the standings included) measured the pre-flip carry.
    #[test]
    fn no_flag_presolver_is_the_shipped_default() {
        assert_eq!(PresolveFlags::default().build(), DefaultPresolve::shipped());
    }

    /// `off` must reach the equality-only A arm (the default-flip drift rule: an off-switch is
    /// the only route back to a pre-flip carry once a default ships ON) and must differ from the
    /// shipped default — which proves the flag is genuinely applied, not swallowed.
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

    /// **— the aggregator family AMENDS the carry, it does not replace it.**
    ///
    /// `--presolve-fill-cap` used to route through `with_aggregator_fill`, a preset that predates
    /// `shipped()` and switches `parallel_rows` / `dup_cols` / `multi_substitution` OFF. So the
    /// arm meant to loosen one cap silently measured a weaker presolve, and `CMS750_4`'s
    /// post-presolve row count went **up** — 14875 → 16377, exactly HiGHS's parallel-rows-off
    /// figure. A rule that only removes rows cannot raise a row count, and that impossibility is
    /// what caught it; the 7% wall difference alone read as a plausible fill penalty.
    #[test]
    fn a_fill_cap_override_keeps_the_rest_of_the_carry() {
        let capped = PresolveFlags {
            fill: Some((10, 10)),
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

    /// The same contract for the other three members of the family, so none of them can regress
    /// back into preset behaviour independently.
    #[test]
    fn every_aggregator_flag_amends_rather_than_replaces() {
        for (label, flags) in [
            (
                "--presolve-aggregator",
                PresolveFlags {
                    aggregator: true,
                    ..Default::default()
                },
            ),
            (
                "--presolve-multi-sub",
                PresolveFlags {
                    multi_sub: true,
                    ..Default::default()
                },
            ),
            (
                "--presolve-agg-gate",
                PresolveFlags {
                    agg_gate: Some(0.5),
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
            // `--presolve-aggregator` and `--presolve-multi-sub` restate what `shipped()` already
            // does, so they are no-ops on it; only the gate override changes anything here.
            if label == "--presolve-agg-gate" {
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
