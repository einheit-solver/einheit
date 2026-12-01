//! `einheit mip` — parse an MPS or CPLEX LP file, solve it as a MIP, print the pinned contract.
//!
//! The output contract is **binding** — QA's independent gate (the benchmark harness's MIP gate) parses
//! exactly this (do not change it without updating the gate in the same PR):
//!
//! ```text
//! status=optimal            # always: optimal|infeasible|unbounded|timelimit|nodelimit|
//!                           #         gaplimit|memlimit|unknown
//! objective=-8.0            # always: best verified incumbent (model sense), NaN when none
//! stats.nodes=17            # --stats: B&B nodes solved (root + every reoptimize)
//! stats.wall_secs=0.004     # --stats
//! stats.gap=0               # --stats: relative remaining gap (0 on optimal)
//! stats.lp_iters=245        # --stats: total simplex iterations across node LPs
//! stats.lp_dse_recomputes=9 # --stats: DSE recomputes across the node stream (either kernel)
//! stats.lp_dse_batched_recomputes=9 # --stats: the batched kernel's share (routing)
//! stats.dive_solves=0 # --stats: LP solves spent by the rounding dive (0 = off/idle)
//! stats.dual_bound=-8.0     # --stats: proven global bound (model sense)
//! stats.node_retries=0      # --stats: node LPs re-solved cold after a numerical failure
//! stats.unresolved_nodes=0  # --stats: nodes left unverifiable after a cold re-solve (no proof)
//! stats.sb_probes=0         # --stats: child LPs strong branching solved (0 unless reliability)
//! stats.sb_iters=0          # --stats: their simplex iterations (also in stats.lp_iters)
//! stats.pseudocost_table=fleet # --stats: fleet (one shared table) or racer (one per racer)
//! stats.sb_budget=off       # --stats: the strong-branching budget quotient, off without one
//! stats.sb_allowance=0.5    # --stats: the strong-branching allowance's share, off without one
//! stats.sb_budget_skips=0   # --stats: unreliable candidates the budget or allowance left unevaluated
//! stats.sb_helped_probes=0  # --stats: root child LPs solved by racers waiting for work
//! stats.racers=1            # --stats: racers that ran, the heuristics worker not counted
//! stats.heur_worker=off     # --stats: whether the heuristics queue ran on a worker thread of its own
//! stats.donations=0         # --stats: open nodes one racer handed to another
//! stats.lp_refactorizes=9   # --stats: from-scratch factorizations across root, node and strong-branching LPs
//! stats.node_handle=on      # --stats: whether node LPs ran on the persistent handle
//! stats.propagation=on      # --stats: whether domain propagation ran
//! stats.prop_root_tightenings=0 # --stats: bounds root propagation tightened
//! stats.clique_strengthening=0/0/0 # --stats: set-packing rows extended/dropped and binaries
//!                           #          fixed by clique strengthening
//! stats.prop_tightenings=0  # --stats: bounds node propagation tightened, over all nodes
//! stats.lexred_tightenings=0 # --stats: of those, bounds lexicographic reduction moved
//! stats.prop_prunes=0       # --stats: nodes propagation pruned without an LP solve
//! stats.reduced_cost_fixing=off # --stats: whether reduced-cost fixing ran
//! stats.rcf_root_tightenings=0 # --stats: columns the root LP's reduced costs bound globally
//! stats.rcf_tightenings=0   # --stats: bounds node LPs' reduced costs tightened, over all nodes
//! stats.rcf_prunes=0        # --stats: nodes reduced-cost fixing closed
//! stats.rcf_refusals=0      # --stats: LP solutions whose duals could not bound their box
//! stats.certified_bound_kept=0 # --stats: nodes the certified bound kept open past the cutoff
//! stats.certified_bound_lowered=0 # --stats: nodes whose children carry a lower certified bound
//! stats.restart_rcf_rounds=0 # --stats: root LP re-solves of the restart's repeated fixing
//! stats.heur_jobs=0         # --stats: points the heuristics queue ran
//! stats.fj_stop=not-run     # --stats: why feasibility jump ended (not-run|found|work|stopped)
//! stats.fj_moves=0          # --stats: moves feasibility jump took, over its runs
//! stats.fj_runs=0           # --stats: feasibility jump's runs, each from a new seed
//! stats.restarts=0          # --stats: times the search restarted from its root
//! stats.restart_fixed=0     # --stats: integer columns the restarts' root fixings fixed
//! stats.implied_integers=0  # --stats: continuous cost columns counted as integers
//! stats.objective_lattice=1 # --stats: spacing of the objective's values, 0 when none is known
//! stats.root_lp_bound=-9.5  # --stats: root LP objective before any cut (NaN: root not optimal)
//! stats.root_cut_bound=-8.5 # --stats: root LP objective on the relaxation the tree solved
//! stats.root_cut_rounds=2   # --stats: root cut-loop rounds whose cuts were kept (0 = off)
//! stats.root_cut_run_on_rounds=0 # --stats: of those, the rounds run after the loop's stall
//! stats.root_cuts=3         # --stats: cuts in the frozen pool (rows added to the model)
//! stats.root_cuts_gmi=1     # --stats: of those, GMI cuts (the rest are c-MIR)
//! stats.root_cuts_agg=0     # --stats: of those, c-MIR cuts over aggregated rows
//! stats.root_cuts_stalled=0 # --stats: of those, cuts a loop that ran on kept from its stall
//! stats.root_cuts_clique=0  # --stats: of those, clique cuts (mip.cuts.clique.enabled)
//! stats.root_cuts_zerohalf=0 # --stats: of those, zero-half cuts (mip.cuts.zero_half.enabled)
//! stats.root_cuts_dual_free=0 # --stats: binding cuts the freeze left out, row dual zero
//!                           #          (mip.cuts.root.freeze=dual, the default)
//! stats.root_rows_live=0    # --stats: pool rows that joined the tree to leave by age
//! stats.root_tree_early=0   # --stats: 1 when the tree started before the closed-root loop
//! stats.root_heuristics_beside=0 # --stats: 1 when the tree started before the root's heuristics
//!                           #          (mip.cuts.root.age)
//! stats.path_versions=0     # --stats: versions of the relaxation the search paths made, one
//!                           #          per set of pool rows (mip.cuts.root.path_age)
//! stats.path_rows_dropped=0 # --stats: pool rows that left a search path past their age
//! stats.path_rows_returned=0 # --stats: pool rows that came back to a path, violated
//! stats.path_full_returns=0 # --stats: of the nodes they came back at, those sent to the whole
//!                           #          pool for want of room for a new version
//! stats.clique_table=0/0/0/0/0 # --stats: the clique table's cliques/row cliques/extended/
//!                           #          dominated/largest clique (all 0 without mip.cuts.clique.enabled)
//! stats.clique_table_secs=0 # --stats: wall seconds building it took
//! stats.last_root_cut_bound=-8.5 # --stats: the last root's cut bound (after restarts, the
//!                           #          last restarted search's root; else the root's)
//! stats.last_root_cut_rounds=2 # --stats: its cut loop's kept rounds
//! stats.last_root_cuts_clique=0 # --stats: clique cuts in its pool
//! stats.last_root_cuts_zerohalf=0 # --stats: zero-half cuts in its pool
//! stats.last_clique_table=0/0/0/0/0/0/0 # --stats: its clique table's cliques/row cliques/
//!                           #          conflicts/equivalent literals/extended/dominated/largest
//! stats.cmir_f0_max=0.999   # --stats: the largest f0 a c-MIR cut may have (mip.cuts.cmir.f0_max)
//! stats.aggregation_rules=signed # --stats: the aggregation's rules (mip.cuts.aggregation.rules)
//! stats.root_cut_freeze=dual # --stats: which binding cuts the pool kept (mip.cuts.root.freeze)
//! stats.root_cut_nnz=2      # --stats: nonzeros of those cuts
//! stats.root_cut_secs=0.001 # --stats: wall seconds of the root cut loop
//! stats.root_cut_stop=tailoff # --stats: why the loop ended (nocut|tailoff|rounds|time|poolfull|
//!                           #          resolve), off when it did not run
//! stats.root_lp_secs=0.0002 # --stats: wall seconds of the root LP (the loop's effort unit)
//! stats.root_lp_iters=3     # --stats: its simplex iterations (a fix-and-propagate walk's
//!                           #          final LP may take at most as many)
//! stats.root_lp=race:dual   # --stats: the root LP's method (mip.lp.root.use; race:dual|race:ipm names the winner)
//! stats.root_ipm_iters=0    # --stats: its interior-point iterations (0 on the dual simplex)
//! stats.root_ipm=/0/0/0.000/0.000/0.000/0 # --stats: system/converged/fell back/analyze s/
//!                           #          iterate s/crossover s/crossover iterations
//! stats.memory_limit_mib=7168 # --stats: the memory limit the search ran under (0 = none known)
//! stats.tree_nodes=4120     # --stats: the most nodes the search trees held, summed over racers
//! stats.tree_chain_entries=1310 # --stats: the most bound changes the nodes' chains of own tightenings recorded
//! stats.tree_open=1880      # --stats: the most open nodes the trees held
//! stats.tree_basis_bytes=96000 # --stats: the most bytes of stored warm-start bases
//! stats.tree_bytes=371000   # --stats: the most bytes the trees held (nodes, open entries, bases)
//! stats.tree_reserved_bytes=524000 # --stats: the most bytes the trees had reserved, used or not
//! stats.spill=off          # --stats: whether racers give open nodes to the pool under memory pressure (mip.memory.spill.enabled)
//! stats.spill_nodes=0      # --stats: open nodes racers gave to the pool in batches
//! stats.spill_read_back=0  # --stats: open nodes racers took back from batches
//! stats.spill_pruned=0     # --stats: open nodes a better incumbent pruned in the pool or on taking
//! stats.spill_segments=0   # --stats: batches the pool wrote to disk
//! stats.spill_bytes=0      # --stats: bytes the pool wrote to disk
//! stats.spill_peak_nodes=0 # --stats: the most open nodes the pool held in batches at once
//! stats.spill_handed=0     # --stats: batches racers gave to the pool
//! stats.spill_refused=0    # --stats: donations the pool refused while its disk was behind
//! stats.spill_split=0      # --stats: batches split in halves because their buffer was refused
//! stats.spill_errors=0     # --stats: failed writes (kept in memory) and reads (stop at memlimit)
//! stats.presolve=on         # --stats: whether the search ran on the presolved model
//! stats.presolve_rows=233>210 # --stats: rows before>after presolve (only with mip.presolve.enabled=true)
//! stats.presolve_cols=2013>1980 # --stats: columns before>after presolve (only with mip.presolve.enabled=true)
//! stats.postsolve_rejects=0 # --stats: candidates the original model rejected once postsolved
//! stats.postsolve_repairs=0 # --stats: rejected candidates carried onto the original by a continuous re-solve
//! fp.obj_bits=13871086852301127680   # --stats: objective f64 bits, DECIMAL (LP-binary convention)
//! sol.x1=1                  # --solution: one line per variable, NAME-keyed, ORIGINAL-model space
//! ```
//!
//! `--solution-file PATH` writes the best verified incumbent to a file instead, as `.sol` text or
//! JSON (`--solution-format`), whatever ended the search. Ctrl-C under `einheit` stops the search
//! like a limit (`status=stopped`), so the result is still printed and the file still written.
//!
//! The options and the search's value settings are the table in [`flags`](crate::mip::cli::flags):
//! the parser and the settings tree read them from it, the usage line
//! ([`usage`](crate::mip::cli::usage)) is printed from it, and the docs site's reference is
//! generated from it. The command line takes the run-level options; everything that configures the
//! search is a `mip.*` setting, given in a `--config` file or with `--set KEY=VALUE`.
//!
//! The run-level options:
//!
//! - `--time-limit SECS` / `--node-limit N`: the benchmark guard rails; exceeding one exits with
//!   `status=timelimit` / `status=nodelimit` and the best verified incumbent so far — a resource
//!   cap, never a false claim.
//! - `--memory-limit MIB`: the resident memory the solve may use, in MiB. The search also stays
//!   within what the system allows — the address-space and data rlimits, the cgroup's
//!   `memory.max`, physical memory, each less an eighth in reserve — so the flag can lower the
//!   limit, never raise it; without it the system's limit applies alone. At 85 % of the limit new
//!   children stop storing a warm-start basis; at the limit the search exits with
//!   `status=memlimit` and the best verified incumbent so far instead of failing an allocation.
//!   `stats.memory_limit_mib` reports the limit it ran under.
//! - `--mip-gap FRAC`: stop once the relative gap closes to `FRAC` (e.g. `0.02`), exiting
//!   with `status=gaplimit` + the honest `stats.gap` — the native equivalent of the field's gap
//!   parameters, and deliberately NOT `optimal` (that token stays reserved for the exact proof).
//!   Default `0` = solve to the exact proof.
//!
//! The search's settings, each written `key=value` as `--set` takes it:
//!
//! - `mip.heuristics.<pump>.enabled=true|false`: run a root feasibility pump when the root LP is
//!   fractional and no incumbent exists — the no-incumbent breaker (an early verified incumbent
//!   turns pruning on). Each pump is a heuristic of its own: `pump` (the classic one), `pump_dp2`,
//!   `pump_dp3`, `pump_dp4` (on by default), `pump_exp`, `pump_penalty_add` and
//!   `pump_penalty_mul`, several at once if wanted, each with the settings
//!   `mip.heuristics.<pump>.rounding=nearest|propagate` and `mip.heuristics.<pump>.rounds=N`; the
//!   classic pump propagates by default, the others round to nearest. A pump incumbent is verified
//!   on the original model like any other. `stats.heur_incumbents` / `stats.fp_pumps` report it.
//!   `mip.heuristics.tempering.enabled` runs parallel tempering on the heuristics worker.
//! - `mip.branching.use=NAME`: the branching rule, the branching strategy: einheit's own
//!   `most-fractional`, `pseudocost` or `reliability`, or a plugin's. Default `reliability` (ADR
//!   0141, reliability branching is the default): strong-branches the candidates whose pseudocosts
//!   are unreliable (Achterberg, Koch & Martin 2005); `stats.sb_probes` counts the child LPs it
//!   solved. `pseudocost` learns per-column per-side LP-bound degradations from every solved child
//!   and ranks candidates by the product rule, with no strong branching. `most-fractional` is the
//!   stateless baseline.
//! - `mip.branching.table=racer|fleet`: where the pseudocost and reliability rules keep their
//!   statistics, the setting `table` of either rule. `fleet` (the default, ADR 0145, the CLI
//!   shares one pseudocost table across the racers) gives the search one table that every racer
//!   reads and writes, so one racer's observations and strong branching are every racer's.
//!   `racer` gives each racer its own table (`stats.pseudocost_table` reports which). With one
//!   racer the two walk the same tree.
//! - `mip.branching.reliability.parallel_root=true|false`: at the root, reliability posts its child LPs to the racers
//!   waiting for the root's first nodes, which solve them on their own handles while it reads the
//!   outcomes in order; the decision is the one it takes alone. Default off;
//!   `stats.sb_helped_probes` counts the child LPs they solved.
//! - `mip.branching.reliability.sb_budget=QUOT`: with `mip.branching.use=reliability`, bound strong branching below the root to
//!   `QUOT` simplex iterations per iteration of the racer's other LPs, the root's included. Once
//!   the budget is spent, unreliable candidates keep their pseudocost scores until the racer's LP
//!   work earns more. Default off (no bound). `stats.sb_budget` reports the quotient and
//!   `stats.sb_budget_skips` the candidates it left unevaluated.
//! - `mip.branching.reliability.sb_allowance=QUOT`: with `mip.branching.use=reliability`, bound strong branching below the
//!   root over the whole search to `QUOT` simplex iterations per iteration of the other LPs, plus
//!   `mip.branching.reliability.sb_allowance_free=N` (100000) that are free. The root's strong
//!   branching is outside it. Over the second half of the allowance the reliability threshold
//!   falls from 8 to 1, and once it is spent no candidate is evaluated until the other LPs have
//!   earned more. Default `0.5`; `off` for no allowance.
//!   `stats.sb_allowance` reports the share, and `stats.sb_budget_skips` counts the candidates it
//!   left unevaluated.
//! - `mip.branching.reliability.chain=true|false`: with `mip.branching.use=reliability`, start each strong-branching probe from
//!   the previous probe's final basis of the same node instead of the node's own, which skips
//!   the restore's refactorization. Default `off` until the MILP gate decides.
//! - `mip.heuristics.dive.enabled=true|false`: enable the inline rounding-dive primal heuristic (default off). `stats.dive_solves`
//!   reports the LP solves it spent.
//! - `mip.heuristics.fix_propagate.enabled=true|false`: at the root, when the LP point is fractional and no incumbent
//!   exists, fix every integer column in turn (most-integral first) and propagate the rows after
//!   each fixing, flipping a fixing propagation proves impossible, then solve one LP over the
//!   continuous columns ([`crate::mip::fixprop`]); when that finds no point, walk again with the most
//!   locked columns first, each fixed the way fewer rows forbid. Default `on` (ADR 0138,
//!   fix-and-propagate runs by default). `stats.fixprop_*` report it; a build with the `stats`
//!   feature also prints what the walks cost (`stats.fixprop_secs`, `stats.fixprop_lp_*`).
//! - `mip.heuristics.sub_mip.enabled=true|false`: after the root heuristics, solve a sub-MIP under a node and time budget
//!   over a neighbourhood of the root LP point ([`crate::mip::submip`]): RINS around their incumbent
//!   (Danna, Rothberg & Le Pape 2005), RENS when there is none (Berthold 2014). Default `off`.
//!   `stats.sub_mip_*` report it.
//! - `mip.heuristics.sub_mip.rate=fixed|adaptive`: how much of the model a sub-MIP's neighbourhood fixes.
//!   `fixed` fixes at most the same share every time; `adaptive` lowers the share after a
//!   neighbourhood that holds no point, and drops RENS's rounding box, and raises it after one
//!   whose budget ran out without a point ([`crate::mip::submip::FixingRate`], after Hendel 2022's
//!   adaptive large neighbourhood search). It matters on the heuristics queue, which runs
//!   many. Default `fixed`. `stats.sub_mip_runs`, `stats.sub_mip_empty`, `stats.sub_mip_found` and
//!   `stats.sub_mip_rate` report it.
//! - `mip.closed_root.enabled=true|false`: when the root heuristics leave no incumbent and the root cut loop
//!   left the bound where the root LP had it, the lead cuts on from
//!   the root's relaxation with clique and zero-half cuts, no bound tail-off and the binding
//!   freeze, then solves RENS around that loop's point ([`Options::closed_root`]). Default `on`.
//!   `stats.closed_root` reports the rounds its loop kept and whether RENS found a point.
//! - `mip.closed_root.ladder=true|false`: the closed-root phase cuts 1, 2, 4, ... rounds at a time and
//!   solves RENS after each stretch until it finds a point ([`Options::closed_root_ladder`]).
//!   Default `on`.
//! - `mip.closed_root.loop=true|false`: when the root cut loop left the bound unmoved, run it again with
//!   clique and zero-half cuts and the binding freeze, and keep that relaxation for the tree when
//!   it moved the bound; a restart searches in the same shape ([`Options::closed_root_loop`]).
//!   Default `on`. `stats.closed_root_loop` reports whether a root adopted it.
//! - `mip.closed_root.capped.stall_rounds=N`: under `mip.closed_root.trigger=capped`, the stalled rounds
//!   in a row that end the closed-root loop the trigger let in
//!   ([`Options::closed_root_capped_stall_rounds`]). Default `10`.
//! - `mip.closed_root.restart_stop=open|shipped`: how the restarted root's cut loop stops after a
//!   closed-root loop that `mip.closed_root.trigger=stalled` or `capped` let in is adopted: with
//!   no bound tail-off, or as the shipped loop stops ([`Options::closed_root_restart_stop`]).
//!   Default `shipped`.
//! - `mip.heuristics.fix_propagate.backtrack=true|false`: a fix-and-propagate walk whose column contradicts at both
//!   values backtracks to the latest fixing with a value untried, instead of ending. Default
//!   `on` with presolve (ADR 0142, presolve runs by default with fix-and-propagate
//!   backtracking); `stats.fixprop_backtracks` counts them.
//! - `mip.heuristics.fix_propagate.repair=true|false`: a fix-and-propagate walk first repairs a fixing that contradicts,
//!   shifting the columns already fixed until every row holds, before it undoes the fixing
//!   (fix-propagate-repair). Default `off`; `stats.fixprop_repairs` and `stats.fixprop_repaired`
//!   count the walks and their successes.
//! - `mip.heuristics.fix_propagate.before_cuts=true|false`: walk fix-and-propagate from the root LP's own point, before the
//!   root cut loop and before the root is branched, instead of from the cut loop's point after the
//!   root is processed. Default `off`.
//! - `mip.heuristics.fix_propagate.flips=N`: each fix-and-propagate walk's budget of undone contradictions, retries
//!   and backtracks together (default 64, provisional).
//! - `mip.cuts.root.enabled=true|false`: run the root separation loop before branching — single-row c-MIR
//!   cuts (Marchand & Wolsey 2001) from the original rows and Gomory mixed-integer cuts (Gomory
//!   1960) from the optimal tableau, re-solved warm round by round — and solve the tree on the
//!   original model plus the cuts it kept. Default `on` (ADR 0143, the root cut loop runs by
//!   default). Every cut is derived in exact arithmetic and valid for
//!   every integer-feasible point; incumbents are still verified on the original model.
//!   `stats.root_cut_*` report it.
//! - `mip.cuts.root.rounds=N`, `mip.cuts.root.tailoff=F`, `mip.cuts.root.pool_share=S`,
//!   `mip.cuts.root.effort_factor=LPS`, `mip.cuts.root.floor_secs=SECS`, `mip.cuts.root.time_share=F`: the root cut
//!   loop's stop rules — its round cap, its tail-off, the pool's nonzero budget as a share of the
//!   model's (`inf` lifts it), and its wall budget as root-LP solve times, a floor in seconds and
//!   a share of the time limit. The defaults were fitted together (ADR 0144, the root cut loop
//!   ends on its tail-off): a tail-off of 1e-3 ends the loop, and the round, pool and wall
//!   budgets (100 rounds, no pool budget, 1000 root-LP times with a 10 s floor, the whole time
//!   limit) are safety bounds.
//! - `mip.cuts.root.gap_share=F`: while the search holds an incumbent, the root cut loop stops
//!   once a round closes less than this share of the gap between its bound and the incumbent, in
//!   place of the tail-off; without an incumbent the tail-off stops it. `0` (default) keeps the
//!   tail-off throughout. The closed-root shape stops on its tail-off.
//! - `mip.cuts.root.freeze=binding|dual`: which of the cuts binding at the root cut loop's final
//!   root the pool keeps. `dual` (default, ADR 0175, the root cut loop's freeze keeps only the cuts that carry the root bound by default) keeps those whose row dual there is not zero,
//!   the cuts that carry the root bound, and leaves the others out of the relaxation every node
//!   solves; `binding` keeps all of them. The root bound is the same under both.
//!   `stats.root_cuts_dual_free` counts the cuts `dual` leaves out.
//! - `mip.cuts.root.per_round=N`: the most cuts one round of the root cut loop adds, over every
//!   family together. Default `50`, provisional and not fitted.
//! - `mip.cuts.aggregation.enabled=true|false`: with `mip.cuts.root.enabled`, also separate c-MIR cuts from aggregations
//!   of the original rows, continuous variables complemented at their variable bounds where those
//!   are nearer (Marchand & Wolsey 2001). Default `on` (ADR 0143, the root cut loop runs by
//!   default); `stats.root_cuts_agg` counts them.
//! - `mip.cuts.cmir.cover.enabled=true|false`: with `mip.cuts.root.enabled`, also derive the lifted cover cut of every base
//!   row c-MIR derives from, as a candidate beside the c-MIR cut: a knapsack cover lifted
//!   sequence-independently (Gu, Nemhauser and Savelsbergh 2000) or the lifted flow cover of
//!   Louveaux and Wolsey (2003); never in the closed-root shape. Default `on` (ADR 0211, lifted
//!   cover cuts run outside the closed root).
//! - `mip.cuts.cmir.flips=true|false`: single-row c-MIR runs the complementation step, moving an
//!   integer column to its other bound when that raises the cut's efficacy
//!   ([`Options::cmir_flips`]). Default `false`.
//! - `mip.cuts.cmir.cover.compete=true|false`: with `mip.cuts.cmir.cover.enabled`, each base row gives one cut, the
//!   more efficacious of its cover and its c-MIR cut; otherwise the cover joins beside the c-MIR
//!   cut. Default `false`.
//! - `mip.cuts.cmir.cover.choice=value|knapsack`: with `mip.cuts.cmir.cover.enabled`, how a base row's cover is
//!   chosen. `value` (default) takes items at their upper bound first, then by their contribution
//!   to the row's activity; `knapsack` takes them by `(1 − v)/a`, least first, the greedy solution
//!   of the knapsack relaxation for the most violated cover (Crowder, Johnson and Padberg 1983).
//! - `mip.cuts.gmi.rounds=N|all`: separate GMI cuts in the root cut loop's first `N` rounds
//!   only; `all` (default) separates them in every round. The other families run every round,
//!   and the closed-root shape keeps GMI in every round.
//! - `mip.cuts.node.every=N`: run the root loop's separators that work on the model's rows
//!   (c-MIR and its covers, aggregated c-MIR, zero-half; not GMI) below the root as well, at
//!   every `N`-th node a racer takes from the best of its frontier. The cut loop
//!   runs at the node's point under the node's bounds, and the cuts binding at its end join every
//!   racer's relaxation when they raised the node's bound; each is derived over the model's
//!   bounds, so it holds at every node. `3` is the default (ADR 0285, separation below the root and the lattice streak are on by
//!   default); `0` separates at the root only.
//!   `mip.cuts.node.rounds=N` (default 3) is the most rounds at one node, and
//!   `mip.cuts.node.rows_share=S` (default 1) the rows separation below the root may add in all, as a
//!   share of the model's rows. `stats.node_cut_loops` and `stats.node_cuts` report the nodes
//!   separated and the rows added. `mip.cuts.node.age=N` (default 4000; `0` keeps every row) takes such a row out
//!   again once no node LP has had it binding for `N` nodes; `stats.node_cuts_removed` and
//!   `stats.node_cut_misfits` report the rows that left and the nodes solved on an older
//!   relaxation because their stored basis had a removed row binding.
//!   `mip.cuts.node.backoff=true` (default on) makes a racer whose cut loop at a node adds no
//!   row let twice as many frontier nodes pass before its next one, until a loop adds a row.
//! - `mip.cuts.aggregation.rules=nearest|signed`: how that aggregation complements and eliminates
//!   continuous variables. `signed` (default, ADR 0177, aggregated c-MIR uses the signed rules by
//!   default) breaks a tie toward the side that keeps the variable's coefficient nonnegative and
//!   eliminates any variable off all its bounds, the farthest with another row first; `nearest`
//!   lets a variable bound win every tie with a simple bound and eliminates only the farthest
//!   variable complemented at a simple bound.
//!   `stats.aggregation_rules` reports it.
//! - `mip.cuts.selection=efficacy|hybrid`: how a round of the root cut loop ranks its
//!   candidates. `efficacy` (default) ranks by efficacy and drops a candidate more than 0.9
//!   parallel to an accepted cut; `hybrid` adds a tenth of the candidate's objective parallelism
//!   and a tenth of its integral support to its efficacy (Achterberg 2007; Wesselmann and Suhl
//!   2012), and drops a candidate more than 0.5 parallel to an accepted cut when it scores within
//!   90% of the best, more than 0.1 otherwise. The closed-root shape ranks by efficacy.
//! - `mip.cuts.clique.enabled=true|false`: with `mip.cuts.root.enabled`, build the model's clique table — cliques of
//!   binary literals from its set-packing, set-partitioning, two-literal and implication rows,
//!   merged into larger ones (Achterberg, Bixby, Gu, Rothberg & Weninger 2020), and with
//!   `mip.probing.mode=true` the pairs of literals probing proves conflicting — and separate clique cuts
//!   over it. Default `off`; `stats.root_cuts_clique` counts the cuts and
//!   `stats.clique_table` describes the table.
//! - `mip.cuts.zero_half.enabled=true|false`: with `mip.cuts.root.enabled`, also separate zero-half cuts from
//!   combinations of the relaxation's rows (Caprara & Fischetti 1996; separated as Koster,
//!   Zymolka & Kutschka 2009). Default `off`; `stats.root_cuts_zerohalf` counts them.
//! - `mip.cuts.cmir.f0_max=F`: with `mip.cuts.root.enabled`, the largest `f0` (the fractional part of the scaled
//!   right-hand side) a c-MIR cut may have, in `(0.5, 1)`. Default `0.999` (ADR 0143, the root cut
//!   loop runs by default); GMI keeps its own window.
//! - `mip.lp.node.handle=true|false`: solve each racer's node LPs on one persistent warm-start handle
//!   (ADR 0079 (the persistent warm-start handle moves its parts through the solver, and keys the
//!   fast path on the basis statement)) — a plunged child re-solves on its parent's
//!   factorization instead of a rebuilt, cold-factorized one. Default `on` (ADR 0140, the node
//!   handle runs by default); `off` is the control. `stats.lp_refactorizes` shows what it saves.
//! - `mip.presolve.propagation=true|false`: domain propagation — tighten the model's bounds from its rows before
//!   the root LP, and each node's box from the rows of its branching column before the node's LP;
//!   a node whose box a row proves empty is pruned without an LP solve. Default `on` (ADR 0137,
//!   domain propagation runs by default); `stats.prop_*` report it.
//! - `mip.search.reduced_cost_fixing=true|false`: once an incumbent exists, bound columns by LP reduced costs
//! - `mip.search.certified_node_bound=true|false`: a node's bound is the LP objective or, where lower, the Lagrangian bound of its duals
//!   — globally from the root LP's, re-derived at every better incumbent, and for each node's
//!   subtree from its own LP's. Default `on` (ADR 0151, reduced-cost fixing runs by default);
//!   `stats.rcf_*` report it.
//! - `mip.search.conflict.enabled=true|false`: conflict analysis — a node LP that is infeasible, or
//!   whose bound reaches the cutoff, leaves a row aggregated from the relaxation's rows that the
//!   node's box breaks; the rows are shared by the racers and propagated at every node, and an
//!   idle row ages out. Needs `mip.presolve.propagation`. Default `on`
//!   (ADR 0277, conflict analysis beside orbital fixing is on by default).
//!   `stats.conflict_learned_infeasible` and `stats.conflict_learned_cutoff` count the rows
//!   learned, `stats.conflict_refused` the node LPs that gave none, `stats.conflict_prunes` the
//!   nodes the rows proved empty, `stats.conflict_tightenings` the bounds they tightened, and
//!   `stats.conflict_dropped` the rows aged out or evicted. A row that proves a node empty — a
//!   node LP's proof, or a model or learned row in the node's propagation — is also resolved
//!   through the moves that made the node's box to a clause over binaries:
//!   `stats.conflict_learned_clauses` counts them, `stats.conflict_refused_clauses` the
//!   resolutions that gave none.
//! - `mip.search.conflict.shorten=true|false`: with conflict analysis, a learned row that is too
//!   long is shortened to the columns whose bounds its node changed, every other column moved to
//!   the right-hand side at its global bound, and refused only when still too long
//!   ([`Options::conflict_shorten`]). Default `on` (ADR 0277, conflict analysis beside orbital
//!   fixing is on by default).
//! - `mip.restart.enabled=true|false`: after the root's cut loop and heuristics, with an incumbent, fix columns
//!   from the root LP's reduced costs and the rows; when the fixings fix at least the restart
//!   share of the free integer columns, start the search over on that model presolved again,
//!   keeping the incumbent and the root's cuts, at most eight times. Default `on`
//!   (ADR 0273, the root restart with its incumbent is on by default); `stats.restarts` and `stats.restart_fixed` report it.
//! - `mip.heuristics.queue.mode=beside|before`: costly heuristics stop blocking the race. Inline heuristics
//!   (fix-and-propagate) still run on the lead after the root's cut loop; the deferred ones (the
//!   pump, the dive, the sub-MIP) move to a worker on one racer's thread, which runs them from the
//!   root's point and runs the sub-MIP from each node point the racers promote while the queue is
//!   empty. Default `on` (ADR 0194, the heuristics queue runs on a worker thread by default);
//!   `stats.heur_jobs` counts the points the worker took.
//! - `mip.heuristics.queue.one_racer=true|false`: with one racer, the racer runs the heuristics worker's work
//!   itself between nodes, with no queue ([`Options::heuristic_queue_one_racer`]). Default `on`.
//! - `mip.heuristics.queue.time=thread|idle`: with `mip.heuristics.queue.mode=beside`, where the queue's work gets its time.
//!   `thread` (the default) gives the worker one racer's thread; `idle` keeps every racer
//!   searching, and a racer that waits for a node no other racer can spare runs the queued point
//!   instead, one point at a time (the root's point always).
//! - `mip.restart.min_fixed_share=F`: with `mip.restart.enabled=true`, the share of the root's free integer columns the
//!   root fixings must fix, in `(0, 1]`. Default `0.2`, provisional.
//! - `mip.restart.late=always|flat|never`: when the root restart may fire once the tree has
//!   run for longer than its root took ([`Options::restart_late`]): at every better incumbent,
//!   only while the tree has not moved the bound above its root's, or never. Default `always`.
//! - `mip.restart.min_reduction=F`: the share of its free integer columns a restart must
//!   remove for the search it starts to restart on root fixings again
//!   ([`Options::restart_min_reduction`]). Default `0`.
//! - `mip.restart.reference=true|false`: a restarted search carries the incumbent as a
//!   point of its own model, for the neighbourhoods its heuristics centre on the incumbent
//!   ([`Options::restart_reference`]). Default `on` (ADR 0273, the root restart with its
//!   incumbent is on by default). `stats.sub_mip_carried` counts the sub-MIPs centred on it.
//! - `mip.lp.node.dse_per_row_below=M`: route the DSE recompute of node **re-solves** to the per-row
//!   kernel when the model has fewer than `M` rows (the batched pass's fixed setup never amortizes
//!   on tiny warm solves). Default off — the batched default applies everywhere. Read the effect
//!   off `stats.lp_dse_batched_recomputes` (pinned to the root solve's share when the bar fires).
//! - `mip.lp.node.primal_ratio_test=standard|harris`: the ratio test of the primal that
//!   cleans up after the dual, in every LP the search solves. `harris` (default) takes the
//!   largest pivot among the rows that block within the feasibility tolerance of the first;
//!   `standard` takes the exact minimum ratio.
//! - `--workers N|auto`, `--racers N|F|auto`, `--heuristic-workers N|F|auto` and
//!   `--jumpers N|F|auto`, command-line options that are also the settings `mip.workers`,
//!   `mip.racers`, `mip.heuristic_workers` and `mip.jumpers` ([`crate::mip::Options::crew`]):
//!   the workers are every thread of the search, each a racer (searching the tree) or a
//!   heuristic worker (running the heuristics queue), and the jumpers are racers that visit the
//!   queue while it is full. A fraction is a share of the workers (of the racers, for the
//!   jumpers). With all on `auto` there is one worker per physical core the process may run on
//!   (its CPU affinity, SMT siblings counted once), one of them a heuristic worker; `--racers N`
//!   alone runs `N` racers and one heuristic worker. A split that does not add up is refused
//!   before the model is read. `--workers 1` is the deterministic single racer. Racers share the
//!   incumbent, and a racer that runs out of nodes takes one another racer donates. With more
//!   than one worker the search path and which optimal point is printed vary between runs; the
//!   status and the optimal value do not. `stats.racers` / `stats.donations` report what ran.
//! - `--output auto|silent|familiar|fancy`: the human solve log, on **stderr** (stdout stays
//!   reserved for this machine contract in every mode). `auto`, the default, is `fancy` when
//!   stderr is a terminal (and not `TERM=dumb`) and `silent` otherwise, so a pipe or a log file
//!   gets no display. `silent` — the bench mode, which every benchmark harness passes — prints
//!   nothing and costs nothing (the reporter seam is monomorphized out). `familiar` is a
//!   HiGHS-flavored progress table; `fancy` is a live ANSI HUD (the racers, nodes per second, the
//!   incumbent and the bound, and a plot of the two closing in since the solve began) for
//!   understanding, not production.
//! - `mip.presolve.enabled=on|off|default`: `on` runs the whole search on the model einheit-lp's presolve
//!   reduces in its MIP mode, which keeps the integer solutions ([`Options::presolve`]). Every
//!   incumbent is postsolved and verified on the original model, and `sol.*` stays in original
//!   space. `off` searches the original model; `default` is `on` (ADR 0142, presolve runs by
//!   default with fix-and-propagate backtracking). `stats.presolve_rows` / `stats.presolve_cols` report the reduction and
//!   `stats.postsolve_rejects` the candidates the original model rejected.
//! - `mip.presolve.dominated_pairs=true|false`: with `mip.presolve.enabled=true`, also run the presolve's pairwise
//!   dominated-column rule ([`Options::presolve_dominated_pairs`]). Default `on`.
//! - `mip.presolve.parity=true|false`: before the search, prove the model infeasible when its equations
//!   contradict each other modulo 2 ([`crate::mip::parity`]): an equation whose columns, coefficients
//!   and side are all integer implies a congruence over GF(2), and Gaussian elimination on those
//!   finds `0 ≡ 1` or proves nothing. Default `on`; `off` skips it. `stats.parity`
//!   reports `off`, `none`, `consistent`, `budget` or `infeasible`, and `stats.parity_rows`,
//!   `stats.parity_cols` and `stats.parity_rank` the system it built, `stats.parity_tightened`
//!   the columns whose parity it determines and whose bounds it moved.
//! - `mip.probing.mode=on|off|race`: `on` probes every binary before the search ([`crate::mip::probing`]):
//!   fix it to 0 and to 1 in turn, propagate the rows from each, fix a binary whose one side is
//!   impossible, and keep the union of both sides' bounds on every other column. The search starts
//!   from those bounds; incumbents are verified on the model as given. `stats.probing_probed`,
//!   `stats.probing_fixed`, `stats.probing_tightened`, `stats.probing_budget_spent` and
//!   `stats.probing_secs` (its wall time) report it.
//!   `race` probes every binary on a racer of its own while the lead solves the root, instead of
//!   before the search: the lead restarts on what it finds when it fixes enough columns, makes it
//!   global otherwise, and ends the search when it proves the model infeasible. Probing stops
//!   when the search ends first (`stats.probing_stopped`). Default `race` (ADR 0150, probing
//!   races the root by default); `off` turns probing off.
//! - `mip.probing.passes=P`, `mip.probing.side_passes=S`, `mip.probing.stall=K`: probing's work budget —
//!   the passes over the model's nonzeros all probes and one side may spend, and the probes in a
//!   row that may find nothing before it stops (`0`, the default, never stops on that). A side
//!   spends 10 passes by default (ADR 0280, probing's lift rounds with ten passes a probe side are
//!   on by default); the total and the stall are provisional. `stats.probing_stalled` reports a
//!   stall stop.
//! - `mip.probing.cutoff=true|false`: on a thread beside the racers, each time the incumbent improves,
//!   probe the binaries with the objective cutoff as a row; probes that leave no better point
//!   prove the incumbent optimal ([`Options::probing_cutoff`]). Default `on`.
//!   `stats.cutoff_probes` counts the probe sets run.
//! - `mip.probing.order=most-rows|fewest-rows`: probe the binaries in more rows first (the
//!   default) or in fewer rows first ([`crate::mip::probing::ProbeBudget::fewest_rows_first`]).
//! - `mip.probing.both_orders=true|false`: when probing races the root, a second helper probes in the
//!   other order and publishes only a result that restarts the search
//!   ([`Options::probing_both_orders`]). Default `on`.
//! - `mip.restart.probe_again=true|false`: a search restarted on a racing probe's result races
//!   the probes again at its own root and may restart again on what they find
//!   ([`Options::restart_probe_again`]). Default `off`.
//! - `mip.lp.root.ipm_head_start_secs=SECS`: in the raced root LP, the interior-point method starts only
//!   once the root LP has run this long ([`Options::root_ipm_head_start_secs`]). Default `1`; `0`
//!   starts it with the dual simplex, `inf` never starts it.
//! - `mip.probing.root_lp_yields=true|false`: stop the lead's root LP once probing that races it has a result
//!   that restarts the search ([`Options::root_lp_yields`]). Default `on`.
//! - `mip.restart.min_fixed_share=F`: the share of the free integer columns probing that races the root must
//!   fix for the search to restart on its bounds, in `(0, 1]`
//!   ([`Options::probing_restart_min_fixed_share`]). Default `0.2`, provisional.
//! - `mip.presolve.dual_aggregation=true|false`: after presolve, set binaries that a dual argument lets follow a
//!   switch equal to it, and presolve the equations away ([`Options::dual_aggregation`]). Default
//!   `on`. `stats.dual_aggregated` counts them.
//! - `mip.presolve.paired_cliques=true|false`: after presolve, write in as rows the cliques of pairs
//!   of rows whose parts over the other columns cancel, and presolve again
//!   ([`Options::clique_paired_rows`]). Default `off`. `stats.paired_clique_rows` counts them.
//! - `mip.presolve.coefficient_strengthening=true|false`: before the search, shrink integer columns' coefficients
//!   in one-sided rows to the row's excess ([`Options::coefficient_strengthening`]). Default `on`.
//!   `stats.strengthened_coefficients` and `stats.strengthened_rows` report the pass.
//! - `mip.presolve.implied_strengthening=off|probe|aggregate|full|lift`: in a search the root restart starts
//!   on the racing probe's bounds, rounds on what probing's two sides derive
//!   ([`Options::implied_strengthening`]): `probe` probes every binary before that search,
//!   `aggregate` also substitutes out the binaries both sides fix to opposite values, `full` also
//!   tightens one-sided rows' coefficients by the bounds probing established and implied, `lift`
//!   also adds a probed binary to the one-sided rows its side leaves slack; round after round
//!   until nothing changes. The racing probe counts those binaries toward the restart
//!   share. Default `lift` (ADR 0280, probing's lift rounds with ten passes a probe side are on
//!   by default).
//!   `stats.implied_aggregated`, `stats.implied_coefficients`, `stats.implied_rows`,
//!   `stats.implied_lifted` and `stats.implied_rounds` report it.
//! - `mip.presolve.symmetry.enabled=true|false`: before the search, find the model's symmetries and add Schreier–Sims
//!   cuts ([`crate::mip::symmetry`]; Liberti & Ostrowski 2014, Salvagnin 2018), fixing to 0 a member a
//!   row forbids at 1 together with its leader. The optimum value does not change; which optimal
//!   point is returned may. Default `on`. `stats.symmetry_*` report
//!   the generators found, the columns they move, the leaders, cuts and fixings, and the seconds
//!   spent.
//! - `mip.presolve.symmetry.orbitopes=true|false`: with `mip.presolve.symmetry.enabled=true`, generators that swap a matrix's
//!   columns whole form a full orbitope, whose packing rows are kept sorted by orbitopal fixing
//!   at the nodes in place of Schreier–Sims cuts ([`Options::symmetry_orbitopes`]), unless the
//!   component's own chain fixes more columns, in which case the chain keeps the component
//!   (`stats.symmetry_orbitopes_passed` counts those). The heuristics search the model with the
//!   sorted order's triangle of zeros fixed; the root's relaxation does not carry it. Needs node
//!   propagation (`mip.presolve.propagation`). Default `on`.
//! - `mip.presolve.symmetry.lexred=off|static|dynamic`: with `mip.presolve.symmetry.enabled=true`, the
//!   generators no orbitope takes are handled by lexicographic reduction at the nodes
//!   ([`crate::mip::lexred`]) instead of Schreier–Sims cuts, compared in the permutation's
//!   column order or in the order the path branched ([`Options::symmetry_lexred`]). Default `off`.
//!   `stats.symmetry_lexred` counts the permutations handed to it and
//!   `stats.lexred_tightenings` the bounds it moved at the nodes.
//!
//! - `mip.presolve.symmetry.orbital=true|false`: with `mip.presolve.symmetry.enabled=true`, the
//!   generators no orbitope takes may be handled by orbital fixing at the nodes
//!   ([`crate::mip::orbital`]; Ostrowski et al. 2011) in place of the Schreier–Sims chain: every
//!   orbit of the stabiliser of the path's 1-branchings that holds a 0-branching is fixed to 0.
//!   Which of the two handles them is read at the search's root, by re-solving the root LP
//!   with the chain's cuts and fixings: the chain when they move the root LP's bound, orbital
//!   fixing when they do not; a component is never handled by both. A chain without fixings
//!   cannot move the bound and is not read. Each of the read's two solves has the symmetry
//!   search's budget, and one that runs out keeps the chain. `symmetry_lexred` wins when both
//!   are set. Default `on`. `stats.symmetry_choice` reports the handling kept (`chain`,
//!   `orbital`, or `not-read` when none was offered or the search ended before its root LP),
//!   `stats.symmetry_read_secs` the seconds of the solves the read added to the root's own LP,
//!   `stats.symmetry_orbital` the generators handed to the nodes (0 when the chain was kept),
//!   `stats.orbital_fixings` the columns fixed at the nodes and `stats.orbital_prunes` the
//!   nodes proved empty.
//! - `mip.presolve.symmetry.leaders_not_binary=true|false`: with `mip.presolve.symmetry.enabled=true`,
//!   generators that move a column that is not binary (the swaps of interchangeable blocks that
//!   each carry a continuous column) get a Schreier–Sims chain whose leaders are those columns,
//!   the same approach as SCIP's default leader rule: the cuts order them, no binary is cut, and
//!   those generators go to no other handling ([`Options::symmetry_leaders_not_binary`]).
//!   Default `on`. `stats.symmetry_leaders_not_binary` counts those leaders.
//! - `mip.presolve.symmetry_leaders_with_objective=true|false`: whether that chain is built on a
//!   model with an objective. Off, it is built only on a model whose objective is zero, and on
//!   any other model those generators are handled as if they moved binaries only
//!   ([`Options::symmetry_leaders_with_objective`]). Default `off` (ADR 0277, conflict analysis beside orbital fixing is on by default).
//! - `mip.presolve.implied_integers=true|false`: find the continuous columns that are implied
//!   integers ([`crate::mip::implied`]; Achterberg et al. 2020): a column an equation over
//!   integers defines with integral ratios, or one whose every row and bound would. The prune
//!   rule counts them as integers in the objective lattice
//!   ([`Options::implied_integers`]), so a model whose objective is integral only through such
//!   columns closes a node one lattice step below the incumbent. Default `on`.
//!   `stats.implied_integers` counts the cost columns found and `stats.objective_lattice`
//!   reports the spacing.
//! - `-s`/`--set KEY=VALUE`, `-c`/`--config FILE.toml`, `--plugin PATH`: the settings tree (see
//!   `settings.rs`). Each setting above ([`Flag::key`](crate::mip::cli::flags::Flag::key)) is
//!   applied where its `--set` or `--config` stands, so settings apply left to right and a later
//!   one wins. A flag that a setting replaced is refused with the setting named
//!   ([`former_flag_hint`](crate::mip::cli::flags::former_flag_hint)). A settings file's `[lp]`
//!   table is `einheit lp`'s and is left alone.
//!   Its strategies select the search's components from the plugin registry: the branching rule
//!   by name (`mip.branching.use`), the heuristics, separators and lazy-constraint checks one
//!   switch each (`mip.heuristics.<name>.enabled`, `mip.cuts.<name>.enabled`, and
//!   `mip.lazy.<plugin>.<item>.enabled` for a plugin's item), and the observers and controllers by
//!   list (`observers.use`, `controllers.use`). A component's settings sit beside its switch, under
//!   its strategy at its name (`mip.branching.reliability.chain=true`,
//!   `mip.lazy.<plugin>.<item>.<key>=…`). `--plugin` (and `plugins.path`, after
//!   `EINHEIT_PLUGIN_PATH`) loads plugin libraries, or every library in a directory. A name the
//!   registry does not know, a setting it does not declare, and a setting of a component its strategy
//!   does not select are refused before the model is read. A solve that used a plugin's rows or points
//!   prints `plugins.contributed=` with each `<plugin>.<item>@<version>`, and
//!   `plugins.trusted=` with the separators whose rows it took on trust.
//!
//! The input format is chosen by extension, exactly like `einheit lp`: `.lp` is read as CPLEX LP
//! format, anything else (incl. `.mps`) as MPS — both honor integrality markers. Those same
//! markers are what `einheit` reads to send a model here.
//!
//! `einheit` runs this parser ([`run_with`](crate::mip::cli::run_with) with
//! [`Entry::EINHEIT`](crate::mip::cli::Entry::EINHEIT)), which prints the preview notice unless
//! `cli.preview_notice = false`.
// - `mip.heuristics.<pump>.enabled=true|false`: run a root feasibility pump when the root LP is
//   fractional and no incumbent exists — the no-incumbent breaker (an early verified incumbent turns pruning on).
//   Default off (lever-promotion protocol); a pump incumbent is verified on the original model
//   like any other. `--stats` reports `stats.heur_incumbents` / `stats.fp_pumps`.
//
// - `mip.branching.use=NAME`: the branching rule, the branching strategy: einheit's own `most-fractional`, `pseudocost` or `reliability`, or a plugin's. Default `reliability`
//   (ADR 0141, reliability branching is the default; MILP Tempo B/A 0.9563 at the 60 s cap):
//   strong-branches the candidates whose pseudocosts are unreliable (Achterberg, Koch & Martin
//   2005); `stats.sb_probes` counts the child LPs it solved. `pseudocost` is the control: it
//   learns per-column per-side LP-bound degradations from every solved child and ranks
//   candidates by the product rule, with no strong branching. `most-fractional` is the
//   stateless baseline arm.
//
// - `mip.heuristics.dive.enabled=true`: enable the inline rounding-dive primal heuristic (default OFF — the carry
//   is most-fractional B&B alone until the lever wins its gate). `stats.dive_solves` reports the
//   LP solves it spent — the non-vacuity observable.
//
// - `mip.restart.min_fixed_share=F`: with `mip.restart.enabled=true`, the share of the root's free integer columns the
//   root fixings must fix, in `(0, 1]`. Default `0.2`, provisional until the lever's gate.
//
// - `mip.lp.node.dse_per_row_below=M`: route the DSE recompute of node **re-solves** to the
//   per-row carry kernel when the model has fewer than `M` rows (the batched pass's fixed setup
//   never amortizes on tiny warm solves). Default OFF — the shipped batched default stands
//   everywhere until the MILP per-lever gate says otherwise. Non-vacuity reads off
//   `stats.lp_dse_batched_recomputes` (pinned to the root solve's share when the bar fires).
//
// - `mip.lp.node.primal_ratio_test=standard|harris`: the ratio test of the primal that cleans up
//   after the dual, in every LP the search solves. Default `harris`; `standard` is the exact
//   minimum ratio, the default before.

#[cfg(feature = "tui")]
use crate::mip::Fancy;
use crate::mip::cuts::AggregationRules;
use crate::mip::driver::{search_reported, search_with};
use crate::mip::{Familiar, Options, Reporter};
use flags::{Output, Parsed};
use std::process::ExitCode;

use crate::model::{IndicatorModel, Model};
use crate::model::{lp_format, mps};

pub mod flags;

/// A model the caller already parsed, named by the path it came from: `einheit` reads the model
/// to see whether it has integer columns, and hands it over so it is read once.
pub type Preloaded<'a> = Option<(&'a str, Model)>;

/// How `einheit` runs the parser: the name its messages carry, and the preview notice it prints.
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    /// The program name messages carry (`einheit: …`).
    pub program: &'static str,
    /// The command the usage line names (`einheit mip`).
    pub command: &'static str,
    /// The line printed on stderr before the solve, unless `cli.preview_notice = false`.
    pub preview_notice: Option<&'static str>,
    /// Whether the `fancy` HUD is drawn in colour. `einheit` sets it from `--color` and the
    /// terminal; the cursor movement that redraws the HUD does not depend on it.
    pub colour: bool,
    /// The flag that stops the search ([`Options::interrupt`]); `einheit` raises it on Ctrl-C.
    pub interrupt: Option<&'static std::sync::atomic::AtomicBool>,
}

impl Entry {
    /// The shipped `einheit` binary.
    pub const EINHEIT: Entry = Entry {
        program: "einheit",
        command: "einheit mip",
        preview_notice: Some(PREVIEW_NOTICE),
        colour: true,
        interrupt: None,
    };
}

/// The notice `einheit` prints on stderr before a MIP solve. Never on stdout, which carries the
/// solution and statistics contract.
pub const PREVIEW_NOTICE: &str = "einheit: MILP is a preview — interfaces and defaults may change.";

/// The usage line with `command` (`einheit mip`) as the command it names, cited when no instance
/// path was given. It names every command-line option in [`flags::FLAGS`].
///
/// Scripts that drive `einheit mip` match this text, so it must keep naming the command,
/// `--time-limit` and `--mip-gap`.
#[must_use]
pub fn usage(command: &str) -> String {
    flags::usage(command)
}

/// Read a model, choosing the reader by extension: `.lp` is CPLEX LP format, anything else is MPS.
///
/// A local copy of the `einheit` binary's reader: `einheit` depends on this crate, not the other
/// way round, and six lines of file reading do not warrant a third crate.
///
/// An MPS file's `INDICATORS` section is read into the model's indicator constraints.
fn load_with(path: &str, format: mps::MpsFormat) -> Result<IndicatorModel, String> {
    let text = crate::model::instance_file::read_instance_text(path)?;
    let is_lp_format = crate::model::instance_file::is_lp_format(path);
    let model = if is_lp_format {
        IndicatorModel::new(lp_format::parse_lp(&text).map_err(|e| e.to_string())?)
    } else {
        mps::parse_mps_model_with(&text, format).map_err(|e| e.to_string())?
    };
    // A coefficient above the solvable magnitude is refused before any solve.
    crate::model::check_matrix_values(&model.lp)
        .map_err(|e| format!("cannot solve {path}: {e}"))?;
    Ok(model)
}

/// The `--mps-format` value, scanned out of the raw arguments.
fn mps_format_from_args(args: &[String]) -> Result<mps::MpsFormat, String> {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let value = match a.strip_prefix("--mps-format") {
            Some("") => it.next().map(String::as_str),
            Some(glued) if glued.starts_with('=') => Some(&glued[1..]),
            _ => continue,
        };
        return match value {
            Some("free") => Ok(mps::MpsFormat::Free),
            Some("fixed") => Ok(mps::MpsFormat::Fixed),
            Some("auto") => Ok(mps::MpsFormat::Auto),
            Some(other) => Err(format!(
                "--mps-format expects free|fixed|auto, got `{other}`"
            )),
            None => Err("--mps-format expects free|fixed|auto".to_string()),
        };
    }
    Ok(mps::MpsFormat::Auto)
}

/// Run the MIP command line as `entry` over `argv` (the arguments after `einheit mip`, or the
/// whole command line when `einheit` chose the MIP engine from the model). `preloaded` is a model
/// the caller already parsed — used only when it names the same path this parser resolved.
pub fn run_with(argv: &[String], preloaded: Preloaded<'_>, entry: Entry) -> ExitCode {
    match solve(argv, preloaded, entry) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{}: {msg}", entry.program);
            ExitCode::FAILURE
        }
    }
}

fn solve(args: &[String], preloaded: Preloaded<'_>, entry: Entry) -> Result<(), String> {
    let mut path: Option<&str> = None;
    let mut parsed = Parsed::default();
    // The project file's settings come first, so every `--config` and `--set` overrides them.
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let project = crate::plugin::discover::find_project(&cwd)
        .map_err(|why| format!("the project file {why}"))?;
    if let Some(project) = &project {
        parsed.tree.read_project(project)?;
        parsed.apply_settings()?;
    }
    let mut it = args.iter().peekable();
    while let Some(a) = it.next() {
        match flags::split(a) {
            Some((flag, None)) => flag.parse(&mut it, &mut parsed)?,
            Some((flag, Some(value))) => flag.parse_glued(value, &mut parsed)?,
            None if a.starts_with('-') => {
                return Err(match flags::former_flag_hint(a) {
                    Some(hint) => format!("unknown flag {a:?}\n{hint}"),
                    None => format!("unknown flag {a:?}"),
                });
            }
            None => {
                if path.replace(a).is_some() {
                    return Err("more than one instance path given".into());
                }
            }
        }
    }
    let Parsed {
        mut opts,
        tree,
        output,
        stats,
        solution,
        solution_file,
        solution_format,
    } = parsed;
    let path = path.ok_or_else(|| usage(entry.command))?;

    // The plugins, the strategies' selections and every component's settings, checked before the model
    // is read: a name the registry does not know is refused here.
    let mut registry = crate::mip::plugin::registry();
    crate::mip::settings::load_plugins(&mut registry, &tree)?;
    let loaded = registry
        .load_for(crate::mip::settings::selected_names(&tree))
        .map_err(|e| e.to_string())
        .and_then(|()| {
            project
                .as_ref()
                .map_or(Ok(()), |p| registry.check_required(p))
        });
    for warning in registry.take_warnings() {
        eprintln!("{}: warning: {warning}", entry.program);
    }
    loaded?;
    let resolved = crate::mip::settings::resolve(&mut registry, &tree, &mut opts)?;
    opts.interrupt = entry.interrupt;
    // The thread options must add up before the model is read.
    opts.crew().map_err(|why| {
        format!("--workers, --racers, --heuristic-workers and --jumpers do not add up: {why}")
    })?;

    // Reuse auto-detection's parse when it read this same instance; otherwise load it here through
    // the shared by-extension router.
    let model = match preloaded {
        Some((detected, lp)) if detected == path => IndicatorModel::new(lp),
        _ => load_with(path, mps_format_from_args(args)?)?,
    };
    let lp = &model.lp;
    if let Some(notice) = entry.preview_notice
        && tree.preview_notice != Some(false)
    {
        eprintln!("{notice}");
    }

    // Dispatch (×): brancher AND reporter are both monomorphized in — six paths
    // through one helper. `silent` stays the zero-reporting path (`search_with`); the other
    // two ride `search_reported` and get their `on_done` here (the driver never owns the
    // reporter's end-of-life).
    fn dispatch<Br: crate::mip::Brancher>(
        lp: &crate::lp::Model,
        opts: &Options,
        brancher: Br,
        output: Output,
        colour: bool,
        path: &str,
    ) -> crate::mip::Solution {
        match output {
            // `auto` was resolved to `fancy` or `silent` before the dispatch.
            Output::Auto | Output::Silent => search_with(lp, opts, brancher),
            #[cfg(feature = "tui")]
            Output::Fancy => {
                let name = std::path::Path::new(path)
                    .file_name()
                    .map_or(path.into(), |n| n.to_string_lossy());
                let mut rep = Fancy::new().with_colour(colour).with_title(&name);
                if let Some(flag) = opts.interrupt {
                    rep = rep.with_interrupt(flag);
                }
                let sol = search_reported(lp, opts, brancher, &mut rep);
                rep.on_done(&sol);
                sol
            }
            // A build without the full-screen display shows the progress log instead.
            #[cfg(not(feature = "tui"))]
            Output::Fancy => {
                let _ = colour;
                let mut rep = Familiar::new(lp, path);
                let sol = search_reported(lp, opts, brancher, &mut rep);
                rep.on_done(&sol);
                sol
            }
            Output::Familiar => {
                let mut rep = Familiar::new(lp, path);
                let sol = search_reported(lp, opts, brancher, &mut rep);
                rep.on_done(&sol);
                sol
            }
        }
    }
    let brancher = resolved
        .brancher
        .create()
        .map_err(|e| format!("the branching rule `{}`: {e}", resolved.brancher.name()))?;
    let output = output.on(
        std::io::IsTerminal::is_terminal(&std::io::stderr()),
        std::env::var_os("TERM").is_some_and(|v| v == "dumb"),
    );
    // A model with indicator constraints is searched by `solve_model`, which enforces them by
    // splitting on their binaries; it runs silent, with the rule the selection resolved.
    let sol = if model.indicators.is_empty() {
        dispatch(lp, &opts, brancher, output, entry.colour, path)
    } else {
        drop(brancher);
        let opts = opts.clone().with_brancher(resolved.brancher.clone());
        crate::mip::driver::solve_model(&model, &opts)
    };

    // The pinned contract, always: status + objective (the best VERIFIED incumbent, model sense).
    println!("status={}", sol.status.as_str());
    println!("objective={}", sol.objective);
    // What the answer rests on besides einheit itself: every plugin whose rows or points the
    // search used, and the separators whose rows it took on trust.
    if !sol.contributors.is_empty() {
        println!("plugins.contributed={}", sol.contributors.join(","));
    }
    if !sol.trusted.is_empty() {
        println!("plugins.trusted={}", sol.trusted.join(","));
    }
    if let Some(who) = &sol.proof_withdrawn {
        println!("plugins.proof_withdrawn={who}");
    }

    if stats {
        println!("stats.nodes={}", sol.nodes);
        println!("stats.wall_secs={}", sol.wall_secs);
        println!("stats.gap={}", sol.gap);
        println!("stats.lp_iters={}", sol.lp_iters);
        // the node-stream DSE recompute totals — the narrow-reopt routing bar's public
        // non-vacuity observables (batched pinned to the root share when the bar fires).
        println!("stats.lp_dse_recomputes={}", sol.lp_dse_recomputes);
        println!(
            "stats.lp_dse_batched_recomputes={}",
            sol.lp_dse_batched_recomputes
        );
        println!("stats.dive_solves={}", sol.dive_solves);
        println!("stats.fixprop_walks={}", sol.fixprop_walks);
        println!("stats.fixprop_found={}", sol.fixprop_found);
        println!("stats.fixprop_decisions={}", sol.fixprop_decisions);
        println!("stats.fix_propagate_flips={}", sol.fix_propagate_flips);
        println!("stats.fixprop_backtracks={}", sol.fixprop_backtracks);
        println!("stats.fixprop_repairs={}", sol.fixprop_repairs);
        println!("stats.fixprop_repaired={}", sol.fixprop_repaired);
        println!("stats.fixprop_stop={}", sol.fixprop_stop);
        println!("stats.fixprop_locks_stop={}", sol.fixprop_locks_stop);
        #[cfg(feature = "stats")]
        {
            // `seconds:found:objective`, one per installed incumbent, in order.
            let trail: Vec<String> = sol
                .incumbent_trail
                .iter()
                .map(|(at, objective, found)| format!("{at:.3}:{found}:{objective}"))
                .collect();
            println!("stats.incumbent_trail={}", trail.join(","));
            println!(
                "stats.incumbent_found_by={}",
                sol.incumbent_trail.last().map_or("none", |t| t.2)
            );
        }
        #[cfg(feature = "stats")]
        {
            let work = sol.fixprop_work;
            println!("stats.fixprop_secs={}", work.secs);
            println!("stats.fixprop_lp_solves={}", work.lp_solves);
            println!("stats.fixprop_lp_iters={}", work.lp_iters);
            println!("stats.fixprop_lp_secs={}", work.lp_secs);
        }
        println!("stats.sub_mip_kind={}", sol.sub_mip_kind);
        println!("stats.sub_mip_stop={}", sol.sub_mip_stop);
        println!("stats.sub_mip_fixed_share={}", sol.sub_mip_fixed_share);
        println!("stats.sub_mip_nodes={}", sol.sub_mip_nodes);
        println!("stats.sub_mip_runs={}", sol.sub_mip_runs);
        println!("stats.sub_mip_empty={}", sol.sub_mip_empty);
        println!("stats.sub_mip_carried={}", sol.sub_mip_carried);
        println!(
            "stats.closed_root={}/{}",
            sol.closed_root_rounds,
            u8::from(sol.closed_root_found)
        );
        println!("stats.closed_root_loop={}", u8::from(sol.closed_root_loop));
        println!("stats.sub_mip_found={}", sol.sub_mip_found);
        println!("stats.crossover_runs={}", sol.crossover_runs);
        println!("stats.crossover_found={}", sol.crossover_found);
        println!("stats.mutation_runs={}", sol.mutation_runs);
        println!("stats.mutation_found={}", sol.mutation_found);
        println!("stats.proximity_runs={}", sol.proximity_runs);
        println!("stats.proximity_found={}", sol.proximity_found);
        println!("stats.fra_stop={}", sol.fra_stop);
        println!("stats.fra_lp_iters={}", sol.fra_lp_iters);
        println!("stats.fra_found={}", sol.fra_found);
        println!("stats.fra_eq_refusal={}", sol.fra_eq_refusal);
        println!("stats.fra_eq_stop={}", sol.fra_eq_stop);
        println!("stats.fra_eq_found={}", sol.fra_eq_found);
        println!("stats.local_mip_runs={}", sol.local_mip_runs);
        println!("stats.local_mip_points={}", sol.local_mip_points);
        println!("stats.local_mip_found={}", sol.local_mip_found);
        println!("stats.local_mip_secs={}", sol.local_mip_secs);
        println!("stats.sub_mip_rate={}", sol.sub_mip_rate);
        println!("stats.dual_bound={}", sol.dual_bound);
        println!("stats.heur_incumbents={}", sol.heur_incumbents);
        println!("stats.fp_pumps={}", sol.fp_pumps);
        println!("stats.fp_found={}", sol.fp_found);
        println!("stats.node_retries={}", sol.node_retries);
        println!("stats.unresolved_nodes={}", sol.unresolved_nodes);
        println!("stats.node_resolves={}", sol.node_resolves);
        println!("stats.sb_probes={}", sol.sb_probes);
        println!("stats.sb_iters={}", sol.sb_iters);
        println!("stats.pseudocost_table={}", resolved.table);
        println!("stats.sb_budget={}", resolved.sb_budget);
        println!("stats.sb_allowance={}", resolved.sb_allowance);
        println!("stats.sb_budget_skips={}", sol.sb_budget_skips);
        println!("stats.sb_helped_probes={}", sol.sb_helped_probes);
        println!("stats.racers={}", sol.racers);
        println!(
            "stats.heur_worker={}",
            if sol.heur_worker { "on" } else { "off" }
        );
        println!("stats.donations={}", sol.donations);
        println!("stats.lp_refactorizes={}", sol.lp_refactorizes);
        println!(
            "stats.node_handle={}",
            if sol.node_handle { "on" } else { "off" }
        );
        println!(
            "stats.propagation={}",
            if sol.propagation { "on" } else { "off" }
        );
        println!("stats.prop_root_tightenings={}", sol.prop_root_tightenings);
        println!(
            "stats.clique_strengthening={}/{}/{}",
            sol.clique_rows_extended, sol.clique_rows_dropped, sol.clique_fixed
        );
        println!("stats.clique_reverted={}", u8::from(sol.clique_reverted));
        println!("stats.prop_tightenings={}", sol.prop_tightenings);
        println!("stats.prop_prunes={}", sol.prop_prunes);
        println!(
            "stats.reduced_cost_fixing={}",
            if sol.reduced_cost_fixing { "on" } else { "off" }
        );
        println!("stats.rcf_root_tightenings={}", sol.rcf_root_tightenings);
        println!("stats.rcf_tightenings={}", sol.rcf_tightenings);
        println!("stats.rcf_prunes={}", sol.rcf_prunes);
        println!("stats.rcf_refusals={}", sol.rcf_refusals);
        println!("stats.certified_bound_kept={}", sol.certified_bound_kept);
        println!(
            "stats.certified_bound_lowered={}",
            sol.certified_bound_lowered
        );
        println!("stats.restart_rcf_rounds={}", sol.restart_rcf_rounds);
        println!("stats.heur_jobs={}", sol.heur_jobs);
        println!("stats.heur_pool_joins={}", sol.heur_pool_joins);
        println!("stats.node_exchanged={}", sol.node_exchanged);
        println!("stats.heur_pool_jobs={}", sol.heur_pool_jobs);
        println!("stats.heur_pool_peak={}", sol.heur_pool_peak);
        println!(
            "stats.heuristic_budget_share=tree:{:.2}s sub-mip:{}/{:.2}s/{}",
            sol.heur_tree_secs,
            sol.heur_sub_mip_calls,
            sol.heur_sub_mip_secs,
            sol.heur_sub_mip_found
        );
        #[cfg(feature = "stats")]
        {
            // The average count of threads on each, over the wall: the search's threads are the
            // racers and the heuristics queue's own worker.
            let wall = sol.wall_secs.max(1e-9);
            let threads = sol.racers + usize::from(sol.heur_worker);
            let (heur, idle) = (sol.heur_secs / wall, sol.idle_secs / wall);
            println!("stats.threads={threads}");
            println!("stats.threads_tree_avg={:.2}", threads as f64 - heur - idle);
            println!("stats.threads_heur_avg={heur:.2}");
            println!("stats.threads_idle_avg={idle:.2}");
        }
        println!("stats.fj_stop={}", sol.fj_stop);
        println!("stats.fj_moves={}", sol.fj_moves);
        println!("stats.fj_runs={}", sol.fj_runs);
        println!("stats.tempering_rounds={}", sol.tempering_rounds);
        println!("stats.tempering_points={}", sol.tempering_points);
        println!("stats.cutoff_probes={}", sol.cutoff_probes);
        println!(
            "stats.cutoff_fixings={}/{}",
            sol.cutoff_fixings, sol.cutoff_fix_prunes
        );
        println!("stats.restarts={}", sol.restarts);
        println!("stats.restart_fixed={}", sol.restart_fixed);
        println!("stats.implied_integers={}", sol.implied_integers);
        println!("stats.objective_lattice={}", sol.objective_lattice);
        println!("stats.root_lp_bound={}", sol.root_lp_bound);
        println!("stats.root_cut_bound={}", sol.root_cut_bound);
        println!("stats.restart_preview_bound={}", sol.restart_preview_bound);
        println!("stats.root_cut_rounds={}", sol.root_cut_rounds);
        println!(
            "stats.root_cut_run_on_rounds={}",
            sol.root_cut_run_on_rounds
        );
        println!("stats.root_cuts={}", sol.root_cuts);
        println!("stats.root_cuts_gmi={}", sol.root_cuts_gmi);
        println!("stats.root_gmi_base_cuts={}", sol.root_gmi_base_cuts);
        println!("stats.root_cuts_agg={}", sol.root_cuts_agg);
        println!("stats.root_cuts_stalled={}", sol.root_cuts_stalled);
        println!("stats.root_cuts_clique={}", sol.root_cuts_clique);
        println!("stats.root_cuts_zerohalf={}", sol.root_cuts_zerohalf);
        println!("stats.root_cuts_dual_free={}", sol.root_cuts_dual_free);
        println!("stats.root_rows_live={}", sol.root_rows_live);
        println!("stats.root_tree_early={}", u8::from(sol.root_tree_early));
        println!(
            "stats.root_heuristics_beside={}",
            u8::from(sol.root_heuristics_beside)
        );
        println!("stats.root_cuts_plugin={}", sol.root_cuts_plugin);
        println!("stats.node_cuts={}", sol.node_cuts);
        println!("stats.node_cut_loops={}", sol.node_cut_loops);
        println!("stats.node_cuts_removed={}", sol.node_cuts_removed);
        println!("stats.node_cut_misfits={}", sol.node_cut_misfits);
        println!("stats.path_versions={}", sol.path_versions);
        println!("stats.path_rows_dropped={}", sol.path_rows_dropped);
        println!("stats.path_rows_returned={}", sol.path_rows_returned);
        println!("stats.path_full_returns={}", sol.path_full_returns);
        println!("stats.lazy_rows={}", sol.lazy_rows);
        let t = &sol.clique_table;
        println!(
            "stats.clique_table={}/{}/{}/{}/{}",
            t.cliques, t.row_cliques, t.extended, t.dominated, t.largest
        );
        println!("stats.clique_table_secs={}", t.secs);
        let l = &sol.last_root;
        println!("stats.last_root_cut_bound={}", l.cut_bound);
        println!("stats.last_root_cut_rounds={}", l.cut_rounds);
        println!("stats.last_root_cuts_clique={}", l.cuts_clique);
        println!("stats.last_root_cuts_zerohalf={}", l.cuts_zerohalf);
        let t = &l.clique_table;
        println!(
            "stats.last_clique_table={}/{}/{}/{}/{}/{}/{}",
            t.cliques, t.row_cliques, t.conflicts, t.equivalent, t.extended, t.dominated, t.largest
        );
        println!("stats.cmir_f0_max={}", opts.cmir_f0_max);
        println!(
            "stats.aggregation_rules={}",
            match opts.aggregation_rules {
                AggregationRules::Nearest => "nearest",
                AggregationRules::Signed => "signed",
            }
        );
        println!("stats.root_cut_freeze={}", opts.root_cut_freeze.as_str());
        println!("stats.root_cut_nnz={}", sol.root_cut_nnz);
        println!("stats.root_cut_secs={}", sol.root_cut_secs);
        println!("stats.root_cut_stop={}", sol.root_cut_stop);
        println!("stats.root_lp_secs={}", sol.root_lp_secs);
        println!("stats.root_lp_iters={}", sol.root_lp_iters);
        println!(
            "stats.root_lp={}",
            match opts.root_lp {
                crate::mip::RootLp::Dual => "dual",
                crate::mip::RootLp::Ipm => "ipm",
                crate::mip::RootLp::Race if sol.root_ipm.converged => "race:ipm",
                crate::mip::RootLp::Race => "race:dual",
            }
        );
        let ipm = &sol.root_ipm;
        println!("stats.root_ipm_iters={}", ipm.iters);
        println!(
            "stats.root_ipm={}/{}/{}/{:.3}/{:.3}/{:.3}/{}",
            ipm.system,
            u8::from(ipm.converged),
            u8::from(ipm.fell_back),
            ipm.analyze_secs,
            ipm.iterate_secs,
            ipm.crossover_secs,
            ipm.crossover_iters
        );
        println!(
            "stats.memory_limit_mib={}",
            sol.memory_limit.map_or(0, |b| b >> 20)
        );
        let tree = &sol.tree_memory;
        println!("stats.tree_nodes={}", tree.nodes);
        println!("stats.tree_chain_entries={}", tree.chain_entries);
        println!("stats.tree_open={}", tree.open);
        println!("stats.tree_basis_bytes={}", tree.basis_bytes);
        println!("stats.tree_bytes={}", tree.bytes);
        println!("stats.tree_reserved_bytes={}", tree.reserved_bytes);
        let spill = &sol.spill;
        println!("stats.spill={}", if opts.spill { "on" } else { "off" });
        println!("stats.spill_nodes={}", spill.spilled);
        println!("stats.spill_read_back={}", spill.read_back);
        println!("stats.spill_pruned={}", spill.pruned);
        println!("stats.spill_segments={}", spill.segments);
        println!("stats.spill_bytes={}", spill.bytes);
        println!("stats.spill_peak_nodes={}", spill.peak_nodes);
        println!("stats.spill_handed={}", spill.handed);
        println!("stats.spill_refused={}", spill.refused);
        println!("stats.spill_split={}", spill.split);
        println!("stats.spill_errors={}", spill.errors);
        println!(
            "stats.presolve={}",
            if sol.presolved.is_some() { "on" } else { "off" }
        );
        if let Some(((r0, c0), (r1, c1))) = sol.presolved {
            println!("stats.presolve_rows={r0}>{r1}");
            println!("stats.presolve_cols={c0}>{c1}");
        }
        println!("stats.postsolve_rejects={}", sol.postsolve_rejects);
        println!("stats.postsolve_repairs={}", sol.postsolve_repairs);
        println!("stats.parity={}", sol.parity.outcome.as_str());
        println!("stats.parity_rows={}", sol.parity.rows);
        println!("stats.parity_cols={}", sol.parity.cols);
        println!("stats.parity_tightened={}", sol.parity.tightened);
        println!("stats.parity_rank={}", sol.parity.rank);
        println!(
            "stats.probing={}",
            match (opts.probing_race, sol.probing.ran) {
                (true, _) => "race",
                (false, true) => "on",
                (false, false) => "off",
            }
        );
        println!("stats.probing_stopped={}", sol.probing.stopped);
        println!("stats.probing_probed={}", sol.probing.probed);
        println!("stats.probing_fixed={}", sol.probing.fixed);
        println!("stats.probing_tightened={}", sol.probing.tightened);
        println!(
            "stats.probing_partition_rows={}",
            sol.probing.partition_rows
        );
        println!(
            "stats.probing_partition_found={}",
            sol.probing.partition_found
        );
        println!("stats.probing_budget_spent={}", sol.probing.budget_spent);
        println!("stats.probing_stalled={}", sol.probing.stalled);
        println!("stats.probing_secs={}", sol.probing.micros as f64 * 1e-6);
        println!("stats.symmetry_stop={}", sol.symmetry.stop.as_str());
        println!("stats.symmetry_generators={}", sol.symmetry.generators);
        println!("stats.symmetry_moved={}", sol.symmetry.moved_columns);
        println!("stats.symmetry_leaders={}", sol.symmetry.leaders);
        println!(
            "stats.symmetry_leaders_not_binary={}",
            sol.symmetry.leaders_not_binary
        );
        println!("stats.symmetry_cuts={}", sol.symmetry.cuts);
        println!("stats.symmetry_fixed={}", sol.symmetry.fixed);
        println!("stats.symmetry_orbitopes={}", sol.symmetry.orbitopes);
        println!(
            "stats.symmetry_orbitopes_passed={}",
            sol.symmetry.orbitopes_passed
        );
        println!(
            "stats.symmetry_orbitopes_dropped={}",
            sol.symmetry.orbitopes_dropped
        );
        println!(
            "stats.symmetry_orbitope_fixed={}",
            sol.symmetry.orbitope_fixed
        );
        println!("stats.symmetry_lexred={}", sol.symmetry.lexred);
        println!("stats.lexred_tightenings={}", sol.lexred_tightenings);
        println!("stats.orbital_fixings={}", sol.orbital_fixings);
        println!("stats.orbital_prunes={}", sol.orbital_prunes);
        println!(
            "stats.conflict_learned_infeasible={}",
            sol.conflict.learned_infeasible
        );
        println!(
            "stats.conflict_learned_cutoff={}",
            sol.conflict.learned_cutoff
        );
        println!("stats.conflict_refused={}", sol.conflict.refused);
        println!("stats.conflict_prunes={}", sol.conflict.prunes);
        println!("stats.conflict_tightenings={}", sol.conflict.tightenings);
        println!("stats.conflict_dropped={}", sol.conflict.dropped);
        println!(
            "stats.conflict_learned_clauses={}",
            sol.conflict.learned_clauses
        );
        println!(
            "stats.conflict_refused_clauses={}",
            sol.conflict.refused_clauses
        );
        println!("stats.conflict_resolved={}", sol.conflict.resolved);
        println!("stats.conflict_reduced={}", sol.conflict.reduced);
        println!("stats.conflict_cuts={}", sol.conflict.cuts);
        println!(
            "stats.conflict_resolved_propagation={}",
            sol.conflict.resolved_propagation
        );
        println!("stats.symmetry_orbital={}", sol.symmetry.orbital);
        println!("stats.symmetry_choice={}", sol.symmetry.choice.as_str());
        println!("stats.symmetry_read_secs={}", sol.symmetry.read_secs);
        println!("stats.symmetry_vertices={}", sol.symmetry.sizing.vertices);
        println!(
            "stats.symmetry_path_depth={}",
            sol.symmetry.sizing.path_depth
        );
        println!("stats.symmetry_rounds={}", sol.symmetry.sizing.rounds);
        println!(
            "stats.symmetry_candidates={}",
            sol.symmetry.sizing.candidates
        );
        println!("stats.symmetry_secs={}", sol.symmetry.secs);
        println!(
            "stats.strengthened_coefficients={}",
            sol.strengthened.coefficients
        );
        println!("stats.strengthened_rows={}", sol.strengthened.rows);
        println!(
            "stats.implied_coefficients={}",
            sol.implied_strengthened.coefficients
        );
        println!("stats.implied_rows={}", sol.implied_strengthened.rows);
        println!("stats.implied_rounds={}", sol.implied_rounds);
        println!("stats.implied_aggregated={}", sol.implied_aggregated);
        println!("stats.implied_lifted={}", sol.implied_lifted);
        println!("stats.dual_aggregated={}", sol.dual_aggregated);
        println!("stats.paired_clique_rows={}", sol.paired_clique_rows);
        // Objective pinned to the BIT, printed DECIMAL — the one base-10 form shared with the LP
        // binary (`fp.obj_bits`); the gate decodes base-10 first and only refines when it agrees.
        println!("fp.obj_bits={}", sol.objective.to_bits());
    }

    if solution && !sol.x.is_empty() {
        for (name, v) in lp.col_names.iter().zip(&sol.x) {
            println!("sol.{name}={v}");
        }
    }
    // The best verified incumbent, whatever ended the search: it is a feasible point of the
    // original model even when a limit or Ctrl-C stopped the proof.
    if let Some(file) = solution_file {
        use crate::model::solution_file;
        let report = solution_file::Report {
            status: sol.status.as_str(),
            objective: sol.objective,
            iterations: sol.lp_iters,
            x: (sol.x.len() == lp.num_cols() && !sol.x.is_empty()).then_some(&sol.x[..]),
            duals: None,
        };
        let text =
            solution_file::render(solution_file::resolve(solution_format, &file), lp, &report);
        std::fs::write(&file, text).map_err(|e| format!("--solution-file {file}: {e}"))?;
    }
    Ok(())
}
