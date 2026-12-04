---
title: Release notes
description: What changed in each einheit release — new features, changed defaults, performance, fixes and removals.
---

This page lists the changes in each einheit release that affect users of the command-line solver,
the Rust crates and the Python package. The newest release is first. The same notes are the body of
each release on GitHub.

The MILP solver is a preview: its interfaces and defaults can change between releases.

<!-- scriv-insert-here -->

<a id='changelog-0.8.0'></a>
## 0.8.0 — 2026-12-04

### Upgrading

- The LP settings are reorganised so that one choice is one setting. `lp.use = "ipm"` replaces `lp.ipm.enabled`; `lp.ipm.crossover.mode` replaces the four crossover switches; `lp.simplex.method.use = "by_shape"` replaces `lp.simplex.node_shape_select`; `lp.simplex.presolve.mode = "strict"` replaces `lp.simplex.presolve.strict`; `lp.simplex.method.dual.slipstream.mode` replaces `slipstream.enabled` and `slipstream.force`; `lp.simplex.presolve.doubleton_fill_cap`, `lp.simplex.presolve.implied.free` and `lp.simplex.presolve.dual_pin` each replace a pair of switches; `lp.simplex.method.dual.ratio_test.positive_edge` and `lp.simplex.dive.pivot_budget` take their factor directly.
- Each per-model route is now the `auto` value of the setting it decides, and the `lp.simplex.adaptive` table is removed: `lp.simplex.method.dual.pricing.use`, `lp.simplex.method.dual.pricing.steepest.recompute`, `lp.simplex.factorization.rebuild.fill_clock`, `lp.simplex.factorization.update.scheme`, `lp.simplex.dualize.mode` and `lp.simplex.method.dual.phase1.use` take `"auto"`.
- Settings that shared a name prefix now sit in a table: `lp.ipm.crossover`, `lp.simplex.dualize`, `lp.simplex.dive` (formerly `lp.simplex.warm_start`), `lp.simplex.presolve.aggregator`, `lp.simplex.presolve.implied`, `lp.simplex.method.dual.ratio_test.absorb`, `lp.simplex.method.dual.phase1.boundflip` and `.costshift`, `lp.simplex.factorization.rebuild`, `.update`, `.spike`, `.invert` and `.adjacency`, `lp.simplex.solves.hyper`, and `lp.simplex.resync.margin` and `.period`. `ratio_test.bound_flip` is `ratio_test.long_step`.
- A setting from before the change is refused with its new name and, where its value changed shape, how the old value reads now. Rename it as the error says, or keep the file as it is and state `config_version = 0` at its top: einheit then reads it with the names release 0.7.0 used.

- The MILP search's heuristics, cut separators and lazy-constraint checks are each turned on or off by their own setting, and the lists are removed: `mip.heuristics.<name>.enabled`, `mip.cuts.<name>.enabled`, and `mip.heuristics."<plugin>.<item>".enabled` (likewise under `mip.cuts` and `mip.lazy`) for a plugin's item. `mip.heuristics.use`, `mip.cuts.separators.use` and `mip.lazy.use` are refused with the new settings named. A component's settings sit beside its switch, such as `mip.heuristics.pump_dp4.rounding`.
- Each feasibility pump is a heuristic of its own (`pump`, `pump_dp2`, `pump_dp3`, `pump_dp4`, `pump_exp`, `pump_penalty_add`, `pump_penalty_mul`); `pump_dp4` is on by default. Component names use underscores: `fix_propagate`, `sub_mip`, `zero_half`.
- MILP settings that shared a prefix now sit in a table: `mip.heuristics.queue` (with `post` and `pool`), `mip.heuristics.fix_propagate`, `mip.cuts.cmir.cover`, `mip.cuts.root.run_on`, `mip.presolve.symmetry`, `mip.memory.spill`, `mip.restart` (from `mip.search.restart`) and `mip.lp` (the root and node LPs, from `mip.root_lp` and `mip.search.node_lp`). `mip.heuristics.queue.mode = "beside" | "before"` replaces `mip.heuristic_queue.enabled`.
- `mip.branching.table` replaces `mip.branching.<rule>.table`, and `mip.restart.min_fixed_share` sets the share both restarts need, replacing `mip.search.restart.share` and `mip.probing.restart_share`. `mip.preview_notice` is `cli.preview_notice`. A settings file written for release 0.7.0 loads with its old names when it states `config_version = 0` at its top.

- A setting whose zero meant "disabled" takes `"off"` instead, and one whose zero meant a default takes a word: `mip.cuts.node.every`, `mip.cuts.node.age`, `mip.cuts.root.age`, `mip.cuts.root.path_age`, `mip.cuts.root.gap_share`, `mip.heuristics.budget_share`, `mip.heuristics.queue.post.yield`, `mip.probing.stall`, `lp.simplex.resync.margin.pivots` and `lp.simplex.resync.period.pivots` take `"off"`; `mip.heuristics.queue.post.below` takes `"auto"`; `mip.closed_root.unmoved_stall_rounds` takes `"shipped"`. Write `"off"` where a settings file set one of these to `0` to turn it off.
- Settings name their unit: `mip.cuts.root.floor_secs`, `mip.closed_root.floor_secs`, `mip.lp.root.ipm_head_start_secs`, `mip.exchange.interval_secs`, `mip.heuristics.queue.pool.poll_secs`, `mip.memory.spill.disk_limit_mib`, `mip.cuts.root.effort_factor`, `mip.cuts.root.run_on.work_factor`, `mip.cuts.node.rows_share`, `lp.simplex.resync.quiet_share` and `lp.simplex.presolve.aggregator.keep_share`.
- Settings named after internals are renamed: `steepest.max_rechoose_per_row`, `ratio_test.absorb.first_group_before_sort`, `slipstream.sparse_basic_update`, `factorization.shift_in_elimination`, `factorization.u_back_column_scatter`, `factorization.rewrite_touched_rows_only`, `solves.density_sampling` and `solves.drift_check`. Each old name is refused with its new one. A settings file written for release 0.7.0 loads with its old names when it states `config_version = 0` at its top.

- The Rust option structs name each field after the setting it holds, so a field and its key read the same. `einheit config` and every settings key are unchanged; only Rust code that builds `simplex::Options` or `mip::Options` by field needs the new names.
- `einheit::lp::simplex::Options`: `xb_resync_margin` → `resync_margin_pivots`, `xb_resync_period` → `resync_period_pivots`, `xb_resync_adaptive` → `resync_margin_adaptive`, `xb_periodic_adaptive` → `resync_period_adaptive`, `xb_adaptive_quiet_fraction` → `resync_quiet_share`, `xb_adaptive_skip_cap` → `resync_skip_cap`, `chuzr_set` → `slipstream_candidate_set`, `xfold_sparse` → `slipstream_sparse_basic_update`, `slipstream_route` → `slipstream_by_size`, `chuzr_cutoff_list` → `row_choice_cutoff_list`, `chuzr_list_lean` → `row_choice_lean_list`, `chuzr_sweep` → `row_choice_sweep`, `ft_update_column_u` → `column_driven_update`, `u_anchor` → `column_driven_anchor`, `adj_guard_consumption` → `column_driven_consumption_guard`, `ft_shift_rides_elim` → `shift_in_elimination`, `u_back_colscatter` → `u_back_column_scatter`, `eta_drift_rebuild` → `rebuild_on_drift`, `eta_work_clock` → `rebuild_work_clock`, `amortized_clock` → `rebuild_amortized_clock`, `col_obs_sampled` → `density_sampling`, `drift_check_alpha` → `drift_check`, `bfrt_flip_sparse` → `long_step_flip_sparse`, `dse_sweep_sparse` → `steepest_sweep_sparse`, `costshift_dual_strip` → `costshift_strip`, `phase1_strategy` → `boundflip_pace`, `phase1_seat_resync` → `boundflip_seat_resync`, `phase1_strip_recompute` → `costshift_strip_recompute`, `phase1_route_shift_share` → `phase1_auto_shift_share`, `node_shape_select` → `method_by_shape`, `g1_absorb_skip` → `absorb_first_group_before_sort`, `max_rechoose_per_m` → `max_rechoose_per_row`, `perturb_bound_flip` → `perturb_on_boundflip_phase1`. `Solution::slipstream_route` is now `Solution::slipstream_by_size`.
- `einheit::mip::Options`: `node_exchange_secs` → `exchange_interval_secs`, `node_exchange_batch` → `exchange_batch`, `spill_disk_limit` → `spill_disk_limit_mib`, `closed_root_stall_rounds` → `closed_root_capped_stall_rounds`, `closed_root_restart` → `closed_root_restart_stop`, `fixprop_flips` → `fix_propagate_flips`, `fixprop_backtrack` → `fix_propagate_backtrack`, `fixprop_repair` → `fix_propagate_repair`, `fixprop_before_cuts` → `fix_propagate_before_cuts`, `root_ipm_head_start` → `root_ipm_head_start_secs`, `cut_cmir` → `cmir_cuts`, `cut_gmi` → `gmi_cuts`, `cut_aggregation` → `aggregation_cuts`, `cut_aggregation_rules` → `aggregation_rules`, `node_cut_rows` → `node_cut_rows_share`, `restart_share` → `restart_min_fixed_share`, `probing_restart_share` → `probing_restart_min_fixed_share`, `heur_queue` → `heuristic_queue`, `heur_one_racer` → `heuristic_queue_one_racer`, `heur_queue_capacity` → `heuristic_queue_capacity`, `heur_queue_yield` → `heuristic_queue_post_yield`, `heur_queue_novelty` → `heuristic_queue_post_novelty`, `heur_queue_promise` → `heuristic_queue_post_promise`, `heur_queue_post_below` → `heuristic_queue_post_below`, `heur_min_value` → `heuristic_queue_post_min_value`, `heur_pool` → `heuristic_pool`, `heur_pool_poll` → `heuristic_pool_poll_secs`, `heur_pool_take` → `heuristic_pool_take`, `heur_pool_waiting` → `heuristic_pool_waiting`, `heur_workers` → `heuristic_pool_workers`, `heur_jumpers` → `heuristic_pool_jumpers`, `heur_jump_high` → `heuristic_pool_jump_high`, `heur_jump_low` → `heuristic_pool_jump_low`, `heur_budget` → `heuristic_budget_share`, `heur_time` → `heuristic_queue_time`, `sb_parallel_root` → `strong_branching_parallel_root`, `cutoff_probing` → `probing_cutoff`, `probing_after_restart` → `restart_probe_again`.
- `einheit::mip::cuts::RootCutStops`: `run_on_work` → `run_on_work_factor`, `effort_lps` → `effort_factor`, `effort_floor_secs` → `floor_secs`, `pool_nnz_share` → `pool_share`.

- Settings files carry a schema version: `einheit config` writes `config_version` at the top of the file it prints, and a file without it is read under the current names. A settings file written for release 0.7.0 keeps working when it states `config_version = 0`, and is read with the names that release used: each renamed setting is read under its new name, and settings that became one choice (for example `lp.simplex.presolve.strict` and `lp.simplex.presolve.mode`, or `mip.heuristics.use` and the per-heuristic switches) are read as that choice. A version-0 combination that version 1 cannot express is refused with its settings named.

- A one-racer search is not deterministic: its heuristics budget reads wall time, so the node count and, on a model with several optimal points, the point returned can vary from run to run. The status and the optimal objective value do not.

- The primal ratio test's setting is now `lp.simplex.method.primal.ratio_test.use`. The former key `lp.simplex.method.primal.ratio_test` is refused, and the error names the new key.
- The plugin ABI is at version 0.6 (release 0.7.0 shipped 0.4). einheit refuses to load a plugin built for another ABI version, so rebuild every plugin against this SDK.

- Building the Python package from a source checkout needs uv 0.6.7 or newer: upgrade uv before building. With an older uv first on `PATH`, the build now stops with a message naming the version it found instead of a maturin error.

- The einheit.form model file format is at version 10. Model files written by an earlier version are refused; write them again from the model with this version of einheit.form.

- `DualPricerRequests` has a second field, `loop_rule`; a struct literal that names only `tau` needs `..DualPricerRequests::default()`.

- **The Rust and Python problem types are renamed.** The problem type is `Model` and its builder `ModelBuilder` (formerly `Lp` and `LpBuilder`); the linear model with indicator constraints, formerly `Model`, is `IndicatorModel`. In Python, `einheit.Model` and `einheit.ModelBuilder`. There are no aliases for the old names: rename `Model` to `IndicatorModel` first, then `Lp` to `Model` and `LpBuilder` to `ModelBuilder`.
- einheit refuses a model with a matrix entry above 1e15 before it solves, and the error names the entries. Rescale such a model before solving it.

- `--racers` and `mip.racers` count only the threads that search the tree, and `--workers` (`mip.workers`) is every thread. Where you passed `--racers N` for N threads in all, pass `--workers N`: `--racers N` alone now runs N racers and one heuristic worker. Python's `racers=` changes the same way; pass `workers=`.
- The settings `mip.heuristics.queue.pool.workers` and `mip.heuristics.queue.pool.jumpers.count` are removed: use `mip.heuristic_workers` and `mip.jumpers`. A file or `--set` that still names them is refused with the new setting named.

### Added

- The documentation has a Release notes tab with a [page](https://docs.einheit.tech/release-notes/), back-filled for every release from 0.1.0. Each GitHub release carries its version's notes, and the PyPI packages link the page.

- A settings file can state the settings schema it was written for with a top-level `config_version` key. A file without it is read as the current version, 0, and a file that states a newer version than the binary reads is refused.

- Two `einheit mip` settings, `mip.closed_root.unmoved_stall_rounds` and `mip.closed_root.floor_secs`, set how long the closed-root loop may keep cutting after a root cut round that leaves the bound unchanged: the stalled rounds in a row that end it, and its least time budget in seconds. Both keep the previous loop by default.

- `StopReason::RefactorChurn` (`"refactor_churn"` in Python's `Solution.stop_reason`): the solve stopped because it rebuilt the factorization on most of its recent pivots. The command's status line reads "the factorization was rebuilt on most pivots — a numerical failure".

- `Solution::exact_cleanup_pivots` (`stats.exact_cleanup_pivots` in `--stats` output): the pivots that final cleanup pass took, zero when it did not run.

- An `einheit mip` setting, `mip.restart.rcf_until_stable`, repeats the root restart's reduced-cost fixing until it fixes nothing new, solving the root LP again over the bounds of each round, so that a degenerate root LP's other dual solutions fix columns too. It is off by default.

- `mip.heuristics.one_racer_budget_share` bounds the share of a one-racer search's time that the heuristics worker's work can take. The default is 0.05 of the racer's time on the tree, scaled by each heuristic's success like `mip.heuristics.budget_share`. It applies while `mip.heuristics.budget_share` is `off`.

- An `einheit mip` setting, `mip.presolve.symmetry.leaders_with_objective`, decides whether the Schreier–Sims cuts that order columns which are not binary are built on a model with an objective. Off, they are built only on a model without an objective, and the other symmetry handlings take those generators.

- An `einheit mip` setting, `mip.presolve.paired_cliques`, writes into the presolved model the cliques that pairs of big-M rows imply when their parts over two or more continuous columns cancel, such as the two rows that order a pair of potentials one way or the other, and presolves again. It is off by default.

- Two MILP settings hold the root restart where it costs more than it gives: `mip.restart.point_missing=false` keeps the tree where the bound leaves only the objective value next below the incumbent, and `mip.restart.same_incumbent=false` stops a restarted search from restarting again before it finds a better incumbent. Both default to `true`, the current behaviour.
- The options table now lists `mip.restart.rcf_until_stable`.

- A mutation neighbourhood for the MILP heuristics worker (`mip.heuristics.mutation.enabled`): after a heuristics job that found no better point, a sub-MIP searches the incumbent's neighbourhood with a random share of its integer columns fixed at their values. `--stats` reports `stats.mutation_runs` and `stats.mutation_found`.

- `mip.presolve.clique_strengthening` (off by default) rewrites set-packing rows before the root LP using the clique table: a row whose variables lie in a larger clique is replaced by that clique, a row another written clique already implies is dropped, and where a set-partitioning row's clique contains further variables, those variables are fixed to 0. The `--stats` line `stats.clique_strengthening` reports the rows extended, the rows dropped and the columns fixed.

- `IpmReport::factor_refused` and `stats.ipm.factor_refused` report an interior-point run that the system refused memory for its factor.

- `mip.cuts.aggregation.max_steps` (5) and `mip.cuts.aggregation.cuts_per_path` (1) set how far aggregated c-MIR extends one start row's path and how many cuts the path may give, one from each combination along it that separates.

- A neighbourhood rotation for the MILP heuristics worker (`mip.heuristics.lns_rotate`, default `false`): each node job searches one neighbourhood, RINS on every other job while it succeeds, otherwise the best by its success so far among RINS, the mutation of the incumbent and crossover.

- A guide, "Why did my solve stop?", shows how to tell a proof from a stop, how to read the reason behind an LP stop, and what to change for each, with a runnable example (`cargo run -p einheit --example solve_status`).

- Two plugin kinds for the built-in primal simplex: a **primal pricer** (`primal-pricer`), which chooses the entering variable, and a **ratio test** (`ratio-test`), which chooses the leaving row. Select them with `lp.simplex.method.primal.pricing.use` and `lp.simplex.method.primal.ratio_test.use`, with `Options::primal_pricer` and `Options::primal_ratio_rule` in Rust, or with `primal_pricer=` and `ratio_test=` in Python's `einheit.solve`. einheit keeps the solve correct whatever a plugin returns: a pick that may not enter is replaced by the largest reduced cost, and a leaving row whose step would push a basic variable past its bound is replaced by the Harris test's. See the [Primal pricer](https://docs.einheit.tech/plugins/kinds/primal-pricer/) and [Ratio test](https://docs.einheit.tech/plugins/kinds/ratio-test/) pages.
- The plugin SDK's Rust traits `PrimalPricer` and `RatioTest`, the C tables `EhPrimalPricerTable` and `EhRatioTestTable`, and the C++ classes `einheit::plugin::PrimalPricer` and `einheit::plugin::RatioTest`.

- A guide, "Re-solve an LP after changing it", shows how to re-solve after column bound changes with `reoptimize` from the previous solve's basis, with a runnable example (`cargo run -p einheit --example lp_resolve`).

- A guide, "Write, build and load your first plugin", creates a plugin crate with one observer, builds it as a library and loads it into the `einheit` command with `plugins.path` and `observers.use`.

- `mip.heuristics.mutation.carried`: a restarted MILP search that has found no incumbent of its own yet runs the mutation neighbourhood around the incumbent it carries over from before the restart, instead of waiting for its first incumbent.

- `mip.probing.cutoff_fixings`, on by default: the bounds a cutoff probe establishes when it does not prove the incumbent optimal are kept and applied at every node, since every point better than the incumbent satisfies them; when they fix enough of the free integer columns while a root restart is still due, the search restarts on them. `stats.cutoff_fixings` reports how many bounds the last probe left and how many nodes they proved empty.

- `mip.restart.pool` (default `false`): a restarted MILP search keeps the solution pool of the search before the restart, and its crossover pairs those points with the incumbent it carries until it finds one of its own.

- `mip.closed_root.needs_incumbent` (default `false`): the MILP closed-root loop keeps its relaxation only when the search holds an incumbent as the loop ends.

- `mip.heuristics.local_mip.feasible_first`: the MILP Local-MIP search scores its moves on the rows alone until it holds a point that meets every row. After that it adds the objective's term.

- The LP presolve setting `lp.simplex.presolve.propagation` chooses whether bound propagation sweeps the rows once per pass (`once`, the default) or repeats the sweep while a sweep fixes a column (`fixpoint`, at most 32 sweeps a pass). With `fixpoint` the reduced model depends less on the order the model lists its rows.

- `mip.closed_root.trigger = "lattice"`: the MILP closed-root loop also runs after a root cut loop that stalled with its bound on the objective's lattice, at least one step below the incumbent. On that path it runs up to `mip.closed_root.capped.stall_rounds` stalled rounds.

- einheit.form objectives can be stated at several priorities: `minimize(expr, priority=…, weight=…)` (and `maximize`) adds to an objective level, objectives at one priority are summed by weight, and the levels are solved lexicographically, highest priority first. `Solution.objectives` reports each level's optimum, and `FlatModel.secondary` holds the levels below the first. The Rust builder has `minimize_at` and `maximize_at`.

- `mip.heuristics.local_mip.escape_last` (off by default): at a local optimum, Local-MIP's escape step forbids only the reverse of the move just taken, as the published method does, instead of every column's tabu.

- The primal simplex setting `lp.simplex.method.primal.perturb_at_entry` widens the basic variables' bounds when phase 2 starts rather than after a degenerate stall.

- `mip.cuts.gmi.bases` (0, off, by default): in each root round that separates GMI cuts, the relaxation is also moved to up to this many other optimal vertices by small perturbations of the costs, and GMI cuts are separated at each and kept where they cut off their own vertex. `stats.root_gmi_base_cuts` counts them.

- MILP: `mip.closed_root.lattice_first_round` gives the closed-root loop that an unmoved first round lets in its capped streak of stalled rounds when the root bound sits on the objective's lattice below the incumbent.

- `mip.presolve.clique_strengthening = "moved"`: clique strengthening's rewrite is kept only when it raises the root LP's bound; otherwise the search goes on from the original model's root LP, warm-started from the rewritten one's basis. `stats.clique_reverted` reports a dropped rewrite.

- `mip.search.certified_node_bound` (off by default): a node's bound is checked against the Lagrangian bound of its LP's duals over the node's box, and the lower one is used, so a reduced cost inside the LP's optimality tolerance on a column with a wide box cannot prune a node that holds a better point. `--stats` reports `stats.certified_bound_kept` and `stats.certified_bound_lowered`.

  With it on, a solve can end `gaplimit` where the LP objectives alone would have closed the gap and reported `optimal`.

- MILP: `mip.presolve.symmetry.orbital_setwise` lets orbital fixing read the symmetry generators that map a node's 1-branchings onto themselves as a set, beside the pointwise stabiliser, so it fixes more columns at the nodes.

- `mip.heuristics.local_mip.walk = "published"` takes Local-MIP 2.0's walk: each side of a row is scored with its own weight, ties are broken by age, weights only grow, easy moves replace flips, the escape forbids only the last move's reverse, and the samples and tabu are the method's defaults. `default` is the earlier walk.
- `mip.heuristics.local_mip.first_search_passes` and `mip.heuristics.local_mip.first_stall_passes` (8,192 passes each) set the work Local-MIP's search from every column's bound nearest zero may spend in all and since it last improved.

- `mip.probing.partitions_shared` (off by default): the branches of a set-partitioning row that probing takes share the propagation of the zeros they have in common. The live members split in halves, one half is set to 0 for every branch in the other, recursively, so each member is set to 0 in about log₂ n boxes instead of n − 1.

- MILP: the progress log says when the search is in the root and when the tree starts. The `familiar` table has a `phase` column and prints a line for each step of the root: the root LP and its bound, the end of the root cut loop, the closed-root loop, a restart, and the start of the tree. The `fancy` display shows "in the root" or "in the tree" in its header and prints the same lines above the frame.
- MILP: `mip.cuts.root.early_tree` starts the tree before the closed-root loop runs. The other racers search while the loop runs, and the loop's cuts join the running search when it ends. `--stats` prints `stats.root_tree_early`.

- `DualPricerRequests::loop_rule` and `LoopRule`: a dual pricer can ask the dual simplex to run its own steepest-edge, Devex or Dantzig rule for it, with the loop's candidate lists, weight validation and recomputes. The built-in pricers declare their rules this way; a pricer that declares none makes every choice through `choose_leaving`, as before.

- MILP: `mip.probing.parallel` probes the binaries of the implied-strengthening rounds on every thread of the search's budget, each thread a share, before the racers start.

- MILP: `mip.heuristics.root_beside_tree` starts the tree before the root's heuristics run, so the other racers search while the lead runs fix-and-propagate from the root's point. Off by default. `--stats` prints `stats.root_heuristics_beside`.

- MILP: `mip.cuts.root.parallel` separates einheit's own cut families side by side in the root's cut loops, each on a thread that waits for work as the loop starts.

- MILP: `mip.cuts.implied_bound.enabled` separates implied-bound cuts below the root: for a row that holds one binary, the bound it puts on each of its other columns at either value of the binary. Off by default.

- Two `einheit mip` settings for the mutation heuristic: `mip.heuristics.mutation.adaptive` adapts the share of integer columns it fixes, fixing less after a neighbourhood that held no better point and more after one its budget ran out on; `mip.heuristics.mutation.root_stall_rounds` sets how many stalled rounds the mutation sub-MIP's root cut loop runs through.

- An `einheit mip` setting, `mip.heuristics.mutation.root` (off by default): the root's heuristics job also mutates the incumbent, round after round while a round finds a better point.

- An `einheit mip` setting, `mip.probing.pairs`: binary probing keeps the implications between binaries it finds and propagates them beside the rows in every later probe, so a probe also reaches an implication's contrapositive.

- `einheit`, `einheit lp` and `einheit mip` read gzipped instances: a file named `x.mps.gz` or `x.lp.gz` is decompressed as it is read, and the extension before `.gz` picks MPS or LP.

- `einheit mip` reads the `INDICATORS` section of an MPS file and solves the indicator constraints with the MILP search.
- For an optimal LP solve, `--solution-file x.json` writes the row duals (`duals`) and the reduced costs (`reduced_costs`) in the model's objective sense. They are `null` for a MILP solve and for an LP that did not end optimal. The `.sol` format stays primal-only.
- `einheit::lp::exact` re-checks a result in exact rational arithmetic with no tolerance: `certify_basis` decides whether a basis is exactly optimal, and `check_point` checks every bound, row and integrality requirement of a point and returns its objective as an exact fraction. The module is behind the new `exact` feature, which `mip` and the default build include.
- When the MILP search runs out of memory, it writes the worst open nodes to disk in batches and continues, instead of stopping with `memlimit` (`mip.memory.spill.enabled`, on by default; `mip.memory.spill.dir` and `mip.memory.spill.disk_limit_mib` choose where and how much). A racer with no node to spare hands an idle racer a spilled batch.
- `--stats` names the heuristic or search component that found each incumbent.
- The MIP progress table reports the root while it is still running.
- A plugin primal heuristic run at a node is told the node's depth and its bound changes: `Ctx::node_depth()` and `Ctx::node_bounds()` in the Rust SDK, and `node_depth`, `node_bounds` and `n_node_bounds` appended to `EhMipCtx`.
- `mip.heuristics.sub_mip_time_share` (0.1) sets the share of the remaining solve time that a sub-MIP, a crossover or a closed-root RENS may spend, at most 10 s.
- Python: `LpReopt.set_root_edge_weights` passes the root's dual steepest-edge weights to a warm re-solve, `LpReopt.reoptimize` takes `dual_form` and `dual_steepest_edge`, and `Solution` reports `reopt_form`, `reopt_race`, `reopt_race_work` and `tau_abort`.
- The interior-point report and `--stats` name the crossover arm that produced the answer, and `stats.iters_total` counts the pivots of an abandoned bound-flip phase 1.
- New MILP settings whose defaults keep the previous search: an age for the root pool's rows (`mip.cuts.root.age`, `mip.cuts.root.path_age`), a root cut loop that runs on past its stall while its bound still rises (`mip.cuts.root.run_on.enabled`), a stall rule that also counts fractional columns (`mip.cuts.root.stall_fracs`), lexicographic reduction for symmetries (`mip.presolve.symmetry.lexred`), a racing probe that races again after a restart (`mip.restart.probe_again`), when a root restart may still fire once the tree has run (`mip.restart.late`), and a `capped` trigger for the closed-root loop (`mip.closed_root.trigger`).

- `einheit mip` takes four thread options, each also a setting: `--workers` (`mip.workers`), every thread of the search; `--racers` (`mip.racers`), the workers that search the tree; `--heuristic-workers` (`mip.heuristic_workers`), the workers that run the heuristics queue; and `--jumpers` (`mip.jumpers`), racers that visit the heuristics queue while it is full. `--racers` and `--heuristic-workers` take a count, a fraction of the workers or `auto`; `--jumpers` takes a count, a fraction of the racers or `auto`. Python's `einheit.solve` takes them as `workers`, `racers`, `heuristic_workers` and `jumpers`.
- Thread options that do not add up are refused before the search starts, with the values named: racers and heuristic workers that do not sum to the workers, a part larger than the workers, no racer left on the tree, or jumpers without the heuristics worker pool. Python raises `ValueError`; a library search ends with status unknown and says why.

- Three modelling guides, each a small version of a problem from practice with a PuLP example: vehicle routing, a virtual power plant, and gate assignment.

### Changed

- `einheit config` prints the shipped value of every LP setting; none prints as chosen inside the library any more.
- `lp.simplex.presolve.aggregator.fill_cap` and `row_fill` no longer turn the aggregator on, and a cap given alone keeps the other cap's shipped value. `lp.simplex.factorization.update.column_driven.enabled = false` turns off the anchored store and the consumption guard with it.

- Every on/off setting takes `true` or `false` and `einheit config` prints it that way; `"on"` and `"off"` are still accepted.

- A one-racer search no longer spends nearly all of its time in sub-MIPs that find nothing.

- The MILP search restarts from its root by default (`mip.restart.enabled`): once an incumbent exists and the root LP's reduced costs and the rows fix at least a fifth of the free integer columns, the search starts over on that smaller model, presolved again. The restarted search carries the incumbent as a point of its own model for its neighbourhood heuristics (`mip.restart.reference`, also on). Some models now prove that capped before. Setting both to `false` restores the previous search.

- The MILP heuristics worker runs the mutation neighbourhood by default (`mip.heuristics.mutation.enabled`): after a heuristics job that finds no better point, a sub-MIP searches the incumbent's neighbourhood with a random share of its integer columns fixed. On models the search does not prove within its time limit it usually ends with a better point. Set it to `false` for the previous search.

- einheit-form's lazy cuts (subtour elimination for the `Circuit` structure's DFJ formulation) run inside einheit-mip's search instead of in a loop that solved the model again after each round. The search asks each lazy separator about every point it would accept as its incumbent and adds the inequalities the point violates, so one solve proves the optimum of the completed formulation. The `rounds` setting now bounds the root cut loop and the column loop only.

- The MILP search runs conflict analysis by default (`mip.search.conflict.enabled`, `mip.search.conflict.shorten`): a node whose LP is infeasible or reaches the incumbent's bound leaves a learned row that prunes other nodes. On models with an objective, symmetric continuous or general-integer columns are handled by orbital fixing instead of symmetry cuts (`mip.presolve.symmetry.leaders_with_objective` defaults to `false`). Some searches finish with far fewer nodes. Setting the three back restores the previous search.

- The MILP root cut loop selects cuts faster on models with long cuts: its parallelism test reads each candidate's norm once and compares cuts through a dense scatter. It accepts and rejects the same cuts as before. On nursesched-sprint02, a 26-round loop with zero-half and clique cuts takes 5.3 s instead of 10.4 s.

- MILP: the rounds on probing's results run in their `lift` mode by default (`mip.presolve.implied_strengthening = "lift"`), and one side of one probe may spend ten passes over the nonzeros (`mip.probing.side_passes = 10`). A search the root restart starts on the racing probe's bounds probes every binary first, substitutes out the binaries both sides fix to opposite values, tightens one-sided rows and lifts a probed binary into the rows its side leaves slack. `"off"` and `1` give the previous behaviour.

- The primal simplex now widens its basic variables' bounds when phase 2 starts, by default. Degenerate models it used to run to the iteration limit, such as Netlib's `pilot.ja`, now solve. Set `lp.simplex.method.primal.perturb_at_entry=off` for the previous behaviour.

- MILP: when the closed-root phase runs (`mip.closed_root.enabled = true`; it is off by default), `mip.closed_root.trigger` defaults to `"lattice"`. The closed-root loop also runs after a root cut loop that stalled with its bound on the objective's lattice below the incumbent. `"first-round"` gives the previous behaviour.

- MILP: the root's cut separators also run below the root by default, at every third node a racer takes from its frontier (`mip.cuts.node.every = 3`), backing off on a search where they add no rows (`mip.cuts.node.backoff = true`), and a row they add leaves the relaxation once no node LP has had it binding for 4,000 nodes (`mip.cuts.node.age = 4000`). `mip.closed_root.lattice_first_round` is on by default. `mip.cuts.node.every = 0` and `mip.closed_root.lattice_first_round = false` give the previous behaviour.

- Clique strengthening rewrites the first search's root only; a restarted search no longer rewrites again, which cut probing's rounds short there.

- MILP: Local-MIP scores its moves on the rows alone until the search holds a point that meets every row, and adds the objective's term from then on (`mip.heuristics.local_mip.feasible_first = true`, now the default). `false` gives the previous behaviour.

- MILP: `mip.presolve.symmetry.orbital_setwise` is on by default. `false` gives the previous behaviour.

- The closed-root phase is off by default (`mip.closed_root.enabled=false`). On today's defaults it finds no point on the stalled roots it fires on, and costs them time. `mip.closed_root.enabled=true` restores it; the other `mip.closed_root.*` settings in these notes shape the phase once it is on.

- MILP: `mip.cuts.root.early_tree` is on by default. `false` gives the previous behaviour.

- The `fancy` display of `einheit mip` draws two plots of the incumbent and the dual bound: an overview of the whole solve, and a zoom on its last quarter fitted to the values there. The overview marks the rows and the time the zoom covers, and both time axes mark where the tree started. The display now needs a terminal at least 23 lines tall.

- MILP: `mip.cuts.root.parallel` is on by default. `false` gives the previous behaviour.

- `einheit mip` now checks the relative gap limit (`--mip-gap`) as soon as the root LP is solved. When an incumbent found during the root LP is already within the limit of the root LP's bound, the search stops there with status `gaplimit` and reports the root LP's objective as its bound, instead of running the root's cut loops and heuristics first.

- The mutation heuristic now adapts how much of the incumbent it fixes, runs its sub-MIP's root cut loop through 10 stalled rounds, and mutates the incumbent a restarted search carries (`mip.heuristics.mutation.carried` is now on by default). On models whose better points lie farther from the incumbent than the old fixed neighbourhood reaches the search now finds and proves the optimum.

- Local-MIP chooses its walk by its start by default (`mip.heuristics.local_mip.walk=by-start`): Local-MIP 2.0's walk from a start that breaks a row, the default walk from a start that meets every row. `published` takes the published walk from every start, and `default` the earlier walk.

- `einheit mip` conflict analysis now resolves each learned row along its node's path by generalized resolution, and adds the short resolvents over integer variables to the node LPs as cuts, which leave once they stop binding. On models where a few binaries open continuous capacity the search tree is markedly smaller. The new setting `mip.search.conflict.resolve=false` turns it off.

- The MIP presolve substitutes a continuous column out of an equation also where its bounds are not implied by the row, and keeps the row as the bound those bounds put on the rest of it (`mip.presolve.substitution.keep_row`, new, on by default). A column with a cost is substituted this way only when it sits in no other row, and a column with a variable bound only when the substitution adds no nonzero.

- `einheit mip` turns `mip.probing.pairs` on and the partition pass of the second racing probe (`mip.probing.partitions`) off by default. Models whose probing fixes many binaries through chains of implications, such as set-partitioning models, finish probing sooner; `mip.probing.partitions=true` and `mip.probing.pairs=false` restore the previous behaviour.

- The MILP search handles symmetry by default (`mip.presolve.symmetry.enabled`): it finds the model's symmetries and breaks them with cuts, orbitope fixings and orbital fixing at the nodes. The optimal value does not change; which optimal point is returned can.
- Local-MIP runs by default on the heuristics worker (`mip.heuristics.local_mip.enabled`): once before feasibility jump, then from each new incumbent.
- The MILP search counts continuous columns that are implied integers in the objective lattice it prunes by (`mip.presolve.implied_integers`, on by default).
- Coefficient strengthening runs by default before the search (`mip.presolve.coefficient_strengthening`).
- Reliability branching bounds the LPs strong branching may spend below the root (`mip.branching.reliability.sb_allowance`, 0.5; `off` removes the bound), and its score counts how often earlier branchings on a column were cut off (`mip.branching.reliability.cutoff_history`, on).
- The descent pump DP4 is the default feasibility pump (`mip.heuristics.pump_dp4.enabled`); the classic pump is off by default and rounds by propagation when selected.
- The heuristics queue holds up to 64 node jobs sorted by their chance of finding a better point, and the racers work it as a pool beside one standing worker (`mip.heuristics.queue.capacity`, `mip.heuristics.queue.pool.*`).
- The primal simplex uses the Harris ratio test by default (`lp.simplex.method.primal.ratio_test.use = "harris"`), in LP solves and in the search's node LPs.
- A long warm re-solve in the MILP search restarts from the root's basis when that basis is closer (`lp.simplex.dive.root_restart`, on by default).

- `einheit mip --output fancy`, the default on a terminal, is now a full-screen display on the terminal's alternate screen. It redraws without flicker and keeps the cursor hidden. It shows the incumbent, the dual bound and the gap, what the threads do, the heuristics queue, two plots of the incumbent and the dual bound, and a log of the search's steps, each new incumbent with what found it, and the search's messages. When the search ends, the screen closes and the log and a summary line are printed. The display needs a terminal of at least 60 columns and 20 lines.
- While the full-screen display is open, `q`, `Esc` or `Ctrl-C` stops the search, which reports its best solution. A second `Ctrl-C` quits at once with exit status 130, and `Ctrl-L` redraws the screen.
- `einheit::mip::Fancy` needs the new `tui` feature, which is on by default. `Fancy::headless` records a search without drawing, and `einheit::mip::restore_terminal` gives the terminal back after a display took it.
- A `Reporter` has two new hooks with default bodies: `on_incumbent_by` names what found each new incumbent (such as `leaf`, `dive` or `sub-mip`) and calls `on_incumbent` by default, and `on_queue` receives a `HeuristicsQueue` snapshot before each progress tick. Reading the snapshot takes no lock, so it does not slow the search.

- The settings file format is version 2. A file that states `config_version = 1` is read as before: its `mip.racers` becomes `mip.workers`, and its `mip.heuristics.queue.pool.workers` and `mip.heuristics.queue.pool.jumpers.count` become `mip.heuristic_workers` and `mip.jumpers`. A file without a version is read as version 2.
- PuLP's and Pyomo's `threads` option sets the workers.
- The default split is unchanged: one worker per physical core, one of them a heuristic worker.

- The MIT license names Dennis Cost and Max Würschmidt as the copyright holders.

### Performance

- MILP: the probing rounds a restarted search runs before its root probe on every thread by default (`mip.probing.parallel=true`), so the restarted root starts sooner. `false` gives the previous behaviour.

- The MILP symmetry detection is faster: it refines its partitions incrementally, searches generators on one partition with an undo trail, avoids a sort, and the Schreier–Sims step works only over the columns the generators move.
- A packing orbitope leaves the root model symmetric for the heuristics, and the choice between the Schreier–Sims chain and orbital fixing is made once at the root.
- A node's bound tightenings are stored as packed entries, so the MILP search tree takes less memory.
- Presolve removes one sweep's fixed columns from their rows in a single pass.
- Probing takes the set-partitioning row with the fewest live members next.
- Parallel tempering draws its moves from a sum tree.
- The root LP race's dual-simplex arm resumes in place after its cut rounds.

### Fixed

- The dual simplex no longer runs to the iteration limit on a model whose rows span many orders of magnitude when scaling is off (`lp.simplex.scaling.enabled = false`). When it rebuilds the basis factorization on one pivot in four or more over 500 pivots, it stops and reports the stop reason `refactor_churn`, a numerical failure, in a few hundred pivots.

- An LP solve no longer reports an optimum slightly above the true one when many columns with wide bounds end with reduced costs just inside the optimality tolerance. When those columns could together still improve the objective by more than one part in a billion, the simplex runs one more cleanup pass that prices them out. On the Mészáros model delf000 the reported optimum moved from 3.076312045469 to 3.076298389112.

- A restarted MILP search whose presolve left no integer column reported its LP's point as the optimum even when the incumbent it started from was better. It now reports the incumbent. This affected solves with `mip.restart.enabled` set to `true`.
- After a restart, the solve's statistics now include the first search's heuristic runs, level-2 imports, node cuts and plugin contributors, not only the restarted search's.

- A MILP solve whose restarted search stopped at a limit before its root finished reported an infinite gap. It now reports the bound the search before the restart proved, and the gap to it.

- A search that spills open nodes under a memory limit no longer stops with `memlimit` when the system refuses the buffer for one batch: the batch is split in halves and donated, down to 64 open nodes. `SpillReport::split` and `stats.spill_split` count the splits.
- A racer no longer takes back a spilled batch whose bound only ties its own best open bound, and a racer whose tree is still above its spill's low water leaves the spilled batches where they are while it has open nodes of its own. Under a tight address-space limit fewer spilled nodes come back, and fewer searches stop because a racer had no memory to store a batch it took back.

- An interior-point solve whose Cholesky factor does not fit in memory no longer aborts the process: the refused allocation ends the interior-point iterations and the dual simplex solves the model. In a MILP root LP race the interior-point arm ends this way and the race continues with the dual simplex.

- A restarted MILP search that found a point at the bound the search before the restart had proved kept searching until the time limit. It now stops with the point proved optimal.

- A lazy formulation solved with few `rounds` could return a point outside its formulation as optimal: `rounds = 0` on a DFJ tour returned two subtours. The answer no longer depends on `rounds`.

- The warm-start example on the library's entry-points page solves the parent without presolve, so its basis fits the model `reoptimize` is given.

- A MILP solve stopped by a limit before the search had a bound of its own reported the incumbent's objective as its dual bound. It now reports the root LP's bound, or no bound when the root did not finish.

- The MILP symmetry detection no longer panics on a model with an explicit zero coefficient on a binary column. Such a model could come from the input file or from a presolve that tightens a coefficient to zero.

- MILP: a search that restarted could return a worse point as optimal when the incumbent it carried did not lie on the restarted model's objective lattice. The prune cutoff now keeps the lattice value next below any incumbent.

- A Local-MIP search is no longer ended by its own point: its points are polished before they are installed, and a polished incumbent below the search's point used to stop the search as if another component had found it.

- An LP whose primal cleanup, after the dual simplex, stopped at a phase-1 minimum it could not certify no longer ends with "returned point failed the feasibility audit". The cleanup first rebuilds the factorization with a stricter pivot threshold and keeps pricing. On Mészáros `stat96v1` the solve now runs to its time limit.

- The dual simplex no longer takes a pivot that is small against its row but clears the absolute size check because the row is large, when the entering column cannot resolve it. On a nearly singular basis such a pivot could disagree in sign between its row and its column and break the next factorization.

- An LP-format file with a number written with a signed exponent, such as `8.73e-5` or `1E+3`, no longer fails to parse with `expected a number`.

- A MILP solve with several racers could report a wrong optimum on a model whose symmetry goes to orbital fixing: a node passed between racers lost its branching decisions. Orbital fixing also now holds every branched column that is not fixed at 0, not only those fixed at 1.
- A root restart no longer carries an orbitope into a model whose presolve kept only one optimum.
- An LP solved without scaling could stop `Optimal` at a vertex below the optimum when a row's entries were large: an optimum reached without scaling is now checked against each row's scale, and the model is solved again scaled when a row fails.
- Presolve tracks the rounding error of costs moved by substitution, so the empty-column and dominated-column rules no longer read a rounding residual as a cost's sign.
- Primal phase 1 declares a model infeasible only on a certified Farkas ray, hands a model it cannot prove infeasible to the dual simplex, and breaks a degenerate stall by widening the basic variables' bounds. The primal cleanup after the dual does the same when it stalls at a degenerate vertex, so models that ran to the iteration limit now solve.
- The dual simplex refuses a pivot below the resolution of its entering column, chooses again after a factorization repair changes the basis, and declines a singular repair that would repeat one it already made in the same solve. Node LPs that ran to their iteration limit now end and are retried cold.
- A node LP whose warm start stops for no attributed reason is solved cold, instead of ending the search as `unknown`.
- A point from the presolved MILP search that the original model rejects by a hair is re-solved onto the original model instead of being dropped.
- The gap limit halts a search with several racers as soon as an incumbent within the gap is found.
- A sub-MIP races only the threads its caller grants, and a node's cold retry runs on what is left of the node's time limit.
- A refused memory allocation ends the MILP search with `memlimit` instead of aborting.
- In a one-racer search, the node jobs' sub-MIPs centre on the incumbent, and `stats.heur_incumbents` counts only installed points.
- A search proved during its root LP reports its root.
- Local-MIP's lift pass takes a bounded number of sweeps.
- After a failed crossover, the interior-point method's fallback runs on the time that remains, and the iterate the last step leaves is checked for convergence.
- The interior-point report, its counters and the solve label describe the path that produced the answer, and `--stats` prints its regularized pivots.
- `einheit config` reads and prints the `mip.*` settings given with `--config` and `--set`.
- A closed standard output ends einheit quietly instead of panicking.

- `einheit mip` no longer accepts a point that breaks a row with a large activity by more than the feasibility tolerance. A row is now held to `feas_tol` of its range, not `feas_tol` times its activity, which on a row with an activity in the hundreds of millions admitted a violation in the hundreds and let two infeasible MIPLIB models be reported feasible.

- `einheit config` now prints the reliability branching rule's own settings (`sb_budget`, `sb_allowance`, `sb_allowance_free`, `chain` and `cutoff_history`) with their defaults. A file it printed for a run that set both `mip.branching.reliability.parallel_root` and one of those settings declared the same table twice and could not be read back with `--config`; it is now one table.
- The Probing page gives `mip.probing.side_passes` its shipped default of 10.

<a id='changelog-0.7.0'></a>
## 0.7.0 — 2026-11-21

### Added

- New MILP cut settings, all off by default: `mip.cuts.cover_choice = "knapsack"` takes the most violated cover of each row, `mip.cuts.cover_compete` keeps one cover cut per base row, `mip.cuts.selection = "hybrid"` ranks cuts by a combined efficacy, parallelism and objective score, and `mip.cuts.root.gap_share` stops the root cut loop by the share of the gap to the incumbent it has closed. `mip.cuts.gmi.rounds` limits Gomory mixed-integer cuts to the first rounds of the root loop.
- Lifted knapsack cover and flow cover cuts (`mip.cuts.cover`).
- Coefficient strengthening before the search (`mip.presolve.coefficient_strengthening`, off by default) and dual aggregation of binaries that gate a variable (`mip.presolve.dual_aggregation`).
- Orbitopal fixing on full orbitopes under symmetry handling (`mip.presolve.symmetry_orbitopes`).
- New primal heuristics on the heuristics worker: feasibility jump, crossover from a pool of earlier incumbents, Local-MIP (`mip.local_mip`, off by default), proximity search (`mip.proximity`, off by default), and feasible rounding over the root's inner parallel set (`mip.feasible_rounding.enabled`, off by default; `mip.feasible_rounding.equalities` eliminates integer equalities first).
- The feasibility pump offers the named variants from the literature, including the propagation rounding of feasibility pump 2.0. The pumps and parallel tempering are items of the heuristics list (`mip.heuristics`).
- Fix-and-propagate can repair a contradicting fixing (`mip.fix_propagate.repair`, off by default).
- Probing can probe set-partitioning rows (`mip.probing.partitions`).
- A plugin heuristic can solve a modified copy of its LP.

### Changed

- `einheit mip` is configured only by `mip.*` settings, given with `--config` or `--set`. The search flags are removed; `--racers` stays a flag.
- The feasibility pump runs by default.
- Lifted cover cuts are on by default outside the closed-root phase.
- The heuristics queue runs on a worker thread by default. A search with one racer runs the heuristics on that racer.
- The root LP races the dual simplex against the interior-point method. The interior-point method starts after a head start for the dual simplex (`mip.root_ipm_head_start`, 1 s).
- Messages, the progress display and thread names say `einheit mip` instead of `einheit-mip`.

### Performance

- The dual simplex is faster on large LPs: the leaving-row scan skips blocks of feasible rows, a substitution pivot clears its row or its column, refactorization follows an amortized clock instead of a fixed count, the forward solve stops at an exact zero, and the dual ratio test reads fewer entries.
- Probing yields to the root LP and probes partition rows in its second pass.
- Fix-and-propagate skips rows whose activity bounds prove them idle.
- The parity check fixes the columns its system determines.
- The sub-MIP uses RENS while the only incumbent comes from feasibility jump.

### Fixed

- A cover cut could cut off the optimal solution: a cover must now exceed its right-hand side by the feasibility tolerance, and a lifted cover coefficient no longer depends on a rounding error.
- A MIP solve writes `--solution-file`, and Ctrl-C stops it and reports its best incumbent.
- Any time limit is accepted without a panic, and a spent time limit gives a sub-MIP no time instead of a negative deadline.
- Points from a sub-search are polished at the LP vertex, so none reports an objective past the optimum.
- The progress display starts its dual-bound plot at the root bound.
- The MIP examples require the `mip` feature.

<a id='changelog-0.6.0'></a>
## 0.6.0 — 2026-11-03

### Added

- The MILP solver is public as a preview. `einheit` solves mixed-integer models from the command line, the Rust crate and Python, with presolve, domain propagation, probing, root cutting planes (c-MIR, GMI, clique and zero-half cuts), primal heuristics, reliability branching and a parallel search that races one searcher per physical core by default.
- One `einheit::solve` solves every kind of model; `einheit::solve_with` takes options.
- A plugin system: plugins are shared libraries loaded through a C ABI, with SDKs for Rust, C and C++. Plugins can provide LP backends, dual pricers, observers, controllers, branchers, primal heuristics, cut separators and lazy-constraint checks. `cargo einheit` installs, lists, updates, removes and syncs plugins, and `einheit plugin` builds a binary with plugins compiled in.
- `einheit.form`, a modeling layer for Python and Rust, as a preview, including indicator constraints.
- An interior-point method with crossover (`lp.ipm.enabled`). The MILP root LP can be solved by it.
- Callbacks and plugins for Python.
- `einheit mip` reads `--config` and `--set`, and every MIP search option is a `mip.*` setting.
- A live progress display for MIP solves, with a gap plot, on a terminal by default. It follows `--color`, `EINHEIT_COLOR` and `NO_COLOR`.
- Coloured `--help` for every subcommand.
- A MIP solve stops at a memory limit with status `memlimit` instead of aborting.
- Indicator constraints in the MILP solver.

### Changed

- The workspace publishes three crates: `einheit`, `einheit-plugin-sdk` and `cargo-einheit`. Code that used an engine crate directly moves to these paths: `einheit_lp::X` to `einheit::lp::X`, and `einheit_good_lp::einheit` to `einheit::good_lp::einheit`. `einheit-lp` and `einheit-good-lp` are no longer published.
- `einheit` is the only binary.
- Release builds use Cargo's default release settings; the `dist` profile is the one einheit ships and benchmarks with.
- `einheit --version` no longer prints a separate MILP line.
- The MPS reader reads an integer column with an unbounded marker as binary, as MIPLIB does.

### Performance

- The interior-point method switches from the normal equations to the augmented system when the normal equations lose accuracy.
- The sparse LU kernels and the forward and backward solves do less work per pivot.

### Fixed

- The primal simplex no longer cycles in phase 2.
- A racer that panics stops the race, so the panic is reported instead of hanging.
- A gap stop whose open bounds already meet the incumbent reports optimal.
- An MPS comment is a `*` in column 1 only, so a vector named `*RHS*` is read as data.

<a id='changelog-0.5.0'></a>
## 0.5.0 — 2026-09-23

### Added

- Solver settings from a TOML file (`--config`) and from `--set key=value`.
- A full `--help` generated from one option table, and `--solution-file`.
- A readable solve summary on a terminal, with a live status line while the solve runs. Piped output keeps the plain report.
- A progress hook on the LP solve, called at refactorizations and at the end of each phase.
- A Modeling section in the documentation, with Pyomo and good_lp examples.

### Changed

- Solver settings are set only with `--config` or `--set`. The algorithm flags are removed.
- Warm re-solves on models with more rows than columns can race onto the LP dual of the model.
- Every crate and the Python wheel carry the licence text. The published crate READMEs lead with installation and link the documentation.

### Performance

- The dual simplex's leaving-row choice reads a maintained candidate list.
- A warm re-solve inherits its parent's steepest-edge weights.
- The sparse solves, the factorization and the bound-flipping ratio test do less work per pivot.
- Presolve removes the redundant forcing-row rule and allocates less per row.

### Fixed

- Phase 1 rebuilds its candidate list after it moves basic variables.
- The dual small-pivot floor no longer refuses every row it protects.

<a id='changelog-0.4.0'></a>
## 0.4.0 — 2026-09-18

The first release published to crates.io and PyPI.

### Added

- A persistent warm-start handle for re-solving a modified LP from its last basis, from Rust and Python.
- A wall-clock deadline on `solve` and `reoptimize` in Python, and the reason a solve stopped.
- The good_lp integration is on by default.
- The documentation site hosts the Rust and Python API references.

### Changed

- The MILP engine is separate from the `einheit` crate and has its own binary.
- A warm re-solve prices on a fresh Devex framework by default.

### Performance

- Presolve adds certified implied bounds, a dominated-column rule, and implied-free tests on each side of a pivot.
- A packed Forrest–Tomlin update scheme is the default.
- The hyper-sparse solves pass on the numeric support of their results.
- The dual ratio test absorbs a boxed candidate's sign crossing.

### Fixed

- The library solve applies `Options::scale`, as the command line does.
- The final audit judges each row against its own rounding floor.
- A singular warm-start basis falls back to the all-logical start instead of being repaired.
- Presolve judges a cancellation against its own error bound instead of an absolute floor.

<a id='changelog-0.3.0'></a>
## 0.3.0 — 2026-08-25

Not published to crates.io or PyPI.

### Fixed

- `--mps-format` applies to both subcommands.
- The dual simplex converges after the cost-shifting fallback.

<a id='changelog-0.2.0'></a>
## 0.2.0 — 2026-08-21

Not published to crates.io or PyPI.

### Added

- A dual simplex with dual steepest-edge pricing, a bound-flipping ratio test, cost perturbation and a dual phase 1. It is the default method.
- Presolve, on by default: singleton rows and columns, doubleton substitution, dependent equations, and an aggregator for free columns.
- Geometric-mean matrix scaling, gated on the residuals of the scaled model.
- A Forrest–Tomlin LU update.
- One `einheit` command: `einheit [lp|mip] <model>` detects whether a model has integer variables.
- `einheit lp --solution` prints the primal point.
- The MPS reader accepts fixed-format records that free format cannot express.
- In Python: `parse_lp`, an `LpBuilder`, `solve()` options for the method, presolve and pricing, and `Solution.farkas_ray` for infeasibility certificates.

### Fixed

- `Optimal` is a claim about the returned point: a final feasibility audit checks it, and primal feasibility is restored after a singular basis repair.
- Presolve no longer reduces a feasible model to an infeasible one.
- Every `IterationLimit` exit names why it stopped.
- Relative primal feasibility tolerances prevent false infeasibility verdicts.

<a id='changelog-0.1.0'></a>
## 0.1.0 — 2026-06-10

Not published to crates.io or PyPI.

### Added

- The first release of einheit: an LP solver with an MPS and CPLEX LP reader, a primal simplex with Devex pricing, a sparse LU factorization with hyper-sparse solves, a Harris ratio test and a reversible presolve.
- An `LpBuilder` for building models in code.
- Python bindings, with PuLP and Pyomo backends.
- A good_lp backend.
- `--stats` prints the solver's counters and wall time.
