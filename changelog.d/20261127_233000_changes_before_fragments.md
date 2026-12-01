### Upgrading

- **The Rust and Python problem types are renamed.** The problem type is `Model` and its builder `ModelBuilder` (formerly `Lp` and `LpBuilder`); the linear model with indicator constraints, formerly `Model`, is `IndicatorModel`. In Python, `einheit.Model` and `einheit.ModelBuilder`. There are no aliases for the old names: rename `Model` to `IndicatorModel` first, then `Lp` to `Model` and `LpBuilder` to `ModelBuilder`.
- einheit refuses a model with a matrix entry above 1e15 before it solves, and the error names the entries. Rescale such a model before solving it.

### Added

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

### Changed

- The MILP search handles symmetry by default (`mip.presolve.symmetry.enabled`): it finds the model's symmetries and breaks them with cuts, orbitope fixings and orbital fixing at the nodes. The optimal value does not change; which optimal point is returned can.
- Local-MIP runs by default on the heuristics worker (`mip.heuristics.local_mip.enabled`): once before feasibility jump, then from each new incumbent.
- The MILP search counts continuous columns that are implied integers in the objective lattice it prunes by (`mip.presolve.implied_integers`, on by default).
- Coefficient strengthening runs by default before the search (`mip.presolve.coefficient_strengthening`).
- Reliability branching bounds the LPs strong branching may spend below the root (`mip.branching.reliability.sb_allowance`, 0.5; `off` removes the bound), and its score counts how often earlier branchings on a column were cut off (`mip.branching.reliability.cutoff_history`, on).
- The descent pump DP4 is the default feasibility pump (`mip.heuristics.pump_dp4.enabled`); the classic pump is off by default and rounds by propagation when selected.
- The heuristics queue holds up to 64 node jobs sorted by their chance of finding a better point, and the racers work it as a pool beside one standing worker (`mip.heuristics.queue.capacity`, `mip.heuristics.queue.pool.*`).
- The primal simplex uses the Harris ratio test by default (`lp.simplex.method.primal.ratio_test.use = "harris"`), in LP solves and in the search's node LPs.
- A long warm re-solve in the MILP search restarts from the root's basis when that basis is closer (`lp.simplex.dive.root_restart`, on by default).

### Performance

- The MILP symmetry detection is faster: it refines its partitions incrementally, searches generators on one partition with an undo trail, avoids a sort, and the Schreier–Sims step works only over the columns the generators move.
- A packing orbitope leaves the root model symmetric for the heuristics, and the choice between the Schreier–Sims chain and orbital fixing is made once at the root.
- A node's bound tightenings are stored as packed entries, so the MILP search tree takes less memory.
- Presolve removes one sweep's fixed columns from their rows in a single pass.
- Probing takes the set-partitioning row with the fewest live members next.
- Parallel tempering draws its moves from a sum tree.
- The root LP race's dual-simplex arm resumes in place after its cut rounds.

### Fixed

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
