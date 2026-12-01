### Upgrading

- A setting whose zero meant "disabled" takes `"off"` instead, and one whose zero meant a default takes a word: `mip.cuts.node.every`, `mip.cuts.node.age`, `mip.cuts.root.age`, `mip.cuts.root.path_age`, `mip.cuts.root.gap_share`, `mip.heuristics.budget_share`, `mip.heuristics.queue.post.yield`, `mip.probing.stall`, `lp.simplex.resync.margin.pivots` and `lp.simplex.resync.period.pivots` take `"off"`; `mip.heuristics.queue.post.below` takes `"auto"`; `mip.closed_root.unmoved_stall_rounds` takes `"shipped"`. Write `"off"` where a settings file set one of these to `0` to turn it off.
- Settings name their unit: `mip.cuts.root.floor_secs`, `mip.closed_root.floor_secs`, `mip.lp.root.ipm_head_start_secs`, `mip.exchange.interval_secs`, `mip.heuristics.queue.pool.poll_secs`, `mip.memory.spill.disk_limit_mib`, `mip.cuts.root.effort_factor`, `mip.cuts.root.run_on.work_factor`, `mip.cuts.node.rows_share`, `lp.simplex.resync.quiet_share` and `lp.simplex.presolve.aggregator.keep_share`.
- Settings named after internals are renamed: `steepest.max_rechoose_per_row`, `ratio_test.absorb.first_group_before_sort`, `slipstream.sparse_basic_update`, `factorization.shift_in_elimination`, `factorization.u_back_column_scatter`, `factorization.rewrite_touched_rows_only`, `solves.density_sampling` and `solves.drift_check`. Each old name is refused with its new one. A settings file written for release 0.7.0 loads with its old names when it states `config_version = 0` at its top.

### Changed

- Every on/off setting takes `true` or `false` and `einheit config` prints it that way; `"on"` and `"off"` are still accepted.
