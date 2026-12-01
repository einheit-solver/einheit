### Upgrading

- The MILP search's heuristics, cut separators and lazy-constraint checks are each turned on or off by their own setting, and the lists are removed: `mip.heuristics.<name>.enabled`, `mip.cuts.<name>.enabled`, and `mip.heuristics."<plugin>.<item>".enabled` (likewise under `mip.cuts` and `mip.lazy`) for a plugin's item. `mip.heuristics.use`, `mip.cuts.separators.use` and `mip.lazy.use` are refused with the new settings named. A component's settings sit beside its switch, such as `mip.heuristics.pump_dp4.rounding`.
- Each feasibility pump is a heuristic of its own (`pump`, `pump_dp2`, `pump_dp3`, `pump_dp4`, `pump_exp`, `pump_penalty_add`, `pump_penalty_mul`); `pump_dp4` is on by default. Component names use underscores: `fix_propagate`, `sub_mip`, `zero_half`.
- MILP settings that shared a prefix now sit in a table: `mip.heuristics.queue` (with `post` and `pool`), `mip.heuristics.fix_propagate`, `mip.cuts.cmir.cover`, `mip.cuts.root.run_on`, `mip.presolve.symmetry`, `mip.memory.spill`, `mip.restart` (from `mip.search.restart`) and `mip.lp` (the root and node LPs, from `mip.root_lp` and `mip.search.node_lp`). `mip.heuristics.queue.mode = "beside" | "before"` replaces `mip.heuristic_queue.enabled`.
- `mip.branching.table` replaces `mip.branching.<rule>.table`, and `mip.restart.min_fixed_share` sets the share both restarts need, replacing `mip.search.restart.share` and `mip.probing.restart_share`. `mip.preview_notice` is `cli.preview_notice`. A settings file written for release 0.7.0 loads with its old names when it states `config_version = 0` at its top.


