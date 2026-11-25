### Added

- MILP: `mip.heuristics.root_beside_tree` starts the tree before the root's heuristics run, so the other racers search while the lead runs fix-and-propagate from the root's point. Off by default. `--stats` prints `stats.root_heuristics_beside`.
