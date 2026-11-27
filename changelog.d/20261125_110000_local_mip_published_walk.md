### Added

- `mip.heuristics.local_mip.walk = "published"` takes Local-MIP 2.0's walk: each side of a row is scored with its own weight, ties are broken by age, weights only grow, easy moves replace flips, the escape forbids only the last move's reverse, and the samples and tabu are the method's defaults. `default` is the earlier walk.
- `mip.heuristics.local_mip.first_search_passes` and `mip.heuristics.local_mip.first_stall_passes` (8,192 passes each) set the work Local-MIP's search from every column's bound nearest zero may spend in all and since it last improved.
- The `local_mip_trail` example takes a feasible-first and a published-walk switch.
