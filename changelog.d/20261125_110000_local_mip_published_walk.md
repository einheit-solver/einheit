### Changed

- Local-MIP takes Local-MIP 2.0's walk by default (`mip.heuristics.local_mip.walk=published`; `default` restores the old one). Each side of a row is scored with its own weight, ties are broken by age, weights only grow, easy moves replace flips, the escape forbids only the last move's reverse, and the samples and tabu are the method's defaults.
- Local-MIP's search from every column's bound nearest zero gets 8,192 passes of work, in all and before its first feasible point (`mip.heuristics.local_mip.first_search_passes`, new), and runs until that budget (`mip.heuristics.local_mip.first_stall_passes` = 8,192).

### Added

- The `local_mip_trail` example takes a feasible-first and a published-walk switch.
