### Added

- Two MILP settings hold the root restart where it costs more than it gives: `mip.restart.point_missing=false` keeps the tree where the bound leaves only the objective value next below the incumbent, and `mip.restart.same_incumbent=false` stops a restarted search from restarting again before it finds a better incumbent. Both default to `true`, the current behaviour.
- The options table now lists `mip.restart.rcf_until_stable`.
