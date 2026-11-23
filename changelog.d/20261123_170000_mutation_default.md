### Changed

- The MILP heuristics worker runs the mutation neighbourhood by default (`mip.heuristics.mutation.enabled`): after a heuristics job that finds no better point, a sub-MIP searches the incumbent's neighbourhood with a random share of its integer columns fixed. On models the search does not prove within its time limit it usually ends with a better point. Set it to `false` for the previous search.
