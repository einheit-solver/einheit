### Added

- A mutation neighbourhood for the MILP heuristics worker (`mip.heuristics.mutation.enabled`, default `false`): after a heuristics job that found no better point, a sub-MIP searches the incumbent's neighbourhood with a random share of its integer columns fixed at their values. `--stats` reports `stats.mutation_runs` and `stats.mutation_found`.
