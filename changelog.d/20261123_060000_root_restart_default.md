### Changed

- The MILP search restarts from its root by default (`mip.restart.enabled`): once an incumbent exists and the root LP's reduced costs and the rows fix at least a fifth of the free integer columns, the search starts over on that smaller model, presolved again. The restarted search carries the incumbent as a point of its own model for its neighbourhood heuristics (`mip.restart.reference`, also on). Some models now prove that capped before. Setting both to `false` restores the previous search.

### Fixed

- A restarted MILP search whose presolve left no integer column reported its LP's point as the optimum even when the incumbent it started from was better. It now reports the incumbent. This affected solves with `mip.restart.enabled` set to `true`.
- After a restart, the solve's statistics now include the first search's heuristic runs, level-2 imports, node cuts and plugin contributors, not only the restarted search's.
