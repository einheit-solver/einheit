### Upgrading

- A one-racer search is not deterministic: its heuristics budget reads wall time, so the node count and, on a model with several optimal points, the point returned can vary from run to run. The status and the optimal objective value do not.

### Added

- `mip.heuristics.one_racer_budget_share` bounds the share of a one-racer search's time that the heuristics worker's work can take. The default is 0.05 of the racer's time on the tree, scaled by each heuristic's success like `mip.heuristics.budget_share`. It applies while `mip.heuristics.budget_share` is `off`.

### Changed

- A one-racer search no longer spends nearly all of its time in sub-MIPs that find nothing.
