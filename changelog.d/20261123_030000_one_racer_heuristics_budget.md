### Added

- `mip.heuristics.one_racer_budget_share` bounds the share of a one-racer search's time that the heuristics worker's work can take. The default is 0.05 of the racer's time on the tree, scaled by each heuristic's success like `mip.heuristics.budget_share`. It applies while `mip.heuristics.budget_share` is `off`.

### Changed

- A one-racer search no longer spends nearly all of its time in sub-MIPs that find nothing. Because the new budget reads wall time, a one-racer search repeats its tree exactly only with `mip.heuristics.one_racer_budget_share=off`.
