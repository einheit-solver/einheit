### Fixed

- The dual simplex no longer runs to the iteration limit on a model whose rows span many orders of magnitude when scaling is off (`lp.simplex.scaling.enabled = false`). When it rebuilds the basis factorization on one pivot in four or more over 500 pivots, it stops and reports the stop reason `refactor_churn`, a numerical failure, in a few hundred pivots.

### Added

- `StopReason::RefactorChurn` (`"refactor_churn"` in Python's `Solution.stop_reason`): the solve stopped because it rebuilt the factorization on most of its recent pivots. The command's status line reads "the factorization was rebuilt on most pivots — a numerical failure".
