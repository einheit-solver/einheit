### Fixed

- An interior-point solve whose Cholesky factor does not fit in memory no longer aborts the process: the refused allocation ends the interior-point iterations and the dual simplex solves the model. In a MILP root LP race the interior-point arm ends this way and the race continues with the dual simplex.

### Added

- `IpmReport::factor_refused` and `stats.ipm.factor_refused` report an interior-point run that the system refused memory for its factor.
