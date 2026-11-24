### Changed

- MILP: Local-MIP scores its moves on the rows alone until the search holds a point that meets every row, and adds the objective's term from then on (`mip.heuristics.local_mip.feasible_first = true`, now the default). `false` gives the previous behaviour.
