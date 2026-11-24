### Fixed

- The MILP symmetry detection no longer panics on a model with an explicit zero coefficient on a binary column. Such a model could come from the input file or from a presolve that tightens a coefficient to zero.
