### Added

- The LP presolve setting `lp.simplex.presolve.propagation` chooses whether bound propagation sweeps the rows once per pass (`once`, the default) or repeats the sweep while a sweep fixes a column (`fixpoint`, at most 32 sweeps a pass). With `fixpoint` the reduced model depends less on the order the model lists its rows.
