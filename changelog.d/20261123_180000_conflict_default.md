### Changed

- The MILP search runs conflict analysis by default (`mip.search.conflict.enabled`, `mip.search.conflict.shorten`): a node whose LP is infeasible or reaches the incumbent's bound leaves a learned row that prunes other nodes. On models with an objective, symmetric continuous or general-integer columns are handled by orbital fixing instead of symmetry cuts (`mip.presolve.symmetry.leaders_with_objective` defaults to `false`). Some searches finish with far fewer nodes. Setting the three back restores the previous search.
