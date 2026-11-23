### Added

- An `einheit mip` setting, `mip.presolve.symmetry.leaders_with_objective`, decides whether the Schreier–Sims cuts that order columns which are not binary are built on a model with an objective. On by default, which is the current behaviour; off, they are built only on a model without an objective, and the other symmetry handlings take those generators.
