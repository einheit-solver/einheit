### Fixed

- An LP solve no longer reports an optimum slightly above the true one when many columns with wide bounds end with reduced costs just inside the optimality tolerance. When those columns could together still improve the objective by more than one part in a billion, the simplex runs one more cleanup pass that prices them out. On the Mészáros model delf000 the reported optimum moved from 3.076312045469 to 3.076298389112.

### Added

- `Solution::exact_cleanup_pivots` (`stats.exact_cleanup_pivots` in `--stats` output): the pivots that final cleanup pass took, zero when it did not run.
