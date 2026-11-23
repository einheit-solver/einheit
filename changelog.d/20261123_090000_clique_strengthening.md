### Added

- `mip.presolve.clique_strengthening` (off by default) rewrites set-packing rows before the root LP using the clique table: a row whose variables lie in a larger clique is replaced by that clique, a row another written clique already implies is dropped, and where a set-partitioning row's clique contains further variables, those variables are fixed to 0. The `--stats` line `stats.clique_strengthening` reports the rows extended, the rows dropped and the columns fixed.
