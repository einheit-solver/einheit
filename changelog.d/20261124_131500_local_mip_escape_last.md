### Added

- `mip.heuristics.local_mip.escape_last` (off by default): at a local optimum, Local-MIP's escape step forbids only the reverse of the move just taken, as the published method does, instead of every column's tabu. The `local_mip_trail` example takes a first-point budget and this switch.
