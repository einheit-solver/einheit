### Changed

- Local-MIP chooses its walk by its start by default (`mip.heuristics.local_mip.walk=by-start`): Local-MIP 2.0's walk from a start that breaks a row, the default walk from a start that meets every row. `published` takes the published walk from every start, and `default` the earlier walk.

### Added

- The `local_mip_trail` example takes `by-start` as its walk argument.
