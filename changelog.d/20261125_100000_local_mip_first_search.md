### Fixed

- A Local-MIP search is no longer ended by its own point: its points are polished before they are installed, and a polished incumbent below the search's point used to stop the search as if another component had found it.

### Changed

- Local-MIP's search from every column's bound nearest zero runs until its whole work budget (2,048 passes) instead of stopping after 512 passes without improving. The new setting `mip.heuristics.local_mip.first_stall_passes` sets that stall; searches from an incumbent keep their own.
