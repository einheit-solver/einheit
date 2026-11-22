### Changed

- The closed-root loop's stall streak and time floor (`mip.closed_root.unmoved_stall_rounds`, `mip.closed_root.floor_secs`) are off by default again. As the default they cost an infeasible model (neos859080) its proof. Both settings remain available.
