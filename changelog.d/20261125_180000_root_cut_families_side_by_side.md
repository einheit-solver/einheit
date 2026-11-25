### Added

- MILP: `mip.cuts.root.parallel` separates einheit's own cut families side by side in the root's cut loops, each on a thread that waits for work as the loop starts.

### Changed

- MILP: `mip.cuts.root.parallel` is on by default. `false` gives the previous behaviour.
