### Added

- MILP: `mip.probing.parallel` probes the binaries of the implied-strengthening rounds on every thread of the search's budget, each thread a share, before the racers start.

### Performance

- MILP: the probing rounds a restarted search runs before its root probe on every thread by default (`mip.probing.parallel=true`), so the restarted root starts sooner. `false` gives the previous behaviour.
