### Added

- `mip.closed_root.trigger = "lattice"`: the MILP closed-root loop also runs after a root cut loop that stalled with its bound on the objective's lattice, at least one step below the incumbent. On that path it runs up to `mip.closed_root.capped.stall_rounds` stalled rounds.
