### Changed

- MILP: `mip.closed_root.trigger` defaults to `"lattice"`. The closed-root loop also runs after a root cut loop that stalled with its bound on the objective's lattice below the incumbent. `"first-round"` gives the previous behaviour.
