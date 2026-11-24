### Added

- MILP: `mip.closed_root.lattice_first_round` gives the closed-root loop that an unmoved first round lets in its capped streak of stalled rounds when the root bound sits on the objective's lattice below the incumbent.

### Changed

- MILP: the root's cut separators also run below the root by default, at every third node a racer takes from its frontier (`mip.cuts.node.every = 3`), backing off on a search where they add no rows (`mip.cuts.node.backoff = true`), and a row they add leaves the relaxation once no node LP has had it binding for 4,000 nodes (`mip.cuts.node.age = 4000`). `mip.closed_root.lattice_first_round` is on by default. `mip.cuts.node.every = 0` and `mip.closed_root.lattice_first_round = false` give the previous behaviour.
