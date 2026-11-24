### Changed

- MILP: the rounds on probing's results run in their `lift` mode by default (`mip.presolve.implied_strengthening = "lift"`), and one side of one probe may spend ten passes over the nonzeros (`mip.probing.side_passes = 10`). A search the root restart starts on the racing probe's bounds probes every binary first, substitutes out the binaries both sides fix to opposite values, tightens one-sided rows and lifts a probed binary into the rows its side leaves slack. `"off"` and `1` give the previous behaviour.
