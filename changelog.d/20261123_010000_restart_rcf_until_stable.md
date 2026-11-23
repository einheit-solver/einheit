### Added

- An `einheit mip` setting, `mip.restart.rcf_until_stable`, repeats the root restart's reduced-cost fixing until it fixes nothing new, solving the root LP again over the bounds of each round, so that a degenerate root LP's other dual solutions fix columns too. It is off by default.
