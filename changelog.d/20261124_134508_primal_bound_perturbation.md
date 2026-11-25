### Added

- The primal simplex setting `lp.simplex.method.primal.perturb_at_entry` widens the basic variables' bounds when phase 2 starts rather than after a degenerate stall.

### Changed

- The primal simplex now widens its basic variables' bounds when phase 2 starts, by default. Degenerate models it used to run to the iteration limit, such as Netlib's `pilot.ja`, now solve. Set `lp.simplex.method.primal.perturb_at_entry=off` for the previous behaviour.
