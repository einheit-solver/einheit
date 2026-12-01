### Upgrading

- The einheit.form model file format is at version 10. Model files written by an earlier version are refused; write them again from the model with this version of einheit.form.

### Added

- einheit.form objectives can be stated at several priorities: `minimize(expr, priority=…, weight=…)` (and `maximize`) adds to an objective level, objectives at one priority are summed by weight, and the levels are solved lexicographically, highest priority first. `Solution.objectives` reports each level's optimum, and `FlatModel.secondary` holds the levels below the first. The Rust builder has `minimize_at` and `maximize_at`.
