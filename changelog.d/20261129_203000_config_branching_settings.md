### Fixed

- `einheit config` now prints the reliability branching rule's own settings (`sb_budget`, `sb_allowance`, `sb_allowance_free`, `chain` and `cutoff_history`) with their defaults. A file it printed for a run that set both `mip.branching.reliability.parallel_root` and one of those settings declared the same table twice and could not be read back with `--config`; it is now one table.
- The Probing page gives `mip.probing.side_passes` its shipped default of 10.
