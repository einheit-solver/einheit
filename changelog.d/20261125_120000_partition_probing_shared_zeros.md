### Added

- `mip.probing.partitions_shared` (off by default): the branches of a set-partitioning row that probing takes share the propagation of the zeros they have in common. The live members split in halves, one half is set to 0 for every branch in the other, recursively, so each member is set to 0 in about log₂ n boxes instead of n − 1.
