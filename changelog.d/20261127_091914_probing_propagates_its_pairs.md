### Added

- An `einheit mip` setting, `mip.probing.pairs`: binary probing keeps the implications between binaries it finds and propagates them beside the rows in every later probe, so a probe also reaches an implication's contrapositive.

### Changed

- `einheit mip` turns `mip.probing.pairs` on and the partition pass of the second racing probe (`mip.probing.partitions`) off by default. Models whose probing fixes many binaries through chains of implications, such as set-partitioning models, finish probing sooner; `mip.probing.partitions=true` and `mip.probing.pairs=false` restore the previous behaviour.
