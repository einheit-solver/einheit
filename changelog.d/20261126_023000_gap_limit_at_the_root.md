### Changed

- `einheit mip` now checks the relative gap limit (`--mip-gap`) as soon as the root LP is solved. When an incumbent found during the root LP is already within the limit of the root LP's bound, the search stops there with status `gaplimit` and reports the root LP's objective as its bound, instead of running the root's cut loops and heuristics first.
