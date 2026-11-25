### Added

- `mip.search.certified_node_bound` (off by default): a node's bound is checked against the Lagrangian bound of its LP's duals over the node's box, and the lower one is used, so a reduced cost inside the LP's optimality tolerance on a column with a wide box cannot prune a node that holds a better point. `--stats` reports `stats.certified_bound_kept` and `stats.certified_bound_lowered`.

  With it on, a solve can end `gaplimit` where the LP objectives alone would have closed the gap and reported `optimal`.
