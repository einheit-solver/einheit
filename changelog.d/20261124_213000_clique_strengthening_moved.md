### Added

- `mip.presolve.clique_strengthening = "moved"`: clique strengthening's rewrite is kept only when it raises the root LP's bound; otherwise the search goes on from the original model's root LP, warm-started from the rewritten one's basis. `stats.clique_reverted` reports a dropped rewrite.

### Changed

- Clique strengthening rewrites the first search's root only; a restarted search no longer rewrites again, which cut probing's rounds short there.
