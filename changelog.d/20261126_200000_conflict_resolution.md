### Changed

- `einheit mip` conflict analysis now resolves each learned row along its node's path by generalized resolution, and adds the short resolvents over integer variables to the node LPs as cuts, which leave once they stop binding. On models where a few binaries open continuous capacity, such as neos-2978193-inde, the search tree is markedly smaller. The new setting `mip.search.conflict.resolve=false` turns it off.
