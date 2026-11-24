### Fixed

- MILP: a search that restarted could return a worse point as optimal when the incumbent it carried did not lie on the restarted model's objective lattice. The prune cutoff now keeps the lattice value next below any incumbent.
