### Changed

- The MILP root cut loop selects cuts faster on models with long cuts: its parallelism test reads each candidate's norm once and compares cuts through a dense scatter. It accepts and rejects the same cuts as before. On nursesched-sprint02, a 26-round loop with zero-half and clique cuts takes 5.3 s instead of 10.4 s.
