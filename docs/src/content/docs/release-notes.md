---
title: Release notes
description: What changed in each einheit release — new features, changed defaults, performance, fixes and removals.
---

This page lists the changes in each einheit release that affect users of the command-line solver,
the Rust crates and the Python package. The newest release is first. The same notes are the body of
each release on GitHub.

The MILP solver is a preview: its interfaces and defaults can change between releases.

<!-- scriv-insert-here -->

<a id='changelog-0.7.0'></a>
## 0.7.0 — 2026-11-21

### Added

- New MILP cut settings, all off by default: `mip.cuts.cmir.cover.choice = "knapsack"` takes the most violated cover of each row, `mip.cuts.cmir.cover.compete` keeps one cover cut per base row, `mip.cuts.selection = "hybrid"` ranks cuts by a combined efficacy, parallelism and objective score, and `mip.cuts.root.gap_share` stops the root cut loop by the share of the gap to the incumbent it has closed. `mip.cuts.gmi.rounds` limits Gomory mixed-integer cuts to the first rounds of the root loop.
- Lifted knapsack cover and flow cover cuts (`mip.cuts.cmir.cover.enabled`).
- Coefficient strengthening before the search (`mip.presolve.coefficient_strengthening`, off by default) and dual aggregation of binaries that gate a variable (`mip.presolve.dual_aggregation`).
- Orbitopal fixing on full orbitopes under symmetry handling (`mip.presolve.symmetry.orbitopes`).
- New primal heuristics on the heuristics worker: feasibility jump, crossover from a pool of earlier incumbents, Local-MIP (`mip.heuristics.local_mip.enabled`, off by default), proximity search (`mip.heuristics.proximity.enabled`, off by default), and feasible rounding over the root's inner parallel set (`mip.heuristics.feasible_rounding.enabled`, off by default; `mip.heuristics.feasible_rounding.equalities` eliminates integer equalities first).
- The feasibility pump offers the named variants from the literature, including the propagation rounding of feasibility pump 2.0. The pumps and parallel tempering are items of the heuristics list (`mip.heuristics`).
- Fix-and-propagate can repair a contradicting fixing (`mip.heuristics.fix_propagate.repair`, off by default).
- Probing can probe set-partitioning rows (`mip.probing.partitions`).
- A plugin heuristic can solve a modified copy of its LP.

### Changed

- `einheit mip` is configured only by `mip.*` settings, given with `--config` or `--set`. The search flags are removed; `--racers` stays a flag.
- The feasibility pump runs by default.
- Lifted cover cuts are on by default outside the closed-root phase.
- The heuristics queue runs on a worker thread by default. A search with one racer runs the heuristics on that racer.
- The root LP races the dual simplex against the interior-point method. The interior-point method starts after a head start for the dual simplex (`mip.lp.root.ipm_head_start`, 1 s).
- Messages, the progress display and thread names say `einheit mip` instead of `einheit-mip`.

### Performance

- The dual simplex is faster on large LPs: the leaving-row scan skips blocks of feasible rows, a substitution pivot clears its row or its column, refactorization follows an amortized clock instead of a fixed count, the forward solve stops at an exact zero, and the dual ratio test reads fewer entries.
- Probing yields to the root LP and probes partition rows in its second pass.
- Fix-and-propagate skips rows whose activity bounds prove them idle.
- The parity check fixes the columns its system determines.
- The sub-MIP uses RENS while the only incumbent comes from feasibility jump.

### Fixed

- A cover cut could cut off the optimal solution: a cover must now exceed its right-hand side by the feasibility tolerance, and a lifted cover coefficient no longer depends on a rounding error.
- A MIP solve writes `--solution-file`, and Ctrl-C stops it and reports its best incumbent.
- Any time limit is accepted without a panic, and a spent time limit gives a sub-MIP no time instead of a negative deadline.
- Points from a sub-search are polished at the LP vertex, so none reports an objective past the optimum.
- The progress display starts its dual-bound plot at the root bound.
- The MIP examples require the `mip` feature.

<a id='changelog-0.6.0'></a>
## 0.6.0 — 2026-11-03

### Added

- The MILP solver is public as a preview. `einheit` solves mixed-integer models from the command line, the Rust crate and Python, with presolve, domain propagation, probing, root cutting planes (c-MIR, GMI, clique and zero-half cuts), primal heuristics, reliability branching and a parallel search that races one searcher per physical core by default.
- One `einheit::solve` solves every kind of model; `einheit::solve_with` takes options.
- A plugin system: plugins are shared libraries loaded through a C ABI, with SDKs for Rust, C and C++. Plugins can provide LP backends, dual pricers, observers, controllers, branchers, primal heuristics, cut separators and lazy-constraint checks. `cargo einheit` installs, lists, updates, removes and syncs plugins, and `einheit plugin` builds a binary with plugins compiled in.
- `einheit.form`, a modeling layer for Python and Rust, as a preview, including indicator constraints.
- An interior-point method with crossover (`lp.use = "ipm"`). The MILP root LP can be solved by it.
- Callbacks and plugins for Python.
- `einheit mip` reads `--config` and `--set`, and every MIP search option is a `mip.*` setting.
- A live progress display for MIP solves, with a gap plot, on a terminal by default. It follows `--color`, `EINHEIT_COLOR` and `NO_COLOR`.
- Coloured `--help` for every subcommand.
- A MIP solve stops at a memory limit with status `memlimit` instead of aborting.
- Indicator constraints in the MILP solver.

### Changed

- The workspace publishes three crates: `einheit`, `einheit-plugin-sdk` and `cargo-einheit`. Code that used an engine crate directly moves to these paths: `einheit_lp::X` to `einheit::lp::X`, and `einheit_good_lp::einheit` to `einheit::good_lp::einheit`. `einheit-lp` and `einheit-good-lp` are no longer published.
- `einheit` is the only binary.
- Release builds use Cargo's default release settings; the `dist` profile is the one einheit ships and benchmarks with.
- `einheit --version` no longer prints a separate MILP line.
- The MPS reader reads an integer column with an unbounded marker as binary, as MIPLIB does.

### Performance

- The interior-point method switches from the normal equations to the augmented system when the normal equations lose accuracy.
- The sparse LU kernels and the forward and backward solves do less work per pivot.

### Fixed

- The primal simplex no longer cycles in phase 2.
- A racer that panics stops the race, so the panic is reported instead of hanging.
- A gap stop whose open bounds already meet the incumbent reports optimal.
- An MPS comment is a `*` in column 1 only, so a vector named `*RHS*` is read as data.

<a id='changelog-0.5.0'></a>
## 0.5.0 — 2026-09-23

### Added

- Solver settings from a TOML file (`--config`) and from `--set key=value`.
- A full `--help` generated from one option table, and `--solution-file`.
- A readable solve summary on a terminal, with a live status line while the solve runs. Piped output keeps the plain report.
- A progress hook on the LP solve, called at refactorizations and at the end of each phase.
- A Modeling section in the documentation, with Pyomo and good_lp examples.

### Changed

- Solver settings are set only with `--config` or `--set`. The algorithm flags are removed.
- Warm re-solves on models with more rows than columns can race onto the LP dual of the model.
- Every crate and the Python wheel carry the licence text. The published crate READMEs lead with installation and link the documentation.

### Performance

- The dual simplex's leaving-row choice reads a maintained candidate list.
- A warm re-solve inherits its parent's steepest-edge weights.
- The sparse solves, the factorization and the bound-flipping ratio test do less work per pivot.
- Presolve removes the redundant forcing-row rule and allocates less per row.

### Fixed

- Phase 1 rebuilds its candidate list after it moves basic variables.
- The dual small-pivot floor no longer refuses every row it protects.

<a id='changelog-0.4.0'></a>
## 0.4.0 — 2026-09-18

The first release published to crates.io and PyPI.

### Added

- A persistent warm-start handle for re-solving a modified LP from its last basis, from Rust and Python.
- A wall-clock deadline on `solve` and `reoptimize` in Python, and the reason a solve stopped.
- The good_lp integration is on by default.
- The documentation site hosts the Rust and Python API references.

### Changed

- The MILP engine is separate from the `einheit` crate and has its own binary.
- A warm re-solve prices on a fresh Devex framework by default.

### Performance

- Presolve adds certified implied bounds, a dominated-column rule, and implied-free tests on each side of a pivot.
- A packed Forrest–Tomlin update scheme is the default.
- The hyper-sparse solves pass on the numeric support of their results.
- The dual ratio test absorbs a boxed candidate's sign crossing.

### Fixed

- The library solve applies `Options::scale`, as the command line does.
- The final audit judges each row against its own rounding floor.
- A singular warm-start basis falls back to the all-logical start instead of being repaired.
- Presolve judges a cancellation against its own error bound instead of an absolute floor.

<a id='changelog-0.3.0'></a>
## 0.3.0 — 2026-08-25

Not published to crates.io or PyPI.

### Fixed

- `--mps-format` applies to both subcommands.
- The dual simplex converges after the cost-shifting fallback.

<a id='changelog-0.2.0'></a>
## 0.2.0 — 2026-08-21

Not published to crates.io or PyPI.

### Added

- A dual simplex with dual steepest-edge pricing, a bound-flipping ratio test, cost perturbation and a dual phase 1. It is the default method.
- Presolve, on by default: singleton rows and columns, doubleton substitution, dependent equations, and an aggregator for free columns.
- Geometric-mean matrix scaling, gated on the residuals of the scaled model.
- A Forrest–Tomlin LU update.
- One `einheit` command: `einheit [lp|mip] <model>` detects whether a model has integer variables.
- `einheit lp --solution` prints the primal point.
- The MPS reader accepts fixed-format records that free format cannot express.
- In Python: `parse_lp`, an `LpBuilder`, `solve()` options for the method, presolve and pricing, and `Solution.farkas_ray` for infeasibility certificates.

### Fixed

- `Optimal` is a claim about the returned point: a final feasibility audit checks it, and primal feasibility is restored after a singular basis repair.
- Presolve no longer reduces a feasible model to an infeasible one.
- Every `IterationLimit` exit names why it stopped.
- Relative primal feasibility tolerances prevent false infeasibility verdicts.

<a id='changelog-0.1.0'></a>
## 0.1.0 — 2026-06-10

Not published to crates.io or PyPI.

### Added

- The first release of einheit: an LP solver with an MPS and CPLEX LP reader, a primal simplex with Devex pricing, a sparse LU factorization with hyper-sparse solves, a Harris ratio test and a reversible presolve.
- An `LpBuilder` for building models in code.
- Python bindings, with PuLP and Pyomo backends.
- A good_lp backend.
- `--stats` prints the solver's counters and wall time.
