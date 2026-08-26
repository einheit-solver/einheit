# `node-lp-root-*.mps` — #721 root-LP convergence fixtures

Three MIPLIB-2017 **root LP relaxations** that einheit fails to solve (it hits the iteration
cap, `Status::IterationLimit`) while HiGHS, GLOP, and CBC all solve them — the first
einheit-vs-field *robustness* gap surfaced by the node-LP tier ([[node-lp-benchmark]], #695).
They drive the RED-on-`main` regression `tests/root_lp_convergence_721.rs`, which the #721
math fix flips GREEN.

| fixture                                  | instance              | rows×cols (root) | LP-relaxation optimum       |
| ---------------------------------------- | --------------------- | ---------------- | --------------------------- |
| `node-lp-root-neos-5107597-kakapo.mps`   | `neos-5107597-kakapo` | 6499 × …         | `0.0`                       |
| `node-lp-root-qap10.mps`                 | `qap10`               | 1821 × …         | `332.566_227_653_671`       |
| `node-lp-root-sct2.mps`                  | `sct2`                | 2152 × …         | `-231.116_963_819_466_6`    |

## What these files are

Each is the MIP's **continuous relaxation** with **all integrality stripped** (a pure LP) and
**no branching bound-changes** (the depth-0 *root* node) — exactly the LP the node-LP gate
solves presolve-off on every backend. They are the `s0_d0.mps` output of the node-LP generator
(`labs/src/benchmark/node_lp_gen.py`, design [[node-lp-benchmark]] §3): the model is loaded,
every column's integrality is relaxed to continuous, and the relaxed model is written back out —
HiGHS as the single canonical, solver-independent generator.

## Known optima (the GREEN ground truth)

Cross-checked **2026-06-24**, presolve-off, with the suite's own verbatim adapters
(`labs/src/benchmark/cross_solver_suite.py` `_highs_run` / `_ortools_run`):

```
neos-5107597-kakapo : HiGHS 0.0           GLOP 0.0              CBC 0.0
qap10               : HiGHS 332.566227…   GLOP 332.566227…      CBC 332.566227…
sct2                : HiGHS -231.116963…  GLOP -231.116963…     CBC -231.116963…
```

All three field solvers agree to ~1e-12 relative. (CBC reports `iters=0` — the known
Clp-via-pywraplp reporting quirk, not a no-op solve.) The MIPLIB *MIP* optimum is **not** the
value asserted here: these are the **LP-relaxation** optima of the root node.

## Regeneration (deterministic)

From the MIPLIB-2017 cache (`labs/cache/miplib/<inst>.mps`):

```bash
labs/.venv/bin/python labs/src/benchmark/node_lp_gen.py \
  --mip-dir  labs/cache/miplib \
  --out-dir  <out> \
  --instances neos-5107597-kakapo,qap10,sct2 \
  --depth 1 --seeds 1
# then take each <out>/<inst>/s0_d0.mps (the depth-0 root) as the fixture.
```

`s0_d0.mps` is byte-identical across `--seeds`/`--depth` (the root carries no bound-changes), so
`--depth 1 --seeds 1` is the minimal regeneration. The committed copies were lifted from the
gate's working cache (`labs/cache/node-lp-work/<inst>_root.mps`, pueue 747).
