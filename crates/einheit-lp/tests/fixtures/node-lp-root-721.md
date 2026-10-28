# `node-lp-root-*.mps` — root-LP convergence fixtures

Three MIPLIB-2017 **root LP relaxations** that einheit fails to solve (it hits the iteration
cap, `Status::IterationLimit`) while HiGHS, GLOP, and CBC all solve them — the first
einheit-vs-field *robustness* gap surfaced by the node-LP tier (The node-LP benchmark — measures the embedded LP workload a MIP solver actually spends its life on (a branch-and-bound node's LP), not a root relaxation.).
They drive the RED-on-`main` regression `tests/root_lp_convergence_721.rs`, which the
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
(design The node-LP benchmark — measures the embedded LP workload a MIP solver actually spends its life on (a branch-and-bound node's LP), not a root relaxation. §3): load the model, strip every column's integrality to continuous, and write it back out —
HiGHS as the single canonical, solver-independent generator. `einheit-lp`'s own
simplex never reads integrality markers, so for this crate's tests the stripping step is a
no-op — the raw MIPLIB MPS *is* the root relaxation (see `examples/fetch_test_instances`, which
downloads `seymour`/`uct-subprob` this same way for the crash-safety gate).

## Known optima (the GREEN ground truth)

Cross-checked **2026-06-24**, presolve-off, with the benchmark harness's own verbatim
cross-solver-suite adapters (`_highs_run` / `_ortools_run`):

```
neos-5107597-kakapo : HiGHS 0.0           GLOP 0.0              CBC 0.0
qap10               : HiGHS 332.566227…   GLOP 332.566227…      CBC 332.566227…
sct2                : HiGHS -231.116963…  GLOP -231.116963…     CBC -231.116963…
```

All three field solvers agree to ~1e-12 relative. (CBC reports `iters=0` — the known
Clp-via-pywraplp reporting quirk, not a no-op solve.) The MIPLIB *MIP* optimum is **not** the
value asserted here: these are the **LP-relaxation** optima of the root node.

## Regeneration (deterministic)

From a local MIPLIB-2017 cache holding `<inst>.mps` for each instance, the benchmark harness's
node-LP generator can regenerate these:

```bash
node_lp_gen --mip-dir <miplib-cache> --out-dir <out> \
  --instances neos-5107597-kakapo,qap10,sct2 \
  --depth 1 --seeds 1
# then take each <out>/<inst>/s0_d0.mps (the depth-0 root) as the fixture.
```

`s0_d0.mps` is byte-identical across `--seeds`/`--depth` (the root carries no bound-changes), so
`--depth 1 --seeds 1` is the minimal regeneration. The committed copies were lifted from the
gate's own working cache (pueue 747) — equivalently, they are just the raw MIPLIB `.mps` with
integrality markers stripped (a no-op for this crate's solver — see above), so a fresh copy of
`neos-5107597-kakapo.mps` / `qap10.mps` / `sct2.mps` from MIPLIB works too.
