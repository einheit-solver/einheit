"""A 0-1 knapsack solved with the MILP solver: pack the most value into a 13 kg backpack.

The model is read from the CPLEX LP file the command-line example uses. The first solve is the
MIP; the second solves the same model's continuous relaxation with ``relax=True``.

Run it:

    uv run python examples/mip_knapsack.py

The documentation page that embeds this file is at https://docs.einheit.tech/python/mip/.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import einheit

# The MILP solver is a preview, and the first MIP solve of a process says so with a
# PreviewWarning. This example has read the notice.
warnings.filterwarnings("ignore", category=einheit.PreviewWarning)

MODEL = Path(__file__).resolve().parents[2] / "einheit" / "examples" / "knapsack.lp"


def main() -> None:
    lp = einheit.parse_lp(MODEL.read_text())
    assert lp.has_integer_vars

    # One racer, so the node count printed below is the same on every run.
    sol = einheit.solve(lp, workers=1)
    assert sol.status == "optimal"
    assert abs(sol.objective - 29.0) < 1e-6

    print(f"status     {sol.status}")
    print(f"objective  {sol.objective:g}")
    print(f"dual bound {sol.dual_bound:g}")
    print(f"gap        {sol.gap:g}")
    print(f"nodes      {sol.nodes}")
    for name, value in zip(lp.col_names, sol.x, strict=True):
        if value > 0.5:
            print(f"pack       {name}")

    # The relaxation may take fractions of an item, so its optimum is a bound, not a packing.
    relaxed = einheit.solve(lp, relax=True)
    print(f"relaxation {relaxed.objective:.4f}")


if __name__ == "__main__":
    main()
