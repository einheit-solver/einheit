# Einheit

**Einheit** is a high-performance mixed-integer programming (MIP) solver. Its core is
**`einheit::lp`** — a sparse LP solver that reads a linear program from an
[MPS file](input-format.md), solves it with a two-phase bounded-variable primal
[simplex](https://en.wikipedia.org/wiki/Simplex_algorithm), and reports the optimum, or proves
the problem infeasible or unbounded.

## What is Einheit?

- **Run it** — `lp-einheit instance.mps` parses, solves, and prints a compact HiGHS-style
  report. See [Install & CLI usage](install-and-cli.md).
- **Embed it** — `use einheit::lp::{mps, simplex};` to parse and solve in-process and get a
  structured `Solution`. See the [Library API](library-api.md).
- **Feed it** — reads the MPS subset MIPLIB and Netlib ship in — ranged rows, bounds, `OBJSENSE`.
  See the [input format](input-format.md).
- **Honest about it** — LP relaxation only today; sparse LU and Devex pricing ship; the dual
  driver and warm-start are later milestones. See [limitations & roadmap](limitations-and-roadmap.md).

!!! note "Early and honest"
    Einheit is early. The shipped core is a validated problem model, an MPS parser, and a
    two-phase primal simplex (Netlib `afiro` = −464.7531428571). The
    [roadmap](limitations-and-roadmap.md) is the honest picture of what is and isn't built yet.

[Get started](introduction.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/Dniskk/einheit){ .md-button }
