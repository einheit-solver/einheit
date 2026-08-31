---
title: The einheit command
description: The einheit binary — invocation, model classification, exit codes.
sidebar:
  order: 1
---

One binary drives the LP solver.

```console
$ einheit --help
usage: einheit [lp] <instance.mps|instance.lp> [options]

  einheit <instance>       solve the LP; an integer model is REFUSED, never silently relaxed
  einheit lp  <instance>   force the LP engine (on an integer model: solve the relaxation)

Run `einheit lp` with no instance for its options.

Integer models are solved by the `einheit-mip` binary, which is a development tool and is not
part of a release.
```

The MILP engine is an experimental work in progress. It is not part of a release and is not
documented here — see [MILP support](/milp/).

## Auto-detection

With no subcommand, the model is read and classified **on the parsed model**, never by sniffing
the file text: if any column is marked integer or binary, the solve is **refused** — loudly, on
stderr, with a non-zero exit — else the model is solved as an LP.

The classification still happens because the alternative is worse. Solving an integer model's
continuous relaxation without being asked returns a number that looks like an answer and is not
one: the relaxation's optimum is a different number from the model's. So `einheit` declines and
names the two things you might have meant.

```console
$ einheit air03.mps
einheit: error: air03.mps is a mixed-integer model, and this binary solves linear programs.

REFUSING to solve its continuous relaxation: the relaxation's optimum is a different number
from this model's, and returning it here would look like an answer.

  einheit-mip air03.mps   branch and bound to the integer optimum
  einheit lp air03.mps    solve the relaxation, if that is what you want
```

```console
$ einheit afiro.mps     # no integer markers → LP
```

Two properties:

- **It cannot be fooled by a comment.** Detection reads the parsed columns, so an `INTORG` string
  sitting in a comment does not change the routing.
- **It costs exactly one parse.** The model is read once and handed to whichever engine it selects.

An explicit subcommand always wins. `einheit lp` on an integer model solves the **relaxation**,
which is a well-defined solve of the same model.

### Finding the instance in a subcommand-less invocation

Without a subcommand the parser has to work out which bare word is the file. It uses two guards,
because a mis-identified path would silently solve the wrong thing:

1. Skip any flag, and skip the **value** of a flag that takes one.
2. Accept a bare word only when it **names an existing file** — so even the value of a flag nobody
   registered cannot be mistaken for the model.

When neither guard yields a candidate it errors out and points at the explicit subcommands rather
than guessing:

```console
$ einheit --stats --driver dual
einheit: could not tell which argument is the instance file — name it explicitly
with `einheit lp <file>`.
```

## Input format

Chosen by extension: `.lp` is read as [CPLEX LP format](/formats/lp/), anything else
(including `.mps`) as [MPS](/formats/mps/). Both readers produce the same model, so
everything downstream is format-agnostic.

## Why `einheit lp` keeps its own flag namespace

The LP surface is around sixty flags and grows with every promoted lever. It parses into its own
namespace rather than a shared one, so a future MILP flag set cannot collide with it.

## Exit status

| Situation | Exit code |
| --- | --- |
| The solve ran to a conclusion — optimal, infeasible, unbounded, or a resource cap | `0` |
| No argument, unreadable file, parse error, unknown flag, or a rejected flag combination | non-zero, with a message on **stderr** |

A non-optimal *solve* is not an error. A genuinely infeasible model exits `0` and reports
`Infeasible` — that is an answer. Only usage and input problems fail.

```console
$ einheit lp missing.mps
einheit lp: cannot read missing.mps: No such file or directory (os error 2)

$ einheit lp broken.mps
einheit lp: MPS parse error (line 3): unknown row sense `X` (expected N/L/G/E)

$ einheit lp model.mps --typo
einheit lp: unknown flag '--typo'
```

Parse errors are line-tagged so you can find the offending record.

:::note
An unrecognised `-…` argument is treated as a bad **flag**, never as the instance path. Otherwise
`--typo` would surface as "cannot read --typo", and under auto-detection it would fight the
front-end's own path scan.
:::

## Global flags

| Flag | What it does |
| --- | --- |
| `-h`, `--help`, `help` | Print the usage above and exit `0`. |
| `-V`, `--version` | Print `einheit <version>` and exit `0`. |

Everything else is per-subcommand: [`einheit lp`](/cli/lp/).
