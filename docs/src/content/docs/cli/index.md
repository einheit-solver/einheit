---
title: The einheit command
description: One binary, both engines — auto-detection, exit codes, and why the two subcommands keep separate flag namespaces.
sidebar:
  order: 1
---

One binary drives both engines.

```console
$ einheit --help
usage: einheit [lp|mip] <instance.mps|instance.lp> [options]

  einheit <instance>       solve, choosing LP or MIP from the model's integrality markers
  einheit lp  <instance>   force the LP engine (on an integer model: solve the relaxation)
  einheit mip <instance>   force the MILP engine (branch and bound)

Flags are per-subcommand; run `einheit lp` or `einheit mip` with no instance for their options.
```

## Auto-detection

With no subcommand, the mode is decided **on the parsed model**, never by sniffing the file text:
a model is a MIP if any column is marked integer or binary, else an LP.

```console
$ einheit afiro.mps     # no integer markers → LP
$ einheit knap8.mps     # MARKER INTORG      → MIP
```

Two consequences worth knowing:

- **It cannot be fooled by a comment.** Detection reads the parsed columns, so an `INTORG` string
  sitting in a comment does not change the routing.
- **It costs exactly one parse.** The model is read once and handed to whichever engine it selects.

An explicit subcommand always wins. `einheit lp` on an integer model is meaningful — it solves the
**relaxation**.

### Finding the instance in a subcommand-less invocation

Without a subcommand the parser has to work out which bare word is the file. It uses two guards,
deliberately belt-and-braces, because a mis-identified path would silently solve the wrong thing:

1. Skip any flag, and skip the **value** of a flag that takes one.
2. Accept a bare word only when it **names an existing file** — so even the value of a flag nobody
   registered cannot be mistaken for the model.

When neither guard yields a candidate it errors out and points at the explicit subcommands rather
than guessing:

```console
$ einheit --stats --driver dual
einheit: could not tell which argument is the instance file — name it explicitly
with `einheit lp <file>` or `einheit mip <file>`.
```

## Input format

Chosen by extension, identically for both engines: `.lp` is read as
[CPLEX LP format](/einheit/formats/lp/), anything else (including `.mps`) as
[MPS](/einheit/formats/mps/). Both readers produce the same model, so everything downstream is
format-agnostic — and both honour integrality markers, which is what auto-detection routes on.

## Why the flag namespaces are separate

`einheit lp` and `einheit mip` keep their own parsers. That is deliberate:

- The LP surface is around sixty flags and growing; the MIP surface is its own. A merged namespace
  would collide — `--presolve` means different things on each side — and would force every future LP
  lever to justify itself against the MIP CLI.
- **The output contracts are not unified.** LP prints a HiGHS-style report so a benchmark harness can
  parse ours and HiGHS's with the *same* regexes. MIP prints a pinned `key=value` contract that an
  independent verification gate parses. Both are load-bearing; unifying them would break tooling for
  no gain.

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

Everything else is per-subcommand: [`einheit lp`](/einheit/cli/lp/) ·
[`einheit mip`](/einheit/cli/mip/).
