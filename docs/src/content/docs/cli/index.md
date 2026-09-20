---
title: The einheit command
description: The einheit binary — invocation, help, model classification, exit codes.
sidebar:
  order: 1
---

One binary drives the LP solver.

```console
$ einheit model.mps                  # classify the model, then solve it as an LP
$ einheit lp model.mps               # solve as an LP, even an integer model's relaxation
$ einheit lp model.mps --solution-file model.sol
```

The MILP engine is an experimental work in progress. It is not part of a release and is not
documented here — see [MILP support](/milp/).

## Help

`-h` prints the common options and `--help` all of them, each with its default. Both work on
`einheit` and on `einheit lp`, and `einheit help lp` prints the subcommand's full help. Solver
settings (presolve, pricing, factorization, …) are not options: they are set with `--config` or
`--set`, and `einheit config` lists every one of them (see [Solver settings](/cli/config/)).

```console
$ einheit -h
einheit — a linear-programming solver. Solves an MPS or LP file; a model with integer variables is
refused (`einheit lp` solves its relaxation, `einheit-mip` branches).

Usage: einheit [OPTIONS] <INSTANCE>
       einheit <COMMAND>

Commands:
  lp      Solve the model as a linear program; on an integer model, solve its relaxation
  config  Print every solver setting with its default, as a TOML file --config can read
  help    Print this message or the help of the given subcommand(s)

Arguments:
  <INSTANCE>  The model to solve: an MPS file, or a CPLEX LP file when the name ends in `.lp`

Options:
  -h, --help     Print help (see more with '--help')
  -V, --version  Print version

Solver settings:
  -c, --config <PATH>    Read solver settings from a TOML file; `einheit config` prints one with
                         every setting
  -s, --set <KEY=VALUE>  Change one solver setting, e.g. `--set presolve.mode=off`; repeatable,
                         applied after the file

Input:
      --mps-format <free|fixed|auto>  How to read an MPS file: `free` (whitespace-separated),
                                      `fixed` (column positions), or `auto` [default: auto]

Output:
      --solution              Print the optimal primal point on stdout, one `sol.NAME=value` line
                              per column [default: off]
      --solution-file <PATH>  Write the solution to PATH: `.sol` text (`name value` per column), or
                              JSON with row activities when PATH ends in `.json` [default: none]
      --stats                 Append solver counters to stdout as a `stats.*=value` block [default:
                              off]

Limits:
      --max-iters <N>      Stop after N simplex iterations and report `Iteration limit` [default:
                           1000000]
      --time-limit <SECS>  Stop after SECS wall seconds and report `Iteration limit` [default: none]

Solver settings (presolve, pricing, factorization, …) are not flags: put them in a TOML file for
--config, or change one with --set. `einheit config` prints every setting with its default.
```

The full list, options and settings, is also on the [option reference](/cli/reference/) page,
which is generated from the same table as `--help`.

## Auto-detection

With no subcommand, the model is read and classified **on the parsed model**, never by sniffing
the file text. If any column is marked integer or binary, the solve is **refused**, with a message
on stderr and a non-zero exit. Otherwise the model is solved as an LP.

The classification exists because the alternative is worse. Solving an integer model's continuous
relaxation without being asked returns a number that looks like an answer and is not one: the
relaxation's optimum is a different number from the model's. So `einheit` declines and names the
two things you might have meant.

```console
$ einheit air03.mps
einheit: error: air03.mps is a mixed-integer model, and this binary solves linear programs.

REFUSING to solve its continuous relaxation: the relaxation's optimum is a different number
from this model's, and returning it here would look like an answer.

  einheit-mip air03.mps   branch and bound to the integer optimum
  einheit lp air03.mps    solve the relaxation, if that is what you want
```

Two properties:

- **It cannot be fooled by a comment.** Detection reads the parsed columns, so an `INTORG` string
  in a comment does not change the routing.
- **It costs exactly one parse.** The model is read once and handed to the solver.

An explicit subcommand always takes precedence. `einheit lp` on an integer model solves the
**relaxation**, which is a well-defined solve of the same model.

`einheit` without a subcommand accepts the same options as `einheit lp`.

## Input format

Chosen by extension: `.lp` is read as [CPLEX LP format](/formats/lp/), anything else
(including `.mps`) as [MPS](/formats/mps/). Both readers produce the same model, so
everything downstream is format-agnostic.

## Exit status

| Situation | Exit code |
| --- | --- |
| The solve ran to a conclusion — optimal, infeasible, unbounded, or a resource cap | `0` |
| `-h`, `--help`, `--version` | `0` |
| An unknown option, a missing or invalid value, or no instance | `2`, with a message on **stderr** |
| An unreadable or unparsable file, a refused integer model, or a rejected option combination | `1`, with a message on **stderr** |

A non-optimal *solve* is not an error. A genuinely infeasible model exits `0` and reports
`Infeasible`, because that is an answer. Only usage and input problems fail.

```console
$ einheit lp model.mps --typo
error: unexpected argument '--typo' found

$ einheit lp model.mps --set presolve.mode=maybe
error: --set presolve.mode=maybe: wants one of: on, off, auto

$ einheit lp model.mps --max-iters 0
error: invalid value '0' for '--max-iters <N>': wants a positive integer

$ einheit lp missing.mps
einheit lp: cannot read missing.mps: No such file or directory (os error 2)
```

Options are checked before the model is read, so a mistyped option fails immediately, however
large the model. A misspelt option name gets a suggestion for the closest valid one. MPS and LP
parse errors are tagged with the line number of the offending record.

## Global options

| Option | What it does |
| --- | --- |
| `-h`, `--help`, `help` | Print help and exit `0`. |
| `-V` | Print `einheit <version>` and exit `0`. |
| `--version` | The same first line, then `build: <git describe>` and `commit: <hash>` naming the source the binary was compiled from (`unknown` outside a git checkout), and exit `0`. The version is written once per release, so these two lines are what tell two builds of one release cycle apart. |

The solver options are described on [`einheit lp`](/cli/lp/).
