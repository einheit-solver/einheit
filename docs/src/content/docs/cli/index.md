---
title: The einheit command
description: The einheit binary — invocation, help, model classification, exit codes.
sidebar:
  order: 1
---

One binary drives the LP solver and the MILP solver.

```console
$ einheit model.mps                  # classify the model, then solve it as an LP or a MIP
$ einheit lp model.mps               # solve as an LP, even an integer model's relaxation
$ einheit mip model.mps              # solve by branch and bound
$ einheit lp model.mps --solution-file model.sol
```

The MILP solver is a preview. Its subcommand is described in [`einheit mip`](/cli/mip/).

## Help

`-h` prints the common options and `--help` all of them, each with its default. Both work on
`einheit` and on `einheit lp`, and `einheit help lp` prints the subcommand's full help. Solver
settings (presolve, pricing, factorization, …) are not options: they are set with `--config` or
`--set`, and `einheit config` lists every one of them (see [Solver settings](/cli/config/)).
`einheit mip`, `einheit form`, `einheit form solve` and `einheit form flatten` take `-h` and
`--help` too.

On a terminal the help is in colour, and so are usage errors. `--color` sets when colour is used,
in every subcommand:

- `auto` (the default) uses colour on a terminal. Colour is off when `NO_COLOR` is set to a
  non-empty value, when `CLICOLOR=0`, or when `TERM=dumb`, and `CLICOLOR_FORCE` turns it on even
  when the output is not a terminal.
- `always` uses colour even in a pipe or a file.
- `never` turns it off.

Without `--color`, the `EINHEIT_COLOR` environment variable takes the same values. The option
overrides the variable, and the variable overrides `NO_COLOR`.

```console
$ einheit -h
einheit — a linear and mixed-integer programming solver. Solves an MPS or LP file: a linear program
with the simplex method, a model with integer variables by branch and bound (a preview).

Usage: einheit [OPTIONS] <INSTANCE>
       einheit <COMMAND>

Commands:
  lp      Solve the model as a linear program; on an integer model, solve its relaxation
  config  Print every solver setting with its default, as a TOML file --config can read
  mip     Solve the model by branch and bound (a preview); `einheit mip --help` lists its options
  form    Flatten or solve an einheit_form model file and its data (a preview): `einheit form solve
          <model.efm> <data.efd>`
  help    Print this message or the help of the given subcommand(s)

Arguments:
  <INSTANCE>  The model to solve: an MPS file, or a CPLEX LP file when the name ends in `.lp`;
              either may be gzipped (`.mps.gz`, `.lp.gz`)

Options:
  -h, --help     Print help (see more with '--help')
  -V, --version  Print version

Solver settings:
  -c, --config <PATH>    Read solver settings from a TOML file; `einheit config` prints one with
                         every setting
  -s, --set <KEY=VALUE>  Change one solver setting, e.g. `--set lp.simplex.presolve.mode=off`;
                         repeatable, applied after the file

Input:
      --mps-format <free|fixed|auto>  How to read an MPS file: `free` (whitespace-separated),
                                      `fixed` (column positions), or `auto` [default: auto]

Output:
      --solution                   Print the optimal primal point on stdout, one `sol.NAME=value`
                                   line per column [default: off]
      --solution-file <PATH>       Write the solution to PATH: `.sol` text (`name value` per
                                   column), or JSON with row activities, duals and reduced costs
                                   when PATH ends in `.json` [default: none]
      --stats                      Append solver counters to stdout as a `stats.*=value` block
                                   [default: off]
      --color <auto|always|never>  When to use colour in help, errors and the terminal display;
                                   `auto` colours a terminal unless NO_COLOR is set. Without it,
                                   EINHEIT_COLOR decides [default: auto]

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
the file text. If any column is marked integer or binary, the model is solved by branch and bound,
as by `einheit mip`. Otherwise it is solved as an LP, as by `einheit lp`.

Two properties:

- **It cannot be fooled by a comment.** Detection reads the parsed columns, so an `INTORG` string
  in a comment does not change the routing.
- **It costs exactly one parse.** The model is read once and handed to the solver.

An explicit subcommand always takes precedence. `einheit lp` on an integer model solves the
**relaxation**, which is a well-defined solve of the same model. `einheit mip` on a model without
integer columns solves it by branch and bound, which ends at the root.

`einheit` without a subcommand accepts the options of `einheit lp` for a linear program and the
options of `einheit mip` for an integer model.

A build of `einheit` without the [`mip` cargo feature](/install/features/#mip) has no MILP solver.
It refuses an integer model with a message on stderr and a non-zero exit, and names `einheit lp`
for the relaxation.

## Input format

Chosen by extension: `.lp` is read as [CPLEX LP format](/formats/lp/), anything else
(including `.mps`) as [MPS](/formats/mps/). Both readers produce the same model, so
everything downstream is format-agnostic. A file whose name ends in `.gz` is decompressed as it
is read, and the extension before `.gz` picks the format: `afiro.mps.gz` is MPS and
`model.lp.gz` is LP.

## Exit status

| Situation | Exit code |
| --- | --- |
| The solve ran to a conclusion — optimal, infeasible, unbounded, or a resource cap | `0` |
| `-h`, `--help`, `--version` | `0` |
| An unknown option, a missing or invalid value, or no instance | `2`, with a message on **stderr** |
| An unreadable or unparsable file, an integer model in a build without the `mip` feature, or a rejected option combination | `1`, with a message on **stderr** |

A non-optimal *solve* is not an error. A genuinely infeasible model exits `0` and reports
`Infeasible`, because that is an answer. Only usage and input problems fail.

```console
$ einheit lp model.mps --typo
error: unexpected argument '--typo' found

$ einheit lp model.mps --set lp.simplex.presolve.mode=maybe
error: --set lp.simplex.presolve.mode=maybe: wants one of: on, off, auto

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
| `--color <auto\|always\|never>` | When to use colour in help, usage errors and the terminal display; see [Help](#help). Accepted by every subcommand. |
| `-V` | Print `einheit <version>` and exit `0`. |
| `--version` | The same first line, then `build: <git describe>` and `commit: <hash>` naming the source the binary was compiled from (`unknown` outside a git checkout), `profile: <name>` naming the Cargo profile it was built with (`dist` for a shipped binary), `pgo: <name>` naming the profile-guided optimization profile it was built with (`none` without one), and `plugin ABI: <major>.<minor>` naming the [plugin ABI](/plugins/abi/) version it loads. It exits `0`. The version is written once per release, so the `build:` and `commit:` lines are what tell two builds of one release cycle apart. |

The LP solver's options are described on [`einheit lp`](/cli/lp/), and the MILP solver's on
[`einheit mip`](/cli/mip/), and every option of both is in the [option reference](/cli/reference/).
