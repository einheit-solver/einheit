---
title: Selecting plugins
description: Choose the LP backend, the dual pricer, the primal pricer and ratio test, the observers, the controllers and the MILP search's parts of a run from a settings file or --set.
sidebar:
  order: 7
---

The `einheit` command selects plugin parts through [solver settings](/cli/config/), in a
`--config` file or with `--set`. A plugin must be loaded first; see
[Loading plugins](/plugins/loading/).

## Choose the backend

`lp.use` names the backend that solves the model. The default is the built-in simplex,
`simplex`.

```toml
[lp]
use = "my-plugin.fast"
```

```console
$ einheit lp model.mps --set lp.use=my-plugin.fast
```

A plugin backend solves the model it is given. The built-in simplex's presolve, scaling and dual
form do not run in front of it. On a terminal, the Solve row names the backend and its plugin:

```text
Solve    my-plugin.fast (my-plugin@0.1.0) · 27 iterations
```

`--solution`, `--solution-file` and `--fingerprint` work with any backend. `--stats` and `mip.heuristics.dive.enabled`
report the built-in simplex's internals and are refused with a plugin backend.

## Settings a backend does not read

The built-in simplex's settings sit under `lp.simplex`. A plugin backend declares which of its
tables it reads, named as they sit under `lp.simplex` (`presolve` for `lp.simplex.presolve.*`), and
most read none. A run that sets a setting the selected backend does not read is refused before the
model is read:

```console
$ einheit lp model.mps --set lp.use=my-plugin.fast --set lp.simplex.presolve.mode=off
einheit lp: `lp.simplex.presolve.mode` is a setting of the built-in simplex, and the selected backend `my-plugin.fast` does not read it; remove it or select `simplex`
```

This keeps a run from setting something that would be ignored.

## Choose the dual pricer

`lp.simplex.method.dual.pricing.use` names the leaving-row rule of the built-in dual simplex. It
takes one of the built-in pricers (`steepest`, the default, `devex` or `dantzig`) or a plugin's
dual pricer by its qualified name:

```toml
[lp.simplex.method.dual.pricing]
use = "my-plugin.relative"
```

```console
$ einheit lp model.mps --set lp.simplex.method.dual.pricing.use=my-plugin.relative
```

The pricer replaces only the choice of the leaving row: presolve, scaling, the ratio test and the
rest of the built-in simplex run as before. It is used for every solve of the run, including the
warm re-solves of `mip.heuristics.dive.enabled`. The pricer owns the whole choice of the leaving row; the built-in pricers'
positive-edge preference does not apply to it. `--stats` names it in `stats.composition`.

## Choose the primal pricer and the ratio test

`lp.simplex.method.primal.pricing.use` names the entering-variable rule of the built-in primal
simplex, and `lp.simplex.method.primal.ratio_test.use` its leaving-row rule. Each takes one of
einheit's own (`devex`, the default, or `dantzig`; `harris`, the default, or `standard`) or a
plugin's item by its qualified name:

```toml
[lp.simplex.method.primal.pricing]
use = "my-plugin.devex"
[lp.simplex.method.primal.ratio_test]
use = "my-plugin.textbook"
```

They are used by every primal loop of the run: the primal simplex
(`lp.simplex.method.use = "primal"`), the primal cleanup after the dual simplex, and the warm
re-solves of `--dive`. `--stats` names them in `stats.composition`.

## Add observers and controllers

`observers.use` and `controllers.use` list parts by name. They run in the order listed.

```toml
[observers]
use = ["my-plugin.log"]

[controllers]
use = ["my-plugin.budget"]
```

With `--set`, separate the names with commas:

```console
$ einheit lp model.mps --set observers.use=my-plugin.log,other.trace
```

The live status line on a terminal is shown as before; the listed observers run beside it.

## Choose the MILP search's parts

The MILP search selects its brancher, heuristics, separators and lazy-constraint checks the same
way, under `mip`:

```console
$ einheit mip model.mps --set mip.lazy.tsp.subtours.enabled=true
```

The settings and their defaults are listed in [MIP plugins](/plugins/mip/#select-a-mip-plugin).

## Set a part's settings

Each part's settings sit under the strategy it fills and its qualified name, such as
`controllers.my-plugin.budget.max_iterations`. See [Plugin settings](/plugins/settings/).

## Short names

A name without a plugin, such as `fast`, is accepted when exactly one loaded plugin has a part of
that kind with that name. Use the qualified name in files you keep, so that loading another plugin
later cannot make the name ambiguous.
