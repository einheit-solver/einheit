---
title: Selecting plugins
description: Choose the LP backend, the observers and the controllers of a run, and set a plugin's own settings, from a settings file or --set.
sidebar:
  order: 4
---

The `einheit` command selects plugin parts through [solver settings](/cli/config/), in a
`--config` file or with `--set`. A plugin must be linked into the binary first; see
[Plugins](/plugins/).

## Choose the backend

`lp.backend` names the backend that solves the model. The default is the built-in simplex,
`einheit.simplex`.

```toml
[lp]
backend = "my-plugin.fast"
```

```console
$ einheit lp model.mps --set lp.backend=my-plugin.fast
```

A plugin backend solves the model it is given. The built-in simplex's presolve, scaling and dual
form do not run in front of it. On a terminal, the Solve row names the backend and its plugin:

```text
Solve    my-plugin.fast (my-plugin@0.1.0) · 27 iterations
```

`--solution`, `--solution-file` and `--fingerprint` work with any backend. `--stats` and `--dive`
report the built-in simplex's internals and are refused with a plugin backend.

## Settings a backend does not read

Every setting in `einheit config` other than the four plugin keys belongs to the built-in
simplex. A plugin backend declares which of those tables it reads, and most read none. A run
that sets a setting the selected backend does not read is refused before the model is read:

```console
$ einheit lp model.mps --set lp.backend=my-plugin.fast --set presolve.mode=off
einheit lp: `presolve.mode` is a setting of the built-in simplex, and the selected backend `my-plugin.fast` does not read it; remove it or select `einheit.simplex`
```

This keeps a run from setting something that would be ignored.

## Add observers and controllers

`observers.enabled` and `controllers.enabled` list parts by name. They run in the order listed.

```toml
[observers]
enabled = ["my-plugin.log"]

[controllers]
enabled = ["my-plugin.budget"]
```

With `--set`, separate the names with commas:

```console
$ einheit lp model.mps --set observers.enabled=my-plugin.log,other.trace
```

The live status line on a terminal is shown as before; the listed observers run beside it.

## Set a plugin's settings

A plugin declares its settings, each with a type and a default. Set them under
`[plugins.<plugin>]`:

```toml
[plugins.my-plugin]
depth = 3
mode = "thorough"
```

```console
$ einheit lp model.mps --set plugins.my-plugin.depth=3
```

An unknown setting, a value of the wrong type, or a plugin that is not linked stops the run
before the model is read, and the error names the key:

```text
einheit lp: `plugins.my-plugin.width`: unknown setting; `my-plugin` has: depth, mode
```

`einheit config` prints every linked plugin's settings with their help and defaults, commented
out, after the solver settings.

## Short names

A name without a plugin, such as `fast`, is accepted when exactly one linked plugin has a part of
that kind with that name. Use the qualified name in files you keep, so that linking another plugin
later cannot make the name ambiguous.
