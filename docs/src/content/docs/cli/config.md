---
title: Solver settings
description: Set the solver's algorithm choices in a TOML file with --config, or one at a time with --set.
sidebar:
  order: 3
---

Every choice about how the solver works — the simplex method, presolve, pricing, the ratio test,
factorization — is a **setting**. Settings are not command-line flags. Put them in a TOML file and
pass it with `--config`, or change one with `--set`.

```console
$ einheit model.mps --config tuned.toml
$ einheit model.mps --set presolve.mode=off --set dual_simplex.pricing=devex
```

A run with no settings uses the shipped configuration, which is the configuration the benchmarks
measure.

## The file

A config file is TOML. Each part of the solver is a table, and each setting is a key in it:

```toml
[presolve]
mode = "off"

[dual_simplex]
pricing = "devex"

[dual_simplex.ratio_test]
bound_flip = false

[factorization]
eta_budget = 50
```

The tables are `simplex`, `presolve`, `scaling`, `primal_simplex`, `dual_simplex` (with
`phase1`, `steepest_edge`, `ratio_test`, `perturbation`, `slipstream` and `row_choice` inside
it), `factorization`, `solves`, `resync`, `adaptive` and `warm_start`. The
[option reference](/cli/reference/#solver-settings) lists every setting with its values and
default.

A dotted key means the same as the table form, so `dual_simplex.phase1.method = "costshift"` at
the top of a file is the same setting as `method = "costshift"` under `[dual_simplex.phase1]`.

## Worked examples

Complete files, not fragments. Each one loads as it stands:

```console
$ einheit model.mps --config numerics.toml
```

### Diagnosing a numerically hard model

Everything that makes a solve easier to reason about, at the cost of speed: no presolve, so the
model the simplex sees is the model you wrote; no scaling, so the numbers are yours; tighter
tolerances; and the drift check on every pivot.

```toml
# numerics.toml — reproducible and conservative, not fast.
[simplex]
driver = "dual"

[presolve]
mode = "off"

[scaling]
enabled = false

[solves]
drift_check_alpha = true

[factorization]
markowitz_limit = "exact"  # the exhaustive pivot search, not the capped one
refactor_clock = 1.0       # rebuild sooner than the shipped 2.0
eta_budget = 50            # and never accumulate a long eta file
```

The **tolerances** are not in this file, because they are not settings: `feasibility_tol` and
`optimality_tol` are library-only `Options` fields with no config key and no flag. Set them through
the [Rust library](/library/embedding/). `--max-iters` and `--time-limit` are flags, not settings
either.

### Pinning a benchmark arm

A configuration that will not move when a default flips. Every value is named, so the file is the
record of what ran; nothing is left to `Options::default()`.

```toml
# arm-a.toml — name every knob the comparison depends on.
[simplex]
driver = "dual"

[dual_simplex]
pricing = "steepest"

[dual_simplex.steepest_edge]
smart_refresh = true
sustain = true
exact_on_accept = true

[dual_simplex.ratio_test]
bound_flip = true
movability_screen = true

[dual_simplex.phase1]
method = "boundflip"
strategy = "adaptive"

[presolve]
mode = "on"

[scaling]
enabled = true
```

:::tip[Generate one instead of writing it]
`einheit config > arm-a.toml` prints every setting with its shipped default, all commented out.
Uncomment what the comparison depends on. That way the file cannot name a setting that does not
exist, and it cannot disagree with the binary that wrote it.
:::

### Turning one option off

The smallest useful file. Reach for `--set` instead when it is genuinely one setting; a file is
worth it once you want the choice recorded.

```toml
# no-presolve.toml
[presolve]
mode = "off"
```

## One setting: `--set`

`--set key=value` changes one setting. The key is the table path and the setting's name, joined
by dots. Repeat `--set` to change several:

```console
$ einheit lp model.mps --set simplex.driver=primal --set primal_simplex.pricer=dantzig
```

Switches take `true` or `false` (`on` and `off` are accepted too). A value in quotes has the
quotes removed, so `--set 'factorization.backend="bump"'` works.

## Print every setting: `einheit config`

`einheit config` prints every setting as a TOML file, each with its description and its shipped
default:

```console
$ einheit config > einheit.toml
```

```toml
# einheit solver settings. A commented-out setting keeps the shipped default shown after it.
# Load a file like this one with `einheit model.mps --config FILE`, or change one setting with
# `--set section.key=value`.

[simplex]

# Which simplex algorithm solves the LP; `primal` is the cross-check (primal | dual)
# driver = "dual"
…
```

Every line is commented out, so the printed file changes nothing until you uncomment a setting
and edit it. A setting whose default is chosen inside the solver library prints no value; leaving
it commented keeps that default.

`einheit config` takes `--config` and `--set` too. The settings they change are printed as live
lines, so the output is a file that reproduces them:

```console
$ einheit config --config base.toml --set presolve.mode=off > run.toml
```

## Order

`--config` and `--set` apply left to right, so a later one overrides an earlier one. Pass the file
first and the overrides after it:

```console
$ einheit model.mps --config tuned.toml --set presolve.mode=on
```

Inside one file, a setting that configures several others applies first, so a more specific
setting beside it takes effect. `dual_simplex.slipstream.enabled = true` with
`candidate_set = false` enables the slipstream configuration without its candidate set.

## Errors

A file or `--set` that names an unknown setting, or gives a value a setting does not accept, stops
the run before the model is read. The error names the setting and says what it accepts:

```console
$ einheit model.mps --set dual_simplex.pricng=devex
error: --set dual_simplex.pricng=devex: unknown setting `dual_simplex.pricng` (did you mean `dual_simplex.pricing`?)

$ einheit model.mps --set dual_simplex.pricing=dvex
error: --set dual_simplex.pricing=dvex: wants one of: dantzig, steepest, devex
```

Some switches only turn a behaviour on, and have no off state of their own. Setting one of them to
`false` is refused rather than ignored, because a setting that silently does nothing would make a
benchmark compare the default against itself.

## Plugins

Four more keys select [plugins](/plugins/) and set their settings. They are listed at the end of
`einheit config`'s output, with the names the binary offers:

| Key | Takes | Default |
| --- | --- | --- |
| `lp.backend` | the backend that solves the model | `"einheit.simplex"` |
| `observers.enabled` | a list of observers | `[]` |
| `controllers.enabled` | a list of controllers | `[]` |
| `plugins.<plugin>.<setting>` | one setting a plugin declares | the plugin's default |

See [Selecting plugins](/plugins/selecting/).

## Settings and the former flags

Each setting used to be a flag of `einheit lp`. Those flags are gone: passing one is refused, and
the error names the setting that replaced it, so an old script stops on its first run instead of
solving with the default:

```text
note: `--edge-weight` is now the solver setting `dual_simplex.pricing`: pass `--set dual_simplex.pricing=VALUE`, or put it in a --config file (`einheit config` lists every setting)
```

The [option reference](/cli/reference/#solver-settings) shows the former flag beside each setting,
for reading older command lines; a setting added since has none and shows `—`.
