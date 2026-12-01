---
title: Solver settings
description: Set the solver's algorithm choices in a TOML file with --config, or one at a time with --set.
sidebar:
  order: 3
---

Every choice about how the solver works — the simplex method, presolve, pricing, the ratio test,
factorization, and for a MIP solve the branching rule, the heuristics and the cut separators — is a
**setting**. Put settings in a TOML file and pass it with `-c`/`--config`, or change one with
`-s`/`--set`. Neither `einheit lp` nor `einheit mip` takes a command-line flag for a setting. A MIP
solve reads the `mip.*` settings; see [MIP settings](#mip-settings).

```console
$ einheit model.mps --config tuned.toml
$ einheit model.mps --set lp.simplex.presolve.mode=off --set lp.simplex.method.dual.pricing.use=devex
```

A run with no settings uses the shipped configuration, which is the configuration the benchmarks
measure.

## The file

A config file is TOML. Settings form a tree: a **strategy** chooses one component with `use`, and
the settings of the chosen component sit below it. Each part of the tree is a table, and each
setting is a key in it:

```toml
[lp.simplex.presolve]
mode = "off"

[lp.simplex.method.dual.pricing]
use = "devex"

[lp.simplex.method.dual.ratio_test]
long_step = false

[lp.simplex.factorization.rebuild]
eta_budget = 50
```

The tree of the built-in simplex:

| Key | What it holds |
| --- | --- |
| `lp.use` | the component that solves the LP: `simplex`, the built-in simplex; `ipm`, the built-in [interior-point method](/lp/interior-point/); or a [plugin](/plugins/selecting/) backend |
| `lp.simplex` | the built-in simplex's settings, with the tables `presolve`, `scaling`, `dualize`, `factorization`, `solves`, `resync` and `dive` |
| `lp.simplex.method.use` | the simplex method: `dual`, `primal`, or `by_shape` (chosen by the model's shape) |
| `lp.simplex.method.dual` | the dual simplex's settings, with the tables `phase1`, `ratio_test`, `perturbation`, `slipstream` and `row_choice` |
| `lp.simplex.method.dual.pricing.use` | the dual pricing rule: `steepest`, `devex`, `dantzig`, or `auto` (steepest edge or Devex, chosen per model) |
| `lp.simplex.method.dual.pricing.steepest` | the steepest-edge settings |
| `lp.simplex.method.dual.phase1.use` | the dual phase 1: `boundflip`, `costshift`, or `auto` (chosen per model by `phase1.auto.shift_share`); each has its settings in a table of its own name |
| `lp.simplex.method.primal` | the primal simplex's settings |
| `lp.simplex.method.primal.pricing.use` | the primal pricing rule: `devex` or `dantzig` |
| `lp.simplex.factorization.use` | the factorization kernel: `bump`, `markowitz` or `flat_csc` |
| `lp.ipm` | the [interior-point method](/lp/interior-point/)'s settings, read when `lp.use = "ipm"` |

The [option reference](/cli/reference/#solver-settings) lists every setting with its values and
default. The MIP solver's settings are the `mip.*` tree, described in [MIP settings](#mip-settings).

A dotted key means the same as the table form, so `lp.simplex.method.dual.phase1.use =
"costshift"` at the top of a file is the same setting as `use = "costshift"` under
`[lp.simplex.method.dual.phase1]`.

A setting of a component that its strategy does not choose is refused when the strategy is set. With
`lp.simplex.method.use = "primal"`, any `lp.simplex.method.dual` setting stops the run, because it
would never be read. A strategy left unset may be decided while the model is solved (the dual pricing
rule is), so the settings of each of its components are accepted.

### The file's version

A file can state the version of the settings schema it was written for, as a top-level key before
any table. `einheit config` writes it on the file's first setting line:

```toml
config_version = 2

[lp.simplex.presolve]
mode = "off"
```

The key is optional. A file without it is read as the current version, which is 2. A file that
states a newer version than the binary reads is refused, because its settings may mean something
this binary does not know. `--set` takes no version; it always uses the current names.

Version 0 is the schema of release 0.7.0 and earlier. A file that states `config_version = 0` is translated
to version 1 before it is read: each setting that moved is read under its new name, and settings
that version 1 folded into one choice are read as that choice, so the file loads with the meaning
it was written with. For example, this version-0 file loads as `lp.simplex.presolve.mode =
"strict"` and `mip.heuristics.queue.mode = "beside"`:

```toml
config_version = 0

[lp.simplex.presolve]
mode = "on"
strict = true

[mip.heuristic_queue]
enabled = true
```

A version-0 combination that version 1 cannot express is refused with the keys named, so rewrite
those settings under their current names. A version-0 file then goes through the version-1
translation below.

Version 1 counted every thread of a MILP search as a racer. Version 2 calls every thread a
worker, split into racers and heuristic workers (see [threads](/milp/search/#threads)). A file
that states `config_version = 1` is translated: `mip.racers` is read as `mip.workers`,
`mip.heuristics.queue.pool.workers` as `mip.heuristic_workers`, and
`mip.heuristics.queue.pool.jumpers.count` as `mip.jumpers`, so the file runs on the same threads
as before.

A file without `config_version` is read as the current version, so an old setting name in it is
refused with its new name, and `mip.racers` in it counts racers only.

A later rename comes with a new version and a translation from the version before it.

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
[lp.simplex.method]
use = "dual"

[lp.simplex.presolve]
mode = "off"

[lp.simplex.scaling]
enabled = false

[lp.simplex.solves]
drift_check = true

[lp.simplex.factorization]
markowitz_limit = "exact"  # the exhaustive pivot search, not the capped one

[lp.simplex.factorization.rebuild]
fill_clock = 1.0           # rebuild sooner than the shipped clock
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
[lp.simplex.method]
use = "dual"

[lp.simplex.method.dual.pricing]
use = "steepest"

[lp.simplex.method.dual.pricing.steepest]
smart_refresh = true
sustain = true
exact_on_accept = true

[lp.simplex.method.dual.ratio_test]
long_step = true
movability_screen = true

[lp.simplex.method.dual.phase1]
use = "boundflip"

[lp.simplex.method.dual.phase1.boundflip]
pace = "adaptive"

[lp.simplex.presolve]
mode = "on"

[lp.simplex.scaling]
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
[lp.simplex.presolve]
mode = "off"
```

## One setting: `--set`

`--set key=value` changes one setting. The key is the table path and the setting's name, joined
by dots. Repeat `--set` to change several:

```console
$ einheit lp model.mps --set lp.simplex.method.use=primal --set lp.simplex.method.primal.pricing.use=dantzig
```

Switches take `true` or `false` (`on` and `off` are accepted too). A value in quotes has the
quotes removed, so `--set 'lp.simplex.factorization.use="bump"'` works.

## Print every setting: `einheit config`

`einheit config` prints every setting as a TOML file, each with its description and its shipped
default:

```console
$ einheit config > einheit.toml
```

```toml
# einheit solver settings. A commented-out setting keeps the shipped default shown after it. Load a
# file like this one with `einheit model.mps --config FILE`, or change one setting with `--set
# section.key=value`.

config_version = 2

[lp.ipm]

# The linear system each interior-point step is solved through: the cheapest by their
# factorizations, the normal equations, the augmented system, or the column-space normal equations
# (a model whose rows are all inequalities) (auto | normal | augmented | column)
# system = "auto"
…
```

Every line is commented out, so the printed file changes nothing until you uncomment a setting
and edit it. Each setting prints the value the solver ships with.

`einheit config` takes `--config` and `--set` too. The settings they change are printed as live
lines, so the output is a file that reproduces them:

```console
$ einheit config --config base.toml --set lp.simplex.presolve.mode=off > run.toml
```

The same holds for the MIP search's settings: a file's `[mip]` table and a `--set mip.…` are
printed as live lines under their `[mip.…]` tables. `einheit config --set mip.workers=1` prints
`racers = 1` under `[mip]`. They are checked as a MIP solve checks them, so a value the search
would refuse is refused here too.

## Order

`--config` and `--set` apply left to right, so a later one overrides an earlier one. Pass the file
first and the overrides after it:

```console
$ einheit model.mps --config tuned.toml --set lp.simplex.presolve.mode=on
```

Inside one file, a setting that configures several others applies first, so a more specific
setting beside it takes effect. `lp.simplex.method.dual.slipstream.mode = "by_size"` with
`candidate_set = "off"` engages the slipstream configuration without its candidate set.

## Errors

A file or `--set` that names an unknown setting, or gives a value a setting does not accept, stops
the run before the model is read. The error names the setting and says what it accepts:

```console
$ einheit model.mps --set lp.simplex.method.dual.pricng=devex
error: --set lp.simplex.method.dual.pricng=devex: unknown setting `lp.simplex.method.dual.pricng` (did you mean `lp.simplex.method.dual.pricing.use`?)

$ einheit model.mps --set lp.simplex.method.dual.pricing.use=dvex
error: --set lp.simplex.method.dual.pricing.use=dvex: wants one of: dantzig, steepest, devex, auto
```

A key from before the settings became a tree is refused with the key it is now:

```console
$ einheit model.mps --set dual_simplex.pricing=devex
error: --set dual_simplex.pricing=devex: `dual_simplex.pricing` is now `lp.simplex.method.dual.pricing.use`
```

Some switches only turn a behaviour on, and have no off state of their own. Setting one of them to
`false` is refused rather than ignored, because a setting that silently does nothing would make a
benchmark compare the default against itself.

## MIP settings

:::caution[Preview]
The MIP settings are part of the MILP preview. Names, values and defaults may change in any
release.
:::

A MIP solve, by [`einheit mip`](/cli/mip/) or by `einheit` on a model with integer columns, reads
the `mip.*` tree. Its strategies select the search's components: the branching rule, the primal
heuristics, the cut separators and the lazy-constraint checks. Its other keys configure the rest of
the search, such as `mip.probing.mode`. The limits and the output options are
[command-line options](/cli/reference/#mip-command-line-options) and have no setting.

One settings file can hold both solvers' settings. A MIP solve ignores the file's `[lp]` table, and
an LP solve ignores its `[mip]` and `[cli]` tables. A single `--set` for the other solver is
refused: a MIP solve refuses `--set lp.…`, and an LP solve refuses `--set mip.…`. The LP problems
a MIP solve solves at its root and its nodes do not read the `lp.*` settings; their settings are the
`mip.lp` table. `einheit config` prints the `mip.*` settings after the LP settings, together with
the plugin items each strategy can switch on. A setting a `--config` file or a
`--set` changed is printed live; every other setting is commented out with its default.

### Search settings

The [setting reference](/cli/reference/#mip-settings) lists every search setting with the values
it takes and its default. A setting that switches something on or off takes `true` or `false`,
and also `on` or `off`.

```toml
[mip]
racers = 1

[mip.cuts.root]
rounds = 10
freeze = "dual"

[mip.probing]
mode = "race"
cutoff = false
```

```console
$ einheit mip model.mps --set mip.cuts.root.rounds=10
```

`--config` files and `--set` settings apply from left to right, so the later one wins.
`-c tuned.toml --set mip.workers=1` runs one worker whatever `tuned.toml` says.

### Selecting components

The branching rule is one component, chosen by name with `mip.branching.use`. The primal
heuristics, the cut separators and the lazy-constraint checks are switched on one at a time: each
has its own `enabled` setting, so turning one on or off names that component alone, whatever the
default set is.

```toml
[mip.branching]
use = "pseudocost"
table = "racer"            # read by the rules that keep statistics: pseudocost, reliability

[mip.heuristics.dive]
enabled = true             # add the rounding dive to the default heuristics

[mip.cuts.zero_half]
enabled = true             # add zero-half cuts to the default separators

[mip.heuristics.pump_dp4]
enabled = false            # run no pump
```

```console
$ einheit mip model.mps --set mip.heuristics.dive.enabled=true --set mip.cuts.gmi.enabled=false
```

einheit's own heuristics are `fix_propagate`, `pump`, `pump_dp2`, `pump_dp3`, `pump_dp4`,
`pump_exp`, `pump_penalty_add`, `pump_penalty_mul`, `dive`, `sub_mip`, `tempering`, `crossover`,
`proximity`, `feasibility_jump`, `local_mip` and `feasible_rounding`, under `mip.heuristics`. Its
separators are `cmir`, `aggregation`, `gmi`, `indicator`, `clique` and `zero_half`, under
`mip.cuts`. The [setting reference](/cli/reference/#mip-settings) lists each switch with its default;
they are described on [Primal heuristics](/milp/heuristics/) and [Cutting planes](/milp/cuts/).
`indicator` applies to indicator constraints, which only the Rust library can build.

A plugin's item is switched on by its qualified name, `<plugin>.<item>`, quoted in a TOML file:

```toml
[mip.lazy."tsp.subtours"]
enabled = true
```

```console
$ einheit mip model.mps --set mip.lazy.tsp.subtours.enabled=true
```

See [MIP plugins](/plugins/mip/). The search's observers and controllers, and the plugin libraries
to load, are the keys in [Plugins](#plugins), which a MIP solve reads too. `cli.preview_notice` is
described in [The preview notice](/cli/mip/#the-preview-notice).

### Component settings

A component's settings sit beside its switch, under its strategy and its name. For a plugin item,
the name is qualified, and in a TOML file it is quoted.

```toml
[mip.branching.reliability]
sb_budget = "0.5"

[mip.heuristics.pump_dp4]
rounding = "propagate"

[mip.heuristics.fix_propagate]
flips = 128
```

```console
$ einheit mip model.mps --set mip.branching.reliability.sb_budget=0.5
```

The [option reference](/cli/reference/#component-settings) lists the settings of einheit's own
components with their values and defaults, and [Branching](/milp/branching/) describes what each
rule's settings change.

A MIP setting is refused, before the model is read, when its key is unknown, its value does not
parse, or it belongs to a component that is not selected.

## Plugins

These keys load [plugins](/plugins/), select their parts and set the parts' settings. They are
listed at the end of `einheit config`'s output, with the names the loaded plugins offer:

| Key | Takes | Default |
| --- | --- | --- |
| `lp.use` | the backend that solves the model | `"simplex"` |
| `observers.use` | a list of observers | `[]` |
| `controllers.use` | a list of controllers | `[]` |
| `plugins.path` | a list of plugin libraries or directories to load | `[]` |
| `<strategy>.<plugin>.<item>.<setting>` | one setting the selected item declares, where `<strategy>` is `lp`, `observers` or `controllers` | the item's default |

See [Selecting plugins](/plugins/selecting/).

## Settings and the former flags

Each setting used to be a flag of `einheit lp`. Those flags are gone: passing one is refused, and
the error names the setting that replaced it, so an old script stops on its first run instead of
solving with the default:

```text
note: `--edge-weight` is now the solver setting `lp.simplex.method.dual.pricing.use`: pass `--set lp.simplex.method.dual.pricing.use=VALUE`, or put it in a --config file (`einheit config` lists every setting)
```

The [option reference](/cli/reference/#solver-settings) shows the former flag beside each setting,
for reading older command lines; a setting added since has none and shows `—`.
