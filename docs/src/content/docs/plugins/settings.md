---
title: Plugin settings
description: Declare a plugin item's settings in Rust, C or C++, and set them from the command line, a settings file, Python or a Rust program.
sidebar:
  order: 3
---

A plugin item can declare settings. Each setting has a key, a type, a default and a one-sentence
help text. einheit checks every value a run sets against the declaration before the model is
read, and creates the item with every declared setting present, at its default unless the run set
it.

## Types

| Type | Rust | C | C++ |
| --- | --- | --- | --- |
| Boolean | `Setting::bool` | `EH_VALUE_BOOL` | `Setting::boolean` |
| Integer | `Setting::int` | `EH_VALUE_INT` | `Setting::integer` |
| Floating-point number | `Setting::float` | `EH_VALUE_FLOAT` | `Setting::number` |
| String | `Setting::string` | `EH_VALUE_STR` | `Setting::string` |
| One of a list of strings | `Setting::choice` | `EH_VALUE_CHOICE`, with `choices` | `Setting::choice` |

Keys use lower-case ASCII letters, digits, `-` and `_`, and start with a letter.

## Declare a setting

In Rust and C++, a setting belongs to the item added just before it:

```rust
Plugin::new("my-plugin", env!("CARGO_PKG_VERSION"))
    .controller("budget", |config| Ok(Budget::new(config)))
    .setting(Setting::int("max_iterations", 10_000, "Stop after this many iterations."))
```

```cpp
EINHEIT_PLUGIN(ep::Plugin("my-plugin", "1.0.0")
                   .controller<Budget>("budget")
                   .setting(ep::Setting::integer("max_iterations", 10000,
                                                 "Stop after this many iterations.")))
```

In C, an item lists its `EhSettingSpec` values in `settings` and `n_settings`. A choice's default
is a string value (`EH_VALUE_STR`):

```c
static const EhSettingSpec budget_settings[] = {
    {
        .size = sizeof(EhSettingSpec),
        .key = EH_LITERAL("max_iterations"),
        .help = EH_LITERAL("Stop after this many iterations."),
        .kind = EH_VALUE_INT,
        .default_value = {.kind = EH_VALUE_INT, .int_ = 10000},
    },
};
```

## Read a setting

The function that creates an item receives its settings: `Config` in Rust and C++, `EhConfig` in
C. In Rust, `config.int("max_iterations")` returns `Option<i64>`; `bool`, `float` and `str` read
the other types. In C++, `config.integer("max_iterations")`; `boolean`, `number` and `string`
read the others. In C, loop over `config->entries` and compare each key. The examples on the kind
pages read theirs: the [controller](/plugins/kinds/controller/#example), the
[LP backend](/plugins/kinds/lp-backend/#example) and the [brancher](/plugins/kinds/brancher/#example).

## Where a run sets them

A part's settings sit under the strategy it fills and its qualified name,
`<strategy>.<plugin>.<item>.<key>`:

| Kind | Settings under |
| --- | --- |
| LP backend | `lp.<plugin>.<item>` |
| Dual pricer | `lp.simplex.method.dual.pricing.<plugin>.<item>` |
| Primal pricer | `lp.simplex.method.primal.pricing.<plugin>.<item>` |
| Ratio test | `lp.simplex.method.primal.ratio_test.<plugin>.<item>` |
| Observer | `observers.<plugin>.<item>` |
| Controller | `controllers.<plugin>.<item>` |
| Brancher | `mip.branching.<plugin>.<item>` |
| Primal heuristic | `mip.heuristics.<plugin>.<item>` |
| Cut separator | `mip.cuts.separators.<plugin>.<item>` |
| Lazy-constraint check | `mip.lazy.<plugin>.<item>` |

### From the command line or a settings file

```toml
[lp."my-plugin.fast"]
depth = 3
mode = "thorough"

[controllers."my-plugin.budget"]
max_iterations = 500

[mip.lazy."tsp.subtours"]
depth = 3
```

```console
$ einheit lp model.mps --set lp.use=my-plugin.fast --set lp.my-plugin.fast.depth=3
```

In a file the qualified name is quoted, because it contains a dot. With `--set` it is written out:
plugin and item names contain no dot, so `lp.my-plugin.fast.depth` is unambiguous.

A setting of a part the run does not select is refused, as is an unknown setting, a value of the
wrong type, or a part that is not loaded. The run stops before the model is read, and the error
names the key:

```text
einheit lp: `lp.my-plugin.fast`: `my-plugin.fast` has no setting `width`; it has: depth, mode
einheit lp: `lp.my-plugin.fast.depth` sets a setting of `my-plugin.fast`, which this run does not select in `lp.use`
```

`einheit config` prints the settings of every loaded part with their help and defaults, commented
out, after the solver settings.

### From Python

`plugin_settings` sets each part's settings for one call, by the part's qualified name:

```python
sol = einheit.solve(
    lp,
    controllers=["my-plugin.budget"],
    plugin_settings={"my-plugin.budget": {"max_iterations": 500}},
)
```

A value must be a `bool`, `int`, `float` or `str`. Every setting a call does not set is at its
default; one call's settings never carry over to the next. See [Plugins in Python](/plugins/python/).

### From a Rust program

`Registry::configure_text` sets an item's settings from text values, as a settings file or
`--set` gives them, and checks each against the declaration:

```rust
registry.configure_text("my-plugin.budget", [("max_iterations", "500")])?;
```

A setting not given keeps its value. `Registry::configure` replaces all of an item's settings with
a `PluginConfig` of typed values. Either applies to the items the registry creates afterwards.
