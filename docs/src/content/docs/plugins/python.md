---
title: Plugins in Python
description: Use installed einheit plugins from Python by name — LP backends, dual and primal pricers, ratio tests, observers, controllers and the MILP search's parts.
sidebar:
  order: 4
---

A solve can use the parts of installed [plugins](/plugins/) by name: an LP backend, a dual
pricer, observers and controllers, and for a model with integer columns the MILP search's
brancher, heuristics, separators and lazy-constraint checks. A plugin is a shared library, written in Rust, C or C++; Python
code cannot be a plugin, and a solve takes no Python functions. To watch or stop a solve, install a
plugin that has an observer or a controller and select it by name.

## Use installed plugins

A plugin is installed into the user plugin folder with `cargo einheit install`, as for the command
line; see [Loading plugins](/plugins/loading/#install-a-plugin).

```sh
cargo einheit install my-plugin
```

A solve that names a plugin's part loads that plugin, and `einheit.plugins()` loads every
installed plugin. A library in the folder that cannot be loaded is skipped with an
`einheit.PluginWarning`, unless a solve names it, which raises `einheit.PluginError`.

### List the plugins

```python
for p in einheit.plugins():
    print(p.name, p.version, p.backends, p.observers, p.controllers)
    for item in p.items:
        for s in item.settings:
            print("  ", item.name, s.key, s.kind, s.default, s.help)
```

`einheit.plugins()` includes einheit's own parts, as the plugin `einheit`.

### Select parts by name

```python
sol = einheit.solve(
    lp,
    backend="my-plugin.fast",
    observers=["my-plugin.log"],
    controllers=["my-plugin.budget"],
    plugin_settings={"my-plugin.budget": {"max_iterations": 500}},
)
print(sol.backend, sol.plugin)  # my-plugin.fast my-plugin@0.1.0
```

- `backend` names an LP backend; `None` is the built-in simplex. A plugin backend solves the model
  as given: `driver`, `presolve` and `edge_weight` belong to the built-in simplex, and only
  `max_iters` and `time_limit` reach the plugin.
- `observers` and `controllers` name observers and controllers, which run in the order given. They
  work with any backend, including the built-in simplex.
- `dual_pricer` names the built-in dual simplex's leaving-row rule: einheit's own `"steepest"`,
  `"devex"` or `"dantzig"`, or a plugin's dual pricer. It chooses what `edge_weight` chooses, so
  naming both raises `ValueError`. `PluginInfo.dual_pricers` lists a plugin's pricers.
- `primal_pricer` and `ratio_test` name the primal loops' entering-variable rule and ratio test:
  einheit's own (`"devex"` or `"dantzig"`; `"harris"` or `"standard"`) or a plugin's.
  `PluginInfo.primal_pricers` and `PluginInfo.ratio_tests` list a plugin's.
- `plugin_settings` sets each part's settings for this call, by the part's qualified name. Every
  setting a call does not set is at its default; one call's settings never carry over to the next.
- A name without a plugin, such as `"fast"`, is accepted when exactly one plugin has a part of that
  kind with that name.

An unknown name, an unknown setting, or a value of the wrong type raises `ValueError` before the
solve starts. A setting value must be a `bool`, `int`, `float` or `str`. A plugin backend that fails
raises `ValueError` with its message. A package whose plugin library cannot be loaded raises
`einheit.PluginError`.

`Solution.backend` and `Solution.plugin` name the backend that solved and its plugin as
`name@version`.

### Select the MILP search's parts

On a model with integer columns, `einheit.solve` runs the MILP search, and these arguments select
its parts:

| Argument | Selects | As |
| --- | --- | --- |
| `brancher` | the branching rule; one name | `mip.branching.use` |
| `heuristics` | the primal heuristics; a list that replaces the default set | the `mip.heuristics.<name>.enabled` switches |
| `separators` | the cut separators; a list that replaces the default set | the `mip.cuts.<name>.enabled` switches |
| `lazy` | the lazy-constraint checks; a list | the `mip.lazy.<plugin>.<item>.enabled` switches |

```python
sol = einheit.solve(lp, lazy=["tsp.subtours"], workers=1)
```

A list replaces the default list. `plugin_settings` sets their settings the same way.
`einheit.plugins()` lists MIP items with the kinds `"mip-brancher"`, `"mip-heuristic"`,
`"mip-separator"` and `"mip-lazy"`, and each `PluginInfo` has the attributes `branchers`,
`heuristics`, `separators` and `lazy`. The other arguments of a MIP solve are described on the einheit-mip
[Python](/python/mip/) page.

## Load a plugin by path, or leave plugins out

```python
einheit.load_plugin("target/release/libmy_plugin.so")      # a library outside the folder
einheit.configure_plugins(disable=["old-plugin"])           # never load this installed plugin
einheit.configure_plugins(discover=False)                    # read no plugin folder at all
```

`configure_plugins` applies to every later solve; a plugin already loaded stays loaded.

## The project file

A project can list the plugins it needs in `einheit.toml` or `[tool.einheit]` in `pyproject.toml`
(see [Loading plugins](/plugins/loading/#the-project-file)). The first time Python loads plugins it
checks that list against what is installed, and raises `einheit.PluginError` naming
`cargo einheit sync` when a plugin is missing or at another version. Python reads only the plugin
list from that file, never its solver settings: a script's settings come from its code.

See [Writing a plugin in Rust](/plugins/writing/), [in C](/plugins/c/) or [in C++](/plugins/cpp/)
for the library itself.
