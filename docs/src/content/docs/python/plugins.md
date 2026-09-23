---
title: Callbacks and plugins
description: Watch or stop a solve from Python with callbacks, and write installable einheit plugins with pluggy.
sidebar:
  order: 6
---

Python code can watch a solve and stop it. It cannot replace a part of the solver; that takes a
[Rust plugin](/plugins/).

## Callbacks

Pass any object with an `on_progress` method, a `poll` method, or both:

```python
import einheit

class Budget:
    def on_progress(self, progress: einheit.Progress) -> None:
        print(progress.phase, progress.iters, progress.objective)

    def poll(self, progress: einheit.Progress) -> str | None:
        return "budget" if progress.elapsed > 5.0 else None

sol = einheit.solve(lp, callbacks=Budget())
```

Both are called at every refactorization of a running simplex phase and at the end of each phase,
never per pivot. A `Progress` has `phase`, `event` (`"refactorization"` or `"phase_end"`), `iters`,
`objective`, `primal_infeasibility`, `dual_infeasibility` and `elapsed` (seconds).

A truthy `poll` result stops the solve. It ends as a time limit would: `status` is
`"iteration_limit"`, `stop_reason` is `"stopped"`, and `stopped_by` is the string `poll` returned,
or `"python"` for `True`.

An exception raised in a callback stops the solve and is raised from `solve`.

The solve releases the GIL and takes it back for each callback. Without `callbacks`, it never takes
the GIL during the solve.

## Plugins

A plugin is a Python object, usually a module, that implements the einheit hooks. It is found
through the `einheit` entry-point group. Install the extra that brings pluggy:

```sh
pip install "einheit[plugins]"
```

Implement any of the hooks, marked with `hookimpl`:

```python
# my_analytics/plugin.py
from einheit.plugins import hookimpl

@hookimpl
def einheit_on_solve_start(info):
    print("solving", info["rows"], "x", info["cols"])

@hookimpl
def einheit_on_progress(progress):
    print(progress.iters)

@hookimpl
def einheit_poll(progress):
    return progress.iters > 100_000

@hookimpl
def einheit_on_solve_end(solution):
    print(solution.status)
```

Declare the entry point in the plugin package's `pyproject.toml`:

```toml
[project.entry-points.einheit]
my-analytics = "my_analytics.plugin"
```

A solve runs only the plugins it names, in the order given:

```python
from einheit.plugins import solve

sol = solve(lp, plugins=["my-analytics"], time_limit=60.0)
```

`solve` takes the same keyword arguments as `einheit.solve`. An unknown plugin name raises
`ValueError` before the solve. When `einheit_poll` stops the solve, `stopped_by` is the plugin's
name.

| Hook | Called |
| --- | --- |
| `einheit_on_solve_start(info)` | once, before the solve; `info` has `backend`, `rows`, `cols`, `nonzeros` |
| `einheit_on_progress(progress)` | at each report |
| `einheit_poll(progress)` | at each report, after `einheit_on_progress`; return `True` to stop |
| `einheit_on_solve_end(solution)` | once, with the `Solution` |

To test a plugin without installing it, register it on a manager and pass that:

```python
from einheit import plugins

pm = plugins.manager(load_entry_points=False)
pm.register(my_plugin, name="mine")
sol = plugins.solve(lp, plugins=["mine"], plugin_manager=pm)
```

pluggy checks each hook's arguments against the hook specification when a plugin is registered.
