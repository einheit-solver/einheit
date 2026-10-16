# einheit-example-plugin

An example [Einheit](https://github.com/einheit-solver/einheit) plugin. Copy it to start your own.

It is a plugin library, written with `einheit-plugin-sdk` and `einheit-mip-sdk`, that provides,
as the plugin `einheit-example-plugin`, one module per item:

| Item | Kind | Module | What it does |
| --- | --- | --- | --- |
| `dantzig` | LP backend | `backend.rs` | The built-in simplex with Dantzig's rule for the dual pricer. |
| `steepest-edge` | dual pricer | `pricer.rs` | Dual steepest-edge pricing inside the built-in dual simplex, asking for `τ`. |
| `log` | observer | `observer.rs` | Prints one line to stderr per progress report and per better MILP point. |
| `pivot-budget` | controller | `controller.rs` | Stops a solve after `max_pivots` pivots. |
| `max-cost` | MILP brancher | `brancher.rs` | Branches on the fractional column with the largest objective coefficient. |
| `round-down` | MILP primal heuristic | `heuristic.rs` | Rounds the LP point's integer columns down and offers the point. |
| `cover` | MILP cut separator | `separator.rs` | Adds cover inequalities for knapsack rows. |

The controller has one setting, `max_pivots` (integer, default 10000), and the brancher one,
`log` (boolean, default false), which prints each branching decision. The MILP kinds are a
preview and may change between releases.

Build the library and load it from a plugin path:

```console
$ cargo build --release
$ EINHEIT_PLUGIN_PATH=target/release einheit lp model.mps \
    --set lp.use=einheit-example-plugin.dantzig \
    --set controllers.use=einheit-example-plugin.pivot-budget \
    --set controllers.einheit-example-plugin.pivot-budget.max_pivots=500
```

Select the dual pricer instead of the built-in one:

```console
$ EINHEIT_PLUGIN_PATH=target/release einheit lp model.mps \
    --set lp.simplex.method.dual.pricing.use=einheit-example-plugin.steepest-edge
```

Select the brancher in a MILP solve:

```console
$ EINHEIT_PLUGIN_PATH=target/release einheit mip model.mps \
    --set mip.branching.use=einheit-example-plugin.max-cost
```

The guide is at <https://docs.einheit.tech/plugins/writing/>, and each item's kind has a page with
this example and a run under <https://docs.einheit.tech/plugins/examples/>.

## License

MIT. See `LICENSE`.
