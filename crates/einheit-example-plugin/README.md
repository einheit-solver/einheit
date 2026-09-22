# einheit-example-plugin

An example [Einheit](https://github.com/einheit-solver/einheit) plugin. Copy it to start your own.

It registers, as the plugin `einheit-example-plugin`:

| Item | Kind | What it does |
| --- | --- | --- |
| `dantzig` | LP backend | The built-in simplex with Dantzig's rule for the dual pricer. |
| `dantzig-pricer` | seat | Dantzig's rule in the dual pricer seat of the built-in simplex. |
| `log` | observer | Prints one line to stderr per progress report. |
| `pivot-budget` | controller | Stops a solve after `max_pivots` pivots. |

and one setting, `max_pivots` (integer, default 10000).

Build `einheit` with it:

```console
$ einheit plugin add einheit-example-plugin --path path/to/einheit-example-plugin
$ einheit lp model.mps --set lp.backend=einheit-example-plugin.dantzig \
    --set controllers.enabled=einheit-example-plugin.pivot-budget \
    --set plugins.einheit-example-plugin.max_pivots=500
```

The guide is at <https://docs.einheit.tech/plugins/writing/>.

## License

MIT. See `LICENSE`.
