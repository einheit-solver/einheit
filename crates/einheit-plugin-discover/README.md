# einheit-plugin-discover

Where [Einheit](https://github.com/einheit-solver/einheit) finds installed plugins without a path:
the user plugin folder, the `plugin.toml` manifest of each installed plugin, and a project's plugin
list in `einheit.toml` or the `[tool.einheit]` table of `pyproject.toml`.

It loads no library. `einheit-plugin`'s registry loads what this crate finds, and `cargo-einheit`
writes what it reads. Most users reach it through the `einheit` crate as
`einheit::plugin::discover`. The guide is at <https://docs.einheit.tech/plugins/loading/>.

## License

MIT. See `LICENSE`.
