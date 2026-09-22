# einheit-plugin

The plugin registry for [Einheit](https://github.com/einheit-solver/einheit), a linear programming
solver written in Rust.

A plugin is a crate that registers named parts: an LP backend that replaces the whole solve, an
observer that watches a solve, a controller that can stop one, or a part of a kind another crate
defines. Registering a part makes it available; a caller selects it by name.

Most users reach this crate through the `einheit` crate as `einheit::plugin`. The guide is at
<https://docs.einheit.tech/plugins/>.

## License

MIT. See `LICENSE`.
