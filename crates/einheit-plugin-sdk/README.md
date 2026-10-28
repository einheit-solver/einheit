# einheit-plugin-sdk

Write plugins for [Einheit](https://github.com/einheit-solver/einheit) in Rust. A plugin is a shared
library that Einheit loads; this crate turns ordinary Rust types (an LP backend, an observer, a
controller) into the plugin C ABI, so a plugin author writes no `unsafe` code.

The guide is at <https://docs.einheit.tech/plugins/>.

## License

MIT. See `LICENSE`.
