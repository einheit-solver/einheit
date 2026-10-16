# einheit-plugin-abi

The C ABI of [Einheit](https://github.com/einheit-solver/einheit)'s plugins: the types a plugin
library and Einheit exchange, and the C header `include/einheit_plugin.h` generated from them.

A plugin written in Rust uses `einheit-plugin-sdk`, which wraps these types in safe traits. A plugin
written in C or C++ includes the header. The guide is at <https://docs.einheit.tech/plugins/>.

## License

MIT. See `LICENSE`.
