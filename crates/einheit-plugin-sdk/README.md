# einheit-plugin-sdk

Write plugins for [Einheit](https://github.com/einheit-solver/einheit). A plugin is a shared library
that Einheit loads through a C ABI. This crate holds that ABI and the Rust SDK over it, so a plugin
author writes no `unsafe` code:

| module | what it holds |
|---|---|
| the crate root | the Rust SDK: `Plugin`, the LP kinds' traits (an LP backend, a dual pricer, an observer, a controller) and `export_plugin!` |
| `abi` | the C ABI: the types a plugin library and Einheit exchange, and the constants of `include/einheit_plugin.h` |
| `mip` | the MILP kinds — branching rules, primal heuristics, cut separators and lazy-constraint checks — added to a `Plugin` through `MipItems`; `mip::abi` is their C ABI (`include/einheit_mip_plugin.h`). **MILP is a preview**: these kinds may change between releases. |
| `form` | einheit_form's algorithms — oracles, separators and pricers — and the CBOR codec they exchange; `form::abi` is their C ABI (`include/einheit_form_plugin.h`) |
| `discover` (feature `discover`) | where Einheit finds installed plugins without a path: the user plugin folder, each plugin's `plugin.toml`, and a project's plugin list. Einheit and `cargo-einheit` enable it; a plugin does not need it. |

A plugin written in C or C++ includes the headers under `include/`; `CMakeLists.txt` packages them
for CMake as `einheit::plugin_c`, `einheit::plugin_cxx` and `einheit::mip_plugin_c`.

The guide is at <https://docs.einheit.tech/plugins/>.

## License

MIT. See `LICENSE`.
