# einheit-mip-sdk

Write MILP plugins for [Einheit](https://github.com/einheit-solver/einheit) in Rust: branching
rules, primal heuristics, cut separators and lazy-constraint checks. Implement the kind's trait,
add the item to an `einheit_plugin_sdk::Plugin` through `MipItems`, and export the plugin with
`einheit_plugin_sdk::export_plugin!`. A plugin author writes no `unsafe` code.

**MILP is a preview.** These kinds may change between releases.

The guide is at <https://docs.einheit.tech/plugins/mip/>.

## License

MIT. See `LICENSE`.
