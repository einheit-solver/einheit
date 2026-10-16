# einheit-mip-abi

The MILP item kinds on Einheit's plugin C ABI: branching rules, primal heuristics, cut separators
and lazy-constraint checks. It ships the C header `include/einheit_mip_plugin.h`, generated from
these types, which includes the core header `einheit_plugin.h` from
[`einheit-plugin-abi`](https://crates.io/crates/einheit-plugin-abi).

A plugin written in Rust uses [`einheit-mip-sdk`](https://crates.io/crates/einheit-mip-sdk)
instead.

**MILP is a preview.** These kinds may change between releases.

The guide is at <https://docs.einheit.tech/plugins/mip/>.

## License

MIT. See `LICENSE`.
