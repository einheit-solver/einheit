# cargo-einheit

Installs plugins for [Einheit](https://github.com/einheit-solver/einheit), a linear and
mixed-integer programming solver written in Rust.

```sh
cargo install cargo-einheit
cargo einheit install my-plugin            # a plugin crate on crates.io
cargo einheit install --path ./my-plugin   # a local plugin crate
cargo einheit install --file libplugin.so  # a library built elsewhere, such as a C plugin
cargo einheit list
cargo einheit update
cargo einheit remove my-plugin
cargo einheit sync                         # install what einheit.toml or pyproject.toml requires
```

`install` builds the crate's `cdylib` and copies it into the user plugin folder, where the `einheit`
command, the Python package and `einheit::plugin::Registry::discover` find it by name with no path.
The guide is at <https://docs.einheit.tech/plugins/loading/>.

## License

MIT. See `LICENSE`.
