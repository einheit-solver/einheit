# einheit-form-sdk

Write einheit_form's algorithms in Rust: an oracle that solves a structure, a separator that cuts a
point off a structure's projection, or a pricer that generates a formulation's columns is an item
of a plugin, built with `einheit-plugin-sdk`'s `Plugin` and exported like any other. This crate
adds the three kinds and turns their traits into the function tables of `einheit-form-abi`, so a
plugin author writes no `unsafe` code.

## License

MIT. See `LICENSE`.
