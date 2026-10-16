# einheit-form

The einheit_form modeling layer: a model written once, with no instance data, as a DAG over a
closed set of node kinds; its canonical, fingerprinted model file (`.efm`) and data file (`.efd`);
bind, which reads the model against data and reports every gap; selection among a structure's
formulations; and the flat model a bound model expands to, integrality and indicators included.

**einheit_form is a preview.** Its interfaces, its file format and its structure library may change
between releases without a deprecation period. A model file written for another format version is
refused, never misread.

This crate holds no solver. Most users reach it through
[`einheit`](https://crates.io/crates/einheit) as `einheit::form`, which binds a model for a solver
and solves it with `einheit::solve`, or from the command line:

```sh
einheit form solve flow.efm flow.efd
einheit form flatten flow.efm flow.efd --mps flow.mps
```

Algorithms for structures (oracles, separators, pricers) are plugins: see
[`einheit-form-sdk`](https://crates.io/crates/einheit-form-sdk).

## Links

- Documentation: <https://docs.einheit.tech>
- Website: <https://einheit.tech>

## License

MIT. See [LICENSE](LICENSE).
