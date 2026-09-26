# einheit-form

Reads an einheit_form model file (`.efm`) and its data file (`.efd`) and flattens them into an
einheit LP/MILP, with no frontend runtime.

**This crate is not published, and is not part of the public repository.** The modeling layer and
its file format are early; the reader stays private with them.

## Development use

```sh
cargo run -p einheit-form -- solve flow.efm flow.efd
cargo run -p einheit-form -- flatten flow.efm flow.efd --mps flow.mps
```

## License

MIT — see [LICENSE](LICENSE).
