# einheit-mip

Einheit's MILP engine: branch and bound over the LP relaxation, with cuts, primal heuristics, and
diving.

**This crate is not published, and is not part of a release.** The MILP layer is early. It lives
here as a development component and a development binary; the shipped solver today is the LP
engine, in [`einheit`](https://crates.io/crates/einheit) and
[`einheit-lp`](https://crates.io/crates/einheit-lp).

It also owns its own command line rather than living inside the `einheit` umbrella, and that is
deliberate: a published crate cannot depend on an unpublished one — not even optionally, since an
optional dependency still appears in the published manifest. Keeping the two unwired is what lets
the LP side ship on its own schedule.

## Development use

```sh
cargo run -p einheit-mip -- model.mps --time-limit 60 --stats
```

Run it with no arguments for the full option list.

## Links

- Documentation: <https://docs.einheit.tech> — installation, guides, the option reference, and the
  API reference
- Website: <https://einheit.tech>

## License

MIT. See [LICENSE](../../LICENSE).
