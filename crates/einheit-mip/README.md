# einheit-mip

Einheit's MILP solver: branch and bound over the LP relaxation solved by
[`einheit-lp`](https://crates.io/crates/einheit-lp), with presolve, domain propagation, root cuts,
primal heuristics and reliability branching. Several racers search the tree at once and share the
incumbent.

**MILP is a preview.** Its interfaces, settings and defaults may change between releases without a
deprecation period.

Most users run it through [`einheit`](https://crates.io/crates/einheit), which solves a model with
integer columns as a MILP. This crate also has its own binary:

```sh
cargo run -p einheit-mip -- model.mps --time-limit 60 --stats
```

Run it with no arguments for the full option list.

## Links

- Documentation: <https://docs.einheit.tech/milp/>
- Website: <https://einheit.tech>

## License

MIT. See [LICENSE](../../LICENSE).
