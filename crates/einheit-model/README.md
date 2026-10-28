# einheit-model

The optimization model [Einheit](https://crates.io/crates/einheit)'s solvers read, and the ways to
get one. A model is a linear objective over bounded columns and two-sided ranged rows in sparse
column-major form, with a declared integrality per column. An LP and a MILP are the same `Lp`: a
column's `VarType` is what makes it integer.

The crate holds no solver and has no dependencies. [`einheit-lp`](https://crates.io/crates/einheit-lp)
and [`einheit-mip`](https://crates.io/crates/einheit-mip) both read this model, and the
[`einheit`](https://crates.io/crates/einheit) crate re-exports the parsers and the builder at its
root as `einheit::mps`, `einheit::lp_format` and `einheit::LpBuilder`.

## Install

```sh
cargo add einheit-model
```

Requires Rust 1.96 or newer.

## Getting a model in

Three interchangeable paths, all producing the same `Lp`:

| | |
|---|---|
| `mps::parse_mps` | MPS files, the MIPLIB and Netlib format |
| `lp_format::parse_lp` | CPLEX / Gurobi LP format |
| `LpBuilder` | built in code, no file needed |

```rust
use einheit_model::mps;

let model = mps::parse_mps(&std::fs::read_to_string("model.mps")?)?;
println!("{} columns, {} integer", model.num_cols(),
         model.col_type.iter().filter(|t| t.is_integer()).count());
```

## Links

- Documentation: <https://docs.einheit.tech>
- Website: <https://einheit.tech>

## License

MIT. See [LICENSE](../../LICENSE).
