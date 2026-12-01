### Upgrading

- The primal ratio test's setting is now `lp.simplex.method.primal.ratio_test.use`. The former key `lp.simplex.method.primal.ratio_test` is refused, and the error names the new key.
- The plugin ABI is at version 0.6 (release 0.7.0 shipped 0.4). einheit refuses to load a plugin built for another ABI version, so rebuild every plugin against this SDK.

### Added

- Two plugin kinds for the built-in primal simplex: a **primal pricer** (`primal-pricer`), which chooses the entering variable, and a **ratio test** (`ratio-test`), which chooses the leaving row. Select them with `lp.simplex.method.primal.pricing.use` and `lp.simplex.method.primal.ratio_test.use`, with `Options::primal_pricer` and `Options::primal_ratio_rule` in Rust, or with `primal_pricer=` and `ratio_test=` in Python's `einheit.solve`. einheit keeps the solve correct whatever a plugin returns: a pick that may not enter is replaced by the largest reduced cost, and a leaving row whose step would push a basic variable past its bound is replaced by the Harris test's. See the [Primal pricer](https://docs.einheit.tech/plugins/kinds/primal-pricer/) and [Ratio test](https://docs.einheit.tech/plugins/kinds/ratio-test/) pages.
- The plugin SDK's Rust traits `PrimalPricer` and `RatioTest`, the C tables `EhPrimalPricerTable` and `EhRatioTestTable`, and the C++ classes `einheit::plugin::PrimalPricer` and `einheit::plugin::RatioTest`. 