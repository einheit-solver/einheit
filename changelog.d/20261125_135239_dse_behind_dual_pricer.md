### Upgrading

- `DualPricerRequests` has a second field, `loop_rule`; a struct literal that names only `tau` needs `..DualPricerRequests::default()`.

### Added

- `DualPricerRequests::loop_rule` and `LoopRule`: a dual pricer can ask the dual simplex to run its own steepest-edge, Devex or Dantzig rule for it, with the loop's candidate lists, weight validation and recomputes. The built-in pricers declare their rules this way; a pricer that declares none makes every choice through `choose_leaving`, as before.
