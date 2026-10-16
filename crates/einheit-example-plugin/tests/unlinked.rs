//! **A plugin crate the code never names is not linked** — this test depends on the example
//! plugin's crate, as every test of the package does, but never names it, so Rust leaves it out of
//! the binary and `Registry::builtin()` holds einheit's own parts only. `linked.rs` names it.

use einheit::plugin::Registry;

#[test]
fn builtin_holds_no_plugin_whose_crate_is_never_named() {
    assert_eq!(Registry::builtin().added_plugins().count(), 0);
    assert!(einheit_plugin_sdk::linked().is_empty());
}
