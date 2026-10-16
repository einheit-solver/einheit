//! **A linked plugin crate registers itself** — this test names the example plugin's crate, so the
//! crate is linked, and `Registry::builtin()` holds its plugin with no call to add it. Adding it
//! again is accepted and changes nothing. `unlinked.rs` is the same test without the line that
//! names the crate.

use einheit::plugin::{Kind, Registry};

// The one line a program writes to link a plugin crate it does not otherwise name.
use einheit_example_plugin as _;

einheit_plugin_sdk::plugin_entry!(fn entry = einheit_example_plugin::plugin);

#[test]
fn builtin_holds_the_linked_plugin() {
    let registry = Registry::builtin();
    assert!(
        registry
            .names(Kind::Backend)
            .contains(&"einheit-example-plugin.dantzig".to_owned()),
        "{:?}",
        registry.names(Kind::Backend)
    );
    assert!(
        registry
            .added_plugins()
            .any(|p| p.name == "einheit-example-plugin")
    );
}

#[test]
fn adding_a_linked_plugin_again_changes_nothing() {
    let mut registry = Registry::builtin();
    let before = registry.added_plugins().count();
    let info = registry.add(entry()).unwrap();
    assert_eq!(info.name, "einheit-example-plugin");
    assert_eq!(registry.added_plugins().count(), before);
}

#[test]
fn the_sdk_lists_the_linked_plugin() {
    assert_eq!(einheit_plugin_sdk::linked().len(), 1);
}
