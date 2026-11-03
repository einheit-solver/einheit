//! The plugin `tsp`: its lazy-constraint check `subtours`, DFJ subtour elimination.

mod subtours;

use einheit_plugin_sdk::mip::MipItems;
use einheit_plugin_sdk::Plugin;

fn plugin() -> Plugin {
    Plugin::new("tsp", "0.1.0").mip_lazy("subtours", |_| Ok(subtours::Subtours))
}

einheit_plugin_sdk::export_plugin!(plugin);
