//! The controller `pivot-budget`: stops a solve after a number of pivots set by its setting.

use einheit_plugin_sdk::{Config, Control, Controller, Progress};

/// Stops a solve once it has taken `max_pivots` pivots, checked at each progress report.
#[derive(Debug, Clone, Copy)]
pub struct PivotBudget {
    max_pivots: u64,
}

impl PivotBudget {
    /// The controller with `max_pivots` from its settings; a negative value counts as zero.
    #[must_use]
    pub fn new(config: &Config) -> Self {
        let max_pivots = config
            .int("max_pivots")
            .map_or(10_000, |n| u64::try_from(n).unwrap_or(0));
        Self { max_pivots }
    }
}

impl Controller for PivotBudget {
    fn poll(&self, progress: &Progress) -> Control {
        if progress.iterations >= self.max_pivots {
            Control::Stop
        } else {
            Control::Continue
        }
    }
}
