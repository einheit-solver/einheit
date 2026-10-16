//! The observer `log`: one line on standard error per report, from an LP solve and from a MIP
//! search.

use einheit_plugin_sdk::{Observer, Progress, SearchEvent};

/// Prints one line to standard error per progress report of an LP solve, and one per better
/// solution a MIP search finds.
#[derive(Debug, Clone, Copy)]
pub struct Log;

impl Observer for Log {
    fn on_progress(&self, p: &Progress) {
        eprintln!(
            "[example] {:>8} pivots  {}  {:?}",
            p.iterations,
            p.phase.label(),
            p.event
        );
    }

    fn on_incumbent(&self, e: &SearchEvent) {
        if let Some(objective) = e.incumbent {
            eprintln!("[example] incumbent {objective} after {} nodes", e.nodes);
        }
    }
}
