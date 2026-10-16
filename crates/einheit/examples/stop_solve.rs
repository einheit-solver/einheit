//! A controller that stops a solve when another part of the program asks it to: a cancel flag.
//!
//! The docs site's guide "Stop a solve on your own condition" renders this file and the output it
//! prints.
//!
//! ```text
//! cargo run -p einheit --example stop_solve
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use einheit::lp::simplex::{Callbacks, Control, Controller, Progress, SearchEvent};
use einheit::{Options, Status};

/// Stops a solve once its flag is set. Any thread that holds a clone of the flag can set it, such
/// as a user interface's cancel button or a request handler whose client went away.
struct Cancel(Arc<AtomicBool>);

impl Cancel {
    fn control(&self) -> Control {
        if self.0.load(Ordering::Relaxed) {
            Control::Stop
        } else {
            Control::Continue
        }
    }
}

impl Controller for Cancel {
    // The name a stopped solve reports.
    fn name(&self) -> &str {
        "cancel"
    }

    // An LP solve asks at each refactorization from scratch and at the end of each phase.
    fn poll(&self, _: &Progress) -> Control {
        self.control()
    }

    // A MILP search asks at each periodic report, at most every 0.1 seconds.
    fn poll_search(&self, _: &SearchEvent) -> Control {
        self.control()
    }
}

fn main() {
    let lp = einheit::parse_lp(include_str!("knapsack.lp")).expect("the model is well formed");

    let cancel = Arc::new(AtomicBool::new(false));
    let callbacks = Callbacks::new().control(Cancel(Arc::clone(&cancel)));
    let mut opts = Options::default();
    opts.lp.callbacks = callbacks.clone();
    opts.mip.callbacks = callbacks;
    // The knapsack's LP relaxation, which the simplex solves.
    opts.relax = true;

    let sol = einheit::solve_with(&lp, &opts);
    assert_eq!(sol.status(), Status::Optimal);
    println!("flag clear: status={}", sol.status().as_str());

    // Here the flag is set before the solve starts, so the solve stops at its first report. In a
    // program, another thread sets it while the solve runs.
    cancel.store(true, Ordering::Relaxed);
    let sol = einheit::solve_with(&lp, &opts);
    let stopped_by = sol.lp().and_then(|s| s.stopped_by.as_deref());
    assert_eq!(stopped_by, Some("cancel"));
    println!(
        "flag set:   status={} stopped_by={}",
        sol.status().as_str(),
        stopped_by.unwrap_or("-")
    );
}
