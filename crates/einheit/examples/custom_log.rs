//! A custom log: an observer that writes one line of its own format for each report of an LP
//! solve and of a MILP search, on the knapsack in `knapsack.lp`.
//!
//! The docs site's guide "Produce custom logs" renders this file and the output it prints.
//!
//! ```text
//! cargo run -p einheit --example custom_log
//! ```

use std::io::{self, Write};
use std::sync::Mutex;

use einheit::lp::simplex::{Callbacks, Observer, Progress, SearchEvent};
use einheit::{Options, Status};

/// Writes one line per report to `W`: standard output here, and a `File` the same way.
struct Log<W>(Mutex<W>);

impl<W: Write> Log<W> {
    fn line(&self, text: &str) {
        // einheit may call an observer from several threads at once, so the writer sits behind a
        // lock. An observer returns nothing, so a failed write is dropped rather than reported.
        let mut out = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _ = writeln!(out, "{text}");
    }
}

impl<W: Write + Send + 'static> Observer for Log<W> {
    // An LP solve: a report at each refactorization from scratch and at the end of each phase.
    fn on_progress(&self, p: &Progress) {
        self.line(&format!(
            "lp   {:<16} {:<15} iters={}",
            format!("{:?}", p.event),
            p.phase,
            p.iters
        ));
    }

    // A MILP search: its root, each better point, and its end.
    fn on_root(&self, e: &SearchEvent) {
        self.line(&format!("mip  root             lp_iters={}", e.lp_iters));
    }

    fn on_incumbent(&self, e: &SearchEvent) {
        self.line(&format!(
            "mip  incumbent        objective={} nodes={}",
            show(e.incumbent),
            e.nodes
        ));
    }

    fn on_search_end(&self, e: &SearchEvent) {
        self.line(&format!(
            "mip  end              objective={} bound={} nodes={}",
            show(e.incumbent),
            show(e.dual_bound),
            e.nodes
        ));
    }
}

/// A value the report may not have yet, such as the objective before the first point.
fn show(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_owned(), |v| v.to_string())
}

fn main() {
    let lp = einheit::parse_lp(include_str!("knapsack.lp")).expect("the model is well formed");

    let mut opts = Options::default();
    let callbacks = Callbacks::new().observe(Log(Mutex::new(io::stdout())));
    // The LP relaxation reads the simplex's callbacks, the MILP search its own.
    opts.lp.callbacks = callbacks.clone();
    opts.mip.callbacks = callbacks;
    // One racer, so the search takes one path and the log is the same on every run.
    opts.mip.workers = Some(1);

    // The knapsack's continuous relaxation, solved by the simplex.
    opts.relax = true;
    let relaxation = einheit::solve_with(&lp, &opts);
    assert_eq!(relaxation.status(), Status::Optimal);

    // The knapsack itself, solved by the MILP search.
    opts.relax = false;
    let sol = einheit::solve_with(&lp, &opts);
    assert_eq!(sol.status(), Status::Optimal);
    assert!((sol.objective() - 29.0).abs() < 1e-6);
}
