//! Pluggable solver output — the Reporter seam (ADR 0002 (Pluggable strategies)).
//!
//! Three shipped modes, one interface, chosen once at entry and **monomorphized** into the
//! search (static dispatch, like the [`Brancher`](crate::brancher::Brancher) seam):
//!
//! * [`Silent`] — the default and the bench mode. Its [`Reporter::ACTIVE`] is `false`, so every
//!   hook site in the driver (`if R::ACTIVE { … }`) is **statically dead code** — zero cycles on
//!   the hot path, not "a cheap branch" (the instrumentation-compiles-out discipline; the
//!   default `solve` path is this mode).
//! * [`Familiar`] — a HiGHS-flavored progress log: banner, column header, a throttled table row
//!   per progress tick, a `*` row per new incumbent, a summary block at the end.
//! * [`Fancy`] — a live ANSI HUD redrawn in place: the racers, nodes per second, the
//!   incumbent/dual-bound race, a gap bar. For understanding, not production; it assumes an ANSI
//!   terminal.
//!
//! All human output goes to **stderr** — stdout stays reserved for the pinned machine contract
//! (`status=`/`objective=`/`stats.*`; see `main.rs`), so every mode remains gate-parseable.
//!
//! The driver rate-limits *before* building an event: [`Reporter::progress_due`] is a cheap time
//! compare, and only when it says yes does the (non-free) [`SearchEvent`] snapshot get assembled.
//! The caller that owns the reporter invokes [`Reporter::on_done`] after the solve returns.

use crate::Solution;

/// One snapshot of the search, in model sense. Defined beside the [`Observer`](einheit_lp::Observer)
/// callbacks in einheit-lp, so a reporter and an observer are handed the same value.
pub use einheit_lp::SearchEvent;

/// The output seam. Implementations are monomorphized into the search; see the module docs for
/// the zero-cost contract ([`Silent`]) and the hook order (racers → root → incumbents/progress →
/// done).
pub trait Reporter {
    /// Statically gates every driver hook site. `false` (the [`Silent`] default) compiles all
    /// reporting — including event assembly — out of the search entirely.
    const ACTIVE: bool;

    /// The search is about to start with `racers` racers searching the tree: the count asked for,
    /// less one when the heuristics queue takes a racer's thread, or 1 when the branching rule
    /// cannot be copied. A restarted search reports again.
    fn on_racers(&mut self, _racers: usize) {}
    /// The root LP is solved and the tree walk is about to start.
    fn on_root(&mut self, _e: &SearchEvent) {}
    /// A new (strictly better, verified) incumbent was installed.
    fn on_incumbent(&mut self, _e: &SearchEvent) {}
    /// A throttled progress tick (see [`Reporter::progress_due`]).
    fn on_progress(&mut self, _e: &SearchEvent) {}
    /// The solve concluded — invoked by the reporter's OWNER (the CLI), not the driver.
    fn on_done(&mut self, _sol: &Solution) {}
    /// Cheap per-node rate limit, checked BEFORE an event snapshot is built. Implementations
    /// should keep this to a time compare; returning `true` arms one [`Reporter::on_progress`].
    fn progress_due(&mut self, _elapsed: f64) -> bool {
        false
    }
}

/// No output, no cycles — the default and the bench mode (`ACTIVE = false` makes every hook site
/// statically dead).
pub struct Silent;

impl Reporter for Silent {
    const ACTIVE: bool = false;
}

// ---------------------------------------------------------------------------------------------
// Familiar — the HiGHS-flavored progress log.
// ---------------------------------------------------------------------------------------------

/// HiGHS-flavored progress log on stderr: banner + header once, a throttled row per tick, a `*`
/// row per incumbent, a summary block on done.
pub struct Familiar {
    name: String,
    rows: usize,
    cols: usize,
    ints: usize,
    last: f64,
}

/// Seconds between Familiar progress rows.
const FAMILIAR_PERIOD: f64 = 0.5;

impl Familiar {
    #[must_use]
    pub fn new(lp: &einheit_lp::Lp, name: &str) -> Self {
        Familiar {
            name: name.to_string(),
            rows: lp.num_rows(),
            cols: lp.num_cols(),
            ints: lp.num_integer_vars(),
            last: 0.0,
        }
    }

    fn row(&self, mark: char, e: &SearchEvent) {
        eprintln!(
            "{mark}{:>11} {:>9} {:>16} {:>16} {:>8} {:>10} {:>8.1}s",
            e.nodes,
            e.frontier,
            fmt_opt(e.incumbent),
            fmt_opt(e.dual_bound),
            e.gap
                .map_or_else(|| "-".to_string(), |g| format!("{:.2}%", g * 100.0)),
            format!("{:.0}", e.nps()),
            e.elapsed,
        );
    }
}

/// `-` for absent values, plain decimal otherwise (the log is for eyes, not parsers).
fn fmt_opt(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_string(), |v| format!("{v:.6}"))
}

impl Reporter for Familiar {
    const ACTIVE: bool = true;

    fn on_root(&mut self, e: &SearchEvent) {
        eprintln!(
            "einheit-mip: {} — {} rows, {} cols ({} integer)",
            self.name, self.rows, self.cols, self.ints
        );
        eprintln!(
            " {:>11} {:>9} {:>16} {:>16} {:>8} {:>10} {:>9}",
            "nodes", "frontier", "incumbent", "dual bound", "gap", "nps", "time"
        );
        self.row(' ', e);
    }

    fn on_incumbent(&mut self, e: &SearchEvent) {
        self.row('*', e);
    }

    fn on_progress(&mut self, e: &SearchEvent) {
        self.row(' ', e);
    }

    fn on_done(&mut self, sol: &Solution) {
        eprintln!(
            "einheit-mip: {} — objective {}, bound {}, gap {:.4}%, {} nodes ({:.0} nps), \
             {} LP iters, {:.1}s",
            sol.status.as_str(),
            sol.objective,
            sol.dual_bound,
            sol.gap * 100.0,
            sol.nodes,
            sol.nodes as f64 / sol.wall_secs.max(1e-9),
            sol.lp_iters,
            sol.wall_secs,
        );
    }

    fn progress_due(&mut self, elapsed: f64) -> bool {
        if elapsed - self.last >= FAMILIAR_PERIOD {
            self.last = elapsed;
            return true;
        }
        false
    }
}

// ---------------------------------------------------------------------------------------------
// Fancy — the live ANSI HUD.
// ---------------------------------------------------------------------------------------------

/// Live in-place HUD on stderr (ANSI terminal assumed): the racers and nodes per second, the
/// incumbent↔bound race, a gap bar. Redrawn at ~10 Hz; a probe of the racing identity, not a
/// production log.
pub struct Fancy {
    last: f64,
    drawn: bool,
    incumbents: u64,
    /// The racers searching, once [`Reporter::on_racers`] said; an observer is never told.
    racers: Option<usize>,
}

/// Seconds between Fancy frames (~10 Hz — enough to feel live, cheap enough to never matter
/// against a node LP).
const FANCY_PERIOD: f64 = 0.1;
/// Width of the gap bar in cells.
const BAR: usize = 30;

impl Fancy {
    #[must_use]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Fancy {
            last: 0.0,
            drawn: false,
            incumbents: 0,
            racers: None,
        }
    }

    /// The frame's first line: the racers when known, the time and the node rate.
    fn header(&self, e: &SearchEvent) -> String {
        let racers = match self.racers {
            Some(1) => " ⚡ 1 racer".to_owned(),
            Some(n) => format!(" ⚡ {n} racers"),
            None => String::new(),
        };
        format!(
            "\x1b[K\x1b[1meinheit-mip\x1b[0m{racers}   t={:>7.1}s   \x1b[1m{:>9.0}\x1b[0m nodes per second",
            e.elapsed,
            e.nps()
        )
    }

    fn frame(&mut self, e: &SearchEvent) {
        // Redraw in place: move back up over the previous 4-line frame.
        if self.drawn {
            eprint!("\x1b[4A");
        }
        self.drawn = true;
        let bar = e.gap.map_or_else(
            || "\x1b[2m░\x1b[0m".repeat(BAR),
            |g| {
                let closed = ((1.0 - g.min(1.0)) * BAR as f64) as usize;
                format!(
                    "\x1b[32m{}\x1b[2m{}\x1b[0m",
                    "█".repeat(closed),
                    "░".repeat(BAR - closed)
                )
            },
        );
        eprintln!("{}", self.header(e));
        eprintln!(
            "\x1b[K  nodes {:>12}   frontier {:>9}   lp iters {:>12}",
            e.nodes, e.frontier, e.lp_iters
        );
        eprintln!(
            "\x1b[K  incumbent \x1b[32m{:>16}\x1b[0m ({} found)   dual bound \x1b[36m{:>16}\x1b[0m",
            fmt_opt(e.incumbent),
            self.incumbents,
            fmt_opt(e.dual_bound),
        );
        eprintln!(
            "\x1b[K  [{bar}] gap {}",
            e.gap
                .map_or_else(|| "∞".to_string(), |g| format!("{:.2}%", g * 100.0)),
        );
    }
}

impl Reporter for Fancy {
    const ACTIVE: bool = true;

    fn on_racers(&mut self, racers: usize) {
        self.racers = Some(racers);
    }

    fn on_root(&mut self, e: &SearchEvent) {
        self.frame(e);
    }

    fn on_incumbent(&mut self, e: &SearchEvent) {
        self.incumbents += 1;
        self.frame(e);
    }

    fn on_progress(&mut self, e: &SearchEvent) {
        self.frame(e);
    }

    fn on_done(&mut self, sol: &Solution) {
        // Leave the last frame standing; close with one plain summary line below it.
        eprintln!(
            "\x1b[K\x1b[1m{}\x1b[0m — objective {}, bound {}, gap {:.4}%, {} nodes in {:.1}s",
            sol.status.as_str(),
            sol.objective,
            sol.dual_bound,
            sol.gap * 100.0,
            sol.nodes,
            sol.wall_secs,
        );
    }

    fn progress_due(&mut self, elapsed: f64) -> bool {
        if elapsed - self.last >= FANCY_PERIOD {
            self.last = elapsed;
            return true;
        }
        false
    }
}

/// A [`Reporter`] as a runtime [`Observer`](einheit_lp::Observer): the root, incumbent and periodic
/// events reach the reporter under a lock, on the search's event thread. The reporter's own rate
/// limit ([`Reporter::progress_due`]) still applies to the periodic events.
///
/// Use it to put [`Familiar`] or [`Fancy`] in [`Options::callbacks`](crate::Options::callbacks)
/// beside other observers. [`Reporter::on_done`] is not an observer event: call it on
/// [`into_inner`](Self::into_inner)'s reporter after the solve.
pub struct ReporterObserver<R>(std::sync::Mutex<R>);

impl<R> ReporterObserver<R> {
    /// Wrap `reporter`.
    pub fn new(reporter: R) -> Self {
        Self(std::sync::Mutex::new(reporter))
    }

    /// The reporter back, for [`Reporter::on_done`].
    pub fn into_inner(self) -> R {
        self.0
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn with(&self, f: impl FnOnce(&mut R)) {
        let mut guard = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard);
    }
}

impl<R: Reporter + Send> einheit_lp::Observer for ReporterObserver<R> {
    fn on_root(&self, e: &SearchEvent) {
        self.with(|r| r.on_root(e));
    }

    fn on_incumbent(&self, e: &SearchEvent) {
        self.with(|r| r.on_incumbent(e));
    }

    fn on_nodes(&self, e: &SearchEvent) {
        self.with(|r| {
            if r.progress_due(e.elapsed) {
                r.on_progress(e);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event() -> SearchEvent {
        SearchEvent {
            nodes: 2_000,
            frontier: 10,
            incumbent: None,
            dual_bound: None,
            gap: None,
            lp_iters: 0,
            elapsed: 2.0,
        }
    }

    #[test]
    fn the_hud_names_the_racers_it_was_told_and_nodes_per_second() {
        let mut hud = Fancy::new();
        hud.on_racers(8);
        let line = hud.header(&event());
        assert!(line.contains("⚡ 8 racers"), "{line}");
        assert!(line.contains("1000\x1b[0m nodes per second"), "{line}");
        assert!(!line.contains("frame rate"), "{line}");
        hud.on_racers(1);
        assert!(hud.header(&event()).contains("⚡ 1 racer "));
    }

    #[test]
    fn an_untold_hud_names_no_racer_count() {
        let line = Fancy::new().header(&event());
        assert!(!line.contains("racer"), "{line}");
    }
}
