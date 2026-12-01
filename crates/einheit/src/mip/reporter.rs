//! Pluggable solver output — the Reporter seam (ADR 0002 (Pluggable strategies)).
//!
//! Three shipped modes, one interface, chosen once at entry and **monomorphized** into the
//! search (static dispatch, like the [`Brancher`](crate::mip::brancher::Brancher) seam):
//!
//! * [`Silent`] — the default and the bench mode. Its [`Reporter::ACTIVE`] is `false`, so every
//!   hook site in the driver (`if R::ACTIVE { … }`) is **statically dead code** — zero cycles on
//!   the hot path, not "a cheap branch" (the instrumentation-compiles-out discipline; the
//!   default `solve` path is this mode).
//! * [`Familiar`] — a HiGHS-flavored progress log: banner, column header, a throttled table row
//!   per progress tick, a `*` row per new incumbent, a summary block at the end.
//! * `Fancy` (the `tui` feature) — a full-screen terminal display, as `htop` draws one: the
//!   racers and what the threads do, nodes per second, the incumbent and the dual bound, the gap,
//!   two plots of the incumbent and the dual bound (the whole solve and a zoom on its last
//!   quarter), and a log of the search's phases and messages. The CLI's default,
//!   `--output auto`, runs it when stderr is a terminal.
//!
//! All human output goes to **stderr** — stdout stays reserved for the pinned machine contract
//! (`status=`/`objective=`/`stats.*`; see `main.rs`), so every mode remains gate-parseable.
//!
//! The driver rate-limits *before* building an event: [`Reporter::progress_due`] is a cheap time
//! compare, and only when it says yes does the (non-free) [`SearchEvent`] snapshot get assembled.
//! The caller that owns the reporter invokes [`Reporter::on_done`] after the solve returns.

use crate::mip::Solution;

/// One snapshot of the search, in model sense. Defined beside the [`Observer`](crate::lp::Observer)
/// callbacks in einheit-lp, so a reporter and an observer are handed the same value.
pub use crate::lp::SearchEvent;

/// What the search's threads do at one progress tick: search the tree, run heuristics, or wait
/// for work. A thread moves between the three during the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Workers {
    /// Threads searching the tree.
    pub tree: usize,
    /// Threads running heuristics: the heuristics queue's own worker, or racers working the
    /// queue.
    pub heuristics: usize,
    /// Threads waiting for work.
    pub idle: usize,
}

/// The heuristics queue at one progress tick ([`Reporter::on_queue`]): the node points racers
/// post for the heuristics, waiting to be run. A snapshot read without a lock, so its counts
/// may be a moment apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct HeuristicsQueue {
    /// Whether the search runs a heuristics queue (`mip.heuristics.queue`).
    pub on: bool,
    /// Points waiting.
    pub queued: usize,
    /// The most points it holds; a full queue drops its least valuable.
    pub capacity: usize,
    /// Node points the heuristics have run so far.
    pub jobs_run: u64,
    /// Of those, the ones that installed an incumbent.
    pub jobs_paid: u64,
}

/// Where the search is: the steps of a root, the tree, a restart. The lead reports each as it
/// starts or ends ([`Reporter::on_phase`]), so the log says when the search is in the root and
/// when the tree has started.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Phase {
    /// A root starts: the first, or a restarted search's.
    Root {
        /// Whether a restart started it.
        restarted: bool,
    },
    /// The root LP is solved at `bound` (model sense).
    RootLp { bound: f64, secs: f64 },
    /// The root's cut loop ended at `bound` after `rounds` rounds.
    RootCuts { bound: f64, rounds: u32 },
    /// The tree started with `racers` racers; `early` when it started while the closed-root loop
    /// still runs.
    Tree { racers: usize, early: bool },
    /// The closed-root loop starts: clique and zero-half cuts beside the shipped families.
    ClosedLoopStarts,
    /// The closed-root loop ended at `bound`; with the tree already started, `Some` of its rows
    /// joined the running tree.
    ClosedLoop { bound: f64, rows: Option<u64> },
    /// The search restarts on a model with `fixed` more integer columns fixed.
    Restart { fixed: usize },
}

impl Phase {
    /// Whether the search is in a root at this phase, rather than in the tree.
    #[must_use]
    pub fn in_root(&self) -> bool {
        matches!(
            self,
            Phase::Root { .. }
                | Phase::RootLp { .. }
                | Phase::RootCuts { .. }
                | Phase::ClosedLoopStarts
                | Phase::Restart { .. }
        )
    }

    /// One plain line for the log.
    #[must_use]
    pub fn describe(&self) -> String {
        match *self {
            Phase::Root { restarted: false } => "root: solving the root LP".to_owned(),
            Phase::Root { restarted: true } => {
                "root: the restarted search solves its root LP".to_owned()
            }
            Phase::RootLp { bound, secs } => {
                format!("root: LP bound {} in {secs:.2}s, cutting", short(bound))
            }
            Phase::RootCuts { bound, rounds } => format!(
                "root: cut loop ended at {} after {rounds} round{}",
                short(bound),
                if rounds == 1 { "" } else { "s" }
            ),
            Phase::Tree {
                racers,
                early: false,
            } => format!("tree: {racers} racers search"),
            Phase::Tree {
                racers,
                early: true,
            } => format!("tree: {racers} racers search while the root's closed loop runs"),
            Phase::ClosedLoopStarts => {
                "root: closed-root loop, with clique and zero-half cuts".to_owned()
            }
            Phase::ClosedLoop { bound, rows: None } => {
                format!("root: closed loop ended at {}", short(bound))
            }
            Phase::ClosedLoop {
                bound,
                rows: Some(0),
            } => format!(
                "root: closed loop ended at {}; the tree keeps its relaxation",
                short(bound)
            ),
            Phase::ClosedLoop {
                bound,
                rows: Some(rows),
            } => format!(
                "root: closed loop ended at {}; {rows} rows joined the tree",
                short(bound)
            ),
            Phase::Restart { fixed: 0 } => {
                "restart: the root starts again on the probed model".to_owned()
            }
            Phase::Restart { fixed } => {
                format!("restart: {fixed} columns fixed, the root starts again")
            }
        }
    }
}

/// A bound for a phase line: short, with its sign.
fn short(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    } else {
        format!("{v}")
    }
}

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
    /// The root LP is solved and the tree walk is about to start. A search proved while its
    /// root LP still ran (a heuristic's point proved optimal) reports its root too, with the
    /// proven bound; a search halted at its root by a limit or a stop reports no root.
    fn on_root(&mut self, _e: &SearchEvent) {}
    /// A new (strictly better, verified) incumbent was installed.
    fn on_incumbent(&mut self, _e: &SearchEvent) {}
    /// A new incumbent was installed, with what found it when the search knows: a token such as
    /// `leaf`, `dive`, `sub-mip` or `feasibility-jump`. The search calls this hook rather than
    /// [`Reporter::on_incumbent`], which it calls by default.
    fn on_incumbent_by(&mut self, e: &SearchEvent, _by: Option<&'static str>) {
        self.on_incumbent(e);
    }
    /// The search reached `phase` at `elapsed` seconds ([`Phase`]); reported by the lead.
    fn on_phase(&mut self, _phase: &Phase, _elapsed: f64) {}
    /// What the threads do now, handed just before each throttled progress tick.
    fn on_workers(&mut self, _w: Workers) {}
    /// The heuristics queue, handed just before each throttled progress tick, read without a
    /// lock ([`HeuristicsQueue`]).
    fn on_queue(&mut self, _q: HeuristicsQueue) {}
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
    workers: Option<Workers>,
    /// Whether the search is in a root, for the rows' `phase` column.
    in_root: bool,
    /// Whether the banner and the column header are printed: once, before the first line.
    headed: bool,
}

/// Seconds between Familiar progress rows.
const FAMILIAR_PERIOD: f64 = 0.5;

impl Familiar {
    #[must_use]
    pub fn new(lp: &crate::lp::Model, name: &str) -> Self {
        Familiar {
            name: name.to_string(),
            rows: lp.num_rows(),
            cols: lp.num_cols(),
            ints: lp.num_integer_vars(),
            last: 0.0,
            workers: None,
            in_root: true,
            headed: false,
        }
    }

    /// The banner and the column header, once per run, before the first line under them.
    fn head(&mut self) {
        if self.headed {
            return;
        }
        self.headed = true;
        eprintln!(
            "einheit mip: {} — {} rows, {} cols ({} integer)",
            self.name, self.rows, self.cols, self.ints
        );
        eprintln!(
            " {:>5} {:>11} {:>9} {:>16} {:>16} {:>8} {:>10} {:>9} {:>11}",
            "phase",
            "nodes",
            "frontier",
            "incumbent",
            "dual bound",
            "gap",
            "nps",
            "time",
            "tree/heur/idle"
        );
    }

    fn row(&self, mark: char, e: &SearchEvent) {
        let workers = self.workers.map_or_else(
            || "-".to_string(),
            |w| format!("{}/{}/{}", w.tree, w.heuristics, w.idle),
        );
        eprintln!(
            "{mark}{:>5} {:>11} {:>9} {:>16} {:>16} {:>8} {:>10} {:>8.1}s {:>11}",
            if self.in_root { "root" } else { "tree" },
            e.nodes,
            e.frontier,
            fmt_opt(e.incumbent),
            fmt_opt(e.dual_bound),
            e.gap
                .map_or_else(|| "-".to_string(), |g| format!("{:.2}%", g * 100.0)),
            format!("{:.0}", e.nps()),
            e.elapsed,
            workers,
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
        self.head();
        self.row(' ', e);
    }

    fn on_phase(&mut self, phase: &Phase, elapsed: f64) {
        self.head();
        self.in_root = phase.in_root();
        eprintln!("{elapsed:>8.1}s  {}", phase.describe());
    }

    fn on_incumbent(&mut self, e: &SearchEvent) {
        self.head();
        self.row('*', e);
    }

    fn on_workers(&mut self, w: Workers) {
        self.workers = Some(w);
    }

    fn on_progress(&mut self, e: &SearchEvent) {
        self.head();
        self.row(' ', e);
    }

    fn on_done(&mut self, sol: &Solution) {
        eprintln!(
            "einheit mip: {} — objective {}, bound {}, gap {:.4}%, {} nodes ({:.0} nps), \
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
// Fancy — the full-screen display, and the messages the search prints while it runs.
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "tui")]
mod fancy;
#[cfg(feature = "tui")]
pub use fancy::{Fancy, restore_terminal};

/// Print a message on stderr during a search, as the crate's `note!` macro does.
///
/// While the [`Fancy`] display is on screen the message goes to its log panel instead, which a
/// line printed on stderr would scribble over; the display prints its log when it gives the
/// terminal back. Without a display it is a plain line on stderr.
pub fn write_note(message: std::fmt::Arguments<'_>) {
    #[cfg(feature = "tui")]
    if fancy::note(message) {
        return;
    }
    eprintln!("{message}");
}

/// `eprintln!` for a message the search prints while it runs: it reaches the log panel of the
/// full-screen display when one is up ([`write_note`]).
macro_rules! note {
    ($($arg:tt)*) => {
        $crate::mip::reporter::write_note(format_args!($($arg)*))
    };
}
pub(crate) use note;

/// A [`Reporter`] as a runtime [`Observer`](crate::lp::Observer): the root, incumbent and periodic
/// events reach the reporter under a lock, on the search's event thread. The reporter's own rate
/// limit ([`Reporter::progress_due`]) still applies to the periodic events.
///
/// Use it to put [`Familiar`] or [`Fancy`] in [`Options::callbacks`](crate::mip::Options::callbacks)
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

impl<R: Reporter + Send> crate::lp::Observer for ReporterObserver<R> {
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

    /// A root's steps read as the root, the tree as the tree, and each step has its own line.
    #[test]
    fn a_phase_says_whether_the_search_is_in_the_root() {
        assert!(Phase::Root { restarted: false }.in_root());
        assert!(
            Phase::RootLp {
                bound: 1.0,
                secs: 0.1
            }
            .in_root()
        );
        assert!(Phase::Restart { fixed: 3 }.in_root());
        assert!(
            !Phase::Tree {
                racers: 7,
                early: true
            }
            .in_root()
        );
        assert!(
            !Phase::ClosedLoop {
                bound: 2.0,
                rows: Some(5)
            }
            .in_root()
        );
        assert!(Phase::ClosedLoopStarts.in_root());
        assert_eq!(
            Phase::RootCuts {
                bound: 52_000.0,
                rounds: 1
            }
            .describe(),
            "root: cut loop ended at 52000 after 1 round"
        );
        assert_eq!(
            Phase::Tree {
                racers: 7,
                early: true
            }
            .describe(),
            "tree: 7 racers search while the root's closed loop runs"
        );
        assert_eq!(
            Phase::Restart { fixed: 0 }.describe(),
            "restart: the root starts again on the probed model"
        );
    }
}
