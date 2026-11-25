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
//! * [`Fancy`] — a live ANSI HUD redrawn in place: the racers, nodes per second, the
//!   incumbent/dual-bound race, a gap bar, and a plot of the incumbent and the dual bound closing
//!   in since the solve began, on a log scale centred on their midpoint. For understanding, not
//!   production; it assumes an ANSI terminal. The CLI's default, `--output auto`, runs it when
//!   stderr is a terminal.
//!
//! All human output goes to **stderr** — stdout stays reserved for the pinned machine contract
//! (`status=`/`objective=`/`stats.*`; see `main.rs`), so every mode remains gate-parseable.
//!
//! The driver rate-limits *before* building an event: [`Reporter::progress_due`] is a cheap time
//! compare, and only when it says yes does the (non-free) [`SearchEvent`] snapshot get assembled.
//! The caller that owns the reporter invokes [`Reporter::on_done`] after the solve returns.

use std::collections::VecDeque;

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
    /// The search reached `phase` at `elapsed` seconds ([`Phase`]); reported by the lead.
    fn on_phase(&mut self, _phase: &Phase, _elapsed: f64) {}
    /// What the threads do now, handed just before each throttled progress tick.
    fn on_workers(&mut self, _w: Workers) {}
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
// Fancy — the live ANSI HUD.
// ---------------------------------------------------------------------------------------------

/// Live in-place HUD on stderr (ANSI terminal assumed): the racers and nodes per second, the
/// incumbent↔bound race, a gap bar, and a plot of the incumbent and the dual bound closing in over
/// the whole run. Redrawn at ~10 Hz; a probe of the racing identity, not a production
/// log. Without colour ([`Fancy::with_colour`]) it draws the same frame with no SGR codes; the
/// cursor movement that redraws it stays.
pub struct Fancy {
    last: f64,
    /// Whether the frame carries colour and bold.
    colour: bool,
    incumbents: u64,
    /// The racers searching, once [`Reporter::on_racers`] said; an observer is never told.
    racers: Option<usize>,
    /// What the threads did at the last progress tick, once [`Reporter::on_workers`] said.
    workers: Option<Workers>,
    /// Whether the search is in a root or in the tree, once [`Reporter::on_phase`] said.
    in_root: Option<bool>,
    /// The incumbent and the dual bound at each frame since the search began, oldest first, thinned
    /// to at most [`TRAIL_CAP`] samples.
    trail: VecDeque<Sample>,
}

/// The two curves' values at one frame, model sense; `None` while a value does not exist yet.
#[derive(Clone, Copy, Debug)]
struct Sample {
    t: f64,
    incumbent: Option<f64>,
    bound: Option<f64>,
}

/// Seconds between Fancy frames (~10 Hz — enough to feel live, cheap enough to never matter
/// against a node LP).
const FANCY_PERIOD: f64 = 0.1;
/// Width of the gap bar in cells.
const BAR: usize = 48;
/// The most samples the plot's trail keeps. Past it every other sample is dropped, so a long run
/// costs a bounded redraw; the samples left are still several per dot column.
const TRAIL_CAP: usize = 4096;
/// How far from the midpoint, in units of the current half-gap, the log scale turns from linear
/// to logarithmic: the current incumbent and bound sit at `log10(1 + 10)` either side of the
/// centre, and a value a thousand half-gaps away at `log10(1 + 10⁴)`.
const LOG_KNEE: f64 = 10.0;
/// The frame's width in cells: the axis labels (2 + 12), the tick (1) and the plot.
const FRAME_WIDTH: usize = 2 + 12 + 1 + PLOT_COLS;
/// The plot's size in terminal cells. Each cell is a braille character holding 2×4 dots, so the
/// curves are drawn at twice the width and four times the height in dots.
const PLOT_COLS: usize = 56;
const PLOT_ROWS: usize = 8;
const DOTS_X: usize = PLOT_COLS * 2;
const DOTS_Y: usize = PLOT_ROWS * 4;
/// The braille bit of the dot at (row, column) inside one cell (Unicode's dot numbering).
const BRAILLE: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];
/// The incumbent's colour (green) and the dual bound's (cyan), as in the lines above the plot.
const INCUMBENT_COLOUR: &str = "32";
const BOUND_COLOUR: &str = "36";

impl Fancy {
    #[must_use]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Fancy {
            last: 0.0,
            colour: true,
            incumbents: 0,
            racers: None,
            workers: None,
            in_root: None,
            trail: VecDeque::new(),
        }
    }

    /// The HUD with colour on or off; [`Fancy::new`] has it on.
    #[must_use]
    pub fn with_colour(mut self, colour: bool) -> Self {
        self.colour = colour;
        self
    }

    /// `text` in the SGR style `code`, or plain without colour.
    fn sgr(&self, code: &str, text: &str) -> String {
        if self.colour {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    /// The frame's first line: the racers when known, the time and the node rate.
    fn header(&self, e: &SearchEvent) -> String {
        let racers = match self.racers {
            Some(1) => " ⚡ 1 racer".to_owned(),
            Some(n) => format!(" ⚡ {n} racers"),
            None => String::new(),
        };
        let phase = match self.in_root {
            Some(true) => format!("   {}", self.sgr("1", "in the root")),
            Some(false) => format!("   {}", self.sgr("1", "in the tree")),
            None => String::new(),
        };
        format!(
            "\x1b[K{}{racers}{phase}   t={:>7.1}s   {} nodes per second",
            self.sgr("1", "einheit mip"),
            e.elapsed,
            self.sgr("1", &format!("{:>9.0}", e.nps()))
        )
    }

    /// Adds `e` to the plot's trail, halving the trail when it reaches [`TRAIL_CAP`].
    fn record(&mut self, e: &SearchEvent) {
        let sample = Sample {
            t: e.elapsed,
            incumbent: e.incumbent.filter(|v| v.is_finite()),
            bound: e.dual_bound.filter(|v| v.is_finite()),
        };
        match self.trail.back_mut() {
            // An incumbent and a progress tick at the same instant: the later one stands.
            Some(back) if back.t >= sample.t => *back = sample,
            _ => self.trail.push_back(sample),
        }
        if self.trail.len() > TRAIL_CAP {
            // Keep the even samples and the latest: every step moves by at most one sample's
            // interval, far below a dot column's width.
            let last = self.trail.len() - 1;
            let mut i = 0;
            self.trail.retain(|_| {
                let keep = i % 2 == 0 || i == last;
                i += 1;
                keep
            });
        }
    }

    /// The whole frame for `e`, one string per line, each clearing its line first.
    fn lines(&self, e: &SearchEvent) -> Vec<String> {
        let bar = e.gap.map_or_else(
            || self.sgr("2", &"░".repeat(BAR)),
            |g| {
                let closed = ((1.0 - g.min(1.0)) * BAR as f64) as usize;
                self.sgr("32", &"█".repeat(closed)) + &self.sgr("2;32", &"░".repeat(BAR - closed))
            },
        );
        let mut lines = vec![
            self.header(e),
            format!(
                "\x1b[K  nodes {:>12}   frontier {:>9}   lp iters {:>12}",
                e.nodes, e.frontier, e.lp_iters
            ),
            format!(
                "\x1b[K  incumbent {} ({} found)   dual bound {}",
                self.sgr(INCUMBENT_COLOUR, &format!("{:>16}", fmt_opt(e.incumbent))),
                self.incumbents,
                self.sgr(BOUND_COLOUR, &format!("{:>16}", fmt_opt(e.dual_bound))),
            ),
        ];
        // What the threads do, under the header, once the search said.
        if let Some(w) = self.workers {
            lines.insert(
                1,
                format!(
                    "\x1b[K  workers   {} on the tree   {} on heuristics   {} idle",
                    w.tree, w.heuristics, w.idle
                ),
            );
        }
        // The gap bar, centred over the plot with a blank line either side.
        let gap = e
            .gap
            .map_or_else(|| "∞".to_string(), |g| format!("{:.2}%", g * 100.0));
        let width = BAR + 2 + " gap ".len() + gap.chars().count();
        let indent = " ".repeat(FRAME_WIDTH.saturating_sub(width) / 2);
        lines.push("\x1b[K".to_owned());
        lines.push(format!("\x1b[K{indent}[{bar}] gap {gap}"));
        lines.push("\x1b[K".to_owned());
        lines.extend(self.plot(e.elapsed));
        lines
    }

    /// The plot: the incumbent and the dual bound as step curves from 0 s to `now`, then the time
    /// axis and a legend. A cell both curves pass through is drawn bold in the default colour.
    ///
    /// With both values known the vertical scale is centred on their current midpoint and is
    /// logarithmic in the distance from it ([`Scale`]), so the curves stay apart as the gap
    /// closes and the run reads as a funnel narrowing to the centre line. Before the first
    /// incumbent the scale is linear, fitted to the bound's values.
    fn plot(&self, now: f64) -> Vec<String> {
        let span = now.max(FANCY_PERIOD);
        let dt = span / DOTS_X as f64;
        // Each dot column holds the curves' values at its right edge: the last sample at or
        // before that time.
        let mut incumbent = [None; DOTS_X];
        let mut bound = [None; DOTS_X];
        let mut k = 0;
        for j in 0..DOTS_X {
            let at = (j + 1) as f64 * dt;
            while k + 1 < self.trail.len() && self.trail[k + 1].t <= at {
                k += 1;
            }
            if let Some(s) = self.trail.get(k).filter(|s| s.t <= at) {
                incumbent[j] = s.incumbent;
                bound[j] = s.bound;
            }
        }

        let latest = self.trail.back();
        let scale = Scale::new(
            latest.and_then(|s| s.incumbent.zip(s.bound)),
            incumbent.iter().chain(&bound).flatten().copied(),
        );
        let row_of = |v: f64| -> usize {
            let Some(scale) = &scale else { return 0 };
            let (lo, hi) = (scale.y(scale.lo), scale.y(scale.hi));
            (((hi - scale.y(v)) / (hi - lo) * (DOTS_Y - 1) as f64).round() as usize).min(DOTS_Y - 1)
        };
        let mut incumbent_dots = [[0u8; PLOT_COLS]; PLOT_ROWS];
        let mut bound_dots = [[0u8; PLOT_COLS]; PLOT_ROWS];
        if scale.is_some() {
            draw(&incumbent, &row_of, &mut incumbent_dots);
            draw(&bound, &row_of, &mut bound_dots);
        }

        // The centred scale labels its centre too, on the row its midpoint falls in.
        let centre_row = scale
            .as_ref()
            .and_then(|s| s.centre.map(|c| (c, row_of(c) / 4)));
        // The current incumbent and bound are labelled in their colours on the rows they fall in,
        // over any other label there; the incumbent's wins a row both fall in.
        let mut current: [Option<(f64, &str)>; PLOT_ROWS] = [None; PLOT_ROWS];
        if let Some(latest) = latest.filter(|_| scale.is_some()) {
            for (v, colour) in [
                (latest.bound, BOUND_COLOUR),
                (latest.incumbent, INCUMBENT_COLOUR),
            ] {
                if let Some(v) = v {
                    current[row_of(v) / 4] = Some((v, colour));
                }
            }
        }
        let mut lines = Vec::with_capacity(PLOT_ROWS + 2);
        for r in 0..PLOT_ROWS {
            let (label, tick) = match (&scale, centre_row) {
                (Some(s), _) if r == 0 => (fmt_axis(s.hi), '┤'),
                (Some(s), _) if r == PLOT_ROWS - 1 => (fmt_axis(s.lo), '┤'),
                (_, Some((c, row))) if r == row => (fmt_axis(c), '┼'),
                _ => (String::new(), '│'),
            };
            let (label, tick) = match current[r] {
                Some((v, colour)) => (
                    self.sgr(colour, &format!("{:>12}", fmt_axis(v))),
                    if tick == '┼' { tick } else { '┤' },
                ),
                None => (format!("{label:>12}"), tick),
            };
            let mut line = format!("\x1b[K  {label} {tick}");
            for c in 0..PLOT_COLS {
                let (a, b) = (incumbent_dots[r][c], bound_dots[r][c]);
                let glyph = char::from_u32(0x2800 + u32::from(a | b)).unwrap_or(' ');
                let style = match (a != 0, b != 0) {
                    (false, false) => {
                        line.push(' ');
                        continue;
                    }
                    (true, false) => INCUMBENT_COLOUR,
                    (false, true) => BOUND_COLOUR,
                    (true, true) => "1",
                };
                line.push_str(&self.sgr(style, glyph.encode_utf8(&mut [0; 4])));
            }
            lines.push(line);
        }
        lines.push(format!("\x1b[K  {:>12} └{}", "", "─".repeat(PLOT_COLS)));
        let (left, right) = ("0s".to_owned(), format!("{now:.0}s"));
        let legend = "⣿ incumbent  ⣿ dual bound";
        let room =
            (PLOT_COLS + 1).saturating_sub(left.len() + right.len() + legend.chars().count());
        let (before, after) = (room / 2, room - room / 2);
        lines.push(format!(
            "\x1b[K  {:>12} {left}{}{} incumbent  {} dual bound{}{right}",
            "",
            " ".repeat(before),
            self.sgr(INCUMBENT_COLOUR, "⣿"),
            self.sgr(BOUND_COLOUR, "⣿"),
            " ".repeat(after),
        ));
        lines
    }

    fn frame(&mut self, e: &SearchEvent) {
        use std::io::Write as _;
        self.record(e);
        let lines = self.lines(e);
        // One locked write per frame, so nothing interleaves with it. Redraw in place: move back
        // up over the frame on screen first. That frame is the shared one `write_note` reads, so a
        // message printed between two frames stays above the next one instead of under it.
        let mut live = live_frame();
        let mut out = std::io::stderr().lock();
        draw_frame(&mut out, &mut live, lines);
        let _ = out.flush();
    }
}

/// Write `lines` over the frame `live` holds, and make them the live frame.
fn draw_frame(out: &mut impl std::io::Write, live: &mut Vec<String>, lines: Vec<String>) {
    if !live.is_empty() {
        let _ = write!(out, "\x1b[{}A", live.len());
    }
    for line in &lines {
        let _ = writeln!(out, "{line}");
    }
    *live = lines;
}

/// Write `message` as a line of its own above the frame `live` holds, which is drawn again below.
fn draw_note(out: &mut impl std::io::Write, live: &[String], message: std::fmt::Arguments<'_>) {
    if live.is_empty() {
        let _ = writeln!(out, "{message}");
        return;
    }
    // Up over the frame, clear from there to the end of the screen, the message, the frame.
    let _ = write!(out, "\x1b[{}A\x1b[J", live.len());
    let _ = writeln!(out, "{message}");
    for line in live {
        let _ = writeln!(out, "{line}");
    }
}

/// The lines of the [`Fancy`] frame on stderr now, which the next frame redraws over; empty when
/// no frame is live. One per process, because there is one terminal.
static LIVE_FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn live_frame() -> std::sync::MutexGuard<'static, Vec<String>> {
    LIVE_FRAME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Print a message on stderr during a search, as the crate's `note!` macro does.
///
/// With a [`Fancy`] frame live, an `eprintln!` would land below the frame and the next frame,
/// redrawn in place, would write over it. Here the frame is cleared, the message printed as a
/// line of its own, and the frame drawn again below it, so the message stays on screen and in the
/// scrollback. Without a live frame it is a plain line on stderr.
pub fn write_note(message: std::fmt::Arguments<'_>) {
    use std::io::Write as _;
    let live = live_frame();
    let mut out = std::io::stderr().lock();
    draw_note(&mut out, &live, message);
    let _ = out.flush();
}

/// `eprintln!` for a message the search prints while it runs: it stays visible under the live
/// HUD ([`write_note`]).
macro_rules! note {
    ($($arg:tt)*) => {
        $crate::mip::reporter::write_note(format_args!($($arg)*))
    };
}
pub(crate) use note;

/// Sets the dots of one step curve: a dot per column at its value's row, and a vertical run
/// joining a column to the one before it where the value moved, so a jump reads as a step.
fn draw(
    values: &[Option<f64>; DOTS_X],
    row_of: &impl Fn(f64) -> usize,
    dots: &mut [[u8; PLOT_COLS]; PLOT_ROWS],
) {
    let mut prev: Option<usize> = None;
    for (x, v) in values.iter().enumerate() {
        let Some(v) = *v else {
            prev = None;
            continue;
        };
        let y = row_of(v);
        let (from, to) = prev.map_or((y, y), |p| (p.min(y), p.max(y)));
        for y in from..=to {
            dots[y / 4][x / 2] |= BRAILLE[y % 4][x % 2];
        }
        prev = Some(y);
    }
}

/// The plot's vertical scale: the values its top and bottom rows stand for and, once there is a
/// gap, the midpoint it is centred on.
struct Scale {
    lo: f64,
    hi: f64,
    /// The current midpoint of incumbent and bound, and the distance one unit of the log scale
    /// starts at (the half-gap over [`LOG_KNEE`]). `None` while there is no incumbent: linear.
    centre: Option<f64>,
    unit: f64,
}

impl Scale {
    /// The scale for the `shown` values, centred on the midpoint of `gap` (the latest incumbent
    /// and bound) when there is one. `None` when nothing is shown.
    fn new(gap: Option<(f64, f64)>, shown: impl Iterator<Item = f64> + Clone) -> Option<Scale> {
        let (lo, hi) = shown
            .clone()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        if lo > hi {
            return None;
        }
        let Some((incumbent, bound)) = gap else {
            // Linear, fitted to the values; one value is a flat line in the middle.
            let pad = if hi - lo <= 1e-9 * hi.abs().max(1.0) {
                1e-6 * hi.abs().max(1.0)
            } else {
                0.0
            };
            return Some(Scale {
                lo: lo - pad,
                hi: hi + pad,
                centre: None,
                unit: 1.0,
            });
        };
        let centre = 0.5 * (incumbent + bound);
        // A closed gap has no half-gap to measure by: a relative hair stands in for it.
        let half = (0.5 * (incumbent - bound).abs()).max(1e-9 * centre.abs().max(1.0));
        let unit = half / LOG_KNEE;
        // Symmetric about the centre, wide enough for the farthest value shown.
        let reach = shown.map(|v| (v - centre).abs()).fold(half, f64::max);
        Some(Scale {
            lo: centre - reach,
            hi: centre + reach,
            centre: Some(centre),
            unit,
        })
    }

    /// Where `v` sits on the plot's vertical axis, before it is fitted to the rows: `v` itself on
    /// a linear scale, its signed log distance from the centre on a centred one.
    fn y(&self, v: f64) -> f64 {
        match self.centre {
            None => v,
            Some(c) => {
                let d = v - c;
                d.signum() * (d.abs() / self.unit).ln_1p()
            }
        }
    }
}

/// An axis label of at most 12 characters: six significant digits, or scientific notation for a
/// value too large or too small for that.
fn fmt_axis(v: f64) -> String {
    let a = v.abs();
    if a != 0.0 && !(1e-3..1e6).contains(&a) {
        return format!("{v:.3e}");
    }
    let int_digits = if a >= 1.0 {
        a.log10().floor() as usize + 1
    } else {
        1
    };
    format!("{v:.*}", 6usize.saturating_sub(int_digits))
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

    fn on_phase(&mut self, phase: &Phase, elapsed: f64) {
        self.in_root = Some(phase.in_root());
        write_note(format_args!("\x1b[K{elapsed:>8.1}s  {}", phase.describe()));
    }

    fn on_workers(&mut self, w: Workers) {
        self.workers = Some(w);
    }

    fn on_progress(&mut self, e: &SearchEvent) {
        self.frame(e);
    }

    fn on_done(&mut self, sol: &Solution) {
        // Leave the last frame standing; close with one plain summary line below it. The frame is
        // no longer live, so a message printed after the search does not redraw it.
        live_frame().clear();
        eprintln!(
            "\x1b[K{} — objective {}, bound {}, gap {:.4}%, {} nodes in {:.1}s",
            self.sgr("1", sol.status.as_str()),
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

    /// Once told what the threads do, the HUD shows it under the header.
    #[test]
    fn the_hud_shows_what_the_threads_do() {
        let mut hud = Fancy::new().with_colour(false);
        let without = hud.lines(&event()).len();
        hud.on_workers(Workers {
            tree: 5,
            heuristics: 2,
            idle: 1,
        });
        let lines = plain(&hud.lines(&event()));
        assert_eq!(lines.len(), without + 1);
        assert!(
            lines[1].contains("5 on the tree   2 on heuristics   1 idle"),
            "{}",
            lines[1]
        );
    }

    /// The frame's lines with the ANSI codes removed.
    fn plain(lines: &[String]) -> Vec<String> {
        lines
            .iter()
            .map(|l| {
                let mut out = String::new();
                let mut esc = false;
                for c in l.chars() {
                    match (esc, c) {
                        (false, '\x1b') => esc = true,
                        (true, c) if c.is_ascii_alphabetic() => esc = false,
                        (true, _) => {}
                        (false, c) => out.push(c),
                    }
                }
                out
            })
            .collect()
    }

    fn at(t: f64, incumbent: Option<f64>, bound: f64) -> SearchEvent {
        SearchEvent {
            incumbent,
            dual_bound: Some(bound),
            gap: incumbent.map(|i| (i - bound).abs() / i.abs().max(1.0)),
            elapsed: t,
            ..event()
        }
    }

    /// The number an axis row is labelled with.
    fn label(row: &str) -> f64 {
        row.split_whitespace()
            .next()
            .and_then(|w| w.parse().ok())
            .unwrap_or(f64::NAN)
    }

    /// Feeds a minimizing search whose incumbent falls from 200 to 100 while its bound rises from
    /// 0 to 100, one frame every 0.1 s up to `until`.
    fn closing(hud: &mut Fancy, until: f64) -> SearchEvent {
        closing_to(hud, until, until)
    }

    /// [`closing`], stopped at `stop` seconds.
    fn closing_to(hud: &mut Fancy, until: f64, stop: f64) -> SearchEvent {
        let mut e = at(0.0, None, 0.0);
        let mut t = 0.0;
        while t <= stop + 1e-9 {
            let s = (t / until).min(1.0);
            e = at(t, Some(200.0 - 100.0 * s), 100.0 * s);
            hud.record(&e);
            t += 0.1;
        }
        e
    }

    /// The plot's first line in a frame: below the three status lines and the gap bar's three.
    const PLOT: usize = 6;

    #[test]
    fn the_plot_spans_the_run_from_zero_and_funnels_to_the_midpoint() {
        let mut hud = Fancy::new();
        // Stop short of meeting: at 18 s of 20 the incumbent is 110 and the bound 90.
        let e = closing_to(&mut hud, 20.0, 18.0);
        let lines = hud.lines(&e);
        assert_eq!(lines.len(), PLOT + PLOT_ROWS + 2);
        let plot = &lines[PLOT..PLOT + PLOT_ROWS];
        let text = plain(&lines);
        // The scale is centred on the midpoint, 100, and symmetric about it: the run's farthest
        // values, 200 and 0, are its top and bottom.
        let (top, bottom) = (label(&text[PLOT]), label(&text[PLOT + PLOT_ROWS - 1]));
        assert!((top - 200.0).abs() < 2.0, "the top label: {}", text[PLOT]);
        assert!(
            bottom.abs() < 2.0,
            "the bottom label: {}",
            text[PLOT + PLOT_ROWS - 1]
        );
        let centre = (1..PLOT_ROWS - 1)
            .find(|&r| text[PLOT + r].contains('┼'))
            .expect("a centre row");
        assert!(
            (label(&text[PLOT + centre]) - 100.0).abs() < 1e-9,
            "{}",
            text[PLOT + centre]
        );
        // The incumbent starts at the top (green) and the bound at the bottom (cyan).
        assert!(
            plot[0].contains("\x1b[32m") && !plot[0].contains("\x1b[36m"),
            "{}",
            plot[0]
        );
        assert!(
            plot[PLOT_ROWS - 1].contains("\x1b[36m"),
            "{}",
            plot[PLOT_ROWS - 1]
        );
        // At the right edge the gap is a tenth of the run's widest, yet on the log scale the two
        // curves are still well apart: the incumbent above the centre row, the bound below it.
        let last_cell = |row: &String| row.chars().last().unwrap_or(' ');
        let right: Vec<usize> = (0..PLOT_ROWS)
            .filter(|&r| last_cell(&text[PLOT + r]) != ' ')
            .collect();
        assert!(right.len() >= 2, "both curves at the right edge: {right:?}");
        assert!(
            right[0] < centre && *right.last().unwrap() >= centre,
            "{right:?} about {centre}"
        );
        // The time axis runs from 0 s to now, and the plot is filled to its right edge.
        let axis = &text[PLOT + PLOT_ROWS + 1];
        assert!(axis.contains(" 0s") && axis.ends_with("18s"), "{axis}");
        assert!(
            axis.contains("incumbent") && axis.contains("dual bound"),
            "{axis}"
        );
    }

    #[test]
    fn the_axis_ticks_the_current_incumbent_and_bound_in_their_colours() {
        let mut hud = Fancy::new();
        // At 18 s of 20 the incumbent is 110 and the bound 90.
        let e = closing_to(&mut hud, 20.0, 18.0);
        let lines = hud.lines(&e);
        let text = plain(&lines);
        for (value, colour) in [(110.0, INCUMBENT_COLOUR), (90.0, BOUND_COLOUR)] {
            let r = (0..PLOT_ROWS)
                .find(|&r| (label(&text[PLOT + r]) - value).abs() < 1e-6)
                .unwrap_or_else(|| panic!("no row labelled {value}: {text:#?}"));
            assert!(
                lines[PLOT + r].starts_with(&format!("\x1b[K  \x1b[{colour}m")),
                "{}",
                lines[PLOT + r]
            );
            assert!(text[PLOT + r].contains('┤'), "{}", text[PLOT + r]);
        }
        // The run's extremes and the midpoint keep their rows.
        assert!((label(&text[PLOT]) - 200.0).abs() < 2.0, "{}", text[PLOT]);
        assert!(text.iter().any(|l| l.contains('┼')), "a centre row");
    }

    #[test]
    fn the_time_axis_grows_with_the_run_and_a_long_run_is_thinned() {
        let mut hud = Fancy::new();
        let e = closing(&mut hud, 600.0);
        // 6,000 frames recorded, at most TRAIL_CAP kept, the first and the latest among them.
        assert!(hud.trail.len() <= TRAIL_CAP + 1, "{}", hud.trail.len());
        assert!(hud.trail.len() > TRAIL_CAP / 2, "{}", hud.trail.len());
        assert!(hud.trail[0].t == 0.0);
        assert!((hud.trail.back().unwrap().t - e.elapsed).abs() < 1e-9);
        let text = plain(&hud.lines(&e));
        let axis = &text[PLOT + PLOT_ROWS + 1];
        assert!(axis.contains(" 0s") && axis.ends_with("600s"), "{axis}");
        // Each plot row is the same width whatever the curves do.
        let widths: Vec<usize> = text[PLOT..PLOT + PLOT_ROWS]
            .iter()
            .map(|l| l.chars().count())
            .collect();
        assert!(widths.iter().all(|&w| w == widths[0]), "{widths:?}");
    }

    #[test]
    fn a_closed_gap_is_a_line_on_the_centre_row() {
        let mut hud = Fancy::new();
        let e = closing(&mut hud, 20.0);
        let text = plain(&hud.lines(&e));
        let centre = (1..PLOT_ROWS - 1)
            .find(|&r| text[PLOT + r].contains('┼'))
            .expect("a centre row");
        assert!((label(&text[PLOT + centre]) - 100.0).abs() < 1e-9);
        let lines = hud.lines(&e);
        // Where the curves meet they share the cell, drawn bold, on the centre row.
        assert!(
            lines[PLOT + centre].contains("\x1b[1m"),
            "{}",
            lines[PLOT + centre]
        );
    }

    #[test]
    fn the_gap_bar_is_centred_over_the_plot_with_space_around_it() {
        let mut hud = Fancy::new();
        let e = closing_to(&mut hud, 20.0, 10.0);
        let text = plain(&hud.lines(&e));
        assert_eq!(text[3], "", "a blank line above the bar");
        assert_eq!(text[5], "", "a blank line below the bar");
        let bar = &text[4];
        let lead = bar.chars().take_while(|&c| c == ' ').count();
        let width = bar.chars().count() - lead;
        let trail = FRAME_WIDTH - lead - width;
        assert!(
            lead.abs_diff(trail) <= 1,
            "{lead} | {width} | {trail}: {bar:?}"
        );
        assert!(
            bar.trim_start().starts_with('[') && bar.contains("gap 66.67%"),
            "{bar}"
        );
    }

    #[test]
    fn a_plot_with_no_incumbent_draws_the_bound_alone_and_a_flat_value_is_centred() {
        let mut hud = Fancy::new();
        for i in 0..50 {
            hud.record(&at(f64::from(i) * 0.1, None, 42.0));
        }
        let lines = hud.lines(&at(4.9, None, 42.0));
        let plot = &lines[PLOT..PLOT + PLOT_ROWS];
        assert!(
            plot.iter().all(|l| !l.contains("\x1b[32m")),
            "no incumbent curve"
        );
        assert!(
            plain(&lines).iter().all(|l| !l.contains('┼')),
            "no centre without a gap"
        );
        let rows: Vec<usize> = (0..PLOT_ROWS)
            .filter(|&r| plot[r].contains("\x1b[36m"))
            .collect();
        assert_eq!(rows.len(), 1, "a flat bound is one row");
        assert!(
            (PLOT_ROWS / 2 - 1..=PLOT_ROWS / 2).contains(&rows[0]),
            "{rows:?}"
        );
    }

    #[test]
    fn axis_labels_fit_their_column() {
        for v in [0.0, 1.5, -123.456, 99_999.9, 1e9, -3.2e-7, 0.25] {
            assert!(fmt_axis(v).len() <= 12, "{v}: {}", fmt_axis(v));
        }
        assert_eq!(fmt_axis(200.0), "200.000");
        assert_eq!(fmt_axis(1e9), "1.000e9");
    }

    /// Without colour the frame is the coloured one with its SGR codes removed: every line still
    /// clears itself, and nothing else is an escape.
    #[test]
    fn a_hud_without_colour_draws_the_same_frame_with_no_sgr_codes() {
        let mut coloured = Fancy::new();
        let mut uncoloured = Fancy::new().with_colour(false);
        let e = closing(&mut coloured, 20.0);
        closing(&mut uncoloured, 20.0);
        let (with, without) = (coloured.lines(&e), uncoloured.lines(&e));
        assert!(
            with.iter().any(|l| l.contains("\x1b[32m")),
            "the coloured frame"
        );
        for line in &without {
            let rest = line
                .strip_prefix("\x1b[K")
                .unwrap_or_else(|| panic!("{line:?}"));
            assert!(!rest.contains('\x1b'), "{line:?}");
        }
        assert_eq!(plain(&with), plain(&without));
    }

    #[test]
    fn an_untold_hud_names_no_racer_count() {
        let line = Fancy::new().header(&event());
        assert!(!line.contains("racer"), "{line}");
    }

    /// What a terminal shows after `bytes`: the rows, with the cursor moves (`ESC[nA`), the clears
    /// (`ESC[K`, `ESC[J`) and colours (`ESC[…m`, dropped) the HUD writes.
    fn screen(bytes: &[u8]) -> Vec<String> {
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let mut rows: Vec<Vec<char>> = vec![Vec::new()];
        let (mut row, mut col) = (0usize, 0usize);
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                assert_eq!(chars.next(), Some('['));
                let mut arg = String::new();
                let cmd = loop {
                    let c = chars.next().unwrap();
                    if c.is_ascii_digit() || c == ';' {
                        arg.push(c);
                    } else {
                        break c;
                    }
                };
                match cmd {
                    'A' => row = row.saturating_sub(arg.parse().unwrap_or(1)),
                    'K' => rows[row].truncate(col),
                    'J' => {
                        rows[row].truncate(col);
                        rows.truncate(row + 1);
                    }
                    _ => {}
                }
            } else if c == '\n' {
                row += 1;
                col = 0;
                if rows.len() <= row {
                    rows.push(Vec::new());
                }
            } else {
                if col < rows[row].len() {
                    rows[row][col] = c;
                } else {
                    rows[row].push(c);
                }
                col += 1;
            }
        }
        rows.into_iter().map(|r| r.into_iter().collect()).collect()
    }

    /// A message printed between two frames is still on screen after the second, above it, and the
    /// frame is on screen once. A plain `eprintln!` there is written over by the next frame, which
    /// is how the correctness alarm disappeared under the default HUD.
    #[test]
    fn a_message_between_two_frames_stays_on_screen_above_the_frame() {
        let mut hud = Fancy::new().with_colour(false);
        let mut live = Vec::new();
        let mut out = Vec::new();
        let e = event();
        hud.record(&e);
        draw_frame(&mut out, &mut live, hud.lines(&e));
        draw_note(
            &mut out,
            &live,
            format_args!("einheit mip: correctness alarm"),
        );
        hud.record(&e);
        draw_frame(&mut out, &mut live, hud.lines(&e));

        let rows = screen(&out);
        let frame = hud.lines(&e);
        let at = rows
            .iter()
            .position(|r| r == "einheit mip: correctness alarm")
            .unwrap_or_else(|| panic!("the message is gone:\n{}", rows.join("\n")));
        let header = &screen(frame[0].as_bytes())[0];
        assert_eq!(
            rows.iter().filter(|r| *r == header).count(),
            1,
            "{}",
            rows.join("\n")
        );
        assert!(
            rows.iter().position(|r| r == header).unwrap() > at,
            "the frame is not below the message:\n{}",
            rows.join("\n")
        );
    }

    /// With no frame live, a message is a plain line.
    #[test]
    fn a_message_with_no_live_frame_is_a_plain_line() {
        let mut out = Vec::new();
        draw_note(&mut out, &[], format_args!("einheit mip: note"));
        assert_eq!(out, b"einheit mip: note\n");
    }
}
