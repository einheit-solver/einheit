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
//!   incumbent/dual-bound race, a gap bar, and a plot of the incumbent and the dual bound closing
//!   in over a sliding time window. For understanding, not production; it assumes an ANSI
//!   terminal. The CLI's default, `--output auto`, runs it when stderr is a terminal.
//!
//! All human output goes to **stderr** — stdout stays reserved for the pinned machine contract
//! (`status=`/`objective=`/`stats.*`; see `main.rs`), so every mode remains gate-parseable.
//!
//! The driver rate-limits *before* building an event: [`Reporter::progress_due`] is a cheap time
//! compare, and only when it says yes does the (non-free) [`SearchEvent`] snapshot get assembled.
//! The caller that owns the reporter invokes [`Reporter::on_done`] after the solve returns.

use std::collections::VecDeque;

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
/// incumbent↔bound race, a gap bar, and a plot of the incumbent and the dual bound over the last
/// [`PLOT_WINDOW`] seconds. Redrawn at ~10 Hz; a probe of the racing identity, not a production
/// log. Without colour ([`Fancy::with_colour`]) it draws the same frame with no SGR codes; the
/// cursor movement that redraws it stays.
pub struct Fancy {
    last: f64,
    /// Whether the frame carries colour and bold.
    colour: bool,
    /// Lines the last frame drew, which the next frame moves back up over.
    drawn: usize,
    incumbents: u64,
    /// The racers searching, once [`Reporter::on_racers`] said; an observer is never told.
    racers: Option<usize>,
    /// The incumbent and the dual bound at each frame, oldest first: every sample inside the
    /// plot's window, and the last one before it, which gives the curves' values at its left edge.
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
const BAR: usize = 30;
/// Seconds of search the plot shows. Until the search has run this long the window starts at 0
/// and fills from the left; after that it slides, its right edge the latest frame.
pub const PLOT_WINDOW: f64 = 30.0;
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
            drawn: 0,
            incumbents: 0,
            racers: None,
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
        format!(
            "\x1b[K{}{racers}   t={:>7.1}s   {} nodes per second",
            self.sgr("1", "einheit-mip"),
            e.elapsed,
            self.sgr("1", &format!("{:>9.0}", e.nps()))
        )
    }

    /// Adds `e` to the plot's trail and drops the samples the window has slid past.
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
        let start = e.elapsed - PLOT_WINDOW;
        while self.trail.len() >= 2 && self.trail[1].t <= start {
            self.trail.pop_front();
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
            format!(
                "\x1b[K  [{bar}] gap {}",
                e.gap
                    .map_or_else(|| "∞".to_string(), |g| format!("{:.2}%", g * 100.0)),
            ),
        ];
        lines.extend(self.plot(e.elapsed));
        lines
    }

    /// The plot: the incumbent and the dual bound as step curves over the window ending at `now`,
    /// on one vertical scale fitted to the values the window shows, then the time axis and a
    /// legend. A cell both curves pass through is drawn bold in the default colour.
    fn plot(&self, now: f64) -> Vec<String> {
        let t0 = (now - PLOT_WINDOW).max(0.0);
        let dt = PLOT_WINDOW / DOTS_X as f64;
        // Each dot column holds the curves' values at its right edge (or at `now`, for the column
        // `now` falls in): the last sample at or before that time.
        let mut incumbent = [None; DOTS_X];
        let mut bound = [None; DOTS_X];
        let mut k = 0;
        for j in 0..DOTS_X {
            let start = t0 + j as f64 * dt;
            if start > now {
                break;
            }
            let at = (start + dt).min(now);
            while k + 1 < self.trail.len() && self.trail[k + 1].t <= at {
                k += 1;
            }
            if let Some(s) = self.trail.get(k).filter(|s| s.t <= at) {
                incumbent[j] = s.incumbent;
                bound[j] = s.bound;
            }
        }

        let shown = incumbent.iter().chain(&bound).flatten().copied();
        let (lo, hi) = shown.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
        let empty = lo > hi;
        let (lo, hi) = if empty {
            (0.0, 1.0)
        } else if hi - lo <= 1e-9 * hi.abs().max(1.0) {
            // One value: centre a flat line instead of dividing by a zero span.
            let pad = 1e-6 * hi.abs().max(1.0);
            (lo - pad, hi + pad)
        } else {
            (lo, hi)
        };
        let row_of = |v: f64| -> usize {
            (((hi - v) / (hi - lo) * (DOTS_Y - 1) as f64).round() as usize).min(DOTS_Y - 1)
        };
        let mut incumbent_dots = [[0u8; PLOT_COLS]; PLOT_ROWS];
        let mut bound_dots = [[0u8; PLOT_COLS]; PLOT_ROWS];
        draw(&incumbent, &row_of, &mut incumbent_dots);
        draw(&bound, &row_of, &mut bound_dots);

        let mut lines = Vec::with_capacity(PLOT_ROWS + 2);
        for r in 0..PLOT_ROWS {
            let (label, tick) = match r {
                0 if !empty => (fmt_axis(hi), '┤'),
                _ if r == PLOT_ROWS - 1 && !empty => (fmt_axis(lo), '┤'),
                _ => (String::new(), '│'),
            };
            let mut line = format!("\x1b[K  {label:>12} {tick}");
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
        let (left, right) = (format!("{t0:.0}s"), format!("{:.0}s", t0 + PLOT_WINDOW));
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
        // up over the previous frame first.
        let mut out = std::io::stderr().lock();
        if self.drawn > 0 {
            let _ = write!(out, "\x1b[{}A", self.drawn);
        }
        for line in &lines {
            let _ = writeln!(out, "{line}");
        }
        let _ = out.flush();
        self.drawn = lines.len();
    }
}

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

    fn on_progress(&mut self, e: &SearchEvent) {
        self.frame(e);
    }

    fn on_done(&mut self, sol: &Solution) {
        // Leave the last frame standing; close with one plain summary line below it.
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
        let mut e = at(0.0, None, 0.0);
        let mut t = 0.0;
        while t <= until + 1e-9 {
            let s = (t / until).min(1.0);
            e = at(t, Some(200.0 - 100.0 * s), 100.0 * s);
            hud.record(&e);
            t += 0.1;
        }
        e
    }

    #[test]
    fn the_plot_draws_the_incumbent_above_the_bound_and_meets_it_at_the_end() {
        let mut hud = Fancy::new();
        let e = closing(&mut hud, 20.0);
        let lines = hud.lines(&e);
        assert_eq!(lines.len(), 4 + PLOT_ROWS + 2);
        let plot = &lines[4..4 + PLOT_ROWS];
        // The incumbent starts at the top of the scale (green, top row), the bound at its bottom
        // (cyan, bottom row).
        assert!(plot[0].contains("\x1b[32m"), "{}", plot[0]);
        assert!(!plot[0].contains("\x1b[36m"), "{}", plot[0]);
        assert!(
            plot[PLOT_ROWS - 1].contains("\x1b[36m"),
            "{}",
            plot[PLOT_ROWS - 1]
        );
        // At t = 20 s both are 100: the cell where they meet holds both curves, drawn bold.
        assert!(plot.iter().any(|l| l.contains("\x1b[1m")));
        // The scale spans the window's values: the first column holds them a fraction of a
        // second in, so within a step of 200 and 0.
        let text = plain(&lines);
        let (top, bottom) = (label(&text[4]), label(&text[4 + PLOT_ROWS - 1]));
        assert!((198.0..=200.0).contains(&top), "the top label: {}", text[4]);
        assert!(
            (0.0..=2.0).contains(&bottom),
            "the bottom label: {}",
            text[4 + PLOT_ROWS - 1]
        );
        // The window has not filled yet, so it spans 0 s to 30 s and the right of it is empty.
        let axis = &text[4 + PLOT_ROWS + 1];
        assert!(axis.contains("0s") && axis.ends_with("30s"), "{axis}");
        assert!(
            axis.contains("incumbent") && axis.contains("dual bound"),
            "{axis}"
        );
        for row in &text[4..4 + PLOT_ROWS] {
            let cells: Vec<char> = row.chars().rev().take(PLOT_COLS / 4).collect();
            assert!(
                cells.iter().all(|&c| c == ' '),
                "past the last frame: {row}"
            );
        }
    }

    #[test]
    fn the_window_slides_and_forgets_what_it_slid_past() {
        let mut hud = Fancy::new();
        let e = closing(&mut hud, 90.0);
        // Kept: the ~300 frames of the last 30 s and the one before them, never the whole run.
        assert!(
            hud.trail.len() <= (PLOT_WINDOW / 0.1) as usize + 2,
            "{}",
            hud.trail.len()
        );
        assert!(hud.trail[1].t > e.elapsed - PLOT_WINDOW);
        assert!(hud.trail[0].t <= e.elapsed - PLOT_WINDOW);
        let text = plain(&hud.lines(&e));
        let axis = &text[4 + PLOT_ROWS + 1];
        assert!(axis.contains("60s") && axis.ends_with("90s"), "{axis}");
        // The scale fits the window, not the run: at 60 s the incumbent is 133.3 and the bound
        // 66.7, where the run began at 200 and 0.
        let (top, bottom) = (label(&text[4]), label(&text[4 + PLOT_ROWS - 1]));
        assert!((top - 133.33).abs() < 0.5, "{}", text[4]);
        assert!((bottom - 66.67).abs() < 0.5, "{}", text[4 + PLOT_ROWS - 1]);
        // Each plot row is the same width whatever the curves do.
        let widths: Vec<usize> = text[4..4 + PLOT_ROWS]
            .iter()
            .map(|l| l.chars().count())
            .collect();
        assert!(widths.iter().all(|&w| w == widths[0]), "{widths:?}");
    }

    #[test]
    fn a_plot_with_no_incumbent_draws_the_bound_alone_and_a_flat_value_is_centred() {
        let mut hud = Fancy::new();
        for i in 0..50 {
            hud.record(&at(f64::from(i) * 0.1, None, 42.0));
        }
        let lines = hud.lines(&at(4.9, None, 42.0));
        let plot = &lines[4..4 + PLOT_ROWS];
        assert!(
            plot.iter().all(|l| !l.contains("\x1b[32m")),
            "no incumbent curve"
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
}
