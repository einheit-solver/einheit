//! How a solve is shown: the HiGHS-style report, or a readable summary on a terminal.
//!
//! **Plain** is the report the benchmark harness parses — `Running einheit-lp <version>`,
//! `Model status:`, `Objective value:`, `Simplex iterations:` — byte for byte as it has always
//! been. **Pretty** is for a person at a terminal: the model's size, each phase with its time, and
//! the result, with colour when the terminal takes it.
//!
//! `--display auto` (the default) picks pretty when stdout is a terminal and plain otherwise, so a
//! script, a pipe or the harness always gets the plain report. `--display plain` and
//! `--display pretty` force one. Colour follows `--color` and the terminal (`cli::color`): under
//! `auto` it is off when stdout is not a terminal, when `NO_COLOR` is set, or when `TERM=dumb`.
//!
//! The machine blocks — `sol.*`, `fp.*`, `stats.*`, `dive.*` — are printed after either form,
//! unchanged.
//!
//! While a pretty solve runs on a terminal, one status line shows the running phase, the pivots so
//! far, the objective and the infeasibility the phase is driving to zero, redrawn from the solver's
//! progress reports (`Options::progress`) at most every 100 ms and cleared before the result.

use std::fmt::Write as _;
use std::io::{IsTerminal as _, Write as _};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::lp::VERSION;
use crate::lp::simplex::{Callbacks, Progress, ProgressEvent, ProgressPhase};
use crate::lp::solution::{Solution, Status};
use crate::model::Model;

use super::color::ColorChoice;

/// `--display`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DisplayMode {
    Auto,
    Plain,
    Pretty,
}

/// ANSI styles, or nothing when colour is off.
#[derive(Clone, Copy)]
struct Paint {
    on: bool,
}

impl Paint {
    fn wrap(self, code: &str, text: &str) -> String {
        if self.on {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }
    fn bold(self, t: &str) -> String {
        self.wrap("1", t)
    }
    fn dim(self, t: &str) -> String {
        self.wrap("2", t)
    }
    fn green(self, t: &str) -> String {
        self.wrap("1;32", t)
    }
    fn yellow(self, t: &str) -> String {
        self.wrap("1;33", t)
    }
    fn red(self, t: &str) -> String {
        self.wrap("1;31", t)
    }
    fn cyan(self, t: &str) -> String {
        self.wrap("36", t)
    }
}

/// Prints one solve's report in the chosen form, one step at a time, so a long solve shows its
/// model and presolve lines before it finishes.
pub(crate) struct Reporter {
    pretty: bool,
    paint: Paint,
    /// Draw the live status line: the pretty form, on a terminal that can clear a line.
    live: bool,
}

impl Reporter {
    pub(crate) fn new(mode: DisplayMode, color: ColorChoice) -> Self {
        let stdout = std::io::stdout();
        Self::for_terminal(
            mode,
            stdout.is_terminal(),
            std::env::var_os("TERM").is_some_and(|v| v == "dumb"),
            color.on(&stdout),
        )
    }

    /// The reporter for `mode` given what stdout is: a terminal or not, `TERM=dumb`, and whether
    /// `--color` and the environment colour it.
    fn for_terminal(mode: DisplayMode, terminal: bool, dumb: bool, color: bool) -> Self {
        let pretty = match mode {
            DisplayMode::Auto => terminal,
            DisplayMode::Plain => false,
            DisplayMode::Pretty => true,
        };
        Self {
            pretty,
            paint: Paint {
                on: pretty && color,
            },
            live: pretty && terminal && !dumb,
        }
    }

    /// The model is read.
    pub(crate) fn loaded(&self, path: &str, lp: &Model, read: Duration) {
        if !self.pretty {
            println!("Running einheit-lp {VERSION}");
            return;
        }
        let p = self.paint;
        let name = std::path::Path::new(path)
            .file_name()
            .map_or_else(|| path.to_string(), |n| n.to_string_lossy().into_owned());
        println!(
            "{} {}  {}",
            p.bold("einheit"),
            p.dim(VERSION),
            p.bold(&name)
        );
        println!();
        self.row(
            "Model",
            &size(lp.num_rows(), lp.num_cols(), lp.nnz()),
            &format!("read {}", time(read)),
        );
    }

    /// Presolve ran and left `reduced`.
    pub(crate) fn presolved(&self, reduced: &Model, took: Duration) {
        if self.pretty {
            self.row(
                "Presolve",
                &size(reduced.num_rows(), reduced.num_cols(), reduced.nnz()),
                &time(took),
            );
        }
    }

    /// Presolve proved the model infeasible before any solve.
    pub(crate) fn presolve_decided(&self, took: Duration) {
        if self.pretty {
            self.row("Presolve", "decided the model", &time(took));
        }
    }

    /// The solve's callbacks: the live status line as an observer, or no callbacks when no line
    /// is drawn (the plain form, or stdout is not a terminal), so the solve reports nothing.
    /// `show_objective` is false when the solve may run on the LP dual, whose objective is not the
    /// model's.
    pub(crate) fn callbacks(&self, show_objective: bool) -> Callbacks {
        if !self.live {
            return Callbacks::new();
        }
        let paint = self.paint;
        let last = Mutex::new(None::<Instant>);
        Callbacks::new().observe(move |p: &Progress| {
            let now = Instant::now();
            {
                let Ok(mut last) = last.lock() else { return };
                if !should_draw(*last, now, p.event) {
                    return;
                }
                *last = Some(now);
            }
            let line = live_line(p, show_objective, paint);
            // Auto-wrap off while drawing: a line wider than the terminal is clipped, not wrapped
            // onto a second line the next redraw could not clear.
            let mut out = std::io::stdout().lock();
            let _ = write!(out, "\r\x1b[2K\x1b[?7l{line}\x1b[?7h");
            let _ = out.flush();
        })
    }

    /// The solve finished. `method` names what ran ("dual simplex", …); `total` is the wall from
    /// the start of presolve to the end of postsolve.
    pub(crate) fn solved(&self, sol: &Solution, method: &str, solve: Duration, total: Duration) {
        let status = status_word(sol.status);
        if !self.pretty {
            // `Iteration limit` is the wire status for four different endings — the iteration
            // cap, the wall deadline, an unrepairable singular basis, and the early-abandon. The
            // status line names WHICH, so a numerical give-up is never read as a spent budget.
            // The wire status itself is unchanged (einheit-py documents exactly four values and
            // the harness buckets on it).
            if sol.status == Status::IterationLimit {
                println!("Model status: {status} ({})", sol.stop_reason.describe());
            } else {
                println!("Model status: {status}");
            }
            if sol.status == Status::Optimal {
                println!("Objective value: {:.12}", sol.objective);
            }
            println!("Simplex iterations: {}", sol.iters);
            return;
        }
        if self.live {
            // Clear the live status line; the solve row takes its place.
            print!("\r\x1b[2K");
        }
        let p = self.paint;
        let iterations = format!("{} iterations", count(sol.iters));
        self.row(
            "Solve",
            &format!("{method} {} {iterations}", p.dim("·")),
            &time(solve),
        );
        println!();
        let mark = match sol.status {
            Status::Optimal => p.green(&format!("✔ {status}")),
            Status::Infeasible | Status::Unbounded => p.yellow(&format!("■ {status}")),
            Status::IterationLimit => p.red(&format!("✘ {status}")),
        };
        let detail = match sol.status {
            Status::Optimal => format!("objective {}", p.bold(&format!("{:.12}", sol.objective))),
            Status::IterationLimit => sol.stop_reason.describe().trim().to_string(),
            Status::Infeasible => "no point satisfies every constraint".to_string(),
            Status::Unbounded => "the objective improves without bound".to_string(),
        };
        println!("  {mark}  {detail}");
        let indent = visible_width(&mark) + 4;
        println!("{:indent$}{}", "", p.dim(&format!("total {}", time(total))));
    }

    /// One aligned line: a label, what happened, and how long it took.
    fn row(&self, label: &str, what: &str, took: &str) {
        let p = self.paint;
        let pad = WHAT_WIDTH.saturating_sub(visible_width(what));
        println!(
            "  {}  {what}{:pad$}  {}",
            p.cyan(&format!("{label:<LABEL_WIDTH$}")),
            "",
            p.dim(took)
        );
    }
}

const LABEL_WIDTH: usize = 9;
const WHAT_WIDTH: usize = 44;

/// The live line's shortest redraw interval.
const REDRAW: Duration = Duration::from_millis(100);

/// Whether a progress report is drawn: always at the end of a phase, otherwise once the last draw
/// is at least [`REDRAW`] old. A solve reports at each refactorization, which on a fast model is
/// more often than a terminal can usefully show.
fn should_draw(last: Option<Instant>, now: Instant, event: ProgressEvent) -> bool {
    event == ProgressEvent::PhaseEnd || last.is_none_or(|t| now.duration_since(t) >= REDRAW)
}

/// The live status line: the phase, the pivots so far, the objective (when it is the model's) and
/// the infeasibility the phase is driving to zero, and the time since the simplex started.
fn live_line(p: &Progress, show_objective: bool, paint: Paint) -> String {
    // A primal phase 1 and a dual phase 2 remove primal infeasibility; the other phases remove
    // dual infeasibility.
    let infeasibility = match p.phase {
        ProgressPhase::PrimalPhase1 | ProgressPhase::DualPhase2 => p.primal_infeasibility,
        _ => p.dual_infeasibility,
    };
    let sep = paint.dim("·");
    let mut what = format!("{} {sep} {} it", p.phase.label(), count(p.iters));
    if show_objective {
        let _ = write!(what, " {sep} obj {}", number(p.objective));
    }
    let _ = write!(what, " {sep} inf {}", number(infeasibility));
    format!(
        "  {}  {what}  {}",
        paint.cyan(&format!("{:<LABEL_WIDTH$}", "Solve")),
        paint.dim(&time(p.elapsed))
    )
}

/// A progress quantity at a readable precision, or `-` for one the running loop does not track.
fn number(x: f64) -> String {
    if x.is_nan() {
        "-".to_string()
    } else if x == 0.0 {
        "0".to_string()
    } else if (1e-3..1e7).contains(&x.abs()) {
        // Six significant digits.
        let decimals = (5 - x.abs().log10().floor() as i32).max(0) as usize;
        format!("{x:.decimals$}")
    } else {
        format!("{x:.3e}")
    }
}

fn status_word(status: Status) -> &'static str {
    match status {
        Status::Optimal => "Optimal",
        Status::Infeasible => "Infeasible",
        Status::Unbounded => "Unbounded",
        Status::IterationLimit => "Iteration limit",
    }
}

/// The width a string takes on screen, ignoring ANSI escapes.
fn visible_width(s: &str) -> usize {
    let mut width = 0;
    let mut in_escape = false;
    for c in s.chars() {
        match (in_escape, c) {
            (false, '\x1b') => in_escape = true,
            (true, 'm') => in_escape = false,
            (true, _) => {}
            (false, _) => width += 1,
        }
    }
    width
}

/// `12345678` → `12,345,678`.
pub(crate) fn count(n: impl Into<u64>) -> String {
    let digits = n.into().to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn size(rows: usize, cols: usize, nnz: usize) -> String {
    format!(
        "{} rows   {} columns   {} nonzeros",
        count(rows as u64),
        count(cols as u64),
        count(nnz as u64)
    )
}

/// A duration at the precision a person reads: `0.4 ms`, `12.3 ms`, `1.24 s`, `2m 05s`.
pub(crate) fn time(d: Duration) -> String {
    let secs = d.as_secs_f64();
    if secs < 1e-3 {
        format!("{:.2} ms", secs * 1e3)
    } else if secs < 1.0 {
        format!("{:.1} ms", secs * 1e3)
    } else if secs < 60.0 {
        format!("{secs:.2} s")
    } else {
        let whole = d.as_secs();
        format!("{}m {:02}s", whole / 60, whole % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_group_thousands() {
        assert_eq!(count(0u64), "0");
        assert_eq!(count(999u64), "999");
        assert_eq!(count(1000u64), "1,000");
        assert_eq!(count(12_345_678u64), "12,345,678");
    }

    #[test]
    fn times_read_at_a_useful_precision() {
        assert_eq!(time(Duration::from_micros(250)), "0.25 ms");
        assert_eq!(time(Duration::from_micros(12_340)), "12.3 ms");
        assert_eq!(time(Duration::from_millis(1_240)), "1.24 s");
        assert_eq!(time(Duration::from_secs(125)), "2m 05s");
    }

    fn report(phase: ProgressPhase, event: ProgressEvent) -> Progress {
        Progress {
            phase,
            event,
            iters: 12_345,
            objective: -464.753_142_857,
            primal_infeasibility: 0.25,
            dual_infeasibility: f64::NAN,
            elapsed: Duration::from_millis(1_240),
        }
    }

    #[test]
    fn a_phase_end_is_always_drawn_and_a_refactorization_at_most_every_redraw() {
        let t = Instant::now();
        assert!(should_draw(None, t, ProgressEvent::Refactorization));
        let soon = t + Duration::from_millis(10);
        assert!(!should_draw(Some(t), soon, ProgressEvent::Refactorization));
        assert!(should_draw(Some(t), soon, ProgressEvent::PhaseEnd));
        assert!(should_draw(
            Some(t),
            t + REDRAW,
            ProgressEvent::Refactorization
        ));
    }

    #[test]
    fn the_live_line_shows_the_quantity_the_phase_drives_to_zero() {
        let plain = Paint { on: false };
        let dual2 = live_line(
            &report(ProgressPhase::DualPhase2, ProgressEvent::PhaseEnd),
            true,
            plain,
        );
        assert!(dual2.contains("dual phase 2 · 12,345 it"), "{dual2}");
        assert!(dual2.contains("obj -464.753"), "{dual2}");
        assert!(dual2.contains("inf 0.250000"), "{dual2}");
        assert!(dual2.ends_with("1.24 s"), "{dual2}");
        // A primal phase 2 reads the dual infeasibility, which this report does not track.
        let primal2 = live_line(
            &report(ProgressPhase::PrimalPhase2, ProgressEvent::PhaseEnd),
            true,
            plain,
        );
        assert!(primal2.contains("inf -"), "{primal2}");
        // On the LP dual the objective is the dual form's, so it is left out.
        let dualized = live_line(
            &report(ProgressPhase::DualPhase2, ProgressEvent::PhaseEnd),
            false,
            plain,
        );
        assert!(!dualized.contains("obj"), "{dualized}");
    }

    #[test]
    fn numbers_read_at_a_useful_precision() {
        assert_eq!(number(f64::NAN), "-");
        assert_eq!(number(0.0), "0");
        assert_eq!(number(0.25), "0.250000");
        assert_eq!(number(-464.753_142_857), "-464.753");
        assert_eq!(number(1_463_045.904_674), "1463046");
        assert_eq!(number(3.4e-8), "3.400e-8");
        assert_eq!(number(-1.5e12), "-1.500e12");
    }

    /// The live line is drawn only in the pretty form on a terminal that can clear a line;
    /// everywhere else the solve runs with no callbacks at all.
    #[test]
    fn an_observer_is_set_only_for_a_pretty_solve_on_a_terminal() {
        let hook = |mode, terminal, dumb| {
            !Reporter::for_terminal(mode, terminal, dumb, false)
                .callbacks(true)
                .is_empty()
        };
        assert!(hook(DisplayMode::Auto, true, false));
        assert!(hook(DisplayMode::Pretty, true, false));
        assert!(!hook(DisplayMode::Pretty, false, false), "a pipe");
        assert!(!hook(DisplayMode::Auto, false, false), "a pipe");
        assert!(!hook(DisplayMode::Plain, true, false), "the plain report");
        assert!(!hook(DisplayMode::Auto, true, true), "TERM=dumb");
    }

    /// `--color` decides the paint once the form is pretty, whatever stdout is; the plain report
    /// is never painted.
    #[test]
    fn colour_follows_the_choice_not_the_terminal() {
        let on = |mode, terminal, color| {
            Reporter::for_terminal(mode, terminal, false, color)
                .paint
                .on
        };
        assert!(
            on(DisplayMode::Pretty, false, true),
            "--color always into a pipe"
        );
        assert!(
            !on(DisplayMode::Pretty, true, false),
            "--color never on a terminal"
        );
        assert!(!on(DisplayMode::Plain, true, true), "the plain report");
    }

    #[test]
    fn escapes_take_no_width() {
        assert_eq!(visible_width("\x1b[1;32mOptimal\x1b[0m"), 7);
    }
}
