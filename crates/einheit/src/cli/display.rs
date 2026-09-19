//! How a solve is shown: the HiGHS-style report, or a readable summary on a terminal.
//!
//! **Plain** is the report the benchmark harness parses — `Running einheit-lp <version>`,
//! `Model status:`, `Objective value:`, `Simplex iterations:` — byte for byte as it has always
//! been. **Pretty** is for a person at a terminal: the model's size, each phase with its time, and
//! the result, with colour when the terminal takes it.
//!
//! `--display auto` (the default) picks pretty when stdout is a terminal and plain otherwise, so a
//! script, a pipe or the harness always gets the plain report. `--display plain` and
//! `--display pretty` force one. Colour follows the terminal: it is off when stdout is not a
//! terminal, when `NO_COLOR` is set, or when `TERM=dumb`.
//!
//! The machine blocks — `sol.*`, `fp.*`, `stats.*`, `dive.*` — are printed after either form,
//! unchanged.

use std::io::IsTerminal as _;
use std::time::Duration;

use einheit_lp::VERSION;
use einheit_lp::model::Lp;
use einheit_lp::solution::{Solution, Status};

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
}

impl Reporter {
    pub(crate) fn new(mode: DisplayMode) -> Self {
        let terminal = std::io::stdout().is_terminal();
        let pretty = match mode {
            DisplayMode::Auto => terminal,
            DisplayMode::Plain => false,
            DisplayMode::Pretty => true,
        };
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty())
            || std::env::var_os("TERM").is_some_and(|v| v == "dumb");
        Self {
            pretty,
            paint: Paint {
                on: pretty && terminal && !no_color,
            },
        }
    }

    /// The model is read.
    pub(crate) fn loaded(&self, path: &str, lp: &Lp, read: Duration) {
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
    pub(crate) fn presolved(&self, reduced: &Lp, took: Duration) {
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

    #[test]
    fn escapes_take_no_width() {
        assert_eq!(visible_width("\x1b[1;32mOptimal\x1b[0m"), 7);
    }
}
