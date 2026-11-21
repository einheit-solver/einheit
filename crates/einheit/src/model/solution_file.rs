//! `--solution-file PATH` — the solve's result written to a file.
//!
//! Two formats, chosen by `--solution-format` or by the path's extension:
//!
//! - **`.sol` text** (the default): a `#` comment header naming the status and objective, then one
//!   `name value` line per column. It is the plain format most solvers read and write, and the one
//!   a solution checker parses.
//!
//!   ```text
//!   # Solution for AFIRO, written by einheit 0.4.0
//!   # Model status: Optimal
//!   # Objective value = -464.7531428571428
//!   X01 80
//!   X02 25.5
//!   ```
//!
//! - **JSON**: one object with the status, the objective, the iteration count, the column values
//!   and the row activities (`A x`, in the model's own row order), all keyed by name, and for an
//!   optimal LP solve the row duals and the column reduced costs in the model's objective sense
//!   (`null` otherwise). Under presolve they are recovered on the model as given, since postsolve
//!   lifts the point only.
//!
//!   ```json
//!   {"solver": "einheit 0.4.0", "model": "AFIRO", "status": "Optimal",
//!    "objective": -464.7531428571428, "iterations": 3,
//!    "columns": {"X01": 80, "X02": 25.5, …}, "rows": {"R09": 0, "R10": 0, …}}
//!   ```
//!
//! **Values are written only when the solve has a solution.** An LP solve has one only when it is
//! optimal: the point a limit-stopped LP solve holds is an unfinished iterate, and when presolve
//! ran it is not even in the model's own coordinates. A MIP solve has one whenever it found an
//! incumbent, whatever stopped it (a limit, Ctrl-C), because every incumbent is verified feasible
//! on the original model. The status is always written, so a script can tell a solve that ended
//! without a solution from one that never ran; in JSON the values are `null`.

use std::fmt::Write as _;

use crate::lp::VERSION;
use crate::model::Model;

/// How `--solution-file` writes the solution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SolutionFormat {
    /// Chosen by the file's extension: `.json` is JSON, anything else is `.sol` text.
    #[default]
    Auto,
    /// One `name value` line per column under a `#` comment header.
    Sol,
    /// One JSON object: status, objective, column values and row activities.
    Json,
}

/// What a solution file reports about one solve.
pub(crate) struct Report<'a> {
    /// The status as the solve's report prints it (`Optimal` for an LP, `timelimit` for a MIP).
    pub(crate) status: &'a str,
    pub(crate) objective: f64,
    /// Simplex iterations: the LP solve's, or a MIP search's over all its LPs.
    pub(crate) iterations: u64,
    /// The primal point in the model's own column space — `Some` only when the solve has a
    /// solution (see the module docs).
    pub(crate) x: Option<&'a [f64]>,
    /// The row duals and the column reduced costs in the model's objective sense, for an optimal
    /// LP solve; `None` for a MIP and for a solve without them. Written to JSON only.
    pub(crate) duals: Option<(&'a [f64], &'a [f64])>,
}

/// The format a `--solution-format` of `format` means for `path`.
pub(crate) fn resolve(format: SolutionFormat, path: &str) -> SolutionFormat {
    match format {
        SolutionFormat::Auto
            if std::path::Path::new(path)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json")) =>
        {
            SolutionFormat::Json
        }
        SolutionFormat::Auto => SolutionFormat::Sol,
        explicit => explicit,
    }
}

/// Render the solution file's contents.
pub(crate) fn render(format: SolutionFormat, lp: &Model, report: &Report<'_>) -> String {
    match format {
        SolutionFormat::Json => json(lp, report),
        SolutionFormat::Sol | SolutionFormat::Auto => sol(lp, report),
    }
}

fn sol(lp: &Model, report: &Report<'_>) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Solution for {}, written by einheit {VERSION}",
        display_name(lp)
    );
    let _ = writeln!(out, "# Model status: {}", report.status);
    if let Some(x) = report.x {
        let _ = writeln!(out, "# Objective value = {}", report.objective);
        for (name, v) in lp.col_names.iter().zip(x) {
            let _ = writeln!(out, "{name} {v}");
        }
    }
    out
}

fn json(lp: &Model, report: &Report<'_>) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\n  \"solver\": \"einheit {VERSION}\",\n  \"model\": "
    );
    string(&mut out, &lp.name);
    out.push_str(",\n  \"status\": ");
    string(&mut out, report.status);
    out.push_str(",\n  \"objective\": ");
    match report.x {
        Some(_) => number(&mut out, report.objective),
        None => out.push_str("null"),
    }
    let _ = write!(out, ",\n  \"iterations\": {}", report.iterations);
    out.push_str(",\n  \"columns\": ");
    match report.x {
        Some(x) => object(&mut out, &lp.col_names, x),
        None => out.push_str("null"),
    }
    out.push_str(",\n  \"rows\": ");
    match report.x {
        Some(x) => object(&mut out, &lp.row_names, &row_activities(lp, x)),
        None => out.push_str("null"),
    }
    out.push_str(",\n  \"duals\": ");
    match report.duals {
        Some((rows, _)) => object(&mut out, &lp.row_names, rows),
        None => out.push_str("null"),
    }
    out.push_str(",\n  \"reduced_costs\": ");
    match report.duals {
        Some((_, cols)) => object(&mut out, &lp.col_names, cols),
        None => out.push_str("null"),
    }
    out.push_str("\n}\n");
    out
}

fn display_name(lp: &Model) -> &str {
    if lp.name.is_empty() {
        "the model"
    } else {
        &lp.name
    }
}

/// `A x`, one entry per row, accumulated down the model's columns.
fn row_activities(lp: &Model, x: &[f64]) -> Vec<f64> {
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &xj) in x.iter().enumerate().take(lp.num_cols()) {
        if xj == 0.0 {
            continue;
        }
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * xj;
        }
    }
    act
}

/// A `{"name": value, …}` object, one entry per line.
fn object(out: &mut String, names: &[String], values: &[f64]) {
    out.push('{');
    for (i, (name, &v)) in names.iter().zip(values).enumerate() {
        out.push_str(if i == 0 { "\n    " } else { ",\n    " });
        string(out, name);
        out.push_str(": ");
        number(out, v);
    }
    out.push_str(if names.is_empty() { "}" } else { "\n  }" });
}

/// A JSON number. JSON has no NaN or infinity, so those are written as `null`.
fn number(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

/// A JSON string literal, escaped.
fn string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::mps;

    /// min x + 2y  s.t.  c1: x + y <= 4,  c2: x - y >= -2,  0 <= x, y <= 3.
    const MPS: &str = "\
NAME demo
ROWS
 N obj
 L c1
 G c2
COLUMNS
 x obj 1 c1 1
 x c2 1
 y obj 2 c1 1
 y c2 -1
RHS
 rhs c1 4 c2 -2
BOUNDS
 UP bnd x 3
 UP bnd y 3
ENDATA
";

    fn report(x: Option<&[f64]>) -> Report<'_> {
        Report {
            status: if x.is_some() { "Optimal" } else { "Infeasible" },
            objective: 7.0,
            iterations: 3,
            x,
            duals: None,
        }
    }

    #[test]
    fn the_extension_picks_the_format() {
        assert_eq!(
            resolve(SolutionFormat::Auto, "out.json"),
            SolutionFormat::Json
        );
        assert_eq!(
            resolve(SolutionFormat::Auto, "out.JSON"),
            SolutionFormat::Json
        );
        assert_eq!(
            resolve(SolutionFormat::Auto, "out.sol"),
            SolutionFormat::Sol
        );
        assert_eq!(resolve(SolutionFormat::Auto, "out"), SolutionFormat::Sol);
        assert_eq!(
            resolve(SolutionFormat::Sol, "out.json"),
            SolutionFormat::Sol
        );
    }

    #[test]
    fn sol_lists_every_column_by_name() {
        let lp = mps::parse_mps(MPS).unwrap();
        let text = render(SolutionFormat::Sol, &lp, &report(Some(&[1.0, 3.0])));
        assert!(text.contains("# Model status: Optimal\n"), "{text}");
        assert!(text.contains("# Objective value = 7\n"), "{text}");
        assert!(text.ends_with("x 1\ny 3\n"), "{text}");
    }

    /// The JSON carries the row activities `A x`: c1 = x + y, c2 = x - y.
    #[test]
    fn json_carries_columns_and_row_activities() {
        let lp = mps::parse_mps(MPS).unwrap();
        let text = render(SolutionFormat::Json, &lp, &report(Some(&[1.0, 3.0])));
        assert!(text.contains("\"objective\": 7,"), "{text}");
        assert!(text.contains("\"x\": 1,\n    \"y\": 3"), "{text}");
        assert!(text.contains("\"c1\": 4,\n    \"c2\": -2"), "{text}");
    }

    #[test]
    fn json_carries_the_duals_when_the_solve_has_them() {
        let lp = mps::parse_mps(MPS).unwrap();
        let mut r = report(Some(&[1.0, 3.0]));
        r.duals = Some((&[0.0, -0.5], &[1.0, 2.5]));
        let text = render(SolutionFormat::Json, &lp, &r);
        assert!(
            text.contains("\"duals\": {\n    \"c1\": 0,\n    \"c2\": -0.5"),
            "{text}"
        );
        assert!(
            text.contains("\"reduced_costs\": {\n    \"x\": 1,\n    \"y\": 2.5"),
            "{text}"
        );
        let text = render(SolutionFormat::Json, &lp, &report(Some(&[1.0, 3.0])));
        assert!(text.contains("\"duals\": null"), "{text}");
        // The `.sol` text format stays primal-only.
        let text = render(SolutionFormat::Sol, &lp, &r);
        assert!(!text.contains("0.5"), "{text}");
    }

    #[test]
    fn a_solve_without_a_solution_writes_no_values() {
        let lp = mps::parse_mps(MPS).unwrap();
        let text = render(SolutionFormat::Sol, &lp, &report(None));
        assert!(text.contains("# Model status: Infeasible"), "{text}");
        assert!(
            !text.contains("Objective") && !text.contains("\nx "),
            "{text}"
        );
        let text = render(SolutionFormat::Json, &lp, &report(None));
        assert!(text.contains("\"objective\": null"), "{text}");
        assert!(text.contains("\"columns\": null"), "{text}");
    }

    #[test]
    fn json_strings_are_escaped_and_non_finite_numbers_are_null() {
        let mut out = String::new();
        string(&mut out, "a\"b\\c\u{1}");
        assert_eq!(out, r#""a\"b\\c\u0001""#);
        let mut out = String::new();
        number(&mut out, f64::NAN);
        assert_eq!(out, "null");
    }
}
