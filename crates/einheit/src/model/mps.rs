//! MPS parser: read an MPS file into a [`Model`].
//!
//! MPS is the format MIPLIB and Netlib ship in (REQ-MODEL-04 (Parse MPS (the format MIPLIB ships in) and, ideally, LP format.)). We accept the common fixed/free
//! hybrid: section headers (`NAME ROWS COLUMNS RHS RANGES BOUNDS ENDATA`), row senses
//! `N L G E`, bound types `UP LO FX FR MI PL BV` (plus the integer variants `UI LI`), and ranged
//! rows. The objective is the first `N` row; extra `N` rows (free rows) are ignored.
//!
//! **Two record layouts, chosen by [`MpsFormat`], because no single rule reads both**:
//!
//! * [`MpsFormat::Free`] splits each record on ASCII whitespace. This is what modern exporters
//!   (MIPLIB, HiGHS, Gurobi) write, and it tolerates records that ignore column alignment
//!   entirely — but it cannot represent a name containing a blank, and it cannot tell an omitted
//!   optional field from a present one.
//! * [`MpsFormat::Fixed`] reads the classic column positions (field 1 at columns 2–3, then names
//!   at 5–12 / 15–22 / 40–47 and values at 25–36 / 50–61). This is what the Netlib set uses, and
//!   it is the only way to read the two things free-form loses: **names containing blanks**
//!   (`forplan`'s rows are called `DEDO3 1R`) and an **omitted bound-set name**, where free-form
//!   silently shifts every field left and reads the *value* as the column name.
//! * [`MpsFormat::Auto`] (the default) parses free-form and retries fixed-column on failure.
//!
//! There is deliberately no attempt to guess a single universal rule: some files parse only as
//! free-form and some only as fixed-column, so the layout is a **parameter** (`--mps-format` on the
//! CLI), with `Auto` as a convenience rather than a claim to have solved it.
//!
//! **Integrality is captured**: a column inside a `MARKER INTORG/INTEND`
//! block, or one given a `BV`/`UI`/`LI` bound, is recorded in [`Model::col_type`] as
//! [`Integer`](VarType::Integer) (or [`Binary`](VarType::Binary) for `BV`); the branch-and-bound
//! layer is the sole consumer of `col_type` (REQ-MODEL-02 (Continuous, integer, and binary variables, each with lower/upper bounds (including infinities and fixed values).)).
//!
//! **A marker integer with no `BOUNDS` record is binary, `[0, 1]`.** That is the MPS convention
//! the MIPLIB instances are published under, and the one SCIP and HiGHS read: MIPLIB 2017 lists
//! `neos-2626858-aoos` as infeasible, and it is infeasible only when its 17 unbounded marker
//! integers are binary. Any bound record for such a column switches it to the ordinary `[0, +∞)`
//! default before the record applies, so `LO 3` gives `[3, +∞)` and `PL` gives `[0, +∞)`. Every
//! other bound is unchanged by integrality.
//!
//! Implemented by `math-engineer` (milestone 1). See
//! `File formats — How Einheit reads a problem off disk into the in-memory problem model — the front door of the pipeline, and a prerequisite for benchmarking against standard instances.` and `Models — What problems Einheit accepts and in what form. Scoped tight for v1 — breadth is a later bet.`.

use std::collections::HashMap;

use crate::model::indicator::{Indicator, IndicatorModel};
use crate::model::model::{Model, Sense, VarType};

/// A problem with the MPS input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MpsError {
    /// Human-readable description of what went wrong.
    pub message: String,
    /// 1-based source line, if known.
    pub line: Option<usize>,
}

impl MpsError {
    fn at(line: usize, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            line: Some(line),
        }
    }

    fn bare(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            line: None,
        }
    }
}

impl std::fmt::Display for MpsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.line {
            Some(n) => write!(f, "MPS parse error (line {n}): {}", self.message),
            None => write!(f, "MPS parse error: {}", self.message),
        }
    }
}

impl std::error::Error for MpsError {}

/// Which section of the file the reader is currently inside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    /// Before any section header (only `NAME` is expected here).
    Top,
    /// Inside an `OBJSENSE` block, expecting a `MAXIMIZE`/`MINIMIZE` data line.
    ObjSense,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
    /// Inside an `INDICATORS` block: `IF <row> <binary column> <0|1>` records.
    Indicators,
}

/// The message [`parse_mps`] refuses an `INDICATORS` section with. A caller that can solve
/// indicator constraints reads the file with [`parse_mps_model`] instead; the CLI matches this text
/// to route such a file to the MIP search.
pub const INDICATORS_NEED_A_MODEL: &str = "the file has an INDICATORS section: indicator \
     constraints are not linear rows, so the MIP search reads them (`einheit mip`, or \
     `parse_mps_model` in the library)";

/// The sense of a constraint row, before RHS/RANGES turn it into a `[lower, upper]` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowSense {
    /// `L`: `Ax ≤ rhs`.
    Le,
    /// `G`: `Ax ≥ rhs`.
    Ge,
    /// `E`: `Ax = rhs`.
    Eq,
}

/// One constraint row accumulated during parsing (the objective row is tracked separately).
struct RowData {
    name: String,
    sense: RowSense,
    /// RHS value (defaults to 0 when the row is absent from the `RHS` section).
    rhs: f64,
    /// Range value from the `RANGES` section, if any.
    range: Option<f64>,
}

/// One variable column accumulated during parsing.
struct ColData {
    name: String,
    /// Objective coefficient (coefficient in the objective `N` row).
    obj: f64,
    /// Sparse `(row, value)` entries against constraint rows, in insertion order.
    entries: Vec<(usize, f64)>,
    /// Lower bound; `None` until the `BOUNDS` section overrides the default.
    lower: Option<f64>,
    /// Upper bound; `None` until the `BOUNDS` section overrides the default.
    upper: Option<f64>,
    /// True once a `BOUNDS` record has touched this column. A marker integer that no record
    /// touches is binary (see [`col_bounds`]).
    bounded: bool,
    /// Declared integrality: [`Continuous`](VarType::Continuous) unless an `INTORG`/`INTEND`
    /// block or a `BV`/`UI`/`LI` bound marks it. `BV` is [`Binary`](VarType::Binary); the rest are
    /// [`Integer`](VarType::Integer).
    var_type: VarType,
}

impl ColData {
    /// Raise the declared integrality to at least [`Integer`](VarType::Integer). A column already
    /// marked [`Binary`](VarType::Binary) (the stronger, `[0,1]` type) is left untouched.
    fn mark_integer(&mut self) {
        if matches!(self.var_type, VarType::Continuous) {
            self.var_type = VarType::Integer;
        }
    }
}

/// Which record layout to read. See the module docs — this is a parameter, not a guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MpsFormat {
    /// Split every record on ASCII whitespace. Modern exporters (MIPLIB, HiGHS) write this.
    Free,
    /// Read the classic fixed column positions. The Netlib set needs this.
    Fixed,
    /// Try [`Free`](MpsFormat::Free), then [`Fixed`](MpsFormat::Fixed) if it fails.
    #[default]
    Auto,
}

/// Parse the text of an MPS file into a [`Model`], choosing the record layout automatically
/// ([`MpsFormat::Auto`]). Use [`parse_mps_with`] to pin the layout.
///
/// The model is returned in [`Sense::Minimize`] by default (the Netlib/MIPLIB convention). An
/// `OBJSENSE` section overrides it: both the bare-header-then-data-line form and the inline
/// `OBJSENSE MAXIMIZE` form are accepted, with `MAX`/`MIN` as aliases of `MAXIMIZE`/`MINIMIZE`
/// (all case-insensitive). The objective `N` row is read as-is; the objective constant is the
/// **negated** RHS of the objective row, matching the standard MPS reading `obj = cᵀx − rhs_obj`.
///
/// # Errors
/// Returns [`MpsError`] if the file is malformed (unknown section, bad numeric field, reference
/// to an undeclared row/column, …).
pub fn parse_mps(text: &str) -> Result<Model, MpsError> {
    parse_mps_with(text, MpsFormat::Auto)
}

/// Parse MPS text under an explicit record layout.
///
/// `Auto` prefers free-form and falls back to fixed-column. The preference matters: a fixed-column
/// read of a free-form file mis-slices names rather than failing, so trying free-form first means
/// the fallback only ever runs on input free-form has already rejected.
pub fn parse_mps_with(text: &str, format: MpsFormat) -> Result<Model, MpsError> {
    match format {
        MpsFormat::Free | MpsFormat::Fixed => parse_one_pass(text, format),
        MpsFormat::Auto => match parse_one_pass(text, MpsFormat::Free) {
            Ok(lp) => Ok(lp),
            Err(free_err) => parse_one_pass(text, MpsFormat::Fixed).map_err(|fixed_err| {
                // Report BOTH: with `Auto` the caller does not know which layout was expected, and
                // a lone fixed-column complaint about a free-form file misdirects the reader.
                MpsError {
                    message: format!(
                        "neither record layout parsed this file. \
                         free-form: {free_err}; fixed-column: {fixed_err}"
                    ),
                    line: None,
                }
            }),
        },
    }
}

fn parse_one_pass(text: &str, format: MpsFormat) -> Result<Model, MpsError> {
    read_one_pass(text, format)?.finish()
}

fn read_one_pass(text: &str, format: MpsFormat) -> Result<Parser, MpsError> {
    let mut p = Parser::new(format);
    for (idx, raw_line) in text.lines().enumerate() {
        p.line_no = idx + 1;
        p.feed(raw_line)?;
    }
    Ok(p)
}

/// Parse MPS text into an [`IndicatorModel`]: the [`Model`] and the indicator constraints of an `INDICATORS`
/// section (CPLEX's extension, which MIPLIB 2017 uses). Each record `IF <row> <column> <value>`
/// makes the named row hold only where the binary column takes `value` (`0` or `1`); the row is
/// moved out of the `Model` into the model's indicators. A file without the section reads as
/// [`parse_mps`] reads it, with no indicators. The record layout is chosen as [`parse_mps`]
/// chooses it.
///
/// # Errors
/// As [`parse_mps`], and an `INDICATORS` record that names an unknown row or column, a value other
/// than `0` or `1`, or a row named twice.
pub fn parse_mps_model(text: &str) -> Result<IndicatorModel, MpsError> {
    parse_mps_model_with(text, MpsFormat::Auto)
}

/// [`parse_mps_model`] under an explicit record layout.
///
/// # Errors
/// As [`parse_mps_model`].
pub fn parse_mps_model_with(text: &str, format: MpsFormat) -> Result<IndicatorModel, MpsError> {
    match format {
        MpsFormat::Free | MpsFormat::Fixed => read_one_pass(text, format)?.finish_model(),
        MpsFormat::Auto => match read_one_pass(text, MpsFormat::Free) {
            Ok(p) => p.finish_model(),
            Err(free_err) => read_one_pass(text, MpsFormat::Fixed)
                .map_err(|fixed_err| MpsError {
                    message: format!(
                        "neither record layout parsed this file. \
                         free-form: {free_err}; fixed-column: {fixed_err}"
                    ),
                    line: None,
                })?
                .finish_model(),
        },
    }
}

/// Field boundaries of the classic fixed-column MPS record, as 0-indexed `start..end` byte ranges.
///
/// The standard puts field 1 in columns 2–3, names in 5–12 / 15–22 / 40–47, and values in
/// 25–36 / 50–61. Each field here runs to the *start of the next* rather than to its nominal end,
/// so a writer that widens the value fields (netlib's own `emps` emits 15-wide values) still reads
/// correctly; the content is trimmed either way.
const FIXED_FIELDS: [(usize, usize); 6] = [
    (1, 3),           // field 1 — row sense / bound type
    (4, 12),          // field 2 — name (row, column, or set)
    (14, 22),         // field 3 — name
    (24, 39),         // field 4 — value
    (39, 47),         // field 5 — name
    (49, usize::MAX), // field 6 — value (to end of record)
];

/// Slice one record into its fixed-column fields.
///
/// Interior blanks are preserved as empty tokens so **position survives**: that is the whole point
/// on a BOUNDS record whose optional set name is omitted, where dropping the gap would leave
/// `["UP", "P1AG", "1."]` — indistinguishable from a set name with no value, and exactly the
/// mis-read free-form makes. Trailing blanks are dropped, and a leading blank field 1 is dropped
/// (COLUMNS/RHS/RANGES records have no field 1) so the token vector matches what the section
/// handlers already expect.
fn tokenize_fixed(line: &str) -> Vec<&str> {
    // `'MARKER'` records are quoted free-form annotations, not column-aligned data; exporters place
    // them wherever they like, so they are read by whitespace in both layouts.
    if line.contains("MARKER") {
        return line.split_whitespace().collect();
    }
    let mut fields: Vec<&str> = FIXED_FIELDS
        .iter()
        .map(|&(a, b)| {
            let n = line.len();
            if a >= n { "" } else { line[a..b.min(n)].trim() }
        })
        .collect();
    while fields.last().is_some_and(|f| f.is_empty()) {
        fields.pop();
    }
    if fields.first().is_some_and(|f| f.is_empty()) {
        fields.remove(0);
    }
    fields
}

/// Mutable parsing state threaded through the file line by line.
struct Parser {
    line_no: usize,
    section: Section,
    name: String,

    /// Optimization sense, set by an `OBJSENSE` section/inline keyword (default minimize).
    sense: Sense,

    /// Name of the objective `N` row (the first `N` row seen).
    obj_row: Option<String>,
    /// Objective constant (negated RHS of the objective row).
    obj_offset: f64,

    /// Constraint rows in declaration order.
    rows: Vec<RowData>,
    /// Row name → index into `rows`.
    row_index: HashMap<String, usize>,
    /// Free `N` rows other than the objective — recorded so references resolve but discarded.
    free_rows: std::collections::HashSet<String>,

    /// Columns in first-seen order.
    cols: Vec<ColData>,
    /// Column name → index into `cols`.
    col_index: HashMap<String, usize>,
    /// The most recently extended column (COLUMNS records often omit re-declaring the name).
    last_col: Option<usize>,

    /// Whether we are inside an `INTORG`/`INTEND` integer marker block.
    in_integer_block: bool,

    /// `INDICATORS` records in file order: `(row, binary column, active value)`.
    indicators: Vec<(usize, usize, bool)>,

    /// The record layout this pass reads. Never `Auto` — `parse_mps_with` resolves that.
    format: MpsFormat,
}

impl Parser {
    fn new(format: MpsFormat) -> Self {
        Self {
            format,
            line_no: 0,
            section: Section::Top,
            name: String::new(),
            sense: Sense::Minimize,
            obj_row: None,
            obj_offset: 0.0,
            rows: Vec::new(),
            row_index: HashMap::new(),
            free_rows: std::collections::HashSet::new(),
            cols: Vec::new(),
            col_index: HashMap::new(),
            last_col: None,
            in_integer_block: false,
            indicators: Vec::new(),
        }
    }

    /// Process one physical line of the file.
    fn feed(&mut self, raw: &str) -> Result<(), MpsError> {
        // A comment line has `*` in column 1; blank lines are skipped. Only column 1 counts: a data
        // record may begin, after its indentation, with a name that starts with `*`. MIPLIB 2017's
        // `irish-electricity` names its right-hand-side vector `*RHS*`, and reading those records
        // as comments set every right-hand side to zero.
        let line = raw;
        if line.starts_with('*') {
            return Ok(());
        }
        if line.trim().is_empty() {
            return Ok(());
        }

        // A section header begins in column 1 (no leading whitespace); data records are indented.
        let is_header = !line.starts_with([' ', '\t']);
        if is_header {
            return self.feed_header(line);
        }

        let tokens: Vec<&str> = match self.format {
            MpsFormat::Fixed => tokenize_fixed(line),
            // `Auto` is resolved before a Parser is built, so it never reaches here.
            MpsFormat::Free | MpsFormat::Auto => line.split_whitespace().collect(),
        };
        if tokens.is_empty() {
            return Ok(());
        }
        match self.section {
            Section::Top => Err(MpsError::at(
                self.line_no,
                "data record before any section header",
            )),
            Section::ObjSense => self.feed_objsense(&tokens),
            Section::Rows => self.feed_row(&tokens),
            Section::Columns => self.feed_column(&tokens),
            Section::Rhs => self.feed_rhs(&tokens),
            Section::Ranges => self.feed_ranges(&tokens),
            Section::Bounds => self.feed_bounds(&tokens),
            Section::Indicators => self.feed_indicator(&tokens),
        }
    }

    /// An `INDICATORS` record: `IF <row> <binary column> <0|1>`.
    fn feed_indicator(&mut self, tokens: &[&str]) -> Result<(), MpsError> {
        let [kind, row, col, value] = tokens else {
            return Err(MpsError::at(
                self.line_no,
                "an INDICATORS record is `IF <row> <column> <0|1>`",
            ));
        };
        if !kind.eq_ignore_ascii_case("IF") {
            return Err(MpsError::at(
                self.line_no,
                format!("an INDICATORS record starts with `IF`, not `{kind}`"),
            ));
        }
        let Some(&r) = self.row_index.get(*row) else {
            return Err(MpsError::at(
                self.line_no,
                format!("INDICATORS names the undeclared row `{row}`"),
            ));
        };
        let Some(&c) = self.col_index.get(*col) else {
            return Err(MpsError::at(
                self.line_no,
                format!("INDICATORS names the undeclared column `{col}`"),
            ));
        };
        let active = match *value {
            "1" => true,
            "0" => false,
            other => {
                return Err(MpsError::at(
                    self.line_no,
                    format!("an indicator's value is 0 or 1, not `{other}`"),
                ));
            }
        };
        if self.indicators.iter().any(|&(seen, _, _)| seen == r) {
            return Err(MpsError::at(
                self.line_no,
                format!("the row `{row}` is named by two INDICATORS records"),
            ));
        }
        self.indicators.push((r, c, active));
        Ok(())
    }

    /// Handle a section-header line.
    fn feed_header(&mut self, line: &str) -> Result<(), MpsError> {
        let mut tokens = line.split_whitespace();
        let kw = tokens.next().unwrap_or("");
        match kw {
            "NAME" => {
                self.name = tokens.next().unwrap_or("").to_string();
                self.section = Section::Top;
            }
            "ROWS" => self.section = Section::Rows,
            "COLUMNS" => self.section = Section::Columns,
            "RHS" => self.section = Section::Rhs,
            "RANGES" => self.section = Section::Ranges,
            "BOUNDS" => self.section = Section::Bounds,
            "INDICATORS" => self.section = Section::Indicators,
            "OBJSENSE" => {
                // Two forms: inline `OBJSENSE MAXIMIZE` on the header line, or a bare `OBJSENSE`
                // header followed by an indented `MAXIMIZE`/`MINIMIZE` data line. Read the inline
                // keyword if present; otherwise enter the section and wait for the data line.
                match tokens.next() {
                    Some(word) => {
                        self.set_objsense(word)?;
                        self.section = Section::Top;
                    }
                    None => self.section = Section::ObjSense,
                }
            }
            "ENDATA" => self.section = Section::Top,
            other => {
                return Err(MpsError::at(
                    self.line_no,
                    format!("unknown section header `{other}`"),
                ));
            }
        }
        Ok(())
    }

    /// An `OBJSENSE` data line: a single `MAXIMIZE`/`MINIMIZE` (or `MAX`/`MIN`) keyword.
    fn feed_objsense(&mut self, tokens: &[&str]) -> Result<(), MpsError> {
        self.set_objsense(tokens[0])?;
        // OBJSENSE holds exactly one keyword; the next header ends the block.
        Ok(())
    }

    /// Set the optimization sense from an `OBJSENSE` keyword (case-insensitive).
    fn set_objsense(&mut self, word: &str) -> Result<(), MpsError> {
        match word.to_ascii_uppercase().as_str() {
            "MAX" | "MAXIMIZE" => self.sense = Sense::Maximize,
            "MIN" | "MINIMIZE" => self.sense = Sense::Minimize,
            other => {
                return Err(MpsError::at(
                    self.line_no,
                    format!("unknown OBJSENSE `{other}` (expected MAXIMIZE/MINIMIZE)"),
                ));
            }
        }
        Ok(())
    }

    /// A `ROWS` record: `<sense> <row-name>`.
    fn feed_row(&mut self, tokens: &[&str]) -> Result<(), MpsError> {
        if tokens.len() < 2 {
            return Err(MpsError::at(
                self.line_no,
                "ROWS record needs <sense> <name>",
            ));
        }
        let sense = tokens[0];
        let name = tokens[1].to_string();
        match sense {
            "N" => {
                // First N row is the objective; later N rows are free rows (ignored).
                if self.obj_row.is_none() {
                    self.obj_row = Some(name);
                } else {
                    self.free_rows.insert(name);
                }
            }
            "L" | "G" | "E" => {
                let row_sense = match sense {
                    "L" => RowSense::Le,
                    "G" => RowSense::Ge,
                    _ => RowSense::Eq,
                };
                if self.row_index.contains_key(&name) || self.free_rows.contains(&name) {
                    return Err(MpsError::at(
                        self.line_no,
                        format!("duplicate row name `{name}`"),
                    ));
                }
                let idx = self.rows.len();
                self.row_index.insert(name.clone(), idx);
                self.rows.push(RowData {
                    name,
                    sense: row_sense,
                    rhs: 0.0,
                    range: None,
                });
            }
            other => {
                return Err(MpsError::at(
                    self.line_no,
                    format!("unknown row sense `{other}` (expected N/L/G/E)"),
                ));
            }
        }
        Ok(())
    }

    /// A `COLUMNS` record: `<col> <row> <val> [<row> <val>]`, or an integer marker line.
    fn feed_column(&mut self, tokens: &[&str]) -> Result<(), MpsError> {
        // Integer markers: `<marker-name> 'MARKER' 'INTORG'|'INTEND'`.
        if tokens.iter().any(|t| t.trim_matches('\'') == "MARKER") {
            if tokens.iter().any(|t| t.trim_matches('\'') == "INTORG") {
                self.in_integer_block = true;
            } else if tokens.iter().any(|t| t.trim_matches('\'') == "INTEND") {
                self.in_integer_block = false;
            }
            return Ok(());
        }

        // A record may omit the column name to continue the previous column. We require a name on
        // the first record (the common, unambiguous case the test instances use).
        let (col_name, rest) = (tokens[0], &tokens[1..]);
        if !rest.len().is_multiple_of(2) || rest.is_empty() {
            return Err(MpsError::at(
                self.line_no,
                "COLUMNS record needs <col> followed by <row> <value> pairs",
            ));
        }

        let col_idx = self.ensure_col(col_name);
        self.last_col = Some(col_idx);

        // A column whose COLUMNS record falls inside an `INTORG`/`INTEND` block is integer.
        if self.in_integer_block {
            self.cols[col_idx].mark_integer();
        }

        let mut i = 0;
        while i < rest.len() {
            let row_name = rest[i];
            let value = parse_num(rest[i + 1], self.line_no)?;
            i += 2;

            if Some(row_name) == self.obj_row.as_deref() {
                self.cols[col_idx].obj += value;
            } else if self.free_rows.contains(row_name) {
                // Reference to a free (ignored) N row — silently drop the coefficient.
            } else if let Some(&ridx) = self.row_index.get(row_name) {
                self.cols[col_idx].entries.push((ridx, value));
            } else {
                return Err(MpsError::at(
                    self.line_no,
                    format!("column `{col_name}` references undeclared row `{row_name}`"),
                ));
            }
        }
        Ok(())
    }

    /// An `RHS` record: `<rhs-name> <row> <val> [<row> <val>]`. The RHS set name is ignored.
    fn feed_rhs(&mut self, tokens: &[&str]) -> Result<(), MpsError> {
        let pairs = skip_set_name(tokens);
        if !pairs.len().is_multiple_of(2) || pairs.is_empty() {
            return Err(MpsError::at(
                self.line_no,
                "RHS record needs [<set>] then <row> <value> pairs",
            ));
        }
        let mut i = 0;
        while i < pairs.len() {
            let row_name = pairs[i];
            let value = parse_num(pairs[i + 1], self.line_no)?;
            i += 2;

            if Some(row_name) == self.obj_row.as_deref() {
                // RHS on the objective row is the negated objective constant: obj = cᵀx − rhs.
                self.obj_offset = -value;
            } else if self.free_rows.contains(row_name) {
                // RHS on a free row is meaningless here.
            } else if let Some(&ridx) = self.row_index.get(row_name) {
                self.rows[ridx].rhs = value;
            } else {
                return Err(MpsError::at(
                    self.line_no,
                    format!("RHS references undeclared row `{row_name}`"),
                ));
            }
        }
        Ok(())
    }

    /// A `RANGES` record: `<set> <row> <val> [<row> <val>]`. The set name is ignored.
    fn feed_ranges(&mut self, tokens: &[&str]) -> Result<(), MpsError> {
        let pairs = skip_set_name(tokens);
        if !pairs.len().is_multiple_of(2) || pairs.is_empty() {
            return Err(MpsError::at(
                self.line_no,
                "RANGES record needs [<set>] then <row> <value> pairs",
            ));
        }
        let mut i = 0;
        while i < pairs.len() {
            let row_name = pairs[i];
            let value = parse_num(pairs[i + 1], self.line_no)?;
            i += 2;
            if let Some(&ridx) = self.row_index.get(row_name) {
                self.rows[ridx].range = Some(value);
            } else if Some(row_name) == self.obj_row.as_deref() || self.free_rows.contains(row_name)
            {
                // RANGES on an N row is undefined; ignore.
            } else {
                return Err(MpsError::at(
                    self.line_no,
                    format!("RANGES references undeclared row `{row_name}`"),
                ));
            }
        }
        Ok(())
    }

    /// A `BOUNDS` record: `<type> <set> <col> [<value>]`. The bound set name is ignored.
    fn feed_bounds(&mut self, tokens: &[&str]) -> Result<(), MpsError> {
        if tokens.len() < 3 {
            return Err(MpsError::at(
                self.line_no,
                "BOUNDS record needs <type> <set> <col> [<value>]",
            ));
        }
        let btype = tokens[0];
        let col_name = tokens[2];
        let col_idx = *self.col_index.get(col_name).ok_or_else(|| {
            MpsError::at(
                self.line_no,
                format!("BOUNDS references undeclared column `{col_name}`"),
            )
        })?;

        // Bound types that carry a numeric value need a 4th token.
        let value = || -> Result<f64, MpsError> {
            let t = tokens.get(3).ok_or_else(|| {
                MpsError::at(self.line_no, format!("bound type `{btype}` needs a value"))
            })?;
            parse_num(t, self.line_no)
        };

        let col = &mut self.cols[col_idx];
        col.bounded = true;
        match btype {
            "UP" => {
                let v = value()?;
                col.upper = Some(v);
                // Classic MPS rule: a negative UP on a variable with no explicit lower bound
                // makes the lower bound −∞ (the variable was implicitly [0, +inf)).
                if v < 0.0 && col.lower.is_none() {
                    col.lower = Some(f64::NEG_INFINITY);
                }
            }
            "LO" => col.lower = Some(value()?),
            "FX" => {
                let v = value()?;
                col.lower = Some(v);
                col.upper = Some(v);
            }
            "FR" => {
                col.lower = Some(f64::NEG_INFINITY);
                col.upper = Some(f64::INFINITY);
            }
            "MI" => col.lower = Some(f64::NEG_INFINITY),
            "PL" => col.upper = Some(f64::INFINITY),
            "BV" => {
                col.lower = Some(0.0);
                col.upper = Some(1.0);
                col.var_type = VarType::Binary;
            }
            // Integer-typed bounds: mark the column integer; the numeric bound is unchanged.
            "UI" => {
                col.upper = Some(value()?);
                col.mark_integer();
            }
            "LI" => {
                col.lower = Some(value()?);
                col.mark_integer();
            }
            other => {
                return Err(MpsError::at(
                    self.line_no,
                    format!("unknown bound type `{other}`"),
                ));
            }
        }
        Ok(())
    }

    /// Look up or create a column by name, preserving first-seen order.
    fn ensure_col(&mut self, name: &str) -> usize {
        if let Some(&idx) = self.col_index.get(name) {
            return idx;
        }
        let idx = self.cols.len();
        self.col_index.insert(name.to_string(), idx);
        self.cols.push(ColData {
            name: name.to_string(),
            obj: 0.0,
            entries: Vec::new(),
            lower: None,
            upper: None,
            bounded: false,
            var_type: VarType::Continuous,
        });
        idx
    }

    /// Materialize the accumulated state into a [`Model`] in CSC form.
    /// The [`Model`], refusing a file with indicator constraints, which no `Model` can hold.
    fn finish(self) -> Result<Model, MpsError> {
        if !self.indicators.is_empty() {
            return Err(MpsError::bare(INDICATORS_NEED_A_MODEL));
        }
        self.finish_lp()
    }

    /// The [`IndicatorModel`]: every row an `INDICATORS` record names becomes an [`Indicator`] over the
    /// same columns and sides, and leaves the `Model`; the other rows keep their order.
    fn finish_model(mut self) -> Result<IndicatorModel, MpsError> {
        let records = std::mem::take(&mut self.indicators);
        if records.is_empty() {
            return Ok(IndicatorModel::new(self.finish_lp()?));
        }
        let mut new_index: Vec<Option<usize>> = vec![Some(0); self.rows.len()];
        for &(r, _, _) in &records {
            new_index[r] = None;
        }
        let mut next = 0;
        for slot in &mut new_index {
            if slot.is_some() {
                *slot = Some(next);
                next += 1;
            }
        }
        let mut indicators: Vec<Indicator> = records
            .iter()
            .map(|&(r, z, active)| {
                let (lo, hi) = row_bounds(&self.rows[r]);
                Indicator {
                    z,
                    active,
                    cols: Vec::new(),
                    vals: Vec::new(),
                    lo,
                    hi,
                }
            })
            .collect();
        let slot_of: HashMap<usize, usize> = records
            .iter()
            .enumerate()
            .map(|(k, &(r, _, _))| (r, k))
            .collect();
        for (j, col) in self.cols.iter_mut().enumerate() {
            col.entries.retain_mut(|(r, v)| {
                if let Some(&k) = slot_of.get(r) {
                    indicators[k].cols.push(j);
                    indicators[k].vals.push(*v);
                    false
                } else {
                    *r = new_index[*r].expect("a kept row has a new index");
                    true
                }
            });
        }
        let mut k = 0;
        self.rows.retain(|_| {
            let keep = new_index[k].is_some();
            k += 1;
            keep
        });
        let model = IndicatorModel {
            lp: self.finish_lp()?,
            indicators,
        };
        model
            .check()
            .map_err(|why| MpsError::bare(format!("INDICATORS: {why}")))?;
        Ok(model)
    }

    fn finish_lp(self) -> Result<Model, MpsError> {
        if self.rows.is_empty() && self.cols.is_empty() {
            return Err(MpsError::bare("empty model (no rows or columns)"));
        }

        let m = self.rows.len();
        let n = self.cols.len();

        // Row bounds from sense + rhs + range.
        let mut row_lower = vec![0.0; m];
        let mut row_upper = vec![0.0; m];
        let mut row_names = Vec::with_capacity(m);
        for (i, row) in self.rows.iter().enumerate() {
            let (lo, hi) = row_bounds(row);
            row_lower[i] = lo;
            row_upper[i] = hi;
            row_names.push(row.name.clone());
        }

        // Columns → CSC, objective, bounds, names.
        let mut obj = Vec::with_capacity(n);
        let mut col_lower = Vec::with_capacity(n);
        let mut col_upper = Vec::with_capacity(n);
        let mut col_names = Vec::with_capacity(n);
        let mut col_type = Vec::with_capacity(n);
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut val = Vec::new();

        col_ptr.push(0);
        for col in &self.cols {
            obj.push(col.obj);
            let (lo, hi) = col_bounds(col);
            col_lower.push(lo);
            col_upper.push(hi);
            col_names.push(col.name.clone());
            col_type.push(col.var_type);
            for &(r, v) in &col.entries {
                row_idx.push(r);
                val.push(v);
            }
            col_ptr.push(row_idx.len());
        }

        Ok(Model {
            name: self.name,
            sense: self.sense,
            obj,
            obj_offset: self.obj_offset,
            col_ptr,
            row_idx,
            val,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            // Per-column integrality: continuous unless an INTORG/INTEND block or a BV/UI/LI
            // bound marked it. Bounds are unchanged, so the LP relaxation is byte-identical.
            col_type,
            col_names,
            row_names,
        })
    }
}

/// Convert a row's sense + RHS + optional range into a `[lower, upper]` pair.
///
/// Without a range:
/// - `L`: `(-∞, rhs]`
/// - `G`: `[rhs, +∞)`
/// - `E`: `[rhs, rhs]`
///
/// With a range value `r` (standard MPS semantics):
/// - `L`: `[rhs − |r|, rhs]`
/// - `G`: `[rhs, rhs + |r|]`
/// - `E`, `r ≥ 0`: `[rhs, rhs + r]`
/// - `E`, `r < 0`: `[rhs + r, rhs]`
fn row_bounds(row: &RowData) -> (f64, f64) {
    let rhs = row.rhs;
    match (row.sense, row.range) {
        (RowSense::Le, None) => (f64::NEG_INFINITY, rhs),
        (RowSense::Ge, None) => (rhs, f64::INFINITY),
        (RowSense::Eq, None) => (rhs, rhs),
        (RowSense::Le, Some(r)) => (rhs - r.abs(), rhs),
        (RowSense::Ge, Some(r)) => (rhs, rhs + r.abs()),
        (RowSense::Eq, Some(r)) => {
            if r >= 0.0 {
                (rhs, rhs + r)
            } else {
                (rhs + r, rhs)
            }
        }
    }
}

/// Resolve a column's `[lower, upper]` from its (possibly partial) `BOUNDS` data.
///
/// Default is `[0, +∞)`. If `BOUNDS` set an upper but no lower, the lower stays `0` (unless the
/// negative-`UP` rule already pushed it to `−∞`). An untouched column is `[0, +∞)`, except a
/// marker integer, which is binary: `[0, 1]` (the MPS convention; see the module docs).
fn col_bounds(col: &ColData) -> (f64, f64) {
    if !col.bounded && matches!(col.var_type, VarType::Integer) {
        return (0.0, 1.0);
    }
    let lower = col.lower.unwrap_or(0.0);
    let upper = col.upper.unwrap_or(f64::INFINITY);
    (lower, upper)
}

/// Parse a numeric field, attaching the source line on failure.
fn parse_num(tok: &str, line: usize) -> Result<f64, MpsError> {
    tok.parse::<f64>()
        .map_err(|_| MpsError::at(line, format!("invalid numeric field `{tok}`")))
}

/// RHS/RANGES records optionally lead with a set name. We always ignore the set name; the columns
/// that matter are the `<row> <value>` pairs. Heuristic: if the token count after dropping the
/// first token is even, the first token was a set name; otherwise the record began with a row.
///
/// In practice every instance we target carries the set name, so we drop the first token whenever
/// doing so yields an even number of remaining tokens (the pair structure), and otherwise keep all.
fn skip_set_name<'a>(tokens: &'a [&'a str]) -> &'a [&'a str] {
    if tokens.len().is_multiple_of(2) {
        // Even count: no set name, just pairs.
        tokens
    } else {
        // Odd count: a leading set name + pairs.
        &tokens[1..]
    }
}

#[cfg(test)]
mod tests {

    /// `min −x + 7z`, `x ∈ [0, 10]`, `z` binary, and `z = 0 ⇒ x ≤ 4` as an indicator; one plain
    /// row `x ≤ 10` beside it. With the indicator enforced the optimum is `−4` (`z = 0`, `x = 4`);
    /// read as a plain row it would be `x ≤ 4` everywhere, and ignored it would be `−10`.
    const INDICATOR_MPS: &str = "\
NAME IND
ROWS
 N COST
 L CAP
 L IND
COLUMNS
 X COST -1 CAP 1
 X IND 1
 M1 'MARKER' 'INTORG'
 Z COST 7
 M2 'MARKER' 'INTEND'
RHS
 RHS CAP 10 IND 4
BOUNDS
 UP B X 10
 UP B Z 1
INDICATORS
 IF IND Z 0
ENDATA
";

    #[test]
    fn an_indicators_section_becomes_the_models_indicators() {
        let m = parse_mps_model(INDICATOR_MPS).expect("parses");
        assert_eq!(
            m.lp.row_names,
            vec!["CAP".to_string()],
            "the indicator row leaves the Model"
        );
        assert_eq!(m.lp.num_cols(), 2);
        assert_eq!(m.indicators.len(), 1);
        let ind = &m.indicators[0];
        assert_eq!((ind.z, ind.active), (1, false));
        assert_eq!((ind.cols.clone(), ind.vals.clone()), (vec![0], vec![1.0]));
        assert_eq!((ind.lo, ind.hi), (f64::NEG_INFINITY, 4.0));
        // The plain row keeps its entry and its index.
        assert_eq!(
            (m.lp.row_idx.clone(), m.lp.val.clone()),
            (vec![0], vec![1.0])
        );
    }

    #[test]
    fn the_lp_reader_refuses_an_indicators_section_by_name() {
        let err = parse_mps(INDICATOR_MPS).expect_err("a Model cannot hold an indicator");
        assert!(err.to_string().contains(INDICATORS_NEED_A_MODEL), "{err}");
    }

    #[test]
    fn a_file_without_the_section_reads_as_the_lp_reader_reads_it() {
        let plain = INDICATOR_MPS.replace("INDICATORS\n IF IND Z 0\n", "");
        let m = parse_mps_model(&plain).expect("parses");
        assert!(m.indicators.is_empty());
        let lp = parse_mps(&plain).expect("parses");
        assert_eq!(m.lp.row_names, lp.row_names);
        assert_eq!(
            (m.lp.row_lower.clone(), m.lp.row_upper.clone()),
            (lp.row_lower, lp.row_upper)
        );
        assert_eq!(
            (m.lp.row_idx.clone(), m.lp.val.clone()),
            (lp.row_idx, lp.val)
        );
    }

    #[test]
    fn a_bad_indicator_record_is_refused() {
        for (record, why) in [
            (" IF IND Z 2", "0 or 1"),
            (" IF NOPE Z 1", "undeclared row"),
            (" IF IND W 1", "undeclared column"),
            (" IF IND X 1", "not binary"),
        ] {
            let text = INDICATOR_MPS.replace(" IF IND Z 0", record);
            let err = parse_mps_model(&text).expect_err(record);
            assert!(err.to_string().contains(why), "{record}: {err}");
        }
    }

    use super::*;

    /// A small, self-contained model exercising N/L/G/E rows, RHS, and a couple of bound types.
    const TINY: &str = "\
NAME          TINY
ROWS
 N  COST
 L  C1
 G  C2
 E  C3
COLUMNS
    X1        COST           1.0   C1             1.0
    X1        C2             1.0   C3             1.0
    X2        COST           2.0   C1             1.0
    X2        C3             1.0
RHS
    RHS       C1            10.0   C2             2.0
    RHS       C3             5.0
BOUNDS
 UP BND       X1             8.0
 FR BND       X2
ENDATA
";

    /// Vector and row names that start with `*`, as MIPLIB 2017's `irish-electricity` writes them:
    /// indented records, so they are data, not comments.
    const STAR_NAMES: &str = "\
NAME          STARS
ROWS
 N  *OBJ*
 G  C1
COLUMNS
    X1        *OBJ*          1.0   C1             1.0
    X2        *OBJ*          2.0   C1             1.0
RHS
    *RHS*     C1             3.0
BOUNDS
 UP *BND*     X1             2.0
ENDATA
";

    #[test]
    fn a_star_led_name_in_an_indented_record_is_data() {
        let lp = parse_mps(STAR_NAMES).expect("parse");
        assert_eq!(lp.obj, vec![1.0, 2.0]);
        // The `*RHS*` record sets C1's right-hand side: C1 is G with rhs 3 -> [3, +inf).
        assert_eq!(lp.row_lower[0], 3.0);
        assert_eq!(lp.row_upper[0], f64::INFINITY);
        // The `*BND*` record sets X1's upper bound.
        assert_eq!(lp.col_upper[0], 2.0);
    }

    #[test]
    fn a_star_in_column_one_is_still_a_comment() {
        let commented = TINY
            .replace(
                "ROWS\n",
                "ROWS\n* a comment between the header and the rows\n",
            )
            .replace("RHS\n", "RHS\n*RHS  C1  99.0  (a comment, not a record)\n");
        let lp = parse_mps(&commented).expect("parse");
        assert_eq!(lp.num_rows(), 3);
        assert_eq!(lp.row_upper[0], 10.0);
    }

    #[test]
    fn parses_dimensions_and_objective() {
        let lp = parse_mps(TINY).expect("parse");
        assert_eq!(lp.name, "TINY");
        assert_eq!(lp.num_rows(), 3);
        assert_eq!(lp.num_cols(), 2);
        assert_eq!(lp.obj, vec![1.0, 2.0]);
        assert_eq!(lp.obj_offset, 0.0);
    }

    #[test]
    fn row_senses_become_two_sided_bounds() {
        let lp = parse_mps(TINY).expect("parse");
        // C1 is L with rhs 10 -> (-inf, 10]
        assert_eq!(lp.row_lower[0], f64::NEG_INFINITY);
        assert_eq!(lp.row_upper[0], 10.0);
        // C2 is G with rhs 2 -> [2, +inf)
        assert_eq!(lp.row_lower[1], 2.0);
        assert_eq!(lp.row_upper[1], f64::INFINITY);
        // C3 is E with rhs 5 -> [5, 5]
        assert_eq!(lp.row_lower[2], 5.0);
        assert_eq!(lp.row_upper[2], 5.0);
    }

    #[test]
    fn bounds_default_and_override() {
        let lp = parse_mps(TINY).expect("parse");
        // X1: default lower 0, UP sets upper 8.
        assert_eq!(lp.col_lower[0], 0.0);
        assert_eq!(lp.col_upper[0], 8.0);
        // X2: FR -> free.
        assert_eq!(lp.col_lower[1], f64::NEG_INFINITY);
        assert_eq!(lp.col_upper[1], f64::INFINITY);
    }

    #[test]
    fn csc_layout_is_consistent() {
        let lp = parse_mps(TINY).expect("parse");
        // X1 hits C1,C2,C3 (3 entries); X2 hits C1,C3 (2 entries). COST is not a constraint row.
        assert_eq!(lp.col_ptr, vec![0, 3, 5]);
        assert_eq!(lp.nnz(), 5);
        // Column 0 (X1): rows 0,1,2 with value 1.
        assert_eq!(&lp.row_idx[0..3], &[0, 1, 2]);
        assert_eq!(&lp.val[0..3], &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn objective_constant_is_negated_rhs() {
        let src = "\
NAME          OFF
ROWS
 N  COST
 G  C1
COLUMNS
    X1        COST           1.0   C1             1.0
RHS
    RHS       C1             1.0   COST           7.0
ENDATA
";
        let lp = parse_mps(src).expect("parse");
        assert_eq!(lp.obj_offset, -7.0);
    }

    #[test]
    fn ranges_make_rows_two_sided() {
        let src = "\
NAME          RNG
ROWS
 N  COST
 L  C1
 G  C2
 E  C3
COLUMNS
    X1        COST           1.0   C1             1.0
    X1        C2             1.0   C3             1.0
RHS
    RHS       C1            10.0   C2             2.0
    RHS       C3             5.0
RANGES
    RNG       C1             4.0   C2             3.0
    RNG       C3             2.0
ENDATA
";
        let lp = parse_mps(src).expect("parse");
        // L with range 4: [10-4, 10] = [6, 10].
        assert_eq!((lp.row_lower[0], lp.row_upper[0]), (6.0, 10.0));
        // G with range 3: [2, 2+3] = [2, 5].
        assert_eq!((lp.row_lower[1], lp.row_upper[1]), (2.0, 5.0));
        // E with range +2: [5, 5+2] = [5, 7].
        assert_eq!((lp.row_lower[2], lp.row_upper[2]), (5.0, 7.0));
    }

    #[test]
    fn objsense_section_sets_maximize() {
        // Bare `OBJSENSE` header followed by an indented `MAXIMIZE` data line.
        let src = "\
NAME          MAX
OBJSENSE
    MAXIMIZE
ROWS
 N  COST
 L  C1
COLUMNS
    X1        COST           1.0   C1             1.0
RHS
    RHS       C1             4.0
ENDATA
";
        let lp = parse_mps(src).expect("parse");
        assert_eq!(lp.sense, Sense::Maximize);
    }

    #[test]
    fn objsense_inline_keyword_sets_maximize() {
        // Inline `OBJSENSE MAX` on the header line (the looser modern form).
        let src = "\
NAME          MAX
OBJSENSE MAX
ROWS
 N  COST
 L  C1
COLUMNS
    X1        COST           1.0   C1             1.0
RHS
    RHS       C1             4.0
ENDATA
";
        let lp = parse_mps(src).expect("parse");
        assert_eq!(lp.sense, Sense::Maximize);
    }

    #[test]
    fn default_sense_is_minimize() {
        let lp = parse_mps(TINY).expect("parse");
        assert_eq!(lp.sense, Sense::Minimize);
    }

    #[test]
    fn unknown_row_reference_errors() {
        let src = "\
NAME          BAD
ROWS
 N  COST
 L  C1
COLUMNS
    X1        COST           1.0   NOPE           1.0
ENDATA
";
        let err = parse_mps(src).unwrap_err();
        assert!(err.message.contains("NOPE"), "got: {}", err.message);
    }

    // --- integrality -----------------------------------------------------------------------

    /// A small MIP: `A` is integer (INTORG/INTEND block, no bound record, so binary), `B` is
    /// binary (`BV`), `C` is a general integer with an explicit upper bound (`UI`), `Y` is a plain
    /// continuous column.
    const MIP: &str = "\
NAME          MIP
ROWS
 N  OBJ
 L  CAP
COLUMNS
    MARKER1   'MARKER'   'INTORG'
    A         OBJ            1.0   CAP            1.0
    MARKER2   'MARKER'   'INTEND'
    B         OBJ            1.0   CAP            1.0
    C         OBJ            1.0   CAP            1.0
    Y         OBJ            1.0   CAP            1.0
RHS
    RHS       CAP           10.0
BOUNDS
 BV BND       B
 UI BND       C              7.0
ENDATA
";

    #[test]
    fn intorg_block_marks_integer() {
        let lp = parse_mps(MIP).expect("parse");
        // Column order is first-seen: A, B, C, Y.
        assert_eq!(lp.col_type[0], VarType::Integer); // A: inside INTORG/INTEND
        assert!(lp.is_integer(0));
    }

    /// Marker integers under every bound record a reader can meet: none, each one-sided record,
    /// `MI`, `PL`, and a fractional `UP`. The unbounded one is binary; any record gives the
    /// `[0, +∞)` default and then applies. A continuous column with no record stays `[0, +∞)`.
    const MARKER_DEFAULTS: &str = "\
NAME          INTDEF
ROWS
 N  OBJ
 L  CAP
COLUMNS
    M1        'MARKER'                 'INTORG'
    A         OBJ           -1.0   CAP            1.0
    B         OBJ           -1.0   CAP            1.0
    C         OBJ           -1.0   CAP            1.0
    D         OBJ           -1.0   CAP            1.0
    E         OBJ           -1.0   CAP            1.0
    F         OBJ           -1.0   CAP            1.0
    M2        'MARKER'                 'INTEND'
    Y         OBJ           -1.0   CAP            1.0
RHS
    RHS       CAP          100.0
BOUNDS
 LO BND       B              3.0
 UP BND       C              5.0
 MI BND       D
 UP BND       E              0.5
 PL BND       F
ENDATA
";

    #[test]
    fn a_marker_integer_with_no_bound_record_is_binary() {
        let lp = parse_mps(MARKER_DEFAULTS).expect("parse");
        assert_eq!((lp.col_lower[0], lp.col_upper[0]), (0.0, 1.0)); // A: no record
        assert_eq!(lp.col_type[0], VarType::Integer);
        assert_eq!((lp.col_lower[6], lp.col_upper[6]), (0.0, f64::INFINITY)); // Y: continuous
    }

    #[test]
    fn a_bound_record_gives_a_marker_integer_the_ordinary_default() {
        let lp = parse_mps(MARKER_DEFAULTS).expect("parse");
        let inf = f64::INFINITY;
        assert_eq!((lp.col_lower[1], lp.col_upper[1]), (3.0, inf)); // B: LO 3
        assert_eq!((lp.col_lower[2], lp.col_upper[2]), (0.0, 5.0)); // C: UP 5
        assert_eq!((lp.col_lower[3], lp.col_upper[3]), (-inf, inf)); // D: MI
        assert_eq!((lp.col_lower[4], lp.col_upper[4]), (0.0, 0.5)); // E: UP 0.5
        assert_eq!((lp.col_lower[5], lp.col_upper[5]), (0.0, inf)); // F: PL
        assert!((1..6).all(|j| lp.col_type[j] == VarType::Integer));
    }

    #[test]
    fn bv_bound_marks_binary_and_boxes_zero_one() {
        let lp = parse_mps(MIP).expect("parse");
        assert_eq!(lp.col_type[1], VarType::Binary); // B: BV
        assert_eq!((lp.col_lower[1], lp.col_upper[1]), (0.0, 1.0));
        assert!(lp.is_integer(1));
    }

    #[test]
    fn ui_bound_marks_integer_and_keeps_its_bound() {
        let lp = parse_mps(MIP).expect("parse");
        assert_eq!(lp.col_type[2], VarType::Integer); // C: UI 7
        assert_eq!(lp.col_upper[2], 7.0);
    }

    #[test]
    fn continuous_column_stays_continuous() {
        let lp = parse_mps(MIP).expect("parse");
        assert_eq!(lp.col_type[3], VarType::Continuous); // Y: no marker
        assert!(!lp.is_integer(3));
        assert_eq!(lp.num_integer_vars(), 3);
        assert!(lp.has_integer_vars());
    }

    #[test]
    fn pure_lp_is_all_continuous() {
        let lp = parse_mps(TINY).expect("parse");
        assert_eq!(lp.col_type, vec![VarType::Continuous; lp.num_cols()]);
        assert!(!lp.has_integer_vars());
        assert_eq!(lp.num_integer_vars(), 0);
    }

    /// The core correctness property (REQ-MODEL-02 (Continuous, integer, and binary variables, each with lower/upper bounds (including infinities and fixed values).)): integrality moves no bound except the
    /// marker default — the LP relaxation is byte-identical to the continuous model with every
    /// integer domain written out. We compare `MIP` against the same file with the INTORG/INTEND
    /// markers removed, `A`'s implied `[0,1]` box written as `UP 1`, and the `BV` replaced by the
    /// equivalent explicit `[0,1]` box.
    #[test]
    fn integrality_moves_no_bound_but_the_marker_default() {
        let mip = parse_mps(MIP).expect("parse mip");
        let stripped = "\
NAME          LP
ROWS
 N  OBJ
 L  CAP
COLUMNS
    A         OBJ            1.0   CAP            1.0
    B         OBJ            1.0   CAP            1.0
    C         OBJ            1.0   CAP            1.0
    Y         OBJ            1.0   CAP            1.0
RHS
    RHS       CAP           10.0
BOUNDS
 UP BND       A              1.0
 UP BND       B              1.0
 UP BND       C              7.0
ENDATA
";
        let lp = parse_mps(stripped).expect("parse lp");
        // Every relaxation-defining vector is identical; only col_type differs.
        assert_eq!(mip.obj, lp.obj);
        assert_eq!(mip.col_lower, lp.col_lower);
        assert_eq!(mip.col_upper, lp.col_upper);
        assert_eq!(mip.row_lower, lp.row_lower);
        assert_eq!(mip.row_upper, lp.row_upper);
        assert_eq!(mip.col_ptr, lp.col_ptr);
        assert_eq!(mip.row_idx, lp.row_idx);
        assert_eq!(mip.val, lp.val);
        // ...but the MIP carries integrality the stripped LP does not.
        assert!(mip.has_integer_vars());
        assert!(!lp.has_integer_vars());
    }

    // ──: the two things free-form cannot represent ──────────────────────────────────────
    //
    // Both of these are legal fixed-column MPS that HiGHS reads, both appear in the Netlib set,
    // and both are UNREADABLE free-form — not slightly wrong, but rejected or mis-assigned. They
    // are why the record layout is a parameter rather than a guess.

    /// A row name containing a blank, as `forplan` has (`DEDO3 1R`, `DEDO3 2R`, …).
    ///
    /// Free-form tokenisation reads the name as `DEDO3` every time and collapses the rows
    /// together. Column positions: field 1 at 2-3, names at 5-12 and 15-22, values at 25-36.
    const BLANK_IN_NAME: &str = "\
NAME          BLANKY
ROWS
 N  COST
 E  DEDO3 1R
 E  DEDO3 2R
COLUMNS
    X 1       COST      1.0            DEDO3 1R  1.0
    X 1       DEDO3 2R  1.0
    X 2       COST      2.0            DEDO3 2R  1.0
RHS
    RHS       DEDO3 1R  4.0            DEDO3 2R  6.0
ENDATA
";

    #[test]
    fn fixed_layout_reads_names_containing_blanks() {
        let lp = parse_mps_with(BLANK_IN_NAME, MpsFormat::Fixed).expect("fixed layout must parse");
        assert_eq!(lp.row_names, vec!["DEDO3 1R", "DEDO3 2R"]);
        assert_eq!(lp.col_names, vec!["X 1", "X 2"]);
        assert_eq!(lp.num_rows(), 2);
        assert_eq!(lp.num_cols(), 2);
    }

    #[test]
    fn free_layout_cannot_read_names_containing_blanks() {
        // The point of the parameter: this is not a fixable free-form case, it is a format the
        // free-form rule cannot express. Recording the failure keeps that honest.
        let err = parse_mps_with(BLANK_IN_NAME, MpsFormat::Free)
            .expect_err("free-form must not silently accept a blank-containing name");
        assert!(
            err.message.contains("duplicate row name"),
            "unexpected free-form error: {err}"
        );
    }

    #[test]
    fn auto_falls_back_to_fixed_for_names_containing_blanks() {
        let lp = parse_mps(BLANK_IN_NAME).expect("auto must fall back to fixed");
        assert_eq!(lp.row_names, vec!["DEDO3 1R", "DEDO3 2R"]);
    }

    /// A BOUNDS record with the *optional* bound-set name omitted, as `gfrd-pnc`, `dfl001` and
    /// `sierra` have. Free-form sees three tokens and reads the VALUE as the column name.
    const NO_BOUND_SET_NAME: &str = "\
NAME          NOSET
ROWS
 N  COST
 L  C1
COLUMNS
    P1AG      COST      1.0            C1        1.0
RHS
    RHS       C1        10.0
BOUNDS
 UP           P1AG      1.
ENDATA
";

    #[test]
    fn fixed_layout_reads_a_bound_with_no_set_name() {
        let lp =
            parse_mps_with(NO_BOUND_SET_NAME, MpsFormat::Fixed).expect("fixed layout must parse");
        assert_eq!(lp.col_names, vec!["P1AG"]);
        assert_eq!(
            lp.col_upper[0], 1.0,
            "the UP bound is 1.0, not the set name"
        );
    }

    #[test]
    fn free_layout_misreads_a_bound_with_no_set_name() {
        // Free-form shifts every field left: it takes `P1AG` for the set and `1.` for the column.
        let err = parse_mps_with(NO_BOUND_SET_NAME, MpsFormat::Free)
            .expect_err("free-form must not silently accept the shifted record");
        assert!(
            err.message.contains("undeclared column `1.`"),
            "unexpected free-form error: {err}"
        );
    }

    #[test]
    fn auto_falls_back_to_fixed_for_a_bound_with_no_set_name() {
        let lp = parse_mps(NO_BOUND_SET_NAME).expect("auto must fall back to fixed");
        assert_eq!(lp.col_upper[0], 1.0);
    }

    /// A plain free-form model, of the shape a modern exporter writes.
    const FREE_FORM: &str = "\
NAME TINYFREE
ROWS
 N COST
 L C1
COLUMNS
 X1 COST 1.0 C1 1.0
 X2 COST 2.0 C1 3.0
RHS
 RHS C1 10.0
BOUNDS
 UP BND X1 8.0
ENDATA
";

    #[test]
    fn free_stays_the_default_path_for_files_it_handles() {
        // The change must be INERT wherever free-form already worked: `Auto` tries free first, so
        // a free-form file must parse to exactly what the pinned `Free` layout gives.
        let auto = parse_mps(FREE_FORM).expect("auto");
        let free = parse_mps_with(FREE_FORM, MpsFormat::Free).expect("free");
        assert_eq!(auto.col_names, free.col_names);
        assert_eq!(auto.row_names, free.row_names);
        assert_eq!(auto.val, free.val);
        assert_eq!(auto.obj, free.obj);
    }

    #[test]
    fn auto_reports_both_layouts_when_neither_parses() {
        let err = parse_mps("NAME  X\nROWS\n Q  BAD\nENDATA\n")
            .expect_err("a nonsense row sense parses under neither layout");
        assert!(err.message.contains("free-form:"), "{err}");
        assert!(err.message.contains("fixed-column:"), "{err}");
    }

    #[test]
    fn fixed_tokenizer_preserves_an_interior_blank_field() {
        // The property the BOUNDS fix rests on: a blank field 2 must survive as an empty token so
        // field 3 stays field 3. Dropping it is exactly the free-form mis-read.
        assert_eq!(
            tokenize_fixed(" UP           P1AG      1."),
            vec!["UP", "", "P1AG", "1."]
        );
        // A leading blank field 1 IS dropped — COLUMNS/RHS records have none.
        assert_eq!(
            tokenize_fixed("    X 1       COST      1.0"),
            vec!["X 1", "COST", "1.0"]
        );
    }
}

/// Write a [`Model`] as free-format MPS — the inverse of [`parse_mps`] for the fields the solver
/// reads (name, sense, objective + offset, matrix, row and column bounds; integrality as `MARKER`
/// lines). Names come from the model when present and are generated (`c<j>` / `r<i>`) otherwise.
///
/// A diagnostic seam: the CLI's `--presolve-dump <path>` writes the **presolved** model so
/// another solver can be handed the exact reduced LP einheit walked. Not a hot path.
#[must_use]
pub fn write_mps(lp: &Model) -> String {
    use std::fmt::Write as _;
    let n = lp.num_cols();
    let m = lp.num_rows();
    let col_name = |j: usize| -> String {
        lp.col_names
            .get(j)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("c{j}"))
    };
    let row_name = |i: usize| -> String {
        lp.row_names
            .get(i)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("r{i}"))
    };
    let mut out = String::new();
    let name = if lp.name.is_empty() {
        "einheit"
    } else {
        lp.name.as_str()
    };
    let _ = writeln!(out, "NAME          {name}");
    if lp.sense == Sense::Maximize {
        out.push_str("OBJSENSE\n    MAX\n");
    }
    out.push_str("ROWS\n N  OBJ\n");
    for i in 0..m {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        let sense = if lo == hi {
            'E'
        } else if lo.is_finite() && !hi.is_finite() {
            'G'
        } else if !lo.is_finite() && hi.is_finite() {
            'L'
        } else if lo.is_finite() && hi.is_finite() {
            'G' // ranged: G on the lower bound, RANGES carries hi - lo
        } else {
            'N' // free row
        };
        let _ = writeln!(out, " {sense}  {}", row_name(i));
    }
    out.push_str("COLUMNS\n");
    let has_int = (0..n).any(|j| lp.is_integer(j));
    let mut in_marker = false;
    for j in 0..n {
        let cn = col_name(j);
        if has_int {
            let is_int = lp.is_integer(j);
            if is_int && !in_marker {
                out.push_str("    MARKER                 'MARKER'                 'INTORG'\n");
                in_marker = true;
            } else if !is_int && in_marker {
                out.push_str("    MARKER                 'MARKER'                 'INTEND'\n");
                in_marker = false;
            }
        }
        if lp.obj[j] != 0.0 {
            let _ = writeln!(out, "    {cn}  OBJ  {:.17e}", lp.obj[j]);
        }
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let _ = writeln!(
                out,
                "    {cn}  {}  {:.17e}",
                row_name(lp.row_idx[k]),
                lp.val[k]
            );
        }
    }
    if in_marker {
        out.push_str("    MARKER                 'MARKER'                 'INTEND'\n");
    }
    out.push_str("RHS\n");
    if lp.obj_offset != 0.0 {
        // MPS convention: the objective row's RHS is the NEGATED constant term.
        let _ = writeln!(out, "    RHS  OBJ  {:.17e}", -lp.obj_offset);
    }
    for i in 0..m {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        // Equality or lower-bounded (incl. ranged, whose RHS is the lower side): the lower bound;
        // pure upper-bounded: the upper; free rows carry no RHS.
        let rhs = if lo.is_finite() {
            lo
        } else if hi.is_finite() {
            hi
        } else {
            continue;
        };
        if rhs != 0.0 {
            let _ = writeln!(out, "    RHS  {}  {:.17e}", row_name(i), rhs);
        }
    }
    let ranged: Vec<usize> = (0..m)
        .filter(|&i| {
            let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
            lo != hi && lo.is_finite() && hi.is_finite()
        })
        .collect();
    if !ranged.is_empty() {
        out.push_str("RANGES\n");
        for i in ranged {
            let _ = writeln!(
                out,
                "    RNG  {}  {:.17e}",
                row_name(i),
                lp.row_upper[i] - lp.row_lower[i]
            );
        }
    }
    out.push_str("BOUNDS\n");
    for j in 0..n {
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        let cn = col_name(j);
        if lo == hi {
            let _ = writeln!(out, " FX BND  {cn}  {lo:.17e}");
        } else if !lo.is_finite() && !hi.is_finite() {
            let _ = writeln!(out, " FR BND  {cn}");
        } else {
            if !lo.is_finite() {
                let _ = writeln!(out, " MI BND  {cn}");
            } else if lo != 0.0 {
                let _ = writeln!(out, " LO BND  {cn}  {lo:.17e}");
            }
            if hi.is_finite() {
                let _ = writeln!(out, " UP BND  {cn}  {hi:.17e}");
            } else if lp.is_integer(j) {
                // A marker integer with no bound record reads back binary; `PL` keeps `+∞`.
                let _ = writeln!(out, " PL BND  {cn}");
            }
        }
    }
    out.push_str("ENDATA\n");
    out
}

#[cfg(test)]
mod write_tests {
    use super::*;

    #[test]
    fn write_then_parse_round_trips_a_small_lp() {
        let text = "NAME          T\nROWS\n N  COST\n L  R1\n G  R2\n E  R3\n L  R4\nCOLUMNS\n    X  COST  1.0  R1  1.0\n    X  R2  1.0\n    Y  COST  2.0  R1  1.0\n    Y  R3  1.0  R4  1.0\n    Z  R4  1.0\nRHS\n    RHS  R1  10.0  R2  1.0\n    RHS  R3  3.0  R4  8.0\nRANGES\n    RNG  R4  3.0\nBOUNDS\n UP BND  X  4.0\n MI BND  Z\n FR BND  Y\nENDATA\n";
        let lp = parse_mps(text).expect("parse");
        let again = parse_mps(&write_mps(&lp)).expect("re-parse");
        assert_eq!(again.num_rows(), lp.num_rows());
        assert_eq!(again.num_cols(), lp.num_cols());
        assert_eq!(again.obj, lp.obj);
        assert_eq!(again.row_lower, lp.row_lower);
        assert_eq!(again.row_upper, lp.row_upper);
        assert_eq!(again.col_lower, lp.col_lower);
        assert_eq!(again.col_upper, lp.col_upper);
        assert_eq!(again.col_ptr, lp.col_ptr);
        assert_eq!(again.row_idx, lp.row_idx);
        assert_eq!(again.val, lp.val);
        assert_eq!(again.col_names, lp.col_names);
        assert_eq!(again.row_names, lp.row_names);
    }

    /// Every integer domain survives a write and a re-read, including an integer on `[0, +∞)`,
    /// which the reader would take for binary if the writer left it without a bound record.
    #[test]
    fn write_then_parse_keeps_every_integer_domain() {
        let text = "NAME          T\nROWS\n N  COST\n L  R1\nCOLUMNS\n    M1  'MARKER'  'INTORG'\n    A  COST  1.0  R1  1.0\n    B  COST  1.0  R1  1.0\n    C  COST  1.0  R1  1.0\n    D  COST  1.0  R1  1.0\n    M2  'MARKER'  'INTEND'\nRHS\n    RHS  R1  10.0\nBOUNDS\n PL BND  B\n LO BND  C  2.0\n UP BND  D  6.0\nENDATA\n";
        let lp = parse_mps(text).expect("parse");
        let inf = f64::INFINITY;
        let domains = [(0.0, 1.0), (0.0, inf), (2.0, inf), (0.0, 6.0)];
        for (j, &d) in domains.iter().enumerate() {
            assert_eq!((lp.col_lower[j], lp.col_upper[j]), d, "parsed column {j}");
        }
        let again = parse_mps(&write_mps(&lp)).expect("re-parse");
        assert_eq!(again.col_lower, lp.col_lower);
        assert_eq!(again.col_upper, lp.col_upper);
        assert_eq!(again.col_type, lp.col_type);
    }
}
