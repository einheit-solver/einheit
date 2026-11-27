//! CPLEX **LP-format** reader: read an LP-format file into a [`Model`].
//!
//! LP format is the human-readable algebraic sibling of [MPS](crate::model::mps): an objective and
//! constraints written as linear expressions (`obj: 2 x1 + 3 x2`, `c1: x1 + x2 <= 4`) rather than
//! MPS's section-of-coefficients tables. We read the common CPLEX/Gurobi subset (REQ-MODEL-04 (Parse MPS (the format MIPLIB ships in) and, ideally, LP format.),
//! `File formats — How Einheit reads a problem off disk into the in-memory problem model — the front door of the pipeline, and a prerequisite for benchmarking against standard instances.`) and produce the **same** canonical [`Model`] `parse_mps`
//! does — two-sided ranged rows, bounded columns, CSC — so the two readers are interchangeable.
//!
//! Structure mirrors [`crate::model::mps`]: a line-tagged [`LpError`], a section state machine, and a
//! `finish` that assembles the CSC [`Model`]. Integrality (`General`/`Binary` sections) is **captured**
//! into [`Model::col_type`] — `Binary` boxes to `[0, 1]`, `General`/`Integer` records
//! [`Integer`](VarType::Integer) — but the column's bounds are otherwise unchanged, so the simplex
//! still solves the byte-identical [LP relaxation](crate); branch-and-bound consumes `col_type`
//! (REQ-MODEL-02 (Continuous, integer, and binary variables, each with lower/upper bounds (including infinities and fixed values).)).
//!
//! Generalist IO (part of). See `File formats — How Einheit reads a problem off disk into the in-memory problem model — the front door of the pipeline, and a prerequisite for benchmarking against standard instances.`.

use std::collections::HashMap;

use crate::model::model::{Model, Sense, VarType};

/// A problem with the LP-format input. Mirrors [`crate::model::mps::MpsError`]: a message plus an optional
/// 1-based source line, so a malformed file fails with a located error, not a silent misread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LpError {
    /// Human-readable description of what went wrong.
    pub message: String,
    /// 1-based source line, if known.
    pub line: Option<usize>,
}

impl LpError {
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

impl std::fmt::Display for LpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.line {
            Some(n) => write!(f, "LP parse error (line {n}): {}", self.message),
            None => write!(f, "LP parse error: {}", self.message),
        }
    }
}

impl std::error::Error for LpError {}

/// Which section of the file the reader is currently inside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    /// Before the objective keyword.
    Top,
    /// Reading the objective expression (after `Maximize`/`Minimize`).
    Objective,
    /// Reading constraints (after `Subject To`).
    Constraints,
    /// Reading the `Bounds` section.
    Bounds,
    /// Reading a `General`/`Integer` integrality section.
    Generals,
    /// Reading a `Binary` integrality section.
    Binaries,
}

/// A relational operator in a constraint or bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rel {
    Le,
    Ge,
    Eq,
}

/// One constraint accumulated during parsing: a linear expression with a relation and RHS, plus an
/// optional second relation/RHS for a ranged row (`lo <= expr <= hi`).
struct ConstraintData {
    name: String,
    /// `(col_index, coefficient)` terms, duplicates summed at finish.
    terms: Vec<(usize, f64)>,
    /// `[lower, upper]` window, derived from the relation(s) and RHS as the expression is parsed.
    lower: f64,
    upper: f64,
}

/// One variable column accumulated during parsing, created on first reference.
struct ColData {
    name: String,
    /// Objective coefficient.
    obj: f64,
    /// Lower bound; `None` until `Bounds`/`Binary` overrides the `[0, +∞)` default.
    lower: Option<f64>,
    /// Upper bound; `None` until overridden.
    upper: Option<f64>,
    /// Declared integrality: [`Continuous`](VarType::Continuous) unless a `General`/`Integer`
    /// section ([`Integer`](VarType::Integer)) or a `Binary` section ([`Binary`](VarType::Binary))
    /// marks it. Only fills the type vector — bounds are untouched.
    var_type: VarType,
}

/// Parse the text of a CPLEX LP-format file into a [`Model`].
///
/// Accepts the common subset: an objective (`Maximize`/`Minimize`, with `Max`/`Min` aliases),
/// `Subject To` (with `Subj To` / `s.t.` / `st` aliases), optional `Bounds`, `General`/`Integer`
/// and `Binary` integrality sections, and `End`. Section keywords and operators are
/// case-insensitive; `\` starts a comment. Expressions may span multiple lines. The model is
/// returned in the sense the file declares; the solver normalizes internally.
///
/// # Errors
/// Returns [`LpError`] on malformed input (missing objective, unparsable term, bad relation,
/// duplicate constraint name, …), tagged with the source line where possible.
pub fn parse_lp(text: &str) -> Result<Model, LpError> {
    let mut p = Parser::new();
    // The LP grammar is statement-oriented but statements (a constraint, the objective) can span
    // lines, so we tokenize the whole file into (token, line) pairs and parse statement by
    // statement. Comments and the section keywords are handled during tokenization/dispatch.
    let tokens = tokenize(text);
    p.run(&tokens)?;
    p.finish()
}

/// A lexical token paired with the 1-based source line it began on (for error messages).
#[derive(Debug, Clone)]
struct Token {
    text: String,
    line: usize,
}

/// Split the file into whitespace/operator-delimited tokens, dropping `\` comments. Relational
/// operators (`<=`, `>=`, `=`, `<`, `>`, `=<`, `=>`) and the term signs `+`/`-` are emitted as their
/// own tokens even when not surrounded by spaces, so `2x1+3x2<=4` tokenizes the same as the spaced
/// form. A "word" token is a maximal run of everything else (a number, a variable name, or a
/// section/colon-tagged label).
fn tokenize(text: &str) -> Vec<Token> {
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = idx + 1;
        // Strip `\` comments (everything from the first backslash to end of line).
        let content = match raw.find('\\') {
            Some(pos) => &raw[..pos],
            None => raw,
        };
        let chars: Vec<char> = content.chars().collect();
        let mut k = 0;
        while k < chars.len() {
            let c = chars[k];
            if c.is_whitespace() {
                k += 1;
                continue;
            }
            // Relational operators, possibly two-character (`<=`, `>=`, `=<`, `=>`).
            if matches!(c, '<' | '>' | '=') {
                let mut op = String::new();
                op.push(c);
                if k + 1 < chars.len()
                    && matches!(
                        (c, chars[k + 1]),
                        ('<', '=') | ('>', '=') | ('=', '<') | ('=', '>')
                    )
                {
                    op.push(chars[k + 1]);
                    k += 2;
                } else {
                    k += 1;
                }
                out.push(Token { text: op, line });
                continue;
            }
            // `+` / `-` are standalone tokens (term separators / signs).
            if matches!(c, '+' | '-') {
                out.push(Token {
                    text: c.to_string(),
                    line,
                });
                k += 1;
                continue;
            }
            // Otherwise gather a maximal run up to the next whitespace / operator / sign char. A sign
            // right after the exponent mark of a number (`8.73e-5`, `1E+3`) belongs to the number,
            // not to the next term.
            let start = k;
            while k < chars.len()
                && !chars[k].is_whitespace()
                && !matches!(chars[k], '<' | '>' | '=')
            {
                if matches!(chars[k], '+' | '-')
                    && !is_exponent_sign(&chars[start..k], chars.get(k + 1))
                {
                    break;
                }
                k += 1;
            }
            out.push(Token {
                text: chars[start..k].iter().collect(),
                line,
            });
        }
    }
    out
}

/// Whether a `+`/`-` after `run` is the sign of an exponent: `run` is a number's mantissa followed by
/// `e` or `E` (digits with at most one `.`, at least one digit, starting with a digit or `.`), and a
/// digit follows the sign. A name such as `xe` never qualifies, since a name cannot start with a
/// digit or `.`.
fn is_exponent_sign(run: &[char], next: Option<&char>) -> bool {
    let Some((&mark, mantissa)) = run.split_last() else {
        return false;
    };
    matches!(mark, 'e' | 'E')
        && next.is_some_and(char::is_ascii_digit)
        && mantissa
            .first()
            .is_some_and(|c| c.is_ascii_digit() || *c == '.')
        && mantissa.iter().any(char::is_ascii_digit)
        && mantissa.iter().all(|c| c.is_ascii_digit() || *c == '.')
        && mantissa.iter().filter(|c| **c == '.').count() <= 1
}

struct Parser {
    name: String,
    sense: Sense,
    obj_offset: f64,
    /// Column index by name; columns are created on first reference.
    col_index: HashMap<String, usize>,
    cols: Vec<ColData>,
    constraints: Vec<ConstraintData>,
    /// Constraint names already used (LP names must be unique), for a clear duplicate error.
    constraint_names: HashMap<String, usize>,
    auto_constraint_seq: usize,
}

impl Parser {
    fn new() -> Self {
        Self {
            name: String::new(),
            sense: Sense::Minimize,
            obj_offset: 0.0,
            col_index: HashMap::new(),
            cols: Vec::new(),
            constraints: Vec::new(),
            constraint_names: HashMap::new(),
            auto_constraint_seq: 0,
        }
    }

    /// Drive the section state machine: gather each section's tokens (a section runs until the next
    /// section keyword or `End`), then hand the whole block to that section's parser, which splits
    /// it into statements itself. This keeps statement-boundary logic local to each section.
    fn run(&mut self, tokens: &[Token]) -> Result<(), LpError> {
        let mut section = Section::Top;
        let mut block: Vec<Token> = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            if tokens[i].text.eq_ignore_ascii_case("end") {
                self.dispatch_block(section, &block)?;
                return Ok(());
            }
            if let Some((new_section, consumed)) = match_section_keyword(&tokens[i..]) {
                self.dispatch_block(section, &block)?;
                block.clear();
                // The objective keyword also carries the optimization sense.
                if new_section == Section::Objective {
                    self.sense = objective_sense(&tokens[i].text);
                }
                section = new_section;
                i += consumed;
                continue;
            }
            if section == Section::Top {
                return Err(LpError::at(
                    tokens[i].line,
                    format!(
                        "expected an objective keyword (Maximize/Minimize), found {:?}",
                        tokens[i].text
                    ),
                ));
            }
            block.push(tokens[i].clone());
            i += 1;
        }
        self.dispatch_block(section, &block)
    }

    /// Parse one section's full token block with that section's parser.
    fn dispatch_block(&mut self, section: Section, block: &[Token]) -> Result<(), LpError> {
        match section {
            Section::Objective => self.parse_objective(block),
            Section::Constraints => self.parse_constraints(block),
            Section::Bounds => self.parse_bounds(block),
            Section::Generals => self.mark_integrals(block, false),
            Section::Binaries => self.mark_integrals(block, true),
            Section::Top => Ok(()),
        }
    }

    /// Index of the column named `name`, creating it (with default bounds) on first reference.
    fn column(&mut self, name: &str) -> usize {
        if let Some(&j) = self.col_index.get(name) {
            return j;
        }
        let j = self.cols.len();
        self.col_index.insert(name.to_string(), j);
        self.cols.push(ColData {
            name: name.to_string(),
            obj: 0.0,
            lower: None,
            upper: None,
            var_type: VarType::Continuous,
        });
        j
    }

    /// Parse the objective block: an optional `label:` then a signed linear expression. Coefficients
    /// land on the columns' `obj` field; a bare constant becomes the objective offset.
    fn parse_objective(&mut self, block: &[Token]) -> Result<(), LpError> {
        let rest = strip_label(block);
        if rest.is_empty() {
            // An empty objective (e.g. `Minimize` with nothing) is a valid zero objective.
            return Ok(());
        }
        let (terms, constant) = self.parse_expr(rest)?;
        for (j, coef) in terms {
            self.cols[j].obj += coef;
        }
        self.obj_offset += constant;
        Ok(())
    }

    /// Parse the constraints block: split it into individual constraints on relation boundaries and
    /// parse each. A constraint is `[name:] expr rel rhs`, or the ranged `lo rel expr rel hi`.
    fn parse_constraints(&mut self, block: &[Token]) -> Result<(), LpError> {
        for stmt in split_constraints(block) {
            self.parse_constraint(stmt)?;
        }
        Ok(())
    }

    /// Parse one constraint statement into a [`ConstraintData`] and store it.
    fn parse_constraint(&mut self, stmt: &[Token]) -> Result<(), LpError> {
        let line = stmt.first().map(|t| t.line).unwrap_or(0);
        let (label, rest) = take_label(stmt);

        // Find the relation operator(s). One → single-sided; two → ranged (`lo rel expr rel hi`).
        let rel_positions: Vec<usize> = rest
            .iter()
            .enumerate()
            .filter(|(_, t)| as_rel(&t.text).is_some())
            .map(|(k, _)| k)
            .collect();

        let (lower, upper, terms) = match rel_positions.as_slice() {
            [pos] => {
                let rel = as_rel(&rest[*pos].text).expect("checked");
                let (terms, lhs_const) = self.parse_expr(&rest[..*pos])?;
                let rhs = parse_number_tokens(&rest[*pos + 1..], line)? - lhs_const;
                let (lo, hi) = match rel {
                    Rel::Le => (f64::NEG_INFINITY, rhs),
                    Rel::Ge => (rhs, f64::INFINITY),
                    Rel::Eq => (rhs, rhs),
                };
                (lo, hi, terms)
            }
            [p1, p2] => {
                // Ranged: `lo rel expr rel hi`. Both relations must point the same way.
                let r1 = as_rel(&rest[*p1].text).expect("checked");
                let r2 = as_rel(&rest[*p2].text).expect("checked");
                if r1 == Rel::Eq || r2 == Rel::Eq || r1 != r2 {
                    return Err(LpError::at(
                        line,
                        "ranged constraint must use two same-direction `<=` or `>=` relations",
                    ));
                }
                let lo_val = parse_number_tokens(&rest[..*p1], line)?;
                let (terms, mid_const) = self.parse_expr(&rest[*p1 + 1..*p2])?;
                let hi_val = parse_number_tokens(&rest[*p2 + 1..], line)?;
                // For `a <= expr <= b` the window is [a, b]; for `>=` it is reversed.
                let (lo, hi) = if r1 == Rel::Le {
                    (lo_val - mid_const, hi_val - mid_const)
                } else {
                    (hi_val - mid_const, lo_val - mid_const)
                };
                (lo, hi, terms)
            }
            [] => {
                return Err(LpError::at(
                    line,
                    "constraint has no relation (expected <=, >=, or =)",
                ));
            }
            _ => {
                return Err(LpError::at(line, "constraint has more than two relations"));
            }
        };

        let name = match label {
            Some(name) => {
                if self.constraint_names.contains_key(&name) {
                    return Err(LpError::at(
                        line,
                        format!("duplicate constraint name {name:?}"),
                    ));
                }
                name
            }
            None => {
                self.auto_constraint_seq += 1;
                format!("c{}", self.auto_constraint_seq)
            }
        };
        let idx = self.constraints.len();
        self.constraint_names.insert(name.clone(), idx);
        self.constraints.push(ConstraintData {
            name,
            terms,
            lower,
            upper,
        });
        Ok(())
    }

    /// Parse the `Bounds` block: each statement bounds one variable. Forms: `lo <= x <= hi`,
    /// `x <= hi`, `x >= lo`, `lo <= x`, `x = v`, `x free`. `inf`/`infinity` (optionally signed) are
    /// the infinite bounds.
    fn parse_bounds(&mut self, block: &[Token]) -> Result<(), LpError> {
        for stmt in split_bounds(block) {
            self.parse_bound(stmt)?;
        }
        Ok(())
    }

    fn parse_bound(&mut self, stmt: &[Token]) -> Result<(), LpError> {
        let line = stmt.first().map(|t| t.line).unwrap_or(0);
        // `x free`
        if stmt.len() == 2 && stmt[1].text.eq_ignore_ascii_case("free") {
            let j = self.column(&stmt[0].text);
            self.cols[j].lower = Some(f64::NEG_INFINITY);
            self.cols[j].upper = Some(f64::INFINITY);
            return Ok(());
        }
        let rels: Vec<usize> = stmt
            .iter()
            .enumerate()
            .filter(|(_, t)| as_rel(&t.text).is_some())
            .map(|(k, _)| k)
            .collect();
        match rels.as_slice() {
            // `x = v`  /  `x <= hi`  /  `x >= lo`  /  `lo <= x`  /  `v >= x`
            [pos] => {
                let rel = as_rel(&stmt[*pos].text).expect("checked");
                let left = &stmt[..*pos];
                let right = &stmt[*pos + 1..];
                // Exactly one side is the variable, the other a number.
                let (var, num, var_on_left) = if left.len() == 1 && is_name(&left[0].text) {
                    (&left[0], right, true)
                } else if right.len() == 1 && is_name(&right[0].text) {
                    (&right[0], left, false)
                } else {
                    return Err(LpError::at(
                        line,
                        "malformed bound (expected `var rel value`)",
                    ));
                };
                let value = parse_number_tokens(num, line)?;
                let j = self.column(&var.text);
                // Normalize the relation so it reads variable-on-left.
                let eff = if var_on_left { rel } else { flip(rel) };
                match eff {
                    Rel::Le => self.cols[j].upper = Some(value),
                    Rel::Ge => self.cols[j].lower = Some(value),
                    Rel::Eq => {
                        self.cols[j].lower = Some(value);
                        self.cols[j].upper = Some(value);
                    }
                }
                Ok(())
            }
            // `lo <= x <= hi` (or `>=` reversed).
            [p1, p2] => {
                let r1 = as_rel(&stmt[*p1].text).expect("checked");
                let mid = &stmt[*p1 + 1..*p2];
                if mid.len() != 1 || !is_name(&mid[0].text) {
                    return Err(LpError::at(
                        line,
                        "malformed double bound (expected `lo <= x <= hi`)",
                    ));
                }
                let a = parse_number_tokens(&stmt[..*p1], line)?;
                let b = parse_number_tokens(&stmt[*p2 + 1..], line)?;
                let j = self.column(&mid[0].text);
                let (lo, hi) = if r1 == Rel::Le { (a, b) } else { (b, a) };
                self.cols[j].lower = Some(lo);
                self.cols[j].upper = Some(hi);
                Ok(())
            }
            _ => Err(LpError::at(line, "malformed bound")),
        }
    }

    /// Mark variables in a `General`/`Binary` block. Records the integrality in the column's
    /// [`VarType`] — `Binary` for a `Binary` block, `Integer` for `General`/`Integer` — and,
    /// for a binary, applies the `[0, 1]` box if the file did not give explicit bounds. Bounds are
    /// otherwise untouched, so the LP relaxation is unchanged.
    fn mark_integrals(&mut self, block: &[Token], binary: bool) -> Result<(), LpError> {
        for t in block {
            if !is_name(&t.text) {
                return Err(LpError::at(
                    t.line,
                    format!("expected a variable name, found {:?}", t.text),
                ));
            }
            let j = self.column(&t.text);
            if binary {
                self.cols[j].var_type = VarType::Binary;
                if self.cols[j].lower.is_none() {
                    self.cols[j].lower = Some(0.0);
                }
                if self.cols[j].upper.is_none() {
                    self.cols[j].upper = Some(1.0);
                }
            } else if matches!(self.cols[j].var_type, VarType::Continuous) {
                self.cols[j].var_type = VarType::Integer;
            }
        }
        Ok(())
    }

    /// Parse a signed linear expression (`2 x1 + 3 x2 - x3 + 5`) into `(terms, constant)`. A term is
    /// an optional coefficient times a variable name; a bare number is folded into the constant.
    ///
    /// State: `sign` is the sign for the next coefficient/term (set by a `+`/`-` token, reset to `+`
    /// after each term). `pending_coef` holds a number already seen that has not yet been bound to a
    /// variable — it becomes a term's coefficient if a name follows, or a constant otherwise.
    fn parse_expr(&mut self, tokens: &[Token]) -> Result<(Vec<(usize, f64)>, f64), LpError> {
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let mut constant = 0.0;
        let mut sign = 1.0;
        let mut pending_coef: Option<f64> = None;

        for t in tokens {
            match t.text.as_str() {
                "+" | "-" => {
                    // A new sign starts a new term; any unbound number was a standalone constant.
                    if let Some(c) = pending_coef.take() {
                        constant += c;
                    }
                    sign = if t.text == "-" { -1.0 } else { 1.0 };
                }
                word => {
                    if let Some(num) = parse_num(word) {
                        // A number, optionally after another number (the prior was a constant).
                        if let Some(c) = pending_coef.take() {
                            constant += c;
                        }
                        pending_coef = Some(sign * num);
                        sign = 1.0;
                    } else if is_name(word) {
                        let coef = pending_coef.take().unwrap_or(sign);
                        let j = self.column(word);
                        terms.push((j, coef));
                        sign = 1.0;
                    } else {
                        return Err(LpError::at(
                            t.line,
                            format!("unexpected token {:?}", t.text),
                        ));
                    }
                }
            }
        }
        // A trailing number with no variable is a constant.
        if let Some(c) = pending_coef {
            constant += c;
        }
        Ok((terms, constant))
    }

    fn finish(self) -> Result<Model, LpError> {
        if self.cols.is_empty() {
            return Err(LpError::bare("empty model (no variables)"));
        }
        let m = self.constraints.len();
        let n = self.cols.len();

        let mut row_lower = Vec::with_capacity(m);
        let mut row_upper = Vec::with_capacity(m);
        let mut row_names = Vec::with_capacity(m);

        // Build A column-major (CSC) from the per-constraint term lists: gather each column's
        // (row, value) entries, summing duplicate terms in a row.
        let mut col_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (i, c) in self.constraints.iter().enumerate() {
            row_lower.push(c.lower);
            row_upper.push(c.upper);
            row_names.push(c.name.clone());
            let mut by_col: HashMap<usize, f64> = HashMap::new();
            for &(j, v) in &c.terms {
                *by_col.entry(j).or_insert(0.0) += v;
            }
            for (j, v) in by_col {
                col_entries[j].push((i, v));
            }
        }

        let mut obj = Vec::with_capacity(n);
        let mut col_lower = Vec::with_capacity(n);
        let mut col_upper = Vec::with_capacity(n);
        let mut col_names = Vec::with_capacity(n);
        let mut col_type = Vec::with_capacity(n);
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut val = Vec::new();

        col_ptr.push(0);
        for (j, col) in self.cols.iter().enumerate() {
            obj.push(col.obj);
            col_lower.push(col.lower.unwrap_or(0.0));
            col_upper.push(col.upper.unwrap_or(f64::INFINITY));
            col_names.push(col.name.clone());
            col_type.push(col.var_type);
            let mut entries = std::mem::take(&mut col_entries[j]);
            entries.sort_unstable_by_key(|&(r, _)| r);
            for (r, v) in entries {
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
            // Per-column integrality: continuous unless a General/Integer or Binary section
            // marked it. Bounds are unchanged, so the LP relaxation is byte-identical.
            col_type,
            col_names,
            row_names,
        })
    }
}

/// Match a section keyword (possibly multi-word) at the start of `tokens`. Returns the section and
/// the number of tokens consumed. Recognizes the common spellings/aliases, case-insensitively.
fn match_section_keyword(tokens: &[Token]) -> Option<(Section, usize)> {
    let w = |k: usize| tokens.get(k).map(|t| t.text.to_ascii_lowercase());
    let first = w(0)?;
    match first.as_str() {
        "maximize" | "maximise" | "max" => Some((Section::Objective, 1)),
        "minimize" | "minimise" | "min" => Some((Section::Objective, 1)),
        "bounds" | "bound" => Some((Section::Bounds, 1)),
        "general" | "generals" | "gen" | "integer" | "integers" => Some((Section::Generals, 1)),
        "binary" | "binaries" | "bin" => Some((Section::Binaries, 1)),
        // Multi-word "subject to" / "subj to"; single-token "st" / "s.t." aliases.
        "subject" | "subj" => {
            if w(1).as_deref() == Some("to") {
                Some((Section::Constraints, 2))
            } else {
                None
            }
        }
        "st" | "s.t." => Some((Section::Constraints, 1)),
        _ => None,
    }
}

/// If the token slice begins with a `label:` (a name token immediately followed by, or ending in,
/// `:`), return the label text and the remaining tokens; otherwise `(None, all)`.
fn take_label(tokens: &[Token]) -> (Option<String>, &[Token]) {
    if let Some(first) = tokens.first() {
        // Form 1: the colon rides on the name token (`c1:`).
        if let Some(name) = first.text.strip_suffix(':')
            && !name.is_empty()
        {
            return (Some(name.to_string()), &tokens[1..]);
        }
        // Form 2: the colon is its own token (`c1` `:`).
        if tokens.len() >= 2 && tokens[1].text == ":" && is_name(&first.text) {
            return (Some(first.text.clone()), &tokens[2..]);
        }
    }
    (None, tokens)
}

/// Drop a leading `label:` if present, returning the rest (used by the objective, which has no name).
fn strip_label(tokens: &[Token]) -> &[Token] {
    take_label(tokens).1
}

/// Map an objective keyword to its [`Sense`] (defaults to minimize for anything unrecognized, which
/// cannot happen — the caller only passes a matched objective keyword).
fn objective_sense(keyword: &str) -> Sense {
    match keyword.to_ascii_lowercase().as_str() {
        "maximize" | "maximise" | "max" => Sense::Maximize,
        _ => Sense::Minimize,
    }
}

/// The relation an operator token denotes, if it is one.
fn as_rel(text: &str) -> Option<Rel> {
    match text {
        "<=" | "=<" | "<" => Some(Rel::Le),
        ">=" | "=>" | ">" => Some(Rel::Ge),
        "=" => Some(Rel::Eq),
        _ => None,
    }
}

/// Flip a relation's direction (for normalizing `value rel var` to `var rel value`).
fn flip(rel: Rel) -> Rel {
    match rel {
        Rel::Le => Rel::Ge,
        Rel::Ge => Rel::Le,
        Rel::Eq => Rel::Eq,
    }
}

/// Whether `text` is a valid variable name (not a number, not empty, not a stray `:`/operator).
/// LP-format names start with a letter or one of `!"#$%&()/,;?@_'`{}|~`, but for the common subset
/// we accept any token that is not a number and not punctuation we treat specially.
fn is_name(text: &str) -> bool {
    !text.is_empty()
        && text != ":"
        && parse_num(text).is_none()
        && !text.eq_ignore_ascii_case("inf")
        && !text.eq_ignore_ascii_case("infinity")
}

/// Parse a numeric literal (LP format allows `inf`/`infinity` only via the dedicated number-token
/// reader, not here — a bare `inf` is handled in [`parse_number_tokens`]).
fn parse_num(text: &str) -> Option<f64> {
    text.parse::<f64>().ok()
}

/// Parse a (possibly signed) numeric RHS / bound value spread across one or more tokens, accepting
/// `inf` / `infinity` / `-inf` etc. Examples: `["4"]`, `["-", "1"]`, `["+", "inf"]`, `["-inf"]`.
fn parse_number_tokens(tokens: &[Token], line: usize) -> Result<f64, LpError> {
    let mut sign = 1.0;
    let mut value: Option<f64> = None;
    for t in tokens {
        match t.text.as_str() {
            "+" => {}
            "-" => sign = -sign,
            word => {
                if value.is_some() {
                    return Err(LpError::at(line, "expected a single numeric value"));
                }
                let lower = word.to_ascii_lowercase();
                // A sign may ride on the token itself (`-inf`, `-4`).
                let (tok_sign, body) = match lower.strip_prefix('-') {
                    Some(rest) => (-1.0, rest),
                    None => (1.0, lower.strip_prefix('+').unwrap_or(&lower)),
                };
                let v = if body == "inf" || body == "infinity" {
                    f64::INFINITY
                } else {
                    parse_num(body).ok_or_else(|| {
                        LpError::at(line, format!("expected a number, found {:?}", t.text))
                    })?
                };
                value = Some(tok_sign * v);
            }
        }
    }
    let v = value.ok_or_else(|| LpError::at(line, "expected a numeric value"))?;
    Ok(sign * v)
}

/// Split a constraints block into individual constraint statements.
///
/// Each constraint has the shape `[label:] linexpr rel rhs` or the ranged `rhs rel linexpr rel rhs`.
/// We scan with a tiny state machine: a constraint completes once it has consumed `rel <value>` for
/// its **last** relation. The number of relations a constraint takes is decided by whether it began
/// with a bare value (ranged → 2 relations) or an expression (single → 1 relation). After the
/// closing value, the next token starts a new constraint.
fn split_constraints(block: &[Token]) -> Vec<&[Token]> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut k = 0;
    while k < block.len() {
        // A ranged constraint starts (after any `label:`) with a value then a relation; a single one
        // starts with the expression and has exactly one relation. Decide the relation budget from
        // the first non-label token.
        //
        // A LEADING VALUE IS NOT ENOUGH, because a term may carry an explicit coefficient: the
        // expression `+2 y +3 x <= 300` opens with a value in exactly the way `3 <= x + y <= 8`
        // does. The two are told apart by what follows that value — a relation for a range, a
        // variable name for a coefficient — which is the same peek `split_bounds` makes for the
        // same ambiguity. Deciding on the value alone spends a budget of 2 on a single-sided row,
        // so the splitter runs on past its relation and swallows the NEXT constraint into the same
        // statement; the misread then surfaces as a parse error on the first row rather than as a
        // wrong model, because that row's terms are handed to the ranged branch as its lower bound.
        // Writers that emit a bare leading coefficient are ordinary (`lp-solvers`, which is how
        // good_lp serializes, does it for every term), so this reached every model with more than
        // one such row.
        let after_label = strip_label(&block[start..]);
        let ranged = starts_with_value(after_label)
            && after_label
                .get(value_token_span(after_label))
                .is_some_and(|t| as_rel(&t.text).is_some());
        let budget = if ranged { 2 } else { 1 };
        let mut rels = 0;
        // Advance to the end of this constraint: past `budget` relations and the value following
        // the last relation.
        while k < block.len() {
            if as_rel(&block[k].text).is_some() {
                rels += 1;
                if rels == budget {
                    // Consume the relation and its (signed) value, then stop.
                    k += 1;
                    k += value_token_span(&block[k..]);
                    break;
                }
            }
            k += 1;
        }
        out.push(&block[start..k]);
        start = k;
    }
    out
}

/// Split a bounds block into individual bound statements (`var rel value`, `lo rel var rel hi`,
/// `var = v`, or `var free`). One bound per statement; `free` closes immediately.
///
/// A statement that begins with a value could be either `lo rel var` (one relation — a lower-only
/// bound with no upper) or `lo rel var rel hi` (two relations — a full double bound). We decide by
/// looking at the token immediately *after* the first-seen variable name: if it is another
/// relation, it is a double bound; otherwise the statement is complete after the first relation.
fn split_bounds(block: &[Token]) -> Vec<&[Token]> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut k = 0;
    while k < block.len() {
        // `free` form: `var free` — two tokens.
        if k + 1 < block.len() && block[k + 1].text.eq_ignore_ascii_case("free") {
            out.push(&block[start..=k + 1]);
            k += 2;
            start = k;
            continue;
        }
        // Determine the relation budget.  A statement beginning with a value is either
        // `lo rel var` (1-relation lower-only bound) or `lo rel var rel hi` (2-relation double
        // bound).  We peek ahead to disambiguate: after the first relation + variable, if the
        // next token is another relation we have a double bound; otherwise budget is 1.
        let budget = if starts_with_value(&block[start..]) {
            // Scan forward to find the first relation and the token after the variable that follows
            // it.  If that token is also a relation, this is a double bound.
            let mut peek = start;
            let mut is_double = false;
            while peek < block.len() {
                if as_rel(&block[peek].text).is_some() {
                    // The next token should be the variable name.  Check the one after it.
                    let var_pos = peek + 1;
                    let after_var = peek + 2;
                    if var_pos < block.len()
                        && is_name(&block[var_pos].text)
                        && after_var < block.len()
                        && as_rel(&block[after_var].text).is_some()
                    {
                        is_double = true;
                    }
                    break;
                }
                peek += 1;
            }
            if is_double { 2 } else { 1 }
        } else {
            1
        };
        let mut rels = 0;
        while k < block.len() {
            if as_rel(&block[k].text).is_some() {
                rels += 1;
                if rels == budget {
                    k += 1;
                    k += value_token_span(&block[k..]);
                    break;
                }
            }
            k += 1;
        }
        // A bound with no relation (shouldn't happen, but guard against an infinite loop).
        if k == start {
            k += 1;
        }
        out.push(&block[start..k]);
        start = k;
    }
    out
}

/// Whether a statement begins with a numeric value (so it is a ranged constraint / double bound).
/// A leading sign followed by a number also counts.
fn starts_with_value(tokens: &[Token]) -> bool {
    let mut i = 0;
    if i < tokens.len() && (tokens[i].text == "+" || tokens[i].text == "-") {
        i += 1;
    }
    tokens.get(i).is_some_and(|t| {
        parse_num(&t.text).is_some()
            || t.text.eq_ignore_ascii_case("inf")
            || t.text.eq_ignore_ascii_case("infinity")
    })
}

/// Number of tokens making up a (possibly signed) value starting at `tokens[0]`: an optional sign
/// token plus the number token.
fn value_token_span(tokens: &[Token]) -> usize {
    let mut i = 0;
    while i < tokens.len() && (tokens[i].text == "+" || tokens[i].text == "-") {
        i += 1;
    }
    // The number itself.
    if i < tokens.len() { i + 1 } else { i }
}
