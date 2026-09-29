//! The flat file (`.efl`): a flat model written by the Python frontend, for einheit to solve.
//!
//! Where the model file holds a model with no data, the flat file holds what binding produced:
//! the columns, the rows, the objective. It is how a frontend that solves through einheit hands
//! over each model it builds, one per round of a cut or column loop. The layout is deterministic
//! CBOR under the self-describe tag:
//!
//! ```text
//! ["einheit_form/flat", 1, {"columns": [[name, var, lb, ub, vtype], …],
//!                          "rows": [[name, [[col, coef], …], lo, hi], …],
//!                          "sense": "min" | "max", "objective": [[col, coef], …], "offset": f}]
//! ```

use einheit_lp::{Sense, VarType};

use crate::cbor::{self, Value};
use crate::flatten::{Column, FlatModel, Row};
use crate::ir::{ArtifactError, SELF_DESCRIBE};

/// The flat file's format tag.
pub const FLAT_TAG: &str = "einheit_form/flat";
/// The flat file version this reader understands.
pub const FLAT_VERSION: i64 = 1;

fn bad<T>(message: impl Into<String>) -> Result<T, ArtifactError> {
    Err(ArtifactError(message.into()))
}

fn text(value: &Value, what: &str) -> Result<String, ArtifactError> {
    value
        .as_text()
        .map(str::to_owned)
        .ok_or_else(|| ArtifactError(format!("{what} is text")))
}

fn number(value: &Value, what: &str) -> Result<f64, ArtifactError> {
    match value {
        Value::Float(v) => Ok(*v),
        Value::Int(v) => Ok(*v as f64),
        _ => bad(format!("{what} is a number")),
    }
}

fn terms(value: &Value, what: &str) -> Result<Vec<(u32, f64)>, ArtifactError> {
    let Some(items) = value.as_array() else {
        return bad(format!("{what} is a list of [column, coefficient]"));
    };
    items
        .iter()
        .map(|pair| {
            let Some([col, coef]) = pair.as_array() else {
                return bad(format!("a term of {what} is [column, coefficient]"));
            };
            let Value::Int(col) = col else {
                return bad(format!("a column of {what} is an index"));
            };
            let col = u32::try_from(*col).map_err(|_| ArtifactError(format!("{what}: {col}")))?;
            Ok((col, number(coef, what)?))
        })
        .collect()
}

impl FlatModel {
    /// Decode a flat file.
    ///
    /// # Errors
    /// [`ArtifactError`] unless the bytes are a flat file of [`FLAT_VERSION`] whose every term
    /// names an existing column.
    pub fn decode(bytes: &[u8]) -> Result<FlatModel, ArtifactError> {
        let Value::Tag(SELF_DESCRIBE, body) = cbor::decode(bytes)? else {
            return bad("a flat file opens with the self-describe tag 55799");
        };
        let Some([tag, version, flat]) = body.as_array() else {
            return bad("a flat file is [format, version, body]");
        };
        if tag.as_text() != Some(FLAT_TAG) || *version != Value::Int(FLAT_VERSION) {
            return bad(format!(
                "not an einheit_form flat file of version {FLAT_VERSION}"
            ));
        }
        let keys: Vec<Option<&str>> = flat
            .as_map()
            .unwrap_or_default()
            .iter()
            .map(|(k, _)| k.as_text())
            .collect();
        let expected = ["columns", "rows", "sense", "objective", "offset"];
        if keys.len() != expected.len() || !expected.iter().all(|k| keys.contains(&Some(k))) {
            return bad(
                "a flat file's body holds exactly columns, rows, sense, objective and offset",
            );
        }
        let field = |key: &str| {
            flat.get(key)
                .ok_or_else(|| ArtifactError(format!("a flat file holds {key}")))
        };
        let mut columns = Vec::new();
        for column in field("columns")?.as_array().unwrap_or_default() {
            let Some([name, var, lb, ub, vtype]) = column.as_array() else {
                return bad("a column is [name, var, lb, ub, vtype]");
            };
            columns.push(Column {
                name: text(name, "a column's name")?,
                var: text(var, "a column's variable")?,
                lb: number(lb, "a column's lower bound")?,
                ub: number(ub, "a column's upper bound")?,
                vtype: match vtype.as_text() {
                    Some("cont") => VarType::Continuous,
                    Some("int") => VarType::Integer,
                    Some("bin") => VarType::Binary,
                    _ => return bad("a column's type is cont, int or bin"),
                },
            });
        }
        let mut rows = Vec::new();
        for row in field("rows")?.as_array().unwrap_or_default() {
            let Some([name, coeffs, lo, hi]) = row.as_array() else {
                return bad("a row is [name, terms, lo, hi]");
            };
            rows.push(Row {
                name: text(name, "a row's name")?,
                coeffs: terms(coeffs, "a row")?,
                lo: number(lo, "a row's lower side")?,
                hi: number(hi, "a row's upper side")?,
            });
        }
        let sense = match field("sense")?.as_text() {
            Some("min") => Sense::Minimize,
            Some("max") => Sense::Maximize,
            _ => return bad("the sense is min or max"),
        };
        let objective = terms(field("objective")?, "the objective")?;
        let offset = number(field("offset")?, "the offset")?;
        let width = columns.len();
        let in_range = |terms: &[(u32, f64)]| terms.iter().all(|&(c, _)| (c as usize) < width);
        if !rows.iter().all(|r| in_range(&r.coeffs)) || !in_range(&objective) {
            return bad("a term names a column the flat file does not hold");
        }
        Ok(FlatModel {
            columns,
            rows,
            sense,
            objective,
            offset,
        })
    }
}
