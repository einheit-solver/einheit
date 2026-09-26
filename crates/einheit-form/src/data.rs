//! The data file — the instance data a model is flattened against.
//!
//! `55799(["einheit_form/data", 1, "<model fingerprint>", {name: entry, …}])`, where an entry is
//! `{"set": [element, …]}` (members in their meaningful order) or `{"param": {key: value, …}}`.
//! An element is text, an integer, or an array of elements for a member of a product set; a
//! scalar parameter's one key is the empty array. The file names the fingerprint of the model it
//! was bound for, and [`crate::flatten()`] refuses to pair it with any other model.

use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use crate::cbor::{self, Value};
use crate::ir::{ArtifactError, SELF_DESCRIBE};

/// The data format version this reader understands.
pub const DATA_VERSION: i64 = 1;

/// A set element: a text or integer key, or a tuple with one component per product axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Elem {
    /// A text key.
    Text(Rc<str>),
    /// An integer key.
    Int(i64),
    /// A member of a product set; the unit set's one member is the empty tuple.
    Tuple(Rc<[Elem]>),
}

impl Elem {
    /// The unit set's member, `()`.
    #[must_use]
    pub fn unit() -> Elem {
        Elem::Tuple(Rc::from(Vec::new()))
    }

    /// Whether this is the empty tuple `()`.
    #[must_use]
    pub fn is_unit(&self) -> bool {
        matches!(self, Elem::Tuple(parts) if parts.is_empty())
    }
}

impl fmt::Display for Elem {
    /// The key text inside a flat row or column name: `x[u,v]`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Elem::Text(s) => f.write_str(s),
            Elem::Int(i) => write!(f, "{i}"),
            Elem::Tuple(parts) => {
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{part}")?;
                }
                Ok(())
            }
        }
    }
}

/// One leaf's data.
#[derive(Debug, Clone)]
pub enum Entry {
    /// A set's members, in order.
    Set(Vec<Elem>),
    /// A parameter's entries.
    Param(Vec<(Elem, f64)>),
}

/// A decoded data file.
#[derive(Debug, Clone)]
pub struct Data {
    /// The fingerprint of the model the data was bound for.
    pub model: String,
    /// Every leaf's data, by declaration name.
    pub entries: HashMap<String, Entry>,
}

fn bad<T>(message: impl Into<String>) -> Result<T, ArtifactError> {
    Err(ArtifactError(message.into()))
}

impl Data {
    /// Decode a data file.
    ///
    /// # Errors
    /// [`ArtifactError`] unless the file is canonical CBOR in the data format of [`DATA_VERSION`].
    pub fn decode(bytes: &[u8]) -> Result<Data, ArtifactError> {
        let Value::Tag(SELF_DESCRIBE, body) = cbor::decode(bytes)? else {
            return bad("a data file opens with the self-describe tag 55799");
        };
        let [tag, version, model, entries] = body.as_array().unwrap_or_default() else {
            return bad("a data file is [format, version, model, entries]");
        };
        if tag.as_text() != Some("einheit_form/data") || *version != Value::Int(DATA_VERSION) {
            return bad(format!(
                "not an einheit_form data file of version {DATA_VERSION}"
            ));
        }
        let (Some(model), Some(entries)) = (model.as_text(), entries.as_map()) else {
            return bad("a data file names its model and maps names to entries");
        };
        let mut decoded = HashMap::with_capacity(entries.len());
        for (name, entry) in entries {
            let Some(name) = name.as_text() else {
                return bad("a data entry's name is text");
            };
            let parsed = match entry.as_map() {
                Some([(k, Value::Array(members))]) if k.as_text() == Some("set") => {
                    Entry::Set(members.iter().map(elem).collect::<Result<_, _>>()?)
                }
                Some([(k, Value::Map(table))]) if k.as_text() == Some("param") => {
                    let mut values = Vec::with_capacity(table.len());
                    for (key, value) in table {
                        let Value::Float(v) = value else {
                            return bad(format!("parameter {name} holds {value:?}"));
                        };
                        values.push((elem(key)?, *v));
                    }
                    Entry::Param(values)
                }
                _ => {
                    return bad(format!(
                        "data entry {name} is not {{set: …}} or {{param: …}}"
                    ));
                }
            };
            decoded.insert(name.to_owned(), parsed);
        }
        Ok(Data {
            model: model.to_owned(),
            entries: decoded,
        })
    }
}

fn elem(value: &Value) -> Result<Elem, ArtifactError> {
    match value {
        Value::Text(s) => Ok(Elem::Text(Rc::from(s.as_str()))),
        Value::Int(i) => Ok(Elem::Int(*i)),
        Value::Array(parts) => Ok(Elem::Tuple(
            parts
                .iter()
                .map(elem)
                .collect::<Result<Vec<_>, _>>()?
                .into(),
        )),
        _ => bad(format!("{value:?} is not an element")),
    }
}
