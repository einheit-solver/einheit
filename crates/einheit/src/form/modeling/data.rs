//! The data file — the instance data a model is flattened against.
//!
//! `55799(["einheit_form/data", 1, "<model fingerprint>", {name: entry, …}])`, where an entry is
//! `{"set": [element, …]}` (members in their meaningful order) or `{"param": {key: value, …}}`.
//! An element is text, an integer, or an array of elements for a member of a product set; a
//! scalar parameter's one key is the empty array. The file names the fingerprint of the model it
//! was bound for, and [`crate::form::modeling::flatten()`] refuses to pair it with any other model.

use std::collections::HashMap;
use std::sync::Arc;

use crate::form::modeling::cbor::{self, Value};
use crate::form::modeling::ir::{ArtifactError, SELF_DESCRIBE};

/// The data format version this reader understands.
pub const DATA_VERSION: i64 = 1;

/// The format tag a data file's body opens with.
pub const DATA_TAG: &str = "einheit_form/data";

/// A set element: a text or integer key, or a tuple with one component per product axis.
pub use einheit_plugin_sdk::form::Elem;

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
        if tag.as_text() != Some(DATA_TAG) || *version != Value::Int(DATA_VERSION) {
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
        Value::Text(s) => Ok(Elem::Text(Arc::from(s.as_str()))),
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

/// `elem` as CBOR: text, an integer, or an array of elements.
#[must_use]
pub fn elem_value(elem: &Elem) -> Value {
    match elem {
        Elem::Text(s) => Value::Text(s.to_string()),
        Elem::Int(i) => Value::Int(*i),
        Elem::Tuple(parts) => Value::Array(parts.iter().map(elem_value).collect()),
    }
}

/// The data file for a bind of the model with fingerprint `model_fingerprint`: every set's members
/// in order, every parameter's entries.
///
/// # Panics
/// On a NaN parameter value, which bind never produces.
#[must_use]
pub fn encode_data(
    model_fingerprint: &str,
    sets: &[(String, Vec<Elem>)],
    params: &[(String, Vec<(Elem, f64)>)],
) -> Vec<u8> {
    let mut entries = Vec::with_capacity(sets.len() + params.len());
    for (name, members) in sets {
        entries.push((
            Value::Text(name.clone()),
            Value::Map(vec![(
                Value::Text("set".to_owned()),
                Value::Array(members.iter().map(elem_value).collect()),
            )]),
        ));
    }
    for (name, table) in params {
        entries.push((
            Value::Text(name.clone()),
            Value::Map(vec![(
                Value::Text("param".to_owned()),
                Value::Map(
                    table
                        .iter()
                        .map(|(k, v)| (elem_value(k), Value::Float(*v)))
                        .collect(),
                ),
            )]),
        ));
    }
    let body = Value::Array(vec![
        Value::Text(DATA_TAG.to_owned()),
        Value::Int(DATA_VERSION),
        Value::Text(model_fingerprint.to_owned()),
        Value::Map(entries),
    ]);
    let mut out = Vec::new();
    cbor::encode(&Value::Tag(SELF_DESCRIBE, Box::new(body)), &mut out);
    out
}
