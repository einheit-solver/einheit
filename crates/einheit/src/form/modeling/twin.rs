//! The JSON twins of the model and data files — the same content as the binary files, for a human
//! to read and diff.
//!
//! The model twin holds the same header and body as the model file, one node per line. An
//! attribute float is written as the shortest decimal that reads back to it, always with a
//! decimal point or an exponent so it never reads back as an integer, and an infinite one as
//! `{"f": "inf"}` / `{"f": "-inf"}`, which JSON cannot spell. Text is ASCII, other characters
//! escaped. The data twin writes a parameter as `[key, value]` pairs in the canonical key order,
//! since a JSON object cannot be keyed by an array.
//!
//! Both are written exactly as the Python package wrote them before this crate held the encoder,
//! so a twin committed beside a model does not change.

use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use crate::form::modeling::cbor;
use crate::form::modeling::data::Elem;
use crate::form::modeling::graph::{BODY_TAG, Graph};
use crate::form::modeling::ir::{Atom, Attr, FORMAT_VERSION, hex};

/// `value` as Python's `repr` writes a float: the shortest decimal that reads back to it, fixed
/// notation for exponents from -4 to 15 and scientific otherwise (`1e-05`, `1e+16`).
#[must_use]
pub fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned();
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("`{:e}` writes an exponent");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let point = usize::try_from(exponent).expect("non-negative") + 1;
            if digits.len() <= point {
                out.push_str(&digits);
                out.push_str(&"0".repeat(point - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..point]);
                out.push('.');
                out.push_str(&digits[point..]);
            }
        } else {
            out.push_str("0.");
            out.push_str(&"0".repeat(usize::try_from(-exponent - 1).expect("positive")));
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let sign = if exponent < 0 { '-' } else { '+' };
        let _ = write!(out, "e{sign}{:02}", exponent.abs());
    }
    out
}

/// `text` as Python's `json.dumps` writes a string: quoted, ASCII only.
#[must_use]
pub fn json_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c.is_ascii() && (c as u32) >= 0x20 => out.push(c),
            c => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
    out
}

/// A float as JSON in a twin: `repr`, or `{"f": "inf"}` for an infinity.
fn json_float(value: f64) -> String {
    if value.is_infinite() {
        if value > 0.0 {
            r#"{"f": "inf"}"#.to_owned()
        } else {
            r#"{"f": "-inf"}"#.to_owned()
        }
    } else {
        float_repr(value)
    }
}

fn json_attr(value: &Attr) -> String {
    match value {
        Attr::Text(s) => json_str(s),
        Attr::Int(i) => i.to_string(),
        Attr::Float(f) => json_float(*f),
        Attr::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        Attr::Tuple(atoms) => {
            let items: Vec<String> = atoms
                .iter()
                .map(|a| match a {
                    Atom::Text(s) => json_str(s),
                    Atom::Int(i) => i.to_string(),
                })
                .collect();
            format!("[{}]", items.join(", "))
        }
    }
}

fn json_ints(items: impl IntoIterator<Item = usize>) -> String {
    let items: Vec<String> = items.into_iter().map(|i| i.to_string()).collect();
    format!("[{}]", items.join(", "))
}

/// The JSON twin of the model file of the sub-DAG under `roots`, its header naming `producer`.
#[must_use]
pub fn model_json(graph: &Graph, roots: &[u32], producer: &str) -> String {
    let order = graph.reachable(roots);
    let mut local = vec![0usize; graph.len()];
    for (i, &id) in order.iter().enumerate() {
        local[id as usize] = i;
    }
    let fingerprint = hex(&Sha256::digest(graph.encode_body(roots)));
    let mut lines = vec![
        "{".to_owned(),
        format!("  \"producer\": {},", json_str(producer)),
        format!("  \"fingerprint\": \"{fingerprint}\","),
        format!("  \"body\": [{}, {FORMAT_VERSION}, [", json_str(BODY_TAG)),
    ];
    for (i, &id) in order.iter().enumerate() {
        let comma = if i + 1 < order.len() { "," } else { "" };
        let attrs: Vec<String> = graph
            .attrs(id)
            .iter()
            .map(|(n, v)| format!("{}: {}", json_str(n), json_attr(v)))
            .collect();
        lines.push(format!(
            "    [{}, {}, {{{}}}]{comma}",
            json_str(graph.kind(id).name()),
            json_ints(graph.children(id).iter().map(|&c| local[c as usize])),
            attrs.join(", ")
        ));
    }
    lines.push(format!(
        "  ], {}]",
        json_ints(roots.iter().map(|&r| local[r as usize]))
    ));
    lines.push("}".to_owned());
    lines.join("\n") + "\n"
}

fn json_elem(elem: &Elem) -> String {
    match elem {
        Elem::Text(s) => json_str(s),
        Elem::Int(i) => i.to_string(),
        Elem::Tuple(parts) => {
            let items: Vec<String> = parts.iter().map(json_elem).collect();
            format!("[{}]", items.join(", "))
        }
    }
}

/// The JSON twin of a data file: every set's members in order, every parameter's entries in the
/// canonical key order, entries sorted by name.
#[must_use]
pub fn data_json(
    model_fingerprint: &str,
    sets: &[(String, Vec<Elem>)],
    params: &[(String, Vec<(Elem, f64)>)],
) -> String {
    let mut entries: Vec<(String, String)> = Vec::with_capacity(sets.len() + params.len());
    for (name, members) in sets {
        let items: Vec<String> = members.iter().map(json_elem).collect();
        entries.push((name.clone(), format!("{{\"set\": [{}]}}", items.join(", "))));
    }
    for (name, table) in params {
        let mut keyed: Vec<(Vec<u8>, String)> = table
            .iter()
            .map(|(key, value)| {
                let mut encoded = Vec::new();
                cbor::encode(&crate::form::modeling::data::elem_value(key), &mut encoded);
                (
                    encoded,
                    format!("[{}, {}]", json_elem(key), json_float(*value)),
                )
            })
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        let pairs: Vec<String> = keyed.into_iter().map(|(_, p)| p).collect();
        entries.push((
            name.clone(),
            format!("{{\"param\": [{}]}}", pairs.join(", ")),
        ));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut lines = vec![format!(
        "[{}, {}, {}, {{",
        json_str(crate::form::modeling::data::DATA_TAG),
        crate::form::modeling::data::DATA_VERSION,
        json_str(model_fingerprint)
    )];
    for (i, (name, entry)) in entries.iter().enumerate() {
        let comma = if i + 1 < entries.len() { "," } else { "" };
        lines.push(format!("  {}: {entry}{comma}", json_str(name)));
    }
    lines.push("}]".to_owned());
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_read_as_python_writes_them() {
        for (value, text) in [
            (1.0, "1.0"),
            (-2.5, "-2.5"),
            (0.1, "0.1"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.2345678901234568e17, "1.2345678901234568e+17"),
            (123.456, "123.456"),
            (-0.0, "-0.0"),
            (1e100, "1e+100"),
        ] {
            assert_eq!(float_repr(value), text, "{value}");
        }
    }

    #[test]
    fn text_is_escaped_as_json_dumps_does() {
        assert_eq!(json_str("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        assert_eq!(json_str("\u{e9}"), "\"\\u00e9\"");
        assert_eq!(json_str("\u{1d11e}"), "\"\\ud834\\udd1e\"");
        assert_eq!(json_str("\u{1}"), "\"\\u0001\"");
    }
}
