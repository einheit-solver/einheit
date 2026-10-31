//! The CBOR form of every request and answer, as [`abi`](crate::form::abi) documents it. Einheit encodes
//! requests and decodes answers; an SDK item decodes requests and encodes answers.
//!
//! A request is deterministically encoded: maps in key order (the encoder sorts them), and an array
//! built from a map's entries sorted by its key's encoding, so the same request is the same bytes
//! every run. An answer is read leniently ([`cbor::decode_lenient`]), and a number may be written as
//! an integer.

use std::collections::HashMap;
use std::sync::Arc;

use crate::form::cbor::{self, Value};
use crate::form::types::{
    Cut, Elem, InputValue, Inputs, OracleRequest, OracleResponse, OracleStatus, PortBounds,
    PortValues, PricingRequest, PricingResponse, RowDuals, SeparationRequest,
};

// ---------------------------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------------------------

/// `element` as CBOR: text, an integer, or an array of elements.
#[must_use]
pub fn elem_value(element: &Elem) -> Value {
    match element {
        Elem::Text(s) => Value::Text(s.to_string()),
        Elem::Int(i) => Value::Int(*i),
        Elem::Tuple(parts) => Value::Array(parts.iter().map(elem_value).collect()),
    }
}

/// The element `value` encodes.
///
/// # Errors
/// When `value` is not text, an integer, or an array of elements.
pub fn elem_of(value: &Value) -> Result<Elem, String> {
    match value {
        Value::Text(s) => Ok(Elem::Text(Arc::from(s.as_str()))),
        Value::Int(i) => Ok(Elem::Int(*i)),
        Value::Array(parts) => Ok(Elem::Tuple(
            parts
                .iter()
                .map(elem_of)
                .collect::<Result<Vec<_>, _>>()?
                .into(),
        )),
        _ => Err("an element is text, an integer or an array of elements".to_owned()),
    }
}

fn number(value: f64) -> Result<Value, String> {
    if value.is_nan() {
        Err("a number is NaN".to_owned())
    } else {
        Ok(Value::Float(value))
    }
}

fn number_of(value: &Value, what: &str) -> Result<f64, String> {
    match value {
        Value::Float(f) => Ok(*f),
        // An integer in an i64 is a number; one past 2^53 loses its last digits, as in any reader.
        #[allow(clippy::cast_precision_loss)]
        Value::Int(i) => Ok(*i as f64),
        _ => Err(format!("{what} is not a number")),
    }
}

fn text_of<'v>(value: &'v Value, what: &str) -> Result<&'v str, String> {
    value.as_text().ok_or_else(|| format!("{what} is not text"))
}

fn array_of<'v>(value: &'v Value, what: &str) -> Result<&'v [Value], String> {
    value
        .as_array()
        .ok_or_else(|| format!("{what} is not an array"))
}

fn map_of<'v>(value: &'v Value, what: &str) -> Result<&'v [(Value, Value)], String> {
    value.as_map().ok_or_else(|| format!("{what} is not a map"))
}

fn field<'v>(value: &'v Value, key: &str, what: &str) -> Result<&'v Value, String> {
    value
        .get(key)
        .ok_or_else(|| format!("{what} has no \"{key}\""))
}

/// Entries sorted by their key's encoding, so an array built from a map is the same every run.
fn sorted(mut entries: Vec<(Vec<u8>, Value)>) -> Value {
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    Value::Array(entries.into_iter().map(|(_, v)| v).collect())
}

fn key_bytes(element: &Elem) -> Vec<u8> {
    let mut out = Vec::new();
    cbor::encode(&elem_value(element), &mut out);
    out
}

/// A map of names to keyed numbers: `{name: [[element, number], …]}`.
fn keyed_value(values: &HashMap<String, HashMap<Elem, f64>>) -> Result<Value, String> {
    let mut entries = Vec::with_capacity(values.len());
    for (name, by_key) in values {
        let mut rows = Vec::with_capacity(by_key.len());
        for (key, v) in by_key {
            rows.push((
                key_bytes(key),
                Value::Array(vec![elem_value(key), number(*v)?]),
            ));
        }
        entries.push((Value::Text(name.clone()), sorted(rows)));
    }
    Ok(Value::Map(entries))
}

fn keyed_of(value: &Value, what: &str) -> Result<HashMap<String, HashMap<Elem, f64>>, String> {
    let mut out = HashMap::new();
    for (name, rows) in map_of(value, what)? {
        let name = text_of(name, &format!("a name in {what}"))?;
        let mut by_key = HashMap::new();
        for row in array_of(rows, &format!("{what}'s {name}"))? {
            match row.as_array() {
                Some([key, v]) => {
                    by_key.insert(elem_of(key)?, number_of(v, &format!("{what}'s {name}"))?);
                }
                _ => {
                    return Err(format!(
                        "{what}'s {name} holds an entry that is not [element, number]"
                    ));
                }
            }
        }
        out.insert(name.to_owned(), by_key);
    }
    Ok(out)
}

fn inputs_value(inputs: &Inputs) -> Result<Value, String> {
    let mut entries = Vec::with_capacity(inputs.0.len());
    for (name, input) in &inputs.0 {
        let value = match input {
            InputValue::Set(members) => Value::Map(vec![(
                Value::Text("set".to_owned()),
                Value::Array(members.iter().map(elem_value).collect()),
            )]),
            InputValue::Table(rows) => Value::Map(vec![(
                Value::Text("table".to_owned()),
                Value::Array(
                    rows.iter()
                        .map(|(k, v)| Ok(Value::Array(vec![elem_value(k), number(*v)?])))
                        .collect::<Result<_, String>>()?,
                ),
            )]),
            InputValue::Number(v) => Value::Map(vec![(
                Value::Text("scalar".to_owned()),
                match v {
                    Some(v) => number(*v)?,
                    None => Value::Null,
                },
            )]),
        };
        entries.push((Value::Text(name.clone()), value));
    }
    Ok(Value::Map(entries))
}

fn inputs_of(value: &Value) -> Result<Inputs, String> {
    let mut out = HashMap::new();
    for (name, input) in map_of(value, "\"inputs\"")? {
        let name = text_of(name, "an input's name")?;
        let what = format!("input {name}");
        let parsed = if let Some(members) = input.get("set") {
            InputValue::Set(
                array_of(members, &what)?
                    .iter()
                    .map(elem_of)
                    .collect::<Result<_, _>>()?,
            )
        } else if let Some(rows) = input.get("table") {
            InputValue::Table(
                array_of(rows, &what)?
                    .iter()
                    .map(|row| match row.as_array() {
                        Some([k, v]) => Ok((elem_of(k)?, number_of(v, &what)?)),
                        _ => Err(format!(
                            "{what} holds an entry that is not [element, number]"
                        )),
                    })
                    .collect::<Result<_, _>>()?,
            )
        } else if let Some(v) = input.get("scalar") {
            InputValue::Number(match v {
                Value::Null => None,
                v => Some(number_of(v, &what)?),
            })
        } else {
            return Err(format!("{what} is none of set, table and scalar"));
        };
        out.insert(name.to_owned(), parsed);
    }
    Ok(Inputs(out))
}

fn bounds_value(bounds: &PortBounds) -> Result<Value, String> {
    let mut entries = Vec::with_capacity(bounds.len());
    for (port, by_key) in bounds {
        let mut rows = Vec::with_capacity(by_key.len());
        for (key, (lo, hi)) in by_key {
            rows.push((
                key_bytes(key),
                Value::Array(vec![elem_value(key), number(*lo)?, number(*hi)?]),
            ));
        }
        entries.push((Value::Text(port.clone()), sorted(rows)));
    }
    Ok(Value::Map(entries))
}

fn bounds_of(value: &Value) -> Result<PortBounds, String> {
    let mut out = HashMap::new();
    for (port, rows) in map_of(value, "\"ports\"")? {
        let port = text_of(port, "a port's name")?;
        let mut by_key = HashMap::new();
        for row in array_of(rows, &format!("port {port}"))? {
            match row.as_array() {
                Some([key, lo, hi]) => {
                    by_key.insert(
                        elem_of(key)?,
                        (number_of(lo, "a bound")?, number_of(hi, "a bound")?),
                    );
                }
                _ => {
                    return Err(format!(
                        "port {port} holds an entry that is not [element, lower, upper]"
                    ));
                }
            }
        }
        out.insert(port.to_owned(), by_key);
    }
    Ok(out)
}

fn encoded(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    cbor::encode(value, &mut out);
    out
}

fn request(structure: &str, inputs: &Inputs, more: Vec<(&str, Value)>) -> Result<Vec<u8>, String> {
    let mut entries = vec![
        (
            Value::Text("structure".to_owned()),
            Value::Text(structure.to_owned()),
        ),
        (Value::Text("inputs".to_owned()), inputs_value(inputs)?),
    ];
    entries.extend(
        more.into_iter()
            .map(|(k, v)| (Value::Text(k.to_owned()), v)),
    );
    Ok(encoded(&Value::Map(entries)))
}

fn request_of(bytes: &[u8]) -> Result<(Value, String, Inputs), String> {
    let value = cbor::decode(bytes).map_err(|e| format!("the request is not CBOR: {e}"))?;
    let structure =
        text_of(field(&value, "structure", "the request")?, "\"structure\"")?.to_owned();
    let inputs = inputs_of(field(&value, "inputs", "the request")?)?;
    Ok((value, structure, inputs))
}

fn answer_of(bytes: &[u8]) -> Result<Value, String> {
    cbor::decode_lenient(bytes).map_err(|e| format!("the answer is not CBOR: {e}"))
}

// ---------------------------------------------------------------------------------------------
// Oracles
// ---------------------------------------------------------------------------------------------

/// The request's CBOR.
///
/// # Errors
/// When a number is NaN.
pub fn encode_oracle_request(r: &OracleRequest) -> Result<Vec<u8>, String> {
    request(
        &r.structure,
        &r.inputs,
        vec![("ports", bounds_value(&r.ports)?)],
    )
}

/// The request `bytes` encode.
///
/// # Errors
/// When they are not an oracle request.
pub fn decode_oracle_request(bytes: &[u8]) -> Result<OracleRequest, String> {
    let (value, structure, inputs) = request_of(bytes)?;
    Ok(OracleRequest {
        structure,
        inputs,
        ports: bounds_of(field(&value, "ports", "the request")?)?,
    })
}

/// The answer's CBOR.
///
/// # Errors
/// When a port value is NaN.
pub fn encode_oracle_response(r: &OracleResponse) -> Result<Vec<u8>, String> {
    Ok(encoded(&Value::Map(vec![
        (
            Value::Text("status".to_owned()),
            Value::Text(r.status.as_str().to_owned()),
        ),
        (Value::Text("ports".to_owned()), keyed_value(&r.ports)?),
        (
            Value::Text("message".to_owned()),
            Value::Text(r.message.clone()),
        ),
    ])))
}

/// The answer `bytes` encode. `"ports"` and `"message"` may be left out.
///
/// # Errors
/// When they are not an oracle's answer.
pub fn decode_oracle_response(bytes: &[u8]) -> Result<OracleResponse, String> {
    let value = answer_of(bytes)?;
    let status = match text_of(field(&value, "status", "the answer")?, "\"status\"")? {
        "optimal" => OracleStatus::Optimal,
        "infeasible" => OracleStatus::Infeasible,
        "inapplicable" => OracleStatus::Inapplicable,
        other => {
            return Err(format!(
                "\"status\" is optimal, infeasible or inapplicable, not {other:?}"
            ));
        }
    };
    let ports: PortValues = match value.get("ports") {
        Some(ports) => keyed_of(ports, "\"ports\"")?,
        None => PortValues::new(),
    };
    let message = match value.get("message") {
        Some(m) => text_of(m, "\"message\"")?.to_owned(),
        None => String::new(),
    };
    Ok(OracleResponse {
        status,
        ports,
        message,
    })
}

// ---------------------------------------------------------------------------------------------
// Separators
// ---------------------------------------------------------------------------------------------

/// The request's CBOR.
///
/// # Errors
/// When a number is NaN.
pub fn encode_separation_request(r: &SeparationRequest) -> Result<Vec<u8>, String> {
    request(
        &r.structure,
        &r.inputs,
        vec![("point", keyed_value(&r.point)?)],
    )
}

/// The request `bytes` encode.
///
/// # Errors
/// When they are not a separation request.
pub fn decode_separation_request(bytes: &[u8]) -> Result<SeparationRequest, String> {
    let (value, structure, inputs) = request_of(bytes)?;
    Ok(SeparationRequest {
        structure,
        inputs,
        point: keyed_of(field(&value, "point", "the request")?, "\"point\"")?,
    })
}

/// The answer's CBOR.
///
/// # Errors
/// When a coefficient or a side is NaN.
pub fn encode_cuts(cuts: &[Cut]) -> Result<Vec<u8>, String> {
    let mut items = Vec::with_capacity(cuts.len());
    for cut in cuts {
        let coeffs = cut
            .coeffs
            .iter()
            .map(|(port, key, coef)| {
                Ok(Value::Array(vec![
                    Value::Text(port.clone()),
                    elem_value(key),
                    number(*coef)?,
                ]))
            })
            .collect::<Result<_, String>>()?;
        items.push(Value::Map(vec![
            (Value::Text("coeffs".to_owned()), Value::Array(coeffs)),
            (Value::Text("lo".to_owned()), number(cut.lo)?),
            (Value::Text("hi".to_owned()), number(cut.hi)?),
        ]));
    }
    Ok(encoded(&Value::Map(vec![(
        Value::Text("cuts".to_owned()),
        Value::Array(items),
    )])))
}

/// The cuts `bytes` encode.
///
/// # Errors
/// When they are not a separator's answer.
pub fn decode_cuts(bytes: &[u8]) -> Result<Vec<Cut>, String> {
    let value = answer_of(bytes)?;
    let mut cuts = Vec::new();
    for item in array_of(field(&value, "cuts", "the answer")?, "\"cuts\"")? {
        let mut coeffs = Vec::new();
        for c in array_of(field(item, "coeffs", "a cut")?, "a cut's \"coeffs\"")? {
            match c.as_array() {
                Some([port, key, coef]) => coeffs.push((
                    text_of(port, "a coefficient's port")?.to_owned(),
                    elem_of(key)?,
                    number_of(coef, "a coefficient")?,
                )),
                _ => {
                    return Err(
                        "a cut holds a coefficient that is not [port, element, number]".to_owned(),
                    );
                }
            }
        }
        cuts.push(Cut {
            coeffs,
            lo: number_of(field(item, "lo", "a cut")?, "a cut's \"lo\"")?,
            hi: number_of(field(item, "hi", "a cut")?, "a cut's \"hi\"")?,
        });
    }
    Ok(cuts)
}

// ---------------------------------------------------------------------------------------------
// Pricers
// ---------------------------------------------------------------------------------------------

/// The request's CBOR.
///
/// # Errors
/// When a dual is NaN.
pub fn encode_pricing_request(r: &PricingRequest) -> Result<Vec<u8>, String> {
    let members = Value::Map(
        r.members
            .iter()
            .map(|(name, m)| {
                (
                    Value::Text(name.clone()),
                    Value::Array(m.iter().map(elem_value).collect()),
                )
            })
            .collect(),
    );
    request(
        &r.structure,
        &r.inputs,
        vec![("duals", keyed_value(&r.duals)?), ("members", members)],
    )
}

/// The request `bytes` encode.
///
/// # Errors
/// When they are not a pricing request.
pub fn decode_pricing_request(bytes: &[u8]) -> Result<PricingRequest, String> {
    let (value, structure, inputs) = request_of(bytes)?;
    let duals: RowDuals = keyed_of(field(&value, "duals", "the request")?, "\"duals\"")?;
    let mut members = HashMap::new();
    for (name, m) in map_of(field(&value, "members", "the request")?, "\"members\"")? {
        let name = text_of(name, "a local set's name")?;
        members.insert(
            name.to_owned(),
            array_of(m, &format!("local set {name}"))?
                .iter()
                .map(elem_of)
                .collect::<Result<_, _>>()?,
        );
    }
    Ok(PricingRequest {
        structure,
        inputs,
        duals,
        members,
    })
}

/// The answer's CBOR.
#[must_use]
pub fn encode_pricing_response(r: &PricingResponse) -> Vec<u8> {
    let members = r
        .members
        .iter()
        .map(|(name, m)| {
            Value::Array(vec![
                Value::Text(name.clone()),
                Value::Array(m.iter().map(elem_value).collect()),
            ])
        })
        .collect();
    encoded(&Value::Map(vec![(
        Value::Text("members".to_owned()),
        Value::Array(members),
    )]))
}

/// The answer `bytes` encode.
///
/// # Errors
/// When they are not a pricer's answer.
pub fn decode_pricing_response(bytes: &[u8]) -> Result<PricingResponse, String> {
    let value = answer_of(bytes)?;
    let mut members = Vec::new();
    for entry in array_of(field(&value, "members", "the answer")?, "\"members\"")? {
        match entry.as_array() {
            Some([name, m]) => members.push((
                text_of(name, "a local set's name")?.to_owned(),
                array_of(m, "a local set's members")?
                    .iter()
                    .map(elem_of)
                    .collect::<Result<_, _>>()?,
            )),
            _ => {
                return Err(
                    "\"members\" holds an entry that is not [local set, [element, …]]".to_owned(),
                );
            }
        }
    }
    Ok(PricingResponse { members })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Elem {
        Elem::Text(Arc::from(s))
    }

    fn inputs() -> Inputs {
        Inputs(HashMap::from([
            (
                "items".to_owned(),
                InputValue::Set(vec![text("a"), Elem::Int(2)]),
            ),
            (
                "weight".to_owned(),
                InputValue::Table(vec![(text("a"), 1.5), (Elem::Int(2), 3.0)]),
            ),
            ("capacity".to_owned(), InputValue::Number(Some(4.0))),
            ("bound".to_owned(), InputValue::Number(None)),
        ]))
    }

    #[test]
    fn every_request_and_answer_round_trips() {
        let ports = PortBounds::from([(
            "take".to_owned(),
            HashMap::from([
                (text("a"), (0.0, 1.0)),
                (Elem::Int(2), (0.0, f64::INFINITY)),
            ]),
        )]);
        let r = OracleRequest {
            structure: "Knapsack".to_owned(),
            inputs: inputs(),
            ports: ports.clone(),
        };
        let back = decode_oracle_request(&encode_oracle_request(&r).unwrap()).unwrap();
        assert_eq!(
            (back.structure, back.inputs, back.ports),
            (r.structure, r.inputs, ports)
        );

        let point = PortValues::from([(
            "take".to_owned(),
            HashMap::from([(Elem::Tuple(Arc::from(vec![text("a"), Elem::Int(1)])), 0.5)]),
        )]);
        let answer = OracleResponse::optimal(point.clone());
        let back = decode_oracle_response(&encode_oracle_response(&answer).unwrap()).unwrap();
        assert_eq!(
            (back.status, back.ports),
            (OracleStatus::Optimal, point.clone())
        );

        let s = SeparationRequest {
            structure: "Knapsack".to_owned(),
            inputs: inputs(),
            point: point.clone(),
        };
        assert_eq!(
            decode_separation_request(&encode_separation_request(&s).unwrap())
                .unwrap()
                .point,
            point
        );
        let cuts = vec![Cut {
            coeffs: vec![("take".to_owned(), text("a"), 1.0)],
            lo: f64::NEG_INFINITY,
            hi: 1.0,
        }];
        assert_eq!(decode_cuts(&encode_cuts(&cuts).unwrap()).unwrap(), cuts);

        let p = PricingRequest {
            structure: "Flow".to_owned(),
            inputs: inputs(),
            duals: RowDuals::from([("cap".to_owned(), HashMap::from([(text("e"), -2.0)]))]),
            members: HashMap::from([("paths".to_owned(), vec![Elem::unit()])]),
        };
        let back = decode_pricing_request(&encode_pricing_request(&p).unwrap()).unwrap();
        assert_eq!((back.duals, back.members), (p.duals, p.members));
        let answer = PricingResponse {
            members: vec![("paths".to_owned(), vec![text("p1")])],
        };
        assert_eq!(
            decode_pricing_response(&encode_pricing_response(&answer)).unwrap(),
            answer
        );
    }

    #[test]
    fn a_request_is_the_same_bytes_every_time() {
        let ports = PortBounds::from([(
            "x".to_owned(),
            (0..50).map(|i| (Elem::Int(i), (0.0, 1.0))).collect(),
        )]);
        let r = OracleRequest {
            structure: "S".to_owned(),
            inputs: inputs(),
            ports,
        };
        let first = encode_oracle_request(&r).unwrap();
        let rebuilt = OracleRequest {
            ports: r.ports.clone().into_iter().collect(),
            inputs: Inputs(r.inputs.0.clone().into_iter().collect()),
            ..r
        };
        assert_eq!(first, encode_oracle_request(&rebuilt).unwrap());
    }

    #[test]
    fn an_answer_may_write_a_number_as_an_integer_and_leave_out_what_it_lacks() {
        // {"status": "infeasible"}
        let mut bytes = vec![0xa1, 0x66];
        bytes.extend_from_slice(b"status");
        bytes.push(0x6a);
        bytes.extend_from_slice(b"infeasible");
        let r = decode_oracle_response(&bytes).unwrap();
        assert_eq!(r.status, OracleStatus::Infeasible);
        assert!(r.ports.is_empty());
        // {"cuts": [{"coeffs": [ ["x", 1, 2] ], "lo": 0, "hi": 3}]}: every number an integer.
        let value = Value::Map(vec![(
            Value::Text("cuts".to_owned()),
            Value::Array(vec![Value::Map(vec![
                (
                    Value::Text("coeffs".to_owned()),
                    Value::Array(vec![Value::Array(vec![
                        Value::Text("x".to_owned()),
                        Value::Int(1),
                        Value::Int(2),
                    ])]),
                ),
                (Value::Text("lo".to_owned()), Value::Int(0)),
                (Value::Text("hi".to_owned()), Value::Int(3)),
            ])]),
        )]);
        let cuts = decode_cuts(&encoded(&value)).unwrap();
        assert_eq!(cuts[0].coeffs, vec![("x".to_owned(), Elem::Int(1), 2.0)]);
        assert_eq!((cuts[0].lo, cuts[0].hi), (0.0, 3.0));
    }

    #[test]
    fn a_nan_is_refused_rather_than_encoded() {
        let answer = OracleResponse::optimal(PortValues::from([(
            "x".to_owned(),
            HashMap::from([(Elem::unit(), f64::NAN)]),
        )]));
        assert!(encode_oracle_response(&answer).is_err());
    }
}
