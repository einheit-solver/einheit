//! Deterministically encoded CBOR — the only encoding an einheit_form file may use.
//!
//! RFC 8949 §4.2.1 defines *core deterministic encoding*: every value has exactly one encoding, so
//! a hash of the bytes is a hash of the value. The model fingerprint relies on that, so this
//! decoder **accepts only** the deterministic form:
//!
//! - integer arguments and lengths in their shortest head;
//! - definite lengths (no indefinite-length items);
//! - map keys in strictly increasing order of their encoded bytes (so no duplicates);
//! - each float in the shortest of half, single and double precision that holds it exactly;
//! - valid UTF-8 text, and no trailing bytes.
//!
//! The vocabulary is the format's and no wider: integers that fit an `i64`, text, byte strings,
//! arrays, maps, `false`/`true`/`null`, non-NaN floats, and tags. [`encode`] writes the same form,
//! which the tests use to check that decode and encode are inverse.
//!
//! A plugin's answer is read with [`decode_lenient`] instead, which takes any definite-length
//! encoding of the same vocabulary: an encoder in C or C++ writes a float at full width and a map
//! in the order it builds it, and neither changes the value.

use std::fmt;

/// A decoded CBOR item.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// An integer (CBOR major types 0 and 1), within `i64`.
    Int(i64),
    /// A byte string.
    Bytes(Vec<u8>),
    /// A text string.
    Text(String),
    /// An array.
    Array(Vec<Value>),
    /// A map, in its (canonical) key order.
    Map(Vec<(Value, Value)>),
    /// `false` or `true`.
    Bool(bool),
    /// `null`.
    Null,
    /// A float (never NaN).
    Float(f64),
    /// A tagged item.
    Tag(u64, Box<Value>),
}

impl Value {
    /// The text of a `Text` value.
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s),
            _ => None,
        }
    }

    /// The items of an `Array` value.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    /// The entries of a `Map` value.
    #[must_use]
    pub fn as_map(&self) -> Option<&[(Value, Value)]> {
        match self {
            Value::Map(entries) => Some(entries),
            _ => None,
        }
    }

    /// The value under text key `key` in a `Map`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_map()?
            .iter()
            .find(|(k, _)| k.as_text() == Some(key))
            .map(|(_, v)| v)
    }
}

/// Bytes that are not deterministically encoded CBOR within the format's vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CborError {
    /// Byte offset the problem was found at.
    pub offset: usize,
    /// What was wrong.
    pub message: String,
}

impl fmt::Display for CborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for CborError {}

fn err<T>(offset: usize, message: impl Into<String>) -> Result<T, CborError> {
    Err(CborError {
        offset,
        message: message.into(),
    })
}

/// Decode exactly one deterministically encoded item from `bytes`.
///
/// # Errors
/// Any deviation from the deterministic form, a value outside the vocabulary, truncated input, or
/// trailing bytes.
pub fn decode(bytes: &[u8]) -> Result<Value, CborError> {
    read(bytes, true)
}

/// Decode exactly one item from `bytes`, in any definite-length encoding of the vocabulary: a
/// head or a float wider than it needs, and map keys in any order, each once.
///
/// # Errors
/// An indefinite length, a value outside the vocabulary, a repeated map key, truncated input, or
/// trailing bytes.
pub fn decode_lenient(bytes: &[u8]) -> Result<Value, CborError> {
    read(bytes, false)
}

fn read(bytes: &[u8], strict: bool) -> Result<Value, CborError> {
    let mut reader = Reader {
        bytes,
        pos: 0,
        strict,
    };
    let value = reader.item(0)?;
    if reader.pos != bytes.len() {
        return err(reader.pos, "trailing bytes after the item");
    }
    Ok(value)
}

/// Nesting deeper than this is refused rather than risking the stack on hostile input.
const MAX_DEPTH: usize = 256;

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    /// Only the deterministic form ([`decode`]), or any definite-length one ([`decode_lenient`]).
    strict: bool,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], CborError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        let Some(end) = end else {
            return err(self.pos, "unexpected end of input");
        };
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// A head's major type and argument, refusing any head longer than it needs to be.
    fn head(&mut self) -> Result<(u8, u8, u64), CborError> {
        let at = self.pos;
        let initial = self.take(1)?[0];
        let (major, info) = (initial >> 5, initial & 0x1f);
        if major == 7 {
            return Ok((major, info, 0));
        }
        let (argument, floor) = match info {
            0..=23 => return Ok((major, info, u64::from(info))),
            24 => (u64::from(self.take(1)?[0]), 24),
            25 => (u64::from(u16::from_be_bytes(self.array::<2>()?)), 1 << 8),
            26 => (u64::from(u32::from_be_bytes(self.array::<4>()?)), 1 << 16),
            27 => (u64::from_be_bytes(self.array::<8>()?), 1 << 32),
            _ => return err(at, "indefinite lengths and reserved heads are not allowed"),
        };
        if self.strict && argument < floor {
            return err(
                at,
                format!("argument {argument} is not in its shortest head"),
            );
        }
        Ok((major, info, argument))
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], CborError> {
        let slice = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn length(&self, at: usize, argument: u64) -> Result<usize, CborError> {
        let remaining = self.bytes.len() - self.pos;
        match usize::try_from(argument) {
            Ok(n) if n <= remaining => Ok(n),
            _ => err(at, "a length runs past the end of the input"),
        }
    }

    fn item(&mut self, depth: usize) -> Result<Value, CborError> {
        if depth > MAX_DEPTH {
            return err(self.pos, "nesting is too deep");
        }
        let at = self.pos;
        let (major, info, argument) = self.head()?;
        match major {
            0 => match i64::try_from(argument) {
                Ok(v) => Ok(Value::Int(v)),
                Err(_) => err(at, "an integer beyond i64"),
            },
            1 => match i64::try_from(argument) {
                Ok(v) => Ok(Value::Int(-1 - v)),
                Err(_) => err(at, "an integer beyond i64"),
            },
            2 => {
                let n = self.length(at, argument)?;
                Ok(Value::Bytes(self.take(n)?.to_vec()))
            }
            3 => {
                let n = self.length(at, argument)?;
                let raw = self.take(n)?;
                match std::str::from_utf8(raw) {
                    Ok(s) => Ok(Value::Text(s.to_owned())),
                    Err(_) => err(at, "text is not valid UTF-8"),
                }
            }
            4 => {
                let n = self.length(at, argument)?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.item(depth + 1)?);
                }
                Ok(Value::Array(items))
            }
            5 => {
                let n = self.length(at, argument)?;
                let mut entries = Vec::with_capacity(n);
                let mut previous: Option<(usize, usize)> = None;
                let mut seen: Vec<(usize, usize)> = Vec::new();
                for _ in 0..n {
                    let key_start = self.pos;
                    let key = self.item(depth + 1)?;
                    let key_span = (key_start, self.pos);
                    let bytes = &self.bytes[key_span.0..key_span.1];
                    if self.strict {
                        if let Some((a, b)) = previous
                            && self.bytes[a..b] >= *bytes
                        {
                            return err(key_start, "map keys are not in strictly increasing order");
                        }
                    } else if seen.iter().any(|&(a, b)| self.bytes[a..b] == *bytes) {
                        return err(key_start, "a map key is repeated");
                    }
                    previous = Some(key_span);
                    if !self.strict {
                        seen.push(key_span);
                    }
                    let value = self.item(depth + 1)?;
                    entries.push((key, value));
                }
                Ok(Value::Map(entries))
            }
            6 => Ok(Value::Tag(argument, Box::new(self.item(depth + 1)?))),
            _ => self.simple(at, info),
        }
    }

    fn simple(&mut self, at: usize, info: u8) -> Result<Value, CborError> {
        let value = match info {
            20 => return Ok(Value::Bool(false)),
            21 => return Ok(Value::Bool(true)),
            22 => return Ok(Value::Null),
            25 => f16_to_f64(u16::from_be_bytes(self.array::<2>()?)),
            26 => f64::from(f32::from_be_bytes(self.array::<4>()?)),
            27 => f64::from_be_bytes(self.array::<8>()?),
            _ => return err(at, format!("simple value {info} is outside the vocabulary")),
        };
        if value.is_nan() {
            return err(at, "NaN is outside the vocabulary");
        }
        if !self.strict {
            return Ok(Value::Float(value));
        }
        let mut canonical = Vec::with_capacity(9);
        encode_float(value, &mut canonical);
        if canonical != self.bytes[at..self.pos] {
            return err(
                at,
                format!("float {value} is not in its shortest exact precision"),
            );
        }
        Ok(Value::Float(value))
    }
}

/// Write the deterministic encoding of `value` onto `out`.
///
/// # Panics
/// On a NaN float, which has no place in the format.
pub fn encode(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Int(v) if *v >= 0 => head(0, v.unsigned_abs(), out),
        Value::Int(v) => head(1, (-1 - *v).unsigned_abs(), out),
        Value::Bytes(b) => {
            head(2, b.len() as u64, out);
            out.extend_from_slice(b);
        }
        Value::Text(s) => {
            head(3, s.len() as u64, out);
            out.extend_from_slice(s.as_bytes());
        }
        Value::Array(items) => {
            head(4, items.len() as u64, out);
            for item in items {
                encode(item, out);
            }
        }
        Value::Map(entries) => {
            let mut encoded: Vec<(Vec<u8>, Vec<u8>)> = entries
                .iter()
                .map(|(k, v)| {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    encode(k, &mut kb);
                    encode(v, &mut vb);
                    (kb, vb)
                })
                .collect();
            encoded.sort();
            head(5, encoded.len() as u64, out);
            for (k, v) in encoded {
                out.extend_from_slice(&k);
                out.extend_from_slice(&v);
            }
        }
        Value::Bool(false) => out.push(0xf4),
        Value::Bool(true) => out.push(0xf5),
        Value::Null => out.push(0xf6),
        Value::Float(f) => {
            assert!(
                !f.is_nan(),
                "NaN has no deterministic encoding in the format"
            );
            encode_float(*f, out);
        }
        Value::Tag(tag, inner) => {
            head(6, *tag, out);
            encode(inner, out);
        }
    }
}

fn head(major: u8, argument: u64, out: &mut Vec<u8>) {
    let m = major << 5;
    // Each arm is taken only when the argument fits the narrower integer, so the casts are exact.
    #[allow(clippy::cast_possible_truncation)]
    match argument {
        0..=23 => out.push(m | argument as u8),
        24..=0xff => out.extend_from_slice(&[m | 24, argument as u8]),
        0x100..=0xffff => {
            out.push(m | 25);
            out.extend_from_slice(&(argument as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(m | 26);
            out.extend_from_slice(&(argument as u32).to_be_bytes());
        }
        _ => {
            out.push(m | 27);
            out.extend_from_slice(&argument.to_be_bytes());
        }
    }
}

/// The shortest of half, single and double precision that holds `value` exactly.
fn encode_float(value: f64, out: &mut Vec<u8>) {
    if let Some(half) = f64_to_f16_exact(value) {
        out.push(0xf9);
        out.extend_from_slice(&half.to_be_bytes());
        return;
    }
    #[allow(clippy::cast_possible_truncation)]
    let single = value as f32;
    if f64::from(single).to_bits() == value.to_bits() {
        out.push(0xfa);
        out.extend_from_slice(&single.to_be_bytes());
        return;
    }
    out.push(0xfb);
    out.extend_from_slice(&value.to_be_bytes());
}

/// IEEE 754 binary16 → binary64 (every half is exactly representable as a double).
fn f16_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((h >> 10) & 0x1f);
    let mantissa = f64::from(h & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f64.powi(-24),
        31 if mantissa == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15),
    }
}

/// `value` as a binary16, if and only if a half holds it exactly.
fn f64_to_f16_exact(value: f64) -> Option<u16> {
    let bits = value.to_bits();
    let sign = u16::from(bits >> 63 == 1) << 15;
    if value == 0.0 {
        return Some(sign);
    }
    if value.is_infinite() {
        return Some(sign | 0x7c00);
    }
    let exponent = i32::try_from((bits >> 52) & 0x7ff).ok()? - 1023;
    let mantissa = bits & ((1u64 << 52) - 1);
    if (-14..=15).contains(&exponent) {
        // A normal half keeps the top 10 of the double's 52 mantissa bits.
        if mantissa & ((1u64 << 42) - 1) != 0 {
            return None;
        }
        let biased = u16::try_from(exponent + 15).ok()?;
        let top = u16::try_from(mantissa >> 42).ok()?;
        return Some(sign | biased << 10 | top);
    }
    if (-24..-14).contains(&exponent) {
        // A subnormal half is m · 2⁻²⁴ with m < 1024: the full significand shifted down exactly.
        let significand = (1u64 << 52) | mantissa;
        let shift = u32::try_from(28 - exponent).ok()?;
        if significand & ((1u64 << shift) - 1) != 0 {
            return None;
        }
        return Some(sign | u16::try_from(significand >> shift).ok()?);
    }
    None
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_lenient_decoder_takes_wide_heads_and_any_key_order_but_no_repeated_key() {
        // {"b": 1.0 as a double, "a": 24 in a two-byte head}: neither is deterministic.
        let mut bytes = vec![0xa2, 0x61, b'b', 0xfb];
        bytes.extend_from_slice(&1.0f64.to_be_bytes());
        bytes.extend_from_slice(&[0x61, b'a', 0x19, 0x00, 0x18]);
        assert!(decode(&bytes).is_err());
        let value = decode_lenient(&bytes).expect("lenient");
        assert_eq!(value.get("b"), Some(&Value::Float(1.0)));
        assert_eq!(value.get("a"), Some(&Value::Int(24)));
        // {"a": 1, "a": 2}
        let repeated = [0xa2, 0x61, b'a', 0x01, 0x61, b'a', 0x02];
        assert!(decode_lenient(&repeated).is_err());
        // An indefinite-length array.
        assert!(decode_lenient(&[0x9f, 0x01, 0xff]).is_err());
    }
    use super::*;

    fn roundtrip(v: &Value) -> Vec<u8> {
        let mut out = Vec::new();
        encode(v, &mut out);
        assert_eq!(&decode(&out).expect("decodes"), v);
        out
    }

    #[test]
    fn integers_take_their_shortest_head() {
        assert_eq!(roundtrip(&Value::Int(0)), [0x00]);
        assert_eq!(roundtrip(&Value::Int(23)), [0x17]);
        assert_eq!(roundtrip(&Value::Int(24)), [0x18, 24]);
        assert_eq!(roundtrip(&Value::Int(256)), [0x19, 1, 0]);
        assert_eq!(roundtrip(&Value::Int(-1)), [0x20]);
        assert_eq!(roundtrip(&Value::Int(-500)), [0x39, 0x01, 0xf3]);
    }

    #[test]
    fn a_long_head_is_refused() {
        // 5 written with a one-byte argument: valid CBOR, not deterministic.
        assert!(decode(&[0x18, 5]).is_err());
        assert!(decode(&[0x19, 0, 200]).is_err());
    }

    #[test]
    fn floats_take_the_shortest_exact_precision() {
        assert_eq!(roundtrip(&Value::Float(0.0)), [0xf9, 0x00, 0x00]);
        assert_eq!(roundtrip(&Value::Float(-0.0)), [0xf9, 0x80, 0x00]);
        assert_eq!(roundtrip(&Value::Float(1.5)), [0xf9, 0x3e, 0x00]);
        assert_eq!(roundtrip(&Value::Float(f64::INFINITY)), [0xf9, 0x7c, 0x00]);
        assert_eq!(
            roundtrip(&Value::Float(5.960_464_477_539_063e-8)),
            [0xf9, 0, 1]
        );
        assert_eq!(roundtrip(&Value::Float(100_000.0))[0], 0xfa);
        assert_eq!(roundtrip(&Value::Float(0.1))[0], 0xfb);
    }

    #[test]
    fn a_float_wider_than_it_needs_is_refused() {
        let mut long = vec![0xfb];
        long.extend_from_slice(&1.5f64.to_be_bytes());
        assert!(decode(&long).is_err());
        let mut single = vec![0xfa];
        single.extend_from_slice(&1.5f32.to_be_bytes());
        assert!(decode(&single).is_err());
    }

    #[test]
    fn nan_is_refused() {
        assert!(decode(&[0xf9, 0x7e, 0x00]).is_err());
    }

    #[test]
    fn map_keys_must_ascend() {
        // {"b": 1, "a": 2} — two keys out of order.
        let bytes = [0xa2, 0x61, b'b', 0x01, 0x61, b'a', 0x02];
        assert!(decode(&bytes).is_err());
        // A repeated key is not strictly increasing either.
        let dup = [0xa2, 0x61, b'a', 0x01, 0x61, b'a', 0x02];
        assert!(decode(&dup).is_err());
        // The encoder sorts whatever order the map was built in.
        let mut sorted = Vec::new();
        encode(
            &Value::Map(vec![
                (Value::Text("b".into()), Value::Int(1)),
                (Value::Text("a".into()), Value::Int(2)),
            ]),
            &mut sorted,
        );
        assert_eq!(sorted, [0xa2, 0x61, b'a', 0x02, 0x61, b'b', 0x01]);
    }

    #[test]
    fn indefinite_lengths_and_trailing_bytes_are_refused() {
        assert!(decode(&[0x9f, 0x01, 0xff]).is_err());
        assert!(decode(&[0x01, 0x02]).is_err());
        assert!(decode(&[0x62, b'a']).is_err());
    }

    #[test]
    fn the_self_describe_tag_is_the_file_magic() {
        let bytes = roundtrip(&Value::Tag(55799, Box::new(Value::Null)));
        assert_eq!(&bytes[..3], &[0xd9, 0xd9, 0xf7]);
    }
}
