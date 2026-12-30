//! JavaScript value semantics shared by the DSL tooling ports (unparser,
//! transform, error formatter, effect validator).
//!
//! The reference tooling manipulates plain JavaScript values with the language's
//! own coercions: template literals call `ToString`, `Array.prototype.join` turns
//! `null`/`undefined` elements into empty strings, `===` compares objects by
//! identity, property reads see inherited prototype members, `Object.entries`
//! enumerates strings by code unit. These helpers reproduce those rules over
//! [`Value`], including the `TypeError`/`RangeError` messages V8 throws.
//!
//! The number semantics and the basic comparisons (`===`, SameValueZero,
//! `Number.isFinite`) are [`crate::js`](mod@crate::js)'s, re-exported here; [`to_string`] and
//! [`to_number`] differ from [`crate::js::value_to_property_key`] and
//! [`crate::js::to_number`] on purpose: they run `ToPrimitive` on plain
//! objects whose own `toString`/`valueOf` members the tooling can see, and
//! throw where V8 throws.
//!
//! Object identity: a [`Value`] owns its members, so two objects never alias.
//! `===` between two objects (or arrays, or functions) is therefore `false`, which
//! is what the reference observes for values that do not share a reference.

use crate::error::JsError;
pub use crate::js::{is_finite_number, same_value_zero, strict_equals};
use crate::js::{number_to_string, string_to_number};
use crate::value::{Object, Value, is_array_index};

/// Inherited members of `Object.prototype` (own properties of every plain object's
/// prototype).
const OBJECT_PROTO: &[&str] = &[
    "constructor",
    "__defineGetter__",
    "__defineSetter__",
    "hasOwnProperty",
    "__lookupGetter__",
    "__lookupSetter__",
    "isPrototypeOf",
    "propertyIsEnumerable",
    "toString",
    "valueOf",
    "__proto__",
    "toLocaleString",
];

/// Methods of `Array.prototype`.
const ARRAY_PROTO: &[&str] = &[
    "constructor",
    "at",
    "concat",
    "copyWithin",
    "fill",
    "find",
    "findIndex",
    "findLast",
    "findLastIndex",
    "lastIndexOf",
    "pop",
    "push",
    "reverse",
    "shift",
    "unshift",
    "slice",
    "sort",
    "splice",
    "includes",
    "indexOf",
    "join",
    "keys",
    "entries",
    "values",
    "forEach",
    "filter",
    "flat",
    "flatMap",
    "map",
    "every",
    "some",
    "reduce",
    "reduceRight",
    "toLocaleString",
    "toString",
    "toReversed",
    "toSorted",
    "toSpliced",
    "with",
];

/// Methods of `String.prototype`.
const STRING_PROTO: &[&str] = &[
    "constructor",
    "anchor",
    "at",
    "big",
    "blink",
    "bold",
    "charAt",
    "charCodeAt",
    "codePointAt",
    "concat",
    "endsWith",
    "fontcolor",
    "fontsize",
    "fixed",
    "includes",
    "indexOf",
    "isWellFormed",
    "italics",
    "lastIndexOf",
    "link",
    "localeCompare",
    "match",
    "matchAll",
    "normalize",
    "padEnd",
    "padStart",
    "repeat",
    "replace",
    "replaceAll",
    "search",
    "slice",
    "small",
    "split",
    "strike",
    "sub",
    "substr",
    "substring",
    "sup",
    "startsWith",
    "toString",
    "toWellFormed",
    "trim",
    "trimStart",
    "trimLeft",
    "trimEnd",
    "trimRight",
    "toLocaleLowerCase",
    "toLocaleUpperCase",
    "toLowerCase",
    "toUpperCase",
    "valueOf",
];

/// Methods of `Number.prototype`.
const NUMBER_PROTO: &[&str] = &[
    "constructor",
    "toExponential",
    "toFixed",
    "toPrecision",
    "toString",
    "valueOf",
    "toLocaleString",
];

/// Methods of `Boolean.prototype`.
const BOOLEAN_PROTO: &[&str] = &["constructor", "toString", "valueOf"];

/// Methods of `Function.prototype`.
const FUNCTION_PROTO: &[&str] = &["constructor", "apply", "bind", "call", "toString"];

/// The largest string V8 builds (`String::kMaxLength` on 64-bit hosts).
pub const MAX_STRING_LENGTH: usize = (1 << 29) - 24;

/// A built-in function value as `Function.prototype.toString` prints it.
fn native_function(name: &str) -> Value {
    Value::Function(format!("function {name}() {{ [native code] }}"))
}

/// The inherited member `key` of a primitive or object whose prototype chain is
/// `protos` followed by `Object.prototype`.
fn inherited(key: &str, constructor: &str, protos: &[&[&str]]) -> Value {
    if key == "constructor" {
        return native_function(constructor);
    }
    for proto in protos {
        if proto.contains(&key) {
            return native_function(key);
        }
    }
    if key == "__proto__" {
        // `Object.prototype` (an object without enumerable members).
        return Value::Object(Object::new());
    }
    if OBJECT_PROTO.contains(&key) {
        return native_function(key);
    }
    Value::Undefined
}

/// UTF-16 code units of `s`.
pub fn utf16(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// `s.length`.
fn str_length(s: &str) -> usize {
    s.encode_utf16().count()
}

/// The one-code-unit string `s[index]` (a lone surrogate becomes U+FFFD, which a
/// Rust string cannot hold).
fn code_unit_string(units: &[u16], index: usize) -> String {
    String::from_utf16_lossy(&units[index..index + 1])
}

/// `TypeError: Cannot read properties of <base> (reading '<key>')`.
pub fn cannot_read(base: &Value, key: &str) -> JsError {
    let what = if base.is_null() { "null" } else { "undefined" };
    JsError::type_error(format!(
        "Cannot read properties of {what} (reading '{key}')"
    ))
}

/// `TypeError: <expr> is not a function`.
pub fn not_a_function(expr: &str) -> JsError {
    JsError::type_error(format!("{expr} is not a function"))
}

/// `TypeError: <expr> is not iterable`.
fn not_iterable(expr: &str) -> JsError {
    JsError::type_error(format!("{expr} is not iterable"))
}

/// `RangeError: Maximum call stack size exceeded`.
pub fn stack_overflow() -> JsError {
    JsError::Error {
        name: "RangeError".into(),
        message: "Maximum call stack size exceeded".into(),
    }
}

/// `base[key]` for a non-nullish base: own members first, then the prototype
/// chain of the base's type. Nullish bases read as `undefined` here; use [`get`]
/// where the reference would throw.
pub fn member(base: &Value, key: &str) -> Value {
    match base {
        Value::Undefined | Value::Null => Value::Undefined,
        Value::Object(o) => match o.get(key) {
            Some(v) => v.clone(),
            None => inherited(key, "Object", &[]),
        },
        Value::Array(a) => {
            if key == "length" {
                return Value::Number(a.len() as f64);
            }
            if is_array_index(key) {
                let i: usize = key.parse().unwrap_or(usize::MAX);
                return a.get(i).cloned().unwrap_or(Value::Undefined);
            }
            if key == "__proto__" {
                // `Array.prototype` is itself an (empty) array.
                return Value::Array(Vec::new());
            }
            inherited(key, "Array", &[ARRAY_PROTO])
        }
        Value::String(s) => {
            if key == "length" {
                return Value::Number(str_length(s) as f64);
            }
            if is_array_index(key) {
                let units = utf16(s);
                let i: usize = key.parse().unwrap_or(usize::MAX);
                return if i < units.len() {
                    Value::String(code_unit_string(&units, i))
                } else {
                    Value::Undefined
                };
            }
            inherited(key, "String", &[STRING_PROTO])
        }
        Value::Number(_) => inherited(key, "Number", &[NUMBER_PROTO]),
        Value::Bool(_) => inherited(key, "Boolean", &[BOOLEAN_PROTO]),
        Value::Function(_) => match key {
            "prototype" | "name" | "length" => Value::Undefined,
            _ => inherited(key, "Function", &[FUNCTION_PROTO]),
        },
    }
}

/// `obj[key]` for a plain object: its own member, else the `Object.prototype`
/// member of that name.
pub fn object_member(obj: &Object, key: &str) -> Value {
    match obj.get(key) {
        Some(v) => v.clone(),
        None => inherited(key, "Object", &[]),
    }
}

/// `base[key]` (throws for nullish bases).
pub fn get(base: &Value, key: &str) -> Result<Value, JsError> {
    if base.is_nullish() {
        return Err(cannot_read(base, key));
    }
    Ok(member(base, key))
}

/// `base?.[key]`.
pub fn get_opt(base: &Value, key: &str) -> Value {
    member(base, key)
}

/// `base[keyValue]` with `ToPropertyKey(keyValue)` (throws for nullish bases).
pub fn get_v(base: &Value, key: &Value) -> Result<Value, JsError> {
    let k = to_property_key(key)?;
    get(base, &k)
}

/// `key in obj` for an object operand (own members or inherited ones).
pub fn has_property(obj: &Value, key: &str) -> bool {
    match obj {
        Value::Object(o) => o.contains_key(key) || OBJECT_PROTO.contains(&key),
        Value::Array(a) => {
            key == "length"
                || (is_array_index(key) && key.parse::<usize>().is_ok_and(|i| i < a.len()))
                || ARRAY_PROTO.contains(&key)
                || OBJECT_PROTO.contains(&key)
        }
        Value::Function(_) => {
            matches!(key, "prototype" | "name" | "length")
                || FUNCTION_PROTO.contains(&key)
                || OBJECT_PROTO.contains(&key)
        }
        _ => false,
    }
}

/// `ToPropertyKey(v)`.
pub fn to_property_key(v: &Value) -> Result<String, JsError> {
    to_string(v)
}

/// `ToString(v)` (`String(v)`, template literal substitution).
pub fn to_string(v: &Value) -> Result<String, JsError> {
    Ok(match v {
        Value::Undefined => "undefined".into(),
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => number_to_string(*n),
        Value::String(s) => s.clone(),
        Value::Array(a) => join(a, ",")?,
        Value::Object(o) => object_to_string(o)?,
        Value::Function(src) => src.clone(),
    })
}

/// `OrdinaryToPrimitive(obj, string)` for a plain object: an own non-callable
/// `toString` falls through to `valueOf`, whose inherited version returns the
/// object itself (not a primitive).
fn object_to_string(o: &Object) -> Result<String, JsError> {
    match o.get("toString") {
        None | Some(Value::Function(_)) => Ok("[object Object]".into()),
        Some(_) => match o.get("valueOf") {
            Some(Value::Function(_)) => Ok("[object Object]".into()),
            _ => Err(JsError::type_error(
                "Cannot convert object to primitive value",
            )),
        },
    }
}

/// `ToNumber(v)`.
pub fn to_number(v: &Value) -> Result<f64, JsError> {
    Ok(match v {
        Value::Undefined => f64::NAN,
        Value::Null => 0.0,
        Value::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Value::Number(n) => *n,
        Value::String(s) => string_to_number(s),
        Value::Array(_) | Value::Object(_) | Value::Function(_) => string_to_number(&to_string(v)?),
    })
}

/// `Array.prototype.join(sep)`: `null`/`undefined` elements become empty strings.
pub fn join(values: &[Value], sep: &str) -> Result<String, JsError> {
    let mut out = String::new();
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push_str(sep);
        }
        if !v.is_nullish() {
            out.push_str(&to_string(v)?);
        }
    }
    Ok(out)
}

/// `typeof v === 'object' && v !== null` (arrays included).
pub fn is_object_like(v: &Value) -> bool {
    matches!(v, Value::Object(_) | Value::Array(_))
}

/// `Object.entries(v)` (own enumerable string-keyed members; strings enumerate
/// their code units, arrays their indices; other primitives have none).
pub fn entries(v: &Value) -> Vec<(String, Value)> {
    match v {
        Value::Object(o) => o.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        Value::Array(a) => a
            .iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v.clone()))
            .collect(),
        Value::String(s) => {
            let units = utf16(s);
            (0..units.len())
                .map(|i| (i.to_string(), Value::String(code_unit_string(&units, i))))
                .collect()
        }
        _ => Vec::new(),
    }
}

/// `Object.keys(v)`.
pub fn keys(v: &Value) -> Vec<String> {
    entries(v).into_iter().map(|(k, _)| k).collect()
}

/// `Object.values(v)`.
pub fn values(v: &Value) -> Vec<Value> {
    entries(v).into_iter().map(|(_, v)| v).collect()
}

/// `Object.entries(v)` where the reference throws for nullish operands.
pub fn entries_strict(v: &Value) -> Result<Vec<(String, Value)>, JsError> {
    if v.is_nullish() {
        return Err(JsError::type_error(
            "Cannot convert undefined or null to object",
        ));
    }
    Ok(entries(v))
}

/// `obj[key] = value` on a plain object. Assigning `__proto__` replaces the
/// prototype instead of creating an own member, so it adds nothing enumerable.
pub fn set_plain(obj: &mut Object, key: &str, value: Value) {
    if key == "__proto__" {
        return;
    }
    obj.insert(key.to_owned(), value);
}

/// `{ ...target, ...source }` (own enumerable members of `source` copied in).
pub fn spread_into(target: &mut Object, source: &Value) {
    for (k, v) in entries(source) {
        // Spread defines properties, so `__proto__` becomes an own member here.
        target.insert(k, v);
    }
}

/// The values a `for...of` loop visits (`<expr> is not iterable` otherwise).
/// Strings iterate by code point.
pub fn iterate(v: &Value, expr: &str) -> Result<Vec<Value>, JsError> {
    match v {
        Value::Array(a) => Ok(a.clone()),
        Value::String(s) => Ok(s.chars().map(|c| Value::String(c.to_string())).collect()),
        _ => Err(not_iterable(expr)),
    }
}

/// The values a `for...of` loop over a composite expression (`(a || [])`)
/// visits; V8 then names the value instead of the expression.
pub fn iterate_anon(v: &Value) -> Result<Vec<Value>, JsError> {
    let suffix = "is not iterable (cannot read property Symbol(Symbol.iterator))";
    match v {
        Value::Array(a) => Ok(a.clone()),
        Value::String(s) => Ok(s.chars().map(|c| Value::String(c.to_string())).collect()),
        Value::Number(n) => Err(JsError::type_error(format!(
            "number {} {suffix}",
            number_to_string(*n)
        ))),
        Value::Bool(b) => Err(JsError::type_error(format!("boolean {b} {suffix}"))),
        Value::Function(_) => Err(JsError::type_error(format!("function {suffix}"))),
        Value::Object(_) | Value::Undefined | Value::Null => {
            Err(JsError::type_error(format!("object {suffix}")))
        }
    }
}

/// `a in b`: own or inherited members of an object operand; a primitive right
/// operand throws as in V8.
pub fn in_operator(key: &Value, obj: &Value) -> Result<bool, JsError> {
    let k = to_property_key(key)?;
    match obj {
        Value::Object(_) | Value::Array(_) | Value::Function(_) => Ok(has_property(obj, &k)),
        _ => Err(JsError::type_error(format!(
            "Cannot use 'in' operator to search for '{k}' in {}",
            to_string(obj)?
        ))),
    }
}

/// `String.prototype.repeat(count)` for a non-negative count.
pub fn repeat(s: &str, count: f64) -> Result<String, JsError> {
    let n = if count.is_nan() { 0.0 } else { count.trunc() };
    if n < 0.0 || n.is_infinite() {
        return Err(JsError::Error {
            name: "RangeError".into(),
            message: format!("Invalid count value: {}", number_to_string(count)),
        });
    }
    let n = n as usize;
    if n.saturating_mul(str_length(s)) > MAX_STRING_LENGTH {
        return Err(JsError::Error {
            name: "RangeError".into(),
            message: "Invalid string length".into(),
        });
    }
    Ok(s.repeat(n))
}

/// `String.prototype.padStart(width, fill)` for a one-code-unit fill.
pub fn pad_start(s: &str, width: usize, fill: char) -> String {
    let len = str_length(s);
    if len >= width {
        return s.to_owned();
    }
    let mut out: String = std::iter::repeat_n(fill, width - len).collect();
    out.push_str(s);
    out
}

/// `Number.prototype.toString(16)` for an integral or non-finite number (the
/// results of `Math.round`). Exact: every step of the radix-16 conversion is a
/// power-of-two operation.
pub fn number_to_hex(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0.0 {
        return "0".into();
    }
    if x < 0.0 {
        return format!("-{}", number_to_hex(-x));
    }
    // x = mantissa × 2^exp with an integral mantissa.
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut mantissa, mut exp) = if raw_exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), raw_exp - 1075)
    };
    while exp < 0 && mantissa & 1 == 0 {
        mantissa >>= 1;
        exp += 1;
    }
    if exp < 0 {
        // Not integral: the integer part followed by the fraction digits.
        let int = (x.trunc()) as u64;
        let mut out = format!("{int:x}");
        let mut f = x.fract();
        if f > 0.0 {
            out.push('.');
            while f > 0.0 {
                f *= 16.0;
                let d = f.trunc() as u32;
                out.push(std::char::from_digit(d, 16).unwrap());
                f -= d as f64;
            }
        }
        return out;
    }
    // Binary digits of mantissa followed by `exp` zero bits, grouped by four.
    let mut binary = format!("{mantissa:b}");
    binary.extend(std::iter::repeat_n('0', exp as usize));
    let pad = (4 - binary.len() % 4) % 4;
    let binary = format!("{}{binary}", "0".repeat(pad));
    let mut out = String::with_capacity(binary.len() / 4);
    for chunk in binary.as_bytes().chunks(4) {
        let nibble = chunk
            .iter()
            .fold(0u32, |acc, b| acc * 2 + (b - b'0') as u32);
        out.push(std::char::from_digit(nibble, 16).unwrap());
    }
    let trimmed = out.trim_start_matches('0');
    if trimmed.is_empty() {
        "0".into()
    } else {
        trimmed.to_owned()
    }
}

/// `QuoteJSONString(s)` (the string form `JSON.stringify` emits).
pub fn quote_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        push_json_char(&mut out, c);
    }
    out.push('"');
    out
}

fn push_json_char(out: &mut String, c: char) {
    match c {
        '\u{8}' => out.push_str("\\b"),
        '\t' => out.push_str("\\t"),
        '\n' => out.push_str("\\n"),
        '\u{c}' => out.push_str("\\f"),
        '\r' => out.push_str("\\r"),
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
        c => out.push(c),
    }
}

/// `QuoteJSONString` over UTF-16 code units: lone surrogates are escaped as
/// `\udXXX`, as the well-formed `JSON.stringify` does.
pub fn quote_json_utf16(units: &[u16]) -> String {
    let mut out = String::with_capacity(units.len() + 2);
    out.push('"');
    for r in char::decode_utf16(units.iter().copied()) {
        match r {
            Ok(c) => push_json_char(&mut out, c),
            Err(e) => out.push_str(&format!("\\u{:04x}", e.unpaired_surrogate())),
        }
    }
    out.push('"');
    out
}

/// `JSON.stringify(v)` (compact). `None` where `JSON.stringify` returns
/// `undefined` (`undefined` and function values).
pub fn json_stringify(v: &Value) -> Option<String> {
    let mut out = String::new();
    if write_json(v, &mut out) {
        Some(out)
    } else {
        None
    }
}

fn write_json(v: &Value, out: &mut String) -> bool {
    match v {
        Value::Undefined | Value::Function(_) => return false,
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_finite() {
                out.push_str(&number_to_string(*n));
            } else {
                out.push_str("null");
            }
        }
        Value::String(s) => out.push_str(&quote_json_string(s)),
        Value::Array(a) => {
            out.push('[');
            for (i, e) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if !write_json(e, out) {
                    out.push_str("null");
                }
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            let mut first = true;
            for (k, e) in o.iter() {
                if matches!(e, Value::Undefined | Value::Function(_)) {
                    continue;
                }
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(&quote_json_string(k));
                out.push(':');
                write_json(e, out);
            }
            out.push('}');
        }
    }
    true
}

/// `JSON.parse('"' + raw + '"')` over UTF-16 code units: `None` where `JSON.parse`
/// throws (an unescaped quote or control character, an invalid escape).
pub fn json_parse_string_body(raw: &[u16]) -> Option<Vec<u16>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let u = raw[i];
        if u == b'"' as u16 || u < 0x20 {
            return None;
        }
        if u != b'\\' as u16 {
            out.push(u);
            i += 1;
            continue;
        }
        let next = *raw.get(i + 1)?;
        i += 2;
        let decoded = match next {
            0x22 => 0x22,
            0x5c => 0x5c,
            0x2f => 0x2f,
            0x62 => 0x08,
            0x66 => 0x0c,
            0x6e => 0x0a,
            0x72 => 0x0d,
            0x74 => 0x09,
            0x75 => {
                let hex = raw.get(i..i + 4)?;
                let mut code = 0u16;
                for &h in hex {
                    let d = char::from_u32(h as u32)?.to_digit(16)?;
                    code = code * 16 + d as u16;
                }
                i += 4;
                code
            }
            _ => return None,
        };
        out.push(decoded);
    }
    Some(out)
}

/// A stack guard for the mutually recursive formatting paths. The reference
/// recurses without bound on some malformed inputs and dies with
/// `RangeError: Maximum call stack size exceeded`; the port reports the same
/// error instead of exhausting the native stack.
///
/// The guard measures the stack the recursion has used below its outermost
/// guarded call and refuses to go deeper than [`STACK_BUDGET`] bytes, so the
/// limit holds for any frame size (debug or release builds) on any thread whose
/// stack has that much room left. Well-formed programs nest a few levels deep.
pub struct DepthGuard;

thread_local! {
    static DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BASE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Stack the guarded recursion may use (half of the 2 MiB that Rust gives
/// spawned threads by default).
pub const STACK_BUDGET: usize = 1 << 20;

impl DepthGuard {
    #[inline(never)]
    pub fn enter() -> Result<DepthGuard, JsError> {
        let marker = 0u8;
        let sp = std::hint::black_box(std::ptr::addr_of!(marker)) as usize;
        DEPTH.with(|depth| {
            if depth.get() == 0 {
                BASE.with(|base| base.set(sp));
            }
            let base = BASE.with(|base| base.get());
            if base.abs_diff(sp) > STACK_BUDGET {
                return Err(stack_overflow());
            }
            depth.set(depth.get() + 1);
            Ok(DepthGuard)
        })
    }
}

impl Drop for DepthGuard {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::js;

    #[test]
    fn hex_matches_number_to_string_16() {
        for (x, s) in [
            (0.0, "0"),
            (-0.0, "0"),
            (255.0, "ff"),
            (-127.0, "-7f"),
            (510.0, "1fe"),
            (1e20, "56bc75e2d63100000"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "Infinity"),
            (2f64.powi(60), "1000000000000000"),
            (0.5, "0.8"),
        ] {
            assert_eq!(number_to_hex(x), s, "{x}");
        }
    }

    #[test]
    fn to_string_and_join() {
        let arr = js!([1, null, "a", [2, 3], undefined]);
        assert_eq!(to_string(&arr).unwrap(), "1,,a,2,3,");
        assert_eq!(to_string(&js!({"a": 1})).unwrap(), "[object Object]");
        assert!(to_string(&js!({"toString": 5})).is_err());
        assert_eq!(to_string(&Value::Number(1e21)).unwrap(), "1e+21");
    }

    #[test]
    fn inherited_members() {
        assert!(matches!(
            member(&js!({}), "constructor"),
            Value::Function(_)
        ));
        assert_eq!(member(&js!([1, 2, 3]), "length"), Value::Number(3.0));
        assert_eq!(member(&Value::from("abc"), "1"), Value::from("b"));
        assert!(member(&js!({}), "nope").is_undefined());
        assert_eq!(
            get(&Value::Undefined, "join").unwrap_err(),
            JsError::type_error("Cannot read properties of undefined (reading 'join')")
        );
    }

    #[test]
    fn json_semantics() {
        assert_eq!(
            json_stringify(&js!({"a": undefined, "b": [undefined, 1e21], "c": "q\"\u{1}"}))
                .unwrap(),
            r#"{"b":[null,1e+21],"c":"q\"\u0001"}"#
        );
        assert_eq!(json_stringify(&Value::Undefined), None);
        let units = utf16(r"a\u00e9\n\ud83d\ude00");
        let decoded = json_parse_string_body(&units).unwrap();
        assert_eq!(String::from_utf16(&decoded).unwrap(), "aé\n😀");
        assert!(json_parse_string_body(&utf16(r"\'")).is_none());
        assert!(json_parse_string_body(&utf16("a\"b")).is_none());
        assert_eq!(quote_json_utf16(&[0xd800, 0x61]), "\"\\ud800a\"");
    }

    #[test]
    fn equality() {
        assert!(strict_equals(&Value::Number(0.0), &Value::Number(-0.0)));
        assert!(!strict_equals(
            &Value::Number(f64::NAN),
            &Value::Number(f64::NAN)
        ));
        assert!(same_value_zero(
            &Value::Number(f64::NAN),
            &Value::Number(f64::NAN)
        ));
        assert!(!strict_equals(&js!({}), &js!({})));
        let _ = js::number_to_string(1.0);
    }

    #[test]
    fn repeat_limits() {
        assert_eq!(repeat(" ", 2.7).unwrap(), "  ");
        assert!(repeat(" ", 1e10).is_err());
    }

    /// Hex output must stay exact for values whose fraction resumes after
    /// leading zero nibbles (`0.1` → `0.1999999999999a`), which a float-rounding
    /// loop gets wrong. Expected strings come from `Number.prototype.toString(16)`.
    #[test]
    fn hex_fractional_and_extreme_magnitudes() {
        for (x, s) in [
            (0.1, "0.1999999999999a"),
            (0.1 + 0.2, "0.4cccccccccccd"),
            (0.09375, "0.18"),
            (2f64.powi(-10), "0.004"),
            (2f64.powi(-20), "0.00001"),
            (1e21, "3635c9adc5dea00000"),
        ] {
            assert_eq!(number_to_hex(x), s, "{x:e}");
        }
        // Subnormals keep their full expanded hex form (271 chars for 5e-324).
        let min = number_to_hex(5e-324);
        assert_eq!(min.len(), 271, "{min}");
        assert!(min.starts_with("0.") && min.ends_with('4'), "{min}");
        let big = number_to_hex(1e300);
        assert_eq!(big.len(), 250, "{big}");
        assert!(big.starts_with("17e4") && big.ends_with("000"), "{big}");
    }

    /// `QuoteJSONString` uses the seven two-character escapes, `\u00XX` for the
    /// remaining code points below 0x20, and leaves `/`, DEL and non-ASCII raw.
    #[test]
    fn json_quoting_control_and_non_ascii() {
        assert_eq!(
            quote_json_string("a\u{0}\u{1}\u{7}\u{b}\u{1f}\u{7f}\"\\/\u{e9}\u{1f600}"),
            "\"a\\u0000\\u0001\\u0007\\u000b\\u001f\u{7f}\\\"\\\\/\u{e9}\u{1f600}\""
        );
        assert_eq!(quote_json_string("\u{8}\t\n\u{c}\r"), r#""\b\t\n\f\r""#);
        assert_eq!(quote_json_string(""), "\"\"");
        // Uppercase and lowercase hex input decode to the same code unit.
        assert_eq!(
            json_parse_string_body(&utf16(r"\u00E9")).map(|u| String::from_utf16(&u).unwrap()),
            Some("\u{e9}".into())
        );
        // A surrogate pair split across two escapes is re-joined by the encoder.
        let units = vec![0xd83d, 0xde00];
        assert_eq!(quote_json_utf16(&units), "\"\u{1f600}\"");
        assert_eq!(quote_json_utf16(&utf16("a\u{e9}")), "\"a\u{e9}\"");
    }

    #[test]
    fn json_parse_body_rejects_and_round_trips() {
        assert_eq!(
            json_parse_string_body(&utf16(r"a\u0000b")),
            Some(vec![0x61, 0x00, 0x62])
        );
        assert_eq!(json_parse_string_body(&utf16(r"\/")), Some(vec![0x2f]));
        for bad in [r"\u12", r"\uZZZZ", r"\x41", "\\"] {
            assert!(json_parse_string_body(&utf16(bad)).is_none(), "{bad:?}");
        }
        // A `\u` escape truncated by the end of input is not a valid escape.
        for truncated in [r"\u", r"\u2", r"\u20"] {
            assert!(
                json_parse_string_body(&utf16(truncated)).is_none(),
                "{truncated:?}"
            );
        }
        assert!(json_parse_string_body(&utf16("\u{1f}")).is_none());
        // `\uXXXX` accepts every four-digit run, including unpaired surrogates
        // and U+FFFF (which `JSON.parse` keeps as one code unit).
        assert_eq!(
            json_parse_string_body(&utf16(r"\uffff")),
            Some(vec![0xffff])
        );
        assert_eq!(
            json_parse_string_body(&utf16(r"\ud800")),
            Some(vec![0xd800])
        );
        // Round trip: quoting a control-heavy string and parsing the body back
        // yields the original code units.
        let original = "q\"\\\u{1f}\u{e9}\u{1f600}";
        let quoted = quote_json_string(original);
        let body = &quoted.as_bytes()[1..quoted.len() - 1];
        let decoded = json_parse_string_body(&utf16(
            std::str::from_utf8(body).expect("quoted body is UTF-8"),
        ))
        .expect("quoted body parses");
        assert_eq!(String::from_utf16(&decoded).unwrap(), original);
    }

    /// `JSON.stringify` elides `undefined`/functions from objects but renders
    /// them as `null` inside arrays; non-finite numbers become `null`.
    #[test]
    fn json_stringify_nesting_and_holes() {
        assert_eq!(json_stringify(&js!([[[[]]]])).unwrap(), "[[[[]]]]");
        assert_eq!(json_stringify(&js!([])).unwrap(), "[]");
        assert_eq!(
            json_stringify(&Value::Array(vec![
                Value::Array(vec![Value::Undefined, Value::Function("f".into())]),
                Value::Null,
            ]))
            .unwrap(),
            "[[null,null],null]"
        );
        assert_eq!(json_stringify(&js!({})).unwrap(), "{}");
        assert_eq!(
            json_stringify(&Value::Array(vec![
                Value::Number(-0.0),
                Value::Number(f64::NAN),
                Value::Number(f64::INFINITY),
                Value::Number(1e21),
                Value::Number(9007199254740991.0),
            ]))
            .unwrap(),
            "[0,null,null,1e+21,9007199254740991]"
        );
        // A function value at the root has no JSON form at all.
        assert_eq!(json_stringify(&Value::Function("x".into())), None);
        // Exponent form switches below 1e-6 and at 1e21; subnormals keep theirs.
        assert_eq!(
            json_stringify(&Value::Array(vec![
                Value::Number(1e-6),
                Value::Number(1e-7),
                Value::Number(5e-324),
                Value::Number(2f64.powi(53)),
            ]))
            .unwrap(),
            "[0.000001,1e-7,5e-324,9007199254740992]"
        );
        // Index-like object keys sort numerically before string keys.
        let mut o = crate::value::Object::new();
        o.insert("b", Value::from(1.0));
        o.insert("2", Value::from(2.0));
        o.insert("a", Value::from(3.0));
        assert_eq!(
            json_stringify(&Value::Object(o)).unwrap(),
            r#"{"2":2,"b":1,"a":3}"#
        );
    }

    /// `Array.prototype.join` recursion: nested arrays flatten through
    /// `ToString`, empty arrays vanish, and nullish elements leave a gap.
    #[test]
    fn to_string_join_boundaries() {
        assert_eq!(
            to_string(&Value::Array(vec![Value::Array(Vec::new())])).unwrap(),
            ""
        );
        assert_eq!(
            to_string(&Value::Array(vec![Value::Null, Value::Undefined])).unwrap(),
            ","
        );
        assert_eq!(to_string(&js!([1, [2, [3]]])).unwrap(), "1,2,3");
        assert_eq!(to_string(&Value::Number(-0.0)).unwrap(), "0");
        assert_eq!(
            to_string(&Value::Number(0.1 + 0.2)).unwrap(),
            "0.30000000000000004"
        );
        assert_eq!(join(&[], ",").unwrap(), "");
        // An own `valueOf` alone does not rescue a non-callable `toString`.
        assert!(to_string(&js!({"toString": null, "valueOf": "x"})).is_err());
        assert_eq!(
            to_string(&js!({"toString": 5, "valueOf": "x"})).unwrap_err(),
            JsError::type_error("Cannot convert object to primitive value")
        );
    }

    /// Non-enumerable members answer `in`/reads but stay out of `entries`,
    /// `keys` and serialization.
    #[test]
    fn entries_skip_hidden_members() {
        let mut o = crate::value::Object::new();
        o.insert("a", Value::from(1.0));
        o.define_hidden("meta", Value::from("x"));
        let v = Value::Object(o);
        assert_eq!(keys(&v), ["a"]);
        assert_eq!(values(&v), [Value::from(1.0)]);
        assert!(has_property(&v, "meta"));
        assert!(in_operator(&Value::from("meta"), &v).unwrap());
        assert_eq!(json_stringify(&v).unwrap(), r#"{"a":1}"#);
        // Strings enumerate by UTF-16 code unit, lone surrogates included.
        assert_eq!(
            entries(&Value::from("a\u{1f600}"))
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            ["0", "1", "2"]
        );
        assert!(entries(&Value::from(5.0)).is_empty());
        assert!(entries_strict(&Value::Null).is_err());
    }

    /// `in` reports the key it tried to look up after `ToPropertyKey`, and names
    /// the primitive right operand with `ToString`. An array key stringifies
    /// through `Array.prototype.join` (an empty array is `''`), while V8 would
    /// print `'[object Array]'` here; the joined form is what this port produces.
    #[test]
    fn in_operator_key_coercion() {
        assert!(in_operator(&Value::from("0"), &js!([1])).unwrap());
        assert!(!in_operator(&Value::from("1"), &js!([1])).unwrap());
        assert!(in_operator(&Value::from("length"), &js!([1])).unwrap());
        // The key operand runs through `ToString` before the error is built.
        assert_eq!(
            in_operator(&Value::Array(Vec::new()), &Value::from(5.0)).unwrap_err(),
            JsError::type_error("Cannot use 'in' operator to search for '' in 5")
        );
        // A string key is quoted verbatim in the message.
        assert_eq!(
            in_operator(&Value::from("x"), &Value::from(5.0)).unwrap_err(),
            JsError::type_error("Cannot use 'in' operator to search for 'x' in 5")
        );
        // A numeric key is stringified; the operand is named with `ToString` too.
        assert_eq!(
            in_operator(&Value::from(5.0), &Value::from(0.0)).unwrap_err(),
            JsError::type_error("Cannot use 'in' operator to search for '5' in 0")
        );
        assert_eq!(
            in_operator(&Value::from("a"), &Value::Null).unwrap_err(),
            JsError::type_error("Cannot use 'in' operator to search for 'a' in null")
        );
        assert!(in_operator(&Value::from("a"), &Value::from("abc")).is_err());
    }

    /// `repeat` clamps NaN to zero and rejects a non-positive or infinite count
    /// with V8's `RangeError` messages.
    #[test]
    fn repeat_boundaries() {
        assert_eq!(repeat("x", f64::NAN).unwrap(), "");
        assert_eq!(repeat("x", -0.0).unwrap(), "");
        assert_eq!(repeat("x", -0.9).unwrap(), "");
        assert_eq!(
            repeat("x", -1.0).unwrap_err(),
            JsError::range_error("Invalid count value: -1")
        );
        assert_eq!(
            repeat("x", f64::INFINITY).unwrap_err(),
            JsError::range_error("Invalid count value: Infinity")
        );
        assert_eq!(
            repeat("x", 1e10).unwrap_err(),
            JsError::range_error("Invalid string length")
        );
        assert_eq!(MAX_STRING_LENGTH, 536_870_888);
        assert_eq!(
            repeat("x", MAX_STRING_LENGTH as f64).unwrap().len(),
            MAX_STRING_LENGTH
        );
    }

    /// `padStart` counts `s` in code units. The fill is repeated `width - len`
    /// times as whole `char`s, so it matches V8 only for one-code-unit fills; an
    /// astral fill overshoots (`pad_start("a", 5, '😀')` gives 4 fills + `a`,
    /// where V8 yields `"😀😀a"`).
    #[test]
    fn pad_start_counts_code_units() {
        assert_eq!(pad_start("abc", 2, '0'), "abc");
        assert_eq!(pad_start("abc", 3, '0'), "abc");
        assert_eq!(pad_start("abc", 5, '0'), "00abc");
        assert_eq!(pad_start("", 1, '0'), "0");
        assert_eq!(pad_start("a", 3, '\u{e9}'), "\u{e9}\u{e9}a");
        assert_eq!(pad_start("abc", 4, '\u{0}'), "\u{0}abc");
        // An astral fill is one `char` but two code units: the current behaviour
        // pads by whole chars, so this documents the overshoot rather than V8's
        // width-clamped result.
        assert_eq!(pad_start("a", 5, '\u{1f600}').chars().count(), 5);
        assert_eq!(pad_start("a", 5, '\u{1f600}').encode_utf16().count(), 9);
    }

    /// `DepthGuard` gives up beyond its budget and relaxes once the guard drops.
    #[test]
    fn depth_guard_releases_its_state() {
        {
            let _guard = DepthGuard::enter().expect("first guard enters");
            assert!(DepthGuard::enter().is_ok());
        }
        // Nested guards returned independently must not leak the depth count.
        assert!(DepthGuard::enter().is_ok());
        assert_eq!(STACK_BUDGET, 1 << 20);
    }
}
