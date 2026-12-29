//! Port of `lang/unparser.js`: regenerate DSL source from a compiled program.
//!
//! [`unparse`] serializes the validator's output (`{plans, vars, render,
//! searchNamespaces, ...}`) back to DSL text, applying per-step parameter
//! overrides; [`apply_parameter_updates`] is the compile → override → unparse
//! convenience; [`format_value`], [`unparse_call`] and [`unparse_chain`] are
//! the reference's other exports, and [`format_let_expr`] (module-private in the
//! reference) is public here as well.
//!
//! The reference functions return arbitrary JavaScript values in places (a
//! `palette`-typed parameter formats to the raw value, a `geometry` parameter
//! without a default to `undefined`), and its callers compare results with `===`
//! and stringify them with template literals or `Array.prototype.join`. The port
//! keeps those semantics: formatting helpers return a [`Value`], and every
//! stringification goes through [`jsv`]'s `ToString`/`join` rules. Errors the
//! reference throws on malformed input are returned as [`JsError`]s with V8's
//! messages.

pub mod jsv;

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use crate::error::JsError;
use crate::registry::Registry;
use crate::value::{Object, Value};

use crate::js::math_round;
use jsv::{
    DepthGuard, cannot_read, entries, get, get_opt, get_v, is_finite_number, is_object_like,
    iterate, iterate_anon, join, keys, member, not_a_function, number_to_hex, object_member,
    pad_start, quote_json_string, quote_json_utf16, repeat, same_value_zero, set_plain,
    spread_into, strict_equals, to_number, to_property_key, to_string, utf16, values,
};

/// Oscillator type number → `oscKind` member (`oscKindNames`).
const OSC_KIND_NAMES: &[&str] = &[
    "sine", "tri", "saw", "sawInv", "square", "noise1d", "noise2d",
];

/// The member names of `stdEnums.oscKind` (`lang/std_enums.js`): the names the
/// `oscKind` namespace shares with `oscType` (`noise` only exists in `oscKind`).
const OSC_KIND_ENUM_MEMBERS: &[&str] = &[
    "sine", "tri", "saw", "sawInv", "square", "noise", "noise1d", "noise2d",
];

/// MIDI mode number → `midiMode` member (`midiModeNames`).
const MIDI_MODE_NAMES: &[&str] = &[
    "noteChange",
    "gateNote",
    "gateVelocity",
    "triggerNote",
    "velocity",
    "cc",
    "cc14",
    "nrpn",
    "pitchBend",
    "pressure",
    "polyPressure",
];

/// Audio band number → `audioBand` member (`audioBandNames`).
const AUDIO_BAND_NAMES: &[&str] = &["low", "mid", "high", "vol", "raw"];

/// `options.customFormatter(value, spec)`: a `null`/`undefined` result falls
/// through to the built-in formatting.
pub type CustomFormatter<'a> = Rc<dyn Fn(&Value, &Value) -> Result<Value, JsError> + 'a>;

/// `options.getEffectDef(op, namespace)`: the effect definition of a step (a
/// falsy result means none).
pub type EffectDefLookup<'a> = Rc<dyn Fn(&Value, &Value) -> Result<Value, JsError> + 'a>;

/// `options.formatTemp(index)`: the DSL of the nested chain that produces the
/// temporary surface `index`.
pub type FormatTemp<'a> = Rc<dyn Fn(&Value) -> Result<Value, JsError> + 'a>;

/// The options object of `unparse`, `unparseCall` and `formatValue`.
///
/// Value-typed members hold the option as the reference reads it (`undefined`
/// when absent); they are reference-counted so the `{ ...options, key }` copies
/// the reference makes per call stay cheap.
#[derive(Clone, Default)]
pub struct UnparseOptions<'a> {
    /// `customFormatter`.
    pub custom_formatter: Option<CustomFormatter<'a>>,
    /// `enums`: the enum tree `formatValue` resolves `spec.enum` paths in.
    /// `unparse` substitutes the standard enums when this is falsy.
    pub enums: Rc<Value>,
    /// `getEffectDef`.
    pub get_effect_def: Option<EffectDefLookup<'a>>,
    /// `omitSearchDirective` (truthy: no `search` line).
    pub omit_search_directive: Rc<Value>,
    /// `multilineKwargs` (anything but `false` enables multi-line calls).
    pub multiline_kwargs: Rc<Value>,
    /// `indent` (the chain indent of a call; non-finite reads as 0).
    pub indent: Rc<Value>,
    /// `specs`: parameter specs of the call being formatted (effect globals).
    pub specs: Rc<Value>,
    /// `schemaSpecs`: op-schema specs that only feed default suppression.
    pub schema_specs: Rc<Value>,
    /// `formatTemp`.
    pub format_temp: Option<FormatTemp<'a>>,
    pub let_arguments: bool,
    /// Let bindings already written in enclosing scopes.
    pub visible_lets: Rc<HashSet<String>>,
    /// `keepLetNames`: keep plain effect `let` references by name when the program draws.
    pub keep_let_names: Option<bool>,
}

impl std::fmt::Debug for UnparseOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnparseOptions")
            .field("custom_formatter", &self.custom_formatter.is_some())
            .field("enums", &self.enums.is_truthy())
            .field("get_effect_def", &self.get_effect_def.is_some())
            .field("omit_search_directive", &self.omit_search_directive)
            .field("multiline_kwargs", &self.multiline_kwargs)
            .field("indent", &self.indent)
            .field("format_temp", &self.format_temp.is_some())
            .finish()
    }
}

/// `names[key] || fallback`.
fn name_or(names: &[&str], key: &Value, fallback: &str) -> Result<Value, JsError> {
    // `indexedName`: only an integer inside the list selects a name.
    if let Value::Number(n) = key
        && n.is_finite()
        && n.fract() == 0.0
        && *n >= 0.0
        && (*n as usize) < names.len()
    {
        return Ok(Value::from(names[*n as usize]));
    }
    Ok(fallback.into())
}

/// `a || b`.
fn or(a: Value, b: impl FnOnce() -> Value) -> Value {
    if a.is_truthy() { a } else { b() }
}

/// `x > 0` for a JavaScript value (`ToNumber` comparison; `NaN` is never greater).
fn greater_than_zero(x: &Value) -> Result<bool, JsError> {
    Ok(to_number(x)? > 0.0)
}

/// `s.<method>` where `s` must be a string: the string, or the `TypeError` the
/// reference throws when `s` is not one.
fn str_method<'v>(s: &'v Value, expr: &str, method: &str) -> Result<&'v str, JsError> {
    match s {
        Value::String(text) => Ok(text),
        Value::Undefined | Value::Null => Err(cannot_read(s, method)),
        _ => Err(not_a_function(&format!("{expr}.{method}"))),
    }
}

/// `path.join(sep)` where `path` must be an array.
fn array_join(path: &Value, sep: &str, expr: &str) -> Result<String, JsError> {
    match path {
        Value::Array(items) => join(items, sep),
        Value::Undefined | Value::Null => Err(cannot_read(path, "join")),
        _ => Err(not_a_function(&format!("{expr}.join"))),
    }
}

/// The value an `Array.prototype.join` pushes for an element (`null` and
/// `undefined` become empty strings); `lines.push(comment)` relies on it.
fn join_elem(v: &Value) -> Result<String, JsError> {
    if v.is_nullish() {
        Ok(String::new())
    } else {
        to_string(v)
    }
}

/// `x.length > 0` for an optional collection.
fn has_length(x: &Value) -> Result<bool, JsError> {
    greater_than_zero(&member(x, "length"))
}

/// `formatEnumName(name)`: drop an `Enum` suffix.
fn format_enum_name(name: &str) -> String {
    name.strip_suffix("Enum").unwrap_or(name).to_owned()
}

/// `formatLosslessNumber(value)`: a finite number without rounding and without
/// exponent notation (which the DSL's numeric literal grammar lacks).
pub fn format_lossless_number(value: f64) -> String {
    // A value that is not finite has no literal, so it is written as the
    // division that the parser folds back to the same value.
    if value.is_nan() {
        return "0 / 0".to_owned();
    }
    if value == f64::INFINITY {
        return "1 / 0".to_owned();
    }
    if value == f64::NEG_INFINITY {
        return "-1 / 0".to_owned();
    }
    if value == 0.0 && value.is_sign_negative() {
        return "-0".to_owned();
    }
    let text = crate::js::number_to_string(value);
    if !text.contains(['e', 'E']) {
        return text;
    }
    let lower = text.to_lowercase();
    let (coefficient, exponent_text) = lower.split_once('e').expect("exponent notation");
    let exponent = crate::js::string_to_number(exponent_text);
    let negative = coefficient.starts_with('-');
    let unsigned = if negative {
        &coefficient[1..]
    } else {
        coefficient
    };
    let (integer_part, fraction_part) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    let digits = format!("{integer_part}{fraction_part}");
    let decimal_index = integer_part.len() as f64 + exponent;
    let sign = if negative { "-" } else { "" };
    if decimal_index <= 0.0 {
        return format!("{sign}0.{}{digits}", "0".repeat((-decimal_index) as usize));
    }
    let decimal_index = decimal_index as usize;
    if decimal_index >= digits.len() {
        return format!("{sign}{digits}{}", "0".repeat(decimal_index - digits.len()));
    }
    format!(
        "{sign}{}.{}",
        &digits[..decimal_index],
        &digits[decimal_index..]
    )
}

/// `formatNumberText(value)`: a numeric field of an automation descriptor
/// (osc, midi, audio). Numbers use the lossless form; other values keep
/// their `String()` text.
fn format_number_text(value: &Value) -> Result<String, JsError> {
    if let Value::Number(n) = value {
        Ok(format_lossless_number(*n))
    } else {
        to_string(value)
    }
}

/// `quotedScanEndsAtClose(value, quote)`: true when the lexer scan of
/// `"value"` or `'value'` stops at the closing quote. The scan stops at an
/// unescaped quote, newline or carriage return — a bare CR ends an ordinary
/// quoted literal with L002, exactly as a bare LF does — and a backslash
/// always takes the next character with it.
fn quoted_scan_ends_at_close(value: &str, quote: char) -> bool {
    let text: Vec<char> = value.chars().chain(std::iter::once(quote)).collect();
    let value_len = text.len() - 1;
    let mut i = 0usize;
    while i < text.len() && text[i] != quote && text[i] != '\n' && text[i] != '\r' {
        i += if text[i] == '\\' && i + 1 < text.len() {
            2
        } else {
            1
        };
    }
    i == value_len
}

/// `stringQuoteFor(value)`: the first quote form whose literal the lexer
/// reads back as `value`, or `None`. Triple quotes come first for multi-line
/// values.
fn string_quote_for(value: &str) -> Option<&'static str> {
    const TRIPLE: &str = "\"\"\"";
    let forms: &[&str] = if value.contains('\n') {
        &[TRIPLE, "\"", "'"]
    } else {
        &["\"", "'", TRIPLE]
    };
    forms.iter().copied().find(|form| {
        if *form == TRIPLE {
            let text = format!("{value}{TRIPLE}");
            text.find(TRIPLE).is_some_and(|i| i == value.len())
        } else {
            quoted_scan_ends_at_close(value, form.chars().next().expect("single-char form"))
        }
    })
}

/// `formatStringLiteral(value)`: a string value as a DSL string literal.
///
/// The lexer keeps the content of a string literal as written and does not
/// decode escapes, so `"a\"b"` gives the value `a, \, ", b`. The value is
/// written back with that same content, which compiles to the same value. A
/// value that no quote form holds (for example it's `"hi"`) gets a backslash
/// before each double quote and newline that would end a double-quoted
/// string, and before a last lone backslash. That text then stays the same.
fn format_string_literal(value: &str) -> String {
    let mut content = value.to_owned();
    if string_quote_for(&content).is_none() {
        content = String::new();
        let chars: Vec<char> = value.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            if ch == '\\' {
                if i + 1 < chars.len() {
                    content.push(ch);
                    content.push(chars[i + 1]);
                    i += 2;
                } else {
                    content.push('\\');
                    content.push('\\');
                    i += 1;
                }
            } else {
                if ch == '"' || ch == '\n' {
                    content.push('\\');
                }
                content.push(ch);
                i += 1;
            }
        }
    }
    let quote = string_quote_for(&content).expect("the rewritten content has a quote form");
    format!("{quote}{content}{quote}")
}

/// `/^[a-zA-Z_][a-zA-Z0-9_]*$/`.
fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// `/^[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*)+$/`.
fn is_enum_path(s: &str) -> bool {
    let segments: Vec<&str> = s.split('.').collect();
    segments.len() > 1 && segments.iter().all(|seg| is_identifier(seg))
}

/// `(n) => Math.max(0, Math.min(255, Math.round(n * 255))).toString(16).padStart(2, '0')`.
fn to_hex_clamped(n: &Value) -> Result<String, JsError> {
    // `formatColorLiteral`: a non-finite component counts as zero.
    let component = n.as_f64().filter(|value| value.is_finite()).unwrap_or(0.0);
    let rounded = math_round(component * 255.0);
    let clamped = rounded.clamp(0.0, 255.0);
    Ok(pad_start(&number_to_hex(clamped), 2, '0'))
}

/// `(n) => Math.round(n * 255).toString(16).padStart(2, '0')` (the unclamped
/// `vec4` hex form).
fn to_hex_unclamped(n: &Value) -> Result<String, JsError> {
    let rounded = math_round(to_number(n)? * 255.0);
    Ok(pad_start(&number_to_hex(rounded), 2, '0'))
}

fn hex_color(items: &[Value], count: usize, clamped: bool) -> Result<Value, JsError> {
    let mut out = String::from("#");
    for i in 0..count {
        let n = items.get(i).cloned().unwrap_or(Value::Undefined);
        out.push_str(&if clamped {
            to_hex_clamped(&n)?
        } else {
            to_hex_unclamped(&n)?
        });
    }
    Ok(out.into())
}

/// `items.map(v => formatValue(v, null, options)).join(', ')`.
fn format_list(items: &[Value], options: &UnparseOptions<'_>) -> Result<String, JsError> {
    let mut formatted = Vec::with_capacity(items.len());
    for v in items {
        formatted.push(format_value(v, &Value::Null, options, &Value::Undefined)?);
    }
    join(&formatted, ", ")
}

/// `decodeJsonStringLiteralContent(raw)` (`lang/stringLiterals.js`) as UTF-16
/// code units: `JSON.parse('"' + raw + '"')`, or — when that throws — a decode of
/// the small escape set the lexer accepts in single-quoted strings that keeps
/// unknown escapes verbatim.
fn decode_json_string_literal_content(raw: &Value) -> Result<Vec<u16>, JsError> {
    if let Ok(text) = to_string(raw)
        && let Some(units) = jsv::json_parse_string_body(&utf16(&text))
    {
        return Ok(units);
    }
    fn escape(next: &[u16]) -> Option<&'static str> {
        let s = String::from_utf16(next).ok()?;
        Some(match s.as_str() {
            "'" => "'",
            "\"" => "\"",
            "\\" => "\\",
            "n" => "\n",
            "r" => "\r",
            "t" => "\t",
            "b" => "\u{8}",
            "f" => "\u{c}",
            "v" => "\u{b}",
            "0" => "\0",
            _ => return None,
        })
    }
    // `typeof raw !== 'string'` throws before any decode.
    if !matches!(raw, Value::String(_)) {
        return Err(crate::error::JsError::type_error(
            "decodeJsonStringLiteralContent requires a string",
        ));
    }
    let backslash = b'\\' as u16;
    let mut decoded: Vec<u16> = Vec::new();
    match raw {
        Value::String(s) => {
            let units = utf16(s);
            let mut i = 0;
            while i < units.len() {
                if units[i] != backslash || i + 1 >= units.len() {
                    decoded.push(units[i]);
                    i += 1;
                    continue;
                }
                i += 1;
                let next = &units[i..i + 1];
                match escape(next) {
                    Some(e) => decoded.extend(e.encode_utf16()),
                    None => {
                        decoded.push(backslash);
                        decoded.extend_from_slice(next);
                    }
                }
                i += 1;
            }
        }
        _ => {
            // Array-likes iterate their elements (`raw[i]`, `raw.length`).
            let length = to_number(&member(raw, "length"))?;
            let mut i = 0.0;
            while i < length {
                let item = get_v(raw, &Value::Number(i))?;
                if !strict_equals(&item, &Value::from("\\")) || i + 1.0 >= length {
                    decoded.extend(to_string(&item)?.encode_utf16());
                    i += 1.0;
                    continue;
                }
                i += 1.0;
                let next = get_v(raw, &Value::Number(i))?;
                let key = to_property_key(&next)?;
                match escape(&utf16(&key)) {
                    Some(e) if key.encode_utf16().count() == 1 => decoded.extend(e.encode_utf16()),
                    _ => {
                        decoded.push(backslash);
                        decoded.extend(to_string(&next)?.encode_utf16());
                    }
                }
                i += 1.0;
            }
        }
    }
    Ok(decoded)
}

/// `JSON.stringify(decodeJsonStringLiteralContent(raw))`.
fn stringify_decoded(raw: &Value) -> Result<String, JsError> {
    Ok(quote_json_utf16(&decode_json_string_literal_content(raw)?))
}

/// `node && node.type === 'Number' ? node.value : undefined`.
fn num_val(node: &Value) -> Value {
    if node.is_truthy() && strict_equals(&get_opt(node, "type"), &"Number".into()) {
        get_opt(node, "value")
    } else {
        Value::Undefined
    }
}

/// `x.path[x.path.length - 1]`.
fn last_path_segment(path: &Value) -> Result<Value, JsError> {
    let index = to_number(&get(path, "length")?)? - 1.0;
    get_v(path, &Value::Number(index))
}

fn is_type(v: &Value, t: &str) -> bool {
    strict_equals(&get_opt(v, "type"), &Value::from(t))
}

/// `formatOscillator(osc)`: an oscillator value as `osc(...)`.
fn format_oscillator(osc: &Value) -> Result<Value, JsError> {
    let ast = get_opt(osc, "_ast");
    if is_type(&ast, "Oscillator") {
        return format_let_expr(&ast, &UnparseOptions::default());
    }
    let type_name = name_or(OSC_KIND_NAMES, &get(osc, "oscType")?, "sine")?;
    let mut parts = vec![format!("type: oscKind.{}", to_string(&type_name)?)];

    // Only include non-default values
    let min = get(osc, "min")?;
    if !strict_equals(&min, &Value::Number(0.0)) {
        parts.push(format!("min: {}", format_number_text(&min)?));
    }
    let max = get(osc, "max")?;
    if !strict_equals(&max, &Value::Number(1.0)) {
        parts.push(format!("max: {}", format_number_text(&max)?));
    }
    let speed = get(osc, "speed")?;
    if !strict_equals(&speed, &Value::Number(1.0)) {
        parts.push(format!("speed: {}", format_number_text(&speed)?));
    }
    let offset = get(osc, "offset")?;
    if !strict_equals(&offset, &Value::Number(0.0)) {
        parts.push(format!("offset: {}", format_number_text(&offset)?));
    }
    let seed = get(osc, "seed")?;
    // Only the noise kinds read the seed
    if !strict_equals(&seed, &Value::Number(1.0))
        && (strict_equals(&get(osc, "oscType")?, &Value::Number(5.0))
            || strict_equals(&get(osc, "oscType")?, &Value::Number(6.0)))
    {
        parts.push(format!("seed: {}", format_number_text(&seed)?));
    }
    Ok(format!("osc({})", parts.join(", ")).into())
}

/// `formatMidi(midi)`: a MIDI value as `midi(...)`.
fn format_midi(midi: &Value) -> Result<Value, JsError> {
    let channel = get(midi, "channel")?;
    let zone = get(midi, "zone")?;
    if (channel.is_truthy() && is_object_like(&channel))
        || (zone.is_truthy() && is_object_like(&zone))
    {
        return format_let_expr(midi, &UnparseOptions::default());
    }
    let ast = get_opt(midi, "_ast");
    if is_type(&ast, "Midi") {
        return format_let_expr(&ast, &UnparseOptions::default());
    }
    let mut parts = if !zone.is_undefined() {
        let lower = strict_equals(&zone, &Value::Number(0.0));
        vec![format!(
            "zone: midiZone.{}",
            if lower { "lower" } else { "upper" }
        )]
    } else {
        vec![format!("channel: {}", to_string(&channel)?)]
    };
    let members = get(midi, "members")?;
    if !members.is_undefined() {
        parts.push(format!("members: {}", to_string(&members)?));
    }

    // Only include non-default values
    let mode_name = name_or(MIDI_MODE_NAMES, &get(midi, "mode")?, "velocity")?;
    if !strict_equals(&mode_name, &"velocity".into()) {
        parts.push(format!("mode: midiMode.{}", to_string(&mode_name)?));
    }
    let cc = get(midi, "cc")?;
    if !cc.is_undefined() {
        parts.push(format!("cc: {}", to_string(&cc)?));
    }
    let nrpn = get(midi, "nrpn")?;
    if !nrpn.is_undefined() {
        parts.push(format!("nrpn: {}", to_string(&nrpn)?));
    }
    let min = get(midi, "min")?;
    if !strict_equals(&min, &Value::Number(0.0)) {
        parts.push(format!("min: {}", format_number_text(&min)?));
    }
    let max = get(midi, "max")?;
    if !strict_equals(&max, &Value::Number(1.0)) {
        parts.push(format!("max: {}", format_number_text(&max)?));
    }
    let sensitivity = get(midi, "sensitivity")?;
    if !strict_equals(&sensitivity, &Value::Number(1.0)) {
        parts.push(format!(
            "sensitivity: {}",
            format_number_text(&sensitivity)?
        ));
    }
    if let Value::String(name) = get(midi, "name")?
        && !name.is_empty()
    {
        parts.push(format!("name: {}", quote_json_string(&name)));
    }
    if let Value::String(id) = get(midi, "id")?
        && !id.is_empty()
    {
        parts.push(format!("id: {}", quote_json_string(&id)));
    }
    Ok(format!("midi({})", parts.join(", ")).into())
}

/// `formatAudio(audio)`: an audio value as `audio(...)`.
fn format_audio(audio: &Value) -> Result<Value, JsError> {
    let band = get(audio, "band")?;
    if band.is_truthy() && is_object_like(&band) {
        return format_let_expr(audio, &UnparseOptions::default());
    }
    let ast = get_opt(audio, "_ast");
    if is_type(&ast, "Audio") {
        return format_let_expr(&ast, &UnparseOptions::default());
    }
    let band_name = name_or(AUDIO_BAND_NAMES, &band, "low")?;
    let mut parts = vec![format!("band: audioBand.{}", to_string(&band_name)?)];

    // Only include non-default values
    let min = get(audio, "min")?;
    if !strict_equals(&min, &Value::Number(0.0)) {
        parts.push(format!("min: {}", format_number_text(&min)?));
    }
    let max = get(audio, "max")?;
    if !strict_equals(&max, &Value::Number(1.0)) {
        parts.push(format!("max: {}", format_number_text(&max)?));
    }
    let channel = get(audio, "channel")?;
    if channel.is_integer() && channel.as_f64().is_some_and(|c| c >= 1.0) {
        parts.push(format!("channel: {}", to_string(&channel)?));
    }
    if let Value::String(name) = get(audio, "name")?
        && !name.is_empty()
    {
        parts.push(format!("name: {}", quote_json_string(&name)));
    }
    if let Value::String(id) = get(audio, "id")?
        && !id.is_empty()
    {
        parts.push(format!("id: {}", quote_json_string(&id)));
    }
    Ok(format!("audio({})", parts.join(", ")).into())
}

/// The `enums` walk of `formatValue`: `node = node && node[part] ? node[part] : null`
/// over every segment of the enum path. Own members are walked by reference;
/// inherited and primitive members (rare) continue on owned copies.
fn walk_enum_path<'v>(enums: &'v Value, parts: &[&str]) -> std::borrow::Cow<'v, Value> {
    use std::borrow::Cow;
    let mut node = enums;
    for (i, part) in parts.iter().enumerate() {
        if !node.is_truthy() {
            return Cow::Owned(Value::Null);
        }
        let own = match node {
            Value::Object(o) => o.get(part),
            Value::Array(a) if crate::value::is_array_index(part) => {
                part.parse::<usize>().ok().and_then(|i| a.get(i))
            }
            _ => None,
        };
        match own {
            Some(next) => {
                if !next.is_truthy() {
                    return Cow::Owned(Value::Null);
                }
                node = next;
            }
            None => {
                let mut owned = member(node, part);
                if !owned.is_truthy() {
                    return Cow::Owned(Value::Null);
                }
                for part in &parts[i + 1..] {
                    let next = member(&owned, part);
                    if !next.is_truthy() {
                        return Cow::Owned(Value::Null);
                    }
                    owned = next;
                }
                return Cow::Owned(owned);
            }
        }
    }
    Cow::Borrowed(node)
}

/// `formatValue(value, spec, options, sourceForm)`: one parameter value as DSL.
///
/// `spec` is the parameter spec (`null`/`undefined` when unknown); `source_form`
/// is the validator's `argSources` tag (`'array'` round-trips `[…]` literals).
pub fn format_value(
    value: &Value,
    spec: &Value,
    options: &UnparseOptions<'_>,
    source_form: &Value,
) -> Result<Value, JsError> {
    let _depth = DepthGuard::enter()?;
    // Temporary surfaces represent nested effect chains, not named surfaces.
    if is_kind_temp(value)
        && let Some(format_temp) = &options.format_temp
    {
        return format_temp(&get_opt(value, "index"));
    }
    let empty_enums = Value::Object(Object::new());
    let enums: &Value = if options.enums.is_undefined() {
        &empty_enums
    } else {
        &options.enums
    };

    // Try custom formatter first if provided
    if let Some(custom_formatter) = &options.custom_formatter {
        let custom = custom_formatter(value, spec)?;
        if !custom.is_nullish() {
            return Ok(custom);
        }
    }

    if value.is_nullish() {
        return Ok("null".into());
    }

    let spec_type = get_opt(spec, "type");
    let is_lossless_vector = strict_equals(&spec_type, &"vec4".into())
        && strict_equals(&get_opt(&get_opt(spec, "ui"), "format"), &"vector".into())
        && matches!(value, Value::Array(a) if a.len() == 4 && a.iter().all(is_finite_number));
    if is_lossless_vector {
        let Value::Array(items) = value else {
            unreachable!()
        };
        let parts: Vec<String> = items
            .iter()
            .map(|v| format_lossless_number(v.as_f64().unwrap_or(f64::NAN)))
            .collect();
        return Ok(format!("[{}]", parts.join(", ")).into());
    }

    // Round-trip array literal source form: when the validator tagged an arg as
    // having come from a `[…]` source, emit it back as `[…]`.
    if strict_equals(source_form, &"array".into())
        && let Value::Array(items) = value
    {
        return Ok(format!("[{}]", format_list(items, options)?).into());
    }

    // Handle variable reference marker - output just the variable name
    if is_object_like(value) {
        let var_ref = get_opt(value, "_varRef");
        if var_ref.is_truthy() {
            return Ok(var_ref);
        }
    }

    let ast = get_opt(value, "_ast");
    if is_type(&ast, "Ident") {
        return get(&ast, "name");
    }

    // Arrow-function arguments compile to {fn} objects that keep their
    // parser Func node, which carries the let name when one was used.
    if is_type(&ast, "Func") {
        return format_let_expr(&ast, options);
    }

    if let Value::Bool(b) = value {
        return Ok(if *b { "true" } else { "false" }.into());
    }

    // A Color value node writes as its hex literal.
    if strict_equals(&get_opt(value, "type"), &"Color".into()) {
        let components = get_opt(value, "value");
        if matches!(components, Value::Array(_)) {
            return format_color_literal(&components);
        }
    }

    // Handle inline choices - look up enum name from numeric value
    let choices = get_opt(spec, "choices");
    if choices.is_truthy() && matches!(value, Value::Number(_)) {
        for (name, val) in entries(&choices) {
            if name.ends_with(':') {
                continue; // skip group labels
            }
            if strict_equals(&val, value) {
                return Ok(format_enum_name(&name).into());
            }
        }
    }

    // Handle global enum reference (e.g., spec.enum = "palette")
    let enum_spec = get_opt(spec, "enum");
    if enum_spec.is_truthy() && matches!(value, Value::Number(_)) {
        let enum_path = str_method(&enum_spec, "enumPath", "split")?;
        let parts: Vec<&str> = enum_path.split('.').collect();
        let node = walk_enum_path(enums, &parts);
        if is_object_like(&node) {
            for (name, val) in entries(&node) {
                let num_val = if is_object_like(&val) && jsv::has_property(&val, "value") {
                    member(&val, "value")
                } else {
                    val
                };
                if strict_equals(&num_val, value) {
                    return Ok(name.into());
                }
            }
        }
    }

    // Handle enum string values — strip namespace prefix (e.g., "oscType.sine" → "sine")
    if enum_spec.is_truthy()
        && let Value::String(s) = value
    {
        let prefix = format!("{}.", to_string(&enum_spec)?);
        if let Some(rest) = s.strip_prefix(&prefix) {
            return Ok(rest.into());
        }
    }

    // Handle surface, volume and geometry types
    if let Some(formatted) = format_reference_type(value, spec, &spec_type)? {
        return Ok(formatted);
    }

    // Handle member type (enum path already formatted) and palette type
    if strict_equals(&spec_type, &"member".into()) || strict_equals(&spec_type, &"palette".into()) {
        return Ok(value.clone());
    }

    // Handle automation objects (Oscillator, Midi, Audio)
    if is_object_like(value) {
        if is_type(value, "Oscillator")
            || strict_equals(&get_opt(value, "oscillator"), &true.into())
        {
            return format_oscillator(value);
        }
        if is_type(value, "Midi") {
            return format_midi(value);
        }
        if is_type(value, "Audio") {
            return format_audio(value);
        }
    }

    if let Value::Number(n) = value {
        // Emit the shortest representation that reparses to the same value.
        return Ok(format_lossless_number(*n).into());
    }

    if let Value::String(s) = value {
        // A literal hex colour stays unquoted unless the parameter free text
        // requires a quoted string.
        if !strict_equals(&spec_type, &"string".into()) && is_hex_color_literal(s) {
            return Ok(value.clone());
        }
        let needs_quoting =
            strict_equals(&spec_type, &"string".into()) || (!is_identifier(s) && !is_enum_path(s));
        if needs_quoting {
            return Ok(format_string_literal(s).into());
        }
        return Ok(value.clone());
    }

    // Handle both regular arrays and typed arrays
    if let Value::Array(arr) = value {
        return format_array(arr, &spec_type, options);
    }

    if let Value::Object(_) = value {
        return format_object(value, spec, options, &ast);
    }

    Ok(to_string(value)?.into())
}

/// `formatValue`'s surface, volume and geometry branches (`None` for other
/// parameter types).
#[inline(never)]
fn format_reference_type(
    value: &Value,
    spec: &Value,
    spec_type: &Value,
) -> Result<Option<Value>, JsError> {
    // Handle surface type
    if strict_equals(spec_type, &"surface".into()) {
        // Handle object surface references (e.g., {kind: 'output', name: 'o1'})
        if is_object_like(value) {
            let name = get_opt(value, "name");
            if name.is_truthy() {
                if strict_equals(&name, &"none".into()) {
                    return Ok(Some("none".into()));
                }
                return Ok(Some(format!("read({})", to_string(&name)?).into()));
            }
        }
        return Ok(Some(match value {
            Value::String(s) if !s.is_empty() => {
                if s == "none" {
                    "none".into()
                } else if s.contains('(') {
                    value.clone()
                } else {
                    format!("read({s})").into()
                }
            }
            _ => {
                let default_surface = or(get_opt(spec, "default"), || "inputTex".into());
                if strict_equals(&default_surface, &"none".into()) {
                    "none".into()
                } else {
                    format!("read({})", to_string(&default_surface)?).into()
                }
            }
        }));
    }
    // Handle volume and geometry types: a name, the value, or the default
    let volume = strict_equals(spec_type, &"volume".into());
    if volume || strict_equals(spec_type, &"geometry".into()) {
        if is_object_like(value) {
            let name = get_opt(value, "name");
            if name.is_truthy() {
                return Ok(Some(name));
            }
        }
        return Ok(Some(match value {
            Value::String(s) if !s.is_empty() => value.clone(),
            _ if volume => or(get_opt(spec, "default"), || "vol0".into()),
            _ => get_opt(spec, "default"),
        }));
    }
    Ok(None)
}

/// `/^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/`.
fn is_hex_color_literal(text: &str) -> bool {
    let Some(digits) = text.strip_prefix('#') else {
        return false;
    };
    matches!(digits.len(), 3 | 6 | 8) && digits.bytes().all(|b| b.is_ascii_hexdigit())
}

fn format_array(
    arr: &[Value],
    spec_type: &Value,
    options: &UnparseOptions<'_>,
) -> Result<Value, JsError> {
    let all_numbers = arr.iter().all(|v| matches!(v, Value::Number(_)));
    let is_color_control = spec_type.as_str() == Some("color");
    if all_numbers {
        if arr.len() == 2 {
            return Ok(format!("vec2({})", format_list(arr, options)?).into());
        }
        if arr.len() == 3 {
            if is_color_control {
                return hex_color(arr, 3, true);
            }
            return Ok(format!("vec3({})", format_list(arr, options)?).into());
        }
        if arr.len() == 4 {
            let finite = |value: &Value| value.as_f64().is_some_and(f64::is_finite);
            if arr.iter().all(finite)
                && arr
                    .iter()
                    .any(|value| !value.as_f64().is_some_and(|n| (0.0..=1.0).contains(&n)))
            {
                return Ok(format!("vec4({})", format_list(arr, options)?).into());
            }
            return hex_color(arr, 4, true);
        }
    }
    // Fallback for other arrays - this should not happen in valid DSL
    if is_color_control && arr.len() >= 3 {
        return hex_color(arr, 3, true);
    }
    let head = &arr[..arr.len().min(3)];
    Ok(format!("vec3({})", format_list(head, options)?).into())
}

/// `value?.kind === 'temp'`.
fn is_kind_temp(value: &Value) -> bool {
    strict_equals(&get_opt(value, "kind"), &"temp".into())
}

/// The plain-object branches of `formatValue` (AST nodes, surface references and
/// the array-like safety net).
fn format_object(
    value: &Value,
    spec: &Value,
    options: &UnparseOptions<'_>,
    ast: &Value,
) -> Result<Value, JsError> {
    let ast_type_is = |t: &str| ast.is_truthy() && is_type(ast, t);
    // Handle String AST node
    if is_type(value, "String") {
        let s = get(value, "value")?;
        // `formatStringLiteral(value.value)`: the parameter is `value`, so the
        // TypeError names `value.includes`.
        let s = str_method(&s, "value", "includes")?;
        return Ok(format_string_literal(s).into());
    }
    // Handle oscillator configuration
    if is_type(value, "Oscillator") {
        return format_oscillator(value);
    }
    // Handle oscillator AST from _ast property
    if ast_type_is("Oscillator") {
        return format_oscillator(value);
    }
    // Handle MIDI configuration
    if is_type(value, "Midi")
        && (matches!(get_opt(value, "channel"), Value::Number(_))
            || matches!(get_opt(value, "zone"), Value::Number(_)))
    {
        return format_midi(value);
    }
    // Handle MIDI AST from _ast property
    if ast_type_is("Midi") {
        return format_midi(value);
    }
    // Handle Audio configuration
    if is_type(value, "Audio") && matches!(get_opt(value, "band"), Value::Number(_)) {
        return format_audio(value);
    }
    // Handle Audio AST from _ast property
    if ast_type_is("Audio") {
        return format_audio(value);
    }
    // Handle special AST node types: raw Oscillator, Midi and Audio AST nodes
    if is_type(value, "Oscillator") {
        return format_raw_oscillator_node(value);
    }
    if is_type(value, "Midi") {
        return format_raw_midi_node(value, options);
    }
    if is_type(value, "Audio") {
        return format_raw_audio_node(value);
    }
    // A `let`-bound effect definition keeps the parser's raw `Func` node in its
    // kwargs, without the `_ast` wrapper `format_value` looks for, so the node
    // itself has to write as source here.
    if is_type(value, "Func") {
        return format_let_expr(value, options);
    }
    if is_type(value, "Read") {
        let surface = get_opt(value, "surface");
        let name = to_string(&or(get_opt(&surface, "name"), || surface.clone()))?;
        return Ok(if let Some(id) = element_id_value(&get_opt(value, "_id")) {
            format!("read(_id: {}, surface: {name})", format_string_literal(&id))
        } else {
            format!("read({name})")
        }
        .into());
    }
    if is_type(value, "Read3D") {
        let tex = get_opt(value, "tex3d");
        let tex = to_string(&or(get_opt(&tex, "name"), || tex.clone()))?;
        let geo = get_opt(value, "geo");
        let id = element_id_value(&get_opt(value, "_id"));
        let mut parts = Vec::new();
        if let Some(id) = &id {
            parts.push(format!("_id: {}", format_string_literal(id)));
        }
        parts.push(if id.is_some() {
            format!("tex3d: {tex}")
        } else {
            tex
        });
        if geo.is_truthy() {
            let geo = to_string(&or(get_opt(&geo, "name"), || geo.clone()))?;
            parts.push(if id.is_some() {
                format!("geo: {geo}")
            } else {
                geo
            });
        }
        return Ok(format!("read3d({})", parts.join(", ")).into());
    }
    for t in ["OutputRef", "SourceRef", "VolRef", "GeoRef"] {
        if is_type(value, t) {
            return Ok(get_opt(value, "name"));
        }
    }
    if is_type(value, "Member") {
        return Ok(array_join(&get_opt(value, "path"), ".", "value.path")?.into());
    }
    if is_type(value, "Number") {
        return format_value(&get_opt(value, "value"), spec, options, &Value::Undefined);
    }
    if is_type(value, "Boolean") {
        return Ok(if get_opt(value, "value").is_truthy() {
            "true"
        } else {
            "false"
        }
        .into());
    }
    // Surface reference - wrap in read() if spec indicates surface type
    let kind = get_opt(value, "kind");
    if ["output", "feedback", "source"]
        .iter()
        .any(|k| strict_equals(&kind, &Value::from(*k)))
    {
        if spec.is_truthy() && strict_equals(&get_opt(spec, "type"), &"surface".into()) {
            return Ok(format!("read({})", to_string(&get_opt(value, "name"))?).into());
        }
        return Ok(get_opt(value, "name"));
    }

    // SAFETY: Never let arrays become raw comma-separated strings.
    if let Some(formatted) = format_array_like(value, spec)? {
        return Ok(formatted);
    }

    Ok(to_string(value)?.into())
}

/// `formatValue`'s branch for a raw `Oscillator` AST node (sub-fields are AST
/// nodes). Kept out of line: debug frames hold every branch's temporaries.
#[inline(never)]
fn format_raw_oscillator_node(value: &Value) -> Result<Value, JsError> {
    let type_path = get_opt(value, "oscType");
    let mut type_name = Value::from("sine");
    if type_path.is_truthy()
        && is_type(&type_path, "Member")
        && get_opt(&type_path, "path").is_truthy()
    {
        type_name = last_path_segment(&get_opt(&type_path, "path"))?;
    } else if type_path.is_truthy() && is_type(&type_path, "Ident") {
        type_name = get_opt(&type_path, "name");
    }
    let mut parts = vec![format!("type: oscKind.{}", to_string(&type_name)?)];
    for (field, default) in [
        ("min", 0.0),
        ("max", 1.0),
        ("speed", 1.0),
        ("offset", 0.0),
        ("seed", 1.0),
    ] {
        let node = get_opt(value, field);
        if node.is_truthy()
            && is_type(&node, "Number")
            && !strict_equals(&get_opt(&node, "value"), &Value::Number(default))
        {
            parts.push(format!("{field}: {}", to_string(&get_opt(&node, "value"))?));
        }
    }
    Ok(format!("osc({})", parts.join(", ")).into())
}

/// `formatValue`'s branch for a raw `Midi` AST node.
#[inline(never)]
fn format_raw_midi_node(value: &Value, options: &UnparseOptions<'_>) -> Result<Value, JsError> {
    let mut parts = Vec::new();
    let channel = get_opt(value, "channel");
    if channel.is_truthy() && is_type(&channel, "Number") {
        parts.push(format!(
            "channel: {}",
            to_string(&get_opt(&channel, "value"))?
        ));
    }
    let mode_path = get_opt(value, "mode");
    let mut mode_name = Value::from("velocity");
    if mode_path.is_truthy()
        && is_type(&mode_path, "Member")
        && get_opt(&mode_path, "path").is_truthy()
    {
        mode_name = last_path_segment(&get_opt(&mode_path, "path"))?;
    } else if mode_path.is_truthy() && is_type(&mode_path, "Ident") {
        mode_name = get_opt(&mode_path, "name");
    }
    if !strict_equals(&mode_name, &"velocity".into()) {
        parts.push(format!("mode: midiMode.{}", to_string(&mode_name)?));
    }
    for field in ["cc", "nrpn", "zone", "members"] {
        let node = get_opt(value, field);
        if !node.is_undefined() {
            parts.push(format!(
                "{field}: {}",
                to_string(&format_let_expr(&node, options)?)?
            ));
        }
    }
    for (field, default) in [("min", 0.0), ("max", 1.0), ("sensitivity", 1.0)] {
        let node = get_opt(value, field);
        if node.is_truthy()
            && is_type(&node, "Number")
            && !strict_equals(&get_opt(&node, "value"), &Value::Number(default))
        {
            parts.push(format!("{field}: {}", to_string(&get_opt(&node, "value"))?));
        }
    }
    Ok(format!("midi({})", parts.join(", ")).into())
}

/// `formatValue`'s branch for a raw `Audio` AST node.
#[inline(never)]
fn format_raw_audio_node(value: &Value) -> Result<Value, JsError> {
    let band_path = get_opt(value, "band");
    let mut band_str = String::from("audioBand.low");
    if band_path.is_truthy()
        && is_type(&band_path, "Member")
        && get_opt(&band_path, "path").is_truthy()
    {
        band_str = format!(
            "audioBand.{}",
            to_string(&last_path_segment(&get_opt(&band_path, "path"))?)?
        );
    } else if band_path.is_truthy() && is_type(&band_path, "Ident") {
        band_str = to_string(&get_opt(&band_path, "name"))?;
    } else if band_path.is_truthy() && is_type(&band_path, "Number") {
        band_str = to_string(&get_opt(&band_path, "value"))?;
    }
    let mut parts = vec![format!("band: {band_str}")];
    for (field, default) in [("min", 0.0), ("max", 1.0)] {
        let node = get_opt(value, field);
        if node.is_truthy()
            && is_type(&node, "Number")
            && !strict_equals(&get_opt(&node, "value"), &Value::Number(default))
        {
            parts.push(format!("{field}: {}", to_string(&get_opt(&node, "value"))?));
        }
    }
    let channel = get_opt(value, "channel");
    if is_type(&channel, "Number") {
        parts.push(format!(
            "channel: {}",
            to_string(&get_opt(&channel, "value"))?
        ));
    }
    for field in ["name", "id"] {
        let node = get_opt(value, field);
        if is_type(&node, "String") {
            parts.push(format!(
                "{field}: {}",
                stringify_decoded(&get_opt(&node, "value"))?
            ));
        }
    }
    Ok(format!("audio({})", parts.join(", ")).into())
}

/// `formatValue`'s safety net for array-like objects (a numeric `length`):
/// `Array.from(value)` formatted as `vec2`/`vec3`/hex when it holds 2-4 numbers.
#[inline(never)]
fn format_array_like(value: &Value, spec: &Value) -> Result<Option<Value>, JsError> {
    let Value::Number(len) = get_opt(value, "length") else {
        return Ok(None);
    };
    // Array.from(arrayLike): ToLength(length) elements.
    let n = if len.is_nan() || len <= 0.0 {
        0.0
    } else {
        len.trunc().min(9_007_199_254_740_991.0)
    };
    if n > 4_294_967_295.0 {
        return Err(JsError::Error {
            name: "RangeError".into(),
            message: "Invalid array length".into(),
        });
    }
    if !(2.0..=4.0).contains(&n) {
        return Ok(None);
    }
    let arr: Vec<Value> = (0..n as usize)
        .map(|i| member(value, &i.to_string()))
        .collect();
    if !arr.iter().all(|v| matches!(v, Value::Number(_))) {
        return Ok(None);
    }
    let is_color_control = strict_equals(&get_opt(spec, "type"), &"color".into());
    Ok(Some(match arr.len() {
        2 => format!("vec2({})", join(&arr, ", ")?).into(),
        3 if is_color_control => hex_color(&arr, 3, true)?,
        3 => format!("vec3({})", join(&arr, ", ")?).into(),
        // 4 elements - hex color
        _ => hex_color(&arr, 4, true)?,
    }))
}

fn element_id_value(value: &Value) -> Option<String> {
    if let Value::String(id) = value {
        return Some(id.clone());
    }
    if is_type(value, "String")
        && let Value::String(id) = get_opt(value, "value")
    {
        return Some(id);
    }
    None
}

fn builtin_id_part(step: &Value, overrides: &Value) -> Option<String> {
    let id = if matches!(overrides, Value::Object(o) if o.contains_key("_id")) {
        get_opt(overrides, "_id")
    } else {
        get_opt(&get_opt(step, "args"), "_id")
    };
    if let Value::String(id) = id {
        Some(format!("_id: {}", format_string_literal(&id)))
    } else {
        None
    }
}

fn format_color_literal(value: &Value) -> Result<Value, JsError> {
    let components = iterate_anon(value)?;
    let alpha = components.get(3).cloned().unwrap_or(Value::Number(1.0));
    hex_color(
        &components,
        if to_number(&alpha)? >= 1.0 { 3 } else { 4 },
        true,
    )
}

fn call_has_let_expression(call: &Value) -> Result<bool, JsError> {
    if !is_type(call, "Call") {
        return Ok(false);
    }
    let is_expression = |value: &Value| {
        matches!(
            value.get("type").as_str(),
            Some("Call" | "Chain" | "Ident" | "Random" | "Binary" | "Unary" | "ArrayLiteral")
        )
    };
    let args = get_opt(call, "args");
    let positional = match args {
        Value::Undefined | Value::Null => false,
        Value::Array(args) => args.iter().any(is_expression),
        _ => return Err(JsError::type_error("call.args?.some is not a function")),
    };
    Ok(positional
        || entries(&get_opt(call, "kwargs"))
            .iter()
            .any(|(_, value)| is_expression(value)))
}

fn format_let_binding(expr: &Value, options: &UnparseOptions<'_>) -> Result<Value, JsError> {
    let calls = if is_type(expr, "Chain") {
        get_opt(expr, "chain")
    } else {
        Value::Array(vec![expr.clone()])
    };
    let calls = match &calls {
        Value::Array(calls) => calls,
        Value::Undefined | Value::Null => return Err(cannot_read(&calls, "some")),
        _ => return Err(JsError::type_error("calls.some is not a function")),
    };
    let mut has_expression = false;
    for call in calls {
        has_expression = call_has_let_expression(call)?;
        if has_expression {
            break;
        }
    }
    let mut options = options.clone();
    if has_expression {
        options.let_arguments = true;
    }
    format_let_expr(expr, &options)
}

/// `true` when a `none` surface argument is a blank surface the expander must
/// still see: `step.from` is non-nullish and the step is an inline starter or a
/// particles reader-writer, and the key was authored (in `authoredInputs`, in
/// a non-`undefined` `step.rawKwargs[key]`, or by an original
/// `step.args[key]` whose `name ?? original` is not `'none'`).
fn blank_surface_is_explicit(call: &Value, key: &str) -> bool {
    let step = get_opt(call, "step");
    if step.is_nullish() || get_opt(&step, "from").is_nullish() {
        return false;
    }
    let is_inline_starter = get_opt(&step, "inlineStarter").is_truthy();
    let is_particles_rw = get_opt(&get_opt(call, "effectDef"), "cooperatingGroups")
        .as_array()
        .map(|groups| {
            groups.iter().any(|entry| {
                get_opt(entry, "group").as_str() == Some("particles")
                    && get_opt(entry, "role").as_str() == Some("reader-writer")
            })
        })
        .unwrap_or(false);
    if !is_inline_starter && !is_particles_rw {
        return false;
    }
    let authored = get_opt(&step, "authoredInputs")
        .as_array()
        .map(|items| items.iter().any(|item| item.as_str() == Some(key)))
        .unwrap_or(false)
        || get_opt(&step, "rawKwargs")
            .as_object()
            .is_some_and(|o| o.get(key).is_some_and(|v| !v.is_undefined()));
    if authored {
        return true;
    }
    // `original.name ?? original` strictly equals 'none' is an omitted default,
    // not an authored blank: presence of `name`/`value` alone proves nothing.
    let original = get_opt(&get_opt(&step, "args"), key);
    let original_name = get_opt(&original, "name");
    let source = if original_name.is_nullish() {
        original
    } else {
        original_name
    };
    !strict_equals(&source, &"none".into())
}

/// `unparseCall(call, options)`: one `{name, kwargs, args}` call as DSL.
///
/// Keyword arguments equal (after formatting) to their spec's default are
/// omitted; calls with more than two arguments are written one argument per
/// line unless `options.multilineKwargs === false`.
pub fn unparse_call(call: &Value, options: &UnparseOptions<'_>) -> Result<String, JsError> {
    let name = get(call, "name")?;
    let mut parts: Vec<Value> = Vec::new();
    let specs: Value = if options.specs.is_truthy() {
        (*options.specs).clone()
    } else {
        Value::Object(Object::new())
    };
    let multiline_kwargs = !strict_equals(&options.multiline_kwargs, &false.into());
    let base_indent = if is_finite_number(&options.indent) {
        options.indent.as_f64().unwrap_or(0.0)
    } else {
        0.0
    };
    let parent_indent = repeat(" ", f64::max(0.0, base_indent))?;
    let child_indent = repeat(" ", f64::max(0.0, base_indent + 2.0))?;

    // Handle kwargs (named arguments)
    let kwargs = get(call, "kwargs")?;
    let element_id = element_id_value(&get_opt(&kwargs, "_id"));
    if let Some(id) = &element_id {
        parts.push(format!("_id: {}", format_string_literal(id)).into());
    }
    let format_argument = |value: &Value, spec: &Value, source_form: &Value| {
        if options.let_arguments && get_opt(value, "type").is_truthy() {
            if is_type(value, "Color") {
                return format_color_literal(&get_opt(value, "value"));
            }
            return format_let_expr(value, options);
        }
        format_value(value, spec, options, source_form)
    };
    let kwarg_count = if kwargs.is_truthy() {
        keys(&kwargs).len()
    } else {
        0
    };
    if kwarg_count > 0 {
        for (key, value) in entries(&kwargs) {
            if key == "_id" && (element_id.is_some() || value.is_nullish()) {
                continue;
            }
            // Skip _skip: false
            if key == "_skip" && strict_equals(&value, &false.into()) {
                continue;
            }
            // Skip inherited seeds that were drawn rather than authored.
            if get_opt(&get(call, "inheritedSeeds")?, &key).is_truthy() {
                continue;
            }
            // Get spec from options if available
            let spec = or(member(&specs, &key), || Value::Null);
            // Without an effect definition, fall back to the op schema the
            // validator used to fill defaults (default suppression only).
            let default_spec = if spec.is_truthy() {
                spec.clone()
            } else {
                or(get_opt(&options.schema_specs, &key), || Value::Null)
            };
            // Round-trip the source form for this key (argSources sidecar).
            let source_form = get_opt(&get(call, "argSources")?, &key);

            // Check against default value
            let keep_explicit = get_opt(&get(call, "authoredSeeds")?, &key).is_truthy()
                || get_opt(&get(call, "inheritedSeeds")?, &key).is_truthy();
            if default_spec.is_truthy() && !keep_explicit {
                let default = member(&default_spec, "default");
                if !default.is_undefined() {
                    let formatted_value = format_argument(&value, &spec, &source_form)?;
                    let formatted_default =
                        format_value(&default, &spec, options, &Value::Undefined)?;
                    // A blank surface the expander must see: an inline starter
                    // input or a particles reader-writer either forwards the
                    // upstream image or keeps the authored blank, so an equal
                    // default must not drop the argument.
                    let keeps_blank_surface = strict_equals(&formatted_value, &"none".into())
                        && strict_equals(&get_opt(&spec, "type"), &"surface".into())
                        && blank_surface_is_explicit(call, &key);
                    if strict_equals(&formatted_value, &formatted_default) && !keeps_blank_surface {
                        continue;
                    }
                }
            }
            let formatted = format_argument(&value, &spec, &source_form)?;
            parts.push(format!("{key}: {}", to_string(&formatted)?).into());
        }
    }

    // Handle positional args
    let args = get(call, "args")?;
    if args.is_truthy() && has_length(&args)? {
        for arg in iterate(&args, "call.args")? {
            parts.push(format_argument(&arg, &Value::Null, &Value::Undefined)?);
        }
    }

    // Use multiline formatting only if more than 2 kwargs; 1-2 params stay inline
    let has_kwargs = kwarg_count > 0 && !parts.is_empty();
    let name = to_string(&name)?;
    if multiline_kwargs && has_kwargs && parts.len() > 2 {
        let mut lines = Vec::with_capacity(parts.len());
        for p in &parts {
            lines.push(format!("{child_indent}{}", to_string(p)?));
        }
        return Ok(format!("{name}(\n{}\n{parent_indent})", lines.join(",\n")));
    }
    Ok(format!("{name}({})", join(&parts, ", ")?))
}

/// `unparseChain(chain, options)`: calls joined as a method chain.
pub fn unparse_chain(chain: &Value, options: &UnparseOptions<'_>) -> Result<String, JsError> {
    let items = match chain {
        Value::Array(items) => items,
        Value::Undefined | Value::Null => return Err(cannot_read(chain, "map")),
        _ => return Err(not_a_function("chain.map")),
    };
    let mut parts = Vec::with_capacity(items.len());
    for (idx, call) in items.iter().enumerate() {
        let mut call_options = options.clone();
        call_options.indent = Rc::new(Value::Number(if idx == 0 { 0.0 } else { 2.0 }));
        parts.push(wrap_from(call, unparse_call(call, &call_options)?)?);
    }
    // Join with line break after closing paren, 2-space indent on next line
    Ok(parts.join("\n  ."))
}

fn wrap_from(call: &Value, rendered: String) -> Result<String, JsError> {
    let namespace = get_opt(call, "namespace");
    if !get_opt(&namespace, "fromOverride").is_truthy() {
        return Ok(rendered);
    }
    let name = or(get_opt(&namespace, "resolved"), || {
        get_opt(&namespace, "name")
    });
    if name.is_truthy() {
        Ok(format!("from({}, {rendered})", to_string(&name)?))
    } else {
        Ok(rendered)
    }
}

/// `formatLetExpr(expr, options)`: a `let` right-hand side (an AST expression
/// node) back to DSL source.
pub fn format_let_expr(expr: &Value, options: &UnparseOptions<'_>) -> Result<Value, JsError> {
    let _depth = DepthGuard::enter()?;
    if !expr.is_truthy() {
        return Ok("null".into());
    }
    let var_ref = get_opt(expr, "_varRef");
    if var_ref.is_truthy() {
        return Ok(var_ref);
    }
    let expr_type = get_opt(expr, "type");
    let Value::String(expr_type) = expr_type else {
        return format_value(expr, &Value::Null, options, &Value::Undefined);
    };
    match expr_type.as_str() {
        "Number" => {
            let value = get_opt(expr, "value");
            Ok(match &value {
                Value::Number(n) => format_lossless_number(*n),
                other => to_string(other)?,
            }
            .into())
        }
        "String" => {
            let value = get_opt(expr, "value");
            // `formatStringLiteral(expr.value)`: the parameter is `value`, so
            // the TypeError names `value.includes`.
            let s = str_method(&value, "value", "includes")?;
            Ok(format_string_literal(s).into())
        }
        "Boolean" => Ok(if get_opt(expr, "value").is_truthy() {
            "true"
        } else {
            "false"
        }
        .into()),
        "Ident" => Ok(get_opt(expr, "name")),
        "Member" => Ok(array_join(&get_opt(expr, "path"), ".", "expr.path")?.into()),
        "ArrayLiteral" => {
            let items = or(get_opt(expr, "elements"), || Value::Array(Vec::new()));
            let mut parts = Vec::new();
            for item in iterate(&items, "expr.elements")? {
                parts.push(to_string(&format_let_expr(&item, options)?)?);
            }
            Ok(format!("[{}]", parts.join(", ")).into())
        }
        "Random" => {
            let args = or(get_opt(expr, "args"), || Value::Array(Vec::new()));
            let mut parts = Vec::new();
            for arg in iterate(&args, "expr.args")? {
                parts.push(to_string(&format_let_expr(&arg, options)?)?);
            }
            for (key, value) in entries(&get_opt(expr, "kwargs")) {
                parts.push(format!(
                    "{key}: {}",
                    to_string(&format_let_expr(&value, options)?)?
                ));
            }
            Ok(format!("{}({})", to_string(&get_opt(expr, "fn"))?, parts.join(", ")).into())
        }
        "Binary" => {
            let precedence = |op: &Value| match op.as_str() {
                Some("+" | "-") => Some(1),
                Some("*" | "/") => Some(2),
                _ => None,
            };
            let operator = get_opt(expr, "op");
            let side = |key, right| -> Result<String, JsError> {
                let operand = get_opt(expr, key);
                let text = to_string(&format_let_expr(&operand, options)?)?;
                if is_type(&operand, "Binary")
                    && !get_opt(&operand, "_varRef").is_truthy()
                    && let (Some(inner), Some(outer)) =
                        (precedence(&get_opt(&operand, "op")), precedence(&operator))
                    && (inner < outer || right && inner == outer)
                {
                    return Ok(format!("({text})"));
                }
                Ok(text)
            };
            Ok(format!(
                "{} {} {}",
                side("left", false)?,
                to_string(&operator)?,
                side("right", true)?
            )
            .into())
        }
        "Unary" => {
            let argument = get_opt(expr, "arg");
            let text = to_string(&format_let_expr(&argument, options)?)?;
            if is_type(&argument, "Binary") && !get_opt(&argument, "_varRef").is_truthy() {
                Ok(format!("-({text})").into())
            } else {
                Ok(format!("-{text}").into())
            }
        }
        "Oscillator" => format_let_oscillator(expr, options),
        "Midi" => format_let_midi(expr, options),
        "Audio" => format_let_audio(expr, options),
        "Call" => {
            let mut call_options = options.clone();
            call_options.let_arguments |= call_has_let_expression(expr)?;
            Ok(wrap_from(expr, unparse_call(expr, &call_options)?)?.into())
        }
        "Color" => {
            let value = get_opt(expr, "value");
            if matches!(value, Value::Array(_)) {
                format_color_literal(&value)
            } else {
                format_value(expr, &Value::Null, options, &Value::Undefined)
            }
        }
        "Chain" => Ok(unparse_chain(&get_opt(expr, "chain"), options)?.into()),
        // The parser keeps the arrow-function body as source text.
        "Func" => Ok(format!("() => {}", to_string(&get_opt(expr, "src"))?).into()),
        _ => format_value(expr, &Value::Null, options, &Value::Undefined),
    }
}

/// Compare compiled arguments as the reference's `argValueKey` does, keeping
/// non-finite numbers and signed zero distinct from ordinary numbers.
fn same_arg_value(original: &Value, current: &Value) -> bool {
    fn is_omitted(value: &Value) -> bool {
        matches!(value, Value::Undefined | Value::Function(_))
    }
    match (original, current) {
        (Value::Number(a), Value::Number(b)) => {
            (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| {
                    let a = if is_omitted(a) { &Value::Null } else { a };
                    let b = if is_omitted(b) { &Value::Null } else { b };
                    same_arg_value(a, b)
                })
        }
        (Value::Object(a), Value::Object(b)) => {
            let own_values = |object: &Object| {
                object
                    .iter()
                    .filter(|(_, value)| !is_omitted(value))
                    .count()
            };
            own_values(a) == own_values(b)
                && a.iter()
                    .filter(|(_, value)| !is_omitted(value))
                    .all(|(key, value)| {
                        b.get(key).is_some_and(|other| same_arg_value(value, other))
                    })
        }
        _ => original == current || original.is_nullish() && current.is_nullish(),
    }
}

/// `parts.push(\`${name}: ${formatLetExpr(node, options)}\`)` unless `node` is
/// absent or a `Number` node equal to `default` (`pushIfNonDefault`).
fn push_if_non_default(
    parts: &mut Vec<String>,
    name: &str,
    node: &Value,
    default: Option<f64>,
    options: &UnparseOptions<'_>,
) -> Result<(), JsError> {
    if !node.is_truthy() {
        return Ok(());
    }
    let v = num_val(node);
    if let Some(default) = default
        && strict_equals(&v, &Value::Number(default))
    {
        return Ok(());
    }
    parts.push(format!(
        "{name}: {}",
        to_string(&format_let_expr(node, options)?)?
    ));
    Ok(())
}

/// `formatLetExpr` for a raw `Oscillator` AST node (sub-fields are AST nodes).
fn format_let_oscillator(expr: &Value, options: &UnparseOptions<'_>) -> Result<Value, JsError> {
    let osc_type = get_opt(expr, "oscType");
    let mut type_str = Value::from("oscKind.sine");
    let type_value = get_opt(&osc_type, "value");
    if is_type(&osc_type, "Member") && get(&osc_type, "path")?.is_truthy() {
        // Rewrite the namespace to oscKind only where oscKind has the
        // same name (oscType.linear has no oscKind.linear); otherwise
        // keep the path as written so it resolves to the same kind.
        let segment = last_path_segment(&get_opt(&osc_type, "path"))?;
        let segment = to_string(&segment)?;
        type_str = if OSC_KIND_ENUM_MEMBERS.contains(&segment.as_str()) {
            format!("oscKind.{segment}").into()
        } else {
            array_join(&get_opt(&osc_type, "path"), ".", "expr.oscType.path")?.into()
        };
    } else if is_type(&osc_type, "Ident") {
        type_str = get(&osc_type, "name")?; // variable reference, no prefix
    } else if is_type(&osc_type, "Number")
        && type_value.is_integer()
        && type_value
            .as_f64()
            .is_some_and(|v| v >= 0.0 && v < OSC_KIND_NAMES.len() as f64)
    {
        let index = type_value.as_f64().unwrap_or(0.0) as usize;
        type_str = format!("oscKind.{}", OSC_KIND_NAMES[index]).into();
    } else if osc_type.is_truthy() {
        type_str = format_let_expr(&osc_type, options)?;
    }
    let mut parts = vec![format!("type: {}", to_string(&type_str)?)];
    push_if_non_default(&mut parts, "min", &get_opt(expr, "min"), Some(0.0), options)?;
    push_if_non_default(&mut parts, "max", &get_opt(expr, "max"), Some(1.0), options)?;
    push_if_non_default(
        &mut parts,
        "speed",
        &get_opt(expr, "speed"),
        Some(1.0),
        options,
    )?;
    push_if_non_default(
        &mut parts,
        "offset",
        &get_opt(expr, "offset"),
        Some(0.0),
        options,
    )?;
    push_if_non_default(
        &mut parts,
        "seed",
        &get_opt(expr, "seed"),
        Some(1.0),
        options,
    )?;
    Ok(format!("osc({})", parts.join(", ")).into())
}

/// `formatLetExpr` for a raw `Midi` AST node.
fn format_let_midi(expr: &Value, options: &UnparseOptions<'_>) -> Result<Value, JsError> {
    let mut parts = Vec::new();
    let channel = get_opt(expr, "channel");
    if channel.is_truthy() {
        parts.push(format!(
            "channel: {}",
            to_string(&format_let_expr(&channel, options)?)?
        ));
    }
    let mode = get_opt(expr, "mode");
    let mut mode_str = Value::Null;
    if is_type(&mode, "Member") && get(&mode, "path")?.is_truthy() {
        let name = last_path_segment(&get_opt(&mode, "path"))?;
        if !strict_equals(&name, &"velocity".into()) {
            mode_str = format!("midiMode.{}", to_string(&name)?).into();
        }
    } else if is_type(&mode, "Ident") {
        mode_str = get(&mode, "name")?; // variable reference, no prefix
    } else if is_type(&mode, "Number")
        && !strict_equals(&get_opt(&mode, "value"), &Value::Number(4.0))
    {
        mode_str = to_string(&get_opt(&mode, "value"))?.into();
    } else if let Value::Number(n) = mode {
        // A descriptor carries the mode as a plain number; write it back.
        mode_str = format_lossless_number(n).into();
    }
    if mode_str.is_truthy() {
        parts.push(format!("mode: {}", to_string(&mode_str)?));
    }
    push_if_non_default(&mut parts, "min", &get_opt(expr, "min"), Some(0.0), options)?;
    push_if_non_default(&mut parts, "max", &get_opt(expr, "max"), Some(1.0), options)?;
    push_if_non_default(
        &mut parts,
        "sensitivity",
        &get_opt(expr, "sensitivity"),
        Some(1.0),
        options,
    )?;
    for field in ["cc", "nrpn", "zone", "members"] {
        push_if_non_default(&mut parts, field, &get_opt(expr, field), None, options)?;
    }
    // MIDI identity accepts either DSL quote style. Normalize the decoded value
    // through JSON escaping so every result reparses.
    for field in ["name", "id"] {
        let node = get_opt(expr, field);
        if is_type(&node, "String") {
            parts.push(format!(
                "{field}: {}",
                stringify_decoded(&get_opt(&node, "value"))?
            ));
        }
    }
    Ok(format!("midi({})", parts.join(", ")).into())
}

/// `formatLetExpr` for a raw `Audio` AST node.
fn format_let_audio(expr: &Value, options: &UnparseOptions<'_>) -> Result<Value, JsError> {
    let format_audio_field = |node: &Value| -> Result<Value, JsError> {
        if is_type(node, "String") {
            Ok(stringify_decoded(&get_opt(node, "value"))?.into())
        } else {
            format_let_expr(node, options)
        }
    };
    let band = get_opt(expr, "band");
    let band_str = if band.is_truthy() {
        format_audio_field(&band)?
    } else {
        "audioBand.low".into()
    };
    let mut parts = vec![format!("band: {}", to_string(&band_str)?)];
    for (field, default) in [("min", Some(0.0)), ("max", Some(1.0)), ("channel", None)] {
        let node = get_opt(expr, field);
        if !node.is_truthy() {
            continue;
        }
        let numeric = num_val(&node);
        if let Some(default) = default
            && strict_equals(&numeric, &Value::Number(default))
        {
            continue;
        }
        parts.push(format!(
            "{field}: {}",
            to_string(&format_audio_field(&node)?)?
        ));
    }
    for field in ["name", "id"] {
        let node = get_opt(expr, field);
        if is_type(&node, "String") {
            parts.push(format!(
                "{field}: {}",
                to_string(&format_audio_field(&node)?)?
            ));
        }
    }
    Ok(format!("audio({})", parts.join(", ")).into())
}

/// A `stepsByTemp` entry: the step and its override object.
#[derive(Clone)]
struct StepEntry {
    step: Value,
    override_: Value,
}

/// `new Map()` keyed by JavaScript values (SameValueZero), in insertion order.
type TempMap = Vec<(Value, StepEntry)>;

fn map_get<'m, T>(map: &'m [(Value, T)], key: &Value) -> Option<&'m T> {
    map.iter()
        .find(|(k, _)| same_value_zero(k, key))
        .map(|(_, v)| v)
}

/// `map.set(key, value)`: an existing key keeps its position.
fn map_set<T>(map: &mut Vec<(Value, T)>, key: Value, value: T) {
    match map.iter_mut().find(|(k, _)| same_value_zero(k, &key)) {
        Some(slot) => slot.1 = value,
        None => map.push((key, value)),
    }
}

fn set_has(set: &[Value], key: &Value) -> bool {
    set.iter().any(|k| same_value_zero(k, key))
}

/// `collectDependencies(index, collected)`: the temp producer `index` and every
/// producer it reads (its `from` predecessor and temp-valued arguments).
///
/// The reference recurses; only the reachable set is observable (`collected` is
/// read for membership), and no step of the walk can throw, so the port walks
/// iteratively and needs no stack proportional to the producer chain's length.
fn collect_dependencies(steps_by_temp: &TempMap, index: &Value, collected: &mut Vec<Value>) {
    let mut pending = vec![index.clone()];
    while let Some(index) = pending.pop() {
        if set_has(collected, &index) {
            continue;
        }
        let Some(entry) = map_get(steps_by_temp, &index) else {
            continue;
        };
        collected.push(index);
        // Visit order mirrors the recursion: `from` first, then argument temps.
        let mut next = Vec::new();
        let from = member(&entry.step, "from");
        if !from.is_nullish() {
            next.push(from);
        }
        let mut merged = Object::new();
        spread_into(&mut merged, &member(&entry.step, "args"));
        spread_into(&mut merged, &entry.override_);
        for value in merged.values() {
            if is_kind_temp(value) {
                next.push(get_opt(value, "index"));
            }
        }
        pending.extend(next.into_iter().rev());
    }
}

/// One element of a chain being rebuilt (`{ code, leadingComments?, isSubchainBegin?,
/// isSubchainEnd? }`).
struct ChainElement {
    code: String,
    leading_comments: Option<Value>,
    is_subchain_begin: bool,
    is_subchain_end: bool,
}

/// `joinChainWithComments(chain)`: chain elements joined with their comments,
/// two-space continuation indent (four inside subchain blocks).
fn join_chain_with_comments(chain: &[ChainElement]) -> Result<String, JsError> {
    let mut parts: Vec<String> = Vec::new();
    let mut in_subchain = false;
    for (i, elem) in chain.iter().enumerate() {
        let is_first = i == 0;
        let base_indent = if in_subchain { "    " } else { "  " };

        // Emit leading comments for this element
        if let Some(comments) = &elem.leading_comments
            && comments.is_truthy()
            && has_length(comments)?
        {
            for comment in iterate(comments, "elem.leadingComments")? {
                if is_first {
                    // Comments before first element go on their own line
                    parts.push(join_elem(&comment)?);
                } else {
                    // Comments before chained elements get indented
                    parts.push(format!("{base_indent}{}", to_string(&comment)?));
                }
            }
        }

        if elem.is_subchain_begin {
            if is_first {
                parts.push(elem.code.clone());
            } else {
                parts.push(format!("  .{}", elem.code));
            }
            in_subchain = true;
            continue;
        }
        if elem.is_subchain_end {
            parts.push(format!("  {}", elem.code));
            in_subchain = false;
            continue;
        }
        if is_first {
            parts.push(elem.code.clone());
        } else if in_subchain {
            // Inside subchain: 4-space indent with dot
            parts.push(format!("    .{}", elem.code));
        } else {
            parts.push(format!("  .{}", elem.code));
        }
    }
    Ok(parts.join("\n"))
}

/// `step.leadingComments` when present and non-empty.
fn leading_comments_of(step: &Value) -> Result<Option<Value>, JsError> {
    let comments = get(step, "leadingComments")?;
    if comments.is_truthy() && has_length(&comments)? {
        Ok(Some(comments))
    } else {
        Ok(None)
    }
}

/// `x?.name || x` (surface references written as names).
fn name_or_self(x: &Value) -> Value {
    or(get_opt(x, "name"), || x.clone())
}

/// `overrides[index]` (throws for a `null` overrides object, as the reference does).
fn override_at(overrides: &Value, index: f64) -> Result<Value, JsError> {
    get_v(overrides, &Value::Number(index))
}

/// `unparseControlFlow(plan, searchNamespaces, options)`: unparse a compiled
/// control-flow plan (Branch, Break, Continue or Return), or a `let`
/// (VarAssign) inside a block body.
///
/// Conditions and return values come from the parser statement that the
/// validator keeps as `plan.source`. Block bodies are unparsed as programs;
/// their lines are not indented, so string literals in them keep their
/// content. Returns `null` for an unknown plan type.
fn unparse_control_flow(
    plan: &Value,
    search_namespaces: &Value,
    options: &UnparseOptions<'_>,
    registry: &Registry,
) -> Result<Value, JsError> {
    let source = get_opt(plan, "source");
    let source_truthy = source.is_truthy();
    // `body` is the parser block; the comments before its '}' ride on the
    // parser statement's hidden per-branch members.
    let block = |plans: &Value, trailing: &Value| -> Result<String, JsError> {
        let mut compiled = Object::new();
        compiled.insert("searchNamespaces", search_namespaces.clone());
        compiled.insert("plans", plans.clone());
        if trailing.is_truthy() {
            compiled.insert("trailingComments", trailing.clone());
        }
        let mut block_options = options.clone();
        block_options.omit_search_directive = Rc::new(Value::Bool(true));
        let text = unparse(
            &Value::Object(compiled),
            &Value::Undefined,
            &block_options,
            registry,
        )?;
        if !text.is_empty() {
            Ok(format!("{text}\n"))
        } else {
            Ok(String::new())
        }
    };
    let plan_type = to_string(&get(plan, "type")?)?;
    let text: Option<String> = if plan_type == "Branch" {
        let condition = |node: &Value| -> Result<String, JsError> {
            if node.is_truthy() {
                to_string(&format_let_expr(node, options)?)
            } else {
                to_string(&format_value(
                    &get(plan, "cond")?,
                    &Value::Null,
                    options,
                    &Value::Undefined,
                )?)
            }
        };
        let mut text = format!(
            "if ({}) {{\n{}}}",
            condition(&get_opt(&source, "condition"))?,
            block(
                &or(get_opt(plan, "then"), || Value::Array(Vec::new())),
                &get_opt(&source, "thenTrailingComments"),
            )?
        );
        let elif = or(get_opt(plan, "elif"), || Value::Array(Vec::new()));
        let elif_items = iterate(&elif, "plan.elif")?;
        let elif_sources = if source_truthy {
            let raw = get_opt(&source, "elif");
            if raw.is_truthy() {
                iterate(&raw, "source.elif")?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        for (index, elif_plan) in elif_items.iter().enumerate() {
            let elif_source = elif_sources.get(index);
            let condition_text = match elif_source {
                Some(elif_source) => condition(&get_opt(elif_source, "condition"))?,
                None => to_string(&format_value(
                    &get(elif_plan, "cond")?,
                    &Value::Null,
                    options,
                    &Value::Undefined,
                )?)?,
            };
            let then_trailing = match elif_source {
                Some(elif_source) => {
                    let stash = get_opt(elif_source, "blockTrailingComments");
                    get_opt(&stash, "then")
                }
                None => Value::Undefined,
            };
            text.push_str(&format!(
                " elif ({}) {{\n{}}}",
                condition_text,
                block(
                    &or(get_opt(elif_plan, "then"), || Value::Array(Vec::new())),
                    &then_trailing,
                )?
            ));
        }
        let has_else = if source_truthy {
            get_opt(&source, "else").is_truthy()
        } else {
            let else_plan = get_opt(plan, "else");
            else_plan.is_truthy() && greater_than_zero(&member(&else_plan, "length"))?
        };
        if has_else {
            text.push_str(&format!(
                " else {{\n{}}}",
                block(
                    &or(get_opt(plan, "else"), || Value::Array(Vec::new())),
                    &get_opt(&source, "elseTrailingComments"),
                )?
            ));
        }
        Some(text)
    } else if plan_type == "Break" {
        Some("break".to_owned())
    } else if plan_type == "Continue" {
        Some("continue".to_owned())
    } else if plan_type == "Return" {
        let value = if source_truthy {
            get_opt(&source, "value")
        } else {
            get_opt(plan, "value")
        };
        Some(if value.is_truthy() {
            format!("return {}", to_string(&format_let_expr(&value, options)?)?)
        } else {
            "return".to_owned()
        })
    } else if plan_type == "VarAssign" {
        // A `let` inside a block body
        Some(format!(
            "let {} = {}",
            to_string(&get(plan, "name")?)?,
            to_string(&format_let_binding(&get(plan, "expr")?, options)?)?
        ))
    } else {
        None
    };
    let Some(text) = text else {
        return Ok(Value::Null);
    };
    // A block-level VarAssign is the parser node itself
    let comments_from = if source_truthy { &source } else { plan };
    let mut parts: Vec<String> = Vec::new();
    if let Some(comments) = leading_comments_of(comments_from)? {
        for c in iterate(&comments, "leadingComments")? {
            parts.push(join_elem(&c)?);
        }
    }
    parts.push(text);
    Ok(Value::from(parts.join("\n")))
}

/// The `emitVars(at)` helper of `unparse`: the let declarations that come
/// before plan `at`.
fn emit_vars_group(
    lines: &mut Vec<String>,
    group: Option<&Vec<Value>>,
    at: f64,
    plans_len: f64,
    options: &mut UnparseOptions<'_>,
) -> Result<(), JsError> {
    let Some(group) = group else {
        return Ok(());
    };
    if group.is_empty() {
        return Ok(());
    }
    if !lines.is_empty() && lines.last().map(String::as_str) != Some("") {
        lines.push(String::new());
    }
    for v in group {
        if let Some(comments) = leading_comments_of(v)? {
            for c in iterate(&comments, "v.leadingComments")? {
                lines.push(join_elem(&c)?);
            }
        }
        let expr_str = format_let_binding(&get(&v, "expr")?, options)?;
        let name = get(v, "name")?;
        lines.push(format!(
            "let {} = {}",
            to_string(&name)?,
            to_string(&expr_str)?
        ));
        if let Value::String(name) = name {
            Rc::make_mut(&mut options.visible_lets).insert(name);
        }
    }
    // Blank line separator after a let block that comes before a plan
    if at < plans_len || plans_len == 0.0 {
        lines.push(String::new());
    }
    Ok(())
}

/// `programDraws(compiled)`: true when the validator saw a draw or the
/// compiled program carries a `seed` directive.
fn program_draws(compiled: &Value) -> bool {
    strict_equals(&get_opt(compiled, "draws"), &Value::Bool(true))
        || !get_opt(compiled, "seed").is_undefined()
}

/// `unparse(compiled, overrides, options)`: the complete DSL source of a compiled
/// program.
///
/// `overrides` maps a global step index (counting every step of every plan,
/// builtins included) to parameter values that replace the step's arguments;
/// `options.getEffectDef` supplies effect definitions whose `globals` filter and
/// format the parameters. The registry provides the op schemas (`ops`) used
/// for default suppression when no definition is available, and the standard
/// enums used when `options.enums` is not given.
pub fn unparse(
    compiled: &Value,
    overrides: &Value,
    options: &UnparseOptions<'_>,
    registry: &Registry,
) -> Result<String, JsError> {
    if !matches!(compiled, Value::Object(_) | Value::Array(_)) {
        return Ok(String::new());
    }
    let _depth = DepthGuard::enter()?;
    let empty_overrides = Value::Object(Object::new());
    // `safeOverrides`: only an object carries updates; null and primitives do
    // not.
    let overrides = match overrides {
        Value::Object(_) | Value::Array(_) => overrides,
        _ => &empty_overrides,
    };
    // Ensure enum definitions are available for formatting
    let mut options = options.clone();
    if !options.enums.is_truthy() {
        options.enums = Rc::new(Value::Object(registry.std_enums()));
    }
    if options.keep_let_names.is_none() {
        options.keep_let_names = Some(program_draws(compiled));
    }
    let mut lines: Vec<String> = Vec::new();
    let get_effect_def = options.get_effect_def.clone();
    let search_namespaces = or(get(compiled, "searchNamespaces")?, || {
        Value::Array(Vec::new())
    });
    let directive_comments = get_opt(compiled, "directiveComments");
    let mut write_directive = |keyword, text| -> Result<(), JsError> {
        let comments = get_opt(&directive_comments, keyword);
        if !comments.is_nullish() {
            for comment in iterate(&comments, "directive comments")? {
                lines.push(join_elem(&comment)?);
            }
        }
        lines.push(text);
        Ok(())
    };

    // Add search directive (and optional shaders/migration/gamut/seed directives) if present
    let shaders_val = get(compiled, "shaders")?;
    let has_shaders = !shaders_val.is_undefined() && !shaders_val.is_null();
    let migration_val = get(compiled, "migration")?;
    let has_migration = !migration_val.is_undefined() && !migration_val.is_null();
    let gamut_val = get(compiled, "gamut")?;
    let has_gamut = !gamut_val.is_undefined() && !gamut_val.is_null();
    let seed_val = get(compiled, "seed")?;
    let has_seed = !seed_val.is_undefined() && !seed_val.is_null();
    if greater_than_zero(&member(&search_namespaces, "length"))?
        && !options.omit_search_directive.is_truthy()
    {
        write_directive(
            "search",
            format!(
                "search {}",
                array_join(&search_namespaces, ", ", "searchNamespaces")?
            ),
        )?;
        if has_shaders {
            write_directive(
                "shaders",
                format!("shaders {}", shaders_val.as_str().unwrap_or_default()),
            )?;
        }
        if has_migration {
            write_directive(
                "migration",
                format!("migration {}", to_string(&migration_val)?),
            )?;
        }
        if has_gamut {
            write_directive(
                "gamut",
                format!("gamut {}", gamut_val.as_str().unwrap_or_default()),
            )?;
        }
        if has_seed {
            write_directive("seed", format!("seed {}", to_string(&seed_val)?))?;
        }
        lines.push(String::new()); // First blank line after header directives
    } else if has_shaders || has_migration || has_gamut || has_seed {
        if has_shaders {
            write_directive(
                "shaders",
                format!("shaders {}", shaders_val.as_str().unwrap_or_default()),
            )?;
        }
        if has_migration {
            write_directive(
                "migration",
                format!("migration {}", to_string(&migration_val)?),
            )?;
        }
        if has_gamut {
            write_directive(
                "gamut",
                format!("gamut {}", gamut_val.as_str().unwrap_or_default()),
            )?;
        }
        if has_seed {
            write_directive("seed", format!("seed {}", to_string(&seed_val)?))?;
        }
        lines.push(String::new());
    }

    // Keep statement order: each let is written before the first remaining
    // plan that followed it in the source. A let's `planIndex` points into
    // `compiled.planOrder`, the plans in source order. Without them, every
    // let comes before the plans.
    let vars = get(compiled, "vars")?;
    // A `let` that declares an effect call with an explicit `_id` label can
    // stand in for a chain head that reused it: `let hero = noise(_id: "hero")`
    // unparses `hero()` at the head instead of repeating the labelled call.
    // Only a label that names exactly one visible declaration is substituted.
    let mut held_names: Vec<((String, String), String)> = Vec::new();
    if let Some(var_items) = vars.as_array() {
        for v in var_items {
            if get_opt(v, "type").as_str() != Some("VarAssign") {
                continue;
            }
            let name = get_opt(v, "name");
            let Some(name) = name.as_str() else {
                continue;
            };
            let expr = get_opt(v, "expr");
            if expr.as_str().is_some() {
                continue;
            }
            let effect = get_opt(&expr, "name");
            let Some(effect) = effect.as_str() else {
                continue;
            };
            // A let's `_id` stays a parsed `String` AST node, not a plain
            // string; `element_id_value` accepts either form.
            let label = element_id_value(&get_opt(&get_opt(&expr, "kwargs"), "_id"));
            let Some(label) = label else {
                continue;
            };
            held_names.push(((effect.to_owned(), label), name.to_owned()));
        }
    }
    let plans = or(get(compiled, "plans")?, || Value::Array(Vec::new()));
    // `const remaining = new Set(plans)`: a truthy non-iterable plans throws
    // before the lets are read.
    // `const plans = Array.isArray(compiled.plans) ? compiled.plans : []`
    let plan_items: Vec<Value> = plans.as_array().cloned().unwrap_or_default();
    let plans_len = plan_items.len() as f64;
    // `const planOrder = compiled.planOrder || plans`: a truthy planOrder that
    // is not an array has no usable `.length`, so no scan finds a plan.
    let order_raw = get_opt(compiled, "planOrder");
    let plan_order_explicit = order_raw.is_truthy();
    let plan_order_items: Option<Vec<Value>> = if plan_order_explicit {
        match order_raw.as_array() {
            Some(items) => Some(items.clone()),
            None => None,
        }
    } else {
        Some(plan_items.clone())
    };
    // `remaining.has(planOrder[k])` and `plans.indexOf(planOrder[k])` rest on
    // object identity: the plan a host edited in place is still the object its
    // planOrder slot holds. Value copies cannot share identity, so the
    // validator stamps every plan with a hidden `planRef` (its index in
    // planOrder) that in-place chain edits preserve.
    let ref_at: Vec<Option<usize>> = match &plan_order_items {
        Some(order) => {
            let mut map = vec![None; order.len()];
            for (j, p) in plan_items.iter().enumerate() {
                if let Some(r) = get_opt(p, "planRef").as_f64() {
                    let r = r as usize;
                    if r < map.len() && map[r].is_none() {
                        map[r] = Some(j);
                    }
                }
            }
            map
        }
        None => Vec::new(),
    };
    let mut vars_before: Vec<Vec<Value>> = vec![Vec::new(); plan_items.len() + 1];
    // `for (const v of Array.isArray(compiled.vars) ? compiled.vars : [])`.
    if let Some(var_items) = vars.as_array() {
        for v in var_items {
            // `v.planIndex ?? 0`: the hidden member is gone after a host
            // serializes the compiled program, so the let lands first.
            let var_plan_index = match get_opt(v, "planIndex") {
                Value::Number(n) if n.is_finite() => n,
                _ => 0.0,
            };
            let mut at = plans_len;
            if !plan_order_explicit {
                // planOrder falls back to plans itself, so its entries are the
                // plans by identity and the scan always lands on `planIndex`.
                at = if var_plan_index.is_finite() {
                    var_plan_index.clamp(0.0, plans_len)
                } else {
                    plans_len
                };
            } else if let Some(order) = &plan_order_items {
                if var_plan_index.is_finite() {
                    for k in (var_plan_index.max(0.0) as usize)..order.len() {
                        if let Some(r) = get_opt(&order[k], "planRef").as_f64() {
                            let r = r as usize;
                            if let Some(pos) = ref_at.get(r).copied().flatten() {
                                at = pos as f64;
                                break;
                            }
                        }
                    }
                }
            }
            if plans_len == 0.0 {
                at = 0.0;
            }
            vars_before[at as usize].push(v.clone());
        }
    }
    let emit_vars = |lines: &mut Vec<String>, at: f64, options: &mut UnparseOptions<'_>| {
        let group = vars_before.get(at as usize);
        emit_vars_group(lines, group, at, plans_len, options)
    };

    // Emit the let declarations written before the first plan
    emit_vars(&mut lines, 0.0, &mut options)?;

    // Track global step index across all plans
    let mut global_step_index = 0.0;

    let plan_count = plans_len;
    let mut plan_index = 0.0;
    while plan_index < plan_count {
        let plan = get_v(&plans, &Value::Number(plan_index))?;
        if plan_index > 0.0 {
            emit_vars(&mut lines, plan_index, &mut options)?;
        }
        if !matches!(plan, Value::Object(_) | Value::Array(_)) {
            plan_index += 1.0;
            continue;
        }
        let chain = get(&plan, "chain")?;
        if !matches!(chain, Value::Array(_)) {
            // Branch, Break, Continue and Return plans have no chain. The
            // parser and validator accept them; unparseControlFlow writes
            // them back as statements.
            let statement = unparse_control_flow(&plan, &search_namespaces, &options, registry)?;
            if statement.is_truthy() {
                lines.push(to_string(&statement)?);
                if is_type(&plan, "VarAssign")
                    && let Value::String(name) = get_opt(&plan, "name")
                {
                    Rc::make_mut(&mut options.visible_lets).insert(name);
                }
                if plan_index < plan_count - 1.0 {
                    lines.push(String::new());
                }
            }
            plan_index += 1.0;
            continue;
        }
        if strict_equals(&member(&chain, "length"), &Value::Number(0.0)) {
            plan_index += 1.0;
            continue;
        }

        // The compiler flattens inline surface producers into the plan. Rebuild
        // those dependency chains as arguments, retaining each producer's edits.
        let steps = match &chain {
            Value::Array(steps) => steps.clone(),
            _ => return Err(not_a_function("plan.chain.map")),
        };
        let mut steps_by_temp: TempMap = Vec::new();
        for (index, step) in steps.iter().enumerate() {
            if !matches!(step, Value::Object(_) | Value::Array(_)) {
                continue;
            }
            let temp = get(step, "temp")?;
            let override_ = or(
                override_at(overrides, global_step_index + index as f64)?,
                || Value::Object(Object::new()),
            );
            map_set(
                &mut steps_by_temp,
                temp,
                StepEntry {
                    step: step.clone(),
                    override_,
                },
            );
        }
        let mut inline_temps: Vec<Value> = Vec::new();
        let mut temp_let_names: Vec<(Value, String)> = Vec::new();
        let keep_let_names = options.keep_let_names.unwrap_or(false);
        for (_, entry) in &steps_by_temp {
            let args = or(get(&entry.step, "args")?, || Value::Object(Object::new()));
            for value in values(&args) {
                if is_kind_temp(&value)
                    && let Some(source_let) = get_opt(&value, "sourceLet").as_str()
                    && options.visible_lets.contains(source_let)
                    && (!get_opt(&value, "sourceLetPlain").is_truthy() || keep_let_names)
                {
                    map_set(
                        &mut temp_let_names,
                        get_opt(&value, "index"),
                        source_let.to_owned(),
                    );
                }
            }
            let mut all = values(&args);
            all.extend(values(&entry.override_));
            for value in &all {
                if is_kind_temp(value) {
                    collect_dependencies(
                        &steps_by_temp,
                        &get_opt(value, "index"),
                        &mut inline_temps,
                    );
                }
            }
        }
        let steps_by_temp = Rc::new(steps_by_temp);
        let temp_let_names = Rc::new(temp_let_names);
        let inline_code: Rc<RefCell<Vec<(Value, Value)>>> = Rc::default();
        let format_temp: FormatTemp<'_> = {
            let steps_by_temp = steps_by_temp.clone();
            let temp_let_names = temp_let_names.clone();
            let inline_code = inline_code.clone();
            let options = options.clone();
            let search_namespaces = search_namespaces.clone();
            Rc::new(move |index: &Value| -> Result<Value, JsError> {
                if let Some(code) = map_get(&inline_code.borrow(), index) {
                    return Ok(code.clone());
                }
                let mut dependencies = Vec::new();
                collect_dependencies(&steps_by_temp, index, &mut dependencies);
                let mut chain = Vec::new();
                let mut nested_overrides = Object::new();
                let mut has_overrides = false;
                for (temp, entry) in steps_by_temp.iter() {
                    if !set_has(&dependencies, temp) {
                        continue;
                    }
                    if matches!(&entry.override_, Value::Object(o) if !o.is_empty()) {
                        has_overrides = true;
                    }
                    nested_overrides.insert(chain.len().to_string(), entry.override_.clone());
                    chain.push(entry.step.clone());
                }
                let let_name = map_get(&temp_let_names, index).cloned();
                let code = if let Some(ref name) = let_name
                    && !has_overrides
                {
                    Value::String(name.clone())
                } else {
                    let mut plan = Object::new();
                    plan.insert("chain", Value::Array(chain));
                    let mut nested = Object::new();
                    nested.insert("searchNamespaces", search_namespaces.clone());
                    nested.insert("plans", Value::Array(vec![Value::Object(plan)]));
                    let mut nested_options = options.clone();
                    nested_options.multiline_kwargs = Rc::new(Value::Bool(false));
                    nested_options.omit_search_directive = Rc::new(Value::Bool(true));
                    let nested_val = Value::Object(nested);
                    let text = unparse(
                        &nested_val,
                        &Value::Object(nested_overrides),
                        &nested_options,
                        registry,
                    )?;
                    // ProgramState supplies every parameter. Keep an unchanged use
                    // named, and inline only when edits change this producer.
                    if let Some(name) = let_name {
                        let base_text = unparse(
                            &nested_val,
                            &Value::Object(Object::new()),
                            &nested_options,
                            registry,
                        )?;
                        Value::String(if text == base_text { name } else { text })
                    } else {
                        Value::String(text)
                    }
                };
                map_set(&mut inline_code.borrow_mut(), index.clone(), code.clone());
                Ok(code)
            })
        };
        let mut plan_options = options.clone();
        plan_options.format_temp = Some(format_temp);

        // Emit plan-level leading comments
        if let Some(comments) = leading_comments_of(&plan)? {
            for comment in iterate(&comments, "plan.leadingComments")? {
                lines.push(join_elem(&comment)?);
            }
        }

        // Build chains from steps, tracking comments; read() starts a new chain.
        let mut chains: Vec<Vec<ChainElement>> = Vec::new();
        let mut current_chain: Vec<ChainElement> = Vec::new();
        let mut in_subchain = false;

        for step in &steps {
            if !matches!(step, Value::Object(_) | Value::Array(_)) {
                global_step_index += 1.0;
                continue;
            }
            if set_has(&inline_temps, &get(step, "temp")?) {
                global_step_index += 1.0;
                continue;
            }
            let make_chain_element = |code: String| -> Result<ChainElement, JsError> {
                Ok(ChainElement {
                    code,
                    leading_comments: leading_comments_of(step)?,
                    is_subchain_begin: false,
                    is_subchain_end: false,
                })
            };
            let builtin = get(step, "builtin")?.is_truthy();
            let op = get(step, "op")?;
            let op_is = |name: &str| builtin && strict_equals(&op, &Value::from(name));
            let args = get(step, "args")?;

            // Handle builtin read operations - always starts a new chain
            if op_is("_read") || op_is("_read3d") {
                if !current_chain.is_empty() {
                    chains.push(std::mem::take(&mut current_chain));
                }
                // Check for _skip: overrides take precedence over step.args
                let step_override = override_at(overrides, global_step_index)?;
                let has_override = !get_opt(&step_override, "_skip").is_undefined();
                let is_skipped = if has_override {
                    strict_equals(&get(&step_override, "_skip")?, &true.into())
                } else {
                    strict_equals(&get_opt(&args, "_skip"), &true.into())
                };
                let id_part = builtin_id_part(step, &step_override);
                let id_prefix = id_part
                    .as_ref()
                    .map(|id| format!("{id}, "))
                    .unwrap_or_default();
                let skip_suffix = if is_skipped { ", _skip: true" } else { "" };
                let code = if op_is("_read") {
                    let tex_name = to_string(&name_or_self(&get_opt(&args, "tex")))?;
                    if is_skipped || id_part.is_some() {
                        format!("read({id_prefix}surface: {tex_name}{skip_suffix})")
                    } else {
                        format!("read({tex_name})")
                    }
                } else {
                    let tex3d = to_string(&name_or_self(&get_opt(&args, "tex3d")))?;
                    let geo = to_string(&name_or_self(&get_opt(&args, "geo")))?;
                    if is_skipped || id_part.is_some() {
                        format!("read3d({id_prefix}tex3d: {tex3d}, geo: {geo}{skip_suffix})")
                    } else {
                        format!("read3d({tex3d}, {geo})")
                    }
                };
                current_chain.push(make_chain_element(code)?);
                global_step_index += 1.0;
                continue;
            }
            // Handle builtin write operations (mid-chain writes)
            if op_is("_write") {
                let tex_name = to_string(&name_or_self(&get_opt(&args, "tex")))?;
                let id = builtin_id_part(step, &override_at(overrides, global_step_index)?)
                    .map(|id| format!(", {id}"))
                    .unwrap_or_default();
                current_chain.push(make_chain_element(format!("write({tex_name}{id})"))?);
                global_step_index += 1.0;
                continue;
            }
            // Handle builtin write3d operations (mid-chain write3d)
            if op_is("_write3d") {
                let tex3d = to_string(&name_or_self(&get_opt(&args, "tex3d")))?;
                let geo = to_string(&name_or_self(&get_opt(&args, "geo")))?;
                let id = builtin_id_part(step, &override_at(overrides, global_step_index)?)
                    .map(|id| format!(", {id}"))
                    .unwrap_or_default();
                current_chain.push(make_chain_element(format!("write3d({tex3d}, {geo}{id})"))?);
                global_step_index += 1.0;
                continue;
            }

            // Handle subchain begin marker - starts a subchain block
            if op_is("_subchain_begin") {
                let name = get_opt(&args, "name");
                let id = get_opt(&args, "id");
                let mut parts = Vec::new();
                if name.is_truthy() {
                    parts.push(format!(
                        "name: {}",
                        format_string_literal(&to_string(&name)?)
                    ));
                }
                if id.is_truthy() {
                    parts.push(format!("id: {}", format_string_literal(&to_string(&id)?)));
                }
                current_chain.push(ChainElement {
                    code: format!("subchain({}) {{", parts.join(", ")),
                    leading_comments: leading_comments_of(step)?,
                    is_subchain_begin: true,
                    is_subchain_end: false,
                });
                in_subchain = true;
                global_step_index += 1.0;
                continue;
            }

            // Handle subchain end marker - ends a subchain block
            if op_is("_subchain_end") {
                current_chain.push(ChainElement {
                    code: "}".into(),
                    leading_comments: None,
                    is_subchain_begin: false,
                    is_subchain_end: true,
                });
                in_subchain = false;
                global_step_index += 1.0;
                continue;
            }

            // Check for parameter overrides for this step
            let step_overrides = or(override_at(overrides, global_step_index)?, || {
                Value::Object(Object::new())
            });

            // Get effect definition if callback provided
            let mut effect_def = Value::Null;
            if let Some(get_effect_def) = &get_effect_def {
                let ns = get_opt(step, "namespace");
                let namespace = or(get_opt(&ns, "namespace"), || {
                    or(get_opt(&ns, "resolved"), || Value::Null)
                });
                effect_def = get_effect_def(&op, &namespace)?;
            }

            // Determine the call name - strip namespace prefix if it's in search namespaces
            let mut call_name = op.clone();
            let step_namespace = get(step, "namespace")?;
            let ns_info = or(get_opt(&step_namespace, "call"), || step_namespace.clone());
            let is_from_override = strict_equals(&get_opt(&ns_info, "fromOverride"), &true.into());
            let from_namespace = if is_from_override {
                or(get_opt(&ns_info, "resolved"), || {
                    or(get_opt(&ns_info, "name"), || {
                        get_opt(&step_namespace, "resolved")
                    })
                })
            } else {
                Value::Null
            };
            for ns in iterate(&search_namespaces, "searchNamespaces")? {
                let prefix = format!("{}.", to_string(&ns)?);
                let name = str_method(&call_name, "callName", "startsWith")?;
                if let Some(rest) = name.strip_prefix(&prefix) {
                    call_name = rest.into();
                    break;
                }
            }
            // For from() overrides, strip the override namespace prefix from the call name
            if is_from_override && from_namespace.is_truthy() {
                let from_prefix = format!("{}.", to_string(&from_namespace)?);
                let name = str_method(&call_name, "callName", "startsWith")?;
                if let Some(rest) = name.strip_prefix(&from_prefix) {
                    call_name = rest.into();
                }
            }

            let mut kwargs = Object::new();
            let raw_kwargs = get_opt(step, "rawKwargs");
            let source_values = get_opt(step, "sourceArgValues");
            // Start with original args (already keyed by param names)
            if args.is_truthy() {
                for (key, value) in entries(&args) {
                    // Skip internal properties
                    if key == "from" || key == "temp" {
                        continue;
                    }
                    // Skip _skip: false (only include when true)
                    if key == "_skip" && !strict_equals(&value, &true.into()) {
                        continue;
                    }
                    // Handle surface references
                    let kind = get_opt(&value, "kind");
                    if is_object_like(&value)
                        && kind.is_truthy()
                        && !strict_equals(&kind, &"temp".into())
                    {
                        set_plain(&mut kwargs, &key, get_opt(&value, "name"));
                    } else if !strict_equals(&kind, &"temp".into())
                        && let source = raw_kwargs.get(&key)
                        && is_type(source, "Ident")
                        && let Some(name) = source.get("name").as_str()
                        && options.visible_lets.contains(name)
                        && matches!(&source_values, Value::Object(values) if values.get(&key).is_some_and(|original| same_arg_value(original, &value)))
                    {
                        let mut binding = Object::new();
                        binding.insert("_varRef", Value::from(name));
                        set_plain(&mut kwargs, &key, Value::Object(binding));
                    } else {
                        set_plain(&mut kwargs, &key, value);
                    }
                }
            }

            // Build specs map from effect definition
            let specs = or(get_opt(&effect_def, "globals"), || {
                Value::Object(Object::new())
            });
            // Without an effect definition, recover the op schema the validator
            // used to fill default values into step args.
            let mut schema_specs = Object::new();
            if !effect_def.is_truthy() {
                let op_spec = object_member(&registry.ops, &to_property_key(&op)?);
                let op_args = get_opt(&op_spec, "args");
                if op_args.is_truthy() {
                    for arg in iterate(&op_args, "opSpec.args")? {
                        let arg_name = get_opt(&arg, "name");
                        if arg_name.is_truthy() {
                            let key = to_property_key(&arg_name)?;
                            if member(&specs, &key).is_undefined() {
                                set_plain(&mut schema_specs, &key, arg.clone());
                            }
                        }
                    }
                }
            }

            let mut inherited_seeds = get(step, "inheritedSeeds")?;

            // Apply overrides - with an effect definition, only keys defined in
            // its globals; internal _ prefixed args (e.g. _skip) always.
            let plain_options = UnparseOptions::default();
            for (key, value) in entries(&step_overrides) {
                let step_arg = match get_v(&args, &Value::String(key.clone())) {
                    Ok(v) => v,
                    Err(_) => Value::Undefined,
                };
                // An unchanged copy must not erase an authored let reference.
                if get_opt(&object_member(&kwargs, &key), "_varRef").is_truthy() {
                    let override_text =
                        format_value(&value, &Value::Null, &plain_options, &Value::Undefined)?;
                    let step_text =
                        format_value(&step_arg, &Value::Null, &plain_options, &Value::Undefined)?;
                    if strict_equals(&override_text, &step_text) {
                        continue;
                    }
                }
                // An edited inherited seed becomes the effect's own seed.
                if get_opt(&inherited_seeds, &key).is_truthy() {
                    let override_text =
                        format_value(&value, &Value::Null, &plain_options, &Value::Undefined)?;
                    let step_text =
                        format_value(&step_arg, &Value::Null, &plain_options, &Value::Undefined)?;
                    if !strict_equals(&override_text, &step_text)
                        && let Value::Object(map) = &mut inherited_seeds
                    {
                        map.remove(&key);
                    }
                }
                if key.starts_with('_') {
                    set_plain(&mut kwargs, &key, value);
                } else if effect_def.is_truthy() {
                    // Only a parameter the effect definition defines
                    // (`Object.hasOwn(globals, key)`), never an
                    // `Object.prototype` member name.
                    let defined = matches!(&specs, Value::Object(o) if o.contains_key(&key));
                    if defined {
                        set_plain(&mut kwargs, &key, value);
                    }
                } else {
                    set_plain(&mut kwargs, &key, value);
                }
            }

            // volumeSize on render*3d consumers is inherited from the upstream 3D
            // producer; never emit the consumer's own copy.
            if !object_member(&kwargs, "volumeSize").is_undefined()
                && strict_equals(
                    &get_opt(&get_opt(&get_opt(&specs, "volumeSize"), "ui"), "control"),
                    &false.into(),
                )
            {
                kwargs.remove("volumeSize");
            }

            // Head position: keep a uniquely declared `_id` binding named.
            let held_head = if keep_let_names && current_chain.is_empty() && !builtin {
                match element_id_value(&get_opt(&args, "_id")) {
                    Some(label) => {
                        let held_label = (to_string(&call_name)?, label);
                        // The name must still resolve to this exact
                        // declaration where the head is written: a later `let`
                        // rebinding it to another label wins, and naming the
                        // head would then swap in the wrong one.
                        let mut matches = held_names
                            .iter()
                            .filter(|(key, _)| *key == held_label)
                            .map(|(_, name)| name)
                            .filter(|name| {
                                held_names
                                    .iter()
                                    .rev()
                                    .find(|(_, other)| other == *name)
                                    .is_some_and(|(key, _)| *key == held_label)
                            });
                        match (matches.next(), matches.next()) {
                            (Some(name), None) if options.visible_lets.contains(name) => {
                                Some(name.clone())
                            }
                            _ => None,
                        }
                    }
                    None => None,
                }
            } else {
                None
            };
            // A named head only carries the values written on this step or
            // supplied by a live parameter override; every other argument
            // already comes from the declaration the name refers to.
            let emit_kwargs = match &held_head {
                Some(_) => {
                    let mut head_kwargs = Object::new();
                    for (key, value) in kwargs.iter() {
                        if key == "_id" {
                            continue;
                        }
                        let authored = !raw_kwargs.get(key).is_undefined();
                        let overridden =
                            matches!(&step_overrides, Value::Object(o) if o.contains_key(key));
                        if authored || overridden {
                            set_plain(&mut head_kwargs, key, value.clone());
                        }
                    }
                    Value::Object(head_kwargs)
                }
                None => Value::Object(kwargs),
            };

            let mut call = Object::new();
            match &held_head {
                Some(name) => call.insert("name", Value::from(name.clone())),
                None => call.insert("name", call_name),
            };
            call.insert("kwargs", emit_kwargs);
            call.insert("args", Value::Array(Vec::new()));
            let arg_sources = get(step, "argSources")?;
            if arg_sources.is_truthy() {
                call.insert("argSources", arg_sources);
            }
            if inherited_seeds.is_truthy() {
                call.insert("inheritedSeeds", inherited_seeds);
            }
            // The step and its effect definition let unparse_call keep a blank
            // surface that the expander binds from the upstream image.
            call.insert("step", step.clone());
            if effect_def.is_truthy() {
                call.insert("effectDef", effect_def.clone());
            }
            let authored_seeds = get(step, "authoredSeeds")?;
            if authored_seeds.is_truthy() {
                let mut authored_map = Object::new();
                if let Some(items) = authored_seeds.as_array() {
                    for item in items {
                        if let Some(name) = item.as_str() {
                            authored_map.insert(name.to_owned(), Value::Bool(true));
                        }
                    }
                }
                if !authored_map.is_empty() {
                    call.insert("authoredSeeds", Value::Object(authored_map));
                }
            }

            // Calculate indent: 4 spaces inside subchain, 2 outside; 0 for first element
            let call_indent = if current_chain.is_empty() {
                0.0
            } else if in_subchain {
                4.0
            } else {
                2.0
            };
            let mut call_options = plan_options.clone();
            call_options.specs = Rc::new(specs);
            call_options.schema_specs = Rc::new(Value::Object(schema_specs));
            call_options.indent = Rc::new(Value::Number(call_indent));
            let mut call_code = unparse_call(&Value::Object(call), &call_options)?;
            // Wrap in from(namespace, call) for cross-namespace references
            if is_from_override && from_namespace.is_truthy() {
                call_code = format!("from({}, {call_code})", to_string(&from_namespace)?);
            }
            current_chain.push(make_chain_element(call_code)?);
            global_step_index += 1.0;
        }

        // Flush final chain
        if !current_chain.is_empty() {
            chains.push(current_chain);
        }

        let mut joined = Vec::with_capacity(chains.len());
        for chain in &chains {
            joined.push(join_chain_with_comments(chain)?);
        }
        let mut line = joined.join("\n\n");

        // Check if chain already ends with a _write step (chainable writes are inline)
        let last_step = steps.last().cloned().unwrap_or(Value::Undefined);
        let last_is = |name: &str| {
            last_step.is_truthy()
                && get_opt(&last_step, "builtin").is_truthy()
                && strict_equals(&get_opt(&last_step, "op"), &Value::from(name))
        };
        let chain_ends_with_write = last_is("_write");
        let chain_ends_with_write3d = last_is("_write3d");

        // Add write directive only if chain doesn't already end with _write
        let write = get(&plan, "write")?;
        if write.is_truthy() && !chain_ends_with_write {
            let write_name = match &write {
                Value::String(_) => write.clone(),
                _ => get(&write, "name")?,
            };
            line.push_str(&format!("\n  .write({})", to_string(&write_name)?));
        }
        // Add write3d directive only if chain doesn't already end with _write3d
        let write3d = get(&plan, "write3d")?;
        if write3d.is_truthy() && !chain_ends_with_write3d {
            let tex3d = to_string(&name_or_self(&get_opt(&write3d, "tex3d")))?;
            let geo = to_string(&name_or_self(&get_opt(&write3d, "geo")))?;
            line.push_str(&format!("\n  .write3d({tex3d}, {geo})"));
        }

        lines.push(line);

        // Blank line between chain statements, not after the last plan
        if plan_index < plan_count - 1.0 {
            lines.push(String::new());
        }
        plan_index += 1.0;
    }

    // Emit the let declarations written after the last plan
    if plan_count > 0.0 {
        emit_vars(&mut lines, plan_count, &mut options)?;
    }

    // Add render directive if present (surface name: o0-o7)
    let render = get(compiled, "render")?;
    if render.is_truthy() {
        lines.push(String::new());
        let render_comments = get_opt(compiled, "renderComments");
        if render_comments.is_truthy() {
            for comment in iterate(&render_comments, "compiled.renderComments")? {
                lines.push(join_elem(&comment)?);
            }
        }
        lines.push(format!("render({})", to_string(&render)?));
    }

    // Add trailing comments if present
    let trailing = get(compiled, "trailingComments")?;
    if trailing.is_truthy() && has_length(&trailing)? {
        for comment in iterate(&trailing, "compiled.trailingComments")? {
            lines.push(join_elem(&comment)?);
        }
    }

    Ok(lines.join("\n"))
}

/// `applyParameterUpdates(originalDsl, compileFn, parameterUpdates)`: compile
/// the source, use the parser's search namespaces, and regenerate
/// it with the overrides applied. A compile result without `plans` returns the
/// source unchanged.
pub fn apply_parameter_updates(
    original_dsl: &str,
    compile_fn: impl FnOnce(&str) -> Result<Value, JsError>,
    parameter_updates: &Value,
    registry: &Registry,
) -> Result<String, JsError> {
    // Parse the original DSL
    let compiled = compile_fn(original_dsl)?;
    if !compiled.is_truthy() || !get(&compiled, "plans")?.is_truthy() {
        return Ok(original_dsl.to_owned());
    }

    // Generate new source with overrides
    unparse(
        &compiled,
        parameter_updates,
        &UnparseOptions::default(),
        registry,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_keeps_outer_and_local_let_references() {
        let source = "search synth\nlet tone = #ff0000\nif (true) {\nlet accent = #009900\nsolid(color: tone).write(o0)\nsolid(color: accent).write(o1)\n}\nrender(o0)";
        let registry = Registry::with_catalog();
        let compiled = crate::compile(source, &registry).unwrap();
        let rewritten = unparse(
            &compiled,
            &Value::Undefined,
            &UnparseOptions::default(),
            &registry,
        )
        .unwrap();
        assert!(rewritten.contains("solid(color: tone)"));
        assert!(rewritten.contains("solid(color: accent)"));
        assert!(crate::compile(&rewritten, &registry).is_ok());
    }
    use crate::js;

    #[test]
    fn lossless_numbers_have_no_exponent() {
        for (x, s) in [
            (1.7778, "1.7778"),
            (0.0004, "0.0004"),
            (1e-7, "0.0000001"),
            (1.5e-7, "0.00000015"),
            (-2.5e-9, "-0.0000000025"),
            (1e21, "1000000000000000000000"),
            (1.2345e22, "12345000000000000000000"),
            (-1e21, "-1000000000000000000000"),
            (0.0, "0"),
            (-0.0, "-0"),
            (5e-324, &format!("0.{}5", "0".repeat(323))),
            // A value that is not finite has no literal, so it is written as
            // the division that the parser folds back to the same value.
            (f64::NAN, "0 / 0"),
            (f64::INFINITY, "1 / 0"),
            (f64::NEG_INFINITY, "-1 / 0"),
            (0.8000000780001997, "0.8000000780001997"),
        ] {
            assert_eq!(format_lossless_number(x), s, "{x}");
        }
    }

    #[test]
    fn hex_colors_round_and_clamp() {
        let o = UnparseOptions::default();
        let f = |v: Value, spec: Value| format_value(&v, &spec, &o, &Value::Undefined).unwrap();
        assert_eq!(
            f(js!([0.2, 0.4, 0.6, 0.8]), js!({"type": "color"})),
            Value::from("#336699cc")
        );
        assert_eq!(
            f(
                Value::from_json("[1.5, -1, 0.5]").unwrap(),
                js!({"type": "color"})
            ),
            Value::from("#ff0080")
        );
        // The vec4 hex form does not clamp.
        assert_eq!(
            f(
                Value::from_json("[2, -0.5, 0, 1]").unwrap(),
                js!({"type": "vec4"})
            ),
            Value::from("vec4(2, -0.5, 0, 1)")
        );
        assert_eq!(
            f(
                js!([
                    0.8000000780001997,
                    0.4500000195000499,
                    0.09999996099990016,
                    0.4500000195000499
                ]),
                js!({"type": "vec4"})
            ),
            Value::from("#cc731973")
        );
        assert_eq!(
            f(
                Value::from_json("[0.8000000780001997, -0.45, 1.1, 0.0000001]").unwrap(),
                js!({"type": "vec4", "ui": {"format": "vector"}})
            ),
            Value::from("[0.8000000780001997, -0.45, 1.1, 0.0000001]")
        );
    }

    #[test]
    fn strings_quote_only_when_needed() {
        let o = UnparseOptions::default();
        let f = |v: &str, spec: Value| {
            format_value(&Value::from(v), &spec, &o, &Value::Undefined).unwrap()
        };
        assert_eq!(f("perlin", Value::Null), Value::from("perlin"));
        assert_eq!(f("oscKind.sine", Value::Null), Value::from("oscKind.sine"));
        assert_eq!(f("0vjd", Value::Null), Value::from("\"0vjd\""));
        // The `"` scan stops at the unescaped quote, so the single-quote form
        // holds the value.
        assert_eq!(
            f("a \"b\" \\ c", Value::Null),
            Value::from("'a \"b\" \\ c'")
        );
        assert_eq!(
            f("two\nlines", Value::Null),
            Value::from("\"\"\"two\nlines\"\"\"")
        );
        assert_eq!(
            f("#ff0000", js!({"type": "string"})),
            Value::from("\"#ff0000\"")
        );
        assert_eq!(
            f("plain", js!({"type": "string"})),
            Value::from("\"plain\"")
        );
    }

    #[test]
    fn json_escapes_of_decoded_identities() {
        // Valid JSON escapes decode before re-escaping.
        assert_eq!(
            stringify_decoded(&Value::from(r#"a \"q\" \\ b"#)).unwrap(),
            r#""a \"q\" \\ b""#
        );
        // Single-quote escapes take the fallback path; unknown escapes stay verbatim.
        assert_eq!(
            stringify_decoded(&Value::from(r"it\'s \x")).unwrap(),
            r#""it's \\x""#
        );
        // Lone surrogate escapes survive as escapes.
        assert_eq!(
            stringify_decoded(&Value::from(r"\ud800")).unwrap(),
            r#""\ud800""#
        );
    }

    #[test]
    fn runaway_recursion_is_a_range_error() {
        // `formatMidi` hands a runtime config with an object channel back to
        // `formatLetExpr`, which falls back to `formatValue`: the reference
        // recurses until the stack overflows.
        let value = js!({"_ast": {"type": "Midi"}, "channel": {"x": 1}});
        let err = format_value(
            &value,
            &Value::Null,
            &UnparseOptions::default(),
            &Value::Undefined,
        )
        .unwrap_err();
        assert_eq!(err, jsv::stack_overflow());
        // Nesting far beyond any program's stays within the guard's budget.
        let mut nested = Value::from(1.0);
        for _ in 0..24 {
            nested = Value::Array(vec![nested]);
        }
        let formatted = format_value(
            &nested,
            &Value::Null,
            &UnparseOptions::default(),
            &"array".into(),
        );
        assert!(formatted.is_ok());
    }

    /// A blank surface on an inline starter or a particles reader-writer is
    /// kept only when the key was authored: an omitted default stays omitted.
    #[test]
    fn blank_surface_kept_for_inline_starter_and_particles_reader_writer() {
        let specs = js!({"inputTex": {"type": "surface", "default": "none"}});
        let options = UnparseOptions {
            specs: std::rc::Rc::new(specs),
            ..UnparseOptions::default()
        };
        // Omitted default: the original source is `{name: 'none'}`, so the
        // argument is not authored and the equal default is dropped.
        let omitted = js!({
            "name": "blur",
            "kwargs": {"inputTex": "none"},
            "args": [],
            "step": {
                "op": "filter.blur",
                "from": 1,
                "inlineStarter": true,
                "args": {"inputTex": {"name": "none", "value": "none"}}
            }
        });
        assert_eq!(unparse_call(&omitted, &options).unwrap(), "blur()");

        // Authored, but no upstream `from` to forward: nothing to keep.
        let no_from = js!({
            "name": "blur",
            "kwargs": {"inputTex": "none"},
            "args": [],
            "step": {
                "op": "filter.blur",
                "inlineStarter": true,
                "authoredInputs": ["inputTex"],
                "args": {}
            }
        });
        assert_eq!(unparse_call(&no_from, &options).unwrap(), "blur()");

        // Authored in rawKwargs: the blank is kept.
        let authored = js!({
            "name": "blur",
            "kwargs": {"inputTex": "none"},
            "args": [],
            "step": {
                "op": "filter.blur",
                "from": 1,
                "inlineStarter": true,
                "rawKwargs": {"inputTex": "none"},
                "args": {}
            }
        });
        assert_eq!(
            unparse_call(&authored, &options).unwrap(),
            "blur(inputTex: none)"
        );

        // A non-none original string edited to `none` is retained, both as a
        // bare string and as an `{name, value}` record.
        let edited = js!({
            "name": "blur",
            "kwargs": {"inputTex": "none"},
            "args": [],
            "step": {
                "op": "filter.blur",
                "from": 1,
                "inlineStarter": true,
                "args": {"inputTex": "o1"}
            }
        });
        assert_eq!(
            unparse_call(&edited, &options).unwrap(),
            "blur(inputTex: none)"
        );

        let edited_record = js!({
            "name": "blur",
            "kwargs": {"inputTex": "none"},
            "args": [],
            "step": {
                "op": "filter.blur",
                "from": 1,
                "inlineStarter": true,
                "args": {"inputTex": {"name": "o1", "value": "o1"}}
            }
        });
        assert_eq!(
            unparse_call(&edited_record, &options).unwrap(),
            "blur(inputTex: none)"
        );

        // Same call without the inline-starter step: the default is dropped.
        let plain = js!({
            "name": "blur",
            "kwargs": {"inputTex": "none"},
            "args": []
        });
        assert_eq!(unparse_call(&plain, &options).unwrap(), "blur()");

        // A particles reader-writer keeps the authored blank too.
        let particles = js!({
            "name": "emit",
            "kwargs": {"inputTex": "none"},
            "args": [],
            "step": {
                "op": "particles.emit",
                "from": 1,
                "authoredInputs": ["inputTex"],
                "args": {}
            },
            "effectDef": {
                "cooperatingGroups": [
                    {"group": "particles", "role": "reader-writer", "resources": {"inputTex": "read-write"}}
                ]
            }
        });
        assert_eq!(
            unparse_call(&particles, &options).unwrap(),
            "emit(inputTex: none)"
        );

        // ... and keeps it when there is no original source at all: only an
        // original `name ?? original` of 'none' marks an omitted default.
        let particles_plain = js!({
            "name": "emit",
            "kwargs": {"inputTex": "none"},
            "args": [],
            "step": {"op": "particles.emit", "from": 1, "args": {}},
            "effectDef": {
                "cooperatingGroups": [
                    {"group": "particles", "role": "reader-writer", "resources": {"inputTex": "read-write"}}
                ]
            }
        });
        assert_eq!(
            unparse_call(&particles_plain, &options).unwrap(),
            "emit(inputTex: none)"
        );
    }

    #[test]
    fn basic_unparse() {
        let registry = Registry::new();
        let compiled = js!({
            "searchNamespaces": ["synth", "filter"],
            "plans": [{
                "chain": [
                    {"op": "synth.noise", "args": {"scale": 3}},
                    {"op": "filter.warp", "args": {"displacement": 0.5, "octaves": 3, "freq": 2}}
                ],
                "write": {"kind": "output", "name": "o0"}
            }]
        });
        let out = unparse(&compiled, &js!({}), &UnparseOptions::default(), &registry).unwrap();
        assert_eq!(
            out,
            "search synth, filter\n\nnoise(scale: 3)\n  .warp(\n    displacement: 0.5,\n    octaves: 3,\n    freq: 2\n  )\n  .write(o0)"
        );
    }

    /// Strip every `loc` member: unparsing reflows blank lines, so source
    /// positions legitimately shift on re-parse.
    fn without_loc(value: &Value) -> Value {
        match value {
            Value::Object(members) => {
                let mut out = Object::new();
                for (key, member) in members.iter() {
                    if key != "loc" {
                        out.insert(key.clone(), without_loc(member));
                    }
                }
                Value::Object(out)
            }
            Value::Array(items) => Value::Array(items.iter().map(without_loc).collect()),
            other => other.clone(),
        }
    }

    /// Compile `source`, unparse it, and re-compile the unparsed text. Each
    /// compile gets its own registry so no state carries between the two
    /// parses. Returns the unparsed source.
    fn arrow_binding_round_trip(source: &str) -> String {
        arrow_binding_round_trip_with(source, &UnparseOptions::default())
    }

    /// `arrow_binding_round_trip` with explicit unparse options.
    fn arrow_binding_round_trip_with(source: &str, options: &UnparseOptions<'_>) -> String {
        let compiled = crate::compile(source, &Registry::with_catalog()).unwrap();
        let out = unparse(
            &compiled,
            &Value::Undefined,
            options,
            &Registry::with_catalog(),
        )
        .unwrap();
        assert!(
            !out.contains("[object Object]"),
            "arrow function serialized as an object: {out}"
        );
        let reparsed = crate::compile(&out, &Registry::with_catalog()).unwrap();
        // The reference compares the validator's whole output; here source
        // positions are excluded because unparsing reflows blank lines.
        assert_eq!(
            without_loc(&reparsed.get("diagnostics").clone()),
            without_loc(&compiled.get("diagnostics").clone()),
            "diagnostics changed on re-parse of {out}"
        );
        assert_eq!(
            without_loc(&reparsed.get("vars").clone()),
            without_loc(&compiled.get("vars").clone()),
            "vars changed on re-parse of {out}"
        );
        // `plans` are not compared here: a `let`-bound chain head is written
        // out again in place of the bare call, exactly as for a plain-valued
        // binding, so the step list legitimately differs from the authored one.
        let again = unparse(
            &reparsed,
            &Value::Undefined,
            options,
            &Registry::with_catalog(),
        )
        .unwrap();
        assert_eq!(again, out, "unparse is not a fixed point");
        out
    }

    /// An inline arrow-function argument keeps its source text.
    #[test]
    fn unparser_arrow_binding_kwarg_keeps_source_form() {
        let out = arrow_binding_round_trip(
            "search synth\nnoise(seed: () => seed + 1).write(o0)\nrender(o0)\n",
        );
        assert!(out.contains("noise(seed: () => seed + 1)"), "{out}");
        let out = arrow_binding_round_trip(
            "search synth\nnoise(octaves: () => seed % 3 + 1).write(o0)\nrender(o0)\n",
        );
        assert!(out.contains("octaves: () => seed % 3 + 1"), "{out}");
    }

    /// A `let`-bound effect definition holds the parser's raw `Func` node, not
    /// a `_varRef`; it must write as source instead of `[object Object]`.
    #[test]
    fn unparser_arrow_binding_let_bound_call_keeps_source_form() {
        let out = arrow_binding_round_trip(
            "search synth\nlet g = noise(seed: () => seed + 1)\ng().write(o0)\nrender(o0)\n",
        );
        assert!(out.contains("let g = noise(seed: () => seed + 1)"), "{out}");
        assert!(out.contains("noise(seed: () => seed + 1)"), "{out}");
    }

    /// A `let`-bound effect with an explicit `_id` stays a named head, so the
    /// re-parsed plan list matches the original as well.
    #[test]
    fn unparser_arrow_binding_let_bound_held_head_keeps_plan() {
        let source = "search synth\nlet g = noise(_id: \"g\", seed: () => seed + 1)\ng().write(o0)\nrender(o0)\n";
        let options = UnparseOptions {
            keep_let_names: Some(true),
            ..Default::default()
        };
        let out = arrow_binding_round_trip_with(source, &options);
        assert!(out.contains("g()\n  .write(o0)"), "{out}");
        let original = crate::compile(source, &Registry::with_catalog()).unwrap();
        let reparsed = crate::compile(&out, &Registry::with_catalog()).unwrap();
        assert_eq!(
            without_loc(&reparsed.get("plans").clone()),
            without_loc(&original.get("plans").clone()),
            "plans changed on re-parse of {out}"
        );
    }

    /// A `let`-bound arrow aliased into a later call keeps both the definition
    /// and the reference.
    #[test]
    fn unparser_arrow_binding_let_alias_keeps_reference() {
        let out = arrow_binding_round_trip(
            "search synth\nlet f = () => seed + 1\nnoise(seed: f).write(o0)\nrender(o0)\n",
        );
        assert!(out.contains("let f = () => seed + 1"), "{out}");
        assert!(out.contains("noise(seed: f)"), "{out}");
    }
}
