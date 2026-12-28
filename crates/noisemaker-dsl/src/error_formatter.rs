//! Port of `lang/error-formatter.js`: DSL syntax errors rendered with source
//! context ([`format_dsl_error`]) and the syntax-error test
//! ([`is_dsl_syntax_error`]).
//!
//! A thrown value is a [`JsError`]: `JsError::Error` stands for an `Error`
//! instance (its `name` is the constructor name, so `instanceof SyntaxError`
//! holds for `name == "SyntaxError"`), `JsError::Thrown` for any other thrown
//! value. Options and the source are read as plain JavaScript values.

use crate::error::JsError;
use crate::js::{is_js_whitespace, math_max, math_min, number_to_string, trim};
use crate::lexer::{DiagnosticError, Location};
use crate::unparser::jsv::{get, get_opt, pad_start, repeat, to_string};
use crate::value::Value;

/// `parseLocation(message)`: the first `at line N col M` (or `column M`).
fn parse_location(message: &str) -> Option<(f64, f64)> {
    let bytes = message.as_bytes();
    let digits = |from: usize| -> usize {
        bytes[from..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let mut search = 0;
    while let Some(found) = message[search..].find("at line ") {
        let start = search + found;
        search = start + 1;
        let mut i = start + "at line ".len();
        let line_len = digits(i);
        if line_len == 0 {
            continue;
        }
        let line = &message[i..i + line_len];
        i += line_len;
        if !message[i..].starts_with(" col") {
            continue;
        }
        i += " col".len();
        // `col(?:umn)? ` — the longer alternative first.
        if message[i..].starts_with("umn ") {
            i += "umn ".len();
        } else if message[i..].starts_with(' ') {
            i += 1;
        } else {
            continue;
        }
        let col_len = digits(i);
        if col_len == 0 {
            continue;
        }
        let col = &message[i..i + col_len];
        // parseInt(digits, 10) is the correctly rounded decimal value.
        return Some((
            line.parse::<f64>().unwrap_or(f64::NAN),
            col.parse::<f64>().unwrap_or(f64::NAN),
        ));
    }
    None
}

/// `extractMessage(message)`: the message without its first
/// `\s+at line \d+ col(?:umn)? \d+` that ends the message or sits directly
/// before `. Valid:` (`message.replace(..., '').trim()`); the hint is kept.
fn extract_message(message: &str) -> String {
    let chars: Vec<(usize, char)> = message.char_indices().collect();
    // The leftmost match: the start of a whitespace run followed by a location
    // and then the end of the message or `. Valid:`.
    let mut i = 0;
    while i < chars.len() {
        if !is_js_whitespace(chars[i].1) {
            i += 1;
            continue;
        }
        let run_start = chars[i].0;
        let mut j = i;
        while j < chars.len() && is_js_whitespace(chars[j].1) {
            j += 1;
        }
        let after = chars.get(j).map_or(message.len(), |c| c.0);
        if j > i
            && let Some(len) = location_end_before_hint(&message[after..])
        {
            let rest = &message[after + len..];
            return trim(&format!("{}{rest}", &message[..run_start])).to_owned();
        }
        i = j;
    }
    trim(message).to_owned()
}

/// The length of the `at line \d+ col(?:umn)? \d+` at the start of `s`, when
/// the location ends `s` or is followed directly by `. Valid:`.
fn location_end_before_hint(s: &str) -> Option<usize> {
    let rest = s.strip_prefix("at line ")?;
    let n = rest.bytes().take_while(u8::is_ascii_digit).count();
    if n == 0 {
        return None;
    }
    let rest = rest[n..].strip_prefix(" col")?;
    // `col(?:umn)? ` -- the longer alternative first.
    let rest = rest
        .strip_prefix("umn ")
        .or_else(|| rest.strip_prefix(' '))?;
    let n = rest.bytes().take_while(u8::is_ascii_digit).count();
    if n == 0 {
        return None;
    }
    let tail = &rest[n..];
    if tail.is_empty() || tail.starts_with(". Valid:") {
        Some(s.len() - tail.len())
    } else {
        None
    }
}

/// `lines[index]` for a numeric index (`undefined` outside the array or for a
/// non-integral index).
fn line_at(lines: &[&str], index: f64) -> Value {
    if index >= 0.0
        && index.fract() == 0.0
        && (index as usize) < lines.len()
        && index < 4_294_967_295.0
    {
        Value::from(lines[index as usize])
    } else {
        Value::Undefined
    }
}

/// `String(n).padStart(width, ' ')`.
fn line_number(n: f64, width: usize) -> String {
    pad_start(&number_to_string(n), width, ' ')
}

/// The width a terminal advances a tab to: the next multiple of 8 cells.
const TAB_WIDTH: usize = 8;

/// The caret's column padding in cells: where the character at 1-based
/// `column` of `line` lands once the line is printed after a `prefix`-cell
/// line-number gutter, minus that gutter. A tab advances to the next multiple
/// of 8 of the terminal column, gutter included, so a tab after the gutter is
/// not eight cells wide. The column is capped at the whole source's length and
/// units past the line's end count one cell each, as before.
fn caret_padding(line: &str, column: f64, source_len: f64, prefix: usize) -> usize {
    let width = math_min(math_max(0.0, column - 1.0), source_len);
    if !width.is_finite() || width <= 0.0 {
        return 0;
    }
    let mut display = prefix;
    let mut units = line.encode_utf16();
    for _ in 0..width as usize {
        match units.next() {
            Some(unit) if unit == b'\t' as u16 => display += TAB_WIDTH - display % TAB_WIDTH,
            _ => display += 1,
        }
    }
    display - prefix
}

/// `formatDslError(source, error, options)`: a syntax error with the offending
/// line, `options.contextLines` (default 2) lines of context on each side, and a
/// caret under the error column. Errors without a location (or without a
/// source) format as `SyntaxError: <message>`.
pub fn format_dsl_error(
    source: &Value,
    error: &JsError,
    options: &Value,
) -> Result<String, JsError> {
    format_dsl_error_at(source, error, options, None)
}

fn format_dsl_error_at(
    source: &Value,
    error: &JsError,
    options: &Value,
    location: Option<Location>,
) -> Result<String, JsError> {
    let raw_context = match options {
        Value::Object(_) => get(options, "contextLines")?,
        _ => Value::Undefined,
    };
    // `typeof rawContextLines === 'number' && Number.isFinite(...)`
    let context_lines = match raw_context {
        Value::Number(n) if n.is_finite() => math_max(0.0, n.floor()),
        _ => 2.0,
    };

    let message = match error {
        JsError::Error { message, .. } => message.clone(),
        JsError::Thrown(value) => {
            if !value.is_truthy() {
                return Ok("Unknown error".into());
            }
            match get_opt(value, "message") {
                Value::String(m) => m,
                // `safeErrorString`: an unstringifiable thrown value falls back
                // to `Object.prototype.toString`.
                _ => return to_string(value).or_else(|_| Ok("[object Object]".to_owned())),
            }
        }
    };

    let loc = location
        .filter(|loc| {
            source
                .as_str()
                .is_none_or(|s| loc.column <= s.encode_utf16().count() as f64 + 1.0)
        })
        .map(|loc| (loc.line, loc.column))
        .or_else(|| parse_location(&message));
    let core_message = extract_message(&message);
    // `!loc || typeof source !== 'string' || !source`
    let (Some((error_line, error_col)), Value::String(source)) = (loc, source) else {
        return Ok(format!("SyntaxError: {core_message}"));
    };
    if source.is_empty() {
        return Ok(format!("SyntaxError: {core_message}"));
    }
    let lines: Vec<&str> = source.split('\n').collect();
    let line_count = lines.len() as f64;
    // The marker column is capped at the whole source's UTF-16 length, so a
    // stale column past the end pads only to the source's end; the reported
    // column above keeps its number.
    let source_len = source.encode_utf16().count() as f64;

    let mut parts = vec![
        format!("SyntaxError: {core_message}"),
        format!(
            "  --> line {}, column {}",
            number_to_string(error_line),
            number_to_string(error_col)
        ),
    ];

    // A line before the program has no source to show.
    if error_line < 1.0 {
        return Ok(parts.join("\n"));
    }

    // One space per UTF-16 unit would leave the caret short of its character on
    // a line whose leading text holds tabs, since a terminal advances a tab to
    // the next tab stop. The padding is therefore measured in terminal cells.
    let marker = |width: usize, text: &str, line: &str| -> Result<String, JsError> {
        let pointer_padding = repeat(" ", (width + 5) as f64)?;
        let cells = caret_padding(line, error_col, source_len, width + 5);
        let col_padding = repeat(" ", cells as f64)?;
        Ok(format!("{pointer_padding}{col_padding}^-- {text}"))
    };

    // A line past the end shows the last lines and marks the program end.
    if error_line > line_count {
        let first_line = math_max(1.0, line_count - math_max(1.0, context_lines) + 1.0);
        let width = number_to_string(line_count).len();
        parts.push(String::new());
        let mut i = first_line;
        while i <= line_count {
            parts.push(format!(
                "  {} | {}",
                line_number(i, width),
                to_string(&line_at(&lines, i - 1.0))?
            ));
            i += 1.0;
        }
        parts.push(marker(width, "end of program", "")?);
        return Ok(parts.join("\n"));
    }

    // Calculate line number width for padding
    let start_line = math_max(1.0, error_line - context_lines);
    let end_line = math_min(line_count, error_line + context_lines);
    let line_num_width = number_to_string(end_line).len();

    parts.push(String::new());

    // Context lines before
    let mut i = start_line;
    while i < error_line {
        parts.push(format!(
            "  {} | {}",
            line_number(i, line_num_width),
            to_string(&line_at(&lines, i - 1.0))?
        ));
        i += 1.0;
    }

    // Error line
    parts.push(format!(
        "  {} | {}",
        line_number(error_line, line_num_width),
        to_string(&line_at(&lines, error_line - 1.0))?
    ));

    // Pointer line
    let error_line_text = lines
        .get((error_line - 1.0) as usize)
        .copied()
        .unwrap_or_default();
    parts.push(marker(line_num_width, "error here", error_line_text)?);

    // Context lines after
    let mut i = error_line + 1.0;
    while i <= end_line {
        parts.push(format!(
            "  {} | {}",
            line_number(i, line_num_width),
            to_string(&line_at(&lines, i - 1.0))?
        ));
        i += 1.0;
    }

    Ok(parts.join("\n"))
}

/// A failed compile as terminal text, the way the reference demo reports one
/// (`UIController.formatCompilationError(err, source)`): a DSL syntax error
/// with a location is formatted with its source context by
/// [`format_dsl_error`] (what the demo logs to the console); any other error
/// is the demo's status text ([`crate::compiler::format_error`]: validator
/// diagnostics with their locations, expansion errors, messages).
pub fn format_compile_error(source: &str, error: &JsError) -> String {
    if is_dsl_syntax_error(error)
        && let Ok(text) = format_dsl_error(&Value::from(source), error, &Value::Undefined)
    {
        return text;
    }
    crate::compiler::format_error(error)
}

/// Prefer the original token position when multiline tokens put the message
/// coordinates behind the source, or the parser omits them from the message.
pub(crate) fn format_syntax_diagnostic(source: &str, err: &DiagnosticError) -> Option<String> {
    let valid = |n: f64| n > 0.0 && n <= 9_007_199_254_740_991.0 && n.fract() == 0.0;
    let location = err.diagnostic.as_ref().and_then(|d| d.location);
    let location = location.filter(|loc| valid(loc.line) && valid(loc.column));
    if !is_syntax_error_at(&err.error, location) {
        return None;
    }
    Some(
        format_dsl_error_at(
            &Value::from(source),
            &err.error,
            &Value::Undefined,
            location,
        )
        .unwrap_or_else(|e| e.to_string()),
    )
}

/// A plain syntax error with a location in its message.
pub fn is_dsl_syntax_error(error: &JsError) -> bool {
    is_syntax_error_at(error, None)
}

fn is_syntax_error_at(error: &JsError, location: Option<Location>) -> bool {
    match error {
        JsError::Error { name, message } => {
            name == "SyntaxError" && (location.is_some() || parse_location(message).is_some())
        }
        JsError::Thrown(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locations_and_messages() {
        assert_eq!(
            parse_location("Unexpected token at line 3 col 7"),
            Some((3.0, 7.0))
        );
        assert_eq!(
            parse_location("x at line 12 column 5. Valid: a"),
            Some((12.0, 5.0))
        );
        assert_eq!(
            parse_location("at line x col 1 then at line 2 col 3"),
            Some((2.0, 3.0))
        );
        assert_eq!(parse_location("at line 1 colum 2"), None);
        assert_eq!(
            extract_message("Unexpected token at line 3 col 7"),
            "Unexpected token"
        );
        assert_eq!(
            extract_message("bad at line 1 col 2 and at line 3 col 4"),
            "bad at line 1 col 2 and"
        );
        assert_eq!(
            extract_message("  osc() unknown at line 1 col 2. Valid: x  "),
            "osc() unknown. Valid: x"
        );
        // Only a location that ends the message or precedes `. Valid:` goes.
        assert_eq!(
            extract_message("osc() unknown at line 1 col 20. Valid: rate, phase"),
            "osc() unknown. Valid: rate, phase"
        );
        assert_eq!(
            extract_message("a at line 1 column 2. Valid: x"),
            "a. Valid: x"
        );
    }

    #[test]
    fn formats_context() {
        let src = Value::from("search synth\nnoise(\n  .write(o0)\nrender(o0)");
        let err = JsError::syntax("Unexpected token DOT at line 3 col 3");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        assert_eq!(
            out,
            "SyntaxError: Unexpected token DOT\n  --> line 3, column 3\n\n  1 | search synth\n  2 | noise(\n  3 |   .write(o0)\n        ^-- error here\n  4 | render(o0)"
        );
        assert!(is_dsl_syntax_error(&err));
        assert_eq!(
            format_compile_error("search synth\nnoise(\n  .write(o0)\nrender(o0)", &err),
            out
        );
        assert!(!is_dsl_syntax_error(&JsError::type_error(
            "at line 1 col 1"
        )));
        assert_eq!(
            format_dsl_error(&src, &JsError::Thrown(Value::Null), &Value::Undefined).unwrap(),
            "Unknown error"
        );
        // A line past the end of the source prints `undefined` context lines.
        let out = format_dsl_error(
            &Value::from("a"),
            &JsError::syntax("x at line 3 col 1"),
            &Value::Undefined,
        )
        .unwrap();
        assert_eq!(
            out,
            "SyntaxError: x\n  --> line 3, column 1\n\n  1 | a\n      ^-- end of program"
        );
    }

    #[test]
    fn caps_marker_at_source_length() {
        // A stale column past the source end keeps its reported number but pads
        // the marker only to the end of the whole source: `a\nsearch synth` is 14
        // UTF-16 units, so the maximum padding is 14, not that line's 1.
        let src = Value::from("a\nsearch synth");
        assert_eq!("a\nsearch synth".encode_utf16().count(), 14);
        let err = JsError::syntax("x at line 1 col 40");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        // 6 spaces of line-number padding plus the capped 14.
        let marker = format!("{}^-- error here", " ".repeat(6 + 14));
        assert_eq!(
            out,
            format!(
                "SyntaxError: x\n  --> line 1, column 40\n\n  1 | a\n{marker}\n  2 | search synth"
            )
        );

        // A column inside the whole source is not capped by its own line:
        // line 1 column 10 pads 9, not the 7 of `noise()`.
        let src = Value::from("noise()\nfoo\nbar()");
        let err = JsError::syntax("x at line 1 col 10");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        let marker = format!("{}^-- error here", " ".repeat(6 + 9));
        assert_eq!(
            out,
            format!(
                "SyntaxError: x\n  --> line 1, column 10\n\n  1 | noise()\n{marker}\n  2 | foo\n  3 | bar()"
            )
        );
    }

    #[test]
    fn keeps_valid_hint() {
        let src = Value::from("osc()\nrender(o0)");
        let err = JsError::syntax("osc() unknown at line 1 col 2. Valid: rate, phase");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        assert_eq!(
            out,
            "SyntaxError: osc() unknown. Valid: rate, phase\n  --> line 1, column 2\n\n  1 | osc()\n       ^-- error here\n  2 | render(o0)"
        );
    }

    /// The marker's leading spaces: the `"  N | "` gutter plus the padding, so
    /// `'^'` sits under the character a terminal shows at that column.
    fn caret_column(out: &str) -> usize {
        let marker = out.lines().find(|l| l.contains("^-- ")).unwrap();
        marker.find('^').unwrap()
    }

    #[test]
    fn error_formatter_tab_caret_lf_leading_tab() {
        // `\tnoise(` after the six-cell `  1 | ` gutter: the tab advances the
        // terminal to column 8, so `n` of `noise` is at display column 8 and
        // the reported column 2 is one UTF-16 unit in.
        let src = Value::from("\tnoise(\nrender(o0)");
        let err = JsError::syntax("Unexpected token at line 1 col 2");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        assert_eq!(caret_column(&out), 8);
        // Anything but the caret line is unchanged by the tab.
        assert!(out.starts_with(
            "SyntaxError: Unexpected token\n  --> line 1, column 2\n\n  1 | \tnoise(\n"
        ));
        assert!(out.ends_with("\n  2 | render(o0)"));
    }

    #[test]
    fn error_formatter_tab_caret_inline_tab() {
        // `noise(\t.blur()`: units are `noise(` (1..6), the tab (7), `.` (8).
        // The tab starts at display column 12 and advances to 16.
        let src = Value::from("noise(\t.blur()\nrender(o0)");
        let err = JsError::syntax("Unexpected token at line 1 col 7");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        assert_eq!(caret_column(&out), 12);
        // The character after the tab is one past the run's display end.
        let err = JsError::syntax("Unexpected token at line 1 col 8");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        assert_eq!(caret_column(&out), 16);
        // Text before the tab is unaffected: `(` is unit 6, column 11.
        let err = JsError::syntax("Unexpected token at line 1 col 6");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        assert_eq!(caret_column(&out), 11);
    }

    #[test]
    fn error_formatter_tab_caret_crlf() {
        // CRLF: `\r` stays in the printed line but is one unit of padding, so
        // the gutter and the tab stop are the same as under LF.
        let src = Value::from("search synth\r\n\tnoise(\r\nrender(o0)\r\n");
        let err = JsError::syntax("Unexpected token at line 2 col 2");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        assert!(out.starts_with(
            "SyntaxError: Unexpected token\n  --> line 2, column 2\n\n  1 | search synth\r\n  2 | \tnoise(\r\n"
        ));
        assert_eq!(caret_column(&out), 8);
        // Two tabs on a CRLF line land on the second tab stop, column 16.
        let src = Value::from("\t\tnoise(\r\nrender(o0)\r\n");
        let err = JsError::syntax("Unexpected token at line 1 col 3");
        let out = format_dsl_error(&src, &err, &Value::Undefined).unwrap();
        assert_eq!(caret_column(&out), 16);
    }

    #[test]
    fn error_formatter_tab_caret_eof_and_out_of_bounds() {
        // A column past the end of a tabbed line keeps the raw cap at the whole
        // source's length (18 UTF-16 units here) and pads that many units with
        // the tab still expanding: gutter 6, tab to 8, then 17 more units.
        let src = "\tnoise(\nrender(o0)";
        assert_eq!(src.encode_utf16().count(), 18);
        let err = JsError::syntax("x at line 1 col 40");
        let out = format_dsl_error(&Value::from(src), &err, &Value::Undefined).unwrap();
        assert!(out.starts_with("SyntaxError: x\n  --> line 1, column 40\n\n  1 | \tnoise(\n"));
        assert_eq!(caret_column(&out), 25);

        // A line past the end marks the program end with the same
        // `column - 1` padding capped at the source length: column 3 pads 2.
        let err = JsError::syntax("x at line 9 col 3");
        let out = format_dsl_error(&Value::from(src), &err, &Value::Undefined).unwrap();
        assert!(out.ends_with("  2 | render(o0)\n        ^-- end of program"));
        assert_eq!(caret_column(&out), 8);

        // Column 1 of a tabbed line gets no padding: the caret is at the tab.
        let err = JsError::syntax("x at line 1 col 1");
        let out = format_dsl_error(&Value::from(src), &err, &Value::Undefined).unwrap();
        assert_eq!(caret_column(&out), 6);

        // A column past the end of a CRLF source: the `\r` units count, so the
        // cap is the whole source's 21 units, and the 13 units past this
        // line's 8 count one cell each after the tab reaches column 8.
        let src = "\tnoise(\r\nrender(o0)\r\n";
        assert_eq!(src.encode_utf16().count(), 21);
        let err = JsError::syntax("x at line 1 col 99");
        let out = format_dsl_error(&Value::from(src), &err, &Value::Undefined).unwrap();
        assert_eq!(caret_column(&out), 28);
    }

    #[test]
    fn error_formatter_tab_caret_reported_position() {
        // The lexer reports 1-based line/column per UTF-16 unit: a tab is one
        // column, `\r` is one unit, `\n` resets. The formatter prints those
        // numbers verbatim, so the caret tests above hold on the same basis.
        let toks = crate::lexer::lex("\tnoise(\nrender(o0)").unwrap();
        // The tab is one UTF-16 unit, so `noise` starts at column 2, not 9.
        assert_eq!((toks[0].line, toks[0].col), (Some(1.0), Some(2.0)));
        assert_eq!((toks[1].line, toks[1].col), (Some(1.0), Some(7.0)));
        assert_eq!((toks[2].line, toks[2].col), (Some(2.0), Some(1.0)));
        let toks = crate::lexer::lex("\t\tnoise(\r\nrender(o0)\r\n").unwrap();
        // `render` is line 2 column 1 after CRLF: `\r` did not start a line.
        let render = toks.iter().find(|t| t.lexeme == "render").unwrap();
        assert_eq!((render.line, render.col), (Some(2.0), Some(1.0)));
        assert_eq!(toks[2].col, Some(1.0));
    }
}
