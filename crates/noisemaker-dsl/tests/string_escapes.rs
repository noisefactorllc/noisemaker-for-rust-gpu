//! String literal escape sequences of the 2.x DSL, end to end: the lexer keeps
//! a literal's content verbatim (escapes intact) and
//! `decodeJsonStringLiteralContent` (`lang/stringLiterals.js`) turns it into the
//! canonical characters — `JSON.parse('"' + raw + '"')` first, then the small
//! escape set of single-quoted strings (`\'`, `\\`, `\n`, `\r`, `\t`, ...) that
//! keeps unknown escapes as written. These tests pin that pipeline, the
//! round trip through the unparser, UTF-16 spans of non-ASCII content and the
//! unterminated-literal error.

use noisemaker_dsl::lexer::{TokenType, lex, lex_with_diagnostics};
use noisemaker_dsl::parser::parse;
use noisemaker_dsl::unparser::{UnparseOptions, format_value};
use noisemaker_dsl::validator::string_literals::decode_json_string_literal_content as decode;
use noisemaker_dsl::value::Value;

/// The raw content of the single string token in `src` (quotes stripped).
fn raw_string(src: &str) -> String {
    let strings: Vec<String> = lex(src)
        .expect("lex")
        .into_iter()
        .filter(|t| t.kind == TokenType::String)
        .map(|t| t.lexeme)
        .collect();
    assert_eq!(strings.len(), 1, "one string token in {src:?}");
    strings.into_iter().next().unwrap()
}

/// `name:` argument of the subchain call in `src`, as the parser stores it.
fn parsed_argument(src: &str) -> Value {
    let ast = parse(&lex(src).expect("lex")).expect("parse");
    let subchain = ast.get("plans").at(0).get("chain").at(1);
    subchain.get("name").clone()
}

#[test]
fn standard_escapes_decode_to_canonical_characters() {
    // One literal carrying every escape at once.
    let raw = raw_string(r#"x "a\nb\tc\rd\\e\"f\'g""#);
    assert_eq!(raw, r#"a\nb\tc\rd\\e\"f\'g"#);
    assert_eq!(decode(&raw), "a\nb\tc\rd\\e\"f'g");

    // And one at a time, so a wrong mapping cannot cancel out.
    for (raw, expected) in [
        (r"\n", "\n"),
        (r"\t", "\t"),
        (r"\r", "\r"),
        (r"\\", "\\"),
        (r#"\""#, "\""),
        (r"\'", "'"),
        // JSON's own escapes: the solidus, backspace and form feed.
        (r"a\/b", "a/b"),
        (r"\b\f", "\u{8}\u{c}"),
        // An escape outside JSON's set falls back to the single-quoted decoder,
        // which keeps what it does not know as written.
        (r"\q", r"\q"),
        (r"a\qb", r"a\qb"),
    ] {
        assert_eq!(decode(raw), expected, "raw {raw:?}");
    }

    // Through the parser: the AST keeps the literal content as written (the
    // lexer does not decode escapes); decoding is `decodeJsonStringLiteralContent`.
    let src = "search synth\nread(o0).subchain(name: \"a\\nb\\tc\\\\d\\\"e\", id: \"x\") { .diagFilter() }.write(o1)";
    let value = parsed_argument(src);
    assert_eq!(value, Value::from(r#"a\nb\tc\\d\"e"#));
    assert_eq!(decode(value.as_str().expect("string")), "a\nb\tc\\d\"e");
}

#[test]
fn escaped_backslash_before_the_closing_quote_terminates_the_literal() {
    // `"foo\\"` is `foo\`: the closing quote closes the literal.
    assert_eq!(raw_string(r#"x "foo\\" y"#), r"foo\\");
    assert_eq!(decode(r"foo\\"), "foo\\");
    assert_eq!(decode(&raw_string(r#"x "C:\\tmp\\" y"#)), "C:\\tmp\\");
    // An odd run of backslashes still escapes the quote, so the literal stays
    // open and the lexer reports it rather than ending early.
    assert_eq!(raw_string(r#"x "a\\\"b" y"#), r#"a\\\"b"#);

    // The unparser emits a verbatim triple-quoted form for a value holding a
    // backslash, which the lexer reads back unchanged. (A hand-written
    // `"a\b\"` in the non-JSON escape set is `a` + backspace + `\`, so values
    // are round-tripped through the emitter, not guessed by hand.)
    for text in ["foo\\", "a\\b\\", "C:\\tmp\\"] {
        let literal = format_value(
            &Value::from(text),
            &Value::from("string"),
            &UnparseOptions::default(),
            &Value::Undefined,
        )
        .expect("format")
        .as_str()
        .expect("literal")
        .to_owned();
        let raw = raw_string(&format!("x {literal}"));
        // Triple-quoted literals hold their content verbatim (no decoding).
        let value = if literal.starts_with("\"\"\"") {
            raw
        } else {
            decode(&raw)
        };
        assert_eq!(value, text, "literal {literal:?}");
    }
}

#[test]
fn unicode_content_survives_with_utf16_spans() {
    let src = "search synth\nread(o0).subchain(name: \"caf\u{e9} \u{1F600}\", id: \"na\u{ef}ve \u{65e5}\u{672c}\") { .diagFilter() }.write(o1)";
    let tokens = lex(src).expect("lex");
    let strings: Vec<_> = tokens
        .iter()
        .filter(|t| t.kind == TokenType::String)
        .collect();
    assert_eq!(strings.len(), 2);
    assert_eq!(strings[0].lexeme, "caf\u{e9} \u{1F600}");
    assert_eq!(strings[1].lexeme, "na\u{ef}ve \u{65e5}\u{672c}");

    // Positions count UTF-16 code units, as the reference's string indexing
    // does: the emoji is a surrogate pair, so the span is 2 units wider than
    // the character count suggests.
    let span = strings[0].position.as_ref().expect("position");
    assert_eq!(
        (span.line, span.column, span.start, span.end),
        (2, 25, 37, 46)
    );
    assert_eq!(span.end - span.start, 9); // quotes + 4 + 1 + 2 units
    assert_eq!(span.line, strings[0].line.unwrap() as usize);
    assert_eq!(span.column, strings[0].col.unwrap() as usize);
    // Every character after the emoji sits one unit early because it is one
    // UTF-16 unit wider than the character, not two: `naïve 日本` starts at the
    // column the emoji pair's width predicts.
    let span = strings[1].position.as_ref().expect("position");
    assert_eq!((span.line, span.column), (2, 40));
    assert_eq!(span.end - span.start, 10); // quotes + 3 + 1 + 4 units

    // The parser keeps the exact characters, and the literal survives a trip
    // through the unparser.
    assert_eq!(parsed_argument(src), Value::from("caf\u{e9} \u{1F600}"));
    for text in [
        "caf\u{e9} \u{1F600}",
        "na\u{ef}ve \u{65e5}\u{672c}",
        "\u{4e2d}\u{6587}",
    ] {
        let literal = format_value(
            &Value::from(text),
            &Value::from("string"),
            &UnparseOptions::default(),
            &Value::Undefined,
        )
        .expect("format")
        .as_str()
        .expect("literal")
        .to_owned();
        assert_eq!(decode(&raw_string(&format!("x {literal}"))), text);
    }

    // `\uXXXX` escapes are another route to the same characters, including a
    // surrogate pair.
    assert_eq!(decode(r"\u00e9"), "\u{e9}");
    assert_eq!(decode(r"\u65e5\u672c"), "\u{65e5}\u{672c}");
    assert_eq!(decode(r"\uD83D\uDE00"), "\u{1F600}");
    assert_eq!(decode(&raw_string(r#"x "\u00e9""#)), "\u{e9}");
}

#[test]
fn unterminated_literal_with_trailing_backslash_is_a_clean_lexer_error() {
    // The backslash escapes the end of input instead of closing the literal.
    for src in [
        "search synth\nlet x = \"abc\\",
        "search synth\nlet x = 'abc\\",
        "let x = \"abc\\",
        "let x = 'abc\\",
    ] {
        let err = lex_with_diagnostics(src).expect_err("unterminated literal");
        let diagnostic = err.diagnostic.as_ref().expect("diagnostic");
        assert_eq!(diagnostic.code, "L002");
        assert_eq!(diagnostic.stage, "lexer");
        assert_eq!(
            err.error,
            noisemaker_dsl::error::JsError::syntax(diagnostic.message.clone())
        );
        assert!(
            diagnostic
                .message
                .starts_with("Unterminated string literal at line "),
            "{}",
            diagnostic.message
        );
        let location = diagnostic.location.expect("location");
        let span = diagnostic.span.expect("span");
        // The reported location is the opening quote; the span runs to EOF.
        let (line, column) = if src.contains("search synth") {
            (2.0, 9.0)
        } else {
            (1.0, 9.0)
        };
        assert_eq!((location.line, location.column), (line, column));
        assert_eq!(span.end, src.encode_utf16().count() as f64);
        assert_eq!(
            diagnostic.message,
            format!("Unterminated string literal at line {line} col {column}")
        );
    }

    // An escaped newline does not close it either, and an escaped backslash
    // before the closing quote does close it (no error).
    assert!(lex_with_diagnostics("let x = \"abc\\\nlet y = 1").is_err());
    assert!(lex_with_diagnostics("let x = \"abc\\\\\"\nlet y = 1").is_ok());
}
