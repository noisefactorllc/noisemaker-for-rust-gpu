//! Hex colour (`#RGB` / `#RRGGBB` / `#RRGGBBAA`) and `vec2`/`vec3`/`vec4`
//! literal edge cases, pinned against the 2.x reference grammar: the lexer
//! accepts exactly 3, 6 or 8 hex digits that do not run into an identifier
//! character, and reports `L001` at the `#` for everything else. Vector
//! literals are plain call expressions, so a component list keeps the exact
//! f64 each numeric token denotes and a malformed list fails at the character
//! that breaks it.

use crate::lexer::{lex, lex_with_diagnostics, TokenType};
use crate::parser::{parse_with_options, ParseOptions};
use crate::value::Value;
use crate::Registry;

fn token_list(src: &str) -> Vec<String> {
    lex(src)
        .expect("lexes")
        .iter()
        .filter(|t| t.kind != TokenType::Eof)
        .map(|t| {
            format!(
                "{}:{}@{}:{}",
                t.kind.to_js_string(),
                t.lexeme,
                t.line.unwrap_or(f64::NAN),
                t.col.unwrap_or(f64::NAN)
            )
        })
        .collect()
}

/// The first call's argument list, as canonical JSON.
fn call_args(src: &str) -> String {
    let tokens = lex_with_diagnostics(src).expect("lexes");
    let program = parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
        .unwrap_or_else(|e| panic!("parses {src:?}: {:?}", e.diagnostic.map(|d| d.message)));
    program
        .get("plans")
        .at(0)
        .get("chain")
        .at(0)
        .get("args")
        .to_json()
        .expect("json")
}

/// `(code, message, (line, column))` of the first lexer diagnostic. The
/// message already ends in `at line L col C`, so the location is compared
/// structurally *and* against the text.
fn lex_error(src: &str) -> (String, String, (f64, f64)) {
    let err = lex_with_diagnostics(src).expect_err("lexing fails");
    let d = err.diagnostic.expect("located diagnostic");
    let l = d.location.expect("located diagnostic location");
    (d.code.to_string(), d.message.clone(), (l.line, l.column))
}

/// `(code, message, (line, column))` of the first parser diagnostic.
fn parse_error(src: &str) -> (String, String, (f64, f64)) {
    let tokens = lex_with_diagnostics(src).expect("lexes");
    let err = parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
        .expect_err("parsing fails");
    let d = err.diagnostic.expect("located diagnostic");
    let l = d.location.expect("located diagnostic location");
    (d.code.to_string(), d.message.clone(), (l.line, l.column))
}

/// Both halves of the location must agree: the message text and the
/// structured `location`.
fn assert_at(src: &str, code: &str, message: &str, line: f64, column: f64) {
    assert_eq!(
        lex_error(src),
        (code.to_owned(), message.to_owned(), (line, column)),
        "{src:?}"
    );
}

#[test]
fn hex_colors_lex_with_start_line_and_column() {
    assert_eq!(
        token_list("#abc\n#AABBCC #00ff0080"),
        vec!["HEX:#abc@1:1", "HEX:#AABBCC@2:1", "HEX:#00ff0080@2:9",]
    );
    // The run of hex digits sets the width of the token, so the column after
    // it is the column of the following token — six digits move it by six.
    assert_eq!(
        token_list("a #ABC b"),
        vec!["IDENT:a@1:1", "HEX:#ABC@1:3", "IDENT:b@1:8"]
    );
}

#[test]
fn hex_colors_parse_to_normalised_rgba() {
    assert_eq!(
        call_args("search synth\nf(#fff)"),
        r#"[{"type":"Color","value":[1,1,1,1],"loc":{"line":2,"col":3}}]"#
    );
    // A three-digit colour duplicates each nibble, so `#f80` is `#ff8800`.
    assert_eq!(
        call_args("search synth\nf(#f80)"),
        call_args("search synth\nf(#FF8800)")
    );
    // Lower-case and upper-case hex denote the same value.
    assert_eq!(
        call_args("search synth\nf(#abc)"),
        call_args("search synth\nf(#ABC)")
    );
    assert_eq!(
        call_args("search synth\nf(#00FF0080)"),
        r#"[{"type":"Color","value":[0,1,0,0.5019607843137255],"loc":{"line":2,"col":3}}]"#
    );
    // Alpha is `byte / 255`, so `#FF` is 1 and `00` is 0.
    assert_eq!(
        call_args("search synth\nf(#00000000, #FFFFFF80, #12345678)"),
        concat!(
            r#"[{"type":"Color","value":[0,0,0,0],"loc":{"line":2,"col":3}},"#,
            r#"{"type":"Color","value":[1,1,1,0.5019607843137255],"loc":{"line":2,"col":14}},"#,
            r#"{"type":"Color","value":[0.07058823529411765,0.20392156862745098,"#,
            r#"0.33725490196078434,0.47058823529411764],"loc":{"line":2,"col":25}}]"#
        )
    );
}

#[test]
fn malformed_hex_lengths_are_located_at_the_hash() {
    // 0, 1, 2, 4, 5 and 7 digits, plus a digit run that continues into an
    // identifier character: none of them is a colour, and none of them ever
    // reaches the parser.
    for src in [
        "search synth\nf(#)",
        "search synth\nf(#1)",
        "search synth\nf(#12)",
        "search synth\nf(#1234)",
        "search synth\nf(#12345)",
        "search synth\nf(#1234567)",
        "search synth\nf(#123456789)",
        "search synth\nf(#1234567890)",
    ] {
        assert_at(
            src,
            "L001",
            "Unexpected character '#' at line 2 col 3",
            2.0,
            3.0,
        );
    }
    // `#` + hex digits that run on into an identifier character is not a
    // colour either, even when the digit count is otherwise valid.
    for src in [
        "search synth\nf(#123g)",
        "search synth\nf(#1234567g)",
        "search synth\nf(#123456789g)",
    ] {
        assert_at(
            src,
            "L001",
            "Unexpected character '#' at line 2 col 3",
            2.0,
            3.0,
        );
    }
}

#[test]
fn non_hex_digits_are_located_at_the_hash() {
    for src in [
        "search synth\nf(#ggg)",
        "search synth\nf(#nothex)",
        "search synth\nf(#-0.5)",
    ] {
        assert_at(
            src,
            "L001",
            "Unexpected character '#' at line 2 col 3",
            2.0,
            3.0,
        );
    }
    // The column follows the `#` onto a later line and a later offset.
    assert_at(
        "a\n  #ggg",
        "L001",
        "Unexpected character '#' at line 2 col 3",
        2.0,
        3.0,
    );
    assert_at(
        "let c = #12345",
        "L001",
        "Unexpected character '#' at line 1 col 9",
        1.0,
        9.0,
    );
    // A three-digit run is still a colour token, so the diagnostic then comes
    // from the parser: `#123` alone is not a program.
    assert_eq!(
        parse_error("#123"),
        (
            "P001".to_owned(),
            "Expected identifier at line 1 col 1".to_owned(),
            (1.0, 1.0),
        )
    );
}

#[test]
fn vector_literals_preserve_component_precision() {
    // Exact f64 round-trip through the literal text.
    assert_eq!(
        call_args("search synth\nf(vec4(0.1, 0.2, 0.3, 0.30000000000000004))"),
        concat!(
            r#"[{"type":"Call","name":"vec4","args":["#,
            r#"{"type":"Number","value":0.1,"loc":{"line":2,"col":8}},"#,
            r#"{"type":"Number","value":0.2,"loc":{"line":2,"col":13}},"#,
            r#"{"type":"Number","value":0.3,"loc":{"line":2,"col":18}},"#,
            r#"{"type":"Number","value":0.30000000000000004,"loc":{"line":2,"col":23}}],"#,
            r#""loc":{"line":2,"col":3}}]"#
        )
    );
    assert_eq!(
        call_args("search synth\nf(vec4(123456789.123456789, 1, 2, 3))"),
        concat!(
            r#"[{"type":"Call","name":"vec4","args":["#,
            r#"{"type":"Number","value":123456789.12345679,"loc":{"line":2,"col":8}},"#,
            r#"{"type":"Number","value":1,"loc":{"line":2,"col":29}},"#,
            r#"{"type":"Number","value":2,"loc":{"line":2,"col":32}},"#,
            r#"{"type":"Number","value":3,"loc":{"line":2,"col":35}}],"#,
            r#""loc":{"line":2,"col":3}}]"#
        )
    );
    // Leading zeros and a leading dot keep their numeric value.
    assert_eq!(
        call_args("search synth\nf(vec2(007, .25))"),
        concat!(
            r#"[{"type":"Call","name":"vec2","args":["#,
            r#"{"type":"Number","value":7,"loc":{"line":2,"col":8}},"#,
            r#"{"type":"Number","value":0.25,"loc":{"line":2,"col":13}}],"#,
            r#""loc":{"line":2,"col":3}}]"#
        )
    );
    // A negative component is a unary minus node over the number, and its
    // location is the number, not the sign.
    assert_eq!(
        call_args("search synth\nf(vec3(0.1, -0.75, 0.25))"),
        concat!(
            r#"[{"type":"Call","name":"vec3","args":["#,
            r#"{"type":"Number","value":0.1,"loc":{"line":2,"col":8}},"#,
            r#"{"type":"Number","value":-0.75,"loc":{"line":2,"col":14}},"#,
            r#"{"type":"Number","value":0.25,"loc":{"line":2,"col":20}}],"#,
            r#""loc":{"line":2,"col":3}}]"#
        )
    );
    // Negative zero survives as `-0.0` in the f64 payload.
    let tokens = lex_with_diagnostics("search synth\nf(vec2(-0.0, 1))").unwrap();
    let program =
        parse_with_options(&tokens, &Registry::new(), &ParseOptions::default()).expect("parses");
    let args = program
        .get("plans")
        .at(0)
        .get("chain")
        .at(0)
        .get("args")
        .at(0)
        .get("args");
    let first = args.at(0).get("value").as_f64().expect("number");
    assert!(first == 0.0 && first.is_sign_negative(), "{first}");
    // Colours and numbers mix freely in a component list.
    assert_eq!(
        call_args("search synth\nf(vec3(#abc, 1, 2))"),
        concat!(
            r#"[{"type":"Call","name":"vec3","args":["#,
            r#"{"type":"Color","value":[0.6666666666666666,0.7333333333333333,0.8,1],"#,
            r#""loc":{"line":2,"col":8}},"#,
            r#"{"type":"Number","value":1,"loc":{"line":2,"col":14}},"#,
            r#"{"type":"Number","value":2,"loc":{"line":2,"col":17}}],"#,
            r#""loc":{"line":2,"col":3}}]"#
        )
    );
}

#[test]
fn malformed_vector_literals_fail_cleanly() {
    // Missing separator: the error points at the second number.
    assert_eq!(
        parse_error("search synth\nf(vec3(1 2 3))"),
        (
            "P002".to_owned(),
            "Expect ')' at line 2 col 10".to_owned(),
            (2.0, 10.0)
        )
    );
    // Empty element between commas.
    assert_eq!(
        parse_error("search synth\nf(vec2(1,,2))"),
        (
            "P001".to_owned(),
            "Unexpected token COMMA at line 2 col 10".to_owned(),
            (2.0, 10.0)
        )
    );
    // Unterminated list: the error points one column past the last token.
    assert_eq!(
        parse_error("search synth\nf(vec3(1, 2, 3"),
        (
            "P002".to_owned(),
            "Expect ')' at line 2 col 15".to_owned(),
            (2.0, 15.0)
        )
    );
    // The 2.x grammar has no exponent form, so `1e-3` splits into `1` and the
    // identifier `e`, and the parser rejects it at the identifier's column.
    assert_eq!(
        parse_error("search synth\nf(vec4(1e-3, 2, 3, 4))"),
        (
            "P002".to_owned(),
            "Expect ')' at line 2 col 9".to_owned(),
            (2.0, 9.0)
        )
    );
    assert_eq!(
        parse_error("search synth\nf(vec2(1e0, 2))"),
        (
            "P002".to_owned(),
            "Expect ')' at line 2 col 9".to_owned(),
            (2.0, 9.0)
        )
    );
    // A trailing dot is not a number, and a second dot starts a new one.
    assert_eq!(parse_error("search synth\nf(vec3(1., .5, 0))").0, "P002");
    assert_eq!(
        parse_error("search synth\nf(vec2(1, 2.5.5))"),
        (
            "P002".to_owned(),
            "Expect ')' at line 2 col 14".to_owned(),
            (2.0, 14.0)
        )
    );
}

#[test]
fn vector_literal_lexemes_are_one_number_per_component() {
    assert_eq!(
        token_list("vec4(0.1, 0.2, 0.3, 0.4)"),
        vec![
            "IDENT:vec4@1:1",
            "LPAREN:(@1:5",
            "NUMBER:0.1@1:6",
            "COMMA:,@1:9",
            "NUMBER:0.2@1:11",
            "COMMA:,@1:14",
            "NUMBER:0.3@1:16",
            "COMMA:,@1:19",
            "NUMBER:0.4@1:21",
            "RPAREN:)@1:24",
        ]
    );
    // No NUMBER lexeme ever carries an exponent marker: the split is visible
    // in the token stream rather than buried in a float parse.
    for token in lex("vec2(1e-3, 2)").unwrap() {
        if token.kind == TokenType::Number {
            assert!(!token.lexeme.contains(['e', 'E']), "{:?}", token.lexeme);
        }
    }
}

#[test]
fn colour_components_stay_finite_and_in_range() {
    let tokens = lex_with_diagnostics("search synth\nf(#fff, #000, #00ff0040)").unwrap();
    let program =
        parse_with_options(&tokens, &Registry::new(), &ParseOptions::default()).expect("parses");
    let args = program
        .get("plans")
        .at(0)
        .get("chain")
        .at(0)
        .get("args")
        .at(0)
        .get("args");
    for i in 0..3 {
        let value = args.at(i).get("value");
        if let Some(components) = value.as_array() {
            assert_eq!(components.len(), 4, "colour {i} keeps rgba");
            for c in components {
                let n = c.as_f64().expect("number");
                assert!(n.is_finite() && (0.0..=1.0).contains(&n), "{n}");
            }
        }
    }
    assert_eq!(Value::from(1).as_f64(), Some(1.0));
}
