//! Focused offline checks for the number-literal edge cases of the 2.x literal
//! grammar `digits ['.' digits]` with an optional leading dot: leading dot,
//! trailing dot, multi-dot, leading zeros, and a following exponent letter.
//!
//! Reference lexer semantics (`shaders/src/lang/lexer.js`): a `.` starts a
//! NUMBER only when a digit follows, a number takes at most one fractional
//! part, and `e`/`E` are never part of a NUMBER lexeme.

use crate::js;
use crate::lexer::{TokenType, lex};

/// `TYPE:lexeme` for every non-EOF token of `src`.
fn tokens(src: &str) -> Vec<String> {
    lex(src)
        .unwrap_or_else(|e| panic!("lexing {src:?} failed: {e:?}"))
        .iter()
        .filter(|t| t.kind != TokenType::Eof)
        .map(|t| format!("{}:{}", t.kind.to_js_string(), t.lexeme))
        .collect()
}

/// `TYPE:lexeme@line:col` for every non-EOF token of `src`.
fn located(src: &str) -> Vec<String> {
    lex(src)
        .unwrap_or_else(|e| panic!("lexing {src:?} failed: {e:?}"))
        .iter()
        .filter(|t| t.kind != TokenType::Eof)
        .map(|t| {
            let line = t.line.expect("lexer sets line");
            let col = t.col.expect("lexer sets col");
            assert!(line >= 1.0 && col >= 1.0, "{src:?}: {line}:{col}");
            format!(
                "{}:{}@{}:{}",
                t.kind.to_js_string(),
                t.lexeme,
                line as u32,
                col as u32
            )
        })
        .collect()
}

/// The numeric value of the single NUMBER token of `src`, as JS prints it.
fn value(src: &str) -> String {
    let tokens = lex(src).unwrap_or_else(|e| panic!("lexing {src:?} failed: {e:?}"));
    let numbers: Vec<&str> = tokens
        .iter()
        .filter(|t| t.kind == TokenType::Number)
        .map(|t| t.lexeme.as_str())
        .collect();
    assert_eq!(numbers.len(), 1, "{src:?} -> {numbers:?}");
    js::number_to_string(js::parse_float(numbers[0]))
}

#[test]
fn leading_dot_float_is_one_number_token() {
    assert_eq!(tokens(".5"), vec!["NUMBER:.5"]);
    assert_eq!(tokens(".25"), vec!["NUMBER:.25"]);
    assert_eq!(tokens(".0"), vec!["NUMBER:.0"]);
    assert_eq!(value(".5"), "0.5");
    assert_eq!(value(".25"), "0.25");
    assert_eq!(value(".0"), "0");
    // The leading dot only starts a NUMBER when a digit follows.
    assert_eq!(tokens(". 5"), vec!["DOT:.", "NUMBER:5"]);
    assert_eq!(tokens("."), vec!["DOT:."]);
}

#[test]
fn trailing_dot_is_number_then_dot() {
    // `digits ['.' digits]`: a dot with no digit after it never joins the number.
    assert_eq!(tokens("1."), vec!["NUMBER:1", "DOT:."]);
    assert_eq!(tokens("1.)"), vec!["NUMBER:1", "DOT:.", "RPAREN:)"]);
    assert_eq!(
        tokens("foo(1.)"),
        vec!["IDENT:foo", "LPAREN:(", "NUMBER:1", "DOT:.", "RPAREN:)"]
    );
    assert_eq!(value("1."), "1");
    // `1.e5` splits before the exponent letter, never forming a float.
    assert_eq!(tokens("1.e5"), vec!["NUMBER:1", "DOT:.", "IDENT:e5"]);
}

#[test]
fn multi_dot_splits_at_the_second_dot() {
    // Version directives rely on `1.2.3` being two NUMBER tokens: the second
    // dot leads a new number, exactly as the leading-dot rule requires.
    assert_eq!(tokens("1.2.3"), vec!["NUMBER:1.2", "NUMBER:.3"]);
    assert_eq!(tokens("0.5.foo"), vec!["NUMBER:0.5", "DOT:.", "IDENT:foo"]);
    assert_eq!(
        tokens("shaders 1.2.3 0.5.foo"),
        vec![
            "IDENT:shaders",
            "NUMBER:1.2",
            "NUMBER:.3",
            "NUMBER:0.5",
            "DOT:.",
            "IDENT:foo"
        ]
    );
}

#[test]
fn leading_zero_decimals_are_plain_decimal_numbers() {
    assert_eq!(tokens("007"), vec!["NUMBER:007"]);
    assert_eq!(tokens("00.5"), vec!["NUMBER:00.5"]);
    assert_eq!(tokens("0"), vec!["NUMBER:0"]);
    assert_eq!(tokens("0.5"), vec!["NUMBER:0.5"]);
    assert_eq!(value("007"), "7");
    assert_eq!(value("00.5"), "0.5");
}

#[test]
fn exponent_letters_stay_out_of_numbers() {
    assert_eq!(tokens("1e5"), vec!["NUMBER:1", "IDENT:e5"]);
    assert_eq!(tokens("1E5"), vec!["NUMBER:1", "IDENT:E5"]);
    assert_eq!(
        tokens("1e-3"),
        vec!["NUMBER:1", "IDENT:e", "MINUS:-", "NUMBER:3"]
    );
    assert_eq!(tokens("1.5e2"), vec!["NUMBER:1.5", "IDENT:e2"]);
    assert_eq!(tokens(".5e2"), vec!["NUMBER:.5", "IDENT:e2"]);
}

#[test]
fn canonical_contract_literals_split_as_specified() {
    // Integers, decimals, and leading-dot floats are one NUMBER token.
    assert_eq!(tokens("0"), vec!["NUMBER:0"]);
    assert_eq!(tokens("42"), vec!["NUMBER:42"]);
    assert_eq!(tokens("0.5"), vec!["NUMBER:0.5"]);
    assert_eq!(tokens("12.34"), vec!["NUMBER:12.34"]);
    assert_eq!(tokens(".5"), vec!["NUMBER:.5"]);
    assert_eq!(tokens(".25"), vec!["NUMBER:.25"]);
    // A trailing dot never joins the number.
    assert_eq!(tokens("12."), vec!["NUMBER:12", "DOT:."]);
    assert_eq!(tokens("12.foo"), vec!["NUMBER:12", "DOT:.", "IDENT:foo"]);
    // At most one fractional part.
    assert_eq!(tokens("1.2.3"), vec!["NUMBER:1.2", "NUMBER:.3"]);
    // No exponent suffix: `e` always starts an IDENT.
    assert_eq!(tokens("1e5"), vec!["NUMBER:1", "IDENT:e5"]);
    assert_eq!(
        tokens("1.5e-3"),
        vec!["NUMBER:1.5", "IDENT:e", "MINUS:-", "NUMBER:3"]
    );
}

#[test]
fn number_tokens_carry_line_and_column() {
    assert_eq!(located(".5"), vec!["NUMBER:.5@1:1"]);
    assert_eq!(located("12."), vec!["NUMBER:12@1:1", "DOT:.@1:3"]);
    assert_eq!(located("1.2.3"), vec!["NUMBER:1.2@1:1", "NUMBER:.3@1:4"]);
    assert_eq!(
        located("1.5e-3"),
        vec![
            "NUMBER:1.5@1:1",
            "IDENT:e@1:4",
            "MINUS:-@1:5",
            "NUMBER:3@1:6"
        ]
    );
    // Coordinates survive across a newline.
    assert_eq!(
        located("a\n  1e5"),
        vec!["IDENT:a@1:1", "NUMBER:1@2:3", "IDENT:e5@2:4"]
    );
    assert_eq!(located("a\n  .25"), vec!["IDENT:a@1:1", "NUMBER:.25@2:3"]);
}

#[test]
fn number_lexemes_parse_to_finite_values() {
    for src in [".5", ".25", "007", "00.5", "1.2", "1", "0"] {
        let toks = lex(src).unwrap();
        for token in toks.iter().filter(|t| t.kind == TokenType::Number) {
            let parsed = js::parse_float(&token.lexeme);
            assert!(parsed.is_finite(), "{} -> {parsed}", token.lexeme);
            // The canonical spelling re-lexes to a NUMBER token of equal value.
            let canonical = js::number_to_string(parsed);
            assert_eq!(tokens(&canonical), vec![format!("NUMBER:{canonical}")]);
            assert_eq!(value(&canonical), canonical);
        }
    }
}
