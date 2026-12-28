//! Hex colour literals in the 2.x DSL lexer (`shaders/src/lang/lexer.js`).
//!
//! A `#` starts a HEX token only when the run of hex digits after it has a
//! length the canonical lexer accepts (4, 7 or 9 code units including the `#`,
//! i.e. `#rgb`, `#rrggbb`, `#rrggbbaa`) **and** is not followed by an
//! identifier character (`[A-Za-z0-9_]`). Every other `#` is an unexpected
//! character: `L001` at the `#` itself.

use crate::lexer::{DiagnosticError, TokenType, lex, lex_with_diagnostics};

/// `TYPE:lexeme` for every non-EOF token of `src`.
fn tokens(src: &str) -> Vec<String> {
    lex(src)
        .unwrap_or_else(|e| panic!("lexing {src:?} failed: {e:?}"))
        .iter()
        .filter(|t| t.kind != TokenType::Eof)
        .map(|t| format!("{}:{}", t.kind.to_js_string(), t.lexeme))
        .collect()
}

fn lex_error(src: &str) -> DiagnosticError {
    lex_with_diagnostics(src).expect_err("lexing should fail")
}

/// `(code, message, (line, column))` of a failing source.
fn failure(src: &str) -> (String, String, (f64, f64)) {
    let err = lex_error(src);
    let diagnostic = err.diagnostic.expect("a structured diagnostic");
    let location = diagnostic.location.expect("a location");
    assert_eq!(diagnostic.stage, "lexer", "{src:?}");
    assert_eq!(diagnostic.severity, "error", "{src:?}");
    (
        diagnostic.code.to_owned(),
        diagnostic.message.clone(),
        (location.line, location.column),
    )
}

/// The valid lengths are 4, 7 and 9 including the `#`; the hex digits are
/// case-insensitive and the lexeme keeps its original casing.
#[test]
fn valid_hex_literals_of_every_length() {
    for case in ["#fff", "#123456", "#12345678", "#aBc", "#AbCdEf09"] {
        assert_eq!(
            tokens(case),
            vec![format!("HEX:{case}")],
            "{case:?} is a single HEX token"
        );
    }
    // Digits and letters mix freely inside one lexeme.
    assert_eq!(tokens("#0F0"), vec!["HEX:#0F0".to_owned()]);
    assert_eq!(tokens("#0000000f"), vec!["HEX:#0000000f".to_owned()]);
}

/// A HEX token ends where the hex run ends when the next character cannot
/// continue an identifier: punctuation, whitespace and end of input all close
/// the literal.
#[test]
fn valid_hex_literals_end_at_non_identifier_characters() {
    assert_eq!(
        tokens("#fff)"),
        vec!["HEX:#fff".to_owned(), "RPAREN:)".to_owned()]
    );
    assert_eq!(
        tokens("(#123456, #12345678)"),
        vec![
            "LPAREN:(".to_owned(),
            "HEX:#123456".to_owned(),
            "COMMA:,".to_owned(),
            "HEX:#12345678".to_owned(),
            "RPAREN:)".to_owned(),
        ]
    );
    // `.` is not an identifier character, so it does not disqualify the literal.
    assert_eq!(
        tokens("#aBc.x"),
        vec![
            "HEX:#aBc".to_owned(),
            "DOT:.".to_owned(),
            "IDENT:x".to_owned(),
        ]
    );
    // End of input closes the literal.
    assert_eq!(tokens("#AbCdEf09"), vec!["HEX:#AbCdEf09".to_owned()]);
}

/// Every malformed `#` form is `L001` at the `#`, never a HEX token and never a
/// HEX token followed by an identifier.
#[test]
fn invalid_hex_literals_raise_l001() {
    for case in [
        "#",
        "#1",
        "#12",
        "#1234",
        "#12345",
        "#1234567",
        "#123456789",
        "#ggg",
        "#123g",
        "#123456z",
        "#123_",
    ] {
        let (code, message, (line, column)) = failure(case);
        assert_eq!(code, "L001", "{case:?}");
        assert_eq!(
            message, "Unexpected character '#' at line 1 col 1",
            "{case:?}"
        );
        assert_eq!((line, column), (1.0, 1.0), "{case:?}");
    }
}

/// A rejected literal never partially lexes: no HEX token may leak out of a
/// source that fails, and the diagnostic points at the offending `#`.
#[test]
fn invalid_hex_literal_position_is_the_hash() {
    let (code, message, (line, column)) = failure("let c = #123g");
    assert_eq!(code, "L001");
    assert_eq!(message, "Unexpected character '#' at line 1 col 9");
    assert_eq!((line, column), (1.0, 9.0));

    let (code, message, (line, column)) = failure("let a = #fff\nlet b = #1234567890");
    assert_eq!(code, "L001");
    assert_eq!(message, "Unexpected character '#' at line 2 col 9");
    assert_eq!((line, column), (2.0, 9.0));
}
