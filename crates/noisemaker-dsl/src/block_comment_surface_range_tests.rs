//! Gap tests for block comments next to surface references: an unterminated
//! `/*` (L003) and an out-of-range output reference (L004) must agree with the
//! reference scanner when a comment sits between the `.` and the `o8`, and a
//! multi-line comment must advance both the reported L003 opening location and
//! the position of the token that follows it.
//!
//! The reference reads the previous token from the source when deciding whether
//! an `o8` is a member segment, so an intervening comment hides nothing:
//! `foo./*c*/o8` is a member segment and never raises L004.

use crate::lexer::{DiagnosticError, Span, TokenType, lex, lex_with_diagnostics};

fn tokens(src: &str) -> Vec<(String, String)> {
    lex(src)
        .unwrap_or_else(|err| panic!("lexing {src:?} failed: {err:?}"))
        .iter()
        .filter(|t| t.kind != TokenType::Eof)
        .map(|t| (t.kind.to_js_string(), t.lexeme.clone()))
        .collect()
}

fn lex_error(src: &str) -> DiagnosticError {
    lex_with_diagnostics(src).expect_err("lexing should fail")
}

/// A member segment after `.` stays a member segment across a block comment,
/// however wide the comment is; the token is `OUTPUT_REF` and no L004 escapes.
#[test]
fn comment_between_dot_and_out_of_range_ref_is_still_a_member() {
    for (src, comment, lexeme) in [
        ("foo./*c*/o8", "/*c*/", "o8"),
        ("foo./* c */o8", "/* c */", "o8"),
        ("foo./*a\nb*/o8", "/*a\nb*/", "o8"),
        ("foo./*c*/ o8", "/*c*/", "o8"),
        ("foo./**/o99", "/**/", "o99"),
    ] {
        assert_eq!(
            tokens(src),
            vec![
                ("IDENT".to_owned(), "foo".to_owned()),
                ("DOT".to_owned(), ".".to_owned()),
                ("COMMENT".to_owned(), comment.to_owned()),
                ("OUTPUT_REF".to_owned(), lexeme.to_owned()),
            ],
            "{src:?}"
        );
    }
}

/// Only the `.` (comments aside) keeps `o8` out of range: a comment that is not
/// preceded by a `.` still leaves a standalone out-of-range reference, at its
/// own column.
#[test]
fn a_comment_that_does_not_follow_a_dot_keeps_l004() {
    for (src, line, column, lexeme) in [
        ("/*c*/o8", 1.0, 6.0, "o8"),
        ("/*a\nb*/o10", 2.0, 4.0, "o10"),
        ("x /*c*/ o8", 1.0, 9.0, "o8"),
    ] {
        let err = lex_error(src);
        let diagnostic = *err.diagnostic.clone().expect("diagnostic attached");
        assert_eq!(diagnostic.code, "L004", "{src:?}");
        assert_eq!(
            diagnostic.message,
            format!(
                "Output surface reference '{lexeme}' is out of range; expected o0-o7 at line {line} col {column}"
            ),
            "{src:?}"
        );
        assert_eq!(
            diagnostic.location.map(|l| (l.line, l.column)),
            Some((line, column)),
            "{src:?}"
        );
    }
}

/// Identifier-continuing spellings stay `IDENT` even when a comment precedes
/// them, so the range check never fires for `o8x` or `o10_foo`.
#[test]
fn comment_before_an_identifier_continuing_spelling_is_ident() {
    for (src, name) in [("/*c*/o8x", "o8x"), ("/*c*/o10_foo", "o10_foo")] {
        assert_eq!(
            tokens(src),
            vec![
                ("COMMENT".to_owned(), "/*c*/".to_owned()),
                ("IDENT".to_owned(), name.to_owned()),
            ],
            "{src:?}"
        );
    }
}

/// A multi-line block comment advances line/column: the L003 opening location
/// is the `/*` on its own line, and the span runs from there to EOF.
#[test]
fn unterminated_comment_after_a_multiline_comment_reports_its_own_start() {
    // The first comment closes on line 3; the second `/*` opens at 3:5 and the
    // span covers it through EOF (12 UTF-16 units).
    let src = "/*a\nb\nc*/ /* open\nmore";
    let err = lex_error(src);
    let diagnostic = *err.diagnostic.clone().expect("diagnostic attached");
    assert_eq!(diagnostic.code, "L003");
    assert_eq!(
        diagnostic.message, "Unterminated comment at line 3 col 5",
        "{src:?}"
    );
    assert_eq!(
        diagnostic.location.map(|l| (l.line, l.column)),
        Some((3.0, 5.0)),
        "{src:?}"
    );
    assert_eq!(
        diagnostic.span,
        Some(Span {
            start: 10.0,
            end: 22.0
        })
    );
}

/// The token after a multi-line comment lands on the comment's closing line at
/// the column just past `*/`, so an in-range reference there is `OUTPUT_REF`.
#[test]
fn token_after_a_multiline_comment_has_the_advanced_position() {
    let tokens = lex("/*a\nb\nc*/o7").expect("lexes");
    let positions: Vec<(String, Option<f64>, Option<f64>)> = tokens
        .iter()
        .map(|t| (t.kind.to_js_string(), t.line, t.col))
        .collect();
    assert_eq!(
        positions,
        vec![
            ("COMMENT".to_owned(), Some(1.0), Some(1.0)),
            ("OUTPUT_REF".to_owned(), Some(3.0), Some(4.0)),
            ("EOF".to_owned(), Some(3.0), Some(6.0)),
        ]
    );
    assert_eq!(tokens[1].lexeme, "o7");
}
