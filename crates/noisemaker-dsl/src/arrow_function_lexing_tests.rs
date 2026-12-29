//! Arrow-function body lexing: delimiters, strings and comments.
//!
//! The reference scanner (`scanArrowSource`, `shaders/src/lang/lexer.js`) reads
//! an arrow body as one `FUNC` token. The body ends at the matching close of a
//! bracket it opened, or at `,` `;` `)` `]` `}` or a newline when it is at
//! depth 0; strings and comments are consumed whole so a separator inside them
//! cannot end the body early. These tests pin that behaviour for the 2.x port
//! in [`crate::lexer`]. The reference source is not in this checkout, so the
//! expectations below are the lexer's own contract as documented at
//! `lexer.rs`'s arrow branch; every assertion states the token stream a
//! correct `scanArrowSource` must produce for the input.

use crate::lexer::{Token, TokenType, lex, lex_with_diagnostics};

/// The `(TYPE, lexeme)` stream, `EOF` included.
fn tokens(src: &str) -> Vec<(TokenType, String)> {
    lex(src)
        .unwrap_or_else(|err| panic!("{src:?} lexes: {err:?}"))
        .into_iter()
        .map(|t| (t.kind, t.lexeme))
        .collect()
}

/// The token kinds of `src`.
fn kinds(src: &str) -> Vec<TokenType> {
    lex(src)
        .unwrap_or_else(|err| panic!("{src:?} lexes: {err:?}"))
        .into_iter()
        .map(|t| t.kind)
        .collect()
}

/// The single `FUNC` token's body text of `src`.
fn func_body(src: &str) -> String {
    let funcs: Vec<Token> = lex(src)
        .unwrap_or_else(|err| panic!("{src:?} lexes: {err:?}"))
        .into_iter()
        .filter(|t| t.kind == TokenType::Func)
        .collect();
    assert_eq!(funcs.len(), 1, "{src:?} has one FUNC token: {funcs:?}");
    funcs[0].lexeme.clone()
}

/// The `(code, message)` of a failed lex, if it fails.
fn lex_error(src: &str) -> (String, String) {
    let err = lex_with_diagnostics(src).expect_err("lexing should fail");
    let diagnostic = err.diagnostic.expect("diagnostic");
    (diagnostic.code.to_owned(), diagnostic.message.clone())
}

#[test]
fn nested_parens_in_body_are_one_token_stopping_at_top_level_comma() {
    let src = "() => (time * 2 + Math.sin(time)), x";
    assert_eq!(
        tokens(src),
        vec![
            (TokenType::Func, "(time * 2 + Math.sin(time))".to_owned()),
            (TokenType::Comma, ",".to_owned()),
            (TokenType::Ident, "x".to_owned()),
            (TokenType::Eof, String::new()),
        ]
    );
    // The body keeps its own parentheses; the trailing `)` closes nothing.
    assert_eq!(func_body(src), "(time * 2 + Math.sin(time))");
}

#[test]
fn nested_brackets_in_body_are_one_token_stopping_at_top_level_semicolon() {
    let src = "() => [1, 2][0]; y";
    assert_eq!(
        tokens(src),
        vec![
            (TokenType::Func, "[1, 2][0]".to_owned()),
            (TokenType::Semicolon, ";".to_owned()),
            (TokenType::Ident, "y".to_owned()),
            (TokenType::Eof, String::new()),
        ]
    );
    // The comma inside the brackets is body text, not a separator.
    assert_eq!(func_body(src), "[1, 2][0]");
}

#[test]
fn nested_braces_in_body_are_balanced() {
    let src = "let f = () => ({a: 1, b: [2, 3]});";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Let,
            TokenType::Ident,
            TokenType::Equal,
            TokenType::Func,
            TokenType::Semicolon,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "({a: 1, b: [2, 3]})");
}

#[test]
fn body_stops_at_closing_paren_when_it_opened_nothing() {
    // The body is an identifier: the `)` that closes the call ends it, and is
    // not swallowed into the FUNC lexeme.
    let src = "render(() => o0)";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Render,
            TokenType::LParen,
            TokenType::Func,
            TokenType::RParen,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "o0");
}

#[test]
fn body_stops_at_newline() {
    let src = "() => (a + b)\nnext";
    assert_eq!(
        kinds(src),
        vec![TokenType::Func, TokenType::Ident, TokenType::Eof,],
        "{src:?}"
    );
    assert_eq!(func_body(src), "(a + b)");
}

#[test]
fn quoted_strings_inside_body_keep_separators_as_text() {
    // A single-quoted string holding a comma, parens, braces and `//`.
    let src = "() => 'a,b(c){d}//e', x";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Comma,
            TokenType::Ident,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "'a,b(c){d}//e'");

    // Double quotes the same way.
    let src = "() => \"a,b(c){d}//e\"; x";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Semicolon,
            TokenType::Ident,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "\"a,b(c){d}//e\"");

    // A template literal keeps a newline and a comma, and does not end at the
    // newline inside it.
    let src = "() => `a,\nb`, x";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Comma,
            TokenType::Ident,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "`a,\nb`");
}

#[test]
fn escaped_quotes_inside_body_do_not_close_the_string() {
    // `\'` does not end the single-quoted string, so the following `)` is still
    // string text and the body runs to the top-level comma.
    let src = "() => 'it\\'s (here)', x";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Comma,
            TokenType::Ident,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "'it\\'s (here)'");

    // The same with a double quote and a backslash escape.
    let src = "() => \"a\\\"b,c\", x";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Comma,
            TokenType::Ident,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "\"a\\\"b,c\"");
}

#[test]
fn inline_block_comment_in_body_is_skipped() {
    // The comment holds parens and a comma; neither affects the depth.
    let src = "() => (a /* ), ] */ + b), x";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Comma,
            TokenType::Ident,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    // A block comment is body text: it is kept in the FUNC lexeme, not split
    // out as a COMMENT token, and it does not break the balance.
    assert_eq!(func_body(src), "(a /* ), ] */ + b)");
}

#[test]
fn line_comment_in_body_ends_the_expression_before_the_newline() {
    // The `,` after the comment on the same line is inside the comment, so the
    // body ends at the newline and the next line lexes normally.
    let src = "() => a // b, )
next";
    assert_eq!(
        kinds(src),
        vec![TokenType::Func, TokenType::Ident, TokenType::Eof,],
        "{src:?}"
    );
    assert_eq!(func_body(src), "a // b, )");
}

#[test]
fn multiline_body_keeps_balanced_parens_across_newlines() {
    // A body that opened a paren does not stop at the newline inside it.
    let src = "() => (1\n + 2), x";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Comma,
            TokenType::Ident,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "(1\n + 2)");
}

#[test]
fn malformed_unclosed_paren_in_body_is_an_l001_rejection() {
    // An unclosed `(` leaves the depth positive at the end of input. The 2.x
    // contract rejects that body as L001 instead of lexing the rest of the
    // unit as body text.
    let src = "() => (1 + 2; x";
    let (code, message) = lex_error(src);
    assert_eq!(code, "L001", "{src:?}");
    assert_eq!(
        message, "Unbalanced delimiter in arrow function body",
        "{src:?}"
    );
}

#[test]
fn malformed_unclosed_string_in_body_is_an_unterminated_string_error() {
    let (code, message) = lex_error("() => 'a, b\nc");
    assert_eq!(code, "L002");
    assert_eq!(
        message, "Unterminated string literal at line 1 col 7",
        "the error points at the opening quote, before the newline"
    );
    // The same message for an unterminated string whose newline comes first.
    let (code, message) = lex_error("() => (\n'a, b");
    assert_eq!(code, "L002");
    assert_eq!(message, "Unterminated string literal at line 2 col 1");
}

#[test]
fn quoted_strings_in_body_reject_bare_breaks_like_top_level_literals() {
    // The body scanner takes the same rule as the top-level literal branch: a
    // bare LF, CR or CRLF inside an ordinary quote ends the literal (L002).
    // The verdict must not depend on whether the literal sits at top level or
    // in an arrow body.
    for literal in [
        "\"a\rb\"",
        "'a\rb'",
        "\"a\r\"",
        "'a\r'",
        "\"a\nb\"",
        "'a\nb'",
        "\"a\r\nb\"",
        "'a\r\nb'",
        "\"a\r\rb\"",
    ] {
        // Top level: L002 at the opening quote, line 1 col 1.
        let top = lex_error(literal);
        assert_eq!(top.0, "L002", "{literal:?} at top level");
        assert_eq!(
            top.1, "Unterminated string literal at line 1 col 1",
            "{literal:?} at top level"
        );
        // Arrow body: the same code, reported at the body's quote (col 7 —
        // `() => ` is six characters).
        let body = lex_error(&format!("() => {literal}, x"));
        assert_eq!(body.0, "L002", "{literal:?} in an arrow body");
        assert_eq!(
            body.1, "Unterminated string literal at line 1 col 7",
            "{literal:?} in an arrow body"
        );
    }
}

#[test]
fn escaped_breaks_in_body_strings_are_line_continuations() {
    // An escaped LF and an escaped CRLF continue the literal, and the raw
    // content stays in the FUNC lexeme — exactly as at top level.
    for (src, body) in [
        ("() => \"a\\\nb\", x", "\"a\\\nb\""),
        ("() => 'a\\\nb', x", "'a\\\nb'"),
        ("() => \"a\\\r\nb\", x", "\"a\\\r\nb\""),
        ("() => 'a\\\r\nb', x", "'a\\\r\nb'"),
    ] {
        assert_eq!(
            kinds(src),
            vec![
                TokenType::Func,
                TokenType::Comma,
                TokenType::Ident,
                TokenType::Eof,
            ],
            "{src:?}"
        );
        assert_eq!(func_body(src), body, "{src:?}");
    }
    // A continued literal resumes on the line after the break: line 2 is
    // `b", x`, so the closing paren, comma and `x` keep their real columns.
    let tokens = lex("() => \"a\\\r\nb\", x").unwrap();
    let comma = tokens
        .iter()
        .find(|t| t.kind == TokenType::Comma)
        .and_then(|t| t.position)
        .expect("comma position");
    assert_eq!((comma.line, comma.column), (2, 3));
    let x = tokens
        .iter()
        .find(|t| t.lexeme == "x")
        .and_then(|t| t.position)
        .expect("x position");
    assert_eq!((x.line, x.column), (2, 5));
}

#[test]
fn template_literal_in_body_still_spans_newlines() {
    // Only ordinary quotes reject breaks; a template literal keeps its LF.
    let src = "() => `a\rb`, x";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Comma,
            TokenType::Ident,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "`a\rb`");
}

#[test]
fn malformed_unclosed_block_comment_in_body_is_an_unterminated_comment_error() {
    let (code, message) = lex_error("() => /* a, b");
    assert_eq!(code, "L003");
    assert_eq!(message, "Unterminated comment at line 1 col 7");
}

#[test]
fn multiline_body_is_not_a_statement_list() {
    // A semicolon at depth 0 ends the body: the following `let` is a separate
    // statement, never part of the FUNC lexeme.
    let src = "() => a; let b = 1";
    assert_eq!(
        kinds(src),
        vec![
            TokenType::Func,
            TokenType::Semicolon,
            TokenType::Let,
            TokenType::Ident,
            TokenType::Equal,
            TokenType::Number,
            TokenType::Eof,
        ],
        "{src:?}"
    );
    assert_eq!(func_body(src), "a");
}
