//! Whitespace-only/empty programs and `;` statement separators.
//!
//! The reference lexer (`shaders/src/lang/lexer.js`) skips whitespace without
//! producing tokens and emits a single `EOF`; its parser (`lang/parser.js`)
//! skips `SEMICOLON` tokens between and after statements, and still requires a
//! `search` directive (P004). These tests pin that contract for the Rust port:
//! empty/blank/comment-only sources lex to `EOF` alone and fail parsing only
//! with P004, semicolons never create or split statements, `;` inside string
//! literals and comments stays literal text, and line/column spans are not
//! shifted by blank lines, comment lines or semicolons.

use noisemaker_dsl::lexer::{self, TokenType};
use noisemaker_dsl::{Registry, Value, compile, parser, unparser};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn parse_err(src: &str) -> (String, String) {
    let tokens = lexer::lex(src).expect("lex should succeed");
    let err = parser::parse_with_options(&tokens, &registry(), &parser::ParseOptions::default())
        .expect_err("expected a parse error");
    let diagnostic = err.diagnostic.expect("structured diagnostic");
    (diagnostic.code.to_owned(), diagnostic.message)
}

/// Lexer coordinates (`line`/`col`), including the `EOF` token.
fn places(src: &str) -> Vec<(String, f64, f64)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .map(|t| (t.lexeme, t.line.expect("line"), t.col.expect("col")))
        .collect()
}

/// Offset-derived coordinates (`position`), for agreement with `places`.
fn positions(src: &str) -> Vec<(String, f64, f64)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .map(|t| {
            let p = t.position.expect("position");
            (t.lexeme, p.line as f64, p.column as f64)
        })
        .collect()
}

/// Code tokens (comments and the `EOF` sentinel dropped).
fn code_tokens(src: &str) -> Vec<(TokenType, String)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .filter(|t| t.kind != TokenType::Comment && t.kind != TokenType::Eof)
        .map(|t| (t.kind, t.lexeme))
        .collect()
}

/// The compiled stage-1 program's `plans`, as the unparsed text.
fn unparsed(src: &str) -> String {
    let registry = registry();
    let compiled = compile(src, &registry).unwrap_or_else(|err| panic!("{src:?}: {err}"));
    assert_eq!(
        compiled.get("diagnostics").as_array().map(Vec::len),
        Some(0),
        "{src:?}"
    );
    unparser::unparse(
        &compiled,
        &Value::Null,
        &unparser::UnparseOptions::default(),
        &registry,
    )
    .unwrap_or_else(|err| panic!("{src:?}: {err}"))
}

fn plan_count(src: &str) -> usize {
    let compiled = compile(src, &registry()).unwrap_or_else(|err| panic!("{src:?}: {err}"));
    compiled
        .get("plans")
        .as_array()
        .unwrap_or_else(|| panic!("no plans for {src:?}"))
        .len()
}

#[test]
fn empty_and_blank_programs_lex_to_eof_and_fail_only_on_missing_search() {
    // `""`, whitespace-only and newline-only sources: one `EOF` token, no
    // lexer error. The EOF position counts LFs as lines and every other
    // character (including a lone CR) as one column.
    for (src, line, col) in [
        ("", 1.0, 1.0),
        ("   \t\n\r\n  ", 3.0, 3.0),
        ("\n\n\n", 4.0, 1.0),
        (" \t \r\n \n ", 3.0, 2.0),
    ] {
        let tokens = lexer::lex(src).unwrap_or_else(|err| panic!("{src:?}: {err}"));
        assert_eq!(tokens.len(), 1, "{src:?} produced {:?}", tokens);
        assert_eq!(tokens[0].kind, TokenType::Eof, "{src:?}");
        assert_eq!(tokens[0].lexeme, "", "{src:?}");
        assert_eq!(
            (tokens[0].line, tokens[0].col),
            (Some(line), Some(col)),
            "{src:?}"
        );
        // No statements, so the parser's only complaint is the missing search.
        let (code, message) = parse_err(src);
        assert_eq!(code, "P004", "{src:?}");
        assert!(
            message.contains("Missing required 'search' directive"),
            "{src:?}: {message:?}"
        );
        // `compile()` surfaces the same diagnostic instead of panicking.
        let err = compile(src, &registry()).expect_err("compile should fail");
        assert!(
            format!("{err}").contains("Missing required 'search' directive"),
            "{src:?}: {err}"
        );
    }
}

#[test]
fn comment_only_programs_lex_comments_and_fail_only_on_missing_search() {
    // (source, bare `;` separators outside the comments)
    for (src, expected_semis) in [
        ("// only", 0usize),
        ("/* block */", 0),
        ("// only\n/* block */", 0),
        ("  // indented\r\n/* multi\nline; */\n", 0),
        ("/* a;b */ ; // c", 1),
        (";;// c\n;", 3),
    ] {
        let tokens = lexer::lex(src).unwrap_or_else(|err| panic!("{src:?}: {err}"));
        let comments = tokens
            .iter()
            .filter(|t| t.kind == TokenType::Comment)
            .count();
        assert!(comments >= 1, "{src:?} lost its comments: {tokens:?}");
        assert!(
            tokens.iter().all(|t| matches!(
                t.kind,
                TokenType::Comment | TokenType::Semicolon | TokenType::Eof
            )),
            "{src:?} produced {:?}",
            tokens
                .iter()
                .map(|t| (t.kind, &t.lexeme))
                .collect::<Vec<_>>()
        );
        // A `;` inside a comment is comment text: it yields no token, and the
        // bare separators outside the comments are the only code tokens.
        assert_eq!(
            code_tokens(src),
            vec![(TokenType::Semicolon, ";".to_owned()); expected_semis],
            "{src:?}"
        );

        let (code, _) = parse_err(src);
        assert_eq!(code, "P004", "{src:?}");
    }
}

#[test]
fn semicolons_separate_statements_without_creating_or_splitting_them() {
    // Newline-separated (canonical form) versus the same program spelled with
    // separating, leading, trailing and consecutive semicolons.
    let newlines = "search synth\nnoise().write(o0)\nnoise().write(o1)\nrender(o0)\n";
    let semicolons =
        ";;search synth;;\nnoise().write(o0);;\n;noise().write(o1);\nrender(o0);;;\n;;\n";
    assert_eq!(plan_count(newlines), 2);
    assert_eq!(plan_count(semicolons), 2);
    assert_eq!(unparsed(semicolons), unparsed(newlines));

    // Semicolons are not tokens of their own once the parser is done: dropping
    // the `SEMICOLON` tokens leaves identical code tokens for both spellings.
    let code = |src: &str| -> Vec<(TokenType, String)> {
        code_tokens(src)
            .into_iter()
            .filter(|(kind, _)| *kind != TokenType::Semicolon)
            .collect()
    };
    assert_eq!(code(semicolons), code(newlines));

    // Semicolons on one line separate statements exactly like newlines do.
    let inline = "search synth; noise().write(o0); render(o0)";
    assert_eq!(plan_count(inline), 1);
    assert_eq!(
        unparsed(inline),
        unparsed("search synth\nnoise().write(o0)\nrender(o0)\n")
    );

    // Only semicolons (no newlines at all) still yield the two statements;
    // `render` stays last and the trailing `;;;` is skipped, not an error.
    let all_semis = "search synth; noise().write(o0); ; noise().write(o1); render(o0); ;";
    assert_eq!(plan_count(all_semis), 2);
    assert_eq!(unparsed(all_semis), unparsed(newlines));

    // A semicolon-only program has no statements: still P004.
    let (code, _) = parse_err(";;;");
    assert_eq!(code, "P004");
    assert_eq!(lexer::lex(";;;").expect("lex").len(), 4);
}

#[test]
fn semicolons_inside_string_literals_and_comments_stay_literal() {
    // A one-line string keeps `;` as content: one STRING token, zero separators.
    let tokens = lexer::lex("let s = \"a;b\"").expect("lex");
    let strings: Vec<&str> = tokens
        .iter()
        .filter(|t| t.kind == TokenType::String)
        .map(|t| t.lexeme.as_str())
        .collect();
    assert_eq!(strings, ["a;b"]);
    assert!(
        tokens.iter().all(|t| t.kind != TokenType::Semicolon),
        "{tokens:?}"
    );

    // Escaped quotes do not end the string early, so the `;` stays inside.
    let tokens = lexer::lex("let s = \"a\\\";b\"").expect("lex");
    assert_eq!(
        tokens
            .iter()
            .filter(|t| t.kind == TokenType::String)
            .map(|t| t.lexeme.as_str())
            .collect::<Vec<_>>(),
        ["a\\\";b"]
    );
    assert!(
        tokens.iter().all(|t| t.kind != TokenType::Semicolon),
        "{tokens:?}"
    );

    // Triple-quoted strings carry `;` across lines as content, never as
    // statement separators; the AST still has one assignment and one chain.
    let src = "search synth\nlet t = \"\"\"a;b\nc;d\"\"\"\nnoise().write(o0)\nrender(o0)\n";
    let tokens = lexer::lex(src).expect("lex");
    let strings: Vec<&str> = tokens
        .iter()
        .filter(|t| t.kind == TokenType::String)
        .map(|t| t.lexeme.as_str())
        .collect();
    assert_eq!(strings, ["a;b\nc;d"]);
    assert!(
        tokens.iter().all(|t| t.kind != TokenType::Semicolon),
        "{tokens:?}"
    );
    assert_eq!(plan_count(src), 1);
    assert!(
        unparsed(src).contains("\"\"\"a;b\nc;d\"\"\""),
        "{:?}",
        unparsed(src)
    );

    // A line comment's `;` is comment text: it is stripped, not lexed.
    let tokens = lexer::lex("// a;b\nnoise()").expect("lex");
    assert_eq!(
        tokens
            .iter()
            .map(|t| (t.kind, t.lexeme.as_str()))
            .collect::<Vec<_>>(),
        [
            (TokenType::Comment, "// a;b"),
            (TokenType::Ident, "noise"),
            (TokenType::LParen, "("),
            (TokenType::RParen, ")"),
            (TokenType::Eof, ""),
        ]
    );
}

#[test]
fn spans_stay_accurate_after_blank_comment_and_semicolon_lines() {
    // Two blank lines, a comment line and a semicolon line precede `search`;
    // the statements' coordinates must still be their real source positions.
    let src = "\n\n// c\n;\nsearch synth\n\n noise().write(o0)\nrender(o0)\n";
    let want: Vec<(String, f64, f64)> = [
        ("// c", 3.0, 1.0),
        (";", 4.0, 1.0),
        ("search", 5.0, 1.0),
        ("synth", 5.0, 8.0),
        ("noise", 7.0, 2.0),
        ("(", 7.0, 7.0),
        (")", 7.0, 8.0),
        (".", 7.0, 9.0),
        ("write", 7.0, 10.0),
        ("(", 7.0, 15.0),
        ("o0", 7.0, 16.0),
        (")", 7.0, 18.0),
        ("render", 8.0, 1.0),
        ("(", 8.0, 7.0),
        ("o0", 8.0, 8.0),
        (")", 8.0, 10.0),
        ("", 9.0, 1.0),
    ]
    .iter()
    .map(|(l, line, col)| ((*l).to_owned(), *line, *col))
    .collect();
    assert_eq!(places(src), want);
    // The offset-derived coordinates agree with the scanner's own bookkeeping.
    assert_eq!(positions(src), places(src));

    // Consecutive semicolons each get their own column on one line.
    assert_eq!(
        places("search synth;;;\n"),
        [
            ("search".to_owned(), 1.0, 1.0),
            ("synth".to_owned(), 1.0, 8.0),
            (";".to_owned(), 1.0, 13.0),
            (";".to_owned(), 1.0, 14.0),
            (";".to_owned(), 1.0, 15.0),
            (String::new(), 2.0, 1.0),
        ]
    );
    // A semicolon between statements does not move the next statement's span.
    assert_eq!(
        places("noise().write(o0);noise()"),
        [
            ("noise".to_owned(), 1.0, 1.0),
            ("(".to_owned(), 1.0, 6.0),
            (")".to_owned(), 1.0, 7.0),
            (".".to_owned(), 1.0, 8.0),
            ("write".to_owned(), 1.0, 9.0),
            ("(".to_owned(), 1.0, 14.0),
            ("o0".to_owned(), 1.0, 15.0),
            (")".to_owned(), 1.0, 17.0),
            (";".to_owned(), 1.0, 18.0),
            ("noise".to_owned(), 1.0, 19.0),
            ("(".to_owned(), 1.0, 24.0),
            (")".to_owned(), 1.0, 25.0),
            (String::new(), 1.0, 26.0),
        ]
    );
}
