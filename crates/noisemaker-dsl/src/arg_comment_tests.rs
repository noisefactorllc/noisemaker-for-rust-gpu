//! Comments inside an argument list and comments that end the file.
//!
//! The 2.x lexer emits comments as COMMENT tokens, so the parser has to skip
//! them where an argument, a comma or the closing `)` is expected, and the
//! lexer has to end a comment at EOF without a trailing newline. These tests
//! pin that behaviour for both comment spellings, for the EOF cases (no final
//! newline) and for `//` / `/*` text quoted inside string literals.

use crate::lexer::{self, TokenType};
use crate::parser;
use crate::{Registry, Value};

/// `(kind, lexeme)` pairs, comments included.
fn tokens(src: &str) -> Vec<(TokenType, String)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .map(|t| (t.kind, t.lexeme))
        .collect()
}

/// `(lexeme, line, col)`, comments included, from the scanner fields.
fn places(src: &str) -> Vec<(String, f64, f64)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .map(|t| (t.lexeme, t.line.expect("line"), t.col.expect("col")))
        .collect()
}

/// Parse without validation, so only the grammar is under test.
fn program(src: &str) -> Value {
    let lexed = lexer::lex(src).unwrap_or_else(|err| panic!("lex failed for {src:?}: {err:?}"));
    parser::parse(&lexed).unwrap_or_else(|err| panic!("parse failed for {src:?}: {err:?}"))
}

/// The first chain statement's first call node (`plans[0].chain[0]`).
fn first_call(src: &str) -> Value {
    let parsed = program(src);
    let chain = parsed.get("plans").at(0).get("chain").clone();
    assert!(chain.is_truthy(), "no plan chain in {src:?}");
    chain.at(0).clone()
}

#[test]
fn line_comments_between_arguments_keep_the_argument_list_intact() {
    // One `//` before the first positional argument, one after the comma, and
    // one before the closing `)`.
    let src = "\
search synth
noise( // before first
  1, // after first
  2 // before close
).write(o0)
render(o0)";
    let call = first_call(src);
    assert_eq!(call.get("name").as_str(), Some("noise"), "{src:?}");
    let args = call.get("args");
    assert_eq!(args.as_array().map(Vec::len), Some(2), "{src:?}");
    assert_eq!(args.at(0).get("value").as_f64(), Some(1.0));
    assert_eq!(args.at(1).get("value").as_f64(), Some(2.0), "{src:?}");
    // The comments are still COMMENT tokens, in source order, between the
    // tokens they preceded -- nothing is swallowed and nothing is lost.
    assert_eq!(
        tokens(src),
        [
            (TokenType::Search, "search".to_owned()),
            (TokenType::Ident, "synth".to_owned()),
            (TokenType::Ident, "noise".to_owned()),
            (TokenType::LParen, "(".to_owned()),
            (TokenType::Comment, "// before first".to_owned()),
            (TokenType::Number, "1".to_owned()),
            (TokenType::Comma, ",".to_owned()),
            (TokenType::Comment, "// after first".to_owned()),
            (TokenType::Number, "2".to_owned()),
            (TokenType::Comment, "// before close".to_owned()),
            (TokenType::RParen, ")".to_owned()),
            (TokenType::Dot, ".".to_owned()),
            (TokenType::Write, "write".to_owned()),
            (TokenType::LParen, "(".to_owned()),
            (TokenType::OutputRef, "o0".to_owned()),
            (TokenType::RParen, ")".to_owned()),
            (TokenType::Render, "render".to_owned()),
            (TokenType::LParen, "(".to_owned()),
            (TokenType::OutputRef, "o0".to_owned()),
            (TokenType::RParen, ")".to_owned()),
            (TokenType::Eof, String::new()),
        ]
    );
    // Line/column tracking crosses the comment lines exactly once each.
    assert_eq!(
        places(src),
        [
            ("search".to_owned(), 1.0, 1.0),
            ("synth".to_owned(), 1.0, 8.0),
            ("noise".to_owned(), 2.0, 1.0),
            ("(".to_owned(), 2.0, 6.0),
            ("// before first".to_owned(), 2.0, 8.0),
            ("1".to_owned(), 3.0, 3.0),
            (",".to_owned(), 3.0, 4.0),
            ("// after first".to_owned(), 3.0, 6.0),
            ("2".to_owned(), 4.0, 3.0),
            ("// before close".to_owned(), 4.0, 5.0),
            (")".to_owned(), 5.0, 1.0),
            (".".to_owned(), 5.0, 2.0),
            ("write".to_owned(), 5.0, 3.0),
            ("(".to_owned(), 5.0, 8.0),
            ("o0".to_owned(), 5.0, 9.0),
            (")".to_owned(), 5.0, 11.0),
            ("render".to_owned(), 6.0, 1.0),
            ("(".to_owned(), 6.0, 7.0),
            ("o0".to_owned(), 6.0, 8.0),
            (")".to_owned(), 6.0, 10.0),
            // No trailing newline: EOF sits where the last token ended.
            (String::new(), 6.0, 11.0),
        ]
    );
}

#[test]
fn line_comments_between_named_arguments_keep_the_kwarg_list_intact() {
    // Keyword arguments only: `noise` rejects mixing them with positional
    // ones, so the comment tolerance is checked on a legal call.
    let src = "search synth\nnoise(seed: /* one */ 1, // two\n  type: 2 /* three */)\nrender(o0)";
    let call = first_call(src);
    assert_eq!(call.get("name").as_str(), Some("noise"), "{src:?}");
    assert_eq!(
        call.get("kwargs").get("seed").get("value").as_f64(),
        Some(1.0)
    );
    assert_eq!(
        call.get("kwargs").get("type").get("value").as_f64(),
        Some(2.0),
        "{src:?}"
    );
    // The multi-line gap is tracked: `type` opens line 3.
    let ty = places(src)
        .into_iter()
        .find(|(lexeme, _, _)| lexeme == "type")
        .expect("type token");
    assert_eq!(ty, ("type".to_owned(), 3.0, 3.0));
}

#[test]
fn block_comments_between_arguments_keep_the_argument_list_intact() {
    let src = "search synth\nnoise(/* a */ 1, /* b\nc */ 2 /* d */)\nrender(o0)";
    let call = first_call(src);
    assert_eq!(call.get("name").as_str(), Some("noise"), "{src:?}");
    let args = call.get("args");
    assert_eq!(args.as_array().map(Vec::len), Some(2), "{src:?}");
    assert_eq!(args.at(0).get("value").as_f64(), Some(1.0));
    assert_eq!(args.at(1).get("value").as_f64(), Some(2.0), "{src:?}");
    // The multi-line block comment is one token starting on line 2 and the
    // argument that follows it starts on line 3.
    let second = places(src)
        .into_iter()
        .filter(|(lexeme, _, _)| lexeme == "2")
        .next()
        .expect("second argument");
    assert_eq!(second, ("2".to_owned(), 3.0, 6.0));
    // Dropping the comments leaves the same code tokens as the tight spelling.
    let code = |src: &str| {
        tokens(src)
            .into_iter()
            .filter(|(kind, _)| *kind != TokenType::Comment)
            .collect::<Vec<_>>()
    };
    assert_eq!(code(src), code("search synth\nnoise( 1, 2)\nrender(o0)"));
}

#[test]
fn line_comment_at_eof_without_newline_ends_at_eof_and_keeps_the_program() {
    // No trailing newline after the comment.
    let src = "search synth\nnoise(seed: 1).write(o0)\n// tail";
    assert!(!src.ends_with('\n'));
    assert_eq!(
        tokens(src).into_iter().rev().take(3).collect::<Vec<_>>(),
        [
            (TokenType::Eof, String::new()),
            (TokenType::Comment, "// tail".to_owned()),
            (TokenType::RParen, ")".to_owned()),
        ]
    );
    // EOF sits one column past the comment, on the comment's line.
    let last = places(src).pop().expect("tokens");
    assert_eq!(last, (String::new(), 3.0, 8.0));
    let parsed = program(src);
    assert_eq!(
        parsed.get("trailingComments").as_array().map(Vec::len),
        Some(1),
        "{src:?}"
    );
    assert_eq!(
        parsed.get("trailingComments").at(0).as_str(),
        Some("// tail")
    );
    // The statement before the comment survived.
    assert_eq!(
        parsed.get("plans").as_array().map(Vec::len),
        Some(1),
        "{src:?}"
    );
}

#[test]
fn block_comment_at_eof_without_newline_ends_at_eof() {
    let src = "search synth\nnoise(seed: 1).write(o0)\n/* tail */";
    assert!(!src.ends_with('\n'));
    assert_eq!(
        tokens(src).into_iter().rev().take(2).collect::<Vec<_>>(),
        [
            (TokenType::Eof, String::new()),
            (TokenType::Comment, "/* tail */".to_owned()),
        ]
    );
    let last = places(src).pop().expect("tokens");
    assert_eq!(last, (String::new(), 3.0, 11.0));
    let parsed = program(src);
    assert_eq!(
        parsed.get("trailingComments").at(0).as_str(),
        Some("/* tail */")
    );
    assert_eq!(parsed.get("plans").as_array().map(Vec::len), Some(1));
}

#[test]
fn unterminated_block_comment_at_eof_reports_the_opening_coordinates() {
    // No trailing newline: the error names the opening `/*`, not EOF.
    for (src, line, column) in [
        ("search synth\nnoise() /* open", 2.0, 9.0),
        ("search synth\nnoise() /*", 2.0, 9.0),
        ("search synth\n/* open", 2.0, 1.0),
    ] {
        let err = lexer::lex_with_diagnostics(src).expect_err("unterminated comment");
        let diagnostic = err.diagnostic.as_ref().expect("diagnostic");
        assert_eq!(diagnostic.code, "L003", "{src:?}");
        assert_eq!(
            diagnostic.message,
            format!("Unterminated comment at line {line} col {column}"),
            "{src:?}"
        );
        assert_eq!(
            diagnostic.location.as_ref().map(|l| (l.line, l.column)),
            Some((line, column)),
            "{src:?}"
        );
        assert_eq!(
            err.error.to_string(),
            format!("SyntaxError: Unterminated comment at line {line} col {column}"),
            "{src:?}"
        );
    }
}

#[test]
fn comment_markers_inside_string_literals_are_literal_text() {
    // `//` and `/*` inside a double-quoted, a single-quoted and a
    // triple-quoted string: one STRING token each, no COMMENT token.
    let src = "search synth\nnoise(_id: \"a // b /* c */\")\nrender(o0)";
    let lexed = lexer::lex(src).expect("lex");
    assert!(
        lexed.iter().all(|t| t.kind != TokenType::Comment),
        "comment marker inside a string became a comment: {lexed:?}"
    );
    let strings: Vec<&str> = lexed
        .iter()
        .filter(|t| t.kind == TokenType::String)
        .map(|t| t.lexeme.as_str())
        .collect();
    assert_eq!(strings, ["a // b /* c */"]);
    assert_eq!(
        first_call(src)
            .get("kwargs")
            .get("_id")
            .get("value")
            .as_str(),
        Some("a // b /* c */")
    );

    for (src, want) in [
        ("x('// not /* a comment')", "// not /* a comment"),
        (
            "x(\"\"\"line // one\nblock /* two */\"\"\")",
            "line // one\nblock /* two */",
        ),
    ] {
        let lexed = lexer::lex(src).expect("lex");
        assert!(
            lexed.iter().all(|t| t.kind != TokenType::Comment),
            "{src:?}: comment marker inside a string became a comment: {lexed:?}"
        );
        let strings: Vec<&str> = lexed
            .iter()
            .filter(|t| t.kind == TokenType::String)
            .map(|t| t.lexeme.as_str())
            .collect();
        assert_eq!(strings, [want], "{src:?}");
    }

    // A real comment after a string still tokenizes as a COMMENT: the string
    // scanner stops at the closing quote.
    let lexed = lexer::lex("x(\"// s\") // c").expect("lex");
    let comments: Vec<&str> = lexed
        .iter()
        .filter(|t| t.kind == TokenType::Comment)
        .map(|t| t.lexeme.as_str())
        .collect();
    assert_eq!(comments, ["// c"]);
}

#[test]
fn comment_only_and_trailing_comma_argument_lists_parse() {
    // A comment as the entire argument list: an empty list, not an empty arg,
    // with no positional args and no bound keyword.
    for src in [
        "search synth\nnoise(// nothing\n).write(o0)\nrender(o0)",
        "search synth\nnoise(// nothing\n)",
    ] {
        let call = first_call(src);
        assert_eq!(call.get("name").as_str(), Some("noise"), "{src:?}");
        assert_eq!(
            call.get("args").as_array().map(Vec::len).unwrap_or(0),
            0,
            "positional args for {src:?}"
        );
        assert!(
            call.get("kwargs").get("seed").is_undefined(),
            "keyword bound for {src:?}"
        );
    }
    // A trailing comma before the comment is a separator, not an argument, and
    // the keyword already bound stays bound.
    for src in [
        "search synth\nnoise(seed: 1, // trailing comma\n).write(o0)\nrender(o0)",
        "search synth\nnoise(seed: 1, /* trailing comma */\n)",
    ] {
        let call = first_call(src);
        assert_eq!(
            call.get("kwargs").get("seed").get("value").as_f64(),
            Some(1.0),
            "{src:?}"
        );
        assert_eq!(
            call.get("args").as_array().map(Vec::len).unwrap_or(0),
            0,
            "positional args for {src:?}"
        );
    }
    // And a positional argument before the trailing comma survives.
    let call = first_call("search synth\nnoise(1, /* trailing comma */\n)");
    assert_eq!(call.get("args").as_array().map(Vec::len), Some(1));
    assert_eq!(call.get("args").at(0).get("value").as_f64(), Some(1.0));
    // `noise(1, // c\n)` keeps the one real argument.
    let call = first_call("search synth\nnoise(1, // trailing comma\n)");
    assert_eq!(call.get("args").as_array().map(Vec::len), Some(1));
    assert_eq!(call.get("args").at(0).get("value").as_f64(), Some(1.0));
}

#[test]
fn comment_abutting_the_last_token_at_eof_keeps_that_token() {
    // No space and no newline between `)` and the comment: the comment starts
    // where the `)` ended, and the `)` is not swallowed.
    let src = "search synth\nnoise(seed: 1).write(o0)// tail";
    assert!(!src.ends_with('\n'));
    assert_eq!(
        tokens(src).into_iter().rev().take(2).collect::<Vec<_>>(),
        [
            (TokenType::Eof, String::new()),
            (TokenType::Comment, "// tail".to_owned()),
        ]
    );
    let comment = places(src)
        .into_iter()
        .find(|(lexeme, _, _)| lexeme == "// tail")
        .expect("comment token");
    assert_eq!(comment, ("// tail".to_owned(), 2.0, 25.0));
    // EOF is the column just past the comment on the same line.
    assert_eq!(places(src).pop().expect("eof"), (String::new(), 2.0, 32.0));
    let parsed = program(src);
    assert_eq!(
        parsed.get("trailingComments").at(0).as_str(),
        Some("// tail")
    );
    assert_eq!(parsed.get("plans").as_array().map(Vec::len), Some(1));
    // Same for a block comment and for a final string-literal argument: the
    // token before the comment is still emitted.
    let src = "search synth\nnoise(_id: \"x/*y*/z\")/* tail */";
    assert!(!src.ends_with('\n'));
    let strings: Vec<String> = tokens(src)
        .into_iter()
        .filter(|(kind, _)| *kind == TokenType::String)
        .map(|(_, lexeme)| lexeme)
        .collect();
    assert_eq!(strings, ["x/*y*/z"]);
    assert_eq!(
        tokens(src).into_iter().rev().take(2).collect::<Vec<_>>(),
        [
            (TokenType::Eof, String::new()),
            (TokenType::Comment, "/* tail */".to_owned()),
        ]
    );
    assert_eq!(
        program(src).get("trailingComments").at(0).as_str(),
        Some("/* tail */")
    );
}

#[test]
fn catalog_registry_compiles_comment_laden_argument_lists() {
    // The full stage-1 pipeline, so validation sees the same argument list.
    let src = "\
search synth
noise( // lead
  seed: 1, // mid
  type: 2 // trail
).write(o0)
render(o0) // eof comment";
    assert!(!src.ends_with('\n'));
    let stage1 = crate::compile(src, &Registry::with_catalog())
        .unwrap_or_else(|err| panic!("compile failed for {src:?}: {err:?}"));
    assert_eq!(
        stage1.get("diagnostics").as_array().map(Vec::len),
        Some(0),
        "diagnostics for {src:?}"
    );
    assert_eq!(stage1.get("plans").as_array().map(Vec::len), Some(1));
}
