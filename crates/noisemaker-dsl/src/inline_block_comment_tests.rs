//! Inline `/* ... */` block comments as token separators.
//!
//! A block comment is scanned into a single COMMENT token, so it can never
//! merge the tokens on either side: `search/*c*/synth` lexes as `search`,
//! `/*c*/`, `synth`, never as one lexeme. What the parser then does with that
//! COMMENT token is pinned here for the positions that accept it: around a
//! keyword argument's `:` and around a chain `.`. Positions that only take
//! whitespace (`let/*c*/a`, `search/*c*/synth`) are recorded as they are, not
//! as parity: the reference parser source is not in this checkout, so whether
//! the reference accepts them is not checked.

use crate::lexer::{TokenType, lex};
use crate::parser::{ParseOptions, parse_with_options, parse_with_registry};
use crate::{Registry, Value};

/// The token stream, comments included.
fn tokens(src: &str) -> Vec<(TokenType, String)> {
    lex(src)
        .unwrap_or_else(|err| panic!("{src:?} lexes: {err:?}"))
        .into_iter()
        .map(|t| (t.kind, t.lexeme))
        .collect()
}

/// The token kinds of `src`, comments included.
fn kinds(src: &str) -> Vec<TokenType> {
    tokens(src).into_iter().map(|(kind, _)| kind).collect()
}

/// The parsed program with source coordinates and comment attachments dropped,
/// so the semantic tree of two spellings can be compared directly.
fn tree(src: &str) -> Value {
    let tokens = lex(src).unwrap_or_else(|err| panic!("{src:?} lexes: {err:?}"));
    let mut ast = parse_with_registry(&tokens, &Registry::new())
        .unwrap_or_else(|err| panic!("{src:?} parses: {err:?}"));
    strip(&mut ast);
    ast
}

fn strip(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(strip),
        Value::Object(map) => {
            let dropped: Vec<String> = map
                .keys()
                .filter(|key| {
                    matches!(key.as_str(), "loc" | "location") || key.ends_with("Comments")
                })
                .cloned()
                .collect();
            for key in dropped {
                map.remove(&key);
            }
            map.iter_mut().for_each(|(_, item)| strip(item));
        }
        _ => {}
    }
}

/// The `(code, message)` of a failed parse, if it fails.
fn parse_failure(src: &str) -> Option<(String, String)> {
    let tokens = lex(src).ok()?;
    let err = parse_with_options(&tokens, &Registry::new(), &ParseOptions::default()).err()?;
    let diagnostic = err.diagnostic?;
    Some((diagnostic.code.to_owned(), diagnostic.message.clone()))
}

/// 1. A comment between a keyword and the next identifier, between two
///    numbers and around a `let` binding's `=` keeps those apart; a keyword
///    glued to a name stays one identifier.
#[test]
fn inline_block_comment_separates_adjacent_tokens() {
    assert_eq!(
        tokens("search/*c*/synth"),
        vec![
            (TokenType::Search, "search".to_owned()),
            (TokenType::Comment, "/*c*/".to_owned()),
            (TokenType::Ident, "synth".to_owned()),
            (TokenType::Eof, String::new()),
        ]
    );
    assert_eq!(
        kinds("search synth\nrender(o0) 1/*d*/2"),
        vec![
            TokenType::Search,
            TokenType::Ident,
            TokenType::Render,
            TokenType::LParen,
            TokenType::OutputRef,
            TokenType::RParen,
            TokenType::Number,
            TokenType::Comment,
            TokenType::Number,
            TokenType::Eof,
        ]
    );
    assert_eq!(
        kinds("search synth\nlet/*c*/a/*c*/=/*c*/1"),
        vec![
            TokenType::Search,
            TokenType::Ident,
            TokenType::Let,
            TokenType::Comment,
            TokenType::Ident,
            TokenType::Comment,
            TokenType::Equal,
            TokenType::Comment,
            TokenType::Number,
            TokenType::Eof,
        ]
    );
    assert_eq!(
        tokens("searchs synth"),
        vec![
            (TokenType::Ident, "searchs".to_owned()),
            (TokenType::Ident, "synth".to_owned()),
            (TokenType::Eof, String::new()),
        ]
    );
}

/// 2a. Comments inside a keyword argument, around `:` and the value, parse to
/// the same tree as the plain spelling.
#[test]
fn block_comments_in_keyword_arguments_match_whitespace() {
    let plain = "search synth\nlet n = noise(scale: 2)\nrender(o0)";
    for commented in [
        "search synth\nlet n = noise(scale/*c*/: 2)\nrender(o0)",
        "search synth\nlet n = noise(scale:/*c*/2)\nrender(o0)",
        "search synth\nlet n = noise(/*c*/scale/*c*/:/*c*/2/*c*/)\nrender(o0)",
        "search synth\nlet n = noise(scale:/*c*/2/*c*/,)\nrender(o0)",
    ] {
        assert_eq!(tree(plain), tree(commented), "{commented:?}");
    }
    let json = tree(plain).to_json().unwrap();
    assert!(json.contains("\"name\":\"noise\""), "{json}");
    assert!(json.contains("\"scale\""), "{json}");
    assert!(json.contains("\"value\":2"), "{json}");
}

/// 2b. Comments on both sides of a chain `.` parse to the same tree as
/// `noise() . write(o0)`, single and multi-step.
#[test]
fn block_comments_around_chain_dot_match_whitespace() {
    assert_eq!(
        tree("search synth\nnoise() . write(o0)"),
        tree("search synth\nnoise()/*c*/./*c*/write(o0)")
    );
    assert_eq!(
        tree("search synth\nnoise() . bloom() . write(o0)"),
        tree("search synth\nnoise()/*c*/./*c*/bloom()/*c*/./*c*/write(o0)")
    );
    let json = tree("search synth\nnoise()/*c*/./*c*/write(o0)")
        .to_json()
        .unwrap();
    assert!(json.contains("\"write\""), "{json}");
}

/// 2c. The comment-separated spelling compiles, and to the same program.
#[test]
fn block_comments_compile_like_whitespace() {
    let registry = Registry::new();
    let plain = crate::compile(
        "search synth\nnoise(scale: 2) . write(o0)\nrender(o0)",
        &registry,
    )
    .expect("plain compiles");
    let commented = crate::compile(
        "search synth\nnoise(/*c*/scale/*c*/:/*c*/2/*c*/)/*c*/./*c*/write(o0)\nrender(o0)",
        &registry,
    )
    .expect("commented compiles");
    // Diagnostics carry a source column, which the comments shift; everything
    // else must match.
    let (mut plain, mut commented) = (plain, commented);
    strip(&mut plain);
    strip(&mut commented);
    assert_eq!(plain, commented);
}

/// 3a. `/* a /* b */` closes at the first `*/`; the remainder is ordinary
/// source. `/*/` inside a comment does not close it.
#[test]
fn block_comment_closes_at_first_terminator() {
    assert_eq!(
        tokens("search/* a /* b */synth"),
        vec![
            (TokenType::Search, "search".to_owned()),
            (TokenType::Comment, "/* a /* b */".to_owned()),
            (TokenType::Ident, "synth".to_owned()),
            (TokenType::Eof, String::new()),
        ]
    );
    assert_eq!(
        tokens("search/* /* */synth"),
        vec![
            (TokenType::Search, "search".to_owned()),
            (TokenType::Comment, "/* /* */".to_owned()),
            (TokenType::Ident, "synth".to_owned()),
            (TokenType::Eof, String::new()),
        ]
    );
}

/// 3b. A stray `*/` outside a comment is not a comment: it lexes as `*` then
/// `/`, and the parse fails at the `*` with the same code and message every run.
#[test]
fn stray_close_terminator_is_a_deterministic_failure() {
    let got = tokens("search synth\n*/");
    assert_eq!(got[2], (TokenType::Star, "*".to_owned()));
    assert_eq!(got[3], (TokenType::Slash, "/".to_owned()));
    let expected = Some((
        "P001".to_owned(),
        "Expected identifier at line 2 col 1".to_owned(),
    ));
    assert_eq!(parse_failure("search synth\n*/\nrender(o0)"), expected);
    assert_eq!(
        parse_failure("search synth\n*/\nrender(o0)"),
        expected.clone()
    );
    assert_eq!(parse_failure("search synth\n1 */ 2\nrender(o0)"), expected);
}

/// 2d. `write()`'s trailing `_id` argument and `write3d()`'s argument list take
/// inline comments in the same positions as whitespace, around the comma, the
/// `:` and the value.
#[test]
fn block_comments_in_write_arguments_match_whitespace() {
    for (plain, commented) in [
        (
            "search synth\nread(o0).write(o0, _id: \"q\")",
            "search synth\nread(o0).write(o0/*c*/,/*c*/_id/*c*/:/*c*/\"q\"/*c*/)",
        ),
        (
            "search synth\nread(o0).write3d(o0, geo0, _id: \"q\")",
            "search synth\nread(o0).write3d(o0/*c*/,/*c*/geo0/*c*/,/*c*/_id/*c*/:/*c*/\"q\"/*c*/)",
        ),
    ] {
        assert_eq!(tree(plain), tree(commented), "{commented:?}");
    }
    let json = tree("search synth\nread(o0).write(o0, _id/*c*/:/*c*/\"q\")")
        .to_json()
        .unwrap();
    assert!(json.contains("\"_id\""), "{json}");
    assert!(json.contains("\"value\":\"q\""), "{json}");
}

/// 2e. `subchain()` keyword and positional arguments take the same inline
/// comments, in default and in strict mode.
#[test]
fn block_comments_in_subchain_arguments_match_whitespace() {
    for (plain, commented) in [
        (
            "search synth\nread(o0).subchain(name: \"x\", id: \"y\") { .blur() }",
            "search synth\nread(o0).subchain(/*c*/name/*c*/:/*c*/\"x\"/*c*/,/*c*/id/*c*/:/*c*/\"y\"/*c*/) { .blur() }",
        ),
        (
            "search synth\nread(o0).subchain(\"x\") { .blur() }",
            "search synth\nread(o0).subchain(/*c*/\"x\"/*c*/) { .blur() }",
        ),
    ] {
        assert_eq!(tree(plain), tree(commented), "{commented:?}");
    }
    let src = "search synth\nread(o0).subchain(name/*c*/:/*c*/\"x\") { .blur() }";
    let tokens = lex(src).unwrap();
    let mut ast = parse_with_options(
        &tokens,
        &Registry::new(),
        &ParseOptions::strict_subchain_arguments(),
    )
    .unwrap_or_else(|err| panic!("{src:?} parses strictly: {err:?}"));
    strip(&mut ast);
    let json = ast.to_json().unwrap();
    assert!(json.contains("\"name\":\"x\""), "{json}");
}
