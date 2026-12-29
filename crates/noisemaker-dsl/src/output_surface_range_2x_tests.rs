//! The `o0`-`o7` output-surface range in the stable 2.x DSL.
//!
//! Parity with the reference scanner (`shaders/src/lang/lexer.js`): a bare
//! output reference is valid only for the eight surfaces `o0`-`o7`, and every
//! other index is `L004` at the reference's own first character. The range
//! check applies to read, write and render alike, is skipped for a member
//! segment after `.`, and never applies to the non-output reference families.

use crate::Registry;
use crate::compile;
use crate::lexer::{DiagnosticError, TokenType, lex, lex_with_diagnostics};
use crate::value::Value;

fn registry() -> Registry {
    Registry::with_catalog()
}

fn lex_ok(src: &str) {
    lex(src).unwrap_or_else(|err| panic!("lexing {src:?} failed: {err:?}"));
}

/// `(code, stage, message, (line, column))` of a diagnostic error.
fn failure(err: &DiagnosticError) -> (String, String, String, (f64, f64)) {
    let diagnostic = err.diagnostic.as_deref().expect("a structured diagnostic");
    let location = diagnostic.location.expect("a location");
    (
        diagnostic.code.to_owned(),
        diagnostic.stage.to_owned(),
        diagnostic.message.clone(),
        (location.line, location.column),
    )
}

/// `(type, lexeme)` of every token except the `EOF` sentinel.
fn kinds(src: &str) -> Vec<(TokenType, String)> {
    lex(src)
        .unwrap_or_else(|err| panic!("lexing {src:?} failed: {err:?}"))
        .into_iter()
        .filter(|t| t.kind != TokenType::Eof)
        .map(|t| (t.kind, t.lexeme))
        .collect()
}

/// `(code, message)` of every diagnostic `compile()` reports.
fn diagnostics(program: &Value) -> Vec<(String, String)> {
    program
        .get("diagnostics")
        .as_array()
        .map(|list| list.to_vec())
        .unwrap_or_default()
        .iter()
        .map(|d| {
            (
                d.get("code").as_str().unwrap_or_default().to_owned(),
                d.get("message").as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

/// The boundary surfaces `o0` and `o7` survive read, write and render, both as
/// references and as compiled targets.
#[test]
fn boundary_surfaces_compile_through_read_write_render() {
    let src = "search synth\nread(o0).write(o7)\nrender(o7)\n";
    lex_ok(src);
    assert_eq!(
        kinds("o0 o7"),
        vec![
            (TokenType::OutputRef, "o0".to_owned()),
            (TokenType::OutputRef, "o7".to_owned()),
        ]
    );
    let program = compile(src, &registry()).expect("o0/o7 are valid surfaces");
    assert_eq!(diagnostics(&program), Vec::new(), "{src:?}");
}

/// `render(o8)` is refused at the reference, which starts at line 2 column 8.
#[test]
fn out_of_range_render_target_is_located() {
    let src = "search synth\nrender(o8)";
    let err = lex_with_diagnostics(src).expect_err("o8 names no surface");
    let (code, stage, message, (line, column)) = failure(&err);
    assert_eq!(
        (code.as_str(), stage.as_str(), line, column),
        ("L004", "lexer", 2.0, 8.0),
        "{src:?}"
    );
    assert!(
        message.contains("'o8' is out of range") && message.contains("o0-o7"),
        "unexpected message: {message}"
    );
    assert!(
        compile(src, &registry()).is_err(),
        "a refused render target must not compile"
    );
}

/// `read(o99)` is refused at line 2 column 6, before its `write(o0)` argument.
#[test]
fn out_of_range_read_starter_is_located() {
    let src = "search synth\nread(o99).write(o0)";
    let err = lex_with_diagnostics(src).expect_err("o99 names no surface");
    let (code, stage, message, (line, column)) = failure(&err);
    assert_eq!(
        (code.as_str(), stage.as_str(), line, column),
        ("L004", "lexer", 2.0, 6.0),
        "{src:?}"
    );
    assert!(
        message.contains("'o99' is out of range") && message.contains("o0-o7"),
        "unexpected message: {message}"
    );
}

/// `write(o10)` is refused at line 2 column 16, after an in-range `read(o0)`.
#[test]
fn out_of_range_write_target_is_located() {
    let src = "search synth\nread(o0).write(o10)";
    let err = lex_with_diagnostics(src).expect_err("o10 names no surface");
    let (code, stage, message, (line, column)) = failure(&err);
    assert_eq!(
        (code.as_str(), stage.as_str(), line, column),
        ("L004", "lexer", 2.0, 16.0),
        "{src:?}"
    );
    assert!(
        message.contains("'o10' is out of range") && message.contains("o0-o7"),
        "unexpected message: {message}"
    );
}

/// A member segment after `.` is never a bare surface reference, in range and
/// out of range alike.
#[test]
fn output_shaped_member_segments_stay_member_access() {
    for surface in ["o0", "o7", "o8", "o99"] {
        let src = format!("foo.{surface}");
        assert_eq!(
            kinds(&src),
            vec![
                (TokenType::Ident, "foo".to_owned()),
                (TokenType::Dot, ".".to_owned()),
                (TokenType::OutputRef, surface.to_owned()),
            ],
            "{src:?}"
        );
    }
}

/// The non-output reference families keep their token type for out-of-range
/// indices: the `o0`-`o7` check is the output family's alone.
#[test]
fn non_output_reference_families_are_not_range_checked() {
    let families: [(&str, TokenType); 7] = [
        ("s99", TokenType::SourceRef),
        ("vol99", TokenType::VolRef),
        ("geo99", TokenType::GeoRef),
        ("xyz99", TokenType::XyzRef),
        ("vel99", TokenType::VelRef),
        ("rgba99", TokenType::RgbaRef),
        ("mesh99", TokenType::MeshRef),
    ];
    for (lexeme, kind) in families {
        assert_eq!(
            kinds(lexeme),
            vec![(kind, lexeme.to_owned())],
            "{lexeme:?} stays a reference"
        );
    }
}
