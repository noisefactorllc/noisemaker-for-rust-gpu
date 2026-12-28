//! `write()` / `read()` surface references in the 2.x DSL.
//!
//! Parity with the reference lexer/parser of `shaders/src/lang`:
//!
//! * `write(oN)` accepts the eight output surfaces `o0`-`o7`, and `write(none)`
//!   is a valid terminal target meaning "no surface" (`parseWriteCall()`
//!   special-cases the identifier `none` as an `OutputRef`).
//! * `read(oN)` / `read(sN)` start a chain: the node is a `Read` whose
//!   `surface` is the `OutputRef` / `SourceRef` named by the argument.
//! * Any other `write()` target - a plain name (`write(foo)`) or a missing
//!   argument (`write()`) - is `P005` "write() requires an explicit surface
//!   reference", raised by the parser before validation.
//! * `read()` with no argument is *not* a parse error: the parser yields a
//!   `Read` node without a `surface` and validation reports `S001`, which is
//!   exactly what `validate_starters.dsl` (`read().write(o5)`) exercises.
//! * An out-of-range output reference (`o8`) never reaches the parser: the
//!   scanner raises `L004` at the reference's own position.

use crate::Registry;
use crate::compile;
use crate::lexer::{Diagnostic, DiagnosticError, lex, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};
use crate::value::Value;

fn lex_ok(src: &str) {
    lex(src).unwrap_or_else(|err| panic!("lexing {src:?} failed: {err:?}"));
}

fn parse_src(src: &str) -> Result<Value, DiagnosticError> {
    let tokens =
        lex_with_diagnostics(src).unwrap_or_else(|err| panic!("lexing {src:?} failed: {err:?}"));
    parse_with_options(&tokens, &Registry::with_catalog(), &ParseOptions::default())
}

/// The first plan (statement) of a parsed program.
fn first_plan(ast: &Value) -> Value {
    ast.get("plans")
        .as_array()
        .and_then(|plans| plans.first().cloned())
        .unwrap_or_else(|| panic!("program has no plans: {ast:?}"))
}

/// `(type, name)` of the surface a `write()` plan terminates in.
fn plan_write(plan: &Value) -> (String, String) {
    let surface = plan.get("write");
    (
        surface.get("type").as_str().unwrap_or_default().to_owned(),
        surface.get("name").as_str().unwrap_or_default().to_owned(),
    )
}

/// `(code, message, (line, column))` of a structured diagnostic.
fn failure(err: &DiagnosticError) -> (String, String, String, (f64, f64)) {
    let diagnostic: &Diagnostic = err.diagnostic.as_deref().expect("a structured diagnostic");
    let location = diagnostic.location.expect("a location");
    (
        diagnostic.code.to_owned(),
        diagnostic.stage.to_owned(),
        diagnostic.message.clone(),
        (location.line, location.column),
    )
}

fn diagnostics(src: &str) -> Vec<(String, String)> {
    let program = compile(src, &Registry::with_catalog())
        .unwrap_or_else(|err| panic!("compile({src:?}) failed: {err:?}"));
    program
        .get("diagnostics")
        .as_array()
        .map(|list| list.to_vec())
        .unwrap_or_default()
        .iter()
        .map(|d| {
            (
                d.get("code").as_str().unwrap_or_default().to_owned(),
                d.get("severity").as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

/// `write(o0)`-`write(o7)` are all accepted terminal write targets, both by the
/// parser (plan `write` is the named `OutputRef`) and by `compile()` (no
/// diagnostics).
#[test]
fn write_accepts_every_in_range_output_surface() {
    for index in 0..8 {
        let surface = format!("o{index}");
        let src = format!("search synth\nnoise(seed: 1).write({surface})\nrender(o0)\n");
        lex_ok(&src);
        let ast = parse_src(&src).unwrap_or_else(|err| panic!("parse {src:?}: {err:?}"));
        assert_eq!(
            plan_write(&first_plan(&ast)),
            ("OutputRef".to_owned(), surface.clone()),
            "{src:?}"
        );
        assert_eq!(diagnostics(&src), Vec::new(), "{src:?}");
    }
}

/// `write(none)` names no surface but is a legal target: `parseWriteCall()`
/// maps the identifier `none` to an `OutputRef`, and validation stays silent.
#[test]
fn write_accepts_none() {
    let src = "search synth\nnoise(seed: 1).write(none)\nrender(o0)\n";
    lex_ok(src);
    let ast = parse_src(src).expect("write(none) parses");
    assert_eq!(
        plan_write(&first_plan(&ast)),
        ("OutputRef".to_owned(), "none".to_owned()),
        "the identifier none becomes the OutputRef named none"
    );
    assert_eq!(
        diagnostics(src),
        Vec::new(),
        "write(none) is not a diagnostic"
    );
}

/// `read(oN)` and `read(sN)` start a chain: the head is a `Read` node whose
/// `surface` is the output/source reference of the argument.
#[test]
fn read_accepts_output_and_source_surfaces_as_chain_starters() {
    for (prefix, kind) in [("o", "OutputRef"), ("s", "SourceRef")] {
        for index in 0..8 {
            let surface = format!("{prefix}{index}");
            let src = format!("search synth\nread({surface}).write(o0)\nrender(o0)\n");
            lex_ok(&src);
            let ast = parse_src(&src).unwrap_or_else(|err| panic!("parse {src:?}: {err:?}"));
            let plan = first_plan(&ast);
            let head = plan.get("chain").get("0");
            assert_eq!(head.get("type").as_str(), Some("Read"), "{src:?}");
            assert_eq!(
                (
                    head.get("surface").get("type").as_str(),
                    head.get("surface").get("name").as_str()
                ),
                (Some(kind), Some(surface.as_str())),
                "{src:?}"
            );
            assert_eq!(diagnostics(&src), Vec::new(), "{src:?}");
        }
    }
}

/// A plain non-surface identifier is refused by the parser with `P005` at the
/// offending token, before validation can run.
#[test]
fn write_of_a_plain_identifier_is_p005() {
    let src = "search synth\nnoise(seed: 1).write(foo)\nrender(o0)\n";
    lex_ok(src);
    let err = parse_src(src).expect_err("write(foo) names no surface");
    let (code, stage, message, (line, column)) = failure(&err);
    assert_eq!(
        (code.as_str(), stage.as_str()),
        ("P005", "parser"),
        "{src:?}"
    );
    assert_eq!(
        (line, column),
        (2.0, 22.0),
        "reported at the argument token"
    );
    assert!(
        message.starts_with("write() requires an explicit surface reference"),
        "unexpected message: {message}"
    );
    assert!(
        message.contains("none"),
        "the message lists none among the targets: {message}"
    );
    // And the refusal surfaces through compile(), which drives the parser.
    assert!(
        compile(src, &Registry::with_catalog()).is_err(),
        "a refused write must not compile"
    );
}

/// `write()` with no argument is the same `P005`, reported at the `)`.
#[test]
fn write_without_an_argument_is_p005() {
    let src = "search synth\nnoise(seed: 1).write()\nrender(o0)\n";
    lex_ok(src);
    let err = parse_src(src).expect_err("write() has no target");
    let (code, stage, message, (line, column)) = failure(&err);
    assert_eq!(
        (code.as_str(), stage.as_str()),
        ("P005", "parser"),
        "{src:?}"
    );
    assert_eq!((line, column), (2.0, 22.0), "reported at the ')'");
    assert!(
        message.starts_with("write() requires an explicit surface reference"),
        "unexpected message: {message}"
    );
}

/// `read()` with no argument is accepted by the parser: a `Read` node without a
/// `surface` is built, and the missing reference is the validator's `S001`.
#[test]
fn read_without_an_argument_parses_and_is_then_s001() {
    let src = "search synth\nread().write(o0)\nrender(o0)\n";
    lex_ok(src);
    let ast = parse_src(src).expect("read() parses - the reference does not reject it");
    let head = first_plan(&ast).get("chain").get("0").clone();
    assert_eq!(head.get("type").as_str(), Some("Read"), "{src:?}");
    assert!(
        head.get("surface").is_undefined(),
        "no surface is synthesized for a bare read(): {head:?}"
    );

    let diags = diagnostics(src);
    assert!(
        diags
            .iter()
            .any(|(code, severity)| { code == "S001" && severity == "error" }),
        "the missing reference is a validator diagnostic: {diags:?}"
    );
}

/// `write(o8)` is out of range: the scanner raises `L004` at the reference, so
/// the parser never sees a token.
#[test]
fn out_of_range_output_write_is_l004() {
    let src = "search synth\nnoise(seed: 1).write(o8)\nrender(o0)\n";
    let err = lex_with_diagnostics(src).expect_err("o8 is out of range");
    let (code, stage, message, (line, column)) = failure(&err);
    assert_eq!(
        (code.as_str(), stage.as_str()),
        ("L004", "lexer"),
        "{src:?}"
    );
    assert_eq!((line, column), (2.0, 22.0), "at the reference's column");
    assert!(
        message.contains("'o8' is out of range") && message.contains("o0-o7"),
        "unexpected message: {message}"
    );
    // Standalone too: the range check is the scanner's, not the parser's.
    let err = lex_with_diagnostics("o8").expect_err("o8 is out of range");
    assert_eq!(failure(&err).0, "L004");
}
