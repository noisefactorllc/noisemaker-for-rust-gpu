//! `subchain()` call form: argument shapes, the dot-prefixed body, and the
//! P006/P008/P009/P010/P001/P002 diagnostics those shapes raise.
//!
//! Every case is pinned against the shapes the reference parser accepts:
//! positional `subchain("name") { .effect() }` (no trailing comma), keyword
//! `subchain(name: "n", id: "i") { ... }` with an optional trailing comma,
//! and chaining after the block. Argument diagnostics are warnings on the
//! Subchain node in default mode (P008 discarded key, P009 last-value-wins,
//! P010 missing comma) and become errors in strict mode.

use crate::lexer::lex_with_diagnostics;
use crate::parser::{ParseOptions, parse_with_options, subchain_argument_diagnostics};
use crate::{Registry, Value};

fn parse_src(src: &str) -> Result<Value, crate::lexer::DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

fn parse_strict(src: &str) -> Result<Value, crate::lexer::DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(
        &tokens,
        &Registry::new(),
        &ParseOptions::strict_subchain_arguments(),
    )
}

/// `(code, message, line, column)` of the parse failure.
fn failure(src: &str) -> (String, String, f64, f64) {
    let err = parse_src(src).expect_err("parse should fail");
    let d = err.diagnostic.expect("a syntax error carries a diagnostic");
    let l = d.location.expect("a parser diagnostic carries a location");
    (d.code.to_owned(), d.message.to_owned(), l.line, l.column)
}

fn chain(src: &str) -> Vec<Value> {
    let ast = parse_src(src).unwrap_or_else(|e| panic!("{src:?} parses: {e:?}"));
    ast.get("plans")
        .at(0)
        .get("chain")
        .as_array()
        .cloned()
        .unwrap_or_default()
}

/// `(code, line, column)` of each non-enumerable argument report on `node`.
fn reports(node: &Value) -> Vec<(String, f64, f64)> {
    let found = subchain_argument_diagnostics(node);
    let mut out = Vec::new();
    for i in 0..found.as_array().map_or(0, Vec::len) {
        let r = found.at(i);
        out.push((
            r.get("code").as_str().unwrap_or("?").to_owned(),
            r.get("location").get("line").as_f64().unwrap_or(-1.0),
            r.get("location").get("column").as_f64().unwrap_or(-1.0),
        ));
    }
    out
}

#[test]
fn positional_and_keyword_forms_parse() {
    let nodes = chain("search synth\nread(o0).subchain(\"n\") { .bloom() .blur() }");
    let sub = &nodes[1];
    assert_eq!(sub.get("type").as_str(), Some("Subchain"));
    assert_eq!(sub.get("name").as_str(), Some("n"));
    assert_eq!(sub.get("id").as_str(), None);
    assert_eq!(sub.get("body").as_array().map(Vec::len), Some(2));

    let nodes = chain("search synth\nread(o0).subchain(id: \"i\", name: \"n\") { .bloom() }");
    assert_eq!(nodes[1].get("name").as_str(), Some("n"));
    assert_eq!(nodes[1].get("id").as_str(), Some("i"));

    // A keyword argument list may keep a trailing comma; a positional one may
    // not (P002 below).
    let nodes = chain("search synth\nread(o0).subchain(name: \"n\", id: \"i\",) { .bloom() }");
    assert_eq!(nodes[1].get("id").as_str(), Some("i"));

    // The subchain as a whole keeps chaining.
    let nodes = chain(
        "search synth\nread(o0).subchain(\"a\") { .bloom() }.subchain(\"b\") { .blur() }.write(o0)",
    );
    let kinds: Vec<&str> = nodes
        .iter()
        .filter_map(|n| n.get("type").as_str())
        .collect();
    assert_eq!(kinds, vec!["Read", "Subchain", "Subchain", "Write"]);
}

#[test]
fn positional_trailing_comma_and_empty_argument_list() {
    assert_eq!(
        failure("search synth\nread(o0).subchain(\"n\",) { .bloom() }"),
        (
            "P002".to_owned(),
            "Expect ')' after subchain arguments at line 2 col 22".to_owned(),
            2.0,
            22.0
        )
    );
    // An empty argument list is accepted; only the empty body is a P006.
    let nodes = chain("search synth\nread(o0).subchain() { .bloom() }");
    assert_eq!(nodes[1].get("name").as_str(), None);
    assert_eq!(reports(&nodes[1]), vec![]);
}

#[test]
fn argument_reports_are_warnings_in_default_mode() {
    // P008: an unknown key is discarded, the known one is kept.
    let nodes = chain("search synth\nread(o0).subchain(foo: \"x\", name: \"n\") { .bloom() }");
    assert_eq!(nodes[1].get("name").as_str(), Some("n"));
    assert_eq!(reports(&nodes[1]), vec![("P008".to_owned(), 2.0, 19.0)]);

    // P009: a duplicate key keeps the last value.
    let nodes = chain("search synth\nread(o0).subchain(name: \"a\", name: \"b\",) { .bloom() }");
    assert_eq!(nodes[1].get("name").as_str(), Some("b"));
    assert_eq!(reports(&nodes[1]), vec![("P009".to_owned(), 2.0, 30.0)]);

    // P010: a missing comma between keyword arguments, reported at the key
    // that follows the gap.
    let nodes = chain("search synth\nread(o0).subchain(name: \"a\" id: \"b\") { .bloom() }");
    assert_eq!(nodes[1].get("id").as_str(), Some("b"));
    assert_eq!(reports(&nodes[1]), vec![("P010".to_owned(), 2.0, 29.0)]);
}

#[test]
fn argument_reports_are_errors_in_strict_mode() {
    for (args, code) in [
        ("foo: \"x\"", "P008"),
        ("name: \"a\", name: \"b\"", "P009"),
        ("name: \"a\" id: \"b\"", "P010"),
    ] {
        let src = format!("search synth\nread(o0).subchain({args}) {{ .bloom() }}");
        let err = parse_strict(&src).expect_err("strict mode throws");
        assert_eq!(err.diagnostic.expect("diagnostic").code, code, "{args}");
    }
    // A clean argument list, trailing comma included, parses strictly.
    for args in ["\"n\"", "name: \"a\", id: \"b\"", "name: \"a\",", ""] {
        let src = format!("search synth\nread(o0).subchain({args}) {{ .bloom() }}");
        assert!(parse_strict(&src).is_ok(), "{args}");
    }
}

#[test]
fn non_string_argument_value_is_p006() {
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: 123) { .bloom() }").0,
        "P006"
    );
    // The key is irrelevant: any non-string value is rejected.
    assert_eq!(
        failure("search synth\nread(o0).subchain(zz: 5) { .bloom() }"),
        (
            "P006".to_owned(),
            "Expected string value for subchain zz at line 2 col 23".to_owned(),
            2.0,
            23.0
        )
    );
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: 1, id: 2) { .bloom() }"),
        (
            "P006".to_owned(),
            "Expected string value for subchain name at line 2 col 25".to_owned(),
            2.0,
            25.0
        )
    );
}

#[test]
fn body_element_without_a_dot_is_p006() {
    assert_eq!(
        failure("search synth\nread(o0).subchain(\"n\") { bloom() }"),
        (
            "P006".to_owned(),
            "Expected '.' before chain element in subchain body at line 2 col 26".to_owned(),
            2.0,
            26.0
        )
    );
    assert_eq!(
        failure("search synth\nread(o0).subchain(\"n\") { /*c*/ .bloom() , }").0,
        "P006"
    );
}

#[test]
fn empty_body_is_p006_even_with_only_comments() {
    let (code, message, line, column) = failure("search synth\nread(o0).subchain(\"n\") {}");
    assert_eq!(code, "P006");
    assert_eq!(message, "Subchain body cannot be empty at line 2 col 10");
    assert_eq!((line, column), (2.0, 10.0));
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: \"n\") { /*c*/ }").0,
        "P006"
    );
}

#[test]
fn unclosed_body_at_eof_is_p006() {
    // A bare `{`, then EOF.
    assert_eq!(
        failure("search synth\nread(o0).subchain(\"n\") { "),
        (
            "P006".to_owned(),
            "Expected '.' before chain element in subchain body at line 2 col 26".to_owned(),
            2.0,
            26.0
        )
    );
    // A body element, then EOF with no closing `}`.
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: \"n\") { .bloom()"),
        (
            "P006".to_owned(),
            "Expected '.' before chain element in subchain body at line 2 col 40".to_owned(),
            2.0,
            40.0
        )
    );
    // A trailing comment then EOF reports the EOF column, `/*c*/ ` included.
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: \"n\") { /*c*/ "),
        (
            "P006".to_owned(),
            "Expected '.' before chain element in subchain body at line 2 col 38".to_owned(),
            2.0,
            38.0
        )
    );
}

#[test]
fn missing_opening_brace_is_p001() {
    assert_eq!(
        failure("search synth\nread(o0).subchain(\"n\")"),
        (
            "P001".to_owned(),
            "Expect '{' to start subchain body at line 2 col 23".to_owned(),
            2.0,
            23.0
        )
    );
    // The `.` that would continue the chain is where `{` was owed.
    assert_eq!(
        failure("search synth\nread(o0).subchain(\"n\") .bloom()"),
        (
            "P001".to_owned(),
            "Expect '{' to start subchain body at line 2 col 24".to_owned(),
            2.0,
            24.0
        )
    );
    // A comment between `)` and `{` is not accepted as the body opener.
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: \"n\") /*c*/ { .bloom() }").0,
        "P001"
    );
}

#[test]
fn unclosed_argument_list_is_p002() {
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: \"n\""),
        (
            "P002".to_owned(),
            "Expect ')' after subchain arguments at line 2 col 28".to_owned(),
            2.0,
            28.0
        )
    );
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: \"a\", \"b\") { .bloom() }").0,
        "P002"
    );
    assert_eq!(
        failure("search synth\nread(o0).subchain(name: \"n\",, ) { .bloom() }").0,
        "P002"
    );
}

#[test]
fn comments_around_arguments_and_body_elements_are_separators() {
    let plain = "search synth\nread(o0).subchain(name: \"n\") { .bloom() .blur() }.write(o0)";
    let commented = "search synth\nread(o0).subchain(/*c*/name/*c*/:/*c*/\"n\"/*c*/) { /*c*/ .bloom() /*c*/ .blur() /*c*/ }.write(o0)";
    let shapes = |src: &str| -> Vec<(Option<String>, usize)> {
        chain(src)
            .iter()
            .map(|n| {
                (
                    n.get("type").as_str().map(str::to_owned),
                    n.get("body").as_array().map_or(0, Vec::len),
                )
            })
            .collect()
    };
    assert_eq!(shapes(plain), shapes(commented));
}
