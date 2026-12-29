//! Nested parentheses, calls and arrays, and the unmatched-delimiter
//! diagnostics (P001/P002) of the parser.
//!
//! Delimiters nest by grammar, not by a pre-pass: `(` `[` `{` are only consumed
//! by the production that expects them. A missing closer is therefore reported
//! by the innermost still-open production, wherever the input stops: at EOF
//! (P002 `Expect ')'`, or P001 `Expected ']'` for an array literal), or earlier
//! when a closer of the wrong type arrives first: the code is chosen by the
//! closer that is owed, so an array literal reports P001 `Expected ']'` and a
//! parenthesized list reports P002 `Expect ')'`. The location is the token that
//! broke the expectation, not the opener. A stray closer after a complete
//! expression is rejected where the statement expected an expression (P001),
//! and a `)` closing a grouped expression followed by `.` is a chain error
//! inside the argument list (P002), not an unmatched delimiter.

use crate::lexer;
use crate::parser::{self, ParseOptions};
use crate::registry::Registry;
use crate::value::Value;

fn parse(src: &str) -> Result<Value, lexer::DiagnosticError> {
    let tokens = lexer::lex_with_diagnostics(src)?;
    parser::parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

fn parse_ok(src: &str) -> Value {
    parse(src).unwrap_or_else(|e| panic!("rejected {src:?}: {e}"))
}

/// `(code, message, line, column)` of the parse failure.
fn parse_failure(src: &str) -> (String, String, f64, f64) {
    let err = match parse(src) {
        Ok(ast) => panic!("accepted {src:?} as {ast:?}"),
        Err(e) => e,
    };
    let source = format!("{err}");
    let diag = err
        .diagnostic
        .unwrap_or_else(|| panic!("no diagnostic for {src:?}: {source}"));
    let loc = diag.location.expect("diagnostic carries a location");
    (
        diag.code.to_owned(),
        diag.message.clone(),
        loc.line,
        loc.column,
    )
}

fn chain_call(ast: &Value) -> &Value {
    ast.get("plans").at(0).get("chain").at(0)
}

#[test]
fn deeply_nested_grouped_expression_parses() {
    let ast = parse_ok("search synth\nnoise(scale: (((((1 + 2)))))).write(o0)");
    let call = chain_call(&ast);
    assert_eq!(call.get("name").as_str(), Some("noise"));
    assert_eq!(
        call.get("kwargs").get("scale").get("value").as_f64(),
        Some(3.0)
    );
}

#[test]
fn nested_calls_parse() {
    let ast = parse_ok(
        "search synth\nblend(a: noise(octaves: 2), b: solid(color: vec4(0.1, 0.2, 0.3, 1.0))).write(o0)",
    );
    let kwargs = chain_call(&ast).get("kwargs");
    let a = kwargs.get("a");
    assert_eq!(a.get("name").as_str(), Some("noise"));
    assert_eq!(
        a.get("kwargs").get("octaves").get("value").as_f64(),
        Some(2.0)
    );
    let b = kwargs.get("b");
    assert_eq!(b.get("name").as_str(), Some("solid"));
    let color = b.get("kwargs").get("color");
    assert_eq!(color.get("name").as_str(), Some("vec4"));
    assert_eq!(color.get("args").as_array().map(Vec::len), Some(4));
}

#[test]
fn nested_arrays_parse() {
    let ast = parse_ok("search synth\nnoise(points: [[1, 2], [3, [4, 5]]]).write(o0)");
    let points = chain_call(&ast).get("kwargs").get("points");
    let outer = points
        .as_array()
        .or_else(|| points.get("elements").as_array())
        .expect("the value is an array");
    assert_eq!(outer.len(), 2);
    let inner = outer[1]
        .as_array()
        .or_else(|| outer[1].get("elements").as_array())
        .expect("the second element is an array");
    let deepest = inner[1]
        .as_array()
        .or_else(|| inner[1].get("elements").as_array())
        .expect("the innermost value is an array");
    let numbers: Vec<Option<f64>> = deepest
        .iter()
        .map(|n| {
            (n.get("type").as_str() == Some("Number"))
                .then_some(n.get("value").as_f64())
                .flatten()
        })
        .collect();
    assert_eq!(numbers, vec![Some(4.0), Some(5.0)]);
}

#[test]
fn unclosed_grouped_paren_is_p002() {
    // The `(` at 2:14 is never closed, so the call's argument list hits EOF
    // while still expecting the grouped expression's `)`.
    let (code, message, line, column) = parse_failure("search synth\nnoise(scale: (1 + 2");
    assert_eq!(code, "P002");
    assert_eq!(message, "Expect ')' at line 2 col 20");
    assert_eq!((line, column), (2.0, 20.0));
}

#[test]
fn nested_unclosed_grouped_paren_is_p002_at_eof() {
    // Two `(` at 2:14 and 2:15; the single `)` at 2:21 closes the inner one,
    // so the outer group is still open when EOF arrives.
    let (code, message, line, column) = parse_failure("search synth\nnoise(scale: ((1 + 2)");
    assert_eq!(code, "P002");
    assert_eq!(message, "Expect ')' at line 2 col 22");
    assert_eq!((line, column), (2.0, 22.0));
}

#[test]
fn missing_closer_in_nested_call_and_array_is_reported_at_eof() {
    // The inner call's `(` at 2:28 is unclosed; its own production reports the
    // missing `)` at EOF, before the outer argument list is considered.
    let (code, message, line, column) =
        parse_failure("search synth\nnoise(scale: noise(octaves: (1");
    assert_eq!(code, "P002");
    assert_eq!(message, "Expect ')' at line 2 col 31");
    assert_eq!((line, column), (2.0, 31.0));

    // Same for an inner array literal, which reports P001 `Expected ']'`.
    let (code, message, line, column) = parse_failure("search synth\nnoise(scale: [1, [2");
    assert_eq!(code, "P001");
    assert_eq!(message, "Expected ']' at line 2 col 20");
    assert_eq!((line, column), (2.0, 20.0));
}

#[test]
fn wrong_type_closer_after_grouped_paren_is_p002() {
    // `(1 + 2` is closed by `]` at 2:20: the call's `)` is what is owed, so the
    // wrong-type closer is reported there rather than the group being "closed".
    let (code, message, line, column) =
        parse_failure("search synth\nnoise(scale: (1 + 2].write(o0)");
    assert_eq!(code, "P002");
    assert_eq!(message, "Expect ')' at line 2 col 20");
    assert_eq!((line, column), (2.0, 20.0));

    // The same closer breaks a grouped expression that no call encloses, so
    // P002 is chosen by the owed `)` alone, not by the argument list.
    let bare = parse_failure("search synth\nlet x = (1 + 2]");
    assert_eq!(bare.0, "P002");
    assert_eq!(bare.1, "Expect ')' at line 2 col 15");
    assert_eq!((bare.2, bare.3), (2.0, 15.0));
}

#[test]
fn chain_after_grouping_inside_arguments_is_p002() {
    // Delimiters here are balanced: `(1 + 2)` closes at 2:20. The P002 is the
    // call's `)` expected at the `.` that continues the chain inside the
    // argument list, i.e. a chain-continuation error, not an unmatched input.
    let (code, message, line, column) =
        parse_failure("search synth\nnoise(scale: (1 + 2).write(o0))");
    assert_eq!(code, "P002");
    assert_eq!(message, "Expect ')' at line 2 col 21");
    assert_eq!((line, column), (2.0, 21.0));
}

#[test]
fn extra_closing_paren_is_p001() {
    let (code, message, line, column) = parse_failure("search synth\nnoise(scale: 1)).write(o0)");
    assert_eq!(code, "P001");
    assert_eq!(message, "Expected identifier at line 2 col 16");
    assert_eq!((line, column), (2.0, 16.0));
}

#[test]
fn unclosed_array_bracket_is_p001() {
    let (code, message, line, column) =
        parse_failure("search synth\nnoise(color: [1, 2).write(o0)");
    assert_eq!(code, "P001");
    assert_eq!(message, "Expected ']' at line 2 col 19");
    assert_eq!((line, column), (2.0, 19.0));
}

/// The 2.x DSL has no object/dict literal: `{` starts a block (an `if` body,
/// `part`, `maybe` or subchain body), never an expression, and `is_expr_start`
/// excludes `LBrace` while `parse_primary` has no `LBrace` arm.
/// `parse_kwarg` therefore rejects the brace after `cfg:` at the brace itself
/// (2:12) as P001 with the keyword-value message, before the argument list
/// reaches anything to its right. `object_literal_tests::empty_braces_are_not_a_value`
/// pins the same rule for `let opts = {}`.
///
/// The `)` at 2:19 is this call's own closer and the input is otherwise
/// balanced, so `noise(cfg: { a: 1 })` — brace closed, same tokens to its left
/// — reports the identical diagnostic. That control shows the location comes
/// from the brace, not from a delimiter mismatch, and this test fails if the
/// grammar ever grows a dict literal; at that point the card's `cfg:` case
/// would have to be re-derived rather than kept as a pin.
#[test]
fn object_brace_in_argument_is_p001_at_the_brace() {
    let (code, message, line, column) =
        parse_failure("search synth\nnoise(cfg: { a: 1 ).write(o0)");
    assert_eq!(code, "P001");
    assert_eq!(message, "Expected expression after '=' at line 2 col 12");
    assert_eq!((line, column), (2.0, 12.0));

    // Closing the brace changes nothing: the brace is the deciding token.
    let balanced = parse_failure("search synth\nnoise(cfg: { a: 1 }).write(o0)");
    assert_eq!(balanced, (code.clone(), message.clone(), line, column));
    assert_eq!(
        parse_failure("search synth\nnoise(cfg: { a: 1 }).write(o0)\n"),
        (code, message, line, column),
        "a trailing newline does not move the location"
    );
}

#[test]
fn unclosed_call_argument_list_is_p002_at_eof() {
    // Nothing closes the call, so the argument loop reaches EOF with the `)`
    // still owed; the location is the token after the last argument (the EOF
    // position), not the `(` at 2:6.
    let (code, message, line, column) = parse_failure("search synth\nnoise(scale: 1");
    assert_eq!(code, "P002");
    assert_eq!(message, "Expect ')' at line 2 col 15");
    assert_eq!((line, column), (2.0, 15.0));
}

#[test]
fn bracket_closing_a_call_argument_list_is_p002() {
    // A wrong-type closer is not an unmatched-delimiter pre-pass error: the
    // call's `)` is expected, so the stray `]` at 2:15 is what gets reported,
    // and the `.write` after it is never reached.
    let (code, message, line, column) = parse_failure("search synth\nnoise(scale: 1].write(o0)");
    assert_eq!(code, "P002");
    assert_eq!(message, "Expect ')' at line 2 col 15");
    assert_eq!((line, column), (2.0, 15.0));
}

#[test]
fn paren_closing_a_nested_array_is_p001_expected_bracket() {
    // Depth is tracked per production: the `)` at 2:24 arrives while the
    // innermost array (opened at 2:18) is still open, so the array literal
    // reports its own closer instead of accepting the `)` as one.
    let (code, message, line, column) =
        parse_failure("search synth\nnoise(scale: [1, [2, 3]).write(o0)");
    assert_eq!(code, "P001");
    assert_eq!(message, "Expected ']' at line 2 col 24");
    assert_eq!((line, column), (2.0, 24.0));

    // With the inner array closed, the `)` at 2:25 is still not the outer
    // array's closer: the report moves one token right and stays P001.
    let (code, message, line, column) = parse_failure("search synth\nnoise(scale: [1, [2, 3] )");
    assert_eq!(code, "P001");
    assert_eq!(message, "Expected ']' at line 2 col 25");
    assert_eq!((line, column), (2.0, 25.0));
}
