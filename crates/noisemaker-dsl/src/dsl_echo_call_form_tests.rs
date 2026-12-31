//! W26 `echo()` / `iterate(echo: n)` call form in the 2.x DSL.
//!
//! Pinned against the canonical noisemaker 2.x oracle (`bcc623f2588b echo.js`):
//! `echo(copies: 6, step: 0.05, boundary: "wrap", order: "oldestFirst",
//! curve: "easeOut", opacity: [1, 0.1], scale: [1, 0.5], mesh("sphere"))` and
//! `echo(copies: 4, span: 0.2, boundary: "clamp", mesh("box"))`, plus the
//! `iterate(echo: 3, ...)` binder.
//!
//! The oracle's only positional argument is a trailing nested call (`mesh(...)`),
//! which used to be rejected as "Cannot mix positional and keyword arguments"
//! (P007). A nested call after keywords is the effect's own sub-call argument,
//! not a mixing violation, so the parser now accepts exactly that shape while a
//! plain positional value after keywords is still P007 (the pinned
//! `lang.mixedArguments` contracts in `parity/stable-contracts.json`).

use crate::lexer::lex_with_diagnostics;
use crate::parser::{ParseOptions, parse_with_options};
use crate::{Registry, Value};

fn parse_ok(src: &str) -> Value {
    let tokens = lex_with_diagnostics(src).unwrap_or_else(|e| panic!("{src:?} lexes: {e:?}"));
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
        .unwrap_or_else(|e| panic!("{src:?} parses: {e}"))
}

/// `(code, message)` of the first parse failure.
fn parse_code(src: &str) -> (String, String) {
    let tokens = lex_with_diagnostics(src).unwrap_or_else(|e| panic!("{src:?} lexes: {e:?}"));
    let err = match parse_with_options(&tokens, &Registry::new(), &ParseOptions::default()) {
        Ok(ast) => panic!("accepted {src:?} as {ast:?}"),
        Err(e) => e,
    };
    let diag = err
        .diagnostic
        .as_ref()
        .unwrap_or_else(|| panic!("no diagnostic for {src:?}: {err}"));
    (diag.code.to_owned(), diag.message.to_owned())
}

/// The first chain element of a one-plan program.
fn first_call(body: &str) -> Value {
    let ast = parse_ok(&format!(
        "search synth, filter, render\n\n{body}\nrender(o0)\n"
    ));
    ast.get("plans").at(0).get("chain").at(0).clone()
}

fn kwarg<'a>(call: &'a Value, key: &str) -> &'a Value {
    call.get("kwargs").get(key)
}

#[test]
fn echo_accepts_the_w26_keyword_set() {
    let call = first_call(
        r#"echo(copies: 6, step: 0.05, boundary: "wrap", order: "oldestFirst", curve: "easeOut", opacity: [1, 0.1], scale: [1, 0.5], mesh("sphere"))"#,
    );
    assert_eq!(call.get("type").as_str(), Some("Call"));
    assert_eq!(call.get("name").as_str(), Some("echo"));
    assert_eq!(kwarg(&call, "copies").get("type").as_str(), Some("Number"));
    assert_eq!(kwarg(&call, "copies").get("value").as_f64(), Some(6.0));
    assert_eq!(kwarg(&call, "step").get("value").as_f64(), Some(0.05));
    assert_eq!(kwarg(&call, "boundary").get("value").as_str(), Some("wrap"));
    assert_eq!(
        kwarg(&call, "order").get("value").as_str(),
        Some("oldestFirst")
    );
    assert_eq!(kwarg(&call, "curve").get("value").as_str(), Some("easeOut"));
}

#[test]
fn echo_keyword_order_is_source_order() {
    let call = first_call(r#"echo(curve: "easeOut", copies: 6, boundary: "wrap")"#);
    let keys: Vec<String> = match call.get("kwargs") {
        Value::Object(map) => map.keys().cloned().collect(),
        other => panic!("kwargs is an object: {other:?}"),
    };
    assert_eq!(keys, vec!["curve", "copies", "boundary"]);
}

#[test]
fn echo_vector_keywords_are_array_literals() {
    let call = first_call("echo(copies: 6, opacity: [1, 0.1], scale: [1, 0.5])");
    let numbers = |v: &Value| -> Vec<f64> {
        v.get("elements")
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(|e| e.get("value").as_f64().unwrap_or(f64::NAN))
            .collect()
    };
    assert_eq!(
        kwarg(&call, "opacity").get("type").as_str(),
        Some("ArrayLiteral")
    );
    assert_eq!(numbers(kwarg(&call, "opacity")), vec![1.0, 0.1]);
    assert_eq!(numbers(kwarg(&call, "scale")), vec![1.0, 0.5]);
}

#[test]
fn echo_trailing_mesh_call_is_a_positional_argument() {
    let call = first_call(r#"echo(copies: 6, boundary: "wrap", mesh("sphere"))"#);
    let args = call.get("args").as_array().cloned().unwrap_or_default();
    assert_eq!(args.len(), 1, "one positional argument: {args:?}");
    let mesh = &args[0];
    assert_eq!(mesh.get("type").as_str(), Some("Call"));
    assert_eq!(mesh.get("name").as_str(), Some("mesh"));
    assert_eq!(
        mesh.get("args").at(0).get("type").as_str(),
        Some("String"),
        "mesh arm name is a string literal"
    );
    assert_eq!(mesh.get("args").at(0).get("value").as_str(), Some("sphere"));
    assert_eq!(kwarg(&call, "copies").get("value").as_f64(), Some(6.0));
}

#[test]
fn echo_span_clamp_mesh_box_parses() {
    let call = first_call(r#"echo(copies: 4, span: 0.2, boundary: "clamp", mesh("box"))"#);
    assert_eq!(kwarg(&call, "span").get("value").as_f64(), Some(0.2));
    assert_eq!(
        kwarg(&call, "boundary").get("value").as_str(),
        Some("clamp")
    );
    assert!(kwarg(&call, "step").is_undefined(), "span form has no step");
    assert_eq!(call.get("args").at(0).get("name").as_str(), Some("mesh"));
    assert_eq!(
        call.get("args")
            .at(0)
            .get("args")
            .at(0)
            .get("value")
            .as_str(),
        Some("box")
    );
}

#[test]
fn iterate_echo_keyword_and_arrow_binder_are_preserved() {
    let call = first_call("iterate(echo: 3, () => o0)");
    assert_eq!(call.get("name").as_str(), Some("iterate"));
    assert_eq!(kwarg(&call, "echo").get("type").as_str(), Some("Number"));
    assert_eq!(kwarg(&call, "echo").get("value").as_f64(), Some(3.0));
    let args = call.get("args").as_array().cloned().unwrap_or_default();
    assert_eq!(args.len(), 1, "one positional binder: {args:?}");
    assert_eq!(args[0].get("type").as_str(), Some("Func"));
    // The lexer stores only the arrow body: `() => o0` yields `src: "o0"`.
    assert_eq!(args[0].get("src").as_str(), Some("o0"));
}

#[test]
fn iterate_echo_binder_survives_chaining() {
    let call = first_call("iterate(echo: 3, () => o0).write(o0)");
    assert_eq!(call.get("name").as_str(), Some("iterate"));
    assert_eq!(kwarg(&call, "echo").get("value").as_f64(), Some(3.0));
    assert_eq!(call.get("args").at(0).get("src").as_str(), Some("o0"));
}

#[test]
fn echo_keyword_after_mesh_binding_keeps_last_value_wins() {
    let call = first_call("echo(copies: 6, mesh: mesh0, copies: 4)");
    assert_eq!(kwarg(&call, "copies").get("value").as_f64(), Some(4.0));
    assert_eq!(
        kwarg(&call, "mesh").get("type").as_str(),
        Some("MeshRef"),
        "mesh: mesh0 is the surface-reference form, not a call"
    );
}

#[test]
fn echo_trailing_comma_and_single_keyword_still_parse() {
    assert_eq!(
        kwarg(&first_call("echo(copies: 6,)"), "copies")
            .get("value")
            .as_f64(),
        Some(6.0)
    );
}

#[test]
fn echo_comment_before_trailing_mesh_call_is_not_mixing() {
    // Comments are skipped tokens, not arguments: the mixing rule has to see
    // the `mesh(` shape behind the comment, exactly as it does without one.
    let call = first_call("echo(copies: 6, /* arm */ mesh(\"sphere\"))");
    assert_eq!(kwarg(&call, "copies").get("value").as_f64(), Some(6.0));
    assert_eq!(call.get("args").at(0).get("name").as_str(), Some("mesh"));
    assert_eq!(
        call.get("args")
            .at(0)
            .get("args")
            .at(0)
            .get("value")
            .as_str(),
        Some("sphere")
    );
}

#[test]
fn keyword_after_a_nested_call_argument_is_still_p007() {
    // The exemption is for a *trailing* effect argument only: a keyword that
    // follows one is still the pinned mixing error.
    let (code, message) = parse_code("search synth\nnoise(mesh(\"x\"), seed: 2).write(o0)");
    assert_eq!(code, "P007");
    assert!(
        message.contains("Cannot mix positional and keyword arguments"),
        "{message:?}"
    );
}

#[test]
fn plain_positional_after_keywords_is_still_p007() {
    // The pinned `lang.mixedArguments` contract: a bare value after a keyword
    // is not the nested-call shape and must keep failing.
    let (code, message) = parse_code("search synth\nnoise(seed: 2, 1).write(o0)");
    assert_eq!(code, "P007");
    assert!(
        message.contains("Cannot mix positional and keyword arguments"),
        "{message:?}"
    );
}

#[test]
fn plain_identifier_value_after_keywords_is_still_p007() {
    // Only a nested *call* is a trailing effect argument. A plain reference is
    // still a positional value, so `lang.mixedArguments` keeps failing it.
    let (code, message) = parse_code("search synth\nnoise(seed: 2, o0).write(o0)");
    assert_eq!(code, "P007");
    assert!(
        message.contains("Cannot mix positional and keyword arguments"),
        "{message:?}"
    );
}

#[test]
fn echo_trailing_sub_call_may_chain() {
    // `mesh("box").rotate(0.5)` is one argument whose head is a nested call.
    let call = first_call(r#"echo(copies: 4, mesh("box").rotate(0.5))"#);
    assert_eq!(kwarg(&call, "copies").get("value").as_f64(), Some(4.0));
    let args = call.get("args").as_array().cloned().unwrap_or_default();
    assert_eq!(args.len(), 1, "one positional argument: {args:?}");
}

#[test]
fn keyword_after_positional_is_still_p007() {
    let (code, message) = parse_code("search synth\nnoise(1, seed: 2).write(o0)");
    assert_eq!(code, "P007");
    assert!(
        message.contains("Cannot mix positional and keyword arguments"),
        "{message:?}"
    );
}
