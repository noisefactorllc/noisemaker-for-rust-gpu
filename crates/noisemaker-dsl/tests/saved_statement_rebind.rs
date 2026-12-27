//! A statement saved with `let c = a()` keeps the callee it recorded; it is not
//! an effect, so calling it stays refused even after `a` is rebound to a real
//! generator. The statement lookup and the texture lookup are separate: passing
//! `c` as a texture argument resolves, calling `c()` does not.
//!
//! The positive texture control lives in `direct_texture_rebind.rs` and is not
//! repeated here. Each program below pins the same refusal: exactly one S001
//! naming the recorded callee `a`, with an `Unknown effect` message, and no
//! render graph. Both orderings are covered — `c` called directly after the
//! rebind, and `d` copied from `c` before the rebind. In both, S001 names the
//! binding that was called while its message pins the recorded callee `a`,
//! which is the identifier convention the existing tests use.

use noisemaker_dsl::Registry;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph, format_error};

/// The saved statement called after the callee is rebound to `noise`.
const SAVED_CALLED: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
let a = noise\n\
c().write(o0)\n\
render(o0)\n";

/// The same saved statement copied into `d` before the rebind, then called.
const COPIED_THEN_CALLED: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
let d = c\n\
let a = noise\n\
d().write(o0)\n\
render(o0)\n";

/// `(code, identifier, message, line, column)` for every diagnostic.
type Diag = (String, String, String, Option<f64>, Option<f64>);

fn diags(src: &str) -> Vec<Diag> {
    let registry = Registry::with_catalog();
    let compiled = noisemaker_dsl::compile(src, &registry)
        .unwrap_or_else(|err| panic!("compile failed:\n{src}\n{err}"));
    compiled
        .get("diagnostics")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|d| {
            let loc = d.get("location");
            (
                d.get("code").as_str().unwrap_or("").to_owned(),
                d.get("identifier").as_str().unwrap_or("").to_owned(),
                d.get("message").as_str().unwrap_or("").to_owned(),
                loc.get("line").as_f64(),
                loc.get("column").as_f64(),
            )
        })
        .collect()
}

/// Asserts the pinned refusal for `src` at `(line, column)` and that the graph
/// is not produced, whichever ordering produced the saved statement.
fn assert_refused(src: &str, called: &str, line: f64, column: f64) {
    let found = diags(src);
    let s001: Vec<&Diag> = found.iter().filter(|d| d.0 == "S001").collect();
    assert_eq!(
        s001.len(),
        1,
        "a saved statement must not resolve a second time: expected one S001, got {found:?}\nfor:\n{src}"
    );
    let (code, identifier, message, at_line, at_column) = s001[0];
    assert_eq!(code, "S001", "diagnostics: {found:?}");
    assert_eq!(
        identifier, called,
        "S001 names the binding that was called: {found:?}"
    );
    assert!(
        message.starts_with("Unknown effect: 'a'"),
        "S001 must refuse the recorded callee `a` as an effect: {message:?} in {found:?}"
    );
    assert_eq!(
        (*at_line, *at_column),
        (Some(line), Some(column)),
        "the refusal must land on the call: {found:?}"
    );

    let registry = Registry::with_catalog();
    assert!(
        compile_graph(src, &registry, &CompileOptions::default()).is_err(),
        "a graph must not compile from a saved statement lifted into an effect:\n{src}"
    );
}

/// `c` holds a call of `a`, so `c()` is not an effect lookup: after `let a =
/// noise` the call is still refused as `Unknown effect: 'a'` at the call site,
/// and no graph is produced.
#[test]
fn saved_statement_called_after_the_rebind_is_refused() {
    assert_refused(SAVED_CALLED, "c", 6.0, 1.0);
}

/// Copying the saved statement into `d` before the rebind does not give it a
/// callee to resolve later: `d()` is refused with the same `Unknown effect: 'a'`
/// and no graph, so the copy cannot borrow the rebound `a`.
#[test]
fn saved_statement_copied_before_the_rebind_is_refused_when_called() {
    assert_refused(COPIED_THEN_CALLED, "d", 7.0, 1.0);
}

/// The refusal is not a crash or a missing diagnostic: the compile step reports
/// the same S001 through the error formatter's text, and the caller sees an
/// error rather than an empty graph.
#[test]
fn refusal_reaches_the_caller_as_an_error() {
    let registry = Registry::with_catalog();
    let err = compile_graph(SAVED_CALLED, &registry, &CompileOptions::default())
        .expect_err("saved statement must not compile into an effect");
    let text = format_error(&err);
    assert!(
        text.contains("Unknown effect") && text.contains('a'),
        "error text must name the refused callee: {text:?}"
    );
}
