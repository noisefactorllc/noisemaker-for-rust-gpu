//! 2.x W26 Phase 2: the 2D filter `.scatter()` modifier and a `scene()`-nested
//! `scatter(...)` layout coexisting in one program.
//!
//! `scene`, `iterate` and `scatter` are ordinary `Call` names in the parser
//! (`crates/noisemaker-dsl/src/parser.rs` has no scene-specific handling); a
//! nested `scatter(...)` is dispatched by its position: a chain link after a
//! surface is the 2D filter modifier, a `scene()` argument is the layout. This
//! file pins both readings, the card's canonical oracle program, and the
//! `lang.mixedArguments` boundary that still applies inside either one.
//!
//! The boundary is [`Parser::at_trailing_effect_arg`]: a nested call (or the
//! `() => o0` binder) after keywords is the call's own trailing argument, while
//! a bare value (`o1`, `3`, `[1, 2]`) is still the pinned `P007` error.

use crate::lexer::{DiagnosticError, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};
use crate::registry::Registry;
use crate::value::Value;

fn parse(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

fn parse_ok(src: &str) -> Value {
    parse(src).unwrap_or_else(|e| panic!("parsing {src:?}: {e:?}"))
}

/// `(code, message)` of the parse failure.
fn failure(src: &str) -> (String, String) {
    let err = parse(src).expect_err("parse should fail");
    let d = err.diagnostic.expect("a syntax error carries a diagnostic");
    (d.code.to_owned(), d.message.to_owned())
}

/// The chain of the program's first plan.
fn chain(src: &str) -> Vec<Value> {
    parse_ok(src)
        .get("plans")
        .at(0)
        .get("chain")
        .as_array()
        .cloned()
        .unwrap_or_else(|| panic!("no chain for {src:?}"))
}

/// Step names; a `Write` step carries no `name`, it is the `write()` link.
fn names(nodes: &[Value]) -> Vec<String> {
    nodes
        .iter()
        .map(|n| match n.get("type").as_str() {
            Some("Write") => "write".to_owned(),
            _ => n.get("name").as_str().unwrap_or_default().to_owned(),
        })
        .collect()
}

fn args_of(node: &Value) -> Vec<Value> {
    node.get("args").as_array().cloned().unwrap_or_default()
}

/// The `("type", "name")` pairs of a node list, for nesting comparisons.
fn kinds(nodes: &[Value]) -> Vec<(String, String)> {
    nodes
        .iter()
        .map(|n| {
            (
                n.get("type").as_str().unwrap_or_default().to_owned(),
                n.get("name").as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

const FILTER_PROGRAM: &str =
    "search synth, filter\ngradient().scatter(radius: 2).write(o1)\nrender(o1)\n";
const SCENE_PROGRAM: &str =
    "search synth, filter\nscene(scatter(layout: \"cloud\", count: 3)).write(o0)\nrender(o0)\n";
/// The card's canonical oracle program, verbatim: the 2D filter `.scatter()` on
/// its own output plus the `scene(scatter(...))` layout whose geometry is the
/// trailing nested call of `scatter(...)`, after `layout:`/`count:`.
const CANONICAL_ORACLE: &str = "search synth, filter\n\
gradient().scatter(radius: 2).write(o1)\n\
scene(scatter(layout: \"cloud\", count: 3, mesh(\"box\").material(surface(o1)))).write(o0)\n\
render(o0)\n";
/// The same layout under an `iterate(scatter: 3)` plan.
const ITERATE_ORACLE: &str = "search synth, filter\n\
iterate(scatter: 3, scene(scatter(layout: \"cloud\", count: 3, mesh(\"box\").material(surface(o1))))).write(o0)\n\
render(o0)\n";

#[test]
fn filter_scatter_is_a_keyword_call_in_a_chain() {
    let steps = chain(FILTER_PROGRAM);
    assert_eq!(names(&steps), vec!["gradient", "scatter", "write"]);
    let scatter = &steps[1];
    assert!(args_of(scatter).is_empty(), "{scatter:?}");
    assert_eq!(
        scatter.get("kwargs").get("radius").get("value").as_f64(),
        Some(2.0)
    );
}

#[test]
fn scene_scatter_nests_as_a_positional_call_with_keywords() {
    let steps = chain(SCENE_PROGRAM);
    assert_eq!(names(&steps), vec!["scene", "write"]);
    let layouts = args_of(&steps[0]);
    assert_eq!(layouts.len(), 1, "{layouts:?}");
    assert_eq!(layouts[0].get("type").as_str(), Some("Call"));
    assert_eq!(names(&layouts[0..1]), vec!["scatter"]);
    let kwargs = layouts[0].get("kwargs").clone();
    assert_eq!(
        kwargs.get("layout").get("value").as_str(),
        Some("cloud"),
        "{kwargs:?}"
    );
    assert_eq!(kwargs.get("count").get("value").as_f64(), Some(3.0));
}

#[test]
fn canonical_oracle_parses_both_scatter_forms() {
    // `gradient().scatter(radius: 2)` is the 2D filter link; the `scatter(...)`
    // inside `scene(...)` is the layout, and its geometry is the trailing nested
    // call the 2.x oracle writes after the keywords.
    let ast = parse_ok(CANONICAL_ORACLE);
    let plans = ast.get("plans").as_array().cloned().expect("plans");
    assert_eq!(plans.len(), 2, "{plans:?}");
    assert_eq!(
        names(
            &plans[0]
                .get("chain")
                .as_array()
                .cloned()
                .unwrap_or_default()
        ),
        vec!["gradient", "scatter", "write"]
    );
    assert_eq!(
        plans[0]
            .get("chain")
            .at(1)
            .get("kwargs")
            .get("radius")
            .get("value")
            .as_f64(),
        Some(2.0)
    );
    assert_eq!(
        names(
            &plans[1]
                .get("chain")
                .as_array()
                .cloned()
                .unwrap_or_default()
        ),
        vec!["scene", "write"]
    );
    // scene(scatter(layout:, count:, mesh(..).material(surface(o1))))
    let layouts = args_of(&plans[1].get("chain").at(0));
    assert_eq!(layouts.len(), 1, "{layouts:?}");
    assert_eq!(
        kinds(&layouts[0..1]),
        vec![("Call".into(), "scatter".into())]
    );
    let kwargs = layouts[0].get("kwargs").clone();
    assert_eq!(kwargs.get("layout").get("value").as_str(), Some("cloud"));
    assert_eq!(kwargs.get("count").get("value").as_f64(), Some(3.0));
    // The geometry is the nested trailing argument, not a keyword.
    let geometry = args_of(&layouts[0]);
    assert_eq!(geometry.len(), 1, "{geometry:?}");
    assert_eq!(
        kinds(&geometry),
        vec![("Chain".into(), String::new())],
        "the geometry chain is one positional argument of scatter()"
    );
    let geometry_chain = geometry[0].get("chain").as_array().cloned().expect("steps");
    assert_eq!(names(&geometry_chain), vec!["mesh", "material"]);
    // `material(surface(o1))` reads the 2D scatter output.
    let paint = args_of(&geometry_chain[1]);
    assert_eq!(kinds(&paint), vec![("Call".into(), "surface".into())]);
    assert_eq!(paint[0].get("args").at(0).get("name").as_str(), Some("o1"));
}

#[test]
fn iterate_scatter_oracle_keeps_layout_and_geometry() {
    let steps = chain(ITERATE_ORACLE);
    assert_eq!(names(&steps), vec!["iterate", "write"]);
    let iterate = &steps[0];
    assert_eq!(
        iterate.get("kwargs").get("scatter").get("value").as_f64(),
        Some(3.0)
    );
    let scenes = args_of(iterate);
    assert_eq!(kinds(&scenes), vec![("Call".into(), "scene".into())]);
    let layouts = args_of(&scenes[0]);
    assert_eq!(kinds(&layouts), vec![("Call".into(), "scatter".into())]);
    assert_eq!(args_of(&layouts[0]).len(), 1, "geometry stays nested");
}

#[test]
fn iterate_scatter_keyword_alone_parses() {
    let steps = chain("search synth, filter\niterate(scatter: 3).write(o0)\nrender(o0)\n");
    assert_eq!(names(&steps), vec!["iterate", "write"]);
    assert_eq!(
        steps[0].get("kwargs").get("scatter").get("value").as_f64(),
        Some(3.0)
    );
}

#[test]
fn filter_scatter_still_rejects_a_bare_value_after_keywords() {
    // `lang.mixedArguments`: unchanged for a 2D `.scatter()`; the token is the
    // bare `3` at col 28.
    let (code, message) = failure("search synth\nnoise().scatter(radius: 2, 3).write(o0)\n");
    assert_eq!(code, "P007");
    assert_eq!(
        message,
        "Cannot mix positional and keyword arguments at line 2 col 28"
    );
}

#[test]
fn layout_scatter_still_rejects_a_bare_reference_after_keywords() {
    // The exemption is the trailing *call*; a plain reference is not one, so
    // the same error is reported inside the layout call, at col 42.
    let (code, message) =
        failure("search synth\nscene(scatter(layout: \"cloud\", count: 3, o1)).write(o0)\n");
    assert_eq!(code, "P007");
    assert_eq!(
        message,
        "Cannot mix positional and keyword arguments at line 2 col 42"
    );
}

#[test]
fn keyword_after_a_positional_layout_value_is_still_p007() {
    let (code, message) = failure("search synth\nscene(scatter(\"cloud\", count: 3)).write(o0)\n");
    assert_eq!(code, "P007");
    assert_eq!(
        message,
        "Cannot mix positional and keyword arguments at line 2 col 24"
    );
}

#[test]
fn scene_scatter_all_positional_is_accepted() {
    let steps = chain("search synth\nscene(scatter(\"cloud\", 3)).write(o0)\nrender(o0)\n");
    let layouts = args_of(&steps[0]);
    assert_eq!(layouts.len(), 1);
    assert_eq!(names(&layouts[0..1]), vec!["scatter"]);
    assert_eq!(
        layouts[0].get("args").as_array().map(|a| a
            .iter()
            .map(|v| v.get("type").as_str().unwrap_or("").to_owned())
            .collect::<Vec<_>>()),
        Some(vec!["String".to_owned(), "Number".to_owned()])
    );
}
