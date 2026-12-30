//! W26 Phase 2 `scene.transparency` / `scene.nonSolid` surface: the
//! `.blend(mode: "alpha"|"add", opacity)` modifier on a material's paint
//! sub-chain, and the `billboard()` / `sprite()` / `line()` / `ribbon()` /
//! `mesh().wireframe(width:)` non-solid calls.
//!
//! These chains are parsed, not registered: `Registry::new()` (the reference's
//! built-in namespace table) accepts every shape here, so a chain that hangs
//! together syntactically reaches the validator intact. The parser keeps each
//! modifier's keyword arguments as nodes in the AST — a nested `Chain` for a
//! paint sub-chain, nested `ArrayLiteral`s for `points` — so a dropped or
//! mis-associated argument shows up as a shape mismatch rather than as a
//! generic accept.

use crate::lexer::lex_with_diagnostics;
use crate::parser::{ParseOptions, parse_with_options};
use crate::registry::Registry;
use crate::value::Value;

fn parse(src: &str) -> Value {
    let tokens = lex_with_diagnostics(src).unwrap_or_else(|e| panic!("lexing {src:?}: {e}"));
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
        .unwrap_or_else(|e| panic!("parsing {src:?}: {e:?}"))
}

/// The chain of the program's first plan.
fn chain(src: &str) -> Vec<Value> {
    parse(src)
        .get("plans")
        .at(0)
        .get("chain")
        .as_array()
        .cloned()
        .unwrap_or_else(|| panic!("no chain for {src:?}"))
}

/// `(effect name, keyword arguments)` of one chain node.
fn call(node: &Value) -> (String, Value) {
    (
        node.get("name").as_str().unwrap_or_default().to_owned(),
        node.get("kwargs").clone(),
    )
}

/// The value of an AST `Number` node (`{"type": "Number", "value": ..}`).
fn number(value: &Value) -> f64 {
    value
        .get("value")
        .as_f64()
        .unwrap_or_else(|| panic!("expected a Number node, got {value:?}"))
}

/// The values of an AST `ArrayLiteral` node's `elements`.
fn numbers(value: &Value) -> Vec<f64> {
    assert_eq!(
        value.get("type").as_str(),
        Some("ArrayLiteral"),
        "{value:?}"
    );
    value
        .get("elements")
        .as_array()
        .map(|items| items.iter().map(number).collect())
        .unwrap_or_else(|| panic!("expected an ArrayLiteral, got {value:?}"))
}

/// The `value` of an AST `String` node.
fn string(value: &Value) -> &str {
    assert_eq!(value.get("type").as_str(), Some("String"), "{value:?}");
    value
        .get("value")
        .as_str()
        .unwrap_or_else(|| panic!("expected a String node, got {value:?}"))
}

/// `[1, 0.5, 0.2]` under `solid(color:)`.
#[test]
fn blend_alpha_paint_subchain_keeps_color_and_opacity() {
    let chain = chain(
        "search render\nmesh(\"sphere\").material(solid(color: [1, 0.5, 0.2]).blend(mode: \"alpha\", opacity: 0.5)).write(o0)",
    );
    let names: Vec<&str> = chain
        .iter()
        .map(|n| n.get("type").as_str().unwrap_or("?"))
        .collect();
    assert_eq!(names, ["Call", "Call", "Write"], "{chain:?}");

    let (mesh, kwargs) = call(&chain[0]);
    assert_eq!(mesh, "mesh");
    assert_eq!(kwargs, Value::Undefined, "mesh() takes a positional name");
    assert_eq!(
        string(&chain[0].get("args").at(0)),
        "sphere",
        "the paint sub-chain follows the mesh argument"
    );

    // `material()`'s single argument is the nested paint chain.
    let (material, kwargs) = call(&chain[1]);
    assert_eq!(material, "material");
    assert_eq!(
        kwargs,
        Value::Undefined,
        "material() takes the paint chain only"
    );
    let paint = chain[1].get("args").at(0);
    assert_eq!(paint.get("type").as_str(), Some("Chain"));
    let paint_chain = paint.get("chain").as_array().cloned().expect("paint steps");

    let (solid, solid_kwargs) = call(&paint_chain[0]);
    assert_eq!(solid, "solid");
    assert_eq!(
        numbers(&solid_kwargs.get("color")),
        vec![1.0, 0.5, 0.2],
        "the paint color stays a three-element array"
    );

    let (blend, blend_kwargs) = call(&paint_chain[1]);
    assert_eq!(blend, "blend");
    assert_eq!(string(&blend_kwargs.get("mode")), "alpha");
    assert_eq!(number(&blend_kwargs.get("opacity")), 0.5);
    // The modifier keeps its own source location (the `.blend` receiver).
    let loc = paint_chain[1].get("loc");
    assert_eq!(loc.get("line").as_f64(), Some(2.0));
    assert_eq!(loc.get("col").as_f64(), Some(53.0));
}

/// `mode: "add"` is an ordinary string argument, not an enum literal.
#[test]
fn blend_add_mode_stays_a_string() {
    let chain = chain(
        "search render\nsolid(color: [1, 0.5, 0.2]).blend(mode: \"add\", opacity: 0.25).write(o0)",
    );
    let (name, _) = call(&chain[0]);
    assert_eq!(name, "solid");
    let (blend, kwargs) = call(&chain[1]);
    assert_eq!(blend, "blend");
    assert_eq!(string(&kwargs.get("mode")), "add");
    assert_eq!(number(&kwargs.get("opacity")), 0.25);
}

/// `billboard(width:, height:)` / `sprite(size:)` keep their numeric sizes.
#[test]
fn billboard_and_sprite_sizes_parse() {
    let billboard = chain("search render\nbillboard(width: 0.5, height: 0.5)");
    let (name, kwargs) = call(&billboard[0]);
    assert_eq!(name, "billboard");
    assert_eq!(number(&kwargs.get("width")), 0.5);
    assert_eq!(number(&kwargs.get("height")), 0.5);

    let sprite = chain("search render\nsprite(size: 0.3)");
    let (name, kwargs) = call(&sprite[0]);
    assert_eq!(name, "sprite");
    assert_eq!(number(&kwargs.get("size")), 0.3);
}

/// `line(points: [[...], [...]], width:)`: two nested point literals.
#[test]
fn line_points_nest_as_array_literals() {
    let line = chain("search render\nline(points: [[0,0,0],[1,1,0]], width: 2)");
    let (name, kwargs) = call(&line[0]);
    assert_eq!(name, "line");
    let points = kwargs.get("points");
    assert_eq!(points.get("type").as_str(), Some("ArrayLiteral"));
    let rows = points.get("elements").as_array().cloned().expect("rows");
    assert_eq!(rows.len(), 2, "{points:?}");
    assert_eq!(numbers(&rows[0]), vec![0.0, 0.0, 0.0]);
    assert_eq!(numbers(&rows[1]), vec![1.0, 1.0, 0.0]);
    assert_eq!(number(&kwargs.get("width")), 2.0);
}

/// `ribbon(points: <three points>, width: 0.2)`.
#[test]
fn ribbon_keeps_three_points_and_width() {
    let src =
        "search render\nribbon(\n  points: [[0,0,0],[1,0,0],[2,1,0]],\n  width: 0.2,\n).write(o0)";
    let steps = chain(src);
    let (name, kwargs) = call(&steps[0]);
    assert_eq!(name, "ribbon");
    let rows = kwargs
        .get("points")
        .get("elements")
        .as_array()
        .cloned()
        .expect("rows");
    assert_eq!(rows.len(), 3, "a trailing comma after the last point");
    assert_eq!(numbers(&rows[2]), vec![2.0, 1.0, 0.0]);
    assert_eq!(number(&kwargs.get("width")), 0.2);
    // The task's single-line spelling parses to the same shape (the source
    // locations differ, so compare the numeric rows).
    let flat = chain("search render\nribbon(points: [[0,0,0],[1,0,0],[2,1,0]], width: 0.2)");
    let flat_kwargs = call(&flat[0]).1;
    let flat_rows = flat_kwargs
        .get("points")
        .get("elements")
        .as_array()
        .cloned()
        .expect("rows");
    assert_eq!(flat_rows.len(), 3);
    for (flat_row, row) in flat_rows.iter().zip(&rows) {
        assert_eq!(numbers(flat_row), numbers(row));
    }
    assert_eq!(number(&flat_kwargs.get("width")), 0.2);
}

/// `mesh("box").wireframe(width: 1.5)` chains the modifier after the literal.
#[test]
fn wireframe_chains_after_mesh_with_width() {
    let chain = chain("search render\nmesh(\"box\").wireframe(width: 1.5)");
    let names: Vec<String> = chain.iter().map(|n| call(n).0).collect();
    assert_eq!(names, ["mesh", "wireframe"], "{chain:?}");
    assert_eq!(string(&chain[0].get("args").at(0)), "box");
    assert_eq!(number(&call(&chain[1]).1.get("width")), 1.5);
}

/// The whole Phase 2 block parses as one program: six statements, no
/// diagnostics, and every chain in source order.
#[test]
fn canonical_phase2_program_parses_cleanly() {
    let src = "\
search render

mesh(\"sphere\").material(solid(color: [1, 0.5, 0.2]).blend(mode: \"alpha\", opacity: 0.5)).write(o0)
billboard(width: 0.5, height: 0.5)
sprite(size: 0.3)
line(points: [[0,0,0],[1,1,0]], width: 2)
ribbon(points: [[0,0,0],[1,0,0],[2,1,0]], width: 0.2)
mesh(\"box\").wireframe(width: 1.5)
render(o0)
";
    let program = parse(src);
    let plans = program.get("plans").as_array().cloned().expect("plans");
    let heads: Vec<String> = plans
        .iter()
        .map(|plan| call(&plan.get("chain").at(0)).0)
        .collect();
    assert_eq!(
        heads,
        ["mesh", "billboard", "sprite", "line", "ribbon", "mesh"],
        "one chain per statement, in order"
    );
    let steps: Vec<usize> = plans
        .iter()
        .map(|plan| plan.get("chain").as_array().map_or(0, Vec::len))
        .collect();
    assert_eq!(steps, [3, 1, 1, 1, 1, 2]);
}

/// A `solid().blend()` sub-chain also parses when it is the statement head,
/// so the failure mode of a bad modifier is the chain's own, not the nesting.
#[test]
fn blend_at_statement_head_parses() {
    let chain = chain("search render\nsolid().blend(mode: \"alpha\").write(o0)");
    let names: Vec<String> = chain.iter().map(|n| call(n).0).collect();
    assert_eq!(names, ["solid", "blend", ""], "the last step is Write");
    assert_eq!(chain[2].get("type").as_str(), Some("Write"));
    assert_eq!(chain[2].get("surface").get("name").as_str(), Some("o0"));
    assert_eq!(string(&call(&chain[1]).1.get("mode")), "alpha");
}
