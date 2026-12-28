//! `{}` in expression position, nested braces, trailing commas and duplicate
//! keys.
//!
//! The 2.x DSL has no object-literal expression: `{ ... }` is a block (an
//! `if`/`elif`/`else`, `part`, `maybe` or subchain body), so a brace where a
//! value is expected is a syntax error, not an empty dict. Duplicate keys are
//! last-wins where the key is a keyword argument, and a duplicate subchain
//! argument is reported by the parser as `P009`.

use crate::lexer::{DiagnosticError, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options, subchain_argument_diagnostics};
use crate::{Registry, Value};

fn parse_src(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

fn parse_strict(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(
        &tokens,
        &Registry::new(),
        &ParseOptions::strict_subchain_arguments(),
    )
}

/// A whole program around `body`, so each case is a compilable source.
fn program(body: &str) -> String {
    format!("search synth\n{body}noise(seed: 1).write(o0)\nrender(o0)\n")
}

/// `(code, message, line, column)` of the parse failure.
fn failure(src: &str) -> (String, String, Option<f64>, Option<f64>) {
    let err = parse_src(src).expect_err("parse should fail");
    let d = err.diagnostic.expect("a syntax error carries a diagnostic");
    let (line, column) = d
        .location
        .map_or((None, None), |l| (Some(l.line), Some(l.column)));
    (d.code.to_owned(), d.message.to_owned(), line, column)
}

fn first_plan(ast: &Value) -> Value {
    ast.get("plans").at(0).clone()
}

fn len_of(node: &Value, key: &str) -> usize {
    node.get(key).as_array().map_or(0, Vec::len)
}

/// The number of a `{type: 'Number', value: n}` node, if it is one.
fn number_of(node: &Value) -> Option<f64> {
    match node.get("type").as_str() {
        Some("Number") => node.get("value").as_f64(),
        _ => None,
    }
}

#[test]
fn empty_braces_are_not_a_value() {
    // A keyword-argument value: the `:` has no expression after it.
    assert_eq!(
        failure(&program("noise(seed: {}).write(o0)\n")),
        (
            "P001".to_owned(),
            "Expected expression after '=' at line 2 col 13".to_owned(),
            Some(2.0),
            Some(13.0)
        )
    );
    // Inside an array literal the brace itself is the unexpected token.
    assert_eq!(
        failure(&program("noise(seed: [{}]).write(o0)\n")),
        (
            "P001".to_owned(),
            "Unexpected token LBRACE at line 2 col 14".to_owned(),
            Some(2.0),
            Some(14.0)
        )
    );
    assert_eq!(
        failure(&program("let opts = {}\n")).1,
        "Expected expression after '=' at line 2 col 12"
    );
    assert_eq!(
        failure(&program("{\n}\n")).1,
        "Expected identifier at line 2 col 1",
        "a bare block is not a statement"
    );
    // Neither a condition nor a later argument may be a brace.
    assert_eq!(
        failure(&program("if ({}) {}\n")).1,
        "Unexpected token LBRACE at line 2 col 5"
    );
    assert_eq!(
        failure(&program("noise(seed: 1, x: {})\n")).1,
        "Expected expression after '=' at line 2 col 19"
    );
    // A brace as a positional argument is the unexpected token itself.
    assert_eq!(
        failure(&program("noise({}).write(o0)\n")),
        (
            "P001".to_owned(),
            "Unexpected token LBRACE at line 2 col 7".to_owned(),
            Some(2.0),
            Some(7.0)
        )
    );
    // In the `write()` surface slot the brace reaches the surface check first.
    assert_eq!(
        failure(&program("noise(seed: 1).write({})\n")).0,
        "P005",
        "a brace is not a surface reference"
    );
    // A `let` in a nested body fails at the brace like a top-level one.
    assert_eq!(
        failure(&program("if (1) { let opts = {} }\n")).1,
        "Expected expression after '=' at line 2 col 21"
    );
}

#[test]
fn empty_braces_are_bodies_where_a_body_is_expected() {
    let ast = parse_src(&program("if (1) {} else {}\n")).expect("empty if bodies parse");
    let plan = first_plan(&ast);
    assert_eq!(plan.get("type").as_str(), Some("IfStmt"));
    assert_eq!((len_of(&plan, "then"), len_of(&plan, "else")), (0, 0));

    // Whitespace inside the braces changes nothing.
    let ast = parse_src(&program("if (1) { } else { }\n")).expect("empty if bodies parse");
    assert_eq!(len_of(&first_plan(&ast), "then"), 0);

    let ast = parse_src(&program("maybe(1) {\n}\n")).expect("an empty maybe body parses");
    assert_eq!(first_plan(&ast).get("type").as_str(), Some("MaybeStmt"));
    assert_eq!(len_of(&first_plan(&ast), "body"), 0);

    let ast = parse_src(&program("part p {}\n")).expect("an empty part body parses");
    assert_eq!(
        ast.get("parts").at(0).get("type").as_str(),
        Some("PartDecl")
    );
    assert_eq!(len_of(&ast.get("parts").at(0), "body"), 0);

    // A subchain body is the one brace block that may not be empty.
    assert_eq!(
        failure(&program(
            "noise(seed: 1).subchain(name: \"a\") {}.write(o0)\n"
        )),
        (
            "P006".to_owned(),
            "Subchain body cannot be empty at line 2 col 16".to_owned(),
            Some(2.0),
            Some(16.0)
        )
    );
}

#[test]
fn nested_braces_are_nested_bodies() {
    // A block inside a block is a statement, so it nests without an error.
    let ast = parse_src(&program("if (1) { if (0) {} }\n")).expect("nested bodies parse");
    let then = first_plan(&ast).get("then").at(0).clone();
    assert_eq!(then.get("type").as_str(), Some("IfStmt"));
    assert_eq!((len_of(&then, "then"), len_of(&then, "else")), (0, 0));

    // In value position the nesting is never reached: the outer brace fails.
    let (code, message, line, column) = failure(&program("let opts = {a: 1, b: {c: 2}}\n"));
    assert_eq!(
        (code.as_str(), line, column),
        ("P001", Some(2.0), Some(12.0))
    );
    assert_eq!(message, "Expected expression after '=' at line 2 col 12");

    // Nor is the inner brace of `{a: {}}` reported in preference to the outer.
    assert_eq!(
        failure(&program("let opts = {a: {}}\n")).1,
        "Expected expression after '=' at line 2 col 12"
    );
    // A brace nested in an array, in an argument, and in a subchain body all
    // fail at the brace, whatever the depth of the list around it.
    assert_eq!(
        failure(&program("noise(seed: [[{}]]).write(o0)\n")).1,
        "Unexpected token LBRACE at line 2 col 15"
    );
    assert_eq!(
        failure(&program("noise(seed: [{}]).write(o0)\n")).1,
        "Unexpected token LBRACE at line 2 col 14"
    );
    // A subchain argument is a string slot, not a value slot.
    assert_eq!(
        failure(&program(
            "noise(seed: 1).subchain(name: {}) { .palette() }.write(o0)\n"
        )),
        (
            "P006".to_owned(),
            "Expected string value for subchain name at line 2 col 31".to_owned(),
            Some(2.0),
            Some(31.0)
        )
    );
    assert_eq!(
        failure(&program("noise(seed: [noise(seed: {})]).write(o0)\n")).1,
        "Expected expression after '=' at line 2 col 26"
    );
    assert_eq!(
        failure(&program("part p { .noise(seed: {}) }\n")).1,
        "Expected expression after '=' at line 2 col 23"
    );
    let err = parse_src(&program("noise(seed: osc(speed: 1, wrap: {})).write(o0)\n"))
        .expect_err("parse should fail");
    assert_eq!(
        err.diagnostic.unwrap().message,
        "Expected expression after '=' at line 2 col 33"
    );
    // A call nests fine; only the brace is rejected.
    let ast = parse_src(&program("noise(seed: noise(seed: 2)).write(o0)\n"))
        .expect("a nested call is a value");
    let inner = first_plan(&ast)
        .get("chain")
        .at(0)
        .get("kwargs")
        .get("seed")
        .clone();
    assert_eq!(inner.get("type").as_str(), Some("Call"));
    assert_eq!(number_of(inner.get("kwargs").get("seed")), Some(2.0));
}

#[test]
fn trailing_commas_in_argument_and_array_lists() {
    let ast = parse_src(&program("noise(seed: 3,).write(o0)\n")).expect("a trailing comma parses");
    let call = first_plan(&ast).get("chain").at(0).clone();
    assert_eq!(number_of(call.get("kwargs").get("seed")), Some(3.0));

    let ast = parse_src(&program("noise(seed: [1, 2,]).write(o0)\n"))
        .expect("a trailing comma in an array literal parses");
    let seed = first_plan(&ast)
        .get("chain")
        .at(0)
        .get("kwargs")
        .get("seed")
        .clone();
    assert_eq!(seed.get("type").as_str(), Some("ArrayLiteral"));
    assert_eq!(len_of(&seed, "elements"), 2);

    // A nested call may carry one on either level.
    let ast = parse_src(&program("noise(seed: noise(seed: 2,),).write(o0)\n"))
        .expect("nested trailing commas parse");
    let inner = first_plan(&ast)
        .get("chain")
        .at(0)
        .get("kwargs")
        .get("seed")
        .clone();
    assert_eq!(number_of(inner.get("kwargs").get("seed")), Some(2.0));

    // An array keeps every element before its trailing comma, at both depths.
    let ast = parse_src(&program("noise(seed: [1, 2, 3,],).write(o0)\n"))
        .expect("a trailing comma at both levels parses");
    let seed = first_plan(&ast)
        .get("chain")
        .at(0)
        .get("kwargs")
        .get("seed")
        .clone();
    assert_eq!(len_of(&seed, "elements"), 3);

    // The `write()` id slot takes one `_id` and no trailing comma.
    assert_eq!(
        failure(&program("noise(seed: 1).write(o0, _id: \"a\",)\n")),
        (
            "P002".to_owned(),
            "Expect ')' at line 2 col 34".to_owned(),
            Some(2.0),
            Some(34.0)
        )
    );
    // The positional call form does not take one either.
    assert_eq!(
        failure(&program("noise(seed: 1).write(o0,)\n")).1,
        "Expect ')' at line 2 col 24"
    );
    // A trailing comma does not rescue an object literal.
    assert_eq!(
        failure(&program("let opts = {a: 1,}\n")).1,
        "Expected expression after '=' at line 2 col 12"
    );
}

#[test]
fn duplicate_call_keys_keep_the_last_value() {
    let ast = parse_src(&program("noise(seed: 1, seed: 3, seed: 2).write(o0)\n"))
        .expect("duplicate keyword arguments parse");
    let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    assert_eq!(
        number_of(kwargs.get("seed")),
        Some(2.0),
        "the last value wins"
    );
    let keys: Vec<String> = kwargs
        .as_object()
        .expect("kwargs is an object")
        .keys()
        .cloned()
        .collect();
    assert_eq!(keys, ["seed"], "a repeated key is stored once");

    // The same rule for a string value, and it is not an error.
    let ast = parse_src(&program(
        "noise(seed: 1, wrap: \"repeat\", wrap: \"mirror\").write(o0)\n",
    ))
    .expect("duplicate keyword arguments parse");
    assert_eq!(
        first_plan(&ast)
            .get("chain")
            .at(0)
            .get("kwargs")
            .get("wrap")
            .get("value")
            .as_str(),
        Some("mirror")
    );

    // `_seed` and `seed` are different keys, so both stay.
    let ast = parse_src(&program("noise(_seed: 1, _seed: 2, seed: 3).write(o0)\n"))
        .expect("duplicate seed keys parse");
    let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    assert_eq!(number_of(kwargs.get("_seed")), Some(2.0));
    assert_eq!(number_of(kwargs.get("seed")), Some(3.0));

    // Each call's kwargs object is deduplicated on its own.
    let ast = parse_src(&program("noise(seed: noise(seed: 1, seed: 2)).write(o0)\n"))
        .expect("a duplicate inside a nested call parses");
    let outer = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    assert_eq!(
        number_of(outer.get("seed").get("kwargs").get("seed")),
        Some(2.0)
    );
    assert_eq!(
        outer.get("seed").get("kwargs").as_object().map(|m| m.len()),
        Some(1)
    );
}

#[test]
fn duplicate_subchain_argument_is_reported() {
    let src =
        program("noise(seed: 1).subchain(name: \"a\", name: \"b\") { .palette() }.write(o0)\n");

    // The default mode accepts it, keeps the last value, and attaches a P009
    // warning to the Subchain node.
    let ast = parse_src(&src).expect("the default mode accepts a duplicate argument");
    let subchain = first_plan(&ast).get("chain").at(1).clone();
    assert_eq!(subchain.get("type").as_str(), Some("Subchain"));
    assert_eq!(subchain.get("name").as_str(), Some("b"));
    let reports = subchain_argument_diagnostics(&subchain);
    assert_eq!(
        reports
            .at(0)
            .get("code")
            .as_str()
            .expect("a report carries a code"),
        "P009",
        "P009 is the duplicate subchain argument"
    );
    assert_eq!(reports.at(0).get("severity").as_str(), Some("warning"));
    assert_eq!(
        reports.at(0).get("message").as_str(),
        Some("Duplicate subchain argument 'name' at line 2 col 36. The last value wins.")
    );
    assert_eq!(
        reports.at(0).get("location").to_json().unwrap_or_default(),
        r#"{"line":2,"column":36}"#
    );

    // `strict` raises the duplicate as a syntax error, and no AST comes back.
    let err = parse_strict(&src).expect_err("strict mode rejects a duplicate argument");
    let d = err.diagnostic.expect("a syntax error carries a diagnostic");
    assert_eq!((d.code, d.stage, d.severity), ("P009", "parser", "error"));
    assert_eq!(
        d.message,
        "Duplicate subchain argument 'name' at line 2 col 36. The last value wins."
    );
    assert_eq!(d.span.map(|s| (s.start, s.end)), Some((48.0, 52.0)));

    // A duplicated `_id` on `write()` is not a second id: parsing stops at it.
    assert_eq!(
        failure(&program(
            "noise(seed: 1).write(o0, _id: \"a\", _id: \"b\")\n"
        ))
        .0,
        "P002",
        "write() takes a single _id"
    );
}

#[test]
fn empty_array_literal_is_the_empty_list_form() {
    // `[]` is a value where `{}` is not: the empty list is the one empty
    // bracketed literal in expression position.
    let ast = parse_src(&program("noise(seed: []).write(o0)\n")).expect("an empty array parses");
    let seed = first_plan(&ast)
        .get("chain")
        .at(0)
        .get("kwargs")
        .get("seed")
        .clone();
    assert_eq!(seed.get("type").as_str(), Some("ArrayLiteral"));
    assert_eq!(len_of(&seed, "elements"), 0);

    // Nested and argument-level empty lists are values too, and an object
    // literal inside one still fails at its brace.
    let ast =
        parse_src(&program("noise(seed: [[]]).write(o0)\n")).expect("a nested empty array parses");
    let seed = first_plan(&ast)
        .get("chain")
        .at(0)
        .get("kwargs")
        .get("seed")
        .clone();
    assert_eq!(len_of(&seed.get("elements").at(0), "elements"), 0);
    assert_eq!(
        failure(&program("noise(seed: [{}]).write(o0)\n")).1,
        "Unexpected token LBRACE at line 2 col 14"
    );
}

#[test]
fn subchain_arguments_allow_a_trailing_comma_and_report_one_duplicate_each() {
    // The subchain argument list accepts a trailing comma like a call.
    let src =
        program("noise(seed: 1).subchain(id: \"x\", name: \"a\",) { .palette() }.write(o0)\n");
    let ast = parse_src(&src).expect("a trailing comma in subchain arguments parses");
    let subchain = first_plan(&ast).get("chain").at(1).clone();
    assert_eq!(subchain.get("name").as_str(), Some("a"));
    assert_eq!(subchain.get("id").as_str(), Some("x"));
    assert_eq!(
        subchain_argument_diagnostics(&subchain)
            .as_array()
            .map_or(0, Vec::len),
        0
    );

    // Three occurrences of one key give two reports, each at its own token.
    let src = program(
        "noise(seed: 1).subchain(name: \"a\", name: \"b\", name: \"c\") { .palette() }.write(o0)\n",
    );
    let ast = parse_src(&src).expect("duplicates parse in the default mode");
    let subchain = first_plan(&ast).get("chain").at(1).clone();
    assert_eq!(subchain.get("name").as_str(), Some("c"));
    let reports = subchain_argument_diagnostics(&subchain);
    assert_eq!(reports.as_array().map_or(0, Vec::len), 2);
    let columns: Vec<f64> = (0..2)
        .map(|i| {
            reports
                .at(i)
                .get("location")
                .get("column")
                .as_f64()
                .expect("a report carries a column")
        })
        .collect();
    assert_eq!(columns, [36.0, 47.0]);
}
