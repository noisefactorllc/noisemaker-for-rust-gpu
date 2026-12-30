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

/// An argument list is the DSL's object literal: `name: value` properties inside
/// a call's `(...)`. These pin what such a literal accepts and what it cannot.
#[test]
fn argument_lists_carry_object_literal_values() {
    // Empty: a call with no properties at all.
    let ast = parse_src(&program("noise().write(o0)\n")).expect("an empty argument list parses");
    let call = first_plan(&ast).get("chain").at(0).clone();
    assert_eq!(call.get("type").as_str(), Some("Call"));
    assert_eq!(len_of(&call, "args"), 0);
    assert!(
        call.get("kwargs").is_undefined(),
        "an empty literal has no kwargs member at all"
    );

    // Single property, then several kinds of value in one list.
    let ast = parse_src(&program("noise(seed: 4).write(o0)\n")).expect("one property parses");
    assert_eq!(
        number_of(
            first_plan(&ast)
                .get("chain")
                .at(0)
                .get("kwargs")
                .get("seed")
        ),
        Some(4.0)
    );

    let ast = parse_src(&program(
        "noise(seed: 1 + 2 * 3, scale: [1, 2], wrap: \"mirror\").write(o0)\n",
    ))
    .expect("arithmetic, array and string values parse");
    let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    let keys: Vec<&str> = kwargs
        .as_object()
        .expect("kwargs is an object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, ["seed", "scale", "wrap"], "source order is kept");
    assert_eq!(number_of(kwargs.get("seed")), Some(7.0), "folded");
    assert_eq!(
        kwargs.get("scale").get("type").as_str(),
        Some("ArrayLiteral")
    );
    assert_eq!(len_of(kwargs.get("scale"), "elements"), 2);
    assert_eq!(kwargs.get("wrap").get("value").as_str(), Some("mirror"));
}

#[test]
fn nested_calls_are_nested_literals() {
    let ast = parse_src(&program(
        "noise(seed: noise(seed: 2, scale: [3]), wrap: noise()).write(o0)\n",
    ))
    .expect("a call as a value is a nested literal");
    let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    let inner = kwargs.get("seed").clone();
    assert_eq!(inner.get("type").as_str(), Some("Call"));
    assert_eq!(number_of(inner.get("kwargs").get("seed")), Some(2.0));
    assert_eq!(len_of(inner.get("kwargs").get("scale"), "elements"), 1);
    let empty = kwargs.get("wrap").clone();
    assert_eq!(empty.get("type").as_str(), Some("Call"));
    assert_eq!(len_of(&empty, "args"), 0);
    assert!(empty.get("kwargs").is_undefined(), "a nested empty literal");
}

#[test]
fn object_literal_trailing_comma_and_its_limits() {
    // One trailing comma: accepted, and it adds no property.
    let ast = parse_src(&program("noise(seed: 1, scale: 2,).write(o0)\n"))
        .expect("a trailing comma parses");
    let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    assert_eq!(kwargs.as_object().map(|m| m.len()), Some(2));
    assert_eq!(number_of(kwargs.get("scale")), Some(2.0));

    // A nested literal takes one at either level.
    let ast = parse_src(&program("noise(seed: noise(scale: 2,),).write(o0)\n"))
        .expect("nested trailing commas parse");
    let inner = first_plan(&ast)
        .get("chain")
        .at(0)
        .get("kwargs")
        .get("seed")
        .clone();
    assert_eq!(number_of(inner.get("kwargs").get("scale")), Some(2.0));

    // Two in a row is an empty slot, not a trailing comma.
    assert_eq!(
        failure(&program("noise(seed: 1,,).write(o0)\n")),
        (
            "P001".to_owned(),
            "Unexpected token COMMA at line 2 col 15".to_owned(),
            Some(2.0),
            Some(15.0)
        )
    );
}

#[test]
fn prototype_and_dunder_keys_are_plain_own_properties() {
    // Every `Object.prototype` member parses as an ordinary property and stays
    // an own, enumerable key: `__proto__` does not become a prototype.
    for key in [
        "__proto__",
        "constructor",
        "toString",
        "valueOf",
        "hasOwnProperty",
        "prototype",
    ] {
        let src = program(&format!("noise({key}: 5).write(o0)\n"));
        let ast = parse_src(&src).unwrap_or_else(|e| panic!("{key} should parse: {e:?}"));
        let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
        assert_eq!(
            kwargs
                .as_object()
                .expect("kwargs is an object")
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [key],
            "{key} is stored as its own key"
        );
        assert_eq!(
            number_of(kwargs.get(key)),
            Some(5.0),
            "{key} keeps its value"
        );
    }

    // Last value wins, and a repeated key is stored once, in first-seen order.
    let ast = parse_src(&program(
        "noise(__proto__: 1, toString: 2, toString: 3, __proto__: 4).write(o0)\n",
    ))
    .expect("duplicate dunder keys parse");
    let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    assert_eq!(
        kwargs
            .as_object()
            .expect("kwargs is an object")
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["__proto__", "toString"]
    );
    assert_eq!(number_of(kwargs.get("__proto__")), Some(4.0));
    assert_eq!(number_of(kwargs.get("toString")), Some(3.0));
    // No inherited read: a key the literal never names is `undefined`.
    assert!(kwargs.get("nope").is_undefined());
    assert!(kwargs.get("constructor").is_undefined());
}

#[test]
fn object_literal_brace_shape_errors_are_p001() {
    // A brace where a property value belongs, and a brace inside an array
    // element, leave the key without a value.
    for (body, message, column) in [
        (
            "noise(seed: {a: 1}).write(o0)\n",
            "Expected expression after '=' at line 2 col 13",
            13.0,
        ),
        (
            "noise(seed: {}).write(o0)\n",
            "Expected expression after '=' at line 2 col 13",
            13.0,
        ),
        (
            "noise(seed: [{}]).write(o0)\n",
            "Unexpected token LBRACE at line 2 col 14",
            14.0,
        ),
        (
            "let opts = {}\n",
            "Expected expression after '=' at line 2 col 12",
            12.0,
        ),
        (
            "let opts = {a: 1}\n",
            "Expected expression after '=' at line 2 col 12",
            12.0,
        ),
        (
            "let opts = {a: 1, b: {c: 2},}\n",
            "Expected expression after '=' at line 2 col 12",
            12.0,
        ),
    ] {
        assert_eq!(
            failure(&program(body)),
            (
                "P001".to_owned(),
                message.to_owned(),
                Some(2.0),
                Some(column)
            ),
            "{body:?}"
        );
    }
}

#[test]
fn object_literal_name_and_separator_errors_are_p002_not_p001() {
    // A non-IDENT property name and a missing `:` never enter the keyword
    // branch, so the list stops right after `(`.
    for (body, message, column) in [
        ("noise(1: 2).write(o0)\n", "Expect ')' at line 2 col 8", 8.0),
        (
            "noise(\"s\": 1).write(o0)\n",
            "Expect ')' at line 2 col 10",
            10.0,
        ),
        (
            "noise(seed 1).write(o0)\n",
            "Expect ')' at line 2 col 12",
            12.0,
        ),
    ] {
        assert_eq!(
            failure(&program(body)),
            (
                "P002".to_owned(),
                message.to_owned(),
                Some(2.0),
                Some(column)
            ),
            "{body:?}"
        );
    }

    // An unclosed `{` runs past the `)`, so the missing token is reported at the
    // next line's first column; the brace itself is P001 first.
    assert_eq!(
        failure(&program("noise(seed: {a: 1).write(o0)\n")).0,
        "P001",
        "the brace is reported before the unbalanced paren"
    );
    assert_eq!(
        failure(&program("noise(seed: 1\nnoise(scale: 2).write(o0)\n")),
        (
            "P002".to_owned(),
            "Expect ')' at line 3 col 1".to_owned(),
            Some(3.0),
            Some(1.0)
        )
    );

    // A duplicate key is never a shape error in the default mode.
    let ast =
        parse_src(&program("noise(seed: 1, seed: 2).write(o0)\n")).expect("a duplicate key parses");
    assert_eq!(
        number_of(
            first_plan(&ast)
                .get("chain")
                .at(0)
                .get("kwargs")
                .get("seed")
        ),
        Some(2.0)
    );
    assert_eq!(
        failure(&program("noise(seed: 1, seed 2).write(o0)\n")).1,
        "Cannot mix positional and keyword arguments at line 2 col 16"
    );
}

#[test]
fn object_literal_value_slot_errors_are_p001() {
    // A colon where the property name belongs, a separator with no value, and
    // a comma with no slot before it all fail inside the list, so they are P001
    // at the offending token rather than the closing-parenthesis P002.
    for (body, message, column) in [
        ("noise(: 2).write(o0)\n", "Unexpected token COLON", 7.0),
        ("noise(,seed: 1).write(o0)\n", "Unexpected token COMMA", 7.0),
        (
            "noise(seed: ).write(o0)\n",
            "Expected expression after '='",
            13.0,
        ),
    ] {
        assert_eq!(
            failure(&program(body)),
            (
                "P001".to_owned(),
                format!("{message} at line 2 col {column}"),
                Some(2.0),
                Some(column)
            ),
            "{body:?}"
        );
    }

    // An unclosed `{` in the value slot is reported at the brace, before the
    // list's missing `)` is noticed, and the same holds at EOF.
    for body in ["noise(seed: {a: 1).write(o0)\n", "noise(seed: {\n"] {
        assert_eq!(
            failure(&program(body)),
            (
                "P001".to_owned(),
                "Expected expression after '=' at line 2 col 13".to_owned(),
                Some(2.0),
                Some(13.0)
            ),
            "{body:?}"
        );
    }
}

#[test]
fn object_literals_accept_comments_and_trailing_commas_around_repeats() {
    // A trailing comma after a repeated key: the repeat still folds, and the
    // comma adds no slot of its own.
    let ast = parse_src(&program("noise(scale: 2, seed: 1, seed: 3,).write(o0)\n"))
        .expect("a trailing comma after a repeat parses");
    let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    assert_eq!(
        kwargs
            .as_object()
            .expect("kwargs is an object")
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["scale", "seed"],
        "the repeat keeps its first-seen slot"
    );
    assert_eq!(number_of(kwargs.get("seed")), Some(3.0));

    // An array value keeps its own trailing comma, and the list adds one after.
    let ast = parse_src(&program("noise(seed: [1, 2,],).write(o0)\n"))
        .expect("trailing commas at both levels parse");
    let seed = first_plan(&ast)
        .get("chain")
        .at(0)
        .get("kwargs")
        .get("seed")
        .clone();
    assert_eq!(len_of(&seed, "elements"), 2);

    // A comment is whitespace on either side of the `:` and before `)`.
    for (body, checks) in [
        ("noise(seed: 1, /*c*/ ).write(o0)\n", 1usize),
        ("noise(seed /*c*/: 1).write(o0)\n", 1usize),
    ] {
        let ast = parse_src(&program(body)).unwrap_or_else(|e| panic!("{body:?}: {e:?}"));
        let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
        assert_eq!(
            kwargs.as_object().map(|m| m.len()),
            Some(checks),
            "{body:?}"
        );
        assert_eq!(number_of(kwargs.get("seed")), Some(1.0), "{body:?}");
    }
}

/// A property name must be an `IDENT` token followed by `:`. Words the lexer
/// leaves as identifiers are legal keys even when they read like keywords;
/// a dedicated keyword token is not, and is reported as P001.
#[test]
fn object_literal_property_names_are_identifier_tokens() {
    for key in [
        "while", "null", "type", "part", "maybe", "synth", "func", "_",
    ] {
        let src = program(&format!("noise({key}: 1).write(o0)\n"));
        let ast = parse_src(&src).unwrap_or_else(|e| panic!("{key} should be a key: {e:?}"));
        let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
        assert_eq!(
            kwargs
                .as_object()
                .expect("kwargs is an object")
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [key],
            "{key} is a property key"
        );
        assert_eq!(
            number_of(kwargs.get(key)),
            Some(1.0),
            "{key} keeps its value"
        );
    }

    // Each of these lexes to its own keyword token, so the list never opens a
    // property and the keyword itself is the unexpected token.
    for (key, token) in [
        ("search", "SEARCH"),
        ("render", "RENDER"),
        ("elif", "ELIF"),
        ("else", "ELSE"),
        ("let", "LET"),
        ("if", "IF"),
    ] {
        assert_eq!(
            failure(&program(&format!("noise({key}: 1).write(o0)\n"))),
            (
                "P001".to_owned(),
                format!("Unexpected token {token} at line 2 col 7"),
                Some(2.0),
                Some(7.0)
            ),
            "{key} is not an IDENT property name"
        );
    }

    // `true` is a value token rather than an identifier: it is read as a
    // positional argument and the list stops at the `:`.
    assert_eq!(
        failure(&program("noise(true: 1).write(o0)\n")),
        (
            "P002".to_owned(),
            "Expect ')' at line 2 col 11".to_owned(),
            Some(2.0),
            Some(11.0)
        )
    );

    // Nor is a number or a string a property name.
    for (body, column) in [
        ("noise(1: 2).write(o0)\n", 8.0),
        ("noise(\"s\": 1).write(o0)\n", 10.0),
    ] {
        assert_eq!(
            failure(&program(body)),
            (
                "P002".to_owned(),
                format!("Expect ')' at line 2 col {}", column as i64),
                Some(2.0),
                Some(column)
            ),
            "{body:?}"
        );
    }
}

/// A `{` that opens a body and is never closed reports P001 at the EOF that
/// stands where the body's next statement belongs.
#[test]
fn unclosed_object_brace_is_p001() {
    for body in ["if (1) {\n", "part p {\n", "maybe(1) { noise(seed: 1,)\n"] {
        assert_eq!(
            failure(&program(body)),
            (
                "P001".to_owned(),
                "Expected identifier at line 4 col 1".to_owned(),
                Some(4.0),
                Some(1.0)
            ),
            "{body:?}"
        );
    }

    // In a value slot the brace is rejected before the body is read, so an
    // unclosed one is still reported at the brace itself.
    assert_eq!(
        failure(&program("noise(seed: {a: 1\n")),
        (
            "P001".to_owned(),
            "Expected expression after '=' at line 2 col 13".to_owned(),
            Some(2.0),
            Some(13.0)
        )
    );
}

/// A key with no `:` and a `:` with no value fail differently: the first never
/// opens a property, the second opens one that has no value.
#[test]
fn object_literal_separator_and_value_slots_are_required() {
    assert_eq!(
        failure(&program("noise(seed 1).write(o0)\n")),
        (
            "P002".to_owned(),
            "Expect ')' at line 2 col 12".to_owned(),
            Some(2.0),
            Some(12.0)
        ),
        "no `:` leaves a positional argument and a stray token"
    );
    assert_eq!(
        failure(&program("noise(seed: ).write(o0)\n")),
        (
            "P001".to_owned(),
            "Expected expression after '=' at line 2 col 13".to_owned(),
            Some(2.0),
            Some(13.0)
        )
    );
    assert_eq!(
        failure(&program("noise(seed: 1\n")),
        (
            "P002".to_owned(),
            "Expect ')' at line 3 col 1".to_owned(),
            Some(3.0),
            Some(1.0)
        ),
        "an unclosed list is blamed on the next line's first column"
    );
}

/// A comment is whitespace at every seam of a property, and a property needs
/// no whitespace at all.
#[test]
fn object_literal_properties_tolerate_comments_and_tight_spacing() {
    let ast = parse_src(&program("noise(/*a*/seed/*b*/:/*c*/1/*d*/).write(o0)\n"))
        .expect("comments around a property parse");
    let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
    assert_eq!(number_of(kwargs.get("seed")), Some(1.0));

    for body in [
        "noise(seed:1,scale:2).write(o0)\n",
        "noise(seed:1,scale:2,).write(o0)\n",
    ] {
        let ast = parse_src(&program(body)).unwrap_or_else(|e| panic!("{body:?}: {e:?}"));
        let kwargs = first_plan(&ast).get("chain").at(0).get("kwargs").clone();
        assert_eq!(number_of(kwargs.get("seed")), Some(1.0), "{body:?}");
        assert_eq!(number_of(kwargs.get("scale")), Some(2.0), "{body:?}");
        assert_eq!(kwargs.as_object().map(|m| m.len()), Some(2), "{body:?}");
    }
}
