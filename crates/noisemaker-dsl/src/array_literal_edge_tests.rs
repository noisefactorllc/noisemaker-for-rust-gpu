//! Array literal edge cases: empty, nested, and trailing-comma forms.
//!
//! `parse_arg`'s `LBracket` arm (`parser.rs`, the `TokenType::LBracket` arm of
//! `parse_primary`) builds an `ArrayLiteral` whose `elements` array holds the
//! comma-separated `parse_arg` results, so an empty literal is `elements: []`
//! (not one absent element) and a nested literal is just an element whose own
//! `elements` list nests the same way.
//!
//! Trailing commas. Both the element loop and the call argument loop consume a
//! comma that is immediately followed by their closing delimiter and drop it,
//! so it never becomes an element or an argument. One comma is the whole of it:
//! a second comma, or a comma with nothing before it, leaves an empty slot and
//! fails with `P001`/`Unexpected token COMMA`.
//!
//! Trailing commas and the corpus. `parity/check_frontend.mjs` grades every
//! `.dsl` in `parity/corpus` against the pinned reference at five stages and
//! fails on any stage mismatch, so a fixture is only kept there if the
//! reference parses it: `parity/corpus/stable_argument_comments.dsl` ends a
//! literal with `0.5, 0.25,]` and `parity/corpus/lexparse_call_args.dsl` spells
//! `noise(1,)`, `noise(2, 3,)` and `midi(1, channel: 2, min: 0,)`.
//! `parity/corpus/lexparse_arrays.dsl` pins `let empty = []` and
//! `let nested = [[1], [2, 3], []]`.
//! `graded_corpus_fixtures_parse_with_trailing_commas` embeds the first two and
//! requires this parser to accept them, which is the only check available
//! offline: `tools/reference-oracle.mjs` and `parity/check_frontend.mjs` exit 2
//! without `NM_REFERENCE_ROOT`, and no reference checkout is installed here, so
//! no oracle run is claimed.
//!
//! The corpus fixture that used to be called
//! `lexparse_err_array_trailing_comma.dsl` holds exactly `let a = [1, 2,]` and
//! sat next to `lexparse_err_array_bracket.dsl` (`[1, 2 3]`) under an `err_`
//! name, which read as "this body must be rejected". It is not rejected, and
//! the name was the error: the same trailing comma is spelled by
//! `parity/corpus/stable_argument_comments.dsl` (`0.25,]`) and by
//! `parity/corpus/lexparse_call_args.dsl` (`noise(1,)`), which are ordinary
//! corpus fixtures, and no gate derives an expectation from an `err_` prefix —
//! `parity/check_frontend.mjs` diffs every fixture against the reference's own
//! verdict, so the name is not read at all. The fixture is therefore renamed to
//! `parity/corpus/lexparse_array_trailing_comma.dsl`, which is a corpus-only
//! rename: no gate, contract or tool names the file, `parity/stable-contracts.json`
//! pins only the two `mixed_*` fixtures, and the body is unchanged.
//! `corpus_array_fixtures_parse` reads the renamed fixture, `lexparse_arrays.dsl`
//! and `stable_argument_comments.dsl` back off disk and asserts they parse,
//! so the rename is exercised rather than assumed.
//!
//! A `]` that never arrives fails with `P001`/`Expected ']'`.

use crate::lexer::{DiagnosticError, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};
use crate::{Registry, Value};

fn parse(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

fn parse_ok(src: &str) -> Value {
    parse(src).unwrap_or_else(|err| panic!("parse failed:\n{src}\n{err:?}"))
}

/// `plans[0].chain[0]`, the top-level call statement of `src`.
fn first_call(src: &str) -> Value {
    let program = parse_ok(src);
    let call = program.get("plans").at(0).get("chain").at(0).clone();
    assert_eq!(call.get("type").as_str(), Some("Call"), "{src:?}");
    call
}

/// The `ArrayLiteral` passed as the single positional argument of `foo`.
fn array_arg(src: &str) -> Value {
    let args = first_call(src)
        .get("args")
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert_eq!(args.len(), 1, "{src:?}");
    assert_eq!(
        args[0].get("type").as_str(),
        Some("ArrayLiteral"),
        "{src:?}"
    );
    args[0].clone()
}

/// The `elements` list of the array literal bound in `let a = <expr>`.
fn elements(src: &str) -> Vec<Value> {
    let program = parse_ok(src);
    let expr = program.get("vars").at(0).get("expr");
    assert_eq!(expr.get("type").as_str(), Some("ArrayLiteral"), "{src:?}");
    expr.get("elements").as_array().cloned().unwrap_or_default()
}

/// `value` with every `loc` removed: shape without coordinates.
fn shape(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(shape).collect()),
        Value::Object(object) => {
            let mut out = crate::Object::new();
            for (key, item) in object.iter() {
                if key != "loc" {
                    out.insert(key.clone(), shape(item));
                }
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn json(value: &Value) -> String {
    shape(value).to_json().unwrap_or_default()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .get("elements")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|item| item.get("value").as_f64())
        .collect()
}

fn error_code(src: &str) -> String {
    let err = parse(src).expect_err("parse should fail");
    let diagnostic = *err
        .diagnostic
        .expect("a syntax diagnostic is attached to the thrown error");
    assert_eq!(diagnostic.stage, "parser", "{src:?}");
    diagnostic.code.to_owned()
}

#[test]
fn empty_array_literal_has_no_elements() {
    for src in [
        "search synth\nfoo([])",
        "search synth\nfoo([ ])",
        "search synth\nfoo([/* comment */])",
        "search synth\nfoo([\n])",
    ] {
        let array = array_arg(src);
        assert_eq!(
            array.get("elements").as_array().map(Vec::len),
            Some(0),
            "an empty literal is `elements: []`, never one absent element: {src:?}"
        );
        assert_eq!(array.get("loc").is_undefined(), false, "{src:?}");
    }
    // Distinct from a call with no arguments at all.
    assert_eq!(
        first_call("search synth\nfoo()")
            .get("args")
            .as_array()
            .map(Vec::len),
        Some(0)
    );
    assert!(elements("search synth\nlet a = []").is_empty());
    assert!(elements("search synth\nlet a = [ ]").is_empty());
    // An empty literal nests like any other element.
    let nested = array_arg("search synth\nfoo([[]])");
    assert_eq!(nested.get("elements").as_array().map(Vec::len), Some(1));
    assert_eq!(
        nested
            .get("elements")
            .at(0)
            .get("elements")
            .as_array()
            .map(Vec::len),
        Some(0)
    );
}

#[test]
fn nested_array_literals_nest_elementwise() {
    let array = array_arg("search synth\nfoo([[1, 2], [3, 4]])");
    assert_eq!(
        json(&array),
        r#"{"type":"ArrayLiteral","elements":[{"type":"ArrayLiteral","elements":[{"type":"Number","value":1},{"type":"Number","value":2}]},{"type":"ArrayLiteral","elements":[{"type":"Number","value":3},{"type":"Number","value":4}]}]}"#
    );
    assert_eq!(numbers(array.get("elements").at(0)), vec![1.0, 2.0]);
    assert_eq!(numbers(array.get("elements").at(1)), vec![3.0, 4.0]);
    // Three levels deep: each inner literal is an ordinary element.
    let deep = array_arg("search synth\nfoo([1, [2, [3]]])");
    assert_eq!(
        deep.get("elements").at(0).get("type").as_str(),
        Some("Number")
    );
    let inner = deep.get("elements").at(1);
    assert_eq!(numbers(inner), vec![2.0]);
    let innermost = inner.get("elements").at(1);
    assert_eq!(
        innermost.get("elements").at(0).get("value").as_f64(),
        Some(3.0)
    );
    // Empty and non-empty literals mix freely.
    let mixed = elements("search synth\nlet a = [[1], []]");
    assert_eq!(mixed.len(), 2);
    assert_eq!(numbers(&mixed[0]), vec![1.0]);
    assert!(
        mixed[1]
            .get("elements")
            .as_array()
            .is_some_and(Vec::is_empty)
    );
    // Elements go through `parse_arg`, so folding and deferred operands survive.
    let ops = array_arg("search synth\nfoo([2 * 3, rand()])");
    assert_eq!(ops.get("elements").at(0).get("value").as_f64(), Some(6.0));
    assert_eq!(
        ops.get("elements").at(1).get("type").as_str(),
        Some("Random")
    );
    assert_eq!(ops.get("elements").at(1).get("fn").as_str(), Some("rand"));
}

#[test]
fn array_literal_trailing_comma_is_dropped() {
    let plain = json(&array_arg("search synth\nfoo([1, 2])"));
    for src in [
        "search synth\nfoo([1, 2,])",
        "search synth\nfoo([1, 2, ])",
        "search synth\nfoo([ 1 , 2 , ])",
        "search synth\nfoo([1, 2,\n])",
        "search synth\nfoo([1, /* c */2, /* d */])",
        "search synth\nfoo([1, 2],)",
        "search synth\nfoo([1, 2,] /* c */,)",
    ] {
        assert_eq!(
            json(&array_arg(src)),
            plain,
            "one trailing comma is dropped: {src:?}"
        );
    }
    // A single element keeps its value; the dropped comma adds nothing.
    assert_eq!(numbers(&array_arg("search synth\nfoo([1,])")), vec![1.0]);
    // Nested literals accept their own trailing comma at every level.
    let nested = json(&array_arg("search synth\nfoo([[1, 2], [3, 4]])"));
    assert_eq!(
        json(&array_arg("search synth\nfoo([[1, 2,], [3, 4,],])")),
        nested
    );
    assert_eq!(
        json(&array_arg("search synth\nfoo([[], ])")),
        r#"{"type":"ArrayLiteral","elements":[{"type":"ArrayLiteral","elements":[]}]}"#
    );
    // Only one comma is a trailing comma; an empty slot is not.
    for src in [
        "search synth\nfoo([1,,2])",
        "search synth\nfoo([,])",
        "search synth\nfoo([/* a */, 1])",
    ] {
        assert_eq!(error_code(src), "P001", "empty element slot: {src:?}");
    }
    // The `let`-bound spelling used by the corpus fixtures behaves identically.
    let bound = elements("search synth\nlet a = [1, 2]");
    assert_eq!(elements("search synth\nlet a = [1, 2,]").len(), bound.len());
    assert_eq!(
        json(&Value::Array(elements("search synth\nlet a = [1, 2,]"))),
        json(&Value::Array(bound))
    );
    assert!(elements("search synth\nlet a = [1,]").len() == 1);
    assert!(elements("search synth\nlet a = []").is_empty());
    // A `]` that never arrives is a parser error, not an accepted literal.
    for src in [
        "search synth\nlet a = [1, 2",
        "search synth\nlet a = [",
        "search synth\nlet a = [1, 2 3]",
    ] {
        assert_eq!(error_code(src), "P001", "unclosed literal: {src:?}");
    }
}

#[test]
fn call_argument_trailing_comma_is_dropped() {
    // The comma after an array argument belongs to the call, not the literal.
    let one = json(&first_call("search synth\nfoo([1, 2])").get("args"));
    for src in [
        "search synth\nfoo([1, 2],)",
        "search synth\nfoo([1, 2,],)",
        "search synth\nfoo([1, 2,] /* c */,)",
    ] {
        let call = first_call(src);
        assert_eq!(json(&call.get("args")), one, "{src:?}");
        assert!(call.get("kwargs").is_undefined(), "{src:?}");
    }
    // Two array arguments with a trailing comma stay two arguments.
    let two = first_call("search synth\nfoo([1, 2], [3,])");
    assert_eq!(two.get("args").as_array().map(Vec::len), Some(2));
    assert_eq!(numbers(two.get("args").at(1)), vec![3.0]);
    let mixed = first_call("search synth\nfoo([1, 2,], 3,)");
    assert_eq!(mixed.get("args").as_array().map(Vec::len), Some(2));
    assert_eq!(mixed.get("args").at(1).get("value").as_f64(), Some(3.0));
    // A nested call's array argument follows the same rules.
    let inner = first_call("search synth\nfoo(bar([1, 2,],))")
        .get("args")
        .at(0)
        .clone();
    assert_eq!(inner.get("name").as_str(), Some("bar"));
    assert_eq!(numbers(&inner.get("args").at(0)), vec![1.0, 2.0]);
    // A trailing comma after a keyword argument is dropped as well.
    let kwargs = first_call("search synth\nfoo(scale: [1, 2,],)");
    assert!(
        kwargs.get("args").is_undefined()
            || kwargs.get("args").as_array().map_or(true, Vec::is_empty)
    );
    assert_eq!(
        kwargs.get("kwargs").get("scale").get("type").as_str(),
        Some("ArrayLiteral")
    );
    assert_eq!(numbers(kwargs.get("kwargs").get("scale")), vec![1.0, 2.0]);
}

/// The corpus fixtures for these three cases parse, read back off disk so the
/// rename of `lexparse_err_array_trailing_comma.dsl` is exercised here too.
#[test]
fn corpus_array_fixtures_parse() {
    let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/corpus");
    let read = |name: &str| {
        std::fs::read_to_string(corpus.join(name))
            .unwrap_or_else(|err| panic!("{name} is missing from the corpus: {err}"))
    };

    let empty_and_nested = read("lexparse_arrays.dsl");
    assert!(
        empty_and_nested.contains("let empty = []"),
        "{empty_and_nested}"
    );
    assert!(empty_and_nested.contains("let nested = [[1], [2, 3], []]"));
    parse_ok(&empty_and_nested);

    let trailing_array = read("lexparse_array_trailing_comma.dsl");
    assert_eq!(trailing_array, "search synth\nlet a = [1, 2,]\n");
    parse_ok(&trailing_array);

    let trailing_argument = read("stable_argument_comments.dsl");
    assert!(trailing_argument.contains("0.25,]"), "{trailing_argument}");
    parse_ok(&trailing_argument);
}
