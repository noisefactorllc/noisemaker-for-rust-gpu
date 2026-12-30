//! `search` and `render` directives: namespace order, repetition, placement,
//! and the `render(oN)` argument form.
//!
//! The frontend keeps a program's namespace search order exactly as authored
//! (`search synth, filter, mixer` searches `synth` first), accepts a single
//! `search` directive before other statements, and takes exactly one output
//! reference in `render(...)`. Each test pins one of those rules: the parsed
//! `namespace.searchOrder` / `render` node, or the exact diagnostic code,
//! message and location.

use crate::Registry;
use crate::lexer::{DiagnosticError, Location, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};
use crate::value::Value;

const VALID_NAMESPACES: &str =
    "io, classicNoisedeck, synth, mixer, filter, render, points, synth3d, filter3d, user";

fn parse_ast(src: &str) -> Value {
    let tokens = lex_with_diagnostics(src).expect("lex");
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
        .unwrap_or_else(|e| panic!("{src:?} should parse: {e}"))
}

fn parse_err(src: &str) -> DiagnosticError {
    let tokens = lex_with_diagnostics(src).expect("lex");
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
        .expect_err("parse should fail")
}

/// Asserts the failing program reports `code`, `message` at `line`:`column`.
fn assert_failure(src: &str, code: &str, message: &str, line: usize, column: usize) {
    let err = parse_err(src);
    let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
    assert_eq!(diagnostic.code, code, "{src:?}");
    assert_eq!(diagnostic.stage, "parser", "{src:?}");
    assert_eq!(diagnostic.severity, "error", "{src:?}");
    assert_eq!(diagnostic.message, message, "{src:?}");
    assert_eq!(
        diagnostic.location,
        Some(Location {
            line: line as f64,
            column: column as f64,
        }),
        "{src:?}"
    );
}

/// Asserts the diagnostic's `span` is the half-open UTF-16 range `start..end`.
fn assert_span(src: &str, code: &str, start: f64, end: f64) {
    let err = parse_err(src);
    let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
    assert_eq!(diagnostic.code, code, "{src:?}");
    let span = diagnostic.span.expect("span attached");
    assert_eq!(
        (span.start, span.end),
        (start, end),
        "{src:?} span should cover the reported token"
    );
}

/// The program's `searchOrder`, as JSON.
fn search_order(ast: &Value) -> String {
    ast.get("namespace")
        .get("searchOrder")
        .to_json()
        .expect("searchOrder")
}

#[test]
fn multi_namespace_search_preserves_order_and_default() {
    for (src, order) in [
        (
            "search synth, filter, mixer\n",
            r#"["synth","filter","mixer"]"#,
        ),
        (
            "search mixer, synth, filter\n",
            r#"["mixer","synth","filter"]"#,
        ),
        // Namespaces repeat as authored; the list is neither sorted nor
        // deduplicated.
        (
            "search synth, filter, mixer, render, mixer\n",
            r#"["synth","filter","mixer","render","mixer"]"#,
        ),
        (
            "search synth, synth, filter\n",
            r#"["synth","synth","filter"]"#,
        ),
        // A list continued on the next line keeps its order, and so does a list
        // with no spaces after the commas.
        (
            "search synth,\nfilter, mixer\n",
            r#"["synth","filter","mixer"]"#,
        ),
        (
            "search synth,filter,mixer\n",
            r#"["synth","filter","mixer"]"#,
        ),
        // A trailing semicolon is consumed by the directive.
        (
            "search synth, filter, mixer;\n",
            r#"["synth","filter","mixer"]"#,
        ),
        (
            "search synth, filter, mixer\nnoise().write(o0)\nrender(o7)\n",
            r#"["synth","filter","mixer"]"#,
        ),
    ] {
        assert_eq!(search_order(&parse_ast(src)), order, "{src:?}");
    }

    // The first listed namespace is the program default and every namespace is
    // an explicit `search` import, in order.
    let ast = parse_ast("search synth, filter, mixer\nnoise().write(o0)\nrender(o7)\n");
    let namespace = ast.get("namespace");
    let default = namespace.get("default");
    assert_eq!(default.get("name").to_json().unwrap(), r#""synth""#);
    assert_eq!(default.get("source").to_json().unwrap(), r#""search""#);
    assert!(default.get("explicit").is_truthy());
    let imports = namespace
        .get("imports")
        .as_array()
        .cloned()
        .unwrap_or_default();
    let names: Vec<String> = imports
        .iter()
        .map(|i| i.get("name").as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(names, ["synth", "filter", "mixer"]);
    for import in &imports {
        assert_eq!(import.get("source").to_json().unwrap(), r#""search""#);
        assert!(import.get("explicit").is_truthy());
    }
}

#[test]
fn duplicate_search_directive_raises_p004() {
    for (src, line, column) in [
        // The repetition is reported at the second `search` token.
        ("search synth\nsearch filter\n", 2, 1),
        ("search filter\nsearch synth\n", 2, 1),
        ("search synth, filter, mixer\nsearch synth\n", 2, 1),
        // The second directive is rejected before its namespace list is read, so
        // a trailing comma there is never reported as a namespace problem.
        ("search synth\nsearch filter,\n", 2, 1),
        ("search synth\nsearch, filter\n", 2, 1),
        // On one line the second `search` anchors at its authored column.
        ("search synth search filter", 1, 14),
        ("search synth; search filter;", 1, 15),
        // Duplication is reported before a misplaced directive's placement rule.
        ("search synth\nseed 5\nsearch filter\n", 3, 1),
    ] {
        assert_failure(
            src,
            "P004",
            &format!(
                "Only one search directive is allowed per program at line {line} col {column}"
            ),
            line,
            column,
        );
    }
}

#[test]
fn duplicate_search_directive_span_covers_the_second_search() {
    // The span is the half-open UTF-16 range of the second `search` keyword,
    // including `;`, CRLF and comment lead-ins before it.
    for (src, start, end) in [
        ("search synth\nsearch filter\n", 13.0, 19.0),
        ("search synth search filter", 13.0, 19.0),
        ("search synth; search filter;", 14.0, 20.0),
        ("search synth\r\nsearch filter\r\n", 14.0, 20.0),
        ("/*c*/ search synth /*d*/ search filter\n", 25.0, 31.0),
        ("\n\nsearch synth\n\n\nsearch mixer\n", 17.0, 23.0),
        // An astral lead-in counts two UTF-16 units per code point.
        ("// 😀\nsearch synth\nsearch filter\n", 19.0, 25.0),
    ] {
        assert_span(src, "P004", start, end);
    }
}

#[test]
fn search_after_a_chain_statement_raises_p004() {
    for (src, line, column) in [
        (
            "search synth, filter\nnoise().write(o0)\nsearch mixer\nrender(o0)\n",
            3,
            1,
        ),
        (
            "search synth\nnoise(seed: 1).write(o0)\nsearch filter\n",
            3,
            1,
        ),
        ("search synth\nlet x = 1\nsearch mixer\n", 3, 1),
        // Same line: the misplaced directive anchors at its own column.
        ("search synth; noise().write(o0); search mixer\n", 1, 34),
    ] {
        assert_failure(
            src,
            "P004",
            &format!(
                "'search' directive must appear before other statements at line {line} col {column}"
            ),
            line,
            column,
        );
    }
}

#[test]
fn trailing_comma_or_empty_search_raises_p004() {
    for (src, message, line, column) in [
        // A trailing comma asks for a namespace where the program ends; the
        // missing name is reported at the next token (EOF on the next line).
        (
            "search synth,\n",
            "Expected namespace identifier after comma at line 2 col 1",
            2,
            1,
        ),
        (
            "search synth, filter,\n",
            "Expected namespace identifier after comma at line 2 col 1",
            2,
            1,
        ),
        (
            "search synth,\nmixer,\n",
            "Expected namespace identifier after comma at line 3 col 1",
            3,
            1,
        ),
        // A token that cannot name a namespace is reported at that token.
        (
            "search synth, ;\n",
            "Expected namespace identifier after comma at line 1 col 15",
            1,
            15,
        ),
        // Comments are not skipped inside the namespace list.
        (
            "search synth, /*c*/\n",
            "Expected namespace identifier after comma at line 1 col 15",
            1,
            15,
        ),
        // An unregistered name is an invalid namespace at its own column.
        (
            "search synth, bogus\n",
            "Invalid namespace 'bogus' at line 1 col 15. Valid namespaces: io, classicNoisedeck, synth, mixer, filter, render, points, synth3d, filter3d, user",
            1,
            15,
        ),
        (
            "search bogus\n",
            "Invalid namespace 'bogus' at line 1 col 8. Valid namespaces: io, classicNoisedeck, synth, mixer, filter, render, points, synth3d, filter3d, user",
            1,
            8,
        ),
        // An empty search has no namespace to read.
        (
            "search\n",
            "Expected namespace identifier after search at line 2 col 1",
            2,
            1,
        ),
        (
            "search ;\n",
            "Expected namespace identifier after search at line 1 col 8",
            1,
            8,
        ),
    ] {
        assert_failure(src, "P004", message, line, column);
    }
    // The diagnostics above list the registered namespaces in registry order.
    let registry = Registry::new();
    let listed: Vec<String> = VALID_NAMESPACES.split(", ").map(str::to_owned).collect();
    assert_eq!(registry.valid_namespaces(), listed);
}

#[test]
fn render_accepts_one_output_reference() {
    for (src, name) in [
        ("search synth\nrender(o7)\n", "o7"),
        ("search synth\nrender(o0)\n", "o0"),
        ("search synth\nrender(o3)\n", "o3"),
        // Whitespace, semicolons and trailing comments are not part of the node.
        ("search synth\nrender( o7 )\n", "o7"),
        ("search synth;\nrender(o7);\n", "o7"),
        ("search synth\nrender(o7) // done\n", "o7"),
        ("search synth\nrender(o0);;\n", "o0"),
        // The reference may sit on its own line inside the parentheses.
        ("search synth\nrender(\n  o0\n)\n", "o0"),
        (
            "search synth, filter, mixer\nnoise().write(o0)\nrender(o7)\n",
            "o7",
        ),
    ] {
        let ast = parse_ast(src);
        let render = ast.get("render");
        assert_eq!(render.get("type").as_str(), Some("OutputRef"), "{src:?}");
        assert_eq!(render.get("name").as_str(), Some(name), "{src:?}");
    }
}

#[test]
fn render_rejects_a_second_argument_or_missing_parenthesis() {
    // `render(oN)` is closed right after its one output reference.
    for (src, message, line, column) in [
        (
            "search synth\nnoise().write(o0)\nrender(o0, o1)\n",
            "Expect ')' at line 3 col 10",
            3,
            10,
        ),
        (
            "search synth\nnoise().write(o0)\nrender(o7,)\n",
            "Expect ')' at line 3 col 10",
            3,
            10,
        ),
        (
            "search synth\nnoise().write(o0)\nrender(o0\n",
            "Expect ')' at line 4 col 1",
            4,
            1,
        ),
        (
            "search synth\nnoise().write(o0)\nrender(o0 /*c*/)\n",
            "Expect ')' at line 3 col 11",
            3,
            11,
        ),
    ] {
        assert_failure(src, "P002", message, line, column);
    }
}

#[test]
fn naked_render_keyword_expects_a_parenthesis() {
    // `render` with no `(` is a malformed statement, reported as P001.
    for (src, line, column) in [
        ("search synth\nnoise().write(o0)\nrender\n", 4, 1),
        ("search synth\nnoise().write(o0)\nrender;\n", 3, 7),
        ("search synth\nnoise().write(o0)\nrender o0\n", 3, 8),
    ] {
        assert_failure(
            src,
            "P001",
            &format!("Expect '(' at line {line} col {column}"),
            line,
            column,
        );
    }
}

#[test]
fn render_argument_must_be_an_output_reference() {
    // Non-output arguments report the missing reference at the first token
    // inside the parentheses, never defaulting the target to `o0`.
    for (src, column) in [
        ("search synth\nnoise().write(o0)\nrender()\n", 8),
        ("search synth\nnoise().write(o0)\nrender(o)\n", 8),
        ("search synth\nnoise().write(o0)\nrender(O0)\n", 8),
        ("search synth\nnoise().write(o0)\nrender(/*c*/ o0)\n", 8),
    ] {
        assert_failure(
            src,
            "P005",
            "Expected output reference in render()",
            3,
            column,
        );
    }
    // An out-of-range surface is refused by the lexer, before parsing.
    let tokens = lex_with_diagnostics("search synth\nnoise().write(o0)\nrender(o8)\n");
    let err = tokens.expect_err("o8 is not a surface reference");
    let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
    assert_eq!(diagnostic.code, "L004");
    assert_eq!(diagnostic.stage, "lexer");
    assert_eq!(
        diagnostic.location,
        Some(Location {
            line: 3.0,
            column: 8.0,
        })
    );
}

#[test]
fn render_after_render_is_a_duplicate_directive() {
    for (src, line, column) in [
        (
            "search synth\nnoise().write(o0)\nrender(o0)\nrender(o1)\n",
            4,
            1,
        ),
        ("search synth\nrender(o0)render(o1)\n", 2, 11),
        // The duplicate is reported before the second call's argument is read.
        ("search synth\nrender(o0)\nrender(\n", 3, 1),
    ] {
        assert_failure(
            src,
            "P005",
            &format!("Duplicate render() directive at line {line} col {column}"),
            line,
            column,
        );
    }
}
