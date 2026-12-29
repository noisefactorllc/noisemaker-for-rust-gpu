//! The `migration <revision>` header directive (`P013`).
//!
//! Contract pinned by the cases below:
//!
//! * `migration <revision>` after `search` and before any chain statement records
//!   `{value, loc}` on the program; revisions are whole integers
//!   `1..=4294967295`, with optional trailing semicolons and comments allowed
//!   between `migration` and the revision;
//! * `migration` starts a directive only when the next non-comment token is
//!   neither `(` nor `.`, so `migration()` and `migration.foo` stay statements;
//! * guard order is duplicate -> after-other-statements -> before-`search` ->
//!   invalid revision, each reporting `P013`;
//! * every diagnostic is anchored on the offending token (the `migration`
//!   keyword, or the revision token for the value rule) and is deterministic.

use crate::lexer::{DiagnosticError, Location, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};
use crate::{Registry, Value};

fn parse(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src).expect("lex");
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

fn parse_ok(src: &str) -> Value {
    parse(src).unwrap_or_else(|err| panic!("parse failed:\n{src}\n{err:?}"))
}

/// Asserts `src` fails with `code` and `message` at `line`:`column`.
fn assert_failure(src: &str, code: &str, message: &str, line: usize, column: usize) {
    let err = parse(src).expect_err("parse should fail");
    let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
    assert_eq!(diagnostic.code, code, "{src:?}");
    assert_eq!(diagnostic.stage, "parser", "{src:?}");
    assert_eq!(diagnostic.severity, "error", "{src:?}");
    assert_eq!(
        diagnostic.message,
        format!("{message} at line {line} col {column}"),
        "{src:?}"
    );
    assert_eq!(
        diagnostic.location,
        Some(Location {
            line: line as f64,
            column: column as f64,
        }),
        "{src:?}"
    );
}

/// Reads `program.migration.value` as a number.
fn migration_value(program: &Value) -> Option<f64> {
    program.get("migration").get("value").as_f64()
}

const VALUE_MESSAGE: &str = "The migration revision must be a whole number from 1 to 4294967295";

#[test]
fn migration_directive_records_every_valid_revision() {
    for (revision, expected) in [
        ("1", 1.0),
        ("2", 2.0),
        ("42", 42.0),
        ("4294967295", 4294967295.0),
    ] {
        for src in [
            format!("search synth\nmigration {revision}\nnoise().write(o0)\nrender(o0)\n"),
            // A trailing semicolon is optional and may repeat.
            format!("search synth\nmigration {revision};\nrender(o0)\n"),
            format!("search synth\nmigration {revision};;\nrender(o0)\n"),
            // The revision may sit on the line after the keyword, and the
            // directive may be the last header before end of input.
            format!("search synth\nmigration\n{revision}\n"),
            // Comments are allowed between `migration` and the revision.
            format!("search synth\nmigration /*c*/ {revision}\nrender(o0)\n"),
            format!("search synth\nmigration // c\n{revision}\nrender(o0)\n"),
            format!("search synth\nmigration\n\n// c\n{revision}\nrender(o0)\n"),
        ] {
            let program = parse_ok(&src);
            assert_eq!(program.get("type").as_str(), Some("Program"), "{src:?}");
            assert_eq!(migration_value(&program), Some(expected), "{src:?}");
        }
    }
}

#[test]
fn migration_directive_parses_beside_the_other_headers() {
    for headers in [
        "migration 3\nseed 5\ngamut p3\nshaders 1.0\n",
        "seed 5\nmigration 3\ngamut p3\nshaders 1.0\n",
        "seed 5\ngamut p3\nshaders 1.0\nmigration 3\n",
        // All headers on one `;`-separated line.
        "seed 5;migration 3;gamut p3;\n",
    ] {
        let src = format!("search synth\n{headers}noise().write(o0)\nrender(o0)\n");
        let program = parse_ok(&src);
        assert_eq!(migration_value(&program), Some(3.0), "{src:?}");
        assert_eq!(
            program.get("plans").as_array().map(Vec::len),
            Some(1),
            "{src:?}"
        );
    }
}

#[test]
fn migration_keyword_before_paren_or_dot_is_a_statement() {
    // `migration()` is an ordinary call statement, so a later directive is
    // reported as misordered rather than as a duplicate.
    assert_failure(
        "search synth\nmigration()\nmigration 2\nrender(o0)\n",
        "P013",
        "'migration' directive must appear before other statements",
        3,
        1,
    );
    // A comment gap before `(`/`.` also disqualifies the directive, and the
    // generic statement path then rejects the name (`noise /*c*/()` behaves the
    // same way), so these are never reported as `P013` migration diagnostics.
    for (src, column) in [
        ("search synth\nmigration /*c*/(1)\nrender(o0)\n", 11),
        ("search synth\nmigration // c\n(1)\nrender(o0)\n", 11),
        ("search synth\nmigration /*c*/.x\nrender(o0)\n", 11),
        ("search synth\nmigration.foo\nrender(o0)\n", 10),
    ] {
        assert_failure(src, "P001", "Expect '('", 2, column);
    }
}

#[test]
fn migration_before_search_reports_ordering() {
    for src in [
        "migration 2\nsearch synth\nnoise().write(o0)\nrender(o0)\n",
        "migration 2\nsearch synth\n",
        // The ordering rule fires before the revision is read.
        "migration 0\nsearch synth\nrender(o0)\n",
        "migration oops\nsearch synth\nrender(o0)\n",
    ] {
        assert_failure(
            src,
            "P013",
            "'migration' directive must follow the search directive",
            1,
            1,
        );
    }
}

#[test]
fn migration_after_body_statements_reports_misordering() {
    for body in [
        "noise().write(o0)\n",
        "let x = 1\n",
        "part p { noise().write(o0) }\n",
    ] {
        let src = format!("search synth\n{body}migration 2\nrender(o0)\n");
        assert_failure(
            &src,
            "P013",
            "'migration' directive must appear before other statements",
            3,
            1,
        );
    }
    // A body statement between two `migration` directives still reports the
    // duplicate first: the duplicate guard precedes the misordering guard.
    assert_failure(
        "search synth\nmigration 1\nnoise().write(o0)\nmigration 2\nrender(o0)\n",
        "P013",
        "Only one migration directive is allowed per program",
        4,
        1,
    );
}

#[test]
fn duplicate_migration_is_reported_at_the_second_keyword() {
    for (src, line, column) in [
        ("search synth\nmigration 3\nmigration 4\nrender(o0)\n", 3, 1),
        ("search synth\nmigration 3;migration 4\nrender(o0)\n", 2, 13),
        // Duplication is reported before the second revision is validated.
        (
            "search synth\nmigration 3\nmigration oops\nrender(o0)\n",
            3,
            1,
        ),
        ("search synth\nmigration 3\nmigration\nrender(o0)\n", 3, 1),
    ] {
        assert_failure(
            src,
            "P013",
            "Only one migration directive is allowed per program",
            line,
            column,
        );
    }
}

#[test]
fn invalid_migration_revisions_report_the_value_rule() {
    for (revision, column) in [
        ("0", 11),
        ("-1", 11),
        ("4294967296", 11),
        ("1.5", 11),
        ("oops", 11),
        ("\"3\"", 11),
        // The anchor is the value token, not the comment before it.
        ("/*c*/ 0", 17),
        ("/*c*/ oops", 17),
    ] {
        let src = format!("search synth\nmigration {revision}\nrender(o0)\n");
        assert_failure(&src, "P013", VALUE_MESSAGE, 2, column);
    }
    // The value may also be on the line after a comment.
    assert_failure(
        "search synth\nmigration // c\n0\nrender(o0)\n",
        "P013",
        VALUE_MESSAGE,
        3,
        1,
    );
    // A missing revision reports the same rule wherever the failure lands.
    for src in [
        "search synth\nmigration\nrender(o0)\n",
        "search synth\nmigration /*c*/\nrender(o0)\n",
    ] {
        let err = parse(src).expect_err("parse should fail");
        let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
        assert_eq!(diagnostic.code, "P013", "{src:?}");
        assert!(
            diagnostic.message.starts_with(VALUE_MESSAGE),
            "{src:?}: {}",
            diagnostic.message
        );
    }
}

#[test]
fn migration_diagnostics_are_deterministic() {
    for src in [
        "search synth\nmigration 3\nmigration 4\n",
        "search synth\nnoise().write(o0)\nmigration 2\n",
        "migration 2\nsearch synth\n",
        "search synth\nmigration 0\n",
    ] {
        let first = parse(src)
            .expect_err("parse should fail")
            .diagnostic
            .expect("diagnostic attached");
        for _ in 0..3 {
            let again = parse(src)
                .expect_err("parse should fail")
                .diagnostic
                .expect("diagnostic attached");
            assert_eq!(
                (again.code, again.message.clone(), again.location),
                (first.code, first.message.clone(), first.location),
                "{src:?}"
            );
        }
    }
}
