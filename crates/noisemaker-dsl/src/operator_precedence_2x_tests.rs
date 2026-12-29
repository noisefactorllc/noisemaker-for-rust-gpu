//! Operator precedence, chained unary operators, parenthesized grouping, the
//! zero-divisor deferral and `Math.PI` folding in the 2.x expression parser.
//!
//! `parseAdditive`/`parseMultiplicative` fold constant operands left to right,
//! with `*`/`/` binding tighter than `+`/`-`; any operand that defers to run
//! time (`Random`, `Binary`, `Unary`) keeps a `Binary` node. A constant `÷ 0`
//! also defers, so `1 / 0` stays a `Binary` `/` node instead of folding to
//! Infinity/NaN. `parseUnary` folds chained `+`/`-` on constants right to left.
//! The folded or deferred argument is visible verbatim in a `foo(...)` call.

use crate::lexer::{DiagnosticError, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};
use crate::{Registry, Value};

fn parse(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

/// The single argument of `search synth\nfoo(<arg>)`.
fn arg(src: &str) -> Value {
    let program = parse(src).unwrap_or_else(|err| panic!("parse failed:\n{src}\n{err:?}"));
    let call = program.get("plans").at(0).get("chain").at(0);
    assert_eq!(call.get("name").as_str(), Some("foo"), "{src:?}");
    call.get("args").at(0).clone()
}

fn number(src: &str) -> f64 {
    let node = arg(src);
    assert_eq!(
        node.get("type").as_str(),
        Some("Number"),
        "{src:?}: {node:?}"
    );
    node.get("value")
        .as_f64()
        .unwrap_or_else(|| panic!("Number without a value: {src:?}"))
}

/// `(op, left, right)` of a `Binary` node.
fn binary(node: &Value) -> (&str, &Value, &Value) {
    assert_eq!(node.get("type").as_str(), Some("Binary"), "{node:?}");
    (
        node.get("op").as_str().unwrap_or_default(),
        node.get("left"),
        node.get("right"),
    )
}

#[test]
fn multiplicative_binds_tighter_than_additive() {
    assert_eq!(number("search synth\nfoo(1 + 2 * 3)"), 7.0);
    assert_eq!(number("search synth\nfoo(2 * 3 + 1)"), 7.0);
}

#[test]
fn parentheses_override_precedence() {
    assert_eq!(number("search synth\nfoo((1 + 2) * 3)"), 9.0);
    assert_eq!(number("search synth\nfoo(2 * (3 + 1))"), 8.0);
}

#[test]
fn fully_constant_chains_fold_left_to_right() {
    // ((10 - 3) - 2) is 5; right-associative would give 9.
    assert_eq!(number("search synth\nfoo(10 - 3 - 2)"), 5.0);
    // ((20 / 4) / 2) is 2.5; right-associative would give 10.
    assert_eq!(number("search synth\nfoo(20 / 4 / 2)"), 2.5);
}

#[test]
fn chained_unary_folds_to_the_signed_value() {
    for (src, want) in [
        ("-5", -5.0),
        ("+5", 5.0),
        ("--5", 5.0),
        ("-+3", -3.0),
        ("+-2", -2.0),
    ] {
        assert_eq!(
            number(&format!("search synth\nfoo({src})")),
            want,
            "{src:?}"
        );
    }
}

#[test]
fn zero_divisor_defers_to_run_time() {
    for (src, left, right) in [("1 / 0", 1.0, 0.0), ("0 / 0", 0.0, 0.0)] {
        let node = arg(&format!("search synth\nfoo({src})"));
        let (op, l, r) = binary(&node);
        assert_eq!(op, "/", "{src:?}");
        assert_eq!(l.get("value").as_f64(), Some(left), "{src:?}");
        assert_eq!(r.get("value").as_f64(), Some(right), "{src:?}");
    }
}

#[test]
fn nonzero_division_and_multiplication_still_fold() {
    assert_eq!(number("search synth\nfoo(1 / 2)"), 0.5);
    assert_eq!(number("search synth\nfoo(0 * 5)"), 0.0);
    // A zero divisor only defers the division that produced it.
    assert_eq!(number("search synth\nfoo(6 / 4)"), 1.5);
}

#[test]
fn math_pi_folds_and_math_e_stays_a_member() {
    assert_eq!(number("search synth\nfoo(Math.PI)"), std::f64::consts::PI);
    assert_eq!(number("search synth\nfoo(-Math.PI)"), -std::f64::consts::PI);
    assert_eq!(
        number("search synth\nfoo(Math.PI * 2)"),
        std::f64::consts::TAU
    );
    let e = arg("search synth\nfoo(Math.E)");
    assert_eq!(e.get("type").as_str(), Some("Member"), "{e:?}");
    assert_eq!(
        e.get("path").to_json().as_deref(),
        Some(r#"["Math","E"]"#),
        "{e:?}"
    );
}

#[test]
fn non_numeric_arithmetic_is_rejected() {
    let err = parse("search synth\nlet x = 2\nlet y = x + 1").expect_err("x + 1 is not numeric");
    let diagnostic = err.diagnostic.expect("carries a diagnostic");
    assert_eq!(diagnostic.code, "P001");
    assert_eq!(diagnostic.stage, "parser");
    assert_eq!(diagnostic.message, "Expected number");
}

#[test]
fn unclosed_group_and_comments_in_expressions_are_not_accepted() {
    let err = parse("search synth\nfoo((1 + 2)").expect_err("unclosed grouping fails");
    let diagnostic = err.diagnostic.expect("carries a diagnostic");
    assert_eq!(diagnostic.code, "P002");
    assert_eq!(diagnostic.stage, "parser");
    assert_eq!(diagnostic.message, "Expect ')' at line 2 col 12");

    // A block comment inside a binary expression is not skipped: the parser
    // stops at the comment token and expects `)` there.
    let err = parse("search synth\nfoo(1 /*c*/ + 2)").expect_err("comment is not skipped");
    let diagnostic = err.diagnostic.expect("carries a diagnostic");
    assert_eq!(diagnostic.code, "P002");
    assert_eq!(diagnostic.message, "Expect ')' at line 2 col 13");
}
