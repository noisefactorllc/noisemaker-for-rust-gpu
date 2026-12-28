//! Operator precedence, chained unary operators and parenthesized grouping.
//!
//! The 2.x reference parser binds `*`/`/` tighter than `+`/`-`, both
//! left-associatively, and folds constant operands at parse time
//! (`parseAdditive`/`parseMultiplicative`), while any operand that defers to
//! run time (`Random`, `Binary`, `Unary`) keeps a `Binary` node. `parseUnary`
//! handles the `+`/`-` prefix, so chained unary operators nest right-to-left,
//! and `parsePrimary`'s `LPAREN` case only groups: the parentheses themselves
//! leave no node behind. These tests pin that tree shape through `foo(...)`
//! arguments, where the folded or deferred argument is visible verbatim.

use noisemaker_dsl::lexer::{DiagnosticError, lex_with_diagnostics};
use noisemaker_dsl::parser::{ParseOptions, parse_with_options};
use noisemaker_dsl::{Registry, Value};

fn parse(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

/// The argument nodes of the single call in `search synth\nfoo(<arg>)`.
fn args(src: &str) -> Vec<Value> {
    let program = parse(src).unwrap_or_else(|err| panic!("parse failed:\n{src}\n{err:?}"));
    let plan = program.get("plans").at(0);
    let call = plan.get("chain").at(0);
    assert_eq!(call.get("type").as_str(), Some("Call"), "{src:?}");
    assert_eq!(call.get("name").as_str(), Some("foo"), "{src:?}");
    call.get("args").as_array().cloned().unwrap_or_default()
}

fn only_arg(src: &str) -> Value {
    let args = args(src);
    assert_eq!(args.len(), 1, "{src:?}");
    args.into_iter().next().unwrap_or_default()
}

/// `{type, op, left, right}` of a `Binary` node.
fn binary(node: &Value) -> (&str, &Value, &Value) {
    assert_eq!(node.get("type").as_str(), Some("Binary"));
    (
        node.get("op").as_str().unwrap_or_default(),
        node.get("left"),
        node.get("right"),
    )
}

/// `{op, arg}` of a `Unary` node.
fn unary(node: &Value) -> (&str, &Value) {
    assert_eq!(node.get("type").as_str(), Some("Unary"));
    (node.get("op").as_str().unwrap_or_default(), node.get("arg"))
}

fn number(node: &Value) -> f64 {
    assert_eq!(node.get("type").as_str(), Some("Number"));
    node.get("value")
        .as_f64()
        .unwrap_or_else(|| panic!("Number node without a value: {node:?}"))
}

/// Calling with no arguments leaves no expression to fold.
#[test]
fn call_argument_expression_is_the_operand_under_test() {
    let bare = args("search synth\nfoo()");
    assert!(bare.is_empty(), "foo() takes no arguments: {bare:?}");
}

// --- multiplicative binds tighter than additive -----------------------------------

#[test]
fn multiplication_binds_tighter_than_addition() {
    let arg = only_arg("search synth\nfoo(rand() * 2 + 3)");
    let (op, left, right) = binary(&arg);
    assert_eq!(op, "+");
    assert_eq!(number(right), 3.0);
    let (inner_op, inner_left, inner_right) = binary(left);
    assert_eq!(inner_op, "*");
    assert_eq!(inner_left.get("type").as_str(), Some("Random"));
    assert_eq!(number(inner_right), 2.0);
}

#[test]
fn multiplication_binds_tighter_than_subtraction() {
    let arg = only_arg("search synth\nfoo(rand() - 2 * 3)");
    let (op, left, right) = binary(&arg);
    assert_eq!(op, "-");
    assert_eq!(left.get("type").as_str(), Some("Random"));
    // `2 * 3` folds to one Number before the deferred `-` is built.
    assert_eq!(number(right), 6.0);
}

#[test]
fn additive_folds_before_a_trailing_multiplication() {
    let arg = only_arg("search synth\nfoo(rand() + 2 * (3 + 1))");
    let (op, left, right) = binary(&arg);
    assert_eq!(op, "+");
    assert_eq!(left.get("type").as_str(), Some("Random"));
    assert_eq!(number(right), 8.0);
}

#[test]
fn folded_constants_match_multiply_before_add() {
    // 2 * 3 + 4 * 5 is 26, never 50 or 30.
    assert_eq!(number(&only_arg("search synth\nfoo(2 * 3 + 4 * 5)")), 26.0);
    // A parenthesized addition must win over the surrounding multiplication.
    assert_eq!(
        number(&only_arg("search synth\nfoo((2 + 3) * (4 + 5))")),
        45.0
    );
}

// --- same-precedence operators fold left to right ---------------------------------

#[test]
fn additive_chain_is_left_associative() {
    let arg = only_arg("search synth\nfoo(rand() - 2 - 3)");
    let (op, left, right) = binary(&arg);
    assert_eq!((op, number(right)), ("-", 3.0));
    let (inner_op, inner_left, inner_right) = binary(left);
    assert_eq!((inner_op, number(inner_right)), ("-", 2.0));
    assert_eq!(inner_left.get("type").as_str(), Some("Random"));
}

#[test]
fn multiplicative_chain_is_left_associative() {
    // The outer op is always the last one, its left subtree the first.
    for (src, outer, inner, outer_right) in [
        ("search synth\nfoo(rand() * 2 * 3)", "*", "*", 3.0),
        ("search synth\nfoo(rand() * 2 / 4)", "/", "*", 4.0),
        ("search synth\nfoo(rand() / 2 / 4)", "/", "/", 4.0),
    ] {
        let arg = only_arg(src);
        let (op, left, right) = binary(&arg);
        assert_eq!(op, outer, "{src:?}");
        assert_eq!(number(right), outer_right, "{src:?}");
        let (inner_op, inner_left, inner_right) = binary(left);
        assert_eq!(inner_op, inner, "{src:?}");
        assert_eq!(number(inner_right), 2.0, "{src:?}");
        assert_eq!(inner_left.get("type").as_str(), Some("Random"), "{src:?}");
    }
}

#[test]
fn fully_constant_chain_folds_left_to_right() {
    // ((10 - 3) - 2) is 5; a right-associative reading would give 9.
    assert_eq!(number(&only_arg("search synth\nfoo(10 - 3 - 2)")), 5.0);
    // ((8 / 4) / 2) is 1; a right-associative reading would give 4.
    assert_eq!(number(&only_arg("search synth\nfoo(8 / 4 / 2)")), 1.0);
    // 2 + 3 * 4 - 5 is (2 + 12) - 5, not 2 + (12 - 5) - ... i.e. 9.
    assert_eq!(number(&only_arg("search synth\nfoo(2 + 3 * 4 - 5)")), 9.0);
}

// --- chained unary ----------------------------------------------------------------

#[test]
fn chained_unary_minus_nests_over_a_deferred_operand() {
    let arg = only_arg("search synth\nfoo(--rand())");
    let (outer_op, outer_arg) = unary(&arg);
    assert_eq!(outer_op, "-");
    let (inner_op, inner_arg) = unary(outer_arg);
    assert_eq!(inner_op, "-");
    assert_eq!(inner_arg.get("type").as_str(), Some("Random"));
}

#[test]
fn unary_plus_binds_to_the_deferred_operand() {
    let arg = only_arg("search synth\nfoo(+rand())");
    // Bare `+` is a no-op at parse time: no Unary node survives.
    assert_eq!(arg.get("type").as_str(), Some("Random"));
}

#[test]
fn unary_minus_binds_tighter_than_multiplication() {
    let arg = only_arg("search synth\nfoo(-rand() * 2)");
    let (op, left, right) = binary(&arg);
    assert_eq!(op, "*");
    assert_eq!(number(right), 2.0);
    assert_eq!(unary(left).0, "-");
}

#[test]
fn unary_minus_applies_to_a_folded_right_operand() {
    let arg = only_arg("search synth\nfoo(rand() + -2 * 3)");
    let (op, left, right) = binary(&arg);
    assert_eq!(op, "+");
    assert_eq!(left.get("type").as_str(), Some("Random"));
    // `-2 * 3` folds to -6.
    assert_eq!(number(right), -6.0);
}

#[test]
fn chained_unary_on_constants_folds_to_the_signed_value() {
    for (src, want) in [
        ("search synth\nfoo(--1)", 1.0),
        ("search synth\nfoo(-+2)", -2.0),
        ("search synth\nfoo(+-2)", -2.0),
        ("search synth\nfoo(- -2)", 2.0),
        ("search synth\nfoo(-(2 + 3))", -5.0),
        ("search synth\nfoo(--2 * 3)", 6.0),
    ] {
        assert_eq!(number(&only_arg(src)), want, "{src:?}");
    }
}

// --- parenthesized grouping -------------------------------------------------------

#[test]
fn parentheses_override_precedence_in_an_expression() {
    let arg = only_arg("search synth\nfoo((rand() + 2) * 3)");
    let (op, left, right) = binary(&arg);
    assert_eq!(op, "*");
    assert_eq!(number(right), 3.0);
    let (inner_op, _, inner_right) = binary(left);
    assert_eq!(inner_op, "+");
    assert_eq!(number(inner_right), 2.0);
}

#[test]
fn parentheses_fold_a_denominator_before_the_division() {
    let arg = only_arg("search synth\nfoo(rand() / (2 * 3))");
    let (op, left, right) = binary(&arg);
    assert_eq!(op, "/");
    assert_eq!(left.get("type").as_str(), Some("Random"));
    assert_eq!(number(right), 6.0);
}

#[test]
fn nested_parentheses_group_without_leaving_a_node() {
    // Three levels of grouping around a deferred operand: the tree is the
    // Random node alone, so `Random` type count stays at one.
    let arg = only_arg("search synth\nfoo(((rand())))");
    assert_eq!(arg.get("type").as_str(), Some("Random"));
    assert_eq!(
        only_arg("search synth\nfoo(((rand())))")
            .to_json()
            .unwrap()
            .matches("\"Random\"")
            .count(),
        1
    );
    assert_eq!(number(&only_arg("search synth\nfoo(((1 + 2)))")), 3.0);
}

#[test]
fn grouping_holds_inside_nested_call_arguments() {
    // `bar((1 + 2) * 3)` folds to 9; `baz(rand() + (2 * 3))` keeps a `+`
    // whose right side folded to 6.
    let args = args("search synth\nfoo(bar((1 + 2) * 3), baz(rand() + (2 * 3)))");
    assert_eq!(args.len(), 2);
    assert_eq!(args[0].get("type").as_str(), Some("Call"));
    assert_eq!(args[0].get("name").as_str(), Some("bar"));
    assert_eq!(number(args[0].get("args").at(0)), 9.0);
    assert_eq!(args[1].get("name").as_str(), Some("baz"));
    let (op, left, right) = binary(args[1].get("args").at(0));
    assert_eq!(op, "+");
    assert_eq!(left.get("type").as_str(), Some("Random"));
    assert_eq!(number(right), 6.0);
}

#[test]
fn nested_grouping_in_a_constant_operand_stays_exact() {
    let arg = only_arg("search synth\nfoo(rand() + 2 * (3 + 1))");
    let (op, left, right) = binary(&arg);
    assert_eq!(op, "+");
    assert_eq!(left.get("type").as_str(), Some("Random"));
    assert_eq!(number(right), 8.0);
    // `4 - 1` folds first (3), then `3 + 3` (6), then `2 * 6` (12). A
    // right-associative reading of the same flat sum would leave 8.
    assert_eq!(
        number(&only_arg("search synth\nfoo(2 * (3 + (4 - 1)))")),
        12.0
    );
}

// --- the boundaries of the 2.x grammar --------------------------------------------

#[test]
fn unclosed_group_fails_at_the_missing_parenthesis() {
    let err = parse("search synth\nfoo((rand() + 2)").expect_err("unclosed grouping fails");
    let diagnostic = err.diagnostic.expect("carries a diagnostic");
    assert_eq!(diagnostic.code, "P002");
    assert_eq!(diagnostic.stage, "parser");
    assert_eq!(diagnostic.message, "Expect ')' at line 2 col 17");
    let location = diagnostic.location.expect("carries a location");
    assert_eq!((location.line, location.column), (2.0, 17.0));
}

#[test]
fn boolean_operators_are_not_part_of_the_argument_grammar() {
    // `parseArg` starts at `parseAdditive`, so `&&` never lexes; the boolean
    // literals it would combine are still ordinary primary expressions.
    let err = parse("search synth\nfoo(true && false)").expect_err("'&&' is not a token");
    let diagnostic = err.diagnostic.expect("carries a diagnostic");
    assert_eq!(diagnostic.code, "L001");
    assert_eq!(diagnostic.stage, "lexer");
    assert_eq!(
        diagnostic.message,
        "Unexpected character '&' at line 2 col 10"
    );

    let arg = only_arg("search synth\nfoo(true)");
    assert_eq!(arg.get("type").as_str(), Some("Boolean"));
    assert_eq!(arg.get("value").as_bool(), Some(true));
}

#[test]
fn logical_not_is_not_part_of_the_argument_grammar() {
    // `!` has no token either, and a unary minus on a boolean reaches the
    // number coercion that rejects it.
    let err = parse("search synth\nfoo(!true)").expect_err("'!' is not a token");
    let diagnostic = err.diagnostic.expect("carries a diagnostic");
    assert_eq!(diagnostic.code, "L001");
    assert_eq!(diagnostic.stage, "lexer");
    assert_eq!(
        diagnostic.message,
        "Unexpected character '!' at line 2 col 5"
    );

    let err = parse("search synth\nfoo(-true)").expect_err("-true is not a number");
    let diagnostic = err.diagnostic.expect("carries a diagnostic");
    assert_eq!(diagnostic.code, "P001");
    assert_eq!(diagnostic.stage, "parser");
    assert_eq!(diagnostic.message, "Expected number");
    assert_eq!(
        diagnostic.location.map(|l| (l.line, l.column)),
        Some((2.0, 6.0))
    );
}
