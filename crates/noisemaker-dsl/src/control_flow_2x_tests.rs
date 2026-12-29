//! Control-flow and statement contract of the 2.x parser: `if`/`elif`/`else`,
//! `let`, `break`/`continue`/`return`, and the mid-program `search` diagnostic
//! (P004).
//!
//! Anchored on the canonical 2.x reference (`shaders/src/lang/parser.js`,
//! `parseStatement`/`parseBlock`): the header comments of an `if`/`elif`/`else`
//! are *preserved*, not discarded. Comments before `if`, after `(`, after the
//! condition and before the `{` become `leadingComments` of the block's first
//! statement; comments before an `elif`/`else` keyword and after it attach the
//! same way — but a comment with no `elif`/`else` behind it is not stolen from
//! the next statement. `let` skips no comments at all. Bare `break`,
//! `continue`, `return` and `return <expr>` are their own nodes, and a `search`
//! after any statement is P004.

use crate::lexer;
use crate::parser::{self, ParseOptions};
use crate::registry::Registry;
use crate::value::Value;

fn parse(src: &str) -> Result<Value, lexer::DiagnosticError> {
    let tokens = lexer::lex_with_diagnostics(src)?;
    parser::parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

fn parse_ok(src: &str) -> Value {
    parse(src).unwrap_or_else(|e| panic!("rejected {src:?}: {e}"))
}

/// `(code, message, line, column)` of the parse failure.
fn parse_failure(src: &str) -> (String, String, f64, f64) {
    let err = match parse(src) {
        Ok(ast) => panic!("accepted {src:?} as {ast:?}"),
        Err(e) => e,
    };
    let source = format!("{err}");
    let diag = err
        .diagnostic
        .unwrap_or_else(|| panic!("no diagnostic for {src:?}: {source}"));
    let loc = diag.location.expect("diagnostic carries a location");
    (
        diag.code.to_owned(),
        diag.message.clone(),
        loc.line,
        loc.column,
    )
}

/// The first plan of a program.
fn plan0(ast: &Value) -> &Value {
    ast.get("plans").at(0)
}

fn plan_types(ast: &Value) -> Vec<String> {
    ast.get("plans")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|p| p.get("type").as_str().unwrap_or("?").to_owned())
        .collect()
}

fn number(v: &Value) -> Option<f64> {
    v.get("value").as_f64()
}

/// `node.leadingComments` as strings.
fn leading(v: &Value) -> Vec<String> {
    v.get("leadingComments")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|c| c.as_str().unwrap_or("?").to_owned())
        .collect()
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn if_header_comments_ride_on_the_first_statement_of_each_block() {
    // The canonical program of the reference: every header comment is kept.
    let src = "search synth\nif /*a*/ (/*b*/ 1 /*c*/) /*d*/ {break} /*e*/ elif /*f*/ (2) /*g*/ \
               {continue} /*h*/ else /*i*/ {return} /*j*/\nrender(o0)";
    let ast = parse_ok(src);

    let if_stmt = plan0(&ast);
    assert_eq!(if_stmt.get("type").as_str(), Some("IfStmt"));
    assert_eq!(number(if_stmt.get("condition")), Some(1.0));

    let then = if_stmt.get("then").as_array().cloned().unwrap_or_default();
    assert_eq!(then.len(), 1);
    assert_eq!(then[0].get("type").as_str(), Some("Break"));
    assert_eq!(
        leading(&then[0]),
        strs(&["/*a*/", "/*b*/", "/*c*/", "/*d*/"])
    );

    let elif = if_stmt.get("elif").as_array().cloned().unwrap_or_default();
    assert_eq!(elif.len(), 1);
    assert_eq!(number(elif[0].get("condition")), Some(2.0));
    let elif_body = elif[0].get("then").as_array().cloned().unwrap_or_default();
    assert_eq!(elif_body.len(), 1);
    assert_eq!(elif_body[0].get("type").as_str(), Some("Continue"));
    assert_eq!(leading(&elif_body[0]), strs(&["/*e*/", "/*f*/", "/*g*/"]));

    let else_body = if_stmt
        .get("else")
        .as_array()
        .cloned()
        .expect("else carries a body");
    assert_eq!(else_body.len(), 1);
    assert_eq!(else_body[0].get("type").as_str(), Some("Return"));
    assert_eq!(leading(&else_body[0]), strs(&["/*h*/", "/*i*/"]));

    // No `elif`/`else` behind it, so the comment belongs to `render`.
    let render = ast.get("render");
    assert_eq!(render.get("name").as_str(), Some("o0"));
    assert_eq!(leading(render), strs(&["/*j*/"]));
}

#[test]
fn if_node_shape_is_if_stmt_with_then_elif_else() {
    let ast = parse_ok("search synth\nif (1) { let b = 2 } render(o0)");
    let if_stmt = plan0(&ast);
    assert_eq!(if_stmt.get("type").as_str(), Some("IfStmt"));
    assert_eq!(number(if_stmt.get("condition")), Some(1.0));
    let then = if_stmt.get("then").as_array().cloned().unwrap_or_default();
    assert_eq!(then.len(), 1);
    assert_eq!(then[0].get("type").as_str(), Some("VarAssign"));
    assert_eq!(then[0].get("name").as_str(), Some("b"));
    assert_eq!(number(then[0].get("expr")), Some(2.0));
    assert_eq!(
        if_stmt.get("elif").as_array().map(|a| a.len()),
        Some(0),
        "no elif entries without an elif"
    );
    assert!(if_stmt.get("else").is_null(), "else is null without else");
}

#[test]
fn chained_elif_and_else_parse_into_one_if_stmt() {
    let ast = parse_ok("search synth\nif (1) { } elif (2) { } elif (3) { } else { } render(o0)");
    let if_stmt = plan0(&ast);
    assert_eq!(if_stmt.get("type").as_str(), Some("IfStmt"));
    let elif = if_stmt.get("elif").as_array().cloned().unwrap_or_default();
    assert_eq!(elif.len(), 2);
    assert_eq!(number(elif[0].get("condition")), Some(2.0));
    assert_eq!(number(elif[1].get("condition")), Some(3.0));
    assert!(elif[0].get("then").as_array().is_some());
    assert!(if_stmt.get("else").as_array().is_some(), "else is a body");
    assert_eq!(plan_types(&ast), vec!["IfStmt".to_owned()]);
}

#[test]
fn comments_around_if_header_are_accepted_and_kept() {
    // Before '(', after '(', before ')', before '{' — each in isolation.
    for (src, expected) in [
        ("search synth\nif /*a*/ (1) { break } render(o0)", "/*a*/"),
        ("search synth\nif (/*a*/ 1) { break } render(o0)", "/*a*/"),
        ("search synth\nif (1 /*a*/) { break } render(o0)", "/*a*/"),
        ("search synth\nif (1) /*a*/ { break } render(o0)", "/*a*/"),
    ] {
        let ast = parse_ok(src);
        let if_stmt = plan0(&ast);
        assert_eq!(if_stmt.get("type").as_str(), Some("IfStmt"), "{src}");
        assert_eq!(
            number(if_stmt.get("condition")),
            Some(1.0),
            "the comment must not change the condition of {src}"
        );
        let then = if_stmt.get("then").as_array().cloned().unwrap_or_default();
        assert_eq!(then.len(), 1, "{src}");
        assert_eq!(leading(&then[0]), strs(&[expected]), "{src}");
    }
}

#[test]
fn comments_before_else_and_elif_are_accepted_and_kept() {
    let ast =
        parse_ok("search synth\nif /*a*/ (1) /*b*/ { break } else /*d*/ { continue } render(o0)");
    let if_stmt = plan0(&ast);
    assert_eq!(if_stmt.get("type").as_str(), Some("IfStmt"));
    assert_eq!(number(if_stmt.get("condition")), Some(1.0));
    let then = if_stmt.get("then").as_array().cloned().unwrap_or_default();
    assert_eq!(leading(&then[0]), strs(&["/*a*/", "/*b*/"]));
    let else_body = if_stmt
        .get("else")
        .as_array()
        .cloned()
        .expect("the else body is parsed");
    assert_eq!(leading(&else_body[0]), strs(&["/*d*/"]));

    let ast = parse_ok("search synth\nif (1) { break } /*a*/ elif (2) { continue } render(o0)");
    let elif = plan0(&ast)
        .get("elif")
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert_eq!(elif.len(), 1);
    assert_eq!(number(elif[0].get("condition")), Some(2.0));
    let elif_body = elif[0].get("then").as_array().cloned().unwrap_or_default();
    assert_eq!(leading(&elif_body[0]), strs(&["/*a*/"]));
}

#[test]
fn comment_before_elif_else_is_not_stolen_when_none_follows() {
    // With no elif/else behind it, the comment belongs to the next statement.
    let ast = parse_ok("search synth\nif (1) { } /*a*/\nrender(o0)");
    let if_stmt = plan0(&ast);
    assert_eq!(if_stmt.get("type").as_str(), Some("IfStmt"));
    assert!(if_stmt.get("else").is_null());
    let render = ast.get("render");
    assert_eq!(render.get("name").as_str(), Some("o0"));
    assert_eq!(leading(render), strs(&["/*a*/"]));

    // Same program with the else present: the comment stays on the branch.
    let ast = parse_ok("search synth\nif (1) { break } /*a*/ else /*b*/ { continue } render(o0)");
    let if_stmt = plan0(&ast);
    let else_body = if_stmt
        .get("else")
        .as_array()
        .cloned()
        .expect("the else body is parsed");
    assert_eq!(leading(&else_body[0]), strs(&["/*a*/", "/*b*/"]));
    assert!(leading(ast.get("render")).is_empty());
}

#[test]
fn let_does_not_skip_comments_at_any_position() {
    for (src, code, message) in [
        (
            "search synth\nlet /*c*/ x = 1\nrender(o0)",
            "P001",
            "Expected identifier",
        ),
        (
            "search synth\nlet x /*c*/ = 1\nrender(o0)",
            "P001",
            "Expect '='",
        ),
        (
            "search synth\nlet x = /*c*/ 1\nrender(o0)",
            "P001",
            "Expected expression after '='",
        ),
    ] {
        let (got_code, got_message, _, _) = parse_failure(src);
        assert_eq!(got_code, code, "{src}");
        assert!(got_message.starts_with(message), "{src}: {got_message}");
    }
}

#[test]
fn let_with_expression_is_var_assign() {
    let ast = parse_ok("search synth\nlet x = 1\nrender(o0)");
    let var = ast.get("vars").at(0);
    assert_eq!(var.get("type").as_str(), Some("VarAssign"));
    assert_eq!(var.get("name").as_str(), Some("x"));
    assert_eq!(number(var.get("expr")), Some(1.0));
}

#[test]
fn let_with_missing_rhs_is_p001_at_the_next_statement() {
    let (code, message, line, col) = parse_failure("search synth\nlet x =\nrender(o0)");
    assert_eq!(code, "P001");
    assert!(
        message.starts_with("Expected expression after '='"),
        "{message}"
    );
    assert_eq!((line, col), (3.0, 1.0), "reported on `render`");
}

#[test]
fn break_continue_return_are_bare_nodes_and_return_carries_a_value() {
    let ast = parse_ok("search synth\nbreak\ncontinue\nreturn\nrender(o0)");
    assert_eq!(
        plan_types(&ast),
        vec![
            "Break".to_owned(),
            "Continue".to_owned(),
            "Return".to_owned()
        ]
    );
    let plans = ast.get("plans").as_array().cloned().unwrap_or_default();
    // `return` with no expression carries no `value` key at all, not a null.
    assert!(
        !plans[2]
            .as_object()
            .is_some_and(|o| o.contains_key("value")),
        "bare return has no value key: {:?}",
        plans[2]
    );

    let ast = parse_ok("search synth\nreturn 1\nrender(o0)");
    let r = plan0(&ast);
    assert_eq!(r.get("type").as_str(), Some("Return"));
    assert_eq!(number(r.get("value")), Some(1.0));

    // Comments inside a branch still attach to the bare node.
    let ast = parse_ok("search synth\nif (1) { /*a*/ break } render(o0)");
    let then = plan0(&ast)
        .get("then")
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert_eq!(then[0].get("type").as_str(), Some("Break"));
    assert_eq!(leading(&then[0]), strs(&["/*a*/"]));
}

#[test]
fn missing_paren_after_if_is_p001() {
    let (code, message, line, col) = parse_failure("search synth\nif 1 { } render(o0)");
    assert_eq!(code, "P001");
    assert!(message.starts_with("Expect '('"), "{message}");
    assert_eq!((line, col), (2.0, 4.0), "reported on the `1`");
}

#[test]
fn standalone_elif_and_else_are_p001() {
    for src in [
        "search synth\nelif (1) { } render(o0)",
        "search synth\nelse { } render(o0)",
    ] {
        let (code, _, line, col) = parse_failure(src);
        assert_eq!(code, "P001", "{src}");
        assert_eq!((line, col), (2.0, 1.0), "{src}");
    }
}

#[test]
fn unclosed_if_block_is_p001() {
    let (code, _, _, _) = parse_failure("search synth\nif (1) { render(o0)");
    assert_eq!(code, "P001", "the unclosed block is reported");
}

#[test]
fn mid_program_search_is_p004() {
    let (code, message, line, col) =
        parse_failure("search synth\nfoo(1.5)\nsearch synth\nrender(o0)");
    assert_eq!(code, "P004");
    assert!(
        message.starts_with("'search' directive must appear before other statements"),
        "{message}"
    );
    assert_eq!((line, col), (3.0, 1.0), "reported on the second `search`");

    // A `let` also counts as a statement before the directive.
    let (code, _, line, col) = parse_failure("search synth\nlet x = 1\nsearch synth\nrender(o0)");
    assert_eq!(code, "P004");
    assert_eq!((line, col), (3.0, 1.0));
}
