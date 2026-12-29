//! Focused coverage for the S003, S004 and S009 validator diagnostics.
//!
//! Every program here is compiled against the catalog registry, and each
//! assertion pins the exact code, message, identifier and location of the
//! diagnostic of interest. `part { ... }` bodies are covered alongside
//! top-level and block-scoped statements.
//!
//! Two shape rules are pinned explicitly because they are easy to get wrong:
//! the S004 and part-body S003 keywords are attached to nodes that carry no
//! source position, and the S003 message names the variable only when the bare
//! text does not already contain it.

use noisemaker_dsl::{Registry, Value, compile};

/// The diagnostics `src` produces, in order.
fn diagnostics(src: &str) -> Vec<Value> {
    compiled(src)
        .get("diagnostics")
        .as_array()
        .unwrap_or_else(|| panic!("{src:?} has no diagnostics array"))
        .clone()
}

/// The AST `src` compiles to.
fn compiled(src: &str) -> Value {
    let registry = Registry::with_catalog();
    compile(src, &registry).unwrap_or_else(|e| panic!("{src:?} failed to compile: {e}"))
}

/// The diagnostics whose `code` is `code`.
fn with_code(src: &str, code: &str) -> Vec<Value> {
    diagnostics(src)
        .into_iter()
        .filter(|d| d.get("code").as_str() == Some(code))
        .collect()
}

/// The only diagnostic `src` produces, which must have `code`.
fn only(src: &str, code: &str) -> Value {
    let found = diagnostics(src);
    let codes: Vec<String> = found
        .iter()
        .map(|d| d.get("code").as_str().unwrap_or("?").to_owned())
        .collect();
    assert_eq!(codes, vec![code.to_owned()], "diagnostics of {src:?}");
    found.into_iter().next().expect("one diagnostic")
}

fn text(diag: &Value, key: &str) -> String {
    diag.get(key).as_str().unwrap_or_default().to_owned()
}

/// `diag` is reported at `line`/`column` (both 1-based, on the token).
fn at(diag: &Value, line: f64, column: f64) {
    let location = diag.get("location");
    assert_eq!(
        location.get("line").as_f64(),
        Some(line),
        "line of {:?}",
        diag.to_json()
    );
    assert_eq!(
        location.get("column").as_f64(),
        Some(column),
        "column of {:?}",
        diag.to_json()
    );
}

/// `diag` carries no `location` object at all.
fn unlocated(diag: &Value) {
    assert!(
        diag.get("location").is_nullish(),
        "unexpected location: {:?}",
        diag.to_json()
    );
}

/// A `part a` declaration holding `body`, instantiated once and written.
fn part(body: &str) -> String {
    format!(
        "search synth, filter, mixer\npart a {{\n{body}\n}}\nnoise().use(a).write(o0)\nrender(o0)"
    )
}

// ---------------------------------------------------------------------------
// S004: `let` of `null`/`undefined`.
//
// The diagnostic is raised on the rejected binding's `VarAssign` node. That
// node keeps its source text out of the AST, so no location can be attached at
// any scope: the top-level, block and part forms are all unlocated and carry
// the name through `identifier` and the message instead.
// ---------------------------------------------------------------------------

#[test]
fn top_level_let_of_null_or_undefined_is_unlocated_s004() {
    for (name, value) in [("x", "null"), ("y", "undefined")] {
        let src = format!("search filter\nlet {name} = {value}\nrender(o0)");
        let diag = only(&src, "S004");
        assert_eq!(
            text(&diag, "message"),
            format!("Cannot assign null or undefined: '{name}'")
        );
        assert_eq!(text(&diag, "identifier"), name);
        assert_eq!(text(&diag, "severity"), "error");
        unlocated(&diag);
        // The rejected binding keeps its AST node, and that node has no `loc`.
        let ast = compiled(&src);
        let node = ast.get("vars").get("0");
        assert_eq!(text(&node, "name"), name);
        assert!(
            !node.to_json().unwrap_or_default().contains("\"loc\""),
            "VarAssign gained a loc: {:?}",
            node.to_json()
        );
    }
}

#[test]
fn block_scoped_let_of_null_or_undefined_is_unlocated_s004() {
    for (name, value) in [("x", "null"), ("y", "undefined")] {
        let src = format!("search filter\nif (1) {{\nlet {name} = {value}\n}}\nrender(o0)");
        let diag = only(&src, "S004");
        assert_eq!(
            text(&diag, "message"),
            format!("Cannot assign null or undefined: '{name}'")
        );
        assert_eq!(text(&diag, "identifier"), name);
        unlocated(&diag);
        // The block statement carries the rejected binding under `then`.
        let ast = compiled(&src);
        let branch = ast.get("plans").get("0").get("then").get("0");
        assert_eq!(text(&branch, "type"), "VarAssign");
        assert_eq!(text(&branch, "name"), name);
    }
}

#[test]
fn part_scoped_let_of_null_or_undefined_is_unlocated_s004() {
    for (name, value) in [("x", "null"), ("y", "undefined")] {
        let src = part(&format!("let {name} = {value}\nnoise()"));
        let diag = only(&src, "S004");
        assert_eq!(
            text(&diag, "message"),
            format!("Cannot assign null or undefined: '{name}'")
        );
        assert_eq!(text(&diag, "identifier"), name);
        assert_eq!(text(&diag, "severity"), "error");
        unlocated(&diag);
        // The part body keeps the binding node, again without a `loc`.
        let ast = compiled(&src);
        let body = ast.get("parts").get("0").get("body");
        assert_eq!(text(&body.get("0"), "type"), "VarAssign");
        assert!(
            !body
                .get("0")
                .to_json()
                .unwrap_or_default()
                .contains("\"loc\""),
            "body VarAssign gained a loc: {:?}",
            body.to_json()
        );
    }
}

#[test]
fn each_rejected_binding_in_one_part_body_is_reported() {
    let found = with_code(&part("let x = null\nlet y = undefined\nnoise()"), "S004");
    let names: Vec<String> = found.iter().map(|d| text(d, "identifier")).collect();
    assert_eq!(names, vec!["x".to_owned(), "y".to_owned()], "{found:?}");
    for diag in &found {
        unlocated(diag);
    }
}

#[test]
fn s004_leaves_the_rest_of_the_program_validated() {
    // The binding is rejected, but nothing else is reported: the block and the
    // following chain both validate on their own.
    let src =
        "search synth, filter\nif (1) {\nlet x = null\n}\nnoise(seed: 2).write(o0)\nrender(o0)";
    let found = diagnostics(src);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(text(&found[0], "code"), "S004");
}

// ---------------------------------------------------------------------------
// S003: variables used before assignment.
//
// A read inside a top-level chain or block statement is located at the
// identifier token. A read inside a `part` body is attached to a node without a
// source position, so it is reported without a location but with the same
// message and `identifier`.
// ---------------------------------------------------------------------------

#[test]
fn top_level_read_before_let_is_located_at_the_use() {
    // `kk` is read in the chain on line 2, column 22, and bound on line 3.
    let diag = only(
        "search synth, filter\nnoise().invert(mode: kk).write(o0)\nlet kk = 1\nrender(o0)",
        "S003",
    );
    assert_eq!(
        text(&diag, "message"),
        "Variable used before assignment: 'kk'"
    );
    assert_eq!(text(&diag, "identifier"), "kk");
    assert_eq!(text(&diag, "severity"), "error");
    at(&diag, 2.0, 22.0);
}

#[test]
fn block_scoped_read_before_let_is_located_at_the_use() {
    let diag = only(
        "search synth, filter\nif (1) {\nnoise().invert(mode: kk).write(o0)\n}\nlet kk = 1\nrender(o0)",
        "S003",
    );
    assert_eq!(
        text(&diag, "message"),
        "Variable used before assignment: 'kk'"
    );
    assert_eq!(text(&diag, "identifier"), "kk");
    at(&diag, 3.0, 22.0);
}

#[test]
fn part_scoped_read_before_let_is_s003_without_a_location() {
    // Only top-level chain and block identifiers carry a position, so the same
    // read in a part body is reported without a location; the message still
    // names it because `kk` does not occur in the bare text.
    let diag = only(
        &part("noise().invert(mode: kk)\nlet kk = 2\nnoise()"),
        "S003",
    );
    assert_eq!(
        text(&diag, "message"),
        "Variable used before assignment: 'kk'"
    );
    assert_eq!(text(&diag, "identifier"), "kk");
    assert_eq!(text(&diag, "severity"), "error");
    unlocated(&diag);
}

#[test]
fn s003_message_names_the_read_only_when_the_bare_text_lacks_it() {
    // The base text is "Variable used before assignment". The name is appended
    // as ": '<name>'" only when that text does not already contain the name, so
    // `before` (a substring of "before assignment") stays bare while `zz` is
    // named. The rule reads the message text alone, which makes it identical at
    // block and part scope; only the location differs.
    let block = |name: &str| {
        format!(
            "search synth, filter\nif (1) {{\nnoise().invert(mode: {name}).write(o0)\n}}\nlet {name} = 1\nrender(o0)"
        )
    };

    let located = only(&block("before"), "S003");
    assert_eq!(text(&located, "message"), "Variable used before assignment");
    assert_eq!(text(&located, "identifier"), "before");
    at(&located, 3.0, 22.0);

    let located_named = only(&block("zz"), "S003");
    assert_eq!(
        text(&located_named, "message"),
        "Variable used before assignment: 'zz'"
    );
    at(&located_named, 3.0, 22.0);

    let body = only(
        &part("noise().invert(mode: before)\nlet before = 1\nnoise()"),
        "S003",
    );
    assert_eq!(text(&body, "message"), "Variable used before assignment");
    assert_eq!(text(&body, "identifier"), "before");
    unlocated(&body);

    let body_named = only(
        &part("noise().invert(mode: zz)\nlet zz = 1\nnoise()"),
        "S003",
    );
    assert_eq!(
        text(&body_named, "message"),
        "Variable used before assignment: 'zz'"
    );
    assert_eq!(text(&body_named, "identifier"), "zz");
    unlocated(&body_named);
}

#[test]
fn part_scoped_unbound_read_is_s003_and_a_bound_read_is_clean() {
    let unbound = only(&part("noise().invert(mode: k)\nnoise()"), "S003");
    assert_eq!(
        text(&unbound, "message"),
        "Variable used before assignment: 'k'"
    );
    assert_eq!(text(&unbound, "identifier"), "k");

    for body in [
        "let k = 2\nnoise().invert(mode: k)\nnoise()",
        "let m = 2\nnoise().invert(mode: m)\nnoise()",
    ] {
        let found = diagnostics(&part(body));
        assert!(found.is_empty(), "{body:?}: {found:?}");
    }
}

#[test]
fn a_binding_ahead_of_its_block_keeps_the_block_clean() {
    let clean = "search synth, filter\nlet zz = 1\nif (1) {\nnoise().invert(mode: zz).write(o0)\n}\nrender(o0)";
    let found = diagnostics(clean);
    assert!(found.is_empty(), "{found:?}");
    // The forward reference is what trips S003; the same block after the
    // binding is clean.
    let forward = "search synth, filter\nif (1) {\nnoise().invert(mode: zz).write(o0)\n}\nlet zz = 1\nrender(o0)";
    assert_eq!(with_code(forward, "S003").len(), 1);
}

// ---------------------------------------------------------------------------
// S009: too many positional arguments. The first surplus argument is named by
// its own literal; columns point at the start of that literal.
// ---------------------------------------------------------------------------

#[test]
fn two_positionals_match_blur_and_a_third_is_located_s009() {
    let clean = "search synth, filter\nnoise().blur(1,2).write(o0)\nrender(o0)";
    assert!(diagnostics(clean).is_empty(), "{:?}", diagnostics(clean));

    // `blur` takes 2, so the `3` starting at column 18 is surplus.
    let diag = only(
        "search synth, filter\nnoise().blur(1,2,3).write(o0)\nrender(o0)",
        "S009",
    );
    assert_eq!(
        text(&diag, "message"),
        "Too many positional arguments for blur(): 'blur' takes 2"
    );
    assert_eq!(text(&diag, "severity"), "error");
    assert_eq!(text(&diag, "identifier"), "3");
    at(&diag, 2.0, 18.0);
}

#[test]
fn overflow_above_two_extra_positionals_reports_only_the_first() {
    for src in [
        "search synth, filter\nnoise().blur(1,2,3,4).write(o0)\nrender(o0)",
        "search synth, filter\nnoise().blur(1,2,3,4,5).write(o0)\nrender(o0)",
    ] {
        let found = with_code(src, "S009");
        assert_eq!(found.len(), 1, "{src:?}: {found:?}");
        assert_eq!(text(&found[0], "identifier"), "3");
        at(&found[0], 2.0, 18.0);
    }
}

#[test]
fn block_scoped_overflow_is_s009_on_the_body_line() {
    let diag = only(
        "search synth, filter\nif (1) {\nnoise().blur(1,2,3).write(o0)\n}\nrender(o0)",
        "S009",
    );
    assert_eq!(text(&diag, "identifier"), "3");
    at(&diag, 3.0, 18.0);
}

#[test]
fn part_scoped_overflow_reports_only_the_first_surplus_argument() {
    // The body's first statement is line 3; the surplus `3` starts at 18.
    let diag = only(&part("noise().blur(1,2,3)\nnoise()"), "S009");
    assert_eq!(
        text(&diag, "message"),
        "Too many positional arguments for blur(): 'blur' takes 2"
    );
    assert_eq!(text(&diag, "severity"), "error");
    assert_eq!(text(&diag, "identifier"), "3");
    at(&diag, 3.0, 18.0);

    let five = with_code(&part("noise().blur(1,2,3,4,5)\nnoise()"), "S009");
    assert_eq!(five.len(), 1, "{five:?}");
    assert_eq!(text(&five[0], "identifier"), "3");
    at(&five[0], 3.0, 18.0);
}

#[test]
fn noise_thirteen_positionals_fit_and_the_fourteenth_is_s009() {
    let fits = "search synth, filter\nnoise(1,2,3,4,5,6,7,8,9,10,11,12,13).write(o0)\nrender(o0)";
    assert!(
        with_code(fits, "S009").is_empty(),
        "{:?}",
        with_code(fits, "S009")
    );

    let diag = only(
        "search synth, filter\nnoise(1,2,3,4,5,6,7,8,9,10,11,12,13,14).write(o0)\nrender(o0)",
        "S009",
    );
    assert_eq!(
        text(&diag, "message"),
        "Too many positional arguments for noise(): 'noise' takes 13"
    );
    assert_eq!(text(&diag, "identifier"), "14");
    at(&diag, 2.0, 37.0);
}

#[test]
fn let_bound_overflow_beside_valid_bindings_and_calls() {
    // The surplus is charged once, at the binding's own call literal (line 3,
    // column 18), whether the effect is then called bare or with an argument,
    // and however many extra arguments were written.
    for call in ["noise().b()", "noise().b(a1)"] {
        let src = format!(
            "search synth, filter\nlet a1 = 1\nlet b = blur(1,2,3)\n{call}.write(o0)\nrender(o0)"
        );
        let found = with_code(&src, "S009");
        assert_eq!(found.len(), 1, "{call}: {found:?}");
        assert_eq!(text(&found[0], "identifier"), "3");
        at(&found[0], 3.0, 18.0);
    }

    // Three extra positionals still yield the single first surplus argument.
    let wide = only(
        "search synth, filter\nlet q = 1\nlet wide = blur(1,2,3,4)\nnoise().wide().write(o0)\nrender(o0)",
        "S009",
    );
    assert_eq!(text(&wide, "identifier"), "3");
    at(&wide, 3.0, 21.0);

    // A sibling binding within arity keeps the program clean.
    let clean =
        "search synth, filter\nlet a1 = 1\nlet b = blur(1,2)\nnoise().b().write(o0)\nrender(o0)";
    assert!(
        with_code(clean, "S009").is_empty(),
        "{:?}",
        with_code(clean, "S009")
    );
}

#[test]
fn part_scoped_let_bound_overflow_is_s009_at_the_binding() {
    // Body line 1 is file line 3: `let seedish = 4`, line 4 is the binding.
    let diag = only(
        &part("let seedish = 4\nlet wide = blur(1,2,3,4,5)\nnoise().wide(seedish)"),
        "S009",
    );
    assert_eq!(
        text(&diag, "message"),
        "Too many positional arguments for blur(): 'blur' takes 2"
    );
    assert_eq!(text(&diag, "identifier"), "3");
    at(&diag, 4.0, 21.0);

    let clean = diagnostics(&part("let a1 = 1\nlet b = blur(1,2)\nnoise().b()"));
    assert!(clean.is_empty(), "{clean:?}");
}

#[test]
fn a_spliced_argument_is_the_surplus_one_and_has_no_location() {
    // `b` is bound to a two-positional `blur`, so passing `a1` at the call site
    // splices a third positional in. The chain argument node carries no `loc`,
    // so this form is unlocated while the binding-side overflow above is not.
    let diag = only(
        "search synth, filter\nlet a1 = 1\nlet b = blur(1,2)\nnoise().b(a1).write(o0)\nrender(o0)",
        "S009",
    );
    assert_eq!(text(&diag, "identifier"), "a1");
    unlocated(&diag);
}

#[test]
fn keyword_arguments_and_a_trailing_comma_add_no_positional() {
    for src in [
        "search synth, filter\nnoise().blur(radiusX: 2, radiusY: 3).write(o0)\nrender(o0)",
        "search synth, filter\nnoise().blur(1,2,).write(o0)\nrender(o0)",
    ] {
        let found = diagnostics(src);
        assert!(found.is_empty(), "{src:?}: {found:?}");
    }
}
