//! Call-chain layout is not meaning: multiline whitespace and newline
//! continuation parity with the canonical Noisemaker 2.x reference.
//!
//! The 2.x lexer drops spaces, tabs, `\r` and `\n` *between* tokens, so
//! indentation, blank lines, CRLF (or lone CR) line ends and a comment before
//! the dot all leave a chain intact; a member may be reached across a line
//! break either before the dot (`noise()\n  .blur()`) or after it
//! (`noise().\n  blur()`). A line break is not itself a terminator: two chains
//! on consecutive lines stay two plans.
//!
//! A break is layout only *between* tokens. Inside a quoted string the 2.x
//! lexer ends the literal and raises L002 (`shaders/src/lang/lexer.js:444-453`
//! at `b2e86e10`), so that layout is invalid rather than ignored; an escaped
//! line continuation is legal and is a different construct.

use crate::compiler::{CompileOptions, compile_graph};
use crate::diagnostics::DIAGNOSTICS;
use crate::lexer::lex_with_diagnostics;
use crate::value::{Object, Value};
use crate::{Registry, compile};

const HEAD: &str = "search synth, filter\n";

/// `Registry::with_catalog()` re-parses the embedded effects manifest and
/// palette table (~200 ms) on every call, so loading it per assertion would
/// cost this module a minute of pure JSON parsing. `Registry` holds `Rc`s and
/// is therefore not `Sync`, so it is cached per test thread instead of in a
/// `OnceLock`.
fn with_catalog<R>(f: impl FnOnce(&Registry) -> R) -> R {
    thread_local! {
        static CATALOG: Registry = Registry::with_catalog();
    }
    CATALOG.with(|registry| f(registry))
}

/// One entry per validated plan: the chain ops, then `@write`.
fn plans_with(src: &str, registry: &Registry) -> Result<Vec<String>, String> {
    let ast = compile(src, registry).map_err(|e| e.to_string())?;
    Ok(ast
        .get("plans")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|plan| {
            let steps: Vec<String> = plan
                .get("chain")
                .as_array()
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|step| step.get("op").as_str().unwrap_or("?").to_owned())
                .collect();
            let write = plan.get("write").get("name").as_str().unwrap_or("-");
            format!("{}@{write}", steps.join(","))
        })
        .collect())
}

fn plans(body: &str) -> Vec<String> {
    let src = format!("{HEAD}{body}");
    with_catalog(|registry| plans_with(&src, registry))
        .unwrap_or_else(|e| panic!("compiles: {e}\n{body}"))
}

/// Pass ids of the compiled graph, which is where chain layout must not show.
fn passes(body: &str) -> Vec<String> {
    let src = format!("{HEAD}{body}");
    with_catalog(|registry| {
        let graph = compile_graph(&src, registry, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("graph compiles: {e}\n{body}"));
        graph
            .get("passes")
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(|pass| pass.get("id").as_str().unwrap_or("?").to_owned())
            .collect()
    })
}

/// The AST with `*Comments` keys and `loc` stripped. Both are metadata whose
/// value legitimately follows the layout (a comment's text, a token's line and
/// column), so what remains is only the program's meaning — which no line
/// layout may change.
fn shape(body: &str) -> Value {
    fn strip(v: &Value) -> Value {
        match v {
            Value::Object(o) => {
                let mut out = Object::new();
                for (k, child) in o.iter() {
                    if k.ends_with("Comments") || k == "loc" || k == "location" {
                        continue;
                    }
                    out.insert(k.as_str(), strip(child));
                }
                Value::Object(out)
            }
            Value::Array(items) => Value::Array(items.iter().map(strip).collect()),
            other => other.clone(),
        }
    }
    let src = format!("{HEAD}{body}");
    strip(
        &with_catalog(|registry| compile(&src, registry))
            .unwrap_or_else(|e| panic!("compiles: {e}\n{body}")),
    )
}

/// Assert `body` plans, passes and shapes exactly like `flat`.
fn same_as(body: &str, flat: &str) {
    assert_eq!(plans(body), plans(flat), "plans for {body:?}");
    assert_eq!(passes(body), passes(flat), "passes for {body:?}");
    assert_eq!(shape(body), shape(flat), "shape for {body:?}");
}

const FLAT: &str = "noise().blur().write(o0)\nrender(o0)\n";

fn flat_plan() -> Vec<String> {
    vec!["synth.noise,filter.blur,_write@o0".to_owned()]
}

#[test]
fn indentation_and_blank_lines_are_layout() {
    assert_eq!(plans(FLAT), flat_plan());
    for body in [
        "noise()\n  .blur()\n  .write(o0)\nrender(o0)\n",
        "noise()\n\n  .blur()\n\n  .write(o0)\n\nrender(o0)\n",
        "noise()\n\t.\tblur()\n\t.\twrite(o0)\nrender(o0)\n",
        "noise() . blur() . write(o0)\nrender(o0)\n",
        "noise().   \n   blur()\n.write(o0)\nrender(o0)\n",
        "noise()\n\n\n\n\n\n.blur()\n.write(o0)\nrender(o0)\n",
    ] {
        same_as(body, FLAT);
    }
}

#[test]
fn a_dot_may_lead_or_trail_a_line() {
    for body in [
        "noise().\n  blur().\n  write(o0)\nrender(o0)\n",
        "noise().\n\n  blur().\n\n  write(o0)\nrender(o0)\n",
        "noise().blur().\n\n\nwrite(o0)\nrender(o0)\n",
        "noise()\n.\nblur()\n.\nwrite(o0)\nrender(o0)\n",
        "noise()\n  .\n\n  blur()\n\n  .\nwrite(o0)\nrender(o0)\n",
    ] {
        same_as(body, FLAT);
    }
}

#[test]
fn comments_before_or_after_the_dot_are_layout() {
    for body in [
        "noise()\n  // soften\n  .blur()\n  .write(o0)\nrender(o0)\n",
        "noise(). // soften\n  blur()\n  .write(o0)\nrender(o0)\n",
        "noise().blur() // soften\n  .write(o0)\nrender(o0)\n",
        "noise().blur() /* soften */ .write(o0)\nrender(o0)\n",
        "noise().blur()\n/* a\n b */\n.write(o0)\nrender(o0)\n",
        "noise().blur() /* a\n b */ .write(o0)\nrender(o0)\n",
        "noise()\n  // a\n  // b\n\n  /* c */\n  .blur()\n  .write(o0)\nrender(o0)\n",
        "noise()\n. // one\n// two\nblur()\n.write(o0)\nrender(o0)\n",
        "noise()\n.\n/* soften\n   twice */\nblur()\n.write(o0)\nrender(o0)\n",
    ] {
        same_as(body, FLAT);
    }
}

#[test]
fn line_ends_crlf_and_lone_cr_are_the_same_separators() {
    for body in [
        FLAT.replace('\n', "\r\n"),
        FLAT.replace('\n', "\r"),
        "noise()\r\n  // soften\r\n  .blur()\r\n  .write(o0)\r\nrender(o0)\r\n".to_owned(),
        "noise().\r\nblur().\r\nwrite(o0)\r\nrender(o0)\r\n".to_owned(),
    ] {
        same_as(&body, FLAT);
    }
}

#[test]
fn a_member_name_may_be_separated_from_its_paren() {
    for body in [
        "noise().blur().write\n(o0)\nrender(o0)\n",
        "noise().blur().write(o0)\nrender( o0 )\n",
        "noise().blur()\t.\twrite\t(o0)\nrender(o0)\n",
        "noise().blur()\n\n\n.write\n\n\n(o0)\nrender(o0)\n",
        "noise()\n.blur\n(\n)\n.write(o0)\nrender(o0)\n",
    ] {
        same_as(body, FLAT);
    }
}

#[test]
fn multiline_argument_lists_match_the_single_line_form() {
    let flat = "noise().blur(radiusX: 4, radiusY: 2).write(o0)\nrender(o0)\n";
    for body in [
        "noise().blur(\n  radiusX: 4,\n  radiusY: 2\n).write(o0)\nrender(o0)\n",
        "noise().blur(\n  radiusX: 4,\n  radiusY: 2,\n)\n  .write(o0)\nrender(o0)\n",
        "noise().blur(\n\n  radiusX: 4,\n\n  radiusY: 2,\n\n).write(o0)\nrender(o0)\n",
        "noise().blur\n(radiusX: 4, radiusY: 2).write(o0)\nrender(o0)\n",
        "noise()\n.blur\n(\nradiusX: 4,\nradiusY: 2,\n)\n.write(o0)\nrender(o0)\n",
        "noise().blur(\n  radiusX: 4, // x\n  radiusY: 2\n).write(o0)\nrender(o0)\n",
        "noise().blur(\n  /* x */ radiusX: 4,\n  radiusY: 2\n).write(o0)\nrender(o0)\n",
        "noise().blur(radiusX: 4,\n radiusY: 2).write(o0)\nrender(o0)\n",
    ] {
        same_as(body, flat);
    }
}

#[test]
fn a_bare_newline_still_ends_the_statement() {
    let flat = plans(FLAT);
    for body in [
        "noise().blur().write(o0)\nnoise().blur().write(o1)\nrender(o0)\n",
        "noise().blur().write(o0)\n\n\nnoise().blur().write(o1)\nrender(o0)\n",
        "noise().blur().write(o0)\n// break\nnoise().blur().write(o1)\nrender(o0)\n",
    ] {
        let got = plans(body);
        assert_eq!(got.len(), 2, "{body:?}");
        assert_eq!(got[0], flat[0], "{body:?}");
        assert_eq!(got[1], "synth.noise,filter.blur,_write@o1", "{body:?}");
    }
}

#[test]
fn write_stays_chainable_across_a_line_break() {
    let one_line = "noise().write(o0).blur().write(o1)\nrender(o0)\n";
    assert_eq!(
        plans(one_line),
        vec!["synth.noise,_write,filter.blur,_write@o1".to_owned()]
    );
    for body in [
        "noise().write(o0)\n  .blur().write(o1)\nrender(o0)\n",
        "noise().write(o0)\n.blur().write(o1)\nrender(o0)\n",
        "noise().write(o0).\n  blur().\n  write(o1)\nrender(o0)\n",
        "noise().write(o0)\n\n  .blur().\n  write(o1)\nrender(o0)\n",
    ] {
        same_as(body, one_line);
    }
}

#[test]
fn a_subchain_block_body_may_be_laid_out_freely() {
    let flat = "noise().subchain(name: \"s\"){ .blur() }.write(o0)\nrender(o0)\n";
    assert_eq!(
        plans(flat),
        vec!["synth.noise,_subchain_begin,filter.blur,_subchain_end,_write@o0".to_owned()]
    );
    for body in [
        "noise().subchain(name: \"s\")\n{\n\n  .blur()\n\n}\n\n.write(o0)\nrender(o0)\n",
        "noise().subchain(name: \"s\") {\n  .\n  blur()\n}\n.write(o0)\nrender(o0)\n",
        "noise()\n.subchain(name: \"s\")\n{\n  .blur()\n}\n.write(o0)\nrender(o0)\n",
    ] {
        same_as(body, flat);
    }
}

#[test]
fn a_part_tail_continues_over_blank_lines_and_comments() {
    let flat = "part a {noise().invert()}\nuse(a).write(o0)\nrender(o0)\n";
    assert_eq!(
        plans(flat),
        vec!["synth.noise,filter.invert,_write@o0".to_owned()]
    );
    for body in [
        "part a {noise()\n  .invert()}\nuse(a).write(o0)\nrender(o0)\n",
        "part a {noise()\n\n  .invert()}\nuse(a).write(o0)\nrender(o0)\n",
        "part a {noise()\n  // tail\n  .invert()}\nuse(a).write(o0)\nrender(o0)\n",
        "part a {noise().\n  invert()}\nuse(a).write(o0)\nrender(o0)\n",
    ] {
        same_as(body, flat);
    }
}

#[test]
fn a_semicolon_and_a_newline_both_end_the_chain() {
    let flat = plans(FLAT);
    for body in ["noise().blur().write(o0);\nrender(o0)\n"] {
        assert_eq!(plans(body), flat, "{body:?}");
    }
}

/// L002's table message, which every intra-string break must carry.
fn l002_message() -> &'static str {
    DIAGNOSTICS
        .iter()
        .find(|d| d.code == "L002")
        .expect("L002 in the diagnostic table")
        .message
}

/// A raw line break inside a quoted string is not layout: the 2.x lexer ends
/// the literal there and reports L002 (`lexer.js:444-453`). This is the
/// negative counterpart to every positive case above — the same shapes are
/// legal between tokens and rejected inside a string, so the tests cannot pass
/// by treating all whitespace as insignificant.
#[test]
fn a_break_inside_a_quoted_string_is_l002_not_layout() {
    let expected = l002_message();
    let layouts = [
        // break right after the opening quote
        "noise().blur(name: \"a\nb\").write(o0)\n",
        // break right before the closing quote
        "noise().blur(name: \"ab\n\").write(o0)\n",
        // CRLF is still one bare break, not a continuation
        "noise().blur(name: \"a\r\nb\").write(o0)\n",
        // a lone CR is a break too
        "noise().blur(name: \"a\rb\").write(o0)\n",
        // a blank line inside the literal
        "noise().blur(name: \"a\n\nb\").write(o0)\n",
        // the second of two strings on the line
        "noise().subchain(name: \"s\", blendMode: \"m\nix\"){ .blur() }\n",
    ];
    for body in layouts {
        let src = format!("{HEAD}{body}render(o0)\n");
        let err = match lex_with_diagnostics(&src) {
            Ok(tokens) => panic!("lexed {body:?} as {} tokens", tokens.len()),
            Err(e) => e,
        };
        let text = err.to_string();
        let diag = err
            .diagnostic
            .unwrap_or_else(|| panic!("no diagnostic for {body:?}: {text}"));
        assert_eq!(diag.code, "L002", "code for {body:?}");
        assert!(
            diag.message.starts_with(expected),
            "message for {body:?}: {}",
            diag.message
        );

        // The same source must also fail to compile, as a SyntaxError carrying
        // the message — not be quietly accepted as layout.
        let compiled = with_catalog(|registry| compile(&src, registry));
        let text = match compiled {
            Ok(ast) => panic!("compiled {body:?} as {ast:?}"),
            Err(e) => e.to_string(),
        };
        assert!(text.contains("SyntaxError"), "kind for {body:?}: {text}");
        assert!(text.contains(expected), "text for {body:?}: {text}");
    }
}

/// An escaped line continuation is a different construct: `\` before the break
/// makes it part of the string, so the literal stays open across the line.
#[test]
fn an_escaped_line_continuation_inside_a_string_is_legal() {
    for body in [
        "noise().blur(name: \"a\\\nb\").write(o0)\nrender(o0)\n",
        "noise().blur(name: \"a\\\r\nb\").write(o0)\nrender(o0)\n",
    ] {
        let src = format!("{HEAD}{body}");
        with_catalog(|registry| {
            let tokens =
                lex_with_diagnostics(&src).unwrap_or_else(|e| panic!("lexes {body:?}: {e}"));
            assert!(
                tokens
                    .iter()
                    .any(|t| t.lexeme == "a\\\nb" || t.lexeme == "a\\\r\nb"),
                "string token kept for {body:?}"
            );
            let ast = compile(&src, registry).unwrap_or_else(|e| panic!("compiles {body:?}: {e}"));
            assert!(ast.get("plans").as_array().is_some(), "plans for {body:?}");
        });
    }
}
