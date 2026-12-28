//! GAP-838 (#1211): a `let`-held chain that refers to itself is an illegal
//! chain structure (S005), not an unbounded expansion.
//!
//! `let c = blendMode(blendTex: noise().c())` re-enters the `c` declaration
//! from inside its own argument chain. The expansion never terminates there,
//! so the Rust-GPU 2.x port tracks the let-held chains it is expanding and
//! reports S005 when one is reached again. The same applies to a mutual cycle
//! (`a` references `b`, `b` references `a`) and to a redeclared bare-alias
//! cycle (`let a = noise().noise(); let c = a(); let a = ...`).
//!
//! Every input below must finish quickly with a coded diagnostic instead of
//! looping. The controls keep compiling with no diagnostics: a self-referential
//! let that is never read, one whose earlier binding of the same name is what
//! the reference resolves, and a let-held chain read twice in sequence.

use crate::compiler::{CompileOptions, compile_graph, format_error};
use crate::{JsError, Registry, Value};

fn registry() -> Registry {
    Registry::with_catalog()
}

/// The `(code, identifier)` of every error diagnostic `validate` returns.
fn validation_errors(src: &str) -> Vec<(String, String)> {
    let reg = registry();
    let tokens = crate::lexer::lex(src).unwrap_or_else(|err| panic!("lex failed: {err:?}"));
    let ast = crate::parser::parse_with_registry(&tokens, &reg)
        .unwrap_or_else(|err| panic!("parse failed: {err:?}"));
    let compiled = crate::validator::validate(&ast, &reg)
        .unwrap_or_else(|err| panic!("validate raised {err:?} for {src}"));
    let snapshot = |list: &Value| -> Vec<(String, String)> {
        list.as_array()
            .expect("diagnostics")
            .iter()
            .filter(|d| d.get("severity").as_str() == Some("error"))
            .map(|d| {
                (
                    d.get("code").as_str().unwrap_or("?").to_owned(),
                    d.get("identifier").as_str().unwrap_or("?").to_owned(),
                )
            })
            .collect()
    };
    snapshot(compiled.get("diagnostics"))
}

/// The error codes `compile_graph` aborts with, which is what a caller sees.
fn graph_error_codes(src: &str) -> Vec<String> {
    let reg = registry();
    match compile_graph(src, &reg, &CompileOptions::default()) {
        Ok(_) => Vec::new(),
        Err(JsError::Thrown(thrown)) => thrown
            .get("diagnostics")
            .as_array()
            .expect("ERR_COMPILATION_FAILED carries diagnostics")
            .iter()
            .filter(|d| d.get("severity").as_str() == Some("error"))
            .map(|d| d.get("code").as_str().unwrap_or("?").to_owned())
            .collect(),
        Err(err) => panic!("compile_graph raised {err:?} for {src}"),
    }
}

fn assert_s005_cycle(case: &str, src: &str) {
    let errors = validation_errors(src);
    assert_eq!(
        errors.first().map(|(code, _)| code.as_str()),
        Some("S005"),
        "{case}: expected S005 first, got {errors:?}\n{src}"
    );
    assert_eq!(
        errors.iter().filter(|(code, _)| code == "S005").count(),
        1,
        "{case}: exactly one S005, got {errors:?}\n{src}"
    );
    assert_eq!(
        graph_error_codes(src),
        vec!["S005".to_owned()],
        "{case}: compile_graph must abort on S005\n{}\n{src}",
        format_error(&JsError::Thrown(Value::Null))
    );
}

fn assert_clean(case: &str, src: &str) {
    let errors = validation_errors(src);
    assert!(
        errors.is_empty(),
        "{case}: expected no errors, got {errors:?}\n{src}"
    );
    assert!(
        graph_error_codes(src).is_empty(),
        "{case}: compile_graph must succeed\n{src}"
    );
}

const HEADER: &str = "search synth, mixer\nseed 7\n";

#[test]
fn gap_838_self_cycle_reports_s005() {
    let src = format!(
        "{HEADER}let c = blendMode(blendTex: noise().c())\nnoise().c().write(o0)\nrender(o0)\n"
    );
    assert_s005_cycle("self", &src);
    assert_eq!(
        validation_errors(&src)[0].1,
        "blendMode",
        "self: the S005 names the let-held call\n{src}"
    );
}

#[test]
fn gap_838_mutual_cycle_reports_s005() {
    let src = format!(
        "{HEADER}let a = blendMode(blendTex: noise().b())\n\
         let b = blendMode(blendTex: noise().a())\n\
         noise().a().write(o0)\nrender(o0)\n"
    );
    assert_s005_cycle("mutual", &src);
}

#[test]
fn gap_838_redeclared_bare_alias_cycle_reports_s005() {
    let src = format!(
        "{HEADER}let a = noise().noise()\nlet c = a()\n\
         let a = blendMode(blendTex: c)\nnoise().a().write(o0)\nrender(o0)\n"
    );
    assert_s005_cycle("bare_alias", &src);
}

#[test]
fn gap_838_indirect_cycle_through_another_let_reports_s005() {
    // `c` is only reached through `d`, so the cycle closes across two lets.
    let src = format!(
        "{HEADER}let d = noise().c()\nlet c = blendMode(blendTex: d)\n\
         noise().c().write(o0)\nrender(o0)\n"
    );
    assert_s005_cycle("indirect", &src);
}

#[test]
fn gap_838_self_cycle_read_twice_stays_bounded() {
    // The mark is released per expansion, so the second read reports again
    // instead of hanging; what matters is that compiling terminates.
    let src = format!(
        "{HEADER}let c = blendMode(blendTex: noise().c())\n\
         noise().c().write(o0)\nnoise().c().write(o1)\nrender(o0)\n"
    );
    assert_eq!(
        validation_errors(&src)
            .first()
            .map(|(code, _)| code.as_str()),
        Some("S005"),
        "twice: expected S005 first\n{src}"
    );
    assert!(
        graph_error_codes(&src).iter().all(|code| code == "S005"),
        "twice: every abort code must be S005\n{src}"
    );
}

#[test]
fn gap_838_unused_self_reference_let_is_clean() {
    // Never read: the cycle is never expanded, so nothing is reported.
    let src = format!(
        "{HEADER}let c = blendMode(blendTex: noise().c())\nnoise().write(o0)\nrender(o0)\n"
    );
    assert_clean("unused", &src);
}

#[test]
fn gap_838_earlier_binding_of_the_same_name_is_clean() {
    // The `c` inside the chain resolves to the earlier `let c = noise()`, so
    // the let is not self-referential and compiles.
    let src = format!(
        "{HEADER}let c = noise()\nlet c = blendMode(blendTex: noise().c())\n\
         noise().c().write(o0)\nrender(o0)\n"
    );
    assert_clean("earlier", &src);
}

#[test]
fn gap_838_reusing_a_let_held_chain_sequentially_is_clean() {
    // The guard is scoped to one expansion, so reading the same let twice, in
    // sequence, is not a cycle.
    let src = format!(
        "{HEADER}let c = blendMode(blendTex: noise())\n\
         noise().c().write(o0)\nnoise().c().write(o1)\nrender(o0)\n"
    );
    assert_clean("sequential", &src);
}
