//! A first-declaration cycle through a bare effect alias is refused at the
//! declaration that closes it: `let a = noise` names `synth.noise`, so
//! `let noise = a` makes `noise` its own definition. The cycle is reported once
//! as S001 on the first declaration of `noise`, and it is reported whether or
//! not anyone calls `noise`, because a bare name is resolved when it is bound.
//! A partial, by contrast, is a value that copies freely: `let q = p` after
//! `let p = noise()` is one noise under two names.
//!
//! These go through the public `compile()`, the entry the reference and the
//! port pin are compared on, so the diagnostic is exactly what a caller sees.

use noisemaker_dsl::Registry;
use noisemaker_dsl::compile;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

/// `(code, identifier, message)` per diagnostic, in emitted order.
fn diagnostics(src: &str) -> Vec<(String, String, String)> {
    let registry = Registry::with_catalog();
    let program = compile(src, &registry).expect("a program carrying diagnostics");
    let list = program
        .get("diagnostics")
        .as_array()
        .map(|list| list.to_vec())
        .unwrap_or_default();
    list.iter()
        .map(|d| {
            (
                d.get("code").as_str().unwrap_or_default().to_owned(),
                d.get("identifier").as_str().unwrap_or_default().to_owned(),
                d.get("message").as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

/// The prologue the reference engine is pinned on: both namespaces, then a seed.
const PROLOGUE: &str = "search synth, mixer\nseed 7\n";

fn program(body: &str) -> String {
    format!("{PROLOGUE}{body}render(o0)\n")
}

/// `(effectKey, seed)` per pass, so a passing compile can be told from a refused
/// one and the seed a partial takes can be read.
fn passes(src: &str) -> Vec<(String, Option<f64>)> {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("expansion failed for:\n{src}\n{err}"));
    graph
        .get("passes")
        .as_array()
        .map(|list| list.to_vec())
        .unwrap_or_default()
        .iter()
        .map(|pass| {
            (
                pass.get("effectKey").as_str().unwrap_or("write").to_owned(),
                pass.get("uniforms").get("seed").as_f64(),
            )
        })
        .collect()
}

/// A refused program must not expand past validation.
fn refused(src: &str) -> bool {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default()).is_err()
}

fn noise_seeds(src: &str) -> Vec<f64> {
    passes(src)
        .into_iter()
        .filter(|(effect, _)| effect == "synth.noise")
        .map(|(_, seed)| seed.expect("every noise pass carries a seed"))
        .collect()
}

const CYCLE: &str = "let a = noise\nlet noise = a\nnoise().write(o0)\n";

#[test]
fn the_cycle_is_refused_on_the_first_declaration() {
    let src = program(CYCLE);
    let found = diagnostics(&src);
    assert_eq!(found.len(), 1, "{found:?}");
    let (code, identifier, message) = &found[0];
    assert_eq!(code, "S001");
    // The declaration that closes the cycle is the first one of `noise`; the
    // bare name is resolved there, so that is the node the diagnostic carries.
    assert_eq!(identifier, "noise");
    assert_eq!(message, "Automation cycle detected: noise -> a -> noise");
    // One error, and the cycle is named from the closing declaration outward.
    let registry = Registry::with_catalog();
    let program = compile(&src, &registry).expect("a program carrying diagnostics");
    let list = program
        .get("diagnostics")
        .as_array()
        .expect("a diagnostics array")
        .to_vec();
    let first = &list[0];
    assert_eq!(first.get("severity").as_str(), Some("error"));
    assert_eq!(first.get("identifier").as_str(), Some("noise"));
    // `Ident` nodes carry no `loc`, so an identifier diagnostic is
    // location-free; the identifier is what names the declaration.
    assert!(first.get("location").is_nullish(), "{first:?}");
    // Refused at validation: nothing downstream runs, so there is no graph.
    assert!(refused(&src), "a refused program must not expand");
}

#[test]
fn the_cycle_is_refused_through_either_name() {
    // Calling `a` instead of `noise` reaches the same binding, so the same
    // first-declaration diagnostic is emitted once.
    let through_a = program("let a = noise\nlet noise = a\na().write(o0)\n");
    let found = diagnostics(&through_a);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, "S001");
    assert_eq!(found[0].1, "noise");
    assert_eq!(found[0].2, "Automation cycle detected: noise -> a -> noise");
}

#[test]
fn an_unused_cycle_is_still_refused() {
    // No call at all: the bare name is resolved at its binding, so nothing
    // "unused" hides the cycle.
    let unused = program("let a = noise\nlet noise = a\n");
    let found = diagnostics(&unused);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, "S001");
    assert_eq!(found[0].1, "noise");
    assert_eq!(found[0].2, "Automation cycle detected: noise -> a -> noise");
    // An unrelated effect still does not make the cycle used.
    let unrelated = program("let a = noise\nlet noise = a\nnosuch().write(o0)\n");
    let found = diagnostics(&unrelated);
    assert_eq!(found[0].0, "S001", "{found:?}");
    assert_eq!(found[0].1, "noise", "{found:?}");
}

#[test]
fn a_self_cycle_through_a_bare_name_names_the_identifier() {
    let src = program("let a = a\nnoise().write(o0)\n");
    let found = diagnostics(&src);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, "S001");
    assert_eq!(found[0].1, "a");
    assert_eq!(found[0].2, "Automation cycle detected: a -> a");
}

#[test]
fn a_distinct_alias_of_a_partial_is_legal() {
    let src = program("let p = noise()\nlet q = p\nq().write(o0)\n");
    assert_eq!(diagnostics(&src), Vec::new());
    // One noise under two names: the alias copies the finished partial and
    // takes no seed of its own.
    let direct = program("let p = noise()\np().write(o0)\n");
    assert_eq!(noise_seeds(&src), noise_seeds(&direct), "{src}");
    assert_eq!(noise_seeds(&src).len(), 1, "{src}");

    // A longer chain of copies is still one value.
    let chained = program("let p = noise()\nlet q = p\nlet r = q\nr().write(o0)\n");
    assert_eq!(diagnostics(&chained), Vec::new());
    assert_eq!(noise_seeds(&chained), noise_seeds(&direct), "{chained}");

    // Both names reach the same finished partial.
    let both = program("let p = noise()\nlet q = p\np().write(o0)\nq().write(o1)\n");
    assert_eq!(diagnostics(&both), Vec::new());
    let seeds = noise_seeds(&both);
    assert_eq!(seeds.len(), 2, "{both}");
    assert_eq!(
        seeds[0], seeds[1],
        "the two names must draw one partial: {both}"
    );
}
