//! Declarations keep their nested labels across a copy made before rebinding.
//!
//! `let b = noise().noise()` saves a chain. `let a = b()` and `let c = a()`
//! save calls. `let b = noise` then gives `b` to the bare effect, so the later
//! copy `let d = c` still draws under `let c` — the label, not the name at the
//! call site, decides the draw — and that declaration seeds `synth.noise` 7.
//!
//! The seeds below are the reference numbers the JavaScript compiler produces;
//! the Rust port must match them pass for pass.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph, format_error};
use noisemaker_dsl::{Registry, Value};

const HEAD: &str = "search synth, mixer\nseed 7\n";

fn registry() -> Registry {
    Registry::with_catalog()
}

/// `(effectKey, seed)` for every pass carrying a numeric `seed` uniform, in pass
/// order.
fn seeded_passes(src: &str) -> Vec<(String, u32)> {
    let reg = registry();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{}", format_error(&err)));
    graph
        .get("passes")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|pass| {
            let key = pass.get("effectKey").as_str().unwrap_or("");
            match pass.get("uniforms").get("seed") {
                Value::Number(seed) => Some((key.to_owned(), *seed as u32)),
                _ => None,
            }
        })
        .collect()
}

fn check(src: &str, expected: Vec<(String, u32)>) {
    assert_eq!(
        seeded_passes(src),
        expected,
        "compiled effect must match the reference seed for:\n{src}"
    );
}

/// A saved-of-saved copy keeps the declaration's seed even after the name is
/// rebound: `c` saves `a()`, `d` re-declares `c`, then `b` rebinds `noise`.
#[test]
fn saved_of_saved_keeps_the_declaration_seed() {
    let src = format!(
        "{HEAD}let b = noise().noise()\n\
         let a = b()\n\
         let c = a()\n\
         let b = noise\n\
         let d = c\n\
         d().write(o0)\n\
         render(o0)\n"
    );
    check(&src, vec![("synth.noise".to_owned(), 7)]);
}

/// A copy made before rebinding keeps the saved call's label: `a` saves the
/// chain and `c` saves `a()`; `d` copies `c` *before* `a` becomes the bare
/// generator `noise`, so the draw still comes from `let c` (seed 32).
#[test]
fn copy_before_rebind_keeps_the_saved_draw() {
    let src = format!(
        "{HEAD}let a = noise().noise()\n\
         let c = a()\n\
         let d = c\n\
         let a = noise\n\
         let e = d\n\
         e().write(o0)\n\
         render(o0)\n"
    );
    check(&src, vec![("synth.noise".to_owned(), 32)]);
}

/// An explicit `_id:` label on the saved call changes the draw: the written
/// label `q` gives seed 93, and the rebind does not move it.
#[test]
fn written_label_survives_the_rebind() {
    let src = format!(
        "{HEAD}let a = noise().noise()\n\
         let c = a(_id: \"q\")\n\
         let a = noise\n\
         let d = c\n\
         d().write(o0)\n\
         render(o0)\n"
    );
    check(&src, vec![("synth.noise".to_owned(), 93)]);
}

/// A labelled call still consumes its occurrence: `let b = a(_id: "q")` takes
/// `a_1` (drawing as the written label `q`), so the unlabelled `let c = a()`
/// is `a_2` and seeds 66 rather than 32.
#[test]
fn labelled_call_consumes_the_occurrence() {
    let src = format!(
        "{HEAD}let a = noise().noise()\n\
         let b = a(_id: \"q\")\n\
         let c = a()\n\
         let a = noise\n\
         let d = c\n\
         d().write(o0)\n\
         render(o0)\n"
    );
    check(&src, vec![("synth.noise".to_owned(), 66)]);
}
