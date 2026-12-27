//! A call value passed through `let` and then called keeps the draw of the
//! `let` that actually declares the call, whether the copy is a call
//! (`let b = a()`) or a bare alias (`let b = a`).
//!
//! Regression for a TouchDesigner parity mismatch where the copied call
//! drew under a re-joined `let:c/let:b/...` scope instead of the declaring
//! let's key.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::draws::{draw_u32, rand_int_from};
use noisemaker_dsl::{Registry, Value};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn first_pass_seed(src: &str) -> Value {
    let reg = registry();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile_graph failed for {src}: {err}"));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .first()
        .expect("first pass")
        .get("uniforms")
        .get("seed")
        .clone()
}

/// `drawU32(7, key)` -> `randIntFrom(.., 1, 100)`.
fn expected(key: &str) -> Value {
    Value::Number(rand_int_from(draw_u32(7, key), 1, 100) as f64)
}

#[test]
fn copied_call_keeps_declaring_let_draw() {
    // `b` declares the call; `c` only copies it. The draw stays with `let:b`.
    let copied_call = "search synth\nseed 7\nlet a = noise()\nlet b = a()\nlet c = b\nc().write(o0)\nrender(o0)\n";
    let seed = first_pass_seed(copied_call);
    let key = "let:b/synth.noise@noise_1/seed/inherit";
    assert_eq!(
        seed,
        Value::Number(22.0),
        "drawU32(7, {key}) should give 22, got {seed:?}"
    );
    // The wrong behaviour (a re-joined `let:c/let:b/...` scope) would give 75.
    assert_ne!(
        seed,
        Value::Number(75.0),
        "copied call must not re-join the using let's scope"
    );

    // A second use through the same copied call draws identically.
    let reused = "search synth\nseed 7\nlet a = noise()\nlet b = a()\nlet c = b\nc().write(o0)\nc().write(o1)\nrender(o0)\n";
    let reg = registry();
    let graph = compile_graph(reused, &reg, &CompileOptions::default()).unwrap();
    let seeds: Vec<Value> = graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .map(|pass| pass.get("uniforms").get("seed"))
        .filter(|seed| !seed.is_undefined())
        .cloned()
        .collect();
    assert_eq!(seeds.len(), 2, "expected two effect passes, got {seeds:?}");
    assert_eq!(seeds, vec![Value::Number(22.0); 2]);

    // Copying a bare alias and *calling* it declares a new call, so the draw
    // belongs to `let:c`.
    let called_alias = "search synth\nseed 7\nlet a = noise()\nlet b = a\nlet c = b()\nc().write(o0)\nrender(o0)\n";
    let seed = first_pass_seed(called_alias);
    let key = "let:c/synth.noise@noise_1/seed/inherit";
    assert_eq!(
        seed,
        Value::Number(83.0),
        "drawU32(7, {key}) should give 83, got {seed:?}"
    );
    assert_eq!(
        seed,
        expected(key),
        "called alias must draw under {key}, got {seed:?}"
    );
}
