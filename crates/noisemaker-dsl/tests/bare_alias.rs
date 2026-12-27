//! A bare effect name is not a partial: `let a = noise` names the effect, so
//! `a()` and `noise()` form the same partial, and the seed belongs to the call
//! that declares the effect — not to the name.

use noisemaker_dsl::Registry;
use noisemaker_dsl::Value;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

fn registry() -> Registry {
    Registry::with_catalog()
}

/// The numeric `seed` uniform of every `synth.noise` pass, in pass order.
fn noise_seeds(src: &str) -> Vec<u32> {
    let reg = registry();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("{src}\n{}", noisemaker_dsl::compiler::format_error(&err)));
    let passes = graph.get("passes").as_array().cloned().unwrap_or_default();
    passes
        .into_iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .map(|pass| match pass.get("uniforms").get("seed") {
            Value::Number(n) => *n as u32,
            other => panic!("noise pass without a numeric seed: {other:?}\nfor:\n{src}"),
        })
        .collect()
}

#[test]
fn bare_alias_called_keeps_the_seed_it_names() {
    let src = "search synth\nseed 7\nlet a = noise\nlet d = a()\nd().write(o0)\nrender(o0)\n";
    assert_eq!(noise_seeds(src), vec![50], "{src}");
}

#[test]
fn bare_alias_called_directly_keeps_the_seed() {
    let src = "search synth\nseed 7\nlet a = noise\nlet d = noise()\nd().write(o0)\nrender(o0)\n";
    assert_eq!(noise_seeds(src), vec![50], "{src}");
}

#[test]
fn rebound_bare_name_declares_on_the_call() {
    let src = "search synth\nseed 7\nlet d = noise\nlet d = noise()\nd().write(o0)\nrender(o0)\n";
    assert_eq!(noise_seeds(src), vec![50], "{src}");
}

#[test]
fn bare_name_after_a_partial_draws_the_next_seed() {
    let src = "search synth\nseed 7\nlet a = noise()\nlet d = noise\nlet d = noise()\nd().write(o0)\nrender(o0)\n";
    // The unused `a` is dropped, so only the rebound `d` reaches the graph; the
    // bare name must not consume a seed slot, so the call still lands on 71.
    assert_eq!(noise_seeds(src), vec![71], "{src}");
}
