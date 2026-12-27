//! An inline effect texture is counted once at its own partial declaration, not
//! once more for every clone of that declaration.
//!
//! Only the seed uniforms of the noise passes are inspected: the head `noise()`
//! of the statement, the `blendTex: noise()` held by the let, and the trailing
//! `noise()`.

use noisemaker_dsl::Registry;
use noisemaker_dsl::Value;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

fn registry() -> Registry {
    Registry::with_catalog()
}

/// The `seed` uniform of every `synth.noise` pass, in pass order.
fn noise_seeds(src: &str) -> Vec<u32> {
    let reg = registry();
    let graph = compile_graph(src, &reg, &CompileOptions::default()).unwrap();
    let mut seeds = Vec::new();
    for pass in graph.get("passes").as_array().unwrap() {
        if pass.get("effectKey").as_str() != Some("synth.noise") {
            continue;
        }
        match pass.get("uniforms").get("seed") {
            Value::Number(n) => seeds.push(*n as u32),
            other => panic!("noise pass without a numeric seed: {other:?}"),
        }
    }
    seeds
}

#[test]
fn inline_texture_is_counted_at_its_declaration_only() {
    // `let b = a` clones the declaration; the inline texture stays counted once.
    let cloned = noise_seeds(
        "search synth, mixer\nseed 7\nlet a = blendMode(blendTex: noise())\nlet b = a\nnoise().b().b().noise().write(o0)\nrender(o0)\n",
    );
    assert_eq!(
        cloned,
        vec![22, 61, 61, 61],
        "cloned declaration: {cloned:?}"
    );

    // The same let used once draws the inline texture once.
    let single = noise_seeds(
        "search synth, mixer\nseed 7\nlet a = blendMode(blendTex: noise())\nnoise().a().noise().write(o0)\nrender(o0)\n",
    );
    assert_eq!(single, vec![22, 61, 61], "single use: {single:?}");
}
