//! Copied effects keep their declaration index after rebinding: `let d = a`
//! consumes one binding index but the copy itself keeps the original seed.

use noisemaker_dsl::Registry;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn noise_seeds(src: &str) -> Vec<f64> {
    let reg = registry();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    let passes = graph.get("passes").as_array().expect("passes").to_vec();
    let keys: Vec<&str> = passes
        .iter()
        .map(|p| p.get("effectKey").as_str().unwrap_or(""))
        .collect();
    let seeds: Vec<f64> = passes
        .iter()
        .filter(|p| p.get("effectKey").as_str().unwrap_or("") == "synth.noise")
        .map(|p| {
            let uniforms = p.get("uniforms");
            // `synth.noise` declares `octaves` itself, so its presence proves
            // the pass below is a real effect pass and not a synthesized key.
            assert!(
                uniforms.get("octaves").as_f64().is_some(),
                "not a real synth.noise pass: uniforms = {uniforms:?}\nfor:\n{src}"
            );
            let seed = uniforms.get("seed");
            assert!(
                seed.as_f64().is_some(),
                "noise pass has no numeric seed uniform: {uniforms:?}\nfor:\n{src}"
            );
            seed.as_f64().unwrap()
        })
        .collect();
    assert!(
        !seeds.is_empty(),
        "no synth.noise pass; effectKeys = {keys:?}\nfor:\n{src}"
    );
    seeds
}

#[test]
fn copied_let_keeps_declaration_index_and_original_seed() {
    let base = "search synth\nseed 7\nlet a = noise()\n";
    let tail = "let d = noise()\nd().write(o0)\nrender(o0)\n";

    // The plain copy consumes one binding index but itself keeps seed 96.
    let plain = noise_seeds(&format!("{base}let d = a\nd().write(o0)\nrender(o0)\n"));
    assert_eq!(plain, vec![96.0], "plain copy must keep the original seed");

    let empty = noise_seeds(&format!("{base}{tail}"));
    assert_eq!(empty, vec![71.0], "empty middle");

    let once = noise_seeds(&format!("{base}let d = a\n{tail}"));
    assert_eq!(once, vec![47.0], "let d = a once");

    let twice = noise_seeds(&format!("{base}let d = a\nlet d = a\n{tail}"));
    assert_eq!(twice, vec![79.0], "let d = a twice");

    let noise_middle = noise_seeds(&format!("{base}let d = noise()\n{tail}"));
    assert_eq!(noise_middle, vec![50.0], "let d = noise() once");
}

#[test]
fn original_let_seed_is_unchanged_by_rebinding() {
    let src = "search synth\nseed 7\nlet a = noise()\na().write(o0)\nlet d = a\nd().write(o1)\nrender(o0)\n";
    let seeds = noise_seeds(src);
    assert_eq!(seeds, vec![96.0, 96.0], "a() and its copy both keep 96");
}
