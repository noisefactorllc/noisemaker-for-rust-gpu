//! A local chain that shadows a builtin effect name: the builtin must remain
//! reachable through the call resolver, a copied partial re-resolves its callee,
//! and an unknown name keeps S001.
//!
//! Pinned to the reference engine 2.0.0-pre.24 (`parity/reference.json`).

use noisemaker_dsl::Registry;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

fn registry() -> Registry {
    Registry::with_catalog()
}

/// `(effectKey, seed)` for every pass with an effect key.
fn passes(src: &str) -> Vec<(String, Option<f64>)> {
    let reg = registry();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err:?}"));
    let list = graph.get("passes").as_array().cloned().unwrap_or_default();
    list.into_iter()
        .filter_map(|pass| {
            let key = pass.get("effectKey").as_str()?.to_owned();
            Some((key, pass.get("uniforms").get("seed").as_f64()))
        })
        .collect()
}

fn compile_err(src: &str) -> String {
    let reg = registry();
    match compile_graph(src, &reg, &CompileOptions::default()) {
        Ok(_) => panic!("expected a compile error for:\n{src}"),
        Err(err) => noisemaker_dsl::compiler::format_error(&err),
    }
}

#[test]
fn chain_declared_before_rebind_keeps_its_own_effect() {
    let src = "search synth, mixer\nseed 7\nlet c = solid()\nlet solid = noise()\nlet d = c\nd().write(o0)\nrender(o0)\n";
    assert_eq!(
        passes(src),
        vec![("synth.noise".to_owned(), Some(50.0))],
        "{src}"
    );
}

#[test]
fn direct_call_after_chain_declaration_resolves_the_name() {
    let src = "search synth, mixer\nseed 7\nlet solid = noise()\nlet d = solid()\nd().write(o0)\nrender(o0)\n";
    assert_eq!(
        passes(src),
        vec![("synth.noise".to_owned(), Some(50.0))],
        "{src}"
    );
}

#[test]
fn direct_call_of_a_chain_named_builtin_falls_back_to_the_builtin() {
    let src =
        "search synth, mixer\nseed 7\nlet solid = noise().noise()\nsolid().write(o0)\nrender(o0)\n";
    assert_eq!(passes(src), vec![("synth.solid".to_owned(), None)], "{src}");
}

#[test]
fn copied_call_uses_the_rebound_partial() {
    let src = "search synth, mixer\nseed 7\nlet solid = noise().noise()\nlet c = solid()\nlet solid = noise()\nlet d = c\nd().write(o0)\nrender(o0)\n";
    assert_eq!(
        passes(src),
        vec![("synth.noise".to_owned(), Some(60.0))],
        "{src}"
    );
}

#[test]
fn call_without_copy_still_falls_back_to_the_builtin() {
    let src = "search synth, mixer\nseed 7\nlet solid = noise().noise()\nlet c = solid()\nc().write(o0)\nrender(o0)\n";
    assert_eq!(passes(src), vec![("synth.solid".to_owned(), None)], "{src}");
}

#[test]
fn bare_shadowing_name_as_blend_tex_resolves_the_chain() {
    let src = "search synth, mixer\nseed 7\nlet solid = noise().noise()\nnoise().blendMode(blendTex: solid).write(o0)\nrender(o0)\n";
    let keys: Vec<String> = passes(src).into_iter().map(|(key, _)| key).collect();
    assert_eq!(
        keys,
        vec![
            "synth.noise".to_owned(),
            "synth.noise".to_owned(),
            "synth.noise".to_owned(),
            "mixer.blendMode".to_owned(),
        ],
        "{src}"
    );
    assert!(!keys.contains(&"synth.solid".to_owned()), "{src}");
}

#[test]
fn bare_shadowing_name_still_resolves_the_bound_partial() {
    let src = "search synth, mixer\nseed 7\nlet solid = noise()\nlet d = solid\nd().write(o0)\nrender(o0)\n";
    assert_eq!(
        passes(src),
        vec![("synth.noise".to_owned(), Some(42.0))],
        "{src}"
    );
}

#[test]
fn unknown_call_keeps_s001() {
    let src = "search synth, mixer\nseed 7\nlet d = a()\nd().write(o0)\nrender(o0)\n";
    let message = compile_err(src);
    assert!(
        message.contains("Unknown effect: 'a'"),
        "unexpected error: {message}"
    );
}
