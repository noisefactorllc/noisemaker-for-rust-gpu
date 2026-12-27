//! A chain saved into a `let` is a DECLARATION: it starts with a generator and
//! has no terminal `write()` of its own, but it is consumed by a later chain,
//! so it must compile clean. S006 ("Starter chain missing write()") is reported
//! only for a standalone statement chain, never for the declaration.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::{Registry, compile};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn diag_codes(src: &str) -> Vec<(String, Option<u64>, Option<u64>)> {
    let reg = registry();
    let compiled =
        compile(src, &reg).unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    compiled
        .get("diagnostics")
        .as_array()
        .expect("diagnostics")
        .iter()
        .map(|d| {
            let loc = d.get("location");
            (
                d.get("code").as_str().unwrap_or("").to_owned(),
                loc.get("line").as_f64().map(|n| n as u64),
                loc.get("column").as_f64().map(|n| n as u64),
            )
        })
        .collect()
}

fn assert_clean(src: &str) {
    let diags = diag_codes(src);
    assert!(
        diags.is_empty(),
        "expected 0 diagnostics for:\n{src}\ngot: {diags:?}"
    );
}

fn s006_locations(src: &str) -> Vec<(Option<u64>, Option<u64>)> {
    diag_codes(src)
        .into_iter()
        .filter(|(code, _, _)| code == "S006")
        .map(|(_, line, column)| (line, column))
        .collect()
}

fn noise_seeds(src: &str) -> Vec<f64> {
    let reg = registry();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .map(|p| {
            let uniforms = p.get("uniforms");
            // `synth.noise` declares `octaves`, so its presence proves this is a
            // real effect pass and not a synthesized key.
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
        .collect()
}

const HEAD: &str = "search synth, filter, mixer\nseed 7\n";

/// The declaration alone is accepted, and the outer generator keeps seed 22.
#[test]
fn saved_generator_declaration_compiles() {
    let src = format!("{HEAD}let a = noise().blur()\nnoise().write(o0)\nrender(o0)\n");
    assert_clean(&src);
    assert_eq!(noise_seeds(&src), vec![22.0], "outer generator seed");
}

/// The captured effect (noise 96 + blur) feeds the blend; the outer noise is 22.
#[test]
fn saved_generator_feeds_blend_as_captured_effect() {
    let src = format!(
        "{HEAD}let a = noise().blur()\nnoise().blendMode(blendTex: a).write(o0)\nrender(o0)\n"
    );
    assert_clean(&src);
    let seeds = noise_seeds(&src);
    assert_eq!(seeds.len(), 2, "one noise per side of the blend: {seeds:?}");
    let outer = seeds[0];
    let captured = seeds[1];
    assert_eq!(outer, 22.0, "outer generator seed");
    assert_eq!(captured, 96.0, "captured generator seed");

    let reg = registry();
    let graph = compile_graph(&src, &reg, &CompileOptions::default()).expect("blend compiles");
    let passes = graph.get("passes").as_array().expect("passes");
    let keys: Vec<&str> = passes
        .iter()
        .map(|p| p.get("effectKey").as_str().unwrap_or(""))
        .collect();
    assert!(
        keys.contains(&"mixer.blendMode"),
        "blend pass missing: {keys:?}"
    );
    assert!(
        keys.contains(&"filter.blur"),
        "captured blur pass missing: {keys:?}"
    );
}

// ------------------------------------------------------------ negative controls

/// NEGATIVE CONTROL: `a()` is not a saved chain, so it must NOT be enabled.
#[test]
fn calling_a_saved_chain_stays_unknown_effect_a() {
    let src = format!("{HEAD}let a = noise().blur()\na().write(o0)\nrender(o0)\n");
    let diags = diag_codes(&src);
    assert!(
        diags
            .iter()
            .any(|(code, line, column)| code == "S001" && *line == Some(4) && *column == Some(1)),
        "expected S001 Unknown effect 'a' at 4:1, got: {diags:?}"
    );
}

/// NEGATIVE CONTROL: a bare statement chain without write() stays S006.
#[test]
fn standalone_starter_chain_without_write_stays_s006() {
    let src = format!("{HEAD}noise().blur()\nrender(o0)\n");
    let diags = diag_codes(&src);
    assert!(
        diags.iter().any(|(code, _, _)| code == "S006"),
        "expected S006 for a standalone starter chain, got: {diags:?}"
    );
}

/// S006 is reported at the statement, not at the declaration above it.
#[test]
fn declaration_is_not_the_s006_site() {
    let src = format!("{HEAD}let a = noise().blur()\nnoise()\nrender(o0)\n");
    let locations = s006_locations(&src);
    assert!(
        !locations.is_empty(),
        "expected an S006 diagnostic for the standalone statement"
    );
    assert!(
        locations.iter().all(|(line, _)| *line != Some(3)),
        "S006 must not point at the declaration on line 3: {locations:?}"
    );
}
