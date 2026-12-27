//! `let c = a()` saves a CALL OF `a`, not a generator: the saved value is the
//! call itself, and `let d = c` re-declares that same call. The call resolves
//! the name `a` against its binding at the call, so after `let a = noise` the
//! saved copy draws a fresh `synth.noise` pass and keeps neither the seed nor
//! the generator of the original `noise().noise()` chain. The saved name is
//! still not callable: `c()` stays S001 "Unknown effect".

use noisemaker_dsl::Registry;
use noisemaker_dsl::Value;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph, format_error};

const HEAD: &str = "search synth\nseed 7\n";

fn registry() -> Registry {
    Registry::with_catalog()
}

/// `(effectKey, seed)` for every pass that carries a numeric `seed` uniform, in
/// pass order. `synth.noise` advertises its own `octaves`, so a numeric seed on
/// that key proves a real effect pass and not a synthesized one.
fn seeded_passes(src: &str) -> Vec<(String, u32)> {
    let reg = registry();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{}", format_error(&err)));
    let passes = graph.get("passes").as_array().cloned().unwrap_or_default();
    passes
        .iter()
        .filter_map(|pass| {
            let key = pass.get("effectKey").as_str().unwrap_or("");
            let uniforms = pass.get("uniforms");
            match uniforms.get("seed") {
                Value::Number(seed) => Some((key.to_owned(), *seed as u32)),
                _ => None,
            }
        })
        .collect()
}

/// `a` is a chained generator, `c` saves a call of `a`, then `a` is rebound to
/// `rebind`, `d` re-declares the saved call, and `d()` writes it.
fn chain(rebind: &str) -> String {
    format!(
        "{HEAD}let a = noise().noise()\n\
         let c = a()\n\
         let a = {rebind}\n\
         let d = c\n\
         d().write(o0)\n\
         render(o0)\n"
    )
}

/// The saved call resolves against the rebound bare generator, so the graph
/// holds one `synth.noise` pass at the seed drawn at the call site (32) — the
/// seed of the original `noise().noise()` chain is not carried over.
#[test]
fn saved_call_resolves_against_the_rebound_bare_generator() {
    let src = chain("noise");
    assert_eq!(
        seeded_passes(&src),
        vec![("synth.noise".to_owned(), 32)],
        "the saved call must draw a fresh synth.noise seed (32) after the rebind, \
         not reuse the original chain's seed:\n{src}"
    );
}

/// Rebinding to another effect name changes what the saved call produces: it
/// becomes `synth.perlin` at seed 43. A constant seed across rebinds would mean
/// the original generator survived; the value moving is what proves it did not.
#[test]
fn saved_call_resolves_against_a_rebound_effect_name() {
    let src = chain("perlin");
    assert_eq!(
        seeded_passes(&src),
        vec![("synth.perlin".to_owned(), 43)],
        "the saved call must follow the rebound name to synth.perlin at seed 43:\n{src}"
    );
}

/// A rebound generator *call* likewise decides the saved call's effect and
/// seed: `noise()` gives `synth.noise` 60, `perlin()` gives `synth.perlin` 87.
#[test]
fn saved_call_resolves_against_a_rebound_generator_call() {
    let noise_call = chain("noise()");
    assert_eq!(
        seeded_passes(&noise_call),
        vec![("synth.noise".to_owned(), 60)],
        "a rebound noise() call must produce synth.noise at seed 60:\n{noise_call}"
    );

    let perlin_call = chain("perlin()");
    assert_eq!(
        seeded_passes(&perlin_call),
        vec![("synth.perlin".to_owned(), 87)],
        "a rebound perlin() call must produce synth.perlin at seed 87:\n{perlin_call}"
    );
}

/// NEGATIVE CONTROL: `c` names a saved call, not an effect, so `c()` is S001 at
/// the call site and the graph refuses to compile.
#[test]
fn calling_the_saved_call_name_is_unknown_effect() {
    let src = format!(
        "{HEAD}let a = noise().noise()\n\
         let c = a()\n\
         let a = noise\n\
         c().write(o0)\n\
         render(o0)\n"
    );
    let reg = registry();
    let compiled = noisemaker_dsl::compile(&src, &reg)
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    let diagnostics = compiled
        .get("diagnostics")
        .as_array()
        .cloned()
        .unwrap_or_default();
    let unknown: Vec<&Value> = diagnostics
        .iter()
        .filter(|d| d.get("code").as_str() == Some("S001"))
        .collect();
    assert_eq!(
        unknown.len(),
        1,
        "expected exactly one S001 for calling the saved name: {diagnostics:?}"
    );
    let diag = unknown[0];
    assert_eq!(
        diag.get("identifier").as_str(),
        Some("c"),
        "S001 must name the called binding `c`: {diag:?}"
    );
    let location = diag.get("location");
    assert_eq!(location.get("line").as_f64(), Some(6.0), "{location:?}");
    assert_eq!(location.get("column").as_f64(), Some(1.0), "{location:?}");

    assert!(
        compile_graph(&src, &reg, &CompileOptions::default()).is_err(),
        "a graph must not compile with an unknown effect:\n{src}"
    );
}
