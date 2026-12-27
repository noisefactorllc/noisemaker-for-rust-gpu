//! Omitted `perlin` controls resolve from the effect definition: bare
//! `perlin()` must emit the registered `scale`/`octaves` defaults, while an
//! explicit argument pair must emit its literals whatever the defaults are.

use noisemaker_dsl::Registry;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

const BARE: &str = "search synth\nperlin().write(o0)\nrender(o0)\n";
const PAIR_A: &str = "search synth\nperlin(scale: 25, octaves: 1).write(o0)\nrender(o0)\n";
const PAIR_B: &str = "search synth\nperlin(scale: 75, octaves: 2).write(o0)\nrender(o0)\n";
const SCALE_75: &str = "search synth\nperlin(scale: 75).write(o0)\nrender(o0)\n";
const SCALE_25: &str = "search synth\nperlin(scale: 25).write(o0)\nrender(o0)\n";
const OCTAVES_2_5: &str = "search synth\nperlin(octaves: 2.5).write(o0)\nrender(o0)\n";
const OCTAVES_1: &str = "search synth\nperlin(octaves: 1).write(o0)\nrender(o0)\n";

/// The `scale` / `octaves` uniforms the single `perlin` pass carries.
fn perlin_uniforms(source: &str) -> (f64, f64) {
    let registry = Registry::with_catalog();
    let graph = compile_graph(source, &registry, &CompileOptions::default())
        .expect("the perlin graph compiles");
    let passes = graph
        .get("passes")
        .as_array()
        .expect("the compiled graph has passes");
    let perlin = passes
        .iter()
        .find(|pass| pass.get("effectFunc").as_str() == Some("perlin"))
        .expect("a perlin pass");
    let uniforms = perlin.get("uniforms");
    let scale = uniforms
        .get("scale")
        .as_f64()
        .expect("the perlin pass emits a numeric scale");
    let octaves = uniforms
        .get("octaves")
        .as_f64()
        .expect("the perlin pass emits numeric octaves");
    (scale, octaves)
}

/// The `scale` / `octaves` defaults the shipped `synth/perlin` definition registers.
fn definition_defaults() -> (f64, f64) {
    let registry = Registry::with_catalog();
    let entry = registry
        .get_effect("synth/perlin")
        .expect("the shipped catalog registers synth/perlin");
    let globals = entry.def.get("globals");
    let default = |name: &str| {
        globals
            .get(name)
            .get("default")
            .as_f64()
            .unwrap_or_else(|| panic!("synth/perlin registers a numeric {name} default"))
    };
    (default("scale"), default("octaves"))
}

#[test]
fn perlin_controls_emit_defaults_when_omitted_and_literals_when_given() {
    let (default_scale, default_octaves) = definition_defaults();

    // Bare `perlin()`: the omitted controls come from the definition.
    assert_eq!(
        perlin_uniforms(BARE),
        (default_scale, default_octaves),
        "bare perlin() must emit the registered definition defaults"
    );

    // Explicit pairs: the literals reach the shader regardless of the defaults,
    // so neither pair is assumed to be the active definition default.
    assert_eq!(
        perlin_uniforms(PAIR_A),
        (25.0, 1.0),
        "perlin(scale: 25, octaves: 1) must emit its literals"
    );
    assert_eq!(
        perlin_uniforms(PAIR_B),
        (75.0, 2.0),
        "perlin(scale: 75, octaves: 2) must emit its literals"
    );
}

#[test]
fn perlin_single_control_leaves_the_other_at_the_definition_default() {
    let (default_scale, default_octaves) = definition_defaults();
    let bare = perlin_uniforms(BARE);
    assert_eq!(
        bare,
        (default_scale, default_octaves),
        "the omitted baseline is the registered definition default"
    );

    // Record the values the compiler actually emitted for each spelling.
    for (label, source) in [
        ("bare", BARE),
        ("scale 25", SCALE_25),
        ("scale 75", SCALE_75),
        ("octaves 1", OCTAVES_1),
        ("octaves 2.5", OCTAVES_2_5),
        ("pair 25/1", PAIR_A),
        ("pair 75/2", PAIR_B),
    ] {
        println!("perlin {label:12} -> {:?}", perlin_uniforms(source));
    }

    // One control at a time. The unmentioned partner must stay at its
    // definition default, so each case moves exactly one axis off `bare`.
    assert_eq!(
        perlin_uniforms(SCALE_75),
        (75.0, default_octaves),
        "perlin(scale: 75) must leave octaves at the definition default"
    );
    assert_eq!(
        perlin_uniforms(SCALE_25),
        (25.0, default_octaves),
        "perlin(scale: 25) must leave octaves at the definition default"
    );
    assert_eq!(
        perlin_uniforms(OCTAVES_1),
        (default_scale, 1.0),
        "perlin(octaves: 1) must leave scale at the definition default"
    );
    // `octaves` is `type: "int"`: 2.5 rounds (ties toward +Infinity) to 3
    // before it reaches the uniform.
    assert_eq!(
        perlin_uniforms(OCTAVES_2_5),
        (default_scale, 3.0),
        "perlin(octaves: 2.5) must emit the rounded integer 3"
    );
}
