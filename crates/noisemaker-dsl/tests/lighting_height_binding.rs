//! The `lighting` step's `heightTex` argument must reach the GPU compiler as
//! the pass's `heightMap` input binding, naming the surface `read(o1)` names —
//! not the chain input. Without the argument the unset height map falls back to
//! the chain input, which must differ from the named resource.

use noisemaker_dsl::Registry;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

const NAMED: &str = "search synth, filter\n\
noise(seed: 1, scaleX: 12, scaleY: 12).write(o1)\n\
noise(seed: 2, scaleX: 30, scaleY: 30).lighting(heightTex: read(o1)).write(o0)\n\
render(o0)\n";

/// The same graph with `heightTex` left unset.
const UNLABELLED: &str = "search synth, filter\n\
noise(seed: 1, scaleX: 12, scaleY: 12).write(o1)\n\
noise(seed: 2, scaleX: 30, scaleY: 30).lighting().write(o0)\n\
render(o0)\n";

/// The `heightMap` / `inputTex` bindings the single `lighting` pass expands to.
fn lighting_bindings(source: &str) -> (String, String) {
    let registry = Registry::with_catalog();
    let graph = compile_graph(source, &registry, &CompileOptions::default())
        .expect("the lighting graph compiles");
    let passes = graph
        .get("passes")
        .as_array()
        .expect("the compiled graph has passes");
    let lighting = passes
        .iter()
        .find(|pass| pass.get("effectFunc").as_str() == Some("lighting"))
        .expect("a lighting pass");
    let inputs = lighting.get("inputs");
    let height = inputs
        .get("heightMap")
        .as_str()
        .expect("the lighting pass binds a heightMap texture")
        .to_owned();
    let input = inputs
        .get("inputTex")
        .as_str()
        .expect("the lighting pass binds its chain inputTex")
        .to_owned();
    (height, input)
}

#[test]
fn lighting_height_binding() {
    let (height, input_tex) = lighting_bindings(NAMED);
    assert_eq!(
        height, "global_o1",
        "heightMap must name the surface read(o1) names"
    );
    assert_ne!(
        input_tex, "global_o1",
        "the chain input must not stand in for the height map"
    );

    // Unset, the height map defaults to the chain input, not the named surface.
    let (default_height, default_input) = lighting_bindings(UNLABELLED);
    assert_eq!(
        default_height, default_input,
        "an unset heightTex binds the chain inputTex"
    );
    assert_ne!(
        default_height, "global_o1",
        "the unset height map must not resolve to the named height resource"
    );
}
