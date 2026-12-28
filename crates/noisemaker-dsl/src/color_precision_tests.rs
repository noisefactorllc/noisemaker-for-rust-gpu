//! Focused offline checks that `vec3`/`vec4` color arguments keep full numeric
//! precision through compilation: no 8-bit hex quantization (0.1 must stay 0.1,
//! never 26/255 = 0.10196078431372549) and no clamping of HDR components > 1.0.

use crate::Registry;
use crate::compiler::{CompileOptions, compile_graph};
use crate::value::Value;

/// Uniforms of pass `index` of the compiled graph of `src`.
fn step_uniforms(src: &str, index: usize) -> Value {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default()).expect("graph compiles");
    graph.get("passes").as_array().expect("passes")[index]
        .get("uniforms")
        .clone()
}

/// The numeric components of an array-valued uniform (never a hex string).
fn components(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("expected an array uniform, got {value:?}"))
        .iter()
        .map(|component| {
            component
                .as_f64()
                .unwrap_or_else(|| panic!("expected a numeric component, got {component:?}"))
        })
        .collect()
}

/// `Math.round(n * 255) / 255`: the 8-bit round trip a hex color literal takes.
fn quantize_8bit(n: f64) -> f64 {
    (n * 255.0).round() / 255.0
}

/// Asserts `actual` equals `expected` bit-for-bit and that each component is not
/// the 8-bit-quantized spelling of itself (so the check cannot pass vacuously).
fn assert_precise(actual: &[f64], expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: arity");
    for (i, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(actual, expected, "{what}[{i}]");
        assert!(
            (actual - quantize_8bit(*expected)).abs() > 1e-9,
            "{what}[{i}] looks 8-bit quantized: {actual} (control: 0.1 -> {})",
            quantize_8bit(0.1)
        );
    }
}

#[test]
fn color_vector_precision_vec3_color_components_are_exact() {
    let src = "search synth, filter\nnoise(seed: 1, scaleX: 50, scaleY: 50).colorReplace(targetColor: vec3(0.1, 0.25, 0.75)).write(o0)\nrender(o0)\n";
    let uniforms = step_uniforms(src, 1);
    assert_precise(
        &components(uniforms.get("targetColor")),
        &[0.1, 0.25, 0.75],
        "targetColor",
    );
}

#[test]
fn color_vector_precision_vec4_color_components_are_exact() {
    // A vec4 argument reaches a color parameter verbatim: all four components
    // stay numeric, none is rounded through the 8-bit hex form.
    let src = "search synth, filter\nnoise(seed: 1, scaleX: 50, scaleY: 50).colorReplace(targetColor: vec4(0.1, 0.25, 0.75, 0.5)).write(o0)\nrender(o0)\n";
    let uniforms = step_uniforms(src, 1);
    assert_precise(
        &components(uniforms.get("targetColor")),
        &[0.1, 0.25, 0.75, 0.5],
        "targetColor",
    );
}

#[test]
fn color_vector_precision_vec4_parameter_keeps_all_four_components() {
    let src = "search synth\nremap(zoneCount: 1, zone0_bounds: vec4(0.1, 0.25, 0.75, 0.5)).write(o0)\nrender(o0)\n";
    let uniforms = step_uniforms(src, 0);
    assert_precise(
        &components(uniforms.get("zone0_bounds")),
        &[0.1, 0.25, 0.75, 0.5],
        "zone0_bounds",
    );
}

#[test]
fn color_vector_precision_hdr_components_are_not_clamped() {
    let src = "search synth, filter\nnoise(seed: 1, scaleX: 50, scaleY: 50).colorReplace(replaceColor: vec3(2.5, 0.25, 12.75)).write(o0)\nrender(o0)\n";
    let uniforms = step_uniforms(src, 1);
    assert_precise(
        &components(uniforms.get("replaceColor")),
        &[2.5, 0.25, 12.75],
        "replaceColor",
    );
}
