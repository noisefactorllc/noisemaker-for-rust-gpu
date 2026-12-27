use noisemaker_dsl::expander::{ExpandOptions, expand};
use noisemaker_dsl::{Registry, Value, compile};

/// Inputs of the `renderLandscape3d` pass, the one that consumes analyticalGeo.
fn render_inputs(src: &str) -> Value {
    let reg = Registry::with_catalog();
    let compiled = compile(src, &reg).expect("compile graph");
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).expect("expand graph");
    for pass in &expanded.passes {
        let inputs = match pass.as_object().and_then(|obj| obj.get("inputs")) {
            Some(inputs) => inputs.clone(),
            None => continue,
        };
        if inputs.get("analyticalGeo").is_truthy() {
            return inputs;
        }
    }
    panic!(
        "no pass consumes analyticalGeo: {}",
        Value::Array(expanded.passes.clone())
            .to_json()
            .unwrap_or_default()
    );
}

/// An inline solid starter replaces the upstream geometry, so the following
/// consumer must receive its own placeholder input rather than the stale
/// geometry buffer produced before the starter.
#[test]
fn inline_solid_drops_the_replaced_geo_lane() {
    let inputs = render_inputs(
        "search synth, synth3d, render\n\
         noise3d(volumeSize: x16).solid().renderLandscape3d().write(o0)\n\
         render(o0)\n",
    );
    assert_eq!(inputs.get("analyticalGeo").as_str(), Some("inputGeo"));
}

/// Without a replacing starter the geometry buffer still flows downstream.
#[test]
fn direct_3d_chain_keeps_the_upstream_geo() {
    let inputs = render_inputs(
        "search synth, synth3d, render\n\
         noise3d(volumeSize: x16).renderLandscape3d().write(o0)\n\
         render(o0)\n",
    );
    assert_eq!(
        inputs.get("analyticalGeo").as_str(),
        Some("node_0_geoBuffer")
    );
}
