use noisemaker_dsl::expander::{ExpandOptions, expand};
use noisemaker_dsl::{Registry, Value, compile};

#[test]
fn volume_renderer_uses_the_current_chain_segment() {
    let reg = Registry::with_catalog();
    for (starter, texture, size) in [
        ("", "node_0_volumeCache", 16.0),
        (".solid()", "inputTex3d", 64.0),
    ] {
        let src = format!(
            "search synth, synth3d, render\nnoise3d(volumeSize: x16){starter}.render3d().write(o0)\nrender(o0)"
        );
        let compiled = compile(&src, &reg).unwrap();
        let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
        let render = expanded
            .passes
            .iter()
            .find(|pass| pass.get("effectFunc").as_str() == Some("render3d"))
            .expect("render3d pass");
        assert_eq!(
            render.get("inputs").get("volumeCache").as_str(),
            Some(texture),
            "{src}"
        );
        assert_eq!(
            render.get("uniforms").get("volumeSize").as_f64(),
            Some(size),
            "{src}"
        );
    }
}

/// The 3D source is replaced by the surface effect at the graph boundary: `o0`
/// is written by `synth.solid`, and that pass takes no inputs, so the volume and
/// geometry handles produced by `noise3d` are not reused by the surface chain.
#[test]
fn inline_volume_replaced() {
    let reg = Registry::with_catalog();
    let src = "search synth, synth3d\nnoise3d(volumeSize: x16).solid(color: #00ff00).write(o0)\nrender(o0)\n";
    let compiled = compile(src, &reg).unwrap();
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();

    let solid = expanded
        .passes
        .iter()
        .find(|p| p.get("effectKey").as_str() == Some("synth.solid"))
        .expect("solid pass present");
    assert_eq!(solid.get("effectFunc").as_str(), Some("solid"));
    assert_eq!(
        solid.get("inputs").as_object().map(|inputs| inputs.len()),
        Some(0),
        "solid pass kept an upstream input: {}",
        solid.to_json().unwrap_or_default()
    );

    // The pass that fills the o0 surface blits the solid pass output.
    let solid_output = solid
        .get("outputs")
        .as_object()
        .and_then(|outputs| outputs.get("color"))
        .and_then(Value::as_str)
        .expect("solid pass emits a color output")
        .to_owned();
    let surface_writer = expanded
        .passes
        .iter()
        .rev()
        .find(|p| {
            p.get("outputs")
                .as_object()
                .and_then(|outputs| outputs.get("color"))
                .and_then(Value::as_str)
                == Some("global_o0")
        })
        .expect("a pass writes global_o0");
    assert_eq!(
        surface_writer
            .get("inputs")
            .as_object()
            .and_then(|inputs| inputs.get("src"))
            .and_then(Value::as_str),
        Some(solid_output.as_str()),
        "{}",
        surface_writer.to_json().unwrap_or_default()
    );

    // No pass consumes a volume/geometry handle as input for the surface.
    for pass in &expanded.passes {
        if let Some(inputs) = pass.get("inputs").as_object() {
            for (name, value) in inputs.iter() {
                let handle = value.as_str().unwrap_or_default();
                assert!(
                    !handle.contains("volumeCache") && !handle.contains("geoBuffer"),
                    "pass {} input {name} still reads stale volume handle {handle}",
                    pass.get("id").as_str().unwrap_or_default()
                );
            }
        }
    }

    assert_eq!(expanded.render_surface.as_str(), Some("o0"));
}
