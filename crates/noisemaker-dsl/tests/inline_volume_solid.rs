use noisemaker_dsl::expander::{ExpandOptions, expand};
use noisemaker_dsl::{Registry, Value, compile};

fn is_volume_handle(value: &Value) -> bool {
    let handle = value.as_str().unwrap_or_default();
    handle.contains("volumeCache") || handle.contains("geoBuffer")
}

/// An inline `noise3d` written into a surface `solid` must still emit its own 3D
/// pass, and that pass must not leak into the following surface draw: `synth.solid`
/// inherits no volume/geometry input, and `o0` receives the solid output.
#[test]
fn inline_volume_absent_from_following_solid() {
    let reg = Registry::with_catalog();
    let src = "search synth, synth3d\nnoise3d(volumeSize: x16).solid(color: #00ff00).write(o0)\nrender(o0)\n";
    let compiled = compile(src, &reg).unwrap();
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();

    // The inline 3D source is really emitted as a 3D pass.
    let volume_pass = expanded
        .passes
        .iter()
        .find(|p| {
            p.get("outputs")
                .as_object()
                .map(|outputs| outputs.values().any(is_volume_handle))
                .unwrap_or(false)
        })
        .unwrap_or_else(|| {
            panic!(
                "no pass emits a volume output: {}",
                Value::Array(expanded.passes.clone())
                    .to_json()
                    .unwrap_or_default()
            )
        });

    // The following surface draw takes no inherited volume input.
    let solid = expanded
        .passes
        .iter()
        .find(|p| p.get("effectKey").as_str() == Some("synth.solid"))
        .expect("solid pass present");
    assert_ne!(
        solid.get("id").as_str(),
        volume_pass.get("id").as_str(),
        "solid pass was fused with the 3D pass"
    );
    let solid_inputs = solid.get("inputs").as_object();
    match solid_inputs {
        None => {}
        Some(inputs) => {
            for (name, value) in inputs.iter() {
                assert!(
                    !name.to_ascii_lowercase().contains("volume") && !is_volume_handle(value),
                    "solid pass inherited input {name} = {value:?}: {}",
                    solid.to_json().unwrap_or_default()
                );
            }
        }
    }

    // The o0 surface is filled from the solid pass output.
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
    assert_eq!(expanded.render_surface.as_str(), Some("o0"));
}
