//! A surface boundary that explicitly forwards what it is handed keeps it: an
//! inline starter declaring `outputTex3d: inputTex3d` and `outputGeo: inputGeo`
//! republishes the upstream volume and geometry buffers, so the following
//! `renderLandscape3d` binds the producer's own handles (`node_0_volumeCache`,
//! `node_0_geoBuffer`). The `volumeSize` at the surface is the one the boundary
//! resolves: the relay's authored size when it declares one, the upstream size
//! when it does not. A replacing inline control (`.solid()`) drops both lanes,
//! so the renderer binds its own placeholders and falls back to its own size.

use noisemaker_dsl::expander::{ExpandOptions, expand};
use noisemaker_dsl::{Registry, Value, compile};

/// A surface starter that relays the volume it is handed back out, with an
/// authored `volumeSize` (32) that governs the boundary it opens.
const RELAY_WITH_SIZE: &str = r#"{
    "name": "relayVol",
    "func": "relayVol",
    "namespace": "user",
    "starter": true,
    "globals": {
        "seedVol": { "type": "volume", "default": "vol0", "unset": "named" },
        "seedGeo": { "type": "geometry", "default": "geo0", "unset": "named" },
        "volumeSize": { "type": "int", "default": 32, "uniform": "volumeSize" }
    },
    "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
    "passes": [{ "name": "p", "program": "main", "inputs": { "volumeCache": "inputTex3d", "analyticalGeo": "inputGeo" }, "outputs": { "color": "outputTex" } }],
    "outputTex3d": "inputTex3d",
    "outputGeo": "inputGeo"
}"#;

/// The same relay without a `volumeSize` global: it has no size of its own and
/// inherits the upstream one.
const RELAY_WITHOUT_SIZE: &str = r#"{
    "name": "relayVol",
    "func": "relayVol",
    "namespace": "user",
    "starter": true,
    "globals": {
        "seedVol": { "type": "volume", "default": "vol0", "unset": "named" },
        "seedGeo": { "type": "geometry", "default": "geo0", "unset": "named" }
    },
    "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
    "passes": [{ "name": "p", "program": "main", "inputs": { "volumeCache": "inputTex3d", "analyticalGeo": "inputGeo" }, "outputs": { "color": "outputTex" } }],
    "outputTex3d": "inputTex3d",
    "outputGeo": "inputGeo"
}"#;

/// What the producer and the surface renderer of one graph bind.
struct Surface {
    /// `color` / `geoOut` of the `noise3d` pass: the real producer handles.
    volume: String,
    geo: String,
    /// `volumeSize` of the `noise3d` pass.
    producer_size: Option<f64>,
    /// Inputs of the `renderLandscape3d` pass.
    inputs: Value,
    /// `volumeSize` of the `renderLandscape3d` pass.
    render_size: Option<f64>,
}

fn expand_surface(src: &str, relay: Option<&str>) -> Surface {
    let mut reg = Registry::with_catalog();
    if let Some(def) = relay {
        reg.register_portable_effect(&Value::from_json(def).expect("valid relay JSON"))
            .expect("register relay");
    }
    let compiled = compile(src, &reg).expect("compile graph");
    assert_eq!(
        compiled.get("diagnostics").to_json().as_deref(),
        Some("[]"),
        "{src}"
    );
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).expect("expand graph");
    assert_eq!(expanded.render_surface.as_str(), Some("o0"), "{src}");
    let find = |func: &str| {
        expanded
            .passes
            .iter()
            .find(|pass| pass.get("effectFunc").as_str() == Some(func))
            .unwrap_or_else(|| {
                panic!(
                    "no {func} pass: {}",
                    Value::Array(expanded.passes.clone())
                        .to_json()
                        .unwrap_or_default()
                )
            })
    };
    let producer = find("noise3d");
    let render = find("renderLandscape3d");
    let handle = |key: &str| {
        producer
            .get("outputs")
            .get(key)
            .as_str()
            .unwrap_or_else(|| panic!("producer emits no {key}"))
            .to_owned()
    };
    Surface {
        volume: handle("color"),
        geo: handle("geoOut"),
        producer_size: producer.get("uniforms").get("volumeSize").as_f64(),
        inputs: render.get("inputs").clone(),
        render_size: render.get("uniforms").get("volumeSize").as_f64(),
    }
}

/// The boundary republishes the volume and geometry it received, so the
/// renderer binds the producer's handles, and the relay's authored 32 governs
/// its volume instead of the upstream 16.
#[test]
fn declared_volume_size_governs_the_forwarded_volume() {
    let src = "search synth, synth3d, render, user\n\
               noise3d(volumeSize: x16).relayVol().renderLandscape3d().write(o0)\n\
               render(o0)\n";
    let got = expand_surface(src, Some(RELAY_WITH_SIZE));
    assert_eq!(
        got.inputs.get("volumeCache").as_str(),
        Some(got.volume.as_str()),
        "{src}"
    );
    assert_eq!(
        got.inputs.get("analyticalGeo").as_str(),
        Some(got.geo.as_str()),
        "{src}"
    );
    assert_eq!(got.producer_size, Some(16.0), "{src}");
    assert_eq!(got.render_size, Some(32.0), "{src}");
}

/// A `volumeSize` forwarded explicitly at the call site is kept as given.
#[test]
fn explicit_volume_size_argument_reaches_the_surface() {
    let src = "search synth, synth3d, render, user\n\
               noise3d(volumeSize: x16).relayVol(volumeSize: 64).renderLandscape3d().write(o0)\n\
               render(o0)\n";
    let got = expand_surface(src, Some(RELAY_WITH_SIZE));
    assert_eq!(
        got.inputs.get("volumeCache").as_str(),
        Some(got.volume.as_str()),
        "{src}"
    );
    assert_eq!(
        got.inputs.get("analyticalGeo").as_str(),
        Some(got.geo.as_str()),
        "{src}"
    );
    assert_eq!(got.producer_size, Some(16.0), "{src}");
    assert_eq!(got.render_size, Some(64.0), "{src}");
}

/// A boundary with no `volumeSize` of its own still forwards both handles, and
/// the surface keeps the upstream size.
#[test]
fn boundary_without_its_own_size_inherits_upstream() {
    let src = "search synth, synth3d, render, user\n\
               noise3d(volumeSize: x16).relayVol().renderLandscape3d().write(o0)\n\
               render(o0)\n";
    let got = expand_surface(src, Some(RELAY_WITHOUT_SIZE));
    assert_eq!(
        got.inputs.get("volumeCache").as_str(),
        Some(got.volume.as_str()),
        "{src}"
    );
    assert_eq!(
        got.inputs.get("analyticalGeo").as_str(),
        Some(got.geo.as_str()),
        "{src}"
    );
    assert_eq!(got.producer_size, Some(16.0), "{src}");
    assert_eq!(got.render_size, Some(16.0), "{src}");
}

/// The control: a replacing inline surface publishes its own output, so neither
/// producer handle survives the boundary and the renderer uses its own
/// placeholders and its own size.
#[test]
fn replacing_inline_control_drops_both_lanes() {
    let src = "search synth, synth3d, render\n\
               noise3d(volumeSize: x16).solid().renderLandscape3d().write(o0)\n\
               render(o0)\n";
    let got = expand_surface(src, None);
    assert_ne!(
        got.inputs.get("volumeCache").as_str(),
        Some(got.volume.as_str()),
        "{src}"
    );
    assert_ne!(
        got.inputs.get("analyticalGeo").as_str(),
        Some(got.geo.as_str()),
        "{src}"
    );
    assert_eq!(
        got.inputs.get("volumeCache").as_str(),
        Some("inputTex3d"),
        "{src}"
    );
    assert_eq!(
        got.inputs.get("analyticalGeo").as_str(),
        Some("inputGeo"),
        "{src}"
    );
    assert_eq!(got.producer_size, Some(16.0), "{src}");
    assert_eq!(got.render_size, Some(64.0), "{src}");
}
