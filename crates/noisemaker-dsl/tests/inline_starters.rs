use noisemaker_dsl::expander::{ExpandOptions, expand};
use noisemaker_dsl::{Registry, Value, compile};

fn register_portable(reg: &mut Registry, json: &str) {
    let def = Value::from_json(json).expect("valid effect JSON");
    reg.register_portable_effect(&def)
        .expect("register portable effect");
}

#[test]
fn inline_starter_binds_first_unset_surface_and_sets_color_mode_without_overriding_authored() {
    let mut reg = Registry::with_catalog();
    register_portable(
        &mut reg,
        r#"{
            "name": "genA",
            "func": "genA",
            "namespace": "user",
            "starter": true,
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [{ "name": "p", "program": "main", "inputs": {}, "outputs": { "fragColor": "outputTex" } }]
        }"#,
    );
    register_portable(
        &mut reg,
        r#"{
            "name": "starterDual",
            "func": "starterDual",
            "namespace": "user",
            "starter": true,
            "globals": {
                "firstTex": { "type": "surface", "default": "none", "colorModeUniform": "firstActive" },
                "secondTex": { "type": "surface", "default": "none", "colorModeUniform": "secondActive" }
            },
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [{
                "name": "p",
                "program": "main",
                "inputs": { "a": "firstTex", "b": "secondTex" },
                "outputs": { "fragColor": "outputTex" }
            }]
        }"#,
    );

    // Unset firstTex receives upstream output and activates firstActive = 1.
    let compiled = compile(
        "search user\ngenA().starterDual().write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    assert!(compiled.get("diagnostics").as_array().unwrap().is_empty());
    let step = &compiled.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[1];
    assert_eq!(step.get("inlineStarter").as_bool(), Some(true));
    assert_eq!(step.get("from").as_f64(), Some(0.0));

    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
    assert_eq!(
        expanded.passes[1].get("inputs").get("a").as_str(),
        Some("node_0_out")
    );
    assert_eq!(
        expanded.passes[1].get("inputs").get("b").as_str(),
        Some("none")
    );
    assert_eq!(
        expanded.passes[1]
            .get("uniforms")
            .get("firstActive")
            .as_f64(),
        Some(1.0)
    );
    assert_eq!(
        expanded.passes[1]
            .get("uniforms")
            .get("secondActive")
            .as_f64(),
        Some(0.0)
    );

    // Authored firstTex is preserved; upstream binds to the next unset surface (secondTex).
    let compiled2 = compile(
        "search user\ngenA().write(o1)\ngenA().starterDual(firstTex: o1).write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    assert!(compiled2.get("diagnostics").as_array().unwrap().is_empty());
    let expanded2 = expand(&compiled2, &reg, &ExpandOptions::default()).unwrap();
    let dual_pass = expanded2
        .passes
        .iter()
        .find(|p| p.get("effectFunc").as_str() == Some("starterDual"))
        .unwrap();
    assert_eq!(dual_pass.get("inputs").get("a").as_str(), Some("global_o1"));
    assert_eq!(
        dual_pass.get("inputs").get("b").as_str(),
        Some("node_2_out")
    );
    assert_eq!(
        dual_pass.get("uniforms").get("firstActive").as_f64(),
        Some(1.0)
    );
    assert_eq!(
        dual_pass.get("uniforms").get("secondActive").as_f64(),
        Some(1.0)
    );
}

#[test]
fn inline_starter_without_matching_input_replaces_chain_and_shaders_1_emits_s005() {
    let mut reg = Registry::with_catalog();
    register_portable(
        &mut reg,
        r#"{
            "name": "plainGen",
            "func": "plainGen",
            "namespace": "user",
            "starter": true,
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [{ "name": "p", "program": "main", "inputs": {}, "outputs": { "fragColor": "outputTex" } }]
        }"#,
    );

    // 2.x: allowed inline, replaces chain output with no S005.
    let compiled_2x = compile(
        "search user\nplainGen().plainGen().write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    assert!(
        compiled_2x
            .get("diagnostics")
            .as_array()
            .unwrap()
            .is_empty()
    );

    // shaders 1: still emits S005 and resets from to null.
    let compiled_1x = compile(
        "search user\nshaders 1\nplainGen().plainGen().write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let diags = compiled_1x.get("diagnostics").as_array().unwrap();
    assert!(diags.iter().any(|d| d.get("code").as_str() == Some("S005")));
    let step = &compiled_1x.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[1];
    assert!(step.get("from").is_null());
    assert!(step.get("inlineStarter").is_undefined());
}

#[test]
fn inline_3d_starter_isolates_its_own_volume_size() {
    let mut reg = Registry::with_catalog();
    register_portable(
        &mut reg,
        r#"{
            "name": "volGen",
            "func": "volGen",
            "namespace": "user",
            "starter": true,
            "textures": {
                "volAtlas": {
                    "width": { "param": "volumeSize", "default": 32 },
                    "height": { "param": "volumeSize", "default": 32 },
                    "format": "rgba16f"
                }
            },
            "outputTex3d": "volAtlas",
            "globals": {
                "volumeSize": { "type": "int", "default": 32, "uniform": "volumeSize" }
            },
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [{ "name": "p", "program": "main", "inputs": {}, "outputs": { "fragColor": "volAtlas" } }]
        }"#,
    );

    let compiled = compile(
        "search user\nvolGen(volumeSize: 32).volGen(volumeSize: 64).write3d(vol0, none).write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
    assert_eq!(
        expanded.passes[0]
            .get("uniforms")
            .get("volumeSize")
            .as_f64(),
        Some(32.0)
    );
    assert_eq!(
        expanded.passes[1]
            .get("uniforms")
            .get("volumeSize")
            .as_f64(),
        Some(64.0)
    );
    assert!(expanded.passes[1].get("inheritsVolumeSize").is_undefined());
    assert_eq!(
        expanded
            .texture_specs
            .get("node_0_volAtlas")
            .unwrap()
            .get("width")
            .get("param")
            .as_str(),
        Some("volumeSize_chain_0")
    );
    assert_eq!(
        expanded
            .texture_specs
            .get("node_1_volAtlas")
            .unwrap()
            .get("width")
            .get("param")
            .as_str(),
        Some("volumeSize_chain_0_node_1")
    );
}
