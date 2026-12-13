use noisemaker_dsl::expander::{ExpandOptions, element_state_key, expand};
use noisemaker_dsl::{Registry, Value, compile};

fn register_portable(reg: &mut Registry, json: &str) {
    let def = Value::from_json(json).expect("valid effect JSON");
    reg.register_portable_effect(&def)
        .expect("register portable effect");
}

#[test]
fn private_globals_never_share_by_name_match_on_2x_but_do_under_shaders_1() {
    let mut reg = Registry::with_catalog();
    register_portable(
        &mut reg,
        r#"{
            "name": "ca2d",
            "func": "ca2d",
            "namespace": "user",
            "starter": true,
            "textures": { "global_ca_state": { "width": 64, "height": 64, "format": "rgba16f" } },
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "step", "program": "main", "inputs": { "state": "global_ca_state" }, "outputs": { "fragColor": "global_ca_state" } },
                { "name": "render", "program": "main", "inputs": { "state": "global_ca_state" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );
    register_portable(
        &mut reg,
        r#"{
            "name": "ca3d",
            "func": "ca3d",
            "namespace": "user",
            "starter": false,
            "textures": { "global_ca_state": { "width": 64, "height": 64, "format": "rgba16f" } },
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "step", "program": "main", "inputs": { "inputTex": "inputTex", "state": "global_ca_state" }, "outputs": { "fragColor": "global_ca_state" } },
                { "name": "render", "program": "main", "inputs": { "state": "global_ca_state" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );

    // On 2.x (no shaders pragma), two distinct effects using the same private
    // `global_ca_state` name without `cooperatingGroups` must be isolated.
    let compiled_2x = compile("search user\nca2d().ca3d().write(o0)\nrender(o0)\n", &reg).unwrap();
    let expanded_2x = expand(&compiled_2x, &reg, &ExpandOptions::default()).unwrap();
    let p0_out = expanded_2x.passes[0]
        .get("outputs")
        .get("fragColor")
        .as_str()
        .unwrap();
    let p2_out = expanded_2x.passes[2]
        .get("outputs")
        .get("fragColor")
        .as_str()
        .unwrap();
    assert_eq!(p0_out, "global_ca_state_chain_0");
    assert_eq!(p2_out, "global_ca_state_chain_0_node_1");
    assert_ne!(p0_out, p2_out);

    // Under `shaders 1`, legacy 1.x name-match sharing is preserved.
    let compiled_1x = compile(
        "search user\nshaders 1\nca2d().ca3d().write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let expanded_1x = expand(&compiled_1x, &reg, &ExpandOptions::default()).unwrap();
    let p0_out_1x = expanded_1x.passes[0]
        .get("outputs")
        .get("fragColor")
        .as_str()
        .unwrap();
    let p2_out_1x = expanded_1x.passes[2]
        .get("outputs")
        .get("fragColor")
        .as_str()
        .unwrap();
    assert_eq!(p0_out_1x, "global_ca_state_chain_0");
    assert_eq!(p2_out_1x, "global_ca_state_chain_0");
}

#[test]
fn cooperating_groups_share_state_and_key_by_owner_id() {
    let mut reg = Registry::with_catalog();
    register_portable(
        &mut reg,
        r#"{
            "name": "fieldOwner",
            "func": "fieldOwner",
            "namespace": "user",
            "starter": true,
            "cooperatingGroups": [
                { "group": "flowField", "role": "owner", "resources": { "global_flow": "rw" } }
            ],
            "textures": { "global_flow": { "width": 64, "height": 64, "format": "rgba16f" } },
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "write", "program": "main", "inputs": {}, "outputs": { "fragColor": "global_flow" } },
                { "name": "out", "program": "main", "inputs": { "f": "global_flow" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );
    register_portable(
        &mut reg,
        r#"{
            "name": "fieldReader",
            "func": "fieldReader",
            "namespace": "user",
            "starter": false,
            "cooperatingGroups": [
                { "group": "flowField", "role": "consumer", "resources": { "global_flow": "read" } }
            ],
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "read", "program": "main", "inputs": { "inputTex": "inputTex", "f": "global_flow" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );

    let compiled = compile(
        "search user\nfieldOwner(_id: \"sim\").fieldReader().write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
    let expected_key = element_state_key("sim", "user.fieldOwner");
    assert_eq!(expected_key, "id_sim@user.fieldOwner");

    let expected_tex = format!("global_flow_{expected_key}");
    assert_eq!(
        expanded.passes[0].get("outputs").get("fragColor").as_str(),
        Some(expected_tex.as_str())
    );
    assert_eq!(
        expanded.passes[2].get("inputs").get("f").as_str(),
        Some(expected_tex.as_str())
    );
    assert_eq!(
        expanded.passes[0].get("stateId").as_str(),
        Some(expected_key.as_str())
    );
    assert_eq!(expanded.cooperating_bindings.len(), 1);
    assert_eq!(
        expanded.cooperating_bindings[0].get("ownerKey").as_str(),
        Some(expected_key.as_str())
    );
    assert_eq!(
        expanded
            .element_keys
            .get("sim")
            .and_then(|v| v.get("key").as_str()),
        Some(expected_key.as_str())
    );
}

#[test]
fn element_id_keys_private_state_and_replaces_when_op_changes() {
    let mut reg = Registry::with_catalog();
    for name in ["simA", "simB"] {
        register_portable(
            &mut reg,
            &format!(
                r#"{{
                    "name": "{name}",
                    "func": "{name}",
                    "namespace": "user",
                    "starter": true,
                    "textures": {{
                        "global_buf": {{ "width": {{ "param": "grid", "default": 64 }}, "height": 64, "format": "rgba16f" }},
                        "scratch": {{ "width": 64, "height": 64, "format": "rgba16f" }}
                    }},
                    "globals": {{ "grid": {{ "type": "int", "default": 64, "uniform": "grid" }} }},
                    "shaders": {{ "main": {{ "wgsl": "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>(1.0); }}" }} }},
                    "passes": [
                        {{ "name": "p0", "program": "main", "inputs": {{ "b": "global_buf" }}, "outputs": {{ "fragColor": "scratch" }} }},
                        {{ "name": "p1", "program": "main", "inputs": {{ "s": "scratch" }}, "outputs": {{ "fragColor": "outputTex" }} }}
                    ]
                }}"#
            ),
        );
    }

    let c1 = compile(
        "search user\nsimA(_id: \"pond\").write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let e1 = expand(&c1, &reg, &ExpandOptions::default()).unwrap();
    let c2 = compile(
        "search user\nsimB(_id: \"pond\").write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let e2 = expand(&c2, &reg, &ExpandOptions::default()).unwrap();

    assert!(
        e1.texture_specs
            .contains_key("global_buf_id_pond@user.simA")
    );
    assert!(e1.texture_specs.contains_key("id_pond@user.simA_scratch"));
    assert_eq!(
        e1.texture_specs
            .get("global_buf_id_pond@user.simA")
            .unwrap()
            .get("width")
            .get("param")
            .as_str(),
        Some("grid_id_pond@user.simA")
    );
    assert!(
        e2.texture_specs
            .contains_key("global_buf_id_pond@user.simB")
    );
    assert!(
        !e2.texture_specs
            .contains_key("global_buf_id_pond@user.simA")
    );
}

#[test]
fn particle_pipelines_isolate_across_two_emitters() {
    let mut reg = Registry::with_catalog();
    register_portable(
        &mut reg,
        r#"{
            "name": "emitP",
            "func": "emitP",
            "namespace": "user",
            "starter": true,
            "cooperatingGroups": [
                { "group": "particles", "role": "owner", "resources": { "global_xyz": "rw" } }
            ],
            "textures": {
                "global_xyz": { "width": { "param": "stateSize", "default": 64 }, "height": { "param": "stateSize", "default": 64 }, "format": "rgba32f" }
            },
            "globals": { "stateSize": { "type": "int", "default": 64, "uniform": "stateSize" } },
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "emit", "program": "main", "inputs": {}, "outputs": { "fragColor": "global_xyz" } },
                { "name": "draw", "program": "main", "inputs": { "xyz": "global_xyz" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );
    register_portable(
        &mut reg,
        r#"{
            "name": "moveP",
            "func": "moveP",
            "namespace": "user",
            "starter": false,
            "cooperatingGroups": [
                { "group": "particles", "role": "modifier", "resources": { "global_xyz": "rw" } }
            ],
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "step", "program": "main", "inputs": { "xyz": "global_xyz" }, "outputs": { "fragColor": "global_xyz" } },
                { "name": "pass", "program": "main", "inputs": { "inputTex": "inputTex", "xyz": "global_xyz" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );

    let compiled = compile(
        "search user\nemitP(_id: \"e1\").moveP().write(o0)\nemitP(_id: \"e2\").moveP().write(o1)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
    // Plan 0: e1 + moveP -> global_xyz_id_e1@user.emitP
    assert_eq!(
        expanded.passes[2].get("inputs").get("xyz").as_str(),
        Some("global_xyz_id_e1@user.emitP")
    );
    // Plan 1: e2 + moveP -> global_xyz_id_e2@user.emitP
    assert_eq!(
        expanded.passes[6].get("inputs").get("xyz").as_str(),
        Some("global_xyz_id_e2@user.emitP")
    );
}

#[test]
fn duplicate_id_emits_s010_and_keeps_position_key_on_duplicate() {
    let mut reg = Registry::with_catalog();
    register_portable(
        &mut reg,
        r#"{
            "name": "ca2d",
            "func": "ca2d",
            "namespace": "user",
            "starter": true,
            "textures": { "global_ca_state": { "width": 64, "height": 64, "format": "rgba16f" } },
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "step", "program": "main", "inputs": { "s": "global_ca_state" }, "outputs": { "fragColor": "global_ca_state" } },
                { "name": "out", "program": "main", "inputs": { "s": "global_ca_state" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );
    register_portable(
        &mut reg,
        r#"{
            "name": "ca3d",
            "func": "ca3d",
            "namespace": "user",
            "starter": false,
            "textures": { "global_ca_state": { "width": 64, "height": 64, "format": "rgba16f" } },
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "step", "program": "main", "inputs": { "inputTex": "inputTex", "s": "global_ca_state" }, "outputs": { "fragColor": "global_ca_state" } },
                { "name": "out", "program": "main", "inputs": { "s": "global_ca_state" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );

    let compiled = compile(
        "search user\nca2d(_id: \"dup\").ca3d(_id: \"dup\").write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let diags = compiled.get("diagnostics").as_array().unwrap();
    assert!(
        diags.iter().any(|d| d.get("code").as_str() == Some("S010")
            && d.get("severity").as_str() == Some("warning")
            && d.get("message").as_str()
                == Some(
                    "Duplicate _id: \"dup\": another element, compiled before this one, keeps it"
                )),
        "expected S010 warning with reference message, got {diags:?}"
    );
    let step1 = &compiled.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[1];
    assert_eq!(step1.get("idDuplicate").as_bool(), Some(true));

    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
    assert_eq!(
        expanded.passes[0].get("outputs").get("fragColor").as_str(),
        Some("global_ca_state_id_dup@user.ca2d")
    );
    assert_ne!(
        expanded.passes[2].get("outputs").get("fragColor").as_str(),
        Some("global_ca_state_id_dup@user.ca3d")
    );
}

#[test]
fn duplicate_id_in_chain_and_across_statements_matches_reference_s010_text() {
    let reg = Registry::with_catalog();
    let expected = "Duplicate _id: \"q\": another element, compiled before this one, keeps it";

    for src in [
        "search synth, filter, mixer\nnoise(_id: \"q\").cell(_id: \"q\").write(o0)\nrender(o0)\n",
        "search synth, filter, mixer\nnoise(_id: \"q\").write(o0)\nnoise(_id: \"q\").write(o1)\nrender(o0)\n",
    ] {
        let compiled = compile(src, &reg).unwrap();
        let diags = compiled.get("diagnostics").as_array().unwrap();
        assert_eq!(
            diags.len(),
            1,
            "expected 1 diagnostic for {src:?}, got {diags:?}"
        );
        assert_eq!(diags[0].get("code").as_str(), Some("S010"));
        assert_eq!(diags[0].get("severity").as_str(), Some("warning"));
        assert_eq!(diags[0].get("message").as_str(), Some(expected));
    }
}
