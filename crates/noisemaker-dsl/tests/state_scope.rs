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

#[test]
fn diagnostics_table_includes_s011() {
    let s011 = noisemaker_dsl::diagnostics::lookup("S011").expect("S011 diagnostic info");
    assert_eq!(
        (s011.stage, s011.severity, s011.message),
        (
            "semantic",
            "error",
            "Element id in a let value used more than once"
        )
    );
}

#[test]
fn s011_error_when_let_element_id_used_more_than_once() {
    let reg = Registry::with_catalog();
    let head = "search synth, filter, mixer\n";

    // Repeated call of a let holding an _id: emits S011 error only (no S010, no idDuplicate).
    let twice = compile(
        &format!(
            "{head}let y = noise(_id: \"n\")\ny().write(o0)\ny().invert().write(o1)\nrender(o0)\n"
        ),
        &reg,
    )
    .unwrap();
    let diags = twice.get("diagnostics").as_array().unwrap();
    assert_eq!(diags.len(), 1, "expected single S011 diag, got {diags:?}");
    assert_eq!(diags[0].get("code").as_str(), Some("S011"));
    assert_eq!(diags[0].get("severity").as_str(), Some("error"));
    assert_eq!(
        diags[0].get("message").as_str(),
        Some("_id: \"n\" is in a 'let' value used more than once, so its uses would share one id")
    );
    assert_eq!(diags[0].get("location").get("line"), &Value::Number(2.0));
    assert_eq!(diags[0].get("location").get("column"), &Value::Number(20.0));
    assert_eq!(diags[0].get("identifier").as_str(), Some("n"));
    let plans = twice.get("plans").as_array().unwrap();
    for plan in plans {
        for step in plan.get("chain").as_array().unwrap() {
            assert!(
                step.get("idDuplicate").is_undefined(),
                "S011 must not mark idDuplicate: {step:?}"
            );
        }
    }

    // Repeated use of a let with _id: as a surface value emits S011 (not S010).
    let as_value = compile(
        &format!("{head}let t = noise(_id: \"t\")\nnoise().blendMode(blendTex: t).write(o0)\nnoise().blendMode(blendTex: t).write(o1)\nrender(o0)\n"),
        &reg,
    )
    .unwrap();
    let codes: Vec<&str> = as_value
        .get("diagnostics")
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|d| d.get("code").as_str())
        .collect();
    assert_eq!(codes, vec!["S011"]);

    // Single use of a let holding _id: and distinct call-site _id: values are valid.
    for valid in [
        format!("{head}let y = noise(_id: \"n\")\ny().write(o0)\nrender(o0)\n"),
        format!(
            "{head}let y = noise(octaves: 2)\ny(_id: \"a\").write(o0)\ny(_id: \"b\").write(o1)\nrender(o0)\n"
        ),
    ] {
        let res = compile(&valid, &reg).unwrap();
        assert!(
            res.get("diagnostics").as_array().unwrap().is_empty(),
            "expected no diagnostics for {valid}, got {:?}",
            res.get("diagnostics")
        );
    }

    // A let used once that collides with an earlier authored _id: gets S010 (not S011).
    let dup = compile(
        &format!("{head}let y = noise(_id: \"n\")\nnoise(_id: \"n\").write(o0)\ny().write(o1)\nrender(o0)\n"),
        &reg,
    )
    .unwrap();
    let dup_codes: Vec<&str> = dup
        .get("diagnostics")
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|d| d.get("code").as_str())
        .collect();
    assert_eq!(dup_codes, vec!["S010"]);
    let dup_plans = dup.get("plans").as_array().unwrap();
    assert!(
        dup_plans[0].get("chain").as_array().unwrap()[0]
            .get("idDuplicate")
            .is_undefined()
    );
    assert_eq!(
        dup_plans[1].get("chain").as_array().unwrap()[0]
            .get("idDuplicate")
            .as_bool(),
        Some(true)
    );
}

#[test]
fn s001_bad_element_id_values_and_read_value_ids() {
    let mut reg = Registry::with_catalog();
    let head = "search synth, filter, mixer, synth3d, user\n";
    let bad_id_msg =
        "_id: takes a string literal of letters, digits and '_' that starts with a letter";

    for value in ["5", "\"9a\"", "\"a-b\"", "\"\"", "pond", "\"_a\""] {
        let src = format!("{head}noise(_id: {value}).write(o0)\nrender(o0)\n");
        let res = compile(&src, &reg).unwrap();
        let diags = res.get("diagnostics").as_array().unwrap();
        let diag = diags
            .iter()
            .find(|d| {
                d.get("code").as_str() == Some("S001")
                    && d.get("message").as_str() == Some(bad_id_msg)
            })
            .unwrap_or_else(|| {
                panic!("expected S001 bad _id diagnostic for {value}, got {diags:?}")
            });
        assert_eq!(diag.get("severity").as_str(), Some("error"));
        assert_eq!(diag.get("location").get("line"), &Value::Number(2.0));
        assert_eq!(diag.get("location").get("column"), &Value::Number(12.0));
        let noise_step = &res.get("plans").as_array().unwrap()[0]
            .get("chain")
            .as_array()
            .unwrap()[0];
        assert!(
            noise_step.get("args").get("_id").is_undefined(),
            "bad _id {value} must not be stored in args"
        );
    }

    // A string bound by a let is not a literal, directly or inside a let value.
    for src in [
        format!("{head}let k = \"abc\"\nnoise(_id: k).write(o0)\nrender(o0)\n"),
        format!("{head}let k = \"abc\"\nlet y = noise(_id: k)\ny().write(o0)\nrender(o0)\n"),
    ] {
        let res = compile(&src, &reg).unwrap();
        let diags = res.get("diagnostics").as_array().unwrap();
        assert!(
            diags.iter().any(|d| d.get("code").as_str() == Some("S001")
                && d.get("message").as_str() == Some(bad_id_msg)),
            "expected S001 for let-bound _id in:\n{src}\ngot {diags:?}"
        );
    }

    // Builtins write(), read(), write3d(), read3d() validate bad _id and settle duplicate _id.
    for src in [
        format!("{head}noise().write(o0, _id: 7)\nrender(o0)\n"),
        format!("{head}read(o1, _id: 7).write(o0)\nrender(o0)\n"),
        format!("{head}noise3d().write3d(vol0, geo0, _id: 7)\nrender(o0)\n"),
        format!("{head}read3d(vol0, geo0, _id: 7).write(o0)\nrender(o0)\n"),
    ] {
        let res = compile(&src, &reg).unwrap();
        let diags = res.get("diagnostics").as_array().unwrap();
        assert!(
            diags.iter().any(|d| d.get("code").as_str() == Some("S001")
                && d.get("message").as_str() == Some(bad_id_msg)),
            "expected S001 for bad builtin _id in:\n{src}\ngot {diags:?}"
        );
    }

    // Duplicate _id across effect and write() settles by step.temp order.
    let dup_write = compile(
        &format!("{head}noise(_id: \"a\").write(o0, _id: \"a\")\nrender(o0)\n"),
        &reg,
    )
    .unwrap();
    let dup_write_diags = dup_write.get("diagnostics").as_array().unwrap();
    assert_eq!(dup_write_diags.len(), 1);
    assert_eq!(dup_write_diags[0].get("code").as_str(), Some("S010"));
    let write_step = &dup_write.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[1];
    assert_eq!(write_step.get("idDuplicate").as_bool(), Some(true));

    // Inline starter settles before the call that holds it.
    let inline_dup = compile(
        &format!("{head}noise().blendMode(_id: \"x\", blendTex: noise(_id: \"x\")).write(o0)\nrender(o0)\n"),
        &reg,
    )
    .unwrap();
    let inline_diags = inline_dup.get("diagnostics").as_array().unwrap();
    assert_eq!(inline_diags.len(), 1);
    assert_eq!(inline_diags[0].get("code").as_str(), Some("S010"));
    assert_eq!(
        inline_diags[0].get("location").get("line"),
        &Value::Number(2.0)
    );
    assert_eq!(
        inline_diags[0].get("location").get("column"),
        &Value::Number(24.0)
    );
    let chain = inline_dup.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap();
    let x_steps: Vec<(&str, Option<bool>)> = chain
        .iter()
        .filter(|s| s.get("args").get("_id").as_str() == Some("x"))
        .map(|s| {
            (
                s.get("op").as_str().unwrap(),
                s.get("idDuplicate").as_bool(),
            )
        })
        .collect();
    assert_eq!(
        x_steps,
        vec![("synth.noise", None), ("mixer.blendMode", Some(true))]
    );

    // read()/read3d() passed as parameter values reject _id: with S001.
    register_portable(
        &mut reg,
        r#"{
            "name": "volumeProbe",
            "func": "volumeProbe",
            "namespace": "user",
            "starter": true,
            "globals": {
                "volume": { "type": "volume", "default": "none" },
                "geometry": { "type": "geometry", "default": "none" }
            },
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "main", "program": "main", "inputs": {}, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );
    let value_id_msg =
        "_id: names a chain element, and a 'read()' or 'read3d()' passed as a value is not one";
    for src in [
        format!("{head}noise().blendMode(blendTex: read(o1, _id: \"r\")).write(o0)\nrender(o0)\n"),
        format!(
            "{head}let r = read(o1, _id: \"r\")\nnoise().blendMode(blendTex: r).write(o0)\nrender(o0)\n"
        ),
        format!(
            "{head}noise().blendMode(blendTex: read3d(vol0, geo0, _id: \"r\")).write(o0)\nrender(o0)\n"
        ),
        format!("{head}volumeProbe(volume: read3d(vol0, _id: \"r\")).write(o0)\nrender(o0)\n"),
        format!(
            "{head}volumeProbe(volume: read3d(vol0, geo0, _id: \"r\")).write(o0)\nrender(o0)\n"
        ),
        format!("{head}volumeProbe(geometry: read3d(geo0, _id: \"r\")).write(o0)\nrender(o0)\n"),
        format!("{head}volumeProbe(volume: read(o1, _id: \"r\")).write(o0)\nrender(o0)\n"),
        format!("{head}volumeProbe(geometry: read(o1, _id: \"r\")).write(o0)\nrender(o0)\n"),
    ] {
        let res = compile(&src, &reg).unwrap();
        let diags = res.get("diagnostics").as_array().unwrap();
        assert!(
            diags.iter().any(|d| d.get("code").as_str() == Some("S001")
                && d.get("message").as_str() == Some(value_id_msg)),
            "expected S001 read-value _id diagnostic in:\n{src}\ngot {diags:?}"
        );
    }
}
