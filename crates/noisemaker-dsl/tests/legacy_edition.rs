use std::rc::Rc;

use indexmap::IndexMap;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::legacy_edition::{
    ERR_LEGACY_EDITION_UNAVAILABLE, LegacyEditionBundle, LegacyEditionProvider, LegacyEffectData,
};
use noisemaker_dsl::{JsError, Registry, Value};

fn thrown_code(err: &JsError) -> Option<String> {
    match err {
        JsError::Thrown(v) => v.get("code").as_str().map(str::to_owned),
        _ => None,
    }
}

fn pass_with_program<'a>(graph: &'a Value, suffix: &str) -> &'a Value {
    let passes = graph
        .get("passes")
        .as_array()
        .expect("graph passes is an array");
    passes
        .iter()
        .find(|p| {
            p.get("program")
                .as_str()
                .is_some_and(|name| name.contains(suffix))
        })
        .unwrap_or_else(|| panic!("pass matching {suffix:?} present"))
}

fn render3d_pass_inputs(graph: &Value) -> &Value {
    pass_with_program(graph, "render3d").get("inputs")
}

fn program_wgsl(graph: &Value, suffix: &str) -> String {
    let prog_key = pass_with_program(graph, suffix)
        .get("program")
        .as_str()
        .expect("pass program key");
    graph
        .get("programs")
        .get(prog_key)
        .get("wgsl")
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

#[test]
fn bundled_legacy_editions_load_authentic_1_0_351_and_1_5_3_definitions_and_wgsl() {
    let reg = Registry::with_catalog();
    let opts = CompileOptions::default();

    let expected_10_wgsl = noisemaker_effects::legacy_release("1.0.351")
        .unwrap()
        .effect("render", "render3d")
        .unwrap()
        .wgsl_program("render3d")
        .unwrap();
    let expected_15_wgsl = noisemaker_effects::legacy_release("1.5.3")
        .unwrap()
        .effect("render", "render3d")
        .unwrap()
        .wgsl_program("render3d")
        .unwrap();
    assert_ne!(expected_10_wgsl, expected_15_wgsl);

    for pragma in ["1.0", "1.0.351"] {
        let src = format!(
            "search synth3d, render\nshaders {pragma}\nnoise3d().render3d().write(o0)\nrender(o0)\n"
        );
        let graph = compile_graph(&src, &reg, &opts).expect("compile bundled 1.0 edition");
        assert_eq!(graph.get("shaders").as_str(), Some(pragma));
        assert!(
            !render3d_pass_inputs(&graph)
                .get("analyticalGeo")
                .is_undefined(),
            "shaders {pragma} must load authentic 1.0.351 render3d definition with analyticalGeo"
        );
        assert_eq!(program_wgsl(&graph, "render3d"), expected_10_wgsl);
    }

    for pragma in ["1", "1.5", "1.5.3"] {
        let src = format!(
            "search synth3d, render\nshaders {pragma}\nnoise3d().render3d().write(o0)\nrender(o0)\n"
        );
        let graph = compile_graph(&src, &reg, &opts).expect("compile bundled 1.5 edition");
        assert_eq!(graph.get("shaders").as_str(), Some(pragma));
        assert!(
            render3d_pass_inputs(&graph)
                .get("analyticalGeo")
                .is_undefined(),
            "shaders {pragma} must load authentic 1.5.3 render3d definition without analyticalGeo"
        );
        assert_eq!(program_wgsl(&graph, "render3d"), expected_15_wgsl);
    }

    // Compiling 1.0.351 must never mutate the caller's 2.x registry.
    let graph_2x = compile_graph(
        "search synth3d, render\nnoise3d().render3d().write(o0)\nrender(o0)\n",
        &reg,
        &opts,
    )
    .expect("compile 2.x after 1.0");
    assert!(graph_2x.get("shaders").is_undefined());
    assert!(
        render3d_pass_inputs(&graph_2x)
            .get("analyticalGeo")
            .is_undefined()
    );
}

#[test]
fn unavailable_legacy_versions_fail_closed_with_err_legacy_edition_unavailable() {
    let reg = Registry::with_catalog();
    let opts = CompileOptions::default();

    for missing in ["1.12.400", "1.0.353", "1.0.999", "1.2"] {
        let src = format!("search synth\nshaders {missing}\nnoise().write(o0)\nrender(o0)\n");
        let err = compile_graph(&src, &reg, &opts)
            .expect_err(&format!("shaders {missing} must fail closed"));
        assert_eq!(
            thrown_code(&err).as_deref(),
            Some(ERR_LEGACY_EDITION_UNAVAILABLE),
            "expected ERR_LEGACY_EDITION_UNAVAILABLE for shaders {missing}, got {err:?}"
        );
    }
}

struct CustomProvider {
    include_wgsl: bool,
}

impl LegacyEditionProvider for CustomProvider {
    fn resolve(
        &self,
        requested: &str,
        version_path: &str,
    ) -> Result<Option<LegacyEditionBundle>, String> {
        if requested != "1.0.353" || version_path != "/1.0.353/" {
            return Ok(None);
        }
        let def = Value::from_json(
            r#"{
                "name": "Noise",
                "namespace": "synth",
                "func": "noise",
                "globals": {},
                "passes": [
                    { "name": "main", "program": "noise", "inputs": {}, "outputs": { "fragColor": "outputTex" } }
                ]
            }"#,
        )
        .unwrap();
        let mut wgsl = IndexMap::new();
        if self.include_wgsl {
            wgsl.insert(
                "noise".to_owned(),
                "// authentic-provider-1.0.353\n@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(0.25); }".to_owned(),
            );
        }
        Ok(Some(LegacyEditionBundle {
            resolved_version: "1.0.353".to_owned(),
            manifest_json: None,
            effects: vec![LegacyEffectData {
                namespace: "synth".to_owned(),
                name: "noise".to_owned(),
                definition: def,
                wgsl,
            }],
        }))
    }
}

#[test]
fn host_provider_supplies_authentic_edition_and_refuses_definitions_only_bundles() {
    let reg = Registry::with_catalog();
    let src = "search synth\nshaders 1.0.353\nnoise().write(o0)\nrender(o0)\n";

    // Complete provider succeeds with its own authentic WGSL.
    let ok_opts = CompileOptions {
        legacy_edition_provider: Some(Rc::new(CustomProvider { include_wgsl: true })),
        ..Default::default()
    };
    let graph = compile_graph(src, &reg, &ok_opts).expect("custom provider with WGSL");
    assert!(
        program_wgsl(&graph, "noise").contains("authentic-provider-1.0.353"),
        "expected custom provider WGSL in compiled graph"
    );

    // Definitions-only provider MUST fail closed (no rolling-shader fallback).
    let defs_only_opts = CompileOptions {
        legacy_edition_provider: Some(Rc::new(CustomProvider {
            include_wgsl: false,
        })),
        ..Default::default()
    };
    let err = compile_graph(src, &reg, &defs_only_opts)
        .expect_err("definitions-only provider must fail closed");
    assert_eq!(
        thrown_code(&err).as_deref(),
        Some(ERR_LEGACY_EDITION_UNAVAILABLE)
    );

    // Unmatched version on provider fails closed (no rolling fallback).
    let miss_src = "search synth\nshaders 1.0.999\nnoise().write(o0)\nrender(o0)\n";
    let err = compile_graph(miss_src, &reg, &ok_opts).expect_err("missing provider version");
    assert_eq!(
        thrown_code(&err).as_deref(),
        Some(ERR_LEGACY_EDITION_UNAVAILABLE)
    );
}

#[test]
fn legacy_edition_overlays_user_portable_effects_and_skips_f11_s016() {
    let mut reg = Registry::with_catalog();
    let portable = Value::from_json(
        r#"{
            "name": "UserIntOp",
            "namespace": "user",
            "func": "userIntOp",
            "starter": true,
            "globals": {
                "count": { "type": "int", "default": 1, "uniform": "count" }
            },
            "shaders": {
                "main": { "wgsl": "// user-portable-wgsl\n@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" }
            },
            "passes": [
                { "name": "main", "program": "main", "inputs": {}, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    )
    .unwrap();
    reg.register_portable_effect(&portable)
        .expect("register user portable effect");

    let opts = CompileOptions::default();

    // Under 2.x, |count| >= 2^24 fails with ERR_COMPILATION_FAILED (S016).
    let err_2x = compile_graph(
        "search user\nuserIntOp(count: 16777216).write(o0)\nrender(o0)\n",
        &reg,
        &opts,
    )
    .expect_err("2.x must reject 2^24 int bound with S016");
    assert_eq!(
        thrown_code(&err_2x).as_deref(),
        Some("ERR_COMPILATION_FAILED")
    );

    // Under `shaders 1.0`, the runtime `user.*` Portable effect overlays cleanly
    // into the isolated 1.0.351 registry AND skips 2.x F11 S016.
    let graph_10 = compile_graph(
        "search user, synth\nshaders 1.0\nuserIntOp(count: 16777216).write(o0)\nrender(o0)\n",
        &reg,
        &opts,
    )
    .expect("shaders 1.0 overlays user.* and skips F11 S016");
    assert!(program_wgsl(&graph_10, "main").contains("user-portable-wgsl"));

    // Caller's 2.x registry still enforces 2.x S016 after compiling `shaders 1.0`.
    let err_2x_after = compile_graph(
        "search user\nuserIntOp(count: 16777216).write(o0)\nrender(o0)\n",
        &reg,
        &opts,
    )
    .expect_err("2.x registry must remain unaffected");
    assert_eq!(
        thrown_code(&err_2x_after).as_deref(),
        Some("ERR_COMPILATION_FAILED")
    );
}
