use noisemaker_dsl::expander::{ExpandOptions, expand};
use noisemaker_dsl::{Registry, Value, compile};

fn register_portable(reg: &mut Registry, json: &str) {
    let def = Value::from_json(json).expect("valid effect JSON");
    reg.register_portable_effect(&def)
        .expect("register portable effect");
}

fn register_particle_fixtures(reg: &mut Registry) {
    register_portable(
        reg,
        r#"{
            "name": "srcTex",
            "func": "srcTex",
            "namespace": "user",
            "starter": true,
            "globals": {},
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [{ "name": "p", "program": "main", "inputs": {}, "outputs": { "fragColor": "outputTex" } }]
        }"#,
    );
    register_portable(
        reg,
        r#"{
            "name": "emitSurf",
            "func": "emitSurf",
            "namespace": "user",
            "starter": true,
            "cooperatingGroups": [
                { "group": "particles", "role": "owner", "resources": { "global_xyz": "rw" } }
            ],
            "textures": {
                "global_xyz": { "width": 64, "height": 64, "format": "rgba32f" }
            },
            "globals": {
                "heightTex": { "type": "surface", "default": "none", "colorModeUniform": "fieldActive" },
                "diffuseTex": { "type": "surface", "default": "none", "colorModeUniform": "diffuseActive" }
            },
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "emit", "program": "main", "inputs": { "h": "heightTex", "d": "diffuseTex" }, "outputs": { "fragColor": "global_xyz" } },
                { "name": "out", "program": "main", "inputs": { "xyz": "global_xyz" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );
    register_portable(
        reg,
        r#"{
            "name": "behaveSurf",
            "func": "behaveSurf",
            "namespace": "user",
            "starter": false,
            "cooperatingGroups": [
                { "group": "particles", "role": "modifier", "resources": { "global_xyz": "rw" } }
            ],
            "globals": {
                "heightTex": { "type": "surface", "default": "none", "colorModeUniform": "fieldActive" },
                "diffuseTex": { "type": "surface", "default": "none", "colorModeUniform": "diffuseActive" }
            },
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "step", "program": "main", "inputs": { "xyz": "global_xyz", "h": "heightTex", "d": "diffuseTex" }, "outputs": { "fragColor": "global_xyz" } },
                { "name": "out", "program": "main", "inputs": { "inputTex": "inputTex" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    );
}

#[test]
fn emitter_forwards_height_and_diffuse_surfaces_with_local_override_isolation() {
    let mut reg = Registry::with_catalog();
    register_particle_fixtures(&mut reg);

    let src = "\
search user
srcTex().write(o1)
srcTex().write(o2)
srcTex().write(o3)
emitSurf(heightTex: o1, diffuseTex: o2)
  .behaveSurf()
  .behaveSurf(heightTex: o3, diffuseTex: none)
  .behaveSurf()
  .write(o0)
render(o0)
";
    let compiled = compile(src, &reg).unwrap();
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
    let behave_steps: Vec<_> = expanded
        .passes
        .iter()
        .filter(|p| {
            p.get("effectFunc").as_str() == Some("behaveSurf")
                && p.get("name").as_str() == Some("step")
        })
        .collect();
    assert_eq!(behave_steps.len(), 3);

    // First behavior inherits both o1 (heightTex) and o2 (diffuseTex).
    assert_eq!(
        behave_steps[0].get("inputs").get("h").as_str(),
        Some("global_o1")
    );
    assert_eq!(
        behave_steps[0].get("inputs").get("d").as_str(),
        Some("global_o2")
    );
    assert_eq!(
        behave_steps[0].get("uniforms").get("fieldActive").as_f64(),
        Some(1.0)
    );
    assert_eq!(
        behave_steps[0]
            .get("uniforms")
            .get("diffuseActive")
            .as_f64(),
        Some(1.0)
    );

    // Second behavior locally overrides heightTex -> o3 and diffuseTex -> none.
    assert_eq!(
        behave_steps[1].get("inputs").get("h").as_str(),
        Some("global_o3")
    );
    assert_eq!(
        behave_steps[1].get("inputs").get("d").as_str(),
        Some("none")
    );
    assert_eq!(
        behave_steps[1].get("uniforms").get("fieldActive").as_f64(),
        Some(1.0)
    );
    assert_eq!(
        behave_steps[1]
            .get("uniforms")
            .get("diffuseActive")
            .as_f64(),
        Some(0.0)
    );

    // Third behavior still inherits emitter's o1 & o2 (second behavior's overrides did not leak).
    assert_eq!(
        behave_steps[2].get("inputs").get("h").as_str(),
        Some("global_o1")
    );
    assert_eq!(
        behave_steps[2].get("inputs").get("d").as_str(),
        Some("global_o2")
    );
    assert_eq!(
        behave_steps[2].get("uniforms").get("fieldActive").as_f64(),
        Some(1.0)
    );
    assert_eq!(
        behave_steps[2]
            .get("uniforms")
            .get("diffuseActive")
            .as_f64(),
        Some(1.0)
    );
}

#[test]
fn second_emitter_resets_forwarded_surfaces_and_shaders_1_disables_forwarding() {
    let mut reg = Registry::with_catalog();
    register_particle_fixtures(&mut reg);

    // Second inline emitter with explicit `heightTex: none` clears the first emitter's
    // forwarded heightTex; a third inline emitter with omitted `heightTex` binds upstream
    // and forwards the upstream output instead of the first emitter's surface.
    let src = "\
search user
srcTex().write(o1)
emitSurf(heightTex: o1).behaveSurf().emitSurf(heightTex: none).behaveSurf().emitSurf().behaveSurf().write(o0)
render(o0)
";
    let compiled = compile(src, &reg).unwrap();
    let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
    let behave_steps: Vec<_> = expanded
        .passes
        .iter()
        .filter(|p| {
            p.get("effectFunc").as_str() == Some("behaveSurf")
                && p.get("name").as_str() == Some("step")
        })
        .collect();
    assert_eq!(behave_steps.len(), 3);
    assert_eq!(
        behave_steps[0].get("inputs").get("h").as_str(),
        Some("global_o1")
    );
    assert_eq!(
        behave_steps[0].get("uniforms").get("fieldActive").as_f64(),
        Some(1.0)
    );
    assert_eq!(
        behave_steps[1].get("inputs").get("h").as_str(),
        Some("none")
    );
    assert_eq!(
        behave_steps[1].get("uniforms").get("fieldActive").as_f64(),
        Some(0.0)
    );
    assert_eq!(
        behave_steps[2].get("inputs").get("h").as_str(),
        Some("node_5_out")
    );
    assert_eq!(
        behave_steps[2].get("uniforms").get("fieldActive").as_f64(),
        Some(1.0)
    );

    // Under `shaders 1`, automatic particle surface forwarding is disabled.
    let src_1x = "\
search user
shaders 1
srcTex().write(o1)
emitSurf(heightTex: o1).behaveSurf().write(o0)
render(o0)
";
    let compiled_1x = compile(src_1x, &reg).unwrap();
    let expanded_1x = expand(&compiled_1x, &reg, &ExpandOptions::default()).unwrap();
    let behave_1x = expanded_1x
        .passes
        .iter()
        .find(|p| {
            p.get("effectFunc").as_str() == Some("behaveSurf")
                && p.get("name").as_str() == Some("step")
        })
        .unwrap();
    assert_eq!(behave_1x.get("inputs").get("h").as_str(), Some("none"));
    assert_eq!(
        behave_1x.get("uniforms").get("fieldActive").as_f64(),
        Some(0.0)
    );
}
