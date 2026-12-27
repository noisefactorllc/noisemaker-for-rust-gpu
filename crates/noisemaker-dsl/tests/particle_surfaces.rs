use noisemaker_dsl::compiler::{CompileOptions, compile_graph, format_error};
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

/// The shipped catalog's `noise` -> `pointsEmit` -> `life` -> `pointsRender`
/// chain, compiled from the real registry: the `_id: "emit"` label renames only
/// the emitter's particle state, and that same state is what the `life` modifier
/// reads and writes back and what `pointsRender` deposits from.
const LABELLED_CHAIN: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit(_id: \"emit\")
  .life()
  .pointsRender()
  .write(o0)
render(o0)
";

/// The same program with the label removed.
const UNLABELLED_CHAIN: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit()
  .life()
  .pointsRender()
  .write(o0)
render(o0)
";

const EMITTER_STATE: &str = "id_emit@render.pointsEmit";

fn catalog_graph(src: &str) -> Value {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{}", format_error(&err)))
}

/// The compiled passes of `func`, in draw order.
fn catalog_passes<'a>(graph: &'a Value, func: &str) -> Vec<&'a Value> {
    let found: Vec<&Value> = graph
        .get("passes")
        .as_array()
        .expect("the compiled graph has passes")
        .iter()
        .filter(|pass| pass.get("effectFunc").as_str() == Some(func))
        .collect();
    assert!(!found.is_empty(), "the graph has {func} passes");
    found
}

/// The pass of `func` named `name`.
fn catalog_pass<'a>(passes: &[&'a Value], func: &str, name: &str) -> &'a Value {
    passes
        .iter()
        .copied()
        .find(|pass| pass.get("name").as_str() == Some(name))
        .unwrap_or_else(|| panic!("a {func} pass named {name}"))
}

fn catalog_input<'a>(pass: &'a Value, name: &str) -> &'a str {
    pass.get("inputs")
        .get(name)
        .as_str()
        .unwrap_or_else(|| panic!("the pass binds input {name}"))
}

fn catalog_output(pass: &Value, name: &str) -> String {
    pass.get("outputs")
        .get(name)
        .as_str()
        .unwrap_or_else(|| panic!("the pass writes output {name}"))
        .to_owned()
}

/// `stepStateKeys[step].shared[resource]`, the compiler's record of which
/// element owns a chain-scoped particle resource for one step.
fn shared<'a>(graph: &'a Value, step: &str, resource: &str) -> &'a Value {
    let entry = graph
        .get("stepStateKeys")
        .get(step)
        .get("shared")
        .get(resource);
    assert!(
        !entry.is_undefined(),
        "step {step} records the shared {resource}"
    );
    entry
}

/// A pass's `section` entries whose string value the emitter label owns: the
/// inherited `seed` draw, the emitter-scoped `stateSize_*` alias, and the
/// particle textures named after the emitter key. Every other entry must match
/// between the labelled and unlabelled programs.
fn sibling_fields(pass: &Value, section: &str) -> Vec<(String, String)> {
    let fields = pass
        .get(section)
        .as_object()
        .unwrap_or_else(|| panic!("the pass has a {section} object"));
    let mut kept: Vec<(String, String)> = fields
        .iter()
        .filter(|(name, _)| *name != "seed" && !name.starts_with("stateSize_"))
        .filter(|(_, value)| {
            !value.as_str().is_some_and(|text| {
                text.contains("@render.pointsEmit") || text.ends_with("_node_1")
            })
        })
        .map(|(name, value)| (name.clone(), value.to_json().unwrap_or_default()))
        .collect();
    kept.sort();
    kept
}

/// A labelled emitter on the real catalog binds `pointsEmit`'s `global_xyz` and
/// `global_vel` to `id_emit@render.pointsEmit`, and the `life` modifier keeps
/// that identity: it reads and writes the same textures, and `pointsRender`
/// deposits from them.
#[test]
fn catalog_labelled_chain_keeps_the_emit_identity_through_life_and_render() {
    let graph = catalog_graph(LABELLED_CHAIN);

    // The emitter writes and seeds its state under the label.
    let emit = catalog_passes(&graph, "pointsEmit");
    let init = catalog_pass(&emit, "pointsEmit", "init");
    let xyz = format!("global_xyz_{EMITTER_STATE}");
    let vel = format!("global_vel_{EMITTER_STATE}");
    let rgba = format!("global_rgba_{EMITTER_STATE}");
    assert_eq!(catalog_output(init, "outXYZ"), xyz);
    assert_eq!(catalog_output(init, "outVel"), vel);
    assert_eq!(catalog_output(init, "outRGBA"), rgba);
    assert_eq!(init.get("stateId").as_str(), Some(EMITTER_STATE));

    // The element key the emitter published carries the same textures.
    let keys = graph.get("elementKeys");
    let emit_key = keys.get("emit");
    assert_eq!(emit_key.get("op").as_str(), Some("render.pointsEmit"));
    assert_eq!(emit_key.get("key").as_str(), Some(EMITTER_STATE));
    let state = emit_key.get("state");
    assert_eq!(state.get("global_xyz").as_str(), Some(xyz.as_str()));
    assert_eq!(state.get("global_vel").as_str(), Some(vel.as_str()));
    assert_eq!(state.get("global_rgba").as_str(), Some(rgba.as_str()));

    // `life` reads the emitter's state and writes it back in place.
    let life = catalog_passes(&graph, "life");
    let agent = catalog_pass(&life, "life", "agent");
    assert_eq!(catalog_input(agent, "xyzTex"), xyz);
    assert_eq!(catalog_input(agent, "velTex"), vel);
    assert_eq!(catalog_input(agent, "rgbaTex"), rgba);
    assert_eq!(catalog_output(agent, "outXYZ"), xyz);
    assert_eq!(catalog_output(agent, "outVel"), vel);
    assert_eq!(catalog_output(agent, "outRGBA"), rgba);
    // The life modifier's own state is chain-scoped, not id-scoped.
    assert_eq!(
        catalog_output(agent, "outData"),
        "global_life_data_chain_0",
        "the life state is chain-scoped"
    );
    assert_eq!(
        catalog_output(catalog_pass(&life, "life", "baseColor"), "fragColor"),
        "global_life_base_color_chain_0",
        "the life base color is chain-scoped"
    );

    // The compiler records the emitter as the owner of each shared resource.
    for (step, resource, key, role) in [
        ("2", "global_xyz", xyz.as_str(), "reader-writer"),
        ("2", "global_vel", vel.as_str(), "reader-writer"),
        ("2", "global_rgba", rgba.as_str(), "reader-writer"),
        ("3", "global_xyz", xyz.as_str(), "reader"),
        ("3", "global_rgba", rgba.as_str(), "reader"),
    ] {
        let entry = shared(&graph, step, resource);
        assert_eq!(
            entry.get("key").as_str(),
            Some(key),
            "step {step} {resource}"
        );
        assert_eq!(
            entry.get("role").as_str(),
            Some(role),
            "step {step} {resource}"
        );
        assert_eq!(
            entry.get("op").as_str(),
            Some(if step == "2" {
                "points.life"
            } else {
                "render.pointsRender"
            })
        );
        assert_eq!(entry.get("ownerStep").as_f64(), Some(1.0));
        assert_eq!(entry.get("ownerOp").as_str(), Some("render.pointsEmit"));
        assert_eq!(entry.get("ownerIdentity").as_str(), Some("emit"));
        assert_eq!(entry.get("ownerKey").as_str(), Some(EMITTER_STATE));
    }

    // `pointsRender` deposits from the same emitter state and keeps its trail
    // chain-scoped.
    let render = catalog_passes(&graph, "pointsRender");
    let deposits: Vec<&Value> = render
        .iter()
        .copied()
        .filter(|pass| {
            pass.get("name")
                .as_str()
                .is_some_and(|n| n.starts_with("deposit"))
        })
        .collect();
    assert_eq!(deposits.len(), 3, "pointsRender deposits three buffers");
    for deposit in &deposits {
        assert_eq!(catalog_input(deposit, "xyzTex"), xyz);
        assert_eq!(catalog_input(deposit, "rgbaTex"), rgba);
        assert_eq!(
            catalog_output(deposit, "fragColor"),
            "global_points_trail_chain_0"
        );
    }
    let blend = catalog_pass(&render, "pointsRender", "blend");
    assert_eq!(
        catalog_input(blend, "trailTex"),
        "global_points_trail_chain_0"
    );

    // The chain terminates at `render(o0)`.
    let write = graph
        .get("passes")
        .as_array()
        .expect("passes")
        .last()
        .expect("a final pass");
    assert_eq!(
        write.get("outputs").get("color").as_str(),
        Some("global_o0")
    );
    assert_eq!(catalog_input(write, "src"), "node_3_out");
}

/// Removing the label moves only the emitter-owned keys and the emitter's own
/// seed draw: the same passes draw the same chain-scoped state in the same order.
#[test]
fn catalog_unlabelled_chain_matches_the_labelled_chain_apart_from_the_label() {
    let labelled = catalog_graph(LABELLED_CHAIN);
    let unlabelled = catalog_graph(UNLABELLED_CHAIN);

    assert!(
        unlabelled.get("elementKeys").is_nullish(),
        "the unlabelled program publishes no element key"
    );

    let labelled_passes = labelled.get("passes").as_array().expect("passes");
    let unlabelled_passes = unlabelled.get("passes").as_array().expect("passes");
    assert_eq!(
        labelled_passes.len(),
        unlabelled_passes.len(),
        "both programs compile the same passes"
    );

    for (labelled_pass, unlabelled_pass) in labelled_passes.iter().zip(unlabelled_passes) {
        let id = labelled_pass.get("id").as_str();
        assert_eq!(id, unlabelled_pass.get("id").as_str(), "pass order");
        assert_eq!(
            labelled_pass.get("effectFunc").as_str(),
            unlabelled_pass.get("effectFunc").as_str(),
            "{id:?}"
        );
        // The emitter's own two passes are the only ones the label touches.
        if labelled_pass.get("nodeId").as_str() == Some("node_1") {
            assert_eq!(labelled_pass.get("stateId").as_str(), Some(EMITTER_STATE));
            assert!(
                unlabelled_pass.get("stateId").is_undefined(),
                "an unlabelled emitter publishes no state id: {id:?}"
            );
            assert_eq!(
                labelled_pass.get("scopedParams").get("stateSize").as_str(),
                Some("stateSize_id_emit@render.pointsEmit"),
                "{id:?}"
            );
            assert_eq!(
                unlabelled_pass
                    .get("scopedParams")
                    .get("stateSize")
                    .as_str(),
                Some("stateSize_node_1"),
                "{id:?}"
            );
            continue;
        }
        assert_eq!(
            sibling_fields(labelled_pass, "uniforms"),
            sibling_fields(unlabelled_pass, "uniforms"),
            "the uniforms of {id:?} are unchanged by the label"
        );
        assert_eq!(
            sibling_fields(labelled_pass, "inputs"),
            sibling_fields(unlabelled_pass, "inputs"),
            "the non-emitter inputs of {id:?} are unchanged by the label"
        );
        assert_eq!(
            sibling_fields(labelled_pass, "outputs"),
            sibling_fields(unlabelled_pass, "outputs"),
            "the non-emitter outputs of {id:?} are unchanged by the label"
        );
    }

    // The unlabelled emitter uses the positional key, and everything downstream
    // follows that key instead.
    let unlabelled_emit = catalog_passes(&unlabelled, "pointsEmit");
    let unlabelled_init = catalog_pass(&unlabelled_emit, "pointsEmit", "init");
    assert_eq!(
        catalog_output(unlabelled_init, "outXYZ"),
        "global_xyz_node_1"
    );
    assert_eq!(
        catalog_output(unlabelled_init, "outVel"),
        "global_vel_node_1"
    );
    let unlabelled_agent = catalog_pass(&catalog_passes(&unlabelled, "life"), "life", "agent");
    assert_eq!(
        catalog_input(unlabelled_agent, "xyzTex"),
        "global_xyz_node_1"
    );
    assert_eq!(
        catalog_input(unlabelled_agent, "velTex"),
        "global_vel_node_1"
    );
    let unlabelled_owner = shared(&unlabelled, "2", "global_xyz");
    assert!(
        unlabelled_owner.get("ownerIdentity").is_null()
            && unlabelled_owner.get("ownerKey").is_null(),
        "an unlabelled owner records no identity or key"
    );
    assert_eq!(
        unlabelled_owner.get("key").as_str(),
        Some("global_xyz_node_1")
    );

    // The label only moves the emitter's own draw; the chain-scoped draws and
    // the force-matrix draw stay put, and `noise()` keeps the field seed.
    let seed = |graph: &Value, func: &str, name: &str| {
        catalog_pass(&catalog_passes(graph, func), func, name)
            .get("uniforms")
            .get("seed")
            .as_f64()
    };
    assert_eq!(seed(&labelled, "noise", "render"), Some(8.0));
    assert_eq!(seed(&unlabelled, "noise", "render"), Some(8.0));
    assert_eq!(seed(&labelled, "pointsEmit", "init"), Some(39.0));
    assert_eq!(seed(&unlabelled, "pointsEmit", "init"), Some(93.0));
    assert_eq!(seed(&labelled, "life", "agent"), Some(39.0));
    assert_eq!(seed(&unlabelled, "life", "agent"), Some(93.0));
    let matrix = |graph: &Value| {
        catalog_pass(&catalog_passes(graph, "life"), "life", "matrix")
            .get("uniforms")
            .get("matrixSeed")
            .as_f64()
    };
    assert_eq!(matrix(&labelled), Some(210.0));
    assert_eq!(matrix(&unlabelled), Some(210.0));
}
