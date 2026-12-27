//! Regression: an inline solid that replaces a particle emitter must not let the
//! previous pipeline's xyz/vel/rgba textures reach the following `pointsRender`
//! deposits (port of `runtime/expander.js:1883-1890`).

use noisemaker_dsl::Registry;
use noisemaker_dsl::Value;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

const CHAIN: &str = "\
search synth, points, render
solid().pointsEmit(stateSize: x64).solid().pointsRender().write(o0)
render(o0)
";

const CONTROL: &str = "\
search synth, points, render
solid().pointsEmit(stateSize: x64).pointsRender().write(o0)
render(o0)
";

/// The passes of a compiled graph.
fn passes(src: &str) -> Vec<Value> {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("{src}\n{}", noisemaker_dsl::compiler::format_error(&err)));
    graph
        .get("passes")
        .as_array()
        .expect("the compiled graph has passes")
        .to_vec()
}

/// The passes of `func`, matched on `effectFunc` (`pointsRender` expands to
/// several passes).
fn by_func(passes: &[Value], func: &str) -> Vec<Value> {
    let found: Vec<Value> = passes
        .iter()
        .filter(|pass| pass.get("effectFunc").as_str() == Some(func))
        .cloned()
        .collect();
    assert!(!found.is_empty(), "the graph has {func} passes");
    found
}

/// Every input binding of `pass`, as sorted `name=texture` strings.
fn bindings(pass: &Value) -> Vec<String> {
    let mut out: Vec<String> = pass
        .get("inputs")
        .as_object()
        .expect("the pass has inputs")
        .iter()
        .map(|(key, value)| format!("{key}={}", value.as_str().unwrap_or("?")))
        .collect();
    out.sort();
    out
}

/// The particle state a deposit reads. The emitter owns `node_1`, so a chain
/// whose middle solid replaced it must name something else here.
const PARTICLE_LANES: [&str; 3] = ["xyzTex=", "velTex=", "rgbaTex="];

fn deposit_lanes(pass: &Value) -> Vec<String> {
    bindings(pass)
        .into_iter()
        .filter(|entry| PARTICLE_LANES.iter().any(|lane| entry.starts_with(lane)))
        .collect()
}

fn deposit_passes(passes: &[Value]) -> Vec<Value> {
    by_func(passes, "pointsRender")
        .into_iter()
        .filter(|pass| !deposit_lanes(pass).is_empty())
        .collect()
}

/// The image fed to the deposit blend, i.e. what the render pass composites onto.
fn blend_input(passes: &[Value]) -> String {
    by_func(passes, "pointsRender")
        .iter()
        .find_map(|pass| {
            pass.get("inputs")
                .as_object()?
                .iter()
                .find(|(key, _)| key.as_str() == "inputTex")
                .and_then(|(_, value)| value.as_str())
                .map(str::to_owned)
        })
        .expect("pointsRender blends against an inputTex")
}

#[test]
fn inline_solid_drops_old_particle_textures() {
    let chain = passes(CHAIN);
    let control = passes(CONTROL);

    let chain_deposits = deposit_passes(&chain);
    let control_deposits = deposit_passes(&control);
    assert_eq!(
        chain_deposits.len(),
        control_deposits.len(),
        "both chains run the same deposits"
    );
    assert!(chain_deposits.len() >= 3, "expected the deposit steps");

    // The emitter still writes its own particle textures.
    let emit = by_func(&chain, "pointsEmit");
    assert!(
        emit.iter().any(
            |pass| pass.get("outputs").as_object().is_some_and(|outs| outs
                .iter()
                .any(|(k, v)| k.contains("XYZ") && v.as_str() == Some("global_xyz_node_1")))
        ),
        "the emitter still owns global_xyz_node_1"
    );

    // No deposit may inherit the texture of the emitter that the solid replaced.
    for pass in &chain_deposits {
        for lane in deposit_lanes(pass) {
            assert!(
                !lane.contains("node_1"),
                "stale emitter texture reached a deposit: {lane}"
            );
        }
    }

    // The deposits still run, and the replacement solid feeds the result.
    assert_eq!(blend_input(&chain), "node_2_out");
}

#[test]
fn control_keeps_its_own_particle_lanes() {
    let control = passes(CONTROL);
    let deposits = deposit_passes(&control);
    assert!(!deposits.is_empty(), "the control renders its particles");

    for pass in &deposits {
        assert_eq!(
            deposit_lanes(pass),
            vec![
                "rgbaTex=global_rgba_node_1".to_owned(),
                "xyzTex=global_xyz_node_1".to_owned(),
            ],
            "the control deposit reads the emitter's own state"
        );
    }
    assert_eq!(blend_input(&control), "node_1_out");
}
