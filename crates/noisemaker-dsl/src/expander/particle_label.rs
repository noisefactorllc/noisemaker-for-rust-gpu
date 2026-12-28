//! A labelled `pointsEmit` keeps its id-scoped particle state keys through the
//! modifiers that follow it and through `pointsRender`, while an unlabelled
//! emitter uses its positional key and two labels stay independent.

use crate::Registry;
use crate::Value;
use crate::compiler::{CompileOptions, compile_graph};

const HERO_CHAIN: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit(_id: \"hero\")
  .life()
  .attractor()
  .pointsRender()
  .write(o0)
render(o0)
";

const UNLABELLED_CHAIN: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit()
  .life()
  .attractor()
  .pointsRender()
  .write(o0)
render(o0)
";

const TWO_LABELS: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit(_id: \"hero\")
  .life()
  .pointsRender()
  .write(o0)
noise()
  .pointsEmit(_id: \"extra\")
  .life()
  .pointsRender()
  .write(o1)
render(o0)
";

fn graph_of(src: &str) -> Value {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("{}\n{}", src, crate::compiler::format_error(&err)))
}

fn passes<'a>(graph: &'a Value, func: &str) -> Vec<&'a Value> {
    let found: Vec<&Value> = graph
        .get("passes")
        .as_array()
        .expect("the graph has passes")
        .iter()
        .filter(|pass| pass.get("effectFunc").as_str() == Some(func))
        .collect();
    assert!(!found.is_empty(), "the graph has {func} passes");
    found
}

fn named<'a>(found: &[&'a Value], func: &str, name: &str) -> &'a Value {
    found
        .iter()
        .copied()
        .find(|pass| pass.get("name").as_str() == Some(name))
        .unwrap_or_else(|| panic!("a {func} pass named {name}"))
}

fn out(pass: &Value, name: &str) -> String {
    pass.get("outputs")
        .get(name)
        .as_str()
        .unwrap_or_else(|| panic!("the pass writes output {name}"))
        .to_owned()
}

fn inp<'a>(pass: &'a Value, name: &str) -> &'a str {
    pass.get("inputs")
        .get(name)
        .as_str()
        .unwrap_or_else(|| panic!("the pass binds input {name}"))
}

fn owner_key<'a>(graph: &'a Value, step: &str, resource: &str) -> &'a str {
    graph
        .get("stepStateKeys")
        .get(step)
        .get("shared")
        .get(resource)
        .get("key")
        .as_str()
        .unwrap_or_else(|| panic!("step {step} records a key for {resource}"))
}

#[test]
fn labelled_points_emit_hero_survives_life_attractor_and_render() {
    const KEY: &str = "id_hero@render.pointsEmit";
    let graph = graph_of(HERO_CHAIN);

    let emit = passes(&graph, "pointsEmit");
    let init = named(&emit, "pointsEmit", "init");
    assert_eq!(out(init, "outXYZ"), format!("global_xyz_{KEY}"));
    assert_eq!(out(init, "outVel"), format!("global_vel_{KEY}"));
    assert_eq!(out(init, "outRGBA"), format!("global_rgba_{KEY}"));
    assert_eq!(init.get("stateId").as_str(), Some(KEY));

    let element = graph.get("elementKeys").get("hero");
    assert_eq!(element.get("key").as_str(), Some(KEY));
    assert_eq!(
        element.get("state").get("global_xyz").as_str(),
        Some("global_xyz_id_hero@render.pointsEmit")
    );

    // Each inserted modifier reads and rewrites the emitter's textures.
    for (func, name) in [("life", "agent"), ("attractor", "agent")] {
        let pass = named(&passes(&graph, func), func, name);
        assert_eq!(inp(pass, "xyzTex"), format!("global_xyz_{KEY}"), "{func}");
        assert_eq!(inp(pass, "velTex"), format!("global_vel_{KEY}"), "{func}");
        assert_eq!(inp(pass, "rgbaTex"), format!("global_rgba_{KEY}"), "{func}");
        assert_eq!(out(pass, "outXYZ"), format!("global_xyz_{KEY}"), "{func}");
        assert_eq!(out(pass, "outRGBA"), format!("global_rgba_{KEY}"), "{func}");
    }

    // The render deposits from the same state.
    let render = passes(&graph, "pointsRender");
    let deposits: Vec<&Value> = render
        .iter()
        .copied()
        .filter(|pass| {
            pass.get("name")
                .as_str()
                .is_some_and(|n| n.starts_with("deposit"))
        })
        .collect();
    assert_eq!(deposits.len(), 3);
    for deposit in &deposits {
        assert_eq!(inp(deposit, "xyzTex"), format!("global_xyz_{KEY}"));
        assert_eq!(inp(deposit, "rgbaTex"), format!("global_rgba_{KEY}"));
    }

    // The owner record for every step points back at the label.
    for (step, resource, role, op) in [
        ("2", "global_xyz", "reader-writer", "points.life"),
        ("2", "global_rgba", "reader-writer", "points.life"),
        ("3", "global_xyz", "reader-writer", "points.attractor"),
        ("3", "global_vel", "reader-writer", "points.attractor"),
        ("4", "global_xyz", "reader", "render.pointsRender"),
        ("4", "global_rgba", "reader", "render.pointsRender"),
    ] {
        assert_eq!(
            owner_key(&graph, step, resource),
            format!("{resource}_{KEY}")
        );
        let entry = graph
            .get("stepStateKeys")
            .get(step)
            .get("shared")
            .get(resource);
        assert_eq!(
            entry.get("role").as_str(),
            Some(role),
            "step {step} {resource}"
        );
        assert_eq!(entry.get("op").as_str(), Some(op), "step {step} {resource}");
        assert_eq!(entry.get("ownerIdentity").as_str(), Some("hero"));
        assert_eq!(entry.get("ownerKey").as_str(), Some(KEY));
    }
}

#[test]
fn labelled_points_emit_unlabelled_shifts_to_positional_key() {
    let graph = graph_of(UNLABELLED_CHAIN);
    assert!(graph.get("elementKeys").is_nullish());

    let init = named(&passes(&graph, "pointsEmit"), "pointsEmit", "init");
    assert_eq!(out(init, "outXYZ"), "global_xyz_node_1");
    assert!(init.get("stateId").is_undefined());

    let agent = named(&passes(&graph, "life"), "life", "agent");
    assert_eq!(inp(agent, "xyzTex"), "global_xyz_node_1");
    assert_eq!(inp(agent, "velTex"), "global_vel_node_1");
    let agent = named(&passes(&graph, "attractor"), "attractor", "agent");
    assert_eq!(inp(agent, "xyzTex"), "global_xyz_node_1");
    assert_eq!(owner_key(&graph, "4", "global_xyz"), "global_xyz_node_1");
    assert!(
        graph
            .get("stepStateKeys")
            .get("4")
            .get("shared")
            .get("global_xyz")
            .get("ownerIdentity")
            .is_null()
    );
}

#[test]
fn labelled_points_emit_second_label_stays_independent() {
    let graph = graph_of(TWO_LABELS);
    let keys = graph.get("elementKeys");
    assert_eq!(
        keys.get("hero").get("key").as_str(),
        Some("id_hero@render.pointsEmit")
    );
    assert_eq!(
        keys.get("extra").get("key").as_str(),
        Some("id_extra@render.pointsEmit")
    );
    // Step 6 is the second emitter, step 7 its life, step 8 its render.
    assert_eq!(
        owner_key(&graph, "7", "global_xyz"),
        "global_xyz_id_extra@render.pointsEmit"
    );
    assert_eq!(
        owner_key(&graph, "8", "global_xyz"),
        "global_xyz_id_extra@render.pointsEmit"
    );
    // The first chain is untouched by the second label.
    assert_eq!(
        owner_key(&graph, "2", "global_xyz"),
        "global_xyz_id_hero@render.pointsEmit"
    );
    assert_eq!(
        graph
            .get("stepStateKeys")
            .get("7")
            .get("shared")
            .get("global_xyz")
            .get("ownerIdentity")
            .as_str(),
        Some("extra")
    );
    // Both emitters keep separate init passes and separate trails.
    let inits: Vec<&Value> = passes(&graph, "pointsEmit")
        .into_iter()
        .filter(|p| p.get("name").as_str() == Some("init"))
        .collect();
    assert_eq!(inits.len(), 2);
    let mut xyz: Vec<String> = inits.iter().map(|p| out(p, "outXYZ")).collect();
    xyz.sort();
    assert_eq!(
        xyz,
        vec![
            "global_xyz_id_extra@render.pointsEmit".to_owned(),
            "global_xyz_id_hero@render.pointsEmit".to_owned()
        ]
    );
}
