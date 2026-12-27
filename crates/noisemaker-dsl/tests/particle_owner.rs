//! A labelled emitter keeps its particle state bound to the render passes that
//! follow it in the chain: the `pointsEmit` pass writes `outXYZ`/`outVel` into
//! the id-scoped `global_xyz`/`global_vel` textures, and the later `life` agent
//! reads those same textures through its `xyzTex`/`velTex` inputs.

use noisemaker_dsl::Registry;
use noisemaker_dsl::Value;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

const SRC: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit(_id: \"emit\")
  .life()
  .pointsRender()
  .write(o0)
render(o0)
";

const EMITTER_STATE: &str = "id_emit@render.pointsEmit";

/// The passes of `func` (a `pointsEmit` step expands to `init` + `passthrough`,
/// so the effect is matched on `effectFunc`, not on a pass name).
fn passes_of<'a>(passes: &'a [Value], func: &str) -> Vec<&'a Value> {
    let found: Vec<&Value> = passes
        .iter()
        .filter(|pass| pass.get("effectFunc").as_str() == Some(func))
        .collect();
    assert!(!found.is_empty(), "the graph has {func} passes");
    found
}

/// The pass of `func` named `name`.
fn named_pass<'a>(passes: &[&'a Value], func: &str, name: &str) -> &'a Value {
    passes
        .iter()
        .copied()
        .find(|pass| pass.get("name").as_str() == Some(name))
        .unwrap_or_else(|| panic!("a {func} pass named {name}"))
}

fn input<'a>(pass: &'a Value, name: &str) -> &'a str {
    pass.get("inputs")
        .get(name)
        .as_str()
        .unwrap_or_else(|| panic!("the pass binds input {name}"))
}

fn output(pass: &Value, name: &str) -> String {
    pass.get("outputs")
        .get(name)
        .as_str()
        .unwrap_or_else(|| panic!("the pass writes output {name}"))
        .to_owned()
}

#[test]
fn labelled_emitter_stays_bound_to_following_render_passes() {
    let registry = Registry::with_catalog();
    let graph = compile_graph(SRC, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("{}\n{}", SRC, noisemaker_dsl::compiler::format_error(&err)));
    let passes = graph
        .get("passes")
        .as_array()
        .expect("the compiled graph has passes");

    let emit_passes = passes_of(passes, "pointsEmit");
    let xyz_tex = output(emit_passes[0], "outXYZ");
    let vel_tex = output(emit_passes[0], "outVel");
    assert_eq!(xyz_tex, format!("global_xyz_{EMITTER_STATE}"));
    assert_eq!(vel_tex, format!("global_vel_{EMITTER_STATE}"));

    let life = passes_of(passes, "life");
    let agent = named_pass(&life, "life", "agent");
    assert_eq!(
        input(agent, "xyzTex"),
        xyz_tex,
        "the life agent reads the emitter's xyz state"
    );
    assert_eq!(
        input(agent, "velTex"),
        vel_tex,
        "the life agent reads the emitter's vel state"
    );
}
