//! GAP-064: a partial call saved after the callee is rebound, then handed to
//! `blendMode(blendTex:)`, must bind the saved call's own texture.
//!
//! With `let a = noise().noise()`, `let c = a()`, `let a = noise`, the saved
//! call `c` names the effect `a` named when `c` was declared, so
//! `blendMode(blendTex: c)` wires the noise drawn by the saved call, not a
//! fresh `noise()` at the use site. The control copies the same call into
//! `let t = c` and blends with `blendTex: t`.
//!
//! Expected seeds are derived from `draws::` rather than pinned by hand, and
//! the value the wrong scope would draw is excluded.

use crate::Registry;
use crate::Value;
use crate::compiler::{CompileOptions, compile_graph, format_error};
use crate::draws::{draw_u32, rand_int_from};

/// Saved partial call handed to `blendTex:` after the callee is rebound.
const PARTIAL: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
let a = noise\n\
let d = blendMode(blendTex: c)\n\
solid().d().write(o0)\n\
render(o0)\n";

/// The same saved call copied into `let t` and used directly: the control.
const CONTROL: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
let a = noise\n\
let t = c\n\
solid().blendMode(blendTex: t).write(o0)\n\
render(o0)\n";

/// The draw the saved call `c` owns: `drawU32(7, key)` -> `randIntFrom(1, 100)`.
fn saved_seed(key: &str) -> f64 {
    rand_int_from(draw_u32(7, key), 1, 100) as f64
}

#[derive(Debug, PartialEq)]
struct Step {
    effect: String,
    seed: Option<f64>,
    inputs: Vec<(String, String)>,
    outputs: Vec<(String, String)>,
}

fn pairs(value: &Value) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = value
        .as_object()
        .map(|map| {
            map.iter()
                .map(|(key, value)| {
                    (
                        key.clone(),
                        value.as_str().map(str::to_owned).unwrap_or_default(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

fn steps(src: &str) -> Vec<Step> {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{}", format_error(&err)));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .map(|pass| Step {
            effect: pass.get("effectKey").as_str().unwrap_or("write").to_owned(),
            seed: pass.get("uniforms").get("seed").as_f64(),
            inputs: pairs(pass.get("inputs")),
            outputs: pairs(pass.get("outputs")),
        })
        .collect()
}

fn binding<'a>(step: &'a Step, name: &str) -> &'a str {
    step.inputs
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
        .unwrap_or_else(|| panic!("{} has no {name} binding: {step:?}", step.effect))
}

fn frag<'a>(step: &'a Step, src: &str) -> &'a str {
    let key = if step.outputs.iter().any(|(name, _)| name == "color") {
        "color"
    } else {
        "fragColor"
    };
    step.outputs
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_str())
        .unwrap_or_else(|| panic!("no output for {}: {step:?} in\n{src}", step.effect))
}

/// The saved call kept in `d` still compiles and draws the saved texture.
#[test]
fn gap064_partial_call_saved_in_d_feeds_blend_tex() {
    let graph = steps(PARTIAL);
    assert_eq!(
        graph.iter().map(|s| s.effect.as_str()).collect::<Vec<_>>(),
        vec!["synth.solid", "synth.noise", "mixer.blendMode", "write"],
        "steps for:\n{PARTIAL}"
    );
    let (solid, saved, blend, write) = (&graph[0], &graph[1], &graph[2], &graph[3]);

    // The saved call draws once under the let that declared it, `let:c`, with
    // the callee element key `a_1` of the call `a()`:
    // "let:c/synth.noise@a_1/seed/inherit".
    assert_eq!(saved.effect, "synth.noise", "saved callee: {PARTIAL}");
    let declaring = "let:c/synth.noise@a_1/seed/inherit";
    assert_eq!(
        saved.seed,
        Some(saved_seed(declaring)),
        "saved call must draw under {declaring}: {saved:?}"
    );
    // The chain head's element key (`noise_1`) would draw a different value.
    assert_ne!(
        saved.seed,
        Some(saved_seed("let:c/synth.noise@noise_1/seed/inherit")),
        "saved call must not draw under the chain head's key: {saved:?}"
    );

    // blendTex reads the saved producer; the chain head comes in as inputTex.
    assert_eq!(binding(blend, "tex"), frag(saved, PARTIAL));
    assert_eq!(binding(blend, "inputTex"), frag(solid, PARTIAL));
    assert_ne!(
        frag(saved, PARTIAL),
        frag(solid, PARTIAL),
        "blend must wire two distinct producers: {blend:?}"
    );
    assert_eq!(blend.inputs.len(), 2, "blend inputs: {:?}", blend.inputs);
    assert_eq!(blend.seed, saved.seed, "blend inherits the saved draw");
    assert_eq!(
        write.inputs,
        vec![("src".to_owned(), frag(blend, PARTIAL).to_owned())]
    );
    assert_eq!(
        write.outputs,
        vec![("color".to_owned(), "global_o0".to_owned())]
    );
}

/// The direct `let t = c` control pins the same bindings and seeds as `d`.
#[test]
fn gap064_partial_direct_control_matches_the_saved_call() {
    let partial = steps(PARTIAL);
    let control = steps(CONTROL);
    assert_eq!(
        control
            .iter()
            .map(|s| s.effect.as_str())
            .collect::<Vec<_>>(),
        vec!["synth.solid", "synth.noise", "mixer.blendMode", "write"],
        "steps for:\n{CONTROL}"
    );

    // The control's saved noise is the very texture its blend reads, and it
    // keeps the declaring `let:c` draw rather than the copy's `let:t`.
    let control_saved = &control[1];
    let control_blend = &control[2];
    assert_eq!(binding(control_blend, "tex"), frag(control_saved, CONTROL));
    assert_eq!(
        binding(control_blend, "inputTex"),
        frag(&control[0], CONTROL)
    );
    assert_eq!(
        control_saved.seed,
        Some(saved_seed("let:c/synth.noise@a_1/seed/inherit")),
        "control keeps the declaring let's draw: {control_saved:?}"
    );
    assert_ne!(
        control_saved.seed,
        Some(saved_seed("let:t/synth.noise@a_1/seed/inherit")),
        "the `let t = c` copy must not re-key the draw: {control_saved:?}"
    );

    // `d` and the direct control must compile to the same wiring and seeds.
    assert_eq!(
        partial, control,
        "saved `d` and the direct `let t = c` control must match"
    );
}
