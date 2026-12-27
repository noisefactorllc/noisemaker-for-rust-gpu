//! A texture argument saved at declaration time keeps the declaration's
//! options and callee through GPU graph expansion.
//!
//! `let c = noise(octaves: 3)` then `let a = blendMode(blendTex: c())`: the
//! `blendTex:` argument was written while `c` still held the first `noise`, so
//! the producer bound to `tex` must be that synth/noise with seed 83 and
//! octaves 3 — not the `noise(octaves: 5)` rebound afterwards. Rebinding the
//! callee (`let n = noise` ... `let n = perlin`) must likewise leave `a`
//! pointing at `noise`.
//!
//! Seeds come from `seed 7`, whose first draw is 83. Every step is inspected
//! field by field; there are no whole-graph snapshots.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph, format_error};
use noisemaker_dsl::{Registry, Value};

/// Declares `noise(octaves: 3)`, saves it into the blend, then rebinds `c`.
const SOURCE: &str = "search synth, mixer\nseed 7\nlet c = noise(octaves: 3)\nlet a = blendMode(blendTex: c())\nlet c = noise(octaves: 5)\nsolid().a().write(o0)\nrender(o0)\n";

/// Control: the same program with `octaves: 5` bound before `a` is saved.
const CONTROL: &str = "search synth, mixer\nseed 7\nlet c = noise(octaves: 5)\nlet a = blendMode(blendTex: c())\nsolid().a().write(o0)\nrender(o0)\n";

/// Rebinds the bare callee name from `noise` to `perlin` after saving `a`.
const REBOUND_CALLEE: &str = "search synth, mixer\nseed 7\nlet n = noise\nlet a = blendMode(blendTex: n())\nlet n = perlin\nsolid().a().write(o0)\nrender(o0)\n";

/// The saved call carries `octaves: 3`, then the bare callee `a` is rebound
/// to `noise` before the blend is written.
const REBOUND_ARGUMENT: &str = "search synth, mixer\nseed 7\nlet a = noise().noise()\nlet c = a(octaves: 3)\nlet a = noise\nnoise().blendMode(blendTex: c).write(o0)\nrender(o0)\n";

/// The same shape with `a` rebound to `perlin` and no options on the call.
const REBOUND_ARGUMENT_PERLIN: &str = "search synth, mixer\nseed 7\nlet a = noise().noise()\nlet c = a()\nlet a = perlin\nnoise().blendMode(blendTex: c).write(o0)\nrender(o0)\n";

/// `octaves: 3` saved with no rebind: `a` names a chain, not an effect.
const UNREBOUND_ARGUMENT: &str = "search synth, mixer\nseed 7\nlet a = noise().noise()\nlet c = a(octaves: 3)\nnoise().blendMode(blendTex: c).write(o0)\nrender(o0)\n";

/// The bare saved call with no rebind at all.
const UNREBOUND_CALLEE: &str = "search synth, mixer\nseed 7\nlet a = noise().noise()\nlet c = a()\nnoise().blendMode(blendTex: c).write(o0)\nrender(o0)\n";

/// One compiled pass, flattened to the fields these regressions are about.
#[derive(Debug, PartialEq)]
struct Step {
    effect: String,
    seed: Option<f64>,
    octaves: Option<f64>,
    inputs: Vec<(String, String)>,
    outputs: Vec<(String, String)>,
}

fn text(value: &Value) -> String {
    value.as_str().map(str::to_owned).unwrap_or_default()
}

fn pairs(value: &Value) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = value
        .as_object()
        .map(|map| {
            map.iter()
                .map(|(key, value)| (key.clone(), text(value)))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

fn binding<'a>(step: &'a Step, name: &str) -> &'a str {
    step.inputs
        .iter()
        .chain(step.outputs.iter())
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
        .unwrap_or_else(|| panic!("{} has no {name} binding: {step:?}", step.effect))
}

/// Compile with a registry built inline, then flatten every emitted pass.
fn steps(src: &str) -> Vec<Step> {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .map(|pass| {
            let uniforms = pass.get("uniforms");
            Step {
                // The final blit is a `render` pass: it carries `program`/`type`
                // instead of an `effectKey`, so spell it "write".
                effect: pass.get("effectKey").as_str().unwrap_or("write").to_owned(),
                seed: uniforms.get("seed").as_f64(),
                octaves: uniforms.get("octaves").as_f64(),
                inputs: pairs(pass.get("inputs")),
                outputs: pairs(pass.get("outputs")),
            }
        })
        .collect()
}

/// The single `synth.noise` pass: the only noise the outer chain reaches.
fn only_noise<'a>(steps: &'a [Step], src: &str) -> &'a Step {
    let noises: Vec<&Step> = steps
        .iter()
        .filter(|step| step.effect == "synth.noise")
        .collect();
    assert_eq!(
        noises.len(),
        1,
        "expected one noise for:\n{src}\ngot {noises:?}"
    );
    noises[0]
}

#[test]
fn saved_texture_argument_keeps_declaration_time_octaves_and_callee() {
    let steps = steps(SOURCE);
    let shape: Vec<(&str, &str)> = steps
        .iter()
        .map(|step| {
            let key = if step.outputs.iter().any(|(name, _)| name == "color") {
                "color"
            } else {
                "fragColor"
            };
            (step.effect.as_str(), binding(step, key))
        })
        .collect();
    assert_eq!(
        shape,
        vec![
            ("synth.solid", "node_0_out"),
            ("synth.noise", "node_1_out"),
            ("mixer.blendMode", "node_2_out"),
            ("write", "global_o0"),
        ],
        "steps for:\n{SOURCE}"
    );

    let (solid, noise, blend, write) = (&steps[0], &steps[1], &steps[2], &steps[3]);

    // The producer behind `blendTex:` is the noise captured at the `let c`
    // declaration: seed 83 (the first draw of `seed 7`) and its octaves 3,
    // not the later `noise(octaves: 5)` rebinding (which draws seed 22).
    assert_eq!(noise.seed, Some(83.0), "declaration-time seed: {SOURCE}");
    assert_eq!(
        noise.octaves,
        Some(3.0),
        "declaration-time octaves: {SOURCE}"
    );
    assert_eq!(
        binding(blend, "tex"),
        binding(noise, "fragColor"),
        "the blendTex argument must bind the saved noise"
    );
    // The chain head `solid()` is the blend's primary input.
    assert_eq!(
        binding(blend, "inputTex"),
        binding(solid, "color"),
        "solid() must be the blend's primary input"
    );
    assert_eq!(blend.inputs.len(), 2, "blend inputs: {:?}", blend.inputs);
    assert_eq!(
        blend.seed,
        Some(83.0),
        "the blend copies its declaration's options: {SOURCE}"
    );

    // `solid().a().write(o0)` paints the blend, and render(o0) blits o0.
    assert_eq!(
        write.inputs,
        vec![("src".to_owned(), binding(blend, "fragColor").to_owned())]
    );
    assert_eq!(
        write.outputs,
        vec![("color".to_owned(), "global_o0".to_owned())]
    );
}

#[test]
fn saving_the_same_callee_with_octaves_five_changes_only_the_saved_option() {
    let control = steps(CONTROL);
    let saved = steps(SOURCE);

    let control_noise = only_noise(&control, CONTROL);
    let saved_noise = only_noise(&saved, SOURCE);

    // Same callee and same first draw of `seed 7`; the options differ because
    // the control declared them before saving.
    assert_eq!(control_noise.seed, Some(83.0), "control seed: {CONTROL}");
    assert_eq!(
        control_noise.octaves,
        Some(5.0),
        "control octaves: {CONTROL}"
    );
    assert_eq!(control_noise.effect, saved_noise.effect);
    assert_eq!(control_noise.seed, saved_noise.seed);
    assert_ne!(
        control_noise.octaves, saved_noise.octaves,
        "the control must show octaves 5 while the rebinding case keeps 3"
    );

    // The blend binds the control's own noise, exactly as in the main program.
    let control_blend = control
        .iter()
        .find(|step| step.effect == "mixer.blendMode")
        .expect("control blend pass");
    assert_eq!(
        binding(control_blend, "tex"),
        binding(control_noise, "fragColor")
    );
    assert_eq!(control_blend.seed, Some(83.0));
    assert_eq!(control_blend.octaves, Some(5.0));
}

#[test]
fn rebinding_the_bare_callee_to_perlin_keeps_the_saved_noise() {
    let rebound = steps(REBOUND_CALLEE);
    let noise = only_noise(&rebound, REBOUND_CALLEE);

    // `n()` was written while `n` still named `noise`, so the producer is
    // synth.noise with the first draw of `seed 7` — never `perlin`.
    assert_eq!(noise.effect, "synth.noise", "callee: {REBOUND_CALLEE}");
    assert_eq!(noise.seed, Some(61.0), "noise seed: {REBOUND_CALLEE}");
    // `noise` was declared without arguments, so its registered default stands.
    assert_eq!(noise.octaves, Some(2.0), "noise octaves: {REBOUND_CALLEE}");

    let blend = rebound
        .iter()
        .find(|step| step.effect == "mixer.blendMode")
        .expect("blend pass");
    assert_eq!(binding(blend, "tex"), binding(noise, "fragColor"));
    assert_eq!(blend.seed, Some(61.0));
    assert_eq!(blend.octaves, Some(2.0));
}

#[test]
fn the_rebinding_of_the_callee_emits_no_pass_of_its_own() {
    // `let n = perlin` runs after `a` is saved and `n` is never called again,
    // so `perlin` contributes no pass: the only effect steps are the chain.
    let rebound = steps(REBOUND_CALLEE);
    let effects: Vec<&str> = rebound
        .iter()
        .map(|step| step.effect.as_str())
        .filter(|effect| *effect != "write")
        .collect();
    assert_eq!(
        effects,
        vec!["synth.solid", "synth.noise", "mixer.blendMode"],
        "steps for:\n{REBOUND_CALLEE}"
    );
    assert!(
        rebound.iter().all(|step| step.effect != "synth.perlin"),
        "the later `let n = perlin` must not reach the saved blend: {rebound:?}"
    );
}

/// The saved call keeps `octaves: 3` through the rebind of `a` to `noise`:
/// the producer is the second draw of `seed 7` (32) with octaves 3, and the
/// chain head `noise()` before the blend draws 61.
#[test]
fn rebinding_the_callee_keeps_the_saved_arguments_options() {
    let rebound = steps(REBOUND_ARGUMENT);
    let effects: Vec<&str> = rebound.iter().map(|step| step.effect.as_str()).collect();
    assert_eq!(
        effects,
        vec!["synth.noise", "synth.noise", "mixer.blendMode", "write"],
        "steps for:\n{REBOUND_ARGUMENT}"
    );
    let (outer, saved, blend, write) = (&rebound[0], &rebound[1], &rebound[2], &rebound[3]);

    assert_eq!(
        outer.seed,
        Some(61.0),
        "chain noise seed: {REBOUND_ARGUMENT}"
    );
    assert_eq!(
        saved.effect, "synth.noise",
        "saved callee: {REBOUND_ARGUMENT}"
    );
    assert_eq!(
        saved.seed,
        Some(32.0),
        "saved callee seed: {REBOUND_ARGUMENT}"
    );
    assert_eq!(
        saved.octaves,
        Some(3.0),
        "the saved call's own argument must survive the rebind: {REBOUND_ARGUMENT}"
    );

    // The blend reads the saved producer through `tex` and the chain head
    // through `inputTex` — the two real passes above, not one shared copy.
    assert_eq!(binding(blend, "tex"), binding(saved, "fragColor"));
    assert_eq!(binding(blend, "inputTex"), binding(outer, "fragColor"));
    assert_ne!(
        binding(blend, "tex"),
        binding(blend, "inputTex"),
        "the blend must wire two distinct producers: {blend:?}"
    );
    assert_eq!(blend.seed, Some(32.0), "blend inherits the saved draw");
    assert_eq!(blend.octaves, Some(3.0), "blend inherits octaves 3");
    assert_eq!(blend.inputs.len(), 2, "blend inputs: {:?}", blend.inputs);
    assert_eq!(
        write.inputs,
        vec![("src".to_owned(), binding(blend, "fragColor").to_owned())]
    );
    assert_eq!(
        write.outputs,
        vec![("color".to_owned(), "global_o0".to_owned())]
    );
}

/// The same shape rebound to `perlin`: the saved bare call becomes a
/// `synth.perlin` producer with seed 43, and the chain noise still draws 61.
#[test]
fn rebinding_the_callee_to_perlin_makes_the_saved_call_perlin() {
    let rebound = steps(REBOUND_ARGUMENT_PERLIN);
    let effects: Vec<&str> = rebound.iter().map(|step| step.effect.as_str()).collect();
    assert_eq!(
        effects,
        vec!["synth.noise", "synth.perlin", "mixer.blendMode", "write"],
        "steps for:\n{REBOUND_ARGUMENT_PERLIN}"
    );
    let (outer, saved, blend, write) = (&rebound[0], &rebound[1], &rebound[2], &rebound[3]);

    assert_eq!(
        outer.effect, "synth.noise",
        "chain head: {REBOUND_ARGUMENT_PERLIN}"
    );
    assert_eq!(
        outer.seed,
        Some(61.0),
        "chain noise seed: {REBOUND_ARGUMENT_PERLIN}"
    );
    assert_eq!(
        saved.effect, "synth.perlin",
        "saved callee: {REBOUND_ARGUMENT_PERLIN}"
    );
    assert_eq!(
        saved.seed,
        Some(43.0),
        "perlin's own draw after the noise: {REBOUND_ARGUMENT_PERLIN}"
    );

    assert_eq!(binding(blend, "tex"), binding(saved, "color"));
    assert_eq!(binding(blend, "inputTex"), binding(outer, "fragColor"));
    assert_ne!(
        binding(blend, "tex"),
        binding(blend, "inputTex"),
        "the blend must wire two distinct producers: {blend:?}"
    );
    assert_eq!(blend.seed, Some(43.0), "blend inherits the perlin draw");
    assert_eq!(blend.inputs.len(), 2, "blend inputs: {:?}", blend.inputs);
    assert_eq!(
        write.inputs,
        vec![("src".to_owned(), binding(blend, "fragColor").to_owned())]
    );
}

/// Without the rebind `a` still names a chain, so both saved-call programs are
/// refused with the pinned diagnostic and emit no graph at all.
#[test]
fn saved_calls_are_refused_without_the_rebind() {
    for src in [UNREBOUND_ARGUMENT, UNREBOUND_CALLEE] {
        let registry = Registry::with_catalog();
        let err = compile_graph(src, &registry, &CompileOptions::default())
            .err()
            .unwrap_or_else(|| panic!("expected a refusal for:\n{src}"));
        let rendered = format_error(&err);
        assert!(
            rendered.contains("Unknown effect: 'a'"),
            "refusal for:\n{src}\nwas {rendered}"
        );
    }
}
