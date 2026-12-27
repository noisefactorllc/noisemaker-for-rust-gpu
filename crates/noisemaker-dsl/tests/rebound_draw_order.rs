//! Reusing a call does not advance an unrelated draw.
//!
//! Base program (pinned pre.24 semantics): `let a = noise().noise()` declares
//! two noises under `let:a`, `let c = a()` captures the call, `let a = noise`
//! rebinds the name and `let d = c` copies the value. A fresh `noise()` blended
//! with `blendTex: d` must then draw exactly two seeds, in emission order: 61
//! for the chain head and 32 for the texture argument. Neither value absorbs a
//! draw taken by the reused `d`.

use noisemaker_dsl::Registry;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

const BASE: &str =
    "search synth, mixer\nseed 7\nlet a = noise().noise()\nlet c = a()\nlet a = noise\nlet d = c\n";

/// A pass flattened to the fields these regressions are about.
#[derive(Debug)]
struct Pass {
    effect: String,
    seed: Option<f64>,
    inputs: Vec<(String, String)>,
    outputs: Vec<(String, String)>,
}

fn binding(pairs: &[(String, String)], name: &str) -> String {
    pairs
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.clone())
        .unwrap_or_else(|| panic!("no {name} binding in {pairs:?}"))
}

fn passes(src: &str) -> Vec<Pass> {
    let reg = Registry::with_catalog();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .map(|pass| {
            let bindings = |field: &str| -> Vec<(String, String)> {
                pass.get(field)
                    .as_object()
                    .map(|map| {
                        map.iter()
                            .filter_map(|(key, value)| {
                                value.as_str().map(|value| (key.clone(), value.to_owned()))
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            };
            Pass {
                // The trailing blit carries no `effectKey`; spell it "write".
                effect: pass
                    .get("effectKey")
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| "write".to_owned()),
                seed: pass.get("uniforms").get("seed").as_f64(),
                inputs: bindings("inputs"),
                outputs: bindings("outputs"),
            }
        })
        .collect()
}

fn noises(passes: &[Pass]) -> Vec<&Pass> {
    passes
        .iter()
        .filter(|pass| pass.effect == "synth.noise")
        .collect()
}

fn noise_seeds(passes: &[Pass]) -> Vec<f64> {
    noises(passes)
        .iter()
        .map(|pass| {
            pass.seed
                .unwrap_or_else(|| panic!("synth.noise pass without a numeric seed: {pass:?}"))
        })
        .collect()
}

#[test]
fn blend_texture_argument_takes_only_its_own_draw() {
    let src = format!("{BASE}noise().blendMode(blendTex: d).write(o0)\nrender(o0)\n");
    let passes = passes(&src);

    // Two noises only: the chain head, then the `blendTex` argument.
    assert_eq!(
        noise_seeds(&passes),
        vec![61.0, 32.0],
        "chain head then texture argument, in emission order\nfor:\n{src}"
    );

    // Emission order is confirmed through the blend's inputs, which name the
    // noises' outputs, so the seeds are tied to their sources, not just sorted.
    let blend = passes
        .iter()
        .find(|pass| pass.effect == "mixer.blendMode")
        .unwrap_or_else(|| panic!("no blend pass: {passes:?}"));
    let head = binding(&blend.inputs, "inputTex");
    let tex = binding(&blend.inputs, "tex");
    assert_ne!(head, tex, "the two blend inputs must be distinct passes");
    assert_eq!(
        head,
        binding(&noises(&passes)[0].outputs, "fragColor"),
        "61 is the chain head (inputTex)\nfor:\n{src}"
    );
    assert_eq!(
        tex,
        binding(&noises(&passes)[1].outputs, "fragColor"),
        "32 is the blendTex argument (tex)\nfor:\n{src}"
    );

    // The reused value emitted no pass of its own: one write, painting the blend.
    let writes: Vec<&Pass> = passes
        .iter()
        .filter(|pass| pass.effect == "write")
        .collect();
    assert_eq!(writes.len(), 1, "passes: {passes:?}");
    assert_eq!(
        binding(&writes[0].inputs, "src"),
        binding(&blend.outputs, "fragColor"),
        "the single write must paint the blend"
    );
    assert_eq!(binding(&writes[0].outputs, "color"), "global_o0");
}

#[test]
fn a_redeclaration_shadows_the_reused_call() {
    // `let d = noise()` after the base declares a new element, so `d()` emits
    // that second declaration (`d#2`, seed 50) rather than the copied `c` call.
    let tail = "let d = noise()\nd().write(o0)\nrender(o0)\n";
    let src = format!("{BASE}{tail}");
    assert_eq!(
        noise_seeds(&passes(&src)),
        vec![50.0],
        "d#2 draws under the redeclared let:d\nfor:\n{src}"
    );
}

#[test]
fn element_id_draws_on_the_reused_call() {
    // Calling the copied value with an `_id` draws once, under that element:
    // 97, which no key re-joined from the using `let` yields (its keys give
    // 22/32/42/44/54/59/77), so the draw stays with `let:d`.
    let src = format!("{BASE}d(_id: \"z\").write(o0)\nrender(o0)\n");
    let passes = passes(&src);
    assert_eq!(
        noise_seeds(&passes),
        vec![97.0],
        "the _id draw belongs to the element\nfor:\n{src}"
    );
    assert_eq!(
        passes.iter().filter(|pass| pass.effect == "write").count(),
        1,
        "passes: {passes:?}"
    );
}
