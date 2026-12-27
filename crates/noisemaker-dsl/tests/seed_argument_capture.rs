//! A `let` captured as a texture argument keeps the declaration in force at the
//! capture site: in `let c = blendMode(blendTex: c())` the argument binds the
//! *first* `noise()`, the one `let c` declared, and the rebinding must not
//! re-point it at the blend. The graph spells the `blendTex:` argument `tex`,
//! alongside the chain-head `inputTex`.
//!
//! Seeds are asserted on `synth.noise` steps only. `seed 7` yields the noise
//! seeds `22, 83, 61` in that order, which also proves the blend consumed
//! nothing from the seeded sequence: had it drawn a seed, the following noises
//! would have shifted off that sequence.

use noisemaker_dsl::Registry;
use noisemaker_dsl::Value;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

const SOURCE: &str = "search synth, mixer\nseed 7\nlet c = noise()\nlet c = blendMode(blendTex: c())\nnoise().c().noise().write(o0)\nrender(o0)\n";

/// The same program with the second `let` named `d` and called as `d()`.
fn renamed() -> String {
    SOURCE
        .replacen("let c = blendMode", "let d = blendMode", 1)
        .replacen("noise().c().noise()", "noise().d().noise()", 1)
}

/// One compiled step, flattened to the fields this regression is about.
#[derive(Debug, PartialEq)]
struct Step {
    effect: String,
    seed: Option<f64>,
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

fn steps(src: &str) -> Vec<Step> {
    let reg = Registry::with_catalog();
    let graph = compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .map(|pass| Step {
            // The final blit carries no `effectKey`; the test spells it "write".
            effect: pass.get("effectKey").as_str().unwrap_or("write").to_owned(),
            seed: pass.get("uniforms").get("seed").as_f64(),
            inputs: pairs(&pass.get("inputs")),
            outputs: pairs(&pass.get("outputs")),
        })
        .collect()
}

#[test]
fn nested_texture_argument_resolves_to_the_first_noise() {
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
            ("synth.noise", "node_0_out"),
            ("synth.noise", "node_1_out"),
            ("mixer.blendMode", "node_2_out"),
            ("synth.noise", "node_3_out"),
            ("write", "global_o0"),
        ],
        "steps for:\n{SOURCE}"
    );

    let (head, declared, blend, tail, write) =
        (&steps[0], &steps[1], &steps[2], &steps[3], &steps[4]);
    assert_eq!(head.effect, "synth.noise");
    assert_eq!(declared.effect, "synth.noise");

    // Identity, not names: `tex` and `inputTex` are two different live passes.
    assert_ne!(
        head.outputs, declared.outputs,
        "the noises must be distinct nodes"
    );

    // `blendTex: c()` was written during the initializer of the second `let`, so
    // `c` still held the declaration: the argument is the second emitted noise.
    // The chain head `noise()` reaches the same blend as its own `inputTex`.
    assert_eq!(
        binding(blend, "tex"),
        binding(declared, "fragColor"),
        "the nested c() must bind the declared noise"
    );
    assert_eq!(
        binding(blend, "inputTex"),
        binding(head, "fragColor"),
        "the chain head must be the blend's primary input"
    );
    assert_eq!(blend.inputs.len(), 2, "blend inputs: {:?}", blend.inputs);

    // `noise()` heads the chain, so the write paints the trailing noise, and
    // render(o0) still blits to the surface.
    assert_eq!(
        write.inputs,
        vec![("src".to_owned(), binding(tail, "fragColor").to_owned())]
    );
    assert_eq!(
        write.outputs,
        vec![("color".to_owned(), "global_o0".to_owned())]
    );

    // Seeds live on the noises only, in emission order. The blend's uniforms
    // copy its declaration's parameters, so its seed is ignored here; the
    // unbroken 22, 83, 61 sequence shows the blend drew no seed of its own.
    let seeds: Vec<Option<f64>> = steps
        .iter()
        .filter(|step| step.effect == "synth.noise")
        .map(|step| step.seed)
        .collect();
    assert_eq!(
        seeds,
        vec![Some(22.0), Some(83.0), Some(61.0)],
        "noise seeds for:\n{SOURCE}"
    );
}

#[test]
fn equivalent_program_naming_the_second_let_d_matches() {
    let rebound = steps(SOURCE);
    let named = steps(&renamed());
    assert_eq!(
        rebound, named,
        "renaming the second `let` must not change the graph"
    );
    // Same bindings by resource identity in the named program.
    assert_eq!(binding(&named[2], "tex"), binding(&named[1], "fragColor"));
    assert_eq!(
        binding(&named[2], "inputTex"),
        binding(&named[0], "fragColor")
    );
    assert_eq!(named[1].seed, Some(83.0));
    assert_eq!(named[3].seed, Some(61.0));
}
