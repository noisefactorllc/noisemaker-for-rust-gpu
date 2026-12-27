//! A labelled emitter keeps its particle state bound to the render passes that
//! follow it in the chain, and the seed stream stays owned by the same effect
//! chain: `noise_1` draws the field seed, the `pointsEmit` step draws the
//! emitter seed from that field's scope, and the `life` step draws both its own
//! seed and its force-matrix seed from the emitter's scope.
//!
//! The `_id` label only renames the emitter's state textures, so it must not
//! reseed the upstream field; it does move the emitter's own draw, because the
//! inherited-seed key includes the element key. The program's `seed 7` directive
//! is what makes those draws non-default (`noise()` carries no explicit seed).

use noisemaker_dsl::Registry;
use noisemaker_dsl::Value;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

const LABELLED: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit(_id: \"emit\")
  .life()
  .pointsRender()
  .write(o0)
render(o0)
";

const CONTROL: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit()
  .life()
  .pointsRender()
  .write(o0)
render(o0)
";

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

fn passes_of<'a>(passes: &'a [Value], func: &str) -> Vec<&'a Value> {
    let found: Vec<&Value> = passes
        .iter()
        .filter(|pass| pass.get("effectFunc").as_str() == Some(func))
        .collect();
    assert!(!found.is_empty(), "the graph has {func} passes");
    found
}

fn named<'a>(passes: &[&'a Value], func: &str, name: &str) -> &'a Value {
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

fn uniform(pass: &Value, field: &str) -> f64 {
    pass.get("uniforms")
        .get(field)
        .as_f64()
        .unwrap_or_else(|| panic!("the pass has the uniform {field}"))
}

/// The pass whose outputs include the texture bound to `consumer`'s `port`.
fn producer<'a>(passes: &'a [Value], consumer: &Value, port: &str) -> &'a Value {
    let tex = input(consumer, port);
    passes
        .iter()
        .find(|pass| match pass.get("outputs") {
            Value::Object(fields) => fields.values().any(|value| value.as_str() == Some(tex)),
            _ => false,
        })
        .unwrap_or_else(|| panic!("the pass that writes {tex}"))
}

/// The passes of `func` that read `tex` as their particle `xyzTex` state.
fn state_readers<'a>(passes: &'a [Value], func: &str, tex: &str) -> Vec<&'a Value> {
    let found: Vec<&Value> = passes
        .iter()
        .filter(|pass| {
            pass.get("effectFunc").as_str() == Some(func)
                && pass.get("inputs").get("xyzTex").as_str() == Some(tex)
        })
        .collect();
    assert!(!found.is_empty(), "a {func} pass reads {tex}");
    found
}

/// The seeds one program's chain draws, read from the passes that own the
/// emitter's particle state.
struct Stream {
    field: f64,
    emit: f64,
    life: f64,
    matrix: f64,
}

fn stream(src: &str) -> Stream {
    let passes = passes(src);
    let emit_passes = passes_of(&passes, "pointsEmit");
    let init = named(&emit_passes, "pointsEmit", "init");
    let xyz = output(init, "outXYZ");

    let field = producer(&passes, init, "inputTex");
    assert_eq!(
        field.get("effectFunc").as_str(),
        Some("noise"),
        "the emitter is fed by the noise field pass"
    );

    let life_passes = passes_of(&passes, "life");
    let agent = named(&life_passes, "life", "agent");
    assert_eq!(
        input(agent, "xyzTex"),
        xyz,
        "the life agent reads the emitter's state"
    );
    assert_eq!(
        input(named(&life_passes, "life", "baseColor"), "xyzTex"),
        xyz,
        "the life base-color pass reads the emitter's state"
    );

    let matrix = producer(&passes, agent, "forceMatrix");
    assert_eq!(
        matrix.get("effectFunc").as_str(),
        Some("life"),
        "the life step draws its own force matrix"
    );

    // The render passes read the same emitter state, so the emitter seed has to
    // reach them too.
    for deposit in state_readers(&passes, "pointsRender", &xyz) {
        assert_eq!(
            uniform(deposit, "seed"),
            uniform(init, "seed"),
            "the render passes carry the emitter's seed"
        );
    }

    Stream {
        field: uniform(field, "seed"),
        emit: uniform(init, "seed"),
        life: uniform(agent, "seed"),
        matrix: uniform(matrix, "matrixSeed"),
    }
}

#[test]
fn labelled_emitter_keeps_its_seed_stream() {
    let labelled = stream(LABELLED);
    let control = stream(CONTROL);

    // The `noise()` field carries no explicit seed, so the program's `seed 7`
    // drives its draw; the `_id` label must not move it.
    assert_eq!(labelled.field, 8.0, "the labelled field seed");
    assert_eq!(control.field, 8.0, "the control field seed");

    // The emitter draw inherits the field's scope, and its key includes the
    // element key, so the label moves it from the unlabelled draw.
    assert_eq!(labelled.emit, 39.0, "the labelled emitter seed");
    assert_eq!(control.emit, 93.0, "the control emitter seed");

    // The life step inherits the emitter seed for its own draw.
    assert_eq!(labelled.life, 39.0, "the labelled life seed");
    assert_eq!(control.life, 93.0, "the control life seed");

    // The force-matrix draw is its own key and stays put across the label.
    assert_eq!(labelled.matrix, 210.0, "the labelled force-matrix seed");
    assert_eq!(control.matrix, 210.0, "the control force-matrix seed");
}
