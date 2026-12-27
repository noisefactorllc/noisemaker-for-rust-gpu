//! A live UI edit on a labelled, saved noise `let` head survives an unparse
//! round trip: the head keeps its authored name and one identity, and the
//! edited `speed` reaches the draw.
//!
//! The state is built the way the editor builds it — `from_dsl`, then a
//! `set_value` on step 0 — and regenerated through `ProgramState::to_dsl`,
//! which passes the step-0 overrides from `build_parameter_overrides` to
//! `unparse` with no explicit `keep_let_names`. The same overrides are also
//! pushed through `unparse` directly, once with `keep_let_names: Some(true)`
//! and once with the implicit `None`, which resolves through the seed
//! directive (`program_draws`) to keep the saved names.
//!
//! Regression (8ea8971f, r13 cloud review 5d71a34b): editing the held head
//! re-emits its `_id:` label next to the surviving `let`, so the saved element
//! could lose its name or fork into a second identity. These assertions read
//! the recompiled graph — the element keys, the draw's `stateId` and its
//! effective `speed` — never the text, so an inlined label that still folds
//! onto the one element passes, while a duplicated identity would not.

use std::rc::Rc;

use noisemaker_dsl::compiler::{CompileOptions, compile_graph, format_error};
use noisemaker_dsl::program_state::{
    MockConvert, MockHost, MockMethods, MockPipeline, ProgramState,
};
use noisemaker_dsl::unparser::{UnparseOptions, unparse};
use noisemaker_dsl::{Object, Registry, Value};

/// The saved head: a labelled noise `let` consumed by a chain, under a `seed`
/// directive so the program draws.
const HEAD: &str = "search synth, filter, mixer\nseed 7\n\
let hero = noise(_id: \"hero\")\n\
hero().blur().write(o0)\n\
render(o0)\n";

/// The same program without the seed directive: it never draws.
const HEAD_WITHOUT_SEED: &str = "search synth, filter, mixer\n\
let hero = noise(_id: \"hero\")\n\
hero().blur().write(o0)\n\
render(o0)\n";

/// A mock renderer loaded with `dsl`, as `ProgramState`'s host.
fn host_for(dsl: &str, registry: &Rc<Registry>) -> MockHost {
    let graph = compile_graph(dsl, registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed:\n{dsl}\n{}", format_error(&err)));
    MockHost {
        current_dsl: Value::from(dsl),
        enums: Rc::new(Value::Object(registry.enums.clone())),
        convert: MockConvert::Canvas,
        pipeline: Some(MockPipeline::new(graph, MockMethods::ALL)),
    }
}

/// The state loaded with [`HEAD`] and its step-0 `speed` overridden to 7, the
/// way a live UI edit lands.
fn state_with_speed_override() -> ProgramState<MockHost> {
    let registry = Rc::new(Registry::with_catalog());
    let host = host_for(HEAD, &registry);
    let mut state = ProgramState::with_renderer(Rc::clone(&registry), host);
    state.from_dsl(HEAD).expect("head loads");
    // Step 0 is the labelled noise, step 1 its `blur`, step 2 the `_write`.
    assert_eq!(state.get_step_keys(), ["step_0", "step_1", "step_2"]);
    assert_eq!(state.get_value("step_0", "speed"), Value::Number(25.0));
    state
        .set_value("step_0", "speed", Value::Number(7.0))
        .expect("speed is a step-0 parameter");
    assert_eq!(state.get_value("step_0", "speed"), Value::Number(7.0));
    state
}

/// `{0: {speed: 7}}`: the step-0 overrides `build_parameter_overrides` builds.
fn speed_override() -> Value {
    let mut step = Object::new();
    step.insert("speed".to_owned(), Value::Number(7.0));
    let mut overrides = Object::new();
    overrides.insert("0".to_owned(), Value::Object(step));
    Value::Object(overrides)
}

/// Noise passes of `graph` as `(speed, stateId)` in draw order.
fn noises(graph: &Value) -> Vec<(Option<f64>, Option<String>)> {
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .filter(|pass| pass.get("effectKey").as_str() == Some("synth.noise"))
        .map(|pass| {
            (
                pass.get("uniforms").get("speed").as_f64(),
                pass.get("stateId").as_str().map(str::to_owned),
            )
        })
        .collect()
}

/// `elementKeys` names, sorted.
fn element_names(graph: &Value) -> Vec<String> {
    let mut names: Vec<String> = graph
        .get("elementKeys")
        .as_object()
        .map(|map| map.keys().cloned().collect())
        .unwrap_or_default();
    names.sort();
    names
}

/// Recompiled `dsl` draws one noise at `speed: 7` on the single held label.
fn assert_round_trip(dsl: &str, label: &str) {
    let registry = Registry::with_catalog();
    let graph = compile_graph(dsl, &registry, &CompileOptions::default()).unwrap_or_else(|err| {
        panic!(
            "{label}: round trip must recompile:\n{dsl}\n{}",
            format_error(&err)
        )
    });
    assert_eq!(
        graph
            .get("diagnostics")
            .as_array()
            .map(Vec::len)
            .unwrap_or(0),
        0,
        "{label}: no diagnostics on recompile:\n{dsl}"
    );
    // The authored name is still the one element identity: a duplicated `_id`
    // would add a key here.
    assert_eq!(
        element_names(&graph),
        ["hero"],
        "{label}: the saved label is the only element key:\n{dsl}"
    );
    // One draw, on `id_hero@synth.noise` at the edited speed: a forked identity
    // would either add a second idled draw or leave the id on another pass.
    assert_eq!(
        noises(&graph),
        [(Some(7.0), Some("id_hero@synth.noise".to_owned()))],
        "{label}: one noise at the live speed, on the held label:\n{dsl}"
    );
}

#[test]
fn to_dsl_writes_the_step_0_override_onto_the_held_head() {
    let state = state_with_speed_override();
    let dsl = state.to_dsl();
    assert_round_trip(&dsl, "to_dsl");
}

#[test]
fn explicit_keep_let_names_keeps_the_live_override() {
    let registry = Registry::with_catalog();
    let compiled = noisemaker_dsl::compile(HEAD, &registry).expect("head compiles");
    let options = UnparseOptions {
        keep_let_names: Some(true),
        ..UnparseOptions::default()
    };
    let dsl = unparse(&compiled, &speed_override(), &options, &registry).expect("unparse");
    assert_round_trip(&dsl, "keep_let_names: true");
}

#[test]
fn implicit_keep_none_follows_the_seed_directive() {
    let registry = Registry::with_catalog();
    let compiled = noisemaker_dsl::compile(HEAD, &registry).expect("head compiles");
    // No `keep_let_names`: the seed directive makes the program draw, so the
    // saved head keeps its name exactly as with an explicit true.
    let dsl = unparse(
        &compiled,
        &speed_override(),
        &UnparseOptions::default(),
        &registry,
    )
    .expect("unparse");
    assert_round_trip(&dsl, "keep_let_names: None over a seed directive");

    // Without the seed directive the program does not draw, so the implicit
    // keep stays false; the override must still land on the one element.
    let seedless =
        noisemaker_dsl::compile(HEAD_WITHOUT_SEED, &registry).expect("seedless compiles");
    let seedless_dsl = unparse(
        &seedless,
        &speed_override(),
        &UnparseOptions::default(),
        &registry,
    )
    .expect("unparse");
    let graph =
        compile_graph(&seedless_dsl, &registry, &CompileOptions::default()).unwrap_or_else(|err| {
            panic!(
                "seedless round trip:\n{seedless_dsl}\n{}",
                format_error(&err)
            )
        });
    assert!(
        graph.get("seed").is_undefined(),
        "the record still has no seed directive:\n{seedless_dsl}"
    );
    assert_eq!(
        element_names(&graph),
        ["hero"],
        "the seedless round trip keeps the one element:\n{seedless_dsl}"
    );
    assert_eq!(
        noises(&graph),
        [(Some(7.0), Some("id_hero@synth.noise".to_owned()))],
        "the implicit keep=None still applies the live override:\n{seedless_dsl}"
    );
}
