//! A labelled `let` whose chain ends in a mixer blend keeps its binding, its
//! render, and the whole chain that invokes it (`blendTex: a`) when the program
//! is saved with `keepLetNames` and the `blendTex` is an inline noise texture.
//!
//! The reproducer is the 8ea8971f r19 shape on 2.x (`ab3feeb2`): the labelled
//! blend holds an inline `noise(seed: 77)` producer, and a later chain invokes
//! the binding. The control is a valid labelled noise head with an explicit
//! `seed: 77`, a program the r19 reproducer never reached.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::parser::parse_with_registry;
use noisemaker_dsl::unparser::{UnparseOptions, unparse};
use noisemaker_dsl::{Registry, Value, compile, lexer, validator};

const REPRODUCER: &str = "search synth, mixer\nseed 7\n\
let a = noise(_id: \"h\").blendMode(_id: \"b\", blendTex: noise(seed: 77))\n\
solid().blendMode(_id: \"u\", blendTex: a).write(o0)\n\
render(o0)\n";

const CONTROL: &str = "search synth, mixer\nseed 7\n\
let a = noise(_id: \"t\", seed: 77)\n\
solid().blendMode(_id: \"u\", blendTex: a).write(o0)\n\
render(o0)\n";

fn registry() -> Registry {
    Registry::with_catalog()
}

fn graph(src: &str) -> Value {
    let reg = registry();
    compile_graph(src, &reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile_graph failed for:\n{src}\n{err}"))
}

/// `(effectKey, seed)` for every pass of the compiled graph, in pass order.
fn passes(src: &str) -> Vec<(String, Option<u32>)> {
    graph(src)
        .get("passes")
        .as_array()
        .unwrap_or_else(|| panic!("passes missing for:\n{src}"))
        .iter()
        .map(|pass| {
            let key = pass.get("effectKey").as_str().unwrap_or("?").to_owned();
            let seed = match pass.get("uniforms").get("seed") {
                Value::Number(n) => Some(*n as u32),
                _ => None,
            };
            (key, seed)
        })
        .collect()
}

fn keys(src: &str) -> Vec<String> {
    passes(src).into_iter().map(|(key, _)| key).collect()
}

fn textures(src: &str) -> Value {
    graph(src).get("textures").clone()
}

/// Save a valid, writing program with `keepLetNames`; the saved text must be a
/// program that parses, validates and compiles again.
fn save(src: &str) -> String {
    let reg = registry();
    // The frontend is public: lex -> parse -> validate must accept the input.
    let tokens = lexer::lex(src).unwrap_or_else(|err| panic!("lex failed:\n{src}\n{err}"));
    let ast = parse_with_registry(&tokens, &reg)
        .unwrap_or_else(|err| panic!("parse failed:\n{src}\n{err}"));
    validator::validate(&ast, &reg).unwrap_or_else(|err| panic!("validate failed:\n{src}\n{err}"));

    let compiled = compile(src, &reg).unwrap_or_else(|err| panic!("compile failed:\n{src}\n{err}"));
    assert!(
        compiled.get("diagnostics").as_array().unwrap().is_empty(),
        "input diagnostics: {:?}",
        compiled.get("diagnostics")
    );
    // A real write: the program must draw a surface, not just declare.
    assert!(
        graph(src).get("renderSurface").as_str() == Some("o0"),
        "input must write a surface:\n{src}"
    );

    let options = UnparseOptions {
        keep_let_names: Some(true),
        ..UnparseOptions::default()
    };
    let saved = unparse(&compiled, &Value::Undefined, &options, &reg)
        .unwrap_or_else(|err| panic!("unparse failed:\n{src}\n{err}"));

    let tokens = lexer::lex(&saved).unwrap_or_else(|err| panic!("lex failed:\n{saved}\n{err}"));
    let ast = parse_with_registry(&tokens, &reg)
        .unwrap_or_else(|err| panic!("parse failed:\n{saved}\n{err}"));
    validator::validate(&ast, &reg)
        .unwrap_or_else(|err| panic!("validate failed:\n{saved}\n{err}"));
    compile(&saved, &reg).unwrap_or_else(|err| panic!("saved compile failed:\n{saved}\n{err}"));
    saved
}

#[test]
fn labelled_mixer_chain_keeps_inline_texture_and_its_invocation() {
    let before = passes(REPRODUCER);
    assert_eq!(
        keys(REPRODUCER),
        vec![
            "synth.solid",
            "synth.noise",
            "synth.noise",
            "mixer.blendMode",
            "mixer.blendMode",
            "?",
        ],
        "reproducer graph: {before:?}"
    );
    assert_eq!(
        before
            .iter()
            .filter(|(key, seed)| key == "synth.noise" && *seed == Some(77))
            .count(),
        1,
        "reproducer has no inline seed 77 producer: {before:?}"
    );
    let before_textures = textures(REPRODUCER);
    assert!(
        matches!(before_textures, Value::Object(_)),
        "no textures: {before_textures:?}"
    );

    let saved = save(REPRODUCER);

    // Pinned 2.x unparse: the labelled let, its inline texture and the whole
    // invocation chain come back unchanged.
    assert_eq!(
        saved,
        "search synth, mixer\nseed 7\n\nlet a = noise(_id: \"h\")\n  \
.blendMode(_id: \"b\", blendTex: noise(seed: 77))\n\nsolid()\n  \
.blendMode(_id: \"u\", blendTex: a)\n  .write(o0)\n\nrender(o0)",
        "pinned unparse changed"
    );
    assert!(
        saved.contains("let a = noise(_id: \"h\")"),
        "labelled let lost: {saved}"
    );
    assert!(
        saved.contains("blendTex: noise(seed: 77)"),
        "inline producer lost: {saved}"
    );
    assert!(
        saved.contains("blendTex: a"),
        "held invocation lost: {saved}"
    );
    assert!(saved.contains(".write(o0)"), "output lost: {saved}");
    assert!(saved.contains("render(o0)"), "render lost: {saved}");

    let after = passes(&saved);
    assert_eq!(after, before, "roundtrip changed the chain: {after:?}");
    assert_eq!(
        textures(&saved),
        before_textures,
        "roundtrip changed the textures"
    );
}

#[test]
fn labelled_noise_head_with_seed_77_is_kept_as_a_control() {
    let before = passes(CONTROL);
    assert_eq!(
        keys(CONTROL),
        vec!["synth.solid", "synth.noise", "mixer.blendMode", "?"],
        "control graph: {before:?}"
    );
    assert_eq!(before[1].1, Some(77), "control head seed: {before:?}");

    let saved = save(CONTROL);
    assert_eq!(
        saved,
        "search synth, mixer\nseed 7\n\nlet a = noise(_id: \"t\", seed: 77)\n\n\
solid()\n  .blendMode(_id: \"u\", blendTex: a)\n  .write(o0)\n\nrender(o0)",
        "pinned control unparse changed"
    );
    assert!(
        saved.contains("let a = noise(_id: \"t\", seed: 77)"),
        "labelled noise head lost: {saved}"
    );
    assert!(
        saved.contains("blendTex: a"),
        "held invocation lost: {saved}"
    );
    assert!(saved.contains(".write(o0)"), "output lost: {saved}");
    assert!(saved.contains("render(o0)"), "render lost: {saved}");

    let after = passes(&saved);
    assert_eq!(after, before, "control roundtrip changed: {after:?}");
}
