//! Two Rust GPU aliases of one saved call share the `_id:` that the saved call
//! authored, so reusing that saved call through two aliases is refused at the
//! original label's position with S011.
//!
//! With `let a = noise().noise()`, `let c = a(_id: "q")`, `let a = noise`, then
//! `let d = c` and `let e = c` followed by `d()` and `e()`: the label `q` sits in
//! a `let` value used twice, and the engine refuses the duplicate use at line 4,
//! column 16 — the `_id:` string literal in the `let` that authored it, not at
//! either alias's call site.
//!
//! Dropping one of the two labelled uses compiles and keeps the label `q` bound
//! to the one element, and dropping `_id:` lets both aliases compile as two
//! separate unlabelled elements.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph, format_error};
use noisemaker_dsl::{Registry, Value, compile};

/// `(code, identifier, message, line, column)` for every diagnostic.
type Diag = (String, String, String, Option<f64>, Option<f64>);

fn diags(src: &str) -> Vec<Diag> {
    let registry = Registry::with_catalog();
    let compiled = compile(src, &registry).unwrap_or_else(|err| panic!("compile failed:\n{err}"));
    compiled
        .get("diagnostics")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|d| {
            let loc = d.get("location");
            (
                d.get("code").as_str().unwrap_or("").to_owned(),
                d.get("identifier").as_str().unwrap_or("").to_owned(),
                d.get("message").as_str().unwrap_or("").to_owned(),
                loc.get("line").as_f64(),
                loc.get("column").as_f64(),
            )
        })
        .collect()
}

fn graph(src: &str) -> Value {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{}", format_error(&err)))
}

/// Noise passes as `(seed, stateId)` in draw order.
fn noises(src: &str) -> Vec<(Option<f64>, Option<String>)> {
    graph(src)
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .filter(|pass| pass.get("effectKey").as_str() == Some("synth.noise"))
        .map(|pass| {
            (
                pass.get("uniforms").get("seed").as_f64(),
                pass.get("stateId").as_str().map(str::to_owned),
            )
        })
        .collect()
}

/// `elementKeys` as `(name, op, key)` triples, sorted by name.
fn element_keys(src: &str) -> Vec<(String, String, String)> {
    let compiled = graph(src);
    let keys = compiled.get("elementKeys");
    let mut out: Vec<(String, String, String)> = keys
        .as_object()
        .map(|map| {
            map.iter()
                .map(|(name, entry)| {
                    (
                        name.clone(),
                        entry.get("op").as_str().unwrap_or("").to_owned(),
                        entry.get("key").as_str().unwrap_or("").to_owned(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

const HEAD: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n";

const REBIND: &str = "let a = noise\n";

/// Both aliases of the labelled saved call: refused at the original label.
fn two_aliases() -> String {
    format!(
        "{HEAD}let c = a(_id: \"q\")\n{REBIND}\
let d = c\n\
let e = c\n\
d().write(o0)\n\
e().write(o1)\n\
render(o0)\n"
    )
}

/// The same program with the second alias's use removed.
fn one_labelled_use() -> String {
    format!("{HEAD}let c = a(_id: \"q\")\n{REBIND}let d = c\nd().write(o0)\nrender(o0)\n")
}

/// The same program with `_id:` removed, so both aliases are unlabelled.
fn two_unlabelled_uses() -> String {
    format!(
        "{HEAD}let c = a()\n{REBIND}\
let d = c\n\
let e = c\n\
d().write(o0)\n\
e().write(o1)\n\
render(o0)\n"
    )
}

/// Two aliases of one labelled saved call draw the same id, so the engine
/// refuses the duplicate and names S011 at the label in the `let` that authored
/// it (line 4, column 16), not at `d()` or `e()`.
#[test]
fn two_aliases_of_a_labelled_saved_call_are_refused_at_the_original_label() {
    let src = two_aliases();
    let diags = diags(&src);
    assert_eq!(
        diags.len(),
        1,
        "expected one diagnostic, got {diags:?}\n{src}"
    );
    let (code, identifier, message, line, column) = &diags[0];
    assert_eq!(code, "S011", "code: {diags:?}\n{src}");
    assert_eq!(identifier, "q", "identifier: {diags:?}\n{src}");
    assert_eq!(
        message,
        "_id: \"q\" is in a 'let' value used more than once, so its uses would share one id",
        "message: {diags:?}\n{src}"
    );
    assert_eq!(
        (*line, *column),
        (Some(4.0), Some(16.0)),
        "the refusal must point at the `_id:` literal in `let c = a(_id: \"q\")`: {diags:?}\n{src}"
    );

    let registry = Registry::with_catalog();
    let err = compile_graph(&src, &registry, &CompileOptions::default())
        .expect_err("the duplicate must block the graph");
    assert_eq!(
        format_error(&err),
        "_id: \"q\" is in a 'let' value used more than once, so its uses would share one id \
         (line 4, col 16)",
        "graph error:\n{src}"
    );
}

/// Removing one of the two labelled uses compiles and keeps the label `q` on the
/// element the `let` declares, so the draw is the labelled noise, not a copy.
#[test]
fn removing_one_labelled_use_compiles_and_preserves_the_label() {
    let src = one_labelled_use();
    assert_eq!(diags(&src), Vec::new(), "expected no diagnostics:\n{src}");

    assert_eq!(
        element_keys(&src),
        vec![(
            "q".to_owned(),
            "synth.noise".to_owned(),
            "id_q@synth.noise".to_owned()
        )],
        "the surviving label must stay bound to the saved noise:\n{src}"
    );

    let noises = noises(&src);
    assert_eq!(noises.len(), 1, "one noise pass:\n{src}");
    assert_eq!(
        noises[0].1.as_deref(),
        Some("id_q@synth.noise"),
        "the single draw carries the label `q`: {noises:?}\n{src}"
    );
    assert_eq!(
        noises[0].0,
        Some(93.0),
        "the rebound `a` is the noise the labelled call draws: {noises:?}\n{src}"
    );
}

/// Removing `_id:` lets both aliases compile: two unlabelled noise draws, no
/// element key, and no S011.
#[test]
fn removing_the_id_permits_both_aliases() {
    let src = two_unlabelled_uses();
    assert_eq!(diags(&src), Vec::new(), "expected no diagnostics:\n{src}");

    assert_eq!(
        element_keys(&src),
        Vec::new(),
        "no element is labelled:\n{src}"
    );

    let noises = noises(&src);
    assert_eq!(noises.len(), 2, "two noise passes:\n{src}");
    assert!(
        noises.iter().all(|(_, state_id)| state_id.is_none()),
        "neither draw carries an id: {noises:?}\n{src}"
    );
    assert_eq!(
        noises.iter().map(|(seed, _)| *seed).collect::<Vec<_>>(),
        vec![Some(32.0), Some(32.0)],
        "both draws are the saved callee texture: {noises:?}\n{src}"
    );
}
