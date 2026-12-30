//! `_drawOp:` on a call site, against the 2.x compiler contract (`50d8877f`).
//!
//! `_drawOp: "synth.noise"` is a call-site directive, not a graph parameter:
//! the compiler must admit it, keep it out of every parameter surface, and
//! leave the drawn pass identical to plain `noise()`. `expander.rs:2818`
//! already skips `_drawOp` when mapping step args to uniforms, so the draw
//! itself is unaffected once the call is admitted.
//!
//! The validator's trailing unknown-argument pass admits `_drawOp` beside
//! `_seed`/`_id`/`_skip` and refuses a malformed value with one pinned
//! diagnostic (`432d2df1`, `50d8877f`). These expectations must not be
//! weakened to the bare S001 diagnostic, because `noise(_drawOp: "synth.noise")`
//! is valid under the reference.
//!
//! Migrated layout: `search synth, classicNoisedeck` + `coalesce()` is the
//! legacy call site of `mixer.coalesce` (`MIGRATION_ENTRIES` rename_effect).
//! Labelled (`_id`) and held (`let`) call sites are checked too, including the
//! unparse round trip `55bda3cf` defines for live step overrides.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::unparser::{UnparseOptions, unparse};
use noisemaker_dsl::{Object, Registry, Value, compile};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn diags(src: &str) -> Vec<(String, String)> {
    let compiled =
        compile(src, &registry()).unwrap_or_else(|err| panic!("compile failed:\n{src}\n{err:?}"));
    compiled
        .get("diagnostics")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|d| {
            (
                d.get("code").as_str().unwrap_or("").to_owned(),
                d.get("message").as_str().unwrap_or("").to_owned(),
            )
        })
        .collect()
}

fn graph(src: &str) -> Value {
    compile_graph(src, &registry(), &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed:\n{src}\n{err:?}"))
}

fn passes(src: &str) -> Vec<Value> {
    graph(src)
        .get("passes")
        .as_array()
        .cloned()
        .unwrap_or_default()
}

/// The drawn `synth.noise` pass, reduced to the fields that define the draw.
fn draw(src: &str) -> Vec<String> {
    passes(src)
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .map(|p| {
            let json = |field: &str| p.get(field).to_json().unwrap_or_default();
            format!(
                "{}|{}|{}|{}",
                p.get("effectKey").as_str().unwrap_or(""),
                json("uniforms"),
                json("inputs"),
                json("outputs")
            )
        })
        .collect()
}

/// Every graph surface that carries call-site arguments, minus the echoed
/// `source` (which legitimately still spells `_drawOp`).
fn parameter_surfaces(src: &str) -> String {
    let graph = graph(src);
    [
        "passes",
        "programs",
        "allocations",
        "textures",
        "renderSurface",
        "mediaSteps",
        "elementKeys",
        "stepStateKeys",
    ]
    .iter()
    .map(|field| format!("{field}={}", graph.get(field).to_json().unwrap_or_default()))
    .collect::<Vec<_>>()
    .join("\n")
}

/// `_drawOp` is a call-site directive, not a graph parameter: no pass may
/// expose it as a uniform, input or output, and no `parameters` field may
/// appear at all.
fn assert_no_draw_op(src: &str) {
    let surfaces = parameter_surfaces(src);
    assert!(
        !surfaces.contains("\"parameters\""),
        "graph grew a parameters field:\n{surfaces}"
    );
    assert!(
        !surfaces.contains("_drawOp"),
        "_drawOp reached graph parameters:\n{surfaces}"
    );
}

/// A `_drawOp` call site must compile with no diagnostics at all.
fn assert_accepted(src: &str) {
    assert_eq!(
        diags(src),
        Vec::new(),
        "valid `_drawOp` rejected for:\n{src}"
    );
}

const HEAD: &str = "search synth, classicNoisedeck\nseed 7\n";
const PLAIN: &str = "noise().write(o0)\nrender(o0)\n";
const PLAIN_CHAIN: &str = "noise().coalesce().write(o0)\nrender(o0)\n";
const DRAW_DIRECT: &str = "noise(_drawOp: \"synth.noise\").write(o0)\nrender(o0)\n";
const DRAW_MIGRATED: &str = "noise().coalesce(_drawOp: \"synth.noise\").write(o0)\nrender(o0)\n";

#[test]
fn control_plain_and_migrated_chain_draw_the_same_noise() {
    let plain = format!("{HEAD}{PLAIN}");
    let chain = format!("{HEAD}{PLAIN_CHAIN}");
    assert_eq!(diags(&plain), Vec::new());
    assert_eq!(diags(&chain), Vec::new());
    let drawn = draw(&plain);
    assert_eq!(drawn.len(), 1, "one synth.noise pass for plain noise");
    assert!(
        drawn[0].contains("\"seed\":8"),
        "seed 7 draws seed 8: {}",
        drawn[0]
    );
    assert_eq!(draw(&chain), drawn);
    assert_no_draw_op(&plain);
    assert_no_draw_op(&chain);
}

#[test]
fn valid_draw_op_on_direct_noise_compiles_and_draws_plain_noise() {
    let plain = format!("{HEAD}{PLAIN}");
    let src = format!("{HEAD}{DRAW_DIRECT}");
    assert_accepted(&src);
    assert_eq!(passes(&src).len(), passes(&plain).len());
    assert_eq!(all_passes(&src), all_passes(&plain));
    let drawn = draw(&src);
    assert_eq!(
        drawn.len(),
        1,
        "one synth.noise pass for the `_drawOp` call"
    );
    assert_eq!(drawn, draw(&plain));
    assert_no_draw_op(&src);
}

#[test]
fn valid_draw_op_on_migrated_layout_compiles_and_draws_plain_noise() {
    let chain = format!("{HEAD}{PLAIN_CHAIN}");
    let src = format!("{HEAD}{DRAW_MIGRATED}");
    assert_accepted(&src);
    assert_eq!(passes(&src).len(), passes(&chain).len());
    assert_eq!(all_passes(&src), all_passes(&chain));
    // The coalesce step draws the noise exactly as the plain migrated chain.
    let drawn = draw(&src);
    assert_eq!(
        drawn.len(),
        1,
        "one synth.noise pass under the migrated layout"
    );
    assert_eq!(drawn, draw(&chain));
    assert_no_draw_op(&src);
}

/// A directive beside real keyword arguments must not disturb them: the drawn
/// pass is what a plain call with the same `octaves` produces, both on a
/// direct call and on a call saved in a `let`.
#[test]
fn valid_draw_op_leaves_sibling_keyword_arguments_alone() {
    let pairs = [
        (
            "noise(octaves: 3, _drawOp: \"synth.noise\").write(o0)\nrender(o0)\n",
            "noise(octaves: 3).write(o0)\nrender(o0)\n",
        ),
        (
            "let f = noise(octaves: 3, _drawOp: \"synth.noise\")\nf().write(o0)\nrender(o0)\n",
            "let f = noise(octaves: 3)\nf().write(o0)\nrender(o0)\n",
        ),
    ];
    for (with_draw_op, without) in pairs {
        let src = format!("{HEAD}{with_draw_op}");
        let plain = format!("{HEAD}{without}");
        assert_accepted(&src);
        assert_eq!(all_passes(&src), all_passes(&plain), "for:\n{src}");
        assert_no_draw_op(&src);
    }
}

/// Malformed `_drawOp` values are refused, one diagnostic each: a random call
/// is S013, any other non-literal is S001. Both are severity `error`, so no
/// graph is produced and nothing can leak from a refused program.
///
/// `_drawOp` is admitted by the same trailing argument pass that reports
/// `_seed`/`_id`/`_skip`, so a malformed value must not also be re-reported as
/// `Unknown argument '_drawOp'`. The codes are what the 2.x diagnostic set
/// pins (`50d8877f`); the messages are this port's wording, so they are checked
/// only for naming the argument they are about.
#[test]
fn malformed_draw_op_is_refused_with_one_pinned_code() {
    let cases: &[(&str, &str)] = &[
        ("noise(_drawOp: 1).write(o0)", "S001"),
        ("noise(_drawOp: true).write(o0)", "S001"),
        ("noise(_drawOp: null).write(o0)", "S001"),
        ("noise(_drawOp: undefined).write(o0)", "S001"),
        ("noise(_drawOp: vec2(1, 2)).write(o0)", "S001"),
        ("noise(_drawOp: rand()).write(o0)", "S013"),
        ("noise(_drawOp: chance(1)).write(o0)", "S013"),
    ];
    for (body, code) in cases {
        let src = format!("{HEAD}{body}\nrender(o0)\n");
        let found = diags(&src);
        assert_eq!(found.len(), 1, "one diagnostic for:\n{src}\ngot {found:?}");
        assert_eq!(
            found[0].0, *code,
            "pinned code for:\n{src}\nmessage: {}",
            found[0].1
        );
        assert!(
            found[0].1.contains("_drawOp"),
            "diagnostic does not name _drawOp for:\n{src}\ngot {}",
            found[0].1
        );
        let refused = compile_graph(&src, &registry(), &CompileOptions::default()).is_err();
        assert!(
            refused,
            "a malformed `_drawOp` must not compile to a graph:\n{src}"
        );
    }
}

/// Every pass of the graph in order, serialized whole. Comparing this rather
/// than only the `synth.noise` entry is what makes a lost or altered draw
/// (`28f54fe6`) visible wherever it lands.
fn all_passes(src: &str) -> Vec<String> {
    passes(src)
        .iter()
        .map(|p| p.to_json().unwrap_or_default())
        .collect()
}

/// `elementKeys` as `(name, op, key)`, sorted by name. A second identity for
/// one `_id` would add an entry here.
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

/// The `stateId` of each drawn `synth.noise` pass, in order. `None` for a pass
/// that carries no label.
fn noise_state_ids(src: &str) -> Vec<Option<String>> {
    passes(src)
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .map(|p| p.get("stateId").as_str().map(str::to_owned))
        .collect()
}

/// A labelled call site and the same call saved in a `let` must both fold the
/// `_drawOp` directive onto the one authored identity: a single element key,
/// the same draw, the same `stateId`, and nothing on the parameter surfaces.
#[test]
fn draw_op_on_a_labelled_call_keeps_one_element_and_one_draw() {
    let pairs = [
        (
            "noise(_id: \"hero\", _drawOp: \"synth.noise\").write(o0)\nrender(o0)\n",
            "noise(_id: \"hero\").write(o0)\nrender(o0)\n",
        ),
        (
            "let hero = noise(_id: \"hero\", _drawOp: \"synth.noise\")\nhero().write(o0)\nrender(o0)\n",
            "let hero = noise(_id: \"hero\")\nhero().write(o0)\nrender(o0)\n",
        ),
    ];
    for (with_draw_op, without) in pairs {
        let src = format!("{HEAD}{with_draw_op}");
        let plain = format!("{HEAD}{without}");
        assert_accepted(&src);
        assert_eq!(
            element_keys(&src),
            [(
                "hero".to_owned(),
                "synth.noise".to_owned(),
                "id_hero@synth.noise".to_owned()
            )],
            "the authored label is the only element identity for:\n{src}"
        );
        assert_eq!(element_keys(&src), element_keys(&plain), "for:\n{src}");
        assert_eq!(
            noise_state_ids(&src),
            [Some("id_hero@synth.noise".to_owned())],
            "one labelled draw for:\n{src}"
        );
        assert_eq!(all_passes(&src), all_passes(&plain), "for:\n{src}");
        assert_no_draw_op(&src);
    }
}

/// The migrated layout under a label: `_drawOp` on the `coalesce()` call site
/// leaves the element on `mixer.coalesce` (the drawing op of that step) and
/// changes nothing else.
#[test]
fn draw_op_on_a_labelled_migrated_chain_keeps_the_migrated_element() {
    let src = format!(
        "{HEAD}noise().coalesce(_id: \"hero\", _drawOp: \"synth.noise\").write(o0)\nrender(o0)\n"
    );
    let plain = format!("{HEAD}noise().coalesce(_id: \"hero\").write(o0)\nrender(o0)\n");
    assert_accepted(&src);
    assert_eq!(
        element_keys(&src),
        [(
            "hero".to_owned(),
            "mixer.coalesce".to_owned(),
            "id_hero@mixer.coalesce".to_owned()
        )],
        "the migrated element key survives for:\n{src}"
    );
    assert_eq!(element_keys(&src), element_keys(&plain), "for:\n{src}");
    assert_eq!(all_passes(&src), all_passes(&plain), "for:\n{src}");
    assert_no_draw_op(&src);
}

/// A held head carrying `_drawOp` survives an unparse round trip the way
/// `55bda3cf` defines it: with `keep_let_names: Some(true)`, and with the
/// implicit `None` over a seed directive, the saved name stays the one element
/// identity and a live `speed` override still reaches the draw. The seedless
/// control keeps the implicit keep off, so the head is inlined — still onto the
/// one element.
#[test]
fn draw_op_on_a_held_head_survives_the_override_round_trip() {
    let registry = registry();
    let head = format!(
        "{HEAD}let hero = noise(_id: \"hero\", _drawOp: \"synth.noise\")\nhero().write(o0)\nrender(o0)\n"
    );
    let seedless = head.replace("seed 7\n", "");
    for (src, keeps) in [
        (&head, vec![Some(true), None]),
        (&seedless, vec![Some(true), None]),
    ] {
        let compiled = compile(src, &registry).expect("held head compiles");
        assert_eq!(diags(src), Vec::new(), "held head has no diagnostics");
        for keep in keeps {
            let options = UnparseOptions {
                keep_let_names: keep,
                ..UnparseOptions::default()
            };
            let out = unparse(&compiled, &speed_override(), &options, &registry).expect("unparse");
            // The directive is a call-site annotation, so it is written back
            // and re-admitted; the graph it produces is the plain labelled one.
            assert_eq!(
                element_keys(&out),
                [(
                    "hero".to_owned(),
                    "synth.noise".to_owned(),
                    "id_hero@synth.noise".to_owned()
                )],
                "keep={keep:?}: one element identity after:\n{out}"
            );
            assert_eq!(
                noises(&out),
                [(Some(7.0), Some("id_hero@synth.noise".to_owned()))],
                "keep={keep:?}: the live override reaches the labelled draw:\n{out}"
            );
            assert_no_draw_op(&out);
        }
    }
}

/// `{0: {speed: 7}}`: the step-0 overrides a live UI edit produces.
fn speed_override() -> Value {
    let mut step = Object::new();
    step.insert("speed".to_owned(), Value::Number(7.0));
    let mut overrides = noisemaker_dsl::Object::new();
    overrides.insert("0".to_owned(), Value::Object(step));
    Value::Object(overrides)
}

/// Drawn `synth.noise` passes as `(speed, stateId)`, in draw order.
fn noises(src: &str) -> Vec<(Option<f64>, Option<String>)> {
    passes(src)
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .map(|p| {
            (
                p.get("uniforms").get("speed").as_f64(),
                p.get("stateId").as_str().map(str::to_owned),
            )
        })
        .collect()
}

/// The mixed form the pinned engine's migration writes: positionals plus the
/// `_drawOp:` directive. `_drawOp` is a call-site directive, not a keyword
/// argument, so it must be admitted beside positionals exactly as `_seed` and
/// `_id` are. Without that the program is refused as P007 `Cannot mix
/// positional and keyword arguments` and no graph is produced.
#[test]
fn draw_op_beside_positional_arguments_is_not_a_mixed_call() {
    let pairs = [
        (
            "noise(2, _drawOp: \"synth.noise\").write(o0)\nrender(o0)\n",
            "noise(2).write(o0)\nrender(o0)\n",
        ),
        (
            "noise(_drawOp: \"synth.noise\", 2).write(o0)\nrender(o0)\n",
            "noise(2).write(o0)\nrender(o0)\n",
        ),
        (
            "let f = noise(2)\nf(_drawOp: \"synth.noise\").write(o0)\nrender(o0)\n",
            "let f = noise(2)\nf().write(o0)\nrender(o0)\n",
        ),
    ];
    for (with_draw_op, without) in pairs {
        let src = format!("{HEAD}{with_draw_op}");
        let plain = format!("{HEAD}{without}");
        assert_accepted(&src);
        assert_eq!(all_passes(&src), all_passes(&plain), "for:\n{src}");
        assert_no_draw_op(&src);
    }
    // The directive exemption must not widen into general keyword mixing: a
    // real keyword beside a positional is still the reference's P007, which
    // the parser throws rather than reporting as a diagnostic
    // (`parity/stable-contracts.json`, `lang.mixedArguments`).
    let mixed = format!("{HEAD}noise(2, octaves: 3).write(o0)\nrender(o0)\n");
    let err = compile(&mixed, &registry())
        .err()
        .unwrap_or_else(|| panic!("mixed args compiled:\n{mixed}"));
    assert_eq!(
        err.to_string(),
        "SyntaxError: Cannot mix positional and keyword arguments at line 3 col 10"
    );
}
