//! Distinct `_id` labels held in `let`s and invoked through effect chains keep
//! one state key per label, so their feedback/particle state never collides. A
//! second use of the same labelled `let` value would share that one id, so the
//! frontend rejects it with S011.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::{JsError, Registry, Value, compile};

/// `elementKeys` as `(label, elementKey)` pairs, sorted by label.
fn element_keys(graph: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Value::Object(map) = graph.get("elementKeys") {
        for (label, entry) in map {
            out.push((
                label.clone(),
                entry.get("key").as_str().unwrap_or("?").to_owned(),
            ));
        }
    }
    out.sort();
    out
}

/// Every element state texture name, sorted and keeping duplicates so that a
/// collision between two labels shows up as a repeated name.
fn element_state_names(graph: &Value) -> Vec<String> {
    let mut names = Vec::new();
    if let Value::Object(map) = graph.get("elementKeys") {
        for (_, entry) in map {
            if let Value::Object(state) = entry.get("state") {
                for (_, tex) in state {
                    if let Some(name) = tex.as_str() {
                        names.push(name.to_owned());
                    }
                }
            }
        }
    }
    names.sort();
    names
}

/// Compile through the full graph pipeline and require zero diagnostics.
fn graph_of(src: &str) -> Value {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile_graph failed:\n{src}\n{err}"));
    assert_eq!(
        graph
            .get("diagnostics")
            .as_array()
            .map(Vec::len)
            .unwrap_or(0),
        0,
        "no diagnostics expected:\n{src}"
    );
    graph
}

/// Two labelled `let` heads, each invoked once through a labelled `feedback`:
/// the two history surfaces stay distinct.
#[test]
fn distinct_let_bound_ids_keep_distinct_feedback_state_keys() {
    let src = "search synth, filter\n\
let a = noise(_id: \"na\")\n\
let b = noise(_id: \"nb\")\n\
a().feedback(_id: \"fa\").write(o0)\n\
b().feedback(_id: \"fb\").write(o1)\n\
render(o0)\n";
    let graph = graph_of(src);
    assert_eq!(
        element_keys(&graph),
        vec![
            ("fa".to_owned(), "id_fa@filter.feedback".to_owned()),
            ("fb".to_owned(), "id_fb@filter.feedback".to_owned()),
            ("na".to_owned(), "id_na@synth.noise".to_owned()),
            ("nb".to_owned(), "id_nb@synth.noise".to_owned()),
        ]
    );
    assert_eq!(
        element_state_names(&graph),
        vec![
            "id_fa@filter.feedback__selfTex".to_owned(),
            "id_fb@filter.feedback__selfTex".to_owned(),
        ],
        "each labelled feedback keeps its own history surface"
    );
}

/// The same shape for `pointsEmit`: two labelled emissions behind labelled
/// noise heads keep separate `global_xyz`/`global_vel`/`global_rgba` state.
#[test]
fn distinct_let_bound_ids_keep_distinct_points_emit_state_keys() {
    let src = "search synth, points, render\n\
seed 7\n\
let e = noise(_id: \"ne\")\n\
let f = noise(_id: \"nf\")\n\
e().pointsEmit(_id: \"pe\").life().pointsRender().write(o0)\n\
f().pointsEmit(_id: \"pf\").life().pointsRender().write(o1)\n\
render(o0)\n";
    let graph = graph_of(src);
    assert_eq!(
        element_keys(&graph),
        vec![
            ("ne".to_owned(), "id_ne@synth.noise".to_owned()),
            ("nf".to_owned(), "id_nf@synth.noise".to_owned()),
            ("pe".to_owned(), "id_pe@render.pointsEmit".to_owned()),
            ("pf".to_owned(), "id_pf@render.pointsEmit".to_owned()),
        ]
    );
    let mut expected = Vec::new();
    for label in ["pe", "pf"] {
        for slot in ["global_xyz", "global_vel", "global_rgba", "stateSize"] {
            expected.push(format!("{slot}_id_{label}@render.pointsEmit"));
        }
    }
    expected.sort();
    assert_eq!(
        element_state_names(&graph),
        expected,
        "each labelled emission keeps its own particle state"
    );
}

/// The same `let`-bound labelled element invoked twice: the frontend rejects
/// the second use with S011 (and reports nothing else) for feedback chains and
/// for pointsEmit chains alike.
#[test]
fn repeated_let_bound_id_is_s011() {
    let registry = Registry::with_catalog();
    let feedback = "search synth, filter\n\
let a = noise(_id: \"na\")\n\
a().write(o0)\n\
a().write(o1)\n\
render(o0)\n";
    let emit = "search synth, points, render\n\
seed 7\n\
let e = noise(_id: \"ne\")\n\
e().pointsEmit().life().pointsRender().write(o0)\n\
e().pointsEmit().life().pointsRender().write(o1)\n\
render(o0)\n";
    for (src, label) in [(feedback, "na"), (emit, "ne")] {
        // The frontend reports exactly one S011 at the `let` that holds the id.
        let program =
            compile(src, &registry).unwrap_or_else(|err| panic!("compile failed:\n{src}\n{err}"));
        let frontend = program.get("diagnostics").as_array().unwrap();
        let codes: Vec<&str> = frontend
            .iter()
            .filter_map(|d| d.get("code").as_str())
            .collect();
        assert_eq!(codes, vec!["S011"], "codes for {src:?}: {frontend:?}");
        assert_eq!(frontend[0].get("severity").as_str(), Some("error"));
        assert_eq!(frontend[0].get("identifier").as_str(), Some(label));
        assert_eq!(
            frontend[0].get("message").as_str(),
            Some(
                format!(
                    "_id: \"{label}\" is in a 'let' value used more than once, \
so its uses would share one id"
                )
                .as_str()
            ),
            "{frontend:?}"
        );

        // The error stops the graph: `compile_graph` throws that one diagnostic.
        let err = compile_graph(src, &registry, &CompileOptions::default())
            .err()
            .unwrap_or_else(|| panic!("compile_graph must reject a second use:\n{src}"));
        let thrown = match err {
            JsError::Thrown(value) => value,
            other => panic!("expected a thrown diagnostic payload, got {other:?}"),
        };
        assert_eq!(thrown.get("code").as_str(), Some("ERR_COMPILATION_FAILED"));
        let diags = thrown.get("diagnostics").as_array().unwrap();
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].get("code").as_str(), Some("S011"));
        assert_eq!(diags[0].get("identifier").as_str(), Some(label));
    }
}
