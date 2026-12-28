//! Surface read/write diagnostics of the 2.x DSL validator and compiler.
//!
//! Three surfaces, all read off the public `compile()` / `compile_graph()`:
//!
//! * `read(oN)` of a surface no pass writes is not a diagnostic in 2.x. The
//!   read binds the pass input to the global surface name (`global_oN`) and the
//!   graph allocates no texture for it, so the pass samples whatever the host
//!   has there. Only a read target that is not a surface reference at all
//!   (`read(missing)`) draws S001, and the chain is then refused.
//! * `write(o0)` from two chains is likewise not a diagnostic. Both write
//!   passes emit in source order against `global_o0`; the later pass runs last,
//!   so the last writer wins. That order is the pass order of the graph, which
//!   is what makes the sequence deterministic.
//! * A name that is not a surface reference is a parse error, not a validator
//!   diagnostic: `write(buf)` is refused by P005 before validation runs.

use crate::Registry;
use crate::compile;
use crate::compiler::{CompileOptions, compile_graph};
use crate::value::Value;

fn diagnostics(src: &str) -> Vec<(String, String, String)> {
    let registry = Registry::with_catalog();
    let program = compile(src, &registry).expect("compile() returns a validated program");
    program
        .get("diagnostics")
        .as_array()
        .map(|list| list.to_vec())
        .unwrap_or_default()
        .iter()
        .map(|d| {
            (
                d.get("code").as_str().unwrap_or_default().to_owned(),
                d.get("severity").as_str().unwrap_or_default().to_owned(),
                d.get("message").as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

fn graph(src: &str) -> Value {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("expansion failed for:\n{src}\n{err:?}"))
}

fn passes(graph: &Value) -> Vec<Value> {
    graph
        .get("passes")
        .as_array()
        .map(|list| list.to_vec())
        .unwrap_or_default()
}

/// `(output member, texture id)` of every pass that writes a `color` surface.
fn color_writes(graph: &Value) -> Vec<String> {
    passes(graph)
        .iter()
        .filter_map(|pass| {
            let outputs = pass.get("outputs");
            outputs.get("color").as_str().map(|color| {
                format!(
                    "{color}<-{}",
                    pass.get("inputs").get("src").as_str().unwrap_or("")
                )
            })
        })
        .collect()
}

#[test]
fn surface_diagnostics_unwritten_read_binds_the_global_surface() {
    let src = "search synth\nread(o3).write(o0)\nrender(o0)\n";
    assert_eq!(
        diagnostics(src),
        Vec::new(),
        "reading an unwritten surface is legal in 2.x"
    );

    let graph = graph(src);
    assert_eq!(
        color_writes(&graph),
        vec!["global_o0<-global_o3".to_owned()],
        "the read becomes the pass input, named after the surface it reads"
    );
    assert!(
        graph.get("textures").get("global_o3").is_undefined(),
        "no texture is allocated for a surface nothing writes"
    );
}

#[test]
fn surface_diagnostics_read_of_a_non_surface_is_s001() {
    let src = "search synth\nread(missing).write(o0)\nrender(o0)\n";
    let diags = diagnostics(src);
    let read = diags
        .iter()
        .find(|(code, _, _)| code == "S001")
        .unwrap_or_else(|| panic!("expected S001 for read(missing), got {diags:?}"));
    assert_eq!(read.1, "error");
    assert!(
        read.2
            .starts_with("read() requires a valid surface reference"),
        "unexpected message: {}",
        read.2
    );

    let registry = Registry::with_catalog();
    assert!(
        compile_graph(src, &registry, &CompileOptions::default()).is_err(),
        "a refused read must not produce a graph"
    );
}

#[test]
fn surface_diagnostics_duplicate_output_write_is_ordered_by_source() {
    let src = "search synth\nnoise(seed: 1).write(o0)\nnoise(seed: 2).write(o0)\nrender(o0)\n";
    assert_eq!(
        diagnostics(src),
        Vec::new(),
        "two chains writing o0 is legal in 2.x"
    );

    let compiled = graph(src);
    let writes = color_writes(&compiled);
    assert_eq!(
        writes,
        vec![
            "global_o0<-node_0_out".to_owned(),
            "global_o0<-node_2_out".to_owned(),
        ],
        "both writes emit, in source order, so the later one is last"
    );
    // Determinism: a second compile of the same source gives the same order.
    assert_eq!(color_writes(&graph(src)), writes);
}

#[test]
fn surface_diagnostics_named_write_target_is_a_parse_error() {
    let src = "search synth\nnoise(seed: 1).write(buf)\nrender(o0)\n";
    let registry = Registry::with_catalog();
    let err = compile(src, &registry).expect_err("write(buf) names no surface");
    let message = format!("{err:?}");
    assert!(
        message.contains("write() requires an explicit surface reference"),
        "unexpected error: {message}"
    );
}

#[test]
fn surface_diagnostics_duplicate_write_id_is_a_warning_not_an_error() {
    let src = "search synth\nnoise(seed: 1).write(o0, _id: \"a\")\nnoise(seed: 2).write(o0, _id: \"a\")\nrender(o0)\n";
    let diags = diagnostics(src);
    assert_eq!(diags.len(), 1, "one duplicate-_id diagnostic: {diags:?}");
    assert_eq!(diags[0].0, "S010");
    assert_eq!(diags[0].1, "warning");
    assert_eq!(
        color_writes(&graph(src)).len(),
        2,
        "a warning does not remove a pass"
    );
}
