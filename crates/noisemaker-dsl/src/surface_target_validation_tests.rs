//! Expander/compiler surface target validation in the 2.x DSL.
//!
//! A write/read/render target must bind the surface it names, or be refused
//! deterministically; it must never silently fall back to `o0` or to another
//! surface.

use crate::Registry;
use crate::compile;
use crate::compiler::{CompileOptions, compile_graph};
use crate::value::Value;

fn registry() -> Registry {
    Registry::with_catalog()
}

/// `(code, message)` of every diagnostic, in order.
fn diagnostics(src: &str) -> Vec<(String, String)> {
    let program =
        compile(src, &registry()).unwrap_or_else(|err| panic!("compile({src:?}) failed: {err:?}"));
    program
        .get("diagnostics")
        .as_array()
        .map(|list| list.to_vec())
        .unwrap_or_default()
        .iter()
        .map(|d| {
            (
                d.get("code").as_str().unwrap_or_default().to_owned(),
                d.get("message").as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

/// Every output value of every pass, in order.
fn outputs(graph: &Value) -> Vec<String> {
    graph
        .get("passes")
        .as_array()
        .map(|list| list.to_vec())
        .unwrap_or_default()
        .iter()
        .flat_map(|pass| {
            pass.get("outputs")
                .as_object()
                .map(|o| {
                    o.iter()
                        .map(|(_, v)| v.as_str().unwrap_or_default().to_owned())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
        .collect()
}

fn graph_of(src: &str) -> Value {
    compile_graph(src, &registry(), &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile_graph({src:?}) failed: {err:?}"))
}

fn render_surface(graph: &Value) -> String {
    graph
        .get("renderSurface")
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

/// No pass may bind `o0` (or any surface other than the target): every output
/// naming a global equals `global_<target>`, `blits` times.
fn assert_binds_only(graph: &Value, target: &str, src: &str) {
    let values = outputs(graph);
    let expected = format!("global_{target}");
    for value in values.iter().filter(|v| v.starts_with("global_")) {
        assert_eq!(
            value, &expected,
            "{src:?} must not misbind to another surface: {values:?}"
        );
    }
    assert!(
        values.iter().any(|v| v == &expected),
        "a write blit binds {target}: {src:?}: {values:?}"
    );
}

/// An out-of-range output reference is refused by the scanner, at its own
/// position, before any plan exists.
#[test]
fn out_of_range_output_references_are_refused_before_expansion() {
    let cases: [(&str, usize, usize); 5] = [
        (
            "search synth\nnoise(seed: 1).write(o8)\nrender(o0)\n",
            2,
            22,
        ),
        (
            "search synth\nnoise(seed: 1).write(o99)\nrender(o0)\n",
            2,
            22,
        ),
        ("search synth\nread(o8).write(o0)\nrender(o0)\n", 2, 6),
        ("search synth\nnoise(seed: 1).write(o0)\nrender(o8)\n", 3, 8),
        (
            "search synth\nnoise(seed: 1).write(o0).read(o8)\nrender(o0)\n",
            2,
            31,
        ),
    ];
    for (src, line, column) in cases {
        let err = compile(src, &registry())
            .expect_err("an out-of-range surface reference must not compile");
        let message = format!("{err:?}");
        assert!(message.contains("out of range"), "{src:?}: {message}");
        assert!(message.contains("expected o0-o7"), "{src:?}: {message}");
        assert!(
            message.contains(&format!("line {line} col {column}")),
            "reported at the reference: {src:?}: {message}"
        );
        assert!(
            !message.contains("ERR_EXPANSION_FAILED"),
            "refused by the scanner, not by expansion: {src:?}: {message}"
        );
    }
}

/// `render()` binds only an output reference; anything else is refused, so the
/// render target can never default to `o0`.
#[test]
fn render_rejects_every_non_output_target() {
    for target in [
        "", "foo", "o", "none", "geo0", "rgba0", "xyz0", "vel0", "mesh0", "\"o0\"",
    ] {
        let src = format!("search synth\nnoise(seed: 1).write(o0)\nrender({target})\n");
        let err = compile(&src, &registry()).expect_err("render() must refuse a non-output target");
        let message = format!("{err:?}");
        assert!(
            message.contains("Expected output reference in render()"),
            "{src:?}: {message}"
        );
    }
}

/// `read()` naming no surface reports `S001` and builds no plan, rather than
/// substituting a read of `o0`.
#[test]
fn read_of_no_surface_reports_s001_and_binds_no_pass() {
    let src = "search synth\nread(foo).write(o0)\nrender(o0)\n";
    let diags = diagnostics(src);
    assert_eq!(diags[0].0, "S001", "{src:?}: {diags:?}");
    assert_eq!(
        diags[0].1, "read() requires a valid surface reference: '[Read]'",
        "{src:?}"
    );
    assert!(
        compile_graph(src, &registry(), &CompileOptions::default()).is_err(),
        "an invalid read must not produce a graph"
    );
}

/// `write(none)` blits nowhere and renders `none`; an explicit `render()`
/// overrides only the render surface, never the write target.
#[test]
fn write_none_binds_none_and_never_o0() {
    let src = "search synth\nnoise(seed: 1).write(none)\n";
    assert_eq!(diagnostics(src), Vec::new(), "{src:?}");
    let compiled = graph_of(src);
    assert_eq!(render_surface(&compiled), "none", "{src:?}");
    assert_binds_only(&compiled, "none", src);

    let src = "search synth\nnoise(seed: 1).write(none)\nrender(o2)\n";
    let compiled = graph_of(src);
    assert_eq!(render_surface(&compiled), "o2", "{src:?}");
    let values = outputs(&compiled);
    assert!(
        !values.iter().any(|v| v == "global_o0"),
        "write(none) must not bind o0: {src:?}: {values:?}"
    );
}

/// A written agent surface keeps its own name through the expander.
#[test]
fn non_output_surface_targets_keep_their_own_name() {
    for target in ["rgba9", "xyz9", "mesh99"] {
        let src = format!("search synth\nnoise(seed: 1).write({target})\nrender(o1)\n");
        assert_eq!(diagnostics(&src), Vec::new(), "{src:?}");
        let compiled = graph_of(&src);
        assert_eq!(render_surface(&compiled), "o1", "{src:?}");
        assert_binds_only(&compiled, target, &src);
    }
}

/// A `write()` target that names no surface is refused by the parser at the
/// argument, so it is never expanded into a default `o0` write.
#[test]
fn write_rejects_targets_that_are_not_surface_references() {
    for target in ["foo", "o", "o1x", "\"o1\"", "-1", "7", ""] {
        let src = format!("search synth\nnoise(seed: 1).write({target})\nrender(o0)\n");
        let err = compile(&src, &registry()).expect_err("write() must refuse a non-surface target");
        let message = format!("{err:?}");
        assert!(
            message.contains("write() requires an explicit surface reference"),
            "{src:?}: {message}"
        );
        assert!(message.contains("line 2 col 22"), "{src:?}: {message}");
    }
}

/// `read(none)` names no surface: it binds no texture (never the
/// non-existent `global_none`), so the chain has no source and emits no pass,
/// and the render surface stays exactly the surface `render()` names.
#[test]
fn read_none_binds_no_texture_and_keeps_the_render_target() {
    for (src, render) in [
        ("search synth\nread(none).write(o0)\nrender(o0)\n", "o0"),
        ("search synth\nread(none).write(o3)\nrender(o3)\n", "o3"),
        ("search synth\nread(none).write(none)\nrender(o0)\n", "o0"),
    ] {
        assert_eq!(diagnostics(src), Vec::new(), "{src:?}");
        let compiled = graph_of(src);
        let bound = outputs(&compiled);
        assert!(bound.is_empty(), "{src:?} must bind no surface: {bound:?}");
        assert_eq!(render_surface(&compiled), render, "{src:?}");
    }
}

/// `render(o8)` is refused by the scanner with `L004`, naming the reference
/// and the `o0-o7` range, rather than binding the nearest valid surface.
#[test]
fn render_out_of_range_surface_is_refused_with_the_expected_range() {
    let src = "search synth\nnoise(seed: 1).write(o0)\nrender(o8)\n";
    let err = compile(src, &registry()).expect_err("o8 names no surface");
    let message = format!("{err:?}");
    assert!(
        message.contains("'o8' is out of range")
            && message.contains("expected o0-o7")
            && message.contains("line 3 col 8"),
        "unexpected diagnostic: {message}"
    );
}
