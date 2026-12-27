//! A saved noise label reused through a copy keeps its original source
//! position, and a single use of the copy keeps the declaration seed.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::{Registry, compile};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn s011_location(src: &str) -> (f64, f64) {
    let compiled = compile(src, &registry()).expect("compile");
    let diags = compiled.get("diagnostics").as_array().expect("diagnostics");
    assert_eq!(diags.len(), 1, "expected one diagnostic, got {diags:?}");
    assert_eq!(diags[0].get("code").as_str(), Some("S011"));
    let loc = diags[0].get("location");
    let line = loc.get("line").as_f64().expect("line");
    let column = loc.get("column").as_f64().expect("column");
    (line, column)
}

fn noise_seeds(src: &str) -> Vec<f64> {
    let graph = compile_graph(src, &registry(), &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .map(|p| {
            p.get("uniforms")
                .get("seed")
                .as_f64()
                .unwrap_or_else(|| panic!("no seed uniform for:\n{src}"))
        })
        .collect()
}

#[test]
fn reused_saved_noise_label_keeps_original_location() {
    let head = "search synth\nseed 7\nlet a = noise(_id: \"k\")\n";

    let direct = format!("{head}let b = a\na().write(o1)\na().write(o0)\nrender(o0)\n");
    let copied = format!("{head}let b = a\na().write(o1)\nb().write(o0)\nrender(o0)\n");

    assert_eq!(s011_location(&direct), (3.0, 20.0), "direct reuse");
    assert_eq!(s011_location(&copied), (3.0, 20.0), "reuse through a copy");
}

#[test]
fn single_use_of_a_copied_noise_label_keeps_its_seed() {
    let src =
        "search synth\nseed 7\nlet a = noise(_id: \"k\")\nlet b = a\nb().write(o0)\nrender(o0)\n";
    assert_eq!(noise_seeds(src), vec![28.0]);
}
