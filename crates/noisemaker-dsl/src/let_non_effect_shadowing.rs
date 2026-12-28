//! Let-resolution contract (2.x `b7183c17`): a `let` shadows a catalog effect
//! only when the bound value is an effect call. A numeric, color, oscillator or
//! array binding leaves the catalog effect callable at the chain head and after
//! a dot, while an effect-bound `let` must expand in both positions.
//!
//! Non-vacuity: every non-effect case first proves from the validated program's
//! `vars` that the `let` really bound a value of that kind, then asserts the
//! exact pass list the catalog effect produces with the argument given at the
//! call site, and compares it against the same program with the `let` renamed to
//! a non-catalog name, so the two sources must agree pass for pass. The witness
//! cases at the end prove the same name, bound to an effect, really does shadow
//! (a different pass list after a dot, a compile error at the head), so the
//! non-effect cases cannot pass merely because `let` names are ignored.

use crate::Registry;
use crate::compiler::{CompileOptions, compile_graph, format_error};

/// `(name, expr type)` for every `let` of the validated program.
fn vars(src: &str) -> Vec<(String, String)> {
    let registry = Registry::with_catalog();
    let validated = crate::compile(src, &registry)
        .unwrap_or_else(|err| panic!("front end failed for:\n{src}\n{err:?}"));
    validated
        .get("vars")
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|v| {
            (
                v.get("name").as_str().unwrap_or("?").to_owned(),
                v.get("expr").get("type").as_str().unwrap_or("?").to_owned(),
            )
        })
        .collect()
}

/// The compiled graph, or a panic carrying the compiler's message.
fn graph(src: &str) -> crate::Value {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{}", format_error(&err)))
}

/// `(effectKey, pass name, radiusX uniform)` for every pass that has an effect
/// key, in compile order.
fn passes(src: &str) -> Vec<(String, String, Option<f64>)> {
    let g = graph(src);
    let list = g.get("passes").as_array().cloned().unwrap_or_default();
    let out: Vec<(String, String, Option<f64>)> = list
        .iter()
        .filter_map(|p| {
            Some((
                p.get("effectKey").as_str()?.to_owned(),
                p.get("name").as_str().unwrap_or("?").to_owned(),
                p.get("uniforms").get("radiusX").as_f64(),
            ))
        })
        .collect();
    assert!(!out.is_empty(), "no effect passes compiled for:\n{src}");
    out
}

fn effect_keys(src: &str) -> Vec<String> {
    passes(src).into_iter().map(|(key, _, _)| key).collect()
}

/// The single `synth.noise` pass's `seed` uniform: proof that the catalog
/// effect, not the shadowing `let`, produced it and kept the call's argument.
fn noise_seed(src: &str) -> f64 {
    let g = graph(src);
    let list = g.get("passes").as_array().cloned().unwrap_or_default();
    let seeds: Vec<f64> = list
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .filter_map(|p| p.get("uniforms").get("seed").as_f64())
        .collect();
    assert_eq!(seeds.len(), 1, "expected one synth.noise pass in:\n{src}");
    seeds[0]
}

/// Every blur pass must carry the `radiusX` given at the call site.
fn blur_radii(src: &str) -> Vec<(String, Option<f64>)> {
    passes(src)
        .into_iter()
        .filter(|(key, _, _)| key == "filter.blur")
        .map(|(_, name, radius)| (name, radius))
        .collect()
}

fn assert_bound_as(src: &str, name: &str, kind: &str) {
    let vars = vars(src);
    assert!(
        vars.iter().any(|(n, k)| n == name && k == kind),
        "`let {name}` did not bind a {kind}; vars = {vars:?}\n{src}"
    );
}

/// Renaming the `let` must not change the graph: the control that pins the
/// catalog effect's own passes as the expected result.
fn assert_same_as_renamed(shadowed: &str, renamed: &str) {
    assert_eq!(
        passes(shadowed),
        passes(renamed),
        "renaming the `let` changed the graph\n{shadowed}"
    );
}

#[test]
fn let_non_effect_shadowing_numeric_keeps_catalog_effect_at_chain_head() {
    let src = "search synth\nlet noise = 0.5\nnoise(seed: 11).write(o0)\nrender(o0)\n";
    let renamed = "search synth\nlet level = 0.5\nnoise(seed: 11).write(o0)\nrender(o0)\n";
    assert_bound_as(src, "noise", "Number");
    assert_same_as_renamed(src, renamed);
    assert_eq!(effect_keys(src), vec!["synth.noise".to_owned()], "{src}");
    assert_eq!(noise_seed(src), 11.0, "catalog noise lost its argument");
}

#[test]
fn let_non_effect_shadowing_numeric_keeps_catalog_effect_after_dot() {
    let src =
        "search synth, filter\nlet blur = 0.25\nnoise().blur(radiusX: 7).write(o0)\nrender(o0)\n";
    let renamed = "search synth, filter\nlet strength = 0.25\n\
                   noise().blur(radiusX: 7).write(o0)\nrender(o0)\n";
    assert_bound_as(src, "blur", "Number");
    assert_same_as_renamed(src, renamed);
    assert_eq!(
        effect_keys(src),
        vec![
            "synth.noise".to_owned(),
            "filter.blur".to_owned(),
            "filter.blur".to_owned()
        ],
        "{src}"
    );
    assert_eq!(
        blur_radii(src),
        vec![
            ("blurH".to_owned(), Some(7.0)),
            ("blurV".to_owned(), Some(7.0))
        ],
        "{src}"
    );
}

#[test]
fn let_non_effect_shadowing_color_keeps_catalog_effect_at_chain_head() {
    let src = "search synth\nlet noise = #ff8000\nnoise(seed: 12).write(o0)\nrender(o0)\n";
    let renamed = "search synth\nlet tint = #ff8000\nnoise(seed: 12).write(o0)\nrender(o0)\n";
    assert_bound_as(src, "noise", "Color");
    assert_same_as_renamed(src, renamed);
    assert_eq!(effect_keys(src), vec!["synth.noise".to_owned()], "{src}");
    assert_eq!(noise_seed(src), 12.0, "catalog noise lost its argument");
}

#[test]
fn let_non_effect_shadowing_osc_keeps_catalog_effect_after_dot() {
    let src = "search synth, filter\nlet blur = osc(type: oscKind.triangle, speed: 2)\n\
               noise().blur(radiusX: 4).write(o0)\nrender(o0)\n";
    let renamed = "search synth, filter\nlet wobble = osc(type: oscKind.triangle, speed: 2)\n\
                   noise().blur(radiusX: 4).write(o0)\nrender(o0)\n";
    assert_bound_as(src, "blur", "Oscillator");
    assert_same_as_renamed(src, renamed);
    assert_eq!(
        blur_radii(src),
        vec![
            ("blurH".to_owned(), Some(4.0)),
            ("blurV".to_owned(), Some(4.0))
        ],
        "{src}"
    );
}

#[test]
fn let_non_effect_shadowing_array_keeps_catalog_effect_after_dot() {
    let src = "search synth, filter\nlet blur = [0.1, 0.2, 0.3]\n\
               noise().blur(radiusX: 3).write(o0)\nrender(o0)\n";
    let renamed = "search synth, filter\nlet weights = [0.1, 0.2, 0.3]\n\
                   noise().blur(radiusX: 3).write(o0)\nrender(o0)\n";
    assert_bound_as(src, "blur", "ArrayLiteral");
    assert_same_as_renamed(src, renamed);
    assert_eq!(
        blur_radii(src),
        vec![
            ("blurH".to_owned(), Some(3.0)),
            ("blurV".to_owned(), Some(3.0))
        ],
        "{src}"
    );
}

#[test]
fn let_non_effect_shadowing_bound_effect_expands_at_chain_head() {
    let src = "search synth\nlet t = noise(seed: 21)\nt().write(o0)\nrender(o0)\n";
    assert_bound_as(src, "t", "Call");
    assert_eq!(effect_keys(src), vec!["synth.noise".to_owned()], "{src}");
    assert_eq!(noise_seed(src), 21.0, "bound effect's argument was lost");
}

#[test]
fn let_non_effect_shadowing_bound_effect_expands_when_chained() {
    let src = "search synth, filter\nlet t = blur(radiusX: 2)\nnoise().t().write(o0)\nrender(o0)\n";
    assert_bound_as(src, "t", "Call");
    assert_eq!(
        effect_keys(src),
        vec![
            "synth.noise".to_owned(),
            "filter.blur".to_owned(),
            "filter.blur".to_owned()
        ],
        "{src}"
    );
    assert_eq!(
        blur_radii(src),
        vec![
            ("blurH".to_owned(), Some(2.0)),
            ("blurV".to_owned(), Some(2.0))
        ],
        "{src}"
    );
}

/// Shadow witness at a dot: the same name bound to an effect replaces the
/// catalog effect there, so the non-effect cases above are not vacuous.
#[test]
fn let_non_effect_shadowing_effect_let_replaces_catalog_effect_after_dot() {
    let shadowed =
        "search synth, filter\nlet blur = noise(seed: 5)\nnoise().blur().write(o0)\nrender(o0)\n";
    let unshadowed =
        "search synth, filter\nlet x = noise(seed: 5)\nnoise().blur().write(o0)\nrender(o0)\n";
    assert_bound_as(shadowed, "blur", "Call");
    assert_ne!(
        effect_keys(shadowed),
        effect_keys(unshadowed),
        "an effect-bound `let` did not shadow the catalog effect"
    );
    assert!(
        !effect_keys(shadowed).contains(&"filter.blur".to_owned()),
        "{shadowed}"
    );
}

/// Shadow witness at the head: the same name bound to an effect takes over the
/// call and rejects the chained write, so the head cases above are not vacuous.
#[test]
fn let_non_effect_shadowing_effect_let_shadows_catalog_effect_at_chain_head() {
    let src = "search synth, filter\nlet noise = blur(radiusX: 2)\nnoise().write(o0)\nrender(o0)\n";
    let registry = Registry::with_catalog();
    let err = compile_graph(src, &registry, &CompileOptions::default())
        .expect_err("an effect-bound `let` must shadow the catalog effect at the head");
    let message = format_error(&err);
    assert!(message.contains("write() requires an input"), "{message}");
}
