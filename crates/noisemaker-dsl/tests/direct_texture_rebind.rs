//! A call saved into a let and passed directly to blendTex uses the effect that its callee names at that point, and draws under the let that saved it.
//! With let a = noise().noise(), let c = a() and let a = noise, blendMode(blendTex: c) reads a noise with seed 32; the noise() before it draws 61.
//!
//! The pinned numbers are checked pass by pass, both for the direct argument
//! and for the same call carried into a chain (`let d = blendMode(blendTex: c)`)
//! or copied first (`let d = c`); both must load texture 32 as well.
//!
//! Without the bare rebind `a` still names a chain, not an effect, so the
//! declaration itself is refused with the pinned `Unknown effect: 'a'`; the
//! comparison against the rebound program is a diagnostic, not a draw. Calling
//! the saved name `c()` stays refused too, and an ordinary saved effect texture
//! stays valid.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph, format_error};
use noisemaker_dsl::{Registry, Value, compile};

/// The saved call passed directly to `blendTex:` after the callee is rebound.
const DIRECT: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
let a = noise\n\
noise().blendMode(blendTex: c).write(o0)\n\
render(o0)\n";

/// The same saved call carried into a second declaration before it is used.
const CARRIED: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
let a = noise\n\
let d = blendMode(blendTex: c)\n\
solid().d().write(o0)\n\
render(o0)\n";

/// The saved call copied into `d` after the rebind, then handed to `blendTex:`.
const COPIED: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
let a = noise\n\
let d = c\n\
solid().blendMode(blendTex: d).write(o0)\n\
render(o0)\n";

/// The same argument with no rebinding at all: `a` names a chain, not an effect.
const UNREBOUND: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
noise().blendMode(blendTex: c).write(o0)\n\
render(o0)\n";

/// The saved name called as an effect after the rebind: still not callable.
const CALLED: &str = "search synth, mixer\nseed 7\n\
let a = noise().noise()\n\
let c = a()\n\
let a = noise\n\
c().write(o0)\n\
render(o0)\n";

/// An ordinary saved effect texture, no rebind anywhere: stays valid.
const ORDINARY: &str = "search synth, mixer\nseed 7\n\
let c = noise()\n\
solid().blendMode(blendTex: c).write(o0)\n\
render(o0)\n";

#[derive(Debug, PartialEq)]
struct Step {
    effect: String,
    seed: Option<f64>,
    inputs: Vec<(String, String)>,
    outputs: Vec<(String, String)>,
}

fn pairs(value: &Value) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = value
        .as_object()
        .map(|map| {
            map.iter()
                .map(|(key, value)| {
                    (
                        key.clone(),
                        value.as_str().map(str::to_owned).unwrap_or_default(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

fn steps(src: &str) -> Vec<Step> {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{}", format_error(&err)));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .map(|pass| Step {
            effect: pass.get("effectKey").as_str().unwrap_or("write").to_owned(),
            seed: pass.get("uniforms").get("seed").as_f64(),
            inputs: pairs(pass.get("inputs")),
            outputs: pairs(pass.get("outputs")),
        })
        .collect()
}

fn binding<'a>(step: &'a Step, name: &str) -> &'a str {
    step.inputs
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
        .unwrap_or_else(|| panic!("{} has no {name} binding: {step:?}", step.effect))
}

fn frag<'a>(step: &'a Step, src: &str) -> &'a str {
    let key = if step.outputs.iter().any(|(name, _)| name == "color") {
        "color"
    } else {
        "fragColor"
    };
    step.outputs
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_str())
        .unwrap_or_else(|| panic!("no output for {}: {step:?} in\n{src}", step.effect))
}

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

/// The saved call handed straight to `blendTex:` resolves the effect its callee
/// names: the noise() before the blend draws 61, the saved call draws 32, and
/// the blend reads each of them through the bindings the graph emitted.
#[test]
fn saved_call_passed_directly_to_blend_keeps_its_own_draw() {
    let steps = steps(DIRECT);
    assert_eq!(
        steps.iter().map(|s| s.effect.as_str()).collect::<Vec<_>>(),
        vec!["synth.noise", "synth.noise", "mixer.blendMode", "write"],
        "steps for:\n{DIRECT}"
    );
    let (outer, saved, blend, write) = (&steps[0], &steps[1], &steps[2], &steps[3]);

    assert_eq!(outer.seed, Some(61.0), "outer noise seed: {DIRECT}");
    assert_eq!(saved.seed, Some(32.0), "saved callee texture: {DIRECT}");
    assert_eq!(saved.effect, "synth.noise", "callee: {DIRECT}");

    // The blend reads the saved producer through `tex` and the chain head
    // through `inputTex`; the two ids are the real passes above, not one copy.
    assert_eq!(binding(blend, "tex"), frag(saved, DIRECT));
    assert_eq!(binding(blend, "inputTex"), frag(outer, DIRECT));
    assert_ne!(
        frag(saved, DIRECT),
        frag(outer, DIRECT),
        "the blend must wire two distinct producers: {blend:?}"
    );
    assert_eq!(blend.seed, Some(32.0), "blend inherits the saved draw");
    assert_eq!(blend.inputs.len(), 2, "blend inputs: {:?}", blend.inputs);

    assert_eq!(
        write.inputs,
        vec![("src".to_owned(), frag(blend, DIRECT).to_owned())]
    );
    assert_eq!(
        write.outputs,
        vec![("color".to_owned(), "global_o0".to_owned())]
    );
}

/// Saving the same `blendMode(blendTex: c)` into `d` and calling it later loads
/// the same texture 32 — the resolution does not depend on the call site.
#[test]
fn carried_saved_call_loads_the_same_texture() {
    let carried = steps(CARRIED);
    assert_eq!(
        carried
            .iter()
            .map(|s| s.effect.as_str())
            .collect::<Vec<_>>(),
        vec!["synth.solid", "synth.noise", "mixer.blendMode", "write"],
        "steps for:\n{CARRIED}"
    );
    let (solid, saved, blend, _write) = (&carried[0], &carried[1], &carried[2], &carried[3]);

    assert_eq!(saved.seed, Some(32.0), "saved callee texture: {CARRIED}");
    assert_eq!(saved.effect, "synth.noise", "callee: {CARRIED}");
    assert_eq!(binding(blend, "tex"), frag(saved, CARRIED));
    assert_eq!(binding(blend, "inputTex"), frag(solid, CARRIED));
    assert_eq!(blend.seed, Some(32.0));
    assert_eq!(blend.inputs.len(), 2, "blend inputs: {:?}", blend.inputs);
}

/// A plain copy `let d = c` made after the rebind still loads texture 32, so
/// copied calls keep working on this path.
#[test]
fn copied_saved_call_after_the_rebind_loads_the_same_texture() {
    let copied = steps(COPIED);
    assert_eq!(
        copied.iter().map(|s| s.effect.as_str()).collect::<Vec<_>>(),
        vec!["synth.solid", "synth.noise", "mixer.blendMode", "write"],
        "steps for:\n{COPIED}"
    );
    let (solid, saved, blend, _write) = (&copied[0], &copied[1], &copied[2], &copied[3]);

    assert_eq!(saved.seed, Some(32.0), "copied callee texture: {COPIED}");
    assert_eq!(binding(blend, "tex"), frag(saved, COPIED));
    assert_eq!(binding(blend, "inputTex"), frag(solid, COPIED));
    assert_eq!(blend.seed, Some(32.0));
}

/// An ordinary saved effect texture with no rebind at all stays valid: one
/// `synth.noise` pass feeds `blendTex:` and the blend inherits its seed.
#[test]
fn ordinary_saved_effect_texture_still_feeds_the_blend() {
    let ordinary = steps(ORDINARY);
    assert_eq!(
        ordinary
            .iter()
            .map(|s| s.effect.as_str())
            .collect::<Vec<_>>(),
        vec!["synth.solid", "synth.noise", "mixer.blendMode", "write"],
        "steps for:\n{ORDINARY}"
    );
    let (solid, saved, blend, _write) = (&ordinary[0], &ordinary[1], &ordinary[2], &ordinary[3]);

    assert_eq!(binding(blend, "tex"), frag(saved, ORDINARY));
    assert_eq!(binding(blend, "inputTex"), frag(solid, ORDINARY));
    assert_eq!(blend.seed, saved.seed, "blend inherits the saved seed");
}

/// Without the rebind `a` names a chain, not an effect: the declaration is
/// refused with the pinned diagnostic, so there is no draw to compare.
#[test]
fn unrebound_saved_call_is_refused_with_unknown_effect_a() {
    let found = diags(UNREBOUND);
    assert_eq!(
        found
            .iter()
            .map(|d| (d.0.as_str(), d.1.as_str(), d.2.as_str(), d.3, d.4))
            .collect::<Vec<_>>(),
        vec![("S001", "a", "Unknown effect: 'a'", Some(4.0), Some(9.0))],
        "diagnostics for:\n{UNREBOUND}"
    );
    let registry = Registry::with_catalog();
    assert!(
        compile_graph(UNREBOUND, &registry, &CompileOptions::default()).is_err(),
        "a graph must not compile with an unknown effect:\n{UNREBOUND}"
    );
}

/// The saved name is still not an effect: `c()` after the rebind is refused and
/// contributes no draw.
#[test]
fn calling_the_saved_call_after_the_rebind_stays_unknown_effect() {
    let found = diags(CALLED);
    let unknown: Vec<&Diag> = found.iter().filter(|d| d.0 == "S001").collect();
    assert_eq!(
        unknown.len(),
        1,
        "expected exactly one S001 for calling the saved name: {found:?}"
    );
    let (code, identifier, message, line, column) = unknown[0];
    assert_eq!(code, "S001");
    assert_eq!(
        identifier, "c",
        "S001 must name the called binding: {found:?}"
    );
    assert!(
        message.contains("Unknown effect"),
        "S001 message: {message:?} in {found:?}"
    );
    assert_eq!((*line, *column), (Some(6.0), Some(1.0)), "{found:?}");
    let registry = Registry::with_catalog();
    assert!(
        compile_graph(CALLED, &registry, &CompileOptions::default()).is_err(),
        "a graph must not compile with an unknown effect:\n{CALLED}"
    );
}
