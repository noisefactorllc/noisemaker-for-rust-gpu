//! An earlier *partial capture* and an *active recursive texture reference* are
//! different things, and only the second is refused.
//!
//! `let c = noise()` followed by `let c = blendMode(blendTex: c())` is legal: the
//! `blendTex:` argument captures the first `c`, which is a finished `noise()`
//! step, and the two seeds show it — the chain input is the noise seeded 22 and
//! the captured texture is the noise seeded 83. But `let c = blendMode(blendTex:
//! c())` with no earlier `c` points at the let currently being declared. While
//! `c` is being resolved the reference is active; used inside a chain
//! (`noise().c()`) it is refused with S005, unused (`noise().write(o0)`) nothing
//! looks at it and the program compiles, landing on the noise seeded 8.
//!
//! Repeated names and nested effect calls stay legal, so the check must not
//! become a blanket ban. The active form is compiled in a bounded child process
//! so an unguarded resolver blows a stack or spins there instead of the harness.

use std::process::{Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use noisemaker_dsl::Registry;
use noisemaker_dsl::Value;
use noisemaker_dsl::compile;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};

const ACTIVE: &str = "search synth, mixer\nseed 7\nlet c = blendMode(blendTex: c())\nnoise().c().write(o0)\nrender(o0)\n";
/// The same recursive argument, never used: nothing resolves `c`, so it compiles
/// and the only noise is the one the chain emits.
const UNUSED: &str = "search synth, mixer\nseed 7\nlet c = blendMode(blendTex: c())\nnoise().write(o0)\nrender(o0)\n";
/// `c()` is written while `c` still holds the first declaration, so the blend's
/// `tex` is a finished noise, not the let being declared.
const PRIOR_CAPTURE: &str = "search synth, mixer\nseed 7\nlet c = noise()\nlet c = blendMode(blendTex: c())\nnoise().c().write(o0)\nrender(o0)\n";

/// `(code, identifier, line, column)` for every diagnostic, in emitted order.
fn diagnostics(src: &str) -> Vec<(String, String, f64, f64)> {
    let registry = Registry::with_catalog();
    let program = compile(src, &registry).expect("program compiles to a graph with diagnostics");
    program
        .get("diagnostics")
        .as_array()
        .map(|list| {
            list.iter()
                .map(|d| {
                    (
                        d.get("code").as_str().unwrap_or_default().to_owned(),
                        d.get("identifier").as_str().unwrap_or_default().to_owned(),
                        d.get("location").get("line").as_f64().unwrap_or(-1.0),
                        d.get("location").get("column").as_f64().unwrap_or(-1.0),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn codes(src: &str) -> Vec<String> {
    diagnostics(src).into_iter().map(|d| d.0).collect()
}

/// `(effectKey, seed)` per pass, with the final blit spelled `write`.
fn passes(src: &str) -> Vec<(String, Option<f64>)> {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("expansion failed for:\n{src}\n{err}"));
    graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .map(|pass| {
            (
                pass.get("effectKey").as_str().unwrap_or("write").to_owned(),
                pass.get("uniforms").get("seed").as_f64(),
            )
        })
        .collect()
}

/// The `(inputTex, tex)` bindings of the one blend pass, as resource names.
fn blend_inputs(src: &str) -> (String, String) {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("expansion failed for:\n{src}\n{err}"));
    let blend = graph
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .find(|pass| pass.get("effectKey").as_str() == Some("mixer.blendMode"))
        .expect("one blend pass");
    let binding = |name: &str| {
        blend
            .get("inputs")
            .as_object()
            .and_then(|map| map.get(name).and_then(Value::as_str).map(str::to_owned))
            .unwrap_or_else(|| panic!("blend has no {name}: {blend:?}"))
    };
    (binding("inputTex"), binding("tex"))
}

fn noise_seeds(src: &str) -> Vec<f64> {
    passes(src)
        .into_iter()
        .filter(|(effect, _)| effect == "synth.noise")
        .map(|(_, seed)| seed.expect("every noise pass carries a seed"))
        .collect()
}

#[test]
fn active_recursive_arg_is_refused() {
    assert_eq!(
        diagnostics(ACTIVE),
        // `blendMode` at 3:29 of ACTIVE: the identifier, not the whole call.
        vec![("S005".to_owned(), "blendMode".to_owned(), 3.0, 29.0)]
    );
}

#[test]
fn every_active_use_is_refused() {
    let twice = ACTIVE.replace("noise().c().write(o0)", "noise().c().c().write(o0)");
    let found = diagnostics(&twice);
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found.iter().all(|d| d.0 == "S005"), "{found:?}");
    assert!(found.iter().all(|d| d.1 == "blendMode"), "{found:?}");
}

#[test]
fn mutual_recursion_is_refused() {
    let src = "search synth, mixer\nseed 7\nlet c = blendMode(blendTex: d())\nlet d = blendMode(blendTex: c())\nnoise().c().write(o0)\nrender(o0)\n";
    let found = diagnostics(src);
    assert!(
        !found.is_empty(),
        "mutual recursion compiled without a diagnostic"
    );
    assert!(found.iter().all(|d| d.0 == "S005"), "{found:?}");
}

#[test]
fn unused_recursive_arg_compiles_on_the_noise_seeded_8() {
    assert_eq!(codes(UNUSED), Vec::<String>::new());
    // One noise step plus the final blit: the unused `let` adds no pass.
    assert_eq!(
        passes(UNUSED),
        vec![
            ("synth.noise".to_owned(), Some(8.0)),
            ("write".to_owned(), None)
        ],
        "the sole noise must take seed 8, not the 27 seed 7 draws"
    );
}

#[test]
fn earlier_partial_capture_stays_legal() {
    assert_eq!(codes(PRIOR_CAPTURE), Vec::<String>::new());
    // The declared noise, the captured noise, the blend, the blit.
    assert_eq!(passes(PRIOR_CAPTURE).len(), 4);

    let seeds = noise_seeds(PRIOR_CAPTURE);
    assert_eq!(seeds, vec![22.0, 83.0], "noise seeds for:\n{PRIOR_CAPTURE}");

    // Identity, not names: the chain head and the `blendTex:` argument are two
    // different finished noises, and the blend consumed no seed of its own.
    let (input_tex, tex) = blend_inputs(PRIOR_CAPTURE);
    assert_ne!(input_tex, tex, "the two noises must be distinct passes");
    assert_eq!(
        input_tex, "node_0_out",
        "the chain input is the first noise"
    );
    assert_eq!(tex, "node_1_out", "the capture is the earlier noise");
}

#[test]
fn repeated_names_and_nested_effects_stay_legal() {
    let repeated = "search synth, mixer\nseed 7\nlet c = noise()\nlet d = blendMode(blendTex: c())\nnoise().d().d().write(o0)\nrender(o0)\n";
    assert_eq!(codes(repeated), Vec::<String>::new());
    let nested =
        "search synth, mixer\nseed 7\nnoise().blendMode(blendTex: noise()).write(o0)\nrender(o0)\n";
    assert_eq!(codes(nested), Vec::<String>::new());
}

/// The child half of `active_recursive_arg_is_bounded`: it is a plain test so
/// `--exact` can select it, and it does nothing unless the parent asks.
#[test]
fn recursion_child() {
    if std::env::var_os("NM_RECURSION_CHILD").is_none() {
        return;
    }
    let found = diagnostics(ACTIVE);
    assert_eq!(
        found,
        vec![("S005".to_owned(), "blendMode".to_owned(), 3.0, 29.0)],
        "{found:?}"
    );
    println!("RECURSION-CHILD-OK");
}

#[test]
fn active_recursive_arg_is_bounded() {
    let exe = std::env::current_exe().expect("test executable path");
    let mut child = Command::new(exe)
        .args([
            "--exact",
            "recursion_child",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("NM_RECURSION_CHILD", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn the bounded child");
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match child.try_wait().expect("poll the bounded child") {
            Some(_) => break,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("compiling the active recursive argument did not finish in 60s");
            }
            None => sleep(Duration::from_millis(50)),
        }
    }
    let out = child.wait_with_output().expect("child output");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "child failed: {}\n{stdout}\n{stderr}",
        out.status
    );
    assert!(
        stdout.contains("RECURSION-CHILD-OK"),
        "child did not reach the assertion: {stdout}\n{stderr}"
    );
}

/// Guards the helper itself: a graph the resolver must reject really produces
/// an error S005 at `blendMode`, so the assertions above are not vacuous.
#[test]
fn refused_diagnostic_carries_the_called_name() {
    let registry = Registry::with_catalog();
    let program = compile(ACTIVE, &registry).expect("graph with diagnostics");
    let list = program
        .get("diagnostics")
        .as_array()
        .map(|l| l.to_vec())
        .unwrap_or_default();
    let first: &Value = list.first().expect("one diagnostic");
    assert_eq!(first.get("severity").as_str(), Some("error"));
    assert!(
        first
            .get("message")
            .as_str()
            .is_some_and(|m| m.contains("'blendMode'")),
        "{:?}",
        first.get("message").as_str()
    );
}
