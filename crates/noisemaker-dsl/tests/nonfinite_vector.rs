//! A nonfinite component in a vector argument (the documented case is
//! `filter.celShading(lightDirection: ...)`) is rejected with one S002 saying a
//! finite number is required, and the parameter falls back to its declared
//! default `[0.5, 0.5, 1]`, for the direct `vec3(...)` form, the `[...]` array
//! form, and either form held by a `let`.

use noisemaker_dsl::{Registry, Value, compile};

const SOURCE: &str = "search synth, filter\n";

fn registry() -> Registry {
    Registry::with_catalog()
}

/// Compile `body` and return `(diagnostics, lightDirection argument)`.
fn compile_light(body: &str) -> (Vec<Value>, Value) {
    let src = format!("{SOURCE}{body}");
    let compiled = compile(&src, &registry())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
    let diagnostics = compiled
        .get("diagnostics")
        .as_array()
        .expect("diagnostics")
        .to_vec();
    let step = compiled
        .get("plans")
        .at(0)
        .get("chain")
        .as_array()
        .expect("chain")
        .iter()
        .find(|step| step.get("op").as_str() == Some("filter.celShading"))
        .expect("a celShading step");
    let arg = step.get("args").get("lightDirection").clone();
    (diagnostics, arg)
}

fn json(value: &Value) -> String {
    value
        .to_json()
        .unwrap_or_else(|| panic!("lightDirection is not JSON-serializable: {value:?}"))
}

/// One S002 naming the parameter, the offending value and the finite-number
/// requirement, and the parameter default in place of the supplied vector.
fn assert_default(body: &str, got: &str) {
    let (diagnostics, arg) = compile_light(body);
    let codes: Vec<&str> = diagnostics
        .iter()
        .filter_map(|d| d.get("code").as_str())
        .collect();
    assert_eq!(codes, ["S002"], "expected one S002 for:\n{body}");
    let message = diagnostics[0]
        .get("message")
        .as_str()
        .expect("diagnostic message");
    assert!(
        message.contains("'lightDirection'"),
        "the diagnostic must name the parameter for:\n{body}\ngot {message}"
    );
    assert!(
        message.contains("requires a finite number"),
        "the diagnostic must require a finite number for:\n{body}\ngot {message}"
    );
    assert!(
        message.contains(&format!("got {got},")),
        "the diagnostic must report the offending value for:\n{body}\ngot {message}"
    );
    assert_eq!(
        json(&arg),
        "[0.5,0.5,1]",
        "the parameter default must replace a nonfinite component for:\n{body}"
    );
}

#[test]
fn nonfinite_vector_components_fall_back_to_default() {
    // Direct `vec3(...)`: nonfinite in the first, in a later, and in the last
    // position.
    for (body, got) in [
        (
            "noise().celShading(lightDirection: vec3(1 / 0, 0, 0)).write(o0)\nrender(o0)\n",
            "Infinity",
        ),
        (
            "noise().celShading(lightDirection: vec3(0.1, 1 / 0, 0.3)).write(o0)\nrender(o0)\n",
            "Infinity",
        ),
        (
            "noise().celShading(lightDirection: vec3(0.1, 0.2, 0 / 0)).write(o0)\nrender(o0)\n",
            "NaN",
        ),
    ] {
        assert_default(body, got);
    }

    // The `[...]` array form, direct and through a `let`. A `let` holding the
    // array reports the nonfinite component as `null`, as the deferred value
    // carries no number.
    for (body, got) in [
        (
            "noise().celShading(lightDirection: [1 / 0, 0, 0]).write(o0)\nrender(o0)\n",
            "Infinity",
        ),
        (
            "noise().celShading(lightDirection: [0.1, 1 / 0, 0.3]).write(o0)\nrender(o0)\n",
            "Infinity",
        ),
        (
            "let d = [1 / 0, 0, 0]\nnoise().celShading(lightDirection: d).write(o0)\nrender(o0)\n",
            "null",
        ),
        (
            "let d = [0.1, 1 / 0, 0.3]\nnoise().celShading(lightDirection: d).write(o0)\nrender(o0)\n",
            "null",
        ),
        (
            "let d = vec3(0.1, 1 / 0, 0.3)\nnoise().celShading(lightDirection: d).write(o0)\nrender(o0)\n",
            "null",
        ),
    ] {
        assert_default(body, got);
    }
}

#[test]
fn finite_vector_components_are_preserved() {
    for body in [
        "noise().celShading(lightDirection: vec3(0.1, 0.2, 0.3)).write(o0)\nrender(o0)\n",
        "noise().celShading(lightDirection: [0.1, 0.2, 0.3]).write(o0)\nrender(o0)\n",
        "let d = vec3(0.1, 0.2, 0.3)\nnoise().celShading(lightDirection: d).write(o0)\nrender(o0)\n",
        "let d = [0.1, 0.2, 0.3]\nnoise().celShading(lightDirection: d).write(o0)\nrender(o0)\n",
    ] {
        let (diagnostics, arg) = compile_light(body);
        assert!(
            diagnostics.is_empty(),
            "expected no diagnostics for:\n{body}\ngot {diagnostics:?}"
        );
        assert_eq!(
            json(&arg),
            "[0.1,0.2,0.3]",
            "supplied components must be preserved for:\n{body}"
        );
    }
}
