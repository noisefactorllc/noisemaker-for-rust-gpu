//! Dimension guards: a zero, negative or non-finite size must be reported by
//! the definition validator instead of reaching resource allocation, where a
//! `0x0` (or NaN) buffer, volume atlas or viewport would divide by zero.

use crate::effect_validator::validate_effect_definition;
use crate::value::Value;

fn definition() -> Value {
    Value::from_json(
        r##"{
            "name": "Zero Dim Probe", "namespace": "synth", "func": "zeroDimProbe",
            "description": "Used by the zero-dimension tests", "tags": ["noise"],
            "openCategories": ["general"], "defaultProgram": "search synth\nzeroDimProbe().write(o0)",
            "hidden": false,
            "textures": {"scratch": {"width": 64, "height": "100%", "format": "rgba16f"}},
            "passes": [{
                "name": "render", "program": "probe", "type": "compute",
                "viewport": {"width": 64, "height": 64}
            }]
        }"##,
    )
    .unwrap()
}

fn errors(def: &Value) -> Vec<String> {
    match validate_effect_definition(def).unwrap() {
        Value::Array(items) => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        other => panic!("expected an error array, got {}", other.to_json().unwrap()),
    }
}

fn assert_reported(def: &Value, needle: &str) {
    let errs = errors(def);
    assert!(
        errs.iter().any(|e| e.contains(needle)),
        "expected an error mentioning {needle:?}, got {errs:?}"
    );
}

fn pass_mut(def: &mut Value) -> &mut Value {
    def.get_mut("passes")
        .and_then(Value::as_array_mut)
        .and_then(|p| p.first_mut())
        .expect("definition has a first pass")
}

fn texture_dim(value: Value) -> Value {
    let mut def = definition();
    def.get_mut("textures")
        .unwrap()
        .get_mut("scratch")
        .unwrap()
        .set("width", value);
    def
}

#[test]
fn zero_dim_texture_sizes_are_rejected() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_reported(&texture_dim(Value::Number(bad)), "Texture 'scratch'.width");
    }
    assert_reported(&texture_dim(Value::from("0%")), "invalid percentage");
}

#[test]
fn zero_dim_texture_keyword_and_positive_sizes_stay_valid() {
    assert!(errors(&texture_dim(Value::from("screen"))).is_empty());
    assert!(errors(&texture_dim(Value::Number(16.0))).is_empty());
}

#[test]
fn zero_dim_viewport_sizes_are_rejected() {
    for bad in [0.0, -8.0, f64::NAN, f64::INFINITY] {
        let mut def = definition();
        pass_mut(&mut def).set(
            "viewport",
            Value::from_json(r#"{"width": 64, "height": 64}"#).unwrap(),
        );
        pass_mut(&mut def)
            .get_mut("viewport")
            .unwrap()
            .set("width", Value::Number(bad));
        assert_reported(&def, "viewport.width");
    }
    // The `x/y/w/h` spelling must stay finite.
    let mut def = definition();
    pass_mut(&mut def).set(
        "viewport",
        Value::from_json(r#"{"x": 0, "y": 0, "w": 8, "h": 8}"#).unwrap(),
    );
    pass_mut(&mut def)
        .get_mut("viewport")
        .unwrap()
        .set("w", Value::Number(f64::NAN));
    assert_reported(&def, "viewport.w must be a finite number");
}

#[test]
fn zero_dim_scale_screen_divide_and_clamp_are_rejected() {
    let with = |spec: &str| {
        let mut def = definition();
        def.get_mut("textures")
            .unwrap()
            .get_mut("scratch")
            .unwrap()
            .set("width", Value::from_json(spec).unwrap());
        def
    };
    assert_reported(&with(r#"{"scale": 0}"#), "\"scale\"");
    assert_reported(&with(r#"{"scale": -2}"#), "\"scale\"");
    assert_reported(&with(r#"{"scale": 2, "clamp": {"min": 0}}"#), "clamp.min");
    assert_reported(
        &with(r#"{"screenDivide": "zoom", "default": 0}"#),
        "positive finite number",
    );
    assert_reported(
        &with(r#"{"screenDivide": "zoom", "default": -4}"#),
        "positive finite number",
    );
}

#[test]
fn zero_dim_volume_size_defaults_must_be_finite() {
    // Canonical `effect-validator.js:189-196` checks `default`/`paramDefault`
    // with `!isFiniteNumber(...)` only: zero is a finite number and stays
    // valid, while NaN/Infinity and non-numeric values are rejected.
    let with = |default: Value| {
        let mut def = definition();
        let mut spec = Value::from_json(r#"{"param": "volumeSize", "power": 2}"#).unwrap();
        spec.set("default", default);
        def.get_mut("textures")
            .unwrap()
            .get_mut("scratch")
            .unwrap()
            .set("width", spec);
        def
    };
    assert_reported(&with(Value::Number(f64::NAN)), "must be a finite number");
    assert_reported(
        &with(Value::Number(f64::INFINITY)),
        "must be a finite number",
    );
    assert_reported(&with(Value::from("wide")), "must be a finite number");
    // Zero is finite, so canonical validation accepts it (and 1024 too).
    assert!(errors(&with(Value::Number(0.0))).is_empty());
    assert!(errors(&with(Value::Number(1024.0))).is_empty());
}

#[test]
fn zero_dim_storage_buffer_byte_layout_is_rejected() {
    let with = |layout: &str| {
        let mut def = definition();
        def.set(
            "uniformLayout",
            Value::from_json(&format!(r#"{{"type": "byte", "layout": {layout}}}"#)).unwrap(),
        );
        def
    };
    assert_reported(
        &with(r#"[{"name": "a", "offset": 0, "size": 0, "type": "f32"}]"#),
        "\"size\" must be a positive integer",
    );
    assert_reported(
        &with(r#"[{"name": "a", "offset": -4, "size": 4, "type": "f32"}]"#),
        "\"offset\" must be a non-negative integer",
    );
    assert_reported(
        &with(
            r#"[{"name": "a", "offset": 0, "size": 4, "type": "f32"},
                {"name": "b", "offset": 2, "size": 4, "type": "f32"}]"#,
        ),
        "byte layout conflict",
    );
}

#[test]
fn zero_dim_storage_buffer_byte_layout_accepts_disjoint_entries() {
    let with = |layout: &str| {
        let mut def = definition();
        def.set(
            "uniformLayout",
            Value::from_json(&format!(r#"{{"type": "byte", "layout": {layout}}}"#)).unwrap(),
        );
        def
    };
    assert!(
        errors(&with(
            r#"[{"name": "a", "offset": 0, "size": 4, "type": "f32"},
               {"name": "b", "offset": 4, "size": 4, "type": "f32"}]"#
        ))
        .is_empty()
    );
}

#[test]
fn zero_dim_storage_buffers_must_be_an_object() {
    // Canonical `effect-validator.js:1148-1151` validates `pass.storageBuffers`
    // only as an object: it is an inert pass key with no per-key numeric size
    // guard, so a non-object value is rejected and an object is accepted.
    for bad in [
        Value::Number(3.0),
        Value::from("aux"),
        Value::Array(Vec::new()),
        Value::Null,
    ] {
        let mut def = definition();
        pass_mut(&mut def).set("storageBuffers", bad);
        assert_reported(&def, "\"storageBuffers\" must be an object");
    }
    // An object is accepted as-is, including entry values: `storageBuffers` has
    // no per-key numeric size/offset guard, so a zero-size entry is not an
    // error (adding such a guard would not match the canonical validator).
    for ok in [
        r#"{"aux": 0}"#,
        r#"{"aux": {"size": 0, "offset": 0}}"#,
        r#"{}"#,
    ] {
        let mut def = definition();
        pass_mut(&mut def).set("storageBuffers", Value::from_json(ok).unwrap());
        assert!(
            errors(&def).is_empty(),
            "expected storageBuffers {ok} to be accepted"
        );
    }
}

#[test]
fn zero_dim_compile_keeps_dimension_specs_finite() {
    // Numeric dimension specs, not keywords, are the ones a backend allocates
    // from: zero is finite but still collapses the surface, so it must be
    // rejected alongside negatives and non-finite numbers.
    for bad in [0.0, -0.0, -16.0, f64::NAN, f64::INFINITY] {
        assert_reported(&texture_dim(Value::Number(bad)), "positive finite number");
        let mut def = definition();
        pass_mut(&mut def).set(
            "viewport",
            Value::from_json(r#"{"width": 0, "height": 64}"#).unwrap(),
        );
        assert_reported(&def, "viewport.width");
    }
    // A compiled 3D chain sizes its atlas from a numeric `volumeSize`; whatever
    // survives compilation must be a finite, positive axis.
    let registry = crate::Registry::with_catalog();
    let src = "search synth3d, render\nnoise3d(volumeSize: x16).render3d().write(o0)\nrender(o0)\n";
    let compiled = crate::compile(src, &registry).expect("compile");
    let expansion = crate::expander::expand(
        &compiled,
        &registry,
        &crate::expander::ExpandOptions::default(),
    )
    .expect("expand");
    assert_eq!(
        Value::Array(expansion.errors.clone()).to_json().unwrap(),
        "[]"
    );
    // Atlas axes are dimension objects (`param` + `default`/`paramDefault`,
    // optional `power`/`multiply`): every numeric term that reaches a size
    // computation must be finite and positive.
    let mut seen: Vec<String> = Vec::new();
    for (key, spec) in expansion.texture_specs.iter() {
        for (label, dim) in numeric_dims(spec) {
            for term in ["default", "paramDefault"] {
                if let Some(n) = dim.get(term).as_f64() {
                    assert!(
                        n.is_finite() && n > 0.0,
                        "{key}.{label}.{term} = {n} must be finite and strictly positive"
                    );
                    seen.push(format!("{key}.{label}.{term}"));
                }
            }
        }
    }
    assert!(
        !seen.is_empty(),
        "expected numeric atlas dimension terms, saw {seen:?}"
    );
    // The same numeric spec with a non-finite default must be reported rather
    // than compiled into a NaN-sized atlas.
    let mut zeroed = definition();
    zeroed
        .get_mut("textures")
        .unwrap()
        .get_mut("scratch")
        .unwrap()
        .set(
            "width",
            Value::from_json(r#"{"param": "volumeSize", "default": 1e400}"#).unwrap(),
        );
    assert_reported(&zeroed, "\"default\" must be a finite number");
}

/// The numeric `{width, height, depth}` dimension objects of a texture spec.
fn numeric_dims(spec: &Value) -> Vec<(&'static str, &Value)> {
    ["width", "height", "depth"]
        .into_iter()
        .filter_map(|axis| {
            let dim = spec.get(axis);
            (dim.as_object().is_some() && !dim.get("param").is_undefined()).then_some((axis, dim))
        })
        .collect()
}

#[test]
fn zero_dim_byte_layout_size_offset_edges_are_rejected() {
    // `size`/`offset` are the byte extent a storage buffer is allocated from:
    // a fractional, NaN, infinite or zero extent must not reach the allocator.
    let with = |layout: &str| {
        let mut def = definition();
        def.set(
            "uniformLayout",
            Value::from_json(&format!(r#"{{"type": "byte", "layout": {layout}}}"#)).unwrap(),
        );
        def
    };
    for bad in ["0", "-1", "1.5", "1e400"] {
        assert_reported(
            &with(&format!(
                r#"[{{"name": "a", "offset": 0, "size": {bad}, "type": "f32"}}]"#
            )),
            "\"size\" must be a positive integer",
        );
    }
    for bad in ["-4", "0.5", "1e400"] {
        assert_reported(
            &with(&format!(
                r#"[{{"name": "a", "offset": {bad}, "size": 4, "type": "f32"}}]"#
            )),
            "\"offset\" must be a non-negative integer",
        );
    }
}

#[test]
fn zero_dim_byte_layout_finite_positive_extent_stays_valid() {
    let with = |layout: &str| {
        let mut def = definition();
        def.set(
            "uniformLayout",
            Value::from_json(&format!(r#"{{"type": "byte", "layout": {layout}}}"#)).unwrap(),
        );
        def
    };
    assert!(
        errors(&with(
            r#"[{"name": "a", "offset": 0, "size": 16, "type": "vec4"}]"#
        ))
        .is_empty()
    );
}

#[test]
fn zero_dim_volume_atlas_axes_stay_positive_and_finite() {
    // The 3D atlas packs `size` slices of `size x size`, so a NaN, zero or
    // infinite `volumeSize` would make the atlas 0x0 or NaN.
    let with = |default: &str| {
        let mut def = definition();
        def.get_mut("textures")
            .unwrap()
            .get_mut("scratch")
            .unwrap()
            .set(
                "width",
                Value::from_json(&format!(
                    r#"{{"param": "volumeSize", "power": 2, "default": {default}}}"#
                ))
                .unwrap(),
            );
        def
    };
    for bad in ["null", "[1,2]", "\"64\"", "1e400" /* Infinity */] {
        assert_reported(&with(bad), "must be a finite number");
    }
    // Zero and negative defaults are finite, so canonical validation accepts
    // them; only non-finite / non-numeric values are rejected.
    assert!(errors(&with("0")).is_empty());
    assert!(errors(&with("-64")).is_empty());
    assert!(errors(&with("4096")).is_empty());
    // A viewport dimension object uses the same finite-only `paramDefault`
    // guard: Infinity is rejected, zero stays valid.
    let viewport_with = |default: &str| {
        let mut def = definition();
        pass_mut(&mut def).set(
            "viewport",
            Value::from_json(&format!(
                r#"{{"width": {{"param": "volumeSize", "paramDefault": {default}}}, "height": 64}}"#
            ))
            .unwrap(),
        );
        def
    };
    assert_reported(
        &viewport_with("1e400"),
        "\"paramDefault\" must be a finite number",
    );
    assert!(errors(&viewport_with("0")).is_empty());
}

#[test]
fn zero_dim_compiled_volume_size_uniform_is_positive_and_finite() {
    // The compiled `volumeSize` uniform is the number the atlas size is clamped
    // and multiplied from downstream (`size x size²` slices), so it must never
    // be zero, negative or non-finite when it leaves the compiler.
    let registry = crate::Registry::with_catalog();
    for arg in ["x16", "x32", "x128", "64"] {
        let src = format!(
            "search synth3d, render\nnoise3d(volumeSize: {arg}).render3d().write(o0)\nrender(o0)\n"
        );
        let compiled = crate::compile(&src, &registry).expect("compile");
        let expansion = crate::expander::expand(
            &compiled,
            &registry,
            &crate::expander::ExpandOptions::default(),
        )
        .expect("expand");
        let mut sizes: Vec<f64> = Vec::new();
        for pass in &expansion.passes {
            for (name, value) in pass.get("uniforms").as_object().into_iter().flatten() {
                if !name.starts_with("volumeSize") {
                    continue;
                }
                if let Some(n) = value.as_f64() {
                    assert!(
                        n.is_finite() && n > 0.0,
                        "volumeSize: {arg} produced {name} = {n}, which must be finite and strictly positive"
                    );
                    sizes.push(n);
                }
            }
        }
        assert!(
            !sizes.is_empty(),
            "volumeSize: {arg} produced no numeric volume-size uniform"
        );
    }
}
