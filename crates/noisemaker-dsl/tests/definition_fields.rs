use noisemaker_dsl::effect::{get_uniform_category, is_seed_param};
use noisemaker_dsl::effect_validator::validate_effect_definition;
use noisemaker_dsl::{Registry, Value};

fn validate_errors(def: &Value) -> Vec<String> {
    validate_effect_definition(def)
        .expect("validate")
        .as_array()
        .expect("error array")
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect()
}

// The definition validator checks the runtime form: no marker keys, no
// starter, passes in the array form the reader reads them into.
fn runtime_form(def: &Value) -> Value {
    let mut runtime = def.clone();
    if let Value::Object(ref mut obj) = runtime {
        obj.remove("starter");
        obj.remove("format");
        obj.remove("version");
        if let Some(Value::Object(keyed)) = obj.get("passes").cloned() {
            let passes: Vec<Value> = keyed
                .iter()
                .map(|(name, pass)| {
                    let mut entry = Value::Object(Default::default());
                    entry.set("name", Value::from(name.as_str()));
                    if let Value::Object(fields) = pass {
                        for (key, value) in fields.iter() {
                            entry.set(key, value.clone());
                        }
                    }
                    entry
                })
                .collect();
            obj.insert("passes", Value::Array(passes));
        }
    }
    runtime
}

#[test]
fn moved_catalog_effects_keep_legacy_call_sites_on_the_same_passes() {
    let registry = Registry::with_catalog();
    let options = CompileOptions::default();
    let program = |namespace, func, args| {
        format!(
            "search synth, {namespace}\nnoise(seed: 1).write(o0)\ngradient(seed: 1).{func}({args}).write(o1)\nrender(o1)\n"
        )
    };
    for (func, namespace, old_args, new_args) in [
        ("cellRefract", "filter", "", ""),
        ("coalesce", "mixer", "tex: o0", "blendTex: o0"),
        ("composite", "mixer", "tex: o0", "blendTex: o0"),
        ("kaleido", "filter", "", ""),
        ("refract", "filter", "", ""),
    ] {
        let old_key = format!("classicNoisedeck/{func}");
        let new_key = format!("{namespace}/{func}");
        assert!(registry.get_effect(&old_key).is_none());
        assert_eq!(registry.get_effect(&new_key).unwrap().id(), new_key);
        let canonical = compile_graph(&program(namespace, func, new_args), &registry, &options)
            .unwrap_or_else(|error| panic!("{new_key}: {error:?}"));
        let legacy = compile_graph(
            &program("classicNoisedeck", func, old_args),
            &registry,
            &options,
        )
        .unwrap_or_else(|error| panic!("{old_key}: {error:?}"));
        assert_eq!(
            legacy.get("passes").to_json(),
            canonical.get("passes").to_json(),
            "{old_key}"
        );
    }
}

#[test]
fn portable_v2_definition_fields_register_validate_and_preserve_metadata() {
    let mut reg = Registry::with_catalog();
    let def = Value::from_json(
        r##"{
            "format": "noisemaker-portable-effect",
            "version": 2,
            "name": "MetaEffect",
            "func": "metaEffect",
            "namespace": "user",
            "starter": true,
            "tiling": "none",
            "tilingReason": "uses shared global state",
            "loopLevel": "exact",
            "includes": ["shared/hash.wgsl"],
            "cooperatingGroups": [
                { "group": "customGroup", "role": "owner", "resources": { "global_custom": "read-write" } }
            ],
            "textures": {
                "global_custom": { "width": 64, "height": 64, "format": "rgba16f" }
            },
            "globals": {
                "customSeed": {
                    "type": "int",
                    "default": 7,
                    "uniform": "customSeed",
                    "inheritsSeed": true,
                    "ui": { "category": "random", "control": "slider" }
                },
                "heightTex": {
                    "type": "surface",
                    "default": "inputTex",
                    "unset": "chain",
                    "ui": { "category": "inputs", "control": "surface" }
                },
                "mode": {
                    "type": "int",
                    "default": 0,
                    "uniform": "mode",
                    "choices": { "alpha": 0, "beta": 1 },
                    "displayOrder": ["#Primary", "alpha", "beta"]
                }
            },
            "shaders": {
                "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" }
            },
            "passes": {
                "p0": { "program": "main", "inputs": { "h": "heightTex" }, "outputs": { "fragColor": "outputTex" } }
            }
        }"##,
    )
    .expect("valid JSON");

    let def_for_validator = runtime_form(&def);
    let errors = validate_errors(&def_for_validator);
    assert!(
        errors.is_empty(),
        "unexpected validation errors: {errors:?}"
    );

    let entry = reg
        .register_portable_effect(&def)
        .expect("register v2 portable effect");
    assert_eq!(entry.def.get("tiling").as_str(), Some("none"));
    assert_eq!(
        entry.def.get("tilingReason").as_str(),
        Some("uses shared global state")
    );
    assert_eq!(entry.def.get("loopLevel").as_str(), Some("exact"));
    // The reader registers the version 2 package in the runtime form: the
    // marker keys do not belong to the effect definition.
    assert!(entry.def.get("version").is_undefined());
    assert!(entry.def.get("format").is_undefined());
    let Value::Array(passes) = entry.def.get("passes") else {
        panic!("keyed passes must register in the legacy array form")
    };
    assert_eq!(passes[0].get("name").as_str(), Some("p0"));

    let custom_seed = entry.def.get("globals").get("customSeed");
    let mode = entry.def.get("globals").get("mode");
    assert!(is_seed_param("customSeed", custom_seed));
    assert!(is_seed_param("seed", mode));
    assert!(!is_seed_param("mode", mode));
    assert_eq!(get_uniform_category(custom_seed).as_str(), Some("random"));

    let overlap_def = Value::from_json(
        r##"{
            "format": "noisemaker-portable-effect",
            "version": 2,
            "name": "OverlapEffect",
            "func": "overlapEffect",
            "namespace": "user",
            "tiling": "overlap",
            "samplingRadius": { "max": [{ "px": 4, "renderScale": true }, { "param": "radius", "scale": 2, "add": 1, "min": 0, "max": 32, "abs": true }] },
            "loopLevel": "noise",
            "globals": {
                "radius": { "type": "float", "default": 2.0, "uniform": "radius" }
            },
            "shaders": {
                "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" }
            },
            "passes": {
                "p0": { "program": "main", "inputs": {}, "outputs": { "fragColor": "outputTex" } }
            }
        }"##,
    )
    .expect("valid overlap JSON");
    assert!(validate_errors(&runtime_form(&overlap_def)).is_empty());
    let overlap_entry = reg
        .register_portable_effect(&overlap_def)
        .expect("register overlap effect");
    assert_eq!(overlap_entry.def.get("tiling").as_str(), Some("overlap"));
}

#[test]
fn authoritative_sampling_radius_and_tiling_contradictions() {
    let make = |func: &str, body: &str| {
        Value::from_json(&format!(
            r#"{{
                "format": "noisemaker-portable-effect",
                "version": 2,
                "name": "{func}",
                "func": "{func}",
                "namespace": "user",
                {body}
                "shaders": {{ "main": {{ "wgsl": "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>(1.0); }}" }} }}
            }}"#
        ))
        .expect("valid JSON")
    };

    let bad_cases = [
        (
            "tilingReasonNoTiling",
            r#""tilingReason": "x", "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "radiusNoTiling",
            r#""samplingRadius": 2, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "exactNonZeroRadius",
            r#""tiling": "exact", "samplingRadius": 1, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "exactWithReason",
            r#""tiling": "exact", "tilingReason": "nope", "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "overlapWithReason",
            r#""tiling": "overlap", "samplingRadius": 2, "tilingReason": "nope", "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "overlapMissingRadius",
            r#""tiling": "overlap", "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "noneMissingReason",
            r#""tiling": "none", "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "noneWithRadius",
            r#""tiling": "none", "tilingReason": "ok", "samplingRadius": 0, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "mixedRadiusForm",
            r#""tiling": "overlap", "samplingRadius": {"px": 2, "param": "r"}, "globals": {"r": {"type": "float", "default": 1}}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "unknownPxKey",
            r#""tiling": "overlap", "samplingRadius": {"px": 2, "extra": 1}, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "unknownParam",
            r#""tiling": "overlap", "samplingRadius": {"param": "missing"}, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "minGtMax",
            r#""tiling": "overlap", "samplingRadius": {"param": "r", "min": 10, "max": 5}, "globals": {"r": {"type": "float", "default": 1}}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "combineExtraKey",
            r#""tiling": "overlap", "samplingRadius": {"max": [{"px": 1}], "scale": 2}, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "combineEmpty",
            r#""tiling": "overlap", "samplingRadius": {"sum": []}, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "exactPersistent",
            r#""tiling": "exact", "textures": {"st": {"width": "screen", "height": "screen", "persistent": true}}, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "exactGlobal",
            r#""tiling": "exact", "textures": {"global_st": {"width": "screen", "height": "screen"}}, "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "exactFeedback",
            r#""tiling": "exact", "globals": {}, "passes": [{"name":"p0","program":"main","inputs":{"p":"feedback"},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "exactDrawPoints",
            r#""tiling": "exact", "globals": {}, "passes": [{"name":"p0","program":"main","drawMode":"points","inputs":{},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
        (
            "exactFrameHistory",
            r#""tiling": "exact", "textures": {"buf": {"width": "screen", "height": "screen"}}, "globals": {}, "passes": [{"name":"step","program":"main","inputs":{"p":"buf"},"outputs":{"fragColor":"buf"}},{"name":"out","program":"main","inputs":{"s":"buf"},"outputs":{"fragColor":"outputTex"}}],"#,
        ),
    ];

    for (name, body) in bad_cases {
        let def = make(name, body);
        let errs = validate_errors(&def);
        assert!(
            !errs.is_empty(),
            "validate_effect_definition should reject {name}"
        );
        let mut reg = Registry::with_catalog();
        assert!(
            reg.register_portable_effect(&def).is_err(),
            "register_portable_effect should reject {name}"
        );
    }
}

#[test]
fn portable_refuses_unsupported_format_version_and_invalid_2x_fields() {
    let base = |extra: &str| {
        Value::from_json(&format!(
            r#"{{
                "name": "BadMeta",
                "func": "badMeta",
                "namespace": "user",
                {extra}
                "globals": {{}},
                "shaders": {{ "main": {{ "wgsl": "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>(1.0); }}" }} }},
                "passes": [{{ "name": "p0", "program": "main", "inputs": {{}}, "outputs": {{ "fragColor": "outputTex" }} }}]
            }}"#
        ))
        .expect("valid JSON")
    };

    let rejected = [
        r#""version": 3,"#,
        r#""formatVersion": 3,"#,
        r#""version": 0,"#,
        r#""version": 2.5,"#,
        r#""format": "unknown-format","#,
        r#""tiling": "bogus","#,
        r#""loopLevel": "bogus","#,
        r#""includes": ["../secret.wgsl"],"#,
        r#""includes": ["shared/hash.wgsl", "shared/hash.wgsl"],"#,
    ];

    for extra in rejected {
        let mut reg = Registry::with_catalog();
        let def = base(extra);
        assert!(
            reg.register_portable_effect(&def).is_err(),
            "expected register_portable_effect to fail closed for {extra}"
        );
    }

    // Also verify validate_effect_definition flags formatVersion > 2, invalid tiling,
    // invalid loopLevel, invalid unset, and inheritsSeed: false.
    let future_ver = base(r#""formatVersion": 3,"#);
    let errs = validate_errors(&future_ver);
    assert!(
        errs.iter().any(|e| e.contains("formatVersion")),
        "expected formatVersion error, got: {errs:?}"
    );

    let bad_global = Value::from_json(
        r#"{
            "name": "BadGlobal",
            "func": "badGlobal",
            "namespace": "user",
            "globals": {
                "seed2": { "type": "int", "default": 1, "uniform": "seed2", "inheritsSeed": false },
                "gain": { "type": "float", "default": 1.0, "uniform": "gain", "unset": "chain" }
            },
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [{ "name": "p0", "program": "main", "inputs": {}, "outputs": { "fragColor": "outputTex" } }]
        }"#,
    )
    .unwrap();
    let errs = validate_errors(&bad_global);
    assert!(errs.iter().any(|e| e.contains("inheritsSeed")), "{errs:?}");
    assert!(errs.iter().any(|e| e.contains("unset")), "{errs:?}");
}
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
