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
            "tiling": "overlap",
            "tilingReason": "uses 3x3 neighborhood",
            "samplingRadius": 4,
            "loopLevel": "exact",
            "includes": ["shared/hash.wgsl"],
            "cooperatingGroups": [
                { "group": "customGroup", "role": "owner", "resources": { "global_custom": "rw" } }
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
                    "default": "none",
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
            "passes": [
                { "name": "p0", "program": "main", "inputs": { "h": "heightTex" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"##,
    )
    .expect("valid JSON");

    let mut def_for_validator = def.clone();
    if let Value::Object(ref mut obj) = def_for_validator {
        obj.remove("starter");
    }
    let errors = validate_errors(&def_for_validator);
    assert!(
        errors.is_empty(),
        "unexpected validation errors: {errors:?}"
    );

    let entry = reg
        .register_portable_effect(&def)
        .expect("register v2 portable effect");
    assert_eq!(entry.def.get("tiling").as_str(), Some("overlap"));
    assert_eq!(
        entry.def.get("tilingReason").as_str(),
        Some("uses 3x3 neighborhood")
    );
    assert_eq!(entry.def.get("samplingRadius").as_f64(), Some(4.0));
    assert_eq!(entry.def.get("loopLevel").as_str(), Some("exact"));
    assert_eq!(entry.def.get("version").as_f64(), Some(2.0));
    assert_eq!(
        entry.def.get("format").as_str(),
        Some("noisemaker-portable-effect")
    );

    let custom_seed = entry.def.get("globals").get("customSeed");
    let mode = entry.def.get("globals").get("mode");
    assert!(is_seed_param("customSeed", custom_seed));
    assert!(is_seed_param("seed", mode));
    assert!(!is_seed_param("mode", mode));
    assert_eq!(get_uniform_category(custom_seed).as_str(), Some("random"));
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
