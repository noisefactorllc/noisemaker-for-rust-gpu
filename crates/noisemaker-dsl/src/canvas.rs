//! The free helpers `renderer/canvas.js` exports next to `CanvasRenderer`:
//! parameter cloning, DSL identifiers and enum names, and the classification
//! of effect definitions the demo UI and the host use (starter, mixer, 3D
//! generator or processor, volume and geometry parameters).
//!
//! The reference helpers take an effect record (`{namespace, name,
//! instance}`); these take the definition instance (`instance`, an
//! [`crate::registry::EffectEntry`]'s `def`). Definitions are read with
//! JavaScript property semantics; a malformed definition (a `null` parameter
//! spec, a non-array `passes`), where the reference would throw a
//! `TypeError` from inside the helper, reads as having no such member.

use crate::js::is_js_whitespace;
use crate::unparser::jsv::{entries, get_opt, json_stringify, values};
use crate::value::Value;

/// Known 3D generator effects (`KNOWN_3D_GENERATORS`): they initialize their
/// own volumes.
pub const KNOWN_3D_GENERATORS: &[&str] = &[
    "noise3d",
    "cell3d",
    "shape3d",
    "fractal3d",
    "flythrough3d",
    "cellularAutomata3d",
    "reactionDiffusion3d",
    "heightmap3d",
];

/// Known 3D processor effects (`KNOWN_3D_PROCESSORS`): they modify volumes and
/// need `inputTex3d`.
pub const KNOWN_3D_PROCESSORS: &[&str] = &[
    "flow3d",
    "palette3d",
    "render3d",
    "renderLit3d",
    "renderCubemap3d",
    "renderCubemapSurface",
    "renderLandscape3d",
];

/// The pass inputs that make an effect a chain filter (`isStarterEffect`).
const STARTER_PIPELINE_INPUTS: &[&str] = &[
    "inputTex",
    "inputTex3d",
    "o0",
    "o1",
    "o2",
    "o3",
    "o4",
    "o5",
    "o6",
    "o7",
];

/// `cloneParamValue(value)`: arrays are copied, objects deep-copied through
/// `JSON.parse(JSON.stringify(value))` (so `undefined` members and functions
/// are dropped and non-finite numbers become `null`), anything else is
/// returned as is.
pub fn clone_param_value(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.clone()),
        Value::Object(_) => json_stringify(value)
            .and_then(|text| Value::from_json(&text).ok())
            .unwrap_or_else(|| value.clone()),
        other => other.clone(),
    }
}

/// `isValidIdentifier(name)`: `/^[a-zA-Z_][a-zA-Z0-9_]*$/`, a name the DSL
/// accepts unquoted.
pub fn is_valid_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// `sanitizeEnumName(name)`: whitespace runs removed with the next character
/// upper-cased (`"Cell Scale"` → `"CellScale"`), characters outside
/// `[a-zA-Z0-9_]` dropped; `None` when the result is not an identifier.
/// Whitespace is the regular-expression class `\s`.
pub fn sanitize_enum_name(name: &str) -> Option<String> {
    // name.replace(/\s+(.)/g, (_, c) => c.toUpperCase()).replace(/\s+/g, '')
    let chars: Vec<char> = name.chars().collect();
    let mut result = String::new();
    let mut i = 0;
    while i < chars.len() {
        if is_js_whitespace(chars[i]) {
            let mut j = i;
            while j < chars.len() && is_js_whitespace(chars[j]) {
                j += 1;
            }
            if j < chars.len() {
                result.extend(chars[j].to_uppercase());
                i = j + 1;
            } else {
                i = j;
            }
        } else {
            result.push(chars[i]);
            i += 1;
        }
    }
    let result: String = result
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    is_valid_identifier(&result).then_some(result)
}

fn primary_surface_param(def: &Value) -> Option<Value> {
    let globals = get_opt(def, "globals");
    let tex = get_opt(&globals, "tex");
    if get_opt(&tex, "type").as_str() == Some("surface") {
        return Some(tex);
    }
    entries(&globals)
        .into_iter()
        .find_map(|(_, spec)| (get_opt(&spec, "type").as_str() == Some("surface")).then_some(spec))
}

/// `hasTexSurfaceParam(effect)`: the effect has a surface input.
pub fn has_tex_surface_param(def: &Value) -> bool {
    primary_surface_param(def).is_some()
}

/// `hasExplicitTexParam(effect)`: the primary surface needs an explicit input.
pub fn has_explicit_tex_param(def: &Value) -> bool {
    primary_surface_param(def)
        .is_some_and(|spec| get_opt(&spec, "default").as_str() != Some("inputTex"))
}

/// The definition's passes (`instance.passes || []`).
fn passes(def: &Value) -> Vec<Value> {
    match get_opt(def, "passes") {
        Value::Array(passes) => passes,
        _ => Vec::new(),
    }
}

/// `needsInputTex3d(effect)`: a pass reads `inputTex3d` (3D consumers).
pub fn needs_input_tex3d(def: &Value) -> bool {
    passes(def).iter().any(|pass| {
        let inputs = get_opt(pass, "inputs");
        inputs.is_truthy()
            && values(&inputs)
                .iter()
                .any(|v| v.as_str() == Some("inputTex3d"))
    })
}

/// `instance.outputTex3d && list.includes(instance.func)`. The reference
/// returns the falsy `outputTex3d` operand itself when the effect has none;
/// callers use the result as a boolean.
fn is_known_3d(def: &Value, list: &[&str]) -> bool {
    get_opt(def, "outputTex3d").is_truthy()
        && get_opt(def, "func")
            .as_str()
            .is_some_and(|f| list.contains(&f))
}

/// `is3dGenerator(effect)`: a known 3D generator with a 3D output.
pub fn is_3d_generator(def: &Value) -> bool {
    is_known_3d(def, KNOWN_3D_GENERATORS)
}

/// `is3dProcessor(effect)`: a known 3D processor with a 3D output.
pub fn is_3d_processor(def: &Value) -> bool {
    is_known_3d(def, KNOWN_3D_PROCESSORS)
}

/// The result of `getVolGeoParams`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VolGeoParams {
    /// The first parameter of type `volume`.
    pub vol_param: Option<String>,
    /// The first parameter of type `geometry`.
    pub geo_param: Option<String>,
}

impl VolGeoParams {
    /// `{volParam, geoParam}` (`null` when absent).
    pub fn to_value(&self) -> Value {
        let mut o = crate::value::Object::new();
        let opt = |p: &Option<String>| p.as_deref().map_or(Value::Null, Value::from);
        o.insert("volParam", opt(&self.vol_param));
        o.insert("geoParam", opt(&self.geo_param));
        Value::Object(o)
    }
}

/// `getVolGeoParams(effect)`: the first `volume` and `geometry` parameters.
pub fn get_vol_geo_params(def: &Value) -> VolGeoParams {
    let globals = get_opt(def, "globals");
    let mut out = VolGeoParams::default();
    if !globals.is_truthy() {
        return out;
    }
    for (key, spec) in entries(&globals) {
        let ty = get_opt(&spec, "type");
        if ty.as_str() == Some("volume") && out.vol_param.is_none() {
            out.vol_param = Some(key.clone());
        }
        if ty.as_str() == Some("geometry") && out.geo_param.is_none() {
            out.geo_param = Some(key);
        }
    }
    out
}

/// `isStarterEffect(effect)`: no pass reads a pipeline input (`inputTex`,
/// `inputTex3d`, `o0`..`o7`), so the effect can begin a chain. An effect
/// without passes is a starter.
pub fn is_starter_effect(def: &Value) -> bool {
    let passes = passes(def);
    if passes.is_empty() {
        return true;
    }
    !passes.iter().any(|pass| {
        // `Object.values(pass.inputs)`: an array's `inputs` enumerates its
        // indices, so `inputs: ['inputTex']` is a pipeline read too.
        let inputs = get_opt(pass, "inputs");
        inputs.is_truthy()
            && values(&inputs).iter().any(|v| {
                v.as_str()
                    .is_some_and(|s| STARTER_PIPELINE_INPUTS.contains(&s))
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize() {
        assert_eq!(
            sanitize_enum_name("Cell Scale").as_deref(),
            Some("CellScale")
        );
        assert_eq!(sanitize_enum_name("a  b c").as_deref(), Some("aBC"));
        assert_eq!(sanitize_enum_name("3d"), None);
        assert_eq!(sanitize_enum_name("x-y"), Some("xy".into()));
        // `\s` includes U+FEFF and excludes U+0085.
        assert_eq!(sanitize_enum_name("a\u{feff}b").as_deref(), Some("aB"));
        assert_eq!(sanitize_enum_name("a\u{85}b").as_deref(), Some("ab"));
        assert_eq!(
            sanitize_enum_name("soft ßtep").as_deref(),
            Some("softSStep")
        );
    }

    fn starter(passes: &str) -> bool {
        is_starter_effect(&Value::from_json(passes).unwrap())
    }

    #[test]
    fn starter_boundaries() {
        // No passes, or an empty/non-object `inputs`, reads as a starter.
        assert!(starter("{}"));
        assert!(starter(r#"{"passes": []}"#));
        assert!(starter(r#"{"passes": [{}]}"#));
        assert!(starter(r#"{"passes": [{"inputs": {}}]}"#));
        // A non-array `passes`, a non-object `inputs`: no pipeline input seen.
        assert!(starter(r#"{"passes": "o3"}"#));
        assert!(starter(r#"{"passes": [{"inputs": "o3"}]}"#));
        // Only an exact pipeline name marks a chain filter.
        for p in ["inputTex", "inputTex3d", "o0", "o7"] {
            assert!(!starter(&format!(
                r#"{{"passes": [{{"inputs": {{"a": "{p}"}}}}]}}"#
            )));
        }
        for p in ["o8", "o10", "O3", "o-1", "_tmp", "global_x", ""] {
            assert!(
                starter(&format!(r#"{{"passes": [{{"inputs": {{"a": "{p}"}}}}]}}"#)),
                "{p:?} is not a pipeline input"
            );
        }
        // Any single pass reading a pipeline input is enough.
        assert!(!starter(
            r#"{"passes": [{"inputs": {"a": "o3"}}, {"inputs": {"a": "_tmp"}}]}"#
        ));
        assert!(!starter(
            r#"{"passes": [{"inputs": {"a": null}}, {"inputs": {"b": "o1"}}]}"#
        ));
        // Array `inputs` enumerate indices and are scanned too.
        assert!(!starter(r#"{"passes": [{"inputs": ["inputTex"]}]}"#));
        assert!(starter(r#"{"passes": [{"inputs": []}]}"#));
    }

    #[test]
    fn known_3d_boundaries() {
        let generator = |json: &str| is_3d_generator(&Value::from_json(json).unwrap());
        let proc3d = |json: &str| is_3d_processor(&Value::from_json(json).unwrap());
        // A zero-sized output object is still truthy: the guard is the output's
        // presence, not its dimensions.
        assert!(generator(
            r#"{"func": "noise3d", "outputTex3d": {"width": 0, "height": 0}}"#
        ));
        // Any falsy output disables the classification.
        for v in ["0", "false", "\"\"", "null"] {
            assert!(!generator(&format!(
                r#"{{"func": "noise3d", "outputTex3d": {v}}}"#
            )));
        }
        assert!(!generator(r#"{"func": "noise3d"}"#));
        // The function name is matched exactly, without trimming or folding.
        assert!(!generator(r#"{"func": "Noise3D", "outputTex3d": 1}"#));
        assert!(!generator(r#"{"func": " noise3d ", "outputTex3d": 1}"#));
        // Generators and processors are disjoint lists.
        assert!(generator(r#"{"func": "heightmap3d", "outputTex3d": 1}"#));
        assert!(!generator(r#"{"func": "render3d", "outputTex3d": 1}"#));
        assert!(proc3d(r#"{"func": "render3d", "outputTex3d": true}"#));
        assert!(!proc3d(r#"{"func": "noise3d", "outputTex3d": true}"#));
    }

    #[test]
    fn vol_geo_params_boundaries() {
        let params = |json: &str| get_vol_geo_params(&Value::from_json(json).unwrap());
        // Absent or non-object `globals` yields both members null.
        assert_eq!(params("{}"), VolGeoParams::default());
        assert_eq!(params(r#"{"globals": []}"#), VolGeoParams::default());
        assert_eq!(
            params(r#"{"globals": {"x": null}}"#),
            VolGeoParams::default()
        );
        // First match wins, in property order (array-index keys first).
        let p = params(
            r#"{"globals": {"b": {"type": "geometry"}, "a": {"type": "volume"},
                "c": {"type": "volume"}, "d": {"type": "geometry"}}}"#,
        );
        assert_eq!(p.vol_param.as_deref(), Some("a"));
        assert_eq!(p.geo_param.as_deref(), Some("b"));
        let p = params(r#"{"globals": {"2": {"type": "volume"}, "b": {"type": "geometry"}}}"#);
        assert_eq!(p.vol_param.as_deref(), Some("2"));
        assert_eq!(p.geo_param.as_deref(), Some("b"));
        // Only one kind present leaves the other null.
        let p = params(r#"{"globals": {"a": {"type": "volume"}}}"#);
        assert_eq!(p.vol_param.as_deref(), Some("a"));
        assert_eq!(p.geo_param, None);
        // The `to_value` form spells absent members as null.
        assert_eq!(
            VolGeoParams::default().to_value().to_json().as_deref(),
            Some(r#"{"volParam":null,"geoParam":null}"#)
        );
    }

    #[test]
    fn tex_param_boundaries() {
        let explicit = |json: &str| has_explicit_tex_param(&Value::from_json(json).unwrap());
        let has_any = |json: &str| has_tex_surface_param(&Value::from_json(json).unwrap());
        // A surface with no `default` needs an explicit input.
        assert!(explicit(r#"{"globals": {"tex": {"type": "surface"}}}"#));
        // Only the `inputTex` default is implicit; `none` and outputs are not.
        assert!(!explicit(
            r#"{"globals": {"tex": {"type": "surface", "default": "inputTex"}}}"#
        ));
        assert!(explicit(
            r#"{"globals": {"tex": {"type": "surface", "default": "none"}}}"#
        ));
        assert!(explicit(
            r#"{"globals": {"tex": {"type": "surface", "default": "o1"}}}"#
        ));
        // A non-surface `tex` member does not shadow a later surface param.
        assert!(has_any(
            r#"{"globals": {"tex": {"type": "float"}, "s": {"type": "surface", "default": "inputTex"}}}"#
        ));
        assert!(!explicit(
            r#"{"globals": {"tex": {"type": "float"}, "s": {"type": "surface", "default": "inputTex"}}}"#
        ));
        // A null `tex` spec is skipped, not a panic.
        assert!(has_any(
            r#"{"globals": {"tex": null, "s": {"type": "surface", "default": "inputTex"}}}"#
        ));
        assert!(!has_any(r#"{"globals": {"tex": {"type": "float"}}}"#));
        assert!(!has_any("{}"));
    }

    #[test]
    fn identifier_boundaries() {
        // Empty, leading-digit and leading-punctuation names are not identifiers.
        assert!(!is_valid_identifier(""));
        assert!(is_valid_identifier("_"));
        assert!(is_valid_identifier("a"));
        assert!(is_valid_identifier("_9"));
        assert!(!is_valid_identifier("9a"));
        assert!(!is_valid_identifier("$a"));
        // Interior characters must be alphanumeric or `_`, with no trimming.
        assert!(is_valid_identifier("a_0"));
        assert!(!is_valid_identifier("a-b"));
        assert!(!is_valid_identifier("a b"));
        assert!(!is_valid_identifier(" a"));
        assert!(!is_valid_identifier("a "));
        // Non-ASCII letters are outside `[a-zA-Z0-9_]`.
        assert!(!is_valid_identifier("é"));
        assert!(!is_valid_identifier("aé"));
    }

    #[test]
    fn needs_input_tex3d_boundaries() {
        let needs = |json: &str| needs_input_tex3d(&Value::from_json(json).unwrap());
        // No passes, non-array passes, or absent/falsy `inputs`.
        assert!(!needs("{}"));
        assert!(!needs(r#"{"passes": {}}"#));
        assert!(!needs(r#"{"passes": [{}]}"#));
        assert!(!needs(r#"{"passes": [{"inputs": null}]}"#));
        assert!(!needs(r#"{"passes": [{"inputs": 0}]}"#));
        // Only the exact name counts; 2D `inputTex` and outputs do not.
        for v in ["inputTex", "inputTex3D", "o0", ""] {
            assert!(
                !needs(&format!(r#"{{"passes": [{{"inputs": {{"a": "{v}"}}}}]}}"#)),
                "{v:?} is not a 3D consumer"
            );
        }
        assert!(needs(r#"{"passes": [{"inputs": {"a": "inputTex3d"}}]}"#));
        // A later pass is enough; array `inputs` are enumerated like an object.
        assert!(needs(
            r#"{"passes": [{"inputs": {"a": "o1"}}, {"inputs": {"b": "inputTex3d"}}]}"#
        ));
        assert!(needs(r#"{"passes": [{"inputs": ["inputTex3d"]}]}"#));
        assert!(!needs(r#"{"passes": [{"inputs": []}]}"#));
    }

    #[test]
    fn clone_param() {
        let v = Value::from_json(r#"{"a": [1, 2], "b": {"c": "d"}}"#).unwrap();
        assert_eq!(clone_param_value(&v), v);
        // Scalars and null pass through unchanged; arrays are copied.
        for v in [Value::Null, Value::Bool(true), Value::Number(1.5)] {
            assert_eq!(clone_param_value(&v), v);
        }
        assert_eq!(
            clone_param_value(&Value::String("x".into())).as_str(),
            Some("x")
        );
        let mut o = crate::value::Object::new();
        o.insert("u", Value::Undefined);
        o.insert("n", Value::Number(f64::NAN));
        let cloned = clone_param_value(&Value::Object(o));
        assert!(!cloned.as_object().unwrap().contains_key("u"));
        assert!(cloned.get("n").is_null());
    }
}
