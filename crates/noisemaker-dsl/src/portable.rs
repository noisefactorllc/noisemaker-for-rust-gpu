//! Port of `CanvasRenderer.registerPortableEffect` (`renderer/canvas.js`):
//! user-defined effects ("Portable" definitions: plain JSON with their own
//! shader sources) registered at runtime into the `user` namespace.
//!
//! A Portable definition is the JSON form of an effect definition (`func` or
//! `name`, `globals`, `passes`, `textures`, ...) with its shaders already
//! loaded under `shaders[program].wgsl` (and/or `.glsl`). Registration checks
//! the registration inputs (not shader compilation or backend support) and
//! fails with the reference's `Portable effect: ...` messages before it
//! changes any registry; then it registers the effect exactly as the host
//! registers a catalog effect, under `user.<func>` and `user/<func>`, keeping
//! any built-in effect that already owns the bare name `<func>`, merging its
//! choice enums under `user.<func>.<param>` and making `user.<func>` a
//! starter when the definition says so or none of its passes reads a
//! pipeline input. A name can be registered once per registry: the
//! reference's registries are shared within a JavaScript realm, and a
//! [`Registry`] is one realm's registries.

use std::rc::Rc;

use crate::canvas::is_valid_identifier;

/// Check if a `search user` program can call `name()` as an effect. Keywords,
/// surface references (o1, s1, vol2, ...) and the calls that the parser turns
/// into other nodes (osc, midi, audio, read, read3d, from) cannot be called.
fn parses_as_user_effect_call(name: &str) -> bool {
    let source = format!("search user\n{name}()");
    let chain = (|| -> Option<Value> {
        let tokens = crate::lexer::lex(&source).ok()?;
        let program = crate::parser::parse(&tokens).ok()?;
        let plans = program.get("plans");
        let first = plans.at(0);
        Some(first.get("chain").clone())
    })();
    chain.is_some_and(|chain| {
        chain.as_array().is_some_and(|items| {
            items.len() == 1
                && items[0].get("type").as_str() == Some("Call")
                && items[0].get("name").as_str() == Some(name)
        })
    })
}
use crate::effect::effect_instance;
use crate::error::JsError;
use crate::js::{is_finite_number, trim};
use crate::registry::{EffectEntry, Registry};
use crate::unparser::jsv::{entries, get_opt, values};
use crate::value::{Object, Value};

/// The keys a Portable definition may not use anywhere
/// (`Object.getOwnPropertyNames(Object.prototype)` and `prototype`): the
/// operator and enum registries are object trees, and these keys would reach
/// their prototypes.
pub const PORTABLE_RESERVED_KEYS: &[&str] = &[
    "constructor",
    "__defineGetter__",
    "__defineSetter__",
    "hasOwnProperty",
    "__lookupGetter__",
    "__lookupSetter__",
    "isPrototypeOf",
    "propertyIsEnumerable",
    "toString",
    "valueOf",
    "__proto__",
    "toLocaleString",
    "prototype",
];

/// The pass inputs that make a Portable effect a chain filter rather than a
/// starter (`pipelineInputs` of `registerPortableEffect`).
pub const PORTABLE_PIPELINE_INPUTS: &[&str] = &[
    "inputTex",
    "inputTex3d",
    "inputGeo",
    "inputXyz",
    "inputVel",
    "inputRgba",
    "src",
    "o0",
    "o1",
    "o2",
    "o3",
    "o4",
    "o5",
    "o6",
    "o7",
];

/// The namespace Portable effects are registered in.
pub const PORTABLE_NAMESPACE: &str = "user";

/// Portable package format marker.
pub const PORTABLE_FORMAT: &str = "noisemaker-portable-effect";

/// Maximum Portable package format version supported by this engine.
pub const PORTABLE_VERSION: u32 = 2;

const ALLOWED_PORTABLE_INCLUDES: &[&str] = &["shared/hash.glsl", "shared/hash.wgsl"];

fn fail(message: impl AsRef<str>) -> JsError {
    JsError::error(format!("Portable effect: {}", message.as_ref()))
}

/// `value !== null && typeof value === 'object' && !Array.isArray(value)`.
fn is_record(value: &Value) -> bool {
    matches!(value, Value::Object(_))
}

/// `typeof source === 'string' && source.trim().length > 0`.
fn has_source(source: &Value) -> bool {
    matches!(source, Value::String(s) if !trim(s).is_empty())
}

/// The first reserved key of the definition tree, visited as the reference
/// visits it (a stack of objects; each object's keys in order).
fn first_reserved_key(definition: &Value) -> Option<String> {
    let mut pending: Vec<&Value> = vec![definition];
    while let Some(value) = pending.pop() {
        let children: Vec<(String, &Value)> = match value {
            Value::Object(o) => o.iter().map(|(k, v)| (k.clone(), v)).collect(),
            Value::Array(a) => a
                .iter()
                .enumerate()
                .map(|(i, v)| (i.to_string(), v))
                .collect(),
            _ => continue,
        };
        for (key, child) in children {
            if PORTABLE_RESERVED_KEYS.contains(&key.as_str()) {
                return Some(key);
            }
            if matches!(child, Value::Object(_) | Value::Array(_)) {
                pending.push(child);
            }
        }
    }
    None
}

/// `shaders[program][language]` of a validated pass.
fn shader_source(shaders: &Value, program: &str, language: &str) -> Value {
    get_opt(&get_opt(shaders, program), language)
}

/// `JSON.stringify` of a package value, for the version diagnostic.
fn json_value(value: &Value) -> String {
    match value {
        Value::Number(n) if n.fract() == 0.0 && n.is_finite() => format!("{}", *n as i64),
        Value::Number(n) => format!("{n}"),
        Value::String(s) => format!("\"{s}\""),
        Value::Bool(b) => format!("{b}"),
        Value::Null => "null".to_owned(),
        other => format!("{other:?}"),
    }
}

/// Read a Portable package into the runtime form before registration, as
/// `normalizePortableDefinition` does: a package keyed by name without the
/// format marker, a wrong marker, or an unsupported version is refused with
/// the reader's diagnostic before any registry change; a version 2 package
/// (a correct marker and `version` 2) must carry `passes` keyed by name and
/// is read into the legacy array form in key order, each pass named by its
/// key, with the marker keys (`format`, `version`) removed. A package without
/// the marker and with `passes` in another form is returned unchanged; the
/// checks of `check_definition` then report it as before.
fn normalize_package(definition: &Value) -> Result<Value, JsError> {
    let Value::Object(fields) = definition else {
        return Ok(definition.clone());
    };
    let format = get_opt(definition, "format");
    if format.is_undefined() {
        // A package without the marker is the legacy form: returned as it is,
        // and the checks of `check_definition` (its keyed-passes message among
        // them) apply as before.
        return Ok(definition.clone());
    }
    if format.as_str() != Some(PORTABLE_FORMAT) {
        return Err(fail(format!(
            "format must be \"{PORTABLE_FORMAT}\" (format)"
        )));
    }
    let version = get_opt(definition, "version");
    if version.is_undefined() {
        return Err(fail(format!(
            "a package with a format marker states version {PORTABLE_VERSION} (version)"
        )));
    }
    if version.as_f64() != Some(PORTABLE_VERSION as f64) {
        return Err(fail(format!(
            "version {} is not supported; this core reads version {PORTABLE_VERSION}. \
             A legacy package carries neither format nor version (version)",
            json_value(&version)
        )));
    }
    let invalid_passes = |array: bool| {
        fail(format!(
            "{} (passes)",
            if array {
                "passes is an array, the legacy form; in version 2 it is an object keyed by pass name: \
                 { \"main\": { \"program\": \"...\" } }"
            } else {
                "passes must be a non-empty object keyed by pass name: \
                 { \"main\": { \"program\": \"...\" } }"
            }
        ))
    };
    let Value::Object(passes) = get_opt(definition, "passes") else {
        return Err(invalid_passes(matches!(
            get_opt(definition, "passes"),
            Value::Array(_)
        )));
    };
    let entries: Vec<(String, &Value)> = passes
        .iter()
        .map(|(name, pass)| (name.clone(), pass))
        .collect();
    if entries.is_empty() {
        return Err(invalid_passes(false));
    }
    for (name, pass) in &entries {
        if let Some(named) = get_opt(pass, "name").as_str() {
            if named != name {
                return Err(fail(format!(
                    "passes.{name}.name must equal its key, or be left out (passes.{name}.name)"
                )));
            }
        }
    }
    let list: Vec<Value> = entries
        .into_iter()
        .map(|(name, pass)| {
            let mut entry = Object::new();
            entry.insert("name", Value::from(name.as_str()));
            if let Value::Object(fields) = pass {
                for (key, value) in fields.iter() {
                    if key != "name" {
                        entry.insert(key.clone(), value.clone());
                    }
                }
            }
            Value::Object(entry)
        })
        .collect();
    let mut normalized = fields.clone();
    normalized.remove("format");
    normalized.remove("version");
    normalized.insert("passes", Value::Array(list));
    Ok(Value::Object(normalized))
}

/// The checks of `registerPortableEffect`, in its order, before any registry
/// changes; returns the effect's function name.
fn check_definition(registry: &Registry, definition: &Value) -> Result<String, JsError> {
    if !is_record(definition) {
        return Err(fail("expected a definition object"));
    }
    let member = |key: &str| get_opt(definition, key);
    let namespace = member("namespace");
    let passes = member("passes");
    let shaders = member("shaders");
    let globals = member("globals");
    let starter = member("starter");
    if matches!(passes, Value::Object(_)) && member("format").is_undefined() {
        return Err(fail(
            "passes is keyed by name, the version 2 form, but the package has no format marker; add \"format\": \"noisemaker-portable-effect\" and \"version\": 2 (format)",
        ));
    }
    let func = match member("func") {
        Value::Undefined | Value::Null => member("name"),
        func => func,
    };
    let func = match &func {
        Value::String(f) if is_valid_identifier(f) => f.clone(),
        _ => return Err(fail("func must be a DSL identifier")),
    };
    if !parses_as_user_effect_call(&func) {
        return Err(fail(format!("reserved func {func}")));
    }
    if PORTABLE_RESERVED_KEYS.contains(&func.as_str()) {
        return Err(fail(format!("reserved func {func}")));
    }
    if let Some(key) = first_reserved_key(definition) {
        return Err(fail(format!("reserved metadata key {key}")));
    }
    if !namespace.is_undefined() && namespace.as_str() != Some(PORTABLE_NAMESPACE) {
        return Err(fail("namespace must be user"));
    }
    let format = member("format");
    if !format.is_undefined() && format.as_str() != Some(PORTABLE_FORMAT) {
        return Err(fail(format!(
            "unsupported Portable format (expected {PORTABLE_FORMAT})"
        )));
    }
    for version_field in ["version", "formatVersion"] {
        let ver = member(version_field);
        if !ver.is_undefined() {
            let valid = matches!(
                ver,
                Value::Number(n)
                    if n.is_finite()
                        && n.fract() == 0.0
                        && n >= 1.0
                        && n <= PORTABLE_VERSION as f64
            );
            if !valid {
                return Err(fail(format!(
                    "unsupported Portable {version_field} (supported: 1..={PORTABLE_VERSION})"
                )));
            }
        }
    }
    if let Some(first_err) = crate::tiling_spec::validate_tiling_declaration(definition)
        .into_iter()
        .next()
    {
        return Err(fail(first_err));
    }
    let loop_level = member("loopLevel");
    if !loop_level.is_undefined() && !matches!(loop_level.as_str(), Some("noise" | "exact")) {
        return Err(fail("loopLevel must be 'noise' or 'exact'"));
    }
    let includes = member("includes");
    if !includes.is_undefined() {
        let Value::Array(items) = includes else {
            return Err(fail("includes must be an array of strings"));
        };
        let mut seen_includes = std::collections::HashSet::new();
        for item in items {
            let Some(path) = item.as_str() else {
                return Err(fail("includes entries must be strings"));
            };
            if !ALLOWED_PORTABLE_INCLUDES.contains(&path) {
                return Err(fail(format!("unknown shader include '{path}'")));
            }
            if !seen_includes.insert(path.to_owned()) {
                return Err(fail(format!("duplicate shader include '{path}'")));
            }
        }
    }
    if !starter.is_undefined() && !matches!(starter, Value::Bool(_)) {
        return Err(fail("starter must be boolean"));
    }
    for field in ["onInit", "onUpdate", "onDestroy", "asyncInit"] {
        let value = member(field);
        if !value.is_undefined() && !matches!(value, Value::Function(_)) {
            return Err(fail(format!("{field} must be a function")));
        }
    }
    let passes = match &passes {
        Value::Array(p) if !p.is_empty() => p,
        _ => return Err(fail("passes must be a nonempty array")),
    };
    if !is_record(&shaders) {
        return Err(fail("loaded shaders are required"));
    }
    for pass in passes {
        let program = match get_opt(pass, "program") {
            Value::String(p) if is_record(pass) && !p.is_empty() => p,
            _ => return Err(fail("each pass must name a program")),
        };
        for field in ["inputs", "outputs"] {
            let bindings = get_opt(pass, field);
            if !bindings.is_undefined()
                && (!is_record(&bindings) || values(&bindings).iter().any(|v| !has_source(v)))
            {
                return Err(fail(format!(
                    "pass {field} must map names to nonempty texture references"
                )));
            }
        }
        if PORTABLE_RESERVED_KEYS.contains(&program.as_str()) {
            return Err(fail(format!("reserved program name {program}")));
        }
        let source = get_opt(&shaders, &program);
        if !is_record(&source)
            || ![get_opt(&source, "glsl"), get_opt(&source, "wgsl")]
                .iter()
                .any(has_source)
        {
            return Err(fail(format!("missing shader source for {program}")));
        }
    }
    let program_of = |pass: &Value| {
        get_opt(pass, "program")
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };
    for language in ["glsl", "wgsl"] {
        if passes
            .iter()
            .any(|pass| has_source(&shader_source(&shaders, &program_of(pass), language)))
        {
            for pass in passes {
                let program = program_of(pass);
                if !has_source(&shader_source(&shaders, &program, language)) {
                    return Err(fail(format!(
                        "missing {language} shader source for {program}"
                    )));
                }
            }
        }
    }
    if !globals.is_undefined()
        && (!is_record(&globals) || values(&globals).iter().any(|spec| !is_record(spec)))
    {
        return Err(fail("globals must contain parameter objects"));
    }
    for (key, spec) in entries(&globals) {
        let inherits_seed = get_opt(&spec, "inheritsSeed");
        if !inherits_seed.is_undefined() && !matches!(inherits_seed, Value::Bool(true)) {
            return Err(fail(format!("inheritsSeed for {key} must be true")));
        }
        let unset = get_opt(&spec, "unset");
        if !unset.is_undefined()
            && !matches!(unset.as_str(), Some("chain" | "black" | "own" | "named"))
        {
            return Err(fail(format!(
                "unset for {key} must be 'chain', 'black', 'own', or 'named'"
            )));
        }
        let choices = get_opt(&spec, "choices");
        if choices.is_undefined() {
            continue;
        }
        let strings = get_opt(&spec, "type").as_str() == Some("string");
        let bad_value = |value: &Value| {
            !value.is_null()
                && if strings {
                    !matches!(value, Value::String(_))
                } else {
                    !is_finite_number(value)
                }
        };
        if !is_record(&choices) || values(&choices).iter().any(bad_value) {
            return Err(fail(format!(
                "choices for {key} must map names to {} or null",
                if strings { "strings" } else { "numbers" }
            )));
        }
    }
    let aliases = member("paramAliases");
    if !aliases.is_undefined() {
        return Err(fail("paramAliases is no longer supported"));
    }
    if registry
        .get_effect(&format!("{PORTABLE_NAMESPACE}.{func}"))
        .is_some()
        || registry
            .get_effect(&format!("{PORTABLE_NAMESPACE}/{func}"))
            .is_some()
    {
        return Err(fail(format!("user.{func} is already registered")));
    }
    Ok(func)
}

/// The `starter` of a validated definition: the explicit value, else whether
/// no pass reads a pipeline input.
fn infer_starter(definition: &Value) -> bool {
    if let Value::Bool(starter) = get_opt(definition, "starter") {
        return starter;
    }
    let Value::Array(passes) = get_opt(definition, "passes") else {
        return true;
    };
    !passes.iter().any(|pass| {
        values(&get_opt(pass, "inputs")).iter().any(|input| {
            input
                .as_str()
                .is_some_and(|i| PORTABLE_PIPELINE_INPUTS.contains(&i))
        })
    })
}

impl Registry {
    /// `registerPortableEffect(definition)`: validate a Portable definition
    /// (its shader sources already loaded under `shaders`) and register it as
    /// `user.<func>`. Returns the registered effect (namespace `user`, name
    /// `<func>`, its `Effect` instance with `shaders` and `starter`), which
    /// is also appended to [`Registry::loaded`].
    ///
    /// Fails with `Error: Portable effect: <reason>` and no registry change
    /// when the definition is not an object, `func` (or `name`) is not a DSL
    /// identifier or is reserved, a key anywhere in it is reserved
    /// ([`PORTABLE_RESERVED_KEYS`]), `namespace` is not `user`, `starter` is
    /// not a boolean, `passes` is empty or names no program, a pass's
    /// `inputs`/`outputs` map to empty texture references, a program has no
    /// shader source (or only some programs have a source in one language),
    /// `globals` holds a non-object, a parameter's `choices` map to values of
    /// the wrong type, `paramAliases` appears, or
    /// `user.<func>` is already registered. A package whose `passes` are keyed
    /// by name without the format marker, with a wrong marker, or with an
    /// unsupported version is refused first, with the reader's diagnostic. A
    /// version 2 package (a correct `format` marker and `version` 2) with
    /// `passes` keyed by name is read into the legacy array form first, each
    /// pass named by its key and the marker keys removed; its registration
    /// then follows the same checks.
    pub fn register_portable_effect(
        &mut self,
        definition: &Value,
    ) -> Result<Rc<EffectEntry>, JsError> {
        // A version 2 package (with the format marker) is read into the runtime
        // form here, before any registry changes. A package without the marker
        // is used as it is, and the checks below apply as before.
        let definition = &normalize_package(definition)?;
        let func = check_definition(self, definition)?;
        let Value::Object(fields) = definition else {
            unreachable!("check_definition accepts records only")
        };
        // new Effect({ ...definition, func, namespace: 'user' })
        let mut config: Object = fields.clone();
        config.insert("func", Value::from(func.as_str()));
        config.insert("namespace", Value::from(PORTABLE_NAMESPACE));
        let mut instance = effect_instance(&config);
        instance.insert("shaders", get_opt(definition, "shaders"));
        let starter = infer_starter(definition);
        if matches!(get_opt(definition, "starter"), Value::Bool(_)) {
            instance.define_hidden("starter", Value::Bool(starter));
        } else {
            instance.insert("starter", Value::Bool(starter));
        }
        let entry = Rc::new(EffectEntry {
            namespace: PORTABLE_NAMESPACE.to_owned(),
            name: func.clone(),
            def: Value::Object(instance),
        });
        // Portable effects belong to user.*; preserve a built-in's bare lookup.
        let previous_bare = self.get_effect(&func).cloned();
        self.register_effect_with_runtime(&entry);
        match previous_bare {
            None => {
                self.unregister_effect(&func);
            }
            Some(previous) => self.register_effect(func.clone(), previous),
        }
        if starter {
            self.register_starter_ops(&[format!("{PORTABLE_NAMESPACE}.{func}")]);
        }
        self.loaded.push(entry.clone());
        Ok(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn definition(func: &str, overrides: &str) -> Value {
        let mut def = Value::from_json(&format!(
            r##"{{
                "namespace": "user", "name": "{func}", "func": "{func}", "globals": {{}},
                "passes": [{{"name": "main", "program": "main", "inputs": {{}}, "outputs": {{"fragColor": "outputTex"}}}}],
                "shaders": {{"main": {{"wgsl": "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>(1.0); }}"}}}}
            }}"##
        ))
        .unwrap();
        if let Value::Object(extra) = Value::from_json(overrides).unwrap() {
            for (k, v) in extra.iter() {
                def.set(k, v.clone());
            }
        }
        def
    }

    #[test]
    fn registers_into_user() {
        let mut reg = Registry::with_catalog();
        let entry = reg
            .register_portable_effect(&definition(
                "portableParams",
                r#"{"globals": {"mode": {"type": "int", "default": 0, "uniform": "mode", "choices": {"Modes:": -1, "Soft Light": 3}}}}"#,
            ))
            .unwrap();
        assert_eq!(entry.id(), "user/portableParams");
        assert!(reg.get_effect("user.portableParams").is_some());
        assert!(reg.get_effect("portableParams").is_none());
        assert!(reg.ops.contains_key("user.portableParams"));
        assert!(reg.is_starter_op("user.portableParams"));
        assert!(!reg.is_starter_op("portableParams"));
        let soft = reg
            .enums
            .get("user")
            .unwrap()
            .get("portableParams")
            .get("mode")
            .get("SoftLight");
        assert_eq!(soft.get("value").as_f64(), Some(3.0));
        let err = reg
            .register_portable_effect(&definition("portableParams", "{}"))
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "Error: Portable effect: user.portableParams is already registered"
        );
    }

    #[test]
    fn rejects_param_aliases() {
        let mut reg = Registry::with_catalog();
        let def = definition(
            "retiredAliasProbe",
            r#"{"globals": {"scaleX": {"type": "float", "default": 1}},
                "paramAliases": {"xScale": "scaleX"}}"#,
        );
        let err = reg.register_portable_effect(&def).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Error: Portable effect: paramAliases is no longer supported"
        );
        assert!(reg.get_effect("user.retiredAliasProbe").is_none());
    }

    #[test]
    fn keeps_bare_builtin() {
        let mut reg = Registry::with_catalog();
        let mut def = definition("noise", "{}");
        def.as_object_mut().unwrap().remove("func");
        let entry = reg.register_portable_effect(&def).unwrap();
        assert_eq!(reg.get_effect("noise").unwrap().namespace, "synth");
        assert!(Rc::ptr_eq(reg.get_effect("user.noise").unwrap(), &entry));
        assert_eq!(entry.def.get("func").as_str(), Some("noise"));
    }

    #[test]
    fn rejects_before_registering() {
        let mut reg = Registry::with_catalog();
        let before = reg.effects.len();
        for (def, message) in [
            (Value::Null, "expected a definition object"),
            (
                definition("bad-name", "{}"),
                "func must be a DSL identifier",
            ),
            (definition("valueOf", "{}"), "reserved func valueOf"),
            (
                definition("x", r#"{"namespace": "synth"}"#),
                "namespace must be user",
            ),
            (
                definition("x", r#"{"starter": "false"}"#),
                "starter must be boolean",
            ),
            (
                definition("x", r#"{"passes": []}"#),
                "passes must be a nonempty array",
            ),
            (
                definition("x", r#"{"shaders": {}}"#),
                "missing shader source for main",
            ),
            (
                definition("x", r#"{"globals": {"m": {"choices": {"toString": 1}}}}"#),
                "reserved metadata key toString",
            ),
            (
                definition("x", r#"{"globals": {"m": {"choices": {"a": "b"}}}}"#),
                "choices for m must map names to numbers or null",
            ),
            (
                definition("x", r#"{"paramAliases": {"old": "absent"}}"#),
                "paramAliases is no longer supported",
            ),
        ] {
            let err = reg.register_portable_effect(&def).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!("Error: Portable effect: {message}")
            );
        }
        assert_eq!(reg.effects.len(), before);
    }

    /// The issue's version 2 package: passes keyed by name, with the format
    /// marker. Registration reads it into the legacy array form and resolves
    /// `user.versionProbe` through the registry.
    #[test]
    fn registers_version_2_named_passes() {
        let mut reg = Registry::with_catalog();
        let def = Value::from_json(
            r##"{
                "format": "noisemaker-portable-effect", "version": 2,
                "name": "versionProbe", "func": "versionProbe",
                "passes": {"main": {"program": "main", "inputs": {}, "outputs": {"fragColor": "outputTex"}}},
                "shaders": {"main": {"wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }}"}}
            }"##,
        )
        .unwrap();
        let entry = reg.register_portable_effect(&def).unwrap();
        assert_eq!(entry.id(), "user/versionProbe");
        assert!(Rc::ptr_eq(
            reg.get_effect("user.versionProbe").unwrap(),
            &entry
        ));
        assert_eq!(entry.def.get("func").as_str(), Some("versionProbe"));
        let Value::Array(passes) = entry.def.get("passes") else {
            panic!("passes must register in the legacy array form")
        };
        assert_eq!(passes.len(), 1);
        assert_eq!(passes[0].get("name").as_str(), Some("main"));
        assert_eq!(passes[0].get("program").as_str(), Some("main"));
        assert!(entry.def.get("format").is_undefined());
        assert!(entry.def.get("version").is_undefined());
        assert!(reg.ops.contains_key("user.versionProbe"));
        assert!(reg.is_starter_op("user.versionProbe"));
    }

    /// The same shader and pass as the version 2 package, in the legacy array
    /// form without the format markers, still registers.
    #[test]
    fn registers_legacy_pass_array_control() {
        let mut reg = Registry::with_catalog();
        let entry = reg
            .register_portable_effect(&definition("versionProbe", "{}"))
            .unwrap();
        assert_eq!(entry.id(), "user/versionProbe");
        assert!(Rc::ptr_eq(
            reg.get_effect("user.versionProbe").unwrap(),
            &entry
        ));
        let Value::Array(passes) = entry.def.get("passes") else {
            panic!("legacy passes must stay an array")
        };
        assert_eq!(passes.len(), 1);
        assert_eq!(passes[0].get("program").as_str(), Some("main"));
    }

    /// A package with an unsupported version is refused before any registry
    /// change, even with passes keyed by name.
    #[test]
    fn rejects_unsupported_version_before_registering() {
        let mut reg = Registry::with_catalog();
        let before = reg.effects.len();
        let def = definition(
            "versionProbe",
            r#"{"format": "noisemaker-portable-effect", "version": 3,
                "passes": {"main": {"program": "main", "inputs": {}, "outputs": {"fragColor": "outputTex"}}}}"#,
        );
        let err = reg.register_portable_effect(&def).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Error: Portable effect: version 3 is not supported; this core reads version 2. \
             A legacy package carries neither format nor version (version)"
        );
        assert_eq!(reg.effects.len(), before);
        assert!(reg.get_effect("user.versionProbe").is_none());
    }

    /// The version 2 forms the reader refuses, as the reference reports them,
    /// with no registry change: passes in the legacy array form, an empty
    /// passes object, and passes keyed by name without the format marker.
    #[test]
    fn rejects_invalid_version_2_forms() {
        let mut reg = Registry::with_catalog();
        let before = reg.effects.len();
        let package = |passes: &str, marker: &str| {
            let body = format!(
                r##"{{{marker}
                    "name": "versionProbe", "func": "versionProbe",
                    "passes": {passes},
                    "shaders": {{"main": {{"wgsl": "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>(1.0); }}"}}}}}}
                "##
            );
            Value::from_json(&body).unwrap()
        };
        let marked = r#""format": "noisemaker-portable-effect", "version": 2,"#;
        for (def, message) in [
            (
                package("[{\"program\": \"main\"}]", marked),
                "passes is an array, the legacy form; in version 2 it is an object keyed by pass name: \
                 { \"main\": { \"program\": \"...\" } } (passes)",
            ),
            (
                package("{}", marked),
                "passes must be a non-empty object keyed by pass name: \
                 { \"main\": { \"program\": \"...\" } } (passes)",
            ),
            (
                package(r#"{"main": {"program": "main"}}"#, ""),
                "passes is keyed by name, the version 2 form, but the package has no format marker; \
                 add \"format\": \"noisemaker-portable-effect\" and \"version\": 2 (format)",
            ),
            (
                package(r#"{"main": {"program": "main", "name": "other"}}"#, marked),
                "passes.main.name must equal its key, or be left out (passes.main.name)",
            ),
        ] {
            let err = reg.register_portable_effect(&def).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!("Error: Portable effect: {message}")
            );
        }
        assert_eq!(reg.effects.len(), before);
        assert!(reg.get_effect("user.versionProbe").is_none());
    }
}
