//! `nm-dsl` — the DSL tooling of `noisemaker-dsl` on the command line.
//!
//! ```text
//! nm-dsl unparse <program.dsl | compiled.json> [--host]   regenerate DSL source
//! nm-dsl steps <program.dsl | compiled.json>              listSteps() as JSON
//! nm-dsl validate-effect <definition.json> [--instance]   validateEffectDefinition() errors
//! nm-dsl format-error <program.dsl>                       formatDslError() of the compile error
//! nm-dsl cases <resolved.jsonl> --out <results.jsonl> [--rust-frontend]
//! ```
//!
//! `.dsl` inputs are compiled with this crate's frontend (lex, parse,
//! validate); `.json` inputs are compiled programs. `--host` unparses the way
//! the host's program state does (effect definitions from the registry, enum
//! names from the merged enum tree).
//!
//! `cases` runs a case file written by `tools/reference-dsl-tools.mjs` (a
//! `{"setup": [...]}` header, then one case per line) and writes one result
//! record per case in the same tagged JSON encoding, for
//! `parity/check_dsl_tools.mjs` to compare with the reference's records.
//! `--rust-frontend` compiles the cases' DSL sources with this crate's frontend
//! instead of using the reference's compile results.

use std::fs;
use std::process::ExitCode;
use std::rc::Rc;

use noisemaker_dsl::effect_validator::{Definition, validate_definition};
use noisemaker_dsl::error_formatter::{format_dsl_error, is_dsl_syntax_error};
use noisemaker_dsl::registry::EffectEntry;
use noisemaker_dsl::tagged::{decode, decode_members, decode_thrown, encode, error_record};
use noisemaker_dsl::transform::{
    get_compatible_replacements, list_steps, predict_replacement, replace_effect,
};
use noisemaker_dsl::unparser::jsv::{
    cannot_read, not_a_function, object_member, to_property_key, to_string,
};
use noisemaker_dsl::unparser::{
    CustomFormatter, EffectDefLookup, UnparseOptions, apply_parameter_updates, format_value,
    unparse, unparse_call, unparse_chain,
};
use noisemaker_dsl::{JsError, Object, Registry, Stage, Value, run_stage};

// ---------------------------------------------------------------------------
// Registry setup and harness options
// ---------------------------------------------------------------------------

/// Apply a suite's registry mutations (the reference test files' own
/// registrations) on top of the host registration.
fn apply_setup(registry: &mut Registry, setup: &Value) {
    let Value::Array(steps) = setup else {
        return;
    };
    for step in steps {
        let name = || step.get("name").as_str().unwrap_or_default().to_owned();
        match step.get("op").as_str() {
            Some("registerOp") => registry.register_op(name(), decode(step.get("spec"))),
            Some("registerStarterOps") => {
                if let Value::Array(names) = decode(step.get("names")) {
                    let names: Vec<String> = names
                        .iter()
                        .filter_map(|n| n.as_str().map(str::to_owned))
                        .collect();
                    registry.register_starter_ops(&names);
                }
            }
            Some("registerEffect") => {
                let def = decode(step.get("definition"));
                let entry = EffectEntry {
                    namespace: def.get("namespace").as_str().unwrap_or_default().to_owned(),
                    name: def.get("name").as_str().unwrap_or_default().to_owned(),
                    def,
                };
                registry.register_effect(name(), Rc::new(entry));
            }
            Some("registerEffectAlias") => registry.register_effect_alias(
                step.get("opName").as_str().unwrap_or_default(),
                step.get("newName").as_str().unwrap_or_default(),
            ),
            Some("mergeIntoEnums") => {
                if let Value::Object(source) = decode(step.get("source")) {
                    registry.merge_into_enums(&source);
                }
            }
            other => panic!("unknown setup op {other:?}"),
        }
    }
}

/// The named enum trees: the standard enums, and the host's merged tree.
struct Enums {
    std: Rc<Value>,
    host: Rc<Value>,
}

impl Enums {
    fn new(registry: &Registry) -> Self {
        Enums {
            std: Rc::new(Value::Object(registry.std_enums())),
            host: Rc::new(Value::Object(registry.enums.clone())),
        }
    }

    /// `{"$enums": "std" | "host"}` or a literal enum tree.
    fn resolve(&self, v: &Value) -> Rc<Value> {
        match v.get("$enums").as_str() {
            Some("std") => self.std.clone(),
            Some("host") => self.host.clone(),
            Some(other) => panic!("unknown enums source {other}"),
            None => Rc::new(decode(v)),
        }
    }
}

/// `getEffect(name)` with JavaScript Map semantics (only strings match).
fn get_effect(registry: &Registry, name: &str) -> Option<Value> {
    registry.get_effect(name).map(|e| e.def.clone())
}

fn effect_def_lookup<'a>(registry: &'a Registry, spec: &Value) -> EffectDefLookup<'a> {
    match spec.get("kind").as_str() {
        // createEffectDefCallback(getEffect) (demo-ui.js), the ProgramState.toDsl lookup.
        Some("registry") => Rc::new(move |name: &Value, namespace: &Value| {
            if let Value::String(n) = name
                && let Some(def) = get_effect(registry, n)
            {
                return Ok(def);
            }
            let effect_name = match name {
                Value::String(n) => n.as_str(),
                Value::Undefined | Value::Null => return Err(cannot_read(name, "includes")),
                _ => return Err(not_a_function("effectName.includes")),
            };
            if effect_name.contains('.')
                && let Some(def) = get_effect(registry, &effect_name.replacen('.', "/", 1))
            {
                return Ok(def);
            }
            if namespace.is_truthy() {
                let ns = to_string(namespace)?;
                if let Some(def) = get_effect(registry, &format!("{ns}/{effect_name}"))
                    .or_else(|| get_effect(registry, &format!("{ns}.{effect_name}")))
                {
                    return Ok(def);
                }
            }
            Ok(Value::Null)
        }),
        // ProgramState.deleteStep / insertStep lookup.
        Some("registrySimple") => Rc::new(move |name: &Value, namespace: &Value| {
            let direct = match name {
                Value::String(n) => get_effect(registry, n),
                _ => None,
            };
            if let Some(def) = direct {
                return Ok(def);
            }
            if namespace.is_truthy() {
                let ns = to_string(namespace)?;
                let n = to_string(name)?;
                if let Some(def) = get_effect(registry, &format!("{ns}/{n}"))
                    .or_else(|| get_effect(registry, &format!("{ns}.{n}")))
                {
                    return Ok(def);
                }
            }
            Ok(Value::Undefined)
        }),
        Some("map") => {
            let defs = decode(spec.get("defs"));
            Rc::new(move |name: &Value, _namespace: &Value| {
                let key = to_property_key(name)?;
                Ok(defs
                    .as_object()
                    .and_then(|o| o.get(&key))
                    .cloned()
                    .unwrap_or(Value::Null))
            })
        }
        Some("constant") => {
            let def = decode(spec.get("def"));
            Rc::new(move |_name: &Value, _namespace: &Value| Ok(def.clone()))
        }
        Some("ops") => Rc::new(move |name: &Value, _namespace: &Value| {
            let spec = object_member(&registry.ops, &to_property_key(name)?);
            Ok(if spec.is_truthy() { spec } else { Value::Null })
        }),
        other => panic!("unknown getEffectDef kind {other:?}"),
    }
}

fn custom_formatter<'a>(enums: &Enums, spec: &Value) -> CustomFormatter<'a> {
    match spec.get("kind").as_str() {
        // (value, spec) => formatValue(value, spec, { enums })
        Some("formatValue") => {
            let options = UnparseOptions {
                enums: enums.resolve(spec.get("enums")),
                ..UnparseOptions::default()
            };
            Rc::new(move |value: &Value, s: &Value| {
                format_value(value, s, &options, &Value::Undefined)
            })
        }
        other => panic!("unknown customFormatter kind {other:?}"),
    }
}

/// The options object a case describes as data.
fn build_options<'a>(registry: &'a Registry, enums: &Enums, spec: &Value) -> UnparseOptions<'a> {
    let mut options = UnparseOptions::default();
    let Value::Object(members) = spec else {
        return options;
    };
    if let Some(legacy) = members.get("$legacyFormatter") {
        // The legacy third argument of formatValue: a bare customFormatter.
        options.custom_formatter = Some(custom_formatter(enums, legacy));
        return options;
    }
    for (key, value) in members.iter() {
        match key.as_str() {
            "getEffectDef" => options.get_effect_def = Some(effect_def_lookup(registry, value)),
            "customFormatter" => options.custom_formatter = Some(custom_formatter(enums, value)),
            "enums" => options.enums = enums.resolve(value),
            "omitSearchDirective" => options.omit_search_directive = Rc::new(decode(value)),
            "multilineKwargs" => options.multiline_kwargs = Rc::new(decode(value)),
            "indent" => options.indent = Rc::new(decode(value)),
            "specs" => options.specs = Rc::new(decode(value)),
            "schemaSpecs" => options.schema_specs = Rc::new(decode(value)),
            "keepLetNames" => {
                let v = decode(value);
                if !v.is_nullish() {
                    options.keep_let_names = Some(v.is_truthy());
                }
            }
            "visibleLets" => {
                if let Value::Array(names) = decode(value) {
                    options.visible_lets = Rc::new(
                        names
                            .into_iter()
                            .filter_map(|name| {
                                if let Value::String(name) = name {
                                    Some(name)
                                } else {
                                    None
                                }
                            })
                            .collect(),
                    );
                }
            }
            _ => {}
        }
    }
    options
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

/// Compile a program with this crate's frontend (`validate(parse(lex(src)))`).
fn compile(src: &str, registry: &Registry) -> Result<Value, JsError> {
    run_stage(Stage::Validated, src, registry)
}

/// Compile a program with `shaders 1` injected when the program omits a
/// `shaders` pragma, stripping the injected field afterward so the output
/// matches a frozen 1.x reference oracle.
fn compile_legacy_1x(src: &str, registry: &Registry) -> Result<Value, JsError> {
    let tokens = noisemaker_dsl::lexer::lex(src)?;
    let mut ast = noisemaker_dsl::parser::parse_with_registry(&tokens, registry)?;
    let injected = if let Value::Object(ref mut obj) = ast
        && obj.get("shaders").is_none()
    {
        let mut directive = Object::new();
        directive.insert("type", Value::from("ShadersDirective"));
        directive.insert("value", Value::from("1"));
        obj.insert("shaders", Value::Object(directive));
        true
    } else {
        false
    };
    let mut validated = noisemaker_dsl::validator::validate(&ast, registry)?;
    if injected && let Value::Object(ref mut obj) = validated {
        obj.remove("shaders");
    }
    Ok(validated)
}

struct Runner<'a> {
    registry: &'a Registry,
    enums: Enums,
    rust_frontend: bool,
    legacy_1x: bool,
}

impl Runner<'_> {
    /// The reference resolves each case to JSONL, so the compiled programs its
    /// tools see have already been serialized: the non-enumerable members
    /// (`planIndex`, `planOrder`, a control-flow plan's `source`) are gone,
    /// while the tagged encoding keeps function values. The Rust frontend
    /// compiles in memory, so it strips the hidden members to see the same
    /// data.
    fn strip_hidden(value: &Value) -> Value {
        match value {
            Value::Array(items) => Value::Array(items.iter().map(Self::strip_hidden).collect()),
            Value::Object(o) => {
                let mut out = Object::new();
                for (key, v) in o.iter() {
                    out.insert(key.clone(), Self::strip_hidden(v));
                }
                Value::Object(out)
            }
            other => other.clone(),
        }
    }

    /// A decoded argument (`undefined` when the case omits it); with
    /// `--rust-frontend`, arguments the reference compiled from DSL are
    /// compiled here instead (programs the reference compiled with parse
    /// options keep the reference's result).
    fn compile_src(&self, src: &str) -> Result<Value, JsError> {
        if self.legacy_1x {
            compile_legacy_1x(src, self.registry)
        } else {
            compile(src, self.registry)
        }
    }

    fn arg(&self, case: &Value, name: &str) -> Result<Value, JsError> {
        if self.rust_frontend
            && let Value::Object(from) = case.get("compiledFrom").get(name)
            && from.get("options").is_none_or(Value::is_nullish)
            && let Some(Value::String(dsl)) = from.get("dsl")
        {
            return Ok(Self::strip_hidden(&self.compile_src(dsl)?));
        }
        Ok(match case.as_object().and_then(|o| o.get(name)) {
            Some(v) => decode(v),
            None => Value::Undefined,
        })
    }

    fn options<'r>(&'r self, case: &Value, name: &str) -> UnparseOptions<'r> {
        build_options(self.registry, &self.enums, case.get(name))
    }

    fn run(&self, case: &Value) -> Result<Value, JsError> {
        let registry = self.registry;
        let a = |name: &str| self.arg(case, name);
        match case.get("op").as_str().unwrap_or_default() {
            "unparse" => Ok(unparse(
                &a("compiled")?,
                &a("overrides")?,
                &self.options(case, "options"),
                registry,
            )?
            .into()),
            "applyParameterUpdates" => {
                let dsl = a("dsl")?;
                let dsl = dsl.as_str().unwrap_or_default();
                let compile_fn = |src: &str| -> Result<Value, JsError> {
                    if self.rust_frontend && !case.get("compiledLiteral").is_truthy() {
                        return Ok(Runner::strip_hidden(&self.compile_src(src)?));
                    }
                    match case.as_object().and_then(|o| o.get("compileError")) {
                        Some(e) => Err(decode_thrown(e)),
                        None => Ok(decode(case.get("compiled"))),
                    }
                };
                Ok(apply_parameter_updates(dsl, compile_fn, &a("updates")?, registry)?.into())
            }
            "formatValue" => format_value(
                &a("value")?,
                &a("spec")?,
                &self.options(case, "options"),
                &a("sourceForm")?,
            ),
            "unparseCall" => Ok(unparse_call(&a("call")?, &self.options(case, "options"))?.into()),
            "unparseChain" => {
                Ok(unparse_chain(&a("chain")?, &self.options(case, "options"))?.into())
            }
            "listSteps" => list_steps(&a("compiled")?, &a("options")?, registry),
            "replaceEffect" => replace_effect(
                &a("compiled")?,
                &a("stepIndex")?,
                &a("newEffectName")?,
                &a("newArgs")?,
                &a("options")?,
                registry,
            ),
            "replaceEffectUnparse" => {
                let result = replace_effect(
                    &a("compiled")?,
                    &a("stepIndex")?,
                    &a("newEffectName")?,
                    &a("newArgs")?,
                    &a("options")?,
                    registry,
                )?;
                let success = result.get("success").clone();
                let dsl = if success.is_truthy() {
                    Value::from(unparse(
                        result.get("program"),
                        &Value::Object(Object::new()),
                        &self.options(case, "unparseOptions"),
                        registry,
                    )?)
                } else {
                    Value::Undefined
                };
                let mut o = Object::new();
                o.insert("success", success);
                o.insert("error", result.get("error").clone());
                o.insert("dsl", dsl);
                Ok(Value::Object(o))
            }
            "getCompatibleReplacements" => get_compatible_replacements(
                &a("compiled")?,
                &a("stepIndex")?,
                &a("options")?,
                registry,
            ),
            "predictReplacement" => predict_replacement(
                &a("resolvedName")?,
                &a("spec")?,
                &a("newArgs")?,
                &a("oldInstance")?,
                &a("options")?,
                registry,
            ),
            "formatDslError" => {
                let error = decode_thrown(case.get("error"));
                Ok(format_dsl_error(&a("source")?, &error, &a("options")?)?.into())
            }
            "isDslSyntaxError" => Ok(is_dsl_syntax_error(&decode_thrown(case.get("error"))).into()),
            "validateEffectDefinition" => {
                let definition = case.get("definition");
                let methods: Vec<String> = match definition.get("prototypeMethods") {
                    Value::Array(m) => m
                        .iter()
                        .filter_map(|n| n.as_str().map(str::to_owned))
                        .collect(),
                    _ => Vec::new(),
                };
                let errors = match definition.get(noisemaker_dsl::tagged::TAG).as_str() {
                    Some("effectInstance") => {
                        let own = decode_members(definition.get("props"));
                        validate_definition(Definition::Instance {
                            own: &own,
                            prototype_methods: &methods,
                        })?
                    }
                    Some("effectSubclass") => {
                        let statics = decode_members(definition.get("statics"));
                        let statics = statics.as_object().cloned().unwrap_or_default();
                        validate_definition(Definition::Subclass {
                            prototype_methods: &methods,
                            statics: &statics,
                        })?
                    }
                    _ => validate_definition(Definition::Plain(&decode(definition)))?,
                };
                Ok(Value::Array(errors.into_iter().map(Value::from).collect()))
            }
            other => panic!("unknown op {other}"),
        }
    }
}

fn cmd_cases(args: &[String]) -> Result<(), String> {
    let mut input = None;
    let mut out = None;
    let mut rust_frontend = false;
    let mut legacy_1x = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out = args.get(i).cloned();
            }
            "--rust-frontend" => rust_frontend = true,
            "--legacy-1x" => legacy_1x = true,
            other => input = Some(other.to_owned()),
        }
        i += 1;
    }
    let (Some(input), Some(out)) = (input, out) else {
        return Err(
            "usage: nm-dsl cases <resolved.jsonl> --out <results.jsonl> [--rust-frontend] [--legacy-1x]"
                .into(),
        );
    };
    let text = fs::read_to_string(&input).map_err(|e| format!("{input}: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = Value::from_json(lines.next().unwrap_or("{}")).map_err(|e| e.to_string())?;
    let mut registry = Registry::with_catalog();
    apply_setup(&mut registry, header.get("setup"));
    let runner = Runner {
        enums: Enums::new(&registry),
        registry: &registry,
        rust_frontend,
        legacy_1x,
    };
    let mut output = String::new();
    for line in lines {
        let case = Value::from_json(line).map_err(|e| e.to_string())?;
        let mut record = Object::new();
        record.insert("id", case.get("id").clone());
        record.insert("category", case.get("category").clone());
        match runner.run(&case) {
            Ok(v) => record.insert("result", encode(&v)),
            Err(e) => record.insert("error", error_record(&e)),
        };
        output.push_str(&Value::Object(record).to_json().unwrap_or_default());
        output.push('\n');
    }
    fs::write(&out, output).map_err(|e| format!("{out}: {e}"))
}

// ---------------------------------------------------------------------------
// Single-file commands
// ---------------------------------------------------------------------------

/// A compiled program from a `.json` file or a `.dsl` source.
fn load_program(path: &str, registry: &Registry) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    if path.ends_with(".json") {
        return Value::from_json(&text).map_err(|e| format!("{path}: {e}"));
    }
    compile(&text, registry).map_err(|e| {
        format_dsl_error(&Value::from(text.as_str()), &e, &Value::Undefined)
            .unwrap_or_else(|_| e.to_string())
    })
}

/// The options `ProgramState.toDsl` passes: registry definitions and enum names
/// from the host's merged enum tree.
fn host_options() -> Value {
    Value::from_json(r#"{"getEffectDef": {"kind": "registry"}, "customFormatter": {"kind": "formatValue", "enums": {"$enums": "host"}}}"#)
        .expect("valid options")
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or_default();
    let rest = args.get(1..).unwrap_or_default();
    let positional: Vec<&String> = rest.iter().filter(|a| !a.starts_with("--")).collect();
    let flag = |name: &str| rest.iter().any(|a| a == name);
    match command {
        "cases" => cmd_cases(rest),
        "unparse" | "steps" => {
            let registry = Registry::with_catalog();
            let path = positional.first().ok_or("missing program path")?;
            let program = load_program(path, &registry)?;
            if command == "steps" {
                let steps = list_steps(&program, &Value::Undefined, &registry)
                    .map_err(|e| e.to_string())?;
                println!("{}", encode(&steps).to_json_pretty().unwrap_or_default());
                return Ok(());
            }
            let enums = Enums::new(&registry);
            let options = if flag("--host") {
                build_options(&registry, &enums, &host_options())
            } else {
                UnparseOptions::default()
            };
            let text = unparse(&program, &Value::Undefined, &options, &registry)
                .map_err(|e| e.to_string())?;
            println!("{text}");
            Ok(())
        }
        "validate-effect" => {
            let path = positional.first().ok_or("missing definition path")?;
            let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let def = Value::from_json(&text).map_err(|e| format!("{path}: {e}"))?;
            let errors = if flag("--instance") {
                validate_definition(Definition::Instance {
                    own: &def,
                    prototype_methods: &[],
                })
            } else {
                validate_definition(Definition::Plain(&def))
            }
            .map_err(|e| e.to_string())?;
            println!(
                "{}",
                Value::Array(errors.into_iter().map(Value::from).collect())
                    .to_json_pretty()
                    .unwrap_or_default()
            );
            Ok(())
        }
        "format-error" => {
            let path = positional.first().ok_or("missing program path")?;
            let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            match compile(&text, &Registry::with_catalog()) {
                Ok(_) => println!("ok"),
                Err(e) => println!(
                    "{}",
                    format_dsl_error(&Value::from(text.as_str()), &e, &Value::Undefined)
                        .map_err(|e| e.to_string())?
                ),
            }
            Ok(())
        }
        _ => Err("usage: nm-dsl unparse|steps|validate-effect|format-error|cases ...".into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("nm-dsl: {message}");
            ExitCode::FAILURE
        }
    }
}
