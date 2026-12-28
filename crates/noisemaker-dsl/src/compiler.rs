//! Port of `runtime/compiler.js`: `compileGraph` ties the frontend together —
//! lex, parse and validate the DSL source, expand the plans into render passes,
//! allocate pooled textures and assemble the executable render graph.

use std::rc::Rc;

use crate::error::JsError;
use crate::expander::{
    ExpandOptions, is_str, js_entries, js_string, js_values, member, starts_with,
};
use crate::js::integer_to_string_radix;
use crate::legacy_edition::LegacyEditionProvider;
use crate::registry::Registry;
use crate::resources::allocate_resources;
use crate::value::{Object, Value};

/// Compilation options (`options` of `compileGraph`).
#[derive(Clone, Default)]
pub struct CompileOptions {
    /// `options.shaderOverrides`: per-step shader overrides keyed by step index,
    /// e.g. `{ "0": { "main": { "glsl": "...", "wgsl": "..." } } }`.
    pub shader_overrides: Object,
    /// Optional host provider for authentic `shaders 1*` edition bundles.
    /// When `None`, `shaders 1*` resolves against the bundled 1.x releases and
    /// fails closed with `ERR_LEGACY_EDITION_UNAVAILABLE` for unavailable
    /// versions.
    pub legacy_edition_provider: Option<Rc<dyn LegacyEditionProvider>>,
}

impl std::fmt::Debug for CompileOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompileOptions")
            .field("shader_overrides", &self.shader_overrides)
            .field(
                "legacy_edition_provider",
                &self.legacy_edition_provider.is_some(),
            )
            .finish()
    }
}

/// `compileGraph(source, options)`: compile DSL source into an executable graph
/// `{ id, source, passes, programs, allocations, textures, renderSurface,
/// mediaSteps }` (the reference's `compiledAt` timestamp is omitted). Program
/// specs keep their shader sources. Throws what the reference throws: the
/// frontend's errors, `{ code: 'ERR_COMPILATION_FAILED', diagnostics }`,
/// `{ code: 'ERR_EXPANSION_FAILED', errors }`, and the reference's own
/// TypeErrors on some inputs.
pub fn compile_graph(
    source: &str,
    registry: &Registry,
    options: &CompileOptions,
) -> Result<Value, JsError> {
    compile_graph_with_edition(source, registry, options).map(|(graph, _)| graph)
}

/// Compile a graph and return the isolated registry used for a legacy edition.
/// A live host can use it to interpret edits to that program's parameters.
pub fn compile_graph_with_edition(
    source: &str,
    registry: &Registry,
    options: &CompileOptions,
) -> Result<(Value, Option<Registry>), JsError> {
    // Stage 1: parse and validate the DSL (`compile(source)` of lang/index.js).
    let tokens = crate::lexer::lex(source)?;
    let ast = crate::parser::parse_with_registry(&tokens, registry)?;
    if let Some(requested) = ast.get("shaders").get("value").as_str() {
        let (legacy_registry, _resolution) =
            registry.for_legacy_edition(requested, options.legacy_edition_provider.as_deref())?;
        let compilation_result = crate::validator::validate(&ast, &legacy_registry)?;
        let graph =
            compile_graph_from_validated(source, &compilation_result, &legacy_registry, options)?;
        return Ok((graph, Some(legacy_registry)));
    }
    let compilation_result = crate::validator::validate(&ast, registry)?;
    let graph = compile_graph_from_validated(source, &compilation_result, registry, options)?;
    Ok((graph, None))
}

/// `compileGraph` from its stage-1 result: `compilation_result` is the
/// `validate(parse(lex(source)))` output for `source`. The diagnostics check,
/// expansion, allocation and graph assembly are `compileGraph`'s.
pub fn compile_graph_from_validated(
    source: &str,
    compilation_result: &Value,
    registry: &Registry,
    options: &CompileOptions,
) -> Result<Value, JsError> {
    check_diagnostics(compilation_result)?;
    check_camera_plan_members(compilation_result)?;

    // Stage 2: expand the logical graph into render passes.
    let expansion = crate::expander::expand(
        compilation_result,
        registry,
        &ExpandOptions {
            shader_overrides: options.shader_overrides.clone(),
        },
    )?;
    if !expansion.errors.is_empty() {
        let mut thrown = Object::new();
        thrown.insert("code", Value::from("ERR_EXPANSION_FAILED"));
        thrown.insert("errors", Value::Array(expansion.errors));
        return Err(JsError::Thrown(Value::Object(thrown)));
    }

    // Stage 3: allocate resources (texture pooling).
    let allocations = allocate_resources(&expansion.passes)?;

    // Stage 4: build the execution graph.
    let mut graph = Object::new();
    graph.insert("id", Value::String(hash_source(source)));
    graph.insert("source", Value::from(source));
    let textures = extract_texture_specs(&expansion.passes, options, &expansion.texture_specs)?;
    graph.insert("passes", Value::Array(expansion.passes));
    graph.insert("programs", Value::Object(expansion.programs));
    graph.insert("allocations", Value::Object(allocations));
    graph.insert("textures", Value::Object(textures));
    // Which surface to present to the screen (e.g. 'o0', 'o2').
    graph.insert("renderSurface", expansion.render_surface);
    graph.insert("camera", default_program_camera());
    // Per-step external texture bindings (e.g. imageTex_step_0).
    graph.insert("mediaSteps", Value::Array(expansion.media_steps));
    for key in ["gamut", "shaders"] {
        let value = compilation_result.get(key);
        graph.insert(
            key,
            if value.is_undefined() {
                Value::Null
            } else {
                value.clone()
            },
        );
    }
    if !expansion.element_keys.is_empty() {
        graph.insert("elementKeys", Value::Object(expansion.element_keys));
    }
    graph.insert("stepStateKeys", Value::Object(expansion.step_state_keys));
    Ok(Value::Object(graph))
}

// The shared camera lookup traverses plans before expansion, including when
// the program uses the default camera.
fn check_camera_plan_members(compilation: &Value) -> Result<(), JsError> {
    fn items(value: &Value) -> Result<&[Value], JsError> {
        match value {
            Value::Array(values) => Ok(values),
            Value::Null | Value::Undefined | Value::String(_) => Ok(&[]),
            other => {
                let kind = match other {
                    Value::Number(_) => format!("number {}", js_string(other)),
                    Value::Bool(_) => format!("boolean {}", js_string(other)),
                    _ => "object".into(),
                };
                Err(JsError::type_error(format!(
                    "{kind} is not iterable (cannot read property Symbol(Symbol.iterator))"
                )))
            }
        }
    }
    for plan in items(compilation.get("plans"))? {
        for step in items(member(plan, "chain")?)? {
            member(step, "op")?;
        }
    }
    Ok(())
}

/// Default camera metadata for ordinary effect graphs, from the shared camera contract.
fn default_program_camera() -> Value {
    let mut fields = Object::new();
    for (name, components) in [
        ("pos", [0.0, 0.0, 5.0]),
        ("target", [0.0, 0.0, 0.0]),
        ("up", [0.0, 1.0, 0.0]),
    ] {
        fields.insert(
            name,
            Value::Array(components.into_iter().map(Value::Number).collect()),
        );
    }
    for (name, value) in [
        ("fov", 60.0),
        ("height", 2.0),
        ("near", 0.1),
        ("far", 1000.0),
    ] {
        fields.insert(name, Value::Number(value));
    }
    let mut camera = Object::new();
    camera.insert("source", Value::from("default"));
    camera.insert("fields", Value::Object(fields));
    camera.insert("bound", Value::Array(Vec::new()));
    Value::Object(camera)
}

/// `compileGraph`'s handling of the validator's diagnostics: warnings are logged
/// (`console.warn('[noisemaker] CODE: message')`, to standard error), and any
/// error throws `{ code: 'ERR_COMPILATION_FAILED', diagnostics }` with every
/// diagnostic.
fn check_diagnostics(compilation_result: &Value) -> Result<(), JsError> {
    let diagnostics = member(compilation_result, "diagnostics")?;
    // `compilationResult.diagnostics?.length > 0`, with JavaScript's coercion of
    // whatever `length` is.
    let length = match diagnostics {
        Value::Array(a) => a.len() as f64,
        Value::String(s) => s.encode_utf16().count() as f64,
        Value::Object(o) => match o.get("length") {
            Some(length) => crate::js::to_number(length),
            None => f64::NAN,
        },
        _ => f64::NAN,
    };
    if length.is_nan() || length <= 0.0 {
        return Ok(());
    }
    let Value::Array(list) = diagnostics else {
        return Err(JsError::type_error(
            "compilationResult.diagnostics.filter is not a function",
        ));
    };
    let mut warnings = Vec::new();
    for d in list {
        if is_str(member(d, "severity")?, "warning") {
            warnings.push(d);
        }
    }
    for w in warnings {
        eprintln!(
            "[noisemaker] {}: {}",
            js_string(member(w, "code")?),
            js_string(member(w, "message")?)
        );
    }
    let mut errors = Vec::new();
    for d in list {
        if is_str(member(d, "severity")?, "error") {
            errors.push(d);
        }
    }
    if !errors.is_empty() {
        let mut thrown = Object::new();
        thrown.insert("code", Value::from("ERR_COMPILATION_FAILED"));
        thrown.insert("diagnostics", diagnostics.clone());
        return Err(JsError::Thrown(Value::Object(thrown)));
    }
    Ok(())
}

/// The usage flags of a 2D texture.
fn usage_2d() -> Value {
    Value::Array(
        ["render", "sample", "copySrc", "copyDst"]
            .into_iter()
            .map(Value::from)
            .collect(),
    )
}

/// `extractTextureSpecs(passes, options, textureSpecs)`: the textures to
/// allocate, as an ordered object (the reference's `Map`): every effect-defined
/// texture spec first (dimension specs preserved, `'screen'` by default), then
/// every non-global pass output not yet defined, at screen size.
pub fn extract_texture_specs(
    passes: &[Value],
    _options: &CompileOptions,
    texture_specs: &Object,
) -> Result<Object, JsError> {
    let mut textures = Object::new();

    // Effect-defined texture specs (including global_ textures).
    for (tex_id, effect_spec) in texture_specs.iter() {
        let or_default = |key: &str, default: &str| -> Value {
            let v = effect_spec.get(key);
            if v.is_truthy() {
                v.clone()
            } else {
                Value::from(default)
            }
        };
        let mut spec = Object::new();
        spec.insert("width", or_default("width", "screen"));
        spec.insert("height", or_default("height", "screen"));
        spec.insert("format", or_default("format", "rgba16f"));
        // copyDst lets chain handoffs and external uploads write the texture.
        let usage = effect_spec.get("usage");
        spec.insert(
            "usage",
            if usage.is_truthy() {
                usage.clone()
            } else {
                usage_2d()
            },
        );
        if effect_spec.get("is3D").is_truthy() {
            let depth = effect_spec.get("depth");
            let width = effect_spec.get("width");
            let depth = if depth.is_truthy() {
                depth.clone()
            } else if width.is_truthy() {
                width.clone()
            } else {
                Value::Number(64.0)
            };
            spec.insert("depth", depth);
            spec.insert("is3D", Value::Bool(true));
            spec.insert(
                "usage",
                Value::Array(
                    ["storage", "sample", "copySrc", "copyDst"]
                        .into_iter()
                        .map(Value::from)
                        .collect(),
                ),
            );
            // Definition-level filtering policy of 3D textures ('nearest' | 'linear').
            let filter = effect_spec.get("filter");
            if filter.is_truthy() {
                spec.insert("filter", filter.clone());
            }
        } else {
            // 2D allocation policies: a mip chain regenerated after each frame
            // that renders the texture, and contents preserved across recreation.
            let mipmaps = effect_spec.get("mipmaps");
            if !mipmaps.is_undefined() {
                spec.insert("mipmaps", mipmaps.clone());
            }
            let persistent = effect_spec.get("persistent");
            if !persistent.is_undefined() {
                spec.insert("persistent", persistent.clone());
            }
        }
        textures.insert(tex_id.clone(), Value::Object(spec));
    }

    // Pass outputs not already defined (global_ textures are surfaces).
    for pass in passes {
        let outputs = member(pass, "outputs")?;
        if !outputs.is_truthy() {
            continue;
        }
        for tex_id in js_values(outputs) {
            if !matches!(tex_id, Value::String(_)) {
                continue;
            }
            if starts_with(&tex_id, "texId", "global_")? {
                continue;
            }
            let key = js_string(&tex_id);
            if textures.contains_key(&key) {
                continue;
            }
            let mut spec = Object::new();
            spec.insert("width", Value::from("screen"));
            spec.insert("height", Value::from("screen"));
            spec.insert("format", Value::from("rgba16f"));
            spec.insert("usage", usage_2d());
            textures.insert(key, Value::Object(spec));
        }
    }
    // Storage-only targets may be undeclared and still need physical textures.
    for pass in passes {
        let storage = member(pass, "storageTextures")?;
        if !storage.is_truthy() {
            continue;
        }
        for tex_id in js_values(storage) {
            let Value::String(key) = tex_id else {
                continue;
            };
            if key.starts_with("global_") {
                continue;
            }
            if let Some(Value::Object(existing)) = textures.get_mut(&key) {
                if let Some(Value::Array(usage)) = existing.get_mut("usage")
                    && !usage.iter().any(|entry| is_str(entry, "storage"))
                {
                    usage.push(Value::from("storage"));
                }
                continue;
            }
            let mut spec = Object::new();
            spec.insert("width", Value::from("screen"));
            spec.insert("height", Value::from("screen"));
            spec.insert("format", Value::from("rgba16f"));
            spec.insert(
                "usage",
                Value::Array(
                    ["render", "sample", "storage", "copySrc", "copyDst"]
                        .into_iter()
                        .map(Value::from)
                        .collect(),
                ),
            );
            textures.insert(key, Value::Object(spec));
        }
    }
    Ok(textures)
}

/// `hashSource(source)`: the 32-bit string hash of the source (over UTF-16 code
/// units) in base 36.
pub fn hash_source(source: &str) -> String {
    let mut hash: i32 = 0;
    for unit in source.encode_utf16() {
        // ((hash << 5) - hash) + char, truncated to a 32-bit integer.
        hash = hash
            .wrapping_shl(5)
            .wrapping_sub(hash)
            .wrapping_add(i32::from(unit));
    }
    integer_to_string_radix(i64::from(hash), 36)
}

/// `formatError(err)`: a compilation error as readable text (`recompile` logs it).
pub fn format_error(err: &JsError) -> String {
    let err = match err {
        // An Error instance: only `message` is an own enumerable-looking member
        // the formatter reads; JSON.stringify of an Error is "{}".
        JsError::Error { message, .. } => {
            return if message.is_empty() {
                "{}".into()
            } else {
                message.clone()
            };
        }
        JsError::Thrown(v) => v,
    };
    let code = err.get("code");
    if is_str(code, "ERR_COMPILATION_FAILED")
        && let Value::Array(diagnostics) = err.get("diagnostics")
    {
        let text = diagnostics
            .iter()
            .filter(|d| is_str(d.get("severity"), "error"))
            .map(|d| {
                let message = d.get("message");
                let mut msg = if message.is_truthy() {
                    js_string(message)
                } else {
                    "Unknown error".into()
                };
                let location = d.get("location");
                if location.is_truthy() {
                    msg.push_str(&format!(
                        " (line {}, col {})",
                        js_string(location.get("line")),
                        js_string(location.get("column"))
                    ));
                }
                msg
            })
            .collect::<Vec<_>>()
            .join("; ");
        return if text.is_empty() {
            "Unknown compilation error".into()
        } else {
            text
        };
    }
    if is_str(code, "ERR_EXPANSION_FAILED")
        && let Value::Array(errors) = err.get("errors")
    {
        return errors
            .iter()
            .map(|e| {
                let message = e.get("message");
                if message.is_truthy() {
                    js_string(message)
                } else {
                    js_string(e)
                }
            })
            .collect::<Vec<_>>()
            .join("; ");
    }
    if is_str(code, "ERR_SHADER_COMPILE") {
        let detail = err.get("detail");
        return if detail.is_truthy() {
            js_string(detail)
        } else {
            "Shader compile error".into()
        };
    }
    let message = err.get("message");
    if message.is_truthy() {
        return js_string(message);
    }
    let detail = err.get("detail");
    if detail.is_truthy() {
        return js_string(detail);
    }
    match err {
        Value::Object(_) | Value::Array(_) | Value::Null => {
            err.to_json().unwrap_or_else(|| "undefined".into())
        }
        other => js_string(other),
    }
}

/// The oracle's `normalizeGraph(graph)`: program specs without their shader
/// source texts (`glsl`, `wgsl`, `vertex`, `fragment`).
pub fn normalize_graph(graph: &Value) -> Value {
    const SHADER_SOURCE_KEYS: [&str; 4] = ["glsl", "wgsl", "vertex", "fragment"];
    let mut programs = Object::new();
    let empty = Value::object();
    let source = if graph.get("programs").is_truthy() {
        graph.get("programs")
    } else {
        &empty
    };
    for (id, spec) in js_entries(source) {
        let out: Object = js_entries(&spec)
            .into_iter()
            .filter(|(k, _)| !SHADER_SOURCE_KEYS.contains(&k.as_str()))
            .collect();
        programs.insert(id, Value::Object(out));
    }
    let mut out = match graph {
        Value::Object(o) => o.clone(),
        _ => Object::new(),
    };
    out.remove("compiledAt");
    out.insert("programs", Value::Object(programs));
    Value::Object(out)
}

/// `compileGraph(src)` normalized as the oracle dumps it (Maps as objects,
/// program specs without shader source texts, no `compiledAt`).
pub fn dump_graph(src: &str, registry: &Registry) -> Result<Value, JsError> {
    compile_graph(src, registry, &CompileOptions::default()).map(|g| normalize_graph(&g))
}

/// The graph dump of `compileGraph(src)` built from an already validated program
/// (`validated` is the reference's `validate(parse(lex(src)))` output).
pub fn dump_graph_from_validated(
    src: &str,
    validated: &Value,
    registry: &Registry,
) -> Result<Value, JsError> {
    compile_graph_from_validated(src, validated, registry, &CompileOptions::default())
        .map(|g| normalize_graph(&g))
}

#[cfg(test)]
mod contract_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// The two spellings of one program differ only in their CR columns: every
    /// program token and diagnostic location is identical, and both compile
    /// cleanly (test_diagnostic_locations.js:10-11, f03c7769).
    #[test]
    fn dsl_line_endings_crlf_program_compiles_with_matching_locations() {
        let registry = crate::Registry::with_catalog();
        let lf = "search synth, filter\nnoise(seed: 1, scaleX: 50, scaleY: 50).adjust().write(o0)\nrender(o0)\n";
        let crlf = lf.replace('\n', "\r\n");
        let locations = |src: &str| -> Vec<(String, f64, f64)> {
            let program = crate::compile(src, &registry).expect("compile");
            assert_eq!(
                program.get("diagnostics").as_array().map(Vec::len),
                Some(0),
                "{src:?}"
            );
            crate::lexer::lex(src)
                .expect("lex")
                .iter()
                .map(|t| (t.lexeme.clone(), t.line.unwrap(), t.col.unwrap()))
                .collect()
        };
        let lf_locations = locations(lf);
        assert_eq!(lf_locations, locations(&crlf));
        assert!(
            lf_locations
                .iter()
                .any(|(lexeme, line, _)| lexeme == "noise" && *line == 2.0)
        );
        // One-based: `render` is on line 3 in both spellings.
        let tokens = crate::lexer::lex(&crlf).unwrap();
        assert_eq!(
            tokens
                .iter()
                .find(|t| t.lexeme == "render")
                .map(|t| (t.line, t.col)),
            Some((Some(3.0), Some(1.0)))
        );

        // A CRLF validator diagnostic keeps the LF line: the unknown effect on
        // line 2 reports line 2, column 16, in both spellings.
        let lf_bad = "search synth\nnoise(seed: 1).adjust().write(o0)\nrender(o0)\n";
        let crlf_bad = lf_bad.replace('\n', "\r\n");
        let first_error = |src: &str| -> (String, Value, Value) {
            let program = crate::compile(src, &registry).expect("compile");
            let diagnostics = program.get("diagnostics").as_array().unwrap().to_owned();
            let diagnostic = diagnostics
                .iter()
                .find(|d| d.get("severity").as_str() == Some("error"))
                .unwrap_or_else(|| panic!("no error for {src:?}"));
            (
                diagnostic.get("message").as_str().unwrap_or("").to_owned(),
                diagnostic.get("location").get("line").clone(),
                diagnostic.get("location").get("column").clone(),
            )
        };
        let crlf_error = first_error(&crlf_bad);
        assert_eq!(first_error(lf_bad), crlf_error);
        assert_eq!(crlf_error.0, "Unknown effect: 'adjust'");
        assert_eq!(crlf_error.1, Value::Number(2.0));
        assert_eq!(crlf_error.2, Value::Number(16.0));
    }

    #[test]
    fn hash_matches_reference_examples() {
        assert_eq!(hash_source(""), "0");
        assert_eq!(
            hash_source(
                "search synth, filter\nnoise(seed: 1, scaleX: 50, scaleY: 50).adjust().write(o0)\nrender(o0)\n"
            ),
            "-5u2z87"
        );
    }

    #[test]
    fn format_error_messages() {
        let err = JsError::Thrown(crate::js!({
            "code": "ERR_EXPANSION_FAILED",
            "errors": [{"message": "Effect 'x' not found"}, {"message": "b"}]
        }));
        assert_eq!(format_error(&err), "Effect 'x' not found; b");
        let err = JsError::Thrown(crate::js!({
            "code": "ERR_COMPILATION_FAILED",
            "diagnostics": [
                {"severity": "warning", "message": "w"},
                {"severity": "error", "message": "bad", "location": {"line": 2, "column": 5}}
            ]
        }));
        assert_eq!(format_error(&err), "bad (line 2, col 5)");
        assert_eq!(format_error(&JsError::type_error("oops")), "oops");
    }

    /// `hashSource` and `formatError` against the reference's own functions
    /// (evaluated from `runtime/compiler.js`). Runs when `NM_REFERENCE_ROOT`
    /// points at the reference checkout and `node` is on PATH.
    #[test]
    fn hash_and_format_error_match_reference() {
        let Ok(root) = std::env::var("NM_REFERENCE_ROOT") else {
            eprintln!("skipping compiler reference parity: NM_REFERENCE_ROOT is not set");
            return;
        };
        let sources = [
            "",
            "a",
            "search synth\nnoise().write(o0)\nrender(o0)\n",
            "😀 emoji \u{1F600} and \u{e9}\u{301}",
            "\u{FFFF}\u{10000}",
            &"long line ".repeat(500),
        ];
        let errors = [
            r#"{"code":"ERR_COMPILATION_FAILED","diagnostics":[{"severity":"warning","message":"w"},{"severity":"error","message":"bad","location":{"line":2,"column":5}},{"severity":"error"},{"severity":"error","message":7}]}"#,
            r#"{"code":"ERR_COMPILATION_FAILED","diagnostics":[{"severity":"warning","message":"w"}]}"#,
            r#"{"code":"ERR_COMPILATION_FAILED","diagnostics":"x","message":"m"}"#,
            r#"{"code":"ERR_EXPANSION_FAILED","errors":[{"message":"Effect 'x' not found"},{"step":1},{"message":""}]}"#,
            r#"{"code":"ERR_SHADER_COMPILE","detail":"line 3"}"#,
            r#"{"code":"ERR_SHADER_COMPILE"}"#,
            r#"{"detail":"d"}"#,
            r#"{"other":[1,{"x":null}]}"#,
            r#"[1,2]"#,
            r#""thrown string""#,
            r#"42"#,
        ];
        let script = format!(
            r#"import {{ readFileSync }} from 'node:fs'
const src = readFileSync({path}, 'utf8').replace(/^import .*$/gm, '').replace(/^export /gm, '')
const {{ hashSource, formatError }} = new Function('compile', 'expand', 'allocateResources', 'createPipeline', src + '\nreturn {{ hashSource, formatError }}')()
const sources = {sources}
const errors = {errors}.map(t => JSON.parse(t))
errors.push(new TypeError('type message'), new SyntaxError(''))
process.stdout.write(JSON.stringify({{ hashes: sources.map(hashSource), formatted: errors.map(formatError) }}))"#,
            path =
                serde_json::to_string(&format!("{root}/shaders/src/runtime/compiler.js")).unwrap(),
            sources = serde_json::to_string(&sources).unwrap(),
            errors = serde_json::to_string(&errors).unwrap(),
        );
        let output = std::process::Command::new("node")
            .args(["--input-type=module", "-e", &script])
            .output()
            .expect("node is on PATH");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let reference = Value::from_json(&String::from_utf8(output.stdout).unwrap()).unwrap();
        for (i, source) in sources.iter().enumerate() {
            assert_eq!(
                reference.get("hashes").at(i).as_str(),
                Some(hash_source(source).as_str()),
                "hashSource({source:?})"
            );
        }
        let mut thrown: Vec<JsError> = errors
            .iter()
            .map(|t| JsError::Thrown(Value::from_json(t).unwrap()))
            .collect();
        thrown.push(JsError::type_error("type message"));
        thrown.push(JsError::syntax(""));
        for (i, err) in thrown.iter().enumerate() {
            assert_eq!(
                reference.get("formatted").at(i).as_str(),
                Some(format_error(err).as_str()),
                "formatError({err:?})"
            );
        }
    }

    // A `feedback` step labelled `_id: "hero"` must read the same history
    // surface it writes back even when another chain is inserted ahead of it
    // (which shifts every later step index and node id), while an unlabelled
    // `feedback()` is keyed by its own node id and therefore shifts, and a
    // second label keeps its own independent, non-colliding key.

    /// One labelled feedback step plus a trailing render.
    fn labelled_source(label: &str, prefix: &str) -> String {
        format!(
            "search synth, filter\n\
             {prefix}noise(seed: 3).feedback(_id: \"{label}\").write(o0)\n\
             render(o0)\n"
        )
    }

    /// The `selfTex` input and the writeback output of the node labelled
    /// `label`. Equal values mean the step reads what its history pass writes.
    fn labelled_surfaces(src: &str, label: &str) -> (String, String) {
        let registry = Registry::with_catalog();
        let graph = compile_graph(src, &registry, &CompileOptions::default())
            .expect("the labelled feedback graph compiles");
        let passes = graph
            .get("passes")
            .as_array()
            .expect("the compiled graph has passes");
        let key = crate::expander::element_state_key(label, "filter.feedback");
        let owned: Vec<_> = passes
            .iter()
            .filter(|pass| pass.get("stateId").as_str() == Some(key.as_str()))
            .collect();
        assert_eq!(
            owned.len(),
            2,
            "{label} owns a main pass and a history pass"
        );
        let main = owned
            .iter()
            .find(|pass| pass.get("name").as_str() == Some("main"))
            .expect("the feedback step's main pass");
        let history = owned
            .iter()
            .find(|pass| pass.get("name").as_str() == Some("feedback"))
            .expect("the feedback step's history pass");
        let read = main
            .get("inputs")
            .get("selfTex")
            .as_str()
            .expect("the main pass binds a selfTex input")
            .to_owned();
        let written = history
            .get("outputs")
            .get("fragColor")
            .as_str()
            .expect("the history pass writes its fragColor")
            .to_owned();
        (read, written)
    }

    /// The node id, `selfTex` input and writeback output of the only unlabelled
    /// feedback step of `src` (matched on the absence of a `stateId`).
    fn unlabelled_surfaces(src: &str) -> (String, String, String) {
        let registry = Registry::with_catalog();
        let graph = compile_graph(src, &registry, &CompileOptions::default())
            .expect("the unlabelled feedback graph compiles");
        let passes = graph
            .get("passes")
            .as_array()
            .expect("the compiled graph has passes");
        let owned: Vec<_> = passes
            .iter()
            .filter(|pass| {
                pass.get("effectFunc").as_str() == Some("feedback")
                    && pass.get("stateId").is_nullish()
            })
            .collect();
        assert_eq!(
            owned.len(),
            2,
            "the unlabelled feedback owns a main pass and a history pass"
        );
        let main = owned
            .iter()
            .find(|pass| pass.get("name").as_str() == Some("main"))
            .expect("the unlabelled feedback's main pass");
        let history = owned
            .iter()
            .find(|pass| pass.get("name").as_str() == Some("feedback"))
            .expect("the unlabelled feedback's history pass");
        let node_id = main
            .get("nodeId")
            .as_str()
            .expect("the main pass records its node id")
            .to_owned();
        let read = main
            .get("inputs")
            .get("selfTex")
            .as_str()
            .expect("the main pass binds a selfTex input")
            .to_owned();
        let written = history
            .get("outputs")
            .get("fragColor")
            .as_str()
            .expect("the history pass writes its fragColor")
            .to_owned();
        (node_id, read, written)
    }

    /// One unlabelled feedback step plus a trailing render.
    fn unlabelled_source(prefix: &str) -> String {
        format!(
            "search synth, filter\n\
             {prefix}noise(seed: 3).feedback().write(o0)\n\
             render(o0)\n"
        )
    }

    #[test]
    fn feedback_reorder_pins_the_labelled_key() {
        const HERO: &str = "id_hero@filter.feedback__selfTex";
        const OTHER: &str = "id_other@filter.feedback__selfTex";

        // An extra `blur()` chain and a plain `noise().write(o1)` both shift
        // every later node id and step index, so an index-keyed history surface
        // would move and a label-keyed one would not.
        let insertions = [
            "noise(seed: 1).blur().write(o1)\n",
            "noise(seed: 1).write(o1)\n",
        ];

        let hero_base = labelled_surfaces(&labelled_source("hero", ""), "hero");
        assert_eq!(
            hero_base,
            (HERO.to_owned(), HERO.to_owned()),
            "the labelled selfTex is keyed by its _id: hero"
        );
        let (plain_node_base, plain_read_base, plain_written_base) =
            unlabelled_surfaces(&unlabelled_source(""));
        assert_eq!(
            plain_read_base, plain_written_base,
            "the unlabelled base step round-trips"
        );
        assert_eq!(
            plain_read_base,
            format!("{plain_node_base}__selfTex"),
            "an unlabelled feedback is keyed by its own node id"
        );

        for insertion in insertions {
            let hero_after = labelled_surfaces(&labelled_source("hero", insertion), "hero");
            let (plain_node_after, plain_read_after, plain_written_after) =
                unlabelled_surfaces(&unlabelled_source(insertion));

            assert_eq!(
                hero_after, hero_base,
                "inserting {insertion:?} must not rename the hero history surface"
            );
            assert_eq!(
                hero_after.0, HERO,
                "the labelled selfTex is still keyed by its _id: hero"
            );

            assert_eq!(
                plain_read_after,
                format!("{plain_node_after}__selfTex"),
                "an unlabelled feedback keeps its node-id key after {insertion:?}"
            );
            assert_ne!(
                plain_node_after, plain_node_base,
                "inserting {insertion:?} moves the unlabelled step's node id"
            );
            assert_ne!(
                plain_read_after, plain_read_base,
                "an unlabelled feedback's history surface shifts with the node index"
            );
            assert_eq!(
                plain_read_after, plain_written_after,
                "the shifted unlabelled step still round-trips"
            );
            assert_ne!(
                hero_after.0, plain_read_after,
                "a label key and a node-index key never collide"
            );
            assert!(
                !plain_read_after.contains("id_hero@"),
                "an unlabelled feedback must not borrow the hero label key"
            );
        }

        // A labelled and an unlabelled feedback in one graph: the label stays
        // pinned and the unlabelled neighbour never takes the label's key.
        let mixed = "search synth, filter\n\
                     noise(seed: 5).feedback().write(o2)\n\
                     noise(seed: 3).feedback(_id: \"hero\").write(o0)\n\
                     render(o0)\n";
        let (mixed_node, mixed_read, mixed_written) = unlabelled_surfaces(mixed);
        assert_eq!(
            mixed_read, mixed_written,
            "the unlabelled neighbour round-trips"
        );
        assert_eq!(
            mixed_read,
            format!("{mixed_node}__selfTex"),
            "the unlabelled neighbour keeps its node-id key"
        );
        assert_eq!(
            labelled_surfaces(mixed, "hero"),
            hero_base,
            "hero keeps its labelled key beside an unlabelled feedback"
        );
        assert_ne!(
            mixed_read, hero_base.0,
            "an unlabelled feedback must not collide with the hero label key"
        );

        // A second label keeps its own independent key across the reorder.
        let two_before = "search synth, filter\n\
                          noise(seed: 3).feedback(_id: \"hero\").write(o0)\n\
                          noise(seed: 4).feedback(_id: \"other\").write(o1)\n\
                          render(o0)\n";
        let two_after = "search synth, filter\n\
                         noise(seed: 9).noise().write(o2)\n\
                         noise(seed: 3).feedback(_id: \"hero\").write(o0)\n\
                         noise(seed: 4).feedback(_id: \"other\").write(o1)\n\
                         render(o0)\n";
        let hero_before = labelled_surfaces(two_before, "hero");
        let other_before = labelled_surfaces(two_before, "other");
        let hero_after = labelled_surfaces(two_after, "hero");
        let other_after = labelled_surfaces(two_after, "other");
        assert_eq!(
            hero_before,
            (HERO.to_owned(), HERO.to_owned()),
            "hero's key in the two-label graph"
        );
        assert_eq!(
            other_before,
            (OTHER.to_owned(), OTHER.to_owned()),
            "other's key in the two-label graph"
        );
        assert_eq!(hero_after, hero_before, "hero's key survives the reorder");
        assert_eq!(
            other_after, other_before,
            "other's key survives the reorder"
        );
        assert_eq!(
            (hero_after.0.as_str(), other_after.0.as_str()),
            (HERO, OTHER),
            "each label keeps its own independent, non-colliding state key"
        );
    }
}
