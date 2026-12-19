//! WGSL source analysis of the reference WebGPU backend.
//!
//! The reference does not reflect shaders; it reads them with regular expressions:
//! binding declarations (`parseShaderBindings`), entry points
//! (`detectEntryPoints`), define injection (`injectDefines`), the declared uniform
//! struct size (`parseDeclaredUniformBufferSize`) and the uniform packing layout
//! (`parsePackedUniformLayout` and its four strategies). These choices decide what
//! bytes reach the GPU, so each function here is a line-for-line port with the
//! reference's exact patterns (see [`crate::jsre`]).

use indexmap::IndexMap;
use noisemaker_dsl::Value;
use noisemaker_dsl::js::{is_js_whitespace, number_to_string, parse_int, trim};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::jsre::{JsRegex, group};
use crate::jsv::to_js_string;

/// `stripWGSLComments`: comments become spaces (newlines kept), nested block
/// comments included.
pub fn strip_wgsl_comments(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let mut stripped = String::with_capacity(source.len());
    let mut block_depth = 0usize;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if block_depth > 0 {
            if c == '/' && next == Some('*') {
                stripped.push_str("  ");
                block_depth += 1;
                i += 2;
            } else if c == '*' && next == Some('/') {
                stripped.push_str("  ");
                block_depth -= 1;
                i += 2;
            } else {
                stripped.push(if c == '\n' { '\n' } else { ' ' });
                i += 1;
            }
        } else if c == '/' && next == Some('/') {
            stripped.push_str("  ");
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                stripped.push(' ');
                i += 1;
            }
        } else if c == '/' && next == Some('*') {
            stripped.push_str("  ");
            block_depth = 1;
            i += 2;
        } else {
            stripped.push(c);
            i += 1;
        }
    }
    stripped
}

/// `hasShaderBindings`.
pub fn has_shader_bindings(source: &str) -> bool {
    JsRegex::new(r"@binding\s*\(", "").test(&strip_wgsl_comments(source))
}

/// The binding classes of `parseShaderBindings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    StorageTexture,
    Texture,
    Sampler,
    Uniform,
    Storage,
    Unknown,
}

impl BindingKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BindingKind::StorageTexture => "storage_texture",
            BindingKind::Texture => "texture",
            BindingKind::Sampler => "sampler",
            BindingKind::Uniform => "uniform",
            BindingKind::Storage => "storage",
            BindingKind::Unknown => "unknown",
        }
    }
}

/// One parsed `@group(N) @binding(M) var<...> name: type` declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct ShaderBinding {
    pub group: u32,
    pub binding: u32,
    pub kind: BindingKind,
    pub name: String,
    /// The `var<...>` address space text (`uniform`, `storage, read_write`, or empty).
    pub storage: String,
    /// The declared type, trimmed.
    pub type_decl: String,
}

fn parse_index(digits: &str) -> u32 {
    let n = parse_int(digits, 10);
    if n > u32::MAX as f64 {
        u32::MAX
    } else {
        n as u32
    }
}

/// `parseShaderBindings`: every binding declaration of the comment-stripped source,
/// minus non-storage bindings whose name appears only once (the dead-binding
/// filter), sorted by group then binding.
pub fn parse_shader_bindings(source: &str) -> Vec<ShaderBinding> {
    let source_no_comments = strip_wgsl_comments(source);
    let binding_re = JsRegex::new(
        r"@group\s*\(\s*(\d+)\s*\)\s*@binding\s*\(\s*(\d+)\s*\)\s*var(?:<([^>]+)>)?\s+(\w+)\s*:\s*([^;]+)",
        "g",
    );
    let mut bindings = Vec::new();
    for caps in binding_re.exec_all(&source_no_comments) {
        let group_index = parse_index(group(&caps, 1).unwrap());
        let binding = parse_index(group(&caps, 2).unwrap());
        let storage = group(&caps, 3).unwrap_or("").to_owned();
        let name = group(&caps, 4).unwrap().to_owned();
        let type_decl = trim(group(&caps, 5).unwrap()).to_owned();
        let kind = if type_decl.contains("texture_storage_2d")
            || type_decl.contains("texture_storage_3d")
        {
            BindingKind::StorageTexture
        } else if type_decl.contains("texture_2d") || type_decl.contains("texture_3d") {
            BindingKind::Texture
        } else if type_decl == "sampler" {
            BindingKind::Sampler
        } else if storage.contains("uniform") {
            BindingKind::Uniform
        } else if storage.contains("storage") {
            BindingKind::Storage
        } else {
            BindingKind::Unknown
        };
        bindings.push(ShaderBinding {
            group: group_index,
            binding,
            kind,
            name,
            storage,
            type_decl,
        });
    }
    let mut filtered: Vec<ShaderBinding> = bindings
        .into_iter()
        .filter(|b| {
            if matches!(b.kind, BindingKind::StorageTexture | BindingKind::Storage) {
                return true;
            }
            let re = JsRegex::new(&format!(r"\b{}\b", b.name), "g");
            re.count(&source_no_comments) > 1
        })
        .collect();
    filtered.sort_by(|a, b| a.group.cmp(&b.group).then(a.binding.cmp(&b.binding)));
    filtered
}

/// `parseSamplerTextureUses`: the texture bound to each sampler by the
/// `textureSample*` calls of the comment-stripped source. WGSL binding
/// declarations have no required order, so the sampling calls decide which
/// texture's authored filter applies; a sampler used with more than one
/// texture maps to `None`.
pub fn parse_sampler_texture_uses(source: &str) -> HashMap<String, Option<String>> {
    let clean = strip_wgsl_comments(source);
    let samples = JsRegex::new(r"\btextureSample\w*\s*\(\s*(\w+)\s*,\s*(\w+)\s*,", "g");
    let mut names: HashMap<String, Option<String>> = HashMap::new();
    for caps in samples.exec_all(&clean) {
        let texture_name = group(&caps, 1).unwrap().to_owned();
        let sampler_name = group(&caps, 2).unwrap().to_owned();
        match names.get(&sampler_name) {
            None => {
                names.insert(sampler_name, Some(texture_name));
            }
            Some(Some(existing)) if *existing == texture_name => {}
            _ => {
                names.insert(sampler_name, None);
            }
        }
    }
    names
}

/// The entry point names `detectEntryPoints` finds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EntryPoints {
    pub vertex: Option<String>,
    pub fragment: Option<String>,
    pub compute: Option<String>,
}

/// One entry point found by `_scanWgslEntryPoints` over comment-stripped WGSL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslEntryPoint {
    pub stage: String,
    pub name: String,
    pub index: usize,
    pub after_name: usize,
}

fn skip_js_whitespace(source: &str, mut pos: usize) -> usize {
    while pos < source.len() {
        let c = source[pos..].chars().next().unwrap();
        if is_js_whitespace(c) {
            pos += c.len_utf8();
        } else {
            break;
        }
    }
    pos
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// `_skipBalancedParens(source, openIndex)`: returns the index after the
/// matching `)`, or `None` when unbalanced.
fn skip_balanced_parens(source: &str, open_index: usize) -> Option<usize> {
    if source.as_bytes().get(open_index) != Some(&b'(') {
        return None;
    }
    let bytes = source.as_bytes();
    let mut depth = 1i64;
    let mut i = open_index + 1;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            depth += 1;
        } else if bytes[i] == b')' {
            depth -= 1;
            if depth == 0 {
                return Some(i + 1);
            }
        }
        i += 1;
    }
    None
}

/// `_scanWgslEntryPoints(strippedSource)`: stage attributes followed by any
/// `@attribute(...)` list and `fn name`.
pub fn scan_wgsl_entry_points(source: &str) -> Vec<WgslEntryPoint> {
    let bytes = source.as_bytes();
    let mut entries = Vec::new();
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let Some(rel) = source[cursor..].find('@') else {
            break;
        };
        let at = cursor + rel;
        let after_at = at + 1;
        let stage = ["vertex", "fragment", "compute"].into_iter().find(|stage| {
            source[after_at..].starts_with(stage)
                && !source
                    .as_bytes()
                    .get(after_at + stage.len())
                    .is_some_and(|b| is_word_byte(*b))
        });
        let Some(stage) = stage else {
            cursor = after_at;
            continue;
        };
        let match_end = after_at + stage.len();
        let mut pos = match_end;
        let mut valid = true;
        loop {
            pos = skip_js_whitespace(source, pos);
            if pos >= bytes.len() || bytes[pos] != b'@' {
                break;
            }
            pos += 1;
            let attr_start = pos;
            while pos < bytes.len() && is_word_byte(bytes[pos]) {
                pos += 1;
            }
            if pos == attr_start {
                valid = false;
                break;
            }
            pos = skip_js_whitespace(source, pos);
            if bytes.get(pos) == Some(&b'(') {
                match skip_balanced_parens(source, pos) {
                    Some(end) => pos = end,
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
        }
        if !valid {
            cursor = match_end;
            continue;
        }
        // /^fn\s+(\w+)\b/
        let Some(rest) = source.get(pos..) else {
            cursor = match_end;
            continue;
        };
        if !rest.starts_with("fn") {
            cursor = match_end;
            continue;
        }
        let mut name_pos = pos + 2;
        let ws_start = name_pos;
        name_pos = skip_js_whitespace(source, name_pos);
        if name_pos == ws_start {
            cursor = match_end;
            continue;
        }
        let name_start = name_pos;
        while name_pos < bytes.len() && is_word_byte(bytes[name_pos]) {
            name_pos += 1;
        }
        if name_pos == name_start {
            cursor = match_end;
            continue;
        }
        let name = &source[name_start..name_pos];
        entries.push(WgslEntryPoint {
            stage: stage.to_owned(),
            name: name.to_owned(),
            index: at,
            after_name: name_pos,
        });
        cursor = name_pos;
    }
    entries
}

/// `detectEntryPoints`.
pub fn detect_entry_points(source: &str) -> EntryPoints {
    let stripped = strip_wgsl_comments(source);
    let mut result = EntryPoints::default();
    for entry in scan_wgsl_entry_points(&stripped) {
        match entry.stage.as_str() {
            "vertex" if result.vertex.is_none() => result.vertex = Some(entry.name),
            "fragment" if result.fragment.is_none() => result.fragment = Some(entry.name),
            "compute" if result.compute.is_none() => result.compute = Some(entry.name),
            _ => {}
        }
    }
    result
}

/// One parsed function body: the text between its braces and the names of its
/// parameters (the scopes `analyze_body` opens with).
struct FunctionBody {
    body: String,
    parameters: HashSet<String>,
}

/// `parseEntryPointBindings`: for every entry point, the binding indices it uses
/// — directly or through the helper functions it calls — over the
/// comment-stripped source. A name a parameter or local declaration shadows is
/// not a use, and a declaration's initializer still sees the global it shadows.
pub fn parse_entry_point_bindings(
    source: &str,
    bindings: &[ShaderBinding],
) -> IndexMap<String, Vec<u32>> {
    let mut map: IndexMap<String, Vec<u32>> = IndexMap::new();
    // Resources used in helper functions are part of the selected entry's
    // auto layout too. Comments must not introduce a resource or call edge.
    let source = strip_wgsl_comments(source);
    let bytes = source.as_bytes();

    // Every helper and entry-point function body (`\bfn\s+(\w+)\s*\(`).
    let function_re = JsRegex::new(r"\bfn\s+(\w+)\s*\(", "g");
    let parameter_re = JsRegex::new(r"(?:^|,)\s*(?:@\w+\s*\([^)]*\)\s*)*([A-Za-z_]\w*)\s*:", "g");
    let mut function_bodies: HashMap<String, FunctionBody> = HashMap::new();
    let mut cursor = 0usize;
    while let Some(window) = source.get(cursor..) {
        let Some(caps) = function_re.exec(window) else {
            break;
        };
        let matched = caps.get(0).unwrap();
        let name = group(&caps, 1).unwrap().to_owned();
        let parameters_start = cursor + matched.end();
        // The signature's balanced parameter list (the match's own `(` opens).
        let mut parameters_end = parameters_start;
        let mut parentheses = 1i64;
        while parameters_end < bytes.len() && parentheses > 0 {
            match bytes[parameters_end] {
                b'(' => parentheses += 1,
                b')' => parentheses -= 1,
                _ => {}
            }
            parameters_end += 1;
        }
        cursor += matched.end();
        if parentheses != 0 {
            continue;
        }
        let mut parameters = HashSet::new();
        let parameter_source = &source[parameters_start..parameters_end - 1];
        for parameter in parameter_re.exec_all(parameter_source) {
            if let Some(p) = group(&parameter, 1) {
                parameters.insert(p.to_owned());
            }
        }
        let Some(opening_brace) = source[parameters_end..].find('{') else {
            continue;
        };
        let opening_brace = parameters_end + opening_brace;
        let start = opening_brace + 1;
        let mut depth = 1i64;
        let mut end = start;
        while end < bytes.len() && depth > 0 {
            match bytes[end] {
                b'{' => depth += 1,
                b'}' => depth -= 1,
                _ => {}
            }
            end += 1;
        }
        function_bodies.insert(
            name,
            FunctionBody {
                body: source[start..end - 1].to_owned(),
                parameters,
            },
        );
        // The next search resumes after this function's closing brace.
        cursor = end;
    }

    let binding_by_name: HashMap<&str, u32> = bindings
        .iter()
        .map(|b| (b.name.as_str(), b.binding))
        .collect();

    for entry in scan_wgsl_entry_points(&source) {
        let entry_point = entry.name;
        let mut pos = entry.after_name;
        pos = skip_js_whitespace(&source, pos);
        if source.as_bytes().get(pos) != Some(&b'(') {
            continue;
        }
        let Some(params_end) = skip_balanced_parens(&source, pos) else {
            continue;
        };
        let Some(opening_brace) = source[params_end..].find('{') else {
            continue;
        };
        let start = params_end + opening_brace + 1;
        // Simple brace counting from just after the opening brace; the body ends
        // before the matching closing brace.
        let mut brace_count = 1i64;
        let mut end = start;
        let mut i = start;
        while i < bytes.len() && brace_count > 0 {
            if bytes[i] == b'{' {
                brace_count += 1;
            } else if bytes[i] == b'}' {
                brace_count -= 1;
            }
            end = i;
            i += 1;
        }
        let entry_parameters = function_bodies
            .get(&entry_point)
            .map(|f| f.parameters.clone())
            .unwrap_or_default();
        let mut reachable: Vec<(String, HashSet<String>)> =
            vec![(source[start..end].to_owned(), entry_parameters)];
        let mut visited: HashSet<String> = HashSet::new();
        visited.insert(entry_point.clone());
        let mut used_bindings: Vec<u32> = Vec::new();
        let mut index = 0usize;
        while index < reachable.len() {
            let (body, parameters) = &reachable[index];
            let (used, calls) = analyze_body(body, parameters, &function_bodies, &binding_by_name);
            for binding in used {
                if !used_bindings.contains(&binding) {
                    used_bindings.push(binding);
                }
            }
            for name in calls {
                if !visited.insert(name.clone()) {
                    continue;
                }
                if let Some(function) = function_bodies.get(&name) {
                    reachable.push((function.body.clone(), function.parameters.clone()));
                }
            }
            index += 1;
        }
        map.insert(entry_point, used_bindings);
    }
    map
}

/// The word tokens of `analyzeBody`: identifiers, numeric literals and the
/// structural punctuation.
fn body_tokens(body: &str) -> Vec<String> {
    let token_re = JsRegex::new(r"[A-Za-z_]\w*|\d+\w*|[{}().,:;<>]", "g");
    token_re
        .exec_all(body)
        .map(|caps| caps.get(0).unwrap().as_str().to_owned())
        .collect()
}

/// `analyzeBody` of `parseEntryPointBindings`: walk the tokens of one function
/// body with WGSL block scoping and collect the bindings used (skipping member
/// accesses and shadowed names) and the functions called.
fn analyze_body(
    body: &str,
    parameters: &HashSet<String>,
    function_bodies: &HashMap<String, FunctionBody>,
    binding_by_name: &HashMap<&str, u32>,
) -> (Vec<u32>, Vec<String>) {
    let tokens = body_tokens(body);
    // A scope is shared by reference: a pending declaration enters its scope at
    // the next `;` even when more blocks opened in between.
    type Scope = Rc<RefCell<HashSet<String>>>;
    let mut scopes: Vec<Scope> = vec![Rc::new(RefCell::new(parameters.clone()))];
    let mut used: Vec<u32> = Vec::new();
    let mut calls: Vec<String> = Vec::new();
    let mut for_body_opens: HashSet<usize> = HashSet::new();
    let mut for_body_depths: Vec<usize> = Vec::new();
    let mut declarations: HashSet<usize> = HashSet::new();
    let mut pending_declarations: Vec<(String, Scope)> = Vec::new();
    for i in 0..tokens.len() {
        let token = tokens[i].as_str();
        if token == ";" {
            // WGSL local names enter scope after their declaration,
            // so an initializer can still refer to a global of that name.
            for (name, scope) in pending_declarations.drain(..) {
                scope.borrow_mut().insert(name);
            }
            continue;
        }
        if token == "for" && tokens.get(i + 1).map(String::as_str) == Some("(") {
            let mut parentheses = 0i64;
            let mut end = i + 1;
            while end < tokens.len() {
                if tokens[end] == "(" {
                    parentheses += 1;
                } else if tokens[end] == ")" {
                    parentheses -= 1;
                    if parentheses == 0 {
                        break;
                    }
                }
                end += 1;
            }
            if tokens.get(end + 1).map(String::as_str) == Some("{") {
                scopes.push(Rc::new(RefCell::new(HashSet::new())));
                for_body_opens.insert(end + 1);
            }
            continue;
        }
        if token == "{" {
            scopes.push(Rc::new(RefCell::new(HashSet::new())));
            if for_body_opens.contains(&i) {
                for_body_depths.push(scopes.len());
            }
            continue;
        }
        if token == "}" {
            let closing_depth = scopes.len();
            if closing_depth > 1 {
                scopes.pop();
            }
            if for_body_depths.last() == Some(&closing_depth) {
                scopes.pop();
                for_body_depths.pop();
            }
            continue;
        }
        if token == "let" || token == "var" || token == "const" {
            let mut name_index = i + 1;
            if token == "var" && tokens.get(name_index).map(String::as_str) == Some("<") {
                let mut brackets = 1i64;
                name_index += 1;
                while name_index < tokens.len() && brackets > 0 {
                    match tokens[name_index].as_str() {
                        "<" => brackets += 1,
                        ">" => brackets -= 1,
                        _ => {}
                    }
                    name_index += 1;
                }
            }
            let local_name = tokens.get(name_index).cloned();
            if let Some(local_name) = local_name
                && JsRegex::new(r"^[A-Za-z_]\w*$", "").test(&local_name)
            {
                declarations.insert(name_index);
                pending_declarations.push((local_name, scopes.last().cloned().unwrap_or_default()));
            }
        }
        if declarations.contains(&i) {
            continue;
        }
        let previous_dot = i > 0 && tokens[i - 1] == ".";
        if let Some(binding) = binding_by_name.get(token)
            && !previous_dot
            && !used.contains(binding)
            && !scopes.iter().any(|scope| scope.borrow().contains(token))
        {
            used.push(*binding);
        }
        if function_bodies.contains_key(token)
            && tokens.get(i + 1).map(String::as_str) == Some("(")
            && !previous_dot
            && !calls.contains(&token.to_owned())
        {
            calls.push(token.to_owned());
        }
    }
    (used, calls)
}

/// `injectDefines`: each define becomes a `const` declaration prepended to the
/// source (`bool`, `i32` for integral numbers, `f32` otherwise, untyped for
/// anything else).
pub fn inject_defines(source: &str, defines: &Value) -> String {
    let Some(obj) = defines.as_object() else {
        // `Object.keys` of a non-object define set: arrays enumerate their indices,
        // primitives have no keys.
        if let Value::Array(items) = defines {
            if items.is_empty() {
                return source.to_owned();
            }
            let mut injected = String::new();
            for (i, v) in items.iter().enumerate() {
                injected.push_str(&define_line(&i.to_string(), v));
            }
            return injected + source;
        }
        return source.to_owned();
    };
    if obj.is_empty() {
        return source.to_owned();
    }
    let mut injected = String::new();
    for (key, value) in obj.iter() {
        injected.push_str(&define_line(key, value));
    }
    injected + source
}

fn define_line(key: &str, value: &Value) -> String {
    match value {
        Value::Bool(b) => format!("const {key}: bool = {b};\n"),
        Value::Number(n) => {
            if value.is_integer() {
                format!("const {key}: i32 = {};\n", number_to_string(*n))
            } else {
                format!("const {key}: f32 = {};\n", number_to_string(*n))
            }
        }
        other => format!("const {key} = {};\n", to_js_string(other)),
    }
}

/// `computeWgslTypeSize`: `(size, align)`, `(0, 4)` for unrecognized types.
///
/// The reference computes these sizes with JavaScript doubles, so the helpers
/// return `f64` and a large array count grows past `u64` without panicking or
/// wrapping to zero. Conversion to a device size happens in one checked step
/// before allocation.
pub fn compute_wgsl_type_size(type_expr: &str) -> (f64, f64) {
    let array_re = JsRegex::new(r"^array\s*<\s*(.+?)\s*,\s*(\d+)\s*>$", "");
    if let Some(caps) = array_re.exec(type_expr) {
        let elem_type = group(&caps, 1).unwrap();
        let count = parse_int(group(&caps, 2).unwrap(), 10);
        let (elem_size, elem_align) = compute_wgsl_type_size(elem_type);
        let stride = elem_size.max(16.0);
        return (stride * count, elem_align.max(16.0));
    }
    let t: String = type_expr
        .chars()
        .filter(|c| !is_js_whitespace(*c))
        .collect();
    match t.as_str() {
        "f32" | "i32" | "u32" | "bool" => (4.0, 4.0),
        "f16" => (2.0, 2.0),
        "vec2<f32>" | "vec2f" | "vec2<i32>" | "vec2i" | "vec2<u32>" | "vec2u" => (8.0, 8.0),
        "vec3<f32>" | "vec3f" | "vec3<i32>" | "vec3i" | "vec3<u32>" | "vec3u" => (12.0, 16.0),
        "vec4<f32>" | "vec4f" | "vec4<i32>" | "vec4i" | "vec4<u32>" | "vec4u" => (16.0, 16.0),
        "mat3x3<f32>" | "mat3x3f" => (48.0, 16.0),
        "mat4x4<f32>" | "mat4x4f" => (64.0, 16.0),
        _ => (0.0, 4.0),
    }
}

/// `computeWgslStructSize`: std140-style size of a struct body, rounded to the
/// largest member alignment. Unknown member types are skipped.
pub fn compute_wgsl_struct_size(body: &str) -> f64 {
    let cleaned = JsRegex::new(r"//[^\n]*", "g").replace_all(body, "");
    let chars: Vec<char> = cleaned.chars().collect();
    let mut fields: Vec<String> = Vec::new();
    let mut depth = 0i64;
    let mut start = 0usize;
    for (i, &c) in chars.iter().enumerate() {
        if c == '<' {
            depth += 1;
        } else if c == '>' {
            depth -= 1;
        } else if (c == ',' || c == ';') && depth == 0 {
            let piece: String = chars[start..i].iter().collect();
            let piece = trim(&piece);
            if !piece.is_empty() {
                fields.push(piece.to_owned());
            }
            start = i + 1;
        }
    }
    let tail: String = chars[start.min(chars.len())..].iter().collect();
    let tail = trim(&tail);
    if !tail.is_empty() {
        fields.push(tail.to_owned());
    }

    let mut offset = 0.0f64;
    let mut max_align = 4.0f64;
    for field in &fields {
        let Some(colon) = field.find(':') else {
            continue;
        };
        let type_expr = trim(&field[colon + 1..]);
        let (size, align) = compute_wgsl_type_size(type_expr);
        if size == 0.0 {
            continue;
        }
        offset = (offset / align).ceil() * align;
        offset += size;
        if align > max_align {
            max_align = align;
        }
    }
    (offset / max_align).ceil() * max_align
}

fn strip_backend_wgsl_comments(source: &str) -> String {
    let blocks = JsRegex::new(r"/\*(?:\s|\S)*?\*/", "g").replace_all(source, " ");
    JsRegex::new(r"//[^\n]*", "g").replace_all(&blocks, "")
}

pub fn extract_wgsl_struct_body(source: &str, name: &str) -> Option<String> {
    if source.is_empty() || name.is_empty() {
        return None;
    }
    let cleaned = strip_backend_wgsl_comments(source);
    let decl = JsRegex::new(&format!(r"\bstruct\s+{name}\s*\{{"), "");
    let start = decl.exec(&cleaned)?.get(0)?.end();
    let mut depth = 1usize;
    for (index, c) in cleaned[start..].char_indices() {
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return Some(cleaned[start..start + index].to_owned());
            }
        }
    }
    None
}

pub fn count_fragment_outputs(source: &str, entry_point: &str) -> usize {
    if source.is_empty() || entry_point.is_empty() {
        return 1;
    }
    let cleaned = strip_backend_wgsl_comments(source);
    let decl = JsRegex::new(&format!(r"@fragment\s*fn\s+{entry_point}\s*\("), "");
    let Some(m) = decl.exec(&cleaned) else {
        return 1;
    };
    let mut i = m.get(0).unwrap().end();
    let mut depth = 1usize;
    while i < cleaned.len() && depth > 0 {
        match cleaned.as_bytes()[i] {
            b'(' => depth += 1,
            b')' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    let Some(end) = cleaned[i..].find('{') else {
        return 1;
    };
    let returned = &cleaned[i..i + end];
    if !returned.contains("->") {
        return 1;
    }
    let locations = JsRegex::new(r"@location\s*\(", "g");
    let inline = locations.count(returned);
    if inline > 0 {
        return inline;
    }
    let type_decl = JsRegex::new(r"->\s*([A-Za-z_]\w*)", "");
    let Some(ty) = type_decl.exec(returned) else {
        return 1;
    };
    extract_wgsl_struct_body(&cleaned, group(&ty, 1).unwrap())
        .map(|body| locations.count(&body).max(1))
        .unwrap_or(1)
}

/// `parseDeclaredUniformBufferSize`: the largest struct size among the structs
/// bound as `var<uniform>`, 0 when none is found.
pub fn parse_declared_uniform_buffer_size(source: &str) -> f64 {
    let binding_re = JsRegex::new(r"var<uniform>\s+\w+\s*:\s*(\w+)\s*;", "g");
    let mut largest = 0.0f64;
    for caps in binding_re.exec_all(source) {
        let struct_name = group(&caps, 1).unwrap();
        let Some(body) = extract_wgsl_struct_body(source, struct_name) else {
            continue;
        };
        let size = compute_wgsl_struct_size(&body);
        if size > largest {
            largest = size;
        }
    }
    largest
}

/// One entry of a slot-based uniform layout: a uniform packed into the
/// `components` of vec4 slot `slot`.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotEntry {
    pub name: String,
    /// `entry.slot` (a number; non-numbers coerce to NaN as in `Math.max`).
    pub slot: f64,
    /// `entry.components`: normally a string such as `"xy"`.
    pub components: Value,
}

/// One entry of a byte-based uniform layout (`parseWgslStructByteLayout`).
#[derive(Debug, Clone, PartialEq)]
pub struct ByteEntry {
    pub name: String,
    pub offset: f64,
    pub size: f64,
    /// `'float' | 'int' | 'uint'`.
    pub ty: Value,
    /// Component count.
    pub components: Value,
}

/// A byte layout and the struct size the parser attached to it.
#[derive(Debug, Clone, PartialEq)]
pub struct ByteLayout {
    pub entries: Vec<ByteEntry>,
    /// `layout.structSize` (only parser-produced layouts carry it).
    pub struct_size: Option<f64>,
}

/// A program's `packedUniformLayout`.
#[derive(Debug, Clone, PartialEq)]
pub enum UniformLayout {
    /// `{ type: 'byte', layout: [...] }`.
    Byte(ByteLayout),
    /// The slot format (array entries, or the object format normalized to them).
    Slots(Vec<SlotEntry>),
}

fn component_rank(components: &Value) -> i64 {
    let first = match components {
        Value::String(s) => s.chars().next().map(String::from),
        Value::Array(a) => a.first().map(to_js_string),
        _ => None,
    };
    match first.as_deref() {
        Some("x") => 0,
        Some("y") => 1,
        Some("z") => 2,
        Some("w") => 3,
        _ => i64::MIN,
    }
}

/// The reference's `(a, b) => a.slot - b.slot || componentOrder[...] - ...` sort.
fn sort_slots(layout: &mut [SlotEntry]) {
    layout.sort_by(|a, b| {
        if a.slot != b.slot {
            return a
                .slot
                .partial_cmp(&b.slot)
                .unwrap_or(std::cmp::Ordering::Equal);
        }
        component_rank(&a.components).cmp(&component_rank(&b.components))
    });
}

/// `parsePackedUniformLayout`: the byte layout of a plain uniform struct, else
/// the comment-annotated named-struct layout, else the `params.field.c` access
/// layout, else the `uniforms.data[N].c` unpack layout.
pub fn parse_packed_uniform_layout(source: &str) -> Option<UniformLayout> {
    if let Some(byte) = parse_wgsl_struct_byte_layout(source)
        && !byte.entries.is_empty()
    {
        return Some(UniformLayout::Byte(byte));
    }
    if let Some(named) = parse_named_struct_layout(source)
        && !named.is_empty()
    {
        return Some(UniformLayout::Slots(named));
    }
    if let Some(access) = parse_params_access_layout(source)
        && !access.is_empty()
    {
        return Some(UniformLayout::Slots(access));
    }
    if !source.contains("uniforms.data[") {
        return None;
    }
    let unpack_re = JsRegex::new(
        r"(?:let\s+)?(\w+)(?:\s*:\s*[^\n=]+)?\s*=\s*(?:max\s*\([^,]+,\s*)?(?:i32\s*\(\s*)?uniforms\.data\[(\d+)\]\.([xyzw]+)",
        "g",
    );
    let mut layout = Vec::new();
    for caps in unpack_re.exec_all(source) {
        layout.push(SlotEntry {
            name: group(&caps, 1).unwrap().to_owned(),
            slot: parse_int(group(&caps, 2).unwrap(), 10),
            components: Value::from(group(&caps, 3).unwrap()),
        });
    }
    if layout.is_empty() {
        return None;
    }
    sort_slots(&mut layout);
    Some(UniformLayout::Slots(layout))
}

/// `getWgslTypeInfo`: `(size, align, baseType, components)`.
pub fn get_wgsl_type_info(ty: &str) -> (u64, u64, &'static str, u32) {
    match ty.to_lowercase().as_str() {
        "f32" => (4, 4, "float", 1),
        "i32" => (4, 4, "int", 1),
        "u32" => (4, 4, "uint", 1),
        "vec2f" | "vec2<f32>" => (8, 8, "float", 2),
        "vec3f" | "vec3<f32>" => (12, 16, "float", 3),
        "vec4f" | "vec4<f32>" => (16, 16, "float", 4),
        "vec2i" | "vec2<i32>" => (8, 8, "int", 2),
        "vec3i" | "vec3<i32>" => (12, 16, "int", 3),
        "vec4i" | "vec4<i32>" => (16, 16, "int", 4),
        "vec2u" | "vec2<u32>" => (8, 8, "uint", 2),
        "vec3u" | "vec3<u32>" => (12, 16, "uint", 3),
        "vec4u" | "vec4<u32>" => (16, 16, "uint", 4),
        _ => (4, 4, "float", 1),
    }
}

const PARAM_STRUCT_RE: &str = r"struct\s+(\w*(?:Params|Uniforms|Config|Settings))\s*\{([^}]+)\}";

/// `parseWgslStructByteLayout`: the byte layout of the first param-like struct
/// when it has no arrays and no `// (a, b, ...)` annotations, is bound as a
/// `var<uniform>`, and is used as `var.field`.
pub fn parse_wgsl_struct_byte_layout(source: &str) -> Option<ByteLayout> {
    // Strip WGSL line and nested block comments while keeping 1-to-1 offsets
    // so commented-out structs, fields, or array<...> mentions cannot skew
    // layout offsets, while rawBody still preserves component annotations.
    let clean_source = strip_wgsl_comments(source);
    let struct_re = JsRegex::new(PARAM_STRUCT_RE, "gi");
    let caps = struct_re.exec(&clean_source)?;
    let struct_name = group(&caps, 1).unwrap();
    let struct_body = group(&caps, 2).unwrap();
    let raw_body: String = {
        let raw_chars: Vec<char> = source.chars().collect();
        let body_start = clean_source[..caps.get(2).unwrap().start()].chars().count();
        let body_len = struct_body.chars().count();
        raw_chars[body_start..(body_start + body_len).min(raw_chars.len())]
            .iter()
            .collect()
    };
    let clean_source = clean_source.as_str();
    let struct_body = struct_body;

    if JsRegex::new(r"\barray\s*<", "").test(struct_body) {
        return None;
    }
    if JsRegex::new(r"\/\/\s*\(\s*\w+(?:\s*,\s*\w+)+\s*\)", "").test(&raw_body) {
        return None;
    }
    let binding_re = JsRegex::new(
        &format!(r"var<uniform>\s+(\w+)\s*:\s*{struct_name}\s*;"),
        "",
    );
    let binding = binding_re.exec(clean_source)?;
    let uniform_var_name = group(&binding, 1).unwrap();

    let field_re = JsRegex::new(
        r"(\w+)\s*:\s*(f32|i32|u32|vec2f|vec3f|vec4f|vec2<f32>|vec3<f32>|vec4<f32>|vec2i|vec3i|vec4i|vec2<i32>|vec3<i32>|vec4<i32>|vec2u|vec3u|vec4u|vec2<u32>|vec3<u32>|vec4<u32>)",
        "gi",
    );
    let mut entries = Vec::new();
    let mut offset = 0u64;
    let mut max_align = 4u64;
    for field in field_re.exec_all(struct_body) {
        let field_name = group(&field, 1).unwrap();
        let field_type = group(&field, 2).unwrap().to_lowercase();
        let (size, align, base_type, components) = get_wgsl_type_info(&field_type);
        max_align = max_align.max(align);
        offset = offset.div_ceil(align) * align;
        if field_name.starts_with('_') || field_name.to_lowercase().starts_with("pad") {
            offset += size;
            continue;
        }
        entries.push(ByteEntry {
            name: field_name.to_owned(),
            offset: offset as f64,
            size: size as f64,
            ty: Value::from(base_type),
            components: Value::from(components),
        });
        offset += size;
    }
    let struct_size = offset.div_ceil(max_align) * max_align;

    let usage_re = JsRegex::new(&format!(r"{uniform_var_name}\.(\w+)"), "");
    if !usage_re.test(clean_source) {
        return None;
    }
    if entries.is_empty() {
        return None;
    }
    Some(ByteLayout {
        entries,
        struct_size: Some(struct_size as f64),
    })
}

/// `parseNamedStructLayout`: slot layouts from `// (name1, name2, ...)` field
/// annotations of every param-like struct (single-component fields without an
/// annotation use the field name).
pub fn parse_named_struct_layout(source: &str) -> Option<Vec<SlotEntry>> {
    const COMPONENT_NAMES: [&str; 4] = ["x", "y", "z", "w"];
    let mut layout = Vec::new();
    let struct_re = JsRegex::new(PARAM_STRUCT_RE, "gi");
    let field_re = JsRegex::new(
        r"(\w+)\s*:\s*(vec[234]<f32>|f32|i32|u32|array<[^>]+>)[^,;\n]*(?:,|;)?\s*(?:\/\/\s*\(([^)]+)\))?",
        "gi",
    );
    for structure in struct_re.exec_all(source) {
        let struct_body = group(&structure, 2).unwrap();
        // Each field takes one vec4 slot.
        for (slot, field) in field_re.exec_all(struct_body).enumerate() {
            let field_name = group(&field, 1).unwrap();
            let field_type = group(&field, 2).unwrap();
            let comment_names = group(&field, 3);
            let mut num_components = 4usize;
            if field_type == "f32" || field_type == "i32" || field_type == "u32" {
                num_components = 1;
            } else if field_type.starts_with("vec2") {
                num_components = 2;
            } else if field_type.starts_with("vec3") {
                num_components = 3;
            } else if field_type.starts_with("vec4") {
                num_components = 4;
            }
            if let Some(comment_names) = comment_names {
                let names: Vec<&str> = comment_names.split(',').map(trim).collect();
                for (i, name) in names.iter().enumerate().take(num_components) {
                    let lower = name.to_lowercase();
                    if !name.is_empty()
                        && *name != "_"
                        && !lower.starts_with("pad")
                        && !lower.starts_with("unused")
                        && !name.starts_with('_')
                    {
                        layout.push(SlotEntry {
                            name: (*name).to_owned(),
                            slot: slot as f64,
                            components: Value::from(COMPONENT_NAMES[i]),
                        });
                    }
                }
            } else if num_components == 1 {
                layout.push(SlotEntry {
                    name: field_name.to_owned(),
                    slot: slot as f64,
                    components: Value::from("x"),
                });
            }
        }
    }
    if layout.is_empty() {
        None
    } else {
        Some(layout)
    }
}

/// `parseParamsAccessLayout`: slot layouts from `let v = params.field.c;`
/// statements against the field order of the first param-like struct.
pub fn parse_params_access_layout(source: &str) -> Option<Vec<SlotEntry>> {
    let struct_re = JsRegex::new(
        r"struct\s+\w*(?:Params|Uniforms|Config|Settings)\s*\{([^}]+)\}",
        "gi",
    );
    let structure = struct_re.exec(source)?;
    let struct_body = group(&structure, 1).unwrap();
    let field_order_re = JsRegex::new(
        r"(\w+)\s*:\s*(?:vec[234]<f32>|f32|i32|u32|array<[^>]+>)",
        "gi",
    );
    let mut field_slots: IndexMap<String, u32> = IndexMap::new();
    for (slot, field) in field_order_re.exec_all(struct_body).enumerate() {
        field_slots.insert(group(&field, 1).unwrap().to_owned(), slot as u32);
    }
    let access_re = JsRegex::new(
        r"(?:let\s+)?(\w+)(?:\s*:\s*[^=\n]+)?\s*=\s*(?:i32\s*\(\s*)?params\.(\w+)\.([xyzw]+)",
        "g",
    );
    let mut layout = Vec::new();
    for access in access_re.exec_all(source) {
        let var_name = group(&access, 1).unwrap();
        let field_name = group(&access, 2).unwrap();
        let components = group(&access, 3).unwrap();
        if let Some(&slot) = field_slots.get(field_name) {
            layout.push(SlotEntry {
                name: var_name.to_owned(),
                slot: slot as f64,
                components: Value::from(components),
            });
        }
    }
    sort_slots(&mut layout);
    if layout.is_empty() {
        None
    } else {
        Some(layout)
    }
}

/// Normalize a definition-provided `spec.uniformLayout` value the way
/// `packUniformsWithLayout` reads it: `{type: 'byte', layout: [...]}`, an array of
/// `{name, slot, components}`, or an object `{name: {slot, components}}`.
pub fn normalize_spec_layout(layout: &Value) -> UniformLayout {
    if let Value::Object(o) = layout
        && o.get("type").and_then(Value::as_str) == Some("byte")
        && let Some(Value::Array(entries)) = o.get("layout")
    {
        let entries = entries
            .iter()
            .map(|e| ByteEntry {
                name: to_js_string(e.get("name")),
                offset: crate::jsv::to_number(e.get("offset")),
                size: crate::jsv::to_number(e.get("size")),
                ty: e.get("type").clone(),
                components: e.get("components").clone(),
            })
            .collect();
        return UniformLayout::Byte(ByteLayout {
            entries,
            struct_size: None,
        });
    }
    match layout {
        Value::Array(entries) => UniformLayout::Slots(
            entries
                .iter()
                .map(|e| SlotEntry {
                    name: to_js_string(e.get("name")),
                    slot: crate::jsv::to_number(e.get("slot")),
                    components: e.get("components").clone(),
                })
                .collect(),
        ),
        Value::Object(o) => UniformLayout::Slots(
            o.iter()
                .map(|(name, spec)| SlotEntry {
                    name: name.clone(),
                    slot: crate::jsv::to_number(spec.get("slot")),
                    components: spec.get("components").clone(),
                })
                .collect(),
        ),
        _ => UniformLayout::Slots(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_nested_comments_keeping_lines() {
        let s = "a /* b /* c */ d */ e // f\ng";
        assert_eq!(strip_wgsl_comments(s), "a                   e     \ng");
    }

    #[test]
    fn bindings_drop_dead_names_and_sort() {
        let src = "@group(0) @binding(2) var<uniform> u: U;\n\
                   @group(0) @binding(0) var tex: texture_2d<f32>;\n\
                   @group(0) @binding(1) var samp: sampler;\n\
                   @group(0) @binding(3) var dead: texture_2d<f32>; // dead dead\n\
                   fn main() { let c = textureSample(tex, samp, vec2f(0.0)) * u.x; }";
        let b = parse_shader_bindings(src);
        let names: Vec<_> = b.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, ["tex", "samp", "u"]);
        assert_eq!(b[2].kind, BindingKind::Uniform);
        assert_eq!(b[2].type_decl, "U");
    }

    #[test]
    fn binding_parser_classifies_writable_3d_storage_textures() {
        let src = "@group(0) @binding(0) var volumeOut: texture_storage_3d<rgba8unorm, write>;\n\
                   @compute @workgroup_size(4, 4, 4)\n\
                   fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
                       textureStore(volumeOut, vec3<i32>(gid), vec4<f32>(1.0));\n\
                   }";
        let b = parse_shader_bindings(src);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].kind, BindingKind::StorageTexture);
        assert_eq!(b[0].name, "volumeOut");
    }

    #[test]
    fn sampler_texture_uses_track_sampling_calls_only() {
        let src = "// textureSample(surfaceTex, volSampler, uv) is dead commentary.\n\
                   @group(0) @binding(0) var volTex: texture_3d<f32>;\n\
                   @group(0) @binding(1) var volSampler: sampler;\n\
                   @group(0) @binding(2) var surfaceTex: texture_2d<f32>;\n\
                   @group(0) @binding(3) var surfaceSampler: sampler;\n\
                   fn main() -> vec4f {\n\
                       return textureSample(surfaceTex, surfaceSampler, vec2f(0.5)) +\n\
                           textureSampleLevel(volTex, volSampler, vec3f(0.5), 0.0);\n\
                   }";
        let uses = parse_sampler_texture_uses(src);
        assert_eq!(uses.get("volSampler").unwrap(), &Some("volTex".to_owned()));
        assert_eq!(
            uses.get("surfaceSampler").unwrap(),
            &Some("surfaceTex".to_owned())
        );
        let shared = parse_sampler_texture_uses(
            "fn f() { textureSample(a, s, uv); textureSample(b, s, uv); }",
        );
        assert_eq!(shared.get("s").unwrap(), &None);
    }

    #[test]
    fn defines_follow_js_number_formatting() {
        let defines = Value::from_json(r#"{"A":3,"B":0.5,"C":true,"D":"vec2f(1.0)"}"#).unwrap();
        assert_eq!(
            inject_defines("X", &defines),
            "const A: i32 = 3;\nconst B: f32 = 0.5;\nconst C: bool = true;\nconst D = vec2f(1.0);\nX"
        );
        assert_eq!(inject_defines("X", &Value::object()), "X");
    }

    #[test]
    fn struct_sizes() {
        assert_eq!(
            compute_wgsl_struct_size("a: f32, b: vec3<f32>, c: f32"),
            32.0
        );
        assert_eq!(
            compute_wgsl_struct_size("data: array<vec4<f32>, 2>, // two slots\n"),
            32.0
        );
        let src = "struct Uniforms { data: array<vec4<f32>, 3>, };\n\
                   @group(0) @binding(0) var<uniform> uniforms: Uniforms;";
        assert_eq!(parse_declared_uniform_buffer_size(src), 48.0);
    }

    /// The reference's doubles, so the helpers hold one result through all three
    /// entry points for an array count that overflows `u64`.
    fn assert_array_sizes_match_reference(type_expr: &str, expected: f64) {
        let body = format!("data: {type_expr},");
        let source = format!(
            "struct Uniforms {{ {body} }}; @group(0) @binding(0) var<uniform> u: Uniforms;"
        );
        let sizes = [
            compute_wgsl_type_size(type_expr).0,
            compute_wgsl_struct_size(&body),
            parse_declared_uniform_buffer_size(&source),
        ];
        assert_eq!(sizes, [expected; 3], "{type_expr}");
    }

    #[test]
    fn oversized_vector_array_count_matches_reference_size() {
        // 16 bytes per element for 2^60 elements: 2^64 exactly, past `u64::MAX`.
        assert_array_sizes_match_reference(
            "array<vec4<f32>, 1152921504606846976>",
            18446744073709551616.0,
        );
    }

    #[test]
    fn oversized_scalar_array_count_matches_reference_size() {
        // A count past the `u64` range keeps the double's magnitude instead of
        // saturating: 16 * 1e20.
        assert_array_sizes_match_reference("array<f32, 99999999999999999999>", 1.6e21);
    }

    #[test]
    fn oversized_array_counts_keep_the_padding_of_later_members() {
        // Two oversized members accumulate to 2^65 instead of saturating at
        // `u64::MAX`.
        assert_eq!(
            compute_wgsl_struct_size(
                "a: array<vec4<f32>, 1152921504606846976>, b: array<vec4<f32>, 1152921504606846976>"
            ),
            36893488147419103232.0
        );
        // A nested array's stride grows with the same double arithmetic.
        assert_eq!(
            compute_wgsl_type_size("array<array<vec4<f32>, 3>, 1152921504606846976>").0,
            55340232221128654848.0
        );
    }

    #[test]
    fn valid_array_sizes_stay_exact() {
        assert_array_sizes_match_reference("array<vec4<f32>, 2>", 32.0);
        assert_array_sizes_match_reference("array<f32, 3>", 48.0);
    }

    #[test]
    fn uniform_struct_braces_in_comments_do_not_truncate_layout() {
        let source = "struct Uniforms { first: vec4<f32>, // }\n /* } { */ second: vec4<f32>, }; @group(0) @binding(0) var<uniform> u: Uniforms;";
        assert_eq!(parse_declared_uniform_buffer_size(source), 32.0);
    }

    #[test]
    fn byte_layout_of_plain_struct() {
        let src = "struct Params { resolution: vec2f, time: f32, _pad: f32, color: vec3<f32>, count: i32, }\n\
                   @group(0) @binding(0) var<uniform> u: Params;\n\
                   fn f() { let x = u.time; }";
        let Some(UniformLayout::Byte(layout)) = parse_packed_uniform_layout(src) else {
            panic!("expected a byte layout");
        };
        let fields: Vec<_> = layout
            .entries
            .iter()
            .map(|e| (e.name.as_str(), e.offset, e.size))
            .collect();
        assert_eq!(
            fields,
            [
                ("resolution", 0.0, 8.0),
                ("time", 8.0, 4.0),
                ("color", 16.0, 12.0),
                ("count", 28.0, 4.0)
            ]
        );
        assert_eq!(layout.struct_size, Some(32.0));
    }

    #[test]
    fn named_struct_layout_from_annotations() {
        let src = "struct FooParams {\n\
                   dims_freq : vec4<f32>,  // (width, height, channels, frequency)\n\
                   settings : vec4<f32>,   // (octaves, _, pad0, seed)\n\
                   };\n";
        let layout = parse_named_struct_layout(src).unwrap();
        let entries: Vec<_> = layout
            .iter()
            .map(|e| (e.name.as_str(), e.slot, e.components.as_str().unwrap()))
            .collect();
        assert_eq!(
            entries,
            [
                ("width", 0.0, "x"),
                ("height", 0.0, "y"),
                ("channels", 0.0, "z"),
                ("frequency", 0.0, "w"),
                ("octaves", 1.0, "x"),
                ("seed", 1.0, "w")
            ]
        );
    }

    #[test]
    fn data_array_unpack_layout() {
        let src = "struct Uniforms { data: array<vec4<f32>, 2> };\n\
                   @group(0) @binding(0) var<uniform> uniforms: Uniforms;\n\
                   fn f() {\n let res = uniforms.data[0].xy;\n let t: f32 = uniforms.data[0].z;\n\
                   let n = i32(uniforms.data[1].x);\n let s = max(1, i32(uniforms.data[0].w));\n }";
        let Some(UniformLayout::Slots(layout)) = parse_packed_uniform_layout(src) else {
            panic!("expected a slot layout");
        };
        let entries: Vec<_> = layout
            .iter()
            .map(|e| (e.name.as_str(), e.slot, e.components.as_str().unwrap()))
            .collect();
        assert_eq!(
            entries,
            [
                ("res", 0.0, "xy"),
                ("t", 0.0, "z"),
                ("s", 0.0, "w"),
                ("n", 1.0, "x")
            ]
        );
    }

    #[test]
    fn entry_point_detection() {
        let src = "@vertex\nfn vs(x: u32) -> V { }\n@fragment fn fs_main(in: V) -> @location(0) vec4f { }\n\
                   @compute @workgroup_size(8, 8, 1)\nfn cs(@builtin(global_invocation_id) id: vec3u) { }";
        let ep = detect_entry_points(src);
        assert_eq!(ep.vertex.as_deref(), Some("vs"));
        assert_eq!(ep.fragment.as_deref(), Some("fs_main"));
        assert_eq!(ep.compute.as_deref(), Some("cs"));
    }

    const TWO_VOLUME_SOURCES: &str = "@group(0) @binding(0) var volumeOut: texture_storage_3d<rgba8unorm, write>;\n\
        @group(0) @binding(1) var otherOut: texture_storage_3d<rgba8unorm, write>;\n";

    fn parse_entry(source: &str) -> IndexMap<String, Vec<u32>> {
        parse_entry_point_bindings(source, &parse_shader_bindings(source))
    }

    #[test]
    fn selected_entry_point_includes_storage_textures_reached_through_helper_calls() {
        let src = TWO_VOLUME_SOURCES.to_owned()
            + "fn writeVolume() { textureStore(volumeOut, vec3<i32>(0), vec4<f32>(1.0)); }\n\
               fn nested() { writeVolume(); }\n\
               @compute @workgroup_size(1) fn main() { nested(); /* otherOut belongs to another entry */ }\n\
               @compute @workgroup_size(1) fn other() {\n\
                   textureStore(otherOut, vec3<i32>(0), vec4<f32>(0.5));\n\
               }";
        let selected = parse_entry(&src);
        assert_eq!(selected.get("main").unwrap(), &vec![0]);
        assert_eq!(selected.get("other").unwrap(), &vec![1]);
    }

    #[test]
    fn helper_struct_members_named_like_another_entry_resource_do_not_bind_it() {
        let src = TWO_VOLUME_SOURCES.to_owned()
            + "struct Marker { otherOut: u32, }\n\
               fn writeVolume() {\n\
                   let marker = Marker(1u);\n\
                   if (marker.otherOut == 1u) {\n\
                       textureStore(volumeOut, vec3<i32>(0), vec4<f32>(1.0));\n\
                   }\n\
               }\n\
               @compute @workgroup_size(1) fn main() { writeVolume(); }\n\
               @compute @workgroup_size(1) fn other() {\n\
                   textureStore(otherOut, vec3<i32>(0), vec4<f32>(0.5));\n\
               }";
        let selected = parse_entry(&src);
        assert_eq!(selected.get("main").unwrap(), &vec![0]);
        assert_eq!(selected.get("other").unwrap(), &vec![1]);
    }

    #[test]
    fn helper_parameters_and_local_variables_shadow_unrelated_storage_resources() {
        let src = TWO_VOLUME_SOURCES.to_owned()
            + "fn writeVolume(otherOut: u32) {\n\
                   if (otherOut == 1u) {\n\
                       textureStore(volumeOut, vec3<i32>(0), vec4<f32>(1.0));\n\
                   }\n\
               }\n\
               fn nested() { let otherOut = 1u; writeVolume(otherOut); }\n\
               @compute @workgroup_size(1) fn main() { nested(); }\n\
               @compute @workgroup_size(1) fn other() {\n\
                   textureStore(otherOut, vec3<i32>(0), vec4<f32>(0.5));\n\
               }";
        let selected = parse_entry(&src);
        assert_eq!(selected.get("main").unwrap(), &vec![0]);
        assert_eq!(selected.get("other").unwrap(), &vec![1]);
    }

    #[test]
    fn a_for_loop_local_stops_shadowing_the_global_storage_resource_after_the_loop() {
        let src = TWO_VOLUME_SOURCES.to_owned()
            + "fn writeVolume() {\n\
                   for (var volumeOut = 0u; volumeOut < 1u; volumeOut = volumeOut + 1u) {}\n\
                   textureStore(volumeOut, vec3<i32>(0), vec4<f32>(1.0));\n\
               }\n\
               @compute @workgroup_size(1) fn main() { writeVolume(); }";
        let selected = parse_entry(&src);
        assert_eq!(selected.get("main").unwrap(), &vec![0]);
    }

    #[test]
    fn byte_layout_parser_strips_line_and_nested_block_comments() {
        let cases = [
            "struct Uniforms {\n    // legacy: f32 (removed)\n    scale: f32,\n}\n@group(0) @binding(0) var<uniform> u: Uniforms;\n@fragment fn fs_main() -> @location(0) vec4f { return vec4f(u.scale); }\n",
            "struct Uniforms {\n    /* oldOffset: vec2f /* nested: vec4f } */ trailing: i32 */\n    scale: f32,\n}\n@group(0) @binding(0) var<uniform> u: Uniforms;\n@fragment fn fs_main() -> @location(0) vec4f { return vec4f(u.scale); }\n",
            "struct Uniforms {\n    // previously array<vec4f, 4>\n    /* also array<f32, 8> */\n    scale: f32,\n}\n@group(0) @binding(0) var<uniform> u: Uniforms;\n@fragment fn fs_main() -> @location(0) vec4f { return vec4f(u.scale); }\n",
            "// struct OldUniforms { stale: vec4f }\nstruct Uniforms {\n    scale: f32,\n}\n@group(0) @binding(0) var<uniform> u: Uniforms;\n@fragment fn fs_main() -> @location(0) vec4f { return vec4f(u.scale); }\n",
        ];
        for source in cases {
            let layout = parse_wgsl_struct_byte_layout(source).expect("layout");
            assert_eq!(layout.entries.len(), 1);
            assert_eq!(layout.entries[0].name, "scale");
            assert_eq!(layout.entries[0].offset, 0.0);
            assert_eq!(layout.entries[0].size, 4.0);
            assert_eq!(layout.struct_size, Some(4.0));
        }
        let annotated = "struct Uniforms {\n    data: vec4f, // (width, height, time, seed)\n}\n@group(0) @binding(0) var<uniform> u: Uniforms;\n@fragment fn fs_main() -> @location(0) vec4f { return u.data; }\n";
        assert!(parse_wgsl_struct_byte_layout(annotated).is_none());
    }

    #[test]
    fn entry_point_scanners_strip_comments_and_parse_nested_attributes() {
        let source = "\n// @vertex fn old_vs() -> @builtin(position) vec4f { return vec4f(0.0); }\n/* @fragment fn old_fs() -> @location(0) vec4f { return vec4f(0.0); }\n   /* @compute @workgroup_size(8) fn old_cs() {} */\n*/\n@vertex\nfn real_vs() -> @builtin(position) vec4f { return vec4f(0.0); }\n@fragment\nfn real_fs() -> @location(0) vec4f { return vec4f(1.0); }\n@compute @workgroup_size(buf_x, 8)\nfn sim_main() {}\n@compute @workgroup_size((buf_x), (4 + 4))\nfn nested_main() {}\n";
        let detected = detect_entry_points(source);
        assert_eq!(detected.vertex.as_deref(), Some("real_vs"));
        assert_eq!(detected.fragment.as_deref(), Some("real_fs"));
        assert_eq!(detected.compute.as_deref(), Some("sim_main"));
        let names: Vec<String> = scan_wgsl_entry_points(&strip_wgsl_comments(source))
            .into_iter()
            .map(|entry| entry.name)
            .collect();
        assert_eq!(names, vec!["real_vs", "real_fs", "sim_main", "nested_main"]);
    }

    #[test]
    fn a_local_declaration_sees_the_global_storage_resource_in_its_initializer() {
        for statement in [
            "let otherOut = textureDimensions(otherOut); if (otherOut.x == 8u) { textureStore(volumeOut, vec3<i32>(0), vec4<f32>(1.0)); }",
            "var otherOut = textureDimensions(otherOut); if (otherOut.x == 8u) { textureStore(volumeOut, vec3<i32>(0), vec4<f32>(1.0)); }",
            "for (var otherOut = textureDimensions(otherOut).x; otherOut > 0u; otherOut = otherOut - 1u) {} textureStore(volumeOut, vec3<i32>(0), vec4<f32>(1.0));",
        ] {
            let src = TWO_VOLUME_SOURCES.to_owned()
                + &format!(
                    "fn writeVolume() {{ {statement} }}\n\
                     @compute @workgroup_size(1) fn main() {{ writeVolume(); }}\n\
                     @compute @workgroup_size(1) fn other() {{\n\
                         textureStore(otherOut, vec3<i32>(0), vec4<f32>(0.5));\n\
                     }}"
                );
            let selected = parse_entry(&src);
            let mut used = selected.get("main").unwrap().clone();
            used.sort();
            assert_eq!(
                used,
                vec![0, 1],
                "initializer lost the global resource: {statement}"
            );
        }
    }
}
