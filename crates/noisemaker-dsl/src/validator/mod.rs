//! Port of `lang/validator.js`: the semantic validator of the Polymorphic DSL.
//!
//! [`validate`] turns the parser's AST into the planned chains the expander
//! consumes — `{plans, diagnostics, render, vars, searchNamespaces}` — exactly as
//! the reference does, including its diagnostics (codes, messages, identifiers,
//! locations), its quirks and the `TypeError`s its code raises on some inputs.
//!
//! The port keeps the reference's function boundaries: every inner function of
//! `validate` is a method of [`Validator`] with the same name in snake case. The
//! reference manipulates one shared, mutable object graph (see `heap.rs`); the port
//! does the same and serializes the graph once at the end, so every output shows
//! the final state of every shared object, as `JSON.stringify` of the reference's
//! result does.
//!
//! Helpers ported alongside: `lang/enumPaths.js` ([`enum_paths`]),
//! `lang/stringLiterals.js` ([`string_literals`]) and `checkEffectAlias`
//! ([`aliases`]). The registries the reference imports (`ops`,
//! `enums`, the starter ops, the alias tables) are the [`Registry`]; `stdEnums`
//! is [`Registry::std_enums`]. `new Function` syntax checks are [`func_syntax`].

pub mod aliases;
pub mod enum_paths;
pub mod func_syntax;
#[cfg(test)]
mod gap_838_tests;
mod heap;
mod parts;
mod randomize;
#[cfg(test)]
mod reference_tests;
#[cfg(test)]
mod seed_s012_tests;
pub mod string_literals;

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::IndexMap;

use crate::diagnostics;
use crate::error::JsError;
use crate::registry::Registry;
use crate::value::{Object, Value};

use enum_paths::{
    apply_enum_prefix, normalize_member_path, normalize_member_path_v, path_starts_with,
};
use func_syntax::{FuncSyntax, check_function_body};
use heap::{V, greater_than, less_than, utf16_prefix};

/// STRICT ALLOWLIST FOR STRING PARAMETERS (`ALLOWED_STRING_PARAMS`):
/// `"<func>.<param>"`. Do not expand it.
const ALLOWED_STRING_PARAMS: &[&str] = &[
    "text.text",
    "text.font",
    "text.justify",
    "text.style",
    "midi.name",
    "midi.id",
    "audio.name",
    "audio.id",
];

/// `stateSurfaces`.
const STATE_SURFACES: &[&str] = &["time", "frame", "mouse", "resolution", "seed", "a"];

/// `stateValues`.
const STATE_VALUES: &[&str] = &[
    "time",
    "frame",
    "mouse",
    "resolution",
    "seed",
    "a",
    "u1",
    "u2",
    "u3",
    "u4",
    "s1",
    "s2",
    "b1",
    "b2",
    "a1",
    "a2",
    "deltaTime",
];

/// `SURFACE_PASSTHROUGH_CALLS`.
const SURFACE_PASSTHROUGH_CALLS: &[&str] = &["read"];

/// `MAX_AUTOMATION_DEPTH`.
const MAX_AUTOMATION_DEPTH: i64 = 8;

struct ElementIdRecord {
    scope: String,
    id: String,
    at: V,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueAbsolute {
    None,
    Let,
    Seed,
}

fn is_element_id(id: &str) -> bool {
    let mut chars = id.bytes();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

fn source_pos(loc: &V) -> Option<(i64, i64)> {
    if !loc.truthy() {
        return None;
    }
    let line = match loc.get_opt("line") {
        V::Num(n) if n.is_finite() => n as i64,
        _ => return None,
    };
    let col = match loc.get_opt("col") {
        V::Num(n) if n.is_finite() => n as i64,
        _ => match loc.get_opt("column") {
            V::Num(n) if n.is_finite() => n as i64,
            _ => return None,
        },
    };
    Some((line, col))
}

fn is_effect_value(value: &V) -> Result<bool, JsError> {
    if !value.truthy() {
        return Ok(false);
    }
    let ty = value.get_opt("type");
    if !ty.is_str("Chain") && !ty.is_str("Call") {
        return Ok(false);
    }
    if call_to_surface(value)?.truthy() {
        return Ok(false);
    }
    let head = if ty.is_str("Chain") {
        value.get_opt("chain").get_opt("0")
    } else {
        value.clone()
    };
    Ok(head.truthy() && head.get_opt("type").is_str("Call") && head.get_opt("name").truthy())
}

fn collect_authored_ids(node: &Value, ids: &mut HashSet<String>) {
    match node {
        Value::Array(items) => {
            for item in items {
                collect_authored_ids(item, ids);
            }
        }
        Value::Object(props) if node.get("type").as_str() != Some("PartDecl") => {
            for id in [node.get("_id"), node.get("kwargs").get("_id")] {
                if id.get("type").as_str() == Some("String")
                    && let Some(value) = id.get("value").as_str().filter(|id| is_element_id(id))
                {
                    ids.insert(value.to_owned());
                }
            }
            for (_, child) in props.iter() {
                collect_authored_ids(child, ids);
            }
        }
        _ => {}
    }
}

fn is_written_mixed(call: &V) -> Result<bool, JsError> {
    if call.get_opt("positionalsByIndex").truthy() {
        return Ok(false);
    }
    let args = call.get("args")?;
    let kwargs = call.get("kwargs")?;
    Ok(args.truthy()
        && args.get("length")?.to_number() > 0.0
        && kwargs.truthy()
        && !object_keys(&kwargs)?.is_empty())
}

/// Unique identity for one `let` declaration, so a half-built producer and a
/// finished sibling that happens to share its name stay distinct.
static LET_DECL_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// The saved producers currently being expanded, innermost last.
    static ACTIVE_LET_DECLS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn drop_marks(node: &V) {
    match node {
        V::Arr(items) => {
            for item in items.borrow().iter() {
                drop_marks(item);
            }
        }
        V::Obj(obj) => {
            if node.get_opt("type").is_str("Call") {
                obj.borrow_mut().remove("positionalsByIndex");
                obj.borrow_mut().remove("_letOccurrence");
                obj.borrow_mut().remove("_letKey");
                obj.borrow_mut().remove("_letScope");
                obj.borrow_mut().remove("_letBody");
                obj.borrow_mut().remove("_letName");
                obj.borrow_mut().remove("_letCounted");
                obj.borrow_mut().remove("_letDeclId");
            }
            obj.borrow_mut().remove("_letIdOrigin");
            for (_, value) in obj.borrow().entries() {
                drop_marks(&value);
            }
        }
        _ => {}
    }
}

/// `AUTOMATION_FIELDS[type]`.
fn automation_fields(ty: &V) -> Option<&'static [&'static str]> {
    match ty.as_str()? {
        "Oscillator" => Some(&["oscType", "min", "max", "speed", "offset", "seed"]),
        "Midi" => Some(&[
            "channel",
            "mode",
            "min",
            "max",
            "sensitivity",
            "name",
            "id",
            "cc",
            "nrpn",
            "zone",
            "members",
        ]),
        "Audio" => Some(&["band", "min", "max", "channel", "name", "id"]),
        _ => None,
    }
}

fn has_str(set: &[&str], v: &V) -> bool {
    v.as_str().is_some_and(|s| set.contains(&s))
}

/// `toBoolean(value)`.
fn to_boolean(value: &V) -> bool {
    match value {
        V::Num(n) => *n != 0.0,
        other => other.truthy(),
    }
}

/// `clamp(value, min, max)` (`min`/`max` apply only when they are numbers).
fn clamp(value: &V, min: &Value, max: &Value) -> V {
    if let Value::Number(min) = min
        && less_than(value, *min)
    {
        return V::Num(*min);
    }
    if let Value::Number(max) = max
        && greater_than(value, *max)
    {
        return V::Num(*max);
    }
    value.clone()
}

/// `Number.isInteger(value)`.
fn is_integer(value: &V) -> bool {
    matches!(value, V::Num(n) if crate::js::is_integer(*n))
}

/// The elements of `value` for an array method call (`value.map(...)`): the
/// TypeError V8 raises for a missing or non-array value.
fn array_for(value: &V, expr: &str, method: &str) -> Result<Vec<V>, JsError> {
    match value {
        V::Arr(a) => Ok(a.borrow().clone()),
        V::Undefined | V::Null => value.get(method).map(|_| Vec::new()),
        _ => Err(JsError::type_error(format!(
            "{expr}.{method} is not a function"
        ))),
    }
}

/// `Object.entries(value)` (own enumerable string-keyed properties).
fn object_entries(value: &V) -> Result<Vec<(String, V)>, JsError> {
    match value {
        V::Obj(o) => Ok(o.borrow().entries()),
        V::Arr(a) => Ok(a
            .borrow()
            .iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v.clone()))
            .collect()),
        V::Str(_) => match value.spread() {
            V::Obj(o) => Ok(o.borrow().entries()),
            _ => unreachable!(),
        },
        V::Undefined | V::Null => Err(JsError::type_error(
            "Cannot convert undefined or null to object",
        )),
        _ => Ok(Vec::new()),
    }
}

/// `Object.keys(value)`.
fn object_keys(value: &V) -> Result<Vec<String>, JsError> {
    Ok(object_entries(value)?.into_iter().map(|(k, _)| k).collect())
}

/// `path.join(sep)` for a JavaScript array.
fn join(path: &V, sep: &str) -> String {
    match path {
        V::Arr(a) => a
            .borrow()
            .iter()
            .map(|e| {
                if e.is_nullish() {
                    String::new()
                } else {
                    e.to_js_string()
                }
            })
            .collect::<Vec<_>>()
            .join(sep),
        other => other.to_js_string(),
    }
}

/// `for (const x of value)` and array destructuring: the elements of an array,
/// the code points of a string. Anything else throws V8's TypeError, whose text
/// depends on the site: `rendered` is the iterated expression where V8 prints it
/// (`calls is not iterable`); `None` where V8 prints the value instead (`number
/// 5 is not iterable (cannot read property Symbol(Symbol.iterator))`).
fn iterate(value: &V, rendered: Option<&str>) -> Result<Vec<V>, JsError> {
    match value {
        V::Arr(a) => Ok(a.borrow().clone()),
        V::Str(s) => Ok(s
            .chars()
            .map(|c| V::str(c.encode_utf8(&mut [0; 4])))
            .collect()),
        _ => Err(JsError::type_error(match rendered {
            Some(expr) => format!("{expr} is not iterable"),
            None => {
                let shown = match value {
                    V::Undefined => "undefined".to_owned(),
                    V::Null => "object null".to_owned(),
                    V::Bool(b) => format!("boolean {b}"),
                    V::Num(n) => format!("number {}", crate::js::number_to_string(*n)),
                    V::Func(_) => "function".to_owned(),
                    _ => "object".to_owned(),
                };
                format!("{shown} is not iterable (cannot read property Symbol(Symbol.iterator))")
            }
        })),
    }
}

/// The numeric value of an array element: a `Number` literal as-is, or the
/// folded value of a `Binary`/`Unary` node whose operands are constant numbers.
/// Any operand that defers to run time leaves the element non-constant, so
/// `None` keeps the `Array element must be a number` fallback for those.
fn const_number(node: &V) -> Option<f64> {
    match node.get_opt("type").as_str() {
        Some("Number") => match node.get_opt("value") {
            V::Num(n) => Some(n),
            _ => None,
        },
        Some("Binary") => {
            let l = const_number(&node.get_opt("left"))?;
            let r = const_number(&node.get_opt("right"))?;
            match node.get_opt("op").as_str() {
                Some("+") => Some(l + r),
                Some("-") => Some(l - r),
                Some("*") => Some(l * r),
                Some("/") => Some(l / r),
                _ => None,
            }
        }
        Some("Unary") => match node.get_opt("op").as_str() {
            Some("-") => Some(-const_number(&node.get_opt("arg"))?),
            _ => None,
        },
        _ => None,
    }
}

/// `value?.join(sep)`: `undefined` for a nullish value, the joined elements of
/// an array; anything else has no `join` method.
fn optional_join(value: &V, expr: &str, sep: &str) -> Result<V, JsError> {
    match value {
        V::Undefined | V::Null => Ok(V::Undefined),
        V::Arr(_) => Ok(V::str(&join(value, sep))),
        _ => Err(JsError::type_error(format!(
            "{expr}?.join is not a function"
        ))),
    }
}

/// `` `${value.slice(0, n)}` `` and the like: the leading part of a string or
/// array, as a template literal shows it.
fn slice_text(value: &V, expr: &str, n: usize) -> Result<V, JsError> {
    match value.slice(expr, Some(n))? {
        V::Str(s) => Ok(V::Str(s)),
        other => Ok(V::str(&other.to_js_string())),
    }
}

/// `/^vol[0-7]$/.test(value)` style checks (`RegExp.prototype.test` converts its
/// argument with `ToString`).
fn is_ref_name(value: &V, prefix: &str) -> bool {
    let s = value.to_js_string();
    s.len() == prefix.len() + 1
        && s.starts_with(prefix)
        && matches!(s.as_bytes()[prefix.len()], b'0'..=b'7')
}

fn strs_to_v(path: &[String]) -> V {
    V::array_from(path.iter().map(|s| V::str(s)).collect())
}

/// `def.choices[name]` (an ordinary object's property read).
fn choices_get(choices: &Value, name: &V) -> V {
    match choices {
        Value::Object(_) => V::from_value(choices).get_opt(&name.to_js_string()),
        Value::Undefined | Value::Null => V::Undefined,
        other => V::from_value(other).get_opt(&name.to_js_string()),
    }
}

/// `getStarterInfo(node)`'s query name: `<namespace.resolved>.<name>` when the
/// call carries a resolved namespace, else its bare name.
fn starter_query_name(node: &V) -> Result<V, JsError> {
    let mut name = node.get("name")?;
    let ns = node.get("namespace")?;
    if ns.truthy() {
        let resolved = ns.get("resolved")?;
        if resolved.truthy() {
            name = V::str(&format!(
                "{}.{}",
                resolved.to_js_string(),
                node.get("name")?.to_js_string()
            ));
        }
    }
    Ok(name)
}

/// `hasEffectExpressionArgument(node)`: true when a let-substituted effect
/// expression carries an expression argument (Call, Chain, Ident, or a
/// literal-let `_varRef`).
fn has_effect_expression_argument(node: &V) -> Result<bool, JsError> {
    if !node.truthy() || node.type_of() != "object" {
        return Ok(false);
    }
    let ty = node.get("type")?;
    if ty.is_str("Chain") {
        if let Some(elems) = node.get("chain")?.elements() {
            for elem in elems {
                if has_effect_expression_argument(&elem)? {
                    return Ok(true);
                }
            }
        }
        return Ok(false);
    }
    if !ty.is_str("Call") {
        return Ok(false);
    }
    let is_expr = |value: &V| -> Result<bool, JsError> {
        if !value.truthy() || value.type_of() != "object" {
            return Ok(false);
        }
        if value.get_opt("_varRef").truthy() {
            return Ok(true);
        }
        let vty = value.get("type")?;
        Ok(vty.is_str("Call") || vty.is_str("Chain") || vty.is_str("Ident"))
    };
    if let Some(args) = node.get("args")?.elements() {
        for arg in args {
            if is_expr(&arg)? {
                return Ok(true);
            }
        }
    }
    let kwargs = node.get("kwargs")?;
    if kwargs.truthy() && kwargs.type_of() == "object" {
        for (_, val) in object_entries(&kwargs)? {
            if is_expr(&val)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// `toSurface(arg)`.
fn to_surface(arg: &V) -> Result<V, JsError> {
    if !arg.truthy() {
        return Ok(V::Null);
    }
    let ty = arg.get("type")?;
    let kind = match ty.as_str() {
        Some("OutputRef") => "output",
        Some("SourceRef") => "source",
        Some("XyzRef") => "xyz",
        Some("VelRef") => "vel",
        Some("RgbaRef") => "rgba",
        Some("MeshRef") => "mesh",
        _ => "",
    };
    if !kind.is_empty() {
        return Ok(V::object_from(vec![
            ("kind", V::str(kind)),
            ("name", arg.get("name")?),
        ]));
    }
    if ty.is_str("Ident") && arg.get("name")?.is_str("none") {
        return Ok(V::object_from(vec![
            ("kind", V::str("output")),
            ("name", V::str("none")),
        ]));
    }
    if ty.is_str("Ident") && has_str(STATE_SURFACES, &arg.get("name")?) {
        return Ok(V::object_from(vec![
            ("kind", V::str("state")),
            ("name", arg.get("name")?),
        ]));
    }
    Ok(V::Null)
}

/// `callToSurface(node)`.
fn call_to_surface(node: &V) -> Result<V, JsError> {
    if !node.truthy() || node.type_of() != "object" {
        return Ok(V::Null);
    }
    let ty = node.get("type")?;
    if ty.is_str("Chain") {
        let chain = node.get("chain")?;
        if let Some(elems) = chain.elements()
            && elems.len() == 1
        {
            return call_to_surface(&elems[0]);
        }
    }
    if !ty.is_str("Call") || !has_str(SURFACE_PASSTHROUGH_CALLS, &node.get("name")?) {
        return Ok(V::Null);
    }
    let mut target = V::Null;
    let args = node.get("args")?;
    if let Some(a) = args.elements()
        && !a.is_empty()
    {
        target = a[0].clone();
    }
    if !target.truthy() {
        let kwargs = node.get("kwargs")?;
        if kwargs.truthy() && kwargs.type_of() == "object" {
            target = kwargs.get("tex")?;
        }
    }
    if !target.truthy() {
        return Ok(V::Null);
    }
    to_surface(&target)
}

/// `firstChainCall(node)`.
fn first_chain_call(node: &V) -> Result<V, JsError> {
    if !node.truthy() || node.type_of() != "object" {
        return Ok(V::Null);
    }
    let ty = node.get("type")?;
    if ty.is_str("Call") {
        return Ok(node.clone());
    }
    if ty.is_str("Chain") {
        let chain = node.get("chain")?;
        let head = if chain.truthy() {
            chain.get("0")?
        } else {
            chain
        };
        return Ok(if head.truthy() && head.get("type")?.is_str("Call") {
            head
        } else {
            V::Null
        });
    }
    Ok(V::Null)
}

/// `buildNamespaceSnapshot(callNamespace)`.
fn build_namespace_snapshot(ns: &V) -> Result<V, JsError> {
    if !ns.truthy() || ns.type_of() != "object" {
        return Ok(V::Null);
    }
    let string_or_null = |v: V| if v.as_str().is_some() { v } else { V::Null };
    let call = V::object_from(vec![
        ("name", string_or_null(ns.get("name")?)),
        ("resolved", string_or_null(ns.get("resolved")?)),
        ("explicit", V::Bool(ns.get("explicit")?.truthy())),
        ("source", string_or_null(ns.get("source")?)),
    ]);
    let snapshot = V::object_from(vec![("call", call.clone())]);
    let search_order = ns.get("searchOrder")?;
    if search_order.is_array() {
        call.set(
            "searchOrder",
            search_order.slice("callNamespace.searchOrder", None)?,
        )?;
    }
    if ns.get("fromOverride")?.truthy() {
        call.set("fromOverride", V::Bool(true))?;
    }
    let resolved = ns.get("resolved")?;
    if resolved.truthy() {
        snapshot.set("resolved", resolved)?;
    }
    Ok(snapshot)
}

/// `new Function('state', \`with(state){ return ${src}; }\`)`: whether V8 accepts
/// the body. Bodies nested deeper than the checker decides are an error (see
/// [`func_syntax`]) rather than a guess.
fn compile_func(src: &V) -> Result<bool, JsError> {
    let body = format!("with(state){{ return {}; }}", src.to_js_string());
    match check_function_body("state", &body) {
        FuncSyntax::Valid => Ok(true),
        FuncSyntax::Invalid(_) => Ok(false),
        FuncSyntax::Undecidable(why) => Err(JsError::error(format!(
            "function body not decided ({why}): () => {}",
            utf16_prefix(&src.to_js_string(), 50)
        ))),
    }
}

/// A function value holding the source text of the reference closure it
/// stands for (what `Function.prototype.toString` returns for it). Nothing ever
/// calls these closures; consumers that print compiled arguments see the
/// reference's text.
fn closure(text: &str) -> V {
    V::Func(Rc::from(text))
}

/// The function `new Function('state', \`with(state){ return ${src}; }\`)`
/// returns, as its `toString()` prints it.
fn compiled_func(src: &V) -> V {
    V::Func(Rc::from(
        format!(
            "function anonymous(state\n) {{\nwith(state){{ return {}; }}\n}}",
            src.to_js_string()
        )
        .as_str(),
    ))
}

// ------------------------------------------------------------ validator hooks

/// What a validator hook receives (`hook({call, originalCall, args, writeName,
/// from, allocateTemp, addStep, addState, pushDiagnostic, states, starter})`).
///
/// The values are snapshots of the reference's live objects; `args` is the
/// argument object the step will carry, and changes a hook makes to it are kept.
pub struct HookContext<'a, 'r> {
    /// The resolved call (`call`).
    pub call: Value,
    /// The AST node of the call (`originalCall`).
    pub original_call: Value,
    /// The resolved arguments (`args`).
    pub args: Value,
    /// The statement's `write()` target name (`writeName`).
    pub write_name: Value,
    /// The step input (`from`).
    pub from: Value,
    /// `getStarterInfo(originalCall)`: `{call, index}` or null (`starter`).
    pub starter: Value,
    validator: &'a mut Validator<'r>,
    chain: &'a mut Vec<V>,
    states: &'a mut Vec<V>,
}

impl HookContext<'_, '_> {
    /// `allocateTemp()`: the next temp index.
    pub fn allocate_temp(&mut self) -> f64 {
        let idx = self.validator.temp_index;
        self.validator.temp_index += 1.0;
        idx
    }

    /// `addStep(step)`: appends an object step to the statement's chain.
    pub fn add_step(&mut self, step: &Value) {
        if matches!(step, Value::Object(_) | Value::Array(_)) {
            self.chain.push(V::from_value(step));
        }
    }

    /// `addState(state)`: appends an object to the plan's `states`.
    pub fn add_state(&mut self, state: &Value) {
        if matches!(state, Value::Object(_) | Value::Array(_)) {
            self.states.push(V::from_value(state));
        }
    }

    /// The plan's `states` so far.
    pub fn states(&self) -> Vec<Value> {
        self.states.iter().map(V::to_value).collect()
    }

    /// `pushDiagnostic(code, node, message)`.
    pub fn push_diagnostic(
        &mut self,
        code: &str,
        node: &Value,
        message: Option<&str>,
    ) -> Result<(), JsError> {
        self.validator
            .push_diag(code, &V::from_value(node), message.map(str::to_owned))
    }
}

/// A hook's verdict (`{handled, current}`): when `handled`, the call adds no step
/// of its own, and a non-null `current` becomes the chain's current temp.
#[derive(Debug, Clone, Default)]
pub struct HookResult {
    pub handled: bool,
    pub current: Value,
}

/// A validator hook (`registerValidatorHook(name, hook)`): called for every call
/// of an effect named `name` after its arguments are resolved.
pub type ValidatorHook = dyn Fn(&mut HookContext<'_, '_>) -> Result<Option<HookResult>, JsError>;

/// The registered validator hooks (`validatorHooks`). The reference host
/// registers none; [`validate`] runs with an empty set.
#[derive(Clone, Default)]
pub struct ValidatorHooks {
    hooks: IndexMap<String, Rc<ValidatorHook>>,
}

impl ValidatorHooks {
    pub fn new() -> Self {
        Self::default()
    }

    /// `registerValidatorHook(name, hook)`.
    pub fn register(&mut self, name: impl Into<String>, hook: Rc<ValidatorHook>) {
        self.hooks.insert(name.into(), hook);
    }

    fn get(&self, name: &str) -> Option<Rc<ValidatorHook>> {
        self.hooks.get(name).cloned()
    }
}

impl std::fmt::Debug for ValidatorHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.hooks.keys()).finish()
    }
}

// ------------------------------------------------------------ validate

/// `validate(ast)`: `{plans, diagnostics, render, vars, searchNamespaces}` (and
/// `trailingComments`), with no validator hooks registered.
pub fn validate(ast: &Value, registry: &Registry) -> Result<Value, JsError> {
    validate_with_hooks(ast, registry, &ValidatorHooks::default())
}

/// `validate(ast)` with the given validator hooks registered.
pub fn validate_with_hooks(
    ast: &Value,
    registry: &Registry,
    hooks: &ValidatorHooks,
) -> Result<Value, JsError> {
    let is_legacy_1x =
        crate::shaders_pragma::is_legacy_1x_edition(ast.get("shaders").get("value").as_str());
    let mut authored_ids = HashSet::new();
    collect_authored_ids(ast.get("plans"), &mut authored_ids);
    collect_authored_ids(ast.get("vars"), &mut authored_ids);
    let ast = V::from_value(ast);
    let seed_node = ast.get_opt("seed");
    let has_seed_directive = seed_node.truthy();
    let program_seed = match seed_node.get_opt("value") {
        V::Num(n) if n.is_finite() && n.fract() == 0.0 && (0.0..=4_294_967_295.0).contains(&n) => {
            n as u32
        }
        _ => 0,
    };
    let mut validator = Validator {
        registry,
        hooks,
        std_enums: registry.std_enums(),
        is_legacy_1x,
        program_seed,
        has_seed_directive,
        draws: has_seed_directive,
        compile_decisions: Vec::new(),
        parts: parts::Parts::default(),
        key_scope: Vec::new(),
        if_count: 0,
        seed_scopes: Vec::new(),
        seed_scope_own: Vec::new(),
        value_keys: Vec::new(),
        value_absolute: Vec::new(),
        diagnostics: Vec::new(),
        symbols: HashMap::new(),
        random_lets: HashSet::new(),
        program_search_order: V::Undefined,
        temp_index: 0.0,
        reported_automation_cycles: HashSet::new(),
        expanding_let_chains: HashSet::new(),
        reads_before_let: HashSet::new(),
        pending_lets: HashSet::new(),
        top_level_vars: Vec::new(),
        next_var: 0,
        element_id_records: HashMap::new(),
        let_id_uses: HashSet::new(),
        occurrence_counts: HashMap::new(),
        let_declarations: HashMap::new(),
        let_names: HashMap::new(),
        let_call_positions: HashSet::new(),
        reported_let_names: HashSet::new(),
        let_id_origins: 0,
        authored_ids,
        named_elements: HashSet::new(),
    };
    Ok(validator.validate(&ast)?.to_value())
}

// As in randomize.js, an effect chain has its own scope. Only vectors
// expose their argument expressions to the enclosing seed check.
fn contains_random(node: &V) -> bool {
    if let V::Arr(items) = node {
        return items.borrow().iter().any(contains_random);
    }
    let kind = node.get_opt("type");
    match kind.as_str() {
        Some("Random") => true,
        Some("Binary") => {
            contains_random(&node.get_opt("left")) || contains_random(&node.get_opt("right"))
        }
        Some("Unary") => contains_random(&node.get_opt("arg")),
        Some("ArrayLiteral") => contains_random(&node.get_opt("elements")),
        Some("Call")
            if matches!(
                node.get_opt("name").as_str(),
                Some("vec2" | "vec3" | "vec4")
            ) =>
        {
            contains_random(&node.get_opt("args"))
                || matches!(node.get_opt("kwargs"), V::Obj(kw) if kw.borrow().entries().iter().any(|(_, value)| contains_random(value)))
        }
        _ => automation_fields(&kind).is_some_and(|fields| {
            fields
                .iter()
                .any(|field| contains_random(&node.get_opt(field)))
        }),
    }
}

/// The per-statement state of `compileChainStatement` that `processChain`
/// closes over.
struct ChainCtx {
    chain: Vec<V>,
    states: Vec<V>,
    write_name: V,
}

/// The state of one `validate(ast)` call (the variables its inner functions close
/// over).
pub struct Validator<'r> {
    registry: &'r Registry,
    hooks: &'r ValidatorHooks,
    std_enums: Object,
    /// `true` when the program declares a 1.x `shaders` pragma.
    is_legacy_1x: bool,
    /// The program seed (`ast.seed?.value ?? 0`).
    program_seed: u32,
    /// `true` when the program has a `seed` directive.
    has_seed_directive: bool,
    /// `true` when the program performed any seeded draw (including seed inheritance).
    draws: bool,
    compile_decisions: Vec<V>,
    parts: parts::Parts,
    /// Active key-scope segments (e.g. `if_1/b0`).
    key_scope: Vec<String>,
    if_count: usize,
    /// Active `_seed:` scope seeds, innermost last.
    seed_scopes: Vec<u32>,
    /// Whether each pushed seed scope originates from `_seed:`.
    seed_scope_own: Vec<bool>,
    /// Enclosing parameter draw keys while compiling nested call/chain surface arguments.
    value_keys: Vec<String>,
    /// Whether each enclosing value key already carries an absolute seed/let scope.
    value_absolute: Vec<ValueAbsolute>,
    /// `diagnosticsList`.
    diagnostics: Vec<V>,
    /// `symbols` (a Map keyed by variable name).
    symbols: HashMap<String, V>,
    random_lets: HashSet<String>,
    /// `programSearchOrder`.
    program_search_order: V,
    /// `tempIndex`.
    temp_index: f64,
    /// `reportedAutomationCycles`.
    reported_automation_cycles: HashSet<String>,
    /// (GAP-838) Let-held chains currently being expanded, keyed by the
    /// let's `_letKey`. Re-entering one means the chain is self-referential
    /// (e.g. `let c = blendMode(blendTex: noise().c())`), which would
    /// otherwise re-expand the same let forever and blow the stack.
    expanding_let_chains: HashSet<String>,
    /// `readsBeforeLet`: identifier nodes that already have their S003 for a
    /// read before the let (the addresses of the nodes' objects).
    reads_before_let: HashSet<usize>,
    /// `pendingLets`: the names of the top-level lets that come after the
    /// current statement.
    pending_lets: HashSet<String>,
    /// `topLevelVars` and `nextVar` of the statement-order declaration.
    top_level_vars: Vec<V>,
    next_var: usize,
    /// Element `_id:` claims keyed by step `args` object pointer (settled into S010 duplicates).
    element_id_records: HashMap<usize, ElementIdRecord>,
    /// `_letIdOrigin` numbers already claimed by one element (second use emits S011).
    let_id_uses: HashSet<usize>,
    occurrence_counts: HashMap<String, usize>,
    let_declarations: HashMap<String, usize>,
    let_names: HashMap<String, HashSet<String>>,
    /// Source positions of calls written inside a `let`, at any depth.
    let_call_positions: HashSet<(i64, i64)>,
    reported_let_names: HashSet<((i64, i64), String)>,
    let_id_origins: usize,
    authored_ids: HashSet<String>,
    named_elements: HashSet<String>,
}

/// `options` of `resolveAutomationNumber`.
#[derive(Default)]
struct NumberOptions<'a> {
    allow_boolean: bool,
    allow_automation: bool,
    /// `options.allowMember !== false`.
    disallow_member: bool,
    clamp01: bool,
    integer: bool,
    min: Option<f64>,
    max: Option<f64>,
    /// `options.onInvalid`: the flag it clears.
    on_invalid: Option<&'a mut bool>,
}

impl NumberOptions<'_> {
    fn on_invalid(&mut self) {
        if let Some(flag) = self.on_invalid.as_deref_mut() {
            *flag = false;
        }
    }
}

impl<'r> Validator<'r> {
    // -------------------------------------------------------- diagnostics

    /// `pushDiag(code, node, message = diagnostics[code].message)`.
    fn push_diag(&mut self, code: &str, node: &V, message: Option<String>) -> Result<(), JsError> {
        // An identifier that already has its S003 for a read before the let
        // gets no other diagnostics.
        if !self.reads_before_let.is_empty() {
            let addr = match node {
                V::Obj(o) => Some(Rc::as_ptr(o) as usize),
                V::Arr(a) => Some(Rc::as_ptr(a) as usize),
                _ => None,
            };
            if let Some(addr) = addr {
                if self.reads_before_let.contains(&addr) {
                    return Ok(());
                }
            }
        }
        let info = diagnostics::lookup(code);
        let message = match message {
            Some(m) => m,
            None => match info {
                Some(i) => i.message.to_owned(),
                None => {
                    return Err(JsError::type_error(
                        "Cannot read properties of undefined (reading 'message')",
                    ));
                }
            },
        };
        // Enrich message with identifier/location context when available.
        let mut enriched = message.clone();
        let ident_name = Self::extract_identifier_name(node)?;
        if ident_name.truthy() {
            let ident = ident_name.to_js_string();
            if !message.contains(&ident) && !message.contains('\'') {
                enriched = format!("{message}: '{ident}'");
            }
        }
        let mut location = V::Null;
        let loc = node.get_opt("loc");
        if loc.truthy() {
            let line = loc.get("line")?;
            let mut column = loc.get("column")?;
            if column.is_nullish() {
                column = loc.get("col")?;
            }
            location = V::object_from(vec![("line", line), ("column", column)]);
        }
        let Some(info) = info else {
            return Err(JsError::type_error(
                "Cannot read properties of undefined (reading 'severity')",
            ));
        };
        let mut entries = vec![
            ("code", V::str(code)),
            ("message", V::str(&enriched)),
            ("severity", V::str(info.severity)),
            ("nodeId", node.get_opt("id")),
        ];
        if location.truthy() {
            entries.push(("location", location));
        }
        if ident_name.truthy() {
            entries.push(("identifier", ident_name));
        }
        self.diagnostics.push(V::object_from(entries));
        Ok(())
    }

    /// `extractIdentifierName(node)`.
    fn extract_identifier_name(node: &V) -> Result<V, JsError> {
        if !node.truthy() {
            return Ok(V::Null);
        }
        let ty = node.get("type")?;
        if ty.is_str("Ident") {
            return node.get("name");
        }
        if ty.is_str("Member") {
            let path = node.get("path")?;
            if path.is_array() {
                return Ok(V::str(&join(&path, ".")));
            }
        }
        if ty.is_str("Call") {
            return node.get("name");
        }
        if ty.is_str("Func") {
            let src = node.get("src")?;
            if src.truthy() {
                let head = slice_text(&src, "node.src", 30)?.to_js_string();
                let ellipsis = if src.get("length")?.to_number() > 30.0 {
                    "..."
                } else {
                    ""
                };
                return Ok(V::str(&format!("{{{head}{ellipsis}}}")));
            }
        }
        // Fallback: try to extract any name-like property.
        let name = node.get("name")?;
        if name.truthy() {
            return Ok(name);
        }
        let value = node.get("value")?;
        if value.truthy() {
            return Ok(V::str(&value.to_js_string()));
        }
        Ok(V::str(&format!(
            "[{}]",
            match ty.as_str() {
                Some(name) if !name.is_empty() => name.to_owned(),
                _ => "unknown".to_owned(),
            }
        )))
    }

    // -------------------------------------------------------- registries

    /// `ops[name]` for a qualified op name.
    fn op_spec(&self, name: &str) -> Option<&'r Value> {
        self.registry
            .ops
            .get(self.registry.canonical_op_name(name))
            .filter(|spec| spec.is_truthy())
    }

    /// `!!ops[name]` for any name (an ordinary object: `Object.prototype`'s
    /// members are found too).
    fn ops_has(&self, name: &V) -> bool {
        let key = name.to_js_string();
        if self.op_spec(&key).is_some() {
            return true;
        }
        V::new_object().get_opt(&key).truthy()
    }

    /// `isStarterOp(name)` for any value.
    fn is_starter_op(&self, name: &V) -> bool {
        name.as_str()
            .is_some_and(|n| self.registry.is_starter_op(n))
    }

    // -------------------------------------------------------- enums

    /// `resolveEnum(path)`.
    fn resolve_enum(&self, path: &V) -> Result<V, JsError> {
        match path.elements() {
            Some(parts) if !parts.is_empty() => self.resolve_enum_parts(&parts),
            _ => Ok(V::Undefined),
        }
    }

    fn resolve_enum_strs(&self, path: &[String]) -> Result<V, JsError> {
        if path.is_empty() {
            return Ok(V::Undefined);
        }
        let parts: Vec<V> = path.iter().map(|s| V::str(s)).collect();
        self.resolve_enum_parts(&parts)
    }

    fn resolve_enum_parts(&self, parts: &[V]) -> Result<V, JsError> {
        /// The walk's current value: in the validator's object graph, or in the
        /// registry's enum tree (converted only when returned).
        enum Cur<'a> {
            Heap(V),
            Reg(&'a Value),
        }
        let head = &parts[0];
        let mut cur = match head.as_str().and_then(|h| self.symbols.get(h)) {
            Some(sym) => {
                let mut c = sym.clone();
                if c.truthy() {
                    let t = c.get("type")?;
                    if t.is_str("Number") || t.is_str("Boolean") {
                        c = c.get("value")?;
                    }
                }
                Cur::Heap(c)
            }
            None => {
                let key = head.to_js_string();
                if let Some(v) = self.registry.enums.get(&key) {
                    Cur::Reg(v)
                } else if let Some(v) = self.std_enums.get(&key) {
                    Cur::Reg(v)
                } else {
                    return Ok(V::Undefined);
                }
            }
        };
        for part in &parts[1..] {
            let key = part.to_js_string();
            cur = match cur {
                Cur::Heap(c) => {
                    if c.truthy() && c.has_own(&key) {
                        Cur::Heap(c.get(&key)?)
                    } else {
                        return Ok(V::Undefined);
                    }
                }
                Cur::Reg(c) => {
                    if !c.is_truthy() {
                        return Ok(V::Undefined);
                    }
                    match c {
                        Value::Object(o) => match o.get(&key) {
                            Some(v) => Cur::Reg(v),
                            None => return Ok(V::Undefined),
                        },
                        other => {
                            let h = V::from_value(other);
                            if h.has_own(&key) {
                                Cur::Heap(h.get(&key)?)
                            } else {
                                return Ok(V::Undefined);
                            }
                        }
                    }
                }
            };
        }
        let cur = match cur {
            Cur::Heap(c) => c,
            Cur::Reg(c) => V::from_value(c),
        };
        if cur.truthy() {
            let t = cur.get("type")?;
            if t.is_str("Number") || t.is_str("Boolean") {
                return cur.get("value");
            }
        }
        Ok(cur)
    }

    /// `isOwnChoice(def, name)`: a bare name the parameter defines itself, as an
    /// inline choice or a member of its enum, means that value even where it
    /// shadows a state value such as `seed` or `a`.
    fn is_own_choice(&self, def: &Value, name: &V) -> Result<bool, JsError> {
        let choices = def.get("choices");
        if choices.is_truthy() && matches!(choices_get(choices, name), V::Num(_)) {
            return Ok(true);
        }
        let enum_path = if def.get("enumPath").is_truthy() {
            def.get("enumPath")
        } else {
            def.get("enum")
        };
        if !enum_path.is_truthy() {
            return Ok(false);
        }
        let prefix = normalize_member_path(enum_path);
        let path = apply_enum_prefix(&[name.to_js_string()], prefix.as_deref());
        Ok(matches!(self.resolve_enum_strs(&path)?, V::Num(_)))
    }

    /// `canResolveOpName(name)`: whether a bare op name resolves via the search
    /// order.
    fn can_resolve_op_name(&self, name: &V) -> Result<bool, JsError> {
        for ns in self.program_search_order_items()? {
            if self
                .op_spec(&format!("{}.{}", ns.to_js_string(), name.to_js_string()))
                .is_some()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// `for (const ns of programSearchOrder)`.
    fn program_search_order_items(&self) -> Result<Vec<V>, JsError> {
        iterate(&self.program_search_order, Some("programSearchOrder"))
    }

    // -------------------------------------------------------- calls and chains

    /// `resolveCall(call)`: a call of a variable holding a call or an identifier.
    fn resolve_call(&self, call: &V) -> Result<V, JsError> {
        let name = call.get("name")?;
        if let Some(val) = name.as_str().and_then(|n| self.symbols.get(n)) {
            let val = val.clone();
            let vty = val.get("type")?;
            if vty.is_str("Ident") {
                let out = call.spread();
                out.set("name", val.get("name")?)?;
                if call.get_opt("heldByLet").truthy() {
                    out.define_hidden("heldByLet", V::Bool(true));
                }
                return Ok(out);
            }
            if vty.is_str("Call") {
                let val_args = val.get("args")?;
                let merged_args = if val_args.truthy() {
                    val_args.slice("val.args", None)?
                } else {
                    V::array_from(Vec::new())
                };
                // Positional arguments are appended to the stored arguments.
                let call_args = call.get("args")?;
                let call_args = if call_args.truthy() {
                    call_args
                } else {
                    V::array_from(Vec::new())
                };
                let mut i = 0usize;
                while less_than(&V::num(i as f64), call_args.get("length")?.to_number()) {
                    // `mergedArgs.push(callArgs[i])` (a string's `slice()` has no `push`)
                    let V::Arr(merged) = &merged_args else {
                        return Err(JsError::type_error("mergedArgs.push is not a function"));
                    };
                    let arg = call_args.get(&i.to_string())?;
                    merged.borrow_mut().push(arg);
                    i += 1;
                }
                let val_kwargs = val.get("kwargs")?;
                let mut merged_kw = if val_kwargs.truthy() {
                    Some(val_kwargs.spread())
                } else {
                    None
                };
                let call_kwargs = call.get("kwargs")?;
                if call_kwargs.truthy() {
                    let kw = merged_kw.get_or_insert_with(V::new_object);
                    for (k, v) in object_entries(&call_kwargs)? {
                        kw.set(&k, v)?;
                    }
                }
                let merged = V::object_from(vec![
                    ("type", V::str("Call")),
                    ("name", val.get("name")?),
                    ("args", merged_args),
                ]);
                for mark in [
                    "_letOccurrence",
                    "_letKey",
                    "_letScope",
                    "_letBody",
                    "_letName",
                    "_letCounted",
                    "_letDeclId",
                ] {
                    let value = val.get_opt(mark);
                    if !value.is_undefined() {
                        merged.set(mark, value)?;
                    }
                }
                merged.define_hidden("letCallName", call.get("name")?);
                merged.define_hidden("heldByLet", V::Bool(true));
                if merged_kw.is_some()
                    && merged.get("args")?.get("length")?.to_number() > 0.0
                    && !is_written_mixed(&val)?
                    && !is_written_mixed(call)?
                {
                    let has_bound_keyword = val_kwargs.truthy()
                        && object_keys(&val_kwargs)?
                            .iter()
                            .any(|key| key != "_skip" && key != "_id" && key != "_seed");
                    let limit = if has_bound_keyword {
                        let stored = val.get_opt("positionalsByIndex").get_opt("colorSplatLimit");
                        if stored.is_nullish() {
                            val_args.get("length")?
                        } else {
                            stored
                        }
                    } else {
                        merged.get("args")?.get("length")?
                    };
                    merged.set(
                        "positionalsByIndex",
                        V::object_from(vec![("colorSplatLimit", limit)]),
                    )?;
                }
                let loc = call.get("loc")?;
                let loc = if loc.is_nullish() {
                    val.get("loc")?
                } else {
                    loc
                };
                if loc.truthy() {
                    merged.set("loc", loc)?;
                }
                if let Some(kw) = merged_kw {
                    merged.set("kwargs", kw)?;
                }
                let call_ns = call.get("namespace")?;
                if call_ns.truthy() {
                    merged.set("namespace", call_ns.spread())?;
                } else {
                    let val_ns = val.get("namespace")?;
                    if val_ns.truthy() {
                        merged.set("namespace", val_ns.spread())?;
                    }
                }
                return Ok(merged);
            }
        }
        Ok(call.clone())
    }

    /// `getStarterInfo(node)`: `{call, index}` of the first starter call, or null.
    fn get_starter_info(&self, node: &V) -> Result<V, JsError> {
        if !node.truthy() || node.type_of() != "object" {
            return Ok(V::Null);
        }
        let ty = node.get("type")?;
        if ty.is_str("Call") {
            let name = starter_query_name(node)?;
            return Ok(if self.is_starter_op(&name) {
                V::object_from(vec![("call", node.clone()), ("index", V::num(0.0))])
            } else {
                V::Null
            });
        }
        if ty.is_str("Chain") {
            let chain = node.get("chain")?;
            if let Some(elems) = chain.elements() {
                for (i, entry) in elems.iter().enumerate() {
                    if entry.truthy() && entry.get("type")?.is_str("Call") {
                        let name = starter_query_name(entry)?;
                        if self.is_starter_op(&name) {
                            return Ok(V::object_from(vec![
                                ("call", entry.clone()),
                                ("index", V::num(i as f64)),
                            ]));
                        }
                    }
                }
            }
        }
        Ok(V::Null)
    }

    /// `isStarterChain(node)`.
    fn is_starter_chain(&self, node: &V) -> Result<bool, JsError> {
        if !node.truthy() || !node.get("type")?.is_str("Chain") {
            return Ok(false);
        }
        let starter = self.get_starter_info(node)?;
        Ok(starter.truthy() && matches!(starter.get("index")?, V::Num(n) if n == 0.0))
    }

    /// `substitute(node, resolving)`: variables replaced by (clones of) their
    /// values, recursively through automation descriptors, chains and calls.
    fn substitute(&mut self, node: &V, resolving: &[String]) -> Result<V, JsError> {
        if !node.truthy() {
            return Ok(node.clone());
        }
        let ty = node.get("type")?;
        if ty.is_str("Ident") {
            let name = node.get("name")?;
            if let Some(n) = name.as_str()
                && let Some(cycle_start) = resolving.iter().position(|r| r == n)
            {
                let mut cycle: Vec<String> = resolving[cycle_start..].to_vec();
                cycle.push(n.to_owned());
                let cycle_key = cycle.join(" -> ");
                if self.reported_automation_cycles.insert(cycle_key.clone()) {
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!("Automation cycle detected: {cycle_key}")),
                    )?;
                }
                return Ok(V::object_from(vec![
                    ("type", V::str("Number")),
                    ("value", V::num(0.0)),
                    ("_automationInvalid", V::Bool(true)),
                ]));
            }
            if let Some(n) = name.as_str()
                && let Some(value) = self.symbols.get(n).cloned()
            {
                let mut nested = resolving.to_vec();
                nested.push(n.to_owned());
                let result = self.substitute(&clone(&value), &nested)?;
                if result.truthy() && result.type_of() == "object" {
                    result.set("_varRef", name)?;
                }
                return Ok(result);
            }
        }
        if ty.is_str("Random") {
            let mapped = self.substitute_call(node, "node", resolving)?;
            let origin = node.get_opt("_origin");
            mapped.define_hidden(
                "_origin",
                if origin.truthy() {
                    origin
                } else {
                    node.clone()
                },
            );
            return Ok(mapped);
        }
        let fields = match ty.as_str() {
            Some("Binary") => Some(&["left", "right"][..]),
            Some("Unary") => Some(&["arg"][..]),
            _ => automation_fields(&ty),
        };
        if let Some(fields) = fields {
            let mapped = node.spread();
            for field in fields {
                let value = node.get(field)?;
                if !value.is_undefined() {
                    let substituted = self.substitute(&value, resolving)?;
                    mapped.set(field, substituted)?;
                }
            }
            return Ok(mapped);
        }
        if ty.is_str("Chain") {
            let mut mapped = Vec::new();
            for c in array_for(&node.get("chain")?, "node.chain", "map")? {
                mapped.push(self.substitute(&c, resolving)?);
            }
            return Ok(V::object_from(vec![
                ("type", V::str("Chain")),
                ("chain", V::array_from(mapped)),
            ]));
        }
        if ty.is_str("Call") {
            let mapped_call = self.substitute_call(node, "node", resolving)?;
            return self.resolve_call(&mapped_call);
        }
        Ok(node.clone())
    }

    /// The `mappedCall` of `substitute` for one call: `{type:'Call', name, args,
    /// kwargs?}` with its arguments substituted.
    fn substitute_call(&mut self, c: &V, expr: &str, resolving: &[String]) -> Result<V, JsError> {
        let mut mapped_args = Vec::new();
        for a in array_for(&c.get("args")?, &format!("{expr}.args"), "map")? {
            mapped_args.push(self.substitute(&a, resolving)?);
        }
        let mapped_call = if c.get_opt("type").is_str("Random") {
            let mapped = c.spread();
            mapped.set("args", V::array_from(mapped_args))?;
            mapped
        } else {
            V::object_from(vec![
                ("type", V::str("Call")),
                ("name", c.get("name")?),
                ("args", V::array_from(mapped_args)),
            ])
        };
        for key in [
            "loc",
            "positionalsByIndex",
            "namespace",
            "_letOccurrence",
            "_letKey",
            "_letScope",
            "_letBody",
            "_letName",
            "_letCounted",
            "_letDeclId",
        ] {
            let value = c.get(key)?;
            if !value.is_undefined() && (key.starts_with("_let") || value.truthy()) {
                mapped_call.set(key, value)?;
            }
        }
        let kwargs = c.get("kwargs")?;
        if kwargs.truthy() {
            let kw = V::new_object();
            for (k, v) in object_entries(&kwargs)? {
                let substituted = self.substitute(&v, resolving)?;
                kw.set(&k, substituted)?;
            }
            mapped_call.set("kwargs", kw)?;
        }
        Ok(mapped_call)
    }

    // -------------------------------------------------------- variables

    /// `declareVar(v)`: binds one variable in `symbols`.
    fn declare_var(&mut self, v: &V) -> Result<(), JsError> {
        self.record_let_calls(&v.get("expr")?);
        // `substitute(clone(v.expr), [v.name])`: `v.expr` is read first.
        let v_expr = clone(&v.get("expr")?);
        let v_name = v.get("name")?;
        let resolving = vec![v_name.to_js_string()];
        let mut expr = self.substitute(&v_expr, &resolving)?;
        let name = v_name.to_js_string();
        let mut random_let =
            v_expr.get_opt("type").is_str("Ident") && self.reads_random_let(&v_expr);
        if Self::is_effect_let(&expr) {
            if randomize::calls_have_random(&expr) {
                self.push_diag(
                    "S013",
                    v,
                    Some(format!(
                        "Random calls in an effect held by a let are not supported yet: '{name}'"
                    )),
                )?;
            }
            self.count_let_elements(&name, &expr, None)?;
        } else if contains_random(&expr) {
            let key = self.let_key_of(&name, "value");
            expr = self.resolve_random_at(&expr, &key, self.scope_seed(), false, false)?;
            if expr.is_undefined() {
                return Ok(());
            }
            random_let = true;
        }
        self.mark_let_ids(&expr)?;
        // (GAP-838) Identity, not the name: a saved producer referenced from
        // inside its own body is re-entered through the inlined chain argument.
        {
            let ty = expr.get_opt("type");
            if ty.is_str("Call") || ty.is_str("Chain") {
                let id = format!(
                    "let#{}",
                    LET_DECL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                );
                let stamped = expr.spread();
                stamped.define_hidden("_letDeclId", V::str(&id));
                expr = stamped;
            }
        }
        // A chain saved into a `let` is a declaration, not a standalone
        // expression: it has no terminal write() of its own (it is consumed by
        // a later chain), so S006 does not apply here. Only statements report it.
        if expr.is_nullish() || {
            let ty = expr.get("type")?;
            let name = if ty.is_str("Ident") {
                expr.get("name")?
            } else {
                V::Undefined
            };
            ty.is_str("Ident") && (name.is_str("null") || name.is_str("undefined"))
        } {
            self.push_diag("S004", &v, None)?;
            return Ok(());
        }
        let ty = expr.get("type")?;
        if ty.is_str("Ident") {
            let name = expr.get("name")?;
            let known = name.as_str().is_some_and(|n| self.symbols.contains_key(n))
                || has_str(STATE_VALUES, &name)
                || self.ops_has(&name)
                || self.can_resolve_op_name(&name)?;
            if !known {
                self.push_diag("S003", &expr, None)?;
                return Ok(());
            }
        }
        let key = name;
        if random_let {
            self.random_lets.insert(key.clone());
        } else {
            self.random_lets.remove(&key);
        }
        if ty.is_str("Chain")
            && expr
                .get("chain")?
                .get("length")?
                .strict_equals(&V::num(1.0))
        {
            let head = expr.get("chain")?.get("0")?;
            self.symbols.insert(key, head);
        } else if ty.is_str("Member") {
            let resolved = self.resolve_enum(&expr.get("path")?)?;
            if let V::Num(n) = resolved {
                self.symbols.insert(
                    key,
                    V::object_from(vec![("type", V::str("Number")), ("value", V::num(n))]),
                );
            } else if !resolved.is_undefined() {
                self.symbols.insert(key, resolved);
            } else {
                self.symbols.insert(key, expr);
            }
        } else {
            self.symbols.insert(key, expr);
        }
        Ok(())
    }

    /// `declareVarsBefore(planIndex)`: declares the top-level lets written
    /// before the statement at `planIndex`, in statement order. `pendingLets`
    /// then holds the names of the lets that come after the current
    /// statement.
    fn declare_vars_before(&mut self, plan_index: f64) -> Result<(), JsError> {
        while self.next_var < self.top_level_vars.len() {
            let v = self.top_level_vars[self.next_var].clone();
            let index = match v.get_opt("planIndex") {
                V::Num(n) => n,
                _ => 0.0,
            };
            if index <= plan_index {
                self.next_var += 1;
                self.declare_var(&v)?;
            } else {
                break;
            }
        }
        self.pending_lets = self.top_level_vars[self.next_var..]
            .iter()
            .filter_map(|v| v.get_opt("name").as_str().map(str::to_owned))
            .collect();
        Ok(())
    }

    fn element_seed(&mut self, node: &V, original: &V, at: &V) -> Result<Option<u32>, JsError> {
        if node.is_undefined() {
            return Ok(None);
        }
        if contains_random(node) {
            self.push_diag(
                "S013",
                original,
                Some("A random call cannot set _seed: it must be a literal".into()),
            )?;
        } else if node.get_opt("type").is_str("Number")
            && let V::Num(n) = node.get_opt("value")
            && n.fract() == 0.0
            && (0.0..=4_294_967_295.0).contains(&n)
        {
            return Ok(Some(n as u32));
        } else {
            self.push_diag(
                "S012",
                at,
                Some("_seed must be a whole number from 0 to 4294967295".into()),
            )?;
        }
        Ok(None)
    }

    fn scope_seed(&self) -> u32 {
        self.seed_scopes
            .last()
            .copied()
            .unwrap_or(self.program_seed)
    }

    fn in_own_seed(&self) -> bool {
        self.seed_scope_own.last().copied().unwrap_or(false)
    }

    fn next_occurrence(&mut self, name: String) -> String {
        let count = self.occurrence_counts.entry(name.clone()).or_default();
        *count += 1;
        format!("{name}_{count}")
    }

    /// Validate both outcomes. A dropped body keeps its diagnostics and
    /// occurrence numbers, but contributes no steps, IDs or nested decisions.
    fn compile_maybe(
        &mut self,
        node: &V,
        compile: impl FnOnce(&mut Self, &V) -> Result<V, JsError>,
    ) -> Result<Option<V>, JsError> {
        let key = self.next_occurrence("maybe".to_owned());
        let path = Self::join_key(&self.key_scope.join("/"), &key);
        let mut p = self.substitute(&clone(&node.get("probability")?), &[])?;
        if contains_random(&p) {
            p = self.resolve_random_at(&p, &format!("{key}/p"), self.scope_seed(), false, false)?;
        }
        let taken = if p.get_opt("type").is_str("Number")
            && let V::Num(probability) = p.get_opt("value")
            && (0.0..=1.0).contains(&probability)
        {
            self.draws = true;
            let draw = crate::draws::draw_u32(self.scope_seed(), &format!("{path}/decide"));
            crate::draws::chance_from(draw, probability)
        } else {
            if p.truthy() {
                self.push_diag(
                    "S012",
                    node,
                    Some("maybe(p): the probability must be a number between 0 and 1".to_owned()),
                )?;
            }
            false
        };
        self.compile_decisions.push(V::array_from(vec![
            V::str("maybe"),
            V::str(&path),
            V::Bool(taken),
        ]));
        let temp = self.temp_index;
        let decisions = self.compile_decisions.len();
        // Records use args addresses. Keep discarded args out of the live map
        // even if the allocator reuses their addresses after this body.
        let live_ids = (!taken).then(|| std::mem::take(&mut self.element_id_records));
        self.key_scope.push(key);
        let body = compile(self, &node.get("body")?);
        self.key_scope.pop();
        if let Some(ids) = live_ids {
            self.element_id_records = ids;
            self.temp_index = temp;
            self.compile_decisions.truncate(decisions);
        }
        Ok(taken.then_some(body?))
    }

    fn let_key_of(&mut self, name: &str, kind: &str) -> String {
        let scope_key = format!("{}|{name}|{kind}", self.key_scope.join("/"));
        let count = self.let_declarations.entry(scope_key).or_default();
        *count += 1;
        if *count == 1 {
            format!("let:{name}")
        } else {
            format!("let:{name}#{}", *count)
        }
    }

    fn join_key(scope: &str, key: &str) -> String {
        if scope.is_empty() {
            key.to_owned()
        } else if key.is_empty() {
            scope.to_owned()
        } else {
            format!("{scope}/{key}")
        }
    }

    fn mark_let_ids(&mut self, node: &V) -> Result<(), JsError> {
        match node {
            V::Arr(arr) => {
                let items = arr.borrow().clone();
                for item in items {
                    self.mark_let_ids(&item)?;
                }
            }
            V::Obj(obj) => {
                for holder in [node.clone(), node.get_opt("kwargs")] {
                    let id_node = holder.get_opt("_id");
                    if matches!(id_node, V::Obj(_))
                        && id_node.get_opt("_letIdOrigin").is_undefined()
                    {
                        self.let_id_origins += 1;
                        id_node.set("_letIdOrigin", V::num(self.let_id_origins as f64))?;
                    }
                }
                let values: Vec<V> = obj.borrow().entries().into_iter().map(|(_, v)| v).collect();
                for value in values {
                    self.mark_let_ids(&value)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn record_let_calls(&mut self, node: &V) {
        match node {
            V::Arr(items) => {
                let items = items.borrow().clone();
                for item in items {
                    self.record_let_calls(&item);
                }
            }
            V::Obj(obj) => {
                if node.get_opt("type").is_str("Call")
                    && let Some(pos) = source_pos(&node.get_opt("loc"))
                {
                    self.let_call_positions.insert(pos);
                }
                let values: Vec<V> = obj.borrow().entries().into_iter().map(|(_, v)| v).collect();
                for value in values {
                    self.record_let_calls(&value);
                }
            }
            _ => {}
        }
    }

    fn is_let_call_pos(&self, loc: &V) -> bool {
        source_pos(loc).is_some_and(|pos| self.let_call_positions.contains(&pos))
    }

    fn written_in_let(&self, value: &V) -> bool {
        if !value.truthy() {
            return false;
        }
        let head = if value.get_opt("type").is_str("Chain") {
            value.get_opt("chain").get_opt("0")
        } else {
            value.clone()
        };
        head.truthy()
            && (head.get_opt("heldByLet").truthy()
                || head.get_opt("_letCounted").truthy()
                || !head.get_opt("_letKey").is_undefined()
                || self.is_let_call_pos(&head.get_opt("loc")))
    }

    fn op_name_of(&self, call: &V) -> Result<Option<String>, JsError> {
        let call_name = call.get_opt("name");
        if !call_name.truthy() {
            return Ok(None);
        }
        let call_ns = call.get_opt("namespace");
        let effective_namespace = if call_ns.truthy() {
            call_ns.clone()
        } else {
            V::object_from(vec![("searchOrder", self.program_search_order.clone())])
        };
        let mut candidate_names: Vec<String> = Vec::new();
        if call_ns.truthy() {
            let resolved = call_ns.get_opt("resolved");
            if resolved.truthy() {
                candidate_names.push(format!(
                    "{}.{}",
                    resolved.to_js_string(),
                    call_name.to_js_string()
                ));
            }
        }
        if let Some(search_order) = effective_namespace.get_opt("searchOrder").elements() {
            for ns in search_order {
                candidate_names.push(format!(
                    "{}.{}",
                    ns.to_js_string(),
                    call_name.to_js_string()
                ));
            }
        }
        for candidate in candidate_names {
            if !candidate.is_empty() && self.op_spec(&candidate).is_some() {
                return Ok(Some(self.registry.canonical_op_name(&candidate).to_owned()));
            }
        }
        Ok(None)
    }

    fn occurrence_of(&self, call: &V) -> Result<String, JsError> {
        if let Some(op) = self.op_name_of(call)? {
            let first = crate::migration::draw_key_effect_name(&op);
            if first != op {
                return Ok(first
                    .rsplit_once('.')
                    .map_or(first.as_str(), |(_, tail)| tail)
                    .to_owned());
            }
        }
        Ok(call.get_opt("name").to_js_string())
    }

    fn effect_values_of(&mut self, call: &V) -> Result<Vec<V>, JsError> {
        let Some(op_name) = self.op_name_of(call)? else {
            return Ok(Vec::new());
        };
        let Some(spec) = self.op_spec(&op_name) else {
            return Ok(Vec::new());
        };
        let spec_args: &[Value] = match spec.get("args") {
            Value::Array(a) => a,
            _ => &[],
        };
        let raw_kw = call.get_opt("kwargs");
        let kw = if raw_kw.truthy() {
            let copy = raw_kw.spread();
            let _ =
                aliases::resolve_param_aliases(self.registry, &op_name, &copy, self.is_legacy_1x)?;
            copy
        } else {
            V::Undefined
        };
        let call_args = call.get_opt("args");
        let args_len = if call_args.is_array() {
            call_args.get("length")?.to_number()
        } else {
            0.0
        };
        let mut pos_cursor = 0usize;
        let by_index = !kw.truthy() || call.get_opt("positionalsByIndex").truthy();
        let splat_limit = call
            .get_opt("positionalsByIndex")
            .get_opt("colorSplatLimit");
        let splat_limit = if splat_limit.is_nullish() {
            f64::INFINITY
        } else {
            splat_limit.to_number()
        };
        let mut splat_values: HashMap<String, V> = HashMap::new();
        let mut out = Vec::new();
        for (i, def) in spec_args.iter().enumerate() {
            let def_name = def.get("name");
            let arg_key = crate::js::value_to_property_key(def_name);
            if by_index {
                pos_cursor = i;
            }
            let kw_value = if kw.truthy() {
                kw.get(&arg_key)?
            } else {
                V::Undefined
            };
            let from_keyword = kw.truthy() && !kw_value.is_undefined();
            if (pos_cursor as f64) < splat_limit
                && def.get("type").as_str() != Some("color")
                && def_name.as_str() == Some("r")
                && spec_args
                    .get(i + 1)
                    .is_some_and(|d| d.get("name").as_str() == Some("g"))
                && spec_args
                    .get(i + 2)
                    .is_some_and(|d| d.get("name").as_str() == Some("b"))
                && (pos_cursor as f64) < args_len
            {
                let positional = self.substitute(&call_args.get(&pos_cursor.to_string())?, &[])?;
                if positional.get_opt("type").is_str("Color") {
                    pos_cursor += 1;
                    let rgb = iterate(&positional.get("value")?, None)?;
                    for (j, name) in ["r", "g", "b"].iter().enumerate() {
                        splat_values
                            .insert((*name).to_owned(), rgb.get(j).cloned().unwrap_or_default());
                    }
                }
            }
            if !from_keyword
                && let Some(value) = splat_values.get(&arg_key)
                && !value.is_undefined()
            {
                continue;
            }
            let node = if from_keyword {
                kw_value
            } else if (pos_cursor as f64) < args_len {
                let n = call_args.get(&pos_cursor.to_string())?;
                pos_cursor += 1;
                n
            } else {
                V::Undefined
            };
            if def.get("type").as_str() == Some("surface") && is_effect_value(&node)? {
                out.push(node);
            }
        }
        Ok(out)
    }

    fn mark_let_value(&mut self, node: &V) -> Result<(), JsError> {
        let calls = if node.get_opt("type").is_str("Chain") {
            node.get_opt("chain").elements().unwrap_or_default()
        } else {
            vec![node.clone()]
        };
        for c in calls {
            if !c.get_opt("type").is_str("Call") || !c.get_opt("name").truthy() {
                continue;
            }
            if !c.get_opt("_letCounted").truthy() && c.get_opt("_letKey").is_undefined() {
                c.set("_letCounted", V::Bool(true))?;
                let occ_name = self.occurrence_of(&c)?;
                self.next_occurrence(occ_name);
            }
            for value in self.effect_values_of(&c)? {
                self.mark_let_value(&value)?;
            }
        }
        Ok(())
    }

    fn element_id(&mut self, id_node: &V, element: &V, args: &V) -> Result<(), JsError> {
        if id_node.is_undefined() {
            return Ok(());
        }
        let at = if id_node.get_opt("loc").truthy() {
            id_node
        } else {
            element
        };
        let valid_id = if id_node.get_opt("type").is_str("String")
            && id_node.get_opt("_varRef").is_undefined()
        {
            id_node
                .get_opt("value")
                .as_str()
                .filter(|s| is_element_id(s))
                .map(str::to_owned)
        } else {
            None
        };
        let Some(id) = valid_id else {
            self.push_diag(
                "S001",
                at,
                Some(
                    "_id: takes a string literal of letters, digits and '_' that starts with a letter"
                        .to_owned(),
                ),
            )?;
            return Ok(());
        };
        args.set("_id", V::str(&id))?;
        if let V::Num(origin) = id_node.get_opt("_letIdOrigin") {
            let origin_key = origin as usize;
            if !self.let_id_uses.insert(origin_key) {
                self.push_diag(
                    "S011",
                    at,
                    Some(format!(
                        "_id: \"{id}\" is in a 'let' value used more than once, so its uses would share one id"
                    )),
                )?;
                return Ok(());
            }
        }
        if let V::Obj(o) = args {
            self.element_id_records.insert(
                Rc::as_ptr(o) as usize,
                ElementIdRecord {
                    id,
                    at: at.clone(),
                    scope: self.parts.id_scope(),
                },
            );
        }
        Ok(())
    }

    fn reject_value_id(&mut self, node: &V) -> Result<(), JsError> {
        if !node.truthy() {
            return Ok(());
        }
        let id_node = node.get_opt("_id");
        if !id_node.is_undefined() {
            let at = if id_node.get_opt("loc").truthy() {
                &id_node
            } else {
                node
            };
            self.push_diag(
                "S001",
                at,
                Some(
                    "_id: names a chain element, and a 'read()' or 'read3d()' passed as a value is not one"
                        .to_owned(),
                ),
            )?;
        }
        Ok(())
    }

    fn settle_element_ids(&mut self, plans: &[V]) -> Result<(), JsError> {
        fn collect_steps(node: &V, records: &HashMap<usize, ElementIdRecord>, out: &mut Vec<V>) {
            match node {
                V::Arr(items) => {
                    let items = items.borrow().clone();
                    for item in items {
                        collect_steps(&item, records, out);
                    }
                }
                V::Obj(obj) => {
                    let chain = obj.borrow().get("chain").cloned();
                    if let Some(V::Arr(steps)) = chain {
                        for step in steps.borrow().iter() {
                            if let V::Obj(args) = step.get_opt("args")
                                && records.contains_key(&(Rc::as_ptr(&args) as usize))
                            {
                                out.push(step.clone());
                            }
                        }
                    }
                    let children: Vec<V> = ["then", "elif", "else", "body"]
                        .iter()
                        .filter_map(|key| obj.borrow().get(key).cloned())
                        .collect();
                    for child in children {
                        collect_steps(&child, records, out);
                    }
                }
                _ => {}
            }
        }

        let mut steps = Vec::new();
        for plan in plans {
            collect_steps(plan, &self.element_id_records, &mut steps);
        }
        let mut by_id: IndexMap<(String, String), Vec<(V, V)>> = IndexMap::new();
        for step in steps {
            let V::Obj(args) = step.get_opt("args") else {
                continue;
            };
            let Some(record) = self.element_id_records.get(&(Rc::as_ptr(&args) as usize)) else {
                continue;
            };
            if !record.scope.is_empty() {
                step.set("idScope", V::str(&record.scope))?;
            }
            by_id
                .entry((record.scope.clone(), record.id.clone()))
                .or_default()
                .push((step, record.at.clone()));
        }
        for ((_, id), mut group) in by_id {
            group.sort_by(|(a, _), (b, _)| {
                let ta = match a.get_opt("temp") {
                    V::Num(n) => n,
                    _ => 0.0,
                };
                let tb = match b.get_opt("temp") {
                    V::Num(n) => n,
                    _ => 0.0,
                };
                ta.total_cmp(&tb)
            });
            for (step, at) in group.into_iter().skip(1) {
                step.set("idDuplicate", V::Bool(true))?;
                self.push_diag(
                    "S010",
                    &at,
                    Some(format!(
                        "Duplicate _id: \"{id}\": another element, compiled before this one, keeps it"
                    )),
                )?;
            }
        }
        Ok(())
    }

    fn is_effect_let(expr: &V) -> bool {
        let ty = expr.get_opt("type");
        ty.is_str("Chain")
            || (ty.is_str("Call")
                && !matches!(
                    expr.get_opt("name").as_str(),
                    Some("vec2" | "vec3" | "vec4")
                ))
    }

    // Repeated uses share the source position of the same let declaration.
    fn first_let_name_report(&mut self, at: &V, name: &str) -> bool {
        source_pos(&at.get_opt("loc"))
            .is_none_or(|pos| self.reported_let_names.insert((pos, name.to_owned())))
    }

    fn count_let_elements(
        &mut self,
        var_name: &str,
        expr: &V,
        override_key: Option<String>,
    ) -> Result<(), JsError> {
        let ty = expr.get_opt("type");
        let override_value = override_key.is_some();
        let mut counts = HashMap::<String, usize>::new();
        let let_key = override_key.unwrap_or_else(|| self.let_key_of(var_name, "effect"));
        let let_scope = self.key_scope.join("/");
        let calls = if ty.is_str("Chain") {
            expr.get_opt("chain").elements().unwrap_or_default()
        } else {
            vec![expr.clone()]
        };
        let mut own = Vec::new();
        for call in calls {
            if !call.get_opt("type").is_str("Call") || !call.get_opt("name").truthy() {
                continue;
            }
            if call.get_opt("_letKey").is_undefined() {
                let occurrence = if override_value {
                    let op = call.get("name")?.to_js_string();
                    let n = counts.entry(op.clone()).or_default();
                    *n += 1;
                    format!("{op}_{n}")
                } else {
                    let occ_name = self.occurrence_of(&call)?;
                    self.next_occurrence(occ_name)
                };
                call.set("_letOccurrence", V::str(&occurrence))?;
                call.set("_letKey", V::str(&let_key))?;
                call.set("_letScope", V::str(&let_scope))?;
                own.push(call.clone());
            } else if call.get_opt("letCallName").truthy() {
                call.set("_letKey", V::str(&let_key))?;
                call.set("_letScope", V::str(&let_scope))?;
                if let V::Obj(o) = &call {
                    o.borrow_mut().remove("_letName");
                }
                own.push(call.clone());
            }
            for value in self.effect_values_of(&call)? {
                self.mark_let_value(&value)?;
            }
        }
        let mut names: HashSet<String> = HashSet::new();
        for call in &own {
            call.set("_letBody", V::str(self.parts.scope()))?;
            let id = call.get_opt("kwargs").get_opt("_id");
            if id.get_opt("type").is_str("String")
                && id.get_opt("_varRef").is_undefined()
                && let Some(val) = id.get_opt("value").as_str().filter(|s| is_element_id(s))
                && names.insert(val.to_owned())
            {
                call.set("_letName", V::str(val))?;
            }
        }
        for call in &own {
            if !call.get_opt("_letName").is_undefined() {
                continue;
            }
            let occ = call.get_opt("_letOccurrence").to_js_string();
            let mut name = occ.clone();
            while names.contains(&name) {
                name.push('\'');
            }
            if name != occ && self.first_let_name_report(call, &name) {
                self.push_diag(
                    "S014",
                    call,
                    Some(format!(
                        "'{occ}' is another element's _id: in this let, so this element draws as '{name}'"
                    )),
                )?;
            }
            call.set("_letName", V::str(&name))?;
            names.insert(name);
        }
        self.let_names
            .insert(Self::join_key(&let_scope, &let_key), names);
        Ok(())
    }

    fn let_key_name(&mut self, call: &V, id_node: &V, at: &V) -> Result<String, JsError> {
        let own = {
            let n = call.get_opt("_letName");
            if !n.is_undefined() {
                n.to_js_string()
            } else {
                call.get_opt("_letOccurrence").to_js_string()
            }
        };
        if !id_node.get_opt("type").is_str("String")
            || !id_node.get_opt("_varRef").is_undefined()
            || !id_node.get_opt("_letIdOrigin").is_undefined()
        {
            return Ok(own);
        }
        let raw_id_val = id_node.get_opt("value");
        let Some(id_val) = raw_id_val.as_str().filter(|s| is_element_id(s)) else {
            return Ok(own);
        };
        if !self.named_elements.insert(id_val.to_owned()) {
            return Ok(own);
        }
        let full_key = Self::join_key(
            call.get_opt("_letScope").as_str().unwrap_or(""),
            call.get_opt("_letKey").as_str().unwrap_or(""),
        );
        let mut name = id_val.to_owned();
        if let Some(names) = self.let_names.get(&full_key) {
            while names.contains(&name) {
                name.push('\'');
            }
        }
        if name != id_val && self.first_let_name_report(at, &name) {
            self.push_diag(
                "S014",
                at,
                Some(format!(
                    "'{id_val}' is the let's own name for an element, so this element draws as '{name}'"
                )),
            )?;
        }
        Ok(name)
    }

    fn element_names(
        &mut self,
        call: &V,
        original: &V,
        held_by_let: bool,
    ) -> Result<Option<(String, String)>, JsError> {
        if held_by_let {
            return Ok(None);
        }
        let occ_name = self.occurrence_of(call)?;
        let occurrence = self.next_occurrence(occ_name);
        let id = call.get_opt("kwargs").get_opt("_id");
        let name = self.key_name_for(&occurrence, &id, original)?;
        Ok(Some((occurrence, name)))
    }

    fn key_name_for(&mut self, occurrence: &str, id: &V, original: &V) -> Result<String, JsError> {
        if id.get_opt("type").is_str("String")
            && id.get_opt("_varRef").is_undefined()
            && let Some(name) = id.get_opt("value").as_str().filter(|id| is_element_id(id))
            && self.named_elements.insert(name.to_owned())
        {
            return Ok(name.to_owned());
        }
        let mut key_name = occurrence.to_owned();
        while self.authored_ids.contains(&key_name) || !self.named_elements.insert(key_name.clone())
        {
            key_name.push('\'');
        }
        if key_name != occurrence {
            self.push_diag(
                "S014",
                original,
                Some(format!("'{occurrence}' is another element's _id:, so this element draws as '{key_name}'")),
            )?;
        }
        Ok(key_name)
    }

    /// `reportReadsBeforeLet(node)`: a statement that reads a variable before
    /// any let assigns it gets S003 "Variable used before assignment" at the
    /// identifier. Other diagnostics for that identifier node are not added.
    fn report_reads_before_let(&mut self, node: &V) -> Result<(), JsError> {
        if self.pending_lets.is_empty() || node.is_nullish() {
            return Ok(());
        }
        match node {
            V::Arr(items) => {
                let items: Vec<V> = items.borrow().iter().cloned().collect();
                for item in items {
                    self.report_reads_before_let(&item)?;
                }
            }
            V::Obj(obj) => {
                let (ty, name) = {
                    let o = obj.borrow();
                    (
                        o.get("type").cloned().unwrap_or_default(),
                        o.get("name").cloned().unwrap_or_default(),
                    )
                };
                if ty.is_str("Ident") && name.as_str().is_some() {
                    let name_str = name.as_str().unwrap().to_owned();
                    if self.pending_lets.contains(&name_str)
                        && !self.symbols.contains_key(&name_str)
                    {
                        let addr = Rc::as_ptr(obj) as usize;
                        if !self.reads_before_let.contains(&addr) {
                            let position = {
                                let o = obj.borrow();
                                o.get("position").cloned().unwrap_or_default()
                            };
                            let diag_node = if position.truthy() {
                                V::object_from(vec![
                                    ("type", V::str("Ident")),
                                    ("name", V::str(&name_str)),
                                    (
                                        "loc",
                                        V::object_from(vec![
                                            ("line", position.get("line")?),
                                            ("column", position.get("column")?),
                                        ]),
                                    ),
                                ])
                            } else {
                                V::object_from(vec![
                                    ("type", V::str("Ident")),
                                    ("name", V::str(&name_str)),
                                ])
                            };
                            self.push_diag("S003", &diag_node, None)?;
                            self.reads_before_let.insert(addr);
                        }
                        return Ok(());
                    }
                }
                let values: Vec<V> = {
                    let o = obj.borrow();
                    o.entries().into_iter().map(|(_, v)| v).collect()
                };
                for value in values {
                    self.report_reads_before_let(&value)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// `evalExpr(node)`.
    fn eval_expr(&mut self, node: &V) -> Result<V, JsError> {
        let expr = self.substitute(&clone(node), &[])?;
        if expr.truthy() && self.is_starter_chain(&expr)? {
            let head = first_chain_call(&expr)?;
            if head.truthy() {
                self.push_diag("S006", &head, None)?;
            }
        }
        if expr.truthy() && expr.get("type")?.is_str("Member") {
            let resolved = self.resolve_enum(&expr.get("path")?)?;
            if let V::Num(n) = resolved {
                return Ok(V::object_from(vec![
                    ("type", V::str("Number")),
                    ("value", V::num(n)),
                ]));
            }
            if !resolved.is_undefined() {
                return Ok(resolved);
            }
        }
        Ok(expr)
    }

    // -------------------------------------------------------- automation

    /// `resolveAutomationEnum(node, enumName, fallback, validValues,
    /// descriptorName, fieldName)`.
    #[allow(clippy::too_many_arguments)]
    fn resolve_automation_enum(
        &mut self,
        node: &V,
        enum_name: &str,
        fallback: V,
        valid_values: &[f64],
        descriptor_name: &str,
        field_name: &str,
    ) -> Result<V, JsError> {
        let ty = node.get_opt("type");
        let mut resolved = V::Undefined;
        if ty.is_str("Number") {
            resolved = node.get("value")?;
        } else if ty.is_str("Member") {
            resolved = self.resolve_enum(&node.get("path")?)?;
        } else if ty.is_str("Ident") {
            resolved = self.resolve_enum_parts(&[V::str(enum_name), node.get("name")?])?;
        }
        if resolved.truthy() && resolved.get("type")?.is_str("Number") {
            resolved = resolved.get("value")?;
        }
        if let V::Num(n) = resolved
            && valid_values.contains(&n)
        {
            return Ok(resolved);
        }
        if ty.is_str("String") {
            self.push_diag(
                "S001",
                node,
                Some(format!(
                    "String literal not allowed for {descriptor_name}() {field_name}"
                )),
            )?;
        } else {
            let message = if descriptor_name == "audio" && field_name == "band" {
                format!(
                    "audio() band must resolve to an integer from 0 to 4 (got {})",
                    resolved.to_js_string()
                )
            } else {
                format!("{descriptor_name}() {field_name} must resolve to a supported enum value")
            };
            self.push_diag("S002", node, Some(message))?;
        }
        Ok(fallback)
    }

    /// `resolveAutomationString(node, descriptorName, fieldName)`.
    fn resolve_automation_string(
        &mut self,
        node: &V,
        descriptor_name: &str,
        field_name: &str,
    ) -> Result<V, JsError> {
        if !node.truthy() {
            return Ok(V::Undefined);
        }
        let allowlist_key = format!("{descriptor_name}.{field_name}");
        if !ALLOWED_STRING_PARAMS.contains(&allowlist_key.as_str()) {
            self.push_diag(
                "S001",
                node,
                Some(format!(
                    "String parameter '{allowlist_key}' is not allowlisted"
                )),
            )?;
            return Ok(V::Undefined);
        }
        if !node.get("type")?.is_str("String") {
            self.push_diag(
                "S001",
                node,
                Some(format!(
                    "{descriptor_name}() {field_name} requires a quoted string"
                )),
            )?;
            return Ok(V::Undefined);
        }
        let value = node.get("value")?;
        if value.get("length")?.strict_equals(&V::num(0.0)) {
            self.push_diag(
                "S001",
                node,
                Some(format!(
                    "{descriptor_name}() {field_name} must not be empty"
                )),
            )?;
            return Ok(V::Undefined);
        }
        Ok(V::str(
            &string_literals::decode_json_string_literal_content(&value.to_js_string()),
        ))
    }

    /// `resolveAutomationNumber(node, descriptorName, fieldName, fallback,
    /// options, depth)`.
    fn resolve_automation_number(
        &mut self,
        node: &V,
        descriptor_name: &str,
        field_name: &str,
        fallback: V,
        mut options: NumberOptions<'_>,
        depth: i64,
    ) -> Result<V, JsError> {
        if !node.truthy() {
            return Ok(fallback);
        }
        macro_rules! reject {
            ($code:expr, $message:expr) => {{
                options.on_invalid();
                self.push_diag($code, node, Some($message))?;
                return Ok(fallback);
            }};
        }
        let ty = node.get("type")?;
        let value = if ty.is_str("Number") {
            node.get("value")?
        } else if options.allow_boolean && ty.is_str("Boolean") {
            V::num(if node.get("value")?.truthy() {
                1.0
            } else {
                0.0
            })
        } else if ty.is_str("Member") && !options.disallow_member {
            let resolved = self.resolve_enum(&node.get("path")?)?;
            if resolved.truthy() && resolved.get("type")?.is_str("Number") {
                resolved.get("value")?
            } else {
                resolved
            }
        } else if automation_fields(&ty).is_some() && options.allow_automation {
            let compiled = self.compile_automation_descriptor(node, depth + 1)?;
            if compiled.get_opt("_invalid").truthy() {
                options.on_invalid();
            }
            return Ok(compiled);
        } else if ty.is_str("String") {
            reject!(
                "S001",
                format!("String literal not allowed for {descriptor_name}() {field_name}")
            );
        } else if ty.is_str("Ident") {
            reject!(
                "S003",
                format!(
                    "Undefined automation source '{}' for {descriptor_name}() {field_name}",
                    node.get("name")?.to_js_string()
                )
            );
        } else {
            reject!(
                "S002",
                format!(
                    "{descriptor_name}() {field_name} must be a number{}",
                    if options.allow_automation {
                        " or automation source"
                    } else {
                        ""
                    }
                )
            );
        };

        let n = match value {
            V::Num(n) if n.is_finite() => n,
            _ => reject!(
                "S002",
                format!("{descriptor_name}() {field_name} must resolve to a finite number")
            ),
        };
        if options.integer && n.fract() != 0.0 {
            reject!(
                "S002",
                format!("{descriptor_name}() {field_name} must be an integer")
            );
        }
        if let Some(min) = options.min
            && n < min
        {
            reject!(
                "S002",
                format!(
                    "{descriptor_name}() {field_name} must be at least {} (got {})",
                    crate::js::number_to_string(min),
                    crate::js::number_to_string(n)
                )
            );
        }
        if let Some(max) = options.max
            && n > max
        {
            reject!(
                "S002",
                format!(
                    "{descriptor_name}() {field_name} must be at most {} (got {})",
                    crate::js::number_to_string(max),
                    crate::js::number_to_string(n)
                )
            );
        }
        if options.clamp01 {
            // Math.max(0, Math.min(1, value))
            return Ok(V::num(if n > 1.0 {
                1.0
            } else if n > 0.0 {
                n
            } else {
                0.0
            }));
        }
        Ok(V::Num(n))
    }

    /// `compileAutomationDescriptor(node, depth)`.
    fn compile_automation_descriptor(&mut self, node: &V, depth: i64) -> Result<V, JsError> {
        if depth > MAX_AUTOMATION_DEPTH {
            self.push_diag(
                "S001",
                node,
                Some(format!(
                    "Automation nesting exceeds the maximum depth of {MAX_AUTOMATION_DEPTH}"
                )),
            )?;
            return Ok(V::num(0.0));
        }
        let ty = node.get("type")?;
        let level = || NumberOptions {
            allow_boolean: true,
            allow_automation: true,
            ..NumberOptions::default()
        };
        let unit = || NumberOptions {
            allow_boolean: true,
            allow_automation: true,
            clamp01: true,
            ..NumberOptions::default()
        };

        if ty.is_str("Oscillator") {
            let osc_type = self.resolve_automation_enum(
                &node.get("oscType")?,
                "oscKind",
                V::num(0.0),
                &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "osc",
                "type",
            )?;
            let min = self.resolve_automation_number(
                &node.get("min")?,
                "osc",
                "min",
                V::num(0.0),
                unit(),
                depth,
            )?;
            let max = self.resolve_automation_number(
                &node.get("max")?,
                "osc",
                "max",
                V::num(1.0),
                unit(),
                depth,
            )?;
            let speed = self.resolve_automation_number(
                &node.get("speed")?,
                "osc",
                "speed",
                V::num(1.0),
                level(),
                depth,
            )?;
            let offset = self.resolve_automation_number(
                &node.get("offset")?,
                "osc",
                "offset",
                V::num(0.0),
                level(),
                depth,
            )?;
            let seed = self.resolve_automation_number(
                &node.get("seed")?,
                "osc",
                "seed",
                V::num(1.0),
                level(),
                depth,
            )?;
            let mut entries = vec![
                ("type", V::str("Oscillator")),
                ("oscType", osc_type),
                ("min", min),
                ("max", max),
                ("speed", speed),
                ("offset", offset),
                ("seed", seed),
                ("_ast", node.clone()),
            ];
            let var_ref = node.get("_varRef")?;
            if var_ref.truthy() {
                entries.push(("_varRef", var_ref));
            }
            return Ok(V::object_from(entries));
        }

        if ty.is_str("Midi") {
            let mode = self.resolve_automation_enum(
                &node.get("mode")?,
                "midiMode",
                V::num(4.0),
                &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                "midi",
                "mode",
            )?;
            let node_zone = node.get("zone")?;
            let has_zone = !node_zone.is_undefined();
            let zone = if has_zone {
                self.resolve_automation_enum(
                    &node_zone,
                    "midiZone",
                    V::Undefined,
                    &[0.0, 1.0],
                    "midi",
                    "zone",
                )?
            } else {
                V::Undefined
            };
            let mut valid_selection = !has_zone || !zone.is_undefined();
            let node_members = node.get("members")?;
            let mut members = V::Undefined;
            if !node_members.is_undefined() {
                members = self.resolve_automation_number(
                    &node_members,
                    "midi",
                    "members",
                    V::Undefined,
                    NumberOptions {
                        integer: true,
                        min: Some(1.0),
                        max: Some(15.0),
                        disallow_member: true,
                        on_invalid: Some(&mut valid_selection),
                        ..NumberOptions::default()
                    },
                    depth,
                )?;
                if !has_zone {
                    valid_selection = false;
                }
            }
            let node_channel = node.get("channel")?;
            if has_zone && !node_channel.is_undefined() {
                valid_selection = false;
            }
            let mut valid_channel = true;
            let channel = if has_zone {
                V::Undefined
            } else {
                self.resolve_automation_number(
                    &node_channel,
                    "midi",
                    "channel",
                    V::num(1.0),
                    NumberOptions {
                        integer: true,
                        min: Some(1.0),
                        max: Some(16.0),
                        disallow_member: true,
                        on_invalid: Some(&mut valid_channel),
                        ..NumberOptions::default()
                    },
                    depth,
                )?
            };
            let mut valid_cc = true;
            let node_cc = node.get("cc")?;
            let mode_is = |m: f64| matches!(mode, V::Num(n) if n == m);
            let cc = if !node_cc.is_undefined() || mode_is(5.0) || mode_is(6.0) {
                self.resolve_automation_number(
                    &node_cc,
                    "midi",
                    "cc",
                    V::num(1.0),
                    NumberOptions {
                        integer: true,
                        min: Some(0.0),
                        max: Some(if mode_is(6.0) { 31.0 } else { 127.0 }),
                        disallow_member: true,
                        on_invalid: Some(&mut valid_cc),
                        ..NumberOptions::default()
                    },
                    depth,
                )?
            } else {
                V::Undefined
            };
            let mut nrpn = V::Undefined;
            let node_nrpn = node.get("nrpn")?;
            if !node_nrpn.is_undefined() || mode_is(7.0) {
                if node_nrpn.is_undefined() {
                    self.push_diag(
                        "S002",
                        node,
                        Some("midi() nrpn mode requires a parameter number".to_owned()),
                    )?;
                    valid_selection = false;
                }
                nrpn = self.resolve_automation_number(
                    &node_nrpn,
                    "midi",
                    "nrpn",
                    V::Undefined,
                    NumberOptions {
                        integer: true,
                        min: Some(0.0),
                        max: Some(16382.0),
                        disallow_member: true,
                        on_invalid: Some(&mut valid_selection),
                        ..NumberOptions::default()
                    },
                    depth,
                )?;
            }
            let mut entries = vec![
                ("type", V::str("Midi")),
                ("channel", channel),
                ("mode", mode),
            ];
            if !cc.is_undefined() {
                entries.push(("cc", cc));
            }
            if !nrpn.is_undefined() {
                entries.push(("nrpn", nrpn));
            }
            if has_zone {
                entries.push(("zone", zone));
            }
            if !node_members.is_undefined() {
                entries.push(("members", members));
            }
            if !valid_cc || !valid_channel || !valid_selection {
                entries.push(("_invalid", V::Bool(true)));
            }
            let min = self.resolve_automation_number(
                &node.get("min")?,
                "midi",
                "min",
                V::num(0.0),
                unit(),
                depth,
            )?;
            entries.push(("min", min));
            let max = self.resolve_automation_number(
                &node.get("max")?,
                "midi",
                "max",
                V::num(1.0),
                unit(),
                depth,
            )?;
            entries.push(("max", max));
            let sensitivity = self.resolve_automation_number(
                &node.get("sensitivity")?,
                "midi",
                "sensitivity",
                V::num(1.0),
                level(),
                depth,
            )?;
            entries.push(("sensitivity", sensitivity));
            let name = self.resolve_automation_string(&node.get("name")?, "midi", "name")?;
            entries.push(("name", name));
            let id = self.resolve_automation_string(&node.get("id")?, "midi", "id")?;
            entries.push(("id", id));
            entries.push(("_ast", node.clone()));
            let var_ref = node.get("_varRef")?;
            if var_ref.truthy() {
                entries.push(("_varRef", var_ref));
            }
            return Ok(V::object_from(entries));
        }

        if ty.is_str("Audio") {
            let band = self.resolve_automation_enum(
                &node.get("band")?,
                "audioBand",
                V::Undefined,
                &[0.0, 1.0, 2.0, 3.0, 4.0],
                "audio",
                "band",
            )?;
            let mut valid_min = true;
            let mut valid_max = true;
            let min = self.resolve_automation_number(
                &node.get("min")?,
                "audio",
                "min",
                V::num(0.0),
                NumberOptions {
                    allow_automation: true,
                    disallow_member: true,
                    clamp01: true,
                    on_invalid: Some(&mut valid_min),
                    ..NumberOptions::default()
                },
                depth,
            )?;
            let max = self.resolve_automation_number(
                &node.get("max")?,
                "audio",
                "max",
                V::num(1.0),
                NumberOptions {
                    allow_automation: true,
                    disallow_member: true,
                    clamp01: true,
                    on_invalid: Some(&mut valid_max),
                    ..NumberOptions::default()
                },
                depth,
            )?;
            let mut channel = V::Undefined;
            let mut valid_channel = true;
            let node_channel = node.get("channel")?;
            if !node_channel.is_undefined() {
                let value = node_channel.get("value")?;
                let in_range = node_channel.get("type")?.is_str("Number")
                    && is_integer(&value)
                    && matches!(value, V::Num(n) if (1.0..=32.0).contains(&n));
                if in_range {
                    channel = value;
                } else {
                    valid_channel = false;
                    if node_channel.get("type")?.is_str("String") {
                        self.push_diag(
                            "S001",
                            &node_channel,
                            Some("String literal not allowed for audio() channel".to_owned()),
                        )?;
                    } else {
                        // node.channel.value ?? node.channel.name ?? node.channel.type
                        let mut shown = node_channel.get("value")?;
                        if shown.is_nullish() {
                            shown = node_channel.get("name")?;
                        }
                        if shown.is_nullish() {
                            shown = node_channel.get("type")?;
                        }
                        self.push_diag(
                            "S002",
                            &node_channel,
                            Some(format!(
                                "audio() channel must be a positive integer from 1 to 32 (got {})",
                                shown.to_js_string()
                            )),
                        )?;
                    }
                }
            }
            let node_name = node.get("name")?;
            let node_id = node.get("id")?;
            let name = self.resolve_automation_string(&node_name, "audio", "name")?;
            let id = self.resolve_automation_string(&node_id, "audio", "id")?;
            let valid_name = node_name.is_undefined() || !name.is_undefined();
            let valid_id = node_id.is_undefined() || !id.is_undefined();
            let invalid = band.is_undefined()
                || !valid_min
                || !valid_max
                || !valid_name
                || !valid_id
                || !valid_channel;
            let mut entries = vec![
                ("type", V::str("Audio")),
                ("band", band),
                ("min", min),
                ("max", max),
                ("channel", channel),
                ("name", name),
                ("id", id),
                ("_invalid", V::Bool(invalid)),
                ("_ast", node.clone()),
            ];
            let var_ref = node.get("_varRef")?;
            if var_ref.truthy() {
                entries.push(("_varRef", var_ref));
            }
            return Ok(V::object_from(entries));
        }

        Ok(V::num(0.0))
    }

    // -------------------------------------------------------- control flow

    /// `evalCondition(node)`.
    fn eval_condition(&mut self, node: &V) -> Result<V, JsError> {
        let expr = self.eval_expr(node)?;
        if !expr.truthy() {
            return Ok(V::Bool(false));
        }
        let ty = expr.get("type")?;
        if ty.is_str("Number") {
            return Ok(V::Bool(to_boolean(&expr.get("value")?)));
        }
        if ty.is_str("Boolean") {
            return Ok(V::Bool(expr.get("value")?.truthy()));
        }
        if ty.is_str("Func") {
            let src = expr.get("src")?;
            if compile_func(&src)? {
                return Ok(V::object_from(vec![(
                    "fn",
                    closure("(state) => toBoolean(fn(state))"),
                )]));
            }
            let shown = optional_src_snippet(&src, "expr.src")?;
            self.push_diag(
                "S001",
                &expr,
                Some(format!("Invalid function expression: '{shown}'")),
            )?;
            return Ok(V::Bool(false));
        }
        if ty.is_str("Ident") {
            let name = expr.get("name")?;
            if let Some(value) = name.as_str().and_then(|n| self.symbols.get(n)).cloned() {
                return self.eval_condition(&value);
            }
            if has_str(STATE_VALUES, &name) {
                return Ok(V::object_from(vec![(
                    "fn",
                    closure("(state)=>toBoolean(state[key])"),
                )]));
            }
            self.push_diag("S003", &expr, None)?;
            return Ok(V::Bool(false));
        }
        if ty.is_str("Member") {
            let path = expr.get("path")?;
            let cur = self.resolve_enum(&path)?;
            if matches!(cur, V::Num(_)) || !cur.is_undefined() {
                return Ok(V::Bool(to_boolean(&cur)));
            }
            let joined = optional_join(&path, "expr.path", ".")?;
            let shown = if joined.truthy() {
                joined.to_js_string()
            } else {
                "unknown".to_owned()
            };
            self.push_diag("S001", &expr, Some(format!("Unknown enum path: '{shown}'")))?;
            return Ok(V::Bool(false));
        }
        Ok(V::Bool(false))
    }

    // -------------------------------------------------------- statements

    /// `compileChainStatement(stmt)`.
    fn compile_chain_statement(&mut self, stmt: &V) -> Result<V, JsError> {
        let stmt_chain = stmt.get("chain")?;
        self.report_reads_before_let(&stmt_chain)?;
        // Check for S006: Starter chain missing write() or write3d().
        let chain_node = V::object_from(vec![
            ("type", V::str("Chain")),
            ("chain", stmt_chain.clone()),
        ]);
        let write = stmt.get("write")?;
        let write3d = stmt.get("write3d")?;
        let has_write = if write.truthy() {
            write.clone()
        } else {
            write3d.clone()
        };
        if !has_write.truthy() && self.is_starter_chain(&chain_node)? {
            self.push_diag("S006", &stmt_chain.get("0")?, None)?;
        }
        // write or write3d target must be explicit
        if !has_write.truthy() {
            self.push_diag(
                "S001",
                &stmt_chain.get("0")?,
                Some("Chain must have explicit write() or write3d() target".to_owned()),
            )?;
            return Ok(V::Null);
        }
        let write_name = if write.truthy() {
            write.get("name")?
        } else {
            V::Null
        };
        let write3d_target = if write3d.truthy() {
            let target = |field: &str, kind: &str| -> Result<V, JsError> {
                let node = write3d.get(field)?;
                let name = node.get_opt("name");
                let name = if name.truthy() { name } else { node };
                Ok(V::object_from(vec![("kind", V::str(kind)), ("name", name)]))
            };
            V::object_from(vec![
                ("tex3d", target("tex3d", "vol")?),
                ("geo", target("geo", "geo")?),
            ])
        } else {
            V::Null
        };
        let mut ctx = ChainCtx {
            chain: Vec::new(),
            states: Vec::new(),
            write_name,
        };
        let final_index = self.process_chain(&mut ctx, &stmt_chain, V::Null, false)?;
        let write_surf = if write.truthy() {
            V::object_from(vec![
                ("kind", V::str("output")),
                ("name", write.get("name")?),
            ])
        } else {
            V::Null
        };
        let plan = V::object_from(vec![
            ("chain", V::array_from(ctx.chain)),
            ("write", write_surf),
            ("write3d", write3d_target),
            ("final", final_index),
            ("states", V::array_from(ctx.states)),
        ]);
        // Preserve plan-level leading comments (from the statement).
        let leading = stmt.get("leadingComments")?;
        if leading.truthy() {
            plan.set("leadingComments", leading)?;
        }
        Ok(plan)
    }

    /// A built-in step (`{op, args, from, temp, builtin: true}`).
    fn builtin_step(
        &mut self,
        ctx: &mut ChainCtx,
        op: &str,
        args: V,
        from: V,
        original: &V,
    ) -> Result<V, JsError> {
        let idx = self.next_temp();
        let step = V::object_from(vec![
            ("op", V::str(op)),
            ("args", args),
            ("from", from),
            ("temp", V::num(idx)),
            ("builtin", V::Bool(true)),
        ]);
        let leading = original.get("leadingComments")?;
        if leading.truthy() {
            step.set("leadingComments", leading)?;
        }
        ctx.chain.push(step);
        Ok(V::num(idx))
    }

    /// `tempIndex++`.
    fn next_temp(&mut self) -> f64 {
        let idx = self.temp_index;
        self.temp_index += 1.0;
        idx
    }

    /// A read3d/write3d reference: `{kind, name}` when `node?.name`, else null.
    fn ref_3d(node: &V, kind_if: &str, typed_kind: &str, other_kind: &str) -> Result<V, JsError> {
        let name = node.get_opt("name");
        if !name.truthy() {
            return Ok(V::Null);
        }
        let kind = if node.get("type")?.is_str(kind_if) {
            typed_kind
        } else {
            other_kind
        };
        Ok(V::object_from(vec![
            ("kind", V::str(kind)),
            ("name", node.get("name")?),
        ]))
    }

    /// `processChain(calls, input, options)`.
    fn process_chain(
        &mut self,
        ctx: &mut ChainCtx,
        calls: &V,
        input: V,
        allow_starterless: bool,
    ) -> Result<V, JsError> {
        let mut current = input;
        let calls = iterate(calls, Some("calls"))?;
        for original in calls {
            let otype = original.get("type")?;

            if otype.is_str("Use") {
                self.with_part(&original,|this,part,item|{
                    let tail=item.get_opt("chain");
                    if tail.truthy() && !item.get_opt("write").truthy() && !item.get_opt("write3d").truthy(){
                        current=this.process_chain(ctx,&tail,current.clone(),allow_starterless)?;
                    }else{
                        this.push_diag("S005",&original,Some(format!("part '{part}' holds whole chains; use it as a statement, not in a chain")))?;
                    }
                    Ok(())
                })?;
                continue;
            }
            if otype.is_str("MaybeTail") {
                let chain = ctx.chain.len();
                let states = ctx.states.len();
                if let Some(output) = self.compile_maybe(&original, |this, body| {
                    this.process_chain(ctx, body, current.clone(), allow_starterless)
                })? {
                    current = output;
                } else {
                    ctx.chain.truncate(chain);
                    ctx.states.truncate(states);
                }
                continue;
            }

            // Read: the pipeline built-in that reads 2D surfaces (a starter node).
            if otype.is_str("Read") {
                if !current.is_null() {
                    self.push_diag(
                        "S001",
                        &original,
                        Some(
                            "read() is a starter node and cannot be chained inline. Use standalone read() to start a new chain."
                                .to_owned(),
                        ),
                    )?;
                    continue;
                }
                if contains_random(&original.get_opt("surface")) {
                    self.push_diag(
                        "S013",
                        &original,
                        Some("A random call cannot choose a surface".to_owned()),
                    )?;
                    continue;
                }
                let surface = to_surface(&original.get("surface")?)?;
                if !surface.truthy() {
                    self.push_diag(
                        "S001",
                        &original,
                        Some("read() requires a valid surface reference".to_owned()),
                    )?;
                    continue;
                }
                let step_args = V::object_from(vec![("tex", surface)]);
                if original.get("_skip")?.strict_equals(&V::Bool(true)) {
                    step_args.set("_skip", V::Bool(true))?;
                }
                self.element_id(&original.get("_id")?, &original, &step_args)?;
                current = self.builtin_step(ctx, "_read", step_args, V::Null, &original)?;
                continue;
            }

            // Read3D with a geometry: the two-argument starter form.
            if otype.is_str("Read3D") && original.get("geo")?.truthy() {
                if !current.is_null() {
                    self.push_diag(
                        "S001",
                        &original,
                        Some(
                            "read3d() is a starter node and cannot be chained inline. Use standalone read3d() to start a new chain."
                                .to_owned(),
                        ),
                    )?;
                    continue;
                }
                let tex3d = Self::ref_3d(&original.get("tex3d")?, "VolRef", "vol", "tex3d")?;
                let geo = Self::ref_3d(&original.get("geo")?, "GeoRef", "geo", "geo")?;
                if !tex3d.truthy() || !geo.truthy() {
                    self.push_diag(
                        "S001",
                        &original,
                        Some("read3d() as starter requires tex3d and geo references".to_owned()),
                    )?;
                    continue;
                }
                let step_args = V::object_from(vec![("tex3d", tex3d), ("geo", geo)]);
                if original.get("_skip")?.strict_equals(&V::Bool(true)) {
                    step_args.set("_skip", V::Bool(true))?;
                }
                self.element_id(&original.get("_id")?, &original, &step_args)?;
                current = self.builtin_step(ctx, "_read3d", step_args, V::Null, &original)?;
                continue;
            }

            // Write: writes to a surface and passes through (chainable).
            if otype.is_str("Write") {
                let surface = to_surface(&original.get("surface")?)?;
                if !surface.truthy() {
                    self.push_diag(
                        "S001",
                        &original,
                        Some("write() requires a valid surface reference".to_owned()),
                    )?;
                    continue;
                }
                if current.is_null() {
                    self.push_diag(
                        "S005",
                        &original,
                        Some("write() requires an input - cannot be first in chain".to_owned()),
                    )?;
                    continue;
                }
                let args = V::object_from(vec![("tex", surface)]);
                self.element_id(&original.get("_id")?, &original, &args)?;
                current = self.builtin_step(ctx, "_write", args, current, &original)?;
                continue;
            }

            // Write3D: writes 3D volumes and geometry (chainable).
            if otype.is_str("Write3D") {
                let tex3d = Self::ref_3d(&original.get("tex3d")?, "VolRef", "vol", "tex3d")?;
                let geo = Self::ref_3d(&original.get("geo")?, "GeoRef", "geo", "geo")?;
                if !tex3d.truthy() || !geo.truthy() {
                    self.push_diag(
                        "S001",
                        &original,
                        Some("write3d() requires tex3d and geo references".to_owned()),
                    )?;
                    continue;
                }
                if current.is_null() {
                    self.push_diag(
                        "S005",
                        &original,
                        Some("write3d() requires an input - cannot be first in chain".to_owned()),
                    )?;
                    continue;
                }
                let args = V::object_from(vec![("tex3d", tex3d), ("geo", geo)]);
                self.element_id(&original.get("_id")?, &original, &args)?;
                current = self.builtin_step(ctx, "_write3d", args, current, &original)?;
                continue;
            }

            // Subchain: a first-class grouping of contiguous effects.
            if otype.is_str("Subchain") {
                // Surface parser-attached subchain-argument reports (GAP-027) once
                // per subchain node, in source order.
                if let Some(reports) = original.get("subchainArgumentDiagnostics")?.elements() {
                    for report in reports {
                        let mut entries = vec![
                            ("code", report.get("code")?),
                            ("message", report.get("message")?),
                            ("severity", report.get("severity")?),
                            ("nodeId", original.get_opt("id")),
                        ];
                        let location = report.get("location")?;
                        if location.truthy() {
                            entries.push(("location", location));
                        }
                        self.diagnostics.push(V::object_from(entries));
                    }
                }
                if current.is_null() {
                    self.push_diag(
                        "S005",
                        &original,
                        Some("subchain() requires an input - cannot be first in chain".to_owned()),
                    )?;
                    continue;
                }
                let marker_args = || -> Result<V, JsError> {
                    let name = original.get("name")?;
                    let id = original.get("id")?;
                    Ok(V::object_from(vec![
                        ("name", if name.truthy() { name } else { V::Null }),
                        ("id", if id.truthy() { id } else { V::Null }),
                    ]))
                };
                current =
                    self.builtin_step(ctx, "_subchain_begin", marker_args()?, current, &original)?;
                // The body reuses all the argument resolution and validation.
                current = self.process_chain(ctx, &original.get("body")?, current, false)?;
                let end_idx = self.next_temp();
                ctx.chain.push(V::object_from(vec![
                    ("op", V::str("_subchain_end")),
                    ("args", marker_args()?),
                    ("from", current),
                    ("temp", V::num(end_idx)),
                    ("builtin", V::Bool(true)),
                ]));
                current = V::num(end_idx);
                continue;
            }

            if let Some(next) = self.process_call(ctx, &original, &current, allow_starterless)? {
                current = next;
            }
        }
        Ok(current)
    }

    /// One effect call of `processChain`: returns the new `current`, or `None`
    /// when the call is skipped (`continue` without a step).
    fn process_call(
        &mut self,
        ctx: &mut ChainCtx,
        original: &V,
        current: &V,
        allow_starterless: bool,
    ) -> Result<Option<V>, JsError> {
        let call = self.resolve_call(&original.spread())?;
        let Some(expansion) = self.begin_let_expansion(original, &call)? else {
            return Ok(None);
        };
        let result = self.process_call_inner(ctx, original, &call, current, allow_starterless);
        self.end_let_expansion(expansion);
        result
    }

    /// (GAP-838) Marks the saved producer `call` as being expanded. A saved
    /// producer referenced from inside its own body (for example
    /// `let c = blendMode(blendTex: noise().c())`) is re-entered through the
    /// inlined chain argument; re-expanding it never terminates, so it is
    /// reported as an illegal chain structure (S005) instead.
    ///
    /// The identity used here is the declaration's `_letDeclId`, not its name:
    /// a finished sibling that shares the name is a different producer and is
    /// still legal. The `_letKey` mark is kept as the second line of defence.
    /// Returns the marks to release in [`Self::end_let_expansion`], or `None`
    /// when the call was a cycle and the caller must stop.
    fn begin_let_expansion(
        &mut self,
        original: &V,
        call: &V,
    ) -> Result<Option<(Option<String>, Option<String>)>, JsError> {
        let let_key = call
            .get_opt("_letKey")
            .as_str()
            .filter(|key| !key.is_empty())
            .map(str::to_owned);
        let decl_id = call
            .get_opt("_letDeclId")
            .as_str()
            .filter(|id| !id.is_empty())
            .map(str::to_owned);
        if let Some(id) = &decl_id
            && ACTIVE_LET_DECLS.with(|active| active.borrow().iter().any(|seen| seen == id))
        {
            self.push_diag(
                "S005",
                original,
                Some(format!(
                    "Illegal chain structure: '{}'",
                    call.get("name")?.to_js_string()
                )),
            )?;
            return Ok(None);
        }
        if let Some(key) = &let_key
            && !self.expanding_let_chains.insert(key.clone())
        {
            self.push_diag(
                "S005",
                original,
                Some(format!(
                    "Illegal chain structure: '{}'",
                    call.get("name")?.to_js_string()
                )),
            )?;
            return Ok(None);
        }
        if let Some(id) = decl_id.clone() {
            ACTIVE_LET_DECLS.with(|active| active.borrow_mut().push(id));
        }
        Ok(Some((let_key, decl_id)))
    }

    /// Releases the expansion marks taken by [`Self::begin_let_expansion`].
    fn end_let_expansion(&mut self, expansion: (Option<String>, Option<String>)) {
        let (key, decl_id) = expansion;
        if let Some(key) = key {
            self.expanding_let_chains.remove(&key);
        }
        if let Some(id) = decl_id {
            ACTIVE_LET_DECLS.with(|active| {
                let mut active = active.borrow_mut();
                if let Some(pos) = active.iter().rposition(|seen| *seen == id) {
                    active.remove(pos);
                }
            });
        }
    }

    fn process_call_inner(
        &mut self,
        ctx: &mut ChainCtx,
        original: &V,
        call: &V,
        current: &V,
        allow_starterless: bool,
    ) -> Result<Option<V>, JsError> {
        let call = call.clone();
        let call_name = call.get("name")?;
        let call_ns = call.get("namespace")?;
        let effective_namespace = if call_ns.truthy() {
            call_ns.clone()
        } else {
            V::object_from(vec![("searchOrder", self.program_search_order.clone())])
        };

        let mut candidate_names: Vec<String> = Vec::new();
        if call_ns.truthy() {
            let resolved = call_ns.get("resolved")?;
            if resolved.truthy() {
                candidate_names.push(format!(
                    "{}.{}",
                    resolved.to_js_string(),
                    call_name.to_js_string()
                ));
            }
        }
        if let Some(search_order) = effective_namespace.get("searchOrder")?.elements() {
            for ns in search_order {
                candidate_names.push(format!(
                    "{}.{}",
                    ns.to_js_string(),
                    call_name.to_js_string()
                ));
            }
        }
        let mut found: Option<(String, &'r Value)> = None;
        for candidate in candidate_names {
            if !candidate.is_empty()
                && let Some(spec) = self.op_spec(&candidate)
            {
                found = Some((self.registry.canonical_op_name(&candidate).to_owned(), spec));
                break;
            }
        }
        let Some((op_name, spec)) = found else {
            self.push_diag(
                "S001",
                original,
                Some(format!("Unknown effect: '{}'", call_name.to_js_string())),
            )?;
            return Ok(None);
        };
        // Check for deprecated effect aliases.
        if let Some(warning) = aliases::check_effect_alias(self.registry, &op_name) {
            self.push_diag("S008", original, Some(warning))?;
        }
        if op_name == "prev" {
            let idx = self.next_temp();
            let args = V::object_from(vec![(
                "tex",
                V::object_from(vec![
                    ("kind", V::str("output")),
                    ("name", ctx.write_name.clone()),
                ]),
            )]);
            let namespace_snapshot = build_namespace_snapshot(&call_ns)?;
            let step = V::object_from(vec![
                ("op", V::str(&op_name)),
                ("args", args),
                ("from", current.clone()),
                ("temp", V::num(idx)),
            ]);
            if namespace_snapshot.truthy() {
                step.set("namespace", namespace_snapshot)?;
            }
            let leading = original.get("leadingComments")?;
            if leading.truthy() {
                step.set("leadingComments", leading)?;
            }
            ctx.chain.push(step);
            return Ok(Some(V::num(idx)));
        }
        let held_by_let = original.get_opt("heldByLet").truthy()
            || call.get_opt("heldByLet").truthy()
            || !call.get_opt("_letKey").is_undefined()
            || call.get_opt("_letCounted").truthy()
            || self.is_let_call_pos(&original.get_opt("loc"));
        let element_names = self.element_names(&call, original, held_by_let)?;
        let key_op = crate::migration::draw_key_effect_name(&op_name);
        let let_key: Option<String> = if call.get_opt("_letKey").is_undefined() {
            None
        } else {
            let key = Self::join_key(
                call.get_opt("_letScope").as_str().unwrap_or(""),
                call.get_opt("_letKey").as_str().unwrap_or(""),
            );
            if !call.get_opt("_letBody").is_str(self.parts.scope()) {
                Some(Self::join_key(
                    &Self::join_key(self.parts.scope(), "outer"),
                    &key,
                ))
            } else {
                Some(key)
            }
        };
        let key_name = match &element_names {
            Some((_, name)) => name.clone(),
            None if let_key.is_some() => {
                let id_node = call.get_opt("kwargs").get_opt("_id");
                self.let_key_name(&call, &id_node, original)?
            }
            None => {
                let let_occ = call.get_opt("_letOccurrence");
                if !let_occ.is_undefined() {
                    let_occ.to_js_string()
                } else {
                    self.occurrence_of(&call)?
                }
            }
        };
        let raw_call_kw = call.get("kwargs")?;
        if !raw_call_kw.get_opt("_id").is_undefined() && self.parts.unnamed() {
            self.push_diag(
                "S001",
                original,
                Some("an _id: inside a part needs an _id: on every use of that part".into()),
            )?;
        }
        let own_seed = raw_call_kw.get_opt("_seed");
        let at = if own_seed.get_opt("loc").truthy() {
            &own_seed
        } else {
            original
        };
        let element_seed = self.element_seed(&own_seed, original, at)?;
        let call_seed = element_seed.unwrap_or_else(|| self.scope_seed());
        let restarts_keys = element_seed.is_some();
        let parent_absolute = self
            .value_absolute
            .last()
            .copied()
            .unwrap_or(ValueAbsolute::None);
        let absolute_key = !restarts_keys
            && (let_key.is_some()
                || parent_absolute == ValueAbsolute::Seed
                || (held_by_let && parent_absolute == ValueAbsolute::Let));
        let absolute_kind = if restarts_keys || parent_absolute == ValueAbsolute::Seed {
            ValueAbsolute::Seed
        } else if absolute_key {
            ValueAbsolute::Let
        } else {
            ValueAbsolute::None
        };
        let element_key = if restarts_keys {
            key_op.clone()
        } else if let Some(ref lk) = let_key {
            Self::join_key(lk, &format!("{key_op}@{key_name}"))
        } else if let Some(parent_key) = self.value_keys.last() {
            format!("{parent_key}/e:{key_op}")
        } else {
            format!("{key_op}@{key_name}")
        };
        let element_key_here = if let_key.is_none() {
            element_key.clone()
        } else {
            let raw_let_key_val = call.get_opt("_letKey");
            let raw_let_key = raw_let_key_val.as_str().unwrap_or("");
            Self::join_key(raw_let_key, &format!("{key_op}@{key_name}"))
        };
        let inherits = self.has_seed_directive || restarts_keys || self.in_own_seed();
        let mut authored_seeds: Vec<String> = Vec::new();
        let mut inheritable: Vec<&Value> = Vec::new();
        let is_starter = self.registry.is_starter_op(&op_name);
        let starterless_root = current.is_null();
        let allow_passthrough_root =
            allow_starterless && SURFACE_PASSTHROUGH_CALLS.contains(&op_name.as_str());
        if starterless_root && !is_starter && !allow_passthrough_root {
            self.push_diag("S005", original, None)?;
            return Ok(None);
        }
        // Use the already-resolved isStarter, not getStarterInfo (bare name).
        let starter_has_input = is_starter && !current.is_null();
        if starter_has_input && self.is_legacy_1x {
            self.push_diag("S005", original, None)?;
        }
        let from_input = if starter_has_input && self.is_legacy_1x {
            V::Null
        } else {
            current.clone()
        };
        let mut authored_inputs: Option<Vec<String>> = if starter_has_input && !self.is_legacy_1x {
            Some(Vec::new())
        } else {
            None
        };
        let args = V::new_object();
        // Sidecar map remembering the source form of each arg ('array' for a
        // literal `[…]`); absent until something sets a form.
        let mut arg_sources: Option<V> = None;
        let mut random_sources: Option<V> = None;
        let kw = call.get("kwargs")?;
        // Resolve deprecated param aliases (`lang/validator.js`): the warnings
        // fire once per aliased key and the kwargs carry the canonical names.
        if kw.truthy() {
            let warnings =
                aliases::resolve_param_aliases(self.registry, &op_name, &kw, self.is_legacy_1x)?;
            for w in warnings {
                self.push_diag("S007", original, Some(w))?;
            }
        }
        let kw = call.get("kwargs")?;
        let mut seen: HashSet<String> = HashSet::new();
        let spec_args = spec.get("args");
        let spec_args: &[Value] = match spec_args {
            Value::Array(a) => a,
            _ => &[],
        };
        let call_args = call.get("args")?;
        let mut pos_cursor = 0usize;
        let by_index = !kw.truthy() || call.get_opt("positionalsByIndex").truthy();
        let splat_limit = call
            .get_opt("positionalsByIndex")
            .get_opt("colorSplatLimit");
        let splat_limit = if splat_limit.is_nullish() {
            f64::INFINITY
        } else {
            splat_limit.to_number()
        };
        let mut splat_values: HashMap<String, V> = HashMap::new();
        let mut i = 0usize;
        while i < spec_args.len() {
            let def = &spec_args[i];
            let def_name = def.get("name");
            let arg_key = crate::js::value_to_property_key(def_name);
            if by_index {
                pos_cursor = i;
            }
            let kw_value = if kw.truthy() {
                kw.get(&arg_key)?
            } else {
                V::Undefined
            };
            let from_keyword = kw.truthy() && !kw_value.is_undefined();
            if (pos_cursor as f64) < splat_limit
                && def.get("type").as_str() != Some("color")
                && def_name.as_str() == Some("r")
                && spec_args
                    .get(i + 1)
                    .is_some_and(|d| d.get("name").as_str() == Some("g"))
                && spec_args
                    .get(i + 2)
                    .is_some_and(|d| d.get("name").as_str() == Some("b"))
            {
                let positional = self.substitute(&call_args.get(&pos_cursor.to_string())?, &[])?;
                if positional.get_opt("type").is_str("Color") {
                    pos_cursor += 1;
                    let rgb = iterate(&positional.get("value")?, None)?;
                    for (j, name) in ["r", "g", "b"].iter().enumerate() {
                        splat_values
                            .insert((*name).to_owned(), rgb.get(j).cloned().unwrap_or_default());
                    }
                }
            }
            if !from_keyword
                && let Some(value) = splat_values.get(&arg_key)
                && !value.is_undefined()
            {
                args.set(&arg_key, value.clone())?;
                i += 1;
                continue;
            }
            let raw_binding_node = if from_keyword {
                kw_value.clone()
            } else if (pos_cursor as f64) < call_args.get("length")?.to_number() {
                let node = call_args.get(&pos_cursor.to_string())?;
                pos_cursor += 1;
                node
            } else {
                V::Undefined
            };
            if let Some(ref mut authored) = authored_inputs
                && !raw_binding_node.is_undefined()
                && matches!(
                    def.get("type").as_str(),
                    Some("surface" | "volume" | "geometry")
                )
            {
                authored.push(arg_key.clone());
            }
            let mut node = self.substitute(&raw_binding_node, &[])?;
            if from_keyword {
                seen.insert(arg_key.clone());
            }
            if crate::effect::is_seed_param(&arg_key, def) && inherits {
                if !node.is_undefined() {
                    authored_seeds.push(arg_key.clone());
                } else {
                    inheritable.push(def);
                }
            }
            if node.get_opt("type").is_str("Chain") {
                let entries = array_for(&node.get("chain")?, "node.chain", "some")?;
                if entries
                    .iter()
                    .any(|entry| !entry.get_opt("type").is_str("Call"))
                {
                    self.push_diag(
                        "S001",
                        &entries.first().cloned().unwrap_or_default(),
                        Some(format!(
                            "Chain for argument '{arg_key}' in {}() may contain only effect calls",
                            call_name.to_js_string()
                        )),
                    )?;
                    args.set(&arg_key, V::Null)?;
                    i += 1;
                    continue;
                }
            }
            let param_type = def.get("type").as_str();
            if node.get_opt("type").is_str("Func")
                && node
                    .get_opt("src")
                    .as_str()
                    .is_some_and(randomize::source_calls_random)
            {
                self.push_diag(
                    "S013",
                    original,
                    Some(format!(
                        "A random call cannot be evaluated at run time, in '{arg_key}' of {}()",
                        call_name.to_js_string()
                    )),
                )?;
                node = V::Undefined;
            }
            if contains_random(&node) {
                let source = node;
                let param_key = crate::migration::draw_key_param_name(&op_name, &arg_key);
                node = self.resolve_random_at(
                    &source,
                    &Self::join_key(&element_key, &param_key),
                    call_seed,
                    restarts_keys || absolute_key,
                    param_type == Some("int"),
                )?;
                if !node.is_undefined() {
                    random_sources
                        .get_or_insert_with(V::new_object)
                        .set(&arg_key, source)?;
                }
            } else if node.truthy()
                && (matches!(
                    param_type,
                    Some("color" | "boolean" | "vec2" | "vec3" | "vec4")
                ) || matches!(
                    node.get_opt("type").as_str(),
                    Some("Oscillator" | "Midi" | "Audio")
                ))
                && self.reads_random_let(&raw_binding_node)
            {
                random_sources
                    .get_or_insert_with(V::new_object)
                    .set(&arg_key, raw_binding_node)?;
            }
            let resolved = self.resolve_arg(
                ctx,
                &call,
                original,
                &op_name,
                spec_args,
                def,
                &arg_key,
                &node,
                &args,
                &mut arg_sources,
                call_seed,
                restarts_keys,
                absolute_kind,
                &element_key,
                &element_key_here,
            )?;
            if let Some(value) = resolved {
                args.set(&arg_key, value)?;
            }
            i += 1;
        }

        // The element's own seed is kept for the unparser.
        if kw.truthy() && !kw.get("_seed")?.is_undefined() {
            if let Some(seed_value) = element_seed {
                args.set("_seed", V::num(f64::from(seed_value)))?;
            }
            seen.insert("_seed".to_owned());
        }

        // Effect seeds the program did not set inherit from the scope's seed.
        let mut inherited_seeds: Option<V> = None;
        for def in inheritable {
            let (Some(min), Some(max)) = (def.get("min").as_f64(), def.get("max").as_f64()) else {
                continue;
            };
            if !min.is_finite() || !max.is_finite() {
                continue;
            }
            let def_name = crate::js::value_to_property_key(def.get("name"));
            let param_key = crate::migration::draw_key_param_name(&op_name, &def_name);
            let mut key_parts: Vec<&str> = Vec::new();
            if !(restarts_keys || absolute_key) {
                for segment in &self.key_scope {
                    if !segment.is_empty() {
                        key_parts.push(segment.as_str());
                    }
                }
            }
            key_parts.push(element_key.as_str());
            key_parts.push(param_key.as_str());
            key_parts.push("inherit");
            let key = key_parts.join("/");
            self.draws = true;
            let drawn = crate::draws::rand_int_from(
                crate::draws::draw_u32(call_seed, &key),
                min.ceil() as i64,
                max.floor() as i64,
            );
            args.set(&def_name, V::num(drawn as f64))?;
            inherited_seeds
                .get_or_insert_with(V::new_object)
                .set(&def_name, V::Bool(true))?;
        }

        if kw.truthy() && !kw.get("_id")?.is_undefined() {
            let id_node = kw.get("_id")?;
            self.element_id(&id_node, &call, &args)?;
            seen.insert("_id".to_owned());
        }

        // Handle _skip meta-argument (skip this step in the pipeline).
        if kw.truthy() && !kw.get("_skip")?.is_undefined() {
            let skip_node = kw.get("_skip")?;
            if contains_random(&skip_node) {
                self.push_diag(
                    "S013",
                    original,
                    Some("A random call cannot set _skip".to_owned()),
                )?;
            }
            if skip_node.truthy() && skip_node.get("type")?.is_str("Boolean") {
                args.set("_skip", skip_node.get("value")?)?;
            } else {
                args.set("_skip", V::Bool(false))?;
            }
            seen.insert("_skip".to_owned());
        }

        // Handle _drawOp meta-argument: the op this call site draws. It is a
        // call-site directive, never a graph parameter, so it is consumed here
        // and kept off `args`: the step-arg mapping turns every `args` entry
        // into a uniform, and the drawn pass must be identical to plain noise
        // (50d8877f). Malformed values are reported the way the sibling
        // `_skip`/`_id` directives report them: a random call is S013, a
        // non-literal is S001. The key is marked seen either way so the value
        // is never re-reported as an unknown argument.
        if kw.truthy() && !kw.get("_drawOp")?.is_undefined() {
            let draw_op = kw.get("_drawOp")?;
            if contains_random(&draw_op) {
                self.push_diag(
                    "S013",
                    original,
                    Some("A random call cannot set _drawOp".to_owned()),
                )?;
            } else if !(draw_op.get_opt("type").is_str("String")
                && draw_op.get_opt("_varRef").is_undefined())
            {
                self.push_diag(
                    "S001",
                    &draw_op,
                    Some(
                        "_drawOp: takes a string literal naming the op this call site draws"
                            .to_owned(),
                    ),
                )?;
            }
            seen.insert("_drawOp".to_owned());
        }

        if kw.truthy() {
            for key in object_keys(&kw)? {
                if !seen.contains(&key) {
                    self.push_diag(
                        "S001",
                        &kw.get(&key)?,
                        Some(format!(
                            "Unknown argument '{key}' for {}()",
                            call_name.to_js_string()
                        )),
                    )?;
                }
            }
        }

        if by_index {
            pos_cursor = spec_args.len();
        }
        if (pos_cursor as f64) < call_args.get("length")?.to_number() {
            let extra = call_args.get(&pos_cursor.to_string())?;
            self.push_diag(
                "S009",
                if extra.truthy() { &extra } else { &call },
                Some(format!(
                    "Too many positional arguments for {}(): '{}' takes {}",
                    call_name.to_js_string(),
                    call_name.to_js_string(),
                    spec_args.len()
                )),
            )?;
        }

        let hook = call_name.as_str().and_then(|n| self.hooks.get(n));
        if let Some(hook) = hook {
            let starter_info = self.get_starter_info(original)?;
            let args_before = args.to_value();
            let mut hook_ctx = HookContext {
                call: call.to_value(),
                original_call: original.to_value(),
                args: args_before.clone(),
                write_name: ctx.write_name.to_value(),
                from: from_input.to_value(),
                starter: starter_info.to_value(),
                validator: self,
                chain: &mut ctx.chain,
                states: &mut ctx.states,
            };
            let hook_result = hook(&mut hook_ctx)?;
            let args_after = std::mem::take(&mut hook_ctx.args);
            drop(hook_ctx);
            if args_after != args_before
                && let V::Obj(target) = &args
                && let V::Obj(fresh) = V::from_value(&args_after)
            {
                *target.borrow_mut() = fresh.borrow().clone();
            }
            if let Some(result) = hook_result
                && result.handled
            {
                if !result.current.is_nullish() {
                    return Ok(Some(V::from_value(&result.current)));
                }
                return Ok(None);
            }
        }

        let idx = self.next_temp();
        let namespace_snapshot = build_namespace_snapshot(&call_ns)?;
        let step = V::object_from(vec![
            ("op", V::str(&op_name)),
            ("args", args),
            ("from", from_input),
            ("temp", V::num(idx)),
        ]);
        if let Some((occurrence, key_name)) = element_names {
            step.set("occurrence", V::str(&occurrence))?;
            step.set("keyName", V::str(&key_name))?;
            if let Some(path) = self.parts.use_path() {
                step.set("usePath", path)?;
            }
        }
        if namespace_snapshot.truthy() {
            step.set("namespace", namespace_snapshot)?;
        }
        let leading = original.get("leadingComments")?;
        if leading.truthy() {
            step.set("leadingComments", leading)?;
        }
        // Preserve raw kwargs from the original AST for automation UI extraction.
        let raw_kwargs = original.get("kwargs")?;
        if raw_kwargs.truthy() && !object_keys(&raw_kwargs)?.is_empty() {
            let values = step.get("args")?;
            let source_arg_values = V::object_from(Vec::new());
            for (key, value) in object_entries(&raw_kwargs)? {
                if value.get_opt("type").is_str("Ident") && values.has_own(&key) {
                    let original_value = V::from_value(&values.get_opt(&key).to_value());
                    source_arg_values.set(&key, original_value)?;
                }
            }
            if !object_keys(&source_arg_values)?.is_empty() {
                step.define_hidden("sourceArgValues", source_arg_values);
            }
            step.set("rawKwargs", raw_kwargs)?;
        }
        // Sidecar source-form metadata for unparser round-trip.
        if let Some(sources) = arg_sources {
            step.set("argSources", sources)?;
        }
        if let Some(sources) = random_sources {
            step.set("randomSources", sources)?;
        }
        if !authored_seeds.is_empty() {
            step.set(
                "authoredSeeds",
                V::array_from(authored_seeds.iter().map(|s| V::str(s)).collect()),
            )?;
        }
        if let Some(inherited) = inherited_seeds {
            step.set("inheritedSeeds", inherited)?;
        }
        if starter_has_input && !self.is_legacy_1x {
            step.set("inlineStarter", V::Bool(true))?;
            if let Some(authored) = authored_inputs
                && !authored.is_empty()
            {
                step.set(
                    "authoredInputs",
                    V::array_from(authored.iter().map(|s| V::str(s)).collect()),
                )?;
            }
        }
        ctx.chain.push(step);
        Ok(Some(V::num(idx)))
    }

    /// The value of one parameter (the body of the `specArgs` loop after the
    /// packed-color form): `Some(value)` for `args[argKey] = value`; `None` when
    /// the reference assigns nothing.
    #[allow(clippy::too_many_arguments)]
    fn resolve_arg(
        &mut self,
        ctx: &mut ChainCtx,
        call: &V,
        original: &V,
        op_name: &str,
        spec_args: &[Value],
        def: &Value,
        arg_key: &str,
        node: &V,
        args: &V,
        arg_sources: &mut Option<V>,
        call_seed: u32,
        restarts_keys: bool,
        absolute_kind: ValueAbsolute,
        element_key: &str,
        element_key_here: &str,
    ) -> Result<Option<V>, JsError> {
        let ntype = if node.truthy() {
            node.get("type")?
        } else {
            V::Undefined
        };
        let def_name = V::from_value(def.get("name"));
        let def_default = def.get("default");
        let call_name = call.get("name")?;
        let shown_call = call_name.to_js_string();
        let shown_def = def_name.to_js_string();
        let is_string_node = node.truthy() && ntype.is_str("String");
        let out_of_range = || format!("Argument out of range for '{shown_def}' in {shown_call}()");

        // Array literal: the additive `[…]` input form, passed through as a numeric
        // array with its source form recorded.
        if node.truthy() && ntype.is_str("ArrayLiteral") {
            let mut value = Vec::new();
            // A nonfinite component in the `[...]` form of a required-finite
            // argument (vec3, color, mat3) takes the same S002 fallback as the
            // `vec3(...)` form below, leaving the declared default in place.
            let finite_required =
                matches!(def.get("type").as_str(), Some("vec3" | "color" | "mat3"));
            let mut nonfinite = false;
            // A value carried through a `let` is held in its portable form, where
            // a non-finite number is `null`; a literal keeps its own value.
            let via_let = node.get_opt("_varRef").truthy();
            let elements = iterate(&node.get("elements")?, Some("node.elements"))?;
            for el in elements {
                if let Some(number) = const_number(&el) {
                    let item = if via_let && !el.get_opt("type").is_str("Number") {
                        V::Null
                    } else {
                        V::num(number)
                    };
                    if finite_required && !number.is_finite() {
                        self.push_diag(
                            "S002",
                            &el,
                            Some(format!("Argument out of range for '{shown_def}' in {shown_call}() (got {}, requires a finite number)", item.to_js_string())),
                        )?;
                        nonfinite = true;
                    }
                    value.push(item);
                } else {
                    self.push_diag(
                        "S002",
                        &el,
                        Some(format!(
                            "Array element must be a number for '{shown_def}' in {shown_call}()"
                        )),
                    )?;
                    value.push(V::num(0.0));
                }
            }
            let sources = arg_sources.get_or_insert_with(V::new_object);
            sources.set(arg_key, V::str("array"))?;
            if nonfinite {
                return Ok(Some(V::from_value(def_default)));
            }
            return Ok(Some(V::array_from(value)));
        }

        // vec2(x, y) on a vec2 parameter, and vec3(r, g, b) / vec4(r, g, b, a)
        // on a color parameter (preserving the supplied components independently
        // of the parameter's default length). Any other form, including a wrong
        // component count or kwargs, takes the branches below.
        let def_type = def.get("type").as_str();
        if def_type != Some("surface") && node.truthy() && ntype.is_str("Call") {
            let call_args = node.get("args")?;
            let args_len = call_args.get_opt("length");
            let callee = node.get("name")?.to_js_string();
            let expected_len = match callee.as_str() {
                "vec2" => 2.0,
                "vec3" => 3.0,
                _ => 4.0,
            };
            let paired = (def_type == Some("vec2") && callee == "vec2")
                || (def_type == Some("vec3") && callee == "vec3")
                || (def_type == Some("color") && (callee == "vec3" || callee == "vec4"));
            if paired
                && !node.get_opt("kwargs").truthy()
                && args_len.strict_equals(&V::num(expected_len))
            {
                let mut out = Vec::new();
                let mut nonfinite = false;
                // As in the `[...]` form above: a call held by a `let` carries a
                // non-finite component as `null`, so a deferred element reports
                // `null` there while a literal keeps its own value.
                let via_let = node.get_opt("_varRef").truthy();
                for arg in iterate(&call_args, Some("node.args"))? {
                    if let Some(number) = const_number(&arg) {
                        let value = if via_let && !arg.get_opt("type").is_str("Number") {
                            V::Null
                        } else {
                            V::num(number)
                        };
                        if number.is_finite() {
                            out.push(value);
                        } else {
                            self.push_diag(
                                "S002", &arg,
                                Some(format!("Argument out of range for '{shown_def}' in {shown_call}() (got {}, requires a finite number)", value.to_js_string())),
                            )?;
                            nonfinite = true;
                        }
                    } else {
                        self.push_diag(
                            "S002",
                            &arg,
                            Some(format!(
                                "Argument out of range for '{shown_def}' in {shown_call}()"
                            )),
                        )?;
                        out.push(V::num(0.0));
                    }
                }
                if nonfinite {
                    if def_type == Some("vec2") && !matches!(def_default, Value::Array(_)) {
                        return Ok(Some(V::array_from(vec![V::num(0.0), V::num(0.0)])));
                    }
                    return Ok(Some(V::from_value(def_default)));
                }
                return Ok(Some(V::array_from(out)));
            }
        }

        match def.get("type").as_str() {
            Some("surface") => {
                if is_string_node {
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "String literal not allowed for surface parameter '{shown_def}'"
                        )),
                    )?;
                    return Ok(Some(if def_default.is_truthy() {
                        to_surface(&ident_node(def_default))?
                    } else {
                        V::Null
                    }));
                }
                let mut surf = V::Null;
                let mut invalid_starter_chain = false;
                let starter = if node.truthy() {
                    self.get_starter_info(node)?
                } else {
                    V::Null
                };
                // Handle Read nodes (the parser's node for read() calls).
                if node.truthy() && (ntype.is_str("Read") || ntype.is_str("Read3D")) {
                    self.reject_value_id(node)?;
                }
                if node.truthy() && ntype.is_str("Read") {
                    let surface = node.get("surface")?;
                    if surface.truthy() {
                        surf = to_surface(&surface)?;
                    }
                }
                let inline_surface = if surf.truthy() {
                    surf.clone()
                } else {
                    call_to_surface(node)?
                };
                if inline_surface.truthy() {
                    surf = inline_surface;
                } else if node.truthy() && ntype.is_str("Chain") {
                    let param_key = crate::migration::draw_key_param_name(op_name, arg_key);
                    let in_let = self.written_in_let(node);
                    let base_key = if in_let {
                        element_key
                    } else {
                        element_key_here
                    };
                    let child_abs = if absolute_kind == ValueAbsolute::Seed {
                        ValueAbsolute::Seed
                    } else if in_let {
                        absolute_kind
                    } else {
                        ValueAbsolute::None
                    };
                    self.value_keys.push(Self::join_key(base_key, &param_key));
                    self.value_absolute.push(child_abs);
                    self.seed_scopes.push(call_seed);
                    self.seed_scope_own
                        .push(restarts_keys || self.in_own_seed());
                    let chain_result = self.process_chain(ctx, &node.get("chain")?, V::Null, true);
                    self.value_keys.pop();
                    self.value_absolute.pop();
                    self.seed_scopes.pop();
                    self.seed_scope_own.pop();
                    let idx = chain_result?;
                    if !idx.is_nullish() {
                        surf = V::object_from(vec![("kind", V::str("temp")), ("index", idx)]);
                    }
                } else if node.truthy() && ntype.is_str("Call") {
                    let param_key = crate::migration::draw_key_param_name(op_name, arg_key);
                    let in_let = self.written_in_let(node);
                    let base_key = if in_let {
                        element_key
                    } else {
                        element_key_here
                    };
                    let child_abs = if absolute_kind == ValueAbsolute::Seed {
                        ValueAbsolute::Seed
                    } else if in_let {
                        absolute_kind
                    } else {
                        ValueAbsolute::None
                    };
                    self.value_keys.push(Self::join_key(base_key, &param_key));
                    self.value_absolute.push(child_abs);
                    self.seed_scopes.push(call_seed);
                    self.seed_scope_own
                        .push(restarts_keys || self.in_own_seed());
                    let chain_result =
                        self.process_chain(ctx, &V::array_from(vec![node.clone()]), V::Null, true);
                    self.value_keys.pop();
                    self.value_absolute.pop();
                    self.seed_scopes.pop();
                    self.seed_scope_own.pop();
                    let idx = chain_result?;
                    if !idx.is_nullish() {
                        surf = V::object_from(vec![("kind", V::str("temp")), ("index", idx)]);
                    }
                } else if starter.truthy() {
                    self.push_diag("S005", &starter.get("call")?, None)?;
                    invalid_starter_chain = true;
                } else {
                    surf = to_surface(node)?;
                }
                if !surf.truthy() {
                    if invalid_starter_chain {
                        return Ok(Some(surf));
                    }
                    // Only report an error if there's no default to fall back to.
                    if !def_default.is_truthy() {
                        if !node.truthy() {
                            self.push_diag(
                                "S001",
                                call,
                                Some(format!(
                                    "Missing required surface argument '{shown_def}' for {shown_call}()"
                                )),
                            )?;
                        } else if ntype.is_str("Ident")
                            && !node
                                .get("name")?
                                .as_str()
                                .is_some_and(|n| self.symbols.contains_key(n))
                        {
                            self.push_diag(
                                "S003",
                                node,
                                Some(format!(
                                    "Undefined variable '{}' for '{shown_def}' in {shown_call}()",
                                    node.get("name")?.to_js_string()
                                )),
                            )?;
                        } else {
                            // node.name || node.path?.join('.') || node.value || node.type || 'invalid'
                            let mut shown = node.get("name")?;
                            if !shown.truthy() {
                                shown = optional_join(&node.get("path")?, "node.path", ".")?;
                            }
                            if !shown.truthy() {
                                shown = node.get("value")?;
                            }
                            if !shown.truthy() {
                                shown = node.get("type")?;
                            }
                            if !shown.truthy() {
                                shown = V::str("invalid");
                            }
                            self.push_diag(
                                "S001",
                                node,
                                Some(format!(
                                    "Invalid surface reference '{}' for '{shown_def}' in {shown_call}()",
                                    shown.to_js_string()
                                )),
                            )?;
                        }
                    }
                    // Fall back to the default surface when resolution fails.
                    if def_default.is_truthy() {
                        let s = to_surface(&ident_node(def_default))?;
                        surf = if s.truthy() {
                            s
                        } else {
                            V::object_from(vec![
                                ("kind", V::str("pipeline")),
                                ("name", V::from_value(def_default)),
                            ])
                        };
                    }
                }
                if surf.truthy()
                    && surf.get("kind")?.is_str("temp")
                    && node.truthy()
                    && node.get_opt("_varRef").truthy()
                {
                    surf.define_hidden("sourceLet", node.get_opt("_varRef"));
                    if !has_effect_expression_argument(node)? {
                        surf.define_hidden("sourceLetPlain", V::Bool(true));
                    }
                }
                Ok(Some(surf))
            }
            Some("color") => {
                if is_string_node {
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "String literal not allowed for color parameter '{shown_def}'"
                        )),
                    )?;
                    return Ok(Some(V::from_value(def_default)));
                }
                let value = if node.truthy() && ntype.is_str("Color") {
                    // Keep hex colors as hex strings (e.g., "#ff0000").
                    let hex = node.get("hex")?;
                    if hex.truthy() {
                        hex
                    } else {
                        node.get("value")?
                    }
                } else {
                    if node.truthy()
                        && ntype.is_str("Ident")
                        && !has_str(STATE_VALUES, &node.get("name")?)
                    {
                        self.push_diag("S003", node, None)?;
                    } else if node.truthy() && ntype.truthy() {
                        self.push_diag("S002", node, Some(out_of_range()))?;
                    }
                    V::from_value(def_default)
                };
                Ok(Some(value))
            }
            Some("vec2") => {
                let fallback = match def_default {
                    Value::Array(_) => V::from_value(def_default),
                    _ => V::array_from(vec![V::num(0.0), V::num(0.0)]),
                };
                if is_string_node {
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "String literal not allowed for vec2 parameter '{shown_def}'"
                        )),
                    )?;
                } else if ntype.is_str("Ident") && !has_str(STATE_VALUES, &node.get("name")?) {
                    self.push_diag("S003", node, None)?;
                } else if ntype.truthy() {
                    self.push_diag("S002", node, Some(out_of_range()))?;
                }
                Ok(Some(fallback))
            }
            Some(vec @ ("vec3" | "vec4")) => {
                let (n, zero): (usize, Vec<f64>) = if vec == "vec3" {
                    (3, vec![0.0, 0.0, 0.0])
                } else {
                    (4, vec![0.0, 0.0, 0.0, 1.0])
                };
                let default_copy = || -> Result<V, JsError> {
                    if def_default.is_truthy() {
                        V::from_value(def_default).slice("def.default", None)
                    } else {
                        Ok(V::array_from(zero.iter().map(|z| V::num(*z)).collect()))
                    }
                };
                if is_string_node {
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "String literal not allowed for {vec} parameter '{shown_def}'"
                        )),
                    )?;
                    return Ok(Some(default_copy()?));
                }
                let node_args = if node.truthy() {
                    node.get("args")?
                } else {
                    V::Undefined
                };
                let value = if node.truthy()
                    && ntype.is_str("Call")
                    && node.get("name")?.is_str(vec)
                    && node_args.truthy()
                    && node_args.get("length")?.strict_equals(&V::num(n as f64))
                {
                    let mut value = Vec::new();
                    for arg in array_for(&node_args, "node.args", "map")? {
                        if arg.get("type")?.is_str("Number") {
                            value.push(arg.get("value")?);
                        } else {
                            self.push_diag("S002", &arg, Some(out_of_range()))?;
                            value.push(V::num(0.0));
                        }
                    }
                    V::array_from(value)
                } else if node.truthy() && ntype.is_str("Color") {
                    // `node.value.slice(0, 3)` (vec3), `node.value.slice()` (vec4)
                    let end = if vec == "vec3" { Some(3) } else { None };
                    node.get("value")?.slice("node.value", end)?
                } else {
                    if node.truthy()
                        && ntype.is_str("Ident")
                        && !has_str(STATE_VALUES, &node.get("name")?)
                    {
                        self.push_diag("S003", node, None)?;
                    } else if node.truthy() && ntype.truthy() {
                        self.push_diag("S002", node, Some(out_of_range()))?;
                    }
                    default_copy()?
                };
                Ok(Some(value))
            }
            Some("boolean") => {
                let default_bool =
                    || V::Bool(!def_default.is_undefined() && def_default.is_truthy());
                if is_string_node {
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "String literal not allowed for boolean parameter '{shown_def}'"
                        )),
                    )?;
                    return Ok(Some(default_bool()));
                }
                let value = if node.truthy() && ntype.is_str("Boolean") {
                    V::Bool(node.get("value")?.truthy())
                } else if node.truthy() && ntype.is_str("Number") {
                    V::Bool(!node.get("value")?.strict_equals(&V::num(0.0)))
                } else if node.truthy() && ntype.is_str("Func") {
                    let src = node.get("src")?;
                    if compile_func(&src)? {
                        // _ast keeps the source text for the unparser.
                        V::object_from(vec![
                            ("fn", closure("(state) => !!fn(state)")),
                            ("_ast", node.clone()),
                        ])
                    } else {
                        let shown = func_snippet(&src)?;
                        self.push_diag(
                            "S001",
                            node,
                            Some(format!("Invalid function for '{shown_def}': '{shown}'")),
                        )?;
                        default_bool()
                    }
                } else if node.truthy()
                    && ntype.is_str("Ident")
                    && has_str(STATE_VALUES, &node.get("name")?)
                {
                    V::object_from(vec![("fn", closure("(state) => !!state[key]"))])
                } else {
                    if node.truthy()
                        && ntype.is_str("Ident")
                        && !has_str(STATE_VALUES, &node.get("name")?)
                    {
                        self.push_diag("S003", node, None)?;
                    } else if node.truthy() && ntype.truthy() && !ntype.is_str("Ident") {
                        self.push_diag("S002", node, Some(out_of_range()))?;
                    }
                    default_bool()
                };
                Ok(Some(value))
            }
            Some("member") => {
                self.resolve_member_arg(call, def, &def_name, node, &ntype, is_string_node)
            }
            Some("volume") | Some("geometry") => {
                let (kind, noun, prefix) = if def.get("type").as_str() == Some("volume") {
                    ("vol", "volume", "vol")
                } else {
                    ("geo", "geometry", "geo")
                };
                let default_ref = || {
                    if def_default.is_truthy() {
                        V::object_from(vec![
                            ("kind", V::str(kind)),
                            ("name", V::from_value(def_default)),
                        ])
                    } else {
                        V::Null
                    }
                };
                if is_string_node {
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "String literal not allowed for {noun} parameter '{shown_def}'"
                        )),
                    )?;
                    return Ok(Some(default_ref()));
                }
                let mut value = V::Null;
                let ref_type = if kind == "vol" { "VolRef" } else { "GeoRef" };
                if node.truthy() && (ntype.is_str("Read") || ntype.is_str("Read3D")) {
                    self.reject_value_id(node)?;
                }
                if node.truthy()
                    && ntype.is_str("Read3D")
                    && node.get("tex3d")?.truthy()
                    && !node.get("geo")?.truthy()
                {
                    // read3d(vol0) / read3d(geo0) in parameter position.
                    let ref_name = node.get("tex3d")?.get("name")?;
                    if is_ref_name(&ref_name, prefix) {
                        value = V::object_from(vec![("kind", V::str(kind)), ("name", ref_name)]);
                    } else {
                        self.push_diag(
                            "S001",
                            node,
                            Some(format!(
                                "Invalid {noun} reference '{}' in read3d() for '{shown_def}' - expected {prefix}0-{prefix}7",
                                ref_name.to_js_string()
                            )),
                        )?;
                        value = default_ref();
                    }
                } else if node.truthy() && ntype.is_str(ref_type) {
                    value =
                        V::object_from(vec![("kind", V::str(kind)), ("name", node.get("name")?)]);
                } else if node.truthy() && ntype.is_str("Ident") {
                    let name = node.get("name")?;
                    if name.is_str("none") {
                        value =
                            V::object_from(vec![("kind", V::str(kind)), ("name", V::str("none"))]);
                    } else if is_ref_name(&name, prefix) {
                        value = V::object_from(vec![("kind", V::str(kind)), ("name", name)]);
                    } else {
                        self.push_diag(
                            "S001",
                            node,
                            Some(format!(
                                "Invalid {noun} reference '{}' for '{shown_def}' - expected {prefix}0-{prefix}7 or none",
                                name.to_js_string()
                            )),
                        )?;
                        value = default_ref();
                    }
                } else if node.truthy() {
                    let mut node_name = node.get("name")?;
                    if node_name.is_nullish() {
                        node_name = optional_join(&node.get("path")?, "node.path", ".")?;
                    }
                    if node_name.is_nullish() {
                        node_name = node.get("value")?;
                    }
                    if node_name.is_nullish() {
                        node_name = node.get("type")?;
                    }
                    if node_name.is_nullish() {
                        node_name = V::str("invalid");
                    }
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "Invalid {noun} reference '{}' for '{shown_def}' - expected {prefix}0-{prefix}7 or none",
                            node_name.to_js_string()
                        )),
                    )?;
                    value = default_ref();
                } else if def_default.is_truthy() {
                    value = default_ref();
                }
                Ok(Some(value))
            }
            Some("string") => {
                // STRICT STRING PARAMETER VALIDATION
                let func_name = if op_name.contains('.') {
                    op_name.rsplit('.').next().unwrap_or("")
                } else {
                    op_name
                };
                let allowlist_key = format!("{func_name}.{shown_def}");
                if !ALLOWED_STRING_PARAMS.contains(&allowlist_key.as_str()) {
                    self.push_diag(
                        "S001",
                        if node.truthy() { node } else { original },
                        Some(format!(
                            "String parameter '{shown_def}' on effect '{func_name}' is NOT in the allowed string params list. String params are strictly controlled - use enums or choices instead."
                        )),
                    )?;
                    return Ok(Some(V::from_value(def_default)));
                }
                // String type parameters only accept String AST nodes.
                let choices = def.get("choices");
                let value = if is_string_node {
                    node.get("value")?
                } else if node.truthy() && ntype.is_str("Ident") && choices.is_truthy() {
                    // Allow bare identifiers if they match a choice key.
                    let name = node.get("name")?;
                    let choice = choices_get(choices, &name);
                    if !choice.is_undefined() {
                        choice
                    } else {
                        self.push_diag(
                            "S001",
                            node,
                            Some(format!(
                                "Invalid choice '{}' for string parameter '{shown_def}'",
                                name.to_js_string()
                            )),
                        )?;
                        V::from_value(def_default)
                    }
                } else if node.truthy() {
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "String parameter '{shown_def}' requires a quoted string literal, got {}",
                            ntype.to_js_string()
                        )),
                    )?;
                    V::from_value(def_default)
                } else {
                    V::from_value(def_default)
                };
                Ok(Some(value))
            }
            _ => self.resolve_numeric_arg(
                spec_args,
                def,
                &def_name,
                node,
                &ntype,
                is_string_node,
                call,
                args,
                call_seed,
            ),
        }
    }

    /// The `def.type === 'member'` branch.
    fn resolve_member_arg(
        &mut self,
        call: &V,
        def: &Value,
        def_name: &V,
        node: &V,
        ntype: &V,
        is_string_node: bool,
    ) -> Result<Option<V>, JsError> {
        let def_default = def.get("default");
        if is_string_node {
            self.push_diag(
                "S001",
                node,
                Some(format!(
                    "String literal not allowed for member/enum parameter '{}'",
                    def_name.to_js_string()
                )),
            )?;
            return Ok(Some(V::from_value(def_default)));
        }
        let enum_value = if def.get("enumPath").is_truthy() {
            def.get("enumPath")
        } else {
            def.get("enum")
        };
        let prefix = normalize_member_path(enum_value);
        let mut path: Option<Vec<String>> = None;
        let mut raw_member_path: Option<Vec<String>> = None;
        let mut invalid_member_node = false;
        if node.truthy() && ntype.is_str("Member") {
            path = normalize_member_path_v(&node.get("path")?);
            raw_member_path = path.clone();
        } else if node.truthy() && (ntype.is_str("Number") || ntype.is_str("Boolean")) {
            let value = node.get("value")?;
            return Ok(Some(if ntype.is_str("Boolean") {
                V::num(if value.truthy() { 1.0 } else { 0.0 })
            } else {
                value
            }));
        } else if node.truthy()
            && ntype.is_str("Ident")
            && has_str(STATE_VALUES, &node.get("name")?)
            && !self.is_own_choice(def, &node.get("name")?)?
        {
            return Ok(Some(V::object_from(vec![(
                "fn",
                closure("(state) => state[key]"),
            )])));
        } else if node.truthy() && ntype.is_str("Ident") {
            path = Some(vec![node.get("name")?.to_js_string()]);
        } else if node.truthy() {
            invalid_member_node = true;
            self.push_diag(
                "S001",
                node,
                Some(format!(
                    "Invalid enum value for '{}' in {}()",
                    def_name.to_js_string(),
                    call.get("name")?.to_js_string()
                )),
            )?;
        }
        if path.is_none() {
            path = normalize_member_path(def_default);
        }
        let unwrap = |resolved: V| -> Result<V, JsError> {
            let mut resolved = resolved;
            if resolved.truthy() && resolved.get("type")?.is_str("Number") {
                resolved = resolved.get("value")?;
            }
            if resolved.truthy() && resolved.get("type")?.is_str("Boolean") {
                resolved = V::num(if resolved.get("value")?.truthy() {
                    1.0
                } else {
                    0.0
                });
            }
            Ok(resolved)
        };
        let mut resolved = match &path {
            Some(p) => unwrap(self.resolve_enum_strs(p)?)?,
            None => V::Undefined,
        };
        if !matches!(resolved, V::Num(_)) {
            let prefixed = apply_enum_prefix(path.as_deref().unwrap_or(&[]), prefix.as_deref());
            path = Some(prefixed);
            resolved = unwrap(self.resolve_enum_strs(path.as_deref().unwrap_or(&[]))?)?;
        }
        let resolved_from_input = matches!(resolved, V::Num(_));
        if !resolved_from_input {
            if node.truthy() && !invalid_member_node {
                if ntype.is_str("Ident") {
                    self.push_diag("S003", node, None)?;
                } else if ntype.is_str("Member") {
                    if let Some(prefix) = &prefix
                        && raw_member_path.is_some()
                        && !path_starts_with(raw_member_path.as_ref().unwrap(), Some(prefix))
                    {
                        self.push_diag(
                            "S001",
                            node,
                            Some(format!(
                                "Invalid enum value for '{}': expected path starting with '{}'",
                                def_name.to_js_string(),
                                prefix.join(".")
                            )),
                        )?;
                    } else {
                        let shown = raw_member_path
                            .as_ref()
                            .map(|p| p.join("."))
                            .unwrap_or_default();
                        self.push_diag(
                            "S001",
                            node,
                            Some(format!(
                                "Invalid enum value '{}' for '{}' in {}()",
                                shown,
                                def_name.to_js_string(),
                                call.get("name")?.to_js_string()
                            )),
                        )?;
                    }
                }
            }
            let fallback = normalize_member_path(def_default);
            let fallback_value = match &fallback {
                Some(p) => unwrap(self.resolve_enum_strs(p)?)?,
                None => V::Undefined,
            };
            resolved = if matches!(fallback_value, V::Num(_)) {
                fallback_value
            } else {
                V::num(0.0)
            };
        }
        if resolved_from_input
            && node.truthy()
            && ntype.is_str("Member")
            && let Some(p) = &path
        {
            node.set("path", strs_to_v(p))?;
        }
        Ok(Some(resolved))
    }

    /// The numeric (default) branch of the `specArgs` loop.
    #[allow(clippy::too_many_arguments)]
    fn resolve_numeric_arg(
        &mut self,
        spec_args: &[Value],
        def: &Value,
        def_name: &V,
        node: &V,
        ntype: &V,
        is_string_node: bool,
        call: &V,
        args: &V,
        call_seed: u32,
    ) -> Result<Option<V>, JsError> {
        let def_default = def.get("default");
        let (def_min, def_max) = (def.get("min"), def.get("max"));
        let shown_def = def_name.to_js_string();
        let shown_call = call.get("name")?.to_js_string();
        // Numeric types reject String nodes.
        if is_string_node {
            self.push_diag(
                "S001",
                node,
                Some(format!(
                    "String literal not allowed for numeric parameter '{shown_def}' - strings are only valid for type: \"string\" parameters"
                )),
            )?;
            return Ok(Some(V::from_value(def_default)));
        }
        let func_with_bounds = |f: V| {
            V::object_from(vec![
                ("fn", f),
                ("min", V::from_value(def_min)),
                ("max", V::from_value(def_max)),
                // _ast keeps the source text for the unparser.
                ("_ast", node.clone()),
            ])
        };
        let is_int_type = def.get("type").as_str() == Some("int");
        let min_bound = def_min.as_f64();
        let max_bound = def_max.as_f64();
        // A `Binary`/`Unary` node left unfolded by a deferred zero divisor is
        // still a constant: read the value the parser would have folded so the
        // int/numeric checks below see it as a plain number.
        let constant = const_number(node);
        let value = if node.truthy()
            && (ntype.is_str("Number") || ntype.is_str("Boolean") || constant.is_some())
        {
            let value = if ntype.is_str("Boolean") {
                V::num(if node.get("value")?.truthy() {
                    1.0
                } else {
                    0.0
                })
            } else if let Some(number) = constant {
                V::num(number)
            } else {
                node.get("value")?
            };
            let mut value = if !self.is_legacy_1x && is_int_type && matches!(value, V::Null) {
                self.push_diag(
                    "S016",
                    node,
                    Some(format!(
                        "Integer parameter '{shown_def}' in {shown_call}() requires a finite number (got {})",
                        value.to_js_string()
                    )),
                )?;
                return Ok(Some(V::from_value(def_default)));
            } else if !self.is_legacy_1x
                && is_int_type
                && let V::Num(raw) = value
            {
                match crate::discrete_int::coerce_discrete_int(raw, min_bound, max_bound) {
                    Ok(coerced) => {
                        if coerced.out_of_range {
                            self.push_diag(
                                "S002",
                                node,
                                Some(format!(
                                    "Argument out of range for '{shown_def}' in {shown_call}() (got {}, clamped to {})",
                                    V::num(coerced.rounded).to_js_string(),
                                    V::num(coerced.value).to_js_string()
                                )),
                            )?;
                        }
                        V::num(coerced.value)
                    }
                    Err(err) => {
                        let detail = match err {
                            crate::discrete_int::DiscreteIntError::NonFinite => format!(
                                "Integer parameter '{shown_def}' in {shown_call}() requires a finite number (got {})",
                                value.to_js_string()
                            ),
                            crate::discrete_int::DiscreteIntError::OutOfPrecision => format!(
                                "Integer parameter '{shown_def}' in {shown_call}() must round to an exact integer within |value| < {} (got {})",
                                crate::discrete_int::DISCRETE_INT_LIMIT as u64,
                                value.to_js_string()
                            ),
                        };
                        self.push_diag("S016", node, Some(detail))?;
                        return Ok(Some(V::from_value(def_default)));
                    }
                }
            } else {
                // Edition integers still round before clamping, without the
                // current edition's precision restriction.
                let value = match value {
                    V::Num(raw) if is_int_type && raw.is_finite() => {
                        V::num(crate::discrete_int::round_discrete_canonical(raw))
                    }
                    other => other,
                };
                let clamped = clamp(&value, def_min, def_max);
                if !clamped.strict_equals(&value) {
                    self.push_diag(
                        "S002",
                        node,
                        Some(format!(
                            "Argument out of range for '{shown_def}' in {shown_call}() (got {}, clamped to {})",
                            value.to_js_string(),
                            clamped.to_js_string()
                        )),
                    )?;
                }
                clamped
            };
            // Preserve the variable reference marker for the unparser round trip.
            let var_ref = node.get("_varRef")?;
            if var_ref.truthy() {
                value = V::object_from(vec![("_varRef", var_ref), ("value", value)]);
            }
            value
        } else if node.truthy() && ntype.is_str("Func") {
            let src = node.get("src")?;
            if compile_func(&src)? {
                let function = if is_int_type {
                    closure("(state) => evaluate(state, callSeed)")
                } else {
                    compiled_func(&src)
                };
                let value = func_with_bounds(function);
                if is_int_type {
                    value.define_hidden("_callSeed", V::num(f64::from(call_seed)));
                }
                value
            } else {
                let shown = func_snippet(&src)?;
                self.push_diag(
                    "S001",
                    node,
                    Some(format!("Invalid function for '{shown_def}': '{shown}'")),
                )?;
                V::from_value(def_default)
            }
        } else if node.truthy()
            && (ntype.is_str("Oscillator") || ntype.is_str("Midi") || ntype.is_str("Audio"))
        {
            self.compile_automation_descriptor(node, 0)?
        } else if node.truthy() && ntype.is_str("Member") {
            let path = node.get("path")?;
            let cur = self.resolve_enum(&path)?;
            match cur {
                V::Num(_) => {
                    let value = clamp(&cur, def_min, def_max);
                    if !value.strict_equals(&cur) {
                        self.push_diag(
                            "S002",
                            node,
                            Some(format!(
                                "Argument out of range for '{shown_def}' in {shown_call}() (got {}, clamped to {})",
                                cur.to_js_string(),
                                value.to_js_string()
                            )),
                        )?;
                    }
                    value
                }
                V::Bool(b) => {
                    let num = V::num(if b { 1.0 } else { 0.0 });
                    let value = clamp(&num, def_min, def_max);
                    if !value.strict_equals(&num) {
                        self.push_diag(
                            "S002",
                            node,
                            Some(format!(
                                "Argument out of range for '{shown_def}' in {shown_call}() (got {}, clamped to {})",
                                num.to_js_string(),
                                value.to_js_string()
                            )),
                        )?;
                    }
                    value
                }
                _ => {
                    // node?.path?.join('.') || node?.name || 'unknown'
                    let mut shown = optional_join(&path, "node?.path", ".")?;
                    if !shown.truthy() {
                        shown = node.get("name")?;
                    }
                    let shown = if shown.truthy() {
                        shown.to_js_string()
                    } else {
                        "unknown".to_owned()
                    };
                    self.push_diag(
                        "S001",
                        node,
                        Some(format!(
                            "Cannot resolve enum value for '{shown_def}': '{shown}'"
                        )),
                    )?;
                    V::from_value(def_default)
                }
            }
        } else if node.truthy()
            && ntype.is_str("Ident")
            && has_str(STATE_VALUES, &node.get("name")?)
            && !self.is_own_choice(def, &node.get("name")?)?
        {
            let is_int_seed = is_int_type && node.get("name")?.is_str("seed");
            let function = if is_int_seed {
                closure("(state) => state.seed ?? callSeed")
            } else {
                closure("(state) => state[key]")
            };
            let value = V::object_from(vec![
                ("fn", function),
                ("min", V::from_value(def_min)),
                ("max", V::from_value(def_max)),
                ("_ast", node.clone()),
            ]);
            if is_int_seed {
                value.define_hidden("_callSeed", V::num(f64::from(call_seed)));
            }
            value
        } else if node.truthy() && ntype.is_str("Ident") && def.get("enum").is_truthy() {
            // Try to resolve the bare identifier within the param's enum path.
            let prefix = normalize_member_path(def.get("enum"));
            let name = node.get("name")?.to_js_string();
            let path: Vec<String> = match prefix {
                Some(mut p) => {
                    p.push(name);
                    p
                }
                None => vec![name],
            };
            let resolved = self.resolve_enum_strs(&path)?;
            if matches!(resolved, V::Num(_)) {
                clamp(&resolved, def_min, def_max)
            } else if resolved.truthy() && resolved.get("type")?.is_str("Number") {
                clamp(&resolved.get("value")?, def_min, def_max)
            } else {
                self.push_diag("S003", node, None)?;
                V::from_value(def_default)
            }
        } else if node.truthy() && ntype.is_str("Ident") && def.get("choices").is_truthy() {
            // Try to resolve the bare identifier against inline choices.
            let choice = choices_get(def.get("choices"), &node.get("name")?);
            if matches!(choice, V::Num(_)) {
                clamp(&choice, def_min, def_max)
            } else {
                self.push_diag("S003", node, None)?;
                V::from_value(def_default)
            }
        } else {
            if node.truthy() && ntype.is_str("Ident") && !has_str(STATE_VALUES, &node.get("name")?)
            {
                self.push_diag("S003", node, None)?;
            } else if node.truthy() && ntype.truthy() && !ntype.is_str("Ident") {
                self.push_diag(
                    "S002",
                    node,
                    Some(format!(
                        "Argument out of range for '{shown_def}' in {shown_call}()"
                    )),
                )?;
            }
            let default_from = def.get("defaultFrom");
            if default_from.is_truthy() {
                // Look up the referenced arg by its DSL name (def.name).
                let reference = spec_args
                    .iter()
                    .find(|d| values_strict_equal(d.get("name"), default_from));
                let ref_key = match reference {
                    Some(r) => crate::js::value_to_property_key(r.get("name")),
                    None => crate::js::value_to_property_key(default_from),
                };
                let current = args.get(&ref_key)?;
                if !current.is_undefined() {
                    current
                } else {
                    V::from_value(def_default)
                }
            } else {
                V::from_value(def_default)
            }
        };
        Ok(Some(value))
    }

    // -------------------------------------------------------- blocks

    /// `compileBlock(body)`.
    fn compile_block(&mut self, body: &V) -> Result<V, JsError> {
        let mut result = Vec::new();
        let items = if body.truthy() {
            iterate(body, Some("(body || [])"))?
        } else {
            Vec::new()
        };
        // A `let` inside a block applies to the rest of that block only, so a
        // block cannot change how statements outside it compile.
        let mut shadowed: Vec<(String, Option<V>, bool)> = Vec::new();
        for s in items {
            if s.get("type")?.is_str("VarAssign") {
                let name = s.get("name")?.to_js_string();
                if !shadowed.iter().any(|(n, _, _)| *n == name) {
                    let previous = self.symbols.get(&name).cloned();
                    let random = self.random_lets.contains(&name);
                    shadowed.push((name, previous, random));
                }
                self.declare_var(&s)?;
                // Kept as the parser node, like the top-level `vars` entries
                result.push(s);
                continue;
            }
            let compiled = self.compile_stmt(&s)?;
            if compiled.truthy() {
                result.push(compiled);
            }
        }
        for (name, previous, random) in shadowed {
            if random {
                self.random_lets.insert(name.clone());
            } else {
                self.random_lets.remove(&name);
            }
            match previous {
                Some(value) => {
                    self.symbols.insert(name, value);
                }
                None => {
                    self.symbols.remove(&name);
                }
            }
        }
        Ok(V::array_from(result))
    }

    /// `withSource(plan, stmt)`: control-flow plans keep their parser
    /// statement as a non-enumerable `source`, so the unparser can write
    /// conditions and return values as written. The public compiled plan
    /// shape is unchanged.
    fn with_source(plan: V, stmt: &V) -> V {
        plan.define_hidden("source", stmt.clone());
        plan
    }

    fn branch_condition(
        &mut self,
        condition: &V,
        scope: &str,
        branch: usize,
    ) -> Result<V, JsError> {
        self.report_reads_before_let(condition)?;
        if !contains_random(condition) {
            return self.eval_condition(condition);
        }
        let value = self.substitute(&clone(condition), &[])?;
        let resolved = self.resolve_random_at(
            &value,
            &format!("{scope}/cond{branch}"),
            self.scope_seed(),
            false,
            false,
        )?;
        if resolved.is_undefined() {
            return Ok(V::Bool(false));
        }
        self.eval_condition(&resolved)
    }

    fn compile_if_branch(
        &mut self,
        scope: String,
        body: &V,
        reachable: bool,
    ) -> Result<V, JsError> {
        let before = self.compile_decisions.len();
        self.key_scope.push(scope);
        let branch = self.compile_block(body);
        self.key_scope.pop();
        if !reachable {
            self.compile_decisions.truncate(before);
        }
        branch
    }

    /// `compileStmt(stmt)`.
    fn compile_stmt(&mut self, stmt: &V) -> Result<V, JsError> {
        let ty = stmt.get("type")?;
        if ty.is_str("MaybeStmt") {
            let body = self.compile_maybe(stmt, Self::compile_block)?;
            return Ok(Self::with_source(
                V::object_from(vec![
                    ("type", V::str("Branch")),
                    ("cond", V::Bool(body.is_some())),
                    ("then", body.unwrap_or_else(|| V::array_from(Vec::new()))),
                    ("elif", V::array_from(Vec::new())),
                    ("else", V::array_from(Vec::new())),
                ]),
                stmt,
            ));
        }
        if ty.is_str("IfStmt") {
            self.if_count += 1;
            let if_id = format!("if_{}", self.if_count);
            let cond = self.branch_condition(&stmt.get("condition")?, &if_id, 0)?;
            let path = Self::join_key(&self.key_scope.join("/"), &if_id);
            let decision = |cond: &V| match cond {
                V::Bool(_) => cond.clone(),
                _ => V::str("dynamic"),
            };
            let mut entry = vec![V::str("if"), V::str(&path), decision(&cond)];
            let index = self.compile_decisions.len();
            self.compile_decisions.push(V::Null);
            let mut taken = matches!(cond, V::Bool(true));
            let then_branch = self.compile_if_branch(
                format!("{if_id}/b0"),
                &stmt.get("then")?,
                !matches!(cond, V::Bool(false)),
            )?;
            let mut elif = Vec::new();
            let elifs = stmt.get("elif")?;
            let elifs = if elifs.truthy() {
                iterate(&elifs, None)?
            } else {
                Vec::new()
            };
            let mut branch_index = 1usize;
            for e in elifs {
                let cond = self.branch_condition(&e.get("condition")?, &if_id, branch_index)?;
                if !taken {
                    entry.push(decision(&cond));
                }
                let then = self.compile_if_branch(
                    format!("{if_id}/b{branch_index}"),
                    &e.get("then")?,
                    !taken && !matches!(cond, V::Bool(false)),
                )?;
                taken |= matches!(cond, V::Bool(true));
                branch_index += 1;
                elif.push(V::object_from(vec![("cond", cond), ("then", then)]));
            }
            let else_branch = self.compile_if_branch(
                format!("{if_id}/b{branch_index}"),
                &stmt.get("else")?,
                !taken,
            )?;
            self.compile_decisions[index] = V::array_from(entry);
            return Ok(Self::with_source(
                V::object_from(vec![
                    ("type", V::str("Branch")),
                    ("cond", cond),
                    ("then", then_branch),
                    ("elif", V::array_from(elif)),
                    ("else", else_branch),
                ]),
                stmt,
            ));
        }
        if ty.is_str("Break") {
            return Ok(Self::with_source(
                V::object_from(vec![("type", V::str("Break"))]),
                stmt,
            ));
        }
        if ty.is_str("Continue") {
            return Ok(Self::with_source(
                V::object_from(vec![("type", V::str("Continue"))]),
                stmt,
            ));
        }
        if ty.is_str("Return") {
            let node = V::object_from(vec![("type", V::str("Return"))]);
            let value = stmt.get("value")?;
            if value.truthy() {
                self.report_reads_before_let(&value)?;
                let evaluated = self.eval_expr(&value)?;
                node.set("value", evaluated)?;
            }
            return Ok(Self::with_source(node, stmt));
        }
        let chain = stmt.get_opt("chain");
        if chain.get_opt("length").strict_equals(&V::num(1.0))
            && chain.get_opt("0").get_opt("type").is_str("Use")
            && !stmt.get_opt("write").truthy()
            && !stmt.get_opt("write3d").truthy()
        {
            let usage = chain.get("0")?;
            let mut body = Vec::new();
            self.with_part(&usage, |this, part, item| {
                let ty = item.get_opt("type");
                if ty.is_str("MaybeStmt")
                    || ty.is_str("IfStmt")
                    || item.get_opt("write").truthy()
                    || item.get_opt("write3d").truthy()
                {
                    let plan = this.compile_stmt(item)?;
                    if plan.truthy() {
                        body.push(plan);
                    }
                } else {
                    this.push_diag(
                        "S005",
                        &usage,
                        Some(format!(
                            "part '{part}' continues a chain; use it in a chain"
                        )),
                    )?;
                }
                Ok(())
            })?;
            return Ok(Self::with_source(
                V::object_from(vec![
                    ("type", V::str("Branch")),
                    ("cond", V::Bool(true)),
                    ("then", V::array_from(body)),
                    ("elif", V::array_from(vec![])),
                    ("else", V::array_from(vec![])),
                ]),
                stmt,
            ));
        }
        self.compile_chain_statement(stmt)
    }

    /// The body of `validate(ast)`.
    fn validate(&mut self, ast: &V) -> Result<V, JsError> {
        let mut plans = Vec::new();
        let render_node = ast.get("render")?;
        let render = if render_node.truthy() {
            render_node.get("name")?
        } else {
            V::Null
        };

        let namespace = ast.get("namespace")?;
        self.program_search_order = namespace.get_opt("searchOrder");
        let search_order = self.program_search_order.clone();
        if !search_order.truthy() || search_order.get("length")?.strict_equals(&V::num(0.0)) {
            return Err(JsError::error(
                "Missing required 'search' directive. Every program must start with 'search <namespace>, ...' to specify namespace search order.",
            ));
        }

        let parts = ast.get("parts")?;
        self.register_parts(&parts)?;
        let vars = ast.get("vars")?;
        // Top-level lets are declared in statement order (see the plan loop).
        if vars.is_array() {
            self.top_level_vars = iterate(&vars, Some("ast.vars"))?;
        }
        self.next_var = 0;

        // Statements compile in order. Each one sees the lets written before
        // it, and the latest assignment of a name wins. Lets that come after
        // the last statement are still declared, so their own checks run.
        let stmts = ast.get("plans")?;
        let stmts = if stmts.truthy() {
            iterate(&stmts, None)?
        } else {
            Vec::new()
        };
        for (index, stmt) in stmts.iter().enumerate() {
            self.parts.statement = index;
            self.declare_vars_before(index as f64)?;
            let compiled = self.compile_stmt(stmt)?;
            if compiled.truthy() {
                plans.push(compiled);
            }
        }
        self.declare_vars_before(f64::INFINITY)?;
        self.settle_element_ids(&plans)?;
        for plan in &plans {
            drop_marks(plan);
        }

        // Include original variable declarations for unparsing.
        let vars = if vars.truthy() {
            vars
        } else {
            V::array_from(Vec::new())
        };
        // Include the search order for transform operations.
        let search_namespaces = search_order;
        // A hidden per-plan stamp: the plan's index in `planOrder`. Hosts edit
        // chains in place and the stamp survives those edits, so the
        // unparser's planOrder scan can recognize a plan the way the
        // reference's object identity does.
        for (i, plan) in plans.iter_mut().enumerate() {
            plan.define_hidden("planRef", V::Num(i as f64));
        }
        let plan_order = V::array_from(plans.clone());
        let result = V::object_from(vec![
            ("plans", V::array_from(plans)),
            (
                "diagnostics",
                V::array_from(std::mem::take(&mut self.diagnostics)),
            ),
            ("render", render),
            ("vars", vars),
            ("searchNamespaces", search_namespaces),
        ]);
        // Preserve optional `seed`, `gamut`, `migration`, and `shaders` directives from the AST.
        if parts.truthy() {
            result.set("parts", parts)?;
        }
        if self.has_seed_directive {
            result.set("seed", V::num(f64::from(self.program_seed)))?;
        }
        let gamut_node = ast.get("gamut")?;
        if gamut_node.truthy() {
            result.set("gamut", gamut_node.get("value")?)?;
        }
        let migration_node = ast.get("migration")?;
        if migration_node.truthy() {
            result.set("migration", migration_node.get("value")?)?;
        }
        let shaders_node = ast.get("shaders")?;
        if shaders_node.truthy() {
            let shaders_val = shaders_node.get("value")?;
            if shaders_val.truthy() {
                result.set("shaders", shaders_val)?;
            }
        }
        if self.draws {
            result.set("draws", V::Bool(true))?;
        }
        // Preserve trailing comments from the program.
        let trailing = ast.get("trailingComments")?;
        if trailing.truthy() {
            result.set("trailingComments", trailing)?;
        }
        let directive_comments = ast.get("directiveComments")?;
        if directive_comments.truthy() {
            result.define_hidden("directiveComments", directive_comments);
        }
        let render_comments = render_node.get_opt("leadingComments");
        if render_comments.truthy() {
            result.define_hidden("renderComments", render_comments);
        }
        // The plans in source order. A let's `planIndex` points into this
        // list, so the unparser can keep statement order after hosts remove
        // plans.
        result.define_hidden("planOrder", plan_order);
        result.define_hidden(
            "compileDecisions",
            V::array_from(std::mem::take(&mut self.compile_decisions)),
        );
        Ok(result)
    }
}

/// `clone(node)`: `JSON.parse(JSON.stringify(node))` for objects, except that
/// a negative zero keeps its sign.
fn clone(node: &V) -> V {
    if node.truthy() && node.type_of() == "object" {
        let copy = node.json_clone();
        with_negative_zeros(node, &copy);
        copy
    } else {
        node.clone()
    }
}

/// `withNegativeZeros(source, copy)`: JSON writes a negative zero as 0. Put
/// the sign back wherever the source held one, so the JSON copy differs from
/// the source in nothing else.
fn with_negative_zeros(source: &V, copy: &V) {
    fn is_negative_zero(v: &V) -> bool {
        matches!(v, V::Num(n) if *n == 0.0 && n.is_sign_negative())
    }
    match (source, copy) {
        (V::Obj(src), V::Obj(dst)) => {
            // `typeof source.toJSON === 'function'`: the copy is the round
            // trip of the serialization `toJSON` produces, so its zeros stand.
            if matches!(src.borrow().get("toJSON"), Some(V::Func(_))) {
                return;
            }
            // `Object.keys(source)`: the enumerable own properties.
            for (key, source_value) in src.borrow().entries() {
                if !dst.borrow().contains(&key) {
                    continue;
                }
                if is_negative_zero(&source_value) {
                    dst.borrow_mut().insert(&key, V::Num(-0.0));
                    continue;
                }
                let dst_value = dst.borrow().get(&key).cloned();
                if let Some(dst_value) = dst_value {
                    with_negative_zeros(&source_value, &dst_value);
                }
            }
        }
        (V::Arr(src), V::Arr(dst)) => {
            let src = src.borrow();
            for (i, source_value) in src.iter().enumerate() {
                let dst_value = dst.borrow().get(i).cloned();
                let Some(dst_value) = dst_value else {
                    continue;
                };
                if is_negative_zero(source_value) {
                    dst.borrow_mut()[i] = V::Num(-0.0);
                    continue;
                }
                with_negative_zeros(source_value, &dst_value);
            }
        }
        _ => {}
    }
}

/// `{ type: 'Ident', name }` for a parameter default.
fn ident_node(name: &Value) -> V {
    V::object_from(vec![
        ("type", V::str("Ident")),
        ("name", V::from_value(name)),
    ])
}

/// `node.src?.slice(0, 50) || 'unknown'`.
fn func_snippet(src: &V) -> Result<String, JsError> {
    optional_src_snippet(src, "node.src")
}

/// `` `${<expr>?.slice(0, 50) || 'unknown'}` ``.
fn optional_src_snippet(src: &V, expr: &str) -> Result<String, JsError> {
    if src.is_nullish() {
        return Ok("unknown".to_owned());
    }
    let head = src.slice(&format!("{expr}?"), Some(50))?;
    Ok(if head.truthy() {
        head.to_js_string()
    } else {
        "unknown".to_owned()
    })
}

/// `a === b` for registry values.
fn values_strict_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Undefined, Value::Undefined) | (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_clone_keeps_negative_zeros_from_the_source() {
        // `clone` is the JSON round trip except that a negative zero keeps its
        // sign: an object field, a nested object field and an array element
        // all restore -0, while other values keep the round trip.
        let source = V::object_from(vec![
            ("value", V::Num(-0.0)),
            ("nested", V::object_from(vec![("value", V::Num(-0.0))])),
            (
                "array",
                V::array_from(vec![
                    V::Null,
                    V::Num(f64::NAN),
                    V::Num(f64::NEG_INFINITY),
                    V::Num(-0.0),
                    V::Num(0.0),
                ]),
            ),
        ]);
        let copy = clone(&source);
        let V::Obj(obj) = &copy else {
            panic!("clone of an object is an object")
        };
        let negative_zero = |v: &V| matches!(v, V::Num(n) if *n == 0.0 && n.is_sign_negative());
        let positive_zero = |v: &V| matches!(v, V::Num(n) if *n == 0.0 && !n.is_sign_negative());
        assert!(
            obj.borrow()
                .get("value")
                .map(negative_zero)
                .unwrap_or(false)
        );
        let V::Obj(nested) = obj.borrow().get("nested").cloned().unwrap() else {
            panic!("nested object copy")
        };
        assert!(
            nested
                .borrow()
                .get("value")
                .map(negative_zero)
                .unwrap_or(false)
        );
        let V::Arr(array) = obj.borrow().get("array").cloned().unwrap() else {
            panic!("array copy")
        };
        let array = array.borrow();
        // The JSON round trip: null stays null, NaN and -Infinity become null.
        assert!(matches!(array[0], V::Null));
        assert!(matches!(array[1], V::Null));
        assert!(matches!(array[2], V::Null));
        assert!(negative_zero(&array[3]));
        assert!(positive_zero(&array[4]));
    }

    /// The compiled graph pass for `filter.blur`, if the source produced one.
    fn mixed_args_blur_pass(graph: &V) -> Option<V> {
        graph
            .get_opt("passes")
            .elements()
            .unwrap_or_default()
            .into_iter()
            .find(|pass| pass.get_opt("effectKey").as_str() == Some("filter.blur"))
    }

    /// `uniforms` of the `blur` pass compiled from `body`, as `(radiusX, radiusY)`.
    fn mixed_args_blur_radii(body: &str) -> (f64, f64) {
        let src = format!("search synth, filter\n{body}\nrender(o0)\n");
        let reg = Registry::with_catalog();
        let graph = crate::compiler::compile_graph(&src, &reg, &Default::default())
            .unwrap_or_else(|err| panic!("compile failed for {src:?}: {err}"));
        let graph = V::from_value(&graph);
        let pass = mixed_args_blur_pass(&graph)
            .unwrap_or_else(|| panic!("no filter.blur pass for {src:?}"));
        let uniforms = pass.get_opt("uniforms");
        (
            uniforms.get_opt("radiusX").to_number(),
            uniforms.get_opt("radiusY").to_number(),
        )
    }

    #[test]
    fn mixed_positional_keyword_args_bind_sequentially_after_a_dot() {
        // Non-vacuity: the held head alone leaves radiusY at its default 5.
        assert_eq!(
            mixed_args_blur_radii("let b = blur(2)\nnoise().b().write(o0)"),
            (2.0, 5.0)
        );
        // The held positional fills radiusX; the call positional takes radiusY.
        assert_eq!(
            mixed_args_blur_radii("let b = blur(2)\nnoise().b(3).write(o0)"),
            (2.0, 3.0)
        );
    }

    #[test]
    fn mixed_positional_keyword_args_keep_a_default_when_nothing_is_held() {
        assert_eq!(
            mixed_args_blur_radii("let b = blur()\nnoise().b().write(o0)"),
            (5.0, 5.0)
        );
        assert_eq!(
            mixed_args_blur_radii("let b = blur()\nnoise().b(radiusX: 6, radiusY: 8).write(o0)"),
            (6.0, 8.0)
        );
    }

    #[test]
    fn mixed_positional_keyword_args_let_bound_positional_lands_on_a_held_keyword_slot() {
        // `let` merge sets positionalsByIndex, so a call positional binds by
        // parameter index and a slot already held by a keyword binds to nothing
        // with no diagnostic.
        assert_eq!(
            mixed_args_blur_radii("let b = blur(radiusX: 2)\nnoise().b(3).write(o0)"),
            (2.0, 5.0)
        );
        assert!(diag_codes("let b = blur(radiusX: 2)\nnoise().b(3).write(o0)").is_empty());
        // A held radiusY leaves index 0 free, so the positional fills radiusX.
        assert_eq!(
            mixed_args_blur_radii("let b = blur(radiusY: 4)\nnoise().b(3).write(o0)"),
            (3.0, 4.0)
        );
        assert!(diag_codes("let b = blur(radiusY: 4)\nnoise().b(3).write(o0)").is_empty());
        // Both slots held: the positional binds to nothing, still no diagnostic.
        assert_eq!(
            mixed_args_blur_radii("let b = blur(radiusX: 2, radiusY: 4)\nnoise().b(3).write(o0)"),
            (2.0, 4.0)
        );
        assert!(
            diag_codes("let b = blur(radiusX: 2, radiusY: 4)\nnoise().b(3).write(o0)").is_empty()
        );
    }

    #[test]
    fn mixed_positional_keyword_args_call_positional_past_the_spec_is_s009() {
        // Positionals bound by index consume no slot they do not occupy, so a
        // third positional is past the two-parameter spec.
        assert_eq!(
            diag_codes("let b = blur(radiusX: 2)\nnoise().b(3, 4, 5).write(o0)"),
            vec!["S009@3".to_owned()]
        );
    }

    #[test]
    fn mixed_positional_keyword_args_let_a_call_keyword_override_a_held_slot() {
        // The call keyword replaces the held positional and keeps radiusY at 4.
        assert_eq!(
            mixed_args_blur_radii("let b = blur(2, 4)\nnoise().b(radiusX: 9).write(o0)"),
            (9.0, 4.0)
        );
        assert_eq!(
            mixed_args_blur_radii("let b = blur(2)\nnoise().b(radiusY: 7).write(o0)"),
            (2.0, 7.0)
        );
    }

    #[test]
    fn mixed_positional_keyword_args_accept_a_directive_beside_a_positional() {
        // `_id:` is not an effect parameter, so it does not consume radiusY.
        assert_eq!(
            mixed_args_blur_radii("let b = blur(2)\nnoise().b(3, _id: \"z\").write(o0)"),
            (2.0, 3.0)
        );
    }

    #[test]
    fn mixed_positional_args_at_one_call_site_are_a_syntax_error() {
        let reg = Registry::with_catalog();
        let err = crate::compile(
            "search synth, filter\nnoise().blur(3, radiusX: 9).write(o0)\nrender(o0)",
            &reg,
        )
        .err()
        .unwrap_or_else(|| panic!("mixed args at one call site compiled"));
        assert!(
            err.to_string()
                .contains("Cannot mix positional and keyword arguments"),
            "{err}"
        );
    }

    #[test]
    fn mixed_positional_keyword_args_reject_an_unknown_parameter() {
        let reg = Registry::with_catalog();
        for src in [
            "search synth\nnoise(bogus: 2).write(o0)\nrender(o0)",
            "search synth, filter\nnoise().blur(bogus: 2).write(o0)\nrender(o0)",
        ] {
            let err = crate::compiler::compile_graph(src, &reg, &Default::default())
                .err()
                .unwrap_or_else(|| panic!("{src:?} compiled without an error"));
            assert!(
                err.to_string().contains("Unknown argument 'bogus'"),
                "{src:?}: {err}"
            );
        }
    }

    /// The validator diagnostic for an unknown keyword is `S001` at the
    /// offending keyword's value, with the effect name in the message.
    #[test]
    fn unknown_keyword_reports_s001_at_the_argument() {
        let reg = Registry::with_catalog();
        let src = "search synth\nnoise(bogus: 2).write(o0)\nrender(o0)";
        let value = match crate::compile(src, &reg) {
            Ok(value) | Err(crate::JsError::Thrown(value)) => value,
            Err(err) => panic!("compile failed: {err:?}"),
        };
        let diags = value
            .get("diagnostics")
            .as_array()
            .cloned()
            .unwrap_or_default();
        let found = diags.iter().find(|d| {
            d.get("code").as_str() == Some("S001")
                && d.get("message")
                    .as_str()
                    .is_some_and(|m| m == "Unknown argument 'bogus' for noise()")
        });
        let diag = found.unwrap_or_else(|| panic!("no S001 for a bogus keyword: {value:?}"));
        assert_eq!(diag.get("location").get("line").as_f64(), Some(2.0));
        assert_eq!(diag.get("location").get("column").as_f64(), Some(14.0));
    }

    /// A positional after a keyword is a parser `P007`, not a validator
    /// diagnostic: the compiled program is a `{diagnostics}` error object.
    #[test]
    fn positional_after_keyword_is_the_parser_p007() {
        let reg = Registry::with_catalog();
        let src = "search synth\nnoise(seed: 2, 4).write(o0)\nrender(o0)";
        let err = crate::compiler::compile_graph(src, &reg, &Default::default())
            .err()
            .unwrap_or_else(|| panic!("positional after keyword compiled"));
        assert!(
            err.to_string()
                .contains("Cannot mix positional and keyword arguments at line 2 col 16"),
            "{err}"
        );
    }

    // ------------------------------------------------- audio()/midi() names

    /// `CODE@line` for every diagnostic of `body`, in order. A program the
    /// frontend rejects outright hands back `{code, diagnostics}` instead of a
    /// validated program, and those diagnostics count too.
    fn diag_codes(body: &str) -> Vec<String> {
        let reg = Registry::with_catalog();
        let src = format!("search synth, filter, mixer\n{body}\nrender(o0)\n");
        let rendered = |value: &Value| -> Vec<String> {
            value
                .get("diagnostics")
                .as_array()
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|d| {
                    let line = d.get("location").get("line").as_f64().unwrap_or(-1.0);
                    format!("{}@{line}", d.get("code").as_str().unwrap_or("?"))
                })
                .collect()
        };
        match crate::compile(&src, &reg) {
            Ok(value) | Err(crate::JsError::Thrown(value)) => rendered(&value),
            Err(err) => panic!("compile failed for:\n{src}\n{err:?}"),
        }
    }

    /// The `octaves` uniform of the first pass of `body`: `audio()`/`midi()`
    /// collapse into it, with the resolved `band`/`mode` beside the `_ast`.
    fn octaves_uniform(body: &str) -> Value {
        let reg = Registry::with_catalog();
        let src = format!("search synth, filter, mixer\n{body}\nrender(o0)\n");
        crate::compiler::compile_graph(&src, &reg, &Default::default())
            .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err:?}"))
            .get("passes")
            .at(0)
            .get("uniforms")
            .get("octaves")
            .clone()
    }

    #[test]
    fn audio_band_keyword_is_shadowed_by_a_let() {
        // A bare `low`/`mid`/`high` is the band keyword: 0, 1, 2.
        for (body, band) in [
            ("noise(octaves: audio(low)).write(o0)", 0.0),
            ("noise(octaves: audio(mid)).write(o0)", 1.0),
            ("noise(octaves: audio(high)).write(o0)", 2.0),
        ] {
            assert_eq!(
                octaves_uniform(body).get("band").as_f64(),
                Some(band),
                "{body}"
            );
            assert_eq!(diag_codes(body), Vec::<String>::new(), "{body}");
        }
        // A `let` rebinds the name: the reference resolves to the variable.
        let mid = octaves_uniform("let mid = 4\nnoise(octaves: audio(mid)).write(o0)");
        assert_eq!(mid.get("band").as_f64(), Some(4.0));
        assert_eq!(
            mid.get("_ast").get("band").get("_varRef").as_str(),
            Some("mid")
        );
        // The binding wins over the keyword, and the band range check sees it.
        assert_eq!(
            diag_codes("let low = 9\nnoise(octaves: audio(low)).write(o0)"),
            ["S002@2"]
        );
        assert_eq!(
            diag_codes("let high = 9\nnoise(octaves: audio(high)).write(o0)"),
            ["S002@2"]
        );
        // The explicit `band:` keyword is shadowed the same way.
        assert_eq!(
            diag_codes("let band = 9\nnoise(octaves: audio(band: band)).write(o0)"),
            ["S002@2"]
        );
        let band = octaves_uniform("let band = 2\nnoise(octaves: audio(band: band)).write(o0)");
        assert_eq!(band.get("band").as_f64(), Some(2.0));
        assert_eq!(
            band.get("_ast").get("band").get("_varRef").as_str(),
            Some("band")
        );
        // A later `let` does not reach back: reading it first is S003.
        assert_eq!(
            diag_codes("noise(octaves: audio(low)).write(o0)\nlet low = 1"),
            ["S003@2"]
        );
    }

    #[test]
    fn midi_mode_keyword_is_shadowed_by_a_let() {
        // `note` and `channel` are no midiMode members, so bare they are S002
        // with no location; `velocity` is a member (mode 4).
        assert_eq!(
            diag_codes("noise(octaves: midi(1, note)).write(o0)"),
            ["S002@-1"]
        );
        assert_eq!(
            diag_codes("noise(octaves: midi(1, channel)).write(o0)"),
            ["S002@-1"]
        );
        assert_eq!(
            diag_codes("noise(octaves: midi(1, velocity)).write(o0)"),
            Vec::<String>::new()
        );
        // A `let` rebinds the name and the mode range check sees the variable.
        let note = octaves_uniform("let note = 2\nnoise(octaves: midi(1, note)).write(o0)");
        assert_eq!(note.get("mode").as_f64(), Some(2.0));
        assert_eq!(
            note.get("_ast").get("mode").get("_varRef").as_str(),
            Some("note")
        );
        assert_eq!(
            diag_codes("let note = 11\nnoise(octaves: midi(1, note)).write(o0)"),
            ["S002@2"]
        );
        assert_eq!(
            diag_codes("let velocity = 3\nnoise(octaves: midi(1, velocity)).write(o0)"),
            Vec::<String>::new()
        );
        // The explicit `channel:` keyword resolves the variable, and the mode
        // keeps its `velocity` default.
        let channel =
            octaves_uniform("let channel = 2\nnoise(octaves: midi(channel: channel)).write(o0)");
        assert_eq!(channel.get("channel").as_f64(), Some(2.0));
        assert_eq!(
            channel.get("_ast").get("channel").get("_varRef").as_str(),
            Some("channel")
        );
        assert_eq!(channel.get("mode").as_f64(), Some(4.0));
        assert_eq!(
            diag_codes("let channel = 2\nnoise(octaves: midi(channel: channel)).write(o0)"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn random_in_seed_reports_s013() {
        // `_seed` takes a literal only: a random call there is S013, reported on
        // the statement.
        for seed in ["randInt(1, 5)", "rand()", "chance(0.5)"] {
            assert_eq!(
                diag_codes(&format!(
                    "part p {{.invert()}}\nnoise().use(p, _seed: {seed}).write(o0)"
                )),
                ["S013@3"],
                "{seed}"
            );
            assert_eq!(
                diag_codes(&format!("noise(_seed: {seed}).write(o0)")),
                ["S013@2"],
                "{seed}"
            );
        }
        // A non-literal name is S012, and a literal is accepted.
        assert_eq!(
            diag_codes("part p {.invert()}\nlet s = 3\nnoise().use(p, _seed: s).write(o0)"),
            ["S012@4"]
        );
        assert_eq!(
            diag_codes("part p {.invert()}\nnoise().use(p, _seed: 3).write(o0)"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn missing_search_directive_throws() {
        let reg = Registry::new();
        let ast = Value::from_json(r#"{"type":"Program","plans":[],"render":null}"#).unwrap();
        let err = validate(&ast, &reg).unwrap_err();
        assert!(
            err.to_string()
                .contains("Missing required 'search' directive")
        );
    }

    /// `(code, identifier, message)` per diagnostic of `src`, in emitted order.
    fn alias_cycle_diagnostics(src: &str) -> Vec<(String, String, String)> {
        let reg = Registry::with_catalog();
        let program = crate::compile(src, &reg).expect("a program carrying diagnostics");
        program
            .get("diagnostics")
            .as_array()
            .map(|list| list.to_vec())
            .unwrap_or_default()
            .iter()
            .map(|d| {
                (
                    d.get("code").as_str().unwrap_or_default().to_owned(),
                    d.get("identifier").as_str().unwrap_or_default().to_owned(),
                    d.get("message").as_str().unwrap_or_default().to_owned(),
                )
            })
            .collect()
    }

    #[test]
    fn bare_alias_cycle_is_reported_on_the_first_closing_declaration() {
        // `let a = noise` binds the bare name `noise`, so `let noise = a` closes
        // the cycle at that declaration, not at the `noise()` call site.
        let src = "search synth, mixer\nseed 7\n\
                   let a = noise\nlet noise = a\nnoise().write(o0)\nrender(o0)\n";
        let found = alias_cycle_diagnostics(src);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].0, "S001");
        assert_eq!(found[0].1, "noise");
        assert_eq!(found[0].2, "Automation cycle detected: noise -> a -> noise");
        // The diagnostic is keyed on the `Ident` node, which carries no `loc`.
        let reg = Registry::with_catalog();
        let program = crate::compile(src, &reg).expect("a program carrying diagnostics");
        let list = program
            .get("diagnostics")
            .as_array()
            .expect("diagnostics")
            .to_vec();
        assert!(list[0].get("location").is_nullish(), "{:?}", list[0]);
        // Declaration-time, not call-site: dropping the `noise()` call leaves
        // the same single diagnostic on the same closing declaration.
        let decls_only = "search synth, mixer\nseed 7\nlet a = noise\nlet noise = a\nrender(o0)\n";
        assert_eq!(alias_cycle_diagnostics(decls_only), found);
        // Refused at validation: nothing downstream expands.
        assert!(
            crate::compiler::compile_graph(src, &reg, &Default::default()).is_err(),
            "a refused program must not expand"
        );

        // Control: rebinding `b` to a copy of itself through `c` adds no cycle;
        // every declaration resolves to one `synth.noise` partial.
        let rebind = "search synth, mixer\nseed 7\n\
                      let b = noise\nlet c = b\nlet b = c\nb().write(o0)\nrender(o0)\n";
        assert_eq!(alias_cycle_diagnostics(rebind), Vec::new());
        let graph = crate::compiler::compile_graph(rebind, &reg, &Default::default())
            .unwrap_or_else(|err| panic!("expansion failed for {rebind:?}: {err}"));
        let noise_passes = graph
            .get("passes")
            .as_array()
            .map(|list| list.to_vec())
            .unwrap_or_default()
            .iter()
            .filter(|pass| pass.get("effectKey").as_str() == Some("synth.noise"))
            .count();
        assert_eq!(noise_passes, 1, "{graph:?}");
    }
}

#[cfg(test)]
mod nonfinite_inline_array_tests {
    use super::*;
    use crate::compile;

    fn compiled_json(body: &str) -> Value {
        let src = format!("search synth, render\n{body}");
        compile(&src, &Registry::with_catalog())
            .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"))
    }

    fn diagnostics(value: &Value) -> Vec<Value> {
        value
            .get("diagnostics")
            .as_array()
            .expect("diagnostics")
            .to_vec()
    }

    fn args_of<'a>(value: &'a Value, op: &str) -> &'a Value {
        value
            .get("plans")
            .at(0)
            .get("chain")
            .as_array()
            .expect("chain")
            .iter()
            .find(|step| step.get("op").as_str() == Some(op))
            .unwrap_or_else(|| panic!("a {op} step"))
            .get("args")
    }

    fn assert_nonfinite_falls_back(body: &str, op: &str, key: &str, got: &str, want: &str) {
        let program = compiled_json(body);
        let diags = diagnostics(&program);
        assert_eq!(diags.len(), 1, "expected one diagnostic for:\n{body}");
        assert_eq!(diags[0].get("code").as_str(), Some("S002"), "for:\n{body}");
        let message = diags[0].get("message").as_str().expect("message");
        assert!(
            message.contains(&format!("'{key}'")) && message.contains(&format!("got {got},")),
            "the diagnostic must name '{key}' and {got} for:\n{body}\ngot {message}"
        );
        assert!(
            message.contains("requires a finite number"),
            "the diagnostic must require a finite number for:\n{body}\ngot {message}"
        );
        assert_eq!(
            args_of(&program, op).get(key).to_json().as_deref(),
            Some(want),
            "the declared default must replace the array for:\n{body}"
        );
    }

    fn assert_finite_kept(body: &str, op: &str, key: &str, want: &str) {
        let program = compiled_json(body);
        assert!(
            diagnostics(&program).is_empty(),
            "expected no diagnostics for:\n{body}"
        );
        assert_eq!(
            args_of(&program, op).get(key).to_json().as_deref(),
            Some(want),
            "a finite array must be preserved for:\n{body}"
        );
    }

    #[test]
    fn nonfinite_color_array_falls_back_to_default() {
        for (body, got) in [
            (
                "solid(color: [0 / 0, 0.2, 0.3]).write(o0)\nrender(o0)\n",
                "NaN",
            ),
            (
                "solid(color: [0.1, 1 / 0, 0.3]).write(o0)\nrender(o0)\n",
                "Infinity",
            ),
            (
                "solid(color: [0.1, 0.2, -1 / 0]).write(o0)\nrender(o0)\n",
                "-Infinity",
            ),
        ] {
            assert_nonfinite_falls_back(body, "synth.solid", "color", got, "[0.5,0.5,0.5]");
        }
    }

    #[test]
    fn nonfinite_cube_basis_array_falls_back_to_identity() {
        for (body, got) in [
            (
                "solid().renderCubemap3d(cubeBasis: [0 / 0, 0, 0, 0, 1, 0, 0, 0, 1]).write(o0)\nrender(o0)\n",
                "NaN",
            ),
            (
                "solid().renderCubemap3d(cubeBasis: [1, 0, 0, 0, 1, 0, 0, 0, 1 / 0]).write(o0)\nrender(o0)\n",
                "Infinity",
            ),
            (
                "solid().renderCubemap3d(cubeBasis: [-1 / 0, 0, 0, 0, 1, 0, 0, 0, 1]).write(o0)\nrender(o0)\n",
                "-Infinity",
            ),
        ] {
            assert_nonfinite_falls_back(
                body,
                "render.renderCubemap3d",
                "cubeBasis",
                got,
                "[1,0,0,0,1,0,0,0,1]",
            );
        }
    }

    #[test]
    fn finite_color_and_cube_basis_arrays_are_kept() {
        assert_finite_kept(
            "solid(color: [0.1, 0.2, 0.3]).write(o0)\nrender(o0)\n",
            "synth.solid",
            "color",
            "[0.1,0.2,0.3]",
        );
        assert_finite_kept(
            "solid().renderCubemap3d(cubeBasis: [0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5]).write(o0)\nrender(o0)\n",
            "render.renderCubemap3d",
            "cubeBasis",
            "[0.5,0,0,0,0.5,0,0,0,0.5]",
        );
    }
}

/// (GAP-838) A saved producer re-entered from a chain argument after a
/// generator must be refused with S005 instead of expanded forever.
#[cfg(test)]
mod saved_chain_recursion_s005 {
    use super::*;
    use crate::compile;

    const HEAD: &str = "search synth, mixer\nseed 7\n";

    /// A generator ahead of the saved producer, whose chain argument is itself
    /// a generator chained into the producer still being expanded.
    const NESTED_ARG: &str = "let g = noise()\nlet c = blendMode(blendTex: noise().c())\nnoise().c().write(o0)\nrender(o0)\n";

    /// Two saved producers naming each other through their chain arguments.
    const MUTUAL: &str = "let c = blendMode(blendTex: noise().d())\nlet d = blendMode(blendTex: noise().c())\nnoise().c().write(o0)\nrender(o0)\n";

    /// The first `c` is a finished generator and the second only captures it,
    /// so the two share a name but are different declarations.
    const SIBLINGS: &str =
        "let c = noise()\nlet c = blendMode(blendTex: c())\nnoise().c().write(o0)\nrender(o0)\n";

    fn diags(src: &str) -> Vec<(String, Option<String>, Option<String>)> {
        let program = compile(src, &Registry::with_catalog())
            .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"));
        program
            .get("diagnostics")
            .as_array()
            .expect("diagnostics")
            .iter()
            .filter(|d| d.get("severity").as_str() == Some("error"))
            .map(|d| {
                (
                    d.get("code").as_str().unwrap_or("").to_owned(),
                    d.get("identifier").as_str().map(str::to_owned),
                    d.get("message").as_str().map(str::to_owned),
                )
            })
            .collect()
    }

    fn codes(src: &str) -> Vec<String> {
        diags(src).into_iter().map(|d| d.0).collect()
    }

    /// The recursion happens while expanding the chain argument of the saved
    /// producer, so this is the case the `_letDeclId` stack has to catch: the
    /// declaration is still half-built when its own name is referenced.
    #[test]
    fn nested_chain_argument_after_generator_reports_s005() {
        let src = format!("{HEAD}{NESTED_ARG}");
        let found = diags(&src);
        assert_eq!(
            found.iter().map(|d| d.0.as_str()).collect::<Vec<_>>(),
            vec!["S005"],
            "{found:?}"
        );
        assert_eq!(found[0].1.as_deref(), Some("blendMode"), "{found:?}");
        assert!(
            found[0]
                .2
                .as_deref()
                .is_some_and(|m| m.contains("Illegal chain structure")),
            "{found:?}"
        );
    }

    #[test]
    fn mutual_cycle_reports_s005() {
        let src = format!("{HEAD}{MUTUAL}");
        let found = codes(&src);
        assert!(!found.is_empty(), "expected a cycle diagnostic:\n{src}");
        assert!(found.iter().all(|c| c == "S005"), "{found:?}");
    }

    #[test]
    fn same_name_siblings_are_not_conflated() {
        let clean = format!("{HEAD}{SIBLINGS}");
        let found = codes(&clean);
        assert_eq!(found, Vec::<String>::new(), "expected no errors:\n{clean}");
    }
}
