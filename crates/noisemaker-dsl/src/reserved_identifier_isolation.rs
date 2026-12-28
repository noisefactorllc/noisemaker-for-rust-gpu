//! Isolation of `Object.prototype` member names (`__proto__`, `constructor`,
//! `toString`, `prototype`, `hasOwnProperty`, ...) from the DSL's own name
//! spaces: a `let`, a surface reference or an effect/parameter lookup that uses
//! one of them must not resolve to the inherited JS member, and must not panic.
//!
//! The reference lexes these names as ordinary identifiers (see
//! `lexer::InheritedMember`), so every stage may name a binding after them; the
//! tables that hold effects, params and symbols are Rust maps, not plain JS
//! objects, so no `Object.prototype` member can appear in them.

use crate::compiler::{CompileOptions, compile_graph, format_error};
use crate::lexer::lex;
use crate::{Object, Registry, Value};

/// The `Object.prototype` names the lexer knows about, plus `prototype` (which
/// `Object.prototype` itself does not own but every constructor function does).
const NAMES: [&str; 11] = [
    "__proto__",
    "constructor",
    "toString",
    "prototype",
    "hasOwnProperty",
    "valueOf",
    "isPrototypeOf",
    "propertyIsEnumerable",
    "toLocaleString",
    "__defineGetter__",
    "__lookupGetter__",
];

fn compile(src: &str) -> Result<String, String> {
    let registry = Registry::with_catalog();
    match compile_graph(src, &registry, &CompileOptions::default()) {
        Ok(graph) => {
            let passes = graph.get("passes").as_array().cloned().unwrap_or_default();
            let keys: Vec<String> = passes
                .iter()
                .filter_map(|p| p.get("effectKey").as_str().map(str::to_owned))
                .collect();
            Ok(keys.join(","))
        }
        Err(e) => Err(format_error(&e)),
    }
}

#[test]
fn reserved_identifier_isolation_lexes_as_plain_identifiers() {
    for name in NAMES {
        let tokens = lex(name).expect("reserved name lexes");
        assert_eq!(tokens.len(), 2, "{name}: {tokens:?}");
        assert_eq!(tokens[0].kind.to_js_string(), "IDENT", "{name}");
        assert_eq!(tokens[0].lexeme, name, "{name} lexeme is preserved");
    }
}

#[test]
fn reserved_identifier_isolation_let_binding_shadows_nothing() {
    for name in NAMES {
        let src =
            format!("search synth\nseed 7\nlet {name} = noise()\n{name}().write(o0)\nrender(o0)\n");
        let keys = compile(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            keys, "synth.noise",
            "{name}: a let named like a prototype member must bind to the DSL value, not the inherited member"
        );
    }
}

#[test]
fn reserved_identifier_isolation_unknown_effect_lookup() {
    for name in NAMES {
        let src = format!("search synth\nseed 7\nlet d = {name}()\nd().write(o0)\nrender(o0)\n");
        let err = compile(&src).expect_err(&format!("{name}: calling an unbound name must fail"));
        assert!(
            err.contains(&format!("Unknown effect: '{name}'")),
            "{name}: expected an unknown-effect diagnostic, got: {err}"
        );
    }
}

#[test]
fn reserved_identifier_isolation_unknown_param_lookup() {
    for name in NAMES {
        let src = format!("search synth\nseed 7\nnoise().noise({name}: 1).write(o0)\nrender(o0)\n");
        let err = compile(&src).expect_err(&format!("{name}: unknown param key must fail"));
        assert!(
            err.contains(&format!("Unknown argument '{name}' for noise()")),
            "{name}: expected an unknown-argument diagnostic, got: {err}"
        );
    }
}

#[test]
fn reserved_identifier_isolation_bound_value_feeds_params_and_lets() {
    for name in NAMES {
        let src = format!(
            "search synth\nseed 7\nlet {name} = 3\nlet d = {name}\nnoise(seed: {name}).write(o0)\nrender(o0)\n"
        );
        let keys = compile(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            keys, "synth.noise",
            "{name}: bound value must stay a number"
        );
    }
}

#[test]
fn reserved_identifier_isolation_named_surfaces_are_not_resolved() {
    for name in NAMES {
        // A prototype name is not a surface reference, so this is a parse error,
        // not a panic and not a silent write to an inherited member.
        let src = format!("search synth\nseed 7\nnoise().write({name})\nrender(o0)\n");
        let err = compile(&src).expect_err(&format!("{name}: not a surface"));
        assert!(
            err.contains("requires an explicit surface reference"),
            "{name}: got: {err}"
        );
    }
    // A surface name is reserved: it cannot be rebound by a let.
    let err = compile("search synth\nseed 7\nlet o0 = noise()\no0().write(o0)\nrender(o0)\n")
        .expect_err("o0 cannot be a let name");
    assert!(err.contains("Expected identifier"), "got: {err}");
}

#[test]
fn reserved_identifier_isolation_registry_tables_stay_own_property_only() {
    let registry = Registry::with_catalog();
    // No catalog effect or op is registered under an inherited member name.
    for name in [
        "__proto__",
        "constructor",
        "prototype",
        "toString",
        "hasOwnProperty",
    ] {
        assert!(
            registry.ops.get(name).is_none(),
            "{name} must not be an op key"
        );
        assert!(
            registry.enums.get(name).is_none(),
            "{name} must not be an enum key"
        );
        assert!(
            !registry.is_starter_op(name),
            "{name} must not be a starter op"
        );
    }
    // `deepMerge` of enums refuses to copy the prototype-poisoning keys.
    let mut target = Object::new();
    let mut source = Object::new();
    source.insert("__proto__".to_owned(), Value::Number(1.0));
    source.insert("constructor".to_owned(), Value::Number(2.0));
    source.insert("prototype".to_owned(), Value::Number(3.0));
    source.insert("kept".to_owned(), Value::Number(4.0));
    crate::registry::deep_merge_enums(&mut target, &source);
    assert!(target.get("__proto__").is_none());
    assert!(target.get("constructor").is_none());
    assert!(target.get("prototype").is_none());
    assert!(target.get("kept").is_some());
}
