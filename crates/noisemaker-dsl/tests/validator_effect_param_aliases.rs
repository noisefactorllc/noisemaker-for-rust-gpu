//! Focused controls for the two deprecation diagnostics the validator emits
//! around aliases: S008 for a deprecated effect alias and S007 for a deprecated
//! param alias.
//!
//! Deliberately disjoint from `input_aliases.rs`, which owns the migration
//! tables, the alias -> canonical AST mapping, and the precedence case where an
//! alias and its canonical key are both supplied in one call. This file pins the
//! diagnostic surface only: exact message text, warning severity, once-per-call
//! reporting without global dedup, and silence on the non-deprecated controls.

use noisemaker_dsl::validator::aliases::ALIAS_EOL_DATE;
use noisemaker_dsl::{Registry, Value, compile};

/// A registry with one pair of effects: `synth.oldS008` is deprecated in favour
/// of `synth.newS008`.
fn effect_alias_registry() -> Registry {
    let mut reg = Registry::with_catalog();
    for name in ["synth.oldS008", "synth.newS008"] {
        reg.register_op(
            name,
            Value::from_json(r#"{ "name": "", "args": [] }"#).unwrap(),
        );
    }
    reg.register_effect_alias("synth.oldS008", "synth.newS008");
    reg
}

/// A registry whose `mixer.blendDemo` declares the canonical `blendTex` input and
/// still accepts the deprecated `tex` spelling.
fn param_alias_registry() -> Registry {
    let mut reg = Registry::with_catalog();
    let spec = Value::from_json(
        r#"{
            "name": "blendDemo",
            "args": [
                { "name": "blendTex", "type": "surface", "default": "none" }
            ]
        }"#,
    )
    .unwrap();
    reg.register_op("mixer.blendDemo", spec);
    reg.register_param_aliases(
        "mixer.blendDemo",
        vec![("tex".to_owned(), "blendTex".to_owned())],
    );
    reg
}

fn diagnostics(reg: &Registry, program: &str) -> Vec<Value> {
    let compiled = compile(program, reg).expect("program should validate");
    compiled.get("diagnostics").as_array().unwrap().to_vec()
}

fn codes(diags: &[Value], code: &str) -> Vec<Value> {
    diags
        .iter()
        .filter(|d| d.get("code").as_str() == Some(code))
        .cloned()
        .collect()
}

fn message(diag: &Value) -> String {
    diag.get("message").as_str().unwrap_or_default().to_owned()
}

#[test]
fn s008_deprecated_effect_alias_reports_exact_message_per_call() {
    let reg = effect_alias_registry();
    // Two separate chains, each calling the deprecated alias once.
    let diags = diagnostics(
        &reg,
        "search synth\nnoise().write(o1)\nnoise().oldS008().write(o2)\nnoise().oldS008().write(o3)\nrender(o3)\n",
    );

    let s008 = codes(&diags, "S008");
    assert_eq!(
        s008.len(),
        2,
        "one S008 per deprecated call, got: {diags:?}"
    );
    for diag in &s008 {
        assert_eq!(
            message(diag),
            "effect 'oldS008' is deprecated, use 'synth.newS008' instead."
        );
        assert_eq!(diag.get("severity").as_str(), Some("warning"));
    }
}

#[test]
fn s008_silent_for_non_deprecated_effect() {
    let reg = effect_alias_registry();
    let diags = diagnostics(
        &reg,
        "search synth\nnoise().write(o1)\nnoise().newS008().write(o2)\nrender(o2)\n",
    );
    assert!(
        codes(&diags, "S008").is_empty(),
        "the replacement effect must not warn, got: {diags:?}"
    );
}

#[test]
fn s007_param_alias_warning_carries_alias_eol_date() {
    let reg = param_alias_registry();
    let diags = diagnostics(
        &reg,
        "search synth, mixer\nnoise().write(o1)\nnoise().blendDemo(tex: o1).write(o0)\nrender(o0)\n",
    );

    let s007 = codes(&diags, "S007");
    assert_eq!(
        s007.len(),
        1,
        "one S007 for one aliased key, got: {diags:?}"
    );
    assert_eq!(
        message(&s007[0]),
        format!(
            "param 'tex' is deprecated, use 'blendTex' instead. Aliases will be removed on {ALIAS_EOL_DATE}."
        )
    );
    assert_eq!(s007[0].get("severity").as_str(), Some("warning"));
    assert_eq!(ALIAS_EOL_DATE, "2028-06-01");
}

#[test]
fn s007_silent_for_canonical_param() {
    let reg = param_alias_registry();
    let diags = diagnostics(
        &reg,
        "search synth, mixer\nnoise().write(o1)\nnoise().blendDemo(blendTex: o1).write(o0)\nrender(o0)\n",
    );
    assert!(
        codes(&diags, "S007").is_empty(),
        "the canonical key must not warn, got: {diags:?}"
    );
}

#[test]
fn s007_silent_for_unaliased_unknown_param() {
    let reg = param_alias_registry();
    let diags = diagnostics(
        &reg,
        "search synth, mixer\nnoise().write(o1)\nnoise().blendDemo(bogus: o1).write(o0)\nrender(o0)\n",
    );
    assert!(
        codes(&diags, "S007").is_empty(),
        "an unknown key is not an alias, got: {diags:?}"
    );
    let unknown = diags
        .iter()
        .find(|d| d.get("code").as_str() == Some("S001"))
        .expect("unknown param should be reported");
    assert_eq!(message(unknown), "Unknown argument 'bogus' for blendDemo()");
}
