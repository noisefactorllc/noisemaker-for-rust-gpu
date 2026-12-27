//! Transient round-trip regression: `osc()` inside a vector in a `let`, and a
//! held effect with `_id` under `keep_let_names`, against a distinct-name
//! control. Uses the real lexer/parser/validator/unparser.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::unparser::{UnparseOptions, unparse};
use noisemaker_dsl::{Registry, Value, compile};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn unparse_src(reg: &Registry, src: &str, keep: Option<bool>) -> String {
    let compiled =
        compile(src, reg).unwrap_or_else(|err| panic!("compile failed:\n{src}\n{err:?}"));
    let diags = compiled.get("diagnostics");
    let graph = compile_graph(src, reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("graph failed:\n{src}\n{err:?}"));
    let options = UnparseOptions {
        keep_let_names: keep,
        ..Default::default()
    };
    let out = unparse(&compiled, &Value::Undefined, &options, reg).expect("unparse");
    println!("=== DIAGS {diags:?}");
    println!(
        "=== GRAPH passes {}",
        graph.get("passes").as_array().map_or(0, |p| p.len())
    );
    println!("=== OUT (keep={keep:?})\n{out}\n=== END");
    out
}

/// `osc()` as one component of a vector `let` must not stringify to
/// `[object Object]`, and re-parsing the unparsed text must keep it an `osc()`.
#[test]
fn osc_in_vector_let_round_trips() {
    let reg = registry();
    let src = "search synth, filter\nlet v = [osc(type: oscKind.triangle, speed: 2), 0.5, 0.25]\n\
               let g = noise()\nnoise().grade(tint: v).write(o0)\nrender(o0)\n";
    let out = unparse_src(&reg, src, None);
    assert!(
        !out.contains("[object Object]"),
        "vector let leaked an object stringification:\n{out}"
    );
    assert!(
        out.contains("osc("),
        "osc() lost from the vector let:\n{out}"
    );
    let again = unparse_src(&reg, &out, None);
    assert_eq!(out, again, "round trip is not stable");
}

/// A held effect bound with `_id` keeps its name under `keep_let_names`, and a
/// distinctly named held effect is the control.
#[test]
fn held_effect_with_id_keeps_name_under_keep_let_names() {
    let reg = registry();
    let src = "search synth, mixer\nlet hero = noise(_id: \"hero\")\nlet other = noise()\n\
               hero().blendMode(blendTex: other).write(o0)\nrender(o0)\n";
    let kept = unparse_src(&reg, src, Some(true));
    assert!(kept.contains("_id: \"hero\""), "_id label lost:\n{kept}");
    assert!(
        kept.contains("let hero"),
        "held name dropped under keep_let_names:\n{kept}"
    );
    assert!(
        kept.contains("let other"),
        "distinct-name control dropped under keep_let_names:\n{kept}"
    );
    assert!(
        !kept.contains("[object Object]"),
        "held effect leaked an object stringification:\n{kept}"
    );
    let inlined = unparse_src(&reg, src, Some(false));
    assert!(
        !inlined.contains("[object Object]"),
        "control produced corruption:\n{inlined}"
    );
    assert_eq!(
        kept,
        unparse_src(&reg, &kept, Some(true)),
        "kept round trip is not stable"
    );
}

/// The named head must still carry the values the head step was written with,
/// so recompiling the kept source yields the same step arguments.
fn head_step_args(reg: &Registry, src: &str) -> String {
    let compiled =
        compile(src, reg).unwrap_or_else(|err| panic!("compile failed:\n{src}\n{err:?}"));
    let plans = compiled.get("plans");
    let plan = plans.as_array().and_then(|p| p.first()).expect("one plan");
    let chain = plan.get("chain");
    let head = chain
        .as_array()
        .and_then(|c| c.first())
        .expect("chain head");
    head.get("args").to_json().unwrap_or_default()
}

#[test]
fn held_head_keeps_step_kwargs_and_overrides() {
    let reg = registry();
    let src = "search synth, mixer\nlet hero = noise(_id: \"hero\", scaleX: 50)\n\
               hero(speed: 9).write(o0)\nrender(o0)\n";
    let kept = unparse_src(&reg, src, Some(true));
    assert!(
        kept.contains("hero(speed: 9)"),
        "named head dropped the step's own kwargs:\n{kept}"
    );
    assert!(
        !kept.contains("scaleX: 50)") || kept.matches("scaleX: 50").count() == 1,
        "named head repeated arguments the declaration already supplies:\n{kept}"
    );
    assert_eq!(
        head_step_args(&reg, src),
        head_step_args(&reg, &kept),
        "named head recompiled to different step arguments:\n{kept}"
    );

    let skipped = "search synth, mixer\nlet hero = noise(_id: \"hero\")\n\
                   hero(_skip: true).write(o0)\nrender(o0)\n";
    let kept_skip = unparse_src(&reg, skipped, Some(true));
    assert!(
        kept_skip.contains("hero(_skip: true)"),
        "named head dropped `_skip`:\n{kept_skip}"
    );
    assert_eq!(
        head_step_args(&reg, skipped),
        head_step_args(&reg, &kept_skip),
        "named head lost `_skip` on recompile:\n{kept_skip}"
    );
}

/// The same head coverage through the two paths the caller does not set
/// explicitly: a `seed` directive makes `program_draws` true so `keep_let_names`
/// defaults to on, and a live parameter override supplies the head value.
#[test]
fn held_head_keeps_values_without_explicit_keep_and_under_override() {
    let reg = registry();
    let seeded = "search synth, mixer\nseed 5\nlet hero = noise(_id: \"hero\")\n\
                  hero(speed: 9).write(o0)\nrender(o0)\n";
    let kept = unparse_src(&reg, seeded, None);
    assert!(
        kept.contains("hero(speed: 9)"),
        "seed-defaulted keep dropped the head kwargs:\n{kept}"
    );
    assert_eq!(
        head_step_args(&reg, seeded),
        head_step_args(&reg, &kept),
        "seed-defaulted keep recompiled to different head args:\n{kept}"
    );

    // A live UI edit becomes an override at the head's global step index.
    let plain = "search synth, mixer\nlet hero = noise(_id: \"hero\")\n\
                 hero().write(o0)\nrender(o0)\n";
    let mut inner = noisemaker_dsl::Object::new();
    inner.insert("speed".to_owned(), Value::from(7.0));
    let mut overrides = noisemaker_dsl::Object::new();
    overrides.insert("0".to_owned(), Value::Object(inner));
    let compiled = compile(plain, &reg).expect("compile");
    let options = UnparseOptions {
        keep_let_names: Some(true),
        ..Default::default()
    };
    let overridden =
        unparse(&compiled, &Value::Object(overrides), &options, &reg).expect("unparse");
    println!("=== OVERRIDE OUT\n{overridden}\n=== END");
    assert!(
        overridden.contains("hero(speed: 7)"),
        "override at the head was dropped from the name:\n{overridden}"
    );
    assert_eq!(
        head_step_args(&reg, &overridden),
        head_step_args(
            &reg,
            "search synth, mixer\nlet hero = noise(_id: \"hero\", speed: 7)\n\
             hero().write(o0)\nrender(o0)\n"
        ),
        "override did not survive as a head argument:\n{overridden}"
    );
}

/// Same held `_id` effect, but consumed in head position rather than as a chain
/// argument. Under `keep_let_names` the chain head should name the binding.
#[test]
fn held_effect_with_id_in_head_position_keeps_name() {
    let reg = registry();
    let src = "search synth, mixer\nlet hero = noise(_id: \"hero\")\n\
               hero().blendMode(blendTex: noise()).write(o0)\nrender(o0)\n";
    let kept = unparse_src(&reg, src, Some(true));
    assert!(
        kept.contains("hero()"),
        "chain head was inlined instead of named under keep_let_names:\n{kept}"
    );
    assert!(
        !kept.contains("[object Object]"),
        "head effect leaked an object stringification:\n{kept}"
    );
}
