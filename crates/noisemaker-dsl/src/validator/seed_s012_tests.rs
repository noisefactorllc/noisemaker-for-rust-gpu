//! `_seed:` argument contracts of the Rust-GPU 2.x compiler (S012 vs S013).
//!
//! A `_seed:` value must be a whole-number literal in `0..=4294967295`. A
//! fractional or non-finite number, a string, a boolean or a let-bound
//! identifier is S012 ("Invalid random call"); a random call (`rand`, `randInt`,
//! `pick`, `chance`, `choices`, `randColor`) is S013 ("Random call not allowed
//! here"). Neither reports the other code, both abort `compile_graph`, and the
//! valid literals compile with no diagnostics and a deterministic seeded draw.

use crate::compiler::{CompileOptions, compile_graph};
use crate::draws::{draw_u32, rand_int_from};
use crate::{Registry, Value, compile};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn codes(reg: &Registry, src: &str) -> Vec<String> {
    let compiled =
        compile(src, reg).unwrap_or_else(|err| panic!("compile failed for {src}: {err}"));
    compiled
        .get("diagnostics")
        .as_array()
        .expect("diagnostics")
        .iter()
        .filter_map(|d| d.get("code").as_str().map(str::to_owned))
        .collect()
}

/// The `seed` uniform of the single plane the program renders.
fn noise_seed_uniform(reg: &Registry, src: &str) -> Value {
    let graph = compile_graph(src, reg, &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile_graph failed for {src}: {err:?}"));
    graph.get("passes").as_array().expect("passes")[0]
        .get("uniforms")
        .get("seed")
        .clone()
}

fn program(chain_arg: &str) -> String {
    format!("search synth\nnoise({chain_arg}, speed: 1).write(o0)\nrender(o0)\n")
}

#[test]
fn seed_s012_rejects_non_integer_literals_variables_and_non_finite_values() {
    let reg = registry();
    let cases = [
        // Fractional literals.
        "noise(_seed: 1.5).write(o0)",
        "noise(_seed: 0.5).write(o0)",
        "noise(_seed: -0.5).write(o0)",
        // A call that is not a random call, and constant-folded fractions.
        "noise(_seed: randFloat(0, 1)).write(o0)",
        "noise(_seed: 1 / 2).write(o0)",
        // `let`-bound identifiers, integer-valued or not.
        "let s = 2\nnoise(_seed: s).write(o0)",
        "let s = 2.5\nnoise(_seed: s).write(o0)",
        // Out-of-range and negative whole numbers.
        "noise(_seed: -1).write(o0)",
        "noise(_seed: 4294967296).write(o0)",
        // Non-numeric literals and non-finite identifiers.
        "noise(_seed: \"5\").write(o0)",
        "noise(_seed: \"abc\").write(o0)",
        "noise(_seed: true).write(o0)",
        "noise(_seed: null).write(o0)",
        "noise(_seed: NaN).write(o0)",
        "noise(_seed: Infinity).write(o0)",
        // Non-finite results of constant folding.
        "noise(_seed: 1 / 0).write(o0)",
        "noise(_seed: -1 / 0).write(o0)",
        "noise(_seed: 0 / 0).write(o0)",
    ];
    for body in cases {
        let src = format!("search synth\n{body}\nrender(o0)\n");
        let got = codes(&reg, &src);
        assert!(
            got.iter().any(|c| c == "S012"),
            "expected S012 for:\n{src}\ngot: {got:?}"
        );
        assert!(
            !got.iter().any(|c| c == "S013"),
            "a non-random _seed value must not be reported as S013 for:\n{src}\ngot: {got:?}"
        );
        // The contract is an error, so no graph is produced.
        assert!(
            compile_graph(&src, &reg, &CompileOptions::default()).is_err(),
            "an S012 _seed must abort compile_graph for:\n{src}"
        );
    }
}

#[test]
fn seed_s012_reports_random_calls_as_s013_only() {
    let reg = registry();
    let cases = [
        "noise(_seed: randInt(1, 5)).write(o0)",
        "noise(_seed: pick(1, 2, 3)).write(o0)",
        "noise(_seed: rand()).write(o0)",
        "noise(_seed: chance(0.5)).write(o0)",
        "noise(_seed: choices(1, 2)).write(o0)",
        "noise(_seed: randColor()).write(o0)",
    ];
    for body in cases {
        let src = format!("search synth\n{body}\nrender(o0)\n");
        let got = codes(&reg, &src);
        assert!(
            got.iter().any(|c| c == "S013"),
            "expected S013 for:\n{src}\ngot: {got:?}"
        );
        assert!(
            !got.iter().any(|c| c == "S012"),
            "a random call must not also be reported as S012 for:\n{src}\ngot: {got:?}"
        );
        assert!(
            compile_graph(&src, &reg, &CompileOptions::default()).is_err(),
            "an S013 _seed must abort compile_graph for:\n{src}"
        );
    }
}

#[test]
fn seed_s012_let_bound_random_call_is_a_non_literal_value() {
    let reg = registry();
    // A random call hoisted into a `let` is already resolved to a value when
    // `_seed:` is validated, so it is a non-literal (S012), never S013. S013
    // covers random calls written directly in `_seed:`.
    for name in ["rand()", "randInt(1, 5)", "pick(1, 2, 3)"] {
        let src = format!("search synth\nlet s = {name}\nnoise(_seed: s).write(o0)\nrender(o0)\n");
        let got = codes(&reg, &src);
        assert!(
            got.iter().any(|c| c == "S012"),
            "expected S012 for a let-bound random `_seed` in:\n{src}\ngot: {got:?}"
        );
        assert!(
            !got.iter().any(|c| c == "S013"),
            "a let-bound random `_seed` must not report S013 in:\n{src}\ngot: {got:?}"
        );
        assert!(
            compile_graph(&src, &reg, &CompileOptions::default()).is_err(),
            "a let-bound random `_seed` must abort compile_graph for:\n{src}"
        );
    }
}

#[test]
fn seed_s012_accepts_integer_literals_with_deterministic_draws() {
    let reg = registry();
    for seed in [0u32, 5, 9, 4_294_967_295] {
        let src = program(&format!("_seed: {seed}"));
        let got = codes(&reg, &src);
        assert!(
            got.is_empty(),
            "expected no diagnostics for:\n{src}\ngot: {got:?}"
        );

        // The element `_seed:` restarts the draw keys at the element, so the
        // inherited noise seed is the integer draw of the element-scoped key.
        let expected =
            Value::Number(rand_int_from(draw_u32(seed, "synth.noise/seed/inherit"), 1, 100) as f64);
        let first = noise_seed_uniform(&reg, &src);
        assert_eq!(
            first, expected,
            "wrong seeded draw for _seed: {seed} in:\n{src}"
        );
        // Recompiling the same source draws the same value.
        assert_eq!(
            first,
            noise_seed_uniform(&reg, &src),
            "_seed: {seed} is not deterministic across compiles"
        );
    }
}

#[test]
fn seed_s012_integer_and_integral_forms_agree() {
    let reg = registry();
    // An integral float literal and a parenthesized literal are the same seed.
    for (a, b) in [("_seed: 9", "_seed: 9.0"), ("_seed: 2", "_seed: (2)")] {
        assert_eq!(codes(&reg, &program(a)), Vec::<String>::new(), "{a}");
        assert_eq!(codes(&reg, &program(b)), Vec::<String>::new(), "{b}");
        assert_eq!(
            noise_seed_uniform(&reg, &program(a)),
            noise_seed_uniform(&reg, &program(b)),
            "{a} and {b} must resolve to the same element seed"
        );
    }
    // Distinct seeds give distinct draws, so the seed is actually threaded.
    assert_ne!(
        noise_seed_uniform(&reg, &program("_seed: 0")),
        noise_seed_uniform(&reg, &program("_seed: 9"))
    );
}
