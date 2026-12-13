//! Program `seed` directive, `_seed:` scope, seed inheritance, and call-seed
//! resolution for authored integer functions and bare `seed` identifiers.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::draws::{draw_u32, rand_int_from};
use noisemaker_dsl::lexer::lex;
use noisemaker_dsl::parser::{ParseOptions, parse_with_options};
use noisemaker_dsl::unparser::{UnparseOptions, unparse};
use noisemaker_dsl::{Registry, Value, compile};

fn registry() -> Registry {
    Registry::with_catalog()
}

fn compile_ok(reg: &Registry, src: &str) -> Value {
    let compiled = compile(src, reg).unwrap_or_else(|err| panic!("compile failed for {src}: {err}"));
    let diags = compiled.get("diagnostics").as_array().expect("diagnostics");
    assert!(
        diags.is_empty(),
        "expected 0 diagnostics for:\n{src}\ngot: {diags:?}"
    );
    compiled
}

fn parse_err_code(reg: &Registry, src: &str) -> String {
    let tokens = lex(src).expect("lex");
    let err = parse_with_options(&tokens, reg, &ParseOptions::default())
        .expect_err(&format!("expected parse error for:\n{src}"));
    err.diagnostic
        .as_ref()
        .map(|d| d.code.to_owned())
        .unwrap_or_default()
}

fn diag_codes(reg: &Registry, src: &str) -> Vec<String> {
    let compiled = compile(src, reg).unwrap_or_else(|err| panic!("compile failed for {src}: {err}"));
    compiled
        .get("diagnostics")
        .as_array()
        .expect("diagnostics")
        .iter()
        .filter_map(|d| d.get("code").as_str().map(str::to_owned))
        .collect()
}

#[test]
fn seed_directive_and_element_seed_inherit_authority_values() {
    let reg = registry();

    // Default: no seed directive, no _seed: -> seed stays at default 1.
    let g0 = compile_graph(
        "search synth\nnoise(speed: 1).write(o0)\nrender(o0)\n",
        &reg,
        &CompileOptions::default(),
    )
    .unwrap();
    assert_eq!(
        g0.get("passes").as_array().unwrap()[0]
            .get("uniforms")
            .get("seed"),
        &Value::Number(1.0)
    );

    // Program seed 5: inherits drawU32(5, "synth.noise@noise_1/seed/inherit") -> 84.
    let g1 = compile_graph(
        "search synth\nseed 5\nnoise(speed: 1).write(o0)\nrender(o0)\n",
        &reg,
        &CompileOptions::default(),
    )
    .unwrap();
    assert_eq!(
        g1.get("passes").as_array().unwrap()[0]
            .get("uniforms")
            .get("seed"),
        &Value::Number(84.0)
    );

    // Element _seed: 5: restarts keys at element -> drawU32(5, "synth.noise/seed/inherit") -> 61.
    let g2 = compile_graph(
        "search synth\nnoise(_seed: 5, speed: 1).write(o0)\nrender(o0)\n",
        &reg,
        &CompileOptions::default(),
    )
    .unwrap();
    assert_eq!(
        g2.get("passes").as_array().unwrap()[0]
            .get("uniforms")
            .get("seed"),
        &Value::Number(61.0)
    );

    // Boundary uint32 values 0 and 4294967295 are accepted cleanly.
    for boundary in [0u32, 4_294_967_295u32] {
        let src = format!("search synth\nseed {boundary}\nnoise(speed: 1).write(o0)\nrender(o0)\n");
        let compiled = compile_ok(&reg, &src);
        assert_eq!(compiled.get("seed"), &Value::Number(f64::from(boundary)));
        let expected = rand_int_from(
            draw_u32(boundary, "synth.noise@noise_1/seed/inherit"),
            1,
            100,
        );
        let graph = compile_graph(&src, &reg, &CompileOptions::default()).unwrap();
        assert_eq!(
            graph.get("passes").as_array().unwrap()[0]
                .get("uniforms")
                .get("seed"),
            &Value::Number(expected as f64)
        );
    }

    // Explicit authored seed overrides inheritance and stays preserved.
    let authored = compile_ok(
        &reg,
        "search synth\nseed 5\nnoise(seed: 1, speed: 1).write(o0)\nrender(o0)\n",
    );
    let step = &authored.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[0];
    assert_eq!(step.get("args").get("seed"), &Value::Number(1.0));
    let roundtrip = unparse(&authored, &Value::Undefined, &UnparseOptions::default(), &reg).unwrap();
    assert!(roundtrip.contains("seed 5"), "unparsed:\n{roundtrip}");
    assert!(roundtrip.contains("seed: 1"), "unparsed:\n{roundtrip}");
}

#[test]
fn nested_surface_call_inherits_enclosing_element_seed() {
    let reg = registry();
    let src = "search synth, mixer\nnoise().blendMode(_seed: 5, blendTex: noise()).write(o0)\nrender(o0)\n";
    let compiled = compile_ok(&reg, src);
    let chain = compiled.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap();
    // First step is top-level noise() outside _seed: -> default seed 1.
    assert_eq!(chain[0].get("args").get("seed"), &Value::Number(1.0));
    // Second step is nested noise() inside blendMode(_seed: 5, blendTex: ...) -> inherits from seed 5.
    // `draw_key_param_name("mixer.blendMode", "blendTex")` maps back to `"tex"`.
    let expected_nested = rand_int_from(
        draw_u32(5, "mixer.blendMode/tex/e:synth.noise/seed/inherit"),
        1,
        100,
    );
    assert_eq!(
        chain[1].get("args").get("seed"),
        &Value::Number(expected_nested as f64)
    );
}

#[test]
fn seed_directive_errors_emit_p011() {
    let reg = registry();
    let cases = [
        // Second seed directive.
        "search synth\nseed 1\nseed 2\nnoise().write(o0)\nrender(o0)\n",
        // Seed directive after another statement.
        "search synth\nnoise().write(o0)\nseed 5\nrender(o0)\n",
        // Seed directive after render.
        "search synth\nnoise().write(o0)\nrender(o0)\nseed 5\n",
        // Seed directive before search.
        "seed 5\nsearch synth\nnoise().write(o0)\nrender(o0)\n",
        // Seed outside 0..=4294967295 or non-integer.
        "search synth\nseed -1\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nseed 4294967296\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nseed 1.5\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nseed foo\nnoise().write(o0)\nrender(o0)\n",
    ];
    for src in cases {
        assert_eq!(
            parse_err_code(&reg, src),
            "P011",
            "expected P011 for:\n{src}"
        );
    }
}

#[test]
fn invalid_element_seed_emits_s012() {
    let reg = registry();
    let cases = [
        "search synth\nnoise(_seed: -1).write(o0)\nrender(o0)\n",
        "search synth\nnoise(_seed: 4294967296).write(o0)\nrender(o0)\n",
        "search synth\nnoise(_seed: 1.5).write(o0)\nrender(o0)\n",
        "search synth\nnoise(_seed: \"5\").write(o0)\nrender(o0)\n",
        "search synth\nnoise(_seed: true).write(o0)\nrender(o0)\n",
        "search synth\nlet s = 5\nnoise(_seed: s).write(o0)\nrender(o0)\n",
    ];
    for src in cases {
        let codes = diag_codes(&reg, src);
        assert!(
            codes.iter().any(|c| c == "S012"),
            "expected S012 for:\n{src}\ngot: {codes:?}"
        );
    }
}

#[test]
fn call_seed_attaches_to_integer_functions_and_bare_seed() {
    let reg = registry();
    let cases = [
        ("search synth\nnoise(seed: () => seed + 1).write(o0)\nrender(o0)\n", "seed", 0.0),
        ("search synth\nseed 5\nnoise(seed: () => seed + 1).write(o0)\nrender(o0)\n", "seed", 5.0),
        ("search synth\nnoise(octaves: () => seed % 3 + 1).write(o0)\nrender(o0)\n", "octaves", 0.0),
        ("search synth\nseed 5\nnoise(octaves: () => seed % 3 + 1).write(o0)\nrender(o0)\n", "octaves", 5.0),
        ("search synth\nnoise(_seed: 5, octaves: () => seed % 3 + 1).write(o0)\nrender(o0)\n", "octaves", 5.0),
        ("search synth\nnoise(_seed: 5, octaves: seed).write(o0)\nrender(o0)\n", "octaves", 5.0),
    ];
    for (src, param, expected_call_seed) in cases {
        let _ = compile_ok(&reg, src);
        let graph = compile_graph(src, &reg, &CompileOptions::default()).unwrap();
        let pass = &graph.get("passes").as_array().unwrap()[0];
        let uniform = pass.get("uniforms").get(param);
        assert_eq!(
            uniform.get("_callSeed"),
            &Value::Number(expected_call_seed),
            "wrong _callSeed on {param} for:\n{src}"
        );
        // Hidden property must not leak into JSON serialization.
        let json = serde_json::to_string(uniform).unwrap();
        assert!(
            !json.contains("_callSeed"),
            "_callSeed leaked into JSON: {json}"
        );
    }
}
