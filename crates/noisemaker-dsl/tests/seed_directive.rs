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
    let compiled =
        compile(src, reg).unwrap_or_else(|err| panic!("compile failed for {src}: {err}"));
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
    let roundtrip = unparse(
        &authored,
        &Value::Undefined,
        &UnparseOptions::default(),
        &reg,
    )
    .unwrap();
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

    // Seed directive after render() fails with Expected end of input (matching reference parser.js).
    let after_render = "search synth\nnoise().write(o0)\nrender(o0)\nseed 5\n";
    let err = compile(after_render, &reg).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Expected end of input"),
        "expected 'Expected end of input' after render(), got: {msg}"
    );
}

#[test]
fn element_seed_not_in_pass_uniforms_draws_and_member_order_match_reference() {
    let reg = registry();

    // (1) _seed must not leak into pass uniforms.
    let g = compile_graph(
        "search synth\nnoise(_seed: 5, speed: 1).write(o0)\nrender(o0)\n",
        &reg,
        &CompileOptions::default(),
    )
    .unwrap();
    let uniforms = g.get("passes").as_array().unwrap()[0].get("uniforms");
    assert!(
        uniforms.get("_seed").is_undefined(),
        "_seed leaked into pass uniforms: {uniforms:?}"
    );
    assert_eq!(uniforms.get("seed"), &Value::Number(61.0));

    // (2) draws starts true whenever a seed directive is present, even with an authored seed.
    for src in [
        "search synth\nseed 5\nnoise(seed: 3).write(o0)\nrender(o0)\n",
        "search synth\nseed 5\nnoise(seed: () => seed + 1).write(o0)\nrender(o0)\n",
    ] {
        let compiled = compile_ok(&reg, src);
        assert_eq!(
            compiled.get("draws"),
            &Value::Bool(true),
            "expected draws: true for:\n{src}"
        );
    }

    // (4) AST and validated member order beside a shaders pragma matches reference:
    // AST: seed before shaders; validated: seed, shaders, draws.
    for src in [
        "search synth\nshaders 1.5.3\nseed 5\nnoise(speed: 1).write(o0)\nrender(o0)\n",
        "search synth\nseed 5\nshaders 1.5.3\nnoise(speed: 1).write(o0)\nrender(o0)\n",
    ] {
        let tokens = noisemaker_dsl::lexer::lex(src).unwrap();
        let ast = noisemaker_dsl::parser::parse_with_options(
            &tokens,
            &reg,
            &noisemaker_dsl::parser::ParseOptions::default(),
        )
        .unwrap();
        let ast_keys: Vec<&str> = ast
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let seed_pos = ast_keys.iter().position(|k| *k == "seed").unwrap();
        let shaders_pos = ast_keys.iter().position(|k| *k == "shaders").unwrap();
        assert!(
            seed_pos < shaders_pos,
            "AST must emit seed before shaders, got {ast_keys:?}"
        );

        let compiled = compile_ok(&reg, src);
        let val_keys: Vec<&str> = compiled
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let v_seed = val_keys.iter().position(|k| *k == "seed").unwrap();
        let v_shaders = val_keys.iter().position(|k| *k == "shaders").unwrap();
        let v_draws = val_keys.iter().position(|k| *k == "draws").unwrap();
        assert!(
            v_seed < v_shaders && v_shaders < v_draws,
            "validated result must order seed, shaders, draws, got {val_keys:?}"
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
        (
            "search synth\nnoise(seed: () => seed + 1).write(o0)\nrender(o0)\n",
            "seed",
            0.0,
        ),
        (
            "search synth\nseed 5\nnoise(seed: () => seed + 1).write(o0)\nrender(o0)\n",
            "seed",
            5.0,
        ),
        (
            "search synth\nnoise(octaves: () => seed % 3 + 1).write(o0)\nrender(o0)\n",
            "octaves",
            0.0,
        ),
        (
            "search synth\nseed 5\nnoise(octaves: () => seed % 3 + 1).write(o0)\nrender(o0)\n",
            "octaves",
            5.0,
        ),
        (
            "search synth\nnoise(_seed: 5, octaves: () => seed % 3 + 1).write(o0)\nrender(o0)\n",
            "octaves",
            5.0,
        ),
        (
            "search synth\nnoise(_seed: 5, octaves: seed).write(o0)\nrender(o0)\n",
            "octaves",
            5.0,
        ),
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

fn collect_noise_steps<'a>(plans: &'a [Value], out: &mut Vec<&'a Value>) {
    for plan in plans {
        if let Some(chain) = plan.get("chain").as_array() {
            for step in chain {
                if step.get("op").as_str() == Some("synth.noise") {
                    out.push(step);
                }
            }
        }
        for key in ["then", "else"] {
            if let Some(branch) = plan.get(key).as_array() {
                collect_noise_steps(branch, out);
            }
        }
        if let Some(elifs) = plan.get("elif").as_array() {
            for e in elifs {
                if let Some(branch) = e.get("then").as_array() {
                    collect_noise_steps(branch, out);
                }
            }
        }
    }
}

#[test]
fn let_bound_chain_and_nested_value_seed_numbering_matches_reference() {
    let mut reg = registry();

    // 1. A let built by calling another let re-keys under the derived let without recounting.
    let derived = compile_ok(
        &reg,
        "search synth\nseed 1\nlet a = noise()\nlet b = a(octaves: 2)\na().write(o0)\nb().write(o1)\nrender(o0)\n",
    );
    let mut derived_noises = Vec::new();
    collect_noise_steps(
        derived.get("plans").as_array().unwrap(),
        &mut derived_noises,
    );
    assert_eq!(derived_noises.len(), 2);
    assert_eq!(
        derived_noises[0].get("args").get("seed"),
        &Value::Number(rand_int_from(
            draw_u32(1, "let:a/synth.noise@noise_1/seed/inherit"),
            1,
            100
        ) as f64)
    );
    assert_eq!(
        derived_noises[1].get("args").get("seed"),
        &Value::Number(rand_int_from(
            draw_u32(1, "let:b/synth.noise@noise_1/seed/inherit"),
            1,
            100
        ) as f64)
    );

    // 2. An effect passed as a surface value inside a let is counted once at the let,
    //    not recounted on each use, and emits no step occurrence/keyName.
    let nested = compile_ok(
        &reg,
        "search synth, mixer\nseed 1\nlet c = blendMode(blendTex: noise())\nnoise().c().write(o0)\nnoise().c().write(o1)\nnoise().write(o2)\nrender(o0)\n",
    );
    let mut nested_noises = Vec::new();
    collect_noise_steps(nested.get("plans").as_array().unwrap(), &mut nested_noises);
    assert_eq!(nested_noises.len(), 5);
    assert_eq!(nested_noises[0].get("occurrence").as_str(), Some("noise_2"));
    assert_eq!(
        nested_noises[0].get("args").get("seed"),
        &Value::Number(
            rand_int_from(draw_u32(1, "synth.noise@noise_2/seed/inherit"), 1, 100) as f64
        )
    );
    assert!(nested_noises[1].get("occurrence").is_undefined());
    assert!(nested_noises[1].get("keyName").is_undefined());
    let expected_nested_let = rand_int_from(
        draw_u32(
            1,
            "let:c/mixer.blendMode@blendMode_1/tex/e:synth.noise/seed/inherit",
        ),
        1,
        100,
    ) as f64;
    assert_eq!(
        nested_noises[1].get("args").get("seed"),
        &Value::Number(expected_nested_let)
    );
    assert_eq!(nested_noises[2].get("occurrence").as_str(), Some("noise_3"));
    assert_eq!(
        nested_noises[2].get("args").get("seed"),
        &Value::Number(
            rand_int_from(draw_u32(1, "synth.noise@noise_3/seed/inherit"), 1, 100) as f64
        )
    );
    assert!(nested_noises[3].get("occurrence").is_undefined());
    assert_eq!(
        nested_noises[3].get("args").get("seed"),
        &Value::Number(expected_nested_let)
    );
    assert_eq!(nested_noises[4].get("occurrence").as_str(), Some("noise_4"));
    assert_eq!(
        nested_noises[4].get("args").get("seed"),
        &Value::Number(
            rand_int_from(draw_u32(1, "synth.noise@noise_4/seed/inherit"), 1, 100) as f64
        )
    );

    // 3. A nested surface effect written inside a let keeps the let's scope inside an `if` branch.
    let in_if = compile_ok(
        &reg,
        "search synth, mixer\nseed 1\nlet c = blendMode(blendTex: noise())\nnoise().c().write(o0)\nif (true) {\n    noise().c().write(o1)\n}\nrender(o0)\n",
    );
    let mut if_noises = Vec::new();
    collect_noise_steps(in_if.get("plans").as_array().unwrap(), &mut if_noises);
    assert_eq!(if_noises.len(), 4);
    assert_eq!(
        if_noises[1].get("args").get("seed"),
        &Value::Number(expected_nested_let)
    );
    assert_eq!(
        if_noises[3].get("args").get("seed"),
        &Value::Number(expected_nested_let)
    );

    // 4. A surface effect written at the call site of a let draws under the call site's scope.
    let callsite_if = compile_ok(
        &reg,
        "search synth, mixer\nseed 1\nlet b = blendMode()\nif (true) {\n    noise().b(blendTex: noise()).write(o0)\n} else {\n    noise().b(blendTex: noise()).write(o1)\n}\nrender(o0)\n",
    );
    let mut callsite_noises = Vec::new();
    collect_noise_steps(
        callsite_if.get("plans").as_array().unwrap(),
        &mut callsite_noises,
    );
    assert_eq!(callsite_noises.len(), 4);
    assert_eq!(
        callsite_noises[1].get("args").get("seed"),
        &Value::Number(rand_int_from(
            draw_u32(
                1,
                "if_1/b0/let:b/mixer.blendMode@blendMode_1/tex/e:synth.noise/seed/inherit"
            ),
            1,
            100
        ) as f64)
    );
    assert_eq!(
        callsite_noises[3].get("args").get("seed"),
        &Value::Number(rand_int_from(
            draw_u32(
                1,
                "if_1/b1/let:b/mixer.blendMode@blendMode_1/tex/e:synth.noise/seed/inherit"
            ),
            1,
            100
        ) as f64)
    );

    // 5. A let-bound chain with nested surface effects counts every element once at the let.
    let chain_let = compile(
        "search synth, mixer\nseed 1\nlet c = noise().blendMode(blendTex: noise())\nnoise().blendMode(blendTex: c).write(o0)\nnoise().blendMode(blendTex: c).write(o1)\nnoise().write(o2)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let mut chain_noises = Vec::new();
    collect_noise_steps(
        chain_let.get("plans").as_array().unwrap(),
        &mut chain_noises,
    );
    assert_eq!(chain_noises.len(), 7);
    assert_eq!(chain_noises[0].get("occurrence").as_str(), Some("noise_3"));
    assert_eq!(chain_noises[3].get("occurrence").as_str(), Some("noise_4"));
    assert_eq!(chain_noises[6].get("occurrence").as_str(), Some("noise_5"));
    assert_eq!(
        chain_noises[6].get("args").get("seed"),
        &Value::Number(
            rand_int_from(draw_u32(1, "synth.noise@noise_5/seed/inherit"), 1, 100) as f64
        )
    );

    // 6. A let counts positional surface effect values past a hex color that splats over r, g, b.
    let splat_def = Value::from_json(
        r#"{
            "name": "SplatTex",
            "func": "splatTex",
            "namespace": "user",
            "starter": false,
            "globals": {
                "r": { "type": "float", "default": 0, "min": 0, "max": 1, "uniform": "r" },
                "g": { "type": "float", "default": 0, "min": 0, "max": 1, "uniform": "g" },
                "b": { "type": "float", "default": 0, "min": 0, "max": 1, "uniform": "b" },
                "tex": { "type": "surface", "default": "none", "uniform": "tex" }
            },
            "shaders": { "main": { "wgsl": "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" } },
            "passes": [
                { "name": "main", "program": "main", "inputs": { "inputTex": "inputTex", "tex": "tex" }, "outputs": { "fragColor": "outputTex" } }
            ]
        }"#,
    )
    .unwrap();
    reg.register_portable_effect(&splat_def).unwrap();
    // Pure-positional color splat (tex sits at slot 3 under by-index binding)
    // and color splat with _id: keyword (where #804020 splats over r/g/b and
    // noise() at positional 1 binds tex).
    for splat_src in [
        "search synth, user\nseed 1\nlet c = splatTex(#804020, 0, 0, noise())\nnoise().c(r: 0.5).write(o0)\nnoise().write(o1)\nrender(o0)\n",
        "search synth, user\nseed 1\nlet c = splatTex(#804020, noise(), _id: \"sp\")\nnoise().c().write(o0)\nnoise().write(o1)\nrender(o0)\n",
    ] {
        let splat_let = compile_ok(&reg, splat_src);
        let mut splat_noises = Vec::new();
        collect_noise_steps(
            splat_let.get("plans").as_array().unwrap(),
            &mut splat_noises,
        );
        assert_eq!(splat_noises.len(), 3, "for:\n{splat_src}");
        assert_eq!(splat_noises[2].get("occurrence").as_str(), Some("noise_3"));
        assert_eq!(
            splat_noises[2].get("args").get("seed"),
            &Value::Number(
                rand_int_from(draw_u32(1, "synth.noise@noise_3/seed/inherit"), 1, 100) as f64
            )
        );
    }
}
