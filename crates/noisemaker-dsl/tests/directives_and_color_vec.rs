//! Program `gamut` and `migration` directives and `vec3`/`vec4` color
//! constructor expressions, direct and via `let` bindings.

use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::diagnostics;
use noisemaker_dsl::lexer::lex;
use noisemaker_dsl::parser::{ParseOptions, parse_with_options};
use noisemaker_dsl::unparser::{UnparseOptions, unparse};
use noisemaker_dsl::{Registry, Stage, Value, compile, run_stage};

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

fn parse_err(reg: &Registry, src: &str) -> (String, String) {
    let tokens = lex(src).expect("lex");
    let err = parse_with_options(&tokens, reg, &ParseOptions::default())
        .expect_err(&format!("expected parse error for:\n{src}"));
    let code = err
        .diagnostic
        .as_ref()
        .map(|d| d.code.to_owned())
        .unwrap_or_default();
    (code, err.error.to_string())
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
fn diagnostics_table_includes_p012_and_p013() {
    let p012 = diagnostics::lookup("P012").expect("P012 diagnostic info");
    assert_eq!(
        (p012.stage, p012.severity, p012.message),
        ("parser", "error", "Invalid gamut directive")
    );
    let p013 = diagnostics::lookup("P013").expect("P013 diagnostic info");
    assert_eq!(
        (p013.stage, p013.severity, p013.message),
        ("parser", "error", "Invalid migration directive")
    );
}

#[test]
fn gamut_and_migration_directives_parse_validate_compile_and_unparse() {
    let reg = registry();

    // `migration <1..4294967295>`
    for rev in [1u32, 9u32, 4_294_967_295u32] {
        let src = format!("search synth\nmigration {rev}\nnoise(speed: 1).write(o0)\nrender(o0)\n");
        let tokens = lex(&src).unwrap();
        let ast = parse_with_options(&tokens, &reg, &ParseOptions::default()).unwrap();
        assert_eq!(
            ast.get("migration").get("value"),
            &Value::Number(f64::from(rev))
        );
        assert_eq!(
            ast.get("migration").get("loc").get("line"),
            &Value::Number(2.0)
        );
        assert_eq!(
            ast.get("migration").get("loc").get("col"),
            &Value::Number(1.0)
        );

        let compiled = compile_ok(&reg, &src);
        assert_eq!(compiled.get("migration"), &Value::Number(f64::from(rev)));
        assert!(compiled.get("gamut").is_undefined());

        let unparsed = unparse(
            &compiled,
            &Value::Undefined,
            &UnparseOptions::default(),
            &reg,
        )
        .unwrap();
        assert!(
            unparsed.contains(&format!("migration {rev}")),
            "unparsed missing migration:\n{unparsed}"
        );
        let reparsed = compile_ok(&reg, &unparsed);
        assert_eq!(reparsed.get("migration"), &Value::Number(f64::from(rev)));
    }

    // `gamut p3`
    let gamut_src = "search synth\ngamut p3\nsolid(color: #3399e6).write(o0)\nrender(o0)\n";
    let tokens = lex(gamut_src).unwrap();
    let ast = parse_with_options(&tokens, &reg, &ParseOptions::default()).unwrap();
    assert_eq!(
        ast.get("gamut").get("value"),
        &Value::String("p3".to_owned())
    );
    assert_eq!(ast.get("gamut").get("loc").get("line"), &Value::Number(2.0));
    assert_eq!(ast.get("gamut").get("loc").get("col"), &Value::Number(1.0));

    let compiled = compile_ok(&reg, gamut_src);
    assert_eq!(compiled.get("gamut"), &Value::String("p3".to_owned()));

    let graph = compile_graph(gamut_src, &reg, &CompileOptions::default()).unwrap();
    assert_eq!(graph.get("gamut"), &Value::String("p3".to_owned()));

    let unparsed = unparse(
        &compiled,
        &Value::Undefined,
        &UnparseOptions::default(),
        &reg,
    )
    .unwrap();
    assert!(
        unparsed.contains("gamut p3"),
        "unparsed missing gamut p3:\n{unparsed}"
    );

    // Combined directives preserve AST & validated member order (`seed`, `gamut`, `migration`, `shaders`)
    // and unparse in canonical order (`search`, `shaders`, `migration`, `gamut`, `seed`).
    let combo =
        "search synth\nseed 42\nmigration 9\ngamut p3\nnoise(speed: 1).write(o0)\nrender(o0)\n";
    let tokens = lex(combo).unwrap();
    let ast = parse_with_options(&tokens, &reg, &ParseOptions::default()).unwrap();
    let ast_keys: Vec<&str> = ast
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        ast_keys,
        vec![
            "type",
            "plans",
            "render",
            "seed",
            "gamut",
            "migration",
            "namespace"
        ]
    );

    let compiled = compile_ok(&reg, combo);
    let val_keys: Vec<&str> = compiled
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        val_keys,
        vec![
            "plans",
            "diagnostics",
            "render",
            "vars",
            "searchNamespaces",
            "seed",
            "gamut",
            "migration",
            "draws"
        ]
    );

    let unparsed = unparse(
        &compiled,
        &Value::Undefined,
        &UnparseOptions::default(),
        &reg,
    )
    .unwrap();
    let header: Vec<&str> = unparsed.lines().take(4).collect();
    assert_eq!(
        header,
        vec!["search synth", "migration 9", "gamut p3", "seed 42"]
    );
}

#[test]
fn gamut_and_migration_directive_errors_match_reference() {
    let reg = registry();

    // Gamut P012 errors
    for (src, substr) in [
        (
            "gamut p3\nsearch synth\nnoise().write(o0)\n",
            "'gamut' directive must follow the search directive",
        ),
        (
            "search synth\ngamut p3\ngamut p3\nnoise().write(o0)\n",
            "Only one gamut directive is allowed per program",
        ),
        (
            "search synth\nnoise().write(o0)\ngamut p3\n",
            "'gamut' directive must appear before other statements",
        ),
        (
            "search synth\ngamut srgb\nnoise().write(o0)\n",
            "The gamut must be p3",
        ),
        (
            "search synth\ngamut 3\nnoise().write(o0)\n",
            "The gamut must be p3",
        ),
    ] {
        let (code, msg) = parse_err(&reg, src);
        assert_eq!(code, "P012", "expected P012 for {src}, got {code}: {msg}");
        assert!(msg.contains(substr), "expected {substr:?} in {msg:?}");
    }

    // Migration P013 errors
    for (src, substr) in [
        (
            "migration 9\nsearch synth\nnoise().write(o0)\n",
            "'migration' directive must follow the search directive",
        ),
        (
            "search synth\nmigration 1\nmigration 2\nnoise().write(o0)\n",
            "Only one migration directive is allowed per program",
        ),
        (
            "search synth\nnoise().write(o0)\nmigration 9\n",
            "'migration' directive must appear before other statements",
        ),
        (
            "search synth\nmigration 0\nnoise().write(o0)\n",
            "The migration revision must be a whole number from 1 to 4294967295",
        ),
        (
            "search synth\nmigration 4294967296\nnoise().write(o0)\n",
            "The migration revision must be a whole number from 1 to 4294967295",
        ),
        (
            "search synth\nmigration 1.5\nnoise().write(o0)\n",
            "The migration revision must be a whole number from 1 to 4294967295",
        ),
        (
            "search synth\nmigration foo\nnoise().write(o0)\n",
            "The migration revision must be a whole number from 1 to 4294967295",
        ),
    ] {
        let (code, msg) = parse_err(&reg, src);
        assert_eq!(code, "P013", "expected P013 for {src}, got {code}: {msg}");
        assert!(msg.contains(substr), "expected {substr:?} in {msg:?}");
    }
}

#[test]
fn color_vec3_and_vec4_arguments_direct_and_via_let() {
    let reg = registry();

    // Direct vec3 on 3-component color parameter
    let c1 = compile_ok(
        &reg,
        "search synth\nsolid(color: vec3(0.1, 0.2, 0.3)).write(o0)\nrender(o0)\n",
    );
    let args1 = &c1.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[0]
        .get("args");
    assert_eq!(args1.get("color").to_json().unwrap(), "[0.1,0.2,0.3]");

    // Direct vec4 on 3-component-default color parameter preserves all 4 components
    let c2 = compile_ok(
        &reg,
        "search synth\nsolid(color: vec4(0.1, 0.2, 0.3, 0.4)).write(o0)\nrender(o0)\n",
    );
    let args2 = &c2.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[0]
        .get("args");
    assert_eq!(args2.get("color").to_json().unwrap(), "[0.1,0.2,0.3,0.4]");

    // Via `let` bindings (both vec3 and vec4, including nested scalar let)
    let c3 = compile_ok(
        &reg,
        "search synth\nlet r = 0.1\nlet c = vec3(r, 0.2, 0.3)\nsolid(color: c).write(o0)\nrender(o0)\n",
    );
    let args3 = &c3.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[0]
        .get("args");
    assert_eq!(args3.get("color").to_json().unwrap(), "[0.1,0.2,0.3]");

    let c4 = compile_ok(
        &reg,
        "search synth\nlet c = vec4(0.25, 0.5, 0.75, 1)\nsolid(color: c).write(o0)\nrender(o0)\n",
    );
    let args4 = &c4.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[0]
        .get("args");
    assert_eq!(args4.get("color").to_json().unwrap(), "[0.25,0.5,0.75,1]");

    // Wrong arity or keyword arguments still emit S002 and fall back to default color.
    for bad in [
        "search synth\nsolid(color: vec3(0.1, 0.2)).write(o0)\nrender(o0)\n",
        "search synth\nsolid(color: vec3(0.1, 0.2, 0.3, 0.4)).write(o0)\nrender(o0)\n",
        "search synth\nsolid(color: vec4(0.1, 0.2, 0.3)).write(o0)\nrender(o0)\n",
        "search synth\nsolid(color: vec2(0.1, 0.2)).write(o0)\nrender(o0)\n",
        "search synth\nsolid(color: vec3(r: 0.1, g: 0.2, b: 0.3)).write(o0)\nrender(o0)\n",
    ] {
        let codes = diag_codes(&reg, bad);
        assert!(
            codes.iter().any(|c| c == "S002"),
            "expected S002 for {bad}, got {codes:?}"
        );
    }

    // Non-number element inside vec3/vec4 color emits S002 and substitutes 0 for that component.
    let bad_elem = compile(
        "search synth\nsolid(color: vec3(0.1, \"bad\", 0.3)).write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let bad_codes: Vec<&str> = bad_elem
        .get("diagnostics")
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|d| d.get("code").as_str())
        .collect();
    assert_eq!(bad_codes, vec!["S002"]);
    let bad_color = bad_elem.get("plans").as_array().unwrap()[0]
        .get("chain")
        .as_array()
        .unwrap()[0]
        .get("args")
        .get("color");
    assert_eq!(bad_color.to_json().unwrap(), "[0.1,0,0.3]");
}

#[test]
fn gamut_and_migration_call_syntax_and_directive_comments() {
    let reg = registry();

    // `gamut(...)` and `migration(...)` are call expressions, not directives.
    for src in [
        "search synth\ngamut().write(o0)\nrender(o0)\n",
        "search synth\nmigration().write(o0)\nrender(o0)\n",
    ] {
        let codes = diag_codes(&reg, src);
        assert!(
            codes.iter().any(|c| c == "S001"),
            "expected S001 (call, not directive) for {src}, got {codes:?}"
        );
    }

    // Leading comments above migration and gamut directives survive unparse round-trip.
    let commented = "search synth\n// mig note\nmigration 9\n// gamut note\ngamut p3\nsolid(color: #808080).write(o0)\nrender(o0)\n";
    let compiled = compile_ok(&reg, commented);
    let unparsed = unparse(
        &compiled,
        &Value::Undefined,
        &UnparseOptions::default(),
        &reg,
    )
    .unwrap();
    let header: Vec<&str> = unparsed.lines().take(5).collect();
    assert_eq!(
        header,
        vec![
            "search synth",
            "// mig note",
            "migration 9",
            "// gamut note",
            "gamut p3",
        ]
    );
}

#[test]
fn parity_fixtures_pass_every_frontend_stage() {
    let reg = registry();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    for name in [
        "migrationDirective.dsl",
        "gamutDirective.dsl",
        "colorVec3.dsl",
        "colorVecLet.dsl",
    ] {
        let src = std::fs::read_to_string(root.join("parity/programs").join(name)).unwrap();
        for stage in [
            Stage::Tokens,
            Stage::Ast,
            Stage::Validated,
            Stage::Expanded,
            Stage::Graph,
        ] {
            let out = run_stage(stage, &src, &reg)
                .unwrap_or_else(|err| panic!("{name} failed stage {stage:?}: {err}"));
            if stage == Stage::Validated {
                assert!(
                    out.get("diagnostics").as_array().unwrap().is_empty(),
                    "{name} emitted unexpected diagnostics"
                );
            }
        }
    }
}
