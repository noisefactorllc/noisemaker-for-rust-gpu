use noisemaker_dsl::shaders_pragma::{
    ShadersPragmaPrecision, is_legacy_1x_edition, is_valid_shaders_pragma, parse_shaders_pragma,
};
use noisemaker_dsl::{Registry, Value, compile, lexer, parser, unparser};

fn parse_err_code(src: &str) -> String {
    let reg = Registry::new();
    let tokens = lexer::lex(src).expect("lex should succeed");
    let err = parser::parse_with_options(&tokens, &reg, &parser::ParseOptions::default())
        .expect_err("expected parse error");
    err.diagnostic
        .expect("expected structured diagnostic")
        .code
        .to_owned()
}

#[test]
fn valid_shaders_pragmas_parse_validate_and_unparse() {
    let reg = Registry::new();
    let cases = [
        ("1", ShadersPragmaPrecision::Major, "/1/"),
        ("1.0", ShadersPragmaPrecision::Minor, "/1.0/"),
        ("1.0.353", ShadersPragmaPrecision::Patch, "/1.0.353/"),
        ("1.12.400", ShadersPragmaPrecision::Patch, "/1.12.400/"),
    ];
    for (ver, expected_prec, expected_path) in cases {
        let parsed = parse_shaders_pragma(ver).expect("valid shaders version");
        assert_eq!(parsed.value, ver);
        assert_eq!(parsed.precision, expected_prec);
        assert_eq!(parsed.version_path, expected_path);
        assert!(is_legacy_1x_edition(Some(ver)));

        let src = format!("search synth\nshaders {ver}\n\nnoise().write(o0)\nrender(o0)\n");
        let tokens = lexer::lex(&src).expect("lex");
        let ast = parser::parse_with_registry(&tokens, &reg).expect("parse");
        assert_eq!(ast.get("shaders").get("value").as_str(), Some(ver));

        let compiled = compile(&src, &reg).expect("compile");
        assert_eq!(compiled.get("shaders").as_str(), Some(ver));

        let unparsed = unparser::unparse(
            &compiled,
            &Value::Null,
            &unparser::UnparseOptions::default(),
            &reg,
        )
        .expect("unparse");
        assert!(
            unparsed.contains(&format!("shaders {ver}")),
            "expected unparsed output to contain 'shaders {ver}', got:\n{unparsed}"
        );
    }
}

#[test]
fn shaders_pragma_with_semicolon_and_comment() {
    let reg = Registry::new();
    let src = "search synth\nshaders 1.0.353; // pinned\nnoise().write(o0)\nrender(o0)\n";
    let compiled = compile(src, &reg).expect("compile");
    assert_eq!(compiled.get("shaders").as_str(), Some("1.0.353"));
}

#[test]
fn absent_shaders_pragma_omits_ast_and_compiled_field() {
    let reg = Registry::new();
    let src = "search synth\nnoise().write(o0)\nrender(o0)\n";
    let tokens = lexer::lex(src).expect("lex");
    let ast = parser::parse_with_registry(&tokens, &reg).expect("parse");
    assert!(ast.get("shaders").is_undefined());
    let compiled = compile(src, &reg).expect("compile");
    assert!(compiled.get("shaders").is_undefined());
    assert!(!is_legacy_1x_edition(compiled.get("shaders").as_str()));
}

#[test]
fn invalid_shaders_pragmas_report_p014() {
    let bad_sources = [
        "search synth\nshaders 2\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nshaders 0.9\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nshaders 1.01\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nshaders 1.0.0.1\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nshaders 1.0 .353\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nshaders foo\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nshaders\n1\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nshaders 1 extra\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nshaders 1\nshaders 1.0\nnoise().write(o0)\nrender(o0)\n",
        "shaders 1\nsearch synth\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nnoise().write(o0)\nshaders 1\nrender(o0)\n",
        "search synth\nnoise().write(o0)\nrender(o0)\nshaders 1\n",
    ];
    for src in bad_sources {
        let code = parse_err_code(src);
        assert_eq!(code, "P014", "expected P014 for:\n{src}");
    }
    assert!(!is_valid_shaders_pragma(""));
    assert!(!is_valid_shaders_pragma("2"));
    assert!(!is_valid_shaders_pragma("1.00"));
    assert!(!is_valid_shaders_pragma("1.0.01"));
    assert!(!is_valid_shaders_pragma("1.0.0.0"));
}

#[test]
fn shaders_call_syntax_is_not_treated_as_pragma() {
    let reg = Registry::new();
    let src = "search synth\nshaders().write(o0)\nrender(o0)\n";
    let tokens = lexer::lex(src).expect("lex");
    // Must parse as a normal call expression rather than throwing P014.
    let ast = parser::parse_with_registry(&tokens, &reg).expect("parse call");
    assert!(ast.get("shaders").is_undefined());
}
