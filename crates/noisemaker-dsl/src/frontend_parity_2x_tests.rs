//! Regression coverage for the four `parity/corpus` fixtures that exercise the
//! frontend stages end to end: `lexparse_numbers` (lexer + parser),
//! `validate_func_values`, `validate_osc` and `validate_var_clone` (validator).
//!
//! Each test pins what this frontend produces for the fixture's source. They are
//! behaviour pins, not reference comparisons: the reference oracle needs
//! `NM_REFERENCE_ROOT`, which is not available offline, so `parity/reference.json`
//! in this checkout carries only `{repository, commit, basis}`.

use crate::lexer::{TokenType, lex, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};
use crate::registry::Registry;
use crate::value::Value;

const LEXPARSE_NUMBERS: &str = include_str!("../../../parity/corpus/lexparse_numbers.dsl");
const VALIDATE_FUNC_VALUES: &str = include_str!("../../../parity/corpus/validate_func_values.dsl");
const VALIDATE_OSC: &str = include_str!("../../../parity/corpus/validate_osc.dsl");
const VALIDATE_VAR_CLONE: &str = include_str!("../../../parity/corpus/validate_var_clone.dsl");

/// The number-token lexemes of `src`, in order.
fn number_lexemes(src: &str) -> Vec<String> {
    lex(src)
        .expect("src lexes")
        .into_iter()
        .filter(|t| t.kind == TokenType::Number)
        .map(|t| t.lexeme)
        .collect()
}

/// `(code, message)` per validator diagnostic, in emitted order.
///
/// The `diagnostics` field must be present and an array: a missing field, a
/// non-array value, or a non-object entry is a hard failure rather than an
/// empty or blank list, so the no-diagnostics checks below cannot pass
/// vacuously when the validator stops emitting the field it is contracted to.
fn diagnostics(src: &str) -> Vec<(String, String)> {
    let registry = Registry::with_catalog();
    let tokens = lex(src).expect("src lexes");
    let ast = parse_with_options(&tokens, &registry, &ParseOptions::default())
        .unwrap_or_else(|e| panic!("src parses: {:?}", e.diagnostic.map(|d| d.message)));
    let out = crate::validator::validate(&ast, &registry).expect("validate returns a result");
    diagnostics_of(&out)
}

/// The `(code, message)` pairs of a validator result, which must carry a
/// `diagnostics` array of objects with string `code` and `message` members.
fn diagnostics_of(out: &Value) -> Vec<(String, String)> {
    // `get` reads an absent member as `undefined`, so a missing field and a
    // literal `null` are both refused here.
    let field = out.get("diagnostics");
    if field.is_nullish() {
        panic!("validate output has no `diagnostics` array: {out:?}");
    }
    let array = field
        .as_array()
        .unwrap_or_else(|| panic!("`diagnostics` is not an array: {field:?}"));
    array
        .iter()
        .enumerate()
        .map(
            |(i, d)| match (d.get("code").as_str(), d.get("message").as_str()) {
                (Some(code), Some(message)) => (code.to_owned(), message.to_owned()),
                _ => panic!("diagnostics[{i}] is not a {{code, message}} object: {d:?}"),
            },
        )
        .collect()
}

#[test]
fn diagnostics_reader_rejects_missing_or_malformed_diagnostics() {
    // Guards the helper itself: every shape a broken validator could produce
    // must fail, so a no-diagnostics check cannot pass on absent output.
    for (json, why) in [
        ("{}", "missing field"),
        (r#"{"diagnostics":null}"#, "null field"),
        (r#"{"diagnostics":"S001"}"#, "string field"),
        (r#"{"diagnostics":7}"#, "number field"),
        (r#"{"diagnostics":{}}"#, "object field"),
        (r#"{"diagnostics":[1]}"#, "non-object entry"),
        (
            r#"{"diagnostics":[{"code":"S001"}]}"#,
            "entry without message",
        ),
        (r#"{"diagnostics":[{"message":"m"}]}"#, "entry without code"),
    ] {
        let out = Value::from_json(json).expect("probe json parses");
        assert!(
            std::panic::catch_unwind(|| diagnostics_of(&out)).is_err(),
            "{why} was accepted: {json}"
        );
    }
    // The accepted shape: an empty array, and an entry with both members.
    let empty = Value::from_json(r#"{"diagnostics":[]}"#).expect("probe json parses");
    assert_eq!(diagnostics_of(&empty), Vec::new());
    let one = Value::from_json(r#"{"diagnostics":[{"code":"S001","message":"m"}]}"#)
        .expect("probe json parses");
    assert_eq!(
        diagnostics_of(&one),
        [(String::from("S001"), String::from("m"))]
    );
}

// ------------------------------------------------------- lexparse_numbers

#[test]
fn lexparse_numbers_lexes_the_fixtures_literals_verbatim_and_parses() {
    // A leading zero, a bare fraction, a six-digit decimal and an integer too
    // large for f64 all keep their source spelling in the token lexeme; the
    // number token stream is the fixture's own arithmetic, in order.
    let lexemes = number_lexemes(LEXPARSE_NUMBERS);
    for literal in ["42", "0.5", ".25", "007", "123456789012345678901234567890"] {
        assert!(
            lexemes.iter().any(|l| l == literal),
            "{literal} missing from {lexemes:?}"
        );
    }
    assert_eq!(
        lexemes.first().map(String::as_str),
        Some("42"),
        "{lexemes:?}"
    );
    assert_eq!(
        lexemes.iter().filter(|l| *l == "0.000001").count(),
        1,
        "{lexemes:?}"
    );
    // The fixture is accepted: it lexes, parses and validates without reports.
    assert_eq!(diagnostics(LEXPARSE_NUMBERS), Vec::new());
}

// --------------------------------------------------- validate_func_values

#[test]
fn validate_func_values_empty_arrow_body_reaches_the_validator_as_an_empty_src() {
    // The fixture's fourth line spells an arrow whose body is empty once
    // trimmed. The reference lexes that body as a FUNC token with empty text
    // (no lexer error), carries `{"type":"Func","src":""}` into the AST, and
    // leaves the body's validity to the validator.
    let tokens = lex(VALIDATE_FUNC_VALUES).expect("the fixture lexes");
    // The diagnostic-reporting entry point agrees: `lex` is its `Ok` arm.
    let diagnosed =
        lex_with_diagnostics(VALIDATE_FUNC_VALUES).expect("the fixture lexes without a diagnostic");
    let line4: Vec<(TokenType, &str)> = tokens
        .iter()
        .filter(|t| t.line == Some(4.0))
        .map(|t| (t.kind, t.lexeme.as_str()))
        .collect();
    assert!(
        line4.contains(&(TokenType::Func, "")),
        "the empty arrow body is a FUNC token with empty text: {line4:?}"
    );
    // Its body start is column 38, two characters past `=> `.
    let empty = tokens
        .iter()
        .find(|t| t.kind == TokenType::Func && t.lexeme.is_empty())
        .expect("an empty FUNC token");
    assert_eq!((empty.line, empty.col), (Some(4.0), Some(38.0)));
    // Nothing is dropped: 214 tokens, first line `time * 2`.
    assert_eq!(tokens.len(), 214, "{:?}", tokens.len());
    assert_eq!(diagnosed.len(), tokens.len(), "both entry points agree");

    // The AST and validated stages both keep the empty source text.
    let registry = Registry::with_catalog();
    let ast = parse_with_options(&tokens, &registry, &ParseOptions::default())
        .expect("the fixture parses");
    let kwargs = ast.get("plans").as_array().expect("plans")[1]
        .get("chain")
        .as_array()
        .expect("chain")[0]
        .get("kwargs");
    assert_eq!(kwargs.get("octaves").get("src").as_str(), Some("time +"));
    assert_eq!(kwargs.get("scaleX").get("src").as_str(), Some(""));

    let out = crate::validator::validate(&ast, &registry).expect("validate returns a result");
    let args = out.get("plans").as_array().expect("plans")[1]
        .get("chain")
        .as_array()
        .expect("chain")[0]
        .get("args");
    // The empty body is not clamped to the 1..=100 range: min stays 1, max 100,
    // and the `_ast` keeps the empty Func source.
    assert_eq!(
        args.get("scaleX").get("min").to_json(),
        Some("1".to_owned())
    );
    assert_eq!(
        args.get("scaleX").get("max").to_json(),
        Some("100".to_owned())
    );
    let scale_x_ast = args.get("scaleX").get("_ast");
    assert_eq!(scale_x_ast.get("type").as_str(), Some("Func"));
    assert_eq!(scale_x_ast.get("src").as_str(), Some(""));

    // The diagnostics are the reference's ten, in source order. The dangling
    // `time +` on octaves is the first error, and S007 for the deprecated
    // `blendMode` tex is the only other non-error.
    let found = diagnostics_of(&out);
    let codes: Vec<&str> = found.iter().map(|(c, _)| c.as_str()).collect();
    // Spelled as one space-separated string so the assertion stays readable at
    // any width: the ten codes, in emitted order.
    let expected = "S001 S001 S007 S001 S001 S002 S001 S001 S001 S001";
    assert_eq!(codes, expected.split(' ').collect::<Vec<_>>(), "{found:?}");
    assert_eq!(found[0].1, "Invalid function for 'octaves': 'time +'");
    let severities: Vec<&str> = out.get("diagnostics").as_array().expect("diagnostics")[..]
        .iter()
        .map(|d| d.get("severity").as_str().unwrap_or("?"))
        .collect();
    let expected = "error error warning error error warning error error error error";
    assert_eq!(
        severities,
        expected.split(' ').collect::<Vec<_>>(),
        "{severities:?}"
    );
}

#[test]
fn validate_func_values_compile_graph_throws_err_compilation_failed() {
    // The stage after validate: `compileGraph` refuses the error diagnostics
    // with `{code: 'ERR_COMPILATION_FAILED', diagnostics}`, carrying all ten.
    let registry = Registry::with_catalog();
    let err = crate::compiler::compile_graph(
        VALIDATE_FUNC_VALUES,
        &registry,
        &crate::compiler::CompileOptions::default(),
    )
    .expect_err("the fixture has error diagnostics");
    let crate::error::JsError::Thrown(thrown) = err else {
        panic!("compile_graph throws the reference's diagnostics object: {err:?}");
    };
    assert_eq!(thrown.get("code").as_str(), Some("ERR_COMPILATION_FAILED"));
    let codes: Vec<String> = thrown
        .get("diagnostics")
        .as_array()
        .expect("diagnostics")
        .iter()
        .map(|d| d.get("code").as_str().unwrap_or("?").to_owned())
        .collect();
    assert_eq!(codes.len(), 10, "{codes:?}");
    let expected = "S001 S001 S007 S001 S001 S002 S001 S001 S001 S001";
    assert_eq!(
        codes,
        expected.split(' ').map(str::to_owned).collect::<Vec<_>>(),
        "{codes:?}"
    );
}

// ------------------------------------------------------------- validate_osc

#[test]
fn validate_osc_reports_each_bad_field_once_in_source_order() {
    let found = diagnostics(VALIDATE_OSC);
    let codes: Vec<&str> = found.iter().map(|(c, _)| c.as_str()).collect();
    assert_eq!(
        codes,
        [
            "S002", "S002", "S001", "S003", "S001", "S002", "S002", "S002", "S002", "S001", "S005",
            "S002",
        ],
        "{found:?}"
    );
    // Type: a number outside oscKind's 0..=6 and a bare ident both resolve to no
    // enum value; a string literal is never a legal type.
    assert_eq!(
        found[0].1,
        "osc() type must resolve to a supported enum value: '9'"
    );
    assert_eq!(
        found[2].1,
        "String literal not allowed for osc() type: 'sine'"
    );
    // Speed: an undefined ident is an automation source, a string literal is
    // refused, a comma list is not a number, and a member path resolves to a
    // non-number.
    assert_eq!(
        found[3].1,
        "Undefined automation source 'bogus' for osc() speed"
    );
    assert_eq!(
        found[5].1,
        "osc() speed must be a number or automation source: '1,1,1,1'"
    );
    assert_eq!(
        found[6].1,
        "osc() speed must resolve to a finite number: 'foo.bar'"
    );
    // Offset and seed keep their own field names in the message.
    assert_eq!(
        found[7].1,
        "osc() offset must resolve to a finite number: 'synth.noise'"
    );
    assert_eq!(
        found[8].1,
        "osc() seed must be a number or automation source: '[Binary]'"
    );
    // A palette member is not an oscKind value either.
    assert_eq!(
        found[11].1,
        "osc() type must resolve to a supported enum value: 'palette.sherbet'"
    );
}

// ------------------------------------------------------- validate_var_clone

#[test]
fn validate_var_clone_reports_non_finite_ints_then_clamps_the_ranges() {
    let found = diagnostics(VALIDATE_VAR_CLONE);
    let codes: Vec<&str> = found.iter().map(|(c, _)| c.as_str()).collect();
    // Three S016 (NaN, Infinity, -Infinity on an integer parameter), then two
    // S002 clamps, in source order.
    assert_eq!(codes, ["S016", "S016", "S016", "S002", "S002"], "{found:?}");
    assert_eq!(
        found[0].1,
        "Integer parameter 'octaves' in noise() requires a finite number (got NaN)"
    );
    assert_eq!(
        found[1].1,
        "Integer parameter 'seed' in noise() requires a finite number (got Infinity)"
    );
    assert_eq!(
        found[2].1,
        "Integer parameter 'speed' in noise() requires a finite number (got -Infinity)"
    );
    // `-Infinity` keeps JS's `Number.prototype.toString()` spelling, not
    // Rust's `-inf`.
    for (_, message) in &found {
        assert!(!message.contains("inf"), "{message}");
    }
    assert_eq!(
        found[3].1,
        "Argument out of range for 'octaves' in noise() (got 0, clamped to 1)"
    );
    // A huge literal is printed in JS exponential form: 1e+24, not 1e24.
    assert_eq!(
        found[4].1,
        "Argument out of range for 'scaleX' in noise() (got 1e+24, clamped to 100)"
    );
}
