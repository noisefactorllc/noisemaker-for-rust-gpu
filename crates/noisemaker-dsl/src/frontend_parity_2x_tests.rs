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

/// `(code, message)` of the lexer failure of `src`.
fn lex_failure(src: &str) -> (String, String) {
    let err = lex_with_diagnostics(src).expect_err("src is rejected by the lexer");
    let diag = err.diagnostic.expect("rejection carries a diagnostic");
    (diag.code.to_owned(), diag.message)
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
fn validate_func_values_empty_arrow_body_is_l001_at_the_body_start() {
    // The fixture's fourth line spells an arrow whose body is empty once
    // trimmed; the frontend rejects it in the lexer, at the body's own start
    // (line 4, column 44), before any validator runs.
    let (code, message) = lex_failure(VALIDATE_FUNC_VALUES);
    assert_eq!(code, "L001");
    assert_eq!(message, "Empty arrow function body");
    let err = lex_with_diagnostics(VALIDATE_FUNC_VALUES).expect_err("rejected");
    let location = err
        .diagnostic
        .and_then(|d| d.location)
        .expect("the rejection carries a location");
    assert_eq!((location.line, location.column), (4.0, 44.0));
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
