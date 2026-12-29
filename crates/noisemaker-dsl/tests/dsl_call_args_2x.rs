//! 2.x effect-call argument-list edge cases: trailing commas, duplicate
//! keywords, inline `/* ... */` comments, and unclosed-paren diagnostics.
//!
//! The reference parser (`shaders/src/lang/parser.js`) accepts a trailing comma
//! in an effect call's argument list for both keyword (`noise(scale: 2,
//! octaves: 3,)`) and positional (`noise(2, 3,)`) forms with no AST change,
//! keeps doubled commas (`noise(2,, 3)`) as errors, lets a repeated keyword
//! overwrite the earlier value (last wins), ignores inline block comments
//! anywhere in the list, and reports a located error when `)` never arrives.
//! Each test pins one of those contracts; positions come from the live parser.

use noisemaker_dsl::lexer::{DiagnosticError, lex_with_diagnostics};
use noisemaker_dsl::parser::{ParseOptions, parse_with_options};
use noisemaker_dsl::{Registry, Value};

fn parse(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src)?;
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

/// Whole-program AST with every `loc` removed, so two sources that differ only
/// in token columns compare equal.
fn strip_locs(value: &Value) -> Value {
    if let Some(items) = value.as_array() {
        let mut out = Value::array();
        {
            let dst = out.as_array_mut().expect("fresh array");
            for item in items {
                dst.push(strip_locs(item));
            }
        }
        return out;
    }
    if let Some(map) = value.as_object() {
        let mut out = Value::object();
        for (key, item) in map.iter() {
            if key == "loc" {
                continue;
            }
            out.set(key.clone(), strip_locs(item));
        }
        return out;
    }
    value.clone()
}

fn program(src: &str) -> Value {
    parse(src).unwrap_or_else(|err| panic!("parse failed:\n{src}\n{err:?}"))
}

/// The single call in `search synth\n<call>.write(o0)\nrender(o0)`.
fn call(src: &str) -> Value {
    let program = program(src);
    let call = program.get("plans").at(0).get("chain").at(0).clone();
    assert_eq!(call.get("type").as_str(), Some("Call"), "{src:?}");
    call
}

/// `search synth\n<body>.write(o0)\nrender(o0)`.
fn body(stmt: &str) -> String {
    format!("search synth\n{stmt}.write(o0)\nrender(o0)")
}

/// `search synth\n<stmt>` with nothing closing the program.
fn open(stmt: &str) -> String {
    format!("search synth\n{stmt}")
}

fn error_of(src: &str) -> DiagnosticError {
    match parse(src) {
        Ok(program) => panic!("expected a parse error for {src:?}, got {program:?}"),
        Err(err) => err,
    }
}

// ---------------------------------------------------------------- trailing commas

#[test]
fn keyword_trailing_comma_matches_plain_call() {
    let with = program(&body("noise(scale: 2, octaves: 3,)"));
    let without = program(&body("noise(scale: 2, octaves: 3)"));
    assert_eq!(strip_locs(&with), strip_locs(&without));

    let call = call(&body("noise(scale: 2, octaves: 3,)"));
    assert_eq!(call.get("args").as_array().map(Vec::len), Some(0));
    let kwargs = call.get("kwargs");
    assert_eq!(kwargs.get("scale").get("value").as_f64(), Some(2.0));
    assert_eq!(kwargs.get("octaves").get("value").as_f64(), Some(3.0));
}

#[test]
fn positional_trailing_comma_matches_plain_call() {
    let with = program(&body("noise(2, 3,)"));
    let without = program(&body("noise(2, 3)"));
    assert_eq!(strip_locs(&with), strip_locs(&without));

    let call = call(&body("noise(2, 3,)"));
    let args = call.get("args");
    assert_eq!(args.as_array().map(Vec::len), Some(2));
    assert_eq!(args.at(0).get("value").as_f64(), Some(2.0));
    assert_eq!(args.at(1).get("value").as_f64(), Some(3.0));
}

#[test]
fn trailing_comma_inside_nested_arguments() {
    let with = program(&body("blend(a: noise(1, 2,), b: solid(1,))"));
    let without = program(&body("blend(a: noise(1, 2), b: solid(1))"));
    assert_eq!(strip_locs(&with), strip_locs(&without));
}

#[test]
fn doubled_comma_stays_an_error() {
    let err = error_of(&body("noise(2,, 3)"));
    let diag = err.diagnostic.as_ref().expect("diagnostic");
    assert_eq!(diag.code, "P001", "{:?}", err.diagnostic);
    assert_eq!(diag.message, "Unexpected token COMMA at line 2 col 9");
    let loc = diag.location.as_ref().expect("location");
    assert_eq!((loc.line, loc.column), (2.0, 9.0));

    let err = error_of(&body("noise(scale: 2,, )"));
    let diag = err.diagnostic.as_ref().expect("diagnostic");
    assert_eq!(diag.code, "P001", "{:?}", err.diagnostic);
    assert_eq!(diag.message, "Unexpected token COMMA at line 2 col 16");
}

/// A block comment between the two commas does not make the empty argument
/// legal: the doubled comma is still reported on the second comma token.
#[test]
fn doubled_comma_with_a_comment_between_stays_an_error() {
    let err = error_of(&body("noise(scale: 2, /*c*/, )"));
    let diag = err.diagnostic.as_ref().expect("diagnostic");
    assert_eq!(diag.code, "P001", "{:?}", err.diagnostic);
    assert_eq!(diag.message, "Unexpected token COMMA at line 2 col 22");
}

/// A doubled comma is reported before the closing paren of a *positional*
/// list too, so the trailing-comma allowance cannot swallow it.
#[test]
fn doubled_comma_before_rparen_stays_an_error() {
    assert_eq!(
        diagnostic(&body("noise(2, 3,,)")),
        (
            "P001".to_owned(),
            2.0,
            12.0,
            "Unexpected token COMMA at line 2 col 12".to_owned()
        )
    );
    // `noise(2,,)` fails at the second comma as well, not at the `)` the
    // trailing-comma rule consumes.
    assert_eq!(
        diagnostic(&body("noise(2,,)")),
        (
            "P001".to_owned(),
            2.0,
            9.0,
            "Unexpected token COMMA at line 2 col 9".to_owned()
        )
    );
}

// ------------------------------------------------------------- duplicate keywords

#[test]
fn duplicate_keyword_last_wins() {
    let call = call(&body("noise(scale: 2, scale: 3)"));
    let kwargs = call.get("kwargs");
    assert_eq!(kwargs.get("scale").get("value").as_f64(), Some(3.0));
}

#[test]
fn duplicate_keyword_last_wins_over_three_values() {
    let call = call(&body("noise(scale: 1, scale: 2, scale: 3)"));
    let kwargs = call.get("kwargs");
    assert_eq!(kwargs.get("scale").get("value").as_f64(), Some(3.0));
    // The surviving value keeps the column of the *last* `scale:` value.
    assert_eq!(
        kwargs.get("scale").get("loc").get("col").as_f64(),
        Some(34.0)
    );
}

#[test]
fn duplicate_keyword_matches_the_single_keyword_ast() {
    let dup = program(&body("noise(scale: 2, scale: 3)"));
    let plain = program(&body("noise(scale: 3)"));
    assert_eq!(strip_locs(&dup), strip_locs(&plain));
}

#[test]
fn duplicate_keyword_with_a_comment_keeps_last_wins() {
    let dup = program(&body("noise(scale /*a*/: 2, scale: 3)"));
    let plain = program(&body("noise(scale: 3)"));
    assert_eq!(strip_locs(&dup), strip_locs(&plain));
}

// ------------------------------------------------------------ inline block comments

#[test]
fn block_comments_around_keyword_colon_value_and_paren() {
    let commented = program(&body(
        "noise(scale /*a*/ : /*b*/ 2, /*c*/ octaves /*d*/: 3 /*e*/, /*f*/)",
    ));
    let plain = program(&body("noise(scale: 2, octaves: 3)"));
    assert_eq!(strip_locs(&commented), strip_locs(&plain));
}

#[test]
fn block_comments_in_positional_arguments() {
    let commented = program(&body("noise(/*x*/2 /*p*/, /*q*/3 /*r*/)"));
    let plain = program(&body("noise(2, 3)"));
    assert_eq!(strip_locs(&commented), strip_locs(&plain));
}

#[test]
fn block_comment_before_rparen_without_comma() {
    let commented = program(&body("noise(scale: 2 /*z*/)"));
    let plain = program(&body("noise(scale: 2)"));
    assert_eq!(strip_locs(&commented), strip_locs(&plain));
}

#[test]
fn newline_after_trailing_comma_before_rparen() {
    let commented = program(&body("noise(scale: 2, octaves: 3,\n)"));
    let plain = program(&body("noise(scale: 2, octaves: 3)"));
    assert_eq!(strip_locs(&commented), strip_locs(&plain));
}

// ------------------------------------------------------- unclosed parenthesis errors

/// `(code, line, column, message)` of the parse error for `src`.
fn diagnostic(src: &str) -> (String, f64, f64, String) {
    let err = error_of(src);
    let diag = err.diagnostic.as_ref().expect("diagnostic");
    let loc = diag.location.as_ref().unwrap_or_else(|| {
        panic!("diagnostic without a location for {src:?}: {:?}", diag);
    });
    (
        diag.code.to_owned(),
        loc.line,
        loc.column,
        diag.message.clone(),
    )
}

#[test]
fn unclosed_call_at_eof_reports_eof_for_positional_arguments() {
    assert_eq!(
        diagnostic(&open("noise(2, 3,")),
        (
            "P001".to_owned(),
            2.0,
            12.0,
            "Unexpected token EOF at line 2 col 12".to_owned()
        )
    );
}

#[test]
fn unclosed_call_after_keyword_trailing_comma_reports_eof() {
    // Regression: the keyword form used to fail the positional/keyword mixing
    // check against the EOF token and report P007 "Cannot mix positional and
    // keyword arguments" instead of the missing argument.
    assert_eq!(
        diagnostic(&open("noise(scale: 2,")),
        (
            "P001".to_owned(),
            2.0,
            16.0,
            "Unexpected token EOF at line 2 col 16".to_owned()
        )
    );
}

#[test]
fn unclosed_call_after_trailing_comma_and_comment_reports_eof() {
    assert_eq!(
        diagnostic(&open("noise(scale: 2, /*c*/")),
        (
            "P001".to_owned(),
            2.0,
            22.0,
            "Unexpected token EOF at line 2 col 22".to_owned()
        )
    );
}

#[test]
fn unclosed_call_after_trailing_comma_and_newline_reports_eof() {
    assert_eq!(
        diagnostic(&open("noise(scale: 2,\n")),
        (
            "P001".to_owned(),
            3.0,
            1.0,
            "Unexpected token EOF at line 3 col 1".to_owned()
        )
    );
}

#[test]
fn unclosed_positional_call_after_comment_reports_eof() {
    assert_eq!(
        diagnostic(&open("noise(2, /*x*/")),
        (
            "P001".to_owned(),
            2.0,
            15.0,
            "Unexpected token EOF at line 2 col 15".to_owned()
        )
    );
}

/// No comma at all: the list ends where an argument should start, so the
/// missing `)` is reported at the token that is not a comma.
#[test]
fn missing_comma_inside_the_list_reports_the_missing_rparen() {
    assert_eq!(
        diagnostic(&open("noise(2 3")),
        (
            "P002".to_owned(),
            2.0,
            9.0,
            "Expect ')' at line 2 col 9".to_owned()
        )
    );
}

#[test]
fn unclosed_keyword_call_without_comma_reports_missing_rparen() {
    assert_eq!(
        diagnostic(&open("noise(scale: 2")),
        (
            "P002".to_owned(),
            2.0,
            15.0,
            "Expect ')' at line 2 col 15".to_owned()
        )
    );
}

#[test]
fn unclosed_call_before_the_next_statement_is_an_error() {
    assert_eq!(
        diagnostic(&open("noise(2,\nrender(o0)")),
        (
            "P001".to_owned(),
            3.0,
            1.0,
            "Unexpected token RENDER at line 3 col 1".to_owned()
        )
    );
}

#[test]
fn unclosed_call_before_the_next_statement_after_keyword_comma() {
    assert_eq!(
        diagnostic(&open("noise(scale: 2,\nrender(o0)")),
        (
            "P007".to_owned(),
            3.0,
            1.0,
            "Cannot mix positional and keyword arguments at line 3 col 1".to_owned()
        )
    );
}
