//! Program header directives: `seed` (`P011`), `gamut` (`P012`) and `shaders`
//! (`P014`).
//!
//! All three are header fields of the Program node
//! (`parser.rs`, `parse_seed_directive` / `parse_gamut_directive` /
//! `parse_shaders_directive`) and share one contract:
//!
//! * after `search <ns>` they parse in any combination and order, before any
//!   chain statement, and record `{value, loc}` on the program;
//! * before `search` they report `<keyword> directive must follow the search
//!   directive`;
//! * after a chain statement (plan, `let`, `part`, `render`) they report
//!   `<keyword> directive must appear before other statements`;
//! * a second directive of the same kind reports `Only one <keyword> directive
//!   is allowed per program`, checked before the value is read;
//! * a missing or out-of-range value reports the value rule for that directive.
//!
//! Each failing case also pins the code and the parser stage, so a regression
//! that reports the right message under the wrong code fails here.

use crate::lexer::{DiagnosticError, Location, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};
use crate::{Registry, Value};

fn parse(src: &str) -> Result<Value, DiagnosticError> {
    let tokens = lex_with_diagnostics(src).expect("lex");
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
}

fn parse_ok(src: &str) -> Value {
    parse(src).unwrap_or_else(|err| panic!("parse failed:\n{src}\n{err:?}"))
}

/// Asserts `src` fails with `code` and `message` (reported by `error_at`,
/// which appends the coordinate) at `line`:`column`.
fn assert_failure(src: &str, code: &str, message: &str, line: usize, column: usize) {
    let err = parse(src).expect_err("parse should fail");
    let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
    assert_eq!(diagnostic.code, code, "{src:?}");
    assert_eq!(diagnostic.stage, "parser", "{src:?}");
    assert_eq!(diagnostic.severity, "error", "{src:?}");
    assert_eq!(
        diagnostic.message,
        format!("{message} at line {line} col {column}"),
        "{src:?}"
    );
    assert_eq!(
        diagnostic.location,
        Some(Location {
            line: line as f64,
            column: column as f64,
        }),
        "{src:?}"
    );
}

const BODY: &str = "noise().write(o0)\nrender(o0)\n";

/// Reads `program[key].value` as a number.
fn header_number(program: &Value, key: &str) -> Option<f64> {
    program.get(key).get("value").as_f64()
}

/// Reads `program[key].value` as a string.
fn header_str<'a>(program: &'a Value, key: &str) -> Option<&'a str> {
    program.get(key).get("value").as_str()
}

#[test]
fn header_directives_parse_in_any_order_after_search() {
    // Every ordering of the three header directives, each with a chain body.
    let permutations = [
        (
            "seed 5\ngamut p3\nshaders 1.0\n",
            Some(5.0),
            Some("p3"),
            Some("1.0"),
        ),
        (
            "seed 5\nshaders 1.0\ngamut p3\n",
            Some(5.0),
            Some("p3"),
            Some("1.0"),
        ),
        (
            "gamut p3\nseed 5\nshaders 1.0\n",
            Some(5.0),
            Some("p3"),
            Some("1.0"),
        ),
        (
            "gamut p3\nshaders 1.0\nseed 5\n",
            Some(5.0),
            Some("p3"),
            Some("1.0"),
        ),
        (
            "shaders 1.0\nseed 5\ngamut p3\n",
            Some(5.0),
            Some("p3"),
            Some("1.0"),
        ),
        (
            "shaders 1.0\ngamut p3\nseed 5\n",
            Some(5.0),
            Some("p3"),
            Some("1.0"),
        ),
    ];
    for (headers, seed, gamut, shaders) in permutations {
        let src = format!("search synth\n{headers}{BODY}");
        let program = parse_ok(&src);
        assert_eq!(program.get("type").as_str(), Some("Program"), "{src:?}");
        assert_eq!(header_number(&program, "seed"), seed, "{src:?}");
        assert_eq!(header_str(&program, "gamut"), gamut, "{src:?}");
        assert_eq!(header_str(&program, "shaders"), shaders, "{src:?}");
        // The chain statement still lands in the program body.
        assert_eq!(
            program.get("plans").as_array().map(Vec::len),
            Some(1),
            "{src:?}"
        );
    }
}

#[test]
fn header_directives_parse_without_a_chain_statement() {
    // A header may end the program (nothing follows it but end of input), may
    // follow `render`, and all three may share a line separated by `;`.
    for src in [
        "search synth\nseed 0\ngamut p3\nshaders 1\n",
        "search synth\nshaders 1.0.353\nrender(o0)\n",
        "search synth\nseed 4294967295\nrender(o0)\n",
        "search synth\nseed 5;gamut p3;shaders 1.0;\nrender(o0)\n",
    ] {
        let program = parse_ok(src);
        assert_eq!(program.get("type").as_str(), Some("Program"), "{src:?}");
    }
    // Extreme seed values are preserved exactly.
    let program = parse_ok("search synth\nseed 4294967295\nrender(o0)\n");
    assert_eq!(header_number(&program, "seed"), Some(4294967295.0));
    let program = parse_ok("search synth\nseed 0\nrender(o0)\n");
    assert_eq!(header_number(&program, "seed"), Some(0.0));
}

#[test]
fn header_directives_before_search_report_matching_diagnostic() {
    for (code, keyword) in [("P011", "seed"), ("P012", "gamut"), ("P014", "shaders")] {
        let message = format!("'{keyword}' directive must follow the search directive");
        for src in [
            format!("{keyword} 1\nsearch synth\n{BODY}"),
            format!("{keyword} p3\nsearch synth\n{BODY}"),
            format!("{keyword} 1.0\nsearch synth\n{BODY}"),
            // Only a missing `search` separates them; the value is never read.
            format!("{keyword}\nsearch synth\n{BODY}"),
        ] {
            assert_failure(&src, code, &message, 1, 1);
        }
    }
}

#[test]
fn header_directives_after_chain_statements_report_matching_diagnostic() {
    for (code, keyword, value) in [
        ("P011", "seed", "5"),
        ("P012", "gamut", "p3"),
        ("P014", "shaders", "1.0"),
    ] {
        let message = format!("'{keyword}' directive must appear before other statements");
        for body in [
            "noise().write(o0)\n",
            "let x = 1\n",
            "part p { noise().write(o0) }\n",
        ] {
            let src = format!("search synth\n{body}{keyword} {value}\n");
            assert_failure(&src, code, &message, 3, 1);
        }
        // `render` ends the program, so a header after it is trailing text.
        // `shaders` is the one directive still recognised there and reports
        // the misordering rule; `seed` and `gamut` are past end of input.
        let src = format!("search synth\nrender(o0)\n{keyword} {value}\n");
        if keyword == "shaders" {
            assert_failure(&src, code, &message, 3, 1);
        } else {
            assert_failure(&src, "P001", "Expected end of input", 3, 1);
        }
    }
}

#[test]
fn duplicate_header_directives_report_matching_diagnostic() {
    for (code, keyword, value) in [
        ("P011", "seed", "5"),
        ("P012", "gamut", "p3"),
        ("P014", "shaders", "1.0"),
    ] {
        let message = format!("Only one {keyword} directive is allowed per program");
        for src in [
            format!("search synth\n{keyword} {value}\n{keyword} {value}\n{BODY}"),
            // Duplication is reported before the second value is validated.
            format!("search synth\n{keyword} {value}\n{keyword} oops\n{BODY}"),
        ] {
            assert_failure(&src, code, &message, 3, 1);
        }
        // ... and before the misordering rule, so a repeat after a chain
        // statement is still a duplicate, anchored at line 4.
        let src =
            format!("search synth\n{keyword} {value}\nnoise().write(o0)\n{keyword} {value}\n");
        assert_failure(&src, code, &message, 4, 1);
    }
}

#[test]
fn invalid_header_values_report_matching_diagnostic() {
    // `seed` accepts only a whole number from 0 to 4294967295.
    let seed_message = "The seed must be a whole number from 0 to 4294967295";
    for src in [
        "search synth\nseed -1\n",
        "search synth\nseed 1.5\n",
        "search synth\nseed 4294967296\n",
        "search synth\nseed oops\n",
        "search synth\nseed \"5\"\n",
    ] {
        // The offending value token is the anchor, not the `seed` keyword.
        assert_failure(src, "P011", seed_message, 2, 6);
    }
    // A headless `seed` reads whatever follows as its value.
    let err = parse("search synth\nseed\n").expect_err("parse should fail");
    let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
    assert_eq!(diagnostic.code, "P011");
    assert_eq!(diagnostic.stage, "parser");
    assert_eq!(diagnostic.severity, "error");
    assert!(
        diagnostic.message.starts_with(seed_message),
        "{}",
        diagnostic.message
    );

    // `gamut` accepts only the identifier `p3`.
    for src in [
        "search synth\ngamut srgb\n",
        "search synth\ngamut p2\n",
        "search synth\ngamut \"p3\"\n",
        "search synth\ngamut 3\n",
    ] {
        assert_failure(src, "P012", "The gamut must be p3", 2, 7);
    }

    // `shaders` accepts only a 1.x version pin.
    for (src, column) in [
        ("search synth\nshaders 2.0\n", 9),
        ("search synth\nshaders 0\n", 9),
        ("search synth\nshaders 1.0.0.1\n", 9),
        ("search synth\nshaders \"1.0\"\n", 9),
    ] {
        let err = parse(src).expect_err("parse should fail");
        let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
        assert_eq!(diagnostic.code, "P014", "{src:?}");
        assert_eq!(diagnostic.stage, "parser", "{src:?}");
        assert_eq!(diagnostic.severity, "error", "{src:?}");
        assert!(
            diagnostic.message.starts_with("The shaders version"),
            "{}",
            diagnostic.message
        );
        assert_eq!(
            diagnostic.location,
            Some(Location {
                line: 2.0,
                column: column as f64,
            }),
            "{src:?}"
        );
    }
    // A headless `shaders` reports the version rule too.
    let err = parse("search synth\nshaders\n").expect_err("parse should fail");
    let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
    assert_eq!(diagnostic.code, "P014");
    assert!(
        diagnostic.message.starts_with("The shaders version"),
        "{}",
        diagnostic.message
    );
}
