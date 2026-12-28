//! Repeated and misordered top-level directives.
//!
//! Each case pins the diagnostic code, message and location the parser reports
//! for a program that repeats one top-level directive (`search`, `seed`,
//! `render`, plus the other pragmas) or places one after chain statements.
//!
//! A program ends at its `render(...)` directive, so anything after it — a
//! second `render(...)` included — is trailing text and reports
//! "Expected end of input", not a duplicate-directive diagnostic. `shaders` is
//! the one exception: it is still recognised after `render(...)` and reports
//! the misordering rule (see [`directives_after_render_report_end_of_input`]).

use crate::Registry;
use crate::lexer::{DiagnosticError, Location, lex_with_diagnostics};
use crate::parser::{ParseOptions, parse_with_options};

fn parse_err(src: &str) -> DiagnosticError {
    let tokens = lex_with_diagnostics(src).expect("lex");
    parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
        .expect_err("parse should fail")
}

/// Asserts the failing program reports `code`, `message` at `line`:`column`.
fn assert_failure(src: &str, code: &str, message: &str, line: usize, column: usize) {
    let err = parse_err(src);
    let diagnostic = err.diagnostic.as_deref().expect("diagnostic attached");
    assert_eq!(diagnostic.code, code, "{src:?}");
    assert_eq!(diagnostic.stage, "parser", "{src:?}");
    assert_eq!(diagnostic.severity, "error", "{src:?}");
    assert_eq!(diagnostic.message, message, "{src:?}");
    assert_eq!(
        diagnostic.location,
        Some(Location {
            line: line as f64,
            column: column as f64,
        }),
        "{src:?}"
    );
}

#[test]
fn duplicate_search_directive_is_rejected_at_the_second_search() {
    for (src, line) in [
        (
            "search synth\nsearch synth\nnoise(seed: 1).write(o0)\nrender(o0)\n",
            2,
        ),
        ("search synth, mixer\nsearch synth\n", 2),
        ("search synth;\nsearch mixer;\n", 2),
        // The second directive is rejected before its namespace list is read.
        ("search synth\nsearch, mixer\n", 2),
        // A duplicate is reported before the "must appear before other
        // statements" rule, so the second search still anchors at its own token.
        ("search synth\nseed 5\nsearch synth\n", 3),
    ] {
        assert_failure(
            src,
            "P004",
            &format!("Only one search directive is allowed per program at line {line} col 1"),
            line,
            1,
        );
    }
}

#[test]
fn duplicate_seed_directive_is_rejected_at_the_second_seed() {
    for src in [
        "search synth\nseed 1\nseed 2\nnoise().write(o0)\nrender(o0)\n",
        "search synth\nseed 5\nseed 6\n",
        "search synth\nseed 1;\nseed 2;\n",
        // Duplication is reported before the second value is validated.
        "search synth\nseed 1\nseed oops\n",
    ] {
        assert_failure(
            src,
            "P011",
            "Only one seed directive is allowed per program at line 3 col 1",
            3,
            1,
        );
    }
    // Semicolons on one line keep the second `seed` at its authored column.
    assert_failure(
        "search synth\nseed 1;seed 2\n",
        "P011",
        "Only one seed directive is allowed per program at line 2 col 8",
        2,
        8,
    );
    // A duplicate is reported before the "must appear before other statements"
    // rule, so a repeated `seed` after a chain statement is still a duplicate.
    assert_failure(
        "search synth\nseed 1\nnoise().write(o0)\nseed 2\nrender(o0)\n",
        "P011",
        "Only one seed directive is allowed per program at line 4 col 1",
        4,
        1,
    );
}

#[test]
fn duplicate_render_call_reports_end_of_input_after_the_first_render() {
    for (src, line, column) in [
        (
            "search synth\nnoise().write(o0)\nrender(o0)\nrender(o0)\n",
            4,
            1,
        ),
        ("search synth\nrender(o0)\nrender(o1)\n", 3, 1),
        ("search synth\nrender(o0) render(o1)\n", 2, 12),
        ("search synth\nrender(o0);render(o1)\n", 2, 12),
        ("search synth\nrender(o0) // done\nrender(o1)\n", 3, 1),
        (
            "search synth\nnoise().write(o0)\nrender(o0)\n;render(o0)\n",
            4,
            2,
        ),
    ] {
        let message = format!("Expected end of input at line {line} col {column}");
        assert_failure(src, "P001", &message, line, column);
    }
}

#[test]
fn directives_after_chain_statements_report_misordering() {
    for (code, keyword, src) in [
        (
            "P004",
            "search",
            "search synth\nnoise(seed: 1).write(o0)\nsearch mixer\nrender(o0)\n",
        ),
        (
            "P004",
            "search",
            "search synth\nlet x = 1\nsearch mixer\nrender(o0)\n",
        ),
        (
            "P011",
            "seed",
            "search synth\nnoise(seed: 1).write(o0)\nseed 5\nrender(o0)\n",
        ),
        (
            "P011",
            "seed",
            "search synth\npart p { noise().write(o0) }\nseed 3\n",
        ),
        (
            "P012",
            "gamut",
            "search synth\nnoise().write(o0)\ngamut p3\nrender(o0)\n",
        ),
        (
            "P013",
            "migration",
            "search synth\nnoise().write(o0)\nmigration 2\nrender(o0)\n",
        ),
        (
            "P014",
            "shaders",
            "search synth\nnoise().write(o0)\nshaders 1.0\nrender(o0)\n",
        ),
    ] {
        let message =
            format!("'{keyword}' directive must appear before other statements at line 3 col 1");
        assert_failure(src, code, &message, 3, 1);
    }
}

/// Directives after `render(...)` are past the end of the program: the parser
/// reports "Expected end of input" rather than a directive-specific error.
#[test]
fn directives_after_render_report_end_of_input() {
    for (src, line) in [
        (
            "search synth\nnoise().write(o0)\nrender(o0)\nsearch synth\n",
            4,
        ),
        ("search synth\nnoise().write(o0)\nrender(o0)\ngamut p3\n", 4),
        (
            "search synth\nnoise().write(o0)\nrender(o0)\nmigration 3\n",
            4,
        ),
        // The shortest forms still anchor on the trailing directive's own line.
        ("search synth\nrender(o0)\nseed 5\n", 3),
        ("search synth\nrender(o0)\nsearch synth\n", 3),
    ] {
        let message = format!("Expected end of input at line {line} col 1");
        assert_failure(src, "P001", &message, line, 1);
    }
    // `shaders` is still recognised after `render(...)`, so it reports the
    // misordering rule instead of an end-of-input error.
    assert_failure(
        "search synth\nnoise().write(o0)\nrender(o0)\nshaders 1.0\n",
        "P014",
        "'shaders' directive must appear before other statements at line 4 col 1",
        4,
        1,
    );
}

/// The same repeated-directive programs fail identically on every run.
#[test]
fn repeated_directive_diagnostics_are_deterministic() {
    for src in [
        "search synth\nsearch synth\n",
        "search synth\nseed 1\nseed 2\n",
        "search synth\nrender(o0)\nrender(o0)\n",
        "search synth\nnoise().write(o0)\nseed 5\n",
        "search synth\nnoise().write(o0)\nsearch mixer\n",
    ] {
        let first = parse_err(src).diagnostic.expect("diagnostic");
        for _ in 0..3 {
            let again = parse_err(src).diagnostic.expect("diagnostic");
            assert_eq!(
                (again.code, again.message.clone(), again.location),
                (first.code, first.message.clone(), first.location),
                "{src:?}"
            );
        }
    }
}
