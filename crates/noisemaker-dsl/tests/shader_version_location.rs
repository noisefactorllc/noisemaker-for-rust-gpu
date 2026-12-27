//! The `shaders` directive's edition diagnostic must point at the numeric
//! version token (`P014` at 2:9 for `shaders 99`), not at the directive
//! keyword, and must keep the true source location across blank lines and
//! indentation.

use noisemaker_dsl::lexer::lex;
use noisemaker_dsl::parser::{ParseOptions, parse_with_options};
use noisemaker_dsl::{Registry, lexer};

fn parse_error(src: &str) -> lexer::Diagnostic {
    let tokens = lex(src).unwrap_or_else(|err| panic!("lex failed for:\n{src}\n{err}"));
    let err = parse_with_options(&tokens, &Registry::new(), &ParseOptions::default())
        .expect_err(&format!("expected parse error for:\n{src}"));
    *err.diagnostic.expect("expected structured diagnostic")
}

fn assert_p014_at(src: &str, line: f64, column: f64) -> lexer::Diagnostic {
    let diagnostic = parse_error(src);
    assert_eq!(diagnostic.code, "P014", "code for source:\n{src}");
    let location = diagnostic
        .location
        .unwrap_or_else(|| panic!("expected a location for source:\n{src}"));
    assert_eq!(
        (location.line, location.column),
        (line, column),
        "location for source:\n{src}"
    );
    diagnostic
}

#[test]
fn unsupported_edition_points_at_the_version_token() {
    let src = "search synth\nshaders 99\nnoise().write(o0)\nrender(o0)\n";
    let diagnostic = assert_p014_at(src, 2.0, 9.0);
    assert!(
        diagnostic.message.contains("99"),
        "message must retain the numeric version token, got: {}",
        diagnostic.message
    );
    let span = diagnostic.span.expect("expected a span");
    let start = src.find("99").expect("version token in source") as f64;
    assert_eq!((span.start, span.end), (start, start + 2.0));
}

#[test]
fn blank_lines_and_indentation_preserve_the_source_location() {
    assert_p014_at(
        "search synth\n\n    shaders 99\nnoise().write(o0)\nrender(o0)\n",
        3.0,
        13.0,
    );
    assert_p014_at(
        "search synth\n\n\n\t shaders 99\n\tnoise().write(o0)\n\trender(o0)\n",
        4.0,
        11.0,
    );
}

#[test]
fn other_unsupported_editions_report_the_version_token() {
    assert_p014_at(
        "search synth\nshaders 2\nnoise().write(o0)\nrender(o0)\n",
        2.0,
        9.0,
    );
    assert_p014_at(
        "search synth\nshaders 2.0.1\nnoise().write(o0)\nrender(o0)\n",
        2.0,
        9.0,
    );
}
