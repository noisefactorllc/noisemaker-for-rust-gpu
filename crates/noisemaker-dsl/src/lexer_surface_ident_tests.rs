//! Lexing of surface references, name-like tokens and unexpected characters.
//!
//! Parity with the reference scanner (`shaders/src/lang/lexer.js`, the
//! reference-token block and the fall-through at the end of `lex()`):
//!
//! * A surface reference matches only when the digits are not followed by
//!   `[A-Za-z0-9_]`, so `o0_foo` / `vol0_tmp` / `mesh0_hi` are plain names.
//! * Keyword and reference matching is case-sensitive lowercase, so `O0`,
//!   `Let` and `True` are `IDENT`, as are underscore-leading tokens.
//! * An out-of-range output reference (`o8`) is `L004` only standalone: as a
//!   name (`o8_custom`) it is `IDENT`, and as a member segment after `.` it is
//!   never range-checked.
//! * Any other symbol outside a string or comment is `L001` at its own
//!   position.

use crate::lexer::{DiagnosticError, TokenType, lex, lex_with_diagnostics};

fn kinds(src: &str) -> Vec<(String, String)> {
    lex(src)
        .unwrap_or_else(|err| panic!("lexing {src:?} failed: {err:?}"))
        .iter()
        .filter(|t| t.kind != TokenType::Eof)
        .map(|t| (t.kind.to_js_string(), t.lexeme.clone()))
        .collect()
}

fn lex_error(src: &str) -> DiagnosticError {
    lex_with_diagnostics(src).expect_err("lexing should fail")
}

/// `(code, message, (line, column))` of a failing source.
fn failure(src: &str) -> (String, String, (f64, f64)) {
    let err = lex_error(src);
    let diagnostic = err.diagnostic.expect("a structured diagnostic");
    let location = diagnostic.location.expect("a location");
    assert_eq!(diagnostic.stage, "lexer", "{src:?}");
    assert_eq!(diagnostic.severity, "error", "{src:?}");
    (
        diagnostic.code.to_owned(),
        diagnostic.message.clone(),
        (location.line, location.column),
    )
}

/// Every reference family's in-range forms stay references.
#[test]
fn surface_refs_match_at_their_own_prefixes() {
    let families: [(&str, &str); 8] = [
        ("o", "OUTPUT_REF"),
        ("s", "SOURCE_REF"),
        ("vol", "VOL_REF"),
        ("geo", "GEO_REF"),
        ("xyz", "XYZ_REF"),
        ("vel", "VEL_REF"),
        ("rgba", "RGBA_REF"),
        ("mesh", "MESH_REF"),
    ];
    for (prefix, want) in families {
        for index in 0..8 {
            let lexeme = format!("{prefix}{index}");
            assert_eq!(
                kinds(&lexeme),
                vec![(want.to_owned(), lexeme.clone())],
                "{lexeme:?}"
            );
        }
    }
}

/// A reference runs to its digits only when the next character cannot continue
/// an identifier; otherwise the whole run is one `IDENT`.
#[test]
fn surface_refs_do_not_match_before_an_identifier_part() {
    let cases = [
        ("o0_foo", "IDENT"),
        ("o0a", "IDENT"),
        ("s1_copy", "IDENT"),
        ("vol0_tmp", "IDENT"),
        ("geo1x", "IDENT"),
        ("xyz0_pos", "IDENT"),
        ("vel2_in", "IDENT"),
        ("rgba0_bg", "IDENT"),
        ("mesh0_hi", "IDENT"),
    ];
    for (src, want) in cases {
        assert_eq!(
            kinds(src),
            vec![(want.to_owned(), src.to_owned())],
            "{src:?} must lex as a single {want}"
        );
    }
}

/// The boundary holds across all eight indices of every family. A suffix digit
/// is part of the reference's digit run (`o00` is out of range, not a name).
#[test]
fn surface_refs_do_not_match_before_an_identifier_part_suffix() {
    for prefix in ["o", "s", "vol", "geo", "xyz", "vel", "rgba", "mesh"] {
        for index in 0..8 {
            for suffix in ["x", "_x", "X_9"] {
                let src = format!("{prefix}{index}{suffix}");
                assert_eq!(
                    kinds(&src),
                    vec![("IDENT".to_owned(), src.clone())],
                    "{src:?} must lex as a single IDENT"
                );
            }
        }
    }
}

/// A trailing reference at end of source has no following character, so the
/// boundary test passes vacuously.
#[test]
fn surface_refs_at_end_of_source_still_match() {
    assert_eq!(
        kinds("render(o0)"),
        vec![
            ("RENDER".to_owned(), "render".to_owned()),
            ("LPAREN".to_owned(), "(".to_owned()),
            ("OUTPUT_REF".to_owned(), "o0".to_owned()),
            ("RPAREN".to_owned(), ")".to_owned()),
        ]
    );
}

/// `o8`/`o9`/`o10` standalone are out-of-range `L004` at their own position.
#[test]
fn out_of_range_output_refs_raise_l004_standalone() {
    for (src, lexeme) in [("o8", "o8"), ("o9", "o9"), ("o10", "o10")] {
        let (code, message, (line, column)) = failure(src);
        assert_eq!(code, "L004", "{src:?}");
        assert_eq!(line, 1.0, "{src:?}");
        assert_eq!(column, 1.0, "{src:?}");
        assert!(
            message.contains(&format!("'{lexeme}' is out of range")),
            "{src:?}: {message}"
        );
    }
    // Same report inside an argument list, at the reference's column.
    let (code, _, (line, column)) = failure("render(o8)");
    assert_eq!((code.as_str(), line, column), ("L004", 1.0, 8.0));
}

/// An out-of-range spelling that continues as a name is a plain identifier.
#[test]
fn out_of_range_output_ref_suffix_lexes_as_ident() {
    for src in ["o8_custom", "o9_low", "o10_far"] {
        assert_eq!(
            kinds(src),
            vec![("IDENT".to_owned(), src.to_owned())],
            "{src:?}"
        );
    }
}

/// A member segment after `.` is not a surface reference, so no range check.
#[test]
fn output_ref_after_dot_is_a_member_segment() {
    assert_eq!(
        kinds("x.o8"),
        vec![
            ("IDENT".to_owned(), "x".to_owned()),
            ("DOT".to_owned(), ".".to_owned()),
            ("OUTPUT_REF".to_owned(), "o8".to_owned()),
        ]
    );
    // Also for a deep out-of-range index and for a source reference.
    assert_eq!(
        kinds("a.b.o12"),
        vec![
            ("IDENT".to_owned(), "a".to_owned()),
            ("DOT".to_owned(), ".".to_owned()),
            ("IDENT".to_owned(), "b".to_owned()),
            ("DOT".to_owned(), ".".to_owned()),
            ("OUTPUT_REF".to_owned(), "o12".to_owned()),
        ]
    );
    assert_eq!(
        kinds("x.s9"),
        vec![
            ("IDENT".to_owned(), "x".to_owned()),
            ("DOT".to_owned(), ".".to_owned()),
            ("SOURCE_REF".to_owned(), "s9".to_owned()),
        ]
    );
}

/// Underscore-leading and uppercase-initial runs are `IDENT`: keywords and
/// surface references are lowercase and case-sensitive.
#[test]
fn underscore_and_uppercase_tokens_lex_as_ident() {
    for src in [
        "_", "_a", "_0", "_o0", "O0", "S0", "Vol0", "Let", "True", "Render", "SEARCH", "Subchain",
    ] {
        assert_eq!(
            kinds(src),
            vec![("IDENT".to_owned(), src.to_owned())],
            "{src:?}"
        );
    }
    // The lowercase keywords themselves are still keywords.
    assert_eq!(kinds("let")[0].0, "LET");
    assert_eq!(kinds("true")[0].0, "TRUE");
    assert_eq!(kinds("render")[0].0, "RENDER");
}

/// Unexpected symbols outside strings and comments raise `L001` with the line
/// and column of the offending character.
#[test]
fn unexpected_symbols_raise_l001_at_their_position() {
    let cases = [
        ("@", "Unexpected character '@' at line 1 col 1", (1.0, 1.0)),
        ("$", "Unexpected character '$' at line 1 col 1", (1.0, 1.0)),
        ("~", "Unexpected character '~' at line 1 col 1", (1.0, 1.0)),
        (
            "let x = 1\n  @",
            "Unexpected character '@' at line 2 col 3",
            (2.0, 3.0),
        ),
        (
            "let x = 1\n\t$",
            "Unexpected character '$' at line 2 col 2",
            (2.0, 2.0),
        ),
        (
            "a ~ b",
            "Unexpected character '~' at line 1 col 3",
            (1.0, 3.0),
        ),
        (
            "\u{00a7}",
            "Unexpected character '\u{00a7}' at line 1 col 1",
            (1.0, 1.0),
        ),
        (
            "ab\u{2192}",
            "Unexpected character '\u{2192}' at line 1 col 3",
            (1.0, 3.0),
        ),
    ];
    for (src, message, (line, column)) in cases {
        let (code, got_message, (got_line, got_column)) = failure(src);
        assert_eq!(code, "L001", "{src:?}");
        assert_eq!(got_message, message, "{src:?}");
        assert_eq!((got_line, got_column), (line, column), "{src:?}");
    }
}

/// The same symbols inside a string, a line comment or a block comment are
/// content, not `L001`.
#[test]
fn unexpected_symbols_inside_strings_and_comments_are_content() {
    assert_eq!(
        kinds("\"@$~\" // @$~\n/* @$~ */"),
        vec![
            ("STRING".to_owned(), "@$~".to_owned()),
            ("COMMENT".to_owned(), "// @$~".to_owned()),
            ("COMMENT".to_owned(), "/* @$~ */".to_owned()),
        ]
    );
    // The scan resumes after them, so the next symbol still reports.
    let (code, message, (line, column)) = failure("\"@\" $");
    assert_eq!(code, "L001");
    assert_eq!(message, "Unexpected character '$' at line 1 col 5");
    assert_eq!((line, column), (1.0, 5.0));
}
