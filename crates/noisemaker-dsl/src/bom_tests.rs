//! A leading UTF-8 byte-order mark: DSL sources and JSON text.
//!
//! A file saved with a UTF-8 BOM decodes into a string that starts with
//! `U+FEFF`. That mark is not part of the program (or of the JSON text): it is
//! dropped before scanning, so neither the first identifier nor a diagnostic
//! column shifts.

use crate::lexer::{self, Location};
use crate::parser::{self, ParseOptions};
use crate::value::Value;
use crate::{Registry, compile};

/// A small program that lexes, parses and validates.
const PROGRAM: &str = "search synth\nnoise(scale: 2).write(o0)\nrender(o0)\n";

fn with_bom(text: &str) -> String {
    format!("\u{feff}{text}")
}

#[test]
fn bom_dsl_tokens_match_the_unmarked_source() {
    let plain = lexer::lex(PROGRAM).expect("lex");
    let marked = lexer::lex(&with_bom(PROGRAM)).expect("a leading mark is not a token");
    assert_eq!(marked.len(), plain.len());
    for (marked, plain) in marked.iter().zip(&plain) {
        assert_eq!(
            (marked.kind.clone(), &marked.lexeme, marked.line, marked.col),
            (plain.kind.clone(), &plain.lexeme, plain.line, plain.col)
        );
        let (m, p) = (
            marked.position.expect("position"),
            plain.position.expect("position"),
        );
        assert_eq!((m.line, m.column), (p.line, p.column));
    }
    // The mark is not program text: the first token starts the program at 1:1.
    let first = marked[0].position.expect("position");
    assert_eq!((first.line, first.column), (1, 1));
    // A source that is only a mark holds no tokens at all.
    let empty = lexer::lex("\u{feff}").expect("a lone mark is not a token");
    assert_eq!(empty.len(), 1);
    assert_eq!((empty[0].line, empty[0].col), (Some(1.0), Some(1.0)));
}

#[test]
fn bom_dsl_source_compiles_like_the_unmarked_source() {
    let registry = Registry::new();
    let plain = compile(PROGRAM, &registry).expect("plain compiles");
    let marked = compile(&with_bom(PROGRAM), &registry).expect("marked compiles");
    assert_eq!(marked.to_json(), plain.to_json());
}

#[test]
fn bom_dsl_lexer_diagnostic_columns_are_unshifted() {
    let err = lexer::lex_with_diagnostics(&with_bom("@")).expect_err("'@' does not lex");
    let diagnostic = err.diagnostic.expect("structured diagnostic");
    assert_eq!(diagnostic.code, "L001");
    assert_eq!(
        diagnostic.message,
        "Unexpected character '@' at line 1 col 1"
    );
    assert_eq!(
        diagnostic.location,
        Some(Location {
            line: 1.0,
            column: 1.0
        })
    );
}

#[test]
fn bom_dsl_parser_diagnostic_columns_are_unshifted() {
    let registry = Registry::new();
    let source = with_bom("search synth\ndiagProbe(; 1)\n");
    let tokens = lexer::lex_with_diagnostics(&source).expect("lex");
    let err = parser::parse_with_options(&tokens, &registry, &ParseOptions::default())
        .expect_err("an empty argument slot is a parse error");
    let diagnostic = err.diagnostic.expect("structured diagnostic");
    assert_eq!(diagnostic.code, "P001");
    assert_eq!(
        diagnostic.message,
        "Unexpected token SEMICOLON at line 2 col 11"
    );
    assert_eq!(
        diagnostic.location,
        Some(Location {
            line: 2.0,
            column: 11.0
        })
    );
}

#[test]
fn bom_json_text_parses() {
    let text = r#"{"a":[1,{"b":"c"}],"d":null}"#;
    let plain = Value::from_json(text).expect("json");
    let marked = Value::from_json(&with_bom(text)).expect("a leading mark is dropped");
    assert_eq!(marked.to_json(), plain.to_json());
    // Leading whitespace after the mark is still whitespace.
    assert_eq!(
        Value::from_json("\u{feff} 42").unwrap().as_f64(),
        Some(42.0)
    );
    // The mark only counts at the start: elsewhere it stays an error.
    assert!(Value::from_json("[1,\u{feff}2]").is_err());
    assert!(Value::from_json(" \u{feff}1").is_err());
}
