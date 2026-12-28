//! Lone-CR handling of comments and the uniform directive layout order.
//!
//! The lexer counts CR as one column, never a line break, so a `//` comment
//! ends only at LF and a `/* */` comment crosses lone CRs untouched (see
//! `lexer.rs`'s `dsl_line_endings_cr_is_a_column_and_lf_breaks_lines`). These
//! tests pin that comment stripping leaves the surrounding tokens, the
//! re-emitted comment text, the directive layout order and the compiled passes
//! intact for sources whose only line breaks are lone CRs, CRLF, or LF.

use crate::compiler::{CompileOptions, compile_graph};
use crate::lexer::{self, TokenType};
use crate::unparser::{self, UnparseOptions};
use crate::{Registry, Value, compile};

/// Code tokens only: the comments stripped, so two spellings can be compared.
fn code(src: &str) -> Vec<(TokenType, String)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .filter(|t| t.kind != TokenType::Comment)
        .map(|t| (t.kind, t.lexeme))
        .collect()
}

/// Comments only, in source order.
fn comments(src: &str) -> Vec<String> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .filter(|t| t.kind == TokenType::Comment)
        .map(|t| t.lexeme)
        .collect()
}

/// Scanner coordinates (`line`/`col`), the fields CR bookkeeping moves.
fn places(src: &str) -> Vec<(String, usize, usize)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .map(|t| {
            (
                t.lexeme,
                t.line.expect("line") as usize,
                t.col.expect("col") as usize,
            )
        })
        .collect()
}

/// Offsets-derived positions (`position`), for agreement with `places`.
fn positions(src: &str) -> Vec<(String, usize, usize)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .map(|t| {
            let p = t.position.expect("position");
            (t.lexeme, p.line as usize, p.column as usize)
        })
        .collect()
}

/// Unparse the stage-1 program. The catalog registry is required: with an
/// empty one the effect calls are unresolvable and vanish from the output.
fn unparse(source: &str) -> String {
    let registry = Registry::with_catalog();
    let stage1 = compile(source, &registry).expect("compile");
    assert_eq!(
        stage1.get("diagnostics").as_array().map(Vec::len),
        Some(0),
        "unexpected diagnostics for {source:?}"
    );
    unparser::unparse(&stage1, &Value::Null, &UnparseOptions::default(), &registry)
        .expect("unparse")
}

/// The compiled graph's `passes`, so a changed program is visible.
fn passes(source: &str) -> String {
    let graph = compile_graph(
        source,
        &Registry::with_catalog(),
        &CompileOptions::default(),
    )
    .unwrap_or_else(|err| panic!("compile_graph failed for {source:?}: {err:?}"));
    let text = graph
        .get("passes")
        .to_json()
        .unwrap_or_else(|| panic!("graph has no `passes` for {source:?}"));
    assert!(
        text.starts_with('[') && text.len() > 2,
        "empty `passes` for {source:?}: {text:?}"
    );
    text
}

#[test]
fn cr_comment_line_comment_does_not_end_at_lone_cr() {
    // A lone CR is not a line break: the comment swallows `a()` up to the LF.
    assert_eq!(
        lexer::lex("x\r// note\ra()\nread(o0)")
            .expect("lex")
            .into_iter()
            .map(|t| (t.kind, t.lexeme))
            .collect::<Vec<_>>(),
        [
            (TokenType::Ident, "x".to_owned()),
            (TokenType::Comment, "// note\ra()".to_owned()),
            (TokenType::Ident, "read".to_owned()),
            (TokenType::LParen, "(".to_owned()),
            (TokenType::OutputRef, "o0".to_owned()),
            (TokenType::RParen, ")".to_owned()),
            (TokenType::Eof, String::new()),
        ]
    );
    // The comment is one token on line 1; `read` starts line 2, column 1.
    assert_eq!(
        places("x\r// note\ra()\nread(o0)"),
        [
            ("x".to_owned(), 1, 1),
            ("// note\ra()".to_owned(), 1, 3),
            ("read".to_owned(), 2, 1),
            ("(".to_owned(), 2, 5),
            ("o0".to_owned(), 2, 6),
            (")".to_owned(), 2, 8),
            (String::new(), 2, 9),
        ]
    );
    // Both coordinate sources agree about the lone CR being one column.
    assert_eq!(
        places("x\r// note\ra()\nread(o0)"),
        positions("x\r// note\ra()\nread(o0)")
    );
}

#[test]
fn cr_comment_lone_cr_stays_one_column_around_block_comments() {
    // A lone CR is one column: `b` is on line 1, eleven columns in, after the
    // block comment; `c` moves to line 2 only at the LF.
    assert_eq!(
        places("a\r/* c */\rb\nc"),
        [
            ("a".to_owned(), 1, 1),
            ("/* c */".to_owned(), 1, 3),
            ("b".to_owned(), 1, 11),
            ("c".to_owned(), 2, 1),
            (String::new(), 2, 2),
        ]
    );
    // The LF spelling really does start new lines; a lexer that treated CR as a
    // line break would report 2/3/4 here too, which is the regression.
    assert_eq!(
        places("a\n/* c */\nb\nc"),
        [
            ("a".to_owned(), 1, 1),
            ("/* c */".to_owned(), 2, 1),
            ("b".to_owned(), 3, 1),
            ("c".to_owned(), 4, 1),
            (String::new(), 4, 2),
        ]
    );
    // Stripping the comments leaves the code tokens identical, in order.
    assert_eq!(code("a\r/* c */\rb\rc"), code("a\n/* c */\nb\nc"));
    assert_eq!(positions("a\r/* c */\rb\nc"), places("a\r/* c */\rb\nc"));
}

#[test]
fn cr_comment_crlf_line_comment_keeps_code_tokens_cr_free() {
    // CRLF is one line break, so the `//` comment ends at the LF; its lexeme is
    // the slice up to that LF and therefore keeps the CR (verbatim lexemes).
    let crlf = "search synth\r\n// lead\r\nseed 3\r\nnoise().write(o0)\r\nrender(o0)\r\n";
    let lf = crlf.replace("\r\n", "\n");
    assert_eq!(comments(crlf), ["// lead\r"]);
    // Stripping the comments leaves identical tokens, in identical order.
    assert_eq!(code(crlf), code(&lf));
    assert!(code(crlf).iter().all(|(_, lexeme)| !lexeme.contains('\r')));
    // The comment is re-emitted verbatim after `search`, so the CR stays inside
    // the comment text and never joins a code line. `str::lines` hides a
    // trailing CR, so split on LF to see it.
    let text = unparse(crlf);
    let lines: Vec<&str> = text.split('\n').collect();
    assert_eq!(lines[0], "search synth");
    assert_eq!(lines[1], "// lead\r");
    let seed = lines
        .iter()
        .position(|l| *l == "seed 3")
        .unwrap_or_else(|| panic!("{text:?}"));
    assert!(seed > 1, "{text:?}");
    assert!(code(&text).iter().all(|(_, lexeme)| !lexeme.contains('\r')));
    // Layout is the LF layout except for the comment's own CR.
    assert_eq!(text, unparse(&lf).replace("// lead\n", "// lead\r\n"));
    // Stripping the comment did not change the compiled program.
    assert_eq!(passes(crlf), passes(&lf));
}

#[test]
fn cr_comment_block_comment_keeps_tokens_and_order() {
    let cr = "search synth\r/* one\rtwo */\rnoise().write(o0)\r\nrender(o0)\r\n";
    let lf = "search synth\n/* one\ntwo */\nnoise().write(o0)\nrender(o0)\n";
    // The block comment crosses the lone CRs: with comments dropped, the
    // lone-CR text lexes exactly like the all-LF spelling, in the same order.
    assert_eq!(code(cr), code(lf));
    let observed = code(cr);
    assert!(
        observed
            .iter()
            .any(|(k, l)| *k == TokenType::Render && l == "render")
    );
    let lexemes: Vec<&str> = observed
        .iter()
        .map(|(_, l)| l.as_str())
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        lexemes,
        [
            "search", "synth", "noise", "(", ")", ".", "write", "(", "o0", ")", "render", "(",
            "o0", ")"
        ]
    );
    // One COMMENT token spanning both lone CRs, not two.
    assert_eq!(comments(cr), ["/* one\rtwo */"]);
    // The lone CR is whitespace: `noise` stays on line 1, just further right.
    let noise = places(cr)
        .into_iter()
        .find(|(l, _, _)| l == "noise")
        .expect("noise token");
    // `search synth\r/* one\rtwo */\rnoise`: each CR is one column, so the
    // block comment and its CRs occupy columns 13-27 and `noise` starts at 28.
    assert_eq!((noise.1, noise.2), (1, 28), "{noise:?}");
    // Same compiled program either way.
    assert_eq!(passes(cr), passes(lf));
}

#[test]
fn cr_comment_unparse_keeps_uniform_directive_layout_order() {
    let cr = "search synth, mixer\r/* lead */\rshaders 1.0\r\nseed 7\r\nnoise().write(o0)\r\nrender(o0)\r\n";
    let lf =
        "search synth, mixer\n/* lead */\nshaders 1.0\nseed 7\nnoise().write(o0)\nrender(o0)\n";
    let text = unparse(cr);
    // The lone-CR spelling lays out exactly like the LF spelling: comments are
    // re-emitted, so nothing is stripped away by the layout pass.
    assert_eq!(text, unparse(lf));
    let lines: Vec<&str> = text.lines().collect();
    let at = |prefix: &str| {
        lines
            .iter()
            .position(|l| l.starts_with(prefix))
            .unwrap_or_else(|| panic!("no {prefix:?} in {text:?}"))
    };
    let (search, shaders, seed) = (at("search "), at("shaders "), at("seed "));
    // Uniform layout order, whatever line ending the source used.
    assert!(search < shaders && shaders < seed, "{text}");
    let directives: Vec<&str> = lines
        .iter()
        .filter(|l| l.starts_with("search ") || l.starts_with("shaders ") || l.starts_with("seed "))
        .copied()
        .collect();
    assert_eq!(
        directives,
        ["search synth, mixer", "shaders 1.0", "seed 7"],
        "{text}"
    );
    // The comment survives the lone CR and sits between `search` and `shaders`.
    assert_eq!(lines[search + 1], "/* lead */", "{text}");
    assert!(search < search + 1 && search + 1 < shaders, "{text}");
    assert_eq!(comments(&text), ["/* lead */"]);
    // Stripping the comments from both spellings gives the same token order.
    assert_eq!(code(&text), code(&unparse(lf)));
    assert_eq!(passes(cr), passes(lf));
}
