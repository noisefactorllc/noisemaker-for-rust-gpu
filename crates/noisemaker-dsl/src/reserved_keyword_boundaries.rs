//! Reserved keyword, boolean and keyword-prefix identifier boundaries.
//!
//! The lexer scans the maximal `[A-Za-z0-9_]` run and then matches that whole
//! lexeme against the reserved words, so a keyword is a token only when it
//! stands alone: `trueValue` and `let_1` are one identifier, never a keyword
//! followed by more text. The match is exact, so the lookup is case-sensitive
//! and `TRUE` or `Search` are ordinary identifiers.
//!
//! The expectations below are written out by hand rather than read from the
//! lexer's own table, so the tests pin the lexical contract instead of
//! restating the implementation.

use crate::lexer::{self, TokenType};

/// Every reserved word and boolean, in its canonical lowercase spelling.
const KEYWORDS: &[(&str, TokenType)] = &[
    ("let", TokenType::Let),
    ("render", TokenType::Render),
    ("write", TokenType::Write),
    ("write3d", TokenType::Write3d),
    ("true", TokenType::True),
    ("false", TokenType::False),
    ("if", TokenType::If),
    ("elif", TokenType::Elif),
    ("else", TokenType::Else),
    ("break", TokenType::Break),
    ("continue", TokenType::Continue),
    ("return", TokenType::Return),
    ("search", TokenType::Search),
    ("subchain", TokenType::Subchain),
];

/// The code tokens of `src` as `(type, lexeme)`, comments and EOF dropped.
fn tokens(src: &str) -> Vec<(TokenType, String)> {
    lexer::lex(src)
        .expect("lex")
        .into_iter()
        .filter(|t| t.kind != TokenType::Comment && t.kind != TokenType::Eof)
        .map(|t| (t.kind, t.lexeme))
        .collect()
}

/// `(type, lexeme)` pairs built from string slices.
fn want(pairs: &[(TokenType, &str)]) -> Vec<(TokenType, String)> {
    pairs.iter().map(|(k, l)| (*k, (*l).to_owned())).collect()
}

/// Each reserved keyword and boolean stands alone as its own token type.
#[test]
fn reserved_keywords_and_booleans_lex_as_keyword_tokens() {
    assert_eq!(
        tokens(
            "search subchain let render write write3d true false if elif else break continue return"
        ),
        want(&[
            (TokenType::Search, "search"),
            (TokenType::Subchain, "subchain"),
            (TokenType::Let, "let"),
            (TokenType::Render, "render"),
            (TokenType::Write, "write"),
            (TokenType::Write3d, "write3d"),
            (TokenType::True, "true"),
            (TokenType::False, "false"),
            (TokenType::If, "if"),
            (TokenType::Elif, "elif"),
            (TokenType::Else, "else"),
            (TokenType::Break, "break"),
            (TokenType::Continue, "continue"),
            (TokenType::Return, "return"),
        ])
    );
}

/// Keywords with a suffix or `_` are one identifier, never a split keyword.
#[test]
fn keyword_prefix_identifiers_lex_as_single_identifiers() {
    assert_eq!(
        tokens("trueValue falsehood searchPath let_1 renderTarget writeMode if_cond returnVal"),
        want(&[
            (TokenType::Ident, "trueValue"),
            (TokenType::Ident, "falsehood"),
            (TokenType::Ident, "searchPath"),
            (TokenType::Ident, "let_1"),
            (TokenType::Ident, "renderTarget"),
            (TokenType::Ident, "writeMode"),
            (TokenType::Ident, "if_cond"),
            (TokenType::Ident, "returnVal"),
        ])
    );
}

/// A keyword next to a look-alike identifier stays two whole tokens.
#[test]
fn keyword_and_prefix_identifier_stay_separate_tokens() {
    assert_eq!(
        tokens("true trueValue false falsehood"),
        want(&[
            (TokenType::True, "true"),
            (TokenType::Ident, "trueValue"),
            (TokenType::False, "false"),
            (TokenType::Ident, "falsehood"),
        ])
    );
}

/// The keyword lookup is case-sensitive: only lowercase spellings are keywords.
#[test]
fn keyword_lookup_is_case_sensitive() {
    assert_eq!(
        tokens("TRUE FALSE True Search Let"),
        want(&[
            (TokenType::Ident, "TRUE"),
            (TokenType::Ident, "FALSE"),
            (TokenType::Ident, "True"),
            (TokenType::Ident, "Search"),
            (TokenType::Ident, "Let"),
        ])
    );
}

/// Mixed-case spellings of the remaining keywords are identifiers too.
#[test]
fn case_sensitive_across_every_keyword() {
    for (keyword, _) in KEYWORDS {
        let upper = keyword.to_uppercase();
        let capitalized = {
            let mut chars = keyword.chars();
            let head = chars
                .next()
                .map(|c| c.to_uppercase().to_string())
                .unwrap_or_default();
            format!("{head}{}", chars.as_str())
        };
        assert_eq!(
            tokens(&upper),
            want(&[(TokenType::Ident, upper.as_str())]),
            "`{upper}` should be one identifier"
        );
        assert_eq!(
            tokens(&capitalized),
            want(&[(TokenType::Ident, capitalized.as_str())]),
            "`{capitalized}` should be one identifier"
        );
    }
}

/// No keyword is ever a prefix of another token's text: a letter or `_`
/// directly after the keyword keeps the whole run as one identifier.
#[test]
fn keyword_lexemes_are_never_truncated() {
    for (keyword, _) in KEYWORDS {
        let suffixed = format!("{keyword}x");
        assert_eq!(
            tokens(&suffixed),
            want(&[(TokenType::Ident, suffixed.as_str())]),
            "`{suffixed}` should be one identifier"
        );
        let underscored = format!("{keyword}_");
        assert_eq!(
            tokens(&underscored),
            want(&[(TokenType::Ident, underscored.as_str())]),
            "`{underscored}` should be one identifier"
        );
    }
}
