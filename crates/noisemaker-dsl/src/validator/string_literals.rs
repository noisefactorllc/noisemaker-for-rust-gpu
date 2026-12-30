//! Port of `lang/stringLiterals.js`.

/// `decodeJsonStringLiteralContent(raw)`: the raw content of a DSL string (the
/// lexer keeps escapes) decoded as a JSON string when it is one, else with the
/// small escape set the lexer accepts in single-quoted strings (unknown escapes
/// kept as written).
pub fn decode_json_string_literal_content(raw: &str) -> String {
    if let Some(decoded) = json_parse_string_content(raw) {
        return decoded;
    }
    let mut decoded = String::new();
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' || chars.peek().is_none() {
            decoded.push(c);
            continue;
        }
        let next = chars.next().expect("peeked");
        match next {
            '\'' => decoded.push('\''),
            '"' => decoded.push('"'),
            '\\' => decoded.push('\\'),
            'n' => decoded.push('\n'),
            'r' => decoded.push('\r'),
            't' => decoded.push('\t'),
            'b' => decoded.push('\u{8}'),
            'f' => decoded.push('\u{c}'),
            'v' => decoded.push('\u{b}'),
            '0' => decoded.push('\0'),
            other => {
                decoded.push('\\');
                decoded.push(other);
            }
        }
    }
    decoded
}

/// `JSON.parse('"' + raw + '"')`, or `None` when that throws.
fn json_parse_string_content(raw: &str) -> Option<String> {
    let mut units: Vec<u16> = Vec::new();
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return None,
            '\u{0}'..='\u{1f}' => return None,
            '\\' => match chars.next()? {
                '"' => units.push(0x22),
                '\\' => units.push(0x5C),
                '/' => units.push(0x2F),
                'b' => units.push(0x08),
                'f' => units.push(0x0C),
                'n' => units.push(0x0A),
                'r' => units.push(0x0D),
                't' => units.push(0x09),
                'u' => {
                    let hex: String = (0..4).map(|_| chars.next()).collect::<Option<String>>()?;
                    if !hex.chars().all(|h| h.is_ascii_hexdigit()) {
                        return None;
                    }
                    units.push(u16::from_str_radix(&hex, 16).ok()?);
                }
                _ => return None,
            },
            other => {
                let mut buf = [0u16; 2];
                units.extend_from_slice(other.encode_utf16(&mut buf));
            }
        }
    }
    // A lone surrogate escape decodes to a lone surrogate in JavaScript, which a
    // Rust string cannot hold; the replacement character stands for it.
    Some(String::from_utf16_lossy(&units))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoding() {
        assert_eq!(decode_json_string_literal_content(r#"a\"b"#), "a\"b");
        assert_eq!(decode_json_string_literal_content(r"A"), "A");
        assert_eq!(decode_json_string_literal_content(r"it\'s"), "it's");
        assert_eq!(decode_json_string_literal_content(r"\q"), r"\q");
        assert_eq!(decode_json_string_literal_content("tab\there"), "tab\there");
        assert_eq!(decode_json_string_literal_content(r"x\"), r"x\");
    }

    /// The JSON branch is all-or-nothing: a *bare* `"` or a raw control character
    /// anywhere makes `JSON.parse` throw, and the whole content then goes through
    /// the single-quoted decoder. The two branches agree on the escapes they
    /// share (`\n`, `\t`, `\b`, `\f`, ...) and part company on the JSON-only ones
    /// — the solidus, `\uXXXX` and any unknown escape — which the fallback keeps
    /// as written.
    #[test]
    fn fallback_redecodes_content_json_rejected() {
        // JSON branch: the solidus decodes, and `\uXXXX` becomes a character.
        assert_eq!(decode_json_string_literal_content(r"a\/b"), "a/b");
        assert_eq!(decode_json_string_literal_content(r"\b\f"), "\u{8}\u{c}");
        assert_eq!(decode_json_string_literal_content(r"\u00e9"), "é");

        // A bare quote is not JSON, so the fallback takes over. The shared
        // escapes still decode to the same characters, so both spellings agree.
        assert_eq!(decode_json_string_literal_content(r#"a\tb"c"#), "a\tb\"c");
        assert_eq!(decode_json_string_literal_content(r#"a\tb\"c"#), "a\tb\"c");
        assert_eq!(decode_json_string_literal_content("\"abc"), "\"abc");

        // On the fallback path the JSON-only escapes stay as written; this is
        // where the two branches visibly differ.
        assert_eq!(decode_json_string_literal_content(r#"a\/b"c"#), r#"a\/b"c"#);
        assert_eq!(
            decode_json_string_literal_content(r#"a\u00e9"c"#),
            r#"a\u00e9"c"#
        );
        assert_eq!(decode_json_string_literal_content(r#"a\qb"c"#), r#"a\qb"c"#);

        // A raw control character is likewise not JSON, and the fallback copies
        // it through unchanged; a raw newline is legal content for the lexer.
        assert_eq!(decode_json_string_literal_content("a\tb"), "a\tb");
        assert_eq!(decode_json_string_literal_content("\0x"), "\0x");
        assert_eq!(decode_json_string_literal_content("l1\nl2"), "l1\nl2");
    }

    /// `\uXXXX` is a JSON escape only, and it is the one route to characters
    /// that have no literal spelling here — including a surrogate pair.
    #[test]
    fn unicode_escapes_decode_bmp_and_astral_characters() {
        assert_eq!(decode_json_string_literal_content(r"\u00e9"), "é");
        assert_eq!(decode_json_string_literal_content(r"\u00E9"), "é");
        assert_eq!(decode_json_string_literal_content(r"\u65e5\u672c"), "日本");
        assert_eq!(decode_json_string_literal_content(r"\u0000"), "\0");
        assert_eq!(decode_json_string_literal_content(r"\uD83D\uDE00"), "😀");
        // The escaped characters sit among plain ones without disturbing them.
        assert_eq!(
            decode_json_string_literal_content(r"caf\u00e9 \uD83D\uDE00"),
            "café 😀"
        );
    }

    /// A lone surrogate escape has no Rust character to become; the reference
    /// keeps a lone UTF-16 unit, so the lossy replacement character stands in
    /// for it rather than the call failing or dropping the escape.
    #[test]
    fn lone_surrogate_escape_becomes_a_replacement_character() {
        assert_eq!(decode_json_string_literal_content(r"\uD800"), "\u{FFFD}");
        assert_eq!(decode_json_string_literal_content(r"\uD800x"), "\u{FFFD}x");
        // Reversed, the pair cannot join either and both halves are lone.
        assert_eq!(
            decode_json_string_literal_content(r"\uDE00\uD83D"),
            "\u{FFFD}\u{FFFD}"
        );
    }

    /// A malformed `\u` escape makes the JSON parse throw, and the fallback then
    /// keeps it as written — it does not decode a prefix or eat characters.
    #[test]
    fn malformed_unicode_escape_falls_back_verbatim() {
        // Too few hex digits.
        assert_eq!(decode_json_string_literal_content(r"\u12"), r"\u12");
        assert_eq!(decode_json_string_literal_content(r"a\u1"), r"a\u1");
        // Non-hex digit inside the four.
        assert_eq!(decode_json_string_literal_content(r"\u12G4"), r"\u12G4");
        assert_eq!(decode_json_string_literal_content(r"\uZZZZ"), r"\uZZZZ");
        // An upper-case hex *letter* is fine, only a non-hex one is not.
        assert_eq!(decode_json_string_literal_content(r"\uABCD"), "\u{ABCD}");
        // A `u` with nothing after it is a dangling escape at the end.
        assert_eq!(decode_json_string_literal_content(r"x\u"), r"x\u");
    }

    /// Every escape the single-quoted set knows, one at a time.
    #[test]
    fn single_quoted_escape_set_is_complete() {
        for (raw, expected) in [
            (r"\'", "'"),
            (r#"\""#, "\""),
            (r"\\", "\\"),
            (r"\n", "\n"),
            (r"\r", "\r"),
            (r"\t", "\t"),
            (r"\b", "\u{8}"),
            (r"\f", "\u{c}"),
            (r"\v", "\u{b}"),
            (r"\0", "\0"),
            // Not in the set: kept with its backslash. (`\/` is *not* here: the
            // solidus is a JSON escape, so it never reaches the fallback.)
            (r"\a", r"\a"),
            (r"\x41", r"\x41"),
            (r"\U00e9", r"\U00e9"),
        ] {
            assert_eq!(
                decode_json_string_literal_content(raw),
                expected,
                "raw {raw:?}"
            );
        }
    }

    /// Backslashes at the end of the content, where there is no next character
    /// to escape: the trailing one is kept as written, so no input is lost.
    #[test]
    fn trailing_backslash_runs_are_kept_verbatim() {
        assert_eq!(decode_json_string_literal_content(""), "");
        assert_eq!(decode_json_string_literal_content(r"\"), r"\");
        assert_eq!(decode_json_string_literal_content(r"x\"), r"x\");
        // Pairs collapse, so an even run halves and an odd run leaves one.
        assert_eq!(decode_json_string_literal_content(r"\\"), r"\");
        assert_eq!(decode_json_string_literal_content(r"\\\\"), r"\\");
        assert_eq!(decode_json_string_literal_content(r"\\\"), r"\\");
        // Three backslashes: the first pair collapses, the third still escapes
        // what follows it, so the quote stays an escaped quote.
        assert_eq!(decode_json_string_literal_content(r"\\\'"), r"\'");
        // A backslash still escapes whatever follows it, so it can never
        // swallow more than one character.
        assert_eq!(decode_json_string_literal_content(r"\\n"), "\\n");
    }

    /// Content the lexer could not terminate is still handed here in some call
    /// paths, so ragged input must decode rather than panic, and non-ASCII
    /// characters must survive both branches untouched.
    #[test]
    fn ragged_and_non_ascii_content_decodes_without_panicking() {
        // An opening quote with no closing one, and a multibyte character after
        // a dangling escape.
        assert_eq!(decode_json_string_literal_content("\"l1\nl2"), "\"l1\nl2");
        assert_eq!(decode_json_string_literal_content("日本語\\"), "日本語\\");
        // UTF-16 offsets are not reused as byte offsets for non-ASCII content:
        // both branches hand back the same characters.
        let text = "café 😀 日本";
        assert_eq!(decode_json_string_literal_content(text), text);
        assert_eq!(
            decode_json_string_literal_content(r"caf\u{e9} \q"),
            r"caf\u{e9} \q"
        );
        // Long content with an escape pair straddling nothing in particular.
        let long = "a".repeat(4096);
        assert_eq!(
            decode_json_string_literal_content(&format!("{long}\\n")),
            format!("{long}\n")
        );
        assert_eq!(
            decode_json_string_literal_content(&format!("{long}\\")),
            format!("{long}\\")
        );
    }
}
