//! Port of `lang/lexer.js`: the lexer of the Polymorphic DSL.
//!
//! The reference scans a JavaScript string, so every index, length and column
//! here counts UTF-16 code units, as the reference does (`src[i]`, `src.length`,
//! `slice`). The source is converted to UTF-16 once and scanned by code unit.
//!
//! Tokens keep two coordinate systems, as the reference does:
//!
//! * `line`/`col`: the scanner's legacy bookkeeping, which drifts after some
//!   multiline tokens (a function token spanning lines inside parentheses, a
//!   string with an escaped newline). These are the enumerable token fields and
//!   appear in error messages and AST `loc` objects.
//! * `position`: the non-enumerable, source-derived `{line, column, start, end}`
//!   used for structured diagnostics.
//!
//! Errors carry the structured `diagnostic` the reference attaches to its
//! `SyntaxError`s as a non-enumerable property ([`DiagnosticError`]); [`lex`]
//! reports just the thrown error ([`JsError`]), as the parity oracle sees it.

use std::fmt;

use crate::diagnostics;
use crate::error::JsError;
use crate::js;
use crate::value::{Object, Value};

// --- token types --------------------------------------------------------------

/// A member of `Object.prototype` that `keywords[lexeme]` finds by inheritance.
///
/// The reference looks keywords up with `keywords[lexeme]` on a plain object
/// (`RESERVED_KEYWORDS`), so an identifier named like an `Object.prototype`
/// member reads that inherited, truthy member and the token's `type` becomes it:
/// a function (`constructor` reads `Object` itself) or, for `__proto__`,
/// `Object.prototype`. Such tokens match no token type in the parser, serialize
/// without `type` (functions) or with `type: {}` (`__proto__`), and stringify as
/// `function <name>() { [native code] }` or `[object Object]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InheritedMember {
    Constructor,
    DefineGetter,
    DefineSetter,
    HasOwnProperty,
    LookupGetter,
    LookupSetter,
    IsPrototypeOf,
    PropertyIsEnumerable,
    ToString,
    ValueOf,
    Proto,
    ToLocaleString,
}

impl InheritedMember {
    /// `Object.getOwnPropertyNames(Object.prototype)`, with the member each names.
    pub const ALL: [(&'static str, InheritedMember); 12] = [
        ("constructor", InheritedMember::Constructor),
        ("__defineGetter__", InheritedMember::DefineGetter),
        ("__defineSetter__", InheritedMember::DefineSetter),
        ("hasOwnProperty", InheritedMember::HasOwnProperty),
        ("__lookupGetter__", InheritedMember::LookupGetter),
        ("__lookupSetter__", InheritedMember::LookupSetter),
        ("isPrototypeOf", InheritedMember::IsPrototypeOf),
        (
            "propertyIsEnumerable",
            InheritedMember::PropertyIsEnumerable,
        ),
        ("toString", InheritedMember::ToString),
        ("valueOf", InheritedMember::ValueOf),
        ("__proto__", InheritedMember::Proto),
        ("toLocaleString", InheritedMember::ToLocaleString),
    ];

    /// The inherited member `keywords[name]` reads, if `name` names one.
    pub fn lookup(name: &str) -> Option<InheritedMember> {
        Self::ALL
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, member)| *member)
    }

    /// The name of the function the member holds (`None` for `__proto__`, which
    /// reads `Object.prototype`, an object).
    pub fn function_name(self) -> Option<&'static str> {
        Some(match self {
            InheritedMember::Constructor => "Object",
            InheritedMember::DefineGetter => "__defineGetter__",
            InheritedMember::DefineSetter => "__defineSetter__",
            InheritedMember::HasOwnProperty => "hasOwnProperty",
            InheritedMember::LookupGetter => "__lookupGetter__",
            InheritedMember::LookupSetter => "__lookupSetter__",
            InheritedMember::IsPrototypeOf => "isPrototypeOf",
            InheritedMember::PropertyIsEnumerable => "propertyIsEnumerable",
            InheritedMember::ToString => "toString",
            InheritedMember::ValueOf => "valueOf",
            InheritedMember::Proto => return None,
            InheritedMember::ToLocaleString => "toLocaleString",
        })
    }

    /// `String(member)`.
    pub fn to_js_string(self) -> String {
        match self.function_name() {
            Some(name) => format!("function {name}() {{ [native code] }}"),
            None => "[object Object]".to_owned(),
        }
    }

    /// The member as a value: a function, or `Object.prototype` (which has no own
    /// enumerable members, so it serializes as `{}`).
    pub fn to_value(self) -> Value {
        match self.function_name() {
            Some(_) => Value::Function(self.to_js_string()),
            None => Value::object(),
        }
    }
}

/// A token's `type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenType {
    Comment,
    OutputRef,
    SourceRef,
    VolRef,
    GeoRef,
    XyzRef,
    VelRef,
    RgbaRef,
    MeshRef,
    Hex,
    Func,
    Number,
    Dot,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Equal,
    Semicolon,
    Plus,
    Minus,
    Star,
    Slash,
    String,
    Ident,
    Let,
    Render,
    Write,
    Write3d,
    True,
    False,
    If,
    Elif,
    Else,
    Break,
    Continue,
    Return,
    Search,
    Subchain,
    Eof,
    /// A `type` read from `Object.prototype` (see [`InheritedMember`]).
    Inherited(InheritedMember),
}

impl TokenType {
    /// The reference's type string (`None` for an inherited member, which is not
    /// a string).
    pub fn name(self) -> Option<&'static str> {
        Some(match self {
            TokenType::Comment => "COMMENT",
            TokenType::OutputRef => "OUTPUT_REF",
            TokenType::SourceRef => "SOURCE_REF",
            TokenType::VolRef => "VOL_REF",
            TokenType::GeoRef => "GEO_REF",
            TokenType::XyzRef => "XYZ_REF",
            TokenType::VelRef => "VEL_REF",
            TokenType::RgbaRef => "RGBA_REF",
            TokenType::MeshRef => "MESH_REF",
            TokenType::Hex => "HEX",
            TokenType::Func => "FUNC",
            TokenType::Number => "NUMBER",
            TokenType::Dot => "DOT",
            TokenType::LParen => "LPAREN",
            TokenType::RParen => "RPAREN",
            TokenType::LBrace => "LBRACE",
            TokenType::RBrace => "RBRACE",
            TokenType::LBracket => "LBRACKET",
            TokenType::RBracket => "RBRACKET",
            TokenType::Comma => "COMMA",
            TokenType::Colon => "COLON",
            TokenType::Equal => "EQUAL",
            TokenType::Semicolon => "SEMICOLON",
            TokenType::Plus => "PLUS",
            TokenType::Minus => "MINUS",
            TokenType::Star => "STAR",
            TokenType::Slash => "SLASH",
            TokenType::String => "STRING",
            TokenType::Ident => "IDENT",
            TokenType::Let => "LET",
            TokenType::Render => "RENDER",
            TokenType::Write => "WRITE",
            TokenType::Write3d => "WRITE3D",
            TokenType::True => "TRUE",
            TokenType::False => "FALSE",
            TokenType::If => "IF",
            TokenType::Elif => "ELIF",
            TokenType::Else => "ELSE",
            TokenType::Break => "BREAK",
            TokenType::Continue => "CONTINUE",
            TokenType::Return => "RETURN",
            TokenType::Search => "SEARCH",
            TokenType::Subchain => "SUBCHAIN",
            TokenType::Eof => "EOF",
            TokenType::Inherited(_) => return None,
        })
    }

    /// `String(token.type)`, as error messages interpolate it.
    pub fn to_js_string(self) -> String {
        match self {
            TokenType::Inherited(member) => member.to_js_string(),
            other => other.name().unwrap_or_default().to_owned(),
        }
    }

    /// `token.type` as a value.
    pub fn to_value(self) -> Value {
        match self {
            TokenType::Inherited(member) => member.to_value(),
            other => Value::from(other.name().unwrap_or_default()),
        }
    }
}

impl fmt::Display for TokenType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_js_string())
    }
}

/// `RESERVED_KEYWORDS`: reserved DSL keyword → token type, in declaration order.
/// Shared with namespace registration (`runtime/tags.js` → `registerNamespace`).
pub const RESERVED_KEYWORDS: &[(&str, TokenType)] = &[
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

/// `Object.prototype.hasOwnProperty.call(RESERVED_KEYWORDS, name)`.
pub fn is_reserved_keyword(name: &str) -> bool {
    RESERVED_KEYWORDS.iter().any(|(k, _)| *k == name)
}

/// Looks up a keyword without including inherited object members.
fn keyword_lookup(lexeme: &str) -> Option<TokenType> {
    RESERVED_KEYWORDS
        .iter()
        .find(|(k, _)| *k == lexeme)
        .map(|(_, t)| *t)
}

// --- tokens -------------------------------------------------------------------

/// A token's non-enumerable `position`: source-derived one-based `line` and
/// `column` (UTF-16 code units; LF-only line breaks) and the UTF-16 offsets
/// `[start, end)` of the token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    pub line: usize,
    pub column: usize,
    pub start: usize,
    pub end: usize,
}

impl Position {
    /// The parser's validity test for a position (`hasPosition`): positive
    /// one-based coordinates and `end >= start`.
    pub fn is_valid(&self) -> bool {
        self.line > 0 && self.column > 0 && self.end >= self.start
    }

    /// The position as the reference object `{line, column, start, end}`.
    pub fn to_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("line", Value::from(self.line));
        o.insert("column", Value::from(self.column));
        o.insert("start", Value::from(self.start));
        o.insert("end", Value::from(self.end));
        Value::Object(o)
    }
}

/// A token of `lex(src)`: `{type, lexeme, line, col}` plus the non-enumerable
/// `position`.
///
/// `line` and `col` are the legacy scanner coordinates. The lexer always sets
/// them to positive integers; tokens built by callers may carry any number, or
/// none (`undefined`), and the parser reports such coordinates as the reference
/// does. Likewise `position` is `None` for caller-built tokens without one.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenType,
    pub lexeme: String,
    pub line: Option<f64>,
    pub col: Option<f64>,
    pub position: Option<Position>,
}

/// A legacy coordinate as a value (`undefined` when absent).
pub(crate) fn coordinate_value(c: Option<f64>) -> Value {
    c.map_or(Value::Undefined, Value::Number)
}

/// A legacy coordinate as a template literal interpolates it.
pub(crate) fn coordinate_string(c: Option<f64>) -> String {
    c.map_or_else(|| "undefined".to_owned(), js::number_to_string)
}

impl Token {
    /// The token as the reference object (enumerable members only):
    /// `{type, lexeme, line, col}`.
    pub fn to_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("type", self.kind.to_value());
        o.insert("lexeme", Value::from(self.lexeme.as_str()));
        o.insert("line", coordinate_value(self.line));
        o.insert("col", coordinate_value(self.col));
        Value::Object(o)
    }
}

/// The token array as `JSON.stringify(lex(src))` serializes it.
pub fn tokens_to_value(tokens: &[Token]) -> Value {
    Value::Array(tokens.iter().map(Token::to_value).collect())
}

// --- diagnostics ----------------------------------------------------------------

/// One-based source coordinates of a diagnostic (`{line, column}`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Location {
    pub line: f64,
    pub column: f64,
}

impl Location {
    pub fn to_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("line", Value::Number(self.line));
        o.insert("column", Value::Number(self.column));
        Value::Object(o)
    }
}

/// UTF-16 source offsets `[start, end)` of a diagnostic (`{start, end}`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub start: f64,
    pub end: f64,
}

impl Span {
    pub fn to_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("start", Value::Number(self.start));
        o.insert("end", Value::Number(self.end));
        Value::Object(o)
    }
}

/// The structured `diagnostic` the reference attaches, non-enumerable, to the
/// `SyntaxError`s its lexer and parser throw:
/// `{code, stage, severity, message, location, span}`, where `location` and
/// `span` are `null` when unavailable.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub stage: &'static str,
    pub severity: &'static str,
    pub message: String,
    pub location: Option<Location>,
    pub span: Option<Span>,
}

impl Diagnostic {
    /// A diagnostic of `code` with the table's stage and severity.
    pub fn new(
        code: &'static str,
        message: impl Into<String>,
        location: Option<Location>,
        span: Option<Span>,
    ) -> Diagnostic {
        let info = diagnostics::lookup(code)
            .unwrap_or_else(|| panic!("diagnostic code {code} is not in the table"));
        Diagnostic {
            code,
            stage: info.stage,
            severity: info.severity,
            message: message.into(),
            location,
            span,
        }
    }

    /// The diagnostic as the reference object.
    pub fn to_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("code", Value::from(self.code));
        o.insert("stage", Value::from(self.stage));
        o.insert("severity", Value::from(self.severity));
        o.insert("message", Value::from(self.message.as_str()));
        o.insert(
            "location",
            self.location
                .as_ref()
                .map_or(Value::Null, Location::to_value),
        );
        o.insert(
            "span",
            self.span.as_ref().map_or(Value::Null, Span::to_value),
        );
        Value::Object(o)
    }
}

/// A thrown error together with its non-enumerable `diagnostic` property (the
/// reference's lexer and parser `SyntaxError`s carry one; the `TypeError` a
/// truncated caller-built token array raises does not). The diagnostic is boxed
/// to keep the error small on the success path.
#[derive(Debug, Clone, PartialEq)]
pub struct DiagnosticError {
    pub error: JsError,
    pub diagnostic: Option<Box<Diagnostic>>,
}

impl DiagnosticError {
    /// `new SyntaxError(diagnostic.message)` with `diagnostic` attached.
    pub fn syntax(diagnostic: Diagnostic) -> DiagnosticError {
        DiagnosticError {
            error: JsError::syntax(diagnostic.message.clone()),
            diagnostic: Some(Box::new(diagnostic)),
        }
    }

    /// A thrown error without a diagnostic.
    pub fn plain(error: JsError) -> DiagnosticError {
        DiagnosticError {
            error,
            diagnostic: None,
        }
    }
}

impl fmt::Display for DiagnosticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for DiagnosticError {}

impl From<DiagnosticError> for JsError {
    fn from(e: DiagnosticError) -> JsError {
        e.error
    }
}

// --- lexer ----------------------------------------------------------------------

const NL: u16 = b'\n' as u16;

fn unit(c: u8) -> u16 {
    c as u16
}

/// `isDigit(c)` (`c` may be past the end: `undefined` is not a digit).
fn is_digit(c: Option<u16>) -> bool {
    matches!(c, Some(c) if (unit(b'0')..=unit(b'9')).contains(&c))
}

/// `isLetter(c)`.
fn is_letter(c: Option<u16>) -> bool {
    matches!(c, Some(c) if (unit(b'a')..=unit(b'z')).contains(&c) || (unit(b'A')..=unit(b'Z')).contains(&c))
}

/// `isIdentifierPart(c)`: a letter, a digit, or `_`.
fn is_identifier_part(c: Option<u16>) -> bool {
    is_letter(c) || is_digit(c) || c == Some(unit(b'_'))
}

/// `/[0-9a-fA-F]/.test(c)`.
fn is_hex_digit(c: u16) -> bool {
    (unit(b'0')..=unit(b'9')).contains(&c)
        || (unit(b'a')..=unit(b'f')).contains(&c)
        || (unit(b'A')..=unit(b'F')).contains(&c)
}

/// `String.prototype.slice` result for a run of UTF-16 code units. Lexemes never
/// split a surrogate pair; a lone surrogate (only ever a single code unit quoted
/// in an L001 message) becomes U+FFFD, the one thing a Rust string cannot hold.
fn utf16_string(units: &[u16]) -> String {
    String::from_utf16_lossy(units)
}

/// The scanner state of `lex(src)` (the reference's closure variables).
struct Lexer<'a> {
    src: &'a [u16],
    tokens: Vec<Token>,
    i: usize,
    line: usize,
    col: usize,
    // Correct source coordinates for structured diagnostics. The scanner's
    // legacy line/col bookkeeping drifts after some multiline tokens, so
    // positions are recomputed from source offsets anchored at the previous
    // token's end. Successful token fields are untouched.
    src_line: usize,
    src_col: usize,
    anchor: usize,
}

impl<'a> Lexer<'a> {
    /// `src[k]` (`None` past the end, like `undefined`).
    fn at(&self, k: usize) -> Option<u16> {
        self.src.get(k).copied()
    }

    /// `src[k] === c`.
    fn is(&self, k: usize, c: u8) -> bool {
        self.at(k) == Some(unit(c))
    }

    /// `add(type, lexeme, line, col, end)`.
    fn add(&mut self, kind: TokenType, lexeme: String, line: usize, col: usize, end: usize) {
        for offset in self.anchor..self.i {
            if self.src[offset] == NL {
                self.src_line += 1;
                self.src_col = 1;
            } else {
                self.src_col += 1;
            }
        }
        let start_line = self.src_line;
        let start_column = self.src_col;
        for offset in self.i..end {
            if self.src[offset] == NL {
                self.src_line += 1;
                self.src_col = 1;
            } else {
                self.src_col += 1;
            }
        }
        self.anchor = end;
        self.tokens.push(Token {
            kind,
            lexeme,
            line: Some(line as f64),
            col: Some(col as f64),
            position: Some(Position {
                line: start_line,
                column: start_column,
                start: self.i,
                end,
            }),
        });
    }

    /// The one-based line and column of a UTF-16 offset (LF-only line breaks),
    /// derived from `self.src` rather than the drifting `line`/`col`.
    fn source_location(&self, offset: usize) -> (usize, usize) {
        let mut line = 1usize;
        let mut column = 1usize;
        // A leading byte-order mark is not part of the program, so it does not
        // shift the column of a diagnostic that follows it.
        for index in usize::from(self.src.first() == Some(&0xFEFF))..offset {
            if self.src.get(index) == Some(&NL) {
                line += 1;
                column = 1;
            } else {
                column += 1;
            }
        }
        (line, column)
    }

    fn fail(
        &self,
        code: &'static str,
        message: String,
        start: usize,
        end: usize,
    ) -> DiagnosticError {
        let (error_line, column) = self.source_location(start);
        DiagnosticError::syntax(Diagnostic::new(
            code,
            message,
            Some(Location {
                line: error_line as f64,
                column: column as f64,
            }),
            Some(Span {
                start: start as f64,
                end: end as f64,
            }),
        ))
    }

    /// A reference token (`vol0`, `geo0`, ...): `prefix_len` letters already
    /// matched, then the digits.
    /// Scan `prefix_len` chars plus digits as a reference token. Returns false,
    /// adding nothing, when the text continues as an identifier: `o1x` and
    /// `vol1x` are names, not surface references.
    fn scan_reference(
        &mut self,
        kind: TokenType,
        prefix_len: usize,
        start_line: usize,
        start_col: usize,
    ) -> bool {
        let i = self.i;
        let mut j = i + prefix_len;
        while j < self.src.len() && is_digit(self.at(j)) {
            j += 1;
        }
        if j < self.src.len() && is_identifier_part(self.at(j)) {
            return false;
        }
        let lexeme = utf16_string(&self.src[i..j]);
        self.add(kind, lexeme, start_line, start_col, j);
        self.col += j - i;
        self.i = j;
        true
    }

    /// One-character punctuation token.
    fn punct(&mut self, kind: TokenType, lexeme: &str, start_line: usize, start_col: usize) {
        let end = self.i + 1;
        self.add(kind, lexeme.to_owned(), start_line, start_col, end);
        self.i += 1;
        self.col += 1;
    }

    /// The scanning loop of `lex(src)`.
    fn run(mut self) -> Result<Vec<Token>, DiagnosticError> {
        let src = self.src;
        let len = src.len();
        while self.i < len {
            let i = self.i;
            let ch = src[i];

            if ch == unit(b' ') || ch == unit(b'\t') || ch == unit(b'\r') {
                self.i += 1;
                self.col += 1;
                continue;
            }
            if ch == NL {
                self.i += 1;
                self.line += 1;
                self.col = 1;
                continue;
            }

            let start_line = self.line;
            let start_col = self.col;

            // line comments - emit as COMMENT token
            if ch == unit(b'/') && self.is(i + 1, b'/') {
                let mut j = i + 2;
                while j < len && src[j] != NL {
                    j += 1;
                }
                let text = utf16_string(&src[i..j]);
                self.add(TokenType::Comment, text, start_line, start_col, j);
                self.col += j - i;
                self.i = j;
                continue;
            }

            // block comments - emit as COMMENT token
            if ch == unit(b'/') && self.is(i + 1, b'*') {
                let mut j = i + 2;
                let mut end_line = self.line;
                let mut end_col = self.col + 2;
                while j < len && !(src[j] == unit(b'*') && self.is(j + 1, b'/')) {
                    if src[j] == NL {
                        end_line += 1;
                        end_col = 1;
                    } else {
                        end_col += 1;
                    }
                    j += 1;
                }
                if j >= len {
                    return Err(self.fail(
                        "L003",
                        format!("Unterminated comment at line {start_line} col {start_col}"),
                        i,
                        len,
                    ));
                }
                j += 2;
                let text = utf16_string(&src[i..j]);
                self.add(TokenType::Comment, text, start_line, start_col, j);
                self.line = end_line;
                self.col = end_col + 2;
                self.i = j;
                continue;
            }

            // output or source reference
            if (ch == unit(b'o') || ch == unit(b's')) && is_digit(self.at(i + 1)) {
                let mut j = i + 1;
                while j < len && is_digit(self.at(j)) {
                    j += 1;
                }
                if !is_identifier_part(self.at(j)) {
                    let lexeme = utf16_string(&src[i..j]);
                    let token_type = if ch == unit(b'o') {
                        TokenType::OutputRef
                    } else {
                        TokenType::SourceRef
                    };
                    // The reference reads the previous token from the source, so
                    // an intervening comment does not hide the `.` of a member
                    // segment: `foo./*c*/o8` and `foo.o8` are both member
                    // segments, and neither is range-checked.
                    let is_member_segment = self
                        .tokens
                        .iter()
                        .rev()
                        .find(|t| t.kind != TokenType::Comment)
                        .map(|t| t.kind)
                        == Some(TokenType::Dot);
                    // /^o[0-7]$/
                    let in_range = j - i == 2 && (unit(b'0')..=unit(b'7')).contains(&src[i + 1]);
                    if token_type == TokenType::OutputRef && !is_member_segment && !in_range {
                        return Err(self.fail(
                        "L004",
                        format!(
                            "Output surface reference '{lexeme}' is out of range; expected o0-o7 at line {start_line} col {start_col}"
                        ),
                        i,
                        j,
                    ));
                    }
                    self.add(token_type, lexeme, start_line, start_col, j);
                    self.col += j - i;
                    self.i = j;
                    continue;
                }
            }

            // volume reference (vol0-vol7)
            if ch == unit(b'v')
                && self.is(i + 1, b'o')
                && self.is(i + 2, b'l')
                && is_digit(self.at(i + 3))
            {
                if self.scan_reference(TokenType::VolRef, 3, start_line, start_col) {
                    continue;
                }
            }

            // geometry reference (geo0-geo7)
            if ch == unit(b'g')
                && self.is(i + 1, b'e')
                && self.is(i + 2, b'o')
                && is_digit(self.at(i + 3))
            {
                if self.scan_reference(TokenType::GeoRef, 3, start_line, start_col) {
                    continue;
                }
            }

            // xyz reference (xyz0-xyz7) - agent position surfaces
            if ch == unit(b'x')
                && self.is(i + 1, b'y')
                && self.is(i + 2, b'z')
                && is_digit(self.at(i + 3))
            {
                if self.scan_reference(TokenType::XyzRef, 3, start_line, start_col) {
                    continue;
                }
            }

            // vel reference (vel0-vel7) - agent velocity surfaces
            if ch == unit(b'v')
                && self.is(i + 1, b'e')
                && self.is(i + 2, b'l')
                && is_digit(self.at(i + 3))
            {
                if self.scan_reference(TokenType::VelRef, 3, start_line, start_col) {
                    continue;
                }
            }

            // rgba reference (rgba0-rgba7) - agent color surfaces
            if ch == unit(b'r')
                && self.is(i + 1, b'g')
                && self.is(i + 2, b'b')
                && self.is(i + 3, b'a')
                && is_digit(self.at(i + 4))
            {
                if self.scan_reference(TokenType::RgbaRef, 4, start_line, start_col) {
                    continue;
                }
            }

            // mesh reference (mesh0-mesh7) - mesh geometry surfaces
            if ch == unit(b'm')
                && self.is(i + 1, b'e')
                && self.is(i + 2, b's')
                && self.is(i + 3, b'h')
                && is_digit(self.at(i + 4))
            {
                if self.scan_reference(TokenType::MeshRef, 4, start_line, start_col) {
                    continue;
                }
            }

            // html hex color literal: `#` plus 3, 6 or 8 hex digits (4, 7 or 9
            // code units with the `#`) that does not run on into an identifier
            // character, so `#123g` and `#123_` are not colours.
            if ch == unit(b'#') {
                let mut j = i + 1;
                while j < len && is_hex_digit(src[j]) {
                    j += 1;
                }
                let hex_len = j - i;
                if (hex_len == 4 || hex_len == 7 || hex_len == 9) && !is_identifier_part(self.at(j))
                {
                    let lexeme = utf16_string(&src[i..j]);
                    self.add(TokenType::Hex, lexeme, start_line, start_col, j);
                    self.col += hex_len;
                    self.i = j;
                    continue;
                }
            }

            // arrow function expression (() => expr)
            if ch == unit(b'(') && self.is(i + 1, b')') {
                let mut j = i + 2;
                while j < len && (src[j] == unit(b' ') || src[j] == unit(b'\t')) {
                    j += 1;
                }
                if self.is(j, b'=') && self.is(j + 1, b'>') {
                    j += 2;
                    while j < len && (src[j] == unit(b' ') || src[j] == unit(b'\t')) {
                        j += 1;
                    }
                    // The body runs to the matching close of its own
                    // brackets, and stops at a separator at bracket depth 0.
                    // Comments and strings inside it are skipped whole, so a
                    // separator in one does not end the body early.
                    // The opener stack holds the closer each open bracket needs,
                    // so a crossed pair is caught where it crosses rather than
                    // when three separate counts happen to line back up.
                    let mut delimiters: Vec<u16> = Vec::new();
                    let expr_start = j;
                    let arrow_location = |end| {
                        src[expr_start..end].iter().fold(
                            (start_line, start_col + expr_start - i),
                            |(line, col), &unit| {
                                if unit == NL {
                                    (line + 1, 1)
                                } else {
                                    (line, col + 1)
                                }
                            },
                        )
                    };
                    while j < len {
                        let c = src[j];
                        if c == unit(b'/') && src.get(j + 1) == Some(&unit(b'/')) {
                            while j < len && src[j] != NL {
                                j += 1;
                            }
                            continue;
                        }
                        if c == unit(b'/') && src.get(j + 1) == Some(&unit(b'*')) {
                            let comment_start = j;
                            j += 2;
                            while j < len
                                && !(src[j] == unit(b'*') && src.get(j + 1) == Some(&unit(b'/')))
                            {
                                j += 1;
                            }
                            if j >= len {
                                let (line, col) = arrow_location(comment_start);
                                return Err(self.fail(
                                    "L003",
                                    format!("Unterminated comment at line {line} col {col}"),
                                    comment_start,
                                    len,
                                ));
                            }
                            j += 2;
                            continue;
                        }
                        if c == unit(b'"') || c == unit(b'\'') || c == unit(b'`') {
                            let quote = c;
                            let string_start = j;
                            j += 1;
                            // A quoted body takes the same rule as a top-level
                            // literal: `\` + LF and `\` + CRLF are one line
                            // continuation, and a bare LF, CR or CRLF ends it
                            // with L002. Only a template literal may span
                            // newlines.
                            while j < len && src[j] != quote {
                                if src[j] == unit(b'\\') && j + 1 < len {
                                    if src[j + 1] == unit(b'\r') && self.is(j + 2, b'\n') {
                                        j += 3;
                                    } else {
                                        j += 2;
                                    }
                                } else if quote != unit(b'`')
                                    && (src[j] == NL || src[j] == unit(b'\r'))
                                {
                                    break;
                                } else {
                                    j += 1;
                                }
                            }
                            if j >= len || src[j] != quote {
                                let (line, col) = arrow_location(string_start);
                                return Err(self.fail(
                                    "L002",
                                    format!("Unterminated string literal at line {line} col {col}"),
                                    string_start,
                                    j,
                                ));
                            }
                            j += 1;
                            continue;
                        }
                        let closer = match c {
                            0x28 => Some(0x29u16),
                            0x5b => Some(0x5du16),
                            0x7b => Some(0x7du16),
                            _ => None,
                        };
                        if let Some(closer) = closer {
                            delimiters.push(closer);
                        } else if c == unit(b')') || c == unit(b']') || c == unit(b'}') {
                            match delimiters.pop() {
                                // No opener: the closer ends the body.
                                None => break,
                                Some(expected) if expected == c => {}
                                // A closer that does not match the innermost
                                // opener can never be body text: `([)]`.
                                Some(_) => {
                                    return Err(self.fail(
                                        "L001",
                                        "Unbalanced delimiter in arrow function body".to_owned(),
                                        expr_start,
                                        j + 1,
                                    ));
                                }
                            }
                        } else if delimiters.is_empty() {
                            if c == unit(b',') || c == unit(b';') || c == NL {
                                break;
                            }
                        }
                        j += 1;
                    }
                    // A body is whatever text sits between `=>` and the body's
                    // end, trimmed. An empty body is not a lexical error: the
                    // reference lexes `() =>` as a FUNC token whose text is the
                    // empty string and leaves its validity to the validator,
                    // whose `new Function(...)` check rejects `return ;` with
                    // S001. The lexer only rejects a body whose own brackets do
                    // not all close inside it (`() => (time + 1`).
                    let body = js::trim(&utf16_string(&src[expr_start..j])).to_owned();
                    // An opener still on the stack never closed: `() => (time + 1`
                    // is L001, not a FUNC token with an open body.
                    if !delimiters.is_empty() {
                        return Err(self.fail(
                            "L001",
                            "Unbalanced delimiter in arrow function body".to_owned(),
                            expr_start,
                            j,
                        ));
                    }
                    self.add(TokenType::Func, body, start_line, start_col, j);
                    self.col += j - i;
                    self.i = j;
                    continue;
                }
            }

            if ch == unit(b'.') && is_digit(self.at(i + 1)) {
                let mut j = i + 1;
                while j < len && is_digit(self.at(j)) {
                    j += 1;
                }
                let lexeme = utf16_string(&src[i..j]);
                self.add(TokenType::Number, lexeme, start_line, start_col, j);
                self.col += j - i;
                self.i = j;
                continue;
            }
            let punctuation = match ch {
                0x2e => Some((TokenType::Dot, ".")),
                0x28 => Some((TokenType::LParen, "(")),
                0x29 => Some((TokenType::RParen, ")")),
                0x7b => Some((TokenType::LBrace, "{")),
                0x7d => Some((TokenType::RBrace, "}")),
                0x5b => Some((TokenType::LBracket, "[")),
                0x5d => Some((TokenType::RBracket, "]")),
                0x2c => Some((TokenType::Comma, ",")),
                0x3a => Some((TokenType::Colon, ":")),
                0x3d => Some((TokenType::Equal, "=")),
                0x3b => Some((TokenType::Semicolon, ";")),
                0x2b => Some((TokenType::Plus, "+")),
                0x2d => Some((TokenType::Minus, "-")),
                0x2a => Some((TokenType::Star, "*")),
                0x2f => Some((TokenType::Slash, "/")),
                _ => None,
            };
            if let Some((kind, lexeme)) = punctuation {
                self.punct(kind, lexeme, start_line, start_col);
                continue;
            }

            // Triple-quoted strings (multi-line) - must check before single quotes
            if ch == unit(b'"') && self.is(i + 1, b'"') && self.is(i + 2, b'"') {
                let mut j = i + 3;
                // Find closing """ (`while (j < src.length - 2)`)
                while j + 2 < len {
                    // Triple-quoted content is verbatim: no escape processing,
                    // so a value ending in a backslash stays readable (the
                    // unparser emits `"""a\"""` for it).
                    if src[j] == unit(b'"') && src[j + 1] == unit(b'"') && src[j + 2] == unit(b'"')
                    {
                        break;
                    }
                    if src[j] == NL {
                        self.line += 1;
                        self.col = 0; // Will be set correctly after loop
                    }
                    j += 1;
                }
                if j + 2 >= len
                    || !(src[j] == unit(b'"')
                        && src[j + 1] == unit(b'"')
                        && src[j + 2] == unit(b'"'))
                {
                    return Err(self.fail(
                        "L002",
                        format!(
                            "Unterminated triple-quoted string at line {start_line} col {start_col}"
                        ),
                        i,
                        len,
                    ));
                }
                // Extract string content without the triple quotes
                let content = &src[i + 3..j];
                self.add(
                    TokenType::String,
                    utf16_string(content),
                    start_line,
                    start_col,
                    j + 3,
                );
                // Update position past closing """
                let lines: Vec<&[u16]> = content.split(|&c| c == NL).collect();
                if lines.len() > 1 {
                    // +3 for closing """ +1 for next char
                    self.col = lines[lines.len() - 1].len() + 4;
                } else {
                    self.col += j - i + 3;
                }
                self.i = j + 3;
                continue;
            }

            if ch == unit(b'"') || ch == unit(b'\'') {
                let quote = ch;
                let mut j = i + 1;
                while j < len && src[j] != quote {
                    // Handle escape sequences
                    if src[j] == unit(b'\\') && j + 1 < len {
                        // An escaped CRLF is one line continuation: a CRLF is a
                        // single LF break in this lexer, so consume both units
                        // rather than leaving the LF bare.
                        if src[j + 1] == unit(b'\r') && self.is(j + 2, b'\n') {
                            j += 3;
                        } else {
                            j += 2;
                        }
                    } else if src[j] == NL || src[j] == unit(b'\r') {
                        // A bare LF or CR ends the literal with L002.
                        break;
                    } else {
                        j += 1;
                    }
                }
                if j >= len || src[j] != quote {
                    let (line, col) = self.source_location(i);
                    return Err(self.fail(
                        "L002",
                        format!("Unterminated string literal at line {line} col {col}"),
                        i,
                        j,
                    ));
                }
                // Extract string content without quotes
                let content = utf16_string(&src[i + 1..j]);
                self.add(TokenType::String, content, start_line, start_col, j + 1);
                self.col += j - i + 1;
                self.i = j + 1;
                continue;
            }

            if is_digit(Some(ch)) {
                let mut j = i;
                while j < len && is_digit(self.at(j)) {
                    j += 1;
                }
                if self.is(j, b'.') && is_digit(self.at(j + 1)) {
                    j += 1;
                    while j < len && is_digit(self.at(j)) {
                        j += 1;
                    }
                }
                let lexeme = utf16_string(&src[i..j]);
                self.add(TokenType::Number, lexeme, start_line, start_col, j);
                self.col += j - i;
                self.i = j;
                continue;
            }

            if is_letter(Some(ch)) || ch == unit(b'_') {
                let mut j = i;
                while j < len
                    && (is_letter(self.at(j)) || is_digit(self.at(j)) || src[j] == unit(b'_'))
                {
                    j += 1;
                }
                let lexeme = utf16_string(&src[i..j]);
                let kind = keyword_lookup(&lexeme).unwrap_or(TokenType::Ident);
                self.add(kind, lexeme, start_line, start_col, j);
                self.col += j - i;
                self.i = j;
                continue;
            }

            return Err(self.fail(
                "L001",
                format!(
                    "Unexpected character '{}' at line {} col {}",
                    utf16_string(&[ch]),
                    self.line,
                    self.col
                ),
                i,
                i + 1,
            ));
        }

        let (line, col) = (self.line, self.col);
        self.add(TokenType::Eof, String::new(), line, col, len);
        Ok(self.tokens)
    }
}

/// `lex(src)` with the structured diagnostic of a failure.
pub fn lex_with_diagnostics(src: &str) -> Result<Vec<Token>, DiagnosticError> {
    let units: Vec<u16> = src.encode_utf16().collect();
    // A byte-order mark decoded into the text (a file saved with a UTF-8 BOM) is
    // not part of the program: the scan starts after it and the mark occupies no
    // column, so a marked source reports the coordinates of the unmarked one.
    // Spans stay UTF-16 offsets into the text as given.
    let skip = usize::from(units.first() == Some(&0xFEFF));
    Lexer {
        src: &units,
        tokens: Vec::new(),
        i: skip,
        line: 1,
        col: 1,
        src_line: 1,
        src_col: 1,
        anchor: skip,
    }
    .run()
}

/// `lex(src)`: the token array, `{type, lexeme, line, col}` per token, ending
/// with `EOF`.
pub fn lex(src: &str) -> Result<Vec<Token>, JsError> {
    lex_with_diagnostics(src).map_err(JsError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unparser::{UnparseOptions, format_value};
    use crate::value::Value;

    fn lex_error(src: &str) -> DiagnosticError {
        lex_with_diagnostics(src).expect_err("lexing should fail")
    }

    fn token_json(src: &str) -> String {
        tokens_to_value(&lex(src).unwrap()).to_json().unwrap()
    }

    /// The 2.x literal grammar is `digits ['.' digits]` with an optional
    /// leading dot; it has no exponent form, so `1e-3` is a number followed by
    /// an identifier, never one NUMBER token (and never a NaN-producing one).
    #[test]
    fn number_literals_2x_lex_floats_and_signs() {
        let tokens = lex("1.5 -2 .25 0.5 -0.75").unwrap();
        let got: Vec<(String, String)> = tokens
            .iter()
            .map(|t| (t.kind.to_js_string().to_owned(), t.lexeme.clone()))
            .collect();
        let want: Vec<(String, String)> = [
            ("NUMBER", "1.5"),
            ("MINUS", "-"),
            ("NUMBER", "2"),
            ("NUMBER", ".25"),
            ("NUMBER", "0.5"),
            ("MINUS", "-"),
            ("NUMBER", "0.75"),
            ("EOF", ""),
        ]
        .iter()
        .map(|(k, l)| ((*k).to_owned(), (*l).to_owned()))
        .collect();
        assert_eq!(got, want);
        // No NUMBER lexeme ever carries an exponent marker.
        for token in &tokens {
            if token.kind == TokenType::Number {
                assert!(!token.lexeme.contains(['e', 'E']), "{:?}", token.lexeme);
            }
        }
    }

    #[test]
    fn number_literals_2x_exponent_forms_split_into_tokens() {
        for (src, want) in [
            ("1e-3", vec!["NUMBER:1", "IDENT:e", "MINUS:-", "NUMBER:3"]),
            (
                "2.5e+2",
                vec!["NUMBER:2.5", "IDENT:e", "PLUS:+", "NUMBER:2"],
            ),
            ("1e", vec!["NUMBER:1", "IDENT:e"]),
            ("1e+", vec!["NUMBER:1", "IDENT:e", "PLUS:+"]),
            ("1E5", vec!["NUMBER:1", "IDENT:E5"]),
            ("1.2.3", vec!["NUMBER:1.2", "NUMBER:.3"]),
        ] {
            let got: Vec<String> = lex(src)
                .unwrap()
                .iter()
                .filter(|t| t.kind != TokenType::Eof)
                .map(|t| format!("{}:{}", t.kind.to_js_string(), t.lexeme))
                .collect();
            assert_eq!(got, want, "{src:?}");
        }
    }

    /// The split tokens keep accurate coordinates, so the parser's diagnostic
    /// points at the character that declares the number malformed.
    #[test]
    fn number_literals_2x_split_tokens_keep_positions() {
        let tokens = lex("foo(1e-3)").unwrap();
        let got: Vec<(String, Option<f64>, Option<f64>)> = tokens
            .iter()
            .filter(|t| t.kind != TokenType::Eof)
            .map(|t| (t.lexeme.clone(), t.line, t.col))
            .collect();
        assert_eq!(
            got,
            vec![
                ("foo".to_owned(), Some(1.0), Some(1.0)),
                ("(".to_owned(), Some(1.0), Some(4.0)),
                ("1".to_owned(), Some(1.0), Some(5.0)),
                ("e".to_owned(), Some(1.0), Some(6.0)),
                ("-".to_owned(), Some(1.0), Some(7.0)),
                ("3".to_owned(), Some(1.0), Some(8.0)),
                (")".to_owned(), Some(1.0), Some(9.0)),
            ]
        );
        // Every NUMBER lexeme of a split literal is a plain decimal prefix
        // that parses to a finite value: never NaN, never truncated.
        for token in &tokens {
            if token.kind == TokenType::Number {
                let value = js::parse_float(&token.lexeme);
                assert!(value.is_finite(), "{:?} -> {value}", token.lexeme);
                assert_eq!(js::number_to_string(value), token.lexeme);
            }
        }
    }

    #[test]
    fn inherited_keyword_lookups_follow_the_reference() {
        assert_eq!(
            token_json("constructor __proto__ toString"),
            r#"[{"type":"IDENT","lexeme":"constructor","line":1,"col":1},{"type":"IDENT","lexeme":"__proto__","line":1,"col":13},{"type":"IDENT","lexeme":"toString","line":1,"col":23},{"type":"EOF","lexeme":"","line":1,"col":31}]"#
        );
        let tokens = lex("constructor __proto__ hasOwnProperty").unwrap();
        assert_eq!(tokens[0].kind.to_js_string(), "IDENT");
        assert_eq!(tokens[1].kind.to_js_string(), "IDENT");
        assert_eq!(tokens[2].kind.to_js_string(), "IDENT");
    }

    /// `(source, code, message, (line, column), (start, end))`.
    type LexerFailure = (
        &'static str,
        &'static str,
        &'static str,
        (f64, f64),
        (f64, f64),
    );

    // test_diagnostic_locations.js: lexerFailures.
    #[test]
    fn lexer_failures_carry_source_diagnostics() {
        let cases: &[LexerFailure] = &[
            (
                "// 😀\r\n\t@",
                "L001",
                "Unexpected character '@' at line 2 col 2",
                (2.0, 2.0),
                (8.0, 9.0),
            ),
            (
                "\"abc",
                "L002",
                "Unterminated string literal at line 1 col 1",
                (1.0, 1.0),
                (0.0, 4.0),
            ),
            (
                " 'abc\nnext",
                "L002",
                "Unterminated string literal at line 1 col 2",
                (1.0, 2.0),
                (1.0, 5.0),
            ),
            (
                "\n  \"\"\"a\nb",
                "L002",
                "Unterminated triple-quoted string at line 2 col 3",
                (2.0, 3.0),
                (3.0, 9.0),
            ),
            (
                "\n /* a\nb",
                "L003",
                "Unterminated comment at line 2 col 2",
                (2.0, 2.0),
                (2.0, 8.0),
            ),
            (
                "search synth\nrender(o99)",
                "L004",
                "Output surface reference 'o99' is out of range; expected o0-o7 at line 2 col 8",
                (2.0, 8.0),
                (20.0, 23.0),
            ),
            (
                "\"😀\" @",
                "L001",
                "Unexpected character '@' at line 1 col 6",
                (1.0, 6.0),
                (5.0, 6.0),
            ),
            (
                "() => (1\n + 2), @",
                "L001",
                "Unexpected character '@' at line 1 col 17",
                (2.0, 8.0),
                (16.0, 17.0),
            ),
            (
                "\"a\\\nb\" @",
                "L001",
                "Unexpected character '@' at line 1 col 8",
                (2.0, 4.0),
                (7.0, 8.0),
            ),
        ];
        for &(src, code, message, (line, column), (start, end)) in cases {
            let err = lex_error(src);
            assert_eq!(err.error, JsError::syntax(message), "{src:?}");
            assert_eq!(
                err.diagnostic.map(|d| *d),
                Some(Diagnostic {
                    code,
                    stage: "lexer",
                    severity: "error",
                    message: message.to_owned(),
                    location: Some(Location { line, column }),
                    span: Some(Span { start, end }),
                }),
                "{src:?}"
            );
        }
    }

    #[test]
    fn successful_tokens_keep_their_public_shape_with_positions() {
        let tokens = lex("/*x*/\nfoo.o99 \"😀\"").unwrap();
        assert_eq!(
            tokens_to_value(&tokens).to_json().unwrap(),
            r#"[{"type":"COMMENT","lexeme":"/*x*/","line":1,"col":1},{"type":"IDENT","lexeme":"foo","line":2,"col":1},{"type":"DOT","lexeme":".","line":2,"col":4},{"type":"OUTPUT_REF","lexeme":"o99","line":2,"col":5},{"type":"STRING","lexeme":"😀","line":2,"col":9},{"type":"EOF","lexeme":"","line":2,"col":13}]"#
        );
        assert_eq!(
            tokens[1].position,
            Some(Position {
                line: 2,
                column: 1,
                start: 6,
                end: 9
            })
        );
    }

    // test_diagnostic_locations.js: token positions match an independent
    // source-walk oracle across scanner constructs.
    #[test]
    fn token_positions_match_a_source_walk() {
        let sources = [
            "search synth\nrender o0",
            "// 😀\r\nsearch synth\r\n\tlet x = \"a\\\nb\"; render o0",
            "search synth\nlet x = () => (1\n + 2); render o0",
            "/* a\nb */ search synth\n\"\"\"\nmulti\nline\n\"\"\" render(o0)",
            "search synth\nlet x = [1 2]; let y = \"😀\"; let z = o0",
            "search synth\nread(o0).subchain(name: \"s\") { .diagFilter() }.write(o1)",
        ];
        for src in sources {
            let units: Vec<u16> = src.encode_utf16().collect();
            for token in lex(src).unwrap() {
                let p = token.position.unwrap();
                assert!(p.end >= p.start && p.end <= units.len());
                assert!(p.end > p.start || token.kind == TokenType::Eof);
                let (mut line, mut column) = (1, 1);
                for &u in &units[..p.start] {
                    if u == NL {
                        line += 1;
                        column = 1;
                    } else {
                        column += 1;
                    }
                }
                assert_eq!(
                    (p.line, p.column),
                    (line, column),
                    "{:?} in {src:?}",
                    token.kind
                );
            }
        }
    }

    #[test]
    fn reference_families_and_member_segments() {
        let tokens = lex("s99 vol99 geo99 xyz99 vel99 rgba99 mesh99 foo.o99").unwrap();
        let kinds: Vec<_> = tokens.iter().map(|t| (t.kind, t.lexeme.as_str())).collect();
        assert_eq!(
            kinds,
            [
                (TokenType::SourceRef, "s99"),
                (TokenType::VolRef, "vol99"),
                (TokenType::GeoRef, "geo99"),
                (TokenType::XyzRef, "xyz99"),
                (TokenType::VelRef, "vel99"),
                (TokenType::RgbaRef, "rgba99"),
                (TokenType::MeshRef, "mesh99"),
                (TokenType::Ident, "foo"),
                (TokenType::Dot, "."),
                (TokenType::OutputRef, "o99"),
                (TokenType::Eof, ""),
            ]
        );
        assert_eq!(
            lex("read(o8)").unwrap_err(),
            JsError::syntax(
                "Output surface reference 'o8' is out of range; expected o0-o7 at line 1 col 6"
            )
        );
    }

    /// Line breaks advance on LF only: CRLF compiles to the same coordinates as
    /// LF, and CR is a one-column character, never a line break
    /// (test_diagnostic_locations.js:10-11, f03c7769).
    #[test]
    fn dsl_line_endings_cr_is_a_column_and_lf_breaks_lines() {
        // CR alone: `b` stays on line 1, one column past the CR.
        let tokens = lex("a\rb").unwrap();
        let coords: Vec<_> = tokens
            .iter()
            .map(|t| (t.lexeme.as_str(), t.line.unwrap(), t.col.unwrap()))
            .collect();
        assert_eq!(coords, [("a", 1.0, 1.0), ("b", 1.0, 3.0), ("", 1.0, 4.0)]);
        assert_eq!(
            tokens[1].position,
            Some(Position {
                line: 1,
                column: 3,
                start: 2,
                end: 3
            })
        );

        // A diagnostic after a CR reports column 3 of line 1, not line 2.
        let err = lex_error("a\r@");
        let diagnostic = *err.diagnostic.expect("diagnostic");
        assert_eq!(
            err.error,
            JsError::syntax("Unexpected character '@' at line 1 col 3")
        );
        assert_eq!(diagnostic.code, "L001");
        assert_eq!(
            diagnostic.location,
            Some(Location {
                line: 1.0,
                column: 3.0
            })
        );
        assert_eq!(
            diagnostic.span,
            Some(Span {
                start: 2.0,
                end: 3.0
            })
        );

        // `//` comments consume until LF, so a CR does not end them.
        let tokens = lex("// a\rb\nc").unwrap();
        let coords: Vec<_> = tokens
            .iter()
            .map(|t| (t.kind, t.lexeme.as_str(), t.line.unwrap(), t.col.unwrap()))
            .collect();
        assert_eq!(
            coords,
            [
                (TokenType::Comment, "// a\rb", 1.0, 1.0),
                (TokenType::Ident, "c", 2.0, 1.0),
                (TokenType::Eof, "", 2.0, 2.0),
            ]
        );
    }

    /// CRLF is one LF line break: the same token coordinates and diagnostics as
    /// the LF spelling, since the CR only occupies a column.
    #[test]
    fn dsl_line_endings_crlf_matches_lf_coordinates() {
        let lf = "search synth\n  let x = 1\nrender(o0)\n";
        let crlf = lf.replace('\n', "\r\n");
        let coordinates = |src: &str| -> Vec<(TokenType, String, usize, usize)> {
            lex(src)
                .unwrap()
                .into_iter()
                .map(|t| {
                    let p = t.position.expect("position");
                    (t.kind, t.lexeme.clone(), p.line, p.column)
                })
                .collect()
        };
        assert_eq!(coordinates(lf), coordinates(&crlf));
        let positions: Vec<_> = lex(&crlf)
            .unwrap()
            .into_iter()
            .map(|t| t.position)
            .collect();
        assert!(positions.iter().all(Option::is_some));
        // One-based, and stopped at the `search` keyword: `search synth`
        // occupies line 1 columns 1..7 (the trailing span is the header node).
        assert_eq!(
            positions[0],
            Some(Position {
                line: 1,
                column: 1,
                start: 0,
                end: 6
            })
        );
        let lets: Vec<_> = lex(&crlf)
            .unwrap()
            .into_iter()
            .filter(|t| t.lexeme == "let")
            .collect();
        assert_eq!(lets.len(), 1);
        assert_eq!(
            lets[0].position,
            Some(Position {
                line: 2,
                column: 3,
                start: 16,
                end: 19
            })
        );
        // One-based lines: `render` sits on line 3, EOF on line 4.
        let tokens = lex(&crlf).unwrap();
        let render = tokens
            .iter()
            .find(|t| t.lexeme == "render")
            .and_then(|t| t.position)
            .expect("render position");
        assert_eq!((render.line, render.column), (3, 1));
        let eof = tokens.last().and_then(|t| t.position).expect("eof");
        assert_eq!((eof.line, eof.column), (4, 1));

        // A CRLF diagnostic reports the LF line too (`\t@` on line 2).
        let err = lex_error("// 😀\r\n\t@");
        let diagnostic = *err.diagnostic.expect("diagnostic");
        assert_eq!(
            diagnostic.location,
            Some(Location {
                line: 2.0,
                column: 2.0
            })
        );
        assert_eq!(
            diagnostic.span,
            Some(Span {
                start: 8.0,
                end: 9.0
            })
        );
    }

    /// A backslash escapes a line break, so both an escaped LF and an escaped
    /// CRLF continue the literal (`lexer.js:410-463` treats `\` + CRLF as one
    /// continuation). A string literal that does span a CRLF consumes it as one
    /// LF break, so later tokens and diagnostics keep their LF positions.
    #[test]
    fn dsl_line_endings_escaped_break_in_literals_keeps_positions() {
        // Escaped LF inside double quotes is part of the string.
        let err = lex_error("\"a\\\nb\" @");
        let diagnostic = *err.diagnostic.expect("diagnostic");
        assert_eq!(diagnostic.code, "L001");
        assert_eq!(
            diagnostic.location,
            Some(Location {
                line: 2.0,
                column: 4.0
            })
        );
        assert_eq!(
            diagnostic.span,
            Some(Span {
                start: 7.0,
                end: 8.0
            })
        );

        // Escaped CRLF: one line continuation, so the literal stays open, the
        // CR/LF are kept verbatim in the lexeme, and the next line continues.
        let tokens = lex("\"a\\\r\nb\" x").unwrap();
        assert_eq!(
            strings_of(&tokens),
            vec!["a\\\r\nb".to_owned()],
            "an escaped CRLF continues the literal"
        );
        let x = tokens
            .iter()
            .position(|t| t.lexeme == "x")
            .map(|k| tokens[k].position.expect("position"))
            .expect("token after the literal");
        assert_eq!((x.line, x.column), (2, 4));
        // The same source with a stray `@` fails after the literal, and the
        // diagnostic points at the `@` on line 2 (the scanner's legacy
        // line/col still reports line 1, as it does for the escaped LF above).
        let err = lex_error("\"a\\\r\nb\" @");
        let diagnostic = *err.diagnostic.expect("diagnostic");
        assert_eq!(diagnostic.code, "L001");
        assert_eq!(
            diagnostic.location,
            Some(Location {
                line: 2.0,
                column: 4.0
            })
        );
        assert_eq!(
            diagnostic.span,
            Some(Span {
                start: 8.0,
                end: 9.0
            })
        );

        // An arrow body with a CRLF keeps the following token and diagnostic
        // where the LF spelling puts them (columns count the CR).
        let lf = lex("() => (1\n + 2), x").unwrap();
        let crlf = lex("() => (1\r\n + 2), x").unwrap();
        assert_eq!(
            lf[1].position.map(|p| (p.line, p.column)),
            crlf[1].position.map(|p| (p.line, p.column))
        );
        assert_eq!(
            crlf[1].position.map(|p| (p.line, p.column, p.start, p.end)),
            Some((2, 6, 15, 16))
        );
        let lf_err = lex_error("() => (1\n + 2), @");
        let crlf_err = lex_error("() => (1\r\n + 2), @");
        let (lf_diag, crlf_diag) = (
            *lf_err.diagnostic.expect("diagnostic"),
            *crlf_err.diagnostic.expect("diagnostic"),
        );
        assert_eq!(crlf_diag.code, "L001");
        assert_eq!(
            crlf_diag.location,
            Some(Location {
                line: 2.0,
                column: 8.0
            })
        );
        assert_eq!(
            crlf_diag.span,
            Some(Span {
                start: 17.0,
                end: 18.0
            })
        );
        assert_eq!(crlf_diag.location, lf_diag.location);

        // A triple-quoted literal spanning CRLF does not shift later tokens.
        let tokens = lex("\"\"\"a\r\nbc\"\"\" y").unwrap();
        assert_eq!(
            tokens[1]
                .position
                .map(|p| (p.line, p.column, p.start, p.end)),
            Some((2, 7, 12, 13))
        );
        assert_eq!(
            tokens[1].position.map(|p| (p.line, p.column)),
            lex("\"\"\"a\nbc\"\"\" y").unwrap()[1]
                .position
                .map(|p| (p.line, p.column))
        );
    }

    /// A single-line `/*...*/` comment between two tokens must not glue them:
    /// the comment is its own COMMENT token, so the neighbours stay separate
    /// identifiers/refs with positions that start after the comment.
    #[test]
    fn block_comment_token_sep_keeps_adjacent_tokens_apart() {
        let tokens = lex("filter/*c*/feedback").unwrap();
        let got: Vec<(String, String)> = tokens
            .iter()
            .map(|t| (t.kind.to_js_string(), t.lexeme.clone()))
            .collect();
        let want: Vec<(String, String)> = [
            ("IDENT", "filter"),
            ("COMMENT", "/*c*/"),
            ("IDENT", "feedback"),
            ("EOF", ""),
        ]
        .iter()
        .map(|(k, l)| (k.to_string(), l.to_string()))
        .collect();
        assert_eq!(got, want);
        // `feedback` starts at column 12, one past `filter/*c*/` (11 units).
        assert_eq!(
            tokens[2]
                .position
                .map(|p| (p.line, p.column, p.start, p.end)),
            Some((1, 12, 11, 19))
        );

        // References, numbers and the reference prefixes separate too.
        for (src, expected) in [
            ("o1/*c*/o2", ["OUTPUT_REF", "COMMENT", "OUTPUT_REF", "EOF"]),
            ("vol0/*c*/vol1", ["VOL_REF", "COMMENT", "VOL_REF", "EOF"]),
            ("1/*c*/2", ["NUMBER", "COMMENT", "NUMBER", "EOF"]),
            (
                "rgba0/*c*/mesh1",
                ["RGBA_REF", "COMMENT", "MESH_REF", "EOF"],
            ),
        ] {
            let kinds: Vec<String> = lex(src)
                .unwrap()
                .iter()
                .map(|t| t.kind.to_js_string())
                .collect();
            assert_eq!(kinds, expected, "{src:?}");
        }

        // No whitespace around the comment, and a multi-line body, still split.
        let tokens = lex("filter/*a\nb*/feedback").unwrap();
        assert_eq!(tokens[0].lexeme, "filter");
        assert_eq!(tokens[1].kind, TokenType::Comment);
        assert_eq!(tokens[1].lexeme, "/*a\nb*/");
        assert_eq!(tokens[2].lexeme, "feedback");

        // An unterminated block comment never turns into a swallowed token.
        let err = lex_error("filter/*c");
        assert_eq!(
            err.error,
            JsError::syntax("Unterminated comment at line 1 col 7")
        );
    }

    /// An unterminated `/*` block comment must fail deterministically at the
    /// `/*` with a diagnostic that names the comment and carries the open
    /// coordinates — never a hang, a panic, or a silently truncated token array.
    #[test]
    fn unterminated_block_comment_is_a_clean_error() {
        // (source, line, column of the `/*`, UTF-16 offsets [start, end)).
        let cases: [(&str, f64, f64, f64, f64); 5] = [
            ("search dsl\nnoise() /* unclosed", 2.0, 9.0, 19.0, 30.0),
            ("/* unclosed", 1.0, 1.0, 0.0, 11.0),
            ("/* multi\nline", 1.0, 1.0, 0.0, 13.0),
            ("/*", 1.0, 1.0, 0.0, 2.0),
            ("search dsl\nnoise() /*", 2.0, 9.0, 19.0, 21.0),
        ];
        for (src, line, column, start, end) in cases {
            let err = lex_error(src);
            // The thrown SyntaxError repeats the diagnostic message unchanged.
            assert_eq!(
                err.error,
                JsError::syntax(format!("Unterminated comment at line {line} col {column}")),
                "{src:?}"
            );
            let diagnostic = *err.diagnostic.clone().expect("diagnostic attached");
            assert_eq!(diagnostic.code, "L003", "{src:?}");
            assert_eq!(diagnostic.stage, "lexer", "{src:?}");
            assert_eq!(diagnostic.severity, "error", "{src:?}");
            assert_eq!(
                diagnostic.message,
                format!("Unterminated comment at line {line} col {column}")
            );
            // Coordinates point at the opening `/*`, not at EOF.
            assert_eq!(
                diagnostic.location,
                Some(Location { line, column }),
                "{src:?}"
            );
            // The span covers the source from `/*` through EOF.
            assert_eq!(diagnostic.span, Some(Span { start, end }), "{src:?}");
            // No partial token array escapes, and the same input fails the same
            // way on every run (no hang, no drift).
            assert_eq!(lex_error(src), err, "{src:?}");
            assert!(lex_with_diagnostics(src).is_err(), "{src:?}");
        }
    }

    /// A closed block comment followed by valid code lexes normally: the
    /// comment is a COMMENT token and the trailing source still tokenizes.
    #[test]
    fn closed_block_comment_recovers() {
        let tokens = lex("/* ok */\nsearch synth\nnoise()").unwrap();
        let got: Vec<(String, String)> = tokens
            .iter()
            .map(|t| (t.kind.to_js_string(), t.lexeme.clone()))
            .collect();
        assert_eq!(
            got,
            [
                ("COMMENT".to_owned(), "/* ok */".to_owned()),
                ("SEARCH".to_owned(), "search".to_owned()),
                ("IDENT".to_owned(), "synth".to_owned()),
                ("IDENT".to_owned(), "noise".to_owned()),
                ("LPAREN".to_owned(), "(".to_owned()),
                ("RPAREN".to_owned(), ")".to_owned()),
                ("EOF".to_owned(), String::new()),
            ]
        );
        assert_eq!(tokens[1].line, Some(2.0));
        assert_eq!(tokens[1].col, Some(1.0));

        // The same source parses: a closed comment never becomes an error.
        let parsed = crate::parser::parse(&tokens).expect("closed comment parses");
        assert!(parsed.to_json().is_some());
    }

    /// Block comments do not nest: the lexer ends the token at the first `*/`,
    /// so a second `*/` and the text after it lex as ordinary tokens (and can
    /// then fail in the parser, never in the comment scanner).
    #[test]
    fn block_comments_close_at_the_first_terminator() {
        // `/* outer /* inner */` is one complete comment: nothing is left over.
        let tokens = lex("/* outer /* inner */").unwrap();
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[0].kind, TokenType::Comment);
        assert_eq!(tokens[0].lexeme, "/* outer /* inner */");
        assert_eq!(tokens[0].position.map(|p| (p.line, p.column)), Some((1, 1)));
        assert_eq!(tokens[1].kind, TokenType::Eof);

        // The comment stops at the first `*/`; the rest is `c`, `*`, `/`.
        let tokens = lex("/* a /* b */ c */").unwrap();
        let got: Vec<(String, String, f64)> = tokens
            .iter()
            .map(|t| {
                (
                    t.kind.to_js_string().to_owned(),
                    t.lexeme.clone(),
                    t.col.unwrap(),
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                ("COMMENT".to_owned(), "/* a /* b */".to_owned(), 1.0),
                ("IDENT".to_owned(), "c".to_owned(), 14.0),
                ("STAR".to_owned(), "*".to_owned(), 16.0),
                ("SLASH".to_owned(), "/".to_owned(), 17.0),
                ("EOF".to_owned(), String::new(), 18.0),
            ]
        );

        // The leftover closer is a deterministic parse error, not silent input.
        let err = crate::parser::parse_with_options(
            &tokens,
            &crate::registry::Registry::new(),
            &crate::parser::ParseOptions::default(),
        )
        .expect_err("unpaired `*/` must not parse");
        let diagnostic = *err.diagnostic.expect("diagnostic attached");
        assert_eq!(diagnostic.code, "P001");
        assert_eq!(diagnostic.stage, "parser");
        assert_eq!(diagnostic.message, "Expect '(' at line 1 col 16");
        assert_eq!(
            diagnostic.location,
            Some(Location {
                line: 1.0,
                column: 16.0
            })
        );

        // A closed comment before `search` leaves the program untouched.
        let src = "search synth\n/* outer /* inner */ render(o0)";
        let ast = crate::parser::parse(&lex(src).unwrap()).expect("non-nested comment parses");
        assert!(ast.to_json().is_some());
        assert_eq!(
            lex(src).unwrap()[2].position.map(|p| (p.line, p.column)),
            Some((2, 1))
        );
        assert_eq!(
            lex(src).unwrap()[3].position.map(|p| (p.line, p.column)),
            Some((2, 22))
        );
    }

    /// A stray `*/` outside any comment is never swallowed or treated as an
    /// unterminated comment: it lexes as `*` then `/`, and the parser rejects
    /// the resulting token stream with a stable P001.
    #[test]
    fn stray_block_comment_closer_is_a_deterministic_parse_error() {
        // `*/` alone: two punctuation tokens, no COMMENT, no L003.
        let tokens = lex("*/").unwrap();
        let kinds: Vec<String> = tokens.iter().map(|t| t.kind.to_js_string()).collect();
        assert_eq!(kinds, ["STAR", "SLASH", "EOF"]);
        assert_eq!(
            (tokens[0].lexeme.as_str(), tokens[1].lexeme.as_str()),
            ("*", "/")
        );
        assert_eq!(tokens[0].position.map(|p| (p.line, p.column)), Some((1, 1)));
        assert_eq!(tokens[1].position.map(|p| (p.line, p.column)), Some((1, 2)));

        // (source, diagnostic message, line, column of the offending token.)
        let cases: [(&str, &str, f64, f64); 2] = [
            ("*/", "Expected identifier at line 1 col 1", 1.0, 1.0),
            (" */ ", "Expected identifier at line 1 col 2", 1.0, 2.0),
        ];
        for (src, message, line, column) in cases {
            let lexed = lex(src).expect("stray closer lexes");
            let run = || {
                crate::parser::parse_with_options(
                    &lexed,
                    &crate::registry::Registry::new(),
                    &crate::parser::ParseOptions::default(),
                )
            };
            let diagnostic = *run().expect_err("stray closer fails").diagnostic.unwrap();
            assert_eq!(diagnostic.code, "P001", "{src:?}");
            assert_eq!(diagnostic.stage, "parser", "{src:?}");
            assert_eq!(diagnostic.severity, "error", "{src:?}");
            assert_eq!(diagnostic.message, message, "{src:?}");
            assert_eq!(
                diagnostic.location,
                Some(Location { line, column }),
                "{src:?}"
            );
            // Same input, same failure.
            assert_eq!(
                run().unwrap_err().diagnostic.map(|d| d.message),
                Some(message.to_owned()),
                "{src:?}"
            );
        }
    }

    /// Inline and multiline `/* ... */` comments between tokens are ordinary
    /// COMMENT tokens: the neighbours keep their lexemes and coordinates, and
    /// a program with comments in any gap still parses.
    #[test]
    fn inline_and_multiline_block_comments_lex_between_tokens() {
        // Two inline comments, one blank line before `render`.
        let src = "search synth\n/* a */ /* b */ render(o0)";
        let tokens = lex(src).unwrap();
        let got: Vec<(String, String, f64, f64)> = tokens
            .iter()
            .map(|t| {
                (
                    t.kind.to_js_string().to_owned(),
                    t.lexeme.clone(),
                    t.line.unwrap(),
                    t.col.unwrap(),
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                ("SEARCH".to_owned(), "search".to_owned(), 1.0, 1.0),
                ("IDENT".to_owned(), "synth".to_owned(), 1.0, 8.0),
                ("COMMENT".to_owned(), "/* a */".to_owned(), 2.0, 1.0),
                ("COMMENT".to_owned(), "/* b */".to_owned(), 2.0, 9.0),
                ("RENDER".to_owned(), "render".to_owned(), 2.0, 17.0),
                ("LPAREN".to_owned(), "(".to_owned(), 2.0, 23.0),
                ("OUTPUT_REF".to_owned(), "o0".to_owned(), 2.0, 24.0),
                ("RPAREN".to_owned(), ")".to_owned(), 2.0, 26.0),
                ("EOF".to_owned(), String::new(), 2.0, 27.0),
            ]
        );
        assert!(crate::parser::parse(&tokens).is_ok());

        // A comment that ends the input, and one that spans lines including
        // CRLF, both stay a single COMMENT token with correct coordinates.
        let tokens = lex("search synth\nrender(o0)/*c*/").unwrap();
        assert_eq!(tokens[6].kind, TokenType::Comment);
        assert_eq!(tokens[6].lexeme, "/*c*/");
        assert_eq!(
            tokens[6].position.map(|p| (p.line, p.column)),
            Some((2, 11))
        );
        assert!(crate::parser::parse(&tokens).is_ok());

        let src = "search synth\r\n/* a\r\nb */\r\nnoise()";
        let tokens = lex(src).unwrap();
        assert_eq!(tokens[2].kind, TokenType::Comment);
        assert_eq!(tokens[2].lexeme, "/* a\r\nb */");
        assert_eq!(tokens[2].position.map(|p| (p.line, p.column)), Some((2, 1)));
        assert_eq!(tokens[3].position.map(|p| (p.line, p.column)), Some((4, 1)));
        assert!(crate::parser::parse(&tokens).is_ok());

        // Between tokens with no surrounding whitespace the split still holds.
        let tokens = lex("filter/* mid */feedback").unwrap();
        assert_eq!(
            tokens
                .iter()
                .map(|t| (t.kind.to_js_string(), t.lexeme.clone()))
                .collect::<Vec<_>>(),
            [
                ("IDENT".to_owned(), "filter".to_owned()),
                ("COMMENT".to_owned(), "/* mid */".to_owned()),
                ("IDENT".to_owned(), "feedback".to_owned()),
                ("EOF".to_owned(), String::new()),
            ]
        );
    }

    /// The 2.x canonical failure for an unclosed comment: L003 at the opening
    /// `/*`, no tokens, no hang, and the same error on every attempt.
    #[test]
    fn unclosed_block_comment_fails_with_l003_before_any_tokens() {
        // (source, line, column of the `/*`).
        let cases: [(&str, f64, f64); 3] = [
            ("search synth\nnoise() /* unterminated", 2.0, 9.0),
            ("search synth /* unterminated", 1.0, 14.0),
            ("search synth\nrender(o0) /* trailing", 2.0, 12.0),
        ];
        for (src, line, column) in cases {
            let err = lex_error(src);
            assert_eq!(
                err.error,
                JsError::syntax(format!("Unterminated comment at line {line} col {column}")),
                "{src:?}"
            );
            let diagnostic = *err.diagnostic.clone().expect("diagnostic attached");
            assert_eq!(diagnostic.code, "L003", "{src:?}");
            assert_eq!(diagnostic.stage, "lexer", "{src:?}");
            assert_eq!(diagnostic.severity, "error", "{src:?}");
            assert_eq!(
                diagnostic.location,
                Some(Location { line, column }),
                "{src:?}"
            );
            // Deterministic: the error repeats exactly, and no token array
            // (partial or complete) is returned alongside it.
            assert_eq!(lex_error(src), err, "{src:?}");
            assert!(lex_with_diagnostics(src).is_err(), "{src:?}");
        }
    }

    #[test]
    fn legacy_coordinates_drift_like_the_reference() {
        // A function token spanning lines inside parentheses does not advance the
        // legacy line; the triple-quoted string resets the column to its last line.
        let tokens = lex("() => (1\n + 2), x\n\"\"\"a\nbc\"\"\" y").unwrap();
        let coords: Vec<_> = tokens
            .iter()
            .map(|t| (t.lexeme.as_str(), t.line.unwrap(), t.col.unwrap()))
            .collect();
        assert_eq!(
            coords,
            [
                ("(1\n + 2)", 1.0, 1.0),
                (",", 1.0, 15.0),
                ("x", 1.0, 17.0),
                ("a\nbc", 2.0, 1.0),
                ("y", 3.0, 7.0),
                ("", 3.0, 8.0),
            ]
        );
    }

    fn strings_of(tokens: &[Token]) -> Vec<String> {
        tokens
            .iter()
            .filter(|t| t.kind == TokenType::String)
            .map(|t| t.lexeme.clone())
            .collect()
    }

    #[test]
    fn string_escapes_2x_keep_lexemes_verbatim() {
        // `\"` and `\\` do not end the literal; the lexeme keeps them as written.
        assert_eq!(
            strings_of(&lex(r#"read("a\"b", x: "c\\d", 'e\'f')"#).unwrap()),
            vec![
                r#"a\"b"#.to_owned(),
                r#"c\\d"#.to_owned(),
                r#"e\'f"#.to_owned()
            ]
        );
        // An escaped newline continues a single-quoted literal (the reference's
        // L002 case, which then reports the character after it).
        assert_eq!(
            strings_of(&lex("\"a\\\nb\"").unwrap()),
            vec!["a\\\nb".to_owned()]
        );
        // A trailing backslash at EOF is an unterminated literal, not an escape
        // running past the end.
        assert_eq!(
            lex_error(r#"x = "abc\"#).error,
            JsError::syntax("Unterminated string literal at line 1 col 5")
        );
    }

    #[test]
    fn string_escapes_2x_triple_quoted_content_is_verbatim() {
        // Triple quotes hold their content verbatim: no escape processing. A
        // trailing backslash therefore does not swallow the closing delimiter,
        // which is the form the unparser emits for such a value.
        assert_eq!(
            strings_of(&lex(r#"a """x\""" """y""""#).unwrap()),
            vec!["x\\".to_owned(), "y".to_owned()]
        );
        assert_eq!(lex("a \"\"\"b\"\"\"").unwrap()[1].lexeme, "b");
        assert_eq!(lex("a \"\"\"b\\\"\"\"").unwrap()[1].lexeme, "b\\");
        // A Windows-style path ending in a single backslash survives the trip
        // through the unparser and back through the lexer unchanged.
        use crate::unparser::{UnparseOptions, format_value};
        for text in ["a\\", "a\\n\\", "\\", "a\\b", "C:\\tmp\\"] {
            let value = Value::from(text);
            let literal = format_value(
                &value,
                &Value::from("string"),
                &UnparseOptions::default(),
                &Value::Undefined,
            )
            .expect("format")
            .as_str()
            .expect("literal")
            .to_owned();
            let round_tripped = strings_of(&lex(&literal).expect("lex the emitted literal"))
                .pop()
                .expect("string token");
            assert_eq!(round_tripped, text, "literal {literal:?}");
        }
    }

    /// A value carrying a bare CR must round-trip through the unparser: a bare
    /// CR ends an ordinary quoted literal exactly as a bare LF does (L002), so
    /// the triple-quoted form — which keeps its content verbatim — is the only
    /// form that lexes back to the value unchanged. No escaping and no
    /// relaxation of the bare-CR rule.
    #[test]
    fn string_escapes_2x_bare_cr_values_round_trip() {
        for text in ["a\rb", "a\r", "\r", "a\r\rb"] {
            let literal = format_value(
                &Value::from(text),
                &Value::from("string"),
                &UnparseOptions::default(),
                &Value::Undefined,
            )
            .expect("format")
            .as_str()
            .expect("literal")
            .to_owned();
            assert!(
                literal.starts_with("\"\"\"") && literal.ends_with("\"\"\""),
                "a bare-CR value takes the triple-quoted form: {literal:?}"
            );
            // The content is kept as written, with no inserted escape.
            assert!(literal.contains(text), "content kept verbatim: {literal:?}");
            let tokens = lex(&literal).unwrap_or_else(|e| {
                panic!("the emitted literal lexes ({literal:?} for {text:?}): {e:?}")
            });
            assert_eq!(strings_of(&tokens), vec![text.to_owned()], "{literal:?}");
        }
        // An ordinary LF value keeps the same triple-quoted form.
        assert_eq!(
            format_value(
                &Value::from("a\nb"),
                &Value::from("string"),
                &UnparseOptions::default(),
                &Value::Undefined,
            )
            .expect("format")
            .as_str()
            .expect("literal"),
            "\"\"\"a\nb\"\"\""
        );
        // A value with no break stays an ordinary double-quoted literal.
        assert_eq!(
            format_value(
                &Value::from("a b"),
                &Value::from("string"),
                &UnparseOptions::default(),
                &Value::Undefined,
            )
            .expect("format")
            .as_str()
            .expect("literal"),
            "\"a b\""
        );
    }

    #[test]
    fn string_escapes_2x_unterminated_reports_accurate_location() {
        // EOF: the literal opened at line 2 col 9 is reported there, and the
        // span stops at end of input.
        let err = lex_error("search synth\nlet x = \"abc");
        let diag = *err.diagnostic.expect("diagnostic");
        assert_eq!(diag.code, "L002");
        assert_eq!(diag.stage, "lexer");
        assert_eq!(diag.message, "Unterminated string literal at line 2 col 9");
        assert_eq!(
            diag.location,
            Some(Location {
                line: 2.0,
                column: 9.0
            })
        );
        assert_eq!(
            diag.span,
            Some(Span {
                start: 21.0,
                end: 25.0
            })
        );
        assert_eq!(
            err.error,
            JsError::syntax("Unterminated string literal at line 2 col 9")
        );

        // Unescaped newline: the same location, with the span ending at the
        // newline rather than past it, and no crash on the next line.
        let err = lex_error("search synth\nlet x = \"ab\ncd\"");
        let diag = *err.diagnostic.expect("diagnostic");
        assert_eq!(diag.code, "L002");
        assert_eq!(
            diag.location,
            Some(Location {
                line: 2.0,
                column: 9.0
            })
        );
        assert_eq!(
            diag.span,
            Some(Span {
                start: 21.0,
                end: 24.0
            })
        );

        // The message matches the source-derived location even after a literal
        // holding an escaped newline, whose drifting legacy bookkeeping used to
        // lag one line behind (it reported col 9 of line 2 for a line-3 literal).
        let drifted = lex_error("let x = \"a\\\nb\"\nlet y = \"oops");
        let diag = *drifted.diagnostic.expect("diagnostic");
        assert_eq!(diag.message, "Unterminated string literal at line 3 col 9");
        assert_eq!(
            diag.location,
            Some(Location {
                line: 3.0,
                column: 9.0
            })
        );
        assert_eq!(
            diag.span,
            Some(Span {
                start: 23.0,
                end: 28.0
            })
        );

        let clean = lex_error("let x = 1\nlet y = \"oops");
        let diag = *clean.diagnostic.expect("diagnostic");
        assert_eq!(diag.message, "Unterminated string literal at line 2 col 9");
        assert_eq!(
            diag.location,
            Some(Location {
                line: 2.0,
                column: 9.0
            })
        );
    }

    /// Triple quotes are matched before the single/double quote branch, hold
    /// their inner content verbatim across newlines, and advance line/col so
    /// the tokens after the literal keep their real coordinates.
    #[test]
    fn string_escapes_2x_triple_quoted_matches_before_single_quotes() {
        // `""` is the empty string, not the start of a triple quote.
        assert_eq!(strings_of(&lex("\"\"").unwrap()), vec![String::new()]);
        assert_eq!(strings_of(&lex("''").unwrap()), vec![String::new()]);
        // `"""x"""` is one STRING, never `""` followed by `x` etc.
        let tokens = lex("\"\"\"x\"\"\"").unwrap();
        assert_eq!(
            tokens
                .iter()
                .map(|t| (t.kind.to_js_string(), t.lexeme.clone()))
                .collect::<Vec<_>>(),
            vec![
                ("STRING".to_owned(), "x".to_owned()),
                ("EOF".to_owned(), String::new())
            ]
        );
        // Quotes inside the body only close when three line up together.
        assert_eq!(
            strings_of(&lex("f(\"\"\"a\"b\n\"\"c\"\"\")").unwrap()),
            vec!["a\"b\n\"\"c".to_owned()]
        );
        // Raw lexeme: no escape handling, so `\"` and `\n` stay two units.
        assert_eq!(
            strings_of(&lex("\"\"\"a\\\"b\\\\c\\n\"\"\"").unwrap()),
            vec!["a\\\"b\\\\c\\n".to_owned()]
        );
    }

    /// A triple-quoted literal spanning newlines shifts the following token by
    /// exactly the lines it consumed, and the closing delimiter's column.
    #[test]
    fn string_escapes_2x_triple_quoted_advances_positions() {
        let tokens = lex("x = \"\"\"a\nb\nc\"\"\" y").unwrap();
        let strings: Vec<_> = tokens
            .iter()
            .filter(|t| t.kind == TokenType::String)
            .map(|t| (t.lexeme.clone(), t.position))
            .collect();
        assert_eq!(strings.len(), 1);
        assert_eq!(strings[0].0, "a\nb\nc");
        assert_eq!(
            strings[0].1.map(|p| (p.line, p.column, p.start, p.end)),
            Some((1, 5, 4, 15))
        );
        let y = tokens
            .iter()
            .find(|t| t.lexeme == "y")
            .and_then(|t| t.position)
            .expect("token after the literal");
        assert_eq!((y.line, y.column), (3, 6));
        // The offset counts the three lines the literal consumed verbatim.
        assert_eq!(y.start, 16);
    }

    /// An unclosed triple-quoted literal reports L002 at its opening quotes
    /// with a span to end of input, on the line the literal was reported from.
    #[test]
    fn string_escapes_2x_triple_quoted_unterminated_reports_l002() {
        for (src, message, (line, column), (start, end)) in [
            (
                "let x = \"\"\"abc",
                "Unterminated triple-quoted string at line 1 col 9",
                (1.0, 9.0),
                (8.0, 14.0),
            ),
            (
                "let x = 1\nlet y = \"\"\"a\nb",
                "Unterminated triple-quoted string at line 2 col 9",
                (2.0, 9.0),
                (18.0, 24.0),
            ),
            // Two closing quotes are not a delimiter.
            (
                "\"\"\"a\"\"",
                "Unterminated triple-quoted string at line 1 col 1",
                (1.0, 1.0),
                (0.0, 6.0),
            ),
        ] {
            let err = lex_error(src);
            let diag = *err.diagnostic.expect("diagnostic");
            assert_eq!(diag.code, "L002", "{src:?}");
            assert_eq!(diag.stage, "lexer", "{src:?}");
            assert_eq!(diag.message, message, "{src:?}");
            assert_eq!(err.error, JsError::syntax(message), "{src:?}");
            assert_eq!(diag.location, Some(Location { line, column }), "{src:?}");
            assert_eq!(diag.span, Some(Span { start, end }), "{src:?}");
        }
    }

    /// Both single and double quotes take the same escape contract: `\"`,
    /// `\'` and `\\` advance one unit past the backslash, an escaped LF and an
    /// escaped CRLF continue the literal, and the lexeme keeps the raw body.
    #[test]
    fn string_escapes_2x_quoted_escapes_and_continuations() {
        for (src, want) in [
            ("\"a\\\"b\"", "a\\\"b"),
            ("'a\\\'b'", "a\\\'b"),
            ("\"a\\\\b\"", "a\\\\b"),
            ("'a\\\\b'", "a\\\\b"),
            ("\"a\\\nb\"", "a\\\nb"),
            ("'a\\\nb'", "a\\\nb"),
            ("\"a\\\r\nb\"", "a\\\r\nb"),
            ("'a\\\r\nb'", "a\\\r\nb"),
        ] {
            let tokens = lex(src).unwrap_or_else(|e| panic!("{src:?}: {e:?}"));
            assert_eq!(strings_of(&tokens), vec![want.to_owned()], "{src:?}");
            // A continued literal resumes on the line after the break.
            let next = tokens
                .iter()
                .find(|t| t.lexeme == "z")
                .and_then(|t| t.position);
            assert_eq!(next, None, "{src:?} has no extra token");
        }
        // The token after an escaped break sits on the continuation line.
        let tokens = lex("\"a\\\r\nb\" z").unwrap();
        let z = tokens
            .iter()
            .find(|t| t.lexeme == "z")
            .and_then(|t| t.position)
            .expect("token after the literal");
        assert_eq!((z.line, z.column, z.start), (2, 4, 8));
    }

    /// A bare LF, a bare CR or EOF before the closing quote is L002 at the
    /// opening quote, with the span stopping at the offending unit.
    #[test]
    fn string_escapes_2x_bare_breaks_and_eof_report_l002() {
        for (src, (line, column), (start, end)) in [
            ("let x = \"ab\ncd\"", (1.0, 9.0), (8.0, 11.0)),
            ("let x = 'ab\ncd'", (1.0, 9.0), (8.0, 11.0)),
            ("let x = \"ab\rcd\"", (1.0, 9.0), (8.0, 11.0)),
            ("let x = 'ab\rcd'", (1.0, 9.0), (8.0, 11.0)),
            ("let x = \"ab", (1.0, 9.0), (8.0, 11.0)),
            ("let x = 'ab", (1.0, 9.0), (8.0, 11.0)),
            ("let x = \"ab\\", (1.0, 9.0), (8.0, 12.0)),
            ("let x = 'ab\\", (1.0, 9.0), (8.0, 12.0)),
            ("\"ab\ncd\"", (1.0, 1.0), (0.0, 3.0)),
            ("'ab\ncd'", (1.0, 1.0), (0.0, 3.0)),
            ("\"ab\rcd\"", (1.0, 1.0), (0.0, 3.0)),
            ("'ab\rcd'", (1.0, 1.0), (0.0, 3.0)),
        ] {
            let err = lex_error(src);
            let diag = *err.diagnostic.expect("diagnostic");
            assert_eq!(diag.code, "L002", "{src:?}");
            assert_eq!(diag.stage, "lexer", "{src:?}");
            assert_eq!(diag.location, Some(Location { line, column }), "{src:?}");
            assert_eq!(diag.span, Some(Span { start, end }), "{src:?}");
            assert_eq!(
                err.error,
                JsError::syntax(format!(
                    "Unterminated string literal at line {line} col {column}"
                )),
                "{src:?}"
            );
        }
    }

    #[test]
    fn string_escapes_2x_parser_accepts_escaped_arguments() {
        use crate::parser::parse;
        let src = "search synth\nread(o0).subchain(name: \"a\\\"b\", id: \"c\\\\d\") { .subchainFilter() }.write(o1)";
        let ast = parse(&lex(src).unwrap()).expect("escaped subchain arguments parse");
        let subchain = ast.get("plans").at(0).get("chain").at(1);
        assert_eq!(*subchain.get("name"), Value::from(r#"a\"b"#));
        assert_eq!(*subchain.get("id"), Value::from(r#"c\\d"#));
    }
}

#[cfg(test)]
mod block_comment_separation_2x_tests {
    use super::*;

    /// `(type, lexeme, line, col, position)` of one non-EOF token.
    type Shape = (String, String, Option<f64>, Option<f64>, Option<Position>);

    /// Tokens as [`Shape`] tuples, EOF dropped.
    fn shape(src: &str) -> Vec<Shape> {
        lex(src)
            .expect("source should lex")
            .into_iter()
            .filter(|t| t.kind != TokenType::Eof)
            .map(|t| {
                (
                    t.kind.to_js_string(),
                    t.lexeme.clone(),
                    t.line,
                    t.col,
                    t.position,
                )
            })
            .collect()
    }

    /// `a/*c*/b` is two identifiers, not one `ab`: the inline block comment is
    /// its own COMMENT token and the neighbours keep source-derived positions
    /// (canonical 2.x `lang/lexer.js`).
    #[test]
    fn inline_block_comment_separates_adjacent_identifiers() {
        let tokens = shape("a/*c*/b");
        assert_eq!(
            tokens
                .iter()
                .map(|(kind, lexeme, line, col, _)| (kind.as_str(), lexeme.as_str(), *line, *col))
                .collect::<Vec<_>>(),
            vec![
                ("IDENT", "a", Some(1.0), Some(1.0)),
                ("COMMENT", "/*c*/", Some(1.0), Some(2.0)),
                ("IDENT", "b", Some(1.0), Some(7.0)),
            ]
        );
        assert_eq!(
            tokens[0].4,
            Some(Position {
                line: 1,
                column: 1,
                start: 0,
                end: 1
            })
        );
        assert_eq!(
            tokens[2].4,
            Some(Position {
                line: 1,
                column: 7,
                start: 6,
                end: 7
            })
        );
    }

    /// `1/*c*/2` stays two NUMBER literals; a comment can never be absorbed
    /// into a numeric lexeme.
    #[test]
    fn inline_block_comment_separates_adjacent_numbers() {
        let tokens = shape("1/*c*/2");
        assert_eq!(
            tokens
                .iter()
                .map(|(kind, lexeme, line, col, _)| (kind.as_str(), lexeme.as_str(), *line, *col))
                .collect::<Vec<_>>(),
            vec![
                ("NUMBER", "1", Some(1.0), Some(1.0)),
                ("COMMENT", "/*c*/", Some(1.0), Some(2.0)),
                ("NUMBER", "2", Some(1.0), Some(7.0)),
            ]
        );
        assert_eq!(
            tokens[2].4,
            Some(Position {
                line: 1,
                column: 7,
                start: 6,
                end: 7
            })
        );
    }

    /// `o0/*c*/.write` keeps the output reference, the DOT and WRITE apart,
    /// with the DOT at 1:8 and `write` at 1:9.
    #[test]
    fn inline_block_comment_keeps_output_reference_member_chain_apart() {
        let tokens = shape("o0/*c*/.write");
        assert_eq!(
            tokens
                .iter()
                .map(|(kind, lexeme, line, col, _)| (kind.as_str(), lexeme.as_str(), *line, *col))
                .collect::<Vec<_>>(),
            vec![
                ("OUTPUT_REF", "o0", Some(1.0), Some(1.0)),
                ("COMMENT", "/*c*/", Some(1.0), Some(3.0)),
                ("DOT", ".", Some(1.0), Some(8.0)),
                ("WRITE", "write", Some(1.0), Some(9.0)),
            ]
        );
        assert_eq!(
            tokens[0].4,
            Some(Position {
                line: 1,
                column: 1,
                start: 0,
                end: 2
            })
        );
        assert_eq!(
            tokens[2].4,
            Some(Position {
                line: 1,
                column: 8,
                start: 7,
                end: 8
            })
        );
        assert_eq!(
            tokens[3].4,
            Some(Position {
                line: 1,
                column: 9,
                start: 8,
                end: 13
            })
        );
        // The comment between a call and its member segment does not break the
        // chain: the parser still sees DOT then WRITE.
        assert!(
            crate::parser::parse(&lex("search synth\nread(o0)/*c*/.write(o1)").unwrap()).is_ok()
        );
    }

    /// Block comments do not nest: `/* a /* b */` ends at the first `*/`, so
    /// the trailing `c` is source outside the comment and lexes at 1:14.
    #[test]
    fn block_comments_do_not_nest() {
        let tokens = shape("/* a /* b */ c");
        assert_eq!(
            tokens
                .iter()
                .map(|(kind, lexeme, line, col, _)| (kind.as_str(), lexeme.as_str(), *line, *col))
                .collect::<Vec<_>>(),
            vec![
                ("COMMENT", "/* a /* b */", Some(1.0), Some(1.0)),
                ("IDENT", "c", Some(1.0), Some(14.0)),
            ]
        );
        assert_eq!(
            tokens[0].4,
            Some(Position {
                line: 1,
                column: 1,
                start: 0,
                end: 12
            })
        );
        assert_eq!(
            tokens[1].4,
            Some(Position {
                line: 1,
                column: 14,
                start: 13,
                end: 14
            })
        );
    }

    /// A block comment holding a line break advances line and column: `b` in
    /// `a /* line1\nline2 */ b` sits at line 2 column 10, in both the legacy
    /// fields and the source-derived position.
    #[test]
    fn multiline_block_comment_advances_line_and_column() {
        let src = "a /* line1\nline2 */ b";
        let tokens = shape(src);
        assert_eq!(
            tokens
                .iter()
                .map(|(kind, lexeme, line, col, _)| (kind.as_str(), lexeme.as_str(), *line, *col))
                .collect::<Vec<_>>(),
            vec![
                ("IDENT", "a", Some(1.0), Some(1.0)),
                ("COMMENT", "/* line1\nline2 */", Some(1.0), Some(3.0)),
                ("IDENT", "b", Some(2.0), Some(10.0)),
            ]
        );
        assert_eq!(
            tokens[1].4,
            Some(Position {
                line: 1,
                column: 3,
                start: 2,
                end: 19
            })
        );
        assert_eq!(
            tokens[2].4,
            Some(Position {
                line: 2,
                column: 10,
                start: 20,
                end: 21
            })
        );
    }

    /// An unterminated block comment raises L003 anchored at the opening `/*`
    /// and returns no token array.
    #[test]
    fn unterminated_block_comment_raises_l003_at_the_opening() {
        let err = lex_with_diagnostics("/* unterminated").expect_err("must fail");
        let diagnostic = err.diagnostic.as_ref().expect("diagnostic attached");
        assert_eq!(diagnostic.code, "L003");
        assert_eq!(diagnostic.stage, "lexer");
        assert_eq!(diagnostic.message, "Unterminated comment at line 1 col 1");
        assert_eq!(
            err.error,
            JsError::syntax("Unterminated comment at line 1 col 1")
        );
        assert_eq!(
            diagnostic.location,
            Some(Location {
                line: 1.0,
                column: 1.0
            })
        );
        // Anchored on the opening `/*`, spanning to end of input.
        assert_eq!(
            diagnostic.span,
            Some(Span {
                start: 0.0,
                end: 15.0
            })
        );

        // The same failure when the comment follows real tokens: still anchored
        // at its own opening, never at the token before it.
        let err = lex_with_diagnostics("o0 /* unterminated").expect_err("must fail");
        let diagnostic = err.diagnostic.as_ref().expect("diagnostic attached");
        assert_eq!(diagnostic.code, "L003");
        assert_eq!(
            diagnostic.location,
            Some(Location {
                line: 1.0,
                column: 4.0
            })
        );
        assert_eq!(
            diagnostic.span,
            Some(Span {
                start: 3.0,
                end: 18.0
            })
        );
    }
}

/// Numeric literal boundaries of the 2.x grammar, verified against the live
/// reference lexer (`noisemaker-2.x shaders/src/lang/lexer.js`).
///
/// The literal grammar is `digits ['.' digits]` with an optional leading dot and
/// no exponent form. So `.5` is one NUMBER, `12.` is `NUMBER` + `DOT` (the
/// trailing dot is a member access, never part of the number), a second dot
/// starts a fresh number, and `e` never joins a number: `1e5` is `1` + `e5`.
#[cfg(test)]
mod numeric_literal_boundaries_2x_tests {
    use super::*;
    use crate::js;

    /// `(type, lexeme, line, column, start, end)` per token, EOF excluded.
    fn shape(src: &str) -> Vec<(String, String, f64, f64, usize, usize)> {
        lex(src)
            .unwrap_or_else(|e| panic!("{src:?} should lex: {e}"))
            .into_iter()
            .filter(|t| t.kind != TokenType::Eof)
            .map(|t| {
                let p = t.position.expect("lexer tokens carry a position");
                (
                    t.kind.to_js_string(),
                    t.lexeme,
                    t.line.expect("line"),
                    t.col.expect("col"),
                    p.start,
                    p.end,
                )
            })
            .collect()
    }

    fn kinds_and_positions(src: &str) -> Vec<(String, String, f64, f64)> {
        shape(src)
            .into_iter()
            .map(|(k, l, line, col, _, _)| (k, l, line, col))
            .collect()
    }

    fn names(src: &str) -> Vec<String> {
        shape(src)
            .into_iter()
            .map(|(k, l, _, _, _, _)| format!("{k}:{l}"))
            .collect()
    }

    /// `.5` is a single NUMBER literal anchored at its leading dot.
    #[test]
    fn leading_dot_is_one_number() {
        assert_eq!(
            kinds_and_positions(".5"),
            vec![("NUMBER".to_owned(), ".5".to_owned(), 1.0, 1.0),]
        );
        assert_eq!(
            shape(".5"),
            vec![("NUMBER".to_owned(), ".5".to_owned(), 1.0, 1.0, 0, 2)]
        );
        // After a separator the leading-dot literal keeps its own column.
        assert_eq!(
            kinds_and_positions("let x = .5"),
            vec![
                ("LET".to_owned(), "let".to_owned(), 1.0, 1.0),
                ("IDENT".to_owned(), "x".to_owned(), 1.0, 5.0),
                ("EQUAL".to_owned(), "=".to_owned(), 1.0, 7.0),
                ("NUMBER".to_owned(), ".5".to_owned(), 1.0, 9.0),
            ]
        );
    }

    /// `12.` is `NUMBER:12` then `DOT` at 1:3 — the dot is not absorbed.
    #[test]
    fn trailing_dot_splits_into_number_and_dot() {
        assert_eq!(
            kinds_and_positions("12."),
            vec![
                ("NUMBER".to_owned(), "12".to_owned(), 1.0, 1.0),
                ("DOT".to_owned(), ".".to_owned(), 1.0, 3.0),
            ]
        );
        assert_eq!(
            shape("12."),
            vec![
                ("NUMBER".to_owned(), "12".to_owned(), 1.0, 1.0, 0, 2),
                ("DOT".to_owned(), ".".to_owned(), 1.0, 3.0, 2, 3),
            ]
        );
    }

    /// `12.blur()` keeps the member call reachable: NUMBER, DOT, IDENT, LPAREN,
    /// RPAREN at the reference columns.
    #[test]
    fn trailing_dot_before_member_call_keeps_the_chain() {
        assert_eq!(
            kinds_and_positions("12.blur()"),
            vec![
                ("NUMBER".to_owned(), "12".to_owned(), 1.0, 1.0),
                ("DOT".to_owned(), ".".to_owned(), 1.0, 3.0),
                ("IDENT".to_owned(), "blur".to_owned(), 1.0, 4.0),
                ("LPAREN".to_owned(), "(".to_owned(), 1.0, 8.0),
                ("RPAREN".to_owned(), ")".to_owned(), 1.0, 9.0),
            ]
        );
        // Offsets cover the whole input without gaps or overlap.
        let spans: Vec<(usize, usize)> =
            shape("12.blur()").into_iter().map(|t| (t.4, t.5)).collect();
        assert_eq!(spans, vec![(0, 2), (2, 3), (3, 7), (7, 8), (8, 9)]);
    }

    /// A second dot starts a new leading-dot NUMBER rather than extending the
    /// first: `1.2.3` is `NUMBER:1.2` then `NUMBER:.3`.
    #[test]
    fn second_dot_starts_a_new_number() {
        assert_eq!(
            kinds_and_positions("1.2.3"),
            vec![
                ("NUMBER".to_owned(), "1.2".to_owned(), 1.0, 1.0),
                ("NUMBER".to_owned(), ".3".to_owned(), 1.0, 4.0),
            ]
        );
        assert_eq!(
            shape("1.2.3"),
            vec![
                ("NUMBER".to_owned(), "1.2".to_owned(), 1.0, 1.0, 0, 3),
                ("NUMBER".to_owned(), ".3".to_owned(), 1.0, 4.0, 3, 5),
            ]
        );
    }

    /// There is no exponent form: `e` and `E` begin identifiers, so `1e5` never
    /// becomes one NUMBER (and never a NaN-producing literal).
    #[test]
    fn exponent_marker_never_joins_a_number() {
        assert_eq!(
            names("1e5"),
            vec!["NUMBER:1".to_owned(), "IDENT:e5".to_owned()]
        );
        assert_eq!(
            kinds_and_positions("1e5"),
            vec![
                ("NUMBER".to_owned(), "1".to_owned(), 1.0, 1.0),
                ("IDENT".to_owned(), "e5".to_owned(), 1.0, 2.0),
            ]
        );
        assert_eq!(
            names("1e-3"),
            vec![
                "NUMBER:1".to_owned(),
                "IDENT:e".to_owned(),
                "MINUS:-".to_owned(),
                "NUMBER:3".to_owned(),
            ]
        );
        assert_eq!(
            kinds_and_positions("1e-3"),
            vec![
                ("NUMBER".to_owned(), "1".to_owned(), 1.0, 1.0),
                ("IDENT".to_owned(), "e".to_owned(), 1.0, 2.0),
                ("MINUS".to_owned(), "-".to_owned(), 1.0, 3.0),
                ("NUMBER".to_owned(), "3".to_owned(), 1.0, 4.0),
            ]
        );
        assert_eq!(
            names("1E5"),
            vec!["NUMBER:1".to_owned(), "IDENT:E5".to_owned()]
        );
    }

    /// The well-formed spellings stay a single NUMBER, so the boundary rules
    /// above never leak into ordinary literals.
    #[test]
    fn interior_and_trailing_digits_stay_one_number() {
        for (src, lexeme) in [
            ("0.25", "0.25"),
            ("0.5", "0.5"),
            ("12.5", "12.5"),
            ("12.0", "12.0"),
        ] {
            assert_eq!(
                shape(src),
                vec![(
                    "NUMBER".to_owned(),
                    lexeme.to_owned(),
                    1.0,
                    1.0,
                    0,
                    src.len()
                )],
                "{src:?}"
            );
        }
    }

    /// Every boundary token's source-derived position agrees with its legacy
    /// `line`/`col` (all of these sources are single-line), its span is exactly
    /// the lexeme's UTF-16 length, and consecutive spans are contiguous: a
    /// one-column drift in either coordinate system fails here.
    #[test]
    fn boundary_token_positions_track_columns_and_spans() {
        for src in [
            ".5",
            "12.",
            "12.blur()",
            "1.2.3",
            "1e5",
            "1e-3",
            "0.25",
            "12.5",
        ] {
            let tokens = lex(src).unwrap();
            let mut expected_start = 0usize;
            for t in &tokens {
                if t.kind == TokenType::Eof {
                    continue;
                }
                let p = t.position.unwrap_or_else(|| panic!("{src:?} {t:?}"));
                assert_eq!(p.line as f64, t.line.expect("line"), "{src:?} {t:?}");
                assert_eq!(p.column as f64, t.col.expect("col"), "{src:?} {t:?}");
                assert_eq!(p.start, expected_start, "{src:?} {t:?}");
                assert_eq!(
                    p.end - p.start,
                    t.lexeme.encode_utf16().count(),
                    "{src:?} {t:?}"
                );
                expected_start = p.end;
            }
            assert_eq!(expected_start, src.encode_utf16().count(), "{src:?}");
        }
        // The DOT of `12.` is a one-column token at 1:3.
        assert_eq!(
            lex("12.").unwrap()[1].position,
            Some(Position {
                line: 1,
                column: 3,
                start: 2,
                end: 3
            })
        );
        // The leading-dot NUMBER of `.5` spans both characters from 1:1.
        assert_eq!(
            lex(".5").unwrap()[0].position,
            Some(Position {
                line: 1,
                column: 1,
                start: 0,
                end: 2
            })
        );
    }

    /// Every NUMBER lexeme at these boundaries is a finite plain decimal that
    /// round-trips through the reference's number formatting: the split forms
    /// never yield `NaN` or a truncated literal.
    #[test]
    fn boundary_numbers_are_finite_and_round_trip() {
        for src in [
            ".5",
            "12.",
            "12.blur()",
            "1.2.3",
            "1e5",
            "1e-3",
            "0.25",
            "12.5",
        ] {
            for token in lex(src).unwrap() {
                if token.kind != TokenType::Number {
                    continue;
                }
                let lexeme = &token.lexeme;
                assert!(!lexeme.contains(['e', 'E']), "{src:?} {token:?}");
                let value = js::parse_float(lexeme);
                assert!(value.is_finite(), "{src:?} {token:?}");
                // The reference's formatting of the value re-parses to the same
                // value: no boundary lexeme is truncated or NaN-shaped. (`.5`
                // formats as `0.5`, so the strings need not match literally.)
                assert_eq!(
                    js::parse_float(&js::number_to_string(value)),
                    value,
                    "{src:?}"
                );
            }
        }
    }
}

// The 2.x arrow contract: a body is one `FUNC` token whose own brackets all
// close inside it, and a string or block comment in it is skipped whole so
// their separators stay body text. The body may be empty: the reference emits
// the `FUNC` token with empty text and leaves validity to the validator, so an
// empty body is a diagnostic (`S001`), not a lexer rejection.
#[cfg(test)]
mod arrow_function_lexing_2x_tests {
    use super::*;

    /// The `(TYPE, lexeme)` stream of `src`, `EOF` included.
    fn scanned(src: &str) -> Vec<(TokenType, String)> {
        lex(src)
            .unwrap_or_else(|err| panic!("{src:?} lexes: {err:?}"))
            .into_iter()
            .map(|t| (t.kind, t.lexeme))
            .collect()
    }

    /// The `(CODE, message)` of a rejected lex.
    fn rejection(src: &str) -> (String, String) {
        let err = lex_with_diagnostics(src).expect_err("lexing should reject");
        let diagnostic = err.diagnostic.expect("diagnostic");
        (diagnostic.code.to_owned(), diagnostic.message.clone())
    }

    #[test]
    fn canonical_bodies_are_one_func_token_stopping_at_a_top_level_separator() {
        // Nested parens inside a call: the body ends at the `)` closing
        // `render(` and does not swallow it.
        assert_eq!(
            scanned("render(() => 1 + (2 * 3))"),
            vec![
                (TokenType::Render, "render".to_owned()),
                (TokenType::LParen, "(".to_owned()),
                (TokenType::Func, "1 + (2 * 3)".to_owned()),
                (TokenType::RParen, ")".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
        // A call-bearing body keeps its parens, and its top-level comma ends it.
        assert_eq!(
            scanned("() => (time * 2 + Math.sin(time)), x"),
            vec![
                (TokenType::Func, "(time * 2 + Math.sin(time))".to_owned()),
                (TokenType::Comma, ",".to_owned()),
                (TokenType::Ident, "x".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
        // Indexing after an array literal: the `,` inside `[]` is body text and
        // the newline after the body ends it.
        assert_eq!(
            scanned("() => [1, 2][0]\nnext"),
            vec![
                (TokenType::Func, "[1, 2][0]".to_owned()),
                (TokenType::Ident, "next".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
        // `;` at depth 0 ends the body too.
        assert_eq!(
            scanned("() => (1) + [2]; y"),
            vec![
                (TokenType::Func, "(1) + [2]".to_owned()),
                (TokenType::Semicolon, ";".to_owned()),
                (TokenType::Ident, "y".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
    }

    #[test]
    fn string_and_block_comment_in_a_body_do_not_end_it_early() {
        // The quoted `,` and `)` and the commented `)` are body text: the body
        // runs on to the comma after the comment.
        assert_eq!(
            scanned("f(() => \"a,b)\" /* ) */, g)"),
            vec![
                (TokenType::Ident, "f".to_owned()),
                (TokenType::LParen, "(".to_owned()),
                (TokenType::Func, "\"a,b)\" /* ) */".to_owned()),
                (TokenType::Comma, ",".to_owned()),
                (TokenType::Ident, "g".to_owned()),
                (TokenType::RParen, ")".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
        // A separator inside a string nested in the body's own brackets does
        // not close them either.
        assert_eq!(
            scanned("() => (x + \"a)b\") * 2\nnext"),
            vec![
                (TokenType::Func, "(x + \"a)b\") * 2".to_owned()),
                (TokenType::Ident, "next".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
        // `/*`/`*/` inside a string is string text, not a comment.
        assert_eq!(
            scanned("() => \"/*\" + `}` ; z"),
            vec![
                (TokenType::Func, "\"/*\" + `}`".to_owned()),
                (TokenType::Semicolon, ";".to_owned()),
                (TokenType::Ident, "z".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
    }

    #[test]
    fn empty_body_is_a_func_token_with_an_empty_lexeme() {
        // The reference does not reject an empty arrow body while lexing: it
        // emits the FUNC token with empty text and leaves the validity to the
        // validator's `new Function(...)` check, which reports S001 and makes
        // `compileGraph` throw ERR_COMPILATION_FAILED.
        for src in ["() => ", "() => \nnext", "() =>,", "render(() => )"] {
            let (kind, lexeme) = scanned(src)
                .into_iter()
                .find(|(kind, _)| *kind == TokenType::Func)
                .unwrap_or_else(|| panic!("{src:?} has a FUNC token: {:?}", scanned(src)));
            assert_eq!(kind, TokenType::Func, "{src:?}");
            assert_eq!(lexeme, "", "{src:?}");
        }
        // The body still ends at a top-level separator and a newline ends the
        // body rather than being part of it.
        assert_eq!(
            scanned("() => , x"),
            vec![
                (TokenType::Func, String::new()),
                (TokenType::Comma, ",".to_owned()),
                (TokenType::Ident, "x".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
    }

    #[test]
    fn unclosed_or_mismatched_delimiters_in_a_body_are_l001() {
        for src in [
            "() => (1 + 2]",
            "() => [1, 2)",
            "() => (time + 1",
            "() => {a: 1",
            "() => ([1]",
            // Crossed pairs balance by count but not by nesting: only a stack
            // rejects them.
            "() => ([)]",
            "() => ({)}",
            // The mismatch is inside a surrounding call, so the body's `[` is
            // still open when `)` arrives.
            "f(() => [1, 2), x)",
        ] {
            let (code, message) = rejection(src);
            assert_eq!(code, "L001", "{src:?}");
            assert_eq!(
                message, "Unbalanced delimiter in arrow function body",
                "{src:?}"
            );
        }
    }

    #[test]
    fn balanced_body_across_a_newline_still_lexes_as_one_token() {
        // The multiline body is balanced and non-empty, so only the depth rule
        // decides and it stays one `FUNC` token.
        assert_eq!(
            scanned("() => (a\n + \"b}\"), x"),
            vec![
                (TokenType::Func, "(a\n + \"b}\")".to_owned()),
                (TokenType::Comma, ",".to_owned()),
                (TokenType::Ident, "x".to_owned()),
                (TokenType::Eof, String::new()),
            ]
        );
    }
}
