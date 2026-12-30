//! Port of `runtime/tags.js`: effect tags and effect namespaces.
//!
//! Tags are curated labels for discovering and grouping effects; the tag table
//! is fixed ([`TAG_DEFINITIONS`]). Namespaces group effects for the DSL's
//! `search` directive: the built-in ones ([`BUILTIN_NAMESPACES`]) are always
//! registered, and hosts add their own with [`Registry::register_namespace`].
//! The reference keeps the namespace table in a module-level map behind a
//! read-only `NAMESPACE_DESCRIPTIONS` proxy and a live `VALID_NAMESPACES`
//! array; here it lives in the [`Registry`], readable through
//! [`Registry::namespace_descriptions`], [`Registry::valid_namespaces`] and
//! [`Registry::get_namespace_description`] and writable only through
//! [`Registry::register_namespace`] and [`Registry::unregister_namespace`]
//! (the proxy's "use registerNamespace()" rule, enforced by the type system).
//! The parser's `search` directive accepts exactly the registered namespaces.

use crate::error::JsError;
use crate::lexer::TokenType;
use crate::lexer::is_reserved_keyword;
use crate::registry::Registry;
use crate::value::{Object, Value};

/// One entry of `TAG_DEFINITIONS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TagDefinition {
    pub id: &'static str,
    pub description: &'static str,
}

impl TagDefinition {
    /// `{id, description}`.
    pub fn to_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("id", Value::from(self.id));
        o.insert("description", Value::from(self.description));
        Value::Object(o)
    }
}

const fn tag(id: &'static str, description: &'static str) -> TagDefinition {
    TagDefinition { id, description }
}

/// `TAG_DEFINITIONS`, in the reference's key order.
pub const TAG_DEFINITIONS: &[TagDefinition] = &[
    tag("color", "Color manipulation"),
    tag("distort", "Input distortion"),
    tag("edges", "Accentuate or isolate texture edges"),
    tag("geometric", "Shapes"),
    tag("lens", "Emulated camera lens effects"),
    tag("noise", "Very noisy"),
    tag("transform", "Moves stuff around"),
    tag("util", "Utility function"),
    tag("sim", "Simulations with temporal state"),
    tag("3d", "3D volumetric effects"),
    tag("audio", "Audio-reactive effects"),
    tag("agents", "Particle and agent-based systems"),
    tag("antialiasing", "Edge smoothing and antialiasing"),
    tag("artist", "Artistic media emulation"),
    tag("blend", "Compositing and blend modes"),
    tag("blur", "Blur and softening"),
    tag("fractal", "Fractal patterns"),
    tag("geometry", "3D mesh geometry"),
    tag("glitch", "Glitch and corruption effects"),
    tag("image", "Image-input effects"),
    tag("mesh", "3D mesh rendering"),
    tag("midi", "MIDI-reactive effects"),
    tag("palette", "Color palette mapping"),
    tag("pattern", "Repeating or structured patterns"),
    tag("pixel", "Pixelation and pixel-level effects"),
    tag("text", "Text rendering"),
    tag("tiling", "Seamless tiling"),
    tag("video", "Video-input effects"),
];

/// `VALID_TAGS`: the ids of [`TAG_DEFINITIONS`], in order.
pub const VALID_TAGS: &[&str] = &[
    "color",
    "distort",
    "edges",
    "geometric",
    "lens",
    "noise",
    "transform",
    "util",
    "sim",
    "3d",
    "audio",
    "agents",
    "antialiasing",
    "artist",
    "blend",
    "blur",
    "fractal",
    "geometry",
    "glitch",
    "image",
    "mesh",
    "midi",
    "palette",
    "pattern",
    "pixel",
    "text",
    "tiling",
    "video",
];

/// `BUILTIN_NAMESPACE`: the namespace that needs no `search` directive.
pub const BUILTIN_NAMESPACE: &str = "io";

/// `IO_FUNCTIONS`: the pipeline I/O functions of the built-in `io` namespace.
pub const IO_FUNCTIONS: &[&str] = &["read", "write", "read3d", "write3d", "render", "render3d"];

/// The built-in namespaces with their descriptions, in registration order.
pub const BUILTIN_NAMESPACES: &[(&str, &str)] = &[
    (
        "io",
        "Pipeline I/O functions (built-in, no search required)",
    ),
    (
        "classicNoisedeck",
        "Complex shaders ported from the original noisedeck.app pipeline",
    ),
    ("synth", "Generator effects"),
    ("mixer", "Blend two sources from A to B"),
    ("filter", "Apply special effects to 2D input"),
    ("render", "Rendering utilities and feedback loops"),
    ("points", "Particle and agent-based simulations"),
    ("synth3d", "3D volumetric generators"),
    ("filter3d", "3D volumetric processors"),
    ("user", "User-defined effects"),
];

/// Names reserved for functions or literals that are neither lexer keywords
/// nor [`IO_FUNCTIONS`] (`_RESERVED_FUNCTION_NAMES`): a namespace of one of
/// these names would shadow it in bare-name resolution.
pub const RESERVED_FUNCTION_NAMES: &[&str] = &["from", "osc", "midi", "audio", "null", "undefined"];

/// `_ID_PATTERN` as its message prints it.
pub const NAMESPACE_ID_PATTERN: &str = "/^[a-z][a-zA-Z0-9]*$/";

/// A registered namespace: `{id, description}` (frozen in the reference).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceDescriptor {
    pub id: String,
    pub description: String,
}

impl NamespaceDescriptor {
    /// `{id, description}`.
    pub fn to_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("id", Value::from(self.id.as_str()));
        o.insert("description", Value::from(self.description.as_str()));
        Value::Object(o)
    }
}

/// `isValidTag(tagId)`.
pub fn is_valid_tag(tag_id: &str) -> bool {
    VALID_TAGS.contains(&tag_id)
}

/// The tag definition of `tag_id`, if it is a tag.
pub fn tag_definition(tag_id: &str) -> Option<&'static TagDefinition> {
    TAG_DEFINITIONS.iter().find(|t| t.id == tag_id)
}

/// `TAG_DEFINITIONS` as the reference's object (`{id: {id, description}}`).
pub fn tag_definitions_value() -> Value {
    let mut o = Object::new();
    for t in TAG_DEFINITIONS {
        o.insert(t.id, t.to_value());
    }
    Value::Object(o)
}

/// `getTagDefinition(tagId)`: look up a registered tag definition.
pub fn get_tag_definition(tag_id: &str) -> Value {
    TAG_DEFINITIONS
        .iter()
        .find(|tag| tag.id == tag_id)
        .map_or(Value::Null, TagDefinition::to_value)
}

/// The result of `validateTags`.
#[derive(Debug, Clone, PartialEq)]
pub struct TagValidation {
    pub valid: bool,
    /// The entries that are not tags, as given.
    pub invalid_tags: Vec<Value>,
}

impl TagValidation {
    /// `{valid, invalidTags}`.
    pub fn to_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("valid", Value::Bool(self.valid));
        o.insert("invalidTags", Value::Array(self.invalid_tags.clone()));
        Value::Object(o)
    }
}

/// `validateTags(tags)`: a non-array is invalid with no invalid entries.
pub fn validate_tags(tags: &Value) -> TagValidation {
    let Value::Array(tags) = tags else {
        return TagValidation {
            valid: false,
            invalid_tags: Vec::new(),
        };
    };
    let invalid_tags: Vec<Value> = tags
        .iter()
        .filter(|t| !t.as_str().is_some_and(is_valid_tag))
        .cloned()
        .collect();
    TagValidation {
        valid: invalid_tags.is_empty(),
        invalid_tags,
    }
}

/// `isIOFunction(funcName)`.
pub fn is_io_function(func_name: &str) -> bool {
    IO_FUNCTIONS.contains(&func_name)
}

/// `_ID_PATTERN.test(id)`.
fn matches_id_pattern(id: &str) -> bool {
    let mut chars = id.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_alphanumeric())
}

/// `_lexesAsIdentifier(id)`: true when the lexer reads `id` as exactly one
/// identifier token. A name that starts with a surface reference (o0-o7, s1,
/// vol0, geo2, xyz3, ...) lexes as that reference, so the DSL cannot read it as
/// a namespace id.
fn lexes_as_identifier(id: &str) -> bool {
    match crate::lexer::lex(id) {
        Ok(tokens) => {
            tokens.len() == 2 && tokens[0].kind == TokenType::Ident && tokens[0].lexeme == id
        }
        Err(_) => false,
    }
}

fn is_builtin_namespace(id: &str) -> bool {
    BUILTIN_NAMESPACES.iter().any(|(b, _)| *b == id)
}

impl Registry {
    /// `isValidNamespace(id)`: a registered namespace (built-in or added).
    pub fn is_valid_namespace(&self, id: &str) -> bool {
        self.namespaces.contains_key(id)
    }

    /// `getNamespaceDescription(id)`.
    pub fn get_namespace_description(&self, id: &str) -> Option<NamespaceDescriptor> {
        self.namespaces
            .get(id)
            .map(|description| NamespaceDescriptor {
                id: id.to_owned(),
                description: description.clone(),
            })
    }

    /// `VALID_NAMESPACES`: the registered namespace ids, built-ins first, then
    /// the added ones in registration order.
    pub fn valid_namespaces(&self) -> Vec<&str> {
        self.namespaces.keys().map(String::as_str).collect()
    }

    /// `NAMESPACE_DESCRIPTIONS`: every registered namespace, in
    /// [`Registry::valid_namespaces`] order.
    pub fn namespace_descriptions(&self) -> Vec<NamespaceDescriptor> {
        self.namespaces
            .iter()
            .map(|(id, description)| NamespaceDescriptor {
                id: id.clone(),
                description: description.clone(),
            })
            .collect()
    }

    /// `NAMESPACE_DESCRIPTIONS` as the reference's object view
    /// (`{id: {id, description}}`).
    pub fn namespace_descriptions_value(&self) -> Value {
        let mut o = Object::new();
        for d in self.namespace_descriptions() {
            o.insert(d.id.clone(), d.to_value());
        }
        Value::Object(o)
    }

    /// `registerNamespace(id, {description})`. Once registered, the id is
    /// accepted by the DSL's `search` directive and by
    /// [`Registry::is_valid_namespace`].
    ///
    /// The id must match `/^[a-z][a-zA-Z0-9]*$/` and must not be a DSL
    /// keyword, an I/O function, a reserved function name or a built-in
    /// namespace; the description must be non-empty. Registering an id again
    /// with the same description returns the existing descriptor; with a
    /// different description it fails.
    pub fn register_namespace(
        &mut self,
        id: &str,
        description: &str,
    ) -> Result<NamespaceDescriptor, JsError> {
        let mut descriptor = Object::new();
        descriptor.insert("description", Value::from(description));
        self.register_namespace_value(&Value::from(id), &Value::Object(descriptor))
    }

    /// [`Registry::register_namespace`] over JavaScript values, with the
    /// reference's checks of their types (`id` a non-empty string,
    /// `descriptor` an object whose `description` is a non-empty string) and
    /// its error messages.
    pub fn register_namespace_value(
        &mut self,
        id: &Value,
        descriptor: &Value,
    ) -> Result<NamespaceDescriptor, JsError> {
        let id = match id {
            Value::String(s) if !s.is_empty() => s.as_str(),
            _ => {
                return Err(JsError::error(
                    "Invalid namespace id: must be a non-empty string",
                ));
            }
        };
        if !matches_id_pattern(id) {
            return Err(JsError::error(format!(
                "Invalid namespace id '{id}': must match {NAMESPACE_ID_PATTERN}"
            )));
        }
        if is_reserved_keyword(id) {
            return Err(JsError::error(format!(
                "Cannot register namespace '{id}': reserved DSL keyword"
            )));
        }
        if !lexes_as_identifier(id) {
            return Err(JsError::error(format!(
                "Cannot register namespace '{id}': the DSL reads it as a surface reference"
            )));
        }
        if is_io_function(id) {
            return Err(JsError::error(format!(
                "Cannot register namespace '{id}': reserved IO function name"
            )));
        }
        if RESERVED_FUNCTION_NAMES.contains(&id) {
            return Err(JsError::error(format!(
                "Cannot register namespace '{id}': reserved function name"
            )));
        }
        if is_builtin_namespace(id) {
            return Err(JsError::error(format!(
                "Cannot register namespace '{id}': built-in namespace"
            )));
        }
        // `descriptor === null || typeof descriptor !== 'object'`.
        if !matches!(descriptor, Value::Object(_) | Value::Array(_)) {
            return Err(JsError::error(format!(
                "Invalid descriptor for namespace '{id}': must be an object"
            )));
        }
        let description = match descriptor.get("description") {
            Value::String(s) if !s.is_empty() => s.clone(),
            _ => {
                return Err(JsError::error(format!(
                    "Invalid descriptor for namespace '{id}': 'description' must be a non-empty string"
                )));
            }
        };
        if let Some(existing) = self.namespaces.get(id) {
            if *existing != description {
                return Err(JsError::error(format!(
                    "Cannot re-register namespace '{id}' with a different description"
                )));
            }
            return Ok(NamespaceDescriptor {
                id: id.to_owned(),
                description,
            });
        }
        self.namespaces.insert(id.to_owned(), description.clone());
        Ok(NamespaceDescriptor {
            id: id.to_owned(),
            description,
        })
    }

    /// `unregisterNamespace(id)`: `true` when the namespace was registered.
    /// Built-in namespaces cannot be removed. Effects registered under the
    /// namespace stay in the registry but `search` no longer reaches them.
    pub fn unregister_namespace(&mut self, id: &str) -> Result<bool, JsError> {
        if is_builtin_namespace(id) {
            return Err(JsError::error(format!(
                "Cannot unregister namespace '{id}': built-in namespace"
            )));
        }
        Ok(self.namespaces.shift_remove(id).is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_table() {
        assert_eq!(TAG_DEFINITIONS.len(), VALID_TAGS.len());
        for (t, id) in TAG_DEFINITIONS.iter().zip(VALID_TAGS) {
            assert_eq!(t.id, *id);
        }
        assert!(is_valid_tag("3d"));
        assert!(!is_valid_tag("constructor"));
        assert_eq!(
            get_tag_definition("blur").get("description").as_str(),
            Some("Blur and softening")
        );
        assert!(get_tag_definition("nope").is_null());
        assert!(get_tag_definition("toString").is_null());
    }

    #[test]
    fn tag_table_is_unique_and_well_formed() {
        // Boundary: no duplicate ids, no empty ids or descriptions, and
        // lookup agrees with `is_valid_tag` for every entry.
        let unique: std::collections::HashSet<&str> = VALID_TAGS.iter().copied().collect();
        assert_eq!(unique.len(), VALID_TAGS.len());
        for t in TAG_DEFINITIONS {
            assert!(!t.id.is_empty());
            assert!(!t.description.is_empty());
            assert!(is_valid_tag(t.id));
            assert_eq!(tag_definition(t.id), Some(t));
            // Ids are lower-case ASCII (first char a letter), so `3d` is the
            // only one that could not be a namespace id.
            assert!(t.id.chars().next().is_some_and(|c| c.is_ascii_lowercase()) || t.id == "3d");
        }
        assert!(tag_definition("Color").is_none());
        assert!(tag_definition("color ").is_none());
        assert!(tag_definition("").is_none());
        assert!(tag_definition("blur\0").is_none());
        assert!(!is_valid_tag("blur\n"));
        assert!(!is_valid_tag(" color"));
        assert!(!is_valid_tag("3D"));
    }

    #[test]
    fn tag_definitions_object_shape() {
        let v = tag_definitions_value();
        let Value::Object(o) = &v else {
            panic!("expected object");
        };
        assert_eq!(o.len(), TAG_DEFINITIONS.len());
        for t in TAG_DEFINITIONS {
            let entry = v.get(t.id);
            assert_eq!(entry.get("id").as_str(), Some(t.id));
            assert_eq!(entry.get("description").as_str(), Some(t.description));
        }
        // Unknown keys read as undefined, never as an inherited member, while
        // get_tag_definition() returns null for an unknown id.
        assert!(v.get("hasOwnProperty").is_undefined());
        assert!(v.get("").is_undefined());
        assert!(get_tag_definition("__proto__").is_null());
        assert!(get_tag_definition("").is_null());
        assert!(!v.get("__proto__").is_truthy());
    }

    #[test]
    fn validate_tags_boundaries() {
        // Non-array inputs are invalid and report no invalid entries.
        for non_array in [
            Value::Null,
            Value::from("color"),
            Value::from(3.0),
            Value::Bool(true),
            Value::Object(Object::new()),
        ] {
            let r = validate_tags(&non_array);
            assert!(!r.valid);
            assert!(r.invalid_tags.is_empty());
        }
        // An empty array is vacuously valid.
        let empty = validate_tags(&Value::Array(Vec::new()));
        assert!(empty.valid);
        assert!(empty.invalid_tags.is_empty());
        // Exact-match only: case, padding and control chars are invalid and
        // are reported verbatim, in input order, including duplicates.
        let input = Value::Array(vec![
            Value::from("color"),
            Value::from("COLOR"),
            Value::from(""),
            Value::from(3.0),
            Value::Null,
            Value::Array(Vec::new()),
            Value::from("blur\0"),
            Value::from("COLOR"),
        ]);
        let r = validate_tags(&input);
        assert!(!r.valid);
        assert_eq!(r.invalid_tags.len(), 7);
        // Reported verbatim, in input order, duplicates kept.
        assert_eq!(r.invalid_tags[0].as_str(), Some("COLOR"));
        assert_eq!(r.invalid_tags[1].as_str(), Some(""));
        assert_eq!(r.invalid_tags[2], Value::from(3.0));
        assert!(r.invalid_tags[3].is_null());
        assert_eq!(r.invalid_tags[4], Value::Array(Vec::new()));
        assert_eq!(r.invalid_tags[5].as_str(), Some("blur\0"));
        assert_eq!(r.invalid_tags[0], r.invalid_tags[6]);
        let obj = r.to_value();
        assert_eq!(obj.get("valid"), &Value::Bool(false));
        assert_eq!(obj.get("invalidTags").as_array().unwrap().len(), 7);
    }

    #[test]
    fn is_io_function_is_exact() {
        for f in IO_FUNCTIONS {
            assert!(is_io_function(f));
        }
        for miss in [
            "",
            "read ",
            "Read",
            "READ",
            "read3D",
            "render3d ",
            "write4d",
        ] {
            assert!(
                !is_io_function(miss),
                "{miss:?} must not be an I/O function"
            );
        }
    }

    #[test]
    fn namespace_id_pattern_boundaries() {
        let mut reg = Registry::new();
        // Rejected by `_ID_PATTERN`: must start with a lower-case ASCII
        // letter, then ASCII alphanumerics only.
        for bad in [
            "3d", "My", "", "my-foo", "myFoo ", "my foo", "my_foo", "\u{e9}x", "a\u{660}", "a.b",
            "a/b",
        ] {
            let err = reg.register_namespace(bad, "d").unwrap_err().to_string();
            assert!(
                err.contains("non-empty string")
                    || err.contains("must match /^[a-z][a-zA-Z0-9]*$/"),
                "{bad:?}: {err}"
            );
            assert!(!reg.is_valid_namespace(bad));
        }
        // Accepted shapes, including a single character and trailing digits.
        for ok in ["a", "z9", "aB9", "a0", "abcDEF0123"] {
            let d = reg.register_namespace(ok, "d").unwrap();
            assert_eq!(d.id, ok);
            assert!(reg.is_valid_namespace(ok));
        }
        // A surface-reference prefix is legal as part of a longer name
        // (`o1x`) but a real reference (`o8`, `s1`, `vol0`, ...) is refused.
        assert!(reg.register_namespace("o1x", "d").is_ok());
        for refname in ["o8", "s1", "vol0", "geo0", "xyz0", "rgba0", "vel0"] {
            let err = reg
                .register_namespace(refname, "d")
                .unwrap_err()
                .to_string();
            assert!(err.contains("surface reference"), "{refname}: {err}");
        }
        // The refusal is about *how the lexer reads the name*, not a fixed
        // list: a reference prefix followed by an identifier character is a
        // plain name and is accepted (see `scan_reference`). This guards the
        // rule itself, so a lexer change cannot silently widen the ban.
        for name in ["a1x", "o1x", "vol1x", "geo1x", "xyz1x", "rgba1x", "vel1x"] {
            assert!(
                reg.register_namespace(name, "d").is_ok(),
                "{name:?} must register as an ordinary name"
            );
            assert!(reg.is_valid_namespace(name));
        }
    }

    #[test]
    fn namespace_registration_rejections_are_ordered() {
        let mut reg = Registry::new();
        // The id checks run in a fixed order: id type/pattern, keyword,
        // surface reference, I/O function, reserved name, built-in, then the
        // descriptor checks last.
        for (id, needle) in [
            ("let", "reserved DSL keyword"),
            ("search", "reserved DSL keyword"),
            ("read", "reserved IO function name"),
            ("render3d", "reserved IO function name"),
            ("null", "reserved function name"),
            ("undefined", "reserved function name"),
            ("io", "built-in namespace"),
            ("classicNoisedeck", "built-in namespace"),
        ] {
            let err = reg.register_namespace(id, "d").unwrap_err().to_string();
            assert!(err.contains(needle), "{id}: {err}");
        }
        // Built-ins are rejected but remain valid/registered.
        for id in ["io", "classicNoisedeck"] {
            assert!(reg.is_valid_namespace(id));
        }
        // Descriptor validation: object without a usable description, and
        // non-object descriptors, keep the namespace unregistered.
        let err = reg
            .register_namespace("okName", "")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("'description' must be a non-empty string"),
            "{err}"
        );
        assert!(!reg.is_valid_namespace("okName"));
        for bad_desc in [
            Value::Null,
            Value::from("str"),
            Value::from(1.0),
            Value::Bool(false),
        ] {
            let err = reg
                .register_namespace_value(&Value::from("okName"), &bad_desc)
                .unwrap_err()
                .to_string();
            assert!(err.contains("must be an object"), "{bad_desc:?}: {err}");
        }
        // Arrays are objects in the reference; without a description they
        // still fail the descriptor check (never a panic).
        let err = reg
            .register_namespace_value(&Value::from("okName"), &Value::Array(Vec::new()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("'description' must be a non-empty string"),
            "{err}"
        );
        // A non-string id fails before the pattern check.
        let err = reg
            .register_namespace_value(&Value::Null, &Value::Object(Object::new()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Invalid namespace id: must be a non-empty string"),
            "{err}"
        );
        assert!(!reg.is_valid_namespace("okName"));
    }

    #[test]
    fn namespace_order_and_removal_boundaries() {
        let mut reg = Registry::new();
        let builtin_ids: Vec<&str> = BUILTIN_NAMESPACES.iter().map(|(id, _)| *id).collect();
        assert_eq!(reg.valid_namespaces(), builtin_ids);
        for (id, description) in BUILTIN_NAMESPACES {
            let d = reg.get_namespace_description(id).expect("built-in present");
            assert_eq!(d.id, *id);
            assert_eq!(d.description, *description);
            // Built-ins cannot be removed, even when never re-registered.
            assert!(reg.unregister_namespace(id).is_err());
            assert!(reg.is_valid_namespace(id));
        }
        assert!(reg.get_namespace_description("nope").is_none());
        assert!(reg.get_namespace_description("").is_none());
        assert!(
            reg.namespace_descriptions_value()
                .get("nope")
                .is_undefined()
        );

        reg.register_namespace("aaa", "A").unwrap();
        reg.register_namespace("bbb", "B").unwrap();
        assert_eq!(
            reg.valid_namespaces(),
            [builtin_ids.clone(), vec!["aaa", "bbb"]].concat()
        );
        // Re-registering with the identical description is a no-op that keeps
        // position; unregistering then re-adding moves it to the end.
        reg.register_namespace("aaa", "A").unwrap();
        assert_eq!(reg.valid_namespaces().last(), Some(&"bbb"));
        assert_eq!(reg.unregister_namespace("aaa"), Ok(true));
        assert!(!reg.is_valid_namespace("aaa"));
        assert!(reg.get_namespace_description("aaa").is_none());
        assert_eq!(
            reg.namespace_descriptions_value().get("aaa"),
            &Value::Undefined,
            "removed namespaces disappear from the object view"
        );
        reg.register_namespace("aaa", "A2").unwrap();
        assert_eq!(reg.valid_namespaces().last(), Some(&"aaa"));
        assert_eq!(
            reg.get_namespace_description("aaa").map(|d| d.description),
            Some("A2".to_owned())
        );
        // Unregistering an unknown id reports false rather than failing.
        assert_eq!(reg.unregister_namespace("absent"), Ok(false));
        assert_eq!(reg.unregister_namespace(""), Ok(false));
    }

    #[test]
    fn namespace_lifecycle() {
        let mut reg = Registry::new();
        assert_eq!(reg.valid_namespaces().len(), 10);
        let d = reg.register_namespace("myFoo", "Foo collection").unwrap();
        assert_eq!(d.description, "Foo collection");
        assert!(reg.is_valid_namespace("myFoo"));
        assert_eq!(reg.valid_namespaces().last(), Some(&"myFoo"));
        assert_eq!(
            reg.register_namespace("myFoo", "Foo collection").unwrap(),
            d
        );
        assert!(
            reg.register_namespace("myFoo", "other")
                .unwrap_err()
                .to_string()
                .contains("different description")
        );
        assert_eq!(reg.unregister_namespace("myFoo"), Ok(true));
        assert_eq!(reg.unregister_namespace("myFoo"), Ok(false));
        assert!(reg.unregister_namespace("synth").is_err());
        for (id, needle) in [
            ("", "non-empty string"),
            ("Foo", "must match /^[a-z][a-zA-Z0-9]*$/"),
            ("search", "reserved DSL keyword"),
            ("read3d", "reserved IO function name"),
            ("osc", "reserved function name"),
            ("user", "built-in namespace"),
        ] {
            let err = reg.register_namespace(id, "x").unwrap_err().to_string();
            assert!(err.contains(needle), "{id}: {err}");
        }
        let err = reg
            .register_namespace_value(&Value::from("okName"), &Value::Null)
            .unwrap_err();
        assert!(err.to_string().contains("must be an object"));
    }
}
