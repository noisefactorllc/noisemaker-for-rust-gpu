//! Port of `lang/constants.js`: the block categories of the visual program
//! editor, which of them begin a chain, and the DSL block type of each.

use crate::value::{Object, Value};

/// `STARTER_BLOCK_CATEGORIES`: the categories whose blocks begin a chain.
pub const STARTER_BLOCK_CATEGORIES: &[&str] = &["Synths", "Generators", "Surfaces"];

/// `DEFAULT_BLOCK_CATEGORY_TYPE`.
pub const DEFAULT_BLOCK_CATEGORY_TYPE: &str = "post";

/// `BLOCK_CATEGORY_TYPES`: category → block type, in the reference's order.
pub const BLOCK_CATEGORY_TYPES: &[(&str, &str)] = &[
    ("Synths", "synth"),
    ("Generators", "synth"),
    ("Surfaces", "synth"),
    ("Mixers", "mixer"),
    ("Post", "post"),
    ("Geometry", "post"),
    ("Color & FX", "post"),
    ("Modulation", "post"),
    ("Control", "post"),
    ("Utilities", "post"),
    ("Variables", "post"),
];

/// `BLOCK_CATEGORY_TYPES` as the reference's object.
pub fn block_category_types_value() -> Value {
    let mut o = Object::new();
    for (category, ty) in BLOCK_CATEGORY_TYPES {
        o.insert(*category, Value::from(*ty));
    }
    Value::Object(o)
}

/// `isStarterBlockCategory(category)`: a non-empty string naming a starter
/// category.
pub fn is_starter_block_category(category: &Value) -> bool {
    category
        .as_str()
        .is_some_and(|c| STARTER_BLOCK_CATEGORIES.contains(&c))
}

/// The block type of a known category.
pub fn block_category_type(category: &str) -> Option<&'static str> {
    BLOCK_CATEGORY_TYPES
        .iter()
        .find(|(c, _)| *c == category)
        .map(|(_, t)| *t)
}

/// `getBlockCategoryType(category)`: the category's block type, or
/// [`DEFAULT_BLOCK_CATEGORY_TYPE`] for anything else (non-strings, the empty
/// string, unknown categories).
pub fn get_block_category_type(category: &Value) -> Value {
    Value::from(
        category
            .as_str()
            .and_then(block_category_type)
            .unwrap_or(DEFAULT_BLOCK_CATEGORY_TYPE),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories() {
        assert!(is_starter_block_category(&Value::from("Synths")));
        assert!(!is_starter_block_category(&Value::from("Mixers")));
        assert!(!is_starter_block_category(&Value::Number(1.0)));
        assert_eq!(
            get_block_category_type(&Value::from("Mixers")).as_str(),
            Some("mixer")
        );
        assert_eq!(
            get_block_category_type(&Value::from("nope")).as_str(),
            Some("post")
        );
        assert_eq!(get_block_category_type(&Value::Null).as_str(), Some("post"));
        assert_eq!(block_category_type("Color & FX"), Some("post"));
    }

    /// Categories that begin a chain are matched exactly, and every other named
    /// category is not one of them.
    #[test]
    fn starter_categories_are_exact_and_complete() {
        assert_eq!(STARTER_BLOCK_CATEGORIES.len(), 3);
        assert_eq!(
            STARTER_BLOCK_CATEGORIES,
            &["Synths", "Generators", "Surfaces"]
        );
        for c in ["Synths", "Generators", "Surfaces"] {
            assert!(is_starter_block_category(&Value::from(c)), "{c}");
        }
        for c in [
            "Mixers",
            "Post",
            "Geometry",
            "Color & FX",
            "Modulation",
            "Control",
            "Utilities",
            "Variables",
            "Unknown",
        ] {
            assert!(!is_starter_block_category(&Value::from(c)), "{c}");
        }
    }

    /// Near misses must not be accepted: matching is case sensitive and no
    /// surrounding whitespace is tolerated.
    #[test]
    fn starter_matching_rejects_near_misses() {
        for c in [
            "synths",
            "SYNTHS",
            "Surfaces ",
            " Surfaces",
            "Synths\n",
            "\tGenerators",
            "synth",
            "",
        ] {
            assert!(!is_starter_block_category(&Value::from(c)), "{c:?}");
        }
    }

    /// Only strings can name a category; every other value kind is a non-starter
    /// and falls back to the default type.
    #[test]
    fn non_string_categories_are_not_starters() {
        for v in [
            Value::Undefined,
            Value::Null,
            Value::Bool(true),
            Value::from(0.0),
            Value::from(f64::NAN),
            Value::from(vec![Value::from("Synths")]),
            Value::object(),
            Value::Function("c".to_owned()),
        ] {
            assert!(!is_starter_block_category(&v), "{v:?}");
        }
    }

    /// The table is well formed: unique non-empty keys, known types only, and
    /// every chain-starting category is a `synth`.
    #[test]
    fn category_table_is_well_formed() {
        assert!(!BLOCK_CATEGORY_TYPES.is_empty());
        let mut seen: Vec<&str> = Vec::new();
        for (category, ty) in BLOCK_CATEGORY_TYPES {
            assert!(!category.is_empty(), "empty category name");
            assert!(
                matches!(*ty, "synth" | "mixer" | "post"),
                "{category} has unknown type {ty}"
            );
            assert!(!seen.contains(category), "duplicate category {category}");
            seen.push(category);
            assert_eq!(block_category_type(category), Some(*ty), "{category}");
        }
        for starter in STARTER_BLOCK_CATEGORIES {
            assert_eq!(block_category_type(starter), Some("synth"), "{starter}");
        }
    }

    /// The object form exposes exactly the table's categories, in order, with
    /// matching values.
    #[test]
    fn category_types_value_agrees_with_lookup() {
        let v = block_category_types_value();
        let o = v.as_object().expect("category types is an object");
        assert_eq!(o.len(), BLOCK_CATEGORY_TYPES.len());
        let keys: Vec<&str> = o.keys().map(String::as_str).collect();
        let expected: Vec<&str> = BLOCK_CATEGORY_TYPES.iter().map(|(c, _)| *c).collect();
        assert!(!expected.is_empty());
        assert_eq!(keys, expected);
        for (category, ty) in BLOCK_CATEGORY_TYPES {
            assert_eq!(o.get(category), Some(&Value::from(*ty)), "{category}");
            assert_eq!(
                get_block_category_type(&Value::from(*category)).as_str(),
                Some(*ty),
                "{category}"
            );
        }
        for missing in ["", "Unknown", "synths", "Color&FX", "Synths "] {
            assert_eq!(o.get(missing), None, "{missing:?}");
            assert_eq!(block_category_type(missing), None, "{missing:?}");
        }
    }

    /// Anything unrecognised, empty, or non-string yields the default type.
    #[test]
    fn unrecognised_categories_fall_back_to_default() {
        assert_eq!(DEFAULT_BLOCK_CATEGORY_TYPE, "post");
        assert_eq!(
            block_category_type("Post"),
            Some(DEFAULT_BLOCK_CATEGORY_TYPE)
        );
        for v in [
            Value::from(""),
            Value::from("unknown"),
            Value::from(" Synths"),
            Value::Undefined,
            Value::Null,
            Value::Bool(false),
            Value::from(-0.0),
            Value::from(f64::INFINITY),
            Value::from(vec![Value::from("Mixers")]),
            Value::object(),
        ] {
            assert_eq!(
                get_block_category_type(&v).as_str(),
                Some(DEFAULT_BLOCK_CATEGORY_TYPE),
                "{v:?}"
            );
        }
    }
}
