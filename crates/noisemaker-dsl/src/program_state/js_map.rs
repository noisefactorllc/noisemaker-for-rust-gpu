//! A JavaScript `Map` over [`Value`] keys.
//!
//! ProgramState keeps its routing overrides and media/text metadata in `Map`s
//! keyed by whatever the caller passed: numbers from the setters, strings after
//! `deserialize` (`new Map(Object.entries(...))`). The two never match each other
//! (`map.get(0)` misses a `"0"` key), and that difference is observable, so the
//! port keeps the keys as JavaScript values.

use crate::JsError;
use crate::unparser::jsv::{same_value_zero, to_property_key};
use crate::value::{Object, Value};

/// An insertion-ordered map with JavaScript `Map` semantics: keys compare with
/// SameValueZero (`NaN` matches `NaN`, `-0` is stored as `+0`), setting an
/// existing key keeps its position, deleting a key keeps the order of the rest.
///
/// Object keys never match one another: a [`Value`] owns its members, so two
/// objects are never the same reference.
#[derive(Clone, Debug, PartialEq)]
pub struct JsMap<V> {
    entries: Vec<(Value, V)>,
}

impl<V> Default for JsMap<V> {
    fn default() -> Self {
        JsMap {
            entries: Vec::new(),
        }
    }
}

impl<V> JsMap<V> {
    /// `new Map()`.
    pub fn new() -> Self {
        Self::default()
    }

    fn position(&self, key: &Value) -> Option<usize> {
        self.entries
            .iter()
            .position(|(k, _)| same_value_zero(k, key))
    }

    /// `map.size`.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// `map.get(key)`.
    pub fn get(&self, key: &Value) -> Option<&V> {
        self.position(key).map(|i| &self.entries[i].1)
    }

    pub fn get_mut(&mut self, key: &Value) -> Option<&mut V> {
        self.position(key).map(|i| &mut self.entries[i].1)
    }

    /// `map.has(key)`.
    pub fn has(&self, key: &Value) -> bool {
        self.position(key).is_some()
    }

    /// `map.set(key, value)`.
    pub fn set(&mut self, key: Value, value: V) {
        match self.position(&key) {
            Some(i) => self.entries[i].1 = value,
            None => {
                // Map.prototype.set: "If key is -0𝔽, set key to +0𝔽."
                let mut key = key;
                if let Value::Number(n) = &mut key {
                    *n += 0.0;
                }
                self.entries.push((key, value));
            }
        }
    }

    /// `map.delete(key)`.
    pub fn delete(&mut self, key: &Value) -> bool {
        match self.position(key) {
            Some(i) => {
                self.entries.remove(i);
                true
            }
            None => false,
        }
    }

    /// `map.clear()`.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Entries in insertion order (`map.entries()`).
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&Value, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// Keys in insertion order (`map.keys()`).
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &Value> {
        self.entries.iter().map(|(k, _)| k)
    }
}

impl JsMap<Value> {
    /// `new Map(Object.entries(obj))`: string keys in the object's property order.
    pub fn from_object(obj: &Object) -> Self {
        let mut map = JsMap::new();
        for (k, v) in obj.iter() {
            map.set(Value::String(k.clone()), v.clone());
        }
        map
    }

    /// `new Map(Object.entries(value))` for any operand `Object.entries` accepts
    /// (strings enumerate their code units, arrays their indices, other
    /// primitives nothing).
    pub fn from_entries_of(value: &Value) -> Self {
        let mut map = JsMap::new();
        for (k, v) in crate::unparser::jsv::entries(value) {
            map.set(Value::String(k), v);
        }
        map
    }

    /// `Object.fromEntries(map)`: every key through `ToPropertyKey`, so `0` and
    /// `"0"` land on the same member (the later value wins, the first position
    /// stays), and integer-like keys order first as in any JavaScript object.
    /// Entries are *defined*, so a `"__proto__"` key becomes an own member
    /// rather than replacing the prototype.
    pub fn to_object(&self) -> Result<Object, JsError> {
        let mut obj = Object::new();
        for (k, v) in &self.entries {
            obj.insert(to_property_key(k)?, v.clone());
        }
        Ok(obj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_value_zero_keys() {
        let mut m = JsMap::new();
        m.set(Value::Number(-0.0), Value::from("a"));
        m.set(Value::Number(f64::NAN), Value::from("nan"));
        m.set(Value::from("0"), Value::from("s"));
        assert_eq!(m.get(&Value::Number(0.0)), Some(&Value::from("a")));
        assert_eq!(m.get(&Value::Number(f64::NAN)), Some(&Value::from("nan")));
        assert_eq!(m.get(&Value::from("0")), Some(&Value::from("s")));
        assert_eq!(m.len(), 3);
        // Setting an existing key keeps its position.
        m.set(Value::Number(0.0), Value::from("b"));
        assert_eq!(m.keys().next(), Some(&Value::Number(0.0)));
        assert!(
            m.keys()
                .next()
                .unwrap()
                .as_f64()
                .unwrap()
                .is_sign_positive()
        );
        // Object.fromEntries: 0 and "0" collide on the property key "0".
        let obj = m.to_object().unwrap();
        assert_eq!(
            Value::Object(obj).to_json().unwrap(),
            r#"{"0":"s","NaN":"nan"}"#
        );
        assert!(m.delete(&Value::Number(0.0)));
        assert!(!m.has(&Value::Number(0.0)));
    }

    fn num(n: f64) -> Value {
        Value::Number(n)
    }

    fn keys(m: &JsMap<Value>) -> Vec<Value> {
        m.keys().cloned().collect()
    }

    fn json(m: &JsMap<Value>) -> String {
        Value::Object(m.to_object().unwrap()).to_json().unwrap()
    }

    /// The entry keys through `ToPropertyKey`, in map order.
    fn property_keys(m: &JsMap<Value>) -> Vec<String> {
        m.keys().map(|k| to_property_key(k).unwrap()).collect()
    }

    #[test]
    fn missing_keys_do_not_create_entries() {
        let mut m = JsMap::new();
        assert!(m.is_empty());
        assert_eq!(m.len(), 0);
        assert_eq!(m.get(&Value::from("a")), None);
        assert_eq!(m.get_mut(&Value::from("a")), None);
        assert!(!m.has(&Value::from("a")));
        assert!(!m.delete(&Value::from("a")));
        // A miss leaves the map untouched, so `0` and `"0"` stay distinct.
        m.set(num(0.0), Value::from("n"));
        assert_eq!(m.get(&Value::from("0")), None);
        assert!(!m.has(&Value::from("0")));
        assert!(!m.delete(&Value::from("0")));
        assert_eq!(m.len(), 1);
        // Deleting the only entry empties the map; the next set starts over.
        assert!(m.delete(&num(0.0)));
        assert!(m.is_empty());
        assert_eq!(m.iter().next(), None);
        m.set(num(0.0), Value::from("again"));
        assert_eq!(keys(&m), vec![num(0.0)]);
        m.clear();
        assert_eq!(m.len(), 0);
        assert_eq!(m.iter().count(), 0);
    }

    #[test]
    fn insertion_order_is_preserved_and_reinsertion_appends() {
        let mut m = JsMap::new();
        m.set(Value::from("b"), Value::from(1));
        m.set(num(2.0), Value::from(2));
        m.set(Value::from("a"), Value::from(3));
        assert_eq!(keys(&m), vec!["b".into(), num(2.0), "a".into()]);
        // Overwriting keeps the slot; deleting and re-adding moves to the end.
        m.set(Value::from("b"), Value::from(9));
        assert_eq!(keys(&m), vec!["b".into(), num(2.0), "a".into()]);
        assert!(m.delete(&Value::from("b")));
        m.set(Value::from("b"), Value::from(10));
        assert_eq!(keys(&m), vec![num(2.0), "a".into(), "b".into()]);
        assert_eq!(m.get(&Value::from("b")), Some(&Value::from(10)));
        // Integer-like keys order first once converted to an object.
        assert_eq!(json(&m), r#"{"2":2,"a":3,"b":10}"#);
        // `iter` pairs keys and values in the same order.
        let pairs: Vec<(Value, Value)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert_eq!(pairs[0], (num(2.0), Value::from(2)));
        assert_eq!(m.len(), 3);
    }

    #[test]
    fn clear_resets_size_but_keeps_the_map_usable() {
        let mut m = JsMap::new();
        m.set(Value::from("x"), Value::from(1));
        m.set(num(1.0), Value::from(2));
        m.clear();
        assert!(m.is_empty());
        assert_eq!(m.len(), 0);
        assert_eq!(m.get(&Value::from("x")), None);
        assert!(!m.delete(&num(1.0)));
        m.set(Value::from("y"), Value::from(3));
        assert_eq!(m.len(), 1);
        assert_eq!(json(&m), r#"{"y":3}"#);
    }

    #[test]
    fn distinct_js_keys_never_collide_on_lookup() {
        // `undefined`/`null`/booleans are distinct keys; none of them is `"0"`.
        let mut m = JsMap::new();
        m.set(Value::Undefined, Value::from("u"));
        m.set(Value::Null, Value::from("n"));
        m.set(Value::Bool(false), Value::from("f"));
        m.set(Value::from(""), Value::from("e"));
        assert_eq!(m.len(), 4);
        assert_eq!(m.get(&Value::Undefined), Some(&Value::from("u")));
        assert_eq!(m.get(&Value::Null), Some(&Value::from("n")));
        assert_eq!(m.get(&Value::Bool(false)), Some(&Value::from("f")));
        assert_eq!(m.get(&Value::from("")), Some(&Value::from("e")));
        assert_eq!(m.get(&Value::Bool(true)), None);
        assert_eq!(m.get(&Value::from("undefined")), None);
        tool_keys_and_json(&m);
        // `get_mut` rewrites in place without changing the key order.
        *m.get_mut(&Value::Null).unwrap() = Value::from("n2");
        assert_eq!(m.get(&Value::Null), Some(&Value::from("n2")));
        assert_eq!(keys(&m)[1], Value::Null);
    }

    #[test]
    fn negative_zero_is_stored_as_positive_zero() {
        let mut m = JsMap::new();
        m.set(num(-0.0), Value::from("z"));
        let stored = m.keys().next().unwrap().as_f64().unwrap();
        assert!(stored.is_sign_positive(), "-0 key stored as {:?}", stored);
        // The overwrite path sees `-0 === +0` and keeps the stored `+0` key.
        m.set(num(0.0), Value::from("z2"));
        let stored = m.keys().next().unwrap().as_f64().unwrap();
        assert!(stored.is_sign_positive());
        assert_eq!(m.len(), 1);
        assert_eq!(json(&m), r#"{"0":"z2"}"#);
    }

    #[test]
    fn to_object_matches_object_from_entries() {
        // Duplicate property keys: later value wins, first position stays.
        let mut m = JsMap::new();
        m.set(Value::from("b"), Value::from(1));
        m.set(num(0.0), Value::from("n"));
        assert_eq!(json(&m), r#"{"0":"n","b":1}"#);
        // `__proto__` is defined, not assigned: it stays an own enumerable member.
        let mut proto = JsMap::new();
        proto.set(Value::from("__proto__"), Value::from(5));
        proto.set(Value::from("a"), Value::from(1));
        assert_eq!(json(&proto), r#"{"__proto__":5,"a":1}"#);
        let obj = proto.to_object().unwrap();
        assert_eq!(obj.get("__proto__"), Some(&Value::from(5)));
        // A key goes through `ToPropertyKey`: a plain object stringifies, while an
        // own non-callable `toString` with no `valueOf` throws.
        let mut plain = JsMap::new();
        plain.set(Value::object(), Value::from(1));
        assert_eq!(json(&plain), r#"{"[object Object]":1}"#);
        let mut unprimitive = Object::new();
        unprimitive.insert("toString", Value::from(1));
        let mut bad = JsMap::new();
        bad.set(Value::Object(unprimitive), Value::from(1));
        assert_eq!(
            bad.to_object().unwrap_err(),
            JsError::type_error("Cannot convert object to primitive value")
        );
        // An array key stringifies by `join`.
        let mut arr = JsMap::new();
        arr.set(Value::Array(vec![num(1.0), num(2.0)]), Value::from(1));
        assert_eq!(json(&arr), r#"{"1,2":1}"#);
    }

    #[test]
    fn from_entries_of_string_and_object_sources() {
        // Strings enumerate UTF-16 code units, so an astral char splits in two.
        let m = JsMap::from_entries_of(&Value::from("ab\u{1F600}"));
        assert_eq!(m.len(), 4);
        assert_eq!(m.get(&Value::from("0")), Some(&Value::from("a")));
        assert_eq!(m.get(&Value::from("2")).unwrap().as_str(), Some("\u{FFFD}"));
        assert_eq!(m.get(&Value::from("3")).unwrap().as_str(), Some("\u{FFFD}"));
        assert_eq!(json(&m), r#"{"0":"a","1":"b","2":"�","3":"�"}"#);
        // Arrays enumerate their indices; other primitives enumerate nothing.
        let arr = JsMap::from_entries_of(&Value::Array(vec![Value::from(7), Value::Null]));
        assert_eq!(arr.len(), 2);
        assert_eq!(arr.get(&Value::from("1")), Some(&Value::Null));
        assert!(JsMap::from_entries_of(&num(1.415)).is_empty());
        assert!(JsMap::from_entries_of(&Value::Undefined).is_empty());
        // Object sources keep property order and only own enumerable members.
        let mut obj = Object::new();
        obj.insert("z", Value::from(1));
        obj.insert("__proto__", Value::from(2));
        obj.define_hidden("hidden", Value::from(3));
        let from_obj = JsMap::from_object(&obj);
        assert_eq!(property_keys(&from_obj), vec!["z", "__proto__"]);
        assert_eq!(from_obj.get(&Value::from("hidden")), None);
        assert_eq!(json(&from_obj), r#"{"z":1,"__proto__":2}"#);
    }

    #[test]
    fn object_keys_never_match_even_when_equal() {
        let mut m = JsMap::new();
        m.set(Value::object(), Value::from(1));
        m.set(Value::object(), Value::from(2));
        m.set(Value::Array(Vec::new()), Value::from(3));
        assert_eq!(m.len(), 3);
        assert_eq!(m.get(&Value::object()), None);
        assert!(!m.delete(&Value::Array(Vec::new())));
        assert_eq!(m.len(), 3);
    }
}

#[cfg(test)]
fn tool_keys_and_json(m: &JsMap<Value>) {
    // `undefined`/`null`/`false`/`""` all stringify distinctly.
    assert_eq!(
        Value::Object(m.to_object().unwrap()).to_json().unwrap(),
        r#"{"undefined":"u","null":"n","false":"f","":"e"}"#
    );
}
