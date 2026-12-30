//! Port of `lang/enumPaths.js`: enum member paths (`palette.sherbet`,
//! `filter.channel.channel.r`) and the enum prefixes of parameters.

use crate::js::trim;
use crate::value::Value;

use super::heap::V;

/// `normalizeMemberPath(value)` for a registry value (a parameter's `enum`,
/// `enumPath` or `default`): the non-empty string segments, or `None`.
pub fn normalize_member_path(value: &Value) -> Option<Vec<String>> {
    if !value.is_truthy() {
        return None;
    }
    let parts: Vec<String> = match value {
        Value::Array(items) => items
            .iter()
            .filter_map(|seg| seg.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
            .collect(),
        Value::String(s) => s
            .split('.')
            .map(trim)
            .filter(|seg| !seg.is_empty())
            .map(str::to_owned)
            .collect(),
        Value::Number(n) => vec![crate::js::number_to_string(*n)],
        _ => return None,
    };
    (!parts.is_empty()).then_some(parts)
}

/// `normalizeMemberPath(value)` for a value of the validator's object graph (an
/// AST node's `path`).
pub(crate) fn normalize_member_path_v(value: &V) -> Option<Vec<String>> {
    if !value.truthy() {
        return None;
    }
    let parts: Vec<String> = match value {
        V::Arr(items) => items
            .borrow()
            .iter()
            .filter_map(|seg| seg.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
            .collect(),
        V::Str(s) => s
            .split('.')
            .map(trim)
            .filter(|seg| !seg.is_empty())
            .map(str::to_owned)
            .collect(),
        V::Num(n) => vec![crate::js::number_to_string(*n)],
        _ => return None,
    };
    (!parts.is_empty()).then_some(parts)
}

/// `pathStartsWith(path, prefix)`; an absent or empty prefix matches every path.
pub fn path_starts_with(path: &[String], prefix: Option<&[String]>) -> bool {
    let Some(prefix) = prefix.filter(|p| !p.is_empty()) else {
        return true;
    };
    path.len() >= prefix.len() && path.iter().zip(prefix).all(|(a, b)| a == b)
}

/// `applyEnumPrefix(path, prefix)`: `path` qualified by the part of `prefix` it
/// does not already start with.
pub fn apply_enum_prefix(path: &[String], prefix: Option<&[String]>) -> Vec<String> {
    if path.is_empty() {
        return path.to_vec();
    }
    let Some(prefix) = prefix.filter(|p| !p.is_empty()) else {
        return path.to_vec();
    };
    if path_starts_with(path, Some(prefix)) {
        return path.to_vec();
    }
    for i in 1..prefix.len() {
        let suffix = &prefix[i..];
        if path_starts_with(path, Some(suffix)) {
            return prefix[..i].iter().chain(path).cloned().collect();
        }
    }
    prefix.iter().chain(path).cloned().collect()
}

/// `stripEnumPrefix(path, prefix)`: `path` without the part of `prefix` it starts
/// with (the unparser's inverse of [`apply_enum_prefix`]).
pub fn strip_enum_prefix(path: &Value, prefix: &Value) -> Option<Vec<String>> {
    let normalized_path = normalize_member_path(path)?;
    let Some(normalized_prefix) = normalize_member_path(prefix) else {
        return Some(normalized_path);
    };
    if path_starts_with(&normalized_path, Some(&normalized_prefix)) {
        return Some(normalized_path[normalized_prefix.len()..].to_vec());
    }
    for i in (1..normalized_prefix.len()).rev() {
        let suffix = &normalized_prefix[i..];
        if path_starts_with(&normalized_path, Some(suffix)) {
            return Some(normalized_path[suffix.len()..].to_vec());
        }
    }
    Some(normalized_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn prefixes() {
        let prefix = p(&["filter", "channel", "channel"]);
        assert_eq!(
            apply_enum_prefix(&p(&["r"]), Some(&prefix)),
            p(&["filter", "channel", "channel", "r"])
        );
        assert_eq!(
            apply_enum_prefix(&p(&["channel", "r"]), Some(&prefix)),
            p(&["filter", "channel", "channel", "r"])
        );
        assert_eq!(
            apply_enum_prefix(&p(&["channel", "channel", "r"]), Some(&prefix)),
            p(&["filter", "channel", "channel", "r"])
        );
        assert_eq!(apply_enum_prefix(&p(&["x"]), None), p(&["x"]));
        assert_eq!(
            normalize_member_path(&Value::from(" a . b ..c ")),
            Some(p(&["a", "b", "c"]))
        );
        assert_eq!(normalize_member_path(&Value::from("")), None);
        assert_eq!(
            strip_enum_prefix(
                &Value::from("filter.channel.channel.r"),
                &Value::from("filter.channel.channel")
            ),
            Some(p(&["r"]))
        );
    }

    #[test]
    fn apply_enum_prefix_leaves_empty_path_empty() {
        let prefix = p(&["filter", "channel", "channel"]);
        assert_eq!(apply_enum_prefix(&[], Some(&prefix)), Vec::<String>::new());
        assert_eq!(apply_enum_prefix(&[], None), Vec::<String>::new());
    }

    #[test]
    fn apply_enum_prefix_boundaries() {
        let prefix = p(&["filter", "channel", "channel"]);
        // Path already fully qualified stays untouched (idempotent).
        let full = p(&["filter", "channel", "channel", "r"]);
        assert_eq!(apply_enum_prefix(&full, Some(&prefix)), full);
        // A prefix longer than the path still qualifies it.
        assert_eq!(
            apply_enum_prefix(&p(&["r"]), Some(&p(&["a", "b", "c", "d"]))),
            p(&["a", "b", "c", "d", "r"])
        );
        // Single-segment prefix never partially matches: it is prepended whole.
        assert_eq!(
            apply_enum_prefix(&p(&["r"]), Some(&p(&["channel"]))),
            p(&["channel", "r"])
        );
        // Empty prefix behaves like an absent one.
        assert_eq!(apply_enum_prefix(&p(&["r"]), Some(&[])), p(&["r"]));
        // Case sensitivity: `Channel` is not a prefix of `channel`.
        assert_eq!(
            apply_enum_prefix(&p(&["r"]), Some(&p(&["Channel"]))),
            p(&["Channel", "r"])
        );
    }

    #[test]
    fn path_starts_with_boundaries() {
        let path = p(&["channel", "r"]);
        assert!(path_starts_with(&path, Some(&p(&["channel"]))));
        assert!(path_starts_with(&path, Some(&path)));
        assert!(path_starts_with(&path, None));
        assert!(path_starts_with(&path, Some(&[])));
        assert!(!path_starts_with(&p(&["r"]), Some(&path)), "longer prefix");
        assert!(!path_starts_with(&path, Some(&p(&["Channel"]))), "case");
        assert!(!path_starts_with(&path, Some(&p(&["chan"]))), "partial seg");
    }

    #[test]
    fn normalize_member_path_boundaries() {
        assert_eq!(normalize_member_path(&Value::from("...")), None);
        assert_eq!(normalize_member_path(&Value::from("   ")), None);
        assert_eq!(
            normalize_member_path(&Value::from(".sherbet.")),
            Some(p(&["sherbet"]))
        );
        // Case is preserved, never folded.
        assert_eq!(
            normalize_member_path(&Value::from("Sherbet")),
            Some(p(&["Sherbet"]))
        );
        assert_eq!(normalize_member_path(&Value::from(3.0)), Some(p(&["3"])));
        let arr = Value::from_json(r#"["", "a", 7, "b.c"]"#).unwrap();
        assert_eq!(normalize_member_path(&arr), Some(p(&["a", "b.c"])));
        let empty_arr = Value::from_json("[]").unwrap();
        assert_eq!(normalize_member_path(&empty_arr), None);
        let obj = Value::from_json("{}").unwrap();
        assert_eq!(normalize_member_path(&obj), None);
    }

    #[test]
    fn strip_enum_prefix_boundaries() {
        // Longer than the prefix: only the prefix is removed.
        assert_eq!(
            strip_enum_prefix(&Value::from("panning.x.y"), &Value::from("panning")),
            Some(p(&["x", "y"]))
        );
        // Shorter than the prefix: nothing matches, path is returned whole.
        assert_eq!(
            strip_enum_prefix(&Value::from("r"), &Value::from("filter.channel")),
            Some(p(&["r"]))
        );
        // The path is exactly the prefix: empty remainder, not `None`.
        assert_eq!(
            strip_enum_prefix(&Value::from("channel.r"), &Value::from("channel.r")),
            Some(Vec::new())
        );
        // Case mismatch leaves the path untouched.
        assert_eq!(
            strip_enum_prefix(&Value::from("Channel.r"), &Value::from("channel")),
            Some(p(&["Channel", "r"]))
        );
        // An absent prefix is a no-op; an absent path is `None`.
        assert_eq!(
            strip_enum_prefix(&Value::from("a.b"), &Value::from("")),
            Some(p(&["a", "b"]))
        );
        assert_eq!(strip_enum_prefix(&Value::from(""), &Value::from("a")), None);
    }

    /// Compile `body` with the shipped catalog and return its diagnostics as
    /// `(code, message)` pairs.
    fn diags(body: &str) -> Vec<(String, String)> {
        let src = format!("search synth, filter, mixer\n{body}\nrender(o0)\n");
        let out = match crate::compile(&src, &crate::Registry::with_catalog()) {
            Ok(v) | Err(crate::JsError::Thrown(v)) => v,
            Err(e) => panic!("{body}: {e:?}"),
        };
        out.get("diagnostics")
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(|d| {
                (
                    d.get("code").as_str().unwrap_or("?").to_string(),
                    d.get("message").as_str().unwrap_or("").to_string(),
                )
            })
            .collect()
    }

    fn codes(body: &str) -> Vec<String> {
        diags(body).into_iter().map(|(c, _)| c).collect()
    }

    #[test]
    fn enum_paths_resolve_without_diagnostics() {
        for body in [
            "noise().channel(channel: r).write(o0)",
            "noise().channel(channel: channel.r).write(o0)",
            "noise().channel(channel: channel . r).write(o0)",
            "noise().channel(channel: channel.a).write(o0)",
            "noise().palette(index: sherbet).write(o0)",
            "noise().palette(index: palette . sherbet).write(o0)",
            "noise().palette(index: palette.none).write(o0)",
            "noise().palette(index: palette.sherbetDouble).write(o0)",
            // A prefix from another enum still normalizes to a resolvable path.
            "noise().channel(channel: palette.sherbet).write(o0)",
        ] {
            assert!(codes(body).is_empty(), "{body}: {:?}", diags(body));
        }
    }

    #[test]
    fn unknown_variant_reports_invalid_enum_value_with_shown_path() {
        for (body, shown, param, func) in [
            (
                "noise().palette(index: palette.zzz).write(o0)",
                "palette.zzz",
                "index",
                "palette",
            ),
            (
                "noise().palette(index: palette.Sherbet).write(o0)",
                "palette.Sherbet",
                "index",
                "palette",
            ),
            (
                "noise().palette(index: palette.sherbet.extra).write(o0)",
                "palette.sherbet.extra",
                "index",
                "palette",
            ),
            (
                "noise().channel(channel: channel.R).write(o0)",
                "channel.R",
                "channel",
                "channel",
            ),
            (
                "noise().channel(channel: channel.r.extra).write(o0)",
                "channel.r.extra",
                "channel",
                "channel",
            ),
        ] {
            let d = diags(body);
            assert_eq!(d.len(), 1, "{body}: {d:?}");
            assert_eq!(d[0].0, "S001", "{body}: {d:?}");
            assert_eq!(
                d[0].1,
                format!("Invalid enum value '{shown}' for '{param}' in {func}()"),
                "{body}"
            );
        }
    }

    #[test]
    fn wrong_prefix_reports_expected_path_starting_with() {
        for body in [
            "noise().channel(channel: nope.r).write(o0)",
            "noise().channel(channel: r.extra).write(o0)",
            "noise().channel(channel: filter.channel.channel.r).write(o0)",
            "noise().channel(channel: CHANNEL.R).write(o0)",
        ] {
            let d = diags(body);
            assert_eq!(d.len(), 1, "{body}: {d:?}");
            assert_eq!(d[0].0, "S001", "{body}: {d:?}");
            assert_eq!(
                d[0].1, "Invalid enum value for 'channel': expected path starting with 'channel'",
                "{body}"
            );
        }
    }

    #[test]
    fn case_sensitivity_boundary() {
        // Lowercase variant resolves; the same name with a different case does not.
        assert!(codes("noise().palette(index: sherbet).write(o0)").is_empty());
        assert_eq!(
            codes("noise().palette(index: palette.Sherbet).write(o0)"),
            vec!["S001".to_string()]
        );
        // A bare capitalized name is not an enum path: it is an unknown identifier.
        assert_eq!(
            codes("noise().palette(index: Sherbet).write(o0)"),
            vec!["S003".to_string()]
        );
        // A bare enum name is not a variant of itself.
        assert_eq!(
            codes("noise().palette(index: palette).write(o0)"),
            vec!["S003".to_string()]
        );
        assert_eq!(
            codes("noise().channel(channel: channel).write(o0)"),
            vec!["S003".to_string()]
        );
    }

    #[test]
    fn non_member_arguments_rejected() {
        assert_eq!(
            diags("noise().channel(channel: \"channel.g\").write(o0)")[0],
            (
                "S001".to_string(),
                "String literal not allowed for member/enum parameter 'channel'".to_string()
            )
        );
        assert_eq!(
            diags("noise().palette(index: \"palette.sherbet\").write(o0)")[0],
            (
                "S001".to_string(),
                "String literal not allowed for member/enum parameter 'index'".to_string()
            )
        );
    }
}
