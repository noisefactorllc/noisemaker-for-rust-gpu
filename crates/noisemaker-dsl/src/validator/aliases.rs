//! Port of `lang/effectAliases.js` (`checkEffectAlias`) and `lang/paramAliases.js`
//! over the registry's effect-alias and param-alias tables.

use super::heap::V;
use crate::error::JsError;
use crate::registry::Registry;

/// `checkEffectAlias(opName)`: the deprecation warning for a hidden effect that
/// a newer effect replaces, or `None`.
pub fn check_effect_alias(registry: &Registry, op_name: &str) -> Option<String> {
    let new_name = registry
        .effect_aliases
        .get(op_name)
        .filter(|n| !n.is_empty())?;
    let old_name = op_name.rsplit('.').next().unwrap_or(op_name);
    Some(format!(
        "effect '{old_name}' is deprecated, use '{new_name}' instead."
    ))
}

/// `ALIAS_EOL_DATE` of `lang/paramAliases.js`.
pub const ALIAS_EOL_DATE: &str = crate::migration::ALIAS_EOL_DATE;

/// `resolveParamAliases(opName, kwargs)` on the validator's object values:
/// migrate every deprecated key the registry maps to its new name (the new
/// key's value wins when both are present), rewrite the object in place, and
/// return the deprecation warnings in registry order.
pub(crate) fn resolve_param_aliases(
    registry: &Registry,
    op_name: &str,
    kwargs: &V,
    is_legacy_1x: bool,
) -> Result<Vec<String>, JsError> {
    let V::Obj(kwargs) = kwargs else {
        return Ok(Vec::new());
    };
    let mut kwargs = kwargs.borrow_mut();
    // A graph can use an isolated edition whose blend input predates the rename.
    // Translate the current spelling only when the selected spec needs it.
    if is_legacy_1x
        && op_name == "mixer.blendMode"
        && let Some(args) = registry
            .ops
            .get(op_name)
            .and_then(|op| op.get("args").as_array())
    {
        let declares = |name: &str| {
            args.iter()
                .any(|arg| arg.get("name").as_str() == Some(name))
        };
        for (old, current) in crate::migration::renamed_input_aliases_for(op_name) {
            if declares(old)
                && !declares(current)
                && let Some(value) = kwargs.get(current).cloned()
            {
                // Keep the current value when both are present.
                kwargs.insert(old, value);
                kwargs.remove(current);
            }
        }
    }
    let Some(aliases) = registry.param_aliases.get(op_name) else {
        return Ok(Vec::new());
    };
    let mut warnings = Vec::new();
    for (old_name, new_name) in aliases {
        let Some(value) = kwargs.get(old_name).cloned() else {
            continue;
        };
        if !kwargs.contains(new_name) {
            kwargs.insert(new_name, value);
        }
        kwargs.remove(old_name);
        warnings.push(format!(
            "param '{old_name}' is deprecated, use '{new_name}' instead. Aliases will be removed on {ALIAS_EOL_DATE}."
        ));
    }
    Ok(warnings)
}

/// `getParamAliases(opName)` as ordered `(oldName, newName)` pairs.
pub fn get_param_aliases(registry: &Registry, op_name: &str) -> Vec<(String, String)> {
    registry
        .param_aliases
        .get(op_name)
        .map(|m| m.iter().cloned().collect())
        .unwrap_or_default()
}
