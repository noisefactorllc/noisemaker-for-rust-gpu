//! Pure declarative tiling grammar helpers, validation, and pass-level
//! state/history inference for Portable v2 definitions and runtime validation.
//!
//! Port of `shaders/src/portable/tiling-spec.js`.

use std::collections::BTreeSet;

use crate::value::{Object, Value};

pub const TILING_MODES: &[&str] = &["exact", "overlap", "none"];
pub const RADIUS_PX_KEYS: &[&str] = &["px", "renderScale"];
pub const RADIUS_PARAM_KEYS: &[&str] =
    &["param", "scale", "add", "min", "max", "abs", "renderScale"];
pub const RADIUS_COMBINE_KEYS: &[&str] = &["max", "sum", "prod"];

fn is_finite_number(v: &Value) -> bool {
    matches!(v, Value::Number(n) if n.is_finite())
}

fn is_truthy(v: &Value) -> bool {
    match v {
        Value::Undefined | Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => *n != 0.0 && !n.is_nan(),
        Value::String(s) => !s.is_empty(),
        Value::Array(_) | Value::Object(_) | Value::Function(_) => true,
    }
}

/// Validate a declarative `samplingRadius` expression against an effect's
/// declared `globals`. Returns human-readable error strings.
pub fn validate_sampling_radius(
    spec: &Value,
    globals: Option<&Object>,
    base_path: &str,
    depth: usize,
) -> Vec<String> {
    let mut diagnostics = Vec::new();
    if depth > 8 {
        diagnostics.push(format!("{base_path} exceeds maximum nesting depth"));
        return diagnostics;
    }
    if let Value::Number(n) = spec {
        if !n.is_finite() || *n < 0.0 {
            diagnostics.push(format!("{base_path} must be a non-negative finite number"));
        }
        return diagnostics;
    }
    let Value::Object(map) = spec else {
        diagnostics.push(format!(
            "{base_path} must be a non-negative number or a radius expression object"
        ));
        return diagnostics;
    };
    if map.is_empty() {
        diagnostics.push(format!("{base_path} must not be empty"));
        return diagnostics;
    }

    let has_px = map.contains_key("px");
    let has_param = map.contains_key("param");
    let combine_key = if !has_px && !has_param {
        map.keys()
            .find(|k| RADIUS_COMBINE_KEYS.contains(&k.as_str()))
            .map(String::as_str)
    } else {
        None
    };
    let form_count =
        usize::from(has_px) + usize::from(has_param) + usize::from(combine_key.is_some());
    if form_count != 1 {
        diagnostics.push(format!(
            "{base_path} must specify exactly one of px, param, max, sum, or prod"
        ));
        return diagnostics;
    }

    if has_px {
        for key in map.keys() {
            if !RADIUS_PX_KEYS.contains(&key.as_str()) {
                diagnostics.push(format!(
                    "{base_path}.{key} is not a recognized pixel-radius field"
                ));
            }
        }
        match map.get("px") {
            Some(Value::Number(n)) if n.is_finite() && *n >= 0.0 => {}
            _ => diagnostics.push(format!(
                "{base_path}.px must be a non-negative finite number"
            )),
        }
        if let Some(rs) = map.get("renderScale") {
            if !rs.is_undefined() && !matches!(rs, Value::Bool(_)) {
                diagnostics.push(format!("{base_path}.renderScale must be a boolean"));
            }
        }
        return diagnostics;
    }

    if has_param {
        for key in map.keys() {
            if !RADIUS_PARAM_KEYS.contains(&key.as_str()) {
                diagnostics.push(format!(
                    "{base_path}.{key} is not a recognized parameter-radius field"
                ));
            }
        }
        match map.get("param") {
            Some(Value::String(name)) if !name.is_empty() => {
                if let Some(g) = globals {
                    if !g.contains_key(name.as_str()) {
                        diagnostics.push(format!(
                            "{base_path}.param names '{name}', which is not declared in globals"
                        ));
                    }
                }
            }
            _ => diagnostics.push(format!(
                "{base_path}.param must be a non-empty parameter name"
            )),
        }
        for num_key in ["scale", "add", "min", "max"] {
            if let Some(v) = map.get(num_key) {
                if !v.is_undefined() && !is_finite_number(v) {
                    diagnostics.push(format!("{base_path}.{num_key} must be a finite number"));
                }
            }
        }
        let min_val = map.get("min").and_then(|v| match v {
            Value::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        });
        let max_val = map.get("max").and_then(|v| match v {
            Value::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        });
        if let Some(mn) = min_val {
            if mn < 0.0 {
                diagnostics.push(format!("{base_path}.min must be non-negative"));
            }
        }
        if let Some(mx) = max_val {
            if mx < 0.0 {
                diagnostics.push(format!("{base_path}.max must be non-negative"));
            }
        }
        if let (Some(mn), Some(mx)) = (min_val, max_val) {
            if mn > mx {
                diagnostics.push(format!("{base_path}.min ({mn}) must not exceed max ({mx})"));
            }
        }
        for bool_key in ["abs", "renderScale"] {
            if let Some(v) = map.get(bool_key) {
                if !v.is_undefined() && !matches!(v, Value::Bool(_)) {
                    diagnostics.push(format!("{base_path}.{bool_key} must be a boolean"));
                }
            }
        }
        return diagnostics;
    }

    let ckey = combine_key.expect("combine_key present");
    for key in map.keys() {
        if key.as_str() != ckey {
            diagnostics.push(format!(
                "{base_path}.{key} is not allowed alongside '{ckey}'"
            ));
        }
    }
    let Some(Value::Array(items)) = map.get(ckey) else {
        diagnostics.push(format!(
            "{base_path}.{ckey} must be a non-empty array of radius expressions"
        ));
        return diagnostics;
    };
    if items.is_empty() {
        diagnostics.push(format!(
            "{base_path}.{ckey} must be a non-empty array of radius expressions"
        ));
        return diagnostics;
    }
    for (i, item) in items.iter().enumerate() {
        diagnostics.extend(validate_sampling_radius(
            item,
            globals,
            &format!("{base_path}.{ckey}.{i}"),
            depth + 1,
        ));
    }
    diagnostics
}

fn norm_dim_str(s: &str) -> &str {
    if s == "full" || s == "100%" {
        "screen"
    } else {
        s
    }
}

fn dim_specs_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::String(sa), Value::String(sb)) => norm_dim_str(sa) == norm_dim_str(sb),
        (Value::Number(na), Value::Number(nb)) => na == nb,
        (Value::Bool(ba), Value::Bool(bb)) => ba == bb,
        (Value::Null, Value::Null) | (Value::Undefined, Value::Undefined) => true,
        (Value::Object(oa), Value::Object(ob)) => {
            let mut ka: Vec<&str> = oa
                .iter()
                .filter(|(_, v)| !v.is_undefined())
                .map(|(k, _)| k.as_str())
                .collect();
            let mut kb: Vec<&str> = ob
                .iter()
                .filter(|(_, v)| !v.is_undefined())
                .map(|(k, _)| k.as_str())
                .collect();
            ka.sort_unstable();
            kb.sort_unstable();
            if ka != kb {
                return false;
            }
            ka.into_iter()
                .all(|k| dim_specs_equal(oa.get(k).unwrap(), ob.get(k).unwrap()))
        }
        _ => false,
    }
}

fn viewport_covers_outputs(pass: &Object, textures: &Object) -> bool {
    let Some(vp) = pass.get("viewport") else {
        return true;
    };
    if !is_truthy(vp) {
        return true;
    }
    if let Value::String(s) = vp {
        return matches!(s.as_str(), "screen" | "full" | "100%");
    }
    let Value::Object(vp_obj) = vp else {
        return false;
    };
    let x_zero = match vp_obj.get("x") {
        None | Some(Value::Undefined) | Some(Value::Null) => true,
        Some(Value::Number(n)) => *n == 0.0,
        _ => false,
    };
    let y_zero = match vp_obj.get("y") {
        None | Some(Value::Undefined) | Some(Value::Null) => true,
        Some(Value::Number(n)) => *n == 0.0,
        _ => false,
    };
    if !x_zero || !y_zero {
        return false;
    }
    let width_spec = vp_obj
        .get("width")
        .filter(|v| !v.is_undefined())
        .or_else(|| vp_obj.get("w").filter(|v| !v.is_undefined()));
    let height_spec = vp_obj
        .get("height")
        .filter(|v| !v.is_undefined())
        .or_else(|| vp_obj.get("h").filter(|v| !v.is_undefined()));
    let (Some(w_spec), Some(h_spec)) = (width_spec, height_spec) else {
        return false;
    };
    let outputs_map = pass
        .get("outputs")
        .filter(|v| matches!(v, Value::Object(_)))
        .or_else(|| {
            pass.get("storageTextures")
                .filter(|v| matches!(v, Value::Object(_)))
        });
    let Some(Value::Object(outs)) = outputs_map else {
        return false;
    };
    if outs.is_empty() {
        return false;
    }
    let screen = Value::String("screen".into());
    outs.values().all(|id| {
        let Some(id_str) = id.as_str() else {
            return false;
        };
        match textures.get(id_str) {
            Some(Value::Object(spec)) => {
                let sw = spec.get("width").unwrap_or(&Value::Undefined);
                let sh = spec.get("height").unwrap_or(&Value::Undefined);
                dim_specs_equal(sw, w_spec) && dim_specs_equal(sh, h_spec)
            }
            _ => dim_specs_equal(w_spec, &screen) && dim_specs_equal(h_spec, &screen),
        }
    })
}

fn collect_passes(def: &Value) -> Vec<&Object> {
    match def.get("passes") {
        Value::Array(arr) => arr
            .iter()
            .filter_map(|p| match p {
                Value::Object(o) => Some(o),
                _ => None,
            })
            .collect(),
        Value::Object(map) => map
            .values()
            .filter_map(|p| match p {
                Value::Object(o) => Some(o),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Infer whether an effect definition reads previous-frame state, shared state,
/// or scatters geometry across the full frame, which forbids `tiling: "exact"`
/// and `tiling: "overlap"`.
pub fn infer_effect_tiling_restrictions(def: &Value) -> Vec<String> {
    let mut reasons = Vec::new();
    let Value::Object(obj) = def else {
        return reasons;
    };

    let mut all_textures = Object::new();
    for field in ["textures", "textures3d"] {
        if let Some(Value::Object(tmap)) = obj.get(field) {
            for (k, v) in tmap {
                all_textures.insert(k.clone(), v.clone());
            }
        }
    }

    for (tex_name, spec) in &all_textures {
        if let Value::Object(sobj) = spec {
            if matches!(sobj.get("persistent"), Some(Value::Bool(true))) {
                reasons.push(format!("declares persistent texture '{tex_name}'"));
            }
        }
    }

    if let Some(Value::String(ext_mesh)) = obj.get("externalMesh") {
        if !ext_mesh.is_empty() {
            reasons.push(format!("reads host-filled mesh geometry ('{ext_mesh}')"));
        }
    }

    let passes = collect_passes(def);

    let mut global_refs = BTreeSet::new();
    for tex_name in all_textures.keys() {
        if tex_name.starts_with("global_") {
            global_refs.insert(tex_name.clone());
        }
    }
    let mut feedback_inputs = BTreeSet::new();
    let mut scatter_draw_modes = BTreeSet::new();

    let mut reads: Vec<BTreeSet<String>> = Vec::with_capacity(passes.len());
    let mut writes: Vec<Vec<String>> = Vec::with_capacity(passes.len());
    let mut definite: Vec<bool> = Vec::with_capacity(passes.len());

    for pass in &passes {
        for field in ["inputs", "outputs", "storageTextures"] {
            if let Some(Value::Object(m)) = pass.get(field) {
                for ref_v in m.values() {
                    if let Some(s) = ref_v.as_str() {
                        if s.starts_with("global_") {
                            global_refs.insert(s.to_owned());
                        }
                    }
                }
            }
        }
        let draw_mode = pass.get("drawMode").and_then(Value::as_str);
        if let Some(dm) = draw_mode {
            if !dm.is_empty() && dm != "quad" {
                scatter_draw_modes.insert(dm.to_owned());
            }
        }
        if let Some(Value::Object(ins)) = pass.get("inputs") {
            for ref_v in ins.values() {
                if let Some(s) = ref_v.as_str() {
                    if s == "feedback" || s == "selfTex" {
                        feedback_inputs.insert(s.to_owned());
                    }
                }
            }
        }
        if let Some(Value::Object(outs)) = pass.get("outputs") {
            for ref_v in outs.values() {
                if let Some(s) = ref_v.as_str() {
                    if s.starts_with("feedback_") {
                        feedback_inputs.insert(s.to_owned());
                    }
                }
            }
        }

        let mut pass_outputs = Vec::new();
        let mut seen_out = BTreeSet::new();
        for field in ["outputs", "storageTextures"] {
            if let Some(Value::Object(m)) = pass.get(field) {
                for ref_v in m.values() {
                    if let Some(s) = ref_v.as_str() {
                        if seen_out.insert(s.to_owned()) {
                            pass_outputs.push(s.to_owned());
                        }
                    }
                }
            }
        }
        let mut pass_inputs = BTreeSet::new();
        if let Some(Value::Object(ins)) = pass.get("inputs") {
            for ref_v in ins.values() {
                if let Some(s) = ref_v.as_str() {
                    pass_inputs.insert(s.to_owned());
                }
            }
        }
        let has_viewport = pass.get("viewport").is_some_and(is_truthy);
        let has_clear = pass.get("clear").is_some_and(is_truthy);
        let partial_viewport =
            has_viewport && !has_clear && !viewport_covers_outputs(pass, &all_textures);
        let partial = draw_mode.is_some_and(|dm| !dm.is_empty() && dm != "quad")
            || pass.get("blend").is_some_and(is_truthy)
            || partial_viewport;
        if partial {
            for key in &pass_outputs {
                pass_inputs.insert(key.clone());
            }
        }
        let has_conditions = pass.get("conditions").is_some_and(is_truthy);
        reads.push(pass_inputs);
        writes.push(pass_outputs);
        definite.push(!has_conditions && !partial);
    }

    if !global_refs.is_empty() {
        reasons.push(format!(
            "uses shared global state ({})",
            global_refs.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    if !feedback_inputs.is_empty() {
        reasons.push(format!(
            "reads previous-frame feedback ({})",
            feedback_inputs.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    if !scatter_draw_modes.is_empty() {
        reasons.push(format!(
            "uses full-frame geometry draw mode ({})",
            scatter_draw_modes
                .into_iter()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }

    let mut definitely_written = BTreeSet::new();
    let mut written = BTreeSet::new();
    let mut read_before_write = BTreeSet::new();
    for i in 0..passes.len() {
        for key in &reads[i] {
            if !definitely_written.contains(key) {
                read_before_write.insert(key.clone());
            }
        }
        for key in &writes[i] {
            written.insert(key.clone());
            if definite[i] {
                definitely_written.insert(key.clone());
            }
        }
    }
    let frame_history_keys: Vec<String> = read_before_write
        .into_iter()
        .filter(|k| written.contains(k) && !k.starts_with("global_") && k != "outputTex")
        .collect();
    if !frame_history_keys.is_empty() {
        reasons.push(format!(
            "reads previous-frame internal state ({})",
            frame_history_keys.join(", ")
        ));
    }

    reasons
}

/// Validate `tiling`, `tilingReason`, and `samplingRadius` on an effect
/// definition (both structural validity and state/history inference agreement).
pub fn validate_tiling_declaration(def: &Value) -> Vec<String> {
    let mut diagnostics = Vec::new();
    let Value::Object(obj) = def else {
        return diagnostics;
    };
    let tiling = obj.get("tiling").filter(|v| !v.is_undefined());
    let tiling_reason = obj.get("tilingReason").filter(|v| !v.is_undefined());
    let sampling_radius = obj.get("samplingRadius").filter(|v| !v.is_undefined());
    let globals = obj.get("globals").and_then(|v| match v {
        Value::Object(g) => Some(g),
        _ => None,
    });

    let Some(tiling_val) = tiling else {
        if tiling_reason.is_some() {
            diagnostics.push("tilingReason requires tiling: \"none\"".into());
        }
        if sampling_radius.is_some() {
            diagnostics.push("samplingRadius requires a tiling declaration".into());
        }
        return diagnostics;
    };

    let Some(mode) = tiling_val.as_str() else {
        diagnostics.push(format!("tiling must be one of {}", TILING_MODES.join(", ")));
        return diagnostics;
    };
    if !TILING_MODES.contains(&mode) {
        diagnostics.push(format!("tiling must be one of {}", TILING_MODES.join(", ")));
        return diagnostics;
    }

    match mode {
        "exact" => {
            if tiling_reason.is_some() {
                diagnostics.push("tilingReason is only allowed when tiling is \"none\"".into());
            }
            if let Some(sr) = sampling_radius {
                if !matches!(sr, Value::Number(n) if *n == 0.0) {
                    diagnostics.push(
                        "samplingRadius must be 0 or omitted when tiling is \"exact\"".into(),
                    );
                }
            }
        }
        "overlap" => {
            if tiling_reason.is_some() {
                diagnostics.push("tilingReason is only allowed when tiling is \"none\"".into());
            }
            match sampling_radius {
                None => {
                    diagnostics.push("samplingRadius is required when tiling is \"overlap\"".into())
                }
                Some(sr) => {
                    diagnostics.extend(validate_sampling_radius(sr, globals, "samplingRadius", 0))
                }
            }
        }
        "none" => {
            let valid_reason =
                matches!(tiling_reason, Some(Value::String(s)) if !s.trim().is_empty());
            if !valid_reason {
                diagnostics
                    .push("tilingReason must be a non-empty string when tiling is \"none\"".into());
            }
            if sampling_radius.is_some() {
                diagnostics.push("samplingRadius must be omitted when tiling is \"none\"".into());
            }
        }
        _ => unreachable!(),
    }

    if mode == "exact" || mode == "overlap" {
        let contradictions = infer_effect_tiling_restrictions(def);
        if !contradictions.is_empty() {
            diagnostics.push(format!(
                "tiling \"{mode}\" contradicts effect state/history: {}",
                contradictions.join("; ")
            ));
        }
    }

    diagnostics
}
