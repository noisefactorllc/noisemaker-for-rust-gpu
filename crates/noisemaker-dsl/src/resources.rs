//! Port of `runtime/resources.js`: liveness analysis and texture pooling
//! (linear-scan register allocation of physical textures to the virtual textures
//! the expanded passes read and write).

use indexmap::IndexMap;
use std::collections::HashSet;

use crate::error::JsError;
use crate::value::{Object, Value};

/// The pass interval during which a virtual texture is live:
/// `{ start, end }` of `analyzeLiveness`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lifetime {
    pub start: usize,
    pub end: usize,
}

fn texture_ids(bindings: &Value) -> impl Iterator<Item = &str> {
    bindings
        .as_object()
        .into_iter()
        .flat_map(|bindings| bindings.iter())
        .filter_map(|(_, value)| value.as_str().filter(|id| !id.is_empty()))
}

fn written_textures(pass: &Value) -> impl Iterator<Item = &str> {
    texture_ids(pass.get("outputs")).chain(texture_ids(pass.get("storageTextures")))
}

fn build_input_aliases(passes: &[Value]) -> IndexMap<&str, &str> {
    let written: HashSet<&str> = passes.iter().flat_map(written_textures).collect();
    let mut aliases = IndexMap::new();
    for (index, pass) in passes.iter().enumerate() {
        let Some(node) = pass.get("nodeId").as_str().filter(|id| !id.is_empty()) else {
            continue;
        };
        let state_id = pass.get("stateId");
        let own_id = if state_id.is_nullish() {
            Some(node)
        } else {
            state_id.as_str()
        };
        let Some(own_id) = own_id.filter(|id| !id.is_empty()) else {
            continue;
        };
        let own_output = format!("{node}_out");
        for id in texture_ids(pass.get("inputs")) {
            if written.contains(id)
                || aliases.contains_key(id)
                || !["inputTex", "inputColor"]
                    .iter()
                    .any(|name| id == format!("{own_id}_{name}"))
            {
                continue;
            }
            let upstream = passes[..index]
                .iter()
                .rev()
                .flat_map(written_textures)
                .find(|output| {
                    *output != own_output
                        && output
                            .strip_prefix("node_")
                            .and_then(|s| s.strip_suffix("_out"))
                            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                });
            if let Some(upstream) = upstream {
                aliases.insert(id, upstream);
            }
        }
    }
    aliases
}

fn used_textures<'a>(
    pass: &'a Value,
    aliases: &'a IndexMap<&'a str, &'a str>,
) -> impl Iterator<Item = &'a str> {
    texture_ids(pass.get("inputs"))
        .map(|id| aliases.get(id).copied().unwrap_or(id))
        .chain(written_textures(pass))
        .filter(|id| !id.starts_with("global_"))
}

/// `analyzeLiveness(passes)`: `Map<virtualId, {start, end}>` in first-use order.
/// Tracks non-global inputs, render outputs and storage texture writes.
pub fn analyze_liveness(passes: &[Value]) -> Result<IndexMap<String, Lifetime>, JsError> {
    let aliases = build_input_aliases(passes);
    Ok(lifetimes(passes, &aliases)
        .into_iter()
        .map(|(id, lifetime)| (id.to_owned(), lifetime))
        .collect())
}

fn lifetimes<'a>(
    passes: &'a [Value],
    aliases: &'a IndexMap<&'a str, &'a str>,
) -> IndexMap<&'a str, Lifetime> {
    let mut lifetime: IndexMap<&str, Lifetime> = IndexMap::new();
    for (index, pass) in passes.iter().enumerate() {
        for id in used_textures(pass, aliases) {
            lifetime
                .entry(id)
                .and_modify(|lifetime| lifetime.end = index)
                .or_insert(Lifetime {
                    start: index,
                    end: index,
                });
        }
    }
    lifetime
}

/// A released physical slot: `{ id, availableAfter }`.
struct FreeSlot {
    id: String,
    available_after: usize,
}

/// `allocateResources(passes)`: `Map<virtualId, physicalId>` (as an ordered
/// object, in allocation order). Each pass first allocates its outputs (reusing
/// a slot released by a strictly earlier pass, else a new `phys_N`), then
/// releases the textures whose lifetime ends at this pass.
pub fn allocate_resources(passes: &[Value]) -> Result<Object, JsError> {
    let aliases = build_input_aliases(passes);
    let lifetime = lifetimes(passes, &aliases);
    let mut allocations = Object::new();
    let mut free_list: Vec<FreeSlot> = Vec::new();
    let mut physical_count = 0usize;

    for (i, pass) in passes.iter().enumerate() {
        // 1. Allocate outputs (definitions).
        for tex_id in written_textures(pass) {
            if tex_id.starts_with("global_") || allocations.contains_key(tex_id) {
                continue;
            }
            // A slot is free if it was released in a strictly previous pass.
            let id = match free_list.iter().position(|item| item.available_after < i) {
                Some(free_idx) => free_list.remove(free_idx).id,
                None => {
                    let id = format!("phys_{physical_count}");
                    physical_count += 1;
                    id
                }
            };
            allocations.insert(tex_id, Value::String(id));
        }

        // 2. Release each texture once even when the pass uses it under several names.
        let mut released = HashSet::new();
        for tex_id in used_textures(pass, &aliases) {
            if lifetime[tex_id].end == i
                && let Some(Value::String(phys_id)) = allocations.get(tex_id)
                && released.insert(tex_id)
            {
                free_list.push(FreeSlot {
                    id: phys_id.clone(),
                    available_after: i,
                });
            }
        }
    }
    Ok(allocations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::js;

    fn pass(inputs: Value, outputs: Value) -> Value {
        js!({"inputs": inputs, "outputs": outputs})
    }

    #[test]
    fn unwritten_pipeline_input_alias_keeps_its_upstream_output_live() {
        for input in ["inputTex", "inputColor"] {
            let alias = format!("node_1_{input}");
            let passes = vec![
                js!({"nodeId": "node_0", "outputs": {"color": "node_0_out"}}),
                js!({"nodeId": "node_1", "inputs": {"input": (alias.clone())}, "outputs": {"color": "node_1_out"}}),
                js!({"nodeId": "node_2", "inputs": {"input": "node_1_out"}, "outputs": {"color": "node_2_out"}}),
            ];
            let live = analyze_liveness(&passes).unwrap();
            assert_eq!(live["node_0_out"], Lifetime { start: 0, end: 1 });
            assert!(!live.contains_key(&alias));
            let allocated = allocate_resources(&passes).unwrap();
            assert_eq!(allocated.get("node_0_out"), allocated.get("node_2_out"));
            assert_ne!(allocated.get("node_0_out"), allocated.get("node_1_out"));
        }
    }

    #[test]
    fn written_node_input_is_a_real_texture() {
        let passes = vec![
            js!({"nodeId": "node_0", "outputs": {"color": "node_0_out"}}),
            js!({"nodeId": "node_1", "outputs": {"color": "node_1_inputColor"}}),
            js!({"nodeId": "node_1", "inputs": {"inputColor": "node_1_inputColor"}, "outputs": {"color": "node_1_out"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["node_0_out"], Lifetime { start: 0, end: 0 });
        assert_eq!(live["node_1_inputColor"], Lifetime { start: 1, end: 2 });
    }

    #[test]
    fn pooling_reuses_released_slots() {
        // a -> b -> c -> d: a is released after pass 1 and reused by pass 2's output.
        let passes = vec![
            pass(js!({}), js!({"color": "a"})),
            pass(js!({"src": "a"}), js!({"color": "b"})),
            pass(js!({"src": "b"}), js!({"color": "c"})),
            pass(js!({"src": "c"}), js!({"color": "global_o0"})),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["a"], Lifetime { start: 0, end: 1 });
        assert_eq!(live["c"], Lifetime { start: 2, end: 3 });
        assert!(!live.contains_key("global_o0"));
        let alloc = allocate_resources(&passes).unwrap();
        assert_eq!(
            Value::Object(alloc).to_json().unwrap(),
            r#"{"a":"phys_0","b":"phys_1","c":"phys_0"}"#
        );
    }

    #[test]
    fn a_texture_read_under_two_names_in_one_pass_is_released_once() {
        // Upstream 8e583593: lighting reads the same texture as inputTex and
        // heightMap. Releasing it once per name put its slot on the free list
        // twice, so C and D, live together until the last pass, shared it.
        let passes = vec![
            pass(js!({}), js!({"out": "A"})),
            pass(js!({"inputTex": "A", "heightMap": "A"}), js!({"out": "B"})),
            pass(js!({"inputTex": "B"}), js!({"out": "C"})),
            pass(js!({"inputTex": "B"}), js!({"out": "D"})),
            pass(js!({"a": "C", "b": "D"}), js!({"out": "E"})),
        ];
        let alloc = allocate_resources(&passes).unwrap();
        assert_eq!(
            alloc.get("C"),
            alloc.get("A"),
            "C reuses the slot A released"
        );
        assert_ne!(alloc.get("D"), alloc.get("C"), "C and D are live together");
    }

    #[test]
    fn non_texture_bindings_are_ignored() {
        let mut inputs = Object::new();
        inputs.insert("tex", Value::Undefined);
        inputs.insert("size", Value::Number(3.0));
        let passes = vec![pass(Value::Object(inputs), js!({"color": "x"}))];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live.len(), 1);
        assert_eq!(
            allocate_resources(&passes).unwrap().get("x"),
            Some(&Value::from("phys_0"))
        );
    }

    #[test]
    fn write_only_storage_and_render_slots_are_reused_after_the_pass() {
        let passes = vec![
            js!({"outputs": {"color": "render"}, "storageTextures": {"data": "compute"}}),
            js!({"outputs": {"a": "next_a", "b": "next_b"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["compute"], Lifetime { start: 0, end: 0 });
        let allocated = allocate_resources(&passes).unwrap();
        assert_ne!(allocated.get("render"), allocated.get("compute"));
        assert_eq!(allocated.get("next_a"), allocated.get("render"));
        assert_eq!(allocated.get("next_b"), allocated.get("compute"));
    }
}
