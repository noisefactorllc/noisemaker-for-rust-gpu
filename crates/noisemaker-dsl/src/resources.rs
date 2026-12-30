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

    // --- boundary cases: empty pipelines, absent producers, invalid keys ---

    fn allocations_json(passes: &[Value]) -> String {
        Value::Object(allocate_resources(passes).unwrap())
            .to_json()
            .unwrap()
    }

    #[test]
    fn empty_and_binding_free_pipelines_allocate_nothing() {
        for passes in [Vec::new(), vec![js!({}), js!({"nodeId": "node_0"})]] {
            let live = analyze_liveness(&passes).unwrap();
            assert!(live.is_empty(), "no texture is live in {passes:?}");
            assert_eq!(allocations_json(&passes), "{}");
            assert!(allocate_resources(&passes).unwrap().is_empty());
        }
    }

    #[test]
    fn empty_and_non_string_bindings_are_dropped() {
        let mut inputs = Object::new();
        inputs.insert("empty", Value::String(String::new()));
        inputs.insert("number", Value::Number(1.0));
        inputs.insert("null", Value::Null);
        inputs.insert("array", js!(["a"]));
        let mut outputs = Object::new();
        outputs.insert("empty", Value::String(String::new()));
        outputs.insert("null", Value::Null);
        outputs.insert("real", Value::from("T"));
        let passes = vec![Value::Object({
            let mut pass = Object::new();
            pass.insert("inputs", Value::Object(inputs));
            pass.insert("outputs", Value::Object(outputs));
            pass
        })];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live.keys().cloned().collect::<Vec<_>>(), ["T"]);
        assert_eq!(allocations_json(&passes), r#"{"T":"phys_0"}"#);
    }

    #[test]
    fn an_input_without_an_upstream_producer_is_live_but_never_allocated() {
        // node_1_inputTex matches the alias pattern, but no earlier pass writes a
        // node output, so there is nothing to alias it to.
        let passes = vec![js!({
            "nodeId": "node_1",
            "inputs": {"input": "node_1_inputTex"},
            "outputs": {"color": "node_1_out"}
        })];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["node_1_inputTex"], Lifetime { start: 0, end: 0 });
        assert_eq!(allocations_json(&passes), r#"{"node_1_out":"phys_0"}"#);
    }

    #[test]
    fn a_nodes_own_output_is_never_its_own_upstream() {
        // Pass 0 is node_1's own earlier render, so node_1_out already exists and
        // is the nearest qualifying producer when pass 1 reads node_1_inputTex.
        // The node's own output must still not serve as its upstream.
        let passes = vec![
            js!({"nodeId": "node_1", "outputs": {"color": "node_1_out"}}),
            js!({"nodeId": "node_1", "inputs": {"input": "node_1_inputTex"}, "outputs": {"color": "node_1_out"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(
            live["node_1_inputTex"],
            Lifetime { start: 1, end: 1 },
            "own output is not an alias target"
        );
        assert_eq!(live["node_1_out"], Lifetime { start: 0, end: 1 });
        assert_eq!(live.len(), 2, "the alias key itself is not tracked");
    }

    #[test]
    fn only_node_digit_out_producers_are_alias_targets() {
        // `node_abc_out` (non-digit) and `node_1_out_extra` are not upstream
        // candidates; the search continues to the earlier qualifying output.
        let passes = vec![
            js!({"nodeId": "node_0", "outputs": {"color": "node_abc_out"}}),
            js!({"nodeId": "node_9", "outputs": {"color": "node_9_out"}}),
            js!({
                "nodeId": "node_1",
                "inputs": {"input": "node_1_inputTex"},
                "outputs": {"color": "node_1_out"}
            }),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["node_abc_out"], Lifetime { start: 0, end: 0 });
        assert_eq!(live["node_9_out"], Lifetime { start: 1, end: 2 });
        assert!(!live.contains_key("node_1_inputTex"));
        assert_eq!(
            allocations_json(&passes),
            r#"{"node_abc_out":"phys_0","node_9_out":"phys_0","node_1_out":"phys_1"}"#
        );
    }

    #[test]
    fn state_id_controls_the_alias_key() {
        // A nullish stateId falls back to nodeId; a non-empty string replaces it.
        for (state_id, alias_prefix) in [(js!(null), "node_1"), (Value::from("sub_1"), "sub_1")] {
            let mut upstream = Object::new();
            upstream.insert("nodeId", Value::from("node_0"));
            upstream.insert("outputs", js!({"color": "node_0_out"}));
            let mut downstream = Object::new();
            downstream.insert("nodeId", Value::from("node_1"));
            downstream.insert("stateId", state_id.clone());
            downstream.insert(
                "inputs",
                js!({"input": (format!("{alias_prefix}_inputTex"))}),
            );
            downstream.insert("outputs", js!({"color": "node_1_out"}));
            let passes = vec![Value::Object(upstream), Value::Object(downstream)];
            let live = analyze_liveness(&passes).unwrap();
            assert_eq!(
                live["node_0_out"],
                Lifetime { start: 0, end: 1 },
                "upstream output stays live for {state_id:?}"
            );
            assert_eq!(live.len(), 2, "the alias key itself is not tracked");
        }
    }

    #[test]
    fn an_empty_or_non_string_state_id_disables_the_alias() {
        for state_id in [Value::from(""), Value::Number(7.0), Value::Bool(true)] {
            let mut downstream = Object::new();
            downstream.insert("nodeId", Value::from("node_1"));
            downstream.insert("stateId", state_id.clone());
            downstream.insert("inputs", js!({"input": "node_1_inputTex"}));
            downstream.insert("outputs", js!({"color": "node_1_out"}));
            let passes = vec![
                js!({"nodeId": "node_0", "outputs": {"color": "node_0_out"}}),
                Value::Object(downstream),
            ];
            let live = analyze_liveness(&passes).unwrap();
            assert_eq!(
                live["node_0_out"],
                Lifetime { start: 0, end: 0 },
                "no alias for stateId {state_id:?}"
            );
            assert_eq!(live["node_1_inputTex"], Lifetime { start: 1, end: 1 });
        }
    }

    #[test]
    fn a_missing_or_empty_node_id_disables_the_alias() {
        for node_id in [None, Some(Value::from(""))] {
            let mut downstream = Object::new();
            if let Some(node_id) = node_id.clone() {
                downstream.insert("nodeId", node_id);
            }
            downstream.insert("inputs", js!({"input": "node_1_inputTex"}));
            downstream.insert("outputs", js!({"color": "node_1_out"}));
            let passes = vec![
                js!({"nodeId": "node_0", "outputs": {"color": "node_0_out"}}),
                Value::Object(downstream),
            ];
            let live = analyze_liveness(&passes).unwrap();
            assert_eq!(live["node_0_out"], Lifetime { start: 0, end: 0 });
            assert_eq!(live["node_1_inputTex"], Lifetime { start: 1, end: 1 });
        }
    }

    #[test]
    fn global_textures_are_neither_live_nor_allocated() {
        let passes = vec![js!({
            "inputs": {"frame": "global_frame"},
            "outputs": {"color": "node_0_out", "global": "global_out"}
        })];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live.keys().cloned().collect::<Vec<_>>(), ["node_0_out"]);
        assert_eq!(allocations_json(&passes), r#"{"node_0_out":"phys_0"}"#);
    }

    #[test]
    fn an_empty_state_id_cannot_borrow_the_bare_suffix_input() {
        // nodeId is non-empty but an empty stateId replaces it, so the alias
        // suffix is "_inputTex"/"_inputColor" - and an empty own id disables the
        // alias entirely rather than matching a binding literally named
        // "_inputTex".
        let passes = vec![
            js!({"nodeId": "node_0", "outputs": {"color": "node_0_out"}}),
            js!({
                "nodeId": "node_1",
                "stateId": "",
                "inputs": {"in": "_inputTex"},
                "outputs": {"color": "node_1_out"}
            }),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["node_0_out"], Lifetime { start: 0, end: 0 });
        assert_eq!(live["_inputTex"], Lifetime { start: 1, end: 1 });
        assert_eq!(
            allocations_json(&passes),
            r#"{"node_0_out":"phys_0","node_1_out":"phys_0"}"#
        );
    }

    #[test]
    fn a_later_reader_cannot_retarget_an_already_bound_alias_key() {
        // Pass 1 binds node_1_inputTex to node_5_out. Pass 3 reads the same key
        // with node_7_out as its nearest qualifying producer, but a bound key is
        // never re-pointed, so node_5_out - not node_7_out - carries the reads.
        let passes = vec![
            js!({"nodeId": "node_5", "outputs": {"color": "node_5_out"}}),
            js!({"nodeId": "node_1", "inputs": {"in": "node_1_inputTex"}, "outputs": {"color": "node_1_out"}}),
            js!({"nodeId": "node_7", "outputs": {"color": "node_7_out"}}),
            js!({"nodeId": "node_1", "inputs": {"in": "node_1_inputTex"}, "outputs": {"color": "node_1_aux"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(
            live["node_5_out"],
            Lifetime { start: 0, end: 3 },
            "the first binding keeps both reads"
        );
        assert_eq!(
            live["node_7_out"],
            Lifetime { start: 2, end: 2 },
            "the later producer is never the alias target"
        );
        assert!(!live.contains_key("node_1_inputTex"));
        assert_eq!(live["node_1_aux"], Lifetime { start: 3, end: 3 });
    }

    #[test]
    fn a_slot_released_by_a_pass_is_not_reused_by_that_same_pass() {
        // A is released at the end of pass 1, after pass 1 allocated C, so C
        // needs a fresh slot; only pass 2's D may take A's slot back.
        let passes = vec![
            js!({"outputs": {"a": "A"}}),
            js!({"inputs": {"src": "A"}, "outputs": {"color": "C"}}),
            js!({"outputs": {"color": "D"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["A"], Lifetime { start: 0, end: 1 });
        assert_eq!(live["C"], Lifetime { start: 1, end: 1 });
        assert_eq!(
            allocations_json(&passes),
            r#"{"A":"phys_0","C":"phys_1","D":"phys_0"}"#
        );
    }

    #[test]
    fn slots_released_together_are_reused_in_release_order() {
        let passes = vec![
            js!({"nodeId": "node_0", "outputs": {"a": "node_0_out", "b": "node_0_aux"}}),
            js!({
                "nodeId": "node_1",
                "inputs": {"x": "node_0_out", "y": "node_0_aux"},
                "outputs": {"color": "node_1_out"}
            }),
            js!({
                "nodeId": "node_2",
                "inputs": {"x": "node_1_out"},
                "outputs": {"a": "node_2_a", "b": "node_2_b"}
            }),
        ];
        assert_eq!(
            allocations_json(&passes),
            r#"{"node_0_out":"phys_0","node_0_aux":"phys_1","node_1_out":"phys_2","node_2_a":"phys_0","node_2_b":"phys_1"}"#
        );
    }

    #[test]
    fn a_read_before_its_write_keeps_the_texture_live_until_the_last_read() {
        let passes = vec![
            js!({"nodeId": "node_1", "inputs": {"in": "node_1_inputTex"}, "outputs": {"color": "node_1_out"}}),
            js!({"nodeId": "node_5", "inputs": {"x": "node_1_inputTex"}, "outputs": {"color": "node_5_out"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["node_1_inputTex"], Lifetime { start: 0, end: 1 });
        assert_eq!(live["node_1_out"], Lifetime { start: 0, end: 0 });
        let allocated = allocate_resources(&passes).unwrap();
        assert_eq!(allocated.get("node_5_out"), allocated.get("node_1_out"));
    }

    #[test]
    fn rewriting_one_texture_keeps_a_single_lifetime_and_allocation() {
        let passes = vec![
            js!({"outputs": {"color": "T"}}),
            js!({"inputs": {"x": "T"}, "outputs": {"color": "T"}}),
            js!({"inputs": {"y": "T"}, "outputs": {"color": "U"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["T"], Lifetime { start: 0, end: 2 });
        assert_eq!(live["U"], Lifetime { start: 2, end: 2 });
        assert_eq!(allocations_json(&passes), r#"{"T":"phys_0","U":"phys_1"}"#);
    }

    #[test]
    fn the_first_pass_to_claim_an_alias_key_wins() {
        let passes = vec![
            js!({"nodeId": "node_0", "outputs": {"color": "node_0_out"}}),
            js!({"nodeId": "node_1", "inputs": {"in": "node_1_inputTex"}, "outputs": {"color": "node_1_out"}}),
            js!({"nodeId": "node_1", "inputs": {"in": "node_1_inputTex"}, "outputs": {"color": "node_1_out"}}),
            js!({"nodeId": "node_1", "inputs": {"in": "node_1_inputTex"}, "outputs": {"color": "node_1_out2"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert!(!live.contains_key("node_1_inputTex"));
        assert_eq!(live["node_0_out"], Lifetime { start: 0, end: 3 });
        let allocated = allocate_resources(&passes).unwrap();
        assert_eq!(allocated.get("node_1_out2"), allocated.get("node_1_out"));
        assert_ne!(allocated.get("node_1_out"), allocated.get("node_0_out"));
    }

    #[test]
    fn a_non_digit_node_output_closer_to_the_reader_is_skipped() {
        // node_abc_out sits between the qualifying producer and the reader; only
        // `node_<digits>_out` may serve as the alias target.
        let passes = vec![
            js!({"nodeId": "node_9", "outputs": {"color": "node_9_out"}}),
            js!({"nodeId": "node_0", "outputs": {"color": "node_abc_out"}}),
            js!({"nodeId": "node_1", "inputs": {"input": "node_1_inputTex"}, "outputs": {"color": "node_1_out"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        assert_eq!(live["node_abc_out"], Lifetime { start: 1, end: 1 });
        assert_eq!(live["node_9_out"], Lifetime { start: 0, end: 2 });
        assert!(!live.contains_key("node_1_inputTex"));
    }

    #[test]
    fn a_second_pass_cannot_rebind_an_already_claimed_alias_key() {
        // Both pass 0 and pass 2 read node_1_inputTex. Pass 0 has no upstream yet,
        // but aliases are resolved for the whole pipeline before liveness, so the
        // key binds node_0_out - the qualifying producer nearest before pass 2 -
        // and pass 0's use counts towards that lifetime. node_7_out is written
        // after the binding is made, so it is never the alias target.
        let passes = vec![
            js!({"nodeId": "node_1", "inputs": {"in": "node_1_inputTex"}, "outputs": {"color": "node_1_out"}}),
            js!({"nodeId": "node_0", "outputs": {"color": "node_0_out"}}),
            js!({"nodeId": "node_1", "inputs": {"in": "node_1_inputTex"}, "outputs": {"color": "node_1_aux"}}),
            js!({"nodeId": "node_7", "outputs": {"color": "node_7_out"}}),
            js!({"nodeId": "node_2", "inputs": {"x": "node_0_out", "y": "node_7_out"}, "outputs": {"color": "node_2_out"}}),
        ];
        let live = analyze_liveness(&passes).unwrap();
        // Live from pass 0 (the earlier read) through pass 4 (the last user).
        assert_eq!(live["node_0_out"], Lifetime { start: 0, end: 4 });
        assert_eq!(live["node_7_out"], Lifetime { start: 3, end: 4 });
        assert_eq!(live["node_2_out"], Lifetime { start: 4, end: 4 });
        assert!(!live.contains_key("node_1_inputTex"));

        // The aliased key is never allocated its own slot, and node_7_out keeps a
        // slot distinct from node_0_out even though both feed pass 4.
        let allocated = allocate_resources(&passes).unwrap();
        assert_eq!(allocated.get("node_0_out"), Some(&Value::from("phys_0")));
        assert_eq!(allocated.get("node_7_out"), Some(&Value::from("phys_1")));
        assert_eq!(allocated.get("node_2_out"), Some(&Value::from("phys_2")));
        assert_ne!(allocated.get("node_7_out"), allocated.get("node_0_out"));
    }
}
