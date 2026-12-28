//! Focused offline checks for the 2.x feedback/`read(oN)` surface model:
//! `read(oN)` must bind exactly the named surface as its chain input, a
//! self-read (`read(oN) ... .write(oN)`) must keep the read strictly before the
//! write of the same surface, and cross-surface chains over `o0`..`o7` plus
//! feedback keys (`node__selfTex`, `id_<label>@<op>__selfTex`) must not be
//! rebound or collide.

use crate::Registry;
use crate::compiler::{CompileOptions, compile_graph};
use crate::value::Value;

fn graph(src: &str) -> Value {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("graph compiles: {e}\n{src}"))
}

fn passes(g: &Value) -> Vec<Value> {
    g.get("passes").as_array().cloned().unwrap_or_default()
}

fn input(pass: &Value, key: &str) -> Option<String> {
    pass.get("inputs").get(key).as_str().map(str::to_owned)
}

fn output(pass: &Value, key: &str) -> Option<String> {
    pass.get("outputs").get(key).as_str().map(str::to_owned)
}

/// `(source texture, target surface)` of every write/render blit, in order.
fn blits(g: &Value) -> Vec<(String, String)> {
    passes(g)
        .iter()
        .filter(|p| p.get("program").as_str() == Some("blit"))
        .filter_map(|p| Some((input(p, "src")?, output(p, "color")?)))
        .collect()
}

/// `node_N` for a pass id (`node_N_pass_M`, `node_N_write_blit`, ...).
fn step_prefix(pass: &Value) -> Option<String> {
    let id = pass.get("id").as_str()?;
    let rest = id.strip_prefix("node_")?;
    let (n, _) = rest.split_once('_')?;
    Some(format!("node_{n}"))
}

/// The first pass of every step, in order, as `(node prefix, pass)`.
fn first_step_passes(g: &Value) -> Vec<(String, Value)> {
    let mut out: Vec<(String, Value)> = Vec::new();
    for pass in passes(g) {
        let Some(prefix) = step_prefix(&pass) else {
            continue;
        };
        if out.iter().any(|(p, _)| p == &prefix) {
            continue;
        }
        out.push((prefix, pass));
    }
    out
}

/// Inputs of the first pass of each step for the given effect key.
fn step_inputs(g: &Value, key: &str, tex: &str) -> Vec<Option<String>> {
    first_step_passes(g)
        .iter()
        .filter(|(_, p)| p.get("effectKey").as_str() == Some(key))
        .map(|(_, p)| input(p, tex))
        .collect()
}

/// Every `fragColor` written by the passes of the step with `prefix`.
fn step_outputs(g: &Value, prefix: &str) -> Vec<String> {
    passes(g)
        .iter()
        .filter(|p| step_prefix(p).as_deref() == Some(prefix))
        .filter_map(|p| output(p, "fragColor"))
        .collect()
}

#[test]
fn feedback_read_self_write_keeps_read_before_write() {
    let g = graph(
        "search synth, filter\nnoise(seed: 3).write(o0)\n\
         read(o0).blur().write(o0)\nrender(o0)\n",
    );
    let ps = passes(&g);
    let blur_first = ps
        .iter()
        .position(|p| p.get("effectKey").as_str() == Some("filter.blur"))
        .expect("the blur pass exists");
    let rewrite = ps
        .iter()
        .rposition(|p| output(p, "color").as_deref() == Some("global_o0"))
        .expect("a write targets global_o0");
    assert!(
        blur_first < rewrite,
        "the self-read is consumed after its own write: read at {blur_first}, write at {rewrite}"
    );
    assert_eq!(
        input(&ps[blur_first], "inputTex").as_deref(),
        Some("global_o0"),
        "the self-read binds the named surface, not the reader's own output"
    );
    assert_eq!(
        output(&ps[rewrite], "color").as_deref(),
        Some("global_o0"),
        "the second write still targets o0"
    );
    // The write that precedes the read is not redirected either.
    let first = ps
        .iter()
        .position(|p| output(p, "color").as_deref() == Some("global_o0"))
        .expect("the producer write targets global_o0");
    assert!(first < blur_first, "the producer write precedes the read");
    assert_eq!(g.get("renderSurface").as_str(), Some("o0"));
}

#[test]
fn feedback_read_binds_only_the_named_output_surface() {
    for n in 0..8u32 {
        let m = (n + 1) % 8;
        let src = format!(
            "search synth, filter\nnoise(seed: 3).write(o{n})\n\
             noise(seed: 4).write(o{m})\nread(o{n}).blur().write(o{m})\nrender(o{m})\n"
        );
        let g = graph(&src);
        let reads = step_inputs(&g, "filter.blur", "inputTex");
        assert_eq!(
            reads,
            vec![Some(format!("global_o{n}"))],
            "read(o{n}) must bind global_o{n}, got {reads:?}"
        );
        let writes: Vec<String> = blits(&g).into_iter().map(|(_, target)| target).collect();
        assert_eq!(
            writes,
            vec![
                format!("global_o{n}"),
                format!("global_o{m}"),
                format!("global_o{m}"),
            ],
            "read(o{n}) must not rebind the o{n}/o{m} writes"
        );

        // The same holds when the read chain writes back to its own surface.
        let self_src = format!(
            "search synth, filter\nnoise(seed: 3).write(o{n})\n\
             read(o{n}).blur().write(o{n})\nrender(o{n})\n"
        );
        let g = graph(&self_src);
        assert_eq!(
            step_inputs(&g, "filter.blur", "inputTex"),
            vec![Some(format!("global_o{n}"))],
            "self read(o{n}) binds global_o{n}"
        );
        assert_eq!(
            blits(&g),
            vec![
                ("node_0_out".to_owned(), format!("global_o{n}")),
                ("node_3_out".to_owned(), format!("global_o{n}")),
            ],
            "self read/write o{n} keeps both writes and their order"
        );
        assert_eq!(g.get("renderSurface").as_str(), Some(&*format!("o{n}")));
    }
}

#[test]
fn feedback_read_chain_writes_keep_their_own_surfaces() {
    // A single read chain that writes twice must keep each write target, and
    // the read must bind the named surface rather than a later write target.
    let g = graph(
        "search synth, filter\nnoise(seed: 3).write(o7)\n\
         read(o7).blur().write(o7).write(o0)\nrender(o0)\n",
    );
    assert_eq!(
        step_inputs(&g, "filter.blur", "inputTex"),
        vec![Some("global_o7".to_owned())],
        "read(o7) binds o7 even though the chain also writes o0"
    );
    assert_eq!(
        blits(&g),
        vec![
            ("node_0_out".to_owned(), "global_o7".to_owned()),
            ("node_3_out".to_owned(), "global_o7".to_owned()),
            ("node_3_out".to_owned(), "global_o0".to_owned()),
        ],
        "the double write keeps o7 then o0"
    );
    assert_eq!(g.get("renderSurface").as_str(), Some("o0"));
}

#[test]
fn feedback_read_write_same_surface_passes_through_without_a_blit() {
    // `read(o3).write(o3)` re-writes the surface it just bound: the chain
    // input already is the target, so no copy blit may be emitted, and the
    // surface stays the chain input for whatever follows.
    let g = graph(
        "search synth, filter\nnoise(seed: 3).write(o3)\n\
         read(o3).write(o3)\nread(o3).blur().write(o2)\nrender(o2)\n",
    );
    assert_eq!(
        blits(&g),
        vec![
            ("node_0_out".to_owned(), "global_o3".to_owned()),
            ("node_5_out".to_owned(), "global_o2".to_owned()),
        ],
        "read(o3).write(o3) must not blit o3 onto itself"
    );
    assert_eq!(
        step_inputs(&g, "filter.blur", "inputTex"),
        vec![Some("global_o3".to_owned())],
        "the pass-through keeps o3 as the chain input"
    );
    assert_eq!(g.get("renderSurface").as_str(), Some("o2"));
}

#[test]
fn feedback_read_ahead_of_producer_keeps_named_surface() {
    // A read that appears before the write of its surface still binds that
    // surface and is not reordered onto the producer step.
    let g = graph(
        "search synth, filter\nread(o5).blur().write(o4)\n\
         noise(seed: 3).write(o5)\nrender(o4)\n",
    );
    assert_eq!(
        step_inputs(&g, "filter.blur", "inputTex"),
        vec![Some("global_o5".to_owned())],
        "the leading read(o5) binds global_o5, not its own write target o4"
    );
    assert_eq!(
        blits(&g),
        vec![
            ("node_1_out".to_owned(), "global_o4".to_owned()),
            ("node_3_out".to_owned(), "global_o5".to_owned()),
        ],
        "each write keeps its own surface in source order"
    );
}

#[test]
fn feedback_keys_survive_neighbouring_read_chains() {
    // Two labelled feedbacks keep their own keys while a read chain consumes
    // each surface; neither key leaks into a read chain or the other step.
    let g = graph(
        "search synth, filter\n\
         noise(seed: 3).feedback(_id: \"p\").write(o0)\n\
         noise(seed: 4).feedback(_id: \"q\").write(o1)\n\
         read(o0).blur().write(o2)\nread(o1).blur().write(o3)\nrender(o2)\n",
    );
    let self_tex: Vec<String> = passes(&g)
        .iter()
        .filter_map(|p| input(p, "selfTex"))
        .collect();
    assert_eq!(
        self_tex,
        vec![
            "id_p@filter.feedback__selfTex".to_owned(),
            "id_q@filter.feedback__selfTex".to_owned(),
        ],
        "each label keeps its own history key: {self_tex:?}"
    );
    let bases: Vec<String> = passes(&g)
        .iter()
        .filter(|p| input(p, "selfTex").is_some())
        .filter_map(|p| input(p, "inputTex"))
        .collect();
    assert_eq!(
        bases,
        vec!["node_0_out".to_owned(), "node_3_out".to_owned()],
        "a feedback step reads its own chain input, not the surface a read() binds"
    );
    assert_eq!(
        step_inputs(&g, "filter.blur", "inputTex"),
        vec![Some("global_o0".to_owned()), Some("global_o1".to_owned())],
        "read(o0)/read(o1) bind their own surfaces"
    );
    assert!(
        passes(&g)
            .iter()
            .filter(|p| p.get("effectKey").as_str() == Some("filter.blur"))
            .all(|p| input(p, "selfTex").is_none()),
        "a read() chain must not inherit a neighbouring feedback's history key"
    );
}

#[test]
fn node_local_state_keys_stay_node_scoped_across_read_chains() {
    // Node-local textures (`_selfTex`, `_blurTemp`, ...) are keyed by their
    // node, not by the chain that happens to hold them: a read chain must not
    // rename or idiomatically re-scope a neighbour's state, which would leave
    // an orphan texture and drop the real one.
    let g = graph(
        "search synth, filter\nnoise(seed: 3).blur().write(o0)\n\
         read(o0).feedback().blur().write(o1)\n\
         read(o1).feedback().blur().write(o2)\nrender(o2)\n",
    );
    let keys: Vec<String> = g
        .get("textures")
        .as_object()
        .map(|o| o.keys().cloned().collect())
        .unwrap_or_default();
    let mut chain_scoped: Vec<&String> = keys.iter().filter(|k| k.starts_with("chain_")).collect();
    chain_scoped.sort();
    assert!(
        chain_scoped.is_empty(),
        "node-local state must not be chain-scoped: {chain_scoped:?}"
    );
    let mut state: Vec<&String> = keys
        .iter()
        .filter(|k| k.ends_with("__selfTex") || k.ends_with("__blurTemp"))
        .collect();
    state.sort();
    assert_eq!(
        state,
        vec![
            "node_1__blurTemp",
            "node_4__selfTex",
            "node_5__blurTemp",
            "node_8__selfTex",
            "node_9__blurTemp",
        ],
        "every declared node-local texture is present exactly once, node-keyed"
    );
    // Each feedback main pass reads the key that its own step declares.
    for pass in passes(&g) {
        if let Some(key) = input(&pass, "selfTex") {
            assert!(
                keys.iter().any(|k| k == &key),
                "pass {:?} reads an undeclared history texture {key}",
                pass.get("id").as_str()
            );
        }
    }
}

#[test]
fn unlabelled_feedback_self_read_keeps_node_key() {
    // Reading the surface a feedback writes keeps each feedback's node-id key:
    // the producer and the reader of o0 must not share one history surface.
    let g = graph(
        "search synth, filter\nnoise(seed: 3).feedback().write(o0)\n\
         read(o0).feedback().blur().write(o1)\nrender(o1)\n",
    );
    // Only the main pass carries `selfTex`; the history pass writes it back.
    let plans: Vec<(String, String)> = passes(&g)
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("filter.feedback"))
        .filter(|p| p.get("name").as_str() == Some("main"))
        .filter_map(|p| Some((input(p, "selfTex")?, input(p, "inputTex")?)))
        .collect();
    assert_eq!(plans.len(), 2, "two feedback main passes: {plans:?}");
    let (first_key, first_in) = &plans[0];
    let (second_key, second_in) = &plans[1];
    assert_eq!(
        first_key, "node_1__selfTex",
        "the producer keys its history by node id"
    );
    assert_eq!(
        second_key, "node_4__selfTex",
        "the reader keys its own history by its own node id"
    );
    assert_ne!(
        first_key, second_key,
        "two unlabelled feedbacks never share a history key"
    );
    assert_eq!(first_in, "node_0_out", "the producer reads its chain input");
    assert_eq!(
        second_in, "global_o0",
        "the read(o0) chain reads the surface the first feedback wrote"
    );
    // Each feedback's history pass writes back the key its main pass reads;
    // the main pass writes the step output.
    assert_eq!(
        step_outputs(&g, "node_1"),
        vec!["node_1_out".to_owned(), first_key.clone()],
        "the producer's history pass writes its own key"
    );
    assert_eq!(
        step_outputs(&g, "node_4"),
        vec!["node_4_out".to_owned(), second_key.clone()],
        "the reader's history pass writes its own key"
    );
}
