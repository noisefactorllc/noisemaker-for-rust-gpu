//! Focused checks on the 2.x multi-output `clear` contract.
//!
//! In 2.x `clear` is a per-pass flag inside an effect definition (the
//! `wormhole` effect clears its own `*_wormhole_accum` scratch texture before
//! depositing), never a chain operator. Compiling a graph that clears one
//! output surface must therefore keep that clearing confined to the chain that
//! owns it: sibling chains writing `o0..o7` keep their own pass, texture and
//! write blit, a chain nothing renders still emits whole, and a chain feeding a
//! cleared surface is not reordered or dropped.

use crate::Registry;
use crate::compiler::{CompileOptions, compile_graph};
use crate::value::Value;
use std::collections::BTreeSet;

fn graph(src: &str) -> Value {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("graph compiles: {e}\n{src}"))
}

fn passes(g: &Value) -> Vec<Value> {
    g.get("passes").as_array().cloned().unwrap_or_default()
}

fn id(pass: &Value) -> &str {
    pass.get("id").as_str().unwrap_or_default()
}

fn program(pass: &Value) -> &str {
    pass.get("program").as_str().unwrap_or_default()
}

fn input(pass: &Value, key: &str) -> Option<String> {
    pass.get("inputs").get(key).as_str().map(str::to_owned)
}

fn output(pass: &Value, key: &str) -> Option<String> {
    pass.get("outputs").get(key).as_str().map(str::to_owned)
}

/// Final write surface of a write blit (`global_oN`), if this is one.
fn blit_target(pass: &Value) -> Option<String> {
    (program(pass) == "blit")
        .then(|| output(pass, "color"))
        .flatten()
}

fn blit_src(pass: &Value) -> String {
    input(pass, "src").unwrap_or_default()
}

/// Cleared scratch texture of a `*_clear` pass.
fn clear_target(pass: &Value) -> String {
    output(pass, "fragColor").unwrap_or_default()
}

/// Chain prefix of a pass: `node_1_pass_0` and `node_1_clear` -> `node_1`.
fn chain(pass: &Value) -> String {
    id(pass).split('_').take(2).collect::<Vec<_>>().join("_")
}

fn clears(g: &Value) -> Vec<Value> {
    passes(g)
        .into_iter()
        .filter(|p| program(p).ends_with("_clear"))
        .collect()
}

fn textures(g: &Value) -> String {
    g.get("textures").to_json().unwrap_or_default()
}

/// `clear(o0)`: the clearing chain keeps its surface, `o2`/`o3` stay put.
#[test]
fn multi_output_clear_leaves_sibling_surfaces_untouched() {
    let g = graph(
        "search synth, filter\n\n\
         noise(seed: 51).wormhole(kink: 0.4).write(o0)\n\
         read(o0).blur(radiusX: 3).write(o1)\n\
         noise(seed: 12).write(o2)\n\
         read(o2).blur(radiusX: 5).write(o3)\n\
         render(o1)\n",
    );

    let clears = clears(&g);
    assert_eq!(
        clears.len(),
        1,
        "exactly one clearing pass, for the wormhole chain"
    );
    let scratch = clear_target(&clears[0]);
    let owner = chain(&clears[0]);
    assert_eq!(scratch, format!("{owner}_wormhole_accum"));

    // Every chain keeps its own write surface, in source order.
    let targets: Vec<String> = passes(&g).iter().filter_map(blit_target).collect();
    assert_eq!(
        targets,
        vec!["global_o0", "global_o1", "global_o2", "global_o3"],
        "no write blit reordered or dropped"
    );

    // No two chains write the same texture: nothing was merged or starved.
    let srcs: Vec<String> = passes(&g)
        .iter()
        .filter(|p| blit_target(p).is_some())
        .map(blit_src)
        .collect();
    let unique: BTreeSet<&String> = srcs.iter().collect();
    assert_eq!(
        unique.len(),
        srcs.len(),
        "distinct blit sources, got {srcs:?}"
    );

    // The cleared scratch is written only inside its own chain and is never
    // promoted to an output surface.
    let tex = textures(&g);
    let all = passes(&g);
    for pass in &all {
        if output(pass, "fragColor").as_deref() == Some(scratch.as_str()) {
            assert_eq!(chain(pass), owner, "{} writes foreign scratch", id(pass));
        }
    }
    assert!(
        !srcs.contains(&scratch),
        "scratch {scratch} became a blit source"
    );
    assert!(tex.contains(&scratch), "scratch allocated: {tex}");
    assert!(!srcs.is_empty());
    for src in &srcs {
        assert!(tex.contains(src.as_str()), "{src} not allocated");
    }
}

/// A chain no `render` consumes is still emitted whole beside a cleared one.
#[test]
fn multi_output_clear_keeps_unconsumed_chain_whole() {
    let g = graph(
        "search synth, filter\n\n\
         noise(seed: 51).wormhole(kink: 0.4).write(o0)\n\
         read(o0).blur(radiusX: 2).write(o1)\n\
         noise(seed: 77).write(o5)\n\
         render(o1)\n",
    );

    let all = passes(&g);
    let to_o5: Vec<&Value> = all
        .iter()
        .filter(|p| blit_target(p).as_deref() == Some("global_o5"))
        .collect();
    assert_eq!(to_o5.len(), 1, "the o5 chain keeps its single write blit");
    let src = blit_src(to_o5[0]);
    assert!(textures(&g).contains(&src), "o5 texture {src} allocated");

    let producers: Vec<&Value> = all
        .iter()
        .filter(|p| output(p, "fragColor").as_deref() == Some(src.as_str()))
        .collect();
    assert_eq!(producers.len(), 1, "o5 blit source has one producer");

    // The cleared chain contributes clear + deposit + blend + its write blit.
    let clears = clears(&g);
    assert_eq!(clears.len(), 1);
    let owner = chain(&clears[0]);
    let steps: Vec<String> = all
        .iter()
        .filter(|p| chain(p) == owner && program(p) != "blit")
        .map(|p| program(p).to_owned())
        .collect();
    assert_eq!(
        steps,
        vec![
            format!("{owner}_clear"),
            format!("{owner}_deposit"),
            format!("{owner}_blend"),
        ]
    );
    let blits_in_chain: Vec<&Value> = all
        .iter()
        .filter(|p| blit_target(p).is_some() && blit_src(p) == format!("{owner}_out"))
        .collect();
    assert_eq!(blits_in_chain.len(), 1, "the cleared chain keeps its blit");
}

/// Two clearing chains keep distinct scratch and distinct surfaces.
#[test]
fn multi_output_clear_two_cleared_surfaces_stay_separate() {
    let g = graph(
        "search synth, filter\n\n\
         noise(seed: 51).wormhole(kink: 0.4).write(o0)\n\
         read(o0).blur(radiusX: 2).write(o1)\n\
         noise(seed: 52).wormhole(kink: 1.2).write(o6)\n\
         read(o6).blur(radiusX: 4).write(o7)\n\
         render(o7)\n",
    );

    let clears = clears(&g);
    assert_eq!(clears.len(), 2, "one clearing pass per wormhole chain");
    let owners: Vec<String> = clears.iter().map(chain).collect();
    assert_ne!(owners[0], owners[1], "clearing chains differ: {owners:?}");
    let scratch: Vec<String> = clears.iter().map(clear_target).collect();
    assert_ne!(
        scratch[0], scratch[1],
        "each clearing pass owns its own scratch"
    );

    let all = passes(&g);
    for (owner, tex) in owners.iter().zip(&scratch) {
        assert_eq!(tex, &format!("{owner}_wormhole_accum"));
        for pass in &all {
            if output(pass, "fragColor").as_deref() == Some(tex.as_str()) {
                assert_eq!(&chain(pass), owner, "{} crosses chains", id(pass));
            }
        }
    }

    let targets: Vec<String> = passes(&g).iter().filter_map(blit_target).collect();
    assert_eq!(
        targets,
        vec!["global_o0", "global_o1", "global_o6", "global_o7"]
    );

    let srcs: Vec<String> = passes(&g)
        .iter()
        .filter(|p| blit_target(p).is_some())
        .map(blit_src)
        .collect();
    let unique: BTreeSet<&String> = srcs.iter().collect();
    assert_eq!(
        unique.len(),
        srcs.len(),
        "distinct blit sources, got {srcs:?}"
    );
    for src in &srcs {
        assert!(!scratch.contains(src), "{src} is a cleared scratch");
        assert!(textures(&g).contains(src.as_str()), "{src} not allocated");
    }
}
