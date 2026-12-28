//! Contract tests of `compileGraph` output binding: the eight global surfaces
//! `o0..o7` stay isolated from each other, and a chain saved into a `let` that
//! nothing consumes leaves the live output bindings untouched.

use super::*;

const HEAD: &str = "search synth, filter, mixer\nseed 7\n";

fn graph(src: &str) -> Value {
    compile_graph(src, &Registry::with_catalog(), &CompileOptions::default())
        .unwrap_or_else(|err| panic!("compile failed for:\n{src}\n{err}"))
}

/// `(program, inputs, outputs)` of every pass, in execution order.
fn shapes(g: &Value) -> Vec<String> {
    g.get("passes")
        .as_array()
        .unwrap_or_else(|| panic!("graph has no passes: {g:?}"))
        .iter()
        .map(|p| {
            format!(
                "{}|{}|{}",
                p.get("program").to_json().unwrap_or_default(),
                p.get("inputs").to_json().unwrap_or_default(),
                p.get("outputs").to_json().unwrap_or_default()
            )
        })
        .collect()
}

/// The blits writing each `global_oN`, as `(src, target)` pairs in order.
fn write_blits(passes: &[Value]) -> Vec<(String, String)> {
    passes
        .iter()
        .filter(|p| p.get("program").as_str() == Some("blit"))
        .map(|p| {
            (
                p.get("inputs").get("src").as_str().unwrap_or("").to_owned(),
                p.get("outputs")
                    .get("color")
                    .as_str()
                    .unwrap_or("")
                    .to_owned(),
            )
        })
        .filter(|(_, target)| target.starts_with("global_o"))
        .collect()
}

#[test]
fn eight_distinct_writes_bind_eight_isolated_surfaces() {
    let mut src = String::from(HEAD);
    for i in 0..8 {
        src.push_str(&format!("noise(seed: {}).blur().write(o{i})\n", 10 + i));
    }
    // A later chain reads o7 and writes o0: neither surface may be rebound.
    src.push_str("noise(seed: 99).blendMode(blendTex: read(o7)).write(o0)\nrender(o1)\n");

    let g = graph(&src);
    let passes = g.get("passes").as_array().expect("passes").clone();
    let blits = write_blits(&passes);

    // Eight chain writes plus the final o0 write.
    assert_eq!(blits.len(), 9, "expected 9 output blits, got: {blits:?}");
    for (i, (src_tex, target)) in blits[..8].iter().enumerate() {
        assert_eq!(target, &format!("global_o{i}"), "write order changed");
        assert_ne!(
            src_tex, target,
            "the blit for {target} reads the surface it writes"
        );
    }
    // The eight chain tails are distinct textures: no channel feeds another.
    let tails: std::collections::HashSet<&String> = blits[..8].iter().map(|(s, _)| s).collect();
    assert_eq!(tails.len(), 8, "output tails collide: {blits:?}");

    // Reading o7 binds the surface; it does not redirect o7's own write.
    let consumer = passes
        .iter()
        .find(|p| p.get("effectKey").as_str() == Some("mixer.blendMode"))
        .expect("the blend pass is present");
    assert_eq!(
        consumer.get("inputs").get("tex").as_str(),
        Some("global_o7")
    );
    let base = consumer.get("inputs").get("inputTex").as_str();
    assert!(
        base.is_some() && base != Some("global_o7"),
        "the consumer blends o7 onto itself: {base:?}"
    );
    assert_eq!(
        blits[7],
        ("node_22_out".to_owned(), "global_o7".to_owned()),
        "the o7 write was rebound by the later read"
    );
    assert_eq!(blits[8].1, "global_o0", "the last write does not target o0");
    assert_ne!(
        blits[8].0, blits[0].0,
        "the second o0 write reuses the first chain's tail"
    );

    // render(o1) selects o1 even though o0 holds the newest pixels, and the
    // pooled allocations never alias a global surface.
    assert_eq!(g.get("renderSurface").as_str(), Some("o1"));
    for (tex, phys) in js_entries(g.get("allocations")) {
        let phys = phys.as_str().unwrap_or("");
        assert!(
            phys.starts_with("phys_"),
            "allocation of {tex} is {phys}, not a physical texture"
        );
    }
}

#[test]
fn unused_saved_chain_leaves_live_output_bindings_intact() {
    let with_saved = format!(
        "{HEAD}let a = noise(seed: 3).blur()\nnoise(seed: 9).blur().write(o0)\nrender(o0)\n"
    );
    let without = format!("{HEAD}noise(seed: 9).blur().write(o0)\nrender(o0)\n");

    let a = graph(&with_saved);
    let b = graph(&without);

    // The unused chain contributes nothing to the pass list.
    assert_eq!(
        shapes(&a),
        shapes(&b),
        "the unused saved chain changed the graph"
    );
    assert_eq!(
        shapes(&a).len(),
        4,
        "unexpected pass count: {:?}",
        shapes(&a)
    );

    // Its generator's seed never reaches a live pass; the live chain keeps 9.
    let seeds: Vec<f64> = a
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .map(|p| {
            p.get("uniforms")
                .get("seed")
                .as_f64()
                .expect("noise pass has a seed uniform")
        })
        .collect();
    assert_eq!(seeds, vec![9.0], "live generator seed changed");

    // The same declaration, when read, does reach the graph: without that the
    // pass-list comparison above would hold for a program that dropped it.
    let consumed = format!(
        "{HEAD}let a = noise(seed: 3).blur()\nnoise(seed: 9).blendMode(blendTex: a).write(o0)\nrender(o0)\n"
    );
    let c = graph(&consumed);
    let consumed_seeds: Vec<f64> = c
        .get("passes")
        .as_array()
        .expect("passes")
        .iter()
        .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
        .filter_map(|p| p.get("uniforms").get("seed").as_f64())
        .collect();
    assert_eq!(
        consumed_seeds,
        vec![9.0, 3.0],
        "a consumed saved chain contributes no generator"
    );
    assert_eq!(
        shapes(&c).len(),
        6,
        "unexpected consumed-saved-chain pass count: {:?}",
        shapes(&c)
    );
    assert_ne!(shapes(&c), shapes(&a), "saved-chain use is invisible");

    // Live bindings, pooling and the render surface agree with the program
    // that has no saved chain at all.
    assert_eq!(
        a.get("allocations").to_json(),
        b.get("allocations").to_json(),
        "allocations differ with an unused saved chain"
    );
    assert_eq!(a.get("renderSurface"), b.get("renderSurface"));
    assert_eq!(a.get("renderSurface").as_str(), Some("o0"));

    let passes = a.get("passes").as_array().expect("passes");
    assert_eq!(
        write_blits(passes),
        vec![("node_1_out".to_owned(), "global_o0".to_owned())],
        "live write bindings changed"
    );

    // Liveness reallocates exactly what the graph allocated, and no pooled
    // texture is placed on a global output surface.
    let pooled = crate::resources::allocate_resources(passes).expect("liveness allocates");
    for (tex, phys) in js_entries(a.get("allocations")) {
        assert_eq!(
            pooled.get(&tex).map(|v| v.to_json()),
            Some(phys.to_json()),
            "liveness allocation of {tex} disagrees with the graph"
        );
    }
    for (tex, phys) in js_entries(&Value::Object(pooled)) {
        assert!(
            !phys.as_str().unwrap_or("").starts_with("global_"),
            "{tex} was pooled onto the output surface {}",
            phys.as_str().unwrap_or("")
        );
    }
}

/// One `write(oN)` per surface `o0..o7`, in order: each surface receives
/// exactly one blit, each blit reads a texture that is not its own target, and
/// the eight sources are distinct, so no channel is fed by another.
#[test]
fn multi_output_isolation_binds_each_surface_once_from_a_distinct_tail() {
    let mut src = String::from(HEAD);
    for i in 0..8 {
        src.push_str(&format!("noise(seed: {}).blur().write(o{i})\n", 20 + i));
    }
    src.push_str("render(o3)\n");

    let g = graph(&src);
    let passes = g.get("passes").as_array().expect("passes").clone();
    let blits = write_blits(&passes);
    assert_eq!(blits.len(), 8, "expected 8 output blits, got {blits:?}");
    for (i, (src_tex, target)) in blits.iter().enumerate() {
        assert_eq!(
            target,
            &format!("global_o{i}"),
            "write {i} targets {target}"
        );
        assert_ne!(src_tex, target, "{target} is blitted onto itself");
    }
    let tails: std::collections::HashSet<&String> = blits.iter().map(|(s, _)| s).collect();
    assert_eq!(tails.len(), 8, "output tails collide: {blits:?}");
    for (tex, phys) in js_entries(g.get("allocations")) {
        let phys = phys.as_str().unwrap_or("");
        assert!(phys.starts_with("phys_"), "{tex} -> {phys} is not pooled");
    }
    assert_eq!(g.get("renderSurface").as_str(), Some("o3"));
}

/// Out-of-order writes plus a `read(o7)` must not redirect any other channel:
/// the surfaces stay one blit each, the reader is bound to `o7`, and the
/// presented surface follows `render`, not the newest write.
#[test]
fn multi_output_isolation_holds_with_out_of_order_writes_and_reads() {
    let src = format!(
        "{HEAD}noise(seed: 41).blur().write(o7)\n\
         noise(seed: 42).blur().write(o2)\n\
         noise(seed: 43).blendMode(blendTex: read(o7)).write(o5)\n\
         render(o7)\n"
    );
    let g = graph(&src);
    let passes = g.get("passes").as_array().expect("passes").clone();
    let blits = write_blits(&passes);
    assert_eq!(blits.len(), 3, "expected 3 output blits, got {blits:?}");
    assert_eq!(
        blits.iter().map(|(_, t)| t.as_str()).collect::<Vec<_>>(),
        vec!["global_o7", "global_o2", "global_o5"],
        "write targets changed: {blits:?}"
    );

    let consumer = passes
        .iter()
        .find(|p| p.get("effectKey").as_str() == Some("mixer.blendMode"))
        .expect("the blend pass is present");
    assert_eq!(
        consumer.get("inputs").get("tex").as_str(),
        Some("global_o7"),
        "the reader is not bound to o7"
    );
    let base = consumer.get("inputs").get("inputTex").as_str();
    assert!(
        base.is_some() && base != Some("global_o2") && base != Some("global_o5"),
        "the blend chain reuses another channel's surface: {base:?}"
    );

    // The chain that writes o5 reads o7; neither write is rebound by the read.
    let o5_src = blits[2].0.as_str();
    assert_ne!(o5_src, "global_o5", "the o5 blit reads its own target");
    assert_ne!(o5_src, "global_o7", "the o5 blit reads the o7 surface");
    assert_ne!(blits[0].0, blits[2].0, "o7 and o5 share one tail");
    assert_eq!(g.get("renderSurface").as_str(), Some("o7"));
    for (tex, phys) in js_entries(g.get("allocations")) {
        let phys = phys.as_str().unwrap_or("");
        assert!(phys.starts_with("phys_"), "{tex} -> {phys} is not pooled");
    }
}

/// An unused saved chain carrying an earlier value leaves every live write
/// binding byte-identical to the same program without it; the same
/// declaration, once consumed, does reach the graph.
#[test]
fn multi_output_isolation_unused_saved_chain_keeps_every_live_output() {
    let body = "noise(seed: 51).blur().write(o0)\n\
                noise(seed: 52).blur().write(o1)\nrender(o1)\n";
    let live = format!("{HEAD}{body}");
    let saved = format!("{HEAD}let old = noise(seed: 9).blur()\n{body}");
    let consumed = format!(
        "{HEAD}let old = noise(seed: 9).blur()\n\
         noise(seed: 51).blendMode(blendTex: old).write(o0)\n\
         noise(seed: 52).blur().write(o1)\nrender(o1)\n"
    );

    let a = graph(&live);
    let b = graph(&saved);
    assert_eq!(
        shapes(&b),
        shapes(&a),
        "the unused saved chain changed the graph"
    );
    assert_eq!(
        write_blits(b.get("passes").as_array().expect("passes")),
        write_blits(a.get("passes").as_array().expect("passes")),
        "live write bindings changed"
    );
    assert_eq!(
        b.get("allocations").to_json(),
        a.get("allocations").to_json(),
        "allocations changed"
    );
    assert_eq!(b.get("renderSurface").as_str(), Some("o1"));

    let seeds = |g: &Value| -> Vec<f64> {
        g.get("passes")
            .as_array()
            .expect("passes")
            .iter()
            .filter(|p| p.get("effectKey").as_str() == Some("synth.noise"))
            .filter_map(|p| p.get("uniforms").get("seed").as_f64())
            .collect()
    };
    assert_eq!(seeds(&a), vec![51.0, 52.0], "live generator seeds changed");
    assert_eq!(
        seeds(&b),
        vec![51.0, 52.0],
        "the unused chain's earlier value reached a live pass"
    );

    // The earlier value does reach the graph when the chain is consumed.
    // Emission order inside one chain (receiver before its blend operand) is
    // not part of the isolation contract; membership is.
    let c = graph(&consumed);
    let mut c_seeds = seeds(&c);
    c_seeds.sort_by(f64::total_cmp);
    assert_eq!(
        c_seeds,
        vec![9.0, 51.0, 52.0],
        "a consumed chain is dropped"
    );
    let c_blits = write_blits(c.get("passes").as_array().expect("passes"));
    assert_eq!(
        c_blits.iter().map(|(_, t)| t.as_str()).collect::<Vec<_>>(),
        vec!["global_o0", "global_o1"],
        "consumed-saved-chain write targets changed: {c_blits:?}"
    );
    assert_ne!(
        c_blits[0].0, "global_o0",
        "the o0 blit reads its own target"
    );
    assert_ne!(
        c_blits[0].0, "global_o1",
        "the o0 blit reads the o1 surface"
    );
    assert_ne!(c_blits[0].0, c_blits[1].0, "o0 and o1 share one tail");
    assert_eq!(c.get("renderSurface").as_str(), Some("o1"));
}
