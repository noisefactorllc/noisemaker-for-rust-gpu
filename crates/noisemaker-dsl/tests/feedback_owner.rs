//! A `feedback` step's history surface must be owned by the step's `_id:` label,
//! so `noise().feedback(_id: "hero").write(o0)` reads the same labelled history
//! it writes back after another chain is inserted before it (which shifts step
//! indices and node ids) and alongside a second feedback labelled `other`.
//!
//! Asserted on the compiled graph's real `selfTex` input binding and the
//! writeback pass output, not on the `element_state_key` string.

use noisemaker_dsl::Registry;
use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::expander::element_state_key;

/// One feedback step plus a trailing render.
fn source(label: &str, prefix: &str) -> String {
    format!(
        "search synth, filter\n\
         {prefix}noise(seed: 3).feedback(_id: \"{label}\").write(o0)\n\
         render(o0)\n"
    )
}

/// The `selfTex` input and the writeback output of the node labelled `label`.
/// The first is what the step reads, the second the surface its history pass
/// writes, so equal values mean read and write name one resource.
fn surfaces(src: &str, label: &str) -> (String, String) {
    let registry = Registry::with_catalog();
    let graph = compile_graph(src, &registry, &CompileOptions::default())
        .expect("the feedback graph compiles");
    let passes = graph
        .get("passes")
        .as_array()
        .expect("the compiled graph has passes");
    let key = element_state_key(label, "filter.feedback");
    let owned: Vec<_> = passes
        .iter()
        .filter(|pass| pass.get("stateId").as_str() == Some(key.as_str()))
        .collect();
    assert_eq!(
        owned.len(),
        2,
        "{label} owns a main pass and a history pass"
    );
    let main = owned
        .iter()
        .find(|pass| pass.get("name").as_str() == Some("main"))
        .expect("the feedback step's main pass");
    let history = owned
        .iter()
        .find(|pass| pass.get("name").as_str() == Some("feedback"))
        .expect("the feedback step's history pass");
    let read = main
        .get("inputs")
        .get("selfTex")
        .as_str()
        .expect("the main pass binds a selfTex input")
        .to_owned();
    let written = history
        .get("outputs")
        .get("fragColor")
        .as_str()
        .expect("the history pass writes its fragColor")
        .to_owned();
    (read, written)
}

#[test]
fn feedback_owner() {
    let (read, written) = surfaces(&source("hero", ""), "hero");
    assert_eq!(
        read, written,
        "the hero step must read back the history it writes"
    );
    assert_eq!(
        read, "id_hero@filter.feedback__selfTex",
        "the hero history surface is named by its label"
    );

    // A second feedback labelled `other` keeps its own history.
    let two = "search synth, filter\n\
               noise(seed: 3).feedback(_id: \"hero\").write(o0)\n\
               noise(seed: 4).feedback(_id: \"other\").write(o1)\n\
               render(o0)\n";
    let (hero_read, hero_written) = surfaces(two, "hero");
    let (other_read, other_written) = surfaces(two, "other");
    assert_eq!(hero_read, hero_written, "hero still writes what it reads");
    assert_eq!(other_read, other_written, "other writes what it reads");
    assert_ne!(
        hero_read, other_read,
        "two labelled feedbacks must not share one history surface"
    );
    assert_eq!(
        other_read, "id_other@filter.feedback__selfTex",
        "other's history surface is named by its label"
    );
    assert_eq!(
        hero_read, "id_hero@filter.feedback__selfTex",
        "hero keeps its exact surface beside other"
    );
    assert_eq!(
        hero_read, read,
        "adding a second feedback must not move hero's history"
    );

    // Inserting an unrelated chain earlier shifts indices and node ids; the
    // labelled history must not move with them.
    let inserted = source("hero", "noise(seed: 9).write(o1)\n");
    let (shifted_read, shifted_written) = surfaces(&inserted, "hero");
    assert_eq!(
        shifted_read, shifted_written,
        "the shifted step still round-trips"
    );
    assert_eq!(
        shifted_read, read,
        "inserting an earlier chain must not move hero's history surface"
    );

    // Reverse order: `other` on o2 is inserted before hero. Both labelled
    // histories must stay where they were, only their step indices shift.
    let reverse = "search synth, filter\n\
                   noise(seed: 4).feedback(_id: \"other\").write(o2)\n\
                   noise(seed: 3).feedback(_id: \"hero\").write(o0)\n\
                   render(o0)\n";
    let (rev_hero_read, rev_hero_written) = surfaces(reverse, "hero");
    let (rev_other_read, rev_other_written) = surfaces(reverse, "other");
    assert_eq!(
        rev_hero_read, rev_hero_written,
        "hero still writes what it reads when other is inserted first"
    );
    assert_eq!(
        rev_other_read, rev_other_written,
        "other still writes what it reads when inserted before hero"
    );
    assert_eq!(
        rev_hero_read, "id_hero@filter.feedback__selfTex",
        "hero's history surface must not move when other precedes it"
    );
    assert_eq!(
        rev_other_read, "id_other@filter.feedback__selfTex",
        "other's history surface is still named by its label"
    );
    assert_eq!(
        (rev_hero_read, rev_other_read),
        (read, other_read),
        "reversing the chains must not rename or swap either history surface"
    );
}
