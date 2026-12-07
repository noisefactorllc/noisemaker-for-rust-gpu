use noisemaker_dsl::migration::{
    ALIAS_EOL_DATE, MIGRATION_ENTRIES, MIGRATION_REVISION, draw_key_effect_name,
    draw_key_param_name, moved_effect_target, renamed_input_aliases_for, revision_of,
};
use noisemaker_dsl::validator::aliases::ALIAS_EOL_DATE as VALIDATOR_ALIAS_EOL_DATE;
use noisemaker_dsl::{Registry, Value, compile};

#[test]
fn migration_entries_and_draw_keys_match_reference() {
    assert_eq!(MIGRATION_ENTRIES.len(), 55);
    assert_eq!(revision_of(MIGRATION_ENTRIES), MIGRATION_REVISION);
    assert_eq!(MIGRATION_REVISION, 5);
    assert_eq!(ALIAS_EOL_DATE, "2028-06-01");
    assert_eq!(VALIDATOR_ALIAS_EOL_DATE, "2028-06-01");

    // Moved effects resolve back to their original op name for seeded draws.
    assert_eq!(
        draw_key_effect_name("filter.cellRefract"),
        "classicNoisedeck.cellRefract"
    );
    assert_eq!(
        draw_key_effect_name("mixer.coalesce"),
        "classicNoisedeck.coalesce"
    );
    assert_eq!(
        draw_key_effect_name("mixer.composite"),
        "classicNoisedeck.composite"
    );
    assert_eq!(
        draw_key_effect_name("filter.kaleido"),
        "classicNoisedeck.kaleido"
    );
    assert_eq!(
        draw_key_effect_name("filter.refract"),
        "classicNoisedeck.refract"
    );
    assert_eq!(draw_key_effect_name("synth.noise"), "synth.noise");

    // Forward lookup for moved effects.
    assert_eq!(
        moved_effect_target("classicNoisedeck.coalesce"),
        Some("mixer.coalesce")
    );
    assert_eq!(moved_effect_target("synth.noise"), None);

    // Renamed inputs resolve back to their original param name for seeded draws.
    assert_eq!(draw_key_param_name("mixer.coalesce", "blendTex"), "tex");
    assert_eq!(draw_key_param_name("mixer.blendMode", "blendTex"), "tex");
    assert_eq!(
        draw_key_param_name("mixer.distortion", "displacementTex"),
        "tex"
    );
    assert_eq!(draw_key_param_name("mixer.focusBlur", "depthTex"), "tex");
    assert_eq!(draw_key_param_name("mixer.mashup", "baseTex"), "source");
    assert_eq!(
        draw_key_param_name("mixer.mashup", "layer3Tex"),
        "layer3_tex"
    );
    assert_eq!(
        draw_key_param_name("render.pointsBillboardRender", "spriteTex"),
        "tex"
    );
    assert_eq!(draw_key_param_name("synth.navierStokes", "forceTex"), "tex");
    assert_eq!(draw_key_param_name("synth.remap", "zone7Tex"), "zone7_tex");
    assert_eq!(
        draw_key_param_name("synth3d.cellularAutomata3d", "seedVol"),
        "source"
    );
    assert_eq!(
        draw_key_param_name("synth3d.cellularAutomata3d", "seedGeo"),
        "geoSource"
    );
    assert_eq!(
        draw_key_param_name("filter.lighting", "heightTex"),
        "heightMap"
    );

    let mashup_aliases = renamed_input_aliases_for("mixer.mashup");
    assert_eq!(mashup_aliases.len(), 9);
    assert!(mashup_aliases.contains(&("source", "baseTex")));
    assert!(mashup_aliases.contains(&("layer0_tex", "layer0Tex")));
}

#[test]
fn validator_resolves_param_aliases_with_2028_eol_and_canonical_precedence() {
    let mut reg = Registry::with_catalog();
    let spec = Value::from_json(
        r#"{
            "name": "blendDemo",
            "args": [
                { "name": "blendTex", "type": "surface", "default": "none" }
            ]
        }"#,
    )
    .unwrap();
    reg.register_op("mixer.blendDemo", spec);
    reg.register_param_aliases(
        "mixer.blendDemo",
        vec![("tex".to_owned(), "blendTex".to_owned())],
    );

    // Using deprecated alias emits S007 with 2028-06-01 and maps to blendTex.
    let compiled = compile(
        "search synth, mixer\nnoise().write(o1)\nnoise().blendDemo(tex: o1).write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let diags = compiled.get("diagnostics").as_array().unwrap();
    assert!(
        diags.iter().any(|d| {
            d.get("code").as_str() == Some("S007")
                && d.get("message")
                    .as_str()
                    .is_some_and(|m| m.contains("2028-06-01") && m.contains("blendTex"))
        }),
        "expected S007 warning citing 2028-06-01, got: {diags:?}"
    );
    let step = &compiled.get("plans").as_array().unwrap()[1]
        .get("chain")
        .as_array()
        .unwrap()[1];
    assert_eq!(
        step.get("args").get("blendTex").get("name").as_str(),
        Some("o1")
    );

    // When both alias and canonical name are supplied, canonical name wins.
    let compiled_both = compile(
        "search synth, mixer\nnoise().write(o1)\nnoise().write(o2)\nnoise().blendDemo(tex: o1, blendTex: o2).write(o0)\nrender(o0)\n",
        &reg,
    )
    .unwrap();
    let step_both = &compiled_both.get("plans").as_array().unwrap()[2]
        .get("chain")
        .as_array()
        .unwrap()[1];
    assert_eq!(
        step_both.get("args").get("blendTex").get("name").as_str(),
        Some("o2")
    );
}
