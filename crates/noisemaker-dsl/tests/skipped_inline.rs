//! A skipped inline starter must be transparent to GPU image and volume
//! consumers: `...(_skip: true)` keeps whatever the lane already holds, so a
//! skipped `noise3d` after a surface generator still blits that image to `o0`,
//! and a skipped `noise3d` after `read3d` still renders the read `global_vol0`.
//! A non-skipped replacement keeps its old behavior: it clears the previous
//! incompatible input and the next renderer binds its own output — or, when a
//! surface step such as `solid` sits in between, binds the interface texture
//! that consumer declares rather than the replacement's volume (pre.27).

use noisemaker_dsl::expander::{ExpandOptions, expand};
use noisemaker_dsl::{Registry, Value, compile};

const HEAD: &str = "search synth, synth3d, mixer, render\n";

fn expand_src(src: &str) -> Value {
    let reg = Registry::with_catalog();
    let compiled = compile(src, &reg).expect("compile");
    expand(&compiled, &reg, &ExpandOptions::default())
        .expect("expand")
        .to_value()
}

fn passes(expanded: &Value) -> Vec<Value> {
    expanded
        .get("passes")
        .as_array()
        .cloned()
        .unwrap_or_default()
}

fn find<'a>(passes: &'a [Value], func: &str) -> &'a Value {
    passes
        .iter()
        .find(|pass| pass.get("effectFunc").as_str() == Some(func))
        .unwrap_or_else(|| panic!("no {func} pass"))
}

fn blits(passes: &[Value]) -> Vec<(String, String)> {
    passes
        .iter()
        .filter(|pass| pass.get("program").as_str() == Some("blit"))
        .map(|pass| {
            (
                pass.get("inputs")
                    .get("src")
                    .as_str()
                    .unwrap_or("")
                    .to_owned(),
                pass.get("outputs")
                    .get("color")
                    .as_str()
                    .unwrap_or("")
                    .to_owned(),
            )
        })
        .collect()
}

/// `noise().noise3d(volumeSize: x16, _skip: true).write(o0)`: the skipped 3d
/// starter emits nothing, so the incoming image still reaches `o0`.
#[test]
fn skipped_inline_volume_starter_keeps_incoming_image() {
    let src =
        format!("{HEAD}noise().noise3d(volumeSize: x16, _skip: true).write(o0)\nrender(o0)\n");
    let expanded = expand_src(&src);
    let all = passes(&expanded);
    assert_eq!(all.len(), 2, "{src}");
    assert_eq!(all[0].get("effectFunc").as_str(), Some("noise"), "{src}");
    assert_eq!(all[1].get("program").as_str(), Some("blit"), "{src}");
    assert_eq!(
        blits(&all),
        vec![("node_0_out".to_owned(), "global_o0".to_owned())],
        "{src}"
    );
    // The skipped starter reserves no volume or geometry textures.
    assert_eq!(
        Value::Object(
            expanded
                .get("textureSpecs")
                .as_object()
                .cloned()
                .unwrap_or_default()
        )
        .to_json()
        .unwrap_or_default(),
        "{}",
        "{src}"
    );
    assert_eq!(expanded.get("renderSurface").as_str(), Some("o0"), "{src}");
}

/// The same skip in front of `blendMode`. The image lane is unchanged, so the
/// blend still reads it as `inputTex` and the blend result is what `o0` gets.
#[test]
fn skipped_inline_volume_starter_stays_the_blend_input() {
    let src = format!(
        "{HEAD}noise().noise3d(volumeSize: x16, _skip: true)\
         .blendMode(blendTex: noise()).write(o0)\nrender(o0)\n"
    );
    let expanded = expand_src(&src);
    let all = passes(&expanded);
    let blend = find(&all, "blendMode");
    assert_eq!(
        blend.get("inputs").get("inputTex").as_str(),
        Some("node_0_out"),
        "{src}"
    );
    assert_eq!(
        blend.get("inputs").get("tex").as_str(),
        Some("node_2_out"),
        "{src}"
    );
    assert_eq!(
        blits(&all),
        vec![("node_3_out".to_owned(), "global_o0".to_owned())],
        "{src}"
    );
}

/// `noise3d(volumeSize: x16).solid(_skip: true).render3d()`: the skipped
/// `solid` adds no pass, and `render3d` consumes the generator's volume.
#[test]
fn skipped_inline_solid_keeps_incoming_volume() {
    let src = format!(
        "{HEAD}noise3d(volumeSize: x16).solid(_skip: true).render3d().write(o0)\nrender(o0)\n"
    );
    let expanded = expand_src(&src);
    let all = passes(&expanded);
    assert_eq!(all.len(), 3, "{src}");
    assert_eq!(all[0].get("effectFunc").as_str(), Some("noise3d"), "{src}");
    let render = find(&all, "render3d");
    assert_eq!(
        render.get("inputs").get("volumeCache").as_str(),
        Some("node_0_volumeCache"),
        "{src}"
    );
    assert_eq!(
        render.get("uniforms").get("volumeSize").as_f64(),
        Some(16.0),
        "{src}"
    );
}

/// The chain-head `read3d` volume survives a skipped inline 3d generator:
/// `render3d` still binds `global_vol0` and the chain keeps the read's
/// `volumeSize` (64), not the skipped step's `x16`.
#[test]
fn skipped_inline_volume_after_read3d_keeps_read_volume() {
    let skipped = format!(
        "{HEAD}read3d(tex3d: vol0, geo: geo0)\
         .noise3d(volumeSize: x16, _skip: true).render3d().write(o0)\nrender(o0)\n"
    );
    let expanded = expand_src(&skipped);
    let all = passes(&expanded);
    let render = find(&all, "render3d");
    assert_eq!(
        render.get("inputs").get("volumeCache").as_str(),
        Some("global_vol0"),
        "{skipped}"
    );
    assert_eq!(
        render.get("uniforms").get("volumeSize").as_f64(),
        Some(64.0),
        "{skipped}"
    );
    assert!(
        !all.iter().any(|pass| pass
            .get("outputs")
            .to_json()
            .unwrap_or_default()
            .contains("_volumeCache")),
        "{skipped}"
    );
}

/// Control: the same chain without `_skip` still replaces the read: a
/// precompute pass runs, `render3d` binds that pass's volume, and the read
/// volume is no longer referenced.
#[test]
fn unskipped_inline_volume_replaces_the_read() {
    let live = format!(
        "{HEAD}read3d(tex3d: vol0, geo: geo0)\
         .noise3d(volumeSize: x16).render3d().write(o0)\nrender(o0)\n"
    );
    let all = passes(&expand_src(&live));
    let precompute = all
        .iter()
        .find(|pass| {
            pass.get("program")
                .as_str()
                .is_some_and(|p| p.contains("_precompute"))
        })
        .unwrap_or_else(|| panic!("no generator pass: {live}"));
    let render = find(&all, "render3d");
    assert_eq!(
        precompute.get("outputs").get("color").as_str(),
        Some("node_1_volumeCache"),
        "{live}"
    );
    assert_eq!(
        render.get("inputs").get("volumeCache").as_str(),
        Some("node_1_volumeCache"),
        "{live}"
    );
    assert!(
        !all.iter().any(|pass| pass
            .get("inputs")
            .to_json()
            .unwrap_or_default()
            .contains("global_vol0")),
        "{live}"
    );
    assert_eq!(
        render.get("uniforms").get("volumeSize").as_f64(),
        Some(16.0),
        "{live}"
    );
}

/// Control for the incompatible replacement behind a surface step: with a
/// non-skipped `noise3d` before `solid`, the surface draw is the next consumer
/// and it declares no volume interface, so `render3d` binds the interface
/// texture `inputTex3d` at the default `volumeSize` 64. The replacement's
/// volume exists but nothing reads `node_0_volumeCache` (pre.27).
#[test]
fn unskipped_inline_volume_behind_solid_binds_the_interface_texture() {
    let live = format!("{HEAD}noise3d(volumeSize: x16).solid().render3d().write(o0)\nrender(o0)\n");
    let expanded = expand_src(&live);
    let all = passes(&expanded);
    assert_eq!(all.len(), 4, "{live}");
    assert_eq!(all[0].get("effectFunc").as_str(), Some("noise3d"), "{live}");
    assert_eq!(all[1].get("effectFunc").as_str(), Some("solid"), "{live}");
    let render = find(&all, "render3d");
    assert_eq!(
        render.get("inputs").get("volumeCache").as_str(),
        Some("inputTex3d"),
        "{live}"
    );
    assert_eq!(
        render.get("uniforms").get("volumeSize").as_f64(),
        Some(64.0),
        "{live}"
    );
    assert!(
        !all.iter().any(|pass| pass
            .get("inputs")
            .to_json()
            .unwrap_or_default()
            .contains("node_0_volumeCache")),
        "{live}"
    );
}

/// A chain that is nothing but a skipped starter writes the lane it was given
/// through `write3d`: with a `read3d` head the read volume and geometry are
/// copied to `vol1`/`geo1`; without one there is nothing to write.
#[test]
fn skipped_starter_only_chain_passes_the_read_through() {
    let head = format!(
        "{HEAD}read3d(tex3d: vol0, geo: geo0)\
         .noise3d(volumeSize: x16, _skip: true).write3d(vol1, geo1)\n"
    );
    let all = passes(&expand_src(&head));
    assert_eq!(
        blits(&all),
        vec![
            ("global_vol0".to_owned(), "global_vol1".to_owned()),
            ("global_geo0".to_owned(), "global_geo1".to_owned()),
        ],
        "{head}"
    );

    let bare = format!("{HEAD}noise3d(volumeSize: x16, _skip: true).write3d(vol1, geo1)\n");
    let expanded = expand_src(&bare);
    assert!(passes(&expanded).is_empty(), "{bare}");
    assert_eq!(
        Value::Object(
            expanded
                .get("textureSpecs")
                .as_object()
                .cloned()
                .unwrap_or_default()
        )
        .to_json()
        .unwrap_or_default(),
        "{}",
        "{bare}"
    );
}
