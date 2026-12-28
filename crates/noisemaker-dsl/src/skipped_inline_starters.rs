//! A skipped inline starter is transparent to the chain it is dropped into:
//! `noise().noise3d(volumeSize: x16, _skip: true).write(o0)` expands to the
//! same passes as the omitted-starter control `noise().write(o0)` — the image
//! lane still reaches `o0` and no volume texture is reserved — and
//! `noise3d(volumeSize: x16).solid(_skip: true).render3d()` expands like
//! `noise3d(volumeSize: x16).render3d()`, with the generator's own volume bound
//! at `volumeSize` 16. Only the raw slot numbering (`node_<n>`, `stepIndex`)
//! keeps the position the skipped step occupied.
//!
//! `_skip: false` is not the same chain: the live `noise3d` clears the image
//! lane and reserves its volume/geometry textures, and the live `solid` adds a
//! surface pass so the next `render3d` binds the interface texture `inputTex3d`
//! at the default `volumeSize` 64.

use crate::expander::{ExpandOptions, expand};
use crate::{Registry, Value};

const HEAD: &str = "search synth, synth3d, mixer, render\n";

fn expand_src(chain: &str) -> Value {
    let src = format!("{HEAD}{chain}\nrender(o0)\n");
    let registry = Registry::with_catalog();
    let compiled = crate::compile(&src, &registry).expect("compile");
    expand(&compiled, &registry, &ExpandOptions::default())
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

fn funcs(expanded: &Value) -> Vec<String> {
    passes(expanded)
        .iter()
        .map(|pass| {
            pass.get("effectFunc")
                .as_str()
                .unwrap_or_else(|| pass.get("program").as_str().unwrap_or(""))
                .to_owned()
        })
        .collect()
}

/// `node_<n>` identifiers are positional (a skipped step still consumes a temp
/// slot), so the structural comparison rewrites them to `node_N`.
fn rewrite(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let marker = ['n', 'o', 'd', 'e', '_'];
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i..].starts_with(&marker) {
            let mut j = i + marker.len();
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + marker.len() {
                out.push_str("node_N");
                i = j;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn positional(value: &Value) -> String {
    rewrite(&value.to_json().unwrap_or_default())
}

/// A single identifier string (`volumeCache`, `src`, ...), quotes dropped.
fn id(value: &Value) -> String {
    rewrite(value.as_str().unwrap_or_default())
}

/// What each pass does, with positional ids erased and the raw `stepIndex`
/// dropped: `program`, `inputs`, `outputs`, `uniforms`.
fn pass_shapes(expanded: &Value) -> Vec<String> {
    passes(expanded)
        .iter()
        .map(|pass| {
            let mut shape = crate::Object::new();
            for key in ["program", "inputs", "outputs", "uniforms"] {
                shape.insert(key, pass.get(key).clone());
            }
            positional(&Value::Object(shape))
        })
        .collect()
}

fn find(expanded: &Value, func: &str) -> Value {
    passes(expanded)
        .into_iter()
        .find(|pass| pass.get("effectFunc").as_str() == Some(func))
        .unwrap_or_else(|| {
            panic!(
                "no {func} pass in {}",
                expanded.to_json().unwrap_or_default()
            )
        })
}

fn blits(expanded: &Value) -> Vec<(String, String)> {
    passes(expanded)
        .iter()
        .filter(|pass| pass.get("program").as_str() == Some("blit"))
        .map(|pass| {
            (
                id(&pass.get("inputs").get("src")),
                id(&pass.get("outputs").get("color")),
            )
        })
        .collect()
}

fn texture_spec_count(expanded: &Value) -> usize {
    expanded
        .get("textureSpecs")
        .as_object()
        .map(|specs| specs.len())
        .unwrap_or(0)
}

const SKIPPED_3D: &str = "noise().noise3d(volumeSize: x16, _skip: true).write(o0)";
const OMITTED_3D: &str = "noise().write(o0)";
const LIVE_3D: &str = "noise().noise3d(volumeSize: x16, _skip: false).write(o0)";
const SKIPPED_SOLID: &str = "noise3d(volumeSize: x16).solid(_skip: true).render3d().write(o0)";
const OMITTED_SOLID: &str = "noise3d(volumeSize: x16).render3d().write(o0)";
const LIVE_SOLID: &str = "noise3d(volumeSize: x16).solid(_skip: false).render3d().write(o0)";

/// `noise().noise3d(volumeSize: x16, _skip: true).write(o0)` emits exactly the
/// passes of `noise().write(o0)`: the image lane is untouched and `o0` gets it.
#[test]
fn skipped_inline_volume_starter_matches_the_omitted_starter() {
    let skipped = expand_src(SKIPPED_3D);
    let omitted = expand_src(OMITTED_3D);

    assert_eq!(funcs(&skipped), vec!["noise", "blit"], "{SKIPPED_3D}");
    assert_eq!(funcs(&skipped), funcs(&omitted), "{OMITTED_3D}");
    assert_eq!(pass_shapes(&skipped), pass_shapes(&omitted), "{SKIPPED_3D}");
    assert_eq!(
        blits(&skipped),
        vec![("node_N_out".to_owned(), "global_o0".to_owned())],
        "{SKIPPED_3D}"
    );
    // Nothing volume-shaped was reserved for the skipped starter.
    assert_eq!(texture_spec_count(&skipped), 0, "{SKIPPED_3D}");
    assert_eq!(texture_spec_count(&omitted), 0, "{OMITTED_3D}");
    assert_eq!(
        skipped.get("renderSurface").as_str(),
        Some("o0"),
        "{SKIPPED_3D}"
    );
    assert_eq!(
        skipped.get("stepStateKeys").to_json().unwrap_or_default(),
        omitted.get("stepStateKeys").to_json().unwrap_or_default(),
        "{SKIPPED_3D}"
    );
}

/// The same call with `_skip: false` is a different chain: the live starter
/// runs a precompute, reserves its volume/geometry textures, and replaces the
/// image lane, so `write(o0)` blits nothing.
#[test]
fn live_inline_volume_starter_replaces_the_image_lane() {
    let live = expand_src(LIVE_3D);
    let skipped = expand_src(SKIPPED_3D);

    assert_eq!(funcs(&live), vec!["noise", "noise3d"], "{LIVE_3D}");
    assert_eq!(texture_spec_count(&live), 2, "{LIVE_3D}");
    assert!(blits(&live).is_empty(), "{LIVE_3D}");
    assert!(
        positional(&find(&live, "noise3d").get("outputs")).contains("node_N_volumeCache"),
        "{LIVE_3D}"
    );
    assert!(
        positional(&find(&live, "noise3d").get("outputs")).contains("node_N_geoBuffer"),
        "{LIVE_3D}"
    );
    // Two calls that differ only in `_skip` must not expand alike.
    assert_ne!(pass_shapes(&live), pass_shapes(&skipped), "{LIVE_3D}");
    // The skipped form stays the two-pass image chain.
    assert_eq!(funcs(&skipped), vec!["noise", "blit"], "{SKIPPED_3D}");
}

/// `noise3d(volumeSize: x16).solid(_skip: true).render3d()` drops the surface
/// step entirely: `render3d` consumes the generator's own volume at 16.
#[test]
fn skipped_inline_solid_matches_the_omitted_surface_step() {
    let skipped = expand_src(SKIPPED_SOLID);
    let omitted = expand_src(OMITTED_SOLID);

    assert_eq!(
        funcs(&skipped),
        vec!["noise3d", "render3d", "blit"],
        "{SKIPPED_SOLID}"
    );
    assert_eq!(funcs(&skipped), funcs(&omitted), "{OMITTED_SOLID}");
    assert_eq!(
        pass_shapes(&skipped),
        pass_shapes(&omitted),
        "{SKIPPED_SOLID}"
    );
    let render = find(&skipped, "render3d");
    assert_eq!(
        id(&render.get("inputs").get("volumeCache")),
        "node_N_volumeCache",
        "{SKIPPED_SOLID}"
    );
    assert_eq!(
        render.get("uniforms").get("volumeSize").as_f64(),
        Some(16.0),
        "{SKIPPED_SOLID}"
    );
    assert_eq!(
        render.get("uniforms").get("volumeSize_chain_0").as_f64(),
        Some(16.0),
        "{SKIPPED_SOLID}"
    );
    assert_eq!(
        blits(&skipped),
        vec![("node_N_out".to_owned(), "global_o0".to_owned())],
        "{SKIPPED_SOLID}"
    );
}

/// Control for the skipped surface step: `_skip: false` keeps `solid`, so the
/// next consumer is the surface draw, which declares no volume interface and
/// leaves `render3d` on `inputTex3d` at the default `volumeSize` 64.
#[test]
fn live_inline_solid_binds_the_interface_texture() {
    let live = expand_src(LIVE_SOLID);
    let skipped = expand_src(SKIPPED_SOLID);

    assert_eq!(
        funcs(&live),
        vec!["noise3d", "solid", "render3d", "blit"],
        "{LIVE_SOLID}"
    );
    assert_eq!(
        find(&live, "solid").get("uniforms").get("_skip").as_bool(),
        Some(false),
        "{LIVE_SOLID}"
    );
    let render = find(&live, "render3d");
    assert_eq!(
        render.get("inputs").get("volumeCache").as_str(),
        Some("inputTex3d"),
        "{LIVE_SOLID}"
    );
    assert_eq!(
        render.get("uniforms").get("volumeSize").as_f64(),
        Some(64.0),
        "{LIVE_SOLID}"
    );
    assert!(
        !positional(&render.get("inputs")).contains("node_N_volumeCache"),
        "{LIVE_SOLID}"
    );
    assert_ne!(pass_shapes(&live), pass_shapes(&skipped), "{LIVE_SOLID}");
    // The skipped form binds a real volume, not the interface texture.
    assert_ne!(
        find(&skipped, "render3d")
            .get("inputs")
            .get("volumeCache")
            .as_str(),
        Some("inputTex3d"),
        "{SKIPPED_SOLID}"
    );
}
