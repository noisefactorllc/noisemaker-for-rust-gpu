//! `write3d` publishes a volume/geometry surface under an exported name
//! (`vol0`, `geo0`), and a later `write3d` may overwrite that same source with a
//! different `volumeSize`. The copy keeps the atlas dimensions it was taken
//! with: `resolveExport` only fills in a spec an export does not already own, so
//! a downstream `read3d` of the copy still sizes to the chain that produced the
//! copy, not to the overwriting writer. Distinct exported names stay isolated:
//! resizing one source never re-sizes another name's copy.

use crate::expander::{ExpandOptions, Expansion, expand};
use crate::{Registry, Value};

const HEAD: &str = "search synth3d, filter3d, render\n";

fn expand_source(body: &str) -> Expansion {
    let registry = Registry::with_catalog();
    let src = format!("{HEAD}{body}");
    let compiled = crate::compile(&src, &registry).expect("compile");
    let expansion = expand(&compiled, &registry, &ExpandOptions::default()).expect("expand");
    let errors = Value::Array(expansion.errors.clone()).to_json().unwrap();
    assert_eq!(errors, "[]", "unexpected expansion errors: {src}");
    expansion
}

fn spec_json(expansion: &Expansion, key: &str) -> String {
    let spec = expansion.texture_specs.get_or_undefined(key);
    assert!(spec.is_truthy(), "no texture spec for {key}");
    spec.to_json().unwrap()
}

fn width_param(expansion: &Expansion, key: &str) -> String {
    let spec = expansion.texture_specs.get_or_undefined(key);
    spec.get("width")
        .get("param")
        .as_str()
        .unwrap_or_else(|| panic!("no width.param for {key}: {}", spec.to_json().unwrap()))
        .to_owned()
}

/// Every `volumeSize` uniform value a pass carries, as `(nodeId, value)`.
fn volume_sizes(expansion: &Expansion) -> Vec<(String, f64)> {
    expansion
        .passes
        .iter()
        .filter_map(|pass| {
            pass.get("uniforms").get("volumeSize").as_f64().map(|size| {
                (
                    pass.get("nodeId").as_str().unwrap_or_default().to_owned(),
                    size,
                )
            })
        })
        .collect()
}

/// A copy taken from `vol0`/`geo0` at `x16`, then read back downstream.
const COPY: &str = "noise3d(volumeSize: x16).write3d(vol0, geo0)\n\
read3d(vol0, geo0).write3d(vol1, geo1)\n\
read3d(vol1, geo1).render3d().write(o0)\n\
render(o0)\n";

/// The same copy, then the copied-from source is overwritten at a bigger size.
const COPY_THEN_OVERWRITE: &str = "noise3d(volumeSize: x16).write3d(vol0, geo0)\n\
read3d(vol0, geo0).write3d(vol1, geo1)\n\
noise3d(volumeSize: x32).write3d(vol0, geo0)\n\
read3d(vol1, geo1).render3d().write(o0)\n\
render(o0)\n";

#[test]
fn volume_copy_atlas_preservation_holds_copy_dimensions_after_source_overwrite() {
    let control = expand_source(COPY);
    let overwritten = expand_source(COPY_THEN_OVERWRITE);

    for (volume, geometry) in [
        ("global_vol1", "global_geo1"),
        ("global_vol0", "global_geo0"),
    ] {
        assert_eq!(
            width_param(&control, volume),
            width_param(&control, geometry),
            "{volume} and {geometry} disagree on the copy's size"
        );
    }

    // The copy is the same buffer before and after the source is overwritten:
    // the exported spec is a snapshot taken at write time, so re-exporting the
    // source cannot re-size it.
    assert_eq!(
        spec_json(&control, "global_vol1"),
        spec_json(&overwritten, "global_vol1"),
        "overwriting vol0 re-sized the copied volume"
    );
    assert_eq!(
        spec_json(&control, "global_geo1"),
        spec_json(&overwritten, "global_geo1"),
        "overwriting geo0 re-sized the copied geometry"
    );

    // The overwrite really happened: the source moved to the new chain's size.
    assert_ne!(
        spec_json(&control, "global_vol0"),
        spec_json(&overwritten, "global_vol0"),
        "the overwrite did not change vol0's spec"
    );
    assert_ne!(
        width_param(&overwritten, "global_vol1"),
        width_param(&overwritten, "global_vol0"),
        "the copy shares the overwriting writer's size param"
    );

    // Sizes at the copy: the copy's chain sized it to 16, the overwriting
    // writer to 32, and the downstream reader still reads the copy at 16.
    let sizes = volume_sizes(&overwritten);
    assert!(sizes.contains(&("node_0".to_owned(), 16.0)), "{sizes:?}");
    assert!(sizes.contains(&("node_4".to_owned(), 32.0)), "{sizes:?}");
    let reader_sizes: Vec<f64> = overwritten
        .passes
        .iter()
        .filter(|pass| pass.get("effectFunc").as_str() == Some("render3d"))
        .filter_map(|pass| pass.get("uniforms").get("volumeSize").as_f64())
        .collect();
    assert_eq!(reader_sizes, vec![16.0], "{sizes:?}");
}

/// A second copy chain (`vol2`→`vol3`) coexists with the first (`vol0`→`vol1`);
/// overwriting `vol0` afterwards must leave both copies at their own sizes.
const TWO_COPIES: &str = "noise3d(volumeSize: x16).write3d(vol0, geo0)\n\
read3d(vol0, geo0).write3d(vol1, geo1)\n\
noise3d(volumeSize: x32).write3d(vol2, geo2)\n\
read3d(vol2, geo2).write3d(vol3, geo3)\n\
read3d(vol1, geo1).render3d().write(o0)\n\
read3d(vol3, geo3).render3d().write(o1)\n\
render(o0)\n";

const TWO_COPIES_THEN_OVERWRITE: &str = "noise3d(volumeSize: x16).write3d(vol0, geo0)\n\
read3d(vol0, geo0).write3d(vol1, geo1)\n\
noise3d(volumeSize: x32).write3d(vol2, geo2)\n\
read3d(vol2, geo2).write3d(vol3, geo3)\n\
noise3d(volumeSize: x8).write3d(vol0, geo0)\n\
read3d(vol1, geo1).render3d().write(o0)\n\
read3d(vol3, geo3).render3d().write(o1)\n\
render(o0)\n";

#[test]
fn volume_copy_atlas_preservation_keeps_named_buffers_isolated() {
    let control = expand_source(TWO_COPIES);
    let overwritten = expand_source(TWO_COPIES_THEN_OVERWRITE);

    for key in ["global_vol0", "global_vol1", "global_vol2", "global_vol3"] {
        assert!(overwritten.texture_specs.contains_key(key), "{key} missing");
    }
    for key in ["global_geo0", "global_geo1", "global_geo2", "global_geo3"] {
        assert!(overwritten.texture_specs.contains_key(key), "{key} missing");
    }

    // Each copy keeps its own chain's size param; the two copies never alias.
    assert_ne!(
        width_param(&overwritten, "global_vol1"),
        width_param(&overwritten, "global_vol3"),
        "distinct volume copies shared one size param"
    );
    assert_ne!(
        width_param(&overwritten, "global_geo1"),
        width_param(&overwritten, "global_geo3"),
        "distinct geometry copies shared one size param"
    );

    // Overwriting vol0 leaves both copies exactly as the control sized them.
    for key in [
        "global_vol1",
        "global_geo1",
        "global_vol3",
        "global_geo3",
        "global_vol2",
        "global_geo2",
    ] {
        assert_eq!(
            spec_json(&control, key),
            spec_json(&overwritten, key),
            "overwriting vol0 re-sized {key}"
        );
    }
    assert_ne!(
        spec_json(&control, "global_vol0"),
        spec_json(&overwritten, "global_vol0"),
        "the overwrite did not change vol0's spec"
    );

    // Both readers still consume their own copy, at its own size.
    let mut reader_sizes: Vec<f64> = overwritten
        .passes
        .iter()
        .filter(|pass| pass.get("effectFunc").as_str() == Some("render3d"))
        .filter_map(|pass| pass.get("uniforms").get("volumeSize").as_f64())
        .collect();
    reader_sizes.sort_by(|a, b| a.total_cmp(b));
    assert_eq!(reader_sizes, vec![16.0, 32.0], "readers aliased a copy");
}
