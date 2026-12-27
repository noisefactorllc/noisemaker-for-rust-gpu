//! `write3d`/`read3d` is the cross-output case: the volume is written to
//! `global_vol0` as one output and read back by a second renderer. An inline
//! `solid` written onto the `read3d` read drops the volume lane, so the
//! following `render3d` binds its own pipeline fallback (`inputTex3d`) and
//! ignores the volume that `write3d` published. Removing the `.solid()` keeps
//! the read, and the same `render3d` binds the published `global_vol0`.
//! Both chains keep the authored `volumeSize` (16).

use noisemaker_dsl::expander::{ExpandOptions, expand};
use noisemaker_dsl::{Registry, Value, compile};

#[test]
fn read3d_volume_handoff_survives_without_inline_solid() {
    let reg = Registry::with_catalog();
    for (starter, texture) in [(".solid()", "inputTex3d"), ("", "global_vol0")] {
        let src = format!(
            "search synth, synth3d, render\n\
             noise3d(volumeSize: x16).write3d(vol0, geo0)\n\
             read3d(vol0, geo0){starter}.render3d().write(o0)\n\
             render(o0)"
        );
        let compiled = compile(&src, &reg).unwrap();
        let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();
        let render = expanded
            .passes
            .iter()
            .find(|pass| pass.get("effectFunc").as_str() == Some("render3d"))
            .expect("render3d pass");
        assert_eq!(
            render.get("inputs").get("volumeCache").as_str(),
            Some(texture),
            "{src}"
        );
        assert_eq!(
            render.get("uniforms").get("volumeSize").as_f64(),
            Some(16.0),
            "{src}"
        );
        assert_eq!(expanded.render_surface.as_str(), Some("o0"), "{src}");
    }
}

/// The plain `read3d` arm really consumes the published output: `write3d`
/// blits the generator's volume into `global_vol0`, and only that pass feeds
/// the renderer. With the inline `solid` in between the handle is dropped, so
/// nothing downstream reads `global_vol0`.
#[test]
fn read3d_volume_output_is_only_consumed_without_inline_solid() {
    let reg = Registry::with_catalog();
    for (starter, consumes_volume) in [(".solid()", false), ("", true)] {
        let src = format!(
            "search synth, synth3d, render\n\
             noise3d(volumeSize: x16).write3d(vol0, geo0)\n\
             read3d(vol0, geo0){starter}.render3d().write(o0)\n\
             render(o0)"
        );
        let compiled = compile(&src, &reg).unwrap();
        let expanded = expand(&compiled, &reg, &ExpandOptions::default()).unwrap();

        let reader = expanded.passes.iter().find(|pass| {
            pass.get("inputs")
                .as_object()
                .map(|inputs| {
                    inputs
                        .values()
                        .any(|value| value.as_str() == Some("global_vol0"))
                })
                .unwrap_or(false)
        });
        assert_eq!(
            reader.is_some(),
            consumes_volume,
            "a pass reads global_vol0: {src}"
        );

        // `write3d` publishes the volume either way; only the read may drop it.
        let publisher = expanded
            .passes
            .iter()
            .find(|pass| {
                pass.get("outputs")
                    .as_object()
                    .and_then(|outputs| outputs.get("color"))
                    .and_then(Value::as_str)
                    == Some("global_vol0")
            })
            .expect("write3d publishes global_vol0");
        assert_eq!(
            publisher
                .get("inputs")
                .as_object()
                .and_then(|inputs| inputs.get("src"))
                .and_then(Value::as_str),
            Some("node_0_volumeCache"),
            "{src}"
        );
    }
}
