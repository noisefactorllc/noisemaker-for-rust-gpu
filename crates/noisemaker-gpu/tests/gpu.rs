//! GPU integration tests: small graphs rendered on the device, checking the
//! reference behaviors end to end (uniform packing, mip regeneration order,
//! persistent textures, compute output buffers, readback conversion).

use noisemaker_gpu::hooks::{AsyncInitContext, AsyncInitEffect, EffectHooks, EffectRegistry};
use noisemaker_gpu::{
    GpuDevice, Graph, Object, Pipeline, PipelineOptions, Renderer, RendererOptions, Value,
};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

fn device() -> GpuDevice {
    GpuDevice::create(&Default::default()).expect("a GPU adapter")
}

/// A one-program graph that writes `global_o0`.
fn graph(passes: &str, programs: &str, textures: &str) -> Graph {
    let json = format!(
        r#"{{"id":"t","source":"","passes":{passes},"programs":{programs},"allocations":{{}},
            "textures":{textures},"renderSurface":"o0","mediaSteps":[]}}"#
    );
    Graph::from_json(&json).expect("valid test graph")
}

fn wgsl(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

fn render(graph: Graph, size: u32, frames: u32) -> (Renderer, Vec<u8>) {
    let device = device();
    let mut renderer =
        Renderer::new(&device, graph, size, size, RendererOptions::default()).unwrap();
    for _ in 0..frames {
        renderer.render(0.25).unwrap();
    }
    let pixels = renderer.read_output().unwrap();
    assert_eq!(
        renderer.device_errors(),
        0,
        "device errors: {:#?}",
        renderer.pipeline().backend.device_error_log
    );
    (renderer, pixels.data)
}

#[test]
fn stable_sync_blend_color_factors_render_over_existing_color() {
    let shader = "@group(0) @binding(0) var<uniform> color: vec4<f32>;
        @fragment fn main() -> @location(0) vec4<f32> { return color; }";
    for (pair, expected) in [
        (["ONE", "ZERO"], [64, 128, 191, 128]),
        (["SRC_COLOR", "ZERO"], [16, 64, 143, 64]),
        (["zero", "dst-color"], [64, 16, 4, 16]),
        (["ONE_MINUS_SRC_COLOR", "ZERO"], [48, 64, 48, 64]),
        (["zero", "one-minus-dst-color"], [64, 48, 28, 48]),
    ] {
        let passes = serde_json::json!([
            {"id":"base","program":"base","uniforms":{"color":[0.5,0.25,0.125,0.25]},"outputs":{"color":"target"}},
            {"id":"overlay","program":"overlay","uniforms":{"color":[0.25,0.5,0.75,0.5]},"outputs":{"color":"target"},"blend":pair}
        ]);
        let programs = serde_json::json!({"base":{"wgsl":shader},"overlay":{"wgsl":shader}});
        let (mut renderer, _) = render(
            graph(
                &passes.to_string(),
                &programs.to_string(),
                r#"{"target":{"width":4,"height":4,"format":"rgba16f"}}"#,
            ),
            4,
            1,
        );
        let pixels = renderer
            .pipeline_mut()
            .backend
            .read_pixels("target")
            .unwrap()
            .data;
        assert_eq!(pixels, expected.repeat(16), "{pair:?}");
    }
}

#[test]
fn stable_sync_triangle_screen_count_matches_mesh_extent_and_fallback() {
    let vertex = r#"@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
        let p = array<vec2<f32>,6>(vec2<f32>(-1,-1),vec2<f32>(-1,1),vec2<f32>(1,-1),
            vec2<f32>(1,-1),vec2<f32>(-1,1),vec2<f32>(1,1));
        return vec4<f32>(p[i],0.5,1);
    }"#;
    let fragment = "@group(0) @binding(0) var<uniform> level: f32;
        @fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(level,0,0,1); }";
    let programs =
        serde_json::json!({"mesh":{"wgsl":fragment,"vertexWGSL":vertex,"vertexEntryPoint":"vs"}});
    let draw = |count: serde_json::Value, has_mesh: bool| {
        let passes = serde_json::json!([{"id":"mesh","program":"mesh","drawMode":"triangles",
            "count":count,"countUniform":"vertices","uniforms":{"vertices":0,"level":1},"clear":true,
            "inputs":if has_mesh {serde_json::json!({"meshPositions":"vertices"})} else {serde_json::json!({})},
            "outputs":{"color":"global_o0"}}]);
        let textures = if has_mesh {
            r#"{"vertices":{"width":3,"height":2,"format":"rgba16f"}}"#
        } else {
            "{}"
        };
        render(
            graph(&passes.to_string(), &programs.to_string(), textures),
            8,
            1,
        )
        .1
    };
    let full = draw(serde_json::json!(6), true);
    let half = draw(serde_json::json!(3), false);
    assert_ne!(full, half);
    assert_eq!(full, [255, 0, 0, 255].repeat(64));
    for mode in ["auto", "screen", "input"] {
        assert_eq!(draw(serde_json::json!(mode), true), full, "{mode}");
        assert_eq!(draw(serde_json::json!(mode), false), half, "{mode}");
    }
}

#[test]
fn stable_sync_recreates_a_texture_when_storage_usage_is_added() {
    let src = "@group(0) @binding(0) var<uniform> color: vec4<f32>;
        @fragment fn main() -> @location(0) vec4<f32> { return color; }";
    let g = graph(
        r#"[{"id":"fill","program":"fill","uniforms":{"color":[0.5,0.25,0,1]},"outputs":{"color":"target"}}]"#,
        &serde_json::json!({"fill":{"wgsl":src}}).to_string(),
        r#"{"target":{"width":4,"height":4,"format":"rgba16f","persistent":true,"usage":["render","sample","copySrc","copyDst"]}}"#,
    );
    let (mut renderer, _) = render(g, 4, 1);
    let pipeline = renderer.pipeline_mut();
    let before = pipeline.backend.textures["target"].clone();
    let pixels = pipeline.backend.read_pixels("target").unwrap().data;
    pipeline
        .graph
        .textures
        .as_mut()
        .unwrap()
        .get_mut("target")
        .unwrap()
        .insert(
            "usage",
            Value::from_json(r#"["render","sample","storage","copySrc","copyDst"]"#).unwrap(),
        );
    pipeline
        .recreate_textures(&noisemaker_gpu::Object::new())
        .unwrap();
    let after = &pipeline.backend.textures["target"];
    assert!(!std::rc::Rc::ptr_eq(&before, after));
    assert!(
        after
            .usage
            .unwrap()
            .contains(wgpu::TextureUsages::STORAGE_BINDING)
    );
    assert_eq!(pipeline.backend.read_pixels("target").unwrap().data, pixels);
    assert_eq!(renderer.device_errors(), 0);
}

#[test]
fn slot_layout_uniforms_reach_the_shader() {
    let src = r#"
        struct Uniforms { data: array<vec4<f32>, 2> };
        @group(0) @binding(0) var<uniform> uniforms: Uniforms;
        @fragment fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
            return vec4<f32>(uniforms.data[0].x, uniforms.data[0].y, uniforms.data[1].z, uniforms.data[1].w);
        }"#;
    let g = graph(
        r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"color":"global_o0"},
             "uniforms":{"a":0.25,"b":0.5,"c":[0.75,1.0]}}]"#,
        &format!(
            r#"{{"prog":{{"wgsl":{},"uniformLayout":{{"a":{{"slot":0,"components":"x"}},
                "b":{{"slot":0,"components":"y"}},"c":{{"slot":1,"components":"zw"}}}}}}}}"#,
            wgsl(src)
        ),
        "{}",
    );
    let (_, px) = render(g, 4, 1);
    assert_eq!(&px[..4], &[64, 128, 191, 255]);
}

#[test]
fn frame_delta_preserves_zero_and_loop_seams() {
    let source = r#"
        @group(0) @binding(0) var<uniform> deltaTime: f32;
        @fragment fn main() -> @location(0) vec4<f32> {
            return vec4<f32>(deltaTime * 10.0, 0.0, 0.0, 1.0);
        }"#;
    let graph = graph(
        r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{}}]"#,
        &format!(r#"{{"prog":{{"wgsl":{}}}}}"#, wgsl(source)),
        "{}",
    );
    let device = device();
    let mut renderer = Renderer::new(&device, graph, 4, 4, RendererOptions::default()).unwrap();
    renderer.render(0.3).unwrap();
    assert_eq!(&renderer.read_output().unwrap().data[..4], &[0, 0, 0, 255]);
    renderer.pipeline_mut().sync_time(0.0);
    renderer.render(0.05).unwrap();
    assert_eq!(
        &renderer.read_output().unwrap().data[..4],
        &[128, 0, 0, 255]
    );
    renderer.pipeline_mut().sync_time(0.98);
    renderer.render(0.02).unwrap();
    assert_eq!(
        &renderer.read_output().unwrap().data[..4],
        &[102, 0, 0, 255]
    );
    renderer.render(0.02).unwrap();
    assert_eq!(&renderer.read_output().unwrap().data[..4], &[0, 0, 0, 255]);
    assert_eq!(renderer.device_errors(), 0);
}

#[test]
fn cubemap_faces_are_top_row_first_and_restore_size() {
    let source = r#"@group(0) @binding(0) var<uniform> resolution: vec2<f32>;
    @fragment fn main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
        return vec4<f32>(p.y / resolution.y, 0.0, 0.0, 1.0);
    }"#;
    let g = graph(
        r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{}}]"#,
        &format!(r#"{{"prog":{{"wgsl":{}}}}}"#, wgsl(source)),
        "{}",
    );
    let device = device();
    let mut renderer = Renderer::new(&device, g, 2, 3, RendererOptions::default()).unwrap();
    let faces = renderer
        .pipeline_mut()
        .render_cubemap(4.0, "o0", 0.0)
        .unwrap();
    assert_eq!(faces.len(), 6);
    for face in faces {
        assert_eq!((face.width, face.height), (4, 4));
        assert_eq!(&face.data[..4], &[223, 0, 0, 255]);
        assert_eq!(&face.data[48..52], &[32, 0, 0, 255]);
    }
    assert_eq!(
        (renderer.pipeline().width, renderer.pipeline().height),
        (2.0, 3.0)
    );
    assert_eq!(renderer.device_errors(), 0);
}

#[test]
fn cubemap_failure_restores_size() {
    let source = r#"@group(0) @binding(0) var<uniform> aspect: f32;
    @fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(aspect); }"#;
    let g = graph(
        r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{}}]"#,
        &format!(r#"{{"prog":{{"wgsl":{}}}}}"#, wgsl(source)),
        "{}",
    );
    let device = device();
    let mut renderer = Renderer::new(&device, g, 2, 3, RendererOptions::default()).unwrap();
    assert!(
        renderer
            .pipeline_mut()
            .render_cubemap(4.0, "absent", 0.0)
            .is_err()
    );
    assert_eq!(
        (renderer.pipeline().width, renderer.pipeline().height),
        (2.0, 3.0)
    );
    assert_eq!(renderer.device_errors(), 0);
}

#[test]
fn single_channel_float_readback_is_opaque_greyscale() {
    let source = r#"@group(0) @binding(0) var<uniform> level: f32;
    @fragment fn main() -> @location(0) f32 { return level; }"#;
    for format in ["r32float", "r16float"] {
        let g = graph(
            r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"color":"single"},"uniforms":{"level":0.25}}]"#,
            &format!(
                r#"{{"prog":{{"wgsl":{},"outputFormat":"{format}"}}}}"#,
                wgsl(source)
            ),
            &format!(
                r#"{{"single":{{"width":3,"height":2,"format":"{format}","usage":["render","sample","copySrc","copyDst"]}}}}"#
            ),
        );
        let device = device();
        let mut renderer = Renderer::new(&device, g, 3, 2, RendererOptions::default()).unwrap();
        renderer.render(0.0).unwrap();
        let pixels = renderer
            .pipeline_mut()
            .backend
            .read_pixels("single")
            .unwrap();
        assert_eq!(pixels.data, [64, 64, 64, 255].repeat(6), "{format}");
        assert_eq!(renderer.device_errors(), 0);
    }
}

#[test]
fn differently_sized_mesh_passes_keep_encoded_depth_alive() {
    let source = r#"@group(0) @binding(0) var<uniform> level: f32;
        @fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(level, 0.0, 0.0, 1.0); }"#;
    let vertex = r#"@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
        let p = array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),vec2<f32>(-1.0,3.0),vec2<f32>(3.0,-1.0));
        return vec4<f32>(p[i], 0.5, 1.0);
    }"#;
    let mut textures = serde_json::Map::new();
    let mut passes = Vec::new();
    for size in 2..8 {
        let id = format!("mesh{size}");
        textures.insert(id.clone(), serde_json::json!({"width":size,"height":size,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}));
        passes.push(serde_json::json!({"id":id,"program":"prog","drawMode":"triangles","count":3,"inputs":{},"outputs":{"color":id},"uniforms":{"level":0.25}}));
    }
    let g = graph(
        &serde_json::to_string(&passes).unwrap(),
        &serde_json::json!({"prog":{"wgsl":source,"vertexWGSL":vertex,"vertexEntryPoint":"vs"}})
            .to_string(),
        &serde_json::to_string(&textures).unwrap(),
    );
    let device = device();
    let mut renderer = Renderer::new(&device, g, 4, 4, RendererOptions::default()).unwrap();
    renderer.render(0.0).unwrap();
    for size in 2..8 {
        let pixels = renderer
            .pipeline_mut()
            .backend
            .read_pixels(&format!("mesh{size}"))
            .unwrap();
        assert_eq!(
            renderer.device_errors(),
            0,
            "{:?}",
            renderer.pipeline().backend.device_error_log
        );
        assert_eq!(pixels.data, [64, 0, 0, 255].repeat(size * size));
    }
}

#[test]
fn triangle_mrt_keeps_depth_until_explicitly_cleared() {
    let vertex = r#"struct Params { depth: f32, color: f32, }
        @group(0) @binding(0) var<uniform> params: Params;
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
            let p = array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),vec2<f32>(3.0,-1.0),vec2<f32>(-1.0,3.0));
            return vec4<f32>(p[i], params.depth, 1.0);
        }"#;
    let fragment = r#"struct Params { depth: f32, color: f32, }
        @group(0) @binding(0) var<uniform> params: Params;
        struct Outputs { @location(0) first: vec4<f32>, @location(1) second: vec4<f32>, }
        @fragment fn fs() -> Outputs {
            return Outputs(vec4<f32>(params.color,0.0,0.0,1.0),vec4<f32>(0.0,params.color,0.0,1.0));
        }"#;
    let device = device();
    for clear in [false, true] {
        let passes = serde_json::json!([
            {"id":"near","program":"prog","drawMode":"triangles","drawBuffers":2,"clear":true,"inputs":{},"outputs":{"a":"first","b":"second"},"uniforms":{"depth":0.2,"color":0.25}},
            {"id":"far","program":"prog","drawMode":"triangles","drawBuffers":2,"clear":clear,"inputs":{},"outputs":{"a":"first","b":"second"},"uniforms":{"depth":0.8,"color":0.75}}
        ]);
        let textures = serde_json::json!({"first":{"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},"second":{"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}});
        let programs = serde_json::json!({"prog":{"wgsl":fragment,"vertexWGSL":vertex,"vertexEntryPoint":"vs","fragmentEntryPoint":"fs"}});
        let g = graph(
            &passes.to_string(),
            &programs.to_string(),
            &textures.to_string(),
        );
        let mut renderer = Renderer::new(&device, g, 4, 4, RendererOptions::default()).unwrap();
        renderer.render(0.0).unwrap();
        let red = renderer
            .pipeline_mut()
            .backend
            .read_pixels("first")
            .unwrap();
        let green = renderer
            .pipeline_mut()
            .backend
            .read_pixels("second")
            .unwrap();
        assert_eq!(
            renderer.device_errors(),
            0,
            "{:?}",
            renderer.pipeline().backend.device_error_log
        );
        let expected = if clear { 191 } else { 64 };
        assert_eq!(red.data, [expected, 0, 0, 255].repeat(16));
        assert_eq!(green.data, [0, expected, 0, 255].repeat(16));
    }
}

#[test]
fn multiple_outputs_without_bindings_reject_legacy_layout() {
    let source = r#"struct Outputs { @location(0) a: vec4<f32>, @location(1) b: vec4<f32>, }
    @fragment fn main() -> Outputs { return Outputs(vec4<f32>(0.25),vec4<f32>(0.5)); }"#;
    let g = graph(
        r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"a":"a","b":"b"},"uniforms":{}}]"#,
        &format!(r#"{{"prog":{{"wgsl":{}}}}}"#, wgsl(source)),
        r#"{"a":{"width":2,"height":2,"format":"rgba16f","usage":["render","sample"]},"b":{"width":2,"height":2,"format":"rgba16f","usage":["render","sample"]}}"#,
    );
    let device = device();
    let mut renderer = Renderer::new(&device, g, 2, 2, RendererOptions::default()).unwrap();
    let error = renderer
        .render(0.0)
        .expect_err("MRT cannot use the legacy layout");
    assert!(
        error.to_string().contains("declares 2 @location outputs"),
        "{error}"
    );
    assert_eq!(renderer.device_errors(), 0);
}

#[test]
fn byte_layout_rounds_integers_and_skips_padding() {
    let src = r#"
        struct Params { gain: f32, count: i32, _pad: f32, tint: vec3<f32>, }
        @group(0) @binding(0) var<uniform> u: Params;
        @fragment fn main() -> @location(0) vec4<f32> {
            return vec4<f32>(u.tint * u.gain, f32(u.count) / 4.0);
        }"#;
    let g = graph(
        r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"color":"global_o0"},
             "uniforms":{"gain":0.5,"count":2.6,"tint":[1.0,0.5,0.25]}}]"#,
        &format!(r#"{{"prog":{{"wgsl":{}}}}}"#, wgsl(src)),
        "{}",
    );
    let (_, px) = render(g, 4, 1);
    assert_eq!(&px[..4], &[128, 64, 32, 191]);
}

#[test]
fn single_value_bindings_and_defaults() {
    // `level` comes from the pass, `aspect` from the globals, `missing` defaults to zeros.
    let src = r#"
        @group(0) @binding(0) var<uniform> level: f32;
        @group(0) @binding(1) var<uniform> aspect: f32;
        @group(0) @binding(2) var<uniform> missing: vec4<f32>;
        @fragment fn main() -> @location(0) vec4<f32> {
            return vec4<f32>(level, aspect * 0.5, missing.x, 1.0 + missing.w);
        }"#;
    let g = graph(
        r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{"level":0.25}}]"#,
        &format!(r#"{{"prog":{{"wgsl":{}}}}}"#, wgsl(src)),
        "{}",
    );
    let (_, px) = render(g, 4, 1);
    assert_eq!(&px[..4], &[64, 128, 0, 255]);
}

/// Render without asserting on device errors; returns the renderer, the output
/// and the device errors observed.
fn render_with_errors(graph: Graph, size: u32, frames: u32) -> (Renderer, Vec<u8>, Vec<String>) {
    let device = device();
    let mut renderer =
        Renderer::new(&device, graph, size, size, RendererOptions::default()).unwrap();
    for _ in 0..frames {
        renderer.render(0.25).unwrap();
    }
    let pixels = renderer.read_output().unwrap();
    renderer.device_errors();
    let errors = renderer.pipeline().backend.device_error_log.clone();
    (renderer, pixels.data, errors)
}

#[test]
fn mip_chains_follow_the_reference_resample_shader() {
    // Pass A writes a checkerboard into a mipmapped texture; pass B samples its
    // level 1. The reference regenerates the chain after each frame's passes
    // with its fsMip nearest blit, so frame 1 samples the cleared chain while
    // frame 2 samples frame 1's regenerated level 1. The 4x4 checkerboard
    // downsamples to texels that are black with full alpha.
    let checker = r#"
        @group(0) @binding(0) var<uniform> gain: f32;
        @fragment fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
            let c = f32((u32(pos.x) + u32(pos.y)) % 2u) * gain;
            return vec4<f32>(c, c, c, 1.0);
        }"#;
    let sample = r#"
        @group(0) @binding(0) var tex: texture_2d<f32>;
        @group(0) @binding(1) var samp: sampler;
        @fragment fn main() -> @location(0) vec4<f32> {
            return textureSampleLevel(tex, samp, vec2<f32>(0.5, 0.5), 1.0);
        }"#;
    let g = graph(
        r#"[{"id":"a","program":"checker","inputs":{},"outputs":{"color":"node_mip"},"uniforms":{"gain":1}},
            {"id":"b","program":"sample","inputs":{"tex":"node_mip"},"outputs":{"color":"global_o0"},"uniforms":{}}]"#,
        &format!(
            r#"{{"checker":{{"wgsl":{}}},"sample":{{"wgsl":{}}}}}"#,
            wgsl(checker),
            wgsl(sample)
        ),
        r#"{"node_mip":{"width":4,"height":4,"format":"rgba16f","mipmaps":true,
            "usage":["render","sample","copySrc","copyDst"]}}"#,
    );
    let (renderer, px, errors) = render_with_errors(g, 4, 2);
    assert_eq!(&px[..4], &[0, 0, 0, 255]);
    assert!(errors.is_empty(), "{errors:#?}");
    let level0 = renderer
        .pipeline()
        .backend
        .textures
        .get("node_mip")
        .unwrap();
    assert_eq!(level0.mip_levels, Some(3));
}

#[test]
fn persistent_textures_and_the_reference_copy_paths() {
    let fill = r#"
        @group(0) @binding(0) var<uniform> color: vec4<f32>;
        @fragment fn main() -> @location(0) vec4<f32> { return color; }"#;
    let g = graph(
        r#"[{"id":"a","program":"fill","inputs":{},"outputs":{"color":"node_keep"},"uniforms":{"color":[0.25,0.5,0.75,1.0]}},
            {"id":"b","program":"fill","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{"color":[0.25,0.5,0.75,1.0]}}]"#,
        &format!(r#"{{"fill":{{"wgsl":{}}}}}"#, wgsl(fill)),
        r#"{"node_keep":{"width":"screen","height":"screen","format":"rgba16f","persistent":true,
            "usage":["render","sample","copySrc","copyDst"]}}"#,
    );
    let (mut renderer, px, errors) = render_with_errors(g, 4, 1);
    assert!(errors.is_empty(), "{errors:#?}");
    assert_eq!(&px[..4], &[64, 128, 191, 255]);
    {
        // An equal-size copy is a texture-to-texture copy.
        let backend = &mut renderer.pipeline_mut().backend;
        let mut spec = noisemaker_gpu::Object::new();
        spec.insert("width", Value::Number(4.0));
        spec.insert("height", Value::Number(4.0));
        spec.insert("format", Value::from("rgba16f"));
        backend.create_texture("copy", &spec).unwrap();
        backend.copy_texture("node_keep", "copy");
        let copy = backend.read_pixels("copy").unwrap();
        assert!(copy.data.chunks(4).all(|p| p == [64, 128, 191, 255]));
    }
    // A resize recreates the persistent texture at the new size; the reference's
    // copyTextureScaled carries the contents over with its fsScale nearest blit.
    renderer.resize(8, 8).unwrap();
    let kept = renderer.read_pixels("node_keep").unwrap();
    assert_eq!((kept.width, kept.height), (8, 8));
    assert!(
        kept.data.chunks(4).all(|p| p == [64, 128, 191, 255]),
        "{:?}",
        &kept.data[..8]
    );
    renderer.device_errors();
    let errors = &renderer.pipeline().backend.device_error_log;
    assert!(errors.is_empty(), "{errors:#?}");
}

#[test]
fn shaders_without_bindings_take_the_legacy_bind_group() {
    // A source with no `@binding` declarations at all uses createLegacyBindGroup,
    // which binds the merged uniforms against the empty auto layout: the
    // reference's own validation failure, reproduced.
    let fill = r#"@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"#;
    let g = graph(
        r#"[{"id":"a","program":"fill","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{}}]"#,
        &format!(r#"{{"fill":{{"wgsl":{}}}}}"#, wgsl(fill)),
        "{}",
    );
    let (_, px, errors) = render_with_errors(g, 4, 1);
    assert_eq!(&px[..4], &[0, 0, 0, 0]);
    assert!(
        errors.iter().any(|e| e.contains("Number of bindings")),
        "{errors:#?}"
    );
}

#[test]
fn a_missing_mrt_target_is_recorded_once() {
    // color1 names a texture the graph never declares: the pass draws the
    // targets it has and records ERR_MISSING_RENDER_TARGET once, not per frame.
    let src = r#"
        @group(0) @binding(0) var<uniform> level: f32;
        struct Out { @location(0) a: vec4<f32>, @location(1) b: vec4<f32>, }
        @fragment fn main() -> Out {
            var o: Out;
            o.a = vec4<f32>(level, 0.0, 0.0, 1.0);
            o.b = vec4<f32>(0.0, 1.0, 0.0, 1.0);
            return o;
        }"#;
    let g = graph(
        r#"[{"id":"p","program":"mrt","inputs":{},"outputs":{"color":"global_o0","color1":"absent"},"uniforms":{"level":1.0}}]"#,
        &format!(r#"{{"mrt":{{"wgsl":{}}}}}"#, wgsl(src)),
        "{}",
    );
    let (renderer, px) = render(g, 4, 3);
    assert_eq!(&px[..4], &[255, 0, 0, 255]);
    let missing: Vec<String> = renderer
        .pipeline()
        .backend
        .diagnostics
        .records
        .iter()
        .filter(|r| r.get("code").as_str() == Some("ERR_MISSING_RENDER_TARGET"))
        .map(|r| r.to_json().unwrap())
        .collect();
    assert_eq!(
        missing,
        [
            r#"{"code":"ERR_MISSING_RENDER_TARGET","backend":"webgpu","stage":"render","kind":"mrt","pass":"p","output":"absent"}"#
        ]
    );
}

#[test]
fn compute_output_buffer_is_copied_to_the_output() {
    let src = r#"
        struct Params { width: f32, value: f32, _a: f32, _b: f32, }
        @group(0) @binding(0) var<storage, read_write> output_buffer: array<f32>;
        @group(0) @binding(1) var<uniform> params: Params;
        @compute @workgroup_size(8, 8, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let w = u32(params.width);
            let i = (id.y * w + id.x) * 4u;
            output_buffer[i] = params.value;
            output_buffer[i + 1u] = 0.0;
            output_buffer[i + 2u] = f32(id.x) / 8.0;
            output_buffer[i + 3u] = 1.0;
        }"#;
    let g = graph(
        r#"[{"id":"c","program":"comp","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{"value":0.5}}]"#,
        &format!(r#"{{"comp":{{"wgsl":{}}}}}"#, wgsl(src)),
        "{}",
    );
    let (_, px) = render(g, 8, 1);
    assert_eq!(&px[..4], &[128, 0, 0, 255]);
    // x = 4 -> 0.5 in the blue channel.
    assert_eq!(&px[16..20], &[128, 0, 128, 255]);
}

#[test]
fn reference_json_nulls_in_uniforms_decode_as_nan() {
    let g = Graph::from_reference_json(
        r#"{"passes":[{"id":"p","program":"x","uniforms":{"t":null,"v":[1,null]}}],"programs":{}}"#,
    )
    .unwrap();
    let u = g.passes[0].get("uniforms").unwrap();
    assert!(u.get("t").as_f64().unwrap().is_nan());
    assert!(u.get("v").at(1).as_f64().unwrap().is_nan());
    assert_eq!(u.get("v").at(0), &Value::Number(1.0));
}

#[test]
fn texture_pooling_shares_storage_between_disjoint_lifetimes() {
    // A and C share physical slot phys_0 (disjoint lifetimes), B is alone. With
    // `texturePooling`, C aliases A's backend texture; without it every virtual
    // texture owns its record.
    let fill = r#"
        @group(0) @binding(0) var<uniform> color: vec4<f32>;
        @fragment fn main() -> @location(0) vec4<f32> { return color; }"#;
    let copy = r#"
        @group(0) @binding(0) var src: texture_2d<f32>;
        @group(0) @binding(1) var samp: sampler;
        @fragment fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
            return textureSample(src, samp, pos.xy / vec2<f32>(textureDimensions(src)));
        }"#;
    let json = format!(
        r#"{{"id":"t","source":"","renderSurface":"o0","mediaSteps":[],
            "passes":[
              {{"id":"a","program":"fill","inputs":{{}},"outputs":{{"color":"node_a"}},"uniforms":{{"color":[0.5,0.25,0,1]}}}},
              {{"id":"b","program":"copy","inputs":{{"src":"node_a"}},"outputs":{{"color":"node_b"}},"uniforms":{{}}}},
              {{"id":"c","program":"copy","inputs":{{"src":"node_b"}},"outputs":{{"color":"node_c"}},"uniforms":{{}}}},
              {{"id":"d","program":"copy","inputs":{{"src":"node_c"}},"outputs":{{"color":"global_o0"}},"uniforms":{{}}}}],
            "programs":{{"fill":{{"wgsl":{}}},"copy":{{"wgsl":{}}}}},
            "allocations":{{"node_a":"phys_0","node_b":"phys_1","node_c":"phys_0"}},
            "textures":{{
              "node_a":{{"width":"screen","height":"screen","format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}},
              "node_b":{{"width":"screen","height":"screen","format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}},
              "node_c":{{"width":"screen","height":"screen","format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}}}}}}"#,
        wgsl(fill),
        wgsl(copy)
    );
    let device = device();
    for pooling in [false, true] {
        let graph = Graph::from_json(&json).unwrap();
        let mut renderer = Renderer::new(
            &device,
            graph,
            4,
            4,
            RendererOptions {
                texture_pooling: pooling,
                ..Default::default()
            },
        )
        .unwrap();
        renderer.render(0.25).unwrap();
        let out = renderer.read_output().unwrap();
        assert_eq!(&out.data[..4], &[128, 64, 0, 255]);
        assert_eq!(renderer.device_errors(), 0);
        let plan = renderer.pipeline().get_resource_plan();
        assert_eq!(plan.pooling, pooling);
        if pooling {
            assert_eq!(
                plan.shared_textures,
                vec![vec!["node_a".to_owned(), "node_c".to_owned()]]
            );
        } else {
            assert!(plan.shared_textures.is_empty());
            assert_eq!(plan.textures.len(), 3);
        }
    }
}

#[test]
fn render_cubemap_renders_each_face_basis() {
    // The forward column of `cubeBasis` (a mat3x3 single-value uniform, packed as
    // three vec4 columns) mapped from [-1, 1] to [0, 1].
    let src = r#"
        @group(0) @binding(0) var<uniform> cubeBasis: mat3x3<f32>;
        @fragment fn main() -> @location(0) vec4<f32> {
            return vec4<f32>(cubeBasis[2] * 0.5 + vec3<f32>(0.5), 1.0);
        }"#;
    let g = graph(
        r#"[{"id":"p","program":"face","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{}}]"#,
        &format!(r#"{{"face":{{"wgsl":{}}}}}"#, wgsl(src)),
        "{}",
    );
    let device = device();
    let mut renderer = Renderer::new(&device, g, 4, 4, RendererOptions::default()).unwrap();
    let faces = renderer
        .pipeline_mut()
        .render_cubemap(2.0, "o0", 0.25)
        .unwrap();
    let firsts: Vec<[u8; 4]> = faces
        .iter()
        .map(|f| {
            assert_eq!((f.width, f.height), (2, 2));
            f.data[..4].try_into().unwrap()
        })
        .collect();
    assert_eq!(
        firsts,
        vec![
            [255, 128, 128, 255],
            [0, 128, 128, 255],
            [128, 255, 128, 255],
            [128, 0, 128, 255],
            [128, 128, 255, 255],
            [128, 128, 0, 255],
        ]
    );
    // The pipeline returns to its previous size.
    let out = renderer.read_output().unwrap();
    assert_eq!((out.width, out.height), (4, 4));
    assert_eq!(renderer.device_errors(), 0);
}

#[test]
fn texture_output_passes_honor_authored_viewport_boxes() {
    // Upstream test_pass_viewport_render.mjs: a base pass fills the target and
    // an inset pass with an authored viewport box (clear: false) writes only
    // inside it; omitted and zero origins resolve to (0, 0), not (1, 1), and
    // the resolved box takes precedence over the target texture's full size.
    let blue = r#"struct Params { color: vec4<f32>, }
        @group(0) @binding(0) var<uniform> params: Params;
        @fragment fn main() -> @location(0) vec4<f32> { return params.color; }"#;
    let red = r#"struct Params { gain: f32, }
        @group(0) @binding(0) var<uniform> params: Params;
        @fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(params.gain, 0.0, 0.0, 1.0); }"#;
    let cases = [
        (
            r#"{"x": 0, "y": 0, "width": 32, "height": 32}"#,
            0usize,
            0usize,
            32usize,
            32usize,
        ),
        (r#"{"width": 20, "height": 16}"#, 0, 0, 20, 16),
        (
            r#"{"x": 8, "y": 12, "width": 24, "height": 20}"#,
            8,
            12,
            24,
            20,
        ),
    ];
    for (viewport, x, y, w, h) in cases {
        let passes = serde_json::json!([
            {"id":"base","program":"blue","uniforms":{"color":[0.0,0.0,1.0,1.0]},"inputs":{},"outputs":{"color":"target"}},
            {"id":"inset","program":"red","clear":false,"viewport":serde_json::from_str::<serde_json::Value>(viewport).unwrap(),"uniforms":{"gain":1},"inputs":{},"outputs":{"color":"target"}}
        ]);
        let programs = serde_json::json!({"blue":{"wgsl":blue},"red":{"wgsl":red}});
        let g = graph(
            &passes.to_string(),
            &programs.to_string(),
            r#"{"target":{"width":64,"height":64,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}}"#,
        );
        let device = device();
        let mut renderer = Renderer::new(&device, g, 64, 64, RendererOptions::default()).unwrap();
        renderer.render(0.25).unwrap();
        let pixels = renderer
            .pipeline_mut()
            .backend
            .read_pixels("target")
            .unwrap()
            .data;
        assert_eq!(
            renderer.device_errors(),
            0,
            "{:?}",
            renderer.pipeline().backend.device_error_log
        );
        let mut expected = vec![0u8; 64 * 64 * 4];
        for row in 0..64usize {
            for col in 0..64usize {
                let inside = col >= x && col < x + w && row >= y && row < y + h;
                let px = if inside {
                    [255u8, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                };
                expected[(row * 64 + col) * 4..(row * 64 + col) * 4 + 4].copy_from_slice(&px);
            }
        }
        assert_eq!(pixels, expected, "viewport {viewport}");
    }
}

#[test]
fn mrt_texture_output_passes_honor_authored_viewport_boxes() {
    // Upstream test_pass_viewport_render.mjs case 4: an MRT texture-output pass
    // honors the authored viewport box on both attachments.
    let fill = r#"struct Params { color: vec4<f32>, }
        @group(0) @binding(0) var<uniform> params: Params;
        @fragment fn main() -> @location(0) vec4<f32> { return params.color; }"#;
    let mrt = r#"struct Params { gain: f32, }
        @group(0) @binding(0) var<uniform> params: Params;
        struct Out { @location(0) a: vec4<f32>, @location(1) b: vec4<f32>, }
        @fragment fn main() -> Out {
            return Out(vec4<f32>(params.gain, 0.0, 0.0, 1.0), vec4<f32>(0.0, params.gain, 0.0, 1.0));
        }"#;
    let passes = serde_json::json!([
        {"id":"fillA","program":"blue","uniforms":{"color":[0.0,0.0,1.0,1.0]},"inputs":{},"outputs":{"color":"first"}},
        {"id":"fillB","program":"cyan","uniforms":{"color":[0.0,1.0,1.0,1.0]},"inputs":{},"outputs":{"color":"second"}},
        {"id":"mrtInset","program":"mrt","drawBuffers":2,"clear":false,"viewport":{"x":4,"y":6,"width":16,"height":12},"uniforms":{"gain":1},"inputs":{},"outputs":{"a":"first","b":"second"}}
    ]);
    let programs =
        serde_json::json!({"blue":{"wgsl":fill},"cyan":{"wgsl":fill},"mrt":{"wgsl":mrt}});
    let textures = serde_json::json!({
        "first":{"width":64,"height":64,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "second":{"width":64,"height":64,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}
    });
    let g = graph(
        &passes.to_string(),
        &programs.to_string(),
        &textures.to_string(),
    );
    let device = device();
    let mut renderer = Renderer::new(&device, g, 64, 64, RendererOptions::default()).unwrap();
    renderer.render(0.25).unwrap();
    assert_eq!(
        renderer.device_errors(),
        0,
        "{:?}",
        renderer.pipeline().backend.device_error_log
    );
    let first = renderer
        .pipeline_mut()
        .backend
        .read_pixels("first")
        .unwrap()
        .data;
    let second = renderer
        .pipeline_mut()
        .backend
        .read_pixels("second")
        .unwrap()
        .data;
    for (data, inside, outside) in [
        (first, [255u8, 0, 0, 255], [0, 0, 255, 255]),
        (second, [0, 255, 0, 255], [0, 255, 255, 255]),
    ] {
        let mut expected = vec![0u8; 64 * 64 * 4];
        for row in 0..64usize {
            for col in 0..64usize {
                let in_box = col >= 4 && col < 20 && row >= 6 && row < 18;
                let px = if in_box { inside } else { outside };
                expected[(row * 64 + col) * 4..(row * 64 + col) * 4 + 4].copy_from_slice(&px);
            }
        }
        assert_eq!(data, expected);
    }
}

/// `compilePrograms()` holds the accepted programs while candidates compile,
/// and a later failure gives them back (`restorePrograms()`): the replaced
/// program of the same id stays live, and the failed candidate never lands.
#[test]
fn a_failed_compile_programs_restores_the_accepted_programs() {
    let good = r#"struct Params { color: vec4<f32>, }
        @group(0) @binding(0) var<uniform> params: Params;
        @fragment fn main() -> @location(0) vec4<f32> { return params.color; }"#;
    let bad = r#"not wgsl @fragment fn main()"#;
    let textures =
        r#"{"o0":{"width":8,"height":8,"format":"rgba8unorm","usage":["render","copySrc"]}}"#;
    let pass = |program: &str| {
        format!(
            r#"{{"id":"{program}Pass","program":"{program}","inputs":{{}},"outputs":{{"color":"o0"}}}}"#
        )
    };
    let g = graph(
        &format!("[{}]", pass("good")),
        &format!(r#"{{"good":{{"wgsl":{}}}}}"#, wgsl(good)),
        textures,
    );
    let mut pipeline = Pipeline::new(g, device().backend(), PipelineOptions::default());
    pipeline
        .init(8.0, 8.0)
        .expect("the accepted program compiles");
    let accepted = Rc::as_ptr(pipeline.backend.programs.get("good").unwrap());
    pipeline.swap_graph(graph(
        &format!("[{},{}]", pass("good"), pass("bad")),
        &format!(
            r#"{{"good":{{"wgsl":{}}},"bad":{{"wgsl":{}}}}}"#,
            wgsl(good),
            wgsl(bad)
        ),
        textures,
    ));
    assert!(pipeline.compile_programs().is_err());
    assert_eq!(
        Rc::as_ptr(pipeline.backend.programs.get("good").unwrap()),
        accepted
    );
    assert!(!pipeline.backend.programs.contains_key("bad"));
}

#[derive(Clone, Default)]
struct RecordingAsyncInit {
    recorded: Arc<Mutex<Vec<Object>>>,
}

impl AsyncInitEffect for RecordingAsyncInit {
    fn async_init(&self, context: &mut dyn AsyncInitContext) -> Result<(), String> {
        self.recorded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(context.params().clone());
        Ok(())
    }
}

fn probe_registry(recorded: Arc<Mutex<Vec<Object>>>) -> EffectRegistry {
    let mut registry = EffectRegistry::new();
    let globals = Value::from_json(
        r#"{
            "density": {"type": "float", "default": 0.5, "uniform": "density"},
            "seed": {"type": "int", "default": 1, "uniform": "seed"},
            "grain": {"type": "float", "default": 0.25, "uniform": "probeGrain"}
        }"#,
    )
    .unwrap();
    registry.register(
        "synth.asyncParamsProbe",
        EffectHooks {
            async_init: Some(Arc::new(RecordingAsyncInit { recorded })),
            globals: globals.as_object().unwrap().clone(),
            ..Default::default()
        },
    );
    registry.register("synth.asyncParamsPlain", EffectHooks::default());
    registry
}

fn probe_pass(uniforms: &str, effect_key: &str) -> String {
    serde_json::json!([{
        "id": "p",
        "effectKey": effect_key,
        "nodeId": "p1",
        "program": "base",
        "uniforms": serde_json::from_str::<serde_json::Value>(uniforms).unwrap(),
        "outputs": {"color": "target"}
    }])
    .to_string()
}

fn probe_programs(shader: &str) -> String {
    serde_json::json!({"base": {"wgsl": shader}}).to_string()
}

const PROBE_TEXTURES: &str = r#"{"target":{"width":4,"height":4,"format":"rgba16f"}}"#;
const PROBE_SHADER: &str =
    "@fragment\nfn main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";

fn assert_param(params: &Object, name: &str, expected: Value) {
    assert_eq!(params.get_or_undefined(name), &expected, "{name}");
}

#[test]
fn init_async_effects_delivers_compiled_pass_uniforms_to_async_init_params() {
    let device = device();
    let recorded: Arc<Mutex<Vec<Object>>> = Arc::default();

    let mut pipeline = Pipeline::new(
        graph(
            &probe_pass(
                r#"{"density":1,"seed":42,"probeGrain":0.75}"#,
                "synth.asyncParamsProbe",
            ),
            &probe_programs(PROBE_SHADER),
            PROBE_TEXTURES,
        ),
        device.backend(),
        PipelineOptions {
            effects: probe_registry(recorded.clone()),
            ..Default::default()
        },
    );
    pipeline.init(64.0, 64.0).unwrap();
    pipeline.wait_async_effects().unwrap();
    {
        let recorded = recorded.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            recorded.len(),
            1,
            "asyncInit must run once on initial compile"
        );
        let params = &recorded[0];
        assert_param(params, "density", Value::Number(1.0));
        assert_param(params, "seed", Value::Number(42.0));
        assert_param(params, "grain", Value::Number(0.75));
    }

    pipeline.graph.passes[0].insert(
        "uniforms",
        Value::from_json(r#"{"density":1,"seed":1}"#).unwrap(),
    );
    pipeline.init_async_effects().unwrap();
    pipeline.wait_async_effects().unwrap();
    {
        let recorded = recorded.lock().unwrap_or_else(|e| e.into_inner());
        assert!(recorded.len() >= 2, "initAsyncEffects must run again");
        let params = recorded.last().unwrap();
        assert_param(params, "seed", Value::Number(1.0));
        assert_param(params, "grain", Value::Number(0.25));
    }

    let recorded: Arc<Mutex<Vec<Object>>> = Arc::default();
    let mut pipeline = Pipeline::new(
        graph(
            &probe_pass(r#"{"seed":42}"#, "synth.asyncParamsProbe"),
            &probe_programs(PROBE_SHADER),
            PROBE_TEXTURES,
        ),
        device.backend(),
        PipelineOptions {
            effects: probe_registry(recorded.clone()),
            ..Default::default()
        },
    );
    pipeline.global_uniforms.insert("seed", Value::Number(7.0));
    pipeline.global_uniforms.insert("zoom", Value::Number(2.0));
    pipeline.init(64.0, 64.0).unwrap();
    pipeline.wait_async_effects().unwrap();
    let recorded = recorded.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(recorded.len(), 1, "asyncInit must run once");
    let params = &recorded[0];
    assert_param(params, "seed", Value::Number(42.0));
    assert_param(params, "density", Value::Number(0.5));
    assert_param(params, "grain", Value::Number(0.25));
    assert_param(params, "zoom", Value::Number(2.0));
}

#[test]
fn init_async_effects_skips_effects_without_async_init() {
    let device = device();
    let recorded: Arc<Mutex<Vec<Object>>> = Arc::default();
    let mut pipeline = Pipeline::new(
        graph(
            &probe_pass(r#"{"seed":42}"#, "synth.asyncParamsPlain"),
            &probe_programs(PROBE_SHADER),
            PROBE_TEXTURES,
        ),
        device.backend(),
        PipelineOptions {
            effects: probe_registry(recorded.clone()),
            ..Default::default()
        },
    );
    pipeline.init(64.0, 64.0).unwrap();
    pipeline.wait_async_effects().unwrap();
    assert!(
        recorded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty(),
        "a program without the async effect must not call asyncInit"
    );
}

/// An asyncInit that uploads a few images per texture, the last of which is
/// the one that must survive coalescing (`updateTexture()` per texture).
struct UploadingAsyncInit {
    per_texture: Vec<(&'static str, Vec<u8>)>,
}

impl AsyncInitEffect for UploadingAsyncInit {
    fn async_init(&self, context: &mut dyn AsyncInitContext) -> Result<(), String> {
        for (tex_name, steps) in &self.per_texture {
            for value in steps {
                if context.is_cancelled() {
                    return Ok(());
                }
                context.update_texture(
                    tex_name,
                    noisemaker_gpu::hooks::TextureImage {
                        width: 4,
                        height: 4,
                        data: vec![*value; 64],
                        flip_y: false,
                    },
                );
            }
        }
        Ok(())
    }
}

#[test]
fn async_overlay_uploads_coalesce_to_the_latest_image_per_texture() {
    let device = device();
    let mut registry = EffectRegistry::new();
    registry.register(
        "synth.asyncUpload",
        EffectHooks {
            async_init: Some(Arc::new(UploadingAsyncInit {
                per_texture: vec![("overlay", vec![1, 2, 3]), ("second", vec![7, 8])],
            })),
            ..Default::default()
        },
    );
    // The overlay textures the graph declares are real textures with copy
    // usage, so the uploads can be read back.
    // The overlay textures are node-scoped graph textures with copy usage,
    // so the uploads can be read back.
    let textures = r#"{"target":{"width":4,"height":4,"format":"rgba16f"},
        "p1_overlay":{"width":4,"height":4,"format":"rgba8unorm","usage":["copySrc","copyDst"]},
        "p1_second":{"width":4,"height":4,"format":"rgba8unorm","usage":["copySrc","copyDst"]}}"#;
    let mut pipeline = Pipeline::new(
        graph(
            &probe_pass(r#"{"seed":42}"#, "synth.asyncUpload"),
            &probe_programs(PROBE_SHADER),
            textures,
        ),
        device.backend(),
        PipelineOptions {
            effects: registry,
            ..Default::default()
        },
    );
    pipeline.init(64.0, 64.0).unwrap();
    // One settle flushes each texture once, with the latest image only.
    pipeline.wait_async_effects().unwrap();
    let pixels_of = |p: &mut Pipeline, id: &str| p.backend.read_pixels(id).unwrap().data;
    assert_eq!(pixels_of(&mut pipeline, "p1_overlay"), vec![3u8; 64]);
    assert_eq!(pixels_of(&mut pipeline, "p1_second"), vec![8u8; 64]);
    // The next frame's poll uploads nothing new: every upload is consumed.
    pipeline.render(0.25).unwrap();
    assert_eq!(pixels_of(&mut pipeline, "p1_overlay"), vec![3u8; 64]);
}

/// `swapGraph()` keeps the accepted graph's texture records alive while the
/// candidate rebuilds: a refusal mid-rebuild — after the candidate already
/// reshaped an accepted surface — hands the accepted records (handles, sizes
/// and contents) back, and reclaims only what the candidate allocated
/// (`test_webgl2_resource_lifecycle.js`).
#[test]
fn a_swap_refused_mid_rebuild_restores_the_accepted_records() {
    // Declare explicit @binding inputs so the 1.x WebGPU binding path uses the
    // reflected layout rather than createLegacyBindGroup (which intentionally
    // rejects resource-free WGSL shaders on 1.x; see
    // `shaders_without_bindings_take_the_legacy_bind_group`) and actually
    // samples the restored `global_gA` and `texA` textures during render.
    let sample_wgsl = |r: f64, g: f64, b: f64| {
        format!(
            "@group(0) @binding(0) var src: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n\
                 let s = textureSample(src, samp, pos.xy / 8.0);\n\
                 return vec4<f32>(s.rgb * 0.5 + vec3<f32>({r}, {g}, {b}) * 0.5, 1.0);\n\
             }}"
        )
    };
    let spec = |w: u32| format!(r#"{{"width":{w},"height":8,"format":"rgba8unorm"}}"#);
    let graph_a = graph(
        r#"[
            {"id":"a0","program":"prog_a","inputs":{"src":"global_gA"},"outputs":{"color":"texA"}},
            {"id":"a1","program":"prog_b","inputs":{"src":"texA"},"outputs":{"color":"o0"}}
        ]"#,
        &format!(
            r#"{{"prog_a":{{"wgsl":{}}},"prog_b":{{"wgsl":{}}}}}"#,
            wgsl(&sample_wgsl(1.0, 0.0, 0.0)),
            wgsl(&sample_wgsl(0.0, 0.0, 1.0)),
        ),
        &format!(r#"{{"texA":{tex},"global_gA":{tex}}}"#, tex = spec(8)),
    );
    // The candidate re-reads the accepted gA surface at a larger size, so a
    // refusal at the compile step catches the case where createSurfaces()
    // already reshaped an accepted surface before the candidate threw.
    let graph_b = graph(
        r#"[
            {"id":"b0","program":"prog_c","inputs":{"src":"global_gB"},"outputs":{"color":"texB"}},
            {"id":"b1","program":"prog_b","inputs":{"src":"texB"},"outputs":{"color":"o0"}},
            {"id":"b2","program":"prog_a","inputs":{"src":"global_gA"},"outputs":{"color":"o1"}}
        ]"#,
        &format!(
            r#"{{"prog_c":{{"wgsl":{}}},"prog_b":{{"wgsl":{}}},"prog_a":{{"wgsl":{}}}}}"#,
            wgsl("this is invalid WGSL"),
            wgsl(&sample_wgsl(0.0, 0.0, 1.0)),
            wgsl(&sample_wgsl(1.0, 0.0, 0.0)),
        ),
        &format!(
            r#"{{"texB":{small},"global_gB":{small},"global_gA":{large}}}"#,
            small = spec(8),
            large = spec(16)
        ),
    );

    let device = device();
    let mut pipeline = Pipeline::new(graph_a, device.backend(), PipelineOptions::default());
    pipeline
        .init(8.0, 8.0)
        .expect("the accepted graph compiles");
    let accepted_tex_a = pipeline.backend.textures["texA"].clone();
    let accepted_read = pipeline.backend.textures["global_gA_read"].clone();
    let accepted_write = pipeline.backend.textures["global_gA_write"].clone();
    let pattern: Vec<u8> = [90, 30, 60, 255]
        .into_iter()
        .collect::<Vec<u8>>()
        .repeat(64);
    pipeline
        .backend
        .update_texture_from_rgba8("global_gA_read", 8, 8, &pattern, false)
        .unwrap();
    let accepted_programs: Vec<(String, usize)> = pipeline
        .backend
        .programs
        .iter()
        .map(|(id, program)| (id.clone(), Rc::as_ptr(program) as usize))
        .collect();

    assert!(
        pipeline.recompile_graph(graph_b).is_err(),
        "the swap must refuse: the candidate's program cannot compile"
    );
    assert_eq!(
        pipeline.backend.textures["texA"].width, 8.0,
        "the accepted texA record must be handed back"
    );
    assert!(Rc::ptr_eq(
        &accepted_tex_a,
        &pipeline.backend.textures["texA"]
    ));
    assert!(Rc::ptr_eq(
        &accepted_read,
        &pipeline.backend.textures["global_gA_read"]
    ));
    assert!(Rc::ptr_eq(
        &accepted_write,
        &pipeline.backend.textures["global_gA_write"]
    ));
    assert_eq!(
        pipeline.backend.textures["global_gA_read"].width, 8.0,
        "the accepted surface must be back at its accepted size"
    );
    assert_eq!(
        pipeline.backend.read_pixels("global_gA_read").unwrap().data,
        pattern,
        "the accepted surface contents must survive the refusal"
    );
    assert!(
        !pipeline.backend.textures.contains_key("texB")
            && !pipeline.backend.textures.contains_key("global_gB_read")
            && !pipeline.backend.textures.contains_key("global_gB_write"),
        "textures the refused candidate allocated must be reclaimed"
    );
    assert!(
        !pipeline.backend.programs.contains_key("prog_c"),
        "a program no accepted pass renders with must be released after a refusal"
    );
    let programs_after: Vec<(String, usize)> = pipeline
        .backend
        .programs
        .iter()
        .map(|(id, program)| (id.clone(), Rc::as_ptr(program) as usize))
        .collect();
    let sorted = |mut v: Vec<(String, usize)>| {
        v.sort();
        v
    };
    assert_eq!(
        sorted(programs_after),
        sorted(accepted_programs),
        "accepted programs must survive the refusal"
    );
    assert!(
        pipeline.surfaces.contains_key("gA") && !pipeline.surfaces.contains_key("gB"),
        "the accepted surface entry must survive and the candidate's dropped"
    );
    pipeline.render(0.25).unwrap();
    assert_eq!(pipeline.backend.device_errors(), 0);
}

/// `resize()` configures the sinks before it creates surfaces and textures,
/// so a failed `init()` leaves configured sinks behind that a dropping
/// caller would never close; `init()` disposes on this path and keeps the
/// original error.
#[test]
fn a_failed_init_closes_the_sinks_it_configured() {
    use noisemaker_gpu::backend::WebGpuBackend;
    use noisemaker_gpu::sink::{Sink, SinkDescriptor};
    use std::cell::Cell;

    struct RecordingSink {
        closed: Rc<Cell<bool>>,
    }
    impl Sink for RecordingSink {
        fn configure(&mut self, _: &SinkDescriptor) -> Result<(), String> {
            Ok(())
        }
        fn submit(
            &mut self,
            _: &mut WebGpuBackend,
            _: &str,
            _: f64,
        ) -> Result<Option<bool>, String> {
            Ok(Some(true))
        }
        fn close(&mut self) -> Result<(), String> {
            self.closed.set(true);
            Ok(())
        }
        fn on_error(&mut self, _: &str) -> Result<(), String> {
            Ok(())
        }
    }

    let closed = Rc::new(Cell::new(false));
    let device = device();
    let mut pipeline = Pipeline::new(
        graph(
            r#"[{"id":"p","program":"base","outputs":{"color":"target"}}]"#,
            &probe_programs(PROBE_SHADER),
            // The declared texture has an invalid format, so surface creation
            // fails after the sinks are configured.
            r#"{"target":{"width":4,"height":4,"format":"bogus"}}"#,
        ),
        device.backend(),
        PipelineOptions::default(),
    );
    pipeline
        .sink_manager
        .add(Box::new(RecordingSink {
            closed: closed.clone(),
        }))
        .unwrap();
    pipeline
        .init(64.0, 64.0)
        .expect_err("the invalid texture format fails init");
    assert!(
        closed.get(),
        "the failed init closes the sinks it configured"
    );
}
