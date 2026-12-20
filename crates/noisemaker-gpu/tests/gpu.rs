//! GPU integration tests: small graphs rendered on the device, checking the
//! reference behaviors end to end (uniform packing, mip regeneration order,
//! persistent textures, compute output buffers, readback conversion).

use noisemaker_gpu::{GpuDevice, Graph, Object, Renderer, RendererOptions, Value};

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
fn oversized_declared_uniform_buffer_is_rejected_before_device_allocation() {
    let source = r#"
        struct Uniforms { data: vec4<f32> };
        @group(0) @binding(0) var<uniform> uniforms: Uniforms;
        @fragment fn main() -> @location(0) vec4<f32> { return uniforms.data; }
    "#;
    let g = graph(
        r#"[{"id":"p","program":"prog","inputs":{},"outputs":{"color":"global_o0"},
             "uniforms":{"color":[0.25,0.5,0.75,1.0]}}]"#,
        &format!(
            r#"{{"prog":{{"wgsl":{},"uniformLayout":{{"color":{{"slot":0,"components":"xyzw"}}}}}}}}"#,
            wgsl(source)
        ),
        "{}",
    );
    let device = device();
    let mut renderer = Renderer::new(&device, g, 4, 4, RendererOptions::default()).unwrap();
    for declared in [9_007_199_254_740_992.0, 18446744073709551616.0, 1.6e21] {
        std::rc::Rc::get_mut(
            renderer
                .pipeline_mut()
                .backend
                .programs
                .get_mut("prog")
                .unwrap(),
        )
        .unwrap()
        .declared_uniform_buffer_size = declared;
        assert!(matches!(
            renderer.render(0.0),
            Err(noisemaker_gpu::RenderError::Js(message)) if message.starts_with("TypeError:")
        ));
        assert_eq!(renderer.device_errors(), 0);
    }
    std::rc::Rc::get_mut(
        renderer
            .pipeline_mut()
            .backend
            .programs
            .get_mut("prog")
            .unwrap(),
    )
    .unwrap()
    .declared_uniform_buffer_size = 16.0;
    renderer.render(0.0).unwrap();
    assert_eq!(
        renderer.read_output().unwrap().data,
        [64, 128, 191, 255].repeat(16)
    );
    assert_eq!(renderer.device_errors(), 0);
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
fn feedback_surface_holds_between_fixed_steps_and_advances_on_paused_edit() {
    let step = r#"
        @group(0) @binding(0) var src: texture_2d<f32>;
        @fragment fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
            let previous = textureLoad(src, vec2<i32>(pos.xy), 0).r;
            return vec4<f32>(previous + 0.125, 0.0, 0.0, 1.0);
        }"#;
    let draw = r#"
        struct DrawUniforms { gain: vec4<f32> };
        @group(0) @binding(0) var src: texture_2d<f32>;
        @group(0) @binding(1) var<uniform> uniforms: DrawUniforms;
        @fragment fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
            return textureLoad(src, vec2<i32>(pos.xy), 0) * uniforms.gain.x;
        }"#;
    let g = graph(
        r#"[{"id":"step","program":"step","inputs":{"src":"global_o1"},
             "outputs":{"color":"global_o1"},"uniforms":{}},
            {"id":"draw","program":"draw","inputs":{"src":"global_o1"},
             "outputs":{"color":"global_o0"},"uniforms":{"gain":[1,0,0,0]}}]"#,
        &format!(
            r#"{{"step":{{"wgsl":{}}},"draw":{{"wgsl":{}}}}}"#,
            wgsl(step),
            wgsl(draw)
        ),
        "{}",
    );
    let device = device();
    let mut renderer = Renderer::new(&device, g, 4, 4, RendererOptions::default()).unwrap();
    let check = |renderer: &mut Renderer, time, red| {
        renderer.render(time).unwrap();
        assert_eq!(
            &renderer.read_output().unwrap().data[..4],
            &[red, 0, 0, 255]
        );
    };

    let set_draw_uniform_buffer_size = |renderer: &mut Renderer, size| {
        let draw = renderer
            .pipeline_mut()
            .backend
            .programs
            .get_mut("draw")
            .unwrap();
        std::rc::Rc::get_mut(draw)
            .unwrap()
            .declared_uniform_buffer_size = size;
    };
    // A draw error submits the recorded step without publishing its surface.
    set_draw_uniform_buffer_size(&mut renderer, 9_007_199_254_740_992.0);
    assert!(matches!(
        renderer.render(0.25),
        Err(noisemaker_gpu::RenderError::Js(message)) if message.starts_with("TypeError:")
    ));
    set_draw_uniform_buffer_size(&mut renderer, 16.0);
    let step_buffer = renderer.read_pixels("global_o1_write").unwrap();
    assert_eq!(&step_buffer.data[..4], &[32, 0, 0, 255]);
    renderer.render(0.25).unwrap();
    assert_eq!(&renderer.read_output().unwrap().data[..4], &[0, 0, 0, 0]);

    renderer.pipeline_mut().mark_edit();
    check(&mut renderer, 0.25, 32);
    check(&mut renderer, 0.25, 32);
    renderer.pipeline_mut().set_loop_running(true);
    renderer.pipeline_mut().mark_edit();
    check(&mut renderer, 0.25, 32);
    renderer.pipeline_mut().set_loop_running(false);
    renderer.pipeline_mut().mark_edit();
    check(&mut renderer, 0.25, 64);
    check(&mut renderer, 0.25, 64);
    check(&mut renderer, 0.254, 128);
    assert_eq!(renderer.device_errors(), 0);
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

/// The pixel at `(x, y)` of a `width`-wide RGBA readback.
fn texel(data: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let i = (y * width + x) * 4;
    data[i..i + 4].try_into().unwrap()
}

/// Render one frame and return the renderer, asserting that the device logged
/// no validation errors.
fn render_once(graph: Graph, size: u32) -> Renderer {
    let device = device();
    let mut renderer =
        Renderer::new(&device, graph, size, size, RendererOptions::default()).unwrap();
    renderer.render(0.25).unwrap();
    assert_eq!(
        renderer.device_errors(),
        0,
        "{:#?}",
        renderer.pipeline().backend.device_error_log
    );
    renderer
}

/// The `viewportResolved` the pipeline recorded on pass `id`.
fn resolved_viewport(renderer: &Renderer, id: &str) -> Value {
    renderer
        .pipeline()
        .graph
        .passes
        .iter()
        .find(|p| p.get("id").and_then(|v| v.as_str()) == Some(id))
        .and_then(|p| p.get("viewportResolved"))
        .cloned()
        .expect("a resolved viewport")
}

const FILL_WGSL: &str = r#"
    @group(0) @binding(0) var<uniform> color: vec4<f32>;
    @fragment fn main() -> @location(0) vec4<f32> { return color; }"#;

const MRT_FILL_WGSL: &str = r#"
    @group(0) @binding(0) var<uniform> color: vec4<f32>;
    struct Out { @location(0) a: vec4<f32>, @location(1) b: vec4<f32>, }
    @fragment fn main() -> Out { return Out(color, color); }"#;

const VOLUME_FILL_WGSL: &str = r#"
    struct Params { color: vec4<f32>, volumeSize: f32, _a: f32, _b: f32, }
    @group(0) @binding(0) var<uniform> params: Params;
    @fragment fn main() -> @location(0) vec4<f32> { return params.color; }"#;

/// `node_canvas`: a screen-sized texture the two fill passes write in order.
const CANVAS: &str = r#"{"node_canvas":{"width":"screen","height":"screen","format":"rgba16f",
    "usage":["render","sample","copySrc","copyDst"]}}"#;

#[test]
fn single_output_numeric_viewport_limits_rasterization() {
    // Pass `a` fills the whole 64x64 canvas red; pass `b` fills green with
    // `clear: false` and `{ x: 0, y: 0, w: 32, h: 32 }`, so the top-left 32x32
    // rectangle turns green and the red outside it survives.
    let g = graph(
        r#"[{"id":"a","program":"fill","inputs":{},"outputs":{"color":"node_canvas"},"uniforms":{"color":[1,0,0,1]},"clear":true},
            {"id":"b","program":"fill","inputs":{},"outputs":{"color":"node_canvas"},"uniforms":{"color":[0,1,0,1]},"clear":false,"viewport":{"x":0,"y":0,"w":32,"h":32}},
            {"id":"c","program":"fill","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{"color":[0,0,1,1]},"clear":true}]"#,
        &format!(r#"{{"fill":{{"wgsl":{}}}}}"#, wgsl(FILL_WGSL)),
        CANVAS,
    );
    let mut renderer = render_once(g, 64);
    let px = renderer
        .pipeline_mut()
        .backend
        .read_pixels("node_canvas")
        .unwrap();
    assert_eq!(
        texel(&px.data, 64, 8, 8),
        [0, 255, 0, 255],
        "inside viewport"
    );
    assert_eq!(
        texel(&px.data, 64, 31, 31),
        [0, 255, 0, 255],
        "last texel inside"
    );
    assert_eq!(
        texel(&px.data, 64, 48, 48),
        [255, 0, 0, 255],
        "outside viewport"
    );
    assert_eq!(texel(&px.data, 64, 40, 8), [255, 0, 0, 255], "right of it");
    assert_eq!(texel(&px.data, 64, 8, 40), [255, 0, 0, 255], "below it");
}

#[test]
fn single_output_dimension_grammar_viewport_limits_rasterization() {
    // `{ width: "50%", height: "50%" }` resolves to origin 0, not 1, with a
    // 32x32 extent at 64x64.
    let g = graph(
        r#"[{"id":"a","program":"fill","inputs":{},"outputs":{"color":"node_canvas"},"uniforms":{"color":[1,0,0,1]},"clear":true},
            {"id":"b","program":"fill","inputs":{},"outputs":{"color":"node_canvas"},"uniforms":{"color":[0,1,0,1]},"clear":false,"viewport":{"width":"50%","height":"50%"}},
            {"id":"c","program":"fill","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{"color":[0,0,1,1]},"clear":true}]"#,
        &format!(r#"{{"fill":{{"wgsl":{}}}}}"#, wgsl(FILL_WGSL)),
        CANVAS,
    );
    let mut renderer = render_once(g, 64);
    let resolved = resolved_viewport(&renderer, "b");
    assert_eq!(resolved.get("x").as_f64(), Some(0.0), "{resolved:?}");
    assert_eq!(resolved.get("y").as_f64(), Some(0.0), "{resolved:?}");
    assert_eq!(resolved.get("w").as_f64(), Some(32.0), "{resolved:?}");
    assert_eq!(resolved.get("h").as_f64(), Some(32.0), "{resolved:?}");
    let px = renderer
        .pipeline_mut()
        .backend
        .read_pixels("node_canvas")
        .unwrap();
    assert_eq!(
        texel(&px.data, 64, 8, 8),
        [0, 255, 0, 255],
        "inside viewport"
    );
    assert_eq!(
        texel(&px.data, 64, 48, 48),
        [255, 0, 0, 255],
        "outside viewport"
    );
}

#[test]
fn numeric_viewport_replaced_by_dimension_viewport_reresolves() {
    // The same pass first carries a numeric viewport and then a dimension
    // expression. The second resolution must recompute from the new spec, not
    // return the numeric pass-through recorded for the first one.
    let g = graph(
        r#"[{"id":"a","program":"fill","inputs":{},"outputs":{"color":"node_canvas"},"uniforms":{"color":[1,0,0,1]},"clear":true},
            {"id":"b","program":"fill","inputs":{},"outputs":{"color":"node_canvas"},"uniforms":{"color":[0,1,0,1]},"clear":false,"viewport":{"x":4,"y":5,"w":8,"h":8}},
            {"id":"c","program":"fill","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{"color":[0,0,1,1]},"clear":true}]"#,
        &format!(r#"{{"fill":{{"wgsl":{}}}}}"#, wgsl(FILL_WGSL)),
        CANVAS,
    );
    let mut renderer = render_once(g, 64);
    let numeric = resolved_viewport(&renderer, "b");
    assert_eq!(numeric.get("x").as_f64(), Some(4.0), "{numeric:?}");
    assert_eq!(numeric.get("y").as_f64(), Some(5.0), "{numeric:?}");
    assert_eq!(numeric.get("w").as_f64(), Some(8.0), "{numeric:?}");
    assert_eq!(numeric.get("h").as_f64(), Some(8.0), "{numeric:?}");

    let index = renderer
        .pipeline()
        .graph
        .passes
        .iter()
        .position(|p| p.get("id").and_then(|v| v.as_str()) == Some("b"))
        .expect("pass b");
    let mut replacement = Object::new();
    replacement.insert("width", Value::from("50%"));
    replacement.insert("height", Value::from("50%"));
    renderer.pipeline_mut().graph.passes[index].insert("viewport", Value::Object(replacement));

    renderer.render(0.25).unwrap();
    let resolved = resolved_viewport(&renderer, "b");
    assert_eq!(resolved.get("x").as_f64(), Some(0.0), "{resolved:?}");
    assert_eq!(resolved.get("y").as_f64(), Some(0.0), "{resolved:?}");
    assert_eq!(resolved.get("w").as_f64(), Some(32.0), "{resolved:?}");
    assert_eq!(resolved.get("h").as_f64(), Some(32.0), "{resolved:?}");
    let px = renderer
        .pipeline_mut()
        .backend
        .read_pixels("node_canvas")
        .unwrap();
    assert_eq!(
        texel(&px.data, 64, 8, 8),
        [0, 255, 0, 255],
        "inside the new viewport"
    );
    assert_eq!(
        texel(&px.data, 64, 48, 48),
        [255, 0, 0, 255],
        "outside the new viewport"
    );
    assert_eq!(
        texel(&px.data, 64, 40, 8),
        [255, 0, 0, 255],
        "right of the new viewport"
    );
    assert_eq!(renderer.device_errors(), 0);
}

#[test]
fn mrt_partial_viewport_preserves_attachment_contents() {
    // Both attachments keep the red of the clearing pass outside the 32x32
    // viewport of the second MRT pass.
    let textures = r#"{"first":{"width":64,"height":64,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "second":{"width":64,"height":64,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}}"#;
    let g = graph(
        r#"[{"id":"a","program":"mrt","inputs":{},"outputs":{"a":"first","b":"second"},"uniforms":{"color":[1,0,0,1]},"clear":true,"drawBuffers":2},
            {"id":"b","program":"mrt","inputs":{},"outputs":{"a":"first","b":"second"},"uniforms":{"color":[0,1,0,1]},"clear":false,"drawBuffers":2,"viewport":{"x":0,"y":0,"w":32,"h":32}},
            {"id":"c","program":"fill","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{"color":[0,0,1,1]},"clear":true}]"#,
        &format!(
            r#"{{"mrt":{{"wgsl":{}}},"fill":{{"wgsl":{}}}}}"#,
            wgsl(MRT_FILL_WGSL),
            wgsl(FILL_WGSL)
        ),
        textures,
    );
    let mut renderer = render_once(g, 64);
    for id in ["first", "second"] {
        let px = renderer.pipeline_mut().backend.read_pixels(id).unwrap();
        assert_eq!(texel(&px.data, 64, 8, 8), [0, 255, 0, 255], "{id} inside");
        assert_eq!(
            texel(&px.data, 64, 48, 48),
            [255, 0, 0, 255],
            "{id} outside"
        );
    }
}

/// A vertex shader that draws a full-target triangle in a mesh-space winding
/// and a `@location(0)` red tint that identifies a drawn fragment.
///
/// The shader negates clip-space Y exactly as the authority's mesh vertex
/// shaders do (`out.position = vec4(position.x, -position.y, ...)`), so a
/// mesh-space counter-clockwise triangle is the front face WebGL2 culls with
/// `frontFace(CCW)` and WebGPU spells `'cw'`.
fn cull_test_vertex(winding: &str) -> String {
    let coords = if winding == "cw" {
        "vec2(-1.0,-1.0), vec2(-1.0,3.0), vec2(3.0,-1.0)"
    } else {
        "vec2(-1.0,-1.0), vec2(3.0,-1.0), vec2(-1.0,3.0)"
    };
    format!(
        r#"struct VSOut {{ @builtin(position) pos: vec4<f32>, @location(0) tint: vec3<f32>, }}
        @vertex fn vs(@builtin(vertex_index) i: u32) -> VSOut {{
            var p = array<vec2<f32>,3>({coords});
            var out: VSOut;
            out.pos = vec4<f32>(p[i].x, -p[i].y, 0.5, 1.0);
            out.tint = vec3<f32>(1.0, 0.0, 0.0);
            return out;
        }}"#
    )
}

const CULL_FRAGMENT_WGSL: &str = r#"struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) tint: vec3<f32>, }
    @group(0) @binding(0) var<uniform> level: f32;
    @fragment fn fs(in: VSOut) -> @location(0) vec4<f32> { return vec4<f32>(in.tint * level, 1.0); }"#;

/// Whether a drawn target holds the cull test's red tint at its centre. A
/// culled target keeps the cleared (transparent) colour.
fn filled(renderer: &mut Renderer, id: &str, size: u32) -> bool {
    let px = renderer.pipeline_mut().backend.read_pixels(id).unwrap();
    let center = texel(
        &px.data,
        size as usize,
        (size / 2) as usize,
        (size / 2) as usize,
    );
    if center == [0, 0, 0, 0] {
        false
    } else {
        assert_eq!(center, [255, 0, 0, 255], "{id} centre");
        true
    }
}

#[test]
fn single_output_triangle_clear_false_preserves_depth() {
    // Single-output `drawMode: "triangles"` passes write to the same target:
    // the far pass must keep the near pass's depth and lose the depth test, so
    // the near colour survives. With `clear: false` the colour attachment
    // loads the near pass's output too.
    let vertex = r#"struct Params { depth: f32, color: f32, }
        @group(0) @binding(0) var<uniform> params: Params;
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
            let p = array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),vec2<f32>(3.0,-1.0),vec2<f32>(-1.0,3.0));
            // Mesh-space counter-clockwise order is the front face once the
            // authority's clip-space Y flip is applied.
            return vec4<f32>(p[i].x, -p[i].y, params.depth, 1.0);
        }"#;
    let fragment = r#"struct Params { depth: f32, color: f32, }
        @group(0) @binding(0) var<uniform> params: Params;
        @fragment fn fs() -> @location(0) vec4<f32> {
            return vec4<f32>(params.color, 0.0, 0.0, 1.0);
        }"#;
    let g = graph(
        r#"[{"id":"near","program":"prog","drawMode":"triangles","count":3,"clear":true,"inputs":{},"outputs":{"color":"target"},"uniforms":{"depth":0.2,"color":0.25}},
            {"id":"far","program":"prog","drawMode":"triangles","count":3,"clear":false,"inputs":{},"outputs":{"color":"target"},"uniforms":{"depth":0.8,"color":0.75}}]"#,
        &format!(
            r#"{{"prog":{{"wgsl":{},"vertexWGSL":{},"vertexEntryPoint":"vs","fragmentEntryPoint":"fs"}}}}"#,
            wgsl(fragment),
            wgsl(vertex)
        ),
        r#"{"target":{"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}}"#,
    );
    let mut renderer = render_once(g, 4);
    let px = renderer
        .pipeline_mut()
        .backend
        .read_pixels("target")
        .unwrap();
    assert_eq!(
        texel(&px.data, 4, 2, 2),
        [64, 0, 0, 255],
        "the far pass overwrote the near pass"
    );
}

#[test]
fn single_output_triangle_passes_honor_cull_mode() {
    // Each cull mode gets its own pass, drawing the same triangle in each
    // winding to its own target. `none` draws each winding, the path default
    // matches an explicit `back` (clockwise front faces), and `front` draws the
    // other winding.
    let modes = ["default", "none", "front", "back"];
    let textures = serde_json::json!({
        "default_cw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "default_ccw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "none_cw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "none_ccw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "front_cw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "front_ccw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "back_cw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "back_ccw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}
    });
    let mut passes = Vec::new();
    for mode in modes {
        for winding in ["cw", "ccw"] {
            let mut pass = serde_json::json!({
                "id": format!("{mode}_{winding}"),
                "program": format!("{mode}_{winding}"),
                "drawMode": "triangles",
                "count": 3,
                "clear": true,
                "inputs": {},
                "outputs": {"color": format!("{mode}_{winding}")},
                "uniforms": {"level": 1.0}
            });
            if mode != "default" {
                pass["cullMode"] = serde_json::json!(mode);
            }
            passes.push(pass);
        }
    }
    let mut programs = serde_json::Map::new();
    for mode in modes {
        for winding in ["cw", "ccw"] {
            programs.insert(
                format!("{mode}_{winding}"),
                serde_json::json!({
                    "wgsl": CULL_FRAGMENT_WGSL,
                    "vertexWGSL": cull_test_vertex(winding),
                    "vertexEntryPoint": "vs",
                    "fragmentEntryPoint": "fs"
                }),
            );
        }
    }
    let g = graph(
        &serde_json::to_string(&passes).unwrap(),
        &serde_json::to_string(&programs).unwrap(),
        &textures.to_string(),
    );
    let mut renderer = render_once(g, 4);
    // The windings are mesh-space orders under the authority's clip-space Y
    // flip, so the mesh-space counter-clockwise triangle is the reference's
    // front face (`'cw'` in WebGPU). The 3D path default (`back`) keeps it.
    assert!(
        filled(&mut renderer, "none_cw", 4),
        "cullMode 'none' culled the back face"
    );
    assert!(
        filled(&mut renderer, "none_ccw", 4),
        "cullMode 'none' culled the front face"
    );
    assert!(
        !filled(&mut renderer, "default_cw", 4),
        "the 3D path default kept the back face"
    );
    assert!(
        filled(&mut renderer, "default_ccw", 4),
        "the 3D path default culled the front face"
    );
    assert!(
        !filled(&mut renderer, "back_cw", 4),
        "cullMode 'back' kept the back face"
    );
    assert!(
        filled(&mut renderer, "back_ccw", 4),
        "cullMode 'back' culled the front face"
    );
    assert!(
        filled(&mut renderer, "front_cw", 4),
        "cullMode 'front' culled the back face"
    );
    assert!(
        !filled(&mut renderer, "front_ccw", 4),
        "cullMode 'front' kept the front face"
    );
}

#[test]
fn triangle_passes_sharing_a_program_keep_distinct_cull_modes() {
    // The pipeline cache key carries the resolved cull mode, so passes that
    // share a program still get the pipeline their own `cullMode` selects.
    let textures = serde_json::json!({
        "shared_default": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "shared_none": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "shared_front": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "shared_back": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}
    });
    let modes = [
        ("shared_default", None),
        ("shared_none", Some("none")),
        ("shared_front", Some("front")),
        ("shared_back", Some("back")),
    ];
    let passes = modes
        .iter()
        .map(|(id, mode)| {
            let mut pass = serde_json::json!({
                "id": id,
                "program": "shared",
                "drawMode": "triangles",
                "count": 3,
                "clear": true,
                "inputs": {},
                "outputs": {"color": id},
                "uniforms": {"level": 1.0}
            });
            if let Some(mode) = mode {
                pass["cullMode"] = serde_json::json!(mode);
            }
            pass
        })
        .collect::<Vec<_>>();
    let programs = serde_json::json!({
        "shared": {
            "wgsl": CULL_FRAGMENT_WGSL,
            "vertexWGSL": cull_test_vertex("cw"),
            "vertexEntryPoint": "vs",
            "fragmentEntryPoint": "fs"
        }
    });
    let g = graph(
        &serde_json::to_string(&passes).unwrap(),
        &programs.to_string(),
        &textures.to_string(),
    );
    let mut renderer = render_once(g, 4);
    // Mesh-space `cw` is the reference's back face, so the default and `back`
    // cull it and `none` and `front` keep it.
    assert!(
        !filled(&mut renderer, "shared_default", 4),
        "the 3D path default kept the back face"
    );
    assert!(
        filled(&mut renderer, "shared_none", 4),
        "cullMode 'none' culled the back face"
    );
    assert!(
        filled(&mut renderer, "shared_front", 4),
        "cullMode 'front' culled the back face"
    );
    assert!(
        !filled(&mut renderer, "shared_back", 4),
        "cullMode 'back' kept the back face"
    );
}

#[test]
fn mrt_triangle_passes_honor_cull_mode() {
    // The MRT path defaults to no culling and applies `cullMode` when the pass
    // supplies it, with clockwise front faces.
    let textures = serde_json::json!({
        "default_cw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "default_ccw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "back_cw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "back_ccw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "front_cw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]},
        "front_ccw": {"width":4,"height":4,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}
    });
    let vertex = |winding: &str| {
        let coords = if winding == "cw" {
            "vec2(-1.0,-1.0), vec2(-1.0,3.0), vec2(3.0,-1.0)"
        } else {
            "vec2(-1.0,-1.0), vec2(3.0,-1.0), vec2(-1.0,3.0)"
        };
        format!(
            r#"@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                var p = array<vec2<f32>,3>({coords});
                return vec4<f32>(p[i].x, -p[i].y, 0.5, 1.0);
            }}"#
        )
    };
    let fragment = r#"struct Outputs { @location(0) first: vec4<f32>, @location(1) second: vec4<f32>, }
        @group(0) @binding(0) var<uniform> level: f32;
        @fragment fn fs() -> Outputs { return Outputs(vec4<f32>(level,0.0,0.0,1.0),vec4<f32>(0.0,level,0.0,1.0)); }"#;
    let mut passes = Vec::new();
    for mode in ["default", "back", "front"] {
        for winding in ["cw", "ccw"] {
            let mut pass = serde_json::json!({
                "id": format!("{mode}_{winding}"),
                "program": format!("{mode}_{winding}"),
                "drawMode": "triangles",
                "drawBuffers": 2,
                "count": 3,
                "clear": true,
                "inputs": {},
                "outputs": {"a": format!("{mode}_{winding}"), "b": "global_o0"},
                "uniforms": {"level": 1.0}
            });
            if mode != "default" {
                pass["cullMode"] = serde_json::json!(mode);
            }
            passes.push(pass);
        }
    }
    let mut programs = serde_json::Map::new();
    for mode in ["default", "back", "front"] {
        for winding in ["cw", "ccw"] {
            programs.insert(
                format!("{mode}_{winding}"),
                serde_json::json!({
                    "wgsl": fragment,
                    "vertexWGSL": vertex(winding),
                    "vertexEntryPoint": "vs",
                    "fragmentEntryPoint": "fs"
                }),
            );
        }
    }
    let g = graph(
        &serde_json::to_string(&passes).unwrap(),
        &serde_json::to_string(&programs).unwrap(),
        &textures.to_string(),
    );
    let mut renderer = render_once(g, 4);
    // The windings are mesh-space orders under the authority's clip-space Y
    // flip: `ccw` is the reference front face. The MRT path defaults to no
    // culling; `back` keeps the front face and `front` keeps the back face.
    let drawn = |renderer: &mut Renderer, id: &str| -> bool {
        let px = renderer.pipeline_mut().backend.read_pixels(id).unwrap();
        let center = texel(&px.data, 4, 2, 2);
        if center == [0, 0, 0, 0] {
            false
        } else {
            assert_eq!(center, [255, 0, 0, 255], "{id} centre");
            true
        }
    };
    assert!(
        drawn(&mut renderer, "default_cw"),
        "the MRT path default culled the back face"
    );
    assert!(
        drawn(&mut renderer, "default_ccw"),
        "the MRT path default culled the front face"
    );
    assert!(
        !drawn(&mut renderer, "back_cw"),
        "cullMode 'back' kept the back face"
    );
    assert!(
        drawn(&mut renderer, "back_ccw"),
        "cullMode 'back' culled the front face"
    );
    assert!(
        drawn(&mut renderer, "front_cw"),
        "cullMode 'front' culled the back face"
    );
    assert!(
        !drawn(&mut renderer, "front_ccw"),
        "cullMode 'front' kept the front face"
    );
}

#[test]
fn parameterized_full_atlas_viewport_stays_within_bounds() {
    // A full-atlas 3D effect: `viewport: { width: { param: "volumeSize" },
    // height: { param: "volumeSize", power: 2 } }` on an 8-wide, 64-tall volume
    // atlas resolves to the whole texture with origin 0 and covers it.
    let textures = r#"{"node_atlas":{"width":8,"height":64,"format":"rgba16f","usage":["render","sample","copySrc","copyDst"]}}"#;
    let g = graph(
        r#"[{"id":"a","program":"volume","inputs":{},"outputs":{"color":"node_atlas"},"uniforms":{"color":[1,0,0,1],"volumeSize":8},"clear":true},
            {"id":"b","program":"volume","inputs":{},"outputs":{"color":"node_atlas"},"uniforms":{"color":[0,1,0,1],"volumeSize":8},"clear":false,"viewport":{"width":{"param":"volumeSize"},"height":{"param":"volumeSize","power":2}}},
            {"id":"c","program":"fill","inputs":{},"outputs":{"color":"global_o0"},"uniforms":{"color":[0,0,1,1]},"clear":true}]"#,
        &format!(
            r#"{{"volume":{{"wgsl":{}}},"fill":{{"wgsl":{}}}}}"#,
            wgsl(VOLUME_FILL_WGSL),
            wgsl(FILL_WGSL)
        ),
        textures,
    );
    let mut renderer = render_once(g, 64);
    let resolved = resolved_viewport(&renderer, "b");
    assert_eq!(resolved.get("x").as_f64(), Some(0.0), "{resolved:?}");
    assert_eq!(resolved.get("y").as_f64(), Some(0.0), "{resolved:?}");
    assert_eq!(resolved.get("w").as_f64(), Some(8.0), "{resolved:?}");
    assert_eq!(resolved.get("h").as_f64(), Some(64.0), "{resolved:?}");
    let px = renderer
        .pipeline_mut()
        .backend
        .read_pixels("node_atlas")
        .unwrap();
    for (x, y) in [(0, 0), (7, 0), (0, 63), (7, 63), (4, 32)] {
        assert_eq!(
            texel(&px.data, 8, x, y),
            [0, 255, 0, 255],
            "atlas texel ({x}, {y})"
        );
    }
}
