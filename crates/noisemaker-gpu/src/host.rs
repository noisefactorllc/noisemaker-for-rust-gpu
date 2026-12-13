//! The host layer: a port of the reference's `CanvasRenderer`
//! (`shaders/src/renderer/canvas.js`) without its DOM duties (canvas
//! element, `requestAnimationFrame`, WebGL context loss, lazy effect loading).
//!
//! A [`CanvasRenderer`] owns the effect registries, the device and the live
//! [`Pipeline`]. It compiles DSL ([`CanvasRenderer::compile`]: the first
//! program creates the pipeline; later programs atomically hot-swap its graph),
//! renders frames at a normalized loop time, applies effect parameters to pass uniforms
//! ([`CanvasRenderer::apply_parameter_values`],
//! [`CanvasRenderer::apply_step_parameter_values`]), uploads host media and
//! meshes, renders cubemaps, registers output sinks, creates frame export
//! queues and carries the MIDI and audio states into every pipeline it
//! creates. It implements [`ProgramHost`], so a
//! [`noisemaker_dsl::program_state::ProgramState`] can drive it as the
//! reference's ProgramState drives a CanvasRenderer.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use indexmap::IndexMap;
use noisemaker_dsl::compiler::{CompileOptions as DslCompileOptions, compile_graph_with_edition};
use noisemaker_dsl::discrete_int::is_runtime_integer_function;
use noisemaker_dsl::js::math_round;
use noisemaker_dsl::legacy_edition::LegacyEditionProvider;
use noisemaker_dsl::palette::expand_palette_value;
use noisemaker_dsl::program_state::{
    ProgramHost, convert_parameter_for_uniform, resolve_enum_value, write_uniform_aliases,
};
use noisemaker_dsl::registry::EffectEntry;
use noisemaker_dsl::shaders_pragma::is_legacy_1x_edition;
use noisemaker_dsl::strings::EffectStrings;
use noisemaker_dsl::{JsError, Object, Registry, Value};
use noisemaker_host::obj::{PackedMesh, decode_obj_text, pack_mesh, parse_obj};

use crate::automation::{AudioState, MidiState, SharedAudioState, SharedMidiState};
use crate::backend::{Capabilities, GpuDevice, PixelData, WebGpuBackend};
use crate::effects::{MEDIA_EFFECT_KEY, MediaLifecycle, native_effects_with};
use crate::error::RenderError;
use crate::frame_export::{
    FrameExportError, FrameExportOptions, FrameExportQueue, WebGpuFrameExportAdapter,
};
use crate::graph::{Graph, pass};
use crate::hooks::EffectRegistry;
use crate::jsv::{strict_equals, to_js_string};
use crate::pipeline::{Pipeline, PipelineOptions};
use crate::sink::{Sink, SinkId};

/// Width and height of the mesh textures (`_packCacheAndUploadMesh`).
pub const MESH_TEXTURE_SIZE: u32 = 256;

/// Options of [`CanvasRenderer::new`].
pub struct CanvasRendererOptions {
    /// Render width (`options.width`, default 1024).
    pub width: u32,
    /// Render height (`options.height`, default 1024).
    pub height: u32,
    /// The DSL registries (`registerEffect`, ops, enums); default: the
    /// embedded catalog, every effect loaded.
    pub registry: Option<Rc<Registry>>,
    /// The native effect hooks; default: [`crate::effects::native_effects`]
    /// (with the renderer's synth/media hook object).
    pub effects: Option<EffectRegistry>,
    /// The pipeline's `texturePooling` option.
    pub texture_pooling: bool,
}

impl Default for CanvasRendererOptions {
    fn default() -> Self {
        CanvasRendererOptions {
            width: 1024,
            height: 1024,
            registry: None,
            effects: None,
            texture_pooling: false,
        }
    }
}

/// Options of [`CanvasRenderer::compile`].
#[derive(Debug, Clone, Default)]
pub struct CompileOptions {
    /// `options.shaderOverrides`: per-step shader overrides keyed by step index.
    pub shader_overrides: Object,
}

/// One entry of `buildUniformBindings`: a pass uniform fed by a parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniformBinding {
    pub pass_index: usize,
    pub uniform_name: String,
}

/// `getMediaSteps()` entry: a step's external texture binding.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaStep {
    /// Bound texture id (`'<externalTexture>_step_N'` or `'id_<identity>@<op>_<externalTexture>'`).
    pub texture_id: String,
    /// The pass input the texture binds to (`imageTex`).
    pub uniform: String,
    pub step_index: f64,
    /// The effect key (`synth.media`).
    pub effect: String,
}

/// The result of a mesh load (`{success, vertexCount, error?}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshLoadResult {
    pub success: bool,
    pub vertex_count: usize,
    pub error: Option<String>,
}

impl MeshLoadResult {
    fn failed(error: impl Into<String>) -> MeshLoadResult {
        MeshLoadResult {
            success: false,
            vertex_count: 0,
            error: Some(error.into()),
        }
    }
}

/// Options of [`CanvasRenderer::update_texture_from_source`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureUpdateOptions {
    /// `flipY` (default `true`).
    pub flip_y: bool,
}

impl Default for TextureUpdateOptions {
    fn default() -> Self {
        TextureUpdateOptions { flip_y: true }
    }
}

/// `isAutomationControlled(value)`: an oscillator, MIDI or audio binding (or
/// a `_varRef` to one) that UI values must not overwrite.
pub fn is_automation_controlled(value: &Value) -> bool {
    if !value.is_truthy() || !matches!(value, Value::Object(_) | Value::Array(_)) {
        return false;
    }
    if value.get("_varRef").is_truthy() {
        return true;
    }
    let ty = value.get("type");
    let ty = if ty.is_truthy() {
        ty.clone()
    } else {
        value.get("_ast").get("type").clone()
    };
    matches!(ty.as_str(), Some("Oscillator" | "Midi" | "Audio"))
}

/// `Array.isArray(value) ? value.slice() : value`.
fn slice_copy(value: &Value) -> Value {
    value.clone()
}

fn js_error(e: JsError) -> RenderError {
    match e {
        JsError::Error { name, message } => RenderError::Js(format!("{name}: {message}")),
        JsError::Thrown(v) => RenderError::Thrown(v),
    }
}

fn render_to_js(e: RenderError) -> JsError {
    match e {
        RenderError::Thrown(v) => JsError::Thrown(v),
        RenderError::Dsl(e) => e,
        other => JsError::error(other.to_string()),
    }
}

/// `writeUniformAliases(pass, paramName, uniformName, value)` on a graph pass.
fn write_pass_uniform_aliases(
    pass: &mut Object,
    param_name: &str,
    uniform_name: &str,
    value: &Value,
) -> Result<bool, RenderError> {
    if !pass.get_or_undefined("uniformAliases").is_truthy() {
        return Ok(false);
    }
    let mut wrapped = Value::Object(std::mem::take(pass));
    let result = write_uniform_aliases(&mut wrapped, param_name, &Value::from(uniform_name), value);
    if let Value::Object(o) = wrapped {
        *pass = o;
    }
    result.map_err(js_error)
}

/// Options of [`create_runtime`].
#[derive(Clone)]
pub struct RuntimeOptions {
    /// The pipeline's width (`options.width`).
    pub width: u32,
    /// The pipeline's height (`options.height`).
    pub height: u32,
    /// `options.shaderOverrides`: per-step shader overrides keyed by step index.
    pub shader_overrides: Object,
    /// The pipeline's `texturePooling` option.
    pub texture_pooling: bool,
    /// The native effect hooks the pipeline runs.
    pub effects: EffectRegistry,
    /// Optional host provider for authentic `shaders 1*` edition bundles.
    pub legacy_edition_provider: Option<Rc<dyn LegacyEditionProvider>>,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        RuntimeOptions {
            width: 800,
            height: 600,
            shader_overrides: Object::new(),
            texture_pooling: false,
            effects: EffectRegistry::default(),
            legacy_edition_provider: None,
        }
    }
}

/// `compileGraph(source, {shaderOverrides})` as a pipeline graph.
fn compile_runtime_graph(
    registry: &Registry,
    source: &str,
    shader_overrides: &Object,
    legacy_edition_provider: Option<Rc<dyn LegacyEditionProvider>>,
) -> Result<(Graph, Option<Registry>), RenderError> {
    let (value, legacy_registry) = compile_graph_with_edition(
        source,
        registry,
        &DslCompileOptions {
            shader_overrides: shader_overrides.clone(),
            legacy_edition_provider,
        },
    )
    .map_err(RenderError::Dsl)?;
    let graph = Graph::from_value(&value).map_err(RenderError::Js)?;
    Ok((graph, legacy_registry))
}

/// `createRuntime(source, options)` (`runtime/compiler.js`): compile `source`
/// with `registry` and create an initialized pipeline of `width x height` on
/// `device` (`compileGraph` + `createPipeline`). The reference's
/// `createNoisemakerPipeline(canvas, source)` is this with the canvas's size
/// (800 x 600 by default).
pub fn create_runtime(
    device: &GpuDevice,
    registry: &Registry,
    source: &str,
    options: &RuntimeOptions,
) -> Result<Pipeline, RenderError> {
    let (graph, _) = compile_runtime_graph(
        registry,
        source,
        &options.shader_overrides,
        options.legacy_edition_provider.clone(),
    )?;
    initialize_runtime(device, graph, options)
}

fn initialize_runtime(
    device: &GpuDevice,
    graph: Graph,
    options: &RuntimeOptions,
) -> Result<Pipeline, RenderError> {
    let mut pipeline = Pipeline::new(
        graph,
        device.backend(),
        PipelineOptions {
            texture_pooling: options.texture_pooling,
            effects: options.effects.clone(),
        },
    );
    pipeline.init(options.width as f64, options.height as f64)?;
    Ok(pipeline)
}

/// `recompile(pipeline, newSource, {shaderOverrides})` (`runtime/compiler.js`):
/// swap the program's graph into `pipeline`, recreate its surfaces and
/// textures, restart its asyncInit and lifecycle effects. Returns the new
/// graph, or `None` when any step fails (the reference logs the error and
/// returns `null`).
pub fn recompile<'p>(
    pipeline: &'p mut Pipeline,
    registry: &Registry,
    source: &str,
    shader_overrides: &Object,
) -> Option<&'p Graph> {
    let result = (|| -> Result<(), RenderError> {
        let (graph, _) = compile_runtime_graph(registry, source, shader_overrides, None)?;
        pipeline.recompile_graph(graph)?;
        Ok(())
    })();
    match result {
        Ok(()) => Some(&pipeline.graph),
        Err(e) => {
            eprintln!("Recompilation failed: {e}");
            None
        }
    }
}

/// Frames the render loop's frame-time buffer keeps (`_frameTimeBufferSize`,
/// about two seconds at 60 frames per second).
pub const FRAME_TIME_BUFFER_SIZE: usize = 120;

/// `getFrameTimeStats()`: render times (milliseconds) of the frames in the
/// frame-time buffer, with their standard deviation (jitter).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FrameTimeStats {
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub count: usize,
}

/// The render loop's frame-time ring buffer (`_frameTimeBuffer`, a
/// `Float32Array`: times are kept at single precision).
#[derive(Debug, Clone)]
pub struct FrameTimes {
    buffer: [f32; FRAME_TIME_BUFFER_SIZE],
    index: usize,
    count: usize,
}

impl Default for FrameTimes {
    fn default() -> Self {
        FrameTimes {
            buffer: [0.0; FRAME_TIME_BUFFER_SIZE],
            index: 0,
            count: 0,
        }
    }
}

impl FrameTimes {
    /// Record one frame's render time in milliseconds.
    pub fn record(&mut self, ms: f64) {
        self.buffer[self.index] = ms as f32;
        self.index = (self.index + 1) % FRAME_TIME_BUFFER_SIZE;
        if self.count < FRAME_TIME_BUFFER_SIZE {
            self.count += 1;
        }
    }

    /// `resetFrameTimeStats()` (the buffer part).
    pub fn reset(&mut self) {
        self.index = 0;
        self.count = 0;
    }

    /// `getFrameTimeStats()`: all zeros before the first frame.
    pub fn stats(&self) -> FrameTimeStats {
        let count = self.count;
        if count == 0 {
            return FrameTimeStats::default();
        }
        let times = || self.buffer[..count].iter().map(|t| f64::from(*t));
        let mut sum = 0.0;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for t in times() {
            sum += t;
            if t < min {
                min = t;
            }
            if t > max {
                max = t;
            }
        }
        let mean = sum / count as f64;
        let mut sum_sq = 0.0;
        for t in times() {
            let diff = t - mean;
            sum_sq += diff * diff;
        }
        FrameTimeStats {
            mean,
            std: (sum_sq / count as f64).sqrt(),
            min,
            max,
            count,
        }
    }
}

/// The reference CanvasRenderer, without its DOM duties.
pub struct CanvasRenderer {
    device: GpuDevice,
    registry: Rc<Registry>,
    legacy_registry: Option<Rc<Registry>>,
    enums: Rc<Value>,
    effects: EffectRegistry,
    media: Rc<RefCell<MediaLifecycle>>,
    texture_pooling: bool,
    pipeline: Option<Pipeline>,
    width: u32,
    height: u32,
    current_dsl: String,
    loop_duration: f64,
    loop_start: Instant,
    frame_count: u64,
    deferred_frame_count: u64,
    last_pass_count: usize,
    last_render_time: Duration,
    uniform_bindings: IndexMap<String, Vec<UniformBinding>>,
    midi_state: Option<SharedMidiState>,
    audio_state: Option<SharedAudioState>,
    /// `_meshCache`: packed meshes re-uploaded to every new pipeline.
    mesh_cache: IndexMap<String, PackedMesh>,
    /// The pipeline's passes as ProgramState sees them (`graph_passes`),
    /// moved out of the graph while a ProgramState operation runs and moved
    /// back before the pipeline is used.
    program_passes: Option<Vec<Value>>,
    /// `_frameTimeBuffer`.
    frame_times: FrameTimes,
    /// `_fpsFrameCount`, `_fpsLastUpdateTime`, `_currentFPS`.
    fps_frame_count: u64,
    fps_last_update: Instant,
    current_fps: f64,
    /// `_locale`, `_strings`.
    strings: EffectStrings,
    /// Optional host provider for authentic `shaders 1*` edition bundles.
    legacy_edition_provider: Option<Rc<dyn LegacyEditionProvider>>,
}

impl CanvasRenderer {
    /// `new CanvasRenderer(options)` on `device`.
    pub fn new(device: &GpuDevice, options: CanvasRendererOptions) -> CanvasRenderer {
        let registry = options
            .registry
            .unwrap_or_else(|| Rc::new(Registry::with_catalog()));
        let media = Rc::new(RefCell::new(MediaLifecycle::default()));
        let effects = options
            .effects
            .unwrap_or_else(|| native_effects_with(media.clone()));
        CanvasRenderer {
            device: device.clone(),
            enums: Rc::new(Value::Object(registry.enums.clone())),
            registry,
            legacy_registry: None,
            effects,
            media,
            texture_pooling: options.texture_pooling,
            pipeline: None,
            width: options.width,
            height: options.height,
            current_dsl: String::new(),
            loop_duration: 10.0,
            loop_start: Instant::now(),
            frame_count: 0,
            deferred_frame_count: 0,
            last_pass_count: 0,
            last_render_time: Duration::ZERO,
            uniform_bindings: IndexMap::new(),
            midi_state: None,
            audio_state: None,
            mesh_cache: IndexMap::new(),
            program_passes: None,
            frame_times: FrameTimes::default(),
            fps_frame_count: 0,
            fps_last_update: Instant::now(),
            current_fps: 0.0,
            strings: EffectStrings::default(),
            legacy_edition_provider: None,
        }
    }

    /// Supply or clear an optional host [`LegacyEditionProvider`] for
    /// `shaders 1*` programs.
    pub fn set_legacy_edition_provider(&mut self, provider: Option<Rc<dyn LegacyEditionProvider>>) {
        self.legacy_edition_provider = provider;
    }

    // ---------------------------------------------------------------- state

    /// Move ProgramState's view of the passes back into the pipeline graph.
    fn flush_program_passes(&mut self) {
        if let Some(view) = self.program_passes.take()
            && let Some(pipeline) = self.pipeline.as_mut()
        {
            pipeline.graph.passes = view
                .into_iter()
                .map(|p| match p {
                    Value::Object(o) => o,
                    _ => Object::new(),
                })
                .collect();
        }
    }

    /// `renderer.pipeline`.
    pub fn pipeline(&mut self) -> Option<&Pipeline> {
        self.flush_program_passes();
        self.pipeline.as_ref()
    }

    /// `renderer.pipeline` (mutable).
    pub fn pipeline_mut(&mut self) -> Option<&mut Pipeline> {
        self.flush_program_passes();
        self.pipeline.as_mut()
    }

    /// The live pipeline's backend.
    pub fn backend(&self) -> Option<&WebGpuBackend> {
        self.pipeline.as_ref().map(|p| &p.backend)
    }

    /// The DSL registries.
    pub fn registry(&self) -> &Rc<Registry> {
        &self.registry
    }

    pub(crate) fn program_registry(&self) -> &Rc<Registry> {
        self.legacy_registry.as_ref().unwrap_or(&self.registry)
    }

    /// `registerPortableEffect(definition)`: register a user-defined
    /// Portable effect (definition JSON with its shader sources loaded under
    /// `shaders[program].wgsl`) as `user.<func>`, with the reference's
    /// validation ([`Registry::register_portable_effect`]). Programs compiled
    /// afterwards can call it (`search user` then `<func>()`, or
    /// `user.<func>()`), with its parameters, choice enums and aliases.
    ///
    /// A registry shared with other owners is copied first: the registration
    /// is visible to this renderer and to whatever it hands its registry to
    /// afterwards ([`crate::demo::DemoHost::register_portable_effect`] keeps
    /// the page's ProgramState in step).
    pub fn register_portable_effect(
        &mut self,
        definition: &Value,
    ) -> Result<Rc<EffectEntry>, RenderError> {
        let registry = Rc::make_mut(&mut self.registry);
        let effect = registry
            .register_portable_effect(definition)
            .map_err(RenderError::Dsl)?;
        // this._enums = await mergeIntoEnums(choices)
        self.enums = Rc::new(Value::Object(registry.enums.clone()));
        Ok(effect)
    }

    /// The native effect hooks.
    pub fn effects(&self) -> &EffectRegistry {
        &self.effects
    }

    /// `renderer.enums`.
    pub fn enums(&self) -> &Rc<Value> {
        &self.enums
    }

    /// The device.
    pub fn device(&self) -> &GpuDevice {
        &self.device
    }

    /// `currentDsl`.
    pub fn current_dsl(&self) -> &str {
        &self.current_dsl
    }

    /// `currentDsl = dsl`.
    pub fn set_current_dsl(&mut self, dsl: impl Into<String>) {
        self.current_dsl = dsl.into();
    }

    /// The render width.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The render height.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// `frameCount`: frames rendered since the last compile.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// `deferredFrameCount`: loop frames skipped because a sink deferred.
    pub fn deferred_frame_count(&self) -> u64 {
        self.deferred_frame_count
    }

    /// `lastPassCount`.
    pub fn last_pass_count(&self) -> usize {
        self.last_pass_count
    }

    /// `lastRenderTime` of the last loop frame.
    pub fn last_render_time(&self) -> Duration {
        self.last_render_time
    }

    /// `currentFPS`: loop iterations per second, measured over the last
    /// second of [`CanvasRenderer::tick`] calls.
    pub fn current_fps(&self) -> f64 {
        self.current_fps
    }

    /// `getFrameTimeStats()`: render times of the last
    /// [`FRAME_TIME_BUFFER_SIZE`] loop frames.
    pub fn get_frame_time_stats(&self) -> FrameTimeStats {
        self.frame_times.stats()
    }

    /// `resetFrameTimeStats()`.
    pub fn reset_frame_time_stats(&mut self) {
        self.frame_times.reset();
        self.last_render_time = Duration::ZERO;
    }

    // ------------------------------------------------------------ effects

    /// `manifest`: the effect manifest (`effects/manifest.json`).
    pub fn manifest(&self) -> &Object {
        &self.registry.manifest
    }

    /// `loadedEffects`: the effects loaded into the registry, in load order.
    /// The port loads the whole catalog up front (the reference loads effects
    /// lazily), followed by the registered Portable effects.
    pub fn loaded_effects(&self) -> &[Rc<EffectEntry>] {
        &self.registry.loaded
    }

    /// `hasEffect(effectId)`: a loaded effect (`namespace/name`).
    pub fn has_effect(&self, effect_id: &str) -> bool {
        self.registry.loaded.iter().any(|e| e.id() == effect_id)
    }

    /// `getLoadedEffectIds()`.
    pub fn get_loaded_effect_ids(&self) -> Vec<String> {
        self.registry.loaded.iter().map(|e| e.id()).collect()
    }

    /// `getLoadedEffectIdsByNamespace(namespace)`.
    pub fn get_loaded_effect_ids_by_namespace(&self, namespace: &str) -> Vec<String> {
        let prefix = format!("{namespace}/");
        self.get_loaded_effect_ids()
            .into_iter()
            .filter(|id| id.starts_with(&prefix))
            .collect()
    }

    /// `getEffectsFromManifest(namespace, {includeHidden})`: the effect names
    /// of a namespace, sorted.
    pub fn get_effects_from_manifest(&self, namespace: &str, include_hidden: bool) -> Vec<String> {
        self.registry
            .effects_from_manifest(namespace, include_hidden)
    }

    /// `getEffectDescription(effectId)`: localized when a locale is set, else
    /// the manifest's description, else `null`.
    pub fn get_effect_description(&self, effect_id: &str) -> Value {
        self.registry.effect_description(effect_id, &self.strings)
    }

    /// `setLocale(locale)`: the locale of effect-facing strings (`None`
    /// returns to English). Returns the active locale.
    pub fn set_locale(&mut self, locale: Option<&str>) -> Option<&str> {
        self.strings.set_locale(locale)
    }

    /// `getLocale()`.
    pub fn get_locale(&self) -> Option<&str> {
        self.strings.locale()
    }

    /// `localize(id, fallback)`: an effect string (`filter/adjust`,
    /// `filter/adjust#desc`, `filter/adjust.rotation`, `@ns/filter`) in the
    /// active locale, else English, else `fallback`.
    pub fn localize(&self, id: &str, fallback: Value) -> Value {
        self.strings.localize(id, fallback)
    }

    /// `loopDuration` in seconds.
    pub fn loop_duration(&self) -> f64 {
        self.loop_duration
    }

    /// `lastTime`: the last normalized time the pipeline rendered.
    pub fn last_time(&self) -> f64 {
        match &self.pipeline {
            Some(p) if p.last_time != 0.0 && !p.last_time.is_nan() => p.last_time,
            _ => 0.0,
        }
    }

    /// `capabilities`: the pipeline's, or the reference defaults without one.
    pub fn capabilities(&self) -> Capabilities {
        match &self.pipeline {
            Some(p) => p.get_capabilities(),
            None => Capabilities {
                is_mobile: false,
                float_blend: true,
                float_linear: true,
                color_buffer_float: true,
                max_draw_buffers: 8,
                max_texture_size: 4096,
                max_color_bytes_per_sample: 64,
                max_state_size: 2048,
            },
        }
    }

    // ------------------------------------------------------------ configuration

    /// `setLoopDuration(duration)`: also restarts the loop.
    pub fn set_loop_duration(&mut self, seconds: f64) {
        self.loop_duration = seconds;
        self.loop_start = Instant::now();
        if let Some(pipeline) = self.pipeline_mut() {
            pipeline.set_animation_duration(seconds);
        }
    }

    /// The instant the render loop's normalized time counts from.
    pub fn loop_start(&self) -> Instant {
        self.loop_start
    }

    /// Continue the render loop's normalized time from `loop_start`. A rebuilt
    /// pipeline keeps the running loop's clock: the rebuild replaces the
    /// pipeline, not the page's animation clock.
    pub fn set_loop_start(&mut self, loop_start: Instant) {
        self.loop_start = loop_start;
    }

    /// `setUniform(name, value)`.
    pub fn set_uniform(&mut self, name: &str, value: Value) -> Result<(), RenderError> {
        match self.pipeline_mut() {
            Some(p) => p.set_uniform(name, value),
            None => Ok(()),
        }
    }

    /// `setTileRegion({offset, fullResolution, renderScale})`.
    pub fn set_tile_region(
        &mut self,
        offset: [f64; 2],
        full_resolution: [f64; 2],
        render_scale: Option<f64>,
    ) {
        if let Some(p) = self.pipeline_mut() {
            p.set_tile_region(offset, full_resolution, render_scale);
        }
    }

    /// `clearTileRegion()`.
    pub fn clear_tile_region(&mut self) {
        if let Some(p) = self.pipeline_mut() {
            p.clear_tile_region();
        }
    }

    /// `renderCubemap({size, outputSurface, time})`: six faces +X, -X, +Y,
    /// -Y, +Z, -Z (empty without a pipeline).
    pub fn render_cubemap(
        &mut self,
        size: u32,
        output_surface: &str,
        time: f64,
    ) -> Result<Vec<PixelData>, RenderError> {
        match self.pipeline_mut() {
            Some(p) => p.render_cubemap(size as f64, output_surface, time),
            None => Ok(Vec::new()),
        }
    }

    /// `resize(width, height)`.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), RenderError> {
        self.width = width;
        self.height = height;
        match self.pipeline_mut() {
            Some(p) => p.resize(width as f64, height as f64),
            None => Ok(()),
        }
    }

    /// `setMidiState(midiState)`: the state `midi()` reads (a new one when
    /// `None`), carried into every pipeline this renderer creates.
    pub fn set_midi_state(&mut self, state: Option<SharedMidiState>) -> SharedMidiState {
        let state = state.unwrap_or_else(|| Rc::new(RefCell::new(MidiState::new())));
        self.midi_state = Some(state.clone());
        if let Some(p) = self.pipeline.as_mut() {
            p.set_midi_state(Some(state.clone()));
        }
        state
    }

    /// `midiState`.
    pub fn midi_state(&self) -> Option<&SharedMidiState> {
        self.midi_state.as_ref()
    }

    /// `setAudioState(audioState)`: the state `audio()` reads (a new one when
    /// `None`).
    pub fn set_audio_state(&mut self, state: Option<SharedAudioState>) -> SharedAudioState {
        let state = state.unwrap_or_else(|| Rc::new(RefCell::new(AudioState::new())));
        self.audio_state = Some(state.clone());
        if let Some(p) = self.pipeline.as_mut() {
            p.set_audio_state(Some(state.clone()));
        }
        state
    }

    /// `audioState`.
    pub fn audio_state(&self) -> Option<&SharedAudioState> {
        self.audio_state.as_ref()
    }

    /// synth/media's `setMediaDimensions(width, height)` (the dimensions its
    /// `onUpdate` reports where a pass does not set `imageSize`).
    pub fn set_media_dimensions(&mut self, width: f64, height: f64) {
        if let Some(hooks) = self.effects.get(MEDIA_EFFECT_KEY)
            && let Some(lifecycle) = &hooks.lifecycle
            && let Some(media) = lifecycle
                .borrow_mut()
                .as_any_mut()
                .downcast_mut::<MediaLifecycle>()
        {
            media.set_media_dimensions(width, height);
            return;
        }
        self.media.borrow_mut().set_media_dimensions(width, height);
    }

    // ------------------------------------------------------------- render loop

    /// `syncTime(normalizedTime)`.
    pub fn sync_time(&mut self, normalized_time: f64) {
        if let Some(p) = self.pipeline.as_mut() {
            p.sync_time(normalized_time);
        }
    }

    /// `render(normalizedTime)`: one frame at a loop time in 0..1.
    pub fn render(&mut self, normalized_time: f64) -> Result<(), RenderError> {
        self.flush_program_passes();
        let Some(p) = self.pipeline.as_mut() else {
            return Ok(());
        };
        p.render(normalized_time)?;
        self.last_pass_count = p.last_pass_count;
        self.frame_count += 1;
        Ok(())
    }

    /// The render surface's current read texture (the texture the last frame
    /// presented, after its buffer swap), read back as RGBA8 in texture row
    /// order; [`PixelData::oriented`] turns it the way a canvas shows it.
    pub fn read_output(&mut self) -> Result<PixelData, RenderError> {
        let Some(p) = self.pipeline_mut() else {
            return Err(RenderError::Js(
                "Error: CanvasRenderer has no active pipeline; compile before reading output"
                    .into(),
            ));
        };
        let name = p.graph.render_surface_name().unwrap_or("o0").to_owned();
        let id = p
            .surfaces
            .get(&name)
            .and_then(|s| s.read.clone())
            .ok_or_else(|| {
                RenderError::Js(format!("Error: render surface {name} has no read texture"))
            })?;
        p.backend.read_pixels(&id)
    }

    /// The normalized loop time at `now` (`(elapsed % loopDuration) /
    /// loopDuration` since the loop started).
    pub fn normalized_time_at(&self, now: Instant) -> f64 {
        let elapsed = now.saturating_duration_since(self.loop_start).as_secs_f64();
        (elapsed % self.loop_duration) / self.loop_duration
    }

    /// One iteration of the render loop (`_renderLoop`) at `now`: skipped
    /// (counted as deferred) while a sink defers, otherwise a frame at the
    /// loop time whose render time joins the frame-time statistics; every
    /// iteration counts toward [`CanvasRenderer::current_fps`].
    pub fn tick(&mut self, now: Instant) -> Result<(), RenderError> {
        self.flush_program_passes();
        let result = self.tick_frame(now);
        // FPS measurement: every loop iteration counts.
        self.fps_frame_count += 1;
        let elapsed_ms = now
            .saturating_duration_since(self.fps_last_update)
            .as_secs_f64()
            * 1000.0;
        if elapsed_ms >= 1000.0 {
            self.current_fps = math_round(self.fps_frame_count as f64 * 1000.0 / elapsed_ms);
            self.fps_frame_count = 0;
            self.fps_last_update = now;
        }
        result
    }

    /// One loop frame: deferred while a sink is behind, else rendered and
    /// timed.
    fn tick_frame(&mut self, now: Instant) -> Result<(), RenderError> {
        let Some(p) = self.pipeline.as_mut() else {
            return Ok(());
        };
        if p.should_defer_render() {
            self.deferred_frame_count += 1;
            return Ok(());
        }
        let start = Instant::now();
        let t = self.normalized_time_at(now);
        let p = self.pipeline.as_mut().expect("checked above");
        p.render(t)?;
        self.last_render_time = start.elapsed();
        self.frame_times
            .record(self.last_render_time.as_secs_f64() * 1000.0);
        self.last_pass_count = p.last_pass_count;
        self.frame_count += 1;
        Ok(())
    }

    // ------------------------------------------------------------ lifecycle

    /// `dispose()`: dispose the pipeline (the renderer can compile again).
    pub fn dispose(&mut self) -> Result<(), RenderError> {
        self.flush_program_passes();
        self.uniform_bindings.clear();
        self.legacy_registry = None;
        match self.pipeline.take() {
            Some(mut p) => p.dispose(),
            None => Ok(()),
        }
    }

    fn initialize_runtime(&self, graph: Graph) -> Result<Pipeline, RenderError> {
        initialize_runtime(
            &self.device,
            graph,
            &RuntimeOptions {
                width: self.width,
                height: self.height,
                texture_pooling: self.texture_pooling,
                effects: self.effects.clone(),
                ..RuntimeOptions::default()
            },
        )
    }

    /// Compile a new program, retaining the live graph and resources on failure.
    /// A rejected compile keeps the previous pipeline, so `current_dsl()` returns
    /// to the source of that pipeline, matching the reference's `previousDsl`
    /// handling. Successful reloads preserve sinks and compatible textures, reset
    /// the frame count and uniform bindings, and re-upload cached meshes.
    pub fn compile(&mut self, dsl: &str, options: &CompileOptions) -> Result<(), RenderError> {
        self.flush_program_passes();
        let (graph, legacy_registry) = compile_runtime_graph(
            &self.registry,
            dsl,
            &options.shader_overrides,
            self.legacy_edition_provider.clone(),
        )?;
        if let Some(pipeline) = self.pipeline.as_mut() {
            pipeline.recompile_graph(graph)?;
        } else {
            let mut pipeline = self.initialize_runtime(graph)?;
            pipeline.set_midi_state(self.midi_state.clone());
            pipeline.set_audio_state(self.audio_state.clone());
            pipeline.set_animation_duration(self.loop_duration);
            self.pipeline = Some(pipeline);
        }
        self.legacy_registry = legacy_registry.map(Rc::new);
        self.current_dsl = dsl.to_owned();
        self.frame_count = 0;
        self.uniform_bindings.clear();
        self.reupload_cached_meshes();
        Ok(())
    }

    /// `_reuploadCachedMeshes()`.
    fn reupload_cached_meshes(&mut self) {
        let Some(p) = self.pipeline.as_mut() else {
            return;
        };
        for (mesh_id, mesh) in &self.mesh_cache {
            p.backend.upload_mesh_data(
                mesh_id,
                &mesh.position_data,
                &mesh.normal_data,
                &mesh.uv_data,
                mesh.width as u32,
                mesh.height as u32,
                mesh.vertex_count as u32,
            );
        }
    }

    // ---------------------------------------------------------------- sinks

    /// `addSink(sink)`: register an output sink on the active pipeline.
    pub fn add_sink(&mut self, sink: Box<dyn Sink>) -> Result<SinkId, RenderError> {
        let Some(p) = self.pipeline.as_mut() else {
            return Err(RenderError::Js(
                "Error: CanvasRenderer has no active pipeline; compile before adding a sink".into(),
            ));
        };
        p.sink_manager.add(sink).map_err(RenderError::Js)
    }

    /// The removal function `addSink` returns.
    pub fn remove_sink(&mut self, id: SinkId) -> Result<(), RenderError> {
        match self.pipeline.as_mut() {
            Some(p) => p.sink_manager.remove(id).map_err(RenderError::Js),
            None => Ok(()),
        }
    }

    /// `createFrameExportQueue(options)` on the active pipeline's backend.
    /// Enqueue with the pipeline's backend as the source
    /// (`queue.enqueue(renderer.backend().unwrap(), ...)`).
    pub fn create_frame_export_queue(
        &self,
        options: FrameExportOptions,
    ) -> Result<FrameExportQueue<WebGpuFrameExportAdapter>, FrameExportError> {
        let Some(p) = &self.pipeline else {
            return Err(FrameExportError(
                "Error: CanvasRenderer has no active pipeline; compile before creating a frame export queue"
                    .into(),
            ));
        };
        crate::frame_export::create_frame_export_queue(&p.backend, options)
    }

    // ---------------------------------------------------------- host textures

    /// `updateTextureFromSource(texId, source, {flipY})` for an RGBA8 image
    /// (`width * height * 4` bytes, top row first, straight alpha). Returns
    /// the source dimensions, `(0, 0)` without a pipeline.
    pub fn update_texture_from_source(
        &mut self,
        texture_id: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
        options: TextureUpdateOptions,
    ) -> Result<(u32, u32), RenderError> {
        let Some(p) = self.pipeline.as_mut() else {
            eprintln!("[updateTextureFromSource] Pipeline not ready");
            return Ok((0, 0));
        };
        p.backend
            .update_texture_from_rgba8(texture_id, width, height, rgba, options.flip_y)
    }

    /// `getMediaSteps()`: one entry per step bound to an external texture.
    pub fn get_media_steps(&mut self) -> Vec<MediaStep> {
        let Some(p) = self.pipeline() else {
            return Vec::new();
        };
        p.graph
            .media_steps
            .as_array()
            .map(|steps| {
                steps
                    .iter()
                    .map(|s| MediaStep {
                        texture_id: to_js_string(s.get("textureId")),
                        uniform: to_js_string(s.get("uniform")),
                        step_index: s.get("stepIndex").as_f64().unwrap_or(f64::NAN),
                        effect: to_js_string(s.get("effect")),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    // ----------------------------------------------------------------- meshes

    /// `_packCacheAndUploadMesh(meshId, meshData)`.
    fn pack_cache_and_upload_mesh(&mut self, mesh_id: &str, packed: PackedMesh) -> MeshLoadResult {
        let p = self.pipeline.as_mut().expect("callers check the pipeline");
        let (_, vertex_count) = p.backend.upload_mesh_data(
            mesh_id,
            &packed.position_data,
            &packed.normal_data,
            &packed.uv_data,
            packed.width as u32,
            packed.height as u32,
            packed.vertex_count as u32,
        );
        self.mesh_cache.insert(mesh_id.to_owned(), packed);
        MeshLoadResult {
            success: true,
            vertex_count: vertex_count as usize,
            error: None,
        }
    }

    /// `loadOBJFromString(objText, meshId)`: parse, pack into the 256x256
    /// mesh textures, cache (for later pipelines) and upload.
    pub fn load_obj_from_string(&mut self, obj_text: &str, mesh_id: &str) -> MeshLoadResult {
        if self.pipeline.is_none() {
            eprintln!("[loadOBJFromString] Pipeline not ready");
            return MeshLoadResult::failed("Pipeline not ready");
        }
        let packed = pack_mesh(&parse_obj(obj_text));
        self.pack_cache_and_upload_mesh(mesh_id, packed)
    }

    /// `loadOBJFromURL(url, meshId)` for a file path: read (decoded as a
    /// fetch decodes it), parse, pack, cache and upload.
    pub fn load_obj_from_path(&mut self, path: impl AsRef<Path>, mesh_id: &str) -> MeshLoadResult {
        if self.pipeline.is_none() {
            eprintln!("[loadOBJFromURL] Pipeline not ready");
            return MeshLoadResult::failed("Pipeline not ready");
        }
        let path = path.as_ref();
        match std::fs::read(path) {
            Ok(bytes) => {
                let packed = pack_mesh(&parse_obj(&decode_obj_text(&bytes)));
                self.pack_cache_and_upload_mesh(mesh_id, packed)
            }
            Err(e) => {
                eprintln!("[Canvas] Failed to load OBJ: {e}");
                MeshLoadResult::failed(format!("Failed to load OBJ: {}: {e}", path.display()))
            }
        }
    }

    /// `loadOBJFromURL(`${basePath}/${path}`, meshId)` for a catalog mesh
    /// (`share/meshes/<name>.obj`, or a built-in name such as `sphere`).
    pub fn load_builtin_mesh(&mut self, name_or_path: &str, mesh_id: &str) -> MeshLoadResult {
        if self.pipeline.is_none() {
            eprintln!("[loadOBJFromURL] Pipeline not ready");
            return MeshLoadResult::failed("Pipeline not ready");
        }
        match noisemaker_host::obj::builtin_mesh(name_or_path) {
            Some(mesh) => self.pack_cache_and_upload_mesh(mesh_id, pack_mesh(&mesh)),
            None => MeshLoadResult::failed(format!(
                "Failed to load OBJ: {name_or_path} is not a catalog mesh"
            )),
        }
    }

    // --------------------------------------------------------------- parameters

    /// `resolveEnumValue(path)`.
    pub fn resolve_enum_value(&self, path: &Value) -> Value {
        resolve_enum_value(path, &self.enums)
    }

    /// `convertParameterForUniform(value, spec)`.
    pub fn convert_parameter_for_uniform(
        &self,
        value: &Value,
        spec: &Value,
    ) -> Result<Value, RenderError> {
        convert_parameter_for_uniform(value, spec, &self.enums).map_err(js_error)
    }

    /// `_isEffectPass(pass, effect)`.
    fn is_effect_pass(pass: &Object, effect: &EffectEntry) -> bool {
        let func = pass::get(pass, "effectFunc");
        let func = if func.is_truthy() {
            func
        } else {
            pass::get(pass, "effectKey")
        };
        if !func.is_truthy() || !strict_equals(func, effect.def.get("func")) {
            return false;
        }
        let target = effect.def.get("namespace");
        let target = if target.is_truthy() {
            target.clone()
        } else if effect.namespace.is_empty() {
            Value::Null
        } else {
            Value::from(effect.namespace.as_str())
        };
        let pass_namespace = pass::get(pass, "effectNamespace");
        !(target.is_truthy()
            && pass_namespace.is_truthy()
            && !strict_equals(pass_namespace, &target))
    }

    /// `buildUniformBindings(effect)`: which pass uniforms each of the effect's
    /// parameters feeds (directly, or through a pass's renamed shader
    /// uniform).
    pub fn build_uniform_bindings(&mut self, effect: &EffectEntry) {
        self.flush_program_passes();
        self.uniform_bindings.clear();
        let Some(p) = &self.pipeline else {
            return;
        };
        let globals = effect.def.get("globals");
        let Some(globals) = globals.as_object() else {
            return;
        };
        // paramName -> shader variable names, from the definition's pass
        // `uniforms` bridges ({shaderVarName: paramName}).
        let mut bridges: IndexMap<String, Vec<String>> = IndexMap::new();
        if let Some(passes) = effect.def.get("passes").as_array() {
            for def_pass in passes {
                let Some(uniforms) = def_pass.get("uniforms").as_object() else {
                    continue;
                };
                for (shader_name, param_ref) in uniforms.iter() {
                    let param_ref = to_js_string(param_ref);
                    if *shader_name == param_ref {
                        continue;
                    }
                    let entry = bridges.entry(param_ref).or_default();
                    if !entry.contains(shader_name) {
                        entry.push(shader_name.clone());
                    }
                }
            }
        }
        let mut bindings: IndexMap<String, Vec<UniformBinding>> = IndexMap::new();
        for (index, pass) in p.graph.passes.iter().enumerate() {
            if !Self::is_effect_pass(pass, effect) {
                continue;
            }
            for (param_name, spec) in globals.iter() {
                if spec.get("type").as_str() == Some("surface") {
                    continue;
                }
                let Some(uniforms) = pass::uniforms(pass) else {
                    continue;
                };
                let uniform = spec.get("uniform");
                let uniform_name = if uniform.is_truthy() {
                    to_js_string(uniform)
                } else {
                    param_name.clone()
                };
                if uniforms.contains_key(&uniform_name) {
                    bindings
                        .entry(param_name.clone())
                        .or_default()
                        .push(UniformBinding {
                            pass_index: index,
                            uniform_name,
                        });
                    continue;
                }
                if let Some(shader_names) = bridges.get(param_name) {
                    for shader_name in shader_names {
                        if uniforms.contains_key(shader_name) {
                            bindings
                                .entry(param_name.clone())
                                .or_default()
                                .push(UniformBinding {
                                    pass_index: index,
                                    uniform_name: shader_name.clone(),
                                });
                        }
                    }
                }
            }
        }
        self.uniform_bindings = bindings;
    }

    /// The bindings `buildUniformBindings` built.
    pub fn uniform_bindings(&self) -> &IndexMap<String, Vec<UniformBinding>> {
        &self.uniform_bindings
    }

    /// `applyParameterValues(effect, parameterValues)`: write the effect's
    /// parameter values to the pass uniforms they feed (automation-controlled
    /// values excluded), propagating chain-scoped parameters.
    pub fn apply_parameter_values(
        &mut self,
        effect: &EffectEntry,
        parameter_values: &Object,
    ) -> Result<(), RenderError> {
        self.flush_program_passes();
        let Some(pipeline) = self.pipeline.as_mut() else {
            return Ok(());
        };
        let legacy_edition =
            is_legacy_1x_edition(pipeline.graph.extra.get_or_undefined("shaders").as_str());
        pipeline.mark_edit();
        if self.uniform_bindings.is_empty() {
            self.build_uniform_bindings(effect);
        }
        let globals = effect
            .def
            .get("globals")
            .as_object()
            .cloned()
            .unwrap_or_default();
        let mut scoped_param_changed = false;
        for (param_name, spec) in globals.iter() {
            if spec.get("type").as_str() == Some("surface") {
                continue;
            }
            let Some(bindings) = self.uniform_bindings.get(param_name).cloned() else {
                continue;
            };
            if bindings.is_empty() {
                continue;
            }
            let current = parameter_values.get_or_undefined(param_name);
            if current.is_undefined()
                || is_automation_controlled(current)
                || is_runtime_integer_function(current, spec, legacy_edition)
            {
                continue;
            }
            let converted = self.convert_parameter_for_uniform(current, spec)?;
            let uniform = spec.get("uniform");
            let own_uniform = if uniform.is_truthy() {
                to_js_string(uniform)
            } else {
                param_name.clone()
            };
            let p = self.pipeline.as_mut().expect("checked above");
            for pass in p.graph.passes.iter_mut() {
                if !Self::is_effect_pass(pass, effect) {
                    continue;
                }
                write_pass_uniform_aliases(pass, param_name, &own_uniform, &converted)?;
            }
            for binding in &bindings {
                let Some(pass) = p.graph.passes.get_mut(binding.pass_index) else {
                    continue;
                };
                let inherits_size = (binding.uniform_name == "volumeSize"
                    && pass::get(pass, "inheritsVolumeSize").is_truthy())
                    || (binding.uniform_name == "stateSize"
                        && pass::get(pass, "inheritsStateSize").is_truthy());
                let Some(uniforms) = pass::uniforms_mut(pass) else {
                    continue;
                };
                if inherits_size {
                    continue;
                }
                uniforms.insert(binding.uniform_name.clone(), slice_copy(&converted));
                let scoped = pass::get(pass, "scopedParams")
                    .get(&binding.uniform_name)
                    .clone();
                if scoped.is_truthy() {
                    let scoped_name = to_js_string(&scoped);
                    let value = pass::uniforms(pass)
                        .map(|u| u.get_or_undefined(&binding.uniform_name).clone())
                        .unwrap_or_default();
                    pass::uniforms_mut(pass)
                        .expect("checked above")
                        .insert(scoped_name.clone(), value);
                    scoped_param_changed = true;
                    p.broadcast_chain_scoped_param(
                        binding.pass_index,
                        &binding.uniform_name,
                        &scoped_name,
                    );
                }
            }
        }
        if scoped_param_changed {
            let p = self.pipeline.as_mut().expect("checked above");
            let defaults = p.collect_default_uniforms();
            p.recreate_textures(&defaults)?;
        }
        Ok(())
    }

    /// `applyStepParameterValues(stepParameterValues)`: write each step's
    /// values (`{step_N: {param: value}}`) to its own passes' uniforms, so
    /// instances of one effect keep separate values; then expand palettes,
    /// schedule overlay regeneration (`checkAsyncRegen`) and re-resolve
    /// textures sized by changed chain-scoped parameters.
    pub fn apply_step_parameter_values(
        &mut self,
        step_parameter_values: &Object,
    ) -> Result<(), RenderError> {
        self.flush_program_passes();
        let registry = self.program_registry().clone();
        let enums = self.enums.clone();
        let Some(p) = self.pipeline.as_mut() else {
            return Ok(());
        };
        let legacy_edition =
            is_legacy_1x_edition(p.graph.extra.get_or_undefined("shaders").as_str());
        p.mark_edit();
        let mut scoped_param_changed = false;
        for index in 0..p.graph.passes.len() {
            let pass = &p.graph.passes[index];
            let step_index = pass::get(pass, "stepIndex");
            if step_index.is_undefined() {
                continue;
            }
            let step_key = format!("step_{}", to_js_string(step_index));
            let step_params = step_parameter_values.get_or_undefined(&step_key);
            let Some(step_params) = step_params.as_object().filter(|_| step_params.is_truthy())
            else {
                continue;
            };
            let effect_key = pass::get(pass, "effectKey").clone();
            let effect_def = if effect_key.is_truthy() {
                registry.get_effect(&to_js_string(&effect_key))
            } else {
                None
            };
            let Some(effect_def) = effect_def else {
                continue;
            };
            let globals = effect_def.def.get("globals");
            let Some(globals) = globals.as_object().filter(|_| globals.is_truthy()) else {
                continue;
            };

            // Uniforms a colorModeUniform controls are set by the expander.
            let color_mode_controlled: Vec<String> = globals
                .values()
                .filter_map(|spec| {
                    let u = spec.get("colorModeUniform");
                    u.is_truthy().then(|| to_js_string(u))
                })
                .collect();

            let mut palette_expansion: Option<Object> = None;
            for (param_name, value) in step_params.iter() {
                if param_name == "_skip" {
                    continue;
                }
                if is_automation_controlled(value) {
                    continue;
                }
                let spec = globals.get_or_undefined(param_name);
                if !spec.is_truthy()
                    || spec.get("type").as_str() == Some("surface")
                    || is_runtime_integer_function(value, spec, legacy_edition)
                {
                    continue;
                }
                let uniform = spec.get("uniform");
                let uniform_name = if uniform.is_truthy() {
                    to_js_string(uniform)
                } else {
                    param_name.clone()
                };
                if color_mode_controlled.contains(&uniform_name) {
                    continue;
                }
                let pass = &mut p.graph.passes[index];
                if !pass::get(pass, "uniforms").is_truthy() {
                    continue;
                }
                let has_uniform =
                    pass::uniforms(pass).is_some_and(|u| u.contains_key(&uniform_name));
                if !has_uniform {
                    let converted =
                        convert_parameter_for_uniform(value, spec, &enums).map_err(js_error)?;
                    write_pass_uniform_aliases(pass, param_name, &uniform_name, &converted)?;
                    continue;
                }
                if (uniform_name == "volumeSize"
                    && pass::get(pass, "inheritsVolumeSize").is_truthy())
                    || (uniform_name == "stateSize"
                        && pass::get(pass, "inheritsStateSize").is_truthy())
                {
                    continue;
                }
                let converted =
                    convert_parameter_for_uniform(value, spec, &enums).map_err(js_error)?;
                if let Some(uniforms) = pass::uniforms_mut(pass) {
                    uniforms.insert(uniform_name.clone(), slice_copy(&converted));
                }
                write_pass_uniform_aliases(pass, param_name, &uniform_name, &converted)?;

                let scoped = pass::get(pass, "scopedParams").get(&uniform_name).clone();
                if pass::get(pass, "scopedParams").is_truthy() && scoped.is_truthy() {
                    let scoped_name = to_js_string(&scoped);
                    let current = pass::uniforms(pass)
                        .map(|u| u.get_or_undefined(&uniform_name).clone())
                        .unwrap_or_default();
                    if let Some(uniforms) = pass::uniforms_mut(pass) {
                        uniforms.insert(scoped_name.clone(), current);
                    }
                    scoped_param_changed = true;
                    p.broadcast_chain_scoped_param(index, &uniform_name, &scoped_name);
                }

                if spec.get("type").as_str() == Some("palette") {
                    palette_expansion = expand_palette_value(&converted).map_err(js_error)?;
                }
            }

            if let Some(expansion) = palette_expansion {
                let pass = &mut p.graph.passes[index];
                if let Some(uniforms) = pass::uniforms_mut(pass) {
                    for (u_name, u_value) in expansion.iter() {
                        if uniforms.contains_key(u_name) {
                            uniforms.insert(u_name.clone(), slice_copy(u_value));
                        }
                    }
                }
            }

            // A changed non-alpha param of an asyncInit effect re-renders its
            // overlay (debounced; unchanged params are no-ops).
            let node_id = pass::get(&p.graph.passes[index], "nodeId").clone();
            if node_id.is_truthy() {
                p.check_async_regen(
                    &to_js_string(&node_id),
                    &to_js_string(&effect_key),
                    step_params,
                );
            }
        }
        if scoped_param_changed {
            let defaults = p.collect_default_uniforms();
            p.recreate_textures(&defaults)?;
        }
        Ok(())
    }
}

impl ProgramHost for CanvasRenderer {
    fn mark_edit(&mut self) {
        if let Some(pipeline) = self.pipeline.as_mut() {
            pipeline.mark_edit();
        }
    }

    fn current_dsl(&self) -> String {
        self.current_dsl.clone()
    }

    fn set_current_dsl_value(&mut self, value: Value) {
        if let Value::String(s) = value {
            self.set_current_dsl(s);
        }
    }

    fn enums(&self) -> Rc<Value> {
        self.legacy_registry
            .as_ref()
            .map(|registry| Rc::new(Value::Object(registry.enums.clone())))
            .unwrap_or_else(|| self.enums.clone())
    }

    fn graph_passes(&mut self) -> Option<&mut Vec<Value>> {
        if self.program_passes.is_none() {
            let p = self.pipeline.as_mut()?;
            let passes = std::mem::take(&mut p.graph.passes);
            self.program_passes = Some(passes.into_iter().map(Value::Object).collect());
        }
        self.program_passes.as_mut()
    }

    fn broadcast_chain_scoped_param(
        &mut self,
        pass_index: usize,
        uniform_name: &str,
        scoped_name: &str,
    ) -> Result<(), JsError> {
        self.flush_program_passes();
        if let Some(p) = self.pipeline.as_mut() {
            p.broadcast_chain_scoped_param(pass_index, uniform_name, scoped_name);
        }
        Ok(())
    }

    fn check_async_regen(
        &mut self,
        node_id: &Value,
        effect_key: &Value,
        step_values: &Object,
    ) -> Result<(), JsError> {
        self.flush_program_passes();
        if let Some(p) = self.pipeline.as_mut() {
            p.check_async_regen(
                &to_js_string(node_id),
                &to_js_string(effect_key),
                step_values,
            );
        }
        Ok(())
    }

    fn collect_default_uniforms(&mut self) -> Result<Object, JsError> {
        self.flush_program_passes();
        Ok(self
            .pipeline
            .as_ref()
            .map(|p| p.collect_default_uniforms())
            .unwrap_or_default())
    }

    fn recreate_textures(&mut self, uniforms: Object) -> Result<(), JsError> {
        self.flush_program_passes();
        match self.pipeline.as_mut() {
            Some(p) => p.recreate_textures(&uniforms).map_err(render_to_js),
            None => Ok(()),
        }
    }

    fn state_id_of(&mut self, node_id: &str) -> Option<String> {
        self.graph_passes()?
            .iter()
            .find(|pass| pass.get("nodeId").as_str() == Some(node_id))?
            .get("stateId")
            .as_str()
            .map(str::to_owned)
    }

    fn set_uniform(&mut self, name: &str, value: &Value) -> Result<(), JsError> {
        self.flush_program_passes();
        match self.pipeline.as_mut() {
            Some(p) => p.set_uniform(name, value.clone()).map_err(render_to_js),
            None => Ok(()),
        }
    }
}

/// Cube export (`renderer/cubeExport.js`): assemble the six faces of
/// [`CanvasRenderer::render_cubemap`] into export layouts.
pub mod cube_export {
    use crate::backend::PixelData;

    const FACE_NAMES: [&str; 6] = ["px", "nx", "py", "ny", "pz", "nz"];

    /// `faceFileNames()`: `px.png` ... `nz.png`.
    pub fn face_file_names() -> Vec<String> {
        FACE_NAMES.iter().map(|n| format!("{n}.png")).collect()
    }

    /// `CROSS_CELL`: the horizontal-cross grid cell (column, row) of each face
    /// (+X, -X, +Y, -Y, +Z, -Z).
    pub const CROSS_CELL: [(usize, usize); 6] = [(0, 1), (2, 1), (1, 0), (1, 2), (1, 1), (3, 1)];

    /// `crossLayout(faces)`: a 4x3 horizontal cross of square faces.
    pub fn cross_layout(faces: &[PixelData]) -> PixelData {
        let size = faces[0].width as usize;
        let (w, h) = (size * 4, size * 3);
        let mut data = vec![0u8; w * h * 4];
        for (f, &(cx, cy)) in CROSS_CELL.iter().enumerate() {
            let Some(face) = faces.get(f) else {
                continue;
            };
            let (ox, oy) = (cx * size, cy * size);
            for y in 0..size {
                let dst = ((oy + y) * w + ox) * 4;
                let src = y * size * 4;
                data[dst..dst + size * 4].copy_from_slice(&face.data[src..src + size * 4]);
            }
        }
        PixelData {
            width: w as u32,
            height: h as u32,
            data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // getFrameTimeStats() of the reference (Node) over the same frame times.
    #[test]
    fn frame_time_stats_match_the_reference() {
        let mut times = FrameTimes::default();
        assert_eq!(times.stats(), FrameTimeStats::default());
        for ms in [16.6, 17.25, 15.9, 33.3, 16.0] {
            times.record(ms);
        }
        assert_eq!(
            times.stats(),
            FrameTimeStats {
                mean: 19.809999847412108,
                std: 6.7622774262810585,
                min: 15.899999618530273,
                max: 33.29999923706055,
                count: 5,
            }
        );
        for i in 0..130 {
            times.record(0.37 * f64::from(i) + 0.1);
        }
        assert_eq!(
            times.stats(),
            FrameTimeStats {
                mean: 25.815000007549923,
                std: 12.81673094559243,
                min: 3.799999952316284,
                max: 47.83000183105469,
                count: 120,
            }
        );
        times.reset();
        assert_eq!(times.stats().count, 0);
    }
}
