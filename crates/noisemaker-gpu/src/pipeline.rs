//! The pipeline executor (port of `runtime/pipeline.js`'s `Pipeline`).
//!
//! It owns the graph and the backend, allocates the global surfaces (`o0..o7`,
//! `geo0..7`, `vol0..7`, the `mesh0..7` triplets and every `global_*` texture the
//! graph names) and the graph's textures, and renders frames: global uniforms,
//! automation, per-frame ping-pong bindings, pass conditions and repeats, mip
//! regeneration, presentation and the end-of-frame buffer swap.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex, mpsc};

use indexmap::IndexMap;
use noisemaker_dsl::discrete_int::is_runtime_integer_function;
use noisemaker_dsl::js::{math_max, math_min, math_round, parse_float};
use noisemaker_dsl::shaders_pragma::is_legacy_1x_edition;
use noisemaker_dsl::{Object, Value};
use noisemaker_input::globals::{
    EMPTY_NOTE_GRID, InputGlobals, MIDI_NOTE_GRID_HEIGHT, MIDI_NOTE_GRID_WIDTH, NoteGridUpload,
};

use crate::automation::{
    AudioInputRequirements, AutomationContext, ExternalState, SharedAudioState, SharedMidiState,
    audio_input_requirements, is_automation_value, resolve_integer_function,
    resolve_uniform_value_for_edition,
};
use crate::backend::{Capabilities, FrameState, PixelData, TextureSnapshot, WebGpuBackend};
use crate::diagnostics::{DiagnosticCollector, codes};
use crate::error::RenderError;
use crate::graph::{Graph, pass};
use crate::hooks::{
    AsyncInitContext, AsyncInitEffect, EffectLifecycle, EffectRegistry, TextureImage, UpdateContext,
};
use crate::jsre::JsRegex;
use crate::jsv::{strict_equals, to_js_string, to_number};
use crate::preflight::{PreflightReport, mrt_format_bytes, preflight_effect};
use crate::simulation_clock::SimulationClock;
use crate::simulation_plan::{self, SimulationPlan};
use crate::sink::{CUBE_FACE_BASES, CanvasSink, SinkDescriptor, SinkManager};

/// Pipeline construction options.
#[derive(Clone, Default)]
pub struct PipelineOptions {
    /// `options.texturePooling`: share one backend texture among the members of
    /// each physical group of `graph.allocations` (default off).
    pub texture_pooling: bool,
    /// Effects with native lifecycle / asyncInit behavior.
    pub effects: EffectRegistry,
}

/// A global surface: double-buffered (`read`/`write`) or a mesh triplet.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Surface {
    pub read: Option<String>,
    pub write: Option<String>,
    pub current_frame: Option<f64>,
    pub positions: Option<String>,
    pub normals: Option<String>,
    pub uvs: Option<String>,
    pub width: Option<f64>,
    pub height: Option<f64>,
}

/// `getResourcePlan()`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResourcePlan {
    pub pooling: bool,
    pub allocations: IndexMap<String, Value>,
    pub shared_textures: Vec<Vec<String>>,
    pub textures: Vec<ResourceRecord>,
}

/// One materialized texture of a [`ResourcePlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResourceRecord {
    pub id: String,
    pub width: f64,
    pub height: f64,
    pub format: Value,
    pub virtual_textures: Vec<String>,
}

/// The per-pass viewport cache (`_viewportSpecSource` / `_viewportBox`).
#[derive(Debug, Clone, Default)]
struct ViewportCache {
    spec_source: Option<Value>,
    /// `_viewportBox === null`: an already-numeric viewport passes through.
    numeric: bool,
    /// `viewportResolved === spec` (set by the numeric branch).
    resolved_is_spec: bool,
}

/// A pending debounced async regeneration.
struct PendingRegen {
    due: std::time::Instant,
    params: Object,
}

/// A message from an asyncInit worker.
enum AsyncMessage {
    /// `updateTexture(texName, canvas)`.
    Update(String, TextureImage),
    /// The asyncInit settled (its promise resolved or rejected).
    Done(Result<(), String>),
}

/// One running asyncInit (`_asyncRenders.get(nodeId)`): its cancellation
/// flag and the channel its worker uploads through.
struct AsyncRun {
    /// `cancelled`; the worker holds the lock while it sends, so every message
    /// in the channel was sent before the run was cancelled.
    cancelled: Arc<Mutex<bool>>,
    messages: mpsc::Receiver<AsyncMessage>,
}

impl AsyncRun {
    /// The cancel function of `_asyncRenders`.
    fn cancel(&self) {
        *self.cancelled.lock().unwrap_or_else(|e| e.into_inner()) = true;
    }
}

/// The asyncInit context of a worker thread (`context` of `_startAsyncInit`).
struct WorkerContext {
    cancelled: Arc<Mutex<bool>>,
    sender: mpsc::Sender<AsyncMessage>,
    width: f64,
    height: f64,
    params: Object,
}

impl AsyncInitContext for WorkerContext {
    fn update_texture(&mut self, tex_name: &str, image: TextureImage) {
        let cancelled = self.cancelled.lock().unwrap_or_else(|e| e.into_inner());
        if *cancelled {
            return;
        }
        let _ = self
            .sender
            .send(AsyncMessage::Update(tex_name.to_owned(), image));
    }
    fn width(&self) -> f64 {
        self.width
    }
    fn height(&self) -> f64 {
        self.height
    }
    fn params(&self) -> &Object {
        &self.params
    }
    fn is_cancelled(&self) -> bool {
        *self.cancelled.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The pipeline executor.
pub struct Pipeline {
    pub graph: Graph,
    pub backend: WebGpuBackend,
    pub texture_pooling: bool,
    texture_aliases: IndexMap<String, String>,
    pub sink_manager: SinkManager,
    sink_descriptor: SinkDescriptor,
    disposed: bool,
    /// Structured diagnostics (`ERR_DIMENSION_FALLBACK`).
    pub diagnostics: DiagnosticCollector,
    warned_dimension_fallbacks: HashSet<String>,
    pub frame_index: f64,
    pub last_time: f64,
    has_time_reference: bool,
    simulation: Option<SimulationPlan>,
    simulation_clock: SimulationClock,
    step_surface_start: HashMap<String, (String, String)>,
    draw_surface_start: HashMap<String, (String, String)>,
    loop_running: bool,
    /// Global surfaces by name (a `Map`: insertion ordered).
    pub surfaces: IndexMap<String, Surface>,
    mip_targets: Vec<String>,
    pub global_uniforms: Object,
    pub width: f64,
    pub height: f64,
    frame_read_textures: IndexMap<String, Option<String>>,
    frame_write_textures: IndexMap<String, Option<String>>,
    pub animation_duration: f64,
    /// `_oscillatorPassProxy`: reused for every pass with automated uniforms.
    oscillator_pass_proxy: Object,
    /// `_resolvedUniforms`: swaps with the proxy's uniforms on every proxy use.
    resolved_uniforms: Object,
    pub last_pass_count: usize,
    pub is_compiling: bool,
    tile_offset: Option<[f64; 2]>,
    full_resolution: Option<[f64; 2]>,
    render_scale: Option<f64>,
    pub external_state: ExternalState,
    /// The external-input globals of `updateGlobalUniforms`.
    input_globals: InputGlobals,
    effects: EffectRegistry,
    async_renders: IndexMap<String, AsyncRun>,
    async_debounce: IndexMap<String, PendingRegen>,
    async_param_cache: HashMap<String, Object>,
    lifecycle_effects: IndexMap<String, Rc<RefCell<dyn EffectLifecycle>>>,
    init_lifecycle_done: HashSet<String>,
    runtime_uniforms: IndexMap<String, Object>,
    has_runtime_uniforms: bool,
    warned_volume_clamps: HashSet<String>,
    needs_midi_note_grid: bool,
    viewport_cache: HashMap<usize, ViewportCache>,
    /// `_feedbackSurfaces`: surfaces some pass reads before any pass writes and
    /// that some pass writes — cross-frame feedback, whose final bindings
    /// persist across frames like state surfaces instead of swapping. (A
    /// surface first written and then read is frame-local scratch, not here.)
    feedback_surfaces: HashSet<String>,
    /// The texture id presented by the last frame.
    pub last_presented: Option<String>,
    /// A diagnostic probe of the next frames: see [`PassProbe`].
    pub pass_probe: Option<PassProbe>,
}

/// A diagnostic probe: after every executed pass (each repeat iteration
/// counts) the listed textures are copied in the frame's command encoder, so
/// each snapshot holds exactly what the passes before it wrote. An id names a
/// global surface (`xyz_node_1` or `global_xyz_node_1`: the surface's current
/// frame read texture, which a pass that wrote it has just made current) or
/// a backend texture. `parity/batch-golden.mjs --dump-passes` takes the same
/// snapshots in the reference page.
#[derive(Default)]
pub struct PassProbe {
    /// The texture or surface ids to snapshot.
    pub ids: Vec<String>,
    /// The snapshots taken, in order.
    pub snapshots: Vec<PassSnapshot>,
}

/// One snapshot of a [`PassProbe`].
pub struct PassSnapshot {
    /// The executed-pass ordinal within its frame (0-based).
    pub ordinal: usize,
    /// The pass id.
    pub pass_id: String,
    /// The requested id.
    pub id: String,
    /// The backend texture it resolved to.
    pub texture_id: String,
    pub snapshot: TextureSnapshot,
}

const SURFACE_USAGE: &str = r#"["render","sample","copySrc","copyDst","storage"]"#;

fn surface_usage() -> Value {
    Value::from_json(SURFACE_USAGE).unwrap()
}

/// `Math.pow(base, exponent)` (`1 ** ±Infinity` is NaN in JavaScript).
fn js_pow(base: f64, exponent: f64) -> f64 {
    if exponent.is_infinite() && base.abs() == 1.0 {
        return f64::NAN;
    }
    base.powf(exponent)
}

/// `isStateSurface(name)` of `swapBuffers`: surfaces whose final bindings persist
/// across frames instead of swapping.
pub fn is_state_surface(name: &str) -> bool {
    if matches!(name, "xyz" | "vel" | "rgba" | "trail") {
        return true;
    }
    if name.ends_with("_xyz")
        || name.ends_with("_vel")
        || name.ends_with("_rgba")
        || name.ends_with("_trail")
    {
        return true;
    }
    if name.contains("state") || name.contains("State") {
        return true;
    }
    JsRegex::new(r"^(xyz|vel|rgba|points_trail)_(node_\d+|id_[^@]+@.+)$", "").test(name)
}

/// The pipeline's `parseGlobalName`: `global_<name>` only.
pub fn parse_global_name(tex_id: &Value) -> Option<String> {
    tex_id.as_str()?.strip_prefix("global_").map(str::to_owned)
}

impl Pipeline {
    /// `new Pipeline(graph, backend, options)`.
    pub fn new(graph: Graph, backend: WebGpuBackend, options: PipelineOptions) -> Pipeline {
        let mut sink_manager = SinkManager::default();
        sink_manager
            .add(Box::new(CanvasSink::default()))
            .expect("a new sink manager accepts sinks");
        let mut proxy = Object::new();
        proxy.insert("uniforms", Value::object());
        Pipeline {
            graph,
            backend,
            texture_pooling: options.texture_pooling,
            texture_aliases: IndexMap::new(),
            sink_manager,
            sink_descriptor: SinkDescriptor::default(),
            disposed: false,
            diagnostics: DiagnosticCollector::default(),
            warned_dimension_fallbacks: HashSet::new(),
            frame_index: 0.0,
            last_time: 0.0,
            has_time_reference: false,
            simulation: None,
            simulation_clock: SimulationClock::new(10.0),
            step_surface_start: HashMap::new(),
            draw_surface_start: HashMap::new(),
            loop_running: false,
            surfaces: IndexMap::new(),
            mip_targets: Vec::new(),
            global_uniforms: Object::new(),
            width: 0.0,
            height: 0.0,
            frame_read_textures: IndexMap::new(),
            frame_write_textures: IndexMap::new(),
            animation_duration: 10.0,
            oscillator_pass_proxy: proxy,
            resolved_uniforms: Object::new(),
            last_pass_count: 0,
            is_compiling: false,
            tile_offset: None,
            full_resolution: None,
            render_scale: None,
            external_state: ExternalState::default(),
            input_globals: InputGlobals::default(),
            effects: options.effects,
            async_renders: IndexMap::new(),
            async_debounce: IndexMap::new(),
            async_param_cache: HashMap::new(),
            lifecycle_effects: IndexMap::new(),
            init_lifecycle_done: HashSet::new(),
            runtime_uniforms: IndexMap::new(),
            has_runtime_uniforms: false,
            warned_volume_clamps: HashSet::new(),
            needs_midi_note_grid: false,
            viewport_cache: HashMap::new(),
            feedback_surfaces: HashSet::new(),
            last_presented: None,
            pass_probe: None,
        }
    }

    /// The backend texture a probe id names: a global surface (by name or as
    /// `global_<name>`) resolves to its current read texture (within a frame,
    /// the frame-local read binding), anything else to the backend texture of
    /// that id.
    pub fn resolve_probe_texture(&self, id: &str, in_frame: bool) -> Option<String> {
        let surface = if self.surfaces.contains_key(id) {
            Some(id)
        } else {
            id.strip_prefix("global_")
                .filter(|name| self.surfaces.contains_key(*name))
        };
        match surface {
            Some(name) => {
                let frame = in_frame
                    .then(|| self.frame_read_textures.get(name).cloned().flatten())
                    .flatten();
                frame.or_else(|| self.surfaces.get(name).and_then(|s| s.read.clone()))
            }
            None => self
                .backend
                .textures
                .contains_key(id)
                .then(|| id.to_owned()),
        }
    }

    /// Take the [`PassProbe`] snapshots after executed pass `ordinal`.
    fn take_probe_snapshots(&mut self, p: &Object, ordinal: usize) {
        let Some(ids) = self.pass_probe.as_ref().map(|probe| probe.ids.clone()) else {
            return;
        };
        let pass_id = to_js_string(pass::get(p, "id"));
        for id in ids {
            let Some(texture_id) = self.resolve_probe_texture(&id, true) else {
                continue;
            };
            let Some(snapshot) = self.backend.snapshot_texture(&texture_id) else {
                continue;
            };
            if let Some(probe) = self.pass_probe.as_mut() {
                probe.snapshots.push(PassSnapshot {
                    ordinal,
                    pass_id: pass_id.clone(),
                    id,
                    texture_id,
                    snapshot,
                });
            }
        }
    }

    /// `pipeline.graph = newGraph` (`recompile`): swap in a new graph. Caches
    /// the reference keeps on pass objects (resolved viewports) go with the
    /// old graph.
    pub fn swap_graph(&mut self, graph: Graph) {
        self.graph = graph;
        self.simulation = None;
        self.simulation_clock.reset();
        self.viewport_cache.clear();
    }

    /// Prepare the new graph's programs and resources before committing a reload.
    /// Async workers, lifecycle hooks and sinks keep their current state on failure.
    pub(crate) fn recompile_graph(&mut self, graph: Graph) -> Result<(), RenderError> {
        self.poll_async_effects()?;
        let previous_graph = std::mem::replace(&mut self.graph, graph);
        let previous_simulation = self.simulation.take();
        let previous_surfaces = self.surfaces.clone();
        let previous_aliases = self.texture_aliases.clone();
        let previous_mips = self.mip_targets.clone();
        let previous_midi = self.needs_midi_note_grid;
        let previous_volume_warnings = self.warned_volume_clamps.clone();
        self.backend.begin_resource_update();
        let validation_scope = self
            .backend
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let prepared = (|| {
            self.create_surfaces()?;
            let defaults = self.collect_default_uniforms();
            self.recreate_textures(&defaults)?;
            self.compile_programs()
        })();
        let validation = pollster::block_on(validation_scope.pop());
        let prepared = prepared.and_then(|()| match validation {
            Some(error) => Err(RenderError::thrown(
                "ERR_DEVICE_VALIDATION",
                &[("detail", Value::from(error.to_string()))],
            )),
            None => Ok(()),
        });
        self.backend.finish_resource_update(prepared.is_ok());
        if let Err(error) = prepared {
            self.graph = previous_graph;
            self.simulation = previous_simulation;
            self.surfaces = previous_surfaces;
            self.texture_aliases = previous_aliases;
            self.mip_targets = previous_mips;
            self.needs_midi_note_grid = previous_midi;
            self.warned_volume_clamps = previous_volume_warnings;
            return Err(error);
        }
        self.simulation_clock.reset();
        self.viewport_cache.clear();
        self.restart_async_effects();
        self.init_lifecycle_effects();
        Ok(())
    }

    /// `getCapabilities()`.
    pub fn get_capabilities(&self) -> Capabilities {
        self.backend.capabilities.clone()
    }

    /// `setAnimationDuration(seconds)`.
    pub fn set_animation_duration(&mut self, seconds: f64) {
        self.animation_duration = seconds;
        self.simulation_clock.set_loop_duration(seconds);
    }

    /// `setMidiState(midiState)`.
    pub fn set_midi_state(&mut self, midi: Option<SharedMidiState>) {
        self.external_state.midi = midi;
    }

    /// `setAudioState(audioState)`.
    pub fn set_audio_state(&mut self, audio: Option<SharedAudioState>) {
        self.external_state.audio = audio;
    }

    /// The effect registry the pipeline asks for native hooks (`getEffect`).
    pub fn effects(&self) -> &EffectRegistry {
        &self.effects
    }

    /// `shouldDeferRender()`.
    pub fn should_defer_render(&mut self) -> bool {
        self.sink_manager.should_defer_render()
    }

    /// `init(width, height)`: initialize the backend, compile every program, size.
    pub fn init(&mut self, width: f64, height: f64) -> Result<(), RenderError> {
        self.backend.init();
        self.compile_programs()?;
        self.resize(width, height)
    }

    /// `compilePrograms()`: compile each distinct program of the graph's passes.
    pub fn compile_programs(&mut self) -> Result<(), RenderError> {
        self.is_compiling = true;
        let result = (|| {
            let mut compiled: Vec<Value> = Vec::new();
            for i in 0..self.graph.passes.len() {
                let program = pass::get(&self.graph.passes[i], "program").clone();
                if compiled.iter().any(|p| p == &program) {
                    continue;
                }
                let Some(spec) = self.resolve_program_spec(&self.graph.passes[i]).cloned() else {
                    return Err(RenderError::thrown(
                        "ERR_PROGRAM_SPEC_MISSING",
                        &[
                            ("program", program),
                            ("pass", pass::get(&self.graph.passes[i], "id").clone()),
                        ],
                    ));
                };
                self.backend
                    .compile_program(&to_js_string(&program), &spec)?;
                compiled.push(program);
            }
            Ok(())
        })();
        self.is_compiling = false;
        result
    }

    /// `resolveProgramSpec(pass)`.
    pub fn resolve_program_spec(&self, pass: &Object) -> Option<&Value> {
        self.graph
            .programs
            .get(&pass::program(pass))
            .filter(|spec| spec.is_truthy())
    }

    /// `resize(width, height)`: (re)create surfaces and textures for the new size.
    pub fn resize(&mut self, width: f64, height: f64) -> Result<(), RenderError> {
        let previous = self.simulation_texture_records();
        self.width = width;
        self.height = height;
        self.sink_descriptor.width = width;
        self.sink_descriptor.height = height;
        self.sink_manager.configure(&self.sink_descriptor);
        self.create_surfaces()?;
        self.refresh_mip_targets();
        let defaults = self.collect_default_uniforms();
        self.recreate_textures(&defaults)?;
        self.reset_clock_if_textures_changed(previous);
        self.init_async_effects()?;
        self.init_lifecycle_effects();
        Ok(())
    }

    /// `initLifecycleEffects()`.
    pub fn init_lifecycle_effects(&mut self) {
        self.lifecycle_effects.clear();
        let mut seen = HashSet::new();
        for p in &self.graph.passes {
            let key = pass::get(p, "effectKey");
            if !key.is_truthy() {
                continue;
            }
            let key = to_js_string(key);
            if !seen.insert(key.clone()) {
                continue;
            }
            let Some(lifecycle) = self.effects.get(&key).and_then(|e| e.lifecycle.clone()) else {
                continue;
            };
            let (has_init, has_update, has_destroy) = {
                let l = lifecycle.borrow();
                (l.has_on_init(), l.has_on_update(), l.has_on_destroy())
            };
            if !has_init && !has_update && !has_destroy {
                continue;
            }
            self.lifecycle_effects
                .insert(key.clone(), lifecycle.clone());
            if has_init && !self.init_lifecycle_done.contains(&key) {
                self.init_lifecycle_done.insert(key);
                lifecycle.borrow_mut().on_init();
            }
        }
    }

    /// `_invokeUpdateHooks(time, deltaTime)`.
    fn invoke_update_hooks(&mut self, time: f64, delta: f64) {
        self.has_runtime_uniforms = false;
        self.runtime_uniforms.clear();
        for (key, lifecycle) in &self.lifecycle_effects {
            if !lifecycle.borrow().has_on_update() {
                continue;
            }
            let context = UpdateContext {
                time,
                delta,
                uniforms: &self.global_uniforms,
            };
            if let Some(uniforms) = lifecycle.borrow_mut().on_update(&context) {
                self.runtime_uniforms.insert(key.clone(), uniforms);
                self.has_runtime_uniforms = true;
            }
        }
    }

    /// `_withRuntimeUniforms(pass, runtimeUniforms)`: hook uniforms fill only keys
    /// the pass does not resolve.
    fn with_runtime_uniforms(pass: &Object, runtime: &Object) -> Object {
        let mut merged = pass::uniforms(pass).cloned().unwrap_or_default();
        for (key, value) in runtime.iter() {
            if merged.get_or_undefined(key).is_undefined() {
                merged.insert(key.clone(), value.clone());
            }
        }
        let mut out = pass.clone();
        out.insert("uniforms", Value::Object(merged));
        out
    }

    /// `initAsyncEffects()`: cancel every running asyncInit and pending
    /// regeneration, clear the parameter cache, and start the asyncInit of
    /// each node whose effect has one, with `params` = a copy of the global
    /// uniforms.
    pub fn init_async_effects(&mut self) -> Result<(), RenderError> {
        // Full reset before re-rendering: cancel in-flight traces (including
        // nodes no longer present in the current graph), drop pending debounced
        // regens, and clear the param cache.
        self.poll_async_effects()?;
        self.restart_async_effects();
        Ok(())
    }

    fn restart_async_effects(&mut self) {
        for run in self.async_renders.values() {
            run.cancel();
        }
        self.async_renders.clear();
        self.async_debounce.clear();
        self.async_param_cache.clear();
        let mut seen = HashSet::new();
        let mut starts = Vec::new();
        for p in &self.graph.passes {
            let key = pass::get(p, "effectKey");
            let node = pass::get(p, "nodeId");
            if !key.is_truthy() || !node.is_truthy() {
                continue;
            }
            let key = to_js_string(key);
            if self
                .effects
                .get(&key)
                .and_then(|e| e.async_init.as_ref())
                .is_none_or(|hook| !hook.applies_to_pass(p))
            {
                continue;
            }
            let node = to_js_string(node);
            if seen.insert(node.clone()) {
                starts.push((node, key));
            }
        }
        for (node, key) in starts {
            let params = self.global_uniforms.clone();
            self.start_async_init(&node, &key, params);
        }
    }

    /// `_regenAsyncForUniform(uniformName)`: run `checkAsyncRegen` for every
    /// asyncInit node whose effect reads this uniform, with the node's current
    /// param values.
    fn regen_async_for_uniform(&mut self, uniform_name: &str) {
        let mut seen = HashSet::new();
        let mut regens = Vec::new();
        for p in &self.graph.passes {
            let node = pass::get(p, "nodeId");
            let key = pass::get(p, "effectKey");
            if !node.is_truthy() || !key.is_truthy() {
                continue;
            }
            let node = to_js_string(node);
            if seen.contains(&node) {
                continue;
            }
            let key = to_js_string(key);
            let Some(effect) = self.effects.get(&key) else {
                continue;
            };
            if effect
                .async_init
                .as_ref()
                .is_none_or(|hook| !hook.applies_to_pass(p))
            {
                continue;
            }
            let uniforms = pass::uniforms(p);
            let mut params = Object::new();
            let mut reads = false;
            for (param_name, spec) in effect.globals.iter() {
                let uniform = match spec.get("uniform") {
                    v if v.is_truthy() => to_js_string(v),
                    _ => param_name.clone(),
                };
                if uniform == uniform_name {
                    reads = true;
                }
                let value = match uniforms.map(|u| u.get_or_undefined(&uniform)) {
                    Some(v) if !v.is_nullish() => v,
                    _ => self.global_uniforms.get_or_undefined(&uniform),
                };
                if !matches!(value, Value::Undefined) {
                    params.insert(param_name.clone(), value.clone());
                }
            }
            if !reads {
                continue;
            }
            seen.insert(node.clone());
            regens.push((node, key, params));
        }
        for (node, key, params) in regens {
            self.check_async_regen(&node, &key, &params);
        }
    }

    /// `checkAsyncRegen(nodeId, effectKey, stepValues)`: schedule a debounced
    /// regeneration when a scalar parameter of an asyncInit effect changed.
    pub fn check_async_regen(&mut self, node_id: &str, effect_key: &str, step_values: &Object) {
        let Some(effect) = self.effects.get(effect_key) else {
            return;
        };
        if effect.async_init.as_ref().is_none_or(|hook| {
            !self.graph.passes.iter().any(|pass| {
                pass::get(pass, "nodeId").as_str() == Some(node_id)
                    && pass::get(pass, "effectKey").as_str() == Some(effect_key)
                    && hook.applies_to_pass(pass)
            })
        }) {
            return;
        }
        let globals = effect.globals.clone();
        let cache = self
            .async_param_cache
            .entry(node_id.to_owned())
            .or_default();
        let mut changed = false;
        for (name, value) in step_values.iter() {
            if name == "alpha" || name.starts_with('_') || value.is_nullish() {
                continue;
            }
            // Automation configs and vector values are object-shaped; async
            // overlays consume only scalar params.
            if matches!(value, Value::Object(_) | Value::Array(_)) {
                continue;
            }
            if !globals.get_or_undefined(name).is_truthy() {
                continue;
            }
            if !strict_equals(cache.get_or_undefined(name), value) {
                changed = true;
                cache.insert(name.clone(), value.clone());
            }
        }
        if changed {
            // `_startAsyncInit(nodeId, effectDef, {debounce: true, params})`:
            // (re)arm the node's 300 ms timer.
            self.async_debounce.shift_remove(node_id);
            self.async_debounce.insert(
                node_id.to_owned(),
                PendingRegen {
                    due: std::time::Instant::now() + std::time::Duration::from_millis(300),
                    params: step_values.clone(),
                },
            );
        }
    }

    /// Whether a debounced regeneration is pending (`_asyncDebounceTimers.size`).
    pub fn has_pending_async_regens(&self) -> bool {
        !self.async_debounce.is_empty()
    }

    /// Whether an asyncInit is still running (its promise has not settled).
    pub fn has_running_async_effects(&self) -> bool {
        !self.async_renders.is_empty()
    }

    /// Fire the debounced regenerations whose 300 ms timer has elapsed (the
    /// reference's `setTimeout` callbacks). The pipeline calls it at the start
    /// of every frame; a host without a frame loop calls it from its own timer.
    pub fn run_due_async_regens(&mut self) -> Result<(), RenderError> {
        self.fire_async_regens(Some(std::time::Instant::now()))
    }

    /// Fire every pending debounced regeneration now, whatever its timer (a
    /// host-driven tick: the settled state a host reaches 300 ms after the last
    /// parameter change).
    pub fn flush_async_regens(&mut self) -> Result<(), RenderError> {
        self.fire_async_regens(None)
    }

    fn fire_async_regens(&mut self, now: Option<std::time::Instant>) -> Result<(), RenderError> {
        let due: Vec<String> = self
            .async_debounce
            .iter()
            .filter(|(_, p)| now.is_none_or(|now| p.due <= now))
            .map(|(k, _)| k.clone())
            .collect();
        for node in due {
            let Some(pending) = self.async_debounce.shift_remove(&node) else {
                continue;
            };
            let key = self
                .graph
                .passes
                .iter()
                .find(|p| pass::get(p, "nodeId").as_str() == Some(node.as_str()))
                .map(|p| to_js_string(pass::get(p, "effectKey")));
            if let Some(key) = key {
                self.poll_async_effects()?;
                self.start_async_init(&node, &key, pending.params);
            }
        }
        Ok(())
    }

    /// `_startAsyncInit(nodeId, effectDef)`: cancel the node's previous run and
    /// start the effect's asyncInit on a worker thread.
    fn start_async_init(&mut self, node_id: &str, effect_key: &str, params: Object) {
        if let Some(previous) = self.async_renders.shift_remove(node_id) {
            previous.cancel();
        }
        let Some(effect): Option<Arc<dyn AsyncInitEffect>> = self
            .effects
            .get(effect_key)
            .and_then(|e| e.async_init.clone())
        else {
            return;
        };
        // An automated param (oscillator, MIDI, audio) is a config object, not
        // a number; an overlay drawn once cannot follow it, so it is drawn at
        // the param's default rather than from NaN.
        let mut params = params;
        let globals = self
            .effects
            .get(effect_key)
            .map(|e| e.globals.clone())
            .unwrap_or_default();
        for (param_name, spec) in globals.iter() {
            if is_automation_value(params.get_or_undefined(param_name)) {
                params.insert(param_name.clone(), spec.get("default").clone());
            }
        }
        // Remember the scalar values this overlay is drawn from: a later
        // checkAsyncRegen with the same values leaves it alone, and one with
        // other values (a step value, a stale host value) redraws it.
        let mut drawn = Object::new();
        for (param_name, spec) in globals.iter() {
            let value = match params.get_or_undefined(param_name) {
                v if !v.is_nullish() => v,
                _ => params.get_or_undefined(&to_js_string(spec.get("uniform"))),
            };
            if !value.is_nullish() && !matches!(value, Value::Object(_) | Value::Array(_)) {
                drawn.insert(param_name.clone(), value.clone());
            }
        }
        self.async_param_cache.insert(node_id.to_owned(), drawn);
        let cancelled = Arc::new(Mutex::new(false));
        let (sender, messages) = mpsc::channel();
        let mut context = WorkerContext {
            cancelled: cancelled.clone(),
            sender,
            width: self.width,
            height: self.height,
            params,
        };
        let spawned = std::thread::Builder::new()
            .name(format!("asyncInit {node_id}"))
            .spawn(move || {
                let result = effect.async_init(&mut context);
                let _ = context.sender.send(AsyncMessage::Done(result));
            });
        if let Err(e) = spawned {
            eprintln!("[Pipeline] asyncInit error for {node_id}: {e}");
            return;
        }
        self.async_renders.insert(
            node_id.to_owned(),
            AsyncRun {
                cancelled,
                messages,
            },
        );
    }

    /// Upload the images the running asyncInits sent since the last poll
    /// (`updateTexture` -> `backend.updateTextureFromSource(`${nodeId}_${texName}`,
    /// canvas)`) and forget the runs that settled. Rejections are logged as the
    /// reference logs them. The pipeline polls at the start of every frame.
    pub fn poll_async_effects(&mut self) -> Result<(), RenderError> {
        self.drain_async_effects(false)
    }

    /// Block until every running asyncInit has settled, uploading what each
    /// sends.
    pub fn wait_async_effects(&mut self) -> Result<(), RenderError> {
        self.drain_async_effects(true)
    }

    /// Fire every pending regeneration and wait for every asyncInit, until no
    /// work is left: the state of a host that waited for its overlays.
    pub fn settle_async_effects(&mut self) -> Result<(), RenderError> {
        while self.has_pending_async_regens() || self.has_running_async_effects() {
            self.flush_async_regens()?;
            self.wait_async_effects()?;
        }
        Ok(())
    }

    fn drain_async_effects(&mut self, block: bool) -> Result<(), RenderError> {
        let mut uploads: IndexMap<String, TextureImage> = IndexMap::new();
        let mut settled = Vec::new();
        for (node, run) in &self.async_renders {
            loop {
                let message = if block {
                    match run.messages.recv() {
                        Ok(m) => m,
                        Err(_) => {
                            settled.push(node.clone());
                            break;
                        }
                    }
                } else {
                    match run.messages.try_recv() {
                        Ok(m) => m,
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            settled.push(node.clone());
                            break;
                        }
                    }
                };
                match message {
                    AsyncMessage::Update(tex_name, image) => {
                        // Only the latest image of a texture reaches the GPU
                        // before the next frame reads it.
                        let id = format!("{node}_{tex_name}");
                        uploads.shift_remove(&id);
                        uploads.insert(id, image);
                    }
                    AsyncMessage::Done(result) => {
                        if let Err(e) = result {
                            eprintln!("[Pipeline] asyncInit error for {node}: {e}");
                        }
                        settled.push(node.clone());
                        break;
                    }
                }
            }
        }
        for node in settled {
            self.async_renders.shift_remove(&node);
        }
        for (id, image) in uploads {
            // An upload failure inside an asyncInit rejects its promise, which
            // the reference logs.
            if let Err(e) = self.backend.update_texture_from_rgba8(
                &id,
                image.width,
                image.height,
                &image.data,
                image.flip_y,
            ) {
                eprintln!("[Pipeline] asyncInit error for {id}: {e}");
            }
        }
        Ok(())
    }

    /// `collectDefaultUniforms()`: every pass's uniforms merged in pass order.
    pub fn collect_default_uniforms(&self) -> Object {
        let mut uniforms = Object::new();
        for p in &self.graph.passes {
            if let Some(u) = pass::uniforms(p) {
                uniforms.assign(u);
            }
        }
        uniforms
    }

    /// `getAudioInputRequirements()`: the browser audio captures the graph
    /// reads (effects tagged `audio` and every `audio()` descriptor).
    pub fn get_audio_input_requirements(&self) -> AudioInputRequirements {
        audio_input_requirements(&self.graph.passes, |p| {
            let key = pass::get(p, "effectKey");
            key.is_truthy()
                && EffectRegistry::catalog_tags(&to_js_string(key))
                    .iter()
                    .any(|t| t == "audio")
        })
    }

    /// `isVolumeSizeUniform(name)`.
    pub fn is_volume_size_uniform(name: &str) -> bool {
        name == "volumeSize"
            || name.starts_with("volumeSize_chain_")
            || name.starts_with("volumeSize_node_")
            || name.starts_with("volumeSize_id_")
    }

    /// `clampVolumeSize(value)`: snap a volume size down (power of two from 16) so
    /// its `size x size²` atlas fits the device's maximum texture size.
    pub fn clamp_volume_size(&mut self, value: f64) -> f64 {
        let max = self.backend.capabilities.max_texture_size as f64;
        if max == 0.0 || value * value <= max {
            return value;
        }
        let mut clamped = 16.0;
        while (clamped * 2.0) * (clamped * 2.0) <= max && clamped * 2.0 < value {
            clamped *= 2.0;
        }
        let key = format!(
            "{}->{}",
            to_js_string(&Value::Number(value)),
            to_js_string(&Value::Number(clamped))
        );
        self.warned_volume_clamps.insert(key);
        clamped
    }

    /// `clampGraphVolumeSizes()`.
    pub fn clamp_graph_volume_sizes(&mut self) {
        for i in 0..self.graph.passes.len() {
            let Some(uniforms) = pass::uniforms(&self.graph.passes[i]) else {
                continue;
            };
            let keys: Vec<String> = uniforms.keys().cloned().collect();
            for key in keys {
                if !Self::is_volume_size_uniform(&key) {
                    continue;
                }
                let Some(Value::Number(value)) = pass::uniforms(&self.graph.passes[i])
                    .and_then(|u| u.get(&key))
                    .cloned()
                else {
                    continue;
                };
                let clamped = self.clamp_volume_size(value);
                if clamped != value {
                    pass::uniforms_mut(&mut self.graph.passes[i])
                        .unwrap()
                        .insert(key, Value::Number(clamped));
                }
            }
        }
    }

    /// `applyMrtFormatBudget()`: demote trailing rgba32f attachments of MRT passes
    /// over the device's color-attachment byte budget to rgba16f.
    pub fn apply_mrt_format_budget(&mut self) {
        let budget = self.backend.capabilities.max_color_bytes_per_sample;
        if budget == 0 {
            return;
        }
        let Some(textures) = self.graph.textures.as_mut() else {
            return;
        };
        for p in &self.graph.passes {
            let Some(outputs) = pass::outputs(p) else {
                continue;
            };
            let ids: Vec<String> = outputs.values().map(to_js_string).collect();
            if ids.len() <= 1 {
                continue;
            }
            let mut total: u32 = ids
                .iter()
                .map(|id| {
                    mrt_format_bytes(
                        textures
                            .get(id)
                            .map(|s| s.get_or_undefined("format"))
                            .unwrap_or(&Value::Undefined),
                    )
                })
                .sum();
            if total <= budget {
                continue;
            }
            for id in ids.iter().rev() {
                if total <= budget {
                    break;
                }
                let Some(spec) = textures.get_mut(id) else {
                    continue;
                };
                if matches!(
                    spec.get_or_undefined("format").as_str(),
                    Some("rgba32f" | "rgba32float")
                ) {
                    spec.insert("format", Value::from("rgba16f"));
                    total -= 8;
                }
            }
        }
    }

    /// `recreateTexturePreserving(texId, spec)`: recreate a 2D texture, resampling
    /// a persistent texture's contents into the replacement.
    pub fn recreate_texture_preserving(
        &mut self,
        tex_id: &str,
        spec: &Object,
    ) -> Result<(), RenderError> {
        let existing = self.backend.textures.get(tex_id).cloned();
        let mut preserve_id = None;
        if let Some(existing) = existing
            && !existing.is_3d
            && existing.persistent == Some(true)
        {
            let id = format!("{tex_id}__preserve_tmp");
            let mut tmp = Object::new();
            tmp.insert("width", Value::Number(existing.width));
            tmp.insert("height", Value::Number(existing.height));
            tmp.insert("format", existing.format.clone());
            tmp.insert(
                "usage",
                // A mipmapped source is copied through the WebGPU resample
                // path even when this temporary has the same dimensions.
                Value::from_json(r#"["render","sample","copySrc","copyDst"]"#).unwrap(),
            );
            self.backend.create_texture(&id, &tmp)?;
            self.backend.copy_texture(tex_id, &id);
            preserve_id = Some(id);
        }
        self.backend.destroy_texture(tex_id);
        self.backend.create_texture(tex_id, spec)?;
        if let Some(id) = preserve_id {
            self.backend.copy_texture(&id, tex_id);
            self.backend.destroy_texture(&id);
        }
        Ok(())
    }

    /// `refreshMipTargets()`.
    pub fn refresh_mip_targets(&mut self) {
        self.mip_targets.clear();
        let Some(textures) = &self.graph.textures else {
            return;
        };
        for (tex_id, spec) in textures {
            if !spec.get_or_undefined("mipmaps").is_truthy() {
                continue;
            }
            if tex_id.starts_with("global_") {
                if let Some(name) = parse_global_name(&Value::from(tex_id.as_str()))
                    && let Some(surface) = self.surfaces.get(&name)
                {
                    self.mip_targets.extend(surface.read.clone());
                    self.mip_targets.extend(surface.write.clone());
                }
            } else {
                self.mip_targets.push(tex_id.clone());
            }
        }
    }

    fn surface_spec(
        width: f64,
        height: f64,
        format: &Value,
        mipmaps: bool,
        persistent: bool,
    ) -> Object {
        let mut spec = Object::new();
        spec.insert("width", Value::Number(width));
        spec.insert("height", Value::Number(height));
        spec.insert("format", format.clone());
        spec.insert("usage", surface_usage());
        spec.insert("mipmaps", Value::Bool(mipmaps));
        spec.insert("persistent", Value::Bool(persistent));
        spec
    }

    /// `createSurfaces()`: the global surfaces (`o0..o7`, `geo0..7`, `vol0..7` and
    /// every `global_*` id the passes name) and the `mesh0..7` triplets.
    pub fn create_surfaces(&mut self) -> Result<(), RenderError> {
        self.clamp_graph_volume_sizes();
        self.apply_mrt_format_budget();

        let mut names: IndexMap<String, ()> = IndexMap::new();
        for prefix in ["o", "geo", "vol"] {
            for i in 0..8 {
                names.insert(format!("{prefix}{i}"), ());
            }
        }
        let defaults = self.collect_default_uniforms();
        let mesh_pattern = JsRegex::new(r"^mesh\d+_(positions|normals|uvs)$", "");
        // A surface some pass reads before any pass writes and that some pass
        // writes is cross-frame feedback; one first written and then read is
        // frame-local scratch (such as Lenia's clear/deposit density target).
        let mut read_before_write: HashSet<String> = HashSet::new();
        let mut written: HashSet<String> = HashSet::new();
        for p in &self.graph.passes {
            if let Some(inputs) = pass::get(p, "inputs").as_object() {
                for id in inputs.values() {
                    if let Some(name) = parse_global_name(id)
                        && !mesh_pattern.test(&name)
                    {
                        if !written.contains(&name) {
                            read_before_write.insert(name.clone());
                        }
                        names.insert(name, ());
                    }
                }
            }
            // WebGL2's compute fallback uses storageTextures only when the pass
            // has no explicit outputs.
            let outputs = match pass::get(p, "outputs").as_object() {
                Some(outputs) => Some(outputs.clone()),
                None => pass::get(p, "storageTextures").as_object().cloned(),
            };
            if let Some(outputs) = outputs {
                for id in outputs.values() {
                    if let Some(name) = parse_global_name(id)
                        && !mesh_pattern.test(&name)
                    {
                        written.insert(name.clone());
                        names.insert(name, ());
                    }
                }
            }
        }
        self.feedback_surfaces = read_before_write.intersection(&written).cloned().collect();
        self.needs_midi_note_grid = self.graph.passes.iter().any(|p| {
            pass::inputs(p).is_some_and(|inputs| {
                inputs
                    .values()
                    .any(|id| id.as_str() == Some("midiNoteGrid"))
            })
        });

        let volume = JsRegex::new(r"^vol[0-7]$", "");
        for name in names.keys() {
            let is_volume = volume.test(name);
            let mut surface_width = if is_volume { 64.0 } else { self.width };
            let mut surface_height = if is_volume { 4096.0 } else { self.height };
            let mut surface_format = Value::from("rgba16f");
            let tex_spec = self
                .graph
                .textures
                .as_ref()
                .and_then(|t| t.get(&format!("global_{name}")))
                .cloned();
            if let Some(spec) = &tex_spec {
                surface_width = self.resolve_dimension(
                    spec.get_or_undefined("width"),
                    self.width,
                    &defaults,
                    1.0,
                )?;
                surface_height = self.resolve_dimension(
                    spec.get_or_undefined("height"),
                    self.height,
                    &defaults,
                    1.0,
                )?;
                let format = spec.get_or_undefined("format");
                if format.is_truthy() {
                    surface_format = format.clone();
                }
            }
            let mipmaps = tex_spec
                .as_ref()
                .is_some_and(|s| matches!(s.get_or_undefined("mipmaps"), Value::Bool(true)));
            let persistent = tex_spec
                .as_ref()
                .is_some_and(|s| matches!(s.get_or_undefined("persistent"), Value::Bool(true)));
            let spec = Self::surface_spec(
                surface_width,
                surface_height,
                &surface_format,
                mipmaps,
                persistent,
            );
            let read_id = format!("global_{name}_read");
            let write_id = format!("global_{name}_write");

            if let Some(old) = self.surfaces.get(name).cloned() {
                let matches = |id: &Option<String>| {
                    id.as_ref()
                        .and_then(|id| self.backend.textures.get(id))
                        .is_some_and(|t| {
                            t.width == surface_width
                                && t.height == surface_height
                                && strict_equals(&t.format, &surface_format)
                        })
                };
                if matches(&old.read) && matches(&old.write) {
                    continue;
                }
                self.recreate_texture_preserving(&read_id, &spec)?;
                self.recreate_texture_preserving(&write_id, &spec)?;
                continue;
            }
            self.backend.create_texture(&read_id, &spec)?;
            self.backend.create_texture(&write_id, &spec)?;
            self.surfaces.insert(
                name.clone(),
                Surface {
                    read: Some(read_id),
                    write: Some(write_id),
                    current_frame: Some(0.0),
                    ..Default::default()
                },
            );
        }

        for i in 0..8 {
            let name = format!("mesh{i}");
            if self.surfaces.contains_key(&name) {
                continue;
            }
            let mut spec = Object::new();
            spec.insert("width", Value::Number(256.0));
            spec.insert("height", Value::Number(256.0));
            spec.insert("format", Value::from("rgba32f"));
            spec.insert("usage", surface_usage());
            let positions = format!("global_{name}_positions");
            let normals = format!("global_{name}_normals");
            let uvs = format!("global_{name}_uvs");
            self.backend.create_texture(&positions, &spec)?;
            self.backend.create_texture(&normals, &spec)?;
            self.backend.create_texture(&uvs, &spec)?;
            self.surfaces.insert(
                name,
                Surface {
                    positions: Some(positions),
                    normals: Some(normals),
                    uvs: Some(uvs),
                    width: Some(256.0),
                    height: Some(256.0),
                    ..Default::default()
                },
            );
        }
        Ok(())
    }

    /// `isDynamicDimension(spec)`: only plain numbers are fixed.
    pub fn is_dynamic_dimension(spec: &Value) -> bool {
        !matches!(spec, Value::Number(_))
    }

    fn ensure_simulation_plan(&mut self) -> Result<(), RenderError> {
        if self.simulation.is_some() {
            return Ok(());
        }
        if is_legacy_1x_edition(self.graph.extra.get_or_undefined("shaders").as_str()) {
            self.simulation = Some(SimulationPlan::default());
            return Ok(());
        }

        let passes = self.graph.passes.clone();
        let textures = self.graph.textures.clone().unwrap_or_default();
        let defaults = self.collect_default_uniforms();
        let covers = passes
            .iter()
            .map(|pass| self.viewport_covers_outputs(pass, &textures, &defaults))
            .collect::<Result<Vec<_>, _>>()?;
        let mut covers = covers.into_iter();
        let plan = SimulationPlan::analyze(
            &passes,
            |_| covers.next().unwrap_or(false),
            |id| {
                textures.get(id).is_some_and(|spec| {
                    matches!(spec.get_or_undefined("mipmaps"), Value::Bool(true))
                })
            },
        )
        .map_err(|error| RenderError::Js(format!("Error: {error}")))?;
        self.simulation = Some(plan);
        Ok(())
    }

    fn viewport_covers_outputs(
        &mut self,
        pass: &Object,
        textures: &IndexMap<String, Object>,
        defaults: &Object,
    ) -> Result<bool, RenderError> {
        if pass.get_or_undefined("clear").is_truthy() {
            return Ok(false);
        }
        let Some(viewport) = pass.get_or_undefined("viewport").as_object() else {
            return Ok(false);
        };
        for key in ["x", "y"] {
            let origin = viewport.get_or_undefined(key);
            if !origin.is_nullish() && origin.as_f64() != Some(0.0) {
                return Ok(false);
            }
        }
        let dimension = |long, short| {
            let value = viewport.get_or_undefined(long);
            if value.is_nullish() {
                viewport.get_or_undefined(short)
            } else {
                value
            }
        };
        let width = dimension("width", "w");
        let height = dimension("height", "h");
        if width.is_undefined() || height.is_undefined() {
            return Ok(false);
        }
        let mut scoped = defaults.clone();
        if let Some(uniforms) = pass::uniforms(pass) {
            for (key, value) in uniforms.iter() {
                scoped.insert(key.clone(), value.clone());
            }
        }
        let width = self.resolve_dimension(width, self.width, &scoped, 1.0)?;
        let height = self.resolve_dimension(height, self.height, &scoped, 1.0)?;
        let mut outputs = simulation_plan::outputs(pass).peekable();
        if outputs.peek().is_none() {
            return Ok(false);
        }
        for id in outputs {
            let Some(spec) = id.as_str().and_then(|id| textures.get(id)) else {
                return Ok(false);
            };
            if self.resolve_dimension(spec.get_or_undefined("width"), self.width, defaults, 1.0)?
                != width
                || self.resolve_dimension(
                    spec.get_or_undefined("height"),
                    self.height,
                    defaults,
                    1.0,
                )? != height
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn simulation_texture_ids(&self) -> Vec<String> {
        let mut ids = Vec::new();
        let Some(plan) = &self.simulation else {
            return ids;
        };
        for key in &plan.clear_keys {
            if let Some(name) = key.strip_prefix("global:") {
                if let Some(surface) = self.surfaces.get(name) {
                    ids.extend(surface.read.clone());
                    ids.extend(surface.write.clone());
                }
            } else {
                ids.push(key.clone());
            }
        }
        ids
    }

    fn simulation_texture_records(&self) -> Vec<(String, wgpu::Texture)> {
        self.simulation_texture_ids()
            .into_iter()
            .filter_map(|id| Some((id.clone(), self.backend.textures.get(&id)?.handle.clone())))
            .collect()
    }

    fn reset_clock_if_textures_changed(&mut self, previous: Vec<(String, wgpu::Texture)>) {
        if previous.iter().any(|(id, handle)| {
            self.backend
                .textures
                .get(id)
                .is_none_or(|texture| texture.handle != *handle)
        }) {
            self.simulation_clock.reset();
        }
    }

    /// `recreateTextures(uniforms)`: (re)allocate every graph texture whose resolved
    /// size or format changed.
    pub fn recreate_textures(&mut self, uniforms: &Object) -> Result<(), RenderError> {
        self.ensure_simulation_plan()?;
        let Some(textures) = self.graph.textures.clone() else {
            return Ok(());
        };
        let previous_simulation = self.simulation_texture_records();
        let previous = std::mem::take(&mut self.texture_aliases);
        self.texture_aliases = if self.texture_pooling {
            self.build_texture_pooling_plan()
        } else {
            IndexMap::new()
        };
        self.release_regrouped_textures(&previous);

        for (tex_id, spec) in &textures {
            let is_global = tex_id.starts_with("global");
            if is_global
                && !Self::is_dynamic_dimension(spec.get_or_undefined("width"))
                && !Self::is_dynamic_dimension(spec.get_or_undefined("height"))
            {
                continue;
            }
            let width =
                self.resolve_dimension(spec.get_or_undefined("width"), self.width, uniforms, 1.0)?;
            let height = self.resolve_dimension(
                spec.get_or_undefined("height"),
                self.height,
                uniforms,
                1.0,
            )?;
            if is_global {
                let Some(name) = parse_global_name(&Value::from(tex_id.as_str())) else {
                    continue;
                };
                let Some(surface) = self.surfaces.get(&name).cloned() else {
                    continue;
                };
                let format_value = spec.get_or_undefined("format");
                let expected = if format_value.is_truthy() {
                    format_value.clone()
                } else {
                    Value::from("rgba16f")
                };
                let matches = |id: &Option<String>| {
                    id.as_ref()
                        .and_then(|id| self.backend.textures.get(id))
                        .is_some_and(|t| {
                            t.width == width
                                && t.height == height
                                && strict_equals(&t.format, &expected)
                        })
                };
                if matches(&surface.read) && matches(&surface.write) {
                    continue;
                }
                let surface_spec = Self::surface_spec(
                    width,
                    height,
                    &expected,
                    matches!(spec.get_or_undefined("mipmaps"), Value::Bool(true)),
                    matches!(spec.get_or_undefined("persistent"), Value::Bool(true)),
                );
                let read = surface.read.clone().unwrap_or_else(|| "undefined".into());
                let write = surface.write.clone().unwrap_or_else(|| "undefined".into());
                self.recreate_texture_preserving(&read, &surface_spec)?;
                self.recreate_texture_preserving(&write, &surface_spec)?;
            } else {
                if let Some(storage) = self.texture_aliases.get(tex_id)
                    && storage != tex_id
                {
                    continue;
                }
                let is_3d = spec.get_or_undefined("is3D").is_truthy();
                if let Some(existing) = self.backend.textures.get(tex_id).cloned()
                    && existing.width == width
                    && existing.height == height
                    && strict_equals(&existing.format, spec.get_or_undefined("format"))
                {
                    if !is_3d {
                        continue;
                    }
                    let depth = self.resolve_dimension(
                        spec.get_or_undefined("depth"),
                        width,
                        uniforms,
                        1.0,
                    )?;
                    if existing.depth == Some(depth) {
                        continue;
                    }
                }
                let mut new_spec = spec.clone();
                new_spec.insert("width", Value::Number(width));
                new_spec.insert("height", Value::Number(height));
                if is_3d {
                    let depth = self.resolve_dimension(
                        spec.get_or_undefined("depth"),
                        width,
                        uniforms,
                        1.0,
                    )?;
                    new_spec.insert("depth", Value::Number(depth));
                    self.backend.destroy_texture(tex_id);
                    self.backend.create_texture_3d(tex_id, &new_spec)?;
                } else {
                    self.recreate_texture_preserving(tex_id, &new_spec)?;
                }
            }
        }
        self.apply_texture_aliases();
        self.refresh_mip_targets();
        self.reset_clock_if_textures_changed(previous_simulation);
        Ok(())
    }

    /// `buildTexturePoolingPlan()`: virtual id → storage id for the poolable
    /// members of each physical allocation group.
    pub fn build_texture_pooling_plan(&self) -> IndexMap<String, String> {
        let mut aliases = IndexMap::new();
        let (Some(allocations), Some(textures)) = (&self.graph.allocations, &self.graph.textures)
        else {
            return aliases;
        };
        let mut first_touch_is_write: HashMap<String, bool> = HashMap::new();
        let mut self_sampled: HashSet<String> = HashSet::new();
        let mut partially_written: HashSet<String> = HashSet::new();
        for p in &self.graph.passes {
            let inputs: Vec<String> = pass::inputs(p)
                .map(|i| i.values().map(to_js_string).collect())
                .unwrap_or_default();
            let mut input_set: Vec<String> = Vec::new();
            for id in inputs {
                if !input_set.contains(&id) {
                    input_set.push(id);
                }
            }
            let outputs: Vec<String> = pass::outputs(p)
                .map(|o| o.values().map(to_js_string).collect())
                .unwrap_or_default();
            // Scatter draws and blending keep the destination's previous contents
            // observable, and so does a non-clearing viewport pass.
            let partial = pass::get(p, "drawMode").is_truthy()
                || pass::get(p, "blend").is_truthy()
                || (pass::get(p, "viewport").is_truthy() && !pass::get(p, "clear").is_truthy());
            if partial {
                partially_written.extend(outputs.iter().cloned());
            }
            for id in &outputs {
                first_touch_is_write.entry(id.clone()).or_insert(true);
                if input_set.contains(id) {
                    self_sampled.insert(id.clone());
                }
            }
            for id in &input_set {
                first_touch_is_write.entry(id.clone()).or_insert(false);
            }
        }
        let mut groups: IndexMap<String, Vec<String>> = IndexMap::new();
        for (tex_id, physical) in allocations {
            if !physical.is_truthy() || !textures.contains_key(tex_id) {
                continue;
            }
            if self
                .simulation
                .as_ref()
                .is_some_and(|plan| plan.held_textures.contains(tex_id))
            {
                continue;
            }
            if tex_id.starts_with("global") {
                continue;
            }
            if first_touch_is_write.get(tex_id) == Some(&false) {
                continue;
            }
            if self_sampled.contains(tex_id) || partially_written.contains(tex_id) {
                continue;
            }
            groups
                .entry(to_js_string(physical))
                .or_default()
                .push(tex_id.clone());
        }
        for members in groups.values() {
            if members.len() < 2 {
                continue;
            }
            let specs: Vec<Option<&Object>> = members.iter().map(|id| textures.get(id)).collect();
            if specs.iter().any(|s| match s {
                None => true,
                Some(s) => {
                    matches!(s.get_or_undefined("persistent"), Value::Bool(true))
                        || matches!(s.get_or_undefined("mipmaps"), Value::Bool(true))
                        || matches!(s.get_or_undefined("is3D"), Value::Bool(true))
                }
            }) {
                continue;
            }
            let signature = |s: &Object| {
                Value::Array(vec![
                    s.get_or_undefined("width").clone(),
                    s.get_or_undefined("height").clone(),
                    s.get_or_undefined("format").clone(),
                ])
                .to_json()
            };
            let first = signature(specs[0].unwrap());
            if !specs.iter().all(|s| signature(s.unwrap()) == first) {
                continue;
            }
            let storage = members[0].clone();
            for member in members {
                aliases.insert(member.clone(), storage.clone());
            }
        }
        aliases
    }

    /// `releaseRegroupedTextures(previousAliases, nextAliases)`.
    fn release_regrouped_textures(&mut self, previous: &IndexMap<String, String>) {
        if previous.is_empty() {
            return;
        }
        let mut groups: IndexMap<String, Vec<String>> = IndexMap::new();
        for (member, storage) in previous {
            groups
                .entry(storage.clone())
                .or_default()
                .push(member.clone());
        }
        for (storage, members) in groups {
            let unchanged = members
                .iter()
                .all(|m| self.texture_aliases.get(m) == Some(&storage));
            if unchanged {
                continue;
            }
            for member in members {
                if self.backend.textures.contains_key(&member) {
                    self.backend.destroy_texture(&member);
                }
            }
        }
    }

    /// `applyTextureAliases()`: point each pooled secondary member at its group's
    /// storage record.
    fn apply_texture_aliases(&mut self) {
        let aliases = self.texture_aliases.clone();
        for (member, storage) in aliases {
            if member == storage {
                continue;
            }
            let Some(record) = self.backend.textures.get(&storage).cloned() else {
                continue;
            };
            if let Some(existing) = self.backend.textures.get(&member).cloned()
                && !Rc::ptr_eq(&existing, &record)
            {
                self.backend.destroy_texture(&member);
            }
            self.backend.textures.insert(member, record);
        }
    }

    /// `getResourcePlan()`.
    pub fn get_resource_plan(&self) -> ResourcePlan {
        let allocations = self.graph.allocations.clone().unwrap_or_default();
        let Some(textures) = &self.graph.textures else {
            return ResourcePlan {
                pooling: self.texture_pooling,
                allocations: IndexMap::new(),
                shared_textures: Vec::new(),
                textures: Vec::new(),
            };
        };
        let mut records: Vec<(Rc<crate::backend::TextureRecord>, String, Vec<String>)> = Vec::new();
        for tex_id in textures.keys() {
            if tex_id.starts_with("global") {
                continue;
            }
            let Some(record) = self.backend.textures.get(tex_id) else {
                continue;
            };
            match records.iter_mut().find(|(r, _, _)| Rc::ptr_eq(r, record)) {
                Some((_, _, members)) => members.push(tex_id.clone()),
                None => records.push((record.clone(), tex_id.clone(), vec![tex_id.clone()])),
            }
        }
        let mut out_records = Vec::new();
        let mut shared = Vec::new();
        for (_, id, members) in records {
            let record = self.backend.textures.get(&id);
            out_records.push(ResourceRecord {
                id: id.clone(),
                width: record.map(|r| r.width).unwrap_or(f64::NAN),
                height: record.map(|r| r.height).unwrap_or(f64::NAN),
                format: record.map(|r| r.format.clone()).unwrap_or(Value::Undefined),
                virtual_textures: members.clone(),
            });
            if members.len() > 1 {
                shared.push(members);
            }
        }
        ResourcePlan {
            pooling: self.texture_pooling,
            allocations,
            shared_textures: shared,
            textures: out_records,
        }
    }

    /// `updateParameterTextures(uniforms)`.
    pub fn update_parameter_textures(&mut self, uniforms: &Object) -> Result<(), RenderError> {
        self.recreate_textures(uniforms)?;
        self.refresh_mip_targets();
        Ok(())
    }

    /// `setTileRegion({offset, fullResolution, renderScale})`.
    pub fn set_tile_region(
        &mut self,
        offset: [f64; 2],
        full_resolution: [f64; 2],
        render_scale: Option<f64>,
    ) {
        self.tile_offset = Some(offset);
        self.full_resolution = Some(full_resolution);
        self.render_scale = Some(render_scale.unwrap_or(1.0));
    }

    /// `clearTileRegion()`.
    pub fn clear_tile_region(&mut self) {
        self.tile_offset = None;
        self.full_resolution = None;
        self.render_scale = None;
    }

    /// `renderCubemap({size, outputSurface, time})`: one render per cube face
    /// (+X, -X, +Y, -Y, +Z, -Z) with `cubeBasis` set to the face basis.
    pub fn render_cubemap(
        &mut self,
        size: f64,
        output_surface: &str,
        time: f64,
    ) -> Result<Vec<PixelData>, RenderError> {
        let (prev_w, prev_h) = (self.width, self.height);
        if self.width != size || self.height != size {
            self.resize(size, size)?;
        }
        let result = (|| {
            let mut faces = Vec::with_capacity(6);
            for basis in CUBE_FACE_BASES.iter() {
                self.set_uniform(
                    "cubeBasis",
                    Value::Array(basis.iter().map(|v| Value::Number(*v)).collect()),
                )?;
                self.render(time)?;
                let Some(surface) = self.surfaces.get(output_surface) else {
                    return Err(RenderError::Js(format!(
                        "Error: renderCubemap: output surface \"{output_surface}\" not found — the composition must write its result to it (e.g. .renderCubemapSurface().write({output_surface}))"
                    )));
                };
                let read = surface.read.clone().unwrap_or_default();
                let mut pixels = self.backend.read_pixels(&read)?;
                let stride = pixels.width as usize * 4;
                for row in 0..pixels.height as usize / 2 {
                    let opposite = pixels.height as usize - 1 - row;
                    for x in 0..stride {
                        pixels.data.swap(row * stride + x, opposite * stride + x);
                    }
                }
                faces.push(pixels);
            }
            Ok(faces)
        })();
        if prev_w != size || prev_h != size {
            self.resize(prev_w, prev_h)?;
        }
        result
    }

    /// `setUniform(name, value)`: set a global uniform, propagate it to every pass
    /// that carries it (and its `_node_N`/`_chain_N` variants for unscoped names),
    /// expand palette presets, and resize textures that depend on it.
    pub fn set_uniform(&mut self, name: &str, value: Value) -> Result<(), RenderError> {
        let mut value = value;
        if (name == "stateSize"
            || name.starts_with("stateSize_node_")
            || name.starts_with("stateSize_id_"))
            && let Value::Number(n) = value
        {
            let max_state = if self.backend.capabilities.max_state_size != 0 {
                self.backend.capabilities.max_state_size as f64
            } else {
                2048.0
            };
            if n > max_state {
                value = Value::Number(max_state);
            }
        }
        if Self::is_volume_size_uniform(name)
            && let Value::Number(n) = value
        {
            value = Value::Number(self.clamp_volume_size(n));
        }

        let old_value = self.global_uniforms.get_or_undefined(name).clone();
        self.global_uniforms.insert(name, value.clone());

        // The palette uniform itself is written too, as the UI parameter paths
        // write it: an effect whose `palette` is an ordinary choice
        // (filter/dither) reads only that.
        if name == "palette"
            && let Value::Number(index) = value
            && let Some(expanded) = noisemaker_dsl::palette::expand_palette(index)
                .map_err(|e| RenderError::Js(e.to_string()))?
        {
            for (u_name, u_value) in expanded {
                self.set_uniform(&u_name, u_value)?;
            }
        }

        let is_scoped = JsRegex::new(r"_node_\d+$", "").test(name)
            || JsRegex::new(r"_chain_\d+$", "").test(name)
            || JsRegex::new(r"_id_[^@]+@.+$", "").test(name);
        for p in self.graph.passes.iter_mut() {
            let aliases = match pass::get(p, "uniformAliases") {
                Value::Object(aliases) => Some(aliases.clone()),
                _ => None,
            };
            let Some(uniforms) = pass::uniforms_mut(p) else {
                continue;
            };
            if uniforms.contains_key(name) && !is_automation_value(uniforms.get_or_undefined(name))
            {
                uniforms.insert(name, value.clone());
            }
            // Shader uniforms the pass feeds from this parameter under another
            // name (uniforms: { mixAmt: "mix" }), as the UI parameter paths do.
            if let Some(aliases) = aliases {
                for (shader_name, global_name) in aliases.iter() {
                    if global_name.as_str() != Some(name)
                        || is_automation_value(uniforms.get_or_undefined(shader_name))
                    {
                        continue;
                    }
                    uniforms.insert(shader_name.clone(), value.clone());
                }
            }
            if !is_scoped {
                let node_prefix = format!("{name}_node_");
                let chain_prefix = format!("{name}_chain_");
                let id_prefix = format!("{name}_id_");
                let keys: Vec<String> = uniforms.keys().cloned().collect();
                for key in keys {
                    if (key.starts_with(&node_prefix)
                        || key.starts_with(&chain_prefix)
                        || key.starts_with(&id_prefix))
                        && !is_automation_value(uniforms.get_or_undefined(&key))
                    {
                        uniforms.insert(key.clone(), value.clone());
                        self.global_uniforms.insert(key, value.clone());
                    }
                }
            }
        }

        // An asyncInit effect (the fibers, scratches and strayHair CPU
        // overlays) draws its overlay from its params: re-run it when one of
        // them changes, as the UI parameter paths do through checkAsyncRegen.
        self.regen_async_for_uniform(name);

        if !strict_equals(&old_value, &value)
            && let Some(textures) = &self.graph.textures
        {
            let affects = textures.values().any(|spec| {
                let w = spec.get_or_undefined("width");
                let h = spec.get_or_undefined("height");
                let d = spec.get_or_undefined("depth");
                Self::dimension_references_param(w, name)
                    || Self::dimension_references_param(h, name)
                    || (d.is_truthy() && Self::dimension_references_param(d, name))
                    || Self::dimension_references_scoped_param(w, name)
                    || Self::dimension_references_scoped_param(h, name)
                    || (d.is_truthy() && Self::dimension_references_scoped_param(d, name))
            });
            if affects {
                let mut merged = self.global_uniforms.clone();
                merged.assign(&self.collect_default_uniforms());
                self.update_parameter_textures(&merged)?;
            }
        }
        Ok(())
    }

    /// `broadcastChainScopedParam(sourcePass, uniformName, scopedName)`.
    pub fn broadcast_chain_scoped_param(
        &mut self,
        source: usize,
        uniform_name: &str,
        scoped_name: &str,
    ) {
        let Some(source_uniforms) = pass::uniforms(&self.graph.passes[source]) else {
            return;
        };
        let mut value = source_uniforms.get_or_undefined(uniform_name).clone();
        if uniform_name == "volumeSize"
            && let Value::Number(n) = value
        {
            let clamped = self.clamp_volume_size(n);
            if clamped != n {
                value = Value::Number(clamped);
                let uniforms = pass::uniforms_mut(&mut self.graph.passes[source]).unwrap();
                uniforms.insert(uniform_name, value.clone());
                if uniforms.contains_key(scoped_name) {
                    uniforms.insert(scoped_name, value.clone());
                }
            }
        }
        for (i, other) in self.graph.passes.iter_mut().enumerate() {
            if i == source {
                continue;
            }
            let inherits_size = (uniform_name == "volumeSize"
                && pass::get(other, "inheritsVolumeSize").is_truthy())
                || (uniform_name == "stateSize"
                    && pass::get(other, "inheritsStateSize").is_truthy());
            let Some(uniforms) = pass::uniforms_mut(other) else {
                continue;
            };
            if !uniforms.contains_key(scoped_name) {
                continue;
            }
            uniforms.insert(scoped_name, value.clone());
            if inherits_size && uniforms.contains_key(uniform_name) {
                uniforms.insert(uniform_name, value.clone());
            }
        }
    }

    /// `dimensionReferencesParam(spec, paramName)`.
    pub fn dimension_references_param(spec: &Value, name: &str) -> bool {
        matches!(spec, Value::Object(_) | Value::Array(_))
            && (spec.get("param").as_str() == Some(name)
                || spec.get("screenDivide").as_str() == Some(name))
    }

    /// `dimensionReferencesScopedParam(spec, paramName)`.
    pub fn dimension_references_scoped_param(spec: &Value, name: &str) -> bool {
        if !matches!(spec, Value::Object(_) | Value::Array(_)) {
            return false;
        }
        let reference = match (spec.get("param"), spec.get("screenDivide")) {
            (Value::String(s), _) => s.as_str(),
            (_, Value::String(s)) => s.as_str(),
            _ => return false,
        };
        reference.starts_with(&format!("{name}_node_"))
            || reference.starts_with(&format!("{name}_chain_"))
            || reference.starts_with(&format!("{name}_id_"))
    }

    /// `resolveDimension(spec, screenSize, uniforms)`: numbers, `'screen'`-like
    /// keywords, percentages, `{param, paramDefault, multiply, power, default}`,
    /// `{screenDivide, default}` and `{scale, clamp}`; anything else falls back to
    /// the screen size with an `ERR_DIMENSION_FALLBACK` diagnostic.
    /// `min` is the `options.min` bound of the authority's `resolveDimension`:
    /// `1` for dimensions (width, height, depth) and `0` for viewport origins.
    pub fn resolve_dimension(
        &mut self,
        spec: &Value,
        screen: f64,
        uniforms: &Object,
        min: f64,
    ) -> Result<f64, RenderError> {
        // `const fallback = Number.isFinite(screenSize) ? Math.max(min,
        // Math.floor(screenSize)) : min`: the value every non-numeric form
        // falls back to, already floored and bounded by `min`.
        let fallback = if screen.is_finite() {
            math_max(min, screen.floor())
        } else {
            min
        };
        if let Value::Number(n) = spec {
            return Ok(if n.is_finite() {
                math_max(min, n.floor())
            } else {
                fallback
            });
        }
        if matches!(
            spec.as_str(),
            Some("screen" | "auto" | "input" | "resolution")
        ) {
            return Ok(fallback);
        }
        if let Some(s) = spec.as_str()
            && s.ends_with('%')
        {
            let computed = screen * parse_float(s) / 100.0;
            return Ok(if computed.is_finite() {
                math_max(min, computed.floor())
            } else {
                fallback
            });
        }
        if spec.is_null() {
            return Err(RenderError::type_error(
                "Cannot read properties of null (reading 'param')",
            ));
        }
        if matches!(spec, Value::Object(_) | Value::Array(_)) {
            let param = spec.get("param");
            if !param.is_undefined() {
                let has_transform =
                    !spec.get("power").is_undefined() || !spec.get("multiply").is_undefined();
                let param_default = if spec.get("paramDefault").is_nullish() {
                    Value::Number(64.0)
                } else {
                    spec.get("paramDefault").clone()
                };
                let key = to_js_string(param);
                let looked_up = uniforms.get_or_undefined(&key);
                let value = if looked_up.is_nullish() {
                    param_default.clone()
                } else {
                    looked_up.clone()
                };
                let mut value = value;
                if !spec.get("multiply").is_undefined() {
                    value = Value::Number(to_number(&value) * to_number(spec.get("multiply")));
                }
                if !spec.get("power").is_undefined() {
                    value = Value::Number(js_pow(to_number(&value), to_number(spec.get("power"))));
                }
                if has_transform && looked_up.is_undefined() && !spec.get("default").is_undefined()
                {
                    value = spec.get("default").clone();
                }
                // Func wrappers and other nonnumeric authored values are not
                // evaluated by the runtime. Use the texture spec's existing
                // numeric default so backends never allocate a NaN size.
                if !to_number(&value).is_finite() {
                    if !spec.get("default").is_undefined() {
                        value = spec.get("default").clone();
                    } else {
                        value = param_default.clone();
                        if !spec.get("multiply").is_undefined() {
                            value =
                                Value::Number(to_number(&value) * to_number(spec.get("multiply")));
                        }
                        if !spec.get("power").is_undefined() {
                            value = Value::Number(js_pow(
                                to_number(&value),
                                to_number(spec.get("power")),
                            ));
                        }
                    }
                }
                let resolved = to_number(&value);
                return Ok(if resolved.is_finite() {
                    math_max(min, resolved.floor())
                } else {
                    fallback
                });
            }
            let screen_divide = spec.get("screenDivide");
            if !screen_divide.is_undefined() {
                let looked_up = uniforms.get_or_undefined(&to_js_string(screen_divide));
                let mut divisor = if !looked_up.is_nullish() {
                    looked_up.clone()
                } else if !spec.get("default").is_nullish() {
                    spec.get("default").clone()
                } else {
                    Value::Number(1.0)
                };
                if !to_number(&divisor).is_finite() {
                    divisor = if spec.get("default").is_nullish() {
                        Value::Number(1.0)
                    } else {
                        spec.get("default").clone()
                    };
                }
                let resolved = math_round(screen / to_number(&divisor));
                return Ok(if resolved.is_finite() {
                    math_max(min, resolved)
                } else {
                    fallback
                });
            }
            let scale = spec.get("scale");
            if !scale.is_undefined() {
                let mut computed = (screen * to_number(scale)).floor();
                let clamp = spec.get("clamp");
                if clamp.is_truthy() {
                    if !clamp.get("min").is_undefined() {
                        computed = math_max(to_number(clamp.get("min")), computed);
                    }
                    if !clamp.get("max").is_undefined() {
                        computed = math_min(to_number(clamp.get("max")), computed);
                    }
                }
                return Ok(if computed.is_finite() {
                    math_max(min, computed.floor())
                } else {
                    fallback
                });
            }
        }
        if !spec.is_nullish() {
            let key = if matches!(spec, Value::Object(_) | Value::Array(_)) {
                spec.to_json().unwrap_or_else(|| "[unserializable]".into())
            } else {
                to_js_string(spec)
            };
            if self.warned_dimension_fallbacks.insert(key.clone()) {
                let mut record = Object::new();
                record.insert("code", Value::from(codes::DIMENSION_FALLBACK));
                record.insert("backend", Value::from(self.backend.get_name()));
                record.insert("stage", Value::from("dimension"));
                record.insert("spec", Value::from(key));
                record.insert("fallback", Value::from("screen"));
                self.diagnostics.add(Value::Object(record));
            }
        }
        // Unknown forms keep the historical screen-size fallback, floored and
        // bounded by `min` like every other fallback in the authority.
        Ok(fallback)
    }

    /// `syncTime(time)`.
    pub fn sync_time(&mut self, time: f64) {
        self.set_time_reference(time);
        self.simulation_clock.seek(time);
    }

    fn set_time_reference(&mut self, time: f64) {
        self.last_time = time;
        self.has_time_reference = true;
    }

    /// Tell the simulation whether the host is playing or paused.
    pub fn set_loop_running(&mut self, running: bool) {
        self.loop_running = running;
        self.simulation_clock.clear_edit();
    }

    /// Let a paused simulation reflect an edited parameter on its next render.
    pub fn mark_edit(&mut self) {
        self.simulation_clock.mark_edit();
    }

    pub(crate) fn has_simulation(&mut self) -> Result<bool, RenderError> {
        self.ensure_simulation_plan()?;
        Ok(self
            .simulation
            .as_ref()
            .is_some_and(|plan| !plan.step_passes.is_empty()))
    }

    /// `render(time)`: execute one frame at normalized time `time`.
    pub fn render(&mut self, time: f64) -> Result<(), RenderError> {
        if self.is_compiling {
            return Ok(());
        }
        self.run_due_async_regens()?;
        self.poll_async_effects()?;
        if self.has_simulation()? {
            let plan = self.simulation.take().expect("simulation plan checked");
            let result = self.render_simulation(time, &plan);
            self.simulation = Some(plan);
            return result;
        }
        let mut delta = if self.has_time_reference {
            time - self.last_time
        } else {
            0.0
        };
        if delta < 0.0 {
            delta += 1.0;
        }
        self.set_time_reference(time);
        self.update_global_uniforms(time, delta);
        self.invoke_update_hooks(time, delta);
        self.prepare_frame_bindings();

        self.backend.begin_frame();
        let context = AutomationContext::now();
        let mut pass_count = 0usize;
        for i in 0..self.graph.passes.len() {
            if let Err(e) = self.render_pass(i, time, context, &mut pass_count, None) {
                self.backend.abandon_frame();
                return Err(e);
            }
        }

        self.finish_render();
        self.swap_buffers();
        self.last_pass_count = pass_count;
        self.frame_index += 1.0;
        Ok(())
    }

    fn prepare_frame_bindings(&mut self) {
        self.frame_read_textures.clear();
        self.frame_write_textures.clear();
        for (name, surface) in &self.surfaces {
            self.frame_read_textures
                .insert(name.clone(), surface.read.clone());
            self.frame_write_textures
                .insert(name.clone(), surface.write.clone());
        }
    }

    fn render_simulation(&mut self, time: f64, plan: &SimulationPlan) -> Result<(), RenderError> {
        let advance = self.simulation_clock.advance(time, !self.loop_running);
        self.set_time_reference(time);
        self.update_global_uniforms(time, advance.delta_time);
        self.invoke_update_hooks(time, advance.delta_time);
        self.prepare_frame_bindings();

        if advance.start {
            self.step_surface_start.clear();
            self.draw_surface_start.clear();
        }
        let previous_draw = std::mem::take(&mut self.draw_surface_start);
        self.draw_surface_start = self.swap_phase_surfaces(&plan.draw_surfaces, previous_draw);

        self.backend.begin_frame();
        let context = AutomationContext::now();
        let mut pass_count = 0usize;
        let mut written = HashSet::new();
        let step_size = self.simulation_clock.step_size();
        let first_step = self.simulation_clock.steps_since_start() - advance.steps.len() as u64;
        let result = (|| {
            for (offset, step) in advance.steps.into_iter().enumerate() {
                let previous_step = std::mem::take(&mut self.step_surface_start);
                self.step_surface_start =
                    self.swap_phase_surfaces(&plan.step_surfaces, previous_step);
                let step_time = self.simulation_clock.step_time(step);
                self.set_frame_time(step_time, step_size, first_step as f64 + offset as f64);
                for &pass in &plan.step_passes {
                    self.render_pass(
                        pass,
                        step_time,
                        context,
                        &mut pass_count,
                        Some(&mut written),
                    )?;
                }
            }

            self.set_frame_time(time, advance.delta_time, self.frame_index);
            for pass in 0..self.graph.passes.len() {
                if plan.step_passes.binary_search(&pass).is_err() {
                    self.render_pass(pass, time, context, &mut pass_count, Some(&mut written))?;
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            // The reference submits steps already recorded and leaves the surfaces unpublished.
            self.backend.end_frame();
            return Err(error);
        }

        self.finish_render();
        for (name, surface) in self.surfaces.iter_mut() {
            surface.current_frame = Some(self.frame_index);
            if written.contains(name)
                && let Some(Some(read)) = self.frame_read_textures.get(name)
                && let Some(Some(write)) = self.frame_write_textures.get(name)
            {
                surface.read = Some(read.clone());
                surface.write = Some(write.clone());
            }
        }
        self.last_pass_count = pass_count;
        self.frame_index += 1.0;
        Ok(())
    }

    fn set_frame_time(&mut self, time: f64, delta: f64, frame: f64) {
        self.global_uniforms.insert("time", Value::Number(time));
        self.global_uniforms
            .insert("deltaTime", Value::Number(delta));
        self.global_uniforms.insert("frame", Value::Number(frame));
    }

    fn swap_phase_surfaces(
        &mut self,
        names: &HashSet<String>,
        mut previous: HashMap<String, (String, String)>,
    ) -> HashMap<String, (String, String)> {
        previous.retain(|name, _| names.contains(name));
        for name in names {
            let persistent = self
                .graph
                .textures
                .as_ref()
                .and_then(|textures| textures.get(&format!("global_{name}")))
                .is_some_and(|spec| {
                    matches!(spec.get_or_undefined("persistent"), Value::Bool(true))
                });
            if is_state_surface(name) || self.feedback_surfaces.contains(name) || persistent {
                previous.remove(name);
                continue;
            }
            let (Some(Some(read)), Some(Some(write))) = (
                self.frame_read_textures.get_mut(name),
                self.frame_write_textures.get_mut(name),
            ) else {
                previous.remove(name);
                continue;
            };
            if let Some((prior_read, prior_write)) = previous.get(name)
                && ((read == prior_read && write == prior_write)
                    || (read == prior_write && write == prior_read))
            {
                *read = prior_write.clone();
                *write = prior_read.clone();
            }
            previous.insert(name.clone(), (read.clone(), write.clone()));
        }
        previous
    }

    fn finish_render(&mut self) {
        if !self.mip_targets.is_empty() {
            let targets = self.mip_targets.clone();
            self.backend.generate_mipmaps(&targets);
        }
        self.backend.end_frame();

        if let Some(name) = self.graph.render_surface_name().map(str::to_owned)
            && let Some(surface) = self.surfaces.get(&name)
        {
            let present = match self.frame_read_textures.get(&name) {
                Some(Some(id)) => Some(id.clone()),
                _ => surface.read.clone(),
            };
            if let Some(present) = present {
                let timestamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                self.sink_manager
                    .submit(&mut self.backend, &present, timestamp);
                self.last_presented = Some(present);
            }
        }
    }

    /// One iteration of `render()`'s pass loop.
    fn render_pass(
        &mut self,
        index: usize,
        time: f64,
        context: AutomationContext,
        pass_count: &mut usize,
        written_surfaces: Option<&mut HashSet<String>>,
    ) -> Result<(), RenderError> {
        let has_viewport = !pass::get(&self.graph.passes[index], "viewport").is_undefined();
        if has_viewport {
            self.resolve_pass_viewport(index, false)?;
        }
        let uses_proxy = self.resolve_pass_uniforms(index, time, context)?;
        if has_viewport && uses_proxy {
            self.resolve_pass_viewport(index, true)?;
        } else if has_viewport {
            self.resolve_pass_viewport(index, false)?;
        }
        let mut current: Object = if uses_proxy {
            self.oscillator_pass_proxy.clone()
        } else {
            self.graph.passes[index].clone()
        };
        if self.has_runtime_uniforms && !current.get_or_undefined("effectKey").is_undefined() {
            let key = to_js_string(current.get_or_undefined("effectKey"));
            if let Some(runtime) = self.runtime_uniforms.get(&key) {
                current = Self::with_runtime_uniforms(&current, runtime);
            }
        }
        if !is_legacy_1x_edition(self.graph.extra.get_or_undefined("shaders").as_str()) {
            crate::view_uniforms::convert_rotation(&mut current);
        }
        if self.should_skip_pass(&current) {
            return Ok(());
        }
        let repeat = self.resolve_repeat_count(&current);
        let mut iter = 0.0;
        while iter < repeat {
            let state = self.get_frame_state();
            self.backend.execute_pass(&current, &state)?;
            *pass_count += 1;
            self.update_frame_surface_bindings(&current, &state);
            if self.pass_probe.is_some() {
                self.take_probe_snapshots(&current, *pass_count - 1);
            }
            if repeat > 1.0 {
                self.adopt_iteration_bindings(&current);
            }
            iter += 1.0;
        }
        if iter > 0.0
            && let Some(written) = written_surfaces
        {
            written.extend(simulation_plan::outputs(&current).filter_map(parse_global_name));
        }
        Ok(())
    }

    /// `updateGlobalUniforms(time, deltaTime)`.
    pub fn update_global_uniforms(&mut self, time: f64, delta: f64) {
        let aspect = self.width / self.height;
        let g = &mut self.global_uniforms;
        g.insert("time", Value::Number(time));
        g.insert("deltaTime", Value::Number(delta));
        g.insert("frame", Value::Number(self.frame_index));
        let pair = |a: f64, b: f64| Value::Array(vec![Value::Number(a), Value::Number(b)]);
        let set_pair = |g: &mut Object, key: &str, a: f64, b: f64| {
            let existing = g.get_or_undefined(key);
            if !existing.is_truthy() {
                g.insert(key, pair(a, b));
            } else if let Some(Value::Array(items)) = g.get_mut(key) {
                if items.is_empty() {
                    items.push(Value::Number(a));
                } else {
                    items[0] = Value::Number(a);
                }
                if items.len() < 2 {
                    items.push(Value::Number(b));
                } else {
                    items[1] = Value::Number(b);
                }
            }
        };
        set_pair(g, "resolution", self.width, self.height);
        if !g.get_or_undefined("tileOffset").is_truthy() {
            g.insert("tileOffset", pair(0.0, 0.0));
        }
        if !g.get_or_undefined("fullResolution").is_truthy() {
            g.insert("fullResolution", pair(self.width, self.height));
        }
        let (tx, ty) = self.tile_offset.map(|t| (t[0], t[1])).unwrap_or((0.0, 0.0));
        set_pair(g, "tileOffset", tx, ty);
        if let Some(full) = self.full_resolution {
            set_pair(g, "fullResolution", full[0], full[1]);
            let full_aspect = full[0] / full[1];
            g.insert("aspect", Value::Number(full_aspect));
            g.insert("aspectRatio", Value::Number(full_aspect));
            // Correctly-rounded reciprocal of the aspect, used by rotate2D's
            // final rescale so neither backend evaluates an in-shader
            // division there (Dawn lowers divisions to approximate
            // reciprocal multiplies; ANGLE divides correctly).
            g.insert("aspectInv", Value::Number(1.0 / full_aspect));
            // Correctly-rounded per-component reciprocals. Both shader mains
            // multiply by this instead of dividing: Dawn's relaxed math lowers
            // a vec2 division to an approximate reciprocal multiply while
            // ANGLE divides correctly, and the 1-2 ulp uv difference flips
            // sampler taps. A multiply of identical values is deterministic.
            g.insert("invFullResolution", pair(1.0 / full[0], 1.0 / full[1]));
        } else {
            set_pair(g, "fullResolution", self.width, self.height);
            g.insert("aspect", Value::Number(aspect));
            g.insert("aspectRatio", Value::Number(aspect));
            g.insert("aspectInv", Value::Number(1.0 / aspect));
            g.insert(
                "invFullResolution",
                pair(1.0 / self.width, 1.0 / self.height),
            );
        }
        let scale = match self.render_scale {
            Some(s) if s != 0.0 && !s.is_nan() => s,
            _ => 1.0,
        };
        g.insert("renderScale", Value::Number(scale));

        let camera = self.graph.extra.get_or_undefined("camera");
        if camera.get("source").as_str() == Some("default")
            && !is_legacy_1x_edition(self.graph.extra.get_or_undefined("shaders").as_str())
        {
            crate::view_uniforms::write_default_view(
                g,
                camera.get("fields"),
                [self.width, self.height],
                self.tile_offset.zip(self.full_resolution),
            );
        }

        // Typed arrays (Float32Array) are objects, not arrays, to the packers.
        let typed_array = |data: &[f32]| {
            Value::Object(
                data.iter()
                    .enumerate()
                    .map(|(i, v)| (i.to_string(), Value::Number(*v as f64)))
                    .collect(),
            )
        };
        // External input: the audio state's waveform and spectrum, and the MIDI
        // state's note grid (refreshed and uploaded) and clock count.
        let midi = self.external_state.midi.clone();
        let audio = self.external_state.audio.clone();
        let mut midi_state = midi.as_ref().map(|m| m.borrow_mut());
        let audio_state = audio.as_ref().map(|a| a.borrow());
        let upload = self.input_globals.update(
            midi_state.as_deref_mut(),
            audio_state.as_deref(),
            self.needs_midi_note_grid,
        );
        if audio_state.is_some() {
            if let Some(waveform) = &self.input_globals.audio_waveform {
                g.insert("audioWaveform", typed_array(waveform));
            }
            if let Some(spectrum) = &self.input_globals.audio_spectrum {
                g.insert("audioSpectrum", typed_array(spectrum));
            }
        }
        match upload {
            NoteGridUpload::State(grid) => {
                self.backend.upload_data_texture(
                    "midiNoteGrid",
                    grid,
                    MIDI_NOTE_GRID_WIDTH,
                    MIDI_NOTE_GRID_HEIGHT,
                );
                self.global_uniforms.insert(
                    "midiClockCount",
                    Value::Number(self.input_globals.midi_clock_count),
                );
            }
            NoteGridUpload::Empty => self.backend.upload_data_texture(
                "midiNoteGrid",
                &EMPTY_NOTE_GRID,
                MIDI_NOTE_GRID_WIDTH,
                MIDI_NOTE_GRID_HEIGHT,
            ),
            NoteGridUpload::None => {}
        }
        // `g.midiClockCount = g.midiClockCount || 0`
        let clock = self.global_uniforms.get_or_undefined("midiClockCount");
        let clock = if clock.is_truthy() {
            clock.clone()
        } else {
            Value::Number(0.0)
        };
        self.global_uniforms.insert("midiClockCount", clock);
    }

    /// `resolvePassUniforms(pass, time)`: evaluate automated uniforms; when any
    /// is automated, the reused proxy (with a fixed subset of the pass's fields
    /// and the resolved uniforms) stands in for the pass. Returns whether the
    /// proxy is used.
    fn resolve_pass_uniforms(
        &mut self,
        index: usize,
        time: f64,
        context: AutomationContext,
    ) -> Result<bool, RenderError> {
        let original = &self.graph.passes[index];
        let Some(uniforms) = pass::uniforms(original) else {
            return Ok(false);
        };
        if !pass::get(original, "uniforms").is_truthy() {
            return Ok(false);
        }
        // Clear (to undefined, keeping the keys) and refill.
        for value in self.resolved_uniforms.values_mut() {
            *value = Value::Undefined;
        }
        let specs = pass::get(original, "uniformSpecs");
        let legacy_edition =
            is_legacy_1x_edition(self.graph.extra.get_or_undefined("shaders").as_str());
        let mut has_oscillators = false;
        for (name, value) in uniforms.iter() {
            let spec = specs.get(name);
            let sizes_texture = pass::get(original, "scopedParams").get(name).is_truthy()
                || (name == "stateSize" && pass::get(original, "inheritsStateSize").is_truthy())
                || (name == "volumeSize" && pass::get(original, "inheritsVolumeSize").is_truthy());
            let resolved =
                if !sizes_texture && is_runtime_integer_function(value, spec, legacy_edition) {
                    resolve_integer_function(value, spec, &self.global_uniforms).map(Some)
                } else {
                    resolve_uniform_value_for_edition(
                        value,
                        time,
                        spec,
                        &self.external_state,
                        context,
                        legacy_edition,
                    )
                };
            match resolved.map_err(RenderError::Dsl)? {
                Some(resolved) => {
                    self.resolved_uniforms.insert(name.clone(), resolved);
                    has_oscillators = true;
                }
                None => {
                    self.resolved_uniforms.insert(name.clone(), value.clone());
                    // `resolved !== value` is true for NaN.
                    if matches!(value, Value::Number(n) if n.is_nan()) {
                        has_oscillators = true;
                    }
                }
            }
        }
        if !has_oscillators {
            return Ok(false);
        }
        let proxy = &mut self.oscillator_pass_proxy;
        for key in [
            "id",
            "program",
            "inputs",
            "outputs",
            "clear",
            "blend",
            "drawMode",
            "count",
            "repeat",
            "conditions",
            "viewport",
            "viewportResolved",
            "drawBuffers",
            "storageTextures",
            "samplerTypes",
            "entryPoint",
        ] {
            proxy.insert(key, original.get_or_undefined(key).clone());
        }
        let proxy_uniforms = match proxy.get_or_undefined("uniforms") {
            Value::Object(o) => o.clone(),
            _ => Object::new(),
        };
        proxy.insert(
            "uniforms",
            Value::Object(std::mem::take(&mut self.resolved_uniforms)),
        );
        self.resolved_uniforms = proxy_uniforms;
        Ok(true)
    }

    /// `shouldSkipPass(pass)`: `skipIf` (any match skips) and `runIf` (any
    /// mismatch skips) conditions on pass or global uniforms.
    pub fn should_skip_pass(&self, p: &Object) -> bool {
        let conditions = pass::get(p, "conditions");
        if !conditions.is_truthy() {
            return false;
        }
        let uniforms = pass::get(p, "uniforms");
        let lookup = |name: &Value| -> Value {
            let key = to_js_string(name);
            let v = uniforms.get(&key);
            if v.is_nullish() {
                self.global_uniforms.get_or_undefined(&key).clone()
            } else {
                v.clone()
            }
        };
        if let Some(skip_if) = conditions.get("skipIf").as_array()
            && conditions.get("skipIf").is_truthy()
        {
            for condition in skip_if {
                if strict_equals(&lookup(condition.get("uniform")), condition.get("equals")) {
                    return true;
                }
            }
        }
        if let Some(run_if) = conditions.get("runIf").as_array()
            && conditions.get("runIf").is_truthy()
        {
            for condition in run_if {
                if !strict_equals(&lookup(condition.get("uniform")), condition.get("equals")) {
                    return true;
                }
            }
        }
        false
    }

    /// `resolveRepeatCount(pass)` (NaN yields zero iterations, as the reference's
    /// `iter < NaN` loop does).
    pub fn resolve_repeat_count(&self, p: &Object) -> f64 {
        let repeat = pass::get(p, "repeat");
        if !repeat.is_truthy() {
            return 1.0;
        }
        if let Value::Number(n) = repeat {
            return math_max(1.0, n.floor());
        }
        if let Value::String(name) = repeat {
            let global = self.global_uniforms.get_or_undefined(name);
            let value = if global.is_nullish() {
                pass::get(p, "uniforms").get(name).clone()
            } else {
                global.clone()
            };
            if let Value::Number(n) = value {
                return math_max(1.0, n.floor());
            }
        }
        1.0
    }

    /// `resolvePassViewport(pass, cacheHolder)`: resolve an authored viewport spec
    /// to `{x, y, w, h}` on `viewportResolved` (of the original pass, and of the
    /// proxy when `on_proxy`).
    fn resolve_pass_viewport(&mut self, index: usize, on_proxy: bool) -> Result<(), RenderError> {
        let spec = pass::get(&self.graph.passes[index], "viewport").clone();
        if !matches!(spec, Value::Object(_) | Value::Array(_)) {
            return Ok(());
        }
        let mut cache = self.viewport_cache.remove(&index).unwrap_or_default();
        let result = (|| {
            if cache.spec_source.as_ref() != Some(&spec) {
                cache.spec_source = Some(spec.clone());
                let numeric = ["x", "y", "w", "h"]
                    .iter()
                    .all(|k| matches!(spec.get(k), Value::Number(_)));
                if numeric {
                    cache.numeric = true;
                    cache.resolved_is_spec = true;
                    self.graph.passes[index].insert("viewportResolved", spec.clone());
                    if on_proxy {
                        self.oscillator_pass_proxy
                            .insert("viewportResolved", spec.clone());
                    }
                    return Ok(());
                }
                cache.numeric = false;
                // The pass changed from a numeric box to a dimension
                // expression, so the old pass-through `viewportResolved` (the
                // numeric spec) must be recomputed instead of returned.
                cache.resolved_is_spec = false;
            }
            if cache.resolved_is_spec {
                if on_proxy {
                    self.oscillator_pass_proxy
                        .insert("viewportResolved", spec.clone());
                }
                return Ok(());
            }
            let uniforms = if on_proxy {
                pass::uniforms(&self.oscillator_pass_proxy)
                    .cloned()
                    .unwrap_or_default()
            } else {
                pass::uniforms(&self.graph.passes[index])
                    .cloned()
                    .unwrap_or_default()
            };
            let or_zero = |v: &Value| {
                if v.is_nullish() {
                    Value::Number(0.0)
                } else {
                    v.clone()
                }
            };
            // The authority resolves origins with `{ min: 0 }`, so an omitted or
            // `0` origin addresses the first row and column.
            let x = self.resolve_dimension(&or_zero(spec.get("x")), self.width, &uniforms, 0.0)?;
            let y = self.resolve_dimension(&or_zero(spec.get("y")), self.height, &uniforms, 0.0)?;
            let width_spec = if spec.get("w").is_nullish() {
                spec.get("width")
            } else {
                spec.get("w")
            };
            let height_spec = if spec.get("h").is_nullish() {
                spec.get("height")
            } else {
                spec.get("h")
            };
            let w = if width_spec.is_undefined() {
                self.width
            } else {
                self.resolve_dimension(width_spec, self.width, &uniforms, 1.0)?
            };
            let h = if height_spec.is_undefined() {
                self.height
            } else {
                self.resolve_dimension(height_spec, self.height, &uniforms, 1.0)?
            };
            let mut box_ = Object::new();
            box_.insert("x", Value::Number(x));
            box_.insert("y", Value::Number(y));
            box_.insert("w", Value::Number(w));
            box_.insert("h", Value::Number(h));
            self.graph.passes[index].insert("viewportResolved", Value::Object(box_.clone()));
            if on_proxy {
                self.oscillator_pass_proxy
                    .insert("viewportResolved", Value::Object(box_));
            }
            Ok(())
        })();
        self.viewport_cache.insert(index, cache);
        result
    }

    /// `pass.outputs || pass.storageTextures`: WebGL2's compute fallback uses
    /// storage textures only when the pass has no explicit outputs.
    fn outputs_or_storage_textures(p: &Object) -> Option<Object> {
        match pass::get(p, "outputs").as_object() {
            Some(outputs) => Some(outputs.clone()),
            None => pass::get(p, "storageTextures").as_object().cloned(),
        }
    }

    /// `adoptIterationBindings(pass)`: mirror a repeated pass's frame-local
    /// ping-pong bindings into the cross-frame surface records.
    fn adopt_iteration_bindings(&mut self, p: &Object) {
        let Some(outputs) = Self::outputs_or_storage_textures(p) else {
            return;
        };
        for output in outputs.values() {
            if output.as_str().is_none() {
                continue;
            }
            let Some(name) = parse_global_name(output) else {
                continue;
            };
            let Some(surface) = self.surfaces.get_mut(&name) else {
                continue;
            };
            if let Some(read) = self.frame_read_textures.get(&name)
                && read.is_some()
            {
                surface.read = read.clone();
            }
            if let Some(write) = self.frame_write_textures.get(&name)
                && write.is_some()
            {
                surface.write = write.clone();
            }
        }
    }

    /// `swapBuffers()`: state surfaces, graph feedback surfaces and surfaces
    /// explicitly marked persistent keep the frame's final bindings; display
    /// surfaces swap.
    fn swap_buffers(&mut self) {
        let frame = self.frame_index;
        let feedback_surfaces = self.feedback_surfaces.clone();
        for (name, surface) in self.surfaces.iter_mut() {
            surface.current_frame = Some(frame);
            let persistent = self
                .graph
                .textures
                .as_ref()
                .and_then(|textures| textures.get(&format!("global_{name}")))
                .is_some_and(|spec| {
                    matches!(spec.get_or_undefined("persistent"), Value::Bool(true))
                });
            if is_state_surface(name) || feedback_surfaces.contains(name) || persistent {
                let final_read = self.frame_read_textures.get(name).cloned().flatten();
                let final_write = self.frame_write_textures.get(name).cloned().flatten();
                if let (Some(r), Some(w)) = (final_read, final_write)
                    && !r.is_empty()
                    && !w.is_empty()
                {
                    surface.read = Some(r);
                    surface.write = Some(w);
                }
            } else {
                std::mem::swap(&mut surface.read, &mut surface.write);
            }
        }
    }

    /// `getFrameState()`.
    pub fn get_frame_state(&self) -> FrameState {
        let mut state = FrameState {
            frame_index: self.frame_index,
            time: self.last_time,
            global_uniforms: self.global_uniforms.clone(),
            render_surface: self.graph.render_surface.clone(),
            screen_width: self.width,
            screen_height: self.height,
            ..Default::default()
        };
        for (name, surface) in &self.surfaces {
            let read = match self.frame_read_textures.get(name) {
                Some(Some(id)) => Some(id.clone()),
                _ => surface.read.clone(),
            };
            if let Some(read) = read
                && let Some(tex) = self.backend.textures.get(&read)
            {
                state.surfaces.insert(name.clone(), tex.clone());
            }
            let write = match self.frame_write_textures.get(name) {
                Some(Some(id)) => Some(id.clone()),
                _ => surface.write.clone(),
            };
            state.write_surfaces.insert(
                name.clone(),
                write.map(Value::from).unwrap_or(Value::Undefined),
            );
        }
        state
    }

    /// `getOutput(surfaceName)`: the read texture record of a surface (default: the
    /// render surface).
    pub fn get_output(
        &self,
        surface_name: Option<&str>,
    ) -> Option<Rc<crate::backend::TextureRecord>> {
        let name = surface_name
            .map(str::to_owned)
            .or_else(|| self.graph.render_surface_name().map(str::to_owned))?;
        let surface = self.surfaces.get(&name)?;
        self.backend.textures.get(surface.read.as_ref()?).cloned()
    }

    /// `clearSurface(surfaceName)`: clear both halves of a surface.
    pub fn clear_surface(&mut self, surface_name: &str) {
        let Some(surface) = self.surfaces.get(surface_name).cloned() else {
            return;
        };
        if let Some(read) = &surface.read {
            self.backend.clear_texture(read);
        }
        if let Some(write) = &surface.write {
            self.backend.clear_texture(write);
        }
    }

    /// `updateFrameSurfaceBindings(pass, state)`: after a pass writes a global
    /// surface, later passes read the fresh texture and write the other one.
    fn update_frame_surface_bindings(&mut self, p: &Object, state: &FrameState) {
        let Some(outputs) = Self::outputs_or_storage_textures(p) else {
            return;
        };
        for output in outputs.values() {
            if output.as_str().is_none() {
                continue;
            }
            let Some(name) = parse_global_name(output) else {
                continue;
            };
            let Some(write_id) = state.write_surface(&name) else {
                continue;
            };
            let current_read = self.frame_read_textures.get(&name).cloned().flatten();
            self.frame_read_textures
                .insert(name.clone(), Some(write_id));
            if let Some(read) = current_read
                && !read.is_empty()
            {
                self.frame_write_textures.insert(name, Some(read));
            }
        }
    }

    /// `preflight(capabilities)`.
    pub fn preflight(&self, capabilities: Option<&Capabilities>) -> PreflightReport {
        let caps = capabilities
            .cloned()
            .unwrap_or_else(|| self.get_capabilities());
        let mut shaders: IndexMap<String, Value> = IndexMap::new();
        for p in &self.graph.passes {
            if !pass::get(p, "program").is_truthy() {
                continue;
            }
            if let Some(spec) = self.resolve_program_spec(p) {
                shaders.insert(pass::program(p), spec.clone());
            }
        }
        preflight_effect(
            &self.graph.passes,
            self.graph.textures.as_ref(),
            &caps,
            if shaders.is_empty() {
                None
            } else {
                Some(&shaders)
            },
        )
    }

    /// `dispose()`: run `onDestroy` hooks, cancel async work, close sinks and
    /// release every backend resource.
    pub fn dispose(&mut self) -> Result<(), RenderError> {
        if self.disposed {
            return Ok(());
        }
        self.disposed = true;
        let mut first_error: Option<RenderError> = None;
        for lifecycle in self.lifecycle_effects.values() {
            if !lifecycle.borrow().has_on_destroy() {
                continue;
            }
            if let Err(e) = lifecycle.borrow_mut().on_destroy() {
                first_error.get_or_insert(RenderError::Js(e));
            }
        }
        self.lifecycle_effects.clear();
        for run in self.async_renders.values() {
            run.cancel();
        }
        self.async_renders.clear();
        self.async_debounce.clear();
        if let Err(e) = self.sink_manager.close() {
            first_error.get_or_insert(RenderError::Js(e));
        }
        let ids: Vec<String> = self.backend.textures.keys().cloned().collect();
        for id in ids {
            self.backend.destroy_texture(&id);
        }
        self.backend.destroy(true);
        self.surfaces.clear();
        self.graph = Graph::default();
        self.frame_read_textures.clear();
        self.frame_write_textures.clear();
        self.global_uniforms = Object::new();
        match first_error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}
