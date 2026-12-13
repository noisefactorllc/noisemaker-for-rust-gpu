//! The pipeline's external input state and its automation evaluation.
//!
//! `osc(...)`, `midi(...)` and `audio(...)` reach pass uniforms as
//! configuration objects. The reference pipeline (`runtime/pipeline.js`)
//! evaluates them every frame with `evaluateAutomation` against
//! `externalState = { midi: MidiState | null, audio: AudioState | null }`;
//! `updateGlobalUniforms` copies the audio waveform and spectrum into the
//! global uniforms and uploads the MIDI note grid.
//!
//! Both halves are [`noisemaker_input`]'s exact ports (`evaluateAutomation`
//! with V8's `Math.sin`/`Math.cos`, [`MidiState`], [`AudioState`],
//! [`noisemaker_input::InputGlobals`]); this module only adapts the
//! pipeline's [`Value`] uniforms to the evaluator's [`JsValue`] descriptors
//! and holds the states the host shares with the pipeline.

use std::cell::RefCell;
use std::rc::Rc;

use noisemaker_dsl::discrete_int::coerce_evaluated_discrete_int;
use noisemaker_dsl::js::number_to_string;
use noisemaker_dsl::validator::func_syntax::evaluate_numeric_expression;
use noisemaker_dsl::{Object, Value, error::JsError};
use noisemaker_host::js as browser_math;
use noisemaker_input::automation as eval;
pub use noisemaker_input::automation::{AudioInputRequirements, AudioRequirement};
pub use noisemaker_input::{AudioState, AutomationContext, JsValue, MidiState};

/// A MIDI state shared between the host (which feeds it messages) and the
/// pipeline (which reads it every frame), as the reference shares one
/// `MidiState` object between `MidiInputManager` and the renderer.
pub type SharedMidiState = Rc<RefCell<MidiState>>;

/// An audio state shared between the host and the pipeline.
pub type SharedAudioState = Rc<RefCell<AudioState>>;

/// `pipeline.externalState`: the MIDI and audio states, either of which may be
/// absent (`null`).
#[derive(Clone, Default)]
pub struct ExternalState {
    /// `externalState.midi`.
    pub midi: Option<SharedMidiState>,
    /// `externalState.audio`.
    pub audio: Option<SharedAudioState>,
}

impl std::fmt::Debug for ExternalState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalState")
            .field("midi", &self.midi.is_some())
            .field("audio", &self.audio.is_some())
            .finish()
    }
}

/// A pipeline value as the evaluator's JavaScript value. Objects keep their
/// enumerable members in order (automation descriptors carry no
/// non-enumerable members); every converted object is a distinct identity,
/// as the descriptors of a graph are a tree.
pub fn to_js_value(value: &Value) -> JsValue {
    match value {
        Value::Undefined => JsValue::Undefined,
        Value::Null => JsValue::Null,
        Value::Bool(b) => JsValue::Bool(*b),
        Value::Number(n) => JsValue::Number(*n),
        Value::String(s) => JsValue::string(s),
        Value::Array(items) => JsValue::array(items.iter().map(to_js_value)),
        Value::Object(o) => JsValue::object(o.iter().map(|(k, v)| (k.clone(), to_js_value(v)))),
        Value::Function(source) => JsValue::Function(source.as_str().into()),
    }
}

/// `isAutomationValue(value)`.
pub fn is_automation_value(value: &Value) -> bool {
    matches!(value, Value::Object(_)) && eval::is_automation_value(&to_js_value(value))
}

pub(crate) fn resolve_integer_function(
    value: &Value,
    spec: &Value,
    globals: &Object,
) -> Result<Value, JsError> {
    let ast = value.get("_ast");
    let expression = match ast.get("type").as_str() {
        Some("Func") => ast.get("src").as_str(),
        Some("Ident") => ast.get("name").as_str(),
        _ => None,
    };
    let scoped_globals;
    let eval_globals = if globals.get_or_undefined("seed").is_nullish()
        && let Some(call_seed) = value.get("_callSeed").as_f64()
    {
        let mut with_seed = globals.clone();
        with_seed.insert("seed", Value::Number(call_seed));
        scoped_globals = with_seed;
        &scoped_globals
    } else {
        globals
    };
    let raw = expression
        .and_then(|source| {
            evaluate_numeric_expression(source, eval_globals, |name, value| match name {
                "sin" => Some(browser_math::sin(value)),
                "cos" => Some(browser_math::cos(value)),
                "log" => Some(browser_math::log(value)),
                "floor" => Some(value.floor()),
                _ => None,
            })
        })
        .unwrap_or(f64::NAN);
    let result = coerce_evaluated_discrete_int(
        raw,
        spec.get("min").as_f64(),
        spec.get("max").as_f64(),
    )
    .map_err(|_| {
        JsError::range_error(format!(
            "Automation value for integer parameter must be finite and within |round(value)| < 2^24 (got {})",
            number_to_string(raw)
        ))
    })?;
    Ok(Value::Number(result.value))
}

/// Resolves a uniform driven by automation in the current edition.
pub fn resolve_uniform_value(
    value: &Value,
    time: f64,
    spec: &Value,
    external: &ExternalState,
    context: AutomationContext,
) -> Option<Value> {
    resolve_uniform_value_for_edition(value, time, spec, external, context, false)
        .ok()
        .flatten()
}

pub(crate) fn resolve_uniform_value_for_edition(
    value: &Value,
    time: f64,
    spec: &Value,
    external: &ExternalState,
    context: AutomationContext,
    legacy_edition: bool,
) -> Result<Option<Value>, JsError> {
    if !matches!(value, Value::Object(_) | Value::Array(_)) {
        return Ok(None);
    }
    let midi = external.midi.as_ref().map(|m| m.borrow());
    let audio = external.audio.as_ref().map(|a| a.borrow());
    let state = eval::ExternalState::new(midi.as_deref(), audio.as_deref());
    if let Value::Array(components) = value {
        if !components.iter().any(is_automation_value) {
            return Ok(None);
        }
        let resolved = components
            .iter()
            .enumerate()
            .map(|(index, component)| {
                if !is_automation_value(component) {
                    return component.clone();
                }
                let bound = |key| {
                    let value = spec.get(key);
                    let value = if let Value::Array(bounds) = value {
                        bounds.get(index)?
                    } else {
                        value
                    };
                    value.as_f64().filter(|number| number.is_finite())
                };
                let range = match (bound("min"), bound("max")) {
                    (Some(min), Some(max)) => eval::Range::Field(eval::FieldRange { min, max }),
                    _ => eval::Range::None,
                };
                Value::Number(eval::evaluate_automation(
                    &to_js_value(component),
                    time,
                    range,
                    state,
                    context,
                ))
            })
            .collect();
        return Ok(Some(Value::Array(resolved)));
    }
    eval::resolve_uniform_value_checked(
        &to_js_value(value),
        time,
        &to_js_value(spec),
        state,
        context,
        legacy_edition,
    )
    .map(|value| value.map(Value::Number))
}

/// `pipeline.getAudioInputRequirements()` over a graph's passes: `tagged`
/// says whether a pass's effect is tagged `audio`.
pub fn audio_input_requirements(
    passes: &[Object],
    tagged: impl Fn(&Object) -> bool,
) -> AudioInputRequirements {
    let converted: Vec<(JsValue, bool)> = passes
        .iter()
        .map(|p| (to_js_value(p.get_or_undefined("uniforms")), tagged(p)))
        .collect();
    eval::audio_input_requirements(converted.iter().map(|(uniforms, audio_tagged)| {
        eval::PassAudioInfo {
            uniforms,
            audio_tagged: *audio_tagged,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(json: &str) -> Value {
        Value::from_json(json).unwrap()
    }

    fn resolve(json: &str, t: f64, spec: &str, external: &ExternalState) -> Option<f64> {
        resolve_uniform_value(
            &value(json),
            t,
            &value(spec),
            external,
            AutomationContext::at(0.0),
        )
        .map(|v| v.as_f64().unwrap())
    }

    #[test]
    fn descriptors_are_recognized() {
        assert!(is_automation_value(&value(
            r#"{"type":"Oscillator","oscType":0}"#
        )));
        assert!(is_automation_value(&value(r#"{"_ast":{"type":"Midi"}}"#)));
        assert!(!is_automation_value(&value(r#"{"type":"Number"}"#)));
        assert!(!is_automation_value(&value("[1,2]")));
        assert!(!is_automation_value(&Value::Number(1.0)));
    }

    #[test]
    fn checked_uniforms_follow_edition_bounds_and_report_range_errors() {
        let constant = value(r#"{"type":"Oscillator","oscType":2,"min":1,"max":1}"#);
        let external = ExternalState::default();
        let context = AutomationContext::at(0.0);
        let resolve = |spec, legacy_edition| {
            resolve_uniform_value_for_edition(
                &constant,
                0.0,
                &value(spec),
                &external,
                context,
                legacy_edition,
            )
        };
        let fractional = r#"{"type":"int","min":0,"max":2.5}"#;
        assert_eq!(resolve(fractional, false), Ok(Some(Value::Number(3.0))));
        assert_eq!(resolve(fractional, true), Ok(Some(Value::Number(2.5))));
        assert_eq!(
            resolve(r#"{"type":"int","min":0,"max":16777216}"#, false),
            Err(JsError::range_error(
                "Automation value for integer parameter must be finite and within |round(value)| < 2^24 (got 16777216)"
            ))
        );

        let vector = value(r#"[7,{"type":"Oscillator","oscType":2},-4]"#);
        let spec = value(r#"{"type":"vec3","min":[0,10,0],"max":[1,20,1]}"#);
        let resolved =
            resolve_uniform_value_for_edition(&vector, 0.5, &spec, &external, context, false);
        assert_eq!(resolved, Ok(Some(value("[7,15,-4]"))));
    }

    #[test]
    fn oscillators_evaluate_with_spec_ranges() {
        let none = ExternalState::default();
        let sine =
            r#"{"type":"Oscillator","oscType":0,"min":0,"max":1,"speed":1,"offset":0,"seed":1}"#;
        assert_eq!(resolve(sine, 0.5, "{}", &none), Some(1.0));
        assert_eq!(
            resolve(sine, 0.5, r#"{"min":10,"max":20}"#, &none),
            Some(20.0)
        );
        let saw =
            r#"{"type":"Oscillator","oscType":2,"min":0,"max":1,"speed":1,"offset":0,"seed":1}"#;
        assert_eq!(
            resolve(saw, 0.26, r#"{"min":0,"max":10,"type":"int"}"#, &none),
            Some(3.0)
        );
        assert_eq!(resolve("1.5", 0.0, "{}", &none), None);
    }

    #[test]
    fn external_states_feed_midi_and_audio() {
        let midi = r#"{"type":"Midi","channel":1,"mode":2,"min":0,"max":1,"sensitivity":1}"#;
        let audio = r#"{"type":"Audio","band":0,"min":0,"max":1}"#;
        let none = ExternalState::default();
        assert_eq!(resolve(midi, 0.0, "{}", &none), Some(0.0));
        assert_eq!(resolve(audio, 0.0, "{}", &none), Some(0.0));

        let mut midi_state = MidiState::new();
        midi_state.handle_message(&[0x90, 60, 127], None);
        let mut audio_state = AudioState::new();
        audio_state.set_bands(0.5, 0.25, 0.125);
        let external = ExternalState {
            midi: Some(Rc::new(RefCell::new(midi_state))),
            audio: Some(Rc::new(RefCell::new(audio_state))),
        };
        assert_eq!(resolve(midi, 0.0, "{}", &external), Some(1.0));
        assert_eq!(resolve(audio, 0.0, "{}", &external), Some(0.5));
    }

    #[test]
    fn audio_requirements_visit_pass_uniforms() {
        let passes: Vec<Object> = vec![
            value(r#"{"uniforms":{"a":{"type":"Audio","band":4,"min":0,"max":1}}}"#)
                .as_object()
                .cloned()
                .unwrap(),
            value(r#"{"uniforms":{"b":1}}"#)
                .as_object()
                .cloned()
                .unwrap(),
        ];
        let req = audio_input_requirements(&passes, |_| false);
        assert!(req.needs_legacy && req.needs_legacy_raw);
        assert!(req.selected.is_empty());
        let req = audio_input_requirements(&passes[1..], |_| true);
        assert!(req.needs_legacy && !req.needs_legacy_raw);
    }

    #[test]
    fn seed_directive_and_element_seed_resolve_to_authority_values() {
        use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
        use noisemaker_dsl::discrete_int::is_runtime_integer_function;
        use noisemaker_dsl::{Registry, compile};

        let registry = Registry::with_catalog();
        let mut globals = Object::new();
        globals.insert("time", Value::Number(0.0));
        globals.insert("frame", Value::Number(0.0));

        let cases = [
            ("", "noise(speed: 1)", "seed", 1.0),
            ("seed 5\n", "noise(speed: 1)", "seed", 84.0),
            ("", "noise(_seed: 5, speed: 1)", "seed", 61.0),
            ("", "noise(seed: () => seed + 1)", "seed", 1.0),
            ("seed 5\n", "noise(seed: () => seed + 1)", "seed", 6.0),
            ("", "noise(octaves: () => seed % 3 + 1)", "octaves", 1.0),
            (
                "seed 5\n",
                "noise(octaves: () => seed % 3 + 1)",
                "octaves",
                3.0,
            ),
            (
                "",
                "noise(_seed: 5, octaves: () => seed % 3 + 1)",
                "octaves",
                3.0,
            ),
            ("", "noise(_seed: 5, octaves: seed)", "octaves", 5.0),
        ];

        for (prelude, call, param, expected) in cases {
            let src = format!("search synth\n{prelude}{call}.write(o0)\nrender(o0)\n");
            let compiled = compile(&src, &registry).expect("compile");
            let diags = compiled.get("diagnostics").as_array().expect("diagnostics");
            assert!(
                diags.is_empty(),
                "expected 0 diagnostics for:\n{src}\ngot: {diags:?}"
            );
            let graph =
                compile_graph(&src, &registry, &CompileOptions::default()).expect("compile_graph");
            let pass = &graph.get("passes").as_array().expect("passes")[0];
            let raw = pass.get("uniforms").get(param);
            let spec = pass.get("uniformSpecs").get(param);
            let resolved = if is_runtime_integer_function(raw, spec, false) {
                resolve_integer_function(raw, spec, &globals).expect("resolve integer function")
            } else {
                raw.clone()
            };
            assert_eq!(
                resolved,
                Value::Number(expected),
                "wrong {param} for:\n{src}"
            );
        }

        // Frame-level seed overrides callSeed when present in state.
        let src = "search synth\nseed 5\nnoise(octaves: seed).write(o0)\nrender(o0)\n";
        let graph =
            compile_graph(src, &registry, &CompileOptions::default()).expect("compile_graph");
        let pass = &graph.get("passes").as_array().expect("passes")[0];
        let raw = pass.get("uniforms").get("octaves");
        let spec = pass.get("uniformSpecs").get("octaves");
        let mut with_frame_seed = globals.clone();
        with_frame_seed.insert("seed", Value::Number(7.0));
        assert_eq!(
            resolve_integer_function(raw, spec, &with_frame_seed).unwrap(),
            Value::Number(7.0)
        );

        // Non-finite / out-of-range integer functions still produce the range diagnostic.
        let bad_src =
            "search synth\nseed 5\nnoise(octaves: () => seed / 0).write(o0)\nrender(o0)\n";
        let bad_graph =
            compile_graph(bad_src, &registry, &CompileOptions::default()).expect("compile_graph");
        let bad_pass = &bad_graph.get("passes").as_array().expect("passes")[0];
        let err = resolve_integer_function(
            bad_pass.get("uniforms").get("octaves"),
            bad_pass.get("uniformSpecs").get("octaves"),
            &globals,
        )
        .expect_err("division by zero must fail integer range check");
        assert!(
            err.to_string()
                .contains("Automation value for integer parameter must be finite"),
            "unexpected error: {err}"
        );
    }
}
