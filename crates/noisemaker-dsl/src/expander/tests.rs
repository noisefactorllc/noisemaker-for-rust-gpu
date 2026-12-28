//! Tests of the expander port.
//!
//! Besides unit tests, the differential tests run the reference engine's own
//! `expand` and `compileGraph` on synthetic effect definitions and validated
//! plans (`differential/cases.mjs`, and seeded random ones from
//! `differential/fuzz.mjs`) and require this port to produce the same expansion,
//! graph and thrown errors, member order included. They reach the paths the
//! effect catalog and the DSL corpus cannot. They run when `NM_REFERENCE_ROOT`
//! points at the reference checkout and `node` is on PATH, and are skipped
//! otherwise.

use std::io::Write as _;
use std::process::{Command, Stdio};
use std::rc::Rc;

use super::*;
use crate::compiler::{CompileOptions, compile_graph, compile_graph_from_validated};
use crate::registry::EffectEntry;

const REFERENCE_HARNESS: &str = include_str!("differential/reference.mjs");
const SYNTHETIC_CASES: &str = include_str!("differential/cases.mjs");
const FUZZ_CASES: &str = include_str!("differential/fuzz.mjs");

/// The marker the harness scripts use for an `undefined` member or element.
const UNDEF: &str = "\u{0}undefined";

#[test]
fn inline_starter_records_only_implicit_inputs() {
    let registry = Registry::with_catalog();
    let opts = CompileOptions::default();
    for (call, expected_input, implicit_input) in [
        ("cellularAutomata()", "node_2_out", Some("node_2_out")),
        ("cellularAutomata(seedTex: read(o1))", "global_o1", None),
    ] {
        let source =
            format!("search synth\nnoise().write(o1)\nnoise().{call}.write(o0)\nrender(o0)");
        let graph = compile_graph(&source, &registry, &opts).unwrap();
        let pass = graph
            .get("passes")
            .as_array()
            .unwrap()
            .iter()
            .find(|pass| {
                pass.get("effectFunc").as_str() == Some("cellularAutomata")
                    && pass.get("inputs").get("tex").as_str().is_some()
            })
            .unwrap();
        assert_eq!(pass.get("inputs").get("tex").as_str(), Some(expected_input));
        assert_eq!(
            pass.get("inlineInputs").get("seedTex").as_str(),
            implicit_input
        );
    }
}

#[test]
fn patterns() {
    assert!(is_surface_ref("o0"));
    assert!(is_surface_ref("vol7"));
    assert!(is_surface_ref("rgba3"));
    assert!(!is_surface_ref("o8"));
    assert!(!is_surface_ref("o10"));
    assert!(!is_surface_ref("global_o0"));
    assert!(!is_surface_ref("mesh0"));
    assert!(is_particle_global("global_points_trail"));
    assert!(!is_particle_global("global_xyz_node_1"));
    assert_eq!(resolve_global_surface_ref("geo3"), "global_geo3");
    assert_eq!(resolve_global_surface_ref("none"), "none");
    assert_eq!(resolve_global_surface_ref("global_a"), "global_a");
    assert_eq!(resolve_global_surface_ref("myTex"), "myTex");
}

#[test]
fn resolve_enum_walks_standard_enums_only() {
    let registry = Registry::with_catalog();
    let std_enums = Value::Object(registry.std_enums());
    assert_eq!(
        resolve_enum(&std_enums, "oscKind.saw"),
        Some(Value::Number(2.0))
    );
    assert_eq!(
        resolve_enum(&std_enums, "channel.r"),
        Some(Value::Number(0.0))
    );
    // Intermediate values must be truthy: `channel.r.value` stops at 0.
    assert_eq!(resolve_enum(&std_enums, "channel.r.value"), None);
    assert_eq!(resolve_enum(&std_enums, "palette"), None);
    assert_eq!(resolve_enum(&std_enums, "synth.noise.type.simplex"), None);
    assert!(resolve_enum(&std_enums, "palette.brushedMetal").is_some());
}

#[test]
fn locale_compare_follows_icu_root_for_ascii() {
    use std::cmp::Ordering::*;
    assert_eq!(locale_compare("BLEND_MODE", "BLUR_LAYER"), Less);
    assert_eq!(locale_compare("a", "A"), Less);
    assert_eq!(locale_compare("aB", "Ab"), Less);
    assert_eq!(locale_compare("a_b", "A_a"), Greater);
    assert_eq!(locale_compare("A_B", "AB"), Less);
    assert_eq!(locale_compare("a\u{1}b", "ab"), Equal);
    assert_eq!(locale_compare("Z9", "a"), Greater);
    assert_eq!(locale_compare("9", "_"), Greater);
}

#[test]
fn expand_reports_missing_render_surface() {
    let registry = Registry::new();
    let input = crate::js!({"plans": [], "diagnostics": [], "render": null});
    let expansion = expand(&input, &registry, &ExpandOptions::default()).unwrap();
    assert_eq!(
        Value::Array(expansion.errors).to_json().unwrap(),
        r#"[{"message":"No render surface specified and no write() found - add render(oN) or write(oN)"}]"#
    );
    assert_eq!(expansion.render_surface, Value::Null);
    let branch = crate::js!({"plans": [{"type": "Branch"}], "diagnostics": [], "render": "o0"});
    let expansion = expand(&branch, &registry, &ExpandOptions::default()).unwrap();
    assert_eq!(
        Value::Array(expansion.errors).to_json().unwrap(),
        r#"[{"message":"The runtime does not yet execute control flow ('if')"}]"#
    );
}

// --- Volume and labelled-emitter key isolation ------------------------------------

/// Compile and expand `src` against the shipped catalog, requiring no errors.
fn expand_catalog_source(src: &str) -> Expansion {
    let registry = Registry::with_catalog();
    let compiled = crate::compile(src, &registry).expect("compile");
    let expansion = expand(&compiled, &registry, &ExpandOptions::default()).expect("expand");
    assert_eq!(
        Value::Array(expansion.errors.clone()).to_json().unwrap(),
        "[]",
        "unexpected expansion errors"
    );
    expansion
}

/// The `width.param` of a texture spec, or a panic naming the offending key.
fn spec_width_param(specs: &Object, key: &str) -> String {
    let spec = specs.get_or_undefined(key);
    assert!(spec.is_truthy(), "no texture spec for {key}");
    spec.get("width")
        .get("param")
        .as_str()
        .unwrap_or_else(|| panic!("no width.param for {key}: {}", json_value(spec)))
        .to_owned()
}

fn json_value(value: &Value) -> String {
    value.to_json().unwrap()
}

/// `(src, target)` for every blit pass.
fn blit_edges(expansion: &Expansion) -> Vec<(String, String)> {
    expansion
        .passes
        .iter()
        .filter(|p| p.get("program").as_str() == Some("blit"))
        .map(|p| {
            (
                p.get("inputs").get("src").as_str().unwrap_or("").to_owned(),
                p.get("outputs")
                    .get("color")
                    .as_str()
                    .unwrap_or("")
                    .to_owned(),
            )
        })
        .collect()
}

/// Two `write3d`/`read3d` chains targeting distinct volume names must not alias:
/// each name gets its own volume and geometry buffer, its own blit pair, its own
/// size param scope, and each `read3d` reads back only its own name.
#[test]
fn write3d_read3d_volumes_stay_isolated_by_volume_name() {
    let expansion = expand_catalog_source(
        "search synth, synth3d, render\n\
noise3d(volumeSize: x16).write3d(vol0, geo0)\n\
noise3d(volumeSize: x32).write3d(vol1, geo1)\n\
read3d(tex3d: vol0, geo: geo0).render3d().write(o0)\n\
read3d(tex3d: vol1, geo: geo1).render3d().write(o1)\n\
render(o0)\n",
    );
    let specs = &expansion.texture_specs;

    // Every exporter has its own buffer; the chain caches stay distinct too.
    for key in ["global_vol0", "global_vol1", "global_geo0", "global_geo1"] {
        assert!(specs.contains_key(key), "{key} missing: {}", {
            let mut keys: Vec<&String> = specs.keys().collect();
            keys.sort();
            format!("{keys:?}")
        });
    }
    let mut own: Vec<String> = specs
        .keys()
        .filter(|k| k.ends_with("volumeCache") || k.ends_with("geoBuffer"))
        .cloned()
        .collect();
    own.sort();
    assert_eq!(
        own,
        vec![
            "node_0_geoBuffer",
            "node_0_volumeCache",
            "node_2_geoBuffer",
            "node_2_volumeCache",
        ],
        "chain caches collided"
    );

    // Distinct volume names scope their sizes to distinct params.
    assert_ne!(
        spec_width_param(specs, "global_vol0"),
        spec_width_param(specs, "global_vol1"),
        "distinct volume names shared one size param"
    );
    assert_ne!(
        spec_width_param(specs, "global_geo0"),
        spec_width_param(specs, "global_geo1"),
        "distinct geometry names shared one size param"
    );
    assert_eq!(
        spec_width_param(specs, "global_vol0"),
        spec_width_param(specs, "global_geo0")
    );
    assert_eq!(
        spec_width_param(specs, "global_vol1"),
        spec_width_param(specs, "global_geo1")
    );

    // Each write3d blits its own source into its own target, and only that one.
    let blits: Vec<(String, String)> = blit_edges(&expansion)
        .into_iter()
        .filter(|(_, target)| target.starts_with("global_vol") || target.starts_with("global_geo"))
        .collect();
    let expected = vec![
        ("node_0_volumeCache".to_owned(), "global_vol0".to_owned()),
        ("node_0_geoBuffer".to_owned(), "global_geo0".to_owned()),
        ("node_2_volumeCache".to_owned(), "global_vol1".to_owned()),
        ("node_2_geoBuffer".to_owned(), "global_geo1".to_owned()),
    ];
    for edge in &expected {
        assert!(blits.contains(edge), "missing blit {edge:?} in {blits:?}");
    }
    // No blit carries one chain's cache into the other chain's exported volume.
    for (src, target) in &blits {
        let consistent = (src.starts_with("node_0_") && target.ends_with('0'))
            || (src.starts_with("node_2_") && target.ends_with('1'));
        assert!(consistent, "blit {src} -> {target} crosses volume names");
    }
    assert_eq!(blits.len(), 4, "expected four write3d blits, got {blits:?}");

    // Each read3d step samples its own exported volume.
    let reads: Vec<(String, String)> = expansion
        .passes
        .iter()
        .filter(|p| p.get("effectFunc").as_str() == Some("render3d"))
        .map(|p| {
            (
                p.get("nodeId").as_str().unwrap_or("").to_owned(),
                p.get("inputs")
                    .get("volumeCache")
                    .as_str()
                    .unwrap_or("")
                    .to_owned(),
            )
        })
        .collect();
    assert_eq!(
        reads,
        vec![
            ("node_5".to_owned(), "global_vol0".to_owned()),
            ("node_8".to_owned(), "global_vol1".to_owned()),
        ],
        "read3d steps aliased a volume"
    );
}

/// Two `pointsEmit` emitters with distinct `_id` labels must keep separate state:
/// distinct element keys, distinct xyz/vel/rgba buffers and state sizes, and no
/// pass may read one label's particle state where the other's belongs.
#[test]
fn labelled_point_emitters_keep_independent_state_keys() {
    let expansion = expand_catalog_source(
        "search synth, points, render\n\
seed 7\n\
noise().pointsEmit(_id: \"a\").life().pointsRender().write(o0)\n\
noise().pointsEmit(_id: \"b\").pointsRender().write(o1)\n\
render(o0)\n",
    );
    const RESOURCES: [&str; 3] = ["global_xyz", "global_vel", "global_rgba"];

    let labels: Vec<&String> = expansion.element_keys.keys().collect();
    assert_eq!(labels, vec!["a", "b"], "labelled emitters missing");

    let mut seen: Vec<String> = Vec::new();
    for label in ["a", "b"] {
        let entry = expansion.element_keys.get_or_undefined(label);
        assert_eq!(entry.get("op").as_str(), Some("render.pointsEmit"));
        let state_key = format!("id_{label}@render.pointsEmit");
        assert_eq!(entry.get("key").as_str(), Some(state_key.as_str()));

        let state = entry.get("state");
        let mut label_keys: Vec<String> = Vec::new();
        for resource in RESOURCES {
            let key = state.get(resource).as_str().unwrap_or("").to_owned();
            assert_eq!(key, format!("{resource}_id_{label}@render.pointsEmit"));
            assert!(
                expansion.texture_specs.contains_key(&key),
                "{key} has no texture spec"
            );
            assert!(!seen.contains(&key), "{key} is shared across labels");
            label_keys.push(key);
        }
        assert_eq!(label_keys.len(), RESOURCES.len());

        // The emitter's single `init` pass owns this label's three buffers, both
        // as its inputs and as its outputs.
        let emitters: Vec<&Value> = expansion
            .passes
            .iter()
            .filter(|p| {
                p.get("effectFunc").as_str() == Some("pointsEmit")
                    && p.get("stateId").as_str() == Some(state_key.as_str())
                    && p.get("name").as_str() == Some("init")
            })
            .collect();
        assert_eq!(emitters.len(), 1, "expected one init pass for {label}");
        let emitter = emitters[0];
        for (slot, out_slot, resource) in [
            ("xyzTex", "outXYZ", "global_xyz"),
            ("velTex", "outVel", "global_vel"),
            ("rgbaTex", "outRGBA", "global_rgba"),
        ] {
            assert_eq!(
                emitter.get("inputs").get(slot).as_str(),
                state.get(resource).as_str(),
                "emitter {label} {slot} aliases another label"
            );
            assert_eq!(
                emitter.get("outputs").get(out_slot).as_str(),
                state.get(resource).as_str(),
                "emitter {label} {out_slot} aliases another label"
            );
        }
        assert_eq!(
            emitter.get("scopedParams").get("stateSize").as_str(),
            state.get("stateSize").as_str(),
            "stateSize not scoped per label"
        );

        // The renderer deposits this label's state three times (one per layer)
        // and never the other label's.
        let deposits: Vec<&Value> = expansion
            .passes
            .iter()
            .filter(|p| p.get("effectFunc").as_str() == Some("pointsRender"))
            .filter(|p| p.get("name").as_str().unwrap_or("").starts_with("deposit_"))
            .filter(|p| p.get("inputs").get("xyzTex").as_str() == state.get("global_xyz").as_str())
            .collect();
        assert_eq!(deposits.len(), 3, "wrong deposit count for {label}");
        for deposit in deposits {
            assert_eq!(
                deposit.get("inputs").get("rgbaTex").as_str(),
                state.get("global_rgba").as_str(),
                "deposit {label} mixed rgba buffers"
            );
        }
        seen.extend(label_keys);
    }
    // Six distinct state buffers across the two labels: no collision at all.
    assert_eq!(seen.len(), 6);
    let mut unique = seen.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), 6, "state keys collided: {unique:?}");
}

// --- Differential tests against the reference engine ------------------------------

fn reference_root(test: &str) -> Option<String> {
    match std::env::var("NM_REFERENCE_ROOT") {
        Ok(root) => Some(root),
        Err(_) => {
            eprintln!("skipping {test}: NM_REFERENCE_ROOT is not set");
            None
        }
    }
}

/// Run an ES module script with node and return its standard output.
fn run_node(script: &str, stdin: Option<&str>, env: &[(&str, String)]) -> String {
    let mut cmd = Command::new("node");
    cmd.args(["--input-type=module", "-e", script])
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in env {
        cmd.env(key, value);
    }
    let mut child = cmd.spawn().expect("node is on PATH");
    if let Some(input) = stdin {
        child
            .stdin
            .take()
            .expect("piped stdin")
            .write_all(input.as_bytes())
            .expect("node reads the spec");
    }
    let output = child.wait_with_output().expect("node exits");
    assert!(
        output.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("node prints UTF-8")
}

/// Replace the harness's `undefined` markers with `undefined`.
fn revive(value: Value) -> Value {
    match value {
        Value::String(s) if s == UNDEF => Value::Undefined,
        Value::Array(a) => Value::Array(a.into_iter().map(revive).collect()),
        Value::Object(o) => Value::Object(o.into_iter().map(|(k, v)| (k, revive(v))).collect()),
        other => other,
    }
}

/// A value as `JSON.parse(JSON.stringify(value))` leaves it (the reference
/// harness's `plain`).
fn plain(value: &Value) -> Value {
    Value::from_json(&value.to_json().unwrap_or_else(|| "null".into()))
        .expect("serialized values parse")
}

/// This port's records for the spec's cases, in the reference harness's format:
/// `{name, expanded|expandedError, graph|graphError}`.
fn run_cases(spec: &Value, ref_is_1x: bool) -> Vec<Value> {
    let mut registry = Registry::with_catalog();
    for effect in spec.get("effects").as_array().expect("effects") {
        let keys: Vec<String> = effect
            .get("keys")
            .as_array()
            .expect("keys")
            .iter()
            .map(|k| k.as_str().expect("string key").to_owned())
            .collect();
        let entry = Rc::new(EffectEntry {
            namespace: "test".into(),
            name: keys[0].clone(),
            def: effect.get("def").clone(),
        });
        for key in keys {
            registry.register_effect(key, entry.clone());
        }
    }
    let mut records = Vec::new();
    for case in spec.get("cases").as_array().expect("cases") {
        let mut record = Object::new();
        record.insert("name", case.get("name").clone());
        let raw_input = case.get("input");
        let injected_legacy =
            ref_is_1x && matches!(raw_input, Value::Object(obj) if obj.get("shaders").is_none());
        let owned_input;
        let input = if injected_legacy {
            let mut obj = raw_input.as_object().unwrap().clone();
            obj.insert("shaders", Value::String("1".to_owned()));
            owned_input = Value::Object(obj);
            &owned_input
        } else {
            raw_input
        };
        let shader_overrides = case
            .get("options")
            .get("shaderOverrides")
            .as_object()
            .cloned()
            .unwrap_or_default();
        match expand(
            input,
            &registry,
            &ExpandOptions {
                shader_overrides: shader_overrides.clone(),
            },
        ) {
            Ok(expansion) => {
                let mut val = plain(&expansion.to_value());
                if ref_is_1x && let Value::Object(ref mut obj) = val {
                    obj.remove("stepStateKeys");
                    obj.remove("elementKeys");
                    obj.remove("cooperatingBindings");
                }
                record.insert("expanded", val);
            }
            Err(e) => {
                record.insert("expandedError", plain(&e.to_value()));
            }
        };
        let source = case.get("source").as_str().unwrap_or_default();
        match compile_graph_from_validated(
            source,
            input,
            &registry,
            &CompileOptions {
                shader_overrides,
                ..Default::default()
            },
        ) {
            Ok(graph) => {
                let mut val = plain(&graph);
                if ref_is_1x && let Value::Object(ref mut obj) = val {
                    if injected_legacy {
                        obj.remove("shaders");
                    }
                    obj.remove("camera");
                    obj.remove("gamut");
                    obj.remove("stepStateKeys");
                    obj.remove("elementKeys");
                    obj.remove("cooperatingBindings");
                }
                record.insert("graph", val);
            }
            Err(e) => {
                record.insert("graphError", plain(&e.to_value()));
            }
        };
        records.push(Value::Object(record));
    }
    records
}

/// The first difference between `a` (reference) and `b` (port), member order
/// included.
fn first_difference(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let xk: Vec<&String> = x.keys().collect();
            let yk: Vec<&String> = y.keys().collect();
            if xk != yk {
                return Some(format!(
                    "{path}: members {xk:?} (reference) vs {yk:?} (port)"
                ));
            }
            x.iter().find_map(|(k, v)| {
                first_difference(v, y.get_or_undefined(k), &format!("{path}.{k}"))
            })
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!(
                    "{path}: length {} (reference) vs {} (port)",
                    x.len(),
                    y.len()
                ));
            }
            x.iter()
                .zip(y)
                .enumerate()
                .find_map(|(i, (v, w))| first_difference(v, w, &format!("{path}[{i}]")))
        }
        _ if a == b => None,
        _ => Some(format!("{path}: {a:?} (reference) vs {b:?} (port)")),
    }
}

fn check_against_reference(spec_json: &str, what: &str, root: &str) {
    let reference = run_node(
        REFERENCE_HARNESS,
        Some(spec_json),
        &[("NM_REFERENCE_ROOT", root.to_owned())],
    );
    let theirs: Vec<Value> = reference
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| Value::from_json(l).expect("reference record"))
        .collect();
    let spec = revive(Value::from_json(spec_json).expect("spec JSON"));
    let ref_is_1x = std::fs::read_to_string(format!("{root}/package.json"))
        .map(|s| s.contains("\"version\": \"1."))
        .unwrap_or(false);
    let ours = run_cases(&spec, ref_is_1x);
    assert_eq!(theirs.len(), ours.len(), "{what}: record count");
    let failures: Vec<String> = theirs
        .iter()
        .zip(&ours)
        .filter_map(|(r, o)| {
            first_difference(r, o, "$").map(|d| format!("{}: {d}", js_string(r.get("name"))))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{what}: {} of {} cases differ from the reference:\n{}",
        failures.len(),
        ours.len(),
        failures.join("\n")
    );
}

#[test]
fn differential_synthetic_cases() {
    let Some(root) = reference_root("differential_synthetic_cases") else {
        return;
    };
    let spec = run_node(SYNTHETIC_CASES, None, &[]);
    check_against_reference(&spec, "synthetic cases", &root);
}

#[test]
fn differential_random_cases() {
    let Some(root) = reference_root("differential_random_cases") else {
        return;
    };
    for seed in 1..=4 {
        let spec = run_node(
            FUZZ_CASES,
            None,
            &[
                ("NM_FUZZ_SEED", seed.to_string()),
                ("NM_FUZZ_COUNT", "250".into()),
            ],
        );
        check_against_reference(&spec, &format!("random cases (seed {seed})"), &root);
    }
}

/// `locale_compare` against V8's `localeCompare` on random ASCII strings.
#[test]
fn locale_compare_matches_reference() {
    if reference_root("locale_compare_matches_reference").is_none() {
        return;
    }
    let script = r#"
let s = 7
const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648 }
const chars = '\t\n _-,;:!?.\'"()[]{}@*/\\&#%`^+<=>|~$0189aAbBzZ\u0001\u007f'
const word = () => { let w = ''; for (let i = 0, n = 1 + Math.floor(rnd() * 5); i < n; i++) w += chars[Math.floor(rnd() * chars.length)]; return w }
const out = []
for (let i = 0; i < 3000; i++) { const a = word(), b = rnd() < 0.2 ? a.toUpperCase() : word(); out.push([a, b, Math.sign(a.localeCompare(b))]) }
process.stdout.write(JSON.stringify(out))
"#;
    let pairs = Value::from_json(&run_node(script, None, &[])).expect("pairs");
    let mut failures = Vec::new();
    for pair in pairs.as_array().expect("array") {
        let a = pair.at(0).as_str().expect("a");
        let b = pair.at(1).as_str().expect("b");
        let want = pair.at(2).as_f64().expect("sign") as i32;
        let got = locale_compare(a, b) as i32;
        if got != want {
            failures.push(format!("{a:?} vs {b:?}: reference {want}, port {got}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// --- Labelled particle chain: pointsEmit -> life -> pointsRender ----------------

/// The shipped catalog chain with a labelled emitter.
const LABELLED_PARTICLE_CHAIN: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit(_id: \"emit\")
  .life()
  .pointsRender()
  .write(o0)
render(o0)
";

/// The same chain with the `_id` label removed.
const UNLABELLED_PARTICLE_CHAIN: &str = "\
search synth, points, render
seed 7
noise()
  .pointsEmit()
  .life()
  .pointsRender()
  .write(o0)
render(o0)
";

const EMIT_STATE: &str = "id_emit@render.pointsEmit";

fn compiled_chain(src: &str) -> Value {
    let registry = Registry::with_catalog();
    compile_graph(src, &registry, &CompileOptions::default())
        .unwrap_or_else(|_| panic!("compile failed for:\n{src}"))
}

/// The first pass of `func` named `name`, in draw order.
fn named_pass<'a>(graph: &'a Value, func: &str, name: &str) -> &'a Value {
    graph
        .get("passes")
        .as_array()
        .expect("compiled passes")
        .iter()
        .find(|pass| {
            pass.get("effectFunc").as_str() == Some(func) && pass.get("name").as_str() == Some(name)
        })
        .unwrap_or_else(|| panic!("the graph has a {func}/{name} pass"))
}

fn port_input(pass: &Value, name: &str) -> String {
    pass.get("inputs")
        .get(name)
        .as_str()
        .unwrap_or_else(|| panic!("the pass binds input {name}"))
        .to_owned()
}

fn port_output(pass: &Value, name: &str) -> String {
    pass.get("outputs")
        .get(name)
        .as_str()
        .unwrap_or_else(|| panic!("the pass writes output {name}"))
        .to_owned()
}

/// A labelled `pointsEmit` publishes `id_emit@render.pointsEmit` as its state
/// key and names its particle textures after it; the unlabelled control keeps
/// the `node_N` temp naming. `life` and `pointsRender` read those same labelled
/// textures, while trail and life state stay chain-scoped in both programs.
#[test]
fn labelled_emit_binds_through_life_and_points_render() {
    let labelled = compiled_chain(LABELLED_PARTICLE_CHAIN);
    let unlabelled = compiled_chain(UNLABELLED_PARTICLE_CHAIN);

    // --- Labelled: the emitter key and textures carry the label.
    let init = named_pass(&labelled, "pointsEmit", "init");
    assert_eq!(init.get("stateId").as_str(), Some(EMIT_STATE));
    let xyz = format!("global_xyz_{EMIT_STATE}");
    let vel = format!("global_vel_{EMIT_STATE}");
    let rgba = format!("global_rgba_{EMIT_STATE}");
    assert_eq!(port_output(init, "outXYZ"), xyz);
    assert_eq!(port_output(init, "outVel"), vel);
    assert_eq!(port_output(init, "outRGBA"), rgba);
    assert_eq!(port_input(init, "xyzTex"), xyz);
    assert_eq!(port_input(init, "velTex"), vel);
    assert_eq!(port_input(init, "rgbaTex"), rgba);
    let emit_key = labelled.get("elementKeys").get("emit");
    assert_eq!(emit_key.get("op").as_str(), Some("render.pointsEmit"));
    assert_eq!(emit_key.get("key").as_str(), Some(EMIT_STATE));

    // --- Labelled: `life` reads and rewrites the emitter's xyz/vel/rgba.
    let agent = named_pass(&labelled, "life", "agent");
    assert_eq!(port_input(agent, "xyzTex"), xyz);
    assert_eq!(port_input(agent, "velTex"), vel);
    assert_eq!(port_input(agent, "rgbaTex"), rgba);
    assert_eq!(port_output(agent, "outXYZ"), xyz);
    assert_eq!(port_output(agent, "outVel"), vel);
    assert_eq!(port_output(agent, "outRGBA"), rgba);

    // --- Labelled: `pointsRender` deposits from the same labelled textures.
    for name in ["deposit_0", "deposit_1", "deposit_2"] {
        let deposit = named_pass(&labelled, "pointsRender", name);
        assert_eq!(port_input(deposit, "xyzTex"), xyz, "{name}");
        assert_eq!(port_input(deposit, "rgbaTex"), rgba, "{name}");
    }
    let blend = named_pass(&labelled, "pointsRender", "blend");
    assert_eq!(port_input(blend, "trailTex"), "global_points_trail_chain_0");

    // --- Both programs: trail and life state stay chain-scoped, not id-scoped.
    for graph in [&labelled, &unlabelled] {
        let data = port_output(named_pass(graph, "life", "agent"), "outData");
        assert_eq!(data, "global_life_data_chain_0");
        let base_color = port_output(named_pass(graph, "life", "baseColor"), "fragColor");
        assert_eq!(base_color, "global_life_base_color_chain_0");
        let trail = port_output(named_pass(graph, "pointsRender", "diffuse"), "fragColor");
        assert_eq!(trail, "global_points_trail_chain_0");
    }

    // --- Control: the unlabelled emitter keeps `node_N` naming throughout.
    let control_init = named_pass(&unlabelled, "pointsEmit", "init");
    assert_eq!(control_init.get("stateId").as_str(), None);
    assert_eq!(port_output(control_init, "outXYZ"), "global_xyz_node_1");
    assert_eq!(port_output(control_init, "outVel"), "global_vel_node_1");
    assert_eq!(port_output(control_init, "outRGBA"), "global_rgba_node_1");
    let control_agent = named_pass(&unlabelled, "life", "agent");
    assert_eq!(port_input(control_agent, "xyzTex"), "global_xyz_node_1");
    assert_eq!(port_input(control_agent, "velTex"), "global_vel_node_1");
    assert_eq!(port_output(control_agent, "outVel"), "global_vel_node_1");
    let control_deposit = named_pass(&unlabelled, "pointsRender", "deposit_0");
    assert_eq!(port_input(control_deposit, "xyzTex"), "global_xyz_node_1");
    assert_eq!(port_input(control_deposit, "rgbaTex"), "global_rgba_node_1");
    assert!(unlabelled.get("elementKeys").is_nullish());

    // --- The compiler records the label as the owner of the shared resources.
    for (step, resource, role) in [
        ("2", "global_xyz", "reader-writer"),
        ("2", "global_vel", "reader-writer"),
        ("3", "global_xyz", "reader"),
        ("3", "global_rgba", "reader"),
    ] {
        let entry = labelled
            .get("stepStateKeys")
            .get(step)
            .get("shared")
            .get(resource);
        assert_eq!(
            entry.get("key").as_str(),
            Some(if resource == "global_vel" {
                vel.as_str()
            } else if resource == "global_rgba" {
                rgba.as_str()
            } else {
                xyz.as_str()
            }),
            "step {step} {resource}"
        );
        assert_eq!(entry.get("role").as_str(), Some(role));
        assert_eq!(entry.get("ownerIdentity").as_str(), Some("emit"));
        assert_eq!(entry.get("ownerKey").as_str(), Some(EMIT_STATE));
    }
}
