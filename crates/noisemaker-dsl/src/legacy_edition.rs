//! Isolated 1.x shader edition loading for `shaders 1*` programs.
//!
//! When a program declares a 1.x `shaders` pragma (`shaders 1`, `shaders 1.0`,
//! `shaders 1.5`, `shaders 1.0.351`, `shaders 1.5.3`, ...), compilation resolves
//! an authentic pinned 1.x definition and WGSL bundle into an isolated
//! [`Registry`] without mutating the caller's 2.x [`Registry`].
//!
//! Resolution fails closed with [`ERR_LEGACY_EDITION_UNAVAILABLE`] whenever the
//! requested exact version or line is unavailable or a host-supplied provider
//! omits WGSL shader sources for any effect pass. The rolling 2.x catalog is
//! never relabeled or substituted as a 1.x edition.

use std::rc::Rc;

use indexmap::IndexMap;

use crate::error::JsError;
use crate::registry::{BUILTIN_NAMESPACES, EffectEntry, Registry, is_starter_effect};
use crate::shaders_pragma::parse_shaders_pragma;
use crate::value::{Object, Value};

/// Structured error code thrown when a requested `shaders 1*` edition cannot be
/// loaded authentically.
pub const ERR_LEGACY_EDITION_UNAVAILABLE: &str = "ERR_LEGACY_EDITION_UNAVAILABLE";

/// One effect definition and its WGSL sources supplied by a host
/// [`LegacyEditionProvider`].
#[derive(Debug, Clone)]
pub struct LegacyEffectData {
    pub namespace: String,
    pub name: String,
    pub definition: Value,
    pub wgsl: IndexMap<String, String>,
}

/// Complete 1.x catalog bundle returned by a host [`LegacyEditionProvider`].
#[derive(Debug, Clone)]
pub struct LegacyEditionBundle {
    /// Exact resolved release version (e.g. `"1.0.353"`).
    pub resolved_version: String,
    /// Optional `manifest.json` text. When `None`, starter flags and `wgsl`
    /// shader entries are derived from `effects` after verifying every pass
    /// program has non-empty WGSL.
    pub manifest_json: Option<String>,
    /// Authentic definitions and WGSL shaders for the resolved edition.
    pub effects: Vec<LegacyEffectData>,
}

/// Host hook for supplying authentic pinned 1.x edition bundles outside the
/// bundled releases.
pub trait LegacyEditionProvider {
    /// Resolve `requested` (with normalized `version_path`, e.g. `"/1.0.353/"`).
    /// Returning `Ok(None)` or `Err(_)` fails closed with
    /// [`ERR_LEGACY_EDITION_UNAVAILABLE`].
    fn resolve(
        &self,
        requested: &str,
        version_path: &str,
    ) -> Result<Option<LegacyEditionBundle>, String>;
}

/// Metadata describing how a `shaders 1*` pragma resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyEditionResolution {
    pub requested: String,
    pub resolved: String,
    pub version_path: String,
    pub source: &'static str,
}

/// Build the structured `ERR_LEGACY_EDITION_UNAVAILABLE` error.
pub fn legacy_edition_unavailable_error(requested: &str, detail: impl Into<String>) -> JsError {
    let mut err = Object::new();
    err.insert("code", Value::from(ERR_LEGACY_EDITION_UNAVAILABLE));
    err.insert("version", Value::from(requested));
    err.insert("message", Value::from(detail.into()));
    JsError::Thrown(Value::Object(err))
}

fn non_empty_str(value: &Value) -> Option<&str> {
    value.as_str().filter(|s| !s.trim().is_empty())
}

fn collect_pass_programs(def: &Value) -> Vec<String> {
    let Value::Array(passes) = def.get("passes") else {
        return Vec::new();
    };
    let mut programs = Vec::new();
    for pass in passes {
        if let Some(prog) = pass.get("program").as_str().filter(|p| !p.is_empty())
            && !programs.iter().any(|existing| existing == prog)
        {
            programs.push(prog.to_owned());
        }
    }
    programs
}

fn register_manifest_starters_and_enums(reg: &mut Registry, manifest: Object, palettes: Object) {
    reg.manifest = manifest;
    reg.palettes = palettes;
    let mut starter_names = Vec::new();
    for (effect_id, entry) in reg.manifest.iter() {
        if entry.get("starter").is_truthy() {
            let parts: Vec<&str> = effect_id.split('/').collect();
            if parts.len() == 2 {
                starter_names.push(parts[1].to_owned());
                starter_names.push(format!("{}.{}", parts[0], parts[1]));
            }
        }
    }
    reg.register_starter_ops(&starter_names);
    let std = reg.std_enums();
    reg.merge_into_enums(&std);
}

fn overlay_runtime_effects(base: &Registry, target: &mut Registry) {
    // Preserve any host-registered custom namespaces beyond BUILTIN_NAMESPACES.
    for (ns, desc) in &base.namespaces {
        if !target.namespaces.contains_key(ns) {
            target.namespaces.insert(ns.clone(), desc.clone());
        }
    }

    // Overlay runtime-registered Portable (`user.*`) and non-builtin effects
    // from `base` onto the isolated legacy registry without mutating `base`.
    for entry in &base.loaded {
        let is_user = entry.namespace == "user";
        let is_custom_ns = !BUILTIN_NAMESPACES
            .iter()
            .any(|(ns, _)| *ns == entry.namespace);
        if !is_user && !is_custom_ns {
            continue;
        }
        let func = entry
            .def
            .get("func")
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(entry.name.as_str())
            .to_owned();
        let previous_bare = target.get_effect(&func).cloned();
        let cloned = Rc::new(EffectEntry {
            namespace: entry.namespace.clone(),
            name: entry.name.clone(),
            def: entry.def.clone(),
        });
        target.register_effect_with_runtime(&cloned);
        if is_user {
            match previous_bare {
                None => {
                    target.unregister_effect(&func);
                }
                Some(prev) => target.register_effect(func.clone(), prev),
            }
            let is_starter = match cloned.def.get("starter") {
                Value::Bool(b) => *b,
                _ => is_starter_effect(&cloned.def),
            };
            if is_starter {
                target.register_starter_ops(&[format!("{}.{func}", cloned.namespace)]);
            }
        } else if is_starter_effect(&cloned.def) {
            target.register_starter_ops(&[func.clone(), format!("{}.{func}", cloned.namespace)]);
        }
        target.loaded.push(cloned);
    }
}

fn build_from_bundled_release(
    base: &Registry,
    release: &'static noisemaker_effects::LegacyRelease,
) -> Result<Registry, JsError> {
    let manifest_val = Value::from_json(release.manifest_json).map_err(|e| {
        legacy_edition_unavailable_error(
            release.version,
            format!("Invalid bundled manifest for {}: {e}", release.version),
        )
    })?;
    let manifest = manifest_val.as_object().cloned().unwrap_or_default();
    let palettes = if !base.palettes.is_empty() {
        base.palettes.clone()
    } else {
        Value::from_json(
            std::str::from_utf8(
                noisemaker_effects::share_file("share/palettes.json")
                    .expect("catalog ships share/palettes.json"),
            )
            .expect("palettes.json is UTF-8"),
        )
        .expect("palettes.json is valid JSON")
        .as_object()
        .cloned()
        .unwrap_or_default()
    };

    let mut reg = Registry::new();
    register_manifest_starters_and_enums(&mut reg, manifest, palettes);

    for source in release.effects {
        let def = Value::from_json(source.definition_json).map_err(|e| {
            legacy_edition_unavailable_error(
                release.version,
                format!(
                    "Invalid bundled definition {}/{} in {}: {e}",
                    source.namespace, source.name, release.version
                ),
            )
        })?;
        reg.load_effect(source.namespace, source.name, def, |program| {
            source.wgsl_program(program)
        });
    }

    overlay_runtime_effects(base, &mut reg);
    Ok(reg)
}

fn build_from_provider_bundle(
    base: &Registry,
    requested: &str,
    bundle: LegacyEditionBundle,
) -> Result<(Registry, String), JsError> {
    if bundle.effects.is_empty() {
        return Err(legacy_edition_unavailable_error(
            requested,
            format!("Legacy shader edition provider returned no effects for shaders {requested}"),
        ));
    }

    // Fail closed if ANY pass program lacks authentic WGSL source (refuse
    // definitions-only providers and never fall back to rolling 2.x shaders).
    let mut validated_effects: Vec<(String, String, Value, IndexMap<String, String>)> =
        Vec::with_capacity(bundle.effects.len());
    for effect in bundle.effects {
        let mut resolved_wgsl = IndexMap::new();
        for prog in collect_pass_programs(&effect.definition) {
            let from_map = effect
                .wgsl
                .get(&prog)
                .map(String::as_str)
                .filter(|s| !s.trim().is_empty());
            let from_def = non_empty_str(effect.definition.get("shaders").get(&prog).get("wgsl"));
            let Some(wgsl_src) = from_map.or(from_def) else {
                return Err(legacy_edition_unavailable_error(
                    requested,
                    format!(
                        "Legacy shader edition {requested} is missing WGSL source for {}/{}: program '{prog}'",
                        effect.namespace, effect.name
                    ),
                ));
            };
            resolved_wgsl.insert(prog, wgsl_src.to_owned());
        }
        validated_effects.push((
            effect.namespace,
            effect.name,
            effect.definition,
            resolved_wgsl,
        ));
    }

    let manifest = if let Some(ref json_text) = bundle.manifest_json {
        let parsed = Value::from_json(json_text).map_err(|e| {
            legacy_edition_unavailable_error(
                requested,
                format!("Invalid legacy edition manifest for {requested}: {e}"),
            )
        })?;
        parsed.as_object().cloned().unwrap_or_default()
    } else {
        let mut synthetic = Object::new();
        for (ns, name, def, wgsl) in &validated_effects {
            let mut entry = Object::new();
            entry.insert("starter", Value::Bool(is_starter_effect(def)));
            let mut wgsl_map = Object::new();
            for prog in wgsl.keys() {
                wgsl_map.insert(prog.clone(), Value::Bool(true));
            }
            entry.insert("wgsl", Value::Object(wgsl_map));
            synthetic.insert(format!("{ns}/{name}"), Value::Object(entry));
        }
        synthetic
    };

    let palettes = if !base.palettes.is_empty() {
        base.palettes.clone()
    } else {
        Value::from_json(
            std::str::from_utf8(
                noisemaker_effects::share_file("share/palettes.json")
                    .expect("catalog ships share/palettes.json"),
            )
            .expect("palettes.json is UTF-8"),
        )
        .expect("palettes.json is valid JSON")
        .as_object()
        .cloned()
        .unwrap_or_default()
    };

    let mut reg = Registry::new();
    register_manifest_starters_and_enums(&mut reg, manifest, palettes);

    for (ns, name, def, wgsl) in validated_effects {
        reg.load_effect(&ns, &name, def, |program| {
            wgsl.get(program).map(String::as_str)
        });
    }

    overlay_runtime_effects(base, &mut reg);
    Ok((reg, bundle.resolved_version))
}

impl Registry {
    /// Build an isolated [`Registry`] for a `shaders 1*` pragma without
    /// mutating `self`.
    ///
    /// When `provider` is `Some`, resolution uses that provider exclusively and
    /// fails closed with [`ERR_LEGACY_EDITION_UNAVAILABLE`] if the provider
    /// returns `None`, returns an error, or omits WGSL shaders for any pass.
    /// When `provider` is `None`, resolution checks the authentic bundled 1.x
    /// releases (`1`, `1.0`, `1.5`, `1.0.351`, `1.5.3`) and fails closed with
    /// [`ERR_LEGACY_EDITION_UNAVAILABLE`] for any unavailable version.
    pub fn for_legacy_edition(
        &self,
        requested: &str,
        provider: Option<&dyn LegacyEditionProvider>,
    ) -> Result<(Registry, LegacyEditionResolution), JsError> {
        let Some(parsed) = parse_shaders_pragma(requested) else {
            return Err(legacy_edition_unavailable_error(
                requested,
                format!("Invalid legacy shader edition pragma '{requested}'"),
            ));
        };

        if let Some(custom) = provider {
            let bundle = custom
                .resolve(requested, &parsed.version_path)
                .map_err(|e| {
                    legacy_edition_unavailable_error(
                        requested,
                        format!("Legacy shader edition {requested} failed to load: {e}"),
                    )
                })?
                .ok_or_else(|| {
                    legacy_edition_unavailable_error(
                        requested,
                        format!(
                            "Legacy shader edition {requested} ({}) is unavailable",
                            parsed.version_path
                        ),
                    )
                })?;
            let (reg, resolved) = build_from_provider_bundle(self, requested, bundle)?;
            return Ok((
                reg,
                LegacyEditionResolution {
                    requested: requested.to_owned(),
                    resolved,
                    version_path: parsed.version_path,
                    source: "provider",
                },
            ));
        }

        let Some(release) = noisemaker_effects::resolve_bundled_legacy_release(requested) else {
            return Err(legacy_edition_unavailable_error(
                requested,
                format!(
                    "Legacy shader edition {requested} ({}) is not bundled; supply an authentic legacy edition bundle for this version",
                    parsed.version_path
                ),
            ));
        };
        let reg = build_from_bundled_release(self, release)?;
        Ok((
            reg,
            LegacyEditionResolution {
                requested: requested.to_owned(),
                resolved: release.version.to_owned(),
                version_path: parsed.version_path,
                source: "bundled",
            },
        ))
    }
}
