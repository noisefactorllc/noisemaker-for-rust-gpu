//! Parser and classifier for the `shaders` edition pragma (`shaders 1`,
//! `shaders 1.0`, `shaders 1.0.353`).
//!
//! A program without a `shaders` pragma compiles under 2.x semantics. A
//! program with a valid 1.x `shaders` pragma selects the 1.x shader bundle
//! and preserves 1.x compatibility behavior (e.g. `S005` on inline starters,
//! legacy `global_*` texture sharing, and no automatic particle surface
//! forwarding).

/// Authored precision of a `shaders` pragma.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadersPragmaPrecision {
    /// Major-only pin (e.g. `1` -> `/1/`).
    Major,
    /// Major.minor pin (e.g. `1.0` -> `/1.0/`).
    Minor,
    /// Full patch pin (e.g. `1.0.353` -> `/1.0.353/`).
    Patch,
}

/// Parsed and validated `shaders` pragma value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadersPragma {
    /// Exact authored version string (`"1"`, `"1.0"`, `"1.0.353"`).
    pub value: String,
    /// Authored precision tier.
    pub precision: ShadersPragmaPrecision,
    /// Versioned bundle path segment (`"/1/"`, `"/1.0/"`, `"/1.0.353/"`).
    pub version_path: String,
}

fn is_canonical_uint(seg: &str) -> bool {
    if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    seg == "0" || !seg.starts_with('0')
}

/// Returns `true` when `version` matches `^1(?:\.(?:0|[1-9][0-9]*)){0,2}$`.
pub fn is_valid_shaders_pragma(version: &str) -> bool {
    let mut parts = version.split('.');
    let Some(major) = parts.next() else {
        return false;
    };
    if major != "1" {
        return false;
    }
    let Some(minor) = parts.next() else {
        return true;
    };
    if !is_canonical_uint(minor) {
        return false;
    }
    let Some(patch) = parts.next() else {
        return true;
    };
    if !is_canonical_uint(patch) {
        return false;
    }
    parts.next().is_none()
}

/// Parses a `shaders` pragma version string into its precision tier and bundle
/// path, returning `None` if `version` is not a valid 1.x version pin.
pub fn parse_shaders_pragma(version: &str) -> Option<ShadersPragma> {
    if !is_valid_shaders_pragma(version) {
        return None;
    }
    let precision = match version.bytes().filter(|&b| b == b'.').count() {
        0 => ShadersPragmaPrecision::Major,
        1 => ShadersPragmaPrecision::Minor,
        2 => ShadersPragmaPrecision::Patch,
        _ => return None,
    };
    Some(ShadersPragma {
        value: version.to_owned(),
        precision,
        version_path: format!("/{version}/"),
    })
}

/// Returns `true` when `shaders` names a valid 1.x shader edition.
pub fn is_legacy_1x_edition(shaders: Option<&str>) -> bool {
    shaders.is_some_and(is_valid_shaders_pragma)
}
