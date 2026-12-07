//! Shared shader `#include "shared/..."` validation, recursive WGSL expansion,
//! and deterministic `nm-include-v1\0` SHA-256 framing.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use crate::hash::SHARED_HASH_WGSL;

pub const SHARED_DIRECTORY: &str = "shared/";
pub const INCLUDE_DIGEST_DOMAIN: &[u8] = b"nm-include-v1\0";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncludeError {
    pub code: &'static str,
    pub path: String,
    pub message: String,
}

impl fmt::Display for IncludeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} ({})", self.code, self.message, self.path)
    }
}

impl std::error::Error for IncludeError {}

fn is_windows_device_name(segment: &str) -> bool {
    let lower = segment.to_ascii_lowercase();
    let base = lower.split('.').next().unwrap_or("").trim_end_matches(' ');
    matches!(
        base,
        "con"
            | "prn"
            | "aux"
            | "nul"
            | "conin$"
            | "conout$"
            | "com0"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt0"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    )
}

pub fn normalize_include_path(value: &str) -> Option<String> {
    if value.is_empty() {
        return None;
    }
    if value
        .chars()
        .any(|c| (c as u32) < 0x20 || (c as u32) == 0x7f)
    {
        return None;
    }
    let unified = value.replace('\\', "/");
    if unified.starts_with('/') {
        return None;
    }
    let bytes = unified.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return None;
    }
    let mut segments = Vec::new();
    for segment in unified.split('/') {
        if segment == "." {
            continue;
        }
        if segment.is_empty() || segment == ".." {
            return None;
        }
        if segment.ends_with('.')
            || segment.ends_with(' ')
            || segment
                .chars()
                .any(|c| matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*'))
            || is_windows_device_name(segment)
        {
            return None;
        }
        segments.push(segment);
    }
    if segments.is_empty() {
        None
    } else {
        Some(segments.join("/"))
    }
}

fn fold_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        let upper: String = ch.to_uppercase().collect();
        if upper.chars().count() == 1 {
            out.push_str(&upper);
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn include_language_of(path: &str) -> Option<&'static str> {
    if path.ends_with(".glsl") {
        Some("glsl")
    } else if path.ends_with(".wgsl") {
        Some("wgsl")
    } else {
        None
    }
}

/// Validate a Portable v2 `includes` declaration list: unique, case-collision-free,
/// normalized `shared/*.glsl` or `shared/*.wgsl` paths in UTF-8 lexical byte order.
pub fn validate_declared_includes(includes: &[String]) -> Result<Vec<String>, IncludeError> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut folded_seen: HashMap<String, &str> = HashMap::new();
    let mut valid: Vec<String> = Vec::with_capacity(includes.len());

    for (index, entry) in includes.iter().enumerate() {
        let item_path = format!("includes.{index}");
        if entry.is_empty() {
            return Err(IncludeError {
                code: "invalid-value",
                path: item_path,
                message: "include path must be non-empty".to_string(),
            });
        }
        let normalized = normalize_include_path(entry);
        if normalized.as_deref() != Some(entry.as_str()) || !entry.starts_with(SHARED_DIRECTORY) {
            return Err(IncludeError {
                code: "invalid-include-path",
                path: item_path,
                message: format!("{entry:?} must be a normalized shared/ path"),
            });
        }
        let Some(lang) = include_language_of(entry) else {
            return Err(IncludeError {
                code: "invalid-include-path",
                path: item_path,
                message: format!("{entry:?} must end with .glsl or .wgsl under shared/"),
            });
        };
        if entry.len() <= SHARED_DIRECTORY.len() + lang.len() + 1 {
            return Err(IncludeError {
                code: "invalid-include-path",
                path: item_path,
                message: format!("{entry:?} must name a shader file under shared/"),
            });
        }
        if !seen.insert(entry.as_str()) {
            return Err(IncludeError {
                code: "duplicate-include",
                path: item_path,
                message: format!("{entry} is declared more than once"),
            });
        }
        let folded = fold_case(entry);
        if let Some(existing) = folded_seen.insert(folded, entry.as_str()) {
            return Err(IncludeError {
                code: "duplicate-include",
                path: item_path,
                message: format!("{entry} collides case-insensitively with {existing}"),
            });
        }
        if let Some(prev) = valid.last() {
            if prev.as_bytes() >= entry.as_bytes() {
                return Err(IncludeError {
                    code: "unsorted-includes",
                    path: item_path,
                    message: format!(
                        "includes must be sorted in UTF-8 lexical order ({prev} before {entry})"
                    ),
                });
            }
        }
        valid.push(entry.clone());
    }
    Ok(valid)
}

struct PhysicalLine<'a> {
    line_number: usize,
    body: &'a str,
    eol: &'a str,
    active: String,
}

fn scan_physical_lines(source: &str) -> Vec<PhysicalLine<'_>> {
    let bytes = source.as_bytes();
    let mut lines = Vec::new();
    let mut pos = 0usize;
    let mut block_depth = 0usize;
    let mut line_number = 0usize;
    while pos < bytes.len() {
        line_number += 1;
        let mut end = pos;
        while end < bytes.len() && bytes[end] != b'\n' && bytes[end] != b'\r' {
            end += 1;
        }
        let body = &source[pos..end];
        let eol = if end < bytes.len() {
            if bytes[end] == b'\r' && end + 1 < bytes.len() && bytes[end + 1] == b'\n' {
                pos = end + 2;
                "\r\n"
            } else {
                pos = end + 1;
                &source[end..end + 1]
            }
        } else {
            pos = end;
            ""
        };

        let chars: Vec<char> = body.chars().collect();
        let mut active = String::with_capacity(body.len());
        let mut i = 0usize;
        let mut in_string = false;
        while i < chars.len() {
            let c = chars[i];
            let next = chars.get(i + 1).copied();
            if block_depth > 0 {
                if c == '/' && next == Some('*') {
                    block_depth += 1;
                    i += 2;
                } else if c == '*' && next == Some('/') {
                    block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if !in_string && c == '/' && next == Some('*') {
                block_depth = 1;
                i += 2;
                continue;
            }
            if !in_string && c == '/' && next == Some('/') {
                break;
            }
            if c == '"' {
                in_string = !in_string;
            }
            active.push(c);
            i += 1;
        }
        lines.push(PhysicalLine {
            line_number,
            body,
            eol,
            active,
        });
    }
    lines
}

fn starts_with_keyword_directive(active: &str, keyword: &str) -> bool {
    let trimmed = active.trim_start_matches([' ', '\t']);
    if !trimmed.starts_with(keyword) {
        return false;
    }
    match trimmed[keyword.len()..].chars().next() {
        None => true,
        Some(c) => !c.is_ascii_alphanumeric() && c != '_',
    }
}

fn parse_exact_include_line(body: &str) -> Option<&str> {
    let trimmed = body.trim_start_matches([' ', '\t']);
    let rest = trimmed.strip_prefix("#include")?;
    let first_ws = rest.chars().next()?;
    if first_ws != ' ' && first_ws != '\t' {
        return None;
    }
    let after_ws = rest.trim_start_matches([' ', '\t']);
    let after_open = after_ws.strip_prefix('"')?;
    let close_idx = after_open.find('"')?;
    let target = &after_open[..close_idx];
    let trailing = &after_open[close_idx + 1..];
    if !trailing.chars().all(|c| c == ' ' || c == '\t') {
        return None;
    }
    if target.starts_with(SHARED_DIRECTORY) && target.len() > SHARED_DIRECTORY.len() {
        Some(target)
    } else {
        None
    }
}

/// Expand whole-line `#include "shared/<name>.wgsl"` directives recursively.
/// Built-in `shared/hash.wgsl` is always available; `extra_files` may supply
/// additional shared modules (e.g., from a Portable package).
pub fn expand_wgsl_includes(
    source: &str,
    stage_path: &str,
    extra_files: Option<&HashMap<String, String>>,
) -> Result<(String, Vec<String>), IncludeError> {
    let mut included: HashSet<String> = HashSet::new();

    fn expand_inner(
        current_path: &str,
        current_source: &str,
        stack: &mut Vec<String>,
        is_included: bool,
        included: &mut HashSet<String>,
        extra_files: Option<&HashMap<String, String>>,
    ) -> Result<String, IncludeError> {
        let mut output = String::with_capacity(current_source.len());
        for line in scan_physical_lines(current_source) {
            if !line.active.trim().is_empty() {
                if is_included
                    && (starts_with_keyword_directive(&line.active, "enable")
                        || starts_with_keyword_directive(&line.active, "requires"))
                {
                    return Err(IncludeError {
                        code: "forbidden-include-directive",
                        path: current_path.to_string(),
                        message: format!(
                            "{}:{}: included WGSL files may not contain enable/requires directives",
                            current_path, line.line_number
                        ),
                    });
                }
                if starts_with_keyword_directive(&line.active, "#include") {
                    let Some(target) = parse_exact_include_line(line.body) else {
                        return Err(IncludeError {
                            code: "invalid-include",
                            path: current_path.to_string(),
                            message: format!(
                                "{}:{}: malformed #include directive; expected whole-line #include \"shared/<name>.wgsl\"",
                                current_path, line.line_number
                            ),
                        });
                    };
                    if normalize_include_path(target).as_deref() != Some(target)
                        || !target.starts_with(SHARED_DIRECTORY)
                    {
                        return Err(IncludeError {
                            code: "invalid-include-path",
                            path: current_path.to_string(),
                            message: format!(
                                "{}:{}: invalid include path {target:?}",
                                current_path, line.line_number
                            ),
                        });
                    }
                    if include_language_of(target) != Some("wgsl") {
                        return Err(IncludeError {
                            code: "include-language-mismatch",
                            path: current_path.to_string(),
                            message: format!(
                                "{}:{}: wgsl stage cannot include {target}",
                                current_path, line.line_number
                            ),
                        });
                    }
                    if stack.iter().any(|s| s == target) {
                        let mut chain = stack.clone();
                        chain.push(target.to_string());
                        return Err(IncludeError {
                            code: "include-cycle",
                            path: current_path.to_string(),
                            message: format!(
                                "{}:{}: include cycle detected ({})",
                                current_path,
                                line.line_number,
                                chain.join(" -> ")
                            ),
                        });
                    }
                    if !included.insert(target.to_string()) {
                        return Err(IncludeError {
                            code: "duplicate-include",
                            path: current_path.to_string(),
                            message: format!(
                                "{}:{}: {target} is included more than once",
                                current_path, line.line_number
                            ),
                        });
                    }
                    let dep_source = if let Some(found) = extra_files.and_then(|m| m.get(target)) {
                        found.as_str()
                    } else if target == "shared/hash.wgsl" {
                        SHARED_HASH_WGSL
                    } else {
                        return Err(IncludeError {
                            code: "missing-include",
                            path: current_path.to_string(),
                            message: format!(
                                "{}:{}: missing shared shader {target}",
                                current_path, line.line_number
                            ),
                        });
                    };
                    stack.push(target.to_string());
                    let expanded_dep =
                        expand_inner(target, dep_source, stack, true, included, extra_files)?;
                    stack.pop();
                    output.push_str(&expanded_dep);
                    if !expanded_dep.ends_with('\n') {
                        output.push_str(line.eol);
                    }
                    continue;
                }
            }
            output.push_str(line.body);
            output.push_str(line.eol);
        }
        Ok(output)
    }

    let mut stack = vec![stage_path.to_string()];
    let expanded = expand_inner(
        stage_path,
        source,
        &mut stack,
        false,
        &mut included,
        extra_files,
    )?;
    let mut reachable: Vec<String> = included.into_iter().collect();
    reachable.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    Ok((expanded, reachable))
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(data: &[u8]) -> String {
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let padded_len = (data.len() + 9).div_ceil(64) * 64;
    let mut buf = vec![0u8; padded_len];
    buf[..data.len()].copy_from_slice(data);
    buf[data.len()] = 0x80;
    buf[padded_len - 8..].copy_from_slice(&bit_len.to_be_bytes());

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut w = [0u32; 64];
    for chunk in buf.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

/// Deterministic `nm-include-v1\0` SHA-256 framing digest matching
/// `shaders/src/portable/includes.js` `computeStageIncludeDigest`.
pub fn compute_stage_include_digest(
    stage_path: &str,
    stage_bytes: &[u8],
    dependencies: &[(&str, &[u8])],
) -> String {
    let mut payload = Vec::new();
    payload.extend_from_slice(INCLUDE_DIGEST_DOMAIN);

    let mut push_frame = |bytes: &[u8]| {
        payload.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
        payload.extend_from_slice(bytes);
    };
    push_frame(stage_path.as_bytes());
    push_frame(stage_bytes);

    let mut sorted: BTreeMap<&[u8], &[u8]> = BTreeMap::new();
    for (dep_path, dep_bytes) in dependencies {
        sorted.insert(dep_path.as_bytes(), dep_bytes);
    }
    for (dep_path, dep_bytes) in sorted {
        push_frame(dep_path);
        push_frame(dep_bytes);
    }
    sha256_hex(&payload)
}
