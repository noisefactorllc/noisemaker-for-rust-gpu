//! Generates the static catalog tables from `catalog/` (written by
//! tools/convert-effects.mjs) and the pinned 1.x compatibility releases from
//! `legacy_catalog/`. Effects are listed in namespace/effect order and WGSL
//! programs in file-name order, the order the converter writes them.
//!
//! Identical UTF-8 files shared across the rolling catalog and pinned legacy
//! releases are deduplicated into single `include_str!` statics so each pinned
//! release tree stays self-contained on disk while avoiding duplicate binary
//! payloads.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn sorted_entries(dir: &Path) -> Vec<PathBuf> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    entries
}

fn literal(path: &Path) -> String {
    format!("{:?}", path.to_str().expect("catalog paths are UTF-8"))
}

struct StringPool {
    by_bytes: BTreeMap<Vec<u8>, String>,
    decls: Vec<(String, PathBuf)>,
}

impl StringPool {
    fn new() -> Self {
        Self {
            by_bytes: BTreeMap::new(),
            decls: Vec::new(),
        }
    }

    fn intern(&mut self, path: &Path) -> String {
        let bytes =
            std::fs::read(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        if let Some(ident) = self.by_bytes.get(&bytes) {
            return ident.clone();
        }
        let ident = format!("BLOB_{}", self.decls.len());
        self.by_bytes.insert(bytes, ident.clone());
        self.decls.push((ident.clone(), path.to_path_buf()));
        ident
    }

    fn write_decls(&self, out: &mut String) {
        for (ident, path) in &self.decls {
            writeln!(
                out,
                "static {ident}: &str = include_str!({});",
                literal(path)
            )
            .unwrap();
        }
    }
}

fn emit_effects_slice(root: &Path, static_name: &str, pool: &mut StringPool, out: &mut String) {
    println!("cargo:rerun-if-changed={}", root.display());
    writeln!(out, "pub static {static_name}: &[EffectSource] = &[").unwrap();
    for ns_dir in sorted_entries(root).into_iter().filter(|p| p.is_dir()) {
        let namespace = ns_dir.file_name().unwrap().to_str().unwrap().to_owned();
        if namespace == "share" {
            continue;
        }
        println!("cargo:rerun-if-changed={}", ns_dir.display());
        for effect_dir in sorted_entries(&ns_dir).into_iter().filter(|p| p.is_dir()) {
            let name = effect_dir.file_name().unwrap().to_str().unwrap().to_owned();
            let def = effect_dir.join("definition.json");
            if !def.exists() {
                continue;
            }
            println!("cargo:rerun-if-changed={}", effect_dir.display());
            let def_ident = pool.intern(&def);
            writeln!(out, "    EffectSource {{").unwrap();
            writeln!(out, "        namespace: {namespace:?},").unwrap();
            writeln!(out, "        name: {name:?},").unwrap();
            writeln!(out, "        definition_json: {def_ident},").unwrap();
            writeln!(out, "        wgsl: &[").unwrap();
            let wgsl_dir = effect_dir.join("wgsl");
            if wgsl_dir.is_dir() {
                println!("cargo:rerun-if-changed={}", wgsl_dir.display());
                for file in sorted_entries(&wgsl_dir) {
                    if file.extension().and_then(|e| e.to_str()) != Some("wgsl") {
                        continue;
                    }
                    let program = file.file_stem().unwrap().to_str().unwrap();
                    let wgsl_ident = pool.intern(&file);
                    writeln!(out, "            ({program:?}, {wgsl_ident}),").unwrap();
                }
            }
            writeln!(out, "        ],").unwrap();
            writeln!(out, "    }},").unwrap();
        }
    }
    writeln!(out, "];").unwrap();
}

// Minimal JSON parser for `legacy_catalog/manifest.json` (zero build-deps).
#[derive(Debug)]
enum MiniJson {
    Str(String),
    Obj(BTreeMap<String, MiniJson>),
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) {
        self.skip_ws();
        assert_eq!(
            self.bytes.get(self.pos).copied(),
            Some(ch),
            "expected '{}' at byte {}",
            ch as char,
            self.pos
        );
        self.pos += 1;
    }

    fn parse_string(&mut self) -> String {
        self.expect(b'"');
        let mut s = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return s,
                b'\\' => {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        other => panic!("unsupported JSON escape \\{}", other as char),
                    }
                }
                other => s.push(other as char),
            }
        }
        panic!("unterminated JSON string");
    }

    fn parse_value(&mut self) -> MiniJson {
        match self.peek() {
            Some(b'"') => MiniJson::Str(self.parse_string()),
            Some(b'{') => {
                self.expect(b'{');
                let mut map = BTreeMap::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return MiniJson::Obj(map);
                }
                loop {
                    let key = self.parse_string();
                    self.expect(b':');
                    let val = self.parse_value();
                    map.insert(key, val);
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            break;
                        }
                        other => panic!("unexpected JSON byte {other:?}"),
                    }
                }
                MiniJson::Obj(map)
            }
            other => panic!("unexpected JSON token {other:?}"),
        }
    }
}

impl MiniJson {
    fn as_str(&self) -> &str {
        match self {
            MiniJson::Str(s) => s,
            _ => panic!("expected JSON string"),
        }
    }

    fn as_obj(&self) -> &BTreeMap<String, MiniJson> {
        match self {
            MiniJson::Obj(m) => m,
            _ => panic!("expected JSON object"),
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest_dir.join("catalog");
    let legacy_root = manifest_dir.join("legacy_catalog");

    let mut pool = StringPool::new();
    let mut body = String::new();

    emit_effects_slice(&root, "EFFECTS", &mut pool, &mut body);

    writeln!(body, "pub static SHARE_FILES: &[(&str, &[u8])] = &[").unwrap();
    let share = root.join("share");
    let mut stack = vec![share.clone()];
    let mut files = Vec::new();
    while let Some(dir) = stack.pop() {
        if !dir.is_dir() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", dir.display());
        for entry in sorted_entries(&dir) {
            if entry.is_dir() {
                stack.push(entry);
            } else {
                files.push(entry);
            }
        }
    }
    files.sort();
    for file in files {
        let rel = file
            .strip_prefix(&root)
            .unwrap()
            .to_str()
            .unwrap()
            .replace('\\', "/");
        writeln!(body, "    ({rel:?}, include_bytes!({})),", literal(&file)).unwrap();
    }
    writeln!(body, "];").unwrap();

    let catalog_manifest_ident = pool.intern(&root.join("manifest.json"));
    writeln!(
        body,
        "pub static MANIFEST_JSON: &str = {catalog_manifest_ident};"
    )
    .unwrap();

    // Pinned 1.x legacy releases (`legacy_catalog/manifest.json`).
    let legacy_manifest_path = legacy_root.join("manifest.json");
    println!("cargo:rerun-if-changed={}", legacy_root.display());
    println!("cargo:rerun-if-changed={}", legacy_manifest_path.display());
    let legacy_manifest_ident = pool.intern(&legacy_manifest_path);
    writeln!(
        body,
        "pub static LEGACY_MANIFEST_JSON: &str = {legacy_manifest_ident};"
    )
    .unwrap();

    let legacy_manifest_text = std::fs::read_to_string(&legacy_manifest_path)
        .unwrap_or_else(|e| panic!("reading {}: {e}", legacy_manifest_path.display()));
    let mut cursor = JsonCursor {
        bytes: legacy_manifest_text.as_bytes(),
        pos: 0,
    };
    let parsed = cursor.parse_value();
    let top = parsed.as_obj();

    writeln!(body, "pub static LEGACY_LINES: &[(&str, &str)] = &[").unwrap();
    for (line, target) in top.get("lines").expect("manifest lines").as_obj() {
        writeln!(body, "    ({line:?}, {:?}),", target.as_str()).unwrap();
    }
    writeln!(body, "];").unwrap();

    let releases = top.get("releases").expect("manifest releases").as_obj();
    let mut release_entries = Vec::new();
    for (idx, (version, meta)) in releases.iter().enumerate() {
        let meta_obj = meta.as_obj();
        let rel_path = meta_obj.get("path").expect("release path").as_str();
        let nm_commit = meta_obj
            .get("noisemakerCommit")
            .expect("noisemakerCommit")
            .as_str();
        let port_commit = meta_obj.get("portCommit").expect("portCommit").as_str();
        let rel_dir = legacy_root.join(rel_path);
        let static_name = format!("LEGACY_EFFECTS_{idx}");
        emit_effects_slice(&rel_dir, &static_name, &mut pool, &mut body);
        let rel_manifest_ident = pool.intern(&rel_dir.join("manifest.json"));
        release_entries.push((
            version.clone(),
            nm_commit.to_owned(),
            port_commit.to_owned(),
            rel_manifest_ident,
            static_name,
        ));
    }

    writeln!(body, "pub static LEGACY_RELEASES: &[LegacyRelease] = &[").unwrap();
    for (version, nm_commit, port_commit, rel_manifest_ident, static_name) in release_entries {
        writeln!(body, "    LegacyRelease {{").unwrap();
        writeln!(body, "        version: {version:?},").unwrap();
        writeln!(body, "        noisemaker_commit: {nm_commit:?},").unwrap();
        writeln!(body, "        port_commit: {port_commit:?},").unwrap();
        writeln!(body, "        manifest_json: {rel_manifest_ident},").unwrap();
        writeln!(body, "        effects: {static_name},").unwrap();
        writeln!(body, "    }},").unwrap();
    }
    writeln!(body, "];").unwrap();

    let mut out = String::new();
    pool.write_decls(&mut out);
    out.push_str(&body);

    let dest = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("catalog.rs");
    std::fs::write(dest, out).unwrap();
}
