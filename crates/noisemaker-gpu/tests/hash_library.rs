use std::collections::HashMap;

use noisemaker_gpu::hash::{
    SHARED_HASH_WGSL, nm_cell_hash2, nm_cell_hash3, nm_hash_to_unorm, nm_hash_u32, nm_hash_uvec2,
    nm_hash_uvec3, nm_hash_uvec4, nm_lattice_i32, nm_lattice_ivec2, nm_lattice_ivec3, nm_pcg3d,
    nm_rand_f32, nm_rand_u32, nm_seed_u32,
};
use noisemaker_gpu::includes::{
    compute_stage_include_digest, expand_wgsl_includes, validate_declared_includes,
};

#[test]
fn hash_helpers_match_tracked_bitexact_fixture_vectors() {
    let raw = include_str!("fixtures/hash_bitexact.json");
    let data: serde_json::Value = serde_json::from_str(raw).expect("valid json fixture");
    assert_eq!(data["schemaVersion"].as_u64(), Some(1));

    for entry in data["hash_u32"].as_array().unwrap() {
        let input = entry["input"].as_u64().unwrap() as u32;
        let expected = entry["output"].as_u64().unwrap() as u32;
        let unorm = entry["unorm"].as_f64().unwrap() as f32;
        let got = nm_hash_u32(input);
        assert_eq!(got, expected);
        assert_eq!(nm_hash_to_unorm(got).to_bits(), unorm.to_bits());
    }

    for entry in data["hash_uvec2"].as_array().unwrap() {
        let arr = entry["input"].as_array().unwrap();
        let v = [
            arr[0].as_u64().unwrap() as u32,
            arr[1].as_u64().unwrap() as u32,
        ];
        assert_eq!(nm_hash_uvec2(v), entry["output"].as_u64().unwrap() as u32);
    }

    for entry in data["hash_uvec3"].as_array().unwrap() {
        let arr = entry["input"].as_array().unwrap();
        let v = [
            arr[0].as_u64().unwrap() as u32,
            arr[1].as_u64().unwrap() as u32,
            arr[2].as_u64().unwrap() as u32,
        ];
        assert_eq!(nm_hash_uvec3(v), entry["output"].as_u64().unwrap() as u32);
    }

    for entry in data["hash_uvec4"].as_array().unwrap() {
        let arr = entry["input"].as_array().unwrap();
        let v = [
            arr[0].as_u64().unwrap() as u32,
            arr[1].as_u64().unwrap() as u32,
            arr[2].as_u64().unwrap() as u32,
            arr[3].as_u64().unwrap() as u32,
        ];
        assert_eq!(nm_hash_uvec4(v), entry["output"].as_u64().unwrap() as u32);
    }

    for entry in data["pcg3d"].as_array().unwrap() {
        let arr = entry["input"].as_array().unwrap();
        let exp = entry["output"].as_array().unwrap();
        let v = [
            arr[0].as_u64().unwrap() as u32,
            arr[1].as_u64().unwrap() as u32,
            arr[2].as_u64().unwrap() as u32,
        ];
        let out = [
            exp[0].as_u64().unwrap() as u32,
            exp[1].as_u64().unwrap() as u32,
            exp[2].as_u64().unwrap() as u32,
        ];
        assert_eq!(nm_pcg3d(v), out);
    }

    for entry in data["cell_hash2"].as_array().unwrap() {
        let arr = entry["cell"].as_array().unwrap();
        let cell = [
            arr[0].as_i64().unwrap() as i32,
            arr[1].as_i64().unwrap() as i32,
        ];
        let seed = entry["seed"].as_u64().unwrap() as u32;
        assert_eq!(
            nm_cell_hash2(cell, seed),
            entry["output"].as_u64().unwrap() as u32
        );
    }

    for entry in data["cell_hash3"].as_array().unwrap() {
        let arr = entry["cell"].as_array().unwrap();
        let cell = [
            arr[0].as_i64().unwrap() as i32,
            arr[1].as_i64().unwrap() as i32,
            arr[2].as_i64().unwrap() as i32,
        ];
        let seed = entry["seed"].as_u64().unwrap() as u32;
        assert_eq!(
            nm_cell_hash3(cell, seed),
            entry["output"].as_u64().unwrap() as u32
        );
    }

    for entry in data["lattice_floor2"].as_array().unwrap() {
        let coord = entry["coord"].as_array().unwrap();
        let exp_cell = entry["cell"].as_array().unwrap();
        let p = [
            coord[0].as_f64().unwrap() as f32,
            coord[1].as_f64().unwrap() as f32,
        ];
        let cell = nm_lattice_ivec2(p);
        assert_eq!(
            cell,
            [
                exp_cell[0].as_i64().unwrap() as i32,
                exp_cell[1].as_i64().unwrap() as i32
            ]
        );
        let seed = entry["seed"].as_u64().unwrap() as u32;
        assert_eq!(
            nm_cell_hash2(cell, seed),
            entry["output"].as_u64().unwrap() as u32
        );
    }

    for entry in data["seed_u32"].as_array().unwrap() {
        let input = entry["input"].as_i64().unwrap() as i32;
        assert_eq!(nm_seed_u32(input), entry["output"].as_u64().unwrap() as u32);
    }

    for entry in data["rand_u32"].as_array().unwrap() {
        let seed = entry["seed"].as_u64().unwrap() as u32;
        let index = entry["index"].as_u64().unwrap() as u32;
        assert_eq!(
            nm_rand_u32(seed, index),
            entry["output"].as_u64().unwrap() as u32
        );
    }

    for entry in data["rand_f32"].as_array().unwrap() {
        let seed = entry["seed"].as_u64().unwrap() as u32;
        let index = entry["index"].as_u64().unwrap() as u32;
        let bits = entry["f32_bits"].as_u64().unwrap() as u32;
        assert_eq!(nm_rand_f32(seed, index).to_bits(), bits);
    }

    for entry in data["lattice_i32"].as_array().unwrap() {
        let x = entry["input"].as_f64().unwrap() as f32;
        let got = nm_lattice_i32(x);
        assert_eq!(got, entry["output"].as_i64().unwrap() as i32);
        assert_eq!(got as u32, entry["u32_bits"].as_u64().unwrap() as u32);
    }

    for entry in data["lattice_ivec3"].as_array().unwrap() {
        let coord = entry["coord"].as_array().unwrap();
        let exp_cell = entry["cell"].as_array().unwrap();
        let p = [
            coord[0].as_f64().unwrap() as f32,
            coord[1].as_f64().unwrap() as f32,
            coord[2].as_f64().unwrap() as f32,
        ];
        let cell = nm_lattice_ivec3(p);
        assert_eq!(
            cell,
            [
                exp_cell[0].as_i64().unwrap() as i32,
                exp_cell[1].as_i64().unwrap() as i32,
                exp_cell[2].as_i64().unwrap() as i32,
            ]
        );
        let seed = entry["seed"].as_u64().unwrap() as u32;
        assert_eq!(
            nm_cell_hash3(cell, seed),
            entry["output"].as_u64().unwrap() as u32
        );
    }
}

#[test]
fn wgsl_shared_include_expands_and_fails_closed_on_invalid_cases() {
    let source = "#include \"shared/hash.wgsl\"\n@fragment fn main() -> @location(0) vec4<f32> {\n    let h = nm_hash_u32(42u);\n    return vec4<f32>(nm_hash_to_unorm(h), 0.0, 0.0, 1.0);\n}\n";
    let (expanded, reachable) = expand_wgsl_includes(source, "wgsl/main.wgsl", None).unwrap();
    assert_eq!(reachable, vec!["shared/hash.wgsl".to_string()]);
    assert!(expanded.contains("fn nm_hash_u32(u: u32) -> u32"));
    assert!(!expanded.contains("#include \"shared/hash.wgsl\""));

    // Commented includes are ignored verbatim.
    let commented = "// #include \"shared/missing.wgsl\"\n/* #include \"shared/missing.wgsl\" */\nfn main() {}\n";
    let (same, empty) = expand_wgsl_includes(commented, "wgsl/main.wgsl", None).unwrap();
    assert!(empty.is_empty());
    assert_eq!(same, commented);

    // Malformed, traversal, language mismatch, trailing comment, missing, duplicate, cycle, forbidden enable/requires.
    for bad in [
        "#include <shared/hash.wgsl>\n",
        "#include \"other/hash.wgsl\"\n",
        "#include \"shared/../hash.wgsl\"\n",
        "#include \"shared/hash.glsl\"\n",
        "#include \"shared/missing.wgsl\"\n",
        "#include \"shared/hash.wgsl\" // trailing\n",
        "#include \"shared/hash.wgsl\"\n#include \"shared/hash.wgsl\"\n",
    ] {
        assert!(
            expand_wgsl_includes(bad, "wgsl/main.wgsl", None).is_err(),
            "expected error for {bad:?}"
        );
    }

    let mut cycle_files = HashMap::new();
    cycle_files.insert(
        "shared/a.wgsl".to_string(),
        "#include \"shared/b.wgsl\"\n".to_string(),
    );
    cycle_files.insert(
        "shared/b.wgsl".to_string(),
        "#include \"shared/a.wgsl\"\n".to_string(),
    );
    let err = expand_wgsl_includes(
        "#include \"shared/a.wgsl\"\n",
        "wgsl/main.wgsl",
        Some(&cycle_files),
    )
    .unwrap_err();
    assert_eq!(err.code, "include-cycle");

    let mut forbidden_files = HashMap::new();
    forbidden_files.insert(
        "shared/bad.wgsl".to_string(),
        "enable f16;\nfn f() {}\n".to_string(),
    );
    let err = expand_wgsl_includes(
        "#include \"shared/bad.wgsl\"\n",
        "wgsl/main.wgsl",
        Some(&forbidden_files),
    )
    .unwrap_err();
    assert_eq!(err.code, "forbidden-include-directive");
}

#[test]
fn validate_declared_includes_and_stage_digest_framing() {
    let ok =
        validate_declared_includes(&["shared/a.wgsl".to_string(), "shared/hash.wgsl".to_string()])
            .unwrap();
    assert_eq!(ok.len(), 2);

    for bad in [
        vec!["shared/hash.wgsl".to_string(), "shared/a.wgsl".to_string()],
        vec![
            "shared/hash.wgsl".to_string(),
            "shared/hash.wgsl".to_string(),
        ],
        vec![
            "shared/Hash.wgsl".to_string(),
            "shared/hash.wgsl".to_string(),
        ],
        vec!["../shared/hash.wgsl".to_string()],
        vec!["shared/hash.txt".to_string()],
    ] {
        assert!(validate_declared_includes(&bad).is_err());
    }

    let d1 = compute_stage_include_digest(
        "wgsl/main.wgsl",
        b"fn main() {}\n",
        &[("shared/hash.wgsl", SHARED_HASH_WGSL.as_bytes())],
    );
    let d2 = compute_stage_include_digest(
        "wgsl/main.wgsl",
        b"fn main() {}\n",
        &[("shared/hash.wgsl", SHARED_HASH_WGSL.as_bytes())],
    );
    assert_eq!(d1.len(), 64);
    assert_eq!(d1, d2);
    let d3 = compute_stage_include_digest(
        "wgsl/main.wgsl",
        b"fn main() { }\n",
        &[("shared/hash.wgsl", SHARED_HASH_WGSL.as_bytes())],
    );
    assert_ne!(d1, d3);
}
