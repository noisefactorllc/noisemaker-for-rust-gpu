//! Bit-exact 32-bit unsigned integer hash, random, and lattice helpers matching
//! `shared/hash.wgsl` and `shared/hash.glsl`.

/// Embedded WGSL source for `shared/hash.wgsl`.
pub const SHARED_HASH_WGSL: &str = include_str!("shared_hash.wgsl");

#[inline]
pub fn nm_hash_u32(u: u32) -> u32 {
    let state = u.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
pub fn nm_hash_uvec2(v: [u32; 2]) -> u32 {
    nm_hash_u32(v[0] ^ nm_hash_u32(v[1]))
}

#[inline]
pub fn nm_hash_uvec3(v: [u32; 3]) -> u32 {
    nm_hash_u32(v[0] ^ nm_hash_u32(v[1] ^ nm_hash_u32(v[2])))
}

#[inline]
pub fn nm_hash_uvec4(v: [u32; 4]) -> u32 {
    nm_hash_u32(v[0] ^ nm_hash_u32(v[1] ^ nm_hash_u32(v[2] ^ nm_hash_u32(v[3]))))
}

#[inline]
pub fn nm_pcg3d(v_in: [u32; 3]) -> [u32; 3] {
    let mut v = [
        v_in[0].wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
        v_in[1].wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
        v_in[2].wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
    ];
    v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[2]));
    v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
    v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
    v[0] ^= v[0] >> 16;
    v[1] ^= v[1] >> 16;
    v[2] ^= v[2] >> 16;
    v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[2]));
    v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
    v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
    v
}

#[inline]
pub fn nm_hash_to_unorm(h: u32) -> f32 {
    ((h >> 8) as f32) * (1.0_f32 / 16_777_216.0_f32)
}

#[inline]
pub fn nm_seed_u32(seed: i32) -> u32 {
    seed as u32
}

#[inline]
pub fn nm_rand_u32(seed: u32, index: u32) -> u32 {
    nm_hash_uvec2([seed, index])
}

#[inline]
pub fn nm_rand_f32(seed: u32, index: u32) -> f32 {
    nm_hash_to_unorm(nm_rand_u32(seed, index))
}

#[inline]
pub fn nm_lattice_i32(x: f32) -> i32 {
    x.floor() as i32
}

#[inline]
pub fn nm_lattice_ivec2(p: [f32; 2]) -> [i32; 2] {
    [nm_lattice_i32(p[0]), nm_lattice_i32(p[1])]
}

#[inline]
pub fn nm_lattice_ivec3(p: [f32; 3]) -> [i32; 3] {
    [
        nm_lattice_i32(p[0]),
        nm_lattice_i32(p[1]),
        nm_lattice_i32(p[2]),
    ]
}

#[inline]
pub fn nm_cell_hash2(cell: [i32; 2], seed: u32) -> u32 {
    nm_hash_uvec3([cell[0] as u32, cell[1] as u32, seed])
}

#[inline]
pub fn nm_cell_hash3(cell: [i32; 3], seed: u32) -> u32 {
    nm_hash_uvec4([cell[0] as u32, cell[1] as u32, cell[2] as u32, seed])
}
