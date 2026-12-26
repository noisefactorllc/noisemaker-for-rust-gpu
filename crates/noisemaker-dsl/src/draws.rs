//! Seeded draws for the language's random constructs (`lang/draws.js`).
//!
//! A draw is a function of a uint32 seed and a UTF-8 key. Every hash and draw
//! uses 32-bit unsigned arithmetic matching `shaders/src/lang/draws.js` and
//! `shaders/tests/fixtures/seeded-draws.json`.

/// Splitmix32-style finalizer, a bijection on `u32`.
#[inline]
pub fn mix32(x: u32) -> u32 {
    let mut z = x.wrapping_add(0x9E37_79B9);
    z = (z ^ (z >> 16)).wrapping_mul(0x21F0_AAAD);
    z = (z ^ (z >> 15)).wrapping_mul(0x735A_2D97);
    z ^ (z >> 15)
}

/// 32-bit FNV-1a over the UTF-8 bytes of `text`.
#[inline]
pub fn fnv1a32(text: &str) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &byte in text.as_bytes() {
        h ^= u32::from(byte);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// The uint32 draw for a seed and key.
#[inline]
pub fn draw_u32(seed: u32, key: &str) -> u32 {
    mix32(mix32(seed) ^ fnv1a32(key))
}

/// Inclusive integer draw in `[min, max]`, ordering swapped bounds.
///
/// Uses `i128` for the range so a full `i32` span (`2^32`) never wraps,
/// matching the exact binary64 arithmetic of `randIntFrom` in `lang/draws.js`.
#[inline]
pub fn rand_int_from(u: u32, min: i64, max: i64) -> i64 {
    let (lo, hi) = if max < min { (max, min) } else { (min, max) };
    let range = i128::from(hi) - i128::from(lo) + 1;
    (i128::from(lo) + (i128::from(u) % range)) as i64
}

pub(crate) fn is_random_function(name: &str) -> bool {
    matches!(
        name,
        "rand" | "randInt" | "pick" | "chance" | "randColor" | "choices"
    )
}

pub(crate) fn rand_from(draw: u32, min: f64, max: f64) -> f64 {
    let fraction = f64::from(draw >> 8) / 16_777_216.0;
    let span = max - min;
    if span.is_finite() {
        min + fraction * span
    } else {
        min * (1.0 - fraction) + max * fraction
    }
}

pub(crate) fn chance_from(draw: u32, probability: f64) -> bool {
    f64::from(draw) < (probability * 4_294_967_296.0).floor()
}

pub(crate) fn rand_color_from(
    draw: u32,
    h: Option<f64>,
    s: Option<f64>,
    v: Option<f64>,
) -> [f64; 4] {
    let component = |name| rand_from(mix32(draw ^ fnv1a32(name)), 0.0, 1.0);
    let h = h.unwrap_or_else(|| component("h"));
    let s = s.unwrap_or_else(|| component("s"));
    let v = v.unwrap_or_else(|| component("v"));
    let channel = |n: f64| {
        let mut k = n + 6.0 * (h - h.floor());
        if k >= 6.0 {
            k -= 6.0;
        }
        let value = v - (v * s) * k.min(4.0 - k).clamp(0.0, 1.0);
        (255.0 * value + 0.5).floor().clamp(0.0, 255.0) / 255.0
    };
    [channel(5.0), channel(3.0), channel(1.0), 1.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_reference_vectors() {
        assert_eq!(fnv1a32(""), 0x811C_9DC5);
        assert_eq!(fnv1a32("pin"), 0x6F41_0694);
        assert_eq!(
            rand_int_from(draw_u32(5, "synth.noise@noise_1/seed/inherit"), 1, 100),
            84
        );
        assert_eq!(
            rand_int_from(draw_u32(5, "synth.noise/seed/inherit"), 1, 100),
            61
        );
        // Swapped bounds and full int32 range.
        assert_eq!(rand_int_from(7, 10, 1), 8);
        assert_eq!(
            rand_int_from(u32::MAX, i64::from(i32::MIN), i64::from(i32::MAX)),
            i64::from(i32::MAX)
        );
    }
}
