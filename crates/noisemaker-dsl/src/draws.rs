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

    /// Deterministic xorshift so the sweeps below need no extra dependency.
    fn xs(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    #[test]
    fn hash_vectors_cover_utf8_bytes() {
        assert_eq!(fnv1a32("a"), 0xE40C_292C);
        assert_eq!(fnv1a32("b"), 0xE70C_2DE5);
        assert_eq!(fnv1a32("foobar"), 0xBF9C_F968);
        assert_eq!(fnv1a32("\0"), 0x050C_5D1F);
        // Hashing encoded bytes keeps distinct spellings of one glyph apart.
        assert_eq!(fnv1a32("é"), 0x1E9D_E8C1);
        assert_eq!(fnv1a32("e\u{301}"), 0xFA9B_C71F);
        assert_ne!(fnv1a32("é"), fnv1a32("e\u{301}"));
        assert_eq!(mix32(0), 0x6462_5032);
        assert_eq!(mix32(1), 0x5E2D_1772);
        assert_eq!(mix32(u32::MAX), 0xEB72_1C8A);
    }

    #[test]
    fn mix32_is_injective_over_a_sampled_domain() {
        let mut seen = std::collections::HashSet::with_capacity(8_192);
        for x in 0..8_192u32 {
            assert!(seen.insert(mix32(x)), "mix32 collapsed on {x}");
        }
    }

    #[test]
    fn draw_u32_depends_on_seed_and_key() {
        assert_eq!(draw_u32(0, ""), 2_779_332_430);
        assert_eq!(draw_u32(1, "seed"), 3_645_412_393);
        assert_eq!(draw_u32(5, "synth.noise/seed/inherit"), 724_964_060);
        assert_eq!(
            draw_u32(5, "synth.noise@noise_1/seed/inherit"),
            2_245_215_583
        );
        assert_ne!(draw_u32(5, "a"), draw_u32(6, "a"));
        assert_ne!(draw_u32(5, "a"), draw_u32(5, "b"));
    }

    #[test]
    fn rand_int_from_hits_both_endpoints() {
        assert_eq!(rand_int_from(0, 1, 100), 1);
        assert_eq!(rand_int_from(u32::MAX, 1, 100), 96);
        assert_eq!(rand_int_from(1_000, 1, 100), 1);
        assert_eq!(rand_int_from(0, 0, 4_294_967_295), 0);
        assert_eq!(rand_int_from(u32::MAX, 0, 4_294_967_295), 4_294_967_295);
        // A single-value span must not divide by zero or drift off that value.
        assert_eq!(rand_int_from(0, 4, 4), 4);
        assert_eq!(rand_int_from(u32::MAX, 4, 4), 4);
        assert_eq!(rand_int_from(u32::MAX, -7, -7), -7);
    }

    #[test]
    fn rand_int_from_swaps_bounds_without_moving_the_draw() {
        let mut state = 0x2545_F491;
        for _ in 0..512 {
            let u = xs(&mut state);
            let a = (u % 2_001) as i64 - 1_000;
            let b = (u >> 16) as i64 % 2_001 - 1_000;
            assert_eq!(
                rand_int_from(u, a, b),
                rand_int_from(u, b, a),
                "for draw {u}"
            );
        }
    }

    #[test]
    fn rand_int_from_covers_small_ranges_completely() {
        let mut hits = std::collections::BTreeSet::new();
        for u in 0..4_096u32 {
            hits.insert(rand_int_from(u, 1, 100));
        }
        assert_eq!(hits.len(), 100);
        assert_eq!(hits.first(), Some(&1));
        assert_eq!(hits.last(), Some(&100));
    }

    #[test]
    fn rand_int_from_survives_wide_i64_spans() {
        // A 2^64-wide span needs range arithmetic wider than 32 bits.
        assert_eq!(rand_int_from(0, i64::MIN, i64::MAX), i64::MIN);
        assert_eq!(
            rand_int_from(u32::MAX, i64::MIN, i64::MAX),
            i64::MIN + i64::from(u32::MAX)
        );
        let mut state = 0x9E37_79B9;
        for _ in 0..256 {
            let u = xs(&mut state);
            let lo = i64::from(u as i32);
            let hi = i64::from((u >> 16) as u16) * 1_000_003;
            let v = rand_int_from(u, lo, hi);
            assert!(
                (lo.min(hi)..=lo.max(hi)).contains(&v),
                "{v} escaped {lo}..={hi}"
            );
        }
    }

    #[test]
    fn rand_from_keeps_bounds_and_span() {
        assert_eq!(rand_from(0, 1.5, 2.5), 1.5);
        // Ordering is left to the caller, so a zero draw reports the first bound.
        assert_eq!(rand_from(0, 2.5, 1.5), 2.5);
        assert_eq!(rand_from(u32::MAX, 7.5, 7.5), 7.5);
        // Only the top 24 bits are consumed, so the far bound stays unreached.
        assert_eq!(rand_from(u32::MAX, 0.0, 1.0), 0.999_999_940_395_355_2);
        assert_eq!(rand_from(u32::MAX, 1.0, 2.0), 1.999_999_940_395_355_2);
        assert_eq!(
            rand_from(0x1234_5600, 1.0, 2.0),
            rand_from(0x1234_56FF, 1.0, 2.0)
        );
    }

    #[test]
    fn rand_from_spans_adjacent_and_full_width_bounds() {
        let next = 1.0f64.next_up();
        assert_eq!(rand_from(u32::MAX, 1.0, next), next);
        let wide = rand_from(u32::MAX, f64::MIN, f64::MAX);
        assert!(wide.is_finite(), "full-width span produced {wide}");
        let mut state = 0x1234_5678;
        for _ in 0..2_000 {
            let lo = f64::from(xs(&mut state) as i32) / 64.0;
            let hi = lo + f64::from((xs(&mut state) >> 8) as u16);
            let u = xs(&mut state);
            let v = rand_from(u, lo, hi);
            assert!(
                (lo..=hi).contains(&v),
                "{v} escaped {lo}..={hi} for draw {u}"
            );
        }
    }

    #[test]
    fn chance_from_respects_probability_edges() {
        assert!(!chance_from(u32::MAX, 0.0));
        assert!(chance_from(0, 1.0));
        assert!(chance_from(u32::MAX, 1.0));
        // The cut lands on floor(p * 2^32).
        assert!(chance_from(2_147_483_647, 0.5));
        assert!(!chance_from(2_147_483_648, 0.5));
        assert!(chance_from(1_073_741_823, 0.25));
        assert!(!chance_from(1_073_741_824, 0.25));
        // A probability below one draw step never fires.
        assert!(!chance_from(u32::MAX, 1e-12));
    }

    #[test]
    fn chance_from_is_monotone_in_the_draw() {
        for p in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0] {
            let mut missed = false;
            for u in 0..4_096u32 {
                let hit = chance_from(u, p);
                assert!(!(missed && hit), "p={p} fired again at draw {u}");
                missed |= !hit;
            }
        }
    }

    #[test]
    fn rand_color_from_lands_on_the_8_bit_grid() {
        assert_eq!(
            rand_color_from(1_234, Some(0.42), Some(0.6), Some(0.9)),
            [
                0.360_784_313_725_490_2,
                0.901_960_784_313_725_5,
                0.639_215_686_274_509_8,
                1.0
            ]
        );
        let mut state = 0xDEAD_BEEF;
        for _ in 0..2_000 {
            let rgba = rand_color_from(xs(&mut state), None, None, None);
            assert_eq!(rgba[3], 1.0);
            for channel in &rgba[..3] {
                assert!(
                    (0.0..=1.0).contains(channel),
                    "{channel} outside the channel range"
                );
                let steps = channel * 255.0;
                assert_eq!(
                    steps.round() / 255.0,
                    *channel,
                    "{channel} is not on the grid"
                );
            }
        }
    }

    #[test]
    fn rand_color_from_honours_overrides_and_hue_wrap() {
        // Zero saturation collapses to a grey at the requested value level.
        assert_eq!(
            rand_color_from(3, Some(0.5), Some(0.0), Some(1.0)),
            [1.0; 4]
        );
        let grey = rand_color_from(9, Some(0.3), Some(0.0), Some(0.4));
        assert_eq!(&grey[..3], &[0.4, 0.4, 0.4]);
        // Hue is read modulo a full turn.
        let base = rand_color_from(77, Some(0.2), Some(0.5), Some(0.8));
        assert_eq!(base, rand_color_from(77, Some(1.2), Some(0.5), Some(0.8)));
        assert_eq!(base, rand_color_from(77, Some(-2.8), Some(0.5), Some(0.8)));
        // A supplied component wins over the derived one.
        assert_ne!(
            rand_color_from(7, None, None, None),
            rand_color_from(7, Some(0.123), None, None)
        );
        assert_eq!(
            rand_color_from(7, None, None, None),
            rand_color_from(7, None, None, None)
        );
    }

    #[test]
    fn random_function_names_match_whole_identifiers() {
        for name in ["rand", "randInt", "pick", "chance", "randColor", "choices"] {
            assert!(is_random_function(name), "{name} must count as a draw");
        }
        for name in [
            "", "Rand", "randint", "randInt2", "chance2", "pickOne", " rand", "rand ",
        ] {
            assert!(!is_random_function(name), "{name} must not count as a draw");
        }
    }
}
