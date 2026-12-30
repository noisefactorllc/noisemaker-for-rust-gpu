//! Port of `palettes.js`: the cosine palette collection
//! (`share/palettes.json`, <https://iquilezles.org/articles/palettes/>) and
//! `samplePalette`.
//!
//! `samplePalette` evaluates `Math.cos` as V8 does in Node
//! ([`crate::jsmath::js_cos`]), where the reference's own palette tests run,
//! so samples match the reference bit for bit (`parity/check_api.mjs` checks
//! every palette over a sweep of positions).

use std::sync::OnceLock;

use crate::error::JsError;
use crate::js::number_to_string;
use crate::jsmath::js_cos;
use crate::value::{Object, Value};

/// `Math.PI * 2`.
const TAU: f64 = std::f64::consts::PI * 2.0;

/// One cosine palette: `offset + amp * cos(2π (freq t + phase))` per channel,
/// and the color space its output is in (`mode`: `none`, `rgb`, `hsv`,
/// `oklab`).
#[derive(Debug, Clone, PartialEq)]
pub struct CosinePalette {
    pub mode: String,
    pub amp: [f64; 3],
    pub freq: [f64; 3],
    pub offset: [f64; 3],
    pub phase: [f64; 3],
}

/// `PALETTES`: the palette table (`share/palettes.json`), in file order, as
/// the reference's object (`{name: {mode, amp, freq, offset, phase}}`).
pub fn palettes() -> &'static Object {
    static PALETTES: OnceLock<Object> = OnceLock::new();
    PALETTES.get_or_init(|| {
        let text = noisemaker_effects::share_file("share/palettes.json")
            .expect("the catalog ships share/palettes.json");
        let text = std::str::from_utf8(text).expect("palettes.json is UTF-8");
        Value::from_json(text)
            .expect("palettes.json is valid JSON")
            .as_object()
            .cloned()
            .expect("palettes.json is an object")
    })
}

/// The palette names, in table order.
pub fn palette_names() -> Vec<&'static str> {
    palettes().keys().map(String::as_str).collect()
}

/// The palette `name` as a typed record, if the table has it.
pub fn palette(name: &str) -> Option<CosinePalette> {
    let p = palettes().get(name)?;
    let triple = |key: &str| -> [f64; 3] {
        let v = match p.get(key) {
            Value::Array(items) => items.as_slice(),
            _ => &[],
        };
        [0, 1, 2].map(|i| v.get(i).and_then(Value::as_f64).unwrap_or(f64::NAN))
    };
    Some(CosinePalette {
        mode: p.get("mode").as_str().unwrap_or_default().to_owned(),
        amp: triple("amp"),
        freq: triple("freq"),
        offset: triple("offset"),
        phase: triple("phase"),
    })
}

/// One channel of `samplePalette`, in the reference's evaluation order.
fn channel(offset: f64, amp: f64, freq: f64, phase: f64, t: f64) -> f64 {
    let angle = TAU * (freq * t * 0.875 + 0.0625 + phase);
    let angle = if angle.is_finite() {
        angle
    } else {
        let frequency = freq * 0.875;
        TAU * (frequency * (t % (1.0 / frequency)) + 0.0625 + phase)
    };
    offset + amp * js_cos(angle)
}

impl CosinePalette {
    /// The palette at position `t` (0..1), as `samplePalette` computes it.
    pub fn sample(&self, t: f64) -> [f64; 3] {
        [0, 1, 2].map(|i| channel(self.offset[i], self.amp[i], self.freq[i], self.phase[i], t))
    }
}

/// `samplePalette(name, t)`: the RGB (or the palette's color space) values of
/// palette `name` at a finite position `t`.
pub fn sample_palette(name: &str, t: f64) -> Result<[f64; 3], JsError> {
    let palette = palette(name).ok_or_else(|| JsError::error(format!("Unknown palette {name}")))?;
    if !t.is_finite() {
        return Err(JsError::range_error(format!(
            "Palette sample position t must be a finite number, got {}",
            number_to_string(t)
        )));
    }
    Ok(palette.sample(t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_samples() {
        // test/palettes.test.js, as Node prints the samples.
        assert_eq!(
            sample_palette("grayscale", 0.0).unwrap(),
            [0.9619397662556434; 3]
        );
        assert_eq!(
            sample_palette("hypercolor", 0.5).unwrap(),
            [0.0577177227653477, 0.20208660251050242, 0.32675983715483087]
        );
        assert!(
            sample_palette("bogus", 0.0)
                .unwrap_err()
                .to_string()
                .contains("Unknown palette bogus")
        );
        assert!(
            sample_palette("constructor", 0.0)
                .unwrap_err()
                .to_string()
                .contains("Unknown palette constructor")
        );
        assert_eq!(palette_names().len(), palettes().len());
    }

    #[test]
    fn table_invariants() {
        let names = palette_names();
        assert_eq!(names.len(), 56, "every row of share/palettes.json");
        assert_eq!(names[0], "none", "table order is file order");
        assert_eq!(names[names.len() - 1], "vintagePhoto");
        for (i, name) in names.iter().enumerate() {
            assert!(
                !names[..i].contains(name),
                "duplicate palette name {name} at {i}"
            );
            assert!(palette(name).is_some(), "untyped row {name}");
        }

        let mut rgb = 0;
        let mut hsv = Vec::new();
        let mut oklab = Vec::new();
        for name in &names {
            match palette(name).unwrap().mode.as_str() {
                "rgb" => rgb += 1,
                "hsv" => hsv.push(*name),
                "oklab" => oklab.push(*name),
                other => assert_eq!(other, "none", "unexpected mode on {name}"),
            }
        }
        assert_eq!(rgb, 50);
        assert_eq!(hsv, ["darkSatin", "ghostly"]);
        assert_eq!(oklab, ["silvermane", "spooky", "tropicalia"]);
    }

    #[test]
    fn samples_follow_the_cosine_ramp() {
        // The position -> color map: one cosine per channel, with the
        // reference's 0.875 / 0.0625 scaling. Positions outside 0..1 must keep
        // following it too (the ramp is periodic, not clamped).
        let tau = std::f64::consts::PI * 2.0;
        let positions = [0.0, 1.0 / 3.0, 0.5, 0.7125, 1.0, -0.3, -1.7, 3.5, 10.25];
        for name in palette_names() {
            let p = palette(name).unwrap();
            for t in positions {
                let got = sample_palette(name, t).unwrap();
                for c in 0..3 {
                    let want = p.offset[c]
                        + p.amp[c] * (tau * (p.freq[c] * t * 0.875 + 0.0625 + p.phase[c])).cos();
                    assert!(
                        (got[c] - want).abs() <= 1e-12,
                        "{name} t={t} ch{c}: {} vs {want}",
                        got[c]
                    );
                }
            }
        }
    }

    #[test]
    fn shifting_by_a_period_is_stable() {
        // One ramp period is 1 / (freq * 0.875). The shift is not bit-exact
        // (t + period rounds), so allow a few ulp.
        for name in palette_names() {
            let p = palette(name).unwrap();
            for c in 0..3 {
                if p.freq[c] == 0.0 {
                    continue;
                }
                let period = 1.0 / (p.freq[c] * 0.875);
                for t in [0.0, 0.125, 1.0 / 3.0, 1.0] {
                    let a = sample_palette(name, t).unwrap()[c];
                    let b = sample_palette(name, t + period).unwrap()[c];
                    assert!(
                        (a - b).abs() <= 1e-12,
                        "{name} ch{c} t={t}: {a} vs {b} one period on"
                    );
                }
            }
        }
        // grayscale at 8/7 is one period on from 0, and differs only in the
        // last bits: the wrap is a rounding, not an exact return to the origin.
        let at_zero = sample_palette("grayscale", 0.0).unwrap()[0];
        let wrapped = sample_palette("grayscale", 8.0 / 7.0).unwrap()[0];
        assert!((wrapped - at_zero).abs() < 1e-15);
        assert_ne!(wrapped.to_bits(), at_zero.to_bits());
    }

    #[test]
    fn extreme_positions_stay_finite_and_bounded() {
        let positions = [
            f64::MAX,
            f64::MIN,
            1e300,
            -1e300,
            1e10,
            -1e10,
            5e-324,
            -0.0,
            2.0,
        ];
        for name in palette_names() {
            let p = palette(name).unwrap();
            for t in positions {
                let s = sample_palette(name, t).unwrap();
                for c in 0..3 {
                    assert!(s[c].is_finite(), "{name} t={t} ch{c} is {}", s[c]);
                    // |cos| <= 1, so the channel cannot leave offset +- |amp|.
                    let hi = p.offset[c] + p.amp[c].abs();
                    let lo = p.offset[c] - p.amp[c].abs();
                    assert!(s[c] <= hi + 1e-12, "{name} t={t} ch{c}: {} > {hi}", s[c]);
                    assert!(s[c] >= lo - 1e-12, "{name} t={t} ch{c}: {} < {lo}", s[c]);
                }
            }
        }
    }

    #[test]
    fn positions_near_zero_collapse_to_zero() {
        // The first turn of the cosine at t ~ 0 is far below f64 resolution
        // here: subnormals must sample exactly like 0, and -0.0 like 0.0.
        for name in palette_names() {
            let base = sample_palette(name, 0.0).unwrap().map(f64::to_bits);
            for t in [5e-324, 1e-320, -0.0] {
                let got = sample_palette(name, t).unwrap().map(f64::to_bits);
                assert_eq!(got, base, "{name} t={t} differs from t=0");
            }
        }
    }

    #[test]
    fn constant_channels_return_the_offset() {
        // The just* rows pin two channels to a zero amp. Those channels must
        // stay at the offset bit for bit at every position, however extreme,
        // wherever the reference put the colour in a non-lighting channel.
        let mut checked = 0;
        for name in palette_names() {
            let p = palette(name).unwrap();
            let mut positions: Vec<f64> = (0..16).map(|i| i as f64 / 7.0).collect();
            positions.extend([-3.25, 1e10, 1e300, f64::MAX, f64::MIN]);
            for t in positions {
                let s = sample_palette(name, t).unwrap();
                for c in 0..3 {
                    // A zero amp parks a channel at its offset: the parked
                    // channel must not drift with t, however extreme.
                    if p.amp[c] == 0.0 {
                        checked += 1;
                        assert_eq!(
                            s[c].to_bits(),
                            p.offset[c].to_bits(),
                            "{name} t={t} ch{c}: {} vs offset {}",
                            s[c],
                            p.offset[c]
                        );
                    }
                }
            }
        }
        assert!(checked > 0, "no parked channel exercised");
    }

    #[test]
    fn hand_built_palette_samples_and_pins_constant_channels() {
        // A synthetic row: negative amp, a constant channel, negative t.
        let p = CosinePalette {
            mode: "rgb".into(),
            amp: [-0.5, 0.0, 0.25],
            freq: [1.0, 0.0, 2.0],
            offset: [0.5, 0.75, 0.5],
            phase: [0.0, 0.0, 0.0],
        };
        // t = 0.5: angle = 2pi * 0.5 => cos = -1, so offset - amp flips sign.
        let s = p.sample(0.5);
        assert!((s[0] - 1.0).abs() < 1e-12, "{}", s[0]);
        assert_eq!(s[1].to_bits(), 0.75f64.to_bits());
        for i in 0..32 {
            assert_eq!(p.sample(i as f64 / 4.0)[1].to_bits(), 0.75f64.to_bits());
        }
        // sample_palette and CosinePalette::sample agree bit for bit.
        for t in [0.0, 0.2, 1.0, -4.5, 1e10, f64::MAX] {
            assert_eq!(
                palette("grayscale").unwrap().sample(t).map(f64::to_bits),
                sample_palette("grayscale", t).unwrap().map(f64::to_bits)
            );
        }
    }

    #[test]
    fn non_finite_positions_are_range_errors() {
        for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = sample_palette("grayscale", t).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!(
                    "RangeError: Palette sample position t must be a finite number, got {}",
                    match t {
                        _ if t.is_nan() => "NaN",
                        _ if t.is_sign_positive() => "Infinity",
                        _ => "-Infinity",
                    }
                )
            );
            // The typed record has no guard: its samples are NaN.
            for c in palette("grayscale").unwrap().sample(t) {
                assert!(c.is_nan());
            }
        }
    }

    #[test]
    fn unknown_palettes_are_guarded() {
        // Case, whitespace, the empty string, near-misses, and inherited
        // Object properties must all miss, and miss before t is validated.
        for name in [
            "",
            " ",
            "Grayscale",
            "grayscale ",
            "grayScale",
            "palette",
            "none1",
        ] {
            assert!(palette(name).is_none(), "{name} resolved");
            assert_eq!(
                sample_palette(name, 0.5).unwrap_err().to_string(),
                format!("Error: Unknown palette {name}")
            );
            assert_eq!(
                sample_palette(name, f64::NAN).unwrap_err().to_string(),
                format!("Error: Unknown palette {name}"),
                "unknown name must win over a bad t"
            );
        }
        for name in [
            "constructor",
            "__proto__",
            "toString",
            "valueOf",
            "hasOwnProperty",
            "isPrototypeOf",
        ] {
            assert!(palette(name).is_none(), "prototype key {name} resolved");
            assert!(
                sample_palette(name, 0.0)
                    .unwrap_err()
                    .to_string()
                    .contains("Unknown palette")
            );
        }
    }

    #[test]
    fn error_values_carry_name_and_message() {
        let unknown = sample_palette("bogus", 0.0).unwrap_err();
        assert_eq!(
            unknown.to_value().to_json().unwrap(),
            "{\"name\":\"Error\",\"message\":\"Unknown palette bogus\"}"
        );
        let range = sample_palette("grayscale", f64::NAN).unwrap_err();
        assert_eq!(
            range.to_value().to_json().unwrap(),
            "{\"name\":\"RangeError\",\"message\":\"Palette sample position t must be a finite number, got NaN\"}"
        );
    }

    #[test]
    fn reference_boundary_samples() {
        // Pinned against the values the port produces; these lock the extreme
        // and trough paths the reference sweep does not reach.
        assert_eq!(sample_palette("grayscale", 0.25).unwrap(), [0.0; 3]);
        assert_eq!(sample_palette("none", 0.25).unwrap(), [0.0; 3]);
        assert_eq!(
            sample_palette("grayscale", f64::MAX).unwrap(),
            [0.14644660940672644; 3]
        );
        assert_eq!(sample_palette("grayscale", f64::MIN).unwrap(), [0.0; 3]);
        assert_eq!(
            sample_palette("hypercolor", f64::MAX).unwrap(),
            [1.4510566231768336, 0.26782820223562653, 0.6799361589501401]
        );
        assert_eq!(
            sample_palette("silvermane", f64::MAX).unwrap(),
            [0.4368074811871867, 0.5, 0.42]
        );
        // A just* row: only the lit channel moves.
        let red = sample_palette("justRed", 0.5).unwrap();
        assert_eq!(red[0], 1.0);
        assert_eq!(red[1], 0.038060233744356575);
        assert_eq!(red[2], 0.038060233744356575);
    }
}
