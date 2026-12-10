//! Port of the reference CPU worm tracer (shaders/src/cpu/wormTracer.js:
//! `SeededRNG`, `valueNoiseField`, `traceWorms`), which draws the overlay
//! textures of filter/fibers, filter/scratches and filter/strayHair.
//!
//! The reference runs in JavaScript, so every value here is an IEEE double
//! evaluated in the reference's operation order: [`SeededRng`] reproduces
//! the generator bit for bit, including the rounding of its
//! double-precision multiplications; the flow field is stored as f32, as the
//! reference's Float32Array is, and read with typed-array semantics (an
//! index outside the array reads `undefined`, i.e. NaN); `Math.sin`,
//! `Math.cos` and `Math.log` are the correctly rounded functions Chromium's
//! V8 returns ([`crate::js`]). The tracer emits the reference's exact
//! sequence of canvas operations to a [`Canvas2d`]: the stroke colour as the
//! same `rgba(...)` string, coordinates as the same doubles.

use crate::js;

/// `Math.PI * 2`.
pub const TAU: f64 = std::f64::consts::PI * 2.0;

/// The 2D canvas operations the reference's asyncInit overlays issue, in
/// the reference's vocabulary (`CanvasRenderingContext2D`). Numbers are the
/// doubles JavaScript passes; styles are the strings it assigns.
pub trait Canvas2d {
    /// `canvas.width`.
    fn width(&self) -> u32;
    /// `canvas.height`.
    fn height(&self) -> u32;
    /// `ctx.clearRect(x, y, w, h)`.
    fn clear_rect(&mut self, x: f64, y: f64, w: f64, h: f64);
    /// `ctx.lineCap = cap`.
    fn set_line_cap(&mut self, cap: &str);
    /// `ctx.lineJoin = join`.
    fn set_line_join(&mut self, join: &str);
    /// `ctx.lineWidth = width`.
    fn set_line_width(&mut self, width: f64);
    /// `ctx.strokeStyle = style`.
    fn set_stroke_style(&mut self, style: &str);
    /// `ctx.beginPath()`.
    fn begin_path(&mut self);
    /// `ctx.moveTo(x, y)`.
    fn move_to(&mut self, x: f64, y: f64);
    /// `ctx.lineTo(x, y)`.
    fn line_to(&mut self, x: f64, y: f64);
    /// `ctx.stroke()`.
    fn stroke(&mut self);
}

/// The reference `SeededRNG` (a PCG-style generator evaluated in doubles).
#[derive(Clone, Debug)]
pub struct SeededRng {
    state: u32,
}

impl SeededRng {
    /// `new SeededRNG(seed)`: `((seed >>> 0) * 747796405 + 2891336453) >>> 0`.
    pub fn new(seed: f64) -> SeededRng {
        let seed = js::to_uint32(seed) as f64;
        SeededRng {
            state: js::to_uint32(seed * 747796405.0 + 2891336453.0),
        }
    }

    /// `next()`: a 32-bit word.
    pub fn next_u32(&mut self) -> u32 {
        // The products exceed 2^53 and round, as in the reference.
        self.state = js::to_uint32(self.state as f64 * 747796405.0 + 2891336453.0);
        let shift = (self.state >> 28) + 4;
        // `^` works on Int32: the operands are reinterpreted as signed.
        let mixed = ((self.state >> shift) ^ self.state) as i32;
        let word = js::to_uint32(mixed as f64 * 277803737.0);
        (word >> 22) ^ word
    }

    /// `float()`: `next() / 4294967295`, in [0, 1].
    pub fn float(&mut self) -> f64 {
        self.next_u32() as f64 / 4294967295.0
    }

    /// `int(min, max)`: truncated, swapped bounds; 0 for non-finite bounds
    /// and `lo` when the span is at most one.
    pub fn int(&mut self, min: f64, max: f64) -> f64 {
        let draw = self.next_u32() as f64;
        let lo = js::math_min(min, max).trunc();
        let hi = js::math_max(min, max).trunc();
        if !lo.is_finite() || !hi.is_finite() {
            return 0.0;
        }
        let span = hi - lo + 1.0;
        if !span.is_finite() || span <= 1.0 {
            return lo;
        }
        lo + (draw % span)
    }

    /// `normal(mean, std)`: Box-Muller.
    pub fn normal(&mut self, mean: f64, std: f64) -> f64 {
        let u1 = js::math_max(self.float(), 1e-10);
        let u2 = self.float();
        mean + std * (-2.0 * js::log(u1)).sqrt() * js::cos(TAU * u2)
    }
}

/// A Float32Array read with a double index: `undefined` (NaN in
/// arithmetic) off the array or at a non-integer index.
#[derive(Clone, Debug)]
pub struct Float32Field {
    values: Vec<f32>,
}

impl Float32Field {
    fn new(len: usize) -> Float32Field {
        Float32Field {
            values: vec![0.0; len],
        }
    }

    /// Element count.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// True when the field has no elements.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// `array[index]` as a Number.
    pub fn at(&self, index: f64) -> f64 {
        if index.is_nan()
            || index < 0.0
            || index >= self.values.len() as f64
            || index.floor() != index
        {
            return f64::NAN;
        }
        self.values[index as usize] as f64
    }

    /// The stored f32 values.
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// Largest Float32Array the port allocates for the flow field and its grid:
/// 2^28 elements, the pixel area of the largest canvas Chromium draws on
/// (16384 x 16384). Beyond it the reference fails (a RangeError from the
/// allocation, or a canvas without a backing store); the three effects stay
/// far below it (their grids are at most 6 x 6).
const MAX_FIELD_ELEMENTS: f64 = 268435456.0;

/// Port of `valueNoiseField(w, h, freq, rng)`: a low-frequency value noise
/// field of `w * h` values in [0, 1], stored as f32. `None` where the
/// reference throws (a typed-array length it cannot allocate).
pub fn value_noise_field(w: u32, h: u32, freq: f64, rng: &mut SeededRng) -> Option<Float32Field> {
    let gw = freq.ceil() + 2.0;
    let gh = freq.ceil() + 2.0;
    let mut length = gw * gh;
    if length.is_nan() {
        length = 0.0; // ToIndex(NaN) = 0
    }
    if !length.is_finite() || length < 0.0 || length > MAX_FIELD_ELEMENTS {
        return None;
    }
    let mut grid = Float32Field::new(length as usize);
    for v in grid.values.iter_mut() {
        *v = rng.float() as f32;
    }
    if (w as f64) * (h as f64) > MAX_FIELD_ELEMENTS {
        return None;
    }
    let mut field = Float32Field::new(w as usize * h as usize);
    let (wd, hd) = (w as f64, h as f64);
    for y in 0..h {
        for x in 0..w {
            let fx = (x as f64 / wd) * freq;
            let fy = (y as f64 / hd) * freq;
            let ix = fx.floor();
            let iy = fy.floor();
            let dx = fx - ix;
            let dy = fy - iy;
            let sx = dx * dx * (3.0 - 2.0 * dx);
            let sy = dy * dy * (3.0 - 2.0 * dy);
            let tl = grid.at(iy * gw + ix);
            let tr = grid.at(iy * gw + ix + 1.0);
            let bl = grid.at((iy + 1.0) * gw + ix);
            let br = grid.at((iy + 1.0) * gw + ix + 1.0);
            field.values[(y * w + x) as usize] = ((tl * (1.0 - sx) + tr * sx) * (1.0 - sy)
                + (bl * (1.0 - sx) + br * sx) * sy)
                as f32;
        }
    }
    Some(field)
}

/// Worm behavior (`opts.behavior`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WormBehavior {
    /// `'obedient'`: every worm shares one base rotation.
    Obedient,
    /// `'unruly'`: one random rotation per worm.
    Unruly,
    /// `'chaotic'`: one random rotation per worm.
    Chaotic,
}

/// A worm's colour as `colorFn` returns it: `{r, g, b, a}` Numbers that the
/// tracer writes into `rgba(${r}, ${g}, ${b}, ${a * exposure})`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WormColor {
    /// Red, as written into the style string.
    pub r: f64,
    /// Green.
    pub g: f64,
    /// Blue.
    pub b: f64,
    /// Alpha before the exposure ramp.
    pub a: f64,
}

/// The reference `traceWorms` options. `width` and `height` are the
/// canvas size.
pub struct WormTraceOptions<'a> {
    /// Canvas width.
    pub width: u32,
    /// Canvas height.
    pub height: u32,
    /// Generator seed.
    pub seed: f64,
    /// Worm count scaling: `max(1, floor(maxDim * density))` worms.
    pub density: f64,
    /// Flow field influence multiplier.
    pub kink: f64,
    /// Base stride in normalized units.
    pub stride: f64,
    /// Stride standard deviation.
    pub stride_deviation: f64,
    /// Iterations: `max(1, floor(sqrt(minDim) * duration))`.
    pub duration: f64,
    /// Rotation behavior.
    pub behavior: WormBehavior,
    /// Frequency of the flow noise field.
    pub flow_freq: f64,
    /// Trail width in pixels.
    pub line_width: f64,
    /// `colorFn(rng, wormIndex)`: called once per worm, in worm order, after
    /// the worm's position, stride and rotation were drawn.
    pub color_fn: &'a mut dyn FnMut(&mut SeededRng, usize) -> WormColor,
}

/// How a trace ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceOutcome {
    /// Every worm was drawn.
    Completed,
    /// `isCancelled()` returned true before a worm.
    Cancelled,
    /// The reference throws before drawing (an allocation it cannot make)
    /// or cannot finish (more worms or segments than a page can hold);
    /// nothing was drawn.
    Failed,
}

/// `MAX_FLOW_FREQ`: the reference rejects a flow frequency above this.
pub const MAX_FLOW_FREQ: f64 = 4096.0;
/// `MAX_WORM_COUNT`: the reference rejects a worm count above this.
pub const MAX_TRACE_WORMS: f64 = 1_000_000.0;
/// `MAX_WORM_ITERATIONS`: the reference rejects an iteration count above
/// this.
pub const MAX_WORM_ITERATIONS: f64 = 1_000_000.0;

struct Worm {
    x: f64,
    y: f64,
    stride: f64,
    rot: f64,
    color: WormColor,
}

/// Port of `traceWorms(ctx, opts)`. `is_cancelled` is polled before each
/// worm; `on_progress` is called where the reference calls
/// `onProgress(ctx.canvas)`: after worms 0, 3, 6, ... (the reference yields
/// to the event loop there) and once at the end.
pub fn trace_worms<C: Canvas2d + ?Sized>(
    ctx: &mut C,
    opts: WormTraceOptions<'_>,
    is_cancelled: &mut dyn FnMut() -> bool,
    on_progress: &mut dyn FnMut(&mut C),
) -> TraceOutcome {
    if opts.width == 0 || opts.height == 0 {
        return TraceOutcome::Failed;
    }
    let width = opts.width as f64;
    let height = opts.height as f64;
    let mut rng = SeededRng::new(opts.seed);
    let min_dim = js::math_min(width, height);
    let max_dim = js::math_max(width, height);
    let stride_scale = max_dim / 1024.0;

    let safe_flow_freq = if opts.flow_freq.is_finite() && opts.flow_freq > 0.0 {
        opts.flow_freq
    } else {
        0.0
    };
    if safe_flow_freq > MAX_FLOW_FREQ {
        return TraceOutcome::Failed;
    }
    let mut field_rng = SeededRng::new(opts.seed * 31337.0);
    let Some(flow_field) =
        value_noise_field(opts.width, opts.height, safe_flow_freq, &mut field_rng)
    else {
        return TraceOutcome::Failed;
    };

    let safe_density = if opts.density.is_finite() && opts.density > 0.0 {
        opts.density
    } else {
        0.0
    };
    let safe_duration = if opts.duration.is_finite() && opts.duration > 0.0 {
        opts.duration
    } else {
        0.0
    };
    let safe_kink = if opts.kink.is_finite() {
        opts.kink
    } else {
        0.0
    };
    let safe_stride = if opts.stride.is_finite() {
        opts.stride
    } else {
        0.0
    };
    let safe_stride_deviation = if opts.stride_deviation.is_finite() {
        opts.stride_deviation
    } else {
        0.0
    };
    let safe_line_width = if opts.line_width.is_finite() && opts.line_width > 0.0 {
        opts.line_width
    } else {
        1.0
    };
    let count = js::math_max(1.0, (max_dim * safe_density).floor());
    if count > MAX_TRACE_WORMS {
        return TraceOutcome::Failed;
    }
    let iterations = js::math_max(1.0, (min_dim.sqrt() * safe_duration).floor());
    if iterations > MAX_WORM_ITERATIONS {
        return TraceOutcome::Failed;
    }

    let shared_rot = rng.float() * TAU;
    let obedient = opts.behavior == WormBehavior::Obedient;

    // `for (let i = 0; i < count; i++)`: false at once for a NaN count.
    let mut worms: Vec<Worm> = Vec::new();
    let mut i = 0.0;
    while i < count {
        let x = rng.float() * width;
        let y = rng.float() * height;
        let raw_stride = rng.normal(safe_stride, safe_stride_deviation) * stride_scale;
        let stride = if raw_stride.is_finite() {
            raw_stride
        } else {
            0.0
        };
        let rot = if obedient {
            shared_rot
        } else {
            rng.float() * TAU
        };
        let raw_color = (opts.color_fn)(&mut rng, worms.len());
        let color = WormColor {
            r: if raw_color.r.is_finite() {
                raw_color.r
            } else {
                0.0
            },
            g: if raw_color.g.is_finite() {
                raw_color.g
            } else {
                0.0
            },
            b: if raw_color.b.is_finite() {
                raw_color.b
            } else {
                0.0
            },
            a: if raw_color.a.is_finite() {
                raw_color.a
            } else {
                1.0
            },
        };
        worms.push(Worm {
            x,
            y,
            stride,
            rot,
            color,
        });
        i += 1.0;
    }

    ctx.set_line_cap("round");
    ctx.set_line_join("round");
    ctx.set_line_width(safe_line_width);

    for (w, worm) in worms.iter().enumerate() {
        if is_cancelled() {
            return TraceOutcome::Cancelled;
        }
        let WormColor { r, g, b, a } = worm.color;
        let prefix = format!(
            "rgba({}, {}, {}, ",
            js::number_to_string(r),
            js::number_to_string(g),
            js::number_to_string(b)
        );
        let mut wx = worm.x;
        let mut wy = worm.y;
        let mut iter = 0.0;
        while iter < iterations {
            // Exposure ramp: 0 -> 1 -> 0 over the worm's lifetime.
            let t = if iterations > 1.0 {
                iter / (iterations - 1.0)
            } else {
                1.0
            };
            let exposure = 1.0 - (1.0 - t * 2.0).abs();

            // Flow field lookup (wrapped coordinates).
            let fx = (((wx % width) + width) % width).floor();
            let fy = (((wy % height) + height) % height).floor();
            let field_val = flow_field.at(fy * width + fx);
            let mut angle = field_val * TAU * safe_kink;
            angle += if obedient { shared_rot } else { worm.rot };

            let new_x = wx + js::sin(angle) * worm.stride;
            let new_y = wy + js::cos(angle) * worm.stride;
            if !new_x.is_finite() || !new_y.is_finite() {
                break;
            }

            let mut style = prefix.clone();
            style.push_str(&js::number_to_string(a * exposure));
            style.push(')');
            ctx.set_stroke_style(&style);
            ctx.begin_path();
            ctx.move_to(wx, wy);
            ctx.line_to(new_x, new_y);
            ctx.stroke();

            wx = new_x;
            wy = new_y;
            iter += 1.0;
        }
        if w % 3 == 0 {
            on_progress(ctx);
        }
    }
    on_progress(ctx);
    TraceOutcome::Completed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_matches_reference_values() {
        // Recorded from the reference SeededRNG in Node:
        // r = new SeededRNG(seed); [r.next(), r.next(), r.next()], r.float()
        for (seed, words, float) in [
            (
                1000.0,
                [1620979842, 3759771664, 3250681287],
                0.6000252083409636,
            ),
            (0.0, [718263531, 106116617, 3991160471], 0.9253103220661427),
            (1.0, [1892593347, 875373008, 2815485151], 0.8897669277828575),
            (
                4294967295.0,
                [3836633866, 1650125961, 1696029588],
                0.4629659118277407,
            ),
            (
                -7.0,
                [1789160138, 2051777833, 1807167790],
                0.18321884311344913,
            ),
            (1.5, [1892593347, 875373008, 2815485151], 0.8897669277828575),
            (
                123456789.0,
                [983580458, 1426394372, 1195579357],
                0.9344786100402658,
            ),
        ] {
            let mut rng = SeededRng::new(seed);
            let got = [rng.next_u32(), rng.next_u32(), rng.next_u32()];
            assert_eq!(got, words, "seed {seed}");
            assert_eq!(rng.float(), float, "seed {seed}");
        }
    }

    struct NullCanvas {
        strokes: usize,
        styles: Vec<String>,
    }
    impl Canvas2d for NullCanvas {
        fn width(&self) -> u32 {
            1
        }
        fn height(&self) -> u32 {
            1
        }
        fn clear_rect(&mut self, _: f64, _: f64, _: f64, _: f64) {}
        fn set_line_cap(&mut self, _: &str) {}
        fn set_line_join(&mut self, _: &str) {}
        fn set_line_width(&mut self, _: f64) {}
        fn set_stroke_style(&mut self, style: &str) {
            self.styles.push(style.to_string());
        }
        fn begin_path(&mut self) {}
        fn move_to(&mut self, _: f64, _: f64) {}
        fn line_to(&mut self, _: f64, _: f64) {}
        fn stroke(&mut self) {
            self.strokes += 1;
        }
    }

    fn trace(
        width: u32,
        height: u32,
        flow_freq: f64,
        density: f64,
        duration: f64,
    ) -> (TraceOutcome, usize) {
        let mut color = |_: &mut SeededRng, _: usize| WormColor {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        };
        let mut canvas = NullCanvas {
            strokes: 0,
            styles: Vec::new(),
        };
        let outcome = trace_worms(
            &mut canvas,
            WormTraceOptions {
                width,
                height,
                seed: 1.0,
                density,
                kink: 0.0,
                stride: 1.0,
                stride_deviation: 0.0,
                duration,
                behavior: WormBehavior::Obedient,
                flow_freq,
                line_width: 1.0,
                color_fn: &mut color,
            },
            &mut || false,
            &mut |_| {},
        );
        (outcome, canvas.strokes)
    }

    #[test]
    fn rejects_values_above_the_reference_limits() {
        assert_eq!(trace(16, 16, 4097.0, 0.0, 0.0).0, TraceOutcome::Failed);
        assert_eq!(trace(2_000_000, 1, 4.0, 1.0, 0.0).0, TraceOutcome::Failed);
        assert_eq!(
            trace(u32::MAX, u32::MAX, 4.0, 0.0, 20.0).0,
            TraceOutcome::Failed
        );
    }

    #[test]
    fn clamps_nonpositive_flow_frequency_instead_of_rejecting_it() {
        assert_eq!(trace(2, 2, -1.0, 0.0, 0.0).0, TraceOutcome::Completed);
    }

    #[test]
    fn non_finite_density_still_draws_the_reference_single_worm() {
        let (outcome, strokes) = trace(2, 2, 0.0, f64::NAN, 1.0);
        assert_eq!(outcome, TraceOutcome::Completed);
        assert_eq!(strokes, 1);
    }

    #[test]
    fn nonpositive_flow_frequency_draws_the_same_worm_as_zero() {
        assert_eq!(trace(2, 2, 0.0, 0.0, 0.0).1, trace(2, 2, -1.0, 0.0, 0.0).1);
    }

    #[test]
    fn int_matches_the_reference_edges() {
        assert_eq!(SeededRng::new(7.0).int(0.0, 10.0), 2.0);
        assert_eq!(SeededRng::new(7.0).int(10.0, 0.0), 2.0);
        assert_eq!(SeededRng::new(7.0).int(f64::NEG_INFINITY, 5.0), 0.0);
        assert_eq!(SeededRng::new(7.0).int(5.0, 5.0), 5.0);
        assert_eq!(SeededRng::new(7.0).int(0.0, 0.5), 0.0);
    }

    #[test]
    fn non_finite_stride_and_color_are_clamped_like_the_reference() {
        let mut canvas = NullCanvas {
            strokes: 0,
            styles: Vec::new(),
        };
        let mut color = |_: &mut SeededRng, _: usize| WormColor {
            r: f64::NAN,
            g: f64::INFINITY,
            b: f64::NEG_INFINITY,
            a: f64::NAN,
        };
        let outcome = trace_worms(
            &mut canvas,
            WormTraceOptions {
                width: 2,
                height: 2,
                seed: 1.0,
                density: 0.0,
                kink: 0.0,
                stride: f64::MAX,
                stride_deviation: 0.0,
                duration: 1.0,
                behavior: WormBehavior::Obedient,
                flow_freq: 0.0,
                line_width: 1.0,
                color_fn: &mut color,
            },
            &mut || false,
            &mut |_| {},
        );
        assert_eq!(outcome, TraceOutcome::Completed);
        assert_eq!(canvas.strokes, 1);
        assert_eq!(canvas.styles[0], "rgba(0, 0, 0, 0)");
    }
}
