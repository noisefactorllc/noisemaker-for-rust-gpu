//! Exact integer admission and coercion for `type: "int"` parameters.
//!
//! Values transported through 32-bit floats stay exact only while `|n| < 2^24`.
//! Non-finite inputs and values whose raw or binary64-rounded magnitude reaches
//! `2^24` are rejected rather than silently clamped. Valid values round via
//! binary64 `Math.round` (ties toward +Infinity), clamp to declared `[min, max]`,
//! and canonicalize `-0.0` to `+0.0`.

use crate::js::math_round;
use crate::value::Value;

/// Exact f32-representable integer boundary (`2^24`).
pub const DISCRETE_INT_LIMIT: f64 = 16_777_216.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscreteIntError {
    NonFinite,
    OutOfPrecision,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoercedDiscreteInt {
    pub rounded: f64,
    pub value: f64,
    pub out_of_range: bool,
}

/// Whether `value` is a finite integer strictly inside `|value| < 2^24`.
pub fn is_valid_discrete_int_bound(value: f64) -> bool {
    value.is_finite() && value.trunc() == value && value.abs() < DISCRETE_INT_LIMIT
}

/// An authored integer function remains a descriptor until the frame is drawn.
pub fn is_runtime_integer_function(value: &Value, spec: &Value, legacy: bool) -> bool {
    !legacy
        && spec.get("type").as_str() == Some("int")
        && matches!(value.get("fn"), Value::Function(_))
}

/// Round via binary64 `Math.round` (ties toward +Infinity) and canonicalize `-0.0` to `+0.0`.
#[inline]
pub fn round_discrete_canonical(raw: f64) -> f64 {
    let rounded = math_round(raw);
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Coerce a numeric value for a `type: "int"` parameter.
pub fn coerce_discrete_int(
    raw: f64,
    min: Option<f64>,
    max: Option<f64>,
) -> Result<CoercedDiscreteInt, DiscreteIntError> {
    if !raw.is_finite() {
        return Err(DiscreteIntError::NonFinite);
    }
    if raw.abs() >= DISCRETE_INT_LIMIT {
        return Err(DiscreteIntError::OutOfPrecision);
    }
    let rounded = round_discrete_canonical(raw);
    if rounded.abs() >= DISCRETE_INT_LIMIT {
        return Err(DiscreteIntError::OutOfPrecision);
    }
    Ok(clamp_rounded(rounded, min, max))
}

/// Check the integer actually uploaded after evaluating an authored function.
pub fn coerce_evaluated_discrete_int(
    raw: f64,
    min: Option<f64>,
    max: Option<f64>,
) -> Result<CoercedDiscreteInt, DiscreteIntError> {
    if !raw.is_finite() {
        return Err(DiscreteIntError::NonFinite);
    }
    let result = clamp_rounded(
        round_discrete_canonical(raw),
        min.filter(|v| is_valid_discrete_int_bound(*v)),
        max.filter(|v| is_valid_discrete_int_bound(*v)),
    );
    if result.value.abs() >= DISCRETE_INT_LIMIT {
        return Err(DiscreteIntError::OutOfPrecision);
    }
    Ok(result)
}

fn clamp_rounded(rounded: f64, min: Option<f64>, max: Option<f64>) -> CoercedDiscreteInt {
    let mut clamped = rounded;
    if let Some(lo) = min
        && lo.is_finite()
        && clamped < lo
    {
        clamped = lo;
    }
    if let Some(hi) = max
        && hi.is_finite()
        && clamped > hi
    {
        clamped = hi;
    }
    if clamped == 0.0 {
        clamped = 0.0;
    }
    CoercedDiscreteInt {
        rounded,
        value: clamped,
        out_of_range: clamped != rounded,
    }
}
