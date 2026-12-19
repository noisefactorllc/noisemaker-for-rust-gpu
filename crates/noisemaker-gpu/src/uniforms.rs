//! Uniform packing of the reference WebGPU backend.
//!
//! `packUniforms` (std140-like packing of every merged uniform in key order),
//! `packUniformsWithLayout` (vec4 slot layouts), `packUniformsWithByteLayout`
//! (byte-offset layouts), `_resolveUniformAlias` and the single-value buffers of
//! `createSingleUniformBuffer`. Values are [`Value`]s and every store applies the
//! coercion of the `DataView`/typed-array setter the reference uses, including its
//! `RangeError` on out-of-bounds writes.

use noisemaker_dsl::js::math_round;
use noisemaker_dsl::{Object, Value};

use crate::jsre::{JsRegex, group};
use crate::jsv::{to_f32, to_number};
use crate::wgsl::{ByteLayout, SlotEntry, UniformLayout};

/// A `RangeError` raised by a `DataView` access or typed-array view.
pub fn range_error(what: &str) -> String {
    format!("RangeError: {what}")
}

/// ECMAScript `ToIndex` for a `DataView` byte offset.
fn to_index(offset: f64) -> Result<usize, String> {
    let integer = if offset.is_nan() { 0.0 } else { offset.trunc() };
    if !(0.0..=9_007_199_254_740_991.0).contains(&integer) {
        return Err(range_error("Offset is outside the bounds of the DataView"));
    }
    Ok(integer as usize)
}

/// A little-endian `DataView` over a byte buffer.
struct DataView<'a> {
    bytes: &'a mut [u8],
}

impl DataView<'_> {
    fn slot(&mut self, offset: f64) -> Result<&mut [u8], String> {
        let index = to_index(offset)?;
        if index
            .checked_add(4)
            .is_none_or(|end| end > self.bytes.len())
        {
            return Err(range_error("Offset is outside the bounds of the DataView"));
        }
        Ok(&mut self.bytes[index..index + 4])
    }

    fn set_f32(&mut self, offset: f64, value: f32) -> Result<(), String> {
        self.slot(offset)?.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn set_i32(&mut self, offset: f64, value: i32) -> Result<(), String> {
        self.slot(offset)?.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn set_u32(&mut self, offset: f64, value: u32) -> Result<(), String> {
        self.slot(offset)?.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }
}

/// `new ArrayBuffer(length)` (`ToIndex` of the requested length).
fn array_buffer(length: f64) -> Result<Vec<u8>, String> {
    let integer = if length.is_nan() { 0.0 } else { length.trunc() };
    if !(0.0..=9_007_199_254_740_991.0).contains(&integer) {
        return Err(range_error("Invalid array buffer length"));
    }
    Ok(vec![0u8; integer as usize])
}

/// `_resolveUniformAlias`: a merged uniform, or the `width`/`height` of
/// `resolution`, or `channels` (4), or `channelCount` (4) for byte layouts.
pub fn resolve_uniform_alias(name: &str, uniforms: &Object, include_channel_count: bool) -> Value {
    let direct = uniforms.get_or_undefined(name);
    if !direct.is_undefined() {
        return direct.clone();
    }
    let resolution = uniforms.get_or_undefined("resolution");
    if name == "width" && resolution.is_truthy() {
        return resolution.get("0").clone();
    }
    if name == "height" && resolution.is_truthy() {
        return resolution.get("1").clone();
    }
    if name == "channels" {
        return Value::Number(4.0);
    }
    if include_channel_count && name == "channelCount" {
        return Value::Number(4.0);
    }
    Value::Undefined
}

/// `packUniformsWithLayout`.
pub fn pack_uniforms_with_layout(
    uniforms: &Object,
    layout: &UniformLayout,
) -> Result<Vec<u8>, String> {
    match layout {
        UniformLayout::Byte(byte) => pack_uniforms_with_byte_layout(uniforms, byte),
        UniformLayout::Slots(entries) => pack_uniforms_with_slots(uniforms, entries),
    }
}

/// `componentOffset[key]` with `key` converted to a property key.
fn component_offset(key: &Value) -> f64 {
    match crate::jsv::to_js_string(key).as_str() {
        "x" => 0.0,
        "y" => 4.0,
        "z" => 8.0,
        "w" => 12.0,
        _ => f64::NAN,
    }
}

/// `entry.components.length` (strings and arrays have one; `undefined` and `null`
/// throw).
fn components_length(components: &Value) -> Result<Option<usize>, String> {
    match components {
        Value::String(s) => Ok(Some(s.encode_utf16().count())),
        Value::Array(a) => Ok(Some(a.len())),
        Value::Undefined | Value::Null => Err(format!(
            "TypeError: Cannot read properties of {} (reading 'length')",
            if components.is_undefined() {
                "undefined"
            } else {
                "null"
            }
        )),
        _ => Ok(None),
    }
}

/// `entry.components[0]`.
fn first_component(components: &Value) -> Value {
    match components {
        Value::String(s) => s
            .chars()
            .next()
            .map(|c| Value::from(c.to_string()))
            .unwrap_or(Value::Undefined),
        Value::Array(a) => a.first().cloned().unwrap_or(Value::Undefined),
        _ => Value::Undefined,
    }
}

fn pack_uniforms_with_slots(uniforms: &Object, layout: &[SlotEntry]) -> Result<Vec<u8>, String> {
    // `Math.max(maxSlot, entry.slot)`: NaN is sticky.
    let mut max_slot = 0.0f64;
    for entry in layout {
        if max_slot.is_nan() || entry.slot.is_nan() {
            max_slot = f64::NAN;
        } else if entry.slot > max_slot {
            max_slot = entry.slot;
        }
    }
    let mut buffer = array_buffer((max_slot + 1.0) * 16.0)?;
    let mut view = DataView { bytes: &mut buffer };

    for entry in layout {
        let value = resolve_uniform_alias(&entry.name, uniforms, false);
        if value.is_nullish() {
            continue;
        }
        let slot_offset = entry.slot * 16.0;
        let Some(len) = components_length(&entry.components)? else {
            continue;
        };
        match len {
            1 => {
                let offset = slot_offset + component_offset(&entry.components);
                match &value {
                    Value::Bool(b) => view.set_f32(offset, if *b { 1.0 } else { 0.0 })?,
                    Value::Number(n) => view.set_f32(offset, *n as f32)?,
                    _ => {}
                }
            }
            2..=4 => {
                let offset = if len == 4 {
                    slot_offset
                } else {
                    slot_offset + component_offset(&first_component(&entry.components))
                };
                let vector = uniform_array_items(&value);
                match &value {
                    _ if vector.is_some() => {
                        let items = vector.unwrap();
                        for (i, item) in items.iter().enumerate().take(len) {
                            view.set_f32(offset + (i * 4) as f64, to_f32(item))?;
                        }
                    }
                    Value::Number(n) => view.set_f32(offset, *n as f32)?,
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok(buffer)
}

/// `packUniformsWithByteLayout`.
pub fn pack_uniforms_with_byte_layout(
    uniforms: &Object,
    layout: &ByteLayout,
) -> Result<Vec<u8>, String> {
    let mut total_size = layout.struct_size.unwrap_or(0.0);
    if total_size == 0.0 || total_size.is_nan() {
        total_size = 0.0;
        for entry in &layout.entries {
            let end = entry.offset + entry.size;
            total_size = if total_size.is_nan() || end.is_nan() {
                f64::NAN
            } else {
                total_size.max(end)
            };
        }
    }
    let buffer_size = (total_size / 16.0).ceil() * 16.0;
    let length = if buffer_size.is_nan() {
        f64::NAN
    } else {
        buffer_size.max(16.0)
    };
    let mut buffer = array_buffer(length)?;
    let mut view = DataView { bytes: &mut buffer };

    let signed = JsRegex::new(r"^(?:int|i32|ivec[234]|vec[234](?:i|<i32>))$", "");
    let unsigned = JsRegex::new(r"^(?:uint|u32|uvec[234]|vec[234](?:u|<u32>))$", "");
    for entry in &layout.entries {
        let value = resolve_uniform_alias(&entry.name, uniforms, true);
        if value.is_nullish() {
            continue;
        }
        let ty = entry.ty.as_str().unwrap_or("");
        let offset = entry.offset;
        let vector = uniform_array_items(&value);
        if vector.is_none() && !matches!(value, Value::Number(_) | Value::Bool(_)) {
            continue;
        }
        let capacity = (entry.size / 4.0).floor();
        let components_value = if entry.components.is_nullish() {
            Value::Number(capacity)
        } else {
            entry.components.clone()
        };
        let components = to_number(&components_value);
        let length = vector.as_ref().map_or(1.0, |v| v.len() as f64);
        let count = if components.is_nan() || capacity.is_nan() || length.is_nan() {
            f64::NAN
        } else {
            components.min(capacity).min(length)
        };
        let pad_columns = vector.is_some()
            && length == 9.0
            && capacity == 12.0
            && matches!(ty, "mat3" | "mat3x3" | "mat3x3f" | "mat3x3<f32>");
        let is_signed = signed.test(ty);
        let is_unsigned = unsigned.test(ty);
        let mut i = 0usize;
        while (i as f64) < count {
            let component_value = vector
                .as_ref()
                .map_or_else(|| value.clone(), |items| items[i].clone());
            let component = to_number(&component_value);
            let slot = if pad_columns { i + i / 3 } else { i };
            let at = offset + (slot * 4) as f64;
            if is_signed {
                view.set_i32(at, noisemaker_dsl::js::to_int32(math_round(component)))?;
            } else if is_unsigned {
                view.set_u32(at, noisemaker_dsl::js::to_uint32(math_round(component)))?;
            } else {
                view.set_f32(at, component as f32)?;
            }
            i += 1;
        }
    }
    Ok(buffer)
}

/// The reusable `packUniforms` scratch buffer (`_uniformBufferData`). The reference
/// never clears it, so bytes a pack does not write (alignment padding, vec3 and
/// mat3 column tails, the tail up to 256 bytes) keep the values of earlier packs.
#[derive(Debug, Clone)]
pub struct PackScratch {
    buffer: Vec<u8>,
}

impl Default for PackScratch {
    fn default() -> Self {
        PackScratch {
            buffer: vec![0u8; 512],
        }
    }
}

fn align_to(offset: f64, alignment: f64) -> f64 {
    (offset / alignment).ceil() * alignment
}

impl PackScratch {
    /// `packUniforms`: std140-style packing of every defined uniform in key order;
    /// integral numbers become `i32` except `time`, `deltaTime` and `aspect`.
    /// Returns the used bytes (at least 256).
    pub fn pack_uniforms(&mut self, uniforms: &Object) -> Result<Vec<u8>, String> {
        let mut estimated = 0.0f64;
        for value in uniforms.values() {
            match value {
                Value::Undefined => continue,
                Value::Number(_) | Value::Bool(_) => estimated += 4.0,
                Value::Array(a) => estimated += a.len() as f64 * 4.0 + 12.0,
                _ => {}
            }
        }
        let buffer_size = 256f64.max(((estimated + 64.0) / 16.0).ceil() * 16.0);
        if buffer_size > self.buffer.len() as f64 {
            self.buffer = vec![0u8; buffer_size as usize];
        }
        let mut view = DataView {
            bytes: &mut self.buffer,
        };
        let mut offset = 0.0f64;
        for (name, value) in uniforms.iter() {
            match value {
                Value::Undefined | Value::Null => continue,
                Value::Bool(b) => {
                    offset = align_to(offset, 4.0);
                    view.set_i32(offset, *b as i32)?;
                    offset += 4.0;
                }
                Value::Number(n) => {
                    offset = align_to(offset, 4.0);
                    if value.is_integer()
                        && name != "time"
                        && name != "deltaTime"
                        && name != "aspect"
                    {
                        view.set_i32(offset, noisemaker_dsl::js::to_int32(*n))?;
                    } else {
                        view.set_f32(offset, *n as f32)?;
                    }
                    offset += 4.0;
                }
                Value::Array(items) => match items.len() {
                    2 => {
                        offset = align_to(offset, 8.0);
                        view.set_f32(offset, to_f32(&items[0]))?;
                        view.set_f32(offset + 4.0, to_f32(&items[1]))?;
                        offset += 8.0;
                    }
                    3 => {
                        offset = align_to(offset, 16.0);
                        for (i, item) in items.iter().enumerate() {
                            view.set_f32(offset + (i * 4) as f64, to_f32(item))?;
                        }
                        offset += 16.0;
                    }
                    4 => {
                        offset = align_to(offset, 16.0);
                        for (i, item) in items.iter().enumerate() {
                            view.set_f32(offset + (i * 4) as f64, to_f32(item))?;
                        }
                        offset += 16.0;
                    }
                    9 => {
                        offset = align_to(offset, 16.0);
                        for col in 0..3 {
                            for row in 0..3 {
                                view.set_f32(
                                    offset + (row * 4) as f64,
                                    to_f32(&items[col * 3 + row]),
                                )?;
                            }
                            offset += 16.0;
                        }
                    }
                    16 => {
                        offset = align_to(offset, 16.0);
                        for (i, item) in items.iter().enumerate() {
                            view.set_f32(offset + (i * 4) as f64, to_f32(item))?;
                        }
                        offset += 64.0;
                    }
                    _ => {
                        for item in items {
                            offset = align_to(offset, 4.0);
                            view.set_f32(offset, to_f32(item))?;
                            offset += 4.0;
                        }
                    }
                },
                _ => {}
            }
        }
        let used = 256f64.max(align_to(offset, 16.0)) as usize;
        if used > self.buffer.len() {
            return Err(range_error("Invalid typed array length"));
        }
        Ok(self.buffer[..used].to_vec())
    }
}

/// `value instanceof Float32Array`. The port's typed-array values (the audio
/// state's waveform and spectrum, `pipeline.rs`'s `typed_array` shape) are
/// objects whose keys are the element indices; the reference's typed arrays
/// upload without repacking, and so do these.
pub fn is_typed_array(value: &Value) -> bool {
    match value {
        Value::Object(o) if !o.is_empty() => o
            .keys()
            .all(|k| !k.is_empty() && k.bytes().all(|c| c.is_ascii_digit())),
        _ => false,
    }
}

/// `_isUniformArray(value)` as element extraction: arrays and the port's
/// typed-array values (numeric-keyed objects).
fn uniform_array_items(value: &Value) -> Option<Vec<Value>> {
    match value {
        Value::Array(items) => Some(items.clone()),
        _ => typed_array_items(value),
    }
}

/// The elements of a typed-array value, in index order (`None` for other
/// objects).
fn typed_array_items(value: &Value) -> Option<Vec<Value>> {
    if !is_typed_array(value) {
        return None;
    }
    let Value::Object(o) = value else {
        return None;
    };
    let mut items: Vec<(usize, Value)> = o
        .iter()
        .filter_map(|(k, v)| k.parse::<usize>().ok().map(|i| (i, v.clone())))
        .collect();
    items.sort_by_key(|(i, _)| *i);
    Some(items.into_iter().map(|(_, v)| v).collect())
}

/// `createSingleUniformBuffer`'s data: the bytes written for one value, or `None`
/// when the value has no buffer form.
pub fn single_uniform_data(value: &Value, type_decl: &str) -> Option<Vec<u8>> {
    let f32s = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    // A typed array uploads like an array (`value instanceof Float32Array`).
    let array_form;
    let value = match typed_array_items(value) {
        Some(items) => {
            array_form = Value::Array(items);
            &array_form
        }
        None => value,
    };
    match value {
        // A boolean bound to an f32 uniform is written as 1.0 or 0.0: the int
        // bits of 1 read as an f32 are a denormal the GPU flushes to zero, so
        // `x != 0.0` never held (filter/pixelSort's darkest).
        Value::Bool(b) if type_decl != "i32" && type_decl != "u32" => {
            Some((if *b { 1f32 } else { 0f32 }).to_le_bytes().to_vec())
        }
        Value::Bool(b) => Some((*b as i32).to_le_bytes().to_vec()),
        Value::Number(n) => {
            if type_decl == "i32" || type_decl == "u32" {
                Some(
                    noisemaker_dsl::js::to_int32(math_round(*n))
                        .to_le_bytes()
                        .to_vec(),
                )
            } else {
                Some((*n as f32).to_le_bytes().to_vec())
            }
        }
        Value::Array(items) => {
            let get = |i: usize| to_f32(&items[i]);
            match items.len() {
                2 => Some(f32s(&[get(0), get(1)])),
                3 => Some(f32s(&[get(0), get(1), get(2), 0.0])),
                4 => Some(f32s(&[get(0), get(1), get(2), get(3)])),
                9 => {
                    let mut m = [0f32; 12];
                    for col in 0..3 {
                        for row in 0..3 {
                            m[col * 4 + row] = get(col * 3 + row);
                        }
                    }
                    Some(f32s(&m))
                }
                len => {
                    if JsRegex::new(r"^array<\s*vec4", "").test(type_decl) {
                        let count = JsRegex::new(r"^array<[^,>]+(?:<[^>]+>)?\s*,\s*(\d+)\s*>", "")
                            .exec(type_decl)
                            .map(|m| {
                                noisemaker_dsl::js::parse_int(group(&m, 1).unwrap(), 10) as usize
                            })
                            .unwrap_or_else(|| len.div_ceil(4));
                        let mut flat = vec![0f32; count * 4];
                        for (i, slot) in flat.iter_mut().enumerate().take(len) {
                            *slot = get(i);
                        }
                        Some(f32s(&flat))
                    } else {
                        Some(f32s(&(0..len).map(get).collect::<Vec<_>>()))
                    }
                }
            }
        }
        _ => None,
    }
}

/// The default value `createBindGroup` substitutes for a missing or non-numeric
/// individual uniform.
pub fn default_single_uniform(type_decl: &str) -> Value {
    if type_decl == "i32" || type_decl == "u32" {
        return Value::Number(0.0);
    }
    let zeros = |n: usize| Value::Array(vec![Value::Number(0.0); n]);
    if type_decl.starts_with("vec2") {
        return zeros(2);
    }
    if type_decl.starts_with("vec3") {
        return zeros(3);
    }
    if type_decl.starts_with("vec4") {
        return zeros(4);
    }
    if type_decl.starts_with("array<") {
        let re = JsRegex::new(r"^array<\s*([^,>]+(?:<[^>]+>)?)\s*,\s*(\d+)\s*>", "");
        return match re.exec(type_decl) {
            Some(m) => {
                let elem_type = noisemaker_dsl::js::trim(group(&m, 1).unwrap());
                let count = noisemaker_dsl::js::parse_int(group(&m, 2).unwrap(), 10);
                let stride = if elem_type == "f32" || elem_type == "i32" || elem_type == "u32" {
                    4.0
                } else if elem_type.starts_with("vec2") {
                    8.0
                } else {
                    16.0
                };
                zeros(((count * stride) / 4.0) as usize)
            }
            None => Value::Number(0.0),
        };
    }
    if type_decl.starts_with("mat3") {
        return Value::Array(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
                .into_iter()
                .map(Value::Number)
                .collect(),
        );
    }
    Value::Number(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgsl::normalize_spec_layout;

    fn obj(json: &str) -> Object {
        Value::from_json(json).unwrap().as_object().unwrap().clone()
    }

    fn typed_array(len: usize) -> Value {
        Value::Object(
            (0..len)
                .map(|i| (i.to_string(), Value::Number(i as f64)))
                .collect(),
        )
    }

    #[test]
    fn typed_array_values_upload_like_their_elements() {
        // `value instanceof Float32Array`: the audio waveform uploads without
        // repacking (`array<vec4<f32>, 32>` -> 512 bytes).
        let waveform = typed_array(128);
        assert!(is_typed_array(&waveform));
        let data = single_uniform_data(&waveform, "array<vec4<f32>, 32>").unwrap();
        assert_eq!(data.len(), 512);
        assert_eq!(f32_at(&data, 0), 0.0);
        assert_eq!(f32_at(&data, 508), 127.0);
        // A non-vec4 array type uploads the elements flat.
        let data = single_uniform_data(&typed_array(5), "array<f32>").unwrap();
        assert_eq!(data.len(), 20);
        assert_eq!(f32_at(&data, 16), 4.0);
        // A plain object is not a typed array and has no buffer form — but the port's
        // typed-array shape (numeric keys) is exactly how `pipeline.rs` writes a
        // Float32Array, so a numeric-keyed object is one by construction.
        let plain = Value::Object(obj(r#"{"a":1,"b":2}"#));
        assert!(!is_typed_array(&plain));
        assert_eq!(single_uniform_data(&plain, "vec2f"), None);
    }

    fn f32_at(bytes: &[u8], offset: usize) -> f32 {
        f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    #[test]
    fn byte_layout_defaults_components_pads_mat3_and_types_vectors() {
        let uniforms =
            obj(r#"{"u":[1,2,3],"m":[1,2,3,4,5,6,7,8,9],"v":[2.6,true],"wave":[9,8,7]}"#);
        let typed_wave = Value::Object(
            (0..3)
                .map(|i| (i.to_string(), Value::Number((i + 1) as f64)))
                .collect(),
        );
        let mut uniforms = uniforms;
        uniforms.insert("wave", typed_wave);
        let layout = ByteLayout {
            entries: vec![
                crate::wgsl::ByteEntry {
                    name: "u".into(),
                    offset: 0.0,
                    size: 8.0,
                    ty: "float".into(),
                    components: Value::Undefined,
                },
                crate::wgsl::ByteEntry {
                    name: "m".into(),
                    offset: 16.0,
                    size: 48.0,
                    ty: "mat3x3<f32>".into(),
                    components: Value::Undefined,
                },
                crate::wgsl::ByteEntry {
                    name: "v".into(),
                    offset: 64.0,
                    size: 8.0,
                    ty: "vec2<i32>".into(),
                    components: Value::Number(2.0),
                },
                crate::wgsl::ByteEntry {
                    name: "wave".into(),
                    offset: 80.0,
                    size: 12.0,
                    ty: "float".into(),
                    components: Value::Number(3.0),
                },
            ],
            struct_size: Some(96.0),
        };
        let bytes = pack_uniforms_with_byte_layout(&uniforms, &layout).unwrap();
        assert_eq!(bytes.len(), 96);
        assert_eq!((f32_at(&bytes, 0), f32_at(&bytes, 4)), (1.0, 2.0));
        for col in 0..3 {
            for row in 0..3 {
                assert_eq!(
                    f32_at(&bytes, (16 + col * 16 + row * 4) as usize),
                    (col * 3 + row + 1) as f32
                );
            }
            assert_eq!(f32_at(&bytes, (16 + col * 16 + 12) as usize), 0.0);
        }
        assert_eq!(i32::from_le_bytes(bytes[64..68].try_into().unwrap()), 3);
        assert_eq!(i32::from_le_bytes(bytes[68..72].try_into().unwrap()), 1);
        assert_eq!(
            (f32_at(&bytes, 80), f32_at(&bytes, 84), f32_at(&bytes, 88)),
            (1.0, 2.0, 3.0)
        );
    }

    #[test]
    fn slot_layout_packs_components() {
        let layout = normalize_spec_layout(
            &Value::from_json(
                r#"{"resolution":{"slot":0,"components":"xy"},"time":{"slot":0,"components":"z"},
                    "seed":{"slot":1,"components":"z"},"wrap":{"slot":1,"components":"w"},
                    "color":{"slot":2,"components":"xyz"}}"#,
            )
            .unwrap(),
        );
        let uniforms =
            obj(r#"{"resolution":[256,128],"time":0.25,"seed":7,"wrap":true,"color":[0.5,1,2,9]}"#);
        let bytes = pack_uniforms_with_layout(&uniforms, &layout).unwrap();
        assert_eq!(bytes.len(), 48);
        assert_eq!(f32_at(&bytes, 0), 256.0);
        assert_eq!(f32_at(&bytes, 4), 128.0);
        assert_eq!(f32_at(&bytes, 8), 0.25);
        assert_eq!(f32_at(&bytes, 24), 7.0);
        assert_eq!(f32_at(&bytes, 28), 1.0);
        assert_eq!(f32_at(&bytes, 32), 0.5);
        assert_eq!(f32_at(&bytes, 40), 2.0);
        assert_eq!(f32_at(&bytes, 44), 0.0);
    }

    #[test]
    fn slot_layout_aliases_width_height_channels() {
        let layout = normalize_spec_layout(
            &Value::from_json(
                r#"[{"name":"width","slot":0,"components":"x"},{"name":"height","slot":0,"components":"y"},
                    {"name":"channels","slot":0,"components":"z"}]"#,
            )
            .unwrap(),
        );
        let bytes = pack_uniforms_with_layout(&obj(r#"{"resolution":[64,32]}"#), &layout).unwrap();
        assert_eq!(
            (f32_at(&bytes, 0), f32_at(&bytes, 4), f32_at(&bytes, 8)),
            (64.0, 32.0, 4.0)
        );
    }

    #[test]
    fn byte_layout_rounds_ints() {
        let layout = ByteLayout {
            entries: vec![
                crate::wgsl::ByteEntry {
                    name: "count".into(),
                    offset: 0.0,
                    size: 4.0,
                    ty: "int".into(),
                    components: 1u32.into(),
                },
                crate::wgsl::ByteEntry {
                    name: "dir".into(),
                    offset: 8.0,
                    size: 8.0,
                    ty: "float".into(),
                    components: 2u32.into(),
                },
            ],
            struct_size: Some(16.0),
        };
        let bytes = pack_uniforms_with_byte_layout(&obj(r#"{"count":2.5,"dir":[1,2,3]}"#), &layout)
            .unwrap();
        assert_eq!(bytes.len(), 16);
        assert_eq!(i32::from_le_bytes(bytes[0..4].try_into().unwrap()), 3);
        assert_eq!((f32_at(&bytes, 8), f32_at(&bytes, 12)), (1.0, 2.0));
    }

    #[test]
    fn byte_layout_nan_components_leave_neighboring_uniforms_unchanged() {
        let uniforms = obj(r#"{"u":[1,2,3],"next":99}"#);
        let expected_next = 99.0f32.to_le_bytes();
        let expected_for = |components: &Value| -> Vec<u8> {
            let mut expected = vec![0u8; 16];
            if components.is_undefined() {
                expected[0..4].copy_from_slice(&1.0f32.to_le_bytes());
                expected[4..8].copy_from_slice(&2.0f32.to_le_bytes());
            }
            expected[8] = expected_next[0];
            expected[9] = expected_next[1];
            expected[10] = expected_next[2];
            expected[11] = expected_next[3];
            expected
        };

        for components in [
            Value::Undefined,
            Value::from("bad"),
            Value::Number(f64::NAN),
        ] {
            let expected = expected_for(&components);
            let next_then_u = ByteLayout {
                entries: vec![
                    crate::wgsl::ByteEntry {
                        name: "next".into(),
                        offset: 8.0,
                        size: 4.0,
                        ty: "float".into(),
                        components: 1u32.into(),
                    },
                    crate::wgsl::ByteEntry {
                        name: "u".into(),
                        offset: 0.0,
                        size: 8.0,
                        ty: "float".into(),
                        components: components.clone(),
                    },
                ],
                struct_size: Some(16.0),
            };
            assert_eq!(
                pack_uniforms_with_byte_layout(&uniforms, &next_then_u).unwrap(),
                expected,
                "next-then-u with components={components:?}"
            );

            let u_then_next = ByteLayout {
                entries: vec![
                    crate::wgsl::ByteEntry {
                        name: "u".into(),
                        offset: 0.0,
                        size: 8.0,
                        ty: "float".into(),
                        components: components.clone(),
                    },
                    crate::wgsl::ByteEntry {
                        name: "next".into(),
                        offset: 8.0,
                        size: 4.0,
                        ty: "float".into(),
                        components: 1u32.into(),
                    },
                ],
                struct_size: Some(16.0),
            };
            assert_eq!(
                pack_uniforms_with_byte_layout(&uniforms, &u_then_next).unwrap(),
                expected,
                "u-then-next with components={components:?}"
            );
        }
    }

    #[test]
    fn byte_layout_nan_components_skip_out_of_bounds_writes() {
        let uniforms = obj(r#"{"u":[1,2,3]}"#);
        for components in [
            Value::Undefined,
            Value::from("bad"),
            Value::Number(f64::NAN),
        ] {
            let layout = ByteLayout {
                entries: vec![crate::wgsl::ByteEntry {
                    name: "u".into(),
                    offset: 8.0,
                    size: 8.0,
                    ty: "float".into(),
                    components: components.clone(),
                }],
                struct_size: Some(16.0),
            };
            let expected = if components.is_undefined() {
                let mut bytes = vec![0u8; 8];
                bytes.extend_from_slice(&1.0f32.to_le_bytes());
                bytes.extend_from_slice(&2.0f32.to_le_bytes());
                bytes
            } else {
                vec![0u8; 16]
            };
            assert_eq!(
                pack_uniforms_with_byte_layout(&uniforms, &layout).unwrap(),
                expected,
                "oob offset=8 with components={components:?}"
            );
        }
    }

    #[test]
    fn byte_layout_array_components_edge_controls() {
        let uniforms = obj(r#"{"u":[1,2,3]}"#);
        let run = |components: Value| {
            let layout = ByteLayout {
                entries: vec![crate::wgsl::ByteEntry {
                    name: "u".into(),
                    offset: 0.0,
                    size: 16.0,
                    ty: "float".into(),
                    components,
                }],
                struct_size: Some(16.0),
            };
            pack_uniforms_with_byte_layout(&uniforms, &layout).unwrap()
        };

        let two = run(Value::from("2"));
        assert_eq!(
            (
                f32_at(&two, 0),
                f32_at(&two, 4),
                f32_at(&two, 8),
                f32_at(&two, 12)
            ),
            (1.0, 2.0, 0.0, 0.0)
        );

        let pos_inf = run(Value::Number(f64::INFINITY));
        assert_eq!(
            (
                f32_at(&pos_inf, 0),
                f32_at(&pos_inf, 4),
                f32_at(&pos_inf, 8),
                f32_at(&pos_inf, 12)
            ),
            (1.0, 2.0, 3.0, 0.0)
        );

        for zero_limit in [
            Value::Number(0.0),
            Value::Number(-1.0),
            Value::Number(f64::NEG_INFINITY),
        ] {
            assert_eq!(run(zero_limit), vec![0u8; 16]);
        }
    }

    #[test]
    fn pack_uniforms_is_std140_and_keeps_stale_padding() {
        let mut scratch = PackScratch::default();
        let first = scratch
            .pack_uniforms(&obj(r#"{"a":[1,2,3,4],"time":1}"#))
            .unwrap();
        assert_eq!(first.len(), 256);
        assert_eq!(f32_at(&first, 12), 4.0);
        assert_eq!(f32_at(&first, 16), 1.0); // `time` stays float
        // A vec3 leaves the fourth float untouched: the stale 4.0 survives.
        let second = scratch
            .pack_uniforms(&obj(r#"{"v":[5,6,7],"n":3}"#))
            .unwrap();
        assert_eq!(f32_at(&second, 8), 7.0);
        assert_eq!(f32_at(&second, 12), 4.0);
        assert_eq!(i32::from_le_bytes(second[16..20].try_into().unwrap()), 3);
    }

    #[test]
    fn single_uniform_buffers() {
        assert_eq!(
            single_uniform_data(&Value::Number(2.6), "i32").unwrap(),
            3i32.to_le_bytes()
        );
        // A boolean is an int for an i32/u32 uniform and a float otherwise.
        assert_eq!(
            single_uniform_data(&Value::Bool(true), "i32").unwrap(),
            1i32.to_le_bytes()
        );
        assert_eq!(
            single_uniform_data(&Value::Bool(true), "u32").unwrap(),
            1i32.to_le_bytes()
        );
        assert_eq!(
            single_uniform_data(&Value::Bool(true), "f32").unwrap(),
            1f32.to_le_bytes()
        );
        assert_eq!(
            single_uniform_data(&Value::Bool(false), "f32").unwrap(),
            0f32.to_le_bytes()
        );
        assert_eq!(
            single_uniform_data(&Value::Bool(true), "").unwrap(),
            1f32.to_le_bytes()
        );
        assert_eq!(
            single_uniform_data(&Value::from_json("[1,2,3]").unwrap(), "vec3<f32>")
                .unwrap()
                .len(),
            16
        );
        let arr = default_single_uniform("array<vec4<f32>, 4>");
        assert_eq!(arr.as_array().unwrap().len(), 16);
        let bytes = single_uniform_data(&arr, "array<vec4<f32>, 4>").unwrap();
        assert_eq!(bytes.len(), 64);
        assert_eq!(
            default_single_uniform("mat3x3<f32>")
                .as_array()
                .unwrap()
                .len(),
            9
        );
    }
}
