use noisemaker_dsl::value::{Object, Value};

use crate::jsv::to_number;

type Matrix = [f32; 16];

/// Convert the renderer's degree parameter for shaders that read radians.
/// The caller passes its submission copy, leaving the graph in degrees.
pub(crate) fn convert_rotation(pass: &mut Object) {
    if pass.get_or_undefined("effectNamespace").as_str() != Some("render")
        || !matches!(
            pass.get_or_undefined("effectFunc").as_str(),
            Some("renderLandscape3d" | "pointsRender" | "pointsBillboardRender")
        )
    {
        return;
    }
    let Some(Value::Object(uniforms)) = pass.get_mut("uniforms") else {
        return;
    };
    let radians = |degrees| Value::Number(degrees * std::f64::consts::PI / 180.0);
    let rotation = match uniforms.get_or_undefined("rotation") {
        Value::Number(degrees) => radians(*degrees),
        Value::Array(values) => Value::Array(
            values
                .iter()
                .map(|value| radians(to_number(value)))
                .collect(),
        ),
        _ => return,
    };
    uniforms.insert("rotation", rotation);
}

/// The view used by ordinary effect graphs. This supplies the fixed program
/// camera in the WebGPU clip space expected by the effect shaders.
pub(crate) fn write_default_view(
    globals: &mut Object,
    fields: &Value,
    size: [f64; 2],
    tile: Option<([f64; 2], [f64; 2])>,
) {
    let position = fields.get("pos");
    let (Some(distance), Some(fov), Some(near), Some(far), Some(height)) = (
        position
            .as_array()
            .and_then(|values| values.get(2))
            .and_then(Value::as_f64),
        fields.get("fov").as_f64(),
        fields.get("near").as_f64(),
        fields.get("far").as_f64(),
        fields.get("height").as_f64(),
    ) else {
        return;
    };
    let tan_half_fov = (fov * std::f64::consts::PI / 180.0 * 0.5).tan();
    let view = [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        -distance as f32,
        1.0,
    ];
    let projection = default_projection(tan_half_fov, near, far, size, tile);

    // The default view is a translation along Z. The reference rounds the
    // result of multiplying projection by view to f32 before taking its inverse.
    let mut view_projection = projection;
    for row in 0..4 {
        view_projection[12 + row] = (f64::from(projection[8 + row]) * f64::from(view[14])
            + f64::from(projection[12 + row])) as f32;
    }
    let inverse = invert(view_projection);
    let matrix_value = |matrix: Matrix| {
        Value::Array(
            matrix
                .into_iter()
                .map(|component| Value::Number(f64::from(component)))
                .collect(),
        )
    };
    globals.insert("viewMatrix", matrix_value(view));
    globals.insert("projectionMatrix", matrix_value(projection));
    globals.insert("inverseViewProjection", matrix_value(inverse));
    globals.insert("viewPosition", position.clone());
    globals.insert("viewNear", Value::Number(near));
    globals.insert("viewFar", Value::Number(far));
    globals.insert("viewTanHalfFov", Value::Number(tan_half_fov));
    globals.insert("viewOrthoHeight", Value::Number(height));
}

fn default_projection(
    tan_half_fov: f64,
    near: f64,
    far: f64,
    size: [f64; 2],
    tile: Option<([f64; 2], [f64; 2])>,
) -> Matrix {
    let valid_size = |[width, height]: [f64; 2]| {
        width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0
    };
    let [width, height] = size;
    let aspect = if valid_size(size) {
        width / height
    } else {
        1.0
    };
    let f = 1.0 / tan_half_fov;
    let mut matrix = [0.0; 16];
    matrix[0] = (f / aspect) as f32;
    matrix[5] = f as f32;
    let depth = 1.0 / (near - far);
    matrix[10] = ((far + near) * depth) as f32;
    matrix[11] = -1.0;
    matrix[14] = (2.0 * far * near * depth) as f32;

    if let Some(([x, y], full)) = tile
        && valid_size(size)
        && valid_size(full)
        && x.is_finite()
        && y.is_finite()
        && (x != 0.0 || y != 0.0 || full != size)
    {
        let [full_width, full_height] = full;
        let top = near * tan_half_fov;
        let right = top * (full_width / full_height);
        let left = -right + 2.0 * right * (x / full_width);
        let tile_right = -right + 2.0 * right * ((x + width) / full_width);
        let bottom = -top + 2.0 * top * (y / full_height);
        let tile_top = -top + 2.0 * top * ((y + height) / full_height);
        let horizontal = 1.0 / (tile_right - left);
        let vertical = 1.0 / (tile_top - bottom);
        matrix[0] = (2.0 * near * horizontal) as f32;
        matrix[5] = (2.0 * near * vertical) as f32;
        matrix[8] = ((tile_right + left) * horizontal) as f32;
        matrix[9] = ((tile_top + bottom) * vertical) as f32;
    }

    // Flip clip Y and remap clip Z after storing the GL projection as f32.
    for column in matrix.chunks_exact_mut(4) {
        column[1] = -column[1];
        column[2] = ((f64::from(column[2]) + f64::from(column[3])) * 0.5) as f32;
    }
    matrix
}

/// Invert the view-projection matrix with the reference's partial-pivot order.
fn invert(matrix: Matrix) -> Matrix {
    let mut scratch = [[0.0; 8]; 4];
    for (row, values) in scratch.iter_mut().enumerate() {
        for (column, value) in values[..4].iter_mut().enumerate() {
            *value = f64::from(matrix[column * 4 + row]);
        }
        values[4 + row] = 1.0;
    }
    for column in 0..4 {
        let mut pivot = column;
        for row in column + 1..4 {
            if scratch[row][column].abs() > scratch[pivot][column].abs() {
                pivot = row;
            }
        }
        let factor = scratch[pivot][column];
        if !factor.is_finite() || factor == 0.0 {
            return [0.0; 16];
        }
        scratch.swap(column, pivot);
        for value in &mut scratch[column] {
            *value /= factor;
        }
        let pivot_row = scratch[column];
        for (index, row) in scratch.iter_mut().enumerate() {
            if index != column {
                let scale = row[column];
                for (target, source) in row.iter_mut().zip(pivot_row) {
                    *target -= scale * source;
                }
            }
        }
    }
    std::array::from_fn(|index| scratch[index % 4][4 + index / 4] as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_rotation_does_not_change_authored_degrees() {
        let pass = Value::from_json(
            r#"{"effectNamespace":"render","effectFunc":"renderLandscape3d","uniforms":{"rotation":[90,180,-45]}}"#,
        )
        .unwrap();
        let mut submission = pass.as_object().unwrap().clone();
        convert_rotation(&mut submission);
        assert_eq!(
            submission.get_or_undefined("uniforms").get("rotation"),
            &Value::Array(vec![
                Value::Number(std::f64::consts::FRAC_PI_2),
                Value::Number(std::f64::consts::PI),
                Value::Number(-std::f64::consts::FRAC_PI_4),
            ]),
        );
        assert_eq!(
            pass.get("uniforms").get("rotation").as_array().unwrap()[0].as_f64(),
            Some(90.0),
        );
    }

    #[test]
    fn webgpu_default_view_matches_a_reference_tile() {
        let fields =
            Value::from_json(r#"{"pos":[0,0,5],"fov":60,"near":0.1,"far":1000,"height":2}"#)
                .unwrap();
        let mut globals = Object::new();
        write_default_view(
            &mut globals,
            &fields,
            [137.0, 93.0],
            Some(([111.0, 63.0], [400.0, 231.0])),
        );
        let components = |name: &str| {
            globals
                .get_or_undefined(name)
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap() as f32)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            components("projectionMatrix"),
            [
                2.9204652,
                0.0,
                0.0,
                0.0,
                0.0,
                -4.302191,
                0.0,
                0.0,
                -0.29927006,
                0.12903225,
                -1.0001,
                -1.0,
                0.0,
                0.0,
                -0.1000100002,
                0.0,
            ]
        );
        assert_eq!(
            components("inverseViewProjection"),
            [
                0.3424112,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.23243971,
                0.0,
                0.0,
                -1.0203649e-7,
                1.2490009e-16,
                -49.995102,
                -9.999021,
                -0.10247332,
                -0.029992221,
                49.000103,
                10.00002,
            ]
        );
    }
}
