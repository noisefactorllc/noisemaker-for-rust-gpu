use noisemaker_dsl::discrete_int::{
    DISCRETE_INT_LIMIT, DiscreteIntError, coerce_discrete_int, coerce_evaluated_discrete_int,
    is_valid_discrete_int_bound,
};
use noisemaker_dsl::{Object, Registry, Value, compile};

fn int_registry() -> Registry {
    let mut reg = Registry::new();
    let mut spec = Object::new();
    spec.insert("name", Value::from("intop"));
    spec.insert("namespace", Value::from("user"));
    spec.insert("func", Value::from("intop"));
    let mut count = Object::new();
    count.insert("type", Value::from("int"));
    count.insert("default", Value::from(1.0));
    count.insert("min", Value::from(-10.0));
    count.insert("max", Value::from(10.0));
    count.insert("uniform", Value::from("count"));
    let mut globals = Object::new();
    globals.insert("count", Value::Object(count));
    spec.insert("globals", Value::Object(globals));
    let mut pass = Object::new();
    pass.insert("name", Value::from("main"));
    pass.insert("program", Value::from("intop"));
    let mut outputs = Object::new();
    outputs.insert("fragColor", Value::from("outputTex"));
    pass.insert("outputs", Value::Object(outputs));
    spec.insert("passes", Value::Array(vec![Value::Object(pass)]));
    let mut prog_shaders = Object::new();
    prog_shaders.insert(
        "wgsl",
        Value::from("@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"),
    );
    let mut shaders = Object::new();
    shaders.insert("intop", Value::Object(prog_shaders));
    spec.insert("shaders", Value::Object(shaders));
    reg.register_portable_effect(&Value::Object(spec))
        .expect("register intop");
    reg
}

#[test]
fn discrete_int_bounds_and_rounding_match_f32_exact_contract() {
    assert_eq!(DISCRETE_INT_LIMIT, 16_777_216.0);
    assert!(is_valid_discrete_int_bound(0.0));
    assert!(is_valid_discrete_int_bound(16_777_215.0));
    assert!(is_valid_discrete_int_bound(-16_777_215.0));
    assert!(!is_valid_discrete_int_bound(16_777_216.0));
    assert!(!is_valid_discrete_int_bound(-16_777_216.0));
    assert!(!is_valid_discrete_int_bound(1.5));
    assert!(!is_valid_discrete_int_bound(f64::NAN));
    assert!(!is_valid_discrete_int_bound(f64::INFINITY));

    let p = coerce_discrete_int(2.5, None, None).unwrap();
    assert_eq!(p.rounded, 3.0);
    assert_eq!(p.value, 3.0);
    assert!(!p.out_of_range);

    let n = coerce_discrete_int(-2.5, None, None).unwrap();
    assert_eq!(n.rounded, -2.0);
    assert_eq!(n.value, -2.0);

    let z = coerce_discrete_int(-0.5, None, None).unwrap();
    assert_eq!(z.rounded.to_bits(), 0.0_f64.to_bits());
    assert_eq!(z.value.to_bits(), 0.0_f64.to_bits());

    let neg_bound = coerce_discrete_int(-16_777_215.5, None, None).unwrap();
    assert_eq!(neg_bound.value, -16_777_215.0);

    // Post-round overflow 16777215.5 -> 16777216 must be rejected even with bounds!
    assert_eq!(
        coerce_discrete_int(16_777_215.5, Some(0.0), Some(10.0)),
        Err(DiscreteIntError::OutOfPrecision)
    );
    assert_eq!(
        coerce_discrete_int(16_777_216.0, Some(0.0), Some(10.0)),
        Err(DiscreteIntError::OutOfPrecision)
    );
    assert_eq!(
        coerce_discrete_int(-16_777_216.0, Some(-10.0), Some(10.0)),
        Err(DiscreteIntError::OutOfPrecision)
    );
    assert_eq!(
        coerce_discrete_int(f64::NAN, Some(0.0), Some(10.0)),
        Err(DiscreteIntError::NonFinite)
    );
    assert_eq!(
        coerce_discrete_int(f64::INFINITY, Some(0.0), Some(10.0)),
        Err(DiscreteIntError::NonFinite)
    );

    // Round before clamp
    let ok_zero = coerce_discrete_int(-0.4, Some(0.0), Some(5.0)).unwrap();
    assert_eq!(ok_zero.value.to_bits(), 0.0_f64.to_bits());
    assert!(!ok_zero.out_of_range);

    let clamped_low = coerce_discrete_int(-0.6, Some(0.0), Some(5.0)).unwrap();
    assert_eq!(clamped_low.rounded, -1.0);
    assert_eq!(clamped_low.value.to_bits(), 0.0_f64.to_bits());
    assert!(clamped_low.out_of_range);

    let ok_hi = coerce_discrete_int(5.4, Some(0.0), Some(5.0)).unwrap();
    assert_eq!(ok_hi.value, 5.0);
    assert!(!ok_hi.out_of_range);

    let clamped_hi = coerce_discrete_int(5.5, Some(0.0), Some(5.0)).unwrap();
    assert_eq!(clamped_hi.rounded, 6.0);
    assert_eq!(clamped_hi.value, 5.0);
    assert!(clamped_hi.out_of_range);

    // Evaluated frame values are checked after rounding and clamping, because
    // only the result is uploaded: an out-of-precision raw value clamps into
    // the declared bounds instead of being rejected.
    let evaluated = coerce_evaluated_discrete_int(-DISCRETE_INT_LIMIT, Some(-10.0), None).unwrap();
    assert_eq!(evaluated.value, -10.0);
    assert_eq!(
        coerce_evaluated_discrete_int(DISCRETE_INT_LIMIT, None, None),
        Err(DiscreteIntError::OutOfPrecision)
    );
    assert_eq!(
        coerce_evaluated_discrete_int(f64::INFINITY, None, Some(10.0)),
        Err(DiscreteIntError::NonFinite)
    );
}

#[test]
fn validator_rounds_ints_clamps_and_emits_s016_on_overflow() {
    let reg = int_registry();

    let compiled = compile("search user\nintop(count: 2.5).write(o0)\n", &reg).unwrap();
    assert_eq!(
        compiled
            .get("plans")
            .at(0)
            .get("chain")
            .at(0)
            .get("args")
            .get("count")
            .as_f64(),
        Some(3.0)
    );
    assert!(compiled.get("diagnostics").as_array().unwrap().is_empty());

    let neg = compile("search user\nintop(count: -2.5).write(o0)\n", &reg).unwrap();
    assert_eq!(
        neg.get("plans")
            .at(0)
            .get("chain")
            .at(0)
            .get("args")
            .get("count")
            .as_f64(),
        Some(-2.0)
    );

    let zero = compile("search user\nintop(count: -0.5).write(o0)\n", &reg).unwrap();
    let z = zero
        .get("plans")
        .at(0)
        .get("chain")
        .at(0)
        .get("args")
        .get("count")
        .as_f64()
        .unwrap();
    assert_eq!(z.to_bits(), 0.0_f64.to_bits());

    let clamped = compile("search user\nintop(count: 10.5).write(o0)\n", &reg).unwrap();
    assert_eq!(
        clamped
            .get("plans")
            .at(0)
            .get("chain")
            .at(0)
            .get("args")
            .get("count")
            .as_f64(),
        Some(10.0)
    );
    let diags = clamped.get("diagnostics").as_array().unwrap();
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].get("code").as_str(), Some("S002"));

    for expr in ["16777215.5", "16777216", "-16777216", "1 / 0", "0 / 0"] {
        let src = format!("search user\nintop(count: {expr}).write(o0)\n");
        let res = compile(&src, &reg).unwrap();
        let diags = res.get("diagnostics").as_array().unwrap();
        assert!(
            diags.iter().any(|d| d.get("code").as_str() == Some("S016")),
            "expected S016 for {expr}, got {diags:?}"
        );
    }
}

#[test]
fn live_parameter_update_enforces_exact_discrete_int_contract() {
    use noisemaker_dsl::program_state::host::convert_parameter_for_uniform;
    use noisemaker_dsl::value::{Object, Value};

    let mut spec_obj = Object::new();
    spec_obj.insert("type", Value::from("int"));
    spec_obj.insert("min", Value::Number(-5.0));
    spec_obj.insert("max", Value::Number(10.0));
    let spec = Value::Object(spec_obj);
    let enums = Value::Object(Object::new());

    // Rounds half toward +Infinity and canonicalizes -0.0 to +0.0.
    let zero = convert_parameter_for_uniform(&Value::Number(-0.5), &spec, &enums).unwrap();
    assert_eq!(zero.as_f64().unwrap().to_bits(), 0.0_f64.to_bits());

    // Clamps to declared [min, max].
    assert_eq!(
        convert_parameter_for_uniform(&Value::Number(12.4), &spec, &enums)
            .unwrap()
            .as_f64(),
        Some(10.0)
    );
    assert_eq!(
        convert_parameter_for_uniform(&Value::Number(-9.0), &spec, &enums)
            .unwrap()
            .as_f64(),
        Some(-5.0)
    );

    // Booleans convert to 0/1 and numeric strings parse and round.
    assert_eq!(
        convert_parameter_for_uniform(&Value::Bool(true), &spec, &enums)
            .unwrap()
            .as_f64(),
        Some(1.0)
    );
    assert_eq!(
        convert_parameter_for_uniform(&Value::from("3.5"), &spec, &enums)
            .unwrap()
            .as_f64(),
        Some(4.0)
    );

    // Refuses non-finite values, empty/invalid strings, and |x| >= 2^24 with RangeError.
    for bad in [
        Value::Number(16_777_215.5),
        Value::Number(16_777_216.0),
        Value::Number(-16_777_216.0),
        Value::Number(f64::NAN),
        Value::Number(f64::INFINITY),
        Value::from(""),
        Value::from("not-a-number"),
    ] {
        let err = convert_parameter_for_uniform(&bad, &spec, &enums).unwrap_err();
        let err_val = err.to_value();
        assert_eq!(err_val.get("name").as_str(), Some("RangeError"));
    }
}
