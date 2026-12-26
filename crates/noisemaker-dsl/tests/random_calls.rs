use noisemaker_dsl::{Registry, Value, compile};

fn check(reg: &Registry, body: &str, codes: &[&str]) -> Value {
    let source = format!("search synth, filter, mixer\n{body}\nrender(o0)\n");
    let result = compile(&source, reg).unwrap_or_else(|error| panic!("{body}: {error}"));
    let diags = result.get("diagnostics").as_array().unwrap();
    let actual: Vec<_> = diags
        .iter()
        .map(|d| d.get("code").as_str().unwrap())
        .collect();
    assert_eq!(actual, codes, "{body}: {diags:?}");
    result
}

// Expected values and per-call draws from the pin in parity/reference.json.
#[test]
fn random_sources_follow_named_keys_and_choice_order() {
    let reg = Registry::with_catalog();
    let program = check(
        &reg,
        "noise(speed:rand(),octaves:randInt(1,10),ridges:chance(0.5),type:pick(choices(noise,type))).write(o0)",
        &[],
    );
    assert_eq!(program.get("draws").as_bool(), Some(true));
    let step = program.get("plans").at(0).get("chain").at(0);
    let sources = step.get("randomSources");
    for (name, value, draw) in [
        ("speed", Value::Number(0.0), 1937617677_u32),
        ("octaves", Value::Number(3.0), 1792587922),
        ("ridges", Value::Bool(true), 1608659538),
        ("type", Value::Number(1.0), 2967584635),
    ] {
        assert_eq!(step.get("args").get(name), &value);
        assert_eq!(sources.get(name).get("_draw"), &Value::from(draw));
    }
    assert!(!sources.to_json().unwrap().contains("_draw"));
    assert_eq!(
        sources.get("type").get("args").at(0).get("fn").as_str(),
        Some("choices")
    );
}

#[test]
fn nested_random_arithmetic_and_call_seed_use_their_own_paths() {
    let reg = Registry::with_catalog();
    let program = check(
        &reg,
        "seed 5\nnoise(_seed:12,speed:randInt(2,8,seed:42)*2-rand(4,5),octaves:pick(1,randInt(2,4),5)).write(o0)",
        &[],
    );
    let step = program.get("plans").at(0).get("chain").at(0);
    assert_eq!(step.get("args").get("speed"), &Value::Number(4.0));
    assert_eq!(step.get("args").get("octaves"), &Value::Number(2.0));
    let speed = step.get("randomSources").get("speed");
    assert_eq!(
        speed.get("left").get("left").get("_draw"),
        &Value::from(1450778842_u32)
    );
    let unary = check(&reg, "noise(speed:-randInt(-2,-2)).write(o0)", &[]);
    assert_eq!(
        unary
            .get("plans")
            .at(0)
            .get("chain")
            .at(0)
            .get("args")
            .get("speed"),
        &Value::Number(2.0)
    );
}

#[test]
fn random_let_is_drawn_once_and_keeps_its_source() {
    let reg = Registry::with_catalog();
    let program = check(
        &reg,
        "let c=randColor()\nlet t=c\nsolid(color:t).write(o0)\nsolid(color:c).write(o1)",
        &[],
    );
    for (i, name) in ["t", "c"].iter().enumerate() {
        let step = program.get("plans").at(i).get("chain").at(0);
        assert_eq!(
            step.get("args").get("color"),
            &Value::from_json("[0.047058823529411764,0.2549019607843137,0.25882352941176473,1]")
                .unwrap()
        );
        assert_eq!(
            step.get("randomSources").get("color").get("name").as_str(),
            Some(*name)
        );
    }
    let program = check(&reg, "if(chance(0.5)){noise(speed:rand()).write(o0)}", &[]);
    let branch = program.get("plans").at(0);
    assert_eq!(branch.get("cond").as_bool(), Some(true));
    assert_eq!(
        branch
            .get("then")
            .at(0)
            .get("chain")
            .at(0)
            .get("randomSources")
            .get("speed")
            .get("_draw"),
        &Value::from(3814778049_u32)
    );
    let program = check(&reg, "maybe(rand()){noise(speed:rand()).write(o0)}", &[]);
    assert_eq!(program.get("plans").at(0).get("cond").as_bool(), Some(true));
}

#[test]
fn random_diagnostics_match_the_code_and_source_location() {
    let reg = Registry::with_catalog();
    for (value, code, column) in [
        ("rand(1)", "S012", 13),
        ("rand(seed:rand())", "S013", 23),
        ("rand()/0", "S016", 13),
        ("rand(2000,2001)", "S002", 13),
        ("pick(\"red\")", "S001", 18),
        ("()=>rand()", "S013", 1),
        ("randInt(1,2,min:3)", "S012", 13),
        ("chance(2)", "S012", 13),
        ("choices(noise,type)", "S012", 13),
    ] {
        let program = check(&reg, &format!("noise(speed:{value}).write(o0)"), &[code]);
        let location = program.get("diagnostics").at(0).get("location");
        assert_eq!(location.get("line"), &Value::from(2));
        assert_eq!(location.get("column"), &Value::from(column), "{value}");
    }
    check(&reg, "noise(_skip:chance(1)).write(o0)", &["S013"]);
    check(
        &reg,
        "let f=invert(mode:randInt(0,1))\nnoise().f().write(o0)",
        &["S013"],
    );
}

#[test]
fn element_seed_restarts_positional_calls_in_either_order() {
    let reg = Registry::with_catalog();
    for body in [
        "solid(randColor(),_seed:33).write(o0)",
        "solid(_seed:33,randColor()).write(o0)",
    ] {
        let program = check(&reg, body, &[]);
        let step = program.get("plans").at(0).get("chain").at(0);
        assert_eq!(
            step.get("args").get("color"),
            &Value::from_json("[0.1568627450980392,0.2784313725490196,0.00784313725490196,1]")
                .unwrap()
        );
    }
    let program = check(
        &reg,
        "noise(pick(choices(noise,type)),_seed:5).write(o0)",
        &[],
    );
    let args = program.get("plans").at(0).get("chain").at(0).get("args");
    assert_eq!(args.get("type"), &Value::Number(5.0));
    assert_eq!(args.get("seed"), &Value::Number(61.0));
}
