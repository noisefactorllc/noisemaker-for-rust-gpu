use noisemaker_dsl::compiler::{CompileOptions, compile_graph};
use noisemaker_dsl::{Registry, Value, compile};

fn source(body: &str) -> String {
    format!("search synth, filter, mixer\n{body}\nrender(o0)\n")
}

fn checked(reg: &Registry, body: &str, codes: &[&str]) -> Value {
    let result = compile(&source(body), reg).unwrap_or_else(|e| panic!("{body}: {e}"));
    let diagnostics = result.get("diagnostics").as_array().unwrap();
    let actual: Vec<_> = diagnostics
        .iter()
        .map(|d| d.get("code").as_str().unwrap())
        .collect();
    assert_eq!(actual, codes, "{body}: {diagnostics:?}");
    result
}

// Decision keys and outcomes from the engine pinned by parity/reference.json.
#[test]
fn maybe_matches_reference_decisions_and_scopes() {
    let reg = Registry::with_catalog();
    for (body, expected) in [
        (
            "let p = 0.5\nmaybe(p){noise().write(o1)}\nnoise() maybe(p){.invert()}.write(o0)",
            r#"[["maybe","maybe_1",false],["maybe","maybe_2",true]]"#,
        ),
        (
            "seed 3\nnoise().maybe(0.5){.invert()}.write(o0)",
            r#"[["maybe","maybe_1",true]]"#,
        ),
        (
            "seed 7\nnoise().maybe(0.5){.invert()}.write(o0)",
            r#"[["maybe","maybe_1",false]]"#,
        ),
        (
            "seed 5\nif(true){maybe(1){noise(_seed:5).maybe(0.5){.invert()}.write(o0)}} else {maybe(1){noise().write(o1)}}",
            r#"[["if","if_1",true],["maybe","if_1/b0/maybe_1",true],["maybe","if_1/b0/maybe_1/maybe_2",false]]"#,
        ),
        (
            "maybe(0){maybe(1){noise().write(o1)}}\nnoise() maybe((1)){ // tail\n.invert() }.write(o0)",
            r#"[["maybe","maybe_1",false],["maybe","maybe_3",true]]"#,
        ),
    ] {
        let result = checked(&reg, body, &[]);
        assert_eq!(
            result.get("compileDecisions"),
            &Value::from_json(expected).unwrap(),
            "{body}"
        );
        assert_eq!(result.get("draws").as_bool(), Some(true));
        assert!(!result.to_json().unwrap().contains("compileDecisions"));
    }
}

#[test]
fn maybe_validates_then_drops_untaken_bodies() {
    let reg = Registry::with_catalog();
    for body in [
        "maybe(2){solid().write(o0)}",
        "noise().maybe(-1){.invert()}.write(o0)",
        "maybe(false){noise().write(o0)}",
    ] {
        let result = checked(&reg, body, &["S012"]);
        assert!(result.get("draws").is_undefined());
    }
    checked(&reg, "noise().maybe(0){.bogus()}.write(o0)", &["S001"]);
    checked(
        &reg,
        r#"noise().maybe(1){.invert(_id:"x")}.invert(_id:"x").write(o0)"#,
        &["S010"],
    );
    let body = r#"maybe(0){noise(_id:"x").write(o1)}
noise().maybe(0){.invert(_id:"x").invert(_id:"unused")}.invert(_id:"x").write(o0)"#;
    let result = checked(&reg, body, &[]);
    let plans = result.get("plans").as_array().unwrap();
    assert_eq!(plans[0].get("cond").as_bool(), Some(false));
    assert!(plans[0].get("then").as_array().unwrap().is_empty());
    // Dropped calls advance occurrence counters, but reuse no temporaries.
    let chain = plans[1].get("chain").as_array().unwrap();
    assert_eq!(chain.len(), 3);
    assert_eq!(chain[0].get("occurrence").as_str(), Some("noise_2"));
    assert_eq!(chain[1].get("keyName").as_str(), Some("invert_3"));
    assert_eq!(chain[1].get("temp"), &Value::Number(1.0));
    assert_eq!(chain[2].get("from"), &Value::Number(1.0));
    // The pinned runtime accepts tails but rejects statement branches at expansion.
    let options = CompileOptions::default();
    let Err(noisemaker_dsl::JsError::Thrown(err)) = compile_graph(&source(body), &reg, &options)
    else {
        panic!("expected a control-flow expansion error");
    };
    assert_eq!(err.get("code").as_str(), Some("ERR_EXPANSION_FAILED"));
    assert_eq!(
        err.get("errors").at(0).get("message").as_str(),
        Some("The runtime does not yet execute control flow ('if')")
    );
    let tail = body.lines().nth(1).unwrap();
    let graph = compile_graph(&source(tail), &reg, &options).unwrap();
    assert_eq!(
        graph.get("elementKeys"),
        &Value::from_json(r#"{"x":{"op":"filter.invert","key":"id_x@filter.invert","state":{}}}"#)
            .unwrap()
    );
}

#[test]
fn random_seed_is_diagnosed_on_the_element() {
    let reg = Registry::with_catalog();
    for seed in [
        "rand()",
        "randInt(0,1)+1",
        "-rand()*2",
        "[rand()]",
        "vec2(x: rand(),y: 1)",
        "pick(1,2)",
        "chance(0.5)",
        "randColor()",
        "choices(1,2)",
        "vec2(rand(),1)",
    ] {
        let result = checked(&reg, &format!("noise(_seed:{seed}).write(o0)"), &["S013"]);
        let diag = &result.get("diagnostics").as_array().unwrap()[0];
        assert_eq!(diag.get("location").get("column"), &Value::Number(1.0));
        assert_eq!(
            diag.get("message").as_str(),
            Some("A random call cannot set _seed: it must be a literal: 'noise'")
        );
    }
    checked(&reg, "noise(_seed:random()).write(o0)", &["S012"]);
    checked(&reg, "noise(_seed:foo(rand())).write(o0)", &["S012"]);
}
