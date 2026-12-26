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

// Expectations from the engine pinned by parity/reference.json.
#[test]
fn starter_and_tail_parts_preserve_local_parameters_and_scoped_ids() {
    let reg = Registry::with_catalog();
    let body = r#"part base { noise() } part a {let m=1
.invert(mode:m,_id:"f")} use(base).use(a,m:2,_id:"here").write(o0)"#;
    let r = checked(&reg, body, &[]);
    let chain = r.get("plans").at(0).get("chain");
    assert_eq!(chain.at(0).get("op").as_str(), Some("synth.noise"));
    assert_eq!(
        chain.at(1).get("args").get("mode").get("value"),
        &Value::Number(2.)
    );
    assert_eq!(chain.at(1).get("usePath").at(0).as_str(), Some("here"));
    assert_eq!(chain.at(1).get("idScope").as_str(), Some("here"));
    let g = compile_graph(&source(body), &reg, &CompileOptions::default()).unwrap();
    assert_eq!(
        g.get("elementKeys").get("here/f").get("key").as_str(),
        Some("id_here/f@filter.invert")
    );
}

#[test]
fn seeded_instances_restart_local_choices() {
    let reg = Registry::with_catalog();
    let r = checked(
        &reg,
        r#"seed 3
part a { maybe(1){.invert(mode:pick(0,1))} }
noise().use(a,_seed:22).use(a,_seed:22).write(o0)"#,
        &[],
    );
    assert_eq!(r.get("compileDecisions"),&Value::from_json(r#"[["use","use@use_1","a"],["maybe","part:a/maybe_1",true],["use","use@use_2","a"],["maybe","part:a/maybe_1",true]]"#).unwrap());
    let steps = r.get("plans").at(0).get("chain");
    for i in [1, 2] {
        assert_eq!(steps.at(i).get("args").get("mode"), &Value::Number(1.));
        assert_eq!(steps.at(i).get("occurrence").as_str(), Some("invert_1"));
    }
}

#[test]
fn standalone_pick_compiles_a_branch() {
    let reg = Registry::with_catalog();
    let body = r#"part a {noise().write(o0)} part b {solid().write(o1)} use(pick(a,b))"#;
    let r = checked(&reg, body, &[]);
    assert_eq!(r.get("plans").at(0).get("type").as_str(), Some("Branch"));
    assert_eq!(r.get("compileDecisions").at(0).at(2).as_str(), Some("a"));
    assert_eq!(r.get("draws").as_bool(), Some(true));
    let Err(noisemaker_dsl::JsError::Thrown(err)) =
        compile_graph(&source(body), &reg, &CompileOptions::default())
    else {
        panic!("expected branch refusal")
    };
    assert_eq!(err.get("code").as_str(), Some("ERR_EXPANSION_FAILED"));
}

#[test]
fn use_diagnostics_follow_the_active_expansion() {
    let reg = Registry::with_catalog();
    for (body, code) in [
        (
            r#"part a {.use(b)} part b {.use(a)} noise().use(a).write(o0)"#,
            "S012",
        ),
        (
            r#"part a {.invert(_id:"a").invert(_id:"a")} noise().use(a,_id:"b").write(o0)"#,
            "S010",
        ),
        (
            r#"part a {let f=invert(_id:"x")
.f().f()} noise().use(a,_id:"a").write(o0)"#,
            "S011",
        ),
        (
            r#"part a {.invert(_id:"invert_1")} noise().use(a,_id:"use_2").use(a,_id:"use_2").write(o0)"#,
            "S014",
        ),
        (
            r#"part a {.invert()} noise().use(a,_id:"use_2").use(a).write(o0)"#,
            "S014",
        ),
        (
            r#"part a {.invert()} noise().use(a,_seed:rand()).write(o0)"#,
            "S013",
        ),
        (r#"use(a) part a {noise().write(o0)}"#, "S012"),
        (r#"part a {.invert()} use(a)"#, "S005"),
        (
            "part a {.invert()} noise().use(a,_seed:-1).write(o0)",
            "S012",
        ),
        ("part a {.invert()} noise().use(a,m:1).write(o0)", "S012"),
        ("part a {let _m=1}", "S012"),
        ("part a {} part a {}", "S012"),
        (
            "part a {.invert()} noise().use(pick(a,3)).write(o0)",
            "S012",
        ),
        (
            r#"part a {.invert(_id:"x")} noise().use(a).write(o0)"#,
            "S001",
        ),
    ] {
        checked(&reg, body, &[code]);
    }
    for body in ["use()", "use(a,b)", "noise().use(a,b).write(o0)"] {
        assert!(
            compile(&source(body), &reg)
                .unwrap_err()
                .to_string()
                .contains("use() takes one part")
        );
    }
}

#[test]
fn a_let_name_collision_is_reported_once_at_its_source() {
    let reg = Registry::with_catalog();
    checked(
        &reg,
        r#"part a { let f=invert(_id:"a")
.f(_id:"a") } noise().use(a,_id:"a").use(a,_id:"b").write(o0)"#,
        &["S014"],
    );
    checked(
        &reg,
        r#"part a {let f=invert().invert(_id:"invert_1")
.f() } noise().use(a,_id:"a").use(a,_id:"b").write(o0)"#,
        &["S014", "S001", "S001"],
    );
}

#[test]
fn a_part_declaration_ends_the_directive_header() {
    let reg = Registry::with_catalog();
    for directive in ["seed 3", "gamut p3", "search synth"] {
        let body = format!("part fx {{.invert()}}\n{directive}\nnoise().use(fx).write(o0)");
        let err = compile(&source(&body), &reg).unwrap_err().to_string();
        assert!(
            err.contains("directive must appear before other statements at line 3 col 1"),
            "{err}"
        );
    }
}

#[test]
fn picked_parts_take_caller_draws_before_entering_a_seeded_body() {
    let reg = Registry::with_catalog();
    let r = checked(
        &reg,
        r#"seed 50
part a { let m=1
.invert(mode:m) } part b { let m=2
.invert(mode:m) } noise().use(pick(a,b),m:randInt(0,2),_seed:12).write(o0)"#,
        &[],
    );
    assert_eq!(r.get("compileDecisions").at(0).at(2).as_str(), Some("b"));
    let mode = r
        .get("plans")
        .at(0)
        .get("chain")
        .at(1)
        .get("args")
        .get("mode");
    assert_eq!(
        mode,
        &Value::from_json(r#"{"_varRef":"m","value":0}"#).unwrap()
    );
    let graph=compile_graph(&source(r#"part a { .invert(_id:"fx") } part b { .use(a,_id:"a") } part c { .use(b,_id:"b") } noise().use(c,_id:"c").write(o0)"#),&reg,&CompileOptions::default()).unwrap();
    assert_eq!(
        graph.get("elementKeys").get("c/b/a/fx").get("key").as_str(),
        Some("id_c/b/a/fx@filter.invert")
    );
}
