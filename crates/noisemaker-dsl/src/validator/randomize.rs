//! Compile-time value expressions from the language's randomize.js.
use super::{JsError, V, Validator, automation_fields, contains_random, object_entries};
use crate::draws::{
    chance_from, draw_u32, is_random_function, rand_color_from, rand_from, rand_int_from,
};

enum Failure {
    Diagnostic {
        code: &'static str,
        at: V,
        message: String,
    },
    Js(JsError),
}

type Resolved<T> = Result<T, Failure>;

impl From<JsError> for Failure {
    fn from(error: JsError) -> Self {
        Self::Js(error)
    }
}

fn diagnostic(code: &'static str, at: &V, message: impl Into<String>) -> Failure {
    Failure::Diagnostic {
        code,
        at: at.clone(),
        message: message.into(),
    }
}

fn invalid(at: &V, message: impl Into<String>) -> Failure {
    diagnostic("S012", at, message)
}

fn number(node: &V, label: &str) -> Resolved<f64> {
    if node.get_opt("type").is_str("Number")
        && let V::Num(n) = node.get_opt("value")
    {
        return Ok(n);
    }
    Err(invalid(
        node,
        format!("{label} requires a numeric argument"),
    ))
}

fn literal(node: &V, kind: &str, field: &str, value: V) -> Resolved<V> {
    let result = V::object_from(vec![("type", V::str(kind)), (field, value)]);
    let loc = node.get_opt("loc");
    if loc.truthy() {
        result.set("loc", loc)?;
    }
    Ok(result)
}

fn entries(node: &V) -> Vec<(String, V)> {
    match node {
        V::Obj(o) => o.borrow().entries(),
        _ => Vec::new(),
    }
}

pub(super) fn source_calls_random(src: &str) -> bool {
    src.match_indices('(').any(|(i, _)| {
        let end = src[..i].trim_end();
        let name = end
            .rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
            .next()
            .unwrap_or_default();
        is_random_function(name)
    })
}

pub(super) fn calls_have_random(node: &V) -> bool {
    match node.get_opt("type").as_str() {
        Some("Chain") => node
            .get_opt("chain")
            .elements()
            .unwrap_or_default()
            .iter()
            .any(calls_have_random),
        Some("Call") => node
            .get_opt("args")
            .elements()
            .unwrap_or_default()
            .iter()
            .chain(entries(&node.get_opt("kwargs")).iter().map(|(_, v)| v))
            .any(|arg| contains_random(arg) || calls_have_random(arg)),
        _ => false,
    }
}

impl Validator<'_> {
    pub(super) fn reads_random_let(&self, node: &V) -> bool {
        match node {
            V::Arr(items) => items.borrow().iter().any(|n| self.reads_random_let(n)),
            V::Obj(_) => {
                (node.get_opt("type").is_str("Ident")
                    && node
                        .get_opt("name")
                        .as_str()
                        .is_some_and(|n| self.random_lets.contains(n)))
                    || entries(node)
                        .iter()
                        .any(|(k, v)| k != "loc" && self.reads_random_let(v))
            }
            _ => false,
        }
    }

    pub(super) fn resolve_random_at(
        &mut self,
        node: &V,
        key: &str,
        seed: u32,
        absolute: bool,
        integer: bool,
    ) -> Result<V, JsError> {
        self.draws = true;
        let key = if absolute {
            key.to_owned()
        } else {
            Self::join_key(&self.key_scope.join("/"), key)
        };
        let context = Context {
            validator: self,
            seed,
            integer,
        };
        match context.resolve(node, &key) {
            Ok(value) => Ok(value),
            Err(Failure::Js(e)) => Err(e),
            Err(Failure::Diagnostic { code, at, message }) => {
                self.push_diag(code, &at, Some(message))?;
                Ok(V::Undefined)
            }
        }
    }
}

struct Context<'a, 'r> {
    validator: &'a Validator<'r>,
    seed: u32,
    integer: bool,
}

impl Context<'_, '_> {
    fn resolve(&self, node: &V, key: &str) -> Resolved<V> {
        let kind = node.get_opt("type");
        match kind.as_str() {
            Some("Random") => self.call(node, key),
            Some("Binary") => {
                let op = node.get("op")?.to_js_string();
                let operand = |name: &str, index: usize| {
                    number(
                        &self.resolve(&node.get(name)?, &format!("{key}/o{index}"))?,
                        &format!("'{op}'"),
                    )
                };
                let a = operand("left", 0)?;
                let b = operand("right", 1)?;
                let code = if self.integer { "S016" } else { "S012" };
                let n = match op.as_str() {
                    "+" => a + b,
                    "-" => a - b,
                    "*" => a * b,
                    "/" if b == 0.0 => return Err(diagnostic(code, node, "division by zero")),
                    "/" => a / b,
                    _ => return Err(invalid(node, format!("unsupported operator '{op}'"))),
                };
                if !n.is_finite() {
                    return Err(diagnostic(
                        code,
                        node,
                        format!("'{op}' produced a non-finite number"),
                    ));
                }
                literal(node, "Number", "value", V::num(n))
            }
            Some("Unary") => {
                let n = number(
                    &self.resolve(&node.get("arg")?, &format!("{key}/o0"))?,
                    "'-'",
                )?;
                literal(node, "Number", "value", V::num(-n))
            }
            Some("ArrayLiteral" | "Call") => {
                let array = kind.is_str("ArrayLiteral");
                if !array
                    && !matches!(
                        node.get_opt("name").as_str(),
                        Some("vec2" | "vec3" | "vec4")
                    )
                {
                    return Ok(node.clone());
                }
                let field = if array { "elements" } else { "args" };
                let out = node.spread();
                let mut values = Vec::new();
                for (i, item) in node
                    .get(field)?
                    .elements()
                    .unwrap_or_default()
                    .iter()
                    .enumerate()
                {
                    values.push(self.resolve(item, &format!("{key}/c{i}"))?);
                }
                out.set(field, V::array_from(values))?;
                if array && node.get_opt("position").truthy() {
                    out.define_hidden("position", node.get("position")?);
                }
                if node.get_opt("kwargs").truthy() {
                    let kw = V::new_object();
                    for (name, arg) in object_entries(&node.get("kwargs")?)? {
                        kw.set(&name, self.resolve(&arg, &format!("{key}/k:{name}"))?)?;
                    }
                    out.set("kwargs", kw)?;
                }
                Ok(out)
            }
            _ => {
                let Some(fields) = automation_fields(&kind) else {
                    return Ok(node.clone());
                };
                let out = node.spread();
                for &field in fields {
                    let value = node.get(field)?;
                    if !value.is_undefined() && !matches!(field, "name" | "id") {
                        let name = if field == "oscType" { "type" } else { field };
                        out.set(field, self.resolve(&value, &format!("{key}/k:{name}"))?)?;
                    }
                }
                Ok(out)
            }
        }
    }

    fn draw(&self, node: &V, key: &str) -> Resolved<u32> {
        let kw = node.get_opt("kwargs");
        let u = if kw.has_own("seed") {
            let own = kw.get("seed")?;
            if let V::Num(n) = own.get_opt("value")
                && own.get_opt("type").is_str("Number")
                && n.fract() == 0.0
                && (0.0..=4_294_967_295.0).contains(&n)
            {
                draw_u32(n as u32, "pin")
            } else {
                let code = if own.get_opt("type").is_str("Random") {
                    "S013"
                } else {
                    "S012"
                };
                let name = node.get("fn")?.to_js_string();
                return Err(diagnostic(
                    code,
                    &own,
                    format!("{name}(seed:) must be a whole number from 0 to 4294967295"),
                ));
            }
        } else {
            draw_u32(self.seed, key)
        };
        node.define_hidden("_draw", V::num(f64::from(u)));
        Ok(u)
    }

    fn choices(&self, node: &V) -> Resolved<Vec<V>> {
        if self.validator.symbols.contains_key("choices") {
            return Err(invalid(
                node,
                "'choices' is a variable here and cannot be called",
            ));
        }
        let args = node.get("args")?.elements().unwrap_or_default();
        if args.len() != 2 || node.get_opt("kwargs").truthy() {
            return Err(invalid(
                node,
                "choices(effect, parameter) requires an effect and a parameter",
            ));
        }
        let (effect, param) = (&args[0], &args[1]);
        let (name, spec) = match effect.get_opt("type").as_str() {
            Some("Member")
                if effect
                    .get_opt("path")
                    .elements()
                    .is_some_and(|p| p.len() == 2) =>
            {
                let name = effect
                    .get("path")?
                    .elements()
                    .unwrap_or_default()
                    .iter()
                    .map(V::to_js_string)
                    .collect::<Vec<_>>()
                    .join(".");
                let spec = self.validator.op_spec(&name);
                (name, spec)
            }
            Some("Ident") => {
                let name = effect.get("name")?.to_js_string();
                let candidates = self
                    .validator
                    .program_search_order
                    .elements()
                    .unwrap_or_default()
                    .iter()
                    .map(|ns| format!("{}.{name}", ns.to_js_string()))
                    .filter(|candidate| self.validator.op_spec(candidate).is_some())
                    .collect::<Vec<_>>();
                if candidates.len() > 1 {
                    return Err(invalid(
                        effect,
                        format!(
                            "choices(): effect name '{name}' is ambiguous: {}",
                            candidates.join(", ")
                        ),
                    ));
                }
                (
                    name,
                    candidates
                        .first()
                        .and_then(|candidate| self.validator.op_spec(candidate)),
                )
            }
            _ => return Err(invalid(effect, "choices() requires an effect name")),
        };
        let spec =
            spec.ok_or_else(|| invalid(effect, format!("choices(): unknown effect '{name}'")))?;
        if !param.get_opt("type").is_str("Ident") {
            return Err(invalid(param, "choices() requires a parameter name"));
        }
        let parameter = param.get("name")?.to_js_string();
        let def = spec
            .get("args")
            .as_array()
            .and_then(|args| {
                args.iter()
                    .find(|def| def.get("name").as_str() == Some(&parameter))
            })
            .ok_or_else(|| {
                invalid(
                    param,
                    format!("choices(): effect '{name}' has no parameter named '{parameter}'"),
                )
            })?;
        let mut items = Vec::new();
        if let Some(choices) = def.get("choices").as_object() {
            for choice in choices.keys().filter(|k| !k.ends_with(':')) {
                items.push(literal(node, "Ident", "name", V::str(choice))?);
            }
        }
        if items.is_empty() {
            return Err(invalid(
                param,
                format!("choices(): parameter '{parameter}' of '{name}' has no choices"),
            ));
        }
        Ok(items)
    }

    fn pick(&self, node: &V, key: &str) -> Resolved<V> {
        if let Some((name, _)) = entries(&node.get_opt("kwargs"))
            .iter()
            .find(|(n, _)| n != "seed")
        {
            return Err(invalid(node, format!("pick() has no argument '{name}'")));
        }
        let mut items = Vec::new();
        for (i, arg) in node
            .get("args")?
            .elements()
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            if arg.get_opt("type").is_str("Random") && arg.get_opt("fn").is_str("choices") {
                items.extend(self.choices(arg)?);
            } else {
                items.push(self.resolve(arg, &format!("{key}/a{i}"))?);
            }
        }
        if items.is_empty() {
            return Err(invalid(node, "pick() needs at least one value"));
        }
        let index = self.draw(node, key)? as usize % items.len();
        Ok(items.swap_remove(index))
    }

    fn call(&self, node: &V, key: &str) -> Resolved<V> {
        let name = node.get("fn")?.to_js_string();
        if self.validator.symbols.contains_key(&name) {
            return Err(invalid(
                node,
                format!("'{name}' is a variable here and cannot be called"),
            ));
        }
        let signature: &[&str] = match name.as_str() {
            "choices" => {
                self.choices(node)?;
                return Err(invalid(
                    node,
                    "choices() produced a list where a single value was expected. Wrap it in pick()",
                ));
            }
            "pick" => return self.pick(node, key),
            "rand" | "randInt" => &["min", "max"],
            "chance" => &["p"],
            "randColor" => &["h", "s", "v"],
            _ => return Err(invalid(node, format!("unknown random function '{name}'"))),
        };
        let mut bound = node.get("args")?.elements().unwrap_or_default();
        let count = signature.len();
        if bound.len() > count {
            let suffix = if count == 1 { "" } else { "s" };
            return Err(invalid(
                node,
                format!("{name}() takes at most {count} argument{suffix}"),
            ));
        }
        bound.resize(count, V::Undefined);
        for (arg, value) in entries(&node.get_opt("kwargs")) {
            if arg == "seed" {
                continue;
            }
            let Some(i) = signature.iter().position(|&n| n == arg) else {
                return Err(invalid(node, format!("{name}() has no argument '{arg}'")));
            };
            if !bound[i].is_undefined() {
                return Err(invalid(
                    node,
                    format!("'{arg}' is passed twice to {name}()"),
                ));
            }
            bound[i] = value;
        }
        // Bind first, then resolve in signature order, even for keyword arguments.
        for (field, value) in signature.iter().zip(&mut bound) {
            if !value.is_undefined() {
                *value = self.resolve(value, &format!("{key}/k:{field}"))?;
            }
        }
        let draw = self.draw(node, key)?;
        match name.as_str() {
            "rand" => {
                let (lo, hi) = match (bound[0].is_undefined(), bound[1].is_undefined()) {
                    (true, true) => (0.0, 1.0),
                    (false, false) => (
                        number(&bound[0], "rand(min, max)")?,
                        number(&bound[1], "rand(min, max)")?,
                    ),
                    _ => {
                        return Err(invalid(
                            node,
                            "rand(min, max) requires both bounds or neither",
                        ));
                    }
                };
                if !lo.is_finite() || !hi.is_finite() {
                    return Err(invalid(node, "rand(min, max) requires numeric arguments"));
                }
                literal(node, "Number", "value", V::num(rand_from(draw, lo, hi)))
            }
            "randInt" => {
                if bound.iter().any(V::is_undefined) {
                    return Err(invalid(
                        node,
                        "randInt(min, max) requires exactly 2 arguments",
                    ));
                }
                let lo = number(&bound[0], "randInt(min, max)")?;
                let hi = number(&bound[1], "randInt(min, max)")?;
                for (field, n) in [("min", lo), ("max", hi)] {
                    let shown = V::num(n).to_js_string();
                    if n.fract() != 0.0 {
                        return Err(invalid(
                            node,
                            format!(
                                "randInt(min, max) requires whole-number bounds, got {field} {shown}"
                            ),
                        ));
                    }
                    if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&n) {
                        return Err(invalid(
                            node,
                            format!(
                                "randInt(min, max) bounds must be from -2147483648 to 2147483647, got {field} {shown}"
                            ),
                        ));
                    }
                }
                literal(
                    node,
                    "Number",
                    "value",
                    V::num(rand_int_from(draw, lo as i64, hi as i64) as f64),
                )
            }
            "chance" => {
                if bound[0].is_undefined() {
                    return Err(invalid(node, "chance(p) requires a probability"));
                }
                let p = number(&bound[0], "chance(p)")?;
                if p.is_nan() {
                    return Err(invalid(node, "chance(p) requires a numeric probability"));
                }
                if !(0.0..=1.0).contains(&p) {
                    return Err(invalid(
                        node,
                        "chance(p): the probability must be between 0 and 1",
                    ));
                }
                literal(node, "Boolean", "value", V::Bool(chance_from(draw, p)))
            }
            _ => {
                let component = |v: &V| {
                    (!v.is_undefined())
                        .then(|| number(v, "randColor()"))
                        .transpose()
                };
                let (h, s, v) = (
                    component(&bound[0])?,
                    component(&bound[1])?,
                    component(&bound[2])?,
                );
                if h.is_some_and(|n| !n.is_finite()) {
                    return Err(invalid(node, "randColor(): h must be a number"));
                }
                for (field, x) in [("s", s), ("v", v)] {
                    if x.is_some_and(|n| !(0.0..=1.0).contains(&n)) {
                        return Err(invalid(
                            node,
                            format!("randColor(): {field} must be between 0 and 1"),
                        ));
                    }
                }
                let rgba = rand_color_from(draw, h, s, v)
                    .into_iter()
                    .map(V::num)
                    .collect();
                literal(node, "Color", "value", V::array_from(rgba))
            }
        }
    }
}
