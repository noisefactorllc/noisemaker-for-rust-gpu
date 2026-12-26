//! Compile part declarations in the caller's chain or statement position.
use super::{
    HashMap, IndexMap, JsError, V, Validator, clone, collect_authored_ids, contains_random,
    first_chain_call, is_element_id, object_entries,
};

#[derive(Default)]
pub(super) struct Parts {
    declarations: IndexMap<String, V>,
    active: Vec<Instance>,
    pub(super) statement: usize,
}
struct Instance {
    part: String,
    name: String,
    scope: String,
    named: bool,
}
impl Parts {
    pub(super) fn scope(&self) -> &str {
        self.active.last().map_or("", |p| p.scope.as_str())
    }
    pub(super) fn id_scope(&self) -> String {
        self.active
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>()
            .join("/")
    }
    pub(super) fn unnamed(&self) -> bool {
        self.active.iter().any(|p| !p.named)
    }
    pub(super) fn use_path(&self) -> Option<V> {
        (!self.active.is_empty())
            .then(|| V::array_from(self.active.iter().map(|p| V::str(&p.name)).collect()))
    }
}

impl Validator<'_> {
    pub(super) fn register_parts(&mut self, decls: &V) -> Result<(), JsError> {
        for decl in decls.elements().unwrap_or_default() {
            let name = decl.get("name")?.to_js_string();
            if self.parts.declarations.contains_key(&name) {
                self.push_diag(
                    "S012",
                    &decl,
                    Some(format!("part '{name}' is declared twice")),
                )?;
            } else {
                self.parts.declarations.insert(name.clone(), decl.clone());
            }
            for item in decl.get_opt("body").elements().unwrap_or_default() {
                if item.get_opt("type").is_str("VarAssign")
                    && let Some(arg) = item.get_opt("name").as_str().filter(|s| s.starts_with('_'))
                {
                    self.push_diag(
                        "S012",
                        &decl,
                        Some(format!(
                            "part '{name}': a let name may not start with '_': '{arg}'"
                        )),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn lookup_part(
        &mut self,
        usage: &V,
        ident: &V,
        arguments: &[(String, V)],
    ) -> Result<Option<V>, JsError> {
        let name = ident.get("name")?.to_js_string();
        let Some(decl) = self.parts.declarations.get(&name).cloned() else {
            let known = self
                .parts
                .declarations
                .keys()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            let known = if known.is_empty() { "none" } else { &known };
            self.push_diag(
                "S012",
                usage,
                Some(format!("No part named '{name}'. Parts: {known}")),
            )?;
            return Ok(None);
        };
        if decl.get_opt("planIndex").to_number() > self.parts.statement as f64 {
            self.push_diag(
                "S012",
                usage,
                Some(format!("part '{name}' is used before it is declared")),
            )?;
            return Ok(None);
        }
        let body = decl.get_opt("body").elements().unwrap_or_default();
        for (arg, _) in arguments {
            if !body.iter().any(|stmt| {
                stmt.get_opt("type").is_str("VarAssign") && stmt.get_opt("name").is_str(arg)
            }) {
                self.push_diag(
                    "S012",
                    usage,
                    Some(format!("part '{name}' has no let '{arg}'")),
                )?;
            }
        }
        Ok(Some(decl))
    }

    fn part_target(
        &mut self,
        usage: &V,
        key: &str,
        args: &[(String, V)],
    ) -> Result<Option<V>, JsError> {
        let mut target = usage.get("target")?;
        if target.get_opt("type").is_str("Random") && target.get_opt("fn").is_str("pick") {
            for arg in target.get_opt("args").elements().unwrap_or_default() {
                if !arg.get_opt("type").is_str("Ident") {
                    self.push_diag(
                        "S012",
                        usage,
                        Some("use(pick(...)) takes part names".into()),
                    )?;
                    return Ok(None);
                }
                self.lookup_part(usage, &arg, args)?;
            }
            target = self.resolve_random_at(
                &target,
                &format!("{key}/part"),
                self.scope_seed(),
                false,
                false,
            )?;
        }
        if !target.get_opt("type").is_str("Ident") {
            if target.truthy() {
                self.push_diag(
                    "S012",
                    usage,
                    Some("use() takes a part name, or pick() of part names".into()),
                )?;
            }
            return Ok(None);
        }
        let decl = self.lookup_part(usage, &target, args)?;
        let name = target.get("name")?.to_js_string();
        if decl.is_some() && self.parts.active.iter().any(|p| p.part == name) {
            let mut path: Vec<_> = self.parts.active.iter().map(|p| p.part.as_str()).collect();
            path.push(&name);
            let detail = format!("part nesting is circular: {}", path.join(" -> "));
            self.push_diag("S012", usage, Some(detail))?;
            return Ok(None);
        }
        Ok(decl)
    }

    // Overrides draw in the caller. A use seed only restarts draws in the body.
    fn part_overrides(
        &mut self,
        key: &str,
        args: Vec<(String, V)>,
    ) -> Result<HashMap<String, (V, bool, V)>, JsError> {
        let mut overrides = HashMap::new();
        for (name, written) in args {
            let mut value = self.substitute(&clone(&written), &[])?;
            let draw = contains_random(&value);
            let random = draw
                || (written.get_opt("type").is_str("Ident") && self.reads_random_let(&written));
            if draw {
                value = self.resolve_random_at(
                    &value,
                    &format!("{key}/arg:{name}"),
                    self.scope_seed(),
                    false,
                    false,
                )?;
            }
            if !value.is_undefined() {
                overrides.insert(name, (value, random, written));
            }
        }
        Ok(overrides)
    }

    fn override_part_var(
        &mut self,
        name: String,
        value: &V,
        random: bool,
        written: &V,
    ) -> Result<(), JsError> {
        self.record_let_calls(written);
        let value = clone(value);
        if Self::is_effect_let(&value) {
            let old = self.symbols.get(&name).cloned().unwrap_or(V::Undefined);
            let head = if Self::is_effect_let(&old) {
                first_chain_call(&old)?
            } else {
                V::Undefined
            };
            let key = head
                .get_opt("_letKey")
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| self.let_key_of(&name, "effect"));
            self.count_let_elements(&name, &value, Some(key))?;
            self.mark_let_ids(&value)?;
        }
        if random {
            self.random_lets.insert(name.clone());
        } else {
            self.random_lets.remove(&name);
        }
        self.symbols.insert(name, value);
        Ok(())
    }

    pub(super) fn with_part(
        &mut self,
        usage: &V,
        mut visit: impl FnMut(&mut Self, &str, &V) -> Result<(), JsError>,
    ) -> Result<(), JsError> {
        let kw = usage.get_opt("kwargs");
        let id = kw.get_opt("_id");
        if !id.is_undefined()
            && !(id.get_opt("type").is_str("String")
                && id.get_opt("value").as_str().is_some_and(is_element_id))
        {
            let at = if id.get_opt("loc").truthy() {
                &id
            } else {
                usage
            };
            self.push_diag("S001",at,Some("_id: takes a string literal of letters, digits and '_' that starts with a letter".into()))?;
        }
        let occurrence = self.next_occurrence("use".into());
        let name = self.key_name_for(&occurrence, &id, usage)?;
        let key = format!("use@{name}");
        let mut args = if kw.truthy() {
            object_entries(&kw)?
        } else {
            Vec::new()
        };
        args.retain(|(k, _)| !k.starts_with('_'));
        let decl = self.part_target(usage, &key, &args)?;
        let path = Self::join_key(&self.key_scope.join("/"), &key);
        self.compile_decisions.push(V::array_from(vec![
            V::str("use"),
            V::str(&path),
            decl.as_ref().map_or(V::Null, |d| d.get_opt("name")),
        ]));
        let Some(decl) = decl else { return Ok(()) };
        let part = decl.get("name")?.to_js_string();
        let seed = self.element_seed(&kw.get_opt("_seed"), usage, usage)?;
        let overrides = self.part_overrides(&key, args)?;
        let body = decl.get("body")?;
        let saved_scope = self.key_scope.clone();
        if let Some(seed) = seed {
            self.key_scope = vec![format!("part:{part}")];
            self.seed_scopes.push(seed);
            self.seed_scope_own.push(true);
        } else {
            self.key_scope.push(key);
        }
        self.parts.active.push(Instance {
            part: part.clone(),
            name,
            scope: self.key_scope.join("/"),
            named: !id.is_undefined(),
        });
        let symbols = self.symbols.clone();
        let random = self.random_lets.clone();
        let counts = std::mem::take(&mut self.occurrence_counts);
        let lets = std::mem::take(&mut self.let_declarations);
        let branches = std::mem::take(&mut self.if_count);
        let authored = std::mem::take(&mut self.authored_ids);
        let named = std::mem::take(&mut self.named_elements);
        collect_authored_ids(&body.to_value(), &mut self.authored_ids);
        for item in body.elements().unwrap_or_default() {
            if item.get_opt("type").is_str("VarAssign") {
                self.declare_var(&item)?;
                let arg = item.get("name")?.to_js_string();
                if let Some((value, random, written)) = overrides.get(&arg) {
                    self.override_part_var(arg, value, *random, written)?;
                }
            } else {
                visit(self, &part, &item)?;
            }
        }
        self.parts.active.pop();
        self.symbols = symbols;
        self.random_lets = random;
        self.occurrence_counts = counts;
        self.let_declarations = lets;
        self.if_count = branches;
        self.authored_ids = authored;
        self.named_elements = named;
        if seed.is_some() {
            self.seed_scopes.pop();
            self.seed_scope_own.pop();
        }
        self.key_scope = saved_scope;
        Ok(())
    }
}
