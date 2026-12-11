//! Partition a render graph into fixed-clock simulation steps and draw passes.

use std::collections::{HashMap, HashSet};

use noisemaker_dsl::{Object, Value};

#[derive(Debug, Default)]
pub(crate) struct SimulationPlan {
    pub step_passes: Vec<usize>,
    pub state_keys: HashSet<String>,
    pub held_textures: HashSet<String>,
    pub clear_keys: HashSet<String>,
    pub step_surfaces: HashSet<String>,
    pub draw_surfaces: HashSet<String>,
}

struct Accesses {
    reads: HashSet<String>,
    writes: HashSet<String>,
    definite_write: bool,
}

pub(crate) fn outputs(pass: &Object) -> impl Iterator<Item = &Value> {
    let explicit = pass.get_or_undefined("outputs");
    let target = if explicit.is_truthy() {
        explicit
    } else {
        pass.get_or_undefined("storageTextures")
    };
    members(target)
}

fn members(value: &Value) -> impl Iterator<Item = &Value> {
    value.as_object().into_iter().flat_map(Object::values)
}

fn is_mesh_texture(name: &str) -> bool {
    let Some((mesh, element)) = name.split_once('_') else {
        return false;
    };
    let Some(index) = mesh.strip_prefix("mesh") else {
        return false;
    };
    !index.is_empty()
        && index.bytes().all(|digit| digit.is_ascii_digit())
        && matches!(element, "positions" | "normals" | "uvs")
}

fn texture_key(texture: &Value) -> Option<String> {
    let id = texture.as_str()?;
    if let Some(name) = id.strip_prefix("global_") {
        return (!is_mesh_texture(name)).then(|| format!("global:{name}"));
    }
    Some(id.to_owned())
}

fn accesses(pass: &Object, viewport_covers_outputs: bool) -> Accesses {
    let writes: HashSet<_> = outputs(pass).filter_map(texture_key).collect();
    let mut reads: HashSet<_> = members(pass.get_or_undefined("inputs"))
        .filter_map(texture_key)
        .collect();
    let partial_viewport = pass.get_or_undefined("viewport").is_truthy()
        && !pass.get_or_undefined("clear").is_truthy()
        && !viewport_covers_outputs;
    let partial = pass.get_or_undefined("drawMode").is_truthy()
        || pass.get_or_undefined("blend").is_truthy()
        || partial_viewport;
    if partial {
        reads.extend(writes.iter().cloned());
    }
    Accesses {
        reads,
        writes,
        definite_write: !pass.get_or_undefined("conditions").is_truthy() && !partial,
    }
}

impl SimulationPlan {
    pub(crate) fn analyze(
        passes: &[Object],
        viewport_covers_outputs: impl FnMut(&Object) -> bool,
        mipmapped: impl Fn(&str) -> bool,
    ) -> Result<Self, String> {
        let mut viewport_covers_outputs = viewport_covers_outputs;
        let access: Vec<_> = passes
            .iter()
            .map(|pass| accesses(pass, viewport_covers_outputs(pass)))
            .collect();
        let mut definitely_written = HashSet::new();
        let mut written = HashSet::new();
        let mut initial_reads = HashMap::<&str, Vec<usize>>::new();

        for (index, pass) in access.iter().enumerate() {
            for key in &pass.reads {
                if !definitely_written.contains(key) {
                    initial_reads.entry(key).or_default().push(index);
                }
            }
            for key in &pass.writes {
                written.insert(key.as_str());
                if pass.definite_write {
                    definitely_written.insert(key.to_owned());
                }
            }
        }

        let state_keys: HashSet<String> = initial_reads
            .keys()
            .filter(|key| written.contains(*key))
            .map(|key| (*key).to_owned())
            .collect();
        let mut is_step = vec![false; passes.len()];
        for (index, pass) in access.iter().enumerate() {
            is_step[index] = !state_keys.is_disjoint(&pass.writes);
        }
        for state in &state_keys {
            for &reader in &initial_reads[state.as_str()] {
                is_step[reader] = true;
            }
        }

        // A member can only pull in earlier passes, so one backward walk
        // closes the step set under reads, writes, and conflicting writes.
        for member in (0..passes.len()).rev() {
            if !is_step[member] {
                continue;
            }
            let current = &access[member];
            for index in 0..member {
                let earlier = &access[index];
                if !earlier.writes.is_disjoint(&current.reads)
                    || !earlier.writes.is_disjoint(&current.writes)
                    || !earlier.reads.is_disjoint(&current.writes)
                {
                    is_step[index] = true;
                }
            }
        }

        let mut plan = Self {
            clear_keys: state_keys.clone(),
            state_keys,
            ..Self::default()
        };
        for (index, pass) in passes.iter().enumerate() {
            if is_step[index] {
                for input in members(pass.get_or_undefined("inputs")).filter_map(Value::as_str) {
                    if mipmapped(input) {
                        let name = pass.get_or_undefined("id").as_str().unwrap_or("undefined");
                        return Err(format!(
                            "Pass {name} is a simulation step that samples the mipmapped texture {input}; its mips regenerate once a render, not once a step"
                        ));
                    }
                }
                plan.step_passes.push(index);
            }
            for key in &access[index].writes {
                if is_step[index] {
                    plan.clear_keys.insert(key.clone());
                    if !key.starts_with("global:") {
                        plan.held_textures.insert(key.clone());
                    }
                }
                if let Some(name) = key.strip_prefix("global:")
                    && !plan.state_keys.contains(key)
                {
                    let phase = if is_step[index] {
                        &mut plan.step_surfaces
                    } else {
                        &mut plan.draw_surfaces
                    };
                    phase.insert(name.to_owned());
                }
            }
        }
        plan.draw_surfaces
            .retain(|name| !plan.step_surfaces.contains(name));
        Ok(plan)
    }
}
